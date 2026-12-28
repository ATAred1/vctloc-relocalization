# -*- coding: utf-8 -*-
"""reloc_coldstart.py —— 冷启动全局重定位（v8 三件套移植版）

为什么要有这个文件
------------------
EXPERIMENTS.md §15.2 记录了一个重要更正：v8 里**冷启动早就做成了**（seq00 D=200 m 命中 97%、
seq10 100%、seq06 25%，判据 6 m），而我上一轮在本仓库里写的"单帧墙面点 + 全走廊暴力搜索"
是这条路线的一个**简化替代**，实测四个序列 Rt≤2/5/10 m 全是 0%。差距在三个要素上，本脚本
就是把这三个要素**逐字移植**进来：

  1. **多帧运动累积**（`window()`）：取 k0..k1 一段（盲走 D 米）的墙角观测，用"里程计 +
     噪声"（模拟口径 MOTION=(0.02,0.02,0.15)，即每帧 2 cm/2 cm/0.15°）把每帧 body 系墙角
     重积分到 k0 车身系，再 0.8 m 贪心聚簇。→ 观测从"单帧 1–2 个"变成"几十个"，而且窗口
     内的相对几何把**位置和朝向解耦**（位置自由、朝向由整段轨迹定死）。
  2. **道路格网粗搜 + 全程在路轨迹罚**（`coarse_scan()`）：候选 = 可行驶格网中心（2 m）×
     航向（3°）；打分 = 窗口角点在"最近角点打分场 C=Lmix(EDT)−FL"上的双线性采样和
     × 建筑占用罚 × **轨迹全程在路罚**（把窗口里程计轨迹的 12 个采样点投到图上，距可行驶区
     > 4 m 的每个点乘 0.10）。后者是纯角点位置打分缺的物理约束。
  3. **墙架方向指纹重排 + 细精修**（`dir_score()` / `fine_refine()`）：粗搜 top-K=10（8 m
     平移去重）按 `S + 0.2·dirScore` 重排，dirScore = Σ cos(4Δ)（Δ = 观测墙架角与最近地图
     角点墙架角之差 mod 90°，随航向一致旋转）；命中后（<6 m）再用全分辨率 KD-tree 精确
     对数似然做 ±1.5 m/0.5 m、±4°/0.5° 的局域精修。

评估协议（与 v8 `m2_eval_seq.py` 完全一致）
------------------------------------------
"绑架 + 盲走"：起点 k0 全未知 → 盲走 D 米 → 三件套恢复位姿 → 与 P_osm[k0] 比较。
起点每 `--step` 帧一个，D ∈ `--dists`，每个起点 2 个里程计噪声种子。
指标：命中率（判据 2/5/10 m 论文口径 + 6 m v8 口径）、误差中位、细精修中位、盲跑帧数。

同时给出**消融**（三件套逐件加分）：
  · `pos`  = 只用粗搜 top1（无方向重排、无精修）
  · `dir`  = 粗搜 + 方向指纹重排（无精修）
  · `fine` = 粗搜 + 方向重排 + 细精修（完整三件套）

用法
----
    python tools/reloc_coldstart.py --seqs 00 --smoke            # 单窗口诊断（先验证移植正确）
    python tools/reloc_coldstart.py --seqs 00 --dists 60,100,200 --step 150
    python tools/reloc_coldstart.py --seqs 05 06 --dists 60,100,200
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DK = os.path.join(ROOT, "data", "kitti")

# ---- v8 观测模型常量（与 m1osm_v8 / m2_reloc 一致）----
GATE, SIG, PF, FL, OCC = 3.0, 1.0, 0.55, 0.15, 0.15
MOTION = (0.02, 0.02, 0.15)          # 模拟里程计噪声：每帧 2 cm / 2 cm / 0.15°
YAW_STEP = 3.0                       # 粗搜航向步长（度）
TOP_K = 10                           # 方向重排的候选数
DEDUP = 8.0                          # 候选平移去重半径（m）
LAM = 0.2                            # 方向指纹权重
FINE_TXY, FINE_R = 1.5, 0.5          # 细精修平移范围/步长
FINE_TAW, FINE_RY = 4.0, 0.5         # 细精修航向范围/步长
PATH_N, PATH_TH, ROAD_PEN = 12, 4.0, 0.10
ROAD_TH, ROAD_PEN_LL = 2.0, 0.10     # 精修里的位置道路罚（距可行驶区 > 2 m 乘 0.10）
CLUSTER_EPS = 0.8                    # 窗口角点聚簇半径
CORRIDOR = 250.0                     # 走廊外扩（与 fields_seq* 一致）
FINE_RES = 0.5                       # 打分场分辨率


# ====================================================================== 环境
def load_corners(seq, path=None):
    """读墙角观测流（body 6D + frame）。

    body 列 = [x, y, radius=0.1, z_min, dirx, diry]（`virtual_poles_extractor` 口径，
    与 v8 `cand_*_full` 经锁定判据 + DBSCAN 后的流同源）。返回 (body, frame, body_t)，
    body_t = 每观测的墙架角 t ∈ [0,90)。

    默认 `data/kitti/corners_seq<seq>.npz`；`path` 可覆盖（例如 seq00 的
    `corners_seq00_locked.npz` = 锁定判据流，与其余序列口径一致）。
    """
    f = path or os.path.join(DK, "corners_seq%s.npz" % seq)
    if not os.path.exists(f):
        raise SystemExit("缺 %s —— 先用 tools/prep_corners.py --seq %s 提取" % (f, seq))
    z = np.load(f)
    body = z["body"].astype(np.float64)
    frame = z["frame"].astype(np.int64)
    return body, frame, t_of_dir(body[:, 4], body[:, 5])


class AngleField:
    """块状"墙架角直方图"场：把地图切块，每块存邻域内地图角点的角度直方图。

    用途（加速路径①：先解朝向）：观测的墙架角 t 在全局旋转 θ 下整体平移（mod 90），
    所以 `max_块 cos(h_obs 平移 θ, H_块)` 是一个**几乎与位置无关**的朝向打分 ——
    位置被"对块取 max"消掉了。先用它把 120 个候选朝向砍到 top-H，再只在这 H 个朝向上做
    逐点的道路格网粗搜，粗搜成本直接 ×H/120。

    为什么必须是"块状局部"而不是"全走廊一张直方图"（`tools/exp_heading_first.py` 实测）：
    全走廊直方图 top-1 只有 55%、top-8 只有 60%（城市网格让全局角度分布趋同），
    而真值 60 m 邻域直方图 top-8 有 95%、top-16 100%。
    """
    K = 180          # [0,90) 上 0.5°/bin

    def __init__(self, env, block=20.0, radius=40.0, min_count=4, cache=True, verbose=False):
        self.block, self.radius, self.min_count = block, radius, min_count
        f = os.path.join(DK, "fields_seq%s" % env.seq,
                         "angle_blocks_b%d_r%d.npz" % (int(block), int(radius)))
        if cache and os.path.exists(f):
            z = np.load(f)
            self.cx, self.cy, self.Hn, self.cnt = z["cx"], z["cy"], z["H"], z["cnt"]
        else:
            self._build(env)
            if cache:
                np.savez_compressed(f, cx=self.cx, cy=self.cy, H=self.Hn, cnt=self.cnt)
        self.valid = self.cnt >= self.min_count
        if verbose:
            print("[angle] 块 %.0fm/邻域 %.0fm：%d 块（其中 %d 块角点≥%d）"
                  % (block, radius, len(self.cx), int(self.valid.sum()), self.min_count))

    def _build(self, env):
        x0, y0 = env.lo
        nx = int(np.ceil((env.hi[0] - x0) / self.block))
        ny = int(np.ceil((env.hi[1] - y0) / self.block))
        gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * self.block,
                             y0 + (np.arange(ny) + 0.5) * self.block)
        ctr = np.stack([gx.ravel(), gy.ravel()], 1)
        tree = cKDTree(env.map_xy)
        nb = tree.query_ball_point(ctr, self.radius)
        H = np.zeros((len(ctr), self.K))
        cnt = np.zeros(len(ctr), int)
        for i, idx in enumerate(nb):
            cnt[i] = len(idx)
            if len(idx):
                H[i] = np.histogram(env.map_t[idx], bins=self.K, range=(0.0, 90.0))[0]
        H = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-9)
        self.cx = ctr[:, 0].astype(np.float32)
        self.cy = ctr[:, 1].astype(np.float32)
        self.Hn = H.astype(np.float32)
        self.cnt = cnt

    def heading_scores(self, t_obs, yaws_deg):
        """每个候选朝向的"最匹配块"相似度（越大越好），长度 = len(yaws_deg)。"""
        h = np.histogram(np.asarray(t_obs) % 90.0, bins=self.K, range=(0.0, 90.0))[0]
        h = h / max(np.linalg.norm(h), 1e-9)
        shifts = [int(round(yaw / (90.0 / self.K))) % self.K for yaw in yaws_deg]
        B = np.stack([np.roll(h, s) for s in shifts], axis=1)     # (K, nθ)
        S = self.Hn[self.valid] @ B                              # (nblock, nθ)
        return S.max(axis=0)


class Env:
    """一个序列的冷启动环境：真值 + 地图角点（含朝向）+ 打分场 + 候选 + 道路/建筑场。"""
    def __init__(self, seq, cache=True, verbose=True, corners=None, odo="sim"):
        self.seq = seq
        self.odo = odo
        self.P = np.load(os.path.join(DK, "P_osm_%s.npz" % seq))["traj"]
        self.body, self.frame, self.body_t = load_corners(seq, corners)
        lo = self.P[:, :2].min(0) - CORRIDOR
        hi = self.P[:, :2].max(0) + CORRIDOR
        self.lo, self.hi = lo, hi

        pm = np.load(os.path.join(DK, "karlsruhe_polemeans.npz"))["polemeans"]
        keep = ((pm[:, 0] >= lo[0]) & (pm[:, 0] <= hi[0])
                & (pm[:, 1] >= lo[1]) & (pm[:, 1] <= hi[1]))
        self.map = pm[keep]
        self.map_xy = self.map[:, :2]
        self.map_t = t_of_dir(self.map[:, 4], self.map[:, 5])
        self.map_tree = cKDTree(self.map_xy)

        fd = os.path.join(DK, "fields_seq%s" % seq)
        z = np.load(os.path.join(fd, "road_network.npz"))
        self.drivable, self.road_dist = z["drivable"], z["dist_m"].astype(np.float64)
        self.rx0, self.ry0, self.rres = float(z["x0"]), float(z["y0"]), float(z["res"])
        b = np.load(os.path.join(fd, "building_occ.npz"))
        self.occ, self.bx0, self.by0, self.bres = (
            b["occ"], float(b["x0"]), float(b["y0"]), float(b["res"]))

        cf = os.path.join(fd, "coarse_fields.npz")
        if cache and os.path.exists(cf):
            c = np.load(cf)
            self.C, self.fx0, self.fy0 = c["C"], float(c["x0f"]), float(c["y0f"])
            self.cx, self.cy, self.occp = c["cx"], c["cy"], c["occp"]
        else:
            self._build_fields()
            if cache:
                np.savez_compressed(cf, C=self.C, x0f=self.fx0, y0f=self.fy0,
                                    cx=self.cx, cy=self.cy, occp=self.occp)
        # 补 2 格零边框（免掩码采样用；不改变任何场内数值）
        self.Cp = np.pad(self.C, 2)
        self.Cpx0, self.Cpy0 = self.fx0 - FINE_RES, self.fy0 - FINE_RES
        if verbose:
            print("[seq%s] GT %d 帧 | 墙角观测 %d 个（%d 帧有观测）| 走廊地图墙角 %d | "
                  "粗搜候选 %d（建筑占用 %.1f%%）| 打分场 %s"
                  % (seq, len(self.P), len(self.body), len(np.unique(self.frame)),
                     len(self.map_xy), len(self.cx),
                     100 * (1 - (self.occp == 1).mean()), self.C.shape), flush=True)

    def angle_field(self, block=20.0, radius=40.0, min_count=4):
        """懒建/复用块状角度直方图场（加速路径①用）。"""
        key = (block, radius, min_count)
        if getattr(self, "_ang", None) is None or getattr(self, "_ang_key", None) != key:
            self._ang = AngleField(self, block=block, radius=radius, min_count=min_count)
            self._ang_key = key
        return self._ang

    # ---- 0.5 m 最近角点打分场 + 2 m 可行驶候选位姿 ----
    def _build_fields(self):
        mg = 15.0
        x0f, y0f = self.lo[0] - mg, self.lo[1] - mg
        npx = int(np.ceil((self.hi[0] + mg - x0f) / FINE_RES))
        npy = int(np.ceil((self.hi[1] + mg - y0f) / FINE_RES))
        occg = np.zeros((npy, npx), bool)
        ix = np.floor((self.map_xy[:, 0] - x0f) / FINE_RES).astype(int)
        iy = np.floor((self.map_xy[:, 1] - y0f) / FINE_RES).astype(int)
        ok = (ix >= 0) & (ix < npx) & (iy >= 0) & (iy < npy)
        occg[iy[ok], ix[ok]] = True
        edt = ndimage.distance_transform_edt(~occg) * FINE_RES
        self.C = lmix(edt).astype(np.float32)
        self.fx0, self.fy0 = x0f, y0f

        H, W = self.drivable.shape
        jx = np.arange(W)
        jy = np.arange(H)
        XX, YY = np.meshgrid(self.rx0 + (jx + 0.5) * self.rres,
                             self.ry0 + (jy + 0.5) * self.rres)
        m = (self.drivable & (XX >= self.lo[0]) & (XX <= self.hi[0])
             & (YY >= self.lo[1]) & (YY <= self.hi[1]))
        cx, cy = XX[m], YY[m]
        bix = np.floor((cx - self.bx0) / self.bres).astype(int)
        biy = np.floor((cy - self.by0) / self.bres).astype(int)
        okb = (bix >= 0) & (bix < self.occ.shape[1]) & (biy >= 0) & (biy < self.occ.shape[0])
        occp = np.ones(len(cx))
        ii = np.where(okb)[0]
        if len(ii):
            occp[ii[self.occ[biy[ii], bix[ii]] > 0]] = OCC
        self.cx, self.cy, self.occp = (cx.astype(np.float32), cy.astype(np.float32),
                                       occp.astype(np.float32))

    # ---- 运动来源：'sim' = 真值差分 + 仿真噪声；'oxts' = 真实车载里程计 ----
    # 三个环节（环1 累积 / 环3 时序回推 / 环6 追踪运动输入）必须吃**同一条**里程计流，
    # 否则"自检"比的是两次互不相干的噪声实现，物理上讲不通。见下 odometry()。
    def raw_increments(self):
        """整条序列的**理想**逐帧增量 (dxb, dyb, dyaw)，长度 N-1，只算一次并缓存。

        `self.odo == 'oxts'`：真实 OXTS 航位推算（vf/vl + INS yaw 差分，
        见 tools/oxts_odometry.py）——"理想"指不再另加仿真噪声，误差是真实的；
        否则：真值差分（'sim' 下的理想里程计，误差完全由仿真噪声给出）。
        """
        cache = getattr(self, "_raw_inc", None)
        if cache is not None:
            return cache
        if getattr(self, "odo", "sim") == "oxts":
            import oxts_odometry as OXT
            dxb, dyb, dyaw, _info = OXT.load_increments(self.seq, len(self.P))
            dxb, dyb, dyaw = np.asarray(dxb, float), np.asarray(dyb, float), np.asarray(dyaw, float)
        else:
            P = self.P
            d = np.diff(P[:, :2], axis=0)
            th = P[:-1, 2]
            c, s = np.cos(th), np.sin(th)
            dxb = c * d[:, 0] + s * d[:, 1]
            dyb = -s * d[:, 0] + c * d[:, 1]
            dyaw = np.diff(P[:, 2])
        self._raw_inc = (dxb, dyb, dyaw)
        return self._raw_inc

    def noise(self, seed):
        """整条序列的里程计噪声实现，每个 seed 一份（全序列只抽一次并缓存）。

        点：噪声按**绝对帧号**索引，于是同一 seed 下、无论窗口从哪里开始、
        无论走多长，看到的都是同一条物理轨迹。老实现是"每个窗口各自从 seed 重抽"，
        在 `agree_t` 这种"两个窗口互相比对"的信号上会凭空多出一次独立噪声。
        'oxts' 下恒为零：真实里程计的误差已经包含在 raw_increments 里。
        """
        n = len(self.P) - 1
        if getattr(self, "odo", "sim") == "oxts":
            return (np.zeros(n), np.zeros(n), np.zeros(n))
        if not hasattr(self, "_noise_cache"):
            self._noise_cache = {}
        if seed not in self._noise_cache:
            rng = np.random.default_rng(seed)
            self._noise_cache[seed] = (rng.normal(0, MOTION[0], n),
                                       rng.normal(0, MOTION[1], n),
                                       rng.normal(0, np.radians(MOTION[2]), n))
        return self._noise_cache[seed]

    def increments(self, k0, k1, seed=None):
        """[k0,k1) 的**测量**逐帧增量 (dxb, dyb, dyaw)，长度 k1-k0-1。

        seed=None 只给理想值；给 seed 则叠加该 seed 的噪声实现。
        """
        dxb, dyb, dyaw = self.raw_increments()
        sl = slice(k0, k1 - 1)
        dxb, dyb, dyaw = dxb[sl], dyb[sl], dyaw[sl]
        if seed is not None:
            ndx, ndy, nth = self.noise(seed)
            dxb, dyb, dyaw = dxb + ndx[sl], dyb + ndy[sl], dyaw + nth[sl]
        return dxb, dyb, dyaw

    def dead_reckon(self, k0, k1, seed=None):
        """纯航位推算：[k0,k1) 的增量积分成 **k0 车体系**轨迹。返回 (path[N,2], pt[N])。

        这是整个系统**唯一**的运动学来源：环1 的观测投影、环3 的时序回推、
        环4 的力臂方向、环6 追踪的运动输入，都是这一条数组的不同切片。
        """
        dxb, dyb, dyaw = self.increments(k0, k1, seed)
        n = k1 - k0
        px = np.zeros(n)
        py = np.zeros(n)
        pt = np.zeros(n)
        for k in range(1, n):
            th = pt[k - 1]
            c, s = np.cos(th), np.sin(th)
            px[k] = px[k - 1] + c * dxb[k - 1] - s * dyb[k - 1]
            py[k] = py[k - 1] + s * dxb[k - 1] + c * dyb[k - 1]
            pt[k] = th + dyaw[k - 1]
        return np.stack([px, py], 1), pt

    def dr_distance(self, k0, k1, seed=None):
        """航位推算的行进里程（m）：阶梯档位 D 应该用这个量，而不是真值弧长。"""
        path, _pt = self.dead_reckon(k0, k1, seed)
        return float(np.sum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))))

    # ---- 多帧运动累积：窗口角点 + 墙架角 + 真值 + 轨迹 ----
    def window(self, k0, k1, seed):
        P = self.P
        path, pt = self.dead_reckon(k0, k1, seed)
        px, py = path[:, 0], path[:, 1]

        idx = np.where((self.frame >= k0) & (self.frame < k1))[0]
        if len(idx) == 0:
            return np.zeros((0, 2)), np.zeros(0), P[k0].copy(), path
        fxy = self.body[idx, :2]
        ft = self.body_t[idx]
        fk = self.frame[idx].astype(int) - k0
        ct, st = np.cos(pt[fk]), np.sin(pt[fk])
        pos = np.stack([px[fk] + ct * fxy[:, 0] - st * fxy[:, 1],
                        py[fk] + st * fxy[:, 0] + ct * fxy[:, 1]], 1)
        tk0 = (ft + np.degrees(pt[fk])) % 90.0
        kt = cKDTree(pos)
        used = np.zeros(len(pos), bool)
        cents, tcent = [], []
        for i in np.argsort(np.sum(pos ** 2, 1)):
            if used[i]:
                continue
            nb = kt.query_ball_point(pos[i], CLUSTER_EPS)
            cents.append(pos[nb].mean(0))
            tcent.append(circ_t(tk0[nb]))
            used[nb] = True
        return np.array(cents), np.array(tcent), P[k0].copy(), path


# ====================================================================== 工具
def t_of_dir(dx, dy):
    """墙角方向 dir -> 墙架角 t ∈ [0,90)（对两面墙的翻号不变，是墙段级指纹）。"""
    return np.degrees((np.arctan2(dy, dx) + np.pi / 4) % (np.pi / 2))


def circ_t(t_deg):
    """mod-90 圆均值。"""
    z = np.mean(np.exp(1j * np.deg2rad(4 * np.asarray(t_deg))))
    return float(np.degrees(np.angle(z)) / 4.0) % 90.0


def lmix(d):
    """v8 单角点混合似然（减掉 FL 底板，远处为 0）。"""
    out = np.zeros_like(d)
    m = d < GATE
    out[m] = (1.0 - PF) * np.exp(-0.5 * (d[m] / SIG) ** 2)
    return out


def sample_score_field(C, x0f, y0f, res, qx, qy):
    """双线性采样打分场（值位于格心）。越界 = 0。"""
    fx = (qx - x0f) / res - 0.5
    fy = (qy - y0f) / res - 0.5
    ok = (fx >= 0) & (fx <= C.shape[1] - 1) & (fy >= 0) & (fy <= C.shape[0] - 1)
    out = np.zeros(len(qx))
    if ok.sum() == 0:
        return out
    x0 = np.clip(np.floor(fx[ok]).astype(int), 0, C.shape[1] - 2)
    y0 = np.clip(np.floor(fy[ok]).astype(int), 0, C.shape[0] - 2)
    dx = fx[ok] - x0
    dy = fy[ok] - y0
    out[ok] = (C[y0, x0] * (1 - dx) * (1 - dy) + C[y0, x0 + 1] * dx * (1 - dy)
               + C[y0 + 1, x0] * (1 - dx) * dy + C[y0 + 1, x0 + 1] * dx * dy)
    return out


def sample_grid(V, gx0, gy0, gres, qx, qy):
    """通用双线性采样（值位于格心 [x0+(i+.5)*res]）。越界 = nan。"""
    fx = (qx - gx0) / gres - 0.5
    fy = (qy - gy0) / gres - 0.5
    ok = (fx >= 0) & (fx <= V.shape[1] - 1) & (fy >= 0) & (fy <= V.shape[0] - 1)
    out = np.full(len(qx), np.nan)
    if ok.sum() == 0:
        return out
    x0 = np.clip(np.floor(fx[ok]).astype(int), 0, V.shape[1] - 2)
    y0 = np.clip(np.floor(fy[ok]).astype(int), 0, V.shape[0] - 2)
    dx = fx[ok] - x0
    dy = fy[ok] - y0
    out[ok] = (V[y0, x0] * (1 - dx) * (1 - dy) + V[y0, x0 + 1] * dx * (1 - dy)
               + V[y0 + 1, x0] * (1 - dx) * dy + V[y0 + 1, x0 + 1] * dx * dy)
    return out


def ang_diff(a, b):
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


# ====================================================================== 三件套
def sample_score_field_mn(C, x0f, y0f, res, qx, qy):
    """(M,N) 采样打分场并沿 M 求和 —— 与 `sample_score_field` 数值等价，但把
    "按角点 Python 循环"融合成一次 (M,N) 操作（加速路径③）。越界 = 0。"""
    fx = (qx - x0f) / res - 0.5
    fy = (qy - y0f) / res - 0.5
    ok = (fx >= 0) & (fx <= C.shape[1] - 1) & (fy >= 0) & (fy <= C.shape[0] - 1)
    out = np.zeros(qx.shape[0])
    if not ok.any():
        return out
    fxm = np.where(ok, fx, 0.0)
    fym = np.where(ok, fy, 0.0)
    x0 = np.clip(np.floor(fxm).astype(np.int32), 0, C.shape[1] - 2)
    y0 = np.clip(np.floor(fym).astype(np.int32), 0, C.shape[0] - 2)
    dx = fxm - x0
    dy = fym - y0
    v = (C[y0, x0] * (1 - dx) * (1 - dy) + C[y0, x0 + 1] * dx * (1 - dy)
         + C[y0 + 1, x0] * (1 - dx) * dy + C[y0 + 1, x0 + 1] * dx * dy)
    return np.where(ok, v, 0.0).sum(axis=0)


def sample_score_field_clamped(C, x0f, y0f, res, qx, qy):
    """免掩码的双线性采样（加速路径④的"零边框 + 钳位"变体）。

    做法：把打分场周围补 **2 格零边框**，然后
      · 格索引 clip 到合法范围；
      · 小数部分 dx/dy 也 clip 到 [0,1]。
    这样"越界采样"必然落到零边框上 → 自然得到 0，**完全不需要 ok 掩码**，
    省掉 4 次比较 + 2 次 AND + 一次布尔索引赋值 + 一次 where。
    场内采样的数值与 `sample_score_field` **逐位相同**（见 `--pad` 的验收对照）。

    `C` 需为已补边（`np.pad(C, 2)`）且原点相应左移 1 m 的场；本函数由
    `Env.Cp/Cpx0/Cpy0` 提供。
    """
    fx = (qx - x0f) / res - 0.5
    fy = (qy - y0f) / res - 0.5
    x0 = np.clip(np.floor(fx).astype(np.int32), 0, C.shape[1] - 2)
    y0 = np.clip(np.floor(fy).astype(np.int32), 0, C.shape[0] - 2)
    dx = np.clip(fx - x0, 0.0, 1.0)
    dy = np.clip(fy - y0, 0.0, 1.0)
    return (C[y0, x0] * (1 - dx) * (1 - dy) + C[y0, x0 + 1] * dx * (1 - dy)
            + C[y0 + 1, x0] * (1 - dx) * dy + C[y0 + 1, x0 + 1] * dx * dy)


def score_sum_offsets(env, u, qx, qy):
    """Σ_m C(q + u_m)：按角点循环、每次只碰 N 长的数组（内存友好）。

    实测（`tools/bench_coldstart.py`）：把它融合成一次 (M,N) 采样反而**慢 30%** ——
    M=100、N=22392 时每次航向要分配 ~90 MB 临时数组，缓存全冲掉。这条路径是
    **内存带宽瓶颈**，不是 Python 循环瓶颈，所以优化方向是"少搬数据"（float32/免掩码），
    而不是"减少循环次数"。
    """
    pad = bool(getattr(env, "nomask", False)) and getattr(env, "Cp", None) is not None
    C = env.Cp if pad else env.C
    x0f = env.Cpx0 if pad else env.fx0
    y0f = env.Cpy0 if pad else env.fy0
    fn = sample_score_field_clamped if pad else sample_score_field
    acc = np.zeros(len(qx), dtype=np.float64 if qx.dtype == np.float64 else np.float32)
    for m in range(u.shape[0]):
        acc += fn(C, x0f, y0f, FINE_RES, qx + u[m, 0], qy + u[m, 1])
    return acc


def coarse_scan(env, loc, path=None, yaw_step=YAW_STEP, yaws=None, fast32=False):
    """第二件套：可行驶格网 × 航向 粗扫，含建筑占用罚与"全程在路"轨迹罚。

    `yaws`（弧度数组）给定时只扫这些航向。`fast32=True` 用 float32 算术（约 1.5–2×，
    数值与 float64 版本在 1e-3 m 级一致，用于加速实验；默认 float64 保持与 v8 逐位一致）。
    """
    C, x0f, y0f = env.C, env.fx0, env.fy0
    cx, cy, occp = env.cx, env.cy, env.occp
    if fast32:
        cx, cy = cx.astype(np.float32), cy.astype(np.float32)
        loc = loc.astype(np.float32)
    if yaws is None:
        yaws = np.deg2rad(np.arange(0, 360, yaw_step))
    S = np.zeros((len(yaws), len(cx)), dtype=np.float64 if not fast32 else np.float32)
    psel = None
    if path is not None and len(path) > 3:
        psel = np.unique(np.linspace(0, len(path) - 1, PATH_N).astype(int))
        ps = path[psel].astype(np.float32) if fast32 else path[psel]
    for i, th in enumerate(yaws):
        c_, s_ = np.cos(th), np.sin(th)
        Rm = np.array([[c_, -s_], [s_, c_]], dtype=loc.dtype)
        u = loc @ Rm.T
        S[i] = score_sum_offsets(env, u, cx, cy) * occp
        if psel is not None:
            uj = ps @ Rm.T
            pen = np.ones(len(cx))
            for j in range(len(ps)):
                d_r = sample_grid(env.road_dist, env.rx0, env.ry0, env.rres,
                                  cx + uj[j, 0], cy + uj[j, 1])
                d_r = np.where(np.isnan(d_r), 1e6, d_r)
                pen *= np.where(d_r <= PATH_TH, 1.0, ROAD_PEN)
            S[i] = S[i] * pen
    return yaws, S


def topk_from_S(env, yaws, S, keep=TOP_K, dedup=DEDUP, cxs=None, cys=None):
    """粗搜打分图 -> top-K 假设（平移去重）。返回 [x, y, θ, S, dirscore=0]。

    `cxs/cys` 必须与 `S` 的列一一对应（两级网格第一级用的是抽稀候选，不能默认 env.cx）。
    """
    cxs = env.cx if cxs is None else cxs
    cys = env.cy if cys is None else cys
    fS = S.ravel()
    hyps, kept = [], []
    for j in np.argsort(-fS):
        th_i, ri = np.unravel_index(j, S.shape)
        x, y = float(cxs[ri]), float(cys[ri])
        if all(np.hypot(x - a, y - b) > dedup for a, b in kept):
            kept.append((x, y))
            hyps.append([x, y, float(yaws[th_i]), float(fS[j]), 0.0])
        if len(hyps) >= keep:
            break
    return hyps


def coarse_scan_hier(env, loc, path=None, yaw_coarse=12.0, pos_stride=2, keep=TOP_K,
                     dedup=DEDUP, fine_xy=6.0, fine_xy_step=2.0,
                     fine_yaw=6.0, fine_yaw_step=3.0, fast32=False, sub_corners=0):
    """加速路径②：两级网格粗搜。

    第一级：航向 `yaw_coarse`（默认 12°）+ 候选位置按 `pos_stride` 抽稀（2 m 格 → 4 m 格），
            全图扫一遍，取 top-`keep`（平移去重）。
    第二级：只在 top-`keep` 的邻域（±`fine_xy` m @ `fine_xy_step`、±`fine_yaw`° @
            `fine_yaw_step`）用同样的打分（含占用罚与轨迹罚）细化，得到最终假设表。

    成本 ≈ 满分辨率 × (yaw_coarse/3)⁻¹ × pos_stride⁻² + 极小，精度损失用后续
    方向指纹重排 + 细精修兜底。
    """
    C, x0f, y0f = env.C, env.fx0, env.fy0
    occ, bx0, by0, bres = env.occ, env.bx0, env.by0, env.bres
    cx, cy, occp = env.cx, env.cy, env.occp
    idx_c = np.arange(0, len(cx), pos_stride)
    cxc, cyc, occpc = cx[idx_c], cy[idx_c], occp[idx_c]
    yaws_c = np.deg2rad(np.arange(0, 360, yaw_coarse))
    psel = None
    if path is not None and len(path) > 3:
        psel = np.unique(np.linspace(0, len(path) - 1, PATH_N).astype(int))
        ps = path[psel]
    if fast32:
        loc = loc.astype(np.float32)
        cxc, cyc = cxc.astype(np.float32), cyc.astype(np.float32)
        ps = ps.astype(np.float32)

    def score_at(qx, qy, th, loc_use=None):
        """在任意位姿上算粗搜打分（角点场 × 占用罚 × 轨迹罚），全部向量化。"""
        c_, s_ = np.cos(th), np.sin(th)
        Rm = np.array([[c_, -s_], [s_, c_]])
        u = (loc if loc_use is None else loc_use) @ Rm.T
        acc = score_sum_offsets(env, u, qx, qy)
        ix = np.floor((qx - bx0) / bres).astype(int)
        iy = np.floor((qy - by0) / bres).astype(int)
        okb = (ix >= 0) & (ix < occ.shape[1]) & (iy >= 0) & (iy < occ.shape[0])
        op = np.ones(len(qx))
        ii = np.where(okb)[0]
        if len(ii):
            op[ii[occ[iy[ii], ix[ii]] > 0]] = OCC
        out = acc * op
        if psel is not None:
            uj = ps @ Rm.T
            pen = np.ones(len(qx))
            for j in range(len(ps)):
                d_r = sample_grid(env.road_dist, env.rx0, env.ry0, env.rres,
                                  qx + uj[j, 0], qy + uj[j, 1])
                d_r = np.where(np.isnan(d_r), 1e6, d_r)
                pen *= np.where(d_r <= PATH_TH, 1.0, ROAD_PEN)
            out = out * pen
        return out

    # --- 第一级 ---
    # 用全部候选位置、但（可选）只用一部分角点打分：位置分辨率不丢（3 m 门很挑位置），
    # 角点抽稀只降低"证据量"而不会让真值位置整个消失。
    if sub_corners and sub_corners < len(loc):
        step = max(1, len(loc) // sub_corners)
        loc_c = loc[::step][:sub_corners]
    else:
        loc_c = loc
    S = np.zeros((len(yaws_c), len(cxc)))
    for i, th in enumerate(yaws_c):
        S[i] = score_at(cxc, cyc, th, loc_use=loc_c)
    hyps = topk_from_S(env, yaws_c, S, keep=keep, dedup=dedup, cxs=cxc, cys=cyc)
    if not hyps:
        return hyps
    # --- 第二级：邻域细化 ---
    dxy = np.arange(-fine_xy, fine_xy + 1e-9, fine_xy_step)
    dth = np.deg2rad(np.arange(-fine_yaw, fine_yaw + 1e-9, fine_yaw_step))
    off = np.array([[a, b] for a in dxy for b in dxy], dtype=cxc.dtype)
    refined = []
    for (x, y, th, sc, _d) in hyps:
        qx = cxc.dtype.type(x) + off[:, 0]
        qy = cxc.dtype.type(y) + off[:, 1]
        best = (-1e18, None)
        for dt in dth:
            sc2 = score_at(qx, qy, th + dt)
            j = int(np.argmax(sc2))
            if sc2[j] > best[0]:
                best = (float(sc2[j]), (float(qx[j]), float(qy[j]), float(th + dt)))
        refined.append([best[1][0], best[1][1], best[1][2], best[0], 0.0])
    refined.sort(key=lambda h: -h[3])
    return refined


def dir_score(env, pos, t, pose):
    """第三件套的一半：墙架方向指纹一致性分 Σcos(4Δ)（GATE 内匹配角点）。"""
    th = pose[2]
    c_, s_ = np.cos(th), np.sin(th)
    Rt = np.array([[c_, -s_], [s_, c_]])
    wpos = pos @ Rt.T + pose[:2]
    dl, ii = env.map_tree.query(wpos, k=1)
    m = dl < GATE
    if not m.sum():
        return 0.0, 0
    tw = (t[m] + np.degrees(th)) % 90.0
    d = tw - env.map_t[ii[m]]
    d = np.minimum(np.mod(d, 90.0), 90.0 - np.mod(d, 90.0))
    return float(np.cos(np.deg2rad(4 * d)).sum()), int(m.sum())


def v8_loglike(env, loc, x, y, th):
    """v8 精确观测对数似然（单候选位姿）：Σ log(gm+FL) + 建筑占用罚 + 位置道路罚。"""
    c_, s_ = np.cos(th), np.sin(th)
    q = np.stack([x + c_ * loc[:, 0] - s_ * loc[:, 1],
                  y + s_ * loc[:, 0] + c_ * loc[:, 1]], 1)
    d, _ = env.map_tree.query(q, k=1)
    gm = np.where(d < GATE, (1.0 - PF) * np.exp(-0.5 * (d / SIG) ** 2), 0.0)
    ll = float(np.log(gm + FL).sum())
    ix = int(np.floor((x - env.bx0) / env.bres))
    iy = int(np.floor((y - env.by0) / env.bres))
    if 0 <= ix < env.occ.shape[1] and 0 <= iy < env.occ.shape[0] and env.occ[iy, ix] > 0:
        ll += np.log(OCC)
    dk = sample_grid(env.road_dist, env.rx0, env.ry0, env.rres,
                     np.array([x]), np.array([y]))[0]
    if not np.isfinite(dk) or dk > ROAD_TH:
        ll += np.log(ROAD_PEN_LL)
    return ll


def fine_refine(env, loc, x0, y0, th0):
    """第三件套的另一半：局域网格精确对数似然精修。"""
    best = (-1e18, None)
    xs = np.arange(x0 - FINE_TXY, x0 + FINE_TXY + 1e-9, FINE_R)
    ys = np.arange(y0 - FINE_TXY, y0 + FINE_TXY + 1e-9, FINE_R)
    ts = np.deg2rad(np.arange(np.degrees(th0) - FINE_TAW,
                              np.degrees(th0) + FINE_TAW + 1e-9, FINE_RY))
    for x in xs:
        for y in ys:
            for t in ts:
                ll = v8_loglike(env, loc, x, y, t)
                if ll > best[0]:
                    best = (ll, (x, y, t))
    return best[1]


def rerank_list(env, hyps, pos, t, lam=LAM):
    """对给定假设表算方向指纹并重排。返回 (hyps, 纯位置top1, 方向指纹top1)。"""
    if not hyps:
        return [], None, None
    for h in hyps:
        h[4] = dir_score(env, pos, t, (h[0], h[1], h[2]))[0]
    hyps = sorted(hyps, key=lambda h: -(h[3] + lam * h[4]))
    pos_top1 = max(hyps, key=lambda h: h[3])
    return hyps, pos_top1, hyps[0]


def rerank(env, yaws, S, pos, t, keep=TOP_K, lam=LAM):
    """粗搜 top-K（平移去重）→ 方向指纹重排。"""
    return rerank_list(env, topk_from_S(env, yaws, S, keep=keep), pos, t, lam=lam)


# ====================================================================== 单次事件
def eval_window(env, k0, k1, seed, lam=LAM, do_fine=True, dist=np.nan, head_top=0, hier=None,
                fast32=False, nomask=False, numba=False):
    """对给定窗口 k0..k1 跑三件套，返回误差字典（含消融量）。

    `head_top>0`：加速路径①（角度直方图砍航向，实测召回不足，默认关）。
    `hier`（dict）：加速路径②（两级网格），如 dict(yaw_coarse=12, pos_stride=2)。
    `fast32`：路径③的正确形态（float32 算术，内存带宽减半）。
    `numba`：用 `numba_coarse.coarse_nb` 代替 numpy `coarse_scan`（16–25×，同一份打分）。
    `nomask`：路径④变体（零边框+钳位，免掩码采样）。
    """
    env.nomask = bool(nomask)
    pos, t, truth, path = env.window(k0, k1, seed)
    if len(pos) < 4:
        return None
    n_pose = 0
    if hier:
        h = dict(hier)
        h.setdefault("fast32", fast32)
        hyps = coarse_scan_hier(env, pos, path=path, **h)
        n_pose = int((360.0 / h.get("yaw_coarse", 12.0)) * (len(env.cx)
                     / max(1, h.get("pos_stride", 1))))
        hyps, p_top1, d_top1 = rerank_list(env, hyps, pos, t, lam=lam)
    elif head_top:
        yaws_all = np.arange(0, 360, YAW_STEP)
        sc = env.angle_field().heading_scores(t, yaws_all)
        order = np.argsort(-sc)[:head_top]
        yaws_sel = np.deg2rad(np.sort(yaws_all[order]))
        yaws, S = coarse_scan(env, pos, path=path, yaws=yaws_sel, fast32=fast32)
        n_pose = len(yaws) * len(env.cx)
        hyps, p_top1, d_top1 = rerank(env, yaws, S, pos, t, lam=lam)
    else:
        if numba:
            # 与闭环里的 `exp_selfcheck2.solve` 走同一条 Numba 粗搜路径（16–25×，结果与
            # numpy 参考实现一致；一致性由 `--check-numba` 逐事件验证）。
            import numba_coarse as NB
            yaws, S = NB.coarse_nb(env, pos, path=path)
            S = S.astype(np.float64)
        else:
            yaws, S = coarse_scan(env, pos, path=path, fast32=fast32)
        n_pose = len(yaws) * len(env.cx)
        hyps, p_top1, d_top1 = rerank(env, yaws, S, pos, t, lam=lam)
    if d_top1 is None:
        return None
    e_pos = float(np.hypot(p_top1[0] - truth[0], p_top1[1] - truth[1]))
    e_dir = float(np.hypot(d_top1[0] - truth[0], d_top1[1] - truth[1]))
    # 诊断：真值在假设表里的最优平移误差（"候选里到底有没有真解"）
    e_oracle = float(min(np.hypot(h[0] - truth[0], h[1] - truth[1]) for h in hyps))
    fine = np.nan
    if do_fine and e_dir < 6.0:
        pr = fine_refine(env, pos, d_top1[0], d_top1[1], d_top1[2])
        fine = float(np.hypot(pr[0] - truth[0], pr[1] - truth[1]))
    return {"dist": float(dist), "frames": k1 - k0, "n": len(pos),
            "err_pos": e_pos, "err_dir": e_dir, "oracle": e_oracle, "fine": fine,
            "yaw_err_dir": float(np.degrees(ang_diff(d_top1[2], truth[2]))),
            "n_hyp": len(hyps), "n_pose": n_pose}


def eval_one(env, k0, D, seed, lam=LAM, do_fine=True, head_top=0, hier=None, fast32=False,
             nomask=False, numba=False):
    # 档位距离用**航位推算**里程（与闭环 `exp_confident_stop.ladder_k1` 同一口径）。
    # 原来用真值弧长：属于决策路径上的真值泄漏（§17.5 #3），2026-09-28 修。
    path, _pt = env.dead_reckon(k0, len(env.P), seed)
    if len(path) < 2:
        return None
    c = np.cumsum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])))
    if len(c) == 0 or c[-1] < D - 1e-6:
        return None
    k1 = k0 + int(np.searchsorted(c, D)) + 1
    return eval_window(env, k0, k1, seed, lam=lam, do_fine=do_fine, dist=float(c[k1 - k0 - 2]),
                       head_top=head_top, hier=hier, fast32=fast32, nomask=nomask, numba=numba)


# ====================================================================== 主流程
_WORKER = {}


def _init_worker(seq, lam, do_fine, corners=None, head_top=0, hier=None, fast32=False, numba=False):
    global _WORKER
    _WORKER = {"env": Env(seq, verbose=False, corners=corners), "lam": lam,
               "do_fine": do_fine, "head_top": head_top, "hier": hier, "fast32": fast32,
               "numba": numba}


def _worker_task(item):
    k0, D, seed = item
    r = eval_one(_WORKER["env"], k0, D, seed, lam=_WORKER["lam"],
                 do_fine=_WORKER["do_fine"], head_top=_WORKER["head_top"],
                 hier=_WORKER["hier"], fast32=_WORKER["fast32"], numba=_WORKER["numba"])
    return None if r is None else {"D": D, "k0": k0, "seed": seed, **r}


def summarize(rows, name=""):
    """按 D 汇总：论文口径 Rt(2/5/10 m) + v8 口径 6 m，三档消融都报。"""
    out = []
    Ds = sorted(set(int(r["D"]) for r in rows))
    print("\n=== %s冷启动重定位汇总（判据：Rt≤2/5/10 m 论文口径；6 m = v8 口径）===" % name)
    print("%-5s %5s %7s %7s | %-22s | %-22s | %-22s"
          % ("D(m)", "事件", "帧中位", "距离中位",
             "粗搜top1(无向/无精修)", "粗搜+方向指纹", "完整三件套(+细精修)"))
    print("%-5s %5s %7s %7s | %6s %6s %6s %6s | %6s %6s %6s %6s | %6s %6s %6s %6s"
          % ("", "", "", "", "2m", "5m", "10m", "6m", "2m", "5m", "10m", "6m",
             "2m", "5m", "10m", "6m"))
    for D in Ds:
        sub = [r for r in rows if int(r["D"]) == D]
        A = np.array([[r["err_pos"], r["err_dir"], r["fine"], r["frames"], r["dist"]]
                      for r in sub], float)
        err_pos, err_dir, fine = A[:, 0], A[:, 1], A[:, 2]
        err_fin = np.where(np.isnan(fine), err_dir, fine)   # 没进精修的按方向重排结果算
        row = [D, len(sub), np.median(A[:, 3]), np.median(A[:, 4])]
        cells = []
        for e in (err_pos, err_dir, err_fin):
            cells += [100 * (e <= t).mean() for t in (2, 5, 10, 6)]
        print("%-5d %5d %7.0f %7.0f | %6.1f %6.1f %6.1f %6.1f | %6.1f %6.1f %6.1f %6.1f | "
              "%6.1f %6.1f %6.1f %6.1f" % tuple(row + cells))
        out.append({"D": D, "n": len(sub), "frames_med": np.median(A[:, 3]),
                    "dist_med": np.median(A[:, 4]),
                    "pos": [float(100 * (err_pos <= t).mean()) for t in (2, 5, 10, 6)],
                    "dir": [float(100 * (err_dir <= t).mean()) for t in (2, 5, 10, 6)],
                    "fine": [float(100 * (err_fin <= t).mean()) for t in (2, 5, 10, 6)],
                    "err_dir_med": float(np.median(err_dir)),
                    "fine_med": float(np.nanmedian(fine)) if np.any(~np.isnan(fine)) else float("nan"),
                    "oracle_med": float(np.median([r["oracle"] for r in sub]))})
    return out


def default_corners(seq, allow_legacy=False, verbose=True):
    """seq00 必须默认用**锁定判据流**（`corners_seq00_locked.npz`）。

    §16.6 记过这个坑：seq00 有两套墙角流 —— legacy `corners_seq00.npz`（6071 个角点）与
    locked `corners_seq00_locked.npz`（20419 个），跨序列比较必须同口径。
    2026-09-28 的真实事故：重跑闭环时漏了 `--corners`，seq00 静默退回 legacy，
    而自停恰好停在 90–120 m —— 正是两套流差距最大的区间（实测冷启动 D=60：
    legacy 22.4% vs locked 67.2%），于是 seq00 的 recall 从 81% 掉到 56%，
    **日志里没有任何提示**。这里把它变成"默认为对"，而不是"记得加参数"。
    """
    p = os.path.join(DK, "corners_seq%s_locked.npz" % seq)
    if seq == "00" and os.path.exists(p) and not allow_legacy:
        if verbose:
            print("[corners] seq00 自动使用锁定判据流 %s（要复现 §16.6 的 legacy 对照请加 "
                  "--allow-legacy-corners）" % os.path.basename(p))
        return p
    return None


def run_seq(seq, dists, step, sa, sb, lam, do_fine, smoke, limit, jobs=1, verbose=True,
            corners=None, tag=None, head_top=0, hier=None, fast32=False, nomask=False,
            numba=False):
    t0 = time.time()
    env = Env(seq, verbose=verbose, corners=corners)
    env.nomask = bool(nomask)
    N = len(env.P)
    grid = list(range(0, max(1, N - 220), step))
    if limit:
        grid = grid[:limit]

    if smoke:
        print("\n=== seq%s 单窗口诊断（验证三件套移植；步长/距离不参与）===" % seq)
        for kc in (300, 900, 1500, 2100, 2700):
            if kc + 30 >= N:
                continue
            k0, k1 = max(0, kc - 30), min(N - 1, kc + 30)
            r = eval_window(env, k0, k1, 1, lam=lam, do_fine=do_fine)
            if r is None:
                print("  win@%d 角点/窗口不足" % kc)
                continue
            print("  win@%-4d n=%-3d | 粗搜top1 %.1f m | +方向 %.2f m（航向差 %.0f°）| "
                  "细精修 %s | top-K最优 %.1f m | 耗时 %.1fs"
                  % (kc, r["n"], r["err_pos"], r["err_dir"], r["yaw_err_dir"],
                     ("%.2f m" % r["fine"]) if not np.isnan(r["fine"]) else "--",
                     r["oracle"], time.time() - t0), flush=True)
        return None

    tasks = [(k0, D, seed) for D in dists for k0 in grid for seed in range(sa, sb + 1)]
    rows = []
    if jobs and jobs > 1:
        import concurrent.futures as cf
        # 每个 worker 只建一次 Env（打分场/地图缓存），避免逐任务重复加载
        _init_worker(seq, lam, do_fine, corners, head_top, hier, fast32, numba)
        done = 0
        with cf.ProcessPoolExecutor(max_workers=jobs) as ex:
            for r in ex.map(_worker_task, tasks, chunksize=1):
                done += 1
                if r is None:
                    continue
                rows.append(r)
                if verbose and done % 10 == 0:
                    print("  ... seq%s 已处理 %d/%d 事件（有效 %d）| %.0fs"
                          % (seq, done, len(tasks), len(rows), time.time() - t0), flush=True)
    else:
        for (k0, D, seed) in tasks:
            r = eval_one(env, k0, D, seed, lam=lam, do_fine=do_fine, head_top=head_top,
                         hier=hier, fast32=fast32, numba=numba)
            if r is None:
                continue
            rows.append({"D": D, "k0": k0, "seed": seed, **r})
            if verbose and len(rows) % 10 == 0:
                print("  ... seq%s D=%-3d k0=%-4d seed%d | 已 %d 事件 | %.0fs"
                      % (seq, D, k0, seed, len(rows), time.time() - t0), flush=True)
    tag = tag or ("lam%.1f%s%s" % (lam, "" if do_fine else "_nofine",
                                   "_h%d" % head_top if head_top else
                                   ("_f2y%g_s%d" % (hier["yaw_coarse"], hier["pos_stride"])
                                    if hier else "")))
    out = os.path.join(DK, "reloc_coldstart_%s_%s.npz" % (seq, tag))
    if rows:
        rec = {k: np.array([r[k] for r in rows], float)
               for k in ("D", "k0", "seed", "dist", "frames", "n", "err_pos",
                         "err_dir", "oracle", "fine", "yaw_err_dir", "n_hyp", "n_pose")}
        np.savez(out, **rec)
        print("\n[save] seq%s -> %s（%d 事件，%.0fs）" % (seq, out, len(rows), time.time() - t0))
        summarize(rows, name="seq%s " % seq)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="冷启动全局重定位（v8 三件套移植）")
    ap.add_argument("--seqs", nargs="+", default=["00"])
    ap.add_argument("--dists", default="60,100,200")
    ap.add_argument("--step", type=int, default=150)
    ap.add_argument("--seed-a", type=int, default=1)
    ap.add_argument("--seed-b", type=int, default=2)
    ap.add_argument("--lam", type=float, default=LAM)
    ap.add_argument("--no-fine", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="单窗口诊断模式")
    ap.add_argument("--limit", type=int, default=0, help="每个 D 只用前 N 个起点（快速试跑）")
    ap.add_argument("--jobs", type=int, default=1, help="并行进程数（每个进程建一次 Env）")
    ap.add_argument("--corners", default=None, help="覆盖墙角流文件路径（默认 corners_seq<seq>.npz）")
    ap.add_argument("--allow-legacy-corners", action="store_true",
                    help="seq00 允许退回 legacy 角点流（只用于复现 §16.6 的对照）")
    ap.add_argument("--tag", default=None, help="结果文件后缀（默认 lam0.2）")
    ap.add_argument("--head-top", type=int, default=0,
                    help="加速路径①：用块状角度直方图把航向砍到 top-H（0=关；实测召回不足）")
    ap.add_argument("--fast2", action="store_true", help="加速路径②：两级网格粗搜")
    ap.add_argument("--fast32", action="store_true",
                    help="加速路径③：float32 算术（内存带宽减半）")
    ap.add_argument("--yaw-coarse", type=float, default=12.0, help="两级网格第一级航向步长（度）")
    ap.add_argument("--pos-stride", type=int, default=2, help="两级网格第一级候选位置抽稀倍数")
    ap.add_argument("--keep2", type=int, default=TOP_K, help="两级网格保留的假设数")
    ap.add_argument("--sub-corners", type=int, default=0,
                    help="两级网格第一级只用前 N 个角点打分（0=全用）")
    ap.add_argument("--nomask", action="store_true",
                    help="加速路径④变体：零边框+钳位免掩码采样（默认关，需验收对照）")
    ap.add_argument("--numba", action="store_true",
                    help="粗搜用 Numba kernel（16–25×，与 numpy 参考实现一致，逐事件验收见 --check-numba）")
    ap.add_argument("--check-numba", type=int, default=0,
                    help="验收模式：对 N 个事件同时跑 numpy 与 numba，逐事件比对误差")
    args = ap.parse_args(argv)
    hier = (dict(yaw_coarse=args.yaw_coarse, pos_stride=args.pos_stride, keep=args.keep2,
                 sub_corners=args.sub_corners) if args.fast2 else None)
    dists = [int(x) for x in args.dists.split(",") if x.strip()]
    if args.check_numba:
        return check_numba(args, dists)
    allrows = []
    for s in args.seqs:
        corners = args.corners or default_corners(s, args.allow_legacy_corners)
        r = run_seq(s, dists, args.step, args.seed_a, args.seed_b, args.lam,
                    not args.no_fine, args.smoke, args.limit, jobs=args.jobs,
                    corners=corners, tag=args.tag, head_top=args.head_top, hier=hier,
                    fast32=args.fast32, nomask=args.nomask, numba=args.numba)
        if r:
            allrows += [{"seq": s, **x} for x in r]
    if allrows and len(args.seqs) > 1:
        print("\n=== 全部序列合并 ===")
        summarize(allrows)
    return 0


def check_numba(args, dists):
    """逐事件验收：numpy 参考实现 vs Numba kernel（同窗口、同参数）。

    为什么要单独写：Numba 版是**重写**的打分循环，它的正确性不该只靠"跑出来的指标差不多"。
    这里对每个事件同时跑两条路径，比 `err_pos/err_dir/fine` 与假设表是否一致。
    """
    env = Env(args.seqs[0], verbose=True, corners=args.corners)
    N = len(env.P)
    grid = list(range(0, max(1, N - 220), args.step))
    tasks = [(k0, D, s) for D in dists for k0 in grid for s in range(args.seed_a, args.seed_b + 1)]
    rng = np.random.default_rng(0)
    if len(tasks) > args.check_numba:
        tasks = [tasks[i] for i in np.sort(rng.choice(len(tasks), args.check_numba,
                                                      replace=False))]
    print("\n=== Numba vs numpy 粗搜逐事件验收（%d 个事件）===" % len(tasks))
    print("%-6s %-5s %-5s %12s %12s %12s %12s %10s" %
          ("k0", "D", "seed", "numpy err", "numba err", "numpy fine", "numba fine", "一致"))
    bad = 0
    for (k0, D, seed) in tasks:
        a = eval_one(env, k0, D, seed, lam=args.lam, do_fine=not args.no_fine, numba=False)
        b = eval_one(env, k0, D, seed, lam=args.lam, do_fine=not args.no_fine, numba=True)
        if a is None or b is None:
            continue
        same = (abs(a["err_dir"] - b["err_dir"]) < 1e-6
                and (np.isnan(a["fine"]) and np.isnan(b["fine"])
                     or abs(a["fine"] - b["fine"]) < 1e-6))
        bad += 0 if same else 1
        print("%-6d %-5d %-5d %12.4f %12.4f %12s %12s %10s"
              % (k0, D, seed, a["err_dir"], b["err_dir"],
                 ("%.4f" % a["fine"]) if not np.isnan(a["fine"]) else "--",
                 ("%.4f" % b["fine"]) if not np.isnan(b["fine"]) else "--",
                 "OK" if same else "DIFF"))
    print("不一致事件数：%d / %d" % (bad, len(tasks)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
