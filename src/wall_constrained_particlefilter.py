# -*- coding: utf-8 -*-
"""wall_constrained_particlefilter.py —— 把"角点 x 墙段"乘积约束接进粒子滤波

依据（EXPERIMENTS.md §12–§13）
-----------------------------
四轮验证里唯一正收益的方向：**角点约束 x 墙段(距离+法向)约束** 的乘积
把"真值位姿 vs 随机位姿"的判别力从 SNR 25.5x 抬到 112.3x。
机制：角点擅长排除远处，墙段擅长排除"隔壁平行街"这类近处别解。

本文件把墙段约束作为**附加似然因子**接进现有追踪器（不改动原有角点模型）：
    w_i  <-  w_i * [ 角点似然(上游实现) ] * [ 墙段因子 ]^beta
墙段因子 = 本帧墙面点的"距离 <= d 且 法向一致 <= ang"内点比例（属于 [0,1]）。


实现要点
--------
1. 墙面点/法向**离线预计算**（`tools/prep_wall_obs.py`）：法向来自邻域 PCA，是点云的
   内蕴量、**与位姿无关**，所以每帧只算一次；在线只做 2D 变换 + 栅格采样。
2. 墙段场**烘成栅格**（`_build_raster`）：先按包围盒剪裁墙段，再 0.5 m 采样成点，
   用 KDTree 生成"到最近墙段距离"与"该段法向"两张图；在线每个粒子只做 4 邻域双线性采样。
   这是把该约束做到可用的关键 —— 直接按 (粒子 x 点 x 段) 算距离张量会慢 1~2 个数量级。
   栅格分辨率必须 <= 0.25 m：用 1.0 m 时距离被量化到"最近墙段"、梯度失去单调性，
   实测会让粒子发散（mean 8.0 -> 19.3 m）。
3. 栅格带缓存：粒子群移动超过 `raster_rebuild_dist`（60 m，栅格半径 130 m）才重建。
4. 道路先验按 v8 口径**软化**：v8 是"离可行驶面 > ROAD_TH 时似然乘 0.10"的硬罚，
   上游 `road_factor` 用 exp(-k*depth) 是给"建筑占用"设计的；把"到道路距离"当 depth 喂进去
   在离路 10 m 处就是 e^-20，会把粒子全压死（实测有害），故这里覆盖成平滑版本。

用法
----
    from wall_constrained_particlefilter import WallConstrainedPF, load_wall_obs, prep_segments
    obs = load_wall_obs(npz_path)
    seg_geo = prep_segments(segments)
    pf = WallConstrainedPF(..., wall_obs=obs, seg_geo=seg_geo, wall_beta=1.0, wall_d=2.0)
    pf.set_frame(k)
    pf.update_motion(...); pf.update_measurement(corners)
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

import road_constrained_particlefilter as rcpf
from road_constrained_particlefilter import bilinear


def prep_segments(seg):
    """地图墙段 -> 几何字典（端点/切向/法向/长度/KDTree/原始段）。"""
    seg = np.asarray(seg, dtype=float)
    A, B = seg[:, :2], seg[:, 2:]
    e = B - A
    L = np.linalg.norm(e, axis=1)
    L[L < 1e-9] = 1e-9
    u = e / L[:, None]
    n = np.stack([-u[:, 1], u[:, 0]], axis=1)      # 左法向
    mid = 0.5 * (A + B)
    return {"A": A, "B": B, "e": e, "L": L, "L2": (L ** 2)[:, None], "u": u, "n": n,
            "mid": mid, "tree": cKDTree(mid), "K": len(A), "seg": seg}


def load_wall_obs(path):
    """读 `prep_wall_obs.py` 的输出，返回 dict(frame -> (pts (m,2), nrm (m,2)))。"""
    z = np.load(path)
    frames, off = z["frame"], z["off"]
    pts, nrm = z["pts"], z["nrm"]
    out = {}
    for i, k in enumerate(frames):
        s, e = int(off[i]), int(off[i + 1])
        out[int(k)] = (pts[s:e], nrm[s:e])
    return out


class WallConstrainedPF(rcpf.RoadConstrainedParticleFilter):
    """在道路约束 PF 上再加一路墙段(距离+法向)似然因子。"""

    def __init__(self, *a, wall_obs=None, seg_geo=None, wall_beta=1.0, wall_d=2.0,
                 wall_ang_deg=30.0, wall_max_pts=160, wall_floor=1e-3,
                 road_th=2.0, road_pen=0.10, road_soft=1.5,
                 raster_r=130.0, raster_res=0.25, raster_rebuild_dist=60.0,
                 use_raster=False, wall_r=100.0, **kw):
        super().__init__(*a, **kw)
        self.wall_obs = wall_obs or {}
        self.seg_geo = seg_geo
        self.wall_beta = float(wall_beta)
        self.wall_d = float(wall_d)
        self.wall_cos = float(np.cos(np.radians(wall_ang_deg)))
        self.wall_max_pts = int(wall_max_pts)
        self.wall_floor = float(wall_floor)
        # 道路先验（软化版，见文件头说明）
        self.road_th = float(road_th)
        self.road_pen = float(road_pen)
        self.road_soft = float(road_soft)
        # 墙段栅格
        self.raster_r = float(raster_r)
        self.raster_res = float(raster_res)
        self.raster_rebuild_dist = float(raster_rebuild_dist)
        self.use_raster = bool(use_raster)
        self._wall_r = float(wall_r)
        self._raster = None
        self._raster_center = (0.0, 0.0)
        self._pts = None
        self._nrm = None
        self._frame = None
        self.last_wall = {}

    # ---------------------------------------------------------------- 道路先验
    def road_factor(self, p_w):
        """离可行驶道路越远，似然打折越狠（v8 是硬罚 0.10，这里是平滑版本）。"""
        if self.road is None or p_w.shape[0] == 0:
            return np.ones(p_w.shape[0])
        d = bilinear(self.road["inside"], self.road["origin"], self.road["res"], p_w[:, :2])
        t = np.clip((d - self.road_th) / max(self.road_soft, 1e-6), 0.0, 1.0)
        return self.road_pen + (1.0 - self.road_pen) * (1.0 - t) ** 2

    # ---------------------------------------------------------------- 每帧观测
    def set_frame(self, k):
        """换到第 k 帧的墙面观测（抽稀到 wall_max_pts 个，控制似然计算量）。"""
        got = self.wall_obs.get(int(k))
        if got is None:
            self._frame, self._pts, self._nrm = int(k), None, None
            return
        pts, nrm = got
        if len(pts) > self.wall_max_pts:
            idx = np.linspace(0, len(pts) - 1, self.wall_max_pts).astype(np.int64)
            pts, nrm = pts[idx], nrm[idx]
        self._frame = int(k)
        self._pts = np.asarray(pts, dtype=np.float64)
        self._nrm = np.asarray(nrm, dtype=np.float64)

    # ---------------------------------------------------------------- 墙段栅格
    def _build_raster(self, center):
        """烘"到最近墙段距离 + 该段法向"两张栅格（center +- raster_r）。

        必须先剪裁墙段再采样：否则每次要对全走廊 9464 条段做采样，构建耗时占大头。
        """
        sg = self.seg_geo
        seg = sg["seg"]
        r, res = self.raster_r, self.raster_res
        lo = np.array([center[0] - r - 5, center[1] - r - 5])
        hi = np.array([center[0] + r + 5, center[1] + r + 5])
        smin = np.minimum(seg[:, :2], seg[:, 2:])
        smax = np.maximum(seg[:, :2], seg[:, 2:])
        keep = np.all(smax >= lo, axis=1) & np.all(smin <= hi, axis=1)
        S = seg[keep]
        if len(S) == 0:
            return None
        # 段按 0.5 m 采样成点
        step = 0.5
        chunks = []
        for a, b in zip(S[:, :2], S[:, 2:]):
            L = float(np.hypot(*(b - a)))
            n = max(2, int(L / step) + 1)
            t = np.linspace(0.0, 1.0, n)[:, None]
            chunks.append(a[None, :] * (1 - t) + b[None, :] * t)
        Pw = np.vstack(chunks)
        # 每个采样点归属最近段 -> 取该段法向
        owner = cKDTree(0.5 * (S[:, :2] + S[:, 2:])).query(Pw, k=1)[1]
        e = S[:, 2:] - S[:, :2]
        L = np.linalg.norm(e, axis=1)
        L[L < 1e-9] = 1e-9
        u = e / L[:, None]
        n_seg = np.stack([-u[:, 1], u[:, 0]], axis=1)
        nrm_seg = n_seg[owner]

        W = int(np.ceil(2 * r / res)) + 1
        X = center[0] - r + np.arange(W) * res
        Y = center[1] - r + np.arange(W) * res
        GX, GY = np.meshgrid(X, Y)
        d, idx = cKDTree(Pw).query(np.stack([GX.ravel(), GY.ravel()], axis=1),
                                   k=1, workers=-1)
        return {"x0": float(X[0]), "y0": float(Y[0]), "res": float(res), "W": W,
                "dist": d.reshape(W, W).astype(np.float32),
                "nx": nrm_seg[idx, 0].reshape(W, W).astype(np.float32),
                "ny": nrm_seg[idx, 1].reshape(W, W).astype(np.float32)}

    @staticmethod
    def _sample(field, x0, y0, res, qx, qy):
        """双线性采样（越界返回 NaN）。"""
        W = field.shape[0]
        fx = (qx - x0) / res
        fy = (qy - y0) / res
        ok = (fx >= 0) & (fx <= W - 1) & (fy >= 0) & (fy <= W - 1)
        out = np.full(len(qx), np.nan)
        if not ok.any():
            return out
        x, y = fx[ok], fy[ok]
        ix = np.clip(np.floor(x).astype(np.int64), 0, W - 2)
        iy = np.clip(np.floor(y).astype(np.int64), 0, W - 2)
        dx, dy = x - ix, y - iy
        v = (field[iy, ix] * (1 - dx) * (1 - dy) + field[iy, ix + 1] * dx * (1 - dy)
             + field[iy + 1, ix] * (1 - dx) * dy + field[iy + 1, ix + 1] * dx * dy)
        out[ok] = v
        return out

    # ---------------------------------------------------------------- 墙段因子（精确）
    def _wall_factor_exact(self, poses):
        """按 (粒子 x 点 x 段) 精确算距离与法向一致性。

        这是 §12 验证过的口径，端到端实测有效（mean 7.01 -> 1.49 m）。
        代价约 1.2 s/帧（1200 粒子 x 70 点），是当前默认实现。
        注意：不要用"最近墙段栅格"替代它 —— 栅格化会把距离量化到最近段、
        使因子系统性偏低（0.786 vs 0.857）并破坏梯度，实测会让粒子发散。
        """
        sg = self.seg_geo
        A, e, L2, n_map, tree = sg["A"], sg["e"], sg["L2"], sg["n"], sg["tree"]
        A_dot_e = np.einsum("ki,ki->k", A, e)
        pts, nrm = self._pts, self._nrm
        pp = np.asarray(poses)
        if pp.ndim == 3:
            xy = pp[:, :2, 3]
            yaw = np.arctan2(pp[:, 1, 0], pp[:, 0, 0])
        else:
            xy, yaw = pp[:, :2], pp[:, 2]
        out = np.zeros(len(poses))
        for i in range(len(poses)):
            c, s = np.cos(yaw[i]), np.sin(yaw[i])
            qx = xy[i, 0] + c * pts[:, 0] - s * pts[:, 1]
            qy = xy[i, 1] + s * pts[:, 0] + c * pts[:, 1]
            nx = c * nrm[:, 0] - s * nrm[:, 1]
            ny = s * nrm[:, 0] + c * nrm[:, 1]
            cand = tree.query_ball_point(xy[i], self._wall_r)
            if len(cand) == 0:
                out[i] = self.wall_floor
                continue
            cand = np.asarray(cand)
            ec, L2c = e[cand], L2[cand].ravel()
            t = (qx[:, None] * ec[None, :, 0] + qy[:, None] * ec[None, :, 1]
                 - A_dot_e[cand][None, :]) / L2c[None, :]
            tc = np.clip(t, 0.0, 1.0)
            px = A[cand][None, :, 0] + tc * ec[None, :, 0]
            py = A[cand][None, :, 1] + tc * ec[None, :, 1]
            dist = np.hypot(qx[:, None] - px, qy[:, None] - py)
            cosn = np.abs(nx[:, None] * n_map[cand][None, :, 0]
                          + ny[:, None] * n_map[cand][None, :, 1])
            ok = (dist <= self.wall_d) & (cosn >= self.wall_cos)
            out[i] = float(np.any(ok, axis=1).mean())
        return np.maximum(out, self.wall_floor)

    # ---------------------------------------------------------------- 墙段因子（入口）
    def wall_factor(self, poses):
        """poses: (P,4,4) 或 (P,3)[x,y,yaw] -> (P,) 内点比例（属于 [0,1]）。"""
        if self._pts is None or len(self._pts) == 0 or self.seg_geo is None:
            return np.ones(len(poses))
        if self.use_raster:
            return self._wall_factor_raster(poses)
        return self._wall_factor_exact(poses)

    # ---------------------------------------------------------------- 墙段因子（栅格，可选）
    def _wall_factor_raster(self, poses):
        pp = np.asarray(poses)
        xy = pp[:, :2, 3] if pp.ndim == 3 else pp[:, :2]
        center = xy.mean(axis=0)
        if (self._raster is None
                or np.hypot(center[0] - self._raster_center[0],
                            center[1] - self._raster_center[1]) > self.raster_rebuild_dist):
            self._raster = self._build_raster(center)
            self._raster_center = (float(center[0]), float(center[1]))
        R = self._raster
        if R is None:
            return np.full(len(poses), self.wall_floor)
        x0, y0, res = R["x0"], R["y0"], R["res"]
        pts, nrm = self._pts, self._nrm
        out = np.zeros(len(poses))
        for i in range(len(poses)):
            yaw = (float(np.arctan2(pp[i, 1, 0], pp[i, 0, 0])) if pp.ndim == 3
                   else float(pp[i, 2]))
            c, s = np.cos(yaw), np.sin(yaw)
            qx = xy[i, 0] + c * pts[:, 0] - s * pts[:, 1]
            qy = xy[i, 1] + s * pts[:, 0] + c * pts[:, 1]
            dd = self._sample(R["dist"], x0, y0, res, qx, qy)
            mx = self._sample(R["nx"], x0, y0, res, qx, qy)
            my = self._sample(R["ny"], x0, y0, res, qx, qy)
            nn = np.hypot(mx, my) + 1e-9
            lx = c * nrm[:, 0] - s * nrm[:, 1]
            ly = s * nrm[:, 0] + c * nrm[:, 1]
            cosn = np.abs((lx * mx + ly * my) / nn)
            ok = np.isfinite(dd) & (dd <= self.wall_d) & (cosn >= self.wall_cos)
            out[i] = float(ok.mean())
        return np.maximum(out, self.wall_floor)

    # ---------------------------------------------------------------- 观测更新
    def update_measurement(self, poleparams, resample=True):
        """先走上游（角点/道路/建筑占用）更新，再乘墙段因子，最后归一化 + 重采样。"""
        super().update_measurement(poleparams, resample=False)
        if self._pts is not None and len(self._pts):
            f = self.wall_factor(self.particles)
            self.weights *= np.power(f, self.wall_beta)
            wsum = float(self.weights.sum())
            if not np.isfinite(wsum) or wsum <= 0:
                self.weights[:] = 1.0 / self.count
            else:
                self.weights /= wsum
            self.last_wall = {"frac_mean": float(f.mean()),
                              "frac_med": float(np.median(f)),
                              "frac_zero": float(np.mean(f <= self.wall_floor * 1.01))}
        if resample and self.neff < self.minneff:
            self.resample()
