# -*- coding: utf-8 -*-
"""baseline_scan_context.py —— 基线 B4′：把 Scan Context 跑在**我们同样的累积窗口**上

为什么是这个实验（而不是拿 Li 论文的表来比）
--------------------------------------------
Li et al. 2024 是**单帧**方法；直接拿它的数字与我们的累积窗口比，会被质疑"你们只是走得久"。
本实验把**主流描述子（Scan Context）**放到**与我们完全相同的输入**上，从而把两件事分开：

  · 输入预算（累积窗口）—— 两边相同；
  · 描述子/推断方式 —— SC 检索 vs 本文的"批量打分 + 墙架方向指纹"。

若 SC 在同一窗口下也接近我们的成绩 → 诚实结论是"**累积与自停是主因，描述子次要**"；
若明显更低 → 才能主张我们的几何+指纹方案本身有价值。

实现口径（尽量对 SC 公平）
--------------------------
1. **同一观测输入**：直接用 `exp_closed_loop` 用的同一个窗口切分（`window_split`），
   即 k0 车体系里聚簇后的墙角云 `pos[M,2]` —— 与本文粗搜吃的输入**逐字节相同**。
2. **忠实于 SC 的定义**：环×扇区占用描述子（radial × azimuth bins）。
   注意：SC 原本按 bin 内最大高度编码，而 OSM 是 2D、无高度，因此按 Li et al. 自己也指出的
   那样，SC 在此退化为**存在性（占用）描述子**。这里就用占用，且不做任何"改良"。
3. **标准检索流程**：离线按位姿网格（`--grid` 米 × `--yaw-step` 度）把地图渲染成描述子库，
   在线用余弦距离检索 top-k，再对候选做**与本文相同的细精修**（`RC.fine_refine`）。
   报告两种口径：`top1`（标准做法：只用检索第一名）与 `topk`（精修前 k 名后按精修似然取最好，
   与本文"top-10 里挑一个"的处理对称）。
4. **同一评价**：同锚点、同种子、同阶梯 D、同判据 Rt≤2 m（与 `ideal_stop_curve.py` 一致）。

用法：
    python tools/baseline_scan_context.py --seqs 00 --dists 60,100,200 --step 150
    python tools/baseline_scan_context.py --seqs 07 --dists 60 --n-anchors 1 --smoke
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import reloc_coldstart as RC          # noqa: E402
from exp_confident_stop import window_split, ladder_k1   # noqa: E402

DK = os.path.join(ROOT, "data", "kitti")
COLS = ["seq", "k0", "seed", "D", "dist_m", "n", "err_top1", "err_topk",
        "err_top1_coarse", "db_poses", "sec_build", "sec_query"]


# ----------------------------------------------------------------- Scan Context
def sc_desc(pts, n_r=20, n_s=60, l_max=50.0, r_min=1.0):
    """环×扇区**占用**描述子（SC 在无高度地图上的退化形式）。

    pts: (M,2) 车体系墙角坐标；返回 (n_r*n_s,) 的 uint8（0/1）。
    越界与过近的点丢弃（SC 标准里也是这样处理无效点的）。
    """
    r = np.hypot(pts[:, 0], pts[:, 1])
    m = (r >= r_min) & (r < l_max)
    if not np.any(m):
        return np.zeros(n_r * n_s, np.uint8)
    rr, pp = r[m], pts[m]
    az = np.arctan2(pp[:, 1], pp[:, 0])                 # -pi..pi
    ri = np.clip((rr / l_max * n_r).astype(np.int32), 0, n_r - 1)
    si = np.clip(((az + np.pi) / (2 * np.pi) * n_s).astype(np.int32), 0, n_s - 1)
    d = np.zeros((n_r, n_s), np.uint8)
    d[ri, si] = 1
    return d.ravel()


def build_db(env, grid=4.0, yaw_step=10.0, n_r=20, n_s=60, l_max=50.0, verbose=True):
    """离线库：把 OSM 地图按位姿网格"渲染"成描述子。

    位置取自本文的 2 m 可行驶候选格点，按 `grid` 抽稀；航向均匀分箱。
    对每个位置只做**一次** KD 邻域查询，然后对该位置的所有航向做旋转+分箱（省掉 36 倍查询）。
    """
    t0 = time.time()
    step_cells = max(1, int(round(grid / 2.0)))          # 候选格点是 2 m 间距
    cells = np.stack([env.cx, env.cy], 1)[::step_cells]
    yaws = np.deg2rad(np.arange(0.0, 360.0, yaw_step))
    tree = env.map_tree
    descs = np.zeros((len(cells) * len(yaws), n_r * n_s), np.uint8)
    poses = np.zeros((len(cells) * len(yaws), 3))
    k = 0
    for i, c in enumerate(cells):
        idx = tree.query_ball_point(c, l_max)
        if not idx:
            k += len(yaws)
            continue
        pts = env.map[np.asarray(idx), :2] - c        # 相对位置（世界系）
        for y in yaws:
            cth, sth = np.cos(-y), np.sin(-y)          # 世界→车体
            body = np.stack([cth * pts[:, 0] - sth * pts[:, 1],
                             sth * pts[:, 0] + cth * pts[:, 1]], 1)
            descs[k] = sc_desc(body, n_r, n_s, l_max)
            poses[k] = (c[0], c[1], y)
            k += 1
        if verbose and (i + 1) % 1000 == 0:
            print("    库构建 %d/%d 位置（%.0fs）" % (i + 1, len(cells), time.time() - t0),
                  flush=True)
    descs = descs[:k]
    poses = poses[:k]
    norms = np.linalg.norm(descs.astype(np.float32), axis=1)
    norms[norms == 0] = 1.0
    if verbose:
        print("  [SC] 描述子库 %d 个位姿（网格 %.0f m × %.0f°，%d×%d 环扇区），构建 %.0fs"
              % (len(poses), grid, yaw_step, n_r, n_s, time.time() - t0))
    return poses, descs, norms


def query_topk(desc, poses, descs, norms, k=10, chunk=20000):
    """余弦距离检索 top-k（标准 SC 的匹配方式）。

    **必须分块**：描述子库是 (N_pose, 1200) 的 uint8，整块 `astype(float32)` 会产生
    ~1 GB 临时数组（本轮冒烟测试就卡在这里）。分块后峰值内存只与 chunk 有关。
    """
    qf = desc.astype(np.float32)
    dn = float(np.linalg.norm(qf)) or 1.0
    sim = np.empty(len(descs), np.float32)
    for i in range(0, len(descs), chunk):
        blk = descs[i:i + chunk].astype(np.float32)
        sim[i:i + chunk] = (blk @ qf) / (norms[i:i + chunk] * dn)
    if k >= len(sim):
        order = np.argsort(-sim)
    else:
        idx = np.argpartition(-sim, k)[:k]
        order = idx[np.argsort(-sim[idx])]
    return order, sim[order]


def sc_single_frame(env, k, n_r, n_s, l_max):
    """单帧查询用的观测（SC 的**原本用法**：一次 360° 扫描）。

    为什么要这个模式：把"累积 60 m 的 swath"当查询喂给 SC 是**跨域**的 ——
    SC 的环×扇区布局假设传感器看的是附近的 360° 邻域，而累积点云在车体系里横跨 60 m。
    因此必须先用**单帧**验证实现是否忠实（能否复现文献里 SC 的 ~15–20%），
    再用 swath 说明"描述子检索不能直接搬到累积输入上"。
    """
    b = env.body[env.frame == k][:, :2]
    return b if len(b) else np.zeros((0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["00"])
    ap.add_argument("--dists", default="30,45,60,90,120,150,200,250")
    ap.add_argument("--step", type=int, default=150)
    ap.add_argument("--n-anchors", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--grid", type=float, default=4.0, help="库的位置网格（米）")
    ap.add_argument("--yaw-step", type=float, default=10.0, help="库的航向步长（度）")
    ap.add_argument("--n-r", type=int, default=20)
    ap.add_argument("--n-s", type=int, default=60)
    ap.add_argument("--l-max", type=float, default=50.0)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="只跑 1 个锚点 1 个种子，快速验证")
    ap.add_argument("--single-every", type=int, default=0,
                    help=">0 时进入**单帧**模式：每 N 帧用一次单帧观测做 SC 检索（SC 原本用法，"
                         "用于验证实现是否忠实、并与文献里 SC 的单帧成绩对照）")
    ap.add_argument("--single-out", default=os.path.join(DK, "baseline_scan_context_single.csv"))
    ap.add_argument("--out", default=os.path.join(DK, "baseline_scan_context.csv"))
    a = ap.parse_args()
    dists = [int(x) for x in a.dists.split(",") if x.strip()]
    if a.smoke:
        a.n_anchors, a.seeds = 1, 1

    write_header = not os.path.exists(a.out)
    fh = open(a.out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
    if write_header:
        w.writeheader()
    print("输出：%s" % a.out)

    for seq in a.seqs:
        corners = RC.default_corners(seq)
        env = RC.Env(seq, verbose=True, corners=corners)
        t0 = time.time()
        poses, descs, norms = build_db(env, a.grid, a.yaw_step, a.n_r, a.n_s, a.l_max)
        sec_build = time.time() - t0
        N = len(env.P)
        # ---- 单帧模式（SC 的原本用法）：逐帧检索，用于验证实现 / 对照文献 ----
        if a.single_every > 0:
            cols = ["seq", "k", "err_top1", "err_topk", "n_obs"]
            newf = not os.path.exists(a.single_out)
            f2 = open(a.single_out, "a", newline="", encoding="utf-8")
            w2 = csv.DictWriter(f2, fieldnames=cols)
            if newf:
                w2.writeheader()
            for k in range(0, N - 1, a.single_every):
                q_pos = sc_single_frame(env, k, a.n_r, a.n_s, a.l_max)
                if len(q_pos) < 2:
                    continue
                q = sc_desc(q_pos, a.n_r, a.n_s, a.l_max)
                order, _sim = query_topk(q, poses, descs, norms, a.topk)
                p1 = poses[order[0]]
                r1 = RC.fine_refine(env, q_pos, p1[0], p1[1], p1[2])
                e1 = float(np.hypot(r1[0] - env.P[k, 0], r1[1] - env.P[k, 1]))
                ebest = e1
                bl = RC.v8_loglike(env, q_pos, r1[0], r1[1], r1[2])
                for j in order[1:]:
                    pj = poses[j]
                    rj = RC.fine_refine(env, q_pos, pj[0], pj[1], pj[2])
                    ll = RC.v8_loglike(env, q_pos, rj[0], rj[1], rj[2])
                    if ll > bl:
                        bl = ll
                        ebest = float(np.hypot(rj[0] - env.P[k, 0], rj[1] - env.P[k, 1]))
                w2.writerow({"seq": seq, "k": k, "err_top1": e1, "err_topk": ebest,
                             "n_obs": len(q_pos)})
                f2.flush()
                if k % (a.single_every * 20) == 0:
                    print("  [single] seq%s k=%-5d n_obs=%-3d top1 %8.2f m" % (seq, k, len(q_pos), e1),
                          flush=True)
            f2.close()
            print("  [SC 单帧] 结果 -> %s" % a.single_out)
            continue
        grid = list(range(0, max(1, N - 220), a.step))
        picks = sorted({grid[i] for i in np.linspace(0, len(grid) - 1, a.n_anchors)
                        .astype(int)})
        for k0 in picks:
            for seed in range(1, a.seeds + 1):
                for D in dists:
                    k1 = ladder_k1(env, k0, D, seed)
                    if k1 is None:
                        continue
                    tq = time.time()
                    # 注意：window_split 的前两个返回值是 (点云, 墙架角) **元组**，
                    # 必须这样解包；写错会让 pos 变成 2 元素元组、被下面的 len<4 静默跳过
                    # （本轮真实踩到：全程退出码 0、结果表一行都没有）
                    (pa, ta), (pb, tb), truth, _path, _pt = window_split(env, k0, k1, seed)
                    pos = np.vstack([pa, pb]) if len(pb) else pa
                    if len(pos) < 4:
                        print("  [warn] k0=%d seed%d D=%d 窗口角点仅 %d 个，跳过"
                              % (k0, seed, D, len(pos)), flush=True)
                        continue
                    q = sc_desc(pos, a.n_r, a.n_s, a.l_max)
                    order, _sim = query_topk(q, poses, descs, norms, a.topk)
                    # top1：标准做法（只用检索第一名）
                    p1 = poses[order[0]]
                    r1 = RC.fine_refine(env, pos, p1[0], p1[1], p1[2])
                    e1c = float(np.hypot(p1[0] - truth[0], p1[1] - truth[1]))
                    e1 = float(np.hypot(r1[0] - truth[0], r1[1] - truth[1]))
                    # topk：精修前 k 名后按精修似然取最好（与本文 top-10 挑一个 对称）
                    best_ll = RC.v8_loglike(env, pos, r1[0], r1[1], r1[2])
                    ebest, ebest_c = e1, e1c
                    for j in order[1:]:
                        pj = poses[j]
                        rj = RC.fine_refine(env, pos, pj[0], pj[1], pj[2])
                        ll = RC.v8_loglike(env, pos, rj[0], rj[1], rj[2])
                        if ll > best_ll:
                            best_ll = ll
                            ebest = float(np.hypot(rj[0] - truth[0], rj[1] - truth[1]))
                            ebest_c = float(np.hypot(pj[0] - truth[0], pj[1] - truth[1]))
                    sec_q = time.time() - tq
                    w.writerow({"seq": seq, "k0": k0, "seed": seed, "D": D,
                                "dist_m": env.dr_distance(k0, k1, seed), "n": len(pos),
                                "err_top1": e1, "err_topk": ebest,
                                "err_top1_coarse": e1c, "db_poses": len(poses),
                                "sec_build": sec_build, "sec_query": sec_q})
                    fh.flush()
                    print("  k0=%-5d seed%d D=%-4d n=%-3d | SC top1 %8.2f m | top%d %8.2f m | %.2fs"
                          % (k0, seed, D, len(pos), e1, a.topk, ebest, sec_q), flush=True)
    fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
