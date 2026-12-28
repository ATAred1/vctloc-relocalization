# -*- coding: utf-8 -*-
"""baseline_multistart_icp.py —— 基线 B2：多起点 ICP 全局配准

为什么它是"该做的那一类"基线
----------------------------
ICP 不需要描述子，只需要**点集**，因此它是唯一真正适用于我们这种**稀疏墙角点云**的经典配准方法
（B4′ 已证明 Scan Context 在 4–5 点/帧的观测上无法工作）。

口径（与本文只差"推断方式"，与 B1/B4′ 保持同一套）
---------------------------------------------------
* 输入：与本文**逐字节相同**的窗口点云 `pos[M,2]`（k0 车体系，0.8 m 聚簇后的墙角）。
* 目标：OSM 地图墙角点集（同一份 `karlsruhe_polemeans.npz`，同一棵 KD 树）。
* 初值：**均匀多起点** —— 全城可行驶 2 m 格点按 `--start-grid` 抽稀 × 航向 `--start-yaw` 分箱。
  这与本文粗搜的候选空间同源，但 ICP 只用**几何残差**，不用打分场、不用方向指纹、不用道路先验。
* 两阶段（经典 sample-and-refine）：① 全部起点各做 1 次 ICP 迭代算残差 → 取残差最好的 `--topk` 个；
  ② 对 top-k 跑满 `--iters` 次迭代 → 取残差最小者作为输出。
* 评价：同锚点、同阶梯 D、同判据 Rt≤2 m（与 `ideal_stop_curve.py` / 本文表一致）。

用法：
    python tools/baseline_multistart_icp.py --seqs 07 --dists 60 --smoke
    python tools/baseline_multistart_icp.py --seqs 00 --dists 60,100,200 --step 150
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
COLS = ["seq", "k0", "seed", "D", "dist_m", "n", "n_starts", "err_icp", "err_icp_top1start",
        "res_best", "sec"]


def make_starts(env, grid=4.0, yaw_step=30.0):
    """均匀多起点：全城可行驶 2 m 候选格点按 grid 抽稀 × 航向分箱。"""
    step_cells = max(1, int(round(grid / 2.0)))
    cells = np.stack([env.cx, env.cy], 1)[::step_cells]
    yaws = np.deg2rad(np.arange(0.0, 360.0, yaw_step))
    X = np.repeat(cells[:, 0], len(yaws))
    Y = np.repeat(cells[:, 1], len(yaws))
    T = np.tile(yaws, len(cells))
    return np.stack([X, Y, T], 1)


def _procrustes(a, b, w=None):
    """2D 刚体配准（源 a → 目标 b），返回 (theta, R, t)。a/b 形状 (K,M,2)。

    ⚠️ 权重必须同时作用在**质心**和**旋转的叉积/点积求和**上。
    第一版只对质心加权、求和仍是无权的，结果 40% 的错配点直接把旋转带偏 ——
    从**真值位姿**出发 ICP 都会发散（残差顶到门限 3.0）。这是本轮自查抓到的 bug。
    """
    if w is None:
        ca, cb = a.mean(1, keepdims=True), b.mean(1, keepdims=True)
        ww = np.ones(a.shape[:2])
    else:
        ww = w.astype(float)
        sw = np.maximum(ww.sum(1, keepdims=True), 1e-9)[..., None]
        ca = (a * ww[..., None]).sum(1, keepdims=True) / sw
        cb = (b * ww[..., None]).sum(1, keepdims=True) / sw
    a0, b0 = a - ca, b - cb
    num = np.sum(ww * (a0[..., 0] * b0[..., 1] - a0[..., 1] * b0[..., 0]), axis=1)
    den = np.sum(ww * (a0[..., 0] * b0[..., 0] + a0[..., 1] * b0[..., 1]), axis=1)
    th = np.arctan2(num, den)
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    t = cb[:, 0] - np.stack([c[:, 0] * ca[:, 0, 0] - s[:, 0] * ca[:, 0, 1],
                             s[:, 0] * ca[:, 0, 0] + c[:, 0] * ca[:, 0, 1]], 1)
    return th, c, s, t


def icp_from_poses(pts, poses, tree, iters=20, d_max=3.0, chunk=40000):
    """对一批起点做 ICP，返回 (poses_new, residual)。

    **必须分块**：起点数可达 47 万（2 m × 10°），若一次算完，
    `(K,M,2)` 的中间数组会到 2 GB 量级（本轮真实 OOM：`Unable to allocate 115 MiB ... (320758, 47)`）。
    分块后峰值内存只与 chunk 有关，且对结果没有影响。
    """
    K = len(poses)
    out = np.empty((K, 3), float)
    res = np.empty(K, float)
    for s in range(0, K, chunk):
        e = min(K, s + chunk)
        out[s:e], res[s:e] = _icp_chunk(pts, poses[s:e], tree, iters, d_max)
    return out, res


def _icp_chunk(pts, P0, tree, iters, d_max):
    pts32 = pts.astype(np.float32)
    M = len(pts32)
    K = len(P0)
    th = P0[:, 2].astype(np.float32).copy()
    tx, ty = P0[:, 0].astype(np.float32).copy(), P0[:, 1].astype(np.float32).copy()
    res = np.full(K, np.inf, np.float32)
    alive = np.ones(K, bool)
    for _ in range(iters):
        if not alive.any():
            break
        idx = np.where(alive)[0]
        c, s = np.cos(th[idx])[:, None], np.sin(th[idx])[:, None]
        # 变换源点云到地图系： (K,M)
        wx = tx[idx][:, None] + c * pts32[None, :, 0] - s * pts32[None, :, 1]
        wy = ty[idx][:, None] + s * pts32[None, :, 0] + c * pts32[None, :, 1]
        q = np.stack([wx.ravel(), wy.ravel()], 1)
        d, j = tree.query(q, k=1, distance_upper_bound=d_max, workers=-1)
        nx, ny = wx.shape
        d2 = d.reshape(nx, ny).astype(np.float32)
        jj = j.reshape(nx, ny)
        w = np.isfinite(d2) & (jj < len(tree.data))
        res[idx] = np.where(w, d2, d_max).mean(1)
        good = w.any(1) & (w.sum(1) >= 4)
        if not good.any():
            break
        gi = np.where(good)[0]
        # 只对"有对应点"的起点做 Procrustes，且目标点就地取
        a = np.stack([wx[gi], wy[gi]], -1).astype(np.float64)      # (g,M,2)
        b = np.zeros_like(a)
        wi = w[gi]
        src = np.broadcast_to(np.arange(ny), (len(gi), ny))
        b[wi] = tree.data[jj[gi][wi]].astype(np.float64)
        th_i, _ci, _si, ti = _procrustes(a, b, wi.astype(float))
        ci, si = np.cos(th_i), np.sin(th_i)
        txn = ci * tx[idx[gi]] - si * ty[idx[gi]] + ti[:, 0]
        tyn = si * tx[idx[gi]] + ci * ty[idx[gi]] + ti[:, 1]
        tx[idx[gi]], ty[idx[gi]] = txn, tyn
        th[idx[gi]] = th[idx[gi]] + th_i
        alive[idx[~good]] = False
    out = np.stack([tx, ty, th], 1)
    # 用最终位姿重算残差
    c, s = np.cos(out[:, 2])[:, None], np.sin(out[:, 2])[:, None]
    wx = out[:, 0][:, None] + c * pts[None, :, 0] - s * pts[None, :, 1]
    wy = out[:, 1][:, None] + s * pts[None, :, 0] + c * pts[None, :, 1]
    q = np.stack([wx.ravel(), wy.ravel()], 1)
    d, j = tree.query(q, k=1, distance_upper_bound=d_max, workers=-1)
    dd = np.where(np.isfinite(d.reshape(len(out), -1)), d.reshape(len(out), -1), d_max)
    return out, dd.mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["00"])
    ap.add_argument("--dists", default="60,100,200")
    ap.add_argument("--step", type=int, default=150)
    ap.add_argument("--n-anchors", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--start-grid", type=float, default=4.0)
    ap.add_argument("--start-yaw", type=float, default=30.0)
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--d-max", type=float, default=3.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=os.path.join(DK, "baseline_multistart_icp.csv"))
    a = ap.parse_args()
    dists = [int(x) for x in a.dists.split(",") if x.strip()]
    if a.smoke:
        a.n_anchors, a.seeds = 1, 1
        dists = dists[:1]

    write_header = not os.path.exists(a.out)
    # 断点续跑：跳过已有 (seq,k0,seed,D)。不跳过的话，重跑会把同一条事件
    # 再追加一遍 —— 统计里被算两次、n 被虚增（本轮 seq07 进程中途退出后真实踩到）。
    done = set()
    if not write_header:
        try:
            for r0 in csv.DictReader(open(a.out, encoding="utf-8")):
                if r0.get("seq"):
                    done.add((r0["seq"], int(r0["k0"]), int(float(r0["seed"])),
                              int(round(float(r0["D"])))))
        except Exception:                                    # noqa: BLE001
            pass
    fh = open(a.out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
    if write_header:
        w.writeheader()
    print("输出：%s（已有 %d 个事件，将跳过）" % (a.out, len(done)))

    for seq in a.seqs:
        env = RC.Env(seq, verbose=True, corners=RC.default_corners(seq))
        tree = env.map_tree
        starts = make_starts(env, a.start_grid, a.start_yaw)
        N = len(env.P)
        grid = list(range(0, max(1, N - 220), a.step))
        picks = sorted({grid[i] for i in np.linspace(0, len(grid) - 1, a.n_anchors)
                        .astype(int)})
        print("[seq%s] 起点 %d 个（%g m × %g°）；锚点 %s" %
              (seq, len(starts), a.start_grid, a.start_yaw, picks))
        for k0 in picks:
            for seed in range(1, a.seeds + 1):
                for D in dists:
                    if (seq, k0, seed, int(D)) in done:
                        continue
                    k1 = ladder_k1(env, k0, D, seed)
                    if k1 is None:
                        continue
                    t0 = time.time()
                    (pa, ta), (pb, tb), truth, _path, _pt = window_split(env, k0, k1, seed)
                    pos = np.vstack([pa, pb]) if len(pb) else pa
                    if len(pos) < 4:
                        print("  [warn] k0=%d seed%d D=%d 角点仅 %d 个，跳过"
                              % (k0, seed, D, len(pos)), flush=True)
                        continue
                    # ① 全部起点各 1 步
                    _, r1 = icp_from_poses(pos, starts, tree, iters=1, d_max=a.d_max)
                    order = np.argsort(r1)[:a.topk]
                    # ② top-k 跑满
                    p2, r2 = icp_from_poses(pos, starts[order], tree, iters=a.iters,
                                            d_max=a.d_max)
                    b = int(np.argmin(r2))
                    e_icp = float(np.hypot(p2[b, 0] - truth[0], p2[b, 1] - truth[1]))
                    # 对照：只用"残差最小的那个起点"直接输出（不 ICP）
                    s_best = starts[order[0]]
                    e_top1 = float(np.hypot(s_best[0] - truth[0], s_best[1] - truth[1]))
                    row = {"seq": seq, "k0": k0, "seed": seed, "D": D,
                           "dist_m": env.dr_distance(k0, k1, seed), "n": len(pos),
                           "n_starts": len(starts), "err_icp": e_icp,
                           "err_icp_top1start": e_top1, "res_best": float(r2[b]),
                           "sec": time.time() - t0}
                    w.writerow(row)
                    fh.flush()
                    print("  k0=%-5d seed%d D=%-4d n=%-3d | 多起点ICP %8.2f m | 单起点残差最优 %8.2f m "
                          "| 残差 %.3f | %.1fs" % (k0, seed, D, len(pos), e_icp, e_top1,
                                                  r2[b], row["sec"]), flush=True)
    fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
