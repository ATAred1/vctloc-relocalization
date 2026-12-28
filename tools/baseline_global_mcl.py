# -*- coding: utf-8 -*-
"""baseline_global_mcl.py —— 基线 B1：全城均匀初始化粒子滤波（Global MCL）

公平性设计（与本文方法只差"推断方式"）
--------------------------------------
* **同一个观测模型**：与跟踪用的 `road_constrained_particlefilter` 完全一致的似然
  （虚拟杆分支：`exp(-0.5(d/std_v)^2)*norm_v + 0.2`，`std_v = 2*sqrt(polevar)`），
  同样的距离门 `d_max`，同样的 Neff<0.5 触发重采样，同样的 'best' 估计（按权重前 10% 加权平均）。
* **同一个运动模型**：`Env.increments(k0, k, seed)` —— 与环1/环3/环6 同一条里程计流，
  过程噪声与跟踪一致（0.02 m / 0.2°）。
* **同一个假设空间**：粒子铺在 `Env.cx/cy`（全城可行驶 2 m 格点）上，航向按 `--yaw-bins` 均匀分箱。
  这与本文粗搜的候选集**完全相同**，区别只在于：本文是"批量对全部假设打分后再挑最好的"，
  MCL 是"逐帧传播 + 重采样"。
* **没有特权**：不加道路场、不加方向指纹、不给初始位姿（`--road-field` 提供带道路先验的变体作对照）。

评价口径与本文一致：走满 D 米后，滤波输出的位置误差是否 ≤2 m（`--rungs` 与本文阶梯相同）。
另外记录：首次 ≤2 m 的帧/里程、"曾经对过"的最小误差、粒子数、单事件耗时 ——
因为"要多少粒子 / 多久才收敛"本身就是 Global MCL 在这类稀疏观测下的关键结论。

用法：
    python tools/baseline_global_mcl.py --seqs 00 --yaw-bins 8 --n-anchors 1 --seeds 1   # 基准测试
    python tools/baseline_global_mcl.py --seqs 00 --yaw-bins 24 --rungs 30,60,90,120,150,200,250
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

import reloc_coldstart as RC      # noqa: E402

DK = os.path.join(ROOT, "data", "kitti")
COLS = ["seq", "k0", "seed", "n_particles", "yaw_bins", "d_max", "road_field",
        "sec_per_event", "first_ok_m", "min_err", "final_err", "neff_min",
        "err_prev"] + ["err_D%d" % d for d in (30, 45, 60, 90, 120, 150, 200, 250)]


def load_road(seq):
    p = os.path.join(DK, "fields_seq%s" % seq, "road_network.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {"x0": float(z["x0"]), "y0": float(z["y0"]), "res": float(z["res"]),
            "drivable": z["drivable"], "dist_m": z["dist_m"]}


def bilinear(field, origin, res, xy):
    fx = (xy[:, 0] - origin[0]) / res - 0.5
    fy = (xy[:, 1] - origin[1]) / res - 0.5
    ok = (fx >= 0) & (fy >= 0) & (fx <= field.shape[1] - 1) & (fy <= field.shape[0] - 1)
    out = np.zeros(len(xy))
    i0 = np.clip(np.floor(fx).astype(int), 0, field.shape[1] - 2)
    j0 = np.clip(np.floor(fy).astype(int), 0, field.shape[0] - 2)
    dx, dy = fx - i0, fy - j0
    v = (field[j0, i0] * (1 - dx) * (1 - dy) + field[j0, i0 + 1] * dx * (1 - dy)
         + field[j0 + 1, i0] * (1 - dx) * dy + field[j0 + 1, i0 + 1] * dx * dy)
    out[ok] = v[ok]
    return out


def rng0_spread(rng, deg, n):
    return rng.normal(0.0, np.radians(deg), n)


def run_event(env, road, k0, seed, args, tree, std_v, norm_v, cells, yaw_bins):
    P = env.P
    N = len(P)
    # ---- 初始粒子：全城可行驶 2 m 格点 × 航向分箱（均匀）----
    n_cell = len(cells)
    yaws = (np.arange(yaw_bins) + 0.5) * (2 * np.pi / yaw_bins)
    px = np.repeat(cells[:, 0], yaw_bins)
    py = np.repeat(cells[:, 1], yaw_bins)
    th = np.tile(yaws, n_cell)
    n_p = len(px)
    if args.cap and n_p > args.cap:
        rng0 = np.random.default_rng(12345)
        sel = rng0.choice(n_p, args.cap, replace=False)
        px, py, th = px[sel], py[sel], th[sel]
        n_p = args.cap
    w = np.full(n_p, 1.0 / n_p)
    rng = np.random.default_rng(seed)

    # 诊断用：把粒子航向先验收敛到真值附近（**用了真值，只作诊断**）
    # 目的：区分"MCL 本身不行"与"航向覆盖不够/粒子预算不够"
    if args.oracle_yaw:
        th = P[k0, 2] + rng0_spread(rng, args.oracle_yaw_deg, n_p)

    # ---- 目标帧：走满各档 D 米对应的帧（与本文同一口径：航位推算里程）----
    k_end = min(k0 + args.max_frames, N - 1)
    path, pt = env.dead_reckon(k0, k_end, seed)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])))])
    rung_frame = {}
    for D in args.rungs:
        j = int(np.searchsorted(cum, D))
        if j < len(cum) and cum[-1] >= D:
            rung_frame[D] = k0 + j

    dxb, dyb, dyaw = env.increments(k0, k_end, seed)
    sig_pos, sig_yaw = args.odo_sigma, np.radians(args.odo_yaw)
    neff_min = 1.0
    first_ok, min_err, err_prev = np.nan, np.inf, np.nan
    out_rung = {D: np.nan for D in args.rungs}

    for j, k in enumerate(range(k0, k_end)):
        # ---- 运动更新（与 PF 的 update_motion 逐项一致：**先用旧航向做平移，再更新航向**）----
        if j > 0:
            d = np.array([dxb[j - 1], dyb[j - 1], dyaw[j - 1]])
            nx = rng.normal(0, sig_pos, n_p)
            ny = rng.normal(0, sig_pos, n_p)
            nth = rng.normal(0, sig_yaw, n_p)
            c, s = np.cos(th), np.sin(th)
            px = px + c * (d[0] + nx) - s * (d[1] + ny)
            py = py + s * (d[0] + nx) + c * (d[1] + ny)
            th = th + d[2] + nth
        # ---- 观测更新（与 PF 完全一致的虚拟杆分支）----
        b = env.body[env.frame == k][:, :2]
        if len(b) >= 2:
            c, s = np.cos(th)[:, None], np.sin(th)[:, None]
            qx = px[:, None] + c * b[None, :, 0] - s * b[None, :, 1]
            qy = py[:, None] + s * b[None, :, 0] + c * b[None, :, 1]
            pts = np.stack([qx.ravel(), qy.ravel()], 1)
            dq, _ = tree.query(pts, k=1, distance_upper_bound=args.d_max, workers=-1)
            dq = np.clip(np.nan_to_num(dq, nan=args.d_max, posinf=args.d_max), 0.0, args.d_max)
            lik = np.exp(-0.5 * (dq / std_v) ** 2) * norm_v + 0.2
            logw = np.sum(np.log(lik).reshape(n_p, -1), axis=1)
            if road is not None and args.road_field:
                dd = bilinear(road["dist_m"], (road["x0"], road["y0"]), road["res"],
                              np.stack([px, py], 1))
                logw = logw - args.road_k * dd
            w = w * np.exp(logw - logw.max())
            sw = w.sum()
            w = np.full(n_p, 1.0 / n_p) if (not np.isfinite(sw) or sw <= 0) else w / sw
            neff = 1.0 / (np.sum(w ** 2) * n_p)
            neff_min = min(neff_min, neff)
            if neff < 0.5:                      # 与 PF 相同的重采样阈值
                cumw = np.cumsum(w)
                pos = (np.random.rand() + np.arange(n_p)) / n_p
                idx = np.searchsorted(cumw, pos)
                px, py, th = px[idx], py[idx], th[idx]
                w = np.full(n_p, 1.0 / n_p)
        # ---- 估计（与 PF 的 'best' 一致：权重前 10% 加权平均）----
        m = max(1, int(0.1 * n_p))
        top = np.argpartition(w, -m)[-m:]
        wt = w[top]
        ex = float(np.average(px[top], weights=wt))
        ey = float(np.average(py[top], weights=wt))
        e = float(np.hypot(ex - P[k, 0], ey - P[k, 1]))
        err_prev = e
        if e < min_err:
            min_err = e
        if np.isnan(first_ok) and e <= 2.0:
            first_ok = float(cum[j])
        for D, kf in rung_frame.items():
            if k == kf:
                out_rung[D] = e
    row = {"seq": env.seq, "k0": k0, "seed": seed, "n_particles": n_p, "yaw_bins": yaw_bins,
           "d_max": args.d_max, "road_field": int(args.road_field),
           "first_ok_m": first_ok, "min_err": min_err, "final_err": err_prev,
           "neff_min": neff_min, "err_prev": err_prev}
    for D in args.rungs:
        row["err_D%d" % D] = out_rung[D]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["00"])
    ap.add_argument("--n-anchors", type=int, default=8)
    ap.add_argument("--step", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--yaw-bins", type=int, default=8, help="航向分箱数（粒子数 = 可行驶格点数 × 该值）")
    ap.add_argument("--cap", type=int, default=0, help="粒子数上限（超出则随机抽稀，0=不限）")
    ap.add_argument("--d-max", type=float, default=3.0, help="观测距离门（与跟踪退火后的门一致）")
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--rungs", default="30,45,60,90,120,150,200,250")
    ap.add_argument("--odo-sigma", type=float, default=0.02)
    ap.add_argument("--odo-yaw", type=float, default=0.2)
    ap.add_argument("--polevar", type=float, default=1.5)
    ap.add_argument("--road-k", type=float, default=2.0)
    ap.add_argument("--road-field", action="store_true", help="加道路先验（对照变体）")
    ap.add_argument("--oracle-yaw", action="store_true",
                    help="诊断：把粒子航向先验收敛到真值附近（**用了真值，仅作诊断**），"
                         "用来区分「MCL 本身不行」与「航向覆盖/粒子预算不够」")
    ap.add_argument("--oracle-yaw-deg", type=float, default=3.0)
    ap.add_argument("--out", default=os.path.join(DK, "baseline_global_mcl.csv"))
    a = ap.parse_args()
    a.rungs = [int(x) for x in a.rungs.split(",") if x.strip()]

    write_header = not os.path.exists(a.out)
    # 断点续跑：读已有 (seq,k0,seed)，跳过已算过的事件。
    # 不加这一步，`--seeds 2` 会把 seed1 再算一遍并**追加重复行**，
    # 于是同一个事件在统计里被算两次、n 被虚增（与 exp_closed_loop 的 done 集合同理）。
    done = set()
    if not write_header:
        try:
            for r0 in csv.DictReader(open(a.out, encoding="utf-8")):
                if r0.get("seq"):
                    done.add((r0["seq"], int(r0["k0"]), int(float(r0["seed"]))))
        except Exception:                                    # noqa: BLE001
            pass
    fh = open(a.out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
    if write_header:
        w.writeheader()
    print("输出：%s（已有 %d 个事件，将跳过）"
          % (a.out, len(done)))
    std = float(np.sqrt(a.polevar))
    std_v, norm_v = std * 2.0, 1.0 / (std * 2.0 * np.sqrt(2 * np.pi))

    for seq in a.seqs:
        corners = RC.default_corners(seq)
        env = RC.Env(seq, verbose=True, corners=corners)
        tree = env.map_tree
        road = load_road(seq)
        cells = np.stack([env.cx, env.cy], 1).astype(float)
        N = len(env.P)
        grid = list(range(0, max(1, N - 220), a.step))
        picks = sorted({grid[i] for i in np.linspace(0, len(grid) - 1, a.n_anchors).astype(int)})
        n_p = len(cells) * a.yaw_bins
        print("[%s] 可行驶格点 %d × 航向 %d = %d 粒子；锚点 %d；每事件上限 %d 帧"
              % (seq, len(cells), a.yaw_bins, n_p, len(picks), a.max_frames))
        for k0 in picks:
            for seed in range(1, a.seeds + 1):
                if (seq, k0, seed) in done:
                    continue
                t0 = time.time()
                r = run_event(env, road, k0, seed, a, tree, std_v, norm_v, cells, a.yaw_bins)
                r["sec_per_event"] = time.time() - t0
                w.writerow(r)
                fh.flush()
                print("  k0=%-5d seed%d | 粒子 %d | 首次≤2m %s m | 最小误差 %8.2f | 末误差 %8.2f "
                      "| 各档误差 %s | %.0fs"
                      % (k0, seed, r["n_particles"],
                         ("%.0f" % r["first_ok_m"]) if np.isfinite(r["first_ok_m"]) else " 从未",
                         r["min_err"], r["final_err"],
                         " ".join("%.0f" % r["err_D%d" % D] for D in a.rungs),
                         r["sec_per_event"]))
    fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
