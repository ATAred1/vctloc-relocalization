# -*- coding: utf-8 -*-
"""probe_score_field.py —— 打分场随盲走距离的"多峰 → 单峰"探针（只做诊断，不改论文口径）

对一个绑架事件，在多个盲走距离 D 上重算道路格网粗搜打分场 S(yaw, cand)，
把航向维压成每个候选点的"最佳航向分"，然后统计：

  mode80/mode90  —— 分数 ≥ 0.8/0.9 × 最高分的、彼此相距 >15 m 的局部峰个数
  peak_ratio     —— 次高峰 / 最高峰
  mass10         —— softmax 后落在真值 10 m 内的概率质量
  top1_err       —— 最高分候选离真值多远

用途：判断"早期多个红点、后期只剩一个红点"这件事是否真的发生在数据里，
以及该选哪个事件画 teaser 图。输出纯文本 + 可选 PNG。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import reloc_coldstart as RC          # noqa: E402
import numba_coarse as NB             # noqa: E402


def ladder_k1(env, k0, D, seed):
    """与闭环实验同口径：按航位推算里程找"D 米"对应的窗口末帧。"""
    path, _ = env.dead_reckon(k0, min(k0 + 2000, len(env.P) - 1), seed)
    seg = np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1]))
    cum = np.cumsum(seg)
    if len(cum) == 0 or cum[-1] < D:
        return None
    return k0 + int(np.searchsorted(cum, D)) + 1


def nms_modes(cx, cy, s, radius=15.0, keep=40):
    """按分数从高到低做平移 NMS，返回保留下来的峰（x,y,score）。"""
    order = np.argsort(-s)
    kept = []
    for j in order[:4000]:
        x, y = float(cx[j]), float(cy[j])
        if all((x - a) ** 2 + (y - b) ** 2 > radius ** 2 for a, b, _ in kept):
            kept.append((x, y, float(s[j])))
            if len(kept) >= keep:
                break
    return kept


def softmax_mass(s, cx, cy, truth_xy, tau, r=10.0):
    z = np.exp((s - s.max()) / tau)
    z /= z.sum()
    m = np.hypot(cx - truth_xy[0], cy - truth_xy[1]) <= r
    return float(z[m].sum())


def analyze(env, k0, D, seed=1, tau_frac=0.08, radius=15.0):
    k1 = ladder_k1(env, k0, D, seed)
    if k1 is None:
        return None
    pos, t, truth, path = env.window(k0, k1, seed)
    yaws, S = NB.coarse_nb(env, pos, path=path)
    s = S.max(axis=0)                      # 航向取最优（航向是冗余参数）
    cx, cy = env.cx, env.cy
    modes = nms_modes(cx, cy, s, radius=radius)
    top1 = float(np.hypot(modes[0][0] - truth[0], modes[0][1] - truth[1]))
    top_s = modes[0][2]
    second = modes[1][2] if len(modes) > 1 else 0.0
    tau = max(tau_frac * top_s, 1e-9)
    return dict(D=D, k1=k1, frames=k1 - k0, M=len(pos), truth=truth[:2].copy(),
                s=s, modes=modes, top1_err=top1,
                n80=sum(m[2] >= 0.80 * top_s for m in modes),
                n90=sum(m[2] >= 0.90 * top_s for m in modes),
                peak_ratio=second / top_s if top_s > 0 else np.nan,
                mass10=softmax_mass(s, cx, cy, truth[:2], tau),
                ent=float(-(lambda p: (p * np.log(p + 1e-12)).sum())(
                    (lambda q: q / q.sum())(np.exp((s - s.max()) / tau)))))


def main(argv=None):
    ap = argparse.ArgumentParser(description="打分场多峰性诊断")
    ap.add_argument("--seq", default="00")
    ap.add_argument("--k0", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dists", default="30,45,60,90,120,150,200,250")
    ap.add_argument("--radius", type=float, default=15.0, help="模式去重半径 (m)")
    ap.add_argument("--tau-frac", type=float, default=0.08, help="softmax 温度 = frac × 最高分")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--png", default=None, help="可选：输出热力条图路径")
    args = ap.parse_args(argv)

    if args.threads:
        NB.set_num_threads(args.threads)
    corners = os.path.join(ROOT, "data", "kitti", "corners_seq%s_locked.npz" % args.seq)
    if not os.path.exists(corners):
        corners = None
    env = RC.Env(args.seq, verbose=False, corners=corners)
    NB.coarse_nb(env, np.zeros((4, 2)), path=None)      # JIT 预热

    print("seq=%s k0=%d seed=%d radius=%.0fm tau=%.2f×max"
          % (args.seq, args.k0, args.seed, args.radius, args.tau_frac))
    print("%5s %6s %5s %5s %6s %6s %7s %8s %9s %8s"
          % ("D", "frames", "M", "n80", "n90", "2nd/max", "top1err", "mass10", "entropy", "modes"))
    for D in [float(x) for x in args.dists.split(",")]:
        r = analyze(env, args.k0, D, args.seed, args.tau_frac, args.radius)
        if r is None:
            print("%5.0f  -- 行程不足--" % D)
            continue
        print("%5.0f %6d %5d %5d %6d %6.3f %7.2f %8.3f %9.3f %8s"
              % (r["D"], r["frames"], r["M"], r["n80"], r["n90"], r["peak_ratio"],
                 r["top1_err"], r["mass10"], r["ent"],
                 ";".join("%.0f/%.0f/%.2f" % (m[0], m[1], m[2] / r["modes"][0][2])
                          for m in r["modes"][:4])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
