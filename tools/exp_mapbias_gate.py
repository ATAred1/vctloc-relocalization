# -*- coding: utf-8 -*-
"""exp_mapbias_gate.py —— 地图整体偏移时，自检门还"知道"自己错了吗？

动机
----
`exp_osm_noise.py` 显示：OSM 全局偏移 b=2 m 时 R@2 掉到 35%，但 R@5 仍有 80%——
误差是"对的地方偏了 b 米"。问题：双信号门（`agree_t ≤ 6 m` 且 `margin_n ≥ 0.03`）
能不能识别这种偏移？如果两个信号都由**观测与地图的相对几何**决定，
那么整体平移对它们几乎不可见——系统会照常宣布，误差被静默地写进结果。

做法
----
与 `exp_rung_scan.py` 同一套单档计算（window → solve → margin_n → 后移 Δ 帧
再解 → backmap），只加 `--map-bias`：把地图墙角整体平移 b 米（45° 方向），
重建 KD-tree 与打分场。b ∈ {0, 1, 2}。

输出
----
`data/kitti/mapbias_gate.csv`、`data/kitti/mapbias_gate.md`、`figs/mapbias_gate.png`

用法：
    python tools/exp_mapbias_gate.py --threads 8
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import reloc_coldstart as RC      # noqa: E402
import numba_coarse as NB         # noqa: E402
from exp_confident_stop import ladder_k1, window_split   # noqa: E402
from exp_selfcheck2 import solve, backmap                # noqa: E402
from exp_osm_noise import rebuild, load_events           # noqa: E402

DK = os.path.join(ROOT, "data", "kitti")
BIASES = [0.0, 1.0, 2.0]
COLS = ["seq", "k0", "seed", "bias", "D", "M", "margin_n", "agree_t", "agree_valid",
        "gate_pass", "err_lock"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--D", type=float, default=150.0)
    ap.add_argument("--delta", type=int, default=20)
    ap.add_argument("--biases", default=None)
    ap.add_argument("--seqs", nargs="+", default=None)
    ap.add_argument("--csv-out", default=os.path.join(DK, "mapbias_gate.csv"))
    ap.add_argument("--md-out", default=os.path.join(DK, "mapbias_gate.md"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "figs", "mapbias_gate"))
    a = ap.parse_args(argv)
    NB.set_num_threads(a.threads)
    biases = [float(x) for x in a.biases.split(",")] if a.biases else BIASES

    ev = load_events()
    rows = []
    t0 = time.time()
    for seq in (a.seqs or sorted(ev)):
        corners = os.path.join(DK, "corners_seq%s_locked.npz" % seq)
        env = RC.Env(seq, verbose=False,
                     corners=corners if os.path.exists(corners) else None)
        NB.coarse_nb(env, np.zeros((4, 2)), path=None)
        base_xy = env.map_xy.copy()
        N = len(env.P)
        for bias in biases:
            xy = base_xy.copy()
            if bias > 0:
                d = np.array([np.cos(np.radians(45.0)), np.sin(np.radians(45.0))])
                xy = xy + bias * d
            rebuild(env, xy)
            for (k0, seed) in ev[seq]:
                k1 = ladder_k1(env, k0, a.D, seed)
                if k1 is None or k1 >= N:
                    continue
                (pa, ta), (pb, tb), truth, path, _pt = window_split(env, k0, k1, seed)
                allpos = np.vstack([pa, pb]) if len(pb) else pa
                allt = np.concatenate([ta, tb]) if len(tb) else ta
                r1 = solve(env, allpos, allt, path, fine=True)
                if r1 is None:
                    continue
                agree = np.nan
                k0b, k1b = k0 + a.delta, k1 + a.delta
                if k1b < N:
                    (pc, tc), _x, _t, pathb, _ptb = window_split(env, k0b, k1b, seed)
                    r2 = solve(env, pc, tc, pathb, fine=True)
                    if r2 is not None:
                        back = backmap(env, r2["pose"], k0, k0b, seed)
                        agree = float(np.hypot(r1["pose"][0] - back[0],
                                               r1["pose"][1] - back[1]))
                margin_n = r1["margin"] / max(r1["n"], 1)
                gate = int(np.isfinite(agree) and agree <= 6.0 and margin_n >= 0.03)
                err = float(np.hypot(r1["pose"][0] - truth[0],
                                     r1["pose"][1] - truth[1]))
                rows.append(dict(seq=seq, k0=k0, seed=seed, bias=bias, D=a.D,
                                 M=r1["n"], margin_n=margin_n,
                                 agree_t=(agree if np.isfinite(agree) else ""),
                                 agree_valid=int(np.isfinite(agree)),
                                 gate_pass=gate, err_lock=err))
            print("[seq%s] bias=%.1f m done (%.0f s)" % (seq, bias, time.time() - t0),
                  flush=True)

    with open(a.csv_out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader(); w.writerows(rows)

    # 汇总
    groups = defaultdict(list)
    for r in rows:
        groups[r["bias"]].append(r)
    L = ["# 地图整体偏移 vs 自检门（84 事件，D=150 m）", "",
         "`gate_pass` = 停止档同时满足 `agree_t ≤ 6 m` 与 `margin_n ≥ 0.03`；"
         "`correct` 按 `err ≤ 2 m`。", "",
         "| 地图偏移 | n | 门通过率 | 通过且正确 | 通过但误锁 | 通过条件下中位误差 | 全部事件中位误差 |",
         "|---|---|---|---|---|---|---|"]
    for b in biases:
        R = groups.get(b, [])
        if not R:
            continue
        g = [r for r in R if r["gate_pass"]]
        ok = [r for r in g if r["err_lock"] <= 2]
        ea = np.array([r["err_lock"] for r in R])
        eg = np.array([r["err_lock"] for r in g]) if g else np.array([np.nan])
        L.append("| %.1f m | %d | %.1f%% | %.1f%% | %.1f%% | %.2f m | %.2f m |"
                 % (b, len(R), 100 * len(g) / len(R), 100 * len(ok) / len(R),
                    100 * (len(g) - len(ok)) / len(R), np.median(eg), np.median(ea)))
    L.append("")
    txt = "\n".join(L) + "\n"
    open(a.md_out, "w", encoding="utf-8").write(txt)
    print(txt)

    # 图：门通过率 与 通过样本的误差分布
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5), constrained_layout=True)
    xs = [b for b in biases if groups.get(b)]
    passr = [100 * np.mean([r["gate_pass"] for r in groups[b]]) for b in xs]
    medg = [np.median([r["err_lock"] for r in groups[b] if r["gate_pass"]])
            if any(r["gate_pass"] for r in groups[b]) else np.nan for b in xs]
    ax[0].plot(xs, passr, marker="o", ms=4, lw=1.7, color="#2b6f9e")
    ax[0].set_ylim(0, 100)
    ax[0].set_ylabel("gate pass rate (%)", fontsize=8)
    ax[1].semilogy(xs, medg, marker="s", ms=4, lw=1.7, color="#b2182b")
    ax[1].axhline(2, color="#999999", ls="--", lw=0.8)
    ax[1].set_ylabel("median error of declared (m)", fontsize=8)
    for a_ in ax:
        a_.set_xlabel("global map bias (m)", fontsize=8)
        a_.grid(True, color="#e6e6e6", lw=0.6)
        a_.tick_params(labelsize=7)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    os.makedirs(os.path.dirname(a.fig), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(a.fig + "." + ext, dpi=330, bbox_inches="tight")
    print("wrote", a.csv_out, a.md_out, a.fig + ".png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
