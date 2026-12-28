# -*- coding: utf-8 -*-
"""exp_odo_noise.py —— 里程计噪声扫描：航向噪声要多小才够？

协议
----
事件集与统一对比表相同的 84 个 `(seq,k0,seed)`；固定 D=150 m；同一管线。
只改仿真里程计的**航向噪声** `MOTION[2]` ∈ {0.05, 0.1, 0.15, 0.2, 0.4, 0.8}°，
位置噪声固定 0.02 m。每个条件清空 `Env._noise_cache`，让噪声按绝对帧号重抽。

输出
----
`data/kitti/odo_noise.csv`、`data/kitti/odo_noise.md`、`figs/odo_noise.png/.pdf`

用法：
    python tools/exp_odo_noise.py --threads 8
    python tools/exp_odo_noise.py --replot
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
from exp_confident_stop import ladder_k1   # noqa: E402

DK = os.path.join(ROOT, "data", "kitti")
YAWS = [0.05, 0.10, 0.15, 0.20, 0.40, 0.80]


def load_events():
    ev = defaultdict(list)
    seen = set()
    for r in csv.DictReader(open(os.path.join(DK, "ideal_stop_curve.csv"),
                                encoding="utf-8")):
        key = (r["seq"], int(float(r["k0"])), int(float(r["seed"])))
        if key not in seen:
            seen.add(key)
            ev[r["seq"]].append((int(float(r["k0"])), int(float(r["seed"]))))
    return ev


def summarize(rows, yaws, fig_path, md_path, csv_path):
    groups = defaultdict(list)
    for r in rows:
        groups[r["yaw_deg"]].append(r)
    L = ["# 里程计航向噪声扫描（84 事件，D=150 m）", "",
         "| 航向噪声 | n | R@2 (%) | R@5 (%) | R@10 (%) | 中位误差 (m) |",
         "|---|---|---|---|---|---|"]
    for yaw in yaws:
        R = groups.get(yaw, [])
        if not R:
            continue
        e = np.array([x["err_eff"] for x in R], float)
        L.append("| %.2f° | %d | %.1f | %.1f | %.1f | %.2f |"
                 % (yaw, len(R), 100 * np.mean(e <= 2), 100 * np.mean(e <= 5),
                    100 * np.mean(e <= 10), np.median(e)))
    txt = "\n".join(L) + "\n"
    open(md_path, "w", encoding="utf-8").write(txt)
    print(txt)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs, r2, med = [], [], []
    for yaw in yaws:
        R = groups.get(yaw, [])
        if not R:
            continue
        e = np.array([x["err_eff"] for x in R], float)
        xs.append(yaw); r2.append(100 * np.mean(e <= 2)); med.append(np.median(e))
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.5), constrained_layout=True)
    ax[0].plot(xs, r2, marker="o", ms=4, lw=1.8, color="#2b6f9e")
    ax[0].set_ylabel("R@2 m (%)", fontsize=8)
    ax[0].set_ylim(0, 100)
    ax[1].plot(xs, med, marker="s", ms=4, lw=1.8, color="#b2182b")
    ax[1].set_ylabel("median position error (m)", fontsize=8)
    for a_ in ax:
        a_.axvspan(0.0, 0.03, color="#f0e6c8", alpha=0.7, lw=0)
        a_.axvline(0.15, color="#999999", ls="--", lw=0.8)
        a_.set_xlabel("heading noise per frame (deg)", fontsize=8)
        a_.set_xlim(0.0, 0.85)
        a_.grid(True, color="#e6e6e6", lw=0.6)
        a_.tick_params(labelsize=7)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    ax[0].text(0.032, 5, "real INS\n(est.)", fontsize=5.6, color="#8a7a4a")
    ax[0].text(0.16, 5, "sim default", fontsize=5.6, color="#777777")
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(fig_path + "." + ext, dpi=330, bbox_inches="tight")
    print("wrote", csv_path, md_path, fig_path + ".png")


def replot(a):
    rows = []
    with open(a.csv_out, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            rows.append(dict(seq=r["seq"], k0=int(float(r["k0"])),
                             seed=int(float(r["seed"])),
                             yaw_deg=float(r["yaw_deg"]),
                             err_eff=float(r["err_eff"])))
    yaws = sorted({r["yaw_deg"] for r in rows})
    summarize(rows, yaws, a.fig, a.md_out, a.csv_out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--D", type=float, default=150.0)
    ap.add_argument("--yaws", default=None)
    ap.add_argument("--seqs", nargs="+", default=None)
    ap.add_argument("--csv-out", default=os.path.join(DK, "odo_noise.csv"))
    ap.add_argument("--md-out", default=os.path.join(DK, "odo_noise.md"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "figs", "odo_noise"))
    ap.add_argument("--replot", action="store_true",
                    help="只从已有 CSV 重画图/表，不重跑仿真")
    a = ap.parse_args(argv)
    if a.replot:
        return replot(a)
    NB.set_num_threads(a.threads)
    yaws = [float(x) for x in a.yaws.split(",")] if a.yaws else YAWS

    ev = load_events()
    rows = []
    t0 = time.time()
    for seq in (a.seqs or sorted(ev)):
        corners = os.path.join(DK, "corners_seq%s_locked.npz" % seq)
        env = RC.Env(seq, verbose=False,
                     corners=corners if os.path.exists(corners) else None)
        NB.coarse_nb(env, np.zeros((4, 2)), path=None)
        for yaw in yaws:
            RC.MOTION = (0.02, 0.02, yaw)
            env._noise_cache = {}
            for (k0, seed) in ev[seq]:
                k1 = ladder_k1(env, k0, a.D, seed)
                if k1 is None or k1 >= len(env.P):
                    continue
                r = RC.eval_window(env, k0, k1, seed, numba=True)
                if r is None:
                    continue
                eff = r["fine"] if np.isfinite(r["fine"]) else r["err_dir"]
                rows.append(dict(seq=seq, k0=k0, seed=seed, yaw_deg=yaw, D=a.D,
                                 M=r["n"], err_pos=r["err_pos"],
                                 err_dir=r["err_dir"], fine=r["fine"],
                                 err_eff=eff))
            print("[seq%s] yaw=%.2f° done (%.0f s)" % (seq, yaw, time.time() - t0),
                  flush=True)

    with open(a.csv_out, "w", newline="", encoding="utf-8-sig") as fh:
        cols = ["seq", "k0", "seed", "yaw_deg", "D", "M",
                "err_pos", "err_dir", "fine", "err_eff"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader(); w.writerows(rows)

    summarize(rows, yaws, a.fig, a.md_out, a.csv_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
