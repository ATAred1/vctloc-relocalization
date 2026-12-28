# -*- coding: utf-8 -*-
"""exp_osm_noise.py —— OSM 几何误差对可达精度的影响

两种扰动
--------
1. **per-corner jitter**：每个地图墙角独立加 N(0, σ²) 噪声，σ = 0 / 0.25 / 0.5 / 1 / 2 m。
   模拟 OSM 建筑轮廓的随机几何误差。
2. **global bias**：所有墙角沿同一方向平移 b = 0.5 / 1 / 2 m。
   模拟 OSM 的地理配准偏差——误差会随 b 线性增长，是 2 m 判据的硬上界。

协议
----
事件集与统一对比表相同的 84 个 `(seq,k0,seed)`；固定 D=150 m；同一管线
（粗搜 + 方向指纹 + 细精修）。每个条件重建 KD-tree 与 0.5 m 打分场 `C`。

输出
----
`data/kitti/osm_noise.csv`、`data/kitti/osm_noise.md`、`figs/osm_noise.png/.pdf`

用法：
    python tools/exp_osm_noise.py --threads 4
    python tools/exp_osm_noise.py --replot        # 只从已有 CSV 重画
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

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
SIGMAS = [0.0, 0.25, 0.5, 1.0, 2.0]
BIASES = [0.5, 1.0, 2.0]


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


def rebuild(env, map_xy):
    env.map_xy = map_xy
    env.map[:, :2] = map_xy
    env.map_tree = cKDTree(map_xy)
    env._build_fields()
    env.Cp = np.pad(env.C, 2)
    env.Cpx0, env.Cpy0 = env.fx0 - RC.FINE_RES, env.fy0 - RC.FINE_RES


def summarize(rows, sigmas, biases, fig_path, md_path, csv_path):
    """按条件汇总并画三联图（R@2 / R@5 / 中位误差）。"""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["cond"], r["sigma"], r["bias"])].append(r)

    order = ([("jitter", s, 0.0) for s in sigmas] + [("bias", 0.0, b) for b in biases])
    L = ["# OSM 几何误差敏感性（84 事件，D=150 m）", "",
         "| 扰动 | 幅度 | n | R@2 (%) | R@5 (%) | R@10 (%) | 中位误差 (m) |",
         "|---|---|---|---|---|---|---|"]
    for (cond, sigma, bias) in order:
        R = groups.get((cond, sigma, bias), [])
        if not R:
            continue
        e = np.array([x["err_eff"] for x in R], float)
        mag = ("σ=%.2f m" % sigma) if cond == "jitter" else ("b=%.1f m" % bias)
        L.append("| %s | %s | %d | %.1f | %.1f | %.1f | %.2f |"
                 % ("随机抖动" if cond == "jitter" else "全局偏移", mag, len(R),
                    100 * np.mean(e <= 2), 100 * np.mean(e <= 5),
                    100 * np.mean(e <= 10), np.median(e)))
    txt = "\n".join(L) + "\n"
    open(md_path, "w", encoding="utf-8").write(txt)
    print(txt)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.4), constrained_layout=True)
    curves = [("jitter", sigmas, "per-corner jitter", "#2b6f9e", "o", "-"),
              ("bias", [0.0] + biases, "global bias", "#b2182b", "s", "--")]
    for cond, xs, lab, col, mk, ls in curves:
        ys2, ys5, meds = [], [], []
        for x in xs:
            key = ("jitter", x, 0.0) if cond == "jitter" else ("bias", 0.0, x)
            if cond == "bias" and x == 0.0:
                key = ("jitter", 0.0, 0.0)      # 共用未扰动基准
            R = groups.get(key, [])
            e = np.array([r["err_eff"] for r in R], float)
            ys2.append(100 * np.mean(e <= 2) if len(e) else np.nan)
            ys5.append(100 * np.mean(e <= 5) if len(e) else np.nan)
            meds.append(np.median(e) if len(e) else np.nan)
        ax[0].plot(xs, ys2, marker=mk, ms=3.6, lw=1.6, ls=ls, color=col, label=lab)
        ax[1].plot(xs, ys5, marker=mk, ms=3.6, lw=1.6, ls=ls, color=col, label=lab)
        ax[2].semilogy(xs, meds, marker=mk, ms=3.6, lw=1.6, ls=ls, color=col, label=lab)
    ax[0].set_ylabel("R@2 m (%)", fontsize=8)
    ax[1].set_ylabel("R@5 m (%)", fontsize=8)
    ax[2].set_ylabel("median position error (m)", fontsize=8)
    for a_ in ax:
        a_.set_xlabel("map perturbation magnitude (m)", fontsize=8)
        a_.set_ylim(0, 100) if a_ is not ax[2] else None
        a_.grid(True, color="#e6e6e6", lw=0.6)
        a_.tick_params(labelsize=7)
        a_.legend(fontsize=5.8, frameon=False,
                  loc=("upper left" if a_ is ax[2] else "lower left"))
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(fig_path + "." + ext, dpi=330, bbox_inches="tight")
    print("wrote", csv_path, md_path, fig_path + ".png")


def replot(a):
    rows = []
    with open(a.csv_out, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            rows.append(dict(seq=r["seq"], k0=int(float(r["k0"])),
                             seed=int(float(r["seed"])), cond=r["cond"],
                             sigma=float(r["sigma"]), bias=float(r["bias"]),
                             err_eff=float(r["err_eff"])))
    sigmas = sorted({r["sigma"] for r in rows if r["cond"] == "jitter"})
    biases = sorted({r["bias"] for r in rows if r["cond"] == "bias"})
    summarize(rows, sigmas, biases, a.fig, a.md_out, a.csv_out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--D", type=float, default=150.0)
    ap.add_argument("--csv-out", default=os.path.join(DK, "osm_noise.csv"))
    ap.add_argument("--md-out", default=os.path.join(DK, "osm_noise.md"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "figs", "osm_noise"))
    ap.add_argument("--seqs", nargs="+", default=None)
    ap.add_argument("--sigmas", default=None)
    ap.add_argument("--biases", default=None)
    ap.add_argument("--replot", action="store_true",
                    help="只从已有 CSV 重画图/表，不重跑仿真")
    a = ap.parse_args(argv)
    if a.replot:
        return replot(a)
    NB.set_num_threads(a.threads)

    ev = load_events()
    sigmas = [float(x) for x in a.sigmas.split(",")] if a.sigmas else SIGMAS
    biases = [float(x) for x in a.biases.split(",")] if a.biases else BIASES
    rows = []
    t0 = time.time()
    for seq in (a.seqs or sorted(ev)):
        corners = os.path.join(DK, "corners_seq%s_locked.npz" % seq)
        env = RC.Env(seq, verbose=False,
                     corners=corners if os.path.exists(corners) else None)
        NB.coarse_nb(env, np.zeros((4, 2)), path=None)
        base_xy = env.map_xy.copy()
        conds = [("jitter", s, 0.0) for s in sigmas] + [("bias", 0.0, b) for b in biases]
        for cond, sigma, bias in conds:
            xy = base_xy.copy()
            if cond == "jitter":
                if sigma > 0:
                    rng = np.random.default_rng(12345)
                    xy = xy + rng.normal(0.0, sigma, size=xy.shape)
            else:
                d = np.array([np.cos(np.radians(45.0)), np.sin(np.radians(45.0))])
                xy = xy + bias * d
            rebuild(env, xy)
            for (k0, seed) in ev[seq]:
                k1 = ladder_k1(env, k0, a.D, seed)
                if k1 is None or k1 >= len(env.P):
                    continue
                r = RC.eval_window(env, k0, k1, seed, numba=True)
                if r is None:
                    continue
                eff = r["fine"] if np.isfinite(r["fine"]) else r["err_dir"]
                rows.append(dict(seq=seq, k0=k0, seed=seed, cond=cond,
                                 sigma=sigma, bias=bias, D=a.D, M=r["n"],
                                 err_pos=r["err_pos"], err_dir=r["err_dir"],
                                 fine=r["fine"], err_eff=eff))
            print("[seq%s] %s sigma=%.2f bias=%.2f done (%.0f s)"
                  % (seq, cond, sigma, bias, time.time() - t0), flush=True)

    with open(a.csv_out, "w", newline="", encoding="utf-8-sig") as fh:
        cols = ["seq", "k0", "seed", "cond", "sigma", "bias", "D", "M",
                "err_pos", "err_dir", "fine", "err_eff"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader(); w.writerows(rows)

    summarize(rows, sigmas, biases, a.fig, a.md_out, a.csv_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
