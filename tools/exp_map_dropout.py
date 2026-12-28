# -*- coding: utf-8 -*-
"""exp_map_dropout.py —— 地图不完整：整片街区缺失

OSM 最常见的误差不是每个角点抖动，而是**整栋建筑/整个街区缺失**。
本脚本按 50 m 瓦片随机删除地图墙角（10% / 20% / 30% 的瓦片），重建 KD-tree 与打分场，
再跑 82 个事件（D=150 m）。与 `exp_osm_noise.py` 的高斯抖动互补。

用法：
    python tools/exp_map_dropout.py --threads 8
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
from exp_osm_noise import load_events       # noqa: E402

DK = os.path.join(ROOT, "data", "kitti")
FRACS = [0.0, 0.10, 0.20, 0.30]
TILE = 50.0


def rebuild_subset(env, base_map, mask):
    env.map = base_map[mask]
    env.map_xy = env.map[:, :2]
    env.map_t = RC.t_of_dir(env.map[:, 4], env.map[:, 5])
    env.map_tree = cKDTree(env.map_xy)
    env._build_fields()
    env.Cp = np.pad(env.C, 2)
    env.Cpx0, env.Cpy0 = env.fx0 - RC.FINE_RES, env.fy0 - RC.FINE_RES


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--D", type=float, default=150.0)
    ap.add_argument("--csv-out", default=os.path.join(DK, "map_dropout.csv"))
    ap.add_argument("--md-out", default=os.path.join(DK, "map_dropout.md"))
    ap.add_argument("--seqs", nargs="+", default=None)
    a = ap.parse_args(argv)
    NB.set_num_threads(a.threads)

    ev = load_events()
    rows = []
    t0 = time.time()
    for seq in (a.seqs or sorted(ev)):
        corners = os.path.join(DK, "corners_seq%s_locked.npz" % seq)
        env = RC.Env(seq, verbose=False,
                     corners=corners if os.path.exists(corners) else None)
        NB.coarse_nb(env, np.zeros((4, 2)), path=None)
        base_map = env.map.copy()
        # 每个瓦片的键
        ix = np.floor(base_map[:, 0] / TILE).astype(np.int64)
        iy = np.floor(base_map[:, 1] / TILE).astype(np.int64)
        keys = np.stack([ix, iy], 1)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        for f in FRACS:
            rng = np.random.default_rng(20261102)
            drop = rng.random(len(uniq)) < f
            mask = ~drop[inv]
            rebuild_subset(env, base_map, mask)
            for (k0, seed) in ev[seq]:
                k1 = ladder_k1(env, k0, a.D, seed)
                if k1 is None or k1 >= len(env.P):
                    continue
                r = RC.eval_window(env, k0, k1, seed, numba=True)
                if r is None:
                    continue
                eff = r["fine"] if np.isfinite(r["fine"]) else r["err_dir"]
                rows.append(dict(seq=seq, k0=k0, seed=seed, frac=f,
                                 kept=float(mask.mean()), err_eff=eff))
            print("[seq%s] drop=%.2f done (%.0f s)" % (seq, f, time.time() - t0),
                  flush=True)

    with open(a.csv_out, "w", newline="", encoding="utf-8-sig") as fh:
        cols = ["seq", "k0", "seed", "frac", "kept", "err_eff"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader(); w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[r["frac"]].append(r)
    L = ["# 地图不完整（50 m 瓦片随机缺失，82 事件，D=150 m）", "",
         "| 缺失瓦片比例 | n | R@2 | R@5 | R@10 | 中位误差 |",
         "|---|---|---|---|---|---|"]
    for f in FRACS:
        R = groups.get(f, [])
        if not R:
            continue
        e = np.array([x["err_eff"] for x in R], float)
        L.append("| %.0f%% | %d | %.1f | %.1f | %.1f | %.2f |"
                 % (100 * f, len(R), 100 * np.mean(e <= 2), 100 * np.mean(e <= 5),
                    100 * np.mean(e <= 10), np.median(e)))
    txt = "\n".join(L) + "\n"
    open(a.md_out, "w", encoding="utf-8").write(txt)
    print(txt)
    print("wrote", a.csv_out, a.md_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
