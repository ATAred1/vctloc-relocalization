# -*- coding: utf-8 -*-
"""exp_obs_noise.py —— 观测噪声鲁棒性：丢墙角 / 加离群点

论文的卖点是"每帧 4–5 个几何墙角"的稀疏观测，因此必须回答：
**传感器漏检和误检会把结果破坏到什么程度？**

条件
----
* drop p：每个观测墙角以概率 p 被丢弃（p = 0 / 0.1 / 0.2 / 0.3）；
* outlier q：额外加入 q·M 个随机离群点（q = 0.1 / 0.2）；
* combined：drop 20% + outlier 10%。

协议：82 个事件（D=150 m），同一窗口、同一地图、同一里程计，只扰动观测集合。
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
from exp_confident_stop import ladder_k1                # noqa: E402
from exp_selfcheck2 import solve                         # noqa: E402
from exp_osm_noise import load_events                    # noqa: E402

DK = os.path.join(ROOT, "data", "kitti")
CONDS = [("base", 0.0, 0.0), ("drop10", 0.10, 0.0), ("drop20", 0.20, 0.0),
         ("drop30", 0.30, 0.0), ("out10", 0.0, 0.10), ("out20", 0.0, 0.20),
         ("drop20_out10", 0.20, 0.10)]


def perturb(pos, t, drop, out, rng):
    n = len(pos)
    keep = rng.random(n) >= drop
    if keep.sum() < 4:
        keep[:4] = True
    p, tt = pos[keep], t[keep]
    if out > 0 and len(p):
        k = max(1, int(round(out * n)))
        c = p.mean(axis=0)
        fake = c + rng.uniform(-60.0, 60.0, size=(k, 2))
        ft = rng.choice(tt, size=k, replace=True)
        p = np.vstack([p, fake])
        tt = np.concatenate([tt, ft])
    return p, tt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--D", type=float, default=150.0)
    ap.add_argument("--csv-out", default=os.path.join(DK, "obs_noise.csv"))
    ap.add_argument("--md-out", default=os.path.join(DK, "obs_noise.md"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "figs", "obs_noise"))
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
        N = len(env.P)
        # 每个事件只算一次窗口
        cache = []
        for (k0, seed) in ev[seq]:
            k1 = ladder_k1(env, k0, a.D, seed)
            if k1 is None or k1 >= N:
                continue
            pos, tim, truth, path = env.window(k0, k1, seed)
            if len(pos) < 4:
                continue
            cache.append((k0, seed, pos, tim, path, truth))
        for (name, drop, out) in CONDS:
            for (k0, seed, pos, tim, path, truth) in cache:
                ci = [c[0] for c in CONDS].index(name)
                rng = np.random.default_rng(int(seq) * 1000003 + k0 * 1009 + seed * 101 + ci)
                p, tt = perturb(pos, tim, drop, out, rng)
                r = solve(env, p, tt, path, fine=True)
                if r is None:
                    continue
                eff = float(np.hypot(r["pose"][0] - truth[0], r["pose"][1] - truth[1]))
                rows.append(dict(seq=seq, k0=k0, seed=seed, cond=name,
                                 M=len(pos), M_used=len(p), err_eff=eff,
                                 err_coarse=(float(np.hypot(r["pose_coarse"][0] - truth[0],
                                                           r["pose_coarse"][1] - truth[1]))
                                 if "pose_coarse" in r else np.nan)))
            print("[seq%s] %s done (%.0f s)" % (seq, name, time.time() - t0), flush=True)

    with open(a.csv_out, "w", newline="", encoding="utf-8-sig") as fh:
        cols = ["seq", "k0", "seed", "cond", "M", "M_used", "err_eff", "err_coarse"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader(); w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[r["cond"]].append(r)
    L = ["# 观测噪声鲁棒性（82 事件，D=%.0f m）" % a.D, "",
         "| 条件 | n | R@2 | R@5 | R@10 | 中位误差 |",
         "|---|---|---|---|---|---|"]
    for name, _, _ in CONDS:
        R = groups.get(name, [])
        if not R:
            continue
        e = np.array([x["err_eff"] for x in R], float)
        L.append("| %s | %d | %.1f | %.1f | %.1f | %.2f |"
                 % (name, len(R), 100 * np.mean(e <= 2), 100 * np.mean(e <= 5),
                    100 * np.mean(e <= 10), np.median(e)))
    txt = "\n".join(L) + "\n"
    open(a.md_out, "w", encoding="utf-8").write(txt)
    print(txt)
    print("wrote", a.csv_out, a.md_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
