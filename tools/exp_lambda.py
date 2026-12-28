# -*- coding: utf-8 -*-
"""exp_lambda.py —— 方向指纹权重 λ 的敏感性

λ = 0 / 0.1 / 0.2 / 0.3，82 事件，D=150 m，其余管线不变。
回答"λ=0.2 是不是挑出来的"。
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
from exp_osm_noise import load_events       # noqa: E402

DK = os.path.join(ROOT, "data", "kitti")
LAMS = [0.0, 0.1, 0.2, 0.3, 0.5]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--D", type=float, default=150.0)
    ap.add_argument("--seqs", nargs="+", default=None)
    ap.add_argument("--csv-out", default=os.path.join(DK, "lambda_sweep.csv"))
    ap.add_argument("--md-out", default=os.path.join(DK, "lambda_sweep.md"))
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
        for lam in LAMS:
            for (k0, seed) in ev[seq]:
                k1 = ladder_k1(env, k0, a.D, seed)
                if k1 is None or k1 >= len(env.P):
                    continue
                r = RC.eval_window(env, k0, k1, seed, lam=lam, numba=True)
                if r is None:
                    continue
                eff = r["fine"] if np.isfinite(r["fine"]) else r["err_dir"]
                rows.append(dict(seq=seq, k0=k0, seed=seed, lam=lam, D=a.D,
                                 err=eff))
            print("[seq%s] lam=%.1f done (%.0f s)" % (seq, lam, time.time() - t0),
                  flush=True)

    with open(a.csv_out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["seq", "k0", "seed", "lam", "D", "err"])
        w.writeheader(); w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[r["lam"]].append(r)
    L = ["# 方向指纹权重 λ 敏感性（82 事件，D=150 m）", "",
         "| λ | n | R@1 | R@2 | R@5 | 中位误差 |", "|---|---|---|---|---|---|"]
    for lam in LAMS:
        R = groups.get(lam, [])
        if not R:
            continue
        e = np.array([x["err"] for x in R], float)
        L.append("| %.1f | %d | %.1f | %.1f | %.1f | %.2f |"
                 % (lam, len(R), 100*np.mean(e <= 1), 100*np.mean(e <= 2),
                    100*np.mean(e <= 5), np.median(e)))
    txt = "\n".join(L) + "\n"
    open(a.md_out, "w", encoding="utf-8").write(txt)
    print(txt)
    print("wrote", a.csv_out, a.md_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
