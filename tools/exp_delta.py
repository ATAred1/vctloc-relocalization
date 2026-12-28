# -*- coding: utf-8 -*-
"""exp_delta.py —— 跨窗口时间间隔 Δ 的敏感性

agree_t 用相隔 Δ 帧的两个窗口；本文取 Δ=20。本脚本在 82 个事件（D=150 m）上
同时计算 Δ = 10 / 20 / 30 的 agree_t，并比较：

* agree_t 对"正确/错误"的 AUC；
* 用固定门（agree_t ≤ 6 m 且 margin_n ≥ 0.03）时的判定/正确/误锁率。

回答"Δ=20 是不是挑出来的"。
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
from exp_osm_noise import load_events                    # noqa: E402

DK = os.path.join(ROOT, "data", "kitti")
DELTAS = [10, 20, 30]


def auc(pos, neg):
    pos = [p for p in pos if np.isfinite(p)]
    neg = [n for n in neg if np.isfinite(n)]
    if not pos or not neg:
        return np.nan
    a = np.concatenate([pos, neg])
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a)); sv = a[o]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--D", type=float, default=150.0)
    ap.add_argument("--csv-out", default=os.path.join(DK, "delta_sweep.csv"))
    ap.add_argument("--md-out", default=os.path.join(DK, "delta_sweep.md"))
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
            err = float(np.hypot(r1["pose"][0] - truth[0],
                                 r1["pose"][1] - truth[1]))
            m = r1["margin"] / max(r1["n"], 1)
            rec = dict(seq=seq, k0=k0, seed=seed, err=err, margin_n=m)
            for d in DELTAS:
                k0b, k1b = k0 + d, k1 + d
                ag = np.nan
                if k1b < N:
                    (pc, tc), _x, _t, pathb, _ptb = window_split(env, k0b, k1b, seed)
                    r2 = solve(env, pc, tc, pathb, fine=True)
                    if r2 is not None:
                        back = backmap(env, r2["pose"], k0, k0b, seed)
                        ag = float(np.hypot(r1["pose"][0] - back[0],
                                            r1["pose"][1] - back[1]))
                rec["agree%d" % d] = ag
            rows.append(rec)
        print("[seq%s] done (%.0f s)" % (seq, time.time() - t0), flush=True)

    with open(a.csv_out, "w", newline="", encoding="utf-8-sig") as fh:
        cols = ["seq", "k0", "seed", "err", "margin_n"] + ["agree%d" % d for d in DELTAS]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader(); w.writerows(rows)

    L = ["# Δ 敏感性（82 事件，D=150 m）", "",
         "| Δ (帧) | n | AUC(agree) | 判定率 | 正确率 | 误锁率 | 弃权率 |",
         "|---|---|---|---|---|---|---|"]
    for d in DELTAS:
        R = [r for r in rows if np.isfinite(r["agree%d" % d])]
        if not R:
            continue
        ok = [r for r in R if r["err"] <= 2]
        bad = [r for r in R if r["err"] > 2]
        A = auc([r["agree%d" % d] for r in ok], [r["agree%d" % d] for r in bad])
        decl = [r for r in R if r["agree%d" % d] <= 6.0 and r["margin_n"] >= 0.03]
        cor = [r for r in decl if r["err"] <= 2]
        L.append("| %d | %d | %.3f | %.1f%% | %.1f%% | %.1f%% | %.1f%% |"
                 % (d, len(R), A, 100*len(decl)/len(R), 100*len(cor)/len(R),
                    100*(len(decl)-len(cor))/len(R),
                    100*(len(R)-len(decl))/len(R)))
    txt = "\n".join(L) + "\n"
    open(a.md_out, "w", encoding="utf-8").write(txt)
    print(txt)
    print("wrote", a.csv_out, a.md_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
