# -*- coding: utf-8 -*-
"""exp_rung_scan.py —— 全档扫描：每个事件把所有 D 档的位姿与自检信号都记下来

为什么单独做
------------
`exp_closed_loop.py --log-rungs` 只记录到**原规则停止的那一档**；想离线比较
更严/更松的停止规则时，后面的档缺失。本脚本不做跟踪、不做重锚，只跑阶段 1：

    window → solve → margin_n → agree_t（后移 delta 帧再解、用同一段里程计回推）

对每个事件跑完整个阶梯，写一张长表。之后 `anytime_eval.py` 可以在这张表上
模拟任意 Fixed-D / margin-only / agree-only / 双信号规则。

用法：
    python tools/exp_rung_scan.py --seq 06 --all-anchors --step 30 --seeds 2 --threads 4
    python tools/exp_rung_scan.py --seq 00 --all-anchors --step 30 --seeds 2 --threads 4
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import reloc_coldstart as RC                       # noqa: E402
import numba_coarse as NB                          # noqa: E402
from exp_confident_stop import window_split, ladder_k1   # noqa: E402
from exp_selfcheck2 import solve, backmap          # noqa: E402

DK = os.path.join(ROOT, "data", "kitti")
COLS = ["seq", "k0", "seed", "D", "k1", "frames", "M",
        "pose_x", "pose_y", "pose_yaw", "margin_n", "agree_t", "agree_valid",
        "err_lock", "err_coarse", "valid"]


def load_done(path, expected=None):
    """读断点；顺手清掉"事件写到一半就关机"留下的不完整组。

    一个完整事件应有 `expected` 行；若某组少于 expected 且没有终止行（k1=-1），
    就认为它没写完，从文件里删掉，下次重跑。
    """
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    from collections import OrderedDict
    groups = OrderedDict()
    for r in rows:
        groups.setdefault((int(float(r["k0"])), int(float(r["seed"]))), []).append(r)
    done, keep = set(), []
    for key, rs in groups.items():
        terminal = any(int(float(x.get("k1", -1))) < 0 for x in rs)
        complete = expected is None or len(rs) >= expected or terminal
        if complete:
            done.add(key)
            keep.extend(rs)
    if len(keep) != len(rows):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            w.writeheader()
            w.writerows(keep)
        print("[resume] dropped %d rows from an incomplete event" % (len(rows) - len(keep)),
              flush=True)
    return done


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="06")
    ap.add_argument("--step", type=int, default=30)
    ap.add_argument("--all-anchors", action="store_true")
    ap.add_argument("--n-anchors", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--ladder", default="20,30,40,50,60,75,90,110,130,150,175,200,225,250")
    ap.add_argument("--delta", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--odo", default="sim", choices=("sim", "oxts"))
    ap.add_argument("--corners", default=None)
    ap.add_argument("--allow-legacy-corners", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    NB.set_num_threads(a.threads)
    corners = a.corners or RC.default_corners(a.seq, a.allow_legacy_corners)
    env = RC.Env(a.seq, verbose=True, corners=corners, odo=a.odo)
    ladder = [float(x) for x in a.ladder.split(",")]
    N = len(env.P)
    grid = list(range(0, max(1, N - 220), a.step))
    if a.all_anchors:
        picks = list(grid)
    else:
        picks = sorted({grid[i] for i in np.linspace(0, len(grid) - 1,
                                                     a.n_anchors).astype(int)})
    out = a.out or os.path.join(DK, "rung_scan_%s.csv" % a.seq)
    done = load_done(out, len(ladder))
    header = not os.path.exists(out) or os.path.getsize(out) == 0
    fh = open(out, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=COLS)
    if header:
        w.writeheader()
        fh.flush()
    print("[seq%s] %d anchors × %d seeds = %d events; done=%d; out=%s"
          % (a.seq, len(picks), a.seeds, len(picks) * a.seeds, len(done), out),
          flush=True)
    t0 = time.time()
    n_ev = 0
    for k0 in picks:
        for seed in range(1, a.seeds + 1):
            if (k0, seed) in done:
                continue
            for D in ladder:
                k1 = ladder_k1(env, k0, D, seed)
                if k1 is None:
                    w.writerow(dict(seq=a.seq, k0=k0, seed=seed, D=D, k1=-1,
                                    frames=0, M=0, pose_x="", pose_y="", pose_yaw="",
                                    margin_n="", agree_t="", agree_valid=0,
                                    err_lock="", err_coarse="", valid=0))
                    break
                (pa, ta), (pb, tb), truth, path, pt = window_split(env, k0, k1, seed)
                allpos = np.vstack([pa, pb]) if len(pb) else pa
                allt = np.concatenate([ta, tb]) if len(tb) else ta
                r1 = solve(env, allpos, allt, path, fine=True)
                if r1 is None:
                    w.writerow(dict(seq=a.seq, k0=k0, seed=seed, D=D, k1=k1,
                                    frames=k1 - k0, M=len(allpos),
                                    pose_x="", pose_y="", pose_yaw="",
                                    margin_n="", agree_t="", agree_valid=0,
                                    err_lock="", err_coarse="", valid=0))
                    continue
                # 时序一致性：后移 delta 帧再解一次，用同一段里程计回推
                agree_t = np.nan
                k0b, k1b = k0 + a.delta, k1 + a.delta
                if k1b < N:
                    (pc, tc), _x, _t, pathb, _ptb = window_split(env, k0b, k1b, seed)
                    r2 = solve(env, pc, tc, pathb, fine=True)
                    if r2 is not None:
                        back = backmap(env, r2["pose"], k0, k0b, seed)
                        agree_t = float(np.hypot(r1["pose"][0] - back[0],
                                                 r1["pose"][1] - back[1]))
                margin_n = r1["margin"] / max(r1["n"], 1)
                err_lock = float(np.hypot(r1["pose"][0] - truth[0],
                                          r1["pose"][1] - truth[1]))
                err_c = ""
                if "pose_coarse" in r1:
                    err_c = float(np.hypot(r1["pose_coarse"][0] - truth[0],
                                           r1["pose_coarse"][1] - truth[1]))
                w.writerow(dict(seq=a.seq, k0=k0, seed=seed, D=D, k1=k1,
                                frames=k1 - k0, M=r1["n"],
                                pose_x=float(r1["pose"][0]),
                                pose_y=float(r1["pose"][1]),
                                pose_yaw=float(r1["pose"][2]),
                                margin_n=margin_n,
                                agree_t=(agree_t if np.isfinite(agree_t) else ""),
                                agree_valid=int(np.isfinite(agree_t)),
                                err_lock=err_lock, err_coarse=err_c, valid=1))
            fh.flush()
            n_ev += 1
            if n_ev % 10 == 0:
                print("  %d events, %.0f s, %.1f s/event"
                      % (n_ev, time.time() - t0, (time.time() - t0) / n_ev),
                      flush=True)
    fh.close()
    print("done %d events in %.0f s -> %s" % (n_ev, time.time() - t0, out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
