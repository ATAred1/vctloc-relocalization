# -*- coding: utf-8 -*-
"""prep_corners.py —— 为任意序列现场提取墙角观测，存成 exp_wall_track 能读的格式

`exp_wall_track.py` 优先读 `data/kitti/corners_seq<seq>.npz`（键 body/frame，
body 为 body 系 6D [x,y,0.1,z_min,dirx,diry]）。v8 只留了 seq00 的那份，
其余序列（06/10/...）需要现场跑一遍提取器，本脚本就是干这个的。

用法
----
    python tools/prep_corners.py --seq 06 --k0 0 --k1 1101 --stride 1
    python tools/prep_corners.py --seq 06 --k0 0 --k1 200      # 先跑一段试水
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import diag_covisibility as DC          # noqa: E402
import diag_obs_density as DOD          # noqa: E402
import virtual_poles_extractor as vpe   # noqa: E402

VELO_ROOT = r"F:\数据\下载\data_odometry_velodyne\dataset"


def main(argv=None):
    ap = argparse.ArgumentParser(description="现场提取墙角观测")
    ap.add_argument("--seq", default="06")
    ap.add_argument("--k0", type=int, default=0)
    ap.add_argument("--k1", type=int, default=0, help="0 = 到末尾")
    ap.add_argument("--stride", type=int, default=1, help="每多少帧取一帧")
    ap.add_argument("--window", type=int, default=15)
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--wall-edge", type=float, default=None)
    ap.add_argument("--wall-pts", type=int, default=None)
    ap.add_argument("--wall-height", type=float, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    from kitti import KittiSession
    P, Tz = DOD.load_gt(args.seq)
    sess = KittiSession(os.path.join(ROOT, "data", "kitti"), args.seq, velo_root=VELO_ROOT)
    n = len(sess.t_velo)
    k1 = n if args.k1 <= 0 else min(args.k1, n)
    out = args.out or os.path.join(ROOT, "data", "kitti", "corners_seq%s.npz" % args.seq)

    gates = {}
    if args.wall_edge is not None:
        gates["min_edge_length"] = args.wall_edge
    if args.wall_pts is not None:
        gates["min_wall_pts"] = args.wall_pts
    if args.wall_height is not None:
        gates["min_height"] = args.wall_height
    wm = vpe.TemporalWallManager(window_size=args.window, **gates)

    body, fidx = [], []
    t0 = time.time()
    nfr = 0
    for k in range(max(0, args.k0 - args.warm), k1, args.stride):
        xyz, _ = sess.get_velo(k)
        vp, _n = wm.update_and_extract(xyz, Tz[k])
        if k < args.k0:
            continue
        nfr += 1
        if len(vp):
            body.append(vp[:, :6])
            fidx.append(np.full(len(vp), k, np.int32))
        if nfr % 100 == 0:
            print("      %d 帧（%.0fs，累计 %d 个墙角）"
                  % (nfr, time.time() - t0, sum(len(b) for b in body)))
    B = np.vstack(body) if body else np.zeros((0, 6), np.float32)
    F = np.hstack(fidx) if fidx else np.zeros(0, np.int32)
    np.savez_compressed(out, body=B.astype(np.float32), frame=F.astype(np.int32))
    print("[corners] seq%s -> %s：%d 帧有观测，共 %d 个墙角（%.0f%% 的帧非空，%.0fs）"
          % (args.seq, os.path.basename(out), len(np.unique(F)), len(B),
             100 * len(np.unique(F)) / max(nfr, 1), time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
