# -*- coding: utf-8 -*-
"""prep_wall_obs.py —— 离线预处理每帧的"墙面点 + 法向"观测

为什么离线做
------------
墙段约束需要 LiDAR 的**墙面点及其法向**。法向来自邻域 PCA，是本帧点云的内蕴量、
**与位姿无关**（位姿变化只做 2D 旋转平移）。所以每帧只需算一次，之后粒子滤波里
只需对粒子做变换 + 距离/法向查表 —— 这是把墙段约束做得起的关键。

输出（npz，压缩）：
    frame      (N,)     帧号
    off        (N+1,)   第 i 帧的墙面点在该帧段内的偏移
    pts        (M,2)    车体系墙面点 xy（z 向上系，与 T_local 同系）
    nrm        (M,2)    对应的水平法向（单位向量）
    meta       标量     参数记录

用法
----
    python tools/prep_wall_obs.py --seq 00 --k0 1500 --k1 1900 --stride 8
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

import diag_wall_constraint as DWC   # noqa: E402
import diag_covisibility as DC      # noqa: E402

VELO_ROOT = r"F:\数据\下载\data_odometry_velodyne\dataset"


def main(argv=None):
    ap = argparse.ArgumentParser(description="预处理墙面点+法向")
    ap.add_argument("--seq", default="00")
    ap.add_argument("--k0", type=int, default=0)
    ap.add_argument("--k1", type=int, default=0, help="0 = 到序列末尾")
    ap.add_argument("--stride", type=int, default=8, help="墙面点抽稀")
    ap.add_argument("--normal-radius", type=float, default=1.0)
    ap.add_argument("--z-band", type=float, nargs=2, default=[0.4, 6.0])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    from kitti import KittiSession
    sess = KittiSession(os.path.join(ROOT, "data", "kitti"), args.seq, velo_root=VELO_ROOT)
    n_all = len(sess.t_velo)
    k1 = n_all if args.k1 <= 0 else min(args.k1, n_all)
    out = args.out or os.path.join(ROOT, "data", "kitti", "wall_obs_%s_%d_%d.npz"
                                   % (args.seq, args.k0, k1))
    print("[prep] seq%s 帧 %d..%d（共 %d 帧），stride=%d，法向半径 %.2f m"
          % (args.seq, args.k0, k1, k1 - args.k0, args.stride, args.normal_radius))

    frames, offs, P, N = [], [0], [], []
    t0 = time.time()
    for i, k in enumerate(range(args.k0, k1)):
        xyz, _ = sess.get_velo(k)
        pts, nrm = DWC.wall_points_from_xyz(
            xyz, r_max=50.0, stride=args.stride,
            z_band=tuple(args.z_band), normal_radius=args.normal_radius)
        frames.append(k)
        P.append(pts[:, :2].astype(np.float32))
        N.append(nrm.astype(np.float32))
        offs.append(offs[-1] + len(pts))
        if (i + 1) % 50 == 0:
            print("      %d/%d 帧（%.0fs，平均 %d 点/帧）"
                  % (i + 1, k1 - args.k0, time.time() - t0, offs[-1] // (i + 1)))
    pts = np.vstack(P) if P else np.zeros((0, 2), np.float32)
    nrm = np.vstack(N) if N else np.zeros((0, 2), np.float32)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, frame=np.array(frames, np.int32), off=np.array(offs, np.int64),
                        pts=pts, nrm=nrm,
                        meta=np.array([args.stride, args.normal_radius], np.float32))
    print("[prep] 写出 %s：%d 帧，%d 个墙面点（%.1f MB，共 %.0fs）"
          % (out, len(frames), len(pts), os.path.getsize(out) / 1e6, time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
