# -*- coding: utf-8 -*-
"""build_pose_osm.py —— 造 `data/kitti/P_osm_<seq>.npz`（OSM 局部米制系的 GT 轨迹）

`P_osm[seq]` 是本仓库冷启动/追踪实验里唯一的真值参考：每帧的 (x, y, yaw)，全部在
**固定原点** lat=49.0029 lon=8.422（EPSG:32632）的 UTM 局部米制系里，与
`karlsruhe_polemeans.npz` / `fields_seq*` 同框。

· seq00：由 KITTI odometry 的 `poses.txt`（cam0 位姿链）+ `calib.txt`（Tr 外参）
  经 z-up 变换 `S4 = [[1,0,0],[0,0,1],[0,-1,0]]` 得到 `Tz`，再用
  `align_seq00_velo.npz`（seq00 里程计→GPS-UTM 的 Umeyama 相似拟合 s,R,t）对齐。
  这正是 v8 `m2_reloc._load_chain()` 的口径，移植时**保持逐字一致**，避免原点/轴向出错。
· seq05/06/07/09/10：直接来自 v8 已经算好的 `P_osm_<seq>.npz`（oxts 航位推算对齐
  OSM 米制系，含 s/R/t 与残差记录），本脚本只做"拷进仓库 + 校验"。

校验（`--check`）：把 GT 轨迹投到 `road_network.npz` 的可行驶区，统计"在路率"。
GT 若与地图错位（原点/尺度/轴向错），在路率会立刻掉到很低。

用法：
    python tools/build_pose_osm.py                 # 生成/拷贝全部 6 个序列
    python tools/build_pose_osm.py --check          # 只做在路率自检
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DK = os.path.join(ROOT, "data", "kitti")
V8 = r"F:\数据\下载\tmp\tmp"
SEQS = ["00", "05", "06", "07", "09", "10"]


def zup_chain(seq_dir):
    """poses.txt + calib.txt -> Tz（z-up 世界系，cam0 位姿链乘 Tr 外参）。"""
    poses = np.loadtxt(os.path.join(seq_dir, "poses.txt")).reshape(-1, 3, 4)
    Tc = np.tile(np.eye(4), [len(poses), 1, 1])
    Tc[:, :3, :4] = poses
    calib = {}
    for line in open(os.path.join(seq_dir, "calib.txt")):
        m = re.match(r"(\w+):\s*(.*)", line)
        if m:
            calib[m.group(1)] = np.array(m.group(2).split(), float).reshape(-1, 4)
    Tr = np.vstack([calib["Tr"], [0, 0, 0, 1]])
    S = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    S4 = np.eye(4)
    S4[:3, :3] = S
    return np.stack([S4 @ (Tc @ Tr)[k] for k in range(len(poses))])


def build_seq00():
    Tz = zup_chain(os.path.join(DK, "sequences", "00"))
    a = np.load(os.path.join(DK, "align_seq00_velo.npz"))
    R2, t2, s = a["R2"], a["t2"], float(a["s"])
    th = float(np.arctan2(R2[1, 0], R2[0, 0]))
    P = np.hstack([Tz[:, :2, 3] @ (s * R2).T + t2,
                   (np.arctan2(Tz[:, 1, 0], Tz[:, 0, 0]) + th)[:, None]]).astype(np.float64)
    out = os.path.join(DK, "P_osm_00.npz")
    np.savez(out, traj=P, s=s, R=R2, t=t2, source="poses.txt+calib.txt+align_seq00_velo.npz")
    print("[pose00] %d 帧 -> %s（s=%.5f, t=(%.1f, %.1f)）" % (len(P), out, s, t2[0], t2[1]))
    return P


def check(seq, P=None):
    z = np.load(os.path.join(DK, "fields_seq%s" % seq, "road_network.npz"))
    dr, dist = z["drivable"], z["dist_m"]
    x0, y0, res = float(z["x0"]), float(z["y0"]), float(z["res"])
    if P is None:
        P = np.load(os.path.join(DK, "P_osm_%s.npz" % seq))["traj"]
    ix = np.floor((P[:, 0] - x0) / res).astype(int)
    iy = np.floor((P[:, 1] - y0) / res).astype(int)
    ok = (ix >= 0) & (ix < dr.shape[1]) & (iy >= 0) & (iy < dr.shape[0])
    on = np.zeros(len(P), bool)
    on[ok] = dr[iy[ok], ix[ok]]
    inb = ok.mean()
    print("[check] seq%s: %d 帧 | 栅格内 %.0f%% | 在可行驶区 %.1f%% | 到路面距离中位 %.1f m p90 %.1f m"
          % (seq, len(P), 100 * inb, 100 * on.mean(),
             float(np.median(dist[iy[ok], ix[ok]])), float(np.percentile(dist[iy[ok], ix[ok]], 90))))
    return float(on.mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description="生成/校验 P_osm_<seq>.npz")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--seqs", nargs="+", default=SEQS)
    args = ap.parse_args(argv)

    if not args.check:
        build_seq00()
        for s in args.seqs:
            if s == "00":
                continue
            src = os.path.join(V8, "P_osm_%s.npz" % s)
            dst = os.path.join(DK, "P_osm_%s.npz" % s)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                print("[pose%s] 拷贝 %s" % (s, dst))
            else:
                print("[pose%s] 已存在 %s" % (s, dst))

    print("\n=== GT 在路率自检（错位会立刻掉下来）===")
    for s in args.seqs:
        try:
            check(s)
        except FileNotFoundError as e:
            print("[check] seq%s 跳过：%s" % (s, e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
