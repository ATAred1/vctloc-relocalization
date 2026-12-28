# -*- coding: utf-8 -*-
"""diag_obs_density.py —— 观测增密扫描：观测变多，判别力（SNR）有没有上去？

动机（见 EXPERIMENTS.md §10）
----------------------------
实测 v8 基线每帧只有 1.4 个墙角观测、真值处 0.88 个内点，SNR=18.6×，28% 的随机位姿能撞出
同样的内点数。共视门（P1）已证有害。于是本脚本换方向：**把观测做密**，看 SNR 是否随之提高。

三个增密旋钮（都在现有代码里）：
  1. 放宽单帧墙面门：`min_edge_length / min_wall_pts / min_height`（`virtual_poles_extractor`）；
  2. 缩短墙面滑窗：`window_size` 15 → 8/5（时间上更集中，减少跨帧错配）；
  3. 联合真杆：把 `poles_extractor.detect_poles` 的真杆与墙角一起入观测
     （v8 前期 `m1osm_v4/v5` 做过混合观测，`crossseq_meta.json` 记录真杆约 4.5 个/帧）。

指标与 `diag_osm_inliers.py` 一致：真值位姿内点数 vs 全图随机位姿内点数分布。
另报两个直接可比的量：
  · 观测/帧、有观测的帧占比；
  · "真值内点 > 0"的帧占比（有信号可用的帧比例）。

用法
----
    python tools/diag_obs_density.py                       # 4 个墙角配置 + 真杆，扫 40 帧
    python tools/diag_obs_density.py --n-frames 60 --n-rand 250
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import boundary_descriptor as BD          # noqa: E402
import diag_covisibility as DC            # noqa: E402
import virtual_poles_extractor as vpe     # noqa: E402

VELO_ROOT = r"F:\数据\下载\data_odometry_velodyne\dataset"

# (名字, 墙面门参数 or None=默认, 滑窗帧数, 是否加真杆)
CONFIGS = [
    ("win15+def",    None,                                    15, False),
    ("win15+loose",  dict(min_edge_length=0.5, min_wall_pts=12, min_height=0.8), 15, False),
]


def detect_all(seq_sess, T_local, P_utm, frames, gates, window, want_poles, warm):
    """对给定帧集合跑一次提取，返回 {frame: (M,2) body 系观测 xy}（可含真杆）。"""
    wm = vpe.TemporalWallManager(window_size=window, **(gates or {}))
    out = {}
    fset = set(int(f) for f in frames)
    lo_f = max(0, min(fset) - warm)
    hi_f = max(fset)
    pole_cache = {}
    if want_poles:
        import poles_extractor
        zf = os.path.join(ROOT, "data", "kitti", "m1_poles_sanity.npz")
        if os.path.exists(zf):
            d = np.load(zf)
            for key in d.files:
                if key.startswith("frame_"):
                    pole_cache[int(key.split("_")[1])] = d[key][:, :2]
    for k in range(lo_f, hi_f + 1):
        xyz, _ = seq_sess.get_velo(k)
        vp, _n = wm.update_and_extract(xyz, T_local[k])
        if k not in fset:
            continue
        pts = [vp[:, :2]] if len(vp) else []
        if want_poles:
            if k in pole_cache:
                pts.append(pole_cache[k])
            else:
                import poles_extractor
                p = poles_extractor.detect_poles(
                    xyz, fov_up=3.0, fov_down=-25.0, proj_H=64, proj_W=500,
                    lowest=-1.3, dis_thr=0.2)
                if len(p):
                    pts.append(p[:, :2])
                pole_cache[k] = p[:, :2] if len(p) else np.zeros((0, 2))
        out[k] = np.vstack(pts) if pts else np.zeros((0, 2))
    return out


def inliers(pose_xy, yaw, obs_body, corners, gate):
    if len(obs_body) == 0:
        return 0
    c, s = np.cos(yaw), np.sin(yaw)
    ow = np.stack([pose_xy[0] + c * obs_body[:, 0] - s * obs_body[:, 1],
                   pose_xy[1] + s * obs_body[:, 0] + c * obs_body[:, 1]], axis=1)
    d, _ = cKDTree(corners).query(ow, k=1, workers=-1)
    return int(np.sum(d <= gate))


def zup_chain_from_poses(seq_dir):
    """从 poses.txt+calib.txt 造 z-up 世界位姿链 Tz（锚定与否不影响墙面管理器）。"""
    import re
    poses = np.loadtxt(os.path.join(seq_dir, "poses.txt")).reshape(-1, 3, 4)
    Tc = np.tile(np.eye(4), [len(poses), 1, 1]); Tc[:, :3, :4] = poses
    calib = {}
    for line in open(os.path.join(seq_dir, "calib.txt")):
        m = re.match(r"(\w+):\s*(.*)", line)
        if m:
            calib[m.group(1)] = np.array(m.group(2).split(), float).reshape(-1, 4)
    Tr = np.vstack([calib["Tr"], [0, 0, 0, 1]])
    S4 = np.eye(4); S4[:3, :3] = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    return np.stack([S4 @ (Tc @ Tr)[k] for k in range(len(poses))])


def load_gt(seq):
    """返回 (P (N,3) UTM 位姿 x,y,yaw, Tz (N,4,4) z-up 位姿链)。"""
    seq_dir = os.path.join(DC.V8, "kitti_seq%s" % seq) if seq == "00" else \
        os.path.join(ROOT, "data", "kitti", "sequences", seq)
    Tz = zup_chain_from_poses(seq_dir)
    if seq == "00":
        P, Tz2 = DC.load_seq00_utm()
        return P, Tz2
    f = os.path.join(DC.V8, "P_osm_%s.npz" % seq)
    if not os.path.exists(f):
        raise SystemExit("seq%s 缺 P_osm_%s.npz（UTM 真值）" % (seq, seq))
    return np.load(f)["traj"], Tz


def pick_frames(rng, n, n_total, k0=100):
    """在序列里均匀抽样帧（留出起始热身段）。"""
    lo = min(k0, max(0, n_total - n - 1))
    return np.sort(rng.choice(np.arange(lo, n_total), size=min(n, n_total - lo), replace=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description="观测增密扫描")
    ap.add_argument("--n-frames", type=int, default=40)
    ap.add_argument("--n-rand", type=int, default=250)
    ap.add_argument("--radius", type=float, default=150.0)
    ap.add_argument("--gate", type=float, default=3.0)
    ap.add_argument("--r-max", type=float, default=60.0)
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--seqs", nargs="+", default=["00"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from kitti import KittiSession
    lo_all, hi_all, Ps, Ts = None, None, {}, {}
    for s in args.seqs:
        P, Tz = load_gt(s)
        Ps[s], Ts[s] = P, Tz
        l = P[:, :2].min(0) - 250.0
        h = P[:, :2].max(0) + 250.0
        lo_all = l if lo_all is None else np.minimum(lo_all, l)
        hi_all = h if hi_all is None else np.maximum(hi_all, h)

    polys, _ = BD.load_osm_polys(os.path.join(ROOT, "osm", "karlsruhe.osm"),
                                 DC.POLYS_CACHE, bbox=(lo_all[0], lo_all[1], hi_all[0], hi_all[1]),
                                 verbose=True)
    seg, tan = BD.segments_from_polys(polys)
    pm = np.load(os.path.join(ROOT, "data", "kitti", "karlsruhe_polemeans.npz"))["polemeans"]
    keep = ((pm[:, 0] > lo_all[0]) & (pm[:, 0] < hi_all[0])
            & (pm[:, 1] > lo_all[1]) & (pm[:, 1] < hi_all[1]))
    C = pm[keep][:, :2]
    print("[map] 走廊地图墙角 %d；GATE=%.1f；R_max=%.0f；随机位姿 %d/帧（半径 %.0f m）"
          % (len(C), args.gate, args.r_max, args.n_rand, args.radius))

    rng = np.random.default_rng(args.seed)
    results = []
    for name, gates, window, want_poles in CONFIGS:
        t0 = time.time()
        per_frame_obs, per_frame_hit, snr_rows = [], [], []
        for s in args.seqs:
            sess = KittiSession(os.path.join(ROOT, "data", "kitti"), s, velo_root=VELO_ROOT)
            P, Tz = Ps[s], Ts[s]
            # 帧选择：均匀抽样（seq00 有 v8 观测文件时优先用"确有观测"的帧，便于对齐历史口径）
            zf = os.path.join(DC.V8, "corners_seq00_all.npz")
            if s == "00" and os.path.exists(zf):
                z = np.load(zf)
                f0 = np.unique(z["frame"])
                frames = np.sort(rng.choice(f0, min(args.n_frames, len(f0)), replace=False))
            else:
                frames = pick_frames(rng, args.n_frames, len(P))
            Tfor = Tz
            obs = detect_all(sess, Tfor, P, frames, gates, window, want_poles, args.warm)
            for k in frames:
                k = int(k)
                x, y, yaw = P[k]
                b = obs.get(k, np.zeros((0, 2)))
                per_frame_obs.append(len(b))
                near = np.flatnonzero(np.linalg.norm(C - np.array([x, y]), axis=1) <= args.r_max)
                sub = C[near]
                nt = inliers((x, y), yaw, b, sub, args.gate)
                per_frame_hit.append(nt)
                a = rng.uniform(0, 2 * np.pi, args.n_rand)
                r = args.radius * np.sqrt(rng.uniform(0, 1, args.n_rand))
                ys = yaw + rng.uniform(-np.pi, np.pi, args.n_rand)
                nr = np.array([inliers((x + ri * np.cos(ai), y + ri * np.sin(ai)), yi, b, sub, args.gate)
                               for ai, ri, yi in zip(a, r, ys)])
                snr_rows.append((nt, nr.mean(), float(np.mean(nr >= nt)), float(nr.max())))
        A = np.array(snr_rows)
        res = dict(name=name, window=window, gates=gates, poles=want_poles,
                   obs_mean=float(np.mean(per_frame_obs)),
                   frac_with_obs=float(np.mean(np.array(per_frame_obs) > 0)),
                   hit_mean=float(np.mean(per_frame_hit)),
                   frac_hit=float(np.mean(np.array(per_frame_hit) > 0)),
                   rand_mean=float(A[:, 1].mean()), p_ge=float(A[:, 2].mean()),
                   rand_max=float(A[:, 3].mean()), secs=time.time() - t0)
        res["snr"] = res["hit_mean"] / max(res["rand_mean"], 1e-9)
        results.append(res)
        print("  %-14s obs/帧 %5.2f (有观测 %3.0f%%) | 真值内点 %5.2f (有信号 %3.0f%%) | "
              "随机 %.3f | 随机>=真值 %3.0f%% | SNR %5.1fx | %.0fs"
              % (name, res["obs_mean"], 100 * res["frac_with_obs"], res["hit_mean"],
                 100 * res["frac_hit"], res["rand_mean"], 100 * res["p_ge"], res["snr"],
                 res["secs"]))

    print("\n=== 汇总（按 SNR 排序）===")
    print("%-15s %-8s %-9s %-11s %-11s %-9s %s"
          % ("配置", "obs/帧", "有观测帧", "真值内点", "有信号帧", "SNR", "随机>=真值"))
    for r in sorted(results, key=lambda z: -z["snr"]):
        print("%-15s %-8.2f %-9.0f %-11.2f %-11.0f %-9.1f %.0f%%"
              % (r["name"], r["obs_mean"], 100 * r["frac_with_obs"], r["hit_mean"],
                 100 * r["frac_hit"], r["snr"], 100 * r["p_ge"]))
    if len(results) >= 2:
        o = np.array([r["obs_mean"] for r in results])
        s_ = np.array([r["snr"] for r in results])
        print("\n观测数 vs SNR 的相关系数 r = %.3f（正相关才说明\"增密有效\"）"
              % (np.corrcoef(o, s_)[0, 1] if o.std() > 0 else float("nan")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
