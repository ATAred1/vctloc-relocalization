# -*- coding: utf-8 -*-
"""diag_wall_constraint.py —— P2 墙段约束：比角点约束强多少？（SNR 对照）

动机（见 EXPERIMENTS.md §11）
----------------------------
§10 认为"观测太稀"，§11 用实验把它推翻了：放宽墙面门让观测 +24%，SNR 反而从 21.5× 掉到 15.1×。
结论是**约束的"形状"比"条数"重要**。于是本脚本把约束从**角点**升级成**带朝向的墙段**：

  · 角点约束（v8 现状）：观测点落到地图角点 3 m 内 → 每帧 3.3 个内点，SNR 21.5×；
  · 墙段约束（本脚本）：LiDAR 的**墙面点**落到地图**墙段** 1 m 内、且**法向一致**才算内点
    （"点在墙附近"是不够的，错位到一条平行墙上距离也小；法向一致才排除这种别解）。

用同一个信噪比口径对比：真值位姿的内点比例 vs 全图随机位姿的分布。

用法
----
    python tools/diag_wall_constraint.py --n-frames 12 --n-rand 40
    python tools/diag_wall_constraint.py --n-frames 12 --n-rand 40 --d 1.0 --ang 30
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

VELO_ROOT = r"F:\数据\下载\data_odometry_velodyne\dataset"


def wall_points_from_xyz(xyz, r_max=50.0, min_r=3.0, z_band=(0.4, 6.0), stride=6,
                         normal_radius=1.0):
    """单帧点云 -> (pts (M,3), nrm (M,2))：竖直墙面候选点 + 其**水平法向**。

    没有语义标签时的替代：挑"离地高度带内"的点，再用邻域 PCA 估计水平法向
    （竖直立面的法向是水平的）。法向用于与地图墙段法向做一致性判定。
    """
    p = np.asarray(xyz, dtype=float)
    if len(p) == 0:
        return np.zeros((0, 3)), np.zeros((0, 2))
    r = np.linalg.norm(p[:, :2], axis=1)
    keep = (r > min_r) & (r < r_max) & (p[:, 2] > z_band[0]) & (p[:, 2] < z_band[1])
    q = p[keep]
    if len(q) < 10:
        return np.zeros((0, 3)), np.zeros((0, 2))
    # 邻域 PCA 估法向（只用 xy，得到水平法向）
    tree = cKDTree(q[:, :2])
    nrm = np.zeros((len(q), 2))
    for i, nb in enumerate(tree.query_ball_point(q[:, :2], normal_radius)):
        if len(nb) < 5:
            continue
        X = q[nb][:, :2]
        X = X - X.mean(axis=0)
        C = X.T @ X
        w, v = np.linalg.eigh(C)
        nrm[i] = v[:, 0]                      # 最小特征值方向 = 法向
    ok = np.linalg.norm(nrm, axis=1) > 0.5
    return q[ok][::stride], nrm[ok][::stride]


def prep_map_segments(seg):
    """墙段几何预计算：端点、切向、单位法向。"""
    A, B = seg[:, :2], seg[:, 2:]
    e = B - A
    L = np.linalg.norm(e, axis=1)
    L[L < 1e-9] = 1e-9
    u = e / L[:, None]
    n = np.stack([-u[:, 1], u[:, 0]], axis=1)          # 左法向
    mid = 0.5 * (A + B)
    return A, e, L, u, n, mid, cKDTree(mid)


def inlier_stats(pose_xy, yaw, pts_body, nrm_body, seg_geo, r_max=60.0,
                 d_thr=1.0, ang_thr_deg=30.0, use_normal=True):
    """候选位姿下的墙段内点比例（距离 + 可选法向一致性）。

    法向一致性用**地图墙段法向**与**点云估计法向**的夹角（法向无方向，取 |cos|）。
    这才是"点落在墙上且墙的朝向也对"的正确判据；用段端点方向做夹角是错的（已验证）。
    """
    if len(pts_body) == 0:
        return 0, 0, 0.0
    A, e, L, u, n_map, mid, tree = seg_geo
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    Pw = pts_body[:, :2] @ R.T + np.asarray(pose_xy)[None, :]
    Nw = nrm_body @ R.T
    cand = tree.query_ball_point(pose_xy, r_max + 40.0)
    if len(cand) == 0:
        return len(Pw), 0, 0.0
    cand = np.asarray(cand)
    Ac, ec, L2c, uc, nc = A[cand], e[cand], (L[cand] ** 2)[:, None], u[cand], n_map[cand]
    best_d = np.full(len(Pw), np.inf)
    best_ang = np.zeros(len(Pw))
    for m0 in range(0, len(Pw), 512):
        m1 = min(m0 + 512, len(Pw))
        Q = Pw[m0:m1]
        A_dot_e = np.einsum("ki,ki->k", Ac, ec)
        t = np.clip((Q @ ec.T - A_dot_e[None, :]) / L2c.T, 0.0, 1.0)
        px = Ac[None, :, 0] + t * ec[None, :, 0]
        py = Ac[None, :, 1] + t * ec[None, :, 1]
        dist = np.hypot(Q[:, 0][:, None] - px, Q[:, 1][:, None] - py)
        if use_normal:
            cosn = np.abs(Nw[m0:m1] @ nc.T)                # (m,K) 法向夹角 |cos|
            ang = np.degrees(np.arccos(np.clip(cosn, 0.0, 1.0)))
            # 距离合格的前提下，取"法向最一致"的那条段
            score = np.where(dist <= d_thr, ang, 1e6)
            j = np.argmin(score, axis=1)
            rows = np.arange(m1 - m0)
            best_d[m0:m1] = dist[rows, j]
            best_ang[m0:m1] = ang[rows, j]
        else:
            j = np.argmin(dist, axis=1)
            rows = np.arange(m1 - m0)
            best_d[m0:m1] = dist[rows, j]
    ok = (best_d <= d_thr) & (best_ang <= ang_thr_deg if use_normal else True)
    return len(Pw), int(ok.sum()), float(ok.mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description="墙段约束 SNR 对照")
    ap.add_argument("--seq", default="00")
    ap.add_argument("--n-frames", type=int, default=12)
    ap.add_argument("--n-rand", type=int, default=40)
    ap.add_argument("--radius", type=float, default=150.0)
    ap.add_argument("--r-max", type=float, default=60.0)
    ap.add_argument("--d", type=float, default=1.0, help="点到墙段距离阈值 (m)")
    ap.add_argument("--ang", type=float, default=30.0, help="法向一致性阈值 (deg)")
    ap.add_argument("--gate", type=float, default=3.0, help="角点内点门 (m)，与 v8 的 GATE 一致")
    ap.add_argument("--stride", type=int, default=6, help="墙面点抽稀")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from kitti import KittiSession
    P, Tz = DC.load_seq00_utm()
    lo = P[:, :2].min(0) - 250.0
    hi = P[:, :2].max(0) + 250.0
    polys, _ = BD.load_osm_polys(os.path.join(ROOT, "osm", "karlsruhe.osm"),
                                 DC.POLYS_CACHE, bbox=(lo[0], lo[1], hi[0], hi[1]),
                                 verbose=True)
    seg, tan = BD.segments_from_polys(polys)
    seg_geo = prep_map_segments(seg)
    print("[map] 墙段 %d 条；d_thr=%.1f m；法向阈 %.0f°（可关）；R_max=%.0f m"
          % (len(seg), args.d, args.ang, args.r_max))

    sess = KittiSession(os.path.join(ROOT, "data", "kitti"), args.seq, velo_root=VELO_ROOT)
    rng = np.random.default_rng(args.seed)
    z = np.load(os.path.join(DC.V8, "corners_seq00_all.npz"))
    body, frame = z["body"], z["frame"]
    pm = np.load(os.path.join(ROOT, "data", "kitti", "karlsruhe_polemeans.npz"))["polemeans"]
    kp = ((pm[:, 0] > lo[0]) & (pm[:, 0] < hi[0]) & (pm[:, 1] > lo[1]) & (pm[:, 1] < hi[1]))
    C = pm[kp][:, :2]
    print("[obs] v8 墙角观测 %d 个；走廊地图角点 %d 个" % (len(body), len(C)))
    f0 = np.unique(frame)
    frames = np.sort(rng.choice(f0, min(args.n_frames, len(f0)), replace=False))

    agg = {True: [], False: [], "combo": [], "corner": []}   # 各模型的 (真值, 随机均值, 随机max, p_ge)
    npts = []
    t0 = time.time()
    for cnt, k in enumerate(frames):
        k = int(k)
        xyz, _ = sess.get_velo(k)
        pts, nrm = wall_points_from_xyz(xyz, r_max=50.0, stride=args.stride)
        if len(pts) < 50:
            continue
        npts.append(len(pts))
        x, y, yaw = P[k]
        # 角点观测（v8 那份）+ 近场地图角点
        b = body[frame == k][:, :2]
        near = C[np.linalg.norm(C - np.array([x, y]), axis=1) <= args.r_max]

        def corner_frac(pose_xy, ya):
            if len(b) == 0 or len(near) == 0:
                return 0.0
            c_, s_ = np.cos(ya), np.sin(ya)
            ow = np.stack([pose_xy[0] + c_ * b[:, 0] - s_ * b[:, 1],
                           pose_xy[1] + s_ * b[:, 0] + c_ * b[:, 1]], axis=1)
            d, _ = cKDTree(near).query(ow, k=1, workers=-1)
            return float(np.sum(d <= args.gate)) / len(b)      # 归一到 [0,1]

        a = rng.uniform(0, 2 * np.pi, args.n_rand)
        r = args.radius * np.sqrt(rng.uniform(0, 1, args.n_rand))
        ys = yaw + rng.uniform(-np.pi, np.pi, args.n_rand)
        poses = [(x + ri * np.cos(ai), y + ri * np.sin(ai), yi)
                 for ai, ri, yi in zip(a, r, ys)]

        wt = inlier_stats((x, y), yaw, pts, nrm, seg_geo, args.r_max, args.d, args.ang,
                          use_normal=True)[2]
        wd = inlier_stats((x, y), yaw, pts, nrm, seg_geo, args.r_max, args.d, args.ang,
                          use_normal=False)[2]
        ct = corner_frac((x, y), yaw)
        for key, fn in (("corner", lambda p: corner_frac(p[:2], p[2])),
                        (True, lambda p: inlier_stats(p[:2], p[2], pts, nrm, seg_geo,
                                                      args.r_max, args.d, args.ang, True)[2]),
                        (False, lambda p: inlier_stats(p[:2], p[2], pts, nrm, seg_geo,
                                                       args.r_max, args.d, args.ang, False)[2]),
                        ("combo", lambda p: corner_frac(p[:2], p[2]) *
                         inlier_stats(p[:2], p[2], pts, nrm, seg_geo, args.r_max,
                                      args.d, args.ang, True)[2])):
            tv = {"corner": ct, True: wt, False: wd,
                  "combo": ct * wt}[key]
            fr = np.array([fn(p) for p in poses])
            agg[key].append((tv, fr.mean(), float(fr.max()), float(np.mean(fr >= tv))))
        if (cnt + 1) % 4 == 0:
            print("      %d/%d 帧（%.0fs）角点 %.3f 墙+法向 %.3f 乘积 %.4f"
                  % (cnt + 1, len(frames), time.time() - t0, ct, wt, ct * wt))

    if not agg[True]:
        print("!! 无有效帧")
        return 1
    print("\n=== 三种约束的判别力（seq%s，%d 帧，%d 个墙面点/帧）==="
          % (args.seq, len(agg[True]), np.mean(npts)))
    print("%-26s %-12s %-10s %-12s %-12s %s"
          % ("模型", "真值内点比", "随机均值", "随机 max", "随机>=真值", "SNR"))
    for key, label in (("corner", "角点（v8 现状）"),
                       (False, "墙段 仅距离 %.1fm" % args.d),
                       (True, "墙段 距离+法向 %.0f°" % args.ang),
                       ("combo", "乘积：角点 × 墙段")):
        A = np.array(agg[key])
        snr = A[:, 0].mean() / max(A[:, 1].mean(), 1e-9)
        print("%-26s %-12.3f %-10.3f %-12.3f %-12.0f%% %.2fx"
              % (label, A[:, 0].mean(), A[:, 1].mean(), A[:, 2].mean(),
                 100 * A[:, 3].mean(), snr))
    return 0


if __name__ == "__main__":
    sys.exit(main())
