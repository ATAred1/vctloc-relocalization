# -*- coding: utf-8 -*-
"""diag_covisibility.py —— P1 共视门验证（论文 p2 的 "co-visibility" 论证）

假设（来自 Li et al. 2024 T-IV §V-B 的失败归因）
------------------------------------------------
OSM 给出**完整**建筑轮廓，但 LiDAR 只能看到其中一部分：街对面的背立面、内院墙、
以及被前一栋楼挡住的墙，在点云里**根本没有观测**。v8 的 `MAPRESTR` 是按"到可行驶
道路距离 ≤ K"筛地图角点——筛的是**可行驶性**，不是**可见性**。把不可见的地图角点
留在匹配集合里，等于给打分函数塞噪声（正确位姿也匹配不上它们）。

本脚本用 seq00 的 v8 墙角观测（`corners_seq00_all.npz`，与 tracks 用的同一份）
量化：**加上可见性门之后，地图角点的可匹配率是否显著提高**。

方法
----
对于每一帧（真值位姿已知）：
  1. 取该位姿 R_max 内的地图墙角（"近场角点"）；
  2. 可见性：从位姿向每个角点打一条射线，与**其它角点所属的墙段**求交；
     若交点落在射线与目标角点之间（留 0.5 m 端点余量），判为被遮挡 → 不可见；
  3. 观测：从 `corners_seq00_all.npz` 取该帧的 body 系墙角，用位姿投到地图系；
  4. 指标：近场地图角点中"在 0.6 m 内有观测"的比例（可匹配率），
     分别在**全部 / 仅可见**两种集合上统计。

用法
----
    python tools/diag_covisibility.py --seq 00 --n-frames 60 --r-max 60
    python tools/diag_covisibility.py --seq 00 --n-frames 60 --no-vis    # 只看基线
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import boundary_descriptor as BD  # noqa: E402

V8 = r"F:\数据\下载\tmp\tmp"
POLYS_CACHE = os.path.join(V8, "polys_cache.pkl")


def load_seq00_utm():
    """seq00 的 GPS 锚定 UTM 位姿链（x,y,yaw），与 v8 的 P_osm 同口径。"""
    import re
    seq_dir = os.path.join(V8, "kitti_seq00")
    poses = np.loadtxt(os.path.join(seq_dir, "poses.txt")).reshape(-1, 3, 4)
    Tc = np.tile(np.eye(4), [len(poses), 1, 1]); Tc[:, :3, :4] = poses
    calib = {}
    for line in open(os.path.join(seq_dir, "calib.txt")):
        m = re.match(r"(\w+):\s*(.*)", line)
        if m:
            calib[m.group(1)] = np.array(m.group(2).split(), float).reshape(-1, 4)
    Tr = np.vstack([calib["Tr"], [0, 0, 0, 1]])
    S4 = np.eye(4); S4[:3, :3] = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
    Tz = np.stack([S4 @ (Tc @ Tr)[k] for k in range(len(poses))])
    a = np.load(os.path.join(V8, "align_seq00_velo.npz"))
    R2, t2, s = a["R2"], a["t2"], float(a["s"])
    th = float(np.arctan2(R2[1, 0], R2[0, 0]))
    P = np.hstack([Tz[:, :2, 3] @ (s * R2).T + t2,
                   (np.arctan2(Tz[:, 1, 0], Tz[:, 0, 0]) + th)[:, None]])
    return P, Tz


def visible_mask(corners, seg, tan, m, r_max, eps=0.5):
    """共视门：corners[(mc,2), seg[(K,4), tan[(K,2)]] 是同源墙段。

    m: [(mc,2) 传感器位置]。返回 bool (mc,m)：该角点在该位姿下是否可见（未被墙挡住）。
    """
    M = len(m)
    mc = len(corners)
    out = np.zeros((mc, M), dtype=bool)
    d_all = np.linalg.norm(corners[None, :, :] - m[:, None, :], axis=2)   # (M,mc)
    for i in range(mc):
        target = corners[i]
        rel = target[None, :] - m                                          # (M,2)
        dist = np.linalg.norm(rel, axis=1)                                 # (M,)
        ok = dist <= r_max
        if not np.any(ok):
            continue
        # 候选遮挡墙段：中点离"位姿-目标"线段足够近的段
        p1 = m[ok]
        p2 = target[None, :]
        seg_mid = 0.5 * (seg[:, :2] + seg[:, 2:])                          # (K,2)
        mid_dist = _point_seg_dist(seg_mid, p1, p2)                        # (K,Mok)
        K, Mo = mid_dist.shape
        for j in range(Mo):
            hit_idx = np.flatnonzero(mid_dist[:, j] < 4.0)
            if len(hit_idx) == 0:
                continue
            S = seg[hit_idx]
            vis = not _blocked(m[ok][j], target, S, eps)
            out[i, np.flatnonzero(ok)[j]] = vis
    return out


def _point_seg_dist(P, A, B):
    """点 P (K,2) 到线段 A->B (Mo,2) 的距离，返回 (K,Mo)。"""
    AB = B - A                                                             # (Mo,2)
    L2 = np.einsum("ij,ij->i", AB, AB) + 1e-12
    t = np.einsum("ki,ji->kj", P - A, AB) / L2[None, :]
    t = np.clip(t, 0.0, 1.0)
    proj = A[None, :, :] + t[:, :, None] * AB[None, :, :]
    return np.linalg.norm(P[:, None, :] - proj, axis=2)


def _blocked(s, target, S, eps=0.5):
    """从 s 到 target 的射线是否被墙段集合 S 挡住（端点余量 eps）。"""
    d = target - s
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return False
    u = d / L
    e = S[:, 2:] - S[:, :2]                                                # (K,2)
    eperp = np.stack([-e[:, 1], e[:, 0]], axis=1)                          # (K,2)
    den = eperp @ u                                                        # (K,)
    num = np.einsum("ij,ij->i", S[:, :2] - s[None, :], eperp)              # (K,)
    good = np.abs(den) > 1e-12
    t = np.where(good, -num / np.where(good, den, 1.0), -1.0)              # 沿射线参数
    P = s[None, :] + t[:, None] * u[None, :]
    ex = np.where(np.abs(e[:, 0]) > 1e-12, e[:, 0], 1e-12)
    w = (P[:, 0] - S[:, 0]) / ex
    ok = good & (t > eps) & (t < L - eps) & (w >= 0.0) & (w <= 1.0)
    return bool(np.any(ok))


def main(argv=None):
    ap = argparse.ArgumentParser(description="P1 共视门验证")
    ap.add_argument("--seq", default="00")
    ap.add_argument("--n-frames", type=int, default=60)
    ap.add_argument("--r-max", type=float, default=60.0)
    ap.add_argument("--inlier", type=float, default=0.6,
                    help="观测-地图的匹配阈值 (m)。v8 的观测门是 GATE=3.0，"
                         "这里同时报 0.6 / 1.5 / 3.0 三档")
    ap.add_argument("--no-vis", action="store_true", help="跳过可见性计算，只看基线")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    P, Tz = load_seq00_utm()
    z = np.load(os.path.join(V8, "corners_seq00_all.npz"))
    body, frame = z["body"], z["frame"]
    print("[obs] v8 墙角观测 %d 个，覆盖 %d 帧" % (len(body), len(np.unique(frame))))

    lo = P[:, :2].min(0) - 250.0
    hi = P[:, :2].max(0) + 250.0
    polys, _ = BD.load_osm_polys(os.path.join(ROOT, "osm", "karlsruhe.osm"),
                                 POLYS_CACHE, bbox=(lo[0], lo[1], hi[0], hi[1]))
    seg, tan = BD.segments_from_polys(polys)
    pm = np.load(os.path.join(ROOT, "data", "kitti", "karlsruhe_polemeans.npz"))["polemeans"]
    keep = ((pm[:, 0] > lo[0]) & (pm[:, 0] < hi[0]) & (pm[:, 1] > lo[1]) & (pm[:, 1] < hi[1]))
    corners_all = pm[keep][:, :2]
    print("[map] 走廊地图墙角 %d 个；墙段 %d 条" % (len(corners_all), len(seg)))

    frames = np.unique(frame)
    rng = np.random.default_rng(args.seed)
    if args.n_frames < len(frames):
        frames = np.sort(rng.choice(frames, args.n_frames, replace=False))

    thr = (0.6, 1.5, 3.0)
    agg = {t: dict(all=0, all_hit=0, vis=0, vis_hit=0) for t in thr}
    n_near_tot = n_vis_tot = 0
    for cnt, k in enumerate(frames):
        k = int(k)
        x, y, yaw = P[k]
        c, s_ = np.cos(yaw), np.sin(yaw)
        b = body[frame == k][:, :2]
        obs_w = np.stack([x + c * b[:, 0] - s_ * b[:, 1],
                          y + s_ * b[:, 0] + c * b[:, 1]], axis=1)
        near = np.flatnonzero(np.linalg.norm(corners_all - np.array([x, y]), axis=1) <= args.r_max)
        if len(near) == 0 or len(obs_w) == 0:
            continue
        nn = corners_all[near]
        d_obs, _ = cKDTree(obs_w).query(nn, k=1, workers=-1)   # 每个地图角点到最近观测
        vis = np.ones(len(nn), dtype=bool)
        if not args.no_vis:
            vm = visible_mask(nn, seg, tan, np.array([[x, y]]), args.r_max)
            vis = vm[:, 0]
        n_near_tot += len(nn)
        n_vis_tot += int(vis.sum())
        for t in thr:
            hit = d_obs <= t
            agg[t]["all"] += len(nn)
            agg[t]["all_hit"] += int(hit.sum())
            agg[t]["vis"] += int(vis.sum())
            agg[t]["vis_hit"] += int((hit & vis).sum())
        if (cnt + 1) % 10 == 0:
            print("      %d/%d 帧" % (cnt + 1, len(frames)))

    print("\n=== P1 共视门结果（seq%s，%d 帧，R_max=%.0f m）==="
          % (args.seq, len(frames), args.r_max))
    print("近场地图角点 %.0f 个/帧；可见角点占 %.0f%%"
          % (n_near_tot / max(len(frames), 1), 100 * n_vis_tot / max(n_near_tot, 1)))
    print("%-10s %-26s %-26s %s" % ("匹配阈值", "全部近场角点 命中率", "仅可见角点 命中率", "提升"))
    for t in thr:
        a = agg[t]
        ra = a["all_hit"] / max(a["all"], 1)
        rv = a["vis_hit"] / max(a["vis"], 1)
        print("%-10.1f %-26s %-26s %+.1f pt (%.2fx)"
              % (t, "%.1f%% (%d/%d)" % (100 * ra, a["all_hit"], a["all"]),
                 "%.1f%% (%d/%d)" % (100 * rv, a["vis_hit"], a["vis"]),
                 100 * (rv - ra), rv / max(ra, 1e-9)))
    print("\n（命中率 = 该集合里\"0.6/1.5/3.0 m 内有墙角观测\"的角点占比；"
          "共视门若有效，可见子集的命中率应显著更高、且集合规模变小）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
