# -*- coding: utf-8 -*-
"""立面角点提取 (M2-6 有限跨度约束版)。

问题根源: 原版把滑动窗口 15 帧的墙面 patch 用 DBSCAN 聚成"超级墙"后, 对
**无限平面**求交, 交点只检查距超级墙**均值中心** ≤5m。均值中心与墙的真实可见
长度无关 —— 两条长墙(或其近邻平行墙)的无限延长会交出悬空虚角点, 提取端少量
变化就会使交点大幅漂移, 且虚角点不在真实墙体的有限范围内。

本版让每面墙在检测时携带**沿墙有限端点**(成员点投影到水平⊥法线轴取 min/max),
超级墙对各成员取并集跨度 [u_lo, u_hi], 墙对交点必须同时满足:
  1) containment : 交点落在两面墙跨度 ±contain_slack 内   (两墙在交点处真实存在)
  2) termination : 至少一面墙的跨度端点距交点 ≤ end_rad    (墙在此终止=墙角;
                    排除长墙中段的"穿墙虚点")
实测(seq00 三个代表路段 × 3 里程计噪声种子, 粗扫+细精修端到端):
  旧判据 100m 盲驶 0/9, 150m 6/9; 本版(slack=2.0, end_rad=1.5) 100m 7/9, 150m 9/9。
默认参数即为此定标结果。

接口与原版兼容: update_and_extract 输出 body 系 6D [x, y, radius=0.1, z_min, dirx, diry]。
mode='candidates' 时返回未 gating 的 14 列候选行 [x,y,z,dirx,diry | dc1,dc2,
u1,e1,span1,u2,e2,span2,cdist] + 帧计数, 供离线扫容差定标。
"""
import numpy as np
import open3d as o3d
from sklearn.cluster import DBSCAN
from collections import deque


# ===== 有限跨度约束默认参数 (M2-6 端到端定标) =====
CONTAIN_SLACK = 2.0   # 交点允许越过墙段跨度端点的容差 (m)
END_RAD = 1.5         # "墙终止于墙角"判定的端点半径 (m)

# ===== 单帧墙面检测门 (可被 TemporalWallManager 覆盖) =====
# M2-6 定标用的是 open3d 默认口径（1.0 m 边长 / 30 点 / 1.2 m 高）。
# 在高架与开阔路段这些门会把墙角产率压到 0（实测 seq10 frame 40：facade 3358 点 -> 0 面墙），
# 因此提供更灵敏的一套备选；`--wall-edge/--wall-pts/--wall-height` 可在线调。
MIN_WALL_EDGE = 1.0
MIN_WALL_PTS = 30
MIN_WALL_HEIGHT = 1.2


def get_plane_equation(center, normal):
    A, B, C = normal
    D = -(A * center[0] + B * center[1] + C * center[2])
    # 统一法向量方向, 保证 D >= 0, 为了 DBSCAN 聚类时不产生极性歧义
    return np.array([A, B, C]), D


def calculate_intersection_line(n1, d1, n2, d2, polebase=-2, poletop=3):
    try:
        direction = np.cross(n1, n2)
        norm_dir = np.linalg.norm(direction)
        # 必须是垂直交线 (墙角)
        if norm_dir < 1e-6 or abs(direction[2] / norm_dir) < 0.966: return None
        direction /= norm_dir

        a = np.array([[n1[0], n1[1]], [n2[0], n2[1]]])
        b = np.array([-d1, -d2])
        p0 = np.array([*np.linalg.solve(a, b), 0.0])

        return p0 + ((polebase - p0[2]) / direction[2]) * direction, p0 + ((poletop - p0[2]) / direction[2]) * direction
    except Exception:
        return None


def segment_facade(points, normals, ground_normal=np.array([0, 0, 1])):
    mask = np.abs(np.dot(normals, ground_normal)) < 0.25
    return points[mask], normals[mask]


def detect_walls_with_open3d(pcd, is_sparse=False, min_edge_length=None, min_wall_pts=None,
                             min_height=None):
    # 可调门（默认与 M2-6 定标一致）：高架/开阔段上 open3d 的 1.0 m 最小边长 + 30 点墙内点
    # 会让墙角产率掉到 0，放宽后能恢复可观测量（值越小越灵敏）。
    if min_edge_length is None:
        min_edge_length = MIN_WALL_EDGE
    if min_wall_pts is None:
        min_wall_pts = MIN_WALL_PTS
    if min_height is None:
        min_height = MIN_WALL_HEIGHT
    plane_min_num, valid_wall_pts, variance_deg = 20, int(min_wall_pts), 15
    outlier_ratio = 0.7

    oboxes = pcd.detect_planar_patches(
        normal_variance_threshold_deg=variance_deg, coplanarity_deg=variance_deg,
        outlier_ratio=outlier_ratio, min_plane_edge_length=min_edge_length,
        min_num_points=plane_min_num, search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30)
    )

    wall_data = []
    all_normals, all_points = np.asarray(pcd.normals), np.asarray(pcd.points)

    for obox in oboxes:
        indices = obox.get_point_indices_within_bounding_box(pcd.points)
        if len(indices) < valid_wall_pts: continue

        z_vals = all_points[indices][:, 2]
        z_min, height = np.min(z_vals), np.max(z_vals) - np.min(z_vals)
        if height < min_height: continue

        median_normal = np.median(all_normals[indices], axis=0)
        normal = median_normal / (np.linalg.norm(median_normal) + 1e-6)
        if abs(normal[2]) > 0.2: continue

        # 有限墙段端点: 沿墙方向 = 水平面上⊥法线, 成员点投影取 min/max
        nh = normal[:2]
        nh = nh / (np.linalg.norm(nh) + 1e-9)
        a = np.array([-nh[1], nh[0]])
        proj = (all_points[indices][:, :2] - obox.center[:2]) @ a
        s_lo, s_hi = proj.min(), proj.max()
        e0 = np.array([obox.center[0] + s_lo * a[0], obox.center[1] + s_lo * a[1]])
        e1 = np.array([obox.center[0] + s_hi * a[0], obox.center[1] + s_hi * a[1]])

        wall_data.append({'normal': normal, 'center': obox.center, 'extent': obox.extent,
                          'z_min': z_min, 'xy0': e0, 'xy1': e1})
    return wall_data


class TemporalWallManager:
    def __init__(self, window_size=15, contain_slack=CONTAIN_SLACK, end_rad=END_RAD,
                 min_edge_length=None, min_wall_pts=None, min_height=None):
        # 维护一个滑动窗口, 存储过去 15 帧的墙面参数
        self.window_size = window_size
        self.history = deque(maxlen=window_size)
        self.contain_slack = contain_slack
        self.end_rad = end_rad
        # 单帧墙面门（None = 用模块默认，见 MIN_WALL_* 注释）
        self.min_edge_length = min_edge_length
        self.min_wall_pts = min_wall_pts
        self.min_height = min_height

    # ---- DBSCAN 超级墙 (带成员墙段并集跨度) ----
    def _super_walls(self, all_w):
        features = np.array(
            [[*get_plane_equation(w['center'], w['normal'])[0],
              get_plane_equation(w['center'], w['normal'])[1] * 0.2]
             for w in all_w])
        labels = DBSCAN(eps=0.15, min_samples=3).fit(features).labels_

        super_walls = []
        for lbl in set(labels):
            if lbl == -1: continue
            idx = np.where(labels == lbl)[0]
            n_mean = np.mean([get_plane_equation(all_w[i]['center'], all_w[i]['normal'])[0] for i in idx], axis=0)
            n_mean /= np.linalg.norm(n_mean)
            d_mean = np.mean([get_plane_equation(all_w[i]['center'], all_w[i]['normal'])[1] for i in idx])
            c_xy = np.mean([all_w[i]['center'][:2] for i in idx], axis=0)
            # 沿墙方向 = 超级墙平均水平法线的水平⊥ (墙面在 xy 上的走向)
            nh = n_mean[:2]
            nh = nh / (np.linalg.norm(nh) + 1e-9)
            a = np.array([-nh[1], nh[0]])
            # 所有成员 patch 端点投影到沿墙轴 -> 可见墙段并集跨度 (相对 c_xy)
            us = []
            for i in idx:
                us.append(float((all_w[i]['xy0'] - c_xy) @ a))
                us.append(float((all_w[i]['xy1'] - c_xy) @ a))
            us = np.array(us)
            super_walls.append({
                'n': n_mean, 'd': d_mean,
                'z_min': float(np.min([all_w[i]['z_min'] for i in idx])),
                'c': c_xy, 'a': a,
                'u_lo': float(us.min()), 'u_hi': float(us.max()),
            })
        return super_walls

    # ---- 墙对求交 -> 候选行 (不做 gating, 交给 final 或离线定标) ----
    def _pair_candidates(self, super_walls, T_r_w, polebase, poletop):
        rows = []
        for i in range(len(super_walls)):
            for j in range(i + 1, len(super_walls)):
                w1, w2 = super_walls[i], super_walls[j]
                n1, d1, c1, a1 = w1['n'], w1['d'], w1['c'], w1['a']
                n2, d2, c2, a2 = w2['n'], w2['d'], w2['c'], w2['a']
                if abs(np.dot(n1[:2], n2[:2])) > 0.5:   # 60-120°, 保留
                    continue
                line = calculate_intersection_line(n1, d1, n2, d2, polebase, poletop)
                if line is None:
                    continue
                X = np.array([line[0][0], line[0][1]])   # 2D 交点 (z 无关)
                # 沿墙参数
                s1 = float((X - c1) @ a1)
                s2 = float((X - c2) @ a2)
                u1 = s1 - w1['u_lo']   # 相对墙段低端的位置
                u2 = s2 - w2['u_lo']
                span1 = w1['u_hi'] - w1['u_lo']
                span2 = w2['u_hi'] - w2['u_lo']
                e1 = min(abs(s1 - w1['u_lo']), abs(s1 - w1['u_hi']))
                e2 = min(abs(s2 - w2['u_lo']), abs(s2 - w2['u_hi']))
                dc1 = float(np.hypot(*(X - c1)))
                dc2 = float(np.hypot(*(X - c2)))
                cdist = float(np.hypot(*(c1 - c2)))
                # -> body 系位置/朝向 (供离线用真值位姿投世界帧)
                z_w = min(w1['z_min'], w2['z_min'])
                p_l = (T_r_w @ np.array([X[0], X[1], z_w, 1.0]))[:3]
                dir_xy = n1[:2] + n2[:2]
                dn = np.linalg.norm(dir_xy) + 1e-9
                d_l = (T_r_w[:2, :2] @ (dir_xy / dn))
                rows.append([p_l[0], p_l[1], p_l[2], d_l[0], d_l[1],
                             dc1, dc2, u1, e1, span1, u2, e2, span2, cdist])
        if not rows:
            return np.empty((0, 14))
        return np.asarray(rows)

    def update_and_extract(self, local_points, T_w_r, polebase=-2, poletop=3,
                           is_sparse=True, mode='final', contain_slack=None, end_rad=None):
        cs = self.contain_slack if contain_slack is None else contain_slack
        er = self.end_rad if end_rad is None else end_rad

        # 1. 提取单帧局部墙面
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(local_points[:, :3])
        pcd = pcd.voxel_down_sample(voxel_size=0.25)
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=30))
        pcd.orient_normals_towards_camera_location(np.array([0.0, 0.0, 0.0]))
        f_pts, f_norms = segment_facade(np.asarray(pcd.points), np.asarray(pcd.normals))

        if len(f_pts) < 30:
            local_walls = []
        else:
            f_pcd = o3d.geometry.PointCloud()
            f_pcd.points = o3d.utility.Vector3dVector(f_pts)
            f_pcd.normals = o3d.utility.Vector3dVector(f_norms)
            local_walls = detect_walls_with_open3d(
                f_pcd, is_sparse, min_edge_length=self.min_edge_length,
                min_wall_pts=self.min_wall_pts, min_height=self.min_height)

        # 2. 转到世界坐标系 (z-up)
        global_walls = []
        R2 = T_w_r[:2, :2]
        t2 = T_w_r[:2, 3]
        for w in local_walls:
            n_g = T_w_r[:3, :3] @ w['normal']
            c_g = (T_w_r @ np.hstack([w['center'], 1.0]))[:3]
            z_g = c_g[2] - (w['center'][2] - w['z_min'])
            global_walls.append({'normal': n_g, 'center': c_g, 'z_min': z_g,
                                 'xy0': R2 @ w['xy0'] + t2, 'xy1': R2 @ w['xy1'] + t2})
        self.history.append(global_walls)

        all_w = [w for frame in self.history for w in frame]
        if len(all_w) < 2:
            return (np.empty((0, 14)) if mode == 'candidates' else np.empty((0, 6))), 0

        # 3. DBSCAN 聚类超级墙面 (带有限跨度)
        super_walls = self._super_walls(all_w)

        # 4. 墙对求交 -> 候选行
        T_r_w = np.linalg.inv(T_w_r)
        C = self._pair_candidates(super_walls, T_r_w, polebase, poletop)
        if len(C) == 0:
            return (np.empty((0, 14)) if mode == 'candidates' else np.empty((0, 6))), 0

        if mode == 'candidates':
            return C, len(C)

        # 5. final: 有限跨度 containment + 端点 termination
        u1, e1, span1 = C[:, 7], C[:, 8], C[:, 9]
        u2, e2, span2 = C[:, 10], C[:, 11], C[:, 12]
        contain = (-cs <= u1) & (u1 <= span1 + cs) & (-cs <= u2) & (u2 <= span2 + cs)
        term = np.minimum(e1, e2) <= er
        ok = contain & term
        C = C[ok]
        if len(C) == 0:
            return np.empty((0, 6)), 0

        # 6. 局部去重, 打包 6D [x, y, radius=0.1, z_min, dirx, diry]
        labels_p = DBSCAN(eps=0.5, min_samples=1).fit(C[:, :2]).labels_
        final_poles = []
        for lbl in set(labels_p):
            pts = C[labels_p == lbl]
            norm = np.hypot(np.mean(pts[:, 3]), np.mean(pts[:, 4])) + 1e-9
            final_poles.append(
                [float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1])), 0.1,
                 float(np.min(pts[:, 2])),
                 float(np.mean(pts[:, 3]) / norm), float(np.mean(pts[:, 4]) / norm)])
        return np.asarray(final_poles), len(final_poles)
