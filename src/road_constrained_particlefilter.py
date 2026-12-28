# -*- coding: utf-8 -*-
"""道路约束粒子滤波（v8 追踪器）—— EXPERIMENTS.md §2.2 里那一行的实现。

基线问题（汇报里的量化结论）
----------------------------
上游 `particlefilter.particlefilter` 的观测模型是"观测杆必须靠近地图杆"的高斯似然。
在 OSM 地图上这会产生**鬼影**：粒子被推到建筑内部/错误街区，因为那里的墙角恰好也能
对上观测到的墙角；穿楼攒权后误差爆炸。汇报实测（seq00）：
    基线（混合似然 + 建筑占用）= mean 9.28 m, p90 36.5 m, max 65 m, >10 m 帧占比 20.8%
    v8（+ 道路先验）          = mean 1.32 m, p90  2.62 m, max 6.30 m, >10 m 帧占比 0%

本文件加的就是那层"道路先验"
----------------------------
地图侧预先算出两张场（`osm_map.build_road_field`）：
  · `inside`：建筑内部指示（体素中心落在 footprint 内 = 1），在线双线性采样；
  · `clear` ：到最近建筑的距离（EDT），用于"视野内不应离墙太远/不该穿墙"的一致性罚。
似然里对每个粒子的**每一根观测杆**预测世界位置，落在建筑内则该观测按 exp(-k·depth) 打折，
再乘（可选）建筑视野闸门：观测到的杆若在"应当可见"的位置却没有任何建筑，轻微降权。
这样"错位匹配穿楼"的粒子族被直接清零，而正确粒子不受影响。

设计上**继承**上游 `particlefilter`，只替换 `update_measurement`，其余（运动模型、
'best' 估计、系统重采样、真假杆双 KD 树）完全沿用，保证与既有实验口径可比。

用法：
    from road_constrained_particlefilter import RoadConstrainedParticleFilter
    pf = RoadConstrainedParticleFilter(5000, T_w_r_start, 1.5, np.radians(3.0),
                                       polemeans, 1.50, road_field=field,
                                       T_w_o=T_mc_r, rng=np.random.default_rng(0))
    pf.update_motion(relodo, cov); pf.update_measurement(local_6d); pf.estimate_pose()
"""
import numpy as np

import particlefilter as _base
import util


def bilinear(field, origin, res, xy):
    """双线性采样规则场。field: (H,W) ; origin: (2,) 场左下角(世界米) ; res: 米/格。

    xy: (N,2) 世界坐标（已转到 z-up 的 w 系）。越界返回 0。
    """
    if field is None or xy.size == 0:
        return np.zeros(len(xy))
    H, W = field.shape
    gx = (np.asarray(xy)[:, 0] - origin[0]) / res
    gy = (np.asarray(xy)[:, 1] - origin[1]) / res
    x0 = np.floor(gx).astype(np.int64)
    y0 = np.floor(gy).astype(np.int64)
    fx, fy = gx - x0, gy - y0
    ok = (x0 >= 0) & (x0 < W - 1) & (y0 >= 0) & (y0 < H - 1)
    out = np.zeros(len(xy), dtype=float)
    if not np.any(ok):
        return out
    xi, yi = x0[ok], y0[ok]
    fxi, fyi = fx[ok], fy[ok]
    v = (field[yi, xi] * (1 - fxi) * (1 - fyi) + field[yi, xi + 1] * fxi * (1 - fyi)
         + field[yi + 1, xi] * (1 - fxi) * fyi + field[yi + 1, xi + 1] * fxi * fyi)
    out[ok] = v
    return out


class RoadConstrainedParticleFilter(_base.particlefilter):
    """在建筑占用/沿路场上加约束的 MCL。接口与上游一致，可原地替换。"""

    def __init__(self, count, start, posrange, angrange, polemeans, polevar,
                 T_w_o=np.identity(4), d_max=1.0, road_field=None,
                 building_penalty=2.0, road_weight=1.0, min_road_factor=1e-3,
                 verbose=False, rng=None):
        super().__init__(count, start, posrange, angrange, polemeans, polevar,
                         T_w_o=T_w_o, d_max=d_max)
        self.road = road_field
        self.building_penalty = float(building_penalty)
        self.road_weight = float(road_weight)
        self.min_road_factor = float(min_road_factor)
        self.verbose = bool(verbose)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.last_stats = {}

    # ------------------------------------------------------------------ 道路先验
    def road_factor(self, p_w):
        """p_w: (M,4) 齐次世界点 → (M,) 每根观测杆的"合法性"因子 ∈ (0,1]。

        落在建筑内部：按侵入深度指数衰减 exp(-k·depth)（深度 > ~1.5 m 基本清零）；
        在自由空间：1.0。没有场时恒为 1.0。
        """
        if self.road is None or p_w.shape[0] == 0:
            return np.ones(p_w.shape[0])
        xy = p_w[:, :2]
        depth = bilinear(self.road["inside"], self.road["origin"], self.road["res"], xy)
        fac = np.exp(-self.building_penalty * np.maximum(depth, 0.0))
        return np.clip(fac, self.min_road_factor, 1.0)

    # ------------------------------------------------------------------ 观测更新
    def update_measurement(self, poleparams, resample=True):
        if poleparams.shape[0] < 2:
            return
        poleparams = np.asarray(poleparams, dtype=float)
        is_virt = np.abs(poleparams[:, 2] - 0.1) < 1e-3
        num_real, num_virt = int(np.sum(~is_virt)), int(np.sum(is_virt))
        if num_real + num_virt == 0:
            return

        p_r = np.hstack([poleparams[:, :2], np.zeros([poleparams.shape[0], 1]),
                         np.ones([poleparams.shape[0], 1])]).T
        std = np.sqrt(self.polevar)
        std_v = std * 2.0                      # 虚拟杆给 2 倍方差：不抢戏，只微调航向
        norm_r = 1.0 / (std * np.sqrt(2 * np.pi))
        norm_v = 1.0 / (std_v * np.sqrt(2 * np.pi))

        road_all = np.empty(self.count)
        for i in range(self.count):
            p_w = self.particles[i].dot(p_r)          # (4,M)
            total_p = 1.0

            if num_real > 0 and self.kdtree_real is not None:
                d_r, _ = self.kdtree_real.query(p_w[:2, ~is_virt].T, k=1,
                                                distance_upper_bound=self.d_max)
                d_r = np.clip(np.nan_to_num(d_r, nan=self.d_max), 0.0, self.d_max)
                lik = np.exp(-0.5 * (d_r / std) ** 2) * norm_r + 0.2
                if self.road is not None:
                    fac = self.road_factor(p_w[:, ~is_virt].T)
                    road_all[i] = float(np.exp(np.mean(np.log(fac))))
                    lik = lik * fac                   # 逐杆打折：穿楼的杆直接作废
                total_p *= np.prod(lik)

            if num_virt > 0 and self.kdtree_virt is not None:
                d_v, _ = self.kdtree_virt.query(p_w[:2, is_virt].T, k=1,
                                                distance_upper_bound=self.d_max)
                d_v = np.clip(np.nan_to_num(d_v, nan=self.d_max), 0.0, self.d_max)
                lik = np.exp(-0.5 * (d_v / std_v) ** 2) * norm_v + 0.2
                if self.road is not None:
                    lik = lik * self.road_factor(p_w[:, is_virt].T)
                total_p *= np.prod(lik)

            self.weights[i] *= total_p

        if self.road is not None and self.road_weight > 0.0 and num_real > 0:
            # 场上再补一层整体道路先验（几何均值），压制"整族都穿楼"的鬼影
            self.weights *= np.power(np.maximum(road_all, self.min_road_factor),
                                     self.road_weight * 0.5)

        w_sum = float(np.sum(self.weights))
        if not np.isfinite(w_sum) or w_sum <= 0:
            self.weights[:] = 1.0 / self.count
        else:
            self.weights /= w_sum

        neff = self.neff
        self.last_stats = {"neff": float(neff), "num_real": num_real, "num_virt": num_virt,
                           "road_frac_in_building": float(np.mean(road_all < 0.5))}
        if resample and neff < self.minneff:
            self.resample()
