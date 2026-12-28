import numpy as np, scipy, util


class particlefilter:
    def __init__(self, count, start, posrange, angrange, polemeans, polevar, T_w_o=np.identity(4), d_max=1.0):
        self.p_min, self.d_max, self.minneff, self.estimatetype, self.count = 0.01, d_max, 0.5, 'best', count
        dxyp = np.hstack([np.random.uniform(0.0, posrange, [count, 1]) * np.hstack(
            [np.cos(np.random.uniform(-np.pi, np.pi, [count, 1])),
             np.sin(np.random.uniform(-np.pi, np.pi, [count, 1]))]),
                          np.random.uniform(-angrange, angrange, [count, 1])])
        self.particles = np.matmul(start, util.xyp2ht(dxyp))
        self.weights, self.polemeans, self.polevar = np.full(count, 1.0 / count), polemeans, polevar

        is_virt = np.abs(polemeans[:, 2] - 0.1) < 1e-3
        self.kdtree_real = scipy.spatial.cKDTree(polemeans[~is_virt, :2], leafsize=3) if np.sum(~is_virt) > 0 else None
        self.kdtree_virt = scipy.spatial.cKDTree(polemeans[is_virt, :2], leafsize=3) if np.sum(is_virt) > 0 else None
        self.T_w_o, self.T_o_w = T_w_o, util.invert_ht(T_w_o)
        self.odo_tr = 0.001

    @property
    def neff(self):
        return 1.0 / (np.sum(self.weights ** 2) * self.count)

    def update_motion(self, mean, cov):
        self.odo_tr = np.trace(cov[:2, :2])
        self.particles = np.matmul(self.particles, util.xyp2ht(np.random.multivariate_normal(mean, cov, self.count)))

    def update_measurement(self, poleparams, resample=True):
        if poleparams.shape[0] < 2: return

        is_virt = np.abs(poleparams[:, 2] - 0.1) < 1e-3
        num_real = np.sum(~is_virt)
        num_virt = np.sum(is_virt)

        p_r = np.hstack([poleparams[:, :2], np.zeros([poleparams.shape[0], 1]), np.ones([poleparams.shape[0], 1])]).T

        for i in range(self.count):
            p_w = self.particles[i].dot(p_r)
            std = np.sqrt(self.polevar)
            total_p = 1.0

            # 1. 真实杆：绝对的定海神针
            if num_real > 0 and self.kdtree_real:
                d_r, _ = self.kdtree_real.query(p_w[:2, ~is_virt].T, k=1, distance_upper_bound=self.d_max)
                d_r = np.clip(d_r, 0.0, self.d_max)
                total_p *= np.prod(np.exp(-0.5 * (d_r / std) ** 2) / (std * np.sqrt(2 * np.pi)) + 0.2)

            # 2. 虚拟杆：带噪补充 (给予 2.0 倍方差，保证它绝不抢戏，但能提供航向微调)
            if num_virt > 0 and self.kdtree_virt:
                d_v, _ = self.kdtree_virt.query(p_w[:2, is_virt].T, k=1, distance_upper_bound=self.d_max)
                d_v = np.clip(d_v, 0.0, self.d_max)
                std_v = std * 2.0
                total_p *= np.prod(np.exp(-0.5 * (d_v / std_v) ** 2) / (std_v * np.sqrt(2 * np.pi)) + 0.2)

            self.weights[i] *= total_p

        w_sum = np.sum(self.weights)
        self.weights = np.full(self.count, 1.0 / self.count) if w_sum == 0 or np.isnan(w_sum) else self.weights / w_sum
        if resample and self.neff < self.minneff: self.resample()

    def estimate_pose(self):
        if self.estimatetype == 'max': return self.particles[np.argmax(self.weights)]
        idx = np.argsort(self.weights)[-int(0.1 * self.count):] if self.estimatetype == 'best' else range(self.count)
        xyp = util.ht2xyp(np.matmul(self.T_o_w, self.particles[idx]))
        w = self.weights[idx]
        return self.T_w_o.dot(util.xyp2ht(
            np.hstack([np.average(xyp[:, :2], axis=0, weights=w), util.average_angles(xyp[:, 2], weights=w)])))

    def resample(self):
        cumsum, pos, idx, ics = np.cumsum(self.weights), np.random.rand() / self.count, np.empty(self.count,
                                                                                                 dtype=np.int32), 0
        for i in range(self.count):
            while cumsum[ics] < pos: ics += 1
            idx[i], pos = ics, pos + 1.0 / self.count
        self.particles, self.weights[:] = self.particles[idx], 1.0 / self.count