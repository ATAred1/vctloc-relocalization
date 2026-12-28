"""KITTI 数据加载器 —— 镜像 pynclt.session 的接口面，供定位流水线直接替换。

世界系约定（与 osm_map.py / particlefilter.py 对齐）：
- ``w`` = 定位世界系，2D 平面（x,y）+ 绕 z 的 yaw。本项目取 **OSM UTM 局部米制系**为 w，
  OSM polemeans 直接就是 w 系坐标；KITTI odometry 原始位姿在其自有 ``odo`` 系，
  经 2D 刚体对齐 ``align`` 后进入 w（见 ``align_2d_umeyama``）。
- KITTI GT 位姿来自 ``poses.txt``（cam0 的 T_w_cam0），乘 Tr_velo_cam 的逆得到 velo 传感器位姿
  ``T_w_r_gt_velo``；点云本身就在 velodyne 系（z 向上），detect_poles 可直接消费。
- ``relodo`` = 相邻帧 **body(机器人)系增量** [dx,dy,dθ]，由 GT 位姿差分得到（oracle motion，
  语义 = 真值里程计）；KITTI odometry 序列无原生里程计，先以 GT 差分跑通 M1，后续可换 LiDAR/视觉里程计。
- 时间基：KITTI odometry 的 velodyne 与相机同步（~10Hz），t_gt == t_velo，relodo 逐帧。

典型用法（M1 驱动脚本里）:
    import kitti
    sess = kitti.KittiSession('/data/kitti/odometry/dataset', '00')
    T_w_r = sess.T_w_r_gt_velo[0]                      # odo 系
    # align: odo → w(OSM UTM)，可由 oxts GPS 锚点或人工对拍最小二乘得到
    ...
    poles = detect_poles(sess.get_velo(0)[0], **kitti.HDL64E.detect_kwargs())
"""
import dataclasses
import os

import numpy as np


# ------------------------------------------------------------------ 传感器配置

@dataclasses.dataclass
class SensorConfig:
    """极坐标球面投影参数（detect_poles 的输入）。"""
    name: str
    fov_up: float        # 垂直上界 (deg)
    fov_down: float      # 垂直下界 (deg)
    proj_H: int          # 线束数（球面图行数）
    proj_W: int          # 球面图列数
    # 聚类/几何阈值（detect_poles 默认值，参数化供调优）
    neighbourthr: float = 0.5
    min_point_num: int = 3
    dis_thr: float = 0.08
    width_thr: float = 10.0
    lowest: float = 0.1
    highest: float = 6.0
    lowthr: float = 1.5
    highthr: float = 0.7
    totalthr: float = 0.6
    # 安装高度：地面到传感器原点的 z 增量。两种语义（互斥，二选一）：
    # 1) z_offset=0 + 负 lowest：传感器系（上游 PRBonn 做法，lowest=-1.3/-1.2 允许装高
    #    平面下方的点进图），lowthr/highthr/totalthr 均按传感器系解释。
    # 2) z_offset>0：地面系裁剪窗与高度阈值（low=lowest…），pitch 仍用原始 z 保证波束
    #    几何；适合上视极小的传感器让杆体获得足够竖直延展。对应 HDL64E_GROUND。
    z_offset: float = 0.0

    def detect_kwargs(self):
        """生成 poles_extractor.detect_poles(xyz, **kw) 所需的关键字参数字典。"""
        return dict(fov_up=self.fov_up, fov_down=self.fov_down, proj_H=self.proj_H,
                    proj_W=self.proj_W, neighbourthr=self.neighbourthr,
                    min_point_num=self.min_point_num, dis_thr=self.dis_thr,
                    width_thr=self.width_thr, lowest=self.lowest, highest=self.highest,
                    lowthr=self.lowthr, highthr=self.highthr, totalthr=self.totalthr,
                    z_offset=self.z_offset)


# 当前 poles_extractor 的 HDL-32E 硬编码参数（NCLT）——作为对照基准保留
HDL32E = SensorConfig("HDL-32E", fov_up=30.67, fov_down=-10.67, proj_H=32, proj_W=250)
# KITTI HDL-64E 的 M1 默认配置 = 上游 PRBonn（kittipoles.py 验证过的原版）：
# 传感器系坐标、方位分辨率压到 500 列（保速），lowest=-1.3 允许装高平面以下的点进图
# （64 线 FOV 几乎全朝下，杆体大部在传感器平面下方）。fov 3.0/-25、dis_thr 0.2 同原版。
HDL64E = SensorConfig("HDL-64E (kitti-upstream)", fov_up=3.0, fov_down=-25.0, proj_H=64,
                      proj_W=500, lowest=-1.3, dis_thr=0.2, z_offset=0.0)
# 消融对照：我们的"地面系"方案——2048 列 + z_offset=1.73（pitch 仍用原始 z），
# 灵敏度更高（~3x 检出）但噪声多、慢 3-4x；留作 M3 消融的备选。
HDL64E_GROUND = SensorConfig("HDL-64E (ground-z, z_offset=1.73)", fov_up=2.0, fov_down=-24.9,
                             proj_H=64, proj_W=2048, lowest=0.1, dis_thr=0.08, z_offset=1.73)


# ------------------------------------------------------------------ 小工具

def _invert_4x4(T):
    iT = np.tile(np.eye(4), [len(T), 1, 1] if len(T.shape) == 3 else [1, 1])
    shape = T.shape[:-2]
    iT = np.zeros(shape + (4, 4))
    if T.ndim == 2:
        R, t = T[:3, :3], T[:3, 3]
        iT[:3, :3], iT[:3, 3] = R.T, -R.T @ t
        iT[3, 3] = 1.0
    else:
        R, t = T[..., :3, :3], T[..., :3, 3]
        iT[..., :3, :3] = R.transpose(0, 2, 1)
        iT[..., :3, 3] = -np.matmul(iT[..., :3, :3], t[..., None])[..., 0]
        iT[..., 3, 3] = 1.0
    return iT


def _mat2quat(R):
    """旋转矩阵(批量 Nx3x3 或 3x3) → 单位四元数 w,x,y,z（标量在后存储为 [w,x,y,z]）。"""
    single = R.ndim == 2
    R = R[None] if single else R
    N = R.shape[0]
    q = np.empty((N, 4))
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    for i in range(N):
        if tr[i] > 0:
            s = np.sqrt(tr[i] + 1.0) * 2
            q[i] = [0.25 * s, (R[i, 2, 1] - R[i, 1, 2]) / s,
                    (R[i, 0, 2] - R[i, 2, 0]) / s, (R[i, 1, 0] - R[i, 0, 1]) / s]
        elif R[i, 0, 0] > R[i, 1, 1] and R[i, 0, 0] > R[i, 2, 2]:
            s = np.sqrt(1.0 + R[i, 0, 0] - R[i, 1, 1] - R[i, 2, 2]) * 2
            q[i] = [(R[i, 2, 1] - R[i, 1, 2]) / s, 0.25 * s,
                    (R[i, 0, 1] + R[i, 1, 0]) / s, (R[i, 0, 2] + R[i, 2, 0]) / s]
        elif R[i, 1, 1] > R[i, 2, 2]:
            s = np.sqrt(1.0 + R[i, 1, 1] - R[i, 0, 0] - R[i, 2, 2]) * 2
            q[i] = [(R[i, 0, 2] - R[i, 2, 0]) / s, (R[i, 0, 1] + R[i, 1, 0]) / s,
                    0.25 * s, (R[i, 1, 2] + R[i, 2, 1]) / s]
        else:
            s = np.sqrt(1.0 + R[i, 2, 2] - R[i, 0, 0] - R[i, 1, 1]) * 2
            q[i] = [(R[i, 1, 0] - R[i, 0, 1]) / s, (R[i, 0, 2] + R[i, 2, 0]) / s,
                    (R[i, 1, 2] + R[i, 2, 1]) / s, 0.25 * s]
    q = np.atleast_2d(q)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return q if not single else q[0]


def _quat2mat(q):
    """四元数 [w,x,y,z](批量或单个) → 旋转矩阵。"""
    single = q.ndim == 1
    q = np.atleast_2d(q)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.stack([
        np.stack([1 - 2 * (y ** 2 + z ** 2), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x ** 2 + z ** 2), 2 * (y * z - w * x)], 1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x ** 2 + y ** 2)], 1)], 1)
    return R[0] if single else R


def _interp_pose(Ta, Tb, amount):
    """两个 4x4 位姿间插值（translation 线性 + rotation 四元数 slerp），amount∈[0,1]。"""
    qa, qb = _mat2quat(Ta[:3, :3]), _mat2quat(Tb[:3, :3])
    dot = float(np.dot(qa, qb))
    qb = qb if dot >= 0 else -qb
    dot = abs(dot)
    if dot > 0.9995:
        q = qa + amount * (qb - qa)
    else:
        theta = np.arccos(np.clip(dot, -1, 1))
        q = (np.sin((1 - amount) * theta) * qa + np.sin(amount * theta) * qb) / np.sin(theta)
    q = q / np.linalg.norm(q)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _quat2mat(q), Ta[:3, 3] + amount * (Tb[:3, 3] - Ta[:3, 3])
    return T


def align_2d_umeyama(src, dst):
    """最小二乘 2D 相似变换（含尺度）：src -> dst。返回 (R2x2, t2, s)。

    用于 OSM/GT 锚点标定：KITTI 局部系(src) → OSM UTM(dst) 的粗略对齐。
    Umeyama 算法：先减去均值算最优旋转，尺度 s = sum(dst^T src)/sum(|src|²)。
    """
    m = np.mean(src, axis=0)
    n = np.mean(dst, axis=0)
    S, D = src - m, dst - n
    cov = S.T @ D
    U, _, Vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(U @ Vt))
    U[:, -1] *= d
    # 行约定 dst = s*(src @ R.T) + t 下最优 R = (U Vt)^T（列约定与行约定互为转置）
    R = (U @ Vt).T
    # 尺度最小二乘：A = S R^T，s* = <D,A>/<A,A>
    A = S @ R.T
    s = np.sum(D * A) / np.sum(A * A) if len(src) > 1 else 1.0
    t = n - s * R @ m
    return R, t, s


def align_2d_to_ht(R2, t2, s=1.0):
    """2D 相似变换 → 4x4 齐次（z 不变；纯刚体时传 s=1.0）。"""
    T = np.eye(4)
    T[:2, :2] = s * R2
    T[:2, 3] = t2
    return T


# ------------------------------------------------------------------ 数据加载

class KittiSession:
    """KITTI odometry 序列（sequences/XX）加载器，镜像 pynclt.session 接口面。

    目录布局（KITTI odometry 基准标准结构）::
        <root>/sequences/00/{calib.txt, times.txt, poses.txt, velodyne/*.bin}
    """

    def __init__(self, root, seq='00', use_poses=True, velo_root=None):
        """root: 含 `sequences/XX/{calib,poses,times}.txt` 的目录（aux 侧）。

        velo_root: 点云侧根目录，默认 = root，也支持从环境变量 `KITTI_VELO_ROOT` 取。
        为什么分开：本机点云（80 GB）在仓库外（`F:\\数据\\下载\\data_odometry_velodyne\\dataset`），
        仓库里只放很小的 aux 文件；这样无需把 80 GB 复制/链接进仓库。
        于是优先用 `<velo_root>/sequences/<seq>/velodyne`，不存在再退回 `<root>/sequences/<seq>/velodyne`。
        """
        self.seq = seq
        self.dir = os.path.join(root, 'sequences', seq)
        assert os.path.isdir(self.dir), '找不到 KITTI 序列目录: %s' % self.dir

        calib = self._read_calib(os.path.join(self.dir, 'calib.txt'))
        # Tr: velodyne -> cam0 的 3x4；poses.txt 给的是 cam0 的世界位姿
        self.Tr_velo_cam = calib['Tr']                       # 4x4
        self.T_cam_velo = _invert_4x4(self.Tr_velo_cam)      # cam0 -> velodyne

        self.t_velo = np.loadtxt(os.path.join(self.dir, 'times.txt'))
        velo_root = velo_root or os.environ.get('KITTI_VELO_ROOT') or root
        cand = [os.path.join(velo_root, 'sequences', seq, 'velodyne'),
                os.path.join(self.dir, 'velodyne')]
        self.velodir = next((d for d in cand if os.path.isdir(d) and any(
            f.endswith('.bin') for f in os.listdir(d))), None)
        if self.velodir is None:
            raise FileNotFoundError(
                '序列 %s 找不到点云。试过: %s\n'
                '（提示：用 --velo-root 或环境变量 KITTI_VELO_ROOT 指向含 sequences/XX/velodyne 的原始数据目录；'
                '不必把点云复制进仓库）' % (seq, cand))
        self.velofiles = sorted(
            os.path.join(self.velodir, f)
            for f in os.listdir(self.velodir) if f.endswith('.bin'))
        assert len(self.velofiles) == len(self.t_velo), \
            'velodyne 文件数(%d)与 times.txt 行数(%d)不一致: %s' % (
                len(self.velofiles), len(self.t_velo), self.velodir)

        if use_poses and os.path.exists(os.path.join(self.dir, 'poses.txt')):
            # Nx12 行主序 [R|t] (cam0)
            poses = np.loadtxt(os.path.join(self.dir, 'poses.txt')).reshape(-1, 3, 4)
            T_w_cam0 = np.tile(np.eye(4), [len(poses), 1, 1])
            T_w_cam0[:, :3, :4] = poses
            self.T_w_r_gt = T_w_cam0 @ self.Tr_velo_cam          # velodyne 在 cam0 世界系（odo）下的位姿
        else:
            raise NotImplementedError('该序列无 poses.txt（需 raw 数据 oxts 路径），暂未实现')

        self.t_gt = self.t_velo
        self.T_w_r_gt_velo = self.T_w_r_gt

        # oracle 里程计：相邻帧 body 系增量 relodo = [dx, dy, dθ]（末帧占位 0）
        Tinv = _invert_4x4(self.T_w_r_gt)
        delta = np.matmul(Tinv[:-1], self.T_w_r_gt[1:])       # body 系位姿增量
        relodo = np.zeros((len(self.T_w_r_gt), 3))
        relodo[:-1, :2] = delta[:, :2, 3]
        relodo[:-1, 2] = np.arctan2(delta[:, 1, 0], delta[:, 0, 0])
        self.relodo = relodo
        self.t_relodo = self.t_velo

        # 固定协方差（GT 差分近乎真值，取小量；单位 m² / rad²）
        v = 0.05 ** 2
        c6 = np.diag([v, v, v, np.deg2rad(0.5) ** 2, np.deg2rad(0.5) ** 2, np.deg2rad(0.5) ** 2])
        self.relodocov = np.tile(c6, [len(self.t_velo), 1, 1])

    def _read_calib(self, path):
        calib = {}
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                key, rest = line.split(':', 1)
                calib[key] = np.array([float(x) for x in rest.split()])
        # 构造 4x4；Tr 只给 3x4，补最后一行
        tr = np.eye(4)
        tr[:3, :4] = calib['Tr'].reshape(3, 4)
        return {'Tr': tr, 'Tr_full': calib['Tr']}

    def get_velo(self, i):
        """第 i 帧 velodyne 点云 -> (xyz Nx3, intensity [N,1])（velodyne 系，z 向上）。"""
        raw = np.fromfile(self.velofiles[i], dtype=np.float32).reshape(-1, 4)
        return raw[:, :3], raw[:, [3]]

    def get_T_w_r_gt(self, t):
        i = np.clip(np.searchsorted(self.t_gt, t), 1, len(self.t_gt) - 1)
        return _interp_pose(self.T_w_r_gt[i - 1], self.T_w_r_gt[i],
                            (t - self.t_gt[i - 1]) / max(self.t_gt[i] - self.t_gt[i - 1], 1e-9))

    @property
    def T_w_o(self):
        """与 pynclt 兼容：w 系即 OSM UTM 局部系时取单位阵（对齐变换由外部乘入位姿）。"""
        return np.eye(4)


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 3:
        print('用法: python3 kitti.py <root> <seq>，如 python3 kitti.py /data/kitti/odometry/dataset 00')
        sys.exit(1)
    sess = KittiSession(sys.argv[1], sys.argv[2])
    xyz, intensity = sess.get_velo(0)
    print('seq %s: %d 帧, 每帧 %.0f 点' % (sess.seq, len(sess.t_velo), len(xyz)))
    print('relodo 前 3 步 (dx,dy,dθ[rad]):\n', sess.relodo[:3])
