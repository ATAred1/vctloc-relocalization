# -*- coding: utf-8 -*-
"""oxts_odometry.py —— 真实车载里程计（KITTI OXTS 航位推算）接入层

用哪几路信号（都由 `tools/verify_odometry_mapping.py` 实测验证过）：
  · 平移：`vf`(第 8 列，前向速度 m/s)·dt、`vl`(第 9 列，横向速度)·dt
    —— 与真值位移的相关 0.94–0.996（含真实侧滑，比"纯前向"更像真车）
  · 航向：**第 5 列（INS yaw）差分**
    —— 与 `P_osm` 绝对航向拟合后残差 0.04–0.99°（05/06/07/09/10，亚度级）
  · ⚠️ **不用陀螺** wz(19)/wu(22)：噪声大且在这些序列上与真值增量不相关
    （v8 当年就是踩了这个坑，见 EXPERIMENTS.md §17.6）

drive ↔ 序列映射（坐标重合度判据：0.3–0.6 m，六条全对）：
    00→RAW, 05→0018, 06→0020, 07→0027, 09→0033, 10→0034
  seq00 的 `oxts_raw/oxts.txt` 是 v8 已按 odometry 帧同步好的 dump（4544 行 ↔ 4541 帧），
  但**没有时间戳**；必须按行号直接对齐。若按 `arange*0.1` 的假时间做近邻匹配，
  seq00 的 times.txt 步长（0.1037 s ≠ 0.1 s）会让索引逐帧滑移，末尾错开 ~166 帧，
  航向/速度全部错位（2026-11-15 的 86% 弃权事故）。修正后残差 0.05°、速度相关 0.997。

输出：车体系增量 `(dxb, dyb, dyaw)`，长度 N-1，第 i 项 = 从第 i 帧到第 i+1 帧的相对运动，
      与 `reloc_coldstart.Env.window` / `exp_wall_track` 的运动模型约定一致
      （`dxb` 前向、`dyb` 左向/横向、`dyaw` 偏航增量，均为**上一帧车体系**下）。
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DK = os.path.join(ROOT, "data", "kitti")
V8 = r"F:\数据\下载\tmp\tmp"

# 经 `verify_odometry_mapping.py` 验证的映射；seq00 的 RAW 航向不可用（见模块头注释）
DRIVE = {"00": "RAW", "05": "0018", "06": "0020", "07": "0027", "09": "0033", "10": "0034"}
USABLE = {"00", "05", "06", "07", "09", "10"}

_CACHE = {}


def _load_raw(drv):
    if drv == "RAW":
        p = os.path.join(V8, "oxts_raw", "oxts.txt")
        V = np.loadtxt(p)
        return V, np.arange(len(V)) * 0.1
    d = os.path.join(V8, "oxts_%s" % drv, "oxts")
    ts = [ln.strip() for ln in open(os.path.join(d, "timestamps.txt")) if ln.strip()]
    t = np.array([np.datetime64(s.replace(" ", "T")) for s in ts])
    t = (t - t[0]) / np.timedelta64(1, "s")
    fl = sorted(os.listdir(os.path.join(d, "data")))
    V = np.array([np.array(open(os.path.join(d, "data", f)).read().split(), float)
                  for f in fl])
    return V, t[:len(V)]


def load_increments(seq, n_frames, verbose=False):
    """返回 (dxb[N-1], dyb[N-1], dyaw[N-1], info)。

    时间戳最近邻把 odometry 帧对到 oxts 帧（与 v8 `m2_eval_seq._odo_setup` 同法）。
    """
    key = (seq, n_frames)
    if key in _CACHE:
        return _CACHE[key]
    drv = DRIVE.get(seq)
    if drv is None or not os.path.exists(os.path.join(DK, "sequences", seq, "times.txt")):
        raise SystemExit("seq%s 没有可用的 OXTS 映射/时间戳" % seq)
    V, t = _load_raw(drv)
    to = np.loadtxt(os.path.join(DK, "sequences", seq, "times.txt"))
    if drv == "RAW":
        # 已按帧同步的 dump：第 i 行 ↔ 第 i 帧，按行号对齐（见模块头注释）
        n = min(n_frames, len(V), len(to))
        idx = np.arange(n)
        ts = to[idx]
    else:
        idx = np.abs(to[:n_frames, None] - t[None, :]).argmin(1)
        ts = t[idx]
    Vm = V[idx]
    dt = np.concatenate([[np.median(np.diff(ts))], np.diff(ts)])
    dt = np.clip(dt, 1e-3, None)
    dxb = (Vm[:-1, 8] * dt[1:]).astype(np.float64)          # vf·dt 前向
    dyb = (Vm[:-1, 9] * dt[1:]).astype(np.float64)          # vl·dt 横向（真实侧滑）
    dyaw = np.diff(np.unwrap(Vm[:, 5])).astype(np.float64)  # INS yaw 差分
    info = {"drive": drv, "dt_med": float(np.median(dt[1:])),
            "path_len": float(np.sum(np.hypot(dxb, dyb))),
            "yaw_span_deg": float(np.degrees(np.abs(dyaw).sum()))}
    if verbose:
        print("[oxts] seq%s ← drive %s：%d 帧增量，dt 中位 %.3f s，积分里程 %.0f m，"
              "|Δyaw| 累计 %.0f°" % (seq, drv, len(dxb), info["dt_med"],
                                     info["path_len"], info["yaw_span_deg"]))
    _CACHE[key] = (dxb, dyb, dyaw, info)
    return _CACHE[key]


def validate_heading(seq, n_frames, verbose=True):
    """诊断（用真值，仅供验证）：真实里程计积分航向与 `P_osm` 航向的残差。"""
    P = np.load(os.path.join(DK, "P_osm_%s.npz" % seq))["traj"][:n_frames]
    dxb, dyb, dyaw, _info = load_increments(seq, n_frames)
    yaw_odo = np.concatenate([[0.0], np.cumsum(dyaw)])
    yaw_gt = np.unwrap(P[:, 2])
    A = np.vstack([yaw_odo, np.ones_like(yaw_odo)]).T
    sol, *_ = np.linalg.lstsq(A, yaw_gt, rcond=None)
    res = float(np.degrees(np.std(yaw_gt - A @ sol)))
    # 位置健康检查：必须**同类相比**。
    # 曾经这里拿"积分里程（路径长度）"去比"真值 d[-1]（首尾净位移）"，seq05 打出
    # "2206 m vs 370 m" 这种看着像 6× 标度错误的字样 —— 其实是绕圈路线，两者本就不同量纲。
    px = np.concatenate([[0.0], np.cumsum(dxb)])
    py = np.concatenate([[0.0], np.cumsum(dyb)])
    gt_len = float(np.sum(np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))))
    odo_len = float(np.sum(np.hypot(dxb, dyb)))
    net_odo = float(np.hypot(px[-1], py[-1]))
    net_gt = float(np.hypot(P[-1, 0] - P[0, 0], P[-1, 1] - P[0, 1]))
    if verbose:
        print("[oxts] seq%s 航向残差 std %.2f°（斜率 %.3f）| 路程 积分 %.0f m vs 真值 %.0f m"
              "（比 %.4f）| 净位移 积分 %.0f m vs 真值 %.0f m"
              % (seq, res, sol[0], odo_len, gt_len, odo_len / max(gt_len, 1e-9),
                 net_odo, net_gt))
    return res


def validate_dr(seq, n_frames, verbose=True):
    """诊断（用真值，仅供验证）：真实航位推算的**漂移量级**。

    先做 2D 相似变换（Umeyama，含尺度）把积分轨迹对齐到真值，再报：
      · 全程积分里程、真值行驶里程；
      · 对齐后**末端位置误差**（m）与**相对漂移**（末端误差 / 里程，%）；
      · 对齐后**整段 ATE 中位**（m）。
    这就是论文里必须写的"真实里程计质量"数字。
    """
    P = np.load(os.path.join(DK, "P_osm_%s.npz" % seq))["traj"][:n_frames]
    dxb, dyb, dyaw, _info = load_increments(seq, n_frames)
    yaw = np.concatenate([[0.0], np.cumsum(dyaw)])
    px = np.zeros(len(dxb) + 1)
    py = np.zeros(len(dxb) + 1)
    for k in range(len(dxb)):
        px[k + 1] = px[k] + np.cos(yaw[k]) * dxb[k] - np.sin(yaw[k]) * dyb[k]
        py[k + 1] = py[k] + np.sin(yaw[k]) * dxb[k] + np.cos(yaw[k]) * dyb[k]
    A = np.stack([px, py], 1)
    B = P[:, :2] - P[0, :2]
    # Umeyama（含尺度）
    ca, cb = A.mean(0), B.mean(0)
    A0, B0 = A - ca, B - cb
    U, S, Vt = np.linalg.svd(A0.T @ B0)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, d])
    R = Vt.T @ D @ U.T
    s = float((S * np.array([1.0, d])).sum() / (A0 ** 2).sum())
    t = cb - s * R @ ca
    pred = (s * (R @ A.T)).T + t
    err = np.hypot(*(pred - B).T)
    path_len = float(np.sum(np.hypot(dxb, dyb)))
    gt_len = float(np.sum(np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))))
    if verbose:
        print("[oxts] seq%s 漂移诊断：里程 %.0f m（真值 %.0f m，尺度 %.3f）| "
              "末端误差 %6.1f m（= %.1f%% 里程）| ATE 中位 %.1f m p90 %.1f m"
              % (seq, path_len, gt_len, s, float(err[-1]),
                 100 * float(err[-1]) / max(path_len, 1e-9), float(np.median(err)),
                 float(np.percentile(err, 90))))
    return {"path_len": path_len, "gt_len": gt_len, "scale": s,
            "end_err": float(err[-1]), "end_pct": 100 * float(err[-1]) / max(path_len, 1e-9),
            "ate_med": float(np.median(err)), "ate_p90": float(np.percentile(err, 90))}


if __name__ == "__main__":
    for s in ("00", "05", "06", "07", "09", "10"):
        p = os.path.join(DK, "P_osm_%s.npz" % s)
        if not os.path.exists(p):
            continue
        n = len(np.load(p)["traj"])
        try:
            validate_heading(s, n)
            validate_dr(s, n)
        except SystemExit as e:
            print("[oxts] seq%s 跳过：%s" % (s, e))
