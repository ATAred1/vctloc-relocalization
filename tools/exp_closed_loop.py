# -*- coding: utf-8 -*-
"""exp_closed_loop.py —— 闭环：自适应盲走 → 在线自检 → 交棒粒子滤波 → 追踪

为什么要它
----------
到目前为止所有实验都是**开环**的：冷启动搜索给出一个位姿就算完（§16），追踪实验从
**真值 + 人为偏置**初始化（§14/§15）。真实系统是闭环：

    被绑架 → 盲走并反复尝试全局定位 → 自检"我有把握了吗" →
    (a) 有把握 → 把位姿交给粒子滤波，转入追踪
    (b) 没把握 → 继续盲走；到上界仍不行 → 报失败

本脚本把这条链跑通，并回答三个问题：
  Q1 用 §16.12 的规则（`agree_t ≤ τ` 且 `margin_n ≥ m0`）实际要盲走多远才敢交棒？
  Q2 **误锁**（声明有把握但其实错了）交给粒子滤波之后，滤波能不能自己爬回来？
  Q3 交棒后的追踪精度，与"真值初始化"（上限）和"随机初始化"（下限）差多少？

设计要点
--------
* 阶段 1（盲走+自检）与阶段 2（追踪）用的都是**同一份观测流**（`corners_seq<seq>.npz`），
  与 §16 一致；真值只用于打分。
* 阶段 1 的窗口累积用带噪里程计（MOTION），阶段 2 的粒子滤波用真值差分作为运动输入
  （与 §15.1 的协议一致，见 `exp_wall_track.run_variant` 的注释）。
* 交棒初值的不确定度按自检结果给（有信心 → σ=1 m；勉强达标 → σ=3 m），
  这是粒子滤波实际能吃到的信息。
* 逐事件写 CSV checkpoint + 自动续跑（长跑被环境杀过一次，不能再丢数据）。

用法：
    python tools/exp_closed_loop.py --seq 00 --n-anchors 8 --d-max 150
    python tools/exp_closed_loop.py --seq 06 --n-anchors 6 --d-max 250 --tau 6 --margin 0.03
    python tools/exp_closed_loop.py --seq 00 --analyze-only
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

import reloc_coldstart as RC                       # noqa: E402
import numba_coarse as NB                          # noqa: E402
import util                                        # noqa: E402
import road_constrained_particlefilter as rcpf     # noqa: E402
from exp_confident_stop import window_split, ladder_k1   # noqa: E402
from exp_selfcheck2 import solve, backmap, load_ckpt, append_row  # noqa: E402

COLS = ["k0", "seed", "D_stop", "declared", "err_lock", "err_lock_coarse", "err_hand_raw",
        "err_hand", "margin_n", "agree_t", "init_sigma", "walk_m", "tr_mean", "tr_p90",
        "tr_last10", "tr_R2", "tr_R5", "tr_lost",
        "ori_mean", "ori_p90", "ori_last10", "ori_R2", "ori_lost"]

# 逐档记录：每个检查点的候选位姿 + 两个自检信号（err_lock 只用于离线评估）
RUNG_COLS = ["k0", "seed", "D", "k1", "frames", "M",
             "pose_x", "pose_y", "pose_yaw", "margin_n", "agree_t", "agree_valid",
             "err_lock", "err_coarse", "rule_pass", "stop", "valid"]


# ------------------------------------------------------------------ 交棒重锚
def handoff_obs(env, k0, k_hand, path, pt, n_back):
    """把交棒前 `n_back` 帧的墙角观测表达在**交棒帧车身系**里。

    为什么要重锚：全局搜索解的是**窗口起点 k0** 的位姿，推进到交棒帧要走 D 米。
    k0 位姿里哪怕只有 ~2° 的航向误差，乘上 250 m 力臂就是 ~8 m 的位置误差
    （seq07 实测：锁定位姿 1.01 m → 交棒帧 6.88 m）。用最近若干帧观测在交棒帧上
    重新拟合，杠杆只有 ~20 帧（噪声 ~0.1 m / 0.7°），放大可忽略。
    """
    j0 = max(0, k_hand - k0 - n_back)
    j1 = k_hand - k0
    idx = np.where((env.frame >= k0 + j0) & (env.frame <= k0 + j1))[0]
    if len(idx) == 0:
        return np.zeros((0, 2))
    f = env.frame[idx].astype(int) - k0
    b = env.body[idx, :2]
    ct, st = np.cos(pt[f]), np.sin(pt[f])
    wx = path[f, 0] + ct * b[:, 0] - st * b[:, 1]
    wy = path[f, 1] + st * b[:, 0] + ct * b[:, 1]
    ch, sh = np.cos(pt[j1]), np.sin(pt[j1])
    dx, dy = wx - path[j1, 0], wy - path[j1, 1]
    return np.stack([ch * dx + sh * dy, -sh * dx + ch * dy], 1)


def cluster_xy(xy, eps=0.8):
    """贪心聚簇（与 Env.window 同口径），返回簇心。"""
    if len(xy) == 0:
        return np.zeros((0, 2))
    from scipy.spatial import cKDTree
    kt = cKDTree(xy)
    used = np.zeros(len(xy), bool)
    out = []
    for i in np.argsort(np.sum(xy ** 2, 1)):
        if used[i]:
            continue
        nb = kt.query_ball_point(xy[i], eps)
        out.append(xy[nb].mean(0))
        used[nb] = True
    return np.array(out)


def reanchor(env, obs_hand, pose, walk_dir, d_arm, sig0=0.8, yaw0_deg=1.5,
             xy_range=10.0, xy_step=1.0, yaw_range=6.0, yaw_step=1.0,
             return_prior=False):
    """在交棒帧上用短杠杆观测重锚，**并把推进后的位姿当成各向异性先验**。

    为什么不能无约束地最大化似然（第一版就是这么写的，结果把 seq00 弄坏了）：
    只用最近 ~20 帧观测时似然面是"饱和"的，±10 m 内常有更高的伪峰，
    于是重锚会把一个本来 0.55 m 的好位姿拉到 10.87 m 外（追踪 20 m）。

    正确做法（贝叶斯）：推进后的位姿本身是一条**带已知不确定度的观测**。
    全局搜索给的 k0 位姿有 (σ0, σ_yaw0)；推进 d 米后，航向误差 ε 被力臂放大成
    垂直于行进方向的 σ⊥ = √(σ0² + (d·σ_yaw0)²)，而沿行进方向仍是 σ∥ = σ0。
    重锚就是"各向异性先验 × 最近观测似然"的最大后验。

    `return_prior=True` 时额外返回 (σ∥, σ⊥, σ_yaw0)——**这个先验就是交棒位姿的
    不确定度估计**，应该喂给粒子滤波当初始散布（见 `track` 的 `--handoff-sigma`）。
    """
    loc = cluster_xy(obs_hand)
    u = np.asarray(walk_dir, float)
    u = u / (np.linalg.norm(u) + 1e-9)
    s_perp = float(np.hypot(sig0, d_arm * np.radians(yaw0_deg)))
    s_par = float(sig0)
    sy = np.radians(yaw0_deg)
    prior = (s_par, s_perp, sy, u)
    if len(loc) < 3:
        return (pose, prior) if return_prior else pose

    def map_score(x, y, t):
        ll = RC.v8_loglike(env, loc, x, y, t)
        dx, dy = x - pose[0], y - pose[1]
        par = dx * u[0] + dy * u[1]
        perp = -dx * u[1] + dy * u[0]
        dt = (t - pose[2] + np.pi) % (2 * np.pi) - np.pi
        return ll - 0.5 * ((par / s_par) ** 2 + (perp / s_perp) ** 2 + (dt / sy) ** 2)

    best = (map_score(pose[0], pose[1], pose[2]), pose)
    for x in np.arange(pose[0] - xy_range, pose[0] + xy_range + 1e-9, xy_step):
        for y in np.arange(pose[1] - xy_range, pose[1] + xy_range + 1e-9, xy_step):
            for t in np.deg2rad(np.arange(np.degrees(pose[2]) - yaw_range,
                                          np.degrees(pose[2]) + yaw_range + 1e-9, yaw_step)):
                v = map_score(x, y, t)
                if v > best[0]:
                    best = (v, (float(x), float(y), float(t)))
    p = best[1]
    if p is pose:                       # 先验就是最优 → 不动（避免无谓漂移）
        return (pose, prior) if return_prior else pose
    p = RC.fine_refine(env, loc, p[0], p[1], p[2])      # ±1.5 m / ±4° 局部抛光
    p = (float(p[0]), float(p[1]), float(p[2]))
    return (p, prior) if return_prior else p

LADDER_DEFAULT = "30,45,60,90,120,150,200,250"


# ------------------------------------------------------------------ 阶段 2：追踪
def build_road_field(seq):
    """道路距离场（与 exp_wall_track.load_road_field 同构）。"""
    p = os.path.join(ROOT, "data", "kitti", "fields_seq%s" % seq, "road_network.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {"origin": np.array([float(z["x0"]), float(z["y0"])]),
            "res": float(z["res"]), "inside": z["dist_m"], "clear": z["dist_m"],
            "free": z["dist_m"], "dilate_m": 0.0, "max_clear": float(z["dist_m"].max())}


def track(env, pose, sigma, k_from, k_to, args, seed, prior=None):
    """从 pose=(x,y,yaw) 处初始化粒子滤波，喂 [k_from, k_to) 的角点观测，返回逐帧误差。

    pose 来自阶段 1（全局搜索）。运动输入用 `Env.increments(..., seed)` ——
    与环1 累积、环3 时序回推**同一条**里程计流（'sim' = 真值差分 + 该 seed 的噪声，
    'oxts' = 真实车载里程计）。

    `prior = (σ∥, σ⊥, σ_yaw, u_world)`：环4 各向异性先验给出的**交棒不确定度估计**。
    `--handoff-sigma estimated` 时用它做初始散布（否则用固定的 `sigma`）。
    为什么这很重要：固定 σ=1 m 而真实交棒误差 2.5–3.8 m 时，**没有一粒粒子落在真解附近**，
    滤波只能锁在错模式里出不来（seq00 k0=1800 实测：追踪 Rt≤2 m 3.2%，而真值初始化 74.4%）。
    """
    P = env.P
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    start = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    start[:2, :2] = [[c, -s], [s, c]]
    start[:2, 3] = [x, y]
    pf = rcpf.RoadConstrainedParticleFilter(
        args.particles, start, sigma, np.radians(4.0 * sigma),
        env.map, args.polevar, T_w_o=np.eye(4), d_max=args.d_max,
        road_field=(build_road_field(env.seq) if args.road_field else None),
        building_penalty=args.road_k,
        road_weight=1.0, rng=np.random.default_rng(args.seed))
    if prior is not None and args.handoff_sigma == "estimated":
        # 各向异性初始化：沿行进方向 σ∥、垂直方向 σ⊥（力臂放大量），航向 σ_yaw。
        s_par, s_perp, sy, u = prior
        L = np.array([[u[0], -u[1]], [u[1], u[0]]]) @ np.diag([s_par, s_perp])
        rng = np.random.default_rng(args.seed + 977)
        dxy = rng.standard_normal((args.particles, 2)) @ L.T
        dth = rng.standard_normal(args.particles) * sy
        pf.particles = np.matmul(start, util.xyp2ht(np.hstack([dxy, dth[:, None]])))
    # 运动输入跟随 env.odo：'sim' = 真值差分 + 该 seed 的噪声实现；'oxts' = 真实车载里程计
    dxb, dyb, dyaw = env.increments(0, len(P), seed)
    rel = np.zeros((len(P), 3))
    rel[:-1, 0], rel[:-1, 1], rel[:-1, 2] = dxb, dyb, dyaw
    cov3 = np.diag([args.odo_sigma ** 2, args.odo_sigma ** 2, np.radians(args.odo_yaw) ** 2])
    errs = []
    for k in range(k_from, min(k_to, len(P))):
        if k > k_from:
            pf.update_motion(rel[k - 1], cov3)
        # 交棒退火：刚交棒时位姿可能有 ~sigma 的误差，而似然门 d_max 只有 1 m——
        # 门太紧会让所有粒子的观测都落空（权重压到底板、退化成纯里程计外推），
        # 于是"2.5 m 的初始误差"永远拉不回来。前 anneal 帧放宽门，再收回。
        if args.anneal_frames:
            gate = args.d_max_handoff
            if prior is not None and args.handoff_sigma == "estimated":
                # 门宽必须与初始散布匹配：散布 2.5 m 而门只有 3 m 时，
                # 错模式的粒子照样能把观测"对上"，退火反而在奖励错误模式。
                gate = max(gate, 2.0 * prior[1])
            pf.d_max = gate if (k - k_from) < args.anneal_frames else args.d_max
        b = env.body[env.frame == k][:, :2]
        if len(b) >= 2:
            obs = np.hstack([b, np.full((len(b), 1), 0.1), np.zeros((len(b), 1)),
                             np.zeros((len(b), 2))])
            pf.update_measurement(obs)
        e = pf.estimate_pose()
        errs.append(float(np.hypot(e[0, 3] - P[k, 0], e[1, 3] - P[k, 1])))
    return np.array(errs) if errs else np.zeros(0)


def track_stats(e):
    if len(e) == 0:
        return dict(tr_mean=np.nan, tr_p90=np.nan, tr_last10=np.nan, tr_R2=np.nan,
                    tr_R5=np.nan, tr_lost=np.nan)
    return dict(tr_mean=float(e.mean()), tr_p90=float(np.percentile(e, 90)),
                tr_last10=float(e[-10:].mean()), tr_R2=float(100 * (e <= 2).mean()),
                tr_R5=float(100 * (e <= 5).mean()), tr_lost=float(100 * (e > 10).mean()))


# ------------------------------------------------------------------ 单事件
def one_event(env, k0, seed, args, ladder, rung_log=None):
    """阶段1（盲走+自检）→ 阶段2（交棒追踪）。返回一行结果或 None。

    `--fixed-d D` 时退化为"固定盲走 D 米 + 无自检直接交棒"的对照策略（只解一次，快）。
    """
    P = env.P
    D_stop, declared = np.nan, 0.0
    pose = None
    sig = args.sigma_conf
    rungs = [args.fixed_d] if args.fixed_d > 0 else ladder
    for D in rungs:
        k1 = ladder_k1(env, k0, D, seed)
        if k1 is None:
            if rung_log is not None:
                rung_log.append(dict(k0=k0, seed=seed, D=D, k1=-1, frames=0, M=0,
                                     pose_x="", pose_y="", pose_yaw="",
                                     margin_n="", agree_t="", agree_valid=0,
                                     err_lock="", err_coarse="",
                                     rule_pass=0, stop=1, valid=0))
            break
        (pa, ta), (pb, tb), truth, path, pt = window_split(env, k0, k1, seed)
        allpos = np.vstack([pa, pb]) if len(pb) else pa
        allt = np.concatenate([ta, tb]) if len(tb) else ta
        r1 = solve(env, allpos, allt, path, fine=not args.no_fine)
        if r1 is None:
            if rung_log is not None:
                rung_log.append(dict(k0=k0, seed=seed, D=D, k1=k1, frames=k1 - k0,
                                     M=len(allpos), pose_x="", pose_y="", pose_yaw="",
                                     margin_n="", agree_t="", agree_valid=0,
                                     err_lock="", err_coarse="",
                                     rule_pass=0,
                                     stop=int(D >= ladder[-1]), valid=0))
            continue
        # 时序一致性：后移 delta 帧再解一次并回推（固定 D 对照模式跳过，省时间）
        agree_t = np.nan
        if args.fixed_d <= 0:
            k0b, k1b = k0 + args.delta, k1 + args.delta
            if k1b < len(P):
                (pc, tc), _x, _t, pathb, _ptb = window_split(env, k0b, k1b, seed)
                r2 = solve(env, pc, tc, pathb, fine=not args.no_fine)
                if r2 is not None:
                    if args.backmap == "truth":
                        # 消融用：恢复 2026-09-24 之前的"真值回推"，用来量化这处泄漏
                        # 对闭环判定（声明率 / D_stop / 误锁率）到底有多大影响。
                        Pt = env.P
                        dxy = Pt[k0b, :2] - Pt[k0, :2]
                        dyaw = Pt[k0b, 2] - Pt[k0, 2]
                        back = (float(r2["pose"][0] - dxy[0]), float(r2["pose"][1] - dxy[1]),
                                float(r2["pose"][2] - dyaw))
                    else:
                        back = backmap(env, r2["pose"], k0, k0b, seed)
                    agree_t = float(np.hypot(r1["pose"][0] - back[0],
                                             r1["pose"][1] - back[1]))
        margin_n = r1["margin"] / max(r1["n"], 1)
        ok = (np.isfinite(agree_t) and agree_t <= args.tau) and (margin_n >= args.margin)
        err_r = float(np.hypot(r1["pose"][0] - truth[0], r1["pose"][1] - truth[1]))
        err_c = ""
        if "pose_coarse" in r1:
            err_c = float(np.hypot(r1["pose_coarse"][0] - truth[0],
                                   r1["pose_coarse"][1] - truth[1]))
        if rung_log is not None:
            rung_log.append(dict(k0=k0, seed=seed, D=D, k1=k1, frames=k1 - k0,
                                 M=r1["n"], pose_x=float(r1["pose"][0]),
                                 pose_y=float(r1["pose"][1]),
                                 pose_yaw=float(r1["pose"][2]),
                                 margin_n=margin_n,
                                 agree_t=(agree_t if np.isfinite(agree_t) else ""),
                                 agree_valid=int(np.isfinite(agree_t)),
                                 err_lock=err_r, err_coarse=err_c,
                                 rule_pass=int(ok), stop=0, valid=1))
        if args.fixed_d > 0:
            ok, D_stop, declared, pose = False, D, 1.0, r1["pose"]   # 固定策略：无条件交棒
            err_lock = err_r
            if rung_log is not None:
                rung_log[-1]["stop"] = 1
            break
        if ok or D >= ladder[-1]:
            D_stop, declared, pose = D, float(ok), r1["pose"]
            err_lock = err_r
            if rung_log is not None:
                rung_log[-1]["stop"] = 1
            # 交棒帧 = 窗口最后一帧（不要用 k0！车已经又走了 D 米）
            j = k1 - 1 - k0
            cand_yaw = float(pose[2]) + float(pt[j])
            cc, ss = np.cos(pose[2]), np.sin(pose[2])
            pose_hand = (float(pose[0] + cc * path[j, 0] - ss * path[j, 1]),
                         float(pose[1] + ss * path[j, 0] + cc * path[j, 1]),
                         cand_yaw)
            if np.isfinite(agree_t) and agree_t > args.tau * 0.7:
                sig = args.sigma_weak          # 勉强达标 → 交棒不确定度放宽
            break
    if args.fixed_d > 0 and pose is not None:
        j = k1 - 1 - k0
        cc, ss = np.cos(pose[2]), np.sin(pose[2])
        pose_hand = (float(pose[0] + cc * path[j, 0] - ss * path[j, 1]),
                     float(pose[1] + ss * path[j, 0] + cc * path[j, 1]),
                     float(pose[2]) + float(pt[j]))
        sig = args.sigma_weak
    if pose is None:
        return None
    k_hand = k1 - 1
    k_end = min(k_hand + args.track_len, len(P) - 1)
    if k_end - k_hand < 20:
        return None
    err_hand_raw = float(np.hypot(pose_hand[0] - P[k_hand, 0], pose_hand[1] - P[k_hand, 1]))
    # ---- 交棒重锚：用最近若干帧观测 + 各向异性先验，在交棒帧上重新拟合 ----
    hand_prior = None
    if args.reanchor > 0:
        obs_hand = handoff_obs(env, k0, k_hand, path, pt, args.reanchor)
        j1 = k_hand - k0
        cc, ss = np.cos(pose[2]), np.sin(pose[2])
        d_world = np.array([cc * path[j1, 0] - ss * path[j1, 1],
                            ss * path[j1, 0] + cc * path[j1, 1]])   # 估计的行进方向（不用真值）
        pose_hand, hand_prior = reanchor(env, obs_hand, pose_hand, d_world,
                                         float(np.linalg.norm(d_world)), return_prior=True)
    err_hand = float(np.hypot(pose_hand[0] - P[k_hand, 0], pose_hand[1] - P[k_hand, 1]))
    # 消融用：不做细精修时的 top-1 误差（量化"细精修值多少"）
    err_lock_coarse = float(np.hypot(r1["pose_coarse"][0] - truth[0],
                                     r1["pose_coarse"][1] - truth[1]))

    # 阶段 2a：用自检给出的位姿（已推进到交棒帧）交棒
    e_hat = track(env, pose_hand, sig, k_hand, k_end, args, seed, prior=hand_prior)
    st = track_stats(e_hat)
    # 阶段 2b：参考上限 —— 用真值位姿初始化（粒子滤波自身最好能给到什么）
    e_ori = track(env, (P[k_hand, 0], P[k_hand, 1], P[k_hand, 2]), 0.5, k_hand, k_end, args, seed)
    so = track_stats(e_ori)
    return {"k0": k0, "seed": seed, "D_stop": D_stop, "declared": declared,
            "err_lock": err_lock, "err_lock_coarse": err_lock_coarse,
            "err_hand_raw": err_hand_raw, "err_hand": err_hand,
            "margin_n": margin_n,
            "agree_t": agree_t if np.isfinite(agree_t) else -1.0,
            "init_sigma": sig,
            "walk_m": float(np.hypot(P[k_hand, 0] - P[k0, 0], P[k_hand, 1] - P[k0, 1])),
            "tr_mean": st["tr_mean"], "tr_p90": st["tr_p90"], "tr_last10": st["tr_last10"],
            "tr_R2": st["tr_R2"], "tr_R5": st["tr_R5"], "tr_lost": st["tr_lost"],
            "ori_mean": so["tr_mean"], "ori_p90": so["tr_p90"],
            "ori_last10": so["tr_last10"], "ori_R2": so["tr_R2"], "ori_lost": so["tr_lost"]}


# ------------------------------------------------------------------ 分析
def analyze(rows, args):
    if not rows:
        print("没有数据")
        return
    A = {k: np.array([r[k] for r in rows]) for k in COLS}
    n = len(rows)
    decl = A["declared"] > 0.5
    good = decl & (A["err_lock"] <= 2.0)
    bad = decl & (A["err_lock"] > 2.0)
    abst = ~decl
    print("\n=== 事件级统计（n=%d）===" % n)
    print("  声明已定位        %5d (%.0f%%)" % (decl.sum(), 100 * decl.mean()))
    print("  其中正确(≤2 m)    %5d (%.0f%%)   ← 真·成功" % (good.sum(), 100 * good.mean()))
    print("  其中误锁(>2 m)    %5d (%.0f%%)   ← 危险：把错位姿交给了滤波" % (bad.sum(), 100 * bad.mean()))
    print("  弃权（到上界未定）  %5d (%.0f%%)" % (abst.sum(), 100 * abst.mean()))
    if decl.any():
        print("  声明者的停止距离中位 %.0f m（四分位 %.0f–%.0f）"
              % (np.median(A["D_stop"][decl]), np.percentile(A["D_stop"][decl], 25),
                 np.percentile(A["D_stop"][decl], 75)))
    # 配对样本：正确声明 vs 误锁 vs 真值初始化
    print("\n=== 交棒后的追踪误差（m）===")
    print("%-16s %6s %8s %8s %9s %8s %8s" %
          ("子集", "n", "mean", "p90", "后10帧", "Rt≤2m", ">10m"))
    for name, m in (("全部事件", np.ones(n, bool)), ("正确声明", good), ("误锁", bad),
                    ("弃权(尽力交棒)", abst)):
        if m.sum() == 0:
            continue
        print("%-16s %6d %8.2f %8.2f %9.2f %8.1f %8.1f"
              % (name, m.sum(), A["tr_mean"][m].mean(), A["tr_p90"][m].mean(),
                 A["tr_last10"][m].mean(), A["tr_R2"][m].mean(), A["tr_lost"][m].mean()))
    print("%-16s %6d %8.2f %8.2f %9.2f %8.1f %8.1f"
          % ("参考:真值初始化", n, A["ori_mean"].mean(), A["ori_p90"].mean(),
             A["ori_last10"].mean(), A["ori_R2"].mean(), A["ori_lost"].mean()))
    # Q2：误锁之后滤波能不能爬回来
    if bad.sum():
        rec = (A["tr_last10"][bad] <= 2.0).sum()
        print("\n=== Q2 误锁之后，粒子滤波能否自行恢复 ===")
        print("  误锁 %d 个；交棒后最后 10 帧回到 ≤2 m 的只有 %d 个（%.0f%%）"
              % (bad.sum(), rec, 100 * rec / bad.sum()))
        print("  误锁事件的交棒误差中位 %.0f m；追踪误差中位 %.0f m（几乎原地不动 = 滤波被错位姿锁死）"
              % (np.median(A["err_lock"][bad]), np.median(A["tr_mean"][bad])))
    # 与固定盲走对照
    # 与固定盲走对照：注意**本表内的"固定 D"行是有选择偏置的**（只统计"恰好在该 D 停下"
    # 的子集，而这些事件本来就更容易）。公平的对照要用 `--fixed-d` 单独跑一遍，
    # 然后用 `--compare` 汇总。这里只作为"停在哪一档"的分布参考。
    print("\n=== 停在哪个 D（同一批事件；注意「固定 D」行有选择偏置）===")
    print("%-22s %8s %10s %10s" % ("策略", "盲走中位", "锁定正确率", "追踪 Rt≤2m"))
    print("%-22s %8.0f %9.0f%% %9.1f%%"
          % ("自适应(自检)", np.median(A["D_stop"]), 100 * good.mean(),
             A["tr_R2"][good].mean() if good.any() else float("nan")))
    for D in sorted(set(A["D_stop"])):
        m = np.abs(A["D_stop"] - D) < 1e-6
        print("%-22s %8d %9.0f%% %9.1f%%   （n=%d）"
              % ("停在 D=%.0f 的子集" % D, int(D), 100 * (A["err_lock"][m] <= 2).mean(),
                 A["tr_R2"][m].mean(), int(m.sum())))


def compare(paths):
    """汇总多个 closed-loop CSV（自适应 vs 固定盲走），给出公平对照表。

    **只统计实际交棒的事件**：自适应策略弃权的事件记为"未交棒"（这是它的正确行为），
    不能算成锁定失败 —— 否则会把"诚实弃权"误报成"错误"。
    """
    print("\n=== 策略对照（公平版：各自独立跑完整事件集，只统计实际交棒的事件）===")
    print("%-14s %5s %7s %7s %9s %9s %10s %10s"
          % ("策略", "事件", "交棒率", "弃权率", "交棒且≤2m", "误锁>2m", "追踪 mean", "追踪Rt≤2m"))
    for tag, p in paths:
        rows = load_ckpt(p, COLS)
        if not rows:
            continue
        A = {k: np.array([r[k] for r in rows]) for k in COLS}
        n = len(rows)
        m = A["declared"] > 0.5
        if m.sum() == 0:
            continue
        ok = A["err_lock"][m] <= 2.0
        print("%-14s %5d %6.0f%% %6.0f%% %8.1f%% %8.1f%% %10.2f %10.1f"
              % (tag, n, 100 * m.mean(), 100 * (1 - m.mean()), 100 * ok.mean(),
                 100 * (1 - ok.mean()), A["tr_mean"][m].mean(), A["tr_R2"][m].mean()))
    print("（固定策略交棒率恒为 100%：它的「误锁>2m」就是没有自检的代价；"
          "自适应策略靠「弃权」把误锁压到 0，代价是交棒率）")


def main(argv=None):
    ap = argparse.ArgumentParser(description="闭环：自适应盲走 → 自检 → 交棒追踪")
    ap.add_argument("--seq", default="00")
    ap.add_argument("--ladder", default=LADDER_DEFAULT)
    ap.add_argument("--n-anchors", type=int, default=8)
    ap.add_argument("--all-anchors", action="store_true",
                    help="用满 --step 网格上的**全部**绑架点（锚点加密跑用这个，"
                         "比传一个猜的 --n-anchors 更不容易采成子集）")
    ap.add_argument("--step", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--delta", type=int, default=20, help="时序一致性窗口后移帧数")
    ap.add_argument("--tau", type=float, default=6.0, help="agree_t 阈值（m）")
    ap.add_argument("--margin", type=float, default=0.03, help="margin_n 阈值")
    ap.add_argument("--sigma-conf", type=float, default=1.0, help="有把握时的交棒不确定度（m）")
    ap.add_argument("--sigma-weak", type=float, default=3.0, help="勉强达标时的交棒不确定度（m）")
    ap.add_argument("--handoff-sigma", default="fixed", choices=("fixed", "estimated"),
                    help="交棒初始散布：fixed = 用 sigma-conf/weak（固定）；"
                         "estimated = 用环4 各向异性先验估出的 (σ∥, σ⊥, σ_yaw)")
    ap.add_argument("--reanchor", type=int, default=20,
                    help="交棒重锚用的最近帧数（0=关闭；这是消除'长力臂把航向误差放大成"
                         "位置误差'的关键一步）")
    ap.add_argument("--track-len", type=int, default=250, help="交棒后追踪帧数")
    ap.add_argument("--particles", type=int, default=1000)
    ap.add_argument("--polevar", type=float, default=1.5)
    ap.add_argument("--d-max", type=float, default=1.0)
    ap.add_argument("--anneal-frames", type=int, default=20,
                    help="交棒后的似然门退火帧数（0=关闭）")
    ap.add_argument("--d-max-handoff", type=float, default=3.0,
                    help="退火期间的似然门（m）")
    ap.add_argument("--odo-sigma", type=float, default=0.02)
    ap.add_argument("--odo-yaw", type=float, default=0.2)
    ap.add_argument("--road-k", type=float, default=2.0)
    ap.add_argument("--road-field", action="store_true",
                    help="给粒子滤波挂道路场（默认关：fields_seq 的 dist_m 喂进 exp(-k·d) 太陡，"
                         "离路 2 m 就 ×0.018、5 m 就 ×4.5e-5，会把粒子整族杀光；"
                         "§15.1 的论文口径结果也是不挂道路场的）")
    ap.add_argument("--corners", default=None,
                    help="覆盖墙角流文件；seq00 若不指定会自动用锁定判据流（见 RC.default_corners）")
    ap.add_argument("--allow-legacy-corners", action="store_true",
                    help="seq00 允许退回 legacy 角点流（只用于复现 §16.6 的对照）")
    ap.add_argument("--odo", default="sim", choices=("sim", "oxts"),
                    help="运动来源：sim = 真值差分+仿真噪声；oxts = 真实车载里程计")
    ap.add_argument("--no-fine", action="store_true",
                    help="关闭 top-1 细精修（闭环默认**开启**，与冷启动三件套一致；"
                         "关掉会让 ≤2 m 判据严重低估方法，仅供消融）")
    ap.add_argument("--backmap", default="odo", choices=("odo", "truth"),
                    help="agree_t 的时序回推用什么：odo = 同一段里程计（正确）；"
                         "truth = 真值相对位姿（2026-09-24 之前的旧实现，仅供消融）")
    ap.add_argument("--tag", default="",
                    help="结果文件名后缀（用于区分同一序列的另一种配置，例如 hsest = 估计交棒协方差）")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--fixed-d", type=float, default=0.0,
                    help=">0 时退化为固定盲走 D 米 + 无自检直接交棒（公平对照基线）")
    ap.add_argument("--log-rungs", action="store_true",
                    help="在每个检查档记录候选位姿/margin_n/agree_t（离线 anytime 评测用）")
    ap.add_argument("--compare", action="store_true",
                    help="只汇总 closed_loop_<seq>*_rows.csv 出策略对照表")
    args = ap.parse_args(argv)
    ladder = [float(x) for x in args.ladder.split(",")]
    if args.compare:
        import glob as _glob
        pats = sorted(_glob.glob(os.path.join(ROOT, "data", "kitti",
                                              "closed_loop_%s*_rows.csv" % args.seq)))
        compare([(os.path.basename(p).replace("closed_loop_", "").replace("_rows.csv", ""), p)
                 for p in pats])
        return 0
    # 文件名必须带里程计来源：否则 `--odo sim` 和 `--odo oxts` 会写同一个文件，
    # 两条流水线并行跑就会把两种口径的行混进一张表（比"跑错配置"更难发现）。
    odo_tag = "" if args.odo == "sim" else "_%s" % args.odo
    tag = ("_" + args.tag) if args.tag else ""
    ckpt = args.ckpt or os.path.join(ROOT, "data", "kitti",
                                     ("closed_loop_%s%s%s_fixed%d_rows.csv"
                                      % (args.seq, odo_tag, tag, int(args.fixed_d))
                                      if args.fixed_d > 0 else
                                      "closed_loop_%s%s%s_rows.csv" % (args.seq, odo_tag, tag)))
    rows = [] if args.no_resume else load_ckpt(ckpt, COLS)
    if args.analyze_only:
        print("只分析已有结果：%s（%d 个事件）" % (ckpt, len(rows)))
        analyze(rows, args)
        return 0

    NB.set_num_threads(args.threads)
    # seq00 的角点流默认走锁定判据流：漏了 --corners 会静默降级到 legacy，
    # 而自停恰好停在两套流差距最大的区间（2026-09-28 事故，见 RC.default_corners）
    corners = args.corners or RC.default_corners(args.seq, args.allow_legacy_corners)
    args.corners = corners
    env = RC.Env(args.seq, verbose=True, corners=corners, odo=args.odo)
    if args.odo == "oxts":
        import oxts_odometry as OXT
        OXT.validate_heading(args.seq, len(env.P))
    N = len(env.P)
    grid = list(range(0, max(1, N - 220), args.step))
    # 去重：n_anchors 大于网格点数时（短序列，如 seq06/07 只有 6 个格点），
    # linspace 会取出重复索引 → **同一个绑架点跑两遍、统计里算两次**（本轮真实踩到：
    # seq06 的 k0=0/k0=300 各出现两次）。排序后去重，并把实际点数报出来。
    if args.all_anchors:
        picks = list(grid)
        print("[anchors] seq%s --all-anchors：--step %d 网格共 %d 个绑架点（× %d 种子 = %d 事件）"
              % (args.seq, args.step, len(picks), args.seeds, len(picks) * args.seeds))
    else:
        picks = sorted({grid[i] for i in np.linspace(0, len(grid) - 1, args.n_anchors)
                        .astype(int)})
        if len(picks) < args.n_anchors:
            print("[warn] seq%s 只有 %d 个可用绑架点（请求 %d 个）：--step %d 下网格仅 %d 点"
                  % (args.seq, len(picks), args.n_anchors, args.step, len(grid)))
    done = {(int(r["k0"]), int(r["seed"])) for r in rows}
    print("[ckpt] %s：已有 %d 个事件；本次跑 %d 个绑架点 × %d 种子"
          % (os.path.basename(ckpt), len(rows), len(picks), args.seeds))
    from exp_selfcheck2 import ensure_ckpt, acquire_lock, release_lock
    # 并发写守卫：同一结果文件只允许一个写者（见 acquire_lock 的事故注释）。
    # 用 atexit 释放：正常结束与异常退出都会清掉；被强杀时锁会按"陈旧"处理。
    import atexit
    atexit.register(release_lock, acquire_lock(ckpt))
    if args.no_resume and os.path.exists(ckpt):
        os.remove(ckpt)
    write_header = ensure_ckpt(ckpt, COLS)
    rung_ckpt = ckpt.replace("_rows.csv", "_rungs.csv")
    rung_header = args.log_rungs and (not os.path.exists(rung_ckpt)
                                      or os.path.getsize(rung_ckpt) == 0)
    # 协议留痕：CSV 本身不带"这行是用什么配置跑出来的"，跨天/跨版本对照时就会踩坑
    # （本轮真实踩到：9/27 的 sim 基线用 --reanchor 80，9/28 补跑的用默认 20，
    # 两张表混在一起横比就错了）。把 argv 落成 sidecar，事后可查。
    with open(ckpt + ".cmd.txt", "w", encoding="utf-8") as fh:
        fh.write("when: %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
        fh.write("argv: %s\n" % " ".join(sys.argv))
        fh.write("seq=%s odo=%s seeds=%d n_anchors=%d step=%d ladder=%s\n"
                 % (args.seq, args.odo, args.seeds, args.n_anchors, args.step, args.ladder))
        fh.write("reanchor=%d anneal_frames=%d d_max_handoff=%.1f d_max=%.1f fixed_d=%.0f "
                 "tau=%.1f margin=%.3f road_field=%s handoff_sigma=%s backmap=%s fine=%s"
                 " corners=%s\n"
                 % (args.reanchor, args.anneal_frames, args.d_max_handoff, args.d_max,
                    args.fixed_d, args.tau, args.margin, args.road_field,
                    args.handoff_sigma, args.backmap, not args.no_fine,
                    args.corners or "(default)"))
    t0 = time.time()
    for k0 in picks:
        for seed in range(1, args.seeds + 1):
            if (k0, seed) in done:
                continue
            rung_log = [] if args.log_rungs else None
            r = one_event(env, k0, seed, args, ladder, rung_log=rung_log)
            if args.log_rungs and rung_log:
                for rr in rung_log:
                    append_row(rung_ckpt, rr, rung_header, RUNG_COLS)
                    rung_header = False
            if r is None:
                continue
            rows.append(r)
            append_row(ckpt, r, write_header, COLS)
            write_header = False
            print("  k0=%-5d seed%d | 盲走 %5.0f m | 声明 %s | 锁定位姿误差 %7.2f m | "
                  "交棒帧误差 %7.2f m | agree_t %6.2f | 追踪 mean %6.2f Rt≤2m %5.1f%% | %.0fs"
                  % (k0, seed, r["D_stop"], "是" if r["declared"] > 0.5 else "否",
                     r["err_lock"], r["err_hand"], r["agree_t"], r["tr_mean"], r["tr_R2"],
                     time.time() - t0), flush=True)
    print("\n完成 %d 个事件（%.0fs）-> %s" % (len(rows), time.time() - t0, ckpt))
    analyze(rows, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
