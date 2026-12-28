# -*- coding: utf-8 -*-
"""exp_confident_stop.py —— 盲跑中能否"自知"已能定位？能否据此提前停？

问题
----
现在的协议是**固定**盲跑 D 米（60/100/200）再重定位。如果可以**在线判断"已经能定住了"**，
就可以改成"给定上界 D_max，达到理论最短盲跑距离就停"，省时间也省风险。

做法（离线、可验证）
--------------------
对每个绑架点 k0、里程计噪声种子 seed，沿**递增的盲跑距离** D ∈ 阶梯，逐档做一次完整重定位。
注意 `Env.window` 用同一个 seed 逐帧抽噪声，所以不同 D 的窗口是**同一段行程的前缀**，
物理上自洽（同一辆车、同一段噪声）。

每档计算三个**不需要真值**的自我评估信号：

1. `held_frac` —— **留出法交叉验证**：把窗口内观测按**帧奇偶**分成两半，
   只用偶数帧的墙角解位姿，再用奇数帧的墙角去"验证"该位姿（落在 GATE 内即算内点）。
   真解应当两半一致；凑出来的假解不会被另一半支持。
2. `margin` —— 粗搜里 top1 与"离 top1 > 8 m 的最佳假设"的 `S + λ·dirScore` 差（歧义度）。
3. `n_in` —— 选定位姿处的内点数。

同时记录**真值误差**（真值只用于评估，不进入任何信号），于是可以问：

* 每档信号能否区分"这一档已经能定住（err≤2 m）"与"定不住"？（AUC / 阈值表）
* 若用"第一个信号达标的 D"作为停止距离：**误停率**（停了但错）与**多余距离**
  （停止距离 − 该事件真正需要的最短距离 D*）各是多少？
* 各 D 上"已经可解"的事件比例 → 这就是该方法的**理论最短盲跑距离分布**。

用法：
    python tools/exp_confident_stop.py --seq 00 --ladder 30,45,60,90,120,150,200,250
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

import reloc_coldstart as RC  # noqa: E402
import numba_coarse as NB      # noqa: E402


def window_split(env, k0, k1, seed):
    """与 `Env.window` 同构，但按**帧奇偶**把观测分成两半（纯留出法交叉验证用）。

    运动来源跟随 `env.odo`：`'sim'` = 真值差分 + 仿真噪声；`'oxts'` = 真实里程计（不加噪声）。
    """
    P = env.P
    n = k1 - k0
    # 运动学来源统一走 Env.dead_reckon（与环1/环3/环6 同一条里程计流，见 reloc_coldstart.Env）
    path, pt = env.dead_reckon(k0, k1, seed)
    px, py = path[:, 0], path[:, 1]

    idx = np.where((env.frame >= k0) & (env.frame < k1))[0]
    fk = env.frame[idx].astype(int) - k0
    fxy = env.body[idx, :2]
    ft = env.body_t[idx]
    ct, st = np.cos(pt[fk]), np.sin(pt[fk])
    raw = np.stack([px[fk] + ct * fxy[:, 0] - st * fxy[:, 1],
                    py[fk] + st * fxy[:, 0] + ct * fxy[:, 1]], 1)
    raw_t = (ft + np.degrees(pt[fk])) % 90.0

    def cluster(sel):
        p, tt = raw[sel], raw_t[sel]
        if len(p) == 0:
            return np.zeros((0, 2)), np.zeros(0)
        kt = cKDTree(p)
        used = np.zeros(len(p), bool)
        cxy, ctt = [], []
        for i in np.argsort(np.sum(p ** 2, 1)):
            if used[i]:
                continue
            nb = kt.query_ball_point(p[i], RC.CLUSTER_EPS)
            cxy.append(p[nb].mean(0))
            ctt.append(RC.circ_t(tt[nb]))
            used[nb] = True
        return np.array(cxy), np.array(ctt)

    par = (env.frame[idx] % 2).astype(int)
    a = cluster(par == 0)
    b = cluster(par == 1)
    # 额外返回 pt（窗口系逐帧航向）：闭环交棒时要把"k0 时刻的位姿"推进到交棒帧，
    # 靠的就是 path/pt 这段（含噪）里程计。见 tools/exp_closed_loop.py。
    return a, b, P[k0].copy(), path, pt


def held_frac(env, pos, pose):
    """留出集在给定位姿处的内点比例（最近地图墙角 ≤ GATE）。"""
    if len(pos) == 0:
        return np.nan, 0
    c_, s_ = np.cos(pose[2]), np.sin(pose[2])
    q = np.stack([pose[0] + c_ * pos[:, 0] - s_ * pos[:, 1],
                  pose[1] + s_ * pos[:, 0] + c_ * pos[:, 1]], 1)
    d, _ = env.map_tree.query(q, k=1)
    return float((d < RC.GATE).mean()), int((d < RC.GATE).sum())


def ladder_k1(env, k0, D, seed=None):
    """找出"盲走 D 米"对应的窗口末帧 k1；走不到 D 米返回 None。

    里程用**航位推算**（`Env.dead_reckon` 的路径弧长），不是真值弧长：
    真实系统里"我已经走了多远"只可能来自里程计。量级上二者只差里程计尺度误差
    （实测 0.1–0.3%），但口径上必须是前者，否则决策路径上又多一处真值泄漏。
    """
    path, _pt = env.dead_reckon(k0, len(env.P), seed)
    if len(path) < 2:
        return None
    c = np.cumsum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])))
    if c[-1] < D:
        return None
    return k0 + int(np.searchsorted(c, D)) + 1


def one_distance(env, k0, D, seed, lam=RC.LAM):
    """在一个盲跑距离上跑一遍：返回无真值信号 + 真值误差。"""
    k1 = ladder_k1(env, k0, D, seed)
    if k1 is None:
        return None
    (pos_a, t_a), (pos_b, t_b), truth, path, _pt = window_split(env, k0, k1, seed)
    if len(pos_a) < 4 or len(pos_b) < 2:
        return None
    yaws, S = NB.coarse_nb(env, pos_a, path=path)
    hyps, _p, d_top = RC.rerank(env, yaws, S.astype(np.float64), pos_a, t_a, lam=lam)
    if d_top is None:
        return None
    # 歧义度：top1 与"离 top1 > 8 m 的最佳假设"的 (S+λ·dir) 差
    best = d_top[3] + lam * d_top[4]
    others = [h[3] + lam * h[4] for h in hyps
              if np.hypot(h[0] - d_top[0], h[1] - d_top[1]) > 8.0]
    margin = best - (max(others) if others else 0.0)
    fh, nh = held_frac(env, pos_b, (d_top[0], d_top[1], d_top[2]))
    fs, ns = held_frac(env, pos_a, (d_top[0], d_top[1], d_top[2]))
    err = float(np.hypot(d_top[0] - truth[0], d_top[1] - truth[1]))
    return {"D": D, "k0": k0, "seed": seed, "err": err, "held": fh, "held_n": nh,
            "solve": fs, "solve_n": ns, "margin": float(margin),
            "margin_n": float(margin) / max(len(pos_a), 1),
            "margin_s": float(margin) / max(best, 1e-9), "s_top": float(d_top[3]),
            "n": len(pos_a), "frames": k1 - k0,
            "drive": float(c[k1 - k0 - 2])}


def auc(score, label):
    """简单 AUC（label=True 为正类）。"""
    s = np.asarray(score, float)
    y = np.asarray(label, bool)
    if y.all() or (~y).all():
        return float("nan")
    order = np.argsort(s)
    r = np.empty(len(s), float)
    r[order] = np.arange(1, len(s) + 1)
    n1 = int(y.sum())
    n0 = int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main(argv=None):
    ap = argparse.ArgumentParser(description="盲跑自评估与提前停止实验")
    ap.add_argument("--seq", default="00")
    ap.add_argument("--ladder", default="30,45,60,90,120,150,200,250")
    ap.add_argument("--step", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--corners", default=None)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args(argv)
    if args.threads:
        NB.set_num_threads(args.threads)
    env = RC.Env(args.seq, verbose=True, corners=args.corners)
    ladder = [float(x) for x in args.ladder.split(",")]
    N = len(env.P)
    grid = list(range(0, max(1, N - 220), args.step))
    rows = []
    t0 = time.time()
    for k0 in grid:
        for seed in range(1, args.seeds + 1):
            for D in ladder:
                r = one_distance(env, k0, D, seed)
                if r is not None:
                    rows.append(r)
        print("  ... k0=%-5d 已 %d 档 | %.0fs" % (k0, len(rows), time.time() - t0), flush=True)
    print("\n总档数 %d（%.0fs）" % (len(rows), time.time() - t0))
    out = os.path.join(ROOT, "data", "kitti", "confident_stop_%s.npz" % args.seq)
    np.savez(out, **{k: np.array([r[k] for r in rows], float) for k in rows[0]})
    print("[save] %s" % out)

    # ---- 1) 理论最短盲跑距离：每个事件第一次 err≤2 m 的 D ----
    print("\n=== 各盲跑距离上「已经能定住」（err≤2 m）的比例 = 理论最短距离分布 ===")
    print("（注意：本实验为留出法交叉验证，**只用偶数帧观测**解位姿，样本量约为全量的一半）")
    print("%-8s %6s %8s %8s %10s" % ("D(m)", "档数", "err≤2m", "err≤5m", "err中位"))
    for D in ladder:
        sub = [r for r in rows if r["D"] == D]
        if not sub:
            continue
        e = np.array([r["err"] for r in sub])
        print("%-8.0f %6d %7.1f%% %7.1f%% %10.2f"
              % (D, len(sub), 100 * (e <= 2).mean(), 100 * (e <= 5).mean(), np.median(e)))

    # ---- 2) 信号能否区分"这一档可解/不可解" ----
    lab = np.array([r["err"] <= 2 for r in rows])
    print("\n=== 自评估信号的判别力（正类 = 该档 err≤2 m，占比 %.1f%%）===" % (100 * lab.mean()))
    for name in ("held", "solve", "margin", "margin_n", "margin_s"):
        s = np.array([r[name] for r in rows])
        print("  %-9s AUC = %.3f | 可解中位 %8.3f / 不可解中位 %8.3f"
              % (name, auc(s, lab), np.median(s[lab]) if lab.any() else np.nan,
                 np.median(s[~lab]) if (~lab).any() else np.nan))

    # ---- 3) 提前停止规则：第一个信号达标的 D ----
    print("\n=== 提前停止规则（信号首次达标即停；上界 %.0f m）===" % ladder[-1])
    for name, thrs in (("held", (0.5, 0.7, 0.8)),
                       ("margin", (1.0, 2.0, 3.0, 4.0)),
                       ("margin_n", (0.05, 0.1, 0.15, 0.2, 0.3)),
                       ("margin_s", (0.02, 0.05, 0.1, 0.15))):
        print("  -- 信号 %s --" % name)
        print("     %-6s %8s %10s %10s %12s %12s"
              % ("阈值", "停住比例", "停住且对", "停住但错", "停止D中位", "多走距离中位"))
        for th in thrs:
            stops = []
            for k0 in grid:
                for seed in range(1, args.seeds + 1):
                    seq = [r for r in rows if r["k0"] == k0 and r["seed"] == seed]
                    if not seq:
                        continue
                    seq.sort(key=lambda r: r["D"])
                    hit = None
                    for r in seq:
                        if r[name] >= th:
                            hit = r
                            break
                    dstar = next((r["D"] for r in seq if r["err"] <= 2), None)
                    if hit is not None:
                        stops.append((hit, dstar))
                    elif dstar is not None:
                        stops.append((None, dstar))
            if not stops:
                continue
            n_ev = len(stops)
            n_stop = sum(1 for h, _ in stops if h is not None)
            ok = sum(1 for h, _ in stops if h is not None and h["err"] <= 2)
            bad = n_stop - ok
            ds = [h["D"] for h, _ in stops if h is not None]
            extra = [h["D"] - d for h, d in stops if h is not None and d is not None]
            print("     %-6.2f %7.0f%% %9.0f%% %9.0f%% %12s %12s"
                  % (th, 100 * n_stop / n_ev, 100 * ok / n_ev, 100 * bad / n_ev,
                     ("%.0f m" % np.median(ds)) if ds else "-",
                     ("%+.0f m" % np.median(extra)) if extra else "-"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
