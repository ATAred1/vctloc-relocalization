# -*- coding: utf-8 -*-
"""exp_selfcheck2.py —— 更强的"自知"信号：两折交叉验证 + 跨窗口时序一致性

背景（§16.11）
--------------
上一轮试过"留出集内点比例"，**完全没用**（AUC 0.481）：城市地图墙角很密，
错位姿也能把 ~70% 的观测落在某墙角 3 m 内，分数在真解/假解上同样饱和。
唯一可用的是**歧义度**（top1 与"离它 >8 m 的最佳假设"的分数差，AUC 0.73），
配合"首次达标即停"能把盲走中位压到 60–90 m 且命中率 84–86%，优于任何固定距离。

本轮补两个**结构更强**的信号（都是"两次独立解算是否互相印证"，而不是"看得见就以为对"）：

  ① `agree`（两折交叉验证）：把窗口观测按帧奇偶分成 A/B 两半，**各自独立解一次位姿**，
     比较两个解的平移差。真解应当两半都给到同一个地方；凑出来的假解不会。
  ② `agree_t`（跨窗口时序一致性）：对 [k0, k1] 与 [k0+Δ, k1+Δ] 两个窗口各解一次，
     用里程计把后者的解**回推到 k0 时刻**，比较两个解对"同一时刻位姿"的估计。

真正部署时用**全部观测**解位姿（`full`），两折/时序只用来产生信号；报告的精度是 full 的。

工程注意（吃过亏）
------------------
本脚本**逐档写 CSV checkpoint**，支持自动续跑（跳过已完成的 (k0, seed, D)）。
原因：之前两次长跑（seq00 全量、本实验第一版）都因为"只在最后落盘"而在被环境杀掉后
**丢掉全部计算**。现在随时可以中断/重跑；`--analyze-only` 还能只看已有的部分结果。

用法：
    python tools/exp_selfcheck2.py --seq 00                              # 跑（会自动续跑）
    python tools/exp_selfcheck2.py --seq 00 --analyze-only                # 只看已有结果
    python tools/exp_selfcheck2.py --seq 00 --k0-to 1500 --threads 8      # 只跑一段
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

import reloc_coldstart as RC            # noqa: E402
import numba_coarse as NB               # noqa: E402
from exp_confident_stop import window_split, auc, ladder_k1   # noqa: E402

COLS = ["D", "k0", "seed", "err", "margin", "margin_n", "agree", "agree_yaw",
        "agree_t", "n", "frames", "drive"]


# ------------------------------------------------------------------ 解算
def solve(env, pos, t, path, lam=RC.LAM, fine=True):
    """一次完整解算：Numba 粗搜 -> 方向指纹重排 -> （可选）细精修。返回 (位姿, 信号)。

    `fine=True` 时对 top-1 做 ±1.5 m / ±4° 的局部精修 —— 这是冷启动三件套的**第三件**
    （§16.4：seq00 D=200 由 67.2% → 86.2%）。闭环里原来漏了这一步，导致
    "≤2 m 判据"严重低估方法本身（seq00 同 8 个锚点 D=200：漏精修 50% vs 有精修 87.5%），
    而且大量 2–4 m 的"误定位"其实只是没抛光（它们在跟踪阶段都能被拉回来）。
    精修是**无真值**的局部爬山，不存在触发门限问题，因此这里无条件执行。
    """
    if len(pos) < 4:
        return None
    yaws, S = NB.coarse_nb(env, pos, path=path)
    hyps, _p, d_top = RC.rerank(env, yaws, S.astype(np.float64), pos, t, lam=lam)
    if d_top is None:
        return None
    best = d_top[3] + lam * d_top[4]
    others = [h[3] + lam * h[4] for h in hyps
              if np.hypot(h[0] - d_top[0], h[1] - d_top[1]) > 8.0]
    margin = best - (max(others) if others else 0.0)
    pose = (float(d_top[0]), float(d_top[1]), float(d_top[2]))
    if fine:
        fr = RC.fine_refine(env, pos, pose[0], pose[1], pose[2])
        pose = (float(fr[0]), float(fr[1]), float(fr[2]))
    return {"pose": pose, "margin": float(margin), "n": len(pos),
            "pose_coarse": (float(d_top[0]), float(d_top[1]), float(d_top[2]))}


def ang(d):
    return float(abs((d + np.pi) % (2 * np.pi) - np.pi))


def backmap(env, pose_b, k0, kb, seed=None):
    """把 kb 时刻的解算位姿回推到 k0 时刻（**用同一条里程计**，不用真值）。

    正确做法就是**世界系位移直接相减**：
        pose(k0) = pose(kb) − ΔP_world
        yaw(k0)  = yaw(kb)  − Δψ
    其中 (ΔP_world, Δψ) 由航位推算给出：先在 k0 车体系里积分出 (path[j], pt[j])，
    再按 Ψ_k0 = yaw_kb − pt[j] 转到世界系 —— ΔP_world = R(Ψ_k0)·path[j]。

    （曾经写成 `pose_b − R(dyaw)·rel`，其中 rel = R(θ_k0)ᵀ·ΔP —— 那等价于把 ΔP 转了
    (dyaw − θ_k0)，把 k0 的**绝对**航向卷了进来，导致"正确锁定"时该信号中位也有 ~15 m
    的假误差，把信号淹掉。2026-09-24 修正。）

    （2026-09-28 修正第二处：这里原来直接用真值 P 的差分，属于**决策路径上的真值泄漏** ——
    `agree_t` 是决定"要不要交棒"的信号，它不该知道真值。改为同一段里程计后，
    里程计完美时与老实现**逐位等价**（下面的 verify_odometry_free_loop.py 是这条的回归测试），
    里程计有噪时 `agree_t` 会多出一点真实不确定性，正是应该有的。）
    """
    # dead_reckon(k0, k1) 的第 j 项对应帧 k0+j，所以要把 kb 那一帧包含进来必须写到 kb+1
    path, pt = env.dead_reckon(k0, kb + 1, seed)
    j = kb - k0
    psi0 = float(pose_b[2]) - float(pt[j])
    c, s = np.cos(psi0), np.sin(psi0)
    dx = c * path[j, 0] - s * path[j, 1]
    dy = s * path[j, 0] + c * path[j, 1]
    return (float(pose_b[0] - dx), float(pose_b[1] - dy), psi0)


def one(env, k0, D, seed, delta, lam=RC.LAM, temporal=True):
    k1 = ladder_k1(env, k0, D, seed)
    if k1 is None:
        return None
    (pa, ta), (pb, tb), truth, path, _pt = window_split(env, k0, k1, seed)
    allpos = np.vstack([pa, pb]) if len(pb) else pa
    allt = np.concatenate([ta, tb]) if len(tb) else ta
    full = solve(env, allpos, allt, path, lam)
    A = solve(env, pa, ta, path, lam)
    B = solve(env, pb, tb, path, lam)
    if full is None or A is None or B is None:
        return None
    pose = full["pose"]
    err = float(np.hypot(pose[0] - truth[0], pose[1] - truth[1]))
    agree = float(np.hypot(A["pose"][0] - B["pose"][0], A["pose"][1] - B["pose"][1]))
    agree_yaw = np.degrees(ang(A["pose"][2] - B["pose"][2]))
    agree_t = np.nan
    if temporal:
        k0b, k1b = k0 + delta, k1 + delta
        if k1b < len(env.P):
            (pc, tc), _x, _tr, pathb, _pt2 = window_split(env, k0b, k1b, seed)
            C = solve(env, pc, tc, pathb, lam)
            if C is not None:
                back = backmap(env, C["pose"], k0, k0b, seed)
                agree_t = float(np.hypot(pose[0] - back[0], pose[1] - back[1]))
    return {"D": D, "k0": k0, "seed": seed, "err": err,
            "margin": full["margin"], "margin_n": full["margin"] / max(full["n"], 1),
            "agree": agree, "agree_yaw": agree_yaw, "agree_t": agree_t,
            "n": full["n"], "frames": k1 - k0,
            "drive": env.dr_distance(k0, k1, seed)}


# ------------------------------------------------------------------ checkpoint
def acquire_lock(path, stale_s=6 * 3600):
    """同一 checkpoint 只允许一个写者。

    为什么必须加锁（2026-09-28 真实事故）：表头守卫只能防"顺序"污染 —— 防不住**并发写**。
    当时一个被取消但仍在运行的旧进程与新进程同时 append 同一个 CSV，
    结果文件变成「一行旧口径数据 → 新表头 → 新口径行」，而旧进程随后又追加了 11 行旧口径，
    整张表 27 行里混了两种口径，且首行不是表头（`load_ckpt` 直接读空）。
    这类污染**不会报错**，只会让统计悄悄变得不可信。
    """
    lock = path + ".lock"
    if os.path.exists(lock):
        age = time.time() - os.path.getmtime(lock)
        if age < stale_s:
            raise SystemExit(
                "[ckpt] 已有写者：%s（%.0f 秒前创建）。\n"
                "       同一结果文件不允许并发写（会把两种口径的行混进同一张表）。\n"
                "       确认上一个进程已结束后，删除该 .lock 再重跑。"
                % (os.path.basename(lock), age))
        print("[ckpt] 发现过期锁（%.0f 小时），按陈旧处理" % (age / 3600))
    with open(lock, "w", encoding="utf-8") as f:
        f.write("%d\n" % os.getpid())
    return lock


def release_lock(lock):
    try:
        if lock and os.path.exists(lock):
            os.remove(lock)
    except OSError:
        pass


def ensure_ckpt(path, cols=None):
    """确保 checkpoint 文件存在且表头正确。

    为什么需要：逐行 append 的 checkpoint 有个隐蔽风险 —— 若文件被外部动过（移动/清空/被
    另一版本的程序写过），后续 append 会**悄悄把不同口径的行混进同一张表**；如果连表头都
    丢了，`load_ckpt` 会返回空、程序以为"从零开始"却又往旧文件后面追加。
    本函数：表头不匹配 → 把旧文件归档成 `.bad` 再新建，绝不混行。返回 True 表示需要写表头。
    """
    cols = COLS if cols is None else cols
    want = ",".join(cols)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return True
    with open(path, "r", encoding="utf-8") as f:
        first = f.readline().strip()
    if first == want:
        return False
    bad, i = path + ".bad", 0
    while os.path.exists(bad):
        i += 1
        bad = path + ".bad%d" % i
    os.replace(path, bad)
    print("[ckpt] 表头不匹配（可能是别的版本/口径写的），已归档为 %s，重新开始"
          % os.path.basename(bad))
    return True


def load_ckpt(path, cols=None):
    cols = COLS if cols is None else cols
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        head = f.readline().strip().split(",")
        if head != list(cols):
            return rows
        for line in f:                      # 被中断时最后一行可能残缺 → 跳过
            parts = line.strip().split(",")
            if len(parts) != len(head):
                continue
            try:
                rows.append({k: float(v) for k, v in zip(head, parts)})
            except ValueError:
                continue
    return rows


def append_row(path, row, write_header, cols=None):
    cols = COLS if cols is None else cols
    with open(path, "a", encoding="utf-8") as f:
        if write_header:
            f.write(",".join(cols) + "\n")
        f.write(",".join("%.6g" % row[k] for k in cols) + "\n")


# ------------------------------------------------------------------ 分析
def stop_table(rows, grid, seeds, rule, label):
    stops = []
    for k0 in grid:
        for seed in range(1, seeds + 1):
            seq = sorted([r for r in rows if r["k0"] == k0 and r["seed"] == seed],
                         key=lambda r: r["D"])
            if not seq:
                continue
            hit = next((r for r in seq if rule(r)), None)
            dstar = next((r["D"] for r in seq if r["err"] <= 2), None)
            stops.append((hit, dstar))
    n_ev = len(stops)
    if not n_ev:
        return
    n_stop = sum(1 for h, _ in stops if h is not None)
    ok = sum(1 for h, _ in stops if h is not None and h["err"] <= 2)
    ds = [h["D"] for h, _ in stops if h is not None]
    extra = [h["D"] - d for h, d in stops if h is not None and d is not None]
    print("     %-16s %7.0f%% %9.0f%% %9.0f%% %12s %12s"
          % (label, 100 * n_stop / n_ev, 100 * ok / n_ev, 100 * (n_stop - ok) / n_ev,
             ("%.0f m" % np.median(ds)) if ds else "-",
             ("%+.0f m" % np.median(extra)) if extra else "-"))


def analyze(rows, ladder, grid, seeds):
    if not rows:
        print("没有数据")
        return
    lab = np.array([r["err"] <= 2 for r in rows])
    print("\n=== 各距离上的可解比例（本次用**全部观测**解位姿）===")
    print("%-8s %6s %9s %9s %10s" % ("D(m)", "档数", "err≤2m", "err≤5m", "err中位"))
    for D in ladder:
        sub = [r for r in rows if r["D"] == D]
        if not sub:
            continue
        e = np.array([r["err"] for r in sub])
        print("%-8.0f %6d %8.1f%% %8.1f%% %10.2f"
              % (D, len(sub), 100 * (e <= 2).mean(), 100 * (e <= 5).mean(), np.median(e)))

    print("\n=== 信号判别力（正类 = 该档 err≤2 m，占比 %.1f%%）===" % (100 * lab.mean()))
    fin = np.array([np.isfinite(r["agree_t"]) for r in rows])
    sig = [("margin_n（上一轮最优）", np.array([r["margin_n"] for r in rows]), lab),
           ("-agree（两折一致性，取负）", -np.array([r["agree"] for r in rows]), lab),
           ("-|agree_yaw|（两折航向一致）", -np.abs([r["agree_yaw"] for r in rows]), lab),
           ("-agree_t（时序一致性，取负）",
            -np.array([r["agree_t"] for r in rows if np.isfinite(r["agree_t"])]), lab[fin])]
    for name, v, y in sig:
        if len(v) == 0 or not y.any() or not (~y).any():
            print("  %-30s 数据不足" % name)
            continue
        print("  %-30s AUC = %.3f | 可解中位 %9.3f / 不可解中位 %9.3f"
              % (name, auc(v, y), np.median(v[y]), np.median(v[~y])))

    print("\n=== 提前停止规则（对比：固定 D 的命中率见上表）===")
    print("     %-16s %8s %10s %10s %12s %12s"
          % ("规则", "停住比例", "停住且对", "停住但错", "停止D中位", "多走距离中位"))
    for th in (0.05, 0.08, 0.12):
        stop_table(rows, grid, seeds, lambda r, t=th: r["margin_n"] >= t, "margin_n>=%.2f" % th)
    for th in (1.0, 2.0, 3.0, 5.0):
        stop_table(rows, grid, seeds, lambda r, t=th: r["agree"] <= t, "agree<=%.1fm" % th)
    for th in (2.0, 4.0, 6.0, 10.0):
        stop_table(rows, grid, seeds,
                   lambda r, t=th: np.isfinite(r["agree_t"]) and r["agree_t"] <= t,
                   "agree_t<=%.1fm" % th)
    print("     -- 组合：歧义度 AND 两折一致 --")
    for t1, t2 in ((0.05, 3.0), (0.08, 3.0), (0.05, 2.0), (0.08, 2.0), (0.12, 2.0)):
        stop_table(rows, grid, seeds,
                   lambda r, a=t1, b=t2: (r["margin_n"] >= a) and (r["agree"] <= b),
                   "mn>=%.2f & ag<=%.1f" % (t1, t2))
    print("     -- 组合：歧义度 AND 时序一致（推荐方向）--")
    for t1, t2 in ((0.05, 6.0), (0.05, 4.0), (0.08, 6.0), (0.03, 6.0)):
        stop_table(rows, grid, seeds,
                   lambda r, a=t1, b=t2: (r["margin_n"] >= a) and np.isfinite(r["agree_t"])
                   and (r["agree_t"] <= b), "mn>=%.2f & at<=%.0f" % (t1, t2))


def main(argv=None):
    ap = argparse.ArgumentParser(description="两折交叉验证 + 时序一致性 作为自知信号")
    ap.add_argument("--seq", default="00")
    ap.add_argument("--ladder", default="30,45,60,90,150,250")
    ap.add_argument("--step", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--delta", type=int, default=20)
    ap.add_argument("--corners", default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--no-temporal", action="store_true", help="跳过后移窗口（省 1/4 时间）")
    ap.add_argument("--k0-from", type=int, default=0)
    ap.add_argument("--k0-to", type=int, default=0, help="0 = 到末尾")
    args = ap.parse_args(argv)
    ladder = [float(x) for x in args.ladder.split(",")]
    ckpt = args.ckpt or os.path.join(ROOT, "data", "kitti",
                                     "selfcheck2_%s_rows.csv" % args.seq)
    rows = [] if args.no_resume else load_ckpt(ckpt)
    if args.analyze_only:
        print("只分析已有结果：%s（%d 档）" % (ckpt, len(rows)))
        analyze(rows, ladder, sorted({int(r["k0"]) for r in rows}), args.seeds)
        return 0

    NB.set_num_threads(args.threads)
    env = RC.Env(args.seq, verbose=True, corners=args.corners)
    N = len(env.P)
    grid = [k for k in range(0, max(1, N - 220), args.step)
            if k >= args.k0_from and (not args.k0_to or k < args.k0_to)]
    done = {(int(r["k0"]), int(r["seed"]), int(r["D"])) for r in rows}
    print("[ckpt] %s：已有 %d 档；本次待跑 %d 个绑架点" % (ckpt, len(rows), len(grid)))
    if args.no_resume and os.path.exists(ckpt):
        os.remove(ckpt)
    write_header = not os.path.exists(ckpt)
    t0 = time.time()
    for k0 in grid:
        n_before = len(rows)
        for seed in range(1, args.seeds + 1):
            for D in ladder:
                if (k0, seed, int(D)) in done:
                    continue
                r = one(env, k0, D, seed, args.delta, temporal=not args.no_temporal)
                if r is None:
                    continue
                rows.append(r)
                append_row(ckpt, r, write_header)     # ← 逐档落盘
                write_header = False
        print("  ... k0=%-5d +%d 档（累计 %d）| %.0fs | 已落盘 %s"
              % (k0, len(rows) - n_before, len(rows), time.time() - t0,
                 os.path.basename(ckpt)), flush=True)

    out = os.path.join(ROOT, "data", "kitti", "selfcheck2_%s.npz" % args.seq)
    np.savez(out, **{k: np.array([r[k] for r in rows], float) for k in COLS})
    print("\n总档数 %d（%.0fs）-> %s / %s" % (len(rows), time.time() - t0, ckpt, out))
    analyze(rows, ladder, sorted({int(r["k0"]) for r in rows}), args.seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
