# -*- coding: utf-8 -*-
"""adaptive_rule.py —— 自停判据的阈值敏感性 / 精准率–覆盖率 / 自适应规则（P2 + 方法侧第二步）

数据
----
`data/kitti/selfcheck2_<seq>.npz`（`tools/exp_selfcheck2.py` 产物），逐档记录：
`D, k0, seed, err, margin, margin_n, agree, agree_yaw, agree_t, n, frames, drive`。
每个 (k0, seed) 是一条**递增档位的序列**，判据在某一档首次成立即"停"。

为什么必须分训练/验证
----------------------
当前判据 `agree_t ≤ 6 m 且 margin_n ≥ 0.03` 是在**同一批序列**上选出来的（§16.12），
审稿人会问"是不是调出来的"。因此本脚本：
  · **训练集 = seq00 / 05 / 07**（在这里搜索规则与阈值）；
  · **验证集 = seq06 / 09 / 10**（只报结果，不参与选择）。
并在输出里明确标注哪些行是"训练集搜索得到的"，避免把验证集当调参依据。

规则族
------
* `R0` 现用：`agree_t ≤ τ0` 且 `margin_n ≥ m0`
* `R1` 两段式（按盲走距离分段）：`D ≤ D0` 时用较严的 `(τ1, m1)`，`D > D0` 时用 `(τ0, m0)`
  —— 动机：短窗口的位姿更不可信，需要更强证据；长窗口反而容易过严导致多走冤枉路
* `R2` 只用歧义度：`margin_n ≥ m`
* `R3` 只用一致性：`agree_t ≤ τ`
* `R4` 归一化置信度：`margin_n / max(agree_t, c0) ≥ s`

评价量：`Recall`（判定且 ≤2 m）、`误定位`（判定但 >2 m）、`弃权`（到上界未触发）、
`停止距离中位/均值`、以及相对"该事件最早可解档位"的**多走距离**（浪费）。

用法：
    python tools/adaptive_rule.py                 # 现用规则 + 阈值敏感性 + 规则族对比
    python tools/adaptive_rule.py --search        # 在训练集上网格搜索 R1，再报验证集
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DK = os.path.join(ROOT, "data", "kitti")
TRAIN = ["00", "05", "07"]
VAL = ["06", "09", "10"]
SEQ_ALL = TRAIN + VAL


def load(seq):
    p = os.path.join(DK, "selfcheck2_%s.npz" % seq)
    if not os.path.exists(p):
        return None
    z = np.load(p)
    d = {k: z[k] for k in z.files}
    # 按 (k0, seed) 聚合，按 D 升序
    ev = {}
    for i in range(len(d["D"])):
        key = (int(d["k0"][i]), int(d["seed"][i]))
        ev.setdefault(key, []).append({k: float(d[k][i]) for k in d})
    for k in ev:
        ev[k].sort(key=lambda r: r["D"])
    return ev


def simulate(ev, rule):
    """按档位递增走，首次触发即停。返回逐事件结果列表。"""
    out = []
    for key, rungs in ev.items():
        stop = None
        for r in rungs:
            if rule(r):
                stop = r
                break
        if stop is None:
            r = rungs[-1]
            out.append({"seq": None, "k0": key[0], "seed": key[1], "declared": 0.0,
                        "err": r["err"], "D": r["D"], "drive": r["drive"],
                        "dstar": min([x["D"] for x in rungs if x["err"] <= 2.0], default=np.nan)})
        else:
            dstar = min([x["D"] for x in rungs if x["err"] <= 2.0], default=np.nan)
            out.append({"seq": None, "k0": key[0], "seed": key[1], "declared": 1.0,
                        "err": stop["err"], "D": stop["D"], "drive": stop["drive"],
                        "dstar": dstar})
    return out


def summarize(rows, label):
    R = rows
    if not R:
        return None
    d = np.array([r["declared"] for r in R]) > 0.5
    e = np.array([r["err"] for r in R])
    D = np.array([r["D"] for r in R])
    dstar = np.array([r["dstar"] for r in R])
    ok = d & (e <= 2.0)
    excess = np.array([D[i] - dstar[i] for i in range(len(R))
                       if d[i] and np.isfinite(dstar[i])])
    return dict(label=label, n=len(R), recall=100 * ok.mean(),
                false=100 * (d & ~ok).mean(), abst=100 * (1 - d.mean()),
                Dmed=np.median(D[d]) if d.any() else float("nan"),
                Dmean=D[d].mean() if d.any() else float("nan"),
                waste=np.median(excess) if len(excess) else float("nan"),
                waste_m=excess.mean() if len(excess) else float("nan"))


def line(s):
    if s is None:
        return "（无数据）"
    return ("%-34s n=%3d  Recall %5.1f%%  误定位 %5.1f%%  弃权 %5.1f%%  "
            "停止中位 %5.0f m / 均值 %5.0f m  多走中位 %+5.0f m"
            % (s["label"], s["n"], s["recall"], s["false"], s["abst"],
               s["Dmed"], s["Dmean"], s["waste"]))


R0 = lambda r, t0=6.0, m0=0.03: (r["agree_t"] <= t0) and (r["margin_n"] >= m0)
R2 = lambda r, m=0.03: r["margin_n"] >= m
R3 = lambda r, t=6.0: r["agree_t"] <= t


def R1(D0, t1, m1, t0, m0):
    def f(r):
        if r["D"] <= D0:
            return (r["agree_t"] <= t1) and (r["margin_n"] >= m1)
        return (r["agree_t"] <= t0) and (r["margin_n"] >= m0)
    return f


def R4(c0, s):
    return lambda r: r["margin_n"] / max(r["agree_t"], c0) >= s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true", help="在训练集上网格搜索两段式规则")
    a = ap.parse_args()
    EV = {}
    for s in SEQ_ALL:
        ev = load(s)
        if ev is not None:
            EV[s] = ev
    if not EV:
        print("没有 selfcheck2_*.npz，先跑 tools/exp_selfcheck2.py")
        return 1
    print("已加载序列：%s" % " ".join(sorted(EV)))
    tr = {s: EV[s] for s in TRAIN if s in EV}
    va = {s: EV[s] for s in VAL if s in EV}

    def evalset(dct, rule, label):
        rows = []
        for s, ev in dct.items():
            rr = simulate(ev, rule)
            for r in rr:
                r["seq"] = s
            rows += rr
        return summarize(rows, label)

    print("\n=== 现用规则 R0（agree_t ≤ 6 m 且 margin_n ≥ 0.03；train/val 分开报）===")
    print(line(evalset(tr, R0, "R0 现用 @训练 00/05/07")))
    print(line(evalset(va, R0, "R0 现用 @验证 06/09/10")))
    if tr and va:
        print(line(evalset({**tr, **va}, R0, "R0 现用 @全部")))

    print("\n=== 阈值敏感性（只改阈值，不改结构）===")
    for t0 in (3.0, 4.0, 6.0, 8.0, 10.0):
        print("  agree_t≤%.0f：" % t0)
        print("    " + line(evalset(tr, lambda r: R0(r, t0), "  train")))
        print("    " + line(evalset(va, lambda r: R0(r, t0), "  val")))
    for m0 in (0.01, 0.02, 0.03, 0.05, 0.08):
        print("  margin_n≥%.2f：" % m0)
        print("    " + line(evalset(tr, lambda r: R0(r, 6.0, m0), "  train")))
        print("    " + line(evalset(va, lambda r: R0(r, 6.0, m0), "  val")))

    print("\n=== 只用单一信号 ===")
    print(line(evalset(tr, R2, "R2 只用 margin_n≥0.03 @train")))
    print(line(evalset(va, R2, "R2 只用 margin_n≥0.03 @val")))
    print(line(evalset(tr, R3, "R3 只用 agree_t≤6 @train")))
    print(line(evalset(va, R3, "R3 只用 agree_t≤6 @val")))

    if a.search:
        print("\n=== 两段式 R1 网格搜索（**只在训练集上选**）===")
        best = None
        for D0 in (45, 60, 90):
            for t1 in (2.0, 3.0, 4.0, 6.0):
                for m1 in (0.02, 0.03, 0.05, 0.08):
                    s = evalset(tr, R1(D0, t1, m1, 6.0, 0.03), " ")
                    if s is None:
                        continue
                    if s["false"] > 20.0 + 1e-9:      # 约束：误定位不超过 20%
                        continue
                    key = (s["recall"], -s["Dmean"])
                    if best is None or key > best[0]:
                        best = (key, (D0, t1, m1), s)
        if best is None:
            print("  训练集上没有满足「误定位≤20%」的配置")
        else:
            (D0, t1, m1), s = best[1], best[2]
            print("  训练集最优：D0=%.0f m 时 (agree_t≤%.0f, margin_n≥%.2f)，否则 (≤6, ≥0.03)"
                  % (D0, t1, m1))
            print("  " + line(s))
            print(line(evalset(va, R1(D0, t1, m1, 6.0, 0.03), "  → 同规则 @验证集")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
