# -*- coding: utf-8 -*-
"""anytime_eval.py —— 在线选择性重定位的统一评测（pilot）

数据：`data/kitti/selfcheck2_<seq>.npz`（逐档 `D, margin_n, agree_t, err`）。
本脚本把"何时停"当作一等公民，比较：

* Fixed-D（必答）：走到 D0 就交答案；
* End-only：走满 250 m 才交；
* 只用歧义度 `margin_n ≥ m`；
* 只用时序一致性 `agree_t ≤ t`；
* 双信号 `agree_t ≤ t 且 margin_n ≥ m`（本文规则）；
* Oracle earliest-correct（只作下界）。

并给出双信号规则的**风险–覆盖率曲线**与 LOSO 阈值校准骨架。

⚠️ 这是 pilot：selfcheck2 只有 148 个事件、6 个档位。正式版需要在 729 事件
（`exp_closed_loop --all-anchors`）上补记逐档 `margin_n/agree_t`。

用法：
    python tools/anytime_eval.py
    python tools/anytime_eval.py --md-out data/kitti/anytime_pilot.md
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DK = os.path.join(ROOT, "data", "kitti")
SEQS = ["00", "05", "06", "07", "09", "10"]


def load(seq):
    p = os.path.join(DK, "selfcheck2_%s.npz" % seq)
    if not os.path.exists(p):
        return None
    z = np.load(p)
    ev = defaultdict(list)
    for i in range(len(z["D"])):
        key = (int(z["k0"][i]), int(z["seed"][i]))
        ev[key].append(dict(D=float(z["D"][i]), err=float(z["err"][i]),
                            margin=float(z["margin_n"][i]),
                            agree=float(z["agree_t"][i])))
    for k in ev:
        ev[k].sort(key=lambda r: r["D"])
    return ev


def _num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_rung_glob(pattern):
    """读 exp_rung_scan.py 产出的长表（可多个文件），返回 {seq: {key: rungs}}。"""
    import glob as _glob
    EV = defaultdict(dict)
    for p in sorted(_glob.glob(pattern)):
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                s = r["seq"]
                key = (int(float(r["k0"])), int(float(r["seed"])))
                rec = dict(D=float(r["D"]), err=_num(r.get("err_lock")),
                           margin=_num(r.get("margin_n")),
                           agree=_num(r.get("agree_t")))
                # 同一 (seq,k0,seed,D) 的重复行：后写覆盖
                EV[s].setdefault(key, {})[rec["D"]] = rec
    out = {}
    for s, ev in EV.items():
        out[s] = {}
        for key, byd in ev.items():
            out[s][key] = [byd[d] for d in sorted(byd)]
    return out


def simulate(ev, rule, forced=False):
    """rule(rung) -> bool；首次触发即停。

    `forced=True`：必答策略（Fixed-D / end-only），没触发就用最后一档作答；
    `forced=False`：可弃权策略，没触发就报"未表态"。
    """
    out = []
    for key, rungs in ev.items():
        k0, seed = key[-2], key[-1]
        stop = None
        for r in rungs:
            if rule(r):
                stop = r
                break
        if stop is None and forced:
            stop = rungs[-1]
        if stop is None:
            out.append(dict(k0=k0, seed=seed, declared=0, D=rungs[-1]["D"],
                            err=np.nan, dstar=min([r["D"] for r in rungs
                                                   if r["err"] <= 2.0], default=np.nan)))
        else:
            dstar = min([r["D"] for r in rungs if r["err"] <= 2.0], default=np.nan)
            out.append(dict(k0=k0, seed=seed, declared=1, D=stop["D"],
                            err=stop["err"], dstar=dstar))
    return out


def summarize(rows):
    if not rows:
        return None
    d = np.array([r["declared"] for r in rows], bool)
    e = np.array([r["err"] for r in rows], float)
    D = np.array([r["D"] for r in rows], float)
    ok = d & (e <= 2.0)
    dec = d.sum()
    return dict(n=len(rows), declared=100 * d.mean(),
                correct=100 * ok.mean(),
                false=100 * (d & ~ok).mean(),
                abst=100 * (~d).mean(),
                risk=100 * (d & ~ok).sum() / dec if dec else np.nan,
                Dmed=np.median(D[d]) if d.any() else np.nan)


def rule_fixed(D0):
    return lambda r: r["D"] >= D0 - 1e-9


def rule_margin(m):
    return lambda r: r["margin"] >= m


def rule_agree(t):
    return lambda r: r["agree"] <= t


def rule_both(t, m):
    return lambda r: (r["agree"] <= t) and (r["margin"] >= m)


def rule_end(_r):
    return True


def rule_oracle(r):
    return r["err"] <= 2.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--md-out", default=os.path.join(DK, "anytime_pilot.md"))
    ap.add_argument("--rung-glob", default=None,
                    help="用 exp_rung_scan.py 的长表（如 'data/kitti/rung_scan_*.csv'）代替 selfcheck2")
    ap.add_argument("--only-events", default=None,
                    help="只保留某个 CSV 里出现的 (seq,k0,seed)，用于与统一对比表严格配对")
    ap.add_argument("--fig-out", default=None,
                    help="风险–覆盖率图的输出前缀（默认 figs/anytime_84_fullrung）")
    a = ap.parse_args(argv)

    if a.rung_glob:
        EV = load_rung_glob(a.rung_glob)
        src = "`exp_rung_scan.py` 全档扫描（%s）" % a.rung_glob
    else:
        EV = {}
        for s in SEQS:
            ev = load(s)
            if ev is not None:
                EV[s] = ev
        src = "`selfcheck2_<seq>.npz`"
    if a.only_events:
        ref = set()
        with open(a.only_events, encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                ref.add((r["seq"], int(float(r["k0"])), int(float(r["seed"]))))
        EV = {s: {(k0, sd): v for (k0, sd), v in ev.items()
                  if (s, k0, sd) in ref} for s, ev in EV.items()}
    all_ev = {(s, k0, seed): v for s in EV for (k0, seed), v in EV[s].items()}

    L = ["# 在线选择性重定位评测（%d 事件）" % len(all_ev), "",
         "数据：%s；判据 `err ≤ 2 m`。" % src, "",
         "## 停止策略对比（全部序列合并）", "",
         "| 策略 | n | 判定率 | 正确率 | 误锁率 | 弃权率 | 条件风险 | 中位盲走 |",
         "|---|---|---|---|---|---|---|---|"]
    policies = [
        ("Fixed 30", rule_fixed(30), True), ("Fixed 60", rule_fixed(60), True),
        ("Fixed 90", rule_fixed(90), True), ("Fixed 150", rule_fixed(150), True),
        ("Fixed 250 / end-only", lambda r: False, True),
        ("margin only (0.03)", rule_margin(0.03), False),
        ("agree only (6 m)", rule_agree(6.0), False),
        ("**both (6 m, 0.03)**", rule_both(6.0, 0.03), False),
        ("Oracle earliest-correct", rule_oracle, False),
    ]
    for name, rule, forced in policies:
        s = summarize(simulate(all_ev, rule, forced=forced))
        if s is None:
            continue
        L.append("| %s | %d | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.0f m |"
                 % (name, s["n"], s["declared"], s["correct"], s["false"],
                    s["abst"], s["risk"], s["Dmed"]))
    L.append("")
    L.append("> `Oracle` 用真值挑选最早可解档，只作可达性下界，不参加排名。")
    L.append("")

    # 风险–覆盖率（双信号规则）
    L.append("## 双信号规则：风险–覆盖率")
    L.append("")
    L.append("| agree_t ≤ | margin_n ≥ | 覆盖率 | 条件风险 | 正确率 | 误锁率 |")
    L.append("|---|---|---|---|---|---|")
    pts = []
    for t in (3, 4, 5, 6, 8, 10, 15):
        for m in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20):
            s = summarize(simulate(all_ev, rule_both(t, m)))
            if s is None or s["declared"] == 0:
                continue
            pts.append((s["declared"], s["risk"], t, m, s["correct"], s["false"]))
    for cov, risk, t, m, cor, fal in sorted(pts, key=lambda x: -x[0])[:20]:
        L.append("| %.0f | %.2f | %.1f%% | %.1f%% | %.1f%% | %.1f%% |"
                 % (t, m, cov, risk, cor, fal))
    L.append("")

    # LOSO 校准骨架
    L.append("## LOSO 阈值校准（骨架）")
    L.append("")
    L.append("对每条留出序列，用其余 5 条在网格上选“风险 ≤ 目标且覆盖率最高”的阈值，"
             "再应用到留出序列。%d 事件下每折的校准集很小，数字只作流程验证。" % len(all_ev))
    L.append("")
    grid = [(t, m) for t in (3, 4, 5, 6, 8, 10, 15)
            for m in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20)]
    L.append("| 风险目标 | 覆盖率 | 实测风险 | 正确率 | 中位盲走 |")
    L.append("|---|---|---|---|---|")
    for target in (10, 20, 30):
        outs = []
        for held in EV:
            cal = {k: v for s in EV if s != held for k, v in EV[s].items()}
            best = None
            for t, m in grid:
                s = summarize(simulate(cal, rule_both(t, m)))
                if s is None or s["declared"] == 0:
                    continue
                if s["risk"] <= target:
                    if best is None or s["declared"] > best[0]:
                        best = (s["declared"], t, m)
            if best is None:
                t, m = 6.0, 0.03
            else:
                _, t, m = best
            outs += simulate(EV[held], rule_both(t, m))
        s = summarize(outs)
        L.append("| %d%% | %.1f%% | %.1f%% | %.1f%% | %.0f m |"
                 % (target, s["declared"], s["risk"], s["correct"], s["Dmed"]))
    L.append("")

    txt = "\n".join(L) + "\n"
    open(a.md_out, "w", encoding="utf-8").write(txt)
    print(txt)
    print("wrote", a.md_out)

    # 风险–覆盖率图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cur = summarize(simulate(all_ev, rule_both(6.0, 0.03)))
    fig, ax = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)
    # 只画风险–覆盖率前沿（去掉被支配点）
    front, best_risk = [], float("inf")
    for p in sorted(pts, key=lambda x: -x[0]):
        if p[1] <= best_risk + 1e-9:
            front.append(p); best_risk = p[1]
    xs = [p[1] for p in front]
    ys = [p[0] for p in front]
    cs = [p[2] for p in front]
    ax.plot(xs, ys, color="#2b6f9e", lw=1.4, zorder=2)
    sc = ax.scatter(xs, ys, c=cs, cmap="viridis_r", s=22, vmin=3, vmax=15,
                    edgecolors="white", linewidths=0.4, zorder=3)
    ax.scatter([cur["risk"]], [cur["declared"]], marker="*", s=150,
               color="#b2182b", zorder=5)
    ax.annotate("current rule\n(6 m, 0.03)", (cur["risk"], cur["declared"]),
                xytext=(8, -18), textcoords="offset points", fontsize=6,
                color="#b2182b")
    ax.set_xlabel("conditional risk among declarations (%)", fontsize=8)
    ax.set_ylabel("coverage (%)", fontsize=8)
    ax.set_xlim(0, max(40, max(xs) + 5)); ax.set_ylim(0, 100)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.tick_params(labelsize=7)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("agree_t threshold (m)", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    out = a.fig_out or os.path.join(ROOT, "figs", "anytime_84_fullrung")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out + "." + ext, dpi=330, bbox_inches="tight")
    print("wrote", out + ".png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
