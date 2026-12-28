"""汇总闭环实验：仿真里程计 vs 真实里程计（OXTS）对照表。

用法：
    python tools/summarize_closed_loop.py               # 全部已有 CSV
    python tools/summarize_closed_loop.py --csv a.csv b.csv

口径说明（与 EXPERIMENTS.md §17.2 一致，避免误读）：
  * 「交棒且≤2 m」/「误锁」只在**声明已定位**的事件里算；
    「弃权」是自适应策略的正确行为，不能算成锁定失败。
  * 追踪指标分两组报：**正确声明**子集（论文主指标）与**误锁**子集（灾难指标）。
    两组的追踪时间段不同，不能互相横比，只能与同一 run 的「真值初始化」比。
  * 真值初始化（ori_*）是同一批事件、同一段追踪区间上的上限。
"""
import os
import sys
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from exp_closed_loop import COLS  # noqa: E402
from exp_selfcheck2 import load_ckpt  # noqa: E402

DATA = os.path.join(ROOT, "data", "kitti")


def summarize(path):
    rows = load_ckpt(path, COLS)
    if not rows:
        return None
    A = {k: np.array([r[k] for r in rows]) for k in COLS}
    n = len(rows)
    decl = A["declared"] > 0.5
    good = decl & (A["err_lock"] <= 2.0)
    bad = decl & (A["err_lock"] > 2.0)
    out = {
        "n": n,
        "decl_pct": 100 * decl.mean(),
        "good_pct": 100 * good.mean(),
        "bad_pct": 100 * bad.mean(),
        "abst_pct": 100 * (1 - decl.mean()),
        "stop_med": np.median(A["D_stop"][decl]) if decl.any() else float("nan"),
        "stop_p25": np.percentile(A["D_stop"][decl], 25) if decl.any() else float("nan"),
        "stop_p75": np.percentile(A["D_stop"][decl], 75) if decl.any() else float("nan"),
    }
    # 声明者内部：正确率（= precision），论文口径的成功率
    out["prec"] = 100 * good.sum() / max(decl.sum(), 1)
    for tag, m in (("good", good), ("bad", bad), ("all", np.ones(n, bool))):
        if m.sum():
            out["lock_%s" % tag] = np.median(A["err_lock"][m])
            out["hand_%s" % tag] = np.median(A["err_hand"][m])
            out["trmean_%s" % tag] = A["tr_mean"][m].mean()
            out["trR2_%s" % tag] = A["tr_R2"][m].mean()
            out["trlost_%s" % tag] = A["tr_lost"][m].mean()
        else:
            for k in ("lock", "hand", "trmean", "trR2", "trlost"):
                out["%s_%s" % (k, tag)] = float("nan")
    out["ori_trmean"] = A["ori_mean"].mean()
    out["ori_R2"] = A["ori_R2"].mean()
    out["ori_lost"] = A["ori_lost"].mean()
    # 误锁能否被滤波救回
    if bad.sum():
        out["rec_pct"] = 100 * (A["tr_last10"][bad] <= 2.0).mean()
    else:
        out["rec_pct"] = float("nan")
    return out


HEAD = ("序列", "odo", "事件", "声明%", "正确%", "误锁%", "弃权%", "停止中位",
        "锁定err*", "交棒err*", "追踪mean*", "追踪Rt2*", "真值Rt2", "差pp", "误锁追踪Rt2",
        "误锁救回%")


def fmt(tag, s):
    if s is None:
        return None
    return ("%-5s %-5s %5d %6.0f %6.0f %6.0f %6.0f %8.0f %9.2f %9.2f %10.2f %9.1f %8.1f %+6.1f %11.1f %9.0f"
            % (tag[0], tag[1], s["n"], s["decl_pct"], s["good_pct"], s["bad_pct"], s["abst_pct"],
               s["stop_med"], s["lock_good"], s["hand_good"], s["trmean_good"], s["trR2_good"],
               s["ori_R2"], s["trR2_good"] - s["ori_R2"], s["trR2_bad"], s["rec_pct"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="*", default=None)
    a = ap.parse_args()

    if a.csv:
        jobs = []
        for p in a.csv:
            base = os.path.basename(p)
            parts = base.replace("closed_loop_", "").replace("_rows.csv", "").split("_")
            seq = parts[0]
            odo = "oxts" if "oxts" in parts else "sim"
            if "fixed150" in parts:
                odo += "/fix150"
            jobs.append(((seq, odo), p))
    else:
        jobs = []
        for seq in ("00", "05", "06", "07", "09", "10"):
            for odo, name in (("sim", "closed_loop_%s_rows.csv" % seq),
                              ("oxts", "closed_loop_%s_oxts_rows.csv" % seq),
                              ("oxts/fix150", "closed_loop_%s_oxts_fixed150_rows.csv" % seq),
                              ("sim/fix150", "closed_loop_%s_fixed150_rows.csv" % seq)):
                p = os.path.join(DATA, name)
                if os.path.exists(p):
                    jobs.append(((seq, odo), p))

    print("闭环汇总：列为「正确声明子集」（带 *）与「真值初始化上限」")
    print("  * 只统计声明已定位且锁定误差≤2 m 的事件；弃权不计入失败")
    print()
    print("%-5s %-5s %5s %6s %6s %6s %6s %8s %9s %9s %10s %9s %8s %6s %11s %9s" % HEAD)
    print("-" * 148)
    for tag, p in jobs:
        s = summarize(p)
        line = fmt(tag, s)
        if line:
            print(line)
    print("-" * 148)
    print("锁定err*/交棒err* = 正确声明子集的锁定/交棒位姿误差中位（m）")
    print("差pp = 追踪Rt2* − 真值Rt2（越接近 0 说明交棒初值与真值等价；负得多说明交棒拖累了滤波）")
    print("误锁追踪Rt2 = 误锁事件的追踪 Rt≤2 m（灾难指标）；误锁救回% = 误锁事件最后 10 帧回到 ≤2 m 的比例")


if __name__ == "__main__":
    main()
