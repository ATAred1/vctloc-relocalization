# -*- coding: utf-8 -*-
"""fig_threshold_panels.py —— 每个误差阈值一个面板：同阈值直接比较

原 Fig. 4 把本文的 R@2 和 R@5 画在同一面板，原 Fig. 5 又把 2 m 与 5 m 的追赶距离
连成一条线，两种做法都在混合不同阈值。这里改成"一个阈值一个面板"：

(a)(b)(c) seq00（OPAL 的评测范围），1 / 5 / 10 m；
(d)(e)    六序列合并（Li 的评测范围），2 / 5 m。
每个面板只画该阈值下本文的召回曲线与该阈值下的单帧基线水平线，曲线用 PCHIP
单调插值穿过实测档位，圆点是实测值。右下角标出追上各基线的档位。
"""
from __future__ import annotations

import csv
import glob
import math
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DK = os.path.join(ROOT, "data", "kitti")

C_OURS = "#2b6f9e"
COL = {"rn": "#e6550d", "pre": "#fd8d3c", "gt": "#a63603",
       "li_gt": "#6a51a3", "li_pred": "#9e9ac8"}

OPAL = [("rn", "OPAL, RangeNet++", "-"),
        ("pre", "OPAL, pretrained", "--"),
        ("gt", "OPAL, GT semantics", ":")]
LI = [("li_gt", "Li et al., GT", "-"),
      ("li_pred", "Li et al., predicted", "--")]

# 各阈值下已发表的单帧数值
LEVELS = {
    ("opal", 1): [("rn", 18.92), ("pre", 21.82), ("gt", 25.37)],
    ("opal", 5): [("rn", 59.08), ("pre", 65.78), ("gt", 73.99)],
    ("opal", 10): [("rn", 60.30), ("pre", 66.40), ("gt", 74.68)],
    ("li", 2): [("li_gt", 29.3), ("li_pred", 18.9)],
    ("li", 5): [("li_gt", 40.0), ("li_pred", 27.5)],
}

NOTE = {
    ("opal", 1): "matched at $\\leq$20 m (all variants)",
    ("opal", 5): "matched at 50 (RN++) / 60 (pre) / 75 (GT) m",
    ("opal", 10): "matched at 50 (RN++) / 60 (pre) / 75 (GT) m",
    ("li", 2): "matched at 30 (GT) / $\\leq$20 (pred) m",
    ("li", 5): "matched at 40 (GT) / 30 (pred) m",
}


def _fixed694():
    """图 5(d)(e) 的 694 个固定距离事件（685 报告事件 + 9 个额外锚点）。"""
    p = os.path.join(DK, "fixed694_events.csv")
    if not os.path.exists(p):
        return None
    return {(str(r["seq"]).zfill(2), int(float(r["k0"])), int(float(r["seed"])))
            for r in csv.DictReader(open(p))}


def _val44():
    """参与阈值选择的 44 个验证事件：与正文的 685 口径一致，从图里剔除。"""
    p = os.path.join(DK, "val44_events.csv")
    if not os.path.exists(p):
        return set()
    return {(str(r["seq"]).zfill(2), int(float(r["k0"])), int(float(r["seed"])))
            for r in csv.DictReader(open(p))}


FIXED694 = _fixed694()
V44 = _val44()


def load(seq=None):
    rows = []
    for f in sorted(glob.glob(os.path.join(DK, "rung_scan729_*.csv"))):
        rows += list(csv.DictReader(open(f, encoding="utf-8-sig")))
    if FIXED694 is not None:
        rows = [r for r in rows
                if (r["seq"], int(float(r["k0"])), int(float(r["seed"]))) in FIXED694]
    else:
        rows = [r for r in rows
                if (r["seq"], int(float(r["k0"])), int(float(r["seed"]))) not in V44]
    if seq is not None:
        rows = [r for r in rows if r["seq"] == seq]
    by = {}
    for r in rows:
        d = float(r["D"])
        s = r["err_lock"].strip()
        e = float(s) if s else float("nan")
        by.setdefault(d, []).append((e, int(r["valid"])))
    D = np.array(sorted(by), float)
    return D, by


def recall(by, D, tau):
    out = []
    for d in D:
        v = by[float(d)]
        n = len(v)
        c = sum(1 for e, ok in v if ok and math.isfinite(e) and e <= tau)
        out.append(100.0 * c / n)
    return np.array(out)


def cross(D, y, level):
    for i in range(len(y)):
        if y[i] >= level:
            return D[i]
    return np.nan


def main():
    D0, by0 = load("00")
    DP, byP = load(None)

    panels = [
        ("(a) seq00, $\\tau=1$ m", D0, by0, 1, "opal"),
        ("(b) seq00, $\\tau=5$ m", D0, by0, 5, "opal"),
        ("(c) seq00, $\\tau=10$ m", D0, by0, 10, "opal"),
        ("(d) 6 sequences, $\\tau=2$ m", DP, byP, 2, "li"),
        ("(e) 6 sequences, $\\tau=5$ m", DP, byP, 5, "li"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.15), constrained_layout=True)
    axes = axes.ravel()

    for ax, (title, D, by, tau, fam) in zip(axes, panels):
        y = recall(by, D, tau)
        f = PchipInterpolator(D, y)
        xs = np.linspace(D.min(), D.max(), 300)

        ax.plot(xs, f(xs), color=C_OURS, lw=1.9, zorder=4,
                label="Ours")
        ax.plot(D, y, "o", ms=2.4, mfc="white", mec=C_OURS, mew=0.9,
                zorder=5)

        for key, val in LEVELS[(fam, tau)]:
            ls = dict((k, s) for k, _l, s in OPAL + LI)[key]
            lab = dict((k, l) for k, l, _s in OPAL + LI)[key]
            ax.axhline(val, color=COL[key], ls=ls, lw=1.0, zorder=2,
                       label=lab)

        ax.text(252, 7, NOTE[(fam, tau)], ha="right", va="bottom",
                fontsize=5.0, color="#4d4d4d")

        ax.set_title(title, fontsize=7.0, pad=2.5)
        ax.set_xlim(15, 258)
        ax.set_ylim(0, 102)
        ax.set_xticks([30, 90, 150, 250])
        ax.grid(True, color="#e9e9e9", lw=0.55)
        ax.tick_params(labelsize=6.2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # 第六格放图例
    axl = axes[5]
    axl.axis("off")
    handles = [
        Line2D([], [], color=C_OURS, lw=2.0, marker="o", ms=3.2,
               mfc="white", mec=C_OURS, label="Ours (this work)"),
        Line2D([], [], color=COL["rn"], lw=1.1, ls="-", label="OPAL, RangeNet++"),
        Line2D([], [], color=COL["pre"], lw=1.1, ls="--", label="OPAL, pretrained"),
        Line2D([], [], color=COL["gt"], lw=1.1, ls=":", label="OPAL, GT semantics"),
        Line2D([], [], color=COL["li_gt"], lw=1.1, ls="-", label="Li et al., GT"),
        Line2D([], [], color=COL["li_pred"], lw=1.1, ls="--", label="Li et al., predicted"),
    ]
    axl.legend(handles=handles, loc="upper left", fontsize=5.6,
               frameon=False, handlelength=2.0, labelspacing=0.55,
               borderaxespad=0.0)
    axl.text(0.0, 0.20,
             "Horizontal lines: published single-frame values.\n"
             "Curves: monotone interpolation through the\n"
             "measured fixed-distance rungs (dots).",
             transform=axl.transAxes, fontsize=5.0, color="#4d4d4d",
             va="top", linespacing=1.35)

    fig.supxlabel("blind-walk distance $D$ (m)", fontsize=7.6)
    fig.supylabel("recall (%)", fontsize=7.6)

    out = os.path.join(ROOT, "figs", "threshold_panels")
    for ext in ("png", "pdf"):
        fig.savefig(out + "." + ext, dpi=350, bbox_inches="tight")
    print("wrote", out + ".png")

    # 打印交叉档位，便于核对正文
    for title, D, by, tau, fam in panels:
        y = recall(by, D, tau)
        vals = [(k, cross(D, y, v)) for k, v in LEVELS[(fam, tau)]]
        print(title, vals)


if __name__ == "__main__":
    sys.exit(main())
