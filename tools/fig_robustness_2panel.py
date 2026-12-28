# -*- coding: utf-8 -*-
"""fig_robustness_2panel.py —— 论文用鲁棒性双面板

(a) OSM 地图误差：随机抖动 vs 全局偏移（R@2，附全局偏移的 R@5）
(b) 里程计航向噪声：R@2 vs 每帧航向噪声
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.45), constrained_layout=True)

    # (a) map perturbation
    jx = np.array([0, 0.25, 0.5, 1.0, 2.0])
    j2 = np.array([67.1, 69.5, 67.1, 53.7, 28.0])
    bx = np.array([0, 0.5, 1.0, 2.0])
    b2 = np.array([67.1, 64.6, 56.1, 35.4])
    b5 = np.array([76.8, 78.0, 81.7, 80.5])
    ax[0].plot(jx, j2, "-o", ms=3.4, lw=1.6, color="#2b6f9e",
               label="jitter, $R@2$")
    ax[0].plot(bx, b2, "--s", ms=3.2, lw=1.4, color="#b2182b",
               label="bias, $R@2$")
    ax[0].plot(bx, b5, ":^", ms=3.2, lw=1.2, color="#ef8a62",
               label="bias, $R@5$")
    ax[0].set_xlabel("map perturbation (m)", fontsize=8)
    ax[0].set_ylabel("recall (%)", fontsize=8)
    ax[0].set_ylim(0, 100)
    ax[0].legend(fontsize=5.8, frameon=False, loc="lower left")

    # (b) odometry heading noise
    yx = np.array([0.05, 0.10, 0.15, 0.20, 0.40, 0.80])
    y2 = np.array([73.2, 69.5, 67.1, 68.3, 52.4, 35.4])
    ax[1].plot(yx, y2, "-o", ms=3.4, lw=1.6, color="#2b6f9e")
    ax[1].axvline(0.15, color="#999999", ls="--", lw=0.7)
    ax[1].text(0.16, 8, "sim. default", fontsize=5.6, color="#777777")
    ax[1].set_xlabel("heading noise per frame (deg)", fontsize=8)
    ax[1].set_ylabel("$R@2$ m (%)", fontsize=8)
    ax[1].set_ylim(0, 100)

    for a_ in ax:
        a_.grid(True, color="#e6e6e6", lw=0.6)
        a_.tick_params(labelsize=7)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    ax[0].text(0.02, 0.95, "(a)", transform=ax[0].transAxes, fontsize=8,
               va="top", fontweight="bold")
    ax[1].text(0.02, 0.95, "(b)", transform=ax[1].transAxes, fontsize=8,
               va="top", fontweight="bold")

    out = os.path.join(ROOT, "figs", "robustness_2panel")
    for ext in ("png", "pdf"):
        fig.savefig(out + "." + ext, dpi=330, bbox_inches="tight")
    print("wrote", out + ".png")


if __name__ == "__main__":
    sys.exit(main())
