# -*- coding: utf-8 -*-
"""fig1_overview.py —— 图 1「系统总览」草稿（横向、数据缩略图版，v2）

设计意图（为什么不是竖排流程图）
------------------------------
期刊插图的问题不是"框怎么排"，而是**每格只有文字、没有数据**。本图把四个关键阶段
各配一张**真实数据的缩略图**，读者不看正文也能看懂每一步在做什么：

  (a) 观测提取  —— 一帧只有 4–5 个墙角点（这是全文的出发点）
  (b) 多帧累积  —— 窗口内观测在 k0 body 系的 swath 增长
  (c) 全局搜索  —— 0.5 m 最近角点打分场 + 22,392 个候选格点
  (d) 在线自检  —— margin_n 与 agree_t 随盲走距离的分布与阈值（上下两格）

底部只画**一条**回边（未达标 → 下一档位），而不是每个框都往回连。

用法：
    python tools/fig1_overview.py --seq 00 --k0 1800 --out figs/fig1_overview
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DK = os.path.join(ROOT, "data", "kitti")
sys.path.insert(0, HERE)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 8

C_ACC = "#C0504D"
C_OK = "#4F81BD"
C_GRAY = "#BFBFBF"


def card(ax, title, spec, spec_y=-0.26):
    for s in ax.spines.values():
        s.set_edgecolor(C_GRAY); s.set_linewidth(0.8)
    ax.set_title(title, fontsize=9, pad=5)
    ax.text(0.5, spec_y, spec, transform=ax.transAxes, ha="center", va="top",
            fontsize=6.8, color="#333333", linespacing=1.4)


def pick_frame(npz, k0, target=4, span=120):
    """挑一个墙角数接近中位（4–5 个）的帧，避免图里出现只有 2 个点的特例。"""
    body, frame = npz["body"], npz["frame"]
    best, bestd = k0, 1e9
    for k in range(max(0, k0 - span), k0 + span):
        c = int((frame == k).sum())
        if c == 0:
            continue
        d = abs(c - target)
        if d < bestd:
            best, bestd = k, d
    return best


def panel_obs(ax, env, npz, k, P):
    body, frame = npz["body"], npz["frame"]
    m = frame == k
    obs = body[m]
    pts = obs[:, :2]
    gx, gy, gyaw = float(P[k][0]), float(P[k][1]), float(P[k][2])
    rel = env.map_xy[:, :2] - np.array([gx, gy], dtype=np.float64)
    c, s = np.cos(-gyaw), np.sin(-gyaw)
    loc = np.column_stack([rel[:, 0] * c - rel[:, 1] * s,
                           rel[:, 0] * s + rel[:, 1] * c])
    near = np.hypot(loc[:, 0], loc[:, 1]) < 45.0
    ax.scatter(loc[near, 0], loc[near, 1], s=6, color=C_GRAY, alpha=0.9,
               label="map corners", zorder=2)
    ax.plot(0, 0, marker="^", ms=7, color=C_OK, zorder=6, label="ego vehicle")
    if len(pts):
        d = obs[:, 4:6]
        # 朝向必须画出来：6 维观测里 dir 是区分墙沿与墙角的关键，quiver 缩放会把它压没
        for p, dv in zip(pts, d):
            n = float(np.hypot(dv[0], dv[1]))
            if n > 1e-6:
                e = dv / n * 3.6
                ax.plot([p[0], p[0] + e[0]], [p[1], p[1] + e[1]],
                        color=C_ACC, lw=1.8, solid_capstyle="round", zorder=5)
        ax.scatter(pts[:, 0], pts[:, 1], s=32, color=C_ACC, zorder=6,
                   edgecolor="white", linewidth=0.5, label="observed corners")
    ax.set_xlim(-42, 14); ax.set_ylim(-26, 26)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25, lw=0.4)
    ax.set_xlabel("x (body, m)", fontsize=7, labelpad=1)
    ax.set_ylabel("y (body, m)", fontsize=7, labelpad=1)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc="upper left", frameon=False, handletextpad=0.4)
    card(ax, "(a) Corner extraction",
         "%d geometric corners in this frame (median 4-5)" % len(pts))


def panel_acc(ax, env, k0, k1, seed, npz):
    body, frame = npz["body"], npz["frame"]
    m = (frame >= k0) & (frame < k1)
    ax.scatter(body[m][:, 0], body[m][:, 1], s=6, color=C_GRAY, alpha=0.85,
               label="per-frame observations (body frame)", zorder=2)
    try:
        pos, _t, _tr, _p = env.window(k0, k1, seed)
        ax.scatter(pos[:, 0], pos[:, 1], s=20, color=C_OK, zorder=4,
                   label="accumulated, 0.8 m clustered")
    except Exception as e:                                   # noqa: BLE001
        print("[warn] window 失败：%s" % e)
    ax.plot(0, 0, marker="^", ms=7, color=C_ACC, zorder=6)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(fontsize=6, loc="upper right", frameon=False, handletextpad=0.4)
    ax.set_xlabel("x (k0 body, m)", fontsize=7, labelpad=1)
    ax.tick_params(labelsize=6)
    card(ax, "(b) Multi-frame accumulation",
         "window [k0,k1] mapped to the k0 body frame by one dead-reckoning stream")


def panel_search(ax, env, gt):
    ext = [env.fx0, env.fx0 + env.C.shape[1] * 0.5,
           env.fy0, env.fy0 + env.C.shape[0] * 0.5]
    im = ax.imshow(env.C, origin="lower", extent=ext, cmap="viridis",
                   interpolation="nearest", vmin=0)
    ax.scatter(env.cx, env.cy, s=0.6, c="white", alpha=0.30, marker="s", lw=0,
               label="candidate cells")
    ax.plot(gt[0], gt[1], marker="*", ms=13, color=C_ACC,
            markeredgecolor="white", markeredgewidth=0.5, zorder=6, label="ground truth")
    ax.set_xlim(gt[0] - 210, gt[0] + 210)
    ax.set_ylim(gt[1] - 150, gt[1] + 150)
    ax.set_aspect("equal")
    ax.set_xlabel("UTM east (m)", fontsize=7, labelpad=1)
    ax.set_ylabel("UTM north (m)", fontsize=7, labelpad=1)
    ax.tick_params(labelsize=6)
    cb = plt.colorbar(im, ax=ax, fraction=0.040, pad=0.015)
    cb.ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc="upper right", frameon=True, framealpha=0.85,
              handletextpad=0.4, borderpad=0.3)
    card(ax, "(c) Road-grid global search",
         "22,392 cells x 120 heading bins (3 deg) scored on the corner field")


def panel_check(axd1, axd2, seq):
    z = np.load(os.path.join(DK, "selfcheck2_%s.npz" % seq))
    D, mn, at, err = z["D"], z["margin_n"], z["agree_t"], z["err"]
    ok = err <= 2.0
    for ax, vals, thr, ylab in ((axd1, mn, 0.03, "margin_n"),
                                (axd2, at, 6.0, "agree_t (m)")):
        ax.scatter(D[ok], np.maximum(vals[ok], 1e-3), s=7, color=C_OK, alpha=0.55,
                   label="solvable", zorder=3)
        ax.scatter(D[~ok], np.maximum(vals[~ok], 1e-3), s=7, color=C_GRAY, alpha=0.7,
                   label="not solvable", zorder=2)
        ax.axhline(thr, color=C_ACC, lw=1.1, ls="--", zorder=4)
        ax.set_yscale("log")
        ax.set_ylabel(ylab, fontsize=7, labelpad=1)
        ax.grid(alpha=0.25, lw=0.4)
        ax.tick_params(labelsize=6)
    axd1.set_ylim(6e-3, 0.30); axd1.set_xticklabels([])
    axd2.set_ylim(0.06, 60.0)
    axd2.set_xlabel("blind-walk distance D (m)", fontsize=7, labelpad=1)
    axd1.legend(fontsize=5.6, loc="lower right", frameon=True, framealpha=0.85, handletextpad=0.3,
                ncol=2, columnspacing=0.6)
    axd1.text(0.90, 0.84, "threshold 0.03", transform=axd1.transAxes, ha="right",
              fontsize=6, color=C_ACC)
    axd2.text(0.90, 0.84, "threshold 6 m", transform=axd2.transAxes, ha="right",
              fontsize=6, color=C_ACC)
    axd1.set_title("(d) Online self-check and decision", fontsize=9, pad=5)
    axd2.text(0.5, -0.52, "both conditions met -> stop and hand over to particle-filter tracking",
              transform=axd2.transAxes, ha="center", va="top",
              fontsize=6.8, color="#333333")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="00")
    ap.add_argument("--k0", type=int, default=1800)
    ap.add_argument("--frames", type=int, default=110)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "figs", "fig1_overview_en"))
    a = ap.parse_args()

    import reloc_coldstart as RC
    corners = RC.default_corners(a.seq, False)
    print("[env] loading seq%s (%s) ..." % (a.seq, os.path.basename(corners)))
    env = RC.Env(a.seq, verbose=False, corners=corners, odo="sim")
    npz = np.load(corners)
    P = env.P
    k = pick_frame(npz, a.k0, target=4)
    k1 = min(k + a.frames, len(P))
    gt = (float(P[k][0]), float(P[k][1]))

    fig = plt.figure(figsize=(11.8, 4.05))
    gs = fig.add_gridspec(2, 4, left=0.045, right=0.985, top=0.88, bottom=0.33,
                          wspace=0.58, hspace=0.28)
    axa = fig.add_subplot(gs[:, 0])
    axb = fig.add_subplot(gs[:, 1])
    axc = fig.add_subplot(gs[:, 2])
    axd1 = fig.add_subplot(gs[0, 3])
    axd2 = fig.add_subplot(gs[1, 3])

    for fn, ax, fn_call in (
            ("(a)", axa, lambda: panel_obs(axa, env, npz, k, P)),
            ("(b)", axb, lambda: panel_acc(axb, env, k, k1, a.seed, npz)),
            ("(c)", axc, lambda: panel_search(axc, env, gt)),
            ("(d)", None, lambda: panel_check(axd1, axd2, a.seq))):
        try:
            fn_call()
        except Exception as e:                               # noqa: BLE001
            print("[warn] %s failed: %s" % (fn, e))
            if ax is not None:
                ax.text(0.5, 0.5, fn, ha="center", va="center")

    ymid = (gs[0, 0].get_position(fig).y0 + gs[1, 0].get_position(fig).y1) / 2
    boxes = [gs[:, i].get_position(fig) for i in range(4)]
    for i in range(3):
        fig.patches.append(FancyArrowPatch(
            (boxes[i].x1 + 0.004, ymid), (boxes[i + 1].x0 - 0.006, ymid),
            transform=fig.transFigure, arrowstyle="-|>", mutation_scale=11,
            lw=1.3, color=C_OK, shrinkA=0, shrinkB=0))

    xL, xR = boxes[1].x0 + 0.012, boxes[3].x1 - 0.004
    yb = 0.205
    fig.patches.append(FancyArrowPatch((xR, boxes[3].y0 - 0.012), (xR, yb),
                                       transform=fig.transFigure, arrowstyle="-",
                                       lw=1.7, color=C_ACC))
    fig.patches.append(FancyArrowPatch((xR, yb), (xL, yb),
                                       transform=fig.transFigure, arrowstyle="-",
                                       lw=1.7, color=C_ACC))
    fig.patches.append(FancyArrowPatch((xL, yb), (xL, boxes[1].y0 - 0.012),
                                       transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=12,
                                       lw=1.7, color=C_ACC))
    fig.text((boxes[1].x0 + boxes[2].x1) / 2, yb - 0.058,
             "not met -> walk to the next rung (abstain if 250 m is reached)",
             ha="center", fontsize=8, color=C_ACC)

    fig.text(0.5, 0.945,
             "LiDAR (~10$^5$ points/frame)  ⊕  OSM vector map (building outlines)"
             "  ->  655,758 map corners",
             ha="center", fontsize=8.5)
    fig.text(0.5, 0.048,
             "single kinematic source for the whole pipeline: dead_reckon (ground truth never enters a decision)",
             ha="center", fontsize=7.5, color="#555555", style="italic")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for ext in ("png", "pdf"):
        fp = "%s.%s" % (a.out, ext)
        fig.savefig(fp, dpi=300, bbox_inches="tight")
        print("[fig] wrote %s" % fp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
