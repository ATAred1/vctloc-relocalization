# -*- coding: utf-8 -*-
"""fig_blindwalk_heatmap.py —— 盲走距离 × 道路格网概率热力（teaser 图草稿）

同一绑架事件、同一张 OSM 路网，在多个盲走距离 D 上重算粗搜打分场，
把航向维取最优后映射到 2 m 道路候选点，归一化后画成热力：

    早期：多个相距数百米的地方同时"很像" → 多处红
    后期：竞争地点相对分掉下去 → 只剩真值附近一点红

注意：颜色是**同一面板内的相对匹配分**（每面板除以本面板最高分），
不是校准过的后验概率；面板标题里的 2nd/1st 才是可引用的歧义度量。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import (binary_dilation, binary_erosion, gaussian_filter,
                           label, maximum_filter)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import reloc_coldstart as RC          # noqa: E402
import numba_coarse as NB             # noqa: E402
from probe_score_field import ladder_k1, nms_modes   # noqa: E402

# 连续色标：蓝 = 最低，青 = 过渡，红 = 最高。
# turbo 在蓝→青→绿→黄→红的路径上过渡平滑，比 jet 少一些假边界。
C_SOFT = LinearSegmentedColormap.from_list("blue_cyan_red_soft", [
    (0.00, "#2c7fb8"),   # 最低：蓝
    (0.22, "#41b6c4"),   # 蓝青
    (0.40, "#00c2d1"),   # 青（过渡色）
    (0.60, "#4dd0c4"),   # 青绿
    (0.72, "#fdd49e"),   # 浅橙
    (0.86, "#f03b20"),   # 红
    (1.00, "#a50026"),   # 最高：深红
])
C_DEEP = LinearSegmentedColormap.from_list("blue_cyan_red_deep", [
    (0.00, "#08306b"),   # 零概率：深蓝
    (0.18, "#2171b5"),   # 蓝
    (0.40, "#00c2d1"),   # 青
    (0.60, "#4dd0c4"),
    (0.72, "#fdd49e"),
    (0.86, "#f03b20"),
    (1.00, "#a50026"),
])
for _c in (C_SOFT, C_DEEP):
    _c.set_bad((1, 1, 1, 0))
C_HEAT = C_SOFT


def edge_rgba(mask, color=(0.86, 0.93, 1.0, 0.55)):
    """二值栅格 → 1 像素边缘的 RGBA 图层（叠在热力之上，保住路网/建筑轮廓）。"""
    m = np.asarray(mask, bool)
    edge = m & ~binary_erosion(m, iterations=1)
    rgba = np.zeros(m.shape + (4,), np.float32)
    rgba[edge] = color
    return rgba


def compute(env, k0, D, seed):
    k1 = ladder_k1(env, k0, D, seed)
    if k1 is None:
        return None
    pos, t, truth, path = env.window(k0, k1, seed)
    yaws, S = NB.coarse_nb(env, pos, path=path)
    s = S.max(axis=0)
    modes = nms_modes(env.cx, env.cy, s, radius=15.0)
    return dict(D=D, M=len(pos), truth=truth[:2], s=s, modes=modes,
                top_s=modes[0][2], ratio=modes[1][2] / modes[0][2])


def heat_image(env, s, M, xlim, ylim, res=4.0, sigma=2.4):
    """候选分 → **每观测平均支撑** s/M → 10 m 区域取最大 → 轻微平滑。

    除以 M 去掉"窗口越长、总分越高"的偏置，于是不同 D 的面板可以放在
    同一个色标上比较。一个真实假设是一小片候选都高分（区域），
    而凑出来的高分往往只是一段路；10 m 取最大能把前者保留成块。
    """
    q = s / max(M, 1)
    nx = int(np.ceil((xlim[1] - xlim[0]) / res))
    ny = int(np.ceil((ylim[1] - ylim[0]) / res))
    img = np.zeros((ny, nx), np.float32)
    ix = np.clip(((env.cx - xlim[0]) / res).astype(int), 0, nx - 1)
    iy = np.clip(((env.cy - ylim[0]) / res).astype(int), 0, ny - 1)
    np.maximum.at(img, (iy, ix), q)
    img = gaussian_filter(img, sigma=sigma)
    return img


def draw_clean_panel(ax, env, r, xlim, ylim, bld, bext, road, rext,
                     show_d=False, alpha_pow=0.55, style="soft"):
    """干净版单面板：底图 + 全幅连续热力 + 一个真值点。

    读法：蓝 = 最低，青 = 过渡，红 = 最高；热力覆盖整幅图（建筑上也着色），
    不裁在道路格网上。颜色是同一面板内的相对匹配分，不是校准概率。
    """
    ax.imshow(bld, origin="lower", extent=bext, cmap="Greys", vmin=0,
              vmax=max(1, bld.max() * 1.8), alpha=0.42, zorder=0)
    ax.contour(road.astype(float), levels=[0.5], extent=rext,
               origin="lower", colors="#dedede", linewidths=0.7, zorder=1)
    img = heat_image(env, r["s"], r["M"], xlim, ylim, res=2.0, sigma=0.01)
    img = maximum_filter(img, size=11)
    img = gaussian_filter(img, sigma=10.0)
    img = img / max(float(img.max()), 1e-9)
    ny_, nx_ = img.shape
    yy_, xx_ = np.mgrid[0:ny_, 0:nx_]
    edge_ = np.minimum(np.minimum(xx_, nx_ - 1 - xx_),
                       np.minimum(yy_, ny_ - 1 - yy_)) * 2.0
    img = img * np.clip(edge_ / 45.0, 0.0, 1.0)
    # 轻度 gamma：压中低分，让红点更跳；不改变"红=强"的读法
    img = img ** 1.20
    if style == "deep":
        _cmap, _alpha = C_DEEP, 0.92
    else:
        _cmap = C_SOFT
        _alpha = 0.16 + 0.82 * np.clip(img, 0, 1) ** 0.75
    ax.imshow(img, origin="lower",
              extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
              cmap=_cmap, vmin=0.0, vmax=1.0,
              alpha=_alpha,
              zorder=2, interpolation="bicubic")
    # deep 样式在热力上叠建筑轮廓；soft 样式保留原始底图观感
    bm = bld.astype(bool)
    lab, nlab = label(bm)
    if nlab:
        sz = np.bincount(lab.ravel())
        keep = sz >= 40
        keep[0] = False
        bm = keep[lab]
    if style == "deep":
        ax.contour(gaussian_filter(bm.astype(np.float32), 1.2), levels=[0.5],
                   extent=bext, origin="lower", colors="#dcebf7",
                   linewidths=0.30, alpha=0.40, zorder=3)
    ax.plot(*r["truth"], marker="o", ms=4.2, mfc="#111111",
            mec="white", mew=0.6, zorder=10, ls="none")
    if show_d:
        ax.text(0.015, 0.975, "D = %.0f m" % r["D"],
                transform=ax.transAxes, ha="left", va="top",
                fontsize=9.0, color="#222222", zorder=11)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_axis_off()
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description="盲走热力图 teaser 草稿")
    ap.add_argument("--seq", default="00")
    ap.add_argument("--k0", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dists", default="30,45,60,90,150,250")
    ap.add_argument("--out", default=os.path.join(ROOT, "figs", "fig_blindwalk_heatmap"))
    ap.add_argument("--explain", action="store_true",
                    help="4 面板讲解版：标出真值/最优猜测的连线与误差、状态徽标")
    ap.add_argument("--clean", action="store_true",
                    help="6 面板干净版：大图、冷暖热力、真值只画一个点、无图例/标题/标注")
    ap.add_argument("--no-d", action="store_true",
                    help="干净版上连 D=xx m 也去掉，方便自己加文字")
    ap.add_argument("--style", choices=("soft", "deep"), default="soft",
                    help="soft = 深蓝之前那版（推荐）；deep = 零概率深蓝 + 建筑轮廓")
    ap.add_argument("--ncol", type=int, default=0)
    ap.add_argument("--split", action="store_true",
                    help="把 6 个面板分别存成单独文件，按 数据集_距离_起始帧 命名")
    args = ap.parse_args(argv)
    if args.explain:
        args.dists = "30,45,90,150"
        args.out = args.out + "_explained"
    if args.clean:
        args.dists = "30,45,60,90,150,250"
        args.out = args.out + "_clean"
    if args.no_d:
        args.out = args.out + "_nod"

    corners = os.path.join(ROOT, "data", "kitti", "corners_seq%s_locked.npz" % args.seq)
    env = RC.Env(args.seq, verbose=False, corners=corners if os.path.exists(corners) else None)
    NB.coarse_nb(env, np.zeros((4, 2)), path=None)      # JIT 预热

    recs = []
    for D in [float(x) for x in args.dists.split(",")]:
        r = compute(env, args.k0, D, args.seed)
        if r is not None:
            recs.append(r)
    if not recs:
        raise SystemExit("该绑架点之后行程不足")

    # 视野：真值 + 前几个峰，外扩
    xs, ys = [recs[0]["truth"][0]], [recs[0]["truth"][1]]
    for r in recs:
        for m in r["modes"][:(1 if args.clean else (2 if args.explain else 3))]:
            xs.append(m[0]); ys.append(m[1])
    pad_x, pad_y = (85, 70) if args.clean else ((75, 60) if args.explain else (90, 70))
    x0, x1 = min(xs) - pad_x, max(xs) + pad_x
    y0, y1 = min(ys) - pad_y, max(ys) + pad_y
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    w, h = x1 - x0, y1 - y0
    ar = 1.32
    if w / h < ar:
        w = h * ar
    else:
        h = w / ar
    xlim, ylim = (cx - w / 2, cx + w / 2), (cy - h / 2, cy + h / 2)

    n = len(recs)
    ncol = args.ncol or (2 if (args.explain or args.clean) else 3)
    nrow = int(np.ceil(n / ncol))
    fh = 7.15 if args.clean else (3.55 if args.explain else 1.78 * nrow + 0.45)
    fw = 10.8 if (args.clean and ncol == 3) else 7.2
    if args.clean and ncol == 3:
        fh = 5.1
    fig, axes = plt.subplots(nrow, ncol, figsize=(fw, fh),
                             constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()

    # 底图切片（道路 + 建筑）
    rr, oo = env.rres, env.bres
    rix = (int((xlim[0] - env.rx0) / rr), int((xlim[1] - env.rx0) / rr) + 1)
    riy = (int((ylim[0] - env.ry0) / rr), int((ylim[1] - env.ry0) / rr) + 1)
    road = env.drivable[max(0, riy[0]):riy[1], max(0, rix[0]):rix[1]]
    rext = (env.rx0 + rix[0] * rr, env.rx0 + rix[1] * rr,
            env.ry0 + riy[0] * rr, env.ry0 + riy[1] * rr)
    oix = (int((xlim[0] - env.bx0) / oo), int((xlim[1] - env.bx0) / oo) + 1)
    oiy = (int((ylim[0] - env.by0) / oo), int((ylim[1] - env.by0) / oo) + 1)
    bld = env.occ[max(0, oiy[0]):oiy[1], max(0, oix[0]):oix[1]]
    bext = (env.bx0 + oix[0] * oo, env.bx0 + oix[1] * oo,
            env.by0 + oiy[0] * oo, env.by0 + oiy[1] * oo)

    if args.split:
        import csv
        folder = os.path.join(ROOT, "figs", "heatmap_panels",
                              "KITTI%s_k%04d_s%d" % (args.seq, args.k0, args.seed))
        os.makedirs(folder, exist_ok=True)
        rows = []
        for r in recs:
            f, ax1 = plt.subplots(figsize=(4.4, 3.1))
            draw_clean_panel(ax1, env, r, xlim, ylim, bld, bext, road, rext,
                             show_d=False, style=args.style)
            fn = "KITTI%s_D%03d_k%04d_s%d.png" % (args.seq, int(r["D"]),
                                                   args.k0, args.seed)
            f.savefig(os.path.join(folder, fn), dpi=400,
                      bbox_inches="tight", pad_inches=0.02)
            plt.close(f)
            err = float(np.hypot(r["modes"][0][0] - r["truth"][0],
                                 r["modes"][0][1] - r["truth"][1]))
            rows.append([("KITTI%s" % args.seq), args.seq, args.k0, args.seed,
                         int(r["D"]), r["M"], "%.3f" % r["ratio"],
                         "%.2f" % err, fn])
            print("  ", fn, "M=%d ratio=%.2f err=%.1f" % (r["M"], r["ratio"], err))
        with open(os.path.join(folder, "manifest.csv"), "w", newline="",
                  encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["dataset", "sequence", "k0", "seed", "D_m", "corners_M",
                        "runner_up_ratio", "top1_error_m", "file"])
            w.writerows(rows)
        plt.close(fig)
        print("wrote", len(recs), "panels to", folder)
        return 0

    for ax, r in zip(axes, recs):
        if args.clean:
            draw_clean_panel(ax, env, r, xlim, ylim, bld, bext, road, rext,
                             show_d=not args.no_d, style=args.style)
            continue

        # 底图：建筑浅灰、道路更浅
        ax.imshow(bld, origin="lower", extent=bext, cmap="Greys", vmin=0,
                  vmax=max(1, bld.max() * 1.6), alpha=0.55, zorder=0)
        ax.contour(road.astype(float), levels=[0.5], extent=rext, origin="lower",
                   colors="#b9c3cc", linewidths=0.45, zorder=1)

        img = heat_image(env, r["s"], r["M"], xlim, ylim)
        img = (img / max(float(img.max()), 1e-9)) ** 1.7
        ax.imshow(img, origin="lower", extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
                  cmap=C_HEAT, vmin=0.0, vmax=1.0,
                  alpha=np.clip((img - 0.06) / 0.94, 0, 1) ** 0.55 * 0.96,
                  zorder=2, interpolation="bilinear")

        m0 = r["modes"][0]
        err = float(np.hypot(m0[0] - r["truth"][0], m0[1] - r["truth"][1]))

        # 真值位置：细十字准星（白色描边 + 黑芯），不挡下面的热力颜色
        L = 22.0
        tx, ty = r["truth"]
        for col, lw, z in (("white", 2.8, 7), ("black", 1.0, 8)):
            ax.plot([tx - L, tx + L], [ty, ty], color=col, lw=lw, zorder=z,
                    solid_capstyle="round")
            ax.plot([tx, tx], [ty - L, ty + L], color=col, lw=lw, zorder=z,
                    solid_capstyle="round")
        if args.explain:
            ax.annotate("truth", r["truth"], xytext=(14, -14),
                        textcoords="offset points", fontsize=6.4, ha="left",
                        va="top", zorder=9,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color="black"),
                        bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.7))
        # 前 2 个空间去重假设：细环 + 中心小点，尽量少盖住热力
        for rank, m in enumerate(r["modes"][:2], start=1):
            ax.plot(m[0], m[1], marker="o", ms=14 if rank == 1 else 9,
                    mfc="none", mec="black" if rank == 1 else "#e07a1f",
                    mew=1.1 if rank == 1 else 0.9,
                    zorder=8, ls="none")
            ax.plot(m[0], m[1], marker="o", ms=2.0, mfc="black", mec="none",
                    zorder=8, ls="none")
            ax.annotate(str(rank), (m[0], m[1]), xytext=(10, 7),
                        textcoords="offset points", fontsize=6.4, zorder=9,
                        bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.5))

        if args.explain:
            if err > 20:
                ax.plot([r["truth"][0], m0[0]], [r["truth"][1], m0[1]],
                        ls=(0, (3, 2)), lw=0.85, color="black", alpha=0.8,
                        zorder=6)
                mx, my = 0.5 * (r["truth"][0] + m0[0]), 0.5 * (r["truth"][1] + m0[1])
                ax.text(mx, my, "best guess\noff by %.0f m" % err,
                        ha="center", va="center", fontsize=6.2, zorder=9,
                        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
                status, col = "WRONG PLACE", "#c62828"
            elif r["ratio"] > 0.70:
                status, col = "AMBIGUOUS", "#ef6c00"
            else:
                status, col = "CONFIDENT", "#2e7d32"
            ax.text(0.98, 0.025, status, transform=ax.transAxes, ha="right",
                    va="bottom", fontsize=6.0, color="white", zorder=10,
                    bbox=dict(fc=col, ec="none", pad=2.2))
            ax.text(0.02, 0.02,
                    "runner-up = %.2f x best" % r["ratio"],
                    transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=6.0, zorder=9,
                    bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.8))

        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.6); sp.set_color("#666666")
        # 比例尺 100 m
        ax.plot([xlim[0] + 40, xlim[0] + 140], [ylim[0] + 35] * 2,
                color="black", lw=1.1, zorder=7)
        ax.text(xlim[0] + 90, ylim[0] + 48, "100 m", ha="center", va="bottom",
                fontsize=5.6, zorder=7)
        ax.text(0.02, 0.975,
                ("D = %.0f m  |  %d corners" if args.explain
                 else "D = %.0f m\nM = %d\n2nd/1st = %.2f")
                % ((r["D"], r["M"]) if args.explain
                   else (r["D"], r["M"], r["ratio"])),
                transform=ax.transAxes, ha="left", va="top", fontsize=6.6,
                zorder=12, bbox=dict(fc="white", ec="none", alpha=0.96, pad=1.4))

    for ax in axes[n:]:
        ax.axis("off")

    if not args.clean:
        fig.suptitle("Same event, same map: where the accumulated corners say the vehicle could be",
                     fontsize=8.2, y=1.015)
    if args.explain:
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        handles = [
            Line2D([], [], marker="+", color="k", ls="none", ms=10, mew=1.2,
                   label="truth (eval only)"),
            Line2D([], [], marker="o", mfc="none", mec="k", ls="none", ms=9,
                   mew=1.1, label="#1 best guess"),
            Line2D([], [], marker="o", mfc="none", mec="#e07a1f", ls="none", ms=7,
                   mew=0.9, label="#2 runner-up"),
            Patch(facecolor=C_HEAT(0.02), edgecolor="none", label="weak match"),
            Patch(facecolor=C_HEAT(0.98), edgecolor="none", label="strong match"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=5.8,
                   frameon=False, bbox_to_anchor=(0.5, -0.04),
                   handlelength=1.6, columnspacing=1.4)
    elif not args.clean:
        fig.text(0.5, -0.02,
                 "Colour: relative match score within each panel (not a calibrated posterior). "
                 "★ ground truth; ○ ranked spatially separated hypotheses (1 = current best).  "
                 "2nd/1st = score of the best competitor outside 15 m / best score.",
                 ha="center", fontsize=5.8, color="#444444")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out + "." + ext, dpi=330, bbox_inches="tight")
    print("wrote", args.out + ".png / .pdf")
    for r in recs:
        print("D=%3.0f M=%3d 2nd/1st=%.2f top1=(%.0f,%.0f) truth=(%.0f,%.0f) err=%.1f"
              % (r["D"], r["M"], r["ratio"], r["modes"][0][0], r["modes"][0][1],
                 r["truth"][0], r["truth"][1],
                 float(np.hypot(r["modes"][0][0] - r["truth"][0],
                                r["modes"][0][1] - r["truth"][1]))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
