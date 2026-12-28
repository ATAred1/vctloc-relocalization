# -*- coding: utf-8 -*-
"""selfstop_report.py —— 自停（在线自检）协议的分序列结果表

为什么要单独一个工具
--------------------
`RESULTS.md` §1.1 那张核心表此前只报 `Rt≤2 m`。要给同一批事件加 `@5 m / @10 m` 列，
**必须回到逐事件 CSV 重算**，不能从已发布的百分比反推（1 个事件就是 6–8 pp）。

判定三态（三者之和 = 100%）
--------------------------
    判定且正确 = 宣布定位 且 `err_lock ≤ thr`      → 召回
    误定位     = 宣布定位 但 `err_lock > 2 m`      → 注意固定按 2 m 算，与 thr 无关
    弃权       = 到 250 m 上界仍未达标

合并行必须用**合并后的原始事件**重算，不能把各序列的百分比再平均
（两者在有的事件多、有的少时差别很大）。

用法：
    python tools/selfstop_report.py --ladder fine --markdown
    python tools/selfstop_report.py --odo oxts
    python tools/selfstop_report.py --ladder fine --md-out data/kitti/selfstop_fine.md
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DK = os.path.join(ROOT, "data", "kitti")

SEQ_SIM = ["00", "05", "06", "07", "09", "10"]
SEQ_OXT = ["05", "06", "07", "09", "10"]


def path_for(seq, odo, ladder, tag=""):
    suf = "" if odo == "sim" else "_%s" % odo
    lad = "_fineladder" if ladder == "fine" else ""
    tg = ("_" + tag) if tag else ""
    return os.path.join(DK, "closed_loop_%s%s%s%s_rows.csv" % (seq, suf, tg, lad))


def load(p):
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    if not rows:
        return None
    if os.path.exists(p + ".lock"):
        print("  [warn] %s 仍有写者 .lock，结果可能不完整" % os.path.basename(p))
    return rows


def stats(rows):
    d = np.array([float(r["declared"]) for r in rows]) > 0.5
    e = np.array([float(r["err_lock"]) for r in rows])
    # 盲走距离必须用 D_stop（航位推算阶梯上的停点，无真值泄漏）。
    # ⚠️ 不要用 CSV 里的 walk_m：它是 k0→k_hand 在**真值世界系**里的弦长
    # （exp_closed_loop.py 用 P 算的），既是真值又不是弧长 —— 已废弃，仅留档。
    Dw = np.array([float(r["D_stop"]) for r in rows])
    out = dict(n=len(rows))
    out["decl"] = 100.0 * d.mean()
    for t in (2, 5, 10):
        out["r%d" % t] = 100.0 * (d & (e <= t)).mean()
    out["bad"] = 100.0 * (d & (e > 2.0)).mean()      # 误定位固定按 >2 m
    out["abst"] = 100.0 * (~d).mean()
    out["Dmed"], out["Dmean"] = float(np.median(Dw)), float(Dw.mean())
    out["nok"] = int((d & (e <= 2.0)).sum())
    return out


def fmt_row(label, s, markdown):
    if markdown:
        return ("| %s | %d | %.0f%% | **%.1f%%** | %.1f%% | %.1f%% | %.1f%% | %.0f%% | "
                "**%.0f m** | %.0f m |" %
                (label, s["n"], s["decl"], s["r2"], s["r5"], s["r10"], s["bad"], s["abst"],
                 s["Dmed"], s["Dmean"]))
    return ("%-6s %4d %7.0f%% %8.1f%% %7.1f%% %7.1f%% %7.1f%% %6.0f%% %9.0f m %8.0f m" %
            (label, s["n"], s["decl"], s["r2"], s["r5"], s["r10"], s["bad"], s["abst"],
             s["Dmed"], s["Dmean"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--odo", default="sim", choices=("sim", "oxts"))
    ap.add_argument("--ladder", default="fine", choices=("fine", "coarse"))
    ap.add_argument("--tag", default="", help="闭环 CSV 的 tag，如 dense → closed_loop_<seq>_<tag>_rows.csv")
    ap.add_argument("--segments", type=int, default=0,
                    help="按轨迹等分成 N 段，给出每段的召回与中位盲走（锚点加密后才有意义）")
    ap.add_argument("--boot", type=int, default=2000,
                    help="段级块自助法重采样次数（锚点加密后事件高度相关，朴素区间会过窄）")
    ap.add_argument("--seqs", nargs="+", default=None)
    ap.add_argument("--k0-mod", type=int, default=0,
                    help="只保留 k0 %% N == 0 的锚点。用于**配对子集对照**："
                         "密集跑（step 30）里筛出 k0 %% 600 == 0，就是原来 8 锚点协议的那一批。"
                         "注意只对 seq00 成立，其他序列请用 --k0-from-file。")
    ap.add_argument("--k0-from-file", default=None,
                    help="用另一次跑的 CSV 的 k0 集合来筛（通用配对方式）")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--md-out", default=None)
    a = ap.parse_args()
    seqs = a.seqs or (SEQ_SIM if a.odo == "sim" else SEQ_OXT)
    odo_zh = "仿真里程计" if a.odo == "sim" else "真实 OXTS"
    lad_zh = "细档位" if a.ladder == "fine" else "粗档位"

    L = []

    def w(s=""):
        print(s)
        L.append(s)

    w("自停协议结果：%s · %s" % (odo_zh, lad_zh))
    w("")
    allrows = []
    body = []
    for s in seqs:
        rows = load(path_for(s, a.odo, a.ladder, a.tag))
        if rows is None:
            print("  [warn] seq%s 缺文件或为空：%s" % (s, path_for(s, a.odo, a.ladder, a.tag)))
            continue
        # 配对筛选必须**逐序列**做，这样合并行才是"同一批配对事件"的合并
        # （放到池化之后筛会让各序列权重错位）。
        if a.k0_mod:
            rows = [r for r in rows if int(float(r["k0"])) % a.k0_mod == 0]
        if a.k0_from_file:
            # 用**另一次跑（通常是原来的 8 锚点跑）的 k0 集合**筛密集结果。
            # 不要试图用 --k0-mod 猜：各序列的 8 锚点是 linspace 抽的，
            # 只有 seq00 恰好落在 600 的倍数上（seq05 是 0/300/600/900/1350/1650/1950/2400）。
            ref = a.k0_from_file.replace("{seq}", s)
            if not os.path.exists(ref):
                print("  [warn] seq%s 没有参照文件 %s，跳过" % (s, ref))
                continue
            refk = {int(float(r["k0"])) for r in csv.DictReader(open(ref, encoding="utf-8"))}
            n0 = len(rows)
            rows = [r for r in rows if int(float(r["k0"])) in refk]
            print("  [paired] seq%s ← %s（%d 个 k0）：%d → %d 事件"
                  % (s, os.path.basename(ref), len(refk), n0, len(rows)))
        if not rows:
            print("  [warn] seq%s 筛完没有事件，跳过" % s)
            continue
        for r in rows:
            r["_seq"] = s                      # 供块自助按序列切片用
        allrows += rows
        body.append((s, stats(rows)))
    if not allrows:
        print("没有可用数据")
        return 1
    pooled = stats(allrows)

    hdr = ("序列", "事件", "判定率", "召回@2m", "召回@5m", "召回@10m", "误定位", "弃权",
           "盲走中位", "盲走均值")
    if a.markdown:
        w("| " + " | ".join(hdr) + " |")
        w("|" + "---|" * len(hdr))
    else:
        w("%-6s %4s %8s %9s %8s %8s %8s %7s %10s %9s" % hdr)
        w("-" * 84)
    for s, st in body:
        w(fmt_row(s, st, a.markdown))
    w(fmt_row("**合并**" if a.markdown else "合并", pooled, a.markdown))
    w("")
    w("列定义：判定率 = 宣布定位的比例；召回@Xm = 宣布定位**且** `err_lock ≤ X m`（占全部事件）；")
    w("        误定位 = 宣布定位但 `err_lock > 2 m`（固定 2 m，与召回阈值无关）；弃权 = 到 250 m 上界仍未达标。")
    w("        判定率 = 召回@2m + 误定位；三者之和 = 100%。")
    w("合并行由**合并后的原始事件**重算（不是各序列百分比的平均）。")

    # 空间结构：锚点加密后才有意义 —— "盲走距离"不是主要矛盾，"走到哪一段"才是
    if a.segments and len(seqs) == 1:
        k0 = np.array([float(r["k0"]) for r in allrows])
        d = np.array([float(r["declared"]) for r in allrows]) > 0.5
        e = np.array([float(r["err_lock"]) for r in allrows])
        Dw = np.array([float(r["D_stop"]) for r in allrows])
        edges = np.linspace(k0.min(), k0.max() + 1e-9, a.segments + 1)
        w("")
        w("按轨迹等分 %d 段（seq%s，锚点间隔 %g 帧）" %
          (a.segments, seqs[0], float(np.median(np.diff(np.unique(k0)))) if len(np.unique(k0)) > 1 else 0))
        w("")
        w("| 帧区间 | 事件 | 判定率 | 召回@2m | 召回@5m | 误定位 | 弃权 | 中位盲走 |")
        w("|---|---|---|---|---|---|---|---|")
        for i in range(a.segments):
            m = (k0 >= edges[i]) & (k0 < edges[i + 1])
            if not m.any():
                continue
            w("| %d–%d | %d | %.0f%% | **%.1f%%** | %.1f%% | %.1f%% | %.0f%% | %.0f m |" %
              (edges[i], edges[i + 1] - 1, int(m.sum()), 100 * d[m].mean(),
               100 * (d[m] & (e[m] <= 2)).mean(), 100 * (d[m] & (e[m] <= 5)).mean(),
               100 * (d[m] & (e[m] > 2)).mean(), 100 * (~d[m]).mean(), np.median(Dw[m])))
        w("")
        w("读法：段间差异往往比阈值/配置差异更大 —— 结论要落到「哪一段难」，而不是只报一个合并数。")

        # 块自助法：块 = 一条空间段。相邻锚点的窗口高度重叠，事件远非独立，
        # 直接按事件算二项区间会严重过窄（与 dense_report.py 同一纪律）。
        seg = np.clip(((k0 - k0.min()) / (k0.max() - k0.min() + 1e-9) * a.segments
                       ).astype(int), 0, a.segments - 1)
        uniq = np.unique(seg)
        if len(uniq) > 1:
            hit = d & (e <= 2)
            rng = np.random.default_rng(0)
            per = [hit[seg == b] for b in uniq]
            vals = np.empty(a.boot)
            for i in range(a.boot):
                pick = rng.integers(0, len(uniq), len(uniq))
                vals[i] = 100.0 * np.mean(np.concatenate([per[j] for j in pick]))
            lo, hi = np.percentile(vals, 2.5), np.percentile(vals, 97.5)
            w("")
            w("**段级块自助法 95%% 区间**（块 = %d 段，共 %d 块，%d 次重采样）："
              "召回@2m = **%.1f%%**，区间 **%.1f–%.1f%%**" %
              (a.segments, len(uniq), a.boot, 100 * hit.mean(), lo, hi))
            w("")
            w("⚠️ 按事件数的朴素二项区间会窄得多 —— 相邻锚点的窗口高度重叠（间隔 30 帧、窗口可达数百帧），"
              "有效独立样本数 ≈ 总帧数 / 窗口帧数，远小于事件数。报区间必须用块自助法。")

    # ---- 合并口径的块自助区间（多序列也能用）----
    # 块 = (序列, 空间段)。跨序列合并时，块既要切空间相关，也不能让某条序列
    # 主导重采样 —— 所以按序列分别切片再合并成块池。
    if a.segments and len(seqs) > 1:
        sn = np.array([r["_seq"] for r in allrows])
        k0a = np.array([float(r["k0"]) for r in allrows])
        dd = np.array([float(r["declared"]) for r in allrows]) > 0.5
        ee = np.array([float(r["err_lock"]) for r in allrows])
        hit = dd & (ee <= 2)
        key = np.zeros(len(allrows), dtype=int)
        for si, s in enumerate(sorted(set(sn.tolist()))):
            m = sn == s
            k = k0a[m]
            sg = np.clip(((k - k.min()) / (k.max() - k.min() + 1e-9) * a.segments
                          ).astype(int), 0, a.segments - 1)
            key[m] = si * a.segments + sg
        uniq = np.unique(key)
        if len(uniq) > 1:
            rng = np.random.default_rng(0)
            per = [hit[key == b] for b in uniq]
            vals = np.empty(a.boot)
            for i in range(a.boot):
                pick = rng.integers(0, len(uniq), len(uniq))
                vals[i] = 100.0 * np.mean(np.concatenate([per[j] for j in pick]))
            lo, hi = np.percentile(vals, 2.5), np.percentile(vals, 97.5)
            w("")
            w("**合并口径段级块自助法 95%% 区间**（块 = 每序列 %d 段，共 %d 块，%d 次重采样）："
              "召回@2m = **%.1f%%**，区间 **%.1f–%.1f%%**" %
              (a.segments, len(uniq), a.boot, 100 * hit.mean(), lo, hi))
            w("")
            w("⚠️ 这是**序列内空间相关**的不确定度，**不含**「换一批序列」的外推不确定度；"
              "报告主结果时应同时给区间与分序列分布。")

    if a.md_out:
        open(a.md_out, "w", encoding="utf-8").write("\n".join(L) + "\n")
        print("\n已写出 %s" % a.md_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
