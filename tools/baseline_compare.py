# -*- coding: utf-8 -*-
"""baseline_compare.py —— 经典基线的**严格配对**召回率对照表

三个基线分别是什么
------------------
| 代号 | 名称 | 技术路线 | 一句话做法 |
|---|---|---|---|
| **B1** | Global MCL | 滤波 | 全城可行驶格点 × 航向箱铺满粒子（~10⁶），逐帧序贯更新 + 系统重采样 |
| **B2** | 多起点 ICP | 配准 | 累积窗口墙角点云 ↔ OSM 墙角 KD 树；全城密集起点各跑 ICP，取残差最小者 |
| **B3** | 穷举扫描匹配 top-1 | 暴力搜索 | 本文粗搜，但**去掉**墙架方向指纹与细精修（= 本文方法的消融底座）|

配对纪律（否则这张表没有意义）
------------------------------
* B1 只跑了 **1 个种子**、阶梯 30/45/60/90/120/150/200/250；
  B2 跑了 **2 个种子**、阶梯 30/60/100/150/200；本文源 `ideal_stop_curve.csv` 阶梯
  30/45/60/90/120/150/200/250。**三者阶梯不同**，所以分别取交集，**每个基线一张表**。
* 因此三张表的数字**不可互相比较**，只能在同一张表内纵向比较。
* 单元格里的 `(n=k)` 表示该格只有 k 个有效事件（源数据缺该档，或该事件在该档没有有效估计）。
  **不把缺失当成失败，也不把失败当成缺失** —— 缺就标 n，读者自己判断。
* 本文侧误差口径：`fine` 非 NaN 用 `fine`，否则退回 `err_dir`（与 dense_report 一致）。

用法：
    python tools/baseline_compare.py --seqs 00 06 07
    python tools/baseline_compare.py --md-out data/kitti/baseline_table.md
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DK = os.path.join(ROOT, "data", "kitti")

MCL_LADDER = [30, 45, 60, 90, 120, 150, 200, 250]
ICP_LADDER = [30, 60, 100, 150, 200]

TAG = {
    "B1": "Global MCL（滤波：全城粒子序贯滤波）",
    "B2": "多起点 ICP（配准：全城密集起点）",
    "B3": "穷举扫描 top-1（暴力搜索，无指纹/无精修）",
    "B3+": "　└ 再加墙架方向指纹",
    "OURS": "**本文完整三件套（固定窗口）**",
}
SEC = {"B1": "525 s", "B2": "19–100 s", "B3": "~2.3 s", "B3+": "~2.3 s", "OURS": "~2.3 s"}


def load_ideal():
    """唯一同时含 err_pos(粗搜) / err_dir(+指纹) / fine(完整) 的源，
    且其锚点网格与 B1/B2 完全一致（seq00 为 k0 = 0/600/.../4200）。"""
    p = os.path.join(DK, "ideal_stop_curve.csv")
    out = {}
    for r in csv.DictReader(open(p, encoding="utf-8")):
        key = (r["seq"], int(r["k0"]), int(float(r["seed"])), int(float(r["D"])))
        out[key] = {k: (float(r[k]) if r[k] not in ("", "nan") else float("nan"))
                    for k in ("err_pos", "err_dir", "fine", "oracle")}
    return out


def load_mcl():
    """通配读所有 baseline_mcl_*.csv —— 补跑会不断生成新的分片文件（seq05_09、seq07_10…），
    写死文件名会让新数据读不进来（本轮就踩过一次：补跑的 05/09 一开始没进表）。"""
    out = {}
    for p in sorted(glob.glob(os.path.join(DK, "baseline_mcl_*.csv"))):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            for d in MCL_LADDER:
                v = r.get("err_D%d" % d, "")
                if v in ("", "nan", None):
                    continue
                out[(r["seq"], int(r["k0"]), int(float(r["seed"])), d)] = float(v)
    return out


def load_icp():
    out = {}
    for p in sorted(glob.glob(os.path.join(DK, "baseline_icp_*.csv"))):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            v = r.get("err_icp", "")
            if v in ("", "nan", None):
                continue
            out[(r["seq"], int(r["k0"]), int(float(r["seed"])),
                 int(round(float(r["D"]))))] = float(v)
    return out


def eff(f):
    return f["fine"] if np.isfinite(f["fine"]) else f["err_dir"]


def build(bid, base, ideal, ladder, seq, thr, out, seeds=None):
    """与某个基线求交集，输出该基线的配对表。"""
    def okseed(b):
        return seeds is None or b in seeds

    kd = set(k[3] for k in base if k[0] == seq)
    idl = set(k[3] for k in ideal if k[0] == seq)
    duse = [d for d in ladder if d in kd and d in idl]
    if not duse:
        out.append("\n（%s：seq%s 无共同档位，跳过）" % (bid, seq))
        return False
    ev = sorted(set((k[1], k[2]) for k in base if k[0] == seq and okseed(k[2])))
    ev = [(a, b) for (a, b) in ev
          if any((seq, a, b, d) in ideal for d in duse)]      # 至少有一档可比
    if not ev:
        out.append("\n（%s：seq%s 与本文侧无重叠事件，跳过）" % (bid, seq))
        return False

    na, ns = len(set(a for a, _ in ev)), len(set(b for _, b in ev))
    out.append("")
    out.append("#### 表 · 与 %s 严格配对（seq%s）" % (TAG[bid].split("（")[0], seq))
    out.append("")
    out.append("事件集：**%d 个**（%d 锚点 × %d 种子）；共同档位：%s；判据 `Rt ≤ %.0f m`。"
               % (len(ev), na, ns, "/".join(str(d) for d in duse), thr))
    out.append("")
    out.append("| 方法 | " + " | ".join("D=%d m" % d for d in duse) + " | 耗时/事件 |")
    out.append("|" + "---|" * (len(duse) + 2))

    NAN = float("nan")

    def picker(name):
        if name in ("B1", "B2"):
            return lambda s, a, b, d: base.get((s, a, b, d), NAN)
        if name == "B3":
            return lambda s, a, b, d: ideal.get((s, a, b, d), {}).get("err_pos", NAN)
        if name == "B3+":
            return lambda s, a, b, d: ideal.get((s, a, b, d), {}).get("err_dir", NAN)
        return lambda s, a, b, d: (eff(ideal[(s, a, b, d)])
                                   if (s, a, b, d) in ideal else NAN)

    order = [bid, "B3", "B3+", "OURS"]
    cells_by_row = []
    for name in order:
        pk = picker(name)
        row, ns_used = [], []
        for d in duse:
            vals = np.array([pk(seq, a, b, d) for (a, b) in ev], dtype=float)
            vals = vals[np.isfinite(vals)]
            ns_used.append(vals.size)
            row.append("—" if vals.size == 0
                       else "**%.1f%%**" % (100.0 * np.mean(vals <= thr)))
        cells_by_row.append((name, row, ns_used))
    nmax = max(max(x[2]) for x in cells_by_row)
    for name, row, ns_used in cells_by_row:
        shown = [c if n == nmax else ("—" if n == 0 else "%s (n=%d)" % (c, n))
                 for c, n in zip(row, ns_used)]
        out.append("| %s | %s | %s |" % (TAG[name], " | ".join(shown), SEC[name]))
    if any(n < nmax for _, _, ns in cells_by_row for n in ns):
        out.append("")
        out.append("> `(n=k)`：该格只有 k 个有效事件（源数据缺该档，或该事件在该档无有效估计）。"
                   "未把缺失计为失败。")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["00", "06", "07"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="只保留这些种子的下限（如 --seeds 1 让 B1/B2 落在同一事件集）")
    ap.add_argument("--thr", type=float, default=2.0)
    ap.add_argument("--md-out", default=None)
    a = ap.parse_args()

    ideal, mcl, icp = load_ideal(), load_mcl(), load_icp()
    out = ["# 经典基线召回率对照（严格配对）", "",
           "判据 `Rt ≤ %.0f m`。" % a.thr,
           "**B1 = Global MCL（滤波）、B2 = 多起点 ICP（配准）、B3 = 穷举扫描 top-1（暴力搜索，"
           "即本文的消融底座）。**",
           "",
           "B1 只跑 1 个种子、B2 跑 2 个种子，且两者阶梯与本文源都不同，因此**一个基线一张表**；",
           "**跨表的数字不可互相比较**（事件集不同）。本文自停（在线自检）不按固定 D 报告，"
           "故不进入本表，见周报表 11。"]
    n = 0
    sd = set(a.seeds) if a.seeds else None
    for seq in a.seqs:
        if build("B1", mcl, ideal, MCL_LADDER, seq, a.thr, out, sd):
            n += 1
        if build("B2", icp, ideal, ICP_LADDER, seq, a.thr, out, sd):
            n += 1
    if n == 0:
        out += ["", "没有可配对的基线数据。"]
    txt = "\n".join(out) + "\n"
    print(txt)
    if a.md_out:
        open(a.md_out, "w", encoding="utf-8").write(txt)
        print("已写出 %s" % a.md_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
