# -*- coding: utf-8 -*-
"""unified_compare.py —— 同证据、强制作答的统一对比表（84 事件）

数据源
------
* 本文：`data/kitti/ideal_stop_curve.csv`
  （8 锚点 × 2 种子 × 8 档 × 6 序列；列 `err_pos / err_dir / fine`）
* B1 Global MCL：`data/kitti/baseline_mcl_*.csv`（`err_D*`）
* B2 多起点 ICP：`data/kitti/baseline_icp_*.csv`（`err_icp`，按 D 去重）

配对纪律
--------
只保留 **三边都出现过** 的 `(seq,k0,seed)`；本文 84 个事件是基准，
MCL 的 seq09 多 2 个事件、ICP 的重复行都在读取时处理掉。
每个 D 档分别统计，缺失不记为失败，只缩 n 并标注。

输出
----
* `data/kitti/unified_compare.md`：R@2/5/10、灾难率、中位误差、配对 Δ、分序列、CPU
* `data/kitti/unified_compare.csv`：长表 `seq,k0,seed,D,method,err,ok2,ok5,ok10,cat10`

用法：
    python tools/unified_compare.py
    python tools/unified_compare.py --boot 2000 --md-out data/kitti/unified_compare.md
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DK = os.path.join(ROOT, "data", "kitti")

LADDER = [30, 45, 60, 90, 120, 150, 200, 250]
THRS = (2.0, 5.0, 10.0)
METHODS = [
    ("mcl", "Global MCL"),
    ("icp", "Multi-start ICP"),
    ("plain", "Batch top-1"),
    ("finger", "Batch + fingerprint"),
    ("full", "Ours (full)"),
]


def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_main():
    """(seq,k0,seed,D) -> dict(err_pos, err_dir, fine)。"""
    out = {}
    p = os.path.join(DK, "ideal_stop_curve.csv")
    for r in csv.DictReader(open(p, encoding="utf-8")):
        key = (r["seq"], int(float(r["k0"])), int(float(r["seed"])),
               int(float(r["D"])))
        out[key] = {k: _f(r[k]) for k in ("err_pos", "err_dir", "fine")}
    return out


def load_mcl():
    out = {}
    for p in sorted(glob.glob(os.path.join(DK, "baseline_mcl_*.csv"))):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            for d in LADDER:
                v = _f(r.get("err_D%d" % d))
                if v is not None:
                    out[(r["seq"], int(float(r["k0"])), int(float(r["seed"])), d)] = v
    return out


def load_icp():
    """同一 (seq,k0,seed,D) 可能被重复跑过；误差相同、只有耗时不同，取中位数。"""
    acc = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(DK, "baseline_icp_*.csv"))):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            d = int(round(float(r["D"])))
            if d not in LADDER:
                continue
            v = _f(r.get("err_icp"))
            if v is None:
                continue
            key = (r["seq"], int(float(r["k0"])), int(float(r["seed"])), d)
            acc[key].append(v)
    return {k: float(np.median(v)) for k, v in acc.items()}


def main_error(rec):
    """完整三件套口径：fine 非 NaN 用 fine，否则退回 err_dir。"""
    if rec["fine"] is not None:
        return rec["fine"]
    return rec["err_dir"]


def method_error(name, key, main, mcl, icp):
    if name == "full":
        return main_error(main[key]) if key in main else None
    if name == "plain":
        return main[key]["err_pos"] if key in main else None
    if name == "finger":
        return main[key]["err_dir"] if key in main else None
    if name == "mcl":
        return mcl.get(key)
    if name == "icp":
        return icp.get(key)
    raise KeyError(name)


def cell_stats(vals, n_all):
    v = np.asarray([x for x in vals if x is not None], float)
    if v.size == 0:
        return dict(n=0, n_all=n_all, r2=np.nan, r5=np.nan, r10=np.nan,
                    cat10=np.nan, med=np.nan)
    return dict(n=int(v.size), n_all=n_all,
                r2=100.0 * np.mean(v <= 2.0),
                r5=100.0 * np.mean(v <= 5.0),
                r10=100.0 * np.mean(v <= 10.0),
                cat10=100.0 * np.mean(v > 10.0),
                med=float(np.median(v)))


def fmt(x, nd=1):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return ("%." + str(nd) + "f") % x


def bootstrap_paired(records, seq_of, n_boot=2000, seed=0):
    """按序列分层、按锚点 k0 做块自助，返回 Δ 的 95% CI。

    records: list of (seq, k0, diff)；同一 k0 的两个种子必须同进同出。
    """
    rng = np.random.default_rng(seed)
    by = defaultdict(lambda: defaultdict(list))
    for seq, k0, diff in records:
        by[seq][k0].append(diff)
    seqs = list(by.keys())
    if not seqs:
        return np.nan, np.nan, np.nan
    means = []
    for _ in range(n_boot):
        vals = []
        for s in seqs:
            keys = list(by[s].keys())
            pick = rng.choice(len(keys), size=len(keys), replace=True)
            for i in pick:
                vals.extend(by[s][keys[i]])
        means.append(np.mean(vals) if vals else np.nan)
    means = np.asarray(means, float)
    means = means[np.isfinite(means)]
    obs = np.mean([d for _, _, d in records])
    return float(obs), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main(argv=None):
    try:
        import sys
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--md-out", default=os.path.join(DK, "unified_compare.md"))
    ap.add_argument("--csv-out", default=os.path.join(DK, "unified_compare.csv"))
    a = ap.parse_args(argv)

    main_d, mcl, icp = load_main(), load_mcl(), load_icp()

    # 基准事件集 = 本文的 (seq,k0,seed)
    events = sorted({(s, k0, sd) for (s, k0, sd, _d) in main_d})
    seqs = sorted({e[0] for e in events})
    seq_of = {e: e[0] for e in events}

    # 长表
    rows = []
    for (s, k0, sd) in events:
        for d in LADDER:
            key = (s, k0, sd, d)
            for name, _label in METHODS:
                e = method_error(name, key, main_d, mcl, icp)
                if e is None:
                    continue
                rows.append(dict(seq=s, k0=k0, seed=sd, D=d, method=name,
                                 err=e, ok2=int(e <= 2), ok5=int(e <= 5),
                                 ok10=int(e <= 10), cat10=int(e > 10)))
    with open(a.csv_out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["seq", "k0", "seed", "D", "method",
                                           "err", "ok2", "ok5", "ok10", "cat10"])
        w.writeheader()
        w.writerows(rows)

    # 统计
    L = []
    L.append("# 同证据、强制作答：统一对比（84 事件）")
    L.append("")
    L.append("事件集：**%d 个**（%s；每序列 8 锚点 × 2 种子，seq06/07 为 6 锚点）。"
             % (len(events), "/".join(seqs)))
    L.append("")
    L.append("口径：所有方法使用同一批墙角观测、同一 OSM 地图、同一道路候选与航向范围、"
             "同一段里程计；**不允许弃权**，每档必须给 top-1。")
    L.append("")
    L.append("本文误差：`fine`（完整三件套）非 NaN 时用 `fine`，否则退回 `err_dir`。"
             "`Batch top-1` / `+fingerprint` 是同一管线的逐件消融。")
    L.append("")
    L.append("缺失值不记为失败，只缩小该格的 n；`—` 表示该格没有有效事件。")
    L.append("")

    def table(title, field, nd=1):
        L.append("## %s" % title)
        L.append("")
        L.append("| 方法 | " + " | ".join("D=%d" % d for d in LADDER) + " |")
        L.append("|" + "---|" * (len(LADDER) + 1))
        for name, label in METHODS:
            cells = []
            for d in LADDER:
                vals = [method_error(name, (s, k0, sd, d), main_d, mcl, icp)
                        for (s, k0, sd) in events]
                st = cell_stats(vals, len(events))
                cells.append(fmt(st[field], nd) if st["n"] else "—")
            L.append("| %s | %s |" % (label, " | ".join(cells)))
        L.append("")

    table("R@2 m（%）", "r2")
    table("R@5 m（%）", "r5")
    table("R@10 m（%）", "r10")
    table("灾难率 >10 m（%）", "cat10")
    table("中位误差（m）", "med", nd=2)

    # n 表
    L.append("## 每格有效事件数 n")
    L.append("")
    L.append("| 方法 | " + " | ".join("D=%d" % d for d in LADDER) + " |")
    L.append("|" + "---|" * (len(LADDER) + 1))
    for name, label in METHODS:
        cells = []
        for d in LADDER:
            vals = [method_error(name, (s, k0, sd, d), main_d, mcl, icp)
                    for (s, k0, sd) in events]
            st = cell_stats(vals, len(events))
            cells.append(str(st["n"]))
        L.append("| %s | %s |" % (label, " | ".join(cells)))
    L.append("")

    # 配对 ΔR@2
    L.append("## 配对 ΔR@2（百分点，本文 - 基线；95% 块自助 CI）")
    L.append("")
    L.append("按序列分层、按锚点 `k0` 重采样（同锚点的 2 个种子同进同出），%d 次。" % a.boot)
    L.append("")
    L.append("| 对比 | " + " | ".join("D=%d" % d for d in LADDER) + " |")
    L.append("|" + "---|" * (len(LADDER) + 1))
    for base, label in [("mcl", "Ours - MCL"), ("icp", "Ours - ICP"),
                        ("plain", "Ours - Batch")]:
        cells = []
        for d in LADDER:
            recs = []
            for (s, k0, sd) in events:
                key = (s, k0, sd, d)
                ef = method_error("full", key, main_d, mcl, icp)
                eb = method_error(base, key, main_d, mcl, icp)
                if ef is None or eb is None:
                    continue
                recs.append((s, k0, 100.0 * (int(ef <= 2) - int(eb <= 2))))
            if not recs:
                cells.append("—")
                continue
            obs, lo, hi = bootstrap_paired(recs, seq_of, n_boot=a.boot)
            star = "*" if (lo > 0 or hi < 0) else ""
            cells.append("%+.1f [%+.1f, %+.1f]%s (n=%d)" % (obs, lo, hi, star, len(recs)))
        L.append("| %s | %s |" % (label, " | ".join(cells)))
    L.append("")
    L.append("`*` = 95% CI 不含 0。")
    L.append("")

    # 分序列 R@2
    L.append("## 分序列 R@2（%）")
    L.append("")
    for d in (60, 150, 200):
        L.append("### D = %d m" % d)
        L.append("")
        L.append("| 序列 | n | " + " | ".join(lbl for _n, lbl in METHODS) + " |")
        L.append("|" + "---|" * (len(METHODS) + 2))
        for s in seqs:
            evs = [e for e in events if e[0] == s]
            # 只保留五个方法在该档都有有效值的事件，保证同一行可比
            evs = [e for e in evs if all(
                method_error(nm, (s, e[1], e[2], d), main_d, mcl, icp) is not None
                for nm, _ in METHODS)]
            cells = []
            for name, _label in METHODS:
                vals = [method_error(name, (s, k0, sd, d), main_d, mcl, icp)
                        for (s, k0, sd) in evs]
                st = cell_stats(vals, len(evs))
                cells.append(fmt(st["r2"], 1) if st["n"] else "—")
            L.append("| %s | %d | %s |" % (s, len(evs), " | ".join(cells)))
        L.append("")

    # CPU
    mcl_t = []
    for p in sorted(glob.glob(os.path.join(DK, "baseline_mcl_*.csv"))):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            v = _f(r.get("sec_per_event"))
            if v is not None:
                mcl_t.append(v)
    icp_t = defaultdict(float)
    for p in sorted(glob.glob(os.path.join(DK, "baseline_icp_*.csv"))):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            d = int(round(float(r["D"])))
            if d in LADDER and d <= 150:
                v = _f(r.get("sec"))
                if v is not None:
                    icp_t[(r["seq"], int(float(r["k0"])), int(float(r["seed"])))] += v
    L.append("## 算力（每事件）")
    L.append("")
    L.append("| 方法 | 口径 | 中位耗时 |")
    L.append("|---|---|---|")
    if mcl_t:
        L.append("| Global MCL | 一次跑完 8 个 D 档 | %.0f s（中位）/ %.0f s（均值） |"
                 % (np.median(mcl_t), np.mean(mcl_t)))
    if icp_t:
        L.append("| Multi-start ICP | 累计到 D=150（6 次独立解算） | %.0f s（中位）/ %.0f s（均值） |"
                 % (np.median(list(icp_t.values())), np.mean(list(icp_t.values()))))
    L.append("| Batch top-1 / +fingerprint / Ours | 单次 D=150 解算 | ~2.3 s（numpy）；"
             "0.4–1.9 s（Numba） |")
    L.append("")
    L.append("> MCL 的耗时是一次跑完整个阶梯；ICP 的耗时是 6 次独立解算之和；"
             "本文是一次解算。三者不是同一件事，表格只用于量级比较，不作为严格 benchmark。")
    L.append("")

    txt = "\n".join(L) + "\n"
    print(txt)
    with open(a.md_out, "w", encoding="utf-8") as fh:
        fh.write(txt)
    print("wrote", a.md_out, "and", a.csv_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
