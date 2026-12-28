# -*- coding: utf-8 -*-
"""reproduce_tables.py —— 从逐事件结果表重建论文主表（Table 3/4/6/9）与图 4/5 的关键数字

只读 `data/kitti/` 下的逐事件文件，不依赖 KITTI 原始数据，也不需要重跑搜索。
输出一份 markdown（默认写到 `reproduce_tables_output.md`），并把每个数字与论文
刊出的值比较，打印 PASS/FAIL。

用法（在 release 根目录）：
    python tools/reproduce_tables.py
    python tools/reproduce_tables.py --out reproduce_tables_output.md
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DK = os.path.join(ROOT, "data", "kitti")
SEQS = ["00", "05", "06", "07", "09", "10"]
THS = (1, 2, 5, 10)


# ------------------------------------------------------------------ 读入

def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def key_of(r):
    return (str(r["seq"]).zfill(2), int(float(r["k0"])), int(float(r["seed"])))


def load_set(name):
    return {key_of(r) for r in read_csv(os.path.join(DK, name))}


def fineladder(seq, odo):
    suf = "" if odo == "sim" else "_oxts"
    rows = read_csv(os.path.join(DK, "closed_loop_%s%s_dense_fineladder_rows.csv" % (seq, suf)))
    for r in rows:
        r["seq"] = seq
    return rows


def rung_scan(seq, tag="729"):
    return read_csv(os.path.join(DK, "rung_scan%s_%s.csv" % (tag, seq)))


def opal_top1(seq):
    return {int(float(r["frame_index"])): float(r["top1_dist"])
            for r in read_csv(os.path.join(DK, "opal", "results_%s.csv" % seq))}


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100 * (c - h), 100 * (c + h))


def auc(pos, neg):
    pos = [x for x in pos if x is not None and math.isfinite(x)]
    neg = [x for x in neg if x is not None and math.isfinite(x)]
    if not pos or not neg:
        return float("nan")
    allv = pos + neg
    order = sorted(range(len(allv)), key=lambda i: allv[i])
    ranks = [0.0] * len(allv)
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[order[j + 1]] == allv[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = 0.5 * (i + j) + 1
        i = j + 1
    rp = sum(ranks[:len(pos)])
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


# ------------------------------------------------------------------ 检查器

class Checker:
    def __init__(self):
        self.n_ok = 0
        self.fails = []

    def eq(self, label, got, want, tol=0.051):
        if isinstance(want, float) and math.isnan(want):
            ok = got is None or (isinstance(got, float) and math.isnan(got))
        elif isinstance(got, (int, float)) and isinstance(want, (int, float)):
            ok = abs(float(got) - float(want)) <= tol
        else:
            ok = got == want
        if ok:
            self.n_ok += 1
        else:
            self.fails.append((label, got, want))
        return ok


# ------------------------------------------------------------------ Table 3

T3_EXPECT = {
    # seq: n, decl%, R1, R2, R5, R10, false%, abstain%, medD, meanD
    "00": (290, 99, 70.7, 92.8, 95.5, 95.5, 5.9, 1, 60, 76),
    "05": (170, 92, 28.8, 78.8, 84.7, 84.7, 12.9, 8, 90, 95),
    "06": (46, 33, 21.7, 23.9, 23.9, 23.9, 8.7, 67, 130, 125),
    "07": (59, 100, 59.3, 98.3, 98.3, 98.3, 1.7, 0, 40, 51),
    "09": (68, 94, 7.4, 55.9, 77.9, 88.2, 38.2, 6, 130, 128),
    "10": (52, 100, 48.1, 69.2, 94.2, 96.2, 30.8, 0, 75, 92),
    "All": (685, 92, 48.0, 79.7, 86.4, 87.6, 12.6, 8, 75, 86),
}


def table3(ck):
    ev = load_set("dense685_events.csv")
    rows = []
    for s in SEQS:
        rows += [r for r in fineladder(s, "sim") if key_of(r) in ev]
    out = ["## Table 3 (685 events, simulated odometry)", "",
           "| Seq. | n | Decl.% | R@1 | R@2 | R@5 | R@10 | False% | Abst.% | Med.D | Mean.D |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for label in SEQS + ["All"]:
        sub = rows if label == "All" else [r for r in rows if r["seq"] == label]
        n = len(sub)
        dec = [r for r in sub if int(float(r["declared"])) == 1]
        err = [float(r["err_lock"]) for r in dec]
        rec = [100 * sum(1 for e in err if e <= t) / n for t in THS]
        false = 100 * sum(1 for e in err if e > 2) / n
        abst = 100 * (n - len(dec)) / n
        Dd = [float(r["D_stop"]) for r in dec]
        med, mean = statistics.median(Dd), statistics.mean(Dd)
        got = (n, round(100 * len(dec) / n), round(rec[0], 1), round(rec[1], 1),
               round(rec[2], 1), round(rec[3], 1), round(false, 1), round(abst),
               med, round(mean))
        want = T3_EXPECT[label]
        for name, g, w in zip(("n", "decl", "R1", "R2", "R5", "R10", "false", "abst", "medD", "meanD"),
                              got, want):
            ck.eq("T3 %s %s" % (label, name), g, w)
        out.append("| %s | %d | %d | %.1f | %.1f | %.1f | %.1f | %.1f | %d | %.0f | %.0f |"
                   % ((label,) + got))
    # all-event mean (text in caption)
    D_all = [float(r["D_stop"]) if int(float(r["declared"])) == 1 else 250.0 for r in rows]
    out += ["", "All-event (abstentions at 250 m): median %.0f m, mean %.0f m."
            % (statistics.median(D_all), statistics.mean(D_all)), ""]
    ck.eq("T3 caption pooled all-event mean", round(statistics.mean(D_all)), 99)
    return "\n".join(out)


# ------------------------------------------------------------------ Table 4

T4_EXPECT = {
    "00": (16, 81.2), "05": (16, 75.0), "06": (12, 33.3),
    "07": (12, 100.0), "09": (14, 78.6), "10": (14, 64.3), "All": (84, 72.6),
}


def table4(ck):
    ev = load_set("sparse84_events.csv")
    by = {}
    for s in SEQS:
        for r in rung_scan(s, "84"):
            k = key_of(r)
            if k in ev:
                by.setdefault(k, []).append(r)
    res = {}
    for s in SEQS + ["All"]:
        keys = [k for k in by if s == "All" or k[0] == s]
        ok = 0
        for k in keys:
            rs = sorted(by[k], key=lambda r: float(r["D"]))
            hit = False
            for r in rs:
                a, m = fnum(r["agree_t"]), fnum(r["margin_n"])
                if a is not None and m is not None and a <= 6.0 and m >= 0.03:
                    e = fnum(r["err_lock"])
                    hit = e is not None and e <= 2.0
                    break
            ok += hit
        n = len(keys)
        lo, hi = wilson(ok, n)
        res[s] = (n, 100 * ok / n, lo, hi)
        ck.eq("T4 %s n" % s, n, T4_EXPECT[s][0])
        ck.eq("T4 %s R@2" % s, round(res[s][1], 1), T4_EXPECT[s][1])
    out = ["## Table 4 (sparse 84 vs dense 685, R@2, 95% Wilson)", "",
           "| Seq. | n | R@2 | 95% CI |", "|---|---|---|---|"]
    for s in SEQS + ["All"]:
        n, p, lo, hi = res[s]
        out.append("| %s | %d | %.1f | [%.1f, %.1f] |" % (s, n, p, lo, hi))
    out.append("")
    return "\n".join(out)


# ------------------------------------------------------------------ Table 6 / Table 9

def _paired(odo):
    v44 = load_set("val44_events.csv")
    per = {}
    for s in SEQS:
        of = opal_top1(s)
        rows = {}
        for r in fineladder(s, odo):
            k = key_of(r)
            if k[2] != 1 or k[0] != s:
                continue
            if k[1] in of and k not in v44:
                rows[k[1]] = r
        if rows:
            ks = sorted(rows)
            per[s] = dict(ks=ks, rows=[rows[k] for k in ks],
                          opal=[of[k] for k in ks])
    return per


T6_EXPECT = {
    "00": (145, 72.4, 93.1, 95.2, 95.2, 0.66, 22.8, 56.6, 68.3, 69.0, 1.71),
    "05": (85, 30.6, 77.6, 84.7, 84.7, 1.13, 31.8, 75.3, 90.6, 91.8, 1.30),
    "06": (23, 26.1, 26.1, 26.1, 26.1, 0.77, 17.4, 52.2, 82.6, 87.0, 1.90),
    "07": (30, 56.7, 100.0, 100.0, 100.0, 0.91, 40.0, 60.0, 63.3, 63.3, 1.37),
    "09": (34, 8.8, 58.8, 79.4, 88.2, 1.78, 23.5, 47.1, 88.2, 88.2, 2.16),
    "10": (26, 38.5, 69.2, 92.3, 96.2, 1.36, 15.4, 42.3, 76.9, 80.8, 2.05),
    "All": (343, 48.7, 80.2, 86.6, 87.8, 0.96, 25.7, 59.2, 77.0, 78.1, 1.62),
}


def table6(ck):
    per = _paired("sim")
    out = ["## Table 6 (OPAL comparison, 343 anchors, simulated odometry)", "",
           "| Seq. (n) | Ours R@1/2/5/10 | Ours med.err | OPAL R@1/2/5/10 | OPAL med.err |",
           "|---|---|---|---|---|"]
    allo, alld, alle = [], [], []
    for s in SEQS:
        d = per[s]
        n = len(d["ks"])
        dec = [int(float(r["declared"])) == 1 for r in d["rows"]]
        err = [float(r["err_lock"]) for r in d["rows"]]
        ours = [100 * sum(1 for a, e in zip(dec, err) if a and e <= t) / n for t in THS]
        op = [100 * sum(1 for e in d["opal"] if e <= t) / n for t in THS]
        mo = statistics.median([e for a, e in zip(dec, err) if a])
        mp = statistics.median(d["opal"])
        want = T6_EXPECT[s]
        got = (n, *[round(x, 1) for x in ours], round(mo, 2),
               *[round(x, 1) for x in op], round(mp, 2))
        for i, (g, w) in enumerate(zip(got, want)):
            ck.eq("T6 %s f%d" % (s, i), g, w)
        out.append("| %s (%d) | %.1f / %.1f / %.1f / %.1f | %.2f | %.1f / %.1f / %.1f / %.1f | %.2f |"
                   % (s, n, *ours, mo, *op, mp))
        allo += d["opal"]; alld += dec; alle += err
    n = len(allo)
    ours = [100 * sum(1 for a, e in zip(alld, alle) if a and e <= t) / n for t in THS]
    op = [100 * sum(1 for e in allo if e <= t) / n for t in THS]
    mo = statistics.median([e for a, e in zip(alld, alle) if a])
    mp = statistics.median(allo)
    want = T6_EXPECT["All"]
    got = (n, *[round(x, 1) for x in ours], round(mo, 2), *[round(x, 1) for x in op], round(mp, 2))
    for i, (g, w) in enumerate(zip(got, want)):
        ck.eq("T6 All f%d" % i, g, w)
    out.append("| **All (%d)** | %.1f / %.1f / %.1f / %.1f | %.2f | %.1f / %.1f / %.1f / %.1f | %.2f |"
               % (n, *ours, mo, *op, mp))
    out.append("")
    return "\n".join(out)


T9_EXPECT = {
    "00": (145, 90.3, 97.9, 97.9, 0.542, 0.584),
    "05": (84, 72.6, 79.8, 79.8, 0.732, 0.562),
    "06": (23, 26.1, 26.1, 26.1, 0.885, 0.869),
    "07": (29, 100.0, 100.0, 100.0, float("nan"), float("nan")),
    "09": (34, 52.9, 79.4, 97.1, 0.260, 0.576),
    "10": (26, 65.4, 92.3, 92.3, 0.693, 0.693),
    "All": (341, 76.8, 86.5, 88.3, 0.624, 0.685),
}


def table9(ck):
    per = _paired("oxts")
    out = ["## Table 9 (real OXTS, 341 events)", "",
           "| Seq. | n | R@2 | R@5 | R@10 | AUC(margin_n) | AUC(-agree_t) |",
           "|---|---|---|---|---|---|---|"]
    alle, allm, alla, allok = [], [], [], []
    for s in SEQS:
        d = per[s]
        n = len(d["ks"])
        dec = [int(float(r["declared"])) == 1 for r in d["rows"]]
        err = [float(r["err_lock"]) for r in d["rows"]]
        r2, r5, r10 = [100 * sum(1 for a, e in zip(dec, err) if a and e <= t) / n
                       for t in (2, 5, 10)]
        pos = [i for i, e in enumerate(err) if e <= 2]
        neg = [i for i, e in enumerate(err) if e > 2]
        am = auc([float(d["rows"][i]["margin_n"]) for i in pos],
                 [float(d["rows"][i]["margin_n"]) for i in neg])
        aa = auc([-float(d["rows"][i]["agree_t"]) for i in pos],
                 [-float(d["rows"][i]["agree_t"]) for i in neg])
        want = T9_EXPECT[s]
        got = (n, round(r2, 1), round(r5, 1), round(r10, 1),
               None if math.isnan(am) else round(am, 3),
               None if math.isnan(aa) else round(aa, 3))
        for i, (g, w) in enumerate(zip(got, want)):
            if isinstance(w, float) and math.isnan(w):
                ck.eq("T9 %s f%d" % (s, i), g is None or (isinstance(g, float) and math.isnan(g)), True)
            else:
                ck.eq("T9 %s f%d" % (s, i), g, w, tol=0.001 if i >= 4 else 0.051)
        fmt = lambda v: "--" if v is None else "%.3f" % v
        out.append("| %s | %d | %.1f | %.1f | %.1f | %s | %s |"
                   % (s, n, r2, r5, r10, fmt(got[4]), fmt(got[5])))
        alle += err; allm += [float(r["margin_n"]) for r in d["rows"]]
        alla += [float(r["agree_t"]) for r in d["rows"]]; allok += dec
    n = len(alle)
    r2, r5, r10 = [100 * sum(1 for a, e in zip(allok, alle) if a and e <= t) / n
                   for t in (2, 5, 10)]
    pos = [i for i, e in enumerate(alle) if e <= 2]
    neg = [i for i, e in enumerate(alle) if e > 2]
    am = auc([allm[i] for i in pos], [allm[i] for i in neg])
    aa = auc([-alla[i] for i in pos], [-alla[i] for i in neg])
    want = T9_EXPECT["All"]
    for i, (g, w) in enumerate(zip((n, round(r2, 1), round(r5, 1), round(r10, 1),
                                    round(am, 3), round(aa, 3)), want)):
        ck.eq("T9 All f%d" % i, g, w, tol=0.001 if i >= 4 else 0.051)
    out.append("| **All** | %d | %.1f | %.1f | %.1f | %.3f | %.3f |" % (n, r2, r5, r10, am, aa))
    out.append("")
    return "\n".join(out)


# ------------------------------------------------------------------ Fig. 4 default point

def fig4_default(ck):
    ev = load_set("dense685_events.csv")
    best = {}
    for s in SEQS:
        for r in rung_scan(s, "729"):
            k = key_of(r)
            if k not in ev:
                continue
            a, m = fnum(r["agree_t"]), fnum(r["margin_n"])
            if a is not None and m is not None and a <= 6.0 and m >= 0.03:
                D = float(r["D"])
                if k not in best or D < best[k][0]:
                    best[k] = (D, fnum(r["err_lock"]))
    n = len(ev)
    dec = len(best)
    correct = sum(1 for D, e in best.values() if e is not None and e <= 2)
    out = ["## Fig. 4 default point (rule agree_t<=6 m, margin_n>=0.03, rung scan, 685 events)", "",
           "coverage (declared) %.1f%%, correct %.1f%%, false %.1f%%, abstain %.1f%%, "
           "conditional risk %.1f%%, median D %.0f m"
           % (100 * dec / n, 100 * correct / n, 100 * (dec - correct) / n,
              100 * (n - dec) / n, 100 * (dec - correct) / dec,
              statistics.median([v[0] for v in best.values()])), ""]
    ck.eq("Fig4 coverage", round(100 * dec / n, 1), 92.3)
    ck.eq("Fig4 correct", round(100 * correct / n, 1), 79.7)
    ck.eq("Fig4 false", round(100 * (dec - correct) / n, 1), 12.6)
    ck.eq("Fig4 abstain", round(100 * (n - dec) / n, 1), 7.7)
    ck.eq("Fig4 cond risk", round(100 * (dec - correct) / dec, 1), 13.6)
    ck.eq("Fig4 median D", statistics.median([v[0] for v in best.values()]), 75)
    return "\n".join(out)


# ------------------------------------------------------------------ Fig. 5 rung curves

def fig5_curves(ck):
    ev = load_set("fixed694_events.csv")
    out = ["## Fig. 5 fixed-distance rung curves (694 events, recall %)", ""]
    # pooled
    by = {}
    for s in SEQS:
        for r in rung_scan(s, "729"):
            k = key_of(r)
            if k in ev:
                by.setdefault(float(r["D"]), []).append(r)
    Ds = sorted(by)
    out += ["| D (m) | n | R@2 | R@5 |", "|---|---|---|---|"]
    for d in Ds:
        rows = by[d]
        n = len(rows)
        r2 = 100 * sum(1 for r in rows if fnum(r["err_lock"]) is not None
                       and fnum(r["err_lock"]) <= 2.0) / n
        r5 = 100 * sum(1 for r in rows if fnum(r["err_lock"]) is not None
                       and fnum(r["err_lock"]) <= 5.0) / n
        out.append("| %.0f | %d | %.1f | %.1f |" % (d, n, r2, r5))
    # seq00
    out += ["", "seq00 (290 events):", "",
            "| D (m) | n | R@1 | R@5 | R@10 |", "|---|---|---|---|---|"]
    by0 = {}
    for r in rung_scan("00", "729"):
        if key_of(r) in ev:
            by0.setdefault(float(r["D"]), []).append(r)
    for d in sorted(by0):
        rows = by0[d]
        n = len(rows)
        vals = [100 * sum(1 for r in rows if fnum(r["err_lock"]) is not None
                          and fnum(r["err_lock"]) <= t) / n for t in (1, 5, 10)]
        out.append("| %.0f | %d | %.1f | %.1f | %.1f |" % (d, n, *vals))
    out.append("")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rebuild main tables from per-event files")
    ap.add_argument("--out", default=os.path.join(ROOT, "reproduce_tables_output.md"))
    a = ap.parse_args(argv)

    ck = Checker()
    parts = [
        "# Reproduce main tables (release)",
        "",
        "Generated by `tools/reproduce_tables.py` from the per-event files in `data/kitti/`.",
        "Each number is compared with the published value; PASS/FAIL is printed to the console.",
        "",
        table3(ck), table4(ck), table6(ck), table9(ck), fig4_default(ck), fig5_curves(ck),
    ]
    text = "\n".join(parts)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("wrote", a.out)
    print("checks passed: %d, failed: %d" % (ck.n_ok, len(ck.fails)))
    for lab, got, want in ck.fails:
        print("  FAIL %-28s got=%r want=%r" % (lab, got, want))
    return 0 if not ck.fails else 1


if __name__ == "__main__":
    sys.exit(main())
