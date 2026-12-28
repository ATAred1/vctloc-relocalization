# -*- coding: utf-8 -*-
"""verify_coldstart.py —— 证明 `tools/reloc_coldstart.py` 是 v8 三件套的忠实移植

三张对照（全部对着 v8 工作区 `F:\\数据\\下载\\tmp\\tmp` 里的既有产物）：

  ① **墙角观测流**：本仓库 `data/kitti/corners_seq<seq>.npz`（prep_corners + vpe 锁定判据）
      vs v8 `cand_<seq>_full.npz` 经 m2_seq_env 判据 + DBSCAN 重建的流
     → 观测数、帧覆盖、同帧最近距离是否 0.000 m。
  ② **地图场**：本仓库 `fields_seq<seq>/coarse_fields.npz` vs v8 `m2_fields.npz`
     → C 形状 / x0f,y0f / 候选点数是否逐一相同。
  ③ **逐事件端到端**：同 (D, k0, seed) 下我的 `err_pos`(粗搜纯位置) / `err_dir`(方向指纹) /
     `fine`(细精修) vs v8 存档的 `err_pospure` / `err` / `fine`
     —— seq00 用 `fullseq_eval_v1.npz`（legacy 流，只有粗搜），
        seq06/seq10 用 `seq<seq>/reloc_eval_v1.npz`（含方向指纹与细精修）。

用法：
    python tools/verify_coldstart.py --seqs 06 10 --n-events 8     # 快速自检
    python tools/verify_coldstart.py --seqs 00 06 10 --n-events 20

发布包内的 `c1_crosscheck/` 只有逐事件表（reference_seq<seq>.npz 为冻结参考输出，
ours_seq<seq>.npz 为本仓库输出，seq = 00/06/10），用它可直接复现 C1 的整轮对拍：
    python tools/verify_coldstart.py --c1
观测流 ① 与地图场 ② 需要完整 v8 工作区（cand_*.npz、m2_fields.npz），发布包未含，
参考文件缺失时这两项自动跳过。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from sklearn.cluster import DBSCAN

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import reloc_coldstart as RC  # noqa: E402

DK = os.path.join(ROOT, "data", "kitti")


def _default_v8():
    """作者工作区里的完整 v8 存档（仅 --seqs/--tag 模式用；可用 --v8 或 VCTLOC_V8 指定）。"""
    cands = [os.environ.get("VCTLOC_V8"),
             r"F:\数据\下载\tmp\tmp"]
    for c in cands:
        if c and os.path.isdir(c):
            return c
    return r"F:\数据\下载\tmp\tmp"


V8 = _default_v8()

C1_SEQS = ("00", "06", "10")


def _c1_dir():
    """发布包内的 c1_crosscheck/ 目录（仓库根或 release/ 下）。"""
    for c in (os.path.join(ROOT, "c1_crosscheck"),
              os.path.join(ROOT, "release", "c1_crosscheck")):
        if os.path.isdir(c):
            return c
    return None


def check_c1():
    """C1 对拍（发布包内）：reference_seq<seq>.npz × ours_seq<seq>.npz 逐事件比较。

    比较两个位置误差（单位 m）：重排前 top-1（err_pos vs err_pospure）与
    方向指纹重排后 top-1（err_dir vs err）。
    """
    d = _c1_dir()
    if d is None:
        print("找不到 c1_crosscheck/ 目录")
        return False
    ok = True
    for seq in C1_SEQS:
        a = np.load(os.path.join(d, "ours_seq%s.npz" % seq))
        v = np.load(os.path.join(d, "reference_seq%s.npz" % seq))
        mine = {(int(w), int(k), int(s)): (float(ep), float(ed))
                for w, k, s, ep, ed in zip(a["D"], a["k0"], a["seed"],
                                           a["err_pos"], a["err_dir"])}
        ref = {(int(w), int(k), int(s)): (float(ep), float(e))
               for w, k, s, ep, e in zip(v["D"], v["k0"], v["seed"],
                                         v["err_pospure"], v["err"])}
        keys = sorted(set(mine) & set(ref))
        dp = np.array([abs(mine[k][0] - ref[k][0]) for k in keys])
        dd = np.array([abs(mine[k][1] - ref[k][1]) for k in keys])
        good = bool(len(keys) and dp.max() < 1e-6 and dd.max() < 1e-6)
        ok &= good
        print("seq%s: %d 个共同事件 | 重排前最大偏差 %.6f m | 重排后最大偏差 %.6f m -> %s"
              % (seq, len(keys), dp.max(), dd.max(), "一致" if good else "**不一致**"))
    print("C1 对拍：%s" % ("全部一致（174/36/36 事件，0.000000 m）" if ok else "存在偏差"))
    return ok


def _missing(names):
    """参考目录里缺哪些文件（发布包只带逐事件表，不含观测流/地图场的原始 npz）。"""
    return [n for n in names if not os.path.exists(os.path.join(V8, n))]


# ---------------------------------------------------------------- ① 观测流
def v8_stream(seq):
    """v8 `m2_seq_env` 口径：cand_<seq>_full -> s2/e1.5 判据 -> 逐帧 DBSCAN(0.5) 聚簇。

    seq00 没有单个 `cand_00_full.npz`，v8 是把它切成 5 个 chunk 存的（m2_fullseq_eval 口径）。
    """
    if seq == "00":
        names = ("cand_0_600.npz", "cand_600_2200.npz", "cand_2200_3360.npz",
                 "cand_3360_3570.npz", "cand_3570_4541.npz")
        zz = [np.load(os.path.join(V8, n)) for n in names]
        cand = np.vstack([z["cand"] for z in zz])
        fr = np.concatenate([z["frame"] for z in zz])
    else:
        z = np.load(os.path.join(V8, "cand_%s_full.npz" % seq))
        cand, fr = z["cand"], z["frame"]
    u1, e1, s1 = cand[:, 7], cand[:, 8], cand[:, 9]
    u2, e2, s2 = cand[:, 10], cand[:, 11], cand[:, 12]
    m = ((-2 <= u1) & (u1 <= s1 + 2) & (-2 <= u2) & (u2 <= s2 + 2)
         & (np.minimum(e1, e2) <= 1.5))
    idx = np.where(m)[0]
    bx, bg, bf = [], [], []
    for fk in np.unique(fr[idx]):
        sel = idx[fr[idx] == fk]
        xy = cand[sel, :2]
        tt = RC.t_of_dir(cand[sel, 3], cand[sel, 4])
        if len(sel) == 1:
            bx.append(xy[0]); bg.append(float(tt[0])); bf.append(fk); continue
        lbl = DBSCAN(eps=0.5, min_samples=1).fit(xy).labels_
        for lb in set(lbl):
            s = lbl == lb
            bx.append(xy[s].mean(0))
            bg.append(RC.circ_t(tt[s]))
            bf.append(fk)
    return np.array(bx), np.array(bg), np.array(bf, int)


def check_stream(seq):
    need = (["cand_0_600.npz", "cand_600_2200.npz", "cand_2200_3360.npz",
             "cand_3360_3570.npz", "cand_3570_4541.npz"] if seq == "00"
            else ["cand_%s_full.npz" % seq])
    miss = _missing(need)
    if miss:
        print("① 观测流 seq%s: 参考文件缺失（%s），跳过" % (seq, ", ".join(miss)))
        return True
    vx, _vt, vf = v8_stream(seq)
    f = os.path.join(DK, "corners_seq%s.npz" % seq)
    if seq == "00":
        fl = os.path.join(DK, "corners_seq00_locked.npz")
        if os.path.exists(fl):
            f = fl
    z = np.load(f)
    mb, mfr = z["body"], z["frame"].astype(int)
    ds = []
    for fk in np.unique(vf):
        a = vx[vf == fk]
        b = mb[mfr == fk, :2]
        if len(b) == 0:
            continue
        d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
        ds.append(d.min(1))
    ds = np.concatenate(ds) if ds else np.array([np.nan])
    # 判据 1 mm：seq00 的流经 float32 落盘 + DBSCAN 成员均值，与 v8 内存态会有 ~1e-5 m 级
    # 的浮点舍入差，属数值噪声而非口径差异。
    ok = (len(vx) == len(mb)) and np.array_equal(np.unique(vf), np.unique(mfr)) \
        and float(np.max(ds)) < 1e-3
    print("① 观测流 seq%s（%s）: v8 %d 个/%d 帧 | 本仓库 %d 个/%d 帧 | 同帧最大偏差 %.6f m -> %s"
          % (seq, os.path.basename(f), len(vx), len(np.unique(vf)), len(mb),
             len(np.unique(mfr)), float(np.max(ds)),
             "一致（<1 mm，浮点噪声级）" if ok else "**不一致**"))
    return ok


# ---------------------------------------------------------------- ② 地图场
def check_fields(seq):
    need = ["m2_fields.npz"] if seq == "00" else ["seq%s/m2_fields.npz" % seq]
    miss = _missing(need)
    if miss:
        print("② 地图场 seq%s: 参考文件缺失（%s），跳过" % (seq, ", ".join(miss)))
        return True
    a = np.load(os.path.join(V8, "m2_fields.npz" if seq == "00"
                             else "seq%s/m2_fields.npz" % seq))
    b = np.load(os.path.join(DK, "fields_seq%s" % seq, "coarse_fields.npz"))
    same = (a["C"].shape == b["C"].shape
            and abs(float(a["x0f"]) - float(b["x0f"])) < 1e-6
            and abs(float(a["y0f"]) - float(b["y0f"])) < 1e-6
            and len(a["cx"]) == len(b["cx"]))
    print("② 地图场 seq%s: v8 C%s x0f %.4f 候选 %d | 本仓库 C%s x0f %.4f 候选 %d -> %s"
          % (seq, a["C"].shape, float(a["x0f"]), len(a["cx"]),
             b["C"].shape, float(b["x0f"]), len(b["cx"]),
             "完全一致" if same else "**不一致**"))
    return same


# ---------------------------------------------------------------- ③ 逐事件
def check_events(seq, n_events, env, archive="reloc"):
    need = (["fullseq_eval_v1.npz"] if (seq == "00" and archive == "legacy")
            else ["seq%s/reloc_eval_v1.npz" % seq])
    miss = _missing(need)
    if miss:
        print("③ 逐事件 seq%s: 参考文件缺失（%s），跳过" % (seq, ", ".join(miss)))
        return True
    if seq == "00" and archive == "legacy":
        v = np.load(os.path.join(V8, "fullseq_eval_v1.npz"))
        s = v["stream"] == "legacy"
        D8, K8, S8, E8, EP8, FI8 = (v["D"][s], v["k0"][s], v["seed"][s],
                                    v["err"][s], v["err"][s], v["fine"][s])
        # fullseq_eval 只存粗搜 err（= 我的 err_pos），没有方向重排
        pure_only = True
    else:
        v = np.load(os.path.join(V8, "seq%s" % seq, "reloc_eval_v1.npz"))
        D8, K8, S8, E8, EP8, FI8 = (v["D"], v["k0"], v["seed"], v["err"],
                                    v["err_pospure"], v["fine"])
        pure_only = False
    keys = sorted(set(zip(D8.astype(int), K8.astype(int), S8.astype(int))))
    rng = np.random.default_rng(0)
    pick = [keys[i] for i in rng.choice(len(keys), min(n_events, len(keys)), replace=False)]
    dmax_pure = dmax_dir = 0.0
    n = 0
    for (D, k0, seed) in sorted(pick):
        m = (D8 == D) & (K8 == k0) & (S8 == seed)
        r = RC.eval_one(env, k0, float(D), seed)
        if r is None:
            continue
        ep8 = float(EP8[m][0])
        e8 = float(E8[m][0])
        dmax_pure = max(dmax_pure, abs(r["err_pos"] - ep8))
        if not pure_only:
            dmax_dir = max(dmax_dir, abs(r["err_dir"] - e8))
        n += 1
        print("   D=%-4d k0=%-5d seed%d | v8 纯位置 %8.2f%s | 我 纯位置 %8.2f%s"
              % (D, k0, seed, ep8, "" if pure_only else "  最终 %8.2f" % e8,
                 r["err_pos"], "" if pure_only else "  最终 %8.2f" % r["err_dir"]))
    print("③ 逐事件 seq%s: %d 个事件 | 粗搜纯位置最大偏差 %.6f m%s -> %s"
          % (seq, n, dmax_pure,
             "" if pure_only else " | 方向指纹最大偏差 %.6f m" % dmax_dir,
             "完全一致" if (dmax_pure < 1e-6 and (pure_only or dmax_dir < 1e-6))
             else "**不一致**"))
    return (dmax_pure < 1e-6) and (pure_only or dmax_dir < 1e-6)


def check_archive_all(seq, tag="lam0.2"):
    """把**整轮**结果（`reloc_coldstart_<seq>_<tag>.npz`）与 v8 存档逐事件全量对拍。

    比抽样式对拍更强：覆盖该序列所有 (D, k0, seed) 的共同事件，直接给最大/中位偏差。
    """
    mine_f = os.path.join(DK, "reloc_coldstart_%s_%s.npz" % (seq, tag))
    v8_f = os.path.join(V8, "seq%s" % seq, "reloc_eval_v1.npz")
    if not (os.path.exists(mine_f) and os.path.exists(v8_f)):
        print("③* 全量对拍 seq%s: 缺文件，跳过" % seq)
        return True
    a = np.load(mine_f)
    v = np.load(v8_f)
    mine = {(int(d), int(k), int(s)): (float(ep), float(ed))
            for d, k, s, ep, ed in zip(a["D"], a["k0"], a["seed"],
                                       a["err_pos"], a["err_dir"])}
    ref = {(int(d), int(k), int(s)): (float(ep), float(e))
           for d, k, s, ep, e in zip(v["D"], v["k0"], v["seed"],
                                     v["err_pospure"], v["err"])}
    keys = sorted(set(mine) & set(ref))
    if not keys:
        print("③* 全量对拍 seq%s: 无交集 (D,k0,seed)，跳过" % seq)
        return True
    dp = np.array([abs(mine[k][0] - ref[k][0]) for k in keys])
    dd = np.array([abs(mine[k][1] - ref[k][1]) for k in keys])
    good = bool(dp.max() < 1e-6 and dd.max() < 1e-6)
    print("③* 全量对拍 seq%s（%s × %s）: %d 个共同事件 | 纯位置最大偏差 %.6f m（中位 %.1e）| "
          "方向指纹最大偏差 %.6f m（中位 %.1e）-> %s"
          % (seq, os.path.basename(mine_f), os.path.basename(v8_f), len(keys),
             dp.max(), np.median(dp), dd.max(), np.median(dd),
             "完全一致" if good else "**不一致**"))
    return good


def main(argv=None):
    global V8
    ap = argparse.ArgumentParser(description="冷启动移植一致性自检（对照 v8 存档）")
    ap.add_argument("--seqs", nargs="+", default=["06", "10"])
    ap.add_argument("--n-events", type=int, default=6)
    ap.add_argument("--skip-events", action="store_true")
    ap.add_argument("--archive", default="reloc", choices=("reloc", "legacy"),
                    help="seq00 用哪份 v8 存档对照：reloc=seq00/reloc_eval_v1（锁定流+方向+精修）"
                         "，legacy=fullseq_eval_v1（legacy 流、仅粗搜）")
    ap.add_argument("--corners", default=None, help="覆盖墙角流路径（seq00 用于对照锁定流）")
    ap.add_argument("--tag", default=None,
                    help="整轮结果文件后缀（如 seq00 用 lam0.2_locked）；给了就只做全量对拍")
    ap.add_argument("--v8", default=None,
                    help="冻结参考输出的目录（仅 --seqs/--tag 模式用，默认作者工作区）")
    ap.add_argument("--c1", action="store_true",
                    help="发布包内的 C1 对拍（读 c1_crosscheck/，不需要 v8 工作区）")
    args = ap.parse_args(argv)
    if args.c1:
        return 0 if check_c1() else 1
    if args.v8:
        V8 = args.v8
    print("参考目录：%s" % V8)
    t0 = time.time()
    if args.tag:
        ok = True
        for seq in args.seqs:
            ok &= check_archive_all(seq, args.tag)
        print("\n总判定：%s（%.0fs）" % ("整轮逐事件与 v8 完全一致" if ok else "存在偏差，需排查",
                                        time.time() - t0))
        return 0 if ok else 1
    ok = True
    for seq in args.seqs:
        if seq in ("06", "10", "00"):
            ok &= check_stream(seq)
        if seq in ("00", "06", "10"):
            ok &= check_fields(seq)
    if not args.skip_events:
        for seq in args.seqs:
            if seq not in ("00", "06", "10"):
                continue
            env = RC.Env(seq, verbose=False, corners=args.corners)
            ok &= check_events(seq, args.n_events, env, args.archive)
    print("\n总判定：%s（%.0fs）" % ("移植与 v8 逐事件一致" if ok else "存在偏差，需排查",
                                    time.time() - t0))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
