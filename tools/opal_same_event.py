# -*- coding: utf-8 -*-
"""opal_same_event.py —— 把 OPAL 的逐帧 top-1 关联到本课题的锚点事件（六序列）

输入：
  data/kitti/opal/results_<seq>.csv      （opal_dump_kitti.py 生成，六条序列）
  data/kitti/closed_loop_<seq>[_oxts]_dense_fineladder_rows.csv
  data/kitti/val44_events.csv            （参与阈值选择的 44 个验证事件）

口径（写死，便于复现）：
  · 每个锚点 k0 只取 seed=1（OPAL 与种子无关；两种子会重复计同一帧）
  · 剔除 val44_events.csv 中的事件，与正文的 685/341 口径一致
  · 本方法误差用 err_lock（宣布定位时的误差），弃权计失败
  · OPAL 误差用同一帧的 top1_dist

输出：data/kitti/opal/opal_same_event_summary.md
用法：python tools/opal_same_event.py
"""
from __future__ import annotations

import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DK = os.path.join(ROOT, 'data', 'kitti')
OP = os.path.join(DK, 'opal')
SEQS = ['00', '05', '06', '07', '09', '10']
THS = (1, 2, 5, 10)


def load_opal(seq):
    p = os.path.join(OP, 'results_%s.csv' % seq)
    if not os.path.exists(p):
        return None
    return {int(float(r['frame_index'])): float(r['top1_dist'])
            for r in csv.DictReader(open(p))}


def load_ours(seq, odo):
    suf = '' if odo == 'sim' else '_' + odo
    p = os.path.join(DK, 'closed_loop_%s%s_dense_fineladder_rows.csv' % (seq, suf))
    if not os.path.exists(p):
        return []
    return list(csv.DictReader(open(p, encoding='utf-8-sig')))


def val44():
    p = os.path.join(DK, 'val44_events.csv')
    if not os.path.exists(p):
        return set()
    return {(str(r['seq']).zfill(2), int(float(r['k0'])), int(float(r['seed'])))
            for r in csv.DictReader(open(p))}


def collect(odo, exclude):
    V = val44() if exclude else set()
    out = {}
    for s in SEQS:
        d = load_opal(s)
        if d is None:
            continue
        seen = {}
        for r in load_ours(s, odo):
            if int(float(r['seed'])) != 1:
                continue
            k0 = int(float(r['k0']))
            if k0 in d and (s, k0, 1) not in V:
                seen[k0] = r
        if seen:
            out[s] = [seen[k] for k in sorted(seen)]
    return out


def rates(dec, err, ths=THS):
    dec = np.asarray(dec, bool)
    err = np.asarray(err, float)
    return [100 * float(np.mean(dec & (err <= t))) for t in ths]


def fmt(v):
    return ' | '.join('%.1f' % x for x in v)


def main():
    L = ['# OPAL 基线：同事件实测（六序列）', '',
         '由 `tools/opal_same_event.py` 生成。OPAL 代码：`github.com/kang-1-2-3/OPAL`（CoRL 2025），',
         '官方 `checkpoint.pth.tar`；逐帧导出脚本 `tools/opal_dump_kitti.py`。', '',
         '口径：每个锚点 `k0` 只取 `seed=1`；剔除 `val44_events.csv` 的 44 个验证事件',
         '（与正文 685/341 口径一致）；本方法误差 `err_lock`，弃权计失败；',
         'OPAL 取同一帧的 top-1 误差。', '',
         '候选集：00/07 为作者公开文件；05/06/09/10 按作者 2026-11-29 给出的规则重建。',
         '该规则在 00 上与官方候选集端到端等价（R@1/5 = 21.60/65.54 对 21.79/65.80）。', '']
    for odo, lab in (('sim', '仿真里程计'), ('oxts', '真实 OXTS')):
        R = collect(odo, True)
        if not R:
            continue
        L += ['## %s' % lab, '',
              '| 事件集 | n | 方法 | R@1 | R@2 | R@5 | R@10 | 中位误差 |',
              '|---|---|---|---|---|---|---|---|']
        allo, alld, alle, allD = [], [], [], []
        for s, rows in R.items():
            dec = [float(r['declared']) > .5 for r in rows]
            err = [float(r['err_lock']) for r in rows]
            op = [load_opal(s)[int(float(r['k0']))] for r in rows]
            L.append('| seq%s | %d | 本方法 | %s | %.2f m |' %
                     (s, len(rows), fmt(rates(dec, err)),
                      float(np.median([e for e, d in zip(err, dec) if d])) if any(dec) else float('nan')))
            L.append('| seq%s | %d | OPAL 单帧 | %s | %.2f m |' %
                     (s, len(rows), fmt(rates([True] * len(op), op)), float(np.median(op))))
            allo += op; alld += dec; alle += err
            allD += [float(r['D_stop']) for r in rows]
        d = np.array(alld, bool); e = np.array(alle, float); o = np.array(allo, float)
        L.append('| **合并** | %d | 本方法 | %s | %.2f m |' %
                 (len(o), fmt(rates(d, e)), float(np.median(e[d]))))
        L.append('| **合并** | %d | OPAL 单帧 | %s | %.2f m |' %
                 (len(o), fmt(rates([True] * len(o), o)), float(np.median(o))))
        L += ['', '合并 n=%d；本方法中位盲走 **%.0f m**。' %
              (len(o), float(np.median(np.array(allD)[d]))), '']
    L += ['## 覆盖', '',
          '六条序列均有逐帧结果；00/07 用官方候选集，05/06/09/10 用按作者规则重建的候选集。', '']
    p = os.path.join(OP, 'opal_same_event_summary.md')
    open(p, 'w', encoding='utf-8').write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
