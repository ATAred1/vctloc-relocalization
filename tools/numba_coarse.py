# -*- coding: utf-8 -*-
"""numba_coarse.py —— 粗搜的 Numba kernel（把 numpy 随机 gather 换成顺序访问的显式循环）

为什么要重写
------------
实测瓶颈（§16.7）：粗搜占单事件总耗时 **97–99.7%**，本质是
`M × 22392 候选 × 120 航向 = 5×10⁷ ~ 5.7×10⁸` 次双线性采样。
numpy 版每次采样 ~135–218 ns（5–7×10⁶ 采样/秒），而按其内存带宽推算硬件上限在
**~10⁸ 采样/秒**量级 —— 差 30–100×。差距来自：

  1. `C[iy, ix]` 花式索引是逐元素随机 gather，**不利用顺序性**；
  2. 每个 (航向, 角点) 都新分配 N 长临时数组（M=100 时每航向 ~90 MB 临时量）；
  3. 单线程。

关键观察：候选位置本身就是 **2 m 规则格点**，所以对固定 (航向, 角点)，
所有采样点在场上等间隔（0.5 m 场 → 步长 4 格），且**双线性权重对全部候选是同一个常数**。
于是采样退化成"沿场的一条等步长游走" —— 这正是显式循环 + 顺序访问能吃下的形态：
一个 64 B cache line（16 格）可服务 4 次连续采样。

kernel 与 `reloc_coldstart.coarse_scan` 数值同构（同样的门限/权重/占用罚/轨迹罚），
用 `--verify` 与参考实现逐事件对拍。

用法：
    python tools/numba_coarse.py --bench --seq 00 --dists 60,100,200 --n 2
    python tools/numba_coarse.py --verify --seq 00 --dists 60,100,200 --n 3
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import reloc_coldstart as RC  # noqa: E402

try:
    from numba import njit, prange, set_num_threads, get_num_threads
    HAVE_NUMBA = True
except Exception as _e:                                     # pragma: no cover
    HAVE_NUMBA = False
    print("[warn] numba 不可用：%s" % _e)


if HAVE_NUMBA:
    @njit(cache=True, fastmath=False, nogil=True, parallel=True)
    def _scan_kernel(C, x0f, y0f, res, cx, cy, occp, lx, ly, yaws,
                     rd, rx0, ry0, rres, ps, path_th, road_pen, use_path, out):
        """out[i, j] = 航向 i、候选 j 的粗搜打分。数值与 numpy 参考实现同构。"""
        H, W = C.shape
        N = cx.shape[0]
        M = lx.shape[0]
        npth = ps.shape[0]
        for i in prange(yaws.shape[0]):
            c = np.cos(yaws[i])
            s = np.sin(yaws[i])
            acc = np.zeros(N, dtype=np.float32)
            for m in range(M):
                ox = c * lx[m] - s * ly[m]
                oy = s * lx[m] + c * ly[m]
                for j in range(N):
                    fx = (cx[j] + ox - x0f) / res - 0.5
                    if fx < 0.0 or fx > W - 1:
                        continue
                    fy = (cy[j] + oy - y0f) / res - 0.5
                    if fy < 0.0 or fy > H - 1:
                        continue
                    x0 = int(fx)
                    if x0 > W - 2:
                        x0 = W - 2
                    y0 = int(fy)
                    if y0 > H - 2:
                        y0 = H - 2
                    dx = fx - x0
                    dy = fy - y0
                    acc[j] += (C[y0, x0] * (1.0 - dx) * (1.0 - dy)
                               + C[y0, x0 + 1] * dx * (1.0 - dy)
                               + C[y0 + 1, x0] * (1.0 - dx) * dy
                               + C[y0 + 1, x0 + 1] * dx * dy)
            if use_path:
                pen = np.ones(N, dtype=np.float32)
                for k in range(npth):
                    ox = c * ps[k, 0] - s * ps[k, 1]
                    oy = s * ps[k, 0] + c * ps[k, 1]
                    for j in range(N):
                        fx = (cx[j] + ox - rx0) / rres - 0.5
                        fy = (cy[j] + oy - ry0) / rres - 0.5
                        dr = 1.0e6
                        if 0.0 <= fx <= rd.shape[1] - 1 and 0.0 <= fy <= rd.shape[0] - 1:
                            x0 = int(fx)
                            if x0 > rd.shape[1] - 2:
                                x0 = rd.shape[1] - 2
                            y0 = int(fy)
                            if y0 > rd.shape[0] - 2:
                                y0 = rd.shape[0] - 2
                            dx = fx - x0
                            dy = fy - y0
                            dr = (rd[y0, x0] * (1.0 - dx) * (1.0 - dy)
                                  + rd[y0, x0 + 1] * dx * (1.0 - dy)
                                  + rd[y0 + 1, x0] * (1.0 - dx) * dy
                                  + rd[y0 + 1, x0 + 1] * dx * dy)
                        if dr > path_th:
                            pen[j] *= road_pen
                for j in range(N):
                    out[i, j] = acc[j] * occp[j] * pen[j]
            else:
                for j in range(N):
                    out[i, j] = acc[j] * occp[j]


def coarse_nb(env, loc, path=None, yaws=None, yaw_step=RC.YAW_STEP, threads=0):
    """Numba 版粗搜：接口与 `reloc_coldstart.coarse_scan` 一致，返回 (yaws, S)。"""
    if not HAVE_NUMBA:
        raise RuntimeError("numba 不可用")
    if threads:
        set_num_threads(threads)
    if yaws is None:
        yaws = np.deg2rad(np.arange(0, 360, yaw_step))
    yaws = np.ascontiguousarray(yaws, dtype=np.float64)
    loc = np.ascontiguousarray(loc, dtype=np.float64)
    C = np.ascontiguousarray(env.C, dtype=np.float32)
    cx = np.ascontiguousarray(env.cx, dtype=np.float64)
    cy = np.ascontiguousarray(env.cy, dtype=np.float64)
    occp = np.ascontiguousarray(env.occp, dtype=np.float32)
    rd = np.ascontiguousarray(env.road_dist, dtype=np.float64)
    if path is not None and len(path) > 3:
        psel = np.unique(np.linspace(0, len(path) - 1, RC.PATH_N).astype(int))
        ps = np.ascontiguousarray(path[psel], dtype=np.float64)
        use_path = True
    else:
        ps = np.zeros((1, 2))
        use_path = False
    out = np.zeros((len(yaws), len(cx)), dtype=np.float32)
    _scan_kernel(C, float(env.fx0), float(env.fy0), RC.FINE_RES, cx, cy, occp,
                 np.ascontiguousarray(loc[:, 0]), np.ascontiguousarray(loc[:, 1]),
                 yaws, rd, float(env.rx0), float(env.ry0), float(env.rres),
                 ps, RC.PATH_TH, RC.ROAD_PEN, use_path, out)
    return yaws, out


def _pipeline(env, k0, D, seed, scan, **kw):
    """跑"粗搜 -> 方向指纹重排 -> 细精修"，返回 (耗时, 结果字典)。"""
    seg = np.hypot(np.diff(env.P[k0:, 0]), np.diff(env.P[k0:, 1]))
    c = np.cumsum(seg)
    if len(seg) == 0 or c[-1] < D:
        return None
    k1 = k0 + int(np.searchsorted(c, D)) + 1
    pos, t, truth, path = env.window(k0, k1, seed)
    if len(pos) < 4:
        return None
    t0 = time.perf_counter()
    yaws, S = scan(env, pos, path=path, **kw)
    dt = time.perf_counter() - t0
    hyps, p_top1, d_top1 = RC.rerank(env, yaws, S.astype(np.float64), pos, t)
    if d_top1 is None:
        return None
    e_dir = float(np.hypot(d_top1[0] - truth[0], d_top1[1] - truth[1]))
    return dt, {"err_dir": e_dir, "S": S, "yaws": yaws,
                "n": len(pos), "frames": k1 - k0,
                "drive": float(np.loadtxt(os.path.join(ROOT, "data", "kitti", "sequences",
                                                       env.seq, "times.txt"))[min(k1, 9999) - 1]
                               - np.loadtxt(os.path.join(ROOT, "data", "kitti", "sequences",
                                                         env.seq, "times.txt"))[k0])}


def main(argv=None):
    ap = argparse.ArgumentParser(description="粗搜 Numba kernel：基准与对拍")
    ap.add_argument("--seq", default="00")
    ap.add_argument("--dists", default="60,100,200")
    ap.add_argument("--step", type=int, default=150)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--corners", default=None)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    if not HAVE_NUMBA:
        return 1
    if args.threads:
        set_num_threads(args.threads)
    env = RC.Env(args.seq, verbose=True, corners=args.corners)
    dists = [int(x) for x in args.dists.split(",")]
    N = len(env.P)
    grid = list(range(0, max(1, N - 220), args.step))
    picks = [grid[i] for i in np.linspace(0, len(grid) - 1, args.n).astype(int)]

    # 预热编译（首次调用含 JIT 时间，不计入）
    t0 = time.perf_counter()
    _ = coarse_nb(env, np.zeros((4, 2)), path=None, yaws=np.deg2rad(np.arange(0, 360, 60)))
    print("[numba] JIT 编译 %.1fs（线程数 %d / %d）"
          % (time.perf_counter() - t0, get_num_threads(), os.cpu_count()))

    print("\n%-5s %-5s %5s | %-10s %-10s %8s | %-8s %-8s %-10s"
          % ("D", "k0", "角点", "numpy(s)", "numba(s)", "加速", "drive(s)",
             "RTF_np", "RTF_nb"))
    for D in dists:
        for k0 in picks:
            r_ref = _pipeline(env, k0, D, args.seed, RC.coarse_scan)
            r_nb = _pipeline(env, k0, D, args.seed, coarse_nb)
            if r_ref is None or r_nb is None:
                continue
            dref, rref = r_ref
            dnb, rnb = r_nb
            drv = rref["drive"]
            ds = float(np.abs(rref["S"].astype(np.float64) - rnb["S"].astype(np.float64)).max())
            rel = ds / max(float(rref["S"].max()), 1e-9)
            print("%-5d %-5d %5d | %-10.2f %-10.2f %7.1fx | %-8.1f %-8.2f %-10.3f"
                  % (D, k0, rref["n"], dref, dnb, dref / max(dnb, 1e-9), drv,
                     dref / drv, dnb / drv))
            print("        err_dir 参考 %.3f m / numba %.3f m | S 最大绝对差 %.3e（相对 %.2e）"
                  % (rref["err_dir"], rnb["err_dir"], ds, rel))
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
