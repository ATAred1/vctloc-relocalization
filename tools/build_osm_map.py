# -*- coding: utf-8 -*-
"""build_osm_map.py —— 由 OSM 缓存重建 v8 用的全局墙角地图（固定 UTM 原点）

为什么需要它
------------
v8 全线的坐标系是**约定死的**：`osm_map.LocalProjection(8.422, 49.0029)`
（见 `tmp/align_seq00.py`、`tmp/build_seq_fields.py`、`tmp/m2_reloc.py` 的注释"与
karlsruhe_polemeans 相同 origin"）。所以地图、`P_osm_XX.npz`、`road_network.npz`、
`building_occ.npz` 全都在这个原点的 UTM 局部米制系里。
任何**用别的原点**建的 polemeans 都会与它们整体错位（实测：原点差 300+ m），
表现为"观测与地图对不上"。

本脚本用固定原点重建 `karlsruhe_polemeans.npz`：
  · 优先吃 `tmp/polys_cache.pkl`（v8 自己解析 364MB OSM 后的缓存，174,874 个建筑
    polygon，WGS84），省掉 20 s 解析 + 18 s 建面；
  · 没有缓存则直接流式解析 `.osm`。

用法（在仓库根目录）
-------------------
    python tools/build_osm_map.py --check                 # 只对比现有地图与新地图的原点/规模
    python tools/build_osm_map.py --write                 # 写出 data/kitti/karlsruhe_polemeans.npz
    python tools/build_osm_map.py --write --road          # 同时写 road field（我方 relocalize_osm 用）
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import osm_map  # noqa: E402

# v8 全线固定的投影原点（karlsruhe_polemeans 的 origin，见 tmp/align_seq00.py）
LON0, LAT0 = 8.422, 49.0029
TMP = r"F:\数据\下载\tmp\tmp"


def get_polys(osm_path, cache):
    """返回 [(Polygon, tags)]（WGS84，未投影）。优先用 v8 的 polys_cache.pkl。"""
    if cache and os.path.exists(cache):
        t0 = time.time()
        with open(cache, "rb") as f:
            polys = pickle.load(f)
        print("[polys] 读缓存 %s：%d 个 polygon（WGS84，%.0fs）"
              % (cache, len(polys), time.time() - t0))
        return polys
    print("[polys] 无缓存，流式解析 %s（约 20-40 s）" % osm_path)
    t0 = time.time()
    nodes, ways, relations = osm_map.parse_osm(osm_path)
    print("[polys] 解析完成 %d nodes / %d ways（%.0fs），建 polygon…"
          % (len(nodes), len(ways), time.time() - t0))
    # build_polygons 需要投影，用固定原点
    proj = osm_map.LocalProjection(LON0, LAT0)
    t0 = time.time()
    polys = osm_map.build_polygons(nodes, ways, relations, proj)
    print("[polys] polygon %d 个（%.0fs）" % (len(polys), time.time() - t0))
    return polys


def main(argv=None):
    ap = argparse.ArgumentParser(description="由 OSM 重建 v8 固定原点的墙角地图")
    ap.add_argument("--osm", default=os.path.join(ROOT, "osm", "karlsruhe.osm"))
    ap.add_argument("--polys-cache", default=os.path.join(TMP, "polys_cache.pkl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "kitti", "karlsruhe_polemeans.npz"))
    ap.add_argument("--road", action="store_true", help="同时写 <out>_road.npz 道路场")
    ap.add_argument("--no-dissolve", action="store_true", help="不融合共享墙（对照用）")
    ap.add_argument("--write", action="store_true", help="真正写盘（默认只 check）")
    ap.add_argument("--check", action="store_true", help="只对比原点/规模（默认行为）")
    args = ap.parse_args(argv)

    proj = osm_map.LocalProjection(LON0, LAT0)
    print("[proj] 固定原点 lat=%.6f lon=%.6f  crs=%s" % (LAT0, LON0, proj.crs))

    # 现有地图（对照）
    cur = None
    for cand in (os.path.join(ROOT, "data", "kitti", "osm_polemeans.npz"),
                 os.path.join(ROOT, "data", "kitti", "karlsruhe_polemeans.npz")):
        if os.path.exists(cand):
            d = np.load(cand)
            cur = (cand, d["polemeans"], float(d["lon0"]), float(d["lat0"]))
            break
    if cur:
        p = osm_map.LocalProjection(cur[2], cur[3])
        c = np.array(p.tf.transform(cur[2], cur[3]))
        c2 = np.array(proj.tf.transform(LON0, LAT0))
        print("[check] 现有 %s：%d 个墙角，原点 lon=%.6f lat=%.6f"
              % (os.path.basename(cur[0]), len(cur[1]), cur[2], cur[3]))
        print("[check] 与 v8 固定原点的偏移：Δ=(%.1f, %.1f) m  ← 非零说明整体错位，"
              "必须用固定原点重建" % (c2[0] - c[0], c2[1] - c[1]))

    if not args.write:
        # 只做规模核对：用缓存/解析结果出全城角点数（不做可视化）
        polys = get_polys(args.osm, args.polys_cache)
        t0 = time.time()
        poles = osm_map.polygons_to_polemeans(polys, dissolve=not args.no_dissolve)
        print("[check] 固定原点下全城墙角 = %d 个（%.0fs）"
              % (len(poles), time.time() - t0))
        if cur:
            print("[check] 现有地图 %d 个（口径可能不同；v8 记录的是 ~655,758）" % len(cur[1]))
        print("\n（check 模式，未写盘；加 --write 生效）")
        return 0

    polys = get_polys(args.osm, args.polys_cache)
    t0 = time.time()
    poles, used = osm_map.polygons_to_polemeans(polys, dissolve=not args.no_dissolve,
                                                return_polys=True)
    print("[build] 墙角 %d 个（%.0fs）" % (len(poles), time.time() - t0))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, polemeans=poles, lon0=LON0, lat0=LAT0, crs=proj.crs,
             osm=os.path.basename(args.osm))
    print("[build] 已写出 %s（lon0=%.6f lat0=%.6f）" % (args.out, LON0, LAT0))

    if args.road:
        t0 = time.time()
        f = osm_map.build_road_field(used)
        if f is not None:
            rp = args.out[:-4] + "_road.npz"
            np.savez_compressed(rp, origin=f["origin"], res=f["res"], inside=f["inside"],
                                clear=f["clear"], free=f["free"], dilate_m=f["dilate_m"],
                                max_clear=f["max_clear"])
            print("[build] 道路场 %s（%.0fs）" % (rp, time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
