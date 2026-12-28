# -*- coding: utf-8 -*-
"""build_seq_fields.py —— 为每个序列构建冷启动重定位要用的走廊地图场

移植自 v8 `tmp/build_seq_fields.py`，改成用本仓库的 `src/osm_map.LocalProjection`
和本地 `osm/karlsruhe.osm`，输出目录变成 `data/kitti/fields_seq<seq>/`。

产出（与 `P_osm_<seq>.npz`、`karlsruhe_polemeans.npz` **同一固定原点**
lat=49.0029 lon=8.422，EPSG:32632）：
  · `road_network.npz`  drivable(bool) / dist_m(float32) / x0 / y0 / res=2.0
        drivable = 可行驶道路缓冲面；dist_m = 到可行驶区的欧氏距离场
  · `building_occ.npz`  occ(uint8) / x0 / y0 / res=2.0   建筑 footprint 栅格
  · `map_corners.npz`   corners(N,6)  走廊内 OSM 墙角（诊断/自检用）

为什么这么建（v8 的粗搜要用）：
粗搜候选 = **可行驶格网中心**（2 m）× 航向（3°），打分 = 窗口角点在最近角点打分场上的
双线性采样和 × 建筑占用罚 × "全程在路"轨迹罚。没有道路/建筑两张场就退化成 v8 §15.2.2
里那种"全走廊暴力搜索"，实测 0% 成功率。

用法：
    python tools/build_seq_fields.py --seqs 05 07 09
    python tools/build_seq_fields.py --seqs 05 --check        # 只报统计不写盘
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import osm_map as om  # noqa: E402

LON0, LAT0 = 8.422, 49.0029
DRIVABLE = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
            "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
            "residential", "living_street", "service"}
HW = {"motorway": 7.0, "motorway_link": 5.0, "trunk": 6.0, "trunk_link": 4.0,
      "primary": 5.5, "primary_link": 4.0, "secondary": 4.5, "secondary_link": 3.5,
      "tertiary": 4.0, "tertiary_link": 3.0, "unclassified": 3.5, "residential": 3.5,
      "living_street": 3.0, "service": 2.5}
RES = 2.0
MARGIN_CORR = 250.0     # 走廊外扩（与粗搜候选/打分场一致）
MARGIN_OSM = 400.0      # 反投影 bbox 再外扩，保证路段/建筑完整跨越走廊


def parse_region(osm_path, lat0, lat1, lon0, lon1):
    """流式解析 OSM：只留落在 bbox 内的 node，以及 refs 全在其中的 road/building way。"""
    nodes, roads, builds, cls = {}, [], [], {}
    with open(osm_path, "rb") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            if elem.tag == "node":
                la, lo_ = float(elem.attrib["lat"]), float(elem.attrib["lon"])
                if lat0 <= la <= lat1 and lon0 <= lo_ <= lon1:
                    nodes[elem.attrib["id"]] = (la, lo_)
                elem.clear()
            elif elem.tag == "way":
                tags = {t.attrib["k"]: t.attrib["v"] for t in elem.findall("tag")}
                refs = [nd.attrib["ref"] for nd in elem.findall("nd")]
                if not all(r in nodes for r in refs):
                    elem.clear()
                    continue
                hv = tags.get("highway")
                if hv in DRIVABLE:
                    roads.append((hv, refs))
                    cls[hv] = cls.get(hv, 0) + 1
                bv = tags.get("building", tags.get("building:part", "no"))
                if bv != "no" and len(refs) >= 4 and refs[0] == refs[-1]:
                    builds.append(refs)
                elem.clear()
    return nodes, roads, builds, cls


def _rasterize(geoms, H, W, Xg, Yg):
    import shapely.ops as so
    import shapely.vectorized as sv
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros((H, W), bool)
    u = so.unary_union(geoms)
    if u.is_empty:
        return np.zeros((H, W), bool)
    return sv.contains(u, Xg, Yg)


def build(seq, osm_path, out_root, res=RES, check=False):
    import shapely.geometry as sg

    z = np.load(os.path.join(ROOT, "data", "kitti", "P_osm_%s.npz" % seq))
    traj = z["traj"]
    lo = traj[:, :2].min(0) - MARGIN_CORR
    hi = traj[:, :2].max(0) + MARGIN_CORR
    print("[seq%s] P_osm %d 帧 | 走廊 x %.0f..%.0f  y %.0f..%.0f"
          % (seq, len(traj), lo[0], hi[0], lo[1], hi[1]), flush=True)

    proj = om.LocalProjection(LON0, LAT0)
    lons, lats = proj.tf.transform(
        np.array([lo[0] - MARGIN_OSM, hi[0] + MARGIN_OSM]) + proj.origin[0],
        np.array([lo[1] - MARGIN_OSM, hi[1] + MARGIN_OSM]) + proj.origin[1],
        direction="INVERSE")
    latlo, lathi = float(min(lats)), float(max(lats))
    lonlo, lonhi = float(min(lons)), float(max(lons))

    t0 = time.time()
    nodes, roads, builds, cls = parse_region(osm_path, latlo, lathi, lonlo, lonhi)
    print("[seq%s] 解析 %.0fs: nodes=%d roads=%d %s buildings=%d"
          % (seq, time.time() - t0, len(nodes), len(roads), dict(cls), len(builds)), flush=True)

    Wd = int(np.ceil((hi[0] - lo[0]) / res))
    H = int(np.ceil((hi[1] - lo[1]) / res))
    xs = lo[0] + (np.arange(Wd) + 0.5) * res
    ys = lo[1] + (np.arange(H) + 0.5) * res
    Xg, Yg = np.meshgrid(xs, ys)
    print("[seq%s] 栅格 %dx%d @ %.1fm (%.1f x %.1f km)"
          % (seq, Wd, H, res, Wd * res / 1e3, H * res / 1e3), flush=True)

    # ---- 道路 ----
    t0 = time.time()
    lines = []
    for hv, refs in roads:
        pts = [nodes[r] for r in refs]
        if len(pts) >= 2:
            lines.append(sg.LineString(proj.project(pts)).buffer(HW.get(hv, 3.5)))
    dr = _rasterize(lines, H, Wd, Xg, Yg)
    dist = (distance_transform_edt(~dr) * res).astype(np.float32)
    print("[seq%s] road_network: %.1f%% drivable, 最大距离 %.0fm (%.0fs)"
          % (seq, 100 * dr.mean(), dist.max(), time.time() - t0), flush=True)

    # ---- 建筑 ----
    t0 = time.time()
    polys = []
    for refs in builds:
        pts = [nodes[r] for r in refs]
        p = sg.Polygon(proj.project(pts))
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and p.area > 1.0:
            polys.append(p)
    occ = _rasterize(polys, H, Wd, Xg, Yg).astype(np.uint8)
    print("[seq%s] building_occ: %.2f%% occupied (%d 个 polygon, %.0fs)"
          % (seq, 100 * occ.mean(), len(polys), time.time() - t0), flush=True)

    # ---- 走廊内 OSM 墙角（自检） ----
    pm = np.load(os.path.join(ROOT, "data", "kitti", "karlsruhe_polemeans.npz"))["polemeans"]
    keep = ((pm[:, 0] >= lo[0]) & (pm[:, 0] <= hi[0])
            & (pm[:, 1] >= lo[1]) & (pm[:, 1] <= hi[1]))
    print("[seq%s] 走廊内地图墙角 %d" % (seq, int(keep.sum())), flush=True)

    if check:
        print("[seq%s] --check，未写盘" % seq)
        return

    out = os.path.join(out_root, "fields_seq%s" % seq)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "road_network.npz"), drivable=dr, dist_m=dist,
             x0=lo[0], y0=lo[1], res=res)
    np.savez(os.path.join(out, "building_occ.npz"), occ=occ, x0=lo[0], y0=lo[1], res=res)
    np.savez(os.path.join(out, "map_corners.npz"), corners=pm[keep])
    print("[seq%s] 已写出 %s" % (seq, out), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="构建序列走廊地图场（道路/建筑/地图墙角）")
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--osm", default=os.path.join(ROOT, "osm", "karlsruhe.osm"))
    ap.add_argument("--out-root", default=os.path.join(ROOT, "data", "kitti"))
    ap.add_argument("--res", type=float, default=RES)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    for s in args.seqs:
        build(s, args.osm, args.out_root, res=args.res, check=args.check)
    return 0


if __name__ == "__main__":
    sys.exit(main())
