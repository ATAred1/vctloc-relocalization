"""OSM 矢量地图 → 全局 polemeans 地图（M0 地图适配层）

把 OSM 建筑 footprint 转成定位流水线消费的 6D 虚拟杆(墙角)特征：
    [x, y, radius=0.1, z_min=0, dir_x, dir_y]
其中 radius=0.1 是"虚拟杆"语义标记（与 virtual_poles_extractor 一致），
dir 取相邻两边外向法向的角平分线（朝向街道，与 LiDAR 侧朝向指纹对齐）。
坐标统一到以指定原点为中心的 UTM 局部米制系（世界系 w）。

用法:
    python3 osm_map.py --osm karlsruhe.osm.gz --out karlsruhe_polemeans.npz --viz map.svg
    python3 osm_map.py            # 无参数时运行合成数据自测
    python3 osm_map.py --osm x.osm --out x.npz --no-dissolve   # 不融合共享墙(对照)

角点判据逐条镜像 LiDAR 侧 virtual_poles_extractor（保证两端一致，见 polygon_to_virtual_poles）；
默认先把贴邻/共享墙建筑按几何融合(dissolve)，因为 OSM 会把连排楼切成多个 polygon、
各自在共享墙处贡献假角点，而 LiDAR 从街面看那里是一条连续立面（不会出角点）。
"""
import argparse
import gzip
import math
import os
import xml.etree.ElementTree as ET

import numpy as np
import pyproj
import shapely.geometry as shp

VIRT_RADIUS = 0.1          # 虚拟杆标记，与 virtual_poles_extractor 输出一致
MIN_WALL_LEN = 1.0         # 墙面边长下限(m)：镜像 LiDAR 侧 min_plane_edge_length=1.0
CORNER_DOT = 0.5           # 墙角判定 |dot(nA_out,nB_out)|<=CORNER_DOT：镜像 TemporalWallManager
                           #   (abs(dot(n1,n2))>0.5 -> skip)，即墙面法向相差 60°-120° 的真墙角
                           #   排除 60° 以下的小弯折/数字化折点与 120° 以上的钝角伪角点


class LocalProjection:
    """WGS84(lat/lon) → UTM 局部米制系，按经度自动选带，再减地图原点。"""

    def __init__(self, lon0, lat0):
        self.lon0, self.lat0 = float(lon0), float(lat0)
        zone = int((self.lon0 + 180.0) // 6) + 1
        self.crs = "EPSG:326{:02d}".format(zone) if lat0 >= 0 else "EPSG:327{:02d}".format(zone)
        self.tf = pyproj.Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        self.origin = np.array(self.tf.transform(self.lon0, self.lat0))

    def project(self, latlon):
        """latlon: Nx2 [lat, lon] → Nx2 局部米制。"""
        latlon = np.atleast_2d(np.asarray(latlon, dtype=float))
        xy = np.array([self.tf.transform(lon, lat) for lat, lon in latlon]) - self.origin
        return xy

    def unproject(self, xy):
        """Nx2 局部米制 → Nx2 [lat, lon]（pyproj 返回的是 (lon_array, lat_array)，需转置）。"""
        xy = np.atleast_2d(np.asarray(xy, dtype=float))
        lon, lat = self.tf.transform(xy[:, 0] + self.origin[0],
                                     xy[:, 1] + self.origin[1], direction="INVERSE")
        return np.column_stack([np.atleast_1d(lat), np.atleast_1d(lon)])


# ---------------------------------------------------------------- OSM 解析

def parse_osm(osm_path):
    """解析 OSM XML（.osm 或 .osm.gz），返回 (nodes, ways, relations)。
    nodes: {id: (lat, lon)}; ways: {id: (tags, [node_id,...])};
    relations: [(id, tags, [(role, way_id), ...])]"""
    openf = gzip.open if str(osm_path).endswith(".gz") else open
    nodes, ways, relations = {}, {}, []
    with openf(osm_path, "rb") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            if elem.tag == "node":
                nodes[elem.attrib["id"]] = (float(elem.attrib["lat"]), float(elem.attrib["lon"]))
            elif elem.tag == "way":
                refs = [nd.attrib["ref"] for nd in elem.findall("nd")]
                tags = {t.attrib["k"]: t.attrib["v"] for t in elem.findall("tag")}
                ways[elem.attrib["id"]] = (tags, refs)
            elif elem.tag == "relation":
                tags = {t.attrib["k"]: t.attrib["v"] for t in elem.findall("tag")}
                members = [(m.attrib.get("role", ""), m.attrib["ref"])
                           for m in elem.findall("member")]
                relations.append((elem.attrib["id"], tags, members))
            # 只清顶层元素：叶子(nd/tag/member)若提前 clear 会清空但仍挂在父下，
            # 父元素 end 事件再 findall 就只剩空壳。顶层元素清除会一并释放全部后代。
            if elem.tag in ("node", "way", "relation"):
                elem.clear()
    return nodes, ways, relations


def _way_coords(wid, ways, nodes, proj):
    """把一条 way 转成闭合环的局部米制坐标；不成环或退化返回 None。"""
    refs = ways[wid][1]
    pts = [nodes[r] for r in refs if r in nodes]
    if len(pts) < 3:
        return None
    if pts[0] != pts[-1]:
        pts = pts + [pts[0]]
    if len({(round(p[0], 8), round(p[1], 8)) for p in pts}) < 3:
        return None
    return proj.project(pts)


def _assemble_rings(segments):
    """把线段按端点首尾拼接成闭合环。返回环列表（每环为闭合坐标序列）。"""
    unused = [list(s) for s in segments if len(s) >= 2]
    rings = []
    while unused:
        ring = list(unused.pop(0))
        changed = True
        while changed:
            changed = False
            for s in list(unused):
                if np.allclose(s[0], ring[-1], atol=1e-6):
                    ring += s[1:]
                elif np.allclose(s[-1], ring[0], atol=1e-6):
                    ring = s[:-1] + ring
                elif np.allclose(s[-1], ring[-1], atol=1e-6):
                    ring += list(reversed(s[:-1]))
                elif np.allclose(s[0], ring[0], atol=1e-6):
                    ring = list(reversed(s[1:])) + ring
                else:
                    continue
                # 按对象身份移除（list.remove 会逐元素 == 比较 numpy 数组而报错）
                unused = [u for u in unused if u is not s]
                changed = True
                break
        # 闭合判定：首尾点相同（浮点坐标需 array_equal）+ 去重后仍有 ≥3 个不同顶点
        if len(ring) >= 4 and np.array_equal(ring[0], ring[-1]):
            distinct = {tuple(np.round(p, 3)) for p in ring}
            if len(distinct) >= 3:
                rings.append(ring)
    return rings


def build_polygons(nodes, ways, relations, proj):
    """从 OSM 元素构建建筑 polygon 列表（局部米制，含孔）。返回 [(poly, tags)]。"""
    polys = []

    def _add_poly(ring, holes, tags):
        if len(ring) < 4:
            return
        try:
            poly = shp.Polygon(ring, holes)
            if poly.is_valid and poly.area > 4.0:      # 剔除 <4 m² 碎屑
                polys.append((poly, tags))
        except Exception:
            pass

    # 1) 闭合 way 直接带 building 标签
    for wid, (tags, _) in ways.items():
        if "building" not in tags:
            continue
        ring = _way_coords(wid, ways, nodes, proj)
        if ring is not None:
            _add_poly(ring, [], tags)

    # 2) building 关系（multipolygon / 用 outer+inner 成员拼接）
    for _, tags, members in relations:
        if "building" not in tags:
            continue
        outer, inner = [], []
        for role, wid in members:
            if wid not in ways:
                continue
            c = _way_coords(wid, ways, nodes, proj)
            if c is None:
                continue
            (outer if role != "inner" else inner).append(c)
        outer_rings = _assemble_rings(outer)
        inner_rings = _assemble_rings(inner)
        # 只取面积最大的外环（同一 relation 出现多个外环属异常数据，丢弃其余）
        if not outer_rings:
            continue
        outer_rings.sort(key=lambda r: abs(shp.Polygon(r).area), reverse=True)
        main = outer_rings[0]
        holes = [r for r in inner_rings if shp.Polygon(main).contains(shp.Polygon(r).representative_point())]
        _add_poly(main, holes, tags)

    return polys


# ---------------------------------------------------------------- 几何 → 虚拟杆

def polygon_to_virtual_poles(poly, min_wall=MIN_WALL_LEN, corner_dot=CORNER_DOT):
    """建筑 polygon → 墙角虚拟杆列表 [[x,y,0.1,0,dir_x,dir_y], ...]。

    严格镜像 LiDAR 侧 virtual_poles_extractor 的墙角判据（保证与提取端一致）：
      每个转角顶点 v = 两邻边 e_i, e_{i+1} 的交点，出杆当且仅当:
        1. 两条边都足够长（≥ min_wall，对应 min_plane_edge_length）
        2. 两条边的外向法向 n_i, n_{i+1} 满足 |dot(n_i, n_{i+1})| <= corner_dot
           （法向相差 60°-120° = 真墙角；小弯折/数字化折点与钝角伪角点均被排除）
    dir = 归一化(n_i + n_{i+1}) —— 与 TemporalWallManager 的角平分线朝向同一公式。

    外向法向的语义 = **指向自由空间**（LiDAR 车辆可行驶、可观测到墙的一侧）：
    外环墙朝街面，内院（孔）墙朝院内——与 LiDAR 侧 orient_normals_towards_camera
    得到的"法向指向车/自由空间"一致。对每条边用"侧向偏置点是否落在多边形内"
    判定自由空间侧（重心启发式在内院/凹角处会取反，故弃用）。
    """
    poles = []
    rings = [poly.exterior] + list(poly.interiors)
    for ring in rings:
        coords = np.asarray(ring.coords)[:-1]          # 去掉闭合点
        n = len(coords)
        if n < 3:
            continue

        # 每边：单位方向 + 外向单位法向（指向自由空间）
        dirs, norms = [], []
        for i in range(n):
            a, b = coords[i], coords[(i + 1) % n]
            v = b - a
            l = np.linalg.norm(v)
            if l < min_wall:
                dirs.append(None)
                norms.append(None)
                continue
            u = v / l
            perp = np.array([-u[1], u[0]])            # 旅行方向左侧
            mid = 0.5 * (a + b)
            side_pt = shp.Point(mid[0] + 0.25 * perp[0], mid[1] + 0.25 * perp[1])
            # 左侧在多边形内 → 外向取右；否则外向取左。0.25m 偏置 < min_wall 且足够鲁棒
            out = -perp if poly.contains(side_pt) else perp
            dirs.append(u)
            norms.append(out / np.linalg.norm(out))

        for i in range(n):
            # 顶点 i 的两条邻边 = 入边 (i-1): coords[i-1]->coords[i]，出边 i: coords[i]->coords[i+1]
            j = (i - 1) % n
            u1, u2 = dirs[j], dirs[i]
            n1, n2 = norms[j], norms[i]
            if u1 is None or u2 is None or n1 is None or n2 is None:
                continue
            if abs(float(np.dot(n1, n2))) > corner_dot:   # 非真墙角（小弯折/钝角）
                continue
            d = n1 + n2
            dn = np.linalg.norm(d)
            if dn < 1e-6:                                 # 法向反向（不应出现，防御）
                continue
            d /= dn
            poles.append([coords[i][0], coords[i][1], VIRT_RADIUS, 0.0, d[0], d[1]])
    return poles


def dissolve_polys(polys, merge_tol=0.0):
    """把贴邻/共享墙的建筑 polygon 融合成实体轮廓，消掉"共享墙假角点"。

    背景：OSM 把一栋连排建筑/一层贴邻房切成多个独立 polygon，每个都自带 4 个
    直角角点。若它们在物理上共享一面墙（LiDAR 从街面看是一条连续立面），那么
    共享墙两端的"角点"是**假的**——LiDAR 侧的 TemporalWallManager 绝不会在一条
    连续墙面上产出墙角。逐栋出角点会把这类假角全部算进去（城市里可占 ~13%）。
    做法：先把共享墙的 polygon 按几何融合（unary_union），只对融合后的实体轮廓
    （外环 + 内环孔）出角点，这样连排楼只在其真实轮廓转折处出角点。

    Args:
        polys: [(shapely.Polygon, tags), ...]
        merge_tol: 融合容差(m)。0 = 只融合恰好共边/相交的；给正值可吸收
            OSM 数字化缝隙（谨慎，可能把真实窄巷也并掉）。
    Returns:
        [(shapely.Polygon, tags), ...] 融合后的实体（MultiPolygon 拆成单个）。
    """
    from shapely.ops import unary_union

    buf = [p.buffer(merge_tol) for p, _ in polys] if merge_tol > 0 else [p for p, _ in polys]
    merged = unary_union(buf)
    parts = list(merged.geoms) if merged.geom_type == "MultiPolygon" else [merged]
    out = []
    for p in parts:
        if not p.is_valid or p.area <= 4.0:
            continue
        if merge_tol > 0:                      # buffer 后修正过细的窄缝
            p = p.buffer(-merge_tol)
            if not p.is_valid or p.area <= 4.0:
                continue
        out.append((p, None))
    return out


def polygons_to_polemeans(polys, dissolve=True, return_polys=False):
    """全部建筑 polygon → Nx6 polemeans（世界系 w）。

    dissolve=True 时先按共享墙融合（默认，与 LiDAR 侧"连续立面不出角点"一致）；
    False 则逐栋独立出角点（保留贴邻共享墙假角，仅用于对照/消融）。
    return_polys=True 时额外返回实际用于出角点的 polygon 列表（供 build_road_field 用）。
    """
    if dissolve:
        polys = dissolve_polys(polys)
    if return_polys:
        saved = [p for p, _ in polys]
    polemeans = []
    for poly, _ in polys:
        polemeans.extend(polygon_to_virtual_poles(poly))
    # 近重复（同一墙角被多个多边形覆盖）按 0.3m 合并
    polemeans = _dedup(np.asarray(polemeans, dtype=float)) if polemeans else np.empty((0, 6))
    if return_polys:
        return polemeans, saved
    return polemeans


# ---------------------------------------------------------------- 道路 / 占用场

def polygon_bounds(polys, pad=5.0):
    """polygon 列表的联合包围盒（含 pad）。返回 (minx, miny, maxx, maxy)。"""
    minx = min(p.bounds[0] for p in polys) - pad
    miny = min(p.bounds[1] for p in polys) - pad
    maxx = max(p.bounds[2] for p in polys) + pad
    maxy = max(p.bounds[3] for p in polys) + pad
    return minx, miny, maxx, maxy


def build_road_field(polys, res=0.5, dilate_m=1.0, max_depth=4.0, max_clear=30.0):
    """由建筑 footprint 造两张场，供 road_constrained_particlefilter 在线采样。

    · inside : 建筑内部深度（m，越大越深），内部 = 到墙距离 + dilate_m；
               dilate_m 给地图/对齐误差留余量（建筑被"加厚"，粒子要更深入才被判穿墙）。
    · clear  : 到最近建筑的距离（m），越远越开阔，用于开阔/狭窄一致性判断。
    · free   : clear 的 min-filter，近似"以该点为圆心、半径 r 的圆完全在自由空间里"。

    坐标：与 polemeans 同一世界系（OSM UTM 局部米制）。返回 dict：
        {'origin': (2,), 'res': float, 'inside': (H,W) float32, 'clear': ..., 'free': ...,
         'shape': (H,W), 'dilate_m': float, 'max_clear': float}
    没有 polygon 时返回 None。
    """
    from scipy.ndimage import distance_transform_edt, minimum_filter

    polys = [p for p in polys if p is not None and p.is_valid and p.area > 0]
    if not polys:
        return None

    minx, miny, maxx, maxy = polygon_bounds(polys, pad=max_clear + 2 * res)
    W = int(np.ceil((maxx - minx) / res))
    H = int(np.ceil((maxy - miny) / res))
    if W * H < 4:
        return None
    xs = minx + (np.arange(W) + 0.5) * res
    ys = miny + (np.arange(H) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)                      # (H,W)

    # 建筑内部：matplotlib.path 批量光栅化（比逐点 shapely contains 快 1~2 个数量级；
    # 全城 17 万 polygon 用 prev 的逐点法要几分钟，这里是一次扫描线）。
    from matplotlib.path import Path as MplPath
    occupied = np.zeros((H, W), dtype=bool)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    for p in polys:
        b = p.bounds
        sel = ((pts[:, 0] >= b[0] - res) & (pts[:, 0] <= b[2] + res)
               & (pts[:, 1] >= b[1] - res) & (pts[:, 1] <= b[3] + res))
        if not np.any(sel):
            continue
        sub = pts[sel]
        hit = np.zeros(len(sub), dtype=bool)
        try:
            hit = MplPath(np.asarray(p.exterior.coords)).contains_points(sub)
            for hole in p.interiors:
                hit &= ~MplPath(np.asarray(hole.coords)).contains_points(sub)
        except Exception:
            hit = np.zeros(len(sub), dtype=bool)
        occupied.ravel()[sel] |= hit

    # 内部深度：到"墙"的距离（在建筑内为正），再加 dilate_m 的加厚量
    dist_out = distance_transform_edt(~occupied) * res          # 建筑外，到墙的距离
    dist_in = distance_transform_edt(occupied) * res if occupied.any() else np.zeros_like(dist_out)
    inside = np.where(occupied, dist_in + dilate_m, np.maximum(dilate_m - dist_out, 0.0))
    inside = np.clip(inside, 0.0, max_depth).astype(np.float32)

    clear = np.where(occupied, 0.0, dist_out)
    clear = np.clip(clear, 0.0, max_clear).astype(np.float32)

    free = np.minimum(clear, minimum_filter(clear, size=5)).astype(np.float32)
    return {"origin": np.array([minx, miny], dtype=float), "res": float(res),
            "inside": inside, "clear": clear, "free": free,
            "shape": (H, W), "dilate_m": float(dilate_m), "max_clear": float(max_clear)}


def _dedup(polemeans, merge=0.3):
    """近重复墙角（同一角被多个多边形覆盖）合并：保留顺序最靠前者。
    cKDTree 近邻查询替代朴素 O(N²) 双重循环，全城规模可用。"""
    if len(polemeans) < 2:
        return polemeans
    from scipy.spatial import cKDTree
    tree = cKDTree(polemeans[:, :2])
    keep = np.ones(len(polemeans), dtype=bool)
    for i in range(len(polemeans)):
        if not keep[i]:
            continue
        # 该点近邻中所有更靠后的点都是它的重复 → 丢弃（更靠前的重复已被处理）
        for j in tree.query_ball_point(polemeans[i, :2], merge):
            if j > i and keep[j]:
                keep[j] = False
    return polemeans[keep]


# ---------------------------------------------------------------- 出入口

def build_map(osm_path, out_path, viz_path=None, origin=None, dissolve=True):
    nodes, ways, relations = parse_osm(osm_path)
    print("解析完成: {} nodes, {} ways, {} relations".format(len(nodes), len(ways), len(relations)))

    # 默认原点取建筑几何中心；否则用给定 lat/lon
    if origin is None:
        latlons = [v for v in nodes.values()]
        origin = (np.mean([la for la, _ in latlons]), np.mean([lo for _, lo in latlons]))
    proj = LocalProjection(origin[1], origin[0])

    polys = build_polygons(nodes, ways, relations, proj)
    print("建筑多边形: {} 个{}".format(len(polys), "（→ 待共享墙融合）" if dissolve else ""))

    polemeans, used_polys = polygons_to_polemeans(polys, dissolve=dissolve, return_polys=True)
    print("虚拟杆(墙角): {} 个".format(len(polemeans)))

    np.savez(out_path, polemeans=polemeans,
             lon0=origin[1], lat0=origin[0], crs=proj.crs, osm=os.path.basename(osm_path))
    print("已写出: {}".format(out_path))

    # 道路/建筑占用场（供 road_constrained_particlefilter 在线采样），单独存盘避免拖慢主 npz
    field = build_road_field(used_polys)
    if field is not None:
        fpath = out_path[:-4] + "_road.npz" if out_path.endswith(".npz") else out_path + "_road.npz"
        np.savez_compressed(fpath, origin=field["origin"], res=field["res"],
                            inside=field["inside"], clear=field["clear"], free=field["free"],
                            dilate_m=field["dilate_m"], max_clear=field["max_clear"])
        print("道路场已写出: {}  ({}x{} @ {:.2f} m)".format(
            fpath, field["shape"][1], field["shape"][0], field["res"]))

    if viz_path:
        _plot_map(polys, polemeans, viz_path)
    return polemeans, proj


def _plot_map(polys, polemeans, viz_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 10))
    for poly, _ in polys:
        xs, ys = poly.exterior.xy
        ax.plot(xs, ys, color="#8899aa", lw=0.6)
        for hole in poly.interiors:
            hx, hy = hole.xy
            ax.plot(hx, hy, color="#8899aa", lw=0.6)
    if len(polemeans):
        ax.scatter(polemeans[:, 0], polemeans[:, 1], s=6, c="#c0392b", marker="o", zorder=3)
        ax.quiver(polemeans[:, 0], polemeans[:, 1], polemeans[:, 4], polemeans[:, 5],
                  color="#e67e22", scale=30, width=0.004, zorder=4)
    ax.set_aspect("equal")
    ax.set_title("OSM building corners as virtual poles (n={})".format(len(polemeans)))
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    fig.savefig(viz_path, dpi=120, bbox_inches="tight")
    fig.savefig(viz_path.rsplit(".", 1)[0] + ".png", dpi=120, bbox_inches="tight")
    print("可视化已写出: {} / {}.png".format(viz_path, viz_path.rsplit(".", 1)[0]))


# ---------------------------------------------------------------- 合成自测

def _write_synthetic_osm(path):
    """合成一小块 OSM：
       - 10x8 矩形 + 6x6 正方形 + L 形 multipolygon（全为 90° 真墙角）
       - 右上角 45° 切角五边形（两个 45° 切角顶点应被 corner_dot 剔除，只剩 3 角）"""
    # 以 (49.00, 8.40) 附近约 1 度的 1e-4 对应 ~11m（粗略，仅自测用）
    def latlon(x_m, y_m):
        return (49.0 + y_m * 9e-6, 8.40 + x_m * 9e-6)

    nodes, ways, rels = [], [], []
    nid, wid = 1, 1

    def add_ring(pts):
        nonlocal nid, wid
        refs = []
        for p in pts:
            la, lo = latlon(*p)
            nodes.append('  <node id="{}" lat="{:.7f}" lon="{:.7f}"/>\n'.format(nid, la, lo))
            refs.append(str(nid))
            nid += 1
        refs.append(refs[0])
        ways.append('  <way id="{}">{}</way>\n'.format(
            wid, "".join('    <nd ref="{}"/>\n'.format(r) for r in refs)))
        wid += 1
        return refs

    r1 = add_ring([(0, 0), (10, 0), (10, 8), (0, 8)])
    r2 = add_ring([(14, 0), (20, 0), (20, 6), (14, 6)])
    r3 = add_ring([(0, -12), (8, -12), (8, -8), (4, -8), (4, -4), (0, -4)])   # L 形外环
    r4 = add_ring([(30, 0), (40, 0), (40, 6), (36, 10), (30, 10)])            # 45° 切角五边形

    ways[0] = ways[0].replace("</way>", '    <tag k="building" v="yes"/>\n</way>')
    ways[1] = ways[1].replace("</way>", '    <tag k="building" v="yes"/>\n</way>')
    ways[3] = ways[3].replace("</way>", '    <tag k="building" v="yes"/>\n</way>')
    rels.append('  <relation id="1">\n'
                '    <member type="way" ref="{}" role="outer"/>\n'
                '    <tag k="type" v="multipolygon"/>\n'
                '    <tag k="building" v="yes"/>\n  </relation>\n'.format(ways[2].split('id="')[1].split('"')[0]))

    with open(path, "w") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<osm version="0.6">\n')
        f.write("".join(nodes))
        f.write("".join(ways))
        f.write("".join(rels))
        f.write("</osm>\n")


def selftest():
    import tempfile
    tmp = tempfile.mkdtemp()
    osm_path = os.path.join(tmp, "syn.osm")
    _write_synthetic_osm(osm_path)
    polemeans, proj = build_map(osm_path, os.path.join(tmp, "syn.npz"),
                                viz_path=os.path.join(tmp, "syn_map.svg"))
    # 期望：矩形4角 + 正方形4角 + L形6角 + 五边形3角(切角2顶点被剔除) = 17 个墙角
    print("\n[自测] 墙角数 = {} (期望 17)".format(len(polemeans)))
    assert len(polemeans) == 17, "墙角数错误!"
    # 抽查：矩形左下角（合成坐标原点）附近应有角点，dir 指向街道（背离内部）
    expect = proj.project([(49.0, 8.40)])[0]
    near = polemeans[np.argmin(np.linalg.norm(polemeans[:, :2] - expect, axis=1))]
    assert np.linalg.norm(near[:2] - expect) < 1e-3
    # 45° 切角的两个顶点 (40,6)/(36,10) 处不应出杆（corner_dot 剔除）
    for cut in [(40.0, 6.0), (36.0, 10.0)]:
        c = proj.project([latlon_pt(cut)])[0]
        dmin = np.linalg.norm(polemeans[:, :2] - c, axis=1).min()
        assert dmin > 0.5, "切角顶点不应出杆: {}".format(cut)
    # radius 标记必须等于 0.1
    assert np.all(np.abs(polemeans[:, 2] - VIRT_RADIUS) < 1e-9)

    # ---- dissolve 语义自测：共享墙的贴邻矩形 ----
    A = shp.Polygon([(0, 0), (10, 0), (10, 8), (0, 8)])
    B = shp.Polygon([(10, 0), (20, 0), (20, 8), (10, 8)])   # 与 A 共享 x=10 整墙
    separate = polygons_to_polemeans([(A, {}), (B, {})], dissolve=False)
    merged = polygons_to_polemeans([(A, {}), (B, {})], dissolve=True)
    # 逐栋: A 4 角 + B 4 角，共享墙两端 2 对角重合→dedup 到 6；融合后是 20x8 一体轮廓 → 4 角
    assert len(separate) == 6, "贴邻矩形逐栋应剩 6 个角点(去重后), 实得 %d" % len(separate)
    assert len(merged) == 4, "贴邻矩形融合后应只有 4 个外轮廓角点, 实得 %d" % len(merged)
    # 融合后 4 角应恰为 20x8 矩形的四个外角
    expect = np.array([[0, 0], [20, 0], [20, 8], [0, 8]], dtype=float)
    got = np.round(merged[:, :2]).astype(int)
    assert {tuple(g) for g in got} == {tuple(e) for e in expect}, \
        "融合后角点位置错: %s (期望 %s)" % (got, expect)
    # 相隔 2m 的两栋独立房不应被融合（各自仍是 4 角）
    C = shp.Polygon([(30, 0), (36, 0), (36, 6), (30, 6)])
    sep2 = polygons_to_polemeans([(A, {}), (B, {}), (C, {})], dissolve=True)
    assert len(sep2) == 8, "独立房不应被融合, 应 4+4=8 角, 实得 %d" % len(sep2)
    print("[自测] dissolve 语义通过 ✓ (贴邻融合 6→4, 独立房不融合)")
    print("[自测] 全部通过 ✓")


def latlon_pt(xy):
    """合成坐标(米) → (lat, lon)，供 selftest 反向投影定位。"""
    return (49.0 + xy[1] * 9e-6, 8.40 + xy[0] * 9e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OSM → 全局 polemeans（虚拟杆/墙角）")
    parser.add_argument("--osm", type=str, default=None, help="OSM XML 文件路径 (.osm / .osm.gz)")
    parser.add_argument("--out", type=str, default="polemeans.npz", help="输出 npz 路径")
    parser.add_argument("--viz", type=str, default=None, help="输出地图可视化 (svg)")
    parser.add_argument("--no-dissolve", action="store_true",
                        help="不融合共享墙，逐栋独立出角点（对照/消融用，默认会融合）")
    parser.add_argument("--origin", type=float, nargs=2, default=None, metavar=("LAT", "LON"),
                        help="局部米制系原点 (默认取数据中心)")
    args = parser.parse_args()

    if args.osm:
        build_map(args.osm, args.out, args.viz, tuple(args.origin) if args.origin else None,
                  dissolve=not args.no_dissolve)
    else:
        selftest()
