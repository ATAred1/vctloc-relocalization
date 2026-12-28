"""Regenerate OPAL OSM candidate sets following the authors' description.

Rule (communicated by the OPAL authors, 2026-11-29):

1. Project the sequence GPS track to a local metric frame (UTM 32N), take the
   bounding box of the track, snap its edges outwards to a 64 m grid, then
   expand 64 m on each side. That box is the OSM query box.
2. Keep OSM ways whose ``highway`` tag is one of motorway / trunk / primary /
   secondary / tertiary / residential and that have at least one node inside
   the query box. Keep the whole polyline, including the part outside the box.
3. Sample every ~1 m along each segment of the polyline, convert back to
   lat/lon, and write a two-column CSV without header: ``latitude,longitude``.

Usage (run inside the OPAL repository on the GPU host):

    python opal_gen_candidates.py 05            # -> pose_data/gen3_05_candidates.csv
"""

import sys
from pathlib import Path

import numpy as np
from pyproj import Transformer

from maploc.osm.reader import OSMData

CLASSES = {"motorway", "trunk", "primary", "secondary", "tertiary", "residential"}
GRID = 64.0


def gps_latlon(seq):
    g = np.load(f"data/kitti/gps_sequence_{seq}.npy", allow_pickle=True).item()
    return np.stack([np.asarray(g["lat"]), np.asarray(g["lon"])], 1)


def main():
    seq = sys.argv[1]
    spacing = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    out = sys.argv[3] if len(sys.argv) > 3 else f"pose_data/gen3_{seq}_candidates.csv"

    fwd = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True)
    inv = Transformer.from_crs("EPSG:32632", "EPSG:4326", always_xy=True)

    ll = gps_latlon(seq)
    x, y = fwd.transform(ll[:, 1], ll[:, 0])
    x0 = np.floor(x.min() / GRID) * GRID - GRID
    x1 = np.ceil(x.max() / GRID) * GRID + GRID
    y0 = np.floor(y.min() / GRID) * GRID - GRID
    y1 = np.ceil(y.max() / GRID) * GRID + GRID
    print(
        f"seq {seq}: query box x[{x0:.0f},{x1:.0f}] y[{y0:.0f},{y1:.0f}] "
        f"({(x1 - x0) / 1000:.2f} x {(y1 - y0) / 1000:.2f} km)"
    )

    data = OSMData.from_file(Path("data_osm/osm/karlsruhe.osm"))
    chunks, n_way = [], 0
    lat_mid = float(ll[:, 0].mean())
    for way in data.ways.values():
        if not way.nodes or len(way.nodes) < 2:
            continue
        if way.tags.get("highway") not in CLASSES:
            continue
        geo = np.array([n.geo for n in way.nodes], float)
        if (np.abs(geo[:, 0] - lat_mid) > 0.05).all():
            continue
        wx, wy = fwd.transform(geo[:, 1], geo[:, 0])
        inside = (wx >= x0) & (wx <= x1) & (wy >= y0) & (wy <= y1)
        if not inside.any():
            continue
        n_way += 1
        xy = np.stack([wx, wy], 1)
        for i in range(len(xy) - 1):
            a, b = xy[i], xy[i + 1]
            seg = float(np.linalg.norm(b - a))
            if seg < 1e-6:
                continue
            n = max(int(np.ceil(seg / spacing)), 1)
            t = np.linspace(0, 1, n, endpoint=False)
            chunks.append(a + t[:, None] * (b - a))

    pts = np.concatenate(chunks, 0)
    lon, lat = inv.transform(pts[:, 0], pts[:, 1])
    np.savetxt(out, np.stack([lat, lon], 1), fmt="%.7f", delimiter=",")
    print(f"seq {seq}: {n_way} ways -> {len(pts)} candidates -> {out}")


if __name__ == "__main__":
    main()
