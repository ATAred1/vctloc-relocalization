# OSM source extract

The raw OSM file **is included** in this package as `osm/karlsruhe.osm` (364 MB,
OpenStreetMap XML 0.6). The data are © OpenStreetMap contributors, available under the
Open Database License (ODbL 1.0, https://www.openstreetmap.org/copyright); any reuse or
redistribution must keep this attribution and share derived databases under the same
license. Its checksum, date bound, and the processed map products are listed below.

| Field | Value |
|---|---|
| File used | `osm/karlsruhe.osm` (OpenStreetMap XML 0.6) |
| Source | `karlsruhe.osm` as distributed with the OPAL repository (github.com/kang-1-2-3/OPAL, released assets); the copy used for the OPAL baseline run is byte-identical (same SHA-256) |
| Size | 364,468,590 bytes |
| SHA-256 | `14cd317803df246b9d004075746e7a0c36db43e39323e04120356a61d399caa9` |
| Generator header | `osmium/@OSMIUM_VERSION@` (osmium-generated XML) |
| Latest element timestamp | `2022-06-20T19:56:16Z` — the extract contains no data newer than this |
| File date on author machine | 2025-08-28 for the OPAL asset copy, 2025-09-02 for the project copy (file mtime) |
| Projection | `LocalProjection(lon0=8.422, lat0=49.0029)` → EPSG:32632 |

## To reproduce

1. The extract is shipped at `osm/karlsruhe.osm`; check that its SHA-256 equals the value
   above. It is the `karlsruhe.osm` distributed with the released assets of the OPAL
   repository (`github.com/kang-1-2-3/OPAL`); any file with this SHA-256 is the same
   extract. The extract predates the download (data current to 2022-06-20).
2. Run (from the package root, with `osm/karlsruhe.osm` in place):

   ```
   python tools/build_osm_map.py --write          # writes data/kitti/karlsruhe_polemeans.npz
   python tools/build_seq_fields.py --seqs 00 05 06 07 09 10
   ```

   `build_osm_map.py` reads `--osm` (default `osm/karlsruhe.osm`) and, if the v8
   `polys_cache.pkl` is absent, streams the XML directly. `build_seq_fields.py` reads
   `data/kitti/P_osm_<seq>.npz` and the same OSM file.

## Processed products included in this package

| File | Content |
|---|---|
| `data/kitti/karlsruhe_polemeans.npz` | `polemeans` (655,758 × 6: `x, y, 0.1, 0, dir_x, dir_y` in the local metric frame), `lon0`, `lat0`, `crs`, `osm` |
| `data/kitti/P_osm_<seq>.npz` | ground-truth trajectory per frame `(x, y, yaw)` in the same frame, plus the 2-D alignment `s, R, t` |
| `data/kitti/fields_seq<seq>/road_network.npz` | `drivable` mask, `dist_m` distance field, `x0, y0, res=2.0 m` |
| `data/kitti/fields_seq<seq>/building_occ.npz` | `occ` building occupancy raster, `x0, y0, res=2.0 m` |
| `data/kitti/fields_seq<seq>/coarse_fields.npz` | corner score field `C`, `x0f, y0f`, candidate cells `cx, cy, occp` (22,392 cells) |
| `data/kitti/fields_seq<seq>/map_corners.npz` | corridor OSM corners (diagnostics; present for seq05/07/09) |
| `data/kitti/fields_seq00/angle_blocks_b20_r40.npz` | block-wise wall-angle histograms used by the heading-first variant |

Shared walls are dissolved (`dissolve_polys`, default in `osm_map.polygons_to_polemeans`)
before corners are extracted; near-duplicate corners within 0.3 m are merged.
