# Verifiable Relocalization from Sparse LiDAR Wall Corners against Public OSM Vector Maps

**Code, data and reproducibility package for the manuscript**
(*Robotics and Autonomous Systems*, under review)

![Code license: MIT](https://img.shields.io/badge/code%20license-MIT-blue)
![OSM data: ODbL 1.0](https://img.shields.io/badge/OSM%20data-ODbL%201.0-green)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776ab)
![reproduce_tables: 210/210 checks](https://img.shields.io/badge/reproduce__tables-210%2F210%20checks%20pass-brightgreen)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25712297.svg)](https://doi.org/10.5281/zenodo.25712297)

<img src="figures/overview.png" alt="System overview: OSM map branch and online LiDAR branch feeding the road-constrained search, online self-check and localized pose" width="100%">

*System overview. Offline, OSM building footprints become a city-scale corner map (655,758 corners) and a drivable road grid. Online, wall corners are extracted from the LiDAR scan and accumulated over several frames. Both feed the road-constrained search (22,392 cells × 120 headings). A pose is accepted only when both self-check signals agree; otherwise the vehicle keeps walking and retries at the next distance rung.*

## What this is

Relocalizing a vehicle from LiDAR against a public OpenStreetMap (OSM) vector map is a low-cost
alternative to HD maps. The hard part is sparsity: geometric wall corners from a 64-beam LiDAR
give only four to five points per frame, too few for descriptor matching. This work accumulates
those corners over a blind walk, searches a road-constrained 2 m grid, reranks candidates with a
wall-direction fingerprint, and declares a pose only when two self-check signals agree; otherwise
the vehicle keeps walking to the next rung. The accepted pose is handed to a wall-constrained
particle filter.

The package contains the event manifests, per-event result tables, processed OSM map products,
extracted corner observations, and the code that rebuilds the main tables and figures.

## Key results

685 cold-start events on six KITTI odometry sequences (00, 05, 06, 07, 09, 10), simulated
odometry, 2 m threshold unless noted:

| Metric | Value |
|---|---|
| Pooled recall @ 2 m | **79.7 %** (95 % segment-block CI 73.6–84.5 %) |
| False localization | 12.6 % of events (13.6 % of declarations) |
| Abstention | 8 % |
| Median blind walk | 75 m |
| Real INS (OXTS) odometry, 341 events | 76.8 % @ 2 m |
| External baseline OPAL, same 343 anchors | 59.2 % (OPAL) vs **80.2 %** (ours) |

<details>
<summary>Per-sequence results (Table 3 of the manuscript)</summary>

| Seq. | n | Declared % | R@1 | R@2 | R@5 | R@10 | False % | Abstain % | Median D (m) |
|---|---|---|---|---|---|---|---|---|---|
| 00 | 290 | 99 | 70.7 | 92.8 | 95.5 | 95.5 | 5.9 | 1 | 60 |
| 05 | 170 | 92 | 28.8 | 78.8 | 84.7 | 84.7 | 12.9 | 8 | 90 |
| 06 | 46 | 33 | 21.7 | 23.9 | 23.9 | 23.9 | 8.7 | 67 | 130 |
| 07 | 59 | 100 | 59.3 | 98.3 | 98.3 | 98.3 | 1.7 | 0 | 40 |
| 09 | 68 | 94 | 7.4 | 55.9 | 77.9 | 88.2 | 38.2 | 6 | 130 |
| 10 | 52 | 100 | 48.1 | 69.2 | 94.2 | 96.2 | 30.8 | 0 | 75 |
| **All** | **685** | **92** | **48.0** | **79.7** | **86.4** | **87.6** | **12.6** | **8** | **75** |

Rates are percentages of all events; Median D is computed over declared events.
</details>

## Figures

### Ambiguity collapses as the blind walk grows

<img src="figures/ambiguity.png" alt="Coarse-search score maps at D = 30, 45, 60, 90, 150 and 250 m" width="100%">

Same anchor frame (KITTI 00); colour is the coarse-search score normalised within each panel
(blue: low, red: high), the black dot is ground truth. At 30–60 m several disjoint places are
nearly as red as the truth (runner-up/first score ratio 0.83–0.86); by 150 m the ratio drops to
0.40 and one hotspot remains. Colours are not comparable across panels.

### Distance budget against single-frame LiDAR–OSM methods

<img src="figures/distance_budget.png" alt="Recall versus blind-walk distance for five error thresholds" width="100%">

One panel per error threshold. (a)–(c) seq00 (290 anchors, 14 distance rungs) at 1, 5 and 10 m
against OPAL. (d)–(e) six sequences pooled (694 fixed-distance events) at 2 and 5 m against
Li *et al.* Horizontal lines are the published single-frame values; markers are measured
recalls; curves are monotone interpolations between rungs, not additional measurements.

### Risk–coverage of the two-signal gate

<img src="figures/risk_coverage.png" alt="Coverage versus conditional risk for the two-signal gate on 685 events" width="55%">

Each point is a threshold pair (agree$_t$, margin$_n$); the star is the default (6 m, 0.03) on
685 events.

### Real-odometry (OXTS) audit

<img src="figures/oxts_audit.png" alt="Error bands per sequence and paired simulated versus OXTS errors" width="100%">

Left: error bands per sequence. Right: paired per-event errors, simulated versus OXTS (above the
diagonal means OXTS is worse).

### Robustness to OSM perturbation and heading noise

<img src="figures/robustness.png" alt="OSM jitter versus bias, and heading noise per frame" width="100%">

(a) OSM perturbation at D = 150 m: random jitter causes genuine mislocks, whereas a global bias
offsets otherwise correct answers (R@5 stays near 80 %). (b) Heading noise per frame:
performance is flat between 0.05° and 0.20° and collapses beyond 0.40°.

*Figures are the manuscript figures; the scripts that draw them are in `tools/` (see `docs/file_map.md`).*

## Quick start

Two self-contained checks; no data download needed.

```bash
python tools/reproduce_tables.py
```

reads only the per-event files in `data/kitti/`, rebuilds Table 3 (685-event main results),
Table 4 (sparse vs dense sampling), Table 6 (OPAL comparison, 343 anchors), Table 9 (real OXTS,
341 events), the default operating point of Fig. 4, and the fixed-distance curves of Fig. 5, and
compares every number with the published value: 210 checks, 0 failures
(`reproduce_tables_output.md`). Requires Python 3 with numpy only.

```bash
python tools/verify_coldstart.py --seqs 00 --tag lam0.2_locked
python tools/verify_coldstart.py --seqs 06 10 --tag lam0.2
```

compares the per-event top-1 position errors in `data/kitti/reloc_coldstart_*.npz` with the
frozen reference outputs in `v8_reference/seq*/reloc_eval_v1.npz` on the 174/36/36 shared events
of seq00/06/10: maximum deviation 0.000000 m. Requires numpy, scipy and scikit-learn; see
`v8_reference/README.md`.

## Layout

| Path | Content |
|---|---|
| `figures/` | manuscript figures used above |
| `configs/protocol.json` | all fixed parameters (origin, ladder, rule thresholds, search/refinement/PF constants, noise model, perturbations, bootstrap) |
| `docs/file_map.md` | which files feed each table and figure |
| `data/kitti/event_membership.csv` | master ledger: one row per event with membership flags for every event set |
| `data/kitti/*_events.csv`, `opal343_anchors.csv` | event manifests (see below) |
| `data/kitti/closed_loop_*_dense_fineladder_rows.csv` | per-event adaptive stopping results (simulated odometry, 729 events) |
| `data/kitti/closed_loop_*_oxts_dense_fineladder_rows.csv` | same with real OXTS odometry (363 events) |
| `data/kitti/rung_scan729_*.csv` | per-event fixed-distance scan, 14 rungs (738 events) |
| `data/kitti/rung_scan84_*.csv` | per-event fixed-distance scan for the sparse protocol (86 events) |
| `data/kitti/selfcheck2_*_rows.csv` | 148-event leave-out study behind Tables 2 and 3 (104 train + 44 validation) |
| `data/kitti/unified_compare.csv`, `baseline_*.csv`, `ideal_stop_curve.csv` | classical-inference comparison (Table 5) |
| `data/kitti/opal/` | OPAL per-frame results, candidate sets, same-event summary (Tables 6 and 9) |
| `data/kitti/karlsruhe_polemeans.npz`, `P_osm_*.npz`, `fields_seq*/`, `corners_seq*.npz` | processed map, ground-truth trajectories, map fields, extracted wall corners |
| `data/kitti/lambda_sweep.csv`, `delta_sweep.csv`, `obs_noise.csv`, `odo_noise.csv`, `osm_noise.csv`, `map_dropout.csv`, `mapbias_gate.csv` | sensitivity and perturbation results (Tables 8, 10, 11; Fig. 6) |
| `data/kitti/reloc_coldstart_{00_lam0.2_locked,06_lam0.2,10_lam0.2}.npz` | cold-start outputs for the 174/36/36 shared events used by the C1 cross-check |
| `v8_reference/` | frozen reference outputs for the C1 cross-check (per-event tables only) |
| `src/` | algorithm modules (corner extractor, OSM map, particle filters, KITTI loader) |
| `tools/` | build, experiment, audit, and figure scripts |
| `osm/README.md`, `osm/karlsruhe.osm` | OSM extract (364 MB, ODbL), its provenance and checksum, and rebuild instructions |
| `summaries/` | author-side summary reports kept for cross-checking |
| `RELEASE_CHECKLIST.md` | status of each reproducibility-review item, open author TODOs, and manuscript corrections made during the audit |
| `LICENSE`, `NOTICE.md` | MIT license text (PRBonn upstream + new code) and the copyright/license breakdown |
| `CHECKSUMS.sha256` | SHA-256 of every file in this package (`sha256sum -c CHECKSUMS.sha256`) |

## Event sets

| Name | n | File | Definition |
|---|---|---|---|
| Dense | 729 | `dense729_events.csv` | anchors every 30 frames, two simulated seeds per anchor, six sequences |
| Reported dense | 685 | `dense685_events.csv` | 729 minus the 44 held-out validation events |
| Held-out validation | 44 | `val44_events.csv` | seq06 (12), seq09 (18), seq10 (14) events used for rule validation |
| Training | 104 | `train104_events.csv` | seq00 (58), seq05 (34), seq07 (12) events of the 148-event leave-out study |
| Sparse | 84 | `sparse84_events.csv` | eight-anchor protocol events that are also in the dense 729 set; 44 lie in the 685 reported set and 40 are among the 44 held-out validation events |
| Fixed-distance | 694 | `fixed694_events.csv` | 685 reported events plus 9 extra anchors present only in the fixed-distance scan |
| OPAL | 343 | `opal343_anchors.csv` | one seed (seed 1) per anchor of the 685 set with an OPAL frame; 341 carry an OXTS record (`has_oxts`) |

`event_membership.csv` is the union of all sets (738 events) with one 0/1 column per set.

## Per-event result columns

`closed_loop_<seq>[_oxts]_dense_fineladder_rows.csv` (one row per event):
`k0, seed, D_stop, declared, err_lock, err_lock_coarse, err_hand_raw, err_hand,
margin_n, agree_t, init_sigma, walk_m, tr_*, ori_*`. `declared` is the gate decision,
`D_stop` the stopping rung (250 m if abstained), `err_lock` the 2-D position error at
the stopping rung in meters, `margin_n` and `agree_t` the two gate signals.

`rung_scan*_<seq>.csv` (one row per event and rung):
`seq, k0, seed, D, k1, frames, M, pose_x, pose_y, pose_yaw, margin_n, agree_t,
agree_valid, err_lock, err_coarse, valid`.

`opal/results_<seq>.csv`: one row per frame, `top1_dist` is the top-1 distance error
of OPAL's single-frame prediction to the ground-truth pose. `results_00.csv` and
`results_07.csv` use the authors' candidate files; the other four use the regenerated
candidate sets (`gen3_*_candidates.csv`), validated on seq00 (`results_00_gen3.csv`).

## Code

`src/`: `osm_map.py` (OSM parsing, projection, corner map), `kitti.py` (KITTI loader),
`virtual_poles_extractor.py` (wall-corner extraction), `particlefilter.py`,
`road_constrained_particlefilter.py`, `wall_constrained_particlefilter.py`, `util.py`.

`tools/`: `build_osm_map.py`, `build_pose_osm.py`, `build_seq_fields.py` (map);
`prep_corners.py`, `prep_wall_obs.py` (observations); `reloc_coldstart.py` (coarse
search, fingerprint reranking, fine refinement); `exp_rung_scan.py`,
`exp_closed_loop.py`, `exp_confident_stop.py`, `exp_selfcheck2.py` (experiments);
`anytime_eval.py`, `selfstop_report.py`, `summarize_closed_loop.py` (reports);
`exp_*.py` (perturbation and sensitivity experiments); `baseline_*.py`,
`unified_compare.py` (classical baselines); `opal_*.py` (OPAL export, candidate
generation, same-event matching); `fig_*.py` (figures); `verify_coldstart.py` and
`audit_oxts_selfcheck.py` (audits); `reproduce_tables.py` (this package's check).

## Rebuilding from raw data

1. Download KITTI odometry sequences 00, 05, 06, 07, 09, 10 (public) and put
   `poses.txt`, `calib.txt`, `times.txt` under `data/kitti/sequences/<seq>/` and the
   velodyne scans under the path given by `VELO_ROOT` in `tools/prep_corners.py`
   (edit the constant or pass `--velo-root` if added).
2. The OSM extract is at `osm/karlsruhe.osm` in the package zip (see `osm/README.md`);
   in this git repository it is attached to the
   [v1.0 release](https://github.com/ATAred1/vctloc-relocalization/releases/tag/v1.0)
   inside the zip instead.
3. `python tools/build_osm_map.py --write` and
   `python tools/build_seq_fields.py --seqs 00 05 06 07 09 10`.
4. `python tools/prep_corners.py --seq <seq>` for each sequence (writes
   `data/kitti/corners_seq<seq>.npz`; seq00 uses the locked stream
   `corners_seq00_locked.npz` by default).
5. `python tools/exp_rung_scan.py --seq <seq> ...` for the fixed-distance scans and
   `python tools/exp_closed_loop.py --seq <seq> ...` for the adaptive stopping
   results (see the argument parsers in each script; the dense runs use
   `--step 30 --seeds 2` and the 14-rung ladder).
6. OPAL: run the released code (`github.com/kang-1-2-3/OPAL`; commit `ddd6b4d` or
   `80f8d06`, which differ only in KITTI-360 pose files and two data-path entries in
   `conf/data/kitti.yaml`) with
   `tools/opal_dump_kitti.py`, regenerate candidates with `tools/opal_gen_candidates.py`,
   and match frames with `tools/opal_same_event.py`.

## Environment

Developed on Windows 11 with Python 3.11. Main packages: numpy 2.5.2, scipy 1.18.1,
numba 0.67.0, pyproj 3.7.2, shapely 2.1.2, scikit-learn 1.9.0, open3d 0.19.0,
matplotlib 3.11.1, pyquaternion 0.9.9, transforms3d 0.4.2. OPAL export additionally
uses torch 2.13.0 and the OPAL repository.

## Data and licenses

- **Archived release**: Zenodo record https://zenodo.org/records/25712298 (v1.0), version
  DOI 10.5281/zenodo.25712298, concept DOI https://doi.org/10.5281/zenodo.25712297. The archived zip was frozen before
  this DOI badge was added to the README; data and code are identical.
- **Code**: MIT (`LICENSE`). The new code is Copyright (c) 2026 Gang Yang; `src/util.py`
  and the particle-filter modules derive from the PRBonn pole-localization code (MIT,
  Copyright (c) 2021 Hao Dong, Xieyuanli Chen, Cyrill Stachniss, University of Bonn).
  The breakdown is in `NOTICE.md`.
- **OSM extract** `osm/karlsruhe.osm` (364 MB): © OpenStreetMap contributors, Open Database
  License 1.0. It is the `karlsruhe.osm` distributed with the OPAL repository
  (`github.com/kang-1-2-3/OPAL`), SHA-256
  `14cd317803df246b9d004075746e7a0c36db43e39323e04120356a61d399caa9`, latest element
  2022-06-20. Included in the package zip attached to the v1.0 release; see `osm/README.md`.
- **KITTI odometry**: public benchmark. Raw scans and poses are not redistributed here;
  derived products (corner observations, trajectories in the local frame, per-event
  results) are.
- **OPAL baseline**: results from the authors' released code and official checkpoint;
  provenance is recorded in `RELEASE_CHECKLIST.md`.

## Citation

If you use this package, please cite the manuscript and the archived release:

> Yang, G. (2026). *Verifiable Relocalization from Sparse LiDAR Wall Corners against Public
> OSM Vector Maps in Urban Environments: code, data and reproducibility package (v1.0)*
> [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25712297

The manuscript reference (authors, journal, volume) will be added upon publication.

## Known gaps

See `RELEASE_CHECKLIST.md` for the status of each reproducibility item. Open items:
author names and affiliation in the manuscript (still placeholders there), and the
observation-stream / map-field reference archives of the v8 workspace
(`cand_*.npz`, `m2_fields.npz`; the per-event reference tables needed for C1 are included).
