# Release package

Verifiable Relocalization from Sparse LiDAR Wall Corners against Public OSM Vector Maps
in Urban Environments

Prepared 2026-12-28. This directory contains the event manifests, per-event result
tables, processed OSM map products, and the code needed to rebuild the main tables
and figures of the manuscript. Author names and affiliation are to be added by the
authors before publication. Repository: https://github.com/ATAred1/vctloc-relocalization

The OSM extract is at `osm/karlsruhe.osm` (included in the package zip; in the git
repository, where GitHub's 100 MB per-file limit applies, it is attached to the
v1.0 release inside the zip instead).

## Quick check

```
python tools/reproduce_tables.py
```

reads only the per-event files in `data/kitti/`, rebuilds Table 3 (685-event main
results), Table 4 (sparse vs dense sampling), Table 6 (OPAL comparison, 343 anchors),
Table 9 (real OXTS, 341 events), the default operating point of Fig. 4, and the
fixed-distance curves of Fig. 5, and compares every number with the published value.
The current output is `reproduce_tables_output.md` (210 checks, 0 failures).
Requires Python 3 with numpy only.

The C1 cross-check against the frozen reference outputs is a second self-contained
check (numpy, scipy and scikit-learn):

```
python tools/verify_coldstart.py --seqs 00 --tag lam0.2_locked
python tools/verify_coldstart.py --seqs 06 10 --tag lam0.2
```

It compares the per-event top-1 position errors in `data/kitti/reloc_coldstart_*.npz`
with `v8_reference/seq*/reloc_eval_v1.npz` on the 174/36/36 shared events of
seq00/06/10; see `v8_reference/README.md`.

## Layout

| Path | Content |
|---|---|
| `configs/protocol.json` | all fixed parameters (origin, ladder, rule thresholds, search/refinement/PF constants, noise model, bootstrap) |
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
| `src/` | algorithm modules (corner extractor, OSM map, particle filters, KITTI loader) |
| `tools/` | build, experiment, audit, and figure scripts |
| `osm/README.md`, `osm/karlsruhe.osm` | OSM extract (364 MB, ODbL), its provenance and checksum, and rebuild instructions |
| `summaries/` | author-side summary reports kept for cross-checking |
| `data/kitti/reloc_coldstart_{00_lam0.2_locked,06_lam0.2,10_lam0.2}.npz` | cold-start outputs for the 174/36/36 shared events used by the C1 cross-check |
| `v8_reference/` | frozen reference outputs for the C1 cross-check (per-event tables only) |
| `RELEASE_CHECKLIST.md` | status of each reproducibility-review item, open author TODOs, and manuscript corrections made during the audit |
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
2. The OSM extract is already at `osm/karlsruhe.osm` (see `osm/README.md`).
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

## Known gaps

See `RELEASE_CHECKLIST.md` for the status of each reproducibility item. Open items:
the license copyright line, the repository URL and DOI, and the observation-stream /
map-field reference archives of the v8 workspace (`cand_*.npz`, `m2_fields.npz`; the
per-event reference tables needed for C1 are included).
