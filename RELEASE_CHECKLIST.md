# Release checklist (status against the reproducibility review)

Status legend: **DONE** = included in this package and verifiable with
`tools/reproduce_tables.py` or `tools/verify_coldstart.py`; **PARTIAL** = included but
one author-side item is still missing; **OPEN** = not available in the package.

## Reproducibility findings

| # | Item | Status | Where / what remains |
|---|---|---|---|
| 1 | 685/729 event manifests | DONE | `data/kitti/dense729_events.csv`, `dense685_events.csv`, master ledger `event_membership.csv` |
| 2 | 44 held-out validation events | DONE | `data/kitti/val44_events.csv` (seq06 12, seq09 18, seq10 14) |
| 3 | 84 sparse-protocol events (and 82 paired) | DONE | `data/kitti/sparse84_events.csv` with `in_685` / `in_val44` flags; the 82 paired events are the rows with all methods in `unified_compare.csv` |
| 4 | Nine extra fixed-distance events (694 set) | DONE | `data/kitti/fixed694_events.csv`, `subset` column: seq06 k0=870 seeds 1--2; seq07 k0=810 seed 2; seq09 k0=0, 30, 60 seeds 1--2 |
| 5 | 343 OPAL anchors and 341 with OXTS | DONE | `data/kitti/opal343_anchors.csv`, `has_oxts` column; the two without OXTS are seq05 k0=2520 seed 1 and seq07 k0=810 seed 1 |
| 6 | OSM snapshot and map generation | DONE | `osm/karlsruhe.osm` (364,468,590 bytes, OpenStreetMap XML 0.6, ODbL) is included; `osm/README.md` records the source: the `karlsruhe.osm` distributed with the OPAL repository (github.com/kang-1-2-3/OPAL), byte-identical to the copy used for the OPAL baseline run; SHA-256 `14cd3178...caa9`; latest element timestamp 2022-06-20; file mtime 2025-08-28 (OPAL asset copy) / 2025-09-02 (project copy). Processed map products and `build_osm_map.py`, `build_pose_osm.py`, `build_seq_fields.py` included |
| 7 | Shared-wall removal and corner extraction | DONE | `src/osm_map.py` (`dissolve_polys`, 0.3 m corner dedup), `src/virtual_poles_extractor.py`, `tools/prep_corners.py`; thresholds in `configs/protocol.json` |
| 8 | Corner score field `C`, building and road factors | DONE | `tools/reloc_coldstart.py` (`v8_loglike`, `coarse_scan`, `fine_refine`) |
| 9 | Direction fingerprint | DONE | `tools/reloc_coldstart.py` (`dir_score`); `TOP_K`, `LAM`, `DEDUP`, gate in `configs/protocol.json` |
| 10 | Particle filter motion/observation model | DONE | `src/particlefilter.py`, `src/road_constrained_particlefilter.py`, `tools/exp_closed_loop.py`; particles, beta, d, Neff, annealing in `configs/protocol.json` |
| 11 | Random seeds and perturbation generators | DONE | Event seeds in manifests; simulated odometry `default_rng(seed)`; PF `default_rng(0)` (and `seed + 977` for the second stream). Perturbation realization seeds are hard-coded in the scripts and listed in `configs/protocol.json` under `perturbations`: observation noise `default_rng(seq*1000003 + k0*1009 + seed*101 + cond_index)`, map tile dropout `default_rng(20261102)`, OSM jitter `default_rng(12345)`, map bias deterministic. Verified against the shipped tables: map-dropout kept fractions (seq00: 0.9379136, 0.8699968, 0.6979199) and observation-noise `M_used` (seq00, k0=0, seed=1, all 7 conditions) reproduce exactly |
| 12 | OPAL code, checkpoint, candidate sets | DONE | Per-frame results `data/kitti/opal/results_*.csv`, regenerated candidates `gen3_*_candidates.csv`, validation run `results_00_gen3.csv`, summary `opal_same_event_summary.md` included; 00/07 official candidates come from the OPAL repository. **Checkpoint:** `checkpoint.pth.tar`, 500,394,712 bytes, SHA-256 `2fd63037c8a8f49665a8e74e95d7cec9bbb514f894e202a3b4b6580520da43be` (official file distributed by the OPAL authors). **Commit:** the AutoDL instance that held the clone has been released, so the commit hash was not read from it; the repository's history (queried 2026-12-28) has only two states: `ddd6b4d52b697bac5987e80608ca64045916b0c9` (2025-08-28, "Initial commit") and `80f8d0667dfe07f9fe07c69201c452867ddae1f0` (2026-03-09, "kitti360 file fix", HEAD since then). The 2026-03-09 commit only replaces four KITTI-360 pose CSVs and edits two data-path entries (`pc_data_dir`, `kitti360_data_dir`) in `conf/data/kitti.yaml`; the KITTI odometry pose files, model, loaders and candidate files are identical in both, so the baseline results do not depend on which of the two was cloned |
| 13 | Figure 5 raw points and plotting script | DONE | `data/kitti/rung_scan729_*.csv`; `tools/fig_threshold_panels.py` now uses the 694-event set and the corrected GT annotation (matched at 40 m); curves printed by `reproduce_tables.py` |
| 14 | Real OXTS preprocessing and AUC | DONE | `tools/oxts_odometry.py`, `tools/audit_oxts_selfcheck.py`, `closed_loop_*_oxts_dense_fineladder_rows.csv`; raw OXTS from the public KITTI odometry benchmark |
| 15 | Per-event reference outputs | DONE | `closed_loop_<seq>_dense_fineladder_rows.csv` (sim, 729), `closed_loop_<seq>_oxts_dense_fineladder_rows.csv` (OXTS, 363), `rung_scan729_*.csv`, `rung_scan84_*.csv`; `tools/reproduce_tables.py` passes 210/210 checks |

## C1 verification claim

C1 states that the pipeline is cross-checked event-by-event against a frozen reference
implementation on the shared events of seq00/06/10 (174/36/36). The check compares two
per-event quantities, both position errors in meters: the top-1 error before
direction-fingerprint reranking (`err_pos` vs the reference `err_pospure`) and after
reranking (`err_dir` vs the reference `err`).

**Status: DONE.** `v8_reference/` holds the reference tables of the three sequences,
`data/kitti/reloc_coldstart_*.npz` the corresponding outputs of this package, and
`tools/verify_coldstart.py` reproduces the comparison:

```
python tools/verify_coldstart.py --seqs 00 --tag lam0.2_locked
python tools/verify_coldstart.py --seqs 06 10 --tag lam0.2
```

Maximum absolute deviation 0.000000 m on 174/36/36 events (round-off below 1e-12 m).
The reference code itself is not included. The observation-stream and map-field
checks of the same script need the v8 workspace archives (`cand_*.npz`, `m2_fields.npz`,
about 62 MB), which are not shipped; the script skips them when absent.

## Manuscript corrections made during release preparation (2026-12-28)

1. **Table 3 caption** now states that Med./Mean $D$ are computed over declared events
   (abstentions excluded), with the all-event values given for comparison.
2. **Sparse 84 set**: the text and Table 4 caption no longer call the 84 sparse events
   a subset of the 685 dense events. They are a subset of the 729-event dense scan
   (outcomes identical on shared events); 44 lie in the 685 set and 40 are among the 44
   held-out validation events excluded from the dense column, so for seq06/09/10 the
   two columns are disjoint samples. C2 wording "nested" removed.
3. **Fig. 5 (distance budget)**: the figure now plots the 694-event set named in its
   caption (previously 685), the GT 5 m crossing annotation is 40 m, and the text reads
   $D=40$ m (pooled) with the macro-average crossing at $D=50$ m.
4. **C1 wording**: "the positional deviation is 0.000000 m and the fingerprint-score
   difference is 0.000000 (dimensionless)" became "the per-event top-1 position error
   agrees to 0.000000 m before and after direction-fingerprint reranking". Both
   compared quantities are position errors in meters; no dimensionless score is compared.
5. **OSM snapshot**: Section 4.1 now dates the extract ("latest element 2022-06-20"),
   and Data availability names the OSM extract (`karlsruhe.osm` distributed with the
   OPAL repository), its SHA-256 and the latest element date; it also states that the
   extract itself is released with the package.
6. **Archive DOI**: Data availability now cites the archived release,
   https://doi.org/10.5281/zenodo.25712297 (concept DOI of the Zenodo record).

## Author TODOs before publication

- [ ] Author names, affiliation, e-mail, CRediT statement (currently placeholders in `main.tex`).
- [x] OSM extract source, hash and date recorded (`osm/README.md`, Data availability).
- [x] Raw OSM extract included in the package (`osm/karlsruhe.osm`, 364 MB, ODbL; keep the attribution when depositing).
- [x] OPAL provenance: checkpoint SHA-256; commit bounded to `ddd6b4d` / `80f8d06` (item 12).
- [x] Perturbation realization seeds recorded (`configs/protocol.json`).
- [x] Frozen reference tables for `verify_coldstart.py` included (`v8_reference/`).
- [x] License: `LICENSE` keeps the upstream PRBonn MIT copyright line and adds
      `Copyright (c) 2026 Gang Yang` for the new code; `NOTICE.md` breaks down the MIT
      code and the ODbL OSM extract.
- [x] Repository URL in the Data availability statement: https://github.com/ATAred1/vctloc-relocalization
- [x] Zenodo DOI: record https://zenodo.org/records/25712298 (v1.0), version DOI
      10.5281/zenodo.25712298, concept DOI 10.5281/zenodo.25712297 (cited in the Data
      availability statement). The package zip is attached to the record
      (md5 23bbe7ed6f8b6d07ddb8f09c0e175b4c, 72,818,395 bytes).
- [ ] Optionally include `summaries/` in the public deposit (author-side working notes).
