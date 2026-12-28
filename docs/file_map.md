# File map: tables and figures

Paths are relative to the release root. "Script" is the script that produced the
table or figure from the listed inputs; `tools/reproduce_tables.py` rebuilds the
main tables directly from the per-event files.

## Tables

| Item | Manuscript | Input files | Script |
|---|---|---|---|
| Table 1 | Leave-out validation of stopping rules (104 train / 44 validation) | `data/kitti/selfcheck2_*_rows.csv`, `val44_events.csv`, `train104_events.csv` | `tools/exp_selfcheck2.py`, `tools/adaptive_rule.py` |
| Table 2 | Precision--coverage on the 44-event validation set | same as Table 1 | `tools/adaptive_rule.py` |
| Table 3 | Main results, 685 events | `closed_loop_<seq>_dense_fineladder_rows.csv`, `dense685_events.csv` | `tools/summarize_closed_loop.py`, `tools/reproduce_tables.py` |
| Table 4 | Sparse 84 vs dense 685 | `rung_scan84_*.csv`, `sparse84_events.csv`, Table 3 | `tools/reproduce_tables.py` |
| Table 5 | Classical-inference comparison, 84 anchors | `unified_compare.csv`, `baseline_*.csv`, `ideal_stop_curve.csv`, `sparse84_events.csv` | `tools/unified_compare.py`, `tools/baseline_compare.py` |
| Table 6 | OPAL comparison, 343 anchors | `opal/results_*.csv`, `closed_loop_*_dense_fineladder_rows.csv`, `opal343_anchors.csv` | `tools/opal_same_event.py`, `tools/reproduce_tables.py` |
| Table 7 | Published recall thresholds of the single-frame papers | literature values (hard-coded in `tools/fig_threshold_panels.py`) | -- |
| Table 8 | Sensitivity to lambda and Delta | `lambda_sweep.csv`, `delta_sweep.csv` | `tools/exp_lambda.py`, `tools/exp_delta.py` |
| Table 9 | Real OXTS, 341 events | `closed_loop_<seq>_oxts_dense_fineladder_rows.csv`, `opal343_anchors.csv` | `tools/audit_oxts_selfcheck.py`, `tools/reproduce_tables.py` |
| Table 10 | Observation noise and map completeness, 82 events | `obs_noise.csv`, `map_dropout.csv`, `osm_noise.csv` | `tools/exp_obs_noise.py`, `tools/exp_map_dropout.py`, `tools/exp_osm_noise.py` |
| Table 11 | Gate behaviour under a global OSM translation, 82 events | `mapbias_gate.csv` | `tools/exp_mapbias_gate.py` |

## Figures

| Item | Manuscript | Input files | Script |
|---|---|---|---|
| Fig. 1 | System overview | `corners_seq00*.npz`, `fields_seq00/*`, `rung_scan729_00.csv` | `tools/fig1_overview_en.py` (manuscript file `fig1_user.png` is an edited copy) |
| Fig. 2 | Ambiguity collapse with blind-walk distance | `corners_seq00*.npz`, `fields_seq00/*` | `tools/fig_blindwalk_heatmap.py` (manuscript file `fig_heatmap_paper_3x2_clean.png` is an edited 3x2 crop) |
| Fig. 3 | Risk--coverage frontier, 685 events | `rung_scan729_*.csv`, `dense685_events.csv` | `tools/anytime_eval.py --fig-out figs/anytime_685_fullrung` |
| Fig. 4 | Distance budget vs single-frame methods | `rung_scan729_*.csv`, `fixed694_events.csv`, `opal/results_*.csv` | `tools/fig_threshold_panels.py` |
| Fig. 5 | Real-odometry audit | `closed_loop_*_oxts_dense_fineladder_rows.csv` | `tools/audit_oxts_selfcheck.py --fig figs/oxts_selfcheck_audit_685` |
| Fig. 6 | Robustness: OSM perturbation and heading noise | `mapbias_gate.csv`, `map_dropout.csv`, `odo_noise.csv` | `tools/fig_robustness_2panel.py` (arrays hard-coded from the CSVs) |

## C1 cross-check

| Item | Input files | Script |
|---|---|---|
| C1: per-event agreement with the frozen reference, 174/36/36 shared events | `data/kitti/reloc_coldstart_00_lam0.2_locked.npz`, `reloc_coldstart_06_lam0.2.npz`, `reloc_coldstart_10_lam0.2.npz`, `v8_reference/seq*/reloc_eval_v1.npz` | `tools/verify_coldstart.py --seqs 00 --tag lam0.2_locked` and `--seqs 06 10 --tag lam0.2` |

## Notes

- The adaptive results (`closed_loop_*`) and the fixed-distance scans (`rung_scan*`)
  are separate runs of the same solver; `closed_loop` applies the stopping rule on the
  14-rung ladder and hands over to the particle filter, while `rung_scan` forces an
  answer at every rung without a particle filter.
- `data/kitti/fields_seq*/map_corners.npz` is present for seq05, seq07, seq09 only
  (diagnostic output; not used by the reported results).
- The manuscript figure files in `manuscript_ras/figs/` are copies of the script
  outputs; for Figs. 1, 2 and 6 the exact post-processing (cropping/layout) was done
  interactively and is not archived as a script.
