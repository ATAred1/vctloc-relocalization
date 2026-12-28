# Frozen reference outputs (C1 cross-check)

Per-event outputs of the frozen predecessor implementation ("v8") used for the
event-by-event cross-check reported in C1 of the manuscript. Only the evaluation
tables for the shared events of seq00, seq06 and seq10 are included. The reference
code itself, and the archives for the observation-stream and map-field checks
(`cand_*.npz`, `m2_fields.npz`), are not part of this package; `tools/verify_coldstart.py`
skips those two checks when the files are absent.

## Files

| File | Content |
|---|---|
| `seq00/reloc_eval_v1.npz`, `seq06/reloc_eval_v1.npz`, `seq10/reloc_eval_v1.npz` | arrays `D` (window length in frames), `k0` (anchor frame), `seed`, `dist`, `frames`, `n` (observations in the window), `err` (top-1 position error after direction-fingerprint reranking, m), `err_pospure` (top-1 position error by score before reranking, m), `fine` (error after the refinement stage, m; NaN when not refined) |
| `fullseq_eval_v1.npz` | legacy seq00 table with a single `err` column (coarse search only), used by `--archive legacy` |

## Our side of the comparison

| File | Content |
|---|---|
| `data/kitti/reloc_coldstart_00_lam0.2_locked.npz` | seq00, locked corner stream (20,419 corners) |
| `data/kitti/reloc_coldstart_06_lam0.2.npz` | seq06 |
| `data/kitti/reloc_coldstart_10_lam0.2.npz` | seq10 |

Arrays: `D, k0, seed, dist, frames, n, err_pos, err_dir, oracle, fine, yaw_err_dir, n_hyp`.
`err_pos` corresponds to the reference `err_pospure` and `err_dir` to the reference `err`.

## Check

```
python tools/verify_coldstart.py --seqs 00 --tag lam0.2_locked
python tools/verify_coldstart.py --seqs 06 10 --tag lam0.2
```

Expected: 174 / 36 / 36 shared events; maximum absolute deviation 0.000000 m for both
`err_pos` and `err_dir` (the underlying differences are floating-point round-off,
below $10^{-12}$ m, printed with six decimals).

The `fine` column is stored in both archives but is not part of the check: on the
shared events the two `fine` columns differ (by up to about 1 m on a few events), and
the manuscript's claim is restricted to the two pre-refinement quantities.

The script picks the packaged directory when it exists; pass `--v8 <dir>` (or set
`VCTLOC_V8`) to point it at a full v8 workspace with `cand_*.npz` and `m2_fields.npz`,
which also enables the observation-stream and map-field checks.
