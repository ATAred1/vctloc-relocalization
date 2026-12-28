# C1 cross-check

Per-event tables behind the C1 statement in the manuscript: the pipeline is cross-checked
event by event against a frozen reference implementation on the shared events of seq00,
seq06 and seq10 (174 / 36 / 36 events).

| File | Content |
|---|---|
| `reference_seq<seq>.npz` | frozen reference outputs: `D`, `k0`, `seed`, `err_pospure` (top-1 position error by score, before fingerprint reranking, m), `err` (top-1 position error after reranking, m), plus `dist`, `frames`, `n`, `fine` |
| `ours_seq<seq>.npz` | outputs of this package: `D`, `k0`, `seed`, `err_pos` (before reranking, m), `err_dir` (after reranking, m), plus `dist`, `frames`, `n`, `oracle`, `fine`, `yaw_err_dir`, `n_hyp`; `ours_seq00.npz` uses the locked corner stream |

Run from the package root:

```
python tools/verify_coldstart.py --c1
```

Expected: 174 / 36 / 36 shared events, maximum deviation 0.000000 m for both quantities
(round-off below 1e-12 m). The `fine` column is stored in both files but is not part of the
check: the two `fine` columns differ on a few events (up to about 1 m).
