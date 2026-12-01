# XGBoost ranking fix: report

## Bug
`rankings()` in `src/reduce_trees.py` looked up `f0..f38` in `Booster.get_score(importance_type="gain")`. The XGBoost models were trained on a named DataFrame, so the keys are feature names; every lookup returned 0. `rankings_xgb_binary.json` / `rankings_xgb_multi.json` therefore held 39 zeros in `imp_score` and the order 0..38, so every `imp` variant for XGBoost simply took the first k columns. Decision Tree and Random Forest rankings were not affected and were not touched.

## Fix
Only the XGBoost branch of `rankings()` changed: gain scores are mapped by name onto the data module's column order (0.0 for features never used in a split), and the booster's feature names are asserted equal to that order. After the if/else, two assertions (all models) fail if all importance scores are zero or the importance order is 0..N-1. Recomputed rankings: 33/39 (binary) and 36/39 (multi) features have non-zero gain; the MI rankings are identical to the old ones. Top-10 overlap between gain and MI is 3 features in both tasks.

## Ranking ablation (validation macro F1, depth 20, 100 trees)
Old (broken `imp`):

| task / ranking | k=5 | k=10 | k=15 | k=20 | k=30 | k=all | mean |
|---|---|---|---|---|---|---|---|
| binary imp | 0.6738 | 0.7470 | 0.7455 | 0.7661 | 0.7692 | 0.8107 | 0.7520 |
| binary mi | 0.7436 | 0.7751 | 0.7991 | 0.8040 | 0.8117 | 0.8107 | 0.7907 |
| multi imp | 0.5209 | 0.5931 | 0.5936 | 0.6282 | 0.6480 | 0.7475 | 0.6219 |
| multi mi | 0.6128 | 0.6639 | 0.6912 | 0.7138 | 0.7370 | 0.7475 | 0.6944 |

New (fixed `imp`; `mi` rows unchanged, kept from the original run):

| task / ranking | k=5 | k=10 | k=15 | k=20 | k=30 | k=all | mean |
|---|---|---|---|---|---|---|---|
| binary imp | 0.7485 | 0.7812 | 0.8056 | 0.8140 | 0.8100 | 0.8107 | 0.7950 |
| binary mi | 0.7436 | 0.7751 | 0.7991 | 0.8040 | 0.8117 | 0.8107 | 0.7907 |
| multi imp | 0.5354 | 0.6472 | 0.6727 | 0.7027 | 0.7454 | 0.7475 | 0.6752 |
| multi mi | 0.6128 | 0.6639 | 0.6912 | 0.7138 | 0.7370 | 0.7475 | 0.6944 |

Mean validation macro F1: binary `mi` 0.7907 vs `imp` 0.7950 -> **`imp` now wins** (was `mi`); multi `mi` 0.6944 vs `imp` 0.6752 -> `mi` still wins.
Binary therefore got a new 96-variant `imp` grid (the old `mi` binary grid rows were removed from `tree_reduction_grid.csv`, as a fresh run would do); multi keeps its 96 `mi` rows. Grid rows: 552 (unchanged count). A diff confirms all DT/RF rows and the header are byte-identical to the previous file.

## Selected variants (validation only, tolerances 0.01 / 0.03)
| Variant | Old | New | |
|---|---|---|---|
| xgb_binary_mod | k=all, mi, depth 8, 100 trees, val F1 0.8090, 784.1 KB | k=20, imp, depth 8, 100 trees, val F1 0.8095, 775.7 KB | changed |
| xgb_binary_agg | k=20, mi, depth 8, 25 trees, val F1 0.7881, 198.5 KB | k=20, imp, depth 8, 25 trees, val F1 0.7881, 212.6 KB | changed |
| xgb_multi_mod | k=all, mi, depth 12, 50 trees, val F1 0.7418, 11819.3 KB | k=all, mi, depth 12, 50 trees, val F1 0.7418, 11819.3 KB | same |
| xgb_multi_agg | k=all, mi, depth 8, 50 trees, val F1 0.7236, 3211.0 KB | k=all, mi, depth 8, 50 trees, val F1 0.7236, 3211.0 KB | same |

## Test evaluation and benchmarks (only the two changed binary variants)
Retrained and scored once each through `python -m src.reduce_trees final` (logged in `test_access.log`, lines 178-179). Docker benchmark with `--cpus=1 --memory=1g --memory-swap=1g`; the native pinned-core benchmark was rerun for the same two ids so the native table is not mixed. Test macro F1: xgb_binary_mod 0.81216 -> 0.81221; xgb_binary_agg 0.78923 -> 0.79229.

### Table X, XGBoost rows, Docker (old -> new)
| Variant | Δ macro F1 (test) | Size ratio | Latency ratio (median) | Throughput ratio | Peak RSS (MB) |
|---|---|---|---|---|---|
| xgb_binary_mod | -0.0072 -> -0.0072 | 0.1428 -> 0.1413 | 0.2646 -> 0.2286 | 4.184 -> 4.387 | 155.6 -> 154.9 |
| xgb_binary_agg | -0.0301 -> -0.0271 | 0.0362 -> 0.0387 | 0.2029 -> 0.2084 | 12.168 -> 11.398 | 148.5 -> 147.9 |
| xgb_multi_mod | -0.0101 -> -0.0101 | 0.2716 -> 0.2716 | 0.2387 -> 0.2387 | 6.048 -> 6.048 | 279.3 -> 279.3 |
| xgb_multi_agg | -0.0286 -> -0.0286 | 0.0738 -> 0.0738 | 0.0809 -> 0.0809 | 9.061 -> 9.061 | 181.4 -> 181.4 |

### Same rows, native (old -> new)
| Variant | Δ macro F1 (test) | Size ratio | Latency ratio (median) | Throughput ratio | Peak RSS (MB) |
|---|---|---|---|---|---|
| xgb_binary_mod | -0.0072 -> -0.0072 | 0.1428 -> 0.1413 | 0.2405 -> 0.3023 | 4.108 -> 3.550 | 164.3 -> 164.8 |
| xgb_binary_agg | -0.0301 -> -0.0271 | 0.0362 -> 0.0387 | 0.1670 -> 0.2121 | 12.042 -> 8.890 | 158.9 -> 159.1 |
| xgb_multi_mod | -0.0101 -> -0.0101 | 0.2716 -> 0.2716 | 0.2597 -> 0.2597 | 5.884 -> 5.884 | 289.1 -> 289.1 |
| xgb_multi_agg | -0.0286 -> -0.0286 | 0.0738 -> 0.0738 | 0.0775 -> 0.0775 | 9.111 -> 9.111 | 193.1 -> 193.1 |

Multi-class XGBoost rows are unchanged (same variants, nothing retrained or re-benchmarked). Ratios are against the unreduced XGBoost of the same task; latency ratio is the median batch-1 latency.

## Status update (documented re-run, see `ERRATA.md`)
This report describes the first pass (ranking fix, re-selection, rescoring of `xgb_binary_mod` / `xgb_binary_agg`). At that point `verify.py` reported 2045 passed and 6 failed, all caused by the second test scoring of the two re-selected ids and the resulting changed files. The follow-up pass resolved them without weakening any check:
- seed models `xgb_binary_mod_s43` / `_s44` retrained and scored (old and new seed SD both 1.36e-16, because XGBoost `hist` without subsampling ignores the seed);
- one `RERUN_` note line appended to `test_access.log` (no earlier line edited);
- `ERRATA.md` written; the stale text in `METHODS_SPEC.md`, `REPORT.md`, `results/conclusion.md`, `RESULTS_PACK.md`, `PROGRESS.md` and the notebook corrected; binary Pareto and confusion-matrix figures regenerated;
- `verify.py` got a separate RERUN section (exact superseded ids and extra log entries, backup hashes against `ERRATA.md`, validation-only re-computation of the binary XGBoost selection) and a re-snapshot (`results/optimization/rerun_hashes.json`) of only the changed files; result: **2060 passed, 0 failed**.
- `results/table_x_xgb_binary_new.md` holds the final Table X rows and the abstract values.

The remaining open points of the first pass (seed models, stale text) are therefore closed; the `grid()` resume-key quirk is unchanged and not part of this fix.
