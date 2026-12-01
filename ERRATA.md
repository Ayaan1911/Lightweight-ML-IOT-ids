# ERRATA: XGBoost importance ranking (corrected re-run of the binary XGBoost reductions)

## Summary
The XGBoost feature-importance ranking used for tree reduction was wrong. After correcting it, the importance ranking wins the ranking ablation for binary XGBoost (it lost before), so the binary moderate and aggressive XGBoost variants were re-selected, retrained, re-scored on the test split and re-benchmarked. 8-class XGBoost, Decision Tree, Random Forest and MLP results are unchanged.

## Cause
`rankings()` in `src/reduce_trees.py` looked up the gain scores under `f0 ... f38`, but the XGBoost models were trained on a named pandas DataFrame, so `Booster.get_score(importance_type="gain")` returns feature names. Every lookup returned 0, so `results/rankings_xgb_binary.json` and `results/rankings_xgb_multi.json` held 39 zeros and an importance ranking equal to the column order 0, 1, ..., 38. Every XGBoost `imp` variant therefore just took the first k columns. The Decision Tree and Random Forest rankings come from `feature_importances_` and were not affected. The optimization phase does not use these rankings.

## How it was found
An independent code review of `src/reduce_trees.py`.

## What changed in the results
Ranking ablation (mean validation macro F1 over k, depth 20, 100 trees):

| Task | `mi` | `imp` before | `imp` corrected | Winner |
|---|---|---|---|---|
| binary | 0.7907 | 0.7520 | 0.7950 | `imp` (was `mi`) |
| 8-class | 0.6944 | 0.6219 | 0.6752 | `mi` (unchanged) |

Selected variants (validation macro F1 only; tolerance 0.01 moderate, 0.03 aggressive). 8-class XGBoost selections are unchanged.

| Variant | Before | After |
|---|---|---|
| `xgb_binary_mod` | k=all, `mi` ranking, depth 8, 100 trees, 39 features, validation macro F1 0.8090, 784.1 KB | k=20, `imp` ranking, depth 8, 100 trees, 20 features, validation macro F1 0.8095, 775.7 KB |
| `xgb_binary_agg` | k=20, `mi` ranking, depth 8, 25 trees, 20 features, validation macro F1 0.7881, 198.5 KB | k=20, `imp` ranking, depth 8, 25 trees, 20 features, validation macro F1 0.7881, 212.6 KB |

Test macro F1 of the affected models (the seed models use seeds 43 and 44; XGBoost `hist` without subsampling does not depend on the seed, so all seeds give the same F1):

| Model | Before | After |
|---|---|---|
| `xgb_binary_mod` | 0.812163 | 0.812206 |
| `xgb_binary_agg` | 0.789233 | 0.792288 |
| `xgb_binary_mod_s43` | 0.812163 | 0.812206 |
| `xgb_binary_mod_s44` | 0.812163 | 0.812206 |

Rows of the reduction table, Docker benchmark (`--cpus=1 --memory=1g --memory-swap=1g`), ratios against the unreduced binary XGBoost:

| Row | Δ macro F1 (test) | Size ratio | Latency ratio (median) | Throughput ratio | Peak RSS (MB) |
|---|---|---|---|---|---|
| xgb_binary_mod old | -0.0072 | 0.143 | 0.265 | 4.184 | 156 |
| xgb_binary_mod **new** | -0.0072 | 0.141 | 0.229 | 4.387 | 155 |
| xgb_binary_agg old | -0.0301 | 0.036 | 0.203 | 12.168 | 148 |
| xgb_binary_agg **new** | -0.0271 | 0.039 | 0.208 | 11.398 | 148 |

Native (pinned core) benchmark, same rows:

| Row | Δ macro F1 (test) | Size ratio | Latency ratio (median) | Throughput ratio | Peak RSS (MB) |
|---|---|---|---|---|---|
| xgb_binary_mod old | -0.0072 | 0.143 | 0.241 | 4.108 | 164 |
| xgb_binary_mod **new** | -0.0072 | 0.141 | 0.302 | 3.550 | 165 |
| xgb_binary_agg old | -0.0301 | 0.036 | 0.167 | 12.042 | 159 |
| xgb_binary_agg **new** | -0.0271 | 0.039 | 0.212 | 8.890 | 159 |

## Test split used twice for these ids
Plainly: the test split was scored twice for `xgb_binary_mod` and `xgb_binary_agg`, and twice for the seed models `xgb_binary_mod_s43` and `xgb_binary_mod_s44` (no `xgb_binary_agg` seed models exist). The first scoring is the original run (2026-11-10, `test_access.log` lines 31, 32, 44 and 54); the second is the corrected run (2026-12-01, lines 178 to 181). The new variants were selected from validation macro F1 only, with the unchanged selection rule; test results were not used to choose them. However, the test results of the old variants were already known when the new selection was made. Line 182 of `test_access.log` is a note recording this; no earlier line was edited. The earlier entries for these four ids are superseded by the later ones.

## Files changed
(`models/` is not tracked by git; `models/xgb_binary_mod*.json`, `models/xgb_binary_agg*.json` and the matching `.meta.json` files were rewritten on disk.)

- `DECISIONS.md`
- `ERRATA.md`
- `METHODS_SPEC.md`
- `PROGRESS.md`
- `README.md`
- `REPORT.md`
- `RESULTS_PACK.md`
- `diagnostics/verify_output.txt`
- `figures/cm_xgb_binary_agg.png`
- `figures/cm_xgb_binary_mod.png`
- `figures/cm_xgb_binary_mod_s43.png`
- `figures/cm_xgb_binary_mod_s44.png`
- `figures/pareto_docker_binary_latency.png`
- `figures/pareto_docker_binary_size.png`
- `figures/pareto_native_binary_latency.png`
- `figures/pareto_native_binary_size.png`
- `iot_ids.ipynb`
- `models/xgb_binary_agg.json`
- `models/xgb_binary_agg.meta.json`
- `models/xgb_binary_mod.json`
- `models/xgb_binary_mod.meta.json`
- `models/xgb_binary_mod_s43.json`
- `models/xgb_binary_mod_s43.meta.json`
- `models/xgb_binary_mod_s44.json`
- `models/xgb_binary_mod_s44.meta.json`
- `results/_before_xgb_ranking_fix/bench/xgb_binary_agg.json`
- `results/_before_xgb_ranking_fix/bench/xgb_binary_mod.json`
- `results/_before_xgb_ranking_fix/bench_docker/xgb_binary_agg.json`
- `results/_before_xgb_ranking_fix/bench_docker/xgb_binary_mod.json`
- `results/_before_xgb_ranking_fix/bench_docker/xgb_multi_agg.json`
- `results/_before_xgb_ranking_fix/bench_docker/xgb_multi_mod.json`
- `results/_before_xgb_ranking_fix/benchmark_docker.csv`
- `results/_before_xgb_ranking_fix/benchmark_native.csv`
- `results/_before_xgb_ranking_fix/cm_xgb_binary_agg.csv`
- `results/_before_xgb_ranking_fix/cm_xgb_binary_agg.png`
- `results/_before_xgb_ranking_fix/cm_xgb_binary_mod.csv`
- `results/_before_xgb_ranking_fix/cm_xgb_binary_mod.png`
- `results/_before_xgb_ranking_fix/cm_xgb_binary_mod_s43.csv`
- `results/_before_xgb_ranking_fix/cm_xgb_binary_mod_s43.png`
- `results/_before_xgb_ranking_fix/cm_xgb_binary_mod_s44.csv`
- `results/_before_xgb_ranking_fix/cm_xgb_binary_mod_s44.png`
- `results/_before_xgb_ranking_fix/figures/pareto_docker_binary_latency.png`
- `results/_before_xgb_ranking_fix/figures/pareto_docker_binary_size.png`
- `results/_before_xgb_ranking_fix/figures/pareto_native_binary_latency.png`
- `results/_before_xgb_ranking_fix/figures/pareto_native_binary_size.png`
- `results/_before_xgb_ranking_fix/metrics_xgb_binary_agg.json`
- `results/_before_xgb_ranking_fix/metrics_xgb_binary_mod.json`
- `results/_before_xgb_ranking_fix/metrics_xgb_binary_mod_s43.json`
- `results/_before_xgb_ranking_fix/metrics_xgb_binary_mod_s44.json`
- `results/_before_xgb_ranking_fix/pred_xgb_binary_agg.npz`
- `results/_before_xgb_ranking_fix/pred_xgb_binary_mod.npz`
- `results/_before_xgb_ranking_fix/pred_xgb_binary_mod_s43.npz`
- `results/_before_xgb_ranking_fix/pred_xgb_binary_mod_s44.npz`
- `results/_before_xgb_ranking_fix/rankings_xgb_binary.json`
- `results/_before_xgb_ranking_fix/rankings_xgb_multi.json`
- `results/_before_xgb_ranking_fix/reduced_vs_original_docker.csv`
- `results/_before_xgb_ranking_fix/reduced_vs_original_native.csv`
- `results/_before_xgb_ranking_fix/repo/METHODS_SPEC.md`
- `results/_before_xgb_ranking_fix/repo/PROGRESS.md`
- `results/_before_xgb_ranking_fix/repo/REPORT.md`
- `results/_before_xgb_ranking_fix/repo/RESULTS_PACK.md`
- `results/_before_xgb_ranking_fix/repo/conclusion.md`
- `results/_before_xgb_ranking_fix/repo/iot_ids.ipynb`
- `results/_before_xgb_ranking_fix/repo/preexisting_hashes.json`
- `results/_before_xgb_ranking_fix/repo/verify.py`
- `results/_before_xgb_ranking_fix/seed_stability.csv`
- `results/_before_xgb_ranking_fix/test_access.log`
- `results/_before_xgb_ranking_fix/tree_reduction_grid.csv`
- `results/_before_xgb_ranking_fix/tree_selected_variants.csv`
- `results/_before_xgb_ranking_fix/tree_selected_variants.json`
- `results/_before_xgb_ranking_fix/verify_output.txt`
- `results/bench/xgb_binary_agg.json`
- `results/bench/xgb_binary_mod.json`
- `results/bench_docker/xgb_binary_agg.json`
- `results/bench_docker/xgb_binary_mod.json`
- `results/benchmark_docker.csv`
- `results/benchmark_native.csv`
- `results/cm_xgb_binary_agg.csv`
- `results/cm_xgb_binary_mod.csv`
- `results/cm_xgb_binary_mod_s43.csv`
- `results/cm_xgb_binary_mod_s44.csv`
- `results/conclusion.md`
- `results/metrics_xgb_binary_agg.json`
- `results/metrics_xgb_binary_mod.json`
- `results/metrics_xgb_binary_mod_s43.json`
- `results/metrics_xgb_binary_mod_s44.json`
- `results/optimization/rerun_hashes.json`
- `results/pred_xgb_binary_agg.npz`
- `results/pred_xgb_binary_mod.npz`
- `results/pred_xgb_binary_mod_s43.npz`
- `results/pred_xgb_binary_mod_s44.npz`
- `results/rankings_xgb_binary.json`
- `results/rankings_xgb_multi.json`
- `results/reduced_vs_original_docker.csv`
- `results/reduced_vs_original_native.csv`
- `results/seed_stability.csv`
- `results/table_x_xgb_binary_new.md`
- `results/tree_reduction_grid.csv`
- `results/tree_selected_variants.csv`
- `results/tree_selected_variants.json`
- `results/xgb_ranking_fix_report.md`
- `src/reduce_trees.py`
- `test_access.log`
- `verify.py`

## Old files
The previous versions of the changed result files are kept in `results/_before_xgb_ranking_fix/`. `verify.py` (RERUN section) checks them against these SHA-256 hashes (`sha256sum` format):

```
3f43b58c12b3419fb679613a68ee254b368d033502b7121d1676be4b16b3631b  bench/xgb_binary_agg.json
8d6cd0bef2fe3ab00164c72512590552e99dd69d5792777a0d537c1324883912  bench/xgb_binary_mod.json
9ce5ae2775aea20c345f4e5b172d4d2c11c8bbd8189f0e4908c7e6a9b26daae5  bench_docker/xgb_binary_agg.json
d7bf7e973a50098c73db2affc116669ef8472e015dda3eddb6b9424343a81e92  bench_docker/xgb_binary_mod.json
daaaa145318f66a37bf2bed2943dd7319c9eab24280f39300de5d5f877bb529a  bench_docker/xgb_multi_agg.json
9a0918fd0b4bb351bc45a222a74375d87103d04879ae2241badbe412d11c9f3a  bench_docker/xgb_multi_mod.json
7207ca41830afe46dea288e74bc692a569568631d1177f3404ca1d9d9e427da3  benchmark_docker.csv
0c5dc2a041b895318b4c104857af1bb601bd4d07739dfc7dd7c031e79e282ee5  benchmark_native.csv
39c545198a2e1e465baaa3389ce6372c0493e2f8bb9d23c6f776c451bae98e3f  cm_xgb_binary_agg.csv
fdf8ba1f364b67153ba0e2268413c3926da68fede0ff47303d710816de7c4862  cm_xgb_binary_agg.png
f067521e4277187b313345cc4480a143e745bb7c20920710dfb9fa84226cca17  cm_xgb_binary_mod.csv
322a2232a892ec0ed6d041dd1a29323a8d2d7a20697936cd31502990a23bfea9  cm_xgb_binary_mod.png
f067521e4277187b313345cc4480a143e745bb7c20920710dfb9fa84226cca17  cm_xgb_binary_mod_s43.csv
d93a9c05b8ebef2ef10d17c2d406a9d245a0f25339727ffafce00763a8984a0b  cm_xgb_binary_mod_s43.png
f067521e4277187b313345cc4480a143e745bb7c20920710dfb9fa84226cca17  cm_xgb_binary_mod_s44.csv
04318760614f2270df1208231d4d46ab9322d171a1ba3a5f8446c412e48c8587  cm_xgb_binary_mod_s44.png
29fa4224e4081b33d141d2457e14e65defcd4185854880753a43c4c9150f38b5  figures/pareto_docker_binary_latency.png
3800c33431aa5095235ea0bd75e469ac3b35f55cd8007989fb63654f52b075b1  figures/pareto_docker_binary_size.png
f52fcb561f2dc5eb788f5c06c3a9e643d26b30c6aab06de7289c5ae13cb898ae  figures/pareto_native_binary_latency.png
e46aa2fc6fb01bb4f36f638ee849ecda3d4692477f662169fc37f0e764435192  figures/pareto_native_binary_size.png
0c219d1f4a1321c93db2d5df6d71e7ef14406d8f9a0de66db089b451d63a5bd3  metrics_xgb_binary_agg.json
810156748826f137221715b0676b5388dfe6955e01b3d58f44fe7a288011ef1f  metrics_xgb_binary_mod.json
9f81c0a5b6e9ce766e1f69661e0b68c8c24a6a7b62a7c2fba5eec4150a473e3e  metrics_xgb_binary_mod_s43.json
568528f740234df06c2b783352da73f016ec60f218b313c3edb8588c5c7a6407  metrics_xgb_binary_mod_s44.json
337f92e673b990c0b8cdbf98b95a02deb8e3f4c18dd0ad7682c7c40c49f0072e  models/xgb_binary_agg.json
9d35306e01b41e40a2cf241ab0af148bb05250e670d052405b206319b8dd7451  models/xgb_binary_agg.meta.json
a068dec55198947d33346efda8c75d7c6858ec745513c367c5d1ce235dc247be  models/xgb_binary_mod.json
36516acf1bc8d2deb501910b172299783548ac574588cf004aefa4ae0ae7d5f7  models/xgb_binary_mod.meta.json
a068dec55198947d33346efda8c75d7c6858ec745513c367c5d1ce235dc247be  models/xgb_binary_mod_s43.json
26441fecc26940cf1e90a7210312859cbff3ffa50049d55e990b965178369869  models/xgb_binary_mod_s43.meta.json
a068dec55198947d33346efda8c75d7c6858ec745513c367c5d1ce235dc247be  models/xgb_binary_mod_s44.json
a461d16c60c69ead8e6d247fa5bc8accc54aa769cfa91eaa88ef81d7b8b967da  models/xgb_binary_mod_s44.meta.json
fb519662e251f17d4d4627a9d81a420f914e1f08ba6f60285cbad4499b824b50  pred_xgb_binary_agg.npz
0a19f0e848c3421ba147430d0c9c169cfa5f0317b7c0dcc08a940f155056a4d9  pred_xgb_binary_mod.npz
0a19f0e848c3421ba147430d0c9c169cfa5f0317b7c0dcc08a940f155056a4d9  pred_xgb_binary_mod_s43.npz
0a19f0e848c3421ba147430d0c9c169cfa5f0317b7c0dcc08a940f155056a4d9  pred_xgb_binary_mod_s44.npz
c353fd7980b3e2e0550a8042f4071fa26429648fa411e1a3c431ede2a67a399b  rankings_xgb_binary.json
8b1ac7c3d9d0e6f6ffc618ab3787279c06d1da7a0bd0c7db9a287ea2a8c94a5a  rankings_xgb_multi.json
1cb03e275699d254f2f57c2a0e0df7b1e5af19b5621f72a7a964e5c5569bb3d2  reduced_vs_original_docker.csv
8e3e6e57ee81660cade2d5cefd3eef3a2096332ae1ae0f6a969990d82505679f  reduced_vs_original_native.csv
42047c6f9aa1bb7ef3f92c42283fe16a1db0bc1da1a3c80102c584bad67c1a17  repo/conclusion.md
3bc1de06a530fd3cc9057e96c0a05149e40b6f6cd1e3e82f915c61fb34e76e1a  repo/iot_ids.ipynb
0c76ffa15674ef0f20edd32f77f0fb25386846240b47b5cb2457fc817cc0096e  repo/METHODS_SPEC.md
5442005a41c3531d1b7013ec5d443e571ef2047e4aedaf3b216f3ae85c581c20  repo/preexisting_hashes.json
e467109f43c6c11e95977b91f7764b2c481ea94ce9e50ebd8e083e0f111e1c04  repo/PROGRESS.md
24e21b0902fbb4891455d5da807a780abd84cd4bde3f636878fe7dc9f6fd09db  repo/REPORT.md
5b262d6b4057d34e460cd738bdae7db00eebcfdd5c66b2752391d7b0a75bcd1d  repo/RESULTS_PACK.md
413df2369539869f138792d21e2bc7c5fb0019ae792c2bc1167b1acb3da873e6  repo/verify.py
5d8025d74b4ed890db705ab8344e3c0b2ec16a9a760997260d8d627d2c33e94f  seed_stability.csv
94f6d3ba29c361bbb2da684c67f95f65bbce47dfd01e682b1f34f2de28d4c494  test_access.log
c01b2979216016db185e4518d3e444f84b1181976304bfd2d6a15d5cfc054f7b  tree_reduction_grid.csv
f0647dce0573fd8d9686b64449776eb85d7a7e540d273dd65ae9c2b64f8f7bae  tree_selected_variants.csv
f14345aa5c0901019c2d2b70f9e2efa8b93382966e637f6a2228ba090c970933  tree_selected_variants.json
7ddd60d421559cf5c6e94d3d4afcd89c77671b690e3709edfc73cc3ff28ef97f  verify_output.txt
```
