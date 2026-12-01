# Lightweight Machine Learning for IoT Intrusion Detection: Model Reduction and Metaheuristic Optimization on CICIoT2023

Mohammad Ayaan (1MS24CY036) and Snehal Parasar (1MS24CY060), M. S. Ramaiah Institute of Technology.

- Four model families (Decision Tree, Random Forest, XGBoost, MLP) on CICIoT2023, binary and 8-class, with model-reduction methods compared against each original.
- Hyperparameter and feature-subset search with GA, PSO and ACO, using random search as the control.
- Every model benchmarked in Docker with 1 CPU and 1 GB of memory.
- **Errata:** the XGBoost importance ranking was corrected after the first run, which changed the binary XGBoost reductions and caused a documented second test-split scoring of four models; see [ERRATA.md](ERRATA.md).

The project compares Decision Tree / Random Forest / XGBoost / MLP on detection (macro F1) and resource use, then reduces each and compares it with its original. Read `REPORT.md` for results, `iot_ids.ipynb` for the project record, `DECISIONS.md` for every judgement call.

## Paper

- **Title:** Lightweight Machine Learning for IoT Intrusion Detection: Model Reduction and Metaheuristic Optimization on CICIoT2023
- **Authors:** Mohammad Ayaan (1MS24CY036) and Snehal Parasar (1MS24CY060)
- **Institution:** M. S. Ramaiah Institute of Technology
- **Status:** the manuscript is in preparation.

This repository holds the code, results and checks behind the paper's numbers. The [Paper-to-results map](#paper-to-results-map) below shows which file each table and figure comes from.

## Repository layout

| Path | Content |
|---|---|
| `src/` | pipeline code: data, training, tree and MLP reduction, seeds, evaluation, figure script |
| `optimization/` | GA / PSO / ACO / random-search code, orchestration, Docker benchmark, `ALGORITHM_SPEC.md` |
| `results/` | phase 1 and optimization results (CSV, JSON, predictions, logs) |
| `models/` | saved models and `*.meta.json` (not in the repository, see below) |
| `data_processed/` | parquet files and split indices (not in the repository, see below) |
| `diagnostics/` | FPR diagnostics and cleaning-step diagnostics (post-hoc, validation only), and `threshold/` |
| `figures/` | confusion matrices and other figures, including `convergence.png` / `.svg` |
| `iot_ids.ipynb`, `iot_ids_optimization.ipynb` | project notebooks |
| `bench.py`, `run_bench.py`, `run_bench_docker.py`, `run_docker.sh`, `run_docker.ps1`, `Dockerfile` | benchmark scripts and image (`bench.py` single-model benchmark, `run_bench*.py` orchestrators) |
| `verify.py`, `make_notebook.py` | verification script and notebook builder |
| `test_access.log` | record of every test-set scoring |
| `ERRATA.md` | documented correction of the XGBoost importance ranking and the re-run it caused |
| `REPORT.md`, `DECISIONS.md`, `PROGRESS.md`, `CHECKLIST.md`, `project_steps.md` | report and project notes |
| `PREPROCESSING_SPEC.md`, `METHODS_SPEC.md`, `RESULTS_PACK.md` | exact specifications and result tables for the paper |

## Not in this repository

- **Data:** the CICIoT2023 dataset (`MERGED_CSV/`, sampled and cleaned copies) is not included. Download it from the University of New Brunswick Canadian Institute for Cybersecurity CICIoT2023 page and put the `Merged*.csv` files in `MERGED_CSV/`.
- **Models:** the saved models (`models/`) are not included. Regenerate them with the commands in the "Reproduce" section below.

## Environment

Python 3.11 in the container; scikit-learn 1.9.1, XGBoost 3.2.0, TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.4.6.

## Reproduce (Windows, Python 3.11; approx. 5 h total on an i5-12500H, 16 GB; the tree grid is the longest step)
Put the 63 `Merged*.csv` files in `MERGED_CSV/`. Keep caches on D: if you like (`PIP_CACHE_DIR`, `TMP`, `TEMP`).
```
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt  # pinned versions used for this run
.venv\Scripts\python -m src.data sample        # ~15 min  sampling (pass A + B), writes data_processed/sample.parquet
.venv\Scripts\python -m src.data inspect       # inspection tables
.venv\Scripts\python -m src.data clean         # cleaning + results/cleaning_log.md
.venv\Scripts\python -m src.data split         # shared 70/15/15 split
.venv\Scripts\python -c "from src import data,training;import numpy as np;training.get_scaler();X,_=data.load('test','binary');np.save('results/bench_input.npy',X.iloc[:20000].to_numpy(np.float32))"
.venv\Scripts\python -m src.training           # ~25 min  baselines + test scoring
.venv\Scripts\python -m src.reduce_trees grid  # ~2-3 h   tree reduction grid (resumable)
.venv\Scripts\python -m src.reduce_trees select
.venv\Scripts\python -m src.reduce_trees final # train selected variants, score once
.venv\Scripts\python -m src.reduce_mlp         # ~20 min  prune / int8 / distil / control
.venv\Scripts\python -m src.quant_choice       # q8dyn vs full-integer, validation only
.venv\Scripts\python -m src.tflite_f32         # float32 TFLite control
.venv\Scripts\python -m src.seeds              # ~25 min  seeds 43, 44
```
Benchmarks (ids = every `models/*.meta.json` name without the suffix, listed in `results/all_model_ids.txt`):
```
# official: Docker, --cpus=1 --memory=1g, one container per model (Docker Desktop must be running)
docker build -t iot-bench .
.venv\Scripts\python run_bench_docker.py <ids...>      # -> results/benchmark_docker.csv
# secondary: native, pinned to one core
.venv\Scripts\python run_bench.py native <ids...>      # -> results/benchmark_native.csv
```
Then:
```
.venv\Scripts\python -m src.tables             # comparison tables + Pareto figures
.venv\Scripts\python make_notebook.py          # builds iot_ids.ipynb (conclusion from results/conclusion.md)
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace iot_ids.ipynb
.venv\Scripts\python verify.py [--leak]
```
Every expensive step caches its output and is skipped on re-run if it exists (delete the file to force a rerun). `run_docker.ps1` wraps build + Docker benchmark.

## Phase 2: metaheuristic optimization (GA, PSO, ACO + random control)
Needs the finished phase 1 outputs. About 14 h wall on the i5-12500H; keep caches on D:.
```
.venv\Scripts\python -m optimization.orchestrate probe     # timing probe -> results/optimization/probe/
# write results/optimization/budgets.json (see DECISIONS.md #19), then:
.venv\Scripts\python -m optimization.orchestrate run       # 32 runs, resumable, results/optimization/runs/
.venv\Scripts\python -m optimization.finalize              # retrain winners (seeds 42-44), score once on test
docker build -t iot-bench . ; .venv\Scripts\python -m optimization.bench_docker   # --cpus=1 --memory=1g
.venv\Scripts\python -m optimization.tables ; .venv\Scripts\python -m optimization.make_notebook
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace iot_ids_optimization.ipynb iot_ids.ipynb
.venv\Scripts\python verify.py
```
`optimization/snapshot.py` hashed every phase-1 artifact before this phase so `verify.py` can prove none changed. Results: `REPORT.md` section 9 and `iot_ids_optimization.ipynb`.

## Threshold analysis (post-hoc, binary baselines)

`diagnostics/threshold/` holds a predict-only analysis of the four binary baselines (no retraining, no tuning). Thresholds are chosen on the **validation split only** (highest cutoff with attack recall >= 0.98 and >= 0.99, and the cutoff maximizing validation macro F1) and applied unchanged to the test split; nothing is chosen using test results. Outputs: CSV tables, `SUMMARY.md` and `fpr_vs_recall_test.png`. The balanced-subset numbers (100 subsets, threshold 0.5) are a **comparability supplement only**, not a replacement for the main results. This use of stored test scores is logged in `test_access.log` as `POSTHOC_threshold_analysis_binary_baselines`. `verify.py` keeps its model-scoring log checks as strict as before (96 entries after the original 80, each with a metrics file) and treats `POSTHOC_` entries separately: it checks that there is exactly one such entry, that `thresholds.csv` can be recomputed from the validation scores in `scores_*.npz`, and that test macro F1 and FPR at 0.5 recomputed from those scores equal `results/metrics_*_binary.json`.

## Repeat benchmark

[`results/bench_repeat_xgb_binary_summary.md`](results/bench_repeat_xgb_binary_summary.md) describes three fresh-container repeat sessions of the Docker benchmark (`--cpus=1 --memory=1g --memory-swap=1g`) for the binary XGBoost baseline and its moderate and aggressive reductions; the raw rows are in [`results/bench_repeat_xgb_binary.csv`](results/bench_repeat_xgb_binary.csv). The repeat is timing only: nothing was scored, no labels were read and no entry was added to `test_access.log`. The machine ran about 1.8 times slower than when `results/benchmark_docker.csv` was written (baseline median latency 0.975-1.011 ms against 0.542 ms), so the repeats indicate the spread of the size, latency and throughput ratios and were not used to change any table or text. `verify.py` does not check these two files: it does not reference them, and its benchmark check reads only files matching `benchmark_*.csv`.

## Paper-to-results map

| Paper item | What it shows | Source file in the repository |
|---|---|---|
| Table II | attack categories and class counts per split | not mapped |
| Table III | cleaning steps and row counts | `results/cleaning_log.md` (written by `python -m src.data clean`) |
| Table VIII | baseline detection results (test split, seed 42) | `results/baseline_comparison_docker.csv` (detection columns; built by `src/tables.py` from `results/metrics_<model>_<task>.json`) |
| Table IX | baseline resource cost (Docker, 1 CPU, 1 GB, one thread) | `results/baseline_comparison_docker.csv` (resource columns; from `results/benchmark_docker.csv`) |
| Table X | reduced tree models against their baselines | `results/reduced_vs_original_docker.csv`; XGBoost binary rows after the ranking correction in `results/table_x_xgb_binary_new.md` |
| Table XI | MLP variants against the Keras baseline | `results/reduced_vs_original_docker.csv` (MLP rows) |
| Table XII | validation-chosen operating points of the binary baselines | `diagnostics/threshold/operating_points.csv` (thresholds in `diagnostics/threshold/thresholds.csv`) |
| Table XIII | test macro F1 of the baseline and every search method | `results/optimization/optimization_metrics.csv` (built by `optimization/tables.py`) |
| Table XIV | validation-selected metaheuristic winner of each model and task | `results/optimization/optimization_metrics.csv` (test macro F1 of each winner and of its baseline; the change is the difference between the two rows), `results/optimization/optimization_resources.csv` (size, latency, throughput and peak memory), and `results/optimization/search_summary.csv` (the validation macro F1 that selected each winner; built by `optimization/tables.py`) |
| Fig. 2 | test macro F1 against median latency, binary, Docker | `figures/pareto_docker_binary_latency.png` (written by `src/tables.py`) |
| Fig. 3 | confusion matrix of the 8-class XGBoost baseline | `figures/cm_xgb_multi.png` (values in `results/cm_xgb_multi.csv`) |
| Fig. 4 | FPR against attack recall on validation | `diagnostics/fpr_vs_recall.png` (written by `diagnostics/run_diagnostics.py`) |
| Fig. 5 | best search fitness against unique evaluations | `figures/convergence.png` and `figures/convergence.svg` (written by `src/make_convergence_figure.py`) |
| Repeat benchmark | paired repeat of the binary XGBoost Docker benchmark, 3 sessions | `results/bench_repeat_xgb_binary_summary.md` and `results/bench_repeat_xgb_binary.csv` |

Table II is marked "not mapped" because no script in the repository writes class counts per split. Related files: `results/clean_class_counts.csv` (class counts of the cleaned data before the split), `results/label_mapping.csv` (label to category mapping) and `results/split_note.txt` (train / validation / test sizes).

## Scope and limits

- The study uses one dataset (CICIoT2023) and one stratified split.
- The benchmark runs on a laptop processor (Intel Core i5-12500H) in a container limited to 1 CPU and 1 GB, not on a Raspberry Pi.
- The XGBoost search space allows at most 200 trees, whereas the baseline uses 300.
- Each optimizer was run with one search seed per model and task.

## Verifying the paper's numbers

- Run `python verify.py` from the repo root (use the project `.venv` interpreter so matplotlib, scikit-learn, xgboost and tensorflow are available).
- `verify.py` reports 2,060 passing checks and 0 failures, including a documented re-run section; see [ERRATA.md](ERRATA.md).
- Its console output is saved in `diagnostics/verify_output.txt`; the measured software and hardware environment is in `results/ENVIRONMENT.txt`.
- The Docker benchmark settings were `--cpus=1 --memory=1g --memory-swap=1g`.

## Errata

The XGBoost importance ranking was corrected after the first run. The correction changed the binary XGBoost reductions and led to a documented second test-split scoring of four models, recorded in `test_access.log` and checked by `verify.py`. The full account, the list of changed files and the SHA-256 hashes of the superseded files are in [ERRATA.md](ERRATA.md); the corrected Table X rows are in `results/table_x_xgb_binary_new.md` and the old-to-new comparison is in `results/xgb_ranking_fix_report.md`.
