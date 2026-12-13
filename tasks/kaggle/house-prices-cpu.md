# Kaggle House Prices Regression

English | [简体中文](house-prices-cpu_zh.md)

Run a complete multi-agent exploration, anti-leakage blind review, and cross-validation loop on a laptop CPU in 10 minutes using Kaggle's permanent [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) tabular benchmark, producing a clean feature-and-model codebase alongside a verified `submission.csv`.

## Prepare data and launch

Download `train.csv` and `test.csv` into `data/house-prices/` with the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) (or place the unzipped competition files there manually), then launch ForeRSI with your preferred backend (`pi`, `claude`, `codex`, or `agy`):

```bash
mkdir -p data/house-prices
kaggle competitions download -c house-prices-advanced-regression-techniques -p data/house-prices
unzip -o data/house-prices/house-prices-advanced-regression-techniques.zip -d data/house-prices

forersi --session kaggle-house-prices \
  --workflow default \
  --task tasks/kaggle/house-prices-cpu.md
```

To adapt this template to another tabular Kaggle competition, replace the dataset directory, target column (`SalePrice`), ID column (`Id`), and competition evaluation metric below.

## Task requirements

- Dataset: read `data/house-prices/train.csv` (`1,460` labeled rows, target `SalePrice`, ID `Id`) and `data/house-prices/test.csv` (`1,459` test rows). Do not modify raw CSV files or load external target lookup tables. [Fixed]
- Optimization objectives: minimize 5-fold stratified out-of-fold log-RMSE (`cv_log_rmse`, lower is better) and locked holdout log-RMSE (`holdout_log_rmse`, lower is better), defined by the competition metric `sqrt(mean((log(y_true) - log(y_pred)) ** 2))`, reported separately under condition `kaggle_cpu`. [Fixed]
- Anti-leakage ruler: on baseline `#0`, create one deterministic 80% development / 20% holdout split (`seed = 42`, stratified across 10 quantiles of `log1p(SalePrice)`) plus deterministic 5-fold stratified development indices, and freeze those row indices unchanged across every candidate. Every imputer, scaler, target encoder, outlier filter (applied only to training-fold rows, never dropping validation or holdout rows), feature selector, and model weight must fit strictly inside each training fold before predicting validation, holdout, or test rows. [Fixed]
- Submission contract: every `valid` evaluation must also generate `submission.csv` for `test.csv` containing exact header `Id,SalePrice`, `1,459` rows matching `test.csv` order, zero `NaN`/`Inf` entries, and strictly positive finite predictions (`SalePrice > 0`). [Fixed]
- Resource budget: local CPU only (no GPU required), capping each evaluation at 4 CPU threads (`OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `n_jobs=4`) and under 30 seconds wall-clock per full evaluation so the team completes multiple hypothesis cycles quickly. [Fixed]
- Allowed changes: feature engineering, domain interactions, missing-value semantics, skew transforms, out-of-fold target encoding, regularized linear models, gradient-boosted trees (`scikit-learn`, `lightgbm`, `xgboost`, `catboost` if installed or installable in the shared `.venv`), stacking, and post-processing that preserves the anti-leakage rules.
- Time budget: 10 minutes active runtime for the quickstart sprint (tell the Coordinator in chat to extend to `30m` or `1h` for deeper leaderboard pushing).

## Agent team

2 Explorers, an elastic Checker pool (`quota = "unlimited"`), 1 Experimenter, and 1 Watchdog reviewing progress every 4 minutes (`watchdog_interval_seconds = 240`).

## Baseline `#0` and evaluation protocol

1. Shared environment and frozen split (`study_framework` / `#0`):
   - Prepare one shared Python virtual environment reuseable across worktrees (using installed scientific packages or `uv venv` / `pip` once in shared storage) and freeze the deterministic 80/20 holdout + 5-fold split indices.
   - Implement a minimal, leak-free `#0` baseline pipeline (`train_and_eval.py`) using simple median/most-frequent imputation, one-hot encoding, and `Ridge` on `log1p(SalePrice)` so `#0` establishes clean `cv_log_rmse` and `holdout_log_rmse` baselines in a few seconds.
2. Candidate evaluation (`kaggle_cpu`):
   - Run the candidate pipeline end to end from its isolated workspace, writing structured metrics and `submission.csv` into the exploration item's `artifacts/` directory:

```bash
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?set to the exploration item's artifacts/ directory}"
mkdir -p "$ARTIFACTS_DIR"

python train_and_eval.py \
  --data-dir data/house-prices \
  --output-dir "$ARTIFACTS_DIR"
```

3. Verification before marking `valid`:
   - Confirm all `1,168` development rows are scored out-of-fold and all `292` locked holdout rows are scored without row drops, confirm zero fold leakage in preprocessing and encoding code, verify `$ARTIFACTS_DIR/submission.csv` has `1,460` lines (header + `1,459` finite positive predictions), and copy the strongest `mature` node's submission to `outputs/kaggle-house-prices/best_submission.csv` ready for `kaggle competitions submit -c house-prices-advanced-regression-techniques -f outputs/kaggle-house-prices/best_submission.csv -m "ForeRSI mature trunk"`.
