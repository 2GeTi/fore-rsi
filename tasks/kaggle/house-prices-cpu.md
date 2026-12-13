# Kaggle House Prices Regression

English | [简体中文](house-prices-cpu_zh.md)

Optimize feature engineering and tabular regression on a laptop CPU in 10 minutes using Kaggle's [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) dataset, delivering a leak-free modeling codebase and a ready-to-submit `submission.csv`.

## Prepare data and launch

Download `train.csv` and `test.csv` into `data/house-prices/` (via the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) or manually), then launch ForeRSI:

```bash
mkdir -p data/house-prices
kaggle competitions download -c house-prices-advanced-regression-techniques -p data/house-prices
unzip -o data/house-prices/house-prices-advanced-regression-techniques.zip -d data/house-prices

forersi --session kaggle-house-prices \
  --workflow task-default \
  --task tasks/kaggle/house-prices-cpu.md
```

## Task requirements

- Data: `data/house-prices/train.csv` (`1,460` rows, target `SalePrice`, key `Id`) and `data/house-prices/test.csv` (`1,459` rows). Keep raw CSVs read-only and do not use external target lookup tables.
- Objectives: minimize 5-fold out-of-fold log-RMSE (`cv_log_rmse`) and locked 20% holdout log-RMSE (`holdout_log_rmse`), computed as `sqrt(mean((log(y_true) - log(y_pred)) ** 2))` and reported separately.
- Split and anti-leakage: on baseline `#0`, freeze a stratified 80% development / 20% holdout split (`seed = 42`, 10 quantiles of `log1p(SalePrice)`) and 5 development folds shared across all candidates. Fit every preprocessor, encoder, feature selector, outlier rule, and model strictly inside each training fold.
- Deliverable: generate `submission.csv` (`Id,SalePrice`, `1,459` positive finite predictions in `test.csv` order) on every full run, and copy the best verified file to `outputs/kaggle-house-prices/best_submission.csv`.
- Scope: feature engineering, missing-value semantics, target transforms, out-of-fold encodings, linear models, gradient-boosted trees (`scikit-learn`, `lightgbm`, `xgboost`, `catboost`), and ensembling.
- Resources and time budget: local CPU only (up to 4 threads, under 30 seconds per run), 10 minutes total runtime (extendable in the Coordinator pane).

## Agent team

2 Explorers, 1 Experimenter, 1 Checker, and 1 Watchdog.

## Evaluation

Establish a clean `#0` baseline (`train_and_eval.py`, e.g. median/mode imputation + one-hot encoding + `Ridge` on `log1p(SalePrice)`) on the frozen split, then evaluate each candidate from its workspace:

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?set to the exploration item's artifacts/ directory}"
mkdir -p "$ARTIFACTS_DIR"

python train_and_eval.py \
  --data-dir data/house-prices \
  --output-dir "$ARTIFACTS_DIR"
```
