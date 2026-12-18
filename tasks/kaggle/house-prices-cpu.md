# House Prices Regression (Local CPU)

English | [简体中文](house-prices-cpu_zh.md)

Optimize feature engineering and tabular regression on a laptop CPU in 10 minutes using the bundled Ames Housing dataset from [tidymodels/modeldata](https://github.com/tidymodels/modeldata) (`ames`, MIT License in [data/LICENSE-MODELDATA-MIT.txt](data/LICENSE-MODELDATA-MIT.txt), adapted from Dean De Cock, 2011), with no GPU, no repository clone, and no website signup required.

## Launch

Run the built-in starter task directly from any directory (add `--harness claude`, `--harness codex`, `--harness pi`, or `--harness agy` to select your preferred CLI backend):

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu
```

ForeRSI runs built-in starter tasks in an isolated per-session working directory and snapshots the task file and its bundled `data/` directory into the session automatically. Passing an explicit path to a local copy of this task file (for example `--task /path/to/house-prices-cpu.md`) also works.

## Task requirements

- Data: bundled alongside this task file at `data/ames_housing.csv.gz` (`<task_file_dir>/data/ames_housing.csv.gz`; `2,930` labeled rows, `74` columns, target `Sale_Price`, zero-based row index as `row_id`; `tidymodels/modeldata` MIT License in `data/LICENSE-MODELDATA-MIT.txt`). When reading with `pandas.read_csv`, pass `keep_default_na=False` so literal `"None"` category strings in `Mas_Vnr_Type` (`1,775` rows) and `Misc_Feature` (`2,824` rows) match Python stdlib `gzip` and `csv`. Keep the raw dataset read-only and do not use external target lookup tables.
- Objectives: minimize 5-fold out-of-fold log-RMSE (`cv_log_rmse`) and locked 20% holdout log-RMSE (`holdout_log_rmse`), computed as `sqrt(mean((log(y_true) - log(y_pred)) ** 2))` and reported separately.
- Split and anti-leakage: on baseline `#0`, freeze a stratified 80% development (`2,344` rows) / 20% holdout (`586` rows) split (`seed = 42`, 10 quantiles of `log1p(Sale_Price)`) and 5 development folds shared across all candidates. Fit every preprocessor, encoder, feature selector, outlier rule, and model strictly inside each training fold.
- Deliverable: write per-run predictions strictly to `"$ARTIFACTS_DIR/holdout_predictions.csv"` (`row_id,Sale_Price`, `586` positive finite predictions in locked holdout order) rather than into the candidate workspace directory so evaluation never dirties the workspace checkout, and copy the best verified file to `<session_dir>/best_holdout_predictions.csv`.
- Scope: feature engineering, domain interactions, skew transforms, out-of-fold encodings, linear models, gradient-boosted trees (`scikit-learn`, `lightgbm`, `xgboost`, `catboost`), and ensembling.
- Resources and time budget: local CPU only (up to 4 threads, under 30 seconds per run), 10 minutes total runtime (extendable or stoppable anytime in the Coordinator pane).

## Agent team

2 Explorers, 1 Experimenter, 1 Checker, and 1 Watchdog.

## Evaluation

Create a clean standalone tabular workspace for baseline `#0` (initialized with `git init` and containing `train_and_eval.py`, e.g. median/mode imputation + one-hot encoding + `Ridge` on `log1p(Sale_Price)`, without copying unrelated files from the launch directory). Resolve `data/ames_housing.csv.gz` alongside this task file to an absolute `DATA_PATH` once on `#0` (recording it in `shared/experiment_runbook.md` or staging a read-only copy under `shared/`), then evaluate each candidate from its workspace using that absolute path:

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export DATA_PATH="${DATA_PATH:?set to the absolute path of data/ames_housing.csv.gz alongside this task file}"
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?set to the exploration item's artifacts/ directory}"
mkdir -p "$ARTIFACTS_DIR"

python train_and_eval.py \
  --data-path "$DATA_PATH" \
  --output-dir "$ARTIFACTS_DIR"
```

<details>
<summary>Optional: generate a Kaggle competition submission.csv</summary>

If you also want to submit to Kaggle's [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) competition, download Kaggle's `train.csv` (`1,460` rows, `Id`, `SalePrice`) and `test.csv` (`1,459` rows) into an absolute directory outside candidate workspaces, then instruct the Coordinator in chat to switch to that directory, target `SalePrice`, and write `submission.csv` (`Id,SalePrice`, `1,459` rows) under `"$ARTIFACTS_DIR/submission.csv"` and `<session_dir>/best_submission.csv`. Note that raw Kaggle CSVs also encode genuinely missing numeric cells (such as `LotFrontage`, `MasVnrArea`, and `GarageYrBlt`) as literal `"NA"`, so coerce numeric columns with `pd.to_numeric(..., errors="coerce")` when reading with `keep_default_na=False`.

</details>
