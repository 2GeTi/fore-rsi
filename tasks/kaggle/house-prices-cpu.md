# House Prices Regression (Local CPU)

English | [简体中文](house-prices-cpu_zh.md)

Optimize feature engineering and tabular regression on a laptop CPU in 10 minutes using the bundled Ames Housing dataset from [tidymodels/modeldata](https://github.com/tidymodels/modeldata) (`ames`, MIT License in [data/LICENSE-MODELDATA-MIT.txt](data/LICENSE-MODELDATA-MIT.txt), adapted from Dean De Cock, 2011), with no GPU, repository clone, or website signup required.

## Launch

Start the built-in task from any directory (pass `--harness` if you want to choose a specific CLI backend):

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu
```

ForeRSI runs built-in starter tasks inside an isolated per-session working directory and snapshots the task file and bundled `data/` directory into the session automatically. Passing an explicit path to a local copy of this file (such as `--task /path/to/house-prices-cpu.md`) also works.

## Task requirements

- Dataset: Bundled next to this task file at `data/ames_housing.csv.gz` (2,930 labeled rows and 74 columns, MIT License in `data/LICENSE-MODELDATA-MIT.txt`). Predict `Sale_Price` using the zero-based row index as `row_id`. Pass `keep_default_na=False` to `pandas.read_csv` so literal `"None"` category strings (in columns such as Mas_Vnr_Type and Misc_Feature) stay intact rather than turning into missing values. Keep the raw dataset read-only and do not use external target lookup tables.
- Objectives: Minimize 5-fold out-of-fold log-RMSE (`cv_log_rmse`) and locked 20% holdout log-RMSE (`holdout_log_rmse`), computed as `sqrt(mean((log(y_true) - log(y_pred))^2))` and reported separately.
- Split and anti-leakage: On baseline `#0`, freeze a stratified 80% development (2,344 rows) and 20% holdout (586 rows) split with seed 42 across 10 quantiles of `log1p(Sale_Price)`, plus 5 development folds shared across all candidates. Fit every imputer, encoder, feature selector, outlier rule, and model strictly inside each training fold.
- Deliverable: Write per-run predictions to `"$ARTIFACTS_DIR/holdout_predictions.csv"` (`row_id,Sale_Price`, 586 positive finite predictions in locked holdout order) rather than inside the candidate checkout. Copy the best verified file to `<session_dir>/best_holdout_predictions.csv`.
- Scope: Feature engineering, domain interactions, skew transforms, out-of-fold encodings, linear models, gradient-boosted trees (scikit-learn, LightGBM, XGBoost, CatBoost), and ensembling.
- Resources and time budget: Local CPU only (up to 4 threads, under 30 seconds per run), 10 minutes total runtime, extendable or stoppable anytime in the Coordinator pane.

## Agent team

2 Explorers, 1 Experimenter, 1 Checker, and 1 Watchdog.

## Evaluation

Initialize a clean standalone Git workspace on `#0` containing `train_and_eval.py` (for example median and mode imputation, one-hot encoding, and Ridge regression on `log1p(Sale_Price)`) without copying unrelated files from the launch directory. Resolve `data/ames_housing.csv.gz` next to this task file to an absolute `DATA_PATH` once during startup, record it in `shared/experiment_runbook.md`, and evaluate each candidate from its workspace:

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

To produce a submission file for Kaggle's [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) competition, download Kaggle's `train.csv` (1,460 rows) and `test.csv` (1,459 rows) into an absolute directory outside candidate workspaces. Instruct the Coordinator in chat to switch to that directory and predict `SalePrice` indexed by `Id`. Write the 1,459-row output to `"$ARTIFACTS_DIR/submission.csv"` and copy the best verified file to `<session_dir>/best_submission.csv`. Raw Kaggle CSVs encode missing numeric cells (such as LotFrontage, MasVnrArea, and GarageYrBlt) as literal `"NA"`; when reading with `keep_default_na=False`, convert numeric columns via `pd.to_numeric(..., errors="coerce")`.

</details>
