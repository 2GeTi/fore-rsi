# House Prices Regression (Local CPU)

English | [简体中文](house-prices-cpu_zh.md)

Optimize feature engineering and tabular regression on a laptop CPU in 10 minutes using the bundled Ames Housing dataset from [tidymodels/modeldata](https://github.com/tidymodels/modeldata) (MIT License in [data/LICENSE-MODELDATA-MIT.txt](data/LICENSE-MODELDATA-MIT.txt), adapted from Dean De Cock, 2011), with no GPU, repository clone, or website signup required.

## Launch

Start the built-in task from any directory (omit `--workflow` for default `rsi-default` supervision, or pass `--workflow task-default` for a direct single-layer run; pass `--harness` if you want to choose a specific CLI backend):

```bash
forersi --session house-prices --task house-prices-cpu
```

ForeRSI runs built-in starter tasks inside an isolated per-session working directory and snapshots the task file and bundled `data/` folder into the session automatically. You can also pass an explicit path to a local copy of this file.

## Task requirements

- Dataset: Bundled alongside this task file at `data/ames_housing.csv.gz` (2,930 labeled rows and 74 columns under the MIT License). Predict `Sale_Price` using the zero-based row index as the row ID. Read the CSV with `keep_default_na=False` in pandas so literal `"None"` category strings (such as masonry veneer or miscellaneous feature columns) stay intact instead of turning into missing values. Keep the raw dataset read-only and do not use external target lookup tables.
- Objectives: Minimize 5-fold out-of-fold log-RMSE (`cv_log_rmse`) and locked 20% holdout log-RMSE (`holdout_log_rmse`). Compute both metrics as `sqrt(mean((log(y_true) - log(y_pred))^2))` and report them separately.
- Split and anti-leakage: On baseline `#0`, freeze a stratified 80% development split (2,344 rows) and 20% holdout split (586 rows) with seed 42 across 10 log-price quantiles, along with 5 shared development folds. Fit every imputer, encoder, feature selector, outlier rule, and model strictly inside each training fold. Inspect per-row errors and diagnostics only on the 80% development folds; keep frozen holdout indices, holdout targets, and any per-row holdout diagnostics out of Explorer-readable `shared/` and `<artifacts_dir>/` (stored in private evaluation storage or read-only harness paths) so `<artifacts_dir>/` reports only aggregate `holdout_log_rmse`.
- Deliverable: Write per-run locked holdout predictions (`row_id,Sale_Price`, 586 positive finite predictions without ground-truth labels) into the private evaluation output directory (`$FRSI_PRIVATE_EVAL_DIR/holdout_predictions.csv`, falling back to `<artifacts_dir>/holdout_predictions.csv` only during standalone runs) rather than inside the candidate checkout. Copy the strongest blind-verified file to `best_holdout_predictions.csv` in the session root directory.
- Scope: Feature engineering, domain interactions, skew transforms, out-of-fold encodings, linear models, tree ensembles, and ensembling. Start `#0` from lightweight standard libraries (`numpy`, `pandas`, `scikit-learn`, or Python stdlib fallback); optional gradient-boosted tree libraries (`LightGBM`, `XGBoost`, `CatBoost`) may be used only when already installed in the local Python environment.
- Resources and time budget: Local CPU only (up to 4 threads, under 30 seconds per run), 10 minutes total runtime, extendable or stoppable anytime in the Coordinator pane.

## Agent team

2 Explorers, 1 Experimenter, 1 Checker, and 1 Watchdog.

## Evaluation

On baseline `#0`, initialize a clean standalone Git workspace containing `train_and_eval.py` (for example median and mode imputation, one-hot encoding, and Ridge regression on log-transformed prices) without copying unrelated files from the launch directory. Inside `train_and_eval.py`, cap BLAS/OpenMP threads (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`) to `4` before importing numerical libraries and create `--output-dir` automatically (`Path(output_dir).mkdir(parents=True, exist_ok=True)`) so the command works identically on Linux, macOS, and Windows PowerShell/cmd. Resolve `data/ames_housing.csv.gz` next to this task file to an absolute path once during startup, record it in `shared/experiment_runbook.md`, keep frozen holdout split metadata and per-row holdout predictions/diagnostics in private evaluation storage (`runtime/private_eval/splits/` and `$FRSI_PRIVATE_EVAL_DIR`) so `<ARTIFACTS_DIR>` carries only development diagnostics and aggregate `holdout_log_rmse`, and evaluate each candidate from its workspace:

```bash
python train_and_eval.py --data-path "<DATA_PATH>" --output-dir "<ARTIFACTS_DIR>"
```

<details>
<summary>Optional: generate a Kaggle competition submission.csv</summary>

To produce a submission file for Kaggle's [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) competition, download Kaggle's `train.csv` (1,460 rows) and `test.csv` (1,459 rows) into an absolute directory outside candidate workspaces. Ask the Coordinator in chat to switch to that directory and predict `SalePrice` indexed by `Id`. Write the 1,459-row output to `<artifacts_dir>/submission.csv` and copy the best verified file to `best_submission.csv` in the session root directory. Because raw Kaggle CSVs encode missing numeric cells (such as LotFrontage, MasVnrArea, and GarageYrBlt) as literal `"NA"`, convert numeric columns with `pandas.to_numeric(..., errors="coerce")` when reading with default NA parsing disabled.

</details>
