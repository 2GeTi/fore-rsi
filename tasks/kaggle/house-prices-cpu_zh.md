# 房价回归预测（本地 CPU）

[English](house-prices-cpu.md) | 简体中文

在普通笔记本 CPU 上用 10 分钟完成内置 Ames 房价数据集的特征探索、防泄漏验证与模型融合。数据集来自 [tidymodels/modeldata](https://github.com/tidymodels/modeldata)（`ames`，MIT 协议，随附于 [data/LICENSE-MODELDATA-MIT.txt](data/LICENSE-MODELDATA-MIT.txt)，整理自 Dean De Cock, 2011），无需 GPU、无需克隆仓库、无需注册网页账号，也无需手动下载数据。

## 启动会话

在任意目录直接启动内置示例任务即可（可按需附加 `--harness claude`、`--harness codex`、`--harness pi` 或 `--harness agy` 指定后端 CLI）：

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu_zh
```

ForeRSI 会自动在独立的会话级工作目录中运行内置示例任务，并将任务文件与随附的 `data/` 数据目录快照到会话内部。直接传入本地任务文件的完整路径（例如 `--task /path/to/house-prices-cpu_zh.md`）同样可用。

## 任务要求

- 数据集：随本任务文件同目录提供 `data/ames_housing.csv.gz`（`<task_file_dir>/data/ames_housing.csv.gz`，共 `2,930` 行完整标注样本、`74` 列，目标列 `Sale_Price`，以 0 起始行号作为 `row_id`；MIT 许可声明见 `data/LICENSE-MODELDATA-MIT.txt`）。使用 `pandas.read_csv` 读取时请指定 `keep_default_na=False`，确保 `Mas_Vnr_Type`（`1,775` 行）与 `Misc_Feature`（`2,824` 行）中的字面量类别 `"None"` 与 Python 标准库 `gzip`、`csv` 保持一致。原始数据保持只读，不使用外部真实房价标签表。
- 优化指标：同时降低 5 折折外对数均方根误差（`cv_log_rmse`）与 20% 独立留出集对数均方根误差（`holdout_log_rmse`），公式为 `sqrt(mean((log(y_true) - log(y_pred)) ** 2))`，两项分别报告。
- 防泄漏切分：在基线 `#0` 按 `log1p(Sale_Price)` 的 10 分位桶冻结 80% 开发集（`2,344` 行）与 20% 留出集（`586` 行）切分（`seed = 42`）及开发集 5 折索引，所有候选共用同一索引。缺失值填充、编码、特征筛选、训练折异常点过滤与模型拟合均严格在各训练折内部完成。
- 交付产物：每次完整评测严格将预测文件写至 `"$ARTIFACTS_DIR/holdout_predictions.csv"`（表头 `row_id,Sale_Price`，按冻结留出集顺序输出 `586` 行正数预测），切勿写入候选工作区当前目录以免污染工作区文件指纹；并将最优已验证文件复制到当前会话目录 `<session_dir>/best_holdout_predictions.csv`。
- 可改范围：特征工程、领域交互特征、偏态变换、折内目标编码、线性模型、梯度提升树（`scikit-learn`、`lightgbm`、`xgboost`、`catboost`）及模型融合。
- 资源与时间预算：仅使用本机 CPU（限 4 线程，单次评测控制在 30 秒内），默认运行 10 分钟（可在 Coordinator 窗格随时延长或提前结束）。

## Agent 团队

2 个 Explorer、1 个 Experimenter、1 个 Checker 与 1 个 Watchdog。

## 评测命令

在 `#0` 建立独立的表格建模工作区（先执行 `git init` 初始化独立仓库，仅包含 `train_and_eval.py` 与冻结切分配置，如中位数/众数填充 + One-Hot + `log1p(Sale_Price)` 上的 `Ridge` 回归，不复制启动目录下的无关文件）。在 `#0` 将本任务文件旁的 `data/ames_housing.csv.gz` 解析为绝对路径 `DATA_PATH`（记入 `shared/experiment_runbook.md` 或只读存放于 `shared/` 下），随后在各候选工作区通过该绝对路径运行评测：

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export DATA_PATH="${DATA_PATH:?请设为本任务文件旁 data/ames_housing.csv.gz 的绝对路径}"
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?请设为当前探索条目的 artifacts/ 目录}"
mkdir -p "$ARTIFACTS_DIR"

python train_and_eval.py \
  --data-path "$DATA_PATH" \
  --output-dir "$ARTIFACTS_DIR"
```

<details>
<summary>可选：生成 Kaggle 竞赛提交文件 submission.csv</summary>

如需向 Kaggle [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) 提交榜单结果，可将 Kaggle 的 `train.csv`（`1,460` 行，主键 `Id`，目标列 `SalePrice`）与 `test.csv`（`1,459` 行）放入候选工作区之外的绝对路径目录，随后在 Coordinator 对话窗格指示切换至该目录、以 `SalePrice` 为目标并将预测输出至 `"$ARTIFACTS_DIR/submission.csv"`（`Id,SalePrice`，共 `1,459` 行）及 `<session_dir>/best_submission.csv`。注意 Kaggle 原始 CSV 也会把真正缺失的数值列（如 `LotFrontage`、`MasVnrArea`、`GarageYrBlt`）写作字面量 `"NA"`，使用 `keep_default_na=False` 读取时需通过 `pd.to_numeric(..., errors="coerce")` 将数值列转为浮点缺失值。

</details>
