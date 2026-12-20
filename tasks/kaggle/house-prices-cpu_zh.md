# 房价回归预测（本地 CPU）

[English](house-prices-cpu.md) | 简体中文

在笔记本电脑 CPU 上用 10 分钟完成内置 Ames 房价数据集的特征探索、防泄漏交叉验证与模型融合。数据集来自 [tidymodels/modeldata](https://github.com/tidymodels/modeldata)（`ames`，MIT 许可声明见 [data/LICENSE-MODELDATA-MIT.txt](data/LICENSE-MODELDATA-MIT.txt)，整理自 Dean De Cock, 2011），无需 GPU、无需克隆仓库，也无需注册网页或手动下载数据。

## 启动会话

在任意目录启动内置示例任务（如需指定 CLI 后端，可附加 `--harness` 参数）：

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu_zh
```

ForeRSI 会自动在独立的会话工作目录中运行内置任务，并将任务文件与随附的 `data/` 数据目录快照到会话内。传入本地任务文件副本路径（如 `--task /path/to/house-prices-cpu_zh.md`）同样支持。

## 任务要求

- 数据集：随本任务文件同目录提供 `data/ames_housing.csv.gz`（共 2,930 行标注样本、74 列，MIT 许可见 `data/LICENSE-MODELDATA-MIT.txt`）。预测目标列为 `Sale_Price`，以 0 起始行号作为 `row_id`。用 `pandas.read_csv` 读取时传入 `keep_default_na=False`，保留 Mas_Vnr_Type 与 Misc_Feature 等列中的字面量类别字符串 `"None"`。原始数据保持只读，不使用外部真实房价标签表。
- 优化指标：同时降低 5 折折外对数均方根误差（`cv_log_rmse`）与 20% 固定留出集对数均方根误差（`holdout_log_rmse`），计算式为 `sqrt(mean((log(y_true) - log(y_pred))^2))`，两项分别报告。
- 防泄漏切分：在基线 `#0` 按 `log1p(Sale_Price)` 的 10 分位桶固定 80% 开发集（2,344 行）与 20% 留出集（586 行）切分（随机种子 42）及开发集 5 折索引，所有候选共用同一切分。缺失值填充、编码、特征筛选、异常点规则与模型拟合都在各训练折内部完成。
- 交付产物：每次评测将预测结果写至 `"$ARTIFACTS_DIR/holdout_predictions.csv"`（表头 `row_id,Sale_Price`，按固定留出集顺序输出 586 行有限正数预测），不要写进候选代码工作区以免改动工作区文件指纹。将最优已验证文件复制到 `<session_dir>/best_holdout_predictions.csv`。
- 可改范围：特征工程、领域交互特征、偏态变换、折外目标编码、线性模型、梯度提升树（scikit-learn、LightGBM、XGBoost、CatBoost）与模型融合。
- 资源与时间预算：仅使用本机 CPU（最多 4 线程，单次评测控制在 30 秒内），默认总时长 10 分钟，可在 Coordinator 窗格随时延长或结束。

## Agent 团队

2 个 Explorer、1 个 Experimenter、1 个 Checker 与 1 个 Watchdog。

## 评测命令

在 `#0` 建立干净的独立 Git 建模工作区，仅包含 `train_and_eval.py`（如中位数与众数填充、One-Hot 编码加 `log1p(Sale_Price)` 上的 Ridge 回归）及切分配置，不复制启动目录下的无关文件。启动时将同目录 `data/ames_housing.csv.gz` 解析为绝对路径 `DATA_PATH` 并记入 `shared/experiment_runbook.md`，随后在各候选工作区运行评测：

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export DATA_PATH="${DATA_PATH:?设为本任务文件旁 data/ames_housing.csv.gz 的绝对路径}"
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?设为当前探索节点的 artifacts/ 目录}"
mkdir -p "$ARTIFACTS_DIR"

python train_and_eval.py \
  --data-path "$DATA_PATH" \
  --output-dir "$ARTIFACTS_DIR"
```

<details>
<summary>可选：生成 Kaggle 竞赛提交文件 submission.csv</summary>

如需向 Kaggle [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) 提交结果，将 Kaggle 的 `train.csv`（1,460 行）与 `test.csv`（1,459 行）放入候选工作区外的独立绝对路径目录。在 Coordinator 对话窗格指示切换到该数据目录，按主键 `Id` 预测 `SalePrice`。将 1,459 行预测结果写至 `"$ARTIFACTS_DIR/submission.csv"`，并将最优已验证文件复制到 `<session_dir>/best_submission.csv`。Kaggle 原始 CSV 会把缺失数值列（如 LotFrontage、MasVnrArea、GarageYrBlt）记为字面量 `"NA"`；传入 `keep_default_na=False` 读取时需用 `pd.to_numeric(..., errors="coerce")` 转换数值列。

</details>
