# Kaggle 房价回归预测

[English](house-prices-cpu.md) | 简体中文

在普通笔记本 CPU 上用 10 分钟完成 [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) 的特征探索、防泄漏验证与模型融合，交付整洁的建模代码与可直接提交的 `submission.csv`。

## 数据准备与启动

将 `train.csv` 与 `test.csv` 下载解压到 `data/house-prices/`（可通过 [Kaggle CLI](https://github.com/Kaggle/kaggle-api) 或手动放入），随后启动会话：

```bash
mkdir -p data/house-prices
kaggle competitions download -c house-prices-advanced-regression-techniques -p data/house-prices
unzip -o data/house-prices/house-prices-advanced-regression-techniques.zip -d data/house-prices

forersi --session kaggle-house-prices \
  --workflow task-default \
  --task tasks/kaggle/house-prices-cpu_zh.md
```

## 任务要求

- 数据集：`data/house-prices/train.csv`（`1,460` 行，目标列 `SalePrice`，主键 `Id`）与 `data/house-prices/test.csv`（`1,459` 行）。原始 CSV 保持只读，不使用外部真实房价标签表。
- 优化指标：同时降低 5 折折外对数均方根误差（`cv_log_rmse`）与 20% 独立留出集对数均方根误差（`holdout_log_rmse`），公式为 `sqrt(mean((log(y_true) - log(y_pred)) ** 2))`，两项分别报告。
- 防泄漏切分：在基线 `#0` 按 `log1p(SalePrice)` 的 10 分位桶冻结 80% 开发集 / 20% 留出集切分（`seed = 42`）及开发集 5 折索引，所有候选共用同一索引。缺失值填充、编码、特征筛选、训练折异常点过滤与模型拟合均严格在各训练折内部完成。
- 交付产物：每次完整评测生成 `submission.csv`（表头 `Id,SalePrice`，按 `test.csv` 顺序输出 `1,459` 行正数预测），并将最优结果同步至 `outputs/kaggle-house-prices/best_submission.csv`。
- 可改范围：特征工程、缺失值语义、目标变换、折内目标编码、线性模型、梯度提升树（`scikit-learn`、`lightgbm`、`xgboost`、`catboost`）及模型融合。
- 资源与时间预算：仅使用本机 CPU（限 4 线程，单次评测控制在 30 秒内），默认运行 10 分钟（可在 Coordinator 窗格随时延长）。

## Agent 团队

2 个 Explorer、1 个 Experimenter、1 个 Checker 与 1 个 Watchdog。

## 评测命令

在冻结切分上先建立简洁零泄漏的 `#0` 基线 `train_and_eval.py`（如中位数/众数填充 + One-Hot + `log1p(SalePrice)` 上的 `Ridge` 回归），随后在各候选工作区运行评测：

```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?请设为当前探索条目的 artifacts/ 目录}"
mkdir -p "$ARTIFACTS_DIR"

python train_and_eval.py \
  --data-dir data/house-prices \
  --output-dir "$ARTIFACTS_DIR"
```
