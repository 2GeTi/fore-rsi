# Kaggle 房价回归预测

[English](house-prices-cpu.md) | 简体中文

无需 GPU，在普通笔记本 CPU 上用 10 分钟体验完整的多 Agent 并行探索、防数据穿越独立盲审与交叉验证闭环。任务采用 Kaggle 常驻入门赛 [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)，最终交付结构整洁的特征与建模代码库，以及可直接上传打榜的 `submission.csv`。

## 数据准备与启动命令

使用 [Kaggle CLI](https://github.com/Kaggle/kaggle-api) 将 `train.csv` 和 `test.csv` 下载解压到 `data/house-prices/`（或从网页下载后手动放入该目录），然后选择你已登录的后端（`pi`、`claude`、`codex` 或 `agy`）启动：

```bash
mkdir -p data/house-prices
kaggle competitions download -c house-prices-advanced-regression-techniques -p data/house-prices
unzip -o data/house-prices/house-prices-advanced-regression-techniques.zip -d data/house-prices

forersi --session kaggle-house-prices \
  --workflow default \
  --task tasks/kaggle/house-prices-cpu_zh.md
```

迁移到其他 Kaggle 表格或算法赛题时，只需替换下方的数据目录、目标列名（`SalePrice`）、主键列（`Id`）与官方评分公式。

## 任务要求

- 数据范围：读取 `data/house-prices/train.csv`（`1,460` 行带标签样本，目标列 `SalePrice`，主键 `Id`）与 `data/house-prices/test.csv`（`1,459` 行测试样本）。不得修改原始 CSV，也不得引入外部真实房价标签表。[固定]
- 优化目标：在工况 `kaggle_cpu` 下同时降低 5 折分层折外对数均方根误差（`cv_log_rmse`，越低越好）与独立锁定留出集对数均方根误差（`holdout_log_rmse`，越低越好），计算口径与官方一致：`sqrt(mean((log(y_true) - log(y_pred)) ** 2))`，两项指标分别报告。[固定]
- 防数据穿越标尺：在基线 `#0` 阶段按 `log1p(SalePrice)` 的 10 分位桶做一次确定性 80% 开发集 / 20% 独立留出集切分（`seed = 42`）以及开发集内的 5 折分层索引，并将索引冻结复用，后续任何分支不得改动。所有缺失值填充、标准化、目标编码、特征筛选、异常样本剔除（仅允许在训练折内剔除，严禁丢弃验证折或留出集样本）与模型拟合，都必须严格在各训练折内部完成后再变换验证折、留出集与测试集。[固定]
- 提交文件契约：每次 `valid` 评测都必须同步生成 `submission.csv`，表头严格为 `Id,SalePrice`，共 `1,459` 行预测且顺序与 `test.csv` 一致，不含 `NaN`/`Inf` 且所有预测值严格大于 0。[固定]
- 资源预算：仅使用本机 CPU，单次评测限制最多 4 线程（`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`n_jobs=4`），全量 5 折 + 留出集评测耗时控制在 30 秒以内，确保短时间内完成多轮有效假设验证。[固定]
- 允许修改的范围：领域特征工程、交叉特征、缺失值语义建模、偏态变换、折内目标编码、正则化线性模型、梯度提升树（`scikit-learn`、`lightgbm`、`xgboost`、`catboost`）、多层融合（Stacking / Blending）与满足防泄漏约束的后处理。
- 时间预算：快速体验默认 10 分钟活跃运行时长（如需深度冲榜，可在启动后直接在 Coordinator 窗格交代延长至 `30m` 或 `1h`）。
- 记录语言：所有面向读者的文本（任务目标、方案说明与结论、实验报告、巡查报告）均使用简洁通顺的简体中文；命令行参数、指标名、代码标识符与路径保留原名。

## Agent 团队

配置 2 个 Explorer、弹性 Checker 审查池（`quota = "unlimited"`）、1 个 Experimenter，以及每 4 分钟巡查一次的 1 个 Watchdog（`watchdog_interval_seconds = 240`）。

## 基线 `#0` 与评测流程

1. 共享环境与冻结切分（`study_framework` / `#0`）：
   - 在共享目录准备一套各分支可直接复用的 Python 环境，并生成冻结的 80/20 留出集与 5 折分层索引。
   - 实现简洁、零泄漏的 `#0` 基线脚本 `train_and_eval.py`（中位数/众数填充 + One-Hot 编码 + `log1p(SalePrice)` 上的 `Ridge` 回归），在数秒内跑出干净的 `#0` `cv_log_rmse` 与 `holdout_log_rmse`。
2. 候选方案评测（`kaggle_cpu`）：
   - 在候选分支独立工作区内完整运行训练、验证与测试集预测，将结构化指标与 `submission.csv` 写入当前探索节点的 `artifacts/` 目录：

```bash
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?请设为当前探索条目的 artifacts/ 目录}"
mkdir -p "$ARTIFACTS_DIR"

python train_and_eval.py \
  --data-dir data/house-prices \
  --output-dir "$ARTIFACTS_DIR"
```

3. `valid` 验收与交付：
   - 核对 `1,168` 条开发样本折外预测与 `292` 条留出集样本无任何遗漏，审查特征与编码代码无跨折泄漏，校验 `$ARTIFACTS_DIR/submission.csv` 共 `1,460` 行（表头 + `1,459` 条正数有效预测），并将当前最强 `mature` 节点的提交文件同步为 `outputs/kaggle-house-prices/best_submission.csv`，可直接执行 `kaggle competitions submit -c house-prices-advanced-regression-techniques -f outputs/kaggle-house-prices/best_submission.csv -m "ForeRSI mature trunk"` 上传提交。
