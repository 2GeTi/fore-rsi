# 房价回归预测（本地 CPU）

[English](house-prices-cpu.md) | 简体中文

在笔记本电脑 CPU 上用 10 分钟完成内置 Ames 房价数据集的特征探索、防泄漏交叉验证与模型融合。数据集来自 [tidymodels/modeldata](https://github.com/tidymodels/modeldata)（MIT 许可声明见 [data/LICENSE-MODELDATA-MIT.txt](data/LICENSE-MODELDATA-MIT.txt)，整理自 Dean De Cock, 2011），无需 GPU、无需克隆仓库，也无需注册网页或手动下载数据。

## 启动会话

在任意目录启动内置示例任务（省略 `--workflow` 时默认使用 `rsi-default` 双层监督，传入 `--workflow task-default` 可单层直接运行；如需指定 CLI 后端，可附加 `--harness` 参数）：

```bash
forersi --session house-prices --task house-prices-cpu_zh
```

ForeRSI 会自动在独立的会话工作目录中运行内置任务，并将任务文件与随附的 `data/` 数据目录快照到会话内。你也可以直接传入本地任务文件副本的路径启动。

## 任务要求

- 数据集：随本任务文件同目录提供 `data/ames_housing.csv.gz`（共 2,930 行标注样本、74 列，遵循 MIT 许可）。预测目标列为 `Sale_Price`，以 0 起始行号作为样本编号。使用 pandas 读取 CSV 时传入 `keep_default_na=False`，以便保留外墙饰面与附属设施等列中的字面量类别 `"None"`，避免误判为缺失值。原始数据保持只读，不使用外部真实房价标签表。
- 优化指标：同时降低 5 折折外对数均方根误差（`cv_log_rmse`）与 20% 固定留出集对数均方根误差（`holdout_log_rmse`）。两项指标均按 `sqrt(mean((log(y_true) - log(y_pred))^2))` 计算并分别报告。
- 防泄漏切分：在基线 `#0` 按对数房价的 10 分位桶固定 80% 开发集（2,344 行）与 20% 留出集（586 行）切分（随机种子 42）及开发集 5 折索引，所有候选分支共用同一切分。缺失值填充、类别编码、特征筛选、异常点过滤与模型拟合均限制在各训练折内部完成。探索与误差排查只细查 80% 开发集折外明细；冻结的 20% 留出集索引、真实标签及逐样本留出误差诊断均不放进探索者可读的 `shared/` 或 `<artifacts_dir>/`（统一存放在私有评测目录或外部只读路径），`<artifacts_dir>/` 与报告对留出集仅输出聚合指标 `holdout_log_rmse`。
- 交付产物：每次评测将固定留出集预测结果（表头为 `row_id,Sale_Price`，586 行有限正数预测，不含真实标签）写至私有评测目录 `$FRSI_PRIVATE_EVAL_DIR/holdout_predictions.csv`（仅在独立脱离调度器试跑时回退到 `<artifacts_dir>/holdout_predictions.csv`），不要写进候选代码工作区以免改动工作区文件指纹。将最优并通过盲审的预测文件复制到会话根目录的 `best_holdout_predictions.csv`。
- 可改范围：特征工程、领域交互特征、偏态变换、折外目标编码、线性模型、树模型与模型融合。基线 `#0` 从轻量标准库起步（`numpy`、`pandas`、`scikit-learn` 或 Python 标准库回退）；`LightGBM`、`XGBoost`、`CatBoost` 等梯度提升库仅作为当前 Python 环境已安装时的可选项，不作为前置依赖。
- 资源与时间预算：仅使用本机 CPU（最多 4 线程，单次评测控制在 30 秒内），默认总时长 10 分钟，可在 Coordinator 窗格随时延长或结束。

## Agent 团队

2 个 Explorer、1 个 Experimenter、1 个 Checker 与 1 个 Watchdog。

## 评测命令

在基线 `#0` 建立干净的独立 Git 建模工作区，仅放置 `train_and_eval.py`（如中位数与众数填充、独热编码加对数房价上的 Ridge 回归），不复制启动目录下的无关文件。在 `train_and_eval.py` 内部导入数值库前自动将 `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS` 限制为 `4`，并自动创建 `--output-dir` 目录（`Path(output_dir).mkdir(parents=True, exist_ok=True)`），确保在 Linux、macOS 与 Windows PowerShell/cmd 下均可直接运行。启动时将同目录 `data/ames_housing.csv.gz` 解析为绝对路径并记入 `shared/experiment_runbook.md`，将冻结留出集切分与逐行留出预测诊断留在私有评测路径（`runtime/private_eval/splits/` 与 `$FRSI_PRIVATE_EVAL_DIR`），`<ARTIFACTS_DIR>` 仅保存开发集诊断和聚合 `holdout_log_rmse`，随后在各候选工作区运行评测：

```bash
python train_and_eval.py --data-path "<DATA_PATH>" --output-dir "<ARTIFACTS_DIR>"
```

<details>
<summary>可选：生成 Kaggle 竞赛提交文件 submission.csv</summary>

如需向 Kaggle [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) 提交结果，将官方 `train.csv`（1,460 行）与 `test.csv`（1,459 行）放入候选工作区外的独立绝对路径目录。在 Coordinator 对话窗格指示切换到该数据目录，按主键 `Id` 预测目标房价列。将 1,459 行预测结果写至 `<artifacts_dir>/submission.csv`，并将最优已验证文件复制到会话根目录的 `best_submission.csv`。由于 Kaggle 原始 CSV 会把部分缺失数值记为字面量 `"NA"`，关闭默认缺失值解析读取后，对数值列调用 `pandas.to_numeric(..., errors="coerce")` 完成转换。

</details>
