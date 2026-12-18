# 示例任务

[English](README.md) | 简体中文

可直接传给 `--task` 运行的任务模板。安装 `forersi` 后可在任意目录直接运行内置本地 CPU 房价预测示例（`--task house-prices-cpu_zh`，无需克隆仓库、无需 GPU 或注册网页）；GPU 环境可复制并按实际硬件与路径调整推理优化或工作流演进模板。

## 启动方式

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu_zh
```

可按需附加 `--harness`（`pi`、`codex`、`claude` 或 `agy`）与 `--model`。硬件配额、权重路径与预算可在启动前编辑任务文件，也可在启动后直接在 Coordinator 窗格调整。自定义任务写法见[编写任务说明](../docs/guide_zh.md#编写任务说明)。

## 表格数据建模（`--workflow task-default`）

| 任务 | 目标与硬件 | 团队与预算 |
| --- | --- | --- |
| [房价回归预测（本地 CPU）](kaggle/house-prices-cpu_zh.md) | 在本机 CPU（4 线程）上基于随包内置的 MIT 许可 `tidymodels/modeldata` Ames 房价数据集（`--task house-prices-cpu_zh`，免克隆仓库、免注册下载）降低 5 折与留出集对数均方根误差，支持可选切换 Kaggle 提交模式 | 2 Explorer、1 Experimenter、1 Checker、1 Watchdog · 10 分钟 |

## 推理优化（`--workflow task-inference`）

| 任务 | 目标与硬件 | 团队与预算 |
| --- | --- | --- |
| [SGLang 吞吐优化（TP2）](inference/sglang-throughput_zh.md) | 优化 SGLang 上 BF16 `Qwen/Qwen3.5-35B-A3B` 在并发 1 与 16 下的输出吞吐与 TPOT（单实例最多 2 张 A100，并行评测最多 4 张 A100） | 4 Explorer、4 Experimenter、1 Checker、1 Watchdog · 24 小时 |
| [SGLang 单卡 A100 推理优化（AgentX）](inference/sglang-single-a100_zh.md) | 优化单张 A100 80GB 上 BF16 `Qwen/Qwen3.5-35B-A3B`（256K 上下文）在 AgentX 多轮编码负载下的流式推理性能（共享集群最多并行使用 4 张空闲 A100） | 4 Explorer、4 Experimenter、1 Checker、1 Watchdog · 8 小时 |

## 工作流演进（`--workflow rsi-default`）

| 任务 | 目标与验证 | 团队 |
| --- | --- | --- |
| [监督与改进 Task-Inference 推理工作流](rsi-default/rsi-inference_zh.md) | 基于内层会话真实运行记录改进 `src/forersi/workflows/task/inference`，交付经实验验证与独立盲审的 `--workflow <dir>` 工作流目录 | 1 Supervisor、1 跨模型家族 Checker |
