# 示例任务

[English](README.md) | 简体中文

可直接传给 `--task` 运行的任务说明模板。安装 `forersi` 后可在任意目录直接运行随包内置的本地 CPU 房价预测任务（`--task house-prices-cpu_zh`，无需克隆仓库、无需 GPU 或注册网页）；GPU 集群可复制推理优化或工作流演进模板，按实际设备与路径调整后启动。分布式 SGLang（分离式推理）吞吐优化、Google Quantum AI 量子编译与本地 CPU 示例的经核验实证成绩见[真实硬件与算法实证](../README_zh.md#真实硬件与算法实证)。

## 启动示例任务

运行内置本地 CPU 房价回归示例（默认启用 `rsi-default` 外层工作流演进；若只想单层直接运行 10 分钟建模任务，加上 `--workflow task-default`）：

```bash
forersi --session house-prices --task house-prices-cpu_zh
```

可按需加上 `--harness`（指定 CLI 后端）与 `--model`。硬件配额、权重路径与时间预算可在启动前编辑任务文件副本，也可在启动后直接在 Coordinator 窗格调整。编写自定义任务见[编写任务说明](../docs/guide_zh.md#编写任务说明)。

## 表格数据建模（内层工作流：`task-default`）

| 任务 | 目标与硬件 | 团队与预算 |
| --- | --- | --- |
| [房价回归预测（本地 CPU）](kaggle/house-prices-cpu_zh.md) | 在本机 4 线程 CPU 上基于随包内置的 MIT 许可 `tidymodels/modeldata` Ames 房价数据集（`--task house-prices-cpu_zh`）降低 5 折与留出集对数均方根误差，支持可选导出 Kaggle 提交文件 | 2 Explorer、1 Experimenter、1 Checker、1 Watchdog，10 分钟 |

## 推理优化（内层工作流：`task-inference`）

| 任务 | 目标与硬件 | 团队与预算 |
| --- | --- | --- |
| [SGLang 吞吐优化（TP2）](inference/sglang-throughput_zh.md) | 优化 SGLang 上 BF16 `Qwen/Qwen3.5-35B-A3B` 在并发 1 与 16 下的输出吞吐与 TPOT（单实例最多 2 张 A100，并行评测最多 4 张 A100） | 4 Explorer、4 Experimenter、1 Checker、1 Watchdog，24 小时 |
| [SGLang 单卡 A100 推理优化（AgentX）](inference/sglang-single-a100_zh.md) | 优化单张 A100 80GB 上 BF16 `Qwen/Qwen3.5-35B-A3B`（256K 上下文）在 AgentX 多轮编码负载下的流式推理性能（共享集群最多并行借用 4 张空闲 A100） | 4 Explorer、4 Experimenter、1 Checker、1 Watchdog，8 小时 |

## 工作流演进（`--workflow rsi-default`）

| 任务 | 目标与验证 | 团队 |
| --- | --- | --- |
| [监督与改进 Task-Inference 推理工作流](rsi-default/rsi-inference_zh.md) | 基于内层会话真实运行记录改进 `src/forersi/workflows/task/inference`，交付经实验验证与独立审查的 `--workflow <dir>` 工作流目录 | 1 Supervisor、1 跨模型家族 Checker |
