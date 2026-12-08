# 示例任务

[English](README.md) | 简体中文

本目录提供可直接通过 `--task` 传给 `forersi` 运行的任务说明文件，也可复制后按实际硬件环境与代码仓库做定制。推理优化任务围绕“一个模型 × 一个芯片 × 一个特定集群负载状态，交付一套极致定制化推理代码”展开，明确锁定目标模型与精度、部署芯片与集群实验资源以及目标并发负载。

## 运行示例任务

在交互式终端中进入 ForeRSI 根目录，指定会话名称并传入 `--workflow inference` 与任务文件：

```bash
forersi --session sglang-throughput \
  --workflow inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/task-workflows/inference-optimization/sglang-throughput_zh.md
```

`--harness`（可选 `pi`、`codex`、`claude` 或 `agy`，默认为 `pi`）与 `--model`（默认使用所选后端配置的模型）可按需修改或省略。ForeRSI 会自动检查并准备所选 Agent CLI 与登录凭据，打开工作区后将任务文件交给 Coordinator 并立即启动团队。如需适配你所在集群的 GPU 数量、模型权重路径或时间预算，可在启动前修改任务文件副本，或在启动后直接在 Coordinator 对话窗格中说明变更。

为自有项目编写任务文件的方法与模板见用户指南中的[编写任务说明](../docs/guide_zh.md#编写任务说明)。

## 任务工作流：推理优化

| 任务 | 目标与硬件范围 | 团队规模与预算 |
| --- | --- | --- |
| [SGLang 吞吐优化（TP2）](task-workflows/inference-optimization/sglang-throughput_zh.md) | 在 SGLang 上优化 BF16 `Qwen/Qwen3.5-35B-A3B` 在并发 1 与 16 下的输出吞吐与 TPOT；单个服务最多使用 2 张 NVIDIA A100（全队并行实验池最多 4 张 A100），使用 `foretoken perf` 与 `foretoken eval` 评测 | 4 Explorer、弹性 Checker 审查池、最多 4 Experimenter、1 Watchdog · 24 小时 |
| [SGLang 单卡 A100 推理优化（AgentX）](task-workflows/inference-optimization/sglang-single-a100_zh.md) | 基于 SGLang `v0.5.23` 交付单张 NVIDIA A100 80GB（`TP=1`）下的 BF16 `Qwen/Qwen3.5-35B-A3B`（原生 256K 上下文）AgentX `_256k` 多轮会话流式推理实现（共享集群最多同时动态选用 4 张空闲 A100，评测并发 1 与 16） | 4 Explorer、弹性 Checker 审查池、最多 4 Experimenter、1 Watchdog（`agy` `gemini-4-neon` `high`）· 8 小时 |

## RSI 工作流

| 任务 | 目标与评测方式 | 团队规模与预算 |
| --- | --- | --- |
| [监督与改进 Inference 推理工作流](rsi-workflows/rsi-inference_zh.md) | 使用 `--workflow rsi-default` 以 `src/forersi/task_workflows/inference` 快照作为初始 `#0`（或从零搭建首版），结合内层原始记录监督、`Designer` 异步过程设计与重构及旧代码自动备份（`forersi.preflight_workflow_directory` + 历史节点回放）以及 `Supervisor` 独立审查与原生 Bash 切换（`runtime/.workflow-switch`、`forersi resume`、`--reference` 启动），交付可直接传给 `--workflow <dir>` 复用的工作流目录 | 1 Designer（`high`）、1 跨厂商 Supervisor（`high`） |
