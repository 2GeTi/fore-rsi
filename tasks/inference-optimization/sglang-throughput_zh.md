# SGLang 吞吐优化

[English](sglang-throughput.md) | 简体中文

## 任务要求

- 目标模型：`Qwen/Qwen3.5-35B-A3B`。[固定]
- 推理引擎：SGLang，使用任务运行环境提供的 CUDA 环境。[固定]
- 优化目标：在请求并发数 1 和 16 下提高总输出吞吐量（tokens/s），降低每输出 token 平均耗时（TPOT，ms/token）。各并发档位单独报告结果。[固定]
- 数值精度：BF16。[固定]
- 初始配置：双路张量并行（TP2），上下文长度 262,144 tokens。在满足评测负载与固定约束的前提下，可以调整并行方式、上下文长度、缓存参数与计算阶段编排。
- 最终部署资源上限：单机最多 2 张 NVIDIA A100 GPU；目标模型、辅助模型与前端工作负载的容器资源限制总和不得超过 32 核 CPU 与 250G 主机内存。[固定]
- 实验资源粒度：完整候选服务不得超出最终部署资源上限；算子、编译与正确性验证实验可使用更少资源（包括单张 GPU）。
- 可用实验资源：全队并行实验合计最多使用 4 张 NVIDIA A100 GPU。在启动时提供的集群、命名空间与主机权限及宿主机实际容量范围内调度 CPU、内存与存储。[固定]
- 允许修改的范围：在固定要求和授权资源范围内，可修改任意层级的实现与配置，包括算法、辅助模型及其权重、运行编排布局。
- 工作时长：从任务开始执行起总预算 24 小时。[固定]

## Agent 团队

4 个 Explorer、4 个 Checker、最多 2 个 Experimenter。

## 部署与测量规范

- 为每个候选方案分配独立的源码 checkout、服务地址与迭代名称（`ITERATION`），在部署和测量全过程保持一致；同配置复测沿用原迭代名称。
- 修改源码或配置后，先完成部署并核对实际生效的代码路径与运行参数，再启动测量。优先复用兼容的编译环境、容器镜像、模型权重与构建缓存。
- 按待验证假设决定实验规模。例如验证批处理改动时，可先在 C16 下用小规模固定随机样本与同条件对照快速探路并如实记录范围；确认有效后再补齐 C1 与 C16 完整评测。多轮对话相关假设与最终验收使用 StudyChat；改动可能影响回答质量时使用 GSM8K 补充验证。同条件已有有效结果可直接复用。
- 候选方案与对照组的评测数据集、请求区间、随机种子、并发数与采样参数必须完全一致；额外诊断运行与正式负载结果分开记录。
- 按 C1、C16 及各数据集分别报告总输出吞吐（tokens/s）和平均 TPOT（ms/token），如实记录失败与性能回退，不将多组指标合并为加权总分。
- 在相同负载与指标下计算相对原始基线的提升幅度，记录全部直接父节点，并保留实测父节点对照的原始数值与证据路径。

## 公共环境变量配置

切换到各候选源码目录前，先在任务工作目录初始化以下变量。所有候选方案共用同一个绝对结果目录，执行环境已预先提供 `WANDB_API_KEY`。

```bash
export MODEL_ID="Qwen/Qwen3.5-35B-A3B"
export RESULTS_DIR="$PWD/results/qwen3.5-35b-a3b-sglang-a100"
export WANDB_PROJECT="fore-rsi-inference"
export WANDB_GROUP="qwen35-sglang-a100-bf16"
```

性能与质量测量通过 Foretoken CLI 访问 SGLang 的 OpenAI 兼容接口执行。压测客户端需能够访问目标模型的 tokenizer 与对应数据集。

## 部署候选服务

在候选方案专属的 SGLang 源码根目录及分配的运行环境中启动服务，确保 GPU 可见性与容器资源限制符合要求，并通过环境自带的进程或作业管理工具在评测期间维持服务运行。涉及编译组件改动时，通过 SGLang 原生构建流程增量编译。

初始基线采用以下启动参数；并行评测多个候选方案时请分配互不冲突的端口与 `ITERATION` 名称。本地回环地址示例假定服务端与压测客户端共享同一网络命名空间；若客户端独立部署，请调整服务端监听地址并将 `MODEL_SERVICE_URL` 指向授权访问的服务端点。

```bash
export ITERATION="tp2-bf16"
export SGLANG_PORT=30000
export MODEL_SERVICE_URL="http://127.0.0.1:${SGLANG_PORT}/v1/chat/completions"

PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" \
  python -m sglang.launch_server \
  --model-path "$MODEL_ID" --served-model-name "$MODEL_ID" \
  --dtype bfloat16 --tp-size 2 --context-length 262144 \
  --host 127.0.0.1 --port "$SGLANG_PORT"
```

## 运行评测

### 常规性能评测：random

```bash
for concurrency in 1 16; do
  foretoken perf --url "$MODEL_SERVICE_URL" --model "$MODEL_ID" --dataset random \
    --min-prompt-length 128 --max-prompt-length 4096 \
    --min-output-length 128 --max-output-length 512 \
    --max-concurrency "$concurrency" --num-prompts 80 --warmup-requests 4 \
    --random-seed 0 --temperature 0 --output experiment,raw,wandb \
    --output-dir "$RESULTS_DIR" --iteration "$ITERATION" \
    --wandb-project "$WANDB_PROJECT" --wandb-group "$WANDB_GROUP" \
    --wandb-run-name "${ITERATION}-random-c${concurrency}"
done
```

### 多轮对话假设与最终验收：StudyChat

```bash
for concurrency in 1 16; do
  foretoken perf --url "$MODEL_SERVICE_URL" --model "$MODEL_ID" \
    --dataset hf://datasets/KrisQ/StudyChat/data.jsonl \
    --max-concurrency "$concurrency" --num-prompts 200 --max-tokens 2048 \
    --warmup-requests 4 --temperature 0 --output experiment,raw,plot,wandb \
    --output-dir "$RESULTS_DIR" --iteration "$ITERATION" \
    --wandb-project "$WANDB_PROJECT" --wandb-group "$WANDB_GROUP" \
    --wandb-run-name "${ITERATION}-studychat-c${concurrency}"
done
```

### 回答质量核验（按需执行）：GSM8K

```bash
foretoken eval --url "$MODEL_SERVICE_URL" --model "$MODEL_ID" \
  --evaluator lm-eval --tasks gsm8k --num_fewshot 0 --limit 20 \
  --model_args num_concurrent=64,max_gen_toks=32768 \
  --output experiment,plot,wandb \
  --output-dir "$RESULTS_DIR" --iteration "$ITERATION" \
  --wandb-project "$WANDB_PROJECT" --wandb-group "$WANDB_GROUP" \
  --wandb-run-name "${ITERATION}-gsm8k"
```
