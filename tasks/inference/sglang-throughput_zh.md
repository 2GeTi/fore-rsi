# SGLang 吞吐优化（TP2）

[English](sglang-throughput.md) | 简体中文

在单服务最多 2 张 NVIDIA A100（`TP=2`）的部署预算内，优化 SGLang 上 BF16 `Qwen/Qwen3.5-35B-A3B` 在并发 1 与 16 下的输出吞吐与每输出 token 延迟（TPOT）。

## 任务要求

- 模型与引擎：`Qwen/Qwen3.5-35B-A3B`（保持 BF16 精度），基于 SGLang 运行，上下文窗口为 262,144。
- 优化指标：提高并发 1 与 16 下的输出吞吐（tokens/s），降低每输出 token 平均耗时（TPOT，ms/token），两档并发分别报告。
- 硬件预算：单服务最多使用 2 张 NVIDIA A100 GPU、32 核 CPU 与 250 GB 内存；全队并行实验最多同时使用 4 张 A100（算子微探针可单卡运行）。
- 可改范围：双卡 BF16 预算内的算法、算子内核、缓存布局、调度策略、投机执行、并行方式与启动参数。
- 评测一致性：日常吞吐筛查运行 `random`，多轮对话验收运行 `StudyChat`。凡可能改变输出分布的改动均需加测 `GSM8K`，且数据集、请求数、随机种子与采样参数保持与 `#0` 一致。
- 时间与费用预算：24 小时，模型预估费用上限 $80。

## Agent 团队

4 个 Explorer、最多 4 个 Experimenter、1 个 Checker 与 1 个 Watchdog。

## 启动候选服务

在候选 SGLang 代码目录与分配的 GPU 上使用独立端口和迭代标识启动服务：

```bash
export MODEL_ID="Qwen/Qwen3.5-35B-A3B"
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?设为当前探索节点的 artifacts/ 目录}"
export ITERATION="tp2-bf16"
export SGLANG_PORT=30000
export MODEL_SERVICE_URL="http://127.0.0.1:${SGLANG_PORT}/v1/chat/completions"
export WANDB_PROJECT="forersi-inference"
export WANDB_GROUP="qwen35-sglang-a100-bf16"
mkdir -p "$ARTIFACTS_DIR"

PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" \
  python -m sglang.launch_server \
  --model-path "$MODEL_ID" --served-model-name "$MODEL_ID" \
  --dtype bfloat16 --tp-size 2 --context-length 262144 \
  --host 127.0.0.1 --port "$SGLANG_PORT"
```

## 运行评测

### 常规吞吐（`random`）

```bash
for concurrency in 1 16; do
  foretoken perf --url "$MODEL_SERVICE_URL" --model "$MODEL_ID" --dataset random \
    --min-prompt-length 128 --max-prompt-length 4096 \
    --min-output-length 128 --max-output-length 512 \
    --max-concurrency "$concurrency" --num-prompts 80 --warmup-requests 4 \
    --random-seed 0 --temperature 0 --output experiment,raw,wandb \
    --output-dir "$ARTIFACTS_DIR" --iteration "$ITERATION" \
    --wandb-project "$WANDB_PROJECT" --wandb-group "$WANDB_GROUP" \
    --wandb-run-name "${ITERATION}-random-c${concurrency}"
done
```

### 多轮会话验收（`StudyChat`）

```bash
for concurrency in 1 16; do
  foretoken perf --url "$MODEL_SERVICE_URL" --model "$MODEL_ID" \
    --dataset hf://datasets/KrisQ/StudyChat/data.jsonl \
    --max-concurrency "$concurrency" --num-prompts 200 --max-tokens 2048 \
    --warmup-requests 4 --temperature 0 --output experiment,raw,plot,wandb \
    --output-dir "$ARTIFACTS_DIR" --iteration "$ITERATION" \
    --wandb-project "$WANDB_PROJECT" --wandb-group "$WANDB_GROUP" \
    --wandb-run-name "${ITERATION}-studychat-c${concurrency}"
done
```

### 生成质量核验（`GSM8K`）

```bash
foretoken eval --url "$MODEL_SERVICE_URL" --model "$MODEL_ID" \
  --evaluator lm-eval --tasks gsm8k --num_fewshot 0 --limit 20 \
  --model_args num_concurrent=64,max_gen_toks=32768 \
  --output experiment,plot,wandb \
  --output-dir "$ARTIFACTS_DIR" --iteration "$ITERATION" \
  --wandb-project "$WANDB_PROJECT" --wandb-group "$WANDB_GROUP" \
  --wandb-run-name "${ITERATION}-gsm8k"
```
