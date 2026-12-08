# SGLang 吞吐优化

[English](sglang-throughput.md) | 简体中文

## 任务要求

- 目标模型：`Qwen/Qwen3.5-35B-A3B`，保持 BF16 精度。[固定]
- 推理引擎：SGLang（使用运行环境提供的 CUDA 环境）。[固定]
- 优化目标：在请求并发 1 和 16 下提高输出吞吐量（tokens/s），降低每输出 token 平均耗时（TPOT，ms/token），两个并发档位分别报告。[固定]
- 初始配置：双卡张量并行（`TP=2`），上下文长度 `262,144`。满足固定要求与评测负载的前提下，可调整并行方式、上下文长度、缓存与执行编排。
- 单实例部署上限：单机最多 2 张 NVIDIA A100 GPU、32 核 CPU 与 250G 主机内存。[固定]
- 实验资源：全队并行实验最多同时使用 4 张 NVIDIA A100 GPU；算子与正确性检查可只用 1 张 GPU。[固定]
- 允许修改的范围：在固定要求与授权资源内，可修改任意层级的算法、内核、辅助模型与运行配置。
- 时间预算：总计 24 小时。[固定]
- 记录语言：所有面向读者的文本（任务目标、候选方案说明与结论、实验摘要与报告、巡查报告）均使用简洁易懂的简体中文撰写；命令行参数、指标键名、代码符号与路径保留原样。

## Agent 团队

4 个 Explorer、共享弹性 Checker 审查池（`quota = "unlimited"`）、最多 4 个 Experimenter 与 1 个 Watchdog；单成员上下文窗口设为 500K token（`context_window_tokens = 500000`），80% 自动压缩（`auto_compact_percent = 80`）。

## 测量规范

- 为每个候选方案分配独立的源码目录、端口与 `ITERATION` 名称；修改后先确认目标代码与参数实际生效再测量，优先复用宿主机共享虚拟环境、模型权重与持久化编译缓存。
- 按假设匹配评测规模：验证算子、数值、调度或批处理思路时，可先用单卡快速脚本或单并发小样本筛查，待方案成熟后再运行并发 1 与 16 的完整对比评测；同一模型权重与启动参数下的连续工况可复用已启动的服务实例。多轮对话假设与最终验收使用 StudyChat，可能影响生成质量的改动补充 GSM8K 核验。
- 候选方案与对照保持相同数据集、请求区间、随机种子、并发数与采样参数；如实记录失败与性能回退，不将不同指标合并为加权总分。

## 公共环境变量

将每个探索条目的评测产物写入其专属 `artifacts/` 目录（运行环境已预先提供 `WANDB_API_KEY`）：

```bash
export MODEL_ID="Qwen/Qwen3.5-35B-A3B"
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?请设为当前探索条目的 artifacts/ 目录}"
export WANDB_PROJECT="forersi-inference"
export WANDB_GROUP="qwen35-sglang-a100-bf16"
mkdir -p "$ARTIFACTS_DIR"
```

## 启动候选服务

在候选 SGLang 源码根目录与分配的 GPU 环境中启动服务（并行实例使用不同端口与 `ITERATION`）：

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

### 常规吞吐评测：random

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

### 多轮对话与最终验收：StudyChat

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

### 回答质量核验（按需）：GSM8K

```bash
foretoken eval --url "$MODEL_SERVICE_URL" --model "$MODEL_ID" \
  --evaluator lm-eval --tasks gsm8k --num_fewshot 0 --limit 20 \
  --model_args num_concurrent=64,max_gen_toks=32768 \
  --output experiment,plot,wandb \
  --output-dir "$RESULTS_DIR" --iteration "$ITERATION" \
  --wandb-project "$WANDB_PROJECT" --wandb-group "$WANDB_GROUP" \
  --wandb-run-name "${ITERATION}-gsm8k"
```
