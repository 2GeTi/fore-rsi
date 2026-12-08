# SGLang throughput optimization

English | [简体中文](sglang-throughput_zh.md)

## Task requirements

- Target model: `Qwen/Qwen3.5-35B-A3B` in BF16 precision. [Fixed]
- Inference engine: SGLang, using the CUDA environment supplied for the task. [Fixed]
- Optimization objectives: increase output throughput (tokens/s) and reduce mean time per output token (TPOT, ms/token) at request concurrency 1 and 16, reported separately. [Fixed]
- Starting configuration: two-way tensor parallelism (`TP=2`) with a `262,144`-token context. Parallelism, context length, cache settings, and execution layout may change while preserving fixed requirements and workloads.
- Single-instance deployment budget: at most 2 NVIDIA A100 GPUs, 32 CPU cores, and 250G host memory on one host. [Fixed]
- Available experiment resources: at most 4 NVIDIA A100 GPUs concurrently across the team; kernel and correctness checks may use a single GPU. [Fixed]
- Allowed changes: algorithms, kernels, auxiliary models, and runtime configuration at any layer within fixed constraints and authorized resources.
- Time budget: 24 hours total. [Fixed]

## Agent team

4 Explorers, an elastic Checker pool (`quota = "unlimited"`), up to 4 Experimenters, and 1 Watchdog; 500K-token context window per member (`context_window_tokens = 500000`) with 80% auto-compaction (`auto_compact_percent = 80`).

## Measurement rules

- Give each candidate its own source checkout, port, and `ITERATION` name; confirm changed code and flags are active before measuring, and reuse native host virtualenvs, model weights, and persistent build/JIT caches across runs.
- Match evaluation scale to the hypothesis: when testing kernel, numerical, scheduler, or batching ideas, prefer fast single-GPU scripts or single-concurrency short runs first where helpful, and run the full concurrency 1 and 16 evaluation once changes are ready for full comparison. Reuse a warm server instance across sequential conditions when flags and weights are unchanged. Use StudyChat for multi-turn hypotheses and final review, and GSM8K when a change may affect answer quality.
- Match datasets, request ranges, random seeds, concurrency, and sampling settings between candidates and controls; record failures and regressions plainly without combining metrics into a weighted score.

## Shared environment

Write each exploration item's evaluation outputs into its dedicated `artifacts/` directory (`WANDB_API_KEY` is provided by the environment):

```bash
export MODEL_ID="Qwen/Qwen3.5-35B-A3B"
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?set to the exploration item's artifacts/ directory}"
export WANDB_PROJECT="forersi-inference"
export WANDB_GROUP="qwen35-sglang-a100-bf16"
mkdir -p "$ARTIFACTS_DIR"
```

## Launch a candidate

Start the server from the candidate's SGLang root in its assigned GPU environment (use distinct ports and `ITERATION` names for parallel runs):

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

## Evaluate

### Routine throughput: random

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

### Multi-turn and final review: StudyChat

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

### Answer quality when needed: GSM8K

```bash
foretoken eval --url "$MODEL_SERVICE_URL" --model "$MODEL_ID" \
  --evaluator lm-eval --tasks gsm8k --num_fewshot 0 --limit 20 \
  --model_args num_concurrent=64,max_gen_toks=32768 \
  --output experiment,plot,wandb \
  --output-dir "$RESULTS_DIR" --iteration "$ITERATION" \
  --wandb-project "$WANDB_PROJECT" --wandb-group "$WANDB_GROUP" \
  --wandb-run-name "${ITERATION}-gsm8k"
```
