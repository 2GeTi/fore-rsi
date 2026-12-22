# SGLang Throughput Optimization (TP2)

English | [简体中文](sglang-throughput_zh.md)

Optimize BF16 serving throughput and per-token latency for `Qwen/Qwen3.5-35B-A3B` on SGLang across request concurrency 1 and 16 within a two-GPU (`TP=2`) deployment budget.

## Task requirements

- Model and engine: `Qwen/Qwen3.5-35B-A3B` in BF16 precision on SGLang with a 262,144-token context window.
- Objectives: Increase output throughput (tokens/s) and reduce mean time per output token (TPOT, ms/token) at concurrency 1 and 16, reported separately.
- Hardware budget: At most 2 NVIDIA A100 GPUs, 32 CPU cores, and 250 GB host memory per service instance; up to 4 A100 GPUs concurrently across parallel experiments (standalone kernel probes may use 1 GPU).
- Scope: Algorithms, kernels, cache layout, scheduling, speculative execution, parallelism, and launch flags within the two-GPU BF16 budget.
- Evaluation parity: Run `random` for fast throughput checks and `StudyChat` for multi-turn acceptance. Add `GSM8K` whenever a change can alter token generation, keeping datasets, prompt counts, seeds, and sampling settings identical to `#0`.
- Time and cost budget: 24 hours, $80 estimated API spend.

## Agent team

4 Explorers, up to 4 Experimenters, 1 Checker, and 1 Watchdog.

## Candidate server

Launch SGLang from the candidate checkout on its assigned GPUs with an isolated port and iteration tag:

```bash
export MODEL_ID="Qwen/Qwen3.5-35B-A3B"
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?set to the exploration item's artifacts/ directory}"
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

## Evaluation

### Routine throughput (`random`)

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

### Multi-turn acceptance (`StudyChat`)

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

### Generation quality (`GSM8K`)

```bash
foretoken eval --url "$MODEL_SERVICE_URL" --model "$MODEL_ID" \
  --evaluator lm-eval --tasks gsm8k --num_fewshot 0 --limit 20 \
  --model_args num_concurrent=64,max_gen_toks=32768 \
  --output experiment,plot,wandb \
  --output-dir "$ARTIFACTS_DIR" --iteration "$ITERATION" \
  --wandb-project "$WANDB_PROJECT" --wandb-group "$WANDB_GROUP" \
  --wandb-run-name "${ITERATION}-gsm8k"
```
