# SGLang Single-A100 Optimization (AgentX)

English | [简体中文](sglang-single-a100_zh.md)

Optimize BF16 streaming inference for `Qwen/Qwen3.5-35B-A3B` on a single NVIDIA A100 80GB GPU (`TP=1`) under the 256K-context AgentX multi-turn coding workload.

## Task requirements

- Model and engine: `Qwen/Qwen3.5-35B-A3B` (original BF16 weights) on SGLang v0.5.23 (`297e54fd105e974cdf401e5b4d20253a22c16f90`), running single-GPU `TP=1` with a 262,144-token context window.
- Workload and fidelity: `agentx-harness==1.0.12` replaying `semianalysis_cc_traces_weka_062126_256k` at 1 and 16 concurrent sessions (300-second timed window per level, zero request errors, and zero grace-period cancellations).
- Objectives: increase output throughput (`output_token_throughput`, tokens/s) and P95 interactivity (tok/s derived from `full_response_inter_token_latency`), and reduce mean and P95 TTFT (ms) and ITL (ms/token), reported separately at concurrency 1 and 16.
- Hardware budget: 1 NVIDIA A100 80GB GPU per service instance; up to 4 idle A100 80GB GPUs acquired dynamically across the shared cluster without pinning fixed GPU IDs or disturbing external jobs.
- Scope: execution graphs, scheduling, hierarchical or recurrent state management, CUDA/Triton/CUTLASS kernels, speculative execution, and launch flags within single-GPU 80GB capacity.
- Time and cost budget: 8 hours, $80 estimated API spend.

## Agent team

4 Explorers, up to 4 Experimenters, 1 Checker, and 1 Watchdog on `agy` (`gemini-4-carbon`, `medium`).

## Candidate server

Run in a shared host Python environment (reusing Hugging Face, Triton, TorchInductor, and FlashInfer caches across candidates) on a dynamically locked idle GPU:

```bash
export MODEL_ID="Qwen/Qwen3.5-35B-A3B"
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?set to the exploration item's artifacts/ directory}"
export ITERATION="tp1-bf16-baseline"
export CUDA_VISIBLE_DEVICES=0  # replace with dynamically acquired idle GPU index
export SGLANG_PORT=30000
export SERVER_ORIGIN="http://127.0.0.1:${SGLANG_PORT}"
mkdir -p "$ARTIFACTS_DIR"

PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" \
  python -m sglang.launch_server \
  --model-path "$MODEL_ID" --served-model-name "$MODEL_ID" \
  --dtype bfloat16 --tp-size 1 --context-length 262144 \
  --mem-fraction-static 0.90 \
  --host 127.0.0.1 --port "$SGLANG_PORT"
```

## Evaluation

Read metrics from `profile_export_aiperf.json` on one warm server instance across concurrency `16` and `1`, flushing KV cache between levels:

```bash
command -v agentx >/dev/null || uv tool install --python 3.13 agentx-harness==1.0.12

for concurrency in 16 1; do
  curl -fsS -X POST "${SERVER_ORIGIN}/flush_cache" >/dev/null
  agentx profile \
    --url "$SERVER_ORIGIN" --endpoint /v1/chat/completions \
    --model "$MODEL_ID" --tokenizer "$MODEL_ID" \
    --public-dataset semianalysis_cc_traces_weka_062126_256k \
    --concurrency "$concurrency" \
    --benchmark-duration 300 --warmup-requests-per-lane 1 \
    --agentic-warmup-grace-period 300 --benchmark-grace-period 30 \
    --random-seed 42 --record-processors 1 --unsafe-override \
    --export-level records --ui none --no-auto-plot --use-legacy-max-tokens \
    --output-artifact-dir "${ARTIFACTS_DIR}/${ITERATION}-agentx-c${concurrency}"
done
```
