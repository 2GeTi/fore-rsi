# SGLang single-A100 optimization (AgentX)

English | [简体中文](sglang-single-a100_zh.md)

Optimize BF16 streaming inference for `Qwen/Qwen3.5-35B-A3B` on a single NVIDIA A100 80GB GPU (`TP=1`) under the AgentX multi-turn coding session workload.

## Task requirements

- Target model: `Qwen/Qwen3.5-35B-A3B`, preserving original model weights and BF16 precision. [Fixed]
- Inference engine: SGLang `v0.5.23` (`297e54fd105e974cdf401e5b4d20253a22c16f90`) with `TP=1` per service instance. [Fixed]
- Workload: `agentx-harness==1.0.12` replaying the official `semianalysis_cc_traces_weka_062126_256k` corpus aligned with the model's native `262,144`-token (256K) context window (the unfiltered default corpus reaches 1M tokens), evaluated at `1` and `16` concurrent agent sessions with a `180`-second timed window per concurrency level. [Fixed]
- Optimization objectives: increase output throughput (`output_token_throughput`, tokens/s) and P95 interactivity (tok/s derived from `full_response_inter_token_latency`), and reduce mean and P95 time to first token (TTFT, ms) and inter-token latency (ITL, ms/token). Report concurrency `1` and `16` separately. [Fixed]
- Allowed changes: within single-GPU 80GB capacity and the fixed constraints, modify SGLang implementation and launch flags at any layer (prefix caching, attention and linear kernels, CUDA graphs, batch scheduling, memory pools, speculative decoding, etc.).
- Experiment resources: 1 idle NVIDIA A100 80GB per candidate service, and at most 2 concurrent single-GPU instances across the team. [Fixed]
- Time budget: 8 hours total. [Fixed]

## Agent team

2 Explorers, 2 Checkers, up to 2 Experimenters.

## Launch a candidate

Initialize the shared results directory in the task working directory, then start the server from the candidate's SGLang checkout on its assigned idle GPU (use distinct ports and `ITERATION` names for parallel runs):

```bash
export MODEL_ID="Qwen/Qwen3.5-35B-A3B"
export RESULTS_DIR="$PWD/results/qwen3.5-35b-a3b-single-a100-agentx"
export ITERATION="tp1-bf16-baseline"
export CUDA_VISIBLE_DEVICES=0
export SGLANG_PORT=30000
export SERVER_ORIGIN="http://127.0.0.1:${SGLANG_PORT}"
mkdir -p "$RESULTS_DIR"

PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" \
  python -m sglang.launch_server \
  --model-path "$MODEL_ID" --served-model-name "$MODEL_ID" \
  --dtype bfloat16 --tp-size 1 --context-length 262144 \
  --host 127.0.0.1 --port "$SGLANG_PORT"
```

## Evaluate

Read timed profiling throughput, TTFT, and ITL metrics from `profile_export_aiperf.json` and confirm `error_request_count` is `0`. Exploratory probes may use a shorter single-concurrency window (for example `--concurrency 16 --benchmark-duration 90 --warmup-requests-per-lane 1`), while baseline `#0` and final acceptance must cover concurrency `1` and `16`:

```bash
for concurrency in 1 16; do
  uv tool run --python 3.13 --from agentx-harness==1.0.12 agentx profile \
    --url "$SERVER_ORIGIN" --endpoint /v1/chat/completions \
    --model "$MODEL_ID" --tokenizer "$MODEL_ID" \
    --public-dataset semianalysis_cc_traces_weka_062126_256k \
    --concurrency "$concurrency" \
    --benchmark-duration 180 --warmup-requests-per-lane 2 \
    --agentic-warmup-grace-period 60 --benchmark-grace-period 60 \
    --random-seed 42 --record-processors 1 --unsafe-override \
    --export-level records --ui none --no-auto-plot --use-legacy-max-tokens \
    --output-artifact-dir "${RESULTS_DIR}/${ITERATION}-agentx-c${concurrency}"
done
```
