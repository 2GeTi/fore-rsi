# SGLang single-A100 optimization (AgentX)

English | [简体中文](sglang-single-a100_zh.md)

Optimize BF16 streaming inference for `Qwen/Qwen3.5-35B-A3B` on a single NVIDIA A100 80GB GPU (`TP=1`) under the AgentX multi-turn coding session workload.

## Task requirements

- Target model: `Qwen/Qwen3.5-35B-A3B`, preserving original model weights and BF16 precision. [Fixed]
- Inference engine: SGLang `v0.5.23` (`297e54fd105e974cdf401e5b4d20253a22c16f90`) with `TP=1` per service instance. [Fixed]
- Workload: `agentx-harness==1.0.12` replaying the official 256K dataset `semianalysis_cc_traces_weka_062126_256k` (matched to the model's `262,144`-token context window) at `1` and `16` concurrent sessions, with a timed window of up to `300` seconds per concurrency level. [Fixed]
- Optimization objectives: increase output throughput (`output_token_throughput`, tokens/s) and P95 interactivity (tok/s from `full_response_inter_token_latency`), and reduce mean and P95 TTFT (ms) and ITL (ms/token), reported separately at concurrency `1` and `16`. [Fixed]
- Allowed changes: within single-GPU 80GB capacity and fixed constraints, modify SGLang execution architecture, scheduling, memory/state layout, kernels, and launch configuration at any layer.
- Deliverable deployment budget (single-instance limit): deliver one customized inference implementation and launch configuration targeting a single NVIDIA A100 80GB GPU (`TP=1`); each candidate service instance may use at most 1 A100 80GB GPU. [Fixed]
- Available experiment resources (shared cluster, dynamic GPU selection): on the shared cluster, the team may use at most 4 idle NVIDIA A100 80GB GPUs concurrently across parallel single-GPU benchmarks or kernel checks without pinning to fixed physical GPU IDs—dynamically select any currently unoccupied GPUs before each run and switch GPU indices freely across runs without disturbing external workloads. [Fixed]
- Time budget: 8 hours total. [Fixed]

## Agent team

Use backend `agy` with model `gemini-4-neon` and `high` reasoning effort across all roles: 4 Explorers, an elastic Checker pool (`quota = "unlimited"`), up to 4 Experimenters (matching the 4 concurrent GPU permits), and 1 Watchdog, with a 500K-token context window per member (`context_window_tokens = 500000`) and 80% auto-compaction (`auto_compact_percent = 80`).

## Launch a candidate

Run directly in a shared native host Python environment (without Docker containers), persisting Hugging Face, Triton, TorchInductor, and FlashInfer caches on host storage across runs; start the server from the candidate's SGLang checkout via `PYTHONPATH` on its assigned idle GPU (use distinct ports and `ITERATION` names for parallel runs):

```bash
export MODEL_ID="Qwen/Qwen3.5-35B-A3B"
export ARTIFACTS_DIR="${ARTIFACTS_DIR:?set to the exploration item's artifacts/ directory}"
export ITERATION="tp1-bf16-baseline"
export CUDA_VISIBLE_DEVICES=0  # replace with the dynamically selected idle GPU index before launch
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

## Evaluate

Read timed throughput, TTFT, and ITL metrics from `profile_export_aiperf.json` and confirm `error_request_count` is `0`. Where helpful, check kernel or operator edits first with a quick standalone script without starting `sglang.launch_server`, or screen serving changes with a single-concurrency short run (such as `--concurrency 16 --benchmark-duration 60 --warmup-requests-per-lane 1`); for baseline `#0` and full candidate evaluation, run concurrency `1` and `16` sequentially on one warm server instance (calling `POST /flush_cache` between concurrency levels):

```bash
command -v agentx >/dev/null || uv tool install --python 3.13 agentx-harness==1.0.12

for concurrency in 1 16; do
  curl -fsS -X POST "${SERVER_ORIGIN}/flush_cache" >/dev/null
  agentx profile \
    --url "$SERVER_ORIGIN" --endpoint /v1/chat/completions \
    --model "$MODEL_ID" --tokenizer "$MODEL_ID" \
    --public-dataset semianalysis_cc_traces_weka_062126_256k \
    --concurrency "$concurrency" \
    --benchmark-duration 300 --warmup-requests-per-lane 1 \
    --agentic-warmup-grace-period 300 --benchmark-grace-period 300 \
    --random-seed 42 --record-processors 1 --unsafe-override \
    --export-level records --ui none --no-auto-plot --use-legacy-max-tokens \
    --output-artifact-dir "${ARTIFACTS_DIR}/${ITERATION}-agentx-c${concurrency}"
done
```
