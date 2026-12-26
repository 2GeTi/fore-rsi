---
name: hot-reload-live-server
description: Hot-rebind modified Python, Triton, TileLang, and precompiled C++ callables across live SGLang, vLLM, and vLLM-Ascend worker ranks in 2-8 seconds without reloading weights. Use when iterating on scheduler knobs, model layers, speculative decoding, or operator kernels on a resident multi-device server.
---

# Live Multi-Rank Hot-Rebinding and Static Graph Recapture

Resolve `scripts/sglang_hot_hook.py`, `scripts/vllm_hot_extension.py`, and `scripts/ast_hot_rebind.py` relative to this `SKILL.md` directory. All modules run on Python 3.10+ with zero third-party packages across CUDA, ROCm, MetaX MACA, and Huawei Ascend NPU.

## 1. Match edit scope to hardware binding tier

| Binding Tier | Examples | Required Action |
| --- | --- | --- |
| Live host-read (`<0.1 s`) | Continuous-batching thresholds, `chunked_prefill_size`, sampling flags outside device graphs | `sglang_hot_hook.py policy` (zero graph recapture) |
| By-value graphed code (`2-8 s`) | Python `forward`, `@triton.jit` / `@tilelang.jit`, speculative `verify`/`draft` methods, new uniquely named C++ `.so` | `apply` (AST diff rebind + JIT cache clear + all-rank graph recapture) |
| By-address / structural | `torch.compile` FX-inlined model classes, hybrid Mamba slabs, `TP/DP/EP` resharding, non-resizable static buffers | Raises `cold_restart_required: true` before mutation; restart against IPC weight cache |

## 2. SGLang workflow (engine core, external plugins, and speculative multi-graphs)

Pre-compile any custom C++ `pybind11` extension on CPU (`CUDA_VISIBLE_DEVICES=""`) under a unique module name on `PYTHONPATH` before calling `apply`. In disaggregated `Prefill + Decode` deployments, start both Prefill and Decode workers with the hook enabled:

```bash
python3 scripts/sglang_hot_hook.py install-hook --hook-dir runs/sglang_hook

# SGLang gates /set_internal_state behind --admin-api-key (returns HTTP 403 without it):
export SGLANG_ADMIN_API_KEY="${SGLANG_ADMIN_API_KEY:-local-hot-admin}"
PYTHONPATH="runs/sglang_hook:/path/to/plugin/pythonpath:/path/to/sglang/python:${PYTHONPATH:-}" \
FORERSI_SGLANG_HOT_HOOK=1 \
  python3 -m sglang.launch_server --model-path "$MODEL_PATH" --tp-size 8 --port 30000 \
  --admin-api-key "$SGLANG_ADMIN_API_KEY"

# 1) Live out-of-graph scheduler policy update (<0.1 s)
python3 scripts/sglang_hot_hook.py policy --url http://127.0.0.1:30000 \
  --updates-json '{"chunked_prefill_size": 8192}'

# 2) Hot-rebind modified .py files across engine core and optional external plugin roots
python3 scripts/sglang_hot_hook.py apply --url http://127.0.0.1:30000 \
  --base-dir /path/to/base/sglang --candidate-dir /path/to/cand/sglang

# 3) Send 1 probe request, verify stats (non-empty captured_graphs and dead_symbols == []), or roll back
python3 scripts/sglang_hot_hook.py stats --url http://127.0.0.1:30000
python3 scripts/sglang_hot_hook.py rollback --url http://127.0.0.1:30000
```

## 3. vLLM and vLLM-Ascend workflow

Pass the absolute path to this skill's `scripts/` directory on `PYTHONPATH` and enable `VLLM_SERVER_DEV_MODE=1` so `POST /collective_rpc` broadcasts across all `TP/PP/DP` ranks:

```bash
HOT_SCRIPTS_DIR="$(pwd)/scripts"
PYTHONPATH="$HOT_SCRIPTS_DIR:/path/to/base/vllm:${PYTHONPATH:-}" VLLM_SERVER_DEV_MODE=1 \
  vllm serve "$MODEL_PATH" --tensor-parallel-size 4 \
  --worker-extension-cls vllm_hot_extension.ForeRSIHotWorkerExtension --port 8000

python3 scripts/vllm_hot_extension.py apply --url http://127.0.0.1:8000 \
  --base-dir /path/to/base/vllm --candidate-dir /path/to/cand/vllm
python3 scripts/vllm_hot_extension.py stats --url http://127.0.0.1:8000
python3 scripts/vllm_hot_extension.py rollback --url http://127.0.0.1:8000
```

When all cards on a node are held by a resident server and you temporarily need HBM for an isolated check without exiting the process, offload and restore memory via SGLang `POST /release_memory_occupation` + `POST /resume_memory_occupation` or vLLM `POST /sleep?level=1` + `POST /wake_up`.

## 4. Production verification checks after every `apply`

| Symptom or `stats` Signal | Root Cause | Action |
| --- | --- | --- |
| `dead_symbols` non-empty (`call_counts == 0`) | Edit targeted an inactive branch or a `torch.compile` FX-inlined method | Run `rollback` immediately; use cached restart for FX-inlined layers |
| `captured_graphs` empty or missing `spec.*` / `draft_*` | `auto` graph mode silently fell back to eager on OOM or uncapturable op (loses 2x-4x speed) | Inspect worker log, fix uncapturable op or graph memory pool, and re-apply |
| `AcceleratorError` during graph recapture | `.item()`, `.cpu()`, `float(t)`, or `print(tensor)` inside graphed forward | Remove host sync or guard debug probe with `not is_current_stream_capturing()` |
| `state_drift` non-empty or `cold_restart_required: true` | Candidate mutated `model.named_parameters()` pointers, `torch` precision flags, or `sys.path` | Restart worker process group cleanly |
| Sticky device fault (`illegal memory access`, `assert`, collective hang) | Asynchronous GPU/NPU context corruption cannot heal in-process | Kill and respawn the worker process group |

For standalone SGLang multi-graph buffer-lifetime audits on custom runner changes, run `python3 -m sglang.test.cuda_graph_lifetime` and check lifetime, numerical, and coverage results separately.

## Attribution

Adapted from Apache-2.0 live hot-reload, Custom AllReduce recapture guards, graph-lifetime checks, and unit dependency isolation in `open-agent-infra/RSInfer` (`rsinfer/SKILL.md`) and `sgl-project/sglang` (`examples/plugins/forward_hot_reload`, `sglang-multi-graph-check`).
