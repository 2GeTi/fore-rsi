---
name: hot-reload-live-server
description: Hot-rebind modified Python, Triton, TileLang, and precompiled C++ callables across all live SGLang, vLLM, and vLLM-Ascend worker ranks in 2-8 seconds without reloading weights, recapture main and speculative device graphs safely, detect silent eager fallbacks and 0-call dead edits, and roll back atomically.
---

# Live Multi-Rank Hot-Rebinding, Speculative Multi-Graph Recapture, and Memory Yield

Use `scripts/sglang_hot_hook.py`, `scripts/vllm_hot_extension.py`, and `scripts/ast_hot_rebind.py` to test scheduler, model-layer, external-plugin, speculative-decoding, and operator-kernel changes on a resident multi-device server in `2-8 s` while keeping pretrained weights warm in HBM.

## 1. Classify edits by hardware binding tier before mutating a live server

1. Live host-read bindings (`<0.1 s`, zero graph recapture): continuous-batching admission thresholds, chunked-prefill budgets, and sampling knobs read dynamically by CPU Python code outside captured device graphs.
2. By-Value graphed code and kernel bindings (`2-8 s` AST rebind + graph recapture): Python `forward` methods, `@triton.jit` / `@tilelang.jit` kernels, speculative `verify` / `draft_extend` / `draft` / `DFlashAuxGraphRunner` methods, and precompiled C++ `pybind11` extensions frozen into static device graphs (`CUDA Graph`, `HIP Graph`, `MACA Graph`, `ACLGraph`).
3. By-Address static buffers and structural bindings: fixed raw tensor pointers bound into graph descriptors (`ReqToTokenPool` and `GraphSharedOutput` can only grow via drained in-place `tensor.resize_()`), `torch.compile` Dynamo FX-inlined subgraphs, hybrid Mamba/recurrent slabs, and `TP/DP/EP` sharding changes. Structural edits raise `cold_restart_required: true` before mutating worker state.

## 2. Five production traps and how to catch them immediately

1. Silent fallback from device graphs to eager mode: enabling speculative decoding (`EAGLE`, `MTP`, `DFlash2`, `DSpine2`) simultaneously captures target `verify`, `draft_extend`, `draft`, and auxiliary hidden-append graphs, consuming significantly more graph pool memory than plain decode. Under `auto` graph modes, exceeding graph memory budgets, hitting an uncapturable op, or exceeding captured batch buckets silently drops workers back to eager execution (losing `2x-4x` throughput without raising an error). After every `apply`, inspect `captured_graphs` (non-empty runner bucket counts across `target.*` and `spec.*` / `draft_*`) and worker logs to confirm device graphs actually captured and replayed.
2. Host syncs inside graphed forward code: `.item()`, `float(t)`, `.cpu()`, `.tolist()`, or `print(tensor)` inside a captured forward region aborts graph capture (`AcceleratorError ... during capture`). Guard temporary diagnostic prints with `not is_current_stream_capturing()` or place probes outside graph runners, and remove all temporary `# PROBE` prints before timing.
3. Dead-branch or FX-inlined edits (`call_counts == 0`): replaying a captured graph does not execute Python, and `torch.compile` Dynamo FX bakes old Python bytecode once. `HotRebindTransaction` counts Python invocations during graph recapture and eager steps; always run `stats` after `apply` + 1 request and roll back immediately if `dead_symbols` is non-empty.
4. Custom AllReduce IPC buffer exhaustion: SGLang Custom AllReduce defaults `enable_register_for_capturing = True`, consuming a slot in a fixed IPC rank-data table on every capture and crashing after ~20-60 recaptures (`Rank data buffer is overflowed`). `sglang_hot_hook.py` automatically switches `enable_register_for_capturing = False` during hot recapture.
5. Allocator fragmentation and sticky device faults: releasing old graph runners calls `gc.collect()` and `empty_cache()` before recapturing; `ProcessStateGuard` verifies `model.named_parameters()` storage pointers and global `torch` precision/stream flags. If a buggy custom kernel triggers an asynchronous device fault (`illegal memory access`, device `assert`, or collective timeout), kill and respawn the worker process group rather than trusting in-process rollback.

## 3. SGLang workflow (engine core + external plugins + V2 speculative graphs)

```bash
HOT_DIR="<session>/runtime/skills/skills/hot-reload-live-server/scripts"
python3 "$HOT_DIR/sglang_hot_hook.py" install-hook --hook-dir /path/to/shared/sglang_hook

# Launch resident server once with --admin-api-key (SGLang classifies /set_internal_state as admin_force and returns HTTP 403 without it)
export SGLANG_ADMIN_API_KEY="${SGLANG_ADMIN_API_KEY:-forersi-local-hot-admin}"
PYTHONPATH="/path/to/shared/sglang_hook:/path/to/plugin/pythonpath:/path/to/sglang/python:${PYTHONPATH:-}" \
FORERSI_SGLANG_HOT_HOOK=1 \
  python3 -m sglang.launch_server --model-path "$MODEL_PATH" --tp-size 8 --port 30000 \
  --admin-api-key "$SGLANG_ADMIN_API_KEY"

# 1) Live out-of-graph scheduler policy toggle (<0.1s; sglang_hot_hook.py reads SGLANG_ADMIN_API_KEY automatically)
python3 "$HOT_DIR/sglang_hot_hook.py" policy --url http://127.0.0.1:30000 \
  --updates-json '{"chunked_prefill_size": 8192}'

# 2) Hot-rebind modified .py files across engine core AND SGLANG_EXTERNAL_MODEL_PACKAGE plugins
python3 "$HOT_DIR/sglang_hot_hook.py" apply --url http://127.0.0.1:30000 \
  --base-dir /path/to/base/sglang --candidate-dir /path/to/cand/sglang \
  --base-dir /path/to/base/plugin --candidate-dir /path/to/cand/plugin

# 3) Run fast-screen-and-kl-verify, check captured_graphs & dead_symbols == [], or roll back:
python3 "$HOT_DIR/sglang_hot_hook.py" stats --url http://127.0.0.1:30000
python3 "$HOT_DIR/sglang_hot_hook.py" rollback --url http://127.0.0.1:30000
```

Pre-compile custom C++ extensions on CPU (`CUDA_VISIBLE_DEVICES=""`) under a unique module name on `PYTHONPATH` before `apply` so workers load the `.so` in `<0.05 s`.

In multi-node disaggregated serving (`Prefill + Decode`), mount the hot-reload hook (`FORERSI_SGLANG_HOT_HOOK=1` or `ForeRSIHotWorkerExtension`) across every role node (`Prefill` and `Decode` workers alike) at initial server startup and attach an idle auto-exit TTL daemon so idle accelerators release automatically after the campaign ends. Scope per-trial `cleanup_command` scripts strictly to stopping that trial's benchmark client driver and releasing per-trial locks while keeping healthy resident servers warm across compatible `screen` and `valid` runs; restart the resident cluster (`execution_mode="cold_start"`) only when an edit triggers `cold_restart_required: true` (`state_drift`, multi-swap allocator fragmentation warnings, or changes to launch topology, communicator groups, non-resizable static pools, or FX-inlined subgraphs) or after a sticky device fault.

## 4. vLLM / vLLM-Ascend workflow and sleep-wake memory yield

```bash
HOT_DIR="<session>/runtime/skills/skills/hot-reload-live-server/scripts"
PYTHONPATH="$HOT_DIR:/path/to/base/vllm:${PYTHONPATH:-}" VLLM_SERVER_DEV_MODE=1 \
  vllm serve "$MODEL_PATH" --tensor-parallel-size 4 \
  --worker-extension-cls vllm_hot_extension.ForeRSIHotWorkerExtension --port 8000

python3 "$HOT_DIR/vllm_hot_extension.py" apply --url http://127.0.0.1:8000 \
  --base-dir /path/to/base/vllm --candidate-dir /path/to/cand/vllm
python3 "$HOT_DIR/vllm_hot_extension.py" rollback --url http://127.0.0.1:8000
```

When all cards on a node are occupied by a resident server and you temporarily need 1 card for an isolated benchmark without killing the server, yield and restore HBM via SGLang `POST /release_memory_occupation` + `POST /resume_memory_occupation` or vLLM `POST /sleep?level=1` + `POST /wake_up` (`2-4 s` round-trip). When extra cards are free, keep weights permanently resident in HBM for maximum parallel velocity, running full-workload `valid` promotions directly via `warm_reuse` (after flushing KV, prefix, and recurrent state on zero-edit `screen` winners) or `hot_reload` whenever launch flags, static buffer topologies, `ProcessStateGuard` (`state_drift == []`, `dead_symbols == []`, non-empty recaptured graphs), and dual-state KL parity checks hold clean.

## Platform-specific notes

- Unified stream synchronization and allocator cache clearing cover `torch.cuda` (NVIDIA CUDA, AMD ROCm/HIP, MetaX MACA) and `torch.npu` (Huawei Ascend `ACLGraphWrapper`).
- For explicit SGLang multi-graph buffer-lifetime audits on a suspicious graph configuration, run `python3 -m sglang.test.cuda_graph_lifetime` and inspect lifetime, numerical, and coverage verdicts separately.

## Attribution

Adapted from Apache-2.0 live hot-reload, graph-lifetime verification, and unit dependency isolation in `open-agent-infra/RSInfer` (`rsinfer/SKILL.md`) and `sgl-project/sglang` (`examples/plugins/forward_hot_reload`, `sglang-multi-graph-check`).
