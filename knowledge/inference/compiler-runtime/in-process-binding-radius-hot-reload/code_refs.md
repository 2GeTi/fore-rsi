<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Hot-Rebind Live Serving Code by Hardware Binding Radius

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Binding-radius action ladder & live recapture | [open-agent-infra/RSInfer@502a47ae](https://github.com/open-agent-infra/RSInfer/tree/502a47ae) | `rsinfer/` | `HotReloadTransaction`, `BindingRadiusClassifier` |
| Multi-rank Gloo monitored barrier & graph reload | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/examples/plugins/forward_hot_reload/sglang_forward_hot_reload/forward_hot_reload.py) | `examples/plugins/forward_hot_reload/sglang_forward_hot_reload/forward_hot_reload.py` | `_await_every_rank`, `reload_forward` |
| Copy-in Custom AllReduce IPC slot conservation | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/examples/plugins/forward_hot_reload/sglang_forward_hot_reload/custom_allreduce.py) | `examples/plugins/forward_hot_reload/sglang_forward_hot_reload/custom_allreduce.py` | `enable_register_for_capturing` |
| Process parameter & determinism state guard | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/examples/plugins/forward_hot_reload/sglang_forward_hot_reload/process_state_guard.py) | `examples/plugins/forward_hot_reload/sglang_forward_hot_reload/process_state_guard.py` | `ProcessStateSnapshot` |
| Speculative draft CUDA Graph runner lifecycle | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py) | `python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py` | `EAGLEDraftCudaGraphRunner` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./hot_transaction.py` | `CapturedDeviceGraph`, `ColdRestartRequiredError`, `CustomAllReduceTable`, `ExtensionCacheDecision`, `HotTransactionReport`, `ResidentSpeculativeWorker`, `apply_hot_transaction`, `resolve_content_hashed_extension_cache`, `should_use_hot_reload`, `verify_mutable_cache_arity_safety` | 6-rung binding-radius routing, `19.3..24.0 s` lightweight vs `~41 s` heavy multi-graph vs `140.5 s` cold-boot amortization crossover, `.cuh.sha256` content-hashed prebuilt extension caching, `copy_in` IPC table row conservation across 60+ swaps, pointer-layout & `call_counts >= 1` guards, and mutable global cache tuple-arity rollback protection |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second checks falsifying fast-boot proxy and IPC-daemon heavy-swap crossovers, `mtime`-jitter rebuilds vs `.cuh.sha256` digest hits, stale speculative graph replay, 32-row IPC overflow, By-Address pointer drift, and unrolled global cache arity mutations |
