<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Align Static Device-Graph Batch Buckets and Share Graph Pool Lifetimes

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Descending shared-pool decode graph runner | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py) | `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` | `DecodeCudaGraphRunner`, `MetadataGlueGraph` |
| Piecewise prefill graph bucketing & pool sharing | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py) | `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` | `PrefillCudaGraphRunner` |
| vLLM V1 descending graph capture & compilation | [vllm-project/vllm@a29e776c](https://github.com/vllm-project/vllm/tree/a29e776c) | `vllm/v1/worker/gpu_model_runner.py` | `GPUModelRunner.capture_model` |
| Live bucket pruning & zero-leak pool reclamation | [open-agent-infra/RSInfer@502a47ae](https://github.com/open-agent-infra/RSInfer/tree/502a47ae) | `rsinfer/` | `prune_graph_buckets` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./graph_bucketing.py` | `BucketPlan`, `GluePrecaptureMemoryReport`, `PoolMemoryReport`, `expected_padded_batch`, `optimize_graph_buckets_dp`, `plan_boot_glue_precapture_and_driver_headroom`, `simulate_graph_pool_high_water_mark` | Exact $O(M B_{\max}^2)$ Bellman DP bucket ladder, descending shared `graph_pool_handle` HBM reuse, metadata glue-graph key folding (`78 -> 12`), and post-precapture `empty_cache()` driver HBM guard |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second checks confirming `>32%` padded-compute savings over powers-of-two, `>65%` shared-pool HBM reduction, reference-cycle leak detection, and missing-`empty_cache()` driver module-load OOM prevention |
