<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Multi-Step Device-Cycle Draft Graphs, Vocabulary Pruning, and Lockstep LM-Head Gathers

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Speculative EAGLE / NextN worker & vocab mapping | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/speculative/eagle_worker_v2.py) | `python/sglang/srt/speculative/eagle_worker_v2.py` | `EAGLEWorkerV2`, `EagleDraftWorker`, `init_token_map`, `init_cuda_graphs` |
| Precaptured decode & draft metadata glue graphs | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/model_executor/runner/metadata_glue_graph.py) | `python/sglang/srt/model_executor/runner/metadata_glue_graph.py`, `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` | `MetadataGlueGraph`, `DecodeCudaGraphRunner` |
| Multi-step device-cycle draft CUDA Graph runner | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py) | `python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py` | `EAGLEDraftCudaGraphRunner`, `EagleDraftInputBuffers`, `capture_one_shape` |
| Multi-step sparse-attention metadata & seed state | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/layers/attention/dsa_backend.py) | `python/sglang/srt/layers/attention/dsa_backend.py` | `DeepseekSparseAttnBackend`, `DeepseekSparseAttnMultiStepBackend`, `init_forward_metadata_in_graph` |
| Vocabulary-parallel logits processor & gather | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/layers/logits_processor.py) | `python/sglang/srt/layers/logits_processor.py`, `python/sglang/srt/distributed/device_communicators/vocab_gather.py` | `LogitsProcessor`, `_get_logits`, `VocabGather` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./draft_cycle_vocab.py` | `optimize_draft_vocab_and_depth`, `verify_pruned_draft_lossless`, `pack_order_preserving_f32_argmax_i64`, `evaluate_lockstep_lmhead_gather_us`, `simulate_readonly_sparse_seed_moe_parity`, `check_post_precapture_driver_headroom` | Lossless pruned-vocab rejection sampling, `0x7FFFFFFF` vs `0xFFFFFFFF` sign-bit-31 `int64` argmax packing, 4-GPU P2P vs 8-GPU bridge LM-head gather crossover, read-only `>= 2048` sparse-seed MoE invariance, and post-precapture `empty_cache()` headroom |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second parity and counterexample checks across Zipf/heavy-tail distributions, IEEE-754 sign-bit-31 bug (`-0.25 > 2.5`), and sparse-seed perturbation |
