<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Dynamic Chunked-Prefill Budgets, KV Watermarks, and Anti-Sawtooth Pacing

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Chunked prefill token budget & `new_token_ratio` watermark | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/managers/scheduler.py) | `python/sglang/srt/managers/scheduler.py` | `Scheduler`, `get_next_batch_to_run` |
| DP controller load-snapshot tracking & dispatch | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/managers/data_parallel_controller.py) | `python/sglang/srt/managers/data_parallel_controller.py` | `DataParallelController` |
| Block-paged non-contiguous KV memory allocator | [vllm-project/vllm@a29e776c](https://github.com/vllm-project/vllm/tree/a29e776c) | `vllm/v1/core/kv_cache_manager.py` | `KVCacheManager` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./sarathi_watermark.py` | `RequestSpec`, `ScheduleMetrics`, `aggregate_dp_rank_load_snapshots`, `compute_dynamic_prefill_chunk`, `should_defer_partial_disagg_prefill`, `simulate_serving_schedule` | SLO-bounded dynamic chunked prefill, forward KV headroom admission watermark, zero-starvation disaggregated partial-bucket pacing, and lossless `RCVHWM` multi-rank load snapshot aggregation vs `CONFLATE=1` drop |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second checks falsifying unchunked TPOT P99 spikes (`>120 ms`), zero-watermark thrashing (`5+` evictions), `CONFLATE=1` 15-of-16 rank snapshot loss, and fixed-timeout tail starvation |
