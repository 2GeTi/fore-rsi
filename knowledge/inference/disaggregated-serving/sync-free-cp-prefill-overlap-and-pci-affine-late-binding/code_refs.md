<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Row-Permutation CP Prefill, Saturation-Gated Replay, and PCIe-Affine Late-Bound Dispatch

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Interleaved CP piecewise capture & execution | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/layers/cp/bcg/bcg.py) | `python/sglang/srt/layers/cp/bcg/bcg.py` | `PrefillCPBCGInput`, `execute_prefill_cp_bcg`, `filter_prefill_cp_bcg_capture_num_tokens` |
| Hybrid linear-attention & sparse MLA model layers | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/models/glm5_next.py) | `python/sglang/srt/models/glm5_next.py` | `Glm5NextLinearAttention`, `Glm5NextDecoderLayer`, `Glm5NextModel` |
| Piecewise prefill graph loading & static buffer binding | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py) | `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` | `PrefillCudaGraphRunner`, `load_batch`, `replay` |
| Attention shared-read WAR barrier lifecycle | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/layers/attention/base_attn_backend.py) | `python/sglang/srt/layers/attention/base_attn_backend.py` | `SharedReadEnds`, `AttentionBackend` |
| Sparse-attention extend plan & ragged scratch buffers | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/layers/attention/dsa/kpool_plan.py) | `python/sglang/srt/layers/attention/dsa/kpool_plan.py` | `_get_ragged_scratch`, `KPoolExtendPlan`, `init_kpool_extend_metadata` |
| Disaggregated Mooncake RDMA KV handoff & pacing | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/disaggregation/mooncake/conn.py); [kvcache-ai/Mooncake@c5e6d02e](https://github.com/kvcache-ai/Mooncake/tree/c5e6d02e) | `python/sglang/srt/disaggregation/mooncake/conn.py` | `MooncakeKVManager`, `MooncakeKVSender`, `batch_transfer_sync` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./cp_prefill_and_late_binding.py` | `verify_cp_planar_permutation_invariance`, `select_war_barrier_mode`, `discover_bmc_filtered_pcie_nic_map`, `build_island_interleaved_rank_order`, `simulate_island_interleaved_late_dispatch`, `simulate_pinned_ring_lifetime_safety` | Planar CP row-permutation equivariance, `>= 15360` `POST_REPLAY` saturation gate, BMC (`0x1a03` / `0x102b`) PCIe filter, $\pi(i) = (i \bmod N_{\text{islands}}) G_{\text{island}} + \lfloor i / N_{\text{islands}} \rfloor$ cross-island dispatch, and H2D vs D2H ring lifetime safety |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second parity and counterexample checks across square ($R_D = 16, G_{\text{island}} = 4$) and non-square ($R_D \in \{8, 32\}, G_{\text{island}} = 4$) island topologies |
