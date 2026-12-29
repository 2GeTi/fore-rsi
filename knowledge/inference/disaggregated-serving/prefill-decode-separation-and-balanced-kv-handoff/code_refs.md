<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Prefill-Decode Disaggregation and Layer-Streamed RDMA KV Handoffs

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Multi-NIC RDMA KV transfer engine | [kvcache-ai/Mooncake@c5e6d02e](https://github.com/kvcache-ai/Mooncake/blob/c5e6d02e/mooncake-transfer-engine/include/transfer_engine.h) | `mooncake-transfer-engine/include/transfer_engine.h` | `TransferEngine`, `batchTransferSync` |
| Disaggregated Mooncake KV sender & shard barrier | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/disaggregation/mooncake/conn.py) | `python/sglang/srt/disaggregation/mooncake/conn.py` | `MooncakeKVManager`, `MooncakeKVSender`, `MooncakeKVReceiver` |
| Decode-side KV completion polling & admission | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/disaggregation/decode.py) | `python/sglang/srt/disaggregation/decode.py` | `SchedulerDisaggregationDecodeMixin`, `KVPoll` |
| Prefill-side disaggregated bootstrap & send queue | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/disaggregation/prefill.py) | `python/sglang/srt/disaggregation/prefill.py` | `SchedulerDisaggregationPrefillMixin` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./pd_disaggregation.py` | `PDClusterPlan`, `PDWorkloadHardwareSpec`, `closed_loop_disagg_throughput_ceiling`, `compute_pipelined_handoff_ms`, `optimize_pd_cluster_split`, `verify_all_shards_kv_handoff_barrier` | Three-pipe fluid capacity balance $\min(N_P \mu_P, N_D \mu_D, \mu_{\text{RDMA}})$, layer-pipelined RDMA hiding, closed-loop token-flow conservation ceiling, and all-shard `ret == 0` `KVPoll` completion guard preventing premature decode |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second checks confirming 2P1D vs 1P2D workload shifts, `>95%` pipelined RDMA hiding, slow-TCP MHA falsification, and partial-shard premature-decode race detection |
