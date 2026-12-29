<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Payload-Routed P2P Collectives and Non-Cooperative Dual-Stream MoE Overlap

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module / Header Path | Primary Symbols |
| --- | --- | --- | --- |
| 1-stage & 2-stage P2P IPC AllReduce kernels | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/kernels/aot/csrc/allreduce/custom_all_reduce.cuh) | `python/sglang/kernels/aot/csrc/allreduce/custom_all_reduce.cuh` | `cross_device_reduce_1stage`, `cross_device_reduce_2stage`, `CustomAllreduce` |
| PCIe & intra-node P2P IPC communicator | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/distributed/device_communicators/pcie_ipc_ar.py) | `python/sglang/srt/distributed/device_communicators/pcie_ipc_ar.py`, `python/sglang/srt/distributed/device_communicators/custom_all_reduce.py` | `PcieIpcCommunicator`, `pcie_ipc_all_reduce`, `CustomAllreduce` |
| Dual-stream MoE DeepEP token dispatcher | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/layers/moe/token_dispatcher/deepep.py) | `python/sglang/srt/layers/moe/token_dispatcher/deepep.py` | `DeepEPDispatcher`, `_DeepEPDispatcherImplLowLatency`, `dispatch_a`, `dispatch_b`, `combine_a`, `combine_b` |
| Internode & intranode EP dispatch / combine kernels | [deepseek-ai/DeepEP@009ee50a (dispatch.cuh)](https://github.com/deepseek-ai/DeepEP/blob/009ee50a/deep_ep/include/deep_ep/impls/ep/dispatch.cuh); [deepseek-ai/DeepEP@009ee50a (combine.cuh)](https://github.com/deepseek-ai/DeepEP/blob/009ee50a/deep_ep/include/deep_ep/impls/ep/combine.cuh) | `deep_ep/include/deep_ep/impls/ep/dispatch.cuh`, `deep_ep/include/deep_ep/impls/ep/combine.cuh`, `csrc/kernels/ep/dispatch.hpp` | `dispatch_impl`, `combine_impl`, `launch_dispatch`, `launch_combine` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./collectives_and_overlap.py` | `select_allreduce_protocol`, `plan_p2p_island_push_pull_ctas`, `simulate_lockfree_ext_mailbox_burst`, `simulate_reader_asymmetric_buffer_zeroing`, `evaluate_noncoop_dual_stream_cycle`, `compute_tiered_graph_pool_hbm_bytes` | $\alpha$-$\beta$ P2P protocol routing, exact 3-regime snoop-free `1 / 8 / 8+26 / 8+52` island CTAs (`4 / 192 / 384 KiB/rank`), reader-asymmetric `buffers[0]` vs `buffers[1]` dispatch-count zeroing, non-cooperative 37/49/73 `comm_stream` CU budget across 47 MoE calls/cycle, and 3.65 GiB tiered graph-pool reuse |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second checks covering TP=8/TP=2 crossovers, exact `4 / 192 / 384 KiB/rank` `1 / 8 / 8+26 / 8+52` thresholds, snoop penalty, sole-reader `buffers[0]` vs dual-reader `buffers[1]` race guard, cooperative-flag / 72-CTA / lossy-combine regressions, and tiered pool HBM savings |
