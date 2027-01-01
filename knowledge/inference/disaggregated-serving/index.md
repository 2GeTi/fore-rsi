<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Disaggregated serving

- [Prefill-Decode Disaggregation and Layer-Streamed RDMA KV Handoffs Eliminate Cross-Phase Interference](prefill-decode-separation-and-balanced-kv-handoff.md): Colocating compute-bound long-prompt prefills and bandwidth-bound autoregressive decodes on the same GPU replica forces a single parallelism layout to compromise both phases while coupling tail decode jitter to prompt bursts. Separating prefill and decode onto phase-specialized GPU pools sized by fluid capacity balance, coalescing contiguous page transfers…
- [Row-Permutation CP Prefill, Saturation-Gated Double-Buffered Replay, and PCIe-Affine Late-Bound Dispatch](sync-free-cp-prefill-overlap-and-pci-affine-late-binding.md): Executing interleaved context-parallel prefill with sequence-order pack and unpack barriers, synchronous breakable-graph host staging, and arrival-time rank assignment wastes tens of gigabytes of HBM traffic per bucket and creates severe tail queueing skew across disaggregated decode ranks. Exploiting row-permutation equivariance across token-wise FFN and…
