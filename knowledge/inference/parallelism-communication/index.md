<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Parallelism communication

- [Lock-Free Cross-Island P2P Mailboxes, Symmetric Low-Latency EP Buffer Guards, and Hybrid Recurrent State Bounds Prevent Distributed Silent Corruption](lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds.md): Scaling disaggregated MoE and hybrid linear-attention serving across multi-root PCIe islands and multi-host RDMA fabrics exposes three classes of silent distributed failure: hung or dropped cross-island P2P mailbox handoffs, asymmetric ping-pong RDMA offset corruption when heterogeneous DP batch buckets replay low-latency Expert Parallelism (EP) graphs…
- [Payload-Routed P2P Collectives and Non-Cooperative Dual-Stream MoE Overlap Hide Multi-GPU Latency](shape-routed-collectives-and-moe-dispatch-overlap.md): Routing small decode tensor-parallel or head-island collectives through multi-hop ring kernels pays tens of microseconds of barrier overhead, while oversubscribing cross-GPU P2P push blocks, starving batched RDMA doorbells, or running synchronous AllToAll expert dispatch stalls GPU matrix engines across dozens of layers per token step. Combining…
