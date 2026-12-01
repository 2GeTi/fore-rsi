<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Knowledge Index

## Kernels, Hybrid Layers, and Graph Capture

- [Lock Kernel Tile Constants, Hybrid Layer Fusions, and CUDA Graph Buckets to the Target Model and Chip](kernels-and-graphs/shape-locked-fusion-hybrid-layers-and-cuda-graphs.md): Bind exact model dimensions as compile-time constants, fuse norm, RoPE, greedy argmax, hybrid recurrent, and dual-regime MoE kernels, and capture exact decode batch buckets in CUDA graphs.

## KV Cache, Scheduling, and Speculative Decoding

- [Align Prefix Caching, Dynamic Prefill Chunking, and Concurrency-Gated Speculation with the Workload](kv-and-scheduling/workload-locked-kv-prefill-chunking-and-speculation.md): Match radix page granularity and static VRAM pools to multi-turn traces, adapt prefill chunking by live decode concurrency, preserve CPU-GPU overlap, and gate speculative draft depth by batch size.

## Parallelism, Collectives, and Host Streaming

- [Match Tensor Parallelism, Custom Collectives, NUMA Pinning, and Async Streaming to Cluster Topology](parallelism-and-serving/topology-aware-collectives-and-host-streaming.md): Eliminate unnecessary tensor parallelism when weights and KV fit, adapt custom P2P reductions to NVLink versus PCIe root topology, pin worker NUMA affinity, and keep detokenization and SSE streaming off the GPU critical loop.
