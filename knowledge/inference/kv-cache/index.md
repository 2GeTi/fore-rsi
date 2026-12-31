<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Kv cache

- [Radix Prefix Caching, Layer-Pipelined KV Prefetch, and Query-Aware Bounding-Box Selection Scale Long-Context KV Caches](tiered-kv-prefetch-and-query-aware-page-selection.md): Recomputing shared multi-turn and agentic tool prefixes burns redundant prefill FLOPs, while streaming 64K-token HBM KV caches on every decode step bottlenecks memory bandwidth and static sink-plus-window eviction permanently drops mid-context needles. Combining ancestor-locked LRU `RadixCache` prefix trees, pinned dual-stream host-DRAM prefetching, and…
