<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Radix Prefix Caching, Layer-Pipelined KV Prefetch, and Query-Aware Page Selection

Companion runnable reference and sub-second falsification probe for [tiered-kv-prefetch-and-query-aware-page-selection.md](../tiered-kv-prefetch-and-query-aware-page-selection.md):

- [radix_prefetch_quest.py](./radix_prefetch_quest.py): Ancestor-locked LRU `RadixPrefixCache`, leaf-only-lock shared-prefix corruption auditor (`audit_ancestor_lock_protection`), pinned vs pageable layer-pipelined PCIe DRAM prefetch planner (`plan_pipelined_dram_kv_prefetch`), and Quest bounding-box sparse attention (`quest_bounding_box_attention`, `evaluate_quest_vs_static_window`).
- [verify_probe.py](./verify_probe.py): Sub-second CPU verification probe checking ancestor-lock safety vs buggy non-ancestor eviction corruption, pinned PCIe Gen5 MLA prefetch speedup vs pageable/Gen3 fallback, and mid-context needle recall vs uniform-aggregation density boundary.
