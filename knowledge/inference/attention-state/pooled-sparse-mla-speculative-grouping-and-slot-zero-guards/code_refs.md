<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Speculative Query Grouping, Pooled Sparse-MLA Schedules, and Slot-Zero Guards

Companion runnable reference and sub-second falsification probe for [pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md](../pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md):

- [pooled_mla_and_slot_guards.py](./pooled_mla_and_slot_guards.py): Mode-isolated `s_q` verify query grouper (`group_speculative_verify_queries`), 1-layer MTP post-KV activation shrink guard (`shrink_post_kv_draft_activations`), `KPool` `2051` trailing-`-1` sentinel generator & 11-step binary-search schedule (`build_kpool_sparse_index_row`, `binary_search_valid_kpool_prefix`), `N_CU`-parameterized length-decoupled static `FlashMLASchedMeta` planner (`plan_static_flashmla_sched_meta`), 4D paged KV flattened token-stride resolver (`resolve_paged_kv_token_stride`), and dual-entry physical slot-0 NaN/overwrite guard (`SafePagedKVPool`).
- [verify_probe.py](./verify_probe.py): Sub-second CPU verification probe catching `bs = 6` 1-token draft cross-request bleed under naive `rows % s_q == 0`, multi-layer draft shrink misuse, the exact 75% trailing `-1` sentinel rate across `L_seq > 2051`, dummy `seq_len = 1` schedule truncation & `b_q = 1` split preservation, 64x 4D page-stride OOB bugs, and `0.0 * NaN` propagation when unquantized `set_kv_buffer` lacks `loc > 0` slot-0 protection.
