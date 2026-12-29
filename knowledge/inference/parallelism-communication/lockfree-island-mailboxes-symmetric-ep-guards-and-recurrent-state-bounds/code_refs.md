<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Lock-Free Cross-Island Mailboxes, Symmetric EP Guards, and Recurrent State Bounds

Companion runnable reference and sub-second falsification probe for [lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds.md](../lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds.md):

- [island_mailbox_ep_and_state_guards.py](./island_mailbox_ep_and_state_guards.py): 3-fence write-combining & non-coherent L2 cross-island P2P mailbox verifier (`audit_cross_island_p2p_mailbox_fences`), reserve-before-clear `1..65535` extended admission mailbox vs 512-slot wrap / clear-before-reserve drop auditor (`audit_extended_admission_mailbox`), symmetric `LowLatencyLayout` RDMA offset & 5-tuple `handle[3]` zero-copy combine & `per_ep_rank_max_reqs` capacity guard (`audit_symmetric_low_latency_ep`, `compute_ep_dispatch_capacity`), and `bfloat16` vs `float32` hybrid recurrent state pool capacity & `4K..64K` horizon drift simulator (`analyze_recurrent_state_pool_bounds`).
- [verify_probe.py](./verify_probe.py): Sub-second CPU verification probe catching missing post-flag WC-flush deadlocks, stale L2 reads without post-spin acquire or layer-0 lockstep publish, 1,136 silent drops on 1,200-burst clear-before-reserve / 512-slot wrap vs 0 drops on guarded `65535` ring, heterogeneous DP bucket RDMA offset corruption, `handle[3]` zero-copy combine binding, runtime `RuntimeError` on `max_running_requests = 256` capacity overflow, and `4K` vs `64K` BF16/FP32 recurrent state precision crossover.
