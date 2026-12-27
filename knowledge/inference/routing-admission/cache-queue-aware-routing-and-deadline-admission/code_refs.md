<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Predicted-TTFT Cache-Queue Routing and Deadline Admission

Companion runnable reference and sub-second falsification probe for [cache-queue-aware-routing-and-deadline-admission.md](../cache-queue-aware-routing-and-deadline-admission.md):

- [predicted_ttft_router.py](./predicted_ttft_router.py): Shadow-LRU predicted-TTFT gateway router with synchronous vs stale-heartbeat load tracking and priority-tiered warm-turn deadline admission (`PredictedTTFTRouter`, `simulate_cluster_routing`), plus cumulative vs unchained page-hash false-hit auditor (`audit_cumulative_vs_unchained_page_hashes`).
- [verify_probe.py](./verify_probe.py): Sub-second CPU verification probe checking hot-prefix spillover gains over Round-Robin and Sticky-Hash, 2.2x overload SLO preservation & warm continuation survival, unchained middle-of-prompt false-hit rejection, and stale-heartbeat thundering-herd prevention.
