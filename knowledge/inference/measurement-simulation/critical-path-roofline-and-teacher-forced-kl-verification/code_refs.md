<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Teacher-Forced Forward KL, Tail-Spike Gating, and Workload Conservation

Companion runnable reference and sub-second falsification probe for [critical-path-roofline-and-teacher-forced-kl-verification.md](../critical-path-roofline-and-teacher-forced-kl-verification.md):

- [kl_and_roofline.py](./kl_and_roofline.py): Top-$M$-plus-tail FP64 teacher-forced forward KL auditor with joint `(mean_kl, p99_kl, max_kl)` and margin-aware argmax gating (`audit_teacher_forced_kl`), dual-state (`cold_flush` + `warm prefill_hit`) asymmetric spike and long-CoT truncation auditor (`audit_dual_state_kl_and_cot_truncation`), speculative accepted-token & cold-flush cache-hygiene conservation auditor (`audit_speculative_workload_conservation`), and stage-separated prefill/decode Roofline model (`attribute_prefill_decode_roofline`).
- [verify_probe.py](./verify_probe.py): Sub-second CPU verification probe checking $10^{-5}$ BF16 tie resilience, non-argmax tail corruption detection, 1-token `max_kl = 45` spike rejection when diluted below `mean_kl < 0.025`, asymmetric dual-state spikes (`cold 3.3503` vs `warm 27.2463`) plus clean-KL long-CoT truncation detection across all five silent traps, unaccepted speculative draft inflation & cold-flush cache-leak detection, and stage-separated Roofline attribution.
