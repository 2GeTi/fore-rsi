<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Engine scheduling

- [Dynamic Chunked-Prefill Token Budgets, KV Watermark Admission, and Anti-Sawtooth Pacing Bound Latency Without Thrashing](chunked-prefill-budgets-and-kv-watermark-admission.md): Running newly arrived long prompts as monolithic prefill batches stalls active decode users for hundreds of milliseconds, while admitting new requests whenever a single KV page is free triggers mid-generation eviction storms and launching partial disaggregated prefill waves fragments full-bucket throughput. Piggybacking SLO-calibrated prefill chunks behind…
