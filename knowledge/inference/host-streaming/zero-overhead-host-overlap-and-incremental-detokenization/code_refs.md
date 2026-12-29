<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Future-Token Host-Device Overlap and Incremental UTF-8 Detokenization

Companion runnable reference and sub-second falsification probe for [zero-overhead-host-overlap-and-incremental-detokenization.md](../zero-overhead-host-overlap-and-incremental-detokenization.md):

- [overlap_and_utf8.py](./overlap_and_utf8.py): 1-step `future_token_ids` overlapped scheduler simulator (`simulate_overlapped_decode_loop`), even/odd ping-pong vs single-bank batch-compaction slot-aliasing auditor (`audit_future_token_bank_compaction`), and $O(1)$ stateful UTF-8 + SentencePiece prefix-window + stop-prefix holdback detokenizer (`IncrementalUTF8Detokenizer`).
- [verify_probe.py](./verify_probe.py): Sub-second CPU verification probe checking $>1.30\times$ overlap speedup, CPU-bound saturation when $T_{\text{CPU}} > T_{\text{GPU}}$, single-bank slot-aliasing counterexample vs 2-bank ping-pong isolation, split multi-byte UTF-8 and SentencePiece space fidelity, and partial multi-token stop-sequence suppression.
