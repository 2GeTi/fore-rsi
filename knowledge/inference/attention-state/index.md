<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Attention state

- [Matrix-Absorbed Multi-Head Latent Attention and Split-KV Layouts Slash Decode Bandwidth Without Hurting Prefill Compute](absorbed-mla-and-quantized-kv-layout-matching.md): Decompressing Multi-head Latent Attention (MLA) keys and values during autoregressive decode expands a 576-element latent cache entry into $2 \times H \times d_h$ full per-head vectors, destroying MLA's memory-bandwidth advantage. Absorbing key and value up-projections ($W_{UK}$ and $W_{UV}$) into query and output projections during decode, gating fused…
- [Chunked WY Linear-Attention Updates, Asymmetric Mixed-Precision Verification, and Strided Checkpoints Scale Hybrid Models](chunked-linear-attention-and-hybrid-prefix-checkpoints.md): Advancing recurrent linear-attention states token by token during prefill underutilizes GPU matrix engines by over 20x, while snapshotting recurrent state matrices at every prefix token or materializing full per-step speculative states exhausts HBM capacity and bandwidth. Factoring prefill blocks through chunkwise WY matrix products, pairing three-term…
- [Speculative Query Grouping, Pooled Sparse-MLA Sentinel Schedules, and Physical Slot-Zero Guards Prevent Silent Attention Corruption](pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md): Multi-token speculative verification, block-pooled sparse attention indexers, and paged latent KV caches deliver compounding decode speedups on compressed-attention transformers, yet four subtle boundary violations silently corrupt logits or inject NaNs across batches. Enforcing mode-isolated `s_q` query grouping, in-CTA binary-search sentinel schedules…
