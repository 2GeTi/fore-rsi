<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Moe execution

- [Tile-Aligned Grouped GEMMs, Roofline-Gated Expert Load Balancing, and BF16-Parity Fused Quantization Optimize MoE Serving](fused-grouped-gemm-and-online-expert-load-balancing.md): Routing sparse Mixture-of-Experts (MoE) tokens onto static placements suffers from Tensor-Core tile-padding waste at low token density and hot-expert straggler stalls at high concurrency, while replicating experts indiscriminately in the weight-bandwidth-bound regime or skipping intermediate BF16 rounding in fused dynamic quantization degrades decode…
