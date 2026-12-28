<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Tile-Aligned Grouped GEMMs, Roofline-Gated EPLB, and BF16-Parity Fused Quantization

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Contiguous & masked Grouped GEMM | [deepseek-ai/DeepGEMM@09e7d8e7](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh) | `deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh` | `sm90_fp8_gemm_1d2d_impl` |
| Triton masked / fused MoE runner & router gate | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py) | `python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py`, `python/sglang/kernels/ops/moe/moe_fused_gate.py` | `fused_moe_kernel`, `moe_fused_gate` |
| Online `EPLB` greedy max-quotient & LPT packing | [deepseek-ai/EPLB@d52c72d5](https://github.com/deepseek-ai/EPLB/blob/d52c72d5/eplb.py); [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/eplb/expert_location_dispatch.py) | `eplb.py`, `python/sglang/srt/eplb/expert_location_dispatch.py` | `rebalance_experts`, `ExpertLocationDispatchInfo`, `topk_ids_logical_to_physical` |
| Dynamic per-token INT8 activation quantization | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/kernels/ops/quantization/int8_kernel.py) | `python/sglang/kernels/ops/quantization/int8_kernel.py` | `per_token_quant_int8`, `per_token_group_quant_int8` |
| Approximate C++ `nopack` kernel counterexample | [MetaX-MACA/mcoplib@39511c53](https://github.com/MetaX-MACA/mcoplib/blob/39511c53/op/sglang/csrc/quantization/int8_quant_kernels.cu) | `op/sglang/csrc/quantization/int8_quant_kernels.cu` | `fused_silu_mul_dq_nomask_quant_nopack` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./moe_eplb.py` | `compute_grouped_gemm_tile_efficiency`, `rebalance_moe_eplb`, `evaluate_eplb_roofline_step_us`, `quantize_swiglu_bf16_parity_int8`, `loop_hoisted_biased_topk` | $B_M = 16$ vs $B_M = 64$ sparse-decode tile occupancy cliff, $M_{\text{ridge}} = \frac{1}{2} I_{\text{ridge}} b_{\text{weight}}$ Roofline gate on `EPLB` replication, in-register $\Pi_{\text{bf16}}$ + $10^{-10}$ zero-row guard in fused SwiGLU INT8 quantization, and $2K + 1$ loop-hoisted router reductions |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second checks covering `BM=64` (16.7% row util) vs `BM=16` sparse-decode tile efficiency, high-batch `EPLB` straggler wins, low-batch weight-bandwidth negative transfer, and 0-ULP BF16 quantization parity |
