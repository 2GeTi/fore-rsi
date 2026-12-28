<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Chunked WY Linear-Attention Updates and Asymmetric Mixed-Precision Verification

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit / PR | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Chunkwise WY gated delta prefill | [fla-org/flash-linear-attention@68faca89](https://github.com/fla-org/flash-linear-attention/blob/68faca89/fla/ops/gated_delta_rule/chunk.py) | `fla/ops/gated_delta_rule/chunk.py`, `fla/ops/gated_delta_rule/chunk_fwd.py` | `chunk_gated_delta_rule`, `chunk_gated_delta_rule_fwd` |
| Inter-chunk recurrent state propagation | [fla-org/flash-linear-attention@68faca89](https://github.com/fla-org/flash-linear-attention/blob/68faca89/fla/ops/common/chunk_delta_h.py) | `fla/ops/common/chunk_delta_h.py` | `chunk_gated_delta_rule_fwd_h` |
| Fused KDA causal conv & gating speculative verify | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/kernels/ops/attention/linear/fused_kda_conv_recurrent_verify.py) | `python/sglang/kernels/ops/attention/linear/fused_kda_conv_recurrent_verify.py` | `fused_kda_conv_gating_verify_kernel`, `fused_kda_conv_gating_verify` |
| Post-verification recurrent state commit & conv scatter | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/kernels/ops/attention/linear/kda_replayssm_spec_decode.py); [sgl-project/sglang#55489](https://github.com/sgl-project/sglang/pull/55489) | `python/sglang/kernels/ops/attention/linear/kda_replayssm_spec_decode.py`, `python/sglang/kernels/ops/mamba/mamba_state_scatter_triton.py` | `kda_replayssm_exact_fold_kernel`, `commit_kda_replayssm_after_verify`, `fused_conv_window_scatter_multi` |
| Hybrid strided prefix state pool & radix tree | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/mem_cache/radix_cache.py) | `python/sglang/srt/mem_cache/radix_cache.py`, `python/sglang/srt/mem_cache/memory_pool.py` | `RadixCache`, `HybridLinearKVPool` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./chunked_wy_delta.py` | `asymmetric_wy_verify_and_compact_commit`, `ozaki_bf16_split`, `division_free_mod3_row_count`, `evaluate_occupancy_and_l2_spill_working_set`, `compare_decoupled_vs_monolithic_wy6_fusion` | Right-multiplied $M_{\text{WY}} \mathrm{diag}(\beta)$ coupling, 3-term BF16 Ozaki $H_0 P$ + IEEE FP32 $Z T$ verification, compact rank-1 commit (`<= 103` vs `153` VGPRs), monolithic 4-warp `> 128`-VGPR residency halving + 5.86x barrier inflation, and active-slot L2 spill bounds |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second parity check covering non-uniform $\beta_t$ compact state commits (`< 1e-5`), 2-term Ozaki truncation cliff, `103`-VGPR 2-CTA/CU remote commit vs `153`/`240`-VGPR 1-CTA/CU residency halving, and decoupled vs monolithic WY6 barrier inflation |
