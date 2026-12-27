<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Single-Pass Epilogue Fusion, Dual-Constraint Occupancy, and Persistent Stream-K Scheduling

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Single-pass tiled online-softmax attention | [Dao-AILab/flash-attention@1b5785c5](https://github.com/Dao-AILab/flash-attention/tree/1b5785c5) | `csrc/flash_attn/src/flash_fwd_kernel.h` | `compute_attn_1rowblock` |
| Persistent Stream-K GEMM work decomposition | [NVIDIA/cutlass@9c47f15a](https://github.com/NVIDIA/cutlass/blob/9c47f15a/include/cutlass/gemm/kernel/gemm_universal_streamk.h) | `include/cutlass/gemm/kernel/gemm_universal_streamk.h` | `ThreadblockSwizzleStreamK` |
| Fused per-token group quantization & norm epilogues | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/kernels/ops/quantization/fp8_kernel.py) | `python/sglang/kernels/ops/quantization/fp8_kernel.py` | `per_token_group_quant_fp8`, `sglang_per_token_group_quant_int8` |
| Chunked linear-attention recurrence shared-memory staging | [fla-org/flash-linear-attention@68faca89](https://github.com/fla-org/flash-linear-attention/blob/68faca89/fla/ops/common/chunk_delta_h.py) | `fla/ops/common/chunk_delta_h.py` | `chunk_gated_delta_rule_fwd_kernel_h_blockdim64` |
| Fused norm-RoPE-cast scatter & persistent FMHA scheduler | [deepseek-ai/FlashMLA@98cea922](https://github.com/deepseek-ai/FlashMLA/blob/98cea922/flash_mla/fused_norm_rope_attn_rope_cast.py) | `flash_mla/fused_norm_rope_attn_rope_cast.py` | `fused_norm_rope_cast` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./fusion_and_stream_k.py` | `DualConstraintOccupancyReport`, `FusedNormQuantOutput`, `StreamKScheduleSummary`, `contract_terminal_hyper_connections_rmsnorm`, `evaluate_cta_occupancy_and_waves`, `fused_residual_rmsnorm_int8`, `plan_and_verify_stream_k_gemm`, `should_route_single_scan_unaligned_lmhead`, `tiled_online_softmax_attention` | Single-pass online softmax, fused `ResidualAdd + RMSNorm + INT8` byte reduction, algebraic $S$-stream Hyper-Connection terminal contraction, dual-constraint LDS/VGPR occupancy waves, non-4-aligned single-scan LM-head routing, and Stream-K wave cliff elimination |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second parity and counterexample checks covering `< 1e-12` online softmax, 32 KiB half-LDS & 8-warp VGPR occupancy cliffs, terminal 4-stream `mHC + RMSNorm` `< 1e-13` equivalence, `M = 66` 2-pass weight-scan inversion, and Stream-K 108/104 speedup |
