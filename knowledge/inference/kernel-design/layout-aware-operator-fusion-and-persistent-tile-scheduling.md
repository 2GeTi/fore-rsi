<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Single-Pass Epilogue Fusion, Dual-Constraint Occupancy Staggering, and Persistent Stream-K Scheduling Eliminate HBM and Wave Cliffs

Unfused normalization, multi-stream hyper-connection, and quantization chains bounce identical activation tensors back and forth across HBM, while exceeding half-CU shared-memory or register budgets and assigning output tiles statically across compute units trigger 2x wave serialization cliffs. Fusing memory-bound producer-consumer chains in registers without crossing shared-memory or VGPR occupancy thresholds and splitting fractional remainder work across persistent Stream-K workers saturate both HBM bandwidth and matrix engines smoothly across batch sizes.

## Background and Motivation

Three distinct GPU utilization cliffs appear side by side in LLM serving profiles:

- Bandwidth amplification on unfused auxiliary and multi-stream residual chains: between dense or MoE projections, running separate kernels for residual addition, multi-stream Hyper-Connection (`mHC`) mixing [6], `RMSNorm`, and dynamic block quantization reads and writes the $M \times d$ activation tensor 3 to 4 times from HBM [4]. On decode and medium batches, auxiliary kernels consume 20% to 35% of step latency despite performing under 0.5% of total FLOPs.
- Shared-memory and register half-capacity occupancy cliffs: on accelerators with 64 KiB of shared memory (LDS) and 64K to 128K 32-bit vector registers (VGPRs) per Compute Unit (CU), loading two 16 KiB operand tiles simultaneously pushes peak shared memory to 49,152 B ($> 32\,768\text{ B}$), clamping residency at 1 CTA/CU instead of 2 CTAs/CU and forcing a 192-CTA recurrence grid into two serial waves. Conversely, blindly fusing heavy causal convolution and normalization loops past the 32 KiB or VGPR ceiling slows execution compared to two 2-CTA/CU kernels.
- Tail wave quantization and unaligned small-M BLAS fallbacks: a GPU with $N_{\text{CU}}$ physical SMs or CUs executes static data-parallel output tiles in discrete waves [3], losing nearly half of peak throughput when $N_{\text{tiles}} = N_{\text{CU}} + 4$ (for instance 108 tiles on 104 CUs), while vendor BLAS GEMMs on unsharded vocabulary heads ($V \ge 150\,000$) often drop into unaligned scalar reads on non-4-aligned row counts $1 < M \le 64$ ($M \bmod 4 \ne 0$).

## Applicability

Apply SRAM register fusion to contiguous row-local operator chains (such as residual addition with RMSNorm and dynamic tile quantization, terminal multi-stream `mHC + RMSNorm`, rotary embedding with paged KV scatter, and online-softmax FlashAttention [1, 2]), stagger non-overlapping shared-memory loads to hold 2 CTAs/CU, and deploy persistent Stream-K work decomposition [3] where $1 \le N_{\text{tiles}} / N_{\text{CU}} \le 4$:

```text
Row-local / terminal mHC chain --> 1 HBM read -> register contraction/norm/quant -> 1 HBM write
Multi-operand Triton kernel    --> Stagger non-overlapping tl.load lifetimes -> LDS <= C_LDS/2 & 2 CTAs/CU
GEMM / Split-KV (N_tiles)      --> Persistent N_CU workers pull (N_tiles * K_iters / N_CU) MAC units
Unsharded DP LM-head (M <= 64) --> Route M % 4 != 0 to single-scan in-place out_fp32 Triton kernel
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: single-pass register epilogue byte reduction, algebraic $S$-stream Hyper-Connection terminal column-mean contraction [6], online-softmax rescaling [1, 2], dual-constraint shared-memory and register CTA occupancy math, and persistent Stream-K fractional wave decomposition [3] hold across CUDA, ROCm, and MACA accelerators as well as SGLang, vLLM, and TensorRT-LLM.
- Tier 2 recalibrated parameters: query physical compute-unit count $N_{\text{CU}}$ (78, 104, 132, or 304), per-CU shared memory $C_{\text{LDS}}$ (64 KiB setting a 32 KiB 2-CTA ceiling versus 164 to 228 KiB on Hopper/Blackwell), per-CU register file $R_{\text{VGPR}}$ (65,536 or 131,072 32-bit registers) and wavefront width $W_{\text{lane}} \in \{32, 64\}$, and maximum single-scan row tile $B_M^{\max} = 64$ before weight re-reads invert custom vocabulary GEMMs.
- Tier 3 compiler and library specifics: verify zero private-stack register spills in compiled `ptxas` or fatbin metadata rather than trusting Python wrapper defaults, write custom unsharded vocabulary projections in place into captured graph `out_fp32` pointers so downstream samplers never read stale addresses, and revert to data-parallel GEMM scheduling once $N_{\text{tiles}} \ge 8 N_{\text{CU}}$.

## Principles and Analysis

### HBM Byte Reduction, Terminal Hyper-Connection Contraction, and Online Softmax

An unfused chain of $k$ row-local operators mapping $X^{(0)} \in \mathbb{R}^{M \times d}$ of input byte width $b_{\text{in}}$ through intermediate width $b_{\text{mid}}$ to quantized width $b_{\text{out}}$ (with group-$G$ scale width $b_{\text{scale}}$) moves $B_{\text{unfused}} = M d (b_{\text{in}} + 2(k - 1)b_{\text{mid}} + b_{\text{out}} + b_{\text{scale}} / G)$ bytes versus $B_{\text{fused}} = M d (b_{\text{in}} + b_{\text{out}} + b_{\text{scale}} / G)$ bytes in one kernel (-46% HBM traffic on `ResidualAdd + RMSNorm + Group-128 INT8/FP8 Quant` [4]).

For models maintaining $S$-stream Hyper-Connection residuals $X_{\text{tok}} \in \mathbb{R}^{S \times d}$ ($S = 4$) with stream-mixing matrix $H_{\text{res}} \in \mathbb{R}^{S \times S}$ and branch injection vector $h_{\text{post}} \in \mathbb{R}^{S \times 1}$ [6], the model exit computes $X'_{\text{tok}} = H_{\text{res}} X_{\text{tok}} + h_{\text{post}} y^\top$ and averages streams $r^\top = \frac{1}{S}\mathbf{1}_S^\top X'_{\text{tok}}$ before final `RMSNorm`. Pre-contracting column means $\alpha^\top = \frac{1}{S}\mathbf{1}_S^\top H_{\text{res}} \in \mathbb{R}^{1 \times S}$ and $\beta = \frac{1}{S}\mathbf{1}_S^\top h_{\text{post}} \in \mathbb{R}$ collapses two `[M, 4, d]` HBM round-trips and three kernel launches into one register combination plus `RMSNorm`:

$$
r^\top = \frac{1}{S}\mathbf{1}_S^\top \big(H_{\text{res}} X_{\text{tok}} + h_{\text{post}} y^\top\big) = \sum_{s=0}^{S-1} \alpha_s X_{\text{tok}}[s, :] + \beta y^\top
$$

Similarly, online normalizer rescaling [1, 2] streams KV tiles $(K_j, V_j)$ in one pass while updating running row maximum $m^{(j)} = \max(m^{(j-1)}, \max_{\text{col}} S^{(j)})$, rescale factor $\alpha^{(j)} = \exp(m^{(j-1)} - m^{(j)})$, partition sum $\ell^{(j)} = \alpha^{(j)} \ell^{(j-1)} + \sum_{\text{col}} \exp(S^{(j)} - m^{(j)})$, and accumulator $\tilde{O}^{(j)} = \mathrm{diag}(\alpha^{(j)}) \tilde{O}^{(j-1)} + \exp(S^{(j)} - m^{(j)}) V^{(j)}$, recovering exact softmax $O = \mathrm{diag}(\ell^{(J)})^{-1} \tilde{O}^{(J)}$ with zero intermediate $s_q \times L_{\text{ctx}}$ HBM traffic.

### Dual-Constraint Shared-Memory and VGPR Occupancy Plus Single-Scan Non-Aligned Routing

For a grid of $G$ CTAs where each CTA uses $W_{\text{warps}}$ warps/wavefronts of width $W_{\text{lane}}$ ($T_{\text{CTA}} = W_{\text{lane}} W_{\text{warps}}$ threads), peak shared memory $S_{\text{LDS}}$, and $r_{\text{thr}}$ vector registers per thread on a CU with limits $(T_{\max}, C_{\text{LDS}}, R_{\text{VGPR}})$, concurrent resident CTAs per CU $\Omega$ and wave count $N_{\text{waves}}(G)$ obey:

$$
\Omega = \min\!\left(\left\lfloor \frac{T_{\max}}{T_{\text{CTA}}} \right\rfloor,\; \left\lfloor \frac{C_{\text{LDS}}}{S_{\text{LDS}}} \right\rfloor,\; \left\lfloor \frac{R_{\text{VGPR}}}{T_{\text{CTA}} \cdot r_{\text{thr}}} \right\rfloor\right), \qquad N_{\text{waves}}(G) = \left\lceil \frac{G}{N_{\text{CU}} \, \Omega} \right\rceil
$$

In chunkwise linear-attention recurrence ($V'_t = V_t - W_t H_{t-1}$ followed by $H_t = \gamma_t H_{t-1} + K_t^\top V'_t$), loading 16 KiB tiles for $W_t$ and $K_t$ simultaneously consumes $S_{\text{LDS}} = 49\,152\text{ B} > 32\,768\text{ B}$ on a $C_{\text{LDS}} = 65\,536\text{ B}$ CU, forcing $\Omega = 1$ and splitting $G = 192$ CTAs across 2 waves on $N_{\text{CU}} = 104$ CUs. Deferring `tl.load(K_t)` until after `V'_t` stores lets the compiler reuse the same 16 KiB buffer ($S_{\text{LDS}} = 24\,576\text{ B} \le 32\,768\text{ B}$), unlocking $\Omega = 2$ (208 concurrent slots) so all 192 CTAs finish in a single wave. Note that widening the block to $W_{\text{warps}} = 8$ (`512` threads at $W_{\text{lane}} = 64$) with $r_{\text{thr}} = 192$ consumes $98\,304 > 131\,072 / 2$ registers and clamps $\Omega = 1$ even when $S_{\text{LDS}} \le 32\text{ KiB}$.

For unsharded data-parallel vocabulary projections ($W_{\text{vocab}} \in \mathbb{R}^{V \times d}$, weight bytes $S_W = 2 V d \approx 1.27\text{ GB}$), a custom 128-bit K-vectorized Triton kernel with row tile cap $B_M^{\max} = 64$ ($S_{\text{LDS}} \le 32\text{ KiB}, \Omega = 2$) transfers $B_{\text{HBM}}(M) = \lceil M / B_M^{\max} \rceil S_W + 2 M d + 4 M V$ bytes. Across non-4-aligned decode/verify batches $1 < M \le 64$ ($M \bmod 4 \ne 0$), $\lceil M / 64 \rceil = 1$ scans weights once and writes directly into the captured graph's `out_fp32` buffer, eliminating unaligned BLAS scalar fallbacks and separate `BF16 -> FP32` cast kernels. Above $M = 64$ (such as $M = 66$), $\lceil 66 / 64 \rceil = 2$ scans the 1.27 GB weight matrix twice and runs slower than vendor BLAS, making $M = 64$ a hard upper routing cutoff.

### Wave-Quantization Loss Versus Persistent Stream-K Partitioning

For $N_{\text{tiles}} = \lceil M / B_M \rceil \lceil N / B_N \rceil$ output tiles each running $I_K = \lceil K / B_K \rceil$ K-loop iterations of cost $\tau_{\text{iter}}$ on $P = N_{\text{CU}} \Omega$ slots, data-parallel scheduling takes $T_{\text{DP}} = \lceil N_{\text{tiles}} / P \rceil I_K \tau_{\text{iter}}$ and drops to $\approx 50.5\%$ wave utilization at $N_{\text{tiles}} = P + 1$ [3]. Persistent Stream-K [3] launches $W_{\text{pers}} = N_{\text{CU}}$ persistent workers and partitions total iterations $U_{\text{total}} = N_{\text{tiles}} I_K$ evenly into $[\lfloor w U_{\text{total}} / W_{\text{pers}} \rfloor, \lfloor (w + 1) U_{\text{total}} / W_{\text{pers}} \rfloor)$:

$$
T_{\text{Stream-K}}(N_{\text{tiles}}, I_K, W_{\text{pers}}) = \left\lceil \frac{N_{\text{tiles}} I_K}{W_{\text{pers}}} \right\rceil \tau_{\text{iter}} + c_{\text{split}} \, \tau_{\text{fixup}}
$$

With $c_{\text{split}} \le 2$ ordered L2 semaphore reductions per worker, Stream-K removes sawtooth wave cliffs whenever $\tau_{\text{fixup}} \ll I_K \tau_{\text{iter}}$.

## Method and Implementation

Upstream kernel coordinates are documented in [code_refs.md](./layout-aware-operator-fusion-and-persistent-tile-scheduling/code_refs.md). The companion directory packages the online-softmax verifier, fused `ResidualAdd + RMSNorm + INT8` byte model, algebraic 4-stream `mHC + RMSNorm` contractor, dual-constraint LDS/VGPR occupancy analyzer, and persistent Stream-K partitioner in [fusion_and_stream_k.py](./layout-aware-operator-fusion-and-persistent-tile-scheduling/fusion_and_stream_k.py) alongside its sub-second falsification probe in [verify_probe.py](./layout-aware-operator-fusion-and-persistent-tile-scheduling/verify_probe.py):

```python
from __future__ import annotations

import numpy as np


def contract_terminal_hyper_connections_rmsnorm(
    streams_msd: np.ndarray,
    branch_out_md: np.ndarray,
    h_res_ss: np.ndarray,
    h_post_s: np.ndarray,
    rms_gamma: np.ndarray,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Fuse S-stream Hyper-Connection mixing, stream mean, and final RMSNorm in one pass."""
    inv_s = 1.0 / float(h_res_ss.shape[0])
    alpha_s = inv_s * np.sum(h_res_ss, axis=0)
    beta = inv_s * float(np.sum(h_post_s))
    merged = np.einsum("s,msd->md", alpha_s, streams_msd) + beta * branch_out_md
    rms = np.sqrt(np.mean(merged * merged, axis=-1, keepdims=True) + eps)
    return (merged / rms) * rms_gamma[None, :]


def concurrent_cta_slots_per_device(
    *,
    num_cus: int = 104,
    wavefront_lanes: int = 64,
    warps_per_cta: int = 4,
    lds_bytes_per_cta: int = 24_576,
    vgprs_per_thread: int = 160,
    max_threads_per_cu: int = 1024,
    max_lds_per_cu: int = 65_536,
    max_vgprs_per_cu: int = 131_072,
) -> int:
    """Return total resident CTA slots across `num_cus` under thread, LDS, and VGPR ceilings."""
    threads = wavefront_lanes * warps_per_cta
    ctas_per_cu = max(
        1,
        min(
            max_threads_per_cu // threads,
            max_lds_per_cu // max(lds_bytes_per_cta, 1),
            max_vgprs_per_cu // max(threads * vgprs_per_thread, 1),
        ),
    )
    return num_cus * ctas_per_cu
```

Run the standalone falsification probe to confirm $<10^{-12}$ online-softmax parity, 46% fused HBM byte reduction, $<10^{-13}$ 4-stream `mHC + RMSNorm` terminal contraction equivalence, 24 KiB versus 48 KiB half-LDS and 8-warp VGPR occupancy cliffs, $M \le 64$ versus $M = 66$ single-scan weight-read inversion, and $>1.75\times$ Stream-K speedup on the 108-tile / 104-CU wave cliff:

```bash
python3 -B knowledge/inference/kernel-design/layout-aware-operator-fusion-and-persistent-tile-scheduling/verify_probe.py
```

## Experimental Setup

FlashAttention-2 [1] benchmarked single-pass online-softmax warp and CTA partitioning [2] across 512 to 16K sequence lengths on NVIDIA A100 and H100 SXM5 GPUs, and Stream-K [3] evaluated persistent MAC decomposition across 2,300 GEMM shapes on A100 (108 SMs), lifting wave-cliff shapes from 52% to over 91% of peak throughput. Staggered 24,576 B versus 49,152 B shared-memory occupancy on 192-CTA linear-attention recurrence, terminal 4-stream `mHC + RMSNorm` contraction [6], and non-4-aligned single-scan vocabulary routing were measured on a 24-GPU $3 \times 8$ 1P2D serving cluster of 64 GiB 104-CU GPUs (64-lane wavefronts, 64 KiB LDS/CU, 131,072 VGPRs/CU, 8 MiB L2 cache) running a 45-layer hybrid model ($V = 154\,880, d = 4096$) with 64 MiB L2-flushed microbenchmarks and 1,792 end-to-end requests.

## Results and Boundaries

Matching kernel fusion and tile decomposition to memory, occupancy, and wave constraints removes auxiliary HBM round-trips and discrete scheduling cliffs:

| Bottleneck Regime | Naive Unfused or Unaligned Baseline | Calibrated Fusion / Wave Schedule | Verified Net Impact & Boundary |
| --- | --- | --- | --- |
| `Add + RMSNorm + (1, 128) INT8/FP8 Quant` [4] | 3 kernels, 13.03 B/elem HBM traffic | 1 kernel, 7.03 B/elem HBM traffic | -46% HBM bytes, -2 launches |
| Terminal 4-stream `mHC` mix + mean + `RMSNorm` [6] | 3 kernels, two `[M, 4, d]` HBM round-trips | Pre-contracted 5-term register sum + `RMSNorm` | 1 launch, 0 intermediate `[M, 4, d]` HBM writes |
| 34-layer recurrence (192 CTAs on 104 CUs, 64 KiB LDS) | 49,152 B LDS ($\Omega = 1$, 2 waves, 90.45 ms) | Staggered load 24,576 B LDS ($\Omega = 2$, 1 wave, 83.34 ms) | -7.11 ms/bucket; blind conv+norm fusion (49 KiB) regresses +56% |
| Unsharded DP LM-head ($V = 154\,880$, $M \in [2, 11], M \bmod 4 \ne 0$) | Unaligned BLAS + cast copy (1,505..1,515 us) | Single-scan in-place `out_fp32` Triton (806..850 us) | 1.78x..1.87x faster; inverts at $M = 66 > 64$ (1.66 vs 1.56 ms) |
| 108 GEMM tiles on 104 CUs ($I_K = 32$) [3] | 2 data-parallel waves (64 K-iters, 52% util) | Persistent Stream-K (33.2 K-iters + 1 fixup) | +85% to +92% speedup; keep DP at exact 208-tile multiples |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: fuse row-local chains only while register spill remains zero (or L2-resident) and $\Omega$ stays preserved; let `torch.compile` (TorchInductor) handle trivial pointwise activations while reserving custom kernels for cross-reduction, rotary-scatter, multi-stream `mHC`, and block-quantization boundaries [4, 5].
- Tier 2 hardware recalibration: enforce $S_{\text{LDS}} \le C_{\text{LDS}} / 2$ (32 KiB on 64 KiB CUs) and $T_{\text{CTA}} r_{\text{thr}} \le R_{\text{VGPR}} / 2$ whenever grid size $G \in (N_{\text{CU}}, 2 N_{\text{CU}}]$, and cap single-scan unsharded vocabulary routing at $B_M^{\max} = 64$.
- Tier 3 graph and determinism guards: write custom vocabulary logits directly into the captured graph's pre-allocated `out_fp32` tensor address, and accumulate Stream-K partial tiles via ordered workspace semaphores rather than non-deterministic `atomicAdd` races [3].

## Pitfalls and Troubleshooting

### Blindly Fusing Adjacent Loops Across the Half-LDS or VGPR Occupancy Cliff

Merging a 4-tap causal convolution and L2 normalization into a single 49,152 B shared-memory loop drops 64-KiB-LDS CU occupancy from 2 CTAs/CU to 1 CTA/CU, slowing per-layer execution from 436.6 $\mu$s to 681.7 $\mu$s (+8.34 ms across 34 layers). Likewise, widening a 32 KiB CTA to 8 wavefronts (`512` threads) at 192 VGPRs/thread consumes 98,304 registers and still clamps occupancy at 1 CTA/CU. Always check both $S_{\text{LDS}}$ and $T_{\text{CTA}} r_{\text{thr}}$ before fusing.

### Allocating a Fresh Output Tensor Inside a Captured Graph Kernel Wrapper

Returning a newly allocated `torch.empty` tensor from a custom vocabulary kernel instead of writing in place into the pre-allocated `out_fp32` buffer leaves captured downstream sampling graphs reading stale warmup memory with zero runtime exceptions. Assert pointer identity `out.data_ptr() == out_fp32.data_ptr()` in pre-capture probes.

### Uninitialized `-inf - (-inf) -> NaN` in Masked Online Softmax and Cooperative Grid Deadlocks

When causal or sliding-window masks set an entire key block to $-\infty$, `exp(row_max - new_max)` evaluates $-\infty - (-\infty) = \mathrm{NaN}$ unless guarded by `isfinite(new_max)`. For persistent Stream-K kernels spinning on cross-CTA semaphores, launching more CTAs than `maxActiveBlocksPerMultiprocessor * N_CU` deadlocks the GPU because non-resident blocks cannot start until resident blocks exit [3].

## Related Work

Milakov and Gimelshein [2] derived single-pass online softmax; Dao [1] fused full attention passes in FlashAttention-2; Osama et al. [3] introduced persistent Stream-K GEMM decomposition adopted in CUTLASS and FlashMLA [5]; and Zhu et al. [6] formulated multi-stream Hyper-Connections.

Within `knowledge/inference/`, feed fused `(1, 128)` quantization epilogues into [outlier-rotation-and-hessian-aware-block-quantization](../quantization/outlier-rotation-and-hessian-aware-block-quantization.md), align Split-KV wave tables with absorbed and pooled MLA in [absorbed-mla-and-quantized-kv-layout-matching](../attention-state/absorbed-mla-and-quantized-kv-layout-matching.md) and [pooled-sparse-mla-speculative-grouping-and-slot-zero-guards](../attention-state/pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md), and capture fused chains inside [workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md).

## References

- [1] Tri Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning," Proceedings of ICLR (2024), Sections 2-3. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
- [2] Maxim Milakov and Natalia Gimelshein, "Online normalizer calculation for softmax" (2018), Section 3 single-pass recurrence. [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)
- [3] Muhammad Osama, Duane Merrill, Cris Cecka, Michael Garland, and John D. Owens, "Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU," Proceedings of ACM SIGPLAN PPoPP, pp. 429-431 (2023), Sections 3-5. [arXiv:2301.03598](https://arxiv.org/abs/2301.03598)
- [4] SGLang Per-Token Group Quantization and Fused Epilogue Kernels (`per_token_group_quant_fp8`). [sgl-project/sglang@75fada63 (fp8_kernel.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/kernels/ops/quantization/fp8_kernel.py)
- [5] DeepSeek-AI FlashMLA Fused Norm-RoPE-Cast Scatter and Persistent Tile Scheduler. [deepseek-ai/FlashMLA@98cea922 (fused_norm_rope_attn_rope_cast.py)](https://github.com/deepseek-ai/FlashMLA/blob/98cea922/flash_mla/fused_norm_rope_attn_rope_cast.py); [fmha_tile_scheduler.hpp](https://github.com/deepseek-ai/FlashMLA/blob/98cea922/csrc/cuda_kernels/sm100/prefill/dense/kernel/fmha_tile_scheduler.hpp)
- [6] Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, and Xun Zhou, "Hyper-Connections," Proceedings of ICLR (2025), Section 3 multi-stream residual mixing. [arXiv:2409.19606](https://arxiv.org/abs/2409.19606)
