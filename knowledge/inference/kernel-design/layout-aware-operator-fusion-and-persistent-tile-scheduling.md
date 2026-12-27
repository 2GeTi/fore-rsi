<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Single-Pass Epilogue Fusion and Persistent Stream-K Tile Scheduling Eliminate HBM Round-Trips and Wave Quantization Cliffs

Unfused normalization, rotary embedding, and quantization chains bounce identical activation tensors back and forth across HBM, while static data-parallel CTA-to-tile assignment loses up to 48% of GPU compute throughput whenever output tiles barely exceed an integer multiple of hardware compute units. Fusing memory-bound producer-consumer chains in SRAM registers and splitting fractional remainder work across persistent Stream-K workers saturate both HBM bandwidth and Tensor Cores smoothly across batch sizes.

## Motivation

Two distinct GPU utilization cliffs appear side by side in LLM serving profiles:

1. Bandwidth amplification on unfused non-GEMM chains: between two dense projections (such as residual addition plus `RMSNorm` and quantization, or QK normalization plus `RoPE` and paged KV scatter), executing $k = 4$ separate PyTorch or Triton kernels reads and writes the $M \times d$ activation tensor $k$ times from HBM plus pays $k - 1$ extra kernel launch gaps outside CUDA Graphs [4]. On decode and medium batches, those auxiliary kernels consume 20% to 35% of total step latency despite performing under 0.5% of total FLOPs.
2. Tail wave quantization on medium-M GEMMs and Split-KV attention: a GPU with $N_{\text{CU}}$ physical Streaming Multiprocessors or Compute Units (132 SMs on H100, 104 CUs on MetaX C500X, 78 SMs on H20) executes output tiles in discrete waves when each Cooperative Thread Array (CTA) processes one fixed `(B_M, B_N)` output tile over the full reduction dimension $K$ [3]. When a shape yields $N_{\text{tiles}} = 108$ tiles on $N_{\text{CU}} = 104$ CUs at 1 CTA/CU occupancy, Wave 1 finishes 104 tiles across 100% of the chip, and Wave 2 runs 4 tiles on 4 CUs while the remaining 100 CUs sit idle, nearly doubling GEMM wall-clock latency for a 3.8% shape growth [3].

## Applicability

Apply SRAM register fusion to every contiguous row-local operator chain (`ResidualAdd + RMSNorm + Dynamic Tile Scale + FP8/INT8 Cast`, `RoPE + Paged KV Scatter`, and online-softmax FlashAttention [1, 2]), and deploy persistent Stream-K work decomposition [3] on medium-M projections and Split-KV attention where $1 \le N_{\text{tiles}} / N_{\text{CU}} \le 4$:

```text
Elementwise / row-norm chain --> Single fused kernel: 1 HBM read -> register chain -> 1 HBM write
Attention softmax(Q K^T) V   --> Single-pass tiled online softmax (m_new, l_new rescaling in registers)
GEMM / Split-KV (N_tiles)    --> Persistent N_CU workers pull evenly divided (N_tiles * K_iters / N_CU)
                                 MAC units across tile boundaries + lightweight workspace fixup
```

Keep standard data-parallel tile scheduling once $N_{\text{tiles}} \ge 8 N_{\text{CU}}$ (large prefill batches where fractional tail waste is already under $1/9$ and skipping cross-CTA partial-sum fixup saves L2 write traffic [3]).

## Principles and Analysis

### HBM Byte-Movement Reduction and Online Softmax Associativity

An unfused sequence of $k$ row-local operators mapping tensor $X^{(0)} \in \mathbb{R}^{M \times d}$ of input element width $b_{\text{in}}$ bytes through intermediate width $b_{\text{mid}}$ to quantized output width $b_{\text{out}}$ (plus scale overhead $b_{\text{scale}} / G$ per element for group size $G$) transfers total HBM bytes:

$$
B_{\text{unfused}} = M d \left(b_{\text{in}} + 2 (k - 1) b_{\text{mid}} + b_{\text{out}} + \frac{b_{\text{scale}}}{G}\right), \qquad B_{\text{fused}} = M d \left(b_{\text{in}} + b_{\text{out}} + \frac{b_{\text{scale}}}{G}\right)
$$

For ResidualAdd (reading residual $R$ plus projection output $X$) followed by RMSNorm (writing updated BF16 residual $R'$ and quantized INT8/FP8 input $\hat{Y}$ with FP32 group-128 scales), unfused execution moves $13.03 \, M d$ bytes across three kernels whereas one fused kernel reads $R$ and $X$ once and writes $R'$ and $\hat{Y}$ once ($7.03 \, M d$ bytes), cutting HBM byte traffic by 46% [4].

Similarly, materializing an $s_q \times L_{\text{ctx}}$ attention score matrix $S = Q K^\top / \sqrt{d_h}$ in HBM transfers $4 s_q L_{\text{ctx}}$ BF16 bytes. Online normalizer rescaling [1, 2] streams key-value blocks $(K_j, V_j)$ of width $B_c$ in a single pass while maintaining running row maximum $m^{(j)}$, running partition sum $\ell^{(j)}$, and unnormalized output accumulator $\tilde{O}^{(j)}$ in registers:

$$
m^{(j)} = \max\!\left(m^{(j-1)}, \max_{\text{col}} S^{(j)}\right), \qquad \alpha^{(j)} = \exp\!\left(m^{(j-1)} - m^{(j)}\right)
$$

$$
\ell^{(j)} = \alpha^{(j)} \ell^{(j-1)} + \sum_{\text{col}} \exp\!\left(S^{(j)} - m^{(j)}\right), \qquad \tilde{O}^{(j)} = \mathrm{diag}\!\left(\alpha^{(j)}\right) \tilde{O}^{(j-1)} + \exp\!\left(S^{(j)} - m^{(j)}\right) V^{(j)}
$$

Dividing once at epilogue $O = \mathrm{diag}(\ell^{(J)})^{-1} \tilde{O}^{(J)}$ recovers the exact softmax attention output with zero intermediate $s_q \times L_{\text{ctx}}$ HBM reads or writes [1].

### Wave-Quantization Loss Versus Persistent Stream-K Partitioning

Consider a matrix multiplication producing $N_{\text{tiles}} = \lceil M / B_M \rceil \lceil N / B_N \rceil$ output tiles, each requiring $I_K = \lceil K / B_K \rceil$ inner K-loop iterations of unit duration $\tau_{\text{iter}}$, scheduled onto $P = N_{\text{CU}} \cdot \Omega$ concurrent CTA slots (where $\Omega \in \{1, 2, \dots\}$ is resident CTA occupancy per CU, bounded jointly by shared memory and vector registers). Standard data-parallel (DP) tile scheduling assigns whole output tiles to slots, completing in $\lceil N_{\text{tiles}} / P \rceil$ discrete waves [3]:

$$
T_{\text{DP}}(N_{\text{tiles}}, I_K, P) = \left\lceil \frac{N_{\text{tiles}}}{P} \right\rceil I_K \tau_{\text{iter}}, \qquad \eta_{\text{wave}} = \frac{N_{\text{tiles}}}{P \lceil N_{\text{tiles}} / P \rceil}
$$

Just above the first wave boundary ($N_{\text{tiles}} = P + 1$), wave utilization drops to $(P + 1) / (2 P) \approx 50.5\%$. Persistent Stream-K [3] launches $W_{\text{pers}} = N_{\text{CU}}$ persistent worker CTAs and linearizes the total $U_{\text{total}} = N_{\text{tiles}} \cdot I_K$ MAC iterations so worker $w \in \{0, \dots, W_{\text{pers}} - 1\}$ executes contiguous interval $[\lfloor w U_{\text{total}} / W_{\text{pers}} \rfloor, \lfloor (w + 1) U_{\text{total}} / W_{\text{pers}} \rfloor)$:

$$
T_{\text{Stream-K}}(N_{\text{tiles}}, I_K, W_{\text{pers}}) = \left\lceil \frac{N_{\text{tiles}} I_K}{W_{\text{pers}}} \right\rceil \tau_{\text{iter}} + c_{\text{split}} \, \tau_{\text{fixup}}
$$

Here $c_{\text{split}} \le 2$ is the maximum number of cross-CTA partial tiles any single worker reduces via L2 workspace semaphores ($\tau_{\text{fixup}}$). Whenever $\tau_{\text{fixup}} \ll I_K \tau_{\text{iter}}$, Stream-K eliminates sawtooth wave cliffs and tracks the linear compute roof [3].

## Method and Implementation

The companion directory packages the single-pass online-softmax verifier, fused `ResidualAdd + RMSNorm + INT8` byte model, and persistent Stream-K GEMM work partitioner in [fusion_and_stream_k.py](./layout-aware-operator-fusion-and-persistent-tile-scheduling/fusion_and_stream_k.py) alongside its sub-second falsification probe in [verify_probe.py](./layout-aware-operator-fusion-and-persistent-tile-scheduling/verify_probe.py). The core online-softmax loop and Stream-K work interval partitioner run in closed form [1, 3]:

```python
from __future__ import annotations

import numpy as np


def tiled_online_softmax_attention(
    query: np.ndarray,
    key: np.ndarray,
    value: np.ndarray,
    *,
    kv_block_size: int = 32,
) -> np.ndarray:
    """Compute exact scaled dot-product attention in one pass without an HBM score matrix."""
    s_q, d_head = query.shape
    scale = 1.0 / np.sqrt(float(d_head))
    row_max = np.full((s_q, 1), -np.inf, dtype=np.float64)
    row_sum = np.zeros((s_q, 1), dtype=np.float64)
    acc_out = np.zeros((s_q, value.shape[1]), dtype=np.float64)
    for start in range(0, key.shape[0], kv_block_size):
        end = min(start + kv_block_size, key.shape[0])
        scores = (query @ key[start:end].T) * scale
        new_max = np.maximum(row_max, np.max(scores, axis=1, keepdims=True))
        rescale = np.where(np.isfinite(new_max), np.exp(row_max - new_max), 0.0)
        probs = np.where(np.isfinite(new_max), np.exp(scores - new_max), 0.0)
        row_sum = rescale * row_sum + np.sum(probs, axis=1, keepdims=True)
        acc_out = rescale * acc_out + probs @ value[start:end]
        row_max = new_max
    return acc_out / np.maximum(row_sum, 1e-30)


def stream_k_worker_interval(
    worker_id: int,
    *,
    num_tiles: int,
    k_iters: int,
    num_cus: int,
) -> tuple[int, int]:
    """Return `[unit_start, unit_end)` MAC iteration bounds assigned to persistent `worker_id`."""
    total_units = num_tiles * k_iters
    return (worker_id * total_units) // num_cus, ((worker_id + 1) * total_units) // num_cus
```

Run the standalone falsification probe to confirm $<10^{-12}$ online-softmax parity, 46% fused HBM byte reduction, $>1.75\times$ Stream-K speedup on the 108-tile / 104-CU wave cliff, and exact-wave DP crossover at 208 tiles:

```bash
python3 knowledge/inference/kernel-design/layout-aware-operator-fusion-and-persistent-tile-scheduling/verify_probe.py
```

## Experimental Setup

FlashAttention-2 [1] benchmarked single-pass online-softmax warp and CTA partitioning [2] across 512 to 16K sequence lengths on NVIDIA A100 and H100 SXM5 GPUs. Stream-K [3] evaluated persistent MAC work decomposition across 2,300 GEMM shapes on A100 (108 SMs), lifting wave-cliff shapes from 52% up to over 91% of peak Tensor-Core throughput. Production serving frameworks such as SGLang [4] and FlashMLA [5] apply fused `rmsnorm + rope + quant` epilogues and persistent tile schedulers across Hopper, Blackwell, and 64-lane wavefront GPUs.

### Baseline Credibility and Conditional Premises

Two hardware sensitivities govern fusion and persistent-kernel gains. First, vertical fusion inside Triton or CUDA increases live vector registers and shared memory per CTA; if fusing an extra projection spills registers to local HBM stack memory or drops resident CTA occupancy across a 1-to-2 wave cliff (exceeding 32 KiB LDS on a 64 KiB CU), the fused kernel runs slower than two register-resident kernels. Always inspect compiled `ptxas` or `mcclang` register, spill, and shared-memory footprints directly. Second, deterministic floating-point reproducibility under Stream-K requires ordered workspace-semaphore accumulation rather than unordered `atomicAdd` races [3].

## Results and Boundaries

Matching kernel decomposition to memory versus wave bottlenecks removes both auxiliary HBM drag and discrete tile cliffs:

| Bottleneck Regime | Naive Unfused / Data-Parallel Schedule | Fused Epilogue / Persistent Stream-K | Net Throughput Impact |
| --- | --- | --- | --- |
| `Add + RMSNorm + (1, 128) INT8 Quant` [4] | 3 kernels, 13.03 B/elem HBM traffic | 1 kernel, 7.03 B/elem HBM traffic | -46% HBM bytes, -2 launches |
| $s_q \times L_{\text{kv}}$ attention ($L_{\text{kv}} = 32\text{K}$) [1] | Materializes $O(s_q L_{\text{kv}})$ HBM score matrix | Single-pass register $(m, \ell, \tilde{O})$ rescale | 0 intermediate HBM traffic |
| 108 GEMM tiles on 104 CUs ($I_K = 32$) [3] | 2 full waves (64 K-iter cycles, 52% util) | 33.2 K-iter cycles + 1 workspace fixup | +85% to +92% GEMM speedup |
| 208 GEMM tiles on 104 CUs ($I_K = 2$) | Exact 2 full waves (4.0 cycles, 100% util) | Extra cross-CTA fixup overhead ($\le 1.0\times$) | Keep plain DP schedule |

### Crossover Against `torch.compile` Automatic Inductor Fusion

PyTorch `torch.compile` (`TorchInductor`) automatically fuses pure pointwise chains such as gated activation products and cast epilogues, so hand-writing custom Triton or C++ kernels for simple pointwise ops yields zero net gain. Custom Triton or CUDA fusion pays off specifically when the chain crosses reduction, rotary-gather, paged-table scatter, or block-scale quantization boundaries (`RMSNorm + Dynamic Block FP8/INT8 Quant` [4] or `RoPE + Absorbed MLA Paged KV Scatter` [5]).

## Pitfalls and Troubleshooting

### Uninitialized `-inf - (-inf) -> NaN` in Masked Online Softmax

On causal or sliding-window attention where early query rows mask out an entire key tile (`scores == -inf` across all columns of block $j$), both the running row maximum and updated row maximum equal $-\infty$, causing `exp(row_max - new_max)` to evaluate to not-a-number and poison the output tensor. Guard every online-softmax rescaling step with `isfinite(new_max)` so masked rows emit zero scale until the first valid key arrives.

### Shared-Memory Double-Buffering Pushing Occupancy Below 1 Wave

Enabling 3-stage or 4-stage software pipelining (`num_stages=4` in Triton) multiplies shared-memory allocation proportionally; on 64-KiB LDS architectures, exceeding 32 KiB per CTA drops maximum occupancy from 2 CTAs/CU to 1 CTA/CU, and exceeding 64 KiB fails compilation outright. Alias temporary shared-memory slabs across non-overlapping intra-kernel phases to stay under the 2-CTA-per-CU LDS ceiling.

### Persistent Grid Deadlocks Under Cooperative Launch or CUDA Graph Capture

A persistent Stream-K kernel that spins on global memory barriers waiting for a sibling CTA hangs the GPU if `gridDim` exceeds concurrent resident capacity (`maxActiveBlocksPerMultiprocessor * num_SMs`), because non-resident CTAs never launch until resident CTAs exit [3]. Cap persistent worker count strictly at or below queried resident device capacity.

## Related Work

Milakov and Gimelshein [2] derived single-pass online softmax; Dao [1] fused full attention forward and backward passes with warp-specialized pipelining; and Osama et al. [3] generalized Split-K into fractional work-centric persistent Stream-K scheduling adopted in CUTLASS 3.x and FlashMLA [5].

Within `knowledge/inference/`, feed fused `(1, 128)` quantization epilogues directly into [outlier-rotation-and-hessian-aware-block-quantization](../quantization/outlier-rotation-and-hessian-aware-block-quantization.md), align Split-KV persistent tiles with absorbed latent layouts in [absorbed-mla-and-quantized-kv-layout-matching](../attention-state/absorbed-mla-and-quantized-kv-layout-matching.md), and capture fused kernel chains inside [workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md).

## References

- [1] Tri Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning," Proceedings of ICLR (2024), Sections 2-3. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
- [2] Maxim Milakov and Natalia Gimelshein, "Online normalizer calculation for softmax" (2018), Section 3 single-pass recurrence. [arXiv:1805.02867](https://arxiv.org/abs/1805.02867)
- [3] Muhammad Osama, Duane Merrill, Cris Cecka, Michael Garland, and John D. Owens, "Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU," Proceedings of ACM SIGPLAN PPoPP, pp. 429-431 (2023), Sections 3-5. [arXiv:2301.03598](https://arxiv.org/abs/2301.03598)
- [4] SGLang Per-Token Group FP8 Quantization and Fused Epilogue Kernels (`per_token_group_quant_fp8`). [sgl-project/sglang@75fada63 (fp8_kernel.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/kernels/ops/quantization/fp8_kernel.py)
- [5] DeepSeek-AI FlashMLA Fused Norm-RoPE-Cast Scatter and Persistent Tile Scheduler. [deepseek-ai/FlashMLA@98cea922 (fused_norm_rope_attn_rope_cast.py)](https://github.com/deepseek-ai/FlashMLA/blob/98cea922/flash_mla/fused_norm_rope_attn_rope_cast.py); [fmha_tile_scheduler.hpp](https://github.com/deepseek-ai/FlashMLA/blob/98cea922/csrc/cuda_kernels/sm100/prefill/dense/kernel/fmha_tile_scheduler.hpp)
