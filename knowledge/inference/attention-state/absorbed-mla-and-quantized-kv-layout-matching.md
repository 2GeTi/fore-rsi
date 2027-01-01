<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Matrix-Absorbed Multi-Head Latent Attention and Split-KV Layouts Slash Decode Bandwidth Without Hurting Prefill Compute

Decompressing Multi-head Latent Attention (MLA) keys and values during autoregressive decode expands a 576-element latent cache entry into $2 \times H \times d_h$ full per-head vectors, destroying MLA's memory-bandwidth advantage. Absorbing key and value up-projections ($W_{UK}$ and $W_{UV}$) into query and output projections during decode, gating fused value-expand quantization by L2 cache capacity, and switching back to unabsorbed multi-head projections during compute-bound prefill cut KV cache HBM reads by over 90% and lift arithmetic intensity onto the matrix-engine roof.

## Background and Motivation

On long-context autoregressive decoding, reading historical Key-Value (KV) caches across $L_{\text{ctx}}$ tokens dominates HBM bandwidth. Standard Grouped-Query Attention (GQA with $g = 8$ KV heads and head dimension $d_h = 128$) stores $2 \times 8 \times 128 = 2048$ elements per token per layer. DeepSeek-V2 [1] and DeepSeek-V3 [2] introduced Multi-head Latent Attention (MLA), compressing all $H = 128$ heads jointly into one low-rank latent vector $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c = 512$) plus one shared decoupled RoPE key $k_t^{R} \in \mathbb{R}^{d_r}$ ($d_r = 64$), totaling 576 elements per token (93.3% smaller than standard 128-head MHA and 71.9% smaller than 8-head GQA).

Three structural failure modes appear when engines deploy MLA without phase- and cache-aware routing:

- Materializing decompressed KV during decode: expanding $K_t = c_t^{KV} W_{UK}$ and $V_t = c_t^{KV} W_{UV}$ in HBM on every decode step inflates memory traffic right back to full 128-head MHA.
- Running absorbed MQA on fresh prefill: applying matrix absorption blindly during a 16,384-token fresh prefill expands each head's inner attention width from $d_{\text{nope}} + d_r = 192$ to $d_c + d_r = 576$, multiplying quadratic attention FLOPs by $3.4\times$ when prefill is already compute-bound.
- Thrashing L2 cache during post-attention value expansion: projecting absorbed context vectors through $W_{UV}$ into contiguous `[H_local, T, d_v]` buffers for fused transpose-quantization works cleanly at small decode token counts $T$, yet blows out 8 MiB L2 caches and regresses TTFT by ~60 ms if left ungated on multi-thousand-token prefill buckets.

## Applicability

Use dual-path MLA execution, routing large fresh prefill chunks to unabsorbed 192-dim MHA and routing decode plus $s_q$-token speculative verification to matrix-absorbed 576-dim Multi-Query Attention (`g_kv = 1` shared latent head across $H_{\text{local}}$ query heads) with L2-gated value expansion [3, 4]:

```text
Paged KV cache: 1 shared latent head [num_pages, page_size, 1, d_c + d_r = 576] (BF16 or FP8 + scale)
  |-- Prefill (s_q >= s_q*, fresh) ----> decompress c_KV @ W_UK, W_UV -> FlashAttention (d_qk=192, d_v=128)
  +-> Decode / Verify (s_q in 1..32) --> absorb q_nope @ W_UK^T -> FlashMLA Split-KV MQA (H_local vs 1 latent)
                                         --> attn_out @ W_UV (L2-gated quant if T <= T_max) -> o_proj
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: bilinear associativity of $W_{UK}$ and $W_{UV}$ absorption [1, 2], dual-path routing across the $s_q^\star$ quadratic-FLOP crossover, single-pool `[d_c + d_r]` contiguous latent-plus-RoPE paging, data-parallel attention (`DP-Attention`) eliminating $R_{\text{TP}}\times$ redundant reads of unsharded latent caches [4], and L2-bounded value-expand quantization hold across CUDA, ROCm, and MACA accelerators as well as SGLang, vLLM, and TensorRT-LLM.
- Tier 2 recalibrated parameters: calibrate the query-length crossover $s_q^\star(d_c, d_{\text{nope}}, d_v, I_{\text{ridge}})$ (170.7 tokens in asymptotic FLOPs, or 64 to 171 tokens under local Roofline ridge $I_{\text{ridge}}$), compute-unit count $N_{\text{CU}}$ governing Split-KV wave partitions, L2 cache size $C_{\text{L2}}$ setting the safe fused value-expand token ceiling $T_{\max} = \lfloor 0.5 \, C_{\text{L2}} / (2 H_{\text{local}} d_v) \rfloor$ (128 tokens on an 8 MiB L2 versus 800 tokens on a 50 MiB L2 at $H_{\text{local}} = 64, d_v = 256$), and cached-prefix ratio $L_{\text{prefix}} / s_q > 6$ for hybrid multi-turn RAG chunks.
- Tier 3 kernel and dtype specifics: partition non-power-of-two `576 = 9 * 64` inner loops into eight 64-wide latent MMA tiles plus one 64-wide RoPE tile with 512-wide value accumulators [3, 5], keep the 64-dim rotary `k_pe` slice in BF16 or fine-grained per-token scales when quantizing KV caches to FP8, and pre-allocate graph-resident Split-KV tile metadata slabs.

## Principles and Analysis

### Associative Matrix Absorption Turning 128-Head MHA Into 128:1 MQA

For head $i \in \{1, \dots, H\}$, let $q_{t, i}^{C} \in \mathbb{R}^{d_{\text{nope}}}$ ($d_{\text{nope}} = 128$) denote the non-positional query slice and $q_{t, i}^{R} \in \mathbb{R}^{d_r}$ ($d_r = 64$) denote the RoPE positional query slice. Per-head up-projection matrices $W_{UK}^{(i)} \in \mathbb{R}^{d_c \times d_{\text{nope}}}$ and $W_{UV}^{(i)} \in \mathbb{R}^{d_c \times d_v}$ ($d_v = 128$ or $256$) reconstruct past token $s$'s key and value from the cached latent vector $c_s^{KV} \in \mathbb{R}^{d_c}$ [1]:

$$
k_{s, i}^{C} = c_s^{KV} W_{UK}^{(i)}, \qquad v_{s, i} = c_s^{KV} W_{UV}^{(i)}
$$

By matrix-multiplication associativity, evaluate the non-positional score dot product without expanding $c_s^{KV}$ across $H$ heads:

$$
q_{t, i}^{C} \big(k_{s, i}^{C}\big)^\top = q_{t, i}^{C} \Big(c_s^{KV} W_{UK}^{(i)}\Big)^\top = \underbrace{\Big(q_{t, i}^{C} \big(W_{UK}^{(i)}\big)^\top\Big)}_{q_{t, i}^{\text{abs}} \in \mathbb{R}^{d_c}} \big(c_s^{KV}\big)^\top
$$

Concatenating $q_{t, i}^{\text{abs}}$ with $q_{t, i}^{R}$ yields $\tilde{q}_{t, i} = [q_{t, i}^{\text{abs}},\, q_{t, i}^{R}] \in \mathbb{R}^{d_c + d_r}$, which attends directly against the single shared cached vector $\tilde{k}_s = [c_s^{KV},\, k_s^{R}] \in \mathbb{R}^{d_c + d_r}$ across all $H_{\text{local}}$ local query heads simultaneously. Factoring $W_{UV}^{(i)}$ outside the softmax-weighted sum over context positions $s \le t$ gives:

$$
o_{t, i} = \sum_{s=1}^t A_{t, s}^{(i)} \big(c_s^{KV} W_{UV}^{(i)}\big) = \underbrace{\left(\sum_{s=1}^t A_{t, s}^{(i)} c_s^{KV}\right)}_{u_{t, i} \in \mathbb{R}^{d_c}} W_{UV}^{(i)}
$$

With $b_{\text{KV}}$ bytes per cached KV element ($2$ for BF16, $1$ for FP8) and $H_{\text{local}}$ local heads per rank, every cached vector $\tilde{k}_s \in \mathbb{R}^{576}$ streamed from HBM multiplies against $H_{\text{local}} \cdot s_q$ queries in shared memory:

$$
I_{\text{attn}}(H_{\text{local}}, s_q) = \frac{H_{\text{local}} \cdot s_q \cdot (4 d_c + 2 d_r)}{(d_c + d_r) \cdot b_{\text{KV}}} \approx \frac{3.78 \, H_{\text{local}} \, s_q}{b_{\text{KV}}} \text{ FLOP/byte}
$$

For BF16 KV ($b_{\text{KV}} = 2$) under DP-Attention ($H_{\text{local}} = 128$, $s_q = 1$), $I_{\text{attn}} \approx 242$ FLOP/byte sits on the matrix-engine compute roof compared to 1.9 FLOP/byte for standard MHA. Even under TP=8 ($H_{\text{local}} = 16$), 5-draft speculative verification ($s_q = 6$) lifts $I_{\text{attn}}$ from 30.2 to 181.3 FLOP/byte [3].

### Exact FLOP Crossover and L2-Bounded Value-Expand Quantization

For $s_q$ query tokens attending to context length $L_{\text{ctx}} \ge s_q$ across $H$ heads, total projection-plus-attention FLOPs compare as:

- Absorbed path: $\mathrm{FLOPs}_{\text{abs}}(s_q, L_{\text{ctx}}) = 2 s_q H d_c (d_{\text{nope}} + d_v) + 2 s_q L_{\text{ctx}} H (2 d_c + d_r)$.
- Unabsorbed path: $\mathrm{FLOPs}_{\text{unabs}}(s_q, L_{\text{ctx}}) = 2 L_{\text{ctx}} H d_c (d_{\text{nope}} + d_v) + 2 s_q L_{\text{ctx}} H (d_{\text{nope}} + d_r + d_v)$.

On fresh prefill ($L_{\text{ctx}} = s_q = L$), up-projection FLOPs match identically while unabsorbed quadratic attention executes $3.4\times$ fewer FLOPs ($640 H L^2$ versus $2176 H L^2$ at $d_c = 512, d_{\text{nope}} = d_v = 128, d_r = 64$). Solving $\mathrm{FLOPs}_{\text{abs}} < \mathrm{FLOPs}_{\text{unabs}}$ for $s_q \ll L_{\text{ctx}}$ gives the asymptotic crossover:

$$
s_q^\star = \frac{d_c (d_{\text{nope}} + d_v)}{(2 d_c - d_{\text{nope}} - d_v) + \frac{d_c (d_{\text{nope}} + d_v)}{L_{\text{ctx}}}} \xrightarrow{L_{\text{ctx}} \gg d_c} 170.7 \text{ query tokens}
$$

Downstream of absorbed attention, batched value expansion $u_{:, i} W_{UV}^{(i)}$ produces a head-major tensor of shape $[H_{\text{local}}, T, d_v]$ across $T = B \cdot s_q$ batch tokens before transposing into $[T, H_{\text{local}} d_v]$ and quantizing for `o_proj`. Its BF16 working set is $W_{\text{BMM}}(T) = 2 \, H_{\text{local}} \, T \, d_v$ bytes. Enforcing the L2 residency gate $0 < T \le T_{\max}(C_{\text{L2}}) = \lfloor 0.5 \, C_{\text{L2}} / (2 H_{\text{local}} d_v) \rfloor$ keeps decode and verification tokens hot in L2 while preventing large prefill chunks (such as $T = 2304$ tokens occupying 72 MiB at $H_{\text{local}} = 64, d_v = 256$) from evicting L2 cache lines.

## Method and Implementation

Upstream module coordinates are recorded in [code_refs.md](./absorbed-mla-and-quantized-kv-layout-matching/code_refs.md). The companion directory packages the absorbed versus unabsorbed forward verifier, Roofline router, L2 value-expand residency gate, and Split-KV wave planner in [absorbed_mla.py](./absorbed-mla-and-quantized-kv-layout-matching/absorbed_mla.py) alongside its sub-second falsification probe in [verify_probe.py](./absorbed-mla-and-quantized-kv-layout-matching/verify_probe.py):

```python
from __future__ import annotations

import numpy as np


def absorbed_mla_forward(
    q_nope: np.ndarray,
    q_pe: np.ndarray,
    kv_latent: np.ndarray,
    k_pe: np.ndarray,
    w_uk: np.ndarray,
    w_uv: np.ndarray,
    *,
    softmax_scale: float,
) -> np.ndarray:
    """Execute matrix-absorbed MLA (`[s_q, H, d_v]`) reading compressed `kv_latent` once."""
    q_abs = np.einsum("shd,hcd->shc", q_nope, w_uk)
    scores = (
        np.einsum("shc,lc->shl", q_abs, kv_latent) + np.einsum("shr,lr->shl", q_pe, k_pe)
    ) * softmax_scale
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    latent_ctx = np.einsum("shl,lc->shc", probs, kv_latent)
    return np.einsum("shc,hcv->shv", latent_ctx, w_uv)


def max_l2_safe_value_expand_tokens(
    *,
    local_heads: int = 64,
    v_head_dim: int = 256,
    l2_cache_bytes: int = 8 * 1024 * 1024,
    l2_working_set_fraction: float = 0.5,
) -> int:
    """Return max token rows `T_max` keeping `[H_local, T, d_v]` BF16 value expansion in L2."""
    bytes_per_token = 2 * local_heads * v_head_dim
    return max(1, int((l2_cache_bytes * l2_working_set_fraction) // bytes_per_token))
```

Run the standalone falsification probe to verify machine-precision parity (`< 1e-12`), $>10\times$ absorbed decode speedup at 16K context, fresh-prefill crossover inversion at $s_q = L_{\text{ctx}} = 8192$, 8 MiB versus 50 MiB L2 value-expand gating, and $>90\%$ Split-KV wave efficiency across 104-CU and 132-SM accelerators:

```bash
python3 -B knowledge/inference/attention-state/absorbed-mla-and-quantized-kv-layout-matching/verify_probe.py
```

## Experimental Setup

Associative MLA matrix absorption was introduced in DeepSeek-V2 [1] and DeepSeek-V3 [2]. Hopper Tensor-Core absorbed 576-dim MQA decode kernels in FlashMLA [3] were benchmarked on H800 SXM5 GPUs (132 SMs, 50 MiB L2 cache, 3.35 TB/s HBM3), reaching up to 3,000 GB/s effective HBM bandwidth and 580 to 660 TFLOPS BF16 across $s_q \in [1, 6]$, integrated with dynamic prefill/decode dispatch in SGLang [4] and FlashInfer [5]. Cross-architecture L2 value-expand gating ($T_{\max} = 128$ on 8 MiB L2) and 16-call-per-cycle absorbed speculative verification ($s_q = 6$) were additionally measured on a 24-GPU $3 \times 8$ disaggregated 1P2D cluster (one 8-GPU CP8 prefill node and two 8-GPU DP16/EP16 decode nodes of 64 GiB 104-CU 64-lane-wavefront GPUs with 8 MiB L2 cache and four 200 Gbps RoCEv2 NICs per node) serving a W8A8 hybrid MLA-plus-recurrent MoE model on 30-problem GSM8K and 1,792 single-turn 3,072-input / 1,024-output requests.

## Results and Boundaries

Routing decode and $s_q \le 32$ speculative verification through absorbed FlashMLA with L2-gated value expansion while keeping fresh prefill chunks unabsorbed optimizes memory capacity, L2 residency, and matrix-engine utilization:

| Execution Mode ($H = 128$, $L_{\text{ctx}} = 16\,384$) | KV Cache Footprint / Token | Attention Arithmetic Intensity | Verified Throughput / Latency Effect | Active Bottleneck |
| --- | --- | --- | --- | --- |
| Standard 128-head MHA | 65,536 B (BF16) | 1.9 FLOP/B ($s_q=1$) | $1.00\times$ (OOMs early) | HBM capacity & bandwidth |
| Unabsorbed MLA during decode | 1,152 B stored, 65,536 B materialized | 1.9 FLOP/B | $0.85\times$ (decompression tax) | HBM write/read thrash |
| Absorbed FlashMLA [3] (TP=8, $s_q=1$) | 1,152 B (or 608 B FP8) | 30.2 FLOP/B | $6.5\times\text{ to }9.0\times$ faster | HBM bandwidth |
| Absorbed FlashMLA [3] (DP or TP=8, $s_q=6$ MTP) | 1,152 B (or 608 B FP8) | 181 to 242 FLOP/B | $>10\times$ per verified token | Matrix-engine compute roof |
| Fused `[H, T, d_v]` value-expand quant ($C_{\text{L2}} = 8\text{ MiB}$) | Ungated prefill thrash (+59.9 ms TTFT) | Gated at $0 < T \le 128$ (4 MiB) | Decode stays L2-hot; c=64 mean TTFT 1,385.62 ms | On-chip L2 capacity |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: route fresh prefill ($s_q \ge s_q^\star$) to unabsorbed MHA and decode/speculative verification ($s_q \le 32$) to absorbed MQA, while running absorbed cross-attention on multi-turn RAG chunks whenever $L_{\text{prefix}} / s_q > 6$ [4].
- Tier 2 hardware recalibration: scale $T_{\max} = \lfloor 0.5 \, C_{\text{L2}} / (2 H_{\text{local}} d_v) \rfloor$ proportionally to L2 cache size (`128` rows at 8 MiB versus `800` rows at 50 MiB), and choose Split-KV factors keeping total CTAs close to an integer wave multiple of $N_{\text{CU}}$.
- Tier 3 layout and dtype constraints: pack the 512-dim latent vector and 64-dim RoPE vector contiguously into a single 576-wide paged buffer ($B_{\text{page}} = 64$). Keep rotary `k_pe` channels unquantized or fine-grained scaled under FP8 KV caching, and pair pooled sparse-MLA (`KPool`) indexing and physical slot-0 guards with [pooled-sparse-mla-speculative-grouping-and-slot-zero-guards](../attention-state/pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md).

## Pitfalls and Troubleshooting

### Pre-Computing Merged `[H, d_nope, d_c]` Weights Without Accounting for HBM Weight Overhead

Materializing $W_{Q,\text{abs}} = W_{UQ} W_{UK}^\top$ offline saves the runtime batched `bmm(q_nope, W_UK^T)` at $s_q = 1$, unless $W_{UQ}$ comes from a low-rank query bottleneck $c_t^Q W_{UQ}$ ($d_{cq} = 1536$) [1, 2]. Merging $W_{UQ}$ and $W_{UK}^\top$ across $H = 128$ heads expands weight storage from 67 MiB/layer to 201 MiB/layer, adding roughly 8 GiB across 61 layers. Evaluate $(c_t^Q W_{UQ}^{(i)}) (W_{UK}^{(i)})^\top$ sequentially in two compact batched GEMMs so zero extra weight memory is allocated.

### Leaving Fused `[H, T, d_v]` Value-Expand Quantization Ungated Across Prefill Buckets

Applying a decode-tuned fused value-expand transpose-quantization kernel unconditionally to prefill chunks ($T = 2304$ tokens per rank) creates a 72 MiB head-strided working set that overflows 8 MiB L2 caches and degrades TTFT by ~60 ms. Gate the fused path strictly on $0 < T \le T_{\max}(C_{\text{L2}})$.

### Odd Matrix-Engine Head-Dimension Padding (`576 = 512 + 64`) and Host Split-KV Rebuilds

Padding $576 = 9 \times 64$ up to 1024 in naive power-of-two Triton kernels wastes 43.75% of register and shared-memory capacity, while calling host-synchronized `get_mla_metadata` outside device graphs adds 80 to 250 $\mu$s per step. Split MMA loops into eight 64-wide latent tiles plus one 64-wide RoPE tile with 512-wide value accumulators [3], and compute or cache Split-KV schedules inside device graph pools [4].

### Using `TP-Attention` Instead of `DP-Attention` on Unsharded MLA Caches

Unlike GQA where TP=8 shards KV cache memory across 8 GPUs, MLA already compresses each token's KV entry to 1,152 bytes, so TP=8 forces all 8 GPUs to stream identical 1,152-byte latent caches redundantly. Enable DP-Attention (`--enable-dp-attention` in SGLang [4]) to run full query heads per DP rank on disjoint batches before entering EP MoE dispatch.

## Related Work

Multi-Query Attention and Grouped-Query Attention reduced KV footprints by sharing full-rank KV heads; DeepSeek-V2 [1] and DeepSeek-V3 [2] achieved higher quality per KV byte via joint low-rank latent compression with decoupled RoPE; and FlashMLA [3] and FlashInfer [5] delivered split-KV MQA kernels for 576-dim absorbed decode.

Within `knowledge/inference/`, extend absorbed MLA to pooled sparse indexing (`KPool`), $s_q$ target-verify grouping, static length-decoupled schedules, and slot-0 write guards in [pooled-sparse-mla-speculative-grouping-and-slot-zero-guards](../attention-state/pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md), pair with hybrid recurrent layers in [chunked-linear-attention-and-hybrid-prefix-checkpoints](../attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md), combine $s_q = 1 + K$ verification with [device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md), and feed DP-Attention directly into EP expert overlap via [shape-routed-collectives-and-moe-dispatch-overlap](../parallelism-communication/shape-routed-collectives-and-moe-dispatch-overlap.md).

## References

- [1] DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model" (2024), Section 2.1 Multi-Head Latent Attention. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- [2] DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024), Section 2.1 MLA and Multi-Token Prediction architecture. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- [3] DeepSeek-AI FlashMLA Kernel Repository (`get_mla_metadata` and `flash_mla_with_kvcache`). [deepseek-ai/FlashMLA@98cea922 (flash_mla_interface.py)](https://github.com/deepseek-ai/FlashMLA/blob/98cea922/flash_mla/flash_mla_interface.py)
- [4] SGLang FlashMLA and DP-Attention Execution Backend (`FlashMLABackend`). [sgl-project/sglang@75fada63 (flashmla_backend.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/layers/attention/flashmla_backend.py)
- [5] FlashInfer Paged MLA Decode and Append Kernels (`flashinfer/mla.py`). [flashinfer-ai/flashinfer@7a651a1f](https://github.com/flashinfer-ai/flashinfer/tree/7a651a1f)
