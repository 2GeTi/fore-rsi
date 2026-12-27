<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Matrix-Absorbed Multi-Head Latent Attention and Split-KV Layouts Slash Decode Bandwidth Without Hurting Prefill Compute

Decompressing Multi-head Latent Attention (MLA) keys and values during autoregressive decode expands a 576-element latent cache entry into $2 \times H \times d_h$ full per-head vectors, destroying MLA's memory-bandwidth advantage. Absorbing key and value up-projections ($W_{UK}$ and $W_{UV}$) into the query and output projections during decode, while switching back to unabsorbed multi-head projections during compute-bound prefill, cuts KV cache HBM reads by over 90% and lifts arithmetic intensity onto the Tensor-Core roof.

## Motivation

On long-context autoregressive decoding, reading past Key-Value (KV) caches across $L_{\text{ctx}}$ tokens dominates HBM bandwidth. Standard Grouped-Query Attention (GQA with $g = 8$ KV heads and head dimension $d_h = 128$) stores $2 \times 8 \times 128 = 2048$ elements per token per layer. DeepSeek-V2 [1] and DeepSeek-V3 [2] introduced Multi-head Latent Attention (MLA), compressing all $H = 128$ heads jointly into one low-rank latent vector $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c = 512$) plus one shared decoupled RoPE key $k_t^{R} \in \mathbb{R}^{d_r}$ ($d_r = 64$), totaling 576 elements per token (93.3% smaller than standard 128-head MHA and 71.9% smaller than 8-head GQA).

However, a naive engine that materializes full per-head keys $K_t = c_t^{KV} W_{UK}$ and values $V_t = c_t^{KV} W_{UV}$ inside HBM on every decode step inflates memory traffic right back to full 128-head MHA. Conversely, applying matrix absorption blindly during a 16,384-token fresh prefill expands each head's inner attention width from $d_{\text{nope}} + d_r = 192$ up to $d_c + d_r = 576$, multiplying quadratic attention FLOPs by $3.4\times$ when prefill is already Tensor-Core compute-bound.

## Applicability

Use dual-path MLA execution, routing large prefill chunks to unabsorbed 192-dim MHA and routing decode plus $s_q$-token speculative verification to matrix-absorbed 576-dim Multi-Query Attention (`g_kv = 1` shared latent head across $H_{\text{local}}$ query heads) [3, 4]:

```text
Paged KV cache: 1 shared latent head [num_pages, page_size, d_c + d_r = 576] (BF16 or FP8 + scale)
  +-- Prefill (s_q >= 171, fresh) -----> decompress c_KV @ W_UK, W_UV -> FlashAttention (d_qk=192, d_v=128)
  +-> Decode / Verify (s_q in 1..32) --> absorb q_nope @ W_UK^T -> FlashMLA MQA (H_local queries vs 1 latent)
                                         --> attn_out @ W_UV -> o_proj
```

Pair absorbed decode with FlashMLA split-KV tile scheduling [3] so all $H_{\text{local}}$ query heads share a single on-chip SRAM load of each 576-wide KV cache page.

## Principles and Analysis

### Associative Matrix Absorption Turning 128-Head MHA Into 128:1 MQA

For head $i \in \{1, \dots, H\}$, let $q_{t, i}^{C} \in \mathbb{R}^{d_{\text{nope}}}$ ($d_{\text{nope}} = 128$) denote the non-positional query slice and let $q_{t, i}^{R} \in \mathbb{R}^{d_r}$ ($d_r = 64$) denote the RoPE positional query slice. Per-head up-projection matrices $W_{UK}^{(i)} \in \mathbb{R}^{d_c \times d_{\text{nope}}}$ and $W_{UV}^{(i)} \in \mathbb{R}^{d_c \times d_v}$ ($d_v = 128$) reconstruct past token $s$'s key and value from the cached latent vector $c_s^{KV} \in \mathbb{R}^{d_c}$ [1]:

$$
k_{s, i}^{C} = c_s^{KV} W_{UK}^{(i)}, \qquad v_{s, i} = c_s^{KV} W_{UV}^{(i)}
$$

By matrix-multiplication associativity, rewrite the non-positional logit dot product without expanding $c_s^{KV}$ across $H$ heads:

$$
q_{t, i}^{C} \big(k_{s, i}^{C}\big)^\top = q_{t, i}^{C} \Big(c_s^{KV} W_{UK}^{(i)}\Big)^\top = \underbrace{\Big(q_{t, i}^{C} \big(W_{UK}^{(i)}\big)^\top\Big)}_{q_{t, i}^{\text{abs}} \in \mathbb{R}^{d_c}} \big(c_s^{KV}\big)^\top
$$

Concatenating the absorbed query $q_{t, i}^{\text{abs}}$ with the RoPE query $q_{t, i}^{R}$ forms $\tilde{q}_{t, i} = [q_{t, i}^{\text{abs}},\, q_{t, i}^{R}] \in \mathbb{R}^{d_c + d_r}$, which attends directly against the single shared cached vector $\tilde{k}_s = [c_s^{KV},\, k_s^{R}] \in \mathbb{R}^{d_c + d_r}$ across all $H_{\text{local}}$ local query heads simultaneously. Likewise, on the value aggregation output with attention weights $A_{t, s}^{(i)}$, factor $W_{UV}^{(i)}$ outside the sum over context positions $s \le t$:

$$
o_{t, i} = \sum_{s=1}^t A_{t, s}^{(i)} \big(c_s^{KV} W_{UV}^{(i)}\big) = \underbrace{\left(\sum_{s=1}^t A_{t, s}^{(i)} c_s^{KV}\right)}_{u_{t, i} \in \mathbb{R}^{d_c}} W_{UV}^{(i)}
$$

Let $b_{\text{KV}}$ denote bytes per cached KV element ($b_{\text{KV}} = 2$ for BF16, $1$ for FP8). During decode or $s_q$-token speculative verification with $H_{\text{local}}$ local heads per rank (128 under DP-Attention, 16 under TP=8), every cached vector $\tilde{k}_s \in \mathbb{R}^{576}$ streamed from HBM multiplies against $H_{\text{local}} \cdot s_q$ queries in shared memory (4 FLOPs per latent coordinate across score and value contractions over $d_c = 512$, plus 2 FLOPs per RoPE coordinate over $d_r = 64$). The attention kernel's operational arithmetic intensity $I_{\text{attn}}$ is:

$$
I_{\text{attn}}(H_{\text{local}}, s_q) = \frac{H_{\text{local}} \cdot s_q \cdot (4 d_c + 2 d_r)}{(d_c + d_r) \cdot b_{\text{KV}}} \approx \frac{3.78 \, H_{\text{local}} \, s_q}{b_{\text{KV}}} \text{ FLOP/byte}
$$

For BF16 KV ($b_{\text{KV}} = 2$) under DP-Attention ($H_{\text{local}} = 128$, $s_q = 1$), $I_{\text{attn}} \approx 242$ FLOP/byte, sitting directly on the Tensor-Core compute roof compared to 1.9 FLOP/byte for standard MHA. Even under TP=8 ($H_{\text{local}} = 16$), 5-draft speculative verification ($s_q = 6$) lifts $I_{\text{attn}}$ from 30.2 up to 181.3 FLOP/byte [3].

### Exact FLOP and Bandwidth Crossover Between Absorbed and Unabsorbed Paths

For $s_q$ query tokens attending to total context length $L_{\text{ctx}} \ge s_q$ across $H$ heads, compare total projection plus attention FLOPs across both execution paths:

- Absorbed path (projects $q_{t,i}^C (W_{UK}^{(i)})^\top$ and $u_{t,i} W_{UV}^{(i)}$ on the $s_q$ queries only, reading the single compressed cache of length $L_{\text{ctx}}$):
  $$\mathrm{FLOPs}_{\text{abs}}(s_q, L_{\text{ctx}}) = 2 s_q H d_c (d_{\text{nope}} + d_v) + 2 s_q L_{\text{ctx}} H (2 d_c + d_r)$$
- Unabsorbed path (projects cached latents across all $L_{\text{ctx}}$ keys and values into $(d_{\text{nope}}, d_v)$, then runs compact attention):
  $$\mathrm{FLOPs}_{\text{unabs}}(s_q, L_{\text{ctx}}) = 2 L_{\text{ctx}} H d_c (d_{\text{nope}} + d_v) + 2 s_q L_{\text{ctx}} H (d_{\text{nope}} + d_r + d_v)$$

On a fresh prefill with zero prior prefix ($L_{\text{ctx}} = s_q = L$), the up-projection terms $2 L H d_c (d_{\text{nope}} + d_v)$ match identically on both paths, whereas the quadratic attention core requires $2(2 d_c + d_r) H L^2 = 2176\, H L^2$ FLOPs absorbed versus $2(d_{\text{nope}} + d_r + d_v) H L^2 = 640\, H L^2$ FLOPs unabsorbed. Unabsorbed attention therefore executes $3.4\times$ fewer quadratic FLOPs on every fresh prefill.

Conversely, during decode or prefix-cached verification ($s_q \ll L_{\text{ctx}}$), unabsorbed decompression pays $2 L_{\text{ctx}} H d_c (d_{\text{nope}} + d_v)$ FLOPs and materializes $2 L_{\text{ctx}} H (d_{\text{nope}} + d_v)$ intermediate HBM elements across the entire context. Solving $\mathrm{FLOPs}_{\text{abs}}(s_q, L_{\text{ctx}}) < \mathrm{FLOPs}_{\text{unabs}}(s_q, L_{\text{ctx}})$ yields the query-length crossover:

$$
s_q < \frac{d_c (d_{\text{nope}} + d_v)}{(2 d_c - d_{\text{nope}} - d_v) + \frac{d_c (d_{\text{nope}} + d_v)}{L_{\text{ctx}}}} \xrightarrow{L_{\text{ctx}} \gg d_c} \frac{512 \times 256}{768} \approx 170.7 \text{ query tokens}
$$

This $s_q \approx 171$ threshold explains why SGLang's FlashMLA backend [4] routes decode and speculative verification ($s_q \in [1, 32]$) to absorbed FlashMLA [3] while routing fresh prefill chunks ($s_q \ge 256$) to unabsorbed FlashAttention.

## Method and Implementation

The companion directory packages the complete absorbed versus unabsorbed forward verifier, Roofline router, and Split-KV wave balancer in [absorbed_mla.py](./absorbed-mla-and-quantized-kv-layout-matching/absorbed_mla.py) alongside its sub-second falsification probe in [verify_probe.py](./absorbed-mla-and-quantized-kv-layout-matching/verify_probe.py). The core absorbed forward pass and Roofline path selector account for compressed KV reads, $W_{UK}$ and $W_{UV}$ weight reads, and unabsorbed KV materialization traffic:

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


def mla_roofline_times_ms(
    *,
    s_q: int,
    l_kv: int,
    batch_seqs: int,
    local_heads: int,
    peak_flops_s: float = 300e12,
    hbm_bw_s: float = 3.0e12,
) -> tuple[float, float]:
    """Return `(absorbed_ms, unabsorbed_ms)` including compressed KV, weights, and KV writeback."""
    dc, dr, dn, dv = 512.0, 64.0, 128.0, 128.0
    bs, sq, lkv, h = float(batch_seqs), float(s_q), float(l_kv), float(local_heads)
    kv_bytes = bs * lkv * (dc + dr) * 2.0
    weight_bytes = h * dc * (dn + dv) * 2.0
    flops_abs = bs * (2.0 * sq * h * dc * (dn + dv) + 2.0 * sq * lkv * h * (2.0 * dc + dr))
    bytes_abs = kv_bytes + weight_bytes
    flops_unabs = bs * (2.0 * lkv * h * dc * (dn + dv) + 2.0 * sq * lkv * h * (dn + dr + dv))
    bytes_unabs = kv_bytes + weight_bytes + 2.0 * bs * lkv * h * (dn + dv) * 2.0
    return (
        max(flops_abs / peak_flops_s, bytes_abs / hbm_bw_s) * 1e3,
        max(flops_unabs / peak_flops_s, bytes_unabs / hbm_bw_s) * 1e3,
    )
```

Run the standalone falsification probe to verify machine-precision parity (`<1e-12`), $>10\times$ absorbed decode speedup at 16K context, fresh-prefill crossover inversion at $s_q = L_{\text{ctx}} = 8192$, and $>90\%$ Split-KV wave efficiency on 104-CU accelerators:

```bash
python3 knowledge/inference/attention-state/absorbed-mla-and-quantized-kv-layout-matching/verify_probe.py
```

## Experimental Setup

DeepSeek-V2 [1] and DeepSeek-V3 [2] introduced MLA and associative matrix absorption. The FlashMLA repository [3] released the Hopper Tensor-Core absorbed 576-dim MQA decode kernel reaching up to 3,000 GB/s HBM bandwidth and 580 to 660 TFLOPS BF16 on H800 across 1 to 6 query tokens, while SGLang [4] and FlashInfer [5] dispatch prefill versus absorbed decode paths dynamically.

### Baseline Credibility and Conditional Premises

Two hardware-layout constraints determine whether FlashMLA hits its theoretical Roofline. First, the cached latent vector $c_t^{KV}$ (512 elements) and decoupled RoPE key $k_t^{R}$ (64 elements) must reside contiguously inside the same 576-wide paged buffer (`[num_pages, page_size, 1, 576]` with 64-token pages), written in one fused scatter kernel after normalization and rotary embedding [3]. Storing latent vectors and RoPE keys in two separate pools doubles page-table gathers and drops bandwidth utilization by 20% to 35%. Second, quantizing the 576-wide cache to FP8 (`e4m3`) must keep the 64-dim RoPE slice `k_pe` in BF16 or under fine-grained per-token/per-tile scaling because high-frequency rotary channels suffer phase-angle drift under coarse static per-tensor FP8 scaling.

## Results and Boundaries

Routing decode and $s_q \le 32$ speculative verification through absorbed FlashMLA while keeping large fresh prefill chunks unabsorbed optimizes both memory capacity and Tensor-Core utilization:

| Execution Mode ($H = 128$, $L_{\text{ctx}} = 16\,384$) | KV Cache Footprint / Token | Attention Arithmetic Intensity | Relative Decode Speed | Active Bottleneck |
| --- | --- | --- | --- | --- |
| Standard 128-head MHA | 65,536 B (BF16) | 1.9 FLOP/B ($s_q=1$) | $1.00\times$ (OOMs early) | HBM capacity & bandwidth |
| Unabsorbed MLA during decode | 1,152 B stored, 65,536 B materialized | 1.9 FLOP/B | $0.85\times$ (decompression tax) | HBM write/read thrash |
| Absorbed FlashMLA [3] (TP=8, $s_q=1$) | 1,152 B (or 608 B FP8) | 30.2 FLOP/B | $6.5\times\text{ to }9.0\times$ faster | HBM bandwidth |
| Absorbed FlashMLA [3] (DP or TP=8, $s_q=6$ MTP) | 1,152 B (or 608 B FP8) | 181 to 242 FLOP/B | $>10\times$ per verified token | Tensor-Core compute roof |

### Prefix-Cached Chunked Prefill (`RAG` / Multi-Turn) Crossover

Consider a multi-turn request with $L_{\text{prefix}} = 32\,768$ cached prefix tokens and $s_q = 512$ new user tokens. Unlike fresh prefill ($L_{\text{prefix}} = 0$), decompressing 32,768 cached latents through $W_{UK}$ and $W_{UV}$ dominates total step cost. In SGLang's hybrid prefix-prefill MLA path [4], run absorbed MQA across the cached prefix (or compute new-token self-attention unabsorbed and cached-prefix cross-attention absorbed) whenever $L_{\text{prefix}} / s_q > 6$, avoiding 32K-token latent decompression completely.

## Pitfalls and Troubleshooting

### Pre-Computing Merged `[H, d_nope, d_c]` Weights Without Accounting for HBM Weight Overhead

Materializing $W_{Q,\text{abs}} = W_{UQ} W_{UK}^\top$ offline saves the runtime batched `bmm(q_nope, W_UK^T)` at $s_q = 1$, unless $W_{UQ}$ itself comes from a low-rank query bottleneck $c_t^Q W_{UQ}$ ($d_{cq} = 1536$) [1, 2]. Merging $W_{UQ}$ and $W_{UK}^\top$ across $H = 128$ heads expands weight storage from 67 MiB/layer to 201 MiB/layer, adding roughly 8 GiB of extra HBM weights across 61 layers. Evaluate $(c_t^Q W_{UQ}^{(i)}) (W_{UK}^{(i)})^\top$ sequentially in two compact batched GEMMs so zero extra weight memory is allocated.

### Recomputing Static Split-KV Tile Metadata on the Host Every Step

FlashMLA's `get_mla_metadata` [3] partitions `cache_seqlens` across $N_{\text{CU}}$ compute units. Calling a host-synchronized metadata allocator outside CUDA Graphs adds 80 to 250 microseconds per step. Pre-allocate fixed-shape `[B_bucket, max_splits]` metadata buffers inside the CUDA Graph pool and compute tile partitions via a single 1-block device kernel before layer 0 [4].

### Odd Tensor-Core Head-Dimension Padding (`576 = 512 + 64`)

Because $576 = 9 \times 64$ is not a power of two, naive power-of-two Triton kernels pad 576 up to 1024 and waste 43.75% of register and shared-memory capacity. Split the MMA inner loop cleanly into eight 64-wide latent tiles (512) plus one 64-wide RoPE tile (64), while accumulating into a 512-wide value register array because value vectors have zero RoPE tail [3].

### Reopening Data-Parallel Attention (`DP-Attention`) Over `TP-Attention` for MLA

On standard MHA or GQA, TP=8 shards KV cache memory across 8 GPUs. On MLA, each token's KV cache is already compressed to 1,152 bytes, and TP=8 forces all 8 GPUs to read that identical unsharded 1,152-byte latent cache redundantly. Re-open DP-Attention (`--enable-dp-attention` in SGLang [4], running $H_{\text{local}} = 128$ full heads per DP rank on disjoint request batches before entering EP MoE AllToAll), eliminating 8x KV duplication and TP attention AllReduce simultaneously.

## Related Work

Shazeer's Multi-Query Attention and Ainslie et al.'s Grouped-Query Attention reduced KV cache footprints by sharing full-rank key and value heads; DeepSeek-V2 [1] and DeepSeek-V3 [2] achieved higher model quality per KV byte via joint low-rank latent compression with decoupled RoPE; and FlashMLA [3] and FlashInfer [5] delivered Tensor-Core-saturating split-KV MQA kernels for 576-dim absorbed decode.

Within `knowledge/inference/`, combine absorbed FlashMLA $s_q = 1 + K$ verification with [device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md), pair with hybrid recurrent layers in [chunked-linear-attention-and-hybrid-prefix-checkpoints](../attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md), and connect DP-Attention directly into EP expert dispatch via [shape-routed-collectives-and-moe-dispatch-overlap](../parallelism-communication/shape-routed-collectives-and-moe-dispatch-overlap.md).

## References

- [1] DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model" (2024), Section 2.1 Multi-Head Latent Attention. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- [2] DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024), Section 2.1 MLA and Multi-Token Prediction architecture. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- [3] DeepSeek-AI FlashMLA Kernel Repository (`get_mla_metadata` and `flash_mla_with_kvcache`). [deepseek-ai/FlashMLA@98cea922 (flash_mla_interface.py)](https://github.com/deepseek-ai/FlashMLA/blob/98cea922/flash_mla/flash_mla_interface.py)
- [4] SGLang FlashMLA and DP-Attention Execution Backend (`FlashMLABackend`). [sgl-project/sglang@75fada63 (flashmla_backend.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/layers/attention/flashmla_backend.py)
- [5] FlashInfer Paged MLA Decode and Append Kernels (`flashinfer/mla.py`). [flashinfer-ai/flashinfer@7a651a1f](https://github.com/flashinfer-ai/flashinfer/tree/7a651a1f)
