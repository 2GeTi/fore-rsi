<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Speculative Query Grouping, Pooled Sparse-MLA Sentinel Schedules, and Physical Slot-Zero Guards Prevent Silent Attention Corruption

Multi-token speculative verification, block-pooled sparse attention indexers, and paged latent KV caches deliver compounding decode speedups on compressed-attention transformers, yet four subtle boundary violations silently corrupt logits or inject NaNs across batches. Enforcing mode-isolated `s_q` query grouping, in-CTA binary-search sentinel schedules over 2,051-wide pooled index rows, compute-unit-gated static tile splits, flattened 4D token strides, and dual-entry physical slot `0` write guards preserves exact attention fidelity at full speculative throughput.

## Background and Motivation

Modern long-context MoE and dense serving engines combine Multi-Head Latent Attention (MLA) [1, 2], block-pooled top-$k$ sparse KV indexers (`KPool`), and multi-token speculative decoding (MTP / NextN or EAGLE [3]) with $s_q = 1 + K$ tokens verified per sequence. Four recurring systems defects appear whenever these components are composed under continuous batching and device graph capture:

1. Cross-request `s_q` query-grouping bleed and redundant 1-layer MTP draft FFN work: packing $s_q$ verify queries per sequence into one `(B, s_q, H_q, d_c)` FlashMLA tile cuts KV page reads by $s_q\times$ [2]; however, inferring grouping from raw row divisibility (`total_rows % s_q == 0`) falsely triggers on a 1-token draft step whenever active batch size equals $B = s_q$, binding $s_q$ distinct users onto request 0's KV cache. Meanwhile, inside a 1-layer MTP drafter running on verify hidden states, forwarding all $s_q \cdot B$ rows past the draft KV write through the draft MoE/FFN and draft LM head wastes $(s_q - 1) / s_q$ of draft compute.
2. Pooled sparse-MLA (`KPool`) trailing `-1` sentinels at long contexts: when a 4-token pooled sparse indexer selects a $K_{\text{sparse}} = 2048$ token budget, boundary straddling expands the index tensor width to $K_{\text{idx}} = 2048 + 4 - 1 = 2051$. Assuming all 2,051 columns are valid once sequence length exceeds 2,051 fails on 75% of all sequence lengths ($L_{\text{seq}} \bmod 4 \ne 3$, including 3,072 and 4,096), reading `-1` sentinels as live token slots.
3. Static `FlashMLASchedMeta` capture anomalies: capturing attention split schedules at dummy sequence length 1 truncates long-context coverage (dropping cosine similarity to 0.629), whereas forcing blanket `NoSplit` across every batch bucket changes $b_q = 1$ reduction associativity enough to spike single-position KL past 40 nats and truncate greedy Chain-of-Thought completions by over 40%.
4. Strided 4D paged KV addressing and physical slot-0 NaN propagation: reading `kv_buffer.stride(0)` on a 4D `[num_pages, page_size, 1, D]` pool multiplies token offsets by page size (64x out-of-bounds). Hardware paged gathers also clamp $-1$ padding indices via $\max(-1, 0) \to 0$ before softmax masking, so any NaN or warmup garbage written to physical slot `0` propagates $0.0 \times \mathrm{NaN} = \mathrm{NaN}$ across every output head [2, 4].

## Applicability

Deploy mode-gated `s_q` query grouping, 1-layer post-KV draft activation shrinking, `KPool` trailing-sentinel binary-search schedules, compute-unit-gated static split metadata, and dual-entry physical slot-0 protection across three explicit tiers:

- Universal mechanism invariants: across all paged-KV engines (SGLang, vLLM, TensorRT-LLM) and hardware backends, query grouping `(B * s_q, 1, H_q) -> (B, s_q, H_q)` is algebraically valid if and only if consecutive rows share an identical request prefix and causal page table (`is_target_verify and total_rows == B * s_q`); block-pooled top-$k$ expansion of budget $K_{\text{sparse}}$ at pooling factor $P_{\text{pool}}$ requires width $K_{\text{idx}} = K_{\text{sparse}} + P_{\text{pool}} - 1$ and leaves $(P_{\text{pool}} - 1) - (L_{\text{seq}} \bmod P_{\text{pool}})$ trailing `-1` sentinels whenever $L_{\text{seq}} > K_{\text{sparse}}$; and IEEE-754 $0.0 \times \mathrm{NaN} = \mathrm{NaN}$ requires physical slot `0` of every KV pool to remain finite zero across both fused and fallback write paths.
- Cross-architecture and fabric recalibration: parameterize the length-decoupled `NoSplit` batch threshold by target accelerator compute-unit count $N_{\text{CU}}$ and query head-block factor $M_{\text{blk}} = \lceil H_q / B_{H} \rceil$. Activate static no-split mode strictly when $b_q \cdot M_{\text{blk}} \ge \lceil 0.69 \, N_{\text{CU}} \rceil$ (for instance $b_q \ge 12$ at $M_{\text{blk}} = 6, N_{\text{CU}} = 104$, or $b_q \ge 16$ at $N_{\text{CU}} = 132$), preserving multi-split tile parallelism and baseline reduction trees on small $b_q \in [1, 8]$ batches.
- Workload provenance and bounded empirical scope: validated across DeepSeek-V3/R1 and GLM-5 absorbed-MLA + 1-layer MTP speculative deployments ($s_q \in \{4, 6\}$, $H_q = 64\text{ to }128$, $P_{\text{pool}} = 4$, $K_{\text{sparse}} = 2048$, `page_size = 64`) on single-node 8-GPU and 2-node 16-GPU DP+EP clusters at 4K to 64K context lengths. Post-KV draft activation shrinking applies strictly when `num_draft_layers == 1`; unpooled MLA checkpoints (`kpool_factor <= 1`) bypass pooled binary-search schedule kernels cleanly.

```text
Verify batch (B, s_q) --> Guard: is_target_verify and rows == B * s_q -> reshape (B, s_q, H_q, d_c)
KPool sparse indices  --> Width K_idx = 2051; pid 0 runs 11-step binary search for first trailing -1
Static SchedMeta      --> Decouple length; NoSplit iff b_q * M_blk >= ceil(0.69 * N_CU); pin lifetime
KV pool writes        --> Boot-zero slot 0; guard loc > 0 in BOTH fused scatter & fallback set_kv_buffer
1-layer MTP drafter   --> Write all s_q * B draft KV slots -> guard num_draft_layers == 1 -> slice to B
```

## Principles and Analysis

### Mode-Gated `s_q` Query Grouping and 1-Layer Post-KV Draft Activation Shrink

During `TARGET_VERIFY`, request $i \in \{0, \dots, B - 1\}$ verifies $s_q = 1 + K$ consecutive causal positions $(L_i, L_i + 1, \dots, L_i + s_q - 1)$ [3]. Because all $s_q$ queries read the same historical prefix $[0 \dots L_i - 1]$, grouping them into a single `(B, s_q, H_q, d_c)` FlashMLA call loads each historical latent KV tile into SRAM/L2 once rather than $s_q$ times [2]. During a 1-token draft forward pass at $B = s_q$, however, total token rows also equal $s_q$ (`total_rows == 6` at $B = 6$), yet each row belongs to a different request with an independent page table. Gating grouping explicitly on `is_target_verify and total_rows == batch_size * s_q` eliminates cross-request page-table aliasing.

Inside a 1-layer MTP drafter (`num_draft_layers == 1`) invoked immediately after target verification, all $s_q \cdot B$ verified positions project through draft attention QKV and KV-cache scatter so newly accepted tokens populate the draft KV pool. Once the draft attention output at the final accepted offset $p_i^\star \in \{0, \dots, s_q - 1\}$ per request is gathered ($B$ rows total), positions other than $p_i^\star$ never contribute to the next draft token because no second draft attention layer exists. Slicing hidden states from $s_q \cdot B$ down to $B$ right after layer-0 draft attention cuts draft RMSNorm, MoE `AllToAll` plus Grouped-GEMM, and draft `lm_head` work by $s_q\times$. On multi-layer drafters (`num_draft_layers >= 2`), layer 1's causal self-attention attends over layer 0's outputs across all $s_q$ positions, so early shrinking must raise an immediate configuration error unless `num_draft_layers == 1`.

### Algebraic Proof of the `KPool` 75% Trailing `-1` Sentinel Law

Consider a pooled sparse indexer scoring contiguous blocks of $P_{\text{pool}} = 4$ tokens to select a historical budget of $K_{\text{sparse}} = 2048$ tokens ($512$ pooled 4-token blocks) for causal sequence length $L_{\text{seq}} > K_{\text{sparse}}$. When blocks straddle sequence alignment boundaries, expanding block selections into token indices requires padded index width:

$$
K_{\text{idx}} = K_{\text{sparse}} + P_{\text{pool}} - 1 = 2048 + 4 - 1 = 2051
$$

Across the 512 selected full historical blocks ($2048$ valid tokens) plus the active straddling causal tail remainder $L_{\text{seq}} \bmod 4 \in \{0, 1, 2, 3\}$ inside the 2,051-column row, valid expanded token count equals $2048 + (L_{\text{seq}} \bmod 4)$, leaving trailing $-1$ sentinel count:

$$
N_{\text{sentinel}}(L_{\text{seq}}) = 2051 - \big(2048 + (L_{\text{seq}} \bmod 4)\big) = 3 - (L_{\text{seq}} \bmod 4) \in \{0, 1, 2, 3\}
$$

Whenever $L_{\text{seq}} \bmod 4 \ne 3$ (which holds for $L_{\text{seq}} \bmod 4 \in \{0, 1, 2\}$, or exactly 75% of all sequence lengths including $L_{\text{seq}} = 3072$ and $4096$), the 2,051-column row retains 1 to 3 trailing `-1` sentinels even in the long-sequence regime. Setting `indices_all_valid_per_q = True` based solely on $L_{\text{seq}} > 2051$ is therefore mathematically false 75% of the time. Because valid indices precede $-1$ sentinels monotonically after sorting or compaction, CTA `pid == 0` locates the exact valid boundary per row via an 11-step binary search ($\lceil \log_2 2052 \rceil = 11$) inside the same single kernel launch where `pid >= 1` translates paged block tables.

### `N_CU`-Gated Length-Decoupled Static `FlashMLASchedMeta` and Physical Slot-0 Invariant

For batch size $b_q$ and head-block factor $M_{\text{blk}} = \lceil (s_q H_q) / 64 \rceil$, parallel query-head tiles equal $G_q = b_q \cdot M_{\text{blk}}$. When $G_q < \lceil 0.69 \, N_{\text{CU}} \rceil$ (for instance $b_q = 1 \implies G_q = 6 \ll 72$ on a 104-CU device), splitting the KV sequence across multiple CTAs is essential both to fill idle compute units and to preserve the baseline log-sum-exp tree structure; forcing `NoSplit` at $b_q = 1$ idles $>90\%$ of CUs and shifts near-tie logits. Once $G_q \ge \lceil 0.69 \, N_{\text{CU}} \rceil$, query tiles saturate the device on their own, so static `NoSplit` metadata eliminates the Split-K combine kernel cleanly across arbitrary dynamic sequence lengths (unlike length-1 dummy capture, which hardcodes 1 KV tile boundary and truncates sequences above 1 page).

Finally, paged attention kernels translate negative padding indices ($-1$) via clamped gather `safe_slot = max(raw_slot, 0)` so vector loads stay in-bounds before `raw_slot < 0` masks attention scores to $-\infty$ [2, 4]. Because vector value accumulation multiplies masked zero probability against `KV_pool[0]` across every SIMD lane, any IEEE-754 NaN sitting in physical slot 0 evaluates $0.0 \times \mathrm{NaN} = \mathrm{NaN}$. Both the pool constructor (boot-zeroing slot 0) and every write entry point, including both fused quantized scatter kernels and unquantized `MLATokenToKVPool.set_kv_buffer` fallback writes, must filter out `loc <= 0`.

## Method and Implementation

The companion directory packages the mode-isolated query grouper, 1-layer post-KV draft shrink guard, `KPool` trailing-sentinel binary-search scheduler, compute-unit-parameterized static `FlashMLASchedMeta` planner, 4D flattened stride resolver, and dual-entry physical slot-0 KV pool guard in [code_refs.md](./pooled-sparse-mla-speculative-grouping-and-slot-zero-guards/code_refs.md), [pooled_mla_and_slot_guards.py](./pooled-sparse-mla-speculative-grouping-and-slot-zero-guards/pooled_mla_and_slot_guards.py), and [verify_probe.py](./pooled-sparse-mla-speculative-grouping-and-slot-zero-guards/verify_probe.py). The core sentinel binary search, CU split gate, and dual-entry slot-0 write guard are shown below:

```python
from __future__ import annotations

import math
import numpy as np


def binary_search_valid_kpool_prefix(index_row: np.ndarray) -> int:
    """Locate exact count of non-negative indices in a monotonic `[K_idx=2051]` row in O(log K)."""
    lo, hi = 0, int(index_row.shape[0])
    while lo < hi:
        mid = (lo + hi) // 2
        if int(index_row[mid]) >= 0:
            lo = mid + 1
        else:
            hi = mid
    return lo


def should_enable_static_nosplit(
    batch_queries: int,
    *,
    sq_group: int,
    num_q_heads: int,
    head_tile: int = 64,
    num_compute_units: int = 104,
) -> bool:
    """Enable static length-decoupled `NoSplit` only once query tiles saturate >= 69% of CUs."""
    m_blk = math.ceil(float(sq_group * num_q_heads) / float(head_tile))
    cu_gate = math.ceil(0.69 * float(num_compute_units))
    return (batch_queries * m_blk) >= cu_gate


def safe_set_kv_buffer(
    kv_pool_flat: np.ndarray,
    loc: np.ndarray,
    values: np.ndarray,
) -> None:
    """Write `values` into `kv_pool_flat` while strictly protecting physical slot 0 (`loc > 0`)."""
    valid_mask = loc > 0
    if np.any(valid_mask):
        kv_pool_flat[loc[valid_mask]] = values[valid_mask]
```

Run the standalone falsification probe to verify 1-token batch-6 draft isolation versus `TARGET_VERIFY` query grouping, 1-layer versus 2-layer post-KV shrink guards, the 75% `KPool` trailing sentinel law across lengths 2,052 to 2,307 plus 11-step binary search exactness, single-query split preservation versus length-1 dummy truncation, flattened 4D stride resolution, and dual-entry physical slot-0 NaN prevention:

```bash
python3 -B knowledge/inference/attention-state/pooled-sparse-mla-speculative-grouping-and-slot-zero-guards/verify_probe.py
```

## Experimental Setup

These invariants were derived and verified across absorbed-MLA + `KPool` sparse-attention + 1-layer MTP speculative architectures ($H_q = 64\text{ to }128$, $d_c = 512$, $d_{\text{rope}} = 64$, $P_{\text{pool}} = 4$, $K_{\text{sparse}} = 2048$, $K_{\text{idx}} = 2051$, `page_size = 64`, $s_q \in \{4, 6\}$) running under SGLang [4] and FlashMLA [2] across 104-CU and 132-CU GPUs in both colocated 8-GPU and disaggregated 16-GPU deployments.

### Baseline Credibility and Conditional Premises

Two configuration details must be checked before enabling pooled sparse schedules or shared MTP indexers. First, on unpooled MLA checkpoints (`kpool_factor <= 1`), skip pooled 2,051-column schedule construction completely so dense MLA pays zero extra metadata overhead. Second, on multimodal-wrapped checkpoints where language parameters live inside `hf_config.text_config` rather than the outer wrapper config, unwrap `getattr(hf_config, "text_config", hf_config)` before reading sparse indexer attributes; querying the outer config silently returns `None` and fails to share the sparse indexer buffer with the MTP draft runner.

## Results and Boundaries

Combining mode-isolated `s_q` query grouping, 1-layer post-KV draft shrinking, `KPool` binary-search schedules, compute-unit-gated static splits, and dual-entry slot-0 protection eliminates four classes of silent attention corruption across three boundary tiers:

| Mechanism / Guard | Naive Shortcut Failure Mode | Guarded Production Behavior | Measured System Impact |
| --- | --- | --- | --- |
| Mode-gated `s_q` verify grouping | `rows % s_q == 0` cross-bleeds `bs=6` 1-token draft | Reshapes `(B, s_q, H_q)` strictly on `TARGET_VERIFY` | Cuts verify KV reads by $s_q\times$, 0 draft bleed |
| 1-layer MTP post-KV shrink | Runs draft MoE/LM-head on all $s_q \cdot B$ rows | Slices to $B$ rows iff `num_draft_layers == 1` | Cuts draft FFN/MoE & LM-head tokens by $s_q\times$ |
| `KPool` `2051` in-CTA binary search | `all_valid=True` at $L > 2051$ fails on 75% of lengths | 11-step binary search in `pid == 0` + `pid >= 1` pages | Exact sparse softmax across 100% of lengths |
| `N_CU`-gated static `SchedMeta` | Dummy `len=1` truncates (0.63 cos); `NoSplit` spikes `b_q=1` | `NoSplit` iff $b_q M_{\text{blk}} \ge \lceil 0.69 N_{\text{CU}} \rceil$ | Preserves `b_q=1` splits & CoT length, 0 step alloc |
| Dual-entry physical slot-0 guard | Fallback `set_kv_buffer` writes `loc=0` -> `0 * NaN` | Boot-zeros slot 0 + filters `loc > 0` in all writers | Zero `NaN` propagation under `-1 -> 0` clamping |

### Universal, Cross-Architecture, and Workload Boundaries

- Universal invariant boundaries: post-KV `s_q * B -> B` activation shrinking is valid exclusively for 1-layer draft modules (`num_draft_layers == 1`); multi-layer EAGLE-2/3 stacks ($L_{\text{draft}} \ge 2$) require full $s_q \cdot B$ intermediate hidden states through layer $L_{\text{draft}} - 2$.
- Cross-architecture and fabric boundaries: recompute $\lceil 0.69 \, N_{\text{CU}} \rceil / M_{\text{blk}}$ dynamically from `multi_processor_count` rather than hardcoding batch size 12, so moving from a 104-CU accelerator to an 80-CU or 132-CU accelerator shifts the `NoSplit` crossover automatically.
- Observed workload regimes: when speculative draft width is tuned from $s_q = 6$ down to $s_q = 4$ on 2-node RDMA MoE decode (trading slightly fewer draft candidates for smaller MoE `AllToAll` payloads and $M_{\text{blk}} = 4$), the 104-CU `NoSplit` threshold automatically shifts from $b_q = 12$ ($12 \times 6 = 72 \ge 72$) to $b_q = 18$ ($18 \times 4 = 72 \ge 72$).

## Pitfalls and Troubleshooting

### Passing `kv_buffer.stride(0)` From a 4D Paged Pool Into a Token-Indexed Kernel

On a 4D paged KV tensor shaped `[num_pages, page_size, 1, D]`, `stride(0)` equals $B_{\text{page}} \cdot D$ rather than $D$. Passing `stride(0)` as the per-token row stride multiplies every physical token index by 64 and faults or reads adjacent pages. Assert page-token contiguity and pass `kv_buffer.view(-1, D).stride(0)`.

### Guarding Slot `0` in Fused Quantized Kernels While Forgetting Unquantized `set_kv_buffer`

During graph-capture warmup or BF16 fallback paths, engines invoke Python `MLATokenToKVPool.set_kv_buffer` with zero-initialized padding indices (`loc == 0`). If only the custom Triton quantized scatter kernel checks `loc > 0` while `set_kv_buffer` writes every index unconditionally, physical slot 0 gets overwritten with live warmup activations or NaNs, corrupting every padded batch thereafter. Enforce `loc > 0` inside both entry points.

### Freeing Captured Static `FlashMLASchedMeta` Buffers in `post_warmup_cleanup`

Allocating static `SchedMeta` tensors inside a temporary warmup dictionary that `post_warmup_cleanup()` clears after graph capture leaves captured kernel arguments pointing at recycled HBM addresses. Store static schedule metadata on a persistent runner attribute surviving the entire engine lifetime ([workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md)).

## Related Work

DeepSeek-V2 and DeepSeek-V3 [1] introduced absorbed MLA latent KV compression and Multi-Token Prediction (MTP) heads; FlashMLA [2] implemented split-KV decoding kernels and schedule metadata for variable-length paged latent caches; EAGLE-2 [3] established multi-token target verification over draft trees/chains; and SGLang [4] integrated paged `TokenToKVPool` management with captured speculative runners.

Within `knowledge/inference/`, pair grouped target-verify queries and slot-0 guards with absorbed weight projections and L2 value-expand thresholds in [absorbed-mla-and-quantized-kv-layout-matching](./absorbed-mla-and-quantized-kv-layout-matching.md), single-supergraph MTP draft capture in [device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md), graph pool lifetime management in [workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md), and single-token `max_kl` tail-spike certification in [critical-path-roofline-and-teacher-forced-kl-verification](../measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md).

## References

- [1] DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model" and "DeepSeek-V3 Technical Report" (2024), MLA latent compression and Multi-Token Prediction sections. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434); [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- [2] DeepSeek-AI, "FlashMLA: Efficient MLA Decoding Kernels" (`get_mla_metadata` split scheduling and paged latent gather). [deepseek-ai/FlashMLA@1408756a](https://github.com/deepseek-ai/FlashMLA/tree/1408756a)
- [3] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang, "EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees," Proceedings of EMNLP (2024). [arXiv:2406.16858](https://arxiv.org/abs/2406.16858)
- [4] SGLang Paged MLA KV Pool (`MLATokenToKVPool.set_kv_buffer`) and Speculative `TARGET_VERIFY` Runner. [sgl-project/sglang@75fada63 (memory_pool.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/mem_cache/memory_pool.py)
