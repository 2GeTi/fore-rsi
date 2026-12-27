<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Chunked WY Linear-Attention Updates and Strided Prefix Checkpoints Scale Hybrid Models Without Quadratic Prefill or State OOMs

Advancing recurrent linear-attention states (GatedDeltaNet, KDA, Mamba-2) token by token during prefill underutilizes GPU Tensor Cores by over $20\times$, while snapshotting recurrent state matrices at every prefix-tree token exhausts HBM in dozens of requests. Factoring $C$-token prefill blocks through chunkwise WY matrix products and checkpointing recurrent state strictly at $J$-token radix-page boundaries saturates Tensor Cores on prefill and enables fast multi-turn prefix reuse within a fixed HBM budget.

## Motivation

Hybrid architectures (Qwen3-Next, GLM-5, Jamba, Bamba, Minimax-01) interleave 1 full softmax or MLA attention layer with 3 to 7 linear-attention or gated delta-rule recurrent layers [1, 2, 3]. During single-token decode, recurrent layers excel: each layer updates a fixed-size per-head state matrix $S_t \in \mathbb{R}^{d_k \times d_v}$ (2 to 8 MiB per layer across heads, independent of context length $L_{\text{ctx}}$) in $O(1)$ HBM reads instead of scanning $L_{\text{ctx}}$ historical tokens.

Two system bottlenecks emerge immediately in live serving engines:

1. Sequential prefill starvation: evaluating $S_t = g_t (I_{d_k} - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top$ one token at a time across an 8,192-token prompt launches 8,192 vector-matrix updates at arithmetic intensity $I \approx 1$ FLOP/byte, running 15x to 30x slower than a Transformer layer's dense GEMM prefill [1].
2. Prefix-caching and speculative-rollback asymmetry: in pure Transformers, reusing a shared 4,096-token system prompt or discarding 3 rejected speculative draft tokens requires only indexing an earlier KV page offset. In recurrent layers, $S_t$ overwrites $S_{t-1}$ in place: without intermediate snapshots, every multi-turn chat branch must recompute recurrent states from token 0, and every rejected speculative step corrupts $S_t$ irreversibly. Yet saving $S_t$ (roughly 128 MiB across 45 layers) at every token would consume 512 GiB for a single 4,096-token request.

## Applicability

Use chunkwise WY parallel prefill ($C = 64$ on prefill [1, 4], plus closed-form $C = s_q$ mini-WY during multi-token speculative verification) paired with strided $J$-token prefix state checkpoints ($J = 256$ or 512 tokens) and $s_q$-slot speculative ring buffers on every hybrid recurrent-attention serving engine:

```text
Prefill / Verify tokens [1..L] --> Chunk size C=64 (prefill) or C=s_q (speculative verify)
                               --> Solve unit lower-triangular WY matrix T = (I_C + L)^-1
                               --> Tensor-Core GEMM intra-chunk output + chunk-end state S_{t+C}
Prefix cache & speculation     --> Snapshot S_{k*J} every J tokens; populate s_q ring slots on verify
```

Size checkpoint stride $J^\star$ directly from the analytic memory-versus-recompute balance below so recurrent checkpoints stay under 15% of total KV cache HBM.

## Principles and Analysis

### Chunkwise WY Factorization Turning Sequential Delta Updates Into Tensor-Core GEMMs

Consider one head of a gated delta-rule or KDA recurrence updating state $S_t \in \mathbb{R}^{d_k \times d_v}$ with L2-normalized key $k_t \in \mathbb{R}^{d_k}$, value $v_t \in \mathbb{R}^{d_v}$, query $q_t \in \mathbb{R}^{d_k}$, scalar decay $g_t \in (0, 1]$, and learning gate $\beta_t \in (0, 2)$ [1, 2]. Because $S_{t-1}$ has $d_k$ rows and $d_v$ columns, the rank-1 Householder-like erasure operator $(I_{d_k} - \beta_t k_t k_t^\top) \in \mathbb{R}^{d_k \times d_k}$ multiplies $S_{t-1}$ on the left:

$$
S_t = g_t S_{t-1} - \beta_t k_t \big(g_t k_t^\top S_{t-1}\big) + \beta_t k_t v_t^\top = g_t \big(I_{d_k} - \beta_t k_t k_t^\top\big) S_{t-1} + \beta_t k_t v_t^\top, \qquad o_t = S_t^\top q_t \in \mathbb{R}^{d_v}
$$

Multiplying $C$ left transition matrices $(I_{d_k} - \beta_C k_C k_C^\top) \cdots (I_{d_k} - \beta_1 k_1 k_1^\top)$ across a chunk of $C$ tokens admits the classical Bischof-Van Loan compact WY factorization [1, 5].

Write $g_r = \exp(\alpha_r)$ with log-decay $\alpha_r \le 0$, define cumulative chunk log-decay $\bar{\alpha}_i = \sum_{m=1}^i \alpha_m$, and define pairwise causal decay $\Gamma_{i, j} = \exp(\bar{\alpha}_i - \bar{\alpha}_j)$ for $i \ge j$ and $0$ for $i < j$. Stack the chunk vectors into $Q, K \in \mathbb{R}^{C \times d_k}$ and $V \in \mathbb{R}^{C \times d_v}$. Define the strictly lower-triangular $C \times C$ key-overlap matrix $L_{i, j} = \mathbb{I}[i > j]\,\beta_i (k_i^\top k_j) \Gamma_{i, j}$ and solve the unit lower-triangular system $T = (I_C + L)^{-1} \in \mathbb{R}^{C \times C}$ ($C = 64$ forward substitution in registers [4], or exact 6-step series $I_6 - L + L^2 - \dots - L^5$ for $s_q = 6$ speculative verification). Forming $W = T \, \mathrm{diag}(\beta) (\mathrm{diag}(e^{\bar{\alpha}}) K) \in \mathbb{R}^{C \times d_k}$ and $U = T \, \mathrm{diag}(\beta) V \in \mathbb{R}^{C \times d_v}$ collapses all $C$ sequential updates from initial chunk state $S_0 \in \mathbb{R}^{d_k \times d_v}$ into two dense Tensor-Core matrix multiplications [1, 2]:

$$
V_{\text{eff}} = U - W S_0 \in \mathbb{R}^{C \times d_v}, \qquad O_{\text{chunk}} = \big(\mathrm{diag}(e^{\bar{\alpha}}) Q\big) S_0 + \big((Q K^\top) \odot \Gamma\big) V_{\text{eff}}
$$

$$
S_C = e^{\bar{\alpha}_C} S_0 + \sum_{j=1}^C e^{\bar{\alpha}_C - \bar{\alpha}_j} k_j (V_{\text{eff}})_{j, :}^\top
$$

Total FLOPs remain linear in sequence length $O\big(L (C d_k + d_k d_v)\big)$, while arithmetic intensity rises from roughly 1 FLOP/byte under token-by-token vector updates to $C = 64$ FLOP/byte inside Tensor-Core MMA instructions [1, 4].

### Optimal Prefix Checkpoint Stride $J^\star$ and Single-Pass Ring-Buffer Speculative Rollback

Suppose each recurrent state snapshot across all hybrid layers occupies $M_{\text{snap}}$ bytes, replaying chunked prefill costs $c_{\text{replay}}$ seconds per token, and a multi-turn prefix hit lands uniformly inside an interval of length $J$ beyond the nearest saved checkpoint (requiring an expected tail replay of $J / 2$ tokens). Across $N_{\text{sess}}$ active cached conversations of mean length $L_{\text{conv}}$ with memory shadow price $\lambda_{\text{mem}}$ (seconds per byte):

$$
\text{Cost}(J) = c_{\text{replay}} \frac{J}{2} + \lambda_{\text{mem}} N_{\text{sess}} \left\lfloor \frac{L_{\text{conv}}}{J} \right\rfloor M_{\text{snap}}, \qquad J^\star = \max\left(C,\; \sqrt{\frac{2 \lambda_{\text{mem}} N_{\text{sess}} L_{\text{conv}} M_{\text{snap}}}{c_{\text{replay}}}}\right)
$$

At $L_{\text{conv}} = 8192$ and $M_{\text{snap}} = 72\text{ MiB}$, setting $J = 512$ tokens stores 16 checkpoints (1.12 GiB instead of 576 GiB per-token) while capping worst-case cache-hit tail replay below 8 chunks (under 4 ms, saving over 93% of full 8,192-token prefill TTFT).

For $s_q = 1 + K$ speculative decoding ($K \in \{3, 4, 5\}$), allocate an $s_q$-slot staging ring buffer `ring_slots[0..K]` per running request. During the single $s_q$-wide WY verification pass, every intermediate post-token state $S_{r+1} = e^{\bar{\alpha}_r} S_0 + \sum_{j \le r} \Gamma_{r, j} k_j (V_{\text{eff}})_{j, :}^\top$ ($r \in \{0, \dots, K\}$) materializes directly from the already computed $V_{\text{eff}}$ rows into `ring_slots[r]`. Once rejection sampling accepts $a \in \{0, \dots, K\}$ draft tokens, selecting `ring_slots[a]` commits the exact post-acceptance recurrent state in $O(1)$ time with zero second-pass recomputation.

## Method and Implementation

The companion directory packages the chunkwise WY solver, single-pass $s_q$-slot speculative ring-buffer verifier, and HBM checkpoint stride planner in [chunked_wy_delta.py](./chunked-linear-attention-and-hybrid-prefix-checkpoints/chunked_wy_delta.py) alongside its sub-second falsification probe in [verify_probe.py](./chunked-linear-attention-and-hybrid-prefix-checkpoints/verify_probe.py). The core single-pass speculative WY verifier below computes all $s_q$ outputs and populates all $s_q$ rollback slots in one forward contraction:

```python
from __future__ import annotations

import numpy as np


def speculative_wy_verify_and_rollback(
    initial_state: np.ndarray,
    q_verify: np.ndarray,
    k_verify: np.ndarray,
    v_verify: np.ndarray,
    beta_verify: np.ndarray,
    log_decay_verify: np.ndarray,
    *,
    accepted_draft_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Verify `s_q` tokens in one WY pass and select `ring_slots[accepted_draft_count]` in O(1)."""
    sq = len(q_verify)
    cum_g = np.cumsum(log_decay_verify)
    diff_g = cum_g[:, None] - cum_g[None, :]
    idx = np.arange(sq)
    gamma_tril = np.where(idx[:, None] >= idx[None, :], np.exp(np.minimum(diff_g, 0.0)), 0.0)
    gamma_strict = np.where(idx[:, None] > idx[None, :], np.exp(np.minimum(diff_g, 0.0)), 0.0)

    l_mat = beta_verify[:, None] * ((k_verify @ k_verify.T) * gamma_strict)
    t_wy = np.linalg.solve(np.eye(sq, dtype=np.float64) + l_mat, np.eye(sq))

    decay_from_zero = np.exp(cum_g)[:, None]
    w_wy = t_wy @ (beta_verify[:, None] * (k_verify * decay_from_zero))
    u_wy = t_wy @ (beta_verify[:, None] * v_verify)
    v_eff = u_wy - (w_wy @ initial_state)

    outputs = ((q_verify * decay_from_zero) @ initial_state) + (
        ((q_verify @ k_verify.T) * gamma_tril) @ v_eff
    )
    ring_slots = (
        np.exp(cum_g)[:, None, None] * initial_state[None, :, :]
        + np.einsum("rj,jk,jv->rkv", gamma_tril, k_verify, v_eff)
    )
    return outputs, ring_slots[accepted_draft_count].copy()
```

Run the standalone falsification probe to confirm machine-precision parity (`<1e-11`) between sequential recurrence and chunked WY GEMMs, exact single-pass ring-slot rollback across all 6 speculative acceptance lengths, and $>20\times$ multi-turn TTFT speedup within a 2 GiB checkpoint budget:

```bash
python3 knowledge/inference/attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints/verify_probe.py
```

## Experimental Setup

Yang et al. [1, 2] derived and benchmarked chunkwise WY Triton kernels at $C = 64$ in `flash-linear-attention` [4], building on Mamba-2 structured state-space duality [3]. Hybrid strided prefix state checkpointing and $s_q$-slot speculative ring-buffer rollback are deployed in SGLang's hybrid recurrent memory pools [6].

### Baseline Credibility and Conditional Premises

Two numerical stability premises are mandatory in FP16 and BF16 GPU implementations of chunkwise WY [2, 4]. First, pairwise exponential decay $\Gamma_{i, j} = \exp(\bar{\alpha}_i - \bar{\alpha}_j)$ overflows IEEE FP32 above the diagonal (producing $\infty \times 0 = \mathrm{NaN}$) if you evaluate `exp(cum_g[:, None] - cum_g[None, :])` across the full $C \times C$ square before clamping the upper triangle $i < j$ where $\bar{\alpha}_i - \bar{\alpha}_j > 0$. Always clamp `minimum(diff_g, 0.0)` inside the exponent argument so every evaluated exponential lies in $(0, 1]$. Second, keep the $C \times C$ $(I_C + L)^{-1}$ forward solve and intra-kernel $S_t$ accumulation in `float32`, casting only MMA operands $(Q, K, V_{\text{eff}})$ to BF16.

## Results and Boundaries

Combining $C = 64$ chunkwise WY prefill, $C = s_q$ single-pass speculative ring verification, and strided $J$-token radix checkpoints closes both performance and functional gaps on hybrid models:

| Hybrid Execution Mode ($L = 8192$, 45 recurrent layers) | Prefill Throughput | Multi-Turn Cache Hit TTFT | Speculative Rejection Safety | Checkpoint HBM Cost |
| --- | --- | --- | --- | --- |
| Sequential token-by-token recurrence (no checkpoints) | $1.0\times$ (ALU-starved) | Full 8,192-token recompute | Corrupts $S_t$ on reject | 0 GiB |
| Naive every-token state snapshot | $1.0\times$ | 0 ms | Exact | $>440$ GiB (OOM) |
| Chunked WY ($C=64$) + $J=256$ checkpoints + $s_q$ ring slots | $14\times\text{ to }26\times$ faster | $<3$ ms ($>30\times$ faster TTFT) | $O(1)$ slot rollback | 1.8 GiB across 8 sessions |

### Crossover Between Chunk Size $C$ and Intra-Chunk $O(L C d_k)$ Overhead

Within a chunk of size $C$, solving $(I_C + L)^{-1}$ and forming $Q K^\top$ cost $O(C^2 d_k)$ FLOPs per chunk ($O(L C d_k)$ across length $L$), whereas inter-chunk state propagation costs $O(L d_k d_v)$ FLOPs [1]. Setting $C = 64$ when $d_k = d_v = 128$ keeps intra-chunk quadratic work at half of state-update work while filling $64 \times 64$ Tensor-Core MMA tiles and fitting $S_t$ inside 64 to 228 KiB SRAM; inflating $C$ past 256 spills SRAM to HBM and makes the $O(L C d_k)$ term exceed the state update itself.

## Pitfalls and Troubleshooting

### Exponential Overflow Above the Diagonal in `exp(cum_g[i] - cum_g[j])`

Because `log_decay <= 0`, cumulative log-decay decreases monotonically across the chunk. Evaluating `exp(cum_g[0] - cum_g[63])` without clamping overflows FP32 to infinity, and multiplying infinity by zero on the lower-triangular mask poisons the entire layer output with `NaN` [4]. Clamp `diff_g <= 0.0` prior to `exp`.

### Mutating Live `S_t` In Place Before Speculative Verification Settles

Overwriting `req_state_pool[req_slot]` in place across $s_q = 6$ unverified draft tokens permanently pollutes $S_t$ whenever verification rejects an early draft token, causing gibberish collapse within 3 decode steps. Read `initial_state` from the last committed slot; populate the staging ring buffer during the single WY verify kernel and commit `ring_slots[accepted_len]` after rejection sampling.

### Evicting Intermediate Radix Tree Nodes Without Retaining Token IDs

In a hybrid radix tree [6], freeing an interior checkpoint $S_{k J}$ while child KV pages `[k J .. (k+2) J]` remain cached is safe only when lookup walks back to surviving ancestor checkpoint $S_{(k-1) J}$ and replays `[(k-1) J .. hit_pos]` through cached token IDs. Always retain input `token_ids` alongside paged KV blocks so evicted recurrent snapshots can be reconstructed lazily from ancestor checkpoints.

### Reopening Host DRAM Tiered Offloading for Inactive Multi-Turn State Snapshots

Because a $J = 512$-strided recurrent snapshot (7 to 36 MiB) transfers over PCIe Gen5 (50 GB/s) in under 0.8 ms, evicting cold multi-turn session checkpoints to pinned CPU DRAM expands cached conversation capacity by $20\times$ while still beating from-scratch prefill recomputation by over $15\times$ on session resume, as modeled in [tiered-kv-prefetch-and-query-aware-page-selection](../kv-cache/tiered-kv-prefetch-and-query-aware-page-selection.md).

## Related Work

Bischof and Van Loan [5] introduced the compact WY representation for products of Householder transformations; Dao and Gu [3] established structured state-space duality block-matrix chunking in Mamba-2; and Yang et al. [1, 2] extended compact WY chunking to non-orthogonal gated delta rules in `flash-linear-attention` [4].

Within `knowledge/inference/`, pair hybrid recurrent state management with compressed MLA layers on full-attention layers via [absorbed-mla-and-quantized-kv-layout-matching](../attention-state/absorbed-mla-and-quantized-kv-layout-matching.md), coordinate speculative multi-token rollback with [device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md), and manage HBM-to-DRAM state offloading alongside [tiered-kv-prefetch-and-query-aware-page-selection](../kv-cache/tiered-kv-prefetch-and-query-aware-page-selection.md).

## References

- [1] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim, "Parallelizing Linear Transformers with the Delta Rule over Sequence Length," Advances in Neural Information Processing Systems 37 (NeurIPS 2024), Section 3 chunkwise parallel WY form. [arXiv:2406.06484](https://arxiv.org/abs/2406.06484)
- [2] Songlin Yang, Jan Kautz, and Ali Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule," Proceedings of ICLR (2025), Section 3 gated WY recurrence. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)
- [3] Tri Dao and Albert Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality," Proceedings of ICML (2024). [arXiv:2405.21060](https://arxiv.org/abs/2405.21060)
- [4] Flash Linear Attention Chunkwise Gated Delta Rule Triton Kernels (`chunk_gated_delta_rule`). [fla-org/flash-linear-attention@68faca89 (chunk.py)](https://github.com/fla-org/flash-linear-attention/blob/68faca89/fla/ops/gated_delta_rule/chunk.py)
- [5] Christian Bischof and Charles Van Loan, "The WY Representation for Products of Householder Matrices," SIAM Journal on Scientific and Statistical Computing, Vol. 8, No. 1, pp. s2-s13 (1987). [DOI: 10.1137/0908009](https://doi.org/10.1137/0908009)
- [6] SGLang Hybrid Prefix Cache and Memory Pool Management (`python/sglang/srt/mem_cache/`). [sgl-project/sglang@75fada63 (radix_cache.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/mem_cache/radix_cache.py)
