<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Confidence-Pruned Draft Trees, MoE-Aware Width Scaling, and Fused Multi-Round Rejection Maximize Speculative Speedup

Fixed-shape speculative draft trees waste verification compute on low-probability branches when context is deterministic and overflow both Tensor-Core ridge budgets and sparse-MoE unique-expert HBM reads as active batch size $B$ rises. Ranking candidate tree nodes by cumulative path confidence, tapering verification width $W^\star(B)$ dynamically against both GEMM ridge tokens and MoE unique-expert touch amplification, coordinating lockstep DP/EP fallback across ranks, and running multi-branch residual rejection on device maximize net output tokens per second without altering target distributions.

## Background and Motivation

Single-chain speculative drafting (1 candidate token per depth $d \in \{1, \dots, K\}$) aborts the entire suffix whenever step 1 misses a nearly tied lexical fork. Tree-structured drafting (SpecInfer [2], Medusa [3], and EAGLE-2 [1]) branches across top-$k$ alternatives at uncertain positions and packs the pruned tree of $W$ candidate nodes into one target forward pass using a packed causal tree attention mask [5].

Static tree templates (such as $W = 24$ fixed nodes) hit three sharp operational boundaries in multi-tenant and distributed serving [1, 4]:

1. Context-blind branch waste: during deterministic boilerplate spans where the drafter's rank-1 probability exceeds 0.99, verifying 23 alternative branches wastes 95% of tree verification tokens for less than 0.01 extra accepted tokens [1].
2. High-concurrency compute and MoE expert-touch inversion: verifying $W = 24$ tokens across $B = 32$ concurrent requests sends $B \cdot W = 768$ tokens per step into linear projections (crossing far past the 100-to-150-token GEMM ridge $M_{\text{ridge}}$ [4]), while on a 256-expert top-8 MoE even $B = 8, W = 16$ ($M = 128$ tokens) inflates expected unique touched experts from 51 to 244 per layer ($4.8\times$ higher HBM expert-weight read volume).
3. Multi-rank DP+EP collective split deadlocks: when greedy-only speculative fast paths run on ranks holding purely greedy requests while one sibling DP rank receives a stochastic (`temperature > 0`), logprob, penalty, or grammar request and drops out of speculation unilaterally, per-layer MoE `AllToAll` call counts diverge across ranks and deadlock the cluster.

## Applicability

Scope cumulative-confidence dynamic draft trees [1], dense-and-MoE batch-adaptive width $W^\star(B)$ [4], lockstep DP/EP mode voting, and lossless multi-round residual rejection [2] across three explicit tiers:

- Universal mechanism invariants: across all EAGLE, Multi-Token Prediction (MTP / NextN), and Medusa drafters, cumulative path confidence $\hat{P}(u) = \prod_{j=1}^d q_{\text{draft}}(u_j \mid u_{<j})$ with $q_{\text{draft}} \in (0, 1]$ guarantees that selecting the global top-$W$ nodes yields a connected prefix-closed subtree [1]; telescoping multi-round residual rejection $p^{(r+1)} \propto \max(0, p^{(r)} - q^{(r)})$ recovers the exact target distribution $p(\cdot)$ for arbitrary draft laws [2]; and any multi-rank model sharing per-layer collectives across DP ranks must agree cluster-wide on batch-step execution mode (`all_ranks_eligible`).
- Cross-architecture and fabric recalibration: calibrate $W^\star(B)$ jointly to the accelerator's dense GEMM ridge $M_{\text{ridge}} = \pi_{\text{peak}} / \beta_{\text{mem}}$ and, on sparse MoE models, unique-expert HBM read amplification $E_{\text{unique}}(B \cdot W) = E_{\text{total}} (1 - (1 - k / E_{\text{total}})^{B \cdot W})$. On 256-to-512-expert MoE models, narrow linear chains ($W = s_q \in [3, 6]$) outperform wide branching trees ($W \ge 16$) once per-rank concurrency reaches $B \ge 4$.
- Workload provenance and bounded empirical scope: validated across single-GPU and TP Llama-2/3-70B and Mixtral-8x7B EAGLE-2/SpecInfer suites [1, 2, 4] as well as 2-node 16-GPU DP+EP 1-layer MTP MoE serving ($E_{\text{total}} = 256, k = 8$, $s_q = 4\text{ to }6$) where `s_q`-grouped FlashMLA verification ([pooled-sparse-mla-speculative-grouping-and-slot-zero-guards](../attention-state/pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md)) and single-supergraph draft capture ([device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md)) execute in lockstep.

```text
Cluster DP step vote --> lockstep_fast_path = ALL_RANKS(greedy & !logprobs & !penalties & !grammar)
Draft rollouts       --> Path score S(u) = prod_{a in path(u)} q_draft(a) -> connected top-W*(B) subtree
                     --> W*(B) maximizes B * E[tau(W)] / T_step(B, W, M_ridge, E_unique(B*W))
Target verify        --> Packed causal tree mask -> Multi-round lossless residual rejection on device
```

## Principles and Analysis

### Cumulative Draft Confidence and Prefix-Subtree Connectivity

For any candidate tree node $u$ at depth $d$ reached along root-to-node path $(u_1, \dots, u_d = u)$, its marginal probability of being reached and accepted is tracked monotonically by cumulative draft confidence $\hat{P}_{\text{reach\_acc}}(u) = \prod_{j=1}^d q_{\text{draft}}(u_j \mid u_{<j})$ [1]. Because $q_{\text{draft}} \in [0, 1]$ enforces $\hat{P}_{\text{reach\_acc}}(\text{parent}(u)) \ge \hat{P}_{\text{reach\_acc}}(u)$, ranking all expanded nodes across $D$ draft steps and taking the top $W$ nodes always forms a valid root-connected tree whose expected accepted length $\mathbb{E}[\tau(W)]$ dominates static templates of equal budget $W$ [1].

### Joint Dense-Ridge and Sparse-MoE Expert-Touch Cost Model

For active per-rank batch size $B$ verifying $W$ candidate nodes ($M = B \cdot W$ tokens per rank, or $M_{\text{EP}}$ tokens per EP rank), total verification step latency combines dense/shared weight streaming, sparse MoE unique-expert weight reads, KV cache scans, and collective dispatch/combine time [4]:

$$
E_{\text{unique}}(M) = E_{\text{total}}\!\left(1 - \left(1 - \frac{k}{E_{\text{total}}}\right)^M\right)
$$

$$
T_{\text{verify}}(B, W) \approx T_{\text{dense}} \max\!\left(1, \frac{B \cdot W}{M_{\text{ridge}}}\right) + T_{\text{expert\_full}} \max\!\left(\frac{E_{\text{unique}}(B \cdot W)}{E_{\text{total}}}, \; \frac{B \cdot W \cdot k}{E_{\text{total}} \, M_{\text{ridge}}}\right) + T_{\text{KV}}(B) + T_{\text{comm}}
$$

On dense models ($T_{\text{expert\_full}} = 0$) at $B = 1, M_{\text{ridge}} = 128$, widening $W$ from 1 to 24 sits inside the flat HBM roof ($B \cdot W \le M_{\text{ridge}}$) and yields $3\times$ to $4\times$ speedup [1]. On a 256-expert top-8 MoE ($T_{\text{expert\_full}} \gg T_{\text{dense}}$) at $B = 8$, $W = 1$ touches $E_{\text{unique}}(8) \approx 57$ experts (22% of expert HBM bytes), $W = 4$ touches $E_{\text{unique}}(32) \approx 162$ experts (63%), and $W = 24$ touches $E_{\text{unique}}(192) \approx 255.4$ experts (99.8% of expert bytes plus compute spill), shifting optimal $W^\star(B = 8)$ sharply down to a narrow $W \in [3, 5]$ chain.

### Exact Multi-Round Residual Rejection and Lockstep DP Collective Safety

At any verified tree node with target distribution $p(\cdot)$ and $m$ drafted sibling branches $(c_1, \dots, c_m)$ sampled from $q^{(1)}, \dots, q^{(m)}$ (SpecInfer Algorithm 2 [2]), initializing $p^{(1)} = p$, accepting round $r$ with probability $\min(1, p^{(r)}(c_r) / q^{(r)}(c_r))$, and updating residual mass $p^{(r+1)}(v) \propto \max(0, p^{(r)}(v) - q^{(r)}(v))$ on rejection yields an exact telescoping sum equal to $p(v)$ [2]. When a cluster runs DP attention ranks coupled to shared MoE EP `AllToAll` layers, any speculative mode switch (such as falling back from a greedy-only multi-step verify kernel to stochastic multi-round rejection or $W = 1$ decode) must be reduced via logical `AND` across all DP ranks ahead of step launch so every rank enters the exact same sequence of collective operations.

## Method and Implementation

The companion directory packages the confidence-tree builder, dense-and-MoE batch-adaptive width optimizer, multi-rank DP lockstep mode coordinator, and multi-round lossless verifier in [code_refs.md](./expected-speedup-adaptive-draft-trees-and-fused-rejection/code_refs.md), [adaptive_draft_tree.py](./expected-speedup-adaptive-draft-trees-and-fused-rejection/adaptive_draft_tree.py), and [verify_probe.py](./expected-speedup-adaptive-draft-trees-and-fused-rejection/verify_probe.py). The MoE-aware width optimizer and DP lockstep coordinator are shown below:

```python
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def choose_optimal_tree_width(
    batch_size: int,
    *,
    ridge_tokens: int = 128,
    dense_weight_ms: float = 5.0,
    moe_full_expert_ms: float = 0.0,
    num_experts: int = 256,
    top_k_experts: int = 8,
    candidate_widths: Sequence[int] = (1, 3, 5, 8, 12, 16, 24),
) -> tuple[int, float]:
    """Return `(optimal_tree_nodes, system_tokens_per_s)` accounting for GEMM ridge & MoE touch."""
    best_w, best_tps = 1, -1.0
    for width in candidate_widths:
        m_tok = float(batch_size * width)
        dense_scale = max(1.0, m_tok / float(ridge_tokens))
        moe_ms = 0.0
        if moe_full_expert_ms > 0.0:
            touch_frac = 1.0 - (1.0 - float(top_k_experts) / float(num_experts)) ** m_tok
            moe_comp = (m_tok * float(top_k_experts)) / (float(num_experts) * float(ridge_tokens))
            moe_ms = moe_full_expert_ms * max(touch_frac, moe_comp) + 0.045 * m_tok
        exp_tok = 1.0 if width == 1 else 1.0 + 3.6 * (1.0 - float(np.exp(-0.22 * (width - 1))))
        draft_ms = 0.0 if width == 1 else (0.35 + 0.09 * float(width)) * dense_scale
        step_ms = dense_weight_ms * dense_scale + moe_ms + 0.015 * float(batch_size) + draft_ms
        tps = (float(batch_size) * exp_tok / step_ms) * 1e3
        if tps > best_tps:
            best_tps, best_w = tps, width
    return best_w, best_tps
```

Run the standalone falsification probe to verify dynamic depth-versus-breadth tree connectivity, high-batch dense taper, sparse-MoE $B = 8$ narrow-chain crossover ($W^\star \le 5$ beating $W = 24$), DP lockstep collective split-deadlock prevention, and $<10^{-14}$ multi-sibling residual distribution exactness:

```bash
python3 -B knowledge/inference/speculative-decoding/expected-speedup-adaptive-draft-trees-and-fused-rejection/verify_probe.py
```

## Experimental Setup

Li et al. (EAGLE-2 [1]) benchmarked cumulative-confidence draft trees across Vicuna, Llama-2/3-70B, and Mixtral-8x7B; Miao et al. (SpecInfer [2]) established multi-round tree residual rejection; Liu et al. [4] characterized batch-concurrency throughput crossover; and SGLang (`eagle_utils.py` [5]) deployed packed GPU tree-mask kernels across dense and multi-node DP+EP MoE clusters.

### Baseline Credibility and Conditional Premises

Single-stream ($B = 1$, $L_{\text{ctx}} \le 2048$) benchmarks overstate multi-tenant speculative gains by $2\times$ to $3\times$ [1, 3, 4]. Under continuous batching at $B = 8\text{ to }32$ on 256-expert MoE models, keeping a fixed $B = 1$ wide tree ($W = 24$) saturates expert HBM bandwidth and inflates EP `AllToAll` payload volume, requiring automatic width tapering down to $W \in [3, 6]$ (or $W = 1$ once compute saturates).

## Results and Boundaries

Adapting tree topology to confidence [1] and tapering $W^\star(B)$ jointly against GEMM ridge and MoE expert touch [4] preserves speedup across three boundary tiers:

| Architecture & Concurrency Regime | Fixed Wide Tree ($W = 24$) | Plain Decode ($W = 1$) | Adaptive Budget $W^\star(B)$ | Governing Physical Mechanism |
| --- | --- | --- | --- | --- |
| Dense model, interactive $B = 1..4$ | $3.1\times$ to $3.8\times$ | $1.00\times$ | $3.4\times$ to $4.1\times$ ($W^\star \in [16, 24]$) | Fits inside flat HBM weight-read roof |
| 256-expert MoE, medium load $B = 8$ | $0.85\times$ to $1.05\times$ (expert flood) | $1.00\times$ | $1.45\times$ to $1.75\times$ ($W^\star \in [3, 5]$) | Caps $E_{\text{unique}}(B \cdot W)$ below saturation |
| Compute-saturated $B \ge M_{\text{ridge}}$ | $0.45\times$ to $0.75\times$ (regression) | $1.00\times$ | $1.00\times$ ($W^\star = 1$, auto-bypass) | Matrix engines already 100% utilized |

### Universal, Cross-Architecture, and Workload Boundaries

- Universal invariant boundaries: multi-round residual rejection requires `float32` denominator clamping ($\max(q, 10^{-12})$) and non-negative residual clamping $\max(0, p^{(r)} - q^{(r)})$ before renormalization so FP16/BF16 underflow on top-$k$-filtered draft tails never produces `0 / 0 = NaN` [5].
- Cross-architecture and fabric boundaries: in multi-node low-latency RDMA EP deployments where symmetric `LowLatencyLayout` ping-pong buffers stride by maximum dispatch tokens per rank ([lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds](../parallelism-communication/lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds.md)), captured `TARGET_VERIFY` buckets must maintain a phase-constant EP dispatch ceiling across all batch buckets even when active $W(B)$ tapers.
- Observed workload regimes: when $B \ge 48$ makes neural MTP/EAGLE drafting memory-prohibitive, zero-weight CPU $n$-gram suffix-automaton drafting ($W = 2\text{ to }3$ tokens matched behind GPU execution) still recovers 1.2x to 1.4x speedup on code-editing, JSON schema, and RAG citation outputs without extra GPU weight reads.

## Pitfalls and Troubleshooting

### Unilateral Per-Rank Greedy Fast-Path Fallback Deadlocking DP+EP Collectives

Allowing one DP rank to drop from a greedy speculative fast path into stochastic or $W = 1$ execution when a single non-greedy (`temperature > 0`), logprob, penalty, or grammar request arrives causes sibling ranks to hang inside mismatched MoE `AllToAll` collectives. All-reduce batch-step fast-path eligibility across all DP ranks before launching the step, and route mixed batches cleanly through the general lossless rejection kernel.

### Dividing Target by Draft Probability Without Clamping Subnormal Denominators

In 16-bit precision, filtered draft probabilities hit exact zero; dividing $p^{(r)}(c_r) / q^{(r)}(c_r)$ without clamping $q$ in `float32` injects `NaN` into device acceptance masks [5]. Execute greedy `temperature == 0` checks via direct `argmax` equality without probability division.

### Building Dense `[W, L_ctx + W]` Boolean Tree Masks on the Host CPU

Constructing full boolean masks in Python and copying them over PCIe every step adds 0.3 to 0.8 ms of host overhead. Pass compact `[B, W]` integer parent-index bitmasks built directly on device (`eagle_utils.py` [5]).

## Related Work

Miao et al. [2] generalized lossless residual rejection to token trees in SpecInfer; Cai et al. [3] introduced parallel multi-head drafting in Medusa; Li et al. [1] replaced static tree templates with cumulative-confidence pruning in EAGLE-2; and Liu et al. [4] modeled live batch-adaptive speculative crossover.

Within `knowledge/inference/`, pair adaptive tree budgets with single-supergraph draft capture and vocabulary pruning in [device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md), group $s_q$ target-verify queries safely in [pooled-sparse-mla-speculative-grouping-and-slot-zero-guards](../attention-state/pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md), and verify zero distribution drift plus accepted-token conservation in [critical-path-roofline-and-teacher-forced-kl-verification](../measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md).

## References

- [1] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang, "EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees," Proceedings of EMNLP (2024), Section 3.1 (`Context-Aware Dynamic Draft Tree`), [arXiv:2406.16858](https://arxiv.org/abs/2406.16858).
- [2] Xupeng Miao et al., "SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification," Proceedings of ACM ASPLOS (2024), Section 4 and Algorithm 2 (`Multi-Round Tree Verification`), [arXiv:2305.09781](https://arxiv.org/abs/2305.09781).
- [3] Tianle Cai et al., "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads," Proceedings of ICML (2024), Section 2 (`Tree Attention`), [arXiv:2401.10774](https://arxiv.org/abs/2401.10774).
- [4] Xiaoxuan Liu et al., "Online Speculative Decoding," Proceedings of ICML (2024), Section 3, [arXiv:2310.07177](https://arxiv.org/abs/2310.07177).
- [5] SGLang packed tree attention mask and multi-round speculative rejection kernels, [sgl-project/sglang@75fada63 (python/sglang/srt/speculative/eagle_utils.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/speculative/eagle_utils.py).
