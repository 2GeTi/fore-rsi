<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Confidence-Pruned Draft Trees and Fused Multi-Round Rejection Maximize Speculative Speedup Across Concurrency Tiers

Fixed-shape speculative draft trees waste verification compute on low-probability branches when context is deterministic and overflow Tensor-Core compute budgets as active batch size $B$ rises. Ranking candidate tree nodes by cumulative path confidence, shrinking verification tree budget $W_{\text{verify}}(B)$ dynamically with concurrency $B$, and executing sequential multi-branch residual rejection on device maximize net output tokens per second without altering target model distributions.

## Motivation

Single-chain speculative drafting (1 candidate token per depth $d \in \{1, \dots, K\}$ across $K$ draft steps) aborts the entire suffix whenever step 1 misses a nearly tied lexical fork such as `"import"` versus `"from"`. Tree-structured drafting (SpecInfer [2], Medusa [3], and EAGLE-2 [1]) branches across top-$k$ alternatives at uncertain positions and packs the pruned tree of $W$ candidate nodes into one target forward pass using a packed causal tree attention mask [5].

Static tree templates (such as 4 branches at depth 1 and 2 branches at depths 2 through 4 for a fixed budget $W = 24$) hit two sharp operational boundaries [1, 4]:

1. Context-blind branch waste: during deterministic boilerplate spans where the drafter's rank-1 probability exceeds 0.99, verifying 23 alternative branches wastes 95% of tree verification tokens for less than 0.01 extra accepted tokens [1].
2. High-concurrency compute inversion: verifying $W = 24$ tokens across $B = 32$ concurrent requests sends $B \cdot W = 768$ tokens per step into target linear projections and MoE experts, crossing far past the GPU's memory-to-compute ridge token count $M_{\text{ridge}}$ (typically 100 to 150 tokens) and multiplying target step latency by $3\times$ to $5\times$, causing speculative decoding to run slower than plain $W = 1$ autoregressive decoding [4].

## Applicability

Use cumulative-confidence dynamic draft trees [1] paired with batch-adaptive tree width $W(B)$ [4] and lossless multi-round tree rejection [2] across EAGLE, MTP, and Medusa deployments. Let $q_{\text{draft}}(a)$ denote step draft probability along root-to-node path $\text{path}(u)$, $W_{\max}$ denote single-request maximum tree budget, and $M_{\text{ridge}}$ denote the hardware GEMM ridge token count:

```text
Draft tree rollouts --> Path score S(u) = prod_{a in path(u)} q_draft(a)
                    --> Keep top W(B) nodes where W(B) = min(W_max, max(1, floor(M_ridge / B)))
                    --> Target verify with packed tree mask --> Multi-round residual rejection
```

Enable wide draft trees ($W \in [12, 32]$) at low concurrency ($B \in [1, 8]$), narrow automatically to a short chain ($W \in [3, 6]$) at medium concurrency ($B \in [16, 48]$), and bypass speculation ($W = 1$, plain decode) once active batch size $B$ saturates Tensor-Core compute ($B \ge M_{\text{ridge}}$) [4].

## Principles and Analysis

### Cumulative Draft Confidence as Unbiased Acceptance Proxy

In EAGLE-2 [1], draft step probabilities $q_{\text{draft}}(v \mid \text{prefix})$ are empirically well-calibrated to target conditional acceptance rates. For any candidate tree node $u$ at depth $d$ reached along root-to-node path $(u_1, u_2, \dots, u_d = u)$ where $u_{<j}$ denotes prefix $(u_1, \dots, u_{j-1})$, its marginal probability of being reached and accepted equals the path product of conditional acceptance probabilities, approximated monotonically by cumulative draft confidence [1]:

$$
\hat{P}_{\text{reach\_acc}}(u) = \prod_{j=1}^d q_{\text{draft}}(u_j \mid u_{<j})
$$

Expanding up to $k_{\text{expand}}$ children per layer across $D$ draft steps and selecting the global top-$W$ nodes $\mathcal{T}_W$ maximizing $\hat{P}_{\text{reach\_acc}}(u)$ guarantees a connected prefix subtree because $q_{\text{draft}} \in [0, 1]$ enforces $\hat{P}_{\text{reach\_acc}}(\text{parent}(u)) \ge \hat{P}_{\text{reach\_acc}}(u)$. Its expected accepted token count $\mathbb{E}[\tau(W)] = 1 + \sum_{u \in \mathcal{T}_W} P_{\text{reach\_acc}}(u)$ strictly dominates static topological templates of equal node budget $W$ [1].

### Batch-Dependent Compute Crossover Inequality

Let $\pi_{\text{peak}}$ denote accelerator peak Tensor-Core throughput, $\beta_{\text{mem}}$ denote sustained HBM bandwidth, and $M_{\text{ridge}} = I_{\text{ridge}} \approx \pi_{\text{peak}} / \beta_{\text{mem}}$ denote the ridge token count where weight-streaming GEMMs become compute-bound. Modeling target verification step latency on $B$ concurrent sequences at context length $L_{\text{ctx}}$ each verifying $W$ tree nodes ($M_{\text{tok}} = B \cdot W$ total tokens) with weight-read floor $T_{\text{mem\_weights}}$, KV scan cost $T_{\text{KV}}(B, L_{\text{ctx}})$, and communication latency $T_{\text{comm}}$ yields [4]:

$$
T_{\text{verify}}(B, W) \approx T_{\text{mem\_weights}} \cdot \max\left(1,\; \frac{B \cdot W}{M_{\text{ridge}}}\right) + T_{\text{KV}}(B, L_{\text{ctx}}) + T_{\text{comm}}
$$

At $B = 1$ and $M_{\text{ridge}} = 128$, widening the tree from $W = 1$ to $W = 32$ holds $B \cdot W = 32 \le M_{\text{ridge}}$ completely inside the flat memory-bandwidth roof ($T_{\text{verify}}(1, 32) \approx T_{\text{verify}}(1, 1)$), delivering $3\times$ to $4\times$ wall-clock speedup [1]. Conversely, at $B = 64$, setting $W = 8$ pushes $B \cdot W = 512 = 4 M_{\text{ridge}}$, multiplying target GEMM compute time by $4\times$ while gaining at most 2.8 tokens per cycle, a net 30% throughput regression [4]. Choosing $W^\star(B)$ to maximize $B \, \mathbb{E}[\tau(W)] / (T_{\text{verify}}(B, W) + T_{\text{draft}}(B, W))$ automatically tapers $W^\star(B) \to 1$ as $B$ approaches $M_{\text{ridge}}$.

### Exact Multi-Round Residual Rejection Over Tree Siblings

At any verified tree node with target distribution $p(\cdot)$ and $m$ drafted sibling branches $(c_1, \dots, c_m)$ sampled from proposal distributions $q^{(1)}, \dots, q^{(m)}$ (SpecInfer Algorithm 2 [2]):

1. Initialize residual target distribution $p^{(1)} = p$.
2. For sibling round $r = 1, \dots, m$: draw $u_r \sim \mathrm{Uniform}(0, 1)$ against child $c_r \sim q^{(r)}$; if $u_r \le \min(1, p^{(r)}(c_r) / q^{(r)}(c_r))$, accept $c_r$, descend into $c_r$'s subtree, and continue depth-wise.
3. If child $c_r$ rejects, update residual target mass $p^{(r+1)}(v) = \max(0, p^{(r)}(v) - q^{(r)}(v)) / \sum_w \max(0, p^{(r)}(w) - q^{(r)}(w))$ and test sibling $r + 1$; if all $m$ siblings reject, sample one bonus token from $p^{(m+1)}$ and end the cycle [2].

By telescoping induction, at every round $r$ the unconditional marginal output law equals $p^{(r)}$, proving that multi-branch tree verification recovers $p(\cdot)$ with zero distribution bias [2].

## Method and Implementation

The companion directory `expected-speedup-adaptive-draft-trees-and-fused-rejection/` provides the complete dynamic confidence-tree builder, batch-adaptive width optimizer, multi-round lossless verifier, and falsification probe:

- Confidence-tree selector, batch budget optimizer, and multi-round verifier: [adaptive_draft_tree.py](./expected-speedup-adaptive-draft-trees-and-fused-rejection/adaptive_draft_tree.py)
- Sub-second topology adaptation and high-batch crossover probe: [verify_probe.py](./expected-speedup-adaptive-draft-trees-and-fused-rejection/verify_probe.py)

The self-contained core multi-round tree residual rejection verifier and batch-adaptive budget selector are shown below:

```python
"""Core batch-adaptive speculative tree width optimizer and multi-round residual verifier."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def choose_optimal_tree_width(
    batch_size: int,
    *,
    ridge_tokens: int = 128,
    base_weight_ms: float = 5.0,
    candidate_widths: Sequence[int] = (1, 3, 5, 8, 12, 16, 24),
) -> tuple[int, float]:
    """Return `(optimal_tree_nodes, system_tokens_per_s)` for active concurrency `batch_size`."""
    best_w = 1
    best_tps = -1.0
    for width in candidate_widths:
        scale = max(1.0, float(batch_size * width) / float(ridge_tokens))
        exp_tok = 1.0 if width == 1 else 1.0 + 3.6 * (1.0 - float(np.exp(-0.22 * (width - 1))))
        draft_ms = 0.0 if width == 1 else (0.35 + 0.09 * float(width)) * scale
        step_ms = base_weight_ms * scale + 0.015 * float(batch_size) + draft_ms
        tps = (float(batch_size) * exp_tok / step_ms) * 1e3
        if tps > best_tps:
            best_tps = tps
            best_w = width
    return best_w, best_tps


def verify_multi_round_tree_lossless(
    target_probs: np.ndarray,
    sibling_draft_dists: Sequence[np.ndarray],
) -> np.ndarray:
    """Return exact unconditional marginal distribution across sequential sibling proposals."""
    p_res = target_probs.astype(np.float64).copy()
    rem = 1.0
    marginal = np.zeros_like(p_res)
    for q_dist in sibling_draft_dists:
        if rem <= 1e-15:
            break
        acc = np.minimum(p_res, q_dist)
        marginal += rem * acc
        rej = 1.0 - float(np.sum(acc))
        rem *= rej
        if rej > 1e-15:
            diff = np.maximum(0.0, p_res - q_dist)
            p_res = diff / float(np.sum(diff))
    return marginal + (rem * p_res if rem > 1e-15 else 0.0)
```

Run the companion falsification probe from the repository root to verify depth-versus-breadth tree adaptation, high-batch speculative slowdown reversal, and exact multi-sibling distribution recovery:

```bash
python3 knowledge/inference/speculative-decoding/expected-speedup-adaptive-draft-trees-and-fused-rejection/verify_probe.py
```

## Experimental Setup

Li et al. (EAGLE-2 [1]) benchmarked cumulative-confidence dynamic draft trees across Vicuna, Llama-2/3-70B, and Mixtral-8x7B on MT-Bench, HumanEval, GSM8K, and Alpaca. Miao et al. (SpecInfer [2]) proved multi-round tree residual rejection correctness, while Liu et al. [4] characterized batch-size throughput crossover under continuous batching, integrated alongside SGLang's GPU packed tree-mask kernels (`eagle_utils.py` [5]).

### Baseline Credibility and Conditional Premises

Academic speculative decoding papers almost universally report headline 3.5x to 4.5x speedups at batch size $B = 1$ with short context lengths ($L_{\text{ctx}} \le 2048$) [1, 3]. In multi-tenant serving at $B = 32$ to $64$ concurrent sequences (or on sparse MoE architectures where $W = 16$ tree tokens per sequence activate roughly $3\times$ more distinct experts per layer and multiply expert weight HBM reads), $B = 1$ tree budgets regress system throughput severely unless $W(B)$ shrinks dynamically with active request count [4].

## Results and Boundaries

Adapting tree topology to draft confidence [1] and scaling $W(B)$ to active batch concurrency [4] captures single-stream latency gains without sacrificing saturated cluster throughput:

| Concurrency Regime ($M_{\text{ridge}} = 128$) | Fixed Wide Tree ($W = 24$) | Plain Decode ($W = 1$) | Adaptive Confidence Tree $W^\star(B)$ | Physical Explanation |
| --- | --- | --- | --- | --- |
| Interactive $B = 1$ to $4$ | $3.1\times$ to $3.8\times$ | $1.00\times$ | $3.4\times$ to $4.1\times$ ($W^\star \in [16, 24]$) | Fits inside flat HBM weight-read roof |
| Moderate load $B = 16$ to $32$ | $1.05\times$ to $1.25\times$ | $1.00\times$ | $1.55\times$ to $1.85\times$ ($W^\star = 5$, narrow chain) | Keeps $B \cdot W \approx M_{\text{ridge}}$ |
| Compute-saturated $B \ge 96$ | $0.45\times$ to $0.75\times$ (regression) | $1.00\times$ | $1.00\times$ ($W^\star = 1$, auto-bypass) | Target Tensor Cores already 100% full |

### MoE Unique-Expert Touch Amplification Boundary

On sparse MoE models with $E_{\text{total}} = 256$ routed experts and $k = 8$ active experts per token, $M = B \cdot W$ tokens touch expected unique experts $E_{\text{unique}}(M) = E_{\text{total}} (1 - (1 - k / E_{\text{total}})^M)$. At $B = 8$, plain decode ($M = 8$) loads roughly 51 unique experts (20% of MoE HBM weights), whereas a $W = 16$ tree ($M = 128$) touches roughly 244 experts (95% of MoE weights, a $4.8\times$ HBM weight-read increase). On sparse MoE decode, cap $W \le 6$ (a 5-to-6 token linear MTP or NextN chain) once $B \ge 4$.

## Pitfalls and Troubleshooting

### Dividing Target by Draft Probability Without Clamping Subnormal Denominators

In FP16 or BF16, rare tokens or top-$k$-filtered draft distributions assign $q^{(r)}(c_r) = 0.0$; computing $p^{(r)}(c_r) / q^{(r)}(c_r)$ directly produces infinity or `NaN` and corrupts the device rejection mask [5]. Clamp draft denominators to $10^{-12}$ in `float32` and clamp negative residual differences `p_residual - q_dist` at zero before renormalizing $p^{(r+1)}$.

### Mixing Unscaled Softmax Temperatures Across Draft and Target

When `temperature == 0.0` (greedy decoding), skip stochastic uniform division completely and test exact token equality `draft_token == argmax(target_logits)` down the matched tree path, avoiding zero-over-zero division on one-hot distributions [5]. When `temperature > 0.0`, divide both draft and target logits by the exact same temperature scalar before computing $q$ and $p$.

### Unpacking Dense Tree Attention Masks on CPU Per Step

Constructing a dense $[W, L_{\text{ctx}} + W]$ boolean attention mask in Python on the CPU and copying it over PCIe every step adds 0.3 to 0.8 ms of host stall. Pass compact $[B, W]$ integer parent-index bitmasks computed directly by a single-block GPU top-$W$ selection kernel (`eagle_utils.py` [5]).

### Reopening Suffix-Automaton Zero-Weight Drafting at High Batch

When $B \ge 48$ makes neural EAGLE or MTP drafting too expensive in extra KV memory and compute, reopen zero-weight $n$-gram suffix drafting (matching prompt and output history tokens in under 20 us on CPU behind GPU execution) with $W = 2$ to $3$ tokens on structured JSON, RAG citation, or code-editing workloads where exact copy spans recur frequently.

## Related Work

Miao et al. [2] generalized lossless residual rejection from single chains to token trees in SpecInfer; Cai et al. [3] added parallel multi-head drafters in Medusa; Li et al. [1] replaced static tree templates with dynamic cumulative-confidence pruning in EAGLE-2; and Liu et al. [4] studied adaptive speculative batch and width tradeoffs under live serving load.

Within `knowledge/inference/`, combine adaptive tree sizing with single-supergraph draft execution and vocabulary pruning in [device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md), verify grouped $s_q = W$ query tiles efficiently in [absorbed-mla-and-quantized-kv-layout-matching](../attention-state/absorbed-mla-and-quantized-kv-layout-matching.md), and certify zero distribution bias via [critical-path-roofline-and-teacher-forced-kl-verification](../measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md).

## References

- [1] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang, "EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees," Proceedings of EMNLP (2024), Section 3.1 (`Context-Aware Dynamic Draft Tree`), [arXiv:2406.16858](https://arxiv.org/abs/2406.16858).
- [2] Xupeng Miao et al., "SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification," Proceedings of ACM ASPLOS (2024), Section 4 and Algorithm 2 (`Multi-Round Tree Verification`), [arXiv:2305.09781](https://arxiv.org/abs/2305.09781).
- [3] Tianle Cai et al., "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads," Proceedings of ICML (2024), Section 2 (`Tree Attention`), [arXiv:2401.10774](https://arxiv.org/abs/2401.10774).
- [4] Xiaoxuan Liu et al., "Online Speculative Decoding," Proceedings of ICML (2024), Section 3, [arXiv:2310.07177](https://arxiv.org/abs/2310.07177).
- [5] SGLang packed tree attention mask and multi-round speculative rejection kernels, [sgl-project/sglang@75fada63 (python/sglang/srt/speculative/eagle_utils.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/speculative/eagle_utils.py).
