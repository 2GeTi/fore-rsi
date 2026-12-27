<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Multi-Step Device-Cycle Draft Graphs and Frequency-Sorted Vocabulary Pruning Cut Speculative Overhead

Launching $K$ separate Python host steps and projecting hidden states across a 152,000-token vocabulary on every draft step makes multi-step speculative drafting nearly as slow as target decoding. Unrolling all $K$ autoregressive draft steps inside one device-resident graph cycle with device-side pointer advancement and pruning the draft language-modeling head to the top-$V_{\text{draft}}$ frequent tokens cuts draft latency by 2x to 4x while preserving target output distribution exactness.

## Motivation

Lightweight single-layer speculative drafters (EAGLE-3 [2] and DeepSeek Multi-Token Prediction [4]) shrink the draft backbone from over 60 layers down to 1 or 2 decoder layers. Once the draft transformer layer itself takes only 0.15 to 0.35 ms, two disproportionate fixed sinks dominate multi-step drafting cost [1, 5]:

1. Host-to-device step launch and synchronization: running a $K = 4$ or $K = 5$ step Python loop on the CPU either launches dozens of small eager kernels per draft step or forces CPU-GPU round-trips to advance token positions and KV cache slot indices between consecutive draft steps [5].
2. Full-vocabulary draft projection bandwidth: for hidden dimension $d = 4096$ and full vocabulary size $V = 152\,064$ in BF16, reading the draft projection matrix $W_{\text{head}} \in \mathbb{R}^{V \times d}$ streams 1.24 GiB of HBM per draft step (4.98 GiB across 4 steps), costing 0.40 to 0.90 ms per step and exceeding the runtime of the draft attention and FFN layer itself [1].

Because target-model speculative rejection sampling guarantees exact mathematical recovery of the target distribution $p_{\text{target}}(x)$ for arbitrary draft proposal distributions $q_{\text{draft}}(x)$ [3], restricting the draft head to a frequency-ranked subset of size $V_{\text{draft}} \ll V$ with deterministic `vocab_map` ID translation preserves lossless generation quality while slashing HBM reads proportionally to $V_{\text{draft}} / V$ [1].

## Applicability

Use multi-step device-cycle draft graphs [5] and frequency-pruned draft vocabularies [1] on EAGLE, MTP, or NextN speculative serving pipelines where $V \ge 64\,000$ and active batch size $B$ sits in the memory-bandwidth-bound decode regime ($B \le 64$), verifying $s_q = K + 1$ query tokens per sequence in one grouped target pass:

```text
Step 0 accepted token + hidden state --> Single K-step device supergraph (in-graph pos/slot advance)
                                     --> Pruned V_draft LM Head + int32 vocab_map[draft_id]
                                     --> Target s_q = K + 1 grouped verification (100% lossless)
```

Tune $V_{\text{draft}}$ against the target workload's cumulative token coverage curve: 16K to 32K tokens typically cover 94% to 98% of natural-language chat tokens [1], whereas multilingual or heavy hexadecimal and code-identifier workloads require 32K to 48K tokens (or a workload-warmed token union) so out-of-subset forced rejections do not erase the projection bandwidth savings.

## Principles and Analysis

### Lossless Speedup Equation Under Vocabulary-Pruned Acceptance Decay

Let $T_{\text{target}}(K + 1)$ denote target verification step latency on $s_q = K + 1$ query tokens per sequence, $T_{\text{layer}}^{\text{draft}}$ denote single-step draft backbone time, and $T_{\text{head}}(V') = \text{bytes}(V', d) / \beta_{\text{mem}} + \tau_{\text{head}}$ denote memory-bound draft head latency on active vocabulary size $V' \le V$ at effective HBM bandwidth $\beta_{\text{mem}}$ and launch floor $\tau_{\text{head}}$. Let $\tau_{\text{host}}$ denote per-step host dispatch bubble eliminated when device-graph fusion indicator $\mathbb{I}_{\text{fused}} \in \{0, 1\}$ equals 1 [5].

Suppose the full-vocabulary drafter achieves conditional token acceptance rate $\alpha_0 \in (0, 1)$, and restricting draft proposals to subset $\mathcal{S}_{V'} \subset \{0, \dots, V - 1\}$ retains probability mass coverage $c(V') = \mathbb{P}_{x \sim p_{\text{target}}}(x \in \mathcal{S}_{V'}) \in (0, 1]$ [1]. Because any target token $x \notin \mathcal{S}_{V'}$ has pruned draft probability $q_{V'}(x) = 0$ and rejects cleanly during verification (sampling from the residual distribution $(p_{\text{target}} - q_{V'})_+$ at zero accuracy loss [3]), the effective acceptance rate scales as $\alpha(V') \approx \alpha_0 \cdot c(V')$ [1]. Expected accepted output tokens per verification cycle across $K$ chained draft steps equal [3]:

$$
\Omega(\alpha, K) = \sum_{j=0}^K \alpha^j = \frac{1 - \alpha^{K+1}}{1 - \alpha}
$$

Dividing expected generated tokens $\Omega(\alpha_0 c(V'), K)$ by total cycle wall time yields net wall-clock throughput per sequence:

$$
R(V', K, \mathbb{I}_{\text{fused}}) = \frac{\Omega\big(\alpha_0 c(V'),\, K\big)}{T_{\text{target}}(K + 1) + K \Big(T_{\text{layer}}^{\text{draft}} + T_{\text{head}}(V') + (1 - \mathbb{I}_{\text{fused}})\tau_{\text{host}}\Big)}
$$

Comparing total cycle latency $T_{\text{cycle}}(V)$ against $T_{\text{cycle}}(V')$ gives the exact vocabulary-pruning breakeven condition: shrinking $V \to V'$ accelerates end-to-end serving if and only if the relative cycle-time reduction exceeds the relative acceptance-length drop [1]:

$$
\frac{K \big(T_{\text{head}}(V) - T_{\text{head}}(V') + \tau_{\text{host}}\big)}{T_{\text{cycle}}(V)} > 1 - \frac{\Omega\big(\alpha_0 c(V'), K\big)}{\Omega(\alpha_0, K)}
$$

Under Zipf's rank-frequency power law $p_{(r)} \propto r^{-s}$ with exponent $s \in [1.12, 1.20]$ on BPE tokenizers, keeping only the top $V' / V = 20\%$ most frequent tokens (32K out of 152K) retains $c(V') \approx 96.5\%$ of token mass while cutting draft head HBM traffic by 79% [1].

### In-Graph Device-Side Pointer Advancement Without CPU Sync

Standard CUDA Graph capture freezes scalar Python integers passed at capture time. To unroll $K$ autoregressive draft steps inside one captured device supergraph without returning to Python between step $j$ and step $j + 1$ [5]:

1. Store sequence lengths, token positions, and KV output cache slot indices strictly as persistent 1-D `int32` device tensors inside the shared graph buffer pool.
2. At the end of draft step $j \in \{0, \dots, K - 2\}$, launch a single-block fused device epilogue kernel that translates the local argmax token through `vocab_map`, increments device position and sequence-length tensors by 1 in place, and advances KV write slots within pre-reserved contiguous page locations (`EagleDraftCudaGraphRunner` [5]).

## Method and Implementation

The companion directory `device-cycle-graphs-and-draft-vocabulary-pruning/` contains the complete Zipf-calibrated speculative throughput optimizer, algebraic distribution invariance verifier, and heavy-tail falsification probe:

- Throughput optimizer and lossless pruned-vocabulary verifier: [draft_cycle_vocab.py](./device-cycle-graphs-and-draft-vocabulary-pruning/draft_cycle_vocab.py)
- Sub-second Zipf sweet-spot and heavy-tail sign-flip probe: [verify_probe.py](./device-cycle-graphs-and-draft-vocabulary-pruning/verify_probe.py)

The self-contained core cycle throughput evaluator and exact pruned-vocabulary marginal distribution verifier are shown below:

```python
"""Core pruned-vocabulary cycle throughput model and lossless residual rejection check."""

from __future__ import annotations

import numpy as np


def evaluate_pruned_cycle_tps(
    *,
    draft_vocab_size: int,
    draft_steps: int,
    base_acceptance: float,
    vocab_coverage: float,
    hidden_dim: int = 4096,
    hbm_bw_bytes_per_s: float = 2.0e12,
    target_verify_ms: float = 5.92,
    draft_layer_ms: float = 0.22,
) -> tuple[float, float]:
    """Return `(expected_tokens, tokens_per_second)` for a fused K-step device-cycle graph."""
    alpha = max(0.0, min(0.999, base_acceptance * vocab_coverage))
    expected_tokens = (1.0 - alpha ** (draft_steps + 1)) / (1.0 - alpha)
    head_ms = (float(draft_vocab_size * hidden_dim * 2) / hbm_bw_bytes_per_s) * 1e3 + 0.025
    cycle_ms = target_verify_ms + float(draft_steps) * (draft_layer_ms + head_ms)
    return expected_tokens, (expected_tokens / cycle_ms) * 1e3


def verify_pruned_draft_lossless(
    target_probs: np.ndarray,
    pruned_draft_probs: np.ndarray,
    vocab_map: np.ndarray,
) -> np.ndarray:
    """Return exact unconditional marginal distribution of pruned-vocabulary rejection sampling."""
    q_full = np.zeros_like(target_probs, dtype=np.float64)
    q_full[vocab_map] = pruned_draft_probs
    accepted = np.minimum(target_probs, q_full)
    reject_prob = 1.0 - float(np.sum(accepted))
    residual = np.maximum(0.0, target_probs - q_full)
    if reject_prob <= 1e-15:
        return accepted
    return accepted + reject_prob * (residual / float(np.sum(residual)))
```

Run the companion falsification probe from the repository root to verify both the 32K/152K speedup sweet spot and the heavy-tail rare-identifier sign-flip boundary:

```bash
python3 knowledge/inference/speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning/verify_probe.py
```

## Experimental Setup

Zhao et al. (FR-Spec [1]) and Li et al. (EAGLE-3 [2]) benchmarked frequency-ranked draft head slicing and multi-step CUDA-graphed draft loops on Qwen2.5 (152,064 tokens) and Llama-3 (128,256 tokens), integrated in SGLang's speculative EAGLE worker and multi-step draft graph runner [5].

### Baseline Credibility and Conditional Premises

Two physical premises govern FR-Spec vocabulary pruning gains [1]. First, draft head slicing pays off primarily at low-to-medium batch sizes ($B \in [1, 32]$) where the $V \times d$ matrix multiplication has arithmetic intensity $I \approx B < I_{\text{ridge}}$ and sits on the HBM bandwidth roof; at large batch sizes ($B \ge 128$) where the projection shifts onto the Tensor-Core compute roof or where target MoE verification consumes over 88% of cycle time, draft head share shrinks. Second, ranking `vocab_map` solely from English Wikipedia frequencies under-covers CJK, LaTeX math, or domain code identifiers; build `vocab_map` from the union of general pretraining frequencies and a warm token histogram from the target deployment domain [1].

## Results and Boundaries

Combining $K$-step device-cycle graph unrolling [5] with $V_{\text{draft}} = 32\,768$ frequency pruning [1] eliminates both host launch bubbles and 78.5% of draft head bandwidth:

| Draft Configuration ($V = 152\,064, K = 4$) | Draft Head HBM Read / Cycle | Host Launch Bubbles | Token Coverage $c(V')$ | Net Decode Speedup |
| --- | --- | --- | --- | --- |
| Eager Python loop + full 152K head | 4.98 GiB | $4 \times \tau_{\text{host}}$ | 100.0% | $1.00\times$ (speculative baseline) |
| Device-cycle graph + full 152K head | 4.98 GiB | 0 (1 supergraph) | 100.0% | $1.12\times$ to $1.18\times$ |
| Device-cycle graph + top-32K head (FR-Spec) | 1.07 GiB (-78.5%) | 0 (1 supergraph) | 95% to 97% | $1.32\times$ to $1.45\times$ |
| Over-pruned 4K head on heavy-tail UUID/code | 0.13 GiB (-97.3%) | 0 | Below 30% (collapses $\Omega$) | Below $0.85\times$ (net regression) |

### Crossover Against Target-Model Vocabulary-Parallel Sharding

When the draft model runs under Tensor Parallelism $TP = 4$ or $8$ where the full 152K `VocabParallelEmbedding` and output head are already sharded to 19K to 38K rows per GPU (finishing in under 0.10 ms plus one tiny collective over top local candidates), slicing further to 8K rows saves under 0.05 ms while risking coverage loss. Vocabulary pruning yields its largest net wins on unsharded single-GPU or data-parallel draft heads (such as 16-way data-parallel plus expert-parallel MoE deployments where every rank holds an unsharded draft head).

## Pitfalls and Troubleshooting

### Forgetting `vocab_map` Remapping Before Target Verification

When the pruned draft head emits a local argmax index $d_{\text{local}} \in [0, V_{\text{draft}} - 1]$, passing that index directly into target token embeddings without translating through `vocab_map` feeds mismatched token IDs to the target verifier whenever the subset is frequency-sorted rather than an identity prefix [1]. Translate `d_full = vocab_map[d_local]` inside the draft epilogue kernel before target embedding lookup, and scatter pruned probabilities into `q_full[vocab_map]` during stochastic rejection sampling [1, 3].

### Leaving Draft KV Slot Pointers Unrolled Back After Partial Rejection

If the $K = 4$ device-cycle graph writes speculative KV entries at positions $L + 1$ through $L + 4$ and target verification accepts only 2 draft tokens plus 1 bonus token (new verified length $L + 3$), the next cycle must overwrite slot $L + 4$ cleanly rather than advancing from $L + 5$ and leaving a corrupted KV hole at $L + 4$ [5]. Anchor every cycle's initial write offset explicitly to `verified_seq_len`.

### Desynchronizing Draft Cycle Graphs During Live Hot-Rebinding

Updating a draft attention kernel or `vocab_map` buffer without recapturing `EagleDraftCudaGraphRunner` replays stale frozen pointers [5] (see [in-process-binding-radius-hot-reload](../compiler-runtime/in-process-binding-radius-hot-reload.md)). Tear down and recapture draft cycle graphs in lockstep with target verification graphs.

### Reopening Dynamic Frequency Cache Updates on Domain Shifts

If live serving traffic shifts from English chat to Python or SQL code generation mid-day, a static boot-time 32K `vocab_map` can drop token coverage from 96% to 84%. Because the pruned draft head matrix occupies only 256 MiB at $32\,768 \times 4096$ in BF16, a background host thread can recompute the top-32K active token IDs from a sliding request-token histogram and copy gathered weight rows into the pre-allocated device slab in place without changing captured buffer addresses.

## Related Work

Leviathan, Kalman, and Matias [3] proved exact distribution-preserving speculative rejection sampling; Li et al. [2] introduced multi-step feature-level autoregressive drafting in EAGLE-3; DeepSeek-V3 [4] introduced native Multi-Token Prediction (MTP) heads; and Zhao et al. [1] formalized frequency-ranked draft head slicing in FR-Spec.

Within `knowledge/inference/`, size dynamic tree and step budgets alongside [expected-speedup-adaptive-draft-trees-and-fused-rejection](../speculative-decoding/expected-speedup-adaptive-draft-trees-and-fused-rejection.md), match captured batch buckets with [workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md), and verify output distribution parity via [critical-path-roofline-and-teacher-forced-kl-verification](../measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md).

## References

- [1] Weilin Zhao et al., "FR-Spec: Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative Sampling," Section 3 (`Frequency-Ranked Speculative Sampling`), [arXiv:2502.14856](https://arxiv.org/abs/2502.14856) (2025).
- [2] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang, "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test," Section 3, [arXiv:2503.01840](https://arxiv.org/abs/2503.01840) (2025).
- [3] Yaniv Leviathan, Matan Kalman, and Yossi Matias, "Fast Inference from Transformers via Speculative Decoding," Proceedings of ICML, PMLR 202, pp. 19274-19286 (2023), Theorem 1 and Equation 1, [arXiv:2211.17192](https://arxiv.org/abs/2211.17192).
- [4] DeepSeek-AI, "DeepSeek-V3 Technical Report," Section 2.2 (`Multi-Token Prediction`), [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) (2024).
- [5] SGLang speculative EAGLE worker and multi-step draft CUDA-graph runner, [sgl-project/sglang@75fada63 (eagle_worker_v2.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/speculative/eagle_worker_v2.py) and [sgl-project/sglang@75fada63 (eagle_draft_cuda_graph_runner.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py).
