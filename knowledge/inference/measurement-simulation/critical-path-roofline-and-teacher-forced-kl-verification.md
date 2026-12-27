<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Teacher-Forced Forward KL Divergence and Stage-Separated Roofline Attribution Certify Lossless Serving Optimizations

Comparing free-running greedy token strings overreacts to benign floating-point tie flips at a single bifurcating token while missing probability-mass corruption on non-argmax logits. Evaluating teacher-forced full-distribution forward KL divergence $\mathrm{KL}(p_{\text{ref}} \,\|\, p_{\text{cand}})$ alongside prefill-versus-decode Roofline decomposition certifies numerical fidelity in seconds and pinpoints true throughput bottlenecks.

## Motivation

Inference optimization campaigns move rapidly across low-bit quantization, custom attention kernels, communication overlap, and speculative verification. Two faulty verification habits repeatedly either block valid kernels or let broken kernels slip into production:

1. Autoregressive greedy string matching: when two top candidate tokens sit separated by $10^{-5}$ in BF16 log-probability, changing reduction tree associativity in a valid fused FlashAttention or Split-K GEMM flips token 7 between near-tied words and causes tokens 8 through 512 to diverge completely (0% string suffix match on a sound kernel). Conversely, a buggy speculative rejection or softmax temperature mask that crushes probability mass on ranks 2 through 50 while leaving rank-1 `argmax` untouched passes 100% of greedy string checks while ruining stochastic sampling diversity and pass@k [1, 4].
2. Blended throughput attribution: reporting a single blended `output_tok/s` figure without separating Time-To-First-Token (TTFT, compute-bound prefill) from Time-Per-Output-Token (TPOT, memory and collective-bound decode) [2, 3] hides when an edit speeds up prefill by 15% while regressing decode TPOT by 8%.

## Applicability

Run teacher-forced forward KL verification and stage-separated prefill/decode Roofline attribution on every kernel, quantization, graph-capture, or collective modification before launching multi-minute end-to-end load tests:

```text
Frozen golden token trajectory y_1..y_L + reference logprobs log p_ref(t, :)
  --> 1. Single teacher-forced forward pass on candidate -> log p_cand(t, :) across all L positions
  --> 2. Assert mean & P99 KL(p_ref || p_cand) <= tau_dtype AND margin-aware top-1 agreement
  --> 3. Attribute prefill (compute roof) vs decode (HBM + collective roof) critical-path sinks
```

Match KL tolerances to physical precision: $\mathrm{KL}_{\text{mean}} \le 2 \times 10^{-5}$ (and $\mathrm{KL}_{\max} \le 5 \times 10^{-4}$) for lossless BF16 or FP16 kernel, graph, or collective rewrites; $\mathrm{KL}_{\text{mean}} \le 3 \times 10^{-3}$ for FP8 or W8A8 block quantization; and $\mathrm{KL}_{\text{mean}} \le 1.5 \times 10^{-2}$ for W4A16 or MXFP4 weight quantization paired with downstream task evaluations [4].

## Principles and Analysis

### Why Teacher-Forced Forward KL Solves Both Tie-Flip Fragility and Non-Argmax Blindness

Feed a fixed reference token sequence $x_{1:L}$ in one parallel forward pass of length $L$ (under 50 ms on GPU for $L = 2048$) into both the reference model and the candidate engine, recording log-distributions $\ln p_{\text{ref}}(\cdot \mid x_{1:t})$ and $\ln p_{\text{cand}}(\cdot \mid x_{1:t})$ over vocabulary size $V$ at every position $t \in \{1, \dots, L - 1\}$:

$$
\mathrm{KL}_t(p_{\text{ref}} \,\|\, p_{\text{cand}}) = \sum_{v=1}^V p_{\text{ref}}(v \mid x_{1:t}) \Big(\ln p_{\text{ref}}(v \mid x_{1:t}) - \ln p_{\text{cand}}(v \mid x_{1:t})\Big) \ge 0
$$

Compare teacher-forced $\mathrm{KL}_t$ against greedy rollout string matching across three recurring edge cases:

| Edge Case | Free-Running Greedy Rollout | Teacher-Forced $\mathrm{KL}_t(p_{\text{ref}} \,\|\, p_{\text{cand}})$ | Physical Truth |
| --- | --- | --- | --- |
| Valid Split-K BF16 rounding shifts a $10^{-5}$ near-tie at $t = 7$ | Diverges on $t = 8\dots 512$ (false failure) | $\mathrm{KL}_7 \approx 10^{-10}$, stays aligned on $t = 8\dots 512$ | Sound BF16 associativity |
| Broken rank-2..50 mask leaving rank-1 intact | 100% greedy match (false pass) | $\mathrm{KL}_t > 0.08$ nats flags probability corruption | Broken sampling / speculative law |
| Uninitialized padding / KV bleed at batch=16 [1] | Invisible on single-prompt smoke check | Batch-16 vs Batch-1 $\mathrm{KL} > 0.05$ catches bleed | Memory race / stride bug |

By Pinsker's inequality [5], bounding $\mathrm{KL}(p_{\text{ref}} \,\|\, p_{\text{cand}}) \le \epsilon$ simultaneously bounds total variation distance across every sampling event $A \subseteq \{1, \dots, V\}$ by $\|p_{\text{ref}} - p_{\text{cand}}\|_{\mathrm{TV}} \le \sqrt{\frac{1}{2}\epsilon}$. To avoid storing full `[L, 152064]` reference tensors on disk (1.2 GiB per sequence), store the reference top-$M$ ($M = 64$ or 128) token IDs and log-probabilities plus the exact lumped residual mass $p_{\text{tail}} = 1 - \sum_{j=1}^M p_{(j)}$, computing $\mathrm{KL}_t$ to within $10^{-7}$ in kilobytes.

### Stage-Separated Prefill and Decode Roofline Bounds

End-to-end request time for $L_{\text{in}}$ prompt tokens and $L_{\text{out}}$ generated tokens decomposes into prefill plus $L_{\text{out}} - 1$ decode steps [2, 3]:

$$
T_{\text{req}} = \mathrm{TTFT}(L_{\text{in}}, B_{\text{prefill}}) + (L_{\text{out}} - 1)\,\mathrm{TPOT}(L_{\text{ctx}}, B_{\text{decode}})
$$

With peak compute $\pi_{\text{peak}}$, sustained HBM bandwidth $\beta_{\text{mem}}$, active parameters $P_{\text{active}}$, attention width $d_{\text{attn}}$ across $N_{\text{layers}}$ layers, unique touched weight bytes $S_{\text{weights}}(B)$, per-sequence KV bytes $S_{\text{KV}}(L_{\text{ctx}})$, and non-overlapped collective time $T_{\text{comm}}^{\text{excl}}$, stage floor latencies satisfy:

$$
T_{\text{prefill}}^{\text{floor}} = \frac{2 P_{\text{active}} L_{\text{in}} + 4 N_{\text{layers}} d_{\text{attn}} L_{\text{in}}^2}{\pi_{\text{peak}}} + T_{\text{comm}}^{\text{excl}}
$$

$$
T_{\text{decode}}^{\text{floor}}(B) = \max\left(\frac{B \cdot 2 P_{\text{active}}}{\pi_{\text{peak}}},\; \frac{S_{\text{weights}}(B) + B \cdot S_{\text{KV}}(L_{\text{ctx}})}{\beta_{\text{mem}}}\right) + T_{\text{comm}}^{\text{excl}}
$$

## Method and Implementation

The companion directory packages the top-$M$-plus-tail teacher-forced KL auditor and stage-separated prefill/decode Roofline model in [kl_and_roofline.py](./critical-path-roofline-and-teacher-forced-kl-verification/kl_and_roofline.py) alongside its sub-second falsification probe in [verify_probe.py](./critical-path-roofline-and-teacher-forced-kl-verification/verify_probe.py). The core top-$M$-plus-tail KL calculator runs in FP64 without materializing gigabyte reference files:

```python
from __future__ import annotations

import numpy as np


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))


def teacher_forced_top_m_kl(
    reference_logits: np.ndarray,
    candidate_logits: np.ndarray,
    *,
    top_m: int = 64,
) -> np.ndarray:
    """Compute per-token forward `KL(p_ref || p_cand)` via top-M indices plus lumped tail mass."""
    seq_len, vocab = reference_logits.shape
    m_eff = min(top_m, vocab)
    ref_logp = _log_softmax(reference_logits.astype(np.float64))
    cand_logp = _log_softmax(candidate_logits.astype(np.float64))
    top_idx = np.argpartition(ref_logp, -m_eff, axis=1)[:, -m_eff:]
    rows = np.arange(seq_len)[:, None]
    p_top_log, q_top_log = ref_logp[rows, top_idx], cand_logp[rows, top_idx]
    p_top, q_top = np.exp(p_top_log), np.exp(q_top_log)
    kl_top = np.sum(p_top * (p_top_log - q_top_log), axis=1)
    p_tail = np.clip(1.0 - np.sum(p_top, axis=1), 0.0, 1.0)
    q_tail = np.clip(1.0 - np.sum(q_top, axis=1), 1e-15, 1.0)
    tail_term = np.where(p_tail > 1e-14, p_tail * np.log(np.maximum(p_tail, 1e-15) / q_tail), 0.0)
    return np.maximum(0.0, kl_top + tail_term)
```

Run the standalone falsification probe to confirm that benign $10^{-5}$ BF16 tie flips pass at $\mathrm{KL} < 10^{-6}$, non-argmax tail corruption fails immediately at $\mathrm{KL} > 0.15$ despite 100% greedy match, and stage-separated Roofline attribution isolates HBM-bound decode from compute-bound prefill:

```bash
python3 knowledge/inference/measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification/verify_probe.py
```

## Experimental Setup

Teacher-forced KL divergence is the primary numerical certification metric across `llama.cpp` quantization evaluations [4] and RSInfer's startup numerical-parity gate [1] (where captured batch-bucket logit checks caught a 1% shared-memory race missed by single-prompt greedy runs). Stage-separated TTFT and TPOT Roofline modeling follows Splitwise [3] and Sarathi-Serve [2].

### Baseline Credibility and Conditional Premises

Two operational bugs can escape a single-sequence ($B = 1$) teacher-forced forward pass. First, shared-memory races, Split-KV workspace overwrites, and block-table indexing bugs surface only when $B > 1$ heterogeneous-length sequences execute concurrently inside captured CUDA Graph buckets [1]. Always run teacher-forced KL verification across mixed-length batches ($B \in \{1, 8, 32\}$, comparing sequence $i$'s logits at $B = 32$ against sequence $i$'s reference logits at $B = 1$). Second, on MoE models, tiny BF16 shifts right on a router top-$k$ boundary legitimately flip 1 of 8 experts on under 0.2% of tokens; gate MoE kernels on `(mean_kl, p99_kl)` rather than single-token `max_kl`.

## Results and Boundaries

Pairing batch-varied teacher-forced KL with separated TTFT and TPOT Roofline attribution catches silent regressions in sub-second runs:

| Verification Method | Runtime on 2048 Tokens | False Failure on $10^{-5}$ BF16 Tie? | Catches Rank-2..50 Sampling Bug? | Catches Batch-32 Cross-Request Bleed? |
| --- | --- | --- | --- | --- |
| Single-prompt greedy rollout | 8 to 25 s (2048 serial steps) | Yes (cascades after 1 flip) | No (blind to non-argmax mass) | No ($B = 1$ only) |
| Benchmark accuracy (GSM8K 200q) | 3 to 15 minutes | No | Partial (noisy $\pm 1.5\%$ binomial) | Hard to localize |
| Multi-batch teacher-forced top-64 KL [1, 4] | $<0.3$ s (1 parallel prefill) | No ($\mathrm{KL} \approx 10^{-10}$ on ties) | Yes ($\mathrm{KL} > 0.05$ immediately) | Yes ($B=32$ vs $B=1$ per-token diff) |

### Crossover When Lossy Algorithmic Changes Require End-to-End Task Evaluation

Teacher-forced KL compares token-by-token conditional distributions over an identical tokenizer and target checkpoint. When an algorithmic modification intentionally alters the output distribution (such as relaxed Medusa approximate acceptance thresholds), $\mathrm{KL}(p_{\text{ref}} \,\|\, p_{\text{cand}})$ is intentionally positive; pair KL drift caps with paired Common Random Numbers task accuracy evaluations.

## Pitfalls and Troubleshooting

### Computing Perplexity Delta Alone Instead of KL Divergence

Checking only that corpus perplexity stayed within 0.01 of baseline perplexity lets positive and negative logit errors cancel out across tokens [4]. By Gibbs' inequality, $\mathrm{KL}_t(p_{\text{ref}} \,\|\, p_{\text{cand}}) \ge 0$ at every position $t$, preventing cross-token error cancellation.

### Evaluating `p * log(p / q)` in FP16 or BF16

Computing `softmax` and `log` in BF16 underflows tail probabilities to zero (producing $0 \times (-\infty) = \mathrm{NaN}$) and truncates $1 - \sum p$ at $3.9 \times 10^{-3}$ machine epsilon, manufacturing spurious $10^{-3}$ KL noise floors. Cast reference and candidate logits to 32-bit or 64-bit floating point (`float64`) prior to `_log_softmax`.

### Testing Speculative Decode Edits With Prefill Forward Alone

A bug inside the multi-token speculative verification path ($s_q = 6$ grouped FlashMLA verify or draft rejection sampling) never executes during a standard prefill pass. Feed the fixed teacher-forced trajectory in $s_q$-token chunks directly through the captured `TARGET_VERIFY` runner so the active production graph executes.

### Reopening Sublayer Tensor Capture-Replay for Fast Kernel Iteration

Once `attribute_prefill_decode_roofline` isolates a specific critical-path operator (such as a fused MoE kernel running at 4.2 ms per step and 38% Roofline utilization), dump real layer input tensors once to local scratch storage so inner kernel edits benchmark and verify Frobenius parity in 50 ms before triggering 5-second server hot-rebinding.

## Related Work

Pinsker's inequality [5] connects KL divergence to total variation bounds; `llama.cpp` [4] established teacher-forced KL divergence over perplexity alone for low-bit quantization grading; and Sarathi-Serve [2] and Splitwise [3] formalized prefill-versus-decode Roofline separation.

Within `knowledge/inference/`, run this KL parity gate automatically after every live swap in [in-process-binding-radius-hot-reload](../compiler-runtime/in-process-binding-radius-hot-reload.md), certify quantized formats from [outlier-rotation-and-hessian-aware-block-quantization](../quantization/outlier-rotation-and-hessian-aware-block-quantization.md), and verify lossless speculative rejection implementations from [expected-speedup-adaptive-draft-trees-and-fused-rejection](../speculative-decoding/expected-speedup-adaptive-draft-trees-and-fused-rejection.md).

## References

- [1] RSInfer: Rethinking Inference Infrastructure When AI Agents Become the Systems Engineers (2026), Section 6.3 startup numerical-parity checks across captured batch buckets. [arXiv:2612.05815](https://arxiv.org/abs/2612.05815)
- [2] Amey Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve," Proceedings of USENIX OSDI, pp. 117-134 (2024). [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)
- [3] Pratyush Patel et al., "Splitwise: Efficient Generative LLM Inference Using Phase Splitting," Proceedings of ACM/IEEE ISCA (2024). [arXiv:2311.18677](https://arxiv.org/abs/2311.18677)
- [4] llama.cpp Teacher-Forced KL-Divergence Quantization Evaluation Tool (`llama-perplexity --kl-divergence`). [ggml-org/llama.cpp@525dba56](https://github.com/ggml-org/llama.cpp/tree/525dba56)
- [5] Igal Sason and Sergio Verdú, "$f$-Divergence Inequalities," IEEE Transactions on Information Theory, Vol. 62, No. 11, pp. 5973-6006 (2016), Section III Pinsker total-variation bound. [arXiv:1508.00335](https://arxiv.org/abs/1508.00335)
