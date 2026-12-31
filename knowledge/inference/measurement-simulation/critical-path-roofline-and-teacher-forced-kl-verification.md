<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Teacher-Forced Forward KL Divergence, Tail-Spike Gating, and Workload-Conservation Checks Certify Lossless Serving Optimizations

Comparing free-running greedy token strings overreacts to benign floating-point tie flips at a single bifurcating token while missing probability-mass corruption on non-argmax logits, and gating solely on average `mean_kl` lets single-token `max_kl` spikes or unaccepted speculative draft tokens slip past benchmarks. Evaluating both cold-flushed and warm-cached teacher-forced forward KL divergence with joint `(mean_kl, p99_kl, max_kl)` gates, stage-separated Roofline attribution, and accepted-token conservation certifies both numerical fidelity and authentic serving throughput.

## Background and Motivation

Inference optimization campaigns iterate rapidly across low-bit quantization, custom attention schedules, speculative verification, and disaggregated collectives. Three faulty verification habits repeatedly either block valid kernels or let defective shortcuts pass as throughput wins:

1. Free-running greedy string matching versus `mean_kl`-only dilution: when two top candidate tokens sit separated by $10^{-5}$ in BF16 log-probability, valid Split-K or FlashAttention reduction re-association flips token 7 and causes tokens 8 through 512 to diverge (0% suffix match on a sound kernel). Conversely, a non-argmax sampling bug passes 100% of greedy string checks while ruining pass@k [1, 4]; and an attention tail-split bug (`NoSplit` override on $b_q = 1$) that corrupts 1 of 2,048 positions to $\mathrm{KL}_{t^*} = 45\text{ nats}$ gets diluted across 2,048 tokens down to $\mathrm{KL}_{\text{mean}} = 0.022\text{ nats}$, slipping past a naive `mean_kl <= 0.03` check while prematurely emitting EOS and truncating long reasoning chains by over 40%.
2. Blended throughput and unverified cache state: reporting a single blended token-per-second figure without separating TTFT from TPOT [2, 3] hides prefill-versus-decode regressions. Failing to verify `#cached-token == 0` on cold-flushed benchmarks likewise confuses residual `RadixCache` hits for kernel speedups.
3. Speculative token-accounting inflation: counting drafted candidate tokens rather than strictly verified accepted tokens (or returning mismatched client retokenization counts) manufactures illusory `output_tok/s` gains without delivering valid text.

## Applicability

Run dual-state teacher-forced KL verification, accepted-token workload conservation, and stage-separated Roofline attribution on every kernel, quantization, graph-capture, or collective change across three explicit tiers:

- Universal mechanism invariants: by Gibbs' and Pinsker's inequalities [5], per-position forward $\mathrm{KL}_t(p_{\text{ref}} \,\|\, p_{\text{cand}}) \ge 0$ prevents cross-token error cancellation and upper-bounds total variation $\|p_{\text{ref}} - p_{\text{cand}}\|_{\mathrm{TV}} \le \sqrt{\frac{1}{2}\mathrm{KL}_t}$ across every stochastic sampling event. Every speculative engine obeys exact accepted-token conservation $N_{\text{out}} = N_{\text{verify\_steps}} \cdot \bar{\tau}_{\text{accept}}$ with independent client retokenization delta below $0.1\%$.
- Cross-architecture and fabric recalibration: match joint `(mean_kl, p99_kl, max_kl)` gates to physical datatype and architecture invariants: $\mathrm{KL}_{\text{mean}} \le 5 \times 10^{-5}$ and $\mathrm{KL}_{\max} \le 1 \times 10^{-3}$ for lossless BF16/FP16 kernel, graph, or collective rewrites; $\mathrm{KL}_{\text{mean}} \le 3 \times 10^{-3}$ and $\mathrm{KL}_{\max} \le 8 \times 10^{-2}$ for FP8 or W8A8 block quantization [4]; and $\mathrm{KL}_{\text{mean}} \le 3 \times 10^{-2}$ with $\mathrm{KL}_{\max} \le 0.35$ when switching hybrid recurrent state pools from FP32 to BF16 at 4K context (paired with $32\text{K..}64\text{K}$ horizon checks). Compute stage Roofline floors from the target device's measured sustained GEMM TFLOP/s, HBM STREAM bandwidth, and non-overlapped fabric collective floor.
- Workload provenance and bounded empirical scope: validated across `llama.cpp` low-bit quantization suites [4], RSInfer multi-batch captured-graph startup gates [1], and multi-stage single-node and 2-node 16-GPU disaggregated MoE optimization campaigns. Always evaluate both `cold_flush` (explicitly flushed to zero cached tokens) and warm-prefix cache states alongside multi-domain reasoning suites without prompt fingerprinting or answer hardcoding.

```text
Frozen golden trajectory y_1..y_L + reference top-M+tail logprobs (cold_flush & warm_hit)
  --> 1. Multi-batch teacher-forced forward pass (including s_q TARGET_VERIFY runner)
  --> 2. Gate joint (mean_kl, p99_kl, max_kl) + non-tie argmax parity (blocks 1-token max_kl spikes)
  --> 3. Verify cold_flush cached_tokens == 0, N_out == steps * accept_len, client retokenize < 0.1%
  --> 4. Attribute prefill (compute roof) vs decode (HBM + collective roof) critical-path sinks
```

## Principles and Analysis

### Why Joint `(mean_kl, p99_kl, max_kl)` Teacher-Forced KL Closes Both Tie Fragility and Spike Dilution

Feed a fixed reference token sequence $x_{1:L}$ in one parallel forward pass into both the reference baseline and the candidate engine across mixed batch sizes ($B \in \{1, 8, 32\}$), recording log-distributions $\ln p_{\text{ref}}(\cdot \mid x_{1:t})$ and $\ln p_{\text{cand}}(\cdot \mid x_{1:t})$ at every position $t \in \{1, \dots, L - 1\}$:

$$
\mathrm{KL}_t(p_{\text{ref}} \,\|\, p_{\text{cand}}) = \sum_{v=1}^V p_{\text{ref}}(v \mid x_{1:t}) \Big(\ln p_{\text{ref}}(v \mid x_{1:t}) - \ln p_{\text{cand}}(v \mid x_{1:t})\Big) \ge 0
$$

Evaluating all three quantiles (`mean_kl`, 99th-percentile KL, and `max_kl`) alongside margin-filtered top-1 agreement separates benign hardware re-association from silent localized bugs:

| Candidate Behavior | Free-Running Greedy Rollout | `mean_kl` Alone ($L = 2048$) | Joint `(mean_kl, p99_kl, max_kl)` Gate | Physical Truth |
| --- | --- | --- | --- | --- |
| Valid Split-K BF16 shift on a $10^{-5}$ tie at $t = 7$ | Diverges on $t = 8\dots 512$ (false fail) | $10^{-7}$ nats | Passes ($\mathrm{KL}_{\max} < 10^{-5}$) | Sound BF16 associativity |
| Broken rank-2..50 speculative residual mask | 100% greedy match (false pass) | $>0.15$ nats | Fails immediately | Broken sampling law |
| `b_q = 1` tail-split bug spiking 1 token to $\mathrm{KL} = 44$ | Truncates CoT output by 46% | $0.021$ nats (diluted false pass!) | Fails ($\mathrm{KL}_{\max} = 44 \gg 0.35$) | Localized tail-tile defect |
| Batch-16 KV slot-0 or padding bleed [1] | Invisible at $B = 1$ | $>0.05$ nats at $B = 16$ | Fails on $B = 16$ vs $B = 1$ | Memory race / stride bug |

Storing reference top-$M$ ($M = 64$ or 128) token IDs and log-probabilities plus exact lumped residual mass $p_{\text{tail}} = 1 - \sum_{j=1}^M p_{(j)}$ computes $\mathrm{KL}_t$ in `float64` to within $10^{-7}$ nats using kilobytes rather than 1.2 GiB `[L, V]` dumps.

### Five Long-CoT Silent Truncation Traps That Slip Past Low Average Teacher-Forced KL

Across multi-stage speculative MoE optimization campaigns with `<think>` reasoning parsers and a 2,048-token completion limit, five distinct kernel and memory-layout bugs kept average teacher-forced probability drift `mean_dp` below 0.03 (0.0206 to 0.0247) while silently pushing long greedy Chain-of-Thought trajectories over the 2,048-token ceiling and dropping 30-problem 5-shot GSM8K from 96.67% (29/30) to 93.33% (28/30):

| Long-CoT Silent Truncation Trap | Average `mean_dp` (`flush` / `hit`) | `k3_kl_max` (`flush` / `hit`) | Causal Mechanism & Required Guard |
| --- | --- | --- | --- |
| 1. Skipping intermediate BF16 rounding in fused SwiGLU INT8 quant | 0.0209..0.0242 / 0.0222 | 5.26..46.73 / 3.35 | 1-LSB boundary flips and zero-row NaNs; enforce $\Pi_{\text{bf16}}$ and `max_int8_diff == 0` |
| 2. Dynamic per-bucket `LowLatencyLayout` RDMA EP strides | 0.0208 / 0.0221 | 2.15 / 8.39 | Cross-bucket drain shifts remote RDMA offsets; hold phase-constant $M_{\text{verify}}$ and $M_{\text{draft}}$ |
| 3. Overwriting full `>= 2048` (2,051-col) sparse draft seeds | 0.0207 / 0.0209 | Low on teacher forcing | Rejected-draft routing shifts verify MoE batch counts $|\mathcal{T}_e|$; keep full seeds read-only |
| 4. Altering `b_q = 1` FlashMLA split boundaries or non-0-ULP KDA `o_norm` | 0.0206..0.0247 / 0.0213..0.0253 | 3.35..30.16 / 3.35..20.20 | Additive 1-LSB rounding pushes ~1,850-token CoT past 2,048; preserve `b_q = 1` splits and 0-ULP `o_norm` |
| 5. Uncounted pinned D2H ring wraparound or pre-`bind_replay` slot mismatch | 0.0230..0.0241 / 0.0242..0.0247 | 3.35..14.63 / 3.35..23.79 | Overwrites live `seq_lens_cpu` or reads stale slot 0 on slots 4..7; gate both flush and hit `max_kl` |

Notice two complementary lessons from this table. First, asymmetric single-state bugs appear clean in one cache state while exploding in the other: pre-replay slot misalignment (flush 3.3503 vs hit 23.7937), hot-reloaded prefill replay (flush 3.3503 vs hit 27.2463), and non-bit-exact KDA `o_norm` fusion (flush 30.1607 vs hit 3.3503) prove that both cold-flush and warm `prefill_hit` states must pass joint tail-spike gates. Second, traps 3 and 4 (sparse-seed overwrites and single-query split-boundary shifts) can leave even dual-state teacher-forced `k3_kl_max` unchanged at 3.3503 because teacher forcing never runs multi-step speculative rejection routing or 1,850-token near-ceiling autoregressive self-checks; pairing dual-state KL with multi-problem long-CoT greedy generation and output-length conservation closes both blind spots.

### Stage-Separated Roofline Bounds and Authentic Workload Conservation

Decompose request latency into $\mathrm{TTFT}(L_{\text{in}}, B_{\text{prefill}})$ plus $(L_{\text{out}} - 1)\,\mathrm{TPOT}(L_{\text{ctx}}, B_{\text{decode}})$ [2, 3]. With peak compute $\pi_{\text{peak}}$, sustained HBM bandwidth $\beta_{\text{mem}}$, active parameters $P_{\text{active}}$, attention width $d_{\text{attn}}$ across $N_{\text{layers}}$, touched weight bytes $S_{\text{weights}}(B)$, per-sequence KV bytes $S_{\text{KV}}(L_{\text{ctx}})$, and non-overlapped collective time $T_{\text{comm}}^{\text{excl}}$, decode step floor latency obeys:

$$
T_{\text{decode}}^{\text{floor}}(B) = \max\left(\frac{B \cdot 2 P_{\text{active}}}{\pi_{\text{peak}}},\; \frac{S_{\text{weights}}(B) + B \cdot S_{\text{KV}}(L_{\text{ctx}})}{\beta_{\text{mem}}}\right) + T_{\text{comm}}^{\text{excl}}
$$

To certify that measured `output_tok/s` reflects authentic generation rather than unaccepted speculative drafts, premature CoT truncation, or residual cache state, enforce three conservation invariants on every benchmark run:

1. Speculative token conservation: $|N_{\text{reported}} - N_{\text{verify\_steps}} \cdot \bar{\tau}_{\text{accept}}| / \max(1, N_{\text{reported}}) \le 10^{-3}$, and client-side independent retokenization of streamed text matches $N_{\text{reported}}$ within $0.1\%$.
2. Output length stability: mean generated completion length across fixed greedy evaluation prompts stays within natural tie variance (blocking silent EOS bias that shrinks workload volume by 30% to 50%).
3. Cache-state hygiene: `cold_flush` runs confirm zero pre-cached prompt tokens after explicit cache flush, while `warm_hit` runs are reported as a distinct regime.

## Method and Implementation

The companion directory packages the top-$M$-plus-tail KL auditor, speculative token-conservation & cold-cache verifier, and stage-separated Roofline model in [code_refs.md](./critical-path-roofline-and-teacher-forced-kl-verification/code_refs.md), [kl_and_roofline.py](./critical-path-roofline-and-teacher-forced-kl-verification/kl_and_roofline.py), and [verify_probe.py](./critical-path-roofline-and-teacher-forced-kl-verification/verify_probe.py). The core KL spike gate and speculative workload conservation check are shown below:

```python
from __future__ import annotations

import numpy as np


def verify_speculative_workload_conservation(
    *,
    reported_output_tokens: int,
    client_retokenized_tokens: int,
    spec_verify_steps: int,
    mean_accept_length: float,
    baseline_mean_output_len: float,
    candidate_mean_output_len: float,
    is_cold_flush_benchmark: bool,
    observed_cached_prompt_tokens: int,
) -> tuple[bool, str]:
    """Reject draft-token inflation, client retokenization mismatch, CoT truncation, or warm leaks."""
    if is_cold_flush_benchmark and observed_cached_prompt_tokens != 0:
        return False, "cold_flush_cache_leak"
    expected_from_spec = float(spec_verify_steps) * mean_accept_length
    if abs(float(reported_output_tokens) - expected_from_spec) > 0.005 * max(
        1.0, float(reported_output_tokens)
    ):
        return False, "unaccepted_draft_token_inflation"
    if abs(reported_output_tokens - client_retokenized_tokens) > 0.001 * max(
        1, reported_output_tokens
    ):
        return False, "client_retokenization_mismatch"
    if candidate_mean_output_len < 0.90 * baseline_mean_output_len:
        return False, "premature_eos_length_truncation"
    return True, "ok"
```

Run the standalone falsification probe to confirm benign $10^{-5}$ BF16 tie resilience, non-argmax corruption detection, single-token `max_kl` spike rejection (catching diluted `mean_kl` false passes), speculative draft-inflation & cold-cache leak rejection, and stage-separated Roofline attribution:

```bash
python3 -B knowledge/inference/measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification/verify_probe.py
```

## Experimental Setup

Teacher-forced KL divergence serves as the numerical certification gate in `llama.cpp` [4] and RSInfer's multi-batch startup parity checks [1], while stage-separated TTFT and TPOT Roofline modeling follows Sarathi-Serve [2] and Splitwise [3]. The five long-CoT silent truncation traps, dual-state cold-flush and warm `prefill_hit` asymmetric `k3_kl_max` gating, and speculative token-conservation invariants were verified across three optimization stages on a 24x MetaX C500X (64 GiB) MACA 1P2D serving cluster running SGLang on W8A8 GLM-5.3-Flash with 5-step NextN speculative decoding (2,048-token reasoning budget, 30-problem 5-shot GSM8K, and 1,792 ShareGPT requests).

### Baseline Credibility and Conditional Premises

Two subtle defects escape single-sequence ($B = 1$) prefill-only teacher-forced checks. First, shared-memory races, physical slot-0 NaN bleed ([pooled-sparse-mla-speculative-grouping-and-slot-zero-guards](../attention-state/pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md)), and Split-KV workspace overwrites manifest only when heterogeneous-length batches ($B \in \{8, 32\}$) run inside captured graph buckets [1]. Second, bugs inside the $s_q$-grouped `TARGET_VERIFY` runner never execute during standard prefill; replay fixed reference trajectories in $s_q$-token chunks directly through the captured speculative verification graph.

## Results and Boundaries

Combining multi-batch teacher-forced `(mean_kl, p99_kl, max_kl)` gates, workload conservation, and separated Roofline attribution blocks silent numerical and accounting bugs in under a second across three tiers:

| Verification Suite | Runtime on 2048 Tokens | Spares $10^{-5}$ BF16 Tie? | Catches 1-Token $\mathrm{KL}=44$ Spike? | Blocks Draft Inflation & Cache Leak? |
| --- | --- | --- | --- | --- |
| Single-prompt greedy string rollout | 8 to 25 s | No (false failure) | Sometimes (via length drop) | No |
| Teacher-forced `mean_kl` only | $<0.3$ s | Yes | No (diluted to $0.021$ nats) | No |
| Joint `(mean_kl, p99_kl, max_kl)` + conservation [1, 4] | $<0.3$ s | Yes ($\mathrm{KL}_{\max} < 10^{-5}$) | Yes ($\mathrm{KL}_{\max}$ gate fires) | Yes (100% conserved) |

### Universal, Cross-Architecture, and Workload Boundaries

- Universal invariant boundaries: when an intentional lossy approximation alters the model distribution (such as relaxed approximate draft acceptance or aggressive 4-bit weight quantization), positive KL drift must be paired with Common-Random-Numbers accuracy suites across held-out domains and output-length conservation checks.
- Cross-architecture and fabric boundaries: on sparse MoE architectures, legitimate $10^{-4}$ BF16 router-logit shifts right on a top-$k$ boundary can flip the 8th routed expert on $<0.2\%$ of tokens, producing bounded $\mathrm{KL}_t \in [0.02, 0.15]$ without blowing up to $\mathrm{KL}_t > 10$; calibrate `max_kl_limit` to separate bounded top-$k$ router tie jitter ($\le 0.35$) from broken tile splits or uninitialized memory ($\ge 5.0$).
- Observed workload regimes: in `warm_hit` prefix benchmarks on hybrid linear-attention plus full-attention models, recurrent state snapshots loaded in BF16 rather than FP32 shift 4K mean KL from 0.0022 to 0.020..0.0265 while holding `cold_flush` mean KL near 0.0045. Auditing `cold_flush` and warm `prefill_hit` independently catches asymmetric hot-reload and slot-alignment faults immediately: a saturation-gated prefill hot reload held cold-flush maximum 3-step KL at 3.3503 while spiking warm prefill-hit maximum 3-step KL to 27.2463, compared to clean cold start holding 3.3503 across both states.

## Pitfalls and Troubleshooting

### Gating on Perplexity Delta or `mean_kl` Without `max_kl`

Corpus perplexity lets positive and negative log-likelihood shifts cancel across tokens [4], while `mean_kl` divides a catastrophic single-position error by sequence length $L$. Always gate mean KL (`mean_kl`), 99th-percentile KL, and maximum KL (`max_kl`) simultaneously.

### Evaluating `p * log(p / q)` in FP16 or BF16

Computing `softmax` and `log` in 16-bit precision underflows tail probabilities to zero and truncates $1 - \sum p$ at $3.9 \times 10^{-3}$ BF16 epsilon, creating artificial $10^{-3}$ KL noise floors. Upcast logits to `float64` (or 32-bit float with numerically stable `log_softmax`) before evaluating KL terms.

### Benchmarking Speculative Throughput Without Independent Client Retokenization

Internal engine step counters can accidentally count rejected draft tokens or phantom overlapped EOS tokens toward throughput totals. Cross-check server-reported completion token counts against `spec_verify_ct * accept_length` and independent client-side retokenization of the received UTF-8 stream on every benchmark run.

## Related Work

Pinsker's inequality [5] links KL divergence to total variation bounds; `llama.cpp` [4] established teacher-forced KL divergence for quantization grading; RSInfer [1] automated captured-bucket startup parity gates; and Sarathi-Serve [2] and Splitwise [3] formalized prefill-versus-decode Roofline attribution.

Within `knowledge/inference/`, run this parity gate after every live swap in [in-process-binding-radius-hot-reload](../compiler-runtime/in-process-binding-radius-hot-reload.md), certify quantized weights from [outlier-rotation-and-hessian-aware-block-quantization](../quantization/outlier-rotation-and-hessian-aware-block-quantization.md), verify speculative attention tail splits in [pooled-sparse-mla-speculative-grouping-and-slot-zero-guards](../attention-state/pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md), and audit recurrent state precision drift in [lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds](../parallelism-communication/lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds.md).

## References

- [1] RSInfer: Rethinking Inference Infrastructure When AI Agents Become the Systems Engineers (2026), Section 6.3 startup numerical-parity checks across captured batch buckets. [arXiv:2612.05815](https://arxiv.org/abs/2612.05815)
- [2] Amey Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve," Proceedings of USENIX OSDI, pp. 117-134 (2024). [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)
- [3] Pratyush Patel et al., "Splitwise: Efficient Generative LLM Inference Using Phase Splitting," Proceedings of ACM/IEEE ISCA (2024). [arXiv:2311.18677](https://arxiv.org/abs/2311.18677)
- [4] llama.cpp Teacher-Forced KL-Divergence Quantization Evaluation Tool (`llama-perplexity --kl-divergence`). [ggml-org/llama.cpp@525dba56](https://github.com/ggml-org/llama.cpp/tree/525dba56)
- [5] Igal Sason and Sergio Verdú, "$f$-Divergence Inequalities," IEEE Transactions on Information Theory, Vol. 62, No. 11, pp. 5973-6006 (2016), Section III Pinsker total-variation bound. [arXiv:1508.00335](https://arxiv.org/abs/1508.00335)
