<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Dynamic Chunked-Prefill Token Budgets and KV Watermark Admission Bound Decode Jitter Without Thrashing

Running newly arrived long prompts as monolithic prefill batches stalls active decode users for hundreds of milliseconds, while admitting new requests whenever a single KV page is free triggers cascading mid-generation eviction and recompute storms. Piggybacking bounded prefill chunks up to an SLO-calibrated hybrid token budget and gating new admissions behind a forward KV headroom watermark deliver smooth decode TPOT at high Tensor-Core utilization.

## Motivation

Continuous batching [1, 2, 3] interleaves incoming prefill prompts with ongoing single-token decode requests on the same GPU engine. Two scheduling pathologies degrade tail latency and goodput under mixed prompt and output lengths:

1. Prefill-induced generation stalls (TPOT P99 spikes): a decode step of $B_{\text{dec}} = 32$ sequences processes only 32 tokens (8 to 12 ms, HBM-bandwidth bound at under 15% Tensor-Core compute utilization). When a new 16,384-token RAG prompt arrives and executes unchunked ahead of decode, every active streaming user freezes for 350 to 900 ms, violating interactive 30 ms TPOT Service-Level Objectives by an order of magnitude [1].
2. Optimistic KV over-admission thrashing: each admitted sequence starts with $L_{\text{prompt}}$ KV tokens and grows by 1 token per decode step up to $L_{\text{out}}$. If the scheduler admits a new request whenever free pages merely cover $\lceil L_{\text{prompt}} / B_{\text{page}} \rceil$, thirty concurrent sequences growing together exhaust physical KV pages halfway through generation, forcing the engine to preempt running sequences, discard or swap their multi-thousand-token KV blocks, and recompute quadratic prefill all over again [2, 3].

## Applicability

Deploy SLO-calibrated dynamic chunked prefill [1, 4] paired with forward KV headroom watermark admission [3] on every colocated single-pool continuous-batching engine:

```text
Step t scheduler loop:
  1. Count active decode tokens B_dec; verify free KV pages >= B_dec (zero-preemption invariant)
  2. Admit waiting request req ONLY IF free_pages - prompt_pages >= (B_active + 1) * H_headroom
  3. Fill remaining step token budget c_t = max_chunk(SLO_TPOT, B_dec, L_pre)
  4. Execute 1 unified hybrid forward pass on [B_dec decode tokens + c_t prefill tokens]
```

When cluster scale reaches 16 to 24 or more GPUs under strict dual TTFT and TPOT SLOs on 16K to 64K prompts, transition from colocated chunked prefill to dedicated prefill-decode disaggregation ([prefill-decode-separation-and-balanced-kv-handoff](../disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md)).

## Principles and Analysis

### Hybrid Step Latency Model and Optimal Chunk Budget

Decompose the wall-clock latency of a mixed batch containing $B_{\text{dec}}$ decode tokens (total cached context $\Sigma_{\text{KV}} = \sum_{i=1}^{B_{\text{dec}}} L_i$) and a prefill chunk of $c$ tokens sitting at prefix offset $L_{\text{pre}}$ [1]:

$$
T_{\text{step}}(B_{\text{dec}}, \Sigma_{\text{KV}}, c, L_{\text{pre}}) \approx T_{\text{fixed}} + \frac{S_{\text{weights}} + b_{\text{KV}} \Sigma_{\text{KV}}}{\text{BW}_{\text{HBM}}} + \max\!\left(0, \frac{F_{\text{linear}}(B_{\text{dec}} + c)}{\text{Peak}_{\text{FLOPs}}} - \frac{S_{\text{weights}}}{\text{BW}_{\text{HBM}}}\right) + T_{\text{attn,pre}}(c, L_{\text{pre}})
$$

Here $T_{\text{fixed}}$ is fixed step launch and collective latency, $S_{\text{weights}}$ is active model weight bytes read per step, $b_{\text{KV}}$ is KV cache bytes per token, $F_{\text{linear}}(M) \approx 2 M P_{\text{active}}$ is linear and MoE FLOPs across $M = B_{\text{dec}} + c$ total tokens for $P_{\text{active}}$ active parameters, and $T_{\text{attn,pre}}(c, L_{\text{pre}})$ is prefill chunk attention latency reading $L_{\text{pre}} + c/2$ causal KV keys across $c$ queries.

Up to the accelerator's memory-to-compute ridge token count $M_{\text{ridge}} = S_{\text{weights}} \cdot \text{Peak}_{\text{FLOPs}} / (2 P_{\text{active}} \cdot \text{BW}_{\text{HBM}})$ (typically 120 to 256 tokens), linear weight projections take nearly the exact same wall-clock time for $B_{\text{dec}} + c$ tokens as for $B_{\text{dec}}$ alone because weights are already streaming from HBM [1]. Solving $T_{\text{step}}(B_{\text{dec}}, \Sigma_{\text{KV}}, c, L_{\text{pre}}) \le \eta_{\text{margin}} \mathrm{SLO}_{\text{TPOT}}$ across tile-aligned candidates $B_{\text{tile}} \in \{64, 128\}$ with jitter margin $\eta_{\text{margin}} \approx 0.92$ yields the dynamic chunk size:

$$
c_{\max}(B_{\text{dec}}, \Sigma_{\text{KV}}, L_{\text{pre}}) = \max\left\{c \in \{0, B_{\text{tile}}, 2 B_{\text{tile}}, \dots\} : T_{\text{step}}(B_{\text{dec}}, \Sigma_{\text{KV}}, c, L_{\text{pre}}) \le \eta_{\text{margin}} \, \mathrm{SLO}_{\text{TPOT}}\right\}
$$

Notice that $c_{\max}$ shrinks automatically as $L_{\text{pre}}$ grows on deep chunks of a 32K prompt because $T_{\text{attn,pre}}(c, L_{\text{pre}})$ grows linearly with $L_{\text{pre}}$.

### Forward KV Headroom Watermark Preventing Recompute Thrashing

Let $N_{\text{pages}}$ denote total physical KV cache pages of size $B_{\text{page}}$ tokens, $U_t$ denote pages currently allocated to $B_{\text{active}}$ in-flight sequences, and $H_{\text{headroom}}$ denote the calibrated P85 expected remaining decode pages per active sequence [3]. Admitting a waiting prompt requiring $P_{\text{prompt}} = \lceil L_{\text{prompt}} / B_{\text{page}} \rceil$ pages prevents mid-decode eviction storms whenever:

$$
N_{\text{pages}} - (U_t + P_{\text{prompt}}) \ge \left(B_{\text{active}} + 1\right) H_{\text{headroom}}
$$

Holding arrivals in the zero-KV waiting queue for a few hundred milliseconds burns zero extra GPU FLOPs, whereas admitting past the watermark and triggering $N_{\text{evict}}$ mid-generation preemptions wastes $\sum_{e=1}^{N_{\text{evict}}} F_{\text{prefill}}(L_{\text{prompt}, e} + L_{\text{gen}, e})$ redundant prefill FLOPs.

## Method and Implementation

The companion directory packages the discrete-event continuous-batching simulator and dynamic chunk budgeter in [sarathi_watermark.py](./chunked-prefill-budgets-and-kv-watermark-admission/sarathi_watermark.py) alongside its sub-second falsification probe in [verify_probe.py](./chunked-prefill-budgets-and-kv-watermark-admission/verify_probe.py). The core chunk-budget planner and forward watermark gate enforce TPOT SLO bounds without mid-generation KV thrashing [1, 3]:

```python
from __future__ import annotations


def estimate_hybrid_step_ms(
    num_decode: int,
    decode_kv_tokens: int,
    prefill_chunk: int,
    prefill_offset: int,
) -> float:
    """Estimate hybrid prefill+decode step latency from weight floor, ridge spill, and causal KV."""
    fixed_and_weights_ms = 7.5
    decode_kv_ms = 0.00009 * float(decode_kv_tokens)
    compute_spill_ms = max(0.0, float(num_decode + prefill_chunk - 160) * 0.032)
    prefill_attn_ms = 1.6e-6 * float(prefill_chunk) * float(prefill_offset + 0.5 * prefill_chunk)
    return fixed_and_weights_ms + decode_kv_ms + compute_spill_ms + prefill_attn_ms


def can_admit_under_kv_watermark(
    *,
    free_kv_tokens: int,
    prompt_tokens: int,
    active_sequences: int,
    headroom_per_seq: int = 384,
) -> bool:
    """Return `True` when admitting `prompt_tokens` preserves forward decode KV headroom."""
    if active_sequences == 0:
        return free_kv_tokens >= prompt_tokens
    required = prompt_tokens + (active_sequences + 1) * headroom_per_seq
    return free_kv_tokens >= required
```

Run the standalone falsification probe to confirm that unchunked prefill breaches $>120\text{ ms}$ TPOT P99, unwatermarked chunking suffers 5+ OOM preemption evictions, and dynamic chunking plus KV watermark admission holds TPOT P99 under 28 ms with zero evictions:

```bash
python3 knowledge/inference/engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission/verify_probe.py
```

## Experimental Setup

Sarathi-Serve [1] evaluated stall-free chunked prefill across Yi-34B, Llama-2-70B, and Falcon-180B on NVIDIA A100-80GB GPUs under ArXiv-Summarization and ShareGPT traces, lifting SLO-compliant capacity by 2.6x to 5.6x over unchunked vLLM and Orca baselines [5]. PagedAttention [2] established 16-token non-contiguous block tables eliminating internal KV fragmentation, and SGLang [3] pairs chunked prefill budgets with adaptive `new_token_ratio` KV admission watermarks.

### Baseline Credibility and Conditional Premises

Two architectural caveats separate modern serving from early chunked-prefill evaluations. First, Sarathi-Serve [1] measured dense GQA Transformers under eager execution; when CUDA Graphs are active for decode ([workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md)), mixing a variable-length prefill chunk into a decode step drops that hybrid step out of pure-decode graphs unless piecewise ragged graphs are enabled. Second, on hybrid linear-attention models, chunk size $c_t$ must align to an integer multiple of the recurrent WY block size $C = 64$ ([chunked-linear-attention-and-hybrid-prefix-checkpoints](../attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md)).

## Results and Boundaries

Pairing dynamic token budgets with forward KV watermarks eliminates both tail stalls and eviction storms simultaneously:

| Scheduling Policy (28K KV Pool, Mixed 1K to 4.8K Burst) | TPOT P50 | TPOT P99 | Evictions / Wasted Tokens | Effective Goodput |
| --- | --- | --- | --- | --- |
| Unchunked prefill-prioritized | 11 ms | $>140$ ms (SLO broken) | 0 | Moderate (decode starved) |
| Chunked prefill without KV watermark | 23 ms | 27 ms | 5+ evictions ($>8\text{K}$ wasted) | Collapsed by recompute |
| Dynamic chunked prefill + KV watermark [1, 3] | 20 ms | $\le 26$ ms | 0 evictions (0 wasted) | Highest SLO-compliant goodput |

### Crossover Where Ultra-Small Chunks Lose to Quadratic KV Rereads

Breaking a 32,768-token prompt into tiny $c = 128$-token chunks executes $N_{\text{chunks}} = 256$ hybrid steps; chunk $k$ reads $k \cdot c$ prior KV tokens from HBM, summing to $\approx L^2 / (2 c)$ total HBM KV reads. At $L = 32\,768$ and $c = 128$, chunked prefill rereads the prompt's KV cache 128 times from HBM, inflating TTFT more than $4\times$ relative to $c = 2048$. Enforce a minimum chunk floor $c_{\min} \ge 512$ on contexts above 16K tokens, or route long prompts to a dedicated prefill pool via [prefill-decode-separation-and-balanced-kv-handoff](../disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md).

## Pitfalls and Troubleshooting

### Reserving Literal `max_new_tokens` Ceilings Instead of Calibrated Quantile Headroom

Clients routinely pass `max_tokens=8192` or 32768 while generating an average of 320 tokens. Reserving literal `max_tokens` upfront locks 95% of physical KV pages in unused reservations and drops concurrency to 2 or 3 requests. Size $H_{\text{headroom}}$ from a rolling empirical output-length tracker (`new_token_ratio` in SGLang [3]) while keeping a single-victim soft pause as the rare tail backstop.

### Breaking Prefix-Cache Radix Hits by Splitting Mid-Page

If `RadixCache` indexes shared prefix hashes at page granularity $B_{\text{page}} = 64$ tokens and chunked prefill slices at an unaligned boundary such as 500 tokens, the partial trailing page cannot commit cleanly to the prefix tree mid-prefill. Always round prefill chunks to an integer multiple of $\mathrm{lcm}(B_{\text{page}}, B_{\text{tile}}, C_{\text{WY}})$.

### Starving TTFT Under Heavy Decode Saturation

When active decode count $B_{\text{dec}}$ grows so large that decode alone consumes 90% of the step latency target, remaining prefill budget collapses toward zero and starves waiting requests. Couple admission watermarks to a maximum concurrent decode batch cap $B_{\max}(\mathrm{SLO}_{\text{TPOT}})$ so at least 256 to 512 tokens of prefill budget remain available on every scheduler cycle.

## Related Work

Yu et al. [5] introduced iteration-level continuous batching in Orca without prefill chunking; Kwon et al. [2] introduced block-paged KV allocation in vLLM; Holmes et al. [4] proposed Dynamic SplitFuse token-composition targets in DeepSpeed-FastGen; and Agrawal et al. [1] formalized decode-piggybacked dynamic chunk sizing under TPOT SLOs in Sarathi-Serve.

Within `knowledge/inference/`, align KV page allocation and prefix reuse with [tiered-kv-prefetch-and-query-aware-page-selection](../kv-cache/tiered-kv-prefetch-and-query-aware-page-selection.md), overlap CPU chunk scheduling behind GPU execution via [zero-overhead-host-overlap-and-incremental-detokenization](../host-streaming/zero-overhead-host-overlap-and-incremental-detokenization.md), and split long-context prefill from decode at multi-node scale using [prefill-decode-separation-and-balanced-kv-handoff](../disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md).

## References

- [1] Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, and Ramachandran Ramjee, "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve," Proceedings of USENIX OSDI, pp. 117-134 (2024), Sections 3-5. [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)
- [2] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica, "Efficient Memory Management for Large Language Model Serving with PagedAttention," Proceedings of ACM SOSP, pp. 611-626 (2023). [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- [3] SGLang Chunked Prefill Budget and Adaptive `new_token_ratio` KV Watermark Scheduler (`Scheduler`). [sgl-project/sglang@75fada63 (scheduler.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/managers/scheduler.py)
- [4] Connor Holmes et al., "DeepSpeed-FastGen: High-Throughput Text Generation for LLMs via MII and DeepSpeed-Inference" (2024), Dynamic SplitFuse scheduling. [arXiv:2401.08671](https://arxiv.org/abs/2401.08671)
- [5] Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun, "Orca: A Distributed Serving System for Transformer-Based Generative Models," Proceedings of USENIX OSDI, pp. 521-538 (2022). [USENIX OSDI 22 Paper](https://www.usenix.org/conference/osdi22/presentation/yu)
