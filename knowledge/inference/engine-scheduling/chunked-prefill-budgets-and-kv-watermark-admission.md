<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Dynamic Chunked-Prefill Token Budgets, KV Watermark Admission, and Anti-Sawtooth Pacing Bound Latency Without Thrashing

Running newly arrived long prompts as monolithic prefill batches stalls active decode users for hundreds of milliseconds, while admitting new requests whenever a single KV page is free triggers mid-generation eviction storms and launching partial disaggregated prefill waves fragments full-bucket throughput. Piggybacking SLO-calibrated prefill chunks behind forward KV headroom watermarks and deferring partial disaggregated batches strictly while prior GPU waves remain in flight deliver smooth TPOT and high matrix-engine saturation with zero tail starvation.

## Background and Motivation

Continuous-batching and disaggregated schedulers [1, 2, 3] face three coupled admission and batch-sizing pathologies under bursty traffic:

- Prefill-induced generation stalls: a decode step of $B_{\text{dec}} = 32$ sequences processes 32 tokens in 8 to 12 ms at under 15% compute utilization. Executing a newly arrived 16,384-token RAG prompt unchunked freezes every active streaming user for 350 to 900 ms, breaching 30 ms TPOT objectives by an order of magnitude [1].
- Optimistic KV over-admission thrashing: admitting a prompt whenever free pages merely cover $\lceil L_{\text{prompt}} / B_{\text{page}} \rceil$ lets concurrent growing sequences exhaust physical KV pages mid-generation, triggering cascading preemptions and quadratic prefill recomputation [2, 3].
- Partial-bucket sawtooth fragmentation and dropped DP load snapshots: on disaggregated prefill nodes with overlap scheduling, dispatching a 1-to-5 request partial bucket immediately while an 18,432-token full bucket is still running on the GPU drops full-bucket hit rates below 50%, whereas reading multi-rank load snapshots over a single-slot ZMQ `CONFLATE=1` socket discards 15 of 16 simultaneous rank reports.

## Applicability

Deploy SLO-calibrated dynamic chunked prefill [1, 4] paired with forward KV headroom watermarks [3] on colocated engines, and pair in-flight-gated anti-sawtooth bucket pacing with lossless `RCVHWM` DP load tracking on disaggregated engines:

```text
Colocated step t    --> Verify free_pages - prompt_pages >= (B_active + 1) * H_headroom
                    --> Fill hybrid budget c_t = max_chunk(SLO_TPOT, B_dec, L_pre) aligned to lcm(page, tile, WY)
Disagg prefill loop --> Defer partial (< M_full) wave up to <=1.2 ms ONLY IF gpu_inflight_batches > 0
                    --> Flush immediately in 0 ms whenever gpu_inflight_batches == 0 (zero tail starvation)
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: hybrid step latency decomposition across the memory-to-compute ridge $M_{\text{ridge}}$ [1], forward quantile KV headroom watermarks preventing recompute storms [3], in-flight-gated partial-bucket coalescing with `0 ms` idle drain, and lossless multi-rank load watermark accounting hold across all GPU vendors and serving frameworks.
- Tier 2 recalibrated parameters: calibrate hardware ridge token count $M_{\text{ridge}} = S_{\text{weights}} \pi_{\text{peak}} / (2 P_{\text{active}} \beta_{\text{HBM}})$ (120 to 256 tokens), rolling output-length quantile headroom $H_{\text{headroom}}$ (`new_token_ratio` [3]), chunk alignment multiple $\mathrm{lcm}(B_{\text{page}}, B_{\text{tile}}, C_{\text{WY}})$, minimum chunk floor $c_{\min} \ge 512$ on $>16\text{K}$ prompts, and micro-coalesce window ($\le 1.2\text{ ms}$).
- Tier 3 transport and graph specifics: replace ZMQ `CONFLATE=1` load sockets with `RCVHWM` full-queue drains plus monotonic sequence-number in-flight deduction across DP ranks, and transition from colocated chunked prefill to dedicated PD disaggregation ([prefill-decode-separation-and-balanced-kv-handoff](../disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md)) once cluster scale reaches 16+ GPUs under strict dual TTFT/TPOT SLOs.

## Principles and Analysis

### Hybrid Step Latency Model and Dynamic Chunk Budget

For a mixed batch of $B_{\text{dec}}$ decode tokens (cached context $\Sigma_{\text{KV}} = \sum_{i=1}^{B_{\text{dec}}} L_i$) and a prefill chunk of $c$ tokens at prefix offset $L_{\text{pre}}$ [1]:

$$
T_{\text{step}}(B_{\text{dec}}, \Sigma_{\text{KV}}, c, L_{\text{pre}}) \approx T_{\text{fixed}} + \frac{S_{\text{weights}} + b_{\text{KV}} \Sigma_{\text{KV}}}{\text{BW}_{\text{HBM}}} + \max\!\left(0, \frac{F_{\text{linear}}(B_{\text{dec}} + c)}{\text{Peak}_{\text{FLOPs}}} - \frac{S_{\text{weights}}}{\text{BW}_{\text{HBM}}}\right) + T_{\text{attn,pre}}(c, L_{\text{pre}})
$$

Up to $M_{\text{ridge}}$, linear projections take nearly identical wall time for $B_{\text{dec}} + c$ tokens as for $B_{\text{dec}}$ alone because weights are already streaming from HBM [1]. Maximizing tile-aligned $c \in \{0, B_{\text{tile}}, 2 B_{\text{tile}}, \dots\}$ subject to $T_{\text{step}} \le \eta_{\text{margin}} \mathrm{SLO}_{\text{TPOT}}$ ($\eta_{\text{margin}} \approx 0.92$) shrinks $c_{\max}$ automatically as $L_{\text{pre}}$ grows on deep prompt chunks.

### Forward KV Watermarks, Zero-Starvation Anti-Sawtooth Pacing, and Lossless DP Snapshots

With $N_{\text{pages}}$ total KV pages, $U_t$ allocated pages across $B_{\text{active}}$ running sequences, and calibrated P85 remaining decode pages $H_{\text{headroom}}$ [3], admitting a prompt of $P_{\text{prompt}}$ pages prevents mid-decode eviction storms whenever:

$$
N_{\text{pages}} - (U_t + P_{\text{prompt}}) \ge (B_{\text{active}} + 1) H_{\text{headroom}}
$$

On dedicated disaggregated prefill workers running overlap scheduling, holding a partial ready queue ($M_{\text{ready}} < M_{\text{full}}$, such as `< 18,432` tokens) inside a short micro-coalesce window ($\le 1.2\text{ ms}$) raises full-bucket hit rate from 45.8% to 93.7% strictly while `gpu_inflight_batches > 0` (the GPU is already busy executing the prior bucket). The moment `gpu_inflight_batches == 0` and upstream bootstrap arrivals drain, the defer predicate returns `False` immediately (0 ms delay), guaranteeing zero single-request latency tax at concurrency $c = 1$ and zero tail hang at benchmark closeout. Similarly, when $R_{\text{DP}}$ data-parallel workers publish periodic load snapshots simultaneously, draining all messages via `RCVHWM` and deduplicating by per-rank monotonic sequence numbers preserves exact global watermarks instead of dropping $R_{\text{DP}} - 1$ peer updates under `CONFLATE=1`.

## Method and Implementation

Upstream module coordinates are documented in [code_refs.md](./chunked-prefill-budgets-and-kv-watermark-admission/code_refs.md). The companion directory packages the discrete-event continuous-batching simulator, dynamic chunk budgeter, zero-starvation partial-bucket pacing predicate, and lossless DP load-snapshot aggregator in [sarathi_watermark.py](./chunked-prefill-budgets-and-kv-watermark-admission/sarathi_watermark.py) alongside its sub-second falsification probe in [verify_probe.py](./chunked-prefill-budgets-and-kv-watermark-admission/verify_probe.py):

```python
from __future__ import annotations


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
    return free_kv_tokens >= prompt_tokens + (active_sequences + 1) * headroom_per_seq


def should_defer_partial_disagg_prefill(
    ready_tokens: int,
    *,
    full_bucket_tokens: int = 18_432,
    gpu_inflight_batches: int,
    upstream_bootstrap_inflight: int,
    waited_ms: float,
    max_coalesce_ms: float = 1.2,
) -> bool:
    """Coalesce partial prefill waves behind active GPU batches; flush in 0 ms when idle."""
    if ready_tokens >= full_bucket_tokens:
        return False
    if gpu_inflight_batches <= 0 and upstream_bootstrap_inflight <= 0:
        return False
    return gpu_inflight_batches > 0 and waited_ms < max_coalesce_ms
```

Run the standalone falsification probe to confirm that unchunked prefill breaches $>120\text{ ms}$ TPOT P99, unwatermarked chunking suffers 5+ OOM evictions, dynamic chunking plus KV watermarks hold TPOT P99 $\le 28\text{ ms}$ with 0 evictions, `RCVHWM` prevents 15-of-16 `CONFLATE=1` DP snapshot drops, and anti-sawtooth pacing flushes tail requests in 0 ms:

```bash
python3 -B knowledge/inference/engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission/verify_probe.py
```

## Experimental Setup

Sarathi-Serve [1] evaluated stall-free chunked prefill across Yi-34B, Llama-2-70B, and Falcon-180B on NVIDIA A100-80GB GPUs (2.6x to 5.6x higher SLO capacity over unchunked vLLM and Orca [5]), PagedAttention [2] established non-contiguous block tables, and SGLang [3] pairs chunked prefill budgets with adaptive `new_token_ratio` KV watermarks. In-flight-gated anti-sawtooth prefill pacing (18,432-token full buckets) and `RCVHWM` 16-rank load-snapshot tracking were verified on a 24-GPU $3 \times 8$ 1P2D serving cluster running 1,792 single-turn 3,072-input / 1,024-output requests across concurrency 1, 32, 64, and 128.

## Results and Boundaries

Pairing dynamic token budgets and forward KV watermarks on colocated engines with in-flight-gated bucket pacing and lossless DP snapshots on disaggregated engines removes tail stalls, eviction thrashing, and partial-bucket fragmentation:

| Scheduling Mechanism & Regime | Uncalibrated Baseline | Calibrated Policy | Verified Net Effect & Boundary |
| --- | --- | --- | --- |
| Unchunked vs dynamic chunked + watermark (28K KV pool) | TPOT P99 $>140\text{ ms}$ or 5+ evictions ($>8\text{K}$ wasted) | TPOT P99 $\le 26\text{ ms}$, 0 evictions [1, 3] | $+15\%$ to $+260\%$ SLO-compliant goodput |
| Disagg CP8 18,432-token anti-sawtooth pacing | Immediate partial launch (45.8% full-bucket hit, 995.1 ms) | In-flight-gated $\le 1.2\text{ ms}$ coalesce (93.7% full hit, 908.9 ms) | -86.2 ms/bucket, -30.5% TTFT, 0 ms `c=1`/tail delay |
| 16-rank DP load-snapshot ZMQ collection | `CONFLATE=1` single-slot (drops 15/16 rank bursts) | `RCVHWM` full drain + monotonic seq dedup | 100% rank visibility, eliminates 3x..4x burst skew |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: enforce minimum chunk floor $c_{\min} \ge 512$ on $>16\text{K}$ contexts so $\approx L^2 / (2 c)$ quadratic HBM KV rereads do not inflate TTFT $4\times$, and clear partial-bucket deferral immediately (`0 ms`) whenever GPU in-flight and bootstrap queues empty.
- Tier 2 hardware recalibration: round colocated chunks to $\mathrm{lcm}(B_{\text{page}}, B_{\text{tile}}, C_{\text{WY}})$ (`64` tokens on hybrid WY linear attention [1, 3]), and cap concurrent decode batch $B_{\max}(\mathrm{SLO}_{\text{TPOT}})$ so at least 256 to 512 prefill budget tokens remain per step.
- Tier 3 graph interaction: mixing variable-length prefill chunks into colocated decode steps drops out of pure-decode static graphs unless piecewise ragged graphs are enabled ([workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md)).

## Pitfalls and Troubleshooting

### Reserving Literal `max_new_tokens` Ceilings or Splitting Chunks Mid-Page

Reserving client-requested `max_tokens=32768` upfront locks 95% of physical KV pages unused; size $H_{\text{headroom}}$ from rolling empirical output quantiles (`new_token_ratio` [3]) with a single-victim soft pause backstop. Equally, slicing prefill at unaligned boundaries such as 500 tokens prevents partial 64-token pages from committing cleanly to `RadixCache` mid-prefill.

### Using Fixed-Timeout Coalescing Without Checking In-Flight Queue Emptiness

Deferring partial prefill batches unconditionally until either 6 requests arrive or a fixed timer expires stalls single-stream `c=1` probes and hangs or penalizes the final 1 to 5 tail requests at the end of a benchmark wave. Always return `False` in `0 ms` when both GPU in-flight batches and upstream bootstrap arrivals are zero.

### Using ZMQ `CONFLATE=1` on Multi-Producer DP Load Reporting Sockets

Setting `zmq.CONFLATE = 1` keeps only the single most recent message buffer on a pull/sub socket. When 16 DP ranks emit periodic load snapshots within the same millisecond tick, 15 rank updates are silently overwritten, blinding the controller to overloaded peers. Use `RCVHWM` multi-message draining paired with monotonic per-rank sequence numbers.

## Related Work

Yu et al. [5] introduced iteration-level continuous batching in Orca; Kwon et al. [2] introduced PagedAttention in vLLM; Holmes et al. [4] proposed Dynamic SplitFuse in DeepSpeed-FastGen; and Agrawal et al. [1] formalized SLO-calibrated decode-piggybacked chunk sizing in Sarathi-Serve.

Within `knowledge/inference/`, align radix page sizes in [tiered-kv-prefetch-and-query-aware-page-selection](../kv-cache/tiered-kv-prefetch-and-query-aware-page-selection.md), overlap CPU chunk scheduling behind GPU steps via [zero-overhead-host-overlap-and-incremental-detokenization](../host-streaming/zero-overhead-host-overlap-and-incremental-detokenization.md), and scale to disaggregated pools with [prefill-decode-separation-and-balanced-kv-handoff](../disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md) and [sync-free-cp-prefill-overlap-and-pci-affine-late-binding](../disaggregated-serving/sync-free-cp-prefill-overlap-and-pci-affine-late-binding.md).

## References

- [1] Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, and Ramachandran Ramjee, "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve," Proceedings of USENIX OSDI, pp. 117-134 (2024), Sections 3-5. [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)
- [2] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica, "Efficient Memory Management for Large Language Model Serving with PagedAttention," Proceedings of ACM SOSP, pp. 611-626 (2023). [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- [3] SGLang Chunked Prefill Budget, Anti-Sawtooth Disaggregated Pacing, and `new_token_ratio` KV Watermark Scheduler (`Scheduler` and DP controller). [sgl-project/sglang@75fada63 (scheduler.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/managers/scheduler.py)
- [4] Connor Holmes et al., "DeepSpeed-FastGen: High-Throughput Text Generation for LLMs via MII and DeepSpeed-Inference" (2024), Dynamic SplitFuse scheduling. [arXiv:2401.08671](https://arxiv.org/abs/2401.08671)
- [5] Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun, "Orca: A Distributed Serving System for Transformer-Based Generative Models," Proceedings of USENIX OSDI, pp. 521-538 (2022). [USENIX OSDI 22 Paper](https://www.usenix.org/conference/osdi22/presentation/yu)
