<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Predicted-TTFT Cache-Queue Routing and Deadline Admission Prevent Prefix Thrashing and Overload Collapse

Round-robin load balancing destroys multi-replica prefix-cache hit rates down to $1 / K$ across $K$ replicas, while sticky prefix-hash routing piles flash-crowd bursts onto a single hot replica and unbounded FIFO queueing under overload drives every admitted request past its latency objective. Routing each request to the replica minimizing predicted queue-plus-uncached-prefill time to first token (TTFT), advancing in-flight queue estimates synchronously on dispatch, and rejecting excess arrivals before prefill starts preserve both cache locality and over 95% service-level objective (SLO) attainment during spikes.

## Background and Motivation

Scaling an inference service horizontally across $K$ independent engine replicas, where each replica maintains its own HBM `RadixCache` [1] (see [tiered-kv-prefetch-and-query-aware-page-selection](../kv-cache/tiered-kv-prefetch-and-query-aware-page-selection.md)), creates two classic distributed-systems failure modes at the ingress gateway [2, 3]:

1. Locality-versus-balance dilemma: stateless Round-Robin or Least-Connections routing scatters consecutive turns of a 16K-token conversation (or 40 subagent calls sharing a 12K codebase prefix) randomly across $K = 16$ replicas, collapsing cache hit probability to $1 / 16$ and multiplying cluster prefill compute by $5\times$ to $10\times$ [1, 3]. Conversely, deterministic consistent hashing on the first 256 prompt tokens sends 100% of a popular shared system prompt or hot retrieval document to Replica 3, building a multi-second waiting queue on Replica 3 while the other 15 replicas sit idle [3, 5].
2. Unbounded FIFO goodput cliff under burst overload: when arrival rate $\lambda$ jumps to $1.5 \times \mu_{\text{cluster}}$ for 20 seconds under an unbounded FIFO queue, waiting delay grows linearly toward several seconds [4]. Every admitted request consumes full GPU prefill and decode FLOPs yet finishes after the caller's TTFT deadline, driving SLO-compliant goodput near 0% while GPUs burn at 100% power [4].

## Applicability

Deploy shadow-tree predicted-TTFT routing [2, 3] paired with priority-tiered predictive TTFT deadline admission [4] at the cluster ingress gateway across three explicit tiers:

- Universal mechanism invariants: across all multi-replica ($K \ge 2$) causal-LM gateways, expressing both active queue backlog $W_r$ and uncached prefill compute $T_{\text{prefill}}(|x| - L_{\text{match}}(r, x), L_{\text{match}}(r, x))$ in milliseconds removes dimensionless weight tuning and spills hot prefixes onto a fresh replica at the exact physical crossover millisecond [2, 3]; page hashes must chain cumulatively from token 0 ($H_p = \mathrm{Hash}(H_{p-1}, \text{page}_p)$) because causal KV states depend on all preceding tokens; and synchronous per-dispatch `inflight_predicted_ms` tracking eliminates stale-heartbeat herd oscillations [2, 5].
- Cross-architecture and fabric recalibration: calibrate the prefill service curve $(\alpha_{\text{pre}}, \beta_{\text{lin}}, \beta_{\text{attn}})$ to each replica tier's sustained GEMM and FlashAttention throughput, and substitute $\min(T_{\text{prefill}}, \Delta \mathrm{TTFT}_{\text{RDMA}})$ whenever replicas share a global RDMA DRAM or NVMe KV store [4]. Run incremental prompt tokenization and cumulative page hashing in compiled worker threads (such as Rust Tokio `sgl-router` [2]) so 64K-character payloads never block the gateway event loop.
- Workload provenance and bounded empirical scope: validated across 4-to-16-replica A100/H100 ShareGPT, enterprise RAG, and agentic tool-use clusters [2, 3, 4], as well as disaggregated prefill pools ($K_{\text{prefill}} \ge 2$) paired with dedicated decode islands. On single-replica ($K = 1$) deployments, replica selection vanishes, yet priority-tiered TTFT deadline admission remains active to protect multi-turn continuations from cold burst overload [4].

```text
Incoming request x (cumulative prefix page hashes H_0..H_P, warm_turn_flag, SLO_TTFT)
  --> For each replica r = 1..K:
        L_match(r, x) = longest cumulative prefix match in router's shadow radix LRU for r
        pred_TTFT(r)  = sync_inflight_wait_ms(r) + est_prefill_ms(|x| - L_match(r, x), L_match(r, x))
  --> Pick best replica r* = argmin_r pred_TTFT(r)
  --> Priority deadline gate (eta = 1.05 warm continuation vs 0.85..0.95 cold arrival):
        if pred_TTFT(r*) > eta * SLO_TTFT -> Reject HTTP 429 Retry-After (0 GPU FLOPs wasted)
        else -> Dispatch x to r*, advance sync_inflight_wait_ms(r*), update shadow LRU(r*)
```

## Principles and Analysis

### Unified Time-Domain Cost Function Balancing Cache Hits Against Queue Depth

Dimensionless heuristics (`hit_ratio - c * queue_len`) fail across mixed prompt lengths because a 50% hit on a 32,768-token prompt saves ~700 ms of GPU prefill, whereas a 90% hit on a 200-token prompt saves under 4 ms [3]. Converting both queue backlog and uncached delta prefill directly into milliseconds resolves the mismatch [2, 3, 4]:

$$
\widehat{\mathrm{TTFT}}_r(x) = \underbrace{\sum_{q \in \mathcal{Q}_r} \hat{t}_{\text{rem}}(q) + \tau_{\text{batch}}(B_{\text{dec}, r})}_{\text{Synchronously tracked queue wait } W_r} + \underbrace{T_{\text{prefill}}\!\left(|x| - L_{\text{match}}(r, x), \; L_{\text{match}}(r, x)\right)}_{\text{Uncached delta prefill cost on replica } r}
$$

where $T_{\text{prefill}}(\Delta L, L_{\text{pre}}) = \alpha_{\text{pre}} + \beta_{\text{lin}} \Delta L + \beta_{\text{attn}} \Delta L (L_{\text{pre}} + \frac{1}{2}\Delta L)$. Choosing $r^\star = \arg\min_r \widehat{\mathrm{TTFT}}_r(x)$ adapts smoothly across regimes [2, 3]:

- Low-to-moderate load: $W_r \approx 0$, so requests route directly to the replica holding the longest cumulative prefix match $L_{\text{match}}(r, x)$ [1].
- Hot-prefix flash crowd: as arrivals pile onto replica $r_0$ holding shared prefix $L_{\text{shared}}$, synchronous wait $W_{r_0}$ rises until $W_{r_0} + T_{\text{prefill}}(|x| - L_{\text{shared}}, L_{\text{shared}}) > W_{r_1} + T_{\text{prefill}}(|x|, 0)$ on idle replica $r_1$, spilling overflow automatically to warm a second replica copy [3].

### Priority-Tiered Predictive Deadline Admission

Under sustained burst arrival rate $\lambda > K \mu$ without admission control, unbounded FIFO queue delay grows as $Q(t) \approx (\lambda - K \mu) t$; once queue wait exceeds $\mathrm{SLO}_{\text{TTFT}}$, every admitted request burns GPU compute while missing its deadline [4]. Gating admission on $\widehat{\mathrm{TTFT}}_{r^\star}(x) \le \eta_{\text{admit}} \, \mathrm{SLO}_{\text{TTFT}}$ pins SLO-compliant goodput at full cluster capacity $K \mu$, while assigning $\eta_{\text{warm}} = 1.05$ to active multi-turn continuations versus $\eta_{\text{cold}} = 0.85\text{ to }0.95$ to cold Turn-1 arrivals sheds cold load first before stranding active user conversations [4].

## Method and Implementation

The companion directory packages the shadow-LRU predicted-TTFT router, unchained page-hash false-hit counterexample, stale-heartbeat thundering-herd counterexample, and priority-tiered overload gate in [code_refs.md](./cache-queue-aware-routing-and-deadline-admission/code_refs.md), [predicted_ttft_router.py](./cache-queue-aware-routing-and-deadline-admission/predicted_ttft_router.py), and [verify_probe.py](./cache-queue-aware-routing-and-deadline-admission/verify_probe.py). The core predicted-TTFT selector with priority deadline admission is shown below:

```python
from __future__ import annotations

from collections.abc import Sequence


def estimate_prefill_ms(uncached_tokens: int, cached_prefix_tokens: int) -> float:
    """Return calibrated prefill time in ms for `uncached_tokens` after `cached_prefix_tokens`."""
    if uncached_tokens <= 0:
        return 3.5
    delta, prefix = float(uncached_tokens), float(cached_prefix_tokens)
    return 3.5 + 0.022 * delta + 1.4e-6 * delta * (prefix + 0.5 * delta)


def select_replica_or_reject(
    total_tokens: int,
    replica_wait_ms: Sequence[float],
    replica_matched_tokens: Sequence[int],
    *,
    ttft_slo_ms: float,
    is_warm_continuation: bool = False,
) -> tuple[int | None, float]:
    """Return `(best_replica_or_None_if_429, best_predicted_ttft_ms)` across `K` replicas."""
    best_replica, best_pred_ms = 0, float("inf")
    for idx, (wait_ms, hit_toks) in enumerate(
        zip(replica_wait_ms, replica_matched_tokens, strict=True)
    ):
        pred_ms = max(0.0, wait_ms) + estimate_prefill_ms(max(0, total_tokens - hit_toks), hit_toks)
        if pred_ms < best_pred_ms:
            best_pred_ms, best_replica = pred_ms, idx
    admit_mult = 1.05 if is_warm_continuation else 0.90
    if best_pred_ms > admit_mult * ttft_slo_ms:
        return None, best_pred_ms
    return best_replica, best_pred_ms
```

Run the standalone falsification probe to confirm hot-prefix spillover gains over Round-Robin and Sticky-Hash, 2.2x overload SLO preservation (including warm continuation priority survival), unchained page-hash false-hit elimination, and stale-heartbeat thundering-herd prevention:

```bash
python3 -B knowledge/inference/routing-admission/cache-queue-aware-routing-and-deadline-admission/verify_probe.py
```

## Experimental Setup

SGLang Router (`sgl-router` [2] paired with `RadixCache` workers [1]) and Preble [3] benchmarked cache-plus-load-aware tree routing across 4 to 16 A100 and H100 replicas on multi-turn ShareGPT, agentic tool-use traces, and skewed RAG corpora (cutting TTFT P95 by 45% to 70% and lifting cluster throughput by 1.9x to 3.1x). Mooncake [4] validated prediction-based early HTTP 429 overload shedding under burst spikes where unbounded FIFO queueing collapsed below 15% SLO attainment.

### Baseline Credibility and Conditional Premises

Two gateway synchronization invariants separate production routers from idealized simulators. First, each worker evicts unlocked `RadixCache` leaves locally when long decode generations consume HBM pages; piggybacking active queue token counts and evicted leaf epochs onto 100 to 250 ms worker heartbeats or streaming response trailers bounds shadow-tree drift [2]. Second, in-flight load counters must advance synchronously inside the gateway at dispatch time rather than waiting for the next heartbeat [2, 5].

## Results and Boundaries

Unifying cache locality and synchronously tracked queue backlog in milliseconds resolves flash-crowd skew, herd flapping, and overload collapse across three boundary tiers:

| Gateway Routing and Admission Policy | Skewed Flash-Crowd SLO Goodput | 500 ms Stale-Heartbeat Burst P95 | 2.2x Overload SLO Goodput |
| --- | --- | --- | --- |
| Round-Robin (cache-blind) | Moderate (recomputes prefixes) | Moderate | Collapsed ($>1800\text{ ms}$ P95) |
| Sticky Prefix Hash (queue-blind) | Low (1 hot replica saturated) | $>2000\text{ ms}$ | Collapsed ($>2500\text{ ms}$ P95) |
| Predicted-TTFT with stale heartbeat only (counterexample) | Degrades on burst | $>1100\text{ ms}$ (thundering herd) | Drops below 30% met |
| Sync-inflight Predicted-TTFT + Priority Deadline Gate [2, 4] | Highest (auto-spills hot prefix) | $\le 350\text{ ms}$ (even spillover) | Preserves 100% capacity & warm turns |

### Universal, Cross-Architecture, and Workload Boundaries

- Universal invariant boundaries: unchained per-page substring hashes falsely match shared middle paragraphs behind distinct system prompts, corrupting prefix hit estimates; cumulative prefix hash chaining from index 0 (seeded by model, LoRA adapter, and multimodal image hashes) is mandatory [1, 4].
- Cross-architecture and fabric boundaries: when all $K$ replicas mount a shared RDMA global KV pool [4] with pipelined fetch penalty $\Delta \mathrm{TTFT}_{\text{RDMA}} \ll T_{\text{prefill}}$, replacing miss cost $T_{\text{prefill}}(|x|, 0)$ by $\Delta \mathrm{TTFT}_{\text{RDMA}}(|x|)$ generalizes the exact same time-domain router to global-KV clusters.
- Observed workload regimes: when internal multi-rank DP engines also use an in-cluster router across 8 or 16 attention DP ranks, verify lossless high-watermark load telemetry (`RCVHWM` rather than `CONFLATE=1`; see [chunked-prefill-budgets-and-kv-watermark-admission](../engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md)) so every DP rank's true queue wait enters $W_r$.

## Pitfalls and Troubleshooting

### Hashing Raw Prompt Pages Without Cumulative Prefix Chaining

Computing independent page hashes $h_p = \mathrm{Hash}(\text{tokens}[p B : (p+1) B])$ counts shared middle-of-prompt text after divergent prefixes as `RadixCache` hits even though causal KV states cannot be reused past the first differing token. Chain $H_p = \mathrm{Hash}(H_{p-1}, \text{tokens}[p B : (p+1) B])$ cumulatively from index 0 [1, 4].

### Thundering-Herd Replica Flapping Between Worker Heartbeats

If 32 concurrent requests arrive within 5 ms while worker queue telemetry refreshes every 500 ms, a router reading only last-heartbeat queue wait sees $W_r = 0$ on the cached replica for all 32 requests and dumps the entire burst onto one worker [2, 5]. Increment `inflight_predicted_ms` synchronously on dispatch and reconcile on completion/heartbeat [2].

### Shedding Active Multi-Turn Continuations Ahead of Cold Turn-1 Arrivals

Applying a flat overload cutoff rejects Turn 7 of an active session alongside cold Turn-1 batch arrivals, wasting 6 prior turns of user interaction and resident HBM KV pages [4]. Use priority-tiered admission multipliers ($\eta_{\text{warm}} = 1.05$ vs $\eta_{\text{cold}} = 0.85\text{ to }0.90$).

## Related Work

Mitzenmacher [5] analyzed stale-telemetry herd behavior in randomized load balancing; SGLang [1, 2] introduced radix-aware LLM routing with synchronous in-flight load monitors; Srivatsa et al. [3] scheduled distributed prompt trees in Preble; and Qin et al. [4] formalized prediction-based early overload rejection in Mooncake.

Within `knowledge/inference/`, pair gateway shadow trees with worker-side `RadixCache` eviction in [tiered-kv-prefetch-and-query-aware-page-selection](../kv-cache/tiered-kv-prefetch-and-query-aware-page-selection.md), coordinate replica watermarks with engine-local chunk pacing in [chunked-prefill-budgets-and-kv-watermark-admission](../engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md), and balance separate prefill and decode pools via [prefill-decode-separation-and-balanced-kv-handoff](../disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md).

## References

- [1] Lianmin Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs," Advances in Neural Information Processing Systems (NeurIPS, 2024), Section 3 (`RadixAttention`), [arXiv:2312.07104](https://arxiv.org/abs/2312.07104).
- [2] SGLang gateway router in-flight load monitor and cache-aware balancing implementation, [sgl-project/sglang@75fada63 (sgl-router/src/state/load_monitor/router_inflight_load.rs)](https://github.com/sgl-project/sglang/blob/75fada63/sgl-router/src/state/load_monitor/router_inflight_load.rs).
- [3] Vikram Srivatsa, Zijian He, Reyna Abhyankar, Dongming Li, and Yiying Zhang, "Preble: Efficient Distributed Prompt Scheduling for LLM Serving," Proceedings of USENIX OSDI (2024), Section 4 (`E2E Time-Balanced Tree Scheduling`), [arXiv:2407.00234](https://arxiv.org/abs/2407.00234).
- [4] Ruoyu Qin et al., "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving," Proceedings of USENIX FAST (2025), Section 4.3 and Figure 11 (`Prediction-based Early Rejection`), [arXiv:2407.00079](https://arxiv.org/abs/2407.00079).
- [5] Michael Mitzenmacher, "The Power of Two Choices in Randomized Load Balancing," IEEE Transactions on Parallel and Distributed Systems 12(10), pp. 1094-1104 (2001), [DOI: 10.1109/71.963420](https://doi.org/10.1109/71.963420).
