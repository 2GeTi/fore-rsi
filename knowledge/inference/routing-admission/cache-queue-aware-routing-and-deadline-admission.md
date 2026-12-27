<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Predicted-TTFT Cache-Queue Routing and Deadline Admission Prevent Prefix Thrashing and Overload Collapse

Round-robin load balancing destroys multi-replica prefix-cache hit rates down to $1 / K$ across $K$ replicas, while sticky prefix-hash routing piles flash-crowd bursts onto a single hot GPU replica and unbounded FIFO queueing under overload drives every admitted request past its latency objective. Routing each request to the replica minimizing predicted queue-plus-uncached-prefill time to first token (TTFT) and rejecting excess arrivals before prefill starts preserve both high cache locality and over 95% service-level objective (SLO) attainment during traffic spikes.

## Motivation

Scaling an inference service horizontally across $K$ independent engine replicas, where each replica maintains its own HBM `RadixCache` [1] (see [tiered-kv-prefetch-and-query-aware-page-selection](../kv-cache/tiered-kv-prefetch-and-query-aware-page-selection.md)), creates two classic distributed-systems failure modes at the gateway router [2, 3]:

1. Locality-versus-balance dilemma: stateless Round-Robin or Least-Connections routing scatters consecutive turns of a 16K-token conversation (or 40 subagent calls sharing a 12K codebase prefix) randomly across all $K = 16$ replicas, collapsing cache hit probability to $1 / 16$ and multiplying cluster prefill compute by $5\times$ to $10\times$ [1, 3]. Conversely, deterministic consistent hashing on the first 256 prompt tokens sends 100% of a popular shared system prompt or hot retrieval document to Replica 3, building a 4-second waiting queue on Replica 3 while the other 15 replicas sit idle [3, 5].
2. Unbounded FIFO goodput cliff under burst overload: when request arrival rate $\lambda$ jumps to $1.5 \times \mu_{\text{cluster}}$ (1.5 times total cluster service rate $\mu_{\text{cluster}}$) for 20 seconds under an unbounded FIFO queue, waiting delay grows linearly toward several seconds [4]. Every request eventually consumes full GPU prefill and decode FLOPs yet finishes after the client's 1.5 s TTFT deadline, driving SLO-compliant goodput down near 0% while GPUs burn at 100% power [4].

## Applicability

Deploy shadow-tree predicted-TTFT routing [2, 3] combined with predictive TTFT deadline admission control [4] at the cluster HTTP or gRPC ingress gateway across multi-replica ($K \ge 2$) deployments. Let $x$ denote an incoming prompt of length $|x|$ tokens with target first-token deadline $\mathrm{SLO}_{\text{TTFT}}$, and let $L_{\text{match}}(r, x)$ denote the longest contiguous prefix of $x$ cached on replica $r \in \{1, \dots, K\}$:

```text
Incoming request x (length |x|, priority, SLO_TTFT)
  --> For each replica r = 1..K:
        L_match(r, x) = longest prefix match of x in router's shadow radix LRU for r
        pred_TTFT(r)  = est_queue_wait_ms(r) + est_prefill_ms(|x| - L_match(r, x))
  --> Pick best replica r* = argmin_r pred_TTFT(r)
  --> Deadline gate: if pred_TTFT(r*) > eta_admit * SLO_TTFT (and priority < critical):
        Reject immediately with HTTP 429 Retry-After (0 GPU FLOPs wasted)
      else:
        Dispatch x to r*, insert x into shadow tree(r*), and advance inflight load(r*)
```

When $K = 1$ (single-instance deployment), cross-replica cache routing vanishes, yet predictive TTFT deadline admission at ingress remains essential whenever burst traffic can exceed single-engine capacity [4].

## Principles and Analysis

### Unified Time-Domain Cost Function Balancing Cache Hits Against Queue Depth

Heuristic dimensionless weighted sums of hit ratio minus queue length break across mixed short and long prompts because a 50% cache hit on a 32,768-token prompt saves roughly 700 ms of GPU prefill (16,384 tokens), whereas a 90% cache hit on a 200-token prompt saves under 4 ms [3]. Converting both cache-miss compute work and active queue backlog directly into milliseconds of predicted wait-plus-service time eliminates unit-mismatch tuning parameters [2, 3, 4].

For replica $r$, let $\mathcal{Q}_r$ denote the set of in-flight uncompleted prefills queued on $r$ with remaining service estimates $\hat{t}_{\text{rem}}(q)$, let $\tau_{\text{batch}}(B_{\text{dec}, r})$ denote active decode-step drain delay at batch size $B_{\text{dec}, r}$, and let $W_r$ denote their sum. For $\Delta L = |x| - L_{\text{match}}(r, x)$ uncached suffix tokens attending over $L_{\text{pre}} = L_{\text{match}}(r, x)$ cached prefix tokens, let $T_{\text{prefill}}(\Delta L, L_{\text{pre}}) = \alpha_{\text{pre}} + \beta_{\text{lin}} \Delta L + \beta_{\text{attn}} \Delta L (L_{\text{pre}} + \frac{1}{2}\Delta L)$ denote calibrated prefill duration with kernel-launch floor $\alpha_{\text{pre}}$, linear-projection slope $\beta_{\text{lin}}$, and causal-attention coefficient $\beta_{\text{attn}}$. Predicted first-token latency on replica $r$ is:

$$
\widehat{\mathrm{TTFT}}_r(x) = \underbrace{\sum_{q \in \mathcal{Q}_r} \hat{t}_{\text{rem}}(q) + \tau_{\text{batch}}(B_{\text{dec}, r})}_{\text{Estimated queue and active-step delay } W_r} + \underbrace{T_{\text{prefill}}\!\left(|x| - L_{\text{match}}(r, x), \; L_{\text{match}}(r, x)\right)}_{\text{Uncached delta prefill cost on replica } r}
$$

Selecting $r^\star = \arg\min_r \widehat{\mathrm{TTFT}}_r(x)$ handles both traffic extremes without manual thresholds [2, 3]:

- Low-to-moderate load: $W_r \approx 0$ across replicas, so $\widehat{\mathrm{TTFT}}_r(x)$ routes directly to the replica holding the deepest cached prefix $L_{\text{match}}(r, x)$ [1].
- Hot-prefix flash crowd: as bursts pile onto replica $r_0$ holding shared prefix length $L_{\text{shared}}$, queue wait $W_{r_0}$ climbs until $W_{r_0} + T_{\text{prefill}}(|x| - L_{\text{shared}}, L_{\text{shared}}) > W_{r_1} + T_{\text{prefill}}(|x|, 0)$ on an idle replica $r_1$. At that exact physical crossover millisecond, the router spills overflow onto $r_1$ and warms a second cached copy of the hot prefix automatically, scaling hot-prefix serving capacity proportionally to demand [3].

### Predictive Deadline Admission Avoiding the Overload Goodput Cliff

Let $\mu$ denote single-replica prefill-and-decode service rate so cluster capacity equals $K \mu$. Under sustained arrival rate $\lambda > K \mu$ over burst duration $T_{\text{burst}}$ without admission control, FIFO queue backlog grows as $Q(t) \approx (\lambda - K \mu) t$. Once $Q(t_0) / (K \mu) > \mathrm{SLO}_{\text{TTFT}}$, every request admitted during $(t_0, T_{\text{burst}}]$ consumes $1 / \mu$ of GPU time yet misses its deadline, collapsing SLO goodput toward zero [4]. Gating admission on $\widehat{\mathrm{TTFT}}_{r^\star}(x) \le \eta_{\text{admit}} \, \mathrm{SLO}_{\text{TTFT}}$ with safety factor $\eta_{\text{admit}} \in [0.90, 0.95]$ bounds maximum queue delay below $\mathrm{SLO}_{\text{TTFT}}$ and pins SLO-compliant goodput at saturation capacity $K \mu$ regardless of how high $\lambda / (K \mu)$ spikes [4].

## Method and Implementation

The companion directory `cache-queue-aware-routing-and-deadline-admission/` provides the complete cluster routing simulator with bounded shadow LRU eviction and a sub-second falsification probe:

- Shadow-radix predicted-TTFT router and policy simulator: [predicted_ttft_router.py](./cache-queue-aware-routing-and-deadline-admission/predicted_ttft_router.py)
- Flash-crowd spillover and 2.2x overload cliff falsification probe: [verify_probe.py](./cache-queue-aware-routing-and-deadline-admission/verify_probe.py)

The self-contained core routing and deadline-admission skeleton is shown below:

```python
"""Core predicted-TTFT replica selector and early deadline admission gate."""

from __future__ import annotations

from collections.abc import Sequence


def estimate_prefill_ms(uncached_tokens: int, cached_prefix_tokens: int) -> float:
    """Return calibrated prefill time in ms for `uncached_tokens` after `cached_prefix_tokens`."""
    if uncached_tokens <= 0:
        return 3.5
    delta = float(uncached_tokens)
    prefix = float(cached_prefix_tokens)
    return 3.5 + 0.022 * delta + 1.4e-6 * delta * (prefix + 0.5 * delta)


def select_replica_or_reject(
    total_tokens: int,
    replica_wait_ms: Sequence[float],
    replica_matched_tokens: Sequence[int],
    *,
    ttft_slo_ms: float,
    admit_safety: float = 0.95,
) -> tuple[int | None, float]:
    """Return `(best_replica_or_None_if_429, best_predicted_ttft_ms)` across `K` replicas."""
    best_replica = 0
    best_pred_ms = float("inf")
    for idx, (wait_ms, hit_toks) in enumerate(
        zip(replica_wait_ms, replica_matched_tokens, strict=True)
    ):
        uncached = max(0, total_tokens - hit_toks)
        pred_ms = max(0.0, wait_ms) + estimate_prefill_ms(uncached, hit_toks)
        if pred_ms < best_pred_ms:
            best_pred_ms = pred_ms
            best_replica = idx
    if best_pred_ms > admit_safety * ttft_slo_ms:
        return None, best_pred_ms
    return best_replica, best_pred_ms
```

Run the companion falsification probe from the repository root to verify hot-prefix spillover gains over Round-Robin and Sticky-Hash alongside 2.2x overload SLO preservation:

```bash
python3 knowledge/inference/routing-admission/cache-queue-aware-routing-and-deadline-admission/verify_probe.py
```

## Experimental Setup

SGLang Router (`sgl-router`, a Rust Tokio gateway paired with SGLang `RadixCache` workers [1, 2]) and Preble [3] benchmarked cache-plus-load-aware tree routing across 4 to 16 A100 and H100 replicas on multi-turn ShareGPT, agentic tool-use traces, and skewed enterprise RAG corpora, cutting TTFT P95 by 45% to 70% and boosting cluster throughput by 1.9x to 3.1x over round-robin and sticky hashing [3]. Mooncake [4] evaluated prediction-based early overload rejection under production traffic spikes, preserving full saturation SLO goodput where unbounded FIFO queueing dropped below 15% SLO attainment.

### Baseline Credibility and Conditional Premises

Two operational synchronization details separate production gateways from idealized centralized simulators. First, the router's shadow prefix tree is an optimistic approximation of each worker's physical HBM `RadixCache` [1]: when a worker runs low on HBM pages during unusually long decode generations, the worker evicts unlocked leaves locally before the router learns of the eviction. Piggybacking each worker's active queue token count and evicted radix leaf epoch IDs onto 100 to 250 ms heartbeats (or streaming response trailers) prevents shadow drift from accumulating [2]. Second, tokenizing a 64K-character JSON prompt inside a single-threaded Python gateway stalls the event loop; production routers compute incremental page hashes in Rust (`sgl-router` [2]) or across worker threads.

## Results and Boundaries

Unifying cache locality and queue backlog in milliseconds resolves both flash-crowd skew and overload collapse:

| Gateway Routing and Admission Policy | Skewed Flash-Crowd SLO Goodput | 2.2x Overload TTFT P95 | Overload SLO Goodput |
| --- | --- | --- | --- |
| Round-Robin (cache-blind) | Moderate (recomputes prefixes) | Over 1,800 ms | Collapsed |
| Sticky Prefix Hash (queue-blind) | Low (1 hot replica saturated) | Over 2,500 ms | Collapsed |
| Predicted-TTFT without Admission Gate | High at normal load | Over 1,500 ms under burst | Drops below 25% met |
| Predicted-TTFT + Deadline Admission (HTTP 429) | Highest (auto-spills hot prefix) | At or below 350 ms on admitted | Preserves 100% peak capacity |

### Crossover When Shared Distributed KV Pools Sit Behind Replicas

When all $K$ replicas mount a shared RDMA DRAM or NVMe KV pool (such as the Mooncake global KV store [4]) whose pipelined fetch time $T_{\text{RDMA}}(\Delta L)$ is much smaller than recomputation $T_{\text{prefill}}(\Delta L)$, the penalty of routing to a replica without local HBM residency shrinks from $T_{\text{prefill}}(|x|, 0)$ down to $\Delta \mathrm{TTFT}_{\text{RDMA}}(|x|)$. Substituting $\min(T_{\text{prefill}}, \Delta \mathrm{TTFT}_{\text{RDMA}})$ into $\widehat{\mathrm{TTFT}}_r(x)$ for globally cached blocks while retaining zero fetch cost for local HBM hits transitions the exact same cost function smoothly from local-only `RadixCache` clusters to disaggregated global-KV clusters [4].

## Pitfalls and Troubleshooting

### Hashing Raw Prompt Substrings Without Cumulative Prefix Chaining

Computing independent page hashes $h_p = \mathrm{Hash}(\text{tokens}[p B : (p+1) B])$ on page size $B$ instead of cumulative prefix-chained hashes $H_p = \mathrm{Hash}(H_{p-1}, \text{tokens}[p B : (p+1) B])$ tricks the router into counting middle-of-prompt paragraph matches as `RadixCache` hits. Because causal self-attention KV states depend on every preceding token from index 0, page $p$ cannot be reused if page $p - 1$ differed. Chain page hashes cumulatively from index 0 and seed $H_0$ with model, adapter, and multimodal image hashes [1, 4].

### Thundering-Herd Replica Flapping Between Heartbeats

If 40 concurrent requests arrive within a 5 ms window while worker queue telemetry updates only every 500 ms, a stateless router observes zero queue wait on Replica 2 for all 40 requests and dumps the entire burst onto Replica 2 [2, 5]. Advance the router's local `inflight_predicted_ms` counter synchronously on dispatch and reconcile it when requests complete or heartbeats arrive [2].

### Shedding Multi-Turn Continuation Requests Before Cold Turn-1 Sessions

Under overload shedding, rejecting Turn 7 of an active multi-turn user session wastes the previous 6 turns of user interaction and already-resident KV pages, whereas rejecting a cold Turn-1 session fails fast before resources are committed [4]. Apply priority-tiered deadline multipliers ($\eta_{\text{admit}} = 1.05$ for warm continuing sessions versus $\eta_{\text{admit}} = 0.85$ for cold batch arrivals).

## Related Work

Mitzenmacher [5] analyzed Power-of-Two-Choices load balancing and stale-load herd behavior; SGLang [1, 2] introduced radix-tree-aware LLM serving and in-flight gateway load tracking; Srivatsa et al. [3] scheduled distributed prompt-sharing trees across GPUs in Preble; and Qin et al. [4] formalized prediction-driven early overload rejection in Mooncake.

Within `knowledge/inference/`, pair gateway shadow trees directly with worker-side `RadixCache` management in [tiered-kv-prefetch-and-query-aware-page-selection](../kv-cache/tiered-kv-prefetch-and-query-aware-page-selection.md), coordinate replica watermarks with engine-local admission in [chunked-prefill-budgets-and-kv-watermark-admission](../engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md), and route prefill versus decode pools separately in [prefill-decode-separation-and-balanced-kv-handoff](../disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md).

## References

- [1] Lianmin Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs," Advances in Neural Information Processing Systems (NeurIPS, 2024), Section 3 (`RadixAttention`), [arXiv:2312.07104](https://arxiv.org/abs/2312.07104).
- [2] SGLang gateway router in-flight load monitor and cache-aware balancing implementation, [sgl-project/sglang@75fada63 (sgl-router/src/state/load_monitor/router_inflight_load.rs)](https://github.com/sgl-project/sglang/blob/75fada63/sgl-router/src/state/load_monitor/router_inflight_load.rs).
- [3] Vikram Srivatsa, Zijian He, Reyna Abhyankar, Dongming Li, and Yiying Zhang, "Preble: Efficient Distributed Prompt Scheduling for LLM Serving," Proceedings of USENIX OSDI (2024), Section 4 (`E2E Time-Balanced Tree Scheduling`), [arXiv:2407.00234](https://arxiv.org/abs/2407.00234).
- [4] Ruoyu Qin et al., "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving," Proceedings of USENIX FAST (2025), Section 4.3 and Figure 11 (`Prediction-based Early Rejection`), [arXiv:2407.00079](https://arxiv.org/abs/2407.00079).
- [5] Michael Mitzenmacher, "The Power of Two Choices in Randomized Load Balancing," IEEE Transactions on Parallel and Distributed Systems 12(10), pp. 1094-1104 (2001), [DOI: 10.1109/71.963420](https://doi.org/10.1109/71.963420).
