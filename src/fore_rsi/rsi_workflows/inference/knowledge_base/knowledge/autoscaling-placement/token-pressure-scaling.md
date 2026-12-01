<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Size Replicas Through Uncached-Token and KV Pressure

Request-count and GPU-utilization autoscaling signals blind controllers to prompt-length shifts, prefix-cache hits, and single-rank KV exhaustion hidden behind healthy cluster averages. Driving scale-up from per-replica uncached prefill backlog and worst-rank KV residency pressure—with redistribution checks before scale-down—matches capacity to true token demand.

## Motivation

Ten 256-token prompts and ten 32K-token prompts have equal queue depth but very different compute and KV demand. Prefix reuse and skew across DP ranks further change capacity needs. Averaging two ranks at 0.95 and 0.15 KV pressure gives a comfortable-looking 0.55 while the hot rank may stop admission.

## Principles and Analysis

Use uncached queued prefill work, scheduled/queued decode contexts, KV capacity, active requests and ready workers with explicit units. Queued tokens divided by calibrated prefill tokens/s estimate backlog seconds; context demand divided by KV token capacity estimates memory pressure, not automatically TTFT. Shared prefixes occupy cache without proportional new prefill, so raw request lengths cannot simply be summed as executed work.

For cross-model service, TRE proposes `TSS_raw = (w_p*r_prefill + r_decode)/(active + w_q*waiting)`. The rates use tokens/s over the same window; request counts form the denominator and weights are dimensionless. Normalize its smoothed value by model/SLO-specific healthy boundary θ. Both raw TSS and θ have weighted tokens/s per weighted outstanding request; their ratio is dimensionless and below 1 signals a calibrated service deficit.

## Method

### Design

Retain per-engine demand rather than hiding hotspots in a pool average. Expansion responds to hot engines; contraction checks whether surviving engines can absorb redistributed work. Scaling still depends on routing distributing new work.

KV demand follows actual full-attention, MLA, sliding-window or hybrid allocation. Weight and cache dtype differ: faster FP8 weight computation does not reduce BF16 context residency. Unknown outputs, early EOS and rank partitioning affect estimates. The request layer owns its in-flight ledger, engines own scheduling/cache state, and the controller prepares observations for side-effect-free recommendations.

### Implementation

1. Collect each engine's queued uncached prefill, scheduled/queued decode context and KV capacity with freshness and layout scope.
2. Normalize prefill backlog by target context capacity or calibrated prefill token throughput, normalize decode demand as scheduled-plus-queued context divided by total KV token capacity, and combine both terms on colocated aggregate instances.
3. Request one extra Group when any engine meets its expansion threshold. Remove capacity only when all engines meet down thresholds and estimated redistributed pressure remains below the up threshold.
4. Apply controller bounds and lifecycle constraints. Encoder pools or unavailable/incomplete/stale observations hold current capacity within configured bounds.

Single-group full-attention capacity ratios must be extended carefully when hybrid cache groups or context parallelism (`PCP/DCP > 1`) partition KV state. llm-d's in-flight producer discounts hits, removes prefill contribution at stream start and request state at stream end/TTL eviction, and clears deleted-endpoint series. Its P/D triggers use summed prefill backlog divided by measured throughput and summed decode KV fractions, respectively. TRE separately calibrates TSS thresholds in a colocated hot-switch prototype.

## Results and Boundaries

Token and KV signals distinguish a length-mix change at constant request rate and expose rank-local capacity shortages. This reduces the mismatch of request-count scaling, but adding replicas alone cannot fix persistent routing skew. Forecasted output demand can overcount early EOS or miss long tails, while stale detailed state can be less useful than fresh coarse signals. TSS normalization enables calibrated cross-model comparison rather than treating raw tokens/s as equivalent service.

## References

- [llm-d in-flight producer](https://github.com/llm-d/llm-d-inference-scheduler/blob/5253f55516f496129248766d1e4b745daba68887/pkg/epp/framework/plugins/requestcontrol/dataproducer/inflightload/producer.go)
- [llm-d P/D prefill trigger](https://github.com/llm-d/llm-d/blob/277b34d062ff954435cf8b1b05efbd75090cf788/guides/workload-autoscaling/keda-epp-token-aware/pd-disaggregation/base/prefill-scaledobject.yaml)
- [llm-d decode trigger](https://github.com/llm-d/llm-d/blob/277b34d062ff954435cf8b1b05efbd75090cf788/guides/workload-autoscaling/keda-epp-token-aware/pd-disaggregation/base/decode-scaledobject.yaml)
- [TRE](https://arxiv.org/html/2609.29160v1)
- [TRE public artifact](https://github.com/zxzx9898/Token-service-share_Rebalancing_Engine)
