<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Align Static Device-Graph Batch Buckets to Traffic Quantiles and Share Graph Pool Lifetimes

Capturing CUDA, HIP, or MACA Graphs across dense linear batch sizes wastes gigabytes of HBM and tens of seconds of startup time, while coarse power-of-two buckets pad 35-request batches up to 64 and burn up to 45% extra matrix-engine compute. Optimizing bucket boundaries by dynamic programming over the empirical batch-size distribution, chaining buckets onto one descending shared memory pool, and precapturing folded metadata glue graphs before releasing unreserved allocator cache minimize padding waste, mid-traffic stalls, and HBM reservation.

## Background and Motivation

Decode steps in large language model serving execute hundreds of small kernels (RMSNorm, RoPE, quantized projections, MoE routers, and Custom AllReduce) per token. At small to medium batch sizes ($B \in [1, 128]$), CPU launch latency (3 to 8 $\mu$s per kernel) exceeds actual GPU execution time unless the decode step is captured into a static device graph replayed via one driver call [1, 4].

Because static device graphs bind fixed tensor shapes and fixed virtual buffer addresses, engines pre-capture a sorted ladder of batch buckets $\mathcal{B} = (b_1, b_2, \dots, b_M)$ and pad live batch $n \le b_M$ up to $b(n) = \min\{b_j \in \mathcal{B} : b_j \ge n\}$ [1, 2]. Three failure modes degrade naive graph setups:

- Over-capturing unused upper buckets: capturing 48 buckets up to $B = 512$ when per-rank concurrency never exceeds 12 or 64 wastes 15 to 90 seconds of startup time and steals gigabytes of HBM from paged KV pools [3].
- Under-bucketing active modes: jumping directly from $b_j = 32$ to $b_{j+1} = 64$ forces steady-state traffic hovering around $n = 36$ to execute 64-row GEMMs on every step.
- Mid-traffic lazy glue-graph syncs and driver HBM starvation: leaving auxiliary `MetadataGlueGraph` batch-and-row combinations to capture lazily during live traffic triggers 27 to 52 ms device synchronization stalls across lockstep DP/EP peers. Precapturing 100+ main and glue graphs at boot without calling `empty_cache()` afterwards can also leave 0.0 GiB of unreserved HBM for the GPU driver's first lazy kernel binary load.

## Applicability

Use quantile-aligned dynamic-programming graph bucketing, descending shared graph memory pools, and boot-time glue-graph precapture followed by `empty_cache()` on every CUDA, HIP, MACA, or Ascend ACL Graph serving runner [1, 2, 3]:

```text
Empirical batch histogram P(n) + bucket budget M
  --> 1. Cap b_max at actual per-rank KV or recurrent-slot concurrency ceiling
  --> 2. Solve exact O(M * B_max^2) DP minimizing expected padded latency E[T_graph(b(n))]
  --> 3. Capture buckets descending b_M -> b_1 inside one shared graph_pool_handle()
  --> 4. Fold & precapture all verify/draft glue-graph keys at boot, then call empty_cache()
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: Bellman dynamic-programming optimal bucket placement over empirical batch distributions, descending $b_M \to b_1$ capture inside one shared `graph_pool_handle()` [1, 4], zeroing dummy-slot sequence metadata on padded rows, folding unused raw-batch dimensions out of `(bs, has_accept)` glue keys for boot precapture, and post-precapture allocator cache release hold across all static device-graph runtimes and serving engines.
- Tier 2 recalibrated parameters: measure total per-step launch savings $N_{\text{kernels}} \tau_{\text{launch}}$ versus per-sequence marginal GPU cost $\alpha(L_{\text{ctx}})$, multiply sequence batch stops by speculative verification width $s_q = 1 + K$ when sizing workspace tokens $B_{\text{tokens}} = s_q \cdot B_{\text{seqs}}$, and verify driver free HBM exceeds native module-load headroom ($\ge 64\text{ MiB}$) after precapture.
- Tier 3 allocator and runtime specifics: when PyTorch disables cross-stream capture reuse by default, restrict `record_stream` on dual-stream graphs strictly to sub-megabyte metadata tensors so multi-tens-of-megabyte activation slabs reuse across layers, and break runner-to-backend reference cycles before `gc.collect()` during hot recapture [3].

## Principles and Analysis

### Expected Padded Step Latency and Dynamic-Programming Optimal Ladder

Model captured step latency at bucket size $b$ via affine hardware cost $T_{\text{graph}}(b) = \tau_0 + \alpha b$ (fixed replay floor $\tau_0$ plus marginal per-sequence cost $\alpha$) versus eager execution $T_{\text{eager}}(n) = N_{\text{kernels}} \tau_{\text{launch}} + \tau_0 + \alpha n$. Graph replay wins whenever padding tax stays below saved launch overhead, $b - n < N_{\text{kernels}} \tau_{\text{launch}} / \alpha$.

Given empirical batch-size probabilities $p(n)$ over $n \in \{1, \dots, B_{\max}\}$ and $M$ captured buckets $1 \le b_1 < \dots < b_M = B_{\max}$ ($b_0 = 0$), minimizing expected step latency reduces to minimizing expected padded batch size $\sum_{j=1}^M b_j \sum_{n=b_{j-1}+1}^{b_j} p(n)$. With interval cost $W(u, v) = v \sum_{n=u+1}^v p(n)$, Bellman's optimality equation finds the exact global minimum in $O(M \cdot B_{\max}^2)$ arithmetic:

$$
\mathrm{DP}[m, v] = \min_{m - 1 \le u < v} \Big(\mathrm{DP}[m - 1, u] + W(u, v)\Big), \qquad \mathrm{DP}[1, v] = W(0, v)
$$

### Shared Graph Pool Lifetime, Glue-Key Folding, and Post-Precapture Driver Headroom

Let $S_{\text{temp}}(b_j)$ denote transient activation workspace bytes for bucket $b_j$. Private per-bucket pools reserve $\sum_{j=1}^M S_{\text{temp}}(b_j)$ additively, whereas passing one shared `torch.cuda.graph_pool_handle()` and capturing descending ($b_M \to b_{M-1} \to \dots \to b_1$) [1, 4] lets every smaller bucket alias virtual addresses inside $b_M$'s peak slab:

$$
S_{\text{HBM}}^{\text{shared}}(\mathcal{B}) = S_{\text{temp}}(b_M) \ll \sum_{j=1}^M S_{\text{temp}}(b_j)
$$

In multi-rank speculative decoding over buckets $\mathcal{B} = (1, \dots, B_{\max})$ ($B_{\max} = 12$), verification requires $\sum_{b \in \mathcal{B}} (b + 1) = 90$ valid-vs-padded `MetadataGlueGraph` keys, while draft-extend tracks $\sum_{b \in \mathcal{B}} b = 78$ keys if keyed redundantly on `(bs, raw_bs, has_accept)`. Folding draft-extend keys to `(bs, has_accept)` when sequence lengths are device-resident collapses active draft-extend keys from 78 to $|\mathcal{B}| = 12$ (24 across boolean acceptance states), letting `init_cuda_graphs` precapture all $90 + 24 = 114$ glue graphs in ~0.23 GiB at boot with zero mid-benchmark synchronization stalls. Because precapturing main plus glue graphs can expand PyTorch's reserved caching-allocator segments to 100% of physical HBM (leaving 0 B of raw driver free memory even when 3+ GiB sit unallocated inside PyTorch's cache), calling `torch.cuda.empty_cache()` immediately at the end of startup graph capture returns unused reserved segments to the driver so first-request lazy kernel binary loads (`cuModuleLoad`) never abort with driver OOM.

## Method and Implementation

Upstream module coordinates are documented in [code_refs.md](./workload-aligned-cuda-graph-bucketing-and-pool-lifetimes/code_refs.md). The companion directory packages the Bellman bucket optimizer, shared-pool high-water-mark model, and boot glue-precapture driver-headroom planner in [graph_bucketing.py](./workload-aligned-cuda-graph-bucketing-and-pool-lifetimes/graph_bucketing.py) alongside its sub-second falsification probe in [verify_probe.py](./workload-aligned-cuda-graph-bucketing-and-pool-lifetimes/verify_probe.py):

```python
from __future__ import annotations

import numpy as np


def solve_optimal_bucket_ladder(batch_probs: np.ndarray, *, max_buckets: int) -> tuple[int, ...]:
    """Return sorted batch buckets `b_1 < ... < b_M = len(batch_probs)` minimizing `E[b(n)]`."""
    b_max = len(batch_probs)
    probs = batch_probs.astype(np.float64) / float(np.sum(batch_probs))
    m_eff = min(max_buckets, b_max)
    prefix = np.concatenate(([0.0], np.cumsum(probs)))
    dp = np.full((m_eff + 1, b_max + 1), np.inf, dtype=np.float64)
    parent = np.zeros((m_eff + 1, b_max + 1), dtype=np.int32)
    for v in range(1, b_max + 1):
        dp[1, v] = float(v) * prefix[v]
    for m in range(2, m_eff + 1):
        for v in range(m, b_max + 1):
            u_vals = np.arange(m - 1, v)
            costs = dp[m - 1, u_vals] + float(v) * (prefix[v] - prefix[u_vals])
            best = int(np.argmin(costs))
            dp[m, v] = float(costs[best])
            parent[m, v] = int(u_vals[best])
    rev: list[int] = []
    cur = b_max
    for m in range(m_eff, 0, -1):
        rev.append(cur)
        cur = int(parent[m, cur])
    return tuple(reversed(rev))
```

Run the standalone falsification probe to verify $>32\%$ padded-compute reduction over power-of-two ladders, $>65\%$ shared-pool HBM savings over private pools, long-context eager crossover, and `90 + 24` folded glue-graph precapture plus `empty_cache()` driver OOM protection:

```bash
python3 -B knowledge/inference/compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes/verify_probe.py
```

## Experimental Setup

Descending shared-pool batch ladders are deployed in SGLang [1] and vLLM V1 [2] over `torch.cuda.graph_pool_handle` [4]. In RSInfer Section 6.3 [3], pruning unused upper buckets to active DP-rank concurrency (16 targeted buckets instead of 48 generic buckets) cut 4-GPU DS4.1 graph recapture time from over 14 s to 2.64 s. Boot-time precapture of folded $90 + 24 = 114$ verification and draft-extend `MetadataGlueGraph` instances paired with post-capture `empty_cache()` was validated on a 24-GPU $3 \times 8$ 1P2D serving cluster (16 DP/EP decode ranks of 64 GiB GPUs capturing buckets $1 \dots 12$ with $s_q = 6$ speculative verification).

## Results and Boundaries

Replacing generic power-of-two or dense private-pool ladders with quantile-aligned descending shared-pool buckets and boot-precaptured glue graphs improves startup time, steady-state TPOT, tail jitter, and HBM headroom simultaneously:

| Graph Strategy | Captured Graphs | Expected Padded Batch / Stalls | Reserved Pool / Driver Free HBM | Capture / Replay Outcome |
| --- | --- | --- | --- | --- |
| Dense 1..64 private pools | 64 | 27.6 (0% pad) | 12.3 GiB reserved (OOM risk) | 18.5 s capture |
| Coarse powers-of-two (1..64) shared | 7 | 47.9 (+73% pad waste) | 352 MiB shared | 1.8 s capture, slow mid-batch TPOT |
| Quantile-DP ladder (1,2,4,16,35,38,64) | 7 | 28.4 (+2.9% pad) | 352 MiB shared | 1.8 s capture, near-optimal TPOT |
| Lazy `MetadataGlueGraph` vs boot `90+24` + `empty_cache()` | 114 glue (+0.23 GiB) | 27..52 ms mid-run stalls -> 0 stalls | 0.00 GiB -> 3.51 GiB driver free | 2,512/2,512 graph hits, 0 module-load OOM |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: retain `[1, 2, 4, 8]` low-latency anchor buckets alongside high-concurrency quantile stops so tail drain waves never pad $n = 1$ to 32, and switch back to ungraphed eager execution once long-context marginal cost $\alpha(b(n) - n)$ exceeds saved launch overhead $N_{\text{kernels}} \tau_{\text{launch}}$.
- Tier 2 hardware recalibration: size workspace tokens by $s_q \cdot B_{\text{seqs}}$ under $K$-step speculative verification, and align `cuda_graph_max_bs` to per-rank scheduler ceilings (`ceil(max_running_requests / attn_dp_size)`).
- Tier 3 lifecycle invariants: always iterate `reversed(sorted_buckets)` during shared-pool capture to avoid 1.3x..1.8x ascending fragmentation, and run `torch.cuda.empty_cache()` at the end of startup graph initialization.

## Pitfalls and Troubleshooting

### Capturing Shared-Pool Buckets in Ascending Order (`1 -> 64`) or Retaining Reference Cycles

Capturing `bs=1` first allocates narrow segments that larger buckets cannot reuse, fragmenting the shared graph pool by 1.3x to 1.8x compared to descending 64-to-1 capture [1, 4]. Equally, leaving bound closures or backend metadata pointing back to an old runner during hot reload pins the entire previous `graph_pool_handle` slab (+1.36 GiB) [3]; clear graph dicts and run `gc.collect()` before `empty_cache()`.

### Padding Dummy Slots With Non-Zero Sequence Metadata

Inside a padded replay ($n = 35$ real requests in bucket $b = 38$), slots $35 \dots 37$ still execute attention and MoE dispatch. Leaving stale KV page indices or positive `cache_seqlens` in padded rows reads thousands of unused KV pages and perturbs MoE routing. Set `topk_ids` on padded rows to $-1$ and zero padded sequence lengths so dummy writes stay isolated from valid KV slots [1].

### Omitting `empty_cache()` After Precapturing Dual-Stream and Glue Graphs

When dual-stream MoE decode graphs and 114 `MetadataGlueGraph` instances precapture at boot, PyTorch's caching allocator can reserve 100% of physical HBM even while 3.4 GiB sit unallocated inside its internal cache. Without an immediate `torch.cuda.empty_cache()`, the GPU driver fails to allocate outside PyTorch's pool on the first live request's lazy Triton binary load.

## Related Work

NVIDIA TensorRT-LLM optimization profiles, vLLM's descending `graph_pool_handle` runner [2], and SGLang's decode, piecewise prefill, and glue-graph runners [1] established shared-pool batch bucketing, while RSInfer [3] automated live bucket pruning and zero-leak pool teardown.

Within `knowledge/inference/`, coordinate live bucket recapture via [in-process-binding-radius-hot-reload](../compiler-runtime/in-process-binding-radius-hot-reload.md), pair multi-step $s_q = 1 + K$ and glue-graph precapture with [device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md), enforce tiered cross-stream `record_stream` pool reuse in [shape-routed-collectives-and-moe-dispatch-overlap](../parallelism-communication/shape-routed-collectives-and-moe-dispatch-overlap.md), and align scheduler admission caps in [chunked-prefill-budgets-and-kv-watermark-admission](../engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md).

## References

- [1] SGLang Descending Shared-Pool Decode, Metadata Glue, and Piecewise Prefill CUDA Graph Runners (`DecodeCudaGraphRunner` and `PrefillCudaGraphRunner`). [sgl-project/sglang@75fada63 (decode_cuda_graph_runner.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py); [prefill_cuda_graph_runner.py](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py)
- [2] vLLM V1 CUDA Graph Bucketing and Piecewise Compilation Architecture. [vllm-project/vllm@a29e776c](https://github.com/vllm-project/vllm/tree/a29e776c)
- [3] RSInfer: Rethinking Inference Infrastructure When AI Agents Become the Systems Engineers (2026), Section 6.3 graph bucket pruning and 0 GiB memory reclamation. [arXiv:2612.05815](https://arxiv.org/abs/2612.05815)
- [4] PyTorch CUDA Graph Memory Pool Lifetime Specification (`torch.cuda.graph_pool_handle`). [PyTorch CUDA Graphs Documentation](https://pytorch.org/docs/stable/notes/cuda.html#graph-memory-management)
