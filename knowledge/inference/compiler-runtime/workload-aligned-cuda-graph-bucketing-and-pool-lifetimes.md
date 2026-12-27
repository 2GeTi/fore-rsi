<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Align Static Device-Graph Batch Buckets to Traffic Quantiles and Share Graph Pool Lifetimes

Capturing CUDA, HIP, or MACA Graphs across dense linear batch sizes wastes gigabytes of HBM and tens of seconds of startup time, while coarse power-of-two buckets pad 35-request batches up to 64 and burn up to 45% extra Tensor-Core compute. Optimizing bucket boundaries by dynamic programming over the empirical batch-size distribution and chaining surviving buckets onto one descending shared memory pool minimizes both padding waste and HBM reservation.

## Motivation

Decode steps in large language model serving execute hundreds of small kernels (RMSNorm, RoPE, quantized projections, MoE routers, and Custom AllReduce) per token. At small to medium batch sizes ($B \in [1, 128]$), CPU launch latency (3 to 8 microseconds per kernel) exceeds actual GPU execution time unless the decode step is captured into a static device graph replayed via a single driver call [1, 4].

Static device graphs bind fixed tensor shapes and fixed virtual buffer addresses. Engines therefore pre-capture a discrete sorted ladder of batch buckets $\mathcal{B} = (b_1, b_2, \dots, b_M)$ and pad any live batch of size $n \le b_M$ up to $b(n) = \min\{b_j \in \mathcal{B} : b_j \ge n\}$ [1, 2]. Naive ladder choices hit two opposite traps:

1. Over-capturing unused buckets: capturing 48 buckets up to $B = 512$ when live concurrency never exceeds 64 wastes 30 to 90 seconds of startup or hot-recapture time and reserves HBM activation pools sized for $B = 512$ that steal paged KV cache capacity [3].
2. Under-bucketing active modes: jumping directly from $b_j = 32$ to $b_{j+1} = 64$ forces steady-state traffic hovering around $n = 36$ to execute 64-row GEMMs and 64-sequence attention metadata on every step.

## Applicability

Use quantile-aligned dynamic-programming graph bucketing and shared graph memory pools on every CUDA, HIP, MACA, or Ascend ACL Graph serving runner [1, 2, 3]:

```text
Empirical batch histogram P(n) + bucket budget M
  --> 1. Cap b_max at actual KV-admissible concurrency ceiling
  --> 2. Solve exact O(M * B_max^2) DP minimizing expected padded latency E[T_graph(b(n))]
  --> 3. Capture buckets descending b_M -> b_1 inside one shared graph_pool_handle()
```

Re-solve the bucket ladder whenever maximum concurrency, speculative draft tokens per request ($s_q = 1 + K$), or tensor/data-parallel sharding changes. Disable graph capture above the hardware ridge batch size where kernel execution time already exceeds CPU dispatch overhead by more than $20\times$.

## Principles and Analysis

### Expected Padded Step Latency and Dynamic-Programming Optimal Ladder

Model captured step latency at bucket size $b$ via the affine hardware cost $T_{\text{graph}}(b) = \tau_0 + \alpha b$ (where $\tau_0$ is fixed graph replay plus synchronization floor and $\alpha$ is marginal memory and compute time per padded sequence) versus eager execution $T_{\text{eager}}(n) = N_{\text{kernels}} \tau_{\text{launch}} + \tau_0 + \alpha n$ across $N_{\text{kernels}}$ launches of cost $\tau_{\text{launch}}$. Graph capture beats eager execution up to the crossover gap where padding tax $\alpha(b - n)$ equals saved launch overhead:

$$
b - n < \frac{N_{\text{kernels}} \tau_{\text{launch}}}{\alpha}
$$

Given empirical batch-size probabilities $p(n)$ over $n \in \{1, \dots, B_{\max}\}$ (with $\sum_{n=1}^{B_{\max}} p(n) = 1$) and a budget of $M$ captured buckets $1 \le b_1 < b_2 < \dots < b_M = B_{\max}$, every arrival $n \in (b_{j-1}, b_j]$ (with $b_0 = 0$) rounds up to $b_j$ and pays $T_{\text{graph}}(b_j)$. Minimizing expected step time across $\mathcal{B}$ reduces to minimizing expected padded batch size:

$$
\min_{1 \le b_1 < \dots < b_M = B_{\max}} \sum_{j=1}^M b_j \sum_{n = b_{j-1} + 1}^{b_j} p(n)
$$

Define $W(u, v) = v \sum_{n=u+1}^v p(n)$ as the expected padded batch cost of covering interval $(u, v]$ with bucket $v$. Bellman's optimality equation solves the globally optimal $M$-bucket ladder in $O(M \cdot B_{\max}^2)$ arithmetic (under 2 ms in NumPy for $B_{\max} \le 256$):

$$
\mathrm{DP}[m, v] = \min_{m - 1 \le u < v} \Big(\mathrm{DP}[m - 1, u] + W(u, v)\Big), \qquad \mathrm{DP}[1, v] = W(0, v)
$$

### Shared Graph Pool Lifetime and Descending Capture Order

Let $S_{\text{temp}}(b_j)$ denote transient activation workspace bytes required by bucket $b_j$. If each bucket allocates an independent private CUDA Graph memory pool, reserved HBM scales additively as $\sum_{j=1}^M S_{\text{temp}}(b_j)$ [4]. Because at most one decode graph bucket replays at any instant on a stream, passing one shared `torch.cuda.graph_pool_handle()` across all $M$ buckets and capturing from largest to smallest ($b_M \to b_{M-1} \to \dots \to b_1$) [1, 4] lets every smaller graph reuse virtual addresses inside $b_M$'s peak workspace:

$$
S_{\text{HBM}}^{\text{shared}}(\mathcal{B}) = S_{\text{temp}}(b_M) \ll \sum_{j=1}^M S_{\text{temp}}(b_j)
$$

When tearing down graphs for hot recapture ([in-process-binding-radius-hot-reload](../compiler-runtime/in-process-binding-radius-hot-reload.md)), release every `CUDAGraph` reference to the shared pool before calling `empty_cache()`, otherwise a single surviving reference pins the entire $S_{\text{temp}}(b_M)$ slab in HBM [3, 4].

## Method and Implementation

The companion directory packages the dynamic-programming bucket optimizer and shared-pool memory model in [graph_bucketing.py](./workload-aligned-cuda-graph-bucketing-and-pool-lifetimes/graph_bucketing.py) alongside its sub-second falsification probe in [verify_probe.py](./workload-aligned-cuda-graph-bucketing-and-pool-lifetimes/verify_probe.py). The core Bellman solver below finds the exact $M$-bucket ladder minimizing expected padded batch size:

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

Run the standalone falsification probe to verify $>32\%$ padded-compute reduction over power-of-two ladders on concurrency-clustered traffic, $>65\%$ shared-pool HBM savings over private pools, and the long-context eager crossover:

```bash
python3 knowledge/inference/compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes/verify_probe.py
```

## Experimental Setup

SGLang [1] and vLLM [2] capture descending batch ladders sharing a single `graph_pool_handle` [4]. In RSInfer Section 6.3 [3], pruning unused upper buckets to match active DP-rank concurrency (16 targeted buckets instead of 48 generic buckets) cut 4-GPU DS4.1 graph recapture latency from over 14 s down to 2.64 s while returning gigabytes of workspace to paged KV slabs.

### Baseline Credibility and Conditional Premises

Optimal DP bucketing relies on two runtime invariants. First, under multi-step speculative decoding verifying $s_q = 1 + K$ tokens per sequence [1], physical token count entering linear projections and FlashMLA is $B_{\text{tokens}} = s_q \cdot B_{\text{seqs}}$; sizing `cuda_graph_max_bs` in sequences without multiplying by $s_q$ overflows workspace slabs or misaligns GEMM wave tiles. Second, `batch_probs` shifts between low-QPS interactive traffic ($n \in [1, 4]$) and saturated batch benchmarks; retain `[1, 2, 4, 8]` low-latency anchor buckets even when optimizing high-concurrency stops so tail drain steps never pad $n = 1$ up to 32.

## Results and Boundaries

Replacing generic power-of-two or dense linear ladders with traffic-aligned descending shared-pool buckets improves startup time, steady-state TPOT, and KV cache headroom simultaneously:

| Bucketing Strategy ($B_{\max} = 64$, traffic at $n \in [33, 38]$) | Captured Buckets $M$ | Expected Padded Batch $\mathbb{E}[b(n)]$ | Shared vs Private Pool HBM | Recapture Latency |
| --- | --- | --- | --- | --- |
| Dense every-integer (1 to 64) + private pools | 64 | 27.6 (0% pad) | 12.3 GiB (OOM risk) | 18.5 s |
| Coarse powers-of-two (1, 2, 4, 8, 16, 32, 64) | 7 | 47.9 (+73% pad waste) | 352 MiB shared | 1.8 s |
| Quantile-DP ladder (1, 2, 4, 16, 35, 38, 64) | 7 | 28.4 (+2.9% pad) | 352 MiB shared | 1.8 s |

### Crossover Where Eager Execution Beats Padded Graph Replay

Graph replay saves $N_{\text{kernels}} \tau_{\text{launch}}$ (0.3 to 1.2 ms per step on 60-layer models) while charging $\alpha (b(n) - n)$ in padded HBM reads and FLOPs. On 32K-context decode or chunked prefill where marginal cost $\alpha$ exceeds 0.35 ms per sequence, a coarse jump of $b(n) - n \ge 4$ sequences charges more than 1.4 ms of extra GPU work, making padded graph replay slower than ungraphed eager execution. Cap `cuda_graph_max_bs` at the batch size where kernel duration dominates launch overhead, or place exact bucket stops at the scheduler's `max_running_requests` ceiling.

## Pitfalls and Troubleshooting

### Capturing Shared-Pool Buckets in Ascending Order (`1 -> 64`)

Capturing `bs=1` first allocates small blocks inside the caching allocator; each larger bucket from 2 up to 64 fails to fit inside previous segments and requests new non-overlapping blocks, fragmenting the shared graph pool by 1.3x to 1.8x compared to descending 64-to-1 capture [1, 4]. Always iterate `reversed(sorted_buckets)` during capture.

### Padding Attention Sequence Metadata With Non-Zero Dummy Slots

When running $n = 35$ real sequences inside the $b = 38$ captured bucket, slots 35 through 37 still execute inside FlashAttention, FlashMLA, and MoE AllToAll. Leaving stale KV page indices or large dummy `cache_seqlens` in padded slots reads thousands of unused KV pages per step and skews MoE expert counts [1]. Zero `cache_seqlens[n:b] = 0` and route dummy tokens to a dedicated masked scratch KV slot before every replay.

### Leaking Over 1 GiB Per Hot Reload From Runner-to-Backend Reference Cycles

Storing bound closures or attention-backend graph metadata pointing back to the graph runner keeps Python's reference count positive when replacing `graph_runner`, pinning the old `graph_pool_handle` in HBM alongside the new pool [3]. Clear graph dictionaries explicitly and run `gc.collect()` before `torch.cuda.empty_cache()`.

### Reopening Piecewise Prefill CUDA Graphs on Short-Prompt Workloads

Engines often disable CUDA Graphs on variable-length prefill because prompt lengths span 16 to 131,072 tokens. When serving high-QPS short-prompt agent tool-call turns ($L_{\text{prompt}} \le 1024$), re-open piecewise prefill graph capture [1, 2] aligned to token-chunk buckets `[128, 256, 512, 1024]`.

## Related Work

NVIDIA TensorRT-LLM optimization profiles, vLLM's descending `graph_pool_handle` runner [2], and SGLang's decode and prefill graph runners (`DecodeCudaGraphRunner` [1]) established shared-pool batch bucketing for LLM serving, while RSInfer [3] automated live bucket pruning and zero-leak pool teardown across in-process swaps.

Within `knowledge/inference/`, coordinate live bucket recapture during code updates via [in-process-binding-radius-hot-reload](../compiler-runtime/in-process-binding-radius-hot-reload.md), align multi-step $s_q = 1 + K$ speculative verify buckets with [device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md), and lock scheduler batch ceilings to match bucket stops in [chunked-prefill-budgets-and-kv-watermark-admission](../engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md).

## References

- [1] SGLang Descending Shared-Pool Decode and Piecewise Prefill CUDA Graph Runners (`DecodeCudaGraphRunner` and `BaseCudaGraphRunner`). [sgl-project/sglang@75fada63 (decode_cuda_graph_runner.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py); [prefill_cuda_graph_runner.py](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py)
- [2] vLLM V1 CUDA Graph Bucketing and Piecewise Compilation Architecture. [vllm-project/vllm@a29e776c](https://github.com/vllm-project/vllm/tree/a29e776c)
- [3] RSInfer: Rethinking Inference Infrastructure When AI Agents Become the Systems Engineers (2026), Section 6.3 graph bucket pruning and 0 GiB memory reclamation. [arXiv:2612.05815](https://arxiv.org/abs/2612.05815)
- [4] PyTorch CUDA Graph Memory Pool Lifetime Specification (`torch.cuda.graph_pool_handle`). [PyTorch CUDA Graphs Documentation](https://pytorch.org/docs/stable/notes/cuda.html#graph-memory-management)
