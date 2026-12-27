<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Radix Prefix Caching, Layer-Pipelined KV Prefetch, and Query-Aware Bounding-Box Selection Scale Long-Context KV Caches

Recomputing shared multi-turn and agentic tool prefixes burns redundant prefill FLOPs, while streaming 64K-token HBM KV caches on every decode step bottlenecks memory bandwidth and static sink-plus-window eviction drops mid-context needles. Combining reference-counted LRU `RadixCache` prefix trees, layer-pipelined host-DRAM prefetching, and Quest channel-wise min/max bounding-box top-k page selection cuts both TTFT and decode KV read volume without discarding retrievable facts.

## Motivation

Multi-turn chat, coding agents, and multi-document RAG workflows exert three simultaneous pressures on the Key-Value (KV) subsystem:

1. Redundant prefix prefill across turns and branches: in an agentic trajectory or tree-of-thought search, 80% to 95% of prompt tokens repeat system instructions, tool schemas, and prior turns. Without block-level prefix sharing [1, 2], every turn re-runs quadratic prefill over the entire history.
2. Host-DRAM offload stalls across turns: GPU HBM holds only a few hundred thousand KV tokens after weights and workspace slabs, whereas host DDR5 DRAM holds 512 GiB to 2 TiB at under 5% cost per gigabyte. Synchronously copying a 16K-token cached prefix over PCIe Gen5 (52 GB/s effective) right before prefill blocks the GPU stream unless layer $l + 1$ prefetches asynchronously behind layer $l$'s compute [4].
3. Decode KV bandwidth saturation and static-eviction amnesia: at $L_{\text{ctx}} = 65\,536$ tokens, reading every historical KV page on every decode step makes attention HBM-bandwidth bound. Static token-eviction policies such as H2O or StreamingLLM [5] permanently discard mid-context tokens; if turn 4 asks for an API key or numeric constant mentioned at token 19,400, permanently evicted tokens can never be recovered [3].

## Applicability

Combine block-aligned `RadixCache` prefix sharing ($B_{\text{page}} = 16$ or 64 tokens) [1, 2], dual-stream layer-pipelined DRAM-to-HBM KV prefetching [4], and non-destructive Quest query-aware bounding-box top-$k$ page selection [3] (retaining all KV pages in memory while loading only top-$k$ relevant pages plus sink and local window pages into the decode attention kernel):

```text
Incoming prompt tokens    --> Match longest page-aligned prefix in RadixCache (inc lock_ref)
  |-- In HBM              --> Zero-copy page-table gather -> compute tail tokens only
  +-- In Host DRAM tier   --> Async DMA stream prefetches layer l+1 KV while GPU computes layer l
Long-context decode step  --> Score 16-token page [K_min, K_max] metadata (1/8 key bytes) against q_t
                          --> Gather [sink pages + local window + top-k scored pages] into FlashAttn
```

Keep full exact KV attention on short contexts ($L_{\text{ctx}} \le 4096$) or compressed MLA caches where total KV read latency already accounts for under 15% of decode step time.

## Principles and Analysis

### Ref-Counted Radix Prefix Trees (`RadixCache`) and Leaf-First LRU Eviction

Represent cached token sequences at page granularity $B_{\text{page}}$ inside a compressed radix tree [1, 2] where each edge stores a page-aligned token span $s_e$ and physical KV page indices $P_e$, and each node $u$ maintains two counters:

- `lock_ref(u) >= 0`: count of currently running active requests traversing node $u$ (strictly non-evictable; incremented along the matched ancestor path on admission and decremented on completion).
- `last_access_tick(u)`: monotonic timestamp updated on every prefix hit.

Every internal node $u$ with active child $v$ satisfies `lock_ref(u) >= lock_ref(v)`, and an internal node with zero active requests (`lock_ref(u) == 0`) cannot release its KV pages while any un-evicted descendant leaf $w$ still depends on $u$'s prefix context. Eviction therefore pops strictly from unlocked leaf nodes (`lock_ref(w) == 0` with empty child set) ordered by `last_access_tick(w)` [2], guaranteeing prefix-consistent reclamation with zero dangling holes.

### Layer-Pipelined DRAM-to-HBM Prefetch Overlap Condition

When a matched prefix of $L_{\text{hit}}$ tokens resides in pinned host DRAM at $b_{\text{layer}}$ KV bytes per token per layer rather than in HBM, the scheduler compares two recovery paths against GPU prefill recomputation:

1. Recompute latency per layer across $P_{\text{layer}}$ active parameters and $H$ heads of width $d_h$: $T_{\text{recomp}}(L_{\text{hit}}) \approx \frac{2 L_{\text{hit}} P_{\text{layer}} + 2 H d_h L_{\text{hit}}^2}{\text{Peak}_{\text{FLOPs}}}$.
2. Asynchronous PCIe DMA copy latency per layer with launch floor $\tau_{\text{DMA}}$ and bandwidth $\text{BW}_{\text{PCIe}}$: $T_{\text{DMA}}(L_{\text{hit}}) = \tau_{\text{DMA}} + \frac{L_{\text{hit}} \, b_{\text{layer}}}{\text{BW}_{\text{PCIe}}}$.

Streaming layer $(l + 1)$'s KV pages on a dedicated `cudaStreamNonBlocking` copy stream while the compute stream processes layer $l$'s active compute $T_{\text{comp,layer}}$ hides host-to-device transfer completely whenever $T_{\text{DMA}}(L_{\text{hit}}) \le T_{\text{comp,layer}}$. Even when $T_{\text{DMA}} > T_{\text{comp,layer}}$, pipelined DMA beats GPU recomputation whenever:

$$
\max\!\left(T_{\text{DMA}}(L_{\text{hit}}), T_{\text{comp,layer}}\right) < T_{\text{comp,layer}} + T_{\text{recomp}}(L_{\text{hit}}) \iff \frac{b_{\text{layer}}}{\text{BW}_{\text{PCIe}}} < \frac{2 P_{\text{layer}} + 2 H d_h L_{\text{hit}}}{\text{Peak}_{\text{FLOPs}}} + \frac{T_{\text{comp,layer}}}{L_{\text{hit}}}
$$

Compressed latent caches (MLA at $b_{\text{layer}} = 1152$ BF16 bytes per token per layer versus 8,192 bytes on GQA-8) shrink $T_{\text{DMA}}$ by $7\times$ to $14\times$, shifting PCIe Gen5 (52 GB/s) into full zero-stall overlap across multi-turn workloads.

### Query-Aware Bounding-Box Page Selection (Quest)

Partition a sequence's cached keys $K \in \mathbb{R}^{L_{\text{ctx}} \times d_h}$ into pages $\mathcal{P}_p$ of $B_{\text{page}}$ tokens ($p = 0, \dots, N_p - 1$). On page insertion, record channel-wise minimum and maximum summary vectors $k_p^{\min}, k_p^{\max} \in \mathbb{R}^{d_h}$ [3]:

$$
k_{p, d}^{\min} = \min_{t \in \mathcal{P}_p} K_{t, d}, \qquad k_{p, d}^{\max} = \max_{t \in \mathcal{P}_p} K_{t, d} \qquad (d = 1, \dots, d_h)
$$

For any decode query vector $q \in \mathbb{R}^{d_h}$, every key $K_t$ inside page $\mathcal{P}_p$ satisfies $q_d K_{t, d} \le \max(q_d k_{p, d}^{\min}, q_d k_{p, d}^{\max})$ coordinate by coordinate, yielding a tight upper bound $U_p(q)$ on the maximum pre-softmax dot product anywhere inside page $p$ [3]:

$$
\max_{t \in \mathcal{P}_p} \langle q, K_t \rangle \le U_p(q) = \sum_{d=1}^{d_h} \max\!\left(q_d \, k_{p, d}^{\min}, \; q_d \, k_{p, d}^{\max}\right)
$$

Evaluating $U_p(q)$ reads only $2 / B_{\text{page}}$ of key memory (one eighth of keys and zero values at $B_{\text{page}} = 16$). Selecting the top-$k$ highest-$U_p(q)$ interior pages alongside the initial attention-sink page ($p = 0$) [5] and most recent local window page ($p = N_p - 1$) retains high-attention mid-context needles dynamically per query step while cutting total KV HBM reads by $4\times$ to $10\times$ [3].

## Method and Implementation

The companion directory packages the reference-counted `RadixPrefixCache`, the layer-pipelined PCIe DRAM prefetch planner, and Quest bounding-box page selector in [radix_prefetch_quest.py](./tiered-kv-prefetch-and-query-aware-page-selection/radix_prefetch_quest.py) alongside its sub-second falsification probe in [verify_probe.py](./tiered-kv-prefetch-and-query-aware-page-selection/verify_probe.py). The pipelined DRAM prefetch planner and Quest upper-bound scorer evaluate transfer overlap and top-$k$ page selection directly:

```python
from __future__ import annotations

import numpy as np


def should_prefetch_dram_kv(
    *,
    hit_tokens: int,
    num_layers: int,
    kv_bytes_per_token_per_layer: int,
    active_layer_compute_ms: float,
    pcie_bw_bytes_per_s: float = 52e9,
    active_params_per_layer: float = 6.0e8,
    peak_flops_per_s: float = 300e12,
) -> tuple[bool, float, float]:
    """Return `(use_prefetch, pipelined_ms, recompute_ms)` across `num_layers`."""
    l_hit = float(hit_tokens)
    dma_ms = 0.015 + (l_hit * float(kv_bytes_per_token_per_layer) / pcie_bw_bytes_per_s) * 1e3
    recomp_ms = ((2.0 * l_hit * active_params_per_layer + 32768.0 * l_hit * l_hit) / peak_flops_per_s) * 1e3
    pipe_total = dma_ms + float(num_layers - 1) * max(active_layer_compute_ms, dma_ms) + active_layer_compute_ms
    recomp_total = float(num_layers) * (active_layer_compute_ms + recomp_ms)
    return pipe_total < recomp_total, pipe_total, recomp_total


def quest_page_upper_bounds(query: np.ndarray, keys_paged: np.ndarray) -> np.ndarray:
    """Compute Quest coordinate-wise upper bound `U_p(q)` across `[num_pages, page_size, d_head]`."""
    k_min = np.min(keys_paged, axis=1)
    k_max = np.max(keys_paged, axis=1)
    return np.sum(np.maximum(query[None, :] * k_min, query[None, :] * k_max), axis=1)
```

Run the standalone falsification probe to confirm active-prefix lock protection on `RadixPrefixCache`, $>4\times$ pipelined PCIe Gen5 prefetch speedup on MLA KV (and PCIe Gen3 uncompressed-MHA recompute fallback), and 100% mid-context needle recall under 16% KV read bytes:

```bash
python3 knowledge/inference/kv-cache/tiered-kv-prefetch-and-query-aware-page-selection/verify_probe.py
```

## Experimental Setup

SGLang [1, 2] benchmarked `RadixAttention` across multi-turn chat, few-shot learning, tree-of-thought search, and structured decoding on A10G and A100 GPUs, achieving up to 5x higher throughput and 65% to 85% lower TTFT from prefix hits. Quest [3] evaluated $B_{\text{page}} = 16$ bounding-box page selection on Llama-2-7B-32K and LongChat-32K across PG-19, Passkey-Retrieval, and LongBench, matching full-KV accuracy at 12.5% to 25% page budgets (2.23x end-to-end decode speedup and 7.03x attention speedup).

### Baseline Credibility and Conditional Premises

Two physical invariants govern sparse page selection and host-tier prefetching. First, Quest stores post-RoPE keys inside `[K_min, K_max]` bounding boxes [3] because FlashAttention consumes post-RoPE keys; if a model uses dynamic NTK or YaRN context-extension scaling that re-rotates existing KV caches on overflow, bounding-box metadata must refresh alongside re-rotated pages. Second, Quest reduces decode HBM read bandwidth rather than total KV memory capacity, because all $N_p$ pages remain stored in HBM or host DRAM [4] so subsequent queries can recall any earlier page.

## Results and Boundaries

Combining radix prefix sharing, layer-pipelined DRAM prefetching, and query-aware bounding-box selection cuts both prefill compute and decode bandwidth:

| Long-Context / Multi-Turn Mechanism | TTFT Prefill Work | Decode KV Bytes Read (16-token pages) | Mid-Context Needle Recall |
| --- | --- | --- | --- |
| Stateless full-KV recomputation | 100% of prompt FLOPs | 100% of KV bytes | 100% |
| `RadixCache` [1, 2] + full-KV decode | Tail delta tokens (-70% to -90%) | 100% of KV bytes | 100% |
| Static StreamingLLM [5] sink + local window | Tail delta tokens | 10% of KV bytes | Fails on mid-context facts ($>85\%$ L2 err) |
| `RadixCache` + Quest bounding-box top-$k$ [3] | Tail delta tokens | 15.6% (metadata + selected pages) | 100% needle recall ($<3\%$ L2 err) |

### Crossover on Dense Global-Aggregation Prompts Versus Sparse Needle Prompts

When a prompt asks a global uniform-attention question ("Count how many lines across the entire 32K log end in `:00`"), true attention weights spread uniformly across hundreds of pages; top-$k$ sparse selection drops uniform-mass pages and degrades count accuracy. Disable sparse selection on layers 0 and 1 where attention entropy is flat across the sequence [3], and widen $k$ dynamically when top-$k$ upper-bound concentration flattens.

## Pitfalls and Troubleshooting

### Evicting an Internal Radix Node While Active Requests Hold Child Locks

Decrementing `lock_ref` only on the leaf node instead of walking all ancestors to the root leaves internal shared-system-prompt nodes at `lock_ref == 0` while branches remain running, causing LRU eviction to recycle physical KV pages read by live decode batches [2]. Enforce `lock_ref(parent) >= sum(lock_ref(c) for c in children)` and evict strictly from unlocked leaves.

### Unpinned Host DRAM Buffers Blocking Asynchronous GPU Compute Streams

Calling `tensor.to("cuda", non_blocking=True)` from pageable host memory (`pin_memory=False`) falls back to a synchronous staging copy inside the CUDA driver and stalls the GPU compute stream. Pre-allocate a fixed slab of page-locked NUMA-local host DRAM at engine startup for the secondary KV cache tier [4].

### Selecting Isolated Tokens Instead of Hardware-Aligned Pages

Selecting isolated tokens rather than contiguous 16-token or 64-token pages forces uncoalesced 128-byte cache-line gathers and breaks FlashAttention Tensor-Core tile loading, running slower at 25% token sparsity than dense FlashAttention at 100% density [3]. Always select sparsity at hardware-aligned page granularity ($B_{\text{page}} \in \{16, 64\}$).

## Related Work

Xiao et al. [5] identified initial attention-sink tokens in StreamingLLM; Tang et al. [3] made long-context sparsity non-destructive and query-aware via channel bounding boxes in Quest; and Lee et al. [4] pipelined skewed query-key prefetching from host DRAM over PCIe in InfiniGen.

Within `knowledge/inference/`, align radix page sizes with prefill chunks in [chunked-prefill-budgets-and-kv-watermark-admission](../engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md), route incoming requests to replicas holding warm radix prefixes via [cache-queue-aware-routing-and-deadline-admission](../routing-admission/cache-queue-aware-routing-and-deadline-admission.md), and couple radix checkpoints with hybrid linear-attention snapshots in [chunked-linear-attention-and-hybrid-prefix-checkpoints](../attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md).

## References

- [1] Lianmin Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs," Advances in Neural Information Processing Systems 37 (NeurIPS 2024), Section 4 RadixAttention. [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)
- [2] SGLang Reference-Counted LRU Radix Prefix Tree (`RadixCache`). [sgl-project/sglang@75fada63 (radix_cache.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/mem_cache/radix_cache.py)
- [3] Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, and Song Han, "Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference," Proceedings of ICML (2024), Sections 3-4. [arXiv:2406.10774](https://arxiv.org/abs/2406.10774)
- [4] Wonbeom Lee, Jungi Lee, Junghwan Seo, and Jaewoong Sim, "InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management," Proceedings of USENIX OSDI, pp. 155-172 (2024). [arXiv:2406.19707](https://arxiv.org/abs/2406.19707)
- [5] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis, "Efficient Streaming Language Models with Attention Sinks," Proceedings of ICLR (2024). [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
