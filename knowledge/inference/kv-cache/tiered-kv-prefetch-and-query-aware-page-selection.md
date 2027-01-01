<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Radix Prefix Caching, Layer-Pipelined KV Prefetch, and Query-Aware Bounding-Box Selection Scale Long-Context KV Caches

Recomputing shared multi-turn and agentic tool prefixes burns redundant prefill FLOPs, while streaming 64K-token HBM KV caches on every decode step bottlenecks memory bandwidth and static sink-plus-window eviction permanently drops mid-context needles. Combining ancestor-locked LRU `RadixCache` prefix trees, pinned dual-stream host-DRAM prefetching, and Quest channel-wise min/max bounding-box top-$k$ page selection cuts both TTFT and decode KV read volume without discarding retrievable facts.

## Background and Motivation

Multi-turn chat, coding agents, and multi-document RAG workflows exert three simultaneous pressures on the Key-Value (KV) subsystem:

1. Redundant prefix prefill across turns and branches: in an agentic trajectory or tree-of-thought search, 80% to 95% of prompt tokens repeat system instructions, tool schemas, and prior turns. Without page-aligned prefix sharing [1, 2], every turn re-runs quadratic prefill over the entire history.
2. Host-DRAM offload stalls across turns: device HBM holds only a few hundred thousand KV tokens after weights and workspace slabs, whereas host DDR5 DRAM holds 512 GiB to 2 TiB at under 5% cost per gigabyte. Synchronously copying a 16K-token cached prefix over PCIe right before prefill stalls the compute stream unless layer $l + 1$ prefetches asynchronously from pinned host memory behind layer $l$'s compute [4].
3. Decode KV bandwidth saturation and static-eviction amnesia: at $L_{\text{ctx}} = 65\,536$ tokens, reading every historical KV page on every decode step makes attention HBM-bandwidth bound. Static token-eviction policies such as H2O or StreamingLLM [5] permanently discard mid-context tokens; if turn 4 asks for an identifier mentioned at token 19,400, permanently evicted tokens can never be recovered [3].

## Applicability

Scope block-aligned `RadixCache` prefix sharing ($B_{\text{page}} = 16$ or 64 tokens) [1, 2], layer-pipelined DRAM-to-HBM KV prefetching [4], and non-destructive Quest bounding-box top-$k$ page selection [3] across three explicit tiers:

- Universal mechanism invariants: across all paged-attention serving runtimes, ancestor-propagated `lock_ref` reference counting with leaf-only LRU eviction prevents active prefix reclamation corruption; coordinate-wise page bounding boxes $[k_p^{\min}, k_p^{\max}]$ furnish an exact mathematical upper bound $U_p(q) \ge \max_{t \in \mathcal{P}_p} \langle q, K_t \rangle$ reading $2 / B_{\text{page}}$ of key memory; and dual-stream host-to-device prefetching improves TTFT strictly when pipelined DMA time $\max(T_{\text{DMA}}, T_{\text{comp,layer}})$ beats in-place GPU recomputation $T_{\text{comp,layer}} + T_{\text{recomp}}$ on page-locked (`pin_memory=True`) host buffers.
- Cross-architecture and fabric recalibration: the prefetch crossover shifts directly with interconnect bandwidth $\text{BW}_{\text{PCIe/C2C}}$ (PCIe Gen4 24 GB/s vs dual-root PCIe Gen5 52 GB/s vs coherent C2C 450 GB/s), per-token KV footprint $b_{\text{layer}}$ (compressed MLA at 576 to 1,152 bytes/layer vs GQA-8 at 8,192 bytes/layer vs uncompressed MHA at 65,536 bytes/layer), and accelerator peak TFLOP/s. Hardware-aligned page sizes ($B_{\text{page}} \in \{16, 64\}$) must match the target kernel's contiguous vector-load tile width.
- Workload provenance and bounded empirical scope: validated across multi-turn chat, tree-of-thought, and 32K LongBench workloads on A10G, A100, and H100 GPUs [1, 3, 4], as well as 64 GiB dual-root PCIe Gen5 multi-GPU disaggregated clusters. Disabling `RadixCache` strictly on dedicated pure-decode replicas (`--disable-radix-cache` when hybrid recurrent slots bound concurrency) avoids orphan prefix-tree retention while keeping full prefix caching active on prefill and colocated tiers. Keep full exact KV attention on short contexts ($L_{\text{ctx}} \le 4096$) or layers 0 and 1 where uniform attention entropy spans the full prompt.

```text
Incoming prompt tokens    --> Match longest page-aligned prefix in RadixCache (inc ancestor lock_ref)
  |-- In HBM              --> Zero-copy page-table gather -> compute tail tokens only
  +-- In pinned Host DRAM --> Async DMA stream prefetches layer l+1 KV while GPU computes layer l
Long-context decode step  --> Score 16-token page [K_min, K_max] metadata (1/8 key bytes) against q_t
                          --> Gather [sink pages + local window + top-k scored pages] into FlashAttn
```

## Principles and Analysis

### Ref-Counted Radix Prefix Trees (`RadixCache`) and Ancestor-Safe Leaf-First Eviction

Represent cached token sequences at page granularity $B_{\text{page}}$ inside a compressed radix tree [1, 2] where each edge stores a page-aligned token span and physical KV page indices, and each node $u$ maintains two state fields:

- `lock_ref(u) >= 0`: count of currently running active requests traversing node $u$ (incremented along every ancestor from matched leaf up to root on admission, and decremented along the same ancestor chain on completion).
- `last_access_tick(u)`: monotonic timestamp updated on every prefix hit.

Every internal node $u$ satisfies $\mathrm{lock\_ref}(u) \ge \sum_{v \in \mathrm{children}(u)} \mathrm{lock\_ref}(v)$. Locking only the leaf node while leaving internal shared-system-prompt ancestors at zero lets an eviction pass reclaim shared prefix pages mid-decode and silently corrupt every sibling request reading those pages. Eviction therefore pops strictly from unlocked leaf nodes (`lock_ref(w) == 0` with empty child set) ordered by `last_access_tick(w)` [2], freeing parent nodes recursively only after their final child leaf is evicted.

### Layer-Pipelined Pinned DRAM-to-HBM Prefetch Overlap Condition

When a matched prefix of $L_{\text{hit}}$ tokens resides in NUMA-local page-locked host DRAM at $b_{\text{layer}}$ KV bytes per token per layer, the scheduler compares two recovery timelines against GPU recomputation:

1. Recompute latency per layer across $P_{\text{layer}}$ active parameters and $H$ heads of width $d_h$: $T_{\text{recomp}}(L_{\text{hit}}) \approx (2 L_{\text{hit}} P_{\text{layer}} + 2 H d_h L_{\text{hit}}^2) / \text{Peak}_{\text{FLOPs}}$.
2. Asynchronous PCIe DMA copy latency per layer with launch floor $\tau_{\text{DMA}}$ and pinned bandwidth $\text{BW}_{\text{PCIe}}$: $T_{\text{DMA}}(L_{\text{hit}}) = \tau_{\text{DMA}} + L_{\text{hit}} b_{\text{layer}} / \text{BW}_{\text{PCIe}}$. (If the host buffer is pageable rather than pinned, the driver falls back to synchronous staging on the default/compute stream, serializing $T_{\text{DMA}}^{\text{pageable}} + T_{\text{comp,layer}}$ on every layer.)

On pinned buffers, streaming layer $(l + 1)$'s KV pages on a dedicated non-blocking copy stream while the compute stream executes layer $l$'s active compute $T_{\text{comp,layer}}$ beats GPU recomputation whenever:

$$
\max\!\left(T_{\text{DMA}}(L_{\text{hit}}), T_{\text{comp,layer}}\right) < T_{\text{comp,layer}} + T_{\text{recomp}}(L_{\text{hit}}) \iff \frac{b_{\text{layer}}}{\text{BW}_{\text{PCIe}}} < \frac{2 P_{\text{layer}} + 2 H d_h L_{\text{hit}}}{\text{Peak}_{\text{FLOPs}}} + \frac{T_{\text{comp,layer}}}{L_{\text{hit}}}
$$

Compressed latent caches (MLA at $b_{\text{layer}} = 576\text{ to }1152$ bytes per token per layer versus 8,192 bytes on GQA-8) shrink $T_{\text{DMA}}$ by $7\times$ to $14\times$, shifting PCIe Gen5 (52 GB/s) into full zero-stall overlap.

### Query-Aware Bounding-Box Page Selection (Quest)

Partition cached post-RoPE keys $K \in \mathbb{R}^{L_{\text{ctx}} \times d_h}$ into pages $\mathcal{P}_p$ of $B_{\text{page}}$ tokens ($p = 0, \dots, N_p - 1$), recording channel-wise extrema $k_{p, d}^{\min} = \min_{t \in \mathcal{P}_p} K_{t, d}$ and $k_{p, d}^{\max} = \max_{t \in \mathcal{P}_p} K_{t, d}$ on insertion [3]. For any decode query vector $q \in \mathbb{R}^{d_h}$, coordinate-wise sign matching yields a tight upper bound $U_p(q)$ on the maximum pre-softmax dot product anywhere inside page $p$ [3]:

$$
\max_{t \in \mathcal{P}_p} \langle q, K_t \rangle \le U_p(q) = \sum_{d=1}^{d_h} \max\!\left(q_d \, k_{p, d}^{\min}, \; q_d \, k_{p, d}^{\max}\right)
$$

Evaluating $U_p(q)$ reads only $2 / B_{\text{page}}$ of key memory (1/8 of keys and 0 values at $B_{\text{page}} = 16$). Gathering the top-$k$ highest-$U_p(q)$ interior pages alongside initial sink page $p = 0$ [5] and local window page $p = N_p - 1$ recalls mid-context needles dynamically per query step while cutting KV HBM reads by $4\times$ to $10\times$ [3].

## Method and Implementation

The companion directory packages the ancestor-locked `RadixPrefixCache` (plus a buggy leaf-only-lock eviction counterexample), pinned vs pageable DRAM prefetch planner, and Quest bounding-box selector in [code_refs.md](./tiered-kv-prefetch-and-query-aware-page-selection/code_refs.md), [radix_prefetch_quest.py](./tiered-kv-prefetch-and-query-aware-page-selection/radix_prefetch_quest.py), and [verify_probe.py](./tiered-kv-prefetch-and-query-aware-page-selection/verify_probe.py). The pinned-aware prefetch planner and Quest upper-bound scorer are shown below:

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
    pinned_host_memory: bool = True,
    active_params_per_layer: float = 6.0e8,
    peak_flops_per_s: float = 300e12,
) -> tuple[bool, float, float]:
    """Return `(use_prefetch, prefetch_ms, recompute_ms)` across `num_layers`."""
    l_hit = float(hit_tokens)
    eff_bw = pcie_bw_bytes_per_s if pinned_host_memory else 0.45 * pcie_bw_bytes_per_s
    dma_ms = 0.015 + (l_hit * float(kv_bytes_per_token_per_layer) / eff_bw) * 1e3
    recomp_ms = (
        (2.0 * l_hit * active_params_per_layer + 32768.0 * l_hit * l_hit) / peak_flops_per_s
    ) * 1e3
    if pinned_host_memory:
        fetch_total = (
            dma_ms
            + float(num_layers - 1) * max(active_layer_compute_ms, dma_ms)
            + active_layer_compute_ms
        )
    else:
        fetch_total = float(num_layers) * (active_layer_compute_ms + dma_ms)
    recomp_total = float(num_layers) * (active_layer_compute_ms + recomp_ms)
    return fetch_total < recomp_total, fetch_total, recomp_total


def quest_page_upper_bounds(query: np.ndarray, keys_paged: np.ndarray) -> np.ndarray:
    """Compute Quest coordinate-wise upper bound `U_p(q)` across `[num_pages, page_size, d_head]`."""
    k_min, k_max = np.min(keys_paged, axis=1), np.max(keys_paged, axis=1)
    return np.sum(np.maximum(query[None, :] * k_min, query[None, :] * k_max), axis=1)
```

Run the standalone falsification probe to verify ancestor-lock protection (catching live shared-prefix corruption under leaf-only locking), $>4\times$ pinned PCIe Gen5 MLA prefetch speedup vs pageable/Gen3 fallback, and 100% mid-context needle recall at $<16\%$ KV bytes:

```bash
python3 -B knowledge/inference/kv-cache/tiered-kv-prefetch-and-query-aware-page-selection/verify_probe.py
```

## Experimental Setup

SGLang [1, 2] benchmarked `RadixAttention` across multi-turn chat, few-shot learning, tree-of-thought search, and structured decoding on A10G and A100 GPUs (up to 5x higher throughput and 65% to 85% lower TTFT). Quest [3] evaluated $B_{\text{page}} = 16$ bounding-box selection on Llama-2-7B-32K and LongChat-32K across PG-19, Passkey-Retrieval, and LongBench (matching full-KV accuracy at 12.5% to 25% page budgets with 2.23x end-to-end decode speedup).

### Baseline Credibility and Conditional Premises

Two physical invariants govern sparse page selection and host-tier prefetching. First, Quest records post-RoPE keys inside $[k_p^{\min}, k_p^{\max}]$ [3] because attention dot products consume post-RoPE keys; dynamic YaRN/NTK context-extension re-rotation must refresh bounding boxes whenever cached keys re-rotate. Second, Quest saves decode HBM read bandwidth rather than total KV storage footprint, because all $N_p$ pages stay resident in HBM or tiered DRAM [4] so future decode steps can retrieve any previously skipped page.

## Results and Boundaries

Combining ancestor-locked radix sharing, pinned layer-pipelined DRAM prefetching, and bounding-box page selection cuts prefill FLOPs and decode bandwidth across three boundary tiers:

| Long-Context / Multi-Turn Mechanism | TTFT Prefill Work | Decode KV Bytes Read (16-token pages) | Mid-Context Needle & Prefix Safety |
| --- | --- | --- | --- |
| Stateless full-KV recomputation | 100% of prompt FLOPs | 100% of KV bytes | 100% recall, maximum prefill burn |
| Leaf-only locked radix tree (counterexample) | Tail delta tokens | 100% of KV bytes | Live shared prefix corrupted on eviction |
| Static StreamingLLM [5] sink + local window | Tail delta tokens | 10% of KV bytes | Fails on mid-context facts ($>85\%$ L2 err) |
| Ancestor-locked `RadixCache` + Quest top-$k$ [2, 3] | Tail delta tokens (-70% to -90%) | 15.6% (metadata + selected pages) | 100% needle recall ($<3\%$ L2 err), 0 corruption |

### Universal, Cross-Architecture, and Workload Boundaries

- Universal invariant boundaries: on global uniform-aggregation prompts ("count every line across all 32K tokens matching pattern X"), true attention mass spreads nearly uniformly across all $N_p$ pages; fixed narrow top-$k$ selection drops uniform-mass pages and degrades count accuracy. Keep layers 0 and 1 dense [3] and widen $k$ dynamically whenever upper-bound score entropy flattens.
- Cross-architecture and fabric boundaries: on older PCIe Gen3 links (8 GB/s) with uncompressed MHA KV caches ($65\,536$ bytes/token/layer), per-layer DMA exceeds GPU Tensor-Core recomputation by $>5\times$, so `should_prefetch_dram_kv` cleanly selects in-place recomputation over host-DRAM transfer.
- Observed workload regimes: on disaggregated decode replicas serving hybrid linear-attention + full-attention models where concurrency is already hard-capped by recurrent state slots (see [lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds](../parallelism-communication/lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds.md)), disabling decode-tier radix caching frees gigabytes of unreferenced HBM KV pages while prefill replicas retain full radix prefix hits.

## Pitfalls and Troubleshooting

### Locking or Unlocking Only the Leaf Node Instead of the Full Ancestor Path

Incrementing or decrementing `lock_ref` only on the matched leaf node leaves internal shared-system-prompt ancestors at `lock_ref == 0` when an internal node is considered for eviction or split accounting, allowing active KV pages read by running sibling branches to be recycled mid-step [2]. Propagate every lock and unlock delta along the full parent chain to root and evict strictly from unlocked childless leaves.

### Unpinned Pageable Host DRAM Buffers Serializing GPU Compute Streams

Calling asynchronous H2D copies from pageable host memory (`pin_memory=False`) forces a synchronous driver staging copy on the stream and destroys layer-by-layer compute/DMA overlap. Pre-allocate a fixed NUMA-local page-locked host DRAM slab at engine startup [4].

### Selecting Isolated Tokens Instead of Hardware-Aligned Pages

Gathering isolated sparse tokens instead of contiguous 16-token or 64-token pages causes uncoalesced cache-line reads and breaks Tensor-Core tile loads, running slower at 25% token sparsity than dense FlashAttention [3]. Always select KV sparsity at hardware-aligned page granularity ($B_{\text{page}} \in \{16, 64\}$) or pooled 4-token blocks ([pooled-sparse-mla-speculative-grouping-and-slot-zero-guards](../attention-state/pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md)).

## Related Work

Xiao et al. [5] identified initial attention-sink tokens in StreamingLLM; Tang et al. [3] made long-context KV sparsity non-destructive and query-aware via channel bounding boxes in Quest; and Lee et al. [4] pipelined host-DRAM KV prefetching over PCIe in InfiniGen.

Within `knowledge/inference/`, align radix page sizes with prefill chunks in [chunked-prefill-budgets-and-kv-watermark-admission](../engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md), route incoming prompts to replicas holding warm radix prefixes in [cache-queue-aware-routing-and-deadline-admission](../routing-admission/cache-queue-aware-routing-and-deadline-admission.md), couple radix checkpoints with hybrid linear-attention snapshots in [chunked-linear-attention-and-hybrid-prefix-checkpoints](../attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md), and guard pooled sparse-MLA page sentinels in [pooled-sparse-mla-speculative-grouping-and-slot-zero-guards](../attention-state/pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md).

## References

- [1] Lianmin Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs," Advances in Neural Information Processing Systems 37 (NeurIPS 2024), Section 4 RadixAttention. [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)
- [2] SGLang Reference-Counted LRU Radix Prefix Tree (`RadixCache`). [sgl-project/sglang@75fada63 (radix_cache.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/mem_cache/radix_cache.py)
- [3] Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, and Song Han, "Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference," Proceedings of ICML (2024), Sections 3-4. [arXiv:2406.10774](https://arxiv.org/abs/2406.10774)
- [4] Wonbeom Lee, Jungi Lee, Junghwan Seo, and Jaewoong Sim, "InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management," Proceedings of USENIX OSDI, pp. 155-172 (2024). [arXiv:2406.19707](https://arxiv.org/abs/2406.19707)
- [5] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis, "Efficient Streaming Language Models with Attention Sinks," Proceedings of ICLR (2024). [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
