<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Row-Permutation CP Prefill, Saturation-Gated Double-Buffered Replay, and PCIe-Affine Late-Bound Dispatch

Executing interleaved context-parallel prefill with sequence-order pack and unpack barriers, synchronous breakable-graph host staging, and arrival-time rank assignment wastes tens of gigabytes of HBM traffic per bucket and creates severe tail queueing skew across disaggregated decode ranks. Exploiting row-permutation equivariance across token-wise FFN and linear projections, gating post-replay write-after-read barriers on bucket saturation over double-buffered graph pools, and binding PCIe-root-affine RDMA transfers to island-interleaved decode slots at dispatch time cut prefill bucket latency and tail TTFT without sacrificing mid-concurrency batch coalescing.

## Background and Motivation

Separating prefill and decode pools ([prefill-decode-separation-and-balanced-kv-handoff](../disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md)) removes cross-phase decode jitter, yet three intra-prefill and handoff bottlenecks still dominate Time to First Token (TTFT) and saturation throughput on long prompts:

- Interleaved CP layout thrashing: converting Context-Parallel (CP) hidden states between rank-major `AllGather` slabs and sequence order around every MoE/FFN block and linear-attention projection moves 17.91 GB of redundant HBM traffic per 18,432-token bucket.
- Graph host stalls and coalescing loss: leaving `StreamSynchronize` in host batch loading stalls CPU prep, whereas removing it without request-slot alignment corrupts batch slots 4..7 and early barrier release on partial buckets fragments mid-concurrency batching.
- PCIe NIC shifts and island-head skew: enumerating Linux PCI display devices without excluding motherboard Baseboard Management Controller (BMC) chips mis-binds GPUs across PCIe roots, while linear 0..15 rank scans stack 3x to 4x bursts onto island heads.

## Applicability

Deploy row-permutation-invariant interleaved CP prefill, saturation-gated double-buffered `BreakableCudaGraph` replay, and BMC-filtered PCIe-affine island-interleaved late-bound dispatch on multi-GPU CP prefill nodes feeding multi-rank DP/EP decode pools [1, 2, 3]:

```text
Ingress prompt --> Late-bound router holds request unpinned until prefill launch
               --> Island-interleaved cursor (0,4,8,12,1,5...) picks min-load decode rank
Prefill bucket --> Planar rank-major FFN/linear projections (skip 17.91 GB pack/interleave)
               --> Main-trunk-first BreakableCudaGraph overlaps ~100-CU shared expert || AllGather
               --> Double-buffered bind_replay; gate POST_REPLAY WAR release on M >= theta_sat
Handoff        --> BMC-filtered PCIe-root local NIC RDMA + post-forward optimistic reconciliation
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: permutation equivariance $\mathcal{F}(P X) = P \mathcal{F}(X)$, main-trunk-first graph capture, saturation-gated write-after-read (WAR) release, island-interleaved late binding, Little's law $N_{\text{prefill}} + N_{\text{decode}} = C$ [4], and H2D vs D2H ring lifetimes hold across CUDA, ROCm, MACA, SGLang, vLLM, and TensorRT-LLM.
- Tier 2 recalibrated parameters: probe max captured bucket $M_{\max}$ (18,432 tokens) for the saturation gate $\theta_{\text{sat}} \approx 0.83 \, M_{\max}$ (15,360 tokens), sparse-attention warmup horizon $K_{\text{sparse}} + 3$ (2,051 tokens), P2P island width $G_{\text{island}}$ (4 GPUs), and transfer-to-compute ratio $t_{\text{RDMA}} / T_{\text{prefill}}$.
- Tier 3 OS and runtime specifics: exclude motherboard BMC VGA PCI vendor IDs (ASPEED 0x1a03 and Matrox 0x102b) when scanning `/sys/bus/pci/devices` on dual-root Linux hosts, and protect physical KV slot `loc == 0` during device-side sparse-seed remapping.

## Principles and Analysis

### Interleaved CP Row-Permutation Invariance, Short-Prefix Shrinking, and Main-Trunk-First Capture

Under $C$-way interleaved context parallelism over $M$ batch tokens ($M_{\text{local}} = M / C$), `AllGather` materializes a rank-major planar tensor $X_{\text{planar}} = P X_{\text{seq}} \in \mathbb{R}^{M \times d}$, where permutation matrix $P \in \{0, 1\}^{M \times M}$ maps sequence position $t \in [0, M)$ to planar row $r(t) = (t \bmod C) M_{\text{local}} + \lfloor t / C \rfloor$ [1, 3]. For any row-independent point-wise operator $\mathcal{F}$ such as RMSNorm, dense MLP, or token-independent MoE routing and any linear projection $W_{\text{local}}$:

$$
\mathrm{ReduceScatter}_P\!\big(\mathcal{F}(P X_{\text{seq}})\big) = \mathrm{ReduceScatter}_P\!\big(P \, \mathcal{F}(X_{\text{seq}})\big), \qquad (P X_{\text{seq}}) W_{\text{local}}^\top = P (X_{\text{seq}} W_{\text{local}}^\top)
$$

Evaluating MoE and dense FFNs directly on $X_{\text{planar}}$ before `ReduceScatter` saves 7.65 GB of INT8 pack and unpack copies per 18,432-token bucket. Keeping linear-attention inbound projections in planar order and indexing circular 3-row causal convolution buffers directly via $r(t)$ saves another 10.27 GB of BF16 `interleave_rows` copies, eliminating 17.91 GB of HBM traffic per bucket at 0-ULP algebraic equivalence. In hybrid sparse-attention layers whose top-$k$ selector activates beyond $K_{\text{sparse}} = 2048$ tokens [3], tokens at causal positions $t_{\text{pos}} < 2051$ execute dense causal attention without reading `wq_b`, so filtering active rows upfront and passing zero-clone `out=output[:n]` slices eliminates 66.7% of projection rows on 3,072-token prompts and saves another 831.6 MB.

To overlap replicated dense or shared-expert compute (~100 CUs on `alt_stream`) behind CP AllGather (~4 CUs on the main stream) inside a piecewise `BreakableCudaGraph` [3], capture stream dependencies in main-trunk-first order:

```text
Main stream (captured trunk):  record(ev_fork) --> AllGather(X) ---------> wait(ev_join) --> Combine
Alt stream  (side branch):     wait(ev_fork)   --> SharedExpert(X_local) -> record(ev_join)
```

Keeping `AllGather` on the primary captured stream lets the CUDA Graph memory pool reclaim transient buffers immediately after `wait(ev_join)`, saving 27.4 to 29.8 ms per 18,432-token bucket with zero pool bloat. Forking collectives onto a side stream leaves cross-stream lifetimes open across graph segments, inflating HBM pools by 2.42 GB and slowing buckets by 5.48 ms. Likewise, native single-kernel pipelined 8-GPU ring `AllGather` beats manual two-stage cross-root collectives with custom scatter by 39.5 to 44.1 ms per bucket across every percentile.

### Sync-Free Double-Buffered Replay and Saturation-Gated `POST_REPLAY` WAR Release

Eliminating the two implicit host `StreamSynchronize` stalls inside `BreakableCudaGraph.load_batch` (constructing non-pinned query inputs and calling device-to-host list conversion during sparse-index planning) overlaps CPU metadata preparation for bucket $b + 1$ behind GPU execution of bucket $b$ when four invariants hold:

- Request-slot alignment before replay: copy `req_pool_indices[:bs]` and sibling length metadata into `_prefill_static_buffers` prior to replay binding and pass matching CPU index slices so batch positions 4 through 7 never read stale slot-0 indices and trigger maximum 3-step KL 23.79 corruption.
- Zero-initialized two-slot ping-pong staging: alternate `_get_ragged_scratch` buffers and in-flight batch references across `slot = step_counter & 1`, allocating grown scratch slabs with zero initialization so warm hot-reloaded workers never expose uninitialized tail bytes.
- Saturation-gated WAR release: emit `SharedReadEnds.POST_REPLAY` only when $M_{\text{bucket}} \ge \theta_{\text{sat}}$ (15,360 tokens, covering 99.61% of saturated concurrency-128 tokens) to overlap ~6 ms of host preparation, while returning `SharedReadEnds.UNKNOWN` and clearing stale read-done event handles below $\theta_{\text{sat}}$ so 93.48% of medium-concurrency and 97.16% of low-concurrency waves coalesce arriving requests naturally.
- Cold-start dual-state KL confirmation: always verify promoted sync-free prefill replay under a clean `cold_start` process rather than trusting `hot_reload` alone, because warm hot-reloaded prefill graphs can exhibit transient warm-cache KL drift even when cold-flushed parity is exact.

### PCIe-Affine RDMA, Island-Interleaved Late Binding, and Pinned-Ring Lifetimes

In a closed-loop benchmark at fixed concurrency $C$ with cluster throughput $X$ requests/s, Little's law [4] fixes total in-flight requests $N_{\text{prefill}} + N_{\text{decode}} = C$ and mean $\mathrm{TTFT} \approx N_{\text{prefill}} / X$. Accelerating decode TPOT alone shifts steady-state occupancy from $N_{\text{decode}}$ into $N_{\text{prefill}}$, raising apparent mean TTFT unless per-rank decode admission caps across $R_D$ ranks and balanced handoffs drain the prefill queue.

Excluding BMC VGA vendor IDs (`0x1a03` and `0x102b`) aligns GPUs 0..3 and 4..7 to their local dual-root RoCEv2 NIC pairs [2, 3]. Under data-parallel attention (`attn_tp_size == 1`), 4-NIC RDMA transfers of 6 MLA prompts finish in 20 to 35 ms, occupying under 1/25 of an 860 ms prefill forward pass. A single `batch_transfer_sync` thread per GPU drains inside the forward shadow with minimal GPUDirect RDMA and Python GIL contention against next-bucket CP collectives, measuring 866.08 ms at 1 queue versus 866.96 ms at 2 queues and 915.50 ms at 16 queues. Shard across `(endpoint, dst_port, session_id)` queues only when transfer time approaches forward compute.

At the router and decode admission boundary, deferring rank selection until prefill launch (`late binding`) with post-forward optimistic-handshake reconciliation clears stale in-flight reservation counts. Partitioning $R_D$ decode ranks into $N_{\text{islands}} = R_D / G_{\text{island}}$ contiguous P2P islands of width $G_{\text{island}}$ and ordering candidate ranks via $\pi(i) = (i \bmod N_{\text{islands}}) \cdot G_{\text{island}} + \lfloor i / N_{\text{islands}} \rfloor$ visits one rank per island before advancing intra-island offsets, yielding `0, 4, 8, 12, 1, 5, ...` at $R_D = 16, G_{\text{island}} = 4$ and `0, 4, 1, 5, 2, 6, 3, 7` on non-square $R_D = 8, G_{\text{island}} = 4$ nodes. Pairing $\pi(i)$ with a rotating tie-break cursor removes the 3x to 4x island-head concentration caused by linear scans over cached load snapshots. Finally, staging CPU sparse-attention seeds through a per-stream 64-slot H2D pinned ring with device-side `loc != 0` remapping achieves 100% non-blocking admission safely. Conversely, routing general `async_d2h` outputs into an uncounted 256-slot pinned ring wraps around and overwrites live unread `seq_lens_cpu` views, spiking 3-step KL to 14.625 and dropping GSM8K to 93.33%.

## Method and Implementation

Upstream module coordinates are listed in [code_refs.md](./sync-free-cp-prefill-overlap-and-pci-affine-late-binding/code_refs.md). The companion module [cp_prefill_and_late_binding.py](./sync-free-cp-prefill-overlap-and-pci-affine-late-binding/cp_prefill_and_late_binding.py) and zero-argument probe [verify_probe.py](./sync-free-cp-prefill-overlap-and-pci-affine-late-binding/verify_probe.py) verify interleaved CP row-permutation equivariance, saturation-gated `POST_REPLAY` barrier scheduling, BMC-filtered PCIe NIC binding, island-interleaved late-bound dispatch balance, and D2H ring wraparound detection:

```python
from __future__ import annotations

import numpy as np


def verify_cp_planar_permutation_invariance(
    x_seq: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    cp_size: int = 8,
    num_moe_layers: int = 42,
    num_dense_layers: int = 3,
    num_linear_attn_layers: int = 34,
) -> tuple[float, int]:
    """Verify `RS(FFN(P X)) == RS(P FFN(X))` and return `(max_abs_err, saved_hbm_bytes_per_bucket)`."""
    num_tokens, hidden_dim = x_seq.shape
    m_local = num_tokens // cp_size
    planar_to_seq = np.array(
        [(t % cp_size) * m_local + (t // cp_size) for t in range(num_tokens)], dtype=np.int64
    )
    seq_to_planar = np.argsort(planar_to_seq)

    def _swiglu_ffn(mat: np.ndarray) -> np.ndarray:
        up = mat @ w_up.T
        return (up / (1.0 + np.exp(-up))) @ w_down.T

    x_planar = x_seq[seq_to_planar]
    seq_ffn_planar = _swiglu_ffn(x_planar[planar_to_seq])[seq_to_planar]
    direct_planar = _swiglu_ffn(x_planar)
    max_err = float(np.max(np.abs(direct_planar - seq_ffn_planar)))

    ffn_bytes = num_moe_layers * (2 * (m_local + num_tokens) * hidden_dim) + num_dense_layers * (
        2 * (m_local + num_tokens) * (hidden_dim + 16)
    )
    linear_attn_bytes = num_linear_attn_layers * 2 * (num_tokens * hidden_dim * 2)
    return max_err, ffn_bytes + linear_attn_bytes


def build_island_interleaved_rank_order(num_ranks: int = 16, island_size: int = 4) -> list[int]:
    """Order candidate decode ranks across P2P islands (0, 4, 8, 12, 1, 5, ...) to remove head skew."""
    num_islands = num_ranks // island_size
    return [(slot % num_islands) * island_size + (slot // num_islands) for slot in range(num_ranks)]


def select_war_barrier_mode(static_num_tokens: int, *, saturation_threshold: int = 15360) -> str:
    """Release WAR barrier at `POST_REPLAY` on saturated buckets; keep `UNKNOWN` below threshold."""
    return "POST_REPLAY" if static_num_tokens >= saturation_threshold else "UNKNOWN"
```

Run the standalone falsification probe in under 1 second:

```bash
python3 -B knowledge/inference/disaggregated-serving/sync-free-cp-prefill-overlap-and-pci-affine-late-binding/verify_probe.py
```

Expected output confirms 0-ULP planar permutation parity, saturation-gated coalescing preservation, BMC-filtered PCIe affinity, elimination of island-head skew, and D2H uncounted ring corruption detection:

```text
CP planar prefill, saturation-gated replay & PCIe-affine late-binding probe passed
```

## Experimental Setup

Empirical measurements were collected on a 24x MetaX C500X (64 GiB, 104 CUs) MACA disaggregated 1P2D serving cluster running SGLang [3] with Mooncake RDMA KV transfer [2]. One 8-GPU TP8 plus CP8 interleaved prefill node hosted dual PCIe root complexes, each linking 4 GPUs and two 200 Gbps RoCEv2 NICs alongside an onboard ASPEED `0x1a03` BMC VGA controller. Two 8-GPU TP16/EP16/DP16 decode nodes served W8A8 GLM-5.3-Flash (34 KDA linear-attention layers, 11 sparse MLA layers with $K_{\text{sparse}} = 2048$, 42 MoE layers, 3 dense MLP layers, and 5-step NextN speculative decoding) under `--disable-radix-cache` and 18,432-token chunked prefill on 30-problem 5-shot GSM8K and 1,792 single-turn 3,072-input / 1,024-output requests across concurrency 32, 64, and 128.

## Results and Boundaries

Combining planar CP prefill, main-trunk-first graph overlap, sync-free double-buffered replay, saturation-gated `POST_REPLAY` barriers, BMC-filtered 4-NIC PCIe affinity, and island-interleaved late-bound dispatch cut 18,432-token prefill buckets from 1,072 ms to 859.52..859.66 ms and lifted 24-GPU throughput across all concurrencies:

| Prefill & Disaggregated Handoff Mechanism | Baseline Measurement | Calibrated Result & Boundary | Physical Mechanism |
| --- | --- | --- | --- |
| Planar CP8 FFN + linear-attn + 2,051 sparse shrink | 17.91 GB pack/interleave + full `wq_b` (~1,072 ms) | 862.92 ms steady p10 (-17.91 GB HBM and -831.6 MB `wq_b`) | Row-permutation equivariance + causal warmup row filtering |
| Main-trunk-first `BreakableCudaGraph` shared-expert overlap | Sequential `AllGather` (+28 ms); side-stream `AllGather` (+2.42 GB, +5.48 ms) | -27.4 to -29.8 ms/bucket, 0 B graph-pool bloat | Main-stream `AllGather` (~4 CUs) hides ~100-CU `alt_stream` MLP |
| Pre-`bind_replay` slot alignment + `POST_REPLAY` (`cold_start`) | Missing slot alignment (`prefill_hit k3_kl_max` 23.79, GSM8K 28/30); sync `load_batch` (865.42 ms) | 18,432 median 859.52 ms, c=128 `1.77×` vs `#0` (TTFT `-0.7%` vs `#0`), dual-state `k3_kl_max` 3.3503, GSM8K 96.67%; 3,072 bucket slows to 234.05 ms | Fixes slot 4..7 corruption & overlaps host prep, but ungated `POST_REPLAY` splits partial waves |
| Saturation-gated (`>=15360`) `POST_REPLAY` + `torch.zeros` scratch (`hot_reload`, 41.0 s) | Ungated `POST_REPLAY` (3,072 bucket 234.05 ms, c=64 `1.59×` vs `#0`) | 18,432 median 859.66 ms, 3,072 recovers to 219.82 ms, `1.68× / 1.60× / 1.78×` vs `#0`, GSM8K 96.67%; cold `flush` `k3_kl_max` 3.3503 vs warm `prefill_hit` 27.2463 | Preserves <15,360 coalescing; warm-reload KL spike requires clean `cold_start` confirmation before promotion |
| BMC-filtered dual-root 4-NIC + 1-queue RDMA pacing | BMC off-by-1 cross-root NICs; 16-queue contention (915.50 ms) | 1-queue 866.08 ms vs 2-queue 866.96 ms vs 16-queue 915.50 ms | 20..35 ms 4-NIC transfer hides inside 860 ms forward with minimum RDMA contention |
| Island-interleaved late binding + optimistic reconcile + H2D seed ring | Initial c=32/64 TTFT `1.00×` baseline; 0% non-blocking H2D | c=64 TTFT drops `-21.0%` vs `#0` (`0.79×`); 100% async H2D (c=64 `1.50×` vs `#0`, c=128 TPOT `-53.5%` vs `#0`) | Uniform 4-island fan-out, 0 stale optimistic reqs, and `loc != 0` seed remap |
| Manual 2-stage cross-root `AllGather` or uncounted D2H ring (falsified) | Native 8-GPU ring `AllGather`; dedicated D2H buffers | 2-stage slower by +39.5..44.1 ms; D2H ring wraps (`k3_kl_max` 14.625, GSM8K 93.33%) | Native pipelined ring beats 2-hop staging; uncounted D2H overwrites live CPU views |

Transparent dual-state parity note: on the clean `cold_start` evaluation of pre-replay slot alignment plus `POST_REPLAY` double-buffered desynchronization, both cold-flush and warm prefill-hit probes held exact maximum 3-step KL 3.3503 (mean probability drift 0.0237 and 0.0234). On the combined saturation-gated merge at or above 15,360 tokens evaluated via a 40.98 s `hot_reload` over a resident worker, cold flush held maximum 3-step KL 3.3503 (mean drift 0.0215) and GSM8K passed 29/30 (96.67%), whereas the warm `prefill_hit` probe spiked to 27.2463 (mean 3-step KL 0.2297, mean drift 0.0246). Treat that warm-hit spike as an explicit hot-reload risk boundary requiring clean `cold_start` re-verification before production deployment ([in-process-binding-radius-hot-reload](../compiler-runtime/in-process-binding-radius-hot-reload.md)).

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: apply planar row-permutation bypass strictly to token-independent operators, gate `POST_REPLAY` early WAR release on near-full captured buckets so medium loads coalesce arrivals, and forbid uncounted fixed-slot pinned rings on unsynchronized D2H views.
- Tier 2 hardware recalibration: set $\theta_{\text{sat}} \approx 0.80\text{ to }0.85 \, M_{\max}$, match rank-interleaving stride to hardware P2P island width $G_{\text{island}}$, and keep per-GPU RDMA transfer threads at 1 whenever multi-NIC transfer time sits below $0.25 \, T_{\text{prefill}}$.
- Tier 3 platform discovery: filter PCI display and 3D controller classes (`0x0300` and `0x0302`) by GPU vendor ID or exclude BMC vendor IDs (0x1a03 and 0x102b) before computing PCIe-switch distance to RDMA adapters.

## Pitfalls and Troubleshooting

### Omitting `req_pool_indices_cpu[:bs]` Refresh Before Async `bind_replay`

Removing `StreamSynchronize` from host batch loading while updating only the tensor registry and leaving `_prefill_static_buffers` untouched causes batch positions 4 through 7 to read stale request-pool slot 0, spiking teacher-forced 3-step KL to 23.79 despite passing basic shape checks. Refresh `_prefill_static_buffers` slices prior to every `bind_replay`.

### Releasing `POST_REPLAY` WAR Barriers Unconditionally on Small Partial Buckets or Skipping Cold-Start Parity

Setting `SharedReadEnds.POST_REPLAY` across all prefill bucket sizes accelerates 18,432-token full buckets at concurrency 128 yet speeds up host batch dispatch during light waves at concurrency 32 and 64, splitting incoming requests into extra partial buckets instead of coalescing (a 14.23 ms regression on 3,072-token buckets from 219.82 to 234.05 ms). Gate `POST_REPLAY` on `static_num_tokens >= saturation_threshold`, clear stale read-done event handles below threshold, and zero-initialize expanded scratch slabs. Always confirm both cold-flush and warm `prefill_hit` KL parity on a clean `cold_start` run so a 27.25 warm-reload transient never hides behind clean cold-flush parity (3.35).

### Wrapping Uncounted Fixed-Slot Pinned Rings on General `async_d2h` Copies

Unlike H2D staging buffers whose consumers are GPU kernels serialized on the exact same stream, D2H destinations back Python CPU views such as `seq_lens_cpu` and logprobs inspected asynchronously across scheduler steps. Routing `async_d2h` through a 256-slot uncounted ring wraps around mid-step and silently corrupts active requests. Restrict uncounted per-stream rings strictly to H2D inputs or attach explicit `cudaEventQuery` retirement reference counts.

### Misinterpreting Closed-Loop TTFT Shifts After Pure Decode Acceleration

In a fixed-concurrency closed-loop benchmark ($N_{\text{prefill}} + N_{\text{decode}} = C$), Little's law [4] dictates that speeding up decode TPOT returns completed requests to the load generator faster, raising steady-state prefill queue depth $N_{\text{prefill}}$ even when every 18,432-token prefill bucket runs at an identical 860 ms wall time. Always inspect raw server-side full-bucket execution distributions (p10, median, and p90) alongside queue occupancy before attributing a closed-loop TTFT shift to prefill regressions.

## Related Work

Liu et al. [1] introduced ring and context parallelism over long sequences; Qin et al. [2] designed KV-centric disaggregated RDMA pools in Mooncake; SGLang [3] implements interleaved context parallelism (`bcg`), piecewise `BreakableCudaGraph` prefill capture, and Mooncake KV transfer managers; and Little [4] established closed-loop tandem queue conservation.

Within `knowledge/inference/`, size cluster $N_P : N_D$ pool ratios and layer-wise RDMA pipelines with [prefill-decode-separation-and-balanced-kv-handoff](../disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md), guard cross-island burst admission mailboxes and symmetric RDMA EP offsets via [lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds](../parallelism-communication/lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds.md), combine planar CP prefill with chunkwise WY linear-attention kernels in [chunked-linear-attention-and-hybrid-prefix-checkpoints](../attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md) and physical KV slot-0 protection in [pooled-sparse-mla-speculative-grouping-and-slot-zero-guards](../attention-state/pooled-sparse-mla-speculative-grouping-and-slot-zero-guards.md), align captured graph memory-pool lifetimes via [workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md), and coordinate ingress load estimation with [cache-queue-aware-routing-and-deadline-admission](../routing-admission/cache-queue-aware-routing-and-deadline-admission.md).

## References

- [1] Hao Liu, Matei Zaharia, and Pieter Abbeel, "Ring Attention with Blockwise Transformers for Near-Infinite Context," Proceedings of ICLR (2024), context-parallel sequence partitioning and communication overlap. [arXiv:2310.01889](https://arxiv.org/abs/2310.01889)
- [2] Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu, "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving," Proceedings of USENIX FAST (2025), Sections 3-4 multi-NIC RDMA KV handoff and queue scheduling. [arXiv:2407.00079](https://arxiv.org/abs/2407.00079); [kvcache-ai/Mooncake@c5e6d02e](https://github.com/kvcache-ai/Mooncake/tree/c5e6d02e)
- [3] SGLang Disaggregated Prefill Manager, Interleaved Context Parallelism, and Piecewise Prefill CUDA Graph Runner (`python/sglang/srt/disaggregation/` and `python/sglang/srt/model_executor/`). [sgl-project/sglang@75fada63 (mooncake/conn.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/disaggregation/mooncake/conn.py)
- [4] John D. C. Little, "A Proof for the Queuing Formula: $L = \lambda W$," Operations Research, Vol. 9, No. 3, pp. 383-387 (1961), closed-loop concurrency decomposition across tandem service stages. [DOI: 10.1287/opre.9.3.383](https://doi.org/10.1287/opre.9.3.383)
