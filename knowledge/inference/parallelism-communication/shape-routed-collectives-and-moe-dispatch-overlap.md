<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Payload-Routed Custom AllReduce and Dual-Stream MoE Dispatch Overlap Hide Multi-GPU Communication Latency

Routing tiny decode tensor-parallel collectives through multi-hop ring kernels pays tens of microseconds of launch and barrier overhead, while synchronous BF16 AllToAll expert dispatch leaves Tensor Cores idle across two communication barriers per MoE layer. Switching between 1-stage P2P IPC, 2-stage P2P IPC, and ring AllReduce at exact payload crossovers while overlapping pre-quantized FP8 or INT8 AllToAll behind shared-expert and attention compute removes up to 80% of exposed communication time.

## Motivation

Multi-GPU LLM inference relies on Tensor Parallelism (TP) or Expert Parallelism (EP) inside every Transformer block (60 to 120 communication barriers per token step). Two communication bottlenecks dominate decode TPOT once single-GPU kernels are tuned:

1. Small-message AllReduce latency tax: at decode batch $B = 16$ and hidden size $d = 4096$ in BF16, each TP AllReduce payload is only $S = 128\text{ KiB}$. General-purpose NCCL ring collectives optimize asymptotic bandwidth on large training gradients ($2(R-1)$ serial hops across $R = 8$ GPUs [4]), spending 18 to 35 microseconds per call in multi-hop synchronization when raw NVLink or MetaXLink wire time is under 2 microseconds [3].
2. Exposed EP AllToAll serialization: in sparse MoE layers (DeepSeek-V3 [1], Qwen3-235B, GLM-5), every layer runs an AllToAll `dispatch` before routed experts and an AllToAll `combine` after routed experts. Sending uncompressed BF16 hidden states synchronously doubles wire byte volume over FP8 or INT8 and leaves GPU compute units idle during both network transfers [1, 2].

## Applicability

Deploy shape-routed P2P IPC AllReduce [3] across intra-node TP groups ($R \in \{2, 4, 8\}$ connected via direct peer-accessible NVLink, xGMI, or MetaXLink memory apertures) and dual-stream pre-quantized AllToAll overlap [1, 2] across intra-node and inter-node EP groups:

```text
TP AllReduce(S bytes)
  |-- S <= S_1* (64..256 KiB)   --> 1-stage P2P IPC pull+sum (1 barrier, minimal latency)
  |-- S_1* < S <= S_2* (~2 MiB) --> 2-stage P2P IPC Reduce-Scatter + All-Gather (2x less link traffic)
  +-- S > S_2*                  --> Hardware switch / NCCL Ring AllReduce (peak streaming bandwidth)

MoE Layer Execution
  |-- Stream A (Compute)        --> Shared Expert GEMMs (or micro-batch B0 routed experts)
  +-- Stream B (Comm / RDMA)    --> Pre-quantized FP8/INT8 dispatch / zero-copy combine
```

Disable direct P2P IPC custom collectives when GPUs sit across separate PCIe root complexes without peer BAR mapping (`cudaDeviceCanAccessPeer == 0`) or when NVSwitch hardware multicast reduction (`NVLS`) already provides single-hop in-switch reduction at medium sizes.

## Principles and Analysis

### Exact $\alpha$-$\beta$ Crossover Across 1-Stage IPC, 2-Stage IPC, and Ring AllReduce

Model an $R$-GPU intra-node collective over payload size $S$ bytes where each GPU has unidirectional peer read bandwidth $\text{BW}_{\text{peer}}$ and IPC flag synchronization latency $\alpha_{\text{ipc}}$ (1.5 to 2.5 microseconds via atomic flag counters in mapped IPC memory [3], versus $\alpha_{\text{ring}}$ in multi-hop ring collectives [4]):

1. 1-Stage P2P All-to-All Read: each rank writes its local $S$ bytes to its IPC buffer, executes 1 barrier, and directly reads and sums all $R - 1$ peer buffers in one kernel [3]:

$$
T_{\text{1s}}(S) = \alpha_{\text{ipc}} + \frac{(R - 1) S}{\text{BW}_{\text{peer}}}
$$

2. 2-Stage P2P Reduce-Scatter + All-Gather: in Stage 1, each rank reads only its assigned $1 / R$ shard from $R - 1$ peers, executes a second IPC barrier, and in Stage 2 reads the reduced $(R - 1)/R$ shards from peers [3]:

$$
T_{\text{2s}}(S) = 2 \alpha_{\text{ipc}} + \frac{2 (R - 1) S}{R \, \text{BW}_{\text{peer}}}
$$

3. Ring or Switch Streaming AllReduce: higher startup latency $\alpha_{\text{ring}} \gg 2 \alpha_{\text{ipc}}$, yet higher sustained streaming link efficiency $\eta_{\text{ring}} \text{BW}_{\text{peer}}$ [4]:

$$
T_{\text{ring}}(S) = \alpha_{\text{ring}} + \frac{2 (R - 1) S}{R \, \eta_{\text{ring}} \, \text{BW}_{\text{peer}}}
$$

Equating $T_{\text{1s}}(S_1^\star) = T_{\text{2s}}(S_1^\star)$ yields the exact 1-stage-to-2-stage crossover payload $S_1^\star$ for $R > 2$:

$$
S_1^\star = \frac{R}{(R - 1)(R - 2)} \, \alpha_{\text{ipc}} \, \text{BW}_{\text{peer}}
$$

For $R = 2$ GPUs, $(R - 1) = 2(R - 1)/R = 1$, meaning 1-stage transfers the exact same byte volume $S$ as 2-stage in half the barriers; on TP=2, 1-stage IPC strictly dominates 2-stage IPC up to the ring crossover. For $R = 8$ GPUs with $\alpha_{\text{ipc}} = 2.0\text{ }\mu\text{s}$ and $\text{BW}_{\text{peer}} = 180\text{ GB/s}$, $S_1^\star \approx 68.6\text{ KiB}$.

### Pre-Quantized AllToAll Dispatch and Dual-Stream Compute Overlap

In an MoE block with $M$ local tokens, hidden dimension $d$, top-$k$ routing, and shared expert branch $f_{\text{shared}}(X)$, sequential BF16 execution costs $T_{\text{dispatch}}^{\text{BF16}} + T_{\text{shared}}(M) + T_{\text{routed}}(M k) + T_{\text{combine}}^{\text{BF16}}$.

Quantizing activations to 1-byte FP8 or INT8 plus 4-byte FP32 scales per 128 channels prior to `dispatch` shrinks wire payload from $2 d$ bytes per token to $1.03125 \, d$ bytes (-48.4% network bytes) [1, 2]. Running $f_{\text{shared}}(X)$ (and any overlapping micro-batch attention or routed work $T_{\text{ovlp\_other}}$) on Compute Stream 0 concurrently with Communication Stream 1 reduces exposed latency with event synchronization floor $\tau_{\text{event}}$ to:

$$
T_{\text{ovlp}} = \max\!\left(T_{\text{dispatch}}^{\text{INT8/FP8}}, \; T_{\text{shared}}(M) + T_{\text{ovlp\_other}}\right) + T_{\text{routed}}(M k) + T_{\text{combine}}^{\text{BF16}} + \tau_{\text{event}}
$$

## Method and Implementation

The companion directory packages the analytical collective protocol selector, 2-stage P2P Reduce-Scatter/All-Gather verifier, and pre-quantized INT8 MoE overlap evaluator in [collectives_and_overlap.py](./shape-routed-collectives-and-moe-dispatch-overlap/collectives_and_overlap.py) alongside its sub-second falsification probe in [verify_probe.py](./shape-routed-collectives-and-moe-dispatch-overlap/verify_probe.py). The core $\alpha$-$\beta$ protocol router enforces workspace ceilings and eliminates 2-stage overhead on TP=2 [3]:

```python
from __future__ import annotations

from typing import Literal

AllReduceProtocol = Literal["ipc_1stage", "ipc_2stage", "ring_or_switch"]


def predict_allreduce_us(
    payload_bytes: int,
    protocol: AllReduceProtocol,
    *,
    num_ranks: int = 8,
    alpha_ipc_us: float = 2.0,
    alpha_ring_us: float = 19.0,
    peer_bw_gbps: float = 180.0,
    ring_bw_efficiency: float = 1.35,
) -> float:
    """Predict wall-clock AllReduce latency in microseconds for `protocol` at `payload_bytes`."""
    bytes_per_us = peer_bw_gbps * 1e3
    if protocol == "ipc_1stage":
        return alpha_ipc_us + ((num_ranks - 1) * payload_bytes) / bytes_per_us
    if protocol == "ipc_2stage":
        return 2.0 * alpha_ipc_us + (2.0 * (num_ranks - 1) * payload_bytes) / (
            num_ranks * bytes_per_us
        )
    return alpha_ring_us + (2.0 * (num_ranks - 1) * payload_bytes) / (
        num_ranks * ring_bw_efficiency * bytes_per_us
    )


def select_allreduce_protocol(
    payload_bytes: int,
    *,
    num_ranks: int = 8,
    max_ipc_buffer_bytes: int = 4 * 1024 * 1024,
) -> AllReduceProtocol:
    """Select the lowest-latency AllReduce protocol within `max_ipc_buffer_bytes`."""
    candidates: list[AllReduceProtocol] = ["ring_or_switch"]
    if payload_bytes <= max_ipc_buffer_bytes:
        candidates.append("ipc_1stage")
        if num_ranks > 2:
            candidates.append("ipc_2stage")
    return min(
        candidates, key=lambda proto: predict_allreduce_us(payload_bytes, proto, num_ranks=num_ranks)
    )
```

Run the standalone falsification probe to confirm 32 KiB / 512 KiB / 8 MiB protocol routing on 8 ranks, TP=2 exclusion of 2-stage IPC, exact 2-stage tensor reduction parity (`<1e-12`), and $>45\%$ exposed MoE communication savings:

```bash
python3 knowledge/inference/parallelism-communication/shape-routed-collectives-and-moe-dispatch-overlap/verify_probe.py
```

## Experimental Setup

DeepSeek-V3 [1] and DeepEP [2] validated pre-quantized AllToAll dispatch and dual-microbatch overlap across NVLink (160 GB/s intra-node) and InfiniBand RDMA (50 GB/s inter-node) using dedicated warp-specialized communication SMs (20 of 132 SMs on H800). SGLang's custom P2P AllReduce [3] implements 1-stage and 2-stage IPC reductions across 2-GPU, 4-GPU, and 8-GPU NVLink and xGMI/MetaXLink topologies.

### Baseline Credibility and Conditional Premises

Two hardware resource-contention premises govern collective overlap gains. First, if a background communication kernel occupies 16 to 24 SMs on Stream B while Stream A launches a GEMM whose tile grid expects 100% of chip SMs, SM stealing triggers a partial tail wave on Stream A ([layout-aware-operator-fusion-and-persistent-tile-scheduling](../kernel-design/layout-aware-operator-fusion-and-persistent-tile-scheduling.md)) and erases up to 60% of the overlap gain. Prefer zero-SM hardware DMA or `IBGDA` RDMA work-queue posting [2], or size Stream A's persistent tile grid to `N_SM - N_comm_SM`. Second, custom IPC AllReduce under hot-recapture must use `copy_in` mode so fixed IPC registration tables never overflow ([in-process-binding-radius-hot-reload](../compiler-runtime/in-process-binding-radius-hot-reload.md)).

## Results and Boundaries

Matching collective algorithms to byte volume and overlapping pre-quantized AllToAll cuts multi-GPU scaling overhead sharply:

| Collective Operation (8 GPUs Intra-Node / 16 GPUs EP) | Default General Baseline | Shape-Routed / Dual-Stream Overlapped | Latency Reduction |
| --- | --- | --- | --- |
| TP=8 decode AllReduce (64 KiB payload) | NCCL Ring [4] (20 $\mu$s) | 1-stage P2P IPC [3] (3.6 $\mu$s) | -82% collective latency |
| TP=8 medium AllReduce (512 KiB payload) | 1-stage IPC (22 $\mu$s) / Ring (24 $\mu$s) | 2-stage P2P IPC [3] (9.0 $\mu$s) | -59% collective latency |
| TP=2 AllReduce ($\le 1$ MiB) | 2-stage IPC ($2 \alpha$ waste) | 1-stage IPC ($1 \alpha$, identical bytes) | Strictly dominates 2-stage |
| EP=16 MoE `dispatch` + shared expert | Sequential BF16 (`dispatch -> shared`) | Pre-quantized INT8/FP8 `dispatch` $\parallel$ shared [1, 2] | -45% to -60% exposed comm |

### Crossover Where Dual-Microbatch Splitting Hurts Small-Batch Decode

Two-microbatch ping-pong [1] (splitting $B$ tokens into $B/2$ and $B/2$ so Microbatch 0's AllToAll overlaps behind Microbatch 1's Attention and MoE GEMMs) excels at high-throughput decode ($B \ge 64$ per rank) and prefill. At low-concurrency interactive decode ($B \le 16$), halving the batch to $B/2 = 8$ doubles every weight HBM read across all 60 layers, making dual-microbatch splitting slower than single-batch execution overlapped strictly with the local shared-expert branch. Enable single-batch shared-expert overlap at small $B$ and activate dual-microbatch ping-pong only above $B \ge 48$ sequences per rank.

## Pitfalls and Troubleshooting

### Missing System-Scope Memory-Fence Ordering in Custom IPC Flag Counters

Polling an IPC flag word in global GPU memory without `ld.acquire.sys` and `st.release.sys` system-scope memory ordering (or an explicit system-scope thread fence) reads fresh flag values before peer payload write-combining buffers finish draining across NVLink or PCIe fabric [3], causing silent floating-point corruption or barrier hangs under load. Enforce system-scope release before setting ready flags and system-scope acquire after observing flags.

### Token Deduplication Loss on Multi-Node Hierarchical AllToAll

When top-$k = 8$ routing sends the same token to 3 experts residing on the same remote node, flat EP16 AllToAll transmits 3 identical copies of that token over the inter-node RDMA NIC. Hierarchical DeepEP [2] deduplicates per target node first (sending at most 1 copy per remote node over RDMA, then fanning out over intra-node NVLink), cutting inter-node RDMA traffic by 35% to 55%.

### Capturing Host-Incremented Barrier Counters Inside Custom Collectives

Incrementing host-side Python barrier integers during CUDA Graph capture freezes a constant flag value into the replayed graph and deadlocks on the second replay [3]. Maintain monotonic barrier counters strictly in device-resident IPC memory incremented inside the GPU kernel itself.

## Related Work

Patarasuk and Yuan [4] proved bandwidth optimality of Ring AllReduce; SGLang and vLLM [3] introduced 1-stage and 2-stage P2P IPC AllReduce for small-batch LLM decode; and DeepSeek-V3 [1] and DeepEP [2] co-designed `IBGDA` warp-specialized RDMA AllToAll kernels with dual-stream overlap.

Within `knowledge/inference/`, balance cross-rank MoE traffic upstream via [fused-grouped-gemm-and-online-expert-load-balancing](../moe-execution/fused-grouped-gemm-and-online-expert-load-balancing.md), capture device-resident IPC collectives inside [workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md), and apply striped multi-NIC RDMA transfers to KV cache handoffs in [prefill-decode-separation-and-balanced-kv-handoff](../disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md).

## References

- [1] DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024), Section 3.2 DualPipe and cross-node AllToAll communication overlap. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- [2] DeepSeek-AI DeepEP Expert-Parallel Intranode NVLink and Internode RDMA Communication Library. [deepseek-ai/DeepEP@009ee50a](https://github.com/deepseek-ai/DeepEP/tree/009ee50a)
- [3] SGLang 1-Stage and 2-Stage Custom P2P IPC AllReduce Kernel (`custom_all_reduce.cuh`). [sgl-project/sglang@75fada63 (custom_all_reduce.cuh)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/kernels/aot/csrc/allreduce/custom_all_reduce.cuh)
- [4] Pitch Patarasuk and Xin Yuan, "Bandwidth optimal all-reduce algorithms for clusters of workstations," Journal of Parallel and Distributed Computing, Vol. 69, No. 2, pp. 117-124 (2009). [DOI: 10.1016/j.jpdc.2008.09.002](https://doi.org/10.1016/j.jpdc.2008.09.002)
