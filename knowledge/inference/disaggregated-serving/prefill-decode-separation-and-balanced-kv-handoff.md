<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Prefill-Decode Disaggregation and Layer-Streamed RDMA KV Handoffs Eliminate Cross-Phase Interference

Colocating compute-bound long-prompt prefills and bandwidth-bound autoregressive decodes on the same GPU replica forces a single parallelism layout to compromise both phases while coupling tail decode jitter to prompt bursts. Separating prefill and decode onto phase-specialized GPU pools sized by fluid capacity balance and streaming layer-by-layer KV blocks over striped RDMA maximizes cluster goodput under simultaneous TTFT and TPOT SLOs.

## Motivation

Even with dynamic chunked prefill ([chunked-prefill-budgets-and-kv-watermark-admission](../engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md)), colocated serving hits three structural walls on frontier models (60B to 671B dense and MoE) once prompt lengths reach 8K to 64K tokens [1, 2]:

1. Incompatible optimal parallelism topologies: prefill is compute-bound (TTFT scales best with intra-node Tensor Parallelism TP8 or Context Parallelism CP8 at small batch sizes 1 to 2), whereas MoE decode is memory-bandwidth and expert-capacity bound (TPOT and throughput peak at wide DP16/EP16 or EP32 with 64 to 256 concurrent requests). Locking a colocated replica into TP8 underutilizes decode memory bandwidth by 2x to 3x, whereas locking it into EP16 degrades single-prompt TTFT [1, 3].
2. Piggyback interference and quadratic chunk rereads: holding TPOT under 25 ms forces colocated chunked prefill to slice a 24K prompt into dozens of small chunks that repeatedly reread prior KV blocks, inflating TTFT by 1.8x to 3x while still consuming 25% to 35% of every decode step's latency budget [1].
3. Unbalanced KV memory pressure: prefill needs large transient activation workspaces for 16K tokens and can release KV immediately once generation hands off, whereas decode holds long-lived KV pools across hundreds of concurrent sequences [2].

## Applicability

Transition from colocated continuous batching to Prefill-Decode (PD) disaggregation [1, 2, 3] whenever serving 16 or more GPUs under simultaneous TTFT and TPOT SLOs on hardware equipped with high-bandwidth RDMA (100 to 400 Gbps RoCEv2 or InfiniBand rails) or intra-rack NVLink:

```text
Incoming prompt (L_in tokens)
  --> Prefill Pool (N_P instances, TP8 / CP8 compute-tuned):
        Compute layer l=0..L-1; immediately enqueue layer l KV pages onto striped RDMA queue
  --> Layer-streamed RDMA KV transfer (overlaps layers 0..L-2 behind prefill compute)
  --> Decode Pool (N_D instances, DP/EP bandwidth-tuned, CUDA-Graph locked at s_q=1 or MTP s_q=6):
        Receive final layer L-1 KV + first token -> run pure jitter-free decode steps
```

Stay on colocated chunked prefill when deploying on small single-node footprints (4 GPUs or fewer) or over narrow commodity TCP Ethernet (10 to 25 Gbps) with uncompressed MHA or GQA KV caches where network KV handoff takes longer than recomputing prefill locally.

## Principles and Analysis

### Three-Stage Fluid Capacity Balance and Optimal $N_P : N_D$ Ratio

Partition a fixed cluster of $G_{\text{total}}$ GPUs into $N_P$ prefill instances (each consuming $g_P$ GPUs) and $N_D$ decode instances (each consuming $g_D$ GPUs), subject to $N_P g_P + N_D g_D \le G_{\text{total}}$ [1, 3]. Let $h_{\text{cache}} \in [0, 1)$ denote prefix cache hit rate, $\bar{L}_{\text{in}} = (1 - h_{\text{cache}}) L_{\text{prompt}}$ denote mean uncached input tokens, $L_{\text{xfer}}$ denote KV tokens absent on the target decode replica, $\bar{L}_{\text{out}}$ denote mean generated tokens, and $b_{\text{KV,model}}$ denote total KV bytes per token summed across all $L_{\text{layers}}$ layers:

- Prefill service rate per instance (requests/s) from prefill token rate $\text{TokRate}_P$: $\mu_P = \frac{\text{TokRate}_P(\bar{L}_{\text{in}})}{\bar{L}_{\text{in}}}$.
- Decode service rate per instance (requests/s at max SLO-compliant concurrency $B_D^\star$): $\mu_D = \frac{B_D^\star / \mathrm{TPOT}(B_D^\star)}{\bar{L}_{\text{out}}}$.
- Aggregate KV RDMA link service rate across the prefill-to-decode cut, with $m_P$ and $m_D$ NIC rails per prefill and decode instance and effective per-rail bandwidth $\text{BW}_{\text{NIC}}$ [2]:

$$
\mu_{\text{RDMA}}(N_P, N_D) = \frac{\min(N_P m_P, N_D m_D) \, \text{BW}_{\text{NIC}}}{L_{\text{xfer}} \, b_{\text{KV,model}}}
$$

Cluster steady-state request throughput is bounded by the minimum of the three coupled pipes:

$$
\Lambda_{\max}(N_P, N_D) = \min\!\left(N_P \, \mu_P, \; N_D \, \mu_D, \; \mu_{\text{RDMA}}(N_P, N_D)\right)
$$

When RDMA is non-bottlenecked, equating $N_P \mu_P \approx N_D \mu_D$ gives the balanced instance ratio $N_P / N_D \approx \mu_D / \mu_P$. On long-generation reasoning or multi-step speculative workloads (8K to 18K input, 1K to 4K output, compressed MLA KV), a 24-GPU $3 \times 8$ cluster balances at 1P2D (one 8-GPU CP8/TP8 prefill node feeding two 8-GPU DP16/EP16 decode nodes), whereas prompt-heavy RAG extraction (16K to 32K input, 120 to 512 output) shifts the optimum to 2P1D.

### Layer-Wise Pipelined KV Transfer Hiding Equation

If a prefill worker waits until all $L_{\text{layers}}$ finish computing before starting RDMA `Write` of $L_{\text{xfer}} b_{\text{KV,model}}$ bytes, TTFT pays the full serial sum $T_{\text{prefill}} + T_{\text{RDMA}}$. Posting an asynchronous zero-copy RDMA `Write` at the completion event of each layer $l \in \{0, \dots, L_{\text{layers}} - 1\}$ [2, 4] streams layer $l$'s KV slab ($S_{\text{layer}} = L_{\text{xfer}} b_{\text{KV,layer}}$) concurrently behind layer $(l + 1)$'s GPU compute ($t_{\text{comp}} = T_{\text{prefill}} / L_{\text{layers}}$). With doorbell control overhead $\tau_{\text{ctrl}}$ and striped transfer bandwidth $\text{BW}_{\text{striped}}$, visible post-prefill network tail collapses to:

$$
\Delta \mathrm{TTFT}_{\text{pipelined}} = \tau_{\text{ctrl}} + t_{\text{xfer,layer}} + \left(L_{\text{layers}} - 1\right) \max\!\left(0, \; t_{\text{xfer,layer}} - t_{\text{comp}}\right), \qquad t_{\text{xfer,layer}} = \frac{S_{\text{layer}}}{\text{BW}_{\text{striped}}}
$$

Whenever $\text{BW}_{\text{striped}} \ge S_{\text{layer}} / t_{\text{comp}}$, every layer $0 \dots L_{\text{layers}} - 2$ transfers completely behind GPU prefill compute, leaving under 1.5 ms of exposed single-layer tail on TTFT and 0.0 ms of prefill interference on decode TPOT.

## Method and Implementation

The companion directory packages the integer $N_P : N_D$ cluster capacity optimizer and layer-pipelined RDMA simulator in [pd_disaggregation.py](./prefill-decode-separation-and-balanced-kv-handoff/pd_disaggregation.py) alongside its sub-second falsification probe in [verify_probe.py](./prefill-decode-separation-and-balanced-kv-handoff/verify_probe.py). The timeline simulator below compares end-of-prefill serial KV transfer against layer-pipelined RDMA streaming [2, 4]:

```python
from __future__ import annotations

import numpy as np


def compute_pipelined_handoff_ms(
    *,
    num_layers: int,
    prefill_total_ms: float,
    kv_bytes_per_req: float,
    striped_bw_bytes_per_s: float,
    doorbell_ctrl_ms: float = 0.45,
) -> tuple[float, float]:
    """Return `(serial_handoff_ms, pipelined_exposed_handoff_ms)` across `num_layers`."""
    layer_comp_ms = prefill_total_ms / float(num_layers)
    layer_xfer_ms = (kv_bytes_per_req / float(num_layers)) / (striped_bw_bytes_per_s / 1000.0)

    comp_done = np.arange(1, num_layers + 1, dtype=np.float64) * layer_comp_ms
    rdma_finish = 0.0
    for l_idx in range(num_layers):
        rdma_start = max(float(comp_done[l_idx]), rdma_finish)
        rdma_finish = rdma_start + layer_xfer_ms

    serial_ms = doorbell_ctrl_ms + num_layers * layer_xfer_ms
    exposed_ms = doorbell_ctrl_ms + max(0.0, rdma_finish - float(comp_done[-1]))
    return serial_ms, exposed_ms
```

Run the standalone falsification probe to verify 2P1D-to-1P2D optimal split shifts across output lengths, $>95\%$ hiding of 24 ms KV transfers behind layer compute, and slow-TCP uncompressed-MHA disaggregation falsification:

```bash
python3 knowledge/inference/disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff/verify_probe.py
```

## Experimental Setup

DistServe [1] evaluated prefill-decode disaggregation across 13B, 66B, and 175B models on 32 NVIDIA A100 GPUs, raising dual-SLO-compliant goodput by 2.0x to 4.48x over colocated vLLM. Splitwise [3] independently demonstrated phase-specialized hardware pools, while Mooncake [2, 4] deployed KV-centric disaggregation using `TransferEngine` multi-NIC RDMA striping across GPUDirect RDMA and CPU DRAM pools, boosting long-context throughput by up to 525% under production SLOs.

### Baseline Credibility and Conditional Premises

Two physical topology details decide whether PD disaggregation matches paper gains in production. First, if an 8-GPU server hosts 4 RDMA NICs split across dual PCIe root complexes (GPUs 0 to 3 sharing root complex A with two local NICs, and GPUs 4 to 7 sharing root complex B with the other two NICs) and the transfer engine binds all 8 ranks onto `mlx5_0` alone, cross-root PCIe traversal caps KV handoff at one quarter of hardware link bandwidth [4]. Every GPU rank must stripe RDMA Queue Pairs onto its PCIe-affine NICs. Second, under bursty prompt-length arrivals, a static 1P2D split experiences transient prefill queue spikes unless prefill batch pacing or elastic routing absorbs bursts.

## Results and Boundaries

Specializing phase parallelism and pipelining layer KV RDMA transfers decouples TTFT from TPOT:

| Serving Architecture (24 GPUs, 16K MLA Prompts) | Decode TPOT Jitter | KV Handoff TTFT Cost | Cluster Goodput vs Colocated |
| --- | --- | --- | --- |
| Colocated continuous batching | Coupled to prefill chunks | 0 ms (in-place HBM) | $1.0\times$ baseline |
| Disaggregated PD + end-of-prefill serial RDMA | 0.0 ms prefill interference | +22 to +45 ms exposed | $1.6\times\text{ to }2.2\times$ |
| Disaggregated PD + layer-streamed 4-NIC RDMA [2, 4] | 0.0 ms prefill interference | $<1.5$ ms exposed (1 layer) | $1.9\times\text{ to }2.8\times$ |
| Disaggregated PD over 10 Gbps TCP + raw MHA KV | 0.0 ms interference | $>12\,000$ ms stall (broken) | $<0.1\times$ (stay colocated) |

### Crossover Against Colocated Serving on Short Prompts and High Prefix-Hit Rates

When prompts are short ($\bar{L}_{\text{in}} \le 512$ tokens) and `RadixCache` already hits 90% of tokens locally in HBM ($\bar{L}_{\text{delta}} \le 50$ tokens), prefill takes under 4 ms while cross-node RDMA reservation handshakes prevent single-pool statistical multiplexing across all GPUs. Reserve PD disaggregation for medium-to-long uncached prompt regimes ($\bar{L}_{\text{in}} \ge 1024$) or wide-EP MoE architectures where prefill and decode require fundamentally different TP/CP versus DP/EP layouts.

## Pitfalls and Troubleshooting

### Pre-Allocating Decode KV Pages Too Late and Deadlocking Prefill HBM

If a prefill worker computes a 16K prompt before confirming that a target decode worker has reserved matching physical KV page slots, concurrent prefills waiting on full decode pools exhaust the prefill node's transient KV buffer and deadlock the pipeline [2]. Acquire a decode KV reservation ticket before launching prefill compute or evict completed prefill KV immediately into a host-DRAM staging ring buffer [2, 4].

### Asymmetric TP/CP to DP KV Layout Transposition Stalls

When Prefill runs TP8 or CP8 context-sharded ring chunks while Decode runs DP16 (each single decode GPU needing all layers' full absorbed 576-dim MLA latent vectors for its assigned request), mismatched shard layouts force strided scatter copies. On MLA, because the 576-dim latent vector is head-unsharded across TP, gather CP sequence chunks into contiguous page blocks before or during striped RDMA `Write` so the target DP decode GPU receives ready-to-attend contiguous pages.

### Sawtooth Prefill Bursts Flooding Decode Admission Simultaneously

If an 8-GPU prefill node finishes a batch of long requests at the exact same millisecond and dumps all of them into one decode rank on the same step, decode batch size jumps abruptly across a CUDA Graph bucket boundary. Stagger prefill batch pacing and distribute handoffs evenly across decode DP ranks via [cache-queue-aware-routing-and-deadline-admission](../routing-admission/cache-queue-aware-routing-and-deadline-admission.md).

## Related Work

Zhong et al. [1] and Patel et al. [3] independently established compute-versus-memory phase disaggregation for LLM serving; Hu et al. [5] combined chunked prefill with disaggregated decode in TetriInfer; and Qin et al. [2, 4] introduced KV-centric multi-NIC RDMA pools and overload prediction in Mooncake.

Within `knowledge/inference/`, compare against single-pool chunking in [chunked-prefill-budgets-and-kv-watermark-admission](../engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md), compress per-token KV transfer bytes by 7x to 14x via [absorbed-mla-and-quantized-kv-layout-matching](../attention-state/absorbed-mla-and-quantized-kv-layout-matching.md), and steer ingress traffic across prefill and decode pools using [cache-queue-aware-routing-and-deadline-admission](../routing-admission/cache-queue-aware-routing-and-deadline-admission.md).

## References

- [1] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang, "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving," Proceedings of USENIX OSDI, pp. 193-210 (2024), Sections 3-5. [arXiv:2401.09670](https://arxiv.org/abs/2401.09670)
- [2] Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu, "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving," Proceedings of USENIX FAST (2025), Sections 3-4. [arXiv:2407.00079](https://arxiv.org/abs/2407.00079)
- [3] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini, "Splitwise: Efficient Generative LLM Inference Using Phase Splitting," Proceedings of ACM/IEEE ISCA (2024). [arXiv:2311.18677](https://arxiv.org/abs/2311.18677)
- [4] Mooncake Multi-NIC RDMA Transfer Engine (`TransferEngine` C++ API). [kvcache-ai/Mooncake@c5e6d02e (transfer_engine.h)](https://github.com/kvcache-ai/Mooncake/blob/c5e6d02e/mooncake-transfer-engine/include/transfer_engine.h)
- [5] Cunchen Hu et al., "Inference without Interference: Disaggregate LLM Inference for Mixed Downstream Workloads" (2024). [arXiv:2401.11181](https://arxiv.org/abs/2401.11181)
