<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Prefill-Decode Disaggregation and Layer-Streamed RDMA KV Handoffs Eliminate Cross-Phase Interference

Colocating compute-bound long-prompt prefills and bandwidth-bound autoregressive decodes on the same GPU replica forces a single parallelism layout to compromise both phases while coupling tail decode jitter to prompt bursts. Separating prefill and decode onto phase-specialized GPU pools sized by fluid capacity balance, coalescing contiguous page transfers over PCIe-affine striped RDMA, and gating decode admission on full-shard completion maximize cluster goodput under simultaneous TTFT and TPOT SLOs.

## Background and Motivation

Even with dynamic chunked prefill ([chunked-prefill-budgets-and-kv-watermark-admission](../engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md)), colocated serving hits three structural walls on frontier models (60B to 671B dense, hybrid, and MoE) once prompt lengths reach 3K to 64K tokens [1, 2]:

- Incompatible optimal parallelism topologies: prefill is compute-bound (TTFT scales best with intra-node TP8 or interleaved CP8 at small batch sizes), whereas MoE decode is memory-bandwidth and expert-capacity bound (TPOT and throughput peak at wide DP16/EP16 or EP32 across 64 to 256 concurrent sequences) [1, 3].
- Piggyback interference and quadratic chunk rereads: holding TPOT under 25 ms forces colocated chunked prefill to slice a 24K prompt into dozens of small chunks that reread prior KV blocks, inflating TTFT by 1.8x to 3x while consuming 25% to 35% of every decode step's latency budget [1].
- Asymmetric memory footprints and incomplete-handoff hazards: prefill requires large transient workspaces and releases KV immediately after transfer, whereas decode holds long-lived KV and recurrent state pools [2], and admitting a request on decode before every striped KV and recurrent state shard returns `ret == 0` silently reads uninitialized HBM.

## Applicability

Transition from colocated continuous batching to Prefill-Decode (PD) disaggregation [1, 2, 3] whenever serving 16 or more GPUs under simultaneous TTFT and TPOT SLOs on hardware equipped with high-bandwidth RDMA (100 to 400 Gbps RoCEv2 or InfiniBand rails) or intra-rack NVLink:

```text
Incoming prompt (L_in tokens)
  --> Prefill Pool (N_P instances, TP8 / CP8 compute-tuned):
        Reserve target decode KV/state slots; coalesce adjacent pages & stripe layer-wise RDMA
  --> Layer-streamed multi-NIC RDMA (overlaps layers 0..L-2 behind prefill compute)
  --> Decode Pool (N_D instances, DP/EP bandwidth-tuned, graphed at s_q=1 or MTP s_q=6):
        Gate KVPoll.Success strictly on all required_dst_info_num shards == 0 -> jitter-free decode
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: three-pipe fluid capacity balance $\Lambda_{\max} = \min(N_P \mu_P, N_D \mu_D, \mu_{\text{RDMA}})$ [1, 3], layer-wise pipelined RDMA hiding behind compute [2], closed-loop token-flow conservation ceiling $\Theta_{\max}^{\text{PD}}$, pre-launch decode slot reservation preventing prefill HBM deadlocks, and full-shard zero-error completion barriers before decode admission hold across all GPU vendors, RDMA fabrics, and serving frameworks.
- Tier 2 recalibrated parameters: size $N_P : N_D$ from workload $\bar{L}_{\text{in}} / \bar{L}_{\text{out}}$ and prefix hit rate $h_{\text{cache}}$ (1P2D on reasoning/speculative decode versus 2P1D on prompt-heavy RAG), calibrate per-token transfer bytes $b_{\text{KV,model}}$ (raw MHA/GQA versus 7x..14x smaller MLA plus BF16 recurrent state), and stripe across PCIe-root-affine NIC rails $\text{BW}_{\text{striped}}$.
- Tier 3 fabric and framework specifics: coalesce only page runs that are physically contiguous on both source and destination pools in Mooncake `batch_transfer_sync` [4], stripe layer slices across CP-TP ranks sharing identical KV replicas, and stay on colocated chunked prefill over narrow 10..25 Gbps TCP Ethernet with uncompressed MHA KV caches.

## Principles and Analysis

### Three-Stage Fluid Capacity Balance and Closed-Loop Throughput Ceiling

Partition $G_{\text{total}}$ GPUs into $N_P$ prefill instances ($g_P$ GPUs each) and $N_D$ decode instances ($g_D$ GPUs each) with $N_P g_P + N_D g_D \le G_{\text{total}}$ [1, 3]. With prefix hit rate $h_{\text{cache}} \in [0, 1)$, uncached prompt length $\bar{L}_{\text{in}} = (1 - h_{\text{cache}}) L_{\text{prompt}}$, transferred tokens $L_{\text{xfer}}$, generated length $\bar{L}_{\text{out}}$, total model KV-plus-state bytes per token $b_{\text{KV,model}}$, instance rates $\mu_P = \text{TokRate}_P(\bar{L}_{\text{in}}) / \bar{L}_{\text{in}}$ and $\mu_D = (B_D^\star / \mathrm{TPOT}(B_D^\star)) / \bar{L}_{\text{out}}$, and per-rail NIC bandwidth $\text{BW}_{\text{NIC}}$ across $m_P, m_D$ rails [2]:

$$
\mu_{\text{RDMA}}(N_P, N_D) = \frac{\min(N_P m_P, N_D m_D) \, \text{BW}_{\text{NIC}}}{L_{\text{xfer}} \, b_{\text{KV,model}}}, \qquad \Lambda_{\max}(N_P, N_D) = \min\!\big(N_P \mu_P,\; N_D \mu_D,\; \mu_{\text{RDMA}}(N_P, N_D)\big)
$$

In a closed-loop benchmark of $N_{\text{req}}$ requests each of input $L_{\text{in}}$ and output $L_{\text{out}}$ where prefill processes $k_{\text{bucket}}$ requests per full bucket in median time $T_{\text{prefill}}$ with startup/drain tail $T_{\text{tail}}$, total cluster output token throughput cannot exceed the prefill-fed conservation ceiling:

$$
\Theta_{\max}^{\text{PD}} = \frac{N_{\text{req}} \cdot L_{\text{out}}}{\frac{N_{\text{req}}}{k_{\text{bucket}}} T_{\text{prefill}} + T_{\text{tail}}}
$$

Once decode optimizations push decode capacity above $N_P \mu_P$, further end-to-end throughput gains at high concurrency require shrinking $T_{\text{prefill}}$ directly ([sync-free-cp-prefill-overlap-and-pci-affine-late-binding](../disaggregated-serving/sync-free-cp-prefill-overlap-and-pci-affine-late-binding.md)).

### Layer-Wise Pipelined KV Transfer Hiding and All-Shard Completion Barrier

Posting asynchronous zero-copy RDMA transfers at each layer $l \in \{0, \dots, L_{\text{layers}} - 1\}$ [2, 4] overlaps layer $l$'s transfer $t_{\text{xfer,layer}} = S_{\text{layer}} / \text{BW}_{\text{striped}}$ behind layer $(l + 1)$'s compute $t_{\text{comp}} = T_{\text{prefill}} / L_{\text{layers}}$:

$$
\Delta \mathrm{TTFT}_{\text{pipelined}} = \tau_{\text{ctrl}} + t_{\text{xfer,layer}} + (L_{\text{layers}} - 1) \max\!\big(0,\; t_{\text{xfer,layer}} - t_{\text{comp}}\big)
$$

When CP-TP source ranks stripe layer ranges (plus any hybrid recurrent state slabs) in parallel across multiple NICs, decode-side admission polling must track per-request shard arrival counts and transition to `KVPoll.Success` strictly when all required destination shards arrive with zero transport errors (`ret == 0`). Releasing a request into decode when $k < \text{required\_dst\_info\_num}$ shards have landed silently feeds stale KV or recurrent state rows into attention.

## Method and Implementation

Upstream module coordinates are recorded in [code_refs.md](./prefill-decode-separation-and-balanced-kv-handoff/code_refs.md). The companion directory packages the integer $N_P : N_D$ capacity planner, layer-pipelined RDMA timeline model, closed-loop conservation ceiling, and all-shard completion barrier verifier in [pd_disaggregation.py](./prefill-decode-separation-and-balanced-kv-handoff/pd_disaggregation.py) alongside its sub-second falsification probe in [verify_probe.py](./prefill-decode-separation-and-balanced-kv-handoff/verify_probe.py):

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
        rdma_finish = max(float(comp_done[l_idx]), rdma_finish) + layer_xfer_ms
    serial_ms = doorbell_ctrl_ms + num_layers * layer_xfer_ms
    exposed_ms = doorbell_ctrl_ms + max(0.0, rdma_finish - float(comp_done[-1]))
    return serial_ms, exposed_ms


def verify_all_shards_kv_handoff_barrier(
    shard_return_codes: list[int],
    *,
    required_dst_shards: int,
) -> str:
    """Return `'Success'`, `'Failed'`, or `'Waiting'` enforcing full-shard RDMA completion."""
    if any(code != 0 for code in shard_return_codes):
        return "Failed"
    if len(shard_return_codes) < required_dst_shards:
        return "Waiting"
    return "Success"
```

Run the standalone falsification probe to verify 2P1D-to-1P2D split shifts, $>95\%$ hiding of 24 ms KV transfers, slow-TCP uncompressed-MHA falsification, closed-loop conservation bounds, and incomplete-shard premature-decode blocking:

```bash
python3 -B knowledge/inference/disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff/verify_probe.py
```

## Experimental Setup

DistServe [1] evaluated PD disaggregation across 13B to 175B models on 32 NVIDIA A100 GPUs (2.0x to 4.48x dual-SLO goodput over colocated vLLM), Splitwise [3] demonstrated phase-specialized pools, and Mooncake [2, 4] deployed multi-NIC RDMA KV pools boosting long-context throughput up to 525%. Controlled single-NIC versus dual-root 4-NIC RoCEv2 striping (four 200 Gbps NICs per 8-GPU node) and closed-loop 1P2D conservation bounds were further verified on a 24-GPU $3 \times 8$ 1P2D cluster (one 8-GPU CP8 prefill node feeding two 8-GPU DP16/EP16 decode nodes of 64 GiB 104-CU GPUs) running 1,792 single-turn 3,072-input / 1,024-output requests on a W8A8 hybrid MLA+recurrent MoE model under `cold_start` and `--disable-radix-cache`.

## Results and Boundaries

Specializing phase parallelism, striping across PCIe-affine RDMA rails, and pipelining layer transfers decouple TTFT from TPOT while transparently separating network gains from kernel/schedule gains:

| Serving Architecture & Ablation | Decode TPOT Jitter | KV Handoff / Network Effect | Verified Throughput / Goodput |
| --- | --- | --- | --- |
| Colocated continuous batching [1] | Coupled to prefill chunks | 0 ms (in-place HBM) | $1.0\times$ baseline |
| Disaggregated PD + layer-streamed 4-NIC RDMA [2, 4] | 0.0 ms prefill interference | $<1.5$ ms exposed (1 layer) | $1.9\times\text{ to }2.8\times$ dual-SLO goodput |
| Disaggregated identical kernel trunk: 1-NIC vs 4-NIC RDMA | 0.0 ms interference | 1x 200Gb vs 4x 200Gb dual-root | c=128: `1.51×` (1-NIC) -> `1.59×` vs `#0` (+5.10% NICs; +51.1% kernels vs `#0` base) |
| Disaggregated PD over 10 Gbps TCP + raw MHA KV | 0.0 ms interference | $>12\,000$ ms stall | $<0.1\times$ (falsified; stay colocated) |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: stay colocated on short prompts ($\bar{L}_{\text{in}} \le 512$) with $>90\%$ local `RadixCache` hit rates or small $\le 4$-GPU footprints; disaggregate once uncached prompts exceed 1K tokens or wide-EP MoE decode diverges from TP/CP prefill topologies.
- Tier 2 hardware recalibration: bind each GPU rank strictly to RDMA NICs on its local PCIe root complex (preventing 50% cross-root host-bridge contention), and recompute $\Theta_{\max}^{\text{PD}}$ whenever $T_{\text{prefill}}$ drops so decode per-rank request caps (`per_ep_rank_max_reqs`) absorb higher active concurrency safely.
- Tier 3 transport safety: merge only source-and-destination physically contiguous page runs in `batch_transfer_sync`. Fail requests immediately on any non-zero RDMA return code, and hold `KVPoll.Waiting` until every required KV and recurrent-state shard arrives.

## Pitfalls and Troubleshooting

### Admitting Decode Before All Striped KV and State Shards Complete

When CP-TP prefill ranks stripe layer blocks and hybrid recurrent states across multiple RDMA calls, marking a request ready on the first arriving completion callback starts decode with zeroed or stale upper-layer KV pages. Enforce an exact shard barrier `completed_shards == required_dst_info_num` with `ret == 0` on every shard.

### Pre-Allocating Decode KV Pages Too Late and Deadlocking Prefill HBM

Computing a 16K prompt before confirming target decode page reservation exhausts the prefill node's transient KV pool when decode is full [2]. Reserve decode slot tickets prior to prefill launch (or stage via host DRAM [2, 4]) and bound pure-prefill radix-disabled KV pools to active in-flight capacity (`max(4 * M_prefill, 262144)` tokens) to free HBM for graph workspaces.

### Sawtooth Prefill Bursts and Cross-Root Single-NIC Bottlenecks

Binding all 8 GPUs on a dual-root server onto one RDMA NIC caps bandwidth at one quarter of four-NIC line rate, while dumping simultaneous full-bucket completions onto one decode rank spikes decode graph buckets. Pair dual-root NIC affinity with island-interleaved late-bound dispatch in [sync-free-cp-prefill-overlap-and-pci-affine-late-binding](../disaggregated-serving/sync-free-cp-prefill-overlap-and-pci-affine-late-binding.md).

## Related Work

Zhong et al. [1] and Patel et al. [3] established compute-versus-memory phase disaggregation; Hu et al. [5] combined chunking with disaggregated decode in TetriInfer; and Qin et al. [2, 4] built KV-centric multi-NIC RDMA pools in Mooncake.

Within `knowledge/inference/`, optimize intra-prefill CP row-permutation equivariance and PCIe-affine late binding in [sync-free-cp-prefill-overlap-and-pci-affine-late-binding](../disaggregated-serving/sync-free-cp-prefill-overlap-and-pci-affine-late-binding.md), guard cross-island mailboxes and decode symmetric EP buffers in [lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds](../parallelism-communication/lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds.md), compress KV handoff bytes via [absorbed-mla-and-quantized-kv-layout-matching](../attention-state/absorbed-mla-and-quantized-kv-layout-matching.md), and compare single-pool chunking in [chunked-prefill-budgets-and-kv-watermark-admission](../engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md).

## References

- [1] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang, "DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving," Proceedings of USENIX OSDI, pp. 193-210 (2024), Sections 3-5. [arXiv:2401.09670](https://arxiv.org/abs/2401.09670)
- [2] Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu, "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving," Proceedings of USENIX FAST (2025), Sections 3-4. [arXiv:2407.00079](https://arxiv.org/abs/2407.00079)
- [3] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini, "Splitwise: Efficient Generative LLM Inference Using Phase Splitting," Proceedings of ACM/IEEE ISCA (2024). [arXiv:2311.18677](https://arxiv.org/abs/2311.18677)
- [4] Mooncake Multi-NIC RDMA Transfer Engine and SGLang Mooncake Connector (`TransferEngine` and `MooncakeKVManager`). [kvcache-ai/Mooncake@c5e6d02e (transfer_engine.h)](https://github.com/kvcache-ai/Mooncake/blob/c5e6d02e/mooncake-transfer-engine/include/transfer_engine.h); [sgl-project/sglang@75fada63 (mooncake/conn.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/disaggregation/mooncake/conn.py)
- [5] Cunchen Hu et al., "Inference without Interference: Disaggregate LLM Inference for Mixed Downstream Workloads" (2024). [arXiv:2401.11181](https://arxiv.org/abs/2401.11181)
