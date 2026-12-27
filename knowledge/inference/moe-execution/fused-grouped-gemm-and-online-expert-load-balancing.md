<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Tile-Aligned Grouped GEMMs and Online Expert Load Balancing Eliminate MoE Straggler Stalls

Routing sparse Mixture-of-Experts (MoE) tokens onto static 1-to-1 expert-to-GPU placements suffers from both Tensor-Core M-tile padding waste on cold experts and 2x to 4x straggler stalls on hot domain experts waiting at the AllToAll combine barrier. Fusing permutation with masked and contiguous Grouped GEMM schedules and replicating hot experts across ranks via sliding-window Expert Parallelism Load Balancing (`EPLB`) cuts tail expert load toward the cluster mean without altering router weights.

## Motivation

Modern frontier models (DeepSeek-V3 [1], Qwen3-235B-A22B, GLM-5, MiMo) route each token to top-$k$ ($k = 8$) out of $E = 128$ to 256 fine-grained routed experts distributed across $R$ Expert-Parallel (EP) GPUs ($E / R$ local experts per rank). Two coupled inefficiencies prevent naive EP execution from scaling linearly:

1. Small-M tile padding inflation inside Grouped GEMM: when $B \cdot s_q = 64$ tokens on a rank fan out across 32 local experts with $k = 8$, average tokens per local expert is $\bar{m} = 16$, with half of active experts receiving 1 to 7 tokens. Hardware Tensor-Core `WGMMA` and `MFMA` tiles require row alignment $B_M \in \{64, 128\}$ (or 16 to 32 on masked decode kernels [3, 5]); padding every 2-token expert up to a 128-row GEMM tile wastes over 80% of Tensor-Core cycles on zero-padded rows.
2. Cross-rank hot-expert skew (AllToAll barrier stragglers): even well-trained routers exhibit sharp domain skew at inference time (for example Python coding or CJK prompts sending $3.5\times$ average traffic to syntax experts stacked on GPU rank 2). Because EP `combine` waits for the slowest rank ($\max_r L_r$), rank 2 runs at $3.2\times$ load while the remaining GPUs sit idle at the AllToAll barrier [1, 2].

## Applicability

Combine tile-adaptive MoE kernel dispatch [3, 5] (switching from masked small-$M$ decode kernels at low token density to contiguous M-aligned DeepGEMM grouped tiles on prefill) with zero-retraining online `EPLB` replica rebalancing [1, 2] across all multi-GPU EP deployments ($R \ge 4$):

```text
Token-to-expert counts c[0..E-1]
  --> 1. Kernel dispatch: mean m_e < 16 -> small-M masked/persistent MoE kernel
                          mean m_e >= 32 -> contiguous M-aligned Grouped GEMM (DeepGEMM)
  --> 2. Online EPLB: allocate N_slots = E + N_redundant physical slots proportionally to EMA counts
                      pack replicas across R ranks via LPT greedy balance -> split traffic 1 / r_e
```

Reserve $N_{\text{red}} \in [R, 2R]$ redundant expert slots (1 to 2 extra expert weight slabs per GPU, adding 6% to 12% expert weight HBM) whenever live expert max-to-mean load ratio $\max_r L_r / \bar{L}$ exceeds 1.25.

## Principles and Analysis

### Ragged Grouped GEMM Tile-Padding Waste Equation

Suppose $E_{\text{local}}$ experts on one rank receive token counts $m_1, m_2, \dots, m_{E_{\text{local}}} \ge 0$ with total routed token-expert pairs $M_{\text{tot}} = \sum_{e=1}^{E_{\text{local}}} m_e$. A block-aligned Grouped GEMM kernel [3, 4] pads each non-empty expert ($m_e > 0$) up to hardware tile multiple $B_M$:

$$
M_{\text{padded}}(B_M) = \sum_{e : m_e > 0} B_M \left\lceil \frac{m_e}{B_M} \right\rceil \ge M_{\text{tot}} + B_M \cdot |\{e : 0 < m_e < B_M\}| - \sum_{0 < m_e < B_M} m_e
$$

Two distinct hardware bottlenecks are governed by mean expert density $\bar{m} = M_{\text{tot}} / E_{\text{local}}$:

- Decode and low-density regime ($\bar{m} < 16$): most touched experts receive $1 \le m_e \le 12$ tokens, so $B_M = 128$ inflates effective rows by $8\times$ to $20\times$, and HBM weight reads of unique touched experts $|\{e : m_e > 0\}| \cdot S_{\text{expert}}$ dominate runtime. Use a masked small-$M$ persistent MoE kernel ($B_M = 16$ [3, 5]) that skips untouched experts (`m_e == 0`) via device-side `masked_m` predicates without CPU synchronization.
- Prefill and high-density regime ($\bar{m} \ge 64$): $M_{\text{padded}}(64) / M_{\text{tot}} < 1.35$, placing execution on the Tensor-Core compute roof where contiguous $B_M = 64$ or 128 grouped GEMM reaches 85% to 92% peak FP8 or INT8 throughput [3].

### DeepSeek `EPLB` Redundant Expert Replication and LPT Rank Packing

Because MoE experts are stateless pure functions $y = f_e(x)$ whose outputs sum linearly as $\sum_{e \in \text{TopK}(x)} w_e f_e(x)$, placing $r_e \ge 1$ identical weight copies of hot expert $e$ on distinct GPUs and routing whole tokens round-robin across its $r_e$ physical replicas (`load_per_replica(e) = c_e / r_e`) preserves exact mathematical output with zero fine-tuning [1, 2].

Given exponentially smoothed expert activation counts $c_0, \dots, c_{E-1}$ over a sliding window and $S_{\text{phys}} = E + N_{\text{red}}$ total physical slots across $R$ ranks ($S_{\text{phys}} / R$ slots per rank) [2]:

1. Greedy max-quotient replica allocation: initialize $r_e = 1$ for all $e \in \{0, \dots, E-1\}$; for each of the $N_{\text{red}}$ extra slots, pick $e^\star = \arg\max_e (c_e / r_e)$ and increment $r_{e^\star} \leftarrow r_{e^\star} + 1$, minimizing $\max_e (c_e / r_e)$ globally.
2. Capacity-constrained Longest-Processing-Time (LPT) rank packing: sort all $S_{\text{phys}}$ physical expert replicas descending by expected replica load $\tilde{c}_i = c_{e(i)} / r_{e(i)}$, and assign each replica to the GPU rank $r \in \{0, \dots, R-1\}$ that still has fewer than $S_{\text{phys}} / R$ slots and minimal cumulative load $L_r$:

$$
\text{Speedup}_{\text{EP}} = \frac{\max_{0 \le r < R} L_r^{\text{static}}}{\max_{0 \le r < R} L_r^{\text{EPLB}}}
$$

On multi-node deployments, hierarchical two-stage `EPLB` [2] packs expert groups across nodes first so hot experts keep local replicas inside every node (cutting inter-node RDMA AllToAll volume), then balances individual GPUs inside each node over intra-node links.

## Method and Implementation

The companion directory packages the Grouped-GEMM tile efficiency analyzer, DeepSeek `EPLB` max-quotient replicator and LPT rank packer, and exact replicated MoE verifier in [moe_eplb.py](./fused-grouped-gemm-and-online-expert-load-balancing/moe_eplb.py) alongside its sub-second falsification probe in [verify_probe.py](./fused-grouped-gemm-and-online-expert-load-balancing/verify_probe.py). The core max-quotient replication and LPT rank packing algorithm runs on the host every few thousand steps at zero per-step synchronization cost [2]:

```python
from __future__ import annotations

import numpy as np


def pack_eplb_replicas(
    expert_counts: np.ndarray,
    *,
    num_ranks: int,
    redundant_per_rank: int = 2,
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Allocate `num_ranks * redundant_per_rank` hot replicas and LPT-pack slots across ranks."""
    num_experts = len(expert_counts)
    replicas = [1] * num_experts
    for _ in range(num_ranks * redundant_per_rank):
        hot_e = max(range(num_experts), key=lambda e: float(expert_counts[e]) / replicas[e])
        replicas[hot_e] += 1

    slots_per_rank = (num_experts // num_ranks) + redundant_per_rank
    items = sorted(
        ((float(expert_counts[e]) / replicas[e], e) for e in range(num_experts) for _ in range(replicas[e])),
        reverse=True,
    )
    rank_loads = [0.0] * num_ranks
    rank_slots: list[list[int]] = [[] for _ in range(num_ranks)]
    for share, log_e in items:
        eligible = [r for r in range(num_ranks) if len(rank_slots[r]) < slots_per_rank]
        dst = min(eligible, key=lambda r: rank_loads[r])
        rank_slots[dst].append(log_e)
        rank_loads[dst] += share
    return tuple(replicas), tuple(tuple(s) for s in rank_slots)
```

Run the standalone falsification probe to confirm $>95\%$ padding waste of $B_M = 128$ on sparse decode, $>2.8\times$ straggler speedup collapsing max-to-mean skew from $3.2\times$ below $1.15\times$, and $<10^{-13}$ MoE output parity:

```bash
python3 knowledge/inference/moe-execution/fused-grouped-gemm-and-online-expert-load-balancing/verify_probe.py
```

## Experimental Setup

DeepGEMM [3] and `EPLB` [1, 2] power DeepSeek-V3 production inference (256 routed experts plus 1 shared expert across EP clusters), integrated alongside fused Triton MoE kernels in SGLang [5]. MegaBlocks [4] established block-sparse dropless MoE Grouped GEMM without capacity-factor token dropping.

### Baseline Credibility and Conditional Premises

Two physical costs bound `EPLB` reconfiguration frequency. First, migrating or replicating an expert across ranks requires copying `(W_gate_up, W_down)` weights (45 to 90 MiB per expert in FP8 on DeepSeek-V3 [1]) over P2P interconnect or from host DRAM. Triggering weight migration every few seconds thrashes HBM bandwidth; accumulate device-side `expert_counts` asynchronously and execute background weight staging plus atomic routing-table swaps every 3 to 10 minutes. Second, at single-request concurrency ($B = 1$, top-8), only 8 experts fire globally across 16 GPUs, so at least 8 GPUs receive zero experts regardless of placement. `EPLB` pays off in batched serving where total dispatched token-expert pairs satisfy $B \cdot s_q \cdot k \ge 4 R$.

## Results and Boundaries

Pairing density-switched Grouped GEMM kernels with sliding-window `EPLB` replication removes both local padding waste and cluster straggler bubbles:

| MoE Workload Regime ($E = 256, k = 8, R = 16$) | Contiguous $B_M=128$ + Static 1:1 EP | Masked/Contiguous Switch + `EPLB` (+2 slots/GPU) | Bottleneck Eliminated |
| --- | --- | --- | --- |
| Sparse decode ($B = 8, \bar{m} = 2.5$) | $<6\%$ GEMM row util | $2.1\times\text{ to }3.0\times$ faster MoE kernel [3, 5] | Eliminates 128-row zero-padding & untouched loads |
| Domain-skewed batch decode ($B = 64$, code traffic) | Max/Mean = $3.1\times$ (68% GPU idle) | Max/Mean = $1.12\times$ ($+2.4\times$ MoE throughput) [2] | Eliminates single-rank hot-expert straggler |
| Prefill (4,096 tokens/rank, $\bar{m} = 128$) | Max/Mean = $2.4\times$ | $>88\%$ FP8 TOPS + balanced ranks [3] | Saturates Tensor Cores evenly across all 16 GPUs |

### Crossover When Redundant Expert Weight HBM Crowds Out KV Cache

Adding $r_{\text{red}}$ redundant expert slots per rank consumes $\Delta S_{\text{HBM}} = r_{\text{red}} \cdot S_{\text{expert}} \cdot N_{\text{MoE\_layers}}$ (for example 2 slots at 68 MiB across 58 layers equals 7.7 GiB per GPU). On tight-HBM nodes running 64K-context batches where surrendering 7.7 GiB of KV cache drops maximum concurrency by 25%, cap $r_{\text{red}} = 1$ or run pure LPT permutation repacking (`redundant_per_rank = 0`, costing zero extra HBM bytes) first to separate co-habiting hot experts across distinct GPUs.

## Pitfalls and Troubleshooting

### Synchronizing `expert_token_counts.cpu()` Inside the Forward Pass

Calling `.cpu()` or `torch.nonzero()` on token-to-expert histograms during forward execution breaks CUDA Graph capture and stalls the GPU stream for 50 to 150 microseconds per MoE layer (3 to 9 ms per step across 58 layers). Pass device `masked_m` counts directly to the masked Grouped GEMM kernel [3, 5] and read the accumulated `eplb_histogram` asynchronously once every few thousand steps.

### Router Score Tie-Breaking Drift Between BF16 and IEEE FP32

Computing sigmoid or softmax router gating scores in BF16 (7 mantissa bits) causes tie shifts across different batch padding sizes, flipping top-8 expert selection. Cast the compact `[N_tokens, 256]` router projection output immediately to `float32` before sigmoid/softmax, group scoring, and top-$k$ selection (costing under 15 microseconds).

### Splitting Single-Token Weights Across Replicas Instead of Routing Whole Tokens

When token $x$ selects logical expert $e$ holding $r_e = 3$ physical replicas, never send $x$ to all 3 replicas with weight $w_e / 3$ (which triples AllToAll communication bytes and GEMM compute). Route each individual token $x$ to a single replica `reps[token_global_idx % r_e]` carrying its full weight $w_e$ [2].

### Reopening Hierarchical Node-First `EPLB` on Multi-Node Clusters

When EP16 or EP32 spans 2 to 4 physical nodes connected by 400 Gbps RDMA (an order of magnitude slower than intra-node NVLink), flat LPT packing across all 32 GPUs sends over 75% of tokens across inter-node RDMA links. Enable `EPLB`'s hierarchical node-first packing [2] so hot experts retain local replicas inside every node.

## Related Work

GShard and Switch Transformer relied on lossy capacity-factor token dropping; Gale et al. [4] eliminated token dropping via block-sparse matrix multiplication in MegaBlocks; and DeepSeek-V3 [1, 2, 3] combined fine-grained FP8 grouped GEMMs with online `EPLB` replication during inference.

Within `knowledge/inference/`, overlap EP AllToAll dispatch and combine behind shared-expert compute using [shape-routed-collectives-and-moe-dispatch-overlap](../parallelism-communication/shape-routed-collectives-and-moe-dispatch-overlap.md), quantize expert weights cleanly with [outlier-rotation-and-hessian-aware-block-quantization](../quantization/outlier-rotation-and-hessian-aware-block-quantization.md), and bound speculative width $W$ to avoid MoE unique-expert amplification in [expected-speedup-adaptive-draft-trees-and-fused-rejection](../speculative-decoding/expected-speedup-adaptive-draft-trees-and-fused-rejection.md).

## References

- [1] DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024), Sections 2.1.2 and 3.2.2 redundant expert deployment. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- [2] DeepSeek-AI Expert Parallelism Load Balancer (`rebalance_experts` global and hierarchical LPT packing). [deepseek-ai/EPLB@d52c72d5 (eplb.py)](https://github.com/deepseek-ai/EPLB/blob/d52c72d5/eplb.py)
- [3] DeepSeek-AI Contiguous and Masked FP8 Grouped GEMM Kernels. [deepseek-ai/DeepGEMM@09e7d8e7 (sm90_fp8_gemm_1d2d.cuh)](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)
- [4] Trevor Gale, Deepak Narayanan, Cliff Young, and Matei Zaharia, "MegaBlocks: Efficient Sparse Training with Mixture-of-Experts," Proceedings of MLSys (2023). [arXiv:2211.15841](https://arxiv.org/abs/2211.15841)
- [5] SGLang Fused Triton MoE Grouped GEMM Kernels (`fused_moe_kernel`). [sgl-project/sglang@75fada63 (fused_moe_triton_kernels.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py)
