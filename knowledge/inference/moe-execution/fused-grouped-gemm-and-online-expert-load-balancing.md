<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Tile-Aligned Grouped GEMMs, Roofline-Gated Expert Load Balancing, and BF16-Parity Fused Quantization Optimize MoE Serving

Routing sparse Mixture-of-Experts (MoE) tokens onto static placements suffers from Tensor-Core tile-padding waste at low token density and hot-expert straggler stalls at high concurrency, while replicating experts indiscriminately in the weight-bandwidth-bound regime or skipping intermediate BF16 rounding in fused dynamic quantization degrades decode throughput and long-chain greedy accuracy. Combining density-switched Grouped GEMMs, Roofline-gated Expert Parallelism Load Balancing (`EPLB`), loop-hoisted router gating, and BF16-parity fused SwiGLU dynamic quantization maximizes MoE efficiency without numerical drift.

## Background and Motivation

Modern frontier models such as DeepSeek-V3 [1], Qwen3-235B-A22B, GLM-5, and MiMo route each token to top-$k$ ($k = 8$) out of $E = 128$ to 288 fine-grained routed experts distributed across $R$ Expert-Parallel (EP) GPUs ($E_{\text{local}} = E / R$ experts per rank). Four coupled physical bottlenecks govern MoE efficiency and accuracy:

- Small-M tile padding inflation: when $M = 48$ tokens on a rank fan out across 18 to 32 local experts, many active experts receive 1 to 7 tokens, so padding every active expert to $B_M = 128$ rows wastes over 80% of matrix cycles [3, 5].
- High-batch skew vs low-batch weight tax: hot experts stall AllToAll barriers at $\bar{m} \ge 32$ [1, 2], whereas at $\bar{m} \in [1, 12] \ll M_{\text{ridge}}$ masked GEMMs skip empty experts and replication forces extra weight HBM reads.
- Greedy chain drift from approximate quant: skipping intermediate `bfloat16` truncation or zero-row scale floors passes mean teacher-forced KL checks below 0.024 yet causes 1-LSB flips that truncate long greedy chains [6].
- Redundant router wavefront reductions: accumulating unbiased activation sums inside all $K = 8$ sequential top-$k$ iterations executes $3K + 1 = 25$ full-width wavefront reductions per token instead of $2K + 1 = 17$.

## Applicability

Pair density-switched Grouped GEMMs [3, 5], Roofline-gated `EPLB` replication [1, 2], loop-hoisted router gating, and BF16-parity fused dynamic quantization across multi-GPU EP deployments ($R \ge 4$):

```text
Token-to-expert counts c[0..E-1] & per-expert density m_bar
  --> 1. Kernel dispatch: m_bar < 16 -> device-masked small-M MoE kernel (skips m_e == 0)
                          m_bar >= 32 -> contiguous M-aligned Grouped GEMM (DeepGEMM)
  --> 2. Roofline-gated EPLB: enable redundant slots N_red > 0 only when straggler compute
                              savings exceed added unique-weight HBM reads (m_bar >= m_breakeven)
  --> 3. Router & activation: hoist score gather outside K-loop (2K+1 reductions); apply explicit
                              bf16 rounding + 1e-10 zero-row clamp in fused SwiGLU INT8 quant
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: ragged tile-padding math, whole-token round-robin across `EPLB` replicas [1, 2], low-batch weight-bandwidth amplification below $M_{\text{ridge}}$, $2K + 1$ loop-hoisted router reductions, and $\Pi_{\text{bf16}}$ intermediate rounding in fused quantization hold across CUDA, ROCm, and MACA as well as SGLang, vLLM, and TensorRT-LLM.
- Tier 2 recalibrated parameters: probe the Grouped-GEMM Roofline ridge row count $M_{\text{ridge}} = \frac{1}{2} I_{\text{ridge}} \, b_{\text{weight}}$ with hardware ridge intensity $I_{\text{ridge}} = \pi_{\text{peak}} / \beta_{\text{HBM}}$ and weight byte width $b_{\text{weight}}$ (around 120 to 160 rows on W8A8/FP8 GPUs), compute-unit count $N_{\text{CU}}$ for the $M \ge 2 N_{\text{CU}}$ dual-row router crossover, and warp or wavefront width $W_{\text{lane}} \in \{32, 64\}$.
- Tier 3 library specifics: keep FP32 router comparisons instead of 64-bit integer `tl.max` keys on 64-lane SIMT compilers, stay within 256-to-288 single-warp RDMA dispatch template limits, and verify `max_int8_diff == 0` on padded zero rows [6].

## Principles and Analysis

### Ragged Grouped GEMM Tile Padding and Roofline Gate for `EPLB` Replication

Suppose $E_{\text{local}}$ experts on rank $r$ receive token counts $m_1, \dots, m_{E_{\text{local}}} \ge 0$ with $M_{\text{tot}} = \sum_{e=1}^{E_{\text{local}}} m_e$. Padding each active expert ($m_e > 0$) to hardware tile multiple $B_M$ executes [3, 4]:

$$
M_{\text{padded}}(B_M) = \sum_{e : m_e > 0} B_M \left\lceil \frac{m_e}{B_M} \right\rceil
$$

Given sliding-window activation counts $c_0, \dots, c_{E-1}$ and $S_{\text{phys}} = E + N_{\text{red}}$ physical slots across $R$ ranks, DeepSeek `EPLB` [1, 2] allocates replica counts $r_e \ge 1$ by greedy max-quotient selection $e^\star = \arg\max_e (c_e / r_e)$ and packs replicas via capacity-constrained Longest-Processing-Time (LPT) assignment.

Whether $N_{\text{red}} > 0$ accelerates or slows execution depends on per-expert density $\bar{m}$ relative to the hardware ridge point $M_{\text{ridge}} = \frac{1}{2} I_{\text{ridge}} \, b_{\text{weight}}$. Let $S_{\text{expert}} \approx 3 \, d \, d_{\text{ff}} \, b_{\text{weight}}$ denote one SwiGLU expert's total weight byte footprint across its gate, up, and down projections, $\beta_{\text{HBM}}$ denote effective HBM bandwidth, and $U_r(N_{\text{red}}) = |\{s \in \text{slots}(r) : m_s > 0\}|$ denote unique non-empty physical expert slots on rank $r$ in a single step:

$$
T_{\text{MoE}}^{\text{step}}(N_{\text{red}}) \approx \max_{0 \le r < R} \left( \frac{U_r(N_{\text{red}}) \, S_{\text{expert}}}{\beta_{\text{HBM}}} + \frac{6 \, d \, d_{\text{ff}} \sum_{s \in \text{slots}(r)} M_{\text{padded}}(m_s, B_M)}{\pi_{\text{peak}}} \right)
$$

Here $d$ and $d_{\text{ff}}$ are hidden and intermediate dimensions, $6 \, d \, d_{\text{ff}}$ counts the FLOPs per padded token row across the three SwiGLU projections, and $\pi_{\text{peak}}$ is Tensor-Core throughput. In high-density prefill or large-batch decode ($\bar{m} \ge 32$), almost all $E / R$ local experts are already non-empty ($U_r(0) \approx E / R$) and the compute term dominates, so `EPLB` collapses straggler skew $\max_r L_r / \bar{L}$ from above 3.0x to below 1.15x [2].

In low-batch speculative decode ($B_{\text{rank}} \le 8, s_q = 6 \implies M = 48, \bar{m} \approx 2.5 \ll M_{\text{ridge}}$), splitting a hot expert with 6 tokens across 3 replicas leaves 2 tokens on the primary rank (saving zero weight reads there) while flipping 2 remote replica slots from 0 to 2 tokens. Across 42 layers, $\max_r U_r$ rises from 17..18 to 20..22 unique weight slabs per GPU, adding 1.4 to 1.6 ms of exposed HBM weight reads per cycle. Gate physical replication ($N_{\text{red}} > 0$) on live density exceeding the Roofline breakeven, and use zero-HBM pure LPT permutation (`redundant_experts_per_rank = 0`) below breakeven.

### Bit-Exact BF16-Parity Fused SwiGLU Quantization and $2K+1$ Loop-Hoisted Router Gating

In the reference two-kernel W8A8 MoE activation pipeline, clamped SwiGLU applies upper clamp $L = 10.0$ on gate $g \in \mathbb{R}^{d_{\text{ff}}}$ and symmetric $[-L, L]$ clamp on up-projection $u \in \mathbb{R}^{d_{\text{ff}}}$, materializing an intermediate `bfloat16` tensor before dynamic per-token INT8 quantization. Skipping that intermediate `bfloat16` rounding inside a single-pass FP32 fused kernel perturbs values by up to $2^{-8}$ relative error; whenever $a_j \cdot 127 / \max_r |a_r|$ sits within $2^{-8}$ of a half-integer $m + 0.5$, rounding flips the INT8 output by $\pm 1$ LSB, while an all-zero padded CUDA Graph row ($\max_r |a_r| = 0$) produces $0 / 0 = \mathrm{NaN}$ if unguarded [6].

Applying explicit in-register `bfloat16` rounding projection $\Pi_{\text{bf16}}$ and a $10^{-10}$ row-maximum floor inside the fused kernel achieves `max_int8_diff == 0` across every regular, outlier-clamped, and zero-padded row while eliminating the intermediate HBM round-trip:

$$
a_j = \Pi_{\text{bf16}}\!\left(\frac{\min(g_j, L)}{1 + \exp(-\min(g_j, L))} \cdot \mathrm{clip}(u_j, -L, L)\right), \qquad s = \frac{\max\!\left(\max_{1 \le r \le d_{\text{ff}}} |a_r|,\; 10^{-10}\right)}{127}
$$

$$
q_j = \mathrm{round}_{\text{even}}\!\left(\frac{a_j}{s}\right) \in [-127, 127]
$$

Similarly, in biased sigmoid or softmax top-$k$ router gating ($E \le 512$), keep score comparisons in IEEE FP32 and hoist unbiased score extraction outside the $K$-iteration argmax loop. Select the $K$ winning expert indices using $2K$ reductions for max value and argmax mask, gather the $K$ raw winning scores once from registers, and run 1 final normalization sum. This layout executes $2K + 1$ wavefront reductions per row instead of $3K + 1$ and switches to a 2-row shared-bias CTA once $M \ge 2 N_{\text{CU}}$.

## Method and Implementation

Upstream module coordinates are documented in [code_refs.md](./fused-grouped-gemm-and-online-expert-load-balancing/code_refs.md). The companion directory provides the Grouped-GEMM tile-efficiency model, Roofline-gated `EPLB` balancer, and bit-exact BF16-parity fused SwiGLU INT8 quantizer in [moe_eplb.py](./fused-grouped-gemm-and-online-expert-load-balancing/moe_eplb.py) alongside its sub-second falsification probe in [verify_probe.py](./fused-grouped-gemm-and-online-expert-load-balancing/verify_probe.py):

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class EplbPlacementPlan:
    """Physical expert-replica placement across `num_ranks` GPUs and load-imbalance metrics."""

    replica_counts: tuple[int, ...]
    rank_to_logical_experts: tuple[tuple[int, ...], ...]
    static_max_over_mean: float = 1.0
    balanced_max_over_mean: float = 1.0
    straggler_speedup: float = 1.0


def quantize_swiglu_bf16_parity_int8(
    gate_fp32: np.ndarray,
    up_fp32: np.ndarray,
    *,
    clamp_limit: float = 10.0,
    simulate_skip_bf16_round: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fused clamped SwiGLU + dynamic per-token INT8 quant with 0-ULP two-step BF16 parity."""
    g_c = np.minimum(gate_fp32.astype(np.float32), np.float32(clamp_limit))
    u_c = np.clip(up_fp32.astype(np.float32), np.float32(-clamp_limit), np.float32(clamp_limit))
    act = (g_c / (np.float32(1.0) + np.exp(-g_c))) * u_c
    if not simulate_skip_bf16_round:
        u32 = act.view(np.uint32)
        bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        act = (((u32 + bias) >> np.uint32(16)) << np.uint32(16)).view(np.float32)
    row_amax = np.maximum(np.max(np.abs(act), axis=-1, keepdims=True), np.float32(1e-10))
    q_int8 = np.clip(np.rint(act * (np.float32(127.0) / row_amax)), -127, 127).astype(np.int8)
    return q_int8, (row_amax / np.float32(127.0)).squeeze(-1)


def evaluate_eplb_roofline_step_us(
    step_selected_experts: np.ndarray,
    plan: EplbPlacementPlan,
    *,
    expert_weight_mib: float = 25.0,
    hbm_bw_gbps: float = 1450.0,
    ridge_tokens_per_expert: float = 140.0,
) -> tuple[float, float]:
    """Return `(static_step_us, replicated_step_us)` via whole-token round-robin across replicas."""
    num_ranks, num_experts = len(plan.rank_to_logical_experts), len(plan.replica_counts)
    per_rank_static = num_experts // num_ranks
    weight_load_us = (expert_weight_mib * 1048576.0) / (hbm_bw_gbps * 1e3)
    compute_us_per_tok = weight_load_us / ridge_tokens_per_expert
    flat_choices = step_selected_experts.reshape(-1)
    logical_counts = np.bincount(flat_choices, minlength=num_experts)
    static_us = max(
        int(np.sum(logical_counts[r * per_rank_static : (r + 1) * per_rank_static] > 0))
        * weight_load_us
        + int(np.sum(logical_counts[r * per_rank_static : (r + 1) * per_rank_static]))
        * compute_us_per_tok
        for r in range(num_ranks)
    )
    locations: dict[int, list[tuple[int, int]]] = {}
    for r_idx, slots in enumerate(plan.rank_to_logical_experts):
        for s_idx, log_e in enumerate(slots):
            locations.setdefault(log_e, []).append((r_idx, s_idx))
    rep_slot_counts = [[0] * len(plan.rank_to_logical_experts[r]) for r in range(num_ranks)]
    rr_cursor = [0] * num_experts
    for log_e in flat_choices:
        e_int = int(log_e)
        dst_r, dst_s = locations[e_int][rr_cursor[e_int] % len(locations[e_int])]
        rr_cursor[e_int] += 1
        rep_slot_counts[dst_r][dst_s] += 1
    rep_us = max(
        sum(1 for c in row if c > 0) * weight_load_us + sum(row) * compute_us_per_tok
        for row in rep_slot_counts
    )
    return static_us, rep_us
```

Execute the standalone probe to verify sparse $B_M = 128$ padding waste, high-density `EPLB` straggler speedup, low-density weight-bandwidth negative transfer when $\bar{m} \ll M_{\text{ridge}}$, 0-ULP BF16-parity SwiGLU INT8 quantization versus 1-LSB approximate flips and zero-row NaN guards, and $2K+1$ loop-hoisted router parity:

```bash
python3 -B knowledge/inference/moe-execution/fused-grouped-gemm-and-online-expert-load-balancing/verify_probe.py
```

Expected output confirms sub-second verification across all positive and negative regimes:

```text
MoE Grouped-GEMM, Roofline-EPLB & BF16-parity quant probe passed
```

## Experimental Setup

DeepGEMM [3] and `EPLB` [1, 2] were validated on DeepSeek-V3 production clusters (256 routed experts plus 1 shared expert), alongside fused Triton MoE kernels in SGLang [5]. Low-batch speculative decode `EPLB` negative-transfer boundaries, `BM = 64` active-block decode weight-reuse failure bounds, loop-hoisted $2K+1$ router gating, and BF16-parity fused SwiGLU dynamic INT8 quantization [6] were evaluated on a 24x MetaX C500X (64 GiB, 104 CUs, 64-lane wavefronts, 1.39 to 1.52 TB/s active weight bandwidth) MACA 1P2D cluster running SGLang. Two 8-GPU decode nodes ran TP16/EP16/DP16 serving W8A8 GLM-5.3-Flash (42 MoE layers with 288 routed experts top-8, 1 shared expert, clamp limit 10.0, and 5-step NextN speculative decoding with a 2,048-token reasoning limit) on 30-problem 5-shot GSM8K and 1,792 single-turn 3,072-input / 1,024-output requests.

## Results and Boundaries

Matching kernel tile schedules, `EPLB` replication gates, and exact intermediate quantization rounding to each physical regime eliminates padding waste, straggler stalls, and greedy chain truncation:

| MoE Regime & Mechanism ($E = 256\text{..}288, k = 8, R = 16$) | Naive or Unchecked Baseline | Calibrated Implementation | Verified Net Effect & Boundary |
| --- | --- | --- | --- |
| Sparse decode tile selection ($B_{\text{rank}} = 8, \bar{m} = 2.5$) | Contiguous $B_M = 128$ (under 6% row util) | Device-masked $B_M = 16$ MoE kernel [3, 5] | 2.1x to 3.0x faster MoE compute; skips `m_e == 0` weights |
| Wide $B_M = 64 \times B_N = 64$ Triton decode weight reuse (falsified) | Native masked $B_M = 16$ ASM GEMM (c=64 `1.60×` vs `#0`, TPOT `-39.2%`) | 20,736-block `BM=64` Triton + 259.9 MiB static quant buffer | 16.7% row occupancy + 2x activation re-reads; `flush k3_kl_max` 24.64, accept drops 4.78 to 4.72, c=64 collapses -14.8% to `1.37×` vs `#0` (TPOT `+20.3%` vs masked) |
| High-batch skewed `EPLB` ($B \ge 64$ compute-bound) | Static 1:1 EP ($\text{Max/Mean} = 3.1\times$) | `EPLB` +2 slots/GPU ($\text{Max/Mean} = 1.12\times$) [2] | +2.4x MoE throughput under domain skew |
| Low-batch decode `EPLB` ($\bar{m} \in [1, 12] \ll M_{\text{ridge}} \approx 140$) | Replicating 288 to 352 physical slots (+4/GPU) | Keep 1:1 288 logical slots (0 redundant copies) | Replication raises touched slabs from 17..18 to 20..22/GPU and regresses c=32 by -2.97% |
| Fused SwiGLU + INT8 dynamic quant across 45 FFN layers | Skip BF16 round (mean KL 0.024, `k3_kl_max` 46.7, GSM8K 28/30) | In-register $\Pi_{\text{bf16}}$ + 1e-10 zero-row floor | `max_int8_diff == 0` on all shapes, GSM8K 29/30 (96.67%) restored |
| Loop-hoisted $2K+1$ FP32 router + dual-row bias ($M \ge 2 N_{\text{CU}}$) | In-loop $3K+1$ reductions (148 shuffles/row) | Out-of-loop 8-way score gather (0.0 weight diff) | Shuffles drop -32.4% (100/row) below 208 rows and -71.6% (42/row) at $M \ge 208$ |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: enable physical expert replication ($N_{\text{red}} > 0$) only when per-expert density $\bar{m}$ approaches $M_{\text{ridge}}$ or single-rank compute skew exceeds extra sibling weight-load latency, and retain explicit `bfloat16` intermediate rounding in fused dynamic quantization.
- Tier 2 hardware recalibration: measure $M_{\text{ridge}}$ locally (around 140 rows on W8A8/FP8 104-to-132-CU GPUs), bound redundant weight memory $\Delta S_{\text{HBM}} = r_{\text{red}} S_{\text{expert}} N_{\text{MoE}}$ against KV pool headroom, and switch router CTAs to dual-row bias sharing at $M = 2 N_{\text{CU}}$.
- Tier 3 library bounds: keep physical expert counts within 256-to-288 single-warp RDMA dispatch template limits, and avoid BF16 global `atomic_add` reductions in MoE `down_proj` epilogues on large prefill buckets.

## Pitfalls and Troubleshooting

### Replacing Masked `BM=16` Decode ASM GEMMs With Wide `BM=64` Weight-Reuse Kernels

At medium speculative decode concurrency ($c = 64$, average 10.7 tokens per active local expert), widening the decode MoE tile from $B_M = 16$ to $B_M = 64$ in a custom 20,736-block Triton kernel drops active-row tile occupancy to 16.7%, doubles activation re-reads across $B_N = 64$ splits, and introduces a flushed `k3_kl_max` spike of 24.64 (warm `prefill_hit` 8.73) that pulls speculative acceptance down from 4.78 to 4.72 and crashes concurrency-64 throughput by -14.8% (`1.60×` down to `1.37×` vs `#0`, TPOT `+20.3%` slower vs native masked). In a closed-loop benchmark, that decode slowdown also shrinks prefill queue depth by Little's law and produces an illusory TTFT improvement (`0.79×` to `0.72×` vs `#0`); always verify both TPOT and throughput before accepting wide-tile decode GEMMs.

### Deploying Redundant Expert Replication in Weight-Bandwidth-Bound Low-Batch Decode

Assuming `EPLB` replication always helps whenever total cluster tokens exceed $4 R$ overlooks device-masked zero-expert skipping. When each local expert averages $\bar{m} \le 12 \ll M_{\text{ridge}}$ tokens, splitting 6 hot tokens across 3 GPUs forces all 3 GPUs to read the full expert weight matrix from HBM instead of 1 GPU, slowing decode by roughly 3%. Disable physical replication (`redundant_experts_per_rank = 0`) in low-batch bandwidth-bound decode.

### Trusting Teacher-Forced Mean KL Alone on Approximate Fused Quantization

Teacher-forced top-5 mean probability drift averages over fixed prompt tokens, diluting isolated `k3_kl_max > 45` half-integer rounding spikes below 0.025 while leaving padded zero-row division-by-zero unexercised [6]. Always test fused quantization kernels against the exact two-step BF16 reference (`max_int8_diff == 0`) on inputs containing clamp outliers, half-integer boundaries, and all-zero padded rows, followed by multi-problem long-chain greedy generation.

### Synchronizing `expert_token_counts.cpu()` or Splitting Single Tokens Across Replicas

Calling `.cpu()` or `torch.nonzero()` on expert histograms inside forward execution breaks device graph capture and stalls streams by 50 to 150 $\mu$s per layer. Pass device `masked_m` counts directly to masked Grouped GEMM [3, 5], read EPLB histograms asynchronously every few minutes, and route whole tokens round-robin (`reps[idx % r_e]`) rather than splitting one token across $r_e$ replicas [2].

## Related Work

Gale et al. [4] eliminated capacity-factor token dropping via block-sparse matrix multiplication in MegaBlocks, while DeepSeek-V3 [1, 2, 3] introduced fine-grained FP8/INT8 grouped GEMMs and online `EPLB` replication, integrated with Triton MoE and quantization kernels in SGLang [5, 6].

Within `knowledge/inference/`, overlap non-cooperative dual-stream AllToAll dispatch and combine with immediate IBGDA doorbells and $O(1)$ graph-pool reuse in [shape-routed-collectives-and-moe-dispatch-overlap](../parallelism-communication/shape-routed-collectives-and-moe-dispatch-overlap.md), enforce phase-constant symmetric RDMA `LowLatencyLayout` strides and per-rank request capacity guards in [lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds](../parallelism-communication/lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds.md), suppress static weight outliers via [outlier-rotation-and-hessian-aware-block-quantization](../quantization/outlier-rotation-and-hessian-aware-block-quantization.md), certify lossless numerics with [critical-path-roofline-and-teacher-forced-kl-verification](../measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md), and bound speculative tree width $W$ to control unique-expert fan-out in [expected-speedup-adaptive-draft-trees-and-fused-rejection](../speculative-decoding/expected-speedup-adaptive-draft-trees-and-fused-rejection.md).

## References

- [1] DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024), Sections 2.1.2 and 3.2.2 redundant expert deployment. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- [2] DeepSeek-AI Expert Parallelism Load Balancer (`rebalance_experts` global and hierarchical LPT packing). [deepseek-ai/EPLB@d52c72d5 (eplb.py)](https://github.com/deepseek-ai/EPLB/blob/d52c72d5/eplb.py)
- [3] DeepSeek-AI Contiguous and Masked FP8 Grouped GEMM Kernels. [deepseek-ai/DeepGEMM@09e7d8e7 (sm90_fp8_gemm_1d2d.cuh)](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)
- [4] Trevor Gale, Deepak Narayanan, Cliff Young, and Matei Zaharia, "MegaBlocks: Efficient Sparse Training with Mixture-of-Experts," Proceedings of MLSys (2023). [arXiv:2211.15841](https://arxiv.org/abs/2211.15841)
- [5] SGLang Fused Triton MoE Grouped GEMM and Biased Top-K Router Kernels (`fused_moe_kernel`, `moe_fused_gate`). [sgl-project/sglang@75fada63 (fused_moe_triton_kernels.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py)
- [6] Dynamic Per-Token INT8 Activation Quantization and Clamped SwiGLU Fused Kernel Reference (`int8_kernel.py` and `int8_quant_kernels.cu`). [sgl-project/sglang@75fada63 (python/sglang/kernels/ops/quantization/int8_kernel.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/kernels/ops/quantization/int8_kernel.py); [MetaX-MACA/mcoplib@39511c53 (op/sglang/csrc/quantization/int8_quant_kernels.cu)](https://github.com/MetaX-MACA/mcoplib/blob/39511c53/op/sglang/csrc/quantization/int8_quant_kernels.cu)
