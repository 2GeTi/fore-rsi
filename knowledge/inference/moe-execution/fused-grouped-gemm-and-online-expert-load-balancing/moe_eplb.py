# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Grouped-GEMM M-tile router, Roofline-gated EPLB balancer, and BF16-parity SwiGLU INT8 quantizer.

Execution flow:
    Expert token counts c[0..E-1]
      --> compute_grouped_gemm_tile_efficiency (masked B_M=16 decode vs contiguous B_M=128 prefill)
      --> rebalance_moe_eplb + evaluate_eplb_roofline_step_us (straggler win vs low-batch weight tax)
      --> quantize_swiglu_bf16_parity_int8 & loop_hoisted_biased_topk (0-ULP quant & 2K+1 router)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "EplbPlacementPlan",
    "EplbRooflineComparison",
    "GroupedGemmEfficiency",
    "compute_grouped_gemm_tile_efficiency",
    "evaluate_eplb_roofline_step_us",
    "execute_replicated_moe_forward",
    "loop_hoisted_biased_topk",
    "quantize_swiglu_bf16_parity_int8",
    "rebalance_moe_eplb",
]


@dataclass(frozen=True, slots=True)
class GroupedGemmEfficiency:
    """Active vs tile-padded token rows and touched-expert weight efficiency."""

    tile_m: int
    true_token_pairs: int
    padded_token_rows: int
    touched_experts: int
    compute_useful_fraction: float


@dataclass(frozen=True, slots=True)
class EplbPlacementPlan:
    """Physical expert-replica placement across `num_ranks` GPUs and load-imbalance metrics."""

    replica_counts: tuple[int, ...]
    rank_to_logical_experts: tuple[tuple[int, ...], ...]
    static_max_over_mean: float
    balanced_max_over_mean: float
    straggler_speedup: float


@dataclass(frozen=True, slots=True)
class EplbRooflineComparison:
    """Step latency and unique non-empty weight slabs read per rank with vs without replication."""

    static_max_touched_experts: int
    replicated_max_touched_experts: int
    static_step_us: float
    replicated_step_us: float
    net_speedup: float


def compute_grouped_gemm_tile_efficiency(
    expert_token_counts: np.ndarray,
    *,
    tile_m: int,
) -> GroupedGemmEfficiency:
    """Compute effective row utilization when padding each active expert (`m_e > 0`) to `tile_m`."""
    if tile_m < 1 or expert_token_counts.ndim != 1:
        raise ValueError("Require 1-D expert_token_counts and tile_m >= 1.")
    active = expert_token_counts[expert_token_counts > 0]
    true_rows = int(np.sum(active))
    if true_rows == 0:
        return GroupedGemmEfficiency(tile_m, 0, 0, 0, 1.0)
    padded_rows = int(sum(tile_m * math.ceil(int(m) / tile_m) for m in active))
    return GroupedGemmEfficiency(
        tile_m=tile_m,
        true_token_pairs=true_rows,
        padded_token_rows=padded_rows,
        touched_experts=len(active),
        compute_useful_fraction=float(true_rows) / float(padded_rows),
    )


def rebalance_moe_eplb(
    window_expert_counts: np.ndarray,
    *,
    num_ranks: int,
    redundant_experts_per_rank: int = 2,
) -> EplbPlacementPlan:
    """Replicate hot experts and pack fixed slots/rank via capacity-constrained LPT (`EPLB`)."""
    num_experts = len(window_expert_counts)
    if num_ranks < 1 or num_experts % num_ranks != 0 or redundant_experts_per_rank < 0:
        raise ValueError("num_experts must be divisible by num_ranks >= 1.")

    counts = np.maximum(0.0, window_expert_counts.astype(np.float64))
    mean_rank_load = float(np.sum(counts)) / float(num_ranks)
    if mean_rank_load <= 0.0:
        raise ValueError("Total expert activation count must exceed zero.")

    per_rank_static = num_experts // num_ranks
    static_loads = [
        float(np.sum(counts[r * per_rank_static : (r + 1) * per_rank_static]))
        for r in range(num_ranks)
    ]
    static_ratio = max(static_loads) / mean_rank_load

    replicas = [1] * num_experts
    total_extra = num_ranks * redundant_experts_per_rank
    for _ in range(total_extra):
        hot_e = max(range(num_experts), key=lambda e: counts[e] / float(replicas[e]))
        replicas[hot_e] += 1

    slots_per_rank = per_rank_static + redundant_experts_per_rank
    physical_items: list[tuple[float, int]] = []
    for log_e, rep_cnt in enumerate(replicas):
        share = float(counts[log_e]) / float(rep_cnt)
        for _ in range(rep_cnt):
            physical_items.append((share, log_e))
    physical_items.sort(key=lambda pair: pair[0], reverse=True)

    rank_loads = [0.0] * num_ranks
    rank_slots: list[list[int]] = [[] for _ in range(num_ranks)]
    for load_share, log_e in physical_items:
        eligible = [r for r in range(num_ranks) if len(rank_slots[r]) < slots_per_rank]
        target_r = min(eligible, key=lambda r: rank_loads[r])
        rank_slots[target_r].append(log_e)
        rank_loads[target_r] += load_share

    bal_ratio = max(rank_loads) / mean_rank_load
    return EplbPlacementPlan(
        replica_counts=tuple(replicas),
        rank_to_logical_experts=tuple(tuple(s) for s in rank_slots),
        static_max_over_mean=static_ratio,
        balanced_max_over_mean=bal_ratio,
        straggler_speedup=static_ratio / max(1e-12, bal_ratio),
    )


def evaluate_eplb_roofline_step_us(
    step_selected_experts: np.ndarray,
    plan: EplbPlacementPlan,
    *,
    expert_weight_mib: float = 25.0,
    hbm_bw_gbps: float = 1450.0,
    ridge_tokens_per_expert: float = 140.0,
) -> EplbRooflineComparison:
    """Evaluate single-step MoE latency combining unique touched-expert HBM loads and GEMM compute.

    Demonstrates why physical expert replication accelerates compute-bound high-batch steps yet
    regresses sparse decode steps (`m_e << M_ridge`) by multiplying non-empty expert weight reads.
    """
    num_ranks = len(plan.rank_to_logical_experts)
    num_experts = len(plan.replica_counts)
    per_rank_static = num_experts // num_ranks
    weight_load_us = (expert_weight_mib * 1048576.0) / (hbm_bw_gbps * 1e3)
    compute_us_per_tok = weight_load_us / ridge_tokens_per_expert

    flat_choices = step_selected_experts.reshape(-1)
    logical_counts = np.bincount(flat_choices, minlength=num_experts)

    static_touched: list[int] = []
    static_lat: list[float] = []
    for r in range(num_ranks):
        sub = logical_counts[r * per_rank_static : (r + 1) * per_rank_static]
        u_r = int(np.sum(sub > 0))
        tok_r = int(np.sum(sub))
        static_touched.append(u_r)
        static_lat.append(u_r * weight_load_us + tok_r * compute_us_per_tok)

    locations: dict[int, list[tuple[int, int]]] = {}
    for r_idx, slots in enumerate(plan.rank_to_logical_experts):
        for s_idx, log_e in enumerate(slots):
            locations.setdefault(log_e, []).append((r_idx, s_idx))

    rep_slot_counts = [
        [0] * len(plan.rank_to_logical_experts[r]) for r in range(num_ranks)
    ]
    rr = [0] * num_experts
    for log_e in flat_choices:
        e_int = int(log_e)
        reps = locations[e_int]
        dst_r, dst_s = reps[rr[e_int] % len(reps)]
        rr[e_int] += 1
        rep_slot_counts[dst_r][dst_s] += 1

    rep_touched = [sum(1 for c in row if c > 0) for row in rep_slot_counts]
    rep_lat = [
        rep_touched[r] * weight_load_us + sum(rep_slot_counts[r]) * compute_us_per_tok
        for r in range(num_ranks)
    ]
    s_us = max(static_lat)
    e_us = max(rep_lat)
    return EplbRooflineComparison(
        static_max_touched_experts=max(static_touched),
        replicated_max_touched_experts=max(rep_touched),
        static_step_us=s_us,
        replicated_step_us=e_us,
        net_speedup=s_us / max(1e-12, e_us),
    )


def quantize_swiglu_bf16_parity_int8(
    gate_fp32: np.ndarray,
    up_fp32: np.ndarray,
    *,
    clamp_limit: float = 10.0,
    simulate_skip_bf16_round: bool = False,
    simulate_missing_zero_guard: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fused clamped SwiGLU + dynamic INT8 quantizer matching the 2-step BF16 reference at 0 ULP."""
    g_c = np.minimum(gate_fp32.astype(np.float32), np.float32(clamp_limit))
    u_c = np.clip(up_fp32.astype(np.float32), np.float32(-clamp_limit), np.float32(clamp_limit))
    act = (g_c / (np.float32(1.0) + np.exp(-g_c))) * u_c

    if not simulate_skip_bf16_round:
        u32 = act.view(np.uint32)
        bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        act = (((u32 + bias) >> np.uint32(16)) << np.uint32(16)).view(np.float32)

    raw_amax = np.max(np.abs(act), axis=-1, keepdims=True)
    row_amax = raw_amax if simulate_missing_zero_guard else np.maximum(raw_amax, np.float32(1e-10))
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = act * (np.float32(127.0) / row_amax)
    if simulate_missing_zero_guard and np.any(~np.isfinite(scaled)):
        return np.zeros_like(act, dtype=np.int8), np.where(
            np.isfinite(scaled[:, 0]), (row_amax / np.float32(127.0)).squeeze(-1), np.nan
        )
    q_int8 = np.clip(np.rint(scaled), -127, 127).astype(np.int8)
    scales = (row_amax / np.float32(127.0)).squeeze(-1)
    return q_int8, scales


def loop_hoisted_biased_topk(
    logits_fp32: np.ndarray,
    correction_bias: np.ndarray,
    *,
    top_k: int = 8,
    num_compute_units: int = 104,
) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Select biased sigmoid `top_k` experts with `2K+1` reductions (hoisting score gather out).

    Returns `(topk_ids, normalized_weights, reductions_per_row, use_dual_row_shared_bias)`.
    """
    num_tokens, _ = logits_fp32.shape
    scores = 1.0 / (1.0 + np.exp(-logits_fp32.astype(np.float32)))
    biased = scores + correction_bias.astype(np.float32)[None, :]
    topk_ids = np.empty((num_tokens, top_k), dtype=np.int64)
    working = biased.copy()
    for step in range(top_k):
        win_idx = np.argmax(working, axis=-1)
        topk_ids[:, step] = win_idx
        working[np.arange(num_tokens), win_idx] = -np.inf

    # Single narrow gather of raw unbiased scores outside the K-step loop + 1 normalization sum
    gathered_raw = np.take_along_axis(scores, topk_ids, axis=-1)
    denom = np.maximum(np.sum(gathered_raw, axis=-1, keepdims=True), 1e-20)
    weights = (gathered_raw / denom).astype(np.float32)
    use_dual_row = num_tokens >= 2 * num_compute_units
    return topk_ids, weights, 2 * top_k + 1, use_dual_row


def execute_replicated_moe_forward(
    tokens: np.ndarray,
    topk_ids: np.ndarray,
    topk_weights: np.ndarray,
    expert_mlps: np.ndarray,
    plan: EplbPlacementPlan,
) -> np.ndarray:
    """Execute MoE forward distributing whole tokens across `plan` replicas with exact parity."""
    locations: dict[int, list[tuple[int, int]]] = {}
    for rank_idx, log_list in enumerate(plan.rank_to_logical_experts):
        for slot_idx, log_e in enumerate(log_list):
            locations.setdefault(log_e, []).append((rank_idx, slot_idx))

    out = np.zeros_like(tokens, dtype=np.float64)
    rr_counters = [0] * len(expert_mlps)
    for tok_idx in range(len(tokens)):
        x = tokens[tok_idx]
        for k_pos in range(topk_ids.shape[1]):
            log_e = int(topk_ids[tok_idx, k_pos])
            weight = float(topk_weights[tok_idx, k_pos])
            reps = locations[log_e]
            chosen_rank, chosen_slot = reps[rr_counters[log_e] % len(reps)]
            rr_counters[log_e] += 1
            phys_log_id = plan.rank_to_logical_experts[chosen_rank][chosen_slot]
            assert phys_log_id == log_e
            out[tok_idx] += weight * (x @ expert_mlps[phys_log_id])
    return out
