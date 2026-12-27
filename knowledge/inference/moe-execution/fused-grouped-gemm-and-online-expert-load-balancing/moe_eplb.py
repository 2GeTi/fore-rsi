# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Grouped-GEMM M-tile efficiency router and DeepSeek EPLB online expert replication balancer.

Execution flow:
    Expert token counts c[0..E-1]
      --> compute_grouped_gemm_tile_efficiency (masked B_M=16 decode vs contiguous B_M=128 prefill)
      --> rebalance_moe_eplb (greedy max-quotient replication + LPT rank packing across R GPUs)
      --> execute_replicated_moe_forward (verify bit-exact MoE output parity & straggler collapse)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "EplbPlacementPlan",
    "GroupedGemmEfficiency",
    "compute_grouped_gemm_tile_efficiency",
    "execute_replicated_moe_forward",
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
