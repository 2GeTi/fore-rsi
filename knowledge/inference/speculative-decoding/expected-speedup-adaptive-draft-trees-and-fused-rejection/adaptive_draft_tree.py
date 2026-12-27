# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Dynamic confidence draft-tree pruning, MoE-aware width budgeting, DP lockstep, and tree rejection.

Pipeline flow:
    DP rank batch flags     --> coordinate_dp_speculative_lockstep (blocks AllToAll split deadlocks)
    Draft logits along beam --> select_dynamic_confidence_tree (connected top-W subtree)
    Batch B + ridge + MoE   --> optimal_batch_tree_budget (tapers W on GEMM ridge & MoE expert touch)
    Sibling drafts q_1..q_m --> verify_multi_round_tree_lossless (exact marginal == p_target)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "BatchSpeculativeBudget",
    "DpLockstepAudit",
    "RankBatchSamplingFlags",
    "TreeNode",
    "coordinate_dp_speculative_lockstep",
    "optimal_batch_tree_budget",
    "select_dynamic_confidence_tree",
    "verify_multi_round_tree_lossless",
]


@dataclass(frozen=True, slots=True)
class TreeNode:
    """Candidate draft token node inside a prefix-closed speculative verification tree."""

    node_id: int
    parent_id: int
    depth: int
    token_id: int
    step_prob: float
    cumulative_confidence: float


@dataclass(frozen=True, slots=True)
class BatchSpeculativeBudget:
    """Concurrency-adapted speculative tree node budget and predicted system throughput."""

    batch_size: int
    optimal_tree_nodes: int
    expected_accepted_tokens: float
    expected_unique_experts: float
    step_latency_ms: float
    system_tokens_per_s: float


@dataclass(frozen=True, slots=True)
class RankBatchSamplingFlags:
    """Per-DP-rank sampling contract flags governing greedy-only fast-path eligibility."""

    all_greedy: bool
    has_logprobs: bool = False
    has_penalties: bool = False
    has_grammar: bool = False


@dataclass(frozen=True, slots=True)
class DpLockstepAudit:
    """Cluster-wide speculative mode decision vs unilateral per-rank collective split risk."""

    unilateral_causes_collective_split: bool
    lockstep_use_greedy_fast_path: bool
    lockstep_collective_call_mismatch: int


def coordinate_dp_speculative_lockstep(
    rank_flags: Sequence[RankBatchSamplingFlags],
    *,
    num_moe_layers: int = 47,
) -> DpLockstepAudit:
    """Coordinate greedy speculative fast-path vs general rejection across lockstep DP+EP ranks.

    If each DP rank decides unilaterally whether to run a greedy-only speculative fast path vs
    general stochastic/1-token fallback, differing collective call counts across `num_moe_layers`
    deadlock shared MoE AllToAll groups. All-reducing eligibility (`all(...)`) guarantees lockstep.
    """
    if not rank_flags:
        raise ValueError("rank_flags must be non-empty.")
    local_eligible = [
        (rf.all_greedy and not rf.has_logprobs and not rf.has_penalties and not rf.has_grammar)
        for rf in rank_flags
    ]
    unilateral_split = len(set(local_eligible)) > 1
    cluster_greedy_fast = all(local_eligible)
    # Every rank executes the exact same collective count when gated on `cluster_greedy_fast`:
    calls_per_rank = [num_moe_layers * (2 if cluster_greedy_fast else 1) for _ in rank_flags]
    mismatch = max(calls_per_rank) - min(calls_per_rank)
    return DpLockstepAudit(
        unilateral_causes_collective_split=unilateral_split,
        lockstep_use_greedy_fast_path=cluster_greedy_fast,
        lockstep_collective_call_mismatch=mismatch,
    )


def select_dynamic_confidence_tree(
    layer_branch_probs: Sequence[Sequence[float]],
    *,
    max_verify_nodes: int,
) -> tuple[TreeNode, ...]:
    """Expand draft tree across `layer_branch_probs` and keep global top-`max_verify_nodes` nodes.

    Guarantees prefix-tree connectivity because `0 < step_prob <= 1` implies every parent's
    cumulative confidence is at least as large as all of its descendants' cumulative confidences.
    """
    if max_verify_nodes < 1:
        raise ValueError("max_verify_nodes must be >= 1.")

    candidates: list[TreeNode] = []
    frontier: list[tuple[int, float]] = [(0, 1.0)]
    next_id = 1

    for depth, probs_at_depth in enumerate(layer_branch_probs, start=1):
        new_frontier: list[tuple[int, float]] = []
        for parent_id, parent_cum in sorted(frontier, key=lambda x: x[1], reverse=True)[:4]:
            for rank_idx, step_p in enumerate(probs_at_depth):
                if step_p <= 0.0:
                    continue
                cum_p = parent_cum * float(step_p)
                node = TreeNode(
                    node_id=next_id,
                    parent_id=parent_id,
                    depth=depth,
                    token_id=rank_idx,
                    step_prob=float(step_p),
                    cumulative_confidence=cum_p,
                )
                candidates.append(node)
                new_frontier.append((next_id, cum_p))
                next_id += 1
        frontier = new_frontier

    ranked = sorted(
        candidates,
        key=lambda n: (n.cumulative_confidence, -n.depth, -n.node_id),
        reverse=True,
    )
    chosen = ranked[:max_verify_nodes]
    chosen_ids = {0, *(n.node_id for n in chosen)}
    for node in chosen:
        if node.parent_id not in chosen_ids:
            raise RuntimeError("Disconnected draft subtree; step probabilities exceeded 1.0.")
    return tuple(sorted(chosen, key=lambda n: n.node_id))


def optimal_batch_tree_budget(
    batch_size: int,
    *,
    ridge_tokens: int = 128,
    base_weight_read_ms: float = 5.0,
    moe_full_expert_read_ms: float = 0.0,
    num_experts: int = 256,
    top_k_experts: int = 8,
    kv_per_seq_ms: float = 0.015,
    draft_overhead_per_node_ms: float = 0.09,
    candidate_widths: Sequence[int] = (1, 3, 5, 8, 12, 16, 24),
) -> BatchSpeculativeBudget:
    """Choose verification node count `W` maximizing system tok/s across dense or sparse-MoE models."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    best: BatchSpeculativeBudget | None = None
    for width in candidate_widths:
        total_verify_tokens = float(batch_size * width)
        compute_scale = max(1.0, total_verify_tokens / float(ridge_tokens))
        unique_experts = 0.0
        moe_ms = 0.0
        if moe_full_expert_read_ms > 0.0:
            touch_frac = (
                1.0 - (1.0 - float(top_k_experts) / float(num_experts)) ** total_verify_tokens
            )
            unique_experts = float(num_experts) * touch_frac
            moe_comp_scale = (total_verify_tokens * float(top_k_experts)) / (
                float(num_experts) * float(ridge_tokens)
            )
            alltoall_ms = 0.045 * total_verify_tokens
            moe_ms = moe_full_expert_read_ms * max(touch_frac, moe_comp_scale) + alltoall_ms

        if width == 1:
            exp_tokens = 1.0
            draft_ms = 0.0
        else:
            exp_tokens = 1.0 + 3.6 * (1.0 - float(np.exp(-0.22 * float(width - 1))))
            draft_ms = (0.35 + draft_overhead_per_node_ms * float(width)) * compute_scale

        verify_ms = base_weight_read_ms * compute_scale + moe_ms + float(batch_size) * kv_per_seq_ms
        step_ms = verify_ms + draft_ms
        sys_tps = (float(batch_size) * exp_tokens / step_ms) * 1e3

        cand = BatchSpeculativeBudget(
            batch_size=batch_size,
            optimal_tree_nodes=width,
            expected_accepted_tokens=exp_tokens,
            expected_unique_experts=unique_experts,
            step_latency_ms=step_ms,
            system_tokens_per_s=sys_tps,
        )
        if best is None or cand.system_tokens_per_s > best.system_tokens_per_s:
            best = cand

    if best is None:
        raise ValueError("candidate_widths must be non-empty.")
    return best


def verify_multi_round_tree_lossless(
    target_probs: np.ndarray,
    sibling_draft_dists: Sequence[np.ndarray],
) -> np.ndarray:
    """Compute exact marginal law across `m` sequential sibling draft distributions `q_1..q_m`."""
    p_residual = target_probs.astype(np.float64).copy()
    remaining_prob = 1.0
    total_marginal = np.zeros_like(p_residual)

    for q_dist in sibling_draft_dists:
        if remaining_prob <= 1e-15:
            break
        accepted_slice = np.minimum(p_residual, q_dist)
        acc_mass = float(np.sum(accepted_slice))
        total_marginal += remaining_prob * accepted_slice
        reject_prob = 1.0 - acc_mass
        remaining_prob *= reject_prob
        if reject_prob > 1e-15:
            diff = np.maximum(0.0, p_residual - q_dist)
            p_residual = diff / float(np.sum(diff))

    if remaining_prob > 1e-15:
        total_marginal += remaining_prob * p_residual
    return total_marginal
