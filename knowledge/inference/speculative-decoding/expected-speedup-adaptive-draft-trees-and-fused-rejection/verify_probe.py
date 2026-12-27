# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Falsification probe for confidence draft trees, MoE expert crossover, DP lockstep, & rejection."""

from __future__ import annotations

import time

import numpy as np
from adaptive_draft_tree import (
    RankBatchSamplingFlags,
    coordinate_dp_speculative_lockstep,
    optimal_batch_tree_budget,
    select_dynamic_confidence_tree,
    verify_multi_round_tree_lossless,
)


def run_probe() -> None:
    """Verify tree connectivity, dense/MoE batch taper, DP lockstep guard, and residual exactness."""
    started = time.perf_counter()

    # 1) Dynamic confidence tree adapts depth vs breadth automatically and stays prefix-connected:
    sharp_probs = [[0.96, 0.03, 0.01] for _ in range(5)]
    sharp_tree = select_dynamic_confidence_tree(sharp_probs, max_verify_nodes=5)
    assert max(n.depth for n in sharp_tree) == 5

    uncertain_probs = [[0.48, 0.44, 0.08], [0.50, 0.42, 0.08], [0.55, 0.35, 0.10]]
    branched_tree = select_dynamic_confidence_tree(uncertain_probs, max_verify_nodes=6)
    assert sum(1 for n in branched_tree if n.depth == 1) >= 2

    # 2) Dense batch-size taper from wide tree (B=1) to narrow chain (B=24) to bypass (B=128):
    low_b = optimal_batch_tree_budget(1, ridge_tokens=128)
    mid_b = optimal_batch_tree_budget(24, ridge_tokens=128)
    high_b = optimal_batch_tree_budget(128, ridge_tokens=128)
    assert low_b.optimal_tree_nodes >= 12
    assert 3 <= mid_b.optimal_tree_nodes <= 8
    assert high_b.optimal_tree_nodes == 1

    # 3) Counterexample: on a 256-expert top-8 sparse MoE at B=8, wide W=24 floods >255 unique
    # experts per layer; MoE-aware budgeting narrows W*(B=8) down to a short chain <= 8:
    moe_b8 = optimal_batch_tree_budget(
        8,
        ridge_tokens=128,
        base_weight_read_ms=1.5,
        moe_full_expert_read_ms=12.0,
        num_experts=256,
        top_k_experts=8,
    )
    moe_wide_24 = optimal_batch_tree_budget(
        8,
        ridge_tokens=128,
        base_weight_read_ms=1.5,
        moe_full_expert_read_ms=12.0,
        num_experts=256,
        top_k_experts=8,
        candidate_widths=(24,),
    )
    assert 3 <= moe_b8.optimal_tree_nodes <= 8
    assert moe_wide_24.expected_unique_experts > 254.0
    assert moe_b8.system_tokens_per_s > moe_wide_24.system_tokens_per_s * 1.15

    # 4) Counterexample: mixed greedy and non-greedy/grammar DP ranks split AllToAll collectives
    # under unilateral mode selection, whereas cluster lockstep voting preserves 0 call mismatch:
    mixed_ranks = [
        RankBatchSamplingFlags(all_greedy=True),
        RankBatchSamplingFlags(all_greedy=False, has_penalties=True),
        RankBatchSamplingFlags(all_greedy=True),
    ]
    dp_audit = coordinate_dp_speculative_lockstep(mixed_ranks, num_moe_layers=47)
    assert dp_audit.unilateral_causes_collective_split
    assert not dp_audit.lockstep_use_greedy_fast_path
    assert dp_audit.lockstep_collective_call_mismatch == 0

    # 5) Exact algebraic proof of multi-round 3-sibling tree residual rejection == target_probs:
    rng = np.random.default_rng(88)
    p_tgt = rng.dirichlet(np.ones(10))
    q_sib1 = rng.dirichlet(np.full(10, 0.7))
    q_sib2 = rng.dirichlet(np.full(10, 1.3))
    q_sib3 = rng.dirichlet(np.full(10, 0.9))
    marginal = verify_multi_round_tree_lossless(p_tgt, (q_sib1, q_sib2, q_sib3))
    assert np.allclose(marginal, p_tgt, atol=1e-14)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 15_000.0
    print(
        f"PASS: Dense W*(1,24,128)=({low_b.optimal_tree_nodes},{mid_b.optimal_tree_nodes},"
        f"{high_b.optimal_tree_nodes}), MoE W*(B=8)={moe_b8.optimal_tree_nodes}, "
        f"DP lockstep mismatch={dp_audit.lockstep_collective_call_mismatch}, "
        f"multi-round max_err<1e-14 in {elapsed_ms:.1f} ms"
    )


if __name__ == "__main__":
    run_probe()
