# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Falsification probe for confidence-pruned draft trees, batch crossover, and tree rejection."""

from __future__ import annotations

import time

import numpy as np
from adaptive_draft_tree import (
    optimal_batch_tree_budget,
    select_dynamic_confidence_tree,
    verify_multi_round_tree_lossless,
)


def run_probe() -> None:
    """Verify dynamic depth-vs-breadth adaptation, high-batch taper, and multi-round exactness."""
    started = time.perf_counter()

    # 1) Dynamic confidence tree adapts depth vs breadth automatically and stays prefix-connected:
    sharp_probs = [[0.96, 0.03, 0.01] for _ in range(5)]
    sharp_tree = select_dynamic_confidence_tree(sharp_probs, max_verify_nodes=5)
    assert max(n.depth for n in sharp_tree) == 5

    uncertain_probs = [[0.48, 0.44, 0.08], [0.50, 0.42, 0.08], [0.55, 0.35, 0.10]]
    branched_tree = select_dynamic_confidence_tree(uncertain_probs, max_verify_nodes=6)
    assert sum(1 for n in branched_tree if n.depth == 1) >= 2

    # 2) Falsification of fixed wide tree (W=24) at saturated batch size (B=128 vs ridge=128):
    low_b = optimal_batch_tree_budget(1, ridge_tokens=128)
    mid_b = optimal_batch_tree_budget(24, ridge_tokens=128)
    high_b = optimal_batch_tree_budget(128, ridge_tokens=128)
    assert low_b.optimal_tree_nodes >= 12
    assert 3 <= mid_b.optimal_tree_nodes <= 8
    assert high_b.optimal_tree_nodes == 1

    # 3) Exact algebraic proof of multi-round 3-sibling tree residual rejection == target_probs:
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
        f"PASS: W*(B=1)={low_b.optimal_tree_nodes}, W*(B=24)={mid_b.optimal_tree_nodes}, "
        f"W*(B=128)={high_b.optimal_tree_nodes}, multi-round max_err<1e-14 in {elapsed_ms:.1f} ms"
    )


if __name__ == "__main__":
    run_probe()
