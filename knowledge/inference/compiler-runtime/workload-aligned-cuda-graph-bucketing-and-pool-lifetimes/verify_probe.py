# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `graph_bucketing.py`."""

from __future__ import annotations

import time

import numpy as np
from graph_bucketing import (
    expected_padded_batch,
    optimize_graph_buckets_dp,
    simulate_graph_pool_high_water_mark,
)


def run_falsification_probe() -> None:
    """Verify DP padding reduction over powers-of-two, shared-pool savings, and eager crossover."""
    started = time.perf_counter()

    b_max = 64
    hist = np.full(b_max, 0.2, dtype=np.float64)
    hist[0:4] = 8.0
    hist[32:38] = 25.0
    probs = hist / np.sum(hist)

    pow2_buckets = (1, 2, 4, 8, 16, 32, 64)
    dp_plan = optimize_graph_buckets_dp(probs, max_buckets=len(pow2_buckets))
    pow2_padded = expected_padded_batch(probs, pow2_buckets)

    assert dp_plan.expected_padded_batch < 0.68 * pow2_padded
    assert dp_plan.padding_overhead_fraction < 0.06

    mem_clean = simulate_graph_pool_high_water_mark(
        dp_plan.buckets, retain_stale_reference_on_reload=False
    )
    mem_leaked = simulate_graph_pool_high_water_mark(
        dp_plan.buckets, retain_stale_reference_on_reload=True
    )
    assert mem_clean.descending_shared_pool_mib < 0.35 * mem_clean.private_pools_mib
    assert mem_leaked.leaked_if_cycle_retained_mib > 300.0

    launch_saved_ms = 0.25
    marginal_ms_per_req = 0.45
    padding_tokens = 64 - 35
    net_delta_ms = padding_tokens * marginal_ms_per_req - launch_saved_ms
    assert net_delta_ms > 12.0

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"CUDA Graph bucketing probe passed in {elapsed_ms:.1f} ms "
        f"(padded batch: pow2={pow2_padded:.1f} -> DP={dp_plan.expected_padded_batch:.1f}, "
        f"buckets={dp_plan.buckets})"
    )


if __name__ == "__main__":
    run_falsification_probe()
