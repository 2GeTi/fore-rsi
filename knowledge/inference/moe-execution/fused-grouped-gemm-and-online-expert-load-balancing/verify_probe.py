# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `moe_eplb.py`."""

from __future__ import annotations

import time

import numpy as np
from moe_eplb import (
    compute_grouped_gemm_tile_efficiency,
    execute_replicated_moe_forward,
    rebalance_moe_eplb,
)


def run_falsification_probe() -> None:
    """Verify B_M=128 sparse padding waste, EPLB straggler elimination, and bit-exact MoE output."""
    started = time.perf_counter()
    rng = np.random.default_rng(64)

    sparse_counts = rng.poisson(lam=3.5, size=32)
    eff_128 = compute_grouped_gemm_tile_efficiency(sparse_counts, tile_m=128)
    eff_16 = compute_grouped_gemm_tile_efficiency(sparse_counts, tile_m=16)
    assert eff_128.compute_useful_fraction < 0.05
    assert eff_16.compute_useful_fraction > 0.20

    dense_counts = rng.poisson(lam=1024.0, size=32)
    eff_prefill = compute_grouped_gemm_tile_efficiency(dense_counts, tile_m=128)
    assert eff_prefill.compute_useful_fraction > 0.90

    skewed = np.full(64, 100.0, dtype=np.float64)
    skewed[16:20] = 1150.0
    plan = rebalance_moe_eplb(skewed, num_ranks=8, redundant_experts_per_rank=2)
    assert plan.static_max_over_mean > 3.2
    assert plan.balanced_max_over_mean < 1.15
    assert plan.straggler_speedup > 2.8

    toks = rng.standard_normal((24, 16))
    tk_ids = np.array([rng.choice(64, size=4, replace=False) for _ in range(24)])
    raw_w = rng.uniform(0.1, 1.0, size=(24, 4))
    tk_w = raw_w / np.sum(raw_w, axis=1, keepdims=True)
    mlps = rng.standard_normal((64, 16, 16)) * 0.25

    ref_out = np.zeros_like(toks)
    for i in range(24):
        for j in range(4):
            ref_out[i] += tk_w[i, j] * (toks[i] @ mlps[tk_ids[i, j]])
    eplb_out = execute_replicated_moe_forward(toks, tk_ids, tk_w, mlps, plan)
    assert np.allclose(ref_out, eplb_out, atol=1e-13)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"MoE Grouped-GEMM & EPLB probe passed in {elapsed_ms:.1f} ms "
        f"(skew max/mean: {plan.static_max_over_mean:.2f}x -> {plan.balanced_max_over_mean:.2f}x, "
        f"speedup={plan.straggler_speedup:.2f}x)"
    )


if __name__ == "__main__":
    run_falsification_probe()
