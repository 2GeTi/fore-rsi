# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Optimal dynamic-programming CUDA Graph bucketing, shared-pool lifetimes, and glue precapture.

Optimization flow:
    batch histogram p(1..B_max) + bucket budget M --> optimize_graph_buckets_dp
                                                  --> simulate_graph_pool_high_water_mark
                                                  --> plan_boot_glue_precapture_and_driver_headroom
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "BucketPlan",
    "GluePrecaptureMemoryReport",
    "PoolMemoryReport",
    "expected_padded_batch",
    "optimize_graph_buckets_dp",
    "plan_boot_glue_precapture_and_driver_headroom",
    "simulate_graph_pool_high_water_mark",
]


@dataclass(frozen=True, slots=True)
class BucketPlan:
    """Optimal captured batch-size ladder and expected padding efficiency metrics."""

    buckets: tuple[int, ...]
    expected_true_batch: float
    expected_padded_batch: float
    padding_overhead_fraction: float


@dataclass(frozen=True, slots=True)
class PoolMemoryReport:
    """Peak reserved device memory across private, ascending, and descending-shared graph pools."""

    private_pools_mib: float
    ascending_shared_pool_mib: float
    descending_shared_pool_mib: float
    leaked_if_cycle_retained_mib: float


@dataclass(frozen=True, slots=True)
class GluePrecaptureMemoryReport:
    """Folded metadata glue-graph count and post-precapture raw driver HBM headroom."""

    verify_glue_graphs: int
    unfolded_extend_glue_graphs: int
    folded_extend_glue_graphs: int
    total_precaptured_glue_graphs: int
    driver_free_bytes_after_capture: int
    lazy_module_load_safe: bool


def optimize_graph_buckets_dp(
    batch_probs: np.ndarray,
    *,
    max_buckets: int,
) -> BucketPlan:
    """Solve exact dynamic programming for `<= max_buckets` minimizing `E[b(n)]`."""
    b_max = len(batch_probs)
    if batch_probs.ndim != 1 or b_max == 0 or max_buckets < 1:
        raise ValueError("Require non-empty 1-D batch_probs and max_buckets >= 1.")
    total_p = float(np.sum(batch_probs))
    if total_p <= 0.0 or np.any(batch_probs < 0.0):
        raise ValueError("batch_probs must be non-negative with positive sum.")

    probs = batch_probs.astype(np.float64) / total_p
    m_eff = min(max_buckets, b_max)
    prefix = np.concatenate(([0.0], np.cumsum(probs)))

    dp = np.full((m_eff + 1, b_max + 1), np.inf, dtype=np.float64)
    parent = np.zeros((m_eff + 1, b_max + 1), dtype=np.int32)
    for v in range(1, b_max + 1):
        dp[1, v] = float(v) * prefix[v]

    v_grid = np.arange(1, b_max + 1, dtype=np.float64)
    for m in range(2, m_eff + 1):
        for v in range(m, b_max + 1):
            u_vals = np.arange(m - 1, v)
            costs = dp[m - 1, u_vals] + v_grid[v - 1] * (prefix[v] - prefix[u_vals])
            best_idx = int(np.argmin(costs))
            dp[m, v] = float(costs[best_idx])
            parent[m, v] = int(u_vals[best_idx])

    buckets_rev: list[int] = []
    cur_v = b_max
    for m in range(m_eff, 0, -1):
        buckets_rev.append(cur_v)
        cur_v = int(parent[m, cur_v])
    ladder = tuple(reversed(buckets_rev))

    true_mean = float(np.dot(np.arange(1, b_max + 1, dtype=np.float64), probs))
    padded_mean = expected_padded_batch(probs, ladder)
    overhead = (padded_mean - true_mean) / max(1e-12, true_mean)
    return BucketPlan(
        buckets=ladder,
        expected_true_batch=true_mean,
        expected_padded_batch=padded_mean,
        padding_overhead_fraction=overhead,
    )


def expected_padded_batch(probs: np.ndarray, buckets: Sequence[int]) -> float:
    """Compute `E[min{b in buckets : b >= n}]` across batch sizes `1..len(probs)`."""
    ordered = sorted(set(buckets))
    if not ordered or ordered[-1] < len(probs):
        raise ValueError("Highest bucket must cover len(probs).")
    padded = 0.0
    prev = 0
    for b_val in ordered:
        hi = min(b_val, len(probs))
        if hi > prev:
            padded += float(b_val) * float(np.sum(probs[prev:hi]))
            prev = hi
    return padded


def simulate_graph_pool_high_water_mark(
    buckets: Sequence[int],
    *,
    mib_per_token_workspace: float = 4.5,
    fixed_overhead_mib: float = 64.0,
    retain_stale_reference_on_reload: bool = False,
) -> PoolMemoryReport:
    """Model device-pool peak reservation across private, ascending, and descending shared pools."""
    ordered = sorted(set(buckets))
    sizes = [fixed_overhead_mib + mib_per_token_workspace * float(b) for b in ordered]
    private_sum = float(sum(sizes))
    shared_peak = float(max(sizes)) if sizes else 0.0
    # Ascending capture allocates non-overlapping segments whenever a larger bucket outgrows prior slabs:
    asc_reserved = 0.0
    largest_seg = 0.0
    for sz in sizes:
        if sz > largest_seg:
            asc_reserved += sz - 0.55 * largest_seg
            largest_seg = sz
    reload_footprint = (2.0 * shared_peak) if retain_stale_reference_on_reload else shared_peak
    return PoolMemoryReport(
        private_pools_mib=private_sum,
        ascending_shared_pool_mib=max(shared_peak, asc_reserved),
        descending_shared_pool_mib=shared_peak,
        leaked_if_cycle_retained_mib=reload_footprint - shared_peak,
    )


def plan_boot_glue_precapture_and_driver_headroom(
    buckets: Sequence[int] = tuple(range(1, 13)),
    *,
    device_only_seqlens: bool = True,
    call_empty_cache_after_capture: bool = True,
    total_hbm_bytes: int = 64 * 1024**3,
    allocated_after_capture_bytes: int = int(60.59 * 1024**3),
    reserved_by_allocator_bytes: int = 64 * 1024**3,
    min_driver_module_bytes: int = 64 * 1024**2,
) -> GluePrecaptureMemoryReport:
    """Model `90 + 24` glue-graph key folding and post-capture `empty_cache()` driver HBM safety."""
    clean_buckets = sorted({int(b) for b in buckets})
    if not clean_buckets or clean_buckets[0] <= 0:
        raise ValueError("buckets must contain positive integers.")
    verify_graphs = sum(b + 1 for b in clean_buckets)
    unfolded_extend = 2 * sum(b for b in clean_buckets)
    folded_extend = 2 * (
        len(clean_buckets) if device_only_seqlens else sum(b for b in clean_buckets)
    )
    raw_driver_free = max(0, total_hbm_bytes - reserved_by_allocator_bytes)
    reclaimable = max(0, reserved_by_allocator_bytes - allocated_after_capture_bytes)
    final_driver_free = raw_driver_free + (reclaimable if call_empty_cache_after_capture else 0)
    return GluePrecaptureMemoryReport(
        verify_glue_graphs=verify_graphs,
        unfolded_extend_glue_graphs=unfolded_extend,
        folded_extend_glue_graphs=folded_extend,
        total_precaptured_glue_graphs=verify_graphs + folded_extend,
        driver_free_bytes_after_capture=final_driver_free,
        lazy_module_load_safe=(final_driver_free >= min_driver_module_bytes),
    )
