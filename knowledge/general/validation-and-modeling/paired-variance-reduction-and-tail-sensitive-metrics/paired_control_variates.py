# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Paired Common Random Numbers, cross-fitted Control Variates, and P99/throughput integrity checks.

Evaluation flow:
    matched samples (Y_base, Y_cand, X_cov, mu_X) --> evaluate_paired_control_variate (CRN + CV)
    per-request (work_units, durations_s)         --> true_aggregate_throughput &
                                                      audit_mean_and_tail_gate
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "PairedComparisonReport",
    "TailSloVerdict",
    "audit_mean_and_tail_gate",
    "evaluate_paired_control_variate",
    "true_aggregate_throughput",
]


@dataclass(frozen=True, slots=True)
class PairedComparisonReport:
    """Variance-reduced paired delta estimate and variance shrinkage factors."""

    adjusted_mean_delta: float
    standard_error: float
    ci95_low: float
    ci95_high: float
    unpaired_se: float
    variance_reduction_factor: float


@dataclass(frozen=True, slots=True)
class TailSloVerdict:
    """Joint mean latency, P99 tail latency, and aggregate throughput promotion decision."""

    mean_latency_delta_ms: float
    p99_latency_cand_ms: float
    p99_slo_limit_ms: float
    aggregate_throughput_gain: float
    approved: bool


def evaluate_paired_control_variate(
    baseline_y: np.ndarray,
    candidate_y: np.ndarray,
    covariate_x: np.ndarray,
    *,
    known_covariate_mean: float,
) -> PairedComparisonReport:
    """Estimate `E[Y_cand - Y_base]` combining paired CRN with 2-fold cross-fitted Control Variates.

    Flow:
        paired diffs D_i = Y_cand,i - Y_base,i
          --> split into halves A and B; fit beta_A on A, apply to B (and vice versa) for 0 bias
          --> adjusted_i = D_i - beta_cross * (X_i - known_covariate_mean)
          --> return 95% CI and variance reduction ratio vs unpaired independent sampling

    Called on matched-seed shard measurements where `known_covariate_mean` is the exact
    full-corpus expectation `E[X]` (e.g. mean corpus token length or full `#0` baseline score).
    """
    n = len(baseline_y)
    if candidate_y.shape != (n,) or covariate_x.shape != (n,) or n < 8:
        raise ValueError("Require 1-D matched arrays of length >= 8.")

    diffs = candidate_y - baseline_y
    centered_x = covariate_x - known_covariate_mean

    mid = n // 2
    idx_a = np.arange(0, mid)
    idx_b = np.arange(mid, n)
    beta_a = _fit_ols_slope(covariate_x[idx_a], diffs[idx_a])
    beta_b = _fit_ols_slope(covariate_x[idx_b], diffs[idx_b])

    adjusted = np.empty(n, dtype=np.float64)
    adjusted[idx_a] = diffs[idx_a] - beta_b * centered_x[idx_a]
    adjusted[idx_b] = diffs[idx_b] - beta_a * centered_x[idx_b]

    est = float(np.mean(adjusted))
    se_cv = float(np.std(adjusted, ddof=1)) / math.sqrt(n)
    var_unpaired = (float(np.var(baseline_y, ddof=1)) + float(np.var(candidate_y, ddof=1))) / float(
        n
    )
    se_unpaired = math.sqrt(max(1e-18, var_unpaired))
    vr_factor = var_unpaired / max(1e-18, se_cv * se_cv)

    return PairedComparisonReport(
        adjusted_mean_delta=est,
        standard_error=se_cv,
        ci95_low=est - 1.96 * se_cv,
        ci95_high=est + 1.96 * se_cv,
        unpaired_se=se_unpaired,
        variance_reduction_factor=vr_factor,
    )


def true_aggregate_throughput(work_units: np.ndarray, durations_s: np.ndarray) -> float:
    """Compute physical conserved rate `sum(work_units) / sum(durations_s)`."""
    if work_units.shape != durations_s.shape or len(work_units) == 0:
        raise ValueError("work_units and durations_s must be non-empty 1-D arrays of equal shape.")
    total_time = float(np.sum(durations_s))
    if total_time <= 0.0:
        raise ValueError("Total duration must exceed zero.")
    return float(np.sum(work_units)) / total_time


def audit_mean_and_tail_gate(
    work_units: np.ndarray,
    base_latencies_ms: np.ndarray,
    cand_latencies_ms: np.ndarray,
    *,
    p99_slo_ms: float,
) -> TailSloVerdict:
    """Approve a candidate only when aggregate throughput improves AND P99 respects `p99_slo_ms`."""
    mean_delta = float(np.mean(cand_latencies_ms - base_latencies_ms))
    p99_cand = float(np.percentile(cand_latencies_ms, 99.0))
    rate_base = true_aggregate_throughput(work_units, base_latencies_ms / 1000.0)
    rate_cand = true_aggregate_throughput(work_units, cand_latencies_ms / 1000.0)
    rel_rate_gain = (rate_cand - rate_base) / max(1e-12, rate_base)
    approved = (rel_rate_gain > 0.0) and (p99_cand <= p99_slo_ms)
    return TailSloVerdict(
        mean_latency_delta_ms=mean_delta,
        p99_latency_cand_ms=p99_cand,
        p99_slo_limit_ms=p99_slo_ms,
        aggregate_throughput_gain=rel_rate_gain,
        approved=approved,
    )


def _fit_ols_slope(x_vec: np.ndarray, y_vec: np.ndarray) -> float:
    x_c = x_vec - float(np.mean(x_vec))
    denom = float(np.dot(x_c, x_c))
    if denom <= 1e-15:
        return 0.0
    y_c = y_vec - float(np.mean(y_vec))
    return float(np.dot(x_c, y_c)) / denom
