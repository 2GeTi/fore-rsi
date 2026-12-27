# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Audit external priors, reject noise-band illusions, and reopen unblocked dead ends.

Evaluation flow:
    PriorClaim --> compute_expected_net_gain & compute_positive_predictive_value
               --> paired_bootstrap_gain_interval on matched baseline/candidate samples
               --> should_reopen_dead_end when historical blocking premise changes
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "PriorClaim",
    "compute_breakeven_sink_share",
    "compute_expected_net_gain",
    "compute_positive_predictive_value",
    "paired_bootstrap_gain_interval",
    "should_reopen_dead_end",
]


@dataclass(frozen=True, slots=True)
class PriorClaim:
    """Validated quantitative parameters describing an external paper or knowledge-card claim."""

    name: str
    reported_speedup: float
    baseline_gap_ratio: float
    target_sink_share: float
    fixed_tax_fraction: float
    prior_odds: float
    alpha: float = 0.05
    power: float = 0.80
    selection_bias: float = 0.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("PriorClaim.name must be a non-empty identifier.")
        if self.reported_speedup <= 0.0 or not math.isfinite(self.reported_speedup):
            raise ValueError(
                f"reported_speedup must be finite and > 0, got {self.reported_speedup}"
            )
        if self.baseline_gap_ratio <= 0.0 or not math.isfinite(self.baseline_gap_ratio):
            raise ValueError(
                f"baseline_gap_ratio must be finite and > 0, got {self.baseline_gap_ratio}"
            )
        if not (0.0 <= self.target_sink_share <= 1.0):
            raise ValueError(f"target_sink_share must lie in [0, 1], got {self.target_sink_share}")
        if self.fixed_tax_fraction < 0.0 or not math.isfinite(self.fixed_tax_fraction):
            raise ValueError(f"fixed_tax_fraction must be >= 0, got {self.fixed_tax_fraction}")
        if self.prior_odds < 0.0 or not math.isfinite(self.prior_odds):
            raise ValueError(f"prior_odds must be finite and >= 0, got {self.prior_odds}")
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"alpha must lie in [0, 1], got {self.alpha}")
        if not (0.0 <= self.power <= 1.0):
            raise ValueError(f"power must lie in [0, 1], got {self.power}")
        if not (0.0 <= self.selection_bias <= 1.0):
            raise ValueError(f"selection_bias must lie in [0, 1], got {self.selection_bias}")


def compute_expected_net_gain(claim: PriorClaim) -> float:
    """Compute baseline-deflated Amdahl net relative gain over the active local frontier.

    Called during pre-implementation direction screening on a validated `PriorClaim`.
    Returns a finite float relative gain (negative when integration tax exceeds local savings)
    without side effects.
    """
    effective_local_speedup = claim.reported_speedup / claim.baseline_gap_ratio
    amdahl_denominator = (1.0 - claim.target_sink_share) + (
        claim.target_sink_share / effective_local_speedup
    )
    return (1.0 / amdahl_denominator - 1.0) - claim.fixed_tax_fraction


def compute_breakeven_sink_share(claim: PriorClaim) -> float:
    """Compute the minimum bottleneck share `f_sink` needed for `Delta G_net > 0`.

    Called before running full benchmarks to check whether the target operator occupies
    enough end-to-end runtime to amortize `claim.fixed_tax_fraction`. Returns `math.inf`
    whenever `reported_speedup <= baseline_gap_ratio`.
    """
    effective_local_speedup = claim.reported_speedup / claim.baseline_gap_ratio
    if effective_local_speedup <= 1.0:
        return math.inf
    tax_term = claim.fixed_tax_fraction / (1.0 + claim.fixed_tax_fraction)
    local_saving_ratio = 1.0 - (1.0 / effective_local_speedup)
    return tax_term / local_saving_ratio


def compute_positive_predictive_value(claim: PriorClaim) -> float:
    """Compute posterior `P(H1 | positive report)` under Ioannidis (2005) selection bias.

    Called to weight literature claims against local pre-probe odds `R` and bias `u`.
    Returns `0.0` if both true-positive and false-positive weights vanish.
    """
    false_negative_rate = 1.0 - claim.power
    bias = claim.selection_bias
    true_positives = (1.0 - false_negative_rate) * claim.prior_odds + (
        bias * false_negative_rate * claim.prior_odds
    )
    false_positives = claim.alpha + bias * (1.0 - claim.alpha)
    denom = true_positives + false_positives
    return 0.0 if denom <= 0.0 else true_positives / denom


def paired_bootstrap_gain_interval(
    baseline_samples: np.ndarray,
    candidate_samples: np.ndarray,
    *,
    num_resamples: int = 2000,
    seed: int = 7,
) -> tuple[float, float, float]:
    """Estimate `(median_relative_gain, ci95_low, ci95_high)` across paired higher-is-better runs.

    Flow:
        validate equal 1-D shapes --> draw shared bootstrap index matrix [B, N]
                                  --> compute paired median relative gains --> 2.5/97.5 percentiles

    Called by `<15s` falsification probes on matched shard measurements. Raises `ValueError`
    if array shapes differ, inputs are empty, or `num_resamples < 100`.
    """
    if baseline_samples.shape != candidate_samples.shape or baseline_samples.ndim != 1:
        raise ValueError("Pass 1-D baseline and candidate arrays of identical length.")
    if len(baseline_samples) == 0 or num_resamples < 100:
        raise ValueError("Require non-empty paired arrays and num_resamples >= 100.")

    rng = np.random.default_rng(seed)
    sample_count = len(baseline_samples)
    indices = rng.integers(0, sample_count, size=(num_resamples, sample_count))
    baseline_medians = np.median(baseline_samples[indices], axis=1)
    candidate_medians = np.median(candidate_samples[indices], axis=1)
    relative_gains = (candidate_medians - baseline_medians) / np.maximum(
        1e-12, np.abs(baseline_medians)
    )
    baseline_center = float(np.median(baseline_samples))
    point_gain = float(
        (np.median(candidate_samples) - baseline_center) / max(1e-12, abs(baseline_center))
    )
    low_95, high_95 = np.percentile(relative_gains, [2.5, 97.5])
    return point_gain, float(low_95), float(high_95)


def should_reopen_dead_end(
    *,
    blocking_premise_active: bool,
    updated_claim: PriorClaim,
    noise_floor: float = 0.015,
) -> bool:
    """Decide whether a historical dead end warrants a fresh `<15s` probe.

    Called during exploration synthesis when hardware, library versions, or workload shapes
    shift. Returns `True` strictly when `blocking_premise_active` is `False` and the updated
    Amdahl net gain clears `noise_floor`.
    """
    if blocking_premise_active:
        return False
    return compute_expected_net_gain(updated_claim) > noise_floor
