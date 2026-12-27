# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Anytime-valid empirical-Bernstein confidence sequences and Kendall-tau proxy calibration.

Screening flow:
    paired differences d_1..d_t in [-B, B] --> EmpiricalBernsteinSequence --> anytime [L_t, U_t]
    proxy/full score pairs (S_i, F_i)      --> audit_proxy_fidelity (Kendall tau + funnel speedup)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "EmpiricalBernsteinSequence",
    "ProxyCalibrationReport",
    "SequentialVerdict",
    "audit_proxy_fidelity",
    "run_sequential_paired_screen",
]


@dataclass(frozen=True, slots=True)
class SequentialVerdict:
    """Stopping decision and anytime-valid confidence interval on paired differences."""

    decision: str
    steps_used: int
    lower_bound: float
    upper_bound: float
    empirical_mean: float


@dataclass(frozen=True, slots=True)
class ProxyCalibrationReport:
    """Rank concordance and throughput-efficiency verdict for a fast screening proxy."""

    kendall_tau: float
    cost_ratio: float
    pass_rate: float
    speedup_factor: float
    proxy_valid: bool


class EmpiricalBernsteinSequence:
    """Anytime-valid (1 - alpha) confidence sequence for bounded paired differences."""

    __slots__ = (
        "_sum_lam",
        "_sum_lam_x",
        "_sum_sq_dev",
        "_sum_var_psi",
        "_sum_x",
        "_t",
        "alpha",
        "bound",
    )

    def __init__(self, *, bound: float, alpha: float = 0.05) -> None:
        if bound <= 0.0 or not (0.0 < alpha < 1.0):
            raise ValueError("Require bound > 0 and alpha in (0, 1).")
        self.bound = bound
        self.alpha = alpha
        self._t = 0
        self._sum_x = 0.0
        self._sum_sq_dev = 0.0
        self._sum_lam = 0.0
        self._sum_lam_x = 0.0
        self._sum_var_psi = 0.0

    def update(self, paired_diff: float) -> tuple[float, float]:
        """Ingest one paired difference in [-bound, bound] and return anytime [L_t, U_t]."""
        clipped = float(np.clip(paired_diff, -self.bound, self.bound))
        x_val = (clipped + self.bound) / (2.0 * self.bound)
        t_next = self._t + 1

        prev_mean = (0.5 + self._sum_x) / float(self._t + 1)
        avg_var = (0.25 + self._sum_sq_dev) / float(t_next)
        lam = min(
            0.5,
            math.sqrt(
                2.0
                * math.log(2.0 / self.alpha)
                / max(1e-12, avg_var * t_next * math.log(t_next + 1.0))
            ),
        )
        sq_dev = (x_val - prev_mean) ** 2
        psi = -math.log(1.0 - lam) - lam

        self._t = t_next
        self._sum_x += x_val
        self._sum_sq_dev += sq_dev
        self._sum_lam += lam
        self._sum_lam_x += lam * x_val
        self._sum_var_psi += sq_dev * psi

        center_x = self._sum_lam_x / self._sum_lam
        radius_x = (math.log(2.0 / self.alpha) + self._sum_var_psi) / self._sum_lam
        low_x = max(0.0, center_x - radius_x)
        high_x = min(1.0, center_x + radius_x)
        return 2.0 * self.bound * (low_x - 0.5), 2.0 * self.bound * (high_x - 0.5)


def run_sequential_paired_screen(
    paired_diffs: np.ndarray,
    *,
    bound: float,
    alpha: float = 0.05,
    min_gain: float = 0.0,
    min_steps: int = 5,
) -> SequentialVerdict:
    """Screen paired candidate-minus-parent differences with anytime-valid early stopping."""
    seq = EmpiricalBernsteinSequence(bound=bound, alpha=alpha)
    low, high = -bound, bound
    for idx, diff in enumerate(paired_diffs, start=1):
        low, high = seq.update(float(diff))
        if idx < min_steps:
            continue
        if high < 0.0:
            return SequentialVerdict("reject", idx, low, high, float(np.mean(paired_diffs[:idx])))
        if low > min_gain:
            return SequentialVerdict("promote", idx, low, high, float(np.mean(paired_diffs[:idx])))
    return SequentialVerdict(
        "inconclusive_at_horizon",
        len(paired_diffs),
        low,
        high,
        float(np.mean(paired_diffs)) if len(paired_diffs) else 0.0,
    )


def audit_proxy_fidelity(
    proxy_scores: np.ndarray,
    full_scores: np.ndarray,
    *,
    screen_to_full_cost_ratio: float,
    promotion_quantile: float = 0.25,
) -> ProxyCalibrationReport:
    """Compute Kendall tau and verify whether 2-stage screening beats direct full evaluation."""
    n = len(proxy_scores)
    if n != len(full_scores) or n < 4:
        raise ValueError("Require equal-length proxy and full arrays with >= 4 items.")
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            prod = float(proxy_scores[i] - proxy_scores[j]) * float(full_scores[i] - full_scores[j])
            if prod > 0.0:
                concordant += 1
            elif prod < 0.0:
                discordant += 1
    tau = float(concordant - discordant) / float(max(1, concordant + discordant))

    k_pass = max(1, math.ceil(promotion_quantile * n))
    k_true_top = max(1, math.ceil(0.20 * n))
    proxy_top_set = set(np.argsort(proxy_scores)[-k_pass:].tolist())
    full_top_set = set(np.argsort(full_scores)[-k_true_top:].tolist())
    hit_prob = len(proxy_top_set & full_top_set) / float(len(full_top_set))
    eff_speedup = hit_prob / (screen_to_full_cost_ratio + promotion_quantile)
    return ProxyCalibrationReport(
        kendall_tau=tau,
        cost_ratio=screen_to_full_cost_ratio,
        pass_rate=promotion_quantile,
        speedup_factor=eff_speedup,
        proxy_valid=(tau >= 0.45 and eff_speedup > 1.15),
    )
