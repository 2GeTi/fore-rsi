# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Strictly proper scoring decomposition and convex Newton-Raphson Temperature Scaling.

Calibration flow:
    (cal_logits, cal_labels) --> fit_temperature_scaling (convex 1-D Newton on beta = 1 / T)
                             --> apply_temperature(test_logits, T)
                             --> verify NLL & ECE drop, top-1 accuracy invariant, vs matrix overfit
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "BrierDecomposition",
    "CalibrationSummary",
    "apply_temperature",
    "expected_calibration_error",
    "fit_temperature_scaling",
    "multiclass_nll",
    "murphy_brier_decomposition",
    "overparameterized_matrix_platt",
    "stable_softmax",
]


@dataclass(frozen=True, slots=True)
class BrierDecomposition:
    """Murphy (1973) reliability, resolution, and uncertainty components of binary Brier score."""

    brier_score: float
    reliability: float
    resolution: float
    uncertainty: float


@dataclass(frozen=True, slots=True)
class CalibrationSummary:
    """Pre- and post-calibration proper scoring and top-1 accuracy comparison."""

    optimal_temperature: float
    nll_before: float
    nll_after: float
    ece_before: float
    ece_after: float
    top1_accuracy_before: float
    top1_accuracy_after: float


def fit_temperature_scaling(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    max_newton_steps: int = 25,
    tol: float = 1e-9,
) -> float:
    """Fit optimal scalar temperature `T > 0` minimizing calibration NLL via Newton-Raphson.

    Flow:
        parameterize beta = 1 / T > 0 --> compute exact convex gradient & Hessian (logit variance)
                                      --> damped Newton step with backtracking line search
                                      --> return T = 1 / beta

    Called on a held-out calibration split `(logits [N, C], labels [N])` never seen during
    backbone training. Preserves `argmax` predictions identically across all `N` examples.
    """
    if logits.ndim != 2 or labels.shape != (logits.shape[0],) or logits.shape[0] == 0:
        raise ValueError("Require non-empty logits [N, C] and integer labels [N].")

    row_idx = np.arange(logits.shape[0])
    target_z = logits[row_idx, labels]
    beta = 1.0

    def _loss(b_val: float) -> float:
        scaled = b_val * logits
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        lse = np.log(np.sum(np.exp(shifted), axis=1)) + np.max(scaled, axis=1)
        return float(np.mean(lse - b_val * target_z))

    for _ in range(max_newton_steps):
        probs = stable_softmax(beta * logits)
        expected_z = np.sum(probs * logits, axis=1)
        grad = float(np.mean(expected_z - target_z))
        if abs(grad) <= tol:
            break
        var_z = np.sum(probs * (logits - expected_z[:, None]) ** 2, axis=1)
        hess = max(1e-12, float(np.mean(var_z)))
        step = grad / hess

        cur_loss = _loss(beta)
        alpha = 1.0
        while alpha > 1e-6:
            trial_beta = max(1e-4, min(100.0, beta - alpha * step))
            if _loss(trial_beta) <= cur_loss - 1e-4 * alpha * grad * (beta - trial_beta):
                beta = trial_beta
                break
            alpha *= 0.5
        else:
            break

    return 1.0 / beta


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Return calibrated class probabilities `softmax(logits / temperature)`."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    return stable_softmax(logits / temperature)


def multiclass_nll(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute strictly proper multiclass Negative Log-Likelihood."""
    chosen = np.clip(probs[np.arange(len(labels)), labels], 1e-15, 1.0)
    return float(-np.mean(np.log(chosen)))


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    num_bins: int = 15,
) -> float:
    """Compute top-label Expected Calibration Error across `num_bins` confidence intervals."""
    confidences = np.max(probs, axis=1)
    correct = (np.argmax(probs, axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n_total = float(len(labels))
    for idx in range(num_bins):
        low, high = edges[idx], edges[idx + 1]
        in_bin = (
            (confidences >= low) & (confidences <= high)
            if idx == 0
            else (confidences > low) & (confidences <= high)
        )
        count = int(np.sum(in_bin))
        if count > 0:
            avg_conf = float(np.mean(confidences[in_bin]))
            avg_acc = float(np.mean(correct[in_bin]))
            ece += (count / n_total) * abs(avg_acc - avg_conf)
    return ece


def murphy_brier_decomposition(
    binary_probs: np.ndarray,
    binary_labels: np.ndarray,
    *,
    num_bins: int = 10,
) -> BrierDecomposition:
    """Decompose binary Brier score into Reliability, Resolution, and Uncertainty."""
    y_float = binary_labels.astype(np.float64)
    raw_brier = float(np.mean((binary_probs - y_float) ** 2))
    base_rate = float(np.mean(y_float))
    uncertainty = base_rate * (1.0 - base_rate)

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    reliability = 0.0
    resolution = 0.0
    n_total = float(len(y_float))
    for idx in range(num_bins):
        low, high = edges[idx], edges[idx + 1]
        mask = (
            (binary_probs >= low) & (binary_probs <= high)
            if idx == 0
            else (binary_probs > low) & (binary_probs <= high)
        )
        cnt = int(np.sum(mask))
        if cnt > 0:
            p_bar = float(np.mean(binary_probs[mask]))
            y_bar = float(np.mean(y_float[mask]))
            reliability += (cnt / n_total) * (p_bar - y_bar) ** 2
            resolution += (cnt / n_total) * (y_bar - base_rate) ** 2

    return BrierDecomposition(
        brier_score=raw_brier,
        reliability=reliability,
        resolution=resolution,
        uncertainty=uncertainty,
    )


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def overparameterized_matrix_platt(
    cal_logits: np.ndarray,
    cal_labels: np.ndarray,
    *,
    steps: int = 250,
    lr: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit full C x C matrix + bias W @ z + b (`110` params on C=10) to test small-N overfitting."""
    n_samples, n_classes = cal_logits.shape
    weights = np.eye(n_classes, dtype=np.float64)
    bias = np.zeros(n_classes, dtype=np.float64)
    one_hot = np.eye(n_classes, dtype=np.float64)[cal_labels]
    for _ in range(steps):
        probs = stable_softmax(cal_logits @ weights.T + bias)
        diff = (probs - one_hot) / float(n_samples)
        weights -= lr * (diff.T @ cal_logits)
        bias -= lr * np.sum(diff, axis=0)
    return weights, bias
