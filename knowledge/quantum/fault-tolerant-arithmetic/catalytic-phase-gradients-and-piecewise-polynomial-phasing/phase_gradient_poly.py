# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Catalytic phase-gradient kickback, Hamming-weight coalescing, and piecewise minimax phasing."""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "apply_modular_add_into_gradient",
    "check_truncated_mantissa_injectivity",
    "compare_minimax_vs_taylor_reciprocal_sqrt",
    "hamming_weight_phasing_cost",
    "mixed_fallback_rotation_t_budget",
    "prepare_phase_gradient_state",
]


def prepare_phase_gradient_state(bitsize: int) -> np.ndarray:
    """Return exact 2^b catalytic state 2^(-b/2) * sum_k exp(-2*pi*i * k / 2^b) |k>."""
    dim = 1 << bitsize
    ks = np.arange(dim, dtype=np.float64)
    return np.exp(-2.0j * np.pi * ks / float(dim)) / np.sqrt(float(dim))


def apply_modular_add_into_gradient(
    input_state: np.ndarray,
    grad_state: np.ndarray,
    bitsize: int,
) -> np.ndarray:
    """Apply |w>|k> -> |w>|(k + w) mod 2^b> on joint (2^b, 2^b) state tensor."""
    dim = 1 << bitsize
    joint = np.outer(input_state, grad_state)
    out = np.zeros_like(joint)
    cols = np.arange(dim)
    for w in range(dim):
        out[w, (cols + w) % dim] = joint[w, :]
    return out


def hamming_weight_phasing_cost(
    num_equal_rotations: int,
    t_per_rotation: float,
) -> tuple[float, float]:
    """Return `(direct_t_cost, coalesced_t_cost)` for `m` equal-angle R_z(theta) gates."""
    m = int(num_equal_rotations)
    if m <= 0:
        raise ValueError("num_equal_rotations must be positive.")
    direct = m * t_per_rotation
    num_adders = m - m.bit_count()
    coalesced_rots = m.bit_length()
    coalesced = 4.0 * num_adders + coalesced_rots * t_per_rotation
    return direct, coalesced


def compare_minimax_vs_taylor_reciprocal_sqrt(
    num_segments: int = 32,
    grid_per_seg: int = 128,
) -> tuple[float, float]:
    """Compare worst-case L_inf error of degree-2 Taylor vs Remez minimax on 1/sqrt(x) over [1, 2)."""
    max_taylor = 0.0
    max_minimax = 0.0
    for seg in range(num_segments):
        a = 1.0 + seg / float(num_segments)
        b = 1.0 + (seg + 1) / float(num_segments)
        mid = 0.5 * (a + b)
        xs = np.linspace(a, b, grid_per_seg, dtype=np.float64)
        ys = 1.0 / np.sqrt(xs)
        dx = xs - mid

        # Degree-2 Taylor around segment midpoint: f(m) - 1/2 m^(-3/2) dx + 3/8 m^(-5/2) dx^2
        y_taylor = mid ** (-0.5) - 0.5 * (mid ** (-1.5)) * dx + 0.375 * (mid ** (-2.5)) * (dx * dx)
        max_taylor = max(max_taylor, float(np.max(np.abs(ys - y_taylor))))

        # Exact 1-step Remez equioscillation exchange initialized at Chebyshev T_3 extrema {-1, -1/2, +1/2, +1}
        ext_u = np.array([-1.0, -0.5, 0.5, 1.0], dtype=np.float64)
        half_w = 0.5 * (b - a)
        for _ in range(4):
            pts_x = mid + half_w * ext_u
            pts_d = pts_x - mid
            # Solve [1, d_i, d_i^2, (-1)^i] @ [c0, c1, c2, E]^T = f(pts_x)
            mat_remez = np.column_stack(
                [np.ones(4), pts_d, pts_d * pts_d, np.array([1.0, -1.0, 1.0, -1.0])]
            )
            sol = np.linalg.solve(mat_remez, 1.0 / np.sqrt(pts_x))
            coef = sol[:3]
            err_grid = ys - (coef[0] + coef[1] * dx + coef[2] * (dx * dx))
            # Update interior extrema on left and right halves
            mid_idx = grid_per_seg // 2
            i1 = int(np.argmax(np.abs(err_grid[1:mid_idx]))) + 1
            i2 = int(np.argmax(np.abs(err_grid[mid_idx : grid_per_seg - 1]))) + mid_idx
            ext_u = np.array(
                [-1.0, (xs[i1] - mid) / half_w, (xs[i2] - mid) / half_w, 1.0],
                dtype=np.float64,
            )
        y_mini = coef[0] + coef[1] * dx + coef[2] * (dx * dx)
        max_minimax = max(max_minimax, float(np.max(np.abs(ys - y_mini))))
    return max_taylor, max_minimax


def mixed_fallback_rotation_t_budget(
    num_rotations: int,
    leftover_turn_margin: float,
) -> float:
    """Compute total T-gate cost of `num_rotations` under mixed fallback `0.56 log2(1/eps) + 5.3`.

    For phase tolerance `leftover_turn_margin` (in turns), `n_rot * 2 * eps <= 2 * pi * margin`,
    giving `eps = pi * margin / n_rot`.
    """
    if num_rotations <= 0 or leftover_turn_margin <= 0.0:
        raise ValueError("num_rotations and leftover_turn_margin must be strictly positive.")
    eps = math.pi * leftover_turn_margin / float(num_rotations)
    t_each = 0.56 * math.log2(1.0 / eps) + 5.3
    return float(num_rotations) * t_each


def check_truncated_mantissa_injectivity(
    segment_index: int,
    *,
    num_segments: int = 128,
    delta_bits: int = 15,
    output_scale_bits: int = 18,
) -> tuple[int, int]:
    """Return `(num_inputs, unique_outputs)` for truncated 1/sqrt(1 + seg/S + delta/2^(S+delta))."""
    deltas = np.arange(1 << delta_bits, dtype=np.float64)
    scale = float(num_segments * (1 << delta_bits))
    x_vals = 1.0 + (segment_index / float(num_segments)) + deltas / scale
    quantized = np.floor((2.0**output_scale_bits) / np.sqrt(x_vals) + 0.5).astype(np.int64)
    return len(deltas), len(np.unique(quantized))
