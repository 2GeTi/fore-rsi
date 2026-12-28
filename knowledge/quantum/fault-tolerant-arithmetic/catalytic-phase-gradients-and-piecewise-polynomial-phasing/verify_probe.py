# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `phase_gradient_poly.py`."""

from __future__ import annotations

import time

import numpy as np
from phase_gradient_poly import (
    apply_modular_add_into_gradient,
    check_truncated_mantissa_injectivity,
    compare_minimax_vs_taylor_reciprocal_sqrt,
    hamming_weight_phasing_cost,
    mixed_fallback_rotation_t_budget,
    prepare_phase_gradient_state,
)


def run_falsification_probe() -> None:
    """Verify catalytic phase kickback, Hamming-weight coalescing, minimax fit, and injectivity."""
    started = time.perf_counter()
    rng = np.random.default_rng(314)

    # 1. Exact catalytic phase-gradient kickback leaves |grad_b> unentangled and phases |w> exactly.
    bits = 5
    dim = 1 << bits
    grad = prepare_phase_gradient_state(bits)
    raw = rng.normal(size=dim) + 1.0j * rng.normal(size=dim)
    psi_in = raw / np.linalg.norm(raw)
    after = apply_modular_add_into_gradient(psi_in, grad, bits)
    expected_phased = psi_in * np.exp(2.0j * np.pi * np.arange(dim) / float(dim))
    assert np.allclose(after, np.outer(expected_phased, grad), atol=1e-13)

    # Reuse the exact same catalytic |grad_b> for a second independent phase shift (+3*w mod 32).
    after_second = apply_modular_add_into_gradient(expected_phased, grad, bits)
    expected_twice = psi_in * np.exp(4.0j * np.pi * np.arange(dim) / float(dim))
    assert np.allclose(after_second, np.outer(expected_twice, grad), atol=1e-13)

    # 2. Hamming-weight equal-angle coalescing savings vs small-angle inversion counterexample.
    direct_15, coal_15 = hamming_weight_phasing_cost(15, t_per_rotation=28.0)
    assert coal_15 < 0.40 * direct_15
    # Counterexample: if rotations are cheap Clifford/T gates (1 T each), adding 4-T temporary ANDs loses!
    direct_cheap, coal_cheap = hamming_weight_phasing_cost(7, t_per_rotation=1.0)
    assert coal_cheap > direct_cheap

    # 3. Piecewise minimax vs midpoint Taylor accuracy (~2^d = 4x gain for degree d=2) and margin LP T-savings.
    err_taylor, err_minimax = compare_minimax_vs_taylor_reciprocal_sqrt(
        num_segments=32,
        grid_per_seg=96,
    )
    assert err_taylor > 3.7 * err_minimax

    t_tight = mixed_fallback_rotation_t_budget(32, leftover_turn_margin=1.0e-11)
    t_widened = mixed_fallback_rotation_t_budget(32, leftover_turn_margin=1.0e-8)
    assert abs(t_tight - 884.4) < 0.2
    assert abs(t_widened - 705.8) < 0.2
    assert abs((t_tight - t_widened) - 178.6) < 0.2  # Exact 32 * 0.56 * log2(10^3) = 178.6 T gates!

    # 4. Non-injective mantissa truncation counterexample (18-bit output collapses 32,768 -> < 1,100 values).
    n_in, n_uniq_coarse = check_truncated_mantissa_injectivity(0, output_scale_bits=18)
    _, n_uniq_fine = check_truncated_mantissa_injectivity(0, output_scale_bits=27)
    assert n_uniq_coarse < n_in // 25  # Severe non-injective fiber collapse!
    assert n_uniq_fine == n_in  # 27-bit scale preserves 1-to-1 bijectivity on seg 0.

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1500.0
    print(
        f"Phase-gradient, Hamming-weight & minimax probe passed in {elapsed_ms:.1f} ms "
        f"(15-rot: {direct_15:.0f} -> {coal_15:.0f} T; Taylor/minimax={err_taylor / err_minimax:.2f}x; "
        f"margin LP saves {t_tight - t_widened:.1f} T)"
    )


if __name__ == "__main__":
    run_falsification_probe()
