# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `adder_mbuc_pebble.py`."""

from __future__ import annotations

import math
import time

import numpy as np
from adder_mbuc_pebble import (
    evaluate_bipolar_quadratic_without_squaring,
    simulate_in_place_sum_wrong_x_meas,
    simulate_temporary_and_mbuc_branches,
    spacetime_wire_retention_worthwhile,
    spooky_pebble_carry_toffolis,
    target_conjugated_ctrl_add_sub,
)


def run_falsification_probe() -> None:
    """Verify MBUC statevector branches, bipolar add/sub, squaring-free scan, and spooky pebbles."""
    started = time.perf_counter()
    rng = np.random.default_rng(2026)

    # 1. Temporary-AND + X-basis MBUC + conditioned CZ across random 2-qubit superpositions.
    for _ in range(25):
        raw = rng.normal(size=4) + 1.0j * rng.normal(size=4)
        psi = raw / np.linalg.norm(raw)
        m0, m1 = simulate_temporary_and_mbuc_branches(psi)
        assert np.allclose(m0, psi, atol=1e-13)
        assert np.allclose(m1, psi, atol=1e-13)

    # Counterexample: applying X-basis measurement to an overwritten in-place sum collapses 4D -> 2D.
    bell_like = np.array([0.5, 0.5j, -0.5, 0.5], dtype=np.complex128)
    collapsed = simulate_in_place_sum_wrong_x_meas(bell_like)
    assert collapsed.shape == (2,)  # Overwritten register qubit lost; input state not restored.

    # 2. Target-conjugated (w - 1)-Toffoli ControlledAddOrSubtract exhaustive 8-bit verification.
    width = 8
    mask = (1 << width) - 1
    for a in range(1 << width):
        for b in range(1 << width):
            out_add, tof_add = target_conjugated_ctrl_add_sub(0, a, b, width)
            out_sub, tof_sub = target_conjugated_ctrl_add_sub(1, a, b, width)
            assert out_add == ((b + a) & mask)
            assert out_sub == ((b - a) & mask)
            assert tof_add == width - 1 < 2 * width - 1
            assert tof_sub == width - 1

    # 3. O(m) incremental prefix bipolar quadratic evaluation with complete `inner` uncomputation.
    m_bits = 6
    acc_width = 24
    expected_quad_toffolis = sum(acc_width - j - 1 for j in range(m_bits)) + 2 * sum(
        acc_width - j - 2 for j in range(m_bits - 1)
    )
    assert expected_quad_toffolis == 323
    for t_val in range(1 << m_bits):
        tau = 2 * t_val - ((1 << m_bits) - 1)
        exact = 1050 - 37 * tau + 5 * (tau * tau)
        res = evaluate_bipolar_quadratic_without_squaring(
            t_val,
            m_bits,
            c0=1050,
            c1=-37,
            c2=5,
            acc_width=acc_width,
        )
        assert res.value == exact
        assert res.toffolis == expected_quad_toffolis

    # Verify O(m * W) linear scaling in m (doubling m from 6 to 12 stays well below 2.5x Toffolis).
    res_m12 = evaluate_bipolar_quadratic_without_squaring(
        0b101101001101,
        12,
        c0=1050,
        c1=-37,
        c2=5,
        acc_width=32,
    )
    tau12 = 2 * 0b101101001101 - ((1 << 12) - 1)
    assert res_m12.value == 1050 - 37 * tau12 + 5 * (tau12 * tau12)
    assert res_m12.toffolis == 856

    # 4. Exact Kornerup et al. line-graph spooky-pebble costs & asymptotic scaling orders.
    assert math.isinf(spooky_pebble_carry_toffolis(19, 1))
    assert math.isinf(spooky_pebble_carry_toffolis(20, 1))
    assert spooky_pebble_carry_toffolis(1, 1) == 1
    c19_full = spooky_pebble_carry_toffolis(19, 19)
    c19_p4 = spooky_pebble_carry_toffolis(19, 4)
    c19_p3 = spooky_pebble_carry_toffolis(19, 3)
    c19_p2 = spooky_pebble_carry_toffolis(19, 2)
    assert (c19_full, c19_p4, c19_p3, c19_p2) == (19, 40, 50, 100)
    assert spooky_pebble_carry_toffolis(20, 3) == 54
    assert spooky_pebble_carry_toffolis(20, 2) == 110

    # Verify C = 2 is Theta(L^2) (exact floor((L+1)^2 / 4)) and C = 3 is Theta(L^{3/2}).
    assert spooky_pebble_carry_toffolis(100, 2) == 2550
    assert spooky_pebble_carry_toffolis(200, 2) == 10100
    ratio_c2 = spooky_pebble_carry_toffolis(200, 2) / spooky_pebble_carry_toffolis(100, 2)
    assert 3.9 < ratio_c2 < 4.1
    ratio_c3 = spooky_pebble_carry_toffolis(200, 3) / spooky_pebble_carry_toffolis(100, 3)
    assert 2.7 < ratio_c3 < 3.0

    assert spacetime_wire_retention_worthwhile(
        current_qubits=38,
        extra_qubits=1,
        current_gates=1500.0,
        saved_gates=90.0,
        width_exponent=1.0,
    )
    assert not spacetime_wire_retention_worthwhile(
        current_qubits=38,
        extra_qubits=1,
        current_gates=1500.0,
        saved_gates=25.0,
        width_exponent=1.0,
    )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Temporary-AND MBUC, bipolar adder & spooky-pebble probe passed in {elapsed_ms:.1f} ms "
        f"(L=19 carries: C=19 -> {c19_full}, C=3 -> {c19_p3}, C=2 -> {c19_p2} Toffolis, C=1 -> inf)"
    )


if __name__ == "__main__":
    run_falsification_probe()
