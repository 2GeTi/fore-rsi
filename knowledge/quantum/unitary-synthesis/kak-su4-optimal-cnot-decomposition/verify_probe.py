# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `kak_su4.py`."""

from __future__ import annotations

import time

import numpy as np
from kak_su4 import (
    assert_unitary_equivalent,
    decompose_su4_kak,
    ry_matrix,
    rz_matrix,
    simulate_two_qubit_circuit,
    weyl_matrix,
)


def _haar_random_u4(rng: np.random.Generator) -> np.ndarray:
    z_mat = (rng.standard_normal((4, 4)) + 1.0j * rng.standard_normal((4, 4))) / np.sqrt(2.0)
    q_mat, r_mat = np.linalg.qr(z_mat)
    diag = np.diag(r_mat)
    return q_mat * (diag / np.abs(diag))


def run_falsification_probe() -> None:
    """Verify exact 0/1/2/3-CNOT strata, 40 Haar unitaries, and partial-entangler 2-CNOT bound."""
    started = time.perf_counter()
    rng = np.random.default_rng(19)

    u_0 = np.kron(ry_matrix(0.7) @ rz_matrix(-1.1), rz_matrix(0.4) @ ry_matrix(1.3))
    u_1 = np.kron(ry_matrix(0.3), rz_matrix(-0.6)) @ simulate_two_qubit_circuit(
        [("CNOT", (1, 0), 0.0)]
    )
    u_2 = simulate_two_qubit_circuit(
        [("CNOT", (0, 1), 0.0), ("RY", (0,), 0.55), ("RZ", (1,), -0.82), ("CNOT", (0, 1), 0.0)]
    )
    swap_4 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128)
    for expected_cnots, target_u in ((0, u_0), (1, u_1), (2, u_2), (3, swap_4)):
        res = decompose_su4_kak(target_u)
        assert res.cnot_count == expected_cnots
        assert_unitary_equivalent(target_u, simulate_two_qubit_circuit(res.gates))

    for _ in range(40):
        haar_u = _haar_random_u4(rng)
        res = decompose_su4_kak(haar_u)
        assert res.cnot_count <= 3
        assert_unitary_equivalent(haar_u, simulate_two_qubit_circuit(res.gates))

    partial_rxx = weyl_matrix(0.15, 0.0, 0.0)
    assert decompose_su4_kak(partial_rxx).cnot_count == 2

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"KAK SU(4) probe passed in {elapsed_ms:.1f} ms "
        f"across 0/1/2/3-CNOT strata and 40 Haar unitaries"
    )


if __name__ == "__main__":
    run_falsification_probe()
