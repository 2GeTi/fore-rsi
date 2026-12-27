# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `qsd_synthesis.py`."""

from __future__ import annotations

import time

import numpy as np
from qsd_synthesis import Gate, simulate_unitary, synthesize_qsd


def _haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    z_mat = (rng.standard_normal((dim, dim)) + 1.0j * rng.standard_normal((dim, dim))) / np.sqrt(
        2.0
    )
    q_mat, r_mat = np.linalg.qr(z_mat)
    diag = np.diag(r_mat)
    return q_mat * (diag / np.abs(diag))


def run_falsification_probe() -> None:
    """Verify 20 / 100 CNOT 3q/4q Haar QSD synthesis, Toffoli degenerate SVD, and sparse guard."""
    started = time.perf_counter()
    rng = np.random.default_rng(314)

    u3 = _haar_unitary(8, rng)
    res_1q = synthesize_qsd(u3, use_kak_leaves=False, absorb_diagonals=False)
    res_kak24 = synthesize_qsd(u3, use_kak_leaves=True, absorb_diagonals=False)
    res_opt20 = synthesize_qsd(u3, use_kak_leaves=True, absorb_diagonals=True)
    assert res_1q.cnot_count == 36
    assert res_kak24.cnot_count == 24
    assert res_opt20.cnot_count <= 20
    for candidate in (res_1q, res_kak24, res_opt20):
        prod = u3.conj().T @ simulate_unitary(3, candidate.gates)
        assert abs(abs(prod[0, 0]) - 1.0) < 1e-10
        assert np.linalg.norm(prod - prod[0, 0] * np.eye(8), ord="fro") < 1e-10

    toffoli = np.eye(8, dtype=np.complex128)
    toffoli[6:, 6:] = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    res_tof = synthesize_qsd(toffoli, use_kak_leaves=True, absorb_diagonals=True)
    prod_tof = toffoli.conj().T @ simulate_unitary(3, res_tof.gates)
    assert np.linalg.norm(prod_tof - prod_tof[0, 0] * np.eye(8), ord="fro") < 1e-10
    assert res_tof.cnot_count <= 20
    assert synthesize_qsd(np.eye(8, dtype=np.complex128)).cnot_count == 0

    u4 = _haar_unitary(16, rng)
    res_4q_base = synthesize_qsd(u4, use_kak_leaves=True, absorb_diagonals=False)
    res_4q_opt = synthesize_qsd(u4, use_kak_leaves=True, absorb_diagonals=True)
    assert res_4q_base.cnot_count == 120
    assert res_4q_opt.cnot_count <= 100
    for cand4 in (res_4q_base, res_4q_opt):
        prod_4 = u4.conj().T @ simulate_unitary(4, cand4.gates)
        assert np.linalg.norm(prod_4 - prod_4[0, 0] * np.eye(16), ord="fro") < 1e-9

    sparse_4q_gates: list[Gate] = [
        ("RY", (0,), 0.5),
        ("CNOT", (0, 1), 0.0),
        ("CNOT", (1, 2), 0.0),
        ("CNOT", (2, 3), 0.0),
    ]
    u_sparse = simulate_unitary(4, sparse_4q_gates)
    res_sparse = synthesize_qsd(u_sparse, use_kak_leaves=True, absorb_diagonals=True)
    assert res_sparse.cnot_count > len(sparse_4q_gates)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"QSD probe passed in {elapsed_ms:.1f} ms (3q Haar: 36 -> 24 -> {res_opt20.cnot_count} "
        f"CNOTs; 4q Haar: 120 -> {res_4q_opt.cnot_count} CNOTs)"
    )


if __name__ == "__main__":
    run_falsification_probe()
