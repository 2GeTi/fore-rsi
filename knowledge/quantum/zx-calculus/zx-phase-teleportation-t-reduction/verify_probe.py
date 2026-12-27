# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second unitary equivalence and benchmark falsification probe for `zx_teleport.py`."""

from __future__ import annotations

import time
from collections.abc import Sequence
from fractions import Fraction

import numpy as np
from zx_teleport import Gate, is_clifford_phase, phase_teleport_optimize


def run_verification_probe() -> None:
    """Verify `tof_3`, `mod5_4`, 25 random Clifford+T unitaries, and distinct-parity boundary."""
    started = time.perf_counter()

    # 1) Standard tof_3 benchmark (5 qubits, 3 Toffoli stages: 21 T-gates -> 15 T-gates).
    tof3: list[Gate] = [
        ("H", (4,), Fraction(0)),
        *_expand_ccz_gate(2, 3, 4),
        ("H", (3,), Fraction(0)),
        *_expand_ccz_gate(0, 1, 3),
        ("H", (3,), Fraction(0)),
        *_expand_ccz_gate(2, 3, 4),
        ("H", (4,), Fraction(0)),
    ]
    tof3_opt = phase_teleport_optimize(5, tof3)
    assert _count_non_clifford_gates(tof3) == 21
    assert _count_non_clifford_gates(tof3_opt) == 15
    assert _extract_cnot_pairs(tof3_opt) == _extract_cnot_pairs(tof3)
    _assert_unitary_equivalent(
        _compute_circuit_unitary(5, tof3),
        _compute_circuit_unitary(5, tof3_opt),
    )

    # 2) Hadamard-rich mod5_4 benchmark (arXiv:1903.10477 Table 1: 28 T-gates -> 8 T-gates).
    mod5_4: list[Gate] = [
        ("H", (4,), Fraction(0)),
        ("RZ", (4,), Fraction(1)),
        ("H", (4,), Fraction(0)),
        ("H", (4,), Fraction(0)),
        *_expand_ccz_gate(0, 3, 4),
        *_expand_ccz_gate(2, 3, 4),
        ("H", (4,), Fraction(0)),
        ("CNOT", (3, 4), Fraction(0)),
        ("H", (4,), Fraction(0)),
        *_expand_ccz_gate(1, 2, 4),
        ("H", (4,), Fraction(0)),
        ("CNOT", (2, 4), Fraction(0)),
        ("H", (4,), Fraction(0)),
        *_expand_ccz_gate(0, 1, 4),
        ("H", (4,), Fraction(0)),
        ("CNOT", (1, 4), Fraction(0)),
        ("CNOT", (0, 4), Fraction(0)),
    ]
    mod5_4_opt = phase_teleport_optimize(5, mod5_4)
    assert _count_non_clifford_gates(mod5_4) == 28
    assert _count_non_clifford_gates(mod5_4_opt) == 8
    assert _extract_cnot_pairs(mod5_4_opt) == _extract_cnot_pairs(mod5_4)
    _assert_unitary_equivalent(
        _compute_circuit_unitary(5, mod5_4),
        _compute_circuit_unitary(5, mod5_4_opt),
    )

    # 3) 25 random 4-qubit Clifford+T circuits with interleaved Hadamard barriers.
    rng = np.random.default_rng(42)
    for _ in range(25):
        random_circuit: list[Gate] = []
        for _ in range(36):
            draw = int(rng.integers(0, 10))
            if draw < 4:
                q0, q1 = rng.choice(4, size=2, replace=False)
                random_circuit.append(("CNOT", (int(q0), int(q1)), Fraction(0)))
            elif draw < 6:
                random_circuit.append(("H", (int(rng.integers(0, 4)),), Fraction(0)))
            else:
                angle = (Fraction(1, 4), Fraction(7, 4), Fraction(1, 2))[int(rng.integers(0, 3))]
                random_circuit.append(("RZ", (int(rng.integers(0, 4)),), angle))
        optimized = phase_teleport_optimize(4, random_circuit)
        assert _extract_cnot_pairs(optimized) == _extract_cnot_pairs(random_circuit)
        _assert_unitary_equivalent(
            _compute_circuit_unitary(4, random_circuit),
            _compute_circuit_unitary(4, optimized),
        )

    # 4) Falsification counterexample: distinct-parity Hadamard-free slice yields zero reduction
    # and type-checks cleanly as a heterogeneous sequence via Sequence[Gate].
    distinct_parity_slice = [
        ("RZ", (0,), Fraction(1, 4)),
        ("CNOT", (0, 1), Fraction(0)),
        ("RZ", (1,), Fraction(1, 4)),
        ("CNOT", (1, 2), Fraction(0)),
        ("RZ", (2,), Fraction(1, 4)),
    ]
    assert _count_non_clifford_gates(phase_teleport_optimize(3, distinct_parity_slice)) == 3

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(f"ZX teleportation probe passed in {elapsed_ms:.1f} ms (tof_3 21->15, mod5_4 28->8)")


def _expand_ccz_gate(control_a: int, control_b: int, target: int) -> list[Gate]:
    """Return standard 7-T, 6-CNOT Clifford+T decomposition of `CCZ`."""
    pos_t = Fraction(1, 4)
    neg_t = Fraction(7, 4)
    return [
        ("CNOT", (control_b, target), Fraction(0)),
        ("RZ", (target,), neg_t),
        ("CNOT", (control_a, target), Fraction(0)),
        ("RZ", (target,), pos_t),
        ("CNOT", (control_b, target), Fraction(0)),
        ("RZ", (target,), neg_t),
        ("CNOT", (control_a, target), Fraction(0)),
        ("RZ", (control_b,), pos_t),
        ("RZ", (target,), pos_t),
        ("CNOT", (control_a, control_b), Fraction(0)),
        ("RZ", (control_a,), pos_t),
        ("RZ", (control_b,), neg_t),
        ("CNOT", (control_a, control_b), Fraction(0)),
    ]


def _compute_circuit_unitary(num_qubits: int, gates: Sequence[Gate]) -> np.ndarray:
    """Contract circuit gates into an exact `2^n x 2^n` unitary matrix."""
    tensor = np.eye(1 << num_qubits, dtype=np.complex128).reshape([2] * (2 * num_qubits))
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    cnot = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=np.complex128,
    ).reshape(2, 2, 2, 2)

    for op_name, qubits, angle in gates:
        if op_name == "H":
            q = qubits[0]
            tensor = np.moveaxis(np.tensordot(hadamard, tensor, axes=([1], [q])), 0, q)
        elif op_name == "RZ":
            q = qubits[0]
            rz = np.array(
                [[1.0, 0.0], [0.0, np.exp(1j * np.pi * float(angle))]],
                dtype=np.complex128,
            )
            tensor = np.moveaxis(np.tensordot(rz, tensor, axes=([1], [q])), 0, q)
        elif op_name == "CNOT":
            control, target = qubits
            tensor = np.tensordot(cnot, tensor, axes=([2, 3], [control, target]))
            permutation = [0] * (2 * num_qubits)
            permutation[control] = 0
            permutation[target] = 1
            remaining_axes = [ax for ax in range(2 * num_qubits) if ax not in (control, target)]
            for src_axis, dst_axis in zip(
                range(2, 2 * num_qubits),
                remaining_axes,
                strict=True,
            ):
                permutation[dst_axis] = src_axis
            tensor = np.transpose(tensor, permutation)
    return tensor.reshape(1 << num_qubits, 1 << num_qubits)


def _assert_unitary_equivalent(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    atol: float = 1e-10,
) -> None:
    """Assert `reference^dagger @ candidate == e^{i phi} I` within Frobenius tolerance `atol`."""
    product = reference.conj().T @ candidate
    phase_factor = product[0, 0]
    assert abs(abs(phase_factor) - 1.0) < atol
    identity_scaled = phase_factor * np.eye(reference.shape[0])
    frobenius_error = float(np.linalg.norm(product - identity_scaled, ord="fro"))
    assert frobenius_error < atol, f"Unitary mismatch: {frobenius_error:.3e}"


def _count_non_clifford_gates(gates: Sequence[Gate]) -> int:
    return sum(
        1 for op_name, _, angle in gates if op_name == "RZ" and not is_clifford_phase(angle)
    )


def _extract_cnot_pairs(gates: Sequence[Gate]) -> list[tuple[int, ...]]:
    return [qubits for op_name, qubits, _ in gates if op_name == "CNOT"]


if __name__ == "__main__":
    run_verification_probe()
