# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Exact SU(4) Cartan KAK decomposition into minimal 0, 1, 2, or 3 CNOT circuits.

Synthesis flow:
    4x4 U --> SU(4) normalize --> Magic-basis P = U_M^T U_M --> eigh(Re P + gamma Im P)
          --> _canonicalize_weyl_chamber (a, b, c) --> _emit_minimal_cnot_circuit + ZYZ 1q
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Gate",
    "KakDecomposition",
    "assert_unitary_equivalent",
    "decompose_su4_kak",
    "rx_matrix",
    "ry_matrix",
    "rz_matrix",
    "simulate_two_qubit_circuit",
    "weyl_matrix",
    "zyz_euler_angles",
]

Gate = tuple[str, tuple[int, ...], float]

_I2 = np.eye(2, dtype=np.complex128)
_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_MAGIC = np.array(
    [
        [1.0, 0.0, 0.0, 1.0j],
        [0.0, 1.0j, 1.0, 0.0],
        [0.0, 1.0j, -1.0, 0.0],
        [1.0, 0.0, 0.0, -1.0j],
    ],
    dtype=np.complex128,
) / np.sqrt(2.0)


@dataclass(frozen=True, slots=True)
class KakDecomposition:
    """Factored SU(4) decomposition U = global_phase * (a0 x a1) @ N(a, b, c) @ (b0 x b1)."""

    a: float
    b: float
    c: float
    left_q0: np.ndarray
    left_q1: np.ndarray
    right_q0: np.ndarray
    right_q1: np.ndarray
    cnot_count: int
    gates: tuple[Gate, ...]


def decompose_su4_kak(unitary_4x4: np.ndarray, *, atol: float = 1e-9) -> KakDecomposition:
    """Decompose any 4x4 unitary matrix into minimal 0, 1, 2, or 3 CNOT gates.

    Flow:
        normalize det=1 --> Magic-basis U_M --> eigh(Re(U_M^T U_M) + gamma Im(U_M^T U_M))
                        --> unfactor SU(2) x SU(2) --> _canonicalize_weyl_chamber
                        --> _emit_minimal_cnot_circuit (0, 1, 2, or 3 CNOT stratum)

    Called on maximal 2-qubit superblocks, QSD 2-qubit leaves, and post-routing SWAP pairs.
    """
    det_u = np.linalg.det(unitary_4x4)
    su4 = unitary_4x4 * np.exp(-0.25j * np.angle(det_u))
    u_magic = _MAGIC.conj().T @ su4 @ _MAGIC

    sym_prod = u_magic.T @ u_magic
    real_part = 0.5 * (sym_prod.real + sym_prod.real.T)
    imag_part = 0.5 * (sym_prod.imag + sym_prod.imag.T)
    _, eigvecs = np.linalg.eigh(real_part + 0.718281828 * imag_part)
    ortho_right = eigvecs.T.copy()
    if np.linalg.det(ortho_right) < 0.0:
        ortho_right[0, :] *= -1.0

    diag_sq = np.diag(ortho_right @ sym_prod @ ortho_right.T)
    thetas = 0.5 * np.angle(diag_sq)
    thetas[3] = -(thetas[0] + thetas[1] + thetas[2])

    ortho_left = (u_magic @ ortho_right.T @ np.diag(np.exp(-1.0j * thetas))).real
    if np.linalg.det(ortho_left) < 0.0:
        thetas[3] += np.pi
        ortho_left = (u_magic @ ortho_right.T @ np.diag(np.exp(-1.0j * thetas))).real

    a = 0.25 * float(thetas[0] + thetas[1] - thetas[2] - thetas[3])
    b = 0.25 * float(-thetas[0] + thetas[1] - thetas[2] + thetas[3])
    c = 0.25 * float(thetas[0] - thetas[1] - thetas[2] + thetas[3])

    left_q0, left_q1 = _unfactor_kronecker_su2(_MAGIC @ ortho_left @ _MAGIC.conj().T)
    right_q0, right_q1 = _unfactor_kronecker_su2(_MAGIC @ ortho_right @ _MAGIC.conj().T)

    a, b, c, left_q0, left_q1, right_q0, right_q1 = _canonicalize_weyl_chamber(
        a, b, c, left_q0, left_q1, right_q0, right_q1, atol=atol
    )
    gates, cnot_count = _emit_minimal_cnot_circuit(
        a, b, c, left_q0, left_q1, right_q0, right_q1, atol=atol
    )
    return KakDecomposition(
        a=a,
        b=b,
        c=c,
        left_q0=left_q0,
        left_q1=left_q1,
        right_q0=right_q0,
        right_q1=right_q1,
        cnot_count=cnot_count,
        gates=tuple(gates),
    )


def rx_matrix(theta: float) -> np.ndarray:
    """Return single-qubit OpenQASM Rx(theta) = exp(-i theta X / 2)."""
    half = 0.5 * theta
    return np.array(
        [[np.cos(half), -1.0j * np.sin(half)], [-1.0j * np.sin(half), np.cos(half)]],
        dtype=np.complex128,
    )


def ry_matrix(theta: float) -> np.ndarray:
    """Return single-qubit OpenQASM Ry(theta) = exp(-i theta Y / 2)."""
    half = 0.5 * theta
    return np.array(
        [[np.cos(half), -np.sin(half)], [np.sin(half), np.cos(half)]],
        dtype=np.complex128,
    )


def rz_matrix(theta: float) -> np.ndarray:
    """Return single-qubit OpenQASM Rz(theta) = exp(-i theta Z / 2)."""
    half = 0.5 * theta
    return np.array(
        [[np.exp(-1.0j * half), 0.0], [0.0, np.exp(1.0j * half)]],
        dtype=np.complex128,
    )


def weyl_matrix(a: float, b: float, c: float) -> np.ndarray:
    """Return exact canonical interaction exp(i * (a XX + b YY + c ZZ))."""
    phases = np.exp(
        1.0j
        * np.array(
            [a - b + c, a + b - c, -a - b - c, -a + b + c],
            dtype=np.float64,
        )
    )
    return _MAGIC @ np.diag(phases) @ _MAGIC.conj().T


def zyz_euler_angles(unitary_2x2: np.ndarray, *, atol: float = 1e-12) -> tuple[float, float, float]:
    """Factor U in U(2) as e^{i phi} Rz(alpha) @ Ry(beta) @ Rz(gamma)."""
    det_val = np.linalg.det(unitary_2x2)
    su2 = unitary_2x2 * np.exp(-0.5j * np.angle(det_val))
    cos_half = float(np.clip(np.abs(su2[0, 0]), 0.0, 1.0))
    sin_half = float(np.clip(np.abs(su2[1, 0]), 0.0, 1.0))
    beta = 2.0 * float(np.arctan2(sin_half, cos_half))
    if sin_half < atol:
        return 2.0 * float(np.angle(su2[1, 1])), 0.0, 0.0
    if cos_half < atol:
        return 2.0 * float(np.angle(su2[1, 0])), np.pi, 0.0
    sum_half = -float(np.angle(su2[0, 0]))
    diff_half = float(np.angle(su2[1, 0]))
    return sum_half + diff_half, beta, sum_half - diff_half


def simulate_two_qubit_circuit(gates: Sequence[Gate]) -> np.ndarray:
    """Evaluate a left-to-right 2-qubit gate sequence into its 4x4 unitary matrix."""
    cnot_01 = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=np.complex128,
    )
    cnot_10 = np.array(
        [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]],
        dtype=np.complex128,
    )
    unitary = np.eye(4, dtype=np.complex128)
    for op_name, qubits, angle in gates:
        if op_name == "RZ":
            single = rz_matrix(angle)
            step = np.kron(single, _I2) if qubits[0] == 0 else np.kron(_I2, single)
        elif op_name == "RY":
            single = ry_matrix(angle)
            step = np.kron(single, _I2) if qubits[0] == 0 else np.kron(_I2, single)
        elif op_name == "CNOT":
            step = cnot_01 if qubits == (0, 1) else cnot_10
        else:
            raise ValueError(f"Unsupported gate {op_name!r}.")
        unitary = step @ unitary
    return unitary


def assert_unitary_equivalent(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    atol: float = 1e-10,
) -> None:
    """Assert U^dagger V = e^{i phi} I_4 up to global phase."""
    product = reference.conj().T @ candidate
    phase = product[0, 0]
    assert abs(abs(phase) - 1.0) < atol
    err = np.linalg.norm(product - phase * np.eye(4), ord="fro")
    assert err < atol, f"Frobenius mismatch: {err:.3e}"


def _unfactor_kronecker_su2(kron_prod: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reshaped = kron_prod.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    u_svd, singular_vals, vh_svd = np.linalg.svd(reshaped)
    factor_a = (np.sqrt(singular_vals[0]) * u_svd[:, 0]).reshape(2, 2)
    factor_b = (np.sqrt(singular_vals[0]) * vh_svd[0, :]).reshape(2, 2)
    det_a = np.linalg.det(factor_a)
    det_b = np.linalg.det(factor_b)
    factor_a = (
        factor_a / np.sqrt(det_a) if abs(det_a) > 1e-15 else np.eye(2, dtype=np.complex128)
    )
    factor_b = (
        factor_b / np.sqrt(det_b) if abs(det_b) > 1e-15 else np.eye(2, dtype=np.complex128)
    )
    if np.trace((np.kron(factor_a, factor_b)).conj().T @ kron_prod).real < 0.0:
        factor_a = -factor_a
    return factor_a, factor_b


def _canonicalize_weyl_chamber(
    a: float,
    b: float,
    c: float,
    left_q0: np.ndarray,
    left_q1: np.ndarray,
    right_q0: np.ndarray,
    right_q1: np.ndarray,
    *,
    atol: float,
) -> tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    paulis = (_X, _Y, _Z)
    coords = [a, b, c]
    for axis in range(3):
        while coords[axis] > 0.25 * np.pi + atol:
            coords[axis] -= 0.5 * np.pi
            right_q0 = (-1.0j * paulis[axis]) @ right_q0
            right_q1 = (-1.0j * paulis[axis]) @ right_q1
        while coords[axis] <= -0.25 * np.pi + atol:
            coords[axis] += 0.5 * np.pi
            right_q0 = (1.0j * paulis[axis]) @ right_q0
            right_q1 = (1.0j * paulis[axis]) @ right_q1

    neg_axes = [idx for idx in range(3) if coords[idx] < -atol]
    while len(neg_axes) >= 2:
        keep_axis = 3 - neg_axes[0] - neg_axes[1]
        coords[neg_axes[0]] = -coords[neg_axes[0]]
        coords[neg_axes[1]] = -coords[neg_axes[1]]
        pauli = 1.0j * paulis[keep_axis]
        left_q0 = left_q0 @ pauli.conj().T
        right_q0 = pauli @ right_q0
        neg_axes = [idx for idx in range(3) if coords[idx] < -atol]

    swaps = (
        (0, 2, np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)),
        (0, 1, rz_matrix(0.5 * np.pi)),
        (1, 2, rx_matrix(0.5 * np.pi)),
    )
    improved = True
    while improved:
        improved = False
        for i_ax, j_ax, basis_u in swaps:
            if abs(coords[i_ax]) + atol < abs(coords[j_ax]):
                coords[i_ax], coords[j_ax] = coords[j_ax], coords[i_ax]
                left_q0 = left_q0 @ basis_u.conj().T
                left_q1 = left_q1 @ basis_u.conj().T
                right_q0 = basis_u @ right_q0
                right_q1 = basis_u @ right_q1
                improved = True

    for i_ax, j_ax, k_ax in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        if coords[i_ax] < -atol and coords[j_ax] < -atol:
            coords[i_ax] = -coords[i_ax]
            coords[j_ax] = -coords[j_ax]
            pauli = 1.0j * paulis[k_ax]
            left_q0 = left_q0 @ pauli.conj().T
            right_q0 = pauli @ right_q0
    if coords[0] < -atol and coords[1] >= -atol:
        coords[0], coords[2] = -coords[0], -coords[2]
        pauli = 1.0j * _Y
        left_q0 = left_q0 @ pauli.conj().T
        right_q0 = pauli @ right_q0
    if coords[1] < -atol:
        coords[1], coords[2] = -coords[1], -coords[2]
        pauli = 1.0j * _X
        left_q0 = left_q0 @ pauli.conj().T
        right_q0 = pauli @ right_q0
    if abs(coords[0] - 0.25 * np.pi) <= atol and coords[2] < -atol:
        coords[0] -= 0.5 * np.pi
        right_q0, right_q1 = (-1.0j * _X) @ right_q0, (-1.0j * _X) @ right_q1
        coords[0], coords[2] = -coords[0], -coords[2]
        pauli = 1.0j * _Y
        left_q0 = left_q0 @ pauli.conj().T
        right_q0 = pauli @ right_q0

    for idx in range(3):
        if abs(coords[idx]) <= atol:
            coords[idx] = 0.0
    return coords[0], coords[1], coords[2], left_q0, left_q1, right_q0, right_q1


def _append_1q_zyz(gates: list[Gate], qubit: int, unitary_2x2: np.ndarray, *, atol: float) -> None:
    alpha, beta, gamma = zyz_euler_angles(unitary_2x2, atol=atol)
    if abs(gamma) > atol:
        gates.append(("RZ", (qubit,), gamma))
    if abs(beta) > atol:
        gates.append(("RY", (qubit,), beta))
    if abs(alpha) > atol:
        gates.append(("RZ", (qubit,), alpha))


def _emit_minimal_cnot_circuit(
    a: float,
    b: float,
    c: float,
    left_q0: np.ndarray,
    left_q1: np.ndarray,
    right_q0: np.ndarray,
    right_q1: np.ndarray,
    *,
    atol: float,
) -> tuple[list[Gate], int]:
    gates: list[Gate] = []
    if abs(a) <= atol and abs(b) <= atol and abs(c) <= atol:
        _append_1q_zyz(gates, 0, left_q0 @ right_q0, atol=atol)
        _append_1q_zyz(gates, 1, left_q1 @ right_q1, atol=atol)
        return gates, 0

    if abs(a - 0.25 * np.pi) <= atol and abs(b) <= atol and abs(c) <= atol:
        hadamard = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
        _append_1q_zyz(gates, 0, hadamard @ right_q0, atol=atol)
        _append_1q_zyz(gates, 1, right_q1, atol=atol)
        gates.append(("CNOT", (0, 1), 0.0))
        _append_1q_zyz(gates, 0, left_q0 @ hadamard @ rz_matrix(-0.5 * np.pi), atol=atol)
        _append_1q_zyz(gates, 1, left_q1 @ rx_matrix(-0.5 * np.pi), atol=atol)
        return gates, 1

    if abs(c) <= atol:
        rx_pos = rx_matrix(0.5 * np.pi)
        rx_neg = rx_matrix(-0.5 * np.pi)
        _append_1q_zyz(gates, 0, rx_neg @ right_q0, atol=atol)
        _append_1q_zyz(gates, 1, rx_neg @ right_q1, atol=atol)
        gates.append(("CNOT", (0, 1), 0.0))
        _append_1q_zyz(gates, 0, rx_matrix(-2.0 * a), atol=atol)
        _append_1q_zyz(gates, 1, rz_matrix(-2.0 * b), atol=atol)
        gates.append(("CNOT", (0, 1), 0.0))
        _append_1q_zyz(gates, 0, left_q0 @ rx_pos, atol=atol)
        _append_1q_zyz(gates, 1, left_q1 @ rx_pos, atol=atol)
        return gates, 2

    _append_1q_zyz(gates, 0, right_q0, atol=atol)
    _append_1q_zyz(gates, 1, rz_matrix(-0.5 * np.pi) @ right_q1, atol=atol)
    gates.append(("CNOT", (1, 0), 0.0))
    gates.append(("RZ", (0,), -(2.0 * c - 0.5 * np.pi)))
    gates.append(("RY", (1,), -(0.5 * np.pi - 2.0 * a)))
    gates.append(("CNOT", (0, 1), 0.0))
    gates.append(("RY", (1,), -(2.0 * b - 0.5 * np.pi)))
    gates.append(("CNOT", (1, 0), 0.0))
    _append_1q_zyz(gates, 0, left_q0 @ rz_matrix(0.5 * np.pi), atol=atol)
    _append_1q_zyz(gates, 1, left_q1, atol=atol)
    return gates, 3
