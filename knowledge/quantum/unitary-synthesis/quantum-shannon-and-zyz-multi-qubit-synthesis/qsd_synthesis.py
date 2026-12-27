# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Quantum Shannon Decomposition (QSD) with pure-NumPy CSD, Walsh-Gray multiplexers, and 2q KAK.

Synthesis flow:
    2^n x 2^n unitary U --> cosine_sine_decompose (single-SVD orthogonal completion)
                        --> opt_a1 middle-multiplexer CZ absorption + Walsh-Gray multiplexers
                        --> opt_a2 2-CNOT up-to-diagonal leaf rollover (20 / 100 CNOTs at 3q / 4q)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Gate",
    "QsdSynthesisResult",
    "cosine_sine_decompose",
    "decompose_2q_up_to_diagonal",
    "demultiplex_pair",
    "simulate_unitary",
    "synthesize_qsd",
    "walsh_gray_multiplexer",
]

Gate = tuple[str, tuple[int, ...], float]
_TreeToken = tuple[str, int, int, np.ndarray] | Gate

_I2 = np.eye(2, dtype=np.complex128)
_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_MAGIC = np.array(
    [[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]],
    dtype=np.complex128,
) / np.sqrt(2.0)


@dataclass(frozen=True, slots=True)
class QsdSynthesisResult:
    """Synthesized multi-qubit circuit and CNOT cost summary."""

    num_qubits: int
    cnot_count: int
    gates: tuple[Gate, ...]


def synthesize_qsd(
    unitary: np.ndarray,
    *,
    use_kak_leaves: bool = True,
    absorb_diagonals: bool = True,
    atol: float = 1e-11,
) -> QsdSynthesisResult:
    """Synthesize a 2^n x 2^n unitary into {RZ, RY, CNOT} gates via recursive QSD.

    Flow:
        validate 2^n x 2^n shape --> _qsd_tree (CSD + opt_a1 CZ-absorbed middle multiplexer)
                                 --> opt_a2 2-CNOT diagonal rollover across bottom 2q leaves

    Achieves <= 20 CNOTs on 3-qubit unitaries and <= 100 CNOTs on 4-qubit unitaries when
    `use_kak_leaves=True` and `absorb_diagonals=True`.
    """
    dim = int(unitary.shape[0])
    num_qubits = round(float(np.log2(dim)))
    if unitary.shape != (1 << num_qubits, 1 << num_qubits):
        raise ValueError(f"Expected 2^n x 2^n unitary, got {unitary.shape}.")
    qubits = list(range(num_qubits))
    enable_opt = use_kak_leaves and absorb_diagonals and num_qubits >= 3
    if not enable_opt:
        raw_gates = _qsd_unrolled(qubits, unitary, use_kak_leaves=use_kak_leaves, atol=atol)
    else:
        tokens = _qsd_opt_tree(qubits, unitary, atol=atol)
        raw_gates = _rollover_leaf_diagonals(tokens, atol=atol)
    return QsdSynthesisResult(
        num_qubits=num_qubits,
        cnot_count=sum(1 for op, _, _ in raw_gates if op == "CNOT"),
        gates=tuple(raw_gates),
    )


def cosine_sine_decompose(
    unitary: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy CSD safe across degenerate, zero, and unit singular values."""
    half = unitary.shape[0] // 2
    u00, u01 = unitary[:half, :half], unitary[:half, half:]
    u10, u11 = unitary[half:, :half], unitary[half:, half:]

    l0, c_vals, r0h = np.linalg.svd(u00)
    c_vals = np.clip(c_vals, 0.0, 1.0)
    r0 = r0h.conj().T
    q10 = u10 @ r0
    s_vals = np.sqrt(np.maximum(0.0, 1.0 - c_vals * c_vals))

    active = s_vals > 1e-12
    l1 = np.zeros((half, half), dtype=np.complex128)
    if np.any(active):
        l1[:, active] = q10[:, active] / s_vals[active]
    if not np.all(active):
        proj = np.eye(half, dtype=np.complex128) - (
            l1[:, active] @ l1[:, active].conj().T if np.any(active) else 0.0
        )
        u_comp, _, _ = np.linalg.svd(proj)
        l1[:, ~active] = u_comp[:, : int(np.sum(~active))]

    r1h = -np.diag(s_vals) @ (l0.conj().T @ u01) + np.diag(c_vals) @ (l1.conj().T @ u11)
    ry_angles = 2.0 * np.arctan2(s_vals, c_vals)
    return l0, l1, ry_angles, r0h, r1h


def demultiplex_pair(u0: np.ndarray, u1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Factor diag(u0, u1) = (I_2 x V) @ Multiplexed_Rz(phi) @ (I_2 x W)."""
    prod = u0 @ u1.conj().T
    herm_re = 0.5 * (prod + prod.conj().T)
    herm_im = -0.5j * (prod - prod.conj().T)
    _, v_mat = np.linalg.eigh(herm_re + 0.718281828 * herm_im)
    diag_sq = np.diag(v_mat.conj().T @ prod @ v_mat)
    rz_angles = -np.angle(diag_sq)
    d_mat = np.diag(np.exp(-0.5j * rz_angles))
    w_mat = d_mat @ v_mat.conj().T @ u1
    return v_mat, rz_angles, w_mat


def decompose_2q_up_to_diagonal(
    u_4x4: np.ndarray,
    *,
    atol: float = 1e-9,
) -> tuple[np.ndarray, list[Gate]]:
    """Factor U in U(4) as `diag_carry @ V_2cx` where `V_2cx` uses at most 2 CNOTs."""
    det_u = np.linalg.det(u_4x4)
    phase = np.exp(0.25j * np.angle(det_u))
    su4 = u_4x4 / phase
    u_m = _MAGIC.conj().T @ su4 @ _MAGIC
    row_sq = np.sum(u_m * u_m, axis=1)
    a_sum = row_sq[0] + row_sq[3]
    b_sum = row_sq[1] + row_sq[2]
    gamma = 0.5 * float(np.arctan2(a_sum.imag + b_sum.imag, a_sum.real - b_sum.real))
    delta = phase * np.diag(
        [
            np.exp(1.0j * gamma),
            np.exp(-1.0j * gamma),
            np.exp(-1.0j * gamma),
            np.exp(1.0j * gamma),
        ]
    )
    w_2cx = delta.conj().T @ u_4x4
    gates_2cx = _synthesize_2q_kak_leaf(0, 1, w_2cx, atol=atol)
    v_mat = simulate_unitary(2, gates_2cx)
    diag_exact = np.diag(np.diag(u_4x4 @ v_mat.conj().T))
    return diag_exact, gates_2cx


def walsh_gray_multiplexer(
    axis: str,
    target_q: int,
    control_qs: Sequence[int],
    angles: np.ndarray,
    *,
    omit_final_cnot: bool = False,
    atol: float = 1e-11,
) -> list[Gate]:
    """Synthesize uniformly controlled R_axis(angles) via reflected Gray-code CNOTs."""
    num_ctrls = len(control_qs)
    if num_ctrls == 0:
        return [(axis, (target_q,), float(angles[0]))] if abs(angles[0]) > atol else []
    if np.all(np.abs(angles) <= atol) and not omit_final_cnot:
        return []

    dim = 1 << num_ctrls
    gray = [idx ^ (idx >> 1) for idx in range(dim)]
    sign_matrix = np.ones((dim, dim), dtype=np.float64)
    for row in range(dim):
        for col in range(dim):
            if (row & gray[col]).bit_count() & 1:
                sign_matrix[row, col] = -1.0
    alphas = (sign_matrix.T @ angles) / float(dim)

    gates: list[Gate] = []
    for step in range(dim):
        if abs(alphas[step]) > atol:
            gates.append((axis, (target_q,), float(alphas[step])))
        if omit_final_cnot and step == dim - 1:
            continue
        diff_bit = gray[step] ^ gray[(step + 1) % dim]
        bit_pos = round(float(np.log2(diff_bit)))
        ctrl_q = control_qs[num_ctrls - 1 - bit_pos]
        gates.append(("CNOT", (ctrl_q, target_q), 0.0))
    return gates


def simulate_unitary(num_qubits: int, gates: Sequence[Gate]) -> np.ndarray:
    """Contract an n-qubit {RZ, RY, CNOT} circuit into its 2^n x 2^n unitary matrix."""
    tensor = np.eye(1 << num_qubits, dtype=np.complex128).reshape([2] * (2 * num_qubits))
    cnot = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128
    ).reshape(2, 2, 2, 2)
    for op, qs, ang in gates:
        if op == "RZ":
            g = _rz(ang)
            tensor = np.moveaxis(np.tensordot(g, tensor, axes=([1], [qs[0]])), 0, qs[0])
        elif op == "RY":
            g = _ry(ang)
            tensor = np.moveaxis(np.tensordot(g, tensor, axes=([1], [qs[0]])), 0, qs[0])
        elif op == "CNOT":
            c, tg = qs
            tensor = np.tensordot(cnot, tensor, axes=([2, 3], [c, tg]))
            perm = [0] * (2 * num_qubits)
            perm[c], perm[tg] = 0, 1
            rem = [ax for ax in range(2 * num_qubits) if ax not in (c, tg)]
            for src, dst in zip(range(2, 2 * num_qubits), rem, strict=True):
                perm[dst] = src
            tensor = np.transpose(tensor, perm)
    return tensor.reshape(1 << num_qubits, 1 << num_qubits)


def _qsd_opt_tree(qubits: list[int], unitary: np.ndarray, *, atol: float) -> list[_TreeToken]:
    if len(qubits) == 2:
        return [("LEAF2Q", qubits[0], qubits[1], unitary)]

    l0, l1, ry_angles, r0h, r1h = cosine_sine_decompose(unitary)
    has_middle_ry = bool(np.any(np.abs(ry_angles) > atol))
    half_m = 1 << (len(qubits) - 2)
    z_c0 = np.diag([1.0] * half_m + [-1.0] * half_m).astype(np.complex128)
    vr, rz_right, wr = demultiplex_pair(r0h, r1h)
    vl, rz_left, wl = demultiplex_pair(l0 @ z_c0 if has_middle_ry else l0, l1)
    q_top, q_rest = qubits[0], qubits[1:]

    tokens: list[_TreeToken] = []
    tokens.extend(_qsd_opt_tree(q_rest, wr, atol=atol))
    tokens.extend(walsh_gray_multiplexer("RZ", q_top, q_rest, rz_right, atol=atol))
    tokens.extend(_qsd_opt_tree(q_rest, vr, atol=atol))
    if has_middle_ry:
        tokens.append(("RZ", (q_top,), -0.5 * math.pi))
        tokens.append(("RY", (q_top,), -0.5 * math.pi))
        tokens.extend(
            walsh_gray_multiplexer(
                "RZ", q_top, q_rest, ry_angles, omit_final_cnot=True, atol=atol
            )
        )
        tokens.append(("RY", (q_top,), 0.5 * math.pi))
        tokens.append(("RZ", (q_top,), 0.5 * math.pi))
    tokens.extend(_qsd_opt_tree(q_rest, wl, atol=atol))
    tokens.extend(walsh_gray_multiplexer("RZ", q_top, q_rest, rz_left, atol=atol))
    tokens.extend(_qsd_opt_tree(q_rest, vl, atol=atol))
    return tokens


def _rollover_leaf_diagonals(tokens: Sequence[_TreeToken], *, atol: float) -> list[Gate]:
    leaf_positions = [idx for idx, tok in enumerate(tokens) if len(tok) == 4]
    carry = np.eye(4, dtype=np.complex128)
    gates: list[Gate] = []
    for idx, tok in enumerate(tokens):
        if len(tok) == 3:
            gates.append(tok)
            continue
        _, q0, q1, mat = tok
        eff_mat = mat @ carry
        if idx != leaf_positions[-1]:
            carry, local_gates = decompose_2q_up_to_diagonal(eff_mat, atol=max(atol, 1e-9))
            qmap = {0: q0, 1: q1}
            gates.extend((op, tuple(qmap[q] for q in qs), ang) for op, qs, ang in local_gates)
        else:
            gates.extend(_synthesize_2q_kak_leaf(q0, q1, eff_mat, atol=max(atol, 1e-9)))
            carry = np.eye(4, dtype=np.complex128)
    return gates


def _qsd_unrolled(
    qubits: list[int],
    unitary: np.ndarray,
    *,
    use_kak_leaves: bool,
    atol: float,
) -> list[Gate]:
    if len(qubits) == 1:
        return _emit_1q_zyz(qubits[0], unitary, atol=atol)
    if len(qubits) == 2 and use_kak_leaves:
        return _synthesize_2q_kak_leaf(qubits[0], qubits[1], unitary, atol=max(atol, 1e-9))

    l0, l1, ry_angles, r0h, r1h = cosine_sine_decompose(unitary)
    vr, rz_right, wr = demultiplex_pair(r0h, r1h)
    vl, rz_left, wl = demultiplex_pair(l0, l1)
    q_top, q_rest = qubits[0], qubits[1:]

    gates: list[Gate] = []
    gates.extend(_qsd_unrolled(q_rest, wr, use_kak_leaves=use_kak_leaves, atol=atol))
    gates.extend(walsh_gray_multiplexer("RZ", q_top, q_rest, rz_right, atol=atol))
    gates.extend(_qsd_unrolled(q_rest, vr, use_kak_leaves=use_kak_leaves, atol=atol))
    gates.extend(walsh_gray_multiplexer("RY", q_top, q_rest, ry_angles, atol=atol))
    gates.extend(_qsd_unrolled(q_rest, wl, use_kak_leaves=use_kak_leaves, atol=atol))
    gates.extend(walsh_gray_multiplexer("RZ", q_top, q_rest, rz_left, atol=atol))
    gates.extend(_qsd_unrolled(q_rest, vl, use_kak_leaves=use_kak_leaves, atol=atol))
    return gates


def _emit_1q_zyz(qubit: int, u_2x2: np.ndarray, *, atol: float) -> list[Gate]:
    su2 = u_2x2 * np.exp(-0.5j * np.angle(np.linalg.det(u_2x2)))
    ch = float(np.clip(np.abs(su2[0, 0]), 0.0, 1.0))
    sh = float(np.clip(np.abs(su2[1, 0]), 0.0, 1.0))
    beta = 2.0 * float(np.arctan2(sh, ch))
    if sh < atol:
        alpha, gamma = 2.0 * float(np.angle(su2[1, 1])), 0.0
    elif ch < atol:
        alpha, gamma = 2.0 * float(np.angle(su2[1, 0])), 0.0
    else:
        sum_h, diff_h = -float(np.angle(su2[0, 0])), float(np.angle(su2[1, 0]))
        alpha, gamma = sum_h + diff_h, sum_h - diff_h
    out: list[Gate] = []
    if abs(gamma) > atol:
        out.append(("RZ", (qubit,), gamma))
    if abs(beta) > atol:
        out.append(("RY", (qubit,), beta))
    if abs(alpha) > atol:
        out.append(("RZ", (qubit,), alpha))
    return out


def _rx(theta: float) -> np.ndarray:
    c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
    return np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)


def _ry(theta: float) -> np.ndarray:
    c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _rz(theta: float) -> np.ndarray:
    return np.array(
        [[np.exp(-0.5j * theta), 0.0], [0.0, np.exp(0.5j * theta)]], dtype=np.complex128
    )


def _synthesize_2q_kak_leaf(q0: int, q1: int, u_4x4: np.ndarray, *, atol: float) -> list[Gate]:
    su4 = u_4x4 * np.exp(-0.25j * np.angle(np.linalg.det(u_4x4)))
    u_m = _MAGIC.conj().T @ su4 @ _MAGIC
    sym_p = u_m.T @ u_m
    _, eigvecs = np.linalg.eigh(
        0.5 * (sym_p.real + sym_p.real.T) + 0.718281828 * 0.5 * (sym_p.imag + sym_p.imag.T)
    )
    ortho_r = eigvecs.T.copy()
    if np.linalg.det(ortho_r) < 0.0:
        ortho_r[0, :] *= -1.0
    thetas = 0.5 * np.angle(np.diag(ortho_r @ sym_p @ ortho_r.T))
    thetas[3] = -(thetas[0] + thetas[1] + thetas[2])
    ortho_l = (u_m @ ortho_r.T @ np.diag(np.exp(-1.0j * thetas))).real
    if np.linalg.det(ortho_l) < 0.0:
        thetas[3] += np.pi
        ortho_l = (u_m @ ortho_r.T @ np.diag(np.exp(-1.0j * thetas))).real

    coords = [
        0.25 * float(thetas[0] + thetas[1] - thetas[2] - thetas[3]),
        0.25 * float(-thetas[0] + thetas[1] - thetas[2] + thetas[3]),
        0.25 * float(thetas[0] - thetas[1] - thetas[2] + thetas[3]),
    ]

    def unkron(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u_s, s_v, vh_s = np.linalg.svd(mat.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4))
        fa = (np.sqrt(s_v[0]) * u_s[:, 0]).reshape(2, 2)
        fb = (np.sqrt(s_v[0]) * vh_s[0, :]).reshape(2, 2)
        det_a, det_b = np.linalg.det(fa), np.linalg.det(fb)
        fa = fa / np.sqrt(det_a) if abs(det_a) > 1e-15 else _I2.copy()
        fb = fb / np.sqrt(det_b) if abs(det_b) > 1e-15 else _I2.copy()
        if np.trace(np.kron(fa, fb).conj().T @ mat).real < 0.0:
            fa = -fa
        return fa, fb

    lq0, lq1 = unkron(_MAGIC @ ortho_l @ _MAGIC.conj().T)
    rq0, rq1 = unkron(_MAGIC @ ortho_r @ _MAGIC.conj().T)

    paulis = (_X, _Y, _Z)
    for axis in range(3):
        while coords[axis] > 0.25 * math.pi + atol:
            coords[axis] -= 0.5 * math.pi
            rq0, rq1 = (-1.0j * paulis[axis]) @ rq0, (-1.0j * paulis[axis]) @ rq1
        while coords[axis] <= -0.25 * math.pi + atol:
            coords[axis] += 0.5 * math.pi
            rq0, rq1 = (1.0j * paulis[axis]) @ rq0, (1.0j * paulis[axis]) @ rq1

    swaps = (
        (0, 2, np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)),
        (0, 1, _rz(0.5 * math.pi)),
        (1, 2, _rx(0.5 * math.pi)),
    )
    improved = True
    while improved:
        improved = False
        for i_ax, j_ax, basis_u in swaps:
            if abs(coords[i_ax]) + atol < abs(coords[j_ax]):
                coords[i_ax], coords[j_ax] = coords[j_ax], coords[i_ax]
                lq0, lq1 = lq0 @ basis_u.conj().T, lq1 @ basis_u.conj().T
                rq0, rq1 = basis_u @ rq0, basis_u @ rq1
                improved = True

    a, b, c = coords[0], coords[1], coords[2]
    if abs(a) <= atol and abs(b) <= atol and abs(c) <= atol:
        return [*_emit_1q_zyz(q0, lq0 @ rq0, atol=atol), *_emit_1q_zyz(q1, lq1 @ rq1, atol=atol)]

    if abs(c) <= atol:
        if abs(a - 0.25 * math.pi) <= atol and abs(b) <= atol:
            had = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
            return [
                *_emit_1q_zyz(q0, had @ rq0, atol=atol),
                *_emit_1q_zyz(q1, rq1, atol=atol),
                ("CNOT", (q0, q1), 0.0),
                *_emit_1q_zyz(q0, lq0 @ had @ _rz(-0.5 * math.pi), atol=atol),
                *_emit_1q_zyz(q1, lq1 @ _rx(-0.5 * math.pi), atol=atol),
            ]
        rx_pos, rx_neg = _rx(0.5 * math.pi), _rx(-0.5 * math.pi)
        return [
            *_emit_1q_zyz(q0, rx_neg @ rq0, atol=atol),
            *_emit_1q_zyz(q1, rx_neg @ rq1, atol=atol),
            ("CNOT", (q0, q1), 0.0),
            *_emit_1q_zyz(q0, _rx(-2.0 * a), atol=atol),
            *_emit_1q_zyz(q1, _rz(-2.0 * b), atol=atol),
            ("CNOT", (q0, q1), 0.0),
            *_emit_1q_zyz(q0, lq0 @ rx_pos, atol=atol),
            *_emit_1q_zyz(q1, lq1 @ rx_pos, atol=atol),
        ]

    gates: list[Gate] = []
    gates.extend(_emit_1q_zyz(q0, rq0, atol=atol))
    gates.extend(_emit_1q_zyz(q1, _rz(-0.5 * math.pi) @ rq1, atol=atol))
    gates.append(("CNOT", (q1, q0), 0.0))
    gates.append(("RZ", (q0,), -(2.0 * c - 0.5 * math.pi)))
    gates.append(("RY", (q1,), -(0.5 * math.pi - 2.0 * a)))
    gates.append(("CNOT", (q0, q1), 0.0))
    gates.append(("RY", (q1,), -(2.0 * b - 0.5 * math.pi)))
    gates.append(("CNOT", (q1, q0), 0.0))
    gates.extend(_emit_1q_zyz(q0, lq0 @ _rz(0.5 * math.pi), atol=atol))
    gates.extend(_emit_1q_zyz(q1, lq1, atol=atol))
    return gates
