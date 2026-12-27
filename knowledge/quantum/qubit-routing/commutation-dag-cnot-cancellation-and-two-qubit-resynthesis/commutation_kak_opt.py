# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pauli-axis commutation cancellation and maximal two-qubit superblock KAK consolidation.

Optimization flow:
    gate sequence --> fixed-point _commutation_cancel_once (non-adjacent CNOT + RZ/RX fold)
                  --> _consolidate_maximal_2q_blocks (4x4 Magic-basis KAK <= 3 CNOTs)
                  --> trailing commutation sweep
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "CommutationOptResult",
    "Gate",
    "gate_wire_axis",
    "gates_commute",
    "optimize_commutation_and_2q_blocks",
    "simulate_circuit",
]

Gate = tuple[str, tuple[int, ...], float]

_MAGIC = np.array(
    [[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]],
    dtype=np.complex128,
) / np.sqrt(2.0)


@dataclass(frozen=True, slots=True)
class CommutationOptResult:
    """Optimized circuit statistics after commutation cancellation and 2q consolidation."""

    gates: tuple[Gate, ...]
    initial_cnots: int
    after_commutation_cnots: int
    final_cnots: int


def optimize_commutation_and_2q_blocks(
    num_qubits: int,
    gates: Sequence[Gate],
    *,
    consolidate_2q_kak: bool = True,
    atol: float = 1e-10,
) -> CommutationOptResult:
    """Run fixed-point Pauli commutation cancellation followed by 2q KAK block resynthesis.

    Flow:
        _commutation_cancel_once* --> optional _consolidate_maximal_2q_blocks
                                  --> _commutation_cancel_once* --> CommutationOptResult

    Called after phase teleportation and after hardware SWAP routing.
    """
    initial_cnots = sum(1 for op, _, _ in gates if op == "CNOT")
    current = list(gates)
    while True:
        current, changed = _commutation_cancel_once(current, atol=atol)
        if not changed:
            break
    comm_cnots = sum(1 for op, _, _ in current if op == "CNOT")

    if consolidate_2q_kak:
        current = _consolidate_maximal_2q_blocks(num_qubits, current, atol=atol)
        while True:
            current, changed = _commutation_cancel_once(current, atol=atol)
            if not changed:
                break

    final_cnots = sum(1 for op, _, _ in current if op == "CNOT")
    return CommutationOptResult(
        gates=tuple(current),
        initial_cnots=initial_cnots,
        after_commutation_cnots=comm_cnots,
        final_cnots=final_cnots,
    )


def gate_wire_axis(op_name: str, qubits: tuple[int, ...], wire: int) -> str:
    """Return local Pauli commutation axis ('Z', 'X', or 'BARRIER') of gate on `wire`."""
    if op_name == "RZ":
        return "Z"
    if op_name == "RX":
        return "X"
    if op_name == "CNOT":
        return "Z" if wire == qubits[0] else "X"
    return "BARRIER"


def gates_commute(gate_a: Gate, gate_b: Gate) -> bool:
    """Return True if `gate_a` and `gate_b` commute via shared-wire Pauli axes."""
    op_a, qs_a, _ = gate_a
    op_b, qs_b, _ = gate_b
    shared = set(qs_a) & set(qs_b)
    if not shared:
        return True
    for wire in shared:
        ax_a = gate_wire_axis(op_a, qs_a, wire)
        ax_b = gate_wire_axis(op_b, qs_b, wire)
        if ax_a == "BARRIER" or ax_b == "BARRIER" or ax_a != ax_b:
            return False
    return True


def simulate_circuit(num_qubits: int, gates: Sequence[Gate]) -> np.ndarray:
    """Contract an n-qubit {H, RZ, RX, RY, CNOT} circuit into its 2^n x 2^n unitary matrix."""
    tensor = np.eye(1 << num_qubits, dtype=np.complex128).reshape([2] * (2 * num_qubits))
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    cnot = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128
    ).reshape(2, 2, 2, 2)
    for op, qs, ang in gates:
        if op == "H":
            tensor = np.moveaxis(np.tensordot(hadamard, tensor, axes=([1], [qs[0]])), 0, qs[0])
        elif op == "RZ":
            g = np.array(
                [[np.exp(-0.5j * ang), 0.0], [0.0, np.exp(0.5j * ang)]], dtype=np.complex128
            )
            tensor = np.moveaxis(np.tensordot(g, tensor, axes=([1], [qs[0]])), 0, qs[0])
        elif op == "RX":
            c, s = np.cos(0.5 * ang), np.sin(0.5 * ang)
            g = np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)
            tensor = np.moveaxis(np.tensordot(g, tensor, axes=([1], [qs[0]])), 0, qs[0])
        elif op == "RY":
            c, s = np.cos(0.5 * ang), np.sin(0.5 * ang)
            g = np.array([[c, -s], [s, c]], dtype=np.complex128)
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


def _commutation_cancel_once(gates: Sequence[Gate], *, atol: float) -> tuple[list[Gate], bool]:
    live: list[Gate | None] = list(gates)
    changed = False

    for idx in range(len(live)):
        cur = live[idx]
        if cur is None:
            continue
        op_cur, qs_cur, ang_cur = cur
        if op_cur in ("RZ", "RX") and abs(_wrap_two_pi(ang_cur)) <= atol:
            live[idx] = None
            changed = True
            continue
        if op_cur not in ("CNOT", "RZ", "RX"):
            continue

        blocked_wires: set[int] = set()
        for prev_idx in range(idx - 1, -1, -1):
            prev = live[prev_idx]
            if prev is None:
                continue
            op_prev, qs_prev, ang_prev = prev
            if not (set(qs_prev) & (set(qs_cur) | blocked_wires)):
                continue
            if set(qs_prev) & blocked_wires:
                blocked_wires.update(qs_prev)
                if set(qs_cur) <= blocked_wires:
                    break
                continue

            if op_cur == "CNOT" and op_prev == "CNOT" and qs_cur == qs_prev:
                live[prev_idx] = None
                live[idx] = None
                changed = True
                break
            if op_cur in ("RZ", "RX") and op_prev == op_cur and qs_cur == qs_prev:
                merged = _wrap_four_pi(ang_prev + ang_cur)
                live[idx] = None
                live[prev_idx] = (
                    None if abs(_wrap_two_pi(merged)) <= atol else (op_cur, qs_cur, merged)
                )
                changed = True
                break

            if not gates_commute(prev, cur):
                blocked_wires.update(qs_prev)
                if set(qs_cur) <= blocked_wires:
                    break

    return [g for g in live if g is not None], changed


def _consolidate_maximal_2q_blocks(
    num_qubits: int,
    gates: Sequence[Gate],
    *,
    atol: float,
) -> list[Gate]:
    n_gates = len(gates)
    preds: list[set[int]] = [set() for _ in range(n_gates)]
    succs: list[list[int]] = [[] for _ in range(n_gates)]
    last_wire = [-1] * num_qubits
    for idx, (_, qs, _) in enumerate(gates):
        for q in qs:
            if last_wire[q] != -1 and last_wire[q] not in preds[idx]:
                preds[idx].add(last_wire[q])
                succs[last_wire[q]].append(idx)
            last_wire[q] = idx

    in_deg = [len(p) for p in preds]
    consumed = [False] * n_gates
    out: list[Gate] = []

    while not all(consumed):
        ready = [i for i in range(n_gates) if not consumed[i] and in_deg[i] == 0]
        ready_2q = [i for i in ready if len(gates[i][1]) == 2]
        if not ready_2q:
            for g_idx in ready:
                consumed[g_idx] = True
                out.append(gates[g_idx])
                for s_idx in succs[g_idx]:
                    in_deg[s_idx] -= 1
            continue

        seed = ready_2q[0]
        pair = tuple(sorted(gates[seed][1]))
        pair_set = set(pair)
        block_indices: list[int] = []
        progress = True
        while progress:
            progress = False
            for cand in range(n_gates):
                if not consumed[cand] and in_deg[cand] == 0 and set(gates[cand][1]) <= pair_set:
                    consumed[cand] = True
                    block_indices.append(cand)
                    for s_idx in succs[cand]:
                        in_deg[s_idx] -= 1
                    progress = True

        block_gates = [gates[i] for i in block_indices]
        block_cnots = sum(1 for op, _, _ in block_gates if op == "CNOT")
        if block_cnots >= 2:
            kak_gates = _resynthesize_pair_block(pair[0], pair[1], block_gates, atol=atol)
            kak_cnots = sum(1 for op, _, _ in kak_gates if op == "CNOT")
            out.extend(kak_gates if kak_cnots < block_cnots else block_gates)
        else:
            out.extend(block_gates)

    return out


def _resynthesize_pair_block(
    q0: int,
    q1: int,
    block_gates: Sequence[Gate],
    *,
    atol: float,
) -> list[Gate]:
    local_map = {q0: 0, q1: 1}
    local_gates = [(op, tuple(local_map[q] for q in qs), ang) for op, qs, ang in block_gates]
    u_4x4 = simulate_circuit(2, local_gates)
    su4 = u_4x4 * np.exp(-0.25j * np.angle(np.linalg.det(u_4x4)))
    u_m = _MAGIC.conj().T @ su4 @ _MAGIC
    sym_p = u_m.T @ u_m
    _, vecs = np.linalg.eigh(
        0.5 * (sym_p.real + sym_p.real.T) + 0.718281828 * 0.5 * (sym_p.imag + sym_p.imag.T)
    )
    ortho_r = vecs.T.copy()
    if np.linalg.det(ortho_r) < 0.0:
        ortho_r[0, :] *= -1.0
    thetas = 0.5 * np.angle(np.diag(ortho_r @ sym_p @ ortho_r.T))
    thetas[3] = -(thetas[0] + thetas[1] + thetas[2])
    ortho_l = (u_m @ ortho_r.T @ np.diag(np.exp(-1.0j * thetas))).real
    if np.linalg.det(ortho_l) < 0.0:
        thetas[3] += np.pi
        ortho_l = (u_m @ ortho_r.T @ np.diag(np.exp(-1.0j * thetas))).real

    a = 0.25 * float(thetas[0] + thetas[1] - thetas[2] - thetas[3])
    b = 0.25 * float(-thetas[0] + thetas[1] - thetas[2] + thetas[3])
    c = 0.25 * float(thetas[0] - thetas[1] - thetas[2] + thetas[3])

    def unkron(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u_s, s_v, vh_s = np.linalg.svd(mat.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4))
        fa = (np.sqrt(s_v[0]) * u_s[:, 0]).reshape(2, 2)
        fb = (np.sqrt(s_v[0]) * vh_s[0, :]).reshape(2, 2)
        det_a, det_b = np.linalg.det(fa), np.linalg.det(fb)
        fa = fa / np.sqrt(det_a) if abs(det_a) > 1e-15 else np.eye(2, dtype=np.complex128)
        fb = fb / np.sqrt(det_b) if abs(det_b) > 1e-15 else np.eye(2, dtype=np.complex128)
        if np.trace(np.kron(fa, fb).conj().T @ mat).real < 0.0:
            fa = -fa
        return fa, fb

    lq0, lq1 = unkron(_MAGIC @ ortho_l @ _MAGIC.conj().T)
    rq0, rq1 = unkron(_MAGIC @ ortho_r @ _MAGIC.conj().T)

    if abs(a) <= atol and abs(b) <= atol and abs(c) <= atol:
        return [*_zyz_gates(q0, lq0 @ rq0, atol=atol), *_zyz_gates(q1, lq1 @ rq1, atol=atol)]

    rz_pos = np.array(
        [[np.exp(-0.25j * np.pi), 0.0], [0.0, np.exp(0.25j * np.pi)]], dtype=np.complex128
    )
    rz_neg = rz_pos.conj().T
    out: list[Gate] = []
    out.extend(_zyz_gates(q0, rq0, atol=atol))
    out.extend(_zyz_gates(q1, rz_neg @ rq1, atol=atol))
    out.append(("CNOT", (q1, q0), 0.0))
    out.append(("RZ", (q0,), -(2.0 * c - 0.5 * np.pi)))
    out.append(("RY", (q1,), -(0.5 * np.pi - 2.0 * a)))
    out.append(("CNOT", (q0, q1), 0.0))
    out.append(("RY", (q1,), -(2.0 * b - 0.5 * np.pi)))
    out.append(("CNOT", (q1, q0), 0.0))
    out.extend(_zyz_gates(q0, lq0 @ rz_pos, atol=atol))
    out.extend(_zyz_gates(q1, lq1, atol=atol))
    return out


def _zyz_gates(qubit: int, u_2x2: np.ndarray, *, atol: float) -> list[Gate]:
    su2 = u_2x2 * np.exp(-0.5j * np.angle(np.linalg.det(u_2x2)))
    ch = float(np.clip(np.abs(su2[0, 0]), 0.0, 1.0))
    sh = float(np.clip(np.abs(su2[1, 0]), 0.0, 1.0))
    beta = 2.0 * float(np.arctan2(sh, ch))
    if sh < atol:
        alpha, gamma = 2.0 * float(np.angle(su2[1, 1])), 0.0
    elif ch < atol:
        alpha, gamma = 2.0 * float(np.angle(su2[1, 0])), 0.0
    else:
        s_h, d_h = -float(np.angle(su2[0, 0])), float(np.angle(su2[1, 0]))
        alpha, gamma = s_h + d_h, s_h - d_h
    out: list[Gate] = []
    if abs(gamma) > atol:
        out.append(("RZ", (qubit,), gamma))
    if abs(beta) > atol:
        out.append(("RY", (qubit,), beta))
    if abs(alpha) > atol:
        out.append(("RZ", (qubit,), alpha))
    return out


def _wrap_two_pi(angle: float) -> float:
    return math.remainder(angle, 2.0 * math.pi)


def _wrap_four_pi(angle: float) -> float:
    return math.remainder(angle, 4.0 * math.pi)
