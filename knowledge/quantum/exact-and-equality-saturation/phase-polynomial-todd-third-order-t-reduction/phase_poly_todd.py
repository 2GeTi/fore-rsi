# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Z_8 phase-polynomial factorization, 15-term cubic Reed-Muller/TODD T-reduction, and PMH fixup.

Optimization flow:
    {CNOT, CZ, ZPHASE} block --> extract Z_8 parity table & output F_2 matrix A
                             --> greedy 4D punctured Reed-Muller 15-term parity flips (k > 7)
                             --> MultiLinearZ8 Clifford diff (S/Z/CZ) + T ladders + PMH F_2 CNOTs
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

__all__ = [
    "MultiLinearZ8",
    "PhaseGate",
    "PhasePolyOptResult",
    "optimize_hadamard_free_phase_poly",
    "simulate_phase_poly_unitary",
]

PhaseGate = tuple[str, tuple[int, ...], int]


@dataclass(frozen=True, slots=True)
class PhasePolyOptResult:
    """Optimized Hadamard-free Clifford+T block and exact gate counts."""

    num_qubits: int
    initial_t_count: int
    final_t_count: int
    final_cnot_count: int
    gates: tuple[PhaseGate, ...]


class MultiLinearZ8:
    """Exact Z_8 multilinear form l_i x_i + 2 q_{ij} x_i x_j + 4 c_{ijk} x_i x_j x_k."""

    __slots__ = ("cubic", "linear", "quad")

    def __init__(self) -> None:
        self.linear: dict[int, int] = {}
        self.quad: dict[tuple[int, int], int] = {}
        self.cubic: set[tuple[int, int, int]] = set()

    def add_parity(self, mask: int, weight_mod8: int) -> None:
        """Add `weight_mod8 * (bigoplus_{i in mask} x_i)` into the multilinear Z_8 spectrum."""
        w = weight_mod8 % 8
        if w == 0 or mask == 0:
            return
        bits = [idx for idx in range(mask.bit_length()) if (mask >> idx) & 1]
        for a_pos, i_q in enumerate(bits):
            self.linear[i_q] = (self.linear.get(i_q, 0) + w) % 8
            for b_pos in range(a_pos + 1, len(bits)):
                j_q = bits[b_pos]
                pair = (i_q, j_q)
                self.quad[pair] = (self.quad.get(pair, 0) - w) % 4
                if w & 1:
                    for c_pos in range(b_pos + 1, len(bits)):
                        triple = (i_q, j_q, bits[c_pos])
                        if triple in self.cubic:
                            self.cubic.remove(triple)
                        else:
                            self.cubic.add(triple)

    def to_clifford_gates(self) -> list[PhaseGate]:
        """Emit pure Clifford {ZPHASE(2/4/6), CZ} gates once all odd/cubic terms vanish."""
        if (
            self.cubic
            or any(v & 1 for v in self.linear.values())
            or any(v & 1 for v in self.quad.values())
        ):
            raise ValueError("Residual multilinear polynomial is non-Clifford.")
        gates: list[PhaseGate] = []
        for q, val in sorted(self.linear.items()):
            if val in (2, 4, 6):
                gates.append(("ZPHASE", (q,), val))
        for (q_a, q_b), q_val in sorted(self.quad.items()):
            if q_val == 2:
                gates.append(("CZ", (q_a, q_b), 0))
        return gates


def optimize_hadamard_free_phase_poly(
    num_qubits: int,
    gates: Sequence[PhaseGate],
) -> PhasePolyOptResult:
    """Compress T-gates in a Hadamard-free {CNOT, CZ, ZPHASE} block via 4D RM/TODD flips.

    Flow:
        accumulate Z_8 parity weights & wire masks --> search 4D subspaces with >7 odd parities
          --> flip 15-term RM(1, 4)* codewords --> recover exact S/Z/CZ Clifford diff
          --> emit surviving T ladders + PMH block-LU residual CNOT transform
    """
    init_t = sum(1 for op, _, k in gates if op == "ZPHASE" and (k & 1))
    wire_masks = [1 << q for q in range(num_qubits)]
    weights: dict[int, int] = {}
    for op, qs, k in gates:
        if op == "CNOT":
            wire_masks[qs[1]] ^= wire_masks[qs[0]]
        elif op == "ZPHASE":
            m = wire_masks[qs[0]]
            weights[m] = (weights.get(m, 0) + k) % 8
        elif op == "CZ":
            ma, mb = wire_masks[qs[0]], wire_masks[qs[1]]
            weights[ma] = (weights.get(ma, 0) + 2) % 8
            weights[mb] = (weights.get(mb, 0) + 2) % 8
            weights[ma ^ mb] = (weights.get(ma ^ mb, 0) + 6) % 8
        else:
            raise ValueError(f"Hadamard-free phase-poly received barrier gate {op!r}.")

    target_poly = MultiLinearZ8()
    for m, w in weights.items():
        if m and w:
            target_poly.add_parity(m, w)

    odd_parities: set[int] = {m for m, w in weights.items() if m != 0 and (w & 1)}

    while len(odd_parities) >= 8:
        best_flips: set[int] | None = None
        best_drop = 0
        search_pool = sorted(odd_parities)[:10] + [1 << q for q in range(min(num_qubits, 6))]
        dedup_pool = list(dict.fromkeys(search_pool))
        for v1, v2, v3, v4 in combinations(dedup_pool, 4):
            sub15 = {
                (v1 if a & 1 else 0)
                ^ (v2 if a & 2 else 0)
                ^ (v3 if a & 4 else 0)
                ^ (v4 if a & 8 else 0)
                for a in range(1, 16)
            }
            if 0 in sub15 or len(sub15) != 15:
                continue
            hits = len(sub15 & odd_parities)
            drop = hits - (15 - hits)
            if drop > best_drop:
                best_drop = drop
                best_flips = sub15
                if hits >= 12:
                    break
        if best_flips is None:
            break
        odd_parities.symmetric_difference_update(best_flips)

    diff_poly = MultiLinearZ8()
    diff_poly.linear.update(target_poly.linear)
    diff_poly.quad.update(target_poly.quad)
    diff_poly.cubic.update(target_poly.cubic)
    for odd_m in sorted(odd_parities):
        diff_poly.add_parity(odd_m, -1)

    emitted: list[PhaseGate] = diff_poly.to_clifford_gates()
    for odd_m in sorted(odd_parities):
        bits = [q for q in range(num_qubits) if (odd_m >> q) & 1]
        anchor = bits[0]
        for ctrl in bits[1:]:
            emitted.append(("CNOT", (ctrl, anchor), 0))
        emitted.append(("ZPHASE", (anchor,), 1))
        for ctrl in reversed(bits[1:]):
            emitted.append(("CNOT", (ctrl, anchor), 0))

    target_mat = np.array(
        [[(wire_masks[r] >> c) & 1 for c in range(num_qubits)] for r in range(num_qubits)],
        dtype=np.uint8,
    )
    for ctrl, tgt in _synthesize_f2_pmh(target_mat):
        emitted.append(("CNOT", (ctrl, tgt), 0))

    final_t = sum(1 for op, _, k in emitted if op == "ZPHASE" and (k & 1))
    final_cnots = sum(1 for op, _, _ in emitted if op == "CNOT")
    return PhasePolyOptResult(
        num_qubits=num_qubits,
        initial_t_count=init_t,
        final_t_count=final_t,
        final_cnot_count=final_cnots,
        gates=tuple(emitted),
    )


def simulate_phase_poly_unitary(num_qubits: int, gates: Sequence[PhaseGate]) -> np.ndarray:
    """Exact 2^n x 2^n unitary contraction for {CNOT, CZ, ZPHASE(k)} circuits."""
    dim = 1 << num_qubits
    unitary = np.eye(dim, dtype=np.complex128)
    basis = np.arange(dim, dtype=np.int64)
    for op, qs, k in gates:
        if op == "ZPHASE":
            bit = (basis >> (num_qubits - 1 - qs[0])) & 1
            phases = np.where(bit == 1, np.exp(0.25j * np.pi * float(k)), 1.0)
            unitary = phases[:, None] * unitary
        elif op == "CZ":
            b0 = (basis >> (num_qubits - 1 - qs[0])) & 1
            b1 = (basis >> (num_qubits - 1 - qs[1])) & 1
            phases = np.where((b0 & b1) == 1, -1.0, 1.0)
            unitary = phases[:, None] * unitary
        elif op == "CNOT":
            cs, ts = num_qubits - 1 - qs[0], num_qubits - 1 - qs[1]
            perm = basis ^ (((basis >> cs) & 1) << ts)
            unitary = unitary[perm, :]
    return unitary


def _synthesize_f2_pmh(target_a: np.ndarray) -> list[tuple[int, int]]:
    n = int(target_a.shape[0])
    blocksize = max(1, int(math.log2(max(2, n))))
    work = target_a.copy()
    ops: list[tuple[int, int]] = []

    def row_add(src: int, dst: int) -> None:
        work[dst, :] ^= work[src, :]
        ops.append((src, dst))

    piv_r = 0
    piv_cols: list[int] = []
    n_sec = math.ceil(n / blocksize)
    for sec in range(n_sec):
        c0, c1 = sec * blocksize, min(n, (sec + 1) * blocksize)
        seen: dict[bytes, int] = {}
        for r in range(piv_r, n):
            sl = work[r, c0:c1]
            if np.any(sl):
                k = sl.tobytes()
                if k in seen:
                    row_add(seen[k], r)
                else:
                    seen[k] = r
        for col in range(c0, c1):
            for cand in range(piv_r, n):
                if work[cand, col]:
                    if cand != piv_r:
                        row_add(cand, piv_r)
                    for bel in range(piv_r + 1, n):
                        if work[bel, col]:
                            row_add(piv_r, bel)
                    piv_cols.append(col)
                    piv_r += 1
                    break

    cur = n - 1
    rem = piv_cols.copy()
    for sec in range(n_sec - 1, -1, -1):
        c0, c1 = sec * blocksize, min(n, (sec + 1) * blocksize)
        seen = {}
        for r in range(cur, -1, -1):
            sl = work[r, c0:c1]
            if np.any(sl):
                k = sl.tobytes()
                if k in seen:
                    row_add(seen[k], r)
                else:
                    seen[k] = r
        while rem and c0 <= rem[-1] < c1:
            pc = rem.pop()
            for abv in range(cur):
                if work[abv, pc]:
                    row_add(cur, abv)
            cur -= 1
    return list(reversed(ops))
