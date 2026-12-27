# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Patel-Markov-Hayes O(n^2 / log2 n) F_2 CNOT synthesis and biadjacency greedy extraction.

Synthesis flow:
    CNOT sequence or F_2 matrix A --> synthesize_pmh_cnots (sweep blocksize m around log2 n)
                                  --> _pmh_gauss_eliminate (sub-row deduplication + pivot clear)
                                  --> reverse elementary row ops --> exact GL(n, F_2) circuit
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "CnotOp",
    "ParitySynthesisResult",
    "greedy_weight_one_row_reduction",
    "parity_matrix_from_cnots",
    "simulate_cnot_unitary",
    "synthesize_pmh_cnots",
]

CnotOp = tuple[int, int]


@dataclass(frozen=True, slots=True)
class ParitySynthesisResult:
    """Synthesized CNOT circuit for an invertible F_2 linear transform."""

    num_qubits: int
    blocksize: int
    cnots: tuple[CnotOp, ...]


def parity_matrix_from_cnots(num_qubits: int, cnots: Sequence[CnotOp]) -> np.ndarray:
    """Compute exact n x n F_2 parity matrix A where y = A x (mod 2)."""
    mat = np.eye(num_qubits, dtype=np.uint8)
    for control, target in cnots:
        mat[target, :] ^= mat[control, :]
    return mat


def synthesize_pmh_cnots(
    target_matrix: np.ndarray,
    *,
    blocksize: int | None = None,
) -> ParitySynthesisResult:
    """Synthesize A in GL(n, F_2) via Patel-Markov-Hayes block-Gaussian elimination.

    Flow:
        validate n x n shape --> sweep candidate blocksizes around log2(n) (or run fixed m)
                             --> _pmh_gauss_eliminate --> return shortest CNOT sequence

    Called on dense Clifford parity stages or residual phase-polynomial output transforms.
    Raises `ValueError` if `target_matrix` is singular over F_2.
    """
    num_qubits = int(target_matrix.shape[0])
    if target_matrix.shape != (num_qubits, num_qubits):
        raise ValueError(f"Expected square F_2 matrix, got {target_matrix.shape}.")

    if blocksize is not None:
        clamped = max(1, blocksize)
        ops = _pmh_gauss_eliminate(target_matrix, blocksize=clamped)
        return ParitySynthesisResult(num_qubits=num_qubits, blocksize=clamped, cnots=tuple(ops))

    candidates = sorted(
        {
            1,
            max(1, int(0.5 * math.log2(max(2, num_qubits)))),
            max(1, int(math.log2(max(2, num_qubits)))),
            2,
            3,
            4,
            num_qubits,
        }
    )
    best_ops: list[CnotOp] | None = None
    best_m = 1
    for candidate_m in candidates:
        if candidate_m > num_qubits:
            continue
        trial_ops = _pmh_gauss_eliminate(target_matrix, blocksize=candidate_m)
        if best_ops is None or len(trial_ops) < len(best_ops):
            best_ops = trial_ops
            best_m = candidate_m
    assert best_ops is not None
    return ParitySynthesisResult(num_qubits=num_qubits, blocksize=best_m, cnots=tuple(best_ops))


def greedy_weight_one_row_reduction(biadjacency: np.ndarray) -> list[CnotOp]:
    """Find a minimal row-XOR sequence creating a Hamming-weight-1 frontier row."""
    rows = int(biadjacency.shape[0])
    row_tuples = [tuple(int(v) for v in biadjacency[r]) for r in range(rows)]
    if any(sum(r) == 1 for r in row_tuples):
        return []

    queue: deque[tuple[tuple[int, ...], tuple[int, ...]]] = deque(
        ((r,), row_tuples[r]) for r in range(rows)
    )
    chosen_indices: tuple[int, ...] | None = None
    while queue and chosen_indices is None:
        comb, vec = queue.popleft()
        for next_r in range(comb[-1] + 1, rows):
            merged = tuple(a ^ b for a, b in zip(vec, row_tuples[next_r], strict=True))
            if sum(merged) == 1:
                chosen_indices = (*comb, next_r)
                break
            if len(comb) < 4:
                queue.append(((*comb, next_r), merged))

    if chosen_indices is None:
        return []

    active = {idx: list(row_tuples[idx]) for idx in chosen_indices}
    ops: list[CnotOp] = []
    remaining = list(chosen_indices)
    while len(remaining) > 1:
        best_pair = (remaining[0], remaining[1])
        best_saving = -10_000
        for i_pos, r_a in enumerate(remaining):
            w_a = sum(active[r_a])
            for r_b in remaining[i_pos + 1 :]:
                w_b = sum(active[r_b])
                w_xor = sum(x ^ y for x, y in zip(active[r_a], active[r_b], strict=True))
                if w_a - w_xor > best_saving:
                    best_saving = w_a - w_xor
                    best_pair = (r_b, r_a)
                if w_b - w_xor > best_saving:
                    best_saving = w_b - w_xor
                    best_pair = (r_a, r_b)
        src, dst = best_pair
        active[dst] = [x ^ y for x, y in zip(active[dst], active[src], strict=True)]
        remaining.remove(src)
        ops.append((dst, src))
    return ops


def simulate_cnot_unitary(num_qubits: int, cnots: Sequence[CnotOp]) -> np.ndarray:
    """Construct exact 2^n x 2^n permutation unitary for a CNOT circuit."""
    dim = 1 << num_qubits
    basis_indices = np.arange(dim, dtype=np.int64)
    out_indices = basis_indices.copy()
    for control, target in cnots:
        ctrl_shift = num_qubits - 1 - control
        tgt_shift = num_qubits - 1 - target
        ctrl_bits = (out_indices >> ctrl_shift) & 1
        out_indices ^= ctrl_bits << tgt_shift
    unitary = np.zeros((dim, dim), dtype=np.complex128)
    unitary[out_indices, basis_indices] = 1.0
    return unitary


def _pmh_gauss_eliminate(target_matrix: np.ndarray, *, blocksize: int) -> list[CnotOp]:
    """Reduce A to I_n via block-deduplicated row ops and return reversed CNOT synthesis list."""
    work = np.array(target_matrix, dtype=np.uint8, copy=True)
    n = int(work.shape[0])
    row_ops: list[CnotOp] = []

    def add_row(src: int, dst: int) -> None:
        work[dst, :] ^= work[src, :]
        row_ops.append((src, dst))

    pivot_row = 0
    pivot_cols: list[int] = []
    num_sections = math.ceil(n / blocksize)

    for sec in range(num_sections):
        col_start = sec * blocksize
        col_end = min(n, (sec + 1) * blocksize)
        seen_chunks: dict[bytes, int] = {}
        for r in range(pivot_row, n):
            chunk = work[r, col_start:col_end]
            if not np.any(chunk):
                continue
            key = chunk.tobytes()
            if key in seen_chunks:
                add_row(seen_chunks[key], r)
            else:
                seen_chunks[key] = r

        for col in range(col_start, col_end):
            for candidate in range(pivot_row, n):
                if work[candidate, col]:
                    if candidate != pivot_row:
                        add_row(candidate, pivot_row)
                    for below in range(pivot_row + 1, n):
                        if work[below, col]:
                            add_row(pivot_row, below)
                    pivot_cols.append(col)
                    pivot_row += 1
                    break

    if pivot_row != n:
        raise ValueError("Target F_2 matrix is singular and cannot be synthesized by CNOTs.")

    cur_pivot = n - 1
    rem_pivots = pivot_cols.copy()
    for sec in range(num_sections - 1, -1, -1):
        col_start = sec * blocksize
        col_end = min(n, (sec + 1) * blocksize)
        seen_chunks = {}
        for r in range(cur_pivot, -1, -1):
            chunk = work[r, col_start:col_end]
            if not np.any(chunk):
                continue
            key = chunk.tobytes()
            if key in seen_chunks:
                add_row(seen_chunks[key], r)
            else:
                seen_chunks[key] = r

        while rem_pivots and col_start <= rem_pivots[-1] < col_end:
            p_col = rem_pivots.pop()
            for above in range(cur_pivot):
                if work[above, p_col]:
                    add_row(cur_pivot, above)
            cur_pivot -= 1

    assert np.array_equal(work, np.eye(n, dtype=np.uint8))
    return list(reversed(row_ops))
