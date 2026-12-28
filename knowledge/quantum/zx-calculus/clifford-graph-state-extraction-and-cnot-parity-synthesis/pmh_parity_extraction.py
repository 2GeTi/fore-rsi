# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Patel-Markov-Hayes block-LU, Paar/Boyar-Peralta XOR SLP, and ZX biadjacency CNOT synthesis.

Synthesis flow:
    F_2 matrix A or M --> small-width (n <= 20): PLU + Paar common-subexpression SLP vs PMH
                      --> wide dense (n > 20): swept-blocksize PMH O(n^2 / log2 n) block-LU
                      --> reverse/compose elementary CNOT ops --> exact linear reversible circuit
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "CnotOp",
    "OutOfPlaceSlpResult",
    "ParitySynthesisResult",
    "greedy_weight_one_row_reduction",
    "parity_matrix_from_cnots",
    "simulate_cnot_unitary",
    "synthesize_linear_reversible_best",
    "synthesize_out_of_place_slp",
    "synthesize_paar_plu_cnots",
    "synthesize_pmh_cnots",
]

CnotOp = tuple[int, int]


@dataclass(frozen=True, slots=True)
class ParitySynthesisResult:
    """Synthesized in-place CNOT circuit for an invertible F_2 linear transform."""

    num_qubits: int
    blocksize: int
    cnots: tuple[CnotOp, ...]
    method: str = "pmh"


@dataclass(frozen=True, slots=True)
class OutOfPlaceSlpResult:
    """Out-of-place |x>|y> -> |x>|y ^ M x> XOR straight-line program using optional scratch wires."""

    num_inputs: int
    num_outputs: int
    num_scratch: int
    cnots: tuple[CnotOp, ...]
    naive_cnots: int


def parity_matrix_from_cnots(num_qubits: int, cnots: Sequence[CnotOp]) -> np.ndarray:
    """Compute exact n x n F_2 parity matrix A where y = A x (mod 2)."""
    mat = np.eye(num_qubits, dtype=np.uint8)
    for control, target in cnots:
        mat[target, :] ^= mat[control, :]
    return mat


def synthesize_out_of_place_slp(
    matrix_f2: np.ndarray,
    *,
    clean_targets: bool = True,
    max_scratch_wires: int = 0,
) -> OutOfPlaceSlpResult:
    """Synthesize out-of-place F_2 parity accumulation via Boyar-Peralta / Paar XOR sharing.

    Input wires occupy `[0, n_in)`, target wires occupy `[n_in, n_in + n_out)`, and optional
    clean `|0>` scratch wires (always uncomputed to `|0>`) occupy `[n_in + n_out, ...)`.
    When `clean_targets=True` (`|x>|0>^k -> |x>|M x>`), already-synthesized target wires serve
    directly as zero-uncompute Boyar-Peralta basis signals. When `clean_targets=False`
    (`|x>|y> -> |x>|y ^ M x>` for arbitrary `|y>`), target wires never act as controls; shared
    column intersections fold reversibly on `[0, n_in)` and uncompute in reverse order.
    """
    mat = np.array(matrix_f2, dtype=np.uint8, copy=True) & 1
    n_out, n_in = int(mat.shape[0]), int(mat.shape[1])
    naive_cost = int(mat.sum())

    if not clean_targets:
        col_rows = [sum(int(mat[r, c]) << r for r in range(n_out)) for c in range(n_in)]
        ops: list[CnotOp] = []
        uncompute_stack: list[CnotOp] = []
        while True:
            best_pair: tuple[int, int] | None = None
            best_overlap = 2
            best_pre_emit = n_out + 1
            for c1 in range(n_in):
                m1 = col_rows[c1]
                if m1.bit_count() < 3:
                    continue
                for c2 in range(n_in):
                    if c1 == c2:
                        continue
                    overlap = (m1 & col_rows[c2]).bit_count()
                    pre_emit = (m1 & ~col_rows[c2]).bit_count()
                    if overlap > best_overlap or (
                        overlap == best_overlap and pre_emit < best_pre_emit
                    ):
                        best_overlap = overlap
                        best_pre_emit = pre_emit
                        best_pair = (c1, c2)
            if best_pair is None:
                break
            c1, c2 = best_pair
            diff1 = col_rows[c1] & ~col_rows[c2]
            for r in range(n_out):
                if (diff1 >> r) & 1:
                    ops.append((c1, n_in + r))
            col_rows[c1] &= col_rows[c2]
            ops.append((c2, c1))
            uncompute_stack.append((c2, c1))
            col_rows[c2] ^= col_rows[c1]

        for c in range(n_in):
            rem = col_rows[c]
            for r in range(n_out):
                if (rem >> r) & 1:
                    ops.append((c, n_in + r))
        ops.extend(reversed(uncompute_stack))
        return OutOfPlaceSlpResult(
            num_inputs=n_in,
            num_outputs=n_out,
            num_scratch=0,
            cnots=tuple(ops),
            naive_cnots=naive_cost,
        )

    orig_masks = [sum(int(mat[r, c]) << c for c in range(n_in)) for r in range(n_out)]
    unbuilt = set(range(n_out))
    built_targets: list[tuple[int, int]] = []
    cascade_prefixes: dict[int, list[CnotOp]] = {r: [] for r in range(n_out)}
    residual_masks = list(orig_masks)

    while unbuilt:
        best_r = -1
        best_cost = n_in + 1
        best_src: tuple[int, int] | None = None
        for r in sorted(unbuilt):
            target_mask = orig_masks[r]
            direct_cost = target_mask.bit_count()
            row_cost = direct_cost
            row_src: tuple[int, int] | None = None
            for src_wire, src_mask in built_targets:
                if src_mask == 0:
                    continue
                cand_cost = 1 + (target_mask ^ src_mask).bit_count()
                if cand_cost < row_cost:
                    row_cost = cand_cost
                    row_src = (src_wire, src_mask)
            if row_cost < best_cost:
                best_cost = row_cost
                best_r = r
                best_src = row_src
        unbuilt.remove(best_r)
        t_wire = n_in + best_r
        if best_src is not None:
            cascade_prefixes[best_r].append((best_src[0], t_wire))
            residual_masks[best_r] = orig_masks[best_r] ^ best_src[1]
        else:
            residual_masks[best_r] = orig_masks[best_r]
        built_targets.append((t_wire, orig_masks[best_r]))

    # Optionally factor high-frequency 2-bit residual pairs through clean scratch wires.
    scratch_ops: list[CnotOp] = []
    scratch_rewrites: dict[int, list[CnotOp]] = {r: [] for r in range(n_out)}
    for s_idx in range(max(0, max_scratch_wires)):
        best_hits = 4
        best_bits: tuple[int, int] | None = None
        for b1 in range(n_in):
            for b2 in range(b1 + 1, n_in):
                pmask = (1 << b1) | (1 << b2)
                hits = sum(1 for r in range(n_out) if (residual_masks[r] & pmask) == pmask)
                if hits > best_hits:
                    best_hits = hits
                    best_bits = (b1, b2)
        if best_bits is None:
            break
        b1, b2 = best_bits
        pmask = (1 << b1) | (1 << b2)
        w_scratch = n_in + n_out + s_idx
        scratch_ops.extend(((b1, w_scratch), (b2, w_scratch)))
        for r in range(n_out):
            if (residual_masks[r] & pmask) == pmask:
                scratch_rewrites[r].append((w_scratch, n_in + r))
                residual_masks[r] ^= pmask

    final_ops: list[CnotOp] = list(scratch_ops)
    for w_target, _ in built_targets:
        r = w_target - n_in
        final_ops.extend(cascade_prefixes[r])
        final_ops.extend(scratch_rewrites[r])
        rem_mask = residual_masks[r]
        for c in range(n_in):
            if (rem_mask >> c) & 1:
                final_ops.append((c, w_target))
    final_ops.extend(reversed(scratch_ops))
    return OutOfPlaceSlpResult(
        num_inputs=n_in,
        num_outputs=n_out,
        num_scratch=len(scratch_ops) // 2,
        cnots=tuple(final_ops),
        naive_cnots=naive_cost,
    )


def synthesize_paar_plu_cnots(target_matrix: np.ndarray) -> ParitySynthesisResult:
    """Synthesize A in GL(n, F_2) in place via PLU decomposition + Paar common-column sharing."""
    work = np.array(target_matrix, dtype=np.uint8, copy=True) & 1
    n = int(work.shape[0])
    if work.shape != (n, n):
        raise ValueError(f"Expected square F_2 matrix, got {work.shape}.")

    # Factor P * A = L * U over F_2; record P swaps and L/U triangular matrices.
    perm = list(range(n))
    lower = np.eye(n, dtype=np.uint8)
    upper = work.copy()
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if upper[r, col]:
                piv = r
                break
        if piv < 0:
            raise ValueError("Target F_2 matrix is singular.")
        if piv != col:
            upper[[col, piv], :] = upper[[piv, col], :]
            if col > 0:
                lower[[col, piv], :col] = lower[[piv, col], :col]
            perm[col], perm[piv] = perm[piv], perm[col]
        for r in range(col + 1, n):
            if upper[r, col]:
                lower[r, col] = 1
                upper[r, :] ^= upper[col, :]

    # Verify P @ target_matrix == lower @ upper (so target_matrix = P^{-1} @ lower @ upper).
    cnots: list[CnotOp] = []
    # 1. Synthesize U (upper triangular: row i += sum_{j > i} U[i, j] * row j, top-down i = 0..n-2
    #    leaves rows j > i intact while computing U x!).
    cnots.extend(_triangular_paar_cnots(upper, upper_mode=True))
    # 2. Synthesize L (lower triangular: row i += sum_{j < i} L[i, j] * row j, bottom-up i = n-1..1
    #    leaves rows j < i intact while computing L (U x)!).
    cnots.extend(_triangular_paar_cnots(lower, upper_mode=False))
    # 3. Synthesize P^{-1}: currently wire k holds (P A x)_k = (A x)_{perm[k]}, so place each wire
    #    into perm[k] via 3-CNOT cycle swaps.
    cur_pos = perm.copy()
    for i in range(n):
        while cur_pos[i] != i:
            j = cur_pos[i]
            cnots.extend(((i, j), (j, i), (i, j)))
            cur_pos[i], cur_pos[j] = cur_pos[j], cur_pos[i]

    return ParitySynthesisResult(
        num_qubits=n,
        blocksize=0,
        cnots=tuple(cnots),
        method="paar_plu",
    )


def synthesize_pmh_cnots(
    target_matrix: np.ndarray,
    *,
    blocksize: int | None = None,
) -> ParitySynthesisResult:
    """Synthesize A in GL(n, F_2) via Patel-Markov-Hayes block-Gaussian elimination."""
    num_qubits = int(target_matrix.shape[0])
    if target_matrix.shape != (num_qubits, num_qubits):
        raise ValueError(f"Expected square F_2 matrix, got {target_matrix.shape}.")

    if blocksize is not None:
        clamped = max(1, blocksize)
        ops = _pmh_gauss_eliminate(target_matrix, blocksize=clamped)
        return ParitySynthesisResult(
            num_qubits=num_qubits,
            blocksize=clamped,
            cnots=tuple(ops),
            method="pmh",
        )

    candidates = sorted(
        {
            1,
            max(1, int(0.5 * math.log2(max(2, num_qubits)))),
            max(1, int(math.log2(max(2, num_qubits)))),
            2,
            3,
            4,
            min(num_qubits, 6),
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
    return ParitySynthesisResult(
        num_qubits=num_qubits,
        blocksize=best_m,
        cnots=tuple(best_ops),
        method="pmh",
    )


def synthesize_linear_reversible_best(target_matrix: np.ndarray) -> ParitySynthesisResult:
    """Select the shorter exact CNOT circuit between Paar-PLU and swept Patel-Markov-Hayes."""
    pmh_res = synthesize_pmh_cnots(target_matrix)
    if int(target_matrix.shape[0]) <= 24:
        plu_res = synthesize_paar_plu_cnots(target_matrix)
        if len(plu_res.cnots) < len(pmh_res.cnots):
            return plu_res
    return pmh_res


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


def _triangular_paar_cnots(tri: np.ndarray, *, upper_mode: bool) -> list[CnotOp]:
    """Synthesize unit upper or lower triangular F_2 matrix via zero-ancilla Paar elimination.

    Applies structure-preserving right column-pair folds (`U = U' E_{c1, c2}`, prepending
    `CNOT(c2, c1)`) and left row-pair folds (`U = E_{r1, r2} U'`, appending `CNOT(r2, r1)`)
    whenever a fold cancels at least two off-diagonal entries for a net CNOT reduction.
    """
    work = np.array(tri, dtype=np.uint8, copy=True) & 1
    n = int(work.shape[0])
    for i in range(n):
        work[i, i] = 1

    pre_ops: list[CnotOp] = []
    post_ops: list[CnotOp] = []
    while True:
        best_gain = 0
        best_move: tuple[str, int, int] | None = None
        if upper_mode:
            for c1 in range(n):
                for c2 in range(c1 + 1, n):
                    before = int(work[: c1 + 1, c2].sum())
                    after = int((work[: c1 + 1, c2] ^ work[: c1 + 1, c1]).sum())
                    gain = before - after - 1
                    if gain > best_gain:
                        best_gain = gain
                        best_move = ("R", c1, c2)
            for r1 in range(n):
                for r2 in range(r1 + 1, n):
                    before = int(work[r1, r2:].sum())
                    after = int((work[r1, r2:] ^ work[r2, r2:]).sum())
                    gain = before - after - 1
                    if gain > best_gain:
                        best_gain = gain
                        best_move = ("L", r1, r2)
        else:
            for c2 in range(n):
                for c1 in range(c2 + 1, n):
                    before = int(work[c1:, c2].sum())
                    after = int((work[c1:, c2] ^ work[c1:, c1]).sum())
                    gain = before - after - 1
                    if gain > best_gain:
                        best_gain = gain
                        best_move = ("R", c1, c2)
            for r2 in range(n):
                for r1 in range(r2 + 1, n):
                    before = int(work[r1, : r2 + 1].sum())
                    after = int((work[r1, : r2 + 1] ^ work[r2, : r2 + 1]).sum())
                    gain = before - after - 1
                    if gain > best_gain:
                        best_gain = gain
                        best_move = ("L", r1, r2)

        if best_move is None:
            break
        kind, tgt, ctrl = best_move
        if kind == "R":
            work[:, ctrl] ^= work[:, tgt]
            pre_ops.append((ctrl, tgt))
        else:
            work[tgt, :] ^= work[ctrl, :]
            post_ops.append((ctrl, tgt))

    mid_ops: list[CnotOp] = []
    rows = range(n - 1) if upper_mode else range(n - 1, 0, -1)
    for r in rows:
        cols = range(r + 1, n) if upper_mode else range(r)
        for c in cols:
            if work[r, c]:
                mid_ops.append((c, r))
    return pre_ops + mid_ops + list(reversed(post_ops))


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
