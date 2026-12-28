# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `pmh_parity_extraction.py`."""

from __future__ import annotations

import time

import numpy as np
from pmh_parity_extraction import (
    CnotOp,
    greedy_weight_one_row_reduction,
    parity_matrix_from_cnots,
    simulate_cnot_unitary,
    synthesize_linear_reversible_best,
    synthesize_out_of_place_slp,
    synthesize_paar_plu_cnots,
    synthesize_pmh_cnots,
)


def _random_invertible_f2(num_qubits: int, rng: np.random.Generator) -> np.ndarray:
    mat = np.eye(num_qubits, dtype=np.uint8)
    for _ in range(num_qubits * num_qubits * 2):
        c, t = rng.choice(num_qubits, size=2, replace=False)
        mat[int(t), :] ^= mat[int(c), :]
    return mat


def run_falsification_probe() -> None:
    """Verify 2^n unitary equivalence, Paar/SLP common-subexpression savings, 24q PMH, and gating."""
    started = time.perf_counter()
    rng = np.random.default_rng(108)

    for _ in range(15):
        dense_cnots: list[CnotOp] = []
        for _ in range(60):
            pair = rng.choice(6, size=2, replace=False)
            dense_cnots.append((int(pair[0]), int(pair[1])))
        target_a = parity_matrix_from_cnots(6, dense_cnots)
        synth = synthesize_linear_reversible_best(target_a)
        assert np.array_equal(parity_matrix_from_cnots(6, synth.cnots), target_a)
        u_orig = simulate_cnot_unitary(6, dense_cnots)
        u_synth = simulate_cnot_unitary(6, synth.cnots)
        assert np.linalg.norm(u_orig - u_synth, ord="fro") == 0.0
        assert len(synth.cnots) < len(dense_cnots)

    # Verify Paar-PLU triangular column/row elimination strictly beats naive triangular emission.
    dense_upper = np.triu(np.ones((10, 10), dtype=np.uint8))
    naive_upper_cnots = int(dense_upper.sum()) - 10  # 45 off-diagonal ones
    paar_upper = synthesize_paar_plu_cnots(dense_upper)
    assert np.array_equal(parity_matrix_from_cnots(10, paar_upper.cnots), dense_upper)
    assert len(paar_upper.cnots) <= 15 < naive_upper_cnots

    dense_lower = np.tril(np.ones((10, 10), dtype=np.uint8))
    paar_lower = synthesize_paar_plu_cnots(dense_lower)
    assert np.array_equal(parity_matrix_from_cnots(10, paar_lower.cnots), dense_lower)
    assert len(paar_lower.cnots) <= 15 < naive_upper_cnots

    # Out-of-place Boyar-Peralta / Paar SLP sharing check on dense structured 8x8 linear map.
    structured_m = np.array(
        [
            [1, 1, 0, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 0, 1, 1, 1, 1, 0],
            [0, 0, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 1, 0],
            [1, 1, 0, 1, 1, 1, 1, 1],
            [0, 1, 1, 0, 1, 1, 1, 0],
            [0, 1, 1, 0, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )
    slp_res = synthesize_out_of_place_slp(structured_m, clean_targets=True, max_scratch_wires=2)
    total_wires = 8 + 8 + slp_res.num_scratch
    full_mat = parity_matrix_from_cnots(total_wires, slp_res.cnots)
    # Clean-target mode (|x>|0>^8 -> |x>|M x>): inputs restored to I_8, targets map |0>^8 -> |M x>.
    assert np.array_equal(full_mat[:8, :8], np.eye(8, dtype=np.uint8))
    assert not np.any(full_mat[:8, 8:])
    assert np.array_equal(full_mat[8:16, :8], structured_m)
    if slp_res.num_scratch > 0:
        assert not np.any(full_mat[16:, :16])
        assert np.array_equal(
            full_mat[16:, 16:],
            np.eye(slp_res.num_scratch, dtype=np.uint8),
        )
    assert len(slp_res.cnots) <= int(0.55 * slp_res.naive_cnots)

    # Arbitrary-target accumulation mode (|x>|y> -> |x>|y ^ M x>) preserves I_8 on target wires too.
    accum_res = synthesize_out_of_place_slp(structured_m, clean_targets=False)
    accum_mat = parity_matrix_from_cnots(16, accum_res.cnots)
    assert np.array_equal(accum_mat[:8, :8], np.eye(8, dtype=np.uint8))
    assert not np.any(accum_mat[:8, 8:])
    assert np.array_equal(accum_mat[8:16, :8], structured_m)
    assert np.array_equal(accum_mat[8:16, 8:16], np.eye(8, dtype=np.uint8))
    assert len(accum_res.cnots) <= int(0.65 * accum_res.naive_cnots)

    naive_total = 0
    pmh_total = 0
    for _ in range(10):
        mat24 = _random_invertible_f2(24, rng)
        naive_res = synthesize_pmh_cnots(mat24, blocksize=1)
        pmh_res = synthesize_pmh_cnots(mat24)
        assert np.array_equal(parity_matrix_from_cnots(24, pmh_res.cnots), mat24)
        naive_total += len(naive_res.cnots)
        pmh_total += len(pmh_res.cnots)
    assert pmh_total < 0.78 * naive_total

    biadj = np.array(
        [[1, 1, 1, 0, 0], [1, 1, 0, 1, 0], [0, 0, 1, 1, 1], [1, 0, 1, 1, 0]],
        dtype=np.uint8,
    )
    extract_ops = greedy_weight_one_row_reduction(biadj)
    work_biadj = biadj.copy()
    for ctrl, tgt in extract_ops:
        work_biadj[ctrl, :] ^= work_biadj[tgt, :]
    assert any(int(row.sum()) == 1 for row in work_biadj)

    sparse_ladder = [(5, 0), (4, 1), (3, 2)]
    sparse_a = parity_matrix_from_cnots(6, sparse_ladder)
    sparse_synth = synthesize_linear_reversible_best(sparse_a)
    kept_cnots = (
        sparse_synth.cnots if len(sparse_synth.cnots) < len(sparse_ladder) else tuple(sparse_ladder)
    )
    assert len(kept_cnots) == len(sparse_ladder)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"PMH, SLP & extraction probe passed in {elapsed_ms:.1f} ms "
        f"(8x8 SLP: {slp_res.naive_cnots} -> {len(slp_res.cnots)} CNOTs; "
        f"24q avg: {naive_total / 10:.1f} -> {pmh_total / 10:.1f} CNOTs)"
    )


if __name__ == "__main__":
    run_falsification_probe()
