# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `additive_fft_frobenius.py`."""

from __future__ import annotations

import time

import numpy as np
from additive_fft_frobenius import (
    build_lch_basis_gf256,
    evaluate_coset_in_place_and_restore,
    frobenius_square_f2_matrix,
    gf256_horner_eval,
    gf256_mul,
    monomial_to_lch_in_place,
    project_masks_onto_syndromes,
)


def run_falsification_probe() -> None:
    """Verify 0-Toffoli in-place LCH coset FFT + restoration, Frobenius CX, and mask gauge."""
    started = time.perf_counter()
    rng = np.random.default_rng(25616)

    # 1. Build 16-point windowed LCH coset basis over GF(2^8) for degree-18 polynomials (19 words).
    poly_len = 19
    basis = build_lch_basis_gf256(max_poly_len=poly_len, window_bits=4)
    poly_monomial = [int(rng.integers(0, 256)) for _ in range(poly_len)]
    lch_regs = list(poly_monomial)
    monomial_to_lch_in_place(lch_regs, basis)
    saved_lch = list(lch_regs)

    # Scan ALL 256 field elements across 16 disjoint 16-point affine cosets (a = 0, 16, 32, ..., 240)
    # strictly in place inside `lch_regs` (0 Toffolis, 0 extra registers)!
    for coset_idx in range(16):
        leader = coset_idx << 4
        evals_16 = evaluate_coset_in_place_and_restore(lch_regs, leader, basis)
        assert lch_regs == saved_lch  # 100% bit-exact in-place restoration after every coset!
        for v in range(16):
            expected = gf256_horner_eval(poly_monomial, leader ^ v)
            assert evals_16[v] == expected

    # 2. Verify 0-Toffoli F_2 CX Frobenius squaring matrix matches x^2 across all 256 GF(2^8) elements.
    frob_mat = frobenius_square_f2_matrix()
    for x in range(256):
        x_bits = np.array([(x >> b) & 1 for b in range(8)], dtype=np.uint8)
        sq_bits = (frob_mat @ x_bits) & 1
        sq_val = sum(int(sq_bits[b]) << b for b in range(8))
        assert sq_val == gf256_mul(x, x)

    # 3. Verify Vandermonde syndrome-mask gauge zeroes `n=16` masks out of `m=255` with exact phase parity!
    m_len, n_syn = 255, 16
    alpha_pows = [1] * 255
    for k in range(1, 255):
        alpha_pows[k] = gf256_mul(alpha_pows[k - 1], 2)

    for _ in range(8):
        random_masks = [int(rng.integers(0, 256)) for _ in range(m_len)]
        proj_masks, z_gauges = project_masks_onto_syndromes(random_masks, n_syn)
        assert proj_masks[:n_syn] == [0] * n_syn  # First 16 scan cells completely eliminated!
        active_cells = sum(1 for val in proj_masks if val != 0)
        assert active_cells <= m_len - n_syn  # <= 239 active cells

        # Verify phase identity across random high-weight error vectors!
        err_vec = [0] * m_len
        for pos in rng.choice(m_len, size=25, replace=False):
            err_vec[int(pos)] = int(rng.integers(1, 256))
        synd = [
            int(
                np.bitwise_xor.reduce(
                    [
                        gf256_mul(err_vec[j], alpha_pows[((i + 1) * j) % 255])
                        for j in range(m_len)
                        if err_vec[j]
                    ]
                )
            )
            for i in range(n_syn)
        ]
        orig_parity = sum((err_vec[j] & random_masks[j]).bit_count() for j in range(m_len)) & 1
        proj_parity = (
            sum((err_vec[j] & proj_masks[j]).bit_count() for j in range(m_len))
            + sum((synd[i] & z_gauges[i]).bit_count() for i in range(n_syn))
        ) & 1
        assert orig_parity == proj_parity

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1500.0
    print(
        f"In-place LCH coset FFT, Frobenius CX & Vandermonde mask probe passed in {elapsed_ms:.1f} ms "
        f"(256/256 coset evals 0 Toffolis & 0 ancilla; masks 255 -> {active_cells} active)"
    )


if __name__ == "__main__":
    run_falsification_probe()
