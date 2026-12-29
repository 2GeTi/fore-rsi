# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-Toffoli in-place Lin-Chung-Han coset additive FFT, Frobenius CX map, and mask gauge."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "LchSubspaceBasis",
    "build_lch_basis_gf256",
    "evaluate_coset_in_place_and_restore",
    "frobenius_square_f2_matrix",
    "gf256_horner_eval",
    "gf256_mul",
    "lch_coset_butterfly_in_place",
    "monomial_to_lch_in_place",
    "project_masks_onto_syndromes",
]

_MOD_GF256 = 0x11D  # x^8 + x^4 + x^3 + x^2 + 1


def gf256_mul(a: int, b: int) -> int:
    """Multiply two elements in GF(2^8) = F_2[x] / (0x11D)."""
    res = 0
    cur = a & 0xFF
    for i in range(8):
        if (b >> i) & 1:
            res ^= cur
        cur <<= 1
        if cur & 0x100:
            cur ^= _MOD_GF256
    return res & 0xFF


def gf256_inv(a: int) -> int:
    """Invert `a` in GF(2^8)."""
    if a == 0:
        return 0
    res = 1
    base = a & 0xFF
    exp = 254
    while exp:
        if exp & 1:
            res = gf256_mul(res, base)
        base = gf256_mul(base, base)
        exp >>= 1
    return res


def gf256_horner_eval(poly_monomial: Sequence[int], x: int) -> int:
    """Evaluate `sum_i poly_monomial[i] * x^i` directly in GF(2^8)."""
    acc = 0
    for coef in reversed(poly_monomial):
        acc = gf256_mul(acc, x) ^ coef
    return acc


@dataclass(frozen=True, slots=True)
class LchSubspaceBasis:
    """Precomputed Lin-Chung-Han subspace-vanishing basis and coset butterfly twiddles."""

    window_bits: int
    s_tilde_table: np.ndarray  # shape (8, 256): normalized subspace polynomials s_tilde_k(x)
    x_basis_table: np.ndarray  # shape (max_len, 256): LCH basis X_j(x) evaluated on all 256 pts
    monomial_to_lch: np.ndarray  # shape (max_len, max_len) over GF(2^8)
    twiddles: tuple[tuple[int, ...], ...]  # butterfly twiddles for levels 0..window_bits-1
    coset_points: tuple[int, ...]  # 2^window_bits elements of V_r in butterfly output order


def build_lch_basis_gf256(max_poly_len: int, window_bits: int = 4) -> LchSubspaceBasis:
    """Construct exact Lin-Chung-Han novel polynomial basis over GF(2^8) for `2^window_bits` cosets."""
    # Standard F_2 basis beta_k = 2^k (k = 0..7)
    s_raw = np.zeros((8, 256), dtype=np.int64)
    s_tilde = np.zeros((8, 256), dtype=np.int64)
    s_raw[0] = np.arange(256, dtype=np.int64)
    for k in range(8):
        beta_k = 1 << k
        scale_inv = gf256_inv(int(s_raw[k, beta_k]))
        for x in range(256):
            s_tilde[k, x] = gf256_mul(int(s_raw[k, x]), scale_inv)
        if k + 1 < 8:
            sb = int(s_raw[k, beta_k])
            for x in range(256):
                s_raw[k + 1, x] = gf256_mul(int(s_raw[k, x]), int(s_raw[k, x]) ^ sb)

    x_basis = np.ones((max_poly_len, 256), dtype=np.int64)
    for j in range(1, max_poly_len):
        for k in range(8):
            if (j >> k) & 1:
                for x in range(256):
                    x_basis[j, x] = gf256_mul(int(x_basis[j, x]), int(s_tilde[k, x]))

    # Solve compile-time monomial-to-LCH conversion matrix T over GF(2^8) such that
    # sum_i f_i x^i == sum_j (T f)_j X_j(x) using `max_poly_len` distinct points 0..max_poly_len-1.
    pts = list(range(max_poly_len))
    m_eval = np.zeros((max_poly_len, max_poly_len), dtype=np.int64)
    l_eval = np.zeros((max_poly_len, max_poly_len), dtype=np.int64)
    for row_i, x in enumerate(pts):
        pw = 1
        for col_j in range(max_poly_len):
            m_eval[row_i, col_j] = pw
            l_eval[row_i, col_j] = x_basis[col_j, x]
            pw = gf256_mul(pw, x)

    # T = l_eval^{-1} @ m_eval over GF(2^8)
    aug = np.hstack([l_eval, m_eval])
    for col in range(max_poly_len):
        piv = next(r for r in range(col, max_poly_len) if aug[r, col] != 0)
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        inv_p = gf256_inv(int(aug[col, col]))
        for j in range(2 * max_poly_len):
            aug[col, j] = gf256_mul(int(aug[col, j]), inv_p)
        for r in range(max_poly_len):
            if r != col and aug[r, col] != 0:
                fac = int(aug[r, col])
                for j in range(2 * max_poly_len):
                    aug[r, j] ^= gf256_mul(fac, int(aug[col, j]))
    t_mat = aug[:, max_poly_len:]

    # Build exact butterfly twiddles for window_bits levels over V_r = {0..2^r - 1}:
    # At level `lvl` (from r-1 down to 0), block `b_idx` covers sub-coset offset
    # `sub_a = sum_{m=lvl+1..r-1} ((b_idx >> (m - lvl - 1)) & 1) * (1 << m)` with twiddle s_tilde[lvl, sub_a]!
    twiddles: list[tuple[int, ...]] = []
    for lvl in range(window_bits):
        n_blocks = 1 << (window_bits - 1 - lvl)
        lvl_tw: list[int] = []
        for b_idx in range(n_blocks):
            sub_a = b_idx << (lvl + 1)
            lvl_tw.append(int(s_tilde[lvl, sub_a]))
        twiddles.append(tuple(lvl_tw))

    coset_pts = tuple(range(1 << window_bits))
    return LchSubspaceBasis(
        window_bits=window_bits,
        s_tilde_table=s_tilde,
        x_basis_table=x_basis,
        monomial_to_lch=t_mat,
        twiddles=tuple(twiddles),
        coset_points=coset_pts,
    )


def monomial_to_lch_in_place(regs: list[int], basis: LchSubspaceBasis) -> None:
    """Convert polynomial coefficients from monomial basis to LCH basis using compile-time CXs (0 T)."""
    n = len(regs)
    t_mat = basis.monomial_to_lch[:n, :n]
    out = [0] * n
    for r in range(n):
        acc = 0
        for c in range(n):
            if t_mat[r, c]:
                acc ^= gf256_mul(int(t_mat[r, c]), regs[c])
        out[r] = acc
    regs[:] = out


def lch_coset_butterfly_in_place(
    regs: list[int],
    twiddles: Sequence[Sequence[int]],
    *,
    gf_mul_const: Callable[[int, int], int] = gf256_mul,
    inverse: bool = False,
) -> None:
    """Execute 2^r-point Lin-Chung-Han additive FFT butterfly in place using 0 Toffolis (pure CX)."""
    r_levels = len(twiddles)
    k_pts = 1 << r_levels
    if len(regs) < k_pts:
        raise ValueError(f"Need at least {k_pts} registers for 2^{r_levels} coset FFT.")

    level_order = range(r_levels) if inverse else range(r_levels - 1, -1, -1)
    for lvl in level_order:
        half = 1 << lvl
        step = half << 1
        lvl_twiddles = twiddles[lvl]
        for block_idx, base in enumerate(range(0, k_pts, step)):
            c_const = lvl_twiddles[block_idx]
            for off in range(half):
                u_idx = base + off
                w_idx = u_idx + half
                if not inverse:
                    if c_const:
                        regs[u_idx] ^= gf_mul_const(regs[w_idx], c_const)
                    regs[w_idx] ^= regs[u_idx]
                else:
                    regs[w_idx] ^= regs[u_idx]
                    if c_const:
                        regs[u_idx] ^= gf_mul_const(regs[w_idx], c_const)


def evaluate_coset_in_place_and_restore(
    lch_regs: list[int],
    coset_leader: int,
    basis: LchSubspaceBasis,
) -> list[int]:
    """Evaluate `lch_regs` across `coset_leader ^ V_r` in place (0 T, 0 ancilla) and restore `lch_regs`!

    1. Fold higher LCH registers `j >= K` and within-window shift `coset_leader` onto `lch_regs[0..K-1]`
       using compile-time constant CX operations.
    2. Run `lch_coset_butterfly_in_place` forward -> `lch_regs[0..K-1]` holds all `K` evaluations!
    3. Copy out the `K` evaluations (where a quantum circuit applies its 0-detection phase cells),
       run `lch_coset_butterfly_in_place(..., inverse=True)` and reverse the coset fold to restore
       `lch_regs` bit-for-bit!
    """
    r_bits = basis.window_bits
    k_pts = 1 << r_bits
    n_len = len(lch_regs)

    # Note: on `a ^ v` (v in V_r), for each `j`, write `j = j_hi * K + j_lo` (`0 <= j_lo < K`).
    # Because s_tilde_m(a ^ v) == s_tilde_m(a) for all m >= r_bits, X_j(a ^ v) = X_{j_lo}(a ^ v) * C_{j_hi}(a)!
    # Within `0 <= j_lo < K`, s_tilde_m(a ^ v) = s_tilde_m(a) ^ s_tilde_m(v) (m < r_bits), which is an
    # upper-triangular constant transform over `0..K-1`:
    shift_upper = np.eye(k_pts, dtype=np.int64)
    for col_j in range(k_pts):
        # Expand prod_{m < r, bit m of col_j is 1} (s_tilde_m(a) ^ s_tilde_m(v)) over submasks of col_j:
        sub = col_j
        while True:
            diff = col_j ^ sub
            if diff != 0:
                const_fac = 1
                for m in range(r_bits):
                    if (diff >> m) & 1:
                        const_fac = gf256_mul(const_fac, int(basis.s_tilde_table[m, coset_leader]))
                shift_upper[sub, col_j] = const_fac
            if sub == 0:
                break
            sub = (sub - 1) & col_j

    # Step 1a (in-place upper-triangular CX sweep on 0..K-1, ascending row i = 0..K-2):
    for row_i in range(k_pts):
        for col_j in range(row_i + 1, k_pts):
            c_fac = int(shift_upper[row_i, col_j])
            if c_fac:
                lch_regs[row_i] ^= gf256_mul(lch_regs[col_j], c_fac)

    # Step 1b (fold j >= K into 0..K-1; note lch_regs[K..n_len-1] stay untouched so reverse is identical!):
    high_folds: list[tuple[int, int, int]] = []
    for j in range(k_pts, n_len):
        j_lo = j & (k_pts - 1)
        j_hi_mask = j & ~(k_pts - 1)
        hi_const = int(basis.x_basis_table[j_hi_mask, coset_leader])
        if hi_const == 0:
            continue
        for row_i in range(j_lo + 1):
            c_fac = gf256_mul(hi_const, int(shift_upper[row_i, j_lo]))
            if c_fac:
                lch_regs[row_i] ^= gf256_mul(lch_regs[j], c_fac)
                high_folds.append((row_i, j, c_fac))

    # Step 2: in-place 2^r LCH CX butterfly -> lch_regs[:k_pts] now holds f(coset_leader ^ v) for v in 0..K-1!
    lch_coset_butterfly_in_place(lch_regs, basis.twiddles, inverse=False)
    evals = list(lch_regs[:k_pts])

    # Step 3: exact reverse CX butterfly + reverse fold restores lch_regs identically!
    lch_coset_butterfly_in_place(lch_regs, basis.twiddles, inverse=True)
    for row_i, j, c_fac in reversed(high_folds):
        lch_regs[row_i] ^= gf256_mul(lch_regs[j], c_fac)
    for row_i in range(k_pts - 1, -1, -1):
        for col_j in range(row_i + 1, k_pts):
            c_fac = int(shift_upper[row_i, col_j])
            if c_fac:
                lch_regs[row_i] ^= gf256_mul(lch_regs[col_j], c_fac)
    return evals


def frobenius_square_f2_matrix() -> np.ndarray:
    """Return the exact 8x8 F_2 linear CX matrix realizing x -> x^2 in GF(2^8) with 0 Toffolis."""
    mat = np.zeros((8, 8), dtype=np.uint8)
    for col in range(8):
        sq = gf256_mul(1 << col, 1 << col)
        for r in range(8):
            mat[r, col] = (sq >> r) & 1
    return mat


def project_masks_onto_syndromes(
    masks: Sequence[int],
    num_syndromes: int,
) -> tuple[list[int], list[int]]:
    """Zero the first `num_syndromes` classical phase masks via trace-Gram Vandermonde projection.

    Returns `(projected_masks, syndrome_z_gauges)` such that for ANY error vector `e[0..254]`
    with syndromes `S_i = sum_j e_j alpha^{(i+1) j}`, the bitwise inner-product parity satisfies:
        `sum_j popcount(e_j & masks[j]) == sum_j popcount(e_j & projected_masks[j]) + sum_i popcount(S_i & z_gauges[i]) (mod 2)`
    while `projected_masks[0..num_syndromes-1] == [0, ..., 0]`!
    """
    m = len(masks)
    n = int(num_syndromes)
    # Build alpha powers
    alpha_pows = [1] * 255
    for k in range(1, 255):
        alpha_pows[k] = gf256_mul(alpha_pows[k - 1], 2)

    # For each bit position in 8-bit masks, or directly over F_2^(8n):
    # <e_j, M_j> = sum_{b=0..7} e_{j,b} M_{j,b}. And <S_i, g_i> = sum_j <e_j * alpha^{(i+1)j}, g_i>
    # = sum_j <e_j, Mult_{alpha^{(i+1)j}}^T g_i>!
    def mul_transpose_byte(const_a: int, g_byte: int) -> int:
        # Returns w_byte such that popcount((e & 0xFF) & w_byte) == popcount(gf256_mul(e, const_a) & g_byte) mod 2
        out_b = 0
        for bit_k in range(8):
            prod_k = gf256_mul(1 << bit_k, const_a)
            if (prod_k & g_byte).bit_count() & 1:
                out_b |= 1 << bit_k
        return out_b

    # Build (8n x 8n) F_2 matrix mapping flat g_bits[0..8n-1] -> flat M_0..M_{n-1} bits!
    sys_f2 = np.zeros((8 * n, 8 * n), dtype=np.uint8)
    rhs_f2 = np.zeros(8 * n, dtype=np.uint8)
    for j in range(n):
        for b_r in range(8):
            rhs_f2[8 * j + b_r] = (masks[j] >> b_r) & 1
        for i in range(n):
            c_ij = alpha_pows[((i + 1) * j) % 255]
            for b_g in range(8):
                mapped = mul_transpose_byte(c_ij, 1 << b_g)
                for b_r in range(8):
                    sys_f2[8 * j + b_r, 8 * i + b_g] = (mapped >> b_r) & 1

    # Solve sys_f2 @ g_flat = rhs_f2 over GF(2)
    aug = np.column_stack([sys_f2, rhs_f2])
    for col in range(8 * n):
        piv = next(r for r in range(col, 8 * n) if aug[r, col])
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        for r in range(8 * n):
            if r != col and aug[r, col]:
                aug[r] ^= aug[col]
    g_flat = aug[:, 8 * n]
    gauges = [sum(int(g_flat[8 * i + b_g]) << b_g for b_g in range(8)) for i in range(n)]

    projected = list(masks)
    for j in range(m):
        delta_m = 0
        for i in range(n):
            c_ij = alpha_pows[((i + 1) * j) % 255]
            delta_m ^= mul_transpose_byte(c_ij, gauges[i])
        projected[j] ^= delta_m
    return projected, gauges
