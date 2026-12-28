# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Composite GF((2^3)^4) 42-Toffoli tower multiplier, zero-ancilla modular Karatsuba, and MBUC."""

from __future__ import annotations

import numpy as np

__all__ = [
    "build_poly_to_tower_isomorphism_gf4096",
    "gf8_winograd_6and_mul",
    "gf4096_tower_42and_mul",
    "gf_poly_mul_mod",
    "itoh_tsujii_gf4096_inv",
    "simulate_gf2_mul_mbuc",
    "zero_ancilla_mod_karatsuba_gf2m",
]


def gf_poly_mul_mod(a: int, b: int, mod_poly: int, degree: int) -> int:
    """Reference schoolbook multiplication in F_2[x] / (mod_poly)."""
    res = 0
    cur_a = a
    for i in range(degree):
        if (b >> i) & 1:
            res ^= cur_a
        cur_a <<= 1
        if (cur_a >> degree) & 1:
            cur_a ^= mod_poly
    return res & ((1 << degree) - 1)


def gf8_winograd_6and_mul(a3: int, b3: int) -> tuple[int, int]:
    """Multiply two elements in GF(2^3) = F_2[u] / (u^3 + u + 1) using 6 AND gates."""
    a0, a1, a2 = a3 & 1, (a3 >> 1) & 1, (a3 >> 2) & 1
    b0, b1, b2 = b3 & 1, (b3 >> 1) & 1, (b3 >> 2) & 1

    m0 = a0 & b0
    m1 = a1 & b1
    m2 = a2 & b2
    m01 = (a0 ^ a1) & (b0 ^ b1)
    m02 = (a0 ^ a2) & (b0 ^ b2)
    m12 = (a1 ^ a2) & (b1 ^ b2)

    c0 = m0
    c1 = m01 ^ m0 ^ m1
    c2 = m02 ^ m0 ^ m2 ^ m1
    c3 = m12 ^ m1 ^ m2
    c4 = m2
    # Modulo u^3 + u + 1 (u^3 = u + 1, u^4 = u^2 + u)
    r0 = c0 ^ c3
    r1 = c1 ^ c3 ^ c4
    r2 = c2 ^ c4
    return (r0 | (r1 << 1) | (r2 << 2)), 6


def build_poly_to_tower_isomorphism_gf4096(mod_poly: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct explicit invertible 12x12 F_2 isomorphism T: F_2[x]/(mod_poly) -> GF((2^3)^4).

    Finds a root `alpha` of `mod_poly` inside the composite tower field GF(8)[y]/(y^4 + y + 1),
    populates columns of `T` with `[1, alpha, alpha^2, ..., alpha^11]`, and returns `(T, T_inv)`.
    """
    root_pows: list[int] | None = None
    for cand in range(2, 4096):
        pows = [1]
        cur = 1
        for _ in range(12):
            cur, _ = gf4096_tower_42and_mul(cur, cand)
            pows.append(cur)
        acc = 0
        for deg in range(13):
            if (mod_poly >> deg) & 1:
                acc ^= pows[deg]
        if acc == 0:
            root_pows = pows
            break
    if root_pows is None:
        raise ValueError(f"No root found in GF((2^3)^4) for modulus {mod_poly:#x}.")

    t_mat = np.zeros((12, 12), dtype=np.uint8)
    for col in range(12):
        pw = root_pows[col]
        for row in range(12):
            t_mat[row, col] = (pw >> row) & 1

    aug = np.hstack([t_mat, np.eye(12, dtype=np.uint8)])
    for col in range(12):
        piv = next((r for r in range(col, 12) if aug[r, col]), -1)
        if piv < 0:
            raise ValueError(f"Polynomial {mod_poly:#x} does not generate a degree-12 field.")
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        for r in range(12):
            if r != col and aug[r, col]:
                aug[r] ^= aug[col]
    return t_mat, aug[:, 12:]


_GF8_EVAL_PTS = (0b001, 0b010, 0b011, 0b100, 0b101)


def _precompute_gf8_vand_inv() -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Precompute compile-time p^6 constants and 5x5 Vandermonde inverse over GF(8)."""
    pts_p6 = []
    vand = np.zeros((5, 5), dtype=np.int64)
    for r_i, p in enumerate(_GF8_EVAL_PTS):
        p2 = gf_poly_mul_mod(p, p, 0b1011, 3)
        p4 = gf_poly_mul_mod(p2, p2, 0b1011, 3)
        pts_p6.append(gf_poly_mul_mod(p4, p2, 0b1011, 3))
        pw = 1
        for col_j in range(5):
            pw = gf_poly_mul_mod(pw, p, 0b1011, 3)
            vand[r_i, col_j] = pw

    aug = np.hstack([vand, np.eye(5, dtype=np.int64)])
    for col in range(5):
        piv = next(r for r in range(col, 5) if aug[r, col] != 0)
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        p_val = int(aug[col, col])
        p_inv = p_val
        for _ in range(5):
            p_inv = gf_poly_mul_mod(p_inv, p_val, 0b1011, 3)
        for j in range(10):
            aug[col, j] = gf_poly_mul_mod(int(aug[col, j]), p_inv, 0b1011, 3)
        for r in range(5):
            if r != col and aug[r, col] != 0:
                factor = int(aug[r, col])
                for j in range(10):
                    aug[r, j] ^= gf_poly_mul_mod(factor, int(aug[col, j]), 0b1011, 3)
    inv_rows = tuple(tuple(int(aug[i, 5 + j]) for j in range(5)) for i in range(5))
    return tuple(pts_p6), inv_rows


_GF8_PTS_P6, _GF8_VAND_INV = _precompute_gf8_vand_inv()


def gf4096_tower_42and_mul(a12: int, b12: int) -> tuple[int, int]:
    r"""Multiply in GF((2^3)^4) = GF(8)[y] / (y^4 + y + 1) via 7-evaluation rank-7 lift (7 * 6 = 42 ANDs).

    Because |GF(8)| = 8 >= 2*3 + 1 = 7, evaluating degree-3 polynomials A(y), B(y) over GF(8) at
    7 distinct points in GF(8) = {0, 1, u, u+1, u^2, u^2+1, \infty} computes the exact 7-term
    product C(y) = A(y) * B(y) using strictly 7 calls to `gf8_winograd_6and_mul` = 42 AND gates!
    """
    a_c = (a12 & 7, (a12 >> 3) & 7, (a12 >> 6) & 7, (a12 >> 9) & 7)
    b_c = (b12 & 7, (b12 >> 3) & 7, (b12 >> 6) & 7, (b12 >> 9) & 7)
    total_ands = 0

    # Point 0: y = 0 -> c0 = a0 * b0 (1 GF(8) mul)
    c0, d0 = gf8_winograd_6and_mul(a_c[0], b_c[0])
    total_ands += d0
    # Point 6: y = infinity -> c6 = a3 * b3 (1 GF(8) mul)
    c6, d6 = gf8_winograd_6and_mul(a_c[3], b_c[3])
    total_ands += d6

    # Points 1..5: 5 finite nonzero points in GF(8) -> 5 GF(8) muls (total 7 * 6 = 42 quantum ANDs!)
    rhs = []
    for p, p6 in zip(_GF8_EVAL_PTS, _GF8_PTS_P6, strict=True):
        va = a_c[3]
        vb = b_c[3]
        for idx in (2, 1, 0):
            va = gf_poly_mul_mod(va, p, 0b1011, 3) ^ a_c[idx]
            vb = gf_poly_mul_mod(vb, p, 0b1011, 3) ^ b_c[idx]
        vp, dp = gf8_winograd_6and_mul(va, vb)
        total_ands += dp
        rhs.append(vp ^ c0 ^ gf_poly_mul_mod(c6, p6, 0b1011, 3))

    # Apply precomputed compile-time Vandermonde inverse over GF(8) (0 quantum ANDs, pure CXs):
    mids = [0] * 5
    for i in range(5):
        acc = 0
        inv_row = _GF8_VAND_INV[i]
        for j in range(5):
            acc ^= gf_poly_mul_mod(inv_row[j], rhs[j], 0b1011, 3)
        mids[i] = acc
    c1, c2, c3, c4, c5 = mids

    # Reduce c0 + c1 y + ... + c6 y^6 modulo (y^4 + y + 1), which is irreducible over GF(2) and
    # therefore irreducible over GF(2^3) because gcd(4, 3) = 1:
    # y^4 = y + 1; y^5 = y^2 + y; y^6 = y^3 + y^2.
    r0 = c0 ^ c4
    r1 = c1 ^ c4 ^ c5
    r2 = c2 ^ c5 ^ c6
    r3 = c3 ^ c6
    return (r0 | (r1 << 3) | (r2 << 6) | (r3 << 9)), total_ands


def itoh_tsujii_gf4096_inv(a12: int) -> tuple[int, int]:
    """Invert `a12` in GF((2^3)^4) via Fermat a^(2^12 - 2) using 5 tower muls (5 * 42 = 210 ANDs)."""

    def frob_pow(x12: int, two_exp: int) -> int:
        cur = x12
        for _ in range(two_exp):
            # Squaring in GF((2^3)^4) costs 0 quantum ANDs (pure F_2 linear CX transform)
            cur, _ = gf4096_tower_42and_mul(cur, cur)
        return cur

    # Addition chain for m - 1 = 11: 1 -> 2 -> 3 -> 5 -> 10 -> 11 (5 multiplications!)
    ands = 0
    b1 = a12
    b2, d = gf4096_tower_42and_mul(frob_pow(b1, 1), b1)
    ands += d
    b3, d = gf4096_tower_42and_mul(frob_pow(b2, 1), b1)
    ands += d
    b5, d = gf4096_tower_42and_mul(frob_pow(b3, 2), b2)
    ands += d
    b10, d = gf4096_tower_42and_mul(frob_pow(b5, 5), b5)
    ands += d
    b11, d = gf4096_tower_42and_mul(frob_pow(b10, 1), b1)
    ands += d
    return frob_pow(b11, 1), ands


def zero_ancilla_mod_karatsuba_gf2m(
    a_val: int,
    b_val: int,
    c_val: int,
    *,
    degree: int,
    mod_poly: int,
) -> tuple[tuple[int, int, int], int]:
    """Simulate van Hoof's 3m-wire zero-work-ancilla modular Karatsuba |a, b, c> -> |a, b, c ^ a*b>."""
    wires = [0] * (3 * degree)
    for i in range(degree):
        wires[i] = (a_val >> i) & 1
        wires[degree + i] = (b_val >> i) & 1
        wires[2 * degree + i] = (c_val >> i) & 1
    toffolis = [0]

    def cnot(src: int, dst: int) -> None:
        wires[dst] ^= wires[src]

    def tof(c1: int, c2: int, dst: int) -> None:
        wires[dst] ^= wires[c1] & wires[c2]
        toffolis[0] += 1

    def add_range(length: int, src: int, dst: int) -> None:
        for idx in range(length):
            cnot(src + idx, dst + idx)

    def kmult(k: int, a_off: int, b_off: int, c_off: int) -> None:
        if k == 1:
            tof(a_off, b_off, c_off)
            return
        k0 = k - k // 2
        k1 = k // 2
        subm(k0, k0, a_off, b_off, c_off)
        subm(k0, k1, a_off + k0, b_off + k0, c_off + k0)
        add_range(k1, a_off + k0, a_off)
        add_range(k1, b_off + k0, b_off)
        kmult(k0, a_off, b_off, c_off + k0)
        add_range(k1, a_off + k0, a_off)
        add_range(k1, b_off + k0, b_off)

    def subm(k: int, n_sub: int, a_off: int, b_off: int, c_off: int) -> None:
        ell = max(0, 2 * n_sub - 1 - k)
        if n_sub > 1:
            add_range(ell, c_off + 2 * k, c_off + k)
            add_range(k, c_off + k, c_off)
            kmult(n_sub, a_off, b_off, c_off + k)
            add_range(k, c_off + k, c_off)
            add_range(ell, c_off + 2 * k, c_off + k)
        else:
            cnot(c_off + k, c_off)
            tof(a_off, b_off, c_off + k)
            cnot(c_off + k, c_off)

    def apply_const_poly_in_place(c_off: int, poly_const: int, *, inverse: bool = False) -> None:
        # In-place pure-CX multiplication of c[0..degree-1] by fixed invertible constant in GF(2^degree)
        mat = np.zeros((degree, degree), dtype=np.uint8)
        for col in range(degree):
            prod = gf_poly_mul_mod(1 << col, poly_const, mod_poly, degree)
            for r in range(degree):
                mat[r, col] = (prod >> r) & 1
        if inverse:
            # Invert over GF(2)
            aug = np.hstack([mat, np.eye(degree, dtype=np.uint8)])
            for col in range(degree):
                piv = next(r for r in range(col, degree) if aug[r, col])
                if piv != col:
                    aug[[col, piv]] = aug[[piv, col]]
                for r in range(degree):
                    if r != col and aug[r, col]:
                        aug[r] ^= aug[col]
            mat = aug[:, degree:]
        cur_vec = np.array(wires[c_off : c_off + degree], dtype=np.uint8)
        out_vec = (mat @ cur_vec) & 1
        for r in range(degree):
            wires[c_off + r] = int(out_vec[r])

    def modshift(c_off: int) -> None:
        top = wires[c_off + degree - 1]
        for idx in range(degree - 1, 0, -1):
            wires[c_off + idx] = wires[c_off + idx - 1]
        wires[c_off] = top
        for idx in range(1, degree):
            if (mod_poly >> idx) & 1:
                wires[c_off + idx] ^= top

    k = degree - degree // 2
    one_plus_xk = 1 | (1 << k)
    xk_const = 1 << k
    # Pre-scale target `c` in place by x^{-k} mod m(x) (0 Toffolis, pure CXs) so van Hoof's
    # in-place `x^k * c_init + a * b` accumulation lands on exact `c_init ^ (a * b mod m(x))`!
    apply_const_poly_in_place(2 * degree, xk_const, inverse=True)
    add_range(degree - k, k, 0)
    add_range(degree - k, degree + k, degree)
    kmult(k, 0, degree, 2 * degree)
    add_range(degree - k, degree + k, degree)
    add_range(degree - k, k, 0)
    apply_const_poly_in_place(2 * degree, one_plus_xk, inverse=True)
    kmult(degree - k, k, degree + k, 2 * degree)
    for _ in range(k):
        modshift(2 * degree)
    kmult(k, 0, degree, 2 * degree)
    apply_const_poly_in_place(2 * degree, one_plus_xk, inverse=False)

    out_a = sum(wires[i] << i for i in range(degree))
    out_b = sum(wires[degree + i] << i for i in range(degree))
    out_c = sum(wires[2 * degree + i] << i for i in range(degree))
    return (out_a, out_b, out_c), toffolis[0]


def simulate_gf2_mul_mbuc(
    input_amps: np.ndarray,
    *,
    degree: int,
    mod_poly: int,
    measured_mask: int,
) -> np.ndarray:
    """Verify 0-Toffoli GF2MulMBUC: X-measure |a*b> -> m, then cancel (-1)^{<m, a*b>} via bilinear CZ."""
    dim = 1 << degree
    if input_amps.shape != (dim, dim):
        raise ValueError(f"Expected ({dim}, {dim}) state tensor over (a, b).")

    # Build classical m x m F_2 bilinear form M_m where (a^T M_m b) mod 2 == popcount(m & (a * b)) mod 2
    m_form = np.zeros((degree, degree), dtype=np.uint8)
    for i in range(degree):
        for j in range(degree):
            prod_ij = gf_poly_mul_mod(1 << i, 1 << j, mod_poly, degree)
            m_form[i, j] = (prod_ij & measured_mask).bit_count() & 1

    # Phase imparted by X-basis measurement outcome `measured_mask`:
    phased = input_amps.copy()
    for a in range(dim):
        for b in range(dim):
            p = gf_poly_mul_mod(a, b, mod_poly, degree)
            if (p & measured_mask).bit_count() & 1:
                phased[a, b] *= -1.0

    # Zero-Toffoli Clifford CZ bilinear phase cancellation using M_m:
    repaired = phased.copy()
    for a in range(dim):
        a_vec = np.array([(a >> i) & 1 for i in range(degree)], dtype=np.uint8)
        row_mask_vec = (a_vec @ m_form) & 1
        row_mask = sum(int(row_mask_vec[j]) << j for j in range(degree))
        for b in range(dim):
            if (b & row_mask).bit_count() & 1:
                repaired[a, b] *= -1.0
    return repaired
