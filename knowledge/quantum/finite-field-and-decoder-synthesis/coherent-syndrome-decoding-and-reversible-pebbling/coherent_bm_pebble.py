# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Branchless Berlekamp-Massey, descending key-equation syndrome zeroing, and CRT collision math."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

__all__ = [
    "base_field_collision_probability",
    "binomial_upper_confidence_bound",
    "branchless_berlekamp_massey",
    "gf256_inv",
    "gf256_mul",
    "quadratic_extension_has_base_roots",
    "restore_high_syndromes_ascending",
    "zero_high_syndromes_descending",
]

_MOD_GF256 = 0x11D  # Primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (alpha = 2 is primitive!)


def gf256_mul(a: int, b: int) -> int:
    """Multiply two elements in GF(2^8) = F_2[x] / (x^8 + x^4 + x^3 + x^2 + 1)."""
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
    """Fermat inverse a^(254) in GF(2^8), mapping 0 -> 0."""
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


def branchless_berlekamp_massey(syndromes: Sequence[int]) -> list[int]:
    """Division-free branchless projective Berlekamp-Massey returning monic sigma[0..ell].

    Executes identical fixed-length loop structure across every error weight `0 <= w <= ell`
    with zero early exits, followed by a single terminal `sigma[0]^{-1}` normalization.
    """
    n_syn = len(syndromes)
    ell = n_syn // 2
    c_poly = [0] * (ell + 1)
    b_poly = [0] * (ell + 1)
    c_poly[0] = 1
    b_poly[0] = 1
    reg_l = 0
    delta = 1

    for r in range(n_syn):
        # Compute discrepancy d_r = sum_{j=0..ell} C_j * S_{r - j}
        discr = 0
        for j in range(min(ell, r) + 1):
            discr ^= gf256_mul(c_poly[j], syndromes[r - j])

        # Shift B(z) <- z * B(z)
        b_shifted = [0, *b_poly[:ell]]
        swap_cond = (discr != 0) and (2 * reg_l <= r)

        # Projective shared update: C_next = delta * C ^ discr * (z B)
        c_next = [
            gf256_mul(delta, c_poly[j]) ^ gf256_mul(discr, b_shifted[j]) for j in range(ell + 1)
        ]

        # Oblivious conditional mux (single reversible CSWAP layer in quantum circuit)
        if swap_cond:
            b_poly = c_poly
            reg_l = r + 1 - reg_l
            delta = discr
        else:
            b_poly = b_shifted
        c_poly = c_next

    inv0 = gf256_inv(c_poly[0])
    return [gf256_mul(coef, inv0) for coef in c_poly]


def zero_high_syndromes_descending(
    syndromes: Sequence[int],
    locator_monic: Sequence[int],
    num_reclaim: int,
    *,
    gf_mul: Callable[[int, int], int] = gf256_mul,
) -> list[int]:
    """Deterministically zero the top `num_reclaim` syndromes into clean `|0>` workspace."""
    ell = len(locator_monic) - 1
    work = list(syndromes)
    if not (0 <= num_reclaim <= ell):
        raise ValueError(f"num_reclaim must lie in [0, {ell}], got {num_reclaim}.")
    for m in range(ell - 1, ell - 1 - num_reclaim, -1):
        target_idx = ell + m
        rhs = 0
        for j in range(1, ell + 1):
            rhs ^= gf_mul(locator_monic[j], work[target_idx - j])
        work[target_idx] ^= rhs
    return work


def restore_high_syndromes_ascending(
    partially_zeroed: Sequence[int],
    locator_monic: Sequence[int],
    num_reclaim: int,
    *,
    gf_mul: Callable[[int, int], int] = gf256_mul,
) -> list[int]:
    """Exact inverse of `zero_high_syndromes_descending` running in ascending index order."""
    ell = len(locator_monic) - 1
    work = list(partially_zeroed)
    for m in range(ell - num_reclaim, ell):
        target_idx = ell + m
        rhs = 0
        for j in range(1, ell + 1):
            rhs ^= gf_mul(locator_monic[j], work[target_idx - j])
        work[target_idx] ^= rhs
    return work


def base_field_collision_probability(
    field_order_nonzero: int, error_weight: int, num_nodes: int
) -> float:
    """Exact hypergeometric probability that >= 1 of `num_nodes` base-field nodes hits an error root."""
    m = int(field_order_nonzero)
    w = int(error_weight)
    s = int(num_nodes)
    if w <= 0 or s <= 0:
        return 0.0
    if w + s > m:
        return 1.0
    survive = 1.0
    for idx in range(s):
        survive *= float(m - w - idx) / float(m - idx)
    return 1.0 - survive


def quadratic_extension_has_base_roots(kappa_in_gf256: int) -> bool:
    """Return True if z^2 + z + kappa = 0 has any root inside base field GF(2^8).

    Over characteristic 2, z^2 + z + kappa is irreducible over GF(2^b) (hence its roots lie strictly
    in GF(2^{2b}) \\ GF(2^b) and can NEVER collide with any GF(2^b) error root!) iff Tr(kappa) == 1.
    """
    return any((gf256_mul(z, z) ^ z ^ kappa_in_gf256) == 0 for z in range(256))


def binomial_upper_confidence_bound(
    num_errors: int,
    num_shots: int,
    *,
    delta: float = 1.0e-6,
) -> float:
    """Compute one-sided Clopper-Pearson upper confidence bound `eps_plus` at risk `delta`.

    Solves `P(Binomial(num_shots, eps_plus) <= num_errors) = delta` by bisection in log-space.
    """
    if not (0 <= num_errors <= num_shots) or num_shots <= 0:
        raise ValueError("Require 0 <= num_errors <= num_shots and num_shots > 0.")
    if not (0.0 < delta < 1.0):
        raise ValueError("delta must lie strictly in (0, 1).")
    if num_errors == num_shots:
        return 1.0

    target_ln = math.log(delta)
    lo, hi = 0.0, 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if mid <= 0.0:
            lo = mid
            continue
        terms = [
            math.lgamma(num_shots + 1)
            - math.lgamma(j + 1)
            - math.lgamma(num_shots - j + 1)
            + (j * math.log(mid) if j > 0 else 0.0)
            + (num_shots - j) * math.log1p(-mid)
            for j in range(num_errors + 1)
        ]
        m_max = max(terms)
        ln_cdf = m_max + math.log(sum(math.exp(t - m_max) for t in terms))
        if ln_cdf > target_ln:
            lo = mid
        else:
            hi = mid
    return hi
