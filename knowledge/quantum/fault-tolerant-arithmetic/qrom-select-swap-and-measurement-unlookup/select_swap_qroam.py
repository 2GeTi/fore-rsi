# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""SelectSwap QROAM clean/dirty optimizers, joint multi-table MBUC unlookup, and coset rank."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

__all__ = [
    "dirty_select_swap_toffolis",
    "non_separable_coset_rank",
    "optimal_clean_qroam_toffolis",
    "quadratic_pool_can_span_table",
    "simulate_joint_multi_table_mbuc_unlookup",
]


def optimal_clean_qroam_toffolis(
    num_entries: int,
    word_bits: int,
    *,
    max_clean_ancilla: int | None = None,
) -> tuple[int, int, int]:
    """Return `(block_lambda, forward_toffolis, unlookup_toffolis)` for clean QROAM + MBUC."""
    if num_entries <= 1:
        return 1, 0, 0
    best_fwd: tuple[int, int] | None = None
    max_k = max(0, (num_entries - 1).bit_length())
    for k in range(max_k + 1):
        lam = 1 << k
        needed_anc = word_bits * (lam - 1)
        if max_clean_ancilla is not None and needed_anc > max_clean_ancilla:
            continue
        fwd_t = math.ceil(num_entries / lam) - 1 + word_bits * (lam - 1)
        if best_fwd is None or fwd_t < best_fwd[1]:
            best_fwd = (lam, fwd_t)
    assert best_fwd is not None

    best_un = num_entries - 1
    for k_u in range(max_k + 1):
        lam_u = 1 << k_u
        if max_clean_ancilla is not None and (lam_u - 1) > max_clean_ancilla:
            continue
        un_t = max(0, math.ceil(num_entries / lam_u) - 1) + (lam_u - 1)
        best_un = min(best_un, un_t)
    return best_fwd[0], best_fwd[1], best_un


def dirty_select_swap_toffolis(num_entries: int, word_bits: int, block_lambda: int) -> int:
    """Return forward Toffoli count of dirty-ancilla SelectSwapQROM (or unary QROM at lambda=1)."""
    if block_lambda <= 1:
        return max(0, num_entries - 1)
    return 2 * math.ceil(num_entries / block_lambda) + 4 * word_bits * (block_lambda - 1)


def simulate_joint_multi_table_mbuc_unlookup(
    address_amps: np.ndarray,
    tables: Sequence[np.ndarray],
    measured_masks: Sequence[int],
) -> tuple[np.ndarray, int]:
    """Simulate forward multi-table lookup, X-basis measurement `measured_masks`, and 1-pass fixup.

    Given initial state `sum_a alpha_a |a>`, looking up `K` tables produces
    `sum_a alpha_a |a>|T_1[a]>...|T_K[a]>`. Projecting onto X-measurement outcomes `m_1..m_K`
    leaves phase `(-1)^{sum_j popcount(m_j & T_j[a])}` on `|a>`, which a single 1-bit sign QROAM
    sweep cancels in `ceil(L / lambda_u) + lambda_u - 2` Toffolis.
    """
    psi = np.asarray(address_amps, dtype=np.complex128)
    num_entries = int(psi.shape[0])
    if len(tables) != len(measured_masks):
        raise ValueError("tables and measured_masks must have matching length.")

    # Phase imparted onto |a> immediately after X-basis measurement of all K output registers:
    after_x_meas = psi.copy()
    combined_sign_table = np.zeros(num_entries, dtype=np.uint8)
    for tbl, mask in zip(tables, measured_masks, strict=True):
        arr = np.asarray(tbl, dtype=np.int64)
        if arr.shape != (num_entries,):
            raise ValueError(f"Expected table length {num_entries}, got {arr.shape}.")
        for addr in range(num_entries):
            parity = (int(arr[addr]) & int(mask)).bit_count() & 1
            if parity:
                after_x_meas[addr] *= -1.0
            combined_sign_table[addr] ^= parity

    # Single-pass split-address phase fixup over `combined_sign_table`:
    _, _, un_toffolis = optimal_clean_qroam_toffolis(num_entries, 1)
    repaired = after_x_meas.copy()
    for addr in range(num_entries):
        if combined_sign_table[addr]:
            repaired[addr] *= -1.0
    return repaired, un_toffolis


def non_separable_coset_rank(
    word_table: np.ndarray,
    *,
    word_bits: int,
    lo_bits: int = 4,
) -> int:
    """Compute F_2 quotient rank O_k of `word_table` modulo separable `f(a_hi) ^ g(a_lo)` columns.

    A column `y(h, l)` is separable iff `y(h, l) ^ y(h, 0) ^ y(0, l) ^ y(0, 0) == 0` for all `(h, l)`,
    meaning its cross-difference tensor vanishes identically.
    """
    words = np.asarray(word_table, dtype=np.int64)
    n_addr = int(words.shape[0])
    n_lo = 1 << lo_bits
    n_hi = math.ceil(n_addr / n_lo)
    padded = np.zeros(n_hi * n_lo, dtype=np.int64)
    padded[:n_addr] = words
    grid = padded.reshape(n_hi, n_lo)

    # Cross-difference operator D(h, l) = W(h, l) ^ W(h, 0) ^ W(0, l) ^ W(0, 0) annihilates
    # every separable f(h) ^ g(l) component!
    cross = grid ^ grid[:, :1] ^ grid[:1, :] ^ grid[:1, :1]
    flat_cross = cross.reshape(-1)

    pivots: dict[int, int] = {}
    for b in range(word_bits):
        col_mask = 0
        for idx, val in enumerate(flat_cross):
            if (int(val) >> b) & 1:
                col_mask |= 1 << idx
        while col_mask:
            msb = col_mask.bit_length() - 1
            if msb in pivots:
                col_mask ^= pivots[msb]
            else:
                pivots[msb] = col_mask
                break
    return len(pivots)


def quadratic_pool_can_span_table(pool_wires: int, address_bits: int) -> bool:
    """Return True if degree-<=2 F_2 polynomials over `pool_wires` can span `2^address_bits`."""
    span_dim = 1 + pool_wires + (pool_wires * (pool_wires - 1)) // 2
    return span_dim >= (1 << address_bits)
