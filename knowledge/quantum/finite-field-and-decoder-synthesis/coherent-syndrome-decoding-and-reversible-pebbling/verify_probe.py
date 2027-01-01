# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `coherent_bm_pebble.py`."""

from __future__ import annotations

import time

import numpy as np
from coherent_bm_pebble import (
    base_field_collision_probability,
    binomial_upper_confidence_bound,
    branchless_berlekamp_massey,
    gf256_mul,
    quadratic_extension_has_base_roots,
    restore_high_syndromes_ascending,
    zero_high_syndromes_descending,
)


def _alpha_pow(exp: int) -> int:
    res = 1
    base = 2  # primitive element in GF(2^8) mod 0x11D
    e = exp % 255
    while e:
        if e & 1:
            res = gf256_mul(res, base)
        base = gf256_mul(base, base)
        e >>= 1
    return res


def run_falsification_probe() -> None:
    """Verify branchless BM, descending syndrome reclamation, CRT root collisions, and CP step."""
    started = time.perf_counter()
    rng = np.random.default_rng(7012)

    n_syn = 16
    ell = 8
    alpha_pows = [_alpha_pow(e) for e in range(255)]
    x_inv_powers = [
        [alpha_pows[((255 - pos) * degree) % 255] for degree in range(ell + 1)]
        for pos in range(255)
    ]
    # 1. Test across ALL error weights w in 0..8 (including w=0, 1, 2 under-full rank cases!).
    for idx in range(200):
        weight = idx % (ell + 1)
        positions = rng.choice(255, size=weight, replace=False).tolist() if weight > 0 else []
        values = [int(rng.integers(1, 256)) for _ in range(weight)]
        syndromes = []
        for s_i in range(n_syn):
            acc = 0
            for pos, val in zip(positions, values, strict=True):
                acc ^= gf256_mul(val, alpha_pows[((s_i + 1) * pos) % 255])
            syndromes.append(acc)

        sigma = branchless_berlekamp_massey(syndromes)
        assert sigma[0] == 1
        # Verify roots of sigma match exact error locations!
        found_positions = []
        for pos in range(255):
            val_poly = 0
            for coef, x_pw in zip(sigma, x_inv_powers[pos], strict=True):
                val_poly ^= gf256_mul(coef, x_pw)
            if val_poly == 0:
                found_positions.append(pos)
        assert sorted(found_positions) == sorted(positions)

        # 2. Descending key-equation zeroing deterministically zeroes top `ell` syndromes to 0!
        zeroed = zero_high_syndromes_descending(syndromes, sigma, num_reclaim=ell)
        assert zeroed[ell:] == [0] * ell
        assert zeroed[:ell] == syndromes[:ell]
        restored = restore_high_syndromes_ascending(zeroed, sigma, num_reclaim=ell)
        assert restored == syndromes

    # Counterexample: sweeping in ascending order corrupts high syndromes instead of zeroing them!
    synd_ce = [
        gf256_mul(1, _alpha_pow((s_i + 1) * 3))
        ^ gf256_mul(5, _alpha_pow((s_i + 1) * 17))
        ^ gf256_mul(9, _alpha_pow((s_i + 1) * 44))
        for s_i in range(n_syn)
    ]
    sig_ce = branchless_berlekamp_massey(synd_ce)
    wrong_asc = list(synd_ce)
    for m in range(ell):
        t_idx = ell + m
        rhs = 0
        for j in range(1, ell + 1):
            rhs ^= gf256_mul(sig_ce[j], wrong_asc[t_idx - j])
        wrong_asc[t_idx] ^= rhs
    assert any(v != 0 for v in wrong_asc[ell:])  # Ascending order leaves non-zero garbage!

    # 3. Base-field vs irreducible quadratic extension CRT collision probability.
    p_coll_16 = base_field_collision_probability(4095, error_weight=31, num_nodes=16)
    assert 0.11 < p_coll_16 < 0.12  # ~11.46% collision rate on 16 GF(2^12) real points!
    irred_kappas = [k for k in range(1, 256) if not quadratic_extension_has_base_roots(k)]
    assert len(irred_kappas) == 128  # Exactly half of GF(2^8) yields root-free quadratic places!

    # 4. General one-sided binomial confidence-bound jump from 0 -> 1 error in N=10,000 trials.
    eps0 = binomial_upper_confidence_bound(0, 10_000, delta=1.0e-6)
    eps1 = binomial_upper_confidence_bound(1, 10_000, delta=1.0e-6)
    step_pct = (eps1 / eps0 - 1.0) * 100.0
    assert abs(eps0 - 0.001381) < 1e-5
    assert abs(eps1 - 0.001668) < 1e-5
    assert step_pct > 20.0

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1500.0
    print(
        f"Coherent BM, syndrome-zeroing & CRT collision probe passed in {elapsed_ms:.1f} ms "
        f"(200 multi-weight shots 0 err; base-CRT collide={p_coll_16 * 100:.2f}% vs ext=0%; "
        f"0->1 err upper-bound jump=+{step_pct:.1f}%)"
    )


if __name__ == "__main__":
    run_falsification_probe()
