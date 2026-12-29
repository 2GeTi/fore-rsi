# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `gf2m_tower_karatsuba.py`."""

from __future__ import annotations

import time

import numpy as np
from gf2m_tower_karatsuba import (
    build_poly_to_tower_isomorphism_gf4096,
    gf4096_tower_42and_mul,
    gf_poly_mul_mod,
    itoh_tsujii_gf4096_inv,
    simulate_gf2_mul_mbuc,
    zero_ancilla_mod_karatsuba_gf2m,
)


def _apply_f2_matrix_12(mat: np.ndarray, val: int) -> int:
    vec = np.array([(val >> i) & 1 for i in range(12)], dtype=np.uint8)
    out = (mat @ vec) & 1
    return sum(int(out[i]) << i for i in range(12))


def run_falsification_probe() -> None:
    """Verify 42-AND GF((2^3)^4) tower field, 0-ancilla modular Karatsuba, Itoh-Tsujii, and MBUC."""
    started = time.perf_counter()
    rng = np.random.default_rng(4096)

    # 1. Verify GF((2^3)^4) 42-Toffoli tower multiplier satisfies field axioms & 5-mul Itoh-Tsujii inverse!
    assert itoh_tsujii_gf4096_inv(0) == (0, 210)  # Safe 0 -> 0 preservation!
    for _ in range(40):
        x = int(rng.integers(1, 4096))
        y = int(rng.integers(1, 4096))
        z = int(rng.integers(1, 4096))
        xy, c_xy = gf4096_tower_42and_mul(x, y)
        yx, _ = gf4096_tower_42and_mul(y, x)
        assert c_xy == 42 < 144  # Strictly 42 AND gates vs 144 schoolbook!
        assert (
            xy == yx and xy != 0
        )  # Zero-divisor-free integral domain (y^4 + y + 1 irreducible over GF(8))
        # Distributivity & associativity
        x_yz, _ = gf4096_tower_42and_mul(x, y ^ z)
        xz, _ = gf4096_tower_42and_mul(x, z)
        assert x_yz == (xy ^ xz)
        # Itoh-Tsujii inversion: x * x^{-1} == 1 (0b001 in constant limb r0)
        x_inv, inv_ands = itoh_tsujii_gf4096_inv(x)
        assert inv_ands == 210
        one_chk, _ = gf4096_tower_42and_mul(x, x_inv)
        assert one_chk == 1

    # 1b. Construct and verify explicit F_2 isomorphism T: F_2[x]/(mod12) -> GF((2^3)^4).
    mod12 = (1 << 12) | (1 << 7) | (1 << 6) | (1 << 5) | (1 << 3) | (1 << 1) | 1
    t_mat, t_inv = build_poly_to_tower_isomorphism_gf4096(mod12)
    assert np.array_equal((t_mat @ t_inv) & 1, np.eye(12, dtype=np.uint8))
    for i in range(12):
        for j in range(12):
            a_poly, b_poly = 1 << i, 1 << j
            p_poly = gf_poly_mul_mod(a_poly, b_poly, mod12, 12)
            p_tower, _ = gf4096_tower_42and_mul(
                _apply_f2_matrix_12(t_mat, a_poly),
                _apply_f2_matrix_12(t_mat, b_poly),
            )
            assert p_tower == _apply_f2_matrix_12(t_mat, p_poly)
    for _ in range(30):
        a_p = int(rng.integers(0, 4096))
        b_p = int(rng.integers(0, 4096))
        p_t, _ = gf4096_tower_42and_mul(
            _apply_f2_matrix_12(t_mat, a_p),
            _apply_f2_matrix_12(t_mat, b_p),
        )
        assert _apply_f2_matrix_12(t_inv, p_t) == gf_poly_mul_mod(a_p, b_p, mod12, 12)

    # 2. Verify van Hoof's 3m-wire (0 extra work ancilla) modular Karatsuba over GF(2^8) and GF(2^12).
    mod8 = 0x11B  # AES x^8 + x^4 + x^3 + x + 1
    for _ in range(25):
        a8, b8, c8 = (int(rng.integers(0, 256)) for _ in range(3))
        (oa, ob, oc), tof8 = zero_ancilla_mod_karatsuba_gf2m(a8, b8, c8, degree=8, mod_poly=mod8)
        assert (oa, ob) == (a8, b8)
        assert oc == (c8 ^ gf_poly_mul_mod(a8, b8, mod8, 8))
        assert tof8 == 27 < 64

    for _ in range(20):
        a12, b12, c12 = (int(rng.integers(0, 4096)) for _ in range(3))
        (oa, ob, oc), tof12 = zero_ancilla_mod_karatsuba_gf2m(
            a12, b12, c12, degree=12, mod_poly=mod12
        )
        assert (oa, ob) == (a12, b12)
        assert oc == (c12 ^ gf_poly_mul_mod(a12, b12, mod12, 12))
        assert tof12 == 63 < 144

    # 3. Verify 0-Toffoli GF2MulMBUC statevector restoration over GF(2^4) across random measurement masks.
    mod4 = 0b10011  # x^4 + x + 1
    raw = rng.normal(size=(16, 16)) + 1.0j * rng.normal(size=(16, 16))
    psi = raw / np.linalg.norm(raw)
    for mask in (0b0000, 0b0101, 0b1011, 0b1111):
        restored = simulate_gf2_mul_mbuc(psi, degree=4, mod_poly=mod4, measured_mask=mask)
        assert np.allclose(restored, psi, atol=1e-13)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1500.0
    print(
        f"Tower-field 42-AND, isomorphism T, 0-ancilla Karatsuba & GF2MulMBUC probe passed in {elapsed_ms:.1f} ms "
        f"(GF(2^12): schoolbook=144 -> 0-ancilla Karatsuba={tof12} -> GF(8)[y] tower=42 Toffolis)"
    )


if __name__ == "__main__":
    run_falsification_probe()
