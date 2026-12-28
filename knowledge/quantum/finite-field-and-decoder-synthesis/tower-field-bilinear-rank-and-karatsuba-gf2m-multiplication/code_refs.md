<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Composite Tower-Field Bilinear Rank, Zero-Ancilla Karatsuba, and Broadcast Codes

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Karatsuba $\mathbb{F}_{2^m}$ multiplication & linear synthesis | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/gf_arithmetic/gf2_multiplication.py) | `qualtran/bloqs/gf_arithmetic/gf2_multiplication.py` | `GF2Multiplication`, `GF2MulViaKaratsuba`, `SynthesizeLRCircuit` |
| Itoh-Tsujii Frobenius inversion & 0-T squaring | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/gf_arithmetic/gf2_inverse.py) | `qualtran/bloqs/gf_arithmetic/{gf2_inverse,gf2_square}.py` | `GF2Inverse`, `GF2Square` |
| Zero-extra-work-ancilla modular binary Karatsuba & PLU | [ikbenbeter/QMKMBP@7defab94](https://github.com/ikbenbeter/QMKMBP/blob/7defab94/ModKaratsuba.java) | `ModKaratsuba.java`, `Karatsuba.java`, `PLU.java` | `ModKaratsuba.modmult`, `Karatsuba.kmult`, `PLU` |
| Minimum-AND binary polynomial multiplication SLPs | [usnistgov/Circuits@12030e31](https://github.com/usnistgov/Circuits/tree/12030e31) | `data/`, `src/` | Minimum-AND quadratic polynomial multipliers |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./gf2m_tower_karatsuba.py` | `build_poly_to_tower_isomorphism_gf4096`, `gf8_winograd_6and_mul`, `gf4096_tower_42and_mul`, `itoh_tsujii_gf4096_inv`, `simulate_gf2_mul_mbuc`, `zero_ancilla_mod_karatsuba_gf2m` | 42-Toffoli $\mathbb{F}_{(2^3)^4}$ composite tower multiplication, explicit $12 \times 12$ $\mathbb{F}_2$ polynomial-to-tower isomorphism $T$, 0-extra-work-ancilla van Hoof modular Karatsuba on $3m$ wires, 5-multiply Itoh-Tsujii Frobenius inversion, and 0-Toffoli `GF2MulMBUC` statevector phase fixup |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second verification of 42-AND $\mathbb{F}_{(2^3)^4}$ algebraic field axioms and explicit isomorphism $T$ against $\mathbb{F}_2[x]/(x^{12}+x^7+x^6+x^5+x^3+x+1)$, 0-ancilla modular Karatsuba parity over $\mathbb{F}_{2^8}$ and $\mathbb{F}_{2^{12}}$, Itoh-Tsujii $a \cdot a^{-1} = 1$ (and $0 \mapsto 0$), and 0-Toffoli bilinear MBUC |
