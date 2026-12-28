<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Branchless Berlekamp-Massey, Key-Equation Syndrome Zeroing, and Extension-Field CRT

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Reversible pebbling & hierarchical memory uncomputation | [gmeuli/caterpillar@70826d2a](https://github.com/gmeuli/caterpillar/tree/70826d2a) | `include/caterpillar/synthesis/` | `pebble_solver`, `eager_pebbling` |
| Constant-time algebraic BCH/Goppa Berlekamp-Massey reference | [PQClean/PQClean@29639360](https://github.com/PQClean/PQClean/tree/29639360/crypto_kem/mceliece348864/clean) | `crypto_kem/mceliece348864/clean/bm.c` | `bm` (division-free constant-time Berlekamp-Massey) |
| Extension-field arithmetic & Itoh-Tsujii inversion | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/gf_arithmetic/gf2_inverse.py) | `qualtran/bloqs/gf_arithmetic/gf2_inverse.py` | `GF2Inverse` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./coherent_bm_pebble.py` | `base_field_collision_probability`, `binomial_upper_confidence_bound`, `branchless_berlekamp_massey`, `quadratic_extension_has_base_roots`, `restore_high_syndromes_ascending`, `zero_high_syndromes_descending` | Branchless division-free Berlekamp-Massey across weights $0 \dots \ell$, zero-pivot-free descending key-equation syndrome reclamation, $\mathbb{F}_{2^{2b}} \setminus \mathbb{F}_{2^b}$ zero-collision verification, and one-sided Clopper-Pearson binomial confidence bounds |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second verification across 200 multi-weight error vectors ($w \in \{0 \dots 8\}$ over $\mathbb{F}_{2^8}$), ascending-order corruption counterexample, $11.46\%$ base-field collision vs $0\%$ quadratic CRT, and $+20.8\%$ Clopper-Pearson upper-bound jump from $0 \to 1$ error |
