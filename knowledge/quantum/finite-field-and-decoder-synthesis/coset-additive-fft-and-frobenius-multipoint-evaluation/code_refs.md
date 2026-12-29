<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: In-Place Coset Additive FFTs, Frobenius Orbits, and Vandermonde Mask Gauges

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Additive FFT multipoint evaluation & root scan | [PQClean/PQClean@29639360](https://github.com/PQClean/PQClean/tree/29639360/crypto_kem/mceliece348864/clean) | `crypto_kem/mceliece348864/clean/{fft,root}.c` | `fft`, `root` |
| Reversible $\mathbb{F}_2$-linear and Frobenius `CX` synthesis | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/gf_arithmetic/gf2_square.py) | `qualtran/bloqs/gf_arithmetic/{gf2_square,gf2_multiplication}.py` | `GF2Square`, `SynthesizeLRCircuit` |
| Minimum-XOR straight-line programs for constant field maps | [rub-hgi/shorter_linear_slps_for_mds_matrices@1de21b4e](https://github.com/rub-hgi/shorter_linear_slps_for_mds_matrices/blob/1de21b4e/slp_heuristic.cpp) | `slp_heuristic.cpp`, `paar.cpp` | `PickNewBaseElement`, `paar_algorithm` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./additive_fft_frobenius.py` | `LchSubspaceBasis`, `evaluate_coset_in_place_and_restore`, `frobenius_square_f2_matrix`, `lch_coset_butterfly_in_place`, `project_masks_onto_syndromes` | Zero-Toffoli, zero-extra-register Lin-Chung-Han $2^r$-point affine-coset additive FFT and exact in-place restoration, $\mathbb{F}_2$-linear Frobenius `CX` matrix, and rank-$n$ trace-Gram Vandermonde syndrome-mask gauge projection |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second verification across all 256 points of $\mathbb{F}_{2^8}$ via $16 \times 16$-point in-place LCH cosets (`0` Toffolis, `0` extra registers), Frobenius `CX` squaring parity, and $255 \to 239$ active-mask Vandermonde projection equivalence |
