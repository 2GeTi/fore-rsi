<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Phase-Polynomial Parity Factorization and Third-Order Reed-Muller Destruction

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Third-order TODD tensor destructor & GraySynth | [Quantomatic/pyzx@ded8379b](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/todd.py) | `pyzx/{todd,parity_network}.py` | `todd_simp`, `MultiLinearPoly`, `parity_network` |
| Phase-polynomial boxes & linear synthesis passes | [Quantinuum/tket@45f7d779](https://github.com/Quantinuum/tket/blob/45f7d779/tket/src/Transformations/PhaseOptimisation.cpp) | `tket/src/Transformations/PhaseOptimisation.cpp` | `smash_CX_PhasePolyBox`, `optimise_PhasePolyBox` |
| Rust phase-gadget & Clifford+T simplification | [zxcalc/quizx@cf0e9a18](https://github.com/zxcalc/quizx/blob/cf0e9a18/quizx/src/simplify.rs) | `quizx/src/simplify.rs` | `full_simp`, `clifford_simp` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./phase_poly_todd.py` | `MultiLinearZ8`, `PhaseGate`, `PhasePolyOptResult`, `optimize_hadamard_free_phase_poly`, `simulate_phase_poly_unitary` | Exact $\mathbb{Z}_8$ multilinear spectrum tracking, 15-term punctured Reed-Muller 4D parity destruction, Clifford $S / Z / \mathrm{CZ}$ residual emission, and PMH output parity synthesis |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second $2^n \times 2^n$ unitary verification of $14 \to 1$ $T$-gate collapse, 5-qubit $11 \to 4$ $T$-gate reduction, and $\le 7$-parity irreducibility floor |
