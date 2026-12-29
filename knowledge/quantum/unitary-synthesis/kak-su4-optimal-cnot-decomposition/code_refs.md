<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Cartan KAK Two-Qubit Unitary Decomposition

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Magic-basis Weyl chamber 0/1/2/3-CNOT decomposer | [Qiskit/qiskit@941bd1a3](https://github.com/Qiskit/qiskit/blob/941bd1a3/qiskit/synthesis/two_qubit/two_qubit_decompose.py) | `qiskit/synthesis/two_qubit/two_qubit_decompose.py` | `TwoQubitWeylDecomposition`, `TwoQubitBasisDecomposer` |
| Two-qubit KAK & fidelity-aware squash transformation | [Quantinuum/tket@45f7d779](https://github.com/Quantinuum/tket/blob/45f7d779/tket/src/Transformations/Decomposition.cpp) | `tket/src/Transformations/{BasicOptimisation,Decomposition}.cpp` | `KAKDecomposition`, `two_qubit_squash` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./kak_su4.py` | `Gate`, `KakDecomposition`, `decompose_su4_kak`, `simulate_two_qubit_circuit`, `weyl_matrix`, `zyz_euler_angles` | Degeneracy-safe Magic-basis Hermitian eigendecomposition, canonical Weyl chamber folding, and exact 0, 1, 2, or 3 CNOT Vatan-Williams synthesis |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second $< 10^{-10}$ Frobenius error across all four analytical CNOT strata, 40 Haar-random $U(4)$ matrices, and the 2-CNOT partial-entangler floor |
