<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Pauli-Axis Commutation DAGs and Two-Qubit Resynthesis

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Commutation DAG & two-qubit block consolidation | [Qiskit/qiskit@941bd1a3](https://github.com/Qiskit/qiskit/blob/941bd1a3/qiskit/transpiler/passes/optimization/commutative_inverse_cancellation.py) | `qiskit/transpiler/passes/optimization/{commutation_analysis,commutative_inverse_cancellation,consolidate_blocks}.py` | `CommutationAnalysis`, `CommutativeInverseCancellation`, `ConsolidateBlocks` |
| Commutation-aware peephole & two-qubit KAK squash | [Quantinuum/tket@45f7d779](https://github.com/Quantinuum/tket/blob/45f7d779/tket/src/Transformations/BasicOptimisation.cpp) | `tket/src/Transformations/{BasicOptimisation,RedundancyRemoval}.cpp` | `commute_through_multis`, `KAKDecomposition`, `remove_redundancies` |
| Diagonal commutation & inverse gate scan | [zxcalc/quizx@cf0e9a18](https://github.com/zxcalc/quizx/blob/cf0e9a18/quizx/src/optimize_circuit.rs) | `quizx/src/optimize_circuit.rs` | `Circuit::optimize`, `gates_commute` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./commutation_kak_opt.py` | `gate_wire_axis`, `gates_commute`, `optimize_commutation_and_2q_blocks` | Linear-time Pauli-axis commuting epoch cancellation of non-adjacent CNOT/rotation pairs paired with connected two-qubit KAK superblock resynthesis |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second unitary verification of cascaded non-adjacent CNOT cancellation, KAK block consolidation, and anti-commuting three-wire junction preservation |
