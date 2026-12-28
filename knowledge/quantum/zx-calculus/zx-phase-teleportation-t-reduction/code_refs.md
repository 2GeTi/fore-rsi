<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: ZX-Calculus Phase Teleportation

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Symbolic phase teleportation driver | [Quantomatic/pyzx@ded8379b](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/simplify.py) | `pyzx/simplify.py` | `teleport_reduce`, `Simplifier.fuse_phases` |
| Local complementation, pivoting, and gadget fusion | [Quantomatic/pyzx@ded8379b](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/rewrite_rules/merge_phase_gadget_rule.py) | `pyzx/rewrite_rules/{lcomp_rule,pivot_rule,merge_phase_gadget_rule}.py` | `unsafe_lcomp`, `pivot`, `match_phase_gadgets` |
| Rust ZX graph simplification & gate commutation | [zxcalc/quizx@cf0e9a18](https://github.com/zxcalc/quizx/blob/cf0e9a18/quizx/src/simplify.rs) | `quizx/src/{simplify,optimize_circuit}.rs` | `clifford_simp`, `full_simp`, `Circuit::optimize` |
| Pauli exponential tableau & greedy phase optimization | [Quantinuum/tket@45f7d779](https://github.com/Quantinuum/tket/blob/45f7d779/tket/src/Transformations/GreedyPauliOptimisation.cpp) | `tket/src/Transformations/GreedyPauliOptimisation.cpp` | `greedy_pauli_optimisation` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./zx_teleport.py` | `Gate`, `ZXTeleportGraph`, `is_clifford_phase`, `phase_teleport_optimize` | Symbolic ZX Clifford elimination (`lcomp`, `pivot`, gadget pivot) and zero-CNOT-inflation phase fusion back onto the untouched input gate skeleton |
| `./verify_probe.py` | `run_verification_probe` | Sub-second $2^n \times 2^n$ unitary equivalence across `tof_3` ($21 \to 15$ $T$), `mod5_4` ($28 \to 8$ $T$), 25 random 4-qubit circuits, and distinct-parity Hadamard-free irreducibility |
