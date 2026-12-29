<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Equality Saturation Over Circuit E-Graphs

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Deferred congruence closure & e-class extraction | [egraphs-good/egg@f42b74f4](https://github.com/egraphs-good/egg/tree/f42b74f4) | `src/{egraph,extract}.rs` | `EGraph::rebuild`, `Extractor::find_best` |
| ECC verified rewrite generation & circuit superoptimization | [quantum-compiler/quartz@f2a5b6bc](https://github.com/quantum-compiler/quartz/tree/f2a5b6bc) | `src/quartz/{tasograph,verifier}/` | `Graph::xfers`, `Verifier::verify` |
| Decision-diagram circuit equivalence checking | [cda-tum/mqt-qcec@1d45b2b8](https://github.com/cda-tum/mqt-qcec/tree/1d45b2b8) | `src/checker/dd/` | `DDEquivalenceChecker` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./circuit_egraph.py` | `CircuitEGraph`, `ENode`, `Gate`, `greedy_peephole_baseline`, `saturate_quantum_window`, `simulate_symbolic_unitary` | Non-destructive e-graph congruence closure over CNOT-Hadamard flips and 2-to-3 CNOT commutator triangles with Bellman-Ford positive-weight DP extraction |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second unitary check escaping 5-CNOT commutator and 6-gate Hadamard orientation local minima under bounded `max_enodes` caps |
