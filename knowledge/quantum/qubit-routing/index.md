<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Qubit routing

- [Pauli-Axis Commutation DAGs Cancel Non-Adjacent CNOTs and Expose Maximal Two-Qubit KAK Superblocks](commutation-dag-cnot-cancellation-and-two-qubit-resynthesis.md): Adjacent peephole rules miss inverse gate pairs and mergeable rotations whenever commuting operations sit in between on shared wires. Tracking each wire's active Pauli commutation axis ($Z$-diagonal on CNOT controls and $R_z$, $X$-diagonal on CNOT targets and $R_x$) builds a true commutation quotient DAG that cancels non-adjacent `CNOT` pairs, folds…
- [SABRE Bidirectional Layout and Decay-Weighted Routing Minimize Topology SWAP Overhead Without Exponential Search](sabre-bidirectional-swap-routing.md): Mapping an arbitrary quantum circuit onto a restricted physical coupling graph is NP-complete, and exact $A^*$ layer search [4] blows up in memory and runtime past 10 to 15 qubits. SABRE (SWAP-based Bidirectional heuristic search) [1] pairs a decay-weighted two-tier lookahead heuristic with forward-reverse circuit traversal to jointly optimize initial…
