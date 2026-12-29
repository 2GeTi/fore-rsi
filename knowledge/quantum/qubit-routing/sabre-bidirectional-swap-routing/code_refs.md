<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: SABRE Bidirectional Layout and Decay-Weighted Routing

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Multi-trial SABRE layout & SWAP routing passes | [Qiskit/qiskit@941bd1a3](https://github.com/Qiskit/qiskit/blob/941bd1a3/qiskit/transpiler/passes/routing/sabre_swap.py) | `qiskit/transpiler/passes/{layout/sabre_layout,routing/sabre_swap}.py` | `SabreLayout`, `SabreSwap` |
| Generalized SABRE forward/reverse lookahead engine | [BQSKit/bqskit@9324d64a](https://github.com/BQSKit/bqskit/blob/9324d64a/bqskit/passes/mapping/sabre.py) | `bqskit/passes/mapping/{sabre,layout/sabre,routing/sabre}.py` | `GeneralizedSabreAlgorithm.forward_pass` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./sabre_router.py` | `Gate`, `RoutedCircuit`, `all_pairs_shortest_paths`, `layout_permutation_matrix`, `sabre_compile`, `simulate_circuit_unitary` | Multi-seed forward-reverse layout discovery, decay-weighted front-plus-extended lookahead SWAP selection, deadlock escape, and 4-to-2 CNOT-SWAP absorption |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second permutation-adjusted $P_{\text{final}}^\dagger U_{\text{phys}} P_{\text{init}} = U_{\text{logical}}$ check and zero-SWAP hidden-isomorphism discovery |
