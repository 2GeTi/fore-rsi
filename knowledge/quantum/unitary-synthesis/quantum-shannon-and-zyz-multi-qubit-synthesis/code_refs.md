<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Quantum Shannon Decomposition and Walsh-Gray Multiplexers

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Recursive QSD with two-qubit diagonal absorption | [Qiskit/qiskit@941bd1a3](https://github.com/Qiskit/qiskit/blob/941bd1a3/qiskit/synthesis/unitary/qsd.py) | `qiskit/synthesis/unitary/qsd.py` | `qs_decomposition`, `_demultiplex` |
| QSD & Block-ZXZ multi-qubit synthesis passes | [BQSKit/bqskit@9324d64a](https://github.com/BQSKit/bqskit/blob/9324d64a/bqskit/passes/synthesis/qsd.py) | `bqskit/passes/synthesis/{qsd,bzxz}.py` | `FullQSDPass`, `BlockZXZPass` |
| Three-qubit & multi-qubit Shannon squash | [Quantinuum/tket@45f7d779](https://github.com/Quantinuum/tket/blob/45f7d779/tket/src/Transformations/ThreeQubitSquash.cpp) | `tket/src/Transformations/ThreeQubitSquash.cpp` | `three_qubit_squash` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./qsd_synthesis.py` | `Gate`, `QsdSynthesisResult`, `cosine_sine_decompose`, `demultiplex_pair`, `synthesize_qsd`, `walsh_gray_multiplexer` | Single-SVD orthogonal-completion CSD, Hermitian-stabilized unitary demultiplexing, reflected Gray-code multiplexers, and 2-qubit Cartan KAK base termination |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second unitary verification of 3-qubit (20 CNOT) and 4-qubit (100 CNOT) synthesis, degenerate Toffoli stability, and sparse-block inflation gating |
