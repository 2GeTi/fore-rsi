<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Unitary synthesis

- [Cartan KAK Decomposition Synthesizes Arbitrary Two-Qubit Unitaries in Minimal 0 to 3 CNOTs](kak-su4-optimal-cnot-decomposition.md): Cartan KAK decomposition factors any two-qubit operator in $U(4)$ into four single-qubit rotations surrounding a canonical Weyl interaction $\exp(i(a X \otimes X + b Y \otimes Y + c Z \otimes Z))$. Inspecting the Weyl chamber coordinates $(a, b, c)$ selects the exact 0, 1, 2, or 3 CNOT circuit minimum without numerical search, collapsing long two-qubit…
- [Quantum Shannon Decomposition and Walsh-Gray Multiplexers Synthesize Multi-Qubit Unitaries Within Twice the Counting Bound](quantum-shannon-and-zyz-multi-qubit-synthesis.md): Quantum Shannon Decomposition (QSD) factors any $n$-qubit operator in $U(2^n)$ recursively through Cosine-Sine Decomposition and unitary demultiplexing into four $(n-1)$-qubit unitaries interleaved with three uniformly controlled single-qubit rotations. Synthesizing each uniformly controlled rotation via reflected Gray-code CNOT schedules and terminating…
