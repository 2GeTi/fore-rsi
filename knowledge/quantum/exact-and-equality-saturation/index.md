<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Exact and equality saturation

- [Equality Saturation Over Circuit E-Graphs Escapes Peephole Phase-Ordering Local Minima](egraph-equality-saturation-peephole-optimization.md): Greedy peephole compilers apply rewrite rules destructively one by one, trapping circuits in local minima whenever an intermediate gate-count-neutral or gate-inflating rewrite (such as Hadamard CNOT orientation reversal or the three-wire CNOT Yang-Baxter triangle law) is required to unlock downstream cancellations. Equality saturation represents millions…
- [Phase-Polynomial Parity Factorization and Third-Order Reed-Muller Destruction Reduce T-Count Beyond Binary ZX Fusion](phase-polynomial-todd-third-order-t-reduction.md): Every Hadamard-free `{CNOT, CZ, S, T}` subcircuit acts diagonally up to an invertible $\mathbb{F}_2$ linear basis permutation, mapping $|x\rangle \mapsto e^{i \frac{\pi}{4} f(x)} |A x\rangle$ for a $\mathbb{Z}_8$-weighted parity polynomial $f(x)$ [1, 2]. Because binary ZX gadget fusion merges only identical parity sets, applying weight-4 punctured…
