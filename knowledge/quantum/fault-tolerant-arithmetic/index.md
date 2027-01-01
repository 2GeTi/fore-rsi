<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Fault tolerant arithmetic

- [Catalytic Phase-Gradient Registers, Hamming-Weight Coalescing, and Piecewise Minimax Polynomials Compress Rotation Synthesis](catalytic-phase-gradients-and-piecewise-polynomial-phasing.md): Adding a $b$-bit integer register coherently into a reusable catalytic phase-gradient state $|\mathrm{grad}_b\rangle = 2^{-b/2}\sum_{k=0}^{2^b-1} e^{-2\pi i k / 2^b}|k\rangle$ executes arbitrary diagonal, Givens, and discrete Fourier phase rotations in $b - 1$ Toffolis with zero per-call continuous $R_z(\theta)$ decomposition. When a circuit lacks a…
- [Temporary Logical-AND Measurement Uncomputation, Bipolar Controlled Adders, and Spooky-Pebble Bounds Cut Arithmetic T-Count](gidney-temporary-and-mbuc-and-bipolar-adders.md): Replacing symmetric 7-$T$ unitary Toffoli pairs with Craig Gidney's temporary logical-AND (4 $T$ gates forward plus 0 $T$ gates via $X$-basis measurement and classically conditioned `CZ` fixup) halves ripple-carry addition to $n - 1$ Toffolis ($4n - 4$ $T$ gates), while target-`CX` conjugation turns controlled add-or-subtract into a single $(n -…
- [SelectSwap QROAM, Sublinear Measurement Unlookup, and Multi-Output XAG Synthesis Break Linear Lookup Walls](qrom-select-swap-and-measurement-unlookup.md): Standard unary-iteration Quantum Read-Only Memory (`QROM`) spends $L - 1$ Toffoli gates regardless of word width $b$, while mirroring the forward circuit to uncompute $b$-bit tables doubles non-Clifford cost. Splitting the address into high and low registers via `SelectSwapQROM` reduces forward lookup to $\lceil L / \lambda \rceil + b(\lambda - 1)$…
