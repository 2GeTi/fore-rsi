<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Finite field and decoder synthesis

- [Branchless Berlekamp-Massey Folding, Key-Equation Syndrome Zeroing, and Extension-Field CRT Compress Coherent Decoding](coherent-syndrome-decoding-and-reversible-pebbling.md): Coherent reversible syndrome decoders for Decoded Quantum Interferometry (`DQI`) must uncompute error-locator polynomials and restore all $n$ input syndrome registers under steep $Q^\alpha \cdot C_{\text{gate}}$ spacetime costs and strict exact-decoding error bounds. Combining branchless shared-update Berlekamp-Massey or multi-step $t$-block transfer…
- [In-Place Coset Additive FFTs, Frobenius Cyclotomic Orbits, and Vandermonde Mask Gauges Eliminate Root-Scan Multiplication](coset-additive-fft-and-frobenius-multipoint-evaluation.md): Converting a degree-$\ell$ polynomial over $\mathbb{F}_{2^b}$ into the Lin-Chung-Han subspace-vanishing basis evaluates all $2^r$ points of every affine coset ($2^r \le \ell + 1$) simultaneously in place using pure `CX` butterflies with zero Toffoli gates and zero extra registers. Combining windowed coset additive FFTs with Frobenius cyclotomic-orbit `CX`…
- [Composite Tower-Field Bilinear Rank, Zero-Ancilla Modular Karatsuba, and Broadcast Codes Cut GF(2^m) Toffolis](tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication.md): Characteristic-2 extension-field multiplication over $\mathbb{F}_{2^m}$ carries zero integer carry chains, reducing its non-Clifford cost strictly to the bilinear tensor rank or multiplicative `AND` complexity of polynomial multiplication modulo an irreducible modulus $m(x)$. Combining van Hoof's zero-extra-work-ancilla modular Karatsuba recursion with…
