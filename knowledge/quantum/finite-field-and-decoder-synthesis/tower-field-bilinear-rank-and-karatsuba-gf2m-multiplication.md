<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Composite Tower-Field Bilinear Rank, Zero-Ancilla Modular Karatsuba, and Broadcast Codes Cut GF(2^m) Toffolis

Characteristic-2 extension-field multiplication over $\mathbb{F}_{2^m}$ carries zero integer carry chains, reducing its non-Clifford cost strictly to the bilinear tensor rank or multiplicative `AND` complexity of polynomial multiplication modulo an irreducible modulus $m(x)$. Combining van Hoof's zero-extra-work-ancilla modular Karatsuba recursion with composite tower-field factorizations ($\mathbb{F}_{((2^3)^2)^2} \cong \mathbb{F}_{2^{12}}$ in $42$ Toffolis), two-sided batch bilinear lifting, and Itoh-Tsujii Frobenius inversion cuts non-Clifford gate volume by 3x to 4x without expanding workspace width.

## Background and Motivation

Fault-tolerant binary elliptic-curve cryptanalysis [5, 7], Reed-Solomon and BCH coherent syndrome decoding [6], and Galois-field quantum oracles execute thousands of $\mathbb{F}_{2^m}$ multiplications and inversions under quadratic spacetime penalties $Q^2 \cdot C_{\text{gate}}$. Standard textbook compilers waste both qubits and Toffoli gates in three ways:

- Quadratic schoolbook ANDs and staging bloat: multiplying two $m$-bit polynomials via schoolbook partial products uses $m^2$ Toffolis ($144$ Toffolis at $m = 12$, $576$ at $m = 24$) and allocates $m - 1$ extra product qubits before modular reduction.
- Missed tower-field rank and batch sharing: binary split-in-half Karatsuba (`GF2MulViaKaratsuba` in Qualtran [7]) requires $3^{\log_2 m}$ Toffolis ($81$ Toffolis at $m = 12$ via $3 \times 27$ or $54$ via 3-way splits), missing optimal bilinear decompositions over composite subfields $\mathbb{F}_{2^3} \subset \mathbb{F}_{2^6} \subset \mathbb{F}_{2^{12}}$ ($42$ Toffolis) and Chudnovsky-Winograd $\mathbb{F}_{2^{24}}$ interpolation ($99$ Toffolis [2]), as well as shared intermediate differences when one operand multiplies a vector of partners.
- Unitary Toffoli uncomputation of products: mirroring an out-of-place field multiplier $|a\rangle|b\rangle|0\rangle \mapsto |a\rangle|b\rangle|a \cdot b\rangle$ with 42 reverse Toffolis ignores the fact that every bilinear rank-1 `CCX` gate uncomputes in zero Toffolis via $X$-basis measurement plus a bilinear `CZ` sweep whenever $a$ and $b$ remain unmutated [6].

Aligning field representation with zero-ancilla modular Karatsuba [1], composite tower-field bilinear templates [2, 3], quadratic-mixed broadcast codes [4], and zero-Toffoli bilinear MBUC [6] drives field arithmetic down to algebraic rank floors.

## Applicability

Select the $\mathbb{F}_{2^m}$ multiplication and inversion kernel according to extension degree $m$, batch fan-out $R$, and clean ancilla headroom:

```text
Prime / large degree m (0 extra work wires) --> van Hoof in-place modular Karatsuba + PLU shift (O(m^1.585) Toffolis)
Composite m = 12, 24 (isolated product)     --> Tower GF((2^3)^4) (42 Toffolis) / Winograd CRT GF(2^24) (99 Toffolis)
Batch [a_1..a_k] x [b_1..b_R]               --> Strassen 7-product / two-sided K(2, R) or [L, mR, d]_2 mixed code
Field inversion |a>|0> -> |a>|a^{-1}>       --> Itoh-Tsujii Frobenius chain (0-Toffoli CX squarings + O(log m) muls)
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: carry-free $\mathbb{F}_2[x] / (m(x))$ bilinear tensor rank [2], van Hoof's zero-extra-work-ancilla modular Karatsuba decomposition [1], Frobenius $\mathbb{F}_2$-linearity of squaring $a \mapsto a^{2^s}$ (`CX`-only wire transformation in Itoh-Tsujii inversion [5, 7]), and Mirwald-Schnorr symplectic alternating rank lower bounds [4] hold across all reversible gate sets.
- Tier 2 recalibrated parameters: precompute once per field isomorphism the explicit $m \times m$ invertible $\mathbb{F}_2$ basis-change matrix $T_{\text{poly} \leftrightarrow \text{tower}}$ and synthesize it via Paar / Boyar-Peralta XOR SLPs ([clifford-graph-state-extraction-and-cnot-parity-synthesis](../zx-calculus/clifford-graph-state-extraction-and-cnot-parity-synthesis.md)), amortizing basis conversion across long pipelines by keeping internal registers in the tower basis throughout.
- Tier 3 uncomputation and simulator guards: use zero-Toffoli $X$-basis measurement plus classically conditioned bilinear `CZ` sweeps (`GF2MulMBUC` [6]) strictly when $|a\rangle$, $|b\rangle$, and $|a \cdot b\rangle$ are disjoint and $|a\rangle, |b\rangle$ remain live at cleanup time.

## Principles and Analysis

### Zero-Work-Ancilla Modular Karatsuba and In-Place PLU Constant Shifts

Naive recursive Karatsuba computes $f(x) g(x) = f_0 g_0 + x^k ((f_0 + f_1)(g_0 + g_1) - f_0 g_0 - f_1 g_1) + x^{2k} f_1 g_1$ into $2m - 1$ wires before reducing modulo $m(x)$, requiring $O(m)$ extra work qubits. Van Hoof (`QMKMBP` [1]) eliminates every extra work qubit ($3m$ total wires: $|a\rangle_m |b\rangle_m |c\rangle_m \mapsto |a\rangle_m |b\rangle_m |c \oplus (a b \bmod m(x))\rangle_m$) by combining an in-place $x^{-k} \bmod m(x)$ pre-scaling of $|c\rangle$ with in-place $(1 + x^k)^{\pm 1} \bmod m(x)$ PLU constant multiplications in pure `CX` gates ($-1 \equiv +1$ over $\mathbb{F}_2$):

1. Pre-scale target $|c\rangle$ in place by $x^{-k} \bmod m(x)$ via zero-ancilla `CX` PLU gates so the $k$ modular shifts in step 3 land the original $c$ back at degree $0$ (ensuring exact accumulation even when $c \ne 0$).
2. XOR high halves into low halves on inputs ($a_{\text{lo}} \leftarrow a_{\text{lo}} \oplus a_{\text{hi}}$ and $b_{\text{lo}} \leftarrow b_{\text{lo}} \oplus b_{\text{hi}}$), accumulate the $k$-bit sub-product $(a_{\text{lo}} \oplus a_{\text{hi}})(b_{\text{lo}} \oplus b_{\text{hi}})$ into `c[0..2k-2]`, and restore $a_{\text{lo}}, b_{\text{lo}}$.
3. Multiply $|c\rangle$ in place by $(1 + x^k)^{-1} \bmod m(x)$ via zero-ancilla `CX` PLU gates, accumulate $a_{\text{hi}} \cdot b_{\text{hi}}$ into $|c\rangle$, apply $k$ reversible modular shifts (`modshift`), accumulate $a_{\text{lo}} \cdot b_{\text{lo}}$, and multiply $|c\rangle$ in place by $(1 + x^k) \bmod m(x)$ [1].

Every recursive call operates directly on sub-slices of `c`, achieving $O(m^{\log_2 3})$ Toffolis with zero auxiliary work qubits.

### Composite Tower Bilinear Rank, Two-Sided Batching, and Broadcast Codes

For fixed composite extension degrees, expressing $\mathbb{F}_{2^m}$ as a tower of quadratic and cubic extensions beats generic binary Karatsuba substantially [2, 3]:

- For $\mathbb{F}_{2^3} = \mathbb{F}_2[u] / (u^3 + u + 1)$, Toom-Cook / Winograd interpolation achieves bilinear rank $R(\mathbb{F}_{2^3} / \mathbb{F}_2) = 6$ Toffolis (versus $9$ schoolbook).
- Lifting twice through quadratic Karatsuba extensions $\mathbb{F}_{2^6} = \mathbb{F}_{2^3}[v] / (v^2 + v + \gamma)$ (rank $3$) and $\mathbb{F}_{2^{12}} = \mathbb{F}_{2^6}[w] / (w^2 + w + \delta)$ (rank $3$) yields $3 \times 3 \times 6 = 54$ Toffolis; replacing the outer two quadratic layers by a degree-4 quartic extension over $\mathbb{F}_{2^3}$ of bilinear rank $7$ ($\mathbb{F}_{(2^3)^4} = \mathbb{F}_8[y]/(y^4 + y + 1)$) drops isolated $\mathbb{F}_{2^{12}}$ multiplication to $7 \times 6 = 42$ Toffolis, while Chudnovsky-Winograd interpolation over $\mathbb{F}_{2^{24}}$ reaches $99$ Toffolis [2].
- When multiplying $2 \times 2$ field matrices over $\mathbb{F}_{2^{12}}$, Strassen's 7-product identity replaces $8$ independent calls ($8 \times 42 = 336$ Toffolis) with $7 \times 42 = 294$ Toffolis ($36.75$ Toffolis per product, $-12.5\%$) at zero extra ancillae.
- For one-sided broadcast batches where a quantum field element $x \in \mathbb{F}_{2^m}$ multiplies $R$ distinct quantum targets, mixing left and right operands inside shared quadratic `XOR-AND` gates `(L_a x ^ R_a y_j) & (L'_a x ^ R'_a y_j)` corresponds by Boyar and Find's Theorem 1 [4] to binary linear codes $[L, m R, d]_2$, breaking pure-bilinear per-product costs on large fan-out $R$ while obeying Mirwald and Schnorr's symplectic alternating rank lower bound $\frac{1}{2}\mathrm{rank}(B - B^\top)$ on $\Lambda^2(\mathbb{F}_2^n)$ [4].

### Itoh-Tsujii Frobenius Inversion and Zero-Toffoli Bilinear MBUC

By Fermat's little theorem in $\mathbb{F}_{2^m}$, $a^{-1} = a^{2^m - 2} = (a^{2^{m-1} - 1})^2$ (mapping $0 \mapsto 0$ safely). Writing $m - 1$ via an addition chain (`GF2Inverse` in Qualtran [5, 7]) computes $B_{i+j} = B_i \cdot (B_j)^{2^i}$; because $x \mapsto x^{2^i}$ is $\mathbb{F}_2$-linear over $\mathbb{F}_{2^m}$, every Frobenius power executes purely in `CX` gates with zero Toffolis, reducing $\mathbb{F}_{2^{12}}$ inversion ($12 - 1 = 11$: chain $1 \to 2 \to 3 \to 5 \to 10 \to 11$) to just $5$ field multiplications. Furthermore, any out-of-place rank-$R$ bilinear multiplier $|a\rangle|b\rangle|0\rangle \mapsto |a\rangle|b\rangle|\sum_{r=1}^R w_r (u_r^\top a)(v_r^\top b)\rangle$ uncomputes in zero Toffolis: measure $|a \cdot b\rangle$ in the $X$ basis to get $m \in \mathbb{F}_2^m$, collapse $\psi(a, b) = m^\top (a \cdot b) = a^\top M_m b$ into one classical $m \times m$ bilinear matrix $M_m \in \mathbb{F}_2^{m \times m}$, and emit at most $m$ `CZ` gates after basis diagonalization (`GF2MulMBUC` [6]).

## Method and Implementation

Upstream coordinates across Google Qualtran (`GF2Multiplication` and `GF2Inverse`), van Hoof's QMKMBP, and the NIST minimum-AND circuit archive are indexed in [code_refs.md](./tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication/code_refs.md). The companion directory packages the zero-extra-work-ancilla modular Karatsuba multiplier, composite $\mathbb{F}_{(2^3)^4}$ 42-AND tower multiplier, in-place PLU constant multiplier, Itoh-Tsujii Frobenius inverter, and zero-Toffoli bilinear MBUC verifier in [gf2m_tower_karatsuba.py](./tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication/gf2m_tower_karatsuba.py) alongside its sub-second falsification probe in [verify_probe.py](./tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication/verify_probe.py):

```python
from __future__ import annotations


def gf8_winograd_6and_mul(a3: int, b3: int) -> tuple[int, int]:
    """Multiply two elements in GF(2^3) = F_2[u] / (u^3 + u + 1) using exactly 6 AND gates.

    Returns `(product_3bit, and_count)` matching the optimal bilinear rank R(GF(2^3)/F_2) = 6.
    """
    a0, a1, a2 = a3 & 1, (a3 >> 1) & 1, (a3 >> 2) & 1
    b0, b1, b2 = b3 & 1, (b3 >> 1) & 1, (b3 >> 2) & 1

    m0 = a0 & b0
    m1 = a1 & b1
    m2 = a2 & b2
    m01 = (a0 ^ a1) & (b0 ^ b1)
    m02 = (a0 ^ a2) & (b0 ^ b2)
    m12 = (a1 ^ a2) & (b1 ^ b2)

    c0 = m0
    c1 = m01 ^ m0 ^ m1
    c2 = m02 ^ m0 ^ m2 ^ m1
    c3 = m12 ^ m1 ^ m2
    c4 = m2
    # Reduce c0 + c1 u + c2 u^2 + c3 u^3 + c4 u^4 modulo (u^3 + u + 1): u^3 = u + 1, u^4 = u^2 + u.
    r0 = c0 ^ c3
    r1 = c1 ^ c3 ^ c4
    r2 = c2 ^ c4
    return (r0 | (r1 << 1) | (r2 << 2)), 6
```

Run the standalone falsification probe to confirm exact algebraic isomorphism and multiplication equivalence between 144-Toffoli schoolbook, zero-work-ancilla modular Karatsuba, and the 42-Toffoli $\mathbb{F}_{(2^3)^4}$ composite tower over $\mathbb{F}_{2^{12}}$, 5-multiply Itoh-Tsujii inversion, and zero-Toffoli `GF2MulMBUC` statevector restoration:

```bash
python3 -B knowledge/quantum/finite-field-and-decoder-synthesis/tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication/verify_probe.py
```

## Experimental Setup

Van Hoof [1] benchmarked zero-work-ancilla modular Karatsuba across $\mathbb{F}_{2^8}$ to $\mathbb{F}_{2^{1024}}$; Ballet et al. [2] and Find and Peralta [3] established bilinear rank and minimum-AND polynomial multipliers; Amento et al. [5] and Qualtran (`Qualtran@f559b12a` [7]) implemented Itoh-Tsujii `GF2Inverse`; and Khattar et al. [6] verified `GF2MulMBUC` on coherent Reed-Solomon decoders. Our probe verifies 42-AND composite tower multiplication over $\mathbb{F}_{2^{12}}$ against polynomial $\mathbb{F}_2[x] / (x^{12} + x^7 + x^6 + x^5 + x^3 + x + 1)$ via explicit $\mathbb{F}_2$ field isomorphism, checks zero-work-ancilla modular Karatsuba on 36-qubit ($3 \times 12$) bit vectors, and tests statevector `GF2MulMBUC` phase cleanup.

## Results and Boundaries

Composite tower decomposition, two-sided batch lifting, and zero-Toffoli MBUC uncomputation compress finite-field non-Clifford gate counts dramatically while keeping auxiliary width at zero:

| $\mathbb{F}_{2^{12}}$ Operation | Schoolbook / Unitary Baseline | Tower / Zero-Ancilla Karatsuba + MBUC | Net Savings & Structural Boundary |
| --- | --- | --- | --- |
| Out-of-place `c ^= a * b` (forward) | $144$ Toffolis (schoolbook) / $63$ Toffolis (van Hoof [1]) | $42$ Toffolis ($\mathbb{F}_{(2^3)^4}$ quartic-cubic tower [2, 3]) | $-70.8\%$ vs schoolbook, $0$ extra work ancillae |
| Reverse uncompute of `|a, b, a*b>` [6] | $42 \dots 144$ Toffolis (mirror unitary) | $0$ Toffolis ($X$-meas + $\le 12$ `CZ` gates) | $-100\%$ reverse Toffolis when $a, b$ stay unmutated |
| Strassen $2 \times 2$ matrix product over $\mathbb{F}_{2^{12}}$ | $8 \times 42 = 336$ Toffolis | $7 \times 42 = 294$ Toffolis ($36.75$ Toffolis/mul) | $-12.5\%$ Toffolis at $0$ extra ancillae |
| `GF2Inverse` $|a\rangle|0\rangle \mapsto |a\rangle|a^{-1}\rangle$ [5, 7] | $11$ sequential muls ($462$ Toffolis) | $5$ Itoh-Tsujii fwd muls + MBUC intermediates ($\sim 210$ Toffolis) | Frobenius squarings cost $0$ Toffolis (`CX`-only) |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: keep multi-stage $\mathbb{F}_{2^{12}}$ and $\mathbb{F}_{2^{24}}$ pipelines inside a composite tower basis end to end (converting from polynomial basis once at entry and back once at exit for $0$ Toffolis) rather than paying `CX` basis conversions around every single multiplication, and erase every out-of-place intermediate product via `GF2MulMBUC` [6] before mutating its inputs.
- Tier 2 batch-versus-isolated kernel routing: use Boyar-Find linear-code quadratic mixing [4] only when batch fan-out $R$ is large enough that shared input combinations amortize the overhead over isolated bilinear rank templates; on single isolated $R = 1$ products, stick to optimal bilinear tower templates ($42$ Toffolis for $\mathbb{F}_{2^{12}}$, $99$ Toffolis for $\mathbb{F}_{2^{24}}$ [2]).
- Tier 3 zero-input inversion guard: verify that `GF2Inverse` maps $0 \mapsto 0$ cleanly ($0^{2^m - 2} = 0$) rather than assuming nonzero inputs, because error-locator and discrepancy words take value $0$ with high probability on low-weight syndromes.

## Pitfalls and Troubleshooting

### Basis Mismatch Between Standard Polynomial Input Wires and Tower Kernels

A composite tower multiplier over $\mathbb{F}_{(2^3)^4}$ computes exact field products in the tower basis $\{u^i w^j\}$, which differs from a verifier's standard primitive-polynomial basis $\{1, \alpha, \dots, \alpha^{11}\}$ by an invertible linear map $T \in GL(12, \mathbb{F}_2)$. Feeding raw polynomial-basis wires into a tower multiplier without conjugating boundary inputs/outputs by $T$ produces garbage bitstrings even though both fields have order $4096$. Derive $T$ deterministically by mapping a root of the primitive polynomial inside the tower field and assert $T(x) \cdot_{\text{tower}} T(y) = T(x \cdot_{\text{poly}} y)$ on basis pairs.

### Applying `GF2MulMBUC` After One Factor Was Overwritten In Place

Like integer `OutOfPlaceAdder` uncomputation, zero-Toffoli `GF2MulMBUC` requires both factor registers $|a\rangle$ and $|b\rangle$ to still hold the exact values that produced $|p = a \cdot b\rangle$ when the conditioned bilinear $\mathrm{CZ}(a, M_m b)$ sweep runs [6]. Always uncompute leaf products via `GF2MulMBUC` prior to overwriting either factor register.

### Allocating Separate Itoh-Tsujii Junk Wires Without Early MBUC Recycling

Qualtran's default out-of-place `GF2Inverse` retains $\lfloor \log_2(m - 1) \rfloor + w_H(m - 1) - 2$ intermediate $m$-bit junk registers until the end of the block [7] ($4 \times 12 = 48$ extra qubits at $m = 12$). Under $Q^2 \cdot T$ scoring, uncomputing dead intermediate powers early (or keeping only norm-6 subfield intermediates live across forward-reverse pairs) cuts peak inversion ancilla overhead by more than half.

## Related Work

Van Hoof [1] eliminated work ancillae from modular binary Karatsuba multiplication; Ballet et al. [2] and Find and Peralta [3] established bilinear rank and minimum-AND circuits for finite extensions; Boyar and Find [4] linked multi-output quadratic complexity to linear codes; and Khattar et al. [6] introduced `GF2MulMBUC` for coherent DQI decoding.

Within `knowledge/quantum/`, synthesize tower isomorphism and PLU constant-multiplication matrices into minimal `CX` schedules via [clifford-graph-state-extraction-and-cnot-parity-synthesis](../zx-calculus/clifford-graph-state-extraction-and-cnot-parity-synthesis.md), embed rank-42 and rank-99 kernels inside [coherent-syndrome-decoding-and-reversible-pebbling](./coherent-syndrome-decoding-and-reversible-pebbling.md), and pair zero-Toffoli Frobenius maps with [coset-additive-fft-and-frobenius-multipoint-evaluation](./coset-additive-fft-and-frobenius-multipoint-evaluation.md).

## References

- [1] Iggy van Hoof, "Space-efficient quantum multiplication of polynomials for binary finite fields with sub-quadratic Toffoli gate count," Quantum Information and Computation, Vol. 20, No. 9-10 (2020), zero-work-ancilla modular Karatsuba multiplication. [arXiv:1910.02849](https://arxiv.org/abs/1910.02849); [ikbenbeter/QMKMBP@7defab94 (ModKaratsuba.java)](https://github.com/ikbenbeter/QMKMBP/blob/7defab94/ModKaratsuba.java)
- [2] Stephane Ballet, Jean Chaumine, Julia Pieltant, Matthieu Rambaud, Hugues Randriambololona, and Robert Rolland, "On the tensor rank of multiplication in finite extensions of finite fields and related issues in algebraic geometry," Moscow Mathematical Journal, Vol. 21, No. 4, pp. 653-702 (2021), composite tower and rank-99 $\mathbb{F}_{2^{24}}$ interpolation bounds. [arXiv:1906.07456](https://arxiv.org/abs/1906.07456)
- [3] Magnus Gausdal Find and Rene Peralta, "Better Circuits for Binary Polynomial Multiplication," IEEE Transactions on Computers, Vol. 68, No. 4, pp. 624-630 (2019), minimum-AND `XAG` polynomial multipliers. [usnistgov/Circuits@12030e31](https://github.com/usnistgov/Circuits/tree/12030e31)
- [4] Joan Boyar and Magnus Gausdal Find, "The Multiplicative Complexity of Vector Valued Boolean Functions," Theoretical Computer Science, Vol. 720, pp. 36-46 (2018), Theorem 1 linear-code quadratic broadcast bounds and symplectic rank. [arXiv:1407.6169](https://arxiv.org/abs/1407.6169)
- [5] Brittanney Amento, Martin Roetteler, and Rainer Steinwandt, "Efficient quantum circuits for binary elliptic curve arithmetic: reducing T-gate complexity," Quantum Information and Computation, Vol. 13, No. 7-8 (2013), Section 2.3 Itoh-Tsujii Frobenius inversion. [arXiv:1209.6348](https://arxiv.org/abs/1209.6348)
- [6] Tanuj Khattar, Noah Shutty, Craig Gidney, Adam Zalcman, Noureldin Yosri, Dmitri Maslov, Ryan Babbush, and Stephen P. Jordan, "Verifiable Quantum Advantage via Optimized DQI Circuits" (2025), `GF2MulMBUC` zero-Toffoli measurement uncomputation. [arXiv:2510.10967](https://arxiv.org/abs/2510.10967)
- [7] Google Qualtran Binary Extension-Field Multiplication, Squaring, and Itoh-Tsujii Inversion Bloqs (`GF2Multiplication` and `GF2Inverse`). [quantumlib/Qualtran@f559b12a (gf2_multiplication.py)](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/gf_arithmetic/gf2_multiplication.py); [gf2_inverse.py](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/gf_arithmetic/gf2_inverse.py)
