<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# In-Place Coset Additive FFTs, Frobenius Cyclotomic Orbits, and Vandermonde Mask Gauges Eliminate Root-Scan Multiplication

Converting a degree-$\ell$ polynomial over $\mathbb{F}_{2^b}$ into the Lin-Chung-Han subspace-vanishing basis evaluates all $2^r$ points of every affine coset ($2^r \le \ell + 1$) simultaneously in place using pure `CX` butterflies with zero Toffoli gates and zero extra registers. Combining windowed coset additive FFTs with Frobenius cyclotomic-orbit `CX` transformations and rank-$n$ classical Vandermonde syndrome-mask projection confines non-Clifford gate cost strictly to the $m - n$ per-point zero-detection and error-parity cells.

## Background and Motivation

Coherent algebraic error-correction decoders (BCH, Reed-Solomon, and Goppa decoders [4, 5]) finish by scanning $m \le 2^b - 1$ field positions to locate roots of an error-locator polynomial $\sigma(x)$ ($\deg \sigma \le \ell$) and kick back classical-mask phase parities $(-1)^{\sum_j \mathrm{popcount}(e_j \wedge M_j)}$ via Forney's formula. Naive quantum multipoint evaluation strategies fail at opposite extremes of the spacetime trade-off:

- Per-point nonlinear evaluation waste: evaluating degree-$\ell$ quantum polynomials independently across $m = 4095$ points via Horner multiplications or per-point field inversions spends hundreds of thousands of Toffolis, even though fixed classical evaluation points $x \in \mathbb{F}_{2^b}$ act purely linearly over $\mathbb{F}_2$.
- Full-domain FFT qubit explosion: running a full $2^b$-point additive Fast Fourier Transform [1, 2] materializes all $2^b$ field evaluations simultaneously, demanding $2^b \cdot b$ qubits ($4096 \times 12 = 49\,152$ qubits at $b = 12$) and blowing up quadratic $Q^2 \cdot C_{\text{gate}}$ spacetime cost by three orders of magnitude.
- Misattributed polynomial scan Toffolis: engineers frequently try to optimize polynomial-evaluation Toffolis inside an already linearized Chien/Forney scan or try to zero out hundreds of random classical phase masks via rank-$n$ syndrome gauges, overlooking that in-place coset additive FFTs already evaluate polynomials in zero Toffolis and rank-$n$ linear gauges can cancel at most $n$ generic masks out of $m$.

Combining in-place $2^r$-point Lin-Chung-Han (`LCH`) coset additive FFTs [1, 2], Frobenius cyclotomic-orbit `CX` maps [3], and trace-Gram Vandermonde classical mask projection reduces multipoint evaluation overhead to zero Toffolis and focuses optimization directly on the per-cell zero test.

## Applicability

Apply windowed coset additive FFTs, Frobenius conjugate `CX` maps, and Vandermonde syndrome gauges whenever evaluating quantum polynomials over $\mathbb{F}_{2^b}$ at many classical field points or accumulating root-conditioned phase parities:

```text
Classical masks M[0..m-1]   --(rank-n Vandermonde gauge)--> 0-Toffoli Pauli-Z on |S_0..S_{n-1}> + (m - n) active cells
Quantum poly f(x), deg <= l --(0-Toffoli CX -> LCH)     --> 2^(b-r) x 2^r-pt in-place CX coset FFTs (0 Toffolis, 0 ancilla)
Coset wires |f(u + W_r)>    --(b-bit zero-test + parity -> inverse CX FFT)--> exact |f(x)> restored for uncompute
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: $\mathbb{F}_2$-linearity of subspace-vanishing polynomials $W_k(x) = \prod_{u \in V_k} (x \oplus u)$ [1, 2], Frobenius endomorphism $\mathbb{F}_2$-linearity $(x \mapsto x^{2^s})$ [3], and the rank-$n$ generic active-mask lower bound $m - n$ hold across every binary extension field $\mathbb{F}_{2^b}$.
- Tier 2 recalibrated parameters: pick the largest power-of-two coset window $2^r \le \ell + 1$ (for example $2^5 = 32$ points inside a $36$-word register when $\ell = 35$) so all $2^r$ evaluations overwrite the lowest $2^r$ polynomial registers in place with zero extra qubits, and compress per-coset `CX` matrices via Paar / Boyar-Peralta XOR SLPs ([clifford-graph-state-extraction-and-cnot-parity-synthesis](../zx-calculus/clifford-graph-state-extraction-and-cnot-parity-synthesis.md)).
- Tier 3 target-contract specifics: when classical masks $M_0 \dots M_{m-1}$ are supplied dynamically per circuit instance rather than fixed at compile time [5], execute Vandermonde gauge cancellation via classically controlled Pauli-$Z$ gates on $|S_0 \dots S_{n-1}\rangle$ (`0` Toffolis) or pre-skip up to $n$ fixed coordinates.

## Principles and Analysis

### Zero-Toffoli In-Place Coset Additive FFTs in the Lin-Chung-Han Basis

Fix an $\mathbb{F}_2$-linear basis $\{\beta_0, \dots, \beta_{b-1}\}$ of $\mathbb{F}_{2^b}$ and nested subspaces $V_k = \mathrm{span}_{\mathbb{F}_2}(\beta_0, \dots, \beta_{k-1})$ of size $|V_k| = 2^k$ ($V_0 = \{0\}$). The normalized subspace-vanishing polynomials $s_k(x) = \prod_{u \in V_k} (x \oplus u)$ are $\mathbb{F}_2$-linearized polynomials ($s_k(x \oplus y) = s_k(x) \oplus s_k(y)$ and $s_k(x) = 0 \iff x \in V_k$) satisfying the two-term recurrence $s_{k+1}(x) = s_k(x) (s_k(x) \oplus s_k(\beta_k))$ [1]. Lin, Chung, and Han [1] define the novel polynomial basis $\{X_0(x), \dots, X_{\ell}(x)\}$ via binary expansion $j = \sum_{k \ge 0} j_k 2^k$:

$$
X_j(x) = \prod_{k \ge 0} \big(\widetilde{s}_k(x)\big)^{j_k}, \qquad \widetilde{s}_k(x) = \frac{s_k(x)}{s_k(\beta_k)}
$$

Because every evaluation point and basis polynomial coefficient is a fixed classical constant, converting quantum coefficient registers $|f_0 \dots f_\ell\rangle$ from the monomial basis $\{1, x, \dots, x^\ell\}$ into the LCH basis $\{X_0, \dots, X_\ell\}$ is an invertible upper-triangular $\mathbb{F}_2$-linear map synthesized purely from `CX` gates (0 Toffolis and 0 extra qubits).

Now pick window dimension $r = \lfloor \log_2(\ell + 1) \rfloor$ ($K = 2^r \le \ell + 1$). On any affine coset $a \oplus V_r$ ($a \in \mathbb{F}_{2^b} / V_r$), $\widetilde{s}_k(a \oplus v) = \widetilde{s}_k(a)$ is constant across all $v \in V_r$ for every $k \ge r$. Folding higher terms $j \ge K$ onto the bottom $K$ registers via classical-constant CNOT additions (`low[j mod K] ^= const(a) * high[j]`) and running the $r$-level LCH butterfly (where $c \in \mathbb{F}_{2^b}$ is a classical constant, hence pure `CX` gates) overwrites the lowest $K$ registers in place with all $K$ coset evaluations $|f(a \oplus v_0), \dots, f(a \oplus v_{K-1})\rangle$ using zero Toffolis and zero extra qubits [1, 2]. Running the inverse `CX` butterfly immediately restores $|f_0 \dots f_\ell\rangle$ untouched for the next coset.

### Frobenius Cyclotomic Orbits and Classical Constant Mask Absorption

Over $\mathbb{F}_{2^b}$, raising an element to power $2^k$ is an $\mathbb{F}_2$-linear automorphism. Whenever a polynomial $g(x) = \sum_i g_i x^i$ has coefficients restricted to the base prime field $\mathbb{F}_2$, $g(z^{2^k}) = (g(z))^{2^k}$; more generally, evaluating $g(\alpha^{2^k j})$ from $g(\alpha^j)$ after applying inverse Frobenius twists to coefficients requires only `CX` wire permutations/XORs [3]. Furthermore, in Forney error evaluation $e_j = \omega(z_j) / \sigma'(z_j)$ (or projective interpolation $\tilde{\omega}(z_j) / (M(z_j) \sigma'(z_j))$ with known classical polynomial $M(x)$), because in characteristic 2 the formal derivative $\sigma'(z) = \sigma_{\text{odd}}(z)$ depends only on odd-indexed coefficients ($\sigma'(z) = \sum_{k \ge 0} \sigma_{2k+1} z^{2k}$, a half-degree polynomial in $z^2$) and $M(z_j)^{-1}$ is a known classical constant at each point $z_j$, absorb $M(z_j)^{-1}$ into the classical phase mask $\widetilde{M}_j = M(z_j)^{-1,\top} M_j$ offline for zero quantum gates.

### Vandermonde Syndrome Mask Projection and Per-Cell Zero-Test Floors

Because input syndromes equal $S_i = \sum_{j=0}^{m-1} e_j \alpha^{(i+1) j}$ ($i \in \{0, \dots, n - 1\}$), shifting every classical mask by a linear syndrome combination $M'_j = M_j \oplus \sum_{i=0}^{n-1} (\alpha^{(i+1) j})^\top g_i$ changes the target global phase $(-1)^{\sum_j \mathrm{popcount}(e_j \wedge M_j)}$ by $(-1)^{\sum_{i=0}^{n-1} \mathrm{popcount}(S_i \wedge g_i)}$, which is canceled exactly by applying zero-Toffoli single-qubit `Z` gates controlled on classical bits $g_i$ directly to $|S_0 \dots S_{n-1}\rangle$ [5]. Choosing $(g_0, \dots, g_{n-1})$ by solving an $n \times n$ Vandermonde linear system zeroes $n$ classical masks $M'_{j_1} = \dots = M'_{j_n} = 0$ outright (reducing worst-case active scan cells from $m$ to $m - n$, e.g., $4095 \to 4025$ at $n = 70$). Under uniformly random masks, information theory forbids zeroing more than $n + O(1)$ cells out of $m$ with an $n b$-bit gauge vector; all remaining Toffoli cost sits inside each active cell's $b$-bit zero test (`[sigma(z_j) == 0]` costing $b - 1$ temporary ANDs, or fewer when coset AND prefixes are shared across neighbor points).

## Method and Implementation

Upstream coordinates for Lin-Chung-Han additive FFTs (`classic_mceliece` / `PQClean`) and Qualtran $\mathbb{F}_{2^b}$ linear circuits are indexed in [code_refs.md](./coset-additive-fft-and-frobenius-multipoint-evaluation/code_refs.md). The companion directory packages the zero-Toffoli in-place LCH coset additive FFT and inverse butterfly, Frobenius conjugate `CX` evaluator, and Vandermonde syndrome-mask projection solver in [additive_fft_frobenius.py](./coset-additive-fft-and-frobenius-multipoint-evaluation/additive_fft_frobenius.py) alongside its sub-second falsification probe in [verify_probe.py](./coset-additive-fft-and-frobenius-multipoint-evaluation/verify_probe.py):

```python
from __future__ import annotations

from collections.abc import Callable, Sequence


def lch_coset_butterfly_in_place(
    regs: list[int],
    twiddles: Sequence[Sequence[int]],
    *,
    gf_mul_const: Callable[[int, int], int],
    inverse: bool = False,
) -> None:
    """Execute 2^r-point Lin-Chung-Han additive FFT butterfly in place using 0 Toffolis (pure CX).

    `gf_mul_const(quantum_word, classical_const)` multiplies a b-bit quantum register by a compile-time
    classical constant over GF(2^b), which compiles strictly to F_2 linear CX gates.
    """
    r_levels = len(twiddles)
    k_pts = 1 << r_levels
    if len(regs) < k_pts:
        raise ValueError(f"Need at least {k_pts} registers for 2^{r_levels} coset FFT.")

    level_order = range(r_levels) if inverse else range(r_levels - 1, -1, -1)
    for lvl in level_order:
        half = 1 << lvl
        step = half << 1
        lvl_twiddles = twiddles[lvl]
        for block_idx, base in enumerate(range(0, k_pts, step)):
            c_const = lvl_twiddles[block_idx]
            for off in range(half):
                u_idx = base + off
                w_idx = u_idx + half
                if not inverse:
                    # Forward butterfly: u' = u ^ c*w; w' = u' ^ w
                    if c_const:
                        regs[u_idx] ^= gf_mul_const(regs[w_idx], c_const)
                    regs[w_idx] ^= regs[u_idx]
                else:
                    # Exact inverse butterfly: w = w' ^ u'; u = u' ^ c*w
                    regs[w_idx] ^= regs[u_idx]
                    if c_const:
                        regs[u_idx] ^= gf_mul_const(regs[w_idx], c_const)
```

Run the standalone falsification probe to confirm exact multipoint evaluation parity across all $256$ points of $\mathbb{F}_{2^8}$ via $16 \times 16$-point zero-Toffoli, zero-ancilla LCH coset butterflies (restoring the degree-18 quantum polynomial untouched after every coset), Frobenius $\mathbb{F}_2$-linear squaring matrix parity, and exact Vandermonde syndrome-mask phase equivalence reducing $255 \to 239$ active masks:

```bash
python3 -B knowledge/quantum/finite-field-and-decoder-synthesis/coset-additive-fft-and-frobenius-multipoint-evaluation/verify_probe.py
```

## Experimental Setup

Lin, Chung, and Han [1] derived the novel subspace-vanishing additive FFT basis; Bernstein, Chou, and Schwabe [2] deployed additive FFT root scanning in `Classic McEliece`; Chen and Yan [3] formalized cyclotomic Frobenius FFTs; and Khattar et al. [5] evaluated coherent Chien/Forney scans on $(m = 4095, n = 70, b = 12)$ Reed-Solomon codes. Our probe tests a 16-point windowed LCH coset additive FFT over $\mathbb{F}_{2^8}$ scanning all $256$ field elements across $16$ affine cosets in place inside a 19-word polynomial register (`0` Toffolis, `0` extra registers), and verifies Vandermonde mask projection across random error vectors and independent uniform random masks.

## Results and Boundaries

Windowed LCH coset additive FFTs and Vandermonde mask gauges eliminate 100% of polynomial-evaluation Toffolis while keeping workspace overhead at zero:

| Multipoint Scan Strategy ($m = 4095, \ell = 35, b = 12$) | Evaluation Toffolis | Zero-Test & Parity Toffolis | Extra Scan Qubits | Dominant Bottleneck |
| --- | --- | --- | --- | --- |
| Naive per-point quantum Horner evaluation | $> 140\,000$ Toffolis | $\sim 45\,000$ Toffolis | $12 \dots 36$ q | Wasteful constant-point field muls |
| Full-domain 4096-point additive FFT [1, 2] | $0$ Toffolis (pure `CX`) | $\sim 45\,000$ Toffolis | $+48\,720$ q | Catastrophic $Q^2$ qubit explosion |
| In-place 32-pt LCH cosets + rank-70 mask gauge [1, 5] | $0$ Toffolis (pure `CX`) | $4025 \times 11 = 44\,275$ Toffolis | $0$ extra registers | $100\%$ in per-cell 12-bit zero tests |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: never emit Toffoli-based field multipliers to evaluate a quantum polynomial at fixed classical points $z \in \mathbb{F}_{2^b}$ (`CX` linear maps evaluate any classical point in $0$ Toffolis, and LCH coset butterflies amortize `CX` depth to $O(K \log_2 K)$ per $K$-point coset).
- Tier 2 window-width and mask-gauge ceilings: cap in-place coset window size at $K = 2^r \le \ell + 1$ so zero extra registers are allocated, and recognize that rank-$n$ Vandermonde mask gauges strictly eliminate $n$ cells (plus $\approx n / (2^b - 1)$ expected random collisions) under uniformly random masks; further scan Toffoli drops must share `AND` trees across zero-test cells or decode error roots algebraically in $\mathrm{poly}(\ell)$ steps.
- Tier 3 char-2 formal derivative shortcut: evaluate $\sigma'(z)$ strictly via its odd-coefficient half-degree polynomial $\sum_{k \ge 0} \sigma_{2k+1} z^{2k}$ (`deg <= floor((ell - 1)/2)`), cutting derivative LCH coset width in half.

## Pitfalls and Troubleshooting

### Allocating Separate Output Wires Instead of Overwriting Polynomial Wires In Place

Materializing coset evaluations into fresh $K b$-qubit scratch registers adds $+384$ qubits at $K = 32, b = 12$. Because every step of the LCH coset fold and butterfly (`u ^= c*w; w ^= u`) is an invertible triangular `CX` operation, fold higher terms $j \ge K$ into registers $0 \dots K - 1$, run the butterfly in place on registers $0 \dots K - 1$, apply the zero-test phase cells, and run the exact reverse `CX` sequence to restore $|f_0 \dots f_\ell\rangle$ with zero extra registers.

### Overfitting Mask Gauges to a Single Fixed Mask Instance

Searching thousands of classical gauge perturbations on a single fixed mask instance does not generalize across fresh uniformly random masks $M \in (\mathbb{F}_2^b)^m$: any $n$-register linear syndrome projection has rank at most $n b$ bits and leaves at least $m - n$ non-zero masks in the worst case. Fix a deterministic full-rank $n$-column Vandermonde pivot set (`0..n-1`) and verify across multiple independent random mask draws.

### Using Non-Nested Subspace Twiddles Across Recursive LCH Levels

In the LCH butterfly [1], level-$k$ twiddle factors must evaluate the normalized subspace polynomial $\widetilde{s}_k$ on the quotient basis vectors $\beta_{k+1}, \dots, \beta_{r-1}$ reduced through $\widetilde{s}_0 \dots \widetilde{s}_{k-1}$, not raw field basis elements $\beta_j$. Using unreduced $\beta_j$ breaks subspace vanishing and scrambles multipoint evaluations; always verify the forward-plus-inverse butterfly against direct Horner evaluation on random degree-$\ell$ polynomials in a `< 1 s` probe.

## Related Work

Lin, Chung, and Han [1] invented the novel polynomial basis $O(N \log N)$ additive FFT over $\mathbb{F}_{2^b}$; Bernstein, Chou, and Schwabe [2] optimized constant-time LCH root scanning for Goppa decoders; Chen and Yan [3] reduced additive `XOR` counts via Frobenius cyclotomic cosets; and Jordan et al. [4] and Khattar et al. [5] applied reversible Forney phase scanning to DQI.

Within `knowledge/quantum/`, feed locator and evaluator registers from [coherent-syndrome-decoding-and-reversible-pebbling](./coherent-syndrome-decoding-and-reversible-pebbling.md) into this zero-Toffoli coset scanner, share composite tower representations with [tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication](./tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication.md), and compress the compile-time `CX` basis-conversion matrices via Boyar-Peralta / Paar SLPs in [clifford-graph-state-extraction-and-cnot-parity-synthesis](../zx-calculus/clifford-graph-state-extraction-and-cnot-parity-synthesis.md).

## References

- [1] Sian-Jheng Lin, Wei-Ho Chung, and Yunghsiang S. Han, "Novel Polynomial Basis and Its Application to Reed-Solomon Erasure Codes," Proceedings of IEEE FOCS, pp. 316-325 (2014), Section II subspace-vanishing polynomial basis and additive FFT butterfly. [arXiv:1404.3458](https://arxiv.org/abs/1404.3458)
- [2] Daniel J. Bernstein, Tung Chou, and Peter Schwabe, "McBits: Fast constant-time code-based cryptography," Proceedings of CHES, LNCS Vol. 8086, pp. 250-272 (2013), additive FFT Chien/Forney root scanning. [PQClean/PQClean@29639360 (fft.c)](https://github.com/PQClean/PQClean/tree/29639360/crypto_kem/mceliece348864/clean)
- [3] Ning Chen and Zhiyuan Yan, "Cyclotomic FFTs With Reduced Additive Complexities Based on a Novel Common Subexpression Elimination Algorithm," IEEE Transactions on Signal Processing, Vol. 57, No. 3, pp. 1010-1020 (2009), Frobenius cyclotomic-coset linearized evaluation. [arXiv:0710.1879](https://arxiv.org/abs/0710.1879)
- [4] Stephen P. Jordan, Noah Shutty, Mary Wootters, Adam Zalcman, Alexander Schmidhuber, Robbie King, Sergei V. Isakov, and Ryan Babbush, "Optimization by Decoded Quantum Interferometry" (2024). [arXiv:2408.08292](https://arxiv.org/abs/2408.08292)
- [5] Tanuj Khattar, Noah Shutty, Craig Gidney, Adam Zalcman, Noureldin Yosri, Dmitri Maslov, Ryan Babbush, and Stephen P. Jordan, "Verifiable Quantum Advantage via Optimized DQI Circuits" (2025), coherent root-scanning phase accumulation. [arXiv:2510.10967](https://arxiv.org/abs/2510.10967)
