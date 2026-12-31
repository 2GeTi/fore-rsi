<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Branchless Berlekamp-Massey Folding, Key-Equation Syndrome Zeroing, and Extension-Field CRT Compress Coherent Decoding

Coherent reversible syndrome decoders for Decoded Quantum Interferometry (`DQI`) must uncompute error-locator polynomials and restore all $n$ input syndrome registers under steep $Q^\alpha \cdot C_{\text{gate}}$ spacetime costs and strict exact-decoding error bounds. Combining branchless shared-update Berlekamp-Massey or multi-step $t$-block transfer folding, descending key-equation high-syndrome zeroing to reclaim clean internal workspace wires without zero-pivot branches, and irreducible quadratic extension-field ($\mathbb{F}_{2^{2b}} \setminus \mathbb{F}_{2^b}$) projective Chinese-Remainder evaluation eliminates both ancilla bloat and base-field root-collision failures.

## Background and Motivation

In Decoded Quantum Interferometry (`DQI` [1, 2]), solving max-LINSAT or Optimal Polynomial Intersection reduces coherently to decoding up to $\ell = \lfloor n / 2 \rfloor$ errors from $n$ quantum syndrome registers $|S_0 \dots S_{n-1}\rangle$ over $\mathbb{F}_{2^b}$ so that error-value phase parities cancel quantum interference junk while returning $|S_0 \dots S_{n-1}\rangle$ intact and all scratch ancillae to $|0\rangle$. Direct reversible translations of classical Reed-Solomon decoders hit three structural cliffs:

- Out-of-place register bloat across rounds: classical Berlekamp-Massey (`BM`) branches on zero discrepancy ($\Delta_r = 0$) and mutates locator polynomials in place; naive reversible translations keep $2\ell$ historical discrepancy and backup registers alive so the computation can reverse, adding hundreds of auxiliary qubits and blowing up $Q^\alpha$ [2, 3].
- Single-step polynomial traversal cost: updating full degree-$\ell$ locator and auxiliary polynomials one syndrome step at a time performs $O(\ell^2)$ full-width field multiplications and $\ell$ wide divisions, spending 50% to 65% of total circuit Toffolis in serial polynomial updates and recursive rational walks.
- Base-field CRT collisions and error spikes: attempting to accelerate polynomial division or rational interpolation by evaluating at $2\ell$ points inside the base field $\mathbb{F}_{2^b}$ fails whenever a chosen evaluation point coincides with an actual error location ($D(x_i) = 0$). Under high error weights (for instance $w = 31$ over $\mathbb{F}_{2^{12}}$), 16 base-field points suffer $> 11\%$ collision rates, and under statistical sampling verification even a single decoding failure ($k = 1$ versus $k = 0$) jumps the one-sided Clopper-Pearson upper confidence bound on failure probability sharply.

Combining division-free / multi-step block transfer folding [3, 4], descending key-equation syndrome zeroing [3], and root-free $\mathbb{F}_{2^{2b}} \setminus \mathbb{F}_{2^b}$ quadratic CRT evaluation overcomes all three barriers simultaneously.

## Applicability

Deploy these reversible algebraic decoding primitives whenever compiling coherent linear-code, BCH, or Reed-Solomon syndrome decoders under strict qubit-width and failure-rate bounds:

```text
Live syndromes |S_0..S_{n-1}> (n * b qubits)
  --> Branchless shared-update BM or t-step (t = 2..4) 2x2 M-Pade block transfer folding -> |D(x)>
  --> Descending key-equation zeroing (i = l-1 down to l-k) -> reclaims k*b clean |0> wires inside S
  --> Irreducible quadratic CRT (GF(2^{2b}) \ GF(2^b)) -> 0 root collisions -> Forney phase scan + reverse
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: branchless projective Berlekamp-Massey and M-Pade $2 \times 2$ block transfer associativity [1, 3, 4], descending Reed-Solomon key-equation vanishing $\sum_{j=0}^\ell \sigma_j S_{r - j} = 0$ ($\forall r \ge \ell$), and absence of $\mathbb{F}_{2^b}$-rational roots inside $\mathbb{F}_{2^{2b}} \setminus \mathbb{F}_{2^b}$ hold over every finite field $\mathbb{F}_{q}$.
- Tier 2 recalibrated parameters: tune block-folding step size $t \in \{2, 4\}$ to minimize total $\mathbb{F}_{2^b}$ multiplications across degree $\ell$, pick reclaimed syndrome count $k \in [4, \ell]$ to absorb peak downstream workspace inside the mandatory $n b$-qubit syndrome footprint, and require candidate decoders to preserve exact zero-failure algebraic correctness across all error weights $0 \le w \le \ell$.
- Tier 3 verifier and allocator invariants: preserve pairwise disjoint syndrome register restoration and zero continuous rotations when required by fault-tolerant syndrome contracts [2], and synchronize `LIFO` free-qubit allocator stacks across forward and reverse stage boundaries so wire indices never drift.

## Principles and Analysis

### Branchless Shared-Update Berlekamp-Massey and $t$-Step Block Transfer Folding

For syndromes $S(z) = \sum_{r=0}^{2\ell-1} S_r z^r$, the error-locator polynomial $\sigma(z) = 1 + \sum_{j=1}^\ell \sigma_j z^j$ ($\deg \sigma = w \le \ell$) and error-evaluator polynomial $\omega(z) \equiv \sigma(z) S(z) \pmod{z^{2\ell}}$ ($\deg \omega < w$) satisfy the key equation $\sigma_0 S_r + \sigma_1 S_{r-1} + \dots + \sigma_\ell S_{r-\ell} = 0$ for every $r \in \{\ell, \dots, 2\ell - 1\}$ [1, 2].

In division-free projective Berlekamp-Massey (or rescaled shared-update BM [2, 3]), maintaining running scalar $\delta \in \mathbb{F}_{2^b}$ alongside $(\sigma^{(r)}(z), B^{(r)}(z))$ updates at step $r$ via discrepancy $d_r = \sum_{j=0}^\ell \sigma_j^{(r)} S_{r-j}$:

$$
\sigma^{(r+1)}(z) = \delta \cdot \sigma^{(r)}(z) \oplus d_r z \cdot B^{(r)}(z)
$$

Controlled conditional routing swaps $(\sigma^{(r)}, z B^{(r)})$ and $(\delta, d_r)$ only when $d_r \ne 0$ and $2 L \le r$, canonicalizing both branches around one shared multiplication kernel [3]. Furthermore, because consecutive $2 \times 2$ polynomial transition steps associate as matrix products $M_{r+t-1} \cdots M_r$ (`M-Pade` divide-and-conquer / half-GCD [4]), folding $t \in \{2, 4\}$ adjacent steps locally on degree-$\le t$ short polynomials before multiplying into the full degree-$\ell$ polynomials cuts full-width polynomial traversals and wide field divisions by a factor of $1 / t$.

### Descending Key-Equation High-Syndrome Zeroing Reclaims Clean Workspace

When $n$ syndrome registers already occupy $n b$ mandatory input/output qubits (for instance $70 \times 12 = 840$ qubits [2]), allocating $50$ extra external scratch qubits inflates $Q^2$ by $+12.3\%$. Once $\sigma(z)$ is computed (normalized with $\sigma_0 = 1$, or multiplying through after a single $\sigma_0^{-1}$ inversion), the key equation expresses each high syndrome $S_{\ell + m}$ ($m \in \{0, \dots, \ell - 1\}$) uniquely in terms of lower syndromes $S_m, \dots, S_{\ell + m - 1}$:

$$
S_{\ell + m} = \bigoplus_{j=1}^{\ell} \sigma_j S_{\ell + m - j}
$$

Crucially, executing `S[l + m] ^= sum_{j=1..l} sigma[j] * S[l + m - j]` in strictly descending order $m = \ell - 1, \ell - 2, \dots, \ell - k$ guarantees that while $S_{\ell + m}$ is being cleared, every lower input $S_{\ell + m - j}$ ($j \ge 1$) on the right-hand side is still untouched [3]. That descending sweep deterministically zeroes $k$ syndrome registers ($k b$ clean $|0\rangle$ qubits) across every error weight $0 \le w \le \ell$ with zero pivot checks and zero failure probability, providing free internal workspace for downstream conversion and root scanning before an ascending reverse sweep restores $|S_{2\ell - k} \dots S_{2\ell - 1}\rangle$ identically. Executing the sweep in ascending order $m = 0, 1, \dots$ overwrites $S_\ell$ before $S_{\ell+1}$ reads it and fails.

### Irreducible Quadratic Extension CRT Eliminates Base-Field Root Collisions

To map polynomial pairs into evaluation or Hankel coordinates via Chinese Remainder interpolation without running an $O(\ell \log \ell)$ multi-level division walk, one needs interpolation nodes $z_1, \dots, z_s$ where the denominator locator $\sigma(z_i)$ never vanishes. Because actual error locators factor strictly over the base field $\sigma(z) = \prod_{u=1}^w (1 \oplus \alpha^{j_u} z)$ with $\alpha^{j_u} \in \mathbb{F}_{2^b}^\times$, picking $s$ evaluation nodes inside $\mathbb{F}_{2^b}^\times$ collides with an active error root with probability:

$$
P_{\text{collide}}(\text{base field}) = 1 - \frac{\binom{2^b - 1 - w}{s}}{\binom{2^b - 1}{s}}
$$

At $b = 12, w = 31, s = 16$, $P_{\text{collide}} = 11.46\%$, forcing either high decoding failure rates or extra backup slots across the scan. By contrast, choosing $\lceil \ell / 2 \rceil + 1$ conjugate pairs inside the quadratic extension complement $\mathbb{F}_{2^{2b}} \setminus \mathbb{F}_{2^b}$ (roots of irreducible quadratics $z^2 + \tau z + \kappa = 0$ over $\mathbb{F}_{2^b}$) guarantees $\sigma(z_i) \ne 0$ for every $0 \le w \le \ell$ with mathematically zero collision probability, because no $\mathbb{F}_{2^b}$-linear factor $(1 \oplus \alpha^j z)$ can vanish at $z_i \notin \mathbb{F}_{2^b}$ [3].

## Method and Implementation

Upstream coordinates for DQI coherent syndrome decoding, reversible pebbling (`caterpillar`), and divide-and-conquer M-Pade recurrences are indexed in [code_refs.md](./coherent-syndrome-decoding-and-reversible-pebbling/code_refs.md). The companion directory packages the branchless projective Berlekamp-Massey decoder, descending key-equation high-syndrome zeroing and restoration engine, base-field versus quadratic-extension root-collision analyzer, and one-sided Clopper-Pearson binomial upper-bound calculator in [coherent_bm_pebble.py](./coherent-syndrome-decoding-and-reversible-pebbling/coherent_bm_pebble.py) alongside its sub-second falsification probe in [verify_probe.py](./coherent-syndrome-decoding-and-reversible-pebbling/verify_probe.py):

```python
from __future__ import annotations

from collections.abc import Sequence


def zero_high_syndromes_descending(
    syndromes: Sequence[int],
    locator_monic: Sequence[int],
    num_reclaim: int,
    *,
    gf_mul,
) -> list[int]:
    """Deterministically zero the top `num_reclaim` syndromes into clean `|0>` workspace.

    Requires `locator_monic[0] == 1` and `len(syndromes) == 2 * ell` where `ell = len(locator_monic) - 1`.
    Sweeping `m` in descending order `ell - 1` down to `ell - num_reclaim` keeps all RHS syndromes intact.
    """
    ell = len(locator_monic) - 1
    work = list(syndromes)
    if not (0 <= num_reclaim <= ell):
        raise ValueError(f"num_reclaim must lie in [0, {ell}], got {num_reclaim}.")
    for m in range(ell - 1, ell - 1 - num_reclaim, -1):
        target_idx = ell + m
        rhs = 0
        for j in range(1, ell + 1):
            rhs ^= gf_mul(locator_monic[j], work[target_idx - j])
        work[target_idx] ^= rhs
    return work


def restore_high_syndromes_ascending(
    partially_zeroed: Sequence[int],
    locator_monic: Sequence[int],
    num_reclaim: int,
    *,
    gf_mul,
) -> list[int]:
    """Exact inverse of `zero_high_syndromes_descending` running in ascending index order."""
    ell = len(locator_monic) - 1
    work = list(partially_zeroed)
    for m in range(ell - num_reclaim, ell):
        target_idx = ell + m
        rhs = 0
        for j in range(1, ell + 1):
            rhs ^= gf_mul(locator_monic[j], work[target_idx - j])
        work[target_idx] ^= rhs
    return work
```

Run the standalone falsification probe to confirm 100% zero-error branchless Berlekamp-Massey locator recovery across weights $0 \dots \ell$, exact zeroing and restoration of $\ell$ high syndromes (versus ascending-order corruption), $11.5\%$ base-field collision versus $0.0\%$ quadratic-extension collision at $w = 31$, and the $+20.8\%$ jump in the one-sided Clopper-Pearson failure-rate upper bound from $0$ to $1$ error in $10\,000$ trials:

```bash
python3 -B knowledge/quantum/finite-field-and-decoder-synthesis/coherent-syndrome-decoding-and-reversible-pebbling/verify_probe.py
```

## Experimental Setup

Jordan et al. [1] and Khattar et al. [2] formulated coherent Reed-Solomon MBUC syndrome decoding for DQI; Meuli et al. [5] formalized reversible pebbling games (`caterpillar`); and Gu et al. [3] introduced shared-update BM, descending syndrome zeroing, and extension-field decoding blocks. Our probe simulates reversible branchless BM and descending key-equation syndrome zeroing over $\mathbb{F}_{2^8}$ ($m = 255, n = 16, \ell = 8$) across 200 multi-weight random error vectors and evaluates exact hypergeometric collision probabilities for $(m = 4095, n = 70, b = 12)$ alongside general Clopper-Pearson binomial confidence bounds.

## Results and Boundaries

Combining internal key-equation wire reclamation, $t$-step block transfer folding, and root-free quadratic-extension CRT evaluation lowers both qubit width and Toffoli count simultaneously:

| Decoder Mechanism | Naive / Base-Field Alternative | Reclaimed / Extension-Field Design | Verified Spacetime Impact & Boundary |
| --- | --- | --- | --- |
| Descending key-equation syndrome zeroing [3] | $+48 \dots 180$ external scratch qubits | Reclaims up to $\ell b$ ($420$ at $\ell=35, b=12$) clean `|0>` wires | $0$ zero-pivot branches across $w = 0 \dots \ell$; cuts $Q^2$ by $6\% \dots 10\%$ |
| $t = 2 / 4$ block transfer matrix folding [4] | $2\ell$ full-degree serial updates + $\ell$ wide divs | $1 / t$ main-polynomial sweeps + short local merges | Cuts synthesis polynomial Toffolis by $40\%$ to $60\%$ |
| $\mathbb{F}_{2^{2b}} \setminus \mathbb{F}_{2^b}$ quadratic CRT finish [3] | $16$ $\mathbb{F}_{2^{12}}$ base points ($11.5\%$ root collision) | $\lceil \ell / 2 \rceil + 1$ irreducible quadratics | $0.000\%$ root collisions at zero backup-slot width bloat |
| Binomial confidence bound ($N = 10\,000, \delta = 10^{-6}$) | $0$ errors: $\epsilon_+ = 1.38 \times 10^{-3}$ | $1$ error: $\epsilon_+ = 1.67 \times 10^{-3}$ ($+20.8\%$) | Rare algebraic corner-case failures sharply degrade certified bounds |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: never evaluate rational error-locator forms at unguarded base-field points $\mathbb{F}_{2^b}^\times$ when $w / 2^b$ is non-negligible (use irreducible quadratic $\mathbb{F}_{2^{2b}} \setminus \mathbb{F}_{2^b}$ nodes instead), and sweep key-equation syndrome clearing strictly in descending index order.
- Tier 2 exactness over approximate shortcuts: under statistical sampling verification at high confidence $1 - \delta$, even a single rare decoding failure jumps the Clopper-Pearson upper bound $\epsilon_+(k, N, \delta)$ noticeably; prefer algebraically exact invariants (such as projective $\sigma_0 \cdot \delta$ rescaling or full confluent block transfers) over lossy history truncation.
- Tier 3 `LIFO` qubit-allocator symmetry: when modifying mid-decoder scratch allocations inside a reversible circuit builder, restore the exact `LIFO` free-qubit stack permutation at stage exit so downstream reverse stages pop identical wire IDs.

## Pitfalls and Troubleshooting

### Clearing High Syndromes in Ascending Instead of Descending Order

Running `S[ell + m] ^= sum_{j=1..ell} sigma[j] * S[ell + m - j]` from $m = 0$ upward zeroes $S_\ell$ first, so step $m = 1$ reads $0$ instead of the true $S_\ell$ and leaves non-zero garbage on $S_{\ell+1}, \dots, S_{2\ell-1}$ whenever $\sigma_1 \ne 0$. Always sweep $m$ downward from $\ell - 1$ to $\ell - k$ during zeroing and upward from $\ell - k$ to $\ell - 1$ during restoration.

### Dropping Berlekamp-Massey Discrepancy History Without Exact Rescaling

Approximating reversible Berlekamp-Massey by truncating discrepancy history or dropping rare consecutive zero-discrepancy transitions introduces non-zero decoding failure rates on corner-case error patterns, which immediately inflates empirical upper confidence bounds $\epsilon_+$ under large-sample verification. Use exact projective rescaling (`sigma_0 * delta`) or confluent block transfers with strictly zero algebraic failure floor.

### Testing Decoders Only on Maximum-Weight Errors ($w = \ell$)

A division-heavy or fixed-degree rational walk that passes on generic full-rank $w = \ell$ inputs frequently divides by zero on under-full error weights $w \in \{0, 1, \dots, \ell - 1\}$ where trailing locator coefficients $\sigma_{w+1} = \dots = \sigma_\ell = 0$ and Hankel submatrices drop rank. Always test small-code probes across the full weight spectrum $w \in \{0, 1, 2, \lfloor \ell / 2 \rfloor, \ell - 1, \ell\}$.

## Related Work

Jordan et al. [1] invented Decoded Quantum Interferometry; Khattar et al. [2] built reversible MBUC syndrome decoders for optimized DQI circuits; Jeannerod et al. [4] established divide-and-conquer M-Pade order-basis recurrences; Meuli et al. [5] formalized reversible pebbling compilers; and Gu et al. [3] introduced shared-update BM and key-equation syndrome zeroing.

Within `knowledge/quantum/`, execute every underlying $\mathbb{F}_{2^{12}}$ and $\mathbb{F}_{2^{24}}$ field product and `GF2MulMBUC` cleanup with [tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication](./tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication.md), feed the decoded $(\sigma(x), \omega(x))$ polynomials directly into zero-Toffoli coset root scanning in [coset-additive-fft-and-frobenius-multipoint-evaluation](./coset-additive-fft-and-frobenius-multipoint-evaluation.md), and compare characteristic-2 pebbling against integer spooky-pebble bounds in [gidney-temporary-and-mbuc-and-bipolar-adders](../fault-tolerant-arithmetic/gidney-temporary-and-mbuc-and-bipolar-adders.md).

## References

- [1] Stephen P. Jordan, Noah Shutty, Mary Wootters, Adam Zalcman, Alexander Schmidhuber, Robbie King, Sergei V. Isakov, and Ryan Babbush, "Optimization by Decoded Quantum Interferometry" (2024), Sections 8 and 14 coherent algebraic Reed-Solomon decoding. [arXiv:2408.08292](https://arxiv.org/abs/2408.08292)
- [2] Tanuj Khattar, Noah Shutty, Craig Gidney, Adam Zalcman, Noureldin Yosri, Dmitri Maslov, Ryan Babbush, and Stephen P. Jordan, "Verifiable Quantum Advantage via Optimized DQI Circuits" (2025), reversible MBUC syndrome decoding and circuit optimization. [arXiv:2510.10967](https://arxiv.org/abs/2510.10967)
- [3] Andi Gu, Alek H. Kemeny, Susanne F. Yelin, and Mikhail D. Lukin, "Discovering state-of-the-art quantum circuits with large language models" (2026), Supplementary Information Section I.A shared-update Berlekamp-Massey, descending syndrome zeroing, and projective extension-field evaluation. [arXiv:2610.22367](https://arxiv.org/abs/2610.22367)
- [4] Claude-Pierre Jeannerod, Vincent Neiger, Eric Schost, and Gilles Villard, "Computing minimal interpolation bases," Journal of Symbolic Computation, Vol. 83, pp. 272-314 (2017), divide-and-conquer $2 \times 2$ M-Pade block transfer folding. [arXiv:1512.03503](https://arxiv.org/abs/1512.03503)
- [5] Giulia Meuli, Mathias Soeken, Martin Roetteler, Nathan Wiebe, and Giovanni De Micheli, "Reversible Pebbling Game for Quantum Memory Management," Proceedings of DATE, pp. 288-291 (2019). [arXiv:1904.02121](https://arxiv.org/abs/1904.02121); [gmeuli/caterpillar@70826d2a](https://github.com/gmeuli/caterpillar/tree/70826d2a)
