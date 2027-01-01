<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# SelectSwap QROAM, Sublinear Measurement Unlookup, and Multi-Output XAG Synthesis Break Linear Lookup Walls

Standard unary-iteration Quantum Read-Only Memory (`QROM`) spends $L - 1$ Toffoli gates regardless of word width $b$, while mirroring the forward circuit to uncompute $b$-bit tables doubles non-Clifford cost. Splitting the address into high and low registers via `SelectSwapQROM` reduces forward lookup to $\lceil L / \lambda \rceil + b(\lambda - 1)$ Toffolis, $X$-basis measurement `unlookup` collapses reverse cleanup to $\lceil L / \lambda_u \rceil + (\lambda_u - 1) \approx 2\sqrt{L}$ Toffolis independent of $b$, and multi-output Boolean XOR-AND graph (XAG) plus separable-coset table synthesis compress dense wide-word loaders further under tight ancilla caps.

## Background and Motivation

Classical-to-quantum data loading sits on the critical path of block-encoded chemistry simulations (`PREPARE` alias tables and Givens rotation loaders [2, 3, 4]), piecewise polynomial function tables [5], and windowed arithmetic [6]. Default unary-iteration `QROM` [7] suffers three severe inefficiencies:

- Width-blind linear scaling: unary iteration steps through all $L$ addresses sequentially using $L - 1$ temporary ANDs even when loading a small word width $b$, wasting up to $10\times$ more Toffolis than necessary when $L \gg b$ and clean or dirty workspace qubits exist [1].
- Symmetric $b$-dependent uncomputation: uncomputing $|a\rangle|T[a]\rangle \mapsto |a\rangle|0\rangle^{\otimes b}$ by running the adjoint of `SelectSwapQROM` pays $b(\lambda - 1)$ controlled-SWAP Toffolis a second time, even though $X$-basis measurement of $|T[a]\rangle$ already clears all $b$ qubits to $|0\rangle$ and leaves only a 1-bit sign parity $(-1)^{m \cdot T[a]}$ to fix [2, 8].
- Independent column emission and rank collapse: loading $W = 30 \dots 60$ output bits across $L \sim 10^3$ addresses via independent column multiplexers ignores shared algebraic normal form (`ANF`) monomials and separable $f(a_{\text{hi}}) \oplus g(a_{\text{lo}})$ coset structure [3, 4, 9], whereas attempting to synthesize a $2^k$-row polynomial table from a $d$-wire quadratic AND pool fails outright whenever $1 + d + \binom{d}{2} < 2^k$.

Combining `SelectSwapQROM` clean/dirty block sizing [1, 8], single-pass and multi-table deferred measurement `unlookup` [2, 8], separable-coset table co-optimization [4], and multiplicative-complexity XAG sharing [9] hits near-Shannon Toffoli floors across both wide-ancilla and tight-width regimes.

## Applicability

Match the lookup and uncomputation architecture to table length $L$, word width $b$, and available clean or dirty workspace qubits $Q_{\text{free}}$:

```text
Forward lookup |a>|0>^b (L rows, width b)
  +-- Q_free >= b*(lambda - 1) clean  --> Clean SelectSwapQROM: ceil(L/lambda) - 1 + b*(lambda - 1) Toffolis
  +-- Dirty borrowed wires available  --> Dirty SelectSwapQROM: 2*ceil(L/lambda) + 4*b*(lambda - 1) Toffolis
  +-- Tight width & structured words  --> Split (a_hi, a_lo) cache + separable coset + multi-output XAG
Reverse uncompute |a>|T[a]> -> |a>|0>^b (address |a> unmutated)
  --> X-measure |T[a]> -> m in {0,1}^b -> 1-bit sign lookup (-1)^{m . T[a]}: ceil(L/lambda_u) + lambda_u - 2 Toffolis
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: Select-Swap clean and dirty block trade-offs [1], $X$-basis measurement reduction of $b$-bit table cleanup to 1-bit sign phasing (`QROAMCleanAdjoint` [2, 8]), joint single-pass repayment of multiple phase debts sharing address $|a\rangle$, and quadratic Boolean rank ceilings $1 + d + \binom{d}{2}$ hold across all fault-tolerant gate sets.
- Tier 2 recalibrated parameters: choose clean forward block factor $\lambda^* \in \{\lfloor \sqrt{L / b} \rfloor, \lceil \sqrt{L / b} \rceil\}$ capped by $\lambda \le 1 + Q_{\text{free}} / b$, dirty block factor $\lambda_{\text{dirty}}^* \approx \sqrt{L / (2b)}$ (beating unary `QROM` strictly when $L > (12 + 8\sqrt{2}) b \approx 23.31 b$, or $L > 24 b + 2$ at power-of-two $\lambda = 4$), and width-independent unlookup factor $\lambda_u^* \in \{\lfloor \sqrt{L} \rfloor, \lceil \sqrt{L} \rceil\}$.
- Tier 3 target-contract specifics: when a block-encoding oracle executes repeated forward and adjoint lookups coherently without classical state persisted across calls, uncompute internal unary caches cleanly inside each call while verifying exact phase parity across all $L$ addresses and measurement branches.

## Principles and Analysis

### Clean Versus Dirty `SelectSwapQROM` Scaling

Partition address $a \in \{0, \dots, L - 1\}$ into quotient $q = \lfloor a / \lambda \rfloor \in \{0, \dots, \lceil L / \lambda \rceil - 1\}$ and remainder $r = a \bmod \lambda \in \{0, \dots, \lambda - 1\}$ (for power-of-two block size $\lambda = 2^k$, $q = a \gg k$ and $r = a \ \& \ (\lambda - 1)$).

With $\lambda b$ clean $|0\rangle$ target/staging qubits (`QROAMClean` [2, 8]), a unary-iteration select block over $q$ loads all $\lambda$ candidate $b$-bit words $T[q\lambda + 0], \dots, T[q\lambda + \lambda - 1]$ simultaneously in parallel CNOT fans at cost $\lceil L / \lambda \rceil - 1$ Toffolis, after which a binary tree of `CSWAP` networks controlled on $r$ routes word $T[q\lambda + r]$ into slot 0 in $b(\lambda - 1)$ Toffolis:

$$
T_{\text{clean-fwd}}(L, b, \lambda) = \left\lceil \frac{L}{\lambda} \right\rceil - 1 + b(\lambda - 1) \approx 2\sqrt{L b} - b
$$

When no clean ancillae are free but $(\lambda - 1) b$ dirty wires $|\psi_{\text{dirty}}\rangle$ holding live data can be borrowed temporarily (`SelectSwapQROM` with `use_dirty_ancilla=True` [1, 8]), running the swap network twice and toggling the select CNOT fans twice cancels the unknown dirty state $|\psi_{\text{dirty}}\rangle \oplus T \oplus T = |\psi_{\text{dirty}}\rangle$, achieving $T_{\text{dirty-fwd}}(L, b, \lambda) = 2\lceil L / \lambda \rceil + 4 b (\lambda - 1)$ Toffolis with zero clean staging qubits. At $\lambda = 2$, $2\lceil L / 2 \rceil + 4b \ge L + 4b > L - 1$ never beats unary `QROM`; optimizing continuously at $\lambda^* = \sqrt{L / (2b)}$ yields $4\sqrt{2Lb} - 4b < L$ strictly for $L > (12 + 8\sqrt{2})b \approx 23.31b$, and at the smallest worthwhile power-of-two factor $\lambda = 4$ requires $L > 24b + 2$.

### Width-Independent $2\sqrt{L}$ Measurement Unlookup and Multi-Table Debt Coalescing

Suppose forward stages looked up $K \ge 1$ tables $|a\rangle \mapsto |a\rangle |T^{(1)}[a]\rangle \cdots |T^{(K)}[a]\rangle$ of widths $b_1, \dots, b_K$ from the same unmutated address $|a\rangle$. Measuring every output bit in the $X$ basis (`H` + measure-reset) yields classical bitstrings $m^{(1)} \in \{0, 1\}^{b_1}, \dots, m^{(K)} \in \{0, 1\}^{b_K}$, resetting all $\sum_j b_j$ output qubits to $|0\rangle$ while imparting the combined classical-quantum sign parity [2, 8]:

$$
\Phi(a) = \bigoplus_{j=1}^K \Big( \mathrm{popcount}\big(m^{(j)} \wedge T^{(j)}[a]\big) \bmod 2 \Big) \in \{0, 1\}
$$

Instead of running $K$ separate unlookups, compute the single $L$-bit classical sign table $\Phi[0 \dots L - 1]$ on the fly from the measured outcomes $(m^{(1)}, \dots, m^{(K)})$, split $a = (q_u, r_u)$ with $\lambda_u = 2^{k_u} \approx \sqrt{L}$, decode $r_u$ into a $\lambda_u$-bit one-hot phase register ($\lambda_u - 1$ temporary ANDs, uncomputed for $0$ $T$ gates via MBUC), and apply one $\lceil L / \lambda_u \rceil$-step unary `CZ` sweep ($\lceil L / \lambda_u \rceil - 1$ temporary ANDs) [2, 8]:

$$
T_{\text{joint-unlookup}}(L, \lambda_u) = \left\lceil \frac{L}{\lambda_u} \right\rceil + \lambda_u - 2 \approx 2\sqrt{L} - 2
$$

Notice two dramatic savings: uncomputation cost is completely independent of both word width $\sum_j b_j$ and table count $K$. For $K = 3$ tables of 16 bits over $L = 256$ rows ($48$ total output bits), three separate unitary adjoints cost $> 180$ Toffolis and three separate MBUC unlookups cost $3 \times 30 = 90$ Toffolis, whereas one joint deferred MBUC unlookup repays all three phase debts in $30$ Toffolis ($\lambda_u = 16$).

### Separable-Coset Table Co-Optimization and Quadratic Pool Rank Ceilings

When a strict qubit cap $Q_{\max}$ forbids allocating $\lambda b$ staging wires for `SelectSwapQROM`, split $a = (h, l)$ ($l \in \{0, \dots, 2^{k_0} - 1\}$) and precompute a shared unary-times-low-basis AND cache of dimension $D_{\text{cache}}$ once per multi-output batch. Any output bit column $y(h, l)$ that satisfies a separable coset relation $y(h, l) = f(h) \oplus g(l)$ requires zero cross-product Toffolis between $h$ and $l$ (`CX` fans from the unary $h$ rail and raw $l$ wires suffice). Consequently, multi-output Toffoli cost scales purely with the non-separable $\mathbb{F}_2$ quotient rank $O_k \le b$ rather than full bit width $b$, and factoring shared two-input products via `XAG` algebraic rewriting (`mockturtle` [9]) pushes cost close to the Shannon counting floor. Conversely, if a synthesis routine attempts to span arbitrary $2^k$-row Boolean functions using only degree-$\le 2$ monomials over a $d$-wire basis pool, verify the hard rank inequality upfront:

$$
\dim_{\mathbb{F}_2}(\mathcal{P}_{\le 2}(d)) = 1 + d + \frac{d(d - 1)}{2} \ge 2^k
$$

At $k = 8$ ($256$ rows), any pool with $d \le 21$ ($1 + 21 + 210 = 232 < 256$) is algebraically rank-deficient and fails generic 256-row synthesis unless $k$ drops to $6$ or $7$ ($64$ or $128$ rows, requiring only $d \ge 11$ or $d \ge 16$).

## Method and Implementation

Upstream coordinates in Google Qualtran (`SelectSwapQROM` and `QROAMCleanAdjoint`) and EPFL mockturtle are indexed in [code_refs.md](./qrom-select-swap-and-measurement-unlookup/code_refs.md). The companion directory packages the clean/dirty `SelectSwapQROM` cost optimizer, statevector joint multi-table $X$-measurement `unlookup` simulator, separable-coset rank analyzer, and quadratic pool rank guard in [select_swap_qroam.py](./qrom-select-swap-and-measurement-unlookup/select_swap_qroam.py) alongside its sub-second falsification probe in [verify_probe.py](./qrom-select-swap-and-measurement-unlookup/verify_probe.py):

```python
from __future__ import annotations

import math


def optimal_clean_qroam_toffolis(
    num_entries: int,
    word_bits: int,
    *,
    max_clean_ancilla: int | None = None,
) -> tuple[int, int, int]:
    """Return `(block_lambda, forward_toffolis, unlookup_toffolis)` for clean QROAM + MBUC."""
    best_fwd: tuple[int, int] | None = None
    max_k = max(0, (num_entries - 1).bit_length())
    for k in range(max_k + 1):
        lam = 1 << k
        needed_anc = word_bits * (lam - 1)
        if max_clean_ancilla is not None and needed_anc > max_clean_ancilla:
            continue
        fwd_t = math.ceil(num_entries / lam) - 1 + word_bits * (lam - 1)
        if best_fwd is None or fwd_t < best_fwd[1]:
            best_fwd = (lam, fwd_t)
    assert best_fwd is not None

    best_un = num_entries - 1
    for k_u in range(max_k + 1):
        lam_u = 1 << k_u
        if max_clean_ancilla is not None and (lam_u - 1) > max_clean_ancilla:
            continue
        un_t = max(0, math.ceil(num_entries / lam_u) - 1) + (lam_u - 1)
        best_un = min(best_un, un_t)
    return best_fwd[0], best_fwd[1], best_un


def quadratic_pool_can_span_table(pool_wires: int, address_bits: int) -> bool:
    """Return True if degree-<=2 F_2 polynomials over `pool_wires` can span `2^address_bits`."""
    span_dim = 1 + pool_wires + (pool_wires * (pool_wires - 1)) // 2
    return span_dim >= (1 << address_bits)
```

Run the standalone falsification probe to confirm exact statevector restoration $|a\rangle|0\rangle$ across random multi-table $X$-basis measurement `unlookup` branches, sublinear $2\sqrt{L}$ scaling ($L = 1024, b = 32$: $1023 \to 351$ forward Toffolis and $62$ joint unlookup Toffolis), dirty-ancilla gain at $L = 1024, b = 8$ ($480$ Toffolis) versus loss below $L \le 23.31 b$ ($L = 128, b = 8$), separable-coset rank drop, and the $d = 20 < 22$ quadratic rank failure on 256-row tables:

```bash
python3 -B knowledge/quantum/fault-tolerant-arithmetic/qrom-select-swap-and-measurement-unlookup/verify_probe.py
```

## Experimental Setup

Low, Kliuchnikov, and Schaeffer [1] proved clean and dirty `SelectSwap` bounds; Berry et al. [2] and Qualtran (`Qualtran@f559b12a` [8]) implemented $X$-measurement `QROAMCleanAdjoint`; Low et al. [4] analyzed forward `QR` and inverse `QI` QROAM tradeoffs on electronic-structure block encodings; and Soeken et al. [9] developed multiplicative-complexity `XAG` optimization in `mockturtle`. Our verification probe simulates exact complex superpositions over $L = 64$ addresses loading $K = 3$ tables simultaneously and uncomputing all three in one single-pass sign-table `unlookup`.

## Results and Boundaries

Pairing `SelectSwapQROM` forward staging with joint deferred $X$-measurement `unlookup` and separable-coset rank compression cuts data-loading Toffolis by 3x to 16x:

| Lookup Scenario | Unary QROM + Adjoint | Clean QROAM + Joint MBUC [1, 2, 8] | Net Non-Clifford Savings & Boundary |
| --- | --- | --- | --- |
| $L = 1024, b = 32$ ($1$ table, clean ancilla) | $1023 + 1023 = 2046$ Toffolis | $351$ fwd ($\lambda = 4$) + $62$ rev ($\lambda_u = 32$) = $413$ Toffolis | $-79.8\%$ Toffolis; needs $96$ clean staging wires |
| $L = 256, b = 16 \times 3$ tables (shared $|a\rangle$) | $3 \times (255 + 255) = 1530$ Toffolis | $3 \times 111$ fwd + $1 \times 30$ joint MBUC = $363$ Toffolis | Joint MBUC saves $66.7\%$ vs 3 separate MBUCs ($30$ vs $90$ Toffolis) |
| Dirty-ancilla `SelectSwapQROM` ($L = 1024, b = 8$) [1] | $1023$ fwd Toffolis ($0$ staging) | $480$ fwd Toffolis ($\lambda = 8$, $56$ dirty wires) | $-53.1\%$ fwd Toffolis; loses when $L \le (12 + 8\sqrt{2}) b \approx 23.31 b$ |
| 32-bit batch with 12 separable $f(h) \oplus g(l)$ cols | Full 32-col cross-ANDs | $O_k = 20$ non-separable quotient cols + 0-Toffoli `CX` fans | $-37.5\%$ cross-product rank inside strict qubit cap |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: always uncompute read-only table outputs via $X$-basis measurement `unlookup` ($2\sqrt{L} - 2$ Toffolis) rather than adjoint `SelectSwapQROM`, and coalesce all tables sharing an unmutated address register $|a\rangle$ into a single joint deferred sign-parity sweep.
- Tier 2 clean-versus-dirty and rank thresholds: enable dirty-ancilla `SelectSwapQROM` only when $L > (12 + 8\sqrt{2}) b \approx 23.31 b$ (for power-of-two $\lambda = 4$, $L > 24 b + 2$; at $\lambda = 2$, $2\lceil L / 2 \rceil + 4b$ always exceeds unary `QROM`'s $L - 1$ cost), and enforce $1 + d + \binom{d}{2} \ge 2^k$ before invoking degree-2 pool synthesizers.
- Tier 3 address-mutation guard: never defer `unlookup` past a stage that mutates or shifts the address register $|a\rangle$ in place unless the modified address maps bijectively back to $a$ during the sign-table sweep.

## Pitfalls and Troubleshooting

### Enabling Dirty-Ancilla `SelectSwapQROM` on Short Wide Tables ($L \le 23.31 b$)

Because dirty-ancilla cancellation runs two unary select passes and four `CSWAP` passes ($2\lceil L / \lambda \rceil + 4b(\lambda - 1)$ Toffolis), even at $L = 128, b = 8$ ($L = 16b$) every $\lambda \ge 2$ costs at least $160$ Toffolis versus $127$ for plain $\lambda = 1$ unary `QROM`. Always include $\lambda = 1$ ($L - 1$ Toffolis, 0 staging qubits) in the candidate block-size sweep.

### Mutating the Address Register Before Repaying Deferred MBUC Phase Debt

Measuring $|T[a]\rangle$ in the $X$ basis immediately frees the $b$ target wires for downstream reuse while leaving phase $(-1)^{m \cdot T[a]}$ on $|a\rangle$. If a downstream stage overwrites $|a\rangle \leftarrow |g(a)\rangle$ before the sign-table `CZ` sweep executes, applying $\Phi[a]$ to $|g(a)\rangle$ corrupts the state phases across every branch where $m \ne 0$. Repay all deferred phase debts before mutating $|a\rangle$.

### Ignoring Temporary Eviction Spikes Inside Rolling Ancilla Caches

Under a strict qubit ceiling, building an oversized unary-AND cache that leaves only 1 or 2 spare wires forces repeated measurement eviction and recomputation of cached products, adding hidden Toffolis and `CZ` phase fixups that can erase the cache's net savings. Size the cache or reduce non-separable output rank $O_k$ during table co-optimization so zero cache evictions occur.

## Related Work

Low, Kliuchnikov, and Schaeffer [1] introduced `SelectSwap` clean/dirty lookup trade-offs; Berry et al. [2] derived $2\sqrt{L}$ measurement-based `QROAM` uncomputation; Lee et al. [3] and Low et al. [4] coupled `QROAM` to Tensor Hypercontraction chemistry block encodings; and Soeken et al. [9] built SAT and algebraic `XAG` multiplicative-complexity minimizers in `mockturtle`.

Within `knowledge/quantum/`, pair `QROAM` tables with windowed multipliers and $(w - 1)$-Toffoli bipolar Horner accumulators in [gidney-temporary-and-mbuc-and-bipolar-adders](./gidney-temporary-and-mbuc-and-bipolar-adders.md), load piecewise minimax approximation coefficients for [catalytic-phase-gradients-and-piecewise-polynomial-phasing](./catalytic-phase-gradients-and-piecewise-polynomial-phasing.md), and connect multi-output XAG bilinear sharing to extension-field broadcast codes in [tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication](../finite-field-and-decoder-synthesis/tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication.md).

## References

- [1] Guang Hao Low, Vadym Kliuchnikov, and Luke Schaeffer, "Trading T-gates for dirty qubits in state preparation and unitary synthesis," Quantum 8, 1375 (2024), `SelectSwap` clean and dirty ancilla QROM bounds. [arXiv:1812.00954](https://arxiv.org/abs/1812.00954)
- [2] Dominic W. Berry, Craig Gidney, Mario Motta, Jarrod R. McClean, and Ryan Babbush, "Qubitization of Arbitrary Basis Quantum Chemistry Leveraging Sparsity and Low Rank Factorization," Quantum 3, 208 (2019), Appendix C measurement-based `QROAM` uncomputation. [arXiv:1902.02134](https://arxiv.org/abs/1902.02134)
- [3] Joonho Lee, Dominic W. Berry, Craig Gidney, William J. Huggins, Jarrod R. McClean, Nathan Wiebe, and Ryan Babbush, "Even More Efficient Quantum Computations of Chemistry Through Tensor Hypercontraction," PRX Quantum 2, 030305 (2021). [arXiv:2011.03494](https://arxiv.org/abs/2011.03494)
- [4] Guang Hao Low, Robbie King, Dominic W. Berry, Qiushi Han, A. Eugene DePrince III, Alec White, Ryan Babbush, Rolando D. Somma, and Nicholas C. Rubin, "Fast quantum simulation of electronic structure by spectrum amplification," Physical Review X 15, 041016 (2025), Sum-of-Squares Spectrum Amplification (SOSSA) with double-factorized (DF) and tensor hypercontraction (THC) block-encoding `QROAM` resource models. [arXiv:2502.15882](https://arxiv.org/abs/2502.15882)
- [5] Thomas Haner, Martin Roetteler, and Krysta M. Svore, "Optimizing Quantum Circuits for Arithmetic" (2018), parallel piecewise table lookup. [arXiv:1805.12445](https://arxiv.org/abs/1805.12445)
- [6] Craig Gidney, "Windowed quantum arithmetic" (2019), windowed table lookup and measurement unlookup. [arXiv:1905.07682](https://arxiv.org/abs/1905.07682)
- [7] Ryan Babbush, Craig Gidney, Dominic W. Berry, Nathan Wiebe, Jarrod McClean, Alexandru Paler, Austin Fowler, and Hartmut Neven, "Encoding Electronic Spectra in Quantum Circuits with Linear T Complexity," Physical Review X 8, 041015 (2018), unary-iteration `QROM`. [arXiv:1805.03662](https://arxiv.org/abs/1805.03662)
- [8] Google Qualtran `SelectSwapQROM` and `QROAMCleanAdjoint` Data-Loading Bloqs. [quantumlib/Qualtran@f559b12a (select_swap_qrom.py)](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/data_loading/select_swap_qrom.py); [qroam_clean.py](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/data_loading/qroam_clean.py)
- [9] Mathias Soeken, Heinz Riener, Winston Haaswijk, Eleonora Testa, Bruno Schmitt, Giulia Meuli, Fereshte Mozafari, and Giovanni De Micheli, "The EPFL Logic Synthesis Libraries" (2022), `mockturtle` multiplicative-complexity `XAG` optimization. [arXiv:1805.05121](https://arxiv.org/abs/1805.05121); [lsils/mockturtle@a113aa44 (xag_optimization.hpp)](https://github.com/lsils/mockturtle/blob/a113aa44/include/mockturtle/algorithms/xag_optimization.hpp)
