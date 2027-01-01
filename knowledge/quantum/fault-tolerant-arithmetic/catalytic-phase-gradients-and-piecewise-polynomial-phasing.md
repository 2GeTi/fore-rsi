<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Catalytic Phase-Gradient Registers, Hamming-Weight Coalescing, and Piecewise Minimax Polynomials Compress Rotation Synthesis

Adding a $b$-bit integer register coherently into a reusable catalytic phase-gradient state $|\mathrm{grad}_b\rangle = 2^{-b/2}\sum_{k=0}^{2^b-1} e^{-2\pi i k / 2^b}|k\rangle$ executes arbitrary diagonal, Givens, and discrete Fourier phase rotations in $b - 1$ Toffolis with zero per-call continuous $R_z(\theta)$ decomposition. When a circuit lacks a persistent gradient register, combining dyadic variable-spaced piecewise minimax (Remez) polynomials, Hamming-weight rotation coalescing, parked-exponent normalization, and global minimax error-margin linear programming minimizes both arithmetic width and single-qubit Clifford+$T$ synthesis cost.

## Background and Motivation

Fault-tolerant simulation of chemistry Hamiltonians, Quantum Fourier Transforms (`QFT`), and fixed-point diagonal phase oracles $|x\rangle \mapsto \exp(2\pi i f(x))|x\rangle$ repeatedly hit an expensive continuous-rotation wall [1, 3, 5, 6]:

- Per-call $R_z(\theta)$ synthesis explosion: decomposing $M$ independent $b$-bit Givens rotations or `QFT` controlled phases directly into Clifford+$T$ gates emits $O(M b)$ continuous $R_z(\theta)$ rotations, each costing $\approx 3\log_2(1/\epsilon)$ $T$ gates under Ross-Selinger gridsynth (or $\approx 0.56\log_2(1/\epsilon) + 5.3$ $T$ gates under mixed fallback synthesis [4]).
- Equal-angle and split-limb duplication: applying $m$ equal-angle rotations $\bigotimes_{j=1}^m R_z(\theta)$ or splitting a function value across multiple carry-free limbs multiplies the active rotation count $n_{\text{rot}}$, shrinking the per-rotation synthesis error budget $\epsilon_{\text{rot}} = \pi \mu / n_{\text{rot}}$ (for leftover margin $\mu$ in turns) and driving up every rotation's $T$ cost simultaneously.
- Width bloat and tight-margin cliffs: evaluating smooth functions such as $1/\sqrt{x}$ or $\arcsin(x)$ via serial Newton-Raphson divisions [5] or Taylor expansions wastes over a thousand Toffolis, whereas naive out-of-place piecewise lookup tables either hold $N + W_{\text{acc}} + W_{\text{table}}$ wires live at once or leave worst-case approximation error within $0.1\%$ of the target tolerance, starving rotation synthesis of margin.

Catalytic phase-gradient addition [1, 2, 7], Gidney's Hamming-weight rotation coalescing [1, 7], dyadic variable-spaced minimax polynomial approximation with parked-exponent normalization [5, 6], and global minimax margin optimization resolve both continuous-angle synthesis overhead and arithmetic width inflation.

## Applicability

Choose between catalytic phase-gradient addition and coalesced direct-rotation minimax synthesis according to the total number of non-Clifford rotations $M$ and the circuit's qubit width penalty:

```text
Many rotations (M >= 6..10, e.g. Givens / QFT / Trotter)
  --> Prepare 1 catalytic |grad_b> (b qubits) + (b - 1)-Toffoli Add per rotation (0 extra R_z)
Equal-angle batch (R_z(theta)^{x m})
  --> Tree of (m - popcount(m)) temporary-AND adders -> floor(log2 m) + 1 binary-weighted R_z
Single-shot narrow phase oracle |x>_N -> exp(2*pi*i*f(x))|x>_N
  --> Leading-one shift + parked exponent (N + 1 wires) + dyadic Remez -> 1 acc + minimax-margin LP
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: shift-eigenstate phase kickback $\mathrm{Add}|w\rangle|\mathrm{grad}_b\rangle = e^{2\pi i w / 2^b}|w\rangle|\mathrm{grad}_b\rangle$ [1, 2], binary Hamming-weight phase folding [1], Chebyshev equioscillation (Remez minimax) piecewise error bounds [6], and Landauer bijective mantissa width conservation hold across all fault-tolerant gate models.
- Tier 2 recalibrated parameters: cross over from direct $R_z$ synthesis to a $b$-qubit catalytic `PhaseGradientState` once rotation count $M$ amortizes the one-time $b$-qubit allocation and preparation cost ($M (c_{\text{rot}}(\epsilon) - 4(b - 1)) > T_{\text{prep}}(b)$ plus spacetime width tax), and calibrate dyadic segment bits $s \in [5, 8]$ against table-lookup rank and polynomial degree.
- Tier 3 gate-set and verifier constraints: when standalone Hadamard gates or catalytic ancilla inputs/outputs are prohibited by a strict $|x\rangle|0\rangle \mapsto e^{2\pi i f(x)}|x\rangle|0\rangle$ oracle contract, emit coalesced single-accumulator $R_z$ gates directly and maximize the minimum leftover tolerance margin $\mu_{\min} = \min_x (\mathrm{tol}(x) - |e(x)|)$ via linear programming [4].

## Principles and Analysis

### Catalytic Phase-Gradient Kickback and Phase-Gradient DFT / QFT

Prepare a $b$-qubit ancilla register once in the Fourier-basis phase-gradient state (`PhaseGradientState` in Qualtran [7]):

$$
|\mathrm{grad}_b\rangle = \frac{1}{\sqrt{2^b}} \sum_{k=0}^{2^b - 1} \exp\!\left(-\frac{2\pi i k}{2^b}\right) |k\rangle = \bigotimes_{j=0}^{b-1} \frac{|0\rangle + \exp(-2\pi i \cdot 2^{j - b}) |1\rangle}{\sqrt{2}}
$$

Applying an in-place modular adder $|w\rangle|k\rangle \mapsto |w\rangle|(k + w) \bmod 2^b\rangle$ shifts the summation index $k' = (k + w) \bmod 2^b$ (`k = (k' - w) mod 2^b`) and kicks back an exact phase proportional to $w$ while leaving $|\mathrm{grad}_b\rangle$ completely unentangled and reusable across hundreds of subsequent rotations [1, 2]:

$$
\mathrm{Add}_b |w\rangle |\mathrm{grad}_b\rangle = \frac{1}{\sqrt{2^b}} \sum_{k'=0}^{2^b - 1} \exp\!\left(-\frac{2\pi i (k' - w)}{2^b}\right) |w\rangle |k'\rangle = \exp\!\left(\frac{2\pi i w}{2^b}\right) |w\rangle |\mathrm{grad}_b\rangle
$$

Each unconditional $b$-bit modular phase rotation therefore costs $b - 1$ Toffolis (`Add`), and a symmetric bipolar controlled add-or-subtract ($\pm w$, `ControlledAddOrSubtract`, see [gidney-temporary-and-mbuc-and-bipolar-adders](./gidney-temporary-and-mbuc-and-bipolar-adders.md)) likewise costs $b - 1$ Toffolis. By contrast, a standard singly controlled addition ($0$ versus $+w$, `CAdd`, as in singly controlled Givens orbital rotations [3]) costs $2b - 1$ Toffolis with zero continuous $R_z$ synthesis. Recursively splitting an $n$-qubit register into halves $(a, c)$ and adding the product $a_{\text{rev}} \cdot c$ via `PlusEqualProduct` into $|\mathrm{grad}_n\rangle$ likewise synthesizes the full $n$-qubit `QFTPhaseGradient` in $O(n^2)$ Toffolis without $O(n^2)$ tiny-angle rotations [7].

### Hamming-Weight Phasing and Affine Rotation Coalescing

Whenever $m$ wires require the identical phase angle $\theta$ ($\prod_{j=1}^m \exp(i \theta z_j)$ for $z_j \in \{0, 1\}$), summing the bits into their $\lfloor \log_2 m \rfloor + 1$-bit binary Hamming weight $W = \sum_{j=1}^m z_j = \sum_{r=0}^{\lfloor \log_2 m \rfloor} w_r 2^r$ via a tree of $m - \mathrm{popcount}(m)$ full-adder temporary ANDs (`HammingWeightPhasing` in Qualtran [1, 7]) replaces $m$ costly continuous rotations with only $\lfloor \log_2 m \rfloor + 1$ rotations $R_z(2^r \theta)$ (and uncomputes the tree for zero $T$ gates via MBUC). Similarly, in single-accumulator function phasing, merging all shifted polynomial terms into one final fixed-point register before emitting $R_z$ gates caps total continuous rotations at the accumulator bit-width $W_{\text{acc}}$ instead of paying $2\times$ to $3\times$ rotations across unmerged limbs.

### Dyadic Piecewise Minimax Approximation, Parked Exponents, and Margin LP

To approximate smooth singular functions such as $f(x) = \beta / \sqrt{x}$ over a wide integer domain $x \in [1, X_{\max}]$ ($N$ bits) within relative tolerance $\mathrm{tol}(x)$ [5, 6]:

1. Normalize $x$ into leading-one mantissa form $x = 2^e (2^{N-1} + m)$ by shifting $x \ll s$ ($s = N - 1 - e$). Because shifting left by $s$ deterministically vacates $s$ trailing zero wires at the bottom of the register, encoding the shift exponent inside those vacated wires plus 1 flag wire (`parked-exponent normalization`) holds both $e$ and full mantissa precision in $N + 1$ qubits instead of $N + \lceil \log_2 N \rceil$ qubits.
2. Partition $[1, 2)$ (coupled with $e \bmod 2$ for half-integer powers $2^{-e/2}$) into $2^k$ dyadic segments and fit degree-$d$ minimax (Remez) polynomials on each segment rather than Taylor series, cutting maximum error by $2^{d}$ to $4^{d}$ over Taylor truncation [6]. Beware Landauer's reversible bijectivity rule: an in-place map $|v, \delta\rangle \mapsto |v, Y(v, \delta)\rangle$ is reversible only when $Y(v, \cdot)$ is injective ($|\Delta Y| \ge 1$ per unit step of $\delta$); truncating $Y$ below $\delta$'s step resolution collapses fibers many-to-one and forces mid-swap width above $N + W_{\text{out}}$.
3. Under mixed-fallback rotation synthesis [4] where $n_{\text{rot}}$ non-Clifford angles share a leftover phase tolerance margin $\mu$ measured in turns ($2\pi \mu$ radians, giving per-rotation operator-norm error $\epsilon = \pi \mu / n_{\text{rot}}$ so $2 n_{\text{rot}} \epsilon = 2\pi \mu$) at total cost $T_{\text{rot}} = n_{\text{rot}} (0.56 \log_2(n_{\text{rot}} / (\pi \mu)) + 5.3)$ $T$ gates, tuning the $n_{\text{rot}}$ final dial angles $\theta_j$ via linear programming to maximize $\mu$ widens a razor-thin $10^{-11}$-turn slack to $10^{-8}$ turns, shaving $5.58$ $T$ gates off every rotation simultaneously.

## Method and Implementation

Upstream coordinates in Google Qualtran (covering `PhaseGradientUnitary`, `QFTPhaseGradient`, Hamming-weight phasing, and piecewise inverse-square-root evaluation) are indexed in [code_refs.md](./catalytic-phase-gradients-and-piecewise-polynomial-phasing/code_refs.md). The companion directory packages the statevector phase-gradient catalysis verifier, Hamming-weight coalescing cost optimizer, IRLS minimax polynomial fitter, and mixed-fallback rotation margin solver in [phase_gradient_poly.py](./catalytic-phase-gradients-and-piecewise-polynomial-phasing/phase_gradient_poly.py) alongside its sub-second falsification probe in [verify_probe.py](./catalytic-phase-gradients-and-piecewise-polynomial-phasing/verify_probe.py):

```python
from __future__ import annotations

import math

import numpy as np


def prepare_phase_gradient_state(bitsize: int) -> np.ndarray:
    """Return exact 2^b catalytic state 2^(-b/2) * sum_k exp(-2*pi*i * k / 2^b) |k>."""
    dim = 1 << bitsize
    ks = np.arange(dim, dtype=np.float64)
    return np.exp(-2.0j * np.pi * ks / float(dim)) / np.sqrt(float(dim))


def apply_modular_add_into_gradient(
    input_state: np.ndarray,
    grad_state: np.ndarray,
    bitsize: int,
) -> np.ndarray:
    """Apply |w>|k> -> |w>|(k + w) mod 2^b> on joint 2^(2b) statevector."""
    dim = 1 << bitsize
    joint = np.outer(input_state, grad_state)
    out = np.zeros_like(joint)
    for w in range(dim):
        out[w, (np.arange(dim) + w) % dim] = joint[w, :]
    return out


def hamming_weight_phasing_cost(
    num_equal_rotations: int,
    t_per_rotation: float,
) -> tuple[float, float]:
    """Return `(direct_t_cost, coalesced_t_cost)` for `m` equal-angle R_z(theta) gates."""
    m = int(num_equal_rotations)
    direct = m * t_per_rotation
    num_adders = m - m.bit_count()
    coalesced_rots = m.bit_length()
    coalesced = 4.0 * num_adders + coalesced_rots * t_per_rotation
    return direct, coalesced
```

Run the standalone falsification probe to confirm exact catalytic unentangled phase kickback ($< 10^{-14}$ error), Hamming-weight $T$-count savings across $m = 7 \dots 31$ equal rotations, $\approx 4\times$ Chebyshev minimax accuracy gain over midpoint Taylor truncation on $1/\sqrt{x}$ ($2^d$ at degree $d = 2$), rotation $T$-cost savings from margin widening, and the non-injective truncated-mantissa fiber-collapse counterexample:

```bash
python3 -B knowledge/quantum/fault-tolerant-arithmetic/catalytic-phase-gradients-and-piecewise-polynomial-phasing/verify_probe.py
```

## Experimental Setup

Gidney [1] and Sanders et al. [2] analyzed catalytic phase-gradient addition and Hamming-weight phasing implemented in Qualtran (`Qualtran@f559b12a` [7]); Kliuchnikov et al. [4] established the $0.56 \log_2(1/\epsilon) + 5.3$ mixed-fallback single-qubit rotation bound; and Haner, Roetteler, and Svore [6] plus Rubin et al. [5] benchmarked piecewise polynomial approximation of $1/\sqrt{x}$. Our probe verifies exact $2^{2b}$ statevector catalysis for $b = 5$, compares piecewise minimax against Taylor expansion on $1/\sqrt{x}$ over $[1, 2)$, quantifies mixed-fallback $T$-count drops under margin maximization, and checks mantissa fiber collisions under coarse truncation.

## Results and Boundaries

Selecting the rotation synthesis regime that matches rotation multiplicity $M$ and leftover tolerance slack $\mu$ cuts non-Clifford rotation cost by 2x to 8x:

| Synthesis Regime ($\epsilon \approx 10^{-8}$) | Direct Per-Gate $R_z$ Synthesis | Catalytic / Coalesced / Margin-LP Synthesis | Verified Gain & Crossover Boundary |
| --- | --- | --- | --- |
| 75 forward+reverse 7-bit Givens rotations [3] | $150 \times 7$ controlled $R_z$ ($\sim 31\,500$ $T$ gates) | 1 catalytic $|\mathrm{grad}_7\rangle$ + $150 \times 13$ Toffolis ($7\,800$ $T$ gates) | $-75\%$ $T$ gates, $+7$ reusable gradient qubits |
| $m = 15$ equal-angle $R_z(\theta)$ gates ($28$ $T$/rot) [1] | $15 \times 28 = 420$ $T$ gates | $11$ temp-ANDs ($44$ $T$ gates) + $4$ rots ($112$ $T$ gates) = $156$ $T$ gates | $-62.9\%$ $T$ gates; break-even at $m \ge 3$ once $T_{\text{rot}} > 8$ |
| Degree-2 $1/\sqrt{x}$ on 32 segments over $[1, 2)$ [5, 6] | Midpoint Taylor expansion | Equioscillating minimax fit | $3.8\times \dots 4.0\times$ tighter $L_\infty$ error ($2^d$) at identical table size |
| $n_{\text{rot}} = 32$ rotations ($\mu: 10^{-11} \to 10^{-8}$ turns) [4] | $32 \times 27.64 = 884.4$ $T$ gates | Margin-widened $32 \times 22.06 = 705.8$ $T$ gates | Saves $178.6$ $T$ gates ($-20.2\%$) at zero added qubits |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: deploy a $b$-qubit catalytic $|\mathrm{grad}_b\rangle$ register whenever $M \ge 8$ multi-bit rotations execute sequentially; use Hamming-weight coalescing whenever $m \ge 3$ wires share identical angle $\theta$ and single-rotation synthesis exceeds $8$ $T$ gates; keep a single merged accumulator for one-shot diagonal phase oracles.
- Tier 2 precision-versus-margin balance: do not spend extra arithmetic Toffolis pushing polynomial error 100x below $\mathrm{tol}(x)$, nor leave polynomial error at $0.999\,\mathrm{tol}(x)$; aim for polynomial error around $0.50\,\mathrm{tol}(x)$ to $0.75\,\mathrm{tol}(x)$ so rotation synthesis enjoys $0.25\,\mathrm{tol}(x)$ slack without logarithmic $\log_2(1/\mu)$ explosion [4].
- Tier 3 wraparound and injectivity guards: modular addition into $|\mathrm{grad}_b\rangle$ wraps modulo $2^b$ cleanly because $\exp(2\pi i (k + w) / 2^b)$ is periodic with period $2^b$, requiring zero extra carry-out bits, and $|\partial Y / \partial \delta| \ge 1$ must hold across all inputs before attempting in-place mantissa overwrites.

## Pitfalls and Troubleshooting

### Uncomputing or Corrupting a Catalytic Phase-Gradient Register

Applying a non-permutation gate, measurement, or bit-width mismatch that entangles $|\mathrm{grad}_b\rangle$ with garbage carry bits ruins its shift-eigenstate property and corrupts every subsequent rotation in the circuit. Always add into $|\mathrm{grad}_b\rangle$ strictly modulo $2^b$ (dropping the top carry out of bit $b - 1$) and uncompute all internal adder carries back to $|0\rangle$ before reusing $|\mathrm{grad}_b\rangle$ [1, 7].

### Splitting Function Approximations Into Unmerged Limb Rotations

Emitting separate $R_z$ fans directly on high, middle, and low carry-free polynomial limbs without summing them into a single accumulator doubles active rotation count $n_{\text{rot}}$ from $\sim 24$ to $\sim 48$, halving per-rotation $\epsilon$ and inflating total rotation $T$-cost by $> 45\%$. Coalesce limbs into one narrow accumulator before emitting diagonal phases.

### Fitting Continuous Polynomials Without Accounting for Integer Shift Truncation

Rounding floating-point Remez coefficients independently and truncating intermediate partial products introduces biased systematic drift that exceeds $\mathrm{tol}(x)$ at segment boundaries. Fit final integer intercepts and dial angles directly against the exact integer bit-shifted pipeline via minimax linear programming over the discrete input grid.

## Related Work

Gidney [1] formalized catalytic phase-gradient addition and Hamming-weight phasing; Haner, Roetteler, and Svore [6] designed parallel piecewise polynomial function evaluators; Lee et al. [3] applied phase-gradient Givens rotations to Tensor Hypercontraction chemistry; and Kliuchnikov et al. [4] established mixed-fallback diagonal rotation synthesis bounds.

Within `knowledge/quantum/`, evaluate piecewise polynomial Horner stages with $(w - 1)$-Toffoli bipolar adders from [gidney-temporary-and-mbuc-and-bipolar-adders](./gidney-temporary-and-mbuc-and-bipolar-adders.md), load and uncompute piecewise minimax coefficient tables via [qrom-select-swap-and-measurement-unlookup](./qrom-select-swap-and-measurement-unlookup.md), and fold commuting Clifford+$R_z$ gates via [zx-phase-teleportation-t-reduction](../zx-calculus/zx-phase-teleportation-t-reduction.md).

## References

- [1] Craig Gidney, "Halving the cost of quantum addition," Quantum 2, 74 (2018), catalytic phase-gradient addition and weight-sum rotation coalescing. [arXiv:1709.06648](https://arxiv.org/abs/1709.06648)
- [2] Yuval R. Sanders, Dominic W. Berry, Pedro C. S. Costa, Louis W. Tessler, Nathan Wiebe, Craig Gidney, Hartmut Neven, and Ryan Babbush, "Compilation of Fault-Tolerant Quantum Heuristics for Combinatorial Optimization," PRX Quantum 1, 020312 (2020), Appendix A addition into phase-gradient registers. [arXiv:2007.07391](https://arxiv.org/abs/2007.07391)
- [3] Joonho Lee, Dominic W. Berry, Craig Gidney, William J. Huggins, Jarrod R. McClean, Nathan Wiebe, and Ryan Babbush, "Even More Efficient Quantum Computations of Chemistry Through Tensor Hypercontraction," PRX Quantum 2, 030305 (2021), phase-gradient Givens rotation synthesis $(2\beta - 1)$ Toffolis. [arXiv:2011.03494](https://arxiv.org/abs/2011.03494)
- [4] Vadym Kliuchnikov, Kristin Lauter, Romy Minko, Adam Paetznick, and Christophe Petit, "Shorter quantum circuits via single-qubit gate approximation," Quantum 7, 1208 (2023), mixed diagonal-fallback rotation cost $0.56 \log_2(1/\epsilon) + 5.3$ $T$. [arXiv:2203.10064](https://arxiv.org/abs/2203.10064)
- [5] Nicholas C. Rubin, Dominic W. Berry, Alina Kononov, Fionn D. Malone, Tanuj Khattar, Alec White, Joonho Lee, Hartmut Neven, Ryan Babbush, and Andrew D. Baczewski, "Quantum computation of stopping power for inertial fusion target design," PNAS Vol. 121, No. 23 (2024), inverse-square-root Coulomb phasing and piecewise polynomial approximations. [arXiv:2308.12352](https://arxiv.org/abs/2308.12352)
- [6] Thomas Haner, Martin Roetteler, and Krysta M. Svore, "Optimizing Quantum Circuits for Arithmetic" (2018), piecewise polynomial approximation and Remez coefficient tables. [arXiv:1805.12445](https://arxiv.org/abs/1805.12445)
- [7] Google Qualtran Phase-Gradient, QFT-Gradient, Hamming-Weight Phasing, and Piecewise Inverse-Sqrt Bloqs. [quantumlib/Qualtran@f559b12a (phase_gradient.py)](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/rotations/phase_gradient.py); [hamming_weight_phasing.py](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/rotations/hamming_weight_phasing.py); [qft_phase_gradient.py](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/qft/qft_phase_gradient.py); [inverse_sqrt.py](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/chemistry/trotter/grid_ham/inverse_sqrt.py)
