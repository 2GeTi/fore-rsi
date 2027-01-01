<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Temporary Logical-AND Measurement Uncomputation, Bipolar Controlled Adders, and Spooky-Pebble Bounds Cut Arithmetic T-Count

Replacing symmetric 7-$T$ unitary Toffoli pairs with Craig Gidney's temporary logical-AND (4 $T$ gates forward plus 0 $T$ gates via $X$-basis measurement and classically conditioned `CZ` fixup) halves ripple-carry addition to $n - 1$ Toffolis ($4n - 4$ $T$ gates), while target-`CX` conjugation turns controlled add-or-subtract into a single $(n - 1)$-Toffoli uncontrolled adder. Under spacetime objectives $Q^\alpha \cdot C_{\text{gate}}$, zero-Toffoli measurement uncomputation applies strictly to out-of-place wires whose parent inputs remain unmutated, whereas overwritten in-place accumulators obey a spooky-pebble carry-restoration floor that inflates reverse gate cost when ancilla pebbles starve.

## Background and Motivation

Fault-tolerant integer, modular, and fixed-point arithmetic pipelines spend 60% to 90% of their non-Clifford gate budget propagating and uncomputing ripple carries across additions, controlled partial-product accumulations, and polynomial Horner evaluations [1, 3, 4]. Naive reversible designs hit three compounding walls:

- Symmetric unitary Toffoli carry ladders: Cuccaro's in-place ripple-carry adder uses $2n - 1$ unitary Toffolis ($14n - 7$ $T$ gates) because every forward carry computation is mirrored by a non-Clifford reverse Toffoli uncomputation.
- Double-cost controlled products and squaring: controlling an $n$-bit ripple-carry adder bit by bit requires $2n - 1$ Toffolis per partial product (`CAdd` in Qualtran [7]), doubling schoolbook multiplication and Horner evaluation cost, while evaluating degree-2 terms $c_0 + c_1 t + c_2 t^2$ via an explicit squaring circuit adds $O(w^2)$ extra Toffolis and intermediate wires.
- Blind MBUC on overwritten in-place registers: applying $X$-basis measurement and reset directly to an in-place sum register $|(a + b) \bmod 2^n\rangle$ destroys the overwritten input $b$ rather than uncomputing carries, while squeezing in-place reverse carry uncomputation into 2 or 3 scratch ancillae triggers recursive spooky-pebble recomputation [5] that inflates reverse gate counts from $\Theta(L)$ to $\Theta(L^{3/2})$ or $\Theta(L^2)$.

Combining temporary logical-AND measurement-based uncomputation (`MBUC`) [1], two's-complement target conjugation for $(n - 1)$-Toffoli bipolar controlled add-subtract [2, 3], windowed table-lookup arithmetic [4], and explicit out-of-place versus spooky-pebble spacetime crossovers [5] removes all three bottlenecks.

## Applicability

Deploy temporary-AND adders, target-conjugated bipolar controlled add-subtract scans, windowed table lookups, and spooky-pebble dynamic programming across fault-tolerant integer, modular, and fixed-point circuits where Clifford operations and mid-circuit Pauli measurements carry negligible non-Clifford cost:

```text
Uncontrolled n-bit Add         --> (n - 1) forward 4-T temporary ANDs + (n - 1) 0-T X-meas + cond-CZ
Controlled b +/- a             --> ctrl-CX invert b -> uncontrolled (n - 1)-Toffoli Add -> ctrl-CX invert b
Degree-2 polynomial evaluation --> Two nested bipolar (+/-1) Horner scans (0 squaring circuits)
Reverse cleanup under Q^a * C  --> Out-of-place (inputs live): 0-T MBUC | In-place (overwritten): Bellman-DP pebbles
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: temporary logical-AND state preparation with $X$-basis measurement plus conditioned `CZ` phase correction [1], two's-complement identity $\neg(\neg b + a) \equiv b - a \pmod{2^n}$ [2, 3], centered bipolar $\sigma_i = 2 t_i - 1 \in \{-1, +1\}$ quadratic cross-term synthesis without squaring, and out-of-place versus in-place information conservation [5] hold across all fault-tolerant Clifford+$T$ and Toffoli-counted architectures.
- Tier 2 recalibrated parameters: calibrate the Gidney window width $w \approx \frac{1}{2}\log_2 N_{\text{ops}}$ on modular multiplication chains [4], the spooky-pebble ancilla allocation $C \in [2, n - 1]$ per stage [5], and the spacetime wire-retention threshold $\Delta C_{\text{saved}} / C_{\text{total}} > (1 + \Delta Q / Q)^\alpha - 1$ using a sub-15-second gate-and-width probe.
- Tier 3 target-runtime constraints: verify that the target simulator or surface-code runtime supports mid-circuit $X$-basis measurement (`H` followed by computational measurement-reset) and classical feed-forward `CZ` gates; when mid-circuit measurement is disallowed on coherent hardware, temporary ANDs fall back to unitary 4-$T$ relative-phase Toffolis paired with 4-$T$ uncomputation.

## Principles and Analysis

Separate reversible arithmetic wires into two physical classes determined by information conservation. An out-of-place wire $|c\rangle = |x \wedge y\rangle$ initialized from $|0\rangle$ whose parent inputs $x$ and $y$ remain untouched holds purely redundant classical correlation and collapses cleanly to $|0\rangle$ under $X$-basis measurement at zero non-Clifford cost. An in-place target register $|b' = (b + a) \bmod 2^n\rangle$ overwrites $b$; restoring intermediate carries during an inverse pass without holding $n - 1$ live carry ancillae requires scheduling compute and measurement steps through Kornerup et al.'s spooky pebble game [5].

### Temporary Logical-AND and $(n - 1)$-Toffoli Ripple-Carry Addition

Computing $|x, y, 0\rangle \mapsto |x, y, x \wedge y\rangle$ on a clean ancilla requires only 4 $T$ gates (1 `And` bloq in Qualtran [7], saving 3 $T$ gates over a 7-$T$ general Toffoli by exploiting the known $|0\rangle$ target input [1, 6]). To uncompute $|x, y, x \wedge y\rangle \mapsto |x, y\rangle$ once downstream consumers finish reading the AND wire, apply a Hadamard gate to the AND wire and measure it in the computational basis to obtain outcome $m \in \{0, 1\}$:

$$
(I \otimes I \otimes H)\sum_{x, y} \psi_{x, y} |x, y, x \wedge y\rangle = \frac{1}{\sqrt{2}}\sum_{m \in \{0, 1\}} |m\rangle \otimes \sum_{x, y} (-1)^{m (x \wedge y)} \psi_{x, y} |x, y\rangle
$$

When $m = 0$, the sign $(-1)^0 = +1$ is already exact; when $m = 1$, the unwanted phase $(-1)^{x \wedge y}$ equals $\mathrm{CZ}(x, y)|x, y\rangle$, so executing a single classically conditioned $\mathrm{CZ}(x, y)$ on $m = 1$ cancels the phase kickback deterministically at zero $T$-gate cost [1]. Gidney's $n$-bit ripple-carry `Add` chains $n - 1$ temporary ANDs forward via $c_{i+1} = c_i \oplus ((a_i \oplus c_i) \wedge (b_i \oplus c_i))$ using $n - 1$ clean carry ancillae, writes sum bits with pure CNOT gates, and uncomputes all $n - 1$ carries in reverse via $X$-basis measurement + conditioned `CZ` for $n - 1$ total Toffolis ($4n - 4$ $T$ gates) [1, 7].

### Target-Conjugated Bipolar Controlled Add-Subtract and Windowed Lookup Crossovers

For a control bit $s \in \{0, 1\}$ ($s = 0$ for $+a$, $s = 1$ for $-a$) and $n$-bit two's-complement integers, bitwise negation satisfies $\neg b = 2^n - 1 - b$, so conjugating target $b$ by CNOT fans controlled on $s$ around an uncontrolled $n$-bit Gidney `Add` realizes `ControlledAddOrSubtract` [2, 3, 7]:

$$
\neg(\neg b + a) \equiv (2^n - 1) - ((2^n - 1 - b) + a) \equiv b - a \pmod{2^n}
$$

Because the interior adder is uncontrolled, each controlled $\pm a$ step costs $n - 1$ Toffolis instead of $2n - 1$ Toffolis (a 2x reduction). Encoding an $m$-bit unsigned coordinate $t = \sum_{i=0}^{m-1} t_i 2^i$ in centered bipolar signs $\sigma_i = 2 t_i - 1 \in \{-1, +1\}$ via $2t - (2^m - 1) = \sum_{i=0}^{m-1} \sigma_i 2^i$ turns every partial product $\sigma_i \cdot a$ into a single $(n - 1)$-Toffoli bipolar add-subtract [3]. Moreover, because $\sigma_i^2 = 1$ identically for $\sigma_i \in \{-1, +1\}$, expanding $(2t - (2^m - 1))^2 = \sum_i 4^i + 2\sum_{j=0}^{m-1} \sigma_j 2^j P_j$ with running prefix $P_j = \sum_{i < j} \sigma_i 2^i$ absorbs diagonal squares into a classical constant and evaluates degree-2 polynomials in $O(m)$ bipolar add-subtracts (maintaining `inner = c1 + 2 c2 P_j` incrementally and uncomputing it in reverse) with zero squaring circuits.

When multiplying or exponentiating by fixed classical moduli (such as Montgomery modular multiplication [4, 7]), slicing the multiplier into $w$-bit windows replaces $w$ separate $(n - 1)$-Toffoli controlled additions with one $2^w$-entry QROM lookup + measurement unlookup ($\approx 2^w + 2^{(w+1)/2}$ Toffolis) plus one $(n - 1)$-Toffoli addition, minimizing total Toffolis near $w^* \approx \lfloor \log_2 n \rfloor$ [4].

### Spooky-Pebble Carry Bounds Versus Out-of-Place Spacetime Break-Even

When an in-place adder overwrites $b \leftarrow (b + a) \bmod 2^n$ and deallocates its $L = n - 1$ carry wires before a later stage runs $b \leftarrow (b - a) \bmod 2^n$ under a tight cap of $C < L$ free scratch wires, $X$-basis measurement of intermediate carries leaves uncompensated Pauli-$Z$ "ghosts" $(-1)^{m_i c_i}$ that cannot be cleared by 2-qubit `CZ` gates once earlier carries have already been measured away [5]. Computing and unghosting a length-$L$ carry line with $C$ pebbles obeys Kornerup et al.'s exact Bellman dynamic-programming recurrence $T_{\text{spooky}}(L, C)$ [5]:

$$
T_{\text{spooky}}(0, C) = 0, \qquad T_{\text{spooky}}(1, C) = 1, \qquad T_{\text{spooky}}(L > 1, 1) = \infty
$$

$$
T_{\text{spooky}}(L, C) = \min_{1 \le k < L} \Big( k + T_{\text{spooky}}(L - k, C - 1) + T_{\text{spooky}}(k - 1, C) \Big) \qquad (2 \le C < L)
$$

At $C \ge L$, $T_{\text{spooky}}(L, C) = L$ matches standard 1x Gidney addition ($n - 1$ carries for an $n$-bit adder); at $C = 3$, $T_{\text{spooky}}(L, 3) = \Theta(L^{3/2})$; at $C = 2$, only $k = L - 1$ is finite and $T_{\text{spooky}}(L, 2) = \lfloor (L + 1)^2 / 4 \rfloor = \Theta(L^2)$ (in general $\Theta(L^{C / (C - 1)})$); and at $C = 1$, no progress beyond $L = 1$ is possible ($T_{\text{spooky}}(L, 1) = \infty$) because pebbling carry $i + 1$ requires carry $i$ to stay pebbled simultaneously. Under composite spacetime cost $\mathcal{C} = Q^\alpha C_{\text{gate}}$, retaining $\Delta Q$ out-of-place wires across a phase boundary to unlock zero-Toffoli MBUC strictly improves $\mathcal{C}$ whenever the saved reverse gates satisfy:

$$
\frac{\Delta C_{\text{saved}}}{C_{\text{gate}}} > 1 - \left(\frac{Q}{Q + \Delta Q}\right)^\alpha \approx \alpha \frac{\Delta Q}{Q}
$$

## Method and Implementation

Upstream coordinates in Google Qualtran (covering `And`, `ControlledAddOrSubtract`, ripple-carry adders, and windowed modular exponentiation) are indexed in [code_refs.md](./gidney-temporary-and-mbuc-and-bipolar-adders/code_refs.md). The companion directory packages the quantum statevector MBUC simulator, $(n - 1)$-Toffoli target-conjugated bipolar controlled add-subtract engine, squaring-free degree-2 bipolar Horner evaluator, and exact spooky-pebble Bellman-DP solver in [adder_mbuc_pebble.py](./gidney-temporary-and-mbuc-and-bipolar-adders/adder_mbuc_pebble.py) alongside its sub-second falsification probe in [verify_probe.py](./gidney-temporary-and-mbuc-and-bipolar-adders/verify_probe.py):

```python
from __future__ import annotations

from functools import cache
import math


def target_conjugated_ctrl_add_sub(
    ctrl_subtract: int,
    operand_a: int,
    target_b: int,
    width: int,
) -> tuple[int, int]:
    """Execute |s, a, b> -> |s, a, (b +/- a) mod 2^width> in (width - 1) Toffolis.

    Returns `(updated_b, toffoli_count)` using ctrl-CX bitwise negation around uncontrolled Add.
    """
    mask = (1 << width) - 1
    b_conj = (target_b ^ mask) if ctrl_subtract else (target_b & mask)
    summed = (b_conj + (operand_a & mask)) & mask
    b_out = (summed ^ mask) if ctrl_subtract else summed
    return b_out, max(0, width - 1)


@cache
def spooky_pebble_carry_toffolis(num_carries: int, pebbles: int) -> int | float:
    """Exact minimum pebble steps to compute and unghost `num_carries` with `pebbles` pebbles."""
    if num_carries <= 0:
        return 0
    if pebbles <= 0:
        raise ValueError("At least 1 pebble is required.")
    if num_carries == 1:
        return 1
    if pebbles == 1:
        return math.inf
    if pebbles >= num_carries:
        return num_carries
    return min(
        split
        + spooky_pebble_carry_toffolis(num_carries - split, pebbles - 1)
        + spooky_pebble_carry_toffolis(split - 1, pebbles)
        for split in range(1, num_carries)
    )
```

Run the standalone falsification probe to verify exact statevector parity across $m \in \{0, 1\}$ $X$-measurement branches of temporary-AND uncomputation, 2x Toffoli reduction on bipolar controlled add-subtract and squaring-free quadratic Horner scans, spooky-pebble carry inflation under $C \in \{1, 2, 3\}$, and corrupted restoration when MBUC is misapplied to an in-place sum:

```bash
python3 -B knowledge/quantum/fault-tolerant-arithmetic/gidney-temporary-and-mbuc-and-bipolar-adders/verify_probe.py
```

## Experimental Setup

Gidney [1, 4] and Sanders et al. [2] derived temporary-AND ripple-carry adders, target-conjugated controlled add-subtract blocks, and windowed lookup arithmetic implemented in Qualtran (`Qualtran@f559b12a` [7]); Litinski [3] analyzed bipolar controlled add-subtract multipliers; and Kornerup et al. [5] formalized the spooky pebble game for narrow-ancilla measurement uncomputation. Our verification probe simulates exact complex statevectors for 3-qubit temporary-AND + $X$-basis MBUC branches, exhaustively verifies 8-bit target-conjugated bipolar add-subtract across all $256 \times 256$ input pairs, checks $O(m)$ incremental-prefix quadratic evaluation with full `inner` register uncomputation and exact Toffoli counts, and verifies exact Kornerup et al. spooky-pebble costs ($L = 19, 20$) alongside $\Theta(L^2)$ ($C = 2$) and $\Theta(L^{3/2})$ ($C = 3$) scaling across $L = 100 \to 200$.

## Results and Boundaries

Pairing temporary-AND measurement uncomputation with target-conjugated bipolar arithmetic and pebble-aware wire budgeting cuts arithmetic non-Clifford volume by 2x to 3.5x while exposing sharp width-starvation cliffs:

| Arithmetic Primitive ($n = 20$ bits) | Cuccaro Unitary Baseline | Temporary-AND / Bipolar MBUC | Net Non-Clifford Change & Boundary |
| --- | --- | --- | --- |
| Uncontrolled in-place `Add(a, b)` [1, 7] | $39$ Toffolis ($273$ $T$ gates) | $19$ Toffolis ($76$ $T$ gates) | $-51.3\%$ Toffolis ($-72.2\%$ $T$ gates), uses $19$ clean carries |
| `OutOfPlaceAdder` + reverse cleanup [1, 7] | $39$ Toffolis ($273$ $T$ gates) | $19$ fwd + $0$ rev = $19$ Toffolis | $0$-Toffoli reverse when both $a, b$ stay untouched |
| `ControlledAddOrSubtract(ctrl, a, b)` [2, 3, 7] | $39$ Toffolis (`CAdd`) | $19$ Toffolis (target-`CX` + `Add`) | $-51.3\%$ Toffolis, $0$ extra ancillae over `Add` |
| In-place reverse carry uncompute ($L = 19$ carries) [5] | $19$ Toffolis ($C = 19$ pebbles) | $40$ ($C = 4$), $50$ ($C = 3$), $100$ ($C = 2$), $\infty$ ($C = 1$) | $+163\%$ ($C=3$) to $+426\%$ ($C=2$) inflation; $C = 1$ unreachable |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: apply zero-Toffoli `HMR + CZ` measurement uncomputation strictly to out-of-place ANDs whose parent wires remain unmutated; never measure an overwritten in-place sum register directly, and prefer target-conjugated bipolar `ControlledAddOrSubtract` over bit-controlled `CAdd` whenever both $+a$ and $-a$ signs can be centered around an offset.
- Tier 2 spacetime pebble calibration: before squeezing circuit width $Q \to Q - \Delta Q$ on an in-place arithmetic stage, check `spooky_pebble_carry_toffolis(L, C - delta_q)`; reject width reductions whose reverse carry inflation exceeds $\alpha (\Delta Q / Q) C_{\text{gate}}$.
- Tier 3 mixed-width signed-addition guard: Qualtran's `Add(a_dtype, b_dtype)` zero-extends narrower operand $a$ rather than sign-extending it [7]; explicitly sign-extend signed narrow operands (`CX` fan from `a[-1]`) before target-conjugated addition.

## Pitfalls and Troubleshooting

### Measuring an In-Place Sum Register in the $X$ Basis

Applying $H$ and computational measurement to $|b' = (b + a) \bmod 2^n\rangle$ projects the input superposition onto a single outcome and destroys $b$ irreversibly instead of returning $|a\rangle|b\rangle$. Restrict direct $X$-basis measurement uncomputation to out-of-place wires $|w\rangle = |f(u)\rangle$ initialized from $|0\rangle$ whose entire dependency cone $u$ remains live and unmutated until the conditioned phase fixup executes.

### Starving Carry Pebbles Down to $C \le 2$ to Shave One Qubit

Squeezing peak width by 1 to 2 qubits on a multi-stage in-place division or accumulator loop frequently starves available carry ancillae from $C = 5$ down to $C = 1$ or $C = 2$, forcing spooky-pebble carry schedules [5] to recompute prefix carries two to three times and inflating gate cost far past the $\alpha \Delta Q / Q$ spacetime break-even slope.

### Omitting Classical Sign Offset After Bipolar $\sigma_i \in \{-1, +1\}$ Recoding

Because $\sum_{i=0}^{m-1} (2 t_i - 1) 2^i = 2 t - (2^m - 1)$, replacing unsigned bit-controlled additions $\sum_i t_i 2^i a$ with bipolar $\pm 1$ controlled add-subtracts scales the result by 2 and subtracts $(2^m - 1) a$. Pre-halve slope tables offline (or shift output binary point by 1 bit) and fold the bias $(2^m - 1) a$ into the segment's constant intercept so zero extra quantum gates are spent correcting the offset.

## Related Work

Gidney [1, 4] introduced temporary logical-AND carry ladders and windowed lookup modular multipliers; Sanders et al. [2] and Litinski [3] formalized target-conjugated controlled add-subtract arithmetic; and Kornerup et al. [5] proved exact spooky-pebble optimality bounds for measurement-assisted carry uncomputation.

Within `knowledge/quantum/`, feed bipolar Horner accumulators directly into [catalytic-phase-gradients-and-piecewise-polynomial-phasing](./catalytic-phase-gradients-and-piecewise-polynomial-phasing.md), pair windowed arithmetic tables with $2\sqrt{L}$ measurement `unlookup` in [qrom-select-swap-and-measurement-unlookup](./qrom-select-swap-and-measurement-unlookup.md), and compare integer carry pebbling against characteristic-2 carry-free field arithmetic in [tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication](../finite-field-and-decoder-synthesis/tower-field-bilinear-rank-and-karatsuba-gf2m-multiplication.md) and [coherent-syndrome-decoding-and-reversible-pebbling](../finite-field-and-decoder-synthesis/coherent-syndrome-decoding-and-reversible-pebbling.md).

## References

- [1] Craig Gidney, "Halving the cost of quantum addition," Quantum 2, 74 (2018), temporary logical-AND carry unit and zero-T $X$-basis measurement uncomputation. [arXiv:1709.06648](https://arxiv.org/abs/1709.06648)
- [2] Yuval R. Sanders, Dominic W. Berry, Pedro C. S. Costa, Louis W. Tessler, Nathan Wiebe, Craig Gidney, Hartmut Neven, and Ryan Babbush, "Compilation of Fault-Tolerant Quantum Heuristics for Combinatorial Optimization," PRX Quantum 1, 020312 (2020), Section II.A.1 Algorithm 1 target-conjugated controlled add-or-subtract. [arXiv:2007.07391](https://arxiv.org/abs/2007.07391)
- [3] Daniel Litinski, "Quantum schoolbook multiplication with fewer Toffoli gates" (2024), $(w - 1)$-Toffoli bipolar controlled add-subtract multiplication. [arXiv:2410.00899](https://arxiv.org/abs/2410.00899)
- [4] Craig Gidney, "Windowed quantum arithmetic" (2019), table-lookup windowed modular addition and multiplication. [arXiv:1905.07682](https://arxiv.org/abs/1905.07682)
- [5] Niels Kornerup, Jonathan Sadun, and David Soloveichik, "Tight Bounds on the Spooky Pebble Game: Recycling Qubits with Measurements," Quantum 9, 1636 (2025), Bellman recurrence for ghost-free measurement uncomputation. [arXiv:2110.08973](https://arxiv.org/abs/2110.08973)
- [6] Ryan Babbush, Craig Gidney, Dominic W. Berry, Nathan Wiebe, Jarrod McClean, Alexandru Paler, Austin Fowler, and Hartmut Neven, "Encoding Electronic Spectra in Quantum Circuits with Linear T Complexity," Physical Review X 8, 041015 (2018), Section III.A Figure 4 4-$T$ logical AND. [arXiv:1805.03662](https://arxiv.org/abs/1805.03662)
- [7] Google Qualtran Temporary-AND, Ripple-Carry Adder, and Controlled Add-or-Subtract Bloqs (`And` and `ControlledAddOrSubtract`). [quantumlib/Qualtran@f559b12a (and_bloq.py)](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/mcmt/and_bloq.py); [addition.py](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/arithmetic/addition.py); [controlled_add_or_subtract.py](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/arithmetic/controlled_add_or_subtract.py)
