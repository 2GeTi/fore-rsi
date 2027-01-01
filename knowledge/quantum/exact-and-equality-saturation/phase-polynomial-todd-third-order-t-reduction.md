<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Phase-Polynomial Parity Factorization and Third-Order Reed-Muller Destruction Reduce T-Count Beyond Binary ZX Fusion

Every Hadamard-free `{CNOT, CZ, S, T}` subcircuit acts diagonally up to an invertible $\mathbb{F}_2$ linear basis permutation, mapping $|x\rangle \mapsto e^{i \frac{\pi}{4} f(x)} |A x\rangle$ for a $\mathbb{Z}_8$-weighted parity polynomial $f(x)$ [1, 2]. Because binary ZX gadget fusion merges only identical parity sets, applying weight-4 punctured Reed-Muller 15-term parity flips [1, 2] collapses up to 14 distinct $T$-parities down to 1 $T$-gate while re-synthesizing the residual parity map $A$ via Patel-Markov-Hayes block-LU elimination.

## Background and Motivation

In fault-tolerant surface-code compilation, magic-state distillation makes non-Clifford $T$ gates 50x to 100x costlier in spacetime volume than Clifford operations ($\mathrm{CNOT}$, $H$, and $S$). While ZX phase teleportation ([zx-phase-teleportation-t-reduction](../zx-calculus/zx-phase-teleportation-t-reduction.md)) excels at fusing conjugate $T / T^\dagger$ gates across Hadamard barriers without altering CNOTs, its `merge_phase_gadgets` rule merges two gadgets only when their parity target sets match identically ($y_1(x) = y_2(x)$).

On Galois-field arithmetic (`gf(2^m)-mult`) and wide Hadamard-free oracle partitions, trivial gate commutations cancel interior Hadamards upfront and leave dozens of $T$ gates acting on pairwise distinct linear parities $y_1(x), \dots, y_m(x) \in \mathbb{F}_2^n$. Binary fusion stalls completely on distinct parities, yet over $\mathbb{Z}_8$ the 15 non-empty linear combinations of any four independent parities satisfy an exact cubic Clifford congruence that turns 14 $T$-gates into a single $T$-gate plus free Clifford $S$, $Z$, and $\mathrm{CZ}$ corrections.

## Applicability

Use $\mathbb{Z}_8$ phase-polynomial reduction whenever compiling Hadamard-free $\{\mathrm{CNOT}, \mathrm{CZ}, R_z(k\pi/4)\}$ partitions (or post-processing the Hadamard-free slices left behind after `teleport_reduce`) on tracks where $T$-count dominates total score and CNOT re-synthesis is permitted:

```text
{CNOT, CZ, S, T} block --> (Z_8 phase polynomial f(x), F_2 output matrix A)
                       --> 15-term RM(1,4)* / TODD parity destruction + Clifford diff
                       --> GraySynth parity-network T emission + PMH/SLP residual CNOT synthesis
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: $\mathbb{Z}_8$ cubic multilinear expansion of binary XOR parities, punctured Reed-Muller $\mathcal{RM}(n - 4, n)^*$ 15-term Clifford congruences [1, 2], and symmetric 3-tensor Waring-rank reduction [1, 7] hold across all fault-tolerant Clifford+$T$ representations (PyZX, TKET `PhasePolyBox` [8], and Feynman).
- Tier 2 recalibrated parameters: cap per-slice active parity count at $m \le 350$ (after upstream `teleport_reduce` deduplication [5]) so TODD's $O(m^3 + n^3 m^2)$ kernel search finishes in seconds, and gate slice replacement on composite cost $w_T \Delta N_T > w_{\text{2q}} \Delta N_{\text{2q}}$ so zero-$T$-gain slices never suffer 20% to 150% CNOT inflation.
- Tier 3 gate-set specifics: disable phase-polynomial $T$-destruction completely on continuous-angle NISQ hardware tracks where virtual-$Z$ frame updates execute $R_z(\theta)$ at zero physical error, and emit input-basis Clifford `CZ / S / Z` residuals strictly before wire parities scramble into $A x$.

## Principles and Analysis

### Exact Phase-Polynomial Representation of `{CNOT, CZ, S, T}` Blocks

Track an $n$-bit symbolic parity vector $p_q \in \mathbb{F}_2^n$ on each wire $q \in \{0, \dots, n-1\}$, initialized to unit basis vectors $p_q = e_q$. Scanning the Hadamard-free block left-to-right updates parities and accumulates a $\mathbb{Z}_8$ parity table $w: \mathbb{F}_2^n \setminus \{0\} \to \{0, 1, \dots, 7\}$ [1, 4]:

1. $\mathrm{CNOT}(c, t)$: updates wire $t$'s parity via $p_t \leftarrow p_t \oplus p_c \pmod 2$.
2. $R_z(k \frac{\pi}{4})$ on wire $q$ (up to global phase $e^{-i k\pi/8}$, $|y\rangle \mapsto e^{i \frac{\pi}{4} k \cdot (p_q^\top x \bmod 2)} |y\rangle$): adds $w[p_q] \leftarrow (w[p_q] + k) \bmod 8$.
3. $\mathrm{CZ}(a, b)$: because $2(u \cdot v) = u + v - (u \oplus v)$ for bits $u, v \in \{0, 1\}$, $e^{i \pi u v} = e^{i \frac{\pi}{4}(2 u + 2 v + 6(u \oplus v))}$, adding $+2$ to $p_a$, $+2$ to $p_b$, and $+6$ to $p_a \oplus p_b \pmod 8$.

At the end of the block, the rows of $A = [p_0, \dots, p_{n-1}]^\top \in GL(n, \mathbb{F}_2)$ capture the exact output wire parities, every even weight $2 s$ ($s \in \{1, 2, 3\}$) is pure Clifford ($S$, $Z$, $S^\dagger$, and $\mathrm{CZ}$), and only parities $y$ with odd weight $w[y] \equiv 1 \pmod 2$ require one $T$ gate ($w \in \{1, 3, 5, 7\}$ splits into $1 \times T$ plus an even Clifford part $(w - 1) \bmod 8$).

### Cubic Multilinear Equivalence and the 15-Term Weight-4 Identity

Convert any binary parity $y \in \mathbb{F}_2^n$ with support $S = \{i : y_i = 1\}$ from $\oplus$ modulo 2 to ordinary integer arithmetic over $\mathbb{Z}_8$ using recursive identity $a \oplus b = a + b - 2 a b$. Because $2^3 = 8 \equiv 0 \pmod 8$, all degree-4 and higher monomials vanish identically modulo 8 (`MultiLinearPoly.add_parity` in PyZX [4]). Specifically, for binary variables $x_i \in \{0, 1\}$:

$$
\bigoplus_{i \in S} x_i \equiv \sum_{i \in S} x_i - 2 \sum_{\substack{i < j \\ i, j \in S}} x_i x_j + 4 \sum_{\substack{i < j < k \\ i, j, k \in S}} x_i x_j x_k \pmod 8
$$

Observe the coefficients: linear terms $x_i$ correspond to single-qubit $T/S/Z$ gates, quadratic terms $2 x_i x_j$ carry even coefficient 2 (where $\mathrm{CZ}$ contributes $4 x_i x_j$ and paired even shifts synthesize cleanly), and cubic terms $4 x_i x_j x_k$ depend only on coefficients modulo 2 (values 0 or 4, representing $\mathrm{CCZ}$ signs). Consequently, two parity sums $\sum_m c_m (y_m^\top x \bmod 2)$ and $\sum_m c'_m ({y'_m}^\top x \bmod 2)$ differ purely by synthesizable Clifford gates ($S$, $Z$, and $\mathrm{CZ}$) if and only if their multilinear expansions match identically on:

- Linear coefficients modulo 2 ($l_i \bmod 2$),
- Quadratic coefficients modulo 2 after pairing ($q_{i, j} \bmod 2$ in units of 2, meaning modulo 4), and
- Cubic coefficients modulo 2 ($c_{i, j, k} \bmod 2$, forming symmetric 3-tensors over $\mathbb{F}_2$).

Consider four linearly independent parities $v_1, v_2, v_3, v_4 \in \mathbb{F}_2^n$ and the 15 non-empty subset XORs $u_\alpha = \bigoplus_{r=1}^4 \alpha_r v_r$ ($\alpha \in \mathbb{F}_2^4 \setminus \{0\}$). By inclusion-exclusion over $\mathbb{F}_2^4$, summing $(-1)^{|\alpha|-1} (u_\alpha^\top x \bmod 2)$ cancels every linear, quadratic, and cubic multilinear term identically modulo 8 [1, 2]:

$$
\sum_{\emptyset \ne \alpha \in \mathbb{F}_2^4} (-1)^{|\alpha|-1} \left( \bigoplus_{r=1}^4 \alpha_r (v_r^\top x) \right) \equiv 0 \pmod 8
$$

Whenever a circuit currently has odd ($T$-gate) weights on $k > 7$ of those 15 parities $u_\alpha$ inside a 4-dimensional subspace $\mathrm{span}(v_1, v_2, v_3, v_4)$, subtracting the 15-term zero congruence flips all 15 odd/even parities, destroying $k$ $T$-gates and replacing them with $15 - k$ $T$-gates (for instance $14 \to 1$, $13 \to 2$, or $8 \to 7$) while recording the exact residual even linear and quadratic Clifford corrections ($S$, $Z$, and $\mathrm{CZ}$) from `MultiLinearPoly` [1, 4].

## Method and Implementation

Upstream implementations in PyZX and Quantinuum TKET (`PhaseOptimisation.cpp` [8]) are indexed in [code_refs.md](./phase-polynomial-todd-third-order-t-reduction/code_refs.md). The companion directory packages the complete $\mathbb{Z}_8$ phase-polynomial extractor, 4D punctured Reed-Muller parity destructor, and PMH residual $\mathbb{F}_2$ CNOT synthesizer in [phase_poly_todd.py](./phase-polynomial-todd-third-order-t-reduction/phase_poly_todd.py) alongside its $2^n \times 2^n$ unitary equivalence and irreducibility probe in [verify_probe.py](./phase-polynomial-todd-third-order-t-reduction/verify_probe.py). The `MultiLinearZ8` accumulator below tracks linear, quadratic, and cubic $\mathbb{Z}_8$ coefficients and emits the exact Clifford $S$, $Z$, and $\mathrm{CZ}$ residual gates once third-order parity flips cancel all cubic differences [1, 4]:

```python
from __future__ import annotations

PhaseGate = tuple[str, tuple[int, ...], int]


class MultiLinearZ8:
    """Exact Z_8 multilinear form l_i x_i + 2 q_{ij} x_i x_j + 4 c_{ijk} x_i x_j x_k."""

    __slots__ = ("cubic", "linear", "quad")

    def __init__(self) -> None:
        self.linear: dict[int, int] = {}
        self.quad: dict[tuple[int, int], int] = {}
        self.cubic: set[tuple[int, int, int]] = set()

    def add_parity(self, mask: int, weight_mod8: int) -> None:
        """Add `weight_mod8 * (bigoplus_{i in mask} x_i)` into the multilinear Z_8 spectrum."""
        w = weight_mod8 % 8
        if w == 0 or mask == 0:
            return
        bits = [idx for idx in range(mask.bit_length()) if (mask >> idx) & 1]
        for a_pos, i_q in enumerate(bits):
            self.linear[i_q] = (self.linear.get(i_q, 0) + w) % 8
            for b_pos in range(a_pos + 1, len(bits)):
                j_q = bits[b_pos]
                pair = (i_q, j_q)
                self.quad[pair] = (self.quad.get(pair, 0) - w) % 4
                if w & 1:
                    for c_pos in range(b_pos + 1, len(bits)):
                        triple = (i_q, j_q, bits[c_pos])
                        if triple in self.cubic:
                            self.cubic.remove(triple)
                        else:
                            self.cubic.add(triple)

    def to_clifford_gates(self) -> list[PhaseGate]:
        """Emit pure Clifford {ZPHASE(2/4/6), CZ} gates once all odd/cubic terms vanish."""
        if (
            self.cubic
            or any(v & 1 for v in self.linear.values())
            or any(v & 1 for v in self.quad.values())
        ):
            raise ValueError("Residual multilinear polynomial is non-Clifford.")
        gates: list[PhaseGate] = [
            ("ZPHASE", (q,), val) for q, val in sorted(self.linear.items()) if val in (2, 4, 6)
        ]
        gates.extend(("CZ", pair, 0) for pair, q_val in sorted(self.quad.items()) if q_val == 2)
        return gates
```

Run the standalone falsification probe to confirm exact unitary equivalence on the 14-distinct-parity punctured Reed-Muller codeword ($14 \to 1$ $T$-gate), a 5-qubit embedded 11-parity subspace ($11 \to 4$ $T$-gates), and the $\le 7$-parity irreducibility floor:

```bash
python3 knowledge/quantum/exact-and-equality-saturation/phase-polynomial-todd-third-order-t-reduction/verify_probe.py
```

## Experimental Setup

Heyfron and Campbell [1, 4] and Amy, Maslov, and Mosca [2, 6] evaluated phase-polynomial cubic factorization on standard ancilla-free reversible arithmetic benchmarks. Our probe verifies exact $2^n \times 2^n$ unitary equivalence on the 14-distinct-parity punctured Reed-Muller codeword ($14 \to 1$ $T$-gate, where standalone ZX phase teleportation remains stuck at 14 $T$-gates), a 5-qubit embedded 11-parity subspace ($11 \to 4$ $T$-gates), and the $\le 7$-parity irreducibility floor.

### Baseline Credibility and Conditional Premises

Two physical costs accompany TODD and Reed-Muller phase-polynomial optimization. First, unlike `teleport_reduce`, phase-polynomial compilers discard the input CNOT sequence inside each Hadamard-free slice and resynthesize parities from scratch using parity networks [3, 4] plus PMH Gaussian elimination, which frequently increases total CNOT count by 20% to 150% [5]. Second, TODD's cubic $\chi$-matrix kernel search scales as $O(m^3 + n^3 m^2)$ per removed $T$-gate on $m$ active parities across $n$ qubits (`pyzx/todd.py` [4]); it becomes slow when $m > 350$ unless `teleport_reduce` [5] first shrinks $m$ down to the irredundant core.

## Results and Boundaries

Combining ZX phase teleportation upstream with phase-polynomial cubic factorization downstream (`PyZX + TODD` [5]) strictly dominates either pass alone on fault-tolerant T-count tracks:

| Circuit Regime | Binary ZX Phase Teleportation [5] | Standalone Phase-Polynomial [1, 2] | Combined (`Teleport -> TODD`) [5] | CNOT Impact |
| --- | --- | --- | --- | --- |
| 14 distinct parities in 4D subspace (probe) | 14 $T$ (0% reduction) | 1 $T$ (-92.9%) | 1 $T$ (-92.9%) | Adds Clifford `CZ` + parity ladders |
| `gf(2^4)-mult` (Table 1 [5]) | 68 $T$ (from 112 $T$) | 56 $T$ | 52 $T$ (-53.6%) | Re-synthesizes CNOT block |
| `mod5_4` (Hadamard-interleaved [5]) | 8 $T$ (from 28 $T$) | 16 $T$ (`Tpar` [6]) | 7 $T$ (-75.0%) | Moderate CNOT increase on final step |
| $\le 7$ parities per 4D subspace | Same as input | 0 cubic reduction | Keep teleported circuit | Zero CNOT inflation when gated |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: let a track minimize $J = w_T N_T + w_{\text{2q}} (N_{\text{CNOT}} + N_{\text{CZ}})$; accept a phase-polynomial slice replacement only when $w_T \Delta N_T > w_{\text{2q}} \Delta N_{\text{2q}}$, and disable third-order $T$-destruction whenever $w_T = 0$ (continuous NISQ virtual-$Z$ rotations) or when every 4D parity subspace holds $\le 7$ odd parities.
- Tier 2 scaling and algebraic-oracle boundary: TODD optimizes a fixed unitary $\{ \mathrm{CNOT}, T \}$ block without ancillae ($O(m^3 + n^3 m^2)$ per removed $T$-gate); on classical reversible arithmetic or finite-field multiplication where clean ancillae and mid-circuit measurements are permitted, out-of-place temporary logical-AND gates (`4 T` forward, `0 T` measurement uncompute) beat ancilla-free 7-$T$ Toffoli + TODD reductions structurally.
- Tier 3 ladder resynthesis guard: order surviving odd parities through recursive `GraySynth` [3, 4] or `PhasePolyBox` [8] rather than independent uncomputing CNOT fans so overlapping parities share intermediate XOR ladders.

## Pitfalls and Troubleshooting

### Dropping Even Quadratic Terms (`CZ` Corrections) After Parity Flips

In $\mathbb{Z}_8$ multilinear arithmetic, $\sum_{\emptyset \ne \alpha \in \mathbb{F}_2^4} (u_\alpha^\top x \bmod 2)$ with all $+1$ signs (instead of alternating signs $(-1)^{|\alpha|-1}$, or flipping $T \leftrightarrow T^\dagger$) vanishes only on its cubic $4 x_i x_j x_k$ terms while leaving non-zero even linear ($2, 4, 6$ mapping to $S, Z, S^\dagger$) and quadratic ($4 x_i x_j$ mapping to $\mathrm{CZ}$) residues. Omitting `MultiLinearZ8.to_clifford_gates()` leaves $U_{\text{orig}}^\dagger U_{\text{opt}}$ corrupted by missing $\mathrm{CZ}$ signs even though the T-count matches published tables.

### Applying Input-Basis Clifford Corrections After Wire Parities Have Moved

`MultiLinearZ8` expresses $f(x)$ in terms of the slice's initial input wire variables $x_0, \dots, x_{n-1}$. Emitting `diff_poly.to_clifford_gates()` at the end of the circuit after `wire_masks` have scrambled the wires into $A x$ applies $\mathrm{CZ}$ and $S$ to the wrong parities. Either emit `to_clifford_gates()` at the very start of the slice while wire $q$ still carries $x_q$, or conjugate through $A^{-1}$.

### Feeding Unpartitioned Circuits Across Hadamard Barriers

Passing a `H` gate into a phase-polynomial accumulator invalidates $|x\rangle \mapsto e^{i\frac{\pi}{4}f(x)}|Ax\rangle$ because Hadamard creates superpositions across computational basis states. Partition circuits into maximal Hadamard-free DAG slices (`Tpar` matroid partitioning or linear barrier slicing) before invoking phase-polynomial synthesis.

### Reopening GraySynth Parity-Network Ordering to Cut Ladder CNOTs

Synthesizing each odd parity $y \in \mathbb{F}_2^n$ independently with an uncomputing CNOT fan (`2 * (popcount(y) - 1)` CNOTs per $T$-gate) wastes CNOTs across overlapping parities. When CNOT overhead matters alongside T-count, replace independent ladders with Amy, Azimzadeh, and Mosca's recursive Gray-code parity network (`GraySynth` [3, 4]), which visits overlapping parities incrementally without full uncomputation between consecutive $T$ gates.

## Related Work

Amy, Maslov, and Mosca [6] introduced `Tpar` matroid partitioning across Hadamard layers, Amy and Mosca [2] linked $T$-count minimization on Hadamard-free blocks to minimum-distance decoding of punctured Reed-Muller codes $\mathcal{RM}(n - 4, n)^*$, and Heyfron and Campbell [1] developed `TODD` symmetric 3-tensor rank reduction to scale third-order destruction to 100+ qubit circuits. Ruiz et al. [7] extended symmetric 3-tensor Waring-rank factorization via deep reinforcement learning in AlphaTensor-Quantum.

Within `knowledge/quantum/`, always run [zx-phase-teleportation-t-reduction](../zx-calculus/zx-phase-teleportation-t-reduction.md) first to eliminate cross-Hadamard $T$-pairs at zero CNOT cost, invoke [clifford-graph-state-extraction-and-cnot-parity-synthesis](../zx-calculus/clifford-graph-state-extraction-and-cnot-parity-synthesis.md) to compress the residual linear parity matrix $A$, and finish with [commutation-dag-cnot-cancellation-and-two-qubit-resynthesis](../qubit-routing/commutation-dag-cnot-cancellation-and-two-qubit-resynthesis.md) to cancel boundary CNOTs and `CZ` expansions.

## References

- [1] Luke E. Heyfron and Earl T. Campbell, "An efficient quantum compiler that reduces T count," Quantum Science and Technology, Vol. 4, No. 1, 015004 (2019), Section 3 Equation 10 multilinear $\mathbb{Z}_8$ formalism and Table 1 TODD benchmarks. [arXiv:1712.01557](https://arxiv.org/abs/1712.01557)
- [2] Matthew Amy and Michele Mosca, "T-count optimization and Reed-Muller codes," IEEE Transactions on Information Theory, Vol. 65, No. 8, pp. 4771-4784 (2019), punctured Reed-Muller $\mathcal{RM}(n-4, n)^*$ decoding equivalence. [arXiv:1601.07363](https://arxiv.org/abs/1601.07363)
- [3] Matthew Amy, Parsa Azimzadeh, and Michele Mosca, "On the controlled-NOT complexity of controlled-NOT-phase circuits," Quantum Science and Technology, Vol. 4, No. 1, 015002 (2019), GraySynth recursive parity-network ordering. [arXiv:1712.01859](https://arxiv.org/abs/1712.01859)
- [4] PyZX Third-Order TODD Optimizer and GraySynth Parity Network (`ParityPolynomial` and `MultiLinearPoly`). [Quantomatic/pyzx@ded8379b (pyzx/todd.py)](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/todd.py); [pyzx/parity_network.py](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/parity_network.py)
- [5] Aleks Kissinger and John van de Wetering, "Reducing the number of non-Clifford gates in quantum circuits," Physical Review A 102, 022406 (2020), Section 5 and Table 1 combined `teleport_reduce` and TODD evaluation. [arXiv:1903.10477](https://arxiv.org/abs/1903.10477)
- [6] Matthew Amy, Dmitri Maslov, and Michele Mosca, "Polynomial-time T-depth optimization of Clifford+T circuits via matroid partitioning," IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, Vol. 33, No. 10, pp. 1476-1489 (2014). [arXiv:1303.2042](https://arxiv.org/abs/1303.2042)
- [7] Francisco J. R. Ruiz et al., "Quantum Circuit Optimization with AlphaTensor" (2024). [arXiv:2402.14396](https://arxiv.org/abs/2402.14396)
- [8] Quantinuum TKET Phase-Polynomial Box Extraction and Synthesis (`PhaseOptimisation.cpp`). [Quantinuum/tket@45f7d779 (PhaseOptimisation.cpp)](https://github.com/Quantinuum/tket/blob/45f7d779/tket/src/Transformations/PhaseOptimisation.cpp)
