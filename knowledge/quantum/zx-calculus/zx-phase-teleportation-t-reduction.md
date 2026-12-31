<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Reduce Non-Clifford T-Count at Zero CNOT Inflation via ZX-Calculus Phase Teleportation

Running symbolic ZX-calculus simplification with phase-gadget pivoting and teleporting fused angles back onto the original circuit reduces non-Clifford $T$ and $R_z(\alpha)$ gate counts by up to 71% without adding ancillae or altering any two-qubit CNOT gate. Preserving the exact non-phase gate skeleton keeps pre-routed hardware qubit connectivity and two-qubit error budgets completely intact.

## Background and Motivation

In fault-tolerant quantum computing on surface codes, define the single-qubit $Z$-rotation spider $Z_\alpha = \mathrm{diag}(1, e^{i\alpha})$ for phase angle $\alpha \in [0, 2\pi)$. Non-Clifford gates such as $T = Z_{\pi/4}$ and continuous rotations $Z_\alpha$ ($\alpha \notin \frac{\pi}{2}\mathbb{Z}$) require magic-state distillation, consuming an order of magnitude more qubit-cycles than Clifford gates ($\mathrm{CNOT}$, $H$, and $S = Z_{\pi/2}$). Minimizing non-Clifford gate count (T-count) without blowing up two-qubit CNOT count is therefore a central objective in quantum circuit compilation and leaderboard synthesis.

Existing circuit and graphical optimizers hit two complementary walls. Pure phase-polynomial compilers such as Tpar [5], Reed-Muller decoders, and TODD [4] represent Hadamard-free slices through semi-Boolean parity sums, yet every Hadamard gate $H$ switches between the $Z$ and $X$ bases and breaks the phase-polynomial representation. Slicing a circuit at Hadamard boundaries blinds the optimizer to non-Clifford cancellations that propagate across Hadamards. Conversely, translating a circuit into a ZX-diagram, running full graph reduction, and extracting a new circuit via Gaussian elimination sees past Hadamards but scrambles the circuit topology, often multiplying CNOT count by 1.5x to 4x and introducing long-range gates across uncoupled physical qubits.

Kissinger and van de Wetering [1] resolved this tension with phase teleportation. Their algorithm simplifies a symbolic copy of the ZX-diagram to discover non-local phase collisions across Hadamards, then writes each discovered fusion $(\alpha_i, \alpha_j) \mapsto (\alpha_i \pm \alpha_j, 0)$ directly back onto the original circuit's phase gates while discarding the scrambled graph.

## Applicability

Apply ZX phase teleportation as an ancilla-free optimization pass on Clifford+$T$ circuits, Clifford+$R_z(\alpha)$ circuits, and parameterized variational circuits such as VQE or QAOA ansatze containing interleaved Hadamard, CNOT, CZ, and phase gates.

```text
Clifford+T / Rz circuit --> Symbolic ZX scratch graph --> lcomp + pivot + gadget fusion --> In-place angle rewrite (0 CNOT drift)
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: symbolic phase-slot tracking, interior Clifford elimination via local complementation and Pauli/gadget pivoting [1, 3], and bialgebra gadget fusion hold across any pure unitary gate representation (`{H, CNOT, CZ, RZ}`).
- Tier 2 recalibrated parameters: yield peaks at 30% to 71% on macro-expanded Toffoli, adder, QFT, and chemistry Trotter blocks, but drops to 0% on Hadamard-free blocks with pairwise distinct parities (chain [phase-polynomial-todd-third-order-t-reduction](../exact-and-equality-saturation/phase-polynomial-todd-third-order-t-reduction.md) downstream when CNOT re-synthesis is allowed) and fragments across mid-circuit measurement barriers unless measurement uncomputation is deferred.
- Tier 3 engine and target specifics: offload circuits exceeding $5 \times 10^4$ spiders from Python PyZX [2] to Rust QuiZX (`quizx/src/simplify.rs` [7]) for 20x to 80x faster graph reduction, and follow teleportation with a commutation-DAG sweep to cancel CNOT pairs exposed by zeroed phase gates.

## Principles and Analysis

Think of phase teleportation as running destructive graph simplification on a scratch blueprint whose phase vertices stay tethered by integer slot IDs to the untouched original circuit. Let $\tau(i) \in [0, 2\pi)$ denote the master phase-table angle and let $m_i \in \{+1, -1\}$ denote the accumulated conjugation sign multiplier for original phase gate $i$. As interior Clifford vertices vanish on the scratch graph, two distant non-Clifford rotations $i$ and $j$ that share the same effective Boolean parity collide on one spider or phase gadget. Instead of trying to rebuild a circuit from the tangled scratch graph, the compiler folds slot $j$'s signed angle into slot $i$, zeroes slot $j$ in place, and throws the scratch graph away:

```text
Input circuit C --> assign master slots tau(i), signs m_i = +1 & build scratch ZX-diagram
                --> eliminate interior Cliffords via lcomp, pivot, and gadget pivot
                --> fuse matching gadgets/spiders --> teleport tau(i) += m_i*m_j*tau(j), tau(j) = 0
```

### Graph-Like ZX-Diagrams

A ZX-diagram composes green $Z$-spiders and red $X$-spiders carrying phase angles $\alpha \in [0, 2\pi)$, stored in code as rational multiples $p = \alpha / \pi \in [0, 2)$ modulo $2$. With $m$ input wires and $k$ output wires, their linear maps on $(\mathbb{C}^2)^{\otimes m} \to (\mathbb{C}^2)^{\otimes k}$ are:

$$
Z_m^k(\alpha) = |0\rangle^{\otimes k}\langle 0|^{\otimes m} + e^{i\alpha}|1\rangle^{\otimes k}\langle 1|^{\otimes m}, \qquad X_m^k(\alpha) = |+\rangle^{\otimes k}\langle +|^{\otimes m} + e^{i\alpha}|-\rangle^{\otimes k}\langle -|^{\otimes m}
$$

Applying $\mathrm{CNOT}_{c,t} = (I \otimes H)\,\mathrm{CZ}_{c,t}\,(I \otimes H)$ between control qubit $c$ and target qubit $t$, converting red spiders to green spiders via $H Z_1^1(\alpha) H = X_1^1(\alpha)$, and fusing adjacent green spiders along simple wires converts any circuit into a graph-like ZX-diagram $G = (\mathcal{V}, E_H)$ with vertex set $\mathcal{V}$ and Hadamard edge set $E_H$. Every interior vertex in $G$ is a green $Z$-spider, every internal edge is a Hadamard edge representing $H$, parallel Hadamard edges cancel modulo $2$ by the Hopf rule, and any Hadamard self-loop on spider $u$ deletes the loop while shifting $\alpha_u \mapsto (\alpha_u + \pi) \bmod 2\pi$.

### Clifford Elimination and Phase-Gadget Fusion

Four terminating graph rewrites [1, 3] eliminate interior Clifford spiders ($p \in \{0, \tfrac{1}{2}, 1, \tfrac{3}{2}\}$) without duplicating non-Clifford angles.

First, local complementation (`_local_complementation_simp`) deletes an interior proper Clifford spider $s \in \mathcal{V}$ carrying phase $\alpha_s = \pm\frac{\pi}{2}$ with neighbor set $N(s)$ by toggling Hadamard edges between all pairs in $N(s)$ and subtracting $\alpha_s$ from each neighbor:

$$
\forall u \in N(s): \quad \alpha_u \mapsto (\alpha_u - \alpha_s) \bmod 2\pi
$$

Second, Pauli pivoting (`_pauli_pivot_simp`) deletes two connected interior Pauli spiders $u$ and $w$ carrying phases $\alpha_u, \alpha_w \in \{0, \pi\}$. Partition their remaining neighbors into exclusive left neighbors $N_L = N(u)\setminus(N(w)\cup\{w\})$, exclusive right neighbors $N_R = N(w)\setminus(N(u)\cup\{u\})$, and shared neighbors $N_{LR} = N(u)\cap N(w)$. Deleting $\{u, w\}$ complements all Hadamard edges across the three bipartite pairs $(N_L, N_R)$, $(N_L, N_{LR})$, and $(N_R, N_{LR})$ while shifting neighbor phases:

$$
\forall x \in N_L: \alpha_x \mathrel{+}= \alpha_w, \qquad \forall y \in N_R: \alpha_y \mathrel{+}= \alpha_u, \qquad \forall z \in N_{LR}: \alpha_z \mathrel{+}= (\alpha_u + \alpha_w + \pi)
$$

Third, gadget pivoting (`_gadget_pivot_simp` and `_boundary_pivot_simp`) removes an interior Pauli spider $u$ ($\alpha_u = j\pi$ with $j \in \{0, 1\}$) whose neighbors are all non-Pauli or boundary spiders. Unfusing an adjacent spider $q$'s non-Pauli angle $\beta$ onto a degree-1 leaf spider $\ell$ via a phaseless axel spider $a$ and pivoting along $(u, q)$ extracts $u$ from the backbone and leaves a phase gadget $(a, \ell)$ acting across $r$ target vertices as $|x_1\dots x_r\rangle \mapsto e^{i (-1)^j \beta (x_1 \oplus \dots \oplus x_r)}|x_1\dots x_r\rangle$. When an axel accumulates a Pauli phase $\alpha_a = \pi$, commuting that $X$-action across the Hadamard gadget edge onto leaf $\ell$ applies $X Z_1^1(\beta) X = e^{i\beta} Z_1^1(-\beta)$, clearing $\alpha_a \mapsto 0$, negating $\beta \mapsto -\beta$, and flipping the tracked sign multiplier $m_\ell \in \{+1, -1\}$ to $-m_\ell$.

Fourth, identity removal and gadget fusion (`_spider_and_id_simp` and `_merge_phase_gadgets_simp`) reduce non-Clifford count. Deleting a degree-2 phaseless spider fuses its two neighbors, and whenever two phase gadgets $(a_1, \ell_1)$ and $(a_2, \ell_2)$ share the exact same target set $S_{\text{tgt}} = N(a_1)\setminus\{\ell_1\} = N(a_2)\setminus\{\ell_2\}$, generalized bialgebra fuses them into one gadget carrying angle $(\beta_1 + \beta_2) \bmod 2\pi$. When $\beta_1 + \beta_2$ lands on a multiple of $\frac{\pi}{2}$, a single collision removes two non-Clifford $T$ gates at once.

### Symbolic Soundness and Complexity

For each non-Clifford gate $i \in \{1, \dots, M\}$ in input circuit $C$ with symbolic angle $\alpha_i$, initial master value $\tau(i) \in [0, 2\pi)$, and initial sign multiplier $m_i = +1$, none of the Clifford elimination rules branches on or copies $\alpha_i$. Two tracked gates $i$ and $j$ interact only when spider or gadget fusion sums $m_i \alpha_i + m_j \alpha_j$. Updating the master angle table $\tau$ to $\tau'$ via:

$$
\tau'(i) = \big(\tau(i) + m_i m_j \tau(j)\big) \bmod 2\pi, \qquad \tau'(j) = 0
$$

preserves every angle expression in the reduced diagram up to a known global phase $e^{i\tau(j)}$ when $m_i m_j = -1$, proving $U(C, \tau') = e^{i\phi} U(C, \tau)$ with zero structural edits to $C$ [1]. Each step deletes at least one vertex or gadget from $N = |\mathcal{V}|$ initial spiders and toggles at most $N^2$ neighbor pairs, bounding runtime to $O(N^3)$ graph operations and scaling near $O(N)$ to $O(N^2)$ on sparse circuits.

## Method and Implementation

### Fixed-Point Teleportation Loop and Companion Modules

Translate input gates into Hadamard, CNOT, and $R_z$ primitives first, assigning every $R_z$ gate an integer slot in the master angle table. Convert the scratch graph into strict graph-like form and alternate interior Clifford elimination with gadget pivoting and gadget fusion until reaching a fixed point [2, 3]. When two $T$ gates fuse into a Clifford $S$ gate ($\frac{\pi}{4} + \frac{\pi}{4} = \frac{\pi}{2}$), record a phantom forwarding entry on that spider slot [2] so any third non-Clifford angle arriving later still teleports onto the surviving gate slot accurately.

Upstream coordinates across PyZX, Rust QuiZX, and TKET Pauli-exponential passes are documented in [code_refs.md](./zx-phase-teleportation-t-reduction/code_refs.md). The companion directory packages the complete zero-dependency compiler in [zx_teleport.py](./zx-phase-teleportation-t-reduction/zx_teleport.py) alongside its dense $2^n \times 2^n$ unitary equivalence and counterexample suite in [verify_probe.py](./zx-phase-teleportation-t-reduction/verify_probe.py). The public entry point accepts covariant `Sequence[Gate]` inputs and rewrites only survived non-zero $R_z$ angles onto the untouched input skeleton:

```python
from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Protocol

Gate = tuple[str, tuple[int, ...], Fraction]


class ScratchTeleportGraph(Protocol):
    """Structural contract for a scratch graph-like ZX-diagram tracking circuit phase slots."""

    def eliminate_interior_cliffords_once(self) -> bool: ...
    def pivot_or_merge_phase_gadgets_once(self) -> bool: ...
    def teleported_angle(self, gate_index: int) -> Fraction: ...


def is_clifford_phase(phase: Fraction) -> bool:
    """Return `True` when `phase * pi` is an integer multiple of `pi / 2`."""
    return (phase % 2).denominator <= 2


def run_phase_teleport_loop(
    gates: Sequence[Gate],
    graph: ScratchTeleportGraph,
) -> list[Gate]:
    """Run two-tier ZX simplification to a fixed point and rewrite surviving `RZ` angles in place."""
    while True:
        while graph.eliminate_interior_cliffords_once():
            pass
        if not graph.pivot_or_merge_phase_gadgets_once():
            break

    optimized_gates: list[Gate] = []
    for gate_index, (op_name, qubits, angle) in enumerate(gates):
        if op_name == "RZ":
            teleported_angle = graph.teleported_angle(gate_index)
            if teleported_angle != 0:
                optimized_gates.append((op_name, qubits, teleported_angle))
        else:
            optimized_gates.append((op_name, qubits, angle))
    return optimized_gates
```

Run the standalone verification probe to confirm exact unitary equivalence $U_{\text{orig}}^\dagger U_{\text{opt}} = e^{i\phi} I$ between original unitary $U_{\text{orig}}$ and optimized unitary $U_{\text{opt}}$ at zero CNOT inflation across `tof_3` (reducing 21 to 15 $T$-gates), `mod5_4` (reducing 28 to 8 $T$-gates), 25 random 4-qubit Clifford+$T$ circuits, and the distinct-parity Hadamard-free counterexample:

```bash
python3 knowledge/quantum/zx-calculus/zx-phase-teleportation-t-reduction/verify_probe.py
```

## Experimental Setup

Kissinger and van de Wetering [1, 2] benchmarked phase teleportation across 36 ancilla-free Clifford+$T$ circuits ranging from 5 to 191 qubits and 21 to 6,671 initial $T$ gates on a single laptop CPU. They compared against four dedicated phase-polynomial optimizers: Tpar [5], maximum and recursive Reed-Muller decoders (`RM_m` and `RM_r`), TODD third-order tensor factorization [4], and Nam et al.'s NRSCM heuristic suite. Circuits up to 10 qubits were checked by dense unitary matrix contraction, while all 36 circuits were verified symbolically by reducing $C_{\text{orig}}^\dagger C_{\text{opt}}$ to the identity ZX-diagram and cross-checking in Matthew Amy's Feynman verifier [1].

### Baseline Credibility and Conditional Premises

Every benchmark in Table 1 [1] comes from expanding reversible classical arithmetic or Grover oracle macros such as Toffoli, CCZ, carry-lookahead adders, and Galois-field multipliers via 7-$T$ templates. Those macro expansions start with rich conjugate cancellations across adjacent Hadamard boundaries; on already compressed circuits or unstructured random rotations without shared parity cones, T-count savings shrink markedly. Moreover, cross-checking prior literature revealed that Nam et al.'s reported 235 T-count on `qcla-mod_7` was mathematically unequal to the input circuit under both ZX adjoint reduction and Feynman [1]. Always run an independent unitary or path-integral equivalence check before trusting external leaderboard counts.

## Results and Boundaries

Standalone `teleport_reduce` [1, 2] matches or surpasses prior ancilla-free records on 26 of the 36 benchmarks while keeping two-qubit CNOT and Hadamard counts strictly unchanged:

| Benchmark Circuit | Qubits | Initial T-Count | Best Prior T-Count | Standalone PyZX [1] | PyZX + TODD [1, 4] |
| --- | --- | --- | --- | --- | --- |
| `tof_3` | 5 | 21 | 15 (Tpar [5]) | 15 | 15 |
| `mod5_4` | 5 | 28 | 16 (Tpar [5]) | 8 | 7 |
| `adder_8` | 24 | 399 | 213 (RM_m) | 173 | 167 |
| `nth-prime_6` | 9 | 567 | 400 (RM) | 279 | 279 |
| `gf(2^4)-mult` | 12 | 112 | 56 (TODD [4]) | 68 | 52 |
| `qcla-mod_7` | 26 | 413 | 235 (invalid [1]) | 237 | 216 |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: on Galois-field multipliers and wide Hadamard-free CNOT+$T$ blocks where binary gadget fusion stalls on distinct parity sets ($T_1 \ne T_2$), run `teleport_reduce` first to collapse cross-Hadamard redundancy and feed the survivors into TODD [4] (`gf(2^4)-mult`: $112 \to 68 \to 52$ $T$ gates) whenever CNOT re-synthesis is permitted.
- Tier 2 measurement-barrier attenuation: mid-circuit $X$-basis measurement-and-reset (`HMR`) and classically conditioned Pauli/Clifford fixups act as hard non-unitary barriers (`is_barrier` in QuiZX [7]) that block spider pivoting across measurement cuts; prefer architectural temporary-AND measurement uncomputation upfront rather than expanding temporary ANDs into 7-$T$ unitary Toffolis and hoping ZX recovers them.
- Tier 3 verification guard: always validate compiler rewrites via adjoint ZX reduction or randomized statevector / path-integral probes rather than trusting unverified literature T-counts [1].

## Pitfalls and Troubleshooting

### Omitting the Pauli Axel Sign Flip

When pivoting pushes a $\pi$ phase onto a gadget axel, commuting that $X$-action onto the leaf negates the leaf angle via $X Z_1^1(\alpha) X = e^{i\alpha} Z_1^1(-\alpha)$ [1, 3]. Forgetting to call `negate_tracked_sign` adds angles that should subtract, producing deceptively low T-counts that fail $U_{\text{orig}}^\dagger U_{\text{opt}} \propto I$. Always run the sub-second random-circuit unitary check after touching any pivot or gadget rule.

### Losing the Phantom Slot After Two T-Gates Form an S-Gate

When two $T$ gates merge on spider $v_1$ to form a Clifford $S$ gate ($\frac{\pi}{4} + \frac{\pi}{4} = \frac{\pi}{2}$), that master slot becomes Clifford. If a third $T$ gate later merges into $v_1$ and `fuse_tracked_slots` ignores Clifford slots without checking the phantom forwarding table [2], the third angle vanishes instead of lifting the slot to $\frac{3\pi}{4}$. Maintain the forwarding entry until the combined angle returns to a Clifford value.

### Leaving Zeroed Phase Slots Unswept

Phase teleportation turns cancelled non-Clifford gates into identity or Clifford $S$ and $Z$ gates inside the original CNOT skeleton. Follow teleportation with a single-qubit commutation and non-adjacent CNOT cancellation sweep via [commutation-dag-cnot-cancellation-and-two-qubit-resynthesis](../qubit-routing/commutation-dag-cnot-cancellation-and-two-qubit-resynthesis.md) to harvest the secondary two-qubit gate savings unlocked by deleted $T$ barriers.

### Reopening Direct ZX Circuit Extraction

Skipping `extract_circuit` protects CNOT budgets and hardware routing. If a competition track scores strictly on T-count with zero penalty on CNOT count under all-to-all connectivity, or if two-qubit subblocks will be resynthesized anyway via KAK decomposition, re-open full graph reduction paired with [clifford-graph-state-extraction-and-cnot-parity-synthesis](../zx-calculus/clifford-graph-state-extraction-and-cnot-parity-synthesis.md) and compare the composite score directly.

## Related Work

Amy, Maslov, and Mosca's Tpar [5] and Heyfron and Campbell's TODD [4] optimize Hadamard-free CNOT+$T$ partitions through matroid partitioning and symmetric 3-tensor rank reduction over $\mathbb{Z}_8$. Zhang and Chen [6] independently reached matching ancilla-free T-counts by commuting Pauli-rotation exponentials $\exp(-i\frac{\theta}{2} P)$ through Clifford prefixes without converting to ZX graphs.

Within the quantum knowledge package, combine phase teleportation with three companion passes:

- Chain [phase-polynomial-todd-third-order-t-reduction](../exact-and-equality-saturation/phase-polynomial-todd-third-order-t-reduction.md) downstream whenever CNOT re-synthesis is allowed.
- Compress any resulting multi-gate two-qubit runs with [kak-su4-optimal-cnot-decomposition](../unitary-synthesis/kak-su4-optimal-cnot-decomposition.md).
- Map logical circuits onto restricted hardware coupling graphs via [sabre-bidirectional-swap-routing](../qubit-routing/sabre-bidirectional-swap-routing.md).

## References

- [1] Aleks Kissinger and John van de Wetering, "Reducing the number of non-Clifford gates in quantum circuits," Physical Review A 102, 022406 (2020), Section 4 Algorithms ZX-simplify and Phase teleportation and Table 1 benchmark comparison. [arXiv:1903.10477](https://arxiv.org/abs/1903.10477); [DOI: 10.1103/PhysRevA.102.022406](https://doi.org/10.1103/PhysRevA.102.022406)
- [2] PyZX Phase Teleportation Driver (`teleport_reduce` and `Simplifier.fuse_phases`, lines 418-484). [Quantomatic/pyzx@ded8379b (pyzx/simplify.py)](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/simplify.py)
- [3] PyZX Clifford Elimination and Phase-Gadget Fusion Rules (`unsafe_lcomp`, interior/gadget/boundary pivot, and `match_phase_gadgets`). [lcomp_rule.py](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/rewrite_rules/lcomp_rule.py); [pivot_rule.py](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/rewrite_rules/pivot_rule.py); [merge_phase_gadget_rule.py](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/rewrite_rules/merge_phase_gadget_rule.py)
- [4] Luke E. Heyfron and Earl T. Campbell, "An efficient quantum compiler that reduces T count," Quantum Science and Technology 4, 015004 (2019), Section 3 TODD third-order symmetric tensor decomposition. [arXiv:1712.01557](https://arxiv.org/abs/1712.01557)
- [5] Matthew Amy, Dmitri Maslov, and Michele Mosca, "Polynomial-time T-depth optimization of Clifford+T circuits via matroid partitioning," IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, Vol. 33, No. 10, pp. 1476-1489 (2014), Section III Tpar phase-polynomial partitioning. [arXiv:1303.2042](https://arxiv.org/abs/1303.2042)
- [6] Fang Zhang and Jianxin Chen, "Optimizing T gates in Clifford+T circuit as $\pi/4$ rotations around Paulis" (2019), Section 3 Pauli-exponential commutation across Clifford prefixes. [arXiv:1903.12456](https://arxiv.org/abs/1903.12456)
- [7] QuiZX Rust ZX-Calculus Simplifier and Conservative Gate Commutation Optimizer. [zxcalc/quizx@cf0e9a18 (quizx/src/simplify.rs)](https://github.com/zxcalc/quizx/blob/cf0e9a18/quizx/src/simplify.rs); [optimize_circuit.rs](https://github.com/zxcalc/quizx/blob/cf0e9a18/quizx/src/optimize_circuit.rs)
