<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Pauli-Axis Commutation DAGs Cancel Non-Adjacent CNOTs and Expose Maximal Two-Qubit KAK Superblocks

Adjacent peephole rules miss inverse gate pairs and mergeable rotations whenever commuting operations sit in between on shared wires. Tracking each wire's active Pauli commutation axis ($Z$-diagonal on CNOT controls and $R_z$, $X$-diagonal on CNOT targets and $R_x$) builds a true commutation quotient DAG that cancels non-adjacent `CNOT` pairs, folds separated single-qubit rotations in linear time, and exposes maximal two-qubit superblocks for 3-CNOT Cartan KAK consolidation.

## Background and Motivation

After ZX phase teleportation ([zx-phase-teleportation-t-reduction](../zx-calculus/zx-phase-teleportation-t-reduction.md)), Toffoli macro expansion, or `SWAP` expansion during hardware routing, dozens of redundant CNOTs and $R_z$ gates remain separated solely by gates that commute past them. Consider $\mathrm{CNOT}(0, 1)$, followed by $\mathrm{CNOT}(0, 2)$ and $R_z(\theta)$ on wire 0, followed by $\mathrm{CNOT}(0, 1)$: every intervening operation acts diagonally in the $Z$ basis on wire 0 and leaves wire 1 untouched, so the two $\mathrm{CNOT}(0, 1)$ gates cancel identically to $I$, yet a sequential adjacent-pair scanner sees neither pair as neighbors.

Similarly, two-qubit KAK resynthesis ([kak-su4-optimal-cnot-decomposition](../unitary-synthesis/kak-su4-optimal-cnot-decomposition.md)) collapses any 4-or-more-CNOT chain on wires $(q_a, q_b)$ down to $\le 3$ CNOTs, provided single-wire commuting operations onto third wires $q_c$ are first commuted out of the way so the $(q_a, q_b)$ gates coalesce into one connected two-qubit block.

## Applicability

Run commutation-DAG cancellation and two-qubit block collection at two mandatory pipeline points:

```text
Gate stream --> Pauli-axis commutation sets --> Non-adjacent CNOT/RZ merge --> Maximal 2q blocks --> KAK
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: wire-local Pauli eigenbasis commutation tags ($\{Z, X, \perp\}$), non-adjacent self-inverse annihilation ($\mathrm{CNOT}_{c,t}^2 = I_4$), and connected two-qubit component collection [1, 2, 3] apply identically across all gate-based quantum compilers (Qiskit [3], TKET [4], and QuiZX).
- Tier 2 recalibrated parameters: run 2 to 3 fixed-point linear sweeps right after phase teleportation (yielding 25% to 55% savings on raw macro expansions versus 2% to 8% after global PMH Gauss resynthesis) and again post-routing where merged physical edges preserve 100% chip legality.
- Tier 3 gate-set and hardware guards: disable two-qubit KAK Euler resynthesis (`consolidate_2q_kak=False`) on discrete Clifford+$T$ or continuous-rotation-penalized fault-tolerant tracks, and conjugate reverse-oriented CNOTs by Hadamards on unidirectional couplers.

## Principles and Analysis

### Wire-Local Pauli Commutation Sets

Two quantum gates $G_1$ and $G_2$ commute ($G_1 G_2 = G_2 G_1$) whenever, on every wire $q$ shared by their supports, the operators induced by $G_1$ and $G_2$ on wire $q$ share the same Pauli eigenbasis or one acts trivially. Assign each gate-wire incidence $(G, q)$ a local commutation tag $\tau(G, q) \in \{Z, X, \perp\}$:

| Gate Operation | Wire Incidence | Local Axis Tag $\tau(G, q)$ | Physical Reason |
| --- | --- | --- | --- |
| `RZ(theta)`, `S`, `T`, `Z` | Target wire $q$ | $Z$ | Diagonal in computational $\{|0\rangle, |1\rangle\}$ basis |
| `RX(theta)`, `SX`, `X` | Target wire $q$ | $X$ | Diagonal in Hadamard $\{|+\rangle, |-\rangle\}$ basis |
| `CNOT(c, t)` | Control wire $c$ | $Z$ | Projector $|0\rangle\langle 0|_c \otimes I + |1\rangle\langle 1|_c \otimes X_t$ commutes with $Z_c$ |
| `CNOT(c, t)` | Target wire $t$ | $X$ | Target bit-flip $X_t$ commutes with $X_t$ and $R_x(\theta)_t$ |
| `CZ(a, b)`, `RZZ(theta)` | Both wires $a, b$ | $Z$ | Purely diagonal in $Z \otimes Z$ |
| `H`, `RY(theta)` ($\theta \notin 2\pi\mathbb{Z}$) | Target wire $q$ | $\perp$ (barrier) | Mixes $X$ and $Z$ axes; blocks non-identical axis commutation |

Under this algebra, two gates $G_1$ and $G_2$ satisfy the sufficient pairwise commutation rule:

$$
\forall q \in \mathrm{supp}(G_1) \cap \mathrm{supp}(G_2), \qquad \tau(G_1, q) = \tau(G_2, q) \ne \perp
$$

For example, $\mathrm{CNOT}(0, 1)$ and $\mathrm{CNOT}(0, 2)$ share only wire 0 where both have $\tau = Z$, so they commute; $\mathrm{CNOT}(0, 2)$ and $\mathrm{CNOT}(1, 2)$ share only wire 2 where both have $\tau = X$, so they also commute; whereas $\mathrm{CNOT}(0, 1)$ ($\tau(1) = X$) and $\mathrm{CNOT}(1, 2)$ ($\tau(1) = Z$) anti-commute their control/target action (`CNOT(0,1) CNOT(1,2) = CNOT(1,2) CNOT(0,1) CNOT(0,2)`) and are properly ordered by $\tau(1)$ mismatch.

### Commuting Epochs for $O(N)$ Non-Adjacent Cancellation

Maintain on each wire $q$ an active commuting epoch buffer recording the current axis $\text{axis}[q] \in \{Z, X, \text{None}\}$ and the indices of live gates currently open in that epoch [2, 3]:

1. When a single-qubit rotation $R_a(\theta)$ ($a \in \{Z, X\}$) arrives on wire $q$: if $\text{axis}[q] == a$, fold $\theta$ directly into any open $R_a(\phi)$ already sitting in wire $q$'s active epoch ($\phi \leftarrow \phi + \theta \pmod{4\pi}$, deleting the gate if $|\phi| < \epsilon$); if $\text{axis}[q] \ne a$, start a new epoch of axis $a$ on wire $q$.
2. When $\mathrm{CNOT}(c, t)$ arrives: check whether wire $c$ is currently in a $Z$-epoch (or empty) and wire $t$ is currently in an $X$-epoch (or empty). If an earlier live $\mathrm{CNOT}(c, t)$ sits in the intersection of wire $c$'s active $Z$-epoch and wire $t$'s active $X$-epoch, with every intervening gate in both epochs touching at most one of $\{c, t\}$ on a matching axis, then $\mathrm{CNOT}(c, t)$ commutes cleanly back to its twin and both annihilate via $\mathrm{CNOT}_{c, t}^2 = I_4$ [1, 3].
3. Deleting a cancelled $\mathrm{CNOT}(c, t)$ can merge previously separated epochs across an earlier barrier; iterating the sweep to a fixed point (typically 2 to 3 linear passes) cascades single-qubit and two-qubit cancellations to completion [1].

### Greedy Maximal Two-Qubit Superblock Collection

After commuting cancellations settle, build the circuit DAG and partition gates into connected two-qubit components (`ConsolidateBlocks` in Qiskit [3]): whenever a frontier gate acts on wire pair $\{q_a, q_b\}$, pull in all available single-qubit gates on $q_a$ or $q_b$ and all executable two-qubit gates on $\{q_a, q_b\}$ (including those unlocked by commuting single-axis gates onto outside wires $q_c$ past the block boundary). Any collected $\{q_a, q_b\}$ component containing $\ge 4$ CNOTs (or $\ge 2$ CNOTs that collapse to 0 or 1 CNOT in the Weyl chamber) is contracted into a $4 \times 4$ matrix and replaced by its minimal KAK decomposition.

## Method and Implementation

Upstream implementations in Qiskit, Quantinuum TKET (`commute_through_multis` [4]), and QuiZX are indexed in [code_refs.md](./commutation-dag-cnot-cancellation-and-two-qubit-resynthesis/code_refs.md). The companion directory packages the fixed-point Pauli-axis commutation sweep and maximal two-qubit KAK block consolidator in [commutation_kak_opt.py](./commutation-dag-cnot-cancellation-and-two-qubit-resynthesis/commutation_kak_opt.py) alongside its unitary verification and anti-commuting counterexample probe in [verify_probe.py](./commutation-dag-cnot-cancellation-and-two-qubit-resynthesis/verify_probe.py). The wire-local Pauli commutation algebra below determines whether two non-adjacent operations safely commute past each other:

```python
from __future__ import annotations

Gate = tuple[str, tuple[int, ...], float]


def gate_wire_axis(op_name: str, qubits: tuple[int, ...], wire: int) -> str:
    """Return local Pauli commutation axis ('Z', 'X', or 'BARRIER') of gate on `wire`."""
    if op_name == "RZ":
        return "Z"
    if op_name == "RX":
        return "X"
    if op_name == "CNOT":
        return "Z" if wire == qubits[0] else "X"
    return "BARRIER"


def gates_commute(gate_a: Gate, gate_b: Gate) -> bool:
    """Return `True` if `gate_a` and `gate_b` share matching Pauli axes on all common wires."""
    op_a, qs_a, _ = gate_a
    op_b, qs_b, _ = gate_b
    shared = set(qs_a) & set(qs_b)
    if not shared:
        return True
    for wire in shared:
        ax_a = gate_wire_axis(op_a, qs_a, wire)
        ax_b = gate_wire_axis(op_b, qs_b, wire)
        if ax_a == "BARRIER" or ax_b == "BARRIER" or ax_a != ax_b:
            return False
    return True
```

Run the standalone falsification probe to confirm cascaded non-adjacent CNOT and single-qubit rotation cancellation (11 to 7 CNOTs, then $\le 4$ CNOTs after 2-qubit KAK consolidation) and preservation of non-commuting three-wire CNOT junctions:

```bash
python3 knowledge/quantum/qubit-routing/commutation-dag-cnot-cancellation-and-two-qubit-resynthesis/verify_probe.py
```

## Experimental Setup

Commutation-based cancellation and two-qubit block resynthesis form the core `-O2` and `-O3` optimization loop in Qiskit [3]. Nam et al.'s NRSCM compiler [1] independently benchmarked the same alternating commutation and block-merging strategy across Routines 1 to 4. Our probe tests cascaded non-adjacent CNOT and single-qubit rotation cancellation coupled to KAK consolidation on 4 qubits and checks the anti-commuting three-CNOT boundary.

### Baseline Credibility and Conditional Premises

Published gate savings from commutation cancellation [1] depend strongly on upstream macro expansion. On raw reversible arithmetic (`Toffoli` ladders) or unoptimized Trotterized chemistry circuits (`UCCSD` Jordan-Wigner strings), commutation plus 2-qubit KAK routinely removes 25% to 55% of two-qubit gates [1]. On circuits already minimized by global phase-polynomial synthesis (`TODD` + `PMH`) where interior parities have been randomized across global Gauss pivots, residual pairwise commuting cancellations drop to 2% to 8%. Furthermore, as noted in [kak-su4-optimal-cnot-decomposition](../unitary-synthesis/kak-su4-optimal-cnot-decomposition.md), disable `consolidate_2q_kak=True` when compiling for discrete fault-tolerant Clifford+$T$ gate sets so continuous ZYZ Euler rotations are not introduced.

## Results and Boundaries

Combining fixed-point Pauli-axis commutation sweeps with connected two-qubit KAK consolidation achieves linear-time optimization across wide circuits:

| Optimization Stage | Target Redundancy Removed | Complexity | Hardware Topology Safety |
| --- | --- | --- | --- |
| Adjacent peephole scan | Back-to-back `G G^\dagger` only | $O(N_{\text{gates}})$ | 100% preserved |
| Pauli-axis commutation sweep [1, 2, 3] | Non-adjacent `CNOT` pairs + separated `RZ`/`RX` angles | $O(k \cdot N_{\text{gates}} \cdot d_{\text{epoch}})$ | 100% preserved (deletes/merges in place) |
| Connected 2q superblock + KAK [3] | Any $\{q_a, q_b\}$ chain with $\ge 4$ CNOTs (or collapsible 2-CNOTs) | $O(N_{\text{blocks}})$ $4 \times 4$ `eigh` | Preserved whenever `CNOT(a,b)` & `CNOT(b,a)` are valid |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: monotonic Pauli-axis commutation cannot perform temporary gate-count-neutral bridges (such as Hadamard CNOT orientation flips or 3-wire CNOT commutator shifts); chain [egraph-equality-saturation-peephole-optimization](../exact-and-equality-saturation/egraph-equality-saturation-peephole-optimization.md) on local windows when three-wire triangles persist.
- Tier 2 basis-dependent KAK gating: keep `consolidate_2q_kak=True` on continuous-rotation NISQ bases (such as U3+CX or RZ+SX+CX), and turn it off on discrete fault-tolerant tracks where continuous Euler angles incur $\sim 3 \log_2(1/\epsilon)$ $T$-gate synthesis penalties.
- Tier 3 measurement and spinor-phase guards: treat mid-circuit measurement, reset, and classical condition boundaries as strict barriers, and wrap merged unconditional single-qubit rotations modulo $4\pi$ when tracking exact spinor phases.

## Pitfalls and Troubleshooting

### Confusing $2\pi$ Unitary Equivalence With $4\pi$ $SU(2)$ Spinor Periodicity

Because $R_z(\theta + 2\pi) = -R_z(\theta)$, wrapping merged angles modulo $2\pi$ flips the global phase by $-1$, which is harmless on top-level single-qubit wires (`_wrap_two_pi(merged) == 0` equals $-I_2 \propto I_2$) yet fatal if applied naively to controlled rotations ($\mathrm{CR}_z(2\pi) = \mathrm{diag}(1, 1, 1, -1) = \mathrm{CZ} \ne I_4$). Wrap unconditional single-qubit rotations modulo $4\pi$ when accumulating exact matrix phases and test identity deletion against $|\theta \bmod 2\pi| \le \epsilon$ only on unconditional wires.

### Commuting Across Shared Control-Target Junctions

Assuming two CNOTs commute merely because neither contains a Hadamard is false: $\mathrm{CNOT}(0, 1)$ has $\tau(1) = X$ while $\mathrm{CNOT}(1, 2)$ has $\tau(1) = Z$. Moving $\mathrm{CNOT}(0, 1)$ right past $\mathrm{CNOT}(1, 2)$ leaves a commutator byproduct $\mathrm{CNOT}(0, 2)$ because $[X_1, |1\rangle\langle 1|_1 \otimes X_2] \ne 0$. Always enforce matching axis tags on every shared wire.

### Emitting Reverse CNOTs on Unidirectional Hardware Couplers

When `consolidate_2q_kak=True` runs after routing on a device whose native two-qubit gate is unidirectional, KAK's 3-CNOT core emits reverse-directed `CNOT(q1, q0)`. Wrap reverse-oriented CNOTs in `(H x H) CNOT(q0, q1) (H x H)` and fold the resulting Hadamards into neighboring ZYZ single-qubit layers.

### Reopening Matrix-Based General Commutation Checks

Tag-based $\{Z, X\}$ commutation runs in nanoseconds per pair but misses non-Pauli commutations such as two arbitrary functions of $X \otimes X + Y \otimes Y$ (`iSWAP` and fractional XY interaction gates in fermionic simulation). On tracks featuring native `iSWAP` primitives, re-open $4 \times 4$ matrix commutator verification $\|G_1 G_2 - G_2 G_1\|_F < 10^{-11}$ cached by quantized gate signatures (`CommutationChecker` in Qiskit).

## Related Work

Iten et al. [2] formalized exact Pauli and diagonal commutation DAGs for quantum circuits, and Nam et al. [1] demonstrated that alternating commutation cancellation with phase-polynomial merging drives down both CNOT and T-gate counts across reversible logic suites.

Within `knowledge/quantum/`, run this pass immediately after [zx-phase-teleportation-t-reduction](../zx-calculus/zx-phase-teleportation-t-reduction.md) to clear zeroed phase barriers, feed collected two-qubit blocks to [kak-su4-optimal-cnot-decomposition](../unitary-synthesis/kak-su4-optimal-cnot-decomposition.md), escape non-commuting three-wire local minima via [egraph-equality-saturation-peephole-optimization](../exact-and-equality-saturation/egraph-equality-saturation-peephole-optimization.md), and run one final pass after [sabre-bidirectional-swap-routing](../qubit-routing/sabre-bidirectional-swap-routing.md).

## References

- [1] Yunseong Nam, Neil J. Ross, Yuan Su, Andrew M. Childs, and Dmitri Maslov, "Automated optimization of large quantum circuits with continuous parameters," npj Quantum Information 4, 23 (2018), Routines 1-4 alternating commutation and two-qubit block merging. [arXiv:1710.07345](https://arxiv.org/abs/1710.07345); [DOI: 10.1038/s41534-018-0072-4](https://doi.org/10.1038/s41534-018-0072-4)
- [2] Raban Iten, Raymond Moyard, Tony Metger, David Sutter, and Stefan Woerner, "Exact and practical pattern matching for quantum circuit optimization," ACM Transactions on Quantum Computing, Vol. 3, No. 1, pp. 1-41 (2022), Section 3 commutation DAG formalism. [arXiv:1909.05270](https://arxiv.org/abs/1909.05270)
- [3] Qiskit Commutation Analysis, Non-Adjacent Inverse Cancellation, and Two-Qubit Block Consolidation Passes. [Qiskit/qiskit@941bd1a3 (commutation_analysis.py)](https://github.com/Qiskit/qiskit/blob/941bd1a3/qiskit/transpiler/passes/optimization/commutation_analysis.py); [commutative_inverse_cancellation.py](https://github.com/Qiskit/qiskit/blob/941bd1a3/qiskit/transpiler/passes/optimization/commutative_inverse_cancellation.py); [consolidate_blocks.py](https://github.com/Qiskit/qiskit/blob/941bd1a3/qiskit/transpiler/passes/optimization/consolidate_blocks.py)
- [4] Quantinuum TKET Multi-Qubit Commutation and Peephole Squash (`BasicOptimisation.cpp` and `RedundancyRemoval.cpp`). [Quantinuum/tket@45f7d779 (BasicOptimisation.cpp)](https://github.com/Quantinuum/tket/blob/45f7d779/tket/src/Transformations/BasicOptimisation.cpp)
