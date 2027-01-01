<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Equality Saturation Over Circuit E-Graphs Escapes Peephole Phase-Ordering Local Minima

Greedy peephole compilers apply rewrite rules destructively one by one, trapping circuits in local minima whenever an intermediate gate-count-neutral or gate-inflating rewrite (such as Hadamard CNOT orientation reversal or the three-wire CNOT Yang-Baxter triangle law) is required to unlock downstream cancellations. Equality saturation represents millions of equivalent subcircuits simultaneously inside a compact e-graph with union-find congruence closure and extracts the globally minimal-cost circuit in one bottom-up dynamic-programming pass.

## Background and Motivation

Consider compiling the 2-qubit subcircuit $(H_0 \otimes H_1)\,\mathrm{CNOT}_{0, 1}\,(H_0 \otimes H_1)\,\mathrm{CNOT}_{1, 0}$ or the 3-qubit triangle $\mathrm{CNOT}_{0, 1}\,\mathrm{CNOT}_{1, 2}\,\mathrm{CNOT}_{0, 1}\,\mathrm{CNOT}_{0, 2}\,\mathrm{CNOT}_{1, 2}$. In the first circuit, a greedy cost-decreasing rewriter refuses to expand $\mathrm{CNOT}_{1, 0}$ into $(H_0 \otimes H_1)\,\mathrm{CNOT}_{0, 1}\,(H_0 \otimes H_1)$ because doing so adds four Hadamard gates; conversely, if it collapses $(H_0 \otimes H_1)\,\mathrm{CNOT}_{0, 1}\,(H_0 \otimes H_1)$ into $\mathrm{CNOT}_{1, 0}$, it cancels $\mathrm{CNOT}_{1, 0}^2 = I_4$, yet if another downstream rule needed those Hadamards to turn $Z$-rotations into $X$-rotations first, committing early destroys the better path. Worse still, on the 3-qubit triangle, applying the neutral identity $\mathrm{CNOT}_{0, 1}\,\mathrm{CNOT}_{1, 2}\,\mathrm{CNOT}_{0, 1} = \mathrm{CNOT}_{1, 2}\,\mathrm{CNOT}_{0, 1}\,\mathrm{CNOT}_{0, 2}$ in isolation looks pointless (`3 CNOTs -> 3 CNOTs`), yet retaining both forms in the same equivalence class immediately lets an adjacent form cancel $\mathrm{CNOT}_{0, 2}$ and $\mathrm{CNOT}_{1, 2}$ down to a single $\mathrm{CNOT}_{0, 1}$.

This phase-ordering dilemma affects every destructive term rewriter. E-graphs (`egg` [1] and `Quartz` [2]) eliminate phase ordering by never deleting the left-hand side when adding a right-hand side.

## Applicability

Use e-graph equality saturation on bounded peephole windows (15 to 80 gates) or custom native hardware gate sets (such as `{RZ, SX, X, CX}` or `{T, H, CNOT}`) where cross-basis identities and CNOT commutation triangles interact:

```text
Circuit window --> Sequential expression tree --> Non-destructive e-graph rewrites + rebuild() --> Min-cost DP extraction
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: non-destructive union-find congruence closure, deferred `rebuild()` restoration [1], and monotonic Bellman-Ford additive cost extraction hold across arbitrary discrete or native hardware gate sets in egg [1], Quartz [2], and QUESO [3].
- Tier 2 recalibrated parameters: run linear global passes ([zx-phase-teleportation-t-reduction](../zx-calculus/zx-phase-teleportation-t-reduction.md) and [commutation-dag-cnot-cancellation-and-two-qubit-resynthesis](../qubit-routing/commutation-dag-cnot-cancellation-and-two-qubit-resynthesis.md)) first, slice remaining 3-to-6-qubit pockets into 15-to-40-gate DAG windows, and enforce `max_enodes <= 10_000` inside the inner match loop to prevent $O(2^k)$ associative-commutative blowup.
- Tier 3 angle-hashing specifics: encode rational multiples of $\pi$ via exact `Fraction(p, q)` modulo 2 (or quantized integer bins) in hashcons keys so IEEE-754 rounding drift never splits equal rotations across distinct e-classes.

## Principles and Analysis

### Algebraic Term Representation and Union-Find Congruence Closure

Represent a quantum subcircuit as an algebraic monoid term built from primitive gate operators such as $H_q$, $\mathrm{CNOT}_{c, t}$, $R_z(q, \theta)$, and identity $I$ composed via sequential multiplication $\mathrm{Seq}(e_1, e_2)$. An e-graph $G = (U, M, H)$ maintains three coupled invariants [1]:

1. A disjoint-set union-find structure $U$ partitioning equivalence-class IDs (`e-class` IDs), where $\mathrm{find}(c)$ returns the canonical representative ID of class $c$.
2. A class map $M[c]$ mapping each canonical e-class $c$ to its set of `e-nodes`, where an e-node $f(c_1, \dots, c_k)$ stores an operator tag $f$ together with canonical child e-class IDs rather than fixed child subtrees. Because two e-nodes in one e-class can share child e-classes below, a polynomial number of e-nodes encodes exponentially many syntax trees.
3. A hashcons table $H[\mathrm{canonicalize}(n)] \to c$ mapping each canonicalized e-node $f(\mathrm{find}(c_1), \dots, \mathrm{find}(c_k))$ to its owning e-class so identical expressions merge automatically.

When a rewrite rule matches pattern $lhs$ at e-class $c_{\text{match}}$ and instantiates $rhs$ into e-class $c_{\text{new}}$, calling `merge(c_match, c_new)` unions the two e-classes without deleting any existing e-nodes. Merging $c_a$ and $c_b$ can cause two parent e-nodes $f(c_a, c_x)$ and $f(c_b, c_x)$ in distinct parent classes to become identical after child canonicalization $f(\mathrm{find}(c_a), \mathrm{find}(c_x))$. Deferred `rebuild()` restores the congruence invariant:

$$
c_a \equiv c_b \implies \forall f,\; f(c_a, c_x) \equiv f(c_b, c_x)
$$

Batching all rule matches in an iteration before running `rebuild()` deduplicates worklists and runs orders of magnitude faster than eager per-merge congruence maintenance.

### Complete Equational Rule Set Escaping CNOT-Hadamard and Triangle Traps

Even a compact verified rule set over `{I, H, X, Z, S, T, CNOT}` joined with monoid associativity $\mathrm{Seq}(\mathrm{Seq}(A, B), C) \leftrightarrow \mathrm{Seq}(A, \mathrm{Seq}(B, C))$ and identity laws $\mathrm{Seq}(I, A) \to A$, $\mathrm{Seq}(A, I) \to A$ unlocks multi-step non-monotonic simplifications [2]:

| Rule Family | Bidirectional Rewrite Axiom | Role in Escaping Local Minima |
| --- | --- | --- |
| Self-inverse & phase | $H_q H_q \to I$, $\mathrm{CNOT}_{c,t}\mathrm{CNOT}_{c,t} \to I$, $T_q T_q \to S_q$, $S_q S_q \to Z_q$, $Z_q Z_q \to I$ | Harvests cancellations exposed by neutral moves |
| Hadamard basis flip | $H_c H_t \mathrm{CNOT}_{c,t} H_c H_t \leftrightarrow \mathrm{CNOT}_{t,c}$, $H_q Z_q H_q \leftrightarrow X_q$ | Bridges opposite-direction CNOTs without greedy commitment |
| Disjoint & shared-axis commute | $G_1 G_2 \leftrightarrow G_2 G_1$ when $\mathrm{commutes}(G_1, G_2)$ | Brings distant inverse gates adjacent inside $\mathrm{Seq}$ |
| Three-wire CNOT commutator | $\mathrm{CNOT}_{a,b}\mathrm{CNOT}_{b,c} \leftrightarrow \mathrm{CNOT}_{b,c}\mathrm{CNOT}_{a,c}\mathrm{CNOT}_{a,b}$ | Expands 2 CNOTs to 3 temporarily to unlock downstream cancellations |

Let us check the exact $\mathbb{F}_2$ parity action of $\mathrm{CNOT}_{a, b}\,\mathrm{CNOT}_{b, c}\,\mathrm{CNOT}_{a, b}$ on $|x_a, x_b, x_c\rangle$ left-to-right:

1. $\mathrm{CNOT}_{a, b}: |x_a, x_b \oplus x_a, x_c\rangle$
2. $\mathrm{CNOT}_{b, c}: |x_a, x_b \oplus x_a, x_c \oplus x_b \oplus x_a\rangle$
3. $\mathrm{CNOT}_{a, b}: |x_a, x_b, x_c \oplus x_b \oplus x_a\rangle$

Inspecting that final state $|x_a, x_b, x_c \oplus x_b \oplus x_a\rangle$ shows that wire $b$ returned to $x_b$ while wire $c$ gained $x_b \oplus x_a$. That equals $\mathrm{CNOT}_{b, c}\,\mathrm{CNOT}_{a, c}$ using only 2 CNOTs, and equivalently yields $\mathrm{CNOT}_{a, b}\,\mathrm{CNOT}_{b, c} = \mathrm{CNOT}_{b, c}\,\mathrm{CNOT}_{a, c}\,\mathrm{CNOT}_{a, b}$, a 2-to-3 commutator shift that moves $\mathrm{CNOT}_{a, b}$ across $\mathrm{CNOT}_{b, c}$ while spawning $\mathrm{CNOT}_{a, c}$ to cancel a waiting $\mathrm{CNOT}_{a, c}$ downstream.

### Additive Cost Extraction via Bellman-Ford Fixed Point

Assign every operator $f$ an additive gate weight $w(f) \ge 0$ (for example $w(\mathrm{CNOT}) = 10.0$, $w(H) = 1.0$, $w(T) = 5.0$, $w(I) = 0.0$, $w(\mathrm{Seq}) = 0.0$). Because e-graphs can contain cycles (via associativity and $A \leftrightarrow \mathrm{Seq}(A, I)$), compute the minimum cost $\mathrm{cost}[c]$ and winning e-node $\mathrm{best}[c]$ of every canonical e-class via bottom-up Bellman-Ford relaxation until convergence:

$$
\mathrm{cost}[c] = \min_{f(c_1, \dots, c_k) \in M[c]} \left( w(f) + \sum_{j=1}^k \mathrm{cost}[\mathrm{find}(c_j)] \right)
$$

Because $w(f) \ge 0$, relaxation converges monotonically without negative-cycle divergence and guarantees an acyclic extracted syntax tree.

## Method and Implementation

Upstream coordinates across egg, Quartz, and MQT QCEC are indexed in [code_refs.md](./egraph-equality-saturation-peephole-optimization/code_refs.md). The companion directory packages the complete e-graph saturation engine with 2-to-3 CNOT commutator and Hadamard-orientation rewrites plus Bellman-Ford cost extraction in [circuit_egraph.py](./egraph-equality-saturation-peephole-optimization/circuit_egraph.py) alongside its $2^n \times 2^n$ unitary equivalence and node-budget probe in [verify_probe.py](./egraph-equality-saturation-peephole-optimization/verify_probe.py). The union-find, hashcons, and non-destructive merge primitives below preserve all equivalent expressions simultaneously until deferred congruence rebuilding [1]:

```python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ENode:
    """Canonicalized e-node storing operator kind, gate payload, and canonical child class IDs."""

    kind: str
    payload: tuple[int | str, ...]
    children: tuple[int, ...] = ()


class MinimalEGraph:
    """Union-find and hashcons core supporting non-destructive equivalence merges."""

    __slots__ = ("_classes", "_memo", "_parent")

    def __init__(self) -> None:
        self._parent: list[int] = []
        self._classes: dict[int, set[ENode]] = {}
        self._memo: dict[ENode, int] = {}

    def find(self, class_id: int) -> int:
        root = class_id
        while self._parent[root] != root:
            root = self._parent[root]
        while class_id != root:
            nxt = self._parent[class_id]
            self._parent[class_id] = root
            class_id = nxt
        return root

    def add(self, node: ENode) -> int:
        canon = ENode(node.kind, node.payload, tuple(self.find(c) for c in node.children))
        if canon in self._memo:
            return self.find(self._memo[canon])
        new_id = len(self._parent)
        self._parent.append(new_id)
        self._classes[new_id] = {canon}
        self._memo[canon] = new_id
        return new_id

    def merge(self, id_a: int, id_b: int) -> int:
        root_a, root_b = self.find(id_a), self.find(id_b)
        if root_a != root_b:
            self._parent[root_b] = root_a
            self._classes[root_a].update(self._classes.pop(root_b))
        return root_a
```

Run the standalone falsification probe to confirm that equality saturation collapses the 5-CNOT three-wire commutator triangle to $\le 1$ CNOT and the 6-gate Hadamard-flipped pair to 0 gates while greedy peephole rewriting stays trapped, and enforces `max_enodes` caps on commuting chains:

```bash
python3 knowledge/quantum/exact-and-equality-saturation/egraph-equality-saturation-peephole-optimization/verify_probe.py
```

## Experimental Setup

Willsey et al. [1] established deferred congruence rebuilding in `egg`. Xu et al. [2] evaluated `Quartz` equality saturation across 26 benchmark circuits on IBM, Rigetti, and Nam basis gate sets against Qiskit, PyZX, NRSCM, and VOQC. Our probe verifies two canonical greedy-trap topologies (the 5-CNOT three-wire commutator triangle and the 6-gate Hadamard-orientation trap) alongside the `max_enodes` budget cap.

### Baseline Credibility and Conditional Premises

`Quartz` [2] reports up to 30% to 40% gate reductions over Qiskit and VOQC in Figures 7 and 8, subject to two critical runtime premises. First, `Quartz` runs a breadth-first search paired with an SMT solver (`Z3`) offline for minutes to hours to synthesize and verify tens of thousands of Equivalence Circuit Class (ECC) rewrite rules for a fixed discrete angle set, and then runs bounded-timeout search for 1 hour per circuit in the paper's headline run. Under a fast sub-10-second interactive compile budget, monolithic whole-circuit saturation times out on circuits above 100 gates unless partitioned into 15-to-40-gate DAG windows. Second, naive `Seq(e1, e2)` monoid encoding wastes 70% of its e-nodes re-associating disjoint-wire permutations unless disjoint-wire gates are canonicalized in a circuit DAG or tensor-DAG representation [2, 3].

## Results and Boundaries

Equality saturation systematically outperforms destructive greedy peephole loops on entangled local windows while requiring explicit node caps as window size grows:

| Optimization Scenario | Destructive Greedy Peephole | Windowed E-Graph Saturation | Bottleneck / Scaling Limit |
| --- | --- | --- | --- |
| 5-CNOT three-wire commutator identity | 5 CNOTs (trapped) | 0 to 1 CNOT | Requires 2-to-3 CNOT expansion |
| Hadamard-flipped `CNOT(0,1)` + `CNOT(1,0)` | 6 gates (trapped) | 0 gates (-100%) | Requires $+4H$ bridge rule |
| Nam / IBM native-basis circuits (Table 2 [2]) | Reference (`Qiskit -O3`) | -15% to -37% total gates | Partitioned windows + node budget |
| $k$ mutually commuting disjoint gates in `Seq` | $O(k)$ linear scan | $O(2^k)$ permutation e-classes | Cap window at $k \le 25$ or canonicalize DAG |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: delegate isolated 2-qubit continuous chains directly to [kak-su4-optimal-cnot-decomposition](../unitary-synthesis/kak-su4-optimal-cnot-decomposition.md) ($< 0.1$ ms exact global minimum) and long-range cross-Hadamard $T$ cancellations to [zx-phase-teleportation-t-reduction](../zx-calculus/zx-phase-teleportation-t-reduction.md), reserving e-graphs for 3-to-6-qubit discrete windows where non-monotonic bridges (`+1 CNOT` or `+4 H`) unlock cancellations.
- Tier 2 window-size and budget calibration: cap mutually commuting disjoint gates per `Seq` window at $k \le 25$ and check `max_enodes` inside the inner rewrite loop so extraction always terminates within sub-second compile budgets.
- Tier 3 cycle-extraction guard: relax e-class costs strictly with $> 10^{-12}$ improvement margins from leaf primitives upward so zero-cost identity cycles (`A <-> Seq(A, I)`) never trigger infinite recursion.

## Pitfalls and Troubleshooting

### Unbounded Associativity + Commutativity E-Node Explosion

Enabling `Seq(Seq(A, B), C) <-> Seq(A, Seq(B, C))` together with `G1 G2 <-> G2 G1` on $k$ independent single-qubit gates generates an e-class for every subset of $\{1, \dots, k\}$ ($2^k$ classes). Always enforce `max_enodes` inside the inner rewrite loop, not merely between outer iterations, so extraction runs cleanly on whatever equivalences were discovered before hitting the budget.

### Negative or Zero-Cost Cycles Breaking Naive Recursive Extraction

If every rule in a cycle carries zero added cost (such as $A \leftrightarrow \mathrm{Seq}(A, I)$ with $w(\mathrm{Seq}) = w(I) = 0$), naive top-down memoized extraction recurses infinitely (`A -> Seq(A, I) -> ...`). Bellman-Ford bottom-up relaxation initializes only from base identity and primitive-gate leaves and updates `best_node[cid]` strictly when the candidate cost improves by more than $10^{-12}$, guaranteeing a loop-free optimal witness tree.

### Unsound Floating-Point Angle Hashing in Hashcons Keys

Storing raw IEEE-754 floating-point angles inside `ENode.payload` causes `0.1 + 0.2` and equal rational rotations like 0.3 radians to land in distinct hashcons buckets because of binary rounding drift, silently breaking angle folding. Represent discrete phase multiples as exact `fractions.Fraction(p, q)` modulo 2 (multiples of $\pi$) or quantize continuous angles to integer multiples of $10^{-11}$ radians at e-node construction.

### Reopening Parameterized Symbolic Angle E-Graphs (`Symbolic RZ(alpha + beta)`)

Purely structural e-graphs treat each distinct rotation angle as a separate operator symbol and miss symbolic parameter rules like $R_z(\alpha)\,R_z(\beta) \to R_z(\alpha + \beta)$ across variable QAOA/VQE circuits. When optimizing parameterized variational templates compiled once and executed thousands of times, re-open e-class analyses [1, 3] carrying symbolic linear combinations of parameters attached to each e-class.

## Related Work

`egg` [1] pioneered fast amortized congruence closure and e-class analyses in Rust. Quartz [2] and QUESO [3] automated verified ECC rule generation for arbitrary quantum gate sets including symbolic angle rules, while MQT QCEC [4] pairs decision diagrams with rewrite equivalence checking.

Within `knowledge/quantum/`, run global linear passes ([zx-phase-teleportation-t-reduction](../zx-calculus/zx-phase-teleportation-t-reduction.md) and [commutation-dag-cnot-cancellation-and-two-qubit-resynthesis](../qubit-routing/commutation-dag-cnot-cancellation-and-two-qubit-resynthesis.md)) before slicing stubborn 3-to-6-qubit windows into e-graph saturation, delegate 2-qubit subblocks directly to [kak-su4-optimal-cnot-decomposition](../unitary-synthesis/kak-su4-optimal-cnot-decomposition.md), and use [phase-polynomial-todd-third-order-t-reduction](../exact-and-equality-saturation/phase-polynomial-todd-third-order-t-reduction.md) for cubic $\mathbb{Z}_8$ $T$-gate identities over wide Hadamard-free blocks.

## References

- [1] Max Willsey, Chandrakana Nandi, Yisu Remy Wang, Oliver Flatt, Zachary Tatlock, and Pavel Panchekha, "egg: Fast and Extensible Equality Saturation," Proceedings of the ACM on Programming Languages, Vol. 5, No. POPL, Article 23 (2021), Section 2 deferred congruence rebuilding and Section 4 e-class analyses. [arXiv:2004.03082](https://arxiv.org/abs/2004.03082); [egraphs-good/egg](https://github.com/egraphs-good/egg)
- [2] Mingkuan Xu, Zikun Li, Oded Padon, Sina Lin, Jessica Pointing, Auguste Hirth, Henry Ma, Jens Palsberg, Alex Aiken, Umut A. Acar, and Zhihao Jia, "Quartz: Superoptimization of Quantum Circuits," Proceedings of ACM PLDI, pp. 625-640 (2022), Section 4 ECC rule synthesis and Section 6 Figures 7-8 and Table 2 benchmarks. [arXiv:2204.09033](https://arxiv.org/abs/2204.09033); [quantum-compiler/quartz](https://github.com/quantum-compiler/quartz)
- [3] Amanda Xu, Abtin Molavi, Lauren Pick, Swamit Tannu, and Aws Albarghouthi, "Synthesizing Quantum-Circuit Optimizers," Proceedings of ACM PLDI (2023), QUESO symbolic parameterized rule synthesis. [arXiv:2211.09691](https://arxiv.org/abs/2211.09691)
- [4] Lukas Burgholzer and Robert Wille, "Advanced Equivalence Checking for Quantum Circuits," IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, Vol. 40, No. 9, pp. 1810-1824 (2021), decision-diagram equivalence checking. [arXiv:2004.08420](https://arxiv.org/abs/2004.08420); [cda-tum/mqt-qcec](https://github.com/cda-tum/mqt-qcec)
