<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# SABRE Bidirectional Layout and Decay-Weighted Routing Minimize Topology SWAP Overhead Without Exponential Search

Mapping an arbitrary quantum circuit onto a restricted physical coupling graph is NP-complete, and exact $A^*$ layer search [4] blows up in memory and runtime past 10 to 15 qubits. SABRE (SWAP-based Bidirectional heuristic search) [1] pairs a decay-weighted two-tier lookahead heuristic with forward-reverse circuit traversal to jointly optimize initial qubit placement and `SWAP` insertion in $O(N_{\text{gates}} \cdot |E_{\text{chip}}|)$ time, while post-routing two-qubit fusion absorbs adjacent `CNOT + SWAP` pairs from 4 CNOTs down to 2 CNOTs.

## Background and Motivation

Superconducting and neutral-atom processors restrict two-qubit gates to sparse hardware coupling graphs $G_{\text{chip}} = (V, E)$ such as heavy-hex lattices, rings, or 2D grids. Whenever a logical gate acts on logical qubits $(q_i, q_j)$ currently seated on non-adjacent physical qubits $(\pi(q_i), \pi(q_j)) \notin E$, the compiler must insert `SWAP` chains along $G_{\text{chip}}$ until the two logical qubits become neighbors. Each `SWAP` expands into 3 CNOTs, so naive shortest-path routing from an identity initial layout `[0, 1, ..., n-1]` routinely triples or quadruples total CNOT count.

Two failure modes cripple simpler greedy routers. First, picking an initial layout using only the very first DAG layer places qubits myopically and pays massive `SWAP` penalties halfway through the circuit. Second, scoring candidate `SWAP` gates strictly by immediate front-layer distance reduction can bounce two qubits back and forth or serialize `SWAP` chains on one wire, ballooning circuit depth.

## Applicability

Use SABRE bidirectional layout plus decay-weighted routing whenever compiling circuits onto restricted hardware connectivity graphs (heavy-hex, 2D grid, ring, or custom competition topologies):

```text
Logical DAG + G_chip --> All-pairs shortest paths D --> Fwd/Rev SABRE layout --> Routing + CNOT-SWAP fusion
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: time-reversal bidirectional layout discovery, two-tier front-plus-extended lookahead energy, multiplicative qubit-decay anti-oscillation [1], and 4-to-2 `CNOT + SWAP` absorption hold across all undirected hardware coupling graphs.
- Tier 2 recalibrated parameters: run 16 to 64 random seeds across 2 forward-reverse cycles with $W_{\text{ext}} \in [0.3, 0.6]$, $|E_{\text{ext}}| = 20$, and $\Delta_{\text{decay}} = 0.001$ [2, 3]; replace unweighted hop distance $D$ with $-\ln(1 - \epsilon_e)^3$ Dijkstra weights when heterogeneous coupler error rates are scored.
- Tier 3 boundary and verifier specifics: remap terminal measurement bit indices to $\pi_{\text{final}}(q_{\text{log}})$ (or append boundary restoration `SWAP` chains if an equivalence checker demands $U_{\text{phys}} \propto U_{\text{logical}}$ with fixed identity wire order).

## Principles and Analysis

### All-Pairs Distance Matrix and Two-Tier Lookahead Energy

Precompute the unweighted all-pairs shortest-path matrix $D \in \mathbb{N}^{|V| \times |V|}$ on the undirected physical coupling graph $G_{\text{chip}} = (V, E)$ via breadth-first search from each physical vertex. Let $\pi: \{0, \dots, n - 1\} \to V$ denote the current injective mapping from logical qubits to physical qubits. Partition unexecuted two-qubit gates in the circuit dependency DAG into two sets:

1. The front layer $F$, containing all unexecuted two-qubit gates whose DAG predecessors have all executed.
2. The extended lookahead set $E_{\text{ext}}$, containing up to $|E_{\text{ext}}| = K$ (typically $K = 20$) immediate two-qubit DAG successors of $F$.

Whenever $F$ contains any gate $g = (q_u, q_v)$ whose mapped endpoints already sit on a hardware edge $(\pi(q_u), \pi(q_v)) \in E$, execute $g$ immediately, advance $F$, and re-check without inserting any `SWAP`. When no gate in $F$ is executable, restrict candidate physical swaps $e = (p_a, p_b) \in E$ to edges touching at least one physical qubit active in $F$.

### Decay-Weighted Heuristic Cost Function

Let $\pi^{(e)}$ denote the trial mapping obtained from $\pi$ by swapping the logical occupants of physical qubits $p_a$ and $p_b$. Maintain per-physical-qubit decay multipliers $\mathrm{decay}[p] \ge 1.0$ initialized to $1.0$, incremented by $\Delta_{\text{decay}} = 0.001$ whenever physical qubit $p$ participates in an inserted `SWAP`, and reset to $1.0$ every $R = 5$ swaps or when a logical gate executes [1, 2]. Score each candidate edge $e = (p_a, p_b)$ via:

$$
H(e) = \max(\mathrm{decay}[p_a], \mathrm{decay}[p_b]) \left[ \frac{1}{|F|} \sum_{(u, v) \in F} D[\pi^{(e)}(u), \pi^{(e)}(v)] + \frac{W_{\text{ext}}}{\max(1, |E_{\text{ext}}|)} \sum_{(u, v) \in E_{\text{ext}}} D[\pi^{(e)}(u), \pi^{(e)}(v)] \right]
$$

Here $W_{\text{ext}} \in [0, 1]$ (default $0.5$) weights lookahead gates below immediate front-layer gates so future interactions break ties among equally good immediate moves without starving $F$ of progress. The multiplicative decay factor penalizes recently swapped physical qubits, spreading `SWAP` operations across disjoint edges in parallel and preventing livelock oscillations when $E_{\text{ext}}$ pulls opposite to $F$. To guarantee finite termination even in adversarial symmetric graphs, if $5 |V|$ consecutive `SWAP` steps fail to execute any gate in $F$, temporarily route the closest pair in $F$ greedily along its shortest path in $D$.

### Time-Reversal Symmetry for Bidirectional Initial Layout Discovery

Because an undirected coupling graph $G_{\text{chip}}$ is invariant under time reversal, the final physical mapping $\pi_{\text{final}}$ reached at the end of routing the forward circuit $C_{\text{fwd}}$ provides a globally informed initial mapping for the reversed circuit $C_{\text{rev}}$ (formed by reversing the gate list):

```text
Random pi_0 --[route C_fwd]--> pi_1 --[route C_rev]--> pi_2 --[route C_fwd]--> routed circuit
```

During layout discovery passes (`modify_circuit=False`), the forward pass pulls late-interacting qubits together into $\pi_1$, and `C_rev` propagates early-circuit constraints back into $\pi_2$ while retaining global cluster locality [1]. Running $S$ random seeds (typically 8 to 32) for 2 forward-reverse cycles and picking the seed whose final forward pass emits the fewest total CNOTs [3] eliminates initial-layout myopia in linear time.

### Local `CNOT + SWAP` Peephole Absorption and Directed Edges

Expanding an inserted $\mathrm{SWAP}_{p_0, p_1}$ naively emits 3 alternating CNOTs: $\mathrm{CNOT}_{p_0, p_1}\,\mathrm{CNOT}_{p_1, p_0}\,\mathrm{CNOT}_{p_0, p_1}$. Whenever that swap lands immediately before or after a CNOT on the same pair $(p_0, p_1)$, choosing the matching 3-CNOT swap orientation cancels two adjacent identical CNOTs via $\mathrm{CNOT}_{p_0, p_1}^2 = I_4$. Writing unitary operators in right-to-left matrix-multiplication order (so $\mathrm{CNOT}_{p_0, p_1}$ acts on the state first, followed by $\mathrm{SWAP}_{p_0, p_1}$):

$$
\mathrm{SWAP}_{p_0, p_1}\,\mathrm{CNOT}_{p_0, p_1} = \mathrm{CNOT}_{p_0, p_1}\,\mathrm{CNOT}_{p_1, p_0}
$$

In left-to-right circuit execution order, executing $\mathrm{CNOT}(p_0, p_1)$ then $\mathrm{SWAP}(p_0, p_1)$ therefore reduces to executing $\mathrm{CNOT}(p_1, p_0)$ followed by $\mathrm{CNOT}(p_0, p_1)$, shrinking every adjacent pair from 4 CNOTs down to 2 CNOTs. When the physical hardware enforces unidirectional edges, synthesize the reverse direction via $(H \otimes H)\,\mathrm{CNOT}_{p_0, p_1}\,(H \otimes H) = \mathrm{CNOT}_{p_1, p_0}$ without adding extra two-qubit gates.

## Method and Implementation

Upstream SABRE engines in Qiskit and BQSKit are indexed in [code_refs.md](./sabre-bidirectional-swap-routing/code_refs.md). The companion directory packages the multi-seed bidirectional SABRE layout and decay-weighted router in [sabre_router.py](./sabre-bidirectional-swap-routing/sabre_router.py) alongside its permutation-adjusted $2^5 \times 2^5$ unitary equivalence and zero-SWAP isomorphism probe in [verify_probe.py](./sabre-bidirectional-swap-routing/verify_probe.py). The core heuristic below evaluates the decay-weighted two-tier lookahead energy $H(e)$ and fuses adjacent `CNOT + SWAP` pairs into two CNOTs:

```python
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Gate = tuple[str, tuple[int, ...], float]


def sabre_edge_energy(
    edge: tuple[int, int],
    *,
    front_pairs: Sequence[tuple[int, int]],
    extended_pairs: Sequence[tuple[int, int]],
    layout: Sequence[int],
    decay: Sequence[float],
    dist: np.ndarray,
    extended_weight: float = 0.5,
) -> float:
    """Compute decay-weighted front + extended lookahead shortest-path energy after swapping `edge`."""
    p_a, p_b = edge
    trial = [p_b if p == p_a else (p_a if p == p_b else p) for p in layout]
    front_cost = sum(int(dist[trial[u], trial[v]]) for u, v in front_pairs) / max(
        1, len(front_pairs)
    )
    ext_cost = (
        extended_weight
        * sum(int(dist[trial[u], trial[v]]) for u, v in extended_pairs)
        / max(1, len(extended_pairs))
        if extended_pairs
        else 0.0
    )
    return max(decay[p_a], decay[p_b]) * (front_cost + ext_cost)


def expand_and_fuse_swaps(gates: Sequence[Gate]) -> list[Gate]:
    """Collapse adjacent CNOT+SWAP pairs to 2 CNOTs and expand isolated SWAPs to 3 CNOTs."""
    out: list[Gate] = []
    idx = 0
    while idx < len(gates):
        op, qs, ang = gates[idx]
        if (
            idx + 1 < len(gates)
            and {op, gates[idx + 1][0]} == {"CNOT", "SWAP"}
            and set(qs) == set(gates[idx + 1][1])
        ):
            c, t = qs if op == "CNOT" else gates[idx + 1][1]
            pair = [(t, c), (c, t)] if op == "CNOT" else [(c, t), (t, c)]
            out.extend([("CNOT", pair[0], 0.0), ("CNOT", pair[1], 0.0)])
            idx += 2
            continue
        if op == "SWAP":
            out.extend([("CNOT", qs, 0.0), ("CNOT", (qs[1], qs[0]), 0.0), ("CNOT", qs, 0.0)])
        else:
            out.append((op, qs, ang))
        idx += 1
    return out
```

Run the standalone falsification probe to confirm permutation-adjusted unitary equality $P_{\text{final}}^\dagger U_{\text{phys}} P_{\text{init}} = U_{\text{logical}}$, two-qubit CNOT savings over identity-layout greedy routing, and zero-SWAP discovery on permuted linear-chain circuits:

```bash
python3 knowledge/quantum/qubit-routing/sabre-bidirectional-swap-routing/verify_probe.py
```

## Experimental Setup

Li, Ding, and Xie [1] evaluated SABRE on the 20-qubit IBM Q Tokyo chip across QFT, Grover, BV, and RevLib benchmarks against Zulehner, Paler, and Wille's $A^*$ search router [4], checking both gate overhead and compilation time. Production implementations in Qiskit [3] and BQSKit [2] share the exact defaults $W_{\text{ext}} = 0.5$, $|E_{\text{ext}}| = 20$, and $\Delta_{\text{decay}} = 0.001$.

### Baseline Credibility and Conditional Premises

Two hidden benchmark premises affect SABRE leaderboard comparisons. First, standard SABRE [1] assumes homogeneous two-qubit gate error across every hardware edge. On real superconducting devices where edge error rates span an order of magnitude ($3 \times 10^{-3}$ on healthy couplers versus $4 \times 10^{-2}$ on degraded TLS couplers), unweighted hop distance $D[p_i, p_j]$ routes straight across noisy couplers; replace unweighted BFS with Dijkstra shortest paths weighted by $-\ln(1 - \epsilon_e)^3$ when physical fidelity is scored. Second, SABRE leaves `initial_layout` distinct from `final_layout` by default. If a leaderboard verifier checks $U_{\text{phys}} \propto U_{\text{logical}}$ without accepting boundary layout metadata headers or explicit classical measurement bit remapping, omitting boundary restoration `SWAP` gates fails equivalence outright.

## Results and Boundaries

Across restricted topologies, bidirectional layout plus decay lookahead matches or outperforms exponential $A^*$ layer search at orders-of-magnitude lower compile latency:

| Circuit Regime | $A^*$ Layer Search [4] | 1-Pass Identity-Layout Greedy | Multi-Seed Bidirectional SABRE [1, 3] | Compile Time Scaling |
| --- | --- | --- | --- | --- |
| Isomorphic hidden subgraph (5q probe) | 0 SWAPs | 3 to 5 SWAPs | 0 SWAPs | $<2$ ms |
| 16-20q RevLib / QFT (Table 2 [1]) | Reference CNOTs (up to >1 hour / OOM) | +45% to +110% CNOTs | -10% avg gates, -11% depth vs $A^*$ | $10^3\times$ to $10^5\times$ faster |
| Adjacent `CNOT + SWAP` pairs | 4 CNOTs unmerged | 4 CNOTs unmerged | 2 CNOTs (or $\le 3$ with KAK) | Linear post-pass |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: use multi-seed SABRE (32 to 128 seeds) plus post-routing 2-qubit KAK consolidation everywhere above 8 qubits, and reserve exact SMT/SAT or integer-programming routers [5, 6] strictly for small symmetric subblocks ($n \le 8$ and $< 20$ two-qubit gates).
- Tier 2 lookahead stability bounds: keep $W_{\text{ext}} \in [0.3, 0.6]$ alongside a $5|V|$ stagnant-swap shortest-path fallback latch so cyclic heavy-hex or $2 \times 2$ loops never livelock between front-layer and extended-set pulls.
- Tier 3 layout-permutation contract: verify whether the target runtime accepts logical-to-physical wire metadata (`initial_layout` and `final_layout`) before eliding boundary restoration swaps.

## Pitfalls and Troubleshooting

### Reversing `CNOT + SWAP` Fusion Order

In left-to-right circuit execution, executing $\mathrm{CNOT}(c, t)$ followed by $\mathrm{SWAP}(c, t)$ maps $|c, t\rangle \mapsto |t \oplus c, c\rangle$, which equals executing $\mathrm{CNOT}(t, c)$ followed by $\mathrm{CNOT}(c, t)$ (whose right-to-left matrix product is $\mathrm{CNOT}_{c, t}\,\mathrm{CNOT}_{t, c}$). Emitting the two CNOTs in the opposite execution order instead realizes $\mathrm{SWAP}(c, t)$ followed by $\mathrm{CNOT}(c, t)$ ($|c, t\rangle \mapsto |t, c \oplus t\rangle$), corrupting every subsequent gate on both wires. Always verify fusion rules with the permutation-adjusted unitary check $P_{\text{final}}^\dagger U_{\text{phys}} P_{\text{init}} = U_{\text{logical}}$.

### Forgetting Final Classical Measurement Remapping

When a circuit ends with `MEASURE q_log -> c[q_log]`, physical qubit $\pi_{\text{final}}(q_{\text{log}})$ holds logical qubit $q_{\text{log}}$'s final state. Emitting `MEASURE q_phys -> c[q_phys]` permutes bitstrings in shot histograms even though the internal state vector was routed cleanly. Always remap measurement targets via `MEASURE pi_final[q_log] -> c[q_log]`.

### Livelock Without Decay Reset or Fallback Escape

Setting `extended_weight >= 1.0` on cyclic graphs (2x2 squares or heavy-hex loops) lets four future gates in $E_{\text{ext}}$ pull two front-layer qubits apart right after $F$ pulled them one step closer, oscillating forever if `stagnant_swaps` lacks a shortest-path escape latch. Keep $W_{\text{ext}} \in [0.3, 0.6]$ and retain the $5 |V|$ deadlock fallback.

### Reopening Commutation-Aware Routing (`Sabre + CommutingBlocks`)

Standard SABRE treats the input DAG dependency order as fixed. On QAOA, Trotterized Ising/chemistry Hamiltonians, or phase-polynomial blocks where dozens of $R_{ZZ}$ or diagonal gates mutually commute, fixed DAG edges manufacture artificial `SWAP` detours. Re-open commutation-block routing (`qiskit/transpiler/passes/routing/commuting_2q_gate_routing/`) so the router dynamically reorders commuting two-qubit gates to match whichever pairs are currently adjacent on $G_{\text{chip}}$.

## Related Work

Zulehner, Paler, and Wille [4] formulated layer-by-layer $A^*$ routing, while Tan and Cong [5] encoded optimal depth and SWAP routing into SMT/SAT for small circuits. Nannicini et al. [6] and Qiskit's `SabreLayout` [3] extended routing with integer-programming baselines, multi-trial parallel workers, and VF2 subgraph isomorphism pre-checks that detect zero-SWAP embeddings deterministically before running heuristic swaps.

Within `knowledge/quantum/`, simplify non-adjacent gates before and after routing with [commutation-dag-cnot-cancellation-and-two-qubit-resynthesis](../qubit-routing/commutation-dag-cnot-cancellation-and-two-qubit-resynthesis.md), consolidate any 4-CNOT post-routing two-qubit runs down to $\le 3$ CNOTs using [kak-su4-optimal-cnot-decomposition](../unitary-synthesis/kak-su4-optimal-cnot-decomposition.md), and pair with [zx-phase-teleportation-t-reduction](../zx-calculus/zx-phase-teleportation-t-reduction.md) to shrink $T$-gates beforehand without disturbing pre-routed connectivity.

## References

- [1] Gushu Li, Yufei Ding, and Yuan Xie, "Tackling the Qubit Mapping Problem for NISQ-Era Quantum Devices," Proceedings of ACM ASPLOS, pp. 1001-1014 (2019), Section 3 Equation 3 decay heuristic, Section 4 bidirectional layout, and Table 2 evaluation. [arXiv:1809.02573](https://arxiv.org/abs/1809.02573); [DOI: 10.1145/3297858.3304023](https://doi.org/10.1145/3297858.3304023)
- [2] BQSKit Generalized SABRE Layout and Routing Engine (`GeneralizedSabreAlgorithm.forward_pass`, lines 110-265). [BQSKit/bqskit@9324d64a (sabre.py)](https://github.com/BQSKit/bqskit/blob/9324d64a/bqskit/passes/mapping/sabre.py); [layout/sabre.py](https://github.com/BQSKit/bqskit/blob/9324d64a/bqskit/passes/mapping/layout/sabre.py); [routing/sabre.py](https://github.com/BQSKit/bqskit/blob/9324d64a/bqskit/passes/mapping/routing/sabre.py)
- [3] Qiskit Multi-Trial SABRE Layout and SWAP Passes (`SabreLayout` and `SabreSwap`). [Qiskit/qiskit@941bd1a3 (sabre_layout.py)](https://github.com/Qiskit/qiskit/blob/941bd1a3/qiskit/transpiler/passes/layout/sabre_layout.py); [sabre_swap.py](https://github.com/Qiskit/qiskit/blob/941bd1a3/qiskit/transpiler/passes/routing/sabre_swap.py)
- [4] Alwin Zulehner, Alexandru Paler, and Robert Wille, "An Efficient Methodology for Mapping Quantum Circuits to the IBM QX Architectures," IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, Vol. 38, No. 7, pp. 1226-1236 (2019), layer-by-layer $A^*$ search baseline. [arXiv:1712.04722](https://arxiv.org/abs/1712.04722)
- [5] Bochen Tan and Jason Cong, "Optimal Layout Synthesis for Quantum Computing," Proceedings of IEEE/ACM ICCAD (2020), OLSQ SMT/SAT optimal small-circuit router. [arXiv:2007.15671](https://arxiv.org/abs/2007.15671)
- [6] Giacomo Nannicini, Lev S. Bishop, Oktay Günlük, and Petar Jurcevic, "Optimal qubit assignment and routing via integer programming," ACM Transactions on Quantum Computing, Vol. 4, No. 1, Article 7 (2022). [arXiv:2106.06446](https://arxiv.org/abs/2106.06446)
