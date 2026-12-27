# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""SABRE bidirectional layout, decay-weighted SWAP routing, and CNOT+SWAP 2-CNOT fusion.

Routing flow:
    logical circuit + coupling edges --> all_pairs_shortest_paths(G_chip)
                                     --> multi-seed forward/reverse _sabre_single_pass layout
                                     --> final routed pass + _expand_and_fuse_swaps
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "Gate",
    "RoutedCircuit",
    "all_pairs_shortest_paths",
    "layout_permutation_matrix",
    "sabre_compile",
    "simulate_circuit_unitary",
]

Gate = tuple[str, tuple[int, ...], float]


@dataclass(frozen=True, slots=True)
class RoutedCircuit:
    """Physical circuit produced by SABRE with explicit initial and final logical->physical maps."""

    num_physical_qubits: int
    initial_layout: tuple[int, ...]
    final_layout: tuple[int, ...]
    gates: tuple[Gate, ...]
    inserted_swaps: int
    cnot_count: int


def all_pairs_shortest_paths(
    num_vertices: int,
    undirected_edges: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Compute exact unweighted distance matrix D on an undirected coupling graph."""
    adj: list[list[int]] = [[] for _ in range(num_vertices)]
    for u, v in undirected_edges:
        adj[u].append(v)
        adj[v].append(u)
    dist = np.full((num_vertices, num_vertices), 10_000, dtype=np.int32)
    for src in range(num_vertices):
        dist[src, src] = 0
        queue: deque[int] = deque([src])
        while queue:
            cur = queue.popleft()
            for nxt in adj[cur]:
                if dist[src, nxt] > dist[src, cur] + 1:
                    dist[src, nxt] = dist[src, cur] + 1
                    queue.append(nxt)
    if np.any(dist >= 10_000):
        raise ValueError("Coupling graph is disconnected.")
    return dist


def sabre_compile(
    num_qubits: int,
    logical_gates: Sequence[Gate],
    undirected_edges: Sequence[tuple[int, int]],
    *,
    num_seeds: int = 12,
    bidirectional_rounds: int = 2,
    extended_weight: float = 0.5,
    extended_size: int = 20,
    decay_delta: float = 0.001,
) -> RoutedCircuit:
    """Run multi-seed bidirectional SABRE layout, routing, and adjacent CNOT/SWAP 2-CNOT fusion.

    Flow:
        all_pairs_shortest_paths --> per seed: forward/reverse layout discovery rounds
                                 --> final emit_gates=True pass --> _expand_and_fuse_swaps
                                 --> return minimum-CNOT RoutedCircuit across seeds

    Called when mapping logical two-qubit circuits onto restricted hardware coupling graphs.
    """
    dist = all_pairs_shortest_paths(num_qubits, undirected_edges)
    edge_set = {(min(u, v), max(u, v)) for u, v in undirected_edges}
    reversed_gates = list(reversed(logical_gates))
    rng = np.random.default_rng(2026)

    best_result: RoutedCircuit | None = None
    for seed_idx in range(num_seeds):
        layout = (
            list(range(num_qubits))
            if seed_idx == 0
            else [int(x) for x in rng.permutation(num_qubits)]
        )

        for _ in range(bidirectional_rounds):
            _, layout, _ = _sabre_single_pass(
                num_qubits,
                logical_gates,
                edge_set,
                dist,
                layout,
                emit_gates=False,
                extended_weight=extended_weight,
                extended_size=extended_size,
                decay_delta=decay_delta,
            )
            _, layout, _ = _sabre_single_pass(
                num_qubits,
                reversed_gates,
                edge_set,
                dist,
                layout,
                emit_gates=False,
                extended_weight=extended_weight,
                extended_size=extended_size,
                decay_delta=decay_delta,
            )

        init_layout = tuple(layout)
        raw_gates, end_layout, swap_count = _sabre_single_pass(
            num_qubits,
            logical_gates,
            edge_set,
            dist,
            layout,
            emit_gates=True,
            extended_weight=extended_weight,
            extended_size=extended_size,
            decay_delta=decay_delta,
        )
        fused_gates = _expand_and_fuse_swaps(raw_gates)
        cnots = sum(1 for op, _, _ in fused_gates if op == "CNOT")
        candidate = RoutedCircuit(
            num_physical_qubits=num_qubits,
            initial_layout=init_layout,
            final_layout=tuple(end_layout),
            gates=tuple(fused_gates),
            inserted_swaps=swap_count,
            cnot_count=cnots,
        )
        if best_result is None or candidate.cnot_count < best_result.cnot_count:
            best_result = candidate

    assert best_result is not None
    return best_result


def layout_permutation_matrix(num_qubits: int, layout: Sequence[int]) -> np.ndarray:
    """Return 2^n x 2^n permutation matrix mapping logical bit `l` to physical wire `layout[l]`."""
    dim = 1 << num_qubits
    perm = np.zeros((dim, dim), dtype=np.complex128)
    for basis in range(dim):
        phys_state = 0
        for log_q, phys_q in enumerate(layout):
            bit = (basis >> (num_qubits - 1 - log_q)) & 1
            phys_state |= bit << (num_qubits - 1 - phys_q)
        perm[phys_state, basis] = 1.0
    return perm


def simulate_circuit_unitary(num_qubits: int, gates: Sequence[Gate]) -> np.ndarray:
    """Contract an n-qubit {H, RZ, CNOT} circuit into its 2^n x 2^n unitary matrix."""
    tensor = np.eye(1 << num_qubits, dtype=np.complex128).reshape([2] * (2 * num_qubits))
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    cnot = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128
    ).reshape(2, 2, 2, 2)
    for op, qubits, angle in gates:
        if op == "H":
            q = qubits[0]
            tensor = np.moveaxis(np.tensordot(hadamard, tensor, axes=([1], [q])), 0, q)
        elif op == "RZ":
            q = qubits[0]
            rz = np.array(
                [[np.exp(-0.5j * angle), 0.0], [0.0, np.exp(0.5j * angle)]], dtype=np.complex128
            )
            tensor = np.moveaxis(np.tensordot(rz, tensor, axes=([1], [q])), 0, q)
        elif op == "CNOT":
            c, t = qubits
            tensor = np.tensordot(cnot, tensor, axes=([2, 3], [c, t]))
            perm = [0] * (2 * num_qubits)
            perm[c], perm[t] = 0, 1
            rem = [ax for ax in range(2 * num_qubits) if ax not in (c, t)]
            for src, dst in zip(range(2, 2 * num_qubits), rem, strict=True):
                perm[dst] = src
            tensor = np.transpose(tensor, perm)
    return tensor.reshape(1 << num_qubits, 1 << num_qubits)


def _sabre_single_pass(
    num_qubits: int,
    gates: Sequence[Gate],
    edge_set: set[tuple[int, int]],
    dist: np.ndarray,
    start_layout: list[int],
    *,
    emit_gates: bool,
    extended_weight: float,
    extended_size: int,
    decay_delta: float,
) -> tuple[list[Gate], list[int], int]:
    num_gates = len(gates)
    successors: list[list[int]] = [[] for _ in range(num_gates)]
    in_degree = [0] * num_gates
    last_on_wire = [-1] * num_qubits
    for g_idx, (_, qubits, _) in enumerate(gates):
        seen_preds: set[int] = set()
        for q in qubits:
            pred = last_on_wire[q]
            if pred != -1 and pred not in seen_preds:
                successors[pred].append(g_idx)
                in_degree[g_idx] += 1
                seen_preds.add(pred)
            last_on_wire[q] = g_idx

    pi = list(start_layout)
    inv_pi = [0] * num_qubits
    for log_q, phys_q in enumerate(pi):
        inv_pi[phys_q] = log_q

    front: list[int] = [idx for idx, deg in enumerate(in_degree) if deg == 0]
    decay = [1.0] * num_qubits
    stagnant_swaps = 0
    total_swaps = 0
    emitted: list[Gate] = []

    while front:
        executable = [
            g_idx
            for g_idx in front
            if len(gates[g_idx][1]) == 1
            or (
                min(pi[gates[g_idx][1][0]], pi[gates[g_idx][1][1]]),
                max(pi[gates[g_idx][1][0]], pi[gates[g_idx][1][1]]),
            )
            in edge_set
        ]
        if executable:
            stagnant_swaps = 0
            decay = [1.0] * num_qubits
            for g_idx in executable:
                front.remove(g_idx)
                if emit_gates:
                    op_name, qubits, angle = gates[g_idx]
                    emitted.append((op_name, tuple(pi[q] for q in qubits), angle))
                for succ in successors[g_idx]:
                    in_degree[succ] -= 1
                    if in_degree[succ] == 0:
                        front.append(succ)
            continue

        extended: list[int] = []
        bfs_q: deque[int] = deque(front)
        visited = set(front)
        while bfs_q and len(extended) < extended_size:
            cur = bfs_q.popleft()
            for succ in successors[cur]:
                if succ not in visited:
                    visited.add(succ)
                    if len(gates[succ][1]) == 2:
                        extended.append(succ)
                        if len(extended) >= extended_size:
                            break
                    bfs_q.append(succ)

        active_phys = {pi[q] for g_idx in front for q in gates[g_idx][1]}
        candidate_edges = [e for e in edge_set if e[0] in active_phys or e[1] in active_phys]

        best_edge = candidate_edges[0]
        best_score = float("inf")

        if stagnant_swaps >= 5 * num_qubits:
            target_g = min(
                front, key=lambda idx: int(dist[pi[gates[idx][1][0]], pi[gates[idx][1][1]]])
            )
            u_log, v_log = gates[target_g][1]
            for p_a, p_b in candidate_edges:
                l_a, l_b = inv_pi[p_a], inv_pi[p_b]
                pi[l_a], pi[l_b] = p_b, p_a
                d_val = float(dist[pi[u_log], pi[v_log]])
                pi[l_a], pi[l_b] = p_a, p_b
                if d_val < best_score:
                    best_score = d_val
                    best_edge = (p_a, p_b)
        else:
            inv_f = 1.0 / float(len(front))
            inv_e = extended_weight / float(max(1, len(extended)))
            for p_a, p_b in candidate_edges:
                l_a, l_b = inv_pi[p_a], inv_pi[p_b]
                pi[l_a], pi[l_b] = p_b, p_a
                f_cost = (
                    sum(int(dist[pi[gates[g][1][0]], pi[gates[g][1][1]]]) for g in front) * inv_f
                )
                e_cost = (
                    sum(int(dist[pi[gates[g][1][0]], pi[gates[g][1][1]]]) for g in extended) * inv_e
                    if extended
                    else 0.0
                )
                score = max(decay[p_a], decay[p_b]) * (f_cost + e_cost)
                pi[l_a], pi[l_b] = p_a, p_b
                if score < best_score:
                    best_score = score
                    best_edge = (p_a, p_b)

        p_a, p_b = best_edge
        l_a, l_b = inv_pi[p_a], inv_pi[p_b]
        pi[l_a], pi[l_b] = p_b, p_a
        inv_pi[p_a], inv_pi[p_b] = l_b, l_a
        total_swaps += 1
        stagnant_swaps += 1
        if total_swaps % 5 == 0:
            decay = [1.0] * num_qubits
        else:
            decay[p_a] += decay_delta
            decay[p_b] += decay_delta
        if emit_gates:
            emitted.append(("SWAP", (p_a, p_b), 0.0))

    return emitted, pi, total_swaps


def _expand_and_fuse_swaps(gates: Sequence[Gate]) -> list[Gate]:
    """Fuse adjacent CNOT+SWAP pairs into 2 CNOTs and expand remaining SWAPs to 3 CNOTs."""
    out: list[Gate] = []
    idx = 0
    while idx < len(gates):
        op, qubits, angle = gates[idx]
        if (
            idx + 1 < len(gates)
            and op == "CNOT"
            and gates[idx + 1][0] == "SWAP"
            and set(qubits) == set(gates[idx + 1][1])
        ):
            ctrl, tgt = qubits
            out.append(("CNOT", (tgt, ctrl), 0.0))
            out.append(("CNOT", (ctrl, tgt), 0.0))
            idx += 2
            continue
        if (
            idx + 1 < len(gates)
            and op == "SWAP"
            and gates[idx + 1][0] == "CNOT"
            and set(qubits) == set(gates[idx + 1][1])
        ):
            ctrl, tgt = gates[idx + 1][1]
            out.append(("CNOT", (ctrl, tgt), 0.0))
            out.append(("CNOT", (tgt, ctrl), 0.0))
            idx += 2
            continue
        if op == "SWAP":
            p0, p1 = qubits
            out.extend([("CNOT", (p0, p1), 0.0), ("CNOT", (p1, p0), 0.0), ("CNOT", (p0, p1), 0.0)])
        else:
            out.append((op, qubits, angle))
        idx += 1
    return out
