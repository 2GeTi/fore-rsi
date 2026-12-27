# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Quantum circuit e-graph equality saturation escaping greedy peephole local minima.

Saturation flow:
    gate sequence --> CircuitEGraph Seq term --> batched quantum rewrites + deferred rebuild()
                  --> Bellman-Ford min-cost circuit extraction under max_enodes cap
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "CircuitEGraph",
    "ENode",
    "Gate",
    "greedy_peephole_baseline",
    "saturate_quantum_window",
    "simulate_symbolic_unitary",
]

Gate = tuple[str, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class ENode:
    """Canonicalized e-node: ('ID', ()), ('GATE', (op, q0, ...)), or ('SEQ', (), (left, right))."""

    kind: str
    payload: tuple[int | str, ...]
    children: tuple[int, ...] = ()


class CircuitEGraph:
    """Minimal e-graph with union-find, hashconsing, and deferred congruence rebuild."""

    __slots__ = ("_classes", "_memo", "_parent", "_pending_merges")

    def __init__(self) -> None:
        self._parent: list[int] = []
        self._classes: dict[int, set[ENode]] = {}
        self._memo: dict[ENode, int] = {}
        self._pending_merges: list[int] = []

    @property
    def num_enodes(self) -> int:
        """Return total active e-nodes across all canonical equivalence classes."""
        return sum(len(nodes) for nodes in self._classes.values())

    @property
    def num_eclasses(self) -> int:
        """Return active canonical equivalence class count."""
        return len(self._classes)

    def find(self, class_id: int) -> int:
        """Return path-compressed canonical representative ID of `class_id`."""
        root = class_id
        while self._parent[root] != root:
            root = self._parent[root]
        cur = class_id
        while cur != root:
            nxt = self._parent[cur]
            self._parent[cur] = root
            cur = nxt
        return root

    def canonicalize(self, node: ENode) -> ENode:
        """Rewrite `node.children` to their current canonical e-class IDs."""
        if not node.children:
            return node
        return ENode(node.kind, node.payload, tuple(self.find(c) for c in node.children))

    def add(self, node: ENode) -> int:
        """Hashcons `node` into its existing e-class or allocate a fresh singleton e-class."""
        canon = self.canonicalize(node)
        existing = self._memo.get(canon)
        if existing is not None:
            return self.find(existing)
        new_id = len(self._parent)
        self._parent.append(new_id)
        self._classes[new_id] = {canon}
        self._memo[canon] = new_id
        return new_id

    def merge(self, id_a: int, id_b: int) -> int:
        """Union equivalence classes `id_a` and `id_b` without deleting any e-nodes."""
        root_a, root_b = self.find(id_a), self.find(id_b)
        if root_a == root_b:
            return root_a
        if len(self._classes[root_a]) < len(self._classes[root_b]):
            root_a, root_b = root_b, root_a
        self._parent[root_b] = root_a
        self._classes[root_a].update(self._classes.pop(root_b))
        self._pending_merges.append(root_a)
        return root_a

    def rebuild(self) -> None:
        """Restore upward hashcons congruence closure across all merged e-classes."""
        while self._pending_merges:
            self._pending_merges.clear()
            new_memo: dict[ENode, int] = {}
            rebuilt_classes: dict[int, set[ENode]] = {cid: set() for cid in self._classes}
            for cid, nodes in list(self._classes.items()):
                root = self.find(cid)
                for node in list(nodes):
                    canon = self.canonicalize(node)
                    rebuilt_classes[root].add(canon)
                    prev = new_memo.get(canon)
                    if prev is not None and self.find(prev) != root:
                        self.merge(prev, root)
                    else:
                        new_memo[canon] = root
            final_classes: dict[int, set[ENode]] = {}
            for cid, nodes in rebuilt_classes.items():
                if not nodes:
                    continue
                root = self.find(cid)
                final_classes.setdefault(root, set()).update({self.canonicalize(n) for n in nodes})
            self._classes = final_classes
            self._memo = {node: cid for cid, nodes in final_classes.items() for node in nodes}

    def extract_lowest_cost(self, root_id: int) -> list[Gate]:
        """Extract minimum-cost gate list from `root_id` via Bellman-Ford relaxation."""
        target = self.find(root_id)
        costs: dict[int, float] = {}
        best_node: dict[int, ENode] = {}

        def node_weight(node: ENode) -> float:
            if node.kind in ("ID", "SEQ"):
                return 0.0
            return 10.0 if str(node.payload[0]) == "CNOT" else 1.0

        changed = True
        while changed:
            changed = False
            for cid, nodes in self._classes.items():
                for node in nodes:
                    if any(self.find(ch) not in costs for ch in node.children):
                        continue
                    total = node_weight(node) + sum(costs[self.find(ch)] for ch in node.children)
                    if cid not in costs or total + 1e-12 < costs[cid]:
                        costs[cid] = total
                        best_node[cid] = node
                        changed = True

        def flatten(cid: int) -> list[Gate]:
            chosen = best_node[self.find(cid)]
            if chosen.kind == "ID":
                return []
            if chosen.kind == "GATE":
                return [(str(chosen.payload[0]), tuple(int(q) for q in chosen.payload[1:]))]
            return [*flatten(chosen.children[0]), *flatten(chosen.children[1])]

        return flatten(target)


def saturate_quantum_window(
    gates: Sequence[Gate],
    *,
    max_iters: int = 8,
    max_enodes: int = 4_000,
) -> tuple[list[Gate], int]:
    """Optimize a bounded gate window via equality saturation under `max_enodes`.

    Flow:
        build Seq expression tree --> loop <= max_iters: _apply_quantum_rewrites_once + rebuild()
                                  --> stop at fixed point or max_enodes --> extract_lowest_cost
    """
    eg = CircuitEGraph()
    id_cls = eg.add(ENode("ID", ()))
    if not gates:
        return [], eg.num_enodes

    cur = eg.add(ENode("GATE", (gates[0][0], *gates[0][1])))
    for op, qs in gates[1:]:
        g_cls = eg.add(ENode("GATE", (op, *qs)))
        cur = eg.add(ENode("SEQ", (), (cur, g_cls)))

    has_hadamard = any(op == "H" for op, _ in gates)
    for _ in range(max_iters):
        if eg.num_enodes >= max_enodes:
            break
        before_nodes = eg.num_enodes
        before_classes = eg.num_eclasses
        _apply_quantum_rewrites_once(
            eg,
            id_cls,
            max_enodes=max_enodes,
            enable_hadamard_bridge=has_hadamard,
        )
        eg.rebuild()
        if eg.num_enodes == before_nodes and eg.num_eclasses == before_classes:
            break

    return eg.extract_lowest_cost(cur), eg.num_enodes


def greedy_peephole_baseline(gates: Sequence[Gate]) -> list[Gate]:
    """Strictly cost-nonincreasing greedy baseline rejecting +4H or 2->3 CNOT expansions."""
    cur = list(gates)
    changed = True
    while changed:
        changed = False
        idx = 0
        nxt: list[Gate] = []
        while idx < len(cur):
            if (
                idx + 1 < len(cur)
                and cur[idx] == cur[idx + 1]
                and cur[idx][0] in ("H", "X", "Z", "CNOT")
            ):
                changed = True
                idx += 2
                continue
            nxt.append(cur[idx])
            idx += 1
        cur = nxt
    return cur


def simulate_symbolic_unitary(num_qubits: int, gates: Sequence[Gate]) -> np.ndarray:
    """Contract a discrete {H, X, Z, CNOT} gate list into its 2^n x 2^n unitary matrix."""
    tensor = np.eye(1 << num_qubits, dtype=np.complex128).reshape([2] * (2 * num_qubits))
    had = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    x_g = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    z_g = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    cnot = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128
    ).reshape(2, 2, 2, 2)
    for op, qs in gates:
        if op in ("H", "X", "Z"):
            mat = had if op == "H" else (x_g if op == "X" else z_g)
            tensor = np.moveaxis(np.tensordot(mat, tensor, axes=([1], [qs[0]])), 0, qs[0])
        elif op == "CNOT":
            c, tg = qs
            tensor = np.tensordot(cnot, tensor, axes=([2, 3], [c, tg]))
            perm = [0] * (2 * num_qubits)
            perm[c], perm[tg] = 0, 1
            rem = [ax for ax in range(2 * num_qubits) if ax not in (c, tg)]
            for src, dst in zip(range(2, 2 * num_qubits), rem, strict=True):
                perm[dst] = src
            tensor = np.transpose(tensor, perm)
    return tensor.reshape(1 << num_qubits, 1 << num_qubits)


def _gates_commute_symbolic(g1: tuple[int | str, ...], g2: tuple[int | str, ...]) -> bool:
    op1, qs1 = str(g1[0]), tuple(int(x) for x in g1[1:])
    op2, qs2 = str(g2[0]), tuple(int(x) for x in g2[1:])
    shared = set(qs1) & set(qs2)
    if not shared:
        return True
    for w in shared:
        ax1 = (
            "Z"
            if (op1 == "Z" or (op1 == "CNOT" and w == qs1[0]))
            else ("X" if (op1 == "X" or (op1 == "CNOT" and w == qs1[1])) else "B")
        )
        ax2 = (
            "Z"
            if (op2 == "Z" or (op2 == "CNOT" and w == qs2[0]))
            else ("X" if (op2 == "X" or (op2 == "CNOT" and w == qs2[1])) else "B")
        )
        if ax1 == "B" or ax2 == "B" or ax1 != ax2:
            return False
    return True


def _apply_quantum_rewrites_once(
    eg: CircuitEGraph,
    id_cls: int,
    *,
    max_enodes: int,
    enable_hadamard_bridge: bool = True,
) -> None:
    snapshot = [(cid, list(nodes)) for cid, nodes in eg._classes.items()]
    gate_of_class: dict[int, list[tuple[int | str, ...]]] = {}
    seq_of_class: dict[int, list[tuple[int, int]]] = {}
    for cid, nodes in snapshot:
        for n in nodes:
            if n.kind == "GATE":
                gate_of_class.setdefault(cid, []).append(n.payload)
            elif n.kind == "SEQ":
                seq_of_class.setdefault(cid, []).append(
                    (eg.find(n.children[0]), eg.find(n.children[1]))
                )

    id_root = eg.find(id_cls)
    merges: list[tuple[int, int]] = []

    for cid, seq_pairs in seq_of_class.items():
        if eg.num_enodes >= max_enodes:
            break
        for left_c, right_c in seq_pairs:
            if eg.num_enodes >= max_enodes:
                break
            if left_c == id_root:
                merges.append((cid, right_c))
            if right_c == id_root:
                merges.append((cid, left_c))

            for a_c, b_c in seq_of_class.get(left_c, ()):
                bc = eg.add(ENode("SEQ", (), (b_c, right_c)))
                merges.append((cid, eg.add(ENode("SEQ", (), (a_c, bc)))))
            for b_c, c_c in seq_of_class.get(right_c, ()):
                ab = eg.add(ENode("SEQ", (), (left_c, b_c)))
                merges.append((cid, eg.add(ENode("SEQ", (), (ab, c_c)))))

            for g1 in gate_of_class.get(left_c, ()):
                for g2 in gate_of_class.get(right_c, ()):
                    if g1 == g2 and g1[0] in ("H", "X", "Z", "CNOT"):
                        merges.append((cid, id_root))
                        continue
                    if _gates_commute_symbolic(g1, g2):
                        c1 = eg.add(ENode("GATE", g2))
                        c2 = eg.add(ENode("GATE", g1))
                        merges.append((cid, eg.add(ENode("SEQ", (), (c1, c2)))))
                    if g1[0] == "CNOT" and g2[0] == "CNOT" and g1[2] == g2[1] and g1[1] != g2[2]:
                        a, b, c = int(g1[1]), int(g1[2]), int(g2[2])
                        g_bc = eg.add(ENode("GATE", ("CNOT", b, c)))
                        g_ac = eg.add(ENode("GATE", ("CNOT", a, c)))
                        g_ab = eg.add(ENode("GATE", ("CNOT", a, b)))
                        s1 = eg.add(ENode("SEQ", (), (g_bc, g_ac)))
                        merges.append((cid, eg.add(ENode("SEQ", (), (s1, g_ab)))))

    if enable_hadamard_bridge:
        for cid, g_list in gate_of_class.items():
            if eg.num_enodes >= max_enodes:
                break
            for g in g_list:
                if g[0] == "CNOT":
                    t_wire, c_wire = int(g[1]), int(g[2])
                    hc = eg.add(ENode("GATE", ("H", c_wire)))
                    ht = eg.add(ENode("GATE", ("H", t_wire)))
                    flipped = eg.add(ENode("GATE", ("CNOT", c_wire, t_wire)))
                    h_pair = eg.add(ENode("SEQ", (), (hc, ht)))
                    left_half = eg.add(ENode("SEQ", (), (h_pair, flipped)))
                    merges.append((cid, eg.add(ENode("SEQ", (), (left_half, h_pair)))))

    for class_a, class_b in merges:
        eg.merge(class_a, class_b)
