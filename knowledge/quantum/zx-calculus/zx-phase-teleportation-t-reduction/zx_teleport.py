# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure Python ZX-calculus phase teleportation compiler reducing non-Clifford T-count.

Compilation flow:
    input {H, CNOT, RZ} circuit --> phase_teleport_optimize
                                --> ZXTeleportGraph.from_circuit & _to_graph_like
                                --> fixed point: [spider/id | lcomp | pivot | boundary_pivot]*
                                                 + [gadget_pivot | merge_phase_gadgets]
                                --> emit original H/CNOT skeleton with teleported RZ angles
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "Gate",
    "ZXTeleportGraph",
    "is_clifford_phase",
    "phase_teleport_optimize",
]

Gate = tuple[str, tuple[int, ...], Fraction]


def phase_teleport_optimize(num_qubits: int, gates: Sequence[Gate]) -> list[Gate]:
    """Reduce non-Clifford `RZ` gate count while keeping every `H` and `CNOT` gate untouched.

    Flow:
        ZXTeleportGraph.from_circuit --> _to_graph_like
          +-> inner loop: _spider_and_id_simp | _local_complementation_simp
                          | _pauli_pivot_simp | _boundary_pivot_simp
          +-- outer step: _gadget_pivot_simp | _merge_phase_gadgets_simp (repeat until false)
          --> rewrite original RZ slots from teleported master_phases (drop 0-angle identities)

    Called on ancilla-free `{H, CNOT, RZ}` circuits where `RZ` angles are rational multiples
    of `pi`. Returns a new `list[Gate]` preserving $U^\\dagger V = e^{i\\phi} I$ and 100% of
    input two-qubit gate positions without mutating `gates`.
    """
    graph = ZXTeleportGraph.from_circuit(num_qubits, gates)
    _to_graph_like(graph)
    while True:
        while (
            _spider_and_id_simp(graph)
            or _local_complementation_simp(graph)
            or _pauli_pivot_simp(graph)
            or _boundary_pivot_simp(graph)
        ):
            pass
        if not (_gadget_pivot_simp(graph) or _merge_phase_gadgets_simp(graph)):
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


def is_clifford_phase(phase: Fraction) -> bool:
    """Return `True` when `phase * pi` is an integer multiple of `pi / 2`."""
    return (phase % 2).denominator <= 2


@dataclass(slots=True)
class ZXTeleportGraph:
    """Scratch graph-like ZX-diagram owning symbolic phase-slot forwarding back to input gates."""

    _vertex_kind: dict[int, str] = field(default_factory=dict)
    _phase: dict[int, Fraction] = field(default_factory=dict)
    _neighbors: dict[int, dict[int, str]] = field(default_factory=dict)
    _inputs: list[int] = field(default_factory=list)
    _outputs: list[int] = field(default_factory=list)
    _next_vertex_id: int = 0
    _phase_slot: dict[int, int] = field(default_factory=dict)
    _phase_sign: dict[int, int] = field(default_factory=dict)
    _master_phases: dict[int, Fraction] = field(default_factory=dict)
    _phantom_slot: dict[int, tuple[int, int]] = field(default_factory=dict)

    @classmethod
    def from_circuit(cls, num_qubits: int, gates: Sequence[Gate]) -> ZXTeleportGraph:
        """Translate a `{H, CNOT, RZ}` gate sequence into an initial tracked ZX-diagram."""
        graph = cls()
        wire_frontier: list[int] = []
        for _ in range(num_qubits):
            boundary_in = graph.add_vertex("B")
            spider_in = graph.add_vertex("Z")
            graph.add_edge(boundary_in, spider_in, "S")
            graph._inputs.append(boundary_in)
            wire_frontier.append(spider_in)

        for gate_index, (op_name, qubits, angle) in enumerate(gates):
            if op_name == "H":
                qubit = qubits[0]
                spider = graph.add_vertex("Z")
                graph.add_edge(wire_frontier[qubit], spider, "H")
                wire_frontier[qubit] = spider
            elif op_name == "RZ":
                qubit = qubits[0]
                spider = graph.add_vertex("Z", angle)
                graph._phase_slot[spider] = gate_index
                graph._phase_sign[gate_index] = 1
                graph._master_phases[gate_index] = angle % 2
                graph.add_edge(wire_frontier[qubit], spider, "S")
                wire_frontier[qubit] = spider
            elif op_name == "CNOT":
                control, target = qubits
                control_spider = graph.add_vertex("Z")
                target_spider = graph.add_vertex("Z")
                target_out = graph.add_vertex("Z")
                graph.add_edge(wire_frontier[control], control_spider, "S")
                graph.add_edge(wire_frontier[target], target_spider, "H")
                graph.add_edge(control_spider, target_spider, "H")
                graph.add_edge(target_spider, target_out, "H")
                wire_frontier[control] = control_spider
                wire_frontier[target] = target_out
            else:
                raise ValueError(f"Unsupported primitive gate {op_name!r}.")

        for qubit in range(num_qubits):
            boundary_out = graph.add_vertex("B")
            graph.add_edge(wire_frontier[qubit], boundary_out, "S")
            graph._outputs.append(boundary_out)
        return graph

    # ---- Read-only graph & master-table queries ----

    def teleported_angle(self, gate_index: int) -> Fraction:
        """Return updated phase multiple in `[0, 2)` for original circuit `gate_index`."""
        return self._master_phases[gate_index] % 2

    def boundary_vertices(self) -> list[int]:
        """Return all input and output boundary vertex IDs."""
        return [*self._inputs, *self._outputs]

    def boundary_neighbors(self, vid: int) -> list[int]:
        """Return boundary vertices adjacent to `vid`."""
        return [nbr for nbr in self._neighbors[vid] if self._vertex_kind[nbr] == "B"]

    # ---- Graph & phase-slot mutations ----

    def add_vertex(self, kind: str, angle: Fraction = Fraction(0)) -> int:
        """Insert a `'Z'` spider or `'B'` boundary carrying `angle * pi`."""
        vid = self._next_vertex_id
        self._next_vertex_id += 1
        self._vertex_kind[vid] = kind
        self._phase[vid] = angle % 2
        self._neighbors[vid] = {}
        return vid

    def remove_vertex(self, vid: int) -> None:
        """Delete `vid` and detach all incident edges and active slot pointers."""
        for nbr in list(self._neighbors.get(vid, ())):
            self._neighbors[nbr].pop(vid, None)
        self._neighbors.pop(vid, None)
        self._vertex_kind.pop(vid, None)
        self._phase.pop(vid, None)
        self._phase_slot.pop(vid, None)

    def add_edge(self, u: int, v: int, edge_kind: str) -> None:
        """Add simple (`'S'`) or Hadamard (`'H'`) edge while enforcing Hopf and self-loop laws."""
        if u == v:
            if edge_kind == "H":
                self._phase[u] = (self._phase[u] + Fraction(1)) % 2
            return
        existing = self._neighbors[u].get(v)
        if existing is None:
            self._neighbors[u][v] = edge_kind
            self._neighbors[v][u] = edge_kind
        elif existing == edge_kind == "H":
            del self._neighbors[u][v], self._neighbors[v][u]
        elif existing == edge_kind == "S":
            return
        else:
            del self._neighbors[u][v], self._neighbors[v][u]
            self._phase[u] = (self._phase[u] + Fraction(1)) % 2
            self._neighbors[u][v] = "S"
            self._neighbors[v][u] = "S"

    def swap_phase_slot(self, first_v: int, second_v: int) -> None:
        """Exchange tracked circuit phase-slot pointers between `first_v` and `second_v`."""
        first_slot = self._phase_slot.pop(first_v, None)
        second_slot = self._phase_slot.pop(second_v, None)
        if first_slot is not None:
            self._phase_slot[second_v] = first_slot
        if second_slot is not None:
            self._phase_slot[first_v] = second_slot

    def negate_tracked_sign(self, vid: int) -> None:
        """Flip tracked sign multiplier `m_i -> -m_i` when an X-gate commutes onto leaf `vid`."""
        slot = self._phase_slot.get(vid)
        if slot is not None:
            self._phase_sign[slot] *= -1

    def fuse_tracked_slots(self, keep_v: int, drop_v: int) -> None:
        """Teleport `drop_v`'s master phase into `keep_v`, maintaining phantom Clifford slots."""
        if keep_v not in self._phase_slot or drop_v not in self._phase_slot:
            if drop_v in self._phase_slot and keep_v not in self._phase_slot:
                self._phase_slot[keep_v] = self._phase_slot.pop(drop_v)
            return
        slot_keep = self._phase_slot[keep_v]
        slot_drop = self._phase_slot[drop_v]
        if slot_keep == slot_drop:
            return
        phase_keep = self._master_phases[slot_keep]
        phase_drop = self._master_phases[slot_drop]
        sign_keep = self._phase_sign[slot_keep]
        sign_drop = self._phase_sign[slot_drop]

        if is_clifford_phase(phase_drop):
            if slot_drop not in self._phantom_slot:
                return
            slot_drop, saved_sign = self._phantom_slot[slot_drop]
            sign_drop *= saved_sign
            phase_drop = self._master_phases[slot_drop]

        if is_clifford_phase(phase_keep):
            if slot_keep in self._phantom_slot:
                forwarded_slot, saved_sign = self._phantom_slot[slot_keep]
                sign_keep *= saved_sign
                self._phase_sign[slot_keep] = sign_keep
                combined = (
                    (phase_keep + phase_drop)
                    if (sign_keep * sign_drop == 1)
                    else (phase_keep - phase_drop)
                )
                if is_clifford_phase(combined):
                    del self._phantom_slot[slot_keep]
                slot_keep = forwarded_slot
                phase_keep = self._master_phases[slot_keep]
            else:
                self._phase_sign[slot_keep] = 1
                self._phantom_slot[slot_keep] = (slot_drop, sign_drop)
                self._phase_sign[slot_drop] = sign_drop
                return

        updated = (
            (phase_keep + phase_drop)
            if (sign_keep * sign_drop == 1)
            else (phase_keep - phase_drop)
        )
        self._master_phases[slot_keep] = updated % 2
        self._master_phases[slot_drop] = Fraction(0)
        self._phase_sign[slot_drop] = 1


def _is_pauli_phase(phase: Fraction) -> bool:
    """Return `True` when `phase * pi` is an integer multiple of `pi`."""
    return (phase % 2) in (Fraction(0), Fraction(1))


def _to_graph_like(graph: ZXTeleportGraph) -> None:
    """Establish strict graph-like invariants: interior Z-spiders, H-edges, <=1 boundary/spider."""
    _spider_and_id_simp(graph)
    for boundary in graph.boundary_vertices():
        nbr, edge_kind = next(iter(graph._neighbors[boundary].items()))
        if graph._vertex_kind[nbr] == "B":
            z1, z2, z3 = graph.add_vertex("Z"), graph.add_vertex("Z"), graph.add_vertex("Z")
            del graph._neighbors[boundary][nbr], graph._neighbors[nbr][boundary]
            graph.add_edge(boundary, z1, "S")
            graph.add_edge(z1, z2, "H")
            graph.add_edge(z2, z3, "H")
            graph.add_edge(z3, nbr, edge_kind)
        elif edge_kind == "H":
            z_pad = graph.add_vertex("Z")
            del graph._neighbors[boundary][nbr], graph._neighbors[nbr][boundary]
            graph.add_edge(boundary, z_pad, "S")
            graph.add_edge(z_pad, nbr, "H")

    for vid in list(graph._vertex_kind):
        if graph._vertex_kind.get(vid) != "Z":
            continue
        for extra_b in graph.boundary_neighbors(vid)[:-1]:
            edge_kind = graph._neighbors[vid].pop(extra_b)
            graph._neighbors[extra_b].pop(vid)
            if edge_kind == "S":
                z1, z2 = graph.add_vertex("Z"), graph.add_vertex("Z")
                graph.add_edge(extra_b, z1, "S")
                graph.add_edge(z1, z2, "H")
                graph.add_edge(z2, vid, "H")
            else:
                z_pad = graph.add_vertex("Z")
                graph.add_edge(extra_b, z_pad, "S")
                graph.add_edge(z_pad, vid, "H")
    _spider_and_id_simp(graph)


def _spider_and_id_simp(graph: ZXTeleportGraph) -> bool:
    """Fuse simple-edge-connected Z-spiders and remove degree-2 phaseless identity spiders."""
    changed = False
    while True:
        step_changed = False
        for u in list(graph._vertex_kind):
            if graph._vertex_kind.get(u) != "Z":
                continue
            simple_targets = [
                v
                for v, ek in graph._neighbors[u].items()
                if ek == "S" and graph._vertex_kind[v] == "Z"
            ]
            if not simple_targets:
                continue
            v = simple_targets[0]
            graph.fuse_tracked_slots(u, v)
            graph._phase[u] = (graph._phase[u] + graph._phase[v]) % 2
            incident = [(w, ek) for w, ek in list(graph._neighbors[v].items()) if w != u]
            graph.remove_vertex(v)
            for w, ek in incident:
                graph.add_edge(u, w, ek)
            step_changed = changed = True
            break
        if step_changed:
            continue

        for v in list(graph._vertex_kind):
            if (
                graph._vertex_kind.get(v) != "Z"
                or graph._phase[v] != 0
                or len(graph._neighbors[v]) != 2
            ):
                continue
            (left_n, left_e), (right_n, right_e) = list(graph._neighbors[v].items())
            if graph._vertex_kind[left_n] == "B" and graph._vertex_kind[right_n] == "B":
                continue
            graph.remove_vertex(v)
            graph.add_edge(left_n, right_n, "S" if left_e == right_e else "H")
            step_changed = changed = True
            break
        if not step_changed:
            break
    return changed


def _local_complementation_simp(graph: ZXTeleportGraph) -> bool:
    """Eliminate interior proper Clifford (`+-pi/2`) Z-spiders via neighborhood complementation."""
    changed = False
    while True:
        target = next(
            (
                v
                for v, kind in graph._vertex_kind.items()
                if kind == "Z"
                and is_clifford_phase(graph._phase[v])
                and not _is_pauli_phase(graph._phase[v])
                and all(
                    graph._vertex_kind[n] == "Z" and ek == "H"
                    for n, ek in graph._neighbors[v].items()
                )
            ),
            None,
        )
        if target is None:
            break
        ring = list(graph._neighbors[target])
        angle = graph._phase[target]
        for nbr in ring:
            graph._phase[nbr] = (graph._phase[nbr] - angle) % 2
        for idx_a in range(len(ring)):
            for idx_b in range(idx_a + 1, len(ring)):
                graph.add_edge(ring[idx_a], ring[idx_b], "H")
        graph.remove_vertex(target)
        changed = True
    return changed


def _apply_pivot(
    graph: ZXTeleportGraph,
    left_v: int,
    right_v: int,
    left_bounds: list[int],
    right_bounds: list[int],
) -> None:
    """Complement tripartite neighborhoods `(U, V, W)` and remove interior pivot pair."""
    graph.swap_phase_slot(left_v, right_v)
    exclusive_left = set(graph._neighbors[left_v]) - {right_v} - set(left_bounds)
    exclusive_right = set(graph._neighbors[right_v]) - {left_v} - set(right_bounds)
    shared = exclusive_left & exclusive_right
    exclusive_left -= shared
    exclusive_right -= shared

    for nbr in shared:
        graph._phase[nbr] = (graph._phase[nbr] + Fraction(1)) % 2
    if graph._phase[left_v]:
        for nbr in exclusive_right | shared:
            graph._phase[nbr] = (graph._phase[nbr] + graph._phase[left_v]) % 2
    if graph._phase[right_v]:
        for nbr in exclusive_left | shared:
            graph._phase[nbr] = (graph._phase[nbr] + graph._phase[right_v]) % 2

    left_edge = graph._neighbors[left_v].pop(left_bounds[0]) if left_bounds else None
    if left_bounds:
        graph._neighbors[left_bounds[0]].pop(left_v)
    right_edge = graph._neighbors[right_v].pop(right_bounds[0]) if right_bounds else None
    if right_bounds:
        graph._neighbors[right_bounds[0]].pop(right_v)

    for u in exclusive_left:
        for w in exclusive_right | shared:
            graph.add_edge(u, w, "H")
    for u in exclusive_right:
        for w in shared:
            graph.add_edge(u, w, "H")

    to_delete: set[int] = set()
    if left_bounds:
        graph.add_edge(right_v, left_bounds[0], "H" if left_edge == "S" else "S")
    else:
        to_delete.add(right_v)
    if right_bounds:
        graph.add_edge(left_v, right_bounds[0], "H" if right_edge == "S" else "S")
    else:
        to_delete.add(left_v)
    for vid in to_delete:
        graph.remove_vertex(vid)


def _pauli_pivot_simp(graph: ZXTeleportGraph) -> bool:
    """Eliminate connected pairs of Pauli (`0` or `pi`) spiders with at most one boundary."""
    changed = False
    while True:
        match = None
        for v, kind in graph._vertex_kind.items():
            if kind != "Z" or not _is_pauli_phase(graph._phase[v]):
                continue
            v_bounds = graph.boundary_neighbors(v)
            if len(v_bounds) > 1 or any(
                graph._neighbors[v][n] != "H"
                for n in graph._neighbors[v]
                if graph._vertex_kind[n] == "Z"
            ):
                continue
            for w, ek in graph._neighbors[v].items():
                if (
                    ek != "H"
                    or graph._vertex_kind[w] != "Z"
                    or not _is_pauli_phase(graph._phase[w])
                ):
                    continue
                w_bounds = graph.boundary_neighbors(w)
                if len(v_bounds) + len(w_bounds) <= 1 and all(
                    graph._neighbors[w][n] == "H"
                    for n in graph._neighbors[w]
                    if graph._vertex_kind[n] == "Z"
                ):
                    match = (v, w, v_bounds, w_bounds)
                    break
            if match:
                break
        if not match:
            break
        _apply_pivot(graph, *match)
        changed = True
    return changed


def _boundary_pivot_simp(graph: ZXTeleportGraph) -> bool:
    """Gadgetize a boundary-adjacent non-Pauli spider so an interior Pauli neighbor can pivot."""
    for v, kind in list(graph._vertex_kind.items()):
        if kind != "Z" or not _is_pauli_phase(graph._phase[v]) or graph.boundary_neighbors(v):
            continue
        if any(
            graph._vertex_kind[n] != "Z"
            or graph._neighbors[v][n] != "H"
            or len(graph._neighbors[n]) == 1
            for n in graph._neighbors[v]
        ):
            continue
        for w in list(graph._neighbors[v]):
            w_bounds = graph.boundary_neighbors(w)
            if len(w_bounds) != 1 or _is_pauli_phase(graph._phase[w]):
                continue
            if any(
                graph._neighbors[w][n] != "H"
                for n in graph._neighbors[w]
                if graph._vertex_kind[n] == "Z"
            ):
                continue
            leaf = graph.add_vertex("Z", graph._phase[w])
            axel = graph.add_vertex("Z", Fraction(0))
            graph._phase[w] = Fraction(0)
            graph.swap_phase_slot(w, leaf)
            graph.add_edge(w, axel, "H")
            graph.add_edge(axel, leaf, "H")
            _apply_pivot(graph, v, w, [], w_bounds)
            return True
    return False


def _gadget_pivot_simp(graph: ZXTeleportGraph) -> bool:
    """Gadgetize an interior non-Pauli spider by pivoting against an adjacent Pauli spider."""
    for v, kind in list(graph._vertex_kind.items()):
        if kind != "Z" or not _is_pauli_phase(graph._phase[v]) or graph.boundary_neighbors(v):
            continue
        if any(
            graph._vertex_kind[n] != "Z"
            or graph._neighbors[v][n] != "H"
            or len(graph._neighbors[n]) == 1
            for n in graph._neighbors[v]
        ):
            continue
        for w in list(graph._neighbors[v]):
            if (
                _is_pauli_phase(graph._phase[w])
                or graph.boundary_neighbors(w)
                or len(graph._neighbors[w]) == 1
            ):
                continue
            if any(
                graph._vertex_kind[n] != "Z" or graph._neighbors[w][n] != "H"
                for n in graph._neighbors[w]
            ):
                continue
            leaf = graph.add_vertex("Z", graph._phase[w])
            graph._phase[w] = Fraction(0)
            graph.swap_phase_slot(w, leaf)
            graph.add_edge(leaf, w, "S")
            _apply_pivot(graph, v, w, [], [leaf])
            return True
    return False


def _merge_phase_gadgets_simp(graph: ZXTeleportGraph) -> bool:
    """Commute axel `pi` phases onto leaves and fuse phase gadgets sharing identical target sets."""
    parity_groups: dict[frozenset[int], list[tuple[int, int]]] = {}
    claimed_axels: set[int] = set()
    for leaf, kind in list(graph._vertex_kind.items()):
        if (
            kind != "Z"
            or is_clifford_phase(graph._phase[leaf])
            or len(graph._neighbors[leaf]) != 1
        ):
            continue
        axel, ek = next(iter(graph._neighbors[leaf].items()))
        if (
            ek != "H"
            or graph._vertex_kind[axel] != "Z"
            or not _is_pauli_phase(graph._phase[axel])
        ):
            continue
        if axel in claimed_axels or graph.boundary_neighbors(axel):
            continue
        targets = frozenset(n for n in graph._neighbors[axel] if n != leaf)
        if targets and all(graph._vertex_kind[t] == "Z" for t in targets):
            claimed_axels.add(axel)
            parity_groups.setdefault(targets, []).append((axel, leaf))

    changed = False
    for group in parity_groups.values():
        if len(group) == 1:
            axel, leaf = group[0]
            if graph._phase[axel] == Fraction(1):
                graph._phase[axel] = Fraction(0)
                graph._phase[leaf] = (-graph._phase[leaf]) % 2
                graph.negate_tracked_sign(leaf)
                changed = True
            continue

        total_phase = Fraction(0)
        for axel, leaf in group:
            if graph._phase[axel] == Fraction(1):
                graph._phase[axel] = Fraction(0)
                graph._phase[leaf] = (-graph._phase[leaf]) % 2
                graph.negate_tracked_sign(leaf)
            total_phase = (total_phase + graph._phase[leaf]) % 2

        keep_axel, keep_leaf = group[-1]
        graph._phase[keep_axel] = Fraction(0)
        graph._phase[keep_leaf] = total_phase
        for drop_axel, drop_leaf in group[:-1]:
            graph.fuse_tracked_slots(keep_leaf, drop_leaf)
            graph.remove_vertex(drop_leaf)
            graph.remove_vertex(drop_axel)
        changed = True
    return changed
