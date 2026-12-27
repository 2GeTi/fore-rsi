# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `circuit_egraph.py`."""

from __future__ import annotations

import time

import numpy as np
from circuit_egraph import (
    Gate,
    greedy_peephole_baseline,
    saturate_quantum_window,
    simulate_symbolic_unitary,
)


def run_falsification_probe() -> None:
    """Verify 3-wire CNOT commutator escape, Hadamard-flip escape, and max_enodes bounding."""
    started = time.perf_counter()

    triangle_trap: list[Gate] = [
        ("CNOT", (0, 1)),
        ("CNOT", (1, 2)),
        ("CNOT", (0, 1)),
        ("CNOT", (0, 2)),
        ("CNOT", (1, 2)),
    ]
    greedy_tri = greedy_peephole_baseline(triangle_trap)
    sat_tri, nodes_tri = saturate_quantum_window(triangle_trap, max_iters=6, max_enodes=3_500)
    assert len(greedy_tri) == 5
    assert sum(1 for op, _ in sat_tri if op == "CNOT") <= 1
    assert np.allclose(
        simulate_symbolic_unitary(3, triangle_trap),
        simulate_symbolic_unitary(3, sat_tri),
    )

    hadamard_trap: list[Gate] = [
        ("H", (0,)),
        ("H", (1,)),
        ("CNOT", (0, 1)),
        ("H", (0,)),
        ("H", (1,)),
        ("CNOT", (1, 0)),
    ]
    greedy_had = greedy_peephole_baseline(hadamard_trap)
    sat_had, _ = saturate_quantum_window(hadamard_trap, max_iters=7, max_enodes=3_000)
    assert len(greedy_had) == 6
    assert len(sat_had) == 0
    assert np.allclose(
        simulate_symbolic_unitary(2, hadamard_trap),
        simulate_symbolic_unitary(2, sat_had),
    )

    long_commuting: list[Gate] = [("H", (q % 5,)) for q in range(12)]
    sat_capped, capped_nodes = saturate_quantum_window(long_commuting, max_iters=8, max_enodes=600)
    assert capped_nodes < 2_500
    assert np.allclose(
        simulate_symbolic_unitary(5, long_commuting),
        simulate_symbolic_unitary(5, sat_capped),
    )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"E-graph saturation probe passed in {elapsed_ms:.1f} ms "
        f"(triangle 5->0 CNOTs in {nodes_tri} e-nodes; H-flip 6->0 gates)"
    )


if __name__ == "__main__":
    run_falsification_probe()
