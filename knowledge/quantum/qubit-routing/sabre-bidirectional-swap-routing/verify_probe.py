# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `sabre_router.py`."""

from __future__ import annotations

import time

import numpy as np
from sabre_router import (
    Gate,
    layout_permutation_matrix,
    sabre_compile,
    simulate_circuit_unitary,
)


def run_falsification_probe() -> None:
    """Verify permutation-adjusted unitary equivalence, CNOT+SWAP fusion, and 0-SWAP recovery."""
    started = time.perf_counter()

    line_edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
    logical_circuit: list[Gate] = [
        ("H", (0,), 0.0),
        ("CNOT", (0, 4), 0.0),
        ("RZ", (4,), 0.45),
        ("CNOT", (4, 1), 0.0),
        ("CNOT", (0, 3), 0.0),
        ("H", (2,), 0.0),
        ("CNOT", (3, 1), 0.0),
        ("RZ", (1,), -0.7),
        ("CNOT", (4, 0), 0.0),
        ("CNOT", (2, 4), 0.0),
    ]

    naive_routed = sabre_compile(
        5, logical_circuit, line_edges, num_seeds=1, bidirectional_rounds=0
    )
    opt_routed = sabre_compile(5, logical_circuit, line_edges, num_seeds=12, bidirectional_rounds=2)

    edge_set = {(min(u, v), max(u, v)) for u, v in line_edges}
    for op, qubits, _ in opt_routed.gates:
        if op == "CNOT":
            assert (min(qubits[0], qubits[1]), max(qubits[0], qubits[1])) in edge_set

    u_logical = simulate_circuit_unitary(5, logical_circuit)
    u_phys = simulate_circuit_unitary(5, opt_routed.gates)
    p_init = layout_permutation_matrix(5, opt_routed.initial_layout)
    p_final = layout_permutation_matrix(5, opt_routed.final_layout)
    u_recovered = p_final.conj().T @ u_phys @ p_init
    err = np.linalg.norm(u_logical.conj().T @ u_recovered - np.eye(32), ord="fro")
    assert err < 1e-11
    assert opt_routed.cnot_count < naive_routed.cnot_count

    zero_swap_logical: list[Gate] = [
        ("CNOT", (3, 1), 0.0),
        ("CNOT", (1, 4), 0.0),
        ("CNOT", (4, 0), 0.0),
        ("CNOT", (0, 2), 0.0),
        ("CNOT", (4, 1), 0.0),
    ]
    naive_perm = sabre_compile(
        5, zero_swap_logical, line_edges, num_seeds=1, bidirectional_rounds=0
    )
    opt_perm = sabre_compile(5, zero_swap_logical, line_edges, num_seeds=16, bidirectional_rounds=2)
    assert naive_perm.inserted_swaps > 0
    assert opt_perm.inserted_swaps == 0

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"SABRE routing probe passed in {elapsed_ms:.1f} ms "
        f"(5q line CNOTs: naive={naive_routed.cnot_count} -> bidir+fused={opt_routed.cnot_count})"
    )


if __name__ == "__main__":
    run_falsification_probe()
