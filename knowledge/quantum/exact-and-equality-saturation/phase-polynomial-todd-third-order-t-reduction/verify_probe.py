# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `phase_poly_todd.py`."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
from phase_poly_todd import (
    PhaseGate,
    optimize_hadamard_free_phase_poly,
    simulate_phase_poly_unitary,
)


def _build_parity_t_circuit(
    num_qubits: int,
    parities: Sequence[tuple[int, int]],
    tail_cnots: Sequence[tuple[int, int]],
) -> list[PhaseGate]:
    gates: list[PhaseGate] = []
    for mask, z8_k in parities:
        bits = [q for q in range(num_qubits) if (mask >> q) & 1]
        anchor = bits[0]
        for ctrl in bits[1:]:
            gates.append(("CNOT", (ctrl, anchor), 0))
        gates.append(("ZPHASE", (anchor,), z8_k))
        for ctrl in reversed(bits[1:]):
            gates.append(("CNOT", (ctrl, anchor), 0))
    for c, t in tail_cnots:
        gates.append(("CNOT", (c, t), 0))
    return gates


def run_falsification_probe() -> None:
    """Verify 14->1 T cubic Reed-Muller collapse, 11->4 T 5q subspace, and <=7 irreducibility."""
    started = time.perf_counter()

    fourteen_parities = [(mask, 1 if (mask.bit_count() & 1) else 7) for mask in range(1, 15)]
    tail_cnots = [(0, 3), (2, 1), (1, 0), (3, 2)]
    raw_14t = _build_parity_t_circuit(4, fourteen_parities, tail_cnots)
    opt_1t = optimize_hadamard_free_phase_poly(4, raw_14t)
    assert opt_1t.initial_t_count == 14
    assert opt_1t.final_t_count == 1

    prod = simulate_phase_poly_unitary(4, raw_14t).conj().T @ simulate_phase_poly_unitary(
        4, opt_1t.gates
    )
    assert abs(abs(prod[0, 0]) - 1.0) < 1e-11
    assert np.linalg.norm(prod - prod[0, 0] * np.eye(16), ord="fro") < 1e-11

    gens = [0b10001, 0b00010, 0b00100, 0b01000]
    eleven_masks = [
        (gens[0] if a & 1 else 0)
        ^ (gens[1] if a & 2 else 0)
        ^ (gens[2] if a & 4 else 0)
        ^ (gens[3] if a & 8 else 0)
        for a in range(1, 12)
    ]
    raw_11t = _build_parity_t_circuit(5, [(m, 1) for m in eleven_masks], [(4, 0), (1, 3)])
    opt_4t = optimize_hadamard_free_phase_poly(5, raw_11t)
    assert opt_4t.initial_t_count == 11
    assert opt_4t.final_t_count == 4
    prod5 = simulate_phase_poly_unitary(5, raw_11t).conj().T @ simulate_phase_poly_unitary(
        5, opt_4t.gates
    )
    assert np.linalg.norm(prod5 - prod5[0, 0] * np.eye(32), ord="fro") < 1e-11

    four_indep = _build_parity_t_circuit(4, [(1 << q, 1) for q in range(4)], [])
    assert optimize_hadamard_free_phase_poly(4, four_indep).final_t_count == 4

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Phase-polynomial TODD/RM probe passed in {elapsed_ms:.1f} ms "
        f"(14 T -> 1 T, 11 T -> 4 T, exact U==V)"
    )


if __name__ == "__main__":
    run_falsification_probe()
