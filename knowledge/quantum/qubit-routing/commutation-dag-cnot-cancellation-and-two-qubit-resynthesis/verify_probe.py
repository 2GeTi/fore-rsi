# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `commutation_kak_opt.py`."""

from __future__ import annotations

import time

import numpy as np
from commutation_kak_opt import Gate, optimize_commutation_and_2q_blocks, simulate_circuit


def run_falsification_probe() -> None:
    """Verify cascaded non-adjacent CNOT/1q cancellation, 2q KAK merge, and anti-commutation."""
    started = time.perf_counter()

    tangled: list[Gate] = [
        ("CNOT", (0, 1), 0.0),
        ("RZ", (0,), 0.6),
        ("CNOT", (0, 2), 0.0),
        ("RX", (1,), -0.4),
        ("CNOT", (3, 1), 0.0),
        ("RZ", (0,), -0.6),
        ("RX", (1,), 0.4),
        ("CNOT", (3, 1), 0.0),
        ("CNOT", (0, 1), 0.0),
        ("CNOT", (2, 3), 0.0),
        ("RY", (2,), 0.35),
        ("CNOT", (3, 2), 0.0),
        ("RZ", (3,), -0.8),
        ("CNOT", (2, 3), 0.0),
        ("RY", (3,), 0.5),
        ("CNOT", (3, 2), 0.0),
        ("CNOT", (2, 3), 0.0),
        ("RZ", (2,), 0.25),
        ("CNOT", (3, 2), 0.0),
    ]
    res = optimize_commutation_and_2q_blocks(4, tangled, consolidate_2q_kak=True)
    assert res.initial_cnots == 11
    assert res.after_commutation_cnots == 7
    assert res.final_cnots <= 4
    prod = simulate_circuit(4, tangled).conj().T @ simulate_circuit(4, res.gates)
    assert abs(abs(prod[0, 0]) - 1.0) < 1e-10
    assert np.linalg.norm(prod - prod[0, 0] * np.eye(16), ord="fro") < 1e-10

    non_commuting: list[Gate] = [
        ("CNOT", (0, 1), 0.0),
        ("CNOT", (1, 2), 0.0),
        ("CNOT", (0, 1), 0.0),
    ]
    res_nc = optimize_commutation_and_2q_blocks(3, non_commuting, consolidate_2q_kak=False)
    assert res_nc.final_cnots == 3
    prod_nc = simulate_circuit(3, non_commuting).conj().T @ simulate_circuit(3, res_nc.gates)
    assert np.linalg.norm(prod_nc - prod_nc[0, 0] * np.eye(8), ord="fro") < 1e-11

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Commutation-DAG probe passed in {elapsed_ms:.1f} ms "
        f"(CNOTs: {res.initial_cnots} -> {res.after_commutation_cnots} "
        f"[comm] -> {res.final_cnots} [KAK])"
    )


if __name__ == "__main__":
    run_falsification_probe()
