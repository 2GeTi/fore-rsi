# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `epistemic_foraging.py`."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
from epistemic_foraging import (
    BottleneckPatch,
    estimate_snowball_recall_gain,
    evaluate_probe_severity,
    select_proactive_scouting_targets,
)


def _apply_rotation_2d(theta: float, *, invert_sign_bug: bool = False) -> np.ndarray:
    angle = -theta if invert_sign_bug else theta
    c, s = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def run_falsification_probe() -> None:
    """Verify Pirolli-Charnov scouting gates, snowball isomorphism recall, and Mayo probe severity."""
    started = time.perf_counter()

    # Case 1: Dominant uncovered bottlenecks trigger bounded top-2 scouting once, then deduplicate;
    # offline mode and well-covered or fast-advancing local regimes stay at zero-token sleep.
    patches = (
        BottleneckPatch("paged_kv_gather", sink_share=0.52, primary_coverage=0.10),
        BottleneckPatch("allreduce_overlap", sink_share=0.28, primary_coverage=0.15),
        BottleneckPatch("cli_arg_parsing", sink_share=0.03, primary_coverage=0.0),
        BottleneckPatch("already_stocked_norm", sink_share=0.40, primary_coverage=0.92),
    )
    first_wake = select_proactive_scouting_targets(
        patches,
        trigger_signature="opening:profile-sha1",
        completed_signatures=(),
        network_open=True,
        recent_local_gain_rate=0.01,
        scout_cost_threshold=0.05,
        max_targets=2,
    )
    assert first_wake.should_scout
    assert [name for name, _ in first_wake.selected_targets] == [
        "paged_kv_gather",
        "allreduce_overlap",
    ]

    # Duplicate signature or offline sandbox suppresses wake immediately (zero polling burn).
    dup_wake = select_proactive_scouting_targets(
        patches,
        trigger_signature="opening:profile-sha1",
        completed_signatures=("opening:profile-sha1",),
        network_open=True,
        recent_local_gain_rate=0.01,
    )
    assert not dup_wake.should_scout

    offline_wake = select_proactive_scouting_targets(
        patches,
        trigger_signature="opening:profile-sha2",
        completed_signatures=(),
        network_open=False,
        recent_local_gain_rate=0.0,
    )
    assert not offline_wake.should_scout

    # Case 2: Cross-disciplinary isomorphism foraging recovers primitives invisible to literal search.
    corpus = {
        "quantum_circuits": frozenset({"peephole_clifford"}),
        "compiler_egraphs": frozenset({"equality_saturation", "semilattice_analysis"}),
        "eda_logic_synthesis": frozenset({"sat_exact_window", "phase_polynomial_parity"}),
    }
    needed = frozenset({"peephole_clifford", "equality_saturation", "sat_exact_window"})
    lit_recall, iso_recall = estimate_snowball_recall_gain(
        corpus,
        literal_discipline="quantum_circuits",
        isomorphic_disciplines=("compiler_egraphs", "eda_logic_synthesis"),
        relevant_primitives=needed,
    )
    assert lit_recall < 0.35
    assert iso_recall == 1.0

    # Case 3: Mayo severity exposes why symmetric smoke probes fail (`theta = 0` or `pi` passes
    # inverted-sign bug -> Severity = 0.0) while asymmetric + boundary probes achieve Severity = 1.0.
    valid_impls: tuple[Callable[[float], np.ndarray], ...] = (
        lambda th: _apply_rotation_2d(th, invert_sign_bug=False),
    )
    flawed_mutants: tuple[Callable[[float], np.ndarray], ...] = (
        lambda th: _apply_rotation_2d(th, invert_sign_bug=True),
        lambda _th: np.eye(2, dtype=np.float64),
    )

    def weak_symmetric_smoke_probe(fn: Callable[[float], np.ndarray]) -> bool:
        mat = fn(0.0)
        return mat.shape == (2, 2) and bool(np.allclose(mat @ mat.T, np.eye(2)))

    def severe_asymmetric_probe(fn: Callable[[float], np.ndarray]) -> bool:
        theta = 0.41
        mat = fn(theta)
        expected_vec = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
        actual_vec = mat @ np.array([1.0, 0.0], dtype=np.float64)
        return bool(
            np.allclose(mat @ mat.T, np.eye(2)) and np.allclose(actual_vec, expected_vec, atol=1e-9)
        )

    smoke_pass, smoke_sev = evaluate_probe_severity(
        weak_symmetric_smoke_probe,
        valid_candidates=valid_impls,
        flawed_mutants=flawed_mutants,
    )
    assert smoke_pass == 1.0 and smoke_sev == 0.0

    severe_pass, severe_sev = evaluate_probe_severity(
        severe_asymmetric_probe,
        valid_candidates=valid_impls,
        flawed_mutants=flawed_mutants,
    )
    assert severe_pass == 1.0 and severe_sev == 1.0

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(f"Epistemic foraging & Mayo severity probe passed in {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    run_falsification_probe()
