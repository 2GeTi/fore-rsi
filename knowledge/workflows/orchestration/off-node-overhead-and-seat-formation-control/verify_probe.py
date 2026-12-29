# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
"""Falsification probe for off-node orchestration overhead and seat-formation bounds."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "FormationPrescription",
    "OrchestrationSnapshot",
    "audit_overhead_and_formation",
    "run_falsification_probe",
    "simulate_merge_storm_waste",
]


@dataclass(frozen=True, slots=True)
class OrchestrationSnapshot:
    """Measured wall-clock, spend, and seat-formation counters for one workflow window."""

    wall_seconds: float
    active_eval_seconds: float
    boot_seconds: float
    node_cost: float
    off_node_cost: float
    oversight_cost: float
    eval_units: int
    explorer_slots: int
    active_merge_slots: int
    median_code_seconds: float
    median_service_seconds: float


@dataclass(frozen=True, slots=True)
class FormationPrescription:
    """Actionable seat-formation and oversight cadence adjustments."""

    boot_tax_ratio: float
    off_node_spend_ratio: float
    oversight_spend_ratio: float
    arrival_to_service_ratio: float
    recommended_merge_cap: int
    recommended_quiet_seconds: int
    alerts: tuple[str, ...]


def audit_overhead_and_formation(
    snap: OrchestrationSnapshot,
    *,
    max_boot_tax: float = 0.20,
    max_off_node_ratio: float = 0.35,
    max_oversight_ratio: float = 0.12,
    max_merge_fraction: float = 0.20,
) -> FormationPrescription:
    """Compute overhead ratios, queue load balance, and safe merge-seat bounds."""
    if snap.wall_seconds <= 0 or snap.eval_units <= 0 or snap.explorer_slots <= 0:
        raise ValueError("wall_seconds, eval_units, and explorer_slots must be positive")
    eval_total = snap.active_eval_seconds + snap.boot_seconds
    boot_tax = (snap.boot_seconds / eval_total) if eval_total > 0 else 0.0
    total_cost = snap.node_cost + snap.off_node_cost
    off_ratio = (snap.off_node_cost / total_cost) if total_cost > 0 else 0.0
    oversight_ratio = (snap.oversight_cost / total_cost) if total_cost > 0 else 0.0

    arrival_rate = snap.explorer_slots / max(snap.median_code_seconds, 1.0)
    service_rate = snap.eval_units / max(snap.median_service_seconds, 1.0)
    load_ratio = arrival_rate / service_rate

    merge_cap = max(1, min(2, int(snap.explorer_slots * max_merge_fraction)))
    quiet_seconds = max(120, int(0.55 * snap.median_service_seconds))

    alerts: list[str] = []
    if boot_tax > max_boot_tax:
        alerts.append("boot_tax_excessive")
    if off_ratio > max_off_node_ratio:
        alerts.append("off_node_overhead_high")
    if oversight_ratio > max_oversight_ratio:
        alerts.append("oversight_polling_excessive")
    if snap.active_merge_slots > merge_cap:
        alerts.append("merge_storm_risk")
    if load_ratio < 0.75:
        alerts.append("hardware_starvation_bubble")
    elif load_ratio > 1.80:
        alerts.append("queue_saturation_backlog")

    return FormationPrescription(
        boot_tax_ratio=round(boot_tax, 4),
        off_node_spend_ratio=round(off_ratio, 4),
        oversight_spend_ratio=round(oversight_ratio, 4),
        arrival_to_service_ratio=round(load_ratio, 4),
        recommended_merge_cap=merge_cap,
        recommended_quiet_seconds=quiet_seconds,
        alerts=tuple(alerts),
    )


def simulate_merge_storm_waste(
    *,
    parent_sets: list[frozenset[str]],
    promoted_superset: frozenset[str],
) -> tuple[int, int]:
    """Return `(superseded_count, surviving_count)` after `promoted_superset` lands."""
    superseded = sum(1 for pset in parent_sets if pset <= promoted_superset)
    return superseded, len(parent_sets) - superseded


def run_falsification_probe() -> None:
    """Stress-test balanced formation, merge storms, boot tax, and queue extremes."""
    # Forward invariant: healthy single-anchor majority with warm reloads and paced oversight.
    healthy = OrchestrationSnapshot(
        wall_seconds=36000.0,
        active_eval_seconds=28000.0,
        boot_seconds=3200.0,
        node_cost=720.0,
        off_node_cost=280.0,
        oversight_cost=75.0,
        eval_units=1,
        explorer_slots=8,
        active_merge_slots=1,
        median_code_seconds=4800.0,
        median_service_seconds=660.0,
    )
    ok_res = audit_overhead_and_formation(healthy)
    assert ok_res.alerts == (), f"Expected zero alerts on healthy regime, got {ok_res.alerts}"
    assert ok_res.recommended_merge_cap == 1
    assert 300 <= ok_res.recommended_quiet_seconds <= 420

    # Counterexample 1: pre-tuning merge storm + excessive oversight polling (17.45%) + boot tax.
    storm = OrchestrationSnapshot(
        wall_seconds=40320.0,
        active_eval_seconds=25400.0,
        boot_seconds=7600.0,
        node_cost=400.0,
        off_node_cost=319.73,
        oversight_cost=125.61,
        eval_units=1,
        explorer_slots=10,
        active_merge_slots=6,
        median_code_seconds=4500.0,
        median_service_seconds=750.0,
    )
    storm_res = audit_overhead_and_formation(storm)
    for expected in (
        "boot_tax_excessive",
        "off_node_overhead_high",
        "oversight_polling_excessive",
        "merge_storm_risk",
    ):
        assert expected in storm_res.alerts, f"Missing expected alert {expected}: {storm_res}"

    # Counterexample 2: subset-merge supersession when 6 concurrent merges overlap a 5-parent trunk.
    queued_merges = [
        frozenset({"p1", "p2"}),
        frozenset({"p1", "p3"}),
        frozenset({"p1", "p2", "p3"}),
        frozenset({"p2", "p3", "p4"}),
        frozenset({"p1", "p4", "p5"}),
        frozenset({"p1", "p6"}),
    ]
    superseded, surviving = simulate_merge_storm_waste(
        parent_sets=queued_merges,
        promoted_superset=frozenset({"p1", "p2", "p3", "p4", "p5"}),
    )
    assert superseded == 5 and surviving == 1

    # Counterexample 3: hardware starvation bubble vs severe queue saturation.
    starved = audit_overhead_and_formation(
        OrchestrationSnapshot(
            wall_seconds=10000.0,
            active_eval_seconds=4000.0,
            boot_seconds=400.0,
            node_cost=400.0,
            off_node_cost=100.0,
            oversight_cost=30.0,
            eval_units=2,
            explorer_slots=2,
            active_merge_slots=1,
            median_code_seconds=3600.0,
            median_service_seconds=600.0,
        )
    )
    assert "hardware_starvation_bubble" in starved.alerts

    saturated = audit_overhead_and_formation(
        OrchestrationSnapshot(
            wall_seconds=10000.0,
            active_eval_seconds=8500.0,
            boot_seconds=500.0,
            node_cost=400.0,
            off_node_cost=100.0,
            oversight_cost=30.0,
            eval_units=1,
            explorer_slots=12,
            active_merge_slots=1,
            median_code_seconds=1800.0,
            median_service_seconds=750.0,
        )
    )
    assert "queue_saturation_backlog" in saturated.alerts

    # Boundary guard: invalid non-positive resources raise ValueError.
    try:
        audit_overhead_and_formation(
            OrchestrationSnapshot(0.0, 10.0, 1.0, 1.0, 1.0, 0.1, 1, 1, 0, 100.0, 100.0)
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError on non-positive wall_seconds")


if __name__ == "__main__":
    run_falsification_probe()
    print("verify_probe: ok (off-node-overhead-and-seat-formation-control)")
