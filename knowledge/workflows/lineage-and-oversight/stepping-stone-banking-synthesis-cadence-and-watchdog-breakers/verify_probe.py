# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
"""Falsification probe for stepping-stone banking, synthesis cadence, and Watchdog breakers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = [
    "CandidateOutcome",
    "PromotionKind",
    "WatchdogAuditInput",
    "classify_promotion",
    "evaluate_watchdog_breakers",
    "run_falsification_probe",
    "simulate_stepping_stone_compounding",
]

PromotionKind = Literal["adopt_leader", "bank_stepping_stone", "retire"]


@dataclass(frozen=True, slots=True)
class CandidateOutcome:
    """Verified primary-artifact outcome of a settled candidate node."""

    node_id: str
    parent_ids: tuple[str, ...]
    beats_global_leader: bool
    beats_own_parent_orthogonally: bool
    clean_correctness_or_infra: bool
    parity_and_hygiene_ok: bool
    tail_divergence: float
    raw_artifacts_verified: bool


@dataclass(frozen=True, slots=True)
class WatchdogAuditInput:
    """Primary-evidence telemetry checked by Watchdog on one periodic audit."""

    active_merges: int
    max_inflight_syntheses: int
    ancestor_tail_kl: dict[str, float]
    max_allowed_tail_kl: float
    checker_read_raw_artifacts: bool
    seat_compactions_without_edit: dict[str, int]


def classify_promotion(outcome: CandidateOutcome, *, max_fan_in: int = 5) -> PromotionKind:
    """Separate leader adoption, stepping-stone banking, and strict retirement."""
    if not outcome.parity_and_hygiene_ok or not outcome.raw_artifacts_verified:
        return "retire"
    if len(outcome.parent_ids) > max_fan_in and not outcome.beats_global_leader:
        return "retire"
    if outcome.beats_global_leader:
        return "adopt_leader"
    if outcome.beats_own_parent_orthogonally or outcome.clean_correctness_or_infra:
        return "bank_stepping_stone"
    return "retire"


def evaluate_watchdog_breakers(audit: WatchdogAuditInput) -> tuple[str, ...]:
    """Emit deterministic Level-0 circuit-breaker actions from primary evidence."""
    actions: list[str] = []
    if audit.active_merges > audit.max_inflight_syntheses:
        actions.append("supersede_excess_merges")
    if not audit.checker_read_raw_artifacts:
        actions.append("flag_rubber_stamp_review")
    for ancestor_id, tail_kl in sorted(audit.ancestor_tail_kl.items()):
        if tail_kl > audit.max_allowed_tail_kl:
            actions.append(f"demote_polluted_ancestor:{ancestor_id}")
    for seat_id, idle_compactions in sorted(audit.seat_compactions_without_edit.items()):
        if idle_compactions >= 2:
            actions.append(f"preempt_stale_seat:{seat_id}")
    return tuple(actions)


def simulate_stepping_stone_compounding(
    *,
    base_score: float,
    parallel_trunk_gain: float,
    orthogonal_branch_gains: tuple[float, ...],
    enable_stepping_stones: bool,
) -> float:
    """Compare final compounded frontier with vs without `status="reference"` stepping-stone banking."""
    leader = base_score + parallel_trunk_gain
    banked: list[float] = []
    for gain in orthogonal_branch_gains:
        branch_score = base_score + gain
        if branch_score > leader:
            leader = branch_score
        elif enable_stepping_stones and gain > 0.0:
            banked.append(gain)
    return round(leader + sum(banked), 4)


def run_falsification_probe() -> None:
    """Stress-test stepping-stone retention, mega-merge guards, and Watchdog breakers."""
    # Forward invariant 1: orthogonal win on older parent banks as stepping stone instead of retiring.
    orthogonal = CandidateOutcome(
        node_id="32",
        parent_ids=("19",),
        beats_global_leader=False,
        beats_own_parent_orthogonally=True,
        clean_correctness_or_infra=False,
        parity_and_hygiene_ok=True,
        tail_divergence=3.35,
        raw_artifacts_verified=True,
    )
    assert classify_promotion(orthogonal) == "bank_stepping_stone"

    # Forward invariant 2: banking 3 orthogonal wins compounds past greedy single-track hill climbing.
    greedy_final = simulate_stepping_stone_compounding(
        base_score=100.0,
        parallel_trunk_gain=6.0,
        orthogonal_branch_gains=(3.0, 2.5, 4.0),
        enable_stepping_stones=False,
    )
    banked_final = simulate_stepping_stone_compounding(
        base_score=100.0,
        parallel_trunk_gain=6.0,
        orthogonal_branch_gains=(3.0, 2.5, 4.0),
        enable_stepping_stones=True,
    )
    assert greedy_final == 106.0 and banked_final == 115.5

    # Counterexample 1: unverified artifacts or parity failure must retire even if score beats leader.
    rubber_stamped = CandidateOutcome(
        node_id="99",
        parent_ids=("43",),
        beats_global_leader=True,
        beats_own_parent_orthogonally=True,
        clean_correctness_or_infra=False,
        parity_and_hygiene_ok=True,
        tail_divergence=2.1,
        raw_artifacts_verified=False,
    )
    assert classify_promotion(rubber_stamped) == "retire"

    # Counterexample 2: premature 9-parent mega-merge failing to beat global leader retires.
    mega_merge = CandidateOutcome(
        node_id="150",
        parent_ids=("1", "2", "3", "4", "5", "6", "7", "8", "9"),
        beats_global_leader=False,
        beats_own_parent_orthogonally=True,
        clean_correctness_or_infra=False,
        parity_and_hygiene_ok=True,
        tail_divergence=3.1,
        raw_artifacts_verified=True,
    )
    assert classify_promotion(mega_merge, max_fan_in=5) == "retire"

    # Counterexample 3: all four Watchdog circuit breakers fire accurately on polluted state.
    audit = WatchdogAuditInput(
        active_merges=4,
        max_inflight_syntheses=2,
        ancestor_tail_kl={"22": 48.06, "43": 3.35, "45": 3.35},
        max_allowed_tail_kl=10.0,
        checker_read_raw_artifacts=False,
        seat_compactions_without_edit={"explorer-3-5": 7, "explorer-1-2": 0},
    )
    actions = evaluate_watchdog_breakers(audit)
    assert actions == (
        "supersede_excess_merges",
        "flag_rubber_stamp_review",
        "demote_polluted_ancestor:22",
        "preempt_stale_seat:explorer-3-5",
    ), f"Unexpected Watchdog breaker actions: {actions}"

    # Forward invariant 3: clean healthy session triggers zero Watchdog breaker noise.
    clean_audit = WatchdogAuditInput(
        active_merges=1,
        max_inflight_syntheses=2,
        ancestor_tail_kl={"43": 3.35, "69": 3.35, "81": 3.35},
        max_allowed_tail_kl=10.0,
        checker_read_raw_artifacts=True,
        seat_compactions_without_edit={"explorer-1-2": 1},
    )
    assert evaluate_watchdog_breakers(clean_audit) == ()


if __name__ == "__main__":
    run_falsification_probe()
    print("verify_probe: ok (stepping-stone-banking-synthesis-cadence-and-watchdog-breakers)")
