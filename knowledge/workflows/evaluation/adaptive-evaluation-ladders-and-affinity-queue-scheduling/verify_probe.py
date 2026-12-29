# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
"""Falsification probe for evaluation ladder selection, affinity wave ordering, and early stop."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "FunnelEconomics",
    "LadderStrategy",
    "evaluate_progressive_milestones",
    "order_wave_by_affinity",
    "run_falsification_probe",
    "select_ladder_strategy",
]

LadderStrategy = Literal["two_pass_screen_then_full", "single_pass_progressive_full"]


@dataclass(frozen=True, slots=True)
class FunnelEconomics:
    """Measured timing parameters governing ladder collapse versus two-pass screening."""

    boot_seconds: float
    screen_seconds: float
    full_seconds: float
    pass_rate: float
    early_abort_fraction: float
    screen_requires_reboot_for_full: bool


def select_ladder_strategy(econ: FunnelEconomics) -> tuple[LadderStrategy, float, float]:
    """Compare expected hardware seconds of two-pass vs single-pass progressive sweeps."""
    if econ.full_seconds <= 0 or not (0.0 <= econ.pass_rate <= 1.0):
        raise ValueError("full_seconds must be positive and pass_rate must lie in [0, 1]")
    re_boot = econ.boot_seconds if econ.screen_requires_reboot_for_full else 0.0
    two_pass = (
        econ.boot_seconds
        + econ.screen_seconds
        + econ.pass_rate * (re_boot + econ.full_seconds)
    )
    one_pass = (
        econ.boot_seconds
        + (1.0 - econ.pass_rate) * econ.early_abort_fraction * econ.full_seconds
        + econ.pass_rate * econ.full_seconds
    )
    strategy: LadderStrategy = (
        "two_pass_screen_then_full" if two_pass < one_pass else "single_pass_progressive_full"
    )
    return strategy, round(two_pass, 2), round(one_pass, 2)


def order_wave_by_affinity(
    candidates: Sequence[str],
    *,
    resident_id: str | None,
    mode_fn: Callable[[str, str], Literal["warm_reuse", "hot_reload", "cold_start"]],
) -> list[tuple[str, str]]:
    """Order co-leased candidates to maximize warm_reuse and hot_reload peer clustering."""
    remaining = list(candidates)
    live = resident_id
    schedule: list[tuple[str, str]] = []
    rank = {"warm_reuse": 0, "hot_reload": 1, "cold_start": 2}

    while remaining:
        if live is not None:
            scored = [
                (rank[mode_fn(live, cid)], idx, mode_fn(live, cid), cid)
                for idx, cid in enumerate(remaining)
            ]
            scored.sort()
            if scored[0][0] < 2:
                _, _, mode, chosen = scored[0]
                schedule.append((chosen, mode))
                remaining.remove(chosen)
                continue
        best_idx, best_peers = 0, -1
        for i, base in enumerate(remaining):
            peers = sum(
                1
                for j, other in enumerate(remaining)
                if i != j and mode_fn(base, other) in ("warm_reuse", "hot_reload")
            )
            if peers > best_peers:
                best_peers, best_idx = peers, i
        chosen = remaining.pop(best_idx)
        schedule.append((chosen, f"cold_seed_peers_{max(best_peers, 0)}"))
        live = chosen
    return schedule


def evaluate_progressive_milestones(
    tier_scores: Sequence[tuple[str, float, float]],
    *,
    abort_margin: float = 0.025,
) -> tuple[bool, dict[str, str]]:
    """Run ordered `(tier, candidate_score, parent_score)` checks with early stop."""
    statuses: dict[str, str] = {}
    aborted = False
    for tier, cand, parent in tier_scores:
        if aborted:
            statuses[tier] = "failed_unrun"
            continue
        statuses[tier] = "valid"
        if cand < parent * (1.0 - abort_margin):
            aborted = True
    return aborted, statuses


def _total_boot_seconds(
    order: Sequence[str],
    *,
    resident_id: str | None,
    mode_fn: Callable[[str, str], Literal["warm_reuse", "hot_reload", "cold_start"]],
    cold_boot: float = 140.0,
    hot_swap: float = 20.0,
) -> float:
    total = 0.0
    live = resident_id
    for cid in order:
        if live is None:
            total += cold_boot
            live = cid
            continue
        mode = mode_fn(live, cid)
        if mode == "warm_reuse":
            continue
        if mode == "hot_reload":
            total += hot_swap
        else:
            total += cold_boot
            live = cid
    return total


def run_falsification_probe() -> None:
    """Stress-test ladder crossover, affinity boot savings, and progressive early stop."""
    # Forward invariant 1: cheap fast screen with warm promotion beats single-pass full.
    fast_screen = FunnelEconomics(
        boot_seconds=5.0,
        screen_seconds=45.0,
        full_seconds=600.0,
        pass_rate=0.25,
        early_abort_fraction=0.35,
        screen_requires_reboot_for_full=False,
    )
    strat_fast, t2_fast, t1_fast = select_ladder_strategy(fast_screen)
    assert strat_fast == "two_pass_screen_then_full" and t2_fast < t1_fast

    # Counterexample 1: heavy boot + 65% screen ratio collapses to single-pass progressive full.
    heavy_boot = FunnelEconomics(
        boot_seconds=150.0,
        screen_seconds=400.0,
        full_seconds=620.0,
        pass_rate=0.35,
        early_abort_fraction=0.30,
        screen_requires_reboot_for_full=True,
    )
    strat_heavy, t2_heavy, t1_heavy = select_ladder_strategy(heavy_boot)
    assert strat_heavy == "single_pass_progressive_full" and t1_heavy < t2_heavy

    # Forward invariant 2: affinity clustering strictly beats alternating FIFO order on boot time.
    # Cluster A: ("a1", "a2", "a3") share native ABI; Cluster B: ("b1", "b2") share another ABI.
    def _compat(base: str, cand: str) -> Literal["warm_reuse", "hot_reload", "cold_start"]:
        if base == cand:
            return "warm_reuse"
        return "hot_reload" if base[0] == cand[0] else "cold_start"

    fifo_queue = ["b1", "a1", "b2", "a2", "a3"]
    planned = order_wave_by_affinity(fifo_queue, resident_id="a0", mode_fn=_compat)
    planned_ids = [cid for cid, _ in planned]
    # Resident a0 drains a1, a2, a3 via hot_reload first, then cold-boots b1 and hot-reloads b2.
    assert planned_ids[:3] == ["a1", "a2", "a3"]
    assert planned_ids[3:] == ["b1", "b2"]
    fifo_boot = _total_boot_seconds(fifo_queue, resident_id="a0", mode_fn=_compat)
    affinity_boot = _total_boot_seconds(planned_ids, resident_id="a0", mode_fn=_compat)
    assert fifo_boot == 580.0 and affinity_boot == 220.0, (fifo_boot, affinity_boot)

    # Counterexample 2: cold start with no resident server picks largest peer cluster first.
    cold_planned = order_wave_by_affinity(["b1", "a1", "a2", "a3"], resident_id=None, mode_fn=_compat)
    assert cold_planned[0][0] == "a1" and cold_planned[0][1] == "cold_seed_peers_2"

    # Forward invariant 3: progressive early-stop saves tail tiers while preserving completed tiers.
    aborted, statuses = evaluate_progressive_milestones(
        [("c32", 2990.0, 3000.0), ("c64", 4450.0, 4700.0), ("c128", 6100.0, 6400.0)],
        abort_margin=0.025,
    )
    assert aborted is True
    assert statuses == {"c32": "valid", "c64": "valid", "c128": "failed_unrun"}

    # Counterexample 3: minor 1% noise within 2.5% margin must NOT prematurely abort.
    aborted_ok, statuses_ok = evaluate_progressive_milestones(
        [("c32", 2970.0, 3000.0), ("c64", 4630.0, 4700.0), ("c128", 6520.0, 6400.0)],
        abort_margin=0.025,
    )
    assert aborted_ok is False
    assert statuses_ok == {"c32": "valid", "c64": "valid", "c128": "valid"}


if __name__ == "__main__":
    run_falsification_probe()
    print("verify_probe: ok (adaptive-evaluation-ladders-and-affinity-queue-scheduling)")
