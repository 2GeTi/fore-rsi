# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Marginal-value bottleneck foraging selector, cross-disciplinary snowball tracker, and Mayo severity auditor.

Evaluation flow:
    BottleneckPatch[] --> select_proactive_scouting_targets (bounded cap + signature dedup)
                      --> estimate_snowball_recall_gain across literal vs isomorphic query waves
                      --> evaluate_probe_severity against flawed mechanism mutants
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "BottleneckPatch",
    "ScoutingDecision",
    "estimate_snowball_recall_gain",
    "evaluate_probe_severity",
    "score_scouting_priority",
    "select_proactive_scouting_targets",
]


@dataclass(frozen=True, slots=True)
class BottleneckPatch:
    """Measured bottleneck share and current primary-source coverage for one sub-problem."""

    name: str
    sink_share: float
    primary_coverage: float

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("BottleneckPatch.name must be non-empty.")
        if not (0.0 <= self.sink_share <= 1.0) or not math.isfinite(self.sink_share):
            raise ValueError(f"sink_share must lie in [0, 1], got {self.sink_share}")
        if not (0.0 <= self.primary_coverage <= 1.0) or not math.isfinite(self.primary_coverage):
            raise ValueError(f"primary_coverage must lie in [0, 1], got {self.primary_coverage}")


@dataclass(frozen=True, slots=True)
class ScoutingDecision:
    """Bounded proactive scouting selection carrying deduplicated trigger signature and target sinks."""

    should_scout: bool
    trigger_signature: str
    selected_targets: tuple[tuple[str, float], ...]


def score_scouting_priority(
    patch: BottleneckPatch,
    *,
    recent_local_gain_rate: float,
    scout_cost_threshold: float = 0.05,
) -> float:
    """Compute Pirolli-Charnov net patch-enrichment value `f_b * (1 - c_b) - (R_local + tau)`.

    Called by background scouting controllers to compare uncovered primary bottleneck headroom
    against current local progress velocity and scouting overhead. Returns a finite signed float.
    """
    if recent_local_gain_rate < 0.0 or not math.isfinite(recent_local_gain_rate):
        raise ValueError(
            f"recent_local_gain_rate must be finite and >= 0, got {recent_local_gain_rate}"
        )
    if scout_cost_threshold < 0.0 or not math.isfinite(scout_cost_threshold):
        raise ValueError(
            f"scout_cost_threshold must be finite and >= 0, got {scout_cost_threshold}"
        )
    uncovered_headroom = patch.sink_share * (1.0 - patch.primary_coverage)
    return uncovered_headroom - (recent_local_gain_rate + scout_cost_threshold)


def select_proactive_scouting_targets(
    patches: Sequence[BottleneckPatch],
    *,
    trigger_signature: str,
    completed_signatures: Sequence[str],
    network_open: bool,
    recent_local_gain_rate: float,
    scout_cost_threshold: float = 0.05,
    max_targets: int = 2,
) -> ScoutingDecision:
    """Select at most `max_targets` positive-value blind spots under hard signature deduplication.

    Selection flow:
        check `network_open` & unseen `trigger_signature`
            --> score each `BottleneckPatch` via `score_scouting_priority`
            --> keep positive scores sorted descending --> cap at `max_targets` (default 2)
    """
    clean_sig = trigger_signature.strip()
    if not clean_sig:
        raise ValueError("trigger_signature must be non-empty.")
    if max_targets < 1:
        raise ValueError(f"max_targets must be >= 1, got {max_targets}")
    if not network_open or clean_sig in set(completed_signatures):
        return ScoutingDecision(
            should_scout=False,
            trigger_signature=clean_sig,
            selected_targets=(),
        )

    scored = [
        (
            patch.name,
            score_scouting_priority(
                patch,
                recent_local_gain_rate=recent_local_gain_rate,
                scout_cost_threshold=scout_cost_threshold,
            ),
        )
        for patch in patches
    ]
    positive = sorted(
        ((name, val) for name, val in scored if val > 0.0), key=lambda kv: (-kv[1], kv[0])
    )
    chosen = tuple(positive[:max_targets])
    return ScoutingDecision(
        should_scout=bool(chosen),
        trigger_signature=clean_sig,
        selected_targets=chosen,
    )


def estimate_snowball_recall_gain(
    corpus_by_discipline: Mapping[str, frozenset[str]],
    *,
    literal_discipline: str,
    isomorphic_disciplines: Sequence[str],
    relevant_primitives: frozenset[str],
) -> tuple[float, float]:
    """Return `(literal_recall, multi_discipline_recall)` over `relevant_primitives`."""
    if not relevant_primitives:
        raise ValueError("relevant_primitives must be non-empty.")
    literal_hits = corpus_by_discipline.get(literal_discipline, frozenset()) & relevant_primitives
    expanded: set[str] = set(literal_hits)
    for disc in isomorphic_disciplines:
        expanded |= corpus_by_discipline.get(disc, frozenset()) & relevant_primitives
    denom = float(len(relevant_primitives))
    return len(literal_hits) / denom, len(expanded) / denom


def evaluate_probe_severity[CandidateT](
    probe_passes_fn: Callable[[CandidateT], bool],
    *,
    valid_candidates: Sequence[CandidateT],
    flawed_mutants: Sequence[CandidateT],
) -> tuple[float, float]:
    """Return `(valid_pass_rate, mayo_severity)` where `mayo_severity = P(fail | flawed)`.

    Called when auditing `<15s` verification probes to verify that flawed mechanism mutants
    (sign inversions, split leakage, or small-batch tax regressions) are rejected with high power.
    """
    if not valid_candidates or not flawed_mutants:
        raise ValueError("Provide non-empty valid_candidates and flawed_mutants.")
    valid_pass_rate = sum(1 for c in valid_candidates if probe_passes_fn(c)) / len(valid_candidates)
    rejected_mutants = sum(1 for m in flawed_mutants if not probe_passes_fn(m))
    return valid_pass_rate, rejected_mutants / len(flawed_mutants)
