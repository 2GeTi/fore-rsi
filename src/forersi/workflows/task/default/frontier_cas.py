# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Scoped Frontier CAS conflict matching for concurrent `ExplorerAgent` submissions."""

from __future__ import annotations

from collections.abc import Collection, Sequence

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult, MetricTarget
from forersi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = [
    "find_conflicting_frontier_peers",
    "normalize_mechanism_family_key",
]


def normalize_mechanism_family_key(raw_family: str) -> str:
    """Fold case and separators (`-`, `_`, `/`, whitespace) so equivalent mechanism families match."""
    return " ".join("".join(ch if ch.isalnum() else " " for ch in raw_family.lower()).split())


def find_conflicting_frontier_peers(
    pool_items: Sequence[ExplorationItem],
    *,
    seen_ids: Collection[str],
    self_explorer_name: str,
    candidate_parents: Sequence[str] = (),
    candidate_target_metrics: Sequence[MetricTarget] = (),
    candidate_mechanism_family: str = "",
    exclude_exploration_id: str | None = None,
) -> list[ExplorationItem]:
    """Return newly registered active/mature peers conflicting with the candidate's scoped direction.

    Conflict rule:
      1. Target scope overlap: `scope="global"` or omitted targets act as full-scope wildcards;
         explicit non-global `scope` tags isolate disjoint sub-benchmarks; otherwise `condition`
         (including `"default"`) scopes the benchmark so distinct metrics on the same benchmark
         stay in one conflict scope. Disjoint non-global scopes never conflict.
      2. Within an overlapping target scope, peers conflict when both declare the same normalized
         `mechanism_family`, or when either omits `mechanism_family` and they share a parent branch.
         Peers declaring distinct normalized `mechanism_family` labels do not conflict.
    """
    cand_parent_set = _normalize_parent_ids(candidate_parents)
    cand_is_global, cand_tokens = _extract_target_scope(candidate_target_metrics)
    cand_family = normalize_mechanism_family_key(candidate_mechanism_family)
    excluded_id = (exclude_exploration_id or "").strip().lstrip("#")

    conflicting: list[ExplorationItem] = []
    for peer in pool_items:
        peer_id = (peer.exploration_id or "").strip()
        if (
            not peer_id
            or peer_id in (BASELINE_ID, excluded_id)
            or peer_id in seen_ids
            or peer.explorer_name == self_explorer_name
            or peer.status in ("rejected", "retired")
        ):
            continue
        if _peer_conflicts(
            peer,
            candidate_parents=cand_parent_set,
            candidate_is_global=cand_is_global,
            candidate_tokens=cand_tokens,
            candidate_family=cand_family,
        ):
            conflicting.append(peer)
    return conflicting


def _normalize_parent_ids(raw_ids: Sequence[str]) -> frozenset[str]:
    """Strip `#` prefixes and blanks from parent ID sequences."""
    return frozenset(
        cleaned
        for raw in raw_ids
        if isinstance(raw, str) and (cleaned := raw.strip().lstrip("#"))
    )


def _extract_target_scope(
    targets: Sequence[MetricTarget | ExperimentMetricResult],
) -> tuple[bool, frozenset[str]]:
    """Return `(is_global_wildcard, scope_tokens)` for target-scope overlap checks."""
    if not targets:
        return True, frozenset()
    tokens: set[str] = set()
    for entry in targets:
        scope = (entry.scope or "").strip().lower()
        cond = entry.condition.strip().lower()
        if scope == "global":
            return True, frozenset()
        if scope:
            tokens.add(scope)
        elif cond:
            tokens.add(cond)
        else:
            return True, frozenset()
    return (not tokens), frozenset(tokens)


def _peer_conflicts(
    peer: ExplorationItem,
    *,
    candidate_parents: frozenset[str],
    candidate_is_global: bool,
    candidate_tokens: frozenset[str],
    candidate_family: str,
) -> bool:
    """Return `True` when `peer` overlaps target scope and collides on family or parent anchor."""
    peer_targets: Sequence[MetricTarget | ExperimentMetricResult] = (
        peer.target_metrics if peer.target_metrics else peer.measurements
    )
    peer_is_global, peer_tokens = _extract_target_scope(peer_targets)
    if not candidate_is_global and not peer_is_global and candidate_tokens.isdisjoint(peer_tokens):
        return False

    peer_family = normalize_mechanism_family_key(peer.mechanism_family or "")
    if candidate_family and peer_family:
        return candidate_family == peer_family

    peer_parents = _normalize_parent_ids(peer.parent_exploration_ids)
    return bool(candidate_parents and peer_parents and (candidate_parents & peer_parents))
