# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Invariant-coupling granularity, three-tier cross-platform scoping, and write-time belief revision.

Lifecycle flow:
    KnowledgeCardRecord + candidate finding --> classify_card_granularity (Merge vs Split)
    ThreeTierApplicabilityScope + host SKU  --> audit_applicability_scoping (3-tier generality check)
    Counter-evidence (target_slug, regimes) --> adjudicate_counterevidence_at_write_time
                                                +-- Type-I: narrow auxiliary regimes or delete disproved core
                                                +-> Type-II: propagate narrowed regimes along `depends_on` DAG
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

__all__ = [
    "ApplicabilityAuditVerdict",
    "GranularityAction",
    "KnowledgeCardRecord",
    "ThreeTierApplicabilityScope",
    "adjudicate_counterevidence_at_write_time",
    "append_only_query_conflicts",
    "audit_applicability_scoping",
    "broad_entity_wipe_collateral_loss",
    "classify_card_granularity",
]

type GranularityAction = Literal["merge_into_existing", "split_atomic"]
type ApplicabilityAuditVerdict = Literal[
    "valid_three_tier_scope",
    "over_narrowed_to_provenance_host",
    "unparameterized_universal_claim",
]


@dataclass(frozen=True, slots=True)
class KnowledgeCardRecord:
    """Structured Lakatos `(core_invariant, valid_regimes, depends_on)` model of one knowledge card."""

    slug: str
    entity: str
    core_invariant: str
    coupled_state_vars: frozenset[str]
    valid_regimes: frozenset[str]
    depends_on: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.slug.strip() or not self.core_invariant.strip():
            raise ValueError("KnowledgeCardRecord requires non-empty `slug` and `core_invariant`.")


@dataclass(frozen=True, slots=True)
class ThreeTierApplicabilityScope:
    """Three-tier separation between universal invariants, recalibrated parameters, and vendor quirks."""

    universal_invariant_layer: str
    recalibrated_parameters: frozenset[str]
    vendor_specific_constraints: frozenset[str] = frozenset()
    is_purely_vendor_specific_quirk: bool = False


def classify_card_granularity(
    existing: KnowledgeCardRecord,
    *,
    candidate_invariant: str,
    candidate_state_vars: frozenset[str],
    merge_coupling_threshold: float = 0.60,
) -> GranularityAction:
    """Decide whether a new finding merges into `existing` or splits into an orthogonal card.

    Called during live curation and cross-session distillation to prevent both fragmented duplicate
    run diaries (`core_invariant` match) and over-split coupled state invariants.
    """
    if not (0.0 < merge_coupling_threshold <= 1.0):
        raise ValueError(
            f"merge_coupling_threshold must lie in (0, 1], got {merge_coupling_threshold}"
        )
    if existing.core_invariant.strip() == candidate_invariant.strip():
        return "merge_into_existing"
    union_vars = existing.coupled_state_vars | candidate_state_vars
    coupling = (
        len(existing.coupled_state_vars & candidate_state_vars) / len(union_vars)
        if union_vars
        else 0.0
    )
    return "merge_into_existing" if coupling >= merge_coupling_threshold else "split_atomic"


def audit_applicability_scoping(
    *,
    title_and_applicability_text: str,
    section5_provenance_host: str,
    scope: ThreeTierApplicabilityScope,
) -> ApplicabilityAuditVerdict:
    """Check that universal invariants are parameterized across platforms rather than SKU-locked.

    Section 5 (`Experimental Setup`) records the exact host SKU where numbers were measured, while
    Title and Section 2 (`Applicability`) must expose cross-platform invariants plus recalibrated
    hardware/scale parameters unless the card documents a purely vendor-specific defect.
    """
    if scope.is_purely_vendor_specific_quirk:
        if not scope.vendor_specific_constraints:
            return "unparameterized_universal_claim"
        return "valid_three_tier_scope"

    host_token = section5_provenance_host.strip().lower()
    if host_token and host_token in title_and_applicability_text.lower():
        return "over_narrowed_to_provenance_host"
    if not scope.universal_invariant_layer.strip() or not scope.recalibrated_parameters:
        return "unparameterized_universal_claim"
    return "valid_three_tier_scope"


def adjudicate_counterevidence_at_write_time(
    cards: Mapping[str, KnowledgeCardRecord],
    *,
    target_slug: str,
    falsified_regimes: frozenset[str],
    core_globally_disproved: bool = False,
) -> dict[str, KnowledgeCardRecord]:
    """Resolve Type-I direct and Type-II dependency-propagated counter-evidence in place at write time.

    Guarantees two hard invariants simultaneously:
        1. Zero stale-memory coexistence (`STALE` adjudication): no surviving card retains
           `falsified_regimes` on `target_slug` or any transitive dependent of `target_slug`.
        2. Zero collateral invalidation (`Graphiti` safeguard): orthogonal cards on the same
           `entity` with distinct `core_invariant` and no dependency on `target_slug` remain intact.
    """
    updated: dict[str, KnowledgeCardRecord] = dict(cards)
    if target_slug not in updated:
        return updated

    target = updated[target_slug]
    surviving_regimes = (
        frozenset() if core_globally_disproved else (target.valid_regimes - falsified_regimes)
    )
    if not surviving_regimes:
        del updated[target_slug]
    else:
        updated[target_slug] = replace(target, valid_regimes=surviving_regimes)

    # Stage: fixed-point Type-II propagation across `depends_on` edges, pruning broken links.
    changed = True
    while changed:
        changed = False
        for slug, card in list(updated.items()):
            if not card.depends_on:
                continue
            if any(dep not in updated for dep in card.depends_on):
                del updated[slug]
                changed = True
                continue
            constrained = card.valid_regimes
            for dep in card.depends_on:
                constrained = constrained & updated[dep].valid_regimes
            if not constrained:
                del updated[slug]
                changed = True
            elif constrained != card.valid_regimes:
                updated[slug] = replace(card, valid_regimes=constrained)
                changed = True
    return updated


def append_only_query_conflicts(
    cards: Sequence[KnowledgeCardRecord],
    *,
    entity: str,
    regime: str,
) -> list[str]:
    """Simulate naive append-only retrieval returning all un-adjudicated cards matching `(entity, regime)`."""
    return [c.slug for c in cards if c.entity == entity and regime in c.valid_regimes]


def broad_entity_wipe_collateral_loss(
    cards: Mapping[str, KnowledgeCardRecord],
    *,
    invalidated_entity: str,
    compatible_slugs: frozenset[str],
) -> int:
    """Count compatible orthogonal cards accidentally destroyed by coarse entity-level invalidation."""
    remaining = {slug: card for slug, card in cards.items() if card.entity != invalidated_entity}
    return sum(1 for slug in compatible_slugs if slug not in remaining)
