# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lineage anchor validation, frontier comparison catalog, stagnation metrics, and code footprints.

Provides pure analytical queries over `ExplorationPool` snapshots and candidate checkouts without
coupling graph analysis to SQLite connection management.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.workflow_runtimes.evaluation.metrics import (
    BASELINE_ID,
    ComparisonKey,
    Observation,
    comparable_groups,
    comparison_baseline,
    compute_ancestors_map,
    evaluate_landmark_gaps,
    find_unmatched_active_landmarks,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
)
from forersi.workflow_runtimes.exploration_pool.models import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    DEFAULT_MAX_INFLIGHT_SYNTHESES,
    DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.pool import ExplorationPool
    from forersi.workflow_runtimes.exploration_pool.task_state import ReferenceLandmark

__all__ = [
    "SynthesisCadenceSummary",
    "UnabsorbedAdoptableNodes",
    "build_comparison_catalog",
    "collect_workspace_code_footprint",
    "find_unabsorbed_adoptable_nodes",
    "format_synthesis_cadence_summary",
    "is_multi_parent_synthesis",
    "is_unprobed_draft_retirement",
    "resolve_top_level_root_map",
    "summarize_synthesis_cadence",
    "validate_and_select_parent_anchors",
]


def resolve_top_level_root_map(items: Sequence[ExplorationItem]) -> dict[str, str]:
    """Map each rooted non-`#0` node ID to its top-level root ancestor (first non-`#0` ancestor or self)."""
    by_id = {it.exploration_id: it for it in items if it.exploration_id}
    roots: dict[str, str] = {}

    def _primary_non_baseline_parent(node: ExplorationItem) -> str | None:
        raw_parents = [
            p.strip().lstrip("#")
            for p in node.parent_exploration_ids
            if p and p.strip().lstrip("#") != BASELINE_ID
        ]
        if not raw_parents:
            return None
        prov = (node.provisioned_from_parent_id or "").strip().lstrip("#")
        if prov and prov in raw_parents:
            return prov
        return raw_parents[0]

    for eid, item in by_id.items():
        if eid == BASELINE_ID or item.status == "rejected":
            continue
        if (
            item.status == "selecting"
            and not item.direction_committed
            and not item.parent_exploration_ids
        ):
            continue
        cur_id = eid
        visited: set[str] = {cur_id}
        while True:
            cur_item = by_id.get(cur_id)
            if cur_item is None:
                break
            parent_id = _primary_non_baseline_parent(cur_item)
            if parent_id is None or parent_id in visited or parent_id not in by_id:
                break
            visited.add(parent_id)
            cur_id = parent_id
        roots[eid] = cur_id
    return roots


@dataclass(frozen=True, slots=True)
class SynthesisCadenceSummary:
    """Typed search-tree multi-parent synthesis occupancy, spacing, and subset-overlap snapshot."""

    active_merge_count: int
    max_inflight_merges: int
    active_merges: tuple[tuple[str, tuple[str, ...], str], ...]
    last_merge_id: str | None
    non_merge_nodes_since_last_merge: int
    min_non_merge_spacing: int
    subset_overlaps: tuple[str, ...]


FOOTPRINT_SKIP_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
        "target",
        "dist",
        "build",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "artifacts",
        "data",
        "datasets",
        "checkpoints",
        "outputs",
        "logs",
        "cache",
        "wandb",
        "models",
        "weights",
    }
)

FOOTPRINT_SOURCE_SUFFIXES = frozenset(
    {
        ".py",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hh",
        ".hpp",
        ".cu",
        ".cuh",
        ".rs",
        ".go",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".j2",
        ".sh",
        ".sql",
        ".jl",
        ".toml",
    }
)


def validate_and_select_parent_anchors(
    pool: ExplorationPool,
    raw_parent_ids: Sequence[str],
    *,
    primary_parent_id: str | None = None,
    require_mature_anchor: bool = False,
) -> tuple[list[str], str]:
    """Validate non-baseline `parent_exploration_ids` and choose the physical checkout anchor.

    Allows branching from any settled (`mature` or `retired`) parent node (`#0`, any historical
    node, or multi-parent synthesis) while rejecting nonexistent, `rejected`, unsettled active,
    or `cleanup_pending` nodes. Pass `require_mature_anchor=True` (used by `forersi-maintain`)
    to require at least one `'0'` or `mature` parent anchor. When `primary_parent_id` is omitted,
    physical workspace provisioning defaults to the first `mature` parent in `parents` (falling
    back to `parents[0]`).
    """
    parents = list(
        dict.fromkeys(
            cleaned
            for raw in raw_parent_ids
            if isinstance(raw, str) and (cleaned := raw.strip().lstrip("#"))
        )
    )
    if not parents:
        parents = [BASELINE_ID]

    parent_items: dict[str, ExplorationItem] = {}
    for pid in parents:
        try:
            parent_item = pool.get(pid)
        except FileNotFoundError as error:
            raise ValueError(
                f"Parent exploration `#{pid}` does not exist in the exploration pool."
            ) from error
        if parent_item.cleanup_pending or parent_item.status == "rejected":
            raise ValueError(
                f"Parent exploration `#{pid}` has status `{parent_item.status}` "
                f"(cleanup_pending={parent_item.cleanup_pending}) and cannot be inherited."
            )
        if pid != BASELINE_ID and parent_item.status in ACTIVE_EXPLORATION_STATUSES:
            raise ValueError(
                f"Parent exploration `#{pid}` is still unsettled (`status={parent_item.status!r}`); "
                "wait until it settles or branch from a settled parent node (or `'0'`)."
            )
        parent_items[pid] = parent_item

    if require_mature_anchor and not any(
        pid == BASELINE_ID or parent_items[pid].status in ("mature", "reference") for pid in parents
    ):
        raise ValueError(
            "At least one parent in `parent_exploration_ids` must be `'0'` or have status `'mature'` or `'reference'`."
        )

    clean_primary = primary_parent_id.strip().lstrip("#") if primary_parent_id else ""
    if clean_primary:
        if clean_primary not in parents:
            raise ValueError(
                f"`primary_parent_id` {primary_parent_id!r} must be listed in "
                f"`parent_exploration_ids` {parents!r}."
            )
        return parents, clean_primary

    chosen_primary = next(
        (pid for pid in parents if parent_items[pid].status == "mature"),
        next(
            (pid for pid in parents if parent_items[pid].status == "reference"),
            parents[0],
        ),
    )
    return parents, chosen_primary


def build_comparison_catalog(
    items: list[ExplorationItem],
    *,
    landmarks: Sequence[ReferenceLandmark] = (),
) -> tuple[dict[str, object], ...]:
    """Compute canonical `(condition, metric, unit, direction)` comparison rows with `#0`, leaders, and external anchor gaps."""
    if not items:
        return ()
    baseline_index, grouped = group_measurements(items)
    comparable = comparable_groups(items, grouped)
    baseline_settled = any(
        item.exploration_id == BASELINE_ID and item.status in ("mature", "retired")
        for item in items
    )
    ordered_keys: list[ComparisonKey] = []
    seen: set[ComparisonKey] = set()
    for item in items:
        if item.status == "rejected":
            continue
        keep_unmeasured_targets = item.status in ACTIVE_EXPLORATION_STATUSES
        for target in item.target_metrics:
            key = target.comparison_key()
            if (keep_unmeasured_targets or key in comparable) and key not in seen:
                seen.add(key)
                ordered_keys.append(key)
    for key in comparable:
        if key not in seen:
            seen.add(key)
            ordered_keys.append(key)

    settled_session_non_base_indices = [
        idx
        for idx, item in enumerate(items)
        if item.exploration_id != BASELINE_ID
        and item.reused_from is None
        and item.status in ("mature", "reference", "retired")
    ]
    mature_session_non_base_indices = [
        idx for idx in settled_session_non_base_indices if items[idx].status == "mature"
    ]
    status_by_id = {
        item.exploration_id: item.status for item in items if item.exploration_id is not None
    }
    canonical_baseline_signatures = {
        (
            obs.measurement.metric.strip().lower(),
            obs.measurement.unit.strip().lower(),
            f"{float(obs.measurement.value):.6g}",
        )
        for obs_list in grouped.values()
        for obs in obs_list
        if obs.exploration_id == BASELINE_ID
        and obs.measurement.status == "valid"
        and obs.measurement.value is not None
    }

    catalog: list[dict[str, object]] = []
    for key in ordered_keys:
        condition, metric, unit, direction = key
        observations = grouped.get(key, [])
        has_valid_obs = any(
            obs.measurement.status == "valid" and obs.measurement.value is not None
            for obs in observations
        )
        has_non_base_obs = any(obs.exploration_id != BASELINE_ID for obs in observations)
        explicit_scopes = [
            obs.measurement.scope.strip()
            for obs in observations
            if obs.measurement.scope and obs.measurement.scope.strip().lower() != "global"
        ]
        if not explicit_scopes:
            explicit_scopes = [
                tm.scope.strip()
                for it in items
                if it.status != "rejected"
                for tm in it.target_metrics
                if tm.comparison_key() == key and tm.scope and tm.scope.strip().lower() != "global"
            ]
        series_scope = explicit_scopes[0] if explicit_scopes else ""
        if (
            not has_valid_obs
            and not has_non_base_obs
            and not series_scope
            and observations
            and all(
                obs.exploration_id == BASELINE_ID
                and obs.measurement.status == "reference"
                and obs.measurement.value is not None
                and (
                    metric.strip().lower(),
                    unit.strip().lower(),
                    f"{float(obs.measurement.value):.6g}",
                )
                in canonical_baseline_signatures
                for obs in observations
            )
        ):
            continue
        is_canonical_series = has_valid_obs or (not observations and not series_scope)
        resolved = comparison_baseline(observations, baseline_index) if observations else None
        best_obs: Observation | None = None
        best_oriented: float | None = None
        for obs in observations:
            item_status = status_by_id.get(obs.exploration_id)
            is_settled_or_baseline = item_status in ("mature", "reference") or (
                obs.exploration_id == BASELINE_ID and item_status not in ("retired", "rejected")
            )
            if (
                obs.measurement.status != "valid"
                or obs.measurement.value is None
                or not is_settled_or_baseline
            ):
                continue
            val = obs.measurement.value
            oriented = val if direction == "higher" else -val
            if best_obs is None or best_oriented is None or oriented > best_oriented:
                best_obs = obs
                best_oriented = oriented
            elif (
                oriented == best_oriented
                and status_by_id.get(obs.exploration_id) == "mature"
                and status_by_id.get(best_obs.exploration_id) != "mature"
            ):
                best_obs = obs

        # Track any final-stage `status == "reference"` observation that strictly exceeds `#0` and
        # the strongest `valid` node (or leads all `"reference"` observations when no `"valid"`
        # anchor exists yet) so fast-screen winners stay visible and keep their checkouts until a
        # full `valid` evaluation matches or surpasses them.
        best_ref_obs: Observation | None = None
        best_ref_oriented: float | None = None
        valid_floor: float | None = None
        if resolved is not None:
            base_oriented = resolved.value if direction == "higher" else -resolved.value
            valid_floor = (
                max(base_oriented, best_oriented) if best_oriented is not None else base_oriented
            )
        elif best_oriented is not None:
            valid_floor = best_oriented
        for obs in observations:
            if (
                obs.exploration_id == BASELINE_ID
                or obs.measurement.status != "reference"
                or obs.measurement.value is None
                or status_by_id.get(obs.exploration_id) in ("retired", "rejected")
            ):
                continue
            val = obs.measurement.value
            oriented = val if direction == "higher" else -val
            if valid_floor is not None and oriented <= valid_floor:
                continue
            if best_ref_obs is None or best_ref_oriented is None or oriented > best_ref_oriented:
                best_ref_obs = obs
                best_ref_oriented = oriented

        best_value = best_obs.measurement.value if best_obs is not None else None
        best_source = f"#{best_obs.exploration_id}" if best_obs is not None else None
        best_gain = (
            improvement_percent(best_obs.measurement, resolved)
            if best_obs is not None and best_obs.exploration_id != BASELINE_ID
            else None
        )
        best_vs_baseline = format_improvement_percent(best_gain) if best_gain is not None else None
        best_ref_value = best_ref_obs.measurement.value if best_ref_obs is not None else None
        best_ref_source = f"#{best_ref_obs.exploration_id}" if best_ref_obs is not None else None
        best_ref_vs_baseline: str | None = None
        if best_ref_value is not None and resolved is not None and resolved.value != 0:
            ref_change = (
                best_ref_value - resolved.value
                if direction == "higher"
                else resolved.value - best_ref_value
            )
            best_ref_vs_baseline = format_improvement_percent(
                ref_change / abs(resolved.value) * 100.0
            )
        if best_obs is None:
            settled_since_best = 0
            mature_since_best = 0
        elif (
            best_obs.exploration_id == BASELINE_ID or items[best_obs.index].reused_from is not None
        ):
            settled_since_best = len(settled_session_non_base_indices)
            mature_since_best = len(mature_session_non_base_indices)
        else:
            best_key = _item_settlement_order_key(best_obs.index, items[best_obs.index])
            settled_since_best = sum(
                1
                for idx in settled_session_non_base_indices
                if idx != best_obs.index and _item_settlement_order_key(idx, items[idx]) > best_key
            )
            mature_since_best = sum(
                1
                for idx in mature_session_non_base_indices
                if idx != best_obs.index and _item_settlement_order_key(idx, items[idx]) > best_key
            )
        gap_summary = evaluate_landmark_gaps(key, best_value, landmarks)
        catalog.append(
            {
                "condition": condition,
                "metric": metric,
                "unit": unit,
                "direction": direction,
                "baseline_value": resolved.value if resolved is not None else None,
                "baseline_settled": baseline_settled,
                "baseline_source": (
                    f"#{resolved.source.exploration_id}"
                    + (" (reference)" if resolved.source.measurement.status == "reference" else "")
                    if resolved is not None
                    else None
                ),
                "best_value": best_value,
                "best_source": best_source,
                "best_vs_baseline": best_vs_baseline,
                "settled_since_best": settled_since_best,
                "mature_since_best": mature_since_best,
                "best_reference_value": best_ref_value,
                "best_reference_source": best_ref_source,
                "best_reference_vs_baseline": best_ref_vs_baseline,
                "is_canonical_series": is_canonical_series,
                "scope": series_scope,
                "landmarks": [lm.to_dict() for lm in gap_summary.matched_landmarks],
                "strongest_floor": (
                    gap_summary.strongest_floor.to_dict()
                    if gap_summary.strongest_floor is not None
                    else None
                ),
                "strongest_target": (
                    gap_summary.strongest_target.to_dict()
                    if gap_summary.strongest_target is not None
                    else None
                ),
                "best_vs_floor": (
                    gap_summary.vs_floor.to_dict() if gap_summary.vs_floor is not None else None
                ),
                "best_vs_target": (
                    gap_summary.vs_target.to_dict() if gap_summary.vs_target is not None else None
                ),
            }
        )
    if unmatched := find_unmatched_active_landmarks(ordered_keys, landmarks):
        catalog.append(
            {
                "unmatched_external_landmarks": [lm.to_dict() for lm in unmatched],
            }
        )
    return tuple(catalog)


WATCHDOG_RESPAWN_STOP_PREFIX = "Watchdog circuit-breaker respawn:"
SUPERSEDED_STOP_PREFIX = "Superseded by #"
_SUBSTANTIVE_LOCAL_WORK_SECONDS = 300
_ADMIN_LOCAL_RETIRE_PREFIXES: tuple[str, ...] = (
    "Retired locally after ",
    "Retired deterministically without cross-family continuation",
)


def _is_zero_hardware_local_retirement(item: ExplorationItem) -> bool:
    """Return `True` when a candidate self-retired or was superseded locally with zero hardware run."""
    if item.exploration_id == BASELINE_ID or item.status != "retired":
        return False
    if item.cleanup_pending:
        return False
    stop_reason = (item.branch_stop_reason or "").strip()
    if stop_reason.startswith(WATCHDOG_RESPAWN_STOP_PREFIX):
        return False
    return (
        item.experiment_result is None
        and not item.measurements
        and not item.prior_stage_evaluations
        and not item.experiment_commands
        and item.total_experiment_seconds() == 0
    )


def _has_local_probe_disproof(item: ExplorationItem) -> bool:
    """Return `True` when a zero-hardware retired node executed a real local probe or substantive work."""
    if not _is_zero_hardware_local_retirement(item):
        return False
    if _is_superseded_zero_hw_draft(item):
        return False
    stop_reason = (item.branch_stop_reason or "").strip()
    if stop_reason.startswith(_ADMIN_LOCAL_RETIRE_PREFIXES):
        return False
    if (
        item.probe_command.strip()
        or item.probe_summary.strip()
        or item.causal_notes.strip()
        or item.reusable_contributions
        or item.knowledge_refs
    ):
        return True
    duration_secs = item.node_duration_seconds()
    return duration_secs is not None and duration_secs >= _SUBSTANTIVE_LOCAL_WORK_SECONDS


def is_unprobed_draft_retirement(item: ExplorationItem) -> bool:
    """Return `True` strictly for zero-hardware `retired` nodes lacking local-probe evidence or substantive work.

    Separates throwaway/cancelled empty drafts, queue deduplications (`Superseded by #...`), and
    administrative harness/family aborts from real local-probe falsifications (`has_experiment=False`
    backed by `probe_command`, `probe_summary`, `causal_notes`, `reusable_contributions`,
    `knowledge_refs`, or `>= 300s` of active exploration work) so substantive local disproofs count
    normally toward `impasse_restudy_streak`, external-reference lag, `Watchdog` settled batches,
    and `sidecar-knowledge-live` curation.
    """
    if item.checker_name is not None:
        return False
    return _is_zero_hardware_local_retirement(item) and not _has_local_probe_disproof(item)


def _unique_parent_ids(item: ExplorationItem) -> tuple[str, ...]:
    """Return deduplicated non-empty parent exploration IDs preserving order."""
    return tuple(
        dict.fromkeys(
            cleaned
            for raw in item.parent_exploration_ids
            if isinstance(raw, str) and (cleaned := raw.strip().lstrip("#"))
        )
    )


def _is_settled_mature_or_baseline_parent(
    parent_id: str,
    items_by_id: Mapping[str, ExplorationItem],
) -> bool:
    """Return `True` when `parent_id` is a `mature` node or valid `#0` baseline anchor."""
    parent_item = items_by_id.get(parent_id)
    if parent_item is None:
        return False
    return parent_item.status == "mature" or (
        parent_id == BASELINE_ID
        and not parent_item.cleanup_pending
        and parent_item.status != "rejected"
    )


def is_multi_parent_synthesis(
    raw_parent_ids: Sequence[str],
    items_by_id: Mapping[str, ExplorationItem],
) -> bool:
    """Return `True` when `raw_parent_ids` merges `>= 2` settled `mature` (or `#0` baseline) branches.

    Single-anchor continuations pairing one `mature`/`#0` anchor with `retired` or imported
    non-mature `--reference` snapshots (`['0', '2']` or `['12', '10']` where `#2`/`#10` is
    `retired`) represent single-trunk inheritance plus historical salvage rather than a
    multi-parent frontier synthesis.
    """
    unique_parents = dict.fromkeys(
        cleaned
        for raw in raw_parent_ids
        if isinstance(raw, str) and (cleaned := raw.strip().lstrip("#"))
    )
    mature_anchor_count = sum(
        1 for pid in unique_parents if _is_settled_mature_or_baseline_parent(pid, items_by_id)
    )
    return mature_anchor_count >= 2


def _is_superseded_zero_hw_draft(item: ExplorationItem) -> bool:
    """Return `True` when `item` was retired pre-hardware purely via queue supersession."""
    if not _is_zero_hardware_local_retirement(item):
        return False
    reason = (item.branch_stop_reason or "").strip()
    return reason.startswith(SUPERSEDED_STOP_PREFIX) or "superseded" in reason.lower()


def summarize_synthesis_cadence(
    items: Sequence[ExplorationItem],
    *,
    max_inflight_merges: int = DEFAULT_MAX_INFLIGHT_SYNTHESES,
    min_non_merge_spacing: int = DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES,
) -> SynthesisCadenceSummary:
    """Measure live multi-parent synthesis occupancy, non-merge node spacing, and subset-merge overlaps."""
    items_by_id = {eid: item for item in items if (eid := (item.exploration_id or "").strip())}
    active_merges: list[tuple[str, tuple[str, ...], str]] = []
    mature_merges: list[tuple[str, tuple[str, ...]]] = []
    counted_session_nodes: list[tuple[str, bool]] = []

    for item in items:
        eid = (item.exploration_id or "").strip()
        if not eid or eid == BASELINE_ID:
            continue
        parents = _unique_parent_ids(item)
        is_merge = is_multi_parent_synthesis(parents, items_by_id)
        if item.status in ACTIVE_EXPLORATION_STATUSES and is_merge:
            active_merges.append((eid, parents, item.status))
        elif item.status == "mature" and is_merge:
            mature_merges.append((eid, parents))

        if (
            item.reused_from is not None
            or item.status == "rejected"
            or _is_superseded_zero_hw_draft(item)
        ):
            continue
        counted_session_nodes.append((eid, is_merge))

    last_merge_id: str | None = None
    non_merge_since_last = 0
    for eid, is_merge in counted_session_nodes:
        if is_merge:
            last_merge_id = eid
            non_merge_since_last = 0
        else:
            non_merge_since_last += 1

    subset_overlaps: list[str] = []
    reference_merges: list[tuple[int, str, set[str], str]] = [
        *((idx, mid, set(mparents), "mature") for idx, (mid, mparents) in enumerate(mature_merges)),
        *(
            (len(mature_merges) + idx, aid, set(aparents), astatus)
            for idx, (aid, aparents, astatus) in enumerate(active_merges)
        ),
    ]
    for a_idx, (aid, aparents, _) in enumerate(active_merges):
        aset = set(aparents)
        a_rank = len(mature_merges) + a_idx
        for b_rank, bid, bset, bstatus in reference_merges:
            if bid == aid:
                continue
            if aset < bset or (aset == bset and b_rank < a_rank):
                a_txt = "+".join(f"#{p}" for p in aparents)
                b_txt = "+".join(f"#{p}" for p in sorted(bset, key=lambda x: (len(x), x)))
                subset_overlaps.append(
                    f"`#{aid}` ({a_txt}) covered by `#{bid}` ({b_txt}, `{bstatus}`)"
                )
                break

    return SynthesisCadenceSummary(
        active_merge_count=len(active_merges),
        max_inflight_merges=max(0, int(max_inflight_merges)),
        active_merges=tuple(active_merges),
        last_merge_id=last_merge_id,
        non_merge_nodes_since_last_merge=non_merge_since_last,
        min_non_merge_spacing=max(0, int(min_non_merge_spacing)),
        subset_overlaps=tuple(subset_overlaps),
    )


def format_synthesis_cadence_summary(
    items: Sequence[ExplorationItem],
    *,
    max_inflight_merges: int = DEFAULT_MAX_INFLIGHT_SYNTHESES,
    min_non_merge_spacing: int = DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES,
) -> str:
    """Format in-flight multi-parent merge occupancy, spacing since last merge, and subset overlaps."""
    info = summarize_synthesis_cadence(
        items,
        max_inflight_merges=max_inflight_merges,
        min_non_merge_spacing=min_non_merge_spacing,
    )
    act_n = info.active_merge_count
    max_n = info.max_inflight_merges
    min_gap = info.min_non_merge_spacing
    if info.active_merges:
        tags = ", ".join(
            f"`#{eid}` ({'+'.join('#' + p for p in parents)}, `{status}`)"
            for eid, parents, status in info.active_merges
        )
        over = (
            " [merges currently paused (`max_inflight_syntheses=0`)]"
            if max_n == 0
            else (f" [over <={max_n} cap]" if act_n > max_n else "")
        )
        active_clause = f"{act_n}/{max_n} max in-flight multi-parent merge(s){over} ({tags})"
    elif max_n == 0:
        active_clause = (
            "0/0 max in-flight multi-parent merges (multi-parent merges currently paused)"
        )
    else:
        active_clause = f"0/{max_n} max in-flight multi-parent merges"

    gap_n = info.non_merge_nodes_since_last_merge
    if info.last_merge_id:
        if max_n == 0:
            spacing_state = (
                "multi-parent merges paused; focus on single-anchor mechanism breakthroughs"
            )
        elif gap_n >= min_gap:
            spacing_state = (
                "ready for next orthogonal merge when >=2 complementary `mature` wins exist"
            )
        else:
            spacing_state = (
                f"keep >={min_gap} non-merge exploration node(s) between merges "
                f"({min_gap - gap_n} more needed)"
            )
        spacing_clause = (
            f"{gap_n} non-merge exploration node(s) since last merge `#{info.last_merge_id}` "
            f"({spacing_state})"
        )
    else:
        spacing_clause = (
            f"0 multi-parent merges opened yet across {gap_n} non-merge node(s) "
            f"(min spacing `{min_gap}`)"
        )

    overlap_clause = (
        f"; subset/duplicate merge overlap: {'; '.join(info.subset_overlaps)}"
        if info.subset_overlaps
        else ""
    )
    return f"{active_clause}; {spacing_clause}{overlap_clause}"


_FOOTPRINT_CACHE_MAXSIZE = 512
_FOOTPRINT_CACHE_LOCK = threading.Lock()
_IMMUTABLE_WORKSPACE_FOOTPRINT_CACHE: OrderedDict[
    tuple[str, str],
    tuple[int, int, tuple[tuple[str, int], ...], dict[str, tuple[tuple[str, int], ...]]],
] = OrderedDict()


def collect_workspace_code_footprint(
    workspace_path: Path | None,
    *,
    baseline_total_lines: int | None = None,
    parent_total_lines: int | None = None,
    touched_relative_paths: Sequence[str] = (),
    workspace_fingerprint: str | None = None,
) -> dict[str, object]:
    """Measure source file count, total lines, top largest files, and touched-directory density.

    Pass `workspace_fingerprint` strictly for immutable settled checkouts (`#0` or
    `mature`/`reference`/`retired` nodes with a verified or submitted fingerprint) to reuse cached
    workspace scans in O(1) while scanning mutable checkouts live on disk.
    """

    def scan_tree(
        root: Path,
        *,
        max_files: int = 800,
    ) -> tuple[int, int, tuple[tuple[str, int], ...], dict[str, tuple[tuple[str, int], ...]]]:
        if not root.is_dir():
            return 0, 0, (), {}
        files_n = 0
        total_lines = 0
        ranked: list[tuple[str, int]] = []
        by_dir_mut: dict[str, list[tuple[str, int]]] = {}
        stack = [root]
        while stack and files_n < max_files:
            cur = stack.pop()
            try:
                entries = sorted(cur.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            for entry in entries:
                if entry.name.startswith(".") and entry.name not in (".", ".."):
                    continue
                if entry.is_symlink():
                    continue
                if entry.is_dir():
                    if entry.name.lower() not in FOOTPRINT_SKIP_DIRS:
                        stack.append(entry)
                elif entry.is_file() and entry.suffix.lower() in FOOTPRINT_SOURCE_SUFFIXES:
                    files_n += 1
                    with suppress(OSError):
                        if entry.stat().st_size <= 2 * 1024 * 1024:
                            line_count = entry.read_bytes().count(b"\n")
                            total_lines += line_count
                            rel = str(entry.relative_to(root)).replace("\\", "/")
                            ranked.append((rel, line_count))
                            parent_rel = str(Path(rel).parent).replace("\\", "/")
                            dir_key = "." if parent_rel in ("", ".") else parent_rel
                            by_dir_mut.setdefault(dir_key, []).append((Path(rel).name, line_count))
        ranked.sort(key=lambda pair: (-pair[1], pair[0]))
        frozen_by_dir = {k: tuple(v) for k, v in by_dir_mut.items()}
        return files_n, total_lines, tuple(ranked[:5]), frozen_by_dir

    ws_files = 0
    ws_lines = 0
    ws_top: tuple[tuple[str, int], ...] = ()
    ws_by_dir: dict[str, tuple[tuple[str, int], ...]] = {}
    if workspace_path is not None:
        resolved_ws = workspace_path.expanduser().resolve()
        clean_fp = (workspace_fingerprint or "").strip()
        cache_key = (str(resolved_ws), clean_fp) if clean_fp else None
        cached_ws = None
        if cache_key is not None and resolved_ws.is_dir():
            with _FOOTPRINT_CACHE_LOCK:
                if (hit := _IMMUTABLE_WORKSPACE_FOOTPRINT_CACHE.get(cache_key)) is not None:
                    _IMMUTABLE_WORKSPACE_FOOTPRINT_CACHE.move_to_end(cache_key)
                    cached_ws = hit
        if cached_ws is not None:
            ws_files, ws_lines, ws_top, ws_by_dir = cached_ws
        else:
            ws_files, ws_lines, ws_top, ws_by_dir = scan_tree(resolved_ws)
            if cache_key is not None and ws_files > 0:
                with _FOOTPRINT_CACHE_LOCK:
                    _IMMUTABLE_WORKSPACE_FOOTPRINT_CACHE[cache_key] = (
                        ws_files,
                        ws_lines,
                        ws_top,
                        ws_by_dir,
                    )
                    _IMMUTABLE_WORKSPACE_FOOTPRINT_CACHE.move_to_end(cache_key)
                    while len(_IMMUTABLE_WORKSPACE_FOOTPRINT_CACHE) > _FOOTPRINT_CACHE_MAXSIZE:
                        _IMMUTABLE_WORKSPACE_FOOTPRINT_CACHE.popitem(last=False)

    delta_vs_baseline = (
        ws_lines - baseline_total_lines
        if (baseline_total_lines is not None and workspace_path is not None and ws_files > 0)
        else None
    )
    delta_vs_parent = (
        ws_lines - parent_total_lines
        if (parent_total_lines is not None and workspace_path is not None and ws_files > 0)
        else None
    )

    touched_dirs_order: list[str] = []
    for raw_rel in touched_relative_paths:
        norm_rel = str(raw_rel).replace("\\", "/").strip("/")
        if not norm_rel:
            continue
        parent_rel = str(Path(norm_rel).parent).replace("\\", "/")
        dir_key = "." if parent_rel in ("", ".") else parent_rel
        if dir_key in ws_by_dir and dir_key not in touched_dirs_order:
            touched_dirs_order.append(dir_key)
    if not touched_dirs_order and "." in ws_by_dir and len(ws_by_dir) == 1:
        touched_dirs_order.append(".")

    touched_directories: list[dict[str, object]] = []
    for dir_key in touched_dirs_order[:6]:
        dir_entries = sorted(ws_by_dir.get(dir_key, ()), key=lambda pair: (-pair[1], pair[0]))
        touched_directories.append(
            {
                "directory": dir_key,
                "sibling_files": len(dir_entries),
                "total_lines": sum(cnt for _, cnt in dir_entries),
                "largest_files": list(dir_entries[:3]),
            }
        )

    return {
        "source_files": ws_files,
        "total_lines": ws_lines,
        "delta_vs_baseline_lines": delta_vs_baseline,
        "delta_vs_parent_lines": delta_vs_parent,
        "top_largest_files": list(ws_top),
        "touched_directories": touched_directories,
    }


@dataclass(frozen=True, slots=True)
class UnabsorbedAdoptableNodes:
    """Settled stepping-stone, orthogonal `mature`, and reusable `retired` nodes not yet in leading trunk ancestry."""

    primary_leader_id: str
    absorbed_ancestor_ids: frozenset[str]
    stepping_stones: tuple[ExplorationItem, ...] = ()
    orthogonal_mature: tuple[ExplorationItem, ...] = ()
    reusable_retired: tuple[ExplorationItem, ...] = ()

    @property
    def has_any(self) -> bool:
        """Return True when at least one unabsorbed adoptable node awaits synthesis or branching."""
        return bool(self.stepping_stones or self.orthogonal_mature or self.reusable_retired)


def _infer_primary_mature_leader_id(items: Sequence[ExplorationItem]) -> str:
    """Resolve the leading measured `mature` trunk ID without importing `forersi.reporting`."""
    item_list = list(items)
    scored_mature = [
        (idx, it)
        for idx, it in enumerate(item_list)
        if it.status == "mature"
        and it.exploration_id not in (None, BASELINE_ID)
        and not it.cleanup_pending
        and any(m.status == "valid" and m.value is not None for m in it.measurements)
    ]
    if not scored_mature:
        any_mature = [
            (idx, it)
            for idx, it in enumerate(item_list)
            if it.status == "mature"
            and it.exploration_id not in (None, BASELINE_ID)
            and not it.cleanup_pending
        ]
        if not any_mature:
            return BASELINE_ID
        newest = max(any_mature, key=lambda pair: _item_settlement_order_key(pair[0], pair[1]))
        return newest[1].exploration_id or BASELINE_ID

    base_idx, m_groups = group_measurements(item_list)
    comp_groups = comparable_groups(item_list, m_groups)
    baselines = {k: comparison_baseline(obs, base_idx) for k, obs in comp_groups.items()}
    best_wins: dict[str, int] = {}
    for (_, _, _, direction), obs_rows in comp_groups.items():
        mature_valid = [
            obs
            for obs in obs_rows
            if obs.adopted
            and obs.measurement.status == "valid"
            and obs.measurement.value is not None
        ]
        if not mature_valid:
            continue
        best_val = (
            max(float(o.measurement.value) for o in mature_valid if o.measurement.value is not None)
            if direction == "higher"
            else min(
                float(o.measurement.value) for o in mature_valid if o.measurement.value is not None
            )
        )
        for obs in mature_valid:
            if (
                obs.measurement.value is not None
                and abs(float(obs.measurement.value) - best_val) <= 1e-12
            ):
                best_wins[obs.exploration_id] = best_wins.get(obs.exploration_id, 0) + 1

    def rank_key(
        pair: tuple[int, ExplorationItem],
    ) -> tuple[int, int, float, tuple[int, float, int]]:
        idx, cand = pair
        cid = cand.exploration_id or ""
        valid_conds: set[str] = set()
        gains: list[float] = []
        for m in cand.measurements:
            if m.status == "valid" and m.value is not None:
                valid_conds.add(m.condition)
                mk = (m.condition, m.metric, m.unit, m.direction)
                g = improvement_percent(m, baselines.get(mk))
                if g is not None:
                    gains.append(g)
        mean_gain = (sum(gains) / len(gains)) if gains else float("-inf")
        return (
            best_wins.get(cid, 0),
            len(valid_conds),
            mean_gain,
            _item_settlement_order_key(idx, cand),
        )

    best_pair = max(scored_mature, key=rank_key)
    return best_pair[1].exploration_id or BASELINE_ID


def find_unabsorbed_adoptable_nodes(
    items: Sequence[ExplorationItem],
    *,
    primary_leader_id: str | None = None,
) -> UnabsorbedAdoptableNodes:
    """Identify settled stepping stones, orthogonal `mature` branches, and reusable `retired` nodes not yet absorbed into the leading `mature` trunk.

    A settled node retires naturally from the unabsorbed adoptable sets once it enters the
    transitive `parent_exploration_ids` ancestor closure of `primary_leader_id` (or once a newer
    `mature` descendant already supersedes it on its own branch).
    """
    item_list = list(items)
    ancestors_by_id = compute_ancestors_map(item_list)
    resolved_leader = (
        primary_leader_id.strip().lstrip("#")
        if primary_leader_id and primary_leader_id.strip()
        else _infer_primary_mature_leader_id(item_list)
    )
    leader_closure: frozenset[str] = (
        frozenset({resolved_leader, *ancestors_by_id.get(resolved_leader, frozenset())})
        if resolved_leader
        else frozenset({BASELINE_ID})
    )
    all_mature_ancestors: set[str] = set()
    for it in item_list:
        if it.status == "mature" and it.exploration_id and not it.cleanup_pending:
            for aid in ancestors_by_id.get(it.exploration_id, ()):
                if aid != BASELINE_ID:
                    all_mature_ancestors.add(aid)

    ordered_newest_first = sorted(
        enumerate(item_list),
        key=lambda pair: _item_settlement_order_key(pair[0], pair[1]),
        reverse=True,
    )
    stepping_stones: list[ExplorationItem] = []
    orthogonal_mature: list[ExplorationItem] = []
    reusable_retired: list[ExplorationItem] = []
    falsified_tokens = ("invalidat", "falsif", "disprov", "superseded")

    for _, cand in ordered_newest_first:
        eid = cand.exploration_id
        if (
            not eid
            or eid == BASELINE_ID
            or cand.cleanup_pending
            or eid in leader_closure
            or eid in all_mature_ancestors
        ):
            continue
        if cand.status == "mature":
            if not any(m.status == "valid" and m.value is not None for m in cand.measurements):
                stepping_stones.append(cand)
            else:
                orthogonal_mature.append(cand)
            continue
        if cand.status == "reference":
            stepping_stones.append(cand)
            continue
        if cand.status == "retired" and cand.reusable_contributions:
            stop_low = (cand.branch_stop_reason or "").lower()
            if any(tok in stop_low for tok in falsified_tokens):
                continue
            if cand.measurements and all(m.status == "failed" for m in cand.measurements):
                continue
            reusable_retired.append(cand)

    return UnabsorbedAdoptableNodes(
        primary_leader_id=resolved_leader,
        absorbed_ancestor_ids=leader_closure,
        stepping_stones=tuple(stepping_stones),
        orthogonal_mature=tuple(orthogonal_mature),
        reusable_retired=tuple(reusable_retired),
    )


def _item_settlement_order_key(index: int, item: ExplorationItem) -> tuple[int, float, int]:
    """Return a deterministic `(tier, timestamp_or_step, pool_index)` settlement order key.

    Imported `--reference` nodes (`reused_from`) settled in an earlier session and rank oldest.
    """
    if item.reused_from is not None:
        return (-1, float(index), index)
    if item.completed_at_seconds is not None:
        return (0, float(item.completed_at_seconds), index)
    if item.measured_at_seconds is not None:
        return (0, float(item.measured_at_seconds), index)
    if item.evaluation_step is not None:
        return (1, float(item.evaluation_step), index)
    return (2, float(index), index)
