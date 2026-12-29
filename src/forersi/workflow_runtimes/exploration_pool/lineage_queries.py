# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lineage anchor validation, frontier comparison catalog, stagnation metrics, and code footprints.

Provides pure analytical queries over `ExplorationPool` snapshots and candidate checkouts without
coupling graph analysis to SQLite connection management.
"""

from __future__ import annotations

import os
import posixpath
import re
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.utils.paths import is_foreign_os_path, safe_expanduser
from forersi.workflow_runtimes.evaluation.metrics import (
    BASELINE_ID,
    ComparisonKey,
    Observation,
    comparable_groups,
    comparison_baseline,
    compute_ancestors_map,
    evaluate_landmark_gaps,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
)
from forersi.workflow_runtimes.exploration_pool.models import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    canonical_valid_conditions,
    has_canonical_valid_measurements,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    DEFAULT_MAX_INFLIGHT_SYNTHESES,
    DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.pool import ExplorationPool
    from forersi.workflow_runtimes.exploration_pool.task_state import ReferenceLandmark

__all__ = [
    "MAX_INFLIGHT_SYNTHESIS_NODES",
    "MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES",
    "SynthesisCadenceSummary",
    "UnabsorbedFrontierNodes",
    "build_comparison_catalog",
    "canonical_external_reference_key",
    "collect_workspace_code_footprint",
    "compute_settled_since_primary_advance",
    "count_trailing_closed_door_candidates",
    "count_trailing_local_self_retirements",
    "count_trailing_zero_hardware_retirements",
    "deduplicate_external_references",
    "extract_portable_cache_ref",
    "find_unabsorbed_frontier_nodes",
    "format_synthesis_cadence_summary",
    "has_external_primary_grounding",
    "has_local_probe_disproof",
    "infer_primary_mature_leader_id",
    "is_genuine_external_reference",
    "is_multi_parent_synthesis",
    "is_unprobed_draft_retirement",
    "is_zero_hardware_local_retirement",
    "item_settlement_order_key",
    "map_superseded_parents",
    "measure_self_retire_escalation",
    "normalize_external_reference",
    "relativize_session_external_refs",
    "summarize_research_grounding",
    "summarize_synthesis_cadence",
    "transitive_non_baseline_ancestors",
    "validate_and_select_parent_anchors",
]

MAX_INFLIGHT_SYNTHESIS_NODES = DEFAULT_MAX_INFLIGHT_SYNTHESES
MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES = DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES
_EXTERNAL_REF_HINT_RE = re.compile(
    r"(?:https?://|arxiv:\s*\d{4}\.\d{4,5}|cache/(?:repos|literature)/|openreview\.net)",
    re.IGNORECASE,
)
_EXPLICIT_EXTERNAL_ID_RE = re.compile(
    r"^(?:"
    r"https?://\S+"
    r"|arxiv:\s*(?:\d{4}\.\d{4,5}|[a-z-]+/\d{7})(?:v\d+)?"
    r"|doi:\s*10\.\d{4,9}/\S+"
    r"|10\.\d{4,9}/\S+"
    r"|openreview(?::\S+|\.net/\S+)"
    r"|openalex:\s*W\d+"
    r"|(?:github\.com|gitlab\.com|huggingface\.co|hf\.co|bitbucket\.org)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\S*"
    r"|(?:repo|gh|github):\s*[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\S*"
    r")$",
    re.IGNORECASE,
)
_GITHUB_ORG_REPO_SHORTHAND_RE = re.compile(
    r"^([A-Za-z0-9][A-Za-z0-9_.-]{0,38})/([A-Za-z0-9][A-Za-z0-9_.-]{0,99})(?:(?:#\d+)|(?:@[A-Za-z0-9_./-]+))?$"
)
_LOCAL_TOP_SEGMENTS = frozenset(
    {
        "cache",
        "workspaces",
        "workspace",
        "explorations",
        "shared",
        "runtime",
        "knowledge",
        "artifacts",
        "report_assets",
        "subworkflows",
        "revisions",
        "attempts",
        "outputs",
        "src",
        "lib",
        "include",
        "bin",
        "opt",
        "usr",
        "var",
        "etc",
        "tmp",
        "private",
        "home",
        "root",
        "mnt",
        "export",
        "tests",
        "test",
        "scripts",
        "docs",
        "doc",
        "csrc",
    }
)
_SOURCE_FILE_EXTENSIONS = frozenset(
    {
        ".py",
        ".pyi",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".cu",
        ".cuh",
        ".h",
        ".hh",
        ".hpp",
        ".rs",
        ".go",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".md",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".sh",
        ".bash",
        ".zsh",
        ".txt",
        ".log",
        ".patch",
        ".diff",
        ".sql",
        ".j2",
        ".so",
    }
)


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
) -> tuple[list[str], str]:
    """Validate non-baseline `parent_exploration_ids` and choose the physical checkout anchor.

    Enforces three invariants across Task, Workflow, and Infrastructure pools:
      1. Every referenced parent must exist and be settled (`status in ('mature', 'retired')` and
         `not cleanup_pending`), rejecting missing, `'rejected'`, or unsettled in-flight nodes.
      2. At least one parent must be `'mature'` or a settled baseline `'0'`, preventing anchorless
         `retired -> retired` chains while preserving multi-parent extraction from a co-listed
         non-mature snapshot.
      3. When `primary_parent_id` is omitted, physical workspace provisioning defaults to the first
         `'mature'` parent in `parents` (falling back to `'0'`), while honoring an explicit
         `primary_parent_id` when continuing an imported `--reference` snapshot paired with an anchor.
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
                "wait until it settles or branch from a settled `mature` frontier node (or `'0'`)."
            )
        parent_items[pid] = parent_item

    has_mature_or_baseline_anchor = any(
        parent_items[pid].status == "mature"
        or (
            pid == BASELINE_ID
            and not parent_items[pid].cleanup_pending
            and parent_items[pid].status != "rejected"
        )
        for pid in parents
    )
    if not has_mature_or_baseline_anchor:
        formatted = ", ".join(f"`#{pid}` ({parent_items[pid].status})" for pid in parents)
        raise ValueError(
            f"Inheriting non-mature parent node(s) [{formatted}] requires including at least one "
            "`status == 'mature'` frontier node (or settled baseline `'0'`) in "
            "`parent_exploration_ids` as a verified anchor."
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
        BASELINE_ID if BASELINE_ID in parents else parents[0],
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
        and item.status in ("mature", "retired")
    ]
    mature_session_non_base_indices = [
        idx for idx in settled_session_non_base_indices if items[idx].status == "mature"
    ]
    status_by_id = {
        item.exploration_id: item.status for item in items if item.exploration_id is not None
    }
    canonical_conds_by_id = {
        item.exploration_id: set(canonical_valid_conditions(item.measurements))
        for item in items
        if item.exploration_id is not None
    }
    checker_rejected_ids = {
        item.exploration_id
        for item in items
        if item.exploration_id is not None
        and (item.status == "rejected" or (item.status == "retired" and item.checker_name is not None))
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
        has_global_obs = any(
            obs.measurement.value is not None
            and (not obs.measurement.scope or obs.measurement.scope.strip().lower() == "global")
            for obs in observations
        )
        has_non_base_obs = any(obs.exploration_id != BASELINE_ID for obs in observations)
        explicit_scopes = (
            []
            if has_global_obs
            else [
                obs.measurement.scope.strip()
                for obs in observations
                if obs.measurement.scope and obs.measurement.scope.strip().lower() != "global"
            ]
        )
        if not explicit_scopes and not has_global_obs:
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
        is_canonical_series = (has_valid_obs or not observations) and not series_scope
        resolved = comparison_baseline(observations, baseline_index) if observations else None
        best_obs: Observation | None = None
        best_oriented: float | None = None
        for obs in observations:
            if (
                not obs.is_mature
                or obs.measurement.status != "valid"
                or obs.measurement.value is None
            ):
                continue
            if is_canonical_series and (
                obs.measurement.condition not in canonical_conds_by_id.get(obs.exploration_id, ())
                or (
                    obs.measurement.scope
                    and obs.measurement.scope.strip().lower() != "global"
                )
            ):
                continue
            val = obs.measurement.value
            oriented = val if direction == "higher" else -val
            if best_obs is None or best_oriented is None or oriented > best_oriented:
                best_obs = obs
                best_oriented = oriented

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
                or obs.exploration_id in checker_rejected_ids
                or status_by_id.get(obs.exploration_id) == "rejected"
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
            best_key = item_settlement_order_key(best_obs.index, items[best_obs.index])
            settled_since_best = sum(
                1
                for idx in settled_session_non_base_indices
                if idx != best_obs.index and item_settlement_order_key(idx, items[idx]) > best_key
            )
            mature_since_best = sum(
                1
                for idx in mature_session_non_base_indices
                if idx != best_obs.index and item_settlement_order_key(idx, items[idx]) > best_key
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
    return tuple(catalog)


WATCHDOG_RESPAWN_STOP_PREFIX = "Watchdog circuit-breaker respawn:"
SUPERSEDED_STOP_PREFIX = "Superseded by #"
_SUBSTANTIVE_LOCAL_WORK_SECONDS = 300
_ADMIN_LOCAL_RETIRE_PREFIXES: tuple[str, ...] = (
    "Retired locally after ",
    "Retired deterministically without cross-family continuation",
)


def is_zero_hardware_local_retirement(item: ExplorationItem) -> bool:
    """Return `True` when a candidate self-retired or was superseded locally with zero hardware run."""
    if item.exploration_id == BASELINE_ID or item.status != "retired":
        return False
    if item.checker_name is not None or item.cleanup_pending:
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


def has_local_probe_disproof(item: ExplorationItem) -> bool:
    """Return `True` when a zero-hardware retired node executed a real local probe or substantive work."""
    if not is_zero_hardware_local_retirement(item):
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
    return is_zero_hardware_local_retirement(item) and not has_local_probe_disproof(item)


def is_unilateral_explorer_self_retirement(item: ExplorationItem) -> bool:
    """Return `True` when an Explorer retired a node (`publish=False` or local disproof) without Checker audit."""
    if item.exploration_id == BASELINE_ID or item.status != "retired":
        return False
    if item.checker_name is not None:
        return False
    stop_reason = (item.branch_stop_reason or "").strip()
    if stop_reason.startswith(WATCHDOG_RESPAWN_STOP_PREFIX):
        return False
    if stop_reason.startswith(SUPERSEDED_STOP_PREFIX):
        return False
    return not ("superseded" in stop_reason.lower() and is_zero_hardware_local_retirement(item))


def count_trailing_local_self_retirements(items: Sequence[ExplorationItem]) -> int:
    """Count trailing substantive unilateral `publish=False` self-retirements since the last Checker review or `mature` promotion."""
    settled = [
        (index, item)
        for index, item in enumerate(items)
        if item.exploration_id != BASELINE_ID
        and item.reused_from is None
        and item.status in ("mature", "retired")
    ]
    ordered = sorted(settled, key=lambda entry: item_settlement_order_key(entry[0], entry[1]))
    streak = 0
    for _, item in reversed(ordered):
        if item.status == "retired" and is_unprobed_draft_retirement(item):
            continue
        if is_unilateral_explorer_self_retirement(item):
            streak += 1
        else:
            break
    return streak


def measure_self_retire_escalation(
    items: Sequence[ExplorationItem],
    *,
    active_explorer_slots: int,
) -> int:
    """Return the unilateral self-retire streak once it calls for supervision, otherwise `0`.

    The streak calls for supervision once it exceeds `2 * active_explorer_slots`: by then every
    active `Explorer` slot has, on average, retired its own work twice in a row without a single
    Checker review, which is past the point where self-retirement is healthy fast falsification
    and into avoiding blind review. Every watchdog, supervisor, and `Explorer` restudy gate reads
    this one rule.
    """
    streak = count_trailing_local_self_retirements(items)
    return streak if streak > 2 * max(1, active_explorer_slots) else 0


def count_trailing_zero_hardware_retirements(items: Sequence[ExplorationItem]) -> int:
    """Count trailing substantive zero-hardware local retirements (`has_experiment=False`) since the last hardware-evaluated settlement."""
    settled = [
        (index, item)
        for index, item in enumerate(items)
        if item.exploration_id != BASELINE_ID
        and item.reused_from is None
        and item.status in ("mature", "retired")
    ]
    ordered = sorted(settled, key=lambda entry: item_settlement_order_key(entry[0], entry[1]))
    streak = 0
    for _, item in reversed(ordered):
        if is_unprobed_draft_retirement(item):
            continue
        if is_zero_hardware_local_retirement(item):
            streak += 1
        else:
            break
    return streak


_MARKDOWN_LINK_RE = re.compile(
    r"""^\[[^\]]*\]\(\s*(?:<([^<>\s]+)>|([^()\s]+(?:\([^()]*\)[^()\s]*)*))(?:\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?\s*\)$"""
)
_SESSION_INTERNAL_CACHE_PARENT_DIRS = frozenset(
    {
        "workspace",
        "runtime",
        "shared",
        "artifacts",
        "attempts",
        "revisions",
        "knowledge",
    }
)
_SESSION_INTERNAL_CACHE_GRANDPARENT_DIRS = frozenset(
    {
        "workspaces",
        "explorations",
        "subworkflows",
    }
)


def _strip_trailing_parenthetical_notes(text: str) -> str:
    """Strip trailing English ` (...)` or Chinese `（...）` remarks without harming balanced URL parens."""
    cur = text.strip()
    while cur:
        close_ch = cur[-1]
        if close_ch not in (")", "）"):
            break
        open_ch = "(" if close_ch == ")" else "（"
        depth = 0
        match_idx = -1
        for idx in range(len(cur) - 1, -1, -1):
            ch = cur[idx]
            if ch == close_ch:
                depth += 1
            elif ch == open_ch:
                depth -= 1
                if depth == 0:
                    match_idx = idx
                    break
        if match_idx <= 0:
            break
        # Fullwidth Chinese `（...）` is never part of an ASCII URL/ID; ASCII `(...)` is treated as
        # a trailing annotation only when separated by whitespace so URLs like Wikipedia links stay intact.
        if close_ch == ")" and not cur[match_idx - 1].isspace():
            break
        cur = cur[:match_idx].rstrip()
    return cur


_PathRoots = Path | str | Sequence[Path | str] | None
_WIN_DRIVE_RE = re.compile(r"^[a-zA-Z]:/")


def _clean_portable_relpath(rel: str) -> str | None:
    """Return a normalized non-empty POSIX relative path free of `..` and whitespace."""
    trimmed = rel.strip("/")
    if not trimmed or any(ch.isspace() for ch in trimmed):
        return None
    parts = [seg for seg in trimmed.split("/") if seg and seg != "."]
    return "/".join(parts) if parts and ".." not in parts else None


def _normalize_lexical_path(raw_path: str) -> tuple[str, bool]:
    """Return `(normalized_slash_path, is_windows_path)` preserving relative suffix casing."""
    stripped = raw_path.strip()
    slashed = stripped.replace("\\", "/")
    collapsed = re.sub(r"(?<!:)/{2,}", "/", slashed)
    if _WIN_DRIVE_RE.match(slashed):
        rest = posixpath.normpath("/" + collapsed[2:].lstrip("/"))
        return f"{collapsed[:2].lower()}{rest}", True
    if stripped.startswith("\\\\") or (
        os.name == "nt" and slashed.startswith("//") and not slashed.startswith("///")
    ):
        return "//" + posixpath.normpath(collapsed.lstrip("/")), True
    return posixpath.normpath(collapsed), False


def _relative_subpath_under(candidate: Path | str, base: Path | str) -> str | None:
    """Return a clean POSIX relative path when `candidate` lies strictly under `base`."""
    cand_raw, base_raw = str(candidate).strip(), str(base).strip()
    if not cand_raw or not base_raw:
        return None
    cand_norm, cand_win = _normalize_lexical_path(cand_raw)
    base_norm, base_win = _normalize_lexical_path(base_raw)
    base_prefix = base_norm.rstrip("/") + "/"
    matched = (
        cand_norm.lower().startswith(base_prefix.lower())
        if (cand_win or base_win)
        else cand_norm.startswith(base_prefix)
    )
    if matched and (clean := _clean_portable_relpath(cand_norm[len(base_prefix) :])):
        return clean
    if is_foreign_os_path(cand_raw) or is_foreign_os_path(base_raw) or (
        os.name != "nt" and (cand_win or base_win)
    ):
        return None
    cand_path, base_path = safe_expanduser(cand_raw), safe_expanduser(base_raw)
    if cand_path is None or base_path is None:
        return None
    cand_variants, base_variants = [cand_path], [base_path]
    with suppress(OSError, ValueError):
        cand_variants.append(cand_path.resolve())
    with suppress(OSError, ValueError):
        base_variants.append(base_path.resolve())
    for cand in cand_variants:
        for root in base_variants:
            with suppress(ValueError):
                if clean := _clean_portable_relpath(cand.relative_to(root).as_posix()):
                    return clean
    return None


def _nonempty_roots(roots: _PathRoots) -> tuple[Path | str, ...]:
    """Normalize a single root or sequence of roots to non-empty entries."""
    seq = (roots,) if isinstance(roots, (Path, str)) else (roots or ())
    return tuple(r for r in seq if r and str(r).strip())


def extract_portable_cache_ref(
    normalized_slashes: str,
    *,
    literature_dir: _PathRoots = None,
    repos_dir: _PathRoots = None,
) -> tuple[str, str] | None:
    """Return `('literature' | 'repos', '<relpath>')` for a valid `SharedCache` path."""
    if "://" in normalized_slashes:
        return None
    raw_stripped = normalized_slashes.strip()
    trimmed = raw_stripped.replace("\\", "/")
    while trimmed.startswith("./"):
        trimmed = trimmed[2:]
    if not trimmed or ".." in trimmed.split("/"):
        return None
    is_abs = trimmed.startswith(("/", "~/")) or bool(_WIN_DRIVE_RE.match(trimmed))
    lit_roots, repo_roots = _nonempty_roots(literature_dir), _nonempty_roots(repos_dir)
    has_explicit_roots = bool(lit_roots or repo_roots)
    if is_abs or trimmed.startswith("~"):
        for kind, roots in (("literature", lit_roots), ("repos", repo_roots)):
            for base_dir in roots:
                if (rel := _relative_subpath_under(raw_stripped, base_dir)) is not None:
                    return (kind, rel)
    lower = trimmed.lower()
    for kind in ("repos", "literature"):
        prefix = f"cache/{kind}/"
        tail: str | None = None
        if lower.startswith(prefix):
            tail = trimmed[len(prefix) :]
        elif not has_explicit_roots and is_abs and (idx := lower.find(f"/{prefix}")) >= 0:
            prefix_parts = [seg.lower() for seg in trimmed[:idx].split("/") if seg]
            if (prefix_parts and prefix_parts[-1] in _SESSION_INTERNAL_CACHE_PARENT_DIRS) or (
                len(prefix_parts) >= 2
                and prefix_parts[-2] in _SESSION_INTERNAL_CACHE_GRANDPARENT_DIRS
            ):
                return None
            tail = trimmed[idx + len(prefix) + 1 :]
        if tail is not None and (clean := _clean_portable_relpath(tail)):
            return (kind, clean)
    return None


def _unwrap_external_ref_core(ref: str) -> str:
    """Strip surrounding quotes/backticks, Markdown link wrappers, and trailing notes."""
    cleaned = " ".join(str(ref).split()).strip().strip("`'\"").strip()
    if not cleaned:
        return ""
    stripped_outer = _strip_trailing_parenthetical_notes(cleaned).strip().strip("`'\"").strip()
    if md_match := _MARKDOWN_LINK_RE.match(stripped_outer):
        stripped_outer = (md_match.group(1) or md_match.group(2) or "").strip()
    return _strip_trailing_parenthetical_notes(stripped_outer).strip().strip("`'\"").strip()


def _match_authorized_public_ref(
    core: str,
    *,
    authorized_roots: _PathRoots = None,
) -> str | None:
    """Return canonical POSIX path when `core` targets an authorized read-only public reference root."""
    roots = _nonempty_roots(authorized_roots)
    if not roots or "://" in core or is_foreign_os_path(core):
        return None
    slashed = core.replace("\\", "/")
    if not (slashed.startswith(("/", "~")) or _WIN_DRIVE_RE.match(slashed)):
        return None
    cand_path = safe_expanduser(core)
    if cand_path is None or not cand_path.is_absolute():
        return None
    with suppress(OSError, ValueError):
        cand_resolved = cand_path.resolve()
        for raw_root in roots:
            if is_foreign_os_path(str(raw_root)):
                continue
            root_path = safe_expanduser(str(raw_root))
            if root_path is None or not root_path.is_absolute():
                continue
            root_resolved = root_path.resolve()
            if cand_resolved == root_resolved or (
                root_resolved.is_dir() and cand_resolved.is_relative_to(root_resolved)
            ):
                return cand_resolved.as_posix()
    return None


def normalize_external_reference(
    ref: str,
    *,
    literature_dir: _PathRoots = None,
    repos_dir: _PathRoots = None,
    authorized_roots: _PathRoots = None,
) -> str | None:
    """Extract and validate an external URL, paper/repo ID, portable `cache/` path, or authorized public ref."""
    core = _unwrap_external_ref_core(ref)
    if not core:
        return None
    if cache_pair := extract_portable_cache_ref(
        core, literature_dir=literature_dir, repos_dir=repos_dir
    ):
        return f"cache/{cache_pair[0]}/{cache_pair[1]}"
    if _EXPLICIT_EXTERNAL_ID_RE.match(core):
        return core
    if authorized_ref := _match_authorized_public_ref(core, authorized_roots=authorized_roots):
        return authorized_ref
    normalized_slashes = core.replace("\\", "/")
    if normalized_slashes.startswith(("/", "./", "../", "~")) or _WIN_DRIVE_RE.match(
        normalized_slashes
    ):
        return None
    match = _GITHUB_ORG_REPO_SHORTHAND_RE.match(core)
    if match is None:
        return None
    org, repo = match.group(1), match.group(2)
    if org.lower() in _LOCAL_TOP_SEGMENTS:
        return None
    if Path(repo.removesuffix(".git")).suffix.lower() in _SOURCE_FILE_EXTENSIONS:
        return None
    return core


def relativize_session_external_refs(
    refs: Sequence[str],
    *,
    session_dir: Path | str | None = None,
    literature_dir: _PathRoots = None,
    repos_dir: _PathRoots = None,
) -> list[str]:
    """Rewrite `SharedCache` or session-local absolute paths into portable relative paths without rejecting free text."""
    result: list[str] = []
    has_explicit_roots = bool(_nonempty_roots(literature_dir) or _nonempty_roots(repos_dir))
    for raw_ref in refs:
        cleaned = " ".join(str(raw_ref).split()).strip()
        if not cleaned:
            continue
        core = _unwrap_external_ref_core(cleaned)
        slashed = core.replace("\\", "/")
        is_abs = slashed.startswith(("/", "~")) or bool(_WIN_DRIVE_RE.match(slashed))
        item: str | None = None
        if has_explicit_roots and core and (
            cache_pair := extract_portable_cache_ref(
                core, literature_dir=literature_dir, repos_dir=repos_dir
            )
        ):
            item = f"cache/{cache_pair[0]}/{cache_pair[1]}"
        if item is None and is_abs and session_dir:
            item = _relative_subpath_under(core, session_dir)
        if item is None:
            item = (
                normalize_external_reference(
                    cleaned, literature_dir=literature_dir, repos_dir=repos_dir
                )
                or cleaned
            )
        if item not in result:
            result.append(item)
    return result


_ARXIV_NEW_OR_OLD_ID_RE = re.compile(
    r"(?:arxiv:\s*|arxiv\.org/(?:abs|pdf|html|src|e-print)/|ar5iv\.labs\.arxiv\.org/html/)"
    r"(\d{4}\.\d{4,5}|[a-z-]+/\d{7})(?:v\d+)?(?:\.pdf|\.html?|\.tex)?",
    re.IGNORECASE,
)
_CACHE_FILENAME_ARXIV_ID_RE = re.compile(
    r"(?<![0-9])(\d{4}\.\d{4,5})(?:v\d+)?(?![0-9])",
)
_DOI_EXTRACT_RE = re.compile(
    r"(?:^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)|^)(10\.\d{4,9}/\S+)",
    re.IGNORECASE,
)
_OPENREVIEW_EXTRACT_RE = re.compile(
    r"(?:^openreview:\s*|openreview\.net/(?:forum|pdf)\?[^#\s]*\bid=)([A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_OPENALEX_EXTRACT_RE = re.compile(
    r"(?:^openalex:\s*|openalex\.org/)(W\d+)",
    re.IGNORECASE,
)
_CODE_HOST_URL_RE = re.compile(
    r"^(?:https?://(?:www\.)?)?(github\.com|gitlab\.com|bitbucket\.org|huggingface\.co|hf\.co)/"
    r"(?:(?:datasets|spaces|models)/)?"
    r"([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?(?:/(issues|pull|discussions)/(\d+)|(?:/.*)?)$",
    re.IGNORECASE,
)
_REPO_SHORTHAND_EXTRACT_RE = re.compile(
    r"^(?:(?:repo|gh|github):\s*)?([A-Za-z0-9][A-Za-z0-9_.-]{0,38})/([A-Za-z0-9][A-Za-z0-9_.-]{0,99}?)(?:\.git)?(?:#(\d+)|@[A-Za-z0-9_./-]+)?$",
    re.IGNORECASE,
)
_GIT_ORIGIN_URL_RE = re.compile(r"^\s*url\s*=\s*(\S+)\s*$", re.MULTILINE)


def _read_cached_repo_origin_url(repo_path: Path) -> str | None:
    """Read the `remote "origin"` URL from a cached Git repository without spawning subprocesses."""
    git_entry = repo_path / ".git"
    config_candidates: list[Path] = []
    if git_entry.is_dir():
        config_candidates.append(git_entry / "config")
    elif (repo_path / "config").is_file() and (repo_path / "HEAD").is_file():
        config_candidates.append(repo_path / "config")
    elif git_entry.is_file():
        with suppress(OSError, UnicodeError):
            first_line = git_entry.read_text(encoding="utf-8", errors="replace").splitlines()[0]
            if first_line.lower().startswith("gitdir:"):
                raw_gitdir = first_line.split(":", 1)[1].strip()
                gd = Path(raw_gitdir)
                resolved_gd = gd if gd.is_absolute() else (repo_path / gd)
                config_candidates.append(resolved_gd / "config")
    for cfg in config_candidates:
        if not cfg.is_file():
            continue
        with suppress(OSError, UnicodeError):
            text = cfg.read_text(encoding="utf-8", errors="replace")
            in_origin = False
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("["):
                    in_origin = stripped.lower() == '[remote "origin"]'
                elif in_origin and (m := _GIT_ORIGIN_URL_RE.match(line)):
                    raw_url = m.group(1).strip()
                    if raw_url.startswith("git@") and ":" in raw_url:
                        host_part, path_part = raw_url.removeprefix("git@").split(":", 1)
                        return f"https://{host_part}/{path_part}"
                    return raw_url
    return None


def canonical_external_reference_key(
    ref: str,
    *,
    literature_dir: Path | None = None,
    repos_dir: Path | None = None,
    authorized_roots: _PathRoots = None,
) -> str:
    """Return a canonical paper/repo identity key so paired URL + `cache/` refs deduplicate cleanly.

    Collapses equivalent arXiv URLs/IDs/cached PDFs (`arxiv:<id>`), DOIs (`doi:<id>`), OpenReview
    IDs (`openreview:<id>`), OpenAlex IDs (`openalex:<wid>`), GitHub/GitLab/HF/Bitbucket repo
    URLs/shorthands/cached clones (`github:<org>/<repo>`), and duplicate `cache/{literature,repos}`
    paths into one deterministic key.
    """
    normalized = (
        normalize_external_reference(
            ref,
            literature_dir=literature_dir,
            repos_dir=repos_dir,
            authorized_roots=authorized_roots,
        )
        or " ".join(str(ref).split()).strip()
    )
    if not normalized:
        return ""
    norm_slashes = normalized.replace("\\", "/")

    if arxiv_match := _ARXIV_NEW_OR_OLD_ID_RE.search(norm_slashes):
        return f"arxiv:{arxiv_match.group(1).lower()}"

    if doi_match := _DOI_EXTRACT_RE.match(norm_slashes):
        return f"doi:{doi_match.group(1).lower().rstrip('/')}"

    if or_match := _OPENREVIEW_EXTRACT_RE.search(norm_slashes):
        return f"openreview:{or_match.group(1)}"

    if oa_match := _OPENALEX_EXTRACT_RE.search(norm_slashes):
        return f"openalex:{oa_match.group(1).upper()}"

    if cache_pair := extract_portable_cache_ref(
        norm_slashes,
        literature_dir=literature_dir,
        repos_dir=repos_dir,
    ):
        kind, rel = cache_pair
        if kind == "literature":
            stem = Path(rel).name
            if lit_arxiv := (
                _CACHE_FILENAME_ARXIV_ID_RE.search(stem) or _CACHE_FILENAME_ARXIV_ID_RE.search(rel)
            ):
                return f"arxiv:{lit_arxiv.group(1).lower()}"
            return f"cache:literature/{rel.lower()}"
        if kind == "repos" and repos_dir is not None:
            resolved_repos = safe_expanduser(repos_dir)
            if resolved_repos is not None:
                repo_cand = resolved_repos / rel
                while repo_cand != resolved_repos and repo_cand != repo_cand.parent:
                    if repo_cand.is_dir():
                        origin_url = _read_cached_repo_origin_url(repo_cand)
                        if origin_url:
                            origin_key = canonical_external_reference_key(origin_url)
                            if origin_key:
                                return origin_key
                    repo_cand = repo_cand.parent
        return f"cache:repos/{rel.lower()}"

    if host_match := _CODE_HOST_URL_RE.match(norm_slashes):
        raw_host = host_match.group(1).lower()
        host_tag = (
            "github"
            if raw_host == "github.com"
            else (
                "gitlab"
                if raw_host == "gitlab.com"
                else ("bitbucket" if raw_host == "bitbucket.org" else "hf")
            )
        )
        org, repo = host_match.group(2).lower(), host_match.group(3).lower()
        item_kind, item_num = host_match.group(4), host_match.group(5)
        suffix = f"#{item_num}" if (item_kind and item_num) else ""
        return f"{host_tag}:{org}/{repo}{suffix}"

    if "://" not in norm_slashes and (short_match := _REPO_SHORTHAND_EXTRACT_RE.match(norm_slashes)):
        org, repo, issue_num = (
            short_match.group(1).lower(),
            short_match.group(2).lower(),
            short_match.group(3),
        )
        suffix = f"#{issue_num}" if issue_num else ""
        return f"github:{org}/{repo}{suffix}"

    lower = norm_slashes.lower()
    if lower.startswith(("http://", "https://")):
        stripped = lower.split("#", 1)[0].rstrip("/")
        if stripped.startswith("http://"):
            stripped = "https://" + stripped[len("http://") :]
        return stripped
    return lower


def deduplicate_external_references(
    refs: Sequence[str],
    *,
    literature_dir: Path | None = None,
    repos_dir: Path | None = None,
    authorized_roots: _PathRoots = None,
) -> list[str]:
    """Deduplicate normalized external references by canonical paper/repo ID preserving first-seen order."""
    deduped: list[str] = []
    seen_keys: set[str] = set()
    repo_basenames_seen: set[str] = set()
    for raw_ref in refs:
        canonical = normalize_external_reference(
            raw_ref,
            literature_dir=literature_dir,
            repos_dir=repos_dir,
            authorized_roots=authorized_roots,
        )
        if canonical is None:
            continue
        key = canonical_external_reference_key(
            canonical,
            literature_dir=literature_dir,
            repos_dir=repos_dir,
            authorized_roots=authorized_roots,
        )
        if not key or key in seen_keys:
            continue
        # Also collapse `cache/repos/<repo>` against an already-listed `github:<org>/<repo>` when
        # no `.git/config` remote was readable on disk.
        if key.startswith("cache:repos/"):
            tail_name = Path(key.removeprefix("cache:repos/")).name.lower()
            if tail_name in repo_basenames_seen:
                continue
        seen_keys.add(key)
        if key.startswith(("github:", "gitlab:", "hf:", "bitbucket:")) and "#" not in key:
            repo_basenames_seen.add(key.split("/", 1)[-1].lower())
        deduped.append(canonical)
    return deduped


def is_genuine_external_reference(
    ref: str,
    *,
    authorized_roots: _PathRoots = None,
) -> bool:
    """Return `True` for external URLs, paper/repo IDs, `cache/` assets, or authorized read-only public refs."""
    return normalize_external_reference(ref, authorized_roots=authorized_roots) is not None


def has_external_primary_grounding(
    item: ExplorationItem,
    *,
    authorized_roots: _PathRoots = None,
) -> bool:
    """Return `True` when `item` records genuine `external_refs` (or authorized public refs) or cites cached repos/papers."""
    if any(
        is_genuine_external_reference(ref, authorized_roots=authorized_roots)
        for ref in item.external_refs
    ):
        return True
    blob = "\n".join(
        part for part in (item.description, item.analysis_summary or "") if part and part.strip()
    )
    return bool(blob and _EXTERNAL_REF_HINT_RE.search(blob))


def _is_milestone_promotion_pool(
    items: Sequence[ExplorationItem],
    *,
    landmarks: Sequence[ReferenceLandmark] = (),
    workflow_name: str = "",
) -> bool:
    """Return `True` when `items` advances via blind-reviewed `mature` milestones rather than quantitative metrics."""
    clean_wf = workflow_name.strip().lower()
    if clean_wf in ("forersi-maintain", "rsi-default"):
        return True
    if clean_wf in ("task-default", "task-inference"):
        return False
    non_base = [it for it in items if it.exploration_id != BASELINE_ID]
    if (
        non_base
        and any(it.workgroup_name in ("maintainers", "supervisors") for it in non_base)
        and not any(it.workgroup_name == "explorers" for it in non_base)
    ):
        return True
    return not landmarks and not any(
        it.measurements or it.prior_stage_evaluations or it.target_metrics
        for it in items
    )


def count_trailing_closed_door_candidates(
    items: Sequence[ExplorationItem],
    *,
    session_external_refs: Sequence[str] = (),
    no_external_benchmarks: bool = False,
    workflow_name: str = "",
    authorized_roots: _PathRoots = None,
) -> int:
    """Count trailing settled session-native candidates lacking external primary grounding and failing to promote.

    Respects `no_external_benchmarks=True` on self-contained tasks, session-level external primary
    references (such as `forersi-maintain`'s `checkpoint.external_primary_references`), authorized
    task-declared read-only public reference roots, outer `rsi-default` workflow overlay candidates,
    and non-quantitative milestone `mature` promotions.
    """
    if no_external_benchmarks:
        return 0
    clean_wf = workflow_name.strip().lower()
    if clean_wf == "rsi-default" or (
        not clean_wf
        and any(
            it.workgroup_name == "supervisors" for it in items if it.exploration_id != BASELINE_ID
        )
    ):
        return 0
    is_milestone_pool = _is_milestone_promotion_pool(items, workflow_name=clean_wf)
    has_session_ext_grounding = any(
        is_genuine_external_reference(ref, authorized_roots=authorized_roots)
        for ref in session_external_refs
    )
    if is_milestone_pool and has_session_ext_grounding:
        return 0

    candidates = [
        (index, item)
        for index, item in enumerate(items)
        if item.exploration_id != BASELINE_ID
        and item.reused_from is None
        and item.status in ("mature", "retired")
        and (is_milestone_pool or not is_unprobed_draft_retirement(item))
        and not _is_superseded_zero_hw_draft(item)
    ]
    ordered = sorted(candidates, key=lambda entry: item_settlement_order_key(entry[0], entry[1]))
    streak = 0
    for _, item in reversed(ordered):
        promoted = item.status == "mature" and (
            is_milestone_pool or has_canonical_valid_measurements(item)
        )
        if has_external_primary_grounding(item, authorized_roots=authorized_roots) or promoted:
            break
        streak += 1
    return streak


def summarize_research_grounding(
    items: Sequence[ExplorationItem],
    *,
    session_external_refs: Sequence[str] = (),
    no_external_benchmarks: bool = False,
    workflow_name: str = "",
    authorized_roots: _PathRoots = None,
) -> tuple[int, int, int]:
    """Return `(non_baseline_candidates, externally_grounded_count, trailing_closed_door_streak)`."""
    non_base = [
        item
        for item in items
        if item.exploration_id != BASELINE_ID
        and item.reused_from is None
        and item.status != "rejected"
        and not _is_superseded_zero_hw_draft(item)
    ]
    session_grounded = _is_milestone_promotion_pool(
        items,
        workflow_name=workflow_name,
    ) and any(
        is_genuine_external_reference(ref, authorized_roots=authorized_roots)
        for ref in session_external_refs
    )
    grounded = (
        len(non_base)
        if session_grounded
        else sum(
            1
            for item in non_base
            if has_external_primary_grounding(item, authorized_roots=authorized_roots)
        )
    )
    return (
        len(non_base),
        grounded,
        count_trailing_closed_door_candidates(
            items,
            session_external_refs=session_external_refs,
            no_external_benchmarks=no_external_benchmarks,
            workflow_name=workflow_name,
            authorized_roots=authorized_roots,
        ),
    )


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
    if not is_zero_hardware_local_retirement(item):
        return False
    reason = (item.branch_stop_reason or "").strip()
    return reason.startswith(SUPERSEDED_STOP_PREFIX) or "superseded" in reason.lower()


def transitive_non_baseline_ancestors(
    parents: Sequence[str],
    ancestors_by_id: Mapping[str, frozenset[str]],
) -> frozenset[str]:
    """Return the transitive closure of non-`#0` parent IDs for redundant-synthesis detection."""
    closure: set[str] = set()
    for raw_pid in parents:
        pid = raw_pid.strip().lstrip("#")
        if not pid or pid == BASELINE_ID:
            continue
        closure.add(pid)
        for anc in ancestors_by_id.get(pid, ()):
            if anc and anc != BASELINE_ID:
                closure.add(anc)
    return frozenset(closure)


def summarize_synthesis_cadence(
    items: Sequence[ExplorationItem],
    *,
    max_inflight_merges: int = MAX_INFLIGHT_SYNTHESIS_NODES,
    min_non_merge_spacing: int = MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES,
) -> SynthesisCadenceSummary:
    """Measure live multi-parent synthesis occupancy, non-merge node spacing, and transitive subset-merge overlaps."""
    items_by_id = {eid: item for item in items if (eid := (item.exploration_id or "").strip())}
    ancestors_by_id = compute_ancestors_map(items)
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
            or is_zero_hardware_local_retirement(item)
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
    reference_merges: list[tuple[int, str, tuple[str, ...], frozenset[str], str]] = [
        *(
            (
                idx,
                mid,
                mparents,
                transitive_non_baseline_ancestors(mparents, ancestors_by_id),
                "mature",
            )
            for idx, (mid, mparents) in enumerate(mature_merges)
        ),
        *(
            (
                len(mature_merges) + idx,
                aid,
                aparents,
                transitive_non_baseline_ancestors(aparents, ancestors_by_id),
                astatus,
            )
            for idx, (aid, aparents, astatus) in enumerate(active_merges)
        ),
    ]
    for a_idx, (aid, aparents, _) in enumerate(active_merges):
        aclosure = transitive_non_baseline_ancestors(aparents, ancestors_by_id)
        a_rank = len(mature_merges) + a_idx
        for b_rank, bid, bparents, bclosure, bstatus in reference_merges:
            if bid == aid:
                continue
            if aclosure < bclosure or (aclosure == bclosure and b_rank < a_rank):
                a_txt = "+".join(f"#{p}" for p in aparents)
                b_txt = "+".join(f"#{p}" for p in bparents)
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
    max_inflight_merges: int = MAX_INFLIGHT_SYNTHESIS_NODES,
    min_non_merge_spacing: int = MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES,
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


def map_superseded_parents(items: Sequence[ExplorationItem]) -> dict[str, str]:
    """Map each unsettled candidate to its parents that already have newer `mature` descendants.

    A non-`#0` parent counts as superseded when some `mature` node outside the candidate's own
    lineage descends from it; the note names the latest such descendant in settlement order
    (`superseded parent #13 -> mature #47`). Promotions on sibling branches never mark a candidate
    anchored on the newest trunk, and `#0` is skipped because every node descends from it.
    Called by the `Experimenter` queue menus and the `Watchdog`/`Coordinator` queue backlog line.
    """
    ancestors_by_id = compute_ancestors_map(items)
    mature_newest_first = [
        (mature_id, ancestors_by_id.get(mature_id, frozenset()))
        for _, item in sorted(
            enumerate(items),
            key=lambda entry: item_settlement_order_key(entry[0], entry[1]),
            reverse=True,
        )
        if item.status == "mature" and (mature_id := item.exploration_id) not in (None, BASELINE_ID)
    ]
    notes: dict[str, str] = {}
    for item in items:
        candidate_id = item.exploration_id
        if not candidate_id or item.status not in ACTIVE_EXPLORATION_STATUSES:
            continue
        lineage = ancestors_by_id.get(candidate_id, frozenset())
        clauses = [
            f"superseded parent #{parent_id} -> mature #{newest_id}"
            for parent_id in _unique_parent_ids(item)
            if parent_id != BASELINE_ID
            and (
                newest_id := next(
                    (
                        mature_id
                        for mature_id, mature_ancestors in mature_newest_first
                        if parent_id in mature_ancestors and mature_id not in lineage
                    ),
                    None,
                )
            )
        ]
        if clauses:
            notes[candidate_id] = ", ".join(clauses)
    return notes


def compute_settled_since_primary_advance(
    items: Sequence[ExplorationItem],
    *,
    landmarks: Sequence[ReferenceLandmark] = (),
    workflow_name: str = "",
) -> int:
    """Count settled session candidates since the frontier last crossed an active floor/target milestone (or promoted a milestone).

    On quantitative evaluation pools (`task-*`), advances strictly on `mature` nodes carrying
    canonical global `status="valid"` improvements, excluding screen-only (`reference`) or
    unmeasured `mature` nodes, zero-hardware fast probe self-retirements (`has_experiment=False`),
    queue dedupes (`disposition="supersede"`), sub-floor micro-gains on any axis where a stronger
    reproducible external floor (`oss_floor` / `official_reference`) remains unbeaten and
    unfalsified, and sub-target or unanchored auxiliary micro-promotions while any unfalsified
    floor or `leaderboard_target` milestone remains unbeaten. On milestone-promotion pools
    (`forersi-maintain`, outer `rsi-default`, or qualitative zero-metric pools), each
    blind-reviewed `status == "mature"` promotion resets stagnation to `0` while rejected/retired
    candidates increment the streak.
    """
    item_list = list(items)
    settled_session = [
        (index, item)
        for index, item in enumerate(item_list)
        if item.exploration_id != BASELINE_ID
        and item.reused_from is None
        and item.status in ("mature", "retired")
    ]
    if not settled_session:
        return 0

    ordered_settled = sorted(
        settled_session,
        key=lambda entry: item_settlement_order_key(entry[0], entry[1]),
    )
    if _is_milestone_promotion_pool(item_list, landmarks=landmarks, workflow_name=workflow_name):
        stagnant = 0
        for _, candidate in ordered_settled:
            if candidate.status == "mature":
                stagnant = 0
            elif not _is_superseded_zero_hw_draft(candidate):
                stagnant += 1
        return stagnant

    baseline_index, grouped = group_measurements(item_list, include_stage_history=False)
    comparable = comparable_groups(item_list, grouped)

    strongest_floor_by_key: dict[ComparisonKey, tuple[ReferenceLandmark, float]] = {}
    milestones_by_key: dict[ComparisonKey, tuple[tuple[ReferenceLandmark, float], ...]] = {}
    ceiling_bound_by_key: dict[ComparisonKey, tuple[ReferenceLandmark, float]] = {}
    if landmarks:
        for key in comparable:
            higher = key[3] == "higher"
            gap_summary = evaluate_landmark_gaps(key, None, landmarks)
            milestones: list[tuple[ReferenceLandmark, float]] = []
            floor_oriented_bound: float | None = None
            if gap_summary.strongest_floor is not None:
                floor_landmark = gap_summary.strongest_floor
                floor_oriented = floor_landmark.value if higher else -floor_landmark.value
                strongest_floor_by_key[key] = (floor_landmark, floor_oriented)
                milestones.append((floor_landmark, floor_oriented))
                floor_oriented_bound = floor_oriented
            for target_landmark in gap_summary.matched_landmarks:
                if target_landmark.kind == "theoretical_bound":
                    if not target_landmark.falsified_by_checker:
                        bound_oriented = target_landmark.value if higher else -target_landmark.value
                        existing_bound = ceiling_bound_by_key.get(key)
                        if existing_bound is None or bound_oriented > existing_bound[1]:
                            ceiling_bound_by_key[key] = (target_landmark, bound_oriented)
                    continue
                if target_landmark.kind != "leaderboard_target":
                    continue
                target_oriented = target_landmark.value if higher else -target_landmark.value
                if floor_oriented_bound is not None and target_oriented < floor_oriented_bound:
                    continue
                milestones.append((target_landmark, target_oriented))
            if milestones:
                milestones.sort(key=lambda pair: pair[1])
                milestones_by_key[key] = tuple(milestones)

    running_best: dict[ComparisonKey, float] = {}
    for key, observations in comparable.items():
        direction = key[3]
        baseline_measurement = comparison_baseline(observations, baseline_index)
        if baseline_measurement is not None:
            running_best[key] = (
                baseline_measurement.value if direction == "higher" else -baseline_measurement.value
            )
        for observation in observations:
            source_item = item_list[observation.index]
            if (
                (observation.exploration_id == BASELINE_ID or source_item.reused_from is not None)
                and observation.measurement.status == "valid"
                and observation.measurement.value is not None
            ):
                oriented = (
                    observation.measurement.value
                    if direction == "higher"
                    else -observation.measurement.value
                )
                previous = running_best.get(key)
                if previous is None or oriented > previous:
                    running_best[key] = oriented

    has_any_comparable_metrics = bool(comparable)
    stagnant = 0
    for _, candidate in ordered_settled:
        if is_unprobed_draft_retirement(candidate):
            continue
        advanced = False
        if has_any_comparable_metrics:
            valid_conds = set(canonical_valid_conditions(candidate.measurements))
            improved_anchored_milestone = False
            improved_unanchored = False
            for measurement in candidate.measurements:
                if measurement.status != "valid" or measurement.value is None:
                    continue
                metric_key: ComparisonKey = (
                    measurement.condition,
                    measurement.metric,
                    measurement.unit,
                    measurement.direction,
                )
                if metric_key not in comparable:
                    continue
                oriented_value = (
                    measurement.value if measurement.direction == "higher" else -measurement.value
                )
                prior_best = running_best.get(metric_key)
                if prior_best is None or oriented_value > prior_best + 1e-12:
                    gain = (oriented_value - prior_best) if prior_best is not None else None
                    # Continuous post-floor noise filter: once floors/targets are met, avoid
                    # resetting stagnation on sub-0.1% floating-point/measurement jitter while
                    # still crediting any genuine improvement closing >=0.5% of remaining
                    # theoretical headroom near a ceiling.
                    is_meaningful_gain = True
                    if gain is not None and prior_best is not None:
                        rel_gain = gain / max(abs(prior_best), 1e-12)
                        ceiling_entry = ceiling_bound_by_key.get(metric_key)
                        if ceiling_entry is not None and ceiling_entry[1] > prior_best + 1e-12:
                            headroom = ceiling_entry[1] - prior_best
                            headroom_closed = gain / headroom
                            is_meaningful_gain = headroom_closed >= 0.005 or rel_gain >= 0.0025
                        else:
                            is_meaningful_gain = rel_gain >= 0.001
                    is_canonical_mature_valid = (
                        candidate.status == "mature"
                        and measurement.condition in valid_conds
                        and (
                            not measurement.scope
                            or measurement.scope.strip().lower() == "global"
                        )
                    )
                    if is_canonical_mature_valid:
                        running_best[metric_key] = oriented_value
                        floor_entry = strongest_floor_by_key.get(metric_key)
                        if floor_entry is not None:
                            floor_landmark, floor_oriented = floor_entry
                            tolerance = max(1e-12, abs(floor_landmark.value) * 1e-9)
                            if (
                                oriented_value < floor_oriented - tolerance
                                and not floor_landmark.falsified_by_checker
                            ):
                                continue
                        unbeaten_milestones = [
                            (landmark, landmark_oriented)
                            for landmark, landmark_oriented in milestones_by_key.get(metric_key, ())
                            if not landmark.falsified_by_checker
                            and (
                                prior_best is None
                                or prior_best
                                < landmark_oriented - max(1e-12, abs(landmark.value) * 1e-9)
                            )
                        ]
                        if unbeaten_milestones and not any(
                            oriented_value
                            >= landmark_oriented - max(1e-12, abs(landmark.value) * 1e-9)
                            for landmark, landmark_oriented in unbeaten_milestones
                        ):
                            continue
                        if not unbeaten_milestones and not is_meaningful_gain:
                            continue
                        if metric_key in milestones_by_key:
                            improved_anchored_milestone = True
                        else:
                            improved_unanchored = True
            if improved_anchored_milestone:
                advanced = True
            elif improved_unanchored:
                has_unmet_active_milestone = any(
                    not milestone_lm.falsified_by_checker
                    and (
                        (best_val := running_best.get(milestone_key)) is None
                        or best_val
                        < milestone_oriented - max(1e-12, abs(milestone_lm.value) * 1e-9)
                    )
                    for milestone_key, key_milestones in milestones_by_key.items()
                    for milestone_lm, milestone_oriented in key_milestones
                )
                if not has_unmet_active_milestone:
                    advanced = True
        elif candidate.status == "mature":
            advanced = True
        stagnant = 0 if advanced else stagnant + 1
    return stagnant


_FOOTPRINT_CACHE_MAXSIZE = 512
_FOOTPRINT_CACHE_LOCK = threading.Lock()
_IMMUTABLE_WORKSPACE_FOOTPRINT_CACHE: OrderedDict[
    tuple[str, str],
    tuple[int, int, tuple[tuple[str, int], ...], dict[str, tuple[tuple[str, int], ...]]],
] = OrderedDict()


def collect_workspace_code_footprint(
    workspace_path: Path | None,
    *,
    shared_directory: Path | None = None,
    baseline_total_lines: int | None = None,
    parent_total_lines: int | None = None,
    touched_relative_paths: Sequence[str] = (),
    workspace_fingerprint: str | None = None,
) -> dict[str, object]:
    """Measure source file count, total lines, top largest files, touched-directory density, and `shared/` clutter.

    Pass `workspace_fingerprint` strictly for immutable settled checkouts (`#0` or `mature`/`retired`
    nodes with a verified or submitted fingerprint) to reuse cached workspace scans in O(1) while
    scanning mutable checkouts and `shared_directory` live on disk.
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
                if entry.is_dir():
                    if entry.name not in FOOTPRINT_SKIP_DIRS:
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

    sh_files, sh_lines, sh_top, _ = (
        scan_tree(shared_directory.expanduser().resolve())
        if shared_directory is not None
        else (0, 0, (), {})
    )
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
        "shared_files": sh_files,
        "shared_total_lines": sh_lines,
        "shared_top_files": list(sh_top[:3]),
    }


@dataclass(frozen=True, slots=True)
class UnabsorbedFrontierNodes:
    """Settled `mature` branches and reusable `retired` nodes not yet in leading trunk ancestry."""

    primary_leader_id: str
    absorbed_ancestor_ids: frozenset[str]
    unabsorbed_mature: tuple[ExplorationItem, ...] = ()
    reusable_retired: tuple[ExplorationItem, ...] = ()

    @property
    def has_any(self) -> bool:
        """Return True when at least one unabsorbed frontier node awaits synthesis or branching."""
        return bool(self.unabsorbed_mature or self.reusable_retired)


def infer_primary_mature_leader_id(items: Sequence[ExplorationItem]) -> str:
    """Resolve the leading `mature` trunk ID from canonical global `status='valid'` measurements."""
    item_list = list(items)
    scored_mature = [
        (idx, it)
        for idx, it in enumerate(item_list)
        if it.status == "mature"
        and it.exploration_id not in (None, BASELINE_ID)
        and not it.cleanup_pending
        and has_canonical_valid_measurements(it)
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
        newest = max(any_mature, key=lambda pair: item_settlement_order_key(pair[0], pair[1]))
        return newest[1].exploration_id or BASELINE_ID

    canonical_conds_by_id = {
        it.exploration_id: set(canonical_valid_conditions(it.measurements))
        for _, it in scored_mature
        if it.exploration_id is not None
    }
    base_idx, m_groups = group_measurements(item_list)
    comp_groups = comparable_groups(item_list, m_groups)
    baselines = {k: comparison_baseline(obs, base_idx) for k, obs in comp_groups.items()}
    best_wins: dict[str, int] = {}
    for (_, _, _, direction), obs_rows in comp_groups.items():
        mature_valid = [
            obs
            for obs in obs_rows
            if obs.is_mature
            and obs.exploration_id != BASELINE_ID
            and obs.measurement.status == "valid"
            and obs.measurement.value is not None
            and obs.measurement.condition in canonical_conds_by_id.get(obs.exploration_id, ())
            and (
                not obs.measurement.scope
                or obs.measurement.scope.strip().lower() == "global"
            )
        ]
        if not mature_valid:
            continue
        best_val = (
            max(
                float(o.measurement.value) for o in mature_valid if o.measurement.value is not None
            )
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
        valid_conds = set(canonical_valid_conditions(cand.measurements))
        gains: list[float] = []
        for m in cand.measurements:
            if m.condition in valid_conds and m.status == "valid" and m.value is not None:
                mk = (m.condition, m.metric, m.unit, m.direction)
                g = improvement_percent(m, baselines.get(mk))
                if g is not None:
                    gains.append(g)
        mean_gain = (sum(gains) / len(gains)) if gains else float("-inf")
        return (
            best_wins.get(cid, 0),
            len(valid_conds),
            mean_gain,
            item_settlement_order_key(idx, cand),
        )

    best_pair = max(scored_mature, key=rank_key)
    return best_pair[1].exploration_id or BASELINE_ID


def find_unabsorbed_frontier_nodes(
    items: Sequence[ExplorationItem],
    *,
    primary_leader_id: str | None = None,
) -> UnabsorbedFrontierNodes:
    """Identify settled `mature` branches and reusable `retired` nodes not yet absorbed into the leading `mature` trunk.

    A settled node retires naturally from the unabsorbed sets once it enters the transitive
    `parent_exploration_ids` ancestor closure of `primary_leader_id` (or once a newer `mature`
    descendant already supersedes it on its own branch).
    """
    item_list = list(items)
    ancestors_by_id = compute_ancestors_map(item_list)
    resolved_leader = (
        primary_leader_id.strip().lstrip("#")
        if primary_leader_id and primary_leader_id.strip()
        else infer_primary_mature_leader_id(item_list)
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
        key=lambda pair: item_settlement_order_key(pair[0], pair[1]),
        reverse=True,
    )
    unabsorbed_mature: list[ExplorationItem] = []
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
            unabsorbed_mature.append(cand)
            continue
        if cand.status == "retired" and cand.reusable_contributions:
            stop_low = (cand.branch_stop_reason or "").lower()
            if any(tok in stop_low for tok in falsified_tokens):
                continue
            if cand.measurements and all(m.status == "failed" for m in cand.measurements):
                continue
            reusable_retired.append(cand)

    return UnabsorbedFrontierNodes(
        primary_leader_id=resolved_leader,
        absorbed_ancestor_ids=leader_closure,
        unabsorbed_mature=tuple(unabsorbed_mature),
        reusable_retired=tuple(reusable_retired),
    )


def item_settlement_order_key(index: int, item: ExplorationItem) -> tuple[int, float, int]:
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
