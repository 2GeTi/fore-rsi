# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lineage anchor validation, frontier comparison catalog, stagnation metrics, and code footprints.

Provides pure analytical queries over `ExplorationPool` snapshots and candidate checkouts without
coupling graph analysis to SQLite connection management.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.workflow_runtimes.exploration_pool.models import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
)
from forersi.workflow_runtimes.metric_comparisons import (
    BASELINE_ID,
    ComparisonKey,
    Observation,
    comparable_groups,
    comparison_baseline,
    evaluate_landmark_gaps,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.pool import ExplorationPool
    from forersi.workflow_runtimes.task_state import ReferenceLandmark

__all__ = [
    "build_comparison_catalog",
    "collect_workspace_code_footprint",
    "compute_settled_since_primary_advance",
    "validate_and_select_parent_anchors",
]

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


def item_settlement_order_key(index: int, item: ExplorationItem) -> tuple[int, float, int]:
    """Return a deterministic `(tier, timestamp_or_step, pool_index)` settlement order key."""
    if item.completed_at_seconds is not None:
        return (0, float(item.completed_at_seconds), index)
    if item.measured_at_seconds is not None:
        return (0, float(item.measured_at_seconds), index)
    if item.evaluation_step is not None:
        return (1, float(item.evaluation_step), index)
    return (2, float(index), index)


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
        if parent_item.status in ACTIVE_EXPLORATION_STATUSES:
            raise ValueError(
                f"Parent exploration `#{pid}` is still unsettled (`status={parent_item.status!r}`); "
                "wait until it settles or branch from a settled `mature` frontier node (or `'0'`)."
            )
        parent_items[pid] = parent_item

    has_mature_or_baseline_anchor = any(
        parent_items[pid].status == "mature"
        or (pid == BASELINE_ID and parent_items[pid].status in ("mature", "retired"))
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
    ordered_keys: list[ComparisonKey] = []
    seen: set[ComparisonKey] = set()
    for item in items:
        if item.status == "rejected":
            continue
        for target in item.target_metrics:
            key = target.comparison_key()
            if key not in seen:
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

    catalog: list[dict[str, object]] = []
    for key in ordered_keys:
        condition, metric, unit, direction = key
        observations = grouped.get(key, [])
        resolved = comparison_baseline(observations, baseline_index) if observations else None
        best_obs: Observation | None = None
        best_oriented: float | None = None
        for obs in observations:
            if obs.measurement.status != "valid" or obs.measurement.value is None:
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


def compute_settled_since_primary_advance(items: Sequence[ExplorationItem]) -> int:
    """Count settled session candidates since the primary frontier last genuinely advanced.

    Excludes `adopted_conditions=[]` stepping-stone/foundation nodes and non-advancing secondary
    commits from resetting the stagnation counter so prolonged primary-metric plateaus trigger
    fresh cross-disciplinary `STUDY_PRIMARY` restudy reliably.
    """
    item_list = list(items)
    settled_session = [
        (idx, item)
        for idx, item in enumerate(item_list)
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
    baseline_index, grouped = group_measurements(item_list, include_stage_history=False)
    comparable = comparable_groups(item_list, grouped)

    running_best: dict[ComparisonKey, float] = {}
    for key, observations in comparable.items():
        direction = key[3]
        base = comparison_baseline(observations, baseline_index)
        if base is not None:
            running_best[key] = base.value if direction == "higher" else -base.value
        for obs in observations:
            src_item = item_list[obs.index]
            if (
                (obs.exploration_id == BASELINE_ID or src_item.reused_from is not None)
                and obs.measurement.status == "valid"
                and obs.measurement.value is not None
            ):
                oriented = (
                    obs.measurement.value if direction == "higher" else -obs.measurement.value
                )
                prev = running_best.get(key)
                if prev is None or oriented > prev:
                    running_best[key] = oriented

    has_any_comparable_metrics = bool(comparable)
    stagnant = 0
    for _, candidate in ordered_settled:
        advanced = False
        if has_any_comparable_metrics:
            for meas in candidate.measurements:
                if meas.status != "valid" or meas.value is None:
                    continue
                mkey: ComparisonKey = (meas.condition, meas.metric, meas.unit, meas.direction)
                if mkey not in comparable:
                    continue
                oriented_val = meas.value if meas.direction == "higher" else -meas.value
                prior_best = running_best.get(mkey)
                if prior_best is None or oriented_val > prior_best + 1e-12:
                    running_best[mkey] = oriented_val
                    if candidate.status == "mature" and candidate.adopted_conditions:
                        advanced = True
        elif candidate.status == "mature" and candidate.adopted_conditions:
            advanced = True
        stagnant = 0 if advanced else stagnant + 1
    return stagnant


def collect_workspace_code_footprint(
    workspace_path: Path | None,
    *,
    shared_directory: Path | None = None,
    baseline_total_lines: int | None = None,
) -> dict[str, object]:
    """Measure source file count, total lines, top-3 largest files, and `shared/` clutter O(files)."""

    def scan_tree(root: Path, *, max_files: int = 800) -> tuple[int, int, list[tuple[str, int]]]:
        if not root.is_dir():
            return 0, 0, []
        files_n = 0
        total_lines = 0
        ranked: list[tuple[str, int]] = []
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
        ranked.sort(key=lambda pair: (-pair[1], pair[0]))
        return files_n, total_lines, ranked[:3]

    ws_files, ws_lines, ws_top = (
        scan_tree(workspace_path.expanduser().resolve())
        if workspace_path is not None
        else (0, 0, [])
    )
    sh_files, sh_lines, sh_top = (
        scan_tree(shared_directory.expanduser().resolve())
        if shared_directory is not None
        else (0, 0, [])
    )
    delta_vs_baseline = (
        ws_lines - baseline_total_lines
        if (baseline_total_lines is not None and workspace_path is not None and ws_files > 0)
        else None
    )
    return {
        "source_files": ws_files,
        "total_lines": ws_lines,
        "delta_vs_baseline_lines": delta_vs_baseline,
        "top_largest_files": ws_top,
        "shared_files": sh_files,
        "shared_total_lines": sh_lines,
        "shared_top_files": sh_top,
    }
