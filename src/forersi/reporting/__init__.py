# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared baseline resolution and percentage-gain calculations for reports and TUI views."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

# The built-in workflow registers the unedited starting configuration as exploration `#0`.
BASELINE_ID = "0"
type ComparisonKey = tuple[str, str, str, str]

__all__ = [
    "BASELINE_ID",
    "ComparisonKey",
    "MeasuredBaseline",
    "Observation",
    "compact_report_cell",
    "comparable_groups",
    "comparison_baseline",
    "comparison_key",
    "compute_ancestors_map",
    "format_improvement_percent",
    "format_multiplier",
    "group_measurements",
    "improvement_percent",
    "relative_improvement_percent",
    "speedup_multiplier",
]


@dataclass(frozen=True)
class Observation:
    """One recorded `ExperimentMetricResult` paired with its pool order, timing, and lineage."""

    exploration_id: str
    index: int
    measurement: ExperimentMetricResult
    adopted: bool
    parent_ids: list[str]
    ancestor_ids: frozenset[str] = frozenset()
    item_name: str = ""
    measured_at_seconds: float | None = None
    evaluation_step: int | None = None
    node_duration_seconds: int | None = None
    experiment_unit_seconds: int | None = None
    reused_from: str | None = None
    stage: int | None = None


@dataclass(frozen=True)
class MeasuredBaseline:
    """Reference numeric value for `#0` and the `Observation` that reported it in pool order."""

    value: float
    source: Observation


def compute_ancestors_map(items: Sequence[ExplorationItem]) -> dict[str, frozenset[str]]:
    """Return `{exploration_id: transitive_ancestor_ids}` across `items`."""
    parents_by_id = {
        item.exploration_id: tuple(dict.fromkeys(item.parent_exploration_ids))
        for item in items
        if item.exploration_id is not None
    }
    ancestors_by_id: dict[str, frozenset[str]] = {}

    def resolve_ancestors(
        node_id: str, visiting: frozenset[str] = frozenset()
    ) -> frozenset[str]:
        if node_id in ancestors_by_id:
            return ancestors_by_id[node_id]
        direct = parents_by_id.get(node_id, ())
        found = set(direct)
        next_visiting = visiting | {node_id}
        for parent_id in direct:
            if parent_id not in next_visiting:
                found.update(resolve_ancestors(parent_id, next_visiting))
        resolved = frozenset(found)
        ancestors_by_id[node_id] = resolved
        return resolved

    for node_id in parents_by_id:
        resolve_ancestors(node_id)
    return ancestors_by_id


def group_measurements(
    items: list[ExplorationItem],
    *,
    include_stage_history: bool = False,
    current_elapsed_seconds: float | None = None,
) -> tuple[int | None, dict[ComparisonKey, list[Observation]]]:
    """Partition `items`'s measurements by `(condition, metric, unit, direction)`.

    Called by `reporting.task_report.write_task_report` (`include_stage_history=True`) and
    `WorkProgressApp.refresh_items`. Returns `(baseline_index, grouped_observations)`, where
    `baseline_index` is `#0`'s position in `items` (or `None` if `#0` is absent).
    """
    baseline_index = None
    ancestors_by_id = compute_ancestors_map(items)

    groups: defaultdict[ComparisonKey, list[Observation]] = defaultdict(list)
    for index, item in enumerate(items):
        exploration_id = item.exploration_id
        assert exploration_id is not None  # Pool snapshots only contain registered items.
        if exploration_id == BASELINE_ID:
            baseline_index = index
        ancestors = ancestors_by_id[exploration_id]
        node_dur = item.node_duration_seconds(current_elapsed_seconds)
        unit_scale = max(1, item.required_units)
        if include_stage_history:
            for stage_rec in item.prior_stage_evaluations:
                stage_dur = stage_rec.duration_seconds if stage_rec.duration_seconds > 0 else None
                stage_idx = stage_rec.stage - 1
                raw_stage_units = (
                    item.prior_stage_unit_durations[stage_idx]
                    if 0 <= stage_idx < len(item.prior_stage_unit_durations)
                    else 0
                )
                stage_unit_secs = (
                    raw_stage_units
                    if raw_stage_units > 0
                    else (
                        stage_rec.duration_seconds * unit_scale
                        if stage_rec.duration_seconds > 0
                        else None
                    )
                )
                for result in stage_rec.measurements:
                    groups[comparison_key(result)].append(
                        Observation(
                            exploration_id,
                            index,
                            result,
                            False,
                            item.parent_exploration_ids,
                            ancestors,
                            item.name,
                            measured_at_seconds=stage_rec.measured_at_seconds,
                            evaluation_step=stage_rec.evaluation_step,
                            node_duration_seconds=stage_dur,
                            experiment_unit_seconds=stage_unit_secs,
                            reused_from=item.reused_from,
                            stage=stage_rec.stage,
                        )
                    )
            latest_units = (
                item.experiment_unit_seconds
                if item.experiment_unit_seconds is not None
                else (item.experiment_duration_seconds or 0) * unit_scale
            )
            final_unit_secs = latest_units if latest_units > 0 else None
        else:
            total_units = item.total_experiment_unit_seconds()
            final_unit_secs = total_units if total_units > 0 else None
        for result in item.measurements:
            groups[comparison_key(result)].append(
                Observation(
                    exploration_id,
                    index,
                    result,
                    result.condition in item.adopted_conditions,
                    item.parent_exploration_ids,
                    ancestors,
                    item.name,
                    measured_at_seconds=item.measured_at_seconds,
                    evaluation_step=item.evaluation_step,
                    node_duration_seconds=node_dur,
                    experiment_unit_seconds=final_unit_secs,
                    reused_from=item.reused_from,
                    stage=None,
                )
            )
    return baseline_index, dict(groups)


def comparison_baseline(
    observations: list[Observation],
    baseline_index: int | None,
) -> MeasuredBaseline | None:
    """Resolve the `#0` baseline value for one comparable `observations` series.

    Called by `task_report.render_comparisons` and `WorkProgressApp.refresh_items`. Prefers `#0`'s
    own `"valid"` measurement when present, then the earliest `"valid"` descendant that measured `#0`
    as an explicit control, and finally `#0`'s numeric `"reference"` measurement when the unedited
    starting point partially violated task constraints under load.
    """
    if baseline_index is None:
        return None
    for row in observations:
        if row.index == baseline_index and row.measurement.status == "valid":
            assert row.measurement.value is not None
            return MeasuredBaseline(row.measurement.value, row)
    # Seed `#0` often records code state without running benchmarks; accept the first descendant run
    # that measured `#0` as a control under the identical comparison basis.
    for row in observations:
        if row.measurement.status == "valid" and BASELINE_ID in row.ancestor_ids:
            for control in row.measurement.parents:
                if control.exploration_id == BASELINE_ID:
                    return MeasuredBaseline(control.value, row)
    for row in observations:
        if (
            row.index == baseline_index
            and row.measurement.status == "reference"
            and row.measurement.value is not None
        ):
            return MeasuredBaseline(row.measurement.value, row)
    return None


def relative_improvement_percent(
    result: ExperimentMetricResult,
    reference_value: float | None,
) -> float | None:
    """Compute signed percentage gain of a `"valid"` `result` over `reference_value` (positive = better).

    Shared by `#0` baseline comparisons and direct-parent delta columns in `WorkProgressApp`.
    Returns `None` for failed/reference runs or when `reference_value` is missing or zero.
    """
    if result.status != "valid" or result.value is None or reference_value is None or reference_value == 0:
        return None
    change = (
        result.value - reference_value
        if result.direction == "higher"
        else reference_value - result.value
    )
    return change / abs(reference_value) * 100


def improvement_percent(
    result: ExperimentMetricResult,
    baseline: MeasuredBaseline | None,
) -> float | None:
    """Compute signed percentage gain of a `"valid"` `result` over `baseline` (positive = better).

    Consumed by Markdown reports, Matplotlib progress charts, and `WorkProgressApp`. Returns
    `None` for failed/reference runs or when `baseline` is missing or zero.
    """
    return relative_improvement_percent(result, baseline.value if baseline is not None else None)


def speedup_multiplier(
    result: ExperimentMetricResult,
    baseline: MeasuredBaseline | None,
) -> float | None:
    """Return positive performance multiplier vs `baseline` (`> 1.0` = better), or `None`."""
    if (
        result.value is None
        or result.value <= 0
        or baseline is None
        or baseline.value <= 0
    ):
        return None
    if result.direction == "higher":
        return result.value / baseline.value
    return baseline.value / result.value


def format_multiplier(multiplier: float) -> str:
    """Format a positive speedup multiplier cleanly (`1.00×`, `2.55×`, `10.0×`)."""
    if multiplier >= 10.0:
        return f"{multiplier:.1f}×"
    return f"{multiplier:.2f}×"


def format_improvement_percent(gain: float) -> str:
    """Format a percentage gain cleanly (`+1120%`, `+61.2%`, `0%`) without scientific notation."""
    if abs(gain) < 0.005:
        return "0%"
    if abs(gain) >= 100:
        return f"{gain:+.0f}%"
    return f"{gain:+.3g}%"


def comparable_groups(
    items: list[ExplorationItem],
    groups: dict[ComparisonKey, list[Observation]],
) -> dict[ComparisonKey, list[Observation]]:
    """Filter `groups` to cross-exploration comparison series, excluding exploratory-only metrics.

    Retains `(condition, metric, unit, direction)` keys declared in canonical `target_metrics`,
    measured on baseline `#0`, or containing at least one `"valid"` observation so one-off
    exploratory `reference` diagnostics stay in per-item records without bloating global charts.
    """
    target_keys = {
        target.comparison_key()
        for item in items
        if item.status != "rejected"
        for target in item.target_metrics
    }
    return {
        key: observations
        for key, observations in groups.items()
        if key in target_keys
        or any(
            obs.measurement.status == "valid" or obs.exploration_id == BASELINE_ID
            for obs in observations
        )
    }


def comparison_key(result: ExperimentMetricResult) -> ComparisonKey:
    """Return `(condition, metric, unit, direction)` identifying comparable measurements."""
    return result.condition, result.metric, result.unit, result.direction


def compact_report_cell(text: str, *, max_chars: int = 220) -> str:
    """Collapse whitespace and cap overview cells or brief lines cleanly at `max_chars`."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    cut = collapsed[: max(1, max_chars - 1)].rstrip()
    for sep in ("；", "。", "，", "; ", ". ", ", ", " "):
        idx = cut.rfind(sep)
        if idx >= max_chars * 2 // 3:
            cut = cut[: idx + (1 if sep in {"；", "。"} else 0)].rstrip(" ,;，；")
            break
    return f"{cut}…"
