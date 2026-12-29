# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure zero-Matplotlib data extraction and layout models for milestone and search progress charts.

Owns immutable series plans (`MilestoneChartModel`, `SearchChartModel`, `YAxisPlan`,
`ScoreSummaryRow`), physical horizon reference filtering, and right-gutter summary row modeling so
coordinate math and range clamping stay decoupled from Matplotlib rendering.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from . import BASELINE_ID, MeasuredBaseline, Observation
from .activity_lanes import SessionActivityTimeline
from .chart_layout import (
    CONTINUOUS_X_AXES,
    FONT_SEMIBOLD,
    ChartScale,
    ChartSessionMeta,
    FrontierJump,
    MilestoneStop,
    ResolvedXAxis,
    clip_by_visual_units,
    compute_search_frontier,
    resolve_milestone_coordinates,
    resolve_search_coordinates,
    select_milestone_chain,
    visual_text_units,
)

type VisibleReference = tuple[str, float, float]
type SummaryRowTone = Literal[
    "accent",
    "positive",
    "negative",
    "body",
    "reference",
    "secondary",
    "muted",
]

__all__ = [
    "MilestoneChartModel",
    "ScoreSummaryRow",
    "SearchChartModel",
    "SummaryRowTone",
    "VisibleReference",
    "YAxisPlan",
    "build_milestone_chart_model",
    "build_score_summary_rows",
    "build_search_chart_model",
    "format_reference_landmark_label",
]

_TIME_UNIT_DIVISORS = {"h": 3600.0, "m": 60.0}


@dataclass(frozen=True, slots=True)
class YAxisPlan:
    """Computed Y-axis bounds, visible external reference landmarks, and negative-tick masking."""

    visible_refs: tuple[VisibleReference, ...]
    y_low: float
    y_high: float
    hide_neg_ticks: bool


@dataclass(frozen=True, slots=True)
class ScoreSummaryRow:
    """One semantic key-metric row displayed in the wide dual-panel right summary rail."""

    label: str
    value: str
    tone: SummaryRowTone
    weight: int


@dataclass(frozen=True, slots=True)
class MilestoneChartModel:
    """Pure extracted data and axis geometry for one milestone progression chart."""

    stops: tuple[MilestoneStop, ...]
    xs: tuple[float, ...]
    ys: tuple[float, ...]
    x_left: float
    x_right: float
    x_label: str
    is_continuous: bool
    time_divisor: float
    tail_end: tuple[float, float] | None
    peak_index: int
    valid_count: int
    y_axis: YAxisPlan
    active_timeline: SessionActivityTimeline | None


@dataclass(frozen=True, slots=True)
class SearchChartModel:
    """Pure extracted data and axis geometry for one candidate search trajectory chart."""

    valid_count: int
    x_left: float
    x_right: float
    callout_x_range: tuple[float, float]
    x_label: str
    is_continuous: bool
    time_divisor: float
    base_step: FrontierJump | None
    jump_steps: tuple[FrontierJump, ...]
    peak_jump_index: int | None
    best_step: FrontierJump | None
    step_xs: tuple[float, ...]
    step_ys: tuple[float, ...]
    trial_points: tuple[tuple[float, float], ...]
    y_axis: YAxisPlan
    active_timeline: SessionActivityTimeline | None


def build_milestone_chart_model(
    observations: Sequence[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis,
) -> MilestoneChartModel | None:
    """Extract milestone stops, X/Y bounds, trailing plateau, and peak metadata (`None` if empty).

    Called by `progress_charts._render_chart_pair` before invoking `chart_renderer`. Pure
    deterministic transform with no disk or graphics side effects.
    """
    stops = select_milestone_chain(observations, baseline, baseline_index, scale, meta)
    if not stops:
        return None

    ys = [stop.y for stop in stops]
    y_min_data, y_max_data = min(ys), max(ys)
    y_axis = _build_y_axis_plan(
        scale,
        meta,
        raw_values=[stop.raw_value for stop in stops],
        data_min_y=y_min_data,
        min_y=y_min_data,
        max_y=y_max_data,
        top_pad_ratio=0.25,
    )

    is_continuous = x_axis in CONTINUOUS_X_AXES
    xs, end_x, x_label, unit_suffix = resolve_milestone_coordinates(
        stops, observations, baseline, meta, x_axis=x_axis
    )
    tail_end: tuple[float, float] | None = None
    if is_continuous:
        raw_range = max((xs[-1] - xs[0]) if len(xs) > 1 else 0.0, end_x - min(0.0, xs[0]))
        fallback_floor = 0.05 if x_axis == "cost" else 0.4
        base_span_x = raw_range if raw_range > 1e-9 else max(abs(end_x) * 0.25, fallback_floor)
        min_gap = base_span_x * (0.010 if len(xs) > 10 else 0.020)
        for idx in range(1, len(xs)):
            xs[idx] = max(xs[idx], xs[idx - 1] + min_gap)
        active_end_x = max(xs[-1], end_x)
        span_x = max(active_end_x - min(0.0, xs[0]), base_span_x)
        x_left = min(0.0, xs[0]) - span_x * 0.035
        x_right = active_end_x + span_x * 0.055
        if active_end_x > xs[-1] + span_x * 0.015:
            tail_end = (active_end_x, ys[-1])
    else:
        x_left = -0.42
        x_right = max(0.60, (len(stops) - 1) + 0.48)

    peak_index = (
        max(range(len(ys)), key=lambda i: ys[i])
        if scale.plot_direction == "higher"
        else min(range(len(ys)), key=lambda i: ys[i])
    )
    valid_count = sum(
        1
        for row in observations
        if row.stage is None
        and row.measurement.status == "valid"
        and row.measurement.value is not None
    )
    return MilestoneChartModel(
        stops=tuple(stops),
        xs=tuple(xs),
        ys=tuple(ys),
        x_left=x_left,
        x_right=x_right,
        x_label=x_label,
        is_continuous=is_continuous,
        time_divisor=_TIME_UNIT_DIVISORS.get(unit_suffix, 1.0),
        tail_end=tail_end,
        peak_index=peak_index,
        valid_count=valid_count,
        y_axis=y_axis,
        active_timeline=_resolve_active_timeline(meta, x_axis=x_axis),
    )


def build_search_chart_model(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis,
) -> SearchChartModel | None:
    """Extract search scatter trials, Pareto step frontier, and outlier-clamped bounds (`None` if empty).

    Called by `progress_charts._render_chart_pair` before invoking `chart_renderer`. Pure
    deterministic transform with no disk or graphics side effects.
    """
    valid_rows = [
        row
        for row in observations
        if row.measurement.status == "valid"
        and row.measurement.value is not None
        and scale.transform(row.measurement.value) is not None
    ]
    ref_numeric = [
        row
        for row in observations
        if row.measurement.status == "reference"
        and row.measurement.value is not None
        and scale.transform(row.measurement.value) is not None
    ]
    if not (valid_rows or ref_numeric or scale.baseline_y is not None):
        return None

    plot_dir = scale.plot_direction
    raw_values = [
        float(row.measurement.value)
        for row in (*valid_rows, *ref_numeric)
        if row.measurement.value is not None
    ]
    if scale.baseline_raw is not None:
        raw_values.append(scale.baseline_raw)

    numeric_ys = [
        mapped
        for row in (*valid_rows, *ref_numeric)
        if (mapped := scale.transform(row.measurement.value)) is not None
    ]
    if scale.baseline_y is not None:
        numeric_ys.append(scale.baseline_y)

    data_min_y, data_max_y = min(numeric_ys), max(numeric_ys)
    min_y, max_y = _clamp_search_y_bounds(scale, data_min_y, data_max_y, len(numeric_ys))
    y_axis = _build_y_axis_plan(
        scale,
        meta,
        raw_values=raw_values,
        data_min_y=data_min_y,
        min_y=min_y,
        max_y=max_y,
        top_pad_ratio=0.24,
    )

    is_continuous = x_axis in CONTINUOUS_X_AXES
    x_by_row, baseline_x, end_x, x_label, unit_suffix = resolve_search_coordinates(
        observations, baseline, meta, x_axis=x_axis
    )
    plotted_rows = [*valid_rows, *ref_numeric]
    all_xs = [x_by_row[id(row)] for row in (observations or plotted_rows)]
    if baseline is not None:
        all_xs.append(baseline_x)
    min_x = min(0.0, min(all_xs, default=0.0))
    max_x = max(end_x, max(all_xs, default=0.0 if is_continuous else 1.0))
    raw_span = max_x - min_x
    fallback_floor = 0.05 if x_axis == "cost" else (0.25 if is_continuous else 1.0)
    x_span = raw_span if raw_span > 1e-9 else max(abs(max_x) * 0.25, fallback_floor)
    plateau_end = max(max_x, max(all_xs, default=0.0) + x_span * 0.02)
    x_right = plateau_end + (x_span * 0.045 if is_continuous else max(0.50, x_span * 0.05))
    x_left = min_x - (x_span * 0.035 if is_continuous else max(0.38, x_span * 0.03))

    has_candidate_valid = any(row.exploration_id != BASELINE_ID for row in valid_rows)
    frontier_rows = valid_rows if has_candidate_valid else ref_numeric
    frontier_steps, step_xs, step_ys = compute_search_frontier(
        frontier_rows,
        baseline,
        scale,
        scale.direction,
        x_by_row=x_by_row,
        baseline_x=baseline_x,
        end_x=plateau_end,
    )
    frontier_keys = {
        (step.exploration_id, step.x) for step in frontier_steps if not step.is_baseline
    }
    non_frontier_trials = [
        *(
            row
            for row in frontier_rows
            if row.exploration_id != BASELINE_ID
            and (row.exploration_id, x_by_row[id(row)]) not in frontier_keys
        ),
        *(
            (row for row in ref_numeric if row.exploration_id != BASELINE_ID)
            if has_candidate_valid
            else ()
        ),
    ]
    trial_points = tuple(
        (x_by_row[id(row)], mapped_y)
        for row in non_frontier_trials
        if (mapped_y := scale.transform(row.measurement.value)) is not None
    )

    base_step = next((step for step in frontier_steps if step.is_baseline), None)
    jump_steps = tuple(step for step in frontier_steps if not step.is_baseline)
    peak_jump_index = (
        (
            max(range(len(jump_steps)), key=lambda i: jump_steps[i].y)
            if plot_dir == "higher"
            else min(range(len(jump_steps)), key=lambda i: jump_steps[i].y)
        )
        if jump_steps
        else None
    )
    best_step = (
        (
            max(frontier_steps, key=lambda s: s.y)
            if plot_dir == "higher"
            else min(frontier_steps, key=lambda s: s.y)
        )
        if frontier_steps
        else None
    )
    return SearchChartModel(
        valid_count=len(valid_rows),
        x_left=x_left,
        x_right=x_right,
        callout_x_range=(step_xs[0] if step_xs else min_x, step_xs[-1] if step_xs else plateau_end),
        x_label=x_label,
        is_continuous=is_continuous,
        time_divisor=_TIME_UNIT_DIVISORS.get(unit_suffix, 1.0),
        base_step=base_step,
        jump_steps=jump_steps,
        peak_jump_index=peak_jump_index,
        best_step=best_step,
        step_xs=tuple(step_xs),
        step_ys=tuple(step_ys),
        trial_points=trial_points,
        y_axis=y_axis,
        active_timeline=_resolve_active_timeline(meta, x_axis=x_axis),
    )


def build_score_summary_rows(
    scale: ChartScale,
    *,
    best_raw: float,
    best_id: str,
    visible_refs: Sequence[VisibleReference],
    valid_count: int,
    is_zh: bool,
) -> tuple[ScoreSummaryRow, ...]:
    """Build semantic key-metric rows for the wide dual-panel right summary rail.

    Called by `chart_renderer` after drawn external references settle. Pure formatting helper.
    """
    best_tag = f"#{best_id}" if best_id else ""
    rows: list[ScoreSummaryRow] = [
        ScoreSummaryRow(
            label=f"最优 {best_tag}".strip() if is_zh else f"Best {best_tag}".strip(),
            value=scale.badge_text(best_raw),
            tone="accent",
            weight=FONT_SEMIBOLD,
        )
    ]

    base_raw = scale.baseline_raw
    if scale.y_mode == "raw":
        if base_raw is not None and abs(base_raw) > 1e-12 and best_id != BASELINE_ID:
            gain_pct = (
                ((best_raw - base_raw) if scale.direction == "higher" else (base_raw - best_raw))
                / abs(base_raw)
                * 100.0
            )
            if abs(gain_pct) >= 0.05:
                sign = "+" if gain_pct > 0 else ""
                rows.append(
                    ScoreSummaryRow(
                        label="较基线" if is_zh else "vs #0",
                        value=f"{sign}{gain_pct:.1f}%",
                        tone="positive" if gain_pct > 0 else "negative",
                        weight=FONT_SEMIBOLD,
                    )
                )
    else:
        raw_txt = scale.raw_badge_text(best_raw)
        if scale.unit.strip() == "%":
            raw_txt = f"{raw_txt}%"
        rows.append(
            ScoreSummaryRow(label="原始值" if is_zh else "Raw", value=raw_txt, tone="body", weight=500)
        )

    if visible_refs:
        strongest_ref_raw = (
            max(visible_refs, key=lambda item: item[2])[1]
            if scale.plot_direction == "higher"
            else min(visible_refs, key=lambda item: item[2])[1]
        )
        rows.append(
            ScoreSummaryRow(
                label="参考线" if is_zh else "Target",
                value=scale.badge_text(strongest_ref_raw),
                tone="reference",
                weight=500,
            )
        )

    if base_raw is not None:
        base_display = (
            f"{scale.badge_text(base_raw)} ({scale.raw_badge_text(base_raw)})"
            if scale.y_mode in ("gain_pct", "multiple")
            else scale.badge_text(base_raw)
        )
        if len(base_display) > 13:
            base_display = scale.badge_text(base_raw)
        rows.append(
            ScoreSummaryRow(
                label="基线 #0" if is_zh else "Base #0",
                value=base_display,
                tone="secondary",
                weight=400,
            )
        )

    if valid_count > 0:
        rows.append(
            ScoreSummaryRow(
                label="有效点" if is_zh else "Valid",
                value=f"{valid_count}",
                tone="muted",
                weight=400,
            )
        )
    return tuple(rows)


def format_reference_landmark_label(label: str, *, max_units: float) -> str:
    """Keep external reference landmark titles intact, trimming trailing qualifiers only when oversized."""
    cleaned = " ".join(label.strip().split())
    if visual_text_units(cleaned) <= max_units:
        return cleaned
    for open_ch, close_ch in ((" (", ")"), ("（", "）")):
        idx = cleaned.rfind(open_ch)
        if idx > 0 and cleaned.endswith(close_ch):
            stem = cleaned[:idx].strip()
            if 6.0 <= visual_text_units(stem) <= max_units:
                return stem
    return clip_by_visual_units(cleaned, max_units)


# ---------------------------------------------------------------------------
# Internal axis-range clamping and horizon reference filtering
# ---------------------------------------------------------------------------


def _resolve_active_timeline(
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis,
) -> SessionActivityTimeline | None:
    """Return `meta.activity_timeline` only when rendering a populated time-axis dual-panel chart."""
    if x_axis == "time" and meta.activity_timeline is not None and meta.activity_timeline.has_lanes:
        return meta.activity_timeline
    return None


def _clamp_search_y_bounds(
    scale: ChartScale,
    data_min_y: float,
    data_max_y: float,
    sample_count: int,
) -> tuple[float, float]:
    """Clamp severely regressed trial outliers against `#0` so search frontiers stay legible."""
    if scale.baseline_y is None or sample_count < 3:
        return data_min_y, data_max_y
    if scale.plot_direction == "lower" and scale.baseline_y > 0:
        core_span = max(scale.baseline_y - data_min_y, abs(scale.baseline_y) * 0.12)
        return data_min_y, min(data_max_y, scale.baseline_y + core_span * 0.18)
    if scale.plot_direction == "higher":
        span_floor = (
            max(abs(data_max_y - 1.0) * 0.12, 0.04)
            if scale.y_mode == "multiple"
            else max(abs(data_max_y) * 0.12, 1.0)
        )
        core_span = max(data_max_y - scale.baseline_y, span_floor)
        return max(data_min_y, scale.baseline_y - core_span * 0.18), data_max_y
    return data_min_y, data_max_y


def _filter_horizon_references(
    meta: ChartSessionMeta,
    *,
    scale: ChartScale,
    raw_values: Sequence[float],
) -> tuple[VisibleReference, ...]:
    """Filter external reference lines in physical space and transform them into `scale`'s Y space."""
    if not meta.reference_lines or not raw_values:
        return ()
    raw_min, raw_max = min(raw_values), max(raw_values)
    raw_span = max(raw_max - raw_min, max(abs(raw_max) * 0.15, 1.0))
    kept: list[VisibleReference] = []
    for label, raw_val in meta.reference_lines:
        if not math.isfinite(raw_val):
            continue
        if scale.direction == "higher":
            upper_horizon = max(raw_max * 2.45, raw_max + raw_span * 0.90)
            lower_horizon = raw_min - raw_span * 0.50
        else:
            upper_horizon = raw_max + raw_span * 0.50
            lower_horizon = (
                min(raw_min / 2.45, raw_min - raw_span * 0.90)
                if raw_min > 0
                else (raw_min - raw_span * 0.90)
            )
        if lower_horizon <= raw_val <= upper_horizon:
            mapped_y = scale.transform(raw_val)
            if mapped_y is not None:
                kept.append((label, float(raw_val), mapped_y))
    return tuple(kept)


def _build_y_axis_plan(
    scale: ChartScale,
    meta: ChartSessionMeta,
    *,
    raw_values: Sequence[float],
    data_min_y: float,
    min_y: float,
    max_y: float,
    top_pad_ratio: float,
) -> YAxisPlan:
    """Compute Y-axis bounds, visible horizon references, and negative-tick masking for `scale`."""
    visible_refs = _filter_horizon_references(meta, scale=scale, raw_values=raw_values)
    if visible_refs:
        ref_ys = [ry for _, _, ry in visible_refs]
        y_min_ext, y_max_ext = min(min_y, *ref_ys), max(max_y, *ref_ys)
    else:
        y_min_ext, y_max_ext = min_y, max_y

    floor_frac = 0.14 if top_pad_ratio >= 0.245 else 0.16
    raw_span = y_max_ext - y_min_ext
    if scale.y_mode == "multiple":
        min_span_floor = max(abs(y_max_ext - 1.0) * floor_frac, 0.04)
    elif scale.y_mode == "gain_pct":
        min_span_floor = max(abs(y_max_ext) * floor_frac, 0.8 if raw_span > 1e-6 else 2.0)
    else:
        min_span_floor = (
            max(abs(y_max_ext) * 0.06, 1e-6)
            if raw_span > 1e-9
            else max(abs(y_max_ext) * floor_frac, 1.0)
        )
    span = max(raw_span, min_span_floor)
    low_bound = y_min_ext - span * 0.12
    if scale.y_mode == "raw" and data_min_y >= 0.0 and low_bound < 0.0:
        low_bound = -span * 0.035 if y_min_ext < span * 0.055 else 0.0
    elif scale.y_mode == "multiple" and data_min_y >= 0.0 and low_bound < 0.0:
        low_bound = 0.0

    hide_neg_ticks = (
        (scale.y_mode == "raw" and data_min_y >= 0.0)
        or (scale.y_mode == "multiple" and data_min_y >= 0.0)
        or (scale.y_mode == "gain_pct" and min(data_min_y, y_min_ext) >= -1e-9)
    )
    return YAxisPlan(
        visible_refs=visible_refs,
        y_low=low_bound,
        y_high=y_max_ext + span * top_pad_ratio,
        hide_neg_ticks=hide_neg_ticks,
    )
