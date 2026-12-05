# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Headless Matplotlib (`FigureCanvasAgg`) milestone-roadmap and search-trajectory charts.

Produces two complementary PNG visuals per comparable `(condition, metric, unit, direction)` series:
  1. `<stem>-milestones.png` — End-to-end milestone progression roadmap with phase bands, monotonic
     adopted breakthroughs, two-tier `multiplier + technique` callouts, and frontier projection.
  2. `<stem>-search.png`     — Full autonomous search trajectory with valid/screening/failed
     evaluations, step-function best frontier, hollow breakthrough rings, collision-free leader
     callouts, baseline reference, and session effort summary bar.
"""

from __future__ import annotations

import re
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from fore_rsi.utils.text import contains_cjk
from fore_rsi.workflow_runtimes.exploration_pool import (
    format_compact_duration,
    format_seconds,
)

from . import (
    BASELINE_ID,
    MeasuredBaseline,
    Observation,
    format_improvement_percent,
    format_multiplier,
    improvement_percent,
    speedup_multiplier,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.figure import Figure
    from matplotlib.transforms import Bbox

type ChartXAxis = Literal["auto", "time", "step"]
type ResolvedXAxis = Literal["time", "step"]

__all__ = [
    "ChartSessionMeta",
    "ChartXAxis",
    "has_meaningful_time_axis",
    "render_alternate_axis_charts",
    "render_progress_charts",
]

# Palette for Milestone Roadmap (`*-milestones.png`)
PAPER_BG = "#ffffff"
INK_DARK = "#111827"
INK_SLATE = "#1e293b"
INK_MUTED = "#64748b"
BAND_BLUE_A = "#eef3fb"
BAND_BLUE_B = "#e5eefb"
BAND_MINT = "#eaf6f3"
BAND_DIVIDER = "#d5e0f0"
GRID_LIGHT = "#dce5f2"
ROADMAP_BLUE = "#2563eb"
ROADMAP_TEAL = "#0d8a72"

# Palette for Autonomous Search Trajectory (`*-search.png`)
SEARCH_PANEL_BG = "#fafbfe"
SEARCH_GRID = "#ebeff7"
FRONTIER_INDIGO = "#3b38e6"
VALID_DOT = "#6366f1"
SCREENING_AMBER = "#f59e0b"
FAILED_RED = "#dc2626"
LEADER_GRAY = "#94a3b8"

FONT_SEMIBOLD = 600
MAX_MILESTONE_STOPS = 10
MAX_SEARCH_CALLOUTS = 8


@dataclass(frozen=True)
class ChartSessionMeta:
    """Session-level metadata enriching chart titles, phase bands, and effort footers."""

    condition: str = ""
    metric: str = ""
    unit: str = ""
    is_zh: bool = False
    is_evolving: bool = False
    total_explorations: int = 0
    total_turns: int = 0
    active_seconds: float | None = None
    baseline_name: str = ""


@dataclass(frozen=True)
class ChartScale:
    """Coordinate mapping between raw metric observations and plotted Y values."""

    use_multiplier: bool
    direction: str
    baseline_raw: float | None
    baseline_y: float | None
    unit: str
    y_label: str

    def to_y(self, raw_value: float) -> float:
        """Convert `raw_value` into the plotted Y coordinate (`×` gain when normalized)."""
        if not self.use_multiplier or self.baseline_raw is None or self.baseline_raw <= 0:
            return raw_value
        if self.direction == "higher":
            return raw_value / self.baseline_raw
        return self.baseline_raw / raw_value

    def badge_text(self, raw_value: float) -> str:
        """Format the primary bold badge (`2.55×` or compact raw value) for `raw_value`."""
        if self.use_multiplier:
            return format_multiplier(self.to_y(raw_value))
        return format_compact_number(raw_value)


@dataclass(frozen=True)
class MilestoneStop:
    """One node along the progressive milestone roadmap curve."""

    exploration_id: str
    raw_value: float
    y: float
    label: str
    parent_ids: tuple[str, ...]
    is_baseline: bool = False
    measured_at_seconds: float | None = None
    node_duration_seconds: int | None = None
    reused_from: str | None = None


def render_progress_charts(
    directory: Path,
    stem: str,
    title: str,
    direction: str,
    observations: list[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    *,
    meta: ChartSessionMeta | None = None,
    x_axis: ChartXAxis = "auto",
) -> tuple[str, str]:
    """Render `<stem>-milestones.png` and `<stem>-search.png` into `directory`.

    Called by `reporting.task_report.render_comparisons`. Supports `x_axis="auto"` (step-spaced
    milestone roadmap with `@ runtime` tick sub-labels + active-time search trajectory when session
    timestamps exist, falling back to completed evaluation steps otherwise), as well as explicit
    `x_axis="time"` and `x_axis="step"` for both templates.

    Rendering pipeline:
        resolve CJK + sans-serif font stack --> resolve `milestones_axis` & `search_axis`
            --> build `ChartScale` (`×` gain vs raw fallback)
            --> `render_milestones_chart()` (`<stem>-milestones.png`)
            --> `render_search_chart()`     (`<stem>-search.png`)
            --> return `(milestones_filename, search_filename)`
    """
    effective_meta = meta or infer_fallback_meta(title, observations)
    has_time = has_meaningful_time_axis(observations, baseline, effective_meta)
    if x_axis == "auto":
        milestones_axis: ResolvedXAxis = "step"
        search_axis: ResolvedXAxis = "time" if has_time else "step"
    else:
        milestones_axis = x_axis
        search_axis = x_axis
    return render_chart_pair(
        directory,
        milestones_name=f"{stem}-milestones.png",
        search_name=f"{stem}-search.png",
        title=title,
        direction=direction,
        observations=observations,
        baseline_index=baseline_index,
        baseline=baseline,
        meta=effective_meta,
        milestones_axis=milestones_axis,
        search_axis=search_axis,
    )


def render_alternate_axis_charts(
    directory: Path,
    stem: str,
    title: str,
    direction: str,
    observations: list[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    *,
    meta: ChartSessionMeta | None = None,
) -> tuple[str, str] | None:
    """Render `<stem>-time-milestones.png` and `<stem>-step-search.png` when session timing exists.

    Complements `render_progress_charts(..., x_axis="auto")` (`step` milestones + `time` search)
    so `report.md` exposes both `time` and `step` X-axis views for both templates without rendering
    duplicate charts when timestamps are absent.
    """
    effective_meta = meta or infer_fallback_meta(title, observations)
    if not has_meaningful_time_axis(observations, baseline, effective_meta):
        return None
    return render_chart_pair(
        directory,
        milestones_name=f"{stem}-time-milestones.png",
        search_name=f"{stem}-step-search.png",
        title=title,
        direction=direction,
        observations=observations,
        baseline_index=baseline_index,
        baseline=baseline,
        meta=effective_meta,
        milestones_axis="time",
        search_axis="step",
    )


def render_chart_pair(
    directory: Path,
    *,
    milestones_name: str,
    search_name: str,
    title: str,
    direction: str,
    observations: list[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    milestones_axis: ResolvedXAxis,
    search_axis: ResolvedXAxis,
) -> tuple[str, str]:
    """Render or restore from cache one `(milestones_name, search_name)` PNG pair."""
    milestones_path = directory / milestones_name
    search_path = directory / search_name

    base_sig = build_chart_series_key(
        title, direction, observations, baseline_index, baseline, meta
    )
    time_cap = round(meta.active_seconds) if meta.active_seconds is not None else None
    milestones_key = (
        "milestones",
        milestones_axis,
        time_cap if milestones_axis == "time" else None,
        base_sig,
    )
    search_key = (
        "search",
        search_axis,
        base_sig,
        meta.total_explorations,
        meta.total_turns,
        time_cap,
    )
    cached_milestones = lookup_cached_chart_png(milestones_key)
    cached_search = lookup_cached_chart_png(search_key)
    if cached_milestones is not None and cached_search is not None:
        milestones_path.write_bytes(cached_milestones)
        search_path.write_bytes(cached_search)
        return milestones_name, search_name

    from matplotlib import rc_context

    families = resolve_chart_fonts()
    scale = build_chart_scale(direction, observations, baseline, meta)
    with rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": families,
            "axes.unicode_minus": False,
        }
    ):
        if cached_milestones is not None:
            milestones_path.write_bytes(cached_milestones)
        else:
            render_milestones_chart(
                milestones_path,
                title,
                direction,
                observations,
                baseline_index,
                baseline,
                scale,
                meta,
                x_axis=milestones_axis,
            )
            store_cached_chart_png(milestones_key, milestones_path.read_bytes())

        if cached_search is not None:
            search_path.write_bytes(cached_search)
        else:
            render_search_chart(
                search_path,
                title,
                direction,
                observations,
                baseline,
                scale,
                meta,
                x_axis=search_axis,
            )
            store_cached_chart_png(search_key, search_path.read_bytes())
    return milestones_name, search_name


# ---------------------------------------------------------------------------
# Chart 1: End-to-end milestone progression roadmap (`*-milestones.png`)
# ---------------------------------------------------------------------------


def render_milestones_chart(
    path: Path,
    fallback_title: str,
    direction: str,
    observations: list[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis = "step",
) -> None:
    """Render the phase-banded milestone progression roadmap into `path` (`step` or `time` X-axis).

    Layout stages:
        `select_milestone_chain()` (in true completion order) --> allocate `(13.8, 6.2)` `Figure`
            --> resolve step or active-time X coordinates & draw domain-neutral phase bands
            --> plot progressive curve + markers + right-hand evolution ray
            --> solve collision-free two-tier `AnnotationBbox` callouts with per-node durations
            --> format step (`#ID + @time`) or runtime X ticks --> write PNG
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

    figure = Figure(figsize=(13.8, 6.2), dpi=200, facecolor=PAPER_BG)
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_axes((0.068, 0.165, 0.905, 0.695))
    axis.set_facecolor(PAPER_BG)

    stops = select_milestone_chain(observations, baseline, baseline_index, scale, meta)
    headline = format_chart_headline(meta, fallback_title, kind="milestones")
    subtitle = format_chart_subtitle(observations, baseline, scale, meta, direction)
    figure.text(0.068, 0.935, headline, fontsize=16.5, fontweight=FONT_SEMIBOLD, color=INK_DARK, ha="left", va="top")
    figure.text(0.068, 0.892, subtitle, fontsize=10.0, color=INK_MUTED, ha="left", va="top")

    if not stops:
        draw_empty_notice(
            axis,
            "尚无已采纳的有效里程碑测量" if meta.is_zh else "No validated milestone measurements yet",
        )
        canvas.print_png(path)
        figure.clear()
        return

    ys = [stop.y for stop in stops]
    y_min_data, y_max_data = min(ys), max(ys)
    span = max(y_max_data - y_min_data, 0.28 if scale.use_multiplier else max(abs(y_max_data) * 0.15, 1.0))

    # Reserve generous top room for phase titles + upper callouts and bottom room for lower callouts.
    upward = scale.use_multiplier or direction == "higher"
    proj_y = ys[-1] + (span * 0.16 if upward else -span * 0.16)
    low_bound = min(y_min_data, proj_y) - span * 0.34
    if scale.use_multiplier:
        low_bound = max(0.0, y_min_data - span * 0.34)
    high_bound = max(y_max_data, proj_y) + span * 0.42
    axis.set_ylim(low_bound, high_bound)

    use_time_axis = x_axis == "time"
    if use_time_axis:
        raw_secs = resolve_milestone_seconds(stops)
        max_secs = max([*raw_secs, meta.active_seconds or 0.0, 1.0])
        unit_suffix, divisor, x_label = choose_time_axis_scale(max_secs, is_zh=meta.is_zh)
        xs = [sec / divisor for sec in raw_secs]
        base_span_x = max((xs[-1] - xs[0]) if len(xs) > 1 else 0.0, (meta.active_seconds or 0.0) / divisor, 1.0 / divisor)
        min_gap = base_span_x * 0.02
        for idx in range(1, len(xs)):
            xs[idx] = max(xs[idx], xs[idx - 1] + min_gap)
        span_x = max(xs[-1] - xs[0], base_span_x, 0.4)
        x_left = min(0.0, xs[0]) - span_x * 0.08
        active_end_x = max(xs[-1], (meta.active_seconds or 0.0) / divisor)
        tail_span = max(span_x * 0.22, 0.25)
        x_right = active_end_x + tail_span
        tail_boundary = active_end_x + tail_span * 0.22
    else:
        unit_suffix = ""
        xs = [float(idx) for idx in range(len(stops))]
        x_left = -0.58
        tail_span = max(1.15, len(stops) * 0.20)
        x_right = (len(stops) - 1) + tail_span
        tail_boundary = (len(stops) - 1) + 0.50
        x_label = (
            "演进里程碑步序（按实测突破达成顺序）"
            if meta.is_zh
            else "Milestone step (in breakthrough completion order)"
        )

    axis.set_xlim(x_left, x_right)

    # Stage 1: Vertical pastel engineering phase bands + rightmost evolution/frontier zone.
    bands = build_phase_bands(
        stops,
        xs,
        meta,
        x_left=x_left,
        tail_boundary=tail_boundary,
        x_right=x_right,
    )
    for idx, (b_start, b_end, b_title, b_color) in enumerate(bands):
        axis.axvspan(b_start, b_end, facecolor=b_color, alpha=1.0, zorder=0)
        if idx > 0:
            axis.axvline(b_start, color=BAND_DIVIDER, lw=0.85, zorder=1)
        axis.text(
            (b_start + b_end) * 0.5,
            0.935,
            b_title,
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10.8,
            fontweight=FONT_SEMIBOLD,
            color=INK_SLATE,
            zorder=3,
        )

    # Stage 2: Subtle horizontal gridlines, clean multiplier ticks, and milestone curve.
    if scale.use_multiplier:
        axis.yaxis.set_major_locator(MultipleLocator(choose_multiplier_tick_step(high_bound - low_bound, target_ticks=6)))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda val, _: format_axis_multiplier(val)))
    else:
        axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.grid(axis="y", color=GRID_LIGHT, lw=0.75, zorder=1)
    axis.set_ylabel(scale.y_label, fontsize=10.5, color=INK_SLATE, labelpad=8)

    axis.plot(xs, ys, color=ROADMAP_BLUE, lw=2.65, solid_capstyle="round", zorder=4)
    axis.scatter(
        xs,
        ys,
        s=62,
        facecolor=ROADMAP_BLUE,
        edgecolor=PAPER_BG,
        linewidth=1.6,
        zorder=5,
    )

    # Dashed frontier continuation into the rightmost mint band.
    tail_x = x_right - tail_span * 0.07
    axis.plot(
        [xs[-1], tail_x],
        [ys[-1], proj_y],
        color=ROADMAP_BLUE,
        lw=2.2,
        linestyle=(0, (5, 4)),
        alpha=0.82,
        zorder=3.5,
    )
    tail_note = (
        ("持续演进中" if meta.is_zh else "Continuously evolving")
        if meta.is_evolving
        else ("可继续恢复演进" if meta.is_zh else "Ready to evolve")
    )
    note_y = ys[-1] - span * 0.07 if upward else ys[-1] + span * 0.09
    axis.text(
        (tail_boundary + x_right) * 0.5,
        note_y,
        tail_note,
        ha="center",
        va="top" if upward else "bottom",
        fontsize=9.6,
        fontweight=FONT_SEMIBOLD,
        color=ROADMAP_TEAL,
        zorder=5,
    )

    # Stage 3: Place curvature-aware, collision-checked two-tier callouts on every milestone.
    canvas.draw()
    renderer = canvas.get_renderer()
    place_milestone_callouts(
        axis,
        renderer,
        xs,
        ys,
        stops,
        scale,
        is_zh=meta.is_zh,
        include_node_id=use_time_axis,
    )

    if use_time_axis:
        axis.xaxis.set_major_locator(MaxNLocator(nbins=8))
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda val, _: format_time_tick(val, unit_suffix))
        )
    else:
        show_tick_times = any(
            (stop.measured_at_seconds is not None and stop.measured_at_seconds > 0)
            or bool(stop.reused_from and not stop.is_baseline)
            for stop in stops
        )
        axis.set_xticks(
            xs,
            [
                format_milestone_step_tick(stop, show_time=show_tick_times, is_zh=meta.is_zh)
                for stop in stops
            ],
        )
    axis.set_xlabel(
        x_label,
        fontsize=10.2,
        color=INK_SLATE,
        labelpad=7,
    )
    style_clean_axes(axis)

    canvas.print_png(path)
    figure.clear()


# ---------------------------------------------------------------------------
# Chart 2: Full autonomous search trajectory & step-frontier (`*-search.png`)
# ---------------------------------------------------------------------------


def render_search_chart(
    path: Path,
    fallback_title: str,
    direction: str,
    observations: list[Observation],
    baseline: MeasuredBaseline | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis = "step",
) -> None:
    """Render the full evaluation scatter, step-frontier envelope, and leader callouts into `path`.

    Supports both `x_axis="time"` (active session runtime in adaptive `s` / `min` / `h` units) and
    `x_axis="step"` (completed evaluation steps in true completion order).

    Layout stages:
        partition observations (`valid`, numeric `reference`, floor `failed` / valueless)
            --> resolve active-time or completion-step X coordinates (`resolve_search_coordinates`)
            --> draw subtle 2D grid and `#0` dashed baseline reference
            --> plot step-frontier envelope, candidate scatter cloud, and floor `×`/`●` rail
            --> highlight frontier jumps with hollow indigo rings + right-edge peak headline
            --> solve collision-free leader-line callouts with per-node durations
            --> draw centered legend & bottom session effort bar --> write PNG
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

    figure = Figure(figsize=(13.8, 6.9), dpi=200, facecolor=PAPER_BG)
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_axes((0.068, 0.175, 0.905, 0.685))
    axis.set_facecolor(SEARCH_PANEL_BG)

    headline = format_chart_headline(meta, fallback_title, kind="search")
    subtitle = format_chart_subtitle(observations, baseline, scale, meta, direction)
    figure.text(0.068, 0.942, headline, fontsize=16.5, fontweight=FONT_SEMIBOLD, color=INK_DARK, ha="left", va="top")
    figure.text(0.068, 0.900, subtitle, fontsize=10.0, color=INK_MUTED, ha="left", va="top")

    valid_rows = [
        row
        for row in observations
        if row.measurement.status == "valid" and row.measurement.value is not None
    ]
    ref_numeric = [
        row
        for row in observations
        if row.measurement.status == "reference" and row.measurement.value is not None
    ]
    failed_rows = [row for row in observations if row.measurement.status == "failed"]
    ref_valueless = [
        row
        for row in observations
        if row.measurement.status == "reference" and row.measurement.value is None
    ]

    if not valid_rows and not ref_numeric and baseline is None:
        draw_empty_notice(
            axis,
            "尚无数值测量结果" if meta.is_zh else "No numeric measurements recorded yet",
        )
        canvas.print_png(path)
        figure.clear()
        return

    # Collect numeric Y coordinates to establish clean data bounds & floor rail.
    numeric_ys = [
        scale.to_y(row.measurement.value)
        for row in (*valid_rows, *ref_numeric)
        if row.measurement.value is not None
    ]
    if scale.baseline_y is not None:
        numeric_ys.append(scale.baseline_y)

    max_y = max(numeric_ys)
    min_y = min(numeric_ys)
    span = max(max_y - min_y, 0.35 if scale.use_multiplier else max(abs(max_y) * 0.18, 1.0))
    has_floor_events = bool(failed_rows or ref_valueless)
    if scale.use_multiplier:
        floor_y = 0.0 if (has_floor_events or min_y < 0.65) else max(0.0, min(0.75, min_y - span * 0.18))
        y_bottom = floor_y - span * 0.05 if floor_y == 0.0 else floor_y
    else:
        floor_y = min_y - span * 0.16
        y_bottom = floor_y - span * 0.06
    y_top = max_y + span * 0.36
    axis.set_ylim(y_bottom, y_top)

    x_by_row, baseline_x, end_x, x_label, time_unit = resolve_search_coordinates(
        observations,
        baseline,
        meta,
        x_axis=x_axis,
    )
    all_xs = [x_by_row[id(row)] for row in observations]
    if baseline is not None:
        all_xs.append(baseline_x)
    min_x = min(0.0, min(all_xs, default=0.0))
    max_x = max(end_x, max(all_xs, default=1.0))
    x_span = max(max_x - min_x, 0.25 if x_axis == "time" else 1.0)
    x_right = max_x + (x_span * 0.09 if x_axis == "time" else max(0.8, x_span * 0.09))
    x_left_pad = x_span * 0.03 if x_axis == "time" else max(0.4, x_span * 0.025)
    axis.set_xlim(min_x - x_left_pad, x_right)

    if scale.use_multiplier:
        axis.yaxis.set_major_locator(MultipleLocator(choose_multiplier_tick_step(y_top - y_bottom, target_ticks=7)))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda val, _: format_axis_multiplier(val)))
    else:
        axis.yaxis.set_major_locator(MaxNLocator(nbins=7))
    if x_axis == "time":
        axis.xaxis.set_major_locator(MaxNLocator(nbins=9))
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda val, _: format_time_tick(val, time_unit))
        )
    else:
        axis.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    axis.grid(which="major", axis="both", color=SEARCH_GRID, lw=0.8, zorder=0.5)

    # Stage 1: Monotonic step-function frontier envelope (registered first in legend order).
    frontier_steps, step_xs, step_ys = compute_search_frontier(
        valid_rows,
        baseline,
        scale,
        direction,
        x_by_row=x_by_row,
        baseline_x=baseline_x,
        end_x=max_x,
    )
    if len(step_xs) >= 2:
        axis.step(
            step_xs,
            step_ys,
            where="post",
            color=FRONTIER_INDIGO,
            lw=2.5,
            label="最优前沿" if meta.is_zh else "Best frontier",
            zorder=4.5,
        )

    # Stage 2: Candidate evaluation scatter cloud + floor failure/partial markers.
    non_base_valid = [row for row in valid_rows if row.exploration_id != BASELINE_ID]
    if non_base_valid:
        axis.scatter(
            [x_by_row[id(row)] for row in non_base_valid],
            [scale.to_y(row.measurement.value) for row in non_base_valid if row.measurement.value is not None],
            s=38,
            color=VALID_DOT,
            alpha=0.52,
            edgecolors="none",
            label="有效评测" if meta.is_zh else "Valid eval",
            zorder=3.2,
        )
    if ref_numeric:
        axis.scatter(
            [x_by_row[id(row)] for row in ref_numeric],
            [scale.to_y(row.measurement.value) for row in ref_numeric if row.measurement.value is not None],
            s=34,
            color=SCREENING_AMBER,
            alpha=0.78,
            edgecolors=PAPER_BG,
            linewidths=0.6,
            label="阶段筛查" if meta.is_zh else "Screening eval",
            zorder=3.4,
        )
    if ref_valueless:
        axis.scatter(
            [x_by_row[id(row)] for row in ref_valueless],
            [floor_y] * len(ref_valueless),
            s=32,
            color=SCREENING_AMBER,
            alpha=0.85,
            label=("阶段筛查" if meta.is_zh else "Screening eval") if not ref_numeric else None,
            zorder=3.6,
        )
    if failed_rows:
        axis.scatter(
            [x_by_row[id(row)] for row in failed_rows],
            [floor_y] * len(failed_rows),
            s=46,
            marker="x",
            color=FAILED_RED,
            linewidths=1.65,
            label="失败实验" if meta.is_zh else "Failed eval",
            zorder=3.8,
        )

    # Stage 3: Baseline `#0` horizontal dashed reference line + right-aligned label.
    if baseline is not None and scale.baseline_y is not None:
        base_label = (
            f"基线 #0 ({format_compact_number(baseline.value)} {meta.unit})".strip()
            if meta.is_zh
            else f"Baseline #0 ({format_compact_number(baseline.value)} {meta.unit})".strip()
        )
        axis.axhline(
            scale.baseline_y,
            color=INK_SLATE,
            lw=1.3,
            linestyle=(0, (4, 3)),
            label=base_label,
            zorder=2.4,
        )
        base_dur = (
            baseline.source.node_duration_seconds
            if baseline.source.exploration_id == BASELINE_ID
            else None
        )
        base_dur_suffix = (
            f" · {format_compact_duration(base_dur)}"
            if base_dur is not None and base_dur > 0
            else ""
        )
        axis.text(
            x_right - x_span * 0.01,
            scale.baseline_y - span * 0.032,
            f"{'基线 #0' if meta.is_zh else 'Baseline #0'} · {scale.badge_text(baseline.value)}{base_dur_suffix}",
            ha="right",
            va="top",
            fontsize=8.8,
            fontweight=FONT_SEMIBOLD,
            color=INK_SLATE,
            zorder=5,
        )

    # Stage 4: Highlight breakthrough jumps with hollow indigo rings + right-end peak headline.
    if frontier_steps:
        jump_steps = select_ring_steps(frontier_steps)
        axis.scatter(
            [step.x for step in jump_steps],
            [step.y for step in jump_steps],
            s=74,
            facecolor=PAPER_BG,
            edgecolor=FRONTIER_INDIGO,
            linewidth=2.2,
            zorder=5.8,
        )
        best_step = frontier_steps[-1]
        best_dur_tag = (
            f" · {format_compact_duration(best_step.node_duration_seconds)}"
            if best_step.node_duration_seconds is not None and best_step.node_duration_seconds > 0
            else ""
        )
        peak_text = (
            f"最优 #{best_step.exploration_id}  {scale.badge_text(best_step.raw_value)}{best_dur_tag}"
            if meta.is_zh
            else f"Best #{best_step.exploration_id}  {scale.badge_text(best_step.raw_value)}{best_dur_tag}"
        )
        axis.text(
            step_xs[-1],
            best_step.y + span * 0.042,
            peak_text,
            ha="right",
            va="bottom",
            fontsize=11.0,
            fontweight=FONT_SEMIBOLD,
            color=FRONTIER_INDIGO,
            zorder=6.5,
        )

        # Stage 5: Collision-free leader-line callouts for top frontier breakthroughs.
        canvas.draw()
        renderer = canvas.get_renderer()
        place_search_callouts(
            axis,
            renderer,
            jump_steps,
            step_xs,
            step_ys,
            scale,
            baseline_y=scale.baseline_y,
        )

    axis.set_ylabel(scale.y_label, fontsize=10.5, color=INK_SLATE, labelpad=8)
    axis.set_xlabel(
        x_label,
        fontsize=10.2,
        color=INK_SLATE,
        labelpad=7,
    )
    style_clean_axes(axis, subtle_frame=True)

    handles, labels = axis.get_legend_handles_labels()
    if labels:
        figure.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.52, 0.058),
            ncols=min(5, len(labels)),
            frameon=False,
            fontsize=9.2,
            labelcolor=INK_SLATE,
            handletextpad=0.5,
            columnspacing=1.5,
        )

    draw_effort_footer(figure, observations, meta)
    canvas.print_png(path)
    figure.clear()


# ---------------------------------------------------------------------------
# Milestone selection, frontier step calculation, and phase band grouping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrontierJump:
    """One frontier-advancing jump along the search history step envelope."""

    exploration_id: str
    x: float
    raw_value: float
    y: float
    gain_delta: float
    label: str
    is_baseline: bool = False
    node_duration_seconds: int | None = None


def select_milestone_chain(
    observations: list[Observation],
    baseline: MeasuredBaseline | None,
    baseline_index: int | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
) -> list[MilestoneStop]:
    """Extract a clean, monotonically non-regressing milestone sequence in completion order."""
    valid = sorted(
        (
            row
            for row in observations
            if row.stage is None
            and row.measurement.status == "valid"
            and row.measurement.value is not None
            and row.exploration_id != BASELINE_ID
        ),
        key=observation_completion_key,
    )
    stops: list[MilestoneStop] = []
    current_best_y: float | None = None

    if baseline is not None:
        base_y = scale.to_y(baseline.value)
        base_title = meta.baseline_name or (
            baseline.source.item_name if baseline.source.exploration_id == BASELINE_ID else ""
        )
        if not base_title:
            base_title = "初始基线" if meta.is_zh else "Baseline"
        base_measured_at = (
            baseline.source.measured_at_seconds
            if baseline.source.exploration_id == BASELINE_ID
            else 0.0
        )
        base_dur = (
            baseline.source.node_duration_seconds
            if baseline.source.exploration_id == BASELINE_ID
            else None
        )
        stops.append(
            MilestoneStop(
                exploration_id=BASELINE_ID,
                raw_value=baseline.value,
                y=base_y,
                label=shorten_item_label(base_title, max_units=11.8),
                parent_ids=(),
                is_baseline=True,
                measured_at_seconds=base_measured_at,
                node_duration_seconds=base_dur,
                reused_from=baseline.source.reused_from
                if baseline.source.exploration_id == BASELINE_ID
                else None,
            )
        )
        current_best_y = base_y

    def is_better(cand_y: float, ref_y: float) -> bool:
        if scale.use_multiplier or scale.direction == "higher":
            return cand_y > ref_y + 1e-9
        return cand_y < ref_y - 1e-9

    def is_non_regressing_consolidation(row: Observation, cand_y: float, ref_y: float) -> bool:
        if not row.adopted or len(row.parent_ids) < 2:
            return False
        if scale.use_multiplier or scale.direction == "higher":
            return cand_y >= ref_y * 0.998
        return cand_y <= ref_y * 1.002

    has_adopted_gain = any(
        row.adopted
        and row.measurement.value is not None
        and (current_best_y is None or is_better(scale.to_y(row.measurement.value), current_best_y))
        for row in valid
    )

    flat_streak = 0
    for pos, row in enumerate(valid):
        assert row.measurement.value is not None
        cand_y = scale.to_y(row.measurement.value)
        if current_best_y is None:
            accept = not has_adopted_gain or row.adopted
        elif is_better(cand_y, current_best_y):
            # Prefer adopted breakthroughs, while still surfacing a strictly higher live peak.
            accept = row.adopted or not has_adopted_gain or all(
                not is_better(scale.to_y(later.measurement.value), cand_y)
                and not (later.adopted and abs(scale.to_y(later.measurement.value) - cand_y) <= 1e-6)
                for later in valid[pos + 1 :]
                if later.measurement.value is not None
            )
            if accept:
                flat_streak = 0
        elif flat_streak < 2 and is_non_regressing_consolidation(row, cand_y, current_best_y):
            accept = True
            flat_streak += 1
        else:
            accept = False

        if accept:
            if current_best_y is None or is_better(cand_y, current_best_y):
                current_best_y = cand_y
            stops.append(
                MilestoneStop(
                    exploration_id=row.exploration_id,
                    raw_value=row.measurement.value,
                    y=current_best_y,
                    label=shorten_item_label(
                        row.item_name or f"#{row.exploration_id}",
                        max_units=11.8,
                    ),
                    parent_ids=tuple(row.parent_ids),
                    measured_at_seconds=row.measured_at_seconds,
                    node_duration_seconds=row.node_duration_seconds,
                    reused_from=row.reused_from,
                )
            )

    if len(stops) <= MAX_MILESTONE_STOPS:
        return stops

    # Keep `#0`, the final peak, and the highest-step-gain intermediate milestones.
    scored_indices = sorted(
        range(1, len(stops) - 1),
        key=lambda idx: (
            abs(stops[idx].y - stops[idx - 1].y),
            len(stops[idx].parent_ids) > 1,
            idx,
        ),
        reverse=True,
    )
    chosen = sorted({0, len(stops) - 1, *scored_indices[: MAX_MILESTONE_STOPS - 2]})
    return [stops[idx] for idx in chosen]


def compute_search_frontier(
    valid_rows: list[Observation],
    baseline: MeasuredBaseline | None,
    scale: ChartScale,
    direction: str,
    *,
    x_by_row: dict[int, float],
    baseline_x: float,
    end_x: float,
) -> tuple[list[FrontierJump], list[float], list[float]]:
    """Compute frontier-advancing jumps and `(step_xs, step_ys)` for `*-search.png`."""
    by_x: dict[float, list[tuple[float, float, Observation | None]]] = defaultdict(list)
    if baseline is not None:
        by_x[baseline_x].append((scale.to_y(baseline.value), baseline.value, None))

    for row in sorted(valid_rows, key=observation_completion_key):
        if row.exploration_id == BASELINE_ID or row.measurement.value is None:
            continue
        by_x[x_by_row[id(row)]].append(
            (scale.to_y(row.measurement.value), row.measurement.value, row)
        )

    if not by_x:
        return [], [], []

    maximize = scale.use_multiplier or direction == "higher"
    jumps: list[FrontierJump] = []
    step_xs: list[float] = []
    step_ys: list[float] = []
    best_y: float | None = None

    for x in sorted(by_x):
        candidates = by_x[x]
        top_y, top_raw, top_row = (
            max(candidates, key=lambda item: item[0])
            if maximize
            else min(candidates, key=lambda item: item[0])
        )
        improved = best_y is None or (
            top_y > best_y + 1e-9 if maximize else top_y < best_y - 1e-9
        )
        if improved:
            delta = 0.0 if best_y is None else abs(top_y - best_y)
            best_y = top_y
            step_xs.append(x)
            step_ys.append(best_y)
            if top_row is None:
                base_dur = (
                    baseline.source.node_duration_seconds
                    if baseline is not None and baseline.source.exploration_id == BASELINE_ID
                    else None
                )
                jumps.append(
                    FrontierJump(
                        exploration_id=BASELINE_ID,
                        x=x,
                        raw_value=top_raw,
                        y=top_y,
                        gain_delta=delta,
                        label="基线 #0" if scale.y_label and contains_cjk(scale.y_label) else "Baseline #0",
                        is_baseline=True,
                        node_duration_seconds=base_dur,
                    )
                )
            else:
                short_name = shorten_item_label(
                    top_row.item_name or f"#{top_row.exploration_id}",
                    max_units=13.5,
                    max_lines=1,
                )
                jumps.append(
                    FrontierJump(
                        exploration_id=top_row.exploration_id,
                        x=x,
                        raw_value=top_raw,
                        y=top_y,
                        gain_delta=delta,
                        label=f"#{top_row.exploration_id} {short_name}",
                        node_duration_seconds=top_row.node_duration_seconds,
                    )
                )

    if step_xs and step_xs[-1] < end_x and best_y is not None:
        step_xs.append(end_x)
        step_ys.append(best_y)
    return jumps, step_xs, step_ys


def select_ring_steps(frontier_steps: Sequence[FrontierJump]) -> list[FrontierJump]:
    """Filter consecutive micro-plateaus so hollow rings highlight distinct frontier leaps."""
    non_base = [step for step in frontier_steps if not step.is_baseline]
    if not non_base:
        return list(frontier_steps)
    if len(non_base) <= 3:
        return non_base

    y_start = frontier_steps[0].y
    y_end = frontier_steps[-1].y
    total_gain = max(abs(y_end - y_start), 1e-6)
    min_delta = total_gain * 0.025
    x_total = max(1e-6, float(frontier_steps[-1].x - frontier_steps[0].x))
    min_x_gap = x_total * 0.06

    kept: list[FrontierJump] = []
    for idx, step in enumerate(non_base):
        is_first_or_last = idx in (0, len(non_base) - 1)
        far_enough = not kept or (step.x - kept[-1].x) >= min_x_gap
        if is_first_or_last or step.gain_delta >= min_delta or far_enough:
            kept.append(step)
    return kept


def build_phase_bands(
    stops: Sequence[MilestoneStop],
    xs: Sequence[float],
    meta: ChartSessionMeta,
    *,
    x_left: float,
    tail_boundary: float,
    x_right: float,
) -> list[tuple[float, float, str, str]]:
    """Partition milestone stops into 1-3 domain-neutral evolutionary bands plus the frontier band."""
    count = len(stops)
    tail_title = (
        ("持续演进" if meta.is_zh else "Evolving")
        if meta.is_evolving
        else ("收敛交付" if meta.is_zh else "Delivered")
    )

    if count <= 2:
        main_title = "基线与初始验证" if meta.is_zh else "Baseline & bring-up"
        return [
            (x_left, tail_boundary, main_title, BAND_BLUE_A),
            (tail_boundary, x_right, tail_title, BAND_MINT),
        ]

    if count <= 5:
        split = max(1, count // 2)
        b1_end = (xs[split - 1] + xs[split]) * 0.5
        t1 = "基线与早期突破" if meta.is_zh else "Baseline & early breakthroughs"
        has_synthesis = any(len(stop.parent_ids) >= 2 for stop in stops[split:])
        t2 = (
            ("分支演进与多路合流" if meta.is_zh else "Branch breakthroughs & synthesis")
            if has_synthesis
            else ("核心机制突破" if meta.is_zh else "Core mechanism breakthroughs")
        )
        return [
            (x_left, b1_end, t1, BAND_BLUE_A),
            (b1_end, tail_boundary, t2, BAND_BLUE_B),
            (tail_boundary, x_right, tail_title, BAND_MINT),
        ]

    s1 = max(2, round(count * 0.30))
    s2 = max(s1 + 2, round(count * 0.66))
    s2 = min(s2, count - 1)
    b1_end = (xs[s1 - 1] + xs[s1]) * 0.5
    b2_end = (xs[s2 - 1] + xs[s2]) * 0.5
    t1 = "基线与初始验证" if meta.is_zh else "Baseline & bring-up"
    t2 = "并行分支探索与突破" if meta.is_zh else "Parallel branch breakthroughs"
    has_late_synthesis = any(len(stop.parent_ids) >= 2 for stop in stops[s2:])
    t3 = (
        ("多分支合流收敛" if meta.is_zh else "Multi-branch synthesis")
        if has_late_synthesis
        else ("深度迭代收敛" if meta.is_zh else "Deep iterative convergence")
    )
    return [
        (x_left, b1_end, t1, BAND_BLUE_A),
        (b1_end, b2_end, t2, BAND_BLUE_B),
        (b2_end, tail_boundary, t3, BAND_BLUE_A),
        (tail_boundary, x_right, tail_title, BAND_MINT),
    ]


# ---------------------------------------------------------------------------
# Exact renderer bounding-box callout placement solvers
# ---------------------------------------------------------------------------


def place_milestone_callouts(
    axis: Axes,
    renderer: RendererBase,
    xs: Sequence[float],
    ys: Sequence[float],
    stops: Sequence[MilestoneStop],
    scale: ChartScale,
    *,
    is_zh: bool = False,
    include_node_id: bool = False,
) -> None:
    """Attach alternating, non-overlapping two-tier callouts to every milestone in `*-milestones.png`."""
    from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker

    placed_boxes: list[Bbox] = []
    curve_pixels: list[tuple[float, float]] = [
        tuple(axis.transData.transform((x, y))) for x, y in zip(xs, ys)
    ]
    for seg_idx in range(len(xs) - 1):
        x0, y0 = xs[seg_idx], ys[seg_idx]
        x1, y1 = xs[seg_idx + 1], ys[seg_idx + 1]
        for frac in (0.08, 0.16, 0.25, 0.38, 0.5, 0.65, 0.8, 0.92):
            curve_pixels.append(
                tuple(axis.transData.transform((x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac)))
            )

    axes_bbox = axis.get_window_extent(renderer)
    safe_top = axes_bbox.y1 - axes_bbox.height * 0.11
    safe_bottom = axes_bbox.y0 + axes_bbox.height * 0.03

    def build_ab(x: float, y: float, badge: str, label: str, dx: float, dy: float) -> AnnotationBbox:
        packer = VPacker(
            children=[
                TextArea(
                    badge,
                    textprops={
                        "fontsize": 10.8,
                        "fontweight": FONT_SEMIBOLD,
                        "color": ROADMAP_TEAL,
                        "ha": "center",
                    },
                ),
                TextArea(
                    label,
                    textprops={
                        "fontsize": 8.6,
                        "color": INK_SLATE,
                        "ha": "center",
                        "multialignment": "center",
                    },
                ),
            ],
            align="center",
            pad=0,
            sep=2.2,
        )
        arrow = (
            {
                "arrowstyle": "-",
                "color": "#94a3b8",
                "lw": 0.85,
                "shrinkA": 0,
                "shrinkB": 5,
            }
            if abs(dx) >= 18.0
            else None
        )
        return AnnotationBbox(
            packer,
            (x, y),
            xybox=(dx, dy),
            xycoords="data",
            boxcoords="offset points",
            box_alignment=(0.5, 0.0 if dy > 0 else 1.0),
            frameon=False,
            arrowprops=arrow,
            pad=0.1,
            zorder=6,
        )

    y_span = max(max(ys) - min(ys), 1e-6)
    for idx, (x, y, stop) in enumerate(zip(xs, ys, stops)):
        badge = format_stop_badge(stop, scale, is_zh=is_zh)
        if include_node_id:
            merge_note = ("（合流）" if is_zh else " (merge) ") if len(stop.parent_ids) >= 2 else " "
            prefix = f"#{stop.exploration_id}{merge_note}"
            callout_label = (
                stop.label if stop.label.startswith(f"#{stop.exploration_id}") else f"{prefix}{stop.label}"
            )
        else:
            callout_label = stop.label
        if idx == 0 or idx == len(ys) - 1:
            prefer_above = True
        else:
            prefer_above = ((len(ys) - 1 - idx) % 2 == 0)
            prev_dy = y - ys[idx - 1]
            next_dy = ys[idx + 1] - y
            if prev_dy > 0 and next_dy <= prev_dy * 0.25:
                prefer_above = True
            elif next_dy > prev_dy + y_span * 0.12:
                prefer_above = False

        directions = [1, -1] if prefer_above else [-1, 1]
        magnitudes = (22, 36, 50, 64)
        dx_offsets = (0.0, 24.0, -24.0, 46.0, -46.0)
        candidates = [
            (dx, sign * mag)
            for dx in dx_offsets
            for mag in magnitudes
            for sign in directions
        ]

        best_offset: tuple[float, float] | None = None
        best_bbox: Bbox | None = None
        best_cost = float("inf")

        for dx, dy in candidates:
            probe_ab = build_ab(x, y, badge, callout_label, dx, dy)
            axis.add_artist(probe_ab)
            bbox = probe_ab.get_window_extent(renderer).expanded(1.06, 1.12)
            cost = score_callout_bbox(
                bbox,
                placed_boxes=placed_boxes,
                point_pixels=curve_pixels,
                axes_bbox=axes_bbox,
                safe_top=safe_top,
                safe_bottom=safe_bottom,
                distance_penalty=(
                    abs(dy) * 0.12
                    + abs(dx) * 0.10
                    + (0.0 if (dy > 0) == prefer_above else 18.0)
                ),
            )
            probe_ab.remove()
            if cost < best_cost:
                best_cost = cost
                best_offset = (dx, dy)
                best_bbox = bbox
                if cost < 15.0:
                    break

        if best_offset is not None and best_bbox is not None:
            axis.add_artist(build_ab(x, y, badge, callout_label, *best_offset))
            placed_boxes.append(best_bbox)


def place_search_callouts(
    axis: Axes,
    renderer: RendererBase,
    frontier_steps: Sequence[FrontierJump],
    step_xs: Sequence[float],
    step_ys: Sequence[float],
    scale: ChartScale,
    *,
    baseline_y: float | None,
) -> None:
    """Attach leader-line two-tier callouts to key frontier breakthroughs in `*-search.png`."""
    from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker
    from matplotlib.transforms import Bbox as MplBbox

    non_baseline = [step for step in frontier_steps if not step.is_baseline]
    if not non_baseline:
        return

    # Exclude the final step when multiple jumps exist because the right-end headline already names it.
    pool = list(non_baseline[:-1]) if len(non_baseline) > 1 else list(non_baseline)
    if len(pool) > MAX_SEARCH_CALLOUTS:
        ranked = sorted(pool, key=lambda s: (s.gain_delta, s.x), reverse=True)[:MAX_SEARCH_CALLOUTS]
        selected = sorted(ranked, key=lambda s: s.x)
    else:
        selected = pool

    if not selected:
        return

    axes_bbox = axis.get_window_extent(renderer)
    safe_top = axes_bbox.y1 - 8.0
    safe_bottom = axes_bbox.y0 + axes_bbox.height * 0.08
    ring_pixels = [tuple(axis.transData.transform((step.x, step.y))) for step in frontier_steps]

    # Sample both horizontal plateaus and vertical step risers so callouts never cross the step curve.
    curve_samples: list[tuple[float, float]] = list(ring_pixels)
    for idx in range(len(step_xs) - 1):
        x0, x1 = step_xs[idx], step_xs[idx + 1]
        y0, y1 = step_ys[idx], step_ys[idx + 1]
        for frac in (0.2, 0.4, 0.6, 0.8):
            curve_samples.append(tuple(axis.transData.transform((x0 + (x1 - x0) * frac, y0))))
            if abs(y1 - y0) > 1e-9:
                curve_samples.append(tuple(axis.transData.transform((x1, y0 + (y1 - y0) * frac))))

    placed_boxes: list[Bbox] = [
        axis.transAxes.transform_bbox(make_unit_bbox(0.72, 0.84, 0.99, 0.99))
    ]
    if baseline_y is not None:
        bx, by = axis.transData.transform((step_xs[-1], baseline_y))
        placed_boxes.append(MplBbox.from_bounds(bx - 210, by - 28, 215, 28))

    candidate_offsets = (
        (-22, 26),
        (24, -28),
        (-38, 42),
        (26, 26),
        (36, -44),
        (-54, 56),
        (18, 46),
        (-28, -34),
        (50, -24),
        (-70, 30),
    )

    def build_search_ab(step: FrontierJump, badge: str, dx: float, dy: float) -> AnnotationBbox:
        align_mode = "right" if dx < 0 else "left"
        packer = VPacker(
            children=[
                TextArea(
                    badge,
                    textprops={
                        "fontsize": 10.2,
                        "fontweight": FONT_SEMIBOLD,
                        "color": FRONTIER_INDIGO,
                        "ha": align_mode,
                    },
                ),
                TextArea(
                    step.label,
                    textprops={
                        "fontsize": 8.4,
                        "color": INK_SLATE,
                        "ha": align_mode,
                    },
                ),
            ],
            align=align_mode,
            pad=0,
            sep=1.6,
        )
        rel_x = 0.96 if dx < 0 else 0.04
        rel_y = 0.14 if dy > 0 else 0.86
        return AnnotationBbox(
            packer,
            (step.x, step.y),
            xybox=(dx, dy),
            xycoords="data",
            boxcoords="offset points",
            box_alignment=(1.0 if dx < 0 else 0.0, 0.0 if dy > 0 else 1.0),
            frameon=True,
            bboxprops={
                "boxstyle": "round,pad=0.18",
                "facecolor": SEARCH_PANEL_BG,
                "edgecolor": "none",
                "alpha": 0.88,
            },
            arrowprops={
                "arrowstyle": "-",
                "color": LEADER_GRAY,
                "lw": 0.9,
                "shrinkA": 0,
                "shrinkB": 5,
                "relpos": (rel_x, rel_y),
            },
            zorder=6.2,
        )

    for step in selected:
        base_badge = scale.badge_text(step.raw_value)
        badge = (
            f"{base_badge} · {format_compact_duration(step.node_duration_seconds)}"
            if step.node_duration_seconds is not None and step.node_duration_seconds > 0
            else base_badge
        )
        best_offset: tuple[float, float] | None = None
        best_bbox: Bbox | None = None
        best_cost = float("inf")

        for dx, dy in candidate_offsets:
            probe_ab = build_search_ab(step, badge, dx, dy)
            axis.add_artist(probe_ab)
            bbox = probe_ab.get_window_extent(renderer).expanded(1.05, 1.10)
            dist = (dx * dx + dy * dy) ** 0.5
            cost = score_callout_bbox(
                bbox,
                placed_boxes=placed_boxes,
                point_pixels=curve_samples,
                axes_bbox=axes_bbox,
                safe_top=safe_top,
                safe_bottom=safe_bottom,
                distance_penalty=dist * 0.14,
            )
            probe_ab.remove()
            if cost < best_cost:
                best_cost = cost
                best_offset = (dx, dy)
                best_bbox = bbox
                if cost < 14.0:
                    break

        if best_offset is not None and best_bbox is not None:
            axis.add_artist(build_search_ab(step, badge, *best_offset))
            placed_boxes.append(best_bbox)


def score_callout_bbox(
    bbox: Bbox,
    *,
    placed_boxes: Sequence[Bbox],
    point_pixels: Sequence[tuple[float, float]],
    axes_bbox: Bbox,
    safe_top: float,
    safe_bottom: float,
    distance_penalty: float,
) -> float:
    """Compute overlap and boundary violation cost for one candidate callout `bbox`."""
    cost = distance_penalty
    if bbox.x0 < axes_bbox.x0 + 6:
        cost += 400.0 + (axes_bbox.x0 + 6 - bbox.x0) * 8.0
    if bbox.x1 > axes_bbox.x1 - 6:
        cost += 400.0 + (bbox.x1 - (axes_bbox.x1 - 6)) * 8.0
    if bbox.y1 > safe_top:
        cost += 350.0 + (bbox.y1 - safe_top) * 8.0
    if bbox.y0 < safe_bottom:
        cost += 350.0 + (safe_bottom - bbox.y0) * 8.0

    for prior in placed_boxes:
        if bbox.overlaps(prior):
            ix = max(0.0, min(bbox.x1, prior.x1) - max(bbox.x0, prior.x0))
            iy = max(0.0, min(bbox.y1, prior.y1) - max(bbox.y0, prior.y0))
            cost += 2000.0 + ix * iy * 0.5

    for px, py in point_pixels:
        if (bbox.x0 - 4) <= px <= (bbox.x1 + 4) and (bbox.y0 - 4) <= py <= (bbox.y1 + 4):
            cost += 260.0
    return cost


def make_unit_bbox(x0: float, y0: float, x1: float, y1: float) -> Bbox:
    """Construct a `Bbox` in `[0, 1]` axes coordinates."""
    from matplotlib.transforms import Bbox as MplBbox

    return MplBbox.from_extents(x0, y0, x1, y1)


# ---------------------------------------------------------------------------
# Typography, scale normalization, axis styling, and effort footer helpers
# ---------------------------------------------------------------------------


def resolve_chart_fonts() -> list[str]:
    """Return installed CJK-capable and clean geometric sans-serif font families."""
    from matplotlib.font_manager import fontManager

    available = {font.name for font in fontManager.ttflist}
    preferred = (
        "PingFang SC",
        "Hiragino Sans GB",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Microsoft YaHei",
        "Heiti SC",
        "STHeiti",
        "Arial Unicode MS",
        "Helvetica Neue",
        "Helvetica",
    )
    return [*(name for name in preferred if name in available), "DejaVu Sans"]


def build_chart_scale(
    direction: str,
    observations: list[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
) -> ChartScale:
    """Construct `ChartScale`, preferring `1.00×` speedup normalization when values are positive."""
    numeric_values = [
        row.measurement.value
        for row in observations
        if row.measurement.value is not None
    ]
    can_normalize = (
        baseline is not None
        and baseline.value > 0
        and bool(numeric_values)
        and all(val > 0 for val in numeric_values)
    )
    probe = f"{meta.metric} {meta.unit}".lower()
    if can_normalize:
        assert baseline is not None
        if direction == "higher" and any(k in probe for k in ("throughput", "tok/s", "tokens/s", "qps", "rps", "tflops", "gb/s")):
            y_label = "端到端吞吐提升倍率" if meta.is_zh else "End-to-end throughput gain"
        elif direction == "lower" and any(k in probe for k in ("ms", "sec", "latency", "ttft", "itl", "tpot", "time")):
            y_label = "延迟加速倍率" if meta.is_zh else "Latency speedup"
        else:
            y_label = "相对基线提升倍率" if meta.is_zh else "Performance gain"
        return ChartScale(
            use_multiplier=True,
            direction=direction,
            baseline_raw=baseline.value,
            baseline_y=1.0,
            unit=meta.unit,
            y_label=y_label,
        )

    arrow = "↑" if direction == "higher" else "↓"
    unit_part = f" ({meta.unit})" if meta.unit else ""
    y_label = (
        f"实测数值{unit_part} {arrow}"
        if meta.is_zh
        else f"Measured value{unit_part} {arrow}"
    )
    return ChartScale(
        use_multiplier=False,
        direction=direction,
        baseline_raw=baseline.value if baseline is not None else None,
        baseline_y=baseline.value if baseline is not None else None,
        unit=meta.unit,
        y_label=y_label,
    )


def format_chart_headline(meta: ChartSessionMeta, fallback_title: str, *, kind: str) -> str:
    """Format the top-left bold title for `milestones` or `search` charts."""
    if meta.metric:
        prefix = f"{meta.condition} · {meta.metric}" if meta.condition else meta.metric
        if kind == "milestones":
            return f"{prefix} 端到端优化演进" if meta.is_zh else f"{prefix} optimization milestones"
        return f"{prefix} 全局探索轨迹与最优前沿" if meta.is_zh else f"{prefix} autonomous search trajectory"
    return fallback_title


def format_chart_subtitle(
    observations: list[Observation],
    baseline: MeasuredBaseline | None,
    scale: ChartScale,
    meta: ChartSessionMeta,
    direction: str,
) -> str:
    """Format raw baseline -> best grounding summary under the chart headline."""
    unit_suffix = f" {meta.unit}" if meta.unit else ""
    valid_candidates = [
        row
        for row in observations
        if row.measurement.status == "valid"
        and row.measurement.value is not None
        and row.exploration_id != BASELINE_ID
    ]
    best_row = None
    if valid_candidates:
        best_row = (
            max(valid_candidates, key=lambda r: r.measurement.value or 0.0)
            if direction == "higher"
            else min(valid_candidates, key=lambda r: r.measurement.value or 0.0)
        )

    parts: list[str] = []
    if baseline is not None:
        base_str = f"{format_compact_number(baseline.value)}{unit_suffix}"
        parts.append(f"基线 #0: {base_str}" if meta.is_zh else f"Baseline #0: {base_str}")
    else:
        parts.append("未测量基线 #0" if meta.is_zh else "No measured baseline #0")

    if best_row is not None and best_row.measurement.value is not None:
        best_val = best_row.measurement.value
        best_str = f"{format_compact_number(best_val)}{unit_suffix}"
        gain_tags: list[str] = []
        if (mult := speedup_multiplier(best_row.measurement, baseline)) is not None:
            gain_tags.append(format_multiplier(mult))
        if (pct := improvement_percent(best_row.measurement, baseline)) is not None:
            gain_tags.append(format_improvement_percent(pct))
        tag_str = f" ({', '.join(gain_tags)})" if gain_tags else ""
        parts.append(
            f"当前最优 #{best_row.exploration_id}: {best_str}{tag_str}"
            if meta.is_zh
            else f"Best #{best_row.exploration_id}: {best_str}{tag_str}"
        )
    return "   →   ".join(parts)


def draw_effort_footer(
    figure: Figure,
    observations: Sequence[Observation],
    meta: ChartSessionMeta,
) -> None:
    """Draw the Qwen-style bottom progress bar summarizing total agent calls, explorations, and runtime."""
    stats: list[str] = []
    if meta.total_turns > 0:
        stats.append(
            f"{meta.total_turns} 次调用" if meta.is_zh else f"{meta.total_turns} tool/LLM calls"
        )
    exp_count = max(meta.total_explorations, len({row.exploration_id for row in observations}))
    if exp_count > 0:
        stats.append(f"{exp_count} 个探索节点" if meta.is_zh else f"{exp_count} explorations")
    if meta.active_seconds and meta.active_seconds >= 60:
        hours = meta.active_seconds / 3600.0
        dur_text = f"{hours:.1f}h" if hours >= 1.0 else format_seconds(round(meta.active_seconds))
        stats.append(dur_text)
    if not stats:
        return

    summary = " · ".join(stats)
    bar_ax = figure.add_axes((0.068, 0.014, 0.905, 0.032))
    bar_ax.set_xlim(0.0, 1.0)
    bar_ax.set_ylim(0.0, 1.0)
    bar_ax.axis("off")

    text_obj = bar_ax.text(
        1.0,
        0.5,
        summary,
        ha="right",
        va="center",
        fontsize=9.5,
        fontweight=FONT_SEMIBOLD,
        color=FRONTIER_INDIGO,
    )
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    text_bbox = text_obj.get_window_extent(renderer)
    ax_bbox = bar_ax.get_window_extent(renderer)
    line_end = max(0.12, (text_bbox.x0 - ax_bbox.x0 - 28.0) / max(1.0, ax_bbox.width))
    bar_ax.plot([0.0, line_end], [0.5, 0.5], color="#e2e8f4", lw=3.2, solid_capstyle="round", zorder=1)
    bar_ax.plot([0.0, line_end], [0.5, 0.5], color=FRONTIER_INDIGO, lw=2.8, solid_capstyle="round", zorder=2)
    bar_ax.scatter([line_end], [0.5], s=62, color=FRONTIER_INDIGO, zorder=3)


def style_clean_axes(axis: Axes, *, subtle_frame: bool = False) -> None:
    """Apply clean publication-grade spine and tick styling to `axis`."""
    if subtle_frame:
        for side in ("top", "right", "left"):
            axis.spines[side].set_color("#e5e9f2")
            axis.spines[side].set_linewidth(0.7)
        axis.spines["bottom"].set_color("#cbd5e1")
        axis.spines["bottom"].set_linewidth(0.9)
    else:
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#cbd5e1")
        axis.spines["bottom"].set_linewidth(0.9)
    axis.tick_params(axis="both", labelsize=9.2, colors=INK_MUTED, length=0, pad=6)


def draw_empty_notice(axis: Axes, message: str) -> None:
    """Render a centered empty-state message when a series has no numeric data yet."""
    axis.set_xticks([])
    axis.set_yticks([])
    style_clean_axes(axis)
    axis.text(
        0.5,
        0.5,
        message,
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=11,
        color=INK_MUTED,
    )


def shorten_item_label(
    text: str,
    *,
    max_units: float = 11.8,
    max_lines: int = 2,
) -> str:
    """Format an exploration title into 1-2 balanced lines using visual CJK/ASCII display widths."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""
    if visual_text_units(cleaned) <= max_units:
        return cleaned
    if max_lines <= 1:
        return clip_by_visual_units(cleaned, max_units)

    # Prefer natural clause breaks (`：`, `、`, `与`, `及`, spaces, hyphens) near half the visual width.
    target = min(max_units, max(4.0, visual_text_units(cleaned) * 0.5))
    separators = ("：", ":", "、", "与", "及", "+", " ", "-", "/")
    best_split: int | None = None
    best_dist = float("inf")
    acc = 0.0
    for idx, ch in enumerate(cleaned):
        acc += char_visual_units(ch)
        if 2 <= idx < len(cleaned) - 2 and ch in separators and acc <= max_units + 0.6:
            dist = abs(acc - target)
            if dist < best_dist:
                best_dist = dist
                best_split = idx + (0 if ch in ("与", "及", "+") else 1)

    if best_split is None:
        acc = 0.0
        best_split = len(cleaned)
        for idx, ch in enumerate(cleaned):
            if acc + char_visual_units(ch) > max_units:
                best_split = max(1, idx)
                break
            acc += char_visual_units(ch)

    first = cleaned[:best_split].rstrip(" 、：:,-—")
    second = cleaned[best_split:].lstrip(" 、：:,-—")
    if visual_text_units(second) > max_units:
        second = clip_by_visual_units(second, max_units)
    return f"{first}\n{second}" if second else first


def char_visual_units(ch: str) -> float:
    """Return approximate visual width in CJK-character units (`1.0` fullwidth, `0.54` ASCII)."""
    return 1.0 if ord(ch) > 0x2E7F else 0.54


def visual_text_units(text: str) -> float:
    """Return approximate total visual width of `text` in CJK-character units."""
    return sum(char_visual_units(ch) for ch in text)


def clip_by_visual_units(text: str, max_units: float) -> str:
    """Clip `text` with an ellipsis so its visual width fits within `max_units`."""
    budget = max(1.5, max_units - 0.7)
    acc = 0.0
    out: list[str] = []
    for ch in text:
        w = char_visual_units(ch)
        if acc + w > budget:
            break
        out.append(ch)
        acc += w
    return "".join(out).rstrip(" 、：:,-—") + "…"


def choose_multiplier_tick_step(y_span: float, *, target_ticks: int = 6) -> float:
    """Choose a clean `MultipleLocator` step (`0.1`, `0.2`, `0.25`, `0.5`, `1`, `2`, `5`) hitting `1×`."""
    raw = max(0.05, y_span / max(3, target_ticks))
    for step in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
        if step >= raw * 0.85:
            return step
    return 50.0


def format_axis_multiplier(value: float) -> str:
    """Format Y-axis tick multipliers (`1×`, `1.5×`, `2×`)."""
    if abs(value) < 1e-9:
        return "0×"
    if abs(value - round(value)) < 1e-6:
        return f"{round(value)}×"
    return f"{value:.2f}".rstrip("0").rstrip(".") + "×"


def format_compact_number(value: float) -> str:
    """Format raw metric values cleanly without scientific-notation noise."""
    abs_val = abs(value)
    if abs_val >= 1000:
        return f"{value:,.0f}"
    if abs_val >= 100:
        return f"{value:.1f}"
    if abs_val >= 10:
        return f"{value:.2f}"
    return f"{value:.4g}"


def has_meaningful_time_axis(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
) -> bool:
    """Return True when non-baseline observations carry positive session elapsed timestamps."""
    candidate_times = [
        row.measured_at_seconds
        for row in observations
        if row.exploration_id != BASELINE_ID and row.measured_at_seconds is not None
    ]
    if not candidate_times:
        return False
    if max(candidate_times) > 0.0:
        return True
    return (meta.active_seconds or 0.0) > 0.0 and len(set(candidate_times)) > 1


def observation_completion_key(row: Observation) -> tuple[int, float, int, int, int]:
    """Sort key ordering evaluations strictly by true completion sequence rather than proposal ID."""
    stage_rank = row.stage if row.stage is not None else 10**6
    if row.exploration_id == BASELINE_ID:
        return (-2, row.measured_at_seconds or 0.0, 0, row.index, stage_rank)
    if row.reused_from is not None and row.measured_at_seconds is None:
        return (-1, 0.0, 0, row.index, stage_rank)
    if row.measured_at_seconds is not None or row.evaluation_step is not None:
        return (
            0,
            row.measured_at_seconds if row.measured_at_seconds is not None else float("inf"),
            row.evaluation_step if row.evaluation_step is not None else 10**9,
            row.index,
            stage_rank,
        )
    return (1, float("inf"), 10**9, row.index, stage_rank)


def resolve_search_coordinates(
    observations: Sequence[Observation],
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
    *,
    x_axis: ResolvedXAxis,
) -> tuple[dict[int, float], float, float, str, str]:
    """Map every `Observation` to its `time` or `step` X coordinate, returning `(x_by_row, base_x, end_x, label, unit)`."""
    ordered = sorted(observations, key=observation_completion_key)
    if x_axis == "time":
        raw_by_event: dict[tuple[str, int | None], float] = {}
        running_fallback = 0.0
        for row in ordered:
            event_key = (row.exploration_id, row.stage)
            if event_key in raw_by_event:
                continue
            if row.measured_at_seconds is not None:
                sec = max(0.0, float(row.measured_at_seconds))
                running_fallback = max(running_fallback, sec)
            elif row.exploration_id == BASELINE_ID or row.reused_from is not None:
                sec = 0.0
            else:
                running_fallback += max(float(row.node_duration_seconds or 0), 1.0)
                sec = running_fallback
            raw_by_event[event_key] = sec

        base_sec = 0.0
        if baseline is not None and baseline.source.exploration_id == BASELINE_ID:
            base_sec = raw_by_event.get(
                (BASELINE_ID, baseline.source.stage),
                baseline.source.measured_at_seconds or 0.0,
            )
        max_secs = max(
            [*raw_by_event.values(), base_sec, meta.active_seconds or 0.0, 1.0]
        )
        unit_suffix, divisor, axis_label = choose_time_axis_scale(max_secs, is_zh=meta.is_zh)
        x_by_row = {
            id(row): raw_by_event[(row.exploration_id, row.stage)] / divisor
            for row in observations
        }
        base_x = base_sec / divisor
        end_x = max(
            max(x_by_row.values(), default=0.0),
            base_x,
            (meta.active_seconds or 0.0) / divisor,
        )
        return x_by_row, base_x, end_x, axis_label, unit_suffix

    has_completion_metadata = any(
        row.evaluation_step is not None
        or row.measured_at_seconds is not None
        or row.stage is not None
        for row in observations
    )
    step_by_event: dict[tuple[str, int | None], float] = {}
    next_step = 1
    for row in ordered:
        event_key = (row.exploration_id, row.stage)
        if event_key in step_by_event:
            continue
        if row.exploration_id == BASELINE_ID:
            step_by_event[event_key] = 0.0
        elif has_completion_metadata:
            if row.evaluation_step is not None and row.evaluation_step >= next_step:
                step_val = float(row.evaluation_step)
                next_step = row.evaluation_step + 1
            elif row.reused_from is not None and row.measured_at_seconds is None:
                step_val = 0.0
            else:
                step_val = float(next_step)
                next_step += 1
            step_by_event[event_key] = step_val
        else:
            step_by_event[event_key] = float(row.index)

    x_by_row = {id(row): step_by_event[(row.exploration_id, row.stage)] for row in observations}
    base_x = (
        0.0
        if baseline is None or baseline.source.exploration_id == BASELINE_ID
        else x_by_row.get(id(baseline.source), float(baseline.source.index))
    )
    max_step = max(
        max(x_by_row.values(), default=1.0),
        base_x,
        1.0 if has_completion_metadata else float(max(meta.total_explorations - 1, 1)),
    )
    axis_label = (
        "实验评测步数（按完成顺序）"
        if meta.is_zh
        else "Evaluation step (in completion order)"
    )
    return x_by_row, base_x, max_step, axis_label, ""


def resolve_milestone_seconds(stops: Sequence[MilestoneStop]) -> list[float]:
    """Resolve monotonically non-decreasing active-runtime seconds along `stops`."""
    out: list[float] = []
    running = 0.0
    for stop in stops:
        if stop.measured_at_seconds is not None:
            sec = max(running, float(stop.measured_at_seconds))
        elif stop.is_baseline or stop.reused_from:
            sec = running
        else:
            sec = running + float(max(stop.node_duration_seconds or 0, 1))
        running = sec
        out.append(sec)
    return out


def choose_time_axis_scale(max_seconds: float, *, is_zh: bool) -> tuple[str, float, str]:
    """Select `(unit_suffix, divisor, axis_label)` (`s`, `m`, or `h`) for `max_seconds`."""
    if max_seconds < 120.0:
        return ("s", 1.0, "会话累计活跃耗时（秒）" if is_zh else "Active runtime (s)")
    if max_seconds < 7200.0:
        return ("m", 60.0, "会话累计活跃耗时（分钟）" if is_zh else "Active runtime (min)")
    return ("h", 3600.0, "会话累计活跃耗时（小时）" if is_zh else "Active runtime (h)")


def format_time_tick(value: float, unit_suffix: str) -> str:
    """Format an X-axis runtime tick (`0m`, `15m`, `1.5h`, `30s`) without negative zero."""
    if abs(value) < 1e-6:
        return f"0{unit_suffix}"
    if value < 0:
        return ""
    if abs(value - round(value)) < 1e-4:
        return f"{round(value)}{unit_suffix}"
    return f"{value:.1f}".rstrip("0").rstrip(".") + unit_suffix


def format_milestone_step_tick(
    stop: MilestoneStop,
    *,
    show_time: bool,
    is_zh: bool,
) -> str:
    """Format a step-mode milestone tick (`#27 (merge)\\n@1.8h` or `#5\\n@12m`)."""
    merge_tag = ("（合流）" if is_zh else " (merge)") if len(stop.parent_ids) >= 2 else ""
    head = f"#{stop.exploration_id}{merge_tag}"
    if not show_time:
        return head
    if stop.reused_from and not stop.is_baseline:
        sub = "复用" if is_zh else "ref"
        return f"{head}\n{sub}"
    if stop.measured_at_seconds is not None:
        stamp = format_compact_duration(round(stop.measured_at_seconds))
        return f"{head}\n@{stamp}"
    return head


def format_stop_badge(stop: MilestoneStop, scale: ChartScale, *, is_zh: bool) -> str:
    """Format milestone callout Tier-1 badge combining metric gain and per-node duration."""
    base = scale.badge_text(stop.raw_value)
    if stop.node_duration_seconds is not None and stop.node_duration_seconds > 0:
        return f"{base} · {format_compact_duration(stop.node_duration_seconds)}"
    if stop.reused_from and not stop.is_baseline:
        return f"{base} · {'复用' if is_zh else 'ref'}"
    return base


def infer_fallback_meta(title: str, observations: Sequence[Observation]) -> ChartSessionMeta:
    """Build fallback `ChartSessionMeta` when `render_progress_charts` is called without `meta`."""
    parts = [part.strip() for part in title.split("·")]
    condition = parts[0] if len(parts) >= 2 else ""
    metric = ""
    unit = ""
    if len(parts) >= 2:
        m = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", parts[1])
        if m:
            metric, unit = m.group(1).strip(), m.group(2).strip()
        else:
            metric = parts[1]
    is_zh = contains_cjk(title) or any(contains_cjk(obs.item_name) for obs in observations)
    return ChartSessionMeta(
        condition=condition,
        metric=metric,
        unit=unit,
        is_zh=is_zh,
        total_explorations=len({obs.exploration_id for obs in observations}),
    )


MAX_CACHED_CHART_PNGS = 96
CHART_CACHE_LOCK = threading.Lock()
CHART_PNG_CACHE: OrderedDict[tuple[object, ...], bytes] = OrderedDict()


def build_chart_series_key(
    title: str,
    direction: str,
    observations: Sequence[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
    meta: ChartSessionMeta,
) -> tuple[object, ...]:
    """Build an immutable tuple key capturing every series input affecting rendered PNG pixels."""
    obs_tuple = tuple(
        (
            obs.exploration_id,
            obs.index,
            obs.measurement.condition,
            obs.measurement.metric,
            obs.measurement.value,
            obs.measurement.unit,
            obs.measurement.direction,
            obs.measurement.status,
            obs.adopted,
            tuple(obs.parent_ids),
            obs.ancestor_ids,
            obs.item_name,
            round(obs.measured_at_seconds, 2) if obs.measured_at_seconds is not None else None,
            obs.evaluation_step,
            obs.node_duration_seconds,
            obs.reused_from,
            obs.stage,
        )
        for obs in observations
    )
    baseline_tuple = (
        (
            baseline.value,
            baseline.source.exploration_id,
            baseline.source.measurement.status,
            round(baseline.source.measured_at_seconds, 2)
            if baseline.source.measured_at_seconds is not None
            else None,
            baseline.source.node_duration_seconds,
        )
        if baseline is not None
        else None
    )
    return (
        title,
        direction,
        baseline_index,
        baseline_tuple,
        meta.condition,
        meta.metric,
        meta.unit,
        meta.is_zh,
        meta.is_evolving,
        meta.baseline_name,
        obs_tuple,
    )


def lookup_cached_chart_png(key: tuple[object, ...]) -> bytes | None:
    """Return cached PNG bytes for `key` if already rendered in this process."""
    with CHART_CACHE_LOCK:
        cached = CHART_PNG_CACHE.get(key)
        if cached is not None:
            CHART_PNG_CACHE.move_to_end(key)
        return cached


def store_cached_chart_png(key: tuple[object, ...], png_bytes: bytes) -> None:
    """Store rendered PNG bytes for `key` in the bounded in-memory LRU cache."""
    with CHART_CACHE_LOCK:
        CHART_PNG_CACHE[key] = png_bytes
        CHART_PNG_CACHE.move_to_end(key)
        while len(CHART_PNG_CACHE) > MAX_CACHED_CHART_PNGS:
            CHART_PNG_CACHE.popitem(last=False)
