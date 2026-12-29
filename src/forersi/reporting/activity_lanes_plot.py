# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Matplotlib GridSpec layout and horizontal per-member activity-lane rendering."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from forersi.reporting.activity_lanes import (
    ActivityLane,
    ActivitySpan,
    SessionActivityTimeline,
)
from forersi.reporting.chart_layout import (
    FONT_SEMIBOLD,
    ChartPalette,
    ChartSessionMeta,
    axis_chart_palette,
    chart_palette,
    clip_by_visual_units,
    humanize_identifier,
    localize_metric_identifier,
    visual_text_units,
)
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

__all__ = [
    "create_chart_axes",
    "draw_frontier_drop_guides",
    "fit_chart_gutters",
    "render_activity_lanes_panel",
]

_COLOR_WORKING_MATURE = "#2563eb"
_COLOR_WORKING_ACTIVE = "#0ea5e9"
_COLOR_MEASURING_BG = "#14b8a6"
_COLOR_MEASURING_FG = "#0d9488"
_COLOR_REVIEWING = "#16a34a"
_COLOR_OVERSIGHT = "#8b5cf6"
_COLOR_INTERVENTION = "#ea580c"
_COLOR_SUPERVISING = "#6366f1"


@dataclass(frozen=True, slots=True)
class _ChartLayoutProfile:
    """Standard vs widescreen GridSpec geometry profile in inches and figure fractions."""

    fig_w_single: float
    fig_h_single: float
    left_single: float
    right_single: float
    fig_w_dual: float
    top_in: float
    score_in: float
    gap_base_in: float
    lane_pitch_in: float
    bot_in: float
    left_dual: float
    right_dual: float
    title_max_single: float
    title_max_dual: float
    legend_max_cols: int


_STANDARD_LAYOUT = _ChartLayoutProfile(
    fig_w_single=8.6,
    fig_h_single=4.8,
    left_single=0.105,
    right_single=0.960,
    fig_w_dual=9.2,
    top_in=0.68,
    score_in=3.22,
    gap_base_in=0.33,
    lane_pitch_in=0.236,
    bot_in=0.62,
    left_dual=0.130,
    right_dual=0.816,
    title_max_single=36.0,
    title_max_dual=32.0,
    legend_max_cols=5,
)

_WIDE_LAYOUT = _ChartLayoutProfile(
    fig_w_single=12.8,
    fig_h_single=4.1,
    left_single=0.046,
    right_single=0.986,
    fig_w_dual=15.0,
    top_in=0.32,
    score_in=2.24,
    gap_base_in=0.22,
    lane_pitch_in=0.184,
    bot_in=0.47,
    left_dual=0.048,
    right_dual=0.916,
    title_max_single=56.0,
    title_max_dual=52.0,
    legend_max_cols=9,
)


def create_chart_axes(
    meta: ChartSessionMeta,
    fallback_title: str,
    *,
    dpi: int,
    timeline: SessionActivityTimeline | None = None,
    wide_layout: bool = False,
    viewport_aspect: float | None = None,
) -> tuple[Figure, FigureCanvasAgg, Axes, Axes | None]:
    """Create a publication or TUI `Figure`, Agg canvas, score `Axes`, and optional lanes `Axes`."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    prof = _WIDE_LAYOUT if wide_layout else _STANDARD_LAYOUT
    pal = chart_palette(meta.dark_theme)
    if timeline is None or not timeline.has_lanes:
        fig_h_single = prof.fig_h_single
        if wide_layout and viewport_aspect is not None and viewport_aspect > 0:
            fig_w_single = round(min(18.5, max(10.5, fig_h_single * viewport_aspect)), 2)
        else:
            fig_w_single = prof.fig_w_single
        figure = Figure(
            figsize=(fig_w_single, fig_h_single),
            dpi=dpi,
            facecolor=pal.canvas_bg,
        )
        canvas = FigureCanvasAgg(figure)
        figure.subplots_adjust(
            left=prof.left_single,
            right=prof.right_single,
            bottom=0.125 if wide_layout else 0.145,
            top=0.885 if wide_layout else 0.865,
        )
        axis = figure.add_subplot(figure.add_gridspec(1, 1)[0])
        axis.set_facecolor(pal.canvas_bg)
        _apply_editorial_title(axis, meta, fallback_title, pal=pal, max_units=prof.title_max_single)
        return figure, canvas, axis, None

    _, _, y_bottom = _compute_lane_row_positions(timeline)
    est_fig_w = (
        round(min(20.5, max(prof.fig_w_dual, 4.5 * (viewport_aspect or 3.05))), 2)
        if wide_layout
        else prof.fig_w_dual
    )
    est_axis_w_pt = est_fig_w * (prof.right_dual - prof.left_dual) * 72.0 * 0.94
    _, y_top = _plan_pause_pill_placements(
        timeline,
        x_left=0.0,
        x_right=max(1.0, timeline.end_seconds),
        divisor=1.0,
        axis_w_pt=est_axis_w_pt,
        is_wide=wide_layout,
        is_zh=meta.is_zh,
    )
    _, legend_labels = _build_lane_legend_entries(timeline, pal, is_zh=meta.is_zh)
    legend_rows = (
        max(1, math.ceil(len(legend_labels) / prof.legend_max_cols)) if legend_labels else 0
    )
    row_extra = 0.16 if wide_layout else 0.21
    gap_in = prof.gap_base_in + row_extra * max(0, legend_rows - 1)
    lanes_in = max(0.80, prof.lane_pitch_in * (y_bottom - y_top))
    fig_h = prof.top_in + prof.score_in + gap_in + lanes_in + prof.bot_in
    mean_panel_in = 0.5 * (prof.score_in + lanes_in)
    if wide_layout:
        if viewport_aspect is not None and viewport_aspect > 0:
            fig_w_dual = round(min(21.5, max(11.6, fig_h * viewport_aspect)), 2)
        else:
            fig_w_dual = round(min(20.5, max(prof.fig_w_dual, fig_h * 3.05)), 2)
    else:
        fig_w_dual = prof.fig_w_dual

    figure = Figure(figsize=(fig_w_dual, fig_h), dpi=dpi, facecolor=pal.canvas_bg)
    canvas = FigureCanvasAgg(figure)
    figure.subplots_adjust(
        left=prof.left_dual,
        right=prof.right_dual,
        bottom=prof.bot_in / fig_h,
        top=1.0 - (prof.top_in / fig_h),
        hspace=gap_in / max(0.5, mean_panel_in),
    )
    gs = figure.add_gridspec(2, 1, height_ratios=[prof.score_in, lanes_in])
    axis = figure.add_subplot(gs[0])
    axis.set_facecolor(pal.canvas_bg)
    lanes_axis = figure.add_subplot(gs[1])
    lanes_axis.set_facecolor(pal.canvas_bg)
    _apply_editorial_title(axis, meta, fallback_title, pal=pal, max_units=prof.title_max_dual)
    return figure, canvas, axis, lanes_axis


def _apply_editorial_title(
    score_axis: Axes,
    meta: ChartSessionMeta,
    fallback_title: str,
    *,
    pal: ChartPalette,
    max_units: float,
) -> None:
    """Attach a left-aligned editorial title anchored natively to `score_axis`."""
    if meta.metric:
        metric_txt = localize_metric_identifier(meta.metric, is_zh=meta.is_zh)
        cond_txt = (
            humanize_identifier(meta.condition)
            if meta.condition and meta.condition.lower() != "default"
            else ""
        )
        main_title = (
            f"{metric_txt}（{cond_txt}）"
            if (cond_txt and meta.is_zh)
            else (f"{metric_txt} ({cond_txt})" if cond_txt else metric_txt)
        )
    else:
        main_title = fallback_title
    if visual_text_units(main_title) > max_units:
        main_title = clip_by_visual_units(main_title, max_units)
    score_axis.set_title(
        main_title,
        loc="left",
        pad=23.0 if max_units < 40.0 else 11.0,
        fontsize=12.8,
        fontweight=FONT_SEMIBOLD,
        color=pal.ink_dark,
    )


def fit_chart_gutters(
    canvas: FigureCanvasAgg,
    score_axis: Axes,
    lanes_axis: Axes | None,
) -> RendererBase:
    """Adjust `subplots_adjust(left, right)` natively and align right-gutter USD spend columns."""
    canvas.draw()
    renderer = canvas.get_renderer()
    figure = score_axis.figure
    fig_w = float(figure.bbox.width)
    if fig_w <= 0.0:
        return renderer
    is_wide = (fig_w / max(1.0, float(figure.dpi))) >= 10.4

    ax_x0 = float(score_axis.bbox.x0)
    leftmost_px = ax_x0
    if score_axis.yaxis.label.get_text():
        leftmost_px = min(leftmost_px, float(score_axis.yaxis.label.get_window_extent(renderer).x0))
    for tick_lbl in score_axis.get_yticklabels():
        if tick_lbl.get_visible() and tick_lbl.get_text().strip():
            leftmost_px = min(leftmost_px, float(tick_lbl.get_window_extent(renderer).x0))
    x_tick_source = lanes_axis if lanes_axis is not None else score_axis
    for x_lbl in x_tick_source.get_xticklabels():
        if x_lbl.get_visible() and x_lbl.get_text().strip():
            leftmost_px = min(leftmost_px, float(x_lbl.get_window_extent(renderer).x0))
    if lanes_axis is not None:
        for txt in lanes_axis.texts:
            gid = txt.get_gid() or ""
            if txt.get_horizontalalignment() == "right" and not gid.startswith(
                "forersi-lane-cost-"
            ):
                leftmost_px = min(leftmost_px, float(txt.get_window_extent(renderer).x0))

    cur_left = float(figure.subplotpars.left)
    cur_right = float(figure.subplotpars.right)
    cur_bottom = float(figure.subplotpars.bottom)
    fig_h = float(figure.bbox.height)
    new_left = cur_left
    min_pad_px = fig_w * (0.008 if is_wide else 0.017)
    max_left = 0.215 if lanes_axis is not None else 0.185
    if is_wide:
        left_extent_px = max(0.0, ax_x0 - leftmost_px)
        desired_left = (left_extent_px + min_pad_px) / fig_w
        new_left = min(max_left, max(0.032, desired_left))
    elif leftmost_px < min_pad_px:
        new_left = min(max_left, cur_left + (min_pad_px - leftmost_px) / fig_w)

    act_texts = [
        *(
            [
                txt
                for txt in lanes_axis.texts
                if (txt.get_gid() or "").startswith("forersi-lane-act-")
            ]
            if lanes_axis is not None
            else []
        ),
        *[
            txt
            for txt in score_axis.texts
            if (txt.get_gid() or "").startswith("forersi-score-rail-lbl-")
        ],
    ]
    cost_texts = [
        *(
            [
                txt
                for txt in lanes_axis.texts
                if (txt.get_gid() or "").startswith("forersi-lane-cost-")
            ]
            if lanes_axis is not None
            else []
        ),
        *[
            txt
            for txt in score_axis.texts
            if (txt.get_gid() or "").startswith("forersi-score-rail-val-")
        ],
    ]
    pt_to_px = float(figure.dpi) / 72.0
    col_gap_px = ((7.0 if is_wide else 11.0) * pt_to_px) if cost_texts else 0.0
    max_act_w = 0.0
    max_cost_w = 0.0
    new_right = cur_right
    right_axis_x1 = float((lanes_axis if lanes_axis is not None else score_axis).bbox.x1)
    max_xtick_protrusion = 0.0
    for x_lbl in x_tick_source.get_xticklabels():
        if x_lbl.get_visible() and x_lbl.get_text().strip():
            max_xtick_protrusion = max(
                max_xtick_protrusion,
                float(x_lbl.get_window_extent(renderer).x1) - right_axis_x1,
            )
    right_pad_px = fig_w * (0.008 if is_wide else 0.016)
    if lanes_axis is not None and act_texts:
        ax_x1 = float(lanes_axis.bbox.x1)
        max_act_w = max(
            max(0.0, float(txt.get_window_extent(renderer).x1) - ax_x1) for txt in act_texts
        )
        max_cost_w = (
            max(float(txt.get_window_extent(renderer).width) for txt in cost_texts)
            if cost_texts
            else 0.0
        )
        needed_right_px = (
            max(max_act_w + col_gap_px + max_cost_w, max_xtick_protrusion) + right_pad_px
        )
        if is_wide:
            new_right = min(0.982, max(new_left + 0.50, 1.0 - needed_right_px / fig_w))
        elif ax_x1 + needed_right_px > fig_w:
            new_right = max(new_left + 0.50, 1.0 - needed_right_px / fig_w)
    elif is_wide:
        new_right = min(
            0.988, max(new_left + 0.55, 1.0 - (max_xtick_protrusion + right_pad_px) / fig_w)
        )

    new_bottom = cur_bottom
    if fig_h > 0.0:
        lowest_py = float(x_tick_source.bbox.y0)
        if x_tick_source.xaxis.label.get_text().strip():
            lowest_py = min(
                lowest_py, float(x_tick_source.xaxis.label.get_window_extent(renderer).y0)
            )
        for x_lbl in x_tick_source.get_xticklabels():
            if x_lbl.get_visible() and x_lbl.get_text().strip():
                lowest_py = min(lowest_py, float(x_lbl.get_window_extent(renderer).y0))
        min_bot_pad_px = max(4.0, 5.5 * pt_to_px)
        if lowest_py < min_bot_pad_px:
            new_bottom = min(0.24, cur_bottom + (min_bot_pad_px - lowest_py) / fig_h)

    if (
        abs(new_left - cur_left) > 1e-4
        or abs(new_right - cur_right) > 1e-4
        or abs(new_bottom - cur_bottom) > 1e-4
    ):
        figure.subplots_adjust(left=new_left, right=new_right, bottom=new_bottom)
        canvas.draw()
        renderer = canvas.get_renderer()
        if lanes_axis is not None and act_texts:
            ax_x1 = float(lanes_axis.bbox.x1)
            max_act_w = max(
                max(0.0, float(txt.get_window_extent(renderer).x1) - ax_x1) for txt in act_texts
            )

    if lanes_axis is not None and cost_texts:
        lanes_w = max(1.0, float(lanes_axis.bbox.width))
        cost_x_axes = 1.0 + (max_act_w + col_gap_px + max_cost_w) / lanes_w
        for ctxt in cost_texts:
            _, cy = ctxt.get_position()
            ctxt.set_position((cost_x_axes, cy))
        canvas.draw()
        renderer = canvas.get_renderer()
    return renderer


def render_activity_lanes_panel(
    lanes_axis: Axes,
    score_axis: Axes,
    timeline: SessionActivityTimeline,
    *,
    divisor: float,
    x_left: float,
    x_right: float,
    x_label: str,
    is_zh: bool,
) -> None:
    """Render lane rails, section headers, wrapped legend, member bars, `#ID` tags, and pause seams."""
    import matplotlib.patheffects as pe
    from matplotlib import colors as mcolors
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.patches import FancyBboxPatch

    pal = axis_chart_palette(lanes_axis)
    fig = lanes_axis.figure
    fig_w_in = float(fig.bbox.width) / max(1.0, float(fig.dpi))
    is_wide = fig_w_in >= 10.4
    text_halo = [pe.withStroke(linewidth=2.6, foreground=pal.canvas_bg)]
    row_ys, headers, y_bottom = _compute_lane_row_positions(timeline)
    axis_frac_w = max(0.35, float(fig.subplotpars.right) - float(fig.subplotpars.left))
    axis_w_pt = fig_w_in * axis_frac_w * 72.0 * 0.94
    placed_pauses, y_top = _plan_pause_pill_placements(
        timeline,
        x_left=x_left,
        x_right=x_right,
        divisor=divisor,
        axis_w_pt=axis_w_pt,
        is_wide=is_wide,
        is_zh=is_zh,
    )
    lanes_axis.set_xlim(x_left, x_right)
    lanes_axis.set_ylim(y_bottom, y_top)

    score_ticks = [
        float(t)
        for t in score_axis.get_xticks()
        if (x_left - 1e-9) <= float(t) <= (x_right + 1e-9) and float(t) >= -1e-9
    ]
    lanes_axis.set_xticks(score_ticks)
    score_axis.grid(which="major", axis="x", color=pal.grid, lw=0.80, linestyle="-", zorder=0.4)
    lanes_axis.grid(which="major", axis="x", color=pal.grid, lw=0.80, linestyle="-", zorder=0.4)
    score_axis.tick_params(axis="x", labelbottom=False, length=0)
    score_axis.spines["bottom"].set_color(pal.divider_spine)
    score_axis.spines["bottom"].set_linewidth(0.85)

    for side in ("top", "right", "left"):
        lanes_axis.spines[side].set_visible(False)
    lanes_axis.spines["bottom"].set_visible(True)
    lanes_axis.spines["bottom"].set_color(pal.spine)
    lanes_axis.spines["bottom"].set_linewidth(1.05)
    lanes_axis.set_yticks([])
    lanes_axis.tick_params(
        axis="x",
        which="major",
        direction="out",
        length=3.2,
        width=0.95,
        color=pal.spine,
        labelsize=9.2,
        labelcolor=pal.ink_body,
        pad=3.5 if is_wide else 4.5,
    )
    lanes_axis.set_xlabel(
        x_label,
        fontsize=10.0,
        fontweight=600,
        color=pal.ink_slate,
        labelpad=5.5 if is_wide else 7.0,
    )

    rail_x0 = max(0.0, x_left)
    rail_x1 = max(rail_x0 + 1e-6, min(x_right, timeline.end_seconds / max(1e-9, divisor)))
    rail_w = max(1e-6, rail_x1 - rail_x0)
    x_span = max(1e-6, x_right - x_left)

    for idx, (hdr_y, grp_name) in enumerate(headers):
        is_outer = idx == 0
        if is_outer:
            sec_title = (
                f"外层工作流（{timeline.outer_label}）"
                if is_zh
                else f"Outer workflow ({timeline.outer_label})"
            )
        else:
            sec_title = f"内层任务（{grp_name}）" if is_zh else f"Inner task ({grp_name})"
            lanes_axis.axhline(
                hdr_y + 0.04, color=pal.divider_spine, lw=0.85, linestyle="-", zorder=0.8
            )
        lanes_axis.text(
            0.0,
            hdr_y + (0.14 if is_outer else -0.04),
            sec_title,
            transform=lanes_axis.get_yaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=8.1 if is_wide else 7.3,
            fontweight=600,
            color=pal.ink_secondary,
            path_effects=text_halo,
            zorder=4.5,
        )

    _attach_activity_lane_legend(lanes_axis, timeline, pal=pal, is_zh=is_zh)

    idle_segments: list[list[tuple[float, float]]] = []
    for row_idx, (lane, ry) in enumerate(zip(timeline.lanes, row_ys, strict=True)):
        dot_color = _primary_lane_color(lane, pal)
        if lane.is_configured_idle:
            idle_segments.append([(rail_x0, ry), (rail_x1, ry)])
            lanes_axis.text(
                rail_x0 + rail_w * 0.018,
                ry,
                "已配置，全程未运行" if is_zh else "Configured, never ran",
                ha="left",
                va="center",
                fontsize=7.2,
                color=pal.ink_faint,
                style="italic",
                bbox={
                    "boxstyle": "square,pad=0.18",
                    "facecolor": pal.canvas_bg,
                    "edgecolor": "none",
                },
                zorder=2.2,
            )
        else:
            lanes_axis.add_patch(
                FancyBboxPatch(
                    (rail_x0, ry - 0.275),
                    rail_w,
                    0.55,
                    boxstyle="round,pad=0,rounding_size=0.0",
                    facecolor=pal.rail_bg if (row_idx % 2 == 0) else pal.rail_alt_bg,
                    edgecolor="none",
                    zorder=0.9,
                )
            )

        lanes_axis.scatter(
            [-0.008 if is_wide else -0.011],
            [ry],
            s=20 if not lane.is_configured_idle else 15,
            facecolor="none" if lane.is_configured_idle else dot_color,
            edgecolor=pal.divider_spine if lane.is_configured_idle else dot_color,
            linewidth=1.1,
            transform=lanes_axis.get_yaxis_transform(),
            clip_on=False,
            zorder=3.5,
        )
        display_label = (
            ("自动评测" if is_zh else "0-token eval")
            if lane.label == AUTO_EVAL_AGENT_NAME
            else lane.label
        )
        lanes_axis.text(
            -0.014 if is_wide else -0.021,
            ry,
            display_label,
            transform=lanes_axis.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=9.1 if is_wide else 8.25,
            fontweight=500 if not lane.is_configured_idle else 400,
            color=pal.ink_faint if lane.is_configured_idle else pal.ink_slate,
            clip_on=False,
            zorder=3.5,
        )

        activity_txt, cost_txt = _format_lane_right_columns(lane, is_zh=is_zh)
        summary_color = (
            pal.intervention_text
            if lane.intervention_count > 0
            else (pal.ink_faint if lane.is_configured_idle else pal.ink_secondary)
        )
        rail_fs = 8.35 if is_wide else 7.55
        act_artist = lanes_axis.text(
            1.004 if is_wide else 1.012,
            ry,
            activity_txt,
            transform=lanes_axis.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=rail_fs,
            fontweight=500 if lane.intervention_count > 0 else 400,
            color=summary_color,
            clip_on=False,
            zorder=3.5,
        )
        act_artist.set_gid(f"forersi-lane-act-{row_idx}")
        if cost_txt:
            cost_artist = lanes_axis.text(
                1.245,
                ry,
                cost_txt,
                transform=lanes_axis.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=rail_fs,
                fontweight=500 if not lane.is_configured_idle else 400,
                color=pal.ink_faint if lane.is_configured_idle else pal.ink_body,
                clip_on=False,
                zorder=3.5,
            )
            cost_artist.set_gid(f"forersi-lane-cost-{row_idx}")

    if idle_segments:
        lanes_axis.add_collection(
            LineCollection(
                idle_segments,
                colors=pal.divider_spine,
                linewidths=1.15,
                linestyles=(0, (3.5, 2.8)),
                zorder=1.2,
            )
        )

    min_pulse_w = x_span * 0.0038
    min_label_w = x_span * 0.033
    fg_pad = x_span * 0.005
    bg_polys: list[list[tuple[float, float]]] = []
    bg_facecolors: list[tuple[float, float, float, float]] = []
    bg_edgecolors: list[tuple[float, float, float, float]] = []
    fg_polys: list[list[tuple[float, float]]] = []
    fg_facecolors: list[tuple[float, float, float, float]] = []
    divider_lines: list[list[tuple[float, float]]] = []
    inline_labels: list[tuple[float, float, str, str, bool]] = []

    for lane, ry in zip(timeline.lanes, row_ys, strict=True):
        if not lane.spans:
            continue
        best_label_span_idx = _select_widest_node_run_indices(lane.spans)
        placed_label_ranges: list[tuple[float, float]] = []
        fg_intervals: list[tuple[float, float]] = []
        deferred_bg_labels: list[tuple[float, float, str]] = []
        prev_fg_end_x: float | None = None
        prev_fg_node: str | None = None

        for s_idx, sp in enumerate(lane.spans):
            raw_x0 = sp.start_seconds / max(1e-9, divisor)
            raw_x1 = sp.end_seconds / max(1e-9, divisor)
            if raw_x1 - raw_x0 < min_pulse_w:
                mid = 0.5 * (raw_x0 + raw_x1)
                x0 = max(0.0, mid - 0.5 * min_pulse_w)
                x1 = min(x_right, x0 + min_pulse_w)
            else:
                x0, x1 = raw_x0, raw_x1
            if sp.is_background_compute:
                half_h = 0.25
                bg_polys.append(
                    [(x0, ry - half_h), (x1, ry - half_h), (x1, ry + half_h), (x0, ry + half_h)]
                )
                bg_facecolors.append(
                    mcolors.to_rgba(_COLOR_MEASURING_BG, 0.24 if pal.is_dark else 0.20)
                )
                bg_edgecolors.append(
                    mcolors.to_rgba(_COLOR_MEASURING_FG, 0.55 if pal.is_dark else 0.42)
                )
                if s_idx in best_label_span_idx and sp.node_id is not None:
                    deferred_bg_labels.append((x0, x1, f"#{sp.node_id}"))
                continue

            fg_intervals.append((x0 - fg_pad, x1 + fg_pad))
            half_h = 0.32 if sp.is_intervention else 0.27
            hex_c, alpha = _resolve_span_color_and_alpha(sp, pal)
            fg_polys.append(
                [(x0, ry - half_h), (x1, ry - half_h), (x1, ry + half_h), (x0, ry + half_h)]
            )
            fg_facecolors.append(mcolors.to_rgba(hex_c, alpha))

            if (
                prev_fg_end_x is not None
                and abs(x0 - prev_fg_end_x) <= x_span * 0.004
                and (sp.node_id != prev_fg_node or sp.kind in ("oversight", "reviewing"))
            ):
                divider_lines.append([(x0, ry - half_h - 0.02), (x0, ry + half_h + 0.02)])
            prev_fg_end_x = x1
            prev_fg_node = sp.node_id

            if s_idx in best_label_span_idx and sp.node_id is not None:
                _try_queue_inline_label(
                    inline_labels,
                    placed_label_ranges,
                    x0=x0,
                    x1=x1,
                    ry=ry,
                    text=f"#{sp.node_id}",
                    color="#ffffff",
                    has_pill=False,
                    min_w=min_label_w,
                    x_span=x_span,
                )

        for bg_x0, bg_x1, bg_text in deferred_bg_labels:
            u0, u1 = _widest_unobstructed_window(bg_x0, bg_x1, fg_intervals)
            _try_queue_inline_label(
                inline_labels,
                placed_label_ranges,
                x0=u0,
                x1=u1,
                ry=ry,
                text=bg_text,
                color=pal.lease_pill_text,
                has_pill=True,
                min_w=min_label_w * 1.15,
                x_span=x_span,
            )

    if bg_polys:
        bg_coll = PolyCollection(
            bg_polys,
            facecolors=bg_facecolors,
            edgecolors=bg_edgecolors,
            linewidths=0.65,
            zorder=2.1,
        )
        bg_coll.set_gid("forersi-activity-leases")
        lanes_axis.add_collection(bg_coll)
    if fg_polys:
        fg_coll = PolyCollection(
            fg_polys,
            facecolors=fg_facecolors,
            edgecolors="none",
            linewidths=0.0,
            zorder=3.0,
        )
        fg_coll.set_gid("forersi-activity-bars")
        lanes_axis.add_collection(fg_coll)
    if divider_lines:
        lanes_axis.add_collection(
            LineCollection(divider_lines, colors=pal.canvas_bg, linewidths=1.05, zorder=3.4)
        )
    for lx, ly, ltxt, lcol, has_pill in inline_labels:
        txt_artist = lanes_axis.text(
            lx,
            ly,
            ltxt,
            ha="center",
            va="center",
            fontsize=7.7 if is_wide else 7.0,
            fontweight=600,
            color=lcol,
            bbox=(
                {
                    "boxstyle": "round,pad=0.11",
                    "facecolor": pal.lease_pill_bg,
                    "edgecolor": "none",
                    "alpha": 0.92,
                }
                if has_pill
                else None
            ),
            zorder=4.1 if has_pill else 3.8,
        )
        txt_artist.set_clip_on(True)

    for pill in placed_pauses:
        score_axis.axvline(
            pill.seam_x,
            color=pal.ink_faint,
            lw=0.85,
            linestyle=(0, (3, 3)),
            alpha=0.45,
            zorder=1.4,
        )
        lanes_axis.axvline(
            pill.seam_x,
            color=pal.spine,
            lw=0.95,
            linestyle=(0, (3, 3)),
            alpha=0.65,
            zorder=2.3,
        )
        lanes_axis.text(
            pill.pill_x,
            pill.pill_y,
            pill.label,
            ha="center",
            va="top",
            fontsize=7.5 if is_wide else 6.9,
            fontweight=500,
            color=pal.ink_muted,
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": pal.pause_pill_bg,
                "edgecolor": pal.divider_spine,
                "linewidth": 0.6,
            },
            zorder=4.8,
        )


def draw_frontier_drop_guides(
    score_axis: Axes,
    lanes_axis: Axes,
    jump_points: Sequence[tuple[float, float]],
) -> None:
    """Draw subtle vertical guide lines connecting score breakthroughs down into activity lanes."""
    if not jump_points:
        return
    pal = axis_chart_palette(score_axis)
    y_bot_score = float(score_axis.get_ylim()[0])
    for jx, jy in jump_points[:6]:
        score_axis.plot(
            [jx, jx],
            [y_bot_score, jy],
            color=pal.curve_blue,
            lw=0.85,
            linestyle=(0, (2.5, 2.5)),
            alpha=0.24,
            zorder=1.5,
        )
        lanes_axis.axvline(
            jx,
            color=pal.curve_blue,
            lw=0.85,
            linestyle=(0, (2.5, 2.5)),
            alpha=0.19,
            zorder=1.3,
        )


@dataclass(frozen=True, slots=True)
class _PlacedPausePill:
    """Resolved non-overlapping `(seam_x, pill_x, pill_y, label)` placement for one pause seam."""

    seam_x: float
    pill_x: float
    pill_y: float
    label: str


def _plan_pause_pill_placements(
    timeline: SessionActivityTimeline,
    *,
    x_left: float,
    x_right: float,
    divisor: float,
    axis_w_pt: float,
    is_wide: bool,
    is_zh: bool,
) -> tuple[tuple[_PlacedPausePill, ...], float]:
    """Stagger horizontally colliding pause pills onto disjoint vertical rows and return `y_top`."""
    if not timeline.pause_seams:
        return (), (-0.96 if timeline.is_two_layer else -0.56)

    x_span = max(1e-6, x_right - x_left)
    safe_axis_w_pt = max(120.0, axis_w_pt)
    fontsize = 7.5 if is_wide else 6.9
    prof = _WIDE_LAYOUT if is_wide else _STANDARD_LAYOUT
    pill_row_pitch = round((fontsize * 1.85) / (prof.lane_pitch_in * 72.0), 3)
    gap_x = (6.0 / safe_axis_w_pt) * x_span

    visible_seams = sorted(
        (
            (seam.active_seconds / max(1e-9, divisor), seam)
            for seam in timeline.pause_seams
            if (x_left + x_span * 0.02)
            <= (seam.active_seconds / max(1e-9, divisor))
            <= (x_right - x_span * 0.02)
        ),
        key=lambda item: item[0],
    )
    if not visible_seams:
        return (), (-0.96 if timeline.is_two_layer else -0.56)

    tier_intervals: list[list[tuple[float, float]]] = []
    assigned: list[tuple[float, float, int, str]] = []
    for sx, seam in visible_seams:
        label = (
            f"暂停 {_format_human_duration(seam.wall_pause_seconds, is_zh=True)}"
            if is_zh
            else f"Paused {_format_human_duration(seam.wall_pause_seconds, is_zh=False)}"
        )
        pill_w_pt = visual_text_units(label) * fontsize * 1.12 + 12.0
        half_w_x = 0.5 * (pill_w_pt / safe_axis_w_pt) * x_span
        edge_pad = min(0.45 * x_span, max(x_span * 0.012, half_w_x))
        pill_x = max(x_left + edge_pad, min(x_right - edge_pad, sx))
        box_l, box_r = pill_x - half_w_x, pill_x + half_w_x

        chosen_tier: int | None = None
        for tier_idx, intervals in enumerate(tier_intervals):
            if all((box_r + gap_x) <= iv_l or box_l >= (iv_r + gap_x) for iv_l, iv_r in intervals):
                intervals.append((box_l, box_r))
                chosen_tier = tier_idx
                break
        if chosen_tier is None:
            chosen_tier = len(tier_intervals)
            tier_intervals.append([(box_l, box_r)])
        assigned.append((sx, pill_x, chosen_tier, label))

    num_tiers = len(tier_intervals)
    base_floor = -0.90 if timeline.is_two_layer else -0.36
    y_top = round(base_floor - num_tiers * pill_row_pitch - 0.10, 3)
    placed = tuple(
        _PlacedPausePill(
            seam_x=sx,
            pill_x=pill_x,
            pill_y=round(y_top + 0.08 + tier_idx * pill_row_pitch, 3),
            label=label,
        )
        for sx, pill_x, tier_idx, label in assigned
    )
    return placed, y_top


def _compute_lane_row_positions(
    timeline: SessionActivityTimeline,
) -> tuple[list[float], list[tuple[float, str]], float]:
    """Compute top-down Y coordinates `(row_ys, section_headers, y_bottom)` for `timeline.lanes`."""
    row_ys: list[float] = []
    headers: list[tuple[float, str]] = []
    cursor_y = 0.0
    prev_group: str | None = None
    for idx, lane in enumerate(timeline.lanes):
        if timeline.is_two_layer and lane.group_label != prev_group:
            if idx > 0:
                cursor_y += 0.62
            headers.append((cursor_y - 0.50, lane.group_label))
            prev_group = lane.group_label
        row_ys.append(cursor_y)
        cursor_y += 1.0
    return row_ys, headers, max(1.0, cursor_y - 0.35)


def _widest_unobstructed_window(
    x0: float,
    x1: float,
    blocked: Sequence[tuple[float, float]],
) -> tuple[float, float]:
    """Return the widest sub-interval of `[x0, x1]` disjoint from foreground `blocked` bars."""
    free: list[tuple[float, float]] = [(x0, x1)]
    for b0, b1 in blocked:
        if b1 <= x0 or b0 >= x1:
            continue
        next_free: list[tuple[float, float]] = []
        for f0, f1 in free:
            if b1 <= f0 or b0 >= f1:
                next_free.append((f0, f1))
            else:
                if b0 > f0:
                    next_free.append((f0, b0))
                if b1 < f1:
                    next_free.append((b1, f1))
        free = next_free
        if not free:
            return (x0, x0)
    return max(free, key=lambda seg: seg[1] - seg[0])


def _select_widest_node_run_indices(spans: Sequence[ActivitySpan]) -> set[int]:
    """Select the widest span index per contiguous `node_id` stretch so `#ID` prints once."""
    chosen: set[int] = set()
    run_node: str | None = None
    run_best_idx: int | None = None
    run_best_dur = -1.0
    for s_idx, sp in enumerate(spans):
        if sp.is_background_compute and any(
            not other.is_background_compute and other.node_id == sp.node_id for other in spans
        ):
            continue
        dur = sp.end_seconds - sp.start_seconds
        if sp.node_id is not None and sp.node_id == run_node:
            if dur > run_best_dur:
                run_best_dur = dur
                run_best_idx = s_idx
        else:
            if run_best_idx is not None:
                chosen.add(run_best_idx)
            run_node = sp.node_id
            run_best_idx = s_idx if sp.node_id is not None else None
            run_best_dur = dur if sp.node_id is not None else -1.0
    if run_best_idx is not None:
        chosen.add(run_best_idx)
    return chosen


def _try_queue_inline_label(
    inline_labels: list[tuple[float, float, str, str, bool]],
    placed_ranges: list[tuple[float, float]],
    *,
    x0: float,
    x1: float,
    ry: float,
    text: str,
    color: str,
    has_pill: bool,
    min_w: float,
    x_span: float,
) -> None:
    """Queue `#ID` label centered in `[x0, x1]` only when wide enough and disjoint from prior labels."""
    needed_w = max(min_w, x_span * (0.011 * len(text) + 0.012))
    if (x1 - x0) < needed_w:
        return
    cx = 0.5 * (x0 + x1)
    half_box = 0.52 * needed_w
    box_l, box_r = cx - half_box, cx + half_box
    if any(not (box_r <= pl or box_l >= pr) for pl, pr in placed_ranges):
        return
    placed_ranges.append((box_l, box_r))
    inline_labels.append((cx, ry, text, color, has_pill))


def _build_lane_legend_entries(
    timeline: SessionActivityTimeline,
    pal: ChartPalette,
    *,
    is_zh: bool,
) -> tuple[list[Any], list[str]]:
    """Build `(handles, labels)` strictly for the bar types present in `timeline`."""
    from matplotlib import colors as mcolors
    from matplotlib.patches import Patch

    all_spans = [sp for lane in timeline.lanes for sp in lane.spans]
    if not all_spans:
        return [], []
    fg = [sp for sp in all_spans if not sp.is_background_compute]
    intervention_total = max(
        sum(lane.intervention_count for lane in timeline.lanes),
        sum(1 for sp in fg if sp.is_intervention),
    )
    retired_outcomes = ("retired", "rejected")
    settled_outcomes = ("mature", "retired", "rejected")
    solid_specs = (
        (
            any(s.kind == "coordinating" for s in fg),
            pal.coordinating,
            0.88,
            "流程统筹",
            "Coordinator",
        ),
        (
            any(s.kind == "supervising" for s in fg),
            _COLOR_SUPERVISING,
            0.88,
            "外层调度",
            "Supervisor",
        ),
        (
            any(s.kind == "working" and s.node_outcome == "mature" for s in fg),
            _COLOR_WORKING_MATURE,
            0.92,
            "已成熟",
            "Mature",
        ),
        (
            any(s.kind == "working" and s.node_outcome not in settled_outcomes for s in fg),
            _COLOR_WORKING_ACTIVE,
            0.88,
            "在途探索",
            "In progress",
        ),
        (
            any(s.kind == "working" and s.node_outcome in retired_outcomes for s in fg),
            pal.ink_muted,
            0.76,
            "未采纳",
            "Not adopted",
        ),
        (None, "", 0.0, "评测占用", "Eval window"),
        (any(s.kind == "measuring" for s in fg), _COLOR_MEASURING_FG, 0.92, "实验执行", "Eval run"),
        (any(s.kind == "reviewing" for s in fg), _COLOR_REVIEWING, 0.88, "独立审查", "Review"),
        (
            any(s.kind == "oversight" and not s.is_intervention for s in fg),
            _COLOR_OVERSIGHT,
            0.78,
            "定期巡检",
            "Routine check",
        ),
        (
            intervention_total > 0,
            _COLOR_INTERVENTION,
            0.95,
            f"巡检干预 {intervention_total} 次",
            f"{intervention_total} {'intervention' if intervention_total == 1 else 'interventions'}",
        ),
    )
    handles: list[Any] = []
    labels: list[str] = []
    for present, color, alpha, zh, en in solid_specs:
        if present is None:
            if any(s.is_background_compute for s in all_spans):
                handles.append(
                    Patch(
                        facecolor=mcolors.to_rgba(
                            _COLOR_MEASURING_BG, 0.30 if pal.is_dark else 0.26
                        ),
                        edgecolor=mcolors.to_rgba(
                            _COLOR_MEASURING_FG, 0.72 if pal.is_dark else 0.65
                        ),
                        linewidth=0.8,
                    )
                )
                labels.append(zh if is_zh else en)
        elif present:
            handles.append(Patch(facecolor=color, edgecolor="none", alpha=alpha))
            labels.append(zh if is_zh else en)
    return handles, labels


def _attach_activity_lane_legend(
    lanes_axis: Axes,
    timeline: SessionActivityTimeline,
    *,
    pal: ChartPalette,
    is_zh: bool,
) -> None:
    """Attach a wrapped multi-row color legend right-aligned above `lanes_axis` without left overflow."""
    handles, labels = _build_lane_legend_entries(timeline, pal, is_zh=is_zh)
    if not handles:
        return
    fig = lanes_axis.figure
    is_wide = (float(fig.bbox.width) / max(1.0, float(fig.dpi))) >= 10.4
    max_cols = _WIDE_LAYOUT.legend_max_cols if is_wide else _STANDARD_LAYOUT.legend_max_cols
    n_rows = max(1, math.ceil(len(labels) / max_cols))
    legend = lanes_axis.legend(
        handles,
        labels,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.015),
        ncol=math.ceil(len(labels) / n_rows),
        frameon=False,
        fontsize=8.0 if is_wide else 7.3,
        labelcolor=pal.ink_secondary,
        handlelength=1.05,
        handleheight=0.78,
        handletextpad=0.38,
        columnspacing=0.95,
        labelspacing=0.36,
        borderaxespad=0.0,
    )
    legend.set_zorder(5.5)


def _primary_lane_color(lane: ActivityLane, pal: ChartPalette) -> str:
    """Return the primary semantic swatch color for `lane`'s left-gutter indicator dot."""
    fixed = {
        "measuring": _COLOR_MEASURING_FG,
        "reviewing": _COLOR_REVIEWING,
        "oversight": _COLOR_INTERVENTION if lane.intervention_count > 0 else _COLOR_OVERSIGHT,
        "supervising": _COLOR_SUPERVISING,
        "coordinating": pal.coordinating,
    }
    if lane.kind in fixed:
        return fixed[lane.kind]
    has_mature = any(sp.node_outcome == "mature" for sp in lane.spans)
    has_active = any(sp.node_outcome == "active" for sp in lane.spans)
    return _COLOR_WORKING_MATURE if (has_mature and not has_active) else _COLOR_WORKING_ACTIVE


def _resolve_span_color_and_alpha(span: ActivitySpan, pal: ChartPalette) -> tuple[str, float]:
    """Choose `(hex_color, alpha)` encoding both semantic stage and node settlement outcome."""
    if span.is_intervention:
        return (_COLOR_INTERVENTION, 0.95)
    by_kind = {
        "oversight": (_COLOR_OVERSIGHT, 0.78 if pal.is_dark else 0.72),
        "reviewing": (_COLOR_REVIEWING, 0.88),
        "measuring": (_COLOR_MEASURING_FG, 0.92),
        "supervising": (_COLOR_SUPERVISING, 0.88),
        "coordinating": (pal.coordinating, 0.88 if pal.is_dark else 0.84),
    }
    if span.kind in by_kind:
        return by_kind[span.kind]
    if span.node_outcome == "mature":
        return (_COLOR_WORKING_MATURE, 0.92)
    if span.node_outcome in ("retired", "rejected"):
        return (pal.ink_muted, 0.76 if pal.is_dark else 0.72)
    return (_COLOR_WORKING_ACTIVE, 0.88)


def _format_lane_right_columns(lane: ActivityLane, *, is_zh: bool) -> tuple[str, str]:
    """Format the `(active_time, cost_text)` right-gutter columns shared by every lane kind.

    Oversight lanes report active time like every other lane; their intervention count lives in
    the legend (`巡检干预 9 次`) and the orange bars, so one long `checks, interventions` phrase no
    longer widens the whole right gutter and squeezes the score curve.
    """
    if lane.is_configured_idle:
        return ("未运行" if is_zh else "Never ran", "$0")

    cost = lane.cost_usd
    if not lane.has_cost or cost <= 0:
        cost_str = ""
    elif cost >= 100.0:
        cost_str = f"${cost:.0f}"
    elif cost >= 10.0:
        cost_str = f"${cost:.1f}"
    elif cost >= 0.10:
        cost_str = f"${cost:.2f}"
    else:
        cost_str = f"${cost:.3f}"

    summary = (
        _format_human_duration(lane.active_work_seconds, is_zh=is_zh)
        if lane.active_work_seconds > 0
        else ""
    )
    return (summary, cost_str)


def _format_human_duration(seconds: float, *, is_zh: bool) -> str:
    """Format active work duration in everyday Chinese or English (`5.3 小时` / `5.3 hr`)."""
    sec = max(0.0, float(seconds))
    if sec < 60.0:
        s_int = max(1, round(sec))
        return f"{s_int} 秒" if is_zh else f"{s_int} sec"
    if sec < 3600.0:
        m_int = max(1, round(sec / 60.0))
        return f"{m_int} 分钟" if is_zh else f"{m_int} min"
    hours = sec / 3600.0
    fmt = f"{hours:.0f}" if hours >= 10.0 else f"{hours:.1f}"
    return f"{fmt} 小时" if is_zh else f"{fmt} hr"
