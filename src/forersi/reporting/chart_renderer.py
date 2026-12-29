# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Headless Matplotlib OO renderer for milestone and search-trajectory PNG + animated SVG figures.

Owns Agg canvas construction, editorial axes/legend/reference/gradient/marker drawing, collision-free
callout attachment, guaranteed `figure.clear()` teardown, and unlocked SVG animation enrichment.
Consumes immutable `MilestoneChartModel` and `SearchChartModel` snapshots from `chart_models.py` and
keeps Matplotlib/NumPy imports strictly lazy so importing the module incurs zero C-extension load.
"""

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from .activity_lanes_plot import (
    create_chart_axes,
    draw_frontier_drop_guides,
    fit_chart_gutters,
    render_activity_lanes_panel,
)
from .chart_animation import enrich_animated_svg
from .chart_callouts import (
    place_milestone_callouts,
    place_search_callouts,
    select_milestone_callout_indices,
    select_search_callout_indices,
)
from .chart_layout import (
    FONT_SEMIBOLD,
    VALID_DOT,
    ChartPalette,
    ChartScale,
    ChartSessionMeta,
    ResolvedXAxis,
    axis_chart_palette,
    format_plain_axis_number,
)
from .chart_models import (
    MilestoneChartModel,
    ScoreSummaryRow,
    SearchChartModel,
    SummaryRowTone,
    VisibleReference,
    YAxisPlan,
    build_score_summary_rows,
    format_reference_landmark_label,
)

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.transforms import Bbox

    from .activity_lanes import SessionActivityTimeline

__all__ = [
    "render_milestone_figure",
    "render_search_figure",
]

_PEAK_HALO_RGBA = (56 / 255.0, 189 / 255.0, 248 / 255.0, 0.22)


def render_milestone_figure(
    model: MilestoneChartModel | None,
    *,
    scope_key: str,
    fallback_title: str,
    scale: ChartScale,
    meta: ChartSessionMeta,
    x_axis: ResolvedXAxis = "step",
    animate: bool = True,
    write_svg: bool = True,
    dpi: int = 240,
    wide_layout: bool = False,
    viewport_aspect: float | None = None,
) -> Callable[[], tuple[bytes, bytes]]:
    """Render a milestone curve onto an Agg `Figure`, clear it under lock, and return an encoder.

    Called by `progress_charts._render_chart_pair` inside `_CHART_RENDER_LOCK` and
    `chart_font_context`. Always clears the Matplotlib `Figure` before returning or propagating
    errors so cyclic artist references never leak native memory.
    """
    figure, canvas, axis, lanes_axis = create_chart_axes(
        meta,
        fallback_title,
        dpi=dpi,
        timeline=model.active_timeline if model is not None else None,
        wide_layout=wide_layout,
        viewport_aspect=viewport_aspect,
    )
    try:
        if model is None:
            _draw_empty_notice(
                axis, "暂无有效测量" if meta.is_zh else "No validated measurements yet"
            )
            return _export_static_bundle(figure, canvas, write_svg=write_svg)

        _configure_y_axis(
            axis,
            scale,
            model.y_axis,
            grid_zorder=0.6,
            draw_baseline=scale.baseline_y is not None,
            baseline_zorder=1.6,
        )
        axis.set_xlim(model.x_left, model.x_right)

        curve_points = list(zip(model.xs, model.ys, strict=True))
        annotated_indices = select_milestone_callout_indices(
            _transform_points(axis, curve_points), model.ys, model.stops
        )
        _attach_series_legend(
            axis,
            has_baseline=scale.baseline_y is not None,
            has_best=True,
            best_has_markers=True,
            has_trials=False,
            is_zh=meta.is_zh,
        )

        if model.is_continuous:
            _configure_continuous_x_axis(axis, x_axis)
        else:
            tick_idx = (
                list(range(len(model.stops)))
                if len(model.stops) <= 8
                else sorted(annotated_indices)
            )
            axis.set_xticks([model.xs[i] for i in tick_idx], [str(i) for i in tick_idx])
        _style_clean_axes(axis, x_label=None if lanes_axis is not None else model.x_label)

        peak_stop = model.stops[model.peak_index]
        renderer, ref_line_ys, ref_boxes = _attach_lanes_and_backdrop(
            canvas,
            axis,
            lanes_axis,
            active_timeline=model.active_timeline,
            time_divisor=model.time_divisor,
            x_left=model.x_left,
            x_right=model.x_right,
            x_label=model.x_label,
            visible_refs=model.y_axis.visible_refs,
            scale=scale,
            curve_points=curve_points,
            is_zh=meta.is_zh,
            drop_guide_points=[
                (model.xs[i], model.ys[i]) for i in sorted(annotated_indices) if i > 0
            ],
            summary_spec=(
                (peak_stop.raw_value, peak_stop.exploration_id, model.valid_count)
                if wide_layout
                else None
            ),
        )

        if len(model.xs) >= 2:
            fill_floor = scale.baseline_y if scale.baseline_y is not None else model.ys[0]
            fill_xs = [*model.xs, model.tail_end[0]] if model.tail_end is not None else model.xs
            fill_ys = [*model.ys, model.tail_end[1]] if model.tail_end is not None else model.ys
            _draw_gradient_area(
                axis,
                fill_xs,
                fill_ys,
                fill_floor=fill_floor,
                direction=scale.plot_direction,
                step_post=False,
            )

        _draw_frontier_curve(axis, model.xs, model.ys, step_post=False, zorder_base=3.8)
        if model.tail_end is not None:
            pal = axis_chart_palette(axis)
            (tail_line,) = axis.plot(
                [model.xs[-1], model.tail_end[0]],
                [model.ys[-1], model.tail_end[1]],
                color=pal.curve_blue,
                lw=1.55,
                linestyle=(0, (4, 3)),
                alpha=0.48,
                zorder=3.7,
            )
            tail_line.set_gid("forersi-frontier-tail")

        _draw_frontier_nodes_and_peak(
            axis,
            model.xs,
            model.ys,
            annotated_indices=annotated_indices,
            peak_index=model.peak_index,
            minor_size=28,
            zorder_base=5.0,
        )
        place_milestone_callouts(
            axis,
            renderer,
            model.xs,
            model.ys,
            model.stops,
            scale,
            tail_end=model.tail_end,
            reserved_boxes=ref_boxes,
            extra_reference_ys=ref_line_ys,
            annotated_indices=annotated_indices,
        )
        callout_delays = _tag_callout_artists(axis, x_min=model.xs[0], x_max=model.xs[-1])
        return _finalize_kinetic_bundle(
            figure,
            canvas,
            axis,
            scope_key=scope_key,
            peak_data_pt=(model.xs[model.peak_index], model.ys[model.peak_index]),
            callout_delays=callout_delays,
            animate=animate,
            write_svg=write_svg,
        )
    except BaseException:
        figure.clear()
        raise


def render_search_figure(
    model: SearchChartModel | None,
    *,
    scope_key: str,
    fallback_title: str,
    has_baseline: bool,
    scale: ChartScale,
    meta: ChartSessionMeta,
    x_axis: ResolvedXAxis = "step",
    animate: bool = True,
    write_svg: bool = True,
    dpi: int = 240,
    wide_layout: bool = False,
    viewport_aspect: float | None = None,
) -> Callable[[], tuple[bytes, bytes]]:
    """Render a candidate search trajectory onto an Agg `Figure`, clear it, and return an encoder.

    Called by `progress_charts._render_chart_pair` inside `_CHART_RENDER_LOCK` and
    `chart_font_context`. Always clears the Matplotlib `Figure` before returning or propagating
    errors so cyclic artist references never leak native memory.
    """
    from matplotlib.ticker import MaxNLocator

    figure, canvas, axis, lanes_axis = create_chart_axes(
        meta,
        fallback_title,
        dpi=dpi,
        timeline=model.active_timeline if model is not None else None,
        wide_layout=wide_layout,
        viewport_aspect=viewport_aspect,
    )
    try:
        if model is None:
            _draw_empty_notice(axis, "暂无测量数据" if meta.is_zh else "No numeric measurements yet")
            return _export_static_bundle(figure, canvas, write_svg=write_svg)

        show_baseline = has_baseline and scale.baseline_y is not None
        _configure_y_axis(
            axis,
            scale,
            model.y_axis,
            grid_zorder=0.5,
            draw_baseline=show_baseline,
            baseline_zorder=2.0,
        )
        axis.set_xlim(model.x_left, model.x_right)

        if model.is_continuous:
            _configure_continuous_x_axis(axis, x_axis)
        else:
            axis.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        _style_clean_axes(axis, x_label=None if lanes_axis is not None else model.x_label)

        _attach_series_legend(
            axis,
            has_baseline=show_baseline,
            has_best=len(model.step_xs) >= 2,
            best_has_markers=False,
            has_trials=bool(model.trial_points),
            is_zh=meta.is_zh,
        )

        renderer, ref_line_ys, ref_boxes = _attach_lanes_and_backdrop(
            canvas,
            axis,
            lanes_axis,
            active_timeline=model.active_timeline,
            time_divisor=model.time_divisor,
            x_left=model.x_left,
            x_right=model.x_right,
            x_label=model.x_label,
            visible_refs=model.y_axis.visible_refs,
            scale=scale,
            curve_points=list(zip(model.step_xs, model.step_ys, strict=True)),
            is_zh=meta.is_zh,
            summary_spec=(
                (model.best_step.raw_value, model.best_step.exploration_id, model.valid_count)
                if wide_layout and model.best_step is not None
                else None
            ),
        )

        if len(model.step_xs) >= 2:
            if scale.baseline_y is not None:
                _draw_gradient_area(
                    axis,
                    model.step_xs,
                    model.step_ys,
                    fill_floor=scale.baseline_y,
                    direction=scale.plot_direction,
                    step_post=True,
                )
            _draw_frontier_curve(axis, model.step_xs, model.step_ys, step_post=True, zorder_base=4.2)

        pal = axis_chart_palette(axis)
        if model.trial_points:
            sc_trials = axis.scatter(
                [pt[0] for pt in model.trial_points],
                [pt[1] for pt in model.trial_points],
                s=24,
                facecolor=VALID_DOT,
                alpha=0.46,
                edgecolors="none",
                zorder=3.1,
            )
            sc_trials.set_gid("forersi-trial-scatter")

        peak_data_pt: tuple[float, float] | None = None
        if model.base_step is not None:
            has_jumps = bool(model.jump_steps)
            sc_base = axis.scatter(
                [model.base_step.x],
                [model.base_step.y],
                s=44 if not has_jumps else 40,
                facecolor=pal.canvas_bg,
                edgecolor=pal.curve_blue,
                linewidth=1.65 if not has_jumps else 1.55,
                zorder=5.4,
            )
            sc_base.set_gid("forersi-nodes-base")
            if not has_jumps:
                peak_data_pt = (float(model.base_step.x), float(model.base_step.y))
                _draw_flat_baseline_badge(
                    axis,
                    x=float(model.base_step.x),
                    y=float(model.base_step.y),
                    raw_value=model.base_step.raw_value,
                    scale=scale,
                    is_zh=meta.is_zh,
                )

        if model.jump_steps and model.peak_jump_index is not None:
            peak_jump = model.jump_steps[model.peak_jump_index]
            peak_data_pt = (float(peak_jump.x), float(peak_jump.y))
            jump_pixels = _transform_points(axis, [(s.x, s.y) for s in model.jump_steps])
            chosen_jump_idx = select_search_callout_indices(
                jump_pixels, model.jump_steps, baseline_y=scale.baseline_y
            )
            if lanes_axis is not None:
                draw_frontier_drop_guides(
                    axis,
                    lanes_axis,
                    [(model.jump_steps[i].x, model.jump_steps[i].y) for i in sorted(chosen_jump_idx)],
                )
            _draw_frontier_nodes_and_peak(
                axis,
                [s.x for s in model.jump_steps],
                [s.y for s in model.jump_steps],
                annotated_indices=chosen_jump_idx,
                peak_index=model.peak_jump_index,
                minor_size=26,
                zorder_base=5.5,
            )
            place_search_callouts(
                axis,
                renderer,
                model.jump_steps,
                model.step_xs,
                model.step_ys,
                scale,
                baseline_y=scale.baseline_y,
                reserved_boxes=ref_boxes,
                extra_reference_ys=ref_line_ys,
                extra_point_pixels=_transform_points(axis, model.trial_points),
                annotated_indices=chosen_jump_idx,
            )

        x_lo, x_hi = model.callout_x_range
        callout_delays = _tag_callout_artists(axis, x_min=x_lo, x_max=x_hi)
        return _finalize_kinetic_bundle(
            figure,
            canvas,
            axis,
            scope_key=scope_key,
            peak_data_pt=peak_data_pt,
            callout_delays=callout_delays,
            animate=animate,
            write_svg=write_svg,
        )
    except BaseException:
        figure.clear()
        raise


# ---------------------------------------------------------------------------
# Internal Matplotlib axis, backdrop, curve, marker, and PNG/SVG export helpers
# ---------------------------------------------------------------------------


def _transform_points(axis: Axes, points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Transform `(x, y)` data coordinates into display-pixel `(px, py)` tuples on `axis`."""
    return [(float(px), float(py)) for px, py in (axis.transData.transform(pt) for pt in points)]


def _configure_y_axis(
    axis: Axes,
    scale: ChartScale,
    y_axis: YAxisPlan,
    *,
    grid_zorder: float,
    draw_baseline: bool,
    baseline_zorder: float,
) -> None:
    """Apply `y_axis` limits, tick formatter, horizontal grid, Y label, and baseline line."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    axis.set_ylim(y_axis.y_low, y_axis.y_high)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    axis.yaxis.set_major_formatter(
        FuncFormatter(
            lambda val, _: ""
            if (y_axis.hide_neg_ticks and val < -1e-9)
            else scale.format_tick(val)
        )
    )
    pal = axis_chart_palette(axis)
    axis.grid(which="major", axis="y", color=pal.grid, lw=0.85, linestyle="-", zorder=grid_zorder)
    axis.set_ylabel(
        scale.y_label, fontsize=10.2, fontweight=FONT_SEMIBOLD, color=pal.ink_slate, labelpad=9
    )
    if draw_baseline and scale.baseline_y is not None:
        base_line = axis.axhline(
            scale.baseline_y,
            color=pal.baseline_coral,
            lw=1.25,
            linestyle=(0, (5, 3)),
            alpha=0.82,
            zorder=baseline_zorder,
        )
        base_line.set_gid("forersi-baseline-line")


def _configure_continuous_x_axis(axis: Axes, x_axis: ResolvedXAxis) -> None:
    """Configure major locator and non-negative numeric tick formatter for a continuous X-axis."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    tick_steps = [1, 2, 3, 5, 10] if x_axis in ("time", "compute") else [1, 2, 2.5, 5, 10]
    axis.xaxis.set_major_locator(
        MaxNLocator(nbins=6, steps=tick_steps, integer=(x_axis == "calls"))
    )
    axis.xaxis.set_major_formatter(
        FuncFormatter(lambda val, _: "" if val < -1e-9 else format_plain_axis_number(val))
    )


def _style_clean_axes(axis: Axes, *, x_label: str | None = None) -> None:
    """Apply open editorial frame (bottom spine + horizontal grid, zero Y-tick stubs)."""
    pal = axis_chart_palette(axis)
    if x_label is not None:
        axis.set_xlabel(
            x_label, fontsize=10.2, fontweight=FONT_SEMIBOLD, color=pal.ink_slate, labelpad=8
        )
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_visible(True)
    axis.spines["bottom"].set_color(pal.spine)
    axis.spines["bottom"].set_linewidth(1.05)
    axis.tick_params(
        axis="y", which="major", length=0, labelsize=9.3, labelcolor=pal.ink_secondary, pad=7
    )
    axis.tick_params(
        axis="x",
        which="major",
        direction="out",
        length=3.2,
        width=0.95,
        color=pal.spine,
        labelsize=9.3,
        labelcolor=pal.ink_body,
        pad=5,
    )


def _attach_series_legend(
    axis: Axes,
    *,
    has_baseline: bool,
    has_best: bool,
    best_has_markers: bool,
    has_trials: bool,
    is_zh: bool,
) -> None:
    """Attach a borderless horizontal legend right-aligned on the title band."""
    from matplotlib.lines import Line2D

    pal = axis_chart_palette(axis)
    handles: list[Artist] = []
    labels: list[str] = []
    if has_baseline:
        handles.append(Line2D([0], [0], color=pal.baseline_coral, lw=1.3, linestyle=(0, (5, 3))))
        labels.append("基线" if is_zh else "Baseline")
    if has_best:
        if best_has_markers:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=pal.curve_blue,
                    lw=2.3,
                    marker="o",
                    markersize=5.2,
                    markerfacecolor=pal.curve_blue,
                    markeredgecolor=pal.canvas_bg,
                    markeredgewidth=1.0,
                )
            )
        else:
            handles.append(Line2D([0], [0], color=pal.curve_blue, lw=2.3))
        labels.append("当前最优" if is_zh else "Best")
    if has_trials:
        handles.append(
            Line2D(
                [0],
                [0],
                linestyle="none",
                marker="o",
                markersize=4.8,
                markerfacecolor=VALID_DOT,
                markeredgecolor="none",
                alpha=0.55,
            )
        )
        labels.append("实验点" if is_zh else "Trials")
    if not labels:
        return
    legend = axis.legend(
        handles,
        labels,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.032),
        ncol=len(labels),
        frameon=False,
        fontsize=9.0,
        labelcolor=pal.ink_secondary,
        handlelength=1.6,
        handletextpad=0.45,
        columnspacing=1.25,
        borderaxespad=0.0,
    )
    legend.set_zorder(6.0)


def _attach_lanes_and_backdrop(
    canvas: FigureCanvasAgg,
    axis: Axes,
    lanes_axis: Axes | None,
    *,
    active_timeline: SessionActivityTimeline | None,
    time_divisor: float,
    x_left: float,
    x_right: float,
    x_label: str,
    visible_refs: Sequence[VisibleReference],
    scale: ChartScale,
    curve_points: Sequence[tuple[float, float]],
    is_zh: bool,
    drop_guide_points: Sequence[tuple[float, float]] = (),
    summary_spec: tuple[float, str, int] | None = None,
) -> tuple[RendererBase, list[float], list[Bbox]]:
    """Render activity lanes, fit gutters, draw external reference lines, and attach wide rail."""
    if lanes_axis is not None and active_timeline is not None:
        _configure_continuous_x_axis(lanes_axis, "time")
        render_activity_lanes_panel(
            lanes_axis,
            axis,
            active_timeline,
            divisor=time_divisor,
            x_left=x_left,
            x_right=x_right,
            x_label=x_label,
            is_zh=is_zh,
        )
        if drop_guide_points:
            draw_frontier_drop_guides(axis, lanes_axis, drop_guide_points)

    renderer = fit_chart_gutters(canvas, axis, lanes_axis)
    ref_line_ys, ref_boxes, drawn_refs = _draw_external_reference_lines(
        axis,
        renderer,
        visible_refs,
        scale=scale,
        x_left=x_left,
        x_right=x_right,
        curve_points=curve_points,
    )
    if ref_line_ys:
        canvas.draw()
        renderer = canvas.get_renderer()

    if summary_spec is not None and lanes_axis is not None and active_timeline is not None:
        best_raw, best_id, valid_count = summary_spec
        rows = build_score_summary_rows(
            scale,
            best_raw=best_raw,
            best_id=best_id,
            visible_refs=drawn_refs,
            valid_count=valid_count,
            is_zh=is_zh,
        )
        _attach_score_right_summary_rail(axis, rows)
        renderer = fit_chart_gutters(canvas, axis, lanes_axis)

    return renderer, ref_line_ys, ref_boxes


def _draw_gradient_area(
    axis: Axes,
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    fill_floor: float,
    direction: str,
    step_post: bool,
) -> None:
    """Fill between `fill_floor` and `(xs, ys)` with a luminous sapphire-cyan vertical gradient."""
    import numpy as np
    from matplotlib.patches import Polygon

    if len(xs) < 2:
        return
    verts: list[tuple[float, float]] = [(float(xs[0]), float(fill_floor))]
    if step_post:
        for idx in range(len(xs) - 1):
            verts.append((float(xs[idx]), float(ys[idx])))
            verts.append((float(xs[idx + 1]), float(ys[idx])))
        verts.append((float(xs[-1]), float(ys[-1])))
    else:
        verts.extend((float(x), float(y)) for x, y in zip(xs, ys, strict=True))
    verts.append((float(xs[-1]), float(fill_floor)))

    all_y = [fill_floor, *ys]
    y0, y1 = float(min(all_y)), float(max(all_y))
    x0, x1 = float(min(xs)), float(max(xs))
    if (y1 - y0) <= 1e-12 or (x1 - x0) <= 1e-12:
        return

    steps = 144
    t = np.linspace(0.0, 1.0, steps)
    ramp = t if direction == "higher" else (1.0 - t)
    alphas = np.clip(0.016 + 0.235 * (ramp**1.12), 0.0, 0.26)
    rgba = np.empty((steps, 1, 4), dtype=np.uint8)
    rgba[:, 0, 0] = np.round(22.0 * (1.0 - 0.35 * ramp) + 14.0 * (0.35 * ramp)).astype(np.uint8)
    rgba[:, 0, 1] = np.round(104.0 * (1.0 - 0.55 * ramp) + 165.0 * (0.55 * ramp)).astype(np.uint8)
    rgba[:, 0, 2] = np.round(220.0 * (1.0 - 0.55 * ramp) + 233.0 * (0.55 * ramp)).astype(np.uint8)
    rgba[:, 0, 3] = np.round(alphas * 255.0).astype(np.uint8)

    xlim_saved, ylim_saved = axis.get_xlim(), axis.get_ylim()
    # Invariant: `interpolation="none"` enables Matplotlib's native unsampled SVG path so
    # `backend_svg` embeds the 144x1 gradient strip directly instead of resampling a 240-DPI bitmap.
    img = axis.imshow(
        rgba,
        extent=(x0, x1, y0, y1),
        origin="lower",
        aspect="auto",
        interpolation="none",
        zorder=1.8,
    )
    img.set_gid("forersi-gradient-area")
    clip_poly = Polygon(verts, closed=True, facecolor="none", edgecolor="none")
    axis.add_patch(clip_poly)
    img.set_clip_path(clip_poly)
    axis.set_xlim(xlim_saved)
    axis.set_ylim(ylim_saved)


def _draw_frontier_curve(
    axis: Axes,
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    step_post: bool,
    zorder_base: float,
) -> None:
    """Plot the paired cyan glow + sapphire frontier curve (`forersi-frontier-{glow,curve}`)."""
    pal = axis_chart_palette(axis)
    if step_post:
        (glow_line,) = axis.step(
            xs, ys, where="post", color=pal.curve_glow, lw=6.2, alpha=0.22, zorder=zorder_base
        )
        (curve_line,) = axis.step(
            xs, ys, where="post", color=pal.curve_blue, lw=2.45, zorder=zorder_base + 0.3
        )
    else:
        (glow_line,) = axis.plot(
            xs,
            ys,
            color=pal.curve_glow,
            lw=6.2,
            alpha=0.22,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder_base,
        )
        (curve_line,) = axis.plot(
            xs,
            ys,
            color=pal.curve_blue,
            lw=2.45,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder_base + 0.3,
        )
    glow_line.set_gid("forersi-frontier-glow")
    curve_line.set_gid("forersi-frontier-curve")


def _draw_frontier_nodes_and_peak(
    axis: Axes,
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    annotated_indices: set[int],
    peak_index: int,
    minor_size: float,
    zorder_base: float,
) -> None:
    """Render minor nodes, annotated major nodes, and crowned peak beacon onto `axis`."""
    pal = axis_chart_palette(axis)
    minor_idx = [i for i in range(len(xs)) if i not in annotated_indices and i != peak_index]
    major_idx = [i for i in range(len(xs)) if i in annotated_indices and i != peak_index]
    for indices, size, lw, z_off, gid in (
        (minor_idx, minor_size, 1.0, 0.0, "forersi-nodes-minor"),
        (major_idx, 50.0, 1.5, 0.15, "forersi-nodes-major"),
    ):
        if not indices:
            continue
        sc = axis.scatter(
            [xs[i] for i in indices],
            [ys[i] for i in indices],
            s=size,
            marker="o",
            facecolor=pal.curve_blue,
            edgecolor=pal.canvas_bg,
            linewidth=lw,
            zorder=zorder_base + z_off,
        )
        sc.set_gid(gid)

    peak_halo = axis.scatter(
        [xs[peak_index]],
        [ys[peak_index]],
        s=175,
        marker="o",
        facecolor=_PEAK_HALO_RGBA,
        edgecolor=pal.peak_ring_cyan,
        linewidth=1.15,
        zorder=zorder_base + 0.25,
    )
    peak_halo.set_gid("forersi-peak-halo")
    peak_core = axis.scatter(
        [xs[peak_index]],
        [ys[peak_index]],
        s=66,
        marker="o",
        facecolor=pal.curve_blue,
        edgecolor=pal.canvas_bg,
        linewidth=1.85,
        zorder=zorder_base + 0.35,
    )
    peak_core.set_gid("forersi-peak-node")


def _draw_flat_baseline_badge(
    axis: Axes,
    *,
    x: float,
    y: float,
    raw_value: float,
    scale: ChartScale,
    is_zh: bool,
) -> None:
    """Label the `#0` anchor point with its exact score when no post-`#0` jump has landed yet."""
    import matplotlib.patheffects as pe

    pal = axis_chart_palette(axis)
    halo = [pe.withStroke(linewidth=3.0, foreground=pal.canvas_bg, alpha=0.95)]
    note = "基线 #0" if is_zh else "Baseline #0"
    txt = axis.annotate(
        f"{scale.badge_text(raw_value)}  {note}",
        xy=(x, y),
        xytext=(6.0, 8.5),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.6,
        fontweight=FONT_SEMIBOLD,
        color=pal.curve_blue,
        path_effects=halo,
        zorder=5.9,
    )
    txt.set_gid("forersi-callout-0")


def _draw_empty_notice(axis: Axes, message: str) -> None:
    """Render a centered empty-state message when a series has no numeric data yet."""
    pal = axis_chart_palette(axis)
    axis.set_xticks([])
    axis.set_yticks([])
    _style_clean_axes(axis)
    axis.text(
        0.5,
        0.5,
        message,
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=10.5,
        color=pal.ink_muted,
    )


def _tag_callout_artists(axis: Axes, *, x_min: float, x_max: float) -> dict[str, float]:
    """Assign deterministic `forersi-callout-<k>` GIDs and synchronized reveal delays."""
    delays: dict[str, float] = {}
    span = max(1e-9, float(x_max - x_min))
    for idx, artist in enumerate(axis.artists):
        gid = f"forersi-callout-{idx}"
        artist.set_gid(gid)
        xy = getattr(artist, "xy", None)
        if isinstance(xy, (tuple, list)) and len(xy) >= 2:
            x_frac = max(0.0, min(1.0, (float(xy[0]) - float(x_min)) / span))
        else:
            x_frac = min(1.0, idx / max(1, len(axis.artists)))
        delays[gid] = round(0.18 + 1.52 * x_frac, 3)
    return delays


def _capture_png_and_svg(
    figure: Figure, canvas: FigureCanvasAgg, *, write_svg: bool
) -> tuple[bytes, str]:
    """Rasterize PNG via Agg canvas, optionally serialize SVG, and always clear `figure`."""
    try:
        png_buf = io.BytesIO()
        canvas.print_png(png_buf)
        svg_raw = ""
        if write_svg:
            svg_buf = io.StringIO()
            figure.savefig(svg_buf, format="svg")
            svg_raw = svg_buf.getvalue()
        return png_buf.getvalue(), svg_raw
    finally:
        figure.clear()


def _export_static_bundle(
    figure: Figure, canvas: FigureCanvasAgg, *, write_svg: bool
) -> Callable[[], tuple[bytes, bytes]]:
    """Export single-frame static PNG + optional SVG bytes and clear `figure` inside the lock."""
    static_png, svg_raw = _capture_png_and_svg(figure, canvas, write_svg=write_svg)
    bundle = (static_png, svg_raw.encode("utf-8") if write_svg else b"")
    return lambda: bundle


def _finalize_kinetic_bundle(
    figure: Figure,
    canvas: FigureCanvasAgg,
    axis: Axes,
    *,
    scope_key: str,
    peak_data_pt: tuple[float, float] | None,
    callout_delays: dict[str, float],
    animate: bool = True,
    write_svg: bool = True,
) -> Callable[[], tuple[bytes, bytes]]:
    """Capture PNG + raw SVG under lock and return an unlocked SVG animation enrichment closure."""
    if not animate or not write_svg:
        return _export_static_bundle(figure, canvas, write_svg=write_svg)

    fig_h = float(figure.bbox.height)
    px_to_pt = 72.0 / float(figure.dpi)
    peak_svg_pt: tuple[float, float] | None = None
    if peak_data_pt is not None:
        p_px, p_py_mpl = axis.transData.transform(peak_data_pt)
        peak_svg_pt = (float(p_px) * px_to_pt, float(fig_h - p_py_mpl) * px_to_pt)
    reveal_x0_pt = float(axis.bbox.x0) * px_to_pt
    static_png, svg_raw = _capture_png_and_svg(figure, canvas, write_svg=True)

    def encode_outside_lock() -> tuple[bytes, bytes]:
        animated_svg = enrich_animated_svg(
            svg_raw,
            scope_key=scope_key,
            reveal_x0_pt=reveal_x0_pt,
            peak_pt=peak_svg_pt,
            callout_delays=callout_delays,
        )
        return static_png, animated_svg

    return encode_outside_lock


def _resolve_summary_tone_color(tone: SummaryRowTone, pal: ChartPalette) -> str:
    """Map a semantic `SummaryRowTone` onto the active light or dark `ChartPalette` color."""
    return {
        "accent": pal.curve_blue,
        "positive": pal.positive_green,
        "negative": pal.intervention_text,
        "body": pal.ink_body,
        "reference": pal.ref_text,
        "secondary": pal.ink_secondary,
        "muted": pal.ink_muted,
    }[tone]


def _attach_score_right_summary_rail(axis: Axes, rows: Sequence[ScoreSummaryRow]) -> None:
    """Render mode-aligned key-metric summary rows in the upper-right gutter above `lanes_axis`."""
    pal = axis_chart_palette(axis)
    n = len(rows)
    top_y = 0.88
    axis_height_in = max(1e-6, float(axis.bbox.height) / max(1.0, float(axis.figure.dpi)))
    line_pitch = (8.45 * 2.2 / 72.0) / axis_height_in
    step_y = min(line_pitch, 0.74 / max(1, n - 1)) if n > 1 else 0.0
    for idx, row in enumerate(rows):
        ry = top_y - idx * step_y
        col = _resolve_summary_tone_color(row.tone, pal)
        lbl_artist = axis.text(
            1.004,
            ry,
            row.label,
            transform=axis.transAxes,
            ha="left",
            va="center",
            fontsize=8.35,
            fontweight=500 if row.weight >= FONT_SEMIBOLD else 400,
            color=pal.ink_secondary if row.weight < FONT_SEMIBOLD else col,
            clip_on=False,
            zorder=4.5,
        )
        lbl_artist.set_gid(f"forersi-score-rail-lbl-{idx}")
        val_artist = axis.text(
            1.245,
            ry,
            row.value,
            transform=axis.transAxes,
            ha="right",
            va="center",
            fontsize=8.45,
            fontweight=row.weight,
            color=col,
            clip_on=False,
            zorder=4.5,
        )
        val_artist.set_gid(f"forersi-score-rail-val-{idx}")


def _draw_external_reference_lines(
    axis: Axes,
    renderer: RendererBase,
    visible_refs: Sequence[VisibleReference],
    *,
    scale: ChartScale,
    x_left: float,
    x_right: float,
    curve_points: Sequence[tuple[float, float]] = (),
) -> tuple[list[float], list[Bbox], list[VisibleReference]]:
    """Draw up to 3 pixel-spaced external reference dashed lines anchored on the less-crowded side."""
    if not visible_refs:
        return [], [], []

    import matplotlib.patheffects as pe

    pal = axis_chart_palette(axis)
    halo = [pe.withStroke(linewidth=2.8, foreground=pal.canvas_bg, alpha=0.94)]
    ranked = sorted(
        visible_refs, key=lambda item: item[2], reverse=(scale.plot_direction == "higher")
    )
    base_py = (
        float(axis.transData.transform((x_left, scale.baseline_y))[1])
        if scale.baseline_y is not None
        else None
    )
    pt_to_px = float(axis.figure.dpi) / 72.0
    min_base_gap_px = max(14.0, 12.5 * pt_to_px)
    min_ref_gap_px = max(28.0, 16.5 * pt_to_px)
    chosen_ys_px: list[float] = []
    label_boxes: list[Bbox] = []
    drawn_refs: list[VisibleReference] = []
    x_mid = 0.5 * (x_left + x_right)
    right_label_x = x_right - (x_right - x_left) * 0.010
    left_label_x = x_left + (x_right - x_left) * 0.012
    curve_px_pts = _transform_points(axis, curve_points)
    mid_px_x = float(axis.transData.transform((x_mid, 0.0))[0])

    fig_w_in = float(axis.figure.bbox.width) / max(1.0, float(axis.figure.dpi))
    max_ref_units = 46.0 if fig_w_in >= 11.0 else 34.0
    for label, raw_val, ref_y in ranked:
        if len(chosen_ys_px) >= 3:
            break
        py = float(axis.transData.transform((x_left, ref_y))[1])
        if base_py is not None and abs(py - base_py) < min_base_gap_px:
            continue
        if any(abs(py - prev_py) < min_ref_gap_px for prev_py in chosen_ys_px):
            continue

        axis.axhline(
            ref_y, color=pal.ref_indigo, lw=1.1, linestyle=(0, (4, 2.5)), alpha=0.72, zorder=1.95
        )
        short_lbl = format_reference_landmark_label(label, max_units=max_ref_units)
        place_left = False
        if len(curve_px_pts) >= 2:
            right_clearance = min(
                (abs(cpy - py) for cpx, cpy in curve_px_pts if cpx >= mid_px_x), default=9999.0
            )
            left_clearance = min(
                (abs(cpy - py) for cpx, cpy in curve_px_pts if cpx <= mid_px_x), default=9999.0
            )
            if right_clearance < (26.0 * pt_to_px) and left_clearance > right_clearance + (
                12.0 * pt_to_px
            ):
                place_left = True
        txt = axis.annotate(
            f"{short_lbl}  {scale.badge_text(raw_val)}",
            xy=(left_label_x if place_left else right_label_x, ref_y),
            xytext=(0.0, 2.5),
            textcoords="offset points",
            ha="left" if place_left else "right",
            va="bottom",
            fontsize=8.1,
            fontweight=500,
            color=pal.ref_text,
            path_effects=halo,
            zorder=5.8,
        )
        chosen_ys_px.append(py)
        label_boxes.append(txt.get_window_extent(renderer).expanded(1.06, 1.14))
        drawn_refs.append((label, raw_val, ref_y))

    return chosen_ys_px, label_boxes, drawn_refs
