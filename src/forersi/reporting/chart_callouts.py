# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""2D renderer-space non-crossing callout geometry and inflection selection for progress charts.

Owns deterministic inflection weighting (`select_milestone_callout_indices`,
`select_search_callout_indices`) and exact pixel-space bounding-box / leader-segment collision
solving (`place_milestone_callouts`, `place_search_callouts`) consumed by `progress_charts.py`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.offsetbox import AnnotationBbox, OffsetBox
    from matplotlib.patheffects import AbstractPathEffect
    from matplotlib.transforms import Bbox

    from .chart_layout import ChartScale, FrontierJump, MilestoneStop

type Point2D = tuple[float, float]
type Segment2D = tuple[Point2D, Point2D]

__all__ = [
    "CalloutPlacementSpec",
    "Point2D",
    "Segment2D",
    "place_milestone_callouts",
    "place_search_callouts",
    "select_milestone_callout_indices",
    "select_search_callout_indices",
]

_INK_DARK = "#0f172a"
_INK_MUTED = "#64748b"
_ROADMAP_BLUE = "#1668dc"
_FRONTIER_INDIGO = "#1668dc"
_FONT_SEMIBOLD = 600
_MAX_ANNOTATED_INTERMEDIATE = 4


@dataclass(frozen=True, slots=True)
class CalloutPlacementSpec:
    """Single node callout descriptor solved in 2D renderer space by `_place_series_callouts`."""

    x: float
    y: float
    point_px: Point2D
    badge: str
    note: str
    is_peak: bool
    is_baseline: bool
    candidates: tuple[tuple[float, float, float], ...]
    distance_cost: Callable[[float, float], float]
    reference_lines_y: tuple[float, ...]


def select_milestone_callout_indices(
    node_pixels: Sequence[Point2D],
    ys: Sequence[float],
    stops: Sequence[MilestoneStop],
) -> set[int]:
    """Select well-spaced milestone stop indices for major markers, discrete ticks, and callouts.

    Called by `progress_charts.render_milestones_chart` and `place_milestone_callouts`. Pure
    geometric selector with no side effects.
    """
    weights = _compute_inflection_weights(
        ys,
        synthesis_flags=[not s.is_baseline and len(s.parent_ids) >= 2 for s in stops],
    )
    compact = len(stops) <= 6
    return _select_spaced_indices(
        node_pixels,
        weights,
        include_first=True,
        max_intermediate=5 if compact else _MAX_ANNOTATED_INTERMEDIATE,
        min_px_dist=76.0 if compact else 118.0,
        min_dx_px=48.0 if compact else 108.0,
    )


def select_search_callout_indices(
    jump_pixels: Sequence[Point2D],
    non_baseline_jumps: Sequence[FrontierJump],
    *,
    baseline_y: float | None,
) -> set[int]:
    """Select well-spaced non-baseline frontier jump indices for major markers and callouts.

    Called by `progress_charts.render_search_chart` and `place_search_callouts`. Pure geometric
    selector with no side effects.
    """
    all_ys = [
        *([baseline_y] if baseline_y is not None else []),
        *(s.y for s in non_baseline_jumps),
    ]
    jump_weights = (
        _compute_inflection_weights(all_ys)[1:]
        if len(all_ys) > len(non_baseline_jumps)
        else _compute_inflection_weights([s.y for s in non_baseline_jumps])
    )
    compact = len(non_baseline_jumps) <= 5
    return _select_spaced_indices(
        jump_pixels,
        jump_weights,
        include_first=False,
        max_intermediate=4 if compact else 3,
        min_px_dist=84.0 if compact else 124.0,
        min_dx_px=56.0 if compact else 112.0,
    )


def place_milestone_callouts(
    axis: Axes,
    renderer: RendererBase,
    xs: Sequence[float],
    ys: Sequence[float],
    stops: Sequence[MilestoneStop],
    scale: ChartScale,
    *,
    tail_end: Point2D | None = None,
    reserved_boxes: Sequence[Bbox] = (),
    extra_reference_ys: Sequence[float] = (),
    annotated_indices: set[int] | None = None,
) -> None:
    """Attach sparse, breathable score + node-ID callouts to `stops` in the active `ChartScale`.

    Called by `progress_charts.render_milestones_chart` after axis bounds and reference lines
    settle. Mutates `axis` by adding collision-free `AnnotationBbox` artists.
    """
    axes_bbox = axis.get_window_extent(renderer)
    safe_top = axes_bbox.y1 - 4.0
    safe_bottom = axes_bbox.y0 + axes_bbox.height * 0.03

    node_pixels: list[Point2D] = [
        (float(px), float(py))
        for px, py in (axis.transData.transform((x, y)) for x, y in zip(xs, ys, strict=True))
    ]
    active_indices = (
        annotated_indices
        if annotated_indices is not None
        else select_milestone_callout_indices(node_pixels, ys, stops)
    )

    curve_segments: list[Segment2D] = [
        (node_pixels[i], node_pixels[i + 1]) for i in range(len(node_pixels) - 1)
    ]
    if tail_end is not None and node_pixels:
        tx, ty = axis.transData.transform(tail_end)
        curve_segments.append((node_pixels[-1], (float(tx), float(ty))))

    ref_lines_y = list(extra_reference_ys)
    if scale.baseline_y is not None and xs:
        ref_lines_y.append(float(axis.transData.transform((xs[0], scale.baseline_y))[1]))
    ref_tuple = tuple(ref_lines_y)

    y_span = max(max(ys) - min(ys), 1e-6)
    plot_upward = scale.plot_direction == "higher"
    specs: list[CalloutPlacementSpec] = []
    for rank, idx in enumerate(sorted(active_indices)):
        x, y, stop = xs[idx], ys[idx], stops[idx]
        is_peak = idx == len(stops) - 1 and len(stops) > 1
        pt_px = node_pixels[idx]
        x_frac = (pt_px[0] - axes_bbox.x0) / max(1.0, axes_bbox.width)

        if is_peak:
            prefer_above = plot_upward
        elif len(ys) > 1 and ys[1] > ys[0]:
            prefer_above = rank % 2 == 1
        else:
            prefer_above = rank % 2 == 0
        if 0 < idx < len(ys) - 1 and not is_peak:
            prev_dy = y - ys[idx - 1]
            next_dy = ys[idx + 1] - y
            if prev_dy > 0 and next_dy <= prev_dy * 0.18:
                prefer_above = True
            elif next_dy > prev_dy + y_span * 0.16:
                prefer_above = False

        def milestone_distance_cost(
            dx: float,
            dy: float,
            *,
            above: bool = prefer_above,
        ) -> float:
            side_pen = 0.0 if (dy > 0) == above else 36.0
            return math.hypot(dx * 0.85, dy) * 0.14 + side_pen + abs(dx) * 0.05

        specs.append(
            CalloutPlacementSpec(
                x=x,
                y=y,
                point_px=pt_px,
                badge=scale.badge_text(stop.raw_value),
                note="" if stop.is_baseline else stop.label,
                is_peak=is_peak,
                is_baseline=stop.is_baseline,
                candidates=tuple(
                    _build_milestone_offset_candidates(
                        prefer_above=prefer_above,
                        x_frac=x_frac,
                        is_peak=is_peak,
                    )
                ),
                distance_cost=milestone_distance_cost,
                reference_lines_y=() if stop.is_baseline else ref_tuple,
            )
        )

    _place_series_callouts(
        axis,
        renderer,
        specs,
        curve_segments=curve_segments,
        node_pixels=node_pixels,
        reserved_boxes=reserved_boxes,
        axes_bbox=axes_bbox,
        safe_top=safe_top,
        safe_bottom=safe_bottom,
        accent_color=_ROADMAP_BLUE,
        halo_linewidth=3.0,
        halo_alpha=0.94,
        base_zorder=6.0,
        reference_line_penalty=160.0,
        early_accept_cost=12.0,
        max_accept_cost=float("inf"),
        leader_anchor_fn=lambda dx, dy, align_x: (
            0.88 if dx < -8 else (0.12 if dx > 8 else align_x),
            0.08 if dy > 0 else 0.92,
        ),
    )


def place_search_callouts(
    axis: Axes,
    renderer: RendererBase,
    frontier_steps: Sequence[FrontierJump],
    step_xs: Sequence[float],
    step_ys: Sequence[float],
    scale: ChartScale,
    *,
    baseline_y: float | None,
    safe_bottom_px: float | None = None,
    reserved_boxes: Sequence[Bbox] = (),
    extra_reference_ys: Sequence[float] = (),
    extra_point_pixels: Sequence[Point2D] = (),
    annotated_indices: set[int] | None = None,
) -> None:
    """Attach non-overlapping, non-crossing leader-line callouts to frontier jumps in `*-search.png`.

    Called by `progress_charts.render_search_chart` after plotting the Pareto step envelope and
    trial scatter points. Mutates `axis` by adding collision-free `AnnotationBbox` artists.
    """
    non_baseline = [step for step in frontier_steps if not step.is_baseline]
    if not non_baseline:
        return

    step_pixels: list[Point2D] = [
        (float(px), float(py))
        for px, py in (axis.transData.transform((s.x, s.y)) for s in non_baseline)
    ]
    chosen_idx = (
        annotated_indices
        if annotated_indices is not None
        else select_search_callout_indices(step_pixels, non_baseline, baseline_y=scale.baseline_y)
    )
    selected_indices = sorted(i for i in chosen_idx if 0 <= i < len(non_baseline))
    if not selected_indices:
        return

    axes_bbox = axis.get_window_extent(renderer)
    safe_top = axes_bbox.y1 - 4.0
    safe_bottom = (
        safe_bottom_px if safe_bottom_px is not None else axes_bbox.y0 + axes_bbox.height * 0.06
    )

    ring_pixels: list[Point2D] = [
        *(
            (float(px), float(py))
            for px, py in (axis.transData.transform((step.x, step.y)) for step in frontier_steps)
        ),
        *extra_point_pixels,
    ]

    # Stage: build exact orthogonal step-function segments (`where="post"`) in display pixel space.
    curve_segments: list[Segment2D] = []
    for idx in range(len(step_xs) - 1):
        p0 = tuple(axis.transData.transform((step_xs[idx], step_ys[idx])))
        p_mid = tuple(axis.transData.transform((step_xs[idx + 1], step_ys[idx])))
        p1 = tuple(axis.transData.transform((step_xs[idx + 1], step_ys[idx + 1])))
        curve_segments.append(((float(p0[0]), float(p0[1])), (float(p_mid[0]), float(p_mid[1]))))
        if abs(p1[1] - p_mid[1]) > 0.5:
            curve_segments.append(
                ((float(p_mid[0]), float(p_mid[1])), (float(p1[0]), float(p1[1])))
            )

    ref_lines_y = list(extra_reference_ys)
    if baseline_y is not None and step_xs:
        ref_lines_y.append(float(axis.transData.transform((step_xs[0], baseline_y))[1]))
    ref_tuple = tuple(ref_lines_y)

    peak_id = non_baseline[-1].exploration_id
    specs: list[CalloutPlacementSpec] = []
    for order_idx, jump_idx in enumerate(selected_indices):
        step = non_baseline[jump_idx]
        pt_px = step_pixels[jump_idx]
        is_peak = step.exploration_id == peak_id
        x_frac = (pt_px[0] - axes_bbox.x0) / max(1.0, axes_bbox.width)
        specs.append(
            CalloutPlacementSpec(
                x=step.x,
                y=step.y,
                point_px=pt_px,
                badge=scale.badge_text(step.raw_value),
                note=step.label,
                is_peak=is_peak,
                is_baseline=False,
                candidates=tuple(
                    _build_search_offset_candidates(
                        order_idx=order_idx,
                        x_frac=x_frac,
                        is_peak=is_peak,
                    )
                ),
                distance_cost=lambda dx, dy: math.hypot(dx, dy) * 0.15,
                reference_lines_y=ref_tuple,
            )
        )

    _place_series_callouts(
        axis,
        renderer,
        specs,
        curve_segments=curve_segments,
        node_pixels=ring_pixels,
        reserved_boxes=reserved_boxes,
        axes_bbox=axes_bbox,
        safe_top=safe_top,
        safe_bottom=safe_bottom,
        accent_color=_FRONTIER_INDIGO,
        halo_linewidth=2.8,
        halo_alpha=0.92,
        base_zorder=6.2,
        reference_line_penalty=4200.0,
        early_accept_cost=13.0,
        max_accept_cost=25000.0,
        leader_anchor_fn=lambda _dx, dy, align_x: (
            0.94 if align_x > 0.65 else (0.06 if align_x < 0.08 else align_x),
            0.12 if dy > 0 else 0.88,
        ),
    )


# ---------------------------------------------------------------------------
# Internal renderer-space 2D non-crossing callout placement solver
# ---------------------------------------------------------------------------


def _place_series_callouts(
    axis: Axes,
    renderer: RendererBase,
    specs: Sequence[CalloutPlacementSpec],
    *,
    curve_segments: Sequence[Segment2D],
    node_pixels: Sequence[Point2D],
    reserved_boxes: Sequence[Bbox],
    axes_bbox: Bbox,
    safe_top: float,
    safe_bottom: float,
    accent_color: str,
    halo_linewidth: float,
    halo_alpha: float,
    base_zorder: float,
    reference_line_penalty: float,
    early_accept_cost: float,
    max_accept_cost: float,
    leader_anchor_fn: Callable[[float, float, float], tuple[float, float]],
) -> None:
    """Solve and attach non-overlapping, non-crossing `AnnotationBbox` callouts onto `axis`."""
    import matplotlib.patheffects as pe
    from matplotlib.offsetbox import AnnotationBbox

    from .chart_layout import axis_chart_palette

    pal = axis_chart_palette(axis)
    eff_accent = pal.curve_blue if pal.is_dark else accent_color
    text_halo = [
        pe.withStroke(linewidth=halo_linewidth, foreground=pal.canvas_bg, alpha=halo_alpha)
    ]
    placed_boxes: list[Bbox] = list(reserved_boxes)
    placed_leaders: list[Segment2D] = []

    def build_annotation_box(
        spec: CalloutPlacementSpec,
        dx: float,
        dy: float,
        align_x: float,
    ) -> tuple[AnnotationBbox, tuple[float, float] | None]:
        area = _build_callout_offset_box(
            spec.badge,
            spec.note,
            align_x=align_x,
            is_peak=spec.is_peak,
            is_baseline=spec.is_baseline,
            accent_color=eff_accent,
            ink_primary=pal.ink_dark,
            ink_muted=pal.ink_muted,
            text_halo=text_halo,
        )
        needs_leader = math.hypot(dx * 0.8, dy) > 32.0
        rel_pos = leader_anchor_fn(dx, dy, align_x) if needs_leader else None
        arrow_cfg = (
            {
                "arrowstyle": "-",
                "color": pal.ink_faint,
                "lw": 0.7,
                "shrinkA": 2,
                "shrinkB": 6,
                "relpos": rel_pos,
            }
            if rel_pos is not None
            else None
        )
        ab = AnnotationBbox(
            area,
            (spec.x, spec.y),
            xybox=(dx, dy),
            xycoords="data",
            boxcoords="offset points",
            box_alignment=(align_x, 0.0 if dy > 0 else 1.0),
            frameon=False,
            arrowprops=arrow_cfg,
            zorder=6.4 if spec.is_peak else base_zorder,
        )
        return ab, rel_pos

    for spec in specs:
        best_choice: tuple[float, float, float] | None = None
        best_bbox: Bbox | None = None
        best_leader: Segment2D | None = None
        best_cost = float("inf")

        for dx, dy, align_x in spec.candidates:
            probe_ab, rel_pos = build_annotation_box(spec, dx, dy, align_x)
            axis.add_artist(probe_ab)
            probe_ab.update_positions(renderer)
            raw_bbox = probe_ab.offsetbox.get_window_extent(renderer)
            padded_bbox = raw_bbox.expanded(1.10, 1.18)
            leader_seg: Segment2D | None = None
            if rel_pos is not None:
                anchor_px = (
                    float(raw_bbox.x0 + rel_pos[0] * raw_bbox.width),
                    float(raw_bbox.y0 + rel_pos[1] * raw_bbox.height),
                )
                leader_seg = (spec.point_px, anchor_px)

            cost = _score_callout_candidate(
                raw_bbox,
                padded_bbox,
                pt_px=spec.point_px,
                leader_seg=leader_seg,
                placed_boxes=placed_boxes,
                placed_leaders=placed_leaders,
                curve_segments=curve_segments,
                node_pixels=node_pixels,
                reference_lines_y=spec.reference_lines_y,
                reference_line_penalty=reference_line_penalty,
                axes_bbox=axes_bbox,
                safe_top=safe_top,
                safe_bottom=safe_bottom,
                distance_penalty=spec.distance_cost(dx, dy),
            )
            probe_ab.remove()
            if cost < best_cost:
                best_cost = cost
                best_choice = (dx, dy, align_x)
                best_bbox = padded_bbox
                best_leader = leader_seg
                if cost < early_accept_cost:
                    break

        if best_choice is not None and best_bbox is not None and best_cost < max_accept_cost:
            final_ab, _ = build_annotation_box(spec, *best_choice)
            axis.add_artist(final_ab)
            placed_boxes.append(best_bbox)
            if best_leader is not None:
                placed_leaders.append(best_leader)


def _compute_inflection_weights(
    ys: Sequence[float],
    *,
    synthesis_flags: Sequence[bool] = (),
) -> list[float]:
    """Score inflection prominence blending linear delta and log-ratio gain across orders of magnitude."""
    n = len(ys)
    if n <= 1:
        return [0.0] * n
    y_span = max(max(ys) - min(ys), 1e-9)
    pos_ys = [y for y in ys if y > 1e-12]
    use_log = len(pos_ys) == n and (max(pos_ys) / min(pos_ys)) >= 2.2
    log_span = math.log(max(pos_ys) / min(pos_ys)) if use_log else 1.0

    weights = [0.0]
    for idx in range(1, n):
        lin_part = abs(ys[idx] - ys[idx - 1]) / y_span
        if use_log:
            log_part = abs(math.log(ys[idx] / ys[idx - 1])) / max(log_span, 1e-9)
            score = 0.45 * lin_part + 0.55 * log_part
        else:
            score = lin_part
        if idx < len(synthesis_flags) and synthesis_flags[idx]:
            score *= 1.22
        weights.append(score)
    return weights


def _select_spaced_indices(
    pixels: Sequence[Point2D],
    weights: Sequence[float],
    *,
    include_first: bool,
    max_intermediate: int = _MAX_ANNOTATED_INTERMEDIATE,
    min_px_dist: float = 96.0,
    min_dx_px: float = 72.0,
) -> set[int]:
    """Select well-spaced key inflection indices bucketed evenly across horizontal display span."""
    n = len(pixels)
    if n == 0:
        return set()
    chosen: set[int] = {n - 1}
    if include_first:
        chosen.add(0)
    if n <= 2 or max_intermediate <= 0:
        return chosen

    start_i = 1 if include_first else 0
    pool = list(range(start_i, n - 1))
    if not pool:
        return chosen

    def can_add(idx: int) -> bool:
        px, py = pixels[idx]
        return not any(
            abs(px - pixels[c][0]) < min_dx_px
            or math.hypot(px - pixels[c][0], (py - pixels[c][1]) * 1.15) < min_px_dist
            for c in chosen
        )

    x_min = pixels[0][0]
    x_max = max(pixels[-1][0], x_min + 1.0)
    bucket_count = max(1, max_intermediate)
    buckets: list[list[int]] = [[] for _ in range(bucket_count)]
    for idx in pool:
        frac = min(0.9999, max(0.0, (pixels[idx][0] - x_min) / (x_max - x_min)))
        buckets[int(frac * bucket_count)].append(idx)

    added = 0
    for bucket in buckets:
        if added >= max_intermediate or not bucket:
            continue
        for idx in sorted(bucket, key=lambda i: (weights[i], i), reverse=True):
            if can_add(idx):
                chosen.add(idx)
                added += 1
                break

    if added < max_intermediate:
        for idx in sorted(pool, key=lambda i: (weights[i], i), reverse=True):
            if added >= max_intermediate:
                break
            if idx not in chosen and can_add(idx):
                chosen.add(idx)
                added += 1
    return chosen


def _build_callout_offset_box(
    badge: str,
    note: str,
    *,
    align_x: float,
    is_peak: bool,
    is_baseline: bool,
    accent_color: str,
    ink_primary: str = _INK_DARK,
    ink_muted: str = _INK_MUTED,
    text_halo: Sequence[AbstractPathEffect],
) -> OffsetBox:
    """Pack a bold numeric score with an optional quiet 1-line node shorthand below it."""
    from matplotlib.offsetbox import TextArea, VPacker

    align = "left" if align_x < 0.3 else ("right" if align_x > 0.7 else "center")
    badge_color = ink_muted if is_baseline else (accent_color if is_peak else ink_primary)
    score_area = TextArea(
        badge,
        textprops={
            "fontsize": 10.0 if is_peak else 9.1,
            "fontweight": _FONT_SEMIBOLD if not is_baseline else 500,
            "color": badge_color,
            "ha": align,
            "path_effects": list(text_halo),
        },
    )
    if not note or is_baseline:
        return score_area
    note_area = TextArea(
        note,
        textprops={
            "fontsize": 8.0 if is_peak else 7.7,
            "fontweight": 500 if is_peak else 400,
            "color": accent_color if is_peak else ink_muted,
            "ha": align,
            "path_effects": list(text_halo),
        },
    )
    return VPacker(children=[score_area, note_area], align=align, pad=0.0, sep=1.4)


def _build_milestone_offset_candidates(
    *,
    prefer_above: bool,
    x_frac: float,
    is_peak: bool = False,
) -> list[tuple[float, float, float]]:
    """Build snug direct-adjacency `(dx, dy, align_x)` candidates before falling back to leaders."""
    signs = (1.0, -1.0) if prefer_above else (-1.0, 1.0)
    near_left = x_frac < 0.14
    near_right = x_frac > 0.80
    mags = (12.0, 18.0, 26.0, 38.0) if is_peak else (9.5, 14.5, 22.0, 34.0, 48.0)

    out: list[tuple[float, float, float]] = []
    for mag in mags:
        for s in signs:
            if near_left:
                out.append((0.0, s * mag, 0.5))
                out.append((7.0, s * mag, 0.15))
                out.append((18.0, s * mag, 0.05))
            elif near_right:
                out.append((-4.0, s * mag, 0.92))
                out.append((-14.0, s * mag, 0.98))
                out.append((-24.0, s * (mag + 3.0), 1.0))
                out.append((0.0, s * mag, 0.65))
            else:
                out.append((0.0, s * mag, 0.5))
                snug_dx = -11.0 if s > 0 else 11.0
                out.append((snug_dx, s * mag, 0.85 if snug_dx < 0 else 0.15))
                alt_dx = 11.0 if s > 0 else -11.0
                out.append((alt_dx, s * mag, 0.15 if alt_dx > 0 else 0.85))
                if mag >= 34.0:
                    wide_dx = -36.0 if s > 0 else 36.0
                    out.append((wide_dx, s * mag, 0.90 if wide_dx < 0 else 0.10))
    return out


def _build_search_offset_candidates(
    *,
    order_idx: int,
    x_frac: float,
    is_peak: bool = False,
) -> list[tuple[float, float, float]]:
    """Build snug corner-hugging `(dx, dy, align_x)` candidates for Pareto step corners."""
    dy_base = 12.0 if is_peak else 9.0
    upper_left = [
        (-4.0, dy_base, 0.92 if is_peak else 1.0),
        (0.0, dy_base + 1.5, 0.5),
        (-10.0, 5.0, 1.0),
        (-12.0, 18.0, 1.0),
        (-24.0, 32.0, 1.0),
    ]
    lower_right = [
        (9.0, -5.0, 0.0),
        (9.0, -13.0, 0.0),
        (0.0, -12.0, 0.5),
        (16.0, -18.0, 0.0),
        (26.0, -34.0, 0.0),
    ]
    upper_right = [
        (8.0, dy_base, 0.0),
        (14.0, 18.0, 0.0),
        (12.0, 34.0, 0.0),
    ]
    lower_left = [
        (-10.0, -12.0, 1.0),
        (-20.0, -26.0, 1.0),
    ]

    if is_peak:
        if x_frac > 0.72:
            return [*upper_left, *upper_right, *lower_left, *lower_right]
        return [(0.0, dy_base, 0.5), *upper_left, *upper_right, *lower_right]
    if x_frac < 0.20:
        return [(0.0, 10.0, 0.35), *upper_right, *lower_right, *upper_left]
    if x_frac > 0.78:
        return [*upper_left, *lower_left, *lower_right, *upper_right]
    if order_idx % 2 == 0:
        return [*upper_left, *lower_right, *upper_right, *lower_left]
    return [*lower_right, *upper_left, *upper_right, *lower_left]


def _score_callout_candidate(
    raw_bbox: Bbox,
    padded_bbox: Bbox,
    *,
    pt_px: Point2D,
    leader_seg: Segment2D | None,
    placed_boxes: Sequence[Bbox],
    placed_leaders: Sequence[Segment2D],
    curve_segments: Sequence[Segment2D],
    node_pixels: Sequence[Point2D],
    reference_lines_y: Sequence[float],
    reference_line_penalty: float = 1200.0,
    axes_bbox: Bbox,
    safe_top: float,
    safe_bottom: float,
    distance_penalty: float,
) -> float:
    """Evaluate exact 2D geometric cost for a candidate callout box and its leader segment."""
    cost = distance_penalty
    margin_x = 9.0

    # Stage 1: hard plot-frame wall so callouts never spill into Y-axis labels, headers, or X-ticks.
    if raw_bbox.x0 < axes_bbox.x0 + margin_x:
        cost += 120000.0 + (axes_bbox.x0 + margin_x - raw_bbox.x0) * 200.0
    if raw_bbox.x1 > axes_bbox.x1 - margin_x:
        cost += 120000.0 + (raw_bbox.x1 - (axes_bbox.x1 - margin_x)) * 200.0
    if raw_bbox.y1 > safe_top:
        cost += 110000.0 + (raw_bbox.y1 - safe_top) * 180.0
    if raw_bbox.y0 < safe_bottom:
        cost += 110000.0 + (safe_bottom - raw_bbox.y0) * 180.0

    # Stage 2: box-to-box overlap against prior callouts and reserved labels.
    for prior in placed_boxes:
        if padded_bbox.overlaps(prior):
            ix = max(0.0, min(padded_bbox.x1, prior.x1) - max(padded_bbox.x0, prior.x0))
            iy = max(0.0, min(padded_bbox.y1, prior.y1) - max(padded_bbox.y0, prior.y0))
            cost += 115000.0 + ix * iy * 18.0

    # Stage 3: leader-to-leader crossing and leader-to-box slicing.
    if leader_seg is not None:
        for prior_seg in placed_leaders:
            if _segments_intersect(leader_seg[0], leader_seg[1], prior_seg[0], prior_seg[1]):
                cost += 34000.0
        for prior_box in placed_boxes:
            if _segment_intersects_bbox(leader_seg[0], leader_seg[1], prior_box, pad=2.0):
                cost += 28000.0
    for prior_seg in placed_leaders:
        if _segment_intersects_bbox(prior_seg[0], prior_seg[1], raw_bbox, pad=2.0):
            cost += 28000.0

    # Stage 4: trajectory segment and marker clearance.
    seg_box_hit = False
    seg_leader_hit = False
    for seg_a, seg_b in curve_segments:
        if not seg_box_hit and _segment_intersects_bbox(seg_a, seg_b, raw_bbox, pad=13.5):
            seg_box_hit = True
        if (
            not seg_leader_hit
            and leader_seg is not None
            and math.hypot(seg_a[0] - pt_px[0], seg_a[1] - pt_px[1]) > 5.0
            and math.hypot(seg_b[0] - pt_px[0], seg_b[1] - pt_px[1]) > 5.0
            and _segments_intersect(leader_seg[0], leader_seg[1], seg_a, seg_b)
        ):
            seg_leader_hit = True
    if seg_box_hit:
        cost += 3200.0
    if seg_leader_hit:
        cost += 2200.0

    node_hits = sum(
        1
        for nx, ny in node_pixels
        if (raw_bbox.x0 - 13.5) <= nx <= (raw_bbox.x1 + 13.5)
        and (raw_bbox.y0 - 13.5) <= ny <= (raw_bbox.y1 + 13.5)
    )
    if node_hits:
        cost += min(12000.0, node_hits * 6500.0)
    if leader_seg is not None:
        bbox_cls = type(raw_bbox)
        for nx, ny in node_pixels:
            if math.hypot(nx - pt_px[0], ny - pt_px[1]) > 6.0 and _segment_intersects_bbox(
                leader_seg[0],
                leader_seg[1],
                bbox_cls.from_extents(nx - 8.5, ny - 8.5, nx + 8.5, ny + 8.5),
            ):
                cost += 1800.0
                break

    # Stage 5: keep callout cards from sitting directly across horizontal reference lines.
    for ref_y in reference_lines_y:
        if (raw_bbox.y0 - 3.0) <= ref_y <= (raw_bbox.y1 + 3.0):
            cost += reference_line_penalty

    return cost


def _segments_intersect(a0: Point2D, a1: Point2D, b0: Point2D, b1: Point2D) -> bool:
    """Return True when finite 2D segments `(a0, a1)` and `(b0, b1)` cross (excluding shared tips)."""
    if (
        max(a0[0], a1[0]) < min(b0[0], b1[0])
        or max(b0[0], b1[0]) < min(a0[0], a1[0])
        or max(a0[1], a1[1]) < min(b0[1], b1[1])
        or max(b0[1], b1[1]) < min(a0[1], a1[1])
    ):
        return False
    for pa in (a0, a1):
        for pb in (b0, b1):
            if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) < 2.5:
                return False

    def cross(o: Point2D, p: Point2D, q: Point2D) -> float:
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    d1 = cross(a0, a1, b0)
    d2 = cross(a0, a1, b1)
    d3 = cross(b0, b1, a0)
    d4 = cross(b0, b1, a1)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    )


def _segment_intersects_bbox(p0: Point2D, p1: Point2D, bbox: Bbox, *, pad: float = 0.0) -> bool:
    """Return True when 2D segment `(p0, p1)` enters or crosses `bbox` expanded by `pad` pixels."""
    x0 = float(bbox.x0) - pad
    y0 = float(bbox.y0) - pad
    x1 = float(bbox.x1) + pad
    y1 = float(bbox.y1) + pad
    if (
        (p0[0] < x0 and p1[0] < x0)
        or (p0[0] > x1 and p1[0] > x1)
        or (p0[1] < y0 and p1[1] < y0)
        or (p0[1] > y1 and p1[1] > y1)
    ):
        return False
    if (x0 <= p0[0] <= x1 and y0 <= p0[1] <= y1) or (x0 <= p1[0] <= x1 and y0 <= p1[1] <= y1):
        return True
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return any(
        _segments_intersect(p0, p1, corners[idx], corners[(idx + 1) % 4]) for idx in range(4)
    )
