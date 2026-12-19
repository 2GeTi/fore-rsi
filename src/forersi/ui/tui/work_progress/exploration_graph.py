# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal lineage DAG and Watchdog chain canvas with parent-aligned orthogonal routing."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from graphlib import TopologicalSorter
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Protocol, cast

from rich.text import Text
from textual import events
from textual.binding import BindingType
from textual.geometry import Offset, Region, Size
from textual.message import Message
from textual.scroll_view import ScrollView
from textual.strip import Strip
from textual.timer import Timer

from forersi.config import UiLanguage
from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    MeasuredBaseline,
    comparison_key,
    format_improvement_percent,
    improvement_percent,
)
from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    format_compact_duration,
)

from .i18n import (
    ACTIVE_STATUSES,
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_LIME,
    COLOR_ROSE,
    COLOR_SKY,
    STATUS_STYLES,
    DisplayStatus,
    GainTier,
    classify_measurement_gain,
    compact_metric_unit,
    compact_node_owner_badge,
    measurement_parent_gains,
    resolve_node_display_color,
)
from .subworkflow_sessions import NodeInnerSession

if TYPE_CHECKING:
    from .app import WorkProgressApp

__all__ = [
    "ANIMATION_INTERVAL_SECONDS",
    "ARROWHEAD",
    "BOX_LINE_GLYPHS",
    "BRIDGE_CROSS_GLYPH",
    "HORIZONTAL_WHEEL_CELLS",
    "LINE_DOWN",
    "LINE_LEFT",
    "LINE_RIGHT",
    "LINE_UP",
    "BakedCometBox",
    "CanvasPanScrollView",
    "CanvasSurfaceProxy",
    "ExplorationGraph",
    "GraphNode",
    "bake_comet_box",
    "node_midpoint",
    "nodes_equal",
]

type GraphNode = ExplorationItem | Path

BOX_WIDTH = 38
INNER_WIDTH = BOX_WIDTH - 4
MAX_ELASTIC_BOX_WIDTH = 54
CARD_HEIGHT = 5
MAX_CARD_METRIC_ROWS = 3
WATCHDOG_BOX_WIDTH = 20
WATCHDOG_CARD_HEIGHT = 3
WATCHDOG_GUTTER_WIDTH = 5
GUTTER_WIDTH = 12
COLUMN_STEP = BOX_WIDTH + GUTTER_WIDTH
ROW_GAP = 1
CANVAS_PAD_X = 2
CANVAS_PAD_Y = 1

ARROWHEAD = "►"
BRIDGE_CROSS_GLYPH = "╪"
SKIP_RAIL_GLYPH = "┄"
EDGE_STYLE = "dim"
SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
ANIMATION_INTERVAL_SECONDS = 0.07

STATUS_GLYPHS: dict[DisplayStatus, str] = {
    "pending_confirmation": "◌",
    "approved": "●",
    "rejected": "✕",
    "exploring": "●",
    "queued_for_experiment": "◷",
    "experimenting": "●",
    "blocked": "!",
    "retired": "○",
    "mature": "✓",
}

LINE_LEFT = 1
LINE_RIGHT = 2
LINE_UP = 4
LINE_DOWN = 8
BOX_LINE_GLYPHS: dict[int, str] = {
    LINE_LEFT: "─",
    LINE_RIGHT: "─",
    LINE_LEFT | LINE_RIGHT: "─",
    LINE_UP: "│",
    LINE_DOWN: "│",
    LINE_UP | LINE_DOWN: "│",
    LINE_RIGHT | LINE_DOWN: "╭",
    LINE_RIGHT | LINE_UP: "╰",
    LINE_LEFT | LINE_DOWN: "╮",
    LINE_LEFT | LINE_UP: "╯",
    LINE_UP | LINE_DOWN | LINE_RIGHT: "├",
    LINE_UP | LINE_DOWN | LINE_LEFT: "┤",
    LINE_LEFT | LINE_RIGHT | LINE_DOWN: "┬",
    LINE_LEFT | LINE_RIGHT | LINE_UP: "┴",
    LINE_LEFT | LINE_RIGHT | LINE_UP | LINE_DOWN: "┼",
}


HORIZONTAL_WHEEL_CELLS = 6


class CanvasPanScrollView(ScrollView):
    """2D scrollable graph canvas with macOS trackpad horizontal scroll and grab-to-pan.

    Disables accidental ASCII box-border text selection (`ALLOW_SELECT = False`), accelerates
    horizontal wheel events to `HORIZONTAL_WHEEL_CELLS` without lag, maps vertical scroll to
    horizontal panning whenever modifier keys (`Shift`/`Ctrl`/`Option`) are held or vertical
    content fits (`max_scroll_y <= 0`), and supports click-and-drag 2D viewport panning.
    """

    ALLOW_SELECT = False

    BINDINGS: ClassVar[list[BindingType]] = [
        ("h,left_square_bracket", "pan_horizontal(-16)", ""),
        ("l,right_square_bracket", "pan_horizontal(16)", ""),
        ("H", "pan_horizontal(-40)", ""),
        ("L", "pan_horizontal(40)", ""),
    ]

    def __init__(self) -> None:
        """Initialize drag-pan state above `ScrollView`."""
        super().__init__()
        self.pan_anchor: tuple[int, int] | None = None
        self.pan_scroll_start: tuple[float, float] = (0.0, 0.0)
        self.pan_active = False
        self.pan_suppress_click = False

    @property
    def app(self) -> WorkProgressApp:
        """Return the owning `WorkProgressApp` instance."""
        return cast("WorkProgressApp", super().app)

    def pan_horizontal_by(self, delta_x: int) -> bool:
        """Scroll horizontally by `delta_x` cells immediately when horizontal overflow exists."""
        if self.max_scroll_x <= 0:
            return False
        target_x = max(0.0, min(float(self.max_scroll_x), self.scroll_x + delta_x))
        if round(target_x) == round(self.scroll_x):
            return False
        self.scroll_to(x=target_x, animate=False, immediate=True)
        return True

    def action_pan_horizontal(self, delta_x: int) -> None:
        """Pan the viewport horizontally via `h`/`l` or `[`/`]` without changing node selection."""
        self.pan_horizontal_by(delta_x)

    def pointer_inside_canvas(self, event: events.MouseEvent) -> bool:
        """Return whether `event`'s screen coordinates fall inside this canvas viewport."""
        return self.region.contains(event.screen_x, event.screen_y)

    def cancel_active_pan(self) -> None:
        """Release any latched drag-pan anchor and mouse capture immediately."""
        if self.pan_anchor is not None or self.pan_active:
            self.pan_anchor = None
            self.pan_active = False
        self.release_mouse()

    def on_blur(self, _event: events.Blur) -> None:
        """Release drag-pan state when keyboard/focus moves to another pane or modal."""
        self.cancel_active_pan()

    def swallow_outside_wheel_if_captured(self, event: events.MouseEvent) -> bool:
        """Return True when pointer is outside this canvas (releasing any latched drag pan)."""
        if self.pointer_inside_canvas(event):
            return False
        if self.pan_active or self.pan_anchor is not None:
            self.cancel_active_pan()
            event.prevent_default()
            event.stop()
        return True

    def on_mouse_scroll_left(self, event: events.MouseScrollLeft) -> None:
        """Scroll left crisply on two-finger horizontal trackpad swipes inside this canvas."""
        if self.swallow_outside_wheel_if_captured(event):
            return
        if self.allow_horizontal_scroll and self.pan_horizontal_by(-HORIZONTAL_WHEEL_CELLS):
            event.prevent_default()
            event.stop()

    def on_mouse_scroll_right(self, event: events.MouseScrollRight) -> None:
        """Scroll right crisply on two-finger horizontal trackpad swipes inside this canvas."""
        if self.swallow_outside_wheel_if_captured(event):
            return
        if self.allow_horizontal_scroll and self.pan_horizontal_by(HORIZONTAL_WHEEL_CELLS):
            event.prevent_default()
            event.stop()

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        """Pan left when modifiers are held or when the canvas only overflows horizontally."""
        if self.swallow_outside_wheel_if_captured(event):
            return
        if self.allow_horizontal_scroll and (
            event.shift
            or event.ctrl
            or event.meta
            or (self.max_scroll_y <= 0 and self.max_scroll_x > 0)
        ):
            if self.pan_horizontal_by(-HORIZONTAL_WHEEL_CELLS):
                event.prevent_default()
            event.stop()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        """Pan right when modifiers are held or when the canvas only overflows horizontally."""
        if self.swallow_outside_wheel_if_captured(event):
            return
        if self.allow_horizontal_scroll and (
            event.shift
            or event.ctrl
            or event.meta
            or (self.max_scroll_y <= 0 and self.max_scroll_x > 0)
        ):
            if self.pan_horizontal_by(HORIZONTAL_WHEEL_CELLS):
                event.prevent_default()
            event.stop()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        """Arm 2D click-and-drag panning when pressing left button inside the content area."""
        if event.button != 1:
            return
        content = self.scrollable_content_region
        if event.x >= content.width or event.y >= content.height:
            return
        self.pan_anchor = (event.screen_x, event.screen_y)
        self.pan_scroll_start = (self.scroll_x, self.scroll_y)
        self.pan_active = False
        self.pan_suppress_click = False
        self.capture_mouse()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        """Pan `(scroll_x, scroll_y)` smoothly once pointer drag exceeds click jitter."""
        if self.pan_anchor is None:
            return
        if event.button == 0 and not self.pan_active:
            return
        dx = event.screen_x - self.pan_anchor[0]
        dy = event.screen_y - self.pan_anchor[1]
        if not self.pan_active and abs(dx) < 2 and abs(dy) < 1:
            return
        self.pan_active = True
        target_x = max(0.0, min(float(self.max_scroll_x), self.pan_scroll_start[0] - dx))
        target_y = max(0.0, min(float(self.max_scroll_y), self.pan_scroll_start[1] - dy))
        self.scroll_to(x=target_x, y=target_y, animate=False, immediate=True)
        event.prevent_default()
        event.stop()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        """Release mouse capture and suppress synthetic click selection after an active drag pan."""
        if self.pan_anchor is None:
            return
        was_panning = self.pan_active
        self.cancel_active_pan()
        if was_panning:
            self.pan_suppress_click = True
            event.prevent_default()
            event.stop()


class ExplorationGraph(CanvasPanScrollView):
    """Virtualized scrollable canvas rendering the exploration DAG and Watchdog report chain.

    Mounted inside `WorkProgressApp`. Uses Textual's line-virtualized `ScrollView` (`render_line`)
    with cached `Strip`s per row, pre-baked card comet/spinner frames, and viewport culling so
    animation ticks run in O(visible_viewport_rows) regardless of total node count.
    """

    class Selected(Message):
        """Posted when the operator selects an exploration or Watchdog node via keys or mouse."""

        def __init__(self, item: GraphNode) -> None:
            """Bind the newly selected `ExplorationItem` or Watchdog `Path`."""
            super().__init__()
            self.item = item

    DEFAULT_CSS = """
    ExplorationGraph { height: 1fr; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        *CanvasPanScrollView.BINDINGS,
        *((key, f"move_node('{key}')", "") for key in ("left", "right", "up", "down")),
        ("enter", "activate_selected", ""),
        ("minus", "app.zoom_graph(-1)", ""),
        ("plus,equals_sign", "app.zoom_graph(1)", ""),
        ("0", "app.zoom_graph(0)", ""),
    ]
    ZOOM_LEVELS = (50, 75, 100, 125, 150)

    def __init__(self) -> None:
        """Initialize empty canvas buffers, Strip row cache, and paused animation state."""
        super().__init__()
        self.canvas_surface = CanvasSurfaceProxy(self)
        self.selected: GraphNode | None = None
        self.zoom_percent = 100
        self.node_regions: dict[Region, GraphNode] = {}
        self.canvas_width = 0
        self.canvas_height = 0
        self.edge_bits: dict[tuple[int, int], int] = {}
        self.junction_cells: set[tuple[int, int]] = set()
        self.bridge_cells: dict[tuple[int, int], str] = {}
        self.cell_lineages: dict[tuple[int, int], set[tuple[str, str]]] = defaultdict(set)
        self.cell_bit_lineages: dict[tuple[int, int, int], set[tuple[str, str]]] = defaultdict(set)
        self.node_wire_rows: dict[str, set[int]] = defaultdict(set)
        self.edge_arrows: set[tuple[int, int]] = set()
        self.node_boxes: dict[tuple[int, int], tuple[int, Text]] = {}
        self.cards: list[RenderedCard] = []
        self.active_nodes: list[RenderedCard] = []
        self.canvas_rows: list[Text] = []
        self.row_strips: list[Strip | None] = []
        self.initial_viewport_centered = False
        self.anim_tick = 0
        self.anim_timer: Timer | None = None

    def on_mount(self) -> None:
        """Create the paused animation timer resumed only while active nodes are visible."""
        super().on_mount()
        self.anim_timer = self.set_interval(
            ANIMATION_INTERVAL_SECONDS, self.advance_animation, pause=True
        )
        self.sync_animation_timer()

    def show_items(
        self,
        items: list[ExplorationItem],
        selected: GraphNode | None = None,
        hidden=frozenset(),
        watchdog_reports: Sequence[Path] = (),
    ) -> None:
        """Compute parent-aligned DAG geometry, rasterize orthogonal arrows, and render cards.

        Called by `WorkProgressApp.redraw()`. Caches `RenderedCard` entries and `self.canvas_rows`
        so `update_selection()` and `advance_animation()` touch only the rows whose boxes changed.

        Rendering & animation pipeline:
            `layout(items, hidden)` (shared `(parent, depth)` skip trunks + barycenter ordering)
                --> resolve per-column elastic `column_widths` (`[box_width .. max_box_width]`)
                --> assign departure channels & multi-parent `merge_x` collectors (`╮ / ├► / ╯`)
                --> rasterize `┄ #parent ┄` skip bridges, orthogonal connectors, and `╪` crossings
                --> build structured exploration cards & Watchdog chain cards
                --> `sync_animation_timer()` --> rebuild `canvas_rows` --> `flush_canvas`
        """
        old_size = (self.canvas_width, self.canvas_height)
        scale = self.zoom_percent / 100
        is_mini = self.zoom_percent <= 50
        is_compact = self.zoom_percent < 100
        min_box_width = self.box_width
        max_box_width = self.max_box_width
        # Leave room for edge lanes, merge collectors, and arrowheads at compact zooms.
        gutter_width = 7 if is_mini else (9 if is_compact else max(7, round(GUTTER_WIDTH * scale)))
        column_step = min_box_width + gutter_width
        card_height = 3 if is_mini else (4 if is_compact else max(4, round(CARD_HEIGHT * scale)))
        watchdog_box_width = max(18, round(WATCHDOG_BOX_WIDTH * scale))
        watchdog_gutter = 4 if is_mini else max(5, round(WATCHDOG_GUTTER_WIDTH * scale))
        watchdog_height = WATCHDOG_CARD_HEIGHT
        row_gap = 1 if scale <= 1 else max(1, round(ROW_GAP * scale))
        by_id = {item.exploration_id: item for item in items if item.exploration_id is not None}
        statuses: dict[str, DisplayStatus] = {
            key: self.app.display_status(item) for key, item in by_id.items()
        }
        styles = {
            key: (
                STATUS_STYLES[status][0],
                resolve_node_display_color(
                    by_id.get(key),
                    status,
                    baselines=self.app.baselines,
                    items_by_id=by_id,
                ),
            )
            for key, status in statuses.items()
        }
        self.selected = selected
        selected_id = selected.exploration_id if isinstance(selected, ExplorationItem) else None
        selected_report = selected if isinstance(selected, Path) else None
        live = self.app.show_live_progress
        provisional_rows_by_key: dict[str, tuple[tuple[str, str], ...]] = {
            key: self.zoom_card_body_rows(item, statuses.get(key), box_width=max_box_width)
            for key, item in by_id.items()
            if key is not None
        }
        base_positions, edges, heights, _, depths, edge_lineages = layout(
            items,
            hidden,
            body_row_counts={key: len(rows) for key, rows in provisional_rows_by_key.items()},
            column_step=column_step,
            card_height=card_height,
            row_gap=row_gap,
        )

        # Resolve per-column elastic widths bounded to `[min_box_width, max_box_width]`.
        column_widths: dict[int, int] = defaultdict(lambda: min_box_width)
        if base_positions:
            for key in base_positions:
                depth = depths[key]
                if not isinstance(key, str) or is_mini or min_box_width >= max_box_width:
                    column_widths[depth] = max(column_widths[depth], min_box_width)
                    continue
                item = by_id.get(key)
                status = statuses.get(key)
                subtitle, _ = styles.get(key, ("External reference", "default"))
                glyph = STATUS_GLYPHS.get(status, "◦") if status is not None else "◦"
                label = (
                    self.app.exploration_status_label(status, item)
                    if status is not None
                    else self.app.tr(subtitle)
                )
                status_label = format_status_with_duration(
                    label,
                    item,
                    None if self.app.inactive_exploration_label(status, item) else status,
                    reused_label=self.app.tr("Reused"),
                    active_seconds=(
                        self.app.usage_summary.active_seconds
                        if live
                        or (item is not None and item.active_work_started_at_seconds is not None)
                        else None
                    ),
                )
                lineage_tag, _ = self.lineage_badge(
                    key,
                    item,
                    status_label=status_label,
                    glyph=glyph,
                    box_width=max_box_width,
                )
                owner_tag = (
                    compact_node_owner_badge(
                        self.app,
                        item,
                        max_cells=max(12, max_box_width - 6),
                    )
                    if item is not None
                    else ""
                )
                natural_w = measure_card_natural_width(
                    id_prefix=f"#{key}",
                    title=item.name if item else "",
                    status_glyph=glyph,
                    status_label=status_label,
                    lineage_tag=lineage_tag,
                    owner_tag=owner_tag,
                    body_rows=provisional_rows_by_key.get(key, ()),
                    min_width=min_box_width,
                    max_width=max_box_width,
                )
                column_widths[depth] = max(column_widths[depth], natural_w)

            max_depth = max(depths.values())
            column_x: dict[int, int] = {}
            cursor_x = CANVAS_PAD_X
            for depth in range(max_depth + 1):
                col_w = column_widths[depth]
                column_x[depth] = cursor_x
                cursor_x += col_w + gutter_width
            positions = {key: (column_x[depths[key]], y) for key, (_, y) in base_positions.items()}
        else:
            positions = base_positions

        body_rows_by_key: dict[str, tuple[tuple[str, str], ...]] = {
            key: (
                provisional_rows_by_key[key]
                if key not in depths or column_widths[depths[key]] >= max_box_width
                else self.zoom_card_body_rows(
                    item,
                    statuses.get(key),
                    box_width=column_widths[depths[key]],
                )
            )
            for key, item in by_id.items()
            if key is not None
        }

        incoming: dict[str, list[object]] = defaultdict(list)
        for source, target in edges:
            if isinstance(target, str):
                incoming[target].append(source)
        for sources in incoming.values():
            sources.sort(key=lambda source: node_midpoint(positions[source][1], heights[source]))

        column_sources: dict[int, list[object]] = defaultdict(list)
        for source, _ in edges:
            source_x = positions[source][0]
            if source not in column_sources[source_x]:
                column_sources[source_x].append(source)
        source_channels: dict[tuple[int, object], int] = {}
        usable_channels = max(1, gutter_width - 5)
        for source_x, group in column_sources.items():
            ordered = sorted(group, key=lambda key: node_midpoint(positions[key][1], heights[key]))
            start_lane = max(0, (usable_channels - min(len(ordered), usable_channels)) // 2)
            for index, source in enumerate(ordered):
                source_channels[source_x, source] = (start_lane + index) % usable_channels

        self.edge_bits = {}
        self.junction_cells = set()
        self.bridge_cells = {}
        self.cell_lineages = defaultdict(set)
        self.cell_bit_lineages = defaultdict(set)
        self.node_wire_rows = defaultdict(set)
        self.edge_arrows = set()
        self.node_boxes = {}
        self.cards = []
        self.active_nodes = []
        self.node_regions = {}

        waypoint_lineages: dict[tuple[str, int], set[tuple[str, str]]] = defaultdict(set)
        for (source, target), pairs in edge_lineages.items():
            if isinstance(source, tuple):
                waypoint_lineages[source].update(pairs)
            if isinstance(target, tuple):
                waypoint_lineages[target].update(pairs)

        # Stage 1: Rasterize labeled `┄ #parent ┄` bridges across skipped intermediate columns.
        for key, (wx, wy) in positions.items():
            if isinstance(key, tuple):
                parent_id = str(key[0])
                pairs = waypoint_lineages.get(key, set())
                self.draw_skip_level_bridge(
                    wx,
                    wy,
                    parent_id,
                    pairs,
                    box_width=column_widths[depths[key]],
                )

        # Stage 2: Rasterize single-parent arrows and multi-parent `╮ / ├► / ╯` merge collectors.
        for source, target in edges:
            if isinstance(target, str):
                continue
            source_x, source_y = positions[source]
            target_x, target_y = positions[target]
            start_x = source_x + column_widths[depths[source]]
            start_y = node_midpoint(source_y, heights[source])
            mid_x = start_x + 1 + source_channels[source_x, source]
            self.draw_routed_edge(
                (start_x, start_y),
                (target_x - 1, target_y),
                mid_x,
                edge_lineages.get((source, target), set()),
            )

        for target, sources in incoming.items():
            target_x, target_y = positions[target]
            target_h = heights[target]
            center_y = node_midpoint(target_y, target_h)
            arrow_x = target_x - 2
            if len(sources) == 1:
                source = sources[0]
                source_x, source_y = positions[source]
                start_x = source_x + column_widths[depths[source]]
                start_y = node_midpoint(source_y, heights[source])
                mid_x = start_x + 1 + source_channels[source_x, source]
                pairs = edge_lineages.get((source, target), set())
                self.edge_arrows.add((arrow_x, center_y))
                self.record_cell_lineages(arrow_x, center_y, pairs)
                self.draw_routed_edge((start_x, start_y), (arrow_x - 1, center_y), mid_x, pairs)
                continue

            merge_x = target_x - 3
            branch_rows = merge_branch_rows(target_y, target_h, len(sources))
            merged_pairs: set[tuple[str, str]] = set()
            for attach_y, source in zip(branch_rows, sources, strict=True):
                source_x, source_y = positions[source]
                start_x = source_x + column_widths[depths[source]]
                start_y = node_midpoint(source_y, heights[source])
                mid_x = start_x + 1 + source_channels[source_x, source]
                pairs = edge_lineages.get((source, target), set())
                merged_pairs.update(pairs)
                self.draw_routed_edge((start_x, start_y), (merge_x - 1, attach_y), mid_x, pairs)
                self.add_edge_bits(merge_x, attach_y, LINE_LEFT, pairs)
                self.junction_cells.add((merge_x, attach_y))
                if attach_y != center_y:
                    step = 1 if center_y > attach_y else -1
                    out_bit = LINE_DOWN if step > 0 else LINE_UP
                    in_bit = LINE_UP if step > 0 else LINE_DOWN
                    for y in range(attach_y, center_y, step):
                        self.add_edge_bits(merge_x, y, out_bit, pairs)
                        self.add_edge_bits(merge_x, y + step, in_bit, pairs)
                self.add_edge_bits(merge_x, center_y, LINE_RIGHT, pairs)
            self.junction_cells.add((merge_x, center_y))
            self.edge_arrows.add((arrow_x, center_y))
            self.record_cell_lineages(arrow_x, center_y, merged_pairs)

        # Stage 3: Build exploration node cards and register active animation targets.
        for key, (x, y) in positions.items():
            if not isinstance(key, str):
                continue
            item = by_id.get(key)
            height = heights[key]
            card_width = column_widths[depths[key]]
            if item:
                self.node_regions[Region(x, y, card_width, height)] = item
            status = statuses.get(key)
            subtitle, color = styles.get(key, ("External reference", "default"))
            is_selected = key == selected_id
            working = (
                live
                and item is not None
                and not item.branch_stop_reason
                and status in ACTIVE_STATUSES
            )
            muted = status == "retired"
            glyph = STATUS_GLYPHS.get(status, "◦") if status is not None else "◦"
            label = (
                self.app.exploration_status_label(status, item)
                if status is not None
                else self.app.tr(subtitle)
            )
            status_label = format_status_with_duration(
                label,
                item,
                None if self.app.inactive_exploration_label(status, item) else status,
                reused_label=self.app.tr("Reused"),
                active_seconds=(
                    self.app.usage_summary.active_seconds
                    if live
                    or (item is not None and item.active_work_started_at_seconds is not None)
                    else None
                ),
            )
            lineage_tag, lineage_style = self.lineage_badge(
                key,
                item,
                status_label=status_label,
                glyph=glyph,
                box_width=card_width,
            )
            body_rows = body_rows_by_key.get(key, ())
            header_left = ""
            header_right = ""
            header_right_style = "dim"
            if is_mini:
                header_left, header_right, header_right_style = self.mini_card_rails(
                    key, item, status=status, status_label=label, glyph=glyph
                )
            elif item is not None:
                owner_tag = compact_node_owner_badge(
                    self.app,
                    item,
                    max_cells=max(12, card_width - 6),
                )
                if owner_tag:
                    header_right = owner_tag
                    header_right_style = "dim"
            card = RenderedCard(
                node=item,
                x=x,
                y=y,
                height=height,
                selected=is_selected,
                color=color,
                muted=muted,
                id_prefix=f"#{key}",
                title=item.name if item else "",
                status_label=status_label,
                status_glyph=glyph,
                lineage_tag=lineage_tag,
                lineage_style=lineage_style,
                body_rows=body_rows,
                working=working,
                width=card_width,
                mini=is_mini,
                header_left=header_left,
                header_right=header_right,
                header_right_style=header_right_style,
            )
            self.cards.append(card)
            if working:
                self.active_nodes.append(card)
            self.paint_card(card)

        dag_width = max(
            (x + column_widths[depths[key]] + CANVAS_PAD_X for key, (x, _) in positions.items()),
            default=0,
        )
        dag_bottom = max(
            (y + heights[key] for key, (_, y) in positions.items()),
            default=0,
        )

        # Stage 4: Append compact wrapped `Watchdog` review grid bounded to the DAG span.
        watchdog_width = 0
        total_height = dag_bottom + (CANVAS_PAD_Y if dag_bottom else 0)
        if watchdog_reports:
            chain_y = dag_bottom + 2 if dag_bottom else CANVAS_PAD_Y
            wd_x0 = CANVAS_PAD_X + 3
            wd_step = watchdog_box_width + watchdog_gutter
            wd_row_step = watchdog_height + 2
            min_two_col_span = wd_x0 + 2 * watchdog_box_width + watchdog_gutter + CANVAS_PAD_X + 2
            if dag_width > 0:
                target_span = max(dag_width, min_two_col_span)
            else:
                view_w = self.scrollable_content_region.width or self.size.width
                target_span = max(view_w, wd_x0 + 4 * wd_step - watchdog_gutter + CANVAS_PAD_X + 2)
            usable_span = max(watchdog_box_width, target_span - wd_x0 - CANVAS_PAD_X - 2)
            wd_cols = max(2, (usable_span + watchdog_gutter) // wd_step)

            prev_card_right = 0
            prev_row_y = chain_y
            for index, report_path in enumerate(watchdog_reports):
                row_idx, col_idx = divmod(index, wd_cols)
                x = wd_x0 + col_idx * wd_step
                row_y = chain_y + row_idx * wd_row_step
                number = index + 1
                is_selected = report_path == selected_report
                card = RenderedCard(
                    node=report_path,
                    x=x,
                    y=row_y,
                    height=watchdog_height,
                    selected=is_selected,
                    color=COLOR_SKY,
                    muted=False,
                    id_prefix="",
                    title=self.app.tr("Watchdog #{number}").format(number=number),
                    status_label=self.app.tr("Review #{number}").format(number=number),
                    status_glyph="✓",
                    lineage_tag=self.app.tr("Published"),
                    lineage_style="dim",
                    body_rows=(),
                    working=False,
                    width=watchdog_box_width,
                    mini=True,
                    header_left="✓",
                    header_right="",
                    header_right_style="dim",
                )
                self.cards.append(card)
                self.paint_card(card)
                self.node_regions[Region(x, row_y, watchdog_box_width, watchdog_height)] = (
                    report_path
                )
                wire_y = node_midpoint(row_y, watchdog_height)
                if col_idx > 0:
                    prev_end = x - watchdog_gutter
                    arrow_x = x - 2
                    self.edge_arrows.add((arrow_x, wire_y))
                    self.draw_routed_edge(
                        (prev_end, wire_y),
                        (arrow_x - 1, wire_y),
                        prev_end + 2,
                        set(),
                    )
                elif index > 0:
                    prev_wire_y = node_midpoint(prev_row_y, watchdog_height)
                    gap_y = prev_row_y + watchdog_height
                    turn_right_x = prev_card_right + 1
                    turn_left_x = wd_x0 - 4
                    arrow_x = x - 2
                    self.add_edge_bits(prev_card_right, prev_wire_y, LINE_LEFT | LINE_RIGHT, set())
                    self.add_edge_bits(turn_right_x, prev_wire_y, LINE_LEFT | LINE_DOWN, set())
                    self.junction_cells.add((turn_right_x, prev_wire_y))
                    for wy in range(prev_wire_y + 1, gap_y):
                        self.add_edge_bits(turn_right_x, wy, LINE_UP | LINE_DOWN, set())
                    self.add_edge_bits(turn_right_x, gap_y, LINE_LEFT | LINE_UP, set())
                    self.junction_cells.add((turn_right_x, gap_y))
                    for wx in range(turn_left_x + 1, turn_right_x):
                        self.add_edge_bits(wx, gap_y, LINE_LEFT | LINE_RIGHT, set())
                    self.add_edge_bits(turn_left_x, gap_y, LINE_RIGHT | LINE_DOWN, set())
                    self.junction_cells.add((turn_left_x, gap_y))
                    for wy in range(gap_y + 1, wire_y):
                        self.add_edge_bits(turn_left_x, wy, LINE_UP | LINE_DOWN, set())
                    self.add_edge_bits(turn_left_x, wire_y, LINE_RIGHT | LINE_UP, set())
                    self.junction_cells.add((turn_left_x, wire_y))
                    for wx in range(turn_left_x + 1, arrow_x):
                        self.add_edge_bits(wx, wire_y, LINE_LEFT | LINE_RIGHT, set())
                    self.edge_arrows.add((arrow_x, wire_y))
                prev_card_right = x + watchdog_box_width
                prev_row_y = row_y

            used_cols = min(len(watchdog_reports), wd_cols)
            num_rows = (len(watchdog_reports) + wd_cols - 1) // wd_cols
            wrap_pad = 2 if num_rows > 1 else 0
            watchdog_width = (
                wd_x0 + (used_cols - 1) * wd_step + watchdog_box_width + wrap_pad + CANVAS_PAD_X
            )
            total_height = chain_y + (num_rows - 1) * wd_row_step + watchdog_height + CANVAS_PAD_Y

        self.canvas_width = max(dag_width, watchdog_width)
        self.canvas_height = total_height
        self.canvas_rows = [self.build_canvas_row(y) for y in range(self.canvas_height)]
        self.sync_animation_timer()
        self.flush_canvas(layout_changed=(self.canvas_width, self.canvas_height) != old_size)

    def update_selection(self, selected: GraphNode | None) -> None:
        """Update deselected/selected card borders and connected lineage wires without re-layout."""
        old_id = (
            self.selected.exploration_id if isinstance(self.selected, ExplorationItem) else None
        )
        new_id = selected.exploration_id if isinstance(selected, ExplorationItem) else None
        self.selected = selected
        dirty_rows: set[int] = set()
        if old_id != new_id:
            if old_id is not None:
                dirty_rows.update(self.node_wire_rows.get(old_id, ()))
            if new_id is not None:
                dirty_rows.update(self.node_wire_rows.get(new_id, ()))
        for card in self.cards:
            should_select = card.node is not None and nodes_equal(card.node, selected)
            if card.selected != should_select:
                card.selected = should_select
                card.baked = None
                self.paint_card(card)
                dirty_rows.update(range(card.y, card.y + card.height))
        if not dirty_rows:
            return
        for row_y in dirty_rows:
            if 0 <= row_y < len(self.canvas_rows):
                self.canvas_rows[row_y] = self.build_canvas_row(row_y)
                if row_y < len(self.row_strips):
                    self.row_strips[row_y] = None
        self.refresh()

    def paint_card(self, card: RenderedCard) -> None:
        """Rasterize `card`'s pre-baked box rows into `self.node_boxes` in O(1)."""
        if card.baked is None:
            card.baked = bake_node_card(card)
        tick = self.anim_tick if card.working else None
        card.painted_tick = tick
        for offset, line in enumerate(card.baked.frame(tick)):
            self.node_boxes[card.x, card.y + offset] = (card.width, line)

    def sync_animation_timer(self) -> None:
        """Run the 14.3 FPS animation timer only while viewed locally by an active terminal client."""
        if self.anim_timer is None:
            return
        if (
            self.active_nodes
            and self.display
            and getattr(self.app, "viewer_active", True)
            and not getattr(self.app, "ssh_pty_viewer_active", False)
        ):
            self.anim_timer.resume()
        else:
            self.anim_timer.pause()

    def vertical_pad_offset(self) -> int:
        """Center small canvases vertically inside the viewport when no vertical scroll is needed."""
        view_h = self.scrollable_content_region.height
        if view_h > self.canvas_height > 0:
            return (view_h - self.canvas_height) // 2
        return 0

    def visible_doc_range(self) -> tuple[int, int]:
        """Return `[doc_top, doc_bottom)` currently visible inside the scroll viewport."""
        view_h = max(1, self.scrollable_content_region.height or self.size.height)
        v_pad = self.vertical_pad_offset()
        doc_top = max(0, int(self.scroll_offset.y) - v_pad)
        doc_bottom = min(self.canvas_height, doc_top + view_h + 1)
        return doc_top, doc_bottom

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Sync any newly scrolled-into-view active cards to `self.anim_tick` before drawing."""
        if self.active_nodes and round(old_value) != round(new_value):
            doc_top, doc_bottom = self.visible_doc_range()
            for card in self.active_nodes:
                if (
                    card.working
                    and card.painted_tick != self.anim_tick
                    and card.y + card.height > doc_top
                    and card.y < doc_bottom
                ):
                    self.paint_card(card)
                    for row_y in range(
                        max(0, card.y), min(len(self.canvas_rows), card.y + card.height)
                    ):
                        self.canvas_rows[row_y] = self.build_canvas_row(row_y)
                        if row_y < len(self.row_strips):
                            self.row_strips[row_y] = None
        super().watch_scroll_y(old_value, new_value)

    def advance_animation(self) -> None:
        """Advance pre-baked comets and spinners ONLY on cards inside the visible viewport."""
        if (
            not self.active_nodes
            or not self.display
            or not getattr(self.app, "viewer_active", True)
            or getattr(self.app, "ssh_pty_viewer_active", False)
        ):
            if self.anim_timer is not None:
                self.anim_timer.pause()
            return
        if not self.is_mounted or not self.is_on_screen:
            return
        if not self.app.show_live_progress:
            for card in self.active_nodes:
                card.working = False
                card.baked = None
                self.paint_card(card)
                for row_y in range(
                    max(0, card.y), min(len(self.canvas_rows), card.y + card.height)
                ):
                    self.canvas_rows[row_y] = self.build_canvas_row(row_y)
                    if row_y < len(self.row_strips):
                        self.row_strips[row_y] = None
            self.active_nodes.clear()
            self.sync_animation_timer()
            self.refresh()
            return

        self.anim_tick += 1
        doc_top, doc_bottom = self.visible_doc_range()
        dirty_min: int | None = None
        dirty_max = -1
        for card in self.active_nodes:
            if card.y + card.height <= doc_top or card.y >= doc_bottom:
                continue
            self.paint_card(card)
            r0 = max(doc_top, card.y)
            r1 = min(doc_bottom, card.y + card.height)
            for row_y in range(r0, r1):
                if 0 <= row_y < len(self.canvas_rows):
                    self.canvas_rows[row_y] = self.build_canvas_row(row_y)
                    if row_y < len(self.row_strips):
                        self.row_strips[row_y] = None
            if dirty_min is None or r0 < dirty_min:
                dirty_min = r0
            dirty_max = max(dirty_max, r1)
        if dirty_min is not None and dirty_max > dirty_min:
            v_pad = self.vertical_pad_offset()
            screen_y = dirty_min + v_pad - int(self.scroll_offset.y)
            self.refresh(Region(0, max(0, screen_y), self.size.width, dirty_max - dirty_min))

    def record_cell_lineages(
        self,
        x: int,
        y: int,
        pairs: set[tuple[str, str]],
    ) -> None:
        """Bind `(parent_id, child_id)` lineages on `(x, y)` for interactive selection highlights."""
        if not pairs:
            return
        self.cell_lineages[x, y].update(pairs)
        for parent_id, child_id in pairs:
            self.node_wire_rows[parent_id].add(y)
            self.node_wire_rows[child_id].add(y)

    def add_edge_bits(
        self,
        x: int,
        y: int,
        mask: int,
        pairs: set[tuple[str, str]],
    ) -> None:
        """Record directional box-drawing bits (`LINE_LEFT`/`RIGHT`/`UP`/`DOWN`) and per-bit lineages."""
        self.edge_bits[x, y] = self.edge_bits.get((x, y), 0) | mask
        if pairs:
            for bit in (LINE_LEFT, LINE_RIGHT, LINE_UP, LINE_DOWN):
                if mask & bit:
                    self.cell_bit_lineages[x, y, bit].update(pairs)
            self.record_cell_lineages(x, y, pairs)

    def draw_skip_level_bridge(
        self,
        x0: int,
        y: int,
        parent_id: str,
        pairs: set[tuple[str, str]],
        *,
        box_width: int | None = None,
    ) -> None:
        """Draw a `┄┄┄ #parent ┄┄┄` pass-through bridge across a skipped intermediate column."""
        resolved_width = box_width if box_width is not None else self.box_width
        max_tag = resolved_width - 6
        raw_tag = f"#{parent_id}"
        if len(raw_tag) > max_tag:
            raw_tag = raw_tag[: max_tag - 1] + "…"
        tag = f" {raw_tag} "
        left_pad = (resolved_width - len(tag)) // 2
        right_pad = resolved_width - len(tag) - left_pad
        bridge = (SKIP_RAIL_GLYPH * left_pad) + tag + (SKIP_RAIL_GLYPH * right_pad)
        for offset, ch in enumerate(bridge):
            cx = x0 + offset
            self.bridge_cells[cx, y] = ch
            self.record_cell_lineages(cx, y, pairs)

    def draw_routed_edge(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        mid_x: int,
        pairs: set[tuple[str, str]],
    ) -> None:
        """Route `(x0, y0) -> (mid_x, y0) -> (mid_x, y1) -> (x1, y1)` tracking junctions vs crossings."""
        x0, y0 = start
        x1, y1 = end
        if x1 < x0:
            return
        if y0 == y1:
            for x in range(x0, x1 + 1):
                self.add_edge_bits(x, y0, LINE_LEFT | LINE_RIGHT, pairs)
            return
        pivot_x = max(x0, min(x1, mid_x))
        self.add_edge_bits(x0, y0, LINE_LEFT, pairs)
        for x in range(x0, pivot_x):
            self.add_edge_bits(x, y0, LINE_RIGHT, pairs)
            self.add_edge_bits(x + 1, y0, LINE_LEFT, pairs)
        self.junction_cells.add((pivot_x, y0))
        step = 1 if y1 > y0 else -1
        out_bit = LINE_DOWN if step > 0 else LINE_UP
        in_bit = LINE_UP if step > 0 else LINE_DOWN
        for y in range(y0, y1, step):
            self.add_edge_bits(pivot_x, y, out_bit, pairs)
            self.add_edge_bits(pivot_x, y + step, in_bit, pairs)
        self.junction_cells.add((pivot_x, y1))
        for x in range(pivot_x, x1):
            self.add_edge_bits(x, y1, LINE_RIGHT, pairs)
            self.add_edge_bits(x + 1, y1, LINE_LEFT, pairs)
        self.add_edge_bits(x1, y1, LINE_RIGHT, pairs)

    def lineage_style_for(
        self,
        pairs: set[tuple[str, str]] | None,
        selected_id: str | None,
    ) -> str:
        """Return semantic wire style: bold blue for incoming parents, sky for outgoing children."""
        if selected_id and pairs:
            if any(child == selected_id for _, child in pairs):
                return f"bold {COLOR_BLUE}"
            if any(parent == selected_id for parent, _ in pairs):
                return COLOR_SKY
        return EDGE_STYLE

    def resolve_edge_cell(
        self,
        x: int,
        y: int,
        selected_id: str | None,
    ) -> tuple[str, str | None]:
        """Resolve `(glyph, style)` for canvas cell `(x, y)` using directional bit-level selection."""
        if (x, y) in self.edge_arrows:
            return (
                ARROWHEAD,
                self.lineage_style_for(self.cell_lineages.get((x, y)), selected_id),
            )
        if (bridge_ch := self.bridge_cells.get((x, y))) is not None:
            return (
                bridge_ch,
                self.lineage_style_for(self.cell_lineages.get((x, y)), selected_id),
            )
        total_mask = self.edge_bits.get((x, y), 0)
        if not total_mask:
            return (" ", None)
        if selected_id:
            in_mask = 0
            out_mask = 0
            for bit in (LINE_LEFT, LINE_RIGHT, LINE_UP, LINE_DOWN):
                bit_pairs = self.cell_bit_lineages.get((x, y, bit))
                if not bit_pairs:
                    continue
                if any(child == selected_id for _, child in bit_pairs):
                    in_mask |= bit
                if any(parent == selected_id for parent, _ in bit_pairs):
                    out_mask |= bit
            if in_mask:
                return (BOX_LINE_GLYPHS.get(in_mask, "─"), f"bold {COLOR_BLUE}")
            if out_mask:
                return (BOX_LINE_GLYPHS.get(out_mask, "─"), COLOR_SKY)
        has_h = bool(total_mask & (LINE_LEFT | LINE_RIGHT))
        has_v = bool(total_mask & (LINE_UP | LINE_DOWN))
        if has_h and has_v and (x, y) not in self.junction_cells:
            return (BRIDGE_CROSS_GLYPH, EDGE_STYLE)
        return (BOX_LINE_GLYPHS.get(total_mask, " "), EDGE_STYLE)

    def build_canvas_row(self, y: int) -> Text:
        """Compose horizontal canvas row `y`, coalescing adjacent edge/space runs to minimize Spans."""
        selected_id = (
            self.selected.exploration_id if isinstance(self.selected, ExplorationItem) else None
        )
        row = Text(no_wrap=True)
        run_chars: list[str] = []
        run_style: str | None = None
        x = 0
        while x < self.canvas_width:
            box_entry = self.node_boxes.get((x, y))
            if box_entry is not None:
                if run_chars:
                    row.append("".join(run_chars), style=run_style)
                    run_chars.clear()
                    run_style = None
                card_width, box_line = box_entry
                row.append_text(box_line)
                x += card_width
                continue
            char, style = self.resolve_edge_cell(x, y, selected_id)
            if style != run_style and run_chars:
                row.append("".join(run_chars), style=run_style)
                run_chars.clear()
            run_style = style
            run_chars.append(char)
            x += 1
        if run_chars:
            row.append("".join(run_chars), style=run_style)
        return row

    def render_line(self, y: int) -> Strip:
        """Render visible viewport row `y` from cached `Strip`s in O(1)."""
        view_w = self.scrollable_content_region.width
        if view_w <= 0 or not self.canvas_rows:
            return Strip.blank(max(0, view_w), self.rich_style)
        scroll_x, scroll_y = self.scroll_offset
        doc_y = scroll_y + y - self.vertical_pad_offset()
        if doc_y < 0 or doc_y >= self.canvas_height:
            return Strip.blank(view_w, self.rich_style)
        strip = self.row_strips[doc_y]
        if strip is None:
            segments = list(self.canvas_rows[doc_y].render(self.app.console))
            strip = Strip(segments, self.canvas_width)
            self.row_strips[doc_y] = strip
        cropped = strip.crop(scroll_x, scroll_x + view_w)
        if cropped.cell_length < view_w:
            cropped = cropped.extend_cell_length(view_w, self.rich_style)
        return cropped.apply_style(self.rich_style)

    def flush_canvas(self, *, layout_changed: bool) -> None:
        """Reset cached `Strip`s and update `virtual_size` when canvas dimensions change."""
        self.row_strips = [None] * len(self.canvas_rows)
        if layout_changed or self.virtual_size != Size(self.canvas_width, self.canvas_height):
            self.virtual_size = Size(self.canvas_width, self.canvas_height)
        self.refresh()

    def lineage_badge(
        self,
        key: str,
        item: ExplorationItem | None,
        *,
        status_label: str = "",
        glyph: str = "",
        box_width: int | None = None,
    ) -> tuple[str, str]:
        """Return `(badge_text, style)` showing `Baseline` on `#0` or parent `#ID`s on child nodes."""
        if self.zoom_percent <= 50:
            return ("", "dim")
        if key == BASELINE_ID:
            return (self.app.tr("Baseline"), "dim")
        if item is None or not item.parent_exploration_ids:
            return ("", "dim")
        if self.zoom_percent < 100:
            if len(item.parent_exploration_ids) <= 1:
                return ("", "dim")
            parents = item.parent_exploration_ids
            compact = (
                " ".join(f"#{pid}" for pid in parents[:3])
                if len(parents) <= 3
                else " ".join(f"#{pid}" for pid in parents[:2]) + " …"
            )
            return (compact, "dim")
        resolved_width = box_width if box_width is not None else self.box_width
        left_cells = Text(f"{glyph} {status_label}".strip(), no_wrap=True).cell_len
        max_cells = max(4, resolved_width - 4 - left_cells - 2)
        return (
            format_parent_lineage_tag(
                item.parent_exploration_ids,
                max_cells=max_cells,
                language=self.app.language,
            ),
            "dim",
        )

    def zoom_card_body_rows(
        self,
        item: ExplorationItem | None,
        status: DisplayStatus | None,
        *,
        box_width: int | None = None,
    ) -> tuple[tuple[str, str], ...]:
        """Return zoom-appropriate body rows (`0` at 50%, `0..1` at 75%, `1..3` at 100%+)."""
        if self.zoom_percent <= 50:
            return ()
        rows = self.card_body_rows(item, status, box_width=box_width)
        if self.zoom_percent < 100:
            if item is None:
                return ()
            has_signal = bool(
                (item.exploration_id and self.app.node_inner_sessions.get(item.exploration_id))
                or item.measurements
                or item.cleanup_pending
                or item.branch_stop_reason
                or (status == "experimenting" and item.estimated_seconds)
            )
            return rows[:1] if has_signal else ()
        return rows

    def mini_card_rails(
        self,
        key: str,
        item: ExplorationItem | None,
        *,
        status: DisplayStatus | None,
        status_label: str,
        glyph: str,
    ) -> tuple[str, str, str]:
        """Return `(header_left, header_right, header_right_style)` for `50%` 3-row mini cards."""
        left = f"#{key} {glyph}".strip()
        if item is None:
            return (left, "", "dim")
        if key == BASELINE_ID:
            return (left, self.app.tr("Baseline"), "dim")

        valid_measured = [
            m for m in item.measurements if m.status == "valid" and m.value is not None
        ]
        if valid_measured:
            chosen = select_card_measurements(
                valid_measured, self.app.baselines, is_baseline=False, max_rows=1
            )
            if chosen:
                lead = chosen[0]
                gain = improvement_percent(lead, self.app.baselines.get(comparison_key(lead)))
                if gain is not None:
                    if gain > 0.05:
                        delta = (
                            f"↓{format_improvement_percent(abs(gain)).lstrip('+')}"
                            if lead.direction == "lower"
                            else format_improvement_percent(gain)
                        )
                        return (left, delta, f"bold {COLOR_GREEN}")
                    if gain < -0.05:
                        delta = (
                            f"↑{format_improvement_percent(abs(gain)).lstrip('+')}"
                            if lead.direction == "lower"
                            else format_improvement_percent(gain)
                        )
                        return (left, delta, COLOR_ROSE)
                    return (left, "0%", "dim")
                return (left, format_card_metric(lead.value, lead.unit, sig_figs=3), COLOR_SKY)

        if any(m.status == "reference" and m.value is not None for m in item.measurements):
            return (left, self.app.tr("Screen"), COLOR_SKY)
        if any(m.status == "failed" for m in item.measurements):
            return (left, self.app.tr("Failed"), COLOR_ROSE)
        if len(item.parent_exploration_ids) >= 2:
            parents = item.parent_exploration_ids
            merge_tag = (
                " ".join(f"#{pid}" for pid in parents[:2])
                if len(parents) <= 2
                else f"#{parents[0]} …"
            )
            return (left, merge_tag, "dim")
        if status in ACTIVE_STATUSES or status == "queued_for_experiment":
            return (left, status_label, "dim")
        return (left, "", "dim")

    def card_footer(
        self,
        item: ExplorationItem | None,
        status: DisplayStatus | None,
    ) -> tuple[str, str]:
        """Return a 1-line summary `(text, style)` joining `card_body_rows` for overview fallbacks."""
        rows = self.card_body_rows(item, status)
        if not rows:
            return ("", "dim")
        joined = " · ".join(text for text, _ in rows if text)
        return (joined, rows[0][1])

    def card_body_rows(
        self,
        item: ExplorationItem | None,
        status: DisplayStatus | None,
        *,
        box_width: int | None = None,
    ) -> tuple[tuple[str, str], ...]:
        """Return node session binding (when present) plus up to three metric or activity lines."""
        if item is None:
            return (("", "dim"),)
        language = self.app.language
        resolved_width = box_width if box_width is not None else self.box_width
        inner_width = max(12, resolved_width - 4)
        node_sessions = (
            self.app.node_inner_sessions.get(item.exploration_id, ()) if item.exploration_id else ()
        )
        prefix_rows: tuple[tuple[str, str], ...] = (
            (
                format_node_sessions_card_row(
                    node_sessions,
                    language=language,
                    inner_width=inner_width,
                ),
            )
            if node_sessions
            else ()
        )
        detail_rows = self.card_metric_or_stage_rows(
            item,
            status,
            language=language,
            inner_width=inner_width,
            has_session_row=bool(prefix_rows),
        )
        if prefix_rows and not detail_rows:
            return prefix_rows
        return (*prefix_rows, *detail_rows)

    def card_metric_or_stage_rows(
        self,
        item: ExplorationItem,
        status: DisplayStatus | None,
        *,
        language: UiLanguage,
        inner_width: int,
        has_session_row: bool = False,
    ) -> tuple[tuple[str, str], ...]:
        """Return up to three `(row_text, style)` lines for metrics or current activity."""
        valid_measured = [
            m for m in item.measurements if m.status == "valid" and m.value is not None
        ]
        reference_measured = [
            m for m in item.measurements if m.status == "reference" and m.value is not None
        ]
        failed_count = sum(1 for m in item.measurements if m.status == "failed")
        multi_condition = self.has_multiple_conditions(item)
        is_baseline = item.exploration_id == BASELINE_ID

        if valid_measured:
            items_by_id = {
                it.exploration_id: it for it in self.app.items if it.exploration_id is not None
            }
            chosen = select_card_measurements(
                valid_measured,
                self.app.baselines,
                is_baseline=is_baseline,
            )
            rows: list[tuple[str, str]] = []
            for measurement in chosen:
                gain = (
                    None
                    if is_baseline
                    else improvement_percent(
                        measurement, self.app.baselines.get(comparison_key(measurement))
                    )
                )
                tier: GainTier = (
                    "neutral"
                    if is_baseline
                    else classify_measurement_gain(
                        item,
                        measurement,
                        baselines=self.app.baselines,
                        items_by_id=items_by_id,
                    )
                )
                if gain is None and not is_baseline:
                    p_gains = measurement_parent_gains(
                        item,
                        measurement,
                        baselines=self.app.baselines,
                        items_by_id=items_by_id,
                    )
                    if p_gains:
                        gain = min(p_gains)
                if gain is not None:
                    text, style = format_scored_metric_row(
                        measurement,
                        gain,
                        tier=tier,
                        multi_condition=multi_condition,
                        language=language,
                        inner_width=inner_width,
                    )
                    rows.append((text, style))
                else:
                    rows.append(
                        (
                            format_unscored_card_footer(
                                measurement,
                                total_count=1,
                                multi_condition=multi_condition,
                                language=language,
                                inner_width=inner_width,
                            ),
                            COLOR_SKY,
                        )
                    )
            return tuple(rows)

        if reference_measured:
            chosen_ref = select_card_measurements(
                reference_measured,
                {},
                is_baseline=True,
                max_rows=2,
            )
            return tuple(
                (
                    format_unscored_card_footer(
                        measurement,
                        total_count=1,
                        multi_condition=multi_condition,
                        language=language,
                        inner_width=inner_width,
                    ),
                    COLOR_SKY,
                )
                for measurement in chosen_ref
            )

        if failed_count:
            if status in ("pending_confirmation", "approved", "exploring"):
                return ((self.app.tr("Revising for retry"), COLOR_BLUE),)
            if is_baseline and status == "mature":
                return ((self.app.tr("Default config OOM (see child control)"), COLOR_AMBER),)
            template = "Baseline failed ({count})" if is_baseline else "Evaluation failed ({count})"
            return ((self.app.tr(template).format(count=failed_count), COLOR_ROSE),)

        if self.app.inactive_exploration_label(status, item):
            if status == "experimenting" and item.estimated_seconds:
                estimate = self.app.tr("estimated {duration}").format(
                    duration=format_compact_duration(item.estimated_seconds),
                )
                return ((estimate, COLOR_SKY),)
            return ()
        if item.branch_stop_reason:
            return ((self.app.tr("Stopped"), "dim"),)
        if status == "experimenting" and item.estimated_seconds:
            return (
                (
                    self.app.tr("Running · est. {duration}").format(
                        duration=format_compact_duration(item.estimated_seconds)
                    ),
                    COLOR_SKY,
                ),
            )
        if status in ("approved", "exploring") and item.prior_stage_durations:
            return (
                (
                    self.app.tr("Stage {stage} · implementing").format(
                        stage=len(item.prior_stage_durations) + 1
                    ),
                    COLOR_BLUE,
                ),
            )
        if has_session_row or status in ("retired", "rejected", "blocked"):
            return ()
        if is_baseline and status == "mature":
            return ((self.app.tr("Verified & adopted"), "dim"),)
        stage_defaults: dict[DisplayStatus, str] = {
            "pending_confirmation": "Awaiting direction review",
            "approved": "Implementing & exploring",
            "exploring": "Implementing & exploring",
            "queued_for_experiment": "Waiting in experiment queue",
            "experimenting": "Running evaluation…",
            "mature": "Verified & adopted",
        }
        default_label = stage_defaults.get(status, "") if status is not None else ""
        return ((self.app.tr(default_label) if default_label else "", "dim"),)

    def has_multiple_conditions(self, item: ExplorationItem) -> bool:
        """Return whether baselines or `item` span multiple distinct benchmark conditions."""
        conditions = {
            compact_condition_label(key[0]) for key in self.app.baselines if key[0].strip()
        }
        conditions.update(
            compact_condition_label(m.condition) for m in item.measurements if m.condition.strip()
        )
        conditions.discard("")
        return len(conditions) > 1

    @property
    def box_width(self) -> int:
        """Return the base minimum terminal cells reserved for cards at the current zoom."""
        if self.zoom_percent == 50:
            return 26
        if self.zoom_percent == 75:
            return 32
        return BOX_WIDTH * self.zoom_percent // 100

    @property
    def max_box_width(self) -> int:
        """Return the upper elastic card width bound at the current zoom (`box_width` below 100%)."""
        if self.zoom_percent < 100:
            return self.box_width
        return MAX_ELASTIC_BOX_WIDTH * self.zoom_percent // 100

    def change_zoom(self, step: int) -> bool:
        """Move through the zoom levels, reset on zero, and report whether to redraw."""
        levels = self.ZOOM_LEVELS
        current = levels.index(self.zoom_percent)
        index = max(0, min(len(levels) - 1, current + step)) if step else levels.index(100)
        if index == current:
            return False
        self.zoom_percent = levels[index]
        return True

    def selected_region(self) -> Region | None:
        """Find the selected card in document coordinates."""
        return next(
            (
                region
                for region, node in self.node_regions.items()
                if nodes_equal(node, self.selected)
            ),
            None,
        )

    def reveal_selection(self) -> None:
        """Reveal the selected card once the zoomed layout has been rendered."""
        if (region := self.selected_region()) is not None:
            self.scroll_to_region(region, animate=False, immediate=True)

    def center_initial_viewport(self) -> None:
        """Center `#0` (or the initial selected card) vertically at the left edge on first open."""
        if self.initial_viewport_centered or not self.node_regions:
            return
        view_h = self.scrollable_content_region.height or self.size.height
        if view_h <= 0:
            return
        target_region = next(
            (
                region
                for region, node in self.node_regions.items()
                if isinstance(node, ExplorationItem) and node.exploration_id == BASELINE_ID
            ),
            self.selected_region(),
        )
        if target_region is None:
            return
        self.initial_viewport_centered = True
        center_y = target_region.y + target_region.height // 2
        target_y = max(0.0, min(float(self.max_scroll_y), float(center_y - view_h // 2)))
        target_x = (
            0.0
            if target_region.x <= CANVAS_PAD_X + 2
            else max(0.0, min(float(self.max_scroll_x), float(target_region.x - CANVAS_PAD_X)))
        )
        self.scroll_to(x=target_x, y=target_y, animate=False, immediate=True)

    def action_move_node(self, direction: str) -> None:
        """Select and scroll to the nearest exploration or Watchdog card in `direction`."""
        if not self.node_regions:
            return
        current = self.selected_region()
        if current is None:
            target = next(iter(self.node_regions))
        else:
            cur_cx = current.x + current.width // 2
            cur_cy = node_midpoint(current.y, current.height)
            choices = []
            for region in self.node_regions:
                dx = (region.x + region.width // 2) - cur_cx
                dy = node_midpoint(region.y, region.height) - cur_cy
                forward, side = {
                    "right": (dx, dy),
                    "left": (-dx, dy),
                    "down": (dy, dx),
                    "up": (-dy, dx),
                }[direction]
                if forward > 0:
                    choices.append((forward + abs(side), abs(side), region.y, region.x, region))
            if not choices:
                return
            target = min(choices, key=lambda choice: choice[:4])[4]
        self.scroll_to_region(target, animate=False)
        self.post_message(self.Selected(self.node_regions[target]))

    async def action_activate_selected(self) -> None:
        """Drill into the selected node's child session on `Enter`, or toggle its lower detail view."""
        node = self.selected
        if isinstance(node, ExplorationItem) and node.exploration_id:
            node_sessions = self.app.node_inner_sessions.get(node.exploration_id, ())
            if node_sessions:
                await self.app.action_open_inner_session(
                    node_sessions[0].name,
                    from_node_id=node.exploration_id,
                )
                return
            next_tab = (
                "experiment"
                if (self.app.details_visible and self.app.details.tab == "proposal-tab")
                else "proposal-tab"
            )
            await self.app.action_jump_to_node(node.exploration_id, next_tab)

    async def on_click(self, event: events.Click) -> None:
        """Select the clicked card, or drill straight into its child session on row/double click."""
        if self.pan_suppress_click:
            self.pan_suppress_click = False
            return
        point = Offset(
            event.x + int(self.scroll_offset.x),
            event.y + int(self.scroll_offset.y) - self.vertical_pad_offset(),
        )
        for region, node in self.node_regions.items():
            if region.contains_point(point):
                if isinstance(node, ExplorationItem) and node.exploration_id:
                    node_sessions = self.app.node_inner_sessions.get(node.exploration_id, ())
                    rel_y = point.y - region.y
                    clicked_session_row = (
                        bool(node_sessions) and self.zoom_percent >= 100 and rel_y == 3
                    )
                    if node_sessions and (clicked_session_row or event.chain >= 2):
                        await self.app.action_open_inner_session(
                            node_sessions[0].name,
                            from_node_id=node.exploration_id,
                        )
                        return
                    if event.chain >= 2:
                        next_tab = (
                            "experiment"
                            if (self.app.details_visible and self.app.details.tab == "proposal-tab")
                            else "proposal-tab"
                        )
                        await self.app.action_jump_to_node(node.exploration_id, next_tab)
                        return
                self.post_message(self.Selected(node))
                return


# -----------------------------------------------------------------------------
# Node card rendering, border-comet animation, parent-aligned layout, and edges
# -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BakedCometBox:
    """Pre-baked border comet and spinner frames for O(1) per-tick card rendering."""

    width: int
    height: int
    static_rows: tuple[Text, ...] = ()
    half_perimeter: int = 1
    top_frames: tuple[Text, ...] = ()
    bottom_frames: tuple[Text, ...] = ()
    left_sides: tuple[tuple[tuple[str, str], ...], ...] = ()
    right_sides: tuple[tuple[tuple[str, str], ...], ...] = ()
    interior_frames: tuple[tuple[Text, ...], ...] = ()

    def frame(self, anim_tick: int | None) -> tuple[Text, ...]:
        """Return the `height` box lines for `anim_tick` in O(1) without string width calculation."""
        if anim_tick is None or not self.top_frames:
            return self.static_rows
        b_idx = anim_tick % self.half_perimeter
        s_idx = anim_tick % len(self.interior_frames)
        rows: list[Text] = [self.top_frames[b_idx]]
        for left_cell, right_cell, inner in zip(
            self.left_sides[b_idx],
            self.right_sides[b_idx],
            self.interior_frames[s_idx],
            strict=False,
        ):
            rows.append(Text.assemble(left_cell, inner, right_cell))
        rows.append(self.bottom_frames[b_idx])
        return tuple(rows)


@dataclass(slots=True)
class RenderedCard:
    """Cached geometry, semantic styles, pre-baked frames, and animation state for one card."""

    node: GraphNode | None
    x: int
    y: int
    height: int
    selected: bool
    color: str
    muted: bool
    id_prefix: str
    title: str
    status_label: str
    status_glyph: str
    lineage_tag: str
    lineage_style: str
    body_rows: tuple[tuple[str, str], ...]
    working: bool
    width: int = BOX_WIDTH
    mini: bool = False
    header_left: str = ""
    header_right: str = ""
    header_right_style: str = ""
    baked: BakedCometBox | None = field(default=None, repr=False)
    painted_tick: int | None = None


class HasCanvasRows(Protocol):
    """Canvas widget exposing pre-built `canvas_rows` for headless snapshot rendering."""

    canvas_rows: list[Text]


class CanvasSurfaceProxy:
    """Return the joined `Text` canvas for headless assertions."""

    def __init__(self, owner: HasCanvasRows) -> None:
        """Bind `owner` so `.render()` exposes its current `canvas_rows` as a single `Text`."""
        self.owner = owner

    def render(self) -> Text:
        """Join `owner.canvas_rows` with newlines without soft-wrapping."""
        rows = self.owner.canvas_rows
        return Text("\n", no_wrap=True).join(rows) if rows else Text(no_wrap=True)


def nodes_equal(left: GraphNode | None, right: GraphNode | None) -> bool:
    """Return whether two `GraphNode` values identify the same exploration ID or report `Path`."""
    if isinstance(left, ExplorationItem) and isinstance(right, ExplorationItem):
        return left.exploration_id == right.exploration_id
    return left == right


TRIVIAL_CONDITIONS: frozenset[str] = frozenset({"", "default", "overall", "all", "main"})
STAT_TOKENS: frozenset[str] = frozenset(
    {"p50", "p90", "p95", "p99", "p999", "avg", "mean", "median", "min", "max"}
)
QUANTILE_TOKENS: frozenset[str] = frozenset({"p50", "p90", "p95", "p99", "p999"})
FALLBACK_WORD_ABBREVIATIONS: dict[str, str] = {
    "accuracy": "acc",
    "average": "avg",
    "bandwidth": "bw",
    "baseline": "base",
    "compilation": "comp",
    "count": "cnt",
    "duration": "time",
    "error": "err",
    "evaluation": "eval",
    "generation": "gen",
    "improvement": "gain",
    "input": "in",
    "interactivity": "inter",
    "iteration": "iter",
    "kernel": "kern",
    "latency": "lat",
    "length": "len",
    "mean": "avg",
    "memory": "mem",
    "milliseconds": "ms",
    "output": "out",
    "percent": "pct",
    "percentage": "pct",
    "probability": "prob",
    "reference": "ref",
    "request": "req",
    "requests": "req",
    "seconds": "s",
    "throughput": "tput",
    "token": "tok",
    "tokens": "tok",
    "validation": "val",
}
FILLER_METRIC_WORDS: frozenset[str] = frozenset(
    {"at", "by", "for", "full", "in", "of", "per", "response", "the", "to"}
)


def select_lead_measurement(
    measurements: Sequence[ExperimentMetricResult],
    baselines: Mapping[ComparisonKey, MeasuredBaseline] | None = None,
) -> ExperimentMetricResult:
    """Return the condition's primary metric following `#0` `baselines` declaration order."""
    if baselines:
        baseline_rank = {key: idx for idx, key in enumerate(baselines)}
        return min(
            enumerate(measurements),
            key=lambda pair: (
                baseline_rank.get(comparison_key(pair[1]), len(baseline_rank)),
                pair[0],
            ),
        )[1]
    return measurements[0]


def select_card_measurements(
    measurements: Sequence[ExperimentMetricResult],
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    *,
    is_baseline: bool,
    max_rows: int = MAX_CARD_METRIC_ROWS,
) -> list[ExperimentMetricResult]:
    """Select `1..max_rows` card metrics preserving `#0` primary metric order and top movers.

    Selection rules (task-neutral, driven by `#0` `baselines` declaration order):
        - Multi-condition (`>= 2` conditions): pick one headline metric per condition in canonical
          condition order—keeping that condition's primary (`#0`-first) metric when it changed by
          `>= 0.5%`, and otherwise surfacing the largest-gain metric in that condition.
        - Single-condition: pin the condition's primary (`#0`-first) metric to row 1, then fill
          remaining rows with the largest-gain sibling metrics (`#0` itself shows its first
          `max_rows` declared metrics).
    """
    if not measurements:
        return []
    baseline_rank = {key: idx for idx, key in enumerate(baselines)}
    condition_rank: dict[str, int] = {}
    for idx, key in enumerate(baselines):
        cond_key = compact_condition_label(key[0]) or key[0]
        condition_rank.setdefault(cond_key, idx)

    by_condition: dict[str, list[ExperimentMetricResult]] = defaultdict(list)
    for m in measurements:
        cond_key = compact_condition_label(m.condition) or m.condition
        by_condition[cond_key].append(m)

    ordered_conditions = sorted(
        enumerate(by_condition.items()),
        key=lambda pair: (condition_rank.get(pair[1][0], len(condition_rank)), pair[0]),
    )

    if len(ordered_conditions) >= 2:
        chosen: list[ExperimentMetricResult] = []
        for _, (_, cond_ms) in ordered_conditions[:max_rows]:
            lead = select_lead_measurement(cond_ms, baselines)
            if is_baseline or not baselines:
                chosen.append(lead)
                continue
            scored = [
                (gain, m)
                for m in cond_ms
                if (gain := improvement_percent(m, baselines.get(comparison_key(m)))) is not None
            ]
            if not scored:
                chosen.append(lead)
                continue
            lead_gain = improvement_percent(lead, baselines.get(comparison_key(lead)))
            if lead_gain is not None and abs(lead_gain) >= 0.5:
                chosen.append(lead)
            else:
                chosen.append(max(scored, key=lambda pair: pair[0])[1])
        return chosen

    only_group = ordered_conditions[0][1][1]
    canonical_group = sorted(
        enumerate(only_group),
        key=lambda pair: (baseline_rank.get(comparison_key(pair[1]), len(baseline_rank)), pair[0]),
    )
    ordered_ms = [m for _, m in canonical_group]
    lead = ordered_ms[0]
    if is_baseline or not baselines or len(ordered_ms) == 1:
        return ordered_ms[:max_rows]

    scored_single = [
        (gain, m)
        for m in ordered_ms
        if (gain := improvement_percent(m, baselines.get(comparison_key(m)))) is not None
    ]
    if not scored_single:
        return [lead]
    ordered: list[ExperimentMetricResult] = [lead]
    rest = sorted(
        (pair for pair in scored_single if pair[1] is not lead),
        key=lambda pair: pair[0],
        reverse=True,
    )
    for _, m in rest:
        if len(ordered) >= max_rows:
            break
        ordered.append(m)
    return ordered


def measure_card_natural_width(
    *,
    id_prefix: str,
    title: str,
    status_glyph: str,
    status_label: str,
    lineage_tag: str,
    owner_tag: str,
    body_rows: Sequence[tuple[str, str]],
    min_width: int,
    max_width: int,
) -> int:
    """Return the outer card width needed for untruncated rows, clamped to `[min_width, max_width]`.

    Called by `ExplorationGraph.show_items()` when computing per-column elastic card widths at
    `zoom_percent >= 100` so short-label sessions keep the default `BOX_WIDTH` (`38`) while columns
    with longer titles or multi-token metric rows expand cleanly up to `max_width`.
    """
    clean_title = " ".join(title.split())
    title_label = f"{id_prefix} {clean_title}".strip() if id_prefix else clean_title
    title_inner = Text(title_label, no_wrap=True).cell_len
    status_left = Text(f"{status_glyph} {status_label}".strip(), no_wrap=True).cell_len
    lineage_cells = Text(lineage_tag, no_wrap=True).cell_len if lineage_tag else 0
    status_inner = status_left + (2 + lineage_cells if lineage_cells else 0)
    body_inner = max(
        (Text(" ".join(text.split()), no_wrap=True).cell_len for text, _ in body_rows if text),
        default=0,
    )
    owner_outer = (Text(owner_tag, no_wrap=True).cell_len + 6) if owner_tag else 0
    desired_outer = max(
        title_inner + 4,
        status_inner + 4,
        body_inner + 4,
        owner_outer,
    )
    return min(max_width, max(min_width, desired_outer))


def count_default_body_rows(item: ExplorationItem | None) -> int:
    """Estimate the number of metric/stage rows for `item` when `layout()` runs standalone."""
    if item is None:
        return 1
    valid = [m for m in item.measurements if m.status == "valid" and m.value is not None]
    if valid:
        return len(select_card_measurements(valid, {}, is_baseline=True))
    ref = [m for m in item.measurements if m.status == "reference" and m.value is not None]
    if ref:
        return len(select_card_measurements(ref, {}, is_baseline=True, max_rows=2))
    return 1


def format_status_with_duration(
    status_label: str,
    item: ExplorationItem | None,
    status: DisplayStatus | None,
    *,
    reused_label: str = "",
    active_seconds: float | None = None,
) -> str:
    """Append total node duration (`· 23m`) or reference-reuse marker onto `status_label`."""
    if item is None:
        return status_label
    node_secs = item.node_duration_seconds(active_seconds)
    if node_secs is not None and node_secs > 0:
        return f"{status_label} · {format_compact_duration(node_secs)}"
    if status == "experimenting" and item.estimated_seconds:
        return f"{status_label} · ~{format_compact_duration(item.estimated_seconds)}"
    if item.reused_from and reused_label:
        return f"{status_label} · {reused_label}"
    return status_label


def format_parent_lineage_tag(
    parent_ids: Sequence[str],
    *,
    max_cells: int,
    language: UiLanguage,
) -> str:
    """Format parent `#ID`s (`源自 #1, #3, #7` / `from #1, #3, #7`) without chopping any ID."""
    refs = [f"#{pid}" for pid in parent_ids if pid]
    if not refs:
        return ""
    prefix = "源自 " if language == "zh" else "from "
    spaced = prefix + ", ".join(refs)
    if Text(spaced, no_wrap=True).cell_len <= max_cells:
        return spaced
    compact = prefix + " ".join(refs)
    if Text(compact, no_wrap=True).cell_len <= max_cells:
        return compact
    for count in range(len(refs) - 1, 0, -1):
        truncated = f"{prefix}{' '.join(refs[:count])} …"
        if Text(truncated, no_wrap=True).cell_len <= max_cells:
            return truncated
    single_prefixed = f"{prefix}{refs[0]}" + (" …" if len(refs) > 1 else "")
    if Text(single_prefixed, no_wrap=True).cell_len <= max_cells:
        return single_prefixed
    bare_joined = " ".join(refs)
    if Text(bare_joined, no_wrap=True).cell_len <= max_cells:
        return bare_joined
    return refs[0] + (" …" if len(refs) > 1 else "")


def compact_condition_label(condition: str) -> str:
    """Extract a concise condition tag (`C=16`, `c32`, `bs=4`) for compact node card footers."""
    cleaned = re.sub(r"\s*[（(][^（）()]*[)）]", "", condition).strip()
    if cleaned.lower() in TRIVIAL_CONDITIONS:
        return ""
    if Text(cleaned).cell_len <= 6 and " " not in cleaned:
        return cleaned
    if kv_match := re.search(r"(?<![A-Za-z0-9])([A-Za-z]{1,4}=\d+)(?![A-Za-z0-9])", cleaned):
        return kv_match.group(1)
    if tag_match := re.search(
        r"(?:^|[-_\s])((?:c|bs|tp|dp|ep|pp|b|n|k)\d+)(?:$|[-_\s])",
        cleaned,
        flags=re.IGNORECASE,
    ):
        return tag_match.group(1)
    first_segment = re.split(r"[-_\s/]+", cleaned)[0]
    fitted = Text(first_segment or cleaned, no_wrap=True)
    if fitted.cell_len > 6:
        fitted.truncate(6, overflow="ellipsis")
    return fitted.plain


def abbreviate_metric_name(metric: str, language: UiLanguage) -> str:
    """Shorten known verbose telemetry names while keeping domain identifiers (`overall_score`) whole."""
    cleaned = re.sub(r"\s*[（(][^（）()]*[)）]", "", metric).strip()
    if not cleaned:
        return ""
    if any("\u4e00" <= ch <= "\u9fff" for ch in cleaned):
        cjk = Text("".join(cleaned.split()), no_wrap=True)
        if cjk.cell_len > 14:
            cjk.truncate(14, overflow="ellipsis")
        return cjk.plain

    raw_tokens = [tok for tok in re.split(r"[_/\-\s]+", cleaned) if tok]
    lower_tokens = [tok.lower() for tok in raw_tokens]
    if len(lower_tokens) == 3 and lower_tokens[:2] == ["pass", "at"]:
        return f"pass@{raw_tokens[2]}"

    stat: str | None = None
    stat_was_prefix = False
    stem_tokens = lower_tokens
    if len(stem_tokens) >= 2 and stem_tokens[0] in STAT_TOKENS:
        stat = stem_tokens[0]
        stat_was_prefix = True
        stem_tokens = stem_tokens[1:]
    elif len(stem_tokens) >= 2 and stem_tokens[-1] in STAT_TOKENS:
        stat = stem_tokens[-1]
        stem_tokens = stem_tokens[:-1]

    stem_set = set(stem_tokens)
    zh_stem: str | None = None
    en_stem: str | None = None

    if "qps" in stem_set:
        zh_stem, en_stem = "QPS", "qps"
    elif "throughput" in stem_set or "tps" in stem_set:
        if stem_set & {"request", "requests", "req"}:
            zh_stem, en_stem = "请求吞吐", "req_tput"
        elif stem_set & {"total", "tot"}:
            zh_stem, en_stem = "总吞吐", "tot_tput"
        elif stem_set & {"prompt", "prefill", "input", "in"}:
            zh_stem, en_stem = "预填吞吐", "in_tput"
        elif stem_set & {"output", "out", "generation", "gen", "decode"}:
            zh_stem, en_stem = "输出吞吐", "out_tput"
        else:
            zh_stem, en_stem = "吞吐", "tput"
    elif "interactivity" in stem_set:
        zh_stem, en_stem = "交互", ("inter" if stat else "interact")
    elif stem_tokens == ["ttft"] or stem_tokens == ["time", "to", "first", "token"]:
        zh_stem, en_stem = "TTFT", "ttft"
    elif stem_tokens == ["itl"] or stem_tokens == ["inter", "token", "latency"]:
        zh_stem, en_stem = "ITL", "itl"
    elif stem_tokens == ["tpot"] or stem_tokens == ["time", "per", "output", "token"]:
        zh_stem, en_stem = "TPOT", "tpot"
    elif "latency" in stem_set or "lat" in stem_set:
        if "kernel" in stem_set and stat is None:
            zh_stem, en_stem = "内核延迟", "kern_lat"
        elif "e2e" in stem_set and stat is None:
            zh_stem, en_stem = "总延迟", "e2e_lat"
        else:
            zh_stem, en_stem = "延迟", "lat"
    elif stem_set & {"bandwidth", "bw"}:
        has_mem = bool(stem_set & {"memory", "mem", "hbm"})
        zh_stem, en_stem = "带宽", ("mem_bw" if has_mem else "bw")
    elif stem_set & {"memory", "vram", "rss"}:
        zh_stem = "显存" if (stem_set & {"vram", "gpu", "hbm"}) else "内存"
        en_stem = "mem"
    elif stem_set & {"accuracy", "acc"}:
        zh_stem, en_stem = "准确率", "acc"
    elif "speedup" in stem_set:
        zh_stem, en_stem = "加速比", "speedup"
    elif stem_tokens in (["runtime"], ["duration"], ["elapsed"], ["wall", "time"], ["time"]):
        zh_stem, en_stem = "耗时", "time"

    if zh_stem is not None and en_stem is not None:
        if language == "zh":
            return combine_zh_metric_stat(zh_stem, stat)
        return combine_en_metric_stat(en_stem, stat, stat_was_prefix=stat_was_prefix)

    joined = "_".join(raw_tokens)
    if len(joined) <= 18:
        return joined
    shortened = [
        FALLBACK_WORD_ABBREVIATIONS.get(tok, tok)
        for tok in lower_tokens
        if tok not in FILLER_METRIC_WORDS
    ]
    candidate = "_".join(shortened or lower_tokens)
    if len(candidate) <= 18:
        return candidate
    return candidate[:17] + "…"


def combine_zh_metric_stat(stem: str, stat: str | None) -> str:
    """Attach a quantile (`P95`) or summary (`均`) qualifier onto a Chinese or acronym `stem`."""
    if stat is None:
        return stem
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in stem)
    short_cjk = stem[-2:] if has_cjk and len(stem) > 2 else stem
    if stat in QUANTILE_TOKENS:
        q = stat.upper()
        return f"{q}{short_cjk}" if has_cjk else f"{q}·{stem}"
    if stat in ("avg", "mean"):
        if has_cjk and len(stem) > 2:
            return stem
        return f"{stem}均"
    prefix = {"median": "中位", "max": "峰值", "min": "最低"}.get(stat, stat.upper())
    return f"{prefix}{short_cjk}" if has_cjk else f"{prefix}·{stem}"


def combine_en_metric_stat(stem: str, stat: str | None, *, stat_was_prefix: bool) -> str:
    """Attach a quantile or summary `stat` onto an English `stem` (`p95_inter`, `ttft_avg`)."""
    if stat is None:
        return stem
    norm_stat = {"mean": "avg", "median": "p50"}.get(stat, stat)
    if stat_was_prefix and norm_stat in QUANTILE_TOKENS:
        return f"{norm_stat}_{stem}"
    return f"{stem}_{norm_stat}"


def format_card_metric(value: float | None, unit: str, *, sig_figs: int = 4) -> str:
    """Format `(value, unit)` compactly (`1250 tok/s`, `28.4 us`) for node card footers."""
    if value is None:
        return "—"
    compact_unit = compact_metric_unit(unit)
    if abs(value) >= 100 and (sig_figs <= 3 or value == round(value)):
        num = f"{round(value)}"
    else:
        num = f"{value:.{sig_figs}g}"
    return f"{num} {compact_unit}" if compact_unit else num


def format_metric_tag(
    measurement: ExperimentMetricResult,
    *,
    multi_condition: bool,
    language: UiLanguage,
) -> tuple[str, str]:
    """Return `(full_tag, metric_only)` combining compact condition (when needed) and short metric."""
    short_metric = abbreviate_metric_name(measurement.metric, language)
    cond = compact_condition_label(measurement.condition) if multi_condition else ""
    full_tag = f"{cond} {short_metric}".strip() if cond else short_metric
    return full_tag, short_metric


def fit_card_candidates(
    candidates: Sequence[str],
    *,
    inner_width: int = INNER_WIDTH,
    preserve_suffix: str = "",
) -> str:
    """Return the first candidate fitting within `inner_width`, keeping `preserve_suffix` intact."""
    for candidate in candidates:
        if Text(candidate, no_wrap=True).cell_len <= inner_width:
            return candidate
    fallback = candidates[-1]
    if preserve_suffix:
        suffix_t = Text(preserve_suffix, no_wrap=True)
        if suffix_t.cell_len < inner_width and fallback.endswith(preserve_suffix):
            stem = fallback[: -len(preserve_suffix)].rstrip()
            budget = inner_width - suffix_t.cell_len - 1
            if budget >= 2:
                stem_t = Text(stem, no_wrap=True)
                stem_t.truncate(budget, overflow="ellipsis")
                return f"{stem_t.plain} {preserve_suffix}"
            return preserve_suffix
    return fallback


def format_scored_metric_row(
    measurement: ExperimentMetricResult,
    gain: float,
    *,
    tier: GainTier | None = None,
    multi_condition: bool,
    language: UiLanguage,
    inner_width: int = INNER_WIDTH,
) -> tuple[str, str]:
    """Build `<cond> <metric> <value unit> (<change>)` differentiating parent vs baseline-only gains."""
    resolved_tier: GainTier = (
        tier
        if tier is not None
        else ("parent" if gain > 0.05 else ("regressed" if gain < -0.05 else "neutral"))
    )
    if resolved_tier == "parent":
        style = f"bold {COLOR_GREEN}"
    elif resolved_tier in ("baseline_only", "parent_only"):
        style = COLOR_LIME
    elif resolved_tier == "regressed":
        style = COLOR_ROSE
    else:
        style = "dim"

    if gain > 0.05:
        if measurement.direction == "lower":
            change = f"(↓{format_improvement_percent(abs(gain)).lstrip('+')})"
        else:
            change = f"({format_improvement_percent(gain)})"
    elif gain < -0.05:
        if measurement.direction == "lower":
            change = f"(↑{format_improvement_percent(abs(gain)).lstrip('+')})"
        else:
            change = f"({format_improvement_percent(gain)})"
    else:
        change = "(0%)"

    full_tag, short_metric = format_metric_tag(
        measurement, multi_condition=multi_condition, language=language
    )
    val_full = format_card_metric(measurement.value, measurement.unit, sig_figs=4)
    val_compact = format_card_metric(measurement.value, measurement.unit, sig_figs=3)
    num_full = format_card_metric(measurement.value, "", sig_figs=4)
    num_compact = format_card_metric(measurement.value, "", sig_figs=3)
    text = fit_card_candidates(
        (
            f"{full_tag} {val_full} {change}",
            f"{full_tag} {val_compact} {change}",
            f"{full_tag} {val_compact}{change}",
            f"{short_metric} {val_compact} {change}",
            f"{full_tag} {num_full} {change}",
            f"{short_metric} {num_compact} {change}",
            f"{full_tag} {change}",
            f"{short_metric} {change}",
        ),
        inner_width=inner_width,
        preserve_suffix=change,
    )
    return text, style


def format_unscored_card_footer(
    measurement: ExperimentMetricResult,
    *,
    total_count: int,
    multi_condition: bool,
    language: UiLanguage,
    inner_width: int = INNER_WIDTH,
) -> str:
    """Build a baseline or unscored valid footer (`C=16 输出吞吐 64.8 tok/s · 12项`) within `inner_width`."""
    full_tag, short_metric = format_metric_tag(
        measurement, multi_condition=multi_condition, language=language
    )
    val_full = format_card_metric(measurement.value, measurement.unit, sig_figs=4)
    val_compact = format_card_metric(measurement.value, measurement.unit, sig_figs=3)
    num_full = format_card_metric(measurement.value, "", sig_figs=4)
    num_compact = format_card_metric(measurement.value, "", sig_figs=3)
    if total_count <= 1:
        return fit_card_candidates(
            (
                f"{full_tag} {val_full}",
                f"{full_tag} {val_compact}",
                f"{short_metric} {val_compact}",
                f"{full_tag} {num_full}",
                f"{short_metric} {num_compact}",
            ),
            inner_width=inner_width,
            preserve_suffix=num_compact,
        )
    more = f"· {total_count}项" if language == "zh" else f"(+{total_count - 1})"
    return fit_card_candidates(
        (
            f"{full_tag} {val_full} {more}",
            f"{full_tag} {val_compact} {more}",
            f"{short_metric} {val_compact} {more}",
            f"{full_tag} {num_full} {more}",
            f"{short_metric} {num_compact} {more}",
            f"{full_tag} {val_compact}",
            f"{short_metric} {num_compact}",
        ),
        inner_width=inner_width,
        preserve_suffix=num_compact,
    )


def format_node_sessions_card_row(
    sessions: Sequence[NodeInnerSession],
    *,
    language: UiLanguage,
    inner_width: int = INNER_WIDTH,
) -> tuple[str, str]:
    """Format clickable subordinate task sessions (`● 任务 sglang-a100-r9 →`) within `inner_width`."""
    any_live = any(sess.live for sess in sessions)
    style = f"bold {COLOR_SKY}" if any_live else "dim"
    if language == "zh":
        prefix = "● 任务 " if any_live else "任务 "
    else:
        prefix = "● run " if any_live else "run "
    names = [sess.name for sess in sessions]
    if len(names) == 1:
        return (
            fit_card_candidates(
                (f"{prefix}{names[0]} →",),
                inner_width=inner_width,
                preserve_suffix="→",
            ),
            style,
        )
    extra_one = f"+{len(names) - 1} →"
    candidates: list[str] = [f"{prefix}{', '.join(names)} →"]
    if len(names) >= 3:
        candidates.append(f"{prefix}{names[0]}, {names[1]} +{len(names) - 2} →")
    candidates.append(f"{prefix}{names[0]} {extra_one}")
    return (
        fit_card_candidates(
            candidates,
            inner_width=inner_width,
            preserve_suffix=extra_one,
        ),
        style,
    )


def padded_card_line(content: Text, width: int) -> Text:
    """Fit `content` inside a card of `width` cells with a margin at each border."""
    fitted = content.copy()
    fitted.no_wrap = True
    fitted.truncate(width - 4, overflow="ellipsis", pad=True)
    return Text.assemble(" ", fitted, " ")


def format_title_row(card: RenderedCard) -> Text:
    """Build row 1 combining a bold `#ID` badge and the left-aligned node title."""
    clean_title = " ".join(card.title.split())
    row = Text(no_wrap=True)
    if card.id_prefix:
        badge_style = (
            f"bold {card.color}"
            if card.color != "default" and (card.selected or not card.muted)
            else ("bold" if card.selected else ("dim" if card.muted else "bold"))
        )
        row.append(card.id_prefix, style=badge_style)
        if clean_title:
            title_style = "bold" if card.selected else ("dim" if card.muted else "")
            row.append(" " + clean_title, style=title_style)
    else:
        title_style = f"bold {card.color}" if card.selected and card.color != "default" else "bold"
        row.append(clean_title, style=title_style)
    return padded_card_line(row, card.width)


def format_status_row(card: RenderedCard, spinner: str | None) -> Text:
    """Build row 2 pairing the left status indicator with a right-aligned lineage tag."""
    glyph = spinner if spinner is not None else card.status_glyph
    if card.muted and not card.selected:
        status_style = "dim"
    elif card.color == "default":
        status_style = "bold" if (card.selected or spinner is not None) else ""
    elif (
        card.selected
        or spinner is not None
        or card.color in (COLOR_GREEN, COLOR_LIME, COLOR_LAVENDER)
    ):
        status_style = f"bold {card.color}"
    else:
        status_style = card.color

    left = Text(f"{glyph} {card.status_label}", style=status_style, no_wrap=True)
    tag_style = (
        "dim"
        if (card.muted and not card.selected)
        else (
            f"bold {card.lineage_style}"
            if card.selected and card.lineage_style != "dim"
            else card.lineage_style
        )
    )
    right = Text(card.lineage_tag, style=tag_style, no_wrap=True) if card.lineage_tag else Text()
    if not right.plain:
        return padded_card_line(left, card.width)

    inner_width = card.width - 4
    max_left = max(8, inner_width - right.cell_len - 2)
    if left.cell_len > max_left:
        left.truncate(max_left, overflow="ellipsis")
    gap = max(2, inner_width - left.cell_len - right.cell_len)
    combined = Text.assemble(left, " " * gap, right)
    return padded_card_line(combined, card.width)


def format_body_row(text: str, style: str, *, width: int, muted: bool, selected: bool) -> Text:
    """Format one metric or stage line inside an exploration card."""
    row_style = "dim" if (muted and not selected) else style
    return padded_card_line(Text(" ".join(text.split()), style=row_style, no_wrap=True), width)


def active_comet_styles(color: str) -> tuple[str, str]:
    """Return `(head_style, tail_style)` for the animated border comet given base `color`."""
    if color in ("default", "dim"):
        return f"bold {COLOR_BLUE}", COLOR_BLUE
    return f"bold {color}", color


def comet_border_cell(
    perimeter_index: int,
    half_perimeter: int,
    head: int,
    base_glyph: str,
    heavy_glyph: str,
    head_style: str,
    tail_style: str,
    base_style: str,
) -> tuple[str, str]:
    """Return `(glyph, style)` for one clockwise border cell with two symmetric trailing comets."""
    distance = (head - perimeter_index) % half_perimeter
    if distance <= 1:
        return heavy_glyph, head_style
    if distance <= 5:
        return heavy_glyph, tail_style
    if distance <= 8:
        return base_glyph, tail_style
    return base_glyph, base_style


def coalesce_styled_cells(cells: Sequence[tuple[str, str]]) -> Text:
    """Merge adjacent `(char, style)` cells with identical styles into minimal Spans."""
    line = Text(no_wrap=True)
    run: list[str] = []
    current_style: str | None = None
    for glyph, style in cells:
        if style != current_style and run:
            line.append("".join(run), style=current_style)
            run.clear()
        current_style = style
        run.append(glyph)
    if run:
        line.append("".join(run), style=current_style)
    return line


def bake_comet_box(
    *,
    width: int,
    height: int,
    color: str,
    selected: bool,
    muted: bool,
    working: bool,
    interior_builder: Callable[[str | None], Sequence[Text]],
    header_left: str = "",
    header_right: str = "",
    header_right_style: str = "",
) -> BakedCometBox:
    """Pre-bake all static or animated comet/spinner frames for a framed card of `width` x `height`."""
    tl, tr, bl, br, horiz, vert = "╔╗╚╝═║" if selected else "╭╮╰╯─│"
    if selected:
        border_style = f"bold {color}" if color != "default" else "bold"
    elif muted:
        border_style = "dim"
    else:
        border_style = color

    inner_top_w = width - 2
    left_label = f"{horiz} {header_left} " if header_left else ""
    right_label = f" {header_right} {horiz}" if header_right else ""
    left_text = Text(left_label, no_wrap=True)
    right_text = Text(right_label, no_wrap=True)
    if left_text.cell_len + right_text.cell_len > inner_top_w:
        if left_text.plain and right_text.plain:
            right_budget = max(0, inner_top_w - left_text.cell_len - 1)
            if right_budget >= 4:
                trimmed_r = Text(header_right, no_wrap=True)
                trimmed_r.truncate(right_budget - 3, overflow="ellipsis")
                header_right = trimmed_r.plain
                right_text = Text(f" {header_right} {horiz}", no_wrap=True)
            else:
                header_right = ""
                right_text = Text("", no_wrap=True)
        if left_text.cell_len + right_text.cell_len > inner_top_w:
            left_text.truncate(max(0, inner_top_w - right_text.cell_len), overflow="ellipsis")
    fill_len = max(0, inner_top_w - left_text.cell_len - right_text.cell_len)

    # Build static top row and record which columns are pure border rails vs embedded labels.
    def render_top_row(rail_cells: Sequence[tuple[str, str]] | None) -> Text:
        row = Text(no_wrap=True)
        col = 0
        c0 = rail_cells[col] if rail_cells is not None else (tl, border_style)
        row.append(c0[0], style=c0[1])
        col += 1
        if left_text.plain:
            row.append(horiz, style=(rail_cells[col][1] if rail_cells else border_style))
            col += 1
            lbl = f" {header_left} "
            lbl_t = Text(lbl, no_wrap=True)
            lbl_t.truncate(max(0, left_text.cell_len - 1), overflow="ellipsis")
            lbl_style = (
                "dim"
                if muted and not selected
                else ("bold" if color == "default" else f"bold {color}")
            )
            row.append(lbl_t.plain, style=lbl_style)
            col += lbl_t.cell_len
        if rail_cells is None:
            if fill_len > 0:
                row.append(horiz * fill_len, style=border_style)
                col += fill_len
        else:
            fill_slice = [
                rail_cells[min(len(rail_cells) - 1, col + idx)] for idx in range(fill_len)
            ]
            if fill_slice:
                row.append_text(coalesce_styled_cells(fill_slice))
            col += fill_len
        if right_text.plain:
            r_lbl = f" {header_right} "
            r_style = header_right_style or (f"bold {color}" if color != "default" else "bold")
            row.append(r_lbl, style="dim" if muted and not selected else r_style)
            col += Text(r_lbl).cell_len
            row.append(
                horiz,
                style=(
                    rail_cells[min(len(rail_cells) - 1, col)][1] if rail_cells else border_style
                ),
            )
            col += 1
        c_last = rail_cells[-1] if rail_cells is not None else (tr, border_style)
        row.append(c_last[0], style=c_last[1])
        return row

    static_inner = list(interior_builder(None))
    while len(static_inner) < height - 2:
        static_inner.append(Text(" " * (width - 2), no_wrap=True))
    static_lines: list[Text] = [render_top_row(None)]
    for inner_row in static_inner[: height - 2]:
        static_lines.append(Text.assemble((vert, border_style), inner_row, (vert, border_style)))
    static_lines.append(Text(bl + horiz * (width - 2) + br, style=border_style))

    if not working:
        return BakedCometBox(width=width, height=height, static_rows=tuple(static_lines))

    half = width + height - 2
    perimeter = 2 * half
    head_style, tail_style = active_comet_styles(color)
    heavy_h = horiz if selected else "━"
    heavy_v = vert if selected else "┃"
    inner_count = height - 2

    top_frames: list[Text] = []
    bottom_frames: list[Text] = []
    left_sides: list[tuple[tuple[str, str], ...]] = []
    right_sides: list[tuple[tuple[str, str], ...]] = []
    for head in range(half):
        t_cells = [
            comet_border_cell(
                col,
                half,
                head,
                tl if col == 0 else (tr if col == width - 1 else horiz),
                (tl if col == 0 else tr) if col in (0, width - 1) else heavy_h,
                head_style,
                tail_style,
                border_style,
            )
            for col in range(width)
        ]
        top_frames.append(
            render_top_row(t_cells)
            if (header_left or header_right)
            else coalesce_styled_cells(t_cells)
        )

        b_cells = [
            comet_border_cell(
                2 * width + height - 3 - col,
                half,
                head,
                bl if col == 0 else (br if col == width - 1 else horiz),
                (bl if col == 0 else br) if col in (0, width - 1) else heavy_h,
                head_style,
                tail_style,
                border_style,
            )
            for col in range(width)
        ]
        bottom_frames.append(coalesce_styled_cells(b_cells))

        l_rows: list[tuple[str, str]] = []
        r_rows: list[tuple[str, str]] = []
        for row_idx in range(inner_count):
            offset = row_idx + 1
            l_rows.append(
                comet_border_cell(
                    perimeter - offset,
                    half,
                    head,
                    vert,
                    heavy_v,
                    head_style,
                    tail_style,
                    border_style,
                )
            )
            r_rows.append(
                comet_border_cell(
                    width - 1 + offset,
                    half,
                    head,
                    vert,
                    heavy_v,
                    head_style,
                    tail_style,
                    border_style,
                )
            )
        left_sides.append(tuple(l_rows))
        right_sides.append(tuple(r_rows))

    interior_frames: list[tuple[Text, ...]] = []
    for sp in SPINNER_FRAMES:
        rows_sp = list(interior_builder(sp))
        while len(rows_sp) < inner_count:
            rows_sp.append(Text(" " * (width - 2), no_wrap=True))
        interior_frames.append(tuple(rows_sp[:inner_count]))

    return BakedCometBox(
        width=width,
        height=height,
        static_rows=tuple(static_lines),
        half_perimeter=half,
        top_frames=tuple(top_frames),
        bottom_frames=tuple(bottom_frames),
        left_sides=tuple(left_sides),
        right_sides=tuple(right_sides),
        interior_frames=tuple(interior_frames),
    )


def bake_node_card(card: RenderedCard) -> BakedCometBox:
    """Pre-bake static and animated frames for an `ExplorationGraph` card with multi-row metrics."""
    if card.mini:
        clean_title = " ".join((card.title or card.status_label).split())
        title_style = "bold" if card.selected else ("dim" if card.muted else "")
        mini_row = padded_card_line(Text(clean_title, style=title_style, no_wrap=True), card.width)

        def build_mini_interior(_spinner: str | None) -> list[Text]:
            return [mini_row]

        return bake_comet_box(
            width=card.width,
            height=card.height,
            color=card.color,
            selected=card.selected,
            muted=card.muted,
            working=card.working,
            interior_builder=build_mini_interior,
            header_left=card.header_left,
            header_right=card.header_right,
            header_right_style=card.header_right_style,
        )

    title_row = format_title_row(card)
    rendered_body = [
        format_body_row(text, style, width=card.width, muted=card.muted, selected=card.selected)
        for text, style in card.body_rows
    ]

    def build_interior(spinner: str | None) -> list[Text]:
        return [title_row, format_status_row(card, spinner), *rendered_body]

    return bake_comet_box(
        width=card.width,
        height=card.height,
        color=card.color,
        selected=card.selected,
        muted=card.muted,
        working=card.working,
        interior_builder=build_interior,
        header_left=card.header_left,
        header_right=card.header_right,
        header_right_style=card.header_right_style,
    )


def node_sort_key(node: object) -> tuple[int, int, str]:
    """Sort numeric exploration IDs naturally ahead of lexical IDs and pass-through tuples."""
    if isinstance(node, str):
        return (0, int(node), "") if node.isdecimal() else (1, 0, node)
    return (2, 0, repr(node))


def node_midpoint(y: int, height: int) -> int:
    """Return the vertical center row of a card or 1-row pass-through rail."""
    return y + height // 2


def merge_branch_rows(target_y: int, target_height: int, count: int) -> list[int]:
    """Return `count` symmetric attachment rows on the merge bus centered around `target_y`'s midpoint."""
    center = node_midpoint(target_y, target_height)
    if count <= 1:
        return [center]
    if count == 2:
        return [center - 1, center + 1]
    if count == 3:
        return [center - 1, center, center + 1]
    interior = max(1, target_height - 2)
    start_offset = 1 + max(0, (interior - count) // 2)
    return [target_y + min(interior, start_offset + idx) for idx in range(count)]


def place_column_toward_targets(
    column: Sequence[object],
    heights: dict[object, int],
    desired_centers: dict[object, float],
    *,
    row_gap: int = ROW_GAP,
) -> dict[object, int]:
    """Place `column` items near `desired_centers` without overlap via colliding-block centering.

    Merges adjacent items whenever their ideal positions would overlap (Pool Adjacent Violators),
    centering each contiguous block on the mean of its members' `desired_centers` so fan-outs
    straddle their parent symmetrically and 1-to-1 children align on straight horizontal lines.
    """
    blocks: list[list[object]] = []
    block_starts: list[float] = []

    def block_span(members: Sequence[object]) -> int:
        return sum(heights[m] for m in members) + row_gap * (len(members) - 1)

    def ideal_block_start(members: Sequence[object]) -> float:
        offsets: list[tuple[int, object]] = []
        offset = 0
        for member in members:
            offsets.append((offset, member))
            offset += heights[member] + row_gap
        deltas = [
            desired_centers[member] - (rel_y + heights[member] // 2)
            for rel_y, member in offsets
            if member in desired_centers
        ]
        return sum(deltas) / len(deltas) if deltas else 0.0

    for key in column:
        blocks.append([key])
        block_starts.append(ideal_block_start(blocks[-1]))
        while len(blocks) >= 2:
            prev_end = block_starts[-2] + block_span(blocks[-2]) + row_gap
            if prev_end <= block_starts[-1]:
                break
            merged = blocks[-2] + blocks[-1]
            blocks[-2:] = [merged]
            block_starts[-2:] = [ideal_block_start(merged)]

    ys: dict[object, int] = {}
    prev_bottom: int | None = None
    for members, start in zip(blocks, block_starts, strict=True):
        cursor = round(start)
        if prev_bottom is not None:
            cursor = max(cursor, prev_bottom + row_gap)
        for member in members:
            ys[member] = cursor
            cursor += heights[member] + row_gap
        prev_bottom = cursor - row_gap
    return ys


def layout(
    items: Sequence[ExplorationItem],
    hidden=frozenset(),
    *,
    body_row_counts: Mapping[str, int] | None = None,
    column_step: int = COLUMN_STEP,
    card_height: int = CARD_HEIGHT,
    row_gap: int = ROW_GAP,
):
    """Compute `(positions, edges, heights, parents, depths, edge_lineages)` with shared skip trunks.

    Layout pipeline:
        prune `hidden` nodes while preserving transitive edges
            --> assign topological `depths` & shared `(parent, depth)` skip-level trunk rails
            --> order each column by parent barycenter (minimizing edge crossings)
            --> forward Y pass (align children with parent midpoints)
            --> backward Y pass (center multi-child parents over their children)
            --> forward polish pass & normalize `(CANVAS_PAD_X, CANVAS_PAD_Y)`
    """
    by_id = {item.exploration_id: item for item in items if item.exploration_id is not None}
    parents: dict[str, list[str]] = {
        item.exploration_id: list(dict.fromkeys(item.parent_exploration_ids))
        for item in items
        if item.exploration_id is not None
    }
    if hidden:
        for key in TopologicalSorter(parents).static_order():
            if key in parents:
                parents[key] = list(
                    dict.fromkeys(
                        ancestor
                        for parent in parents[key]
                        for ancestor in (
                            parents.get(parent, [parent]) if parent in hidden else [parent]
                        )
                    )
                )
        parents = {key: sources for key, sources in parents.items() if key not in hidden}

    if not parents:
        return {}, [], {}, parents, {}, {}

    columns: dict[int, list[object]] = defaultdict(list)
    depths: dict[object, int] = {}
    for key in TopologicalSorter(parents).static_order():
        depth = max((depths.get(parent, -1) + 1 for parent in parents.get(key, ())), default=0)
        depths[key] = depth
        columns[depth].append(key)

    edges: list[tuple[object, object]] = []
    edge_set: set[tuple[object, object]] = set()
    edge_lineages: dict[tuple[object, object], set[tuple[str, str]]] = defaultdict(set)
    incoming_adj: dict[object, list[object]] = defaultdict(list)
    outgoing_adj: dict[object, list[object]] = defaultdict(list)
    for child, sources in parents.items():
        for parent in sources:
            if parent not in depths:
                depths[parent] = 0
                columns[0].append(parent)
            previous: object = parent
            for depth in range(depths[parent] + 1, depths[child]):
                waypoint = (parent, depth)
                if waypoint not in depths:
                    depths[waypoint] = depth
                    columns[depth].append(waypoint)
                segment = (previous, waypoint)
                if segment not in edge_set:
                    edge_set.add(segment)
                    edges.append(segment)
                    outgoing_adj[previous].append(waypoint)
                    incoming_adj[waypoint].append(previous)
                edge_lineages[segment].add((parent, child))
                previous = waypoint
            final_segment = (previous, child)
            if final_segment not in edge_set:
                edge_set.add(final_segment)
                edges.append(final_segment)
                outgoing_adj[previous].append(child)
                incoming_adj[child].append(previous)
            edge_lineages[final_segment].add((parent, child))

    heights: dict[object, int] = {}
    for key in depths:
        if isinstance(key, tuple):
            heights[key] = 1
        else:
            in_deg = len(incoming_adj.get(key, ()))
            row_count = (
                body_row_counts.get(str(key))
                if body_row_counts is not None and str(key) in body_row_counts
                else count_default_body_rows(by_id.get(str(key)))
            )
            base_chrome_rows = 2 if card_height <= 3 else 4
            min_card_h = max(card_height, base_chrome_rows + (row_count or 0))
            in_deg_h = (
                (3 if in_deg <= 3 else in_deg + 1) if card_height <= 3 else 2 * (in_deg // 2) + 3
            )
            heights[key] = max(min_card_h, in_deg_h)

    max_depth = max(columns)
    descendant_sets: dict[object, set[object]] = {}
    for depth in range(max_depth, -1, -1):
        for key in columns[depth]:
            reachable: set[object] = {key} if isinstance(key, str) else set()
            for child in outgoing_adj.get(key, ()):
                reachable |= descendant_sets.get(child, set())
            descendant_sets[key] = reachable
    subtree_weights = {key: len(nodes) for key, nodes in descendant_sets.items()}

    def order_barycenter_tie_group(group: list[object], *, flip_parity: bool) -> list[object]:
        weights = [subtree_weights.get(k, 0) for k in group]
        if len(group) <= 1 or max(weights, default=0) <= min(weights, default=0):
            return sorted(group, key=node_sort_key)
        trunks = sorted(
            (k for k in group if subtree_weights.get(k, 0) > 1),
            key=lambda k: (-subtree_weights.get(k, 0), node_sort_key(k)),
        )
        leaves = sorted(
            (k for k in group if subtree_weights.get(k, 0) <= 1),
            key=node_sort_key,
        )
        centered_trunks: list[object] = []
        for idx, trunk in enumerate(trunks):
            if (idx % 2 == 0) != flip_parity:
                centered_trunks.append(trunk)
            else:
                centered_trunks.insert(0, trunk)
        split = (len(leaves) + (1 if flip_parity else 0)) // 2
        return [*leaves[:split], *centered_trunks, *leaves[split:]]

    columns[0].sort(key=node_sort_key)
    order_rank: dict[object, float] = {key: float(idx) for idx, key in enumerate(columns[0])}
    for depth in range(1, max_depth + 1):
        col = columns[depth]
        barycenters = {
            key: (
                round(sum(order_rank[src] for src in incoming_adj[key]) / len(incoming_adj[key]), 6)
                if incoming_adj.get(key)
                else float("inf")
            )
            for key in col
        }
        tie_groups: dict[float, list[object]] = defaultdict(list)
        for key in col:
            tie_groups[barycenters[key]].append(key)
        ordered_col: list[object] = []
        for bary in sorted(tie_groups):
            ordered_col.extend(
                order_barycenter_tie_group(tie_groups[bary], flip_parity=(depth % 2 == 1))
            )
        columns[depth] = ordered_col
        for idx, key in enumerate(ordered_col):
            order_rank[key] = float(idx)

    # Multi-pass symmetric V-cycles: keep branching trunks centered along a horizontal spine so
    # deep trees expand symmetrically above and below `#0` instead of staircasing upward.
    y_coords: dict[object, int] = {}
    cursor = 0
    for key in columns[0]:
        y_coords[key] = cursor
        cursor += heights[key] + row_gap

    for _cycle in range(3):
        for depth in range(1, max_depth + 1):
            desired = {
                key: sum(node_midpoint(y_coords[src], heights[src]) for src in incoming_adj[key])
                / len(incoming_adj[key])
                for key in columns[depth]
                if incoming_adj.get(key)
            }
            y_coords.update(
                place_column_toward_targets(columns[depth], heights, desired, row_gap=row_gap)
            )
        for depth in range(max_depth - 1, -1, -1):
            desired_parents: dict[object, float] = {}
            for key in columns[depth]:
                children = outgoing_adj.get(key, ())
                if children:
                    child_mids = [node_midpoint(y_coords[ch], heights[ch]) for ch in children]
                    bbox_mid = (min(child_mids) + max(child_mids)) / 2.0
                    total_w = sum(max(1, subtree_weights.get(ch, 1)) for ch in children)
                    weighted_mid = (
                        sum(
                            node_midpoint(y_coords[ch], heights[ch])
                            * max(1, subtree_weights.get(ch, 1))
                            for ch in children
                        )
                        / total_w
                    )
                    desired_parents[key] = 0.5 * bbox_mid + 0.5 * weighted_mid
                else:
                    desired_parents[key] = float(node_midpoint(y_coords[key], heights[key]))
            y_coords.update(
                place_column_toward_targets(
                    columns[depth], heights, desired_parents, row_gap=row_gap
                )
            )

    # Final polish pass (left-to-right): keep skip-level bridges straight and snap leaves to parents.
    for depth in range(1, max_depth + 1):
        desired_final: dict[object, float] = {}
        for key in columns[depth]:
            sources = incoming_adj.get(key, ())
            children = outgoing_adj.get(key, ())
            if isinstance(key, tuple) and sources:
                src = sources[0]
                desired_final[key] = float(node_midpoint(y_coords[src], heights[src]))
            elif sources and not children:
                desired_final[key] = sum(
                    node_midpoint(y_coords[src], heights[src]) for src in sources
                ) / len(sources)
            else:
                desired_final[key] = float(node_midpoint(y_coords[key], heights[key]))
        y_coords.update(
            place_column_toward_targets(columns[depth], heights, desired_final, row_gap=row_gap)
        )

    min_y = min(y_coords.values(), default=0)
    shift_y = CANVAS_PAD_Y - min_y
    positions = {
        key: (CANVAS_PAD_X + depths[key] * column_step, y + shift_y) for key, y in y_coords.items()
    }
    return positions, edges, heights, parents, depths, edge_lineages
