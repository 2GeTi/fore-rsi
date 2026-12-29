# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal lineage DAG and Watchdog chain canvas delegating pure layout & card baking to `dag_layout.py`."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from graphlib import TopologicalSorter
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual import events
from textual.binding import BindingType
from textual.geometry import Offset, Region
from textual.message import Message

from forersi.config import UiLanguage
from forersi.reporting import (
    BASELINE_ID,
    comparison_key,
    improvement_percent,
    relative_improvement_percent,
    resolve_parent_metric_anchors,
)
from forersi.ui.tui.work_progress.graphs.canvas_view import (
    ARROWHEAD,
    BOX_LINE_GLYPHS,
    BRIDGE_CROSS_GLYPH,
    LINE_DOWN,
    LINE_LEFT,
    LINE_RIGHT,
    LINE_UP,
    BakedCometBox,
    CanvasPanScrollView,
    VirtualizedCardCanvas,
    compose_box_and_wire_row,
    node_midpoint,
)
from forersi.ui.tui.work_progress.graphs.dag_layout import (
    BOX_WIDTH,
    CANVAS_PAD_X,
    CANVAS_PAD_Y,
    CARD_HEIGHT,
    GUTTER_WIDTH,
    MAX_BASELINE_CARD_METRIC_ROWS,
    MAX_CARD_METRIC_ROWS,
    MAX_ELASTIC_BOX_WIDTH,
    ROW_GAP,
    WATCHDOG_BOX_WIDTH,
    WATCHDOG_CARD_HEIGHT,
    WATCHDOG_GUTTER_WIDTH,
    CardMetricRow,
    GraphNode,
    RenderedCard,
    abbreviate_metric_name,
    bake_node_card,
    cell_width,
    compact_condition_label,
    filter_distinct_reference_measurements,
    format_card_delta,
    format_card_metric,
    format_compact_metric_row,
    format_node_sessions_card_row,
    format_parent_lineage_tag,
    layout,
    layout_card_rows,
    measure_card_natural_width,
    merge_branch_rows,
    nodes_equal,
    select_card_measurements,
    wire_selection_id,
    wrap_card_title,
)
from forersi.ui.tui.work_progress.graphs.sidecar_graph_layout import (
    ARROWHEAD_DOWN,
    ARROWHEAD_LEFT,
    render_sidecar_exploration_graph,
)
from forersi.ui.tui.work_progress.graphs.sidecar_graphs import (
    CheckerVerdictNode,
    SidecarViewProjection,
    extract_watchdog_review_number,
)
from forersi.ui.tui.work_progress.i18n import (
    ACTIVE_STATUSES,
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_ROSE,
    COLOR_SKY,
    DisplayStatus,
    LiveItemSubphase,
    compact_node_owner_badge,
    compact_provisional_owner_badge,
    gain_tier,
    gain_tier_styles,
    measurement_parent_gains,
)
from forersi.ui.tui.work_progress.session.node_projection import (
    NodeVisualState,
    ProvisionalNode,
    resolve_provisional_visual,
)
from forersi.ui.tui.work_progress.session.node_timing import (
    NodePhaseTimings,
    format_card_phase_breakdown_row,
    format_card_total_status_parts,
    provisional_timing_signature,
    reserved_card_status_template,
)
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, format_minute_duration

__all__ = [
    "ExplorationGraph",
]

SKIP_RAIL_GLYPH = "┄"
EDGE_STYLE = "dim"


class ExplorationGraph(VirtualizedCardCanvas[RenderedCard]):
    """Virtualized scrollable canvas rendering the exploration DAG and Watchdog report chain.

    Mounted inside `WorkProgressApp`. Inherits `VirtualizedCardCanvas` line virtualization
    (`render_line` with cached `Strip`s), pre-baked comet/spinner card frames, and viewport culling
    so animation ticks run in O(visible_viewport_rows) regardless of total node count.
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
        """Initialize empty DAG edge buffers and selection state above `VirtualizedCardCanvas`."""
        super().__init__()
        self.selected: GraphNode | None = None
        self.zoom_percent = 100
        self.node_regions: dict[Region, GraphNode] = {}
        self.edge_bits: dict[tuple[int, int], int] = {}
        self.junction_cells: set[tuple[int, int]] = set()
        self.bridge_cells: dict[tuple[int, int], str] = {}
        self.cell_lineages: dict[tuple[int, int], set[tuple[str, str]]] = defaultdict(set)
        self.cell_bit_lineages: dict[tuple[int, int, int], set[tuple[str, str]]] = defaultdict(set)
        self.node_wire_rows: dict[str, set[int]] = defaultdict(set)
        self.edge_arrows: set[tuple[int, int]] = set()
        self.edge_arrows_left: set[tuple[int, int]] = set()
        self.edge_arrows_down: set[tuple[int, int]] = set()
        self.node_boxes: dict[tuple[int, int], tuple[int, Text]] = {}
        self.initial_viewport_centered = False
        self._last_sidecar_projection: SidecarViewProjection | None = None
        self._last_sidecar_width: int = -1
        self._last_prov_width_cap: int | None = None
        self._last_provisional_keys: frozenset[str] = frozenset()
        self._body_rows_cache: dict[tuple[object, ...], tuple[Text, ...]] = {}
        self._baked_card_cache: dict[tuple[object, ...], BakedCometBox] = {}

    def on_resize(self, event: events.Resize) -> None:
        """Reflow responsive sidecar graphs or narrow provisional cards when viewport width changes."""
        if (
            self._last_sidecar_projection is not None
            and event.size.width > 0
            and abs(event.size.width - self._last_sidecar_width) >= 6
        ):
            self.show_items(
                [],
                self.selected,
                (),
                sidecar_projection=self._last_sidecar_projection,
            )
            return
        if (
            self.display
            and self.app.initial_redraw_done
            and self.app.active_graph_mode == "exploration"
            and self.app.provisional_nodes
            and self.provisional_viewport_width_cap() != self._last_prov_width_cap
        ):
            self.app.render_active_upper_graph(
                selection=self.selected,
                allow_auto_fallback=False,
            )

    def show_items(
        self,
        items: list[ExplorationItem],
        selected: GraphNode | None = None,
        watchdog_reports: Sequence[Path] = (),
        provisional_nodes: Sequence[ProvisionalNode] = (),
        *,
        sidecar_projection: SidecarViewProjection | None = None,
    ) -> None:
        """Compute parent-aligned DAG or sidecar graph geometry, rasterize arrows, and render cards.

        Rendering & animation pipeline:
            `layout(items)` (shared `(parent, depth)` skip trunks + barycenter ordering)
                --> resolve single-pass header metadata & per-column elastic `column_widths`
                --> assign departure channels & multi-parent `merge_x` collectors (`╮ / ├► / ╯`)
                --> rasterize `┄ #parent ┄` skip bridges, orthogonal connectors, and `╪` crossings
                --> build structured exploration cards & Watchdog chain cards
                --> `sync_animation_timer()` --> rebuild `canvas_rows` --> `flush_canvas`
        """
        old_size = (self.canvas_width, self.canvas_height)
        self._last_sidecar_projection = sidecar_projection
        self._last_sidecar_width = self.scrollable_content_region.width or self.size.width
        if sidecar_projection is not None:
            self.selected = selected
            self.edge_bits = {}
            self.junction_cells = set()
            self.bridge_cells = {}
            self.cell_lineages = defaultdict(set)
            self.cell_bit_lineages = defaultdict(set)
            self.node_wire_rows = defaultdict(set)
            self.edge_arrows = set()
            self.edge_arrows_left = set()
            self.edge_arrows_down = set()
            self.node_boxes = {}
            self.cards = []
            self.active_nodes = []
            self.node_regions = {}
            self.canvas_width, self.canvas_height = render_sidecar_exploration_graph(
                self,
                sidecar_projection,
                selected=selected,
            )
            self.canvas_rows = [self.build_canvas_row(y) for y in range(self.canvas_height)]
            self.sync_animation_timer()
            self.flush_canvas(layout_changed=(self.canvas_width, self.canvas_height) != old_size)
            return

        scale = self.zoom_percent / 100
        is_mini = self.zoom_percent <= 50
        is_compact = self.zoom_percent < 100
        min_box_width = self.box_width
        max_box_width = self.max_box_width
        gutter_width = 7 if is_mini else (9 if is_compact else max(7, round(GUTTER_WIDTH * scale)))
        column_step = min_box_width + gutter_width
        card_height = 3 if is_mini else (4 if is_compact else max(4, round(CARD_HEIGHT * scale)))
        watchdog_box_width = max(18, round(WATCHDOG_BOX_WIDTH * scale))
        watchdog_gutter = 4 if is_mini else max(5, round(WATCHDOG_GUTTER_WIDTH * scale))
        watchdog_height = WATCHDOG_CARD_HEIGHT
        row_gap = 1 if scale <= 1 else max(1, round(ROW_GAP * scale))

        by_id = self.app.items_by_id or {
            item.exploration_id: item for item in items if item.exploration_id is not None
        }
        if len(self._body_rows_cache) > 4096:
            self._body_rows_cache.clear()
        if len(self._baked_card_cache) > 2048:
            self._baked_card_cache.clear()
        visuals: dict[str, NodeVisualState] = {
            key: self.app.node_visual(item) for key, item in by_id.items()
        }
        statuses: dict[str, DisplayStatus] = {key: vis.status for key, vis in visuals.items()}
        self.selected = selected
        selected_id = selected.exploration_id if isinstance(selected, ExplorationItem) else None
        selected_report = selected if isinstance(selected, Path) else None
        live = self.app.show_live_progress
        now_epoch = time.time()

        parent_graph: dict[str, list[str]] = {
            item.exploration_id: list(dict.fromkeys(item.parent_exploration_ids))
            for item in items
            if item.exploration_id is not None
        }
        topo_depths: dict[str, int] = {}
        for key in TopologicalSorter(parent_graph).static_order():
            for pid in parent_graph.get(key, ()):
                topo_depths.setdefault(pid, 0)
            topo_depths[key] = max(
                (topo_depths.get(pid, -1) + 1 for pid in parent_graph.get(key, ())),
                default=0,
            )

        # Single-pass per-node header metadata, phase timings, and anti-jitter reserved templates.
        node_headers: dict[
            str,
            tuple[
                DisplayStatus | None,
                DisplayStatus | None,
                str,
                str,
                str,
                str,
                str,
                str,
                NodePhaseTimings,
            ],
        ] = {}
        node_subphases: dict[str, LiveItemSubphase | None] = {}
        for key in topo_depths:
            item = by_id.get(key)
            vis = visuals.get(key)
            status = vis.status if vis is not None else None
            subphase = vis.subphase if vis is not None else None
            node_subphases[key] = subphase
            phase_status = None if (item is not None and item.branch_stop_reason) else status
            if vis is not None:
                color = vis.color
                glyph = vis.glyph
                raw_label = self._compact_card_status_label(vis.label)
            else:
                color = "default"
                glyph = "◦"
                raw_label = self.app.tr("External reference")
            timings = self.app.resolve_item_phase_timings(
                item,
                status=status,
                subphase=subphase,
                now_epoch=now_epoch,
            )
            status_label, status_total_label = format_card_total_status_parts(
                raw_label,
                item,
                phase_status,
                timings,
                language=self.app.language,
                compact=is_compact,
                reused_label=self.app.tr("Reused"),
            )
            reserved_status = reserved_card_status_template(
                raw_label,
                item,
                phase_status,
                timings,
                language=self.app.language,
                compact=is_compact,
                reused_label=self.app.tr("Reused"),
            )
            node_headers[key] = (
                status,
                phase_status,
                color,
                glyph,
                raw_label,
                status_label,
                status_total_label,
                reserved_status,
                timings,
            )

        column_widths: dict[int, int] = defaultdict(lambda: min_box_width)
        if topo_depths:
            for key, depth in topo_depths.items():
                if is_mini or min_box_width >= max_box_width:
                    column_widths[depth] = max(column_widths[depth], min_box_width)
                    continue
                item = by_id.get(key)
                status, _, _, glyph, _, _, _, reserved_status, timings = node_headers[key]
                lineage_tag, _ = self.lineage_badge(
                    key,
                    item,
                    status_label=reserved_status,
                    glyph=glyph,
                    box_width=max_box_width,
                )
                owner_tag = (
                    compact_node_owner_badge(
                        self.app,
                        item,
                        max_cells=max(12, max_box_width - 12),
                    )
                    if item is not None
                    else ""
                )
                measured_rows = self.zoom_card_body_rows(
                    item,
                    status,
                    timings=timings,
                    box_width=max_box_width,
                )
                natural_w = measure_card_natural_width(
                    id_prefix="",
                    title=item.name if item else "",
                    status_glyph=glyph,
                    status_label=reserved_status,
                    lineage_tag=lineage_tag,
                    owner_tag=owner_tag,
                    body_rows=measured_rows,
                    min_width=min_box_width,
                    max_width=max_box_width,
                    header_left=f"#{key}",
                )
                column_widths[depth] = max(column_widths[depth], natural_w)

        body_rows_by_key: dict[str, tuple[Text, ...]] = {}
        title_lines_by_key: dict[str, tuple[str, ...]] = {}
        effective_row_counts: dict[str, int] = {}
        for key, item in by_id.items():
            if key is None:
                continue
            col_w = column_widths[topo_depths.get(key, 0)]
            header_entry = node_headers.get(key)
            node_timings = header_entry[8] if header_entry is not None else None
            body_rows = self.zoom_card_body_rows(
                item,
                statuses.get(key),
                timings=node_timings,
                box_width=col_w,
            )
            body_rows_by_key[key] = body_rows
            if is_mini:
                title_lines = (item.name,)
                effective_row_counts[key] = 0
            else:
                title_lines = wrap_card_title(item.name, max(8, col_w - 4), max_lines=2)
                effective_row_counts[key] = len(body_rows) + max(0, len(title_lines) - 1)
            title_lines_by_key[key] = title_lines

        base_positions, edges, heights, _, depths, edge_lineages = layout(
            items,
            body_row_counts=effective_row_counts,
            column_step=column_step,
            card_height=card_height,
            row_gap=row_gap,
        )
        if base_positions:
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

        self.edge_bits = {}
        self.junction_cells = set()
        self.bridge_cells = {}
        self.cell_lineages = defaultdict(set)
        self.cell_bit_lineages = defaultdict(set)
        self.node_wire_rows = defaultdict(set)
        self.edge_arrows = set()
        self.edge_arrows_left = set()
        self.edge_arrows_down = set()
        self.node_boxes = {}
        self.cards = []
        self.active_nodes = []
        self.node_regions = {}
        self.draw_routed_dag_wires(
            positions=positions,
            edges=edges,
            heights=heights,
            depths=depths,
            column_widths=column_widths,
            gutter_width=gutter_width,
            edge_lineages=edge_lineages,
        )

        for key, (x, y) in positions.items():
            if not isinstance(key, str):
                continue
            item = by_id.get(key)
            height = heights[key]
            card_width = column_widths[depths[key]]
            if item:
                self.node_regions[Region(x, y, card_width, height)] = item
            (
                status,
                active_status,
                color,
                glyph,
                raw_label,
                status_label,
                status_total_label,
                reserved_status,
                timings,
            ) = node_headers[key]
            is_selected = key == selected_id
            vis_now = visuals.get(key)
            working = vis_now.working if vis_now is not None else False
            muted = status in ("retired", "rejected")
            lineage_tag, lineage_style = self.lineage_badge(
                key,
                item,
                status_label=reserved_status,
                glyph=glyph,
                box_width=card_width,
            )
            body_rows = body_rows_by_key.get(key, ())
            title_lines = title_lines_by_key.get(key, (item.name if item else "",))
            header_left = f"#{key}"
            header_right = ""
            header_right_style = "dim"
            if is_mini:
                header_left, header_right, header_right_style = self.mini_card_rails(
                    key, item, status=status, status_label=raw_label, glyph=glyph
                )
            elif item is not None:
                rail_budget = card_width - cell_width(header_left) - 9
                owner_tag = (
                    compact_node_owner_badge(
                        self.app,
                        item,
                        max_cells=rail_budget,
                    )
                    if rail_budget >= 5
                    else ""
                )
                if owner_tag:
                    header_right = owner_tag
            card = RenderedCard(
                node=item,
                x=x,
                y=y,
                height=height,
                selected=is_selected,
                color=color,
                muted=muted,
                id_prefix="",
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
                title_lines=title_lines,
                raw_status_label=raw_label,
                status_total_label=status_total_label,
                display_status=status,
                active_status_for_label=active_status,
                subphase=node_subphases.get(key),
                active_phase=timings.active_phase,
                timing_display_sig=timings.display_signature(),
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
        if provisional_nodes:
            prov_width, prov_bottom = self._render_provisional_cards(
                provisional_nodes,
                selected=selected,
                positions=positions,
                heights=heights,
                depths=depths,
                column_widths=column_widths,
                statuses=statuses,
                by_id=by_id,
                min_box_width=min_box_width,
                max_box_width=max_box_width,
                row_gap=row_gap,
                scale=scale,
                is_mini=is_mini,
                is_compact=is_compact,
                live=live,
                now_epoch=now_epoch,
            )
            dag_width = max(dag_width, prov_width)
            dag_bottom = max(dag_bottom, prov_bottom)

        watchdog_width = 0
        total_height = dag_bottom + (CANVAS_PAD_Y if dag_bottom else 0)
        if watchdog_reports:
            watchdog_width, total_height = self.render_watchdog_chain(
                watchdog_reports,
                selected_report=selected_report,
                dag_width=dag_width,
                dag_bottom=dag_bottom,
                watchdog_box_width=watchdog_box_width,
                watchdog_gutter=watchdog_gutter,
                watchdog_height=watchdog_height,
            )

        self.canvas_width = max(dag_width, watchdog_width)
        self.canvas_height = total_height
        self.canvas_rows = [self.build_canvas_row(y) for y in range(self.canvas_height)]
        self.sync_animation_timer()
        self.flush_canvas(layout_changed=(self.canvas_width, self.canvas_height) != old_size)

    def render_watchdog_chain(
        self,
        watchdog_reports: Sequence[Path],
        *,
        selected_report: Path | None,
        dag_width: int,
        dag_bottom: int,
        watchdog_box_width: int,
        watchdog_gutter: int,
        watchdog_height: int,
    ) -> tuple[int, int]:
        """Render the wrapped `Watchdog` report chain below the DAG and return `(width, height)`."""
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
            number = extract_watchdog_review_number(report_path, fallback=index + 1)
            card = RenderedCard(
                node=report_path,
                x=x,
                y=row_y,
                height=watchdog_height,
                selected=report_path == selected_report,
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
            self.node_regions[Region(x, row_y, watchdog_box_width, watchdog_height)] = report_path
            wire_y = node_midpoint(row_y, watchdog_height)
            if col_idx > 0:
                prev_end = x - watchdog_gutter
                arrow_x = x - 2
                self.edge_arrows.add((arrow_x, wire_y))
                self.draw_routed_edge(
                    (prev_end, wire_y), (arrow_x - 1, wire_y), prev_end + 2, set()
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
        return watchdog_width, total_height

    def provisional_viewport_width_cap(self) -> int | None:
        """Return the narrow-viewport provisional card width cap, or `None` on wide screens."""
        raw_view_w = self.scrollable_content_region.width or self.size.width
        if raw_view_w <= 0 and self.app.size.width > 0:
            raw_view_w = max(24, self.app.size.width - 5)
        if raw_view_w <= 0:
            return None
        cap = max(24, raw_view_w - 2 * CANVAS_PAD_X)
        return cap if cap < self.max_box_width else None

    def _render_provisional_cards(
        self,
        provisional_nodes: Sequence[ProvisionalNode],
        *,
        selected: GraphNode | None,
        positions: Mapping[object, tuple[int, int]],
        heights: Mapping[object, int],
        depths: Mapping[object, int],
        column_widths: Mapping[int, int],
        statuses: Mapping[str, DisplayStatus],
        by_id: Mapping[str, ExplorationItem],
        min_box_width: int,
        max_box_width: int,
        row_gap: int,
        scale: float,
        is_mini: bool,
        is_compact: bool,
        live: bool,
        now_epoch: float,
    ) -> tuple[int, int]:
        """Place wire-free 3-row provisional cards beside the active frontier and return `(width, bottom)`."""
        prov_height = 3
        viewport_cap = self.provisional_viewport_width_cap()
        self._last_prov_width_cap = viewport_cap
        prov_max_width = (
            min(max_box_width, viewport_cap) if viewport_cap is not None else max_box_width
        )
        prov_min_width = min(min_box_width, prov_max_width)
        compact_card = prov_max_width < 38
        header_left = (
            "New"
            if ((is_mini or prov_max_width < 34) and self.app.language != "zh")
            else self.app.tr("New node")
        )
        left_cells = Text(header_left, no_wrap=True).cell_len
        completed = self.app.is_completed_session

        prov_specs: list[
            tuple[
                ProvisionalNode,
                bool,
                str,
                str,
                str,
                str,
                str,
                tuple[bool, int],
            ]
        ] = []
        prov_col_width = prov_min_width
        for pnode in provisional_nodes:
            vis = resolve_provisional_visual(
                pnode,
                live=live,
                completed=completed,
                language=self.app.language,
                mini=is_mini,
                compact_card=compact_card,
            )
            working = vis.working
            color = vis.color
            glyph = vis.glyph
            status_label = vis.card_label
            elapsed_s, has_elapsed = self.app.resolve_provisional_timing(
                pnode,
                now_epoch=now_epoch,
            )
            dur_label = format_minute_duration(elapsed_s) if has_elapsed else ""
            timing_sig = provisional_timing_signature(elapsed_s, has_elapsed=has_elapsed)
            sub_parts: list[str] = []
            if pnode.parent_anchor_ids and not is_mini:
                sub_parts.append(
                    format_parent_lineage_tag(
                        pnode.parent_anchor_ids,
                        max_cells=14,
                        language=self.app.language,
                    )
                )
            if working and pnode.active_subagents > 0 and not is_mini:
                sub_parts.append(
                    self.app.tr("sub {active}/{limit}").format(
                        active=pnode.active_subagents,
                        limit=pnode.max_subagents,
                    )
                    if pnode.max_subagents is not None and pnode.max_subagents > 0
                    else self.app.tr("sub {active}").format(active=pnode.active_subagents)
                )
            sub_tag = "  ".join(p for p in sub_parts if p)
            if not is_mini and prov_min_width < prov_max_width:
                owner_preview = compact_provisional_owner_badge(
                    pnode.agent,
                    pnode.model,
                    max_cells=max(6, prov_max_width - left_cells - 9),
                )
                reserved_dur = (
                    (dur_label if cell_width(dur_label) > 6 else "9h 59m") if working else dur_label
                )
                reserved_status = (
                    f"{status_label}  {reserved_dur}" if reserved_dur else status_label
                )
                natural_w = measure_card_natural_width(
                    id_prefix="",
                    title="",
                    status_glyph=glyph,
                    status_label=reserved_status,
                    lineage_tag=sub_tag,
                    owner_tag=owner_preview,
                    body_rows=(),
                    min_width=prov_min_width,
                    max_width=prov_max_width,
                    header_left=header_left,
                )
                prov_col_width = max(prov_col_width, natural_w)
            prov_specs.append(
                (pnode, working, color, glyph, status_label, dur_label, sub_tag, timing_sig)
            )

        if positions:
            provisional_gap = 4 if is_mini else (5 if is_compact else max(6, round(7 * scale)))
            explicit_anchor_keys = [
                pid
                for pnode, *_ in prov_specs
                for pid in pnode.parent_anchor_ids
                if pid in positions
            ]
            active_keys = [
                k
                for k in positions
                if isinstance(k, str)
                and (
                    statuses.get(k) in ACTIVE_STATUSES or statuses.get(k) == "queued_for_experiment"
                )
                and not (by_id.get(k) is not None and by_id[k].branch_stop_reason)
            ]
            if explicit_anchor_keys:
                deepest_explicit = max(depths[k] for k in explicit_anchor_keys)
                anchor_keys = [k for k in explicit_anchor_keys if depths[k] == deepest_explicit]
            elif active_keys:
                deepest_active = max(depths[k] for k in active_keys)
                anchor_keys = [k for k in active_keys if depths[k] == deepest_active]
            else:
                mature_keys = [
                    k for k in positions if isinstance(k, str) and statuses.get(k) == "mature"
                ]
                if mature_keys:
                    deepest_mature = max(depths[k] for k in mature_keys)
                    anchor_keys = [k for k in mature_keys if depths[k] == deepest_mature]
                else:
                    anchor_keys = [k for k in positions if isinstance(k, str)]
            anchor_mids = [node_midpoint(positions[k][1], heights[k]) for k in anchor_keys] or [
                CANVAS_PAD_Y
            ]
            total_prov_h = len(prov_specs) * prov_height + max(0, len(prov_specs) - 1) * row_gap
            anchor_mid_y = round(sum(anchor_mids) / len(anchor_mids))
            start_y = max(CANVAS_PAD_Y, anchor_mid_y - total_prov_h // 2)
            band_top = start_y - row_gap
            band_bottom = start_y + total_prov_h + row_gap
            anchor_right_edge = max(
                (positions[k][0] + column_widths[depths[k]] for k in anchor_keys),
                default=CANVAS_PAD_X,
            )
            band_right_edge = anchor_right_edge
            for key, (kx, ky) in positions.items():
                kh = heights[key]
                if ky < band_bottom and (ky + kh) > band_top:
                    band_right_edge = max(band_right_edge, kx + column_widths[depths[key]])
            for (ex, ey), mask in self.edge_bits.items():
                if mask and band_top <= ey < band_bottom:
                    band_right_edge = max(band_right_edge, ex + 1)
            for ax, ay in self.edge_arrows:
                if band_top <= ay < band_bottom:
                    band_right_edge = max(band_right_edge, ax + 1)
            for bx, by in self.bridge_cells:
                if band_top <= by < band_bottom:
                    band_right_edge = max(band_right_edge, bx + 1)
            prov_x = band_right_edge + provisional_gap
        else:
            prov_x = CANVAS_PAD_X
            start_y = CANVAS_PAD_Y

        right_budget = max(6, prov_col_width - left_cells - 9)
        cursor_y = start_y
        for (
            pnode,
            working,
            color,
            glyph,
            status_label,
            dur_label,
            sub_tag,
            timing_sig,
        ) in prov_specs:
            owner_badge = compact_provisional_owner_badge(
                pnode.agent,
                pnode.model,
                max_cells=right_budget,
            )
            card = RenderedCard(
                node=pnode,
                x=prov_x,
                y=cursor_y,
                height=prov_height,
                selected=nodes_equal(pnode, selected),
                color=color,
                muted=False,
                id_prefix="",
                title="",
                status_label=status_label,
                status_glyph=glyph,
                lineage_tag=sub_tag,
                lineage_style="dim",
                body_rows=(),
                working=working,
                width=prov_col_width,
                mini=False,
                header_left=header_left,
                header_right=owner_badge,
                header_right_style="dim",
                title_lines=(),
                raw_status_label=status_label,
                status_total_label=dur_label,
                timing_display_sig=timing_sig,
            )
            self.node_regions[Region(prov_x, cursor_y, prov_col_width, prov_height)] = pnode
            self.cards.append(card)
            if working:
                self.active_nodes.append(card)
            self.paint_card(card)
            cursor_y += prov_height + row_gap

        prov_bottom = cursor_y - row_gap if prov_specs else 0
        current_prov_keys = frozenset(f"{p.workgroup}/{p.agent}" for p, *_ in prov_specs)
        newly_added_prov = bool(current_prov_keys - self._last_provisional_keys)
        self._last_provisional_keys = current_prov_keys
        prov_right = prov_x + prov_col_width + CANVAS_PAD_X
        if (
            live
            and newly_added_prov
            and self.initial_viewport_centered
            and (view_w := (self.scrollable_content_region.width or self.size.width)) > 0
            and prov_right > int(self.scroll_offset.x) + view_w
        ):
            target_x = max(0.0, float(prov_right - view_w))
            self.call_after_refresh(
                lambda tx=target_x: self.scroll_to(
                    x=min(float(self.max_scroll_x), tx),
                    y=float(self.scroll_offset.y),
                    animate=False,
                    immediate=True,
                )
            )
        return (prov_right, prov_bottom)

    def update_selection(self, selected: GraphNode | None) -> None:
        """Update deselected/selected card borders and connected lineage wires without re-layout."""
        old_id = wire_selection_id(self.selected)
        new_id = wire_selection_id(selected)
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
            self.invalidate_canvas_rows(row_y, row_y + 1)
        self.refresh()

    def tick_live_durations(self, *, now_epoch: float | None = None) -> None:
        """Incrementally update minute-granularity total and phase labels ONLY on minute crossings."""
        if not self.cards or not self.app.show_live_progress:
            return
        resolved_now = time.time() if now_epoch is None else now_epoch
        is_compact = self.zoom_percent < 100
        doc_top, doc_bottom = self.visible_doc_range()
        dirty_min: int | None = None
        dirty_max = -1
        for card in self.cards:
            if isinstance(card.node, ProvisionalNode):
                if not card.working:
                    continue
                elapsed_s, has_elapsed = self.app.resolve_provisional_timing(
                    card.node,
                    now_epoch=resolved_now,
                )
                prov_sig = provisional_timing_signature(elapsed_s, has_elapsed=has_elapsed)
                if prov_sig == card.timing_display_sig:
                    continue
                card.timing_display_sig = prov_sig
                next_dur = format_minute_duration(elapsed_s) if has_elapsed else ""
                if next_dur == card.status_total_label:
                    continue
                card.status_total_label = next_dur
                card.baked = None
                self.paint_card(card)
                self.invalidate_canvas_rows(card.y, card.y + card.height)
                if card.y + card.height > doc_top and card.y < doc_bottom:
                    r0 = max(doc_top, card.y)
                    r1 = min(doc_bottom, card.y + card.height)
                    if dirty_min is None or r0 < dirty_min:
                        dirty_min = r0
                    dirty_max = max(dirty_max, r1)
                continue
            if card.active_phase is None or card.mini or not isinstance(card.node, ExplorationItem):
                continue
            timings = self.app.resolve_item_phase_timings(
                card.node,
                status=card.display_status,
                subphase=card.subphase,
                now_epoch=resolved_now,
            )
            next_sig = timings.display_signature()
            if next_sig == card.timing_display_sig:
                continue
            card.timing_display_sig = next_sig
            card.active_phase = timings.active_phase
            next_status, next_total = format_card_total_status_parts(
                card.raw_status_label,
                card.node,
                card.active_status_for_label,
                timings,
                language=self.app.language,
                compact=is_compact,
                reused_label=self.app.tr("Reused"),
            )
            next_rows = self.zoom_card_body_rows(
                card.node,
                card.display_status,
                timings=timings,
                box_width=card.width,
            )
            max_body_slots = max(0, card.height - 2 - max(1, len(card.title_lines)) - 1)
            if len(next_rows) > max_body_slots:
                next_rows = next_rows[:max_body_slots]
            if (
                next_status == card.status_label
                and next_total == card.status_total_label
                and tuple(r.markup for r in next_rows) == tuple(r.markup for r in card.body_rows)
            ):
                continue
            card.status_label = next_status
            card.status_total_label = next_total
            card.body_rows = next_rows
            card.baked = None
            self.paint_card(card)
            self.invalidate_canvas_rows(card.y, card.y + card.height)
            if card.y + card.height > doc_top and card.y < doc_bottom:
                r0 = max(doc_top, card.y)
                r1 = min(doc_bottom, card.y + card.height)
                if dirty_min is None or r0 < dirty_min:
                    dirty_min = r0
                dirty_max = max(dirty_max, r1)
        if dirty_min is not None and dirty_max > dirty_min and self.display and self.is_mounted:
            v_pad = self.vertical_pad_offset()
            screen_y = dirty_min + v_pad - int(self.scroll_offset.y)
            self.refresh(Region(0, max(0, screen_y), self.size.width, dirty_max - dirty_min))

    def paint_card(self, card: RenderedCard) -> None:
        """Rasterize `card`'s pre-baked box rows into `self.node_boxes` in O(1)."""
        baked = card.baked
        if baked is None:
            bake_key = (
                card.id_prefix,
                card.title,
                card.status_label,
                card.status_total_label,
                card.status_glyph,
                card.lineage_tag,
                card.lineage_style,
                card.color,
                card.muted,
                card.selected,
                card.working,
                card.width,
                card.height,
                card.mini,
                card.header_left,
                card.header_right,
                card.header_right_style,
                card.title_lines,
                tuple(row.markup for row in card.body_rows),
            )
            cached_baked = self._baked_card_cache.get(bake_key)
            if cached_baked is None:
                cached_baked = bake_node_card(card)
                self._baked_card_cache[bake_key] = cached_baked
            baked = cached_baked
            card.baked = baked
        tick = self.anim_tick if card.working else None
        card.painted_tick = tick
        for offset, line in enumerate(baked.frame(tick)):
            self.node_boxes[card.x, card.y + offset] = (card.width, line)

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

    def draw_routed_dag_wires(
        self,
        *,
        positions: Mapping[object, tuple[int, int]],
        edges: Sequence[tuple[object, object]],
        heights: Mapping[object, int],
        depths: Mapping[object, int],
        column_widths: Mapping[int, int],
        gutter_width: int,
        edge_lineages: Mapping[tuple[object, object], set[tuple[str, str]]],
        bridge_label_prefix_strip: str = "",
    ) -> None:
        """Route skip-level bridges, staggered column lanes, and incoming merge junctions onto `self`."""
        incoming: dict[str, list[object]] = defaultdict(list)
        for src, dst in edges:
            if isinstance(dst, str):
                incoming[dst].append(src)
        for srcs in incoming.values():
            srcs.sort(key=lambda s: node_midpoint(positions[s][1], heights[s]))

        col_sources: dict[int, list[object]] = defaultdict(list)
        for src, _ in edges:
            sx = positions[src][0]
            if src not in col_sources[sx]:
                col_sources[sx].append(src)
        source_channels: dict[tuple[int, object], int] = {}
        usable = max(1, gutter_width - 5)
        for sx, grp in col_sources.items():
            ordered = sorted(grp, key=lambda k: node_midpoint(positions[k][1], heights[k]))
            start_lane = max(0, (usable - min(len(ordered), usable)) // 2)
            for idx, s_node in enumerate(ordered):
                source_channels[sx, s_node] = (start_lane + idx) % usable

        waypoint_lineages: dict[tuple[str, int], set[tuple[str, str]]] = defaultdict(set)
        for (src, dst), pairs in edge_lineages.items():
            if isinstance(src, tuple):
                waypoint_lineages[src].update(pairs)
            if isinstance(dst, tuple):
                waypoint_lineages[dst].update(pairs)
        for key, (wx, wy) in positions.items():
            if isinstance(key, tuple):
                lbl = str(key[0])
                if bridge_label_prefix_strip:
                    lbl = lbl.removeprefix(bridge_label_prefix_strip)
                self.draw_skip_level_bridge(
                    wx,
                    wy,
                    lbl,
                    waypoint_lineages.get(key, set()),
                    box_width=column_widths[depths[key]],
                )

        for src, dst in edges:
            if isinstance(dst, str):
                continue
            sx, sy = positions[src]
            tx, ty = positions[dst]
            start_x = sx + column_widths[depths[src]]
            self.draw_routed_edge(
                (start_x, node_midpoint(sy, heights[src])),
                (tx - 1, ty),
                start_x + 1 + source_channels[sx, src],
                edge_lineages.get((src, dst), set()),
            )

        for target, srcs in incoming.items():
            tx, ty = positions[target]
            th = heights[target]
            center_y = node_midpoint(ty, th)
            arrow_x = tx - 2
            if len(srcs) == 1:
                src = srcs[0]
                sx, sy = positions[src]
                start_x = sx + column_widths[depths[src]]
                pairs = edge_lineages.get((src, target), set())
                self.edge_arrows.add((arrow_x, center_y))
                self.record_cell_lineages(arrow_x, center_y, pairs)
                self.draw_routed_edge(
                    (start_x, node_midpoint(sy, heights[src])),
                    (arrow_x - 1, center_y),
                    start_x + 1 + source_channels[sx, src],
                    pairs,
                )
                continue

            merge_x = tx - 3
            merged_pairs: set[tuple[str, str]] = set()
            for attach_y, src in zip(merge_branch_rows(ty, th, len(srcs)), srcs, strict=True):
                sx, sy = positions[src]
                start_x = sx + column_widths[depths[src]]
                pairs = edge_lineages.get((src, target), set())
                merged_pairs.update(pairs)
                self.draw_routed_edge(
                    (start_x, node_midpoint(sy, heights[src])),
                    (merge_x - 1, attach_y),
                    start_x + 1 + source_channels[sx, src],
                    pairs,
                )
                self.add_edge_bits(merge_x, attach_y, LINE_LEFT, pairs)
                self.junction_cells.add((merge_x, attach_y))
                if attach_y != center_y:
                    step = 1 if center_y > attach_y else -1
                    out_b = LINE_DOWN if step > 0 else LINE_UP
                    in_b = LINE_UP if step > 0 else LINE_DOWN
                    for wy in range(attach_y, center_y, step):
                        self.add_edge_bits(merge_x, wy, out_b, pairs)
                        self.add_edge_bits(merge_x, wy + step, in_b, pairs)
                self.add_edge_bits(merge_x, center_y, LINE_RIGHT, pairs)
            self.junction_cells.add((merge_x, center_y))
            self.edge_arrows.add((arrow_x, center_y))
            self.record_cell_lineages(arrow_x, center_y, merged_pairs)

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
        if (x, y) in self.edge_arrows_left:
            return (
                ARROWHEAD_LEFT,
                self.lineage_style_for(self.cell_lineages.get((x, y)), selected_id),
            )
        if (x, y) in self.edge_arrows_down:
            return (
                ARROWHEAD_DOWN,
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
        selected_id = wire_selection_id(self.selected)
        return compose_box_and_wire_row(
            self.canvas_width,
            y,
            self.node_boxes,
            lambda cx, cy: self.resolve_edge_cell(cx, cy, selected_id),
        )

    def _compact_card_status_label(self, raw_label: str) -> str:
        """Shorten verbose English status phrases on compact cards while keeping `(Paused)`."""
        if self.app.language == "zh":
            return raw_label
        if self.zoom_percent < 100:
            for full_prefix, short_prefix in (
                ("Queued for experiment", "Queued for eval"),
                ("Queued for review", "Review queued"),
                ("Awaiting conclusion", "To conclude"),
                ("Experimenting (", "Eval ("),
                ("Reviewing (", "Review ("),
            ):
                if raw_label.startswith(full_prefix):
                    return short_prefix + raw_label.removeprefix(full_prefix)
        return raw_label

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
        resolved_width = box_width if box_width is not None else self.box_width
        left_cells = Text(f"{glyph} {status_label}".strip(), no_wrap=True).cell_len
        if self.zoom_percent < 100:
            if len(item.parent_exploration_ids) <= 1:
                return ("", "dim")
            compact_budget = resolved_width - 4 - left_cells - 2
            if compact_budget < 4:
                return ("", "dim")
            parents = [f"#{pid}" for pid in item.parent_exploration_ids if pid]
            candidates = [
                " ".join(parents[:3]) if len(parents) <= 3 else f"{parents[0]} {parents[1]} …",
                f"{parents[0]} …" if len(parents) > 1 else parents[0],
            ]
            for cand in candidates:
                if Text(cand, no_wrap=True).cell_len <= compact_budget:
                    return (cand, "dim")
            return ("", "dim")
        max_cells = max(4, resolved_width - 4 - left_cells - 3)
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
        timings: NodePhaseTimings | None = None,
        box_width: int | None = None,
    ) -> tuple[Text, ...]:
        """Return zoom-appropriate body rows (`0` at 50%, `0..1` at 75%, phase + metrics at 100%+)."""
        if self.zoom_percent <= 50 or item is None:
            return ()
        resolved_timings = (
            self.app.resolve_item_phase_timings(item, status=status) if timings is None else timings
        )
        if self.zoom_percent < 100:
            resolved_width = box_width if box_width is not None else self.box_width
            inner_width = max(12, resolved_width - 4)
            node_sessions = (
                self.app.node_inner_sessions.get(item.exploration_id, ())
                if item.exploration_id
                else ()
            )
            if node_sessions:
                return (
                    format_node_sessions_card_row(
                        node_sessions,
                        language=self.app.language,
                        inner_width=inner_width,
                    ),
                )
            metric_or_alert = layout_card_rows(
                self.card_metric_or_stage_rows(item, status, language=self.app.language),
                inner_width=inner_width,
            )
            if metric_or_alert:
                return metric_or_alert[:1]
            phase_row = format_card_phase_breakdown_row(
                resolved_timings,
                status=status,
                language=self.app.language,
                inner_width=inner_width,
                muted=status in ("retired", "rejected"),
            )
            return (phase_row,) if phase_row is not None else ()
        return self.card_body_rows(item, status, timings=resolved_timings, box_width=box_width)

    def mini_card_rails(
        self,
        key: str,
        item: ExplorationItem | None,
        *,
        status: DisplayStatus | None,
        status_label: str,
        glyph: str,
    ) -> tuple[str, str, str]:
        """Return `(header_left, header_right, header_right_style)` for `50%` 3-row mini cards.

        The right rail shows the lead metric's net delta vs the strongest measured parent in the
        same semantic colors as full cards, preferring a moving official delta over a screen one.
        """
        left = f"#{key} {glyph}".strip()
        if item is None:
            return (left, "", "dim")
        if key == BASELINE_ID:
            return (left, self.app.tr("Baseline"), "dim")

        items_by_id = self.app.items_by_id or {
            it.exploration_id: it for it in self.app.items if it.exploration_id is not None
        }
        reference_measured = [
            m for m in item.measurements if m.status == "reference" and m.value is not None
        ]
        for status_name in ("valid", "reference"):
            measured = [
                m for m in item.measurements if m.status == status_name and m.value is not None
            ]
            if not measured:
                continue
            lead = select_card_measurements(
                measured,
                self.app.baselines,
                is_baseline=False,
                max_rows=1,
                allow_reference=status_name == "reference",
            )[0]
            row, gain = self.card_metric_row(
                item,
                lead,
                items_by_id=items_by_id,
                multi_condition=False,
                language=self.app.language,
            )
            moving = gain is not None and abs(gain) > 0.05
            if moving or status_name == "reference" or not reference_measured:
                if row.delta:
                    return (left, row.delta, row.delta_style)
                return (left, format_card_metric(row.value, row.unit, sig_figs=3), row.value_style)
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
    ) -> Text:
        """Return a 1-line summary joining the card's colored metric or stage rows for `Overview`."""
        footer = Text(no_wrap=True)
        if item is None:
            return footer
        for row in self.card_metric_or_stage_rows(item, status, language=self.app.language):
            part = format_compact_metric_row(row) if isinstance(row, CardMetricRow) else row
            if not part.plain:
                continue
            if footer.plain:
                footer.append("   ")
            footer.append_text(part)
        return footer

    def card_body_rows(
        self,
        item: ExplorationItem | None,
        status: DisplayStatus | None,
        *,
        timings: NodePhaseTimings | None = None,
        box_width: int | None = None,
    ) -> tuple[Text, ...]:
        """Return optional session row, 1-line per-phase timing breakdown, and aligned metric rows."""
        if item is None:
            return (Text(),)
        language = self.app.language
        resolved_width = box_width if box_width is not None else self.box_width
        inner_width = max(12, resolved_width - 4)
        resolved_timings = (
            self.app.resolve_item_phase_timings(item, status=status) if timings is None else timings
        )
        node_sessions = (
            self.app.node_inner_sessions.get(item.exploration_id, ()) if item.exploration_id else ()
        )
        baseline_sig = tuple(
            (k, b.value, b.source.exploration_id) for k, b in sorted(self.app.baselines.items())
        )
        meas_sig = tuple(
            (
                m.condition,
                m.metric,
                m.value,
                m.unit,
                m.direction,
                m.status,
                tuple((p.exploration_id, p.value) for p in m.parents),
            )
            for m in item.measurements
        )
        cache_key = (
            item.exploration_id,
            item.status,
            item.branch_stop_reason,
            item.cleanup_pending,
            item.estimated_seconds,
            tuple(item.parent_exploration_ids),
            meas_sig,
            status,
            resolved_width,
            language,
            self.app.show_live_progress,
            resolved_timings.display_signature(),
            node_sessions,
            baseline_sig,
            len(self.app.items) if item.exploration_id == BASELINE_ID else 0,
        )
        cached = self._body_rows_cache.get(cache_key)
        if cached is not None:
            return cached
        phase_row = format_card_phase_breakdown_row(
            resolved_timings,
            status=status,
            language=language,
            inner_width=inner_width,
            muted=status in ("retired", "rejected"),
        )
        detail_rows = layout_card_rows(
            self.card_metric_or_stage_rows(item, status, language=language),
            inner_width=inner_width,
        )
        rows: list[Text] = []
        if node_sessions:
            rows.append(
                format_node_sessions_card_row(
                    node_sessions,
                    language=language,
                    inner_width=inner_width,
                )
            )
        if phase_row is not None:
            rows.append(phase_row)
        rows.extend(detail_rows)
        result = tuple(rows)
        self._body_rows_cache[cache_key] = result
        return result

    def card_metric_row(
        self,
        item: ExplorationItem,
        measurement: ExperimentMetricResult,
        *,
        items_by_id: Mapping[str, ExplorationItem],
        multi_condition: bool,
        language: UiLanguage,
    ) -> tuple[CardMetricRow, float | None]:
        """Build one card metric row led by its net delta vs the strongest measured parent.

        Falls back to `#0` when the node descends straight from `#0` or no non-`#0` ancestor
        measured this metric. Colors derive from the very delta shown (`gain_tier`), so a row can
        never read green while it regressed against its parent; when that anchor is a non-`#0`
        parent the row also carries the quiet cumulative change vs `#0` (official vs official,
        screen vs `#0`'s same-name screen baseline). Returns the row plus the net delta (`None`
        without any comparison) so callers rank moving rows ahead of flat ones.
        """
        is_reference = measurement.status == "reference"
        key = comparison_key(measurement)
        condition = (
            measurement.scope.strip()
            if (measurement.scope and measurement.scope.strip().lower() != "global")
            else ""
        ) or (compact_condition_label(measurement.condition) if multi_condition else "")
        metric = abbreviate_metric_name(measurement.metric, language)
        primary_gain: float | None = None
        base_gain: float | None = None
        anchor_id = ""
        baselines = self.app.effective_baselines
        if item.exploration_id != BASELINE_ID:
            base_gain = improvement_percent(
                measurement, baselines.get(key), allow_reference=is_reference
            )
            strongest = resolve_parent_metric_anchors(
                item,
                key,
                items_by_id,
                same_run_controls=measurement.parents,
                allow_reference=is_reference,
                candidate_is_reference=is_reference,
            ).strongest_parent
            parent_gain = (
                relative_improvement_percent(
                    measurement, strongest.value, allow_reference=is_reference
                )
                if strongest is not None
                else None
            )
            if strongest is not None and parent_gain is not None:
                primary_gain, anchor_id = parent_gain, strongest.resolved_id
            elif base_gain is not None:
                primary_gain, anchor_id = base_gain, BASELINE_ID
            elif fallback_gains := measurement_parent_gains(
                item,
                measurement,
                baselines=baselines,
                items_by_id=items_by_id,
                allow_reference=is_reference,
            ):
                primary_gain = min(fallback_gains)
        value_style, delta_style = gain_tier_styles(
            gain_tier(primary_gain, base_gain), is_reference=is_reference
        )
        show_baseline_delta = base_gain is not None and anchor_id not in ("", BASELINE_ID)
        baseline_delta_style = (
            gain_tier_styles(gain_tier(base_gain, base_gain), is_reference=is_reference)[1]
            .removeprefix("bold ")
            .strip()
            if show_baseline_delta
            else "dim"
        )
        row = CardMetricRow(
            condition=condition,
            metric=metric,
            value=measurement.value,
            unit=measurement.unit,
            delta=(
                format_card_delta(measurement.direction, primary_gain)
                if primary_gain is not None
                else ""
            ),
            anchor_id=anchor_id,
            baseline_delta=(
                format_card_delta(measurement.direction, base_gain)
                if show_baseline_delta and base_gain is not None
                else ""
            ),
            value_style=value_style,
            delta_style=delta_style,
            baseline_delta_style=baseline_delta_style,
        )
        return row, primary_gain

    def card_metric_or_stage_rows(
        self,
        item: ExplorationItem,
        status: DisplayStatus | None,
        *,
        language: UiLanguage,
    ) -> tuple[CardMetricRow | Text, ...]:
        """Return up to three metric rows (eight on `#0`) or a non-redundant failure/stop notice."""
        valid_measured = [
            m for m in item.measurements if m.status == "valid" and m.value is not None
        ]
        reference_measured = filter_distinct_reference_measurements(
            valid_measured,
            [m for m in item.measurements if m.status == "reference" and m.value is not None],
        )
        failed_count = sum(1 for m in item.measurements if m.status == "failed")
        multi_condition = self.has_multiple_conditions(item)
        is_baseline = item.exploration_id == BASELINE_ID

        baselines = self.app.effective_baselines
        if valid_measured or reference_measured:
            items_by_id = self.app.effective_items_by_id or {
                it.exploration_id: it for it in self.app.items if it.exploration_id is not None
            }
            condition_rank: dict[str, int] = {}
            for idx, key in enumerate(baselines):
                cond_key = compact_condition_label(key[0]) or key[0]
                condition_rank.setdefault(cond_key, idx)

            def measurement_order_key(
                measurement: ExperimentMetricResult, seq: int
            ) -> tuple[int, int]:
                cond_key = compact_condition_label(measurement.condition) or measurement.condition
                return (condition_rank.get(cond_key, len(condition_rank)), seq)

            def build_row(
                measurement: ExperimentMetricResult,
            ) -> tuple[CardMetricRow, float | None]:
                return self.card_metric_row(
                    item,
                    measurement,
                    items_by_id=items_by_id,
                    multi_condition=multi_condition,
                    language=language,
                )

            if is_baseline:
                condition_priority: dict[str, tuple[int, int]] = {}
                if len(condition_rank) > 3:
                    pos_nodes: dict[str, set[str]] = defaultdict(set)
                    moved_nodes: dict[str, set[str]] = defaultdict(set)
                    for other in items_by_id.values():
                        oid = other.exploration_id
                        if not oid or oid == BASELINE_ID:
                            continue
                        for om in other.measurements:
                            ck = compact_condition_label(om.condition) or om.condition
                            if om.status == "reference" and om.value is not None:
                                moved_nodes[ck].add(oid)
                            elif om.status == "valid" and om.value is not None:
                                og = improvement_percent(om, baselines.get(comparison_key(om)))
                                if og is not None and abs(og) > 0.05:
                                    moved_nodes[ck].add(oid)
                                    if og > 0.05:
                                        pos_nodes[ck].add(oid)
                    condition_priority = {
                        ck: (len(pos_nodes[ck]), len(moved_nodes[ck])) for ck in condition_rank
                    }
                baseline_rows: list[CardMetricRow | Text] = []
                if valid_measured:
                    chosen_base_valid = select_card_measurements(
                        valid_measured,
                        baselines,
                        is_baseline=True,
                        max_rows=5,
                        condition_priority=condition_priority or None,
                    )
                    baseline_rows.extend(build_row(m)[0] for m in chosen_base_valid)
                if reference_measured and len(baseline_rows) < MAX_BASELINE_CARD_METRIC_ROWS:
                    valid_headline_metrics = {m.metric for m in valid_measured}
                    primary_base_refs = [
                        m for m in reference_measured if m.metric in valid_headline_metrics
                    ]
                    chosen_base_ref = select_card_measurements(
                        primary_base_refs or reference_measured,
                        baselines,
                        is_baseline=True,
                        max_rows=MAX_BASELINE_CARD_METRIC_ROWS - len(baseline_rows),
                        allow_reference=True,
                    )
                    baseline_rows.extend(build_row(m)[0] for m in chosen_base_ref)
                return tuple(baseline_rows)

            moving_rows: list[tuple[tuple[int, int], CardMetricRow]] = []
            flat_rows: list[tuple[tuple[int, int], CardMetricRow]] = []
            row_seq = 0
            if valid_measured:
                for measurement in select_card_measurements(
                    valid_measured, baselines, is_baseline=False
                ):
                    row, gain = build_row(measurement)
                    entry = (measurement_order_key(measurement, row_seq), row)
                    row_seq += 1
                    if gain is not None and abs(gain) <= 0.05:
                        flat_rows.append(entry)
                    else:
                        moving_rows.append(entry)

            ref_rows: list[tuple[tuple[int, int], CardMetricRow]] = []
            if reference_measured and len(moving_rows) < MAX_CARD_METRIC_ROWS:
                valid_conds = {
                    compact_condition_label(m.condition) or m.condition for m in valid_measured
                }
                candidate_refs = (
                    [
                        m
                        for m in reference_measured
                        if (compact_condition_label(m.condition) or m.condition) not in valid_conds
                    ]
                    if valid_measured
                    else reference_measured
                )
                ref_budget = MAX_CARD_METRIC_ROWS - len(moving_rows) - (1 if flat_rows else 0)
                if ref_budget <= 0 and not moving_rows:
                    ref_budget = 2
                if candidate_refs and ref_budget > 0:
                    for measurement in select_card_measurements(
                        candidate_refs,
                        baselines,
                        is_baseline=False,
                        max_rows=ref_budget,
                        allow_reference=True,
                    ):
                        ref_rows.append(
                            (measurement_order_key(measurement, row_seq), build_row(measurement)[0])
                        )
                        row_seq += 1
            picked_rows = [*moving_rows, *ref_rows, *flat_rows][:MAX_CARD_METRIC_ROWS]
            picked_rows.sort(key=lambda pair: pair[0])
            return tuple(row for _, row in picked_rows)

        if failed_count:
            if status in ("pending_confirmation", "approved", "exploring"):
                return (Text(self.app.tr("Revising for retry"), style=COLOR_BLUE),)
            if is_baseline and status == "mature":
                return (
                    Text(self.app.tr("Default config OOM (see child control)"), style=COLOR_AMBER),
                )
            template = "Baseline failed ({count})" if is_baseline else "Evaluation failed ({count})"
            return (Text(self.app.tr(template).format(count=failed_count), style=COLOR_ROSE),)

        if item.branch_stop_reason and not self.app.node_visual(item).inactive_label:
            return (Text(self.app.tr("Stopped"), style="dim"),)
        return ()

    def has_multiple_conditions(self, item: ExplorationItem) -> bool:
        """Return whether baselines or `item` span multiple distinct benchmark conditions."""
        conditions = {
            compact_condition_label(key[0])
            for key in self.app.effective_baselines
            if key[0].strip()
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
            return 36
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
        """Center active/provisional frontier on live runs, or `#0` at the left edge on replays."""
        if self.initial_viewport_centered or not self.node_regions:
            return
        view_h = self.scrollable_content_region.height or self.size.height
        view_w = self.scrollable_content_region.width or self.size.width
        if view_h <= 0:
            return
        prov_region = (
            next(
                (
                    region
                    for region, node in self.node_regions.items()
                    if isinstance(node, ProvisionalNode)
                ),
                None,
            )
            if self.app.show_live_progress
            else None
        )
        target_region = prov_region or next(
            (
                region
                for region, node in self.node_regions.items()
                if (isinstance(node, ExplorationItem) and node.exploration_id == BASELINE_ID)
                or (isinstance(node, CheckerVerdictNode) and node.exploration_id == BASELINE_ID)
            ),
            self.selected_region(),
        )
        if target_region is None:
            return
        self.initial_viewport_centered = True
        center_y = target_region.y + target_region.height // 2
        target_y = max(0.0, min(float(self.max_scroll_y), float(center_y - view_h // 2)))
        if prov_region is not None and view_w > 0:
            right_edge = prov_region.x + prov_region.width + CANVAS_PAD_X
            target_x = (
                0.0
                if right_edge <= view_w
                else max(0.0, min(float(self.max_scroll_x), float(right_edge - view_w)))
            )
        else:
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

    async def toggle_node_detail_tab(self, exploration_id: str) -> None:
        """Open `Proposal` (or flip to `Experiments` when `Proposal` is already open) for `exploration_id`."""
        next_tab = (
            "experiment"
            if (self.app.details_visible and self.app.details.tab == "proposal-tab")
            else "proposal-tab"
        )
        await self.app.action_jump_to_node(exploration_id, next_tab)

    async def action_activate_selected(self) -> None:
        """Drill into the selected node's child session or live member terminal on `Enter`."""
        node = self.selected
        if isinstance(node, ProvisionalNode):
            await self.app.action_activate_team_member(
                node.workgroup,
                node.agent,
                prior_agents=node.prior_agents,
            )
            return
        if isinstance(node, ExplorationItem) and node.exploration_id:
            node_sessions = self.app.node_inner_sessions.get(node.exploration_id, ())
            if node_sessions:
                await self.app.action_open_inner_session(
                    node_sessions[0].name,
                    from_node_id=node.exploration_id,
                )
                return
            if await self.app.focus_active_item_terminal(node):
                return
            await self.toggle_node_detail_tab(node.exploration_id)
        elif isinstance(node, CheckerVerdictNode) and node.exploration_id:
            await self.toggle_node_detail_tab(node.exploration_id)
        elif node is not None:
            self.post_message(self.Selected(node))

    async def on_click(self, event: events.Click) -> None:
        """Select the clicked card, or drill straight into its child session or live terminal on double click."""
        if self.pan_suppress_click:
            self.pan_suppress_click = False
            return
        point = Offset(
            event.x + int(self.scroll_offset.x),
            event.y + int(self.scroll_offset.y) - self.vertical_pad_offset(),
        )
        for region, node in self.node_regions.items():
            if region.contains_point(point):
                if (
                    isinstance(node, CheckerVerdictNode)
                    and node.exploration_id
                    and event.chain >= 2
                ):
                    await self.toggle_node_detail_tab(node.exploration_id)
                    return
                if isinstance(node, ProvisionalNode):
                    if not nodes_equal(self.selected, node):
                        await self.app.select_node(node)
                    if event.chain >= 2:
                        await self.app.action_activate_team_member(
                            node.workgroup,
                            node.agent,
                            prior_agents=node.prior_agents,
                        )
                    return
                if isinstance(node, ExplorationItem) and node.exploration_id:
                    node_sessions = self.app.node_inner_sessions.get(node.exploration_id, ())
                    rel_y = point.y - region.y
                    matched_card = next(
                        (
                            c
                            for c in self.cards
                            if isinstance(c.node, ExplorationItem)
                            and c.node.exploration_id == node.exploration_id
                        ),
                        None,
                    )
                    title_line_count = (
                        max(1, len(matched_card.title_lines)) if matched_card is not None else 1
                    )
                    clicked_session_row = (
                        bool(node_sessions)
                        and self.zoom_percent >= 100
                        and rel_y == title_line_count + 2
                    )
                    if node_sessions and (clicked_session_row or event.chain >= 2):
                        await self.app.action_open_inner_session(
                            node_sessions[0].name,
                            from_node_id=node.exploration_id,
                        )
                        return
                    if event.chain >= 2:
                        if not nodes_equal(self.selected, node):
                            await self.app.select_node(node)
                        if await self.app.focus_active_item_terminal(node):
                            return
                        await self.toggle_node_detail_tab(node.exploration_id)
                        return
                self.post_message(self.Selected(node))
                return
