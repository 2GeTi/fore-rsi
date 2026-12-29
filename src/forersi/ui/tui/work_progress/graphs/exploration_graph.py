# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Textual virtualized lineage DAG and Watchdog canvas widget.

Owns the interactive `ExplorationGraph` viewport, zoom/focus state, bounded card/body render
caches, card frame baking, and live minute-tick invalidation while delegating pure 2D wire routing
to `dag_wire_grid.py`, pure card data projection & frontier/Watchdog card building to
`exploration_card_projection.py`, and pure DAG layout & metric formatters to `dag_layout.py`.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual import events
from textual.binding import BindingType
from textual.geometry import Offset, Region
from textual.message import Message

from forersi.reporting import BASELINE_ID
from forersi.ui.tui.work_progress.graphs.canvas_geometry import node_midpoint
from forersi.ui.tui.work_progress.graphs.canvas_view import (
    BakedCometBox,
    CanvasPanScrollView,
    VirtualizedCardCanvas,
    bake_comet_box,
    compose_box_and_wire_row,
    padded_card_line,
)
from forersi.ui.tui.work_progress.graphs.dag_layout import (
    CANVAS_PAD_X,
    CANVAS_PAD_Y,
    CardMetricRow,
    GraphNode,
    RenderedCard,
    cell_width,
    layout,
    measure_card_natural_width,
    nodes_equal,
    normalize_card_title,
    wire_selection_id,
    wrap_card_title,
)
from forersi.ui.tui.work_progress.graphs.dag_wire_grid import DagWireGrid
from forersi.ui.tui.work_progress.graphs.exploration_card_projection import (
    NodeHeaderMeta,
    ZoomMetrics,
    body_rows_cache_key,
    build_card_footer,
    build_card_metric_or_stage_rows,
    build_lineage_badge,
    build_mini_card_rails,
    build_provisional_cards,
    build_watchdog_chain_cards,
    compact_card_status_label,
    compute_topological_depths,
    format_zoom_card_body_rows,
)
from forersi.ui.tui.work_progress.graphs.sidecar_graph_layout import (
    build_sidecar_graph_layout,
)
from forersi.ui.tui.work_progress.graphs.sidecar_models import (
    CheckerVerdictNode,
    SidecarViewProjection,
)
from forersi.ui.tui.work_progress.i18n import (
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_LIME,
    DisplayStatus,
    compact_node_owner_badge,
)
from forersi.ui.tui.work_progress.session.node_projection import NodeVisualState, ProvisionalNode
from forersi.ui.tui.work_progress.session.node_timing import (
    NodePhaseTimings,
    format_card_total_status_parts,
    provisional_timing_signature,
    reserved_card_status_template,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, format_minute_duration

__all__ = [
    "ExplorationGraph",
]

_MAX_BODY_ROWS_CACHE_ENTRIES = 4096
_MAX_BAKED_CARD_CACHE_ENTRIES = 2048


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
        """Initialize empty canvas buffers, single-owner `DagWireGrid`, and selection state."""
        super().__init__()
        self.selected: GraphNode | None = None
        self.zoom_percent = 100
        self.node_regions: dict[Region, GraphNode] = {}
        self.node_boxes: dict[tuple[int, int], tuple[int, Text]] = {}
        self.wires = DagWireGrid()
        self.initial_viewport_centered = False
        self._last_sidecar_projection: SidecarViewProjection | None = None
        self._last_sidecar_width: int = -1
        self._last_prov_width_cap: int | None = None
        self._last_provisional_keys: frozenset[str] = frozenset()
        self._body_rows_cache: dict[tuple[object, ...], tuple[Text, ...]] = {}
        self._baked_card_cache: dict[tuple[object, ...], BakedCometBox] = {}

    # ------------------------------------------------------------------
    # Read-only viewport & zoom queries
    # ------------------------------------------------------------------

    @property
    def box_width(self) -> int:
        """Return the base minimum terminal cells reserved for cards at the current zoom."""
        return ZoomMetrics.for_zoom(self.zoom_percent).min_box_width

    @property
    def max_box_width(self) -> int:
        """Return the upper elastic card width bound at the current zoom (`box_width` below 100%)."""
        return ZoomMetrics.for_zoom(self.zoom_percent).max_box_width

    def provisional_viewport_width_cap(self) -> int | None:
        """Return the narrow-viewport provisional card width cap, or `None` on wide screens."""
        raw_view_w = self.scrollable_content_region.width or self.size.width
        if raw_view_w <= 0 and self.app.size.width > 0:
            raw_view_w = max(24, self.app.size.width - 5)
        if raw_view_w <= 0:
            return None
        cap = max(24, raw_view_w - 2 * CANVAS_PAD_X)
        return cap if cap < self.max_box_width else None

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

    def card_footer(
        self,
        item: ExplorationItem | None,
        status: DisplayStatus | None,
    ) -> Text:
        """Return a 1-line summary joining the card's colored metric or stage rows for `Overview`."""
        view = self.app.view
        return build_card_footer(
            item,
            status,
            baselines=view.effective_baselines,
            items_by_id=self._effective_items_by_id(),
            language=self.app.language,
            inactive_label=(view.node_visual(item).inactive_label if item is not None else None),
        )

    def build_canvas_row(self, y: int) -> Text:
        """Compose horizontal canvas row `y`, coalescing adjacent edge/space runs to minimize Spans."""
        selected_id = wire_selection_id(self.selected)
        return compose_box_and_wire_row(
            self.canvas_width,
            y,
            self.node_boxes,
            lambda cx, cy: self.wires.resolve_cell(cx, cy, selected_id),
        )

    # ------------------------------------------------------------------
    # Full redraw, incremental selection/duration updates, and painting
    # ------------------------------------------------------------------

    def show_items(
        self,
        items: list[ExplorationItem],
        selected: GraphNode | None = None,
        watchdog_reports: Sequence[Path] = (),
        provisional_nodes: Sequence[ProvisionalNode] = (),
        *,
        sidecar_projection: SidecarViewProjection | None = None,
    ) -> None:
        """Compute parent-aligned DAG or sidecar graph geometry, rasterize wires, and render cards.

        Called by `WorkProgressApp.render_active_upper_graph` whenever the graph signature changes.

        Rendering pipeline:
            sidecar projection? --yes--> reset buffers --> build_sidecar_graph_layout
                                         --> mount banners/cards --> `canvas_rows` --> `flush_canvas`
                                --no---> resolve per-node headers, metrics & elastic column widths
                                         --> `layout(items)` + `wires.draw_routed_dag_wires`
                                         --> mount DAG, provisional frontier, and Watchdog cards
                                         --> build `canvas_rows` --> `sync_animation_timer` --> `flush_canvas`
        """
        old_size = (self.canvas_width, self.canvas_height)
        self._last_sidecar_projection = sidecar_projection
        self._last_sidecar_width = self.scrollable_content_region.width or self.size.width
        self.selected = selected
        zoom = ZoomMetrics.for_zoom(self.zoom_percent)

        if sidecar_projection is not None:
            self._reset_canvas_buffers()
            view = self.app.view
            viewport_width = (
                self.scrollable_content_region.width
                or self.size.width
                or getattr(self.app.size, "width", 0)
            )
            sidecar_layout = build_sidecar_graph_layout(
                sidecar_projection,
                wires=self.wires,
                selected=selected,
                zoom=zoom,
                viewport_width=viewport_width,
                language=self.app.language,
                live=view.show_live_progress,
                effective_baselines=view.effective_baselines,
                effective_items_by_id=self._effective_items_by_id(),
                inactive_label_for=lambda it: view.node_visual(it).inactive_label,
            )
            for bx, by, bw, banner in sidecar_layout.banners:
                self.node_boxes[bx, by] = (bw, banner)
            for card in sidecar_layout.cards:
                self._mount_card(card)
            self.canvas_width = sidecar_layout.canvas_width
            self.canvas_height = sidecar_layout.canvas_height
            self._finalize_canvas_redraw(old_size=old_size)
            return

        if len(self._body_rows_cache) > _MAX_BODY_ROWS_CACHE_ENTRIES:
            self._body_rows_cache.clear()
        if len(self._baked_card_cache) > _MAX_BAKED_CARD_CACHE_ENTRIES:
            self._baked_card_cache.clear()

        view = self.app.view
        by_id = view.items_by_id or {
            item.exploration_id: item for item in items if item.exploration_id is not None
        }
        visuals: dict[str, NodeVisualState] = {
            key: view.node_visual(item) for key, item in by_id.items()
        }
        statuses: dict[str, DisplayStatus] = {key: vis.status for key, vis in visuals.items()}
        selected_id = selected.exploration_id if isinstance(selected, ExplorationItem) else None
        selected_report = selected if isinstance(selected, Path) else None
        live = view.show_live_progress
        now_epoch = time.time()
        language = self.app.language
        reused_label = self.app.tr("Reused")
        external_ref_label = self.app.tr("External reference")
        effective_baselines = view.effective_baselines
        effective_items = self._effective_items_by_id(by_id)

        # Stage: resolve single-pass header metadata and anti-jitter phase timings.
        topo_depths = compute_topological_depths(items)
        node_headers: dict[str, NodeHeaderMeta] = {}
        for key in topo_depths:
            item = by_id.get(key)
            vis = visuals.get(key)
            status = vis.status if vis is not None else None
            subphase = vis.subphase if vis is not None else None
            phase_status = None if (item is not None and item.branch_stop_reason) else status
            if vis is not None:
                color, glyph = vis.color, vis.glyph
                raw_label = compact_card_status_label(
                    vis.label, language=language, zoom_percent=zoom.zoom_percent
                )
            else:
                color, glyph, raw_label = "default", "◦", external_ref_label
            timings = view.resolve_item_phase_timings(
                item, status=status, subphase=subphase, now_epoch=now_epoch
            )
            status_label, status_total_label = format_card_total_status_parts(
                raw_label,
                item,
                phase_status,
                timings,
                language=language,
                compact=zoom.is_compact,
                reused_label=reused_label,
            )
            reserved_status = reserved_card_status_template(
                raw_label,
                item,
                phase_status,
                timings,
                language=language,
                compact=zoom.is_compact,
                reused_label=reused_label,
            )
            node_headers[key] = NodeHeaderMeta(
                status=status,
                phase_status=phase_status,
                subphase=subphase,
                color=color,
                glyph=glyph,
                raw_label=raw_label,
                status_label=status_label,
                status_total_label=status_total_label,
                reserved_status=reserved_status,
                timings=timings,
            )

        # Stage: measure per-column elastic widths and final wrapped title/body row counts.
        metric_rows_memo: dict[str, tuple[CardMetricRow | Text, ...]] = {}
        column_widths: dict[int, int] = defaultdict(lambda: zoom.min_box_width)
        for key, depth in topo_depths.items():
            if zoom.is_mini or zoom.min_box_width >= zoom.max_box_width:
                column_widths[depth] = max(column_widths[depth], zoom.min_box_width)
                continue
            item = by_id.get(key)
            header = node_headers[key]
            lineage_tag, _ = build_lineage_badge(
                key,
                item,
                status_label=header.reserved_status,
                glyph=header.glyph,
                box_width=zoom.max_box_width,
                zoom_percent=zoom.zoom_percent,
                language=language,
            )
            owner_tag = (
                compact_node_owner_badge(self.app, item, max_cells=max(12, zoom.max_box_width - 12))
                if item is not None
                else ""
            )
            measured_rows = self._resolve_zoom_card_body_rows(
                item,
                header.status,
                timings=header.timings,
                box_width=zoom.max_box_width,
                metric_rows_memo=metric_rows_memo,
            )
            natural_w = measure_card_natural_width(
                id_prefix="",
                title=item.name if item else "",
                status_glyph=header.glyph,
                status_label=header.reserved_status,
                lineage_tag=lineage_tag,
                owner_tag=owner_tag,
                body_rows=measured_rows,
                min_width=zoom.min_box_width,
                max_width=zoom.max_box_width,
                header_left=f"#{key}",
            )
            column_widths[depth] = max(column_widths[depth], natural_w)

        body_rows_by_key: dict[str, tuple[Text, ...]] = {}
        title_lines_by_key: dict[str, tuple[str, ...]] = {}
        effective_row_counts: dict[str, int] = {}
        for key, item in by_id.items():
            col_w = column_widths[topo_depths.get(key, 0)]
            header = node_headers.get(key)
            body_rows = self._resolve_zoom_card_body_rows(
                item,
                statuses.get(key),
                timings=header.timings if header is not None else None,
                box_width=col_w,
                metric_rows_memo=metric_rows_memo,
            )
            body_rows_by_key[key] = body_rows
            if zoom.is_mini:
                title_lines = (item.name,)
                effective_row_counts[key] = 0
            else:
                title_lines = wrap_card_title(item.name, max(8, col_w - 4), max_lines=2)
                effective_row_counts[key] = len(body_rows) + max(0, len(title_lines) - 1)
            title_lines_by_key[key] = title_lines

        # Stage: lay out parent-aligned DAG, route wires, and mount DAG / provisional / Watchdog cards.
        base_positions, edges, heights, _, depths, edge_lineages = layout(
            items,
            body_row_counts=effective_row_counts,
            column_step=zoom.column_step,
            card_height=zoom.card_height,
            row_gap=zoom.row_gap,
        )
        if base_positions:
            column_x: dict[int, int] = {}
            cursor_x = CANVAS_PAD_X
            for depth in range(max(depths.values()) + 1):
                column_x[depth] = cursor_x
                cursor_x += column_widths[depth] + zoom.gutter_width
            positions = {key: (column_x[depths[key]], y) for key, (_, y) in base_positions.items()}
        else:
            positions = base_positions

        self._reset_canvas_buffers()
        self.wires.draw_routed_dag_wires(
            positions=positions,
            edges=edges,
            heights=heights,
            depths=depths,
            column_widths=column_widths,
            gutter_width=zoom.gutter_width,
            edge_lineages=edge_lineages,
        )
        for key, (x, y) in positions.items():
            if not isinstance(key, str):
                continue
            item = by_id.get(key)
            card_width = column_widths[depths[key]]
            header = node_headers[key]
            vis_now = visuals.get(key)
            lineage_tag, lineage_style = build_lineage_badge(
                key,
                item,
                status_label=header.reserved_status,
                glyph=header.glyph,
                box_width=card_width,
                zoom_percent=zoom.zoom_percent,
                language=language,
            )
            header_left, header_right, header_right_style = f"#{key}", "", "dim"
            if zoom.is_mini:
                header_left, header_right, header_right_style = build_mini_card_rails(
                    key,
                    item,
                    status=header.status,
                    status_label=header.raw_label,
                    glyph=header.glyph,
                    baselines=effective_baselines,
                    items_by_id=effective_items,
                    language=language,
                )
            elif item is not None:
                rail_budget = card_width - cell_width(header_left) - 9
                if rail_budget >= 5:
                    header_right = compact_node_owner_badge(self.app, item, max_cells=rail_budget)
            self._mount_card(
                RenderedCard(
                    node=item,
                    x=x,
                    y=y,
                    height=heights[key],
                    selected=key == selected_id,
                    color=header.color,
                    muted=header.status in ("retired", "rejected"),
                    id_prefix="",
                    title=item.name if item else "",
                    status_label=header.status_label,
                    status_glyph=header.glyph,
                    lineage_tag=lineage_tag,
                    lineage_style=lineage_style,
                    body_rows=body_rows_by_key.get(key, ()),
                    working=vis_now.working if vis_now is not None else False,
                    width=card_width,
                    mini=zoom.is_mini,
                    header_left=header_left,
                    header_right=header_right,
                    header_right_style=header_right_style,
                    title_lines=title_lines_by_key.get(key, (item.name if item else "",)),
                    raw_status_label=header.raw_label,
                    status_total_label=header.status_total_label,
                    display_status=header.status,
                    active_status_for_label=header.phase_status,
                    subphase=header.subphase,
                    active_phase=header.timings.active_phase,
                    timing_display_sig=header.timings.display_signature(),
                )
            )

        dag_width = max(
            (x + column_widths[depths[key]] + CANVAS_PAD_X for key, (x, _) in positions.items()),
            default=0,
        )
        dag_bottom = max(
            (y + heights[key] for key, (_, y) in positions.items()),
            default=0,
        )
        if provisional_nodes:
            viewport_cap = self.provisional_viewport_width_cap()
            self._last_prov_width_cap = viewport_cap
            prov_cards, prov_right, prov_bottom = build_provisional_cards(
                provisional_nodes,
                selected=selected,
                positions=positions,
                heights=heights,
                depths=depths,
                column_widths=column_widths,
                statuses=statuses,
                by_id=by_id,
                wires=self.wires,
                zoom=zoom,
                live=live,
                completed=view.is_completed_session,
                language=language,
                viewport_cap=viewport_cap,
                resolve_timing=lambda pnode: view.resolve_provisional_timing(
                    pnode, now_epoch=now_epoch
                ),
            )
            for card in prov_cards:
                self._mount_card(card)
            current_prov_keys = frozenset(f"{p.workgroup}/{p.agent}" for p in provisional_nodes)
            newly_added_prov = bool(current_prov_keys - self._last_provisional_keys)
            self._last_provisional_keys = current_prov_keys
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
            dag_width = max(dag_width, prov_right)
            dag_bottom = max(dag_bottom, prov_bottom)

        watchdog_width = 0
        total_height = dag_bottom + (CANVAS_PAD_Y if dag_bottom else 0)
        if watchdog_reports:
            wd_cards, watchdog_width, total_height = build_watchdog_chain_cards(
                watchdog_reports,
                selected_report=selected_report,
                dag_width=dag_width,
                dag_bottom=dag_bottom,
                viewport_width=self.scrollable_content_region.width or self.size.width,
                zoom=zoom,
                language=language,
                wires=self.wires,
            )
            for card in wd_cards:
                self._mount_card(card)

        self.canvas_width = max(dag_width, watchdog_width)
        self.canvas_height = total_height
        self._finalize_canvas_redraw(old_size=old_size)

    def update_selection(self, selected: GraphNode | None) -> None:
        """Update deselected/selected card borders and connected lineage wires without re-layout."""
        old_id = wire_selection_id(self.selected)
        new_id = wire_selection_id(selected)
        self.selected = selected
        dirty_rows: set[int] = set()
        if old_id != new_id:
            if old_id is not None:
                dirty_rows.update(self.wires.wire_rows_for(old_id))
            if new_id is not None:
                dirty_rows.update(self.wires.wire_rows_for(new_id))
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
        view = self.app.view
        if not self.cards or not view.show_live_progress:
            return
        resolved_now = time.time() if now_epoch is None else now_epoch
        is_compact = self.zoom_percent < 100
        doc_top, doc_bottom = self.visible_doc_range()
        dirty_min: int | None = None
        dirty_max = -1

        def repaint_card_rows(card: RenderedCard) -> None:
            nonlocal dirty_min, dirty_max
            card.baked = None
            self.paint_card(card)
            self.invalidate_canvas_rows(card.y, card.y + card.height)
            if card.y + card.height > doc_top and card.y < doc_bottom:
                r0 = max(doc_top, card.y)
                r1 = min(doc_bottom, card.y + card.height)
                if dirty_min is None or r0 < dirty_min:
                    dirty_min = r0
                dirty_max = max(dirty_max, r1)

        for card in self.cards:
            if isinstance(card.node, ProvisionalNode):
                if not card.working:
                    continue
                elapsed_s, has_elapsed = view.resolve_provisional_timing(
                    card.node,
                    now_epoch=resolved_now,
                )
                prov_sig = provisional_timing_signature(elapsed_s, has_elapsed=has_elapsed)
                if prov_sig == card.timing_display_sig:
                    continue
                card.timing_display_sig = prov_sig
                next_dur = format_minute_duration(elapsed_s) if has_elapsed else ""
                if next_dur != card.status_total_label:
                    card.status_total_label = next_dur
                    repaint_card_rows(card)
                continue
            if card.active_phase is None or card.mini or not isinstance(card.node, ExplorationItem):
                continue
            timings = view.resolve_item_phase_timings(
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
            next_rows = self._resolve_zoom_card_body_rows(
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
            repaint_card_rows(card)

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
                cached_baked = _bake_node_card(card)
                self._baked_card_cache[bake_key] = cached_baked
            baked = cached_baked
            card.baked = baked
        tick = self.anim_tick if card.working else None
        card.painted_tick = tick
        for offset, line in enumerate(baked.frame(tick)):
            self.node_boxes[card.x, card.y + offset] = (card.width, line)

    # ------------------------------------------------------------------
    # Zoom, viewport navigation, resize, and keyboard/mouse interaction
    # ------------------------------------------------------------------

    def change_zoom(self, step: int) -> bool:
        """Move through the zoom levels, reset on zero, and report whether to redraw."""
        levels = self.ZOOM_LEVELS
        current = levels.index(self.zoom_percent)
        index = max(0, min(len(levels) - 1, current + step)) if step else levels.index(100)
        if index == current:
            return False
        self.zoom_percent = levels[index]
        return True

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
            if self.app.view.show_live_progress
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
            and self.app.view.provisional_nodes
            and self.provisional_viewport_width_cap() != self._last_prov_width_cap
        ):
            self.app.render_active_upper_graph(
                selection=self.selected,
                allow_auto_fallback=False,
            )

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
        """Drill into the selected node's child session or live member terminal on `Enter`."""
        if self.selected is None:
            return
        if not await self._activate_node_target(self.selected):
            self.post_message(self.Selected(self.selected))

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
            if not region.contains_point(point):
                continue
            if isinstance(node, CheckerVerdictNode) and node.exploration_id and event.chain >= 2:
                await self._toggle_node_detail_tab(node.exploration_id)
                return
            if isinstance(node, ProvisionalNode):
                if not nodes_equal(self.selected, node):
                    await self.app.select_node(node)
                if event.chain >= 2:
                    await self._activate_node_target(node)
                return
            if isinstance(node, ExplorationItem) and node.exploration_id:
                node_sessions = self.app.view.snapshot.node_inner_sessions.get(
                    node.exploration_id, ()
                )
                if node_sessions and (
                    event.chain >= 2 or self._clicked_session_row(node, point.y - region.y)
                ):
                    await self.app.action_open_inner_session(
                        node_sessions[0].name,
                        from_node_id=node.exploration_id,
                    )
                    return
                if event.chain >= 2:
                    if not nodes_equal(self.selected, node):
                        await self.app.select_node(node)
                    await self._activate_node_target(node)
                    return
            self.post_message(self.Selected(node))
            return

    # ------------------------------------------------------------------
    # Internal canvas & activation helpers
    # ------------------------------------------------------------------

    def _reset_canvas_buffers(self) -> None:
        """Clear all placed cards, regions, boxes, and routed wire buffers before a redraw."""
        self.wires.clear()
        self.node_boxes = {}
        self.cards = []
        self.active_nodes = []
        self.node_regions = {}

    def _mount_card(self, card: RenderedCard) -> None:
        """Register `card`'s hit region, animation list membership, and painted box rows."""
        if card.node is not None:
            self.node_regions[Region(card.x, card.y, card.width, card.height)] = card.node
        self.cards.append(card)
        if card.working:
            self.active_nodes.append(card)
        self.paint_card(card)

    def _finalize_canvas_redraw(self, *, old_size: tuple[int, int]) -> None:
        """Build full `canvas_rows`, sync the animation timer, and flush Textual's virtual size."""
        self.canvas_rows = [self.build_canvas_row(y) for y in range(self.canvas_height)]
        self.sync_animation_timer()
        self.flush_canvas(layout_changed=(self.canvas_width, self.canvas_height) != old_size)

    def _effective_items_by_id(
        self,
        fallback_by_id: Mapping[str, ExplorationItem] | None = None,
    ) -> Mapping[str, ExplorationItem]:
        """Return authoritative `items_by_id` including sidecar target sessions when mounted."""
        view = self.app.view
        if view.effective_items_by_id:
            return view.effective_items_by_id
        if fallback_by_id is not None:
            return fallback_by_id
        return {
            it.exploration_id: it for it in view.snapshot.items if it.exploration_id is not None
        }

    def _resolve_zoom_card_body_rows(
        self,
        item: ExplorationItem | None,
        status: DisplayStatus | None,
        *,
        timings: NodePhaseTimings | None = None,
        box_width: int | None = None,
        metric_rows_memo: dict[str, tuple[CardMetricRow | Text, ...]] | None = None,
    ) -> tuple[Text, ...]:
        """Return zoom-appropriate body rows with bounded caching on full-detail cards."""
        if self.zoom_percent <= 50 or item is None:
            return ()
        view = self.app.view
        snap = view.snapshot
        resolved_width = box_width if box_width is not None else self.box_width
        resolved_timings = (
            view.resolve_item_phase_timings(item, status=status) if timings is None else timings
        )
        node_sessions = (
            snap.node_inner_sessions.get(item.exploration_id, ()) if item.exploration_id else ()
        )
        language = self.app.language
        effective_baselines = view.effective_baselines

        cache_key = (
            body_rows_cache_key(
                item,
                status=status,
                box_width=resolved_width,
                language=language,
                show_live_progress=view.show_live_progress,
                timings=resolved_timings,
                node_sessions=node_sessions,
                baselines=effective_baselines,
                total_item_count=len(snap.items),
            )
            if self.zoom_percent >= 100
            else None
        )
        if cache_key is not None and (cached := self._body_rows_cache.get(cache_key)) is not None:
            return cached

        eid = item.exploration_id
        rows_source = (
            metric_rows_memo.get(eid)
            if (metric_rows_memo is not None and eid is not None)
            else None
        )
        if rows_source is None:
            rows_source = build_card_metric_or_stage_rows(
                item,
                status,
                baselines=effective_baselines,
                items_by_id=self._effective_items_by_id(),
                language=language,
                inactive_label=view.node_visual(item).inactive_label,
            )
            if metric_rows_memo is not None and eid is not None:
                metric_rows_memo[eid] = rows_source
        result = format_zoom_card_body_rows(
            zoom_percent=self.zoom_percent,
            status=status,
            timings=resolved_timings,
            metric_or_stage_rows=rows_source,
            node_sessions=node_sessions,
            box_width=resolved_width,
            language=language,
        )
        if cache_key is not None:
            self._body_rows_cache[cache_key] = result
        return result

    async def _toggle_node_detail_tab(self, exploration_id: str) -> None:
        """Open `Proposal` (or flip to `Experiments` when `Proposal` is already open) for `exploration_id`."""
        next_tab = (
            "experiment"
            if (self.app.details_visible and self.app.details.tab == "proposal-tab")
            else "proposal-tab"
        )
        await self.app.action_jump_to_node(exploration_id, next_tab)

    async def _activate_node_target(self, node: GraphNode) -> bool:
        """Drill into `node`'s child session, live terminal, or detail tab; return whether handled."""
        if isinstance(node, ProvisionalNode):
            await self.app.action_activate_team_member(
                node.workgroup,
                node.agent,
                prior_agents=node.prior_agents,
            )
            return True
        if isinstance(node, ExplorationItem) and node.exploration_id:
            node_sessions = self.app.view.snapshot.node_inner_sessions.get(node.exploration_id, ())
            if node_sessions:
                await self.app.action_open_inner_session(
                    node_sessions[0].name,
                    from_node_id=node.exploration_id,
                )
                return True
            if await self.app.focus_active_item_terminal(node):
                return True
            await self._toggle_node_detail_tab(node.exploration_id)
            return True
        if isinstance(node, CheckerVerdictNode) and node.exploration_id:
            await self._toggle_node_detail_tab(node.exploration_id)
            return True
        return False

    def _clicked_session_row(self, item: ExplorationItem, rel_y: int) -> bool:
        """Return whether a click at card-relative row `rel_y` hit the clickable inner-session line."""
        if self.zoom_percent < 100 or not item.exploration_id:
            return False
        matched_card = next(
            (
                card
                for card in self.cards
                if isinstance(card.node, ExplorationItem)
                and card.node.exploration_id == item.exploration_id
            ),
            None,
        )
        title_line_count = max(1, len(matched_card.title_lines)) if matched_card is not None else 1
        return rel_y == title_line_count + 2


# ------------------------------------------------------------------
# Pre-baked card frame builders
# ------------------------------------------------------------------


def _bake_node_card(card: RenderedCard) -> BakedCometBox:
    """Pre-bake static and animated frames for an `ExplorationGraph` card with multi-row metrics."""
    if card.mini:
        clean_title = normalize_card_title(card.title or card.status_label)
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

    prefix_cells = (cell_width(card.id_prefix) + 1) if card.id_prefix else 0
    if card.title_lines:
        resolved_titles: Sequence[str] = card.title_lines
    elif card.title.strip():
        resolved_titles = wrap_card_title(
            card.title,
            max(8, card.width - 4 - prefix_cells),
        )
    else:
        resolved_titles = ()
    title_rows = [
        _format_title_row(card, line_text, show_prefix=(idx == 0))
        for idx, line_text in enumerate(resolved_titles)
    ]
    # Metric rows carry their own semantic colors, so unadopted (`muted`) cards dim only their frame,
    # title, and status line while measured rows still show official/screen and rise/drop at a glance.
    rendered_body = [padded_card_line(row, card.width) for row in card.body_rows]

    def build_interior(spinner: str | None) -> list[Text]:
        return [*title_rows, _format_status_row(card, spinner), *rendered_body]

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


def _format_title_row(
    card: RenderedCard,
    line_text: str | None = None,
    *,
    show_prefix: bool = True,
) -> Text:
    """Build one left-aligned node title row inside `card.width`."""
    clean_title = normalize_card_title(card.title if line_text is None else line_text)
    row = Text(no_wrap=True)
    if show_prefix and card.id_prefix:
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
        if card.muted and not card.selected:
            title_style = "dim"
        elif card.selected and card.color != "default":
            title_style = f"bold {card.color}"
        else:
            title_style = "bold"
        row.append(clean_title, style=title_style)
    return padded_card_line(row, card.width)


def _format_status_row(card: RenderedCard, spinner: str | None) -> Text:
    """Build row 2 pairing status + total node duration on the left with lineage on the right."""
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

    status_head = Text(f"{glyph} {card.status_label}", style=status_style, no_wrap=True)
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
    inner_width = max(8, card.width - 4)
    min_gap = 2 if card.width <= 36 else 3
    if right.plain:
        max_right = max(4, inner_width - min_gap - 8)
        if right.cell_len > max_right:
            right.truncate(max_right, overflow="ellipsis")
        max_left = max(8, inner_width - right.cell_len - min_gap)
    else:
        max_left = inner_width

    if card.status_total_label:
        total_style = (
            "dim" if (card.muted and not card.selected) else ("bold" if card.selected else "")
        )
        total_text = Text(card.status_total_label, style=total_style, no_wrap=True)
        total_cells = total_text.cell_len
        if status_head.cell_len + 2 + total_cells <= max_left:
            left = Text.assemble(status_head, "  ", total_text)
        elif status_head.cell_len + 1 + total_cells <= max_left:
            left = Text.assemble(status_head, " ", total_text)
        elif total_cells + 4 <= max_left:
            status_head.truncate(max_left - 1 - total_cells, overflow="ellipsis")
            left = Text.assemble(status_head, " ", total_text)
        else:
            left = Text.assemble(status_head, " ", total_text)
            left.truncate(max_left, overflow="ellipsis")
    else:
        left = status_head
        if left.cell_len > max_left:
            left.truncate(max_left, overflow="ellipsis")

    if not right.plain:
        return padded_card_line(left, card.width)

    gap = max(min_gap, inner_width - left.cell_len - right.cell_len)
    combined = Text.assemble(left, " " * gap, right)
    return padded_card_line(combined, card.width)
