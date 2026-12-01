# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal lineage DAG and Watchdog chain canvas with parent-aligned orthogonal routing."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual import events
from textual.binding import BindingType
from textual.containers import ScrollableContainer
from textual.geometry import Region
from textual.message import Message
from textual.timer import Timer
from textual.widgets import Static

from fore_rsi.reporting import BASELINE_ID, comparison_key, improvement_percent
from fore_rsi.workflow_runtimes.experiment_report import ExperimentMetricResult
from fore_rsi.workflow_runtimes.exploration_pool import ExplorationItem, format_seconds

from .i18n import (
    ACTIVE_STATUSES,
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_ROSE,
    COLOR_SKY,
    STATUS_STYLES,
    DisplayStatus,
)

__all__ = ["ExplorationGraph", "GraphNode", "nodes_equal"]

type GraphNode = ExplorationItem | Path

BOX_WIDTH = 32
INNER_WIDTH = BOX_WIDTH - 4
CARD_HEIGHT = 5
WATCHDOG_CARD_HEIGHT = 4
GUTTER_WIDTH = 10
COLUMN_STEP = BOX_WIDTH + GUTTER_WIDTH
ROW_GAP = 1
CANVAS_PAD_X = 2
CANVAS_PAD_Y = 1

ARROWHEAD = "►"
BRIDGE_CROSS_GLYPH = "╪"
SKIP_RAIL_GLYPH = "┄"
EDGE_STYLE = "dim"
SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
ANIMATION_INTERVAL_SECONDS = 0.20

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


@dataclass(slots=True)
class RenderedCard:
    """Cached geometry, semantic styles, structured lines, and animation state for one card."""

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
    footer_text: str
    footer_style: str
    working: bool


class ExplorationGraph(ScrollableContainer):
    """Interactive scrollable canvas rendering the exploration DAG and Watchdog report chain.

    Mounted inside `WorkProgressApp`. Orders each generation by parent barycenter to avoid wire
    crossings, aligns children and parents along shared horizontal centerlines (`y + height // 2`),
    renders structured 5-row exploration cards with headline `% vs #0` gains, places Watchdog
    reviews along an independent horizontal track underneath, and updates selection or active-node
    animations in place (`layout=False`) by rebuilding only the affected canvas rows.
    """

    class Selected(Message):
        """Posted when the operator selects an exploration or Watchdog node via keys or mouse."""

        def __init__(self, item: GraphNode) -> None:
            """Bind the newly selected `ExplorationItem` or Watchdog `Path`."""
            super().__init__()
            self.item = item

    DEFAULT_CSS = """
    ExplorationGraph { height: 1fr; align: left middle; }
    ExplorationGraph > Static { width: auto; height: auto; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        (key, f"move_node('{key}')", "") for key in ("left", "right", "up", "down")
    ]

    def __init__(self) -> None:
        """Initialize empty canvas buffers, row render cache, and paused animation state."""
        super().__init__()
        self.canvas_surface = Static()
        self.selected: GraphNode | None = None
        self.node_regions: dict[Region, GraphNode] = {}
        self.canvas_width = 0
        self.canvas_height = 0
        self.edge_h_cells: dict[tuple[int, int], int] = {}
        self.edge_v_cells: dict[tuple[int, int], int] = {}
        self.junction_cells: set[tuple[int, int]] = set()
        self.bridge_cells: dict[tuple[int, int], str] = {}
        self.merge_cells: set[tuple[int, int]] = set()
        self.cell_lineages: dict[tuple[int, int], set[tuple[str, str]]] = defaultdict(set)
        self.cell_h_lineages: dict[tuple[int, int], set[tuple[str, str]]] = defaultdict(set)
        self.cell_v_lineages: dict[tuple[int, int], set[tuple[str, str]]] = defaultdict(set)
        self.node_wire_rows: dict[str, set[int]] = defaultdict(set)
        self.edge_arrows: set[tuple[int, int]] = set()
        self.node_boxes: dict[tuple[int, int], Text] = {}
        self.cards: list[RenderedCard] = []
        self.active_nodes: list[RenderedCard] = []
        self.canvas_rows: list[Text] = []
        self.anim_tick = 0
        self.anim_timer: Timer | None = None

    def compose(self):
        """Mount the single `Static` surface that displays the rendered `rich.text.Text` canvas."""
        yield self.canvas_surface

    def on_mount(self) -> None:
        """Create the paused animation timer resumed only while active nodes are visible."""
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
                --> assign departure channels & multi-parent `merge_x` collectors (`╮ / ├► / ╯`)
                --> rasterize `┄ #parent ┄` skip bridges, orthogonal connectors, and `╪` crossings
                --> build structured exploration cards & Watchdog chain cards
                --> `sync_animation_timer()` --> rebuild `canvas_rows` --> `flush_canvas`
        """
        old_size = (self.canvas_width, self.canvas_height)
        by_id = {item.exploration_id: item for item in items}
        statuses: dict[str, DisplayStatus] = {
            key: self.app.display_status(item) for key, item in by_id.items()
        }
        styles = {key: STATUS_STYLES[status] for key, status in statuses.items()}
        self.selected = selected
        selected_id = selected.exploration_id if isinstance(selected, ExplorationItem) else None
        selected_report = selected if isinstance(selected, Path) else None
        positions, edges, heights, visible_parents, depths, edge_lineages = layout(items, hidden)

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
        usable_channels = max(1, GUTTER_WIDTH - 5)
        for source_x, group in column_sources.items():
            ordered = sorted(group, key=lambda key: node_midpoint(positions[key][1], heights[key]))
            start_lane = max(0, (usable_channels - min(len(ordered), usable_channels)) // 2)
            for index, source in enumerate(ordered):
                source_channels[source_x, source] = (start_lane + index) % usable_channels

        self.edge_h_cells = {}
        self.edge_v_cells = {}
        self.junction_cells = set()
        self.bridge_cells = {}
        self.merge_cells = set()
        self.cell_lineages = defaultdict(set)
        self.cell_h_lineages = defaultdict(set)
        self.cell_v_lineages = defaultdict(set)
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
                self.draw_skip_level_bridge(wx, wy, parent_id, pairs)

        # Stage 2: Rasterize single-parent arrows and multi-parent `╮ / ├► / ╯` merge collectors.
        for source, target in edges:
            if isinstance(target, str):
                continue
            source_x, source_y = positions[source]
            target_x, target_y = positions[target]
            start_x = source_x + BOX_WIDTH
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
                start_x = source_x + BOX_WIDTH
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
            for attach_y, source in zip(branch_rows, sources):
                source_x, source_y = positions[source]
                start_x = source_x + BOX_WIDTH
                start_y = node_midpoint(source_y, heights[source])
                mid_x = start_x + 1 + source_channels[source_x, source]
                pairs = edge_lineages.get((source, target), set())
                merged_pairs.update(pairs)
                self.draw_routed_edge((start_x, start_y), (merge_x - 1, attach_y), mid_x, pairs)
                self.add_h_mask(merge_x, attach_y, LINE_LEFT, pairs)
                self.junction_cells.add((merge_x, attach_y))
                self.merge_cells.add((merge_x, attach_y))
                if attach_y != center_y:
                    step = 1 if center_y > attach_y else -1
                    out_bit = LINE_DOWN if step > 0 else LINE_UP
                    in_bit = LINE_UP if step > 0 else LINE_DOWN
                    for y in range(attach_y, center_y, step):
                        self.add_v_mask(merge_x, y, out_bit, pairs)
                        self.add_v_mask(merge_x, y + step, in_bit, pairs)
                        self.merge_cells.add((merge_x, y))
                        self.merge_cells.add((merge_x, y + step))
            self.add_h_mask(merge_x, center_y, LINE_RIGHT, merged_pairs)
            self.junction_cells.add((merge_x, center_y))
            self.merge_cells.add((merge_x, center_y))
            self.edge_arrows.add((arrow_x, center_y))
            self.merge_cells.add((arrow_x, center_y))
            self.record_cell_lineages(arrow_x, center_y, merged_pairs)

        # Stage 3: Build exploration node cards and register active animation targets.
        live = self.app.show_live_progress
        for key, (x, y) in positions.items():
            if not isinstance(key, str):
                continue
            item = by_id.get(key)
            height = heights[key]
            if item:
                self.node_regions[Region(x, y, BOX_WIDTH, height)] = item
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
            lineage_tag, lineage_style = self.lineage_badge(
                key, visible_parents.get(key, ()), depths
            )
            footer_text, footer_style = self.card_footer(item, status)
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
                status_label=self.app.tr(subtitle),
                status_glyph=glyph,
                lineage_tag=lineage_tag,
                lineage_style=lineage_style,
                footer_text=footer_text,
                footer_style=footer_style,
                working=working,
            )
            self.cards.append(card)
            if working:
                self.active_nodes.append(card)
            self.paint_card(card)

        dag_width = max((x + BOX_WIDTH + CANVAS_PAD_X for x, _ in positions.values()), default=0)
        dag_bottom = max(
            (y + heights[key] for key, (_, y) in positions.items()),
            default=0,
        )

        # Stage 4: Append published Watchdog reports as an independent horizontal node chain.
        watchdog_width = 0
        total_height = dag_bottom + (CANVAS_PAD_Y if dag_bottom else 0)
        if watchdog_reports:
            chain_y = dag_bottom + 2 if dag_bottom else CANVAS_PAD_Y
            for index, report_path in enumerate(watchdog_reports):
                x = CANVAS_PAD_X + index * COLUMN_STEP
                number = index + 1
                is_selected = report_path == selected_report
                card = RenderedCard(
                    node=report_path,
                    x=x,
                    y=chain_y,
                    height=WATCHDOG_CARD_HEIGHT,
                    selected=is_selected,
                    color=COLOR_SKY,
                    muted=False,
                    id_prefix="",
                    title=self.app.tr("Watchdog #{number}").format(number=number),
                    status_label=self.app.tr("Review #{number}").format(number=number),
                    status_glyph="✓",
                    lineage_tag=self.app.tr("Published"),
                    lineage_style="dim",
                    footer_text="",
                    footer_style="",
                    working=False,
                )
                self.cards.append(card)
                self.paint_card(card)
                self.node_regions[Region(x, chain_y, BOX_WIDTH, WATCHDOG_CARD_HEIGHT)] = report_path
                if index > 0:
                    prev_end = CANVAS_PAD_X + (index - 1) * COLUMN_STEP + BOX_WIDTH
                    arrow_x = x - 2
                    wire_y = node_midpoint(chain_y, WATCHDOG_CARD_HEIGHT)
                    self.edge_arrows.add((arrow_x, wire_y))
                    self.draw_routed_edge(
                        (prev_end, wire_y),
                        (arrow_x - 1, wire_y),
                        prev_end + 3,
                        set(),
                    )
            watchdog_width = (
                CANVAS_PAD_X + (len(watchdog_reports) - 1) * COLUMN_STEP + BOX_WIDTH + CANVAS_PAD_X
            )
            total_height = chain_y + WATCHDOG_CARD_HEIGHT + CANVAS_PAD_Y

        self.canvas_width = max(dag_width, watchdog_width)
        self.canvas_height = total_height
        self.canvas_rows = [self.build_canvas_row(y) for y in range(self.canvas_height)]
        self.sync_animation_timer()
        self.flush_canvas(layout_changed=(self.canvas_width, self.canvas_height) != old_size)

    def update_selection(self, selected: GraphNode | None) -> None:
        """Update deselected/selected card borders and connected lineage wires without re-layout."""
        old_id = self.selected.exploration_id if isinstance(self.selected, ExplorationItem) else None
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
                self.paint_card(card)
                dirty_rows.update(range(card.y, card.y + card.height))
        if not dirty_rows:
            return
        for row_y in dirty_rows:
            if 0 <= row_y < len(self.canvas_rows):
                self.canvas_rows[row_y] = self.build_canvas_row(row_y)
        self.flush_canvas(layout_changed=False)

    def paint_card(self, card: RenderedCard) -> None:
        """Rasterize `card`'s box rows into `self.node_boxes`."""
        lines = build_node_box(card, self.anim_tick if card.working else None)
        for offset, line in enumerate(lines):
            self.node_boxes[card.x, card.y + offset] = line

    def sync_animation_timer(self) -> None:
        """Run the periodic animation timer only while at least one visible node is actively working."""
        if self.anim_timer is None:
            return
        if self.active_nodes and self.display:
            self.anim_timer.resume()
        else:
            self.anim_timer.pause()

    def advance_animation(self) -> None:
        """Advance the border comet and spinner on active nodes, updating only dirty rows in place."""
        if not self.active_nodes or not self.display:
            if self.anim_timer is not None:
                self.anim_timer.pause()
            return
        if not self.is_mounted or not self.is_on_screen:
            return
        dirty_rows: set[int] = set()
        if not self.app.show_live_progress:
            for card in self.active_nodes:
                card.working = False
                self.paint_card(card)
                dirty_rows.update(range(card.y, card.y + card.height))
            self.active_nodes.clear()
            self.sync_animation_timer()
        else:
            self.anim_tick += 1
            for card in self.active_nodes:
                self.paint_card(card)
                dirty_rows.update(range(card.y, card.y + card.height))
        for row_y in dirty_rows:
            if 0 <= row_y < len(self.canvas_rows):
                self.canvas_rows[row_y] = self.build_canvas_row(row_y)
        self.flush_canvas(layout_changed=False)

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

    def add_h_mask(
        self,
        x: int,
        y: int,
        mask: int,
        pairs: set[tuple[str, str]],
    ) -> None:
        """Add horizontal box-drawing bits (`LINE_LEFT`/`LINE_RIGHT`) and lineage metadata at `(x, y)`."""
        self.edge_h_cells[x, y] = self.edge_h_cells.get((x, y), 0) | mask
        if pairs:
            self.cell_h_lineages[x, y].update(pairs)
            self.record_cell_lineages(x, y, pairs)

    def add_v_mask(
        self,
        x: int,
        y: int,
        mask: int,
        pairs: set[tuple[str, str]],
    ) -> None:
        """Add vertical box-drawing bits (`LINE_UP`/`LINE_DOWN`) and lineage metadata at `(x, y)`."""
        self.edge_v_cells[x, y] = self.edge_v_cells.get((x, y), 0) | mask
        if pairs:
            self.cell_v_lineages[x, y].update(pairs)
            self.record_cell_lineages(x, y, pairs)

    def draw_skip_level_bridge(
        self,
        x0: int,
        y: int,
        parent_id: str,
        pairs: set[tuple[str, str]],
    ) -> None:
        """Draw a `┄┄┄ #parent ┄┄┄` pass-through bridge across a skipped intermediate column."""
        max_tag = BOX_WIDTH - 6
        raw_tag = f"#{parent_id}"
        if len(raw_tag) > max_tag:
            raw_tag = raw_tag[: max_tag - 1] + "…"
        tag = f" {raw_tag} "
        left_pad = (BOX_WIDTH - len(tag)) // 2
        right_pad = BOX_WIDTH - len(tag) - left_pad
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
                self.add_h_mask(x, y0, LINE_LEFT | LINE_RIGHT, pairs)
            return
        pivot_x = max(x0, min(x1, mid_x))
        self.add_h_mask(x0, y0, LINE_LEFT, pairs)
        for x in range(x0, pivot_x):
            self.add_h_mask(x, y0, LINE_RIGHT, pairs)
            self.add_h_mask(x + 1, y0, LINE_LEFT, pairs)
        self.junction_cells.add((pivot_x, y0))
        step = 1 if y1 > y0 else -1
        out_bit = LINE_DOWN if step > 0 else LINE_UP
        in_bit = LINE_UP if step > 0 else LINE_DOWN
        for y in range(y0, y1, step):
            self.add_v_mask(pivot_x, y, out_bit, pairs)
            self.add_v_mask(pivot_x, y + step, in_bit, pairs)
        self.junction_cells.add((pivot_x, y1))
        for x in range(pivot_x, x1):
            self.add_h_mask(x, y1, LINE_RIGHT, pairs)
            self.add_h_mask(x + 1, y1, LINE_LEFT, pairs)
        self.add_h_mask(x1, y1, LINE_RIGHT, pairs)

    def lineage_style_for(
        self,
        pairs: set[tuple[str, str]] | None,
        selected_id: str | None,
        *,
        is_merge: bool = False,
        is_bridge: bool = False,
    ) -> str:
        """Return semantic wire style: bold blue for incoming parents, sky for outgoing children."""
        if selected_id and pairs:
            if any(child == selected_id for _, child in pairs):
                return f"bold {COLOR_BLUE}"
            if any(parent == selected_id for parent, _ in pairs):
                return COLOR_SKY
        if is_merge:
            return COLOR_LAVENDER
        if is_bridge:
            return EDGE_STYLE
        return EDGE_STYLE

    def resolve_edge_cell(
        self,
        x: int,
        y: int,
        selected_id: str | None,
    ) -> tuple[str, str | None]:
        """Resolve `(glyph, style)` for canvas cell `(x, y)` outside node cards."""
        is_merge = (x, y) in self.merge_cells
        if (x, y) in self.edge_arrows:
            return (
                ARROWHEAD,
                self.lineage_style_for(
                    self.cell_lineages.get((x, y)), selected_id, is_merge=is_merge
                ),
            )
        if (bridge_ch := self.bridge_cells.get((x, y))) is not None:
            return (
                bridge_ch,
                self.lineage_style_for(
                    self.cell_lineages.get((x, y)), selected_id, is_bridge=True
                ),
            )
        h_mask = self.edge_h_cells.get((x, y), 0)
        v_mask = self.edge_v_cells.get((x, y), 0)
        mask = h_mask | v_mask
        if not mask:
            return (" ", None)
        if h_mask and v_mask and (x, y) not in self.junction_cells:
            h_style = self.lineage_style_for(self.cell_h_lineages.get((x, y)), selected_id)
            v_style = self.lineage_style_for(self.cell_v_lineages.get((x, y)), selected_id)
            if h_style != EDGE_STYLE and v_style == EDGE_STYLE:
                return (BOX_LINE_GLYPHS.get(h_mask, "─"), h_style)
            if v_style != EDGE_STYLE and h_style == EDGE_STYLE:
                return (BOX_LINE_GLYPHS.get(v_mask, "│"), v_style)
            return (BRIDGE_CROSS_GLYPH, h_style if h_style != EDGE_STYLE else EDGE_STYLE)
        return (
            BOX_LINE_GLYPHS.get(mask, " "),
            self.lineage_style_for(self.cell_lineages.get((x, y)), selected_id, is_merge=is_merge),
        )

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
            box_line = self.node_boxes.get((x, y))
            if box_line is not None:
                if run_chars:
                    row.append("".join(run_chars), style=run_style)
                    run_chars.clear()
                    run_style = None
                row.append_text(box_line)
                x += BOX_WIDTH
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

    def flush_canvas(self, *, layout_changed: bool) -> None:
        """Write joined `self.canvas_rows` into `self.canvas_surface`, skipping layout on ticks."""
        drawing = (
            Text("\n", no_wrap=True).join(self.canvas_rows)
            if self.canvas_rows
            else Text(no_wrap=True)
        )
        self.canvas_surface.update(drawing, layout=layout_changed)

    def lineage_badge(
        self,
        key: str,
        parents: Sequence[str],
        depths: dict[object, int],
    ) -> tuple[str, str]:
        """Return `(badge_text, style)` distinguishing adjacent (`←`), skip-level (`⇐`), and merge (`⊕`)."""
        if key == BASELINE_ID:
            return (self.app.tr("Baseline"), "dim")
        if not parents:
            return ("", "dim")
        child_depth = depths.get(key, 0)
        if len(parents) >= 2:
            joined = (
                "+".join(f"#{parent}" for parent in parents)
                if len(parents) == 2
                else f"#{parents[0]}+#{parents[1]}+{len(parents) - 2}"
            )
            return (f"⊕ {joined}", COLOR_LAVENDER)
        parent = parents[0]
        if child_depth > depths.get(parent, 0) + 1:
            return (f"⇐ #{parent}", COLOR_SKY)
        return (f"← #{parent}", "dim")

    def card_footer(
        self,
        item: ExplorationItem | None,
        status: DisplayStatus | None,
    ) -> tuple[str, str]:
        """Return `(footer_text, style)` for row 3 showing quantitative metrics or concise stage state."""
        if item is None:
            return ("", "dim")

        valid_measured = [
            m for m in item.measurements if m.status == "valid" and m.value is not None
        ]
        reference_measured = [
            m for m in item.measurements if m.status == "reference" and m.value is not None
        ]
        failed_count = sum(1 for m in item.measurements if m.status == "failed")

        if item.exploration_id != BASELINE_ID and valid_measured:
            scored: list[tuple[float, ExperimentMetricResult]] = []
            for measurement in valid_measured:
                gain = improvement_percent(
                    measurement, self.app.baselines.get(comparison_key(measurement))
                )
                if gain is not None:
                    scored.append((gain, measurement))
            if scored:
                best_gain, best_metric = max(scored, key=lambda pair: pair[0])
                value_str = format_card_metric(best_metric.value, best_metric.unit)
                if best_gain > 0.05:
                    arrow, style = "↑ ", f"bold {COLOR_GREEN}"
                elif best_gain < -0.05:
                    arrow, style = "↓ ", COLOR_ROSE
                else:
                    arrow, style = "", "dim"
                return (
                    self.app.tr("{arrow}{gain:+.1f}% · {value}").format(
                        arrow=arrow, gain=best_gain, value=value_str
                    ),
                    style,
                )

        if valid_measured:
            lead = select_lead_measurement(valid_measured)
            value_str = format_card_metric(lead.value, lead.unit)
            if len(valid_measured) == 1:
                return (f"{value_str} · {lead.condition}", COLOR_SKY)
            return (
                self.app.tr("{value} · {count} metrics").format(
                    value=value_str, count=len(valid_measured)
                ),
                COLOR_SKY,
            )

        if reference_measured:
            lead = select_lead_measurement(reference_measured)
            value_str = format_card_metric(lead.value, lead.unit)
            return (self.app.tr("{value} (ref)").format(value=value_str), COLOR_SKY)

        if failed_count:
            if status in ("pending_confirmation", "approved", "exploring"):
                return (self.app.tr("Revising for retry"), COLOR_BLUE)
            if item.exploration_id == BASELINE_ID and status == "mature":
                return (
                    self.app.tr("Default config OOM (see child control)"),
                    COLOR_AMBER,
                )
            template = (
                "Baseline failed ({count})"
                if item.exploration_id == BASELINE_ID
                else "Evaluation failed ({count})"
            )
            return (self.app.tr(template).format(count=failed_count), COLOR_ROSE)

        if item.branch_stop_reason:
            return (self.app.tr("Stopped"), "dim")
        if status == "experimenting" and item.estimated_seconds:
            return (
                self.app.tr("Running · est. {duration}").format(
                    duration=format_seconds(item.estimated_seconds)
                ),
                COLOR_SKY,
            )
        if status in ("approved", "exploring") and item.prior_stage_durations:
            return (
                self.app.tr("Stage {stage} · implementing").format(
                    stage=len(item.prior_stage_durations)
                ),
                COLOR_BLUE,
            )
        if item.exploration_id == BASELINE_ID and status == "mature":
            return (self.app.tr("Verified & adopted"), "dim")
        stage_defaults: dict[DisplayStatus, str] = {
            "pending_confirmation": "Awaiting direction review",
            "approved": "Implementing & exploring",
            "exploring": "Implementing & exploring",
            "queued_for_experiment": "Waiting in experiment queue",
            "experimenting": "Running evaluation…",
            "mature": "Verified & adopted",
            "retired": "Unadopted branch",
            "rejected": "Rejected",
            "blocked": "Blocked",
        }
        default_label = stage_defaults.get(status, "") if status is not None else ""
        return (self.app.tr(default_label) if default_label else "", "dim")

    def action_move_node(self, direction: str) -> None:
        """Select and scroll to the nearest exploration or Watchdog card in `direction`."""
        if not self.node_regions:
            return
        current = next(
            (
                region
                for region, node in self.node_regions.items()
                if nodes_equal(node, self.selected)
            ),
            None,
        )
        if current is None:
            target = next(iter(self.node_regions))
        else:
            choices = []
            for region in self.node_regions:
                dx, dy = region.x - current.x, region.y - current.y
                forward, side = {
                    "right": (dx, dy),
                    "left": (-dx, dy),
                    "down": (dy, dx),
                    "up": (-dy, dx),
                }[direction]
                if forward > 0:
                    choices.append((forward + abs(side), abs(side), region))
            if not choices:
                return
            target = min(choices, key=lambda choice: choice[:2])[2]
        self.scroll_to_region(target, animate=False)
        self.post_message(self.Selected(self.node_regions[target]))

    def on_click(self, event: events.Click) -> None:
        """Select the exploration or Watchdog card containing the clicked canvas cell."""
        point = event.screen_offset - self.canvas_surface.region.offset
        for region, node in self.node_regions.items():
            if region.contains_point(point):
                self.post_message(self.Selected(node))
                return


# -----------------------------------------------------------------------------
# Node card rendering, border-comet animation, parent-aligned layout, and edges
# -----------------------------------------------------------------------------


def nodes_equal(left: GraphNode | None, right: GraphNode | None) -> bool:
    """Return whether two `GraphNode` values identify the same exploration ID or report `Path`."""
    if isinstance(left, ExplorationItem) and isinstance(right, ExplorationItem):
        return left.exploration_id == right.exploration_id
    return left == right


def select_lead_measurement(
    measurements: Sequence[ExperimentMetricResult],
) -> ExperimentMetricResult:
    """Pick the primary headline measurement (preferring throughput metrics under higher concurrency)."""
    for candidate in reversed(measurements):
        lowered = candidate.metric.lower()
        if "throughput" in lowered or "吞吐" in lowered or "tps" in lowered:
            return candidate
    return measurements[0]


def format_card_metric(value: float | None, unit: str) -> str:
    """Format `(value, unit)` compactly (`1250 tok/s`, `28.4 us`) for 28-column node cards."""
    if value is None:
        return "—"
    compact_unit = unit.strip().replace("tokens/s", "tok/s").replace("token/s", "tok/s")
    if abs(value) >= 100 and value == round(value):
        num = f"{round(value)}"
    else:
        num = f"{value:.4g}"
    return f"{num} {compact_unit}" if compact_unit else num


def padded_card_line(content: Text) -> Text:
    """Truncate or right-pad `content` to `INNER_WIDTH` cells with 1-space inner card margins."""
    fitted = content.copy()
    fitted.no_wrap = True
    fitted.truncate(INNER_WIDTH, overflow="ellipsis", pad=True)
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
    return padded_card_line(row)


def format_status_row(card: RenderedCard, spinner: str | None) -> Text:
    """Build row 2 pairing the left status indicator with a right-aligned lineage tag."""
    glyph = spinner if spinner is not None else card.status_glyph
    if card.muted and not card.selected:
        status_style = "dim"
    elif card.color == "default":
        status_style = "bold" if (card.selected or spinner is not None) else ""
    elif card.selected or spinner is not None or card.color in (COLOR_GREEN, COLOR_LAVENDER):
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
        return padded_card_line(left)

    max_left = max(8, INNER_WIDTH - right.cell_len - 1)
    if left.cell_len > max_left:
        left.truncate(max_left, overflow="ellipsis")
    gap = max(1, INNER_WIDTH - left.cell_len - right.cell_len)
    combined = Text.assemble(left, " " * gap, right)
    return padded_card_line(combined)


def format_footer_row(card: RenderedCard) -> Text:
    """Build row 3 showing headline `% vs #0` gain, experiment summary, or current stage."""
    style = "dim" if (card.muted and not card.selected) else card.footer_style
    text = Text(" ".join(card.footer_text.split()), style=style, no_wrap=True)
    return padded_card_line(text)


def active_comet_styles(color: str) -> tuple[str, str]:
    """Return `(head_style, tail_style)` for the animated border comet given base `color`."""
    if color == COLOR_GREEN:
        return f"bold {COLOR_GREEN}", COLOR_GREEN
    if color == COLOR_SKY:
        return f"bold {COLOR_SKY}", COLOR_SKY
    if color in (COLOR_BLUE, "default"):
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
    if distance <= 4:
        return heavy_glyph, tail_style
    if distance <= 6:
        return base_glyph, tail_style
    return base_glyph, base_style


def append_coalesced_border(cells: Sequence[tuple[str, str]]) -> Text:
    """Build a border `Text` row merging adjacent cells with identical styles into single Spans."""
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


def build_node_box(card: RenderedCard, anim_tick: int | None = None) -> list[Text]:
    """Build all `card.height` rows of one node card, animating its border when `anim_tick` is set."""
    top_left, top_right, bottom_left, bottom_right, horizontal, vertical = (
        "╔╗╚╝═║" if card.selected else "╭╮╰╯─│"
    )
    if card.selected:
        border_style = f"bold {card.color}" if card.color != "default" else "bold"
    elif card.muted:
        border_style = "dim"
    else:
        border_style = card.color

    spinner = SPINNER_FRAMES[anim_tick % len(SPINNER_FRAMES)] if anim_tick is not None else None
    interior_rows = [format_title_row(card), format_status_row(card, spinner)]
    if card.height >= 5:
        interior_rows.append(format_footer_row(card))
    while len(interior_rows) < card.height - 2:
        interior_rows.append(padded_card_line(Text()))

    if anim_tick is None:
        lines = [Text(top_left + horizontal * (BOX_WIDTH - 2) + top_right, style=border_style)]
        for row in interior_rows:
            lines.append(Text.assemble((vertical, border_style), row, (vertical, border_style)))
        lines.append(
            Text(bottom_left + horizontal * (BOX_WIDTH - 2) + bottom_right, style=border_style)
        )
        return lines

    height = card.height
    half = BOX_WIDTH + height - 2
    head = anim_tick % half
    head_style, tail_style = active_comet_styles(card.color)
    heavy_h = horizontal if card.selected else "━"
    heavy_v = vertical if card.selected else "┃"

    top_cells = []
    for col in range(BOX_WIDTH):
        base_glyph = top_left if col == 0 else top_right if col == BOX_WIDTH - 1 else horizontal
        heavy_glyph = base_glyph if col in (0, BOX_WIDTH - 1) else heavy_h
        top_cells.append(
            comet_border_cell(
                col, half, head, base_glyph, heavy_glyph, head_style, tail_style, border_style
            )
        )
    lines = [append_coalesced_border(top_cells)]

    perimeter = 2 * half
    for row_index, row in enumerate(interior_rows):
        offset = row_index + 1
        left_glyph, left_style = comet_border_cell(
            perimeter - offset, half, head, vertical, heavy_v, head_style, tail_style, border_style
        )
        right_glyph, right_style = comet_border_cell(
            BOX_WIDTH - 1 + offset,
            half,
            head,
            vertical,
            heavy_v,
            head_style,
            tail_style,
            border_style,
        )
        lines.append(Text.assemble((left_glyph, left_style), row, (right_glyph, right_style)))

    bottom_cells = []
    for col in range(BOX_WIDTH):
        perimeter_index = 2 * BOX_WIDTH + height - 3 - col
        base_glyph = (
            bottom_left if col == 0 else bottom_right if col == BOX_WIDTH - 1 else horizontal
        )
        heavy_glyph = base_glyph if col in (0, BOX_WIDTH - 1) else heavy_h
        bottom_cells.append(
            comet_border_cell(
                perimeter_index,
                half,
                head,
                base_glyph,
                heavy_glyph,
                head_style,
                tail_style,
                border_style,
            )
        )
    lines.append(append_coalesced_border(bottom_cells))
    return lines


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
) -> dict[object, int]:
    """Place `column` items near `desired_centers` without overlap via colliding-block centering.

    Merges adjacent items whenever their ideal positions would overlap (Pool Adjacent Violators),
    centering each contiguous block on the mean of its members' `desired_centers` so fan-outs
    straddle their parent symmetrically and 1-to-1 children align on straight horizontal lines.
    """
    blocks: list[list[object]] = []
    block_starts: list[float] = []

    def block_span(members: Sequence[object]) -> int:
        return sum(heights[m] for m in members) + ROW_GAP * (len(members) - 1)

    def ideal_block_start(members: Sequence[object]) -> float:
        offsets: list[tuple[int, object]] = []
        offset = 0
        for member in members:
            offsets.append((offset, member))
            offset += heights[member] + ROW_GAP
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
            prev_end = block_starts[-2] + block_span(blocks[-2]) + ROW_GAP
            if prev_end <= block_starts[-1]:
                break
            merged = blocks[-2] + blocks[-1]
            blocks[-2:] = [merged]
            block_starts[-2:] = [ideal_block_start(merged)]

    ys: dict[object, int] = {}
    prev_bottom: int | None = None
    for members, start in zip(blocks, block_starts):
        cursor = round(start)
        if prev_bottom is not None:
            cursor = max(cursor, prev_bottom + ROW_GAP)
        for member in members:
            ys[member] = cursor
            cursor += heights[member] + ROW_GAP
        prev_bottom = cursor - ROW_GAP
    return ys


def layout(items: Sequence[ExplorationItem], hidden=frozenset()):
    """Compute `(positions, edges, heights, parents, depths, edge_lineages)` with shared skip trunks.

    Layout pipeline:
        prune `hidden` nodes while preserving transitive edges
            --> assign topological `depths` & shared `(parent, depth)` skip-level trunk rails
            --> order each column by parent barycenter (minimizing edge crossings)
            --> forward Y pass (align children with parent midpoints)
            --> backward Y pass (center multi-child parents over their children)
            --> forward polish pass & normalize `(CANVAS_PAD_X, CANVAS_PAD_Y)`
    """
    parents: dict[str, list[str]] = {
        item.exploration_id: list(dict.fromkeys(item.parent_exploration_ids))
        for item in items
    }
    if hidden:
        for key in TopologicalSorter(parents).static_order():
            if key in parents:
                parents[key] = list(
                    dict.fromkeys(
                        ancestor
                        for parent in parents[key]
                        for ancestor in (parents.get(parent, [parent]) if parent in hidden else [parent])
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
            if in_deg <= 3:
                heights[key] = CARD_HEIGHT
            else:
                heights[key] = in_deg + 2 + (1 - in_deg % 2)

    max_depth = max(columns)
    columns[0].sort(key=node_sort_key)
    order_rank: dict[object, float] = {key: float(idx) for idx, key in enumerate(columns[0])}
    for depth in range(1, max_depth + 1):
        col = columns[depth]
        col.sort(
            key=lambda key: (
                (
                    sum(order_rank[src] for src in incoming_adj[key]) / len(incoming_adj[key])
                    if incoming_adj.get(key)
                    else float("inf")
                ),
                node_sort_key(key),
            )
        )
        for idx, key in enumerate(col):
            order_rank[key] = float(idx)

    # Pass 1 (left-to-right): align children across from the average midpoint of their parents.
    y_coords: dict[object, int] = {}
    cursor = 0
    for key in columns[0]:
        y_coords[key] = cursor
        cursor += heights[key] + ROW_GAP

    for depth in range(1, max_depth + 1):
        desired = {
            key: sum(node_midpoint(y_coords[src], heights[src]) for src in incoming_adj[key])
            / len(incoming_adj[key])
            for key in columns[depth]
            if incoming_adj.get(key)
        }
        y_coords.update(place_column_toward_targets(columns[depth], heights, desired))

    # Pass 2 (right-to-left): center parents over the vertical span of their outgoing children.
    for depth in range(max_depth - 1, -1, -1):
        desired_parents: dict[object, float] = {}
        for key in columns[depth]:
            children = outgoing_adj.get(key, ())
            if children:
                child_mids = [node_midpoint(y_coords[ch], heights[ch]) for ch in children]
                desired_parents[key] = (min(child_mids) + max(child_mids)) / 2.0
            else:
                desired_parents[key] = float(node_midpoint(y_coords[key], heights[key]))
        y_coords.update(place_column_toward_targets(columns[depth], heights, desired_parents))

    # Pass 3 (left-to-right): keep skip-level bridges straight and snap leaf columns to parents.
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
        y_coords.update(place_column_toward_targets(columns[depth], heights, desired_final))

    min_y = min(y_coords.values(), default=0)
    shift_y = CANVAS_PAD_Y - min_y
    positions = {
        key: (CANVAS_PAD_X + depths[key] * COLUMN_STEP, y + shift_y)
        for key, y in y_coords.items()
    }
    return positions, edges, heights, parents, depths, edge_lineages
