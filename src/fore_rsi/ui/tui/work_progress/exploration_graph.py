# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal lineage DAG and Watchdog chain canvas with uniform orthogonal connectors."""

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
from fore_rsi.workflow_runtimes.exploration_pool import ExplorationItem

from .i18n import ACTIVE_STATUSES, STATUS_STYLES

__all__ = ["ExplorationGraph", "GraphNode"]

type GraphNode = ExplorationItem | Path

BOX_WIDTH = 24
GUTTER_WIDTH = 6
COLUMN_STEP = BOX_WIDTH + GUTTER_WIDTH
ARROWHEAD = "►"
EDGE_STYLE = "dim"
SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
ANIMATION_INTERVAL_SECONDS = 0.15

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
    """Cached geometry, status color, labels, and live-working flag for one graph card."""

    node: GraphNode | None
    x: int
    y: int
    height: int
    selected: bool
    color: str
    labels: tuple[str, ...]
    working: bool


class ExplorationGraph(ScrollableContainer):
    """Interactive scrollable canvas rendering the exploration DAG and Watchdog report chain.

    Mounted inside `WorkProgressApp`. Places exploration nodes left-to-right by topological depth
    with uniform subtle orthogonal box-drawing arrows (`───►`), renders published Watchdog reviews
    along an independent horizontal node track underneath, and updates selection or active-node
    animations in place (`layout=False`) by rebuilding only the affected canvas rows.
    """

    class Selected(Message):
        """Posted when the operator selects an exploration or Watchdog node via keys or mouse."""

        def __init__(self, item: GraphNode) -> None:
            """Bind the newly selected `ExplorationItem` or Watchdog `Path`."""
            super().__init__()
            self.item = item

    DEFAULT_CSS = """
    ExplorationGraph { height: 1fr; }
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
        self.edge_cells: dict[tuple[int, int], int] = {}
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
        """Compute DAG and Watchdog chain geometry, rasterize uniform orthogonal arrows, and render.

        Called by `WorkProgressApp.redraw()`. Caches `RenderedCard` entries and `self.canvas_rows`
        so `update_selection()` and `advance_animation()` touch only the rows whose boxes changed.

        Rendering & animation pipeline:
            compute `measurement_labels` per item --> `layout(items, hidden, measurement_labels)`
                --> assign arrival `ports` & per-source vertical gutter channels
                --> rasterize uniform `EDGE_STYLE` orthogonal connectors (`─│╭╮╰╯├┤┼`) + `►`
                --> build exploration cards & Watchdog chain cards
                --> `sync_animation_timer()` --> rebuild `canvas_rows` --> `flush_canvas`
        """
        old_size = (self.canvas_width, self.canvas_height)
        by_id = {item.exploration_id: item for item in items}
        statuses = {key: self.app.display_status(item) for key, item in by_id.items()}
        styles = {key: STATUS_STYLES[status] for key, status in statuses.items()}
        self.selected = selected
        selected_id = selected.exploration_id if isinstance(selected, ExplorationItem) else None
        selected_report = selected if isinstance(selected, Path) else None
        measurement_labels = {key: self.measurement_labels(item) for key, item in by_id.items()}
        positions, edges, heights = layout(items, hidden, measurement_labels)

        incoming = defaultdict(list)
        for source, target in edges:
            if isinstance(target, str):
                incoming[target].append(source)
        ports = {}
        for target, sources in incoming.items():
            sources.sort(key=lambda source: positions[source][1])
            for row, source in enumerate(sources, start=1):
                ports[source, target] = positions[target][1] + row

        column_sources: dict[int, list[object]] = defaultdict(list)
        for source, _ in edges:
            source_x = positions[source][0]
            if source not in column_sources[source_x]:
                column_sources[source_x].append(source)
        source_channels = {
            (source_x, source): index
            for source_x, group in column_sources.items()
            for index, source in enumerate(
                sorted(group, key=lambda key: positions[key][1])
            )
        }

        self.edge_cells = {}
        self.edge_arrows = set()
        self.node_boxes = {}
        self.cards = []
        self.active_nodes = []
        self.node_regions = {}

        # Stage 1: Rasterize pass-through horizontal rails across skipped intermediate columns.
        for key, (wx, wy) in positions.items():
            if isinstance(key, tuple):
                draw_horizontal_rail(self.edge_cells, wx, wx + BOX_WIDTH - 1, wy + 1)

        # Stage 2: Rasterize uniform orthogonal connectors and `►` arrowheads across gutters.
        usable_channels = max(1, GUTTER_WIDTH - 3)
        for source, target in edges:
            source_x, source_y = positions[source]
            target_x, target_y = positions[target]
            start_x = source_x + BOX_WIDTH
            channel = source_channels[source_x, source]
            mid_x = start_x + 1 + (channel % usable_channels)
            if isinstance(target, str):
                arrival_y = ports[source, target]
                arrow_x = target_x - 1
                self.edge_arrows.add((arrow_x, arrival_y))
                draw_orthogonal_edge(
                    self.edge_cells,
                    (start_x, source_y + 1),
                    (arrow_x - 1, arrival_y),
                    mid_x,
                )
            else:
                draw_orthogonal_edge(
                    self.edge_cells,
                    (start_x, source_y + 1),
                    (target_x - 1, target_y + 1),
                    mid_x,
                )

        # Stage 3: Build exploration node cards and register active animation targets.
        live = self.app.show_live_progress
        for key, (x, y) in positions.items():
            if not isinstance(key, str):
                continue
            item = by_id.get(key)
            height = heights[key]
            if item:
                self.node_regions[Region(x, y, BOX_WIDTH, height)] = item
            subtitle, color = styles.get(key, ("External reference", "default"))
            title = f"#{key} {item.name}" if item else f"#{key}"
            labels = [title, self.app.tr(subtitle)]
            if item and item.branch_stop_reason:
                labels.append(self.app.tr("Stopped"))
            labels.extend(measurement_labels.get(key, ()))
            is_selected = key == selected_id
            working = (
                live
                and item is not None
                and not item.branch_stop_reason
                and statuses.get(key) in ACTIVE_STATUSES
            )
            card = RenderedCard(
                node=item,
                x=x,
                y=y,
                height=height,
                selected=is_selected,
                color=color,
                labels=tuple(labels),
                working=working,
            )
            self.cards.append(card)
            if working:
                self.active_nodes.append(card)
            self.paint_card(card)

        dag_width = max((x + BOX_WIDTH for x, _ in positions.values()), default=0)
        dag_height = max(
            (y + heights.get(key, 4) for key, (_, y) in positions.items()),
            default=0,
        )

        # Stage 4: Append published Watchdog reports as an independent horizontal node chain.
        watchdog_width = 0
        total_height = dag_height
        if watchdog_reports:
            chain_y = dag_height + 2 if dag_height else 0
            card_height = 4
            for index, report_path in enumerate(watchdog_reports):
                x = index * COLUMN_STEP
                number = index + 1
                is_selected = report_path == selected_report
                labels = (
                    self.app.tr("Watchdog #{number}").format(number=number),
                    self.app.tr("Review #{number}").format(number=number),
                )
                card = RenderedCard(
                    node=report_path,
                    x=x,
                    y=chain_y,
                    height=card_height,
                    selected=is_selected,
                    color="cyan",
                    labels=labels,
                    working=False,
                )
                self.cards.append(card)
                self.paint_card(card)
                self.node_regions[Region(x, chain_y, BOX_WIDTH, card_height)] = report_path
                if index > 0:
                    prev_end = (index - 1) * COLUMN_STEP + BOX_WIDTH
                    arrow_x = x - 1
                    self.edge_arrows.add((arrow_x, chain_y + 1))
                    draw_orthogonal_edge(
                        self.edge_cells,
                        (prev_end, chain_y + 1),
                        (arrow_x - 1, chain_y + 1),
                        prev_end + 2,
                    )
            watchdog_width = (len(watchdog_reports) - 1) * COLUMN_STEP + BOX_WIDTH
            total_height = chain_y + card_height

        self.canvas_width = max(dag_width, watchdog_width)
        self.canvas_height = total_height
        self.canvas_rows = [self.build_canvas_row(y) for y in range(self.canvas_height)]
        self.sync_animation_timer()
        self.flush_canvas(layout_changed=(self.canvas_width, self.canvas_height) != old_size)

    def update_selection(self, selected: GraphNode | None) -> None:
        """Update only the deselected and newly selected card borders in place without re-layout."""
        self.selected = selected
        dirty_rows: set[int] = set()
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
        lines = build_node_box(
            card.labels,
            card.height,
            card.selected,
            card.color,
            self.anim_tick if card.working else None,
        )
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

    def build_canvas_row(self, y: int) -> Text:
        """Compose horizontal canvas row `y`, coalescing adjacent edge/space runs to minimize Spans."""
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
            if (x, y) in self.edge_arrows:
                char, style = ARROWHEAD, EDGE_STYLE
            elif mask := self.edge_cells.get((x, y), 0):
                char, style = BOX_LINE_GLYPHS.get(mask, " "), EDGE_STYLE
            else:
                char, style = " ", None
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

    def measurement_labels(self, item: ExplorationItem) -> tuple[str, ...]:
        """Return compact card subtitle lines summarizing `#0` or single-metric percentage gain."""
        if item.exploration_id == BASELINE_ID:
            return (self.app.tr("Baseline"),)
        if not item.measurements:
            return ()
        if len(item.measurements) == 1:
            measurement = item.measurements[0]
            gain = improvement_percent(
                measurement, self.app.baselines.get(comparison_key(measurement))
            )
            if gain is not None:
                return (
                    f"{measurement.metric} · {measurement.condition}",
                    self.app.tr("{gain:+.3g}% vs #0").format(gain=gain),
                )
        return (self.app.tr("Measurements"),)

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
# Node card rendering, border-comet animation, topological layout, and edges
# -----------------------------------------------------------------------------


def nodes_equal(left: GraphNode | None, right: GraphNode | None) -> bool:
    """Return whether two `GraphNode` values identify the same exploration ID or report `Path`."""
    if isinstance(left, ExplorationItem) and isinstance(right, ExplorationItem):
        return left.exploration_id == right.exploration_id
    return left == right


def center_box_text(label: str, text_style: str = "") -> Text:
    """Truncate and center `label` inside the `BOX_WIDTH - 2` interior width of a node card."""
    content = Text(" ".join(label.split()), style=text_style)
    content.truncate(BOX_WIDTH - 2, overflow="ellipsis")
    content.align("center", BOX_WIDTH - 2)
    return content


def active_comet_styles(color: str) -> tuple[str, str]:
    """Return `(head_style, tail_style)` for the animated border comet given base `color`."""
    if color == "green":
        return "bold bright_green", "bright_green"
    if color in ("blue", "default"):
        return "bold bright_cyan", "cyan"
    return "bold bright_cyan", f"bold {color}"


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


def build_node_box(
    labels: Sequence[str],
    height: int,
    selected: bool,
    color: str,
    anim_tick: int | None = None,
) -> list[Text]:
    """Build all `height` rows of one node card, optionally animating its border and status row."""
    top_left, top_right, bottom_left, bottom_right, horizontal, vertical = (
        "╔╗╚╝═║" if selected else "╭╮╰╯─│"
    )
    border_style = f"bold {color}" if selected and color != "default" else ("bold" if selected else color)
    padded_labels = list(labels) + [""] * (height - 2 - len(labels))
    if anim_tick is None:
        lines = [Text(top_left + horizontal * (BOX_WIDTH - 2) + top_right, style=border_style)]
        for row_idx, label in enumerate(padded_labels):
            label_style = "bold" if row_idx == 0 and selected else ""
            lines.append(
                Text.assemble(
                    (vertical, border_style),
                    center_box_text(label, label_style),
                    (vertical, border_style),
                )
            )
        lines.append(
            Text(bottom_left + horizontal * (BOX_WIDTH - 2) + bottom_right, style=border_style)
        )
        return lines

    half = BOX_WIDTH + height - 2
    head = anim_tick % half
    head_style, tail_style = active_comet_styles(color)
    heavy_h = horizontal if selected else "━"
    heavy_v = vertical if selected else "┃"
    spinner = SPINNER_FRAMES[anim_tick % len(SPINNER_FRAMES)]
    status_style = "bold" if color == "default" else f"bold {color}"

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
    for row_index, label in enumerate(padded_labels):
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
        content = (
            center_box_text(f"{spinner} {label}", status_style)
            if row_index == 1
            else center_box_text(label, "bold" if row_index == 0 and selected else "")
        )
        lines.append(
            Text.assemble((left_glyph, left_style), content, (right_glyph, right_style))
        )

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


def layout(items, hidden, measurement_labels):
    """Compute `(positions, edges, heights)` placing each generation in its own vertical column."""
    parents = {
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
                        for ancestor in (parents[parent] if parent in hidden else [parent])
                    )
                )
        parents = {key: sources for key, sources in parents.items() if key not in hidden}

    columns = defaultdict(list)
    depths = {}
    for key in TopologicalSorter(parents).static_order():
        depth = max((depths[parent] + 1 for parent in parents.get(key, ())), default=0)
        depths[key] = depth
        columns[depth].append(key)

    edges = []
    for child, sources in parents.items():
        for parent in sources:
            previous = parent
            for depth in range(depths[parent] + 1, depths[child]):
                waypoint = (parent, child, depth)
                columns[depth].append(waypoint)
                edges.append((previous, waypoint))
                previous = waypoint
            edges.append((previous, child))

    minimum_heights = {
        item.exploration_id: (
            4 + bool(item.branch_stop_reason) + len(measurement_labels[item.exploration_id])
        )
        for item in items
    }
    heights = {
        key: max(minimum_heights.get(key, 4), len(parents.get(key, ())) + 2)
        for key in depths
    }
    column_heights = {
        depth: sum(heights.get(key, 4) + 1 for key in column) - 1
        for depth, column in columns.items()
    }
    height = max(column_heights.values(), default=0)
    positions = {}
    for depth, column in columns.items():
        y = (height - column_heights[depth]) // 2
        for key in column:
            positions[key] = (depth * COLUMN_STEP, y)
            y += heights.get(key, 4) + 1
    return positions, edges, heights


def draw_horizontal_rail(
    cells: dict[tuple[int, int], int],
    x0: int,
    x1: int,
    y: int,
) -> None:
    """Draw a continuous `─` pass-through rail across `[x0, x1]` at row `y`."""
    mask = LINE_LEFT | LINE_RIGHT
    for x in range(x0, x1 + 1):
        cells[x, y] = cells.get((x, y), 0) | mask


def draw_orthogonal_edge(
    cells: dict[tuple[int, int], int],
    start: tuple[int, int],
    end: tuple[int, int],
    mid_x: int,
) -> None:
    """Route an orthogonal connector `(x0, y0) -> (mid_x, y0) -> (mid_x, y1) -> (x1, y1)` in `cells`."""
    x0, y0 = start
    x1, y1 = end
    if x1 < x0:
        return
    if y0 == y1:
        draw_horizontal_rail(cells, x0, x1, y0)
        return
    pivot_x = max(x0, min(x1, mid_x))
    cells[x0, y0] = cells.get((x0, y0), 0) | LINE_LEFT
    for x in range(x0, pivot_x):
        cells[x, y0] = cells.get((x, y0), 0) | LINE_RIGHT
        cells[x + 1, y0] = cells.get((x + 1, y0), 0) | LINE_LEFT
    step = 1 if y1 > y0 else -1
    out_bit = LINE_DOWN if step > 0 else LINE_UP
    in_bit = LINE_UP if step > 0 else LINE_DOWN
    for y in range(y0, y1, step):
        cells[pivot_x, y] = cells.get((pivot_x, y), 0) | out_bit
        cells[pivot_x, y + step] = cells.get((pivot_x, y + step), 0) | in_bit
    for x in range(pivot_x, x1):
        cells[x, y1] = cells.get((x, y1), 0) | LINE_RIGHT
        cells[x + 1, y1] = cells.get((x + 1, y1), 0) | LINE_LEFT
    cells[x1, y1] = cells.get((x1, y1), 0) | LINE_RIGHT
