# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Terminal lineage DAG canvas rendering exploration boxes and Braille edges by generation."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from graphlib import TopologicalSorter

from rich.text import Text
from textual import events
from textual.containers import ScrollableContainer
from textual.geometry import Region
from textual.message import Message
from textual.timer import Timer
from textual.widgets import Static

from fore_rsi.reporting import BASELINE_ID, comparison_key, improvement_percent
from fore_rsi.workflow_runtimes.exploration_pool import ExplorationItem

from .i18n import ACTIVE_STATUSES, STATUS_STYLES

__all__ = ["ExplorationGraph"]

BOX_WIDTH = 24
COLUMN_STEP = BOX_WIDTH + 6
SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
ANIMATION_INTERVAL_SECONDS = 0.6


@dataclass(slots=True, frozen=True)
class ActiveNodeBox:
    """Cached coordinates and label lines used to animate one live working node card."""

    x: int
    y: int
    height: int
    selected: bool
    color: str
    labels: tuple[str, ...]


class ExplorationGraph(ScrollableContainer):
    """Interactive scrollable DAG widget with arrow-key spatial navigation and mouse selection.

    Mounted inside `WorkProgressApp`. Renders visible explorations left-to-right by topological
    depth (`#0` on the left, descendants to the right), animates a clockwise border comet and
    Braille spinner on actively working nodes while the session is live, and posts `Selected` /
    `Inspect` messages up to `WorkProgressApp`.
    """

    class Inspect(Message):
        """Posted on `Enter` to move keyboard focus into `ProgressDetails` tabs."""

    class Selected(Message):
        """Posted when the operator selects `item` via arrow keys or mouse click."""

        def __init__(self, item: ExplorationItem) -> None:
            """Bind the newly selected `ExplorationItem`."""
            super().__init__()
            self.item = item

    DEFAULT_CSS = """
    ExplorationGraph { height: 1fr; }
    ExplorationGraph > Static { width: auto; height: auto; }
    """

    BINDINGS = [
        (key, f"move_node('{key}')", "") for key in ("left", "right", "up", "down")
    ] + [("enter", "inspect", "View details")]

    def __init__(self) -> None:
        """Initialize empty canvas buffers and paused active-node animation state."""
        super().__init__()
        self.selected: str | None = None
        self.node_regions: dict[Region, ExplorationItem] = {}
        self.canvas_width = 0
        self.canvas_height = 0
        self.edge_cells: dict[tuple[int, int], tuple[int, str | None]] = {}
        self.edge_arrows: dict[tuple[int, int], str] = {}
        self.node_boxes: dict[tuple[int, int], Text] = {}
        self.active_nodes: list[ActiveNodeBox] = []
        self.anim_tick = 0
        self.anim_timer: Timer | None = None

    def compose(self):
        """Mount the single `Static` surface that displays the rendered `rich.text.Text` canvas."""
        yield Static()

    def on_mount(self) -> None:
        """Create the paused animation timer resumed only while active nodes are visible."""
        self.anim_timer = self.set_interval(
            ANIMATION_INTERVAL_SECONDS, self.advance_animation, pause=True
        )
        self.sync_animation_timer()

    def show_items(
        self,
        items: list[ExplorationItem],
        selected: str | None = None,
        hidden=frozenset(),
    ) -> None:
        """Compute DAG layout, rasterize Braille lineage edges, and draw node cards into `Static`.

        Called by `WorkProgressApp.redraw()`. Caches edge cells and static boxes so animation ticks
        rebuild only the active working cards (`self.active_nodes`) without recomputing DAG layout.

        Rendering & animation pipeline:
            compute `measurement_labels` per item --> `layout(items, hidden, measurement_labels)`
                --> assign vertical entry `ports` on each target card sorted by source `y`
                --> rasterize edges via `draw_edge()` (2x4 Braille subpixels) + `▶` arrowheads
                --> build Unicode node boxes (`╔═╗` for `selected`, `╭─╮` for others) & `node_regions`
                    +-- live working item --> `build_node_box(..., anim_tick)` & record `ActiveNodeBox`
                    +-- static / stopped  --> `build_node_box(..., anim_tick=None)`
                --> `sync_animation_timer()` (resume if active nodes exist, else pause)
                --> `render_canvas()` scans `(x, y)` grid row-by-row into `Static`
        """
        by_id = {item.exploration_id: item for item in items}
        statuses = {key: self.app.display_status(item) for key, item in by_id.items()}
        styles = {key: STATUS_STYLES[status] for key, status in statuses.items()}
        self.selected = selected
        measurement_labels = {key: self.measurement_labels(item) for key, item in by_id.items()}
        positions, edges, heights = layout(items, hidden, measurement_labels)

        # Assign distinct arrival rows along each child box's left border ordered by source `y`
        # to minimize edge crossings right before the `▶` arrowhead.
        incoming = defaultdict(list)
        for source, target in edges:
            if isinstance(target, str):
                incoming[target].append(source)
        ports = {}
        for target, sources in incoming.items():
            sources.sort(key=lambda source: positions[source][1])
            for row, source in enumerate(sources, start=1):
                ports[source, target] = positions[target][1] + row

        self.edge_cells = {}
        self.edge_arrows = {}
        self.node_boxes = {}
        self.active_nodes = []
        self.node_regions = {}
        for source, target in edges:
            destination = target[1] if isinstance(target, tuple) else target
            color = styles[destination][1] if destination in styles else "default"
            x, y = positions[source]
            target_x, target_y = positions[target]
            start = x + (BOX_WIDTH if isinstance(source, str) else BOX_WIDTH // 2)
            end = target_x - 1 if isinstance(target, str) else target_x + BOX_WIDTH // 2
            if isinstance(target, str):
                target_y = ports[source, target]
                self.edge_arrows[end, target_y] = color
                draw_edge(self.edge_cells, (start, y + 1), (end - 1, target_y), color)
            else:
                draw_edge(self.edge_cells, (start, y + 1), (end, target_y + 1), color)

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
            is_selected = key == selected
            working = (
                live
                and item is not None
                and not item.branch_stop_reason
                and statuses.get(key) in ACTIVE_STATUSES
            )
            if working:
                self.active_nodes.append(
                    ActiveNodeBox(x, y, height, is_selected, color, tuple(labels))
                )
            lines = build_node_box(
                labels, height, is_selected, color, self.anim_tick if working else None
            )
            for offset, line in enumerate(lines):
                self.node_boxes[x, y + offset] = line

        self.canvas_width = max((x + BOX_WIDTH for x, _ in positions.values()), default=0)
        self.canvas_height = max((y + heights.get(key, 4) for key, (_, y) in positions.items()), default=0)
        self.sync_animation_timer()
        self.render_canvas()

    def sync_animation_timer(self) -> None:
        """Run the periodic animation timer only while at least one visible node is actively working."""
        if self.anim_timer is None:
            return
        if self.active_nodes and self.display:
            self.anim_timer.resume()
        else:
            self.anim_timer.pause()

    def advance_animation(self) -> None:
        """Advance the border comet and Braille spinner on active nodes without recomputing layout."""
        if not self.active_nodes or not self.display:
            if self.anim_timer is not None:
                self.anim_timer.pause()
            return
        if not self.is_mounted or not self.is_on_screen:
            return
        if not self.app.show_live_progress:
            for node in self.active_nodes:
                lines = build_node_box(
                    node.labels, node.height, node.selected, node.color, anim_tick=None
                )
                for offset, line in enumerate(lines):
                    self.node_boxes[node.x, node.y + offset] = line
            self.active_nodes.clear()
            self.sync_animation_timer()
            self.render_canvas()
            return
        self.anim_tick += 1
        for node in self.active_nodes:
            lines = build_node_box(
                node.labels, node.height, node.selected, node.color, self.anim_tick
            )
            for offset, line in enumerate(lines):
                self.node_boxes[node.x, node.y + offset] = line
        self.render_canvas()

    def render_canvas(self) -> None:
        """Scan the cached `(x, y)` box and Braille edge buffers row-by-row into `Static`."""
        drawing = Text(no_wrap=True)
        for y in range(self.canvas_height):
            if y:
                drawing.append("\n")
            x = 0
            while x < self.canvas_width:
                if (x, y) in self.node_boxes:
                    drawing.append_text(self.node_boxes[x, y])
                    x += BOX_WIDTH
                else:
                    dots, color = self.edge_cells.get((x, y), (0, None))
                    glyph = "▶" if (x, y) in self.edge_arrows else chr(0x2800 + dots) if dots else " "
                    drawing.append(glyph, style=self.edge_arrows.get((x, y), color))
                    x += 1
        self.query_one(Static).update(drawing)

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
        """Select and scroll to the nearest node card in `direction` (`left`/`right`/`up`/`down`)."""
        if not self.node_regions:
            return
        current = next(
            (
                region
                for region, item in self.node_regions.items()
                if item.exploration_id == self.selected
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

    def action_inspect(self) -> None:
        """Post `Inspect` so `WorkProgressApp` focuses the selected node's detail tabs."""
        self.post_message(self.Inspect())

    def on_click(self, event: events.Click) -> None:
        """Select the node box containing the clicked canvas cell."""
        point = event.screen_offset - self.query_one(Static).region.offset
        for region, item in self.node_regions.items():
            if region.contains_point(point):
                self.post_message(self.Selected(item))
                return


# -----------------------------------------------------------------------------
# Node card rendering, border-comet animation, topological layout, and edges
# -----------------------------------------------------------------------------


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
    if distance <= 3:
        return heavy_glyph, tail_style
    if distance == 4:
        return base_glyph, tail_style
    return base_glyph, base_style


def build_node_box(
    labels: Sequence[str],
    height: int,
    selected: bool,
    color: str,
    anim_tick: int | None = None,
) -> list[Text]:
    """Build all `height` rows of one node card, optionally animating its border and status row.

    Called by `ExplorationGraph.show_items()` and `ExplorationGraph.advance_animation()`. When
    `anim_tick` is provided, sweeps two symmetric clockwise comets (`━`/`┃` + highlight on
    unselected `╭─╮` cards, highlight on selected `╔═╗` cards) around the perimeter and prefixes
    `labels[1]` with the current Braille spinner frame.
    """
    top_left, top_right, bottom_left, bottom_right, horizontal, vertical = (
        "╔╗╚╝═║" if selected else "╭╮╰╯─│"
    )
    padded_labels = list(labels) + [""] * (height - 2 - len(labels))
    if anim_tick is None:
        lines = [Text(top_left + horizontal * (BOX_WIDTH - 2) + top_right, style=color)]
        for label in padded_labels:
            lines.append(
                Text.assemble((vertical, color), center_box_text(label), (vertical, color))
            )
        lines.append(
            Text(bottom_left + horizontal * (BOX_WIDTH - 2) + bottom_right, style=color)
        )
        return lines

    half = BOX_WIDTH + height - 2
    head = (anim_tick * 2) % half
    head_style, tail_style = active_comet_styles(color)
    heavy_h = horizontal if selected else "━"
    heavy_v = vertical if selected else "┃"
    spinner = SPINNER_FRAMES[anim_tick % len(SPINNER_FRAMES)]
    status_style = "bold" if color == "default" else f"bold {color}"

    top = Text()
    for col in range(BOX_WIDTH):
        base_glyph = top_left if col == 0 else top_right if col == BOX_WIDTH - 1 else horizontal
        heavy_glyph = base_glyph if col in (0, BOX_WIDTH - 1) else heavy_h
        glyph, style = comet_border_cell(
            col, half, head, base_glyph, heavy_glyph, head_style, tail_style, color
        )
        top.append(glyph, style=style)
    lines = [top]

    perimeter = 2 * half
    for row_index, label in enumerate(padded_labels):
        offset = row_index + 1
        left_glyph, left_style = comet_border_cell(
            perimeter - offset, half, head, vertical, heavy_v, head_style, tail_style, color
        )
        right_glyph, right_style = comet_border_cell(
            BOX_WIDTH - 1 + offset,
            half,
            head,
            vertical,
            heavy_v,
            head_style,
            tail_style,
            color,
        )
        content = (
            center_box_text(f"{spinner} {label}", status_style)
            if row_index == 1
            else center_box_text(label)
        )
        lines.append(
            Text.assemble((left_glyph, left_style), content, (right_glyph, right_style))
        )

    bottom = Text()
    for col in range(BOX_WIDTH):
        perimeter_index = 2 * BOX_WIDTH + height - 3 - col
        base_glyph = (
            bottom_left if col == 0 else bottom_right if col == BOX_WIDTH - 1 else horizontal
        )
        heavy_glyph = base_glyph if col in (0, BOX_WIDTH - 1) else heavy_h
        glyph, style = comet_border_cell(
            perimeter_index, half, head, base_glyph, heavy_glyph, head_style, tail_style, color
        )
        bottom.append(glyph, style=style)
    lines.append(bottom)
    return lines


def layout(items, hidden, measurement_labels):
    """Compute `(positions, edges, heights)` placing each generation in its own vertical column.

    Called by `ExplorationGraph.show_items()`. Collapses `hidden` intermediate nodes while
    preserving transitive ancestor links, inserts `(parent, child, depth)` pass-through waypoints
    for edges spanning multiple columns so lines route around intermediate boxes, and centers each
    column vertically within the tallest column's height.
    """
    parents = {
        item.exploration_id: list(dict.fromkeys(item.parent_exploration_ids))
        for item in items
    }
    if hidden:
        # Splice out filtered-out nodes so visible descendants remain connected to visible ancestors.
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

    # Insert synthetic waypoint slots across skipped columns so multi-hop edges never slice boxes.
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


def draw_edge(cells, start, end, color) -> None:
    """Rasterize line segment `start -> end` into `cells` using 2x4 Unicode Braille bitmasks.

    Each terminal character cell `(cx, cy)` encodes 2 horizontal by 4 vertical subpixels added to
    `U+2800`:
        left column  (x % 2 == 0): rows 0..3 -> bits (  1,   2,   4,  64)
        right column (x % 2 == 1): rows 0..3 -> bits (  8,  16,  32, 128)
    """
    x0, y0 = start
    x1, y1 = end
    dx, dy = (x1 - x0) * 2, (y1 - y0) * 4
    steps = max(abs(dx), abs(dy), 1)
    bits = ((1, 2, 4, 64), (8, 16, 32, 128))
    for step in range(steps + 1):
        x = x0 * 2 + round(dx * step / steps)
        y = y0 * 4 + 1 + round(dy * step / steps)
        point = x // 2, y // 4
        dots = cells.get(point, (0, color))[0]
        cells[point] = dots | bits[x % 2][y % 4], color
