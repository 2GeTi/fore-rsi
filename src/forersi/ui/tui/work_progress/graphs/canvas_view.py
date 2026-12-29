# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared 2D virtualized Strip-cached canvas, pan/scroll view, and O(1) pre-baked comet cards.

Provides the single-owner 2D terminal canvas substrate shared by `ExplorationGraph` and
`AgentTeamGraph`:
- `CanvasPanScrollView`: macOS horizontal wheel acceleration, modifier-assisted horizontal scroll,
  and click-and-drag 2D viewport panning with focus-release safety.
- `VirtualizedCardCanvas`: line-virtualized `ScrollView` (`render_line` with cached per-row
  `Strip`s) plus a viewport-culled 14.3 FPS animation timer that updates only visible active cards
  and pauses automatically when hidden, dormant, or viewed over a remote `--ssh` PTY.
- `BakedCometBox` & `bake_comet_box`: pre-baked static and animated border-comet/spinner card
  frames for O(1) per-tick card painting without runtime cell-width recomputation.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Protocol, cast

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.binding import BindingType
from textual.geometry import Region, Size
from textual.scroll_view import ScrollView
from textual.strip import Strip
from textual.timer import Timer

from forersi.ui.tui.work_progress.graphs.canvas_geometry import (
    ARROWHEAD,
    BOX_LINE_GLYPHS,
    BRIDGE_CROSS_GLYPH,
    LINE_DOWN,
    LINE_LEFT,
    LINE_RIGHT,
    LINE_UP,
    NARROW_VIEWPORT_THRESHOLD,
    iter_display_clusters,
    node_midpoint,
)
from forersi.ui.tui.work_progress.i18n import COLOR_BLUE

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.app import WorkProgressApp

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
    "NARROW_VIEWPORT_THRESHOLD",
    "SPINNER_FRAMES",
    "AnimatedCanvasCard",
    "BakedCometBox",
    "CanvasPanScrollView",
    "CanvasSurfaceProxy",
    "HasCanvasRows",
    "VirtualizedCardCanvas",
    "active_comet_styles",
    "bake_comet_box",
    "coalesce_styled_cells",
    "comet_border_cell",
    "compose_box_and_wire_row",
    "format_left_right_card_line",
    "node_midpoint",
    "padded_card_line",
    "truncate_cells",
]

SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
ANIMATION_INTERVAL_SECONDS = 0.07
HORIZONTAL_WHEEL_CELLS = 6


class HasCanvasRows(Protocol):
    """Canvas widget exposing pre-built `canvas_rows` for headless snapshot rendering."""

    canvas_rows: list[Text]


class AnimatedCanvasCard(Protocol):
    """Positioned canvas card supporting viewport-culled O(1) comet/spinner ticks."""

    x: int
    y: int
    height: int
    working: bool
    painted_tick: int | None


class CanvasSurfaceProxy:
    """Return the joined `Text` canvas for headless assertions."""

    def __init__(self, owner: HasCanvasRows) -> None:
        """Bind `owner` so `.render()` exposes its current `canvas_rows` as a single `Text`."""
        self.owner = owner

    def render(self) -> Text:
        """Join `owner.canvas_rows` with newlines without soft-wrapping."""
        rows = self.owner.canvas_rows
        return Text("\n", no_wrap=True).join(rows) if rows else Text(no_wrap=True)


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


class VirtualizedCardCanvas[CardT: AnimatedCanvasCard](CanvasPanScrollView):
    """Line-virtualized `Strip`-cached card canvas with viewport-culled 14.3 FPS comet animation.

    Shared base for `ExplorationGraph` and `AgentTeamGraph`. Subclasses implement `paint_card` and
    `build_canvas_row` while inheriting O(visible_rows) `Strip` rendering, scroll-reveal tick
    synchronization, and automatic timer pause when dormant or attached via `--ssh` PTY.
    """

    def __init__(self) -> None:
        """Initialize virtualized canvas dimensions, row Strip cache, and paused animation state."""
        super().__init__()
        self.canvas_surface = CanvasSurfaceProxy(self)
        self.canvas_width = 0
        self.canvas_height = 0
        self.cards: list[CardT] = []
        self.active_nodes: list[CardT] = []
        self.canvas_rows: list[Text] = []
        self.row_strips: list[Strip | None] = []
        self.anim_tick = 0
        self.anim_timer: Timer | None = None

    def on_mount(self) -> None:
        """Create the paused animation timer resumed only while active cards are viewed locally."""
        super().on_mount()
        self.anim_timer = self.set_interval(
            ANIMATION_INTERVAL_SECONDS, self.advance_animation, pause=True
        )
        self.sync_animation_timer()

    @abstractmethod
    def paint_card(self, card: CardT) -> None:
        """Write `card`'s O(1) pre-baked lines for `self.anim_tick` into the canvas box map."""

    @abstractmethod
    def build_canvas_row(self, y: int) -> Text:
        """Compose horizontal canvas row `y` across headers, cards, and routed connector wires."""

    def invalidate_canvas_rows(self, start_y: int, end_y: int) -> None:
        """Rebuild `canvas_rows` and evict cached `Strip`s across `[start_y, end_y)`."""
        lo = max(0, start_y)
        hi = min(len(self.canvas_rows), end_y)
        for row_y in range(lo, hi):
            self.canvas_rows[row_y] = self.build_canvas_row(row_y)
            if row_y < len(self.row_strips):
                self.row_strips[row_y] = None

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
                    self.invalidate_canvas_rows(card.y, card.y + card.height)
        super().watch_scroll_y(old_value, new_value)

    def advance_animation(self) -> None:
        """Advance pre-baked comets and spinners ONLY on cards overlapping the visible viewport."""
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
                self.paint_card(card)
                self.invalidate_canvas_rows(card.y, card.y + card.height)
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
            self.invalidate_canvas_rows(r0, r1)
            if dirty_min is None or r0 < dirty_min:
                dirty_min = r0
            dirty_max = max(dirty_max, r1)
        if dirty_min is not None and dirty_max > dirty_min:
            v_pad = self.vertical_pad_offset()
            screen_y = dirty_min + v_pad - int(self.scroll_offset.y)
            self.refresh(Region(0, max(0, screen_y), self.size.width, dirty_max - dirty_min))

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
            segments = list(self.canvas_rows[doc_y].render(self.app.console, end=""))
            strip = Strip(segments).adjust_cell_length(self.canvas_width, self.rich_style)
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


def truncate_cells(text: str, max_cells: int, *, strip_trailing: str = "") -> str:
    """Truncate `text` to at most `max_cells` terminal cells with `…`, never injecting spaces."""
    if max_cells <= 0 or not text:
        return ""
    if cell_len(text) <= max_cells:
        return text
    budget = max_cells - 1
    if budget <= 0:
        return "…"
    kept: list[str] = []
    used = 0
    for cluster in iter_display_clusters(text):
        cluster_w = cell_len(cluster)
        if used + cluster_w > budget:
            break
        kept.append(cluster)
        used += cluster_w
    stem = "".join(kept)
    if strip_trailing:
        stem = stem.rstrip(strip_trailing)
    return f"{stem}…"


def padded_card_line(content: Text, width: int) -> Text:
    """Truncate or right-pad `content` to `width - 4` inner cells with 1-space inner margins."""
    inner_w = max(4, width - 4)
    fitted = content.copy()
    fitted.no_wrap = True
    fitted.truncate(inner_w, overflow="ellipsis", pad=True)
    return Text.assemble(" ", fitted, " ")


def format_left_right_card_line(*, left: Text, right: Text, width: int) -> Text:
    """Pair `left` and right-aligned `right` inside `width - 4` inner cells."""
    inner_w = max(8, width - 4)
    if not right.plain:
        return padded_card_line(left, width)
    l_copy = left.copy()
    r_copy = right.copy()
    if l_copy.cell_len + r_copy.cell_len + 1 > inner_w:
        max_right = max(4, inner_w - min(l_copy.cell_len, max(8, inner_w // 2)) - 1)
        if r_copy.cell_len > max_right:
            r_copy.truncate(max_right, overflow="ellipsis")
        max_left = max(6, inner_w - r_copy.cell_len - 1)
        if l_copy.cell_len > max_left:
            l_copy.truncate(max_left, overflow="ellipsis")
    gap = max(1, inner_w - l_copy.cell_len - r_copy.cell_len)
    return padded_card_line(Text.assemble(l_copy, " " * gap, r_copy), width)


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

    inner_top_w = max(0, width - 2)
    left_label = f"{horiz} {header_left} " if header_left else ""
    right_label = f" {header_right} {horiz}" if header_right else ""
    left_text = Text(left_label, no_wrap=True)
    right_text = Text(right_label, no_wrap=True)
    if left_text.cell_len + right_text.cell_len > inner_top_w:
        if right_text.plain:
            right_budget = (
                max(0, inner_top_w - left_text.cell_len - 1)
                if left_text.plain
                else inner_top_w
            )
            if right_budget >= 4:
                header_right = truncate_cells(
                    header_right,
                    right_budget - 3,
                    strip_trailing="-_./ ",
                )
                right_text = (
                    Text(f" {header_right} {horiz}", no_wrap=True)
                    if header_right
                    else Text("", no_wrap=True)
                )
            else:
                header_right = ""
                right_text = Text("", no_wrap=True)
        if left_text.plain and left_text.cell_len + right_text.cell_len > inner_top_w:
            left_budget = max(0, inner_top_w - right_text.cell_len)
            if left_budget >= 4:
                header_left = truncate_cells(
                    header_left,
                    left_budget - 3,
                    strip_trailing="-_./ ",
                )
                left_text = (
                    Text(f"{horiz} {header_left} ", no_wrap=True)
                    if header_left
                    else Text("", no_wrap=True)
                )
            else:
                header_left = ""
                left_text = Text("", no_wrap=True)
    fill_len = max(0, inner_top_w - left_text.cell_len - right_text.cell_len)

    def render_top_row(rail_cells: Sequence[tuple[str, str]] | None) -> Text:
        row = Text(no_wrap=True)
        col = 0
        c0 = rail_cells[col] if rail_cells is not None else (tl, border_style)
        row.append(c0[0], style=c0[1])
        col += 1
        if left_text.plain:
            row.append(horiz, style=(rail_cells[col][1] if rail_cells else border_style))
            col += 1
            l_lbl = f" {header_left} "
            lbl_style = (
                "dim"
                if muted and not selected
                else ("bold" if color == "default" else f"bold {color}")
            )
            row.append(l_lbl, style=lbl_style)
            col += cell_len(l_lbl)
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
            # An explicit `header_right_style` (owner badge `dim`, 50% mini-card metric delta color)
            # is semantic and survives `muted`; only the unstyled fallback quiets with the frame.
            r_style = header_right_style or (
                "dim"
                if muted and not selected
                else (f"bold {color}" if color != "default" else "bold")
            )
            row.append(r_lbl, style=r_style)
            col += cell_len(r_lbl)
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


def compose_box_and_wire_row(
    canvas_width: int,
    y: int,
    box_map: Mapping[tuple[int, int], tuple[int, Text]],
    resolve_cell: Callable[[int, int], tuple[str, str | None]],
) -> Text:
    """Compose horizontal canvas row `y`, splicing card slices and coalescing wire/space runs."""
    row = Text(no_wrap=True)
    run_chars: list[str] = []
    run_style: str | None = None
    x = 0
    while x < canvas_width:
        box_entry = box_map.get((x, y))
        if box_entry is not None:
            if run_chars:
                row.append("".join(run_chars), style=run_style)
                run_chars.clear()
                run_style = None
            box_width, box_line = box_entry
            row.append_text(box_line)
            x += box_width
            continue
        char, style = resolve_cell(x, y)
        if style != run_style and run_chars:
            row.append("".join(run_chars), style=run_style)
            run_chars.clear()
        run_style = style
        run_chars.append(char)
        x += 1
    if run_chars:
        row.append("".join(run_chars), style=run_style)
    return row
