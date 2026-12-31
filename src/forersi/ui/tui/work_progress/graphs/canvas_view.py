# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared 2D Strip-cached canvas, unified `WireGrid` router, and pre-baked box frames."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Protocol, cast

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.binding import BindingType
from textual.geometry import Region, Size
from textual.scroll_view import ScrollView
from textual.strip import Strip
from textual.timer import Timer

from forersi.ui.tui.work_progress.i18n import COLOR_BLUE, COLOR_SKY

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.app import WorkProgressApp

__all__ = [
    "ANIMATION_INTERVAL_SECONDS",
    "ARROWHEAD",
    "ARROWHEAD_DOWN",
    "ARROWHEAD_LEFT",
    "BOX_LINE_GLYPHS",
    "BRIDGE_CROSS_GLYPH",
    "HORIZONTAL_WHEEL_CELLS",
    "LINE_DOWN",
    "LINE_LEFT",
    "LINE_RIGHT",
    "LINE_UP",
    "SPINNER_FRAMES",
    "AnimatedCanvasCard",
    "BakedCometBox",
    "CanvasPanScrollView",
    "CanvasSurfaceProxy",
    "HasCanvasRows",
    "VirtualizedCardCanvas",
    "WireGrid",
    "active_comet_styles",
    "bake_comet_box",
    "coalesce_styled_cells",
    "comet_border_cell",
    "compose_box_and_wire_row",
    "format_left_right_card_line",
    "format_ruled_banner",
    "node_midpoint",
    "padded_card_line",
    "wrap_framed_box",
]

ARROWHEAD = "►"
ARROWHEAD_LEFT = "◄"
ARROWHEAD_DOWN = "▼"
BRIDGE_CROSS_GLYPH = "╪"
SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
ANIMATION_INTERVAL_SECONDS = 0.07
HORIZONTAL_WHEEL_CELLS = 6
LINE_LEFT = 1
LINE_RIGHT = 2
LINE_UP = 4
LINE_DOWN = 8
_DIRS = (LINE_LEFT, LINE_RIGHT, LINE_UP, LINE_DOWN)
BOX_LINE_GLYPHS = {
    1: "─",
    2: "─",
    3: "─",
    4: "│",
    8: "│",
    12: "│",
    10: "╭",
    6: "╰",
    9: "╮",
    5: "╯",
    14: "├",
    13: "┤",
    11: "┬",
    7: "┴",
    15: "┼",
}

type _Cell = tuple[int, int]
type _Pairs = set[tuple[str, str]] | None


class HasCanvasRows(Protocol):
    canvas_rows: list[Text]


class AnimatedCanvasCard(Protocol):
    x: int
    y: int
    height: int
    working: bool
    painted_tick: int | None


class CanvasSurfaceProxy:
    def __init__(self, owner: HasCanvasRows) -> None:
        self.owner = owner

    def render(self) -> Text:
        rows = self.owner.canvas_rows
        return Text("\n", no_wrap=True).join(rows) if rows else Text(no_wrap=True)


@dataclass(slots=True)
class WireGrid:
    """2D orthogonal bitmask wire rasterizer for DAG, team bus, gutter, and serpentine wires."""

    bits: dict[_Cell, int] = field(default_factory=dict)
    junctions: set[_Cell] = field(default_factory=set)
    bridges: dict[_Cell, str] = field(default_factory=dict)
    arrows: dict[_Cell, str] = field(default_factory=dict)
    labels: dict[_Cell, tuple[str, str]] = field(default_factory=dict)
    cell_pairs: dict[_Cell, set[tuple[str, str]]] = field(default_factory=dict)
    bit_pairs: dict[tuple[int, int, int], set[tuple[str, str]]] = field(default_factory=dict)
    node_rows: dict[str, set[int]] = field(default_factory=dict)

    def clear(self) -> None:
        for attr in (
            "bits",
            "junctions",
            "bridges",
            "arrows",
            "labels",
            "cell_pairs",
            "bit_pairs",
            "node_rows",
        ):
            getattr(self, attr).clear()

    def record_pairs(self, cell: _Cell, pairs: _Pairs = None, mask: int = 0) -> None:
        if not pairs:
            return
        cx, cy = cell
        self.cell_pairs.setdefault(cell, set()).update(pairs)
        for p, c in pairs:
            self.node_rows.setdefault(p, set()).add(cy)
            self.node_rows.setdefault(c, set()).add(cy)
        for bit in _DIRS:
            if mask & bit:
                self.bit_pairs.setdefault((cx, cy, bit), set()).update(pairs)

    def add_bits(
        self, cell: _Cell, mask: int, *, junction: bool = False, pairs: _Pairs = None
    ) -> None:
        self.bits[cell] = self.bits.get(cell, 0) | mask
        if junction:
            self.junctions.add(cell)
        self.record_pairs(cell, pairs, mask)

    def stamp_arrow(self, cell: _Cell, glyph: str = ARROWHEAD, pairs: _Pairs = None) -> None:
        self.arrows[cell] = glyph
        self.record_pairs(cell, pairs)

    def connect_segment(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        *,
        pairs: _Pairs = None,
        mark_endpoints: bool = True,
    ) -> None:
        if (x0 == x1) == (y0 == y1):
            return
        horiz = y0 == y1
        lo, hi = sorted((x0, x1) if horiz else (y0, y1))
        b_lo, b_hi = (LINE_RIGHT, LINE_LEFT) if horiz else (LINE_DOWN, LINE_UP)
        pt = (lambda v: (v, y0)) if horiz else (lambda v: (x0, v))
        self.add_bits(pt(lo), b_lo, junction=mark_endpoints, pairs=pairs)
        self.add_bits(pt(hi), b_hi, junction=mark_endpoints, pairs=pairs)
        for v in range(lo + 1, hi):
            self.add_bits(pt(v), b_lo | b_hi, pairs=pairs)

    def route_edge(self, start: _Cell, end: _Cell, mid_x: int, pairs: _Pairs = None) -> None:
        (x0, y0), (x1, y1) = start, end
        if x1 < x0:
            return
        if y0 == y1:
            for x in range(x0, x1 + 1):
                self.add_bits((x, y0), LINE_LEFT | LINE_RIGHT, pairs=pairs)
            return
        px = max(x0, min(x1, mid_x))
        self.add_bits((x0, y0), LINE_LEFT, pairs=pairs)
        self.connect_segment(x0, y0, px, y0, pairs=pairs, mark_endpoints=False)
        self.connect_segment(px, y0, px, y1, pairs=pairs, mark_endpoints=True)
        self.connect_segment(px, y1, x1, y1, pairs=pairs, mark_endpoints=False)
        self.add_bits((x1, y1), LINE_RIGHT, pairs=pairs)

    def stamp_skip_bridge(
        self, x0: int, y: int, parent_id: str, width: int, pairs: _Pairs = None, rail: str = "┄"
    ) -> None:
        raw, cap = f"#{parent_id}", max(2, width - 6)
        tag = f" {raw[: cap - 1] + '…' if len(raw) > cap else raw} "
        lp = max(0, (width - len(tag)) // 2)
        for off, ch in enumerate(rail * lp + tag + rail * max(0, width - len(tag) - lp)):
            self.bridges[x0 + off, y] = ch
            self.record_pairs((x0 + off, y), pairs)

    def route_serpentine_wrap(
        self,
        *,
        right_x: int,
        from_y: int,
        gap_y: int,
        to_y: int,
        turn_right_x: int,
        turn_left_x: int,
        arrow_x: int,
        pairs: _Pairs = None,
    ) -> None:
        self.add_bits((right_x, from_y), LINE_LEFT | LINE_RIGHT, pairs=pairs)
        self.add_bits((turn_right_x, from_y), LINE_LEFT, junction=True, pairs=pairs)
        self.connect_segment(turn_right_x, from_y, turn_right_x, gap_y, pairs=pairs)
        self.connect_segment(turn_left_x, gap_y, turn_right_x, gap_y, pairs=pairs)
        self.connect_segment(turn_left_x, gap_y, turn_left_x, to_y, pairs=pairs)
        self.add_bits((turn_left_x, to_y), LINE_RIGHT, junction=True, pairs=pairs)
        for wx in range(turn_left_x + 1, arrow_x):
            self.add_bits((wx, to_y), LINE_LEFT | LINE_RIGHT, pairs=pairs)
        self.stamp_arrow((arrow_x, to_y), ARROWHEAD, pairs)

    def stamp_label(
        self,
        cx: int,
        y: int,
        label: str,
        *,
        min_x: int,
        max_x: int,
        style: str = f"bold {COLOR_SKY}",
    ) -> None:
        clean = label.strip()
        if clean and len(clean) <= max_x - min_x + 1:
            sx = max(min_x, min(max_x - len(clean) + 1, cx - len(clean) // 2))
            for off, ch in enumerate(clean):
                self.labels[sx + off, y] = (ch, style)

    def resolve_cell(
        self,
        x: int,
        y: int,
        *,
        selected_id: str | None = None,
        base_style: str = "dim",
        arrow_style: str | None = None,
        incoming_style: str = f"bold {COLOR_BLUE}",
        outgoing_style: str = COLOR_SKY,
    ) -> tuple[str, str | None]:
        cell = (x, y)
        if (lbl := self.labels.get(cell)) is not None:
            return lbl

        def _pst(default: str) -> str:
            if selected_id and (ps := self.cell_pairs.get(cell)):
                if any(c == selected_id for _, c in ps):
                    return incoming_style
                if any(p == selected_id for p, _ in ps):
                    return outgoing_style
            return default

        if (ag := self.arrows.get(cell)) is not None:
            return ag, _pst(base_style if arrow_style is None else arrow_style)
        if (ch := self.bridges.get(cell)) is not None:
            return ch, _pst(base_style)
        if not (mask := self.bits.get(cell, 0)):
            return " ", None
        if selected_id:
            in_m = out_m = 0
            for bit in _DIRS:
                if bp := self.bit_pairs.get((x, y, bit)):
                    if any(c == selected_id for _, c in bp):
                        in_m |= bit
                    if any(p == selected_id for p, _ in bp):
                        out_m |= bit
            if in_m:
                return BOX_LINE_GLYPHS.get(in_m, "─"), incoming_style
            if out_m:
                return BOX_LINE_GLYPHS.get(out_m, "─"), outgoing_style
        if (mask & 3) and (mask & 12) and cell not in self.junctions:
            return BRIDGE_CROSS_GLYPH, base_style
        return BOX_LINE_GLYPHS.get(mask, " "), base_style


class CanvasPanScrollView(ScrollView):
    """2D scrollable graph canvas with trackpad horizontal scroll and grab-to-pan."""

    ALLOW_SELECT = False
    BINDINGS: ClassVar[list[BindingType]] = [
        ("h,left_square_bracket", "pan_horizontal(-16)", ""),
        ("l,right_square_bracket", "pan_horizontal(16)", ""),
        ("H", "pan_horizontal(-40)", ""),
        ("L", "pan_horizontal(40)", ""),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.pan_anchor: _Cell | None = None
        self.pan_scroll_start = (0.0, 0.0)
        self.pan_active = self.pan_suppress_click = False

    @property
    def app(self) -> WorkProgressApp:
        return cast("WorkProgressApp", super().app)

    def viewport_width(self, fallback: int = 120) -> int:
        app_w = getattr(self.app, "size", Size(fallback, 24)).width
        return self.scrollable_content_region.width or self.size.width or max(40, app_w - 6)

    def pan_horizontal_by(self, delta_x: int) -> bool:
        if self.max_scroll_x <= 0:
            return False
        tx = max(0.0, min(float(self.max_scroll_x), self.scroll_x + delta_x))
        if round(tx) == round(self.scroll_x):
            return False
        self.scroll_to(x=tx, animate=False, immediate=True)
        return True

    def action_pan_horizontal(self, delta_x: int) -> None:
        self.pan_horizontal_by(delta_x)

    def cancel_active_pan(self) -> None:
        self.pan_anchor, self.pan_active = None, False
        self.release_mouse()

    def on_blur(self, _e: events.Blur) -> None:
        self.cancel_active_pan()

    def _wheel(self, e: events.MouseEvent, dx: int, *, vert: bool = False) -> None:
        if not self.region.contains(e.screen_x, e.screen_y):
            if self.pan_active or self.pan_anchor is not None:
                self.cancel_active_pan()
                e.prevent_default()
                e.stop()
            return
        flat = self.max_scroll_y <= 0 and self.max_scroll_x > 0
        if not self.allow_horizontal_scroll or (vert and not (e.shift or e.ctrl or e.meta or flat)):
            return
        if self.pan_horizontal_by(dx):
            e.prevent_default()
            e.stop()
        elif vert:
            e.stop()

    def on_mouse_scroll_left(self, e: events.MouseScrollLeft) -> None:
        self._wheel(e, -HORIZONTAL_WHEEL_CELLS)

    def on_mouse_scroll_right(self, e: events.MouseScrollRight) -> None:
        self._wheel(e, HORIZONTAL_WHEEL_CELLS)

    def on_mouse_scroll_up(self, e: events.MouseScrollUp) -> None:
        self._wheel(e, -HORIZONTAL_WHEEL_CELLS, vert=True)

    def on_mouse_scroll_down(self, e: events.MouseScrollDown) -> None:
        self._wheel(e, HORIZONTAL_WHEEL_CELLS, vert=True)

    def on_mouse_down(self, e: events.MouseDown) -> None:
        cr = self.scrollable_content_region
        if e.button == 1 and e.x < cr.width and e.y < cr.height:
            self.pan_anchor, self.pan_scroll_start = (
                (e.screen_x, e.screen_y),
                (self.scroll_x, self.scroll_y),
            )
            self.pan_active = self.pan_suppress_click = False
            self.capture_mouse()

    def on_mouse_move(self, e: events.MouseMove) -> None:
        if self.pan_anchor is None or (e.button == 0 and not self.pan_active):
            return
        dx, dy = e.screen_x - self.pan_anchor[0], e.screen_y - self.pan_anchor[1]
        if not self.pan_active and abs(dx) < 2 and abs(dy) < 1:
            return
        self.pan_active = True
        tx = max(0.0, min(float(self.max_scroll_x), self.pan_scroll_start[0] - dx))
        ty = max(0.0, min(float(self.max_scroll_y), self.pan_scroll_start[1] - dy))
        self.scroll_to(x=tx, y=ty, animate=False, immediate=True)
        e.prevent_default()
        e.stop()

    def on_mouse_up(self, e: events.MouseUp) -> None:
        if self.pan_anchor is not None:
            was_pan = self.pan_active
            self.cancel_active_pan()
            if was_pan:
                self.pan_suppress_click = True
                e.prevent_default()
                e.stop()


class VirtualizedCardCanvas[CardT: AnimatedCanvasCard](CanvasPanScrollView):
    """Line-virtualized `Strip`-cached card canvas with viewport-culled 14.3 FPS comet animation."""

    def __init__(self) -> None:
        super().__init__()
        self.canvas_surface = CanvasSurfaceProxy(self)
        self.canvas_width = self.canvas_height = self.anim_tick = 0
        self.cards: list[CardT] = []
        self.active_nodes: list[CardT] = []
        self.canvas_rows: list[Text] = []
        self.row_strips: list[Strip | None] = []
        self.anim_timer: Timer | None = None

    def on_mount(self) -> None:
        super().on_mount()
        self.anim_timer = self.set_interval(
            ANIMATION_INTERVAL_SECONDS, self.advance_animation, pause=True
        )
        self.sync_animation_timer()

    @abstractmethod
    def paint_card(self, card: CardT) -> None: ...

    @abstractmethod
    def build_canvas_row(self, y: int) -> Text: ...

    def click_doc_point(self, e: events.Click) -> _Cell:
        return e.x + int(self.scroll_offset.x), e.y + int(
            self.scroll_offset.y
        ) - self.vertical_pad_offset()

    def invalidate_canvas_rows(self, y0: int, y1: int) -> None:
        for ry in range(max(0, y0), min(len(self.canvas_rows), y1)):
            self.canvas_rows[ry] = self.build_canvas_row(ry)
            if ry < len(self.row_strips):
                self.row_strips[ry] = None

    def _can_anim(self) -> bool:
        return bool(
            self.active_nodes
            and self.display
            and getattr(self.app, "viewer_active", True)
            and not getattr(self.app, "ssh_pty_viewer_active", False)
        )

    def sync_animation_timer(self) -> None:
        if self.anim_timer is not None:
            self.anim_timer.resume() if self._can_anim() else self.anim_timer.pause()

    def vertical_pad_offset(self) -> int:
        vh = self.scrollable_content_region.height
        return (vh - self.canvas_height) // 2 if vh > self.canvas_height > 0 else 0

    def visible_doc_range(self) -> _Cell:
        vh = max(1, self.scrollable_content_region.height or self.size.height)
        top = max(0, int(self.scroll_offset.y) - self.vertical_pad_offset())
        return top, min(self.canvas_height, top + vh + 1)

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        if self.active_nodes and round(old_value) != round(new_value):
            top, bot = self.visible_doc_range()
            for c in self.active_nodes:
                if (
                    c.working
                    and c.painted_tick != self.anim_tick
                    and c.y + c.height > top
                    and c.y < bot
                ):
                    self.paint_card(c)
                    self.invalidate_canvas_rows(c.y, c.y + c.height)
        super().watch_scroll_y(old_value, new_value)

    def advance_animation(self) -> None:
        if not self._can_anim():
            if self.anim_timer is not None:
                self.anim_timer.pause()
            return
        if not self.is_mounted or not self.is_on_screen:
            return
        if not self.app.show_live_progress:
            for c in self.active_nodes:
                c.working = False
                self.paint_card(c)
                self.invalidate_canvas_rows(c.y, c.y + c.height)
            self.active_nodes.clear()
            self.sync_animation_timer()
            self.refresh()
            return
        self.anim_tick += 1
        top, bot = self.visible_doc_range()
        d0, d1 = bot, -1
        for c in self.active_nodes:
            if c.y + c.height > top and c.y < bot:
                self.paint_card(c)
                r0, r1 = max(top, c.y), min(bot, c.y + c.height)
                self.invalidate_canvas_rows(r0, r1)
                d0, d1 = min(d0, r0), max(d1, r1)
        if d1 > d0:
            sy = d0 + self.vertical_pad_offset() - int(self.scroll_offset.y)
            self.refresh(Region(0, max(0, sy), self.size.width, d1 - d0))

    def render_line(self, y: int) -> Strip:
        vw = self.scrollable_content_region.width
        if vw <= 0 or not self.canvas_rows:
            return Strip.blank(max(0, vw), self.rich_style)
        sx, sy = self.scroll_offset
        dy = sy + y - self.vertical_pad_offset()
        if dy < 0 or dy >= self.canvas_height:
            return Strip.blank(vw, self.rich_style)
        if (strip := self.row_strips[dy]) is None:
            strip = Strip(list(self.canvas_rows[dy].render(self.app.console)), self.canvas_width)
            self.row_strips[dy] = strip
        cropped = strip.crop(sx, sx + vw)
        if cropped.cell_length < vw:
            cropped = cropped.extend_cell_length(vw, self.rich_style)
        return cropped.apply_style(self.rich_style)

    def flush_canvas(self, *, layout_changed: bool) -> None:
        self.row_strips = [None] * len(self.canvas_rows)
        sz = Size(self.canvas_width, self.canvas_height)
        if layout_changed or self.virtual_size != sz:
            self.virtual_size = sz
        self.refresh()


@dataclass(frozen=True, slots=True)
class BakedCometBox:
    width: int
    height: int
    static_rows: tuple[Text, ...] = ()
    half_perimeter: int = 1
    top_frames: tuple[Text, ...] = ()
    bottom_frames: tuple[Text, ...] = ()
    left_sides: tuple[tuple[tuple[str, str], ...], ...] = ()
    right_sides: tuple[tuple[tuple[str, str], ...], ...] = ()
    interior_frames: tuple[tuple[Text, ...], ...] = ()

    def frame(self, tick: int | None) -> tuple[Text, ...]:
        if tick is None or not self.top_frames:
            return self.static_rows
        bi, si = tick % self.half_perimeter, tick % len(self.interior_frames)
        mid = (
            Text.assemble(lc, row, rc)
            for lc, rc, row in zip(
                self.left_sides[bi], self.right_sides[bi], self.interior_frames[si], strict=False
            )
        )
        return (self.top_frames[bi], *mid, self.bottom_frames[bi])


def padded_card_line(content: Text, width: int) -> Text:
    t = content.copy()
    t.no_wrap = True
    t.truncate(max(4, width - 4), overflow="ellipsis", pad=True)
    return Text.assemble(" ", t, " ")


def format_left_right_card_line(*, left: Text, right: Text, width: int) -> Text:
    iw = max(8, width - 4)
    if not right.plain:
        return padded_card_line(left, width)
    lc, rc = left.copy(), right.copy()
    if lc.cell_len + rc.cell_len + 2 > iw:
        if rc.cell_len > (mr := max(4, iw - min(lc.cell_len, max(8, iw // 2)) - 2)):
            rc.truncate(mr, overflow="ellipsis")
        if lc.cell_len > (ml := max(6, iw - rc.cell_len - 2)):
            lc.truncate(ml, overflow="ellipsis")
    return padded_card_line(
        Text.assemble(lc, " " * max(2, iw - lc.cell_len - rc.cell_len), rc), width
    )


def format_ruled_banner(
    title: str,
    *,
    width: int,
    right_tag: str = "",
    lead_glyph: str = "◆",
    accent_style: str = f"bold {COLOR_BLUE}",
    rule_style: str = "dim",
) -> Text:
    row = Text(f"{lead_glyph} " if lead_glyph else "", style=accent_style, no_wrap=True)
    row.append(title, style="bold")
    right = f" {right_tag}" if right_tag else ""
    row.append(" " + "─" * max(2, width - row.cell_len - cell_len(right) - 2), style=rule_style)
    if right:
        row.append(right, style="dim")
    return row


def wrap_framed_box(
    body_rows: Sequence[Text],
    *,
    width: int,
    title: Text | str = "",
    right_rail: Text | str = "",
    border_style: str = "dim",
    glyphs: str = "╭╮╰╯─│",
    pad_body: bool = True,
) -> list[Text]:
    tl, tr, bl, br, hz, vt = glyphs
    iw = max(4, width - 2)
    lt = title.copy() if isinstance(title, Text) else Text(title, style="bold" if title else "")
    rt = right_rail.copy() if isinstance(right_rail, Text) else Text(right_rail, style="dim")
    lt.no_wrap = rt.no_wrap = True
    top = Text(tl, style=border_style, no_wrap=True)
    if lt.plain:
        if lt.cell_len > (ml := max(4, iw - (rt.cell_len + 5 if rt.plain else 4))):
            lt.truncate(ml, overflow="ellipsis")
        top.append(f"{hz} ", style=border_style)
        top.append_text(lt)
        top.append(" ", style=border_style)
    rcap = max(0, iw - (top.cell_len - 1) - 3)
    show_r = bool(rt.plain) and rcap >= 4
    if show_r and rt.cell_len > rcap:
        rt.truncate(rcap, overflow="ellipsis")
    if fill := max(0, iw - (top.cell_len - 1) - ((rt.cell_len + 3) if show_r else 0)):
        top.append(hz * fill, style=border_style)
    if show_r:
        top.append(" ", style=border_style)
        top.append_text(rt)
        top.append(f" {hz}", style=border_style)
    top.append(tr, style=border_style)
    lines = [top]
    for raw in body_rows:
        r = raw.copy()
        r.no_wrap = True
        if pad_body:
            r.truncate(iw, overflow="ellipsis", pad=True)
        lines.append(Text.assemble((vt, border_style), r, (vt, border_style)))
    lines.append(Text(bl + hz * iw + br, style=border_style, no_wrap=True))
    return lines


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
    header_right_style: str | None = None,
) -> BakedCometBox:
    tl, tr, bl, br, hz, vt = "╔╗╚╝═║" if selected else "╭╮╰╯─│"
    acc = "bold" if color == "default" else f"bold {color}"
    b_st = acc if selected else ("dim" if muted else color)
    l_st = "dim" if muted and not selected else acc
    r_st = header_right_style if header_right_style is not None else l_st
    iw = width - 2
    lt = Text(f"{hz} {header_left} " if header_left else "", no_wrap=True)
    rt = Text(f" {header_right} {hz}" if header_right else "", no_wrap=True)
    if lt.cell_len + rt.cell_len > iw:
        if rt.plain:
            if (bud := max(0, iw - lt.cell_len - (1 if lt.plain else 0))) >= 4:
                t = Text(header_right, no_wrap=True)
                t.truncate(bud - 3, overflow="ellipsis")
                p = t.plain
                header_right = (
                    (f"{s}…" if (s := p[:-1].rstrip("-_./ ")) else "")
                    if p.endswith("…")
                    else p.rstrip("-_./ ")
                )
                rt = Text(f" {header_right} {hz}" if header_right else "", no_wrap=True)
            else:
                header_right, rt = "", Text("", no_wrap=True)
        if lt.cell_len + rt.cell_len > iw:
            lt.truncate(max(0, iw - rt.cell_len), overflow="ellipsis")
    fill = max(0, iw - lt.cell_len - rt.cell_len)

    def _top(rail: Sequence[tuple[str, str]] | None) -> Text:
        row, col = Text(no_wrap=True), 1
        row.append(*(rail[0] if rail else (tl, b_st)))
        if lt.plain:
            row.append(hz, style=rail[col][1] if rail else b_st)
            col += 1
            lbl = Text(f" {header_left} ", no_wrap=True)
            lbl.truncate(max(0, lt.cell_len - 1), overflow="ellipsis")
            row.append(lbl.plain, style=l_st)
            col += lbl.cell_len
        if fill:
            row.append(hz * fill, style=b_st) if rail is None else row.append_text(
                coalesce_styled_cells([rail[min(len(rail) - 1, col + i)] for i in range(fill)])
            )
            col += fill
        if rt.plain:
            rl = f" {header_right} "
            row.append(rl, style=r_st)
            col += cell_len(rl)
            row.append(hz, style=rail[min(len(rail) - 1, col)][1] if rail else b_st)
        if row.cell_len > width - 1:
            row.truncate(max(0, width - 1), overflow="crop")
        row.append(*(rail[-1] if rail else (tr, b_st)))
        return row

    in_n = height - 2

    def _inner(sp: str | None) -> tuple[Text, ...]:
        rows = list(interior_builder(sp))
        rows.extend(Text(" " * iw, no_wrap=True) for _ in range(in_n - len(rows)))
        return tuple(rows[:in_n])

    static = (
        _top(None),
        *(Text.assemble((vt, b_st), r, (vt, b_st)) for r in _inner(None)),
        Text(bl + hz * iw + br, style=b_st),
    )
    if not working:
        return BakedCometBox(width=width, height=height, static_rows=static)

    half, perim = width + height - 2, 2 * (width + height - 2)
    hst, tst = active_comet_styles(color)
    hh, hv = (hz, vt) if selected else ("━", "┃")

    def _c(idx: int, head: int, bg: str, hg: str) -> tuple[str, str]:
        return comet_border_cell(idx, half, head, bg, hg, hst, tst, b_st)

    def _edge(head: int, bot: bool) -> list[tuple[str, str]]:
        lc, rc = (bl, br) if bot else (tl, tr)
        return [
            _c(
                2 * width + height - 3 - c if bot else c,
                head,
                lc if c == 0 else (rc if c == width - 1 else hz),
                lc if c == 0 else (rc if c == width - 1 else hh),
            )
            for c in range(width)
        ]

    top_f = tuple(
        _top(tc) if (header_left or header_right) else coalesce_styled_cells(tc)
        for tc in (_edge(h, False) for h in range(half))
    )
    bot_f = tuple(coalesce_styled_cells(_edge(h, True)) for h in range(half))
    ls = tuple(tuple(_c(perim - r - 1, h, vt, hv) for r in range(in_n)) for h in range(half))
    rs = tuple(tuple(_c(width + r, h, vt, hv) for r in range(in_n)) for h in range(half))
    return BakedCometBox(
        width,
        height,
        static,
        half,
        top_f,
        bot_f,
        ls,
        rs,
        tuple(_inner(sp) for sp in SPINNER_FRAMES),
    )


def active_comet_styles(color: str) -> tuple[str, str]:
    return (
        (f"bold {COLOR_BLUE}", COLOR_BLUE)
        if color in ("default", "dim")
        else (f"bold {color}", color)
    )


def comet_border_cell(
    idx: int, half: int, head: int, base: str, heavy: str, h_st: str, t_st: str, b_st: str
) -> tuple[str, str]:
    d = (head - idx) % half
    return (
        (heavy, h_st)
        if d <= 1
        else ((heavy, t_st) if d <= 5 else ((base, t_st) if d <= 8 else (base, b_st)))
    )


def coalesce_styled_cells(cells: Sequence[tuple[str, str]]) -> Text:
    line, run, cur = Text(no_wrap=True), [], None
    for ch, st in cells:
        if st != cur and run:
            line.append("".join(run), style=cur)
            run.clear()
        cur = st
        run.append(ch)
    if run:
        line.append("".join(run), style=cur)
    return line


def compose_box_and_wire_row(
    w: int,
    y: int,
    box_map: Mapping[_Cell, tuple[int, Text]],
    resolve_cell: Callable[[int, int], tuple[str, str | None]],
) -> Text:
    row, run, cur, x = Text(no_wrap=True), [], None, 0
    while x < w:
        if (ent := box_map.get((x, y))) is not None:
            if run:
                row.append("".join(run), style=cur)
                run.clear()
                cur = None
            row.append_text(ent[1])
            x += ent[0]
            continue
        ch, st = resolve_cell(x, y)
        if st != cur and run:
            row.append("".join(run), style=cur)
            run.clear()
        cur = st
        run.append(ch)
        x += 1
    if run:
        row.append("".join(run), style=cur)
    return row


def node_midpoint(y: int, height: int) -> int:
    return y + height // 2
