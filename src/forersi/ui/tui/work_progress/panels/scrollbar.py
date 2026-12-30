# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Outer-edge half-cell scrollbar renderer and 1:1 mouse/wheel handlers for `WorkProgressApp`."""

from __future__ import annotations

from typing import Any
from weakref import WeakKeyDictionary

from rich.color import Color
from rich.segment import Segment, Segments
from rich.style import Style
from textual import events
from textual.scrollbar import ScrollBar, ScrollBarRender, ScrollTo
from textual.widget import Widget

from forersi.ui.tui.work_progress.graphs.canvas_view import HORIZONTAL_WHEEL_CELLS

__all__ = ["ThinScrollBarRender", "install_thin_scrollbar", "scrollbar_thumb_metrics"]

_BACK = Color.parse("#555555")
_BAR = Color.parse("bright_magenta")
_PENDING_GRABS: WeakKeyDictionary[ScrollBar, float] = WeakKeyDictionary()


def _post_scroll(sb: ScrollBar, target: float) -> float:
    hi = max(0.0, float(sb.window_virtual_size - sb.window_size))
    clamped = max(0.0, min(hi, target))
    msg = ScrollTo(y=clamped, animate=False) if sb.vertical else ScrollTo(x=clamped, animate=False)
    sb.post_message(msg)
    return clamped


def _sb_metrics(sb: ScrollBar, pos: float) -> tuple[int, int, int, float]:
    track = sb.size.height if sb.vertical else sb.size.width
    st, ln, sc = scrollbar_thumb_metrics(track, sb.window_virtual_size, sb.window_size, pos)
    return track, st, ln, sc


class ThinScrollBarRender(ScrollBarRender):
    """Render outer-edge half-cell scrollbars (`▐` vertical, `▄` horizontal) locked 1:1."""

    @classmethod
    def render_bar(
        cls,
        size: int = 25,
        virtual_size: float = 50,
        window_size: float = 20,
        position: float = 0,
        thickness: int = 1,
        vertical: bool = True,
        back_color: Color = _BACK,
        bar_color: Color = _BAR,
    ) -> Segments:
        w, n = (thickness if vertical else 1), int(size)
        start, length, _ = scrollbar_thumb_metrics(n, virtual_size, window_size, position)
        segs = [Segment(" " * w, Style(bgcolor=back_color))] * max(0, n)
        if length > 0:
            st = Style(color=bar_color, bgcolor=back_color, meta={"@mouse.down": "grab"})
            segs[start : start + length] = [Segment(("▐" if vertical else "▄") * w, st)] * length
        if vertical or thickness <= 1:
            return Segments(segs, new_lines=vertical)
        rows = [
            s
            for i in range(thickness)
            for s in (*segs, *([Segment.line()] if i + 1 < thickness else []))
        ]
        return Segments(rows, new_lines=False)


def install_thin_scrollbar() -> None:
    """Bind `ThinScrollBarRender` and 1:1 mouse/trackpad handlers onto Textual's `ScrollBar`."""
    if ScrollBar.renderer is ThinScrollBarRender:
        return
    cls: Any = ScrollBar
    step = float(HORIZONTAL_WHEEL_CELLS)
    cls.renderer = ThinScrollBarRender
    cls._on_mouse_down, cls._on_mouse_capture = _on_mouse_down, _on_mouse_capture
    cls._on_mouse_move = _on_mouse_move
    for attr, dx in (
        ("_on_mouse_scroll_up", -step),
        ("_on_mouse_scroll_down", step),
        ("_on_mouse_scroll_left", -step),
        ("_on_mouse_scroll_right", step),
    ):
        setattr(cls, attr, lambda sb, ev, d=dx: _pan_horizontal(sb, d, ev))


def scrollbar_thumb_metrics(
    track_size: int, virtual_size: float, window_size: float, position: float
) -> tuple[int, int, float]:
    """Compute `(start_index, thumb_len, scroll_per_cell)` shared by rendering and dragging."""
    if track_size <= 0 or window_size <= 0 or virtual_size <= window_size:
        return (0, 0, 0.0)
    max_s = float(virtual_size - window_size)
    thumb = max(1, min(track_size, round(window_size * track_size / virtual_size)))
    travel = max(0, track_size - thumb)
    ratio = max(0.0, min(1.0, position / max_s)) if max_s > 0 else 0.0
    return (max(0, min(travel, round(travel * ratio))), thumb, max_s / travel if travel else 0.0)


async def _on_mouse_down(self: ScrollBar, event: events.MouseDown) -> None:
    if event.button == 1 and self.window_size > 0:
        cell = event.y if self.vertical else event.x
        track, start, thumb, scale = _sb_metrics(self, self.position)
        if thumb > 0 and not (start <= cell < start + thumb):
            desired = max(0.0, min(float(max(0, track - thumb)), cell + 0.5 - thumb / 2.0))
            target = _post_scroll(self, desired * scale)
            _PENDING_GRABS[self] = self.position = target
            self.capture_mouse()
    event.stop()


def _on_mouse_capture(self: ScrollBar, event: events.MouseCapture) -> None:
    self.app._realtime_animation_begin()
    self.styles.pointer = "grabbing"
    if isinstance(self._parent, Widget):
        self._parent.release_anchor()
    self.grabbed = event.mouse_position
    pending = _PENDING_GRABS.pop(self, None)
    self.grabbed_position = float(pending) if pending is not None else self.position


async def _on_mouse_move(self: ScrollBar, event: events.MouseMove) -> None:
    # Explicit `is not None` guard: Textual `Offset(0, 0)` is falsy in Python.
    if self.grabbed is not None and self.window_size > 0:
        _, _, thumb, scale = _sb_metrics(self, self.grabbed_position)
        if thumb > 0:
            delta = (
                event.screen_y - self.grabbed.y
                if self.vertical
                else event.screen_x - self.grabbed.x
            )
            _post_scroll(self, self.grabbed_position + delta * scale)
    event.stop()


def _pan_horizontal(self: ScrollBar, delta_x: float, event: events.Event) -> None:
    if not self.vertical and self.window_size > 0 and self.window_virtual_size > self.window_size:
        self.position = _post_scroll(self, self.position + delta_x)
        event.prevent_default()
        event.stop()
