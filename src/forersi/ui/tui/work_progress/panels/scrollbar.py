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

__all__ = [
    "ThinScrollBarRender",
    "install_thin_scrollbar",
    "scrollbar_thumb_metrics",
]

DEFAULT_SCROLLBAR_BACK = Color.parse("#555555")
DEFAULT_SCROLLBAR_BAR = Color.parse("bright_magenta")
PENDING_GRAB_POSITIONS: WeakKeyDictionary[ScrollBar, float] = WeakKeyDictionary()


class ThinScrollBarRender(ScrollBarRender):
    """Render outer-edge half-cell scrollbars (`▐` vertical, `▄` horizontal) locked 1:1 to mouse drag."""

    @classmethod
    def render_bar(
        cls,
        size: int = 25,
        virtual_size: float = 50,
        window_size: float = 20,
        position: float = 0,
        thickness: int = 1,
        vertical: bool = True,
        back_color: Color = DEFAULT_SCROLLBAR_BACK,
        bar_color: Color = DEFAULT_SCROLLBAR_BAR,
    ) -> Segments:
        """Draw constant-length rounded thumb cells aligned directly with mouse hit coordinates."""
        width_thickness = thickness if vertical else 1
        blank = " " * width_thickness
        thumb_glyph = ("▐" if vertical else "▄") * width_thickness
        int_size = int(size)
        start_index, thumb_len, _ = scrollbar_thumb_metrics(
            int_size, virtual_size, window_size, position
        )
        if thumb_len > 0:
            track_seg = Segment(blank, Style(bgcolor=back_color))
            thumb_seg = Segment(
                thumb_glyph,
                Style(color=bar_color, bgcolor=back_color, meta={"@mouse.down": "grab"}),
            )
            end_index = start_index + thumb_len
            segments = [track_seg] * int_size
            segments[start_index:end_index] = [thumb_seg] * thumb_len
        else:
            segments = [Segment(blank, Style(bgcolor=back_color))] * max(0, int_size)
        if vertical:
            return Segments(segments, new_lines=True)
        if thickness <= 1:
            return Segments(segments, new_lines=False)
        rows: list[Segment] = []
        for row_idx in range(thickness):
            rows.extend(segments)
            if row_idx + 1 < thickness:
                rows.append(Segment.line())
        return Segments(rows, new_lines=False)


def install_thin_scrollbar() -> None:
    """Bind `ThinScrollBarRender` and 1:1 mouse/trackpad handlers onto Textual's `ScrollBar`."""
    if ScrollBar.renderer is ThinScrollBarRender:
        return
    scrollbar_cls: Any = ScrollBar
    scrollbar_cls.renderer = ThinScrollBarRender
    scrollbar_cls._on_mouse_down = scrollbar_mouse_down
    scrollbar_cls._on_mouse_capture = scrollbar_mouse_capture
    scrollbar_cls._on_mouse_move = scrollbar_mouse_move
    scrollbar_cls._on_mouse_scroll_up = scrollbar_mouse_scroll_up
    scrollbar_cls._on_mouse_scroll_down = scrollbar_mouse_scroll_down
    scrollbar_cls._on_mouse_scroll_left = scrollbar_mouse_scroll_left
    scrollbar_cls._on_mouse_scroll_right = scrollbar_mouse_scroll_right


def scrollbar_thumb_metrics(
    track_size: int,
    virtual_size: float,
    window_size: float,
    position: float,
) -> tuple[int, int, float]:
    """Compute `(start_index, thumb_len, scroll_per_cell)` shared by rendering and mouse dragging."""
    if track_size <= 0 or window_size <= 0 or virtual_size <= window_size:
        return (0, 0, 0.0)
    max_scroll = float(virtual_size - window_size)
    thumb_len = max(1, min(track_size, round(window_size * track_size / virtual_size)))
    travel = max(0, track_size - thumb_len)
    ratio = max(0.0, min(1.0, position / max_scroll)) if max_scroll > 0 else 0.0
    start_index = max(0, min(travel, round(travel * ratio)))
    scale_per_cell = (max_scroll / travel) if travel > 0 else 0.0
    return (start_index, thumb_len, scale_per_cell)


async def scrollbar_mouse_down(self: ScrollBar, event: events.MouseDown) -> None:
    """Jump thumb center directly to track clicks and enter immediate 1:1 mouse drag."""
    if event.button == 1 and self.window_size:
        local_cell = event.y if self.vertical else event.x
        track_size = self.size.height if self.vertical else self.size.width
        start_index, thumb_len, scale_per_cell = scrollbar_thumb_metrics(
            track_size, self.window_virtual_size, self.window_size, self.position
        )
        if thumb_len > 0 and not (start_index <= local_cell < start_index + thumb_len):
            travel = max(0, track_size - thumb_len)
            desired_start = max(0.0, min(float(travel), (local_cell + 0.5) - thumb_len / 2.0))
            max_scroll = max(0.0, float(self.window_virtual_size - self.window_size))
            target = max(0.0, min(max_scroll, desired_start * scale_per_cell))
            PENDING_GRAB_POSITIONS[self] = target
            self.position = target
            self.post_message(
                ScrollTo(y=target, animate=False)
                if self.vertical
                else ScrollTo(x=target, animate=False)
            )
            self.capture_mouse()
    event.stop()


def scrollbar_mouse_capture(self: ScrollBar, event: events.MouseCapture) -> None:
    """Anchor 1:1 scrollbar drag to either the grabbed thumb offset or the track-jump target."""
    self.app._realtime_animation_begin()
    self.styles.pointer = "grabbing"
    if isinstance(self._parent, Widget):
        self._parent.release_anchor()
    self.grabbed = event.mouse_position
    pending = PENDING_GRAB_POSITIONS.pop(self, None)
    self.grabbed_position = float(pending) if pending is not None else self.position


async def scrollbar_mouse_move(self: ScrollBar, event: events.MouseMove) -> None:
    """Track mouse drag 1:1 across `(track_size - thumb_len)` without animation lag or drift."""
    if self.grabbed and self.window_size:
        track_size = self.size.height if self.vertical else self.size.width
        _, thumb_len, scale_per_cell = scrollbar_thumb_metrics(
            track_size, self.window_virtual_size, self.window_size, self.grabbed_position
        )
        if thumb_len > 0:
            max_scroll = max(0.0, float(self.window_virtual_size - self.window_size))
            delta = (
                (event.screen_y - self.grabbed.y)
                if self.vertical
                else (event.screen_x - self.grabbed.x)
            )
            target = max(0.0, min(max_scroll, self.grabbed_position + delta * scale_per_cell))
            self.post_message(
                ScrollTo(y=target, animate=False)
                if self.vertical
                else ScrollTo(x=target, animate=False)
            )
    event.stop()


def scrollbar_pan_horizontal(self: ScrollBar, delta_x: float, event: events.Event) -> None:
    """Pan horizontal scrollbars immediately by `delta_x` cells without animation lag."""
    if not self.vertical and self.window_size and self.window_virtual_size > self.window_size:
        max_scroll = max(0.0, float(self.window_virtual_size - self.window_size))
        target = max(0.0, min(max_scroll, self.position + delta_x))
        self.position = target
        self.post_message(ScrollTo(x=target, animate=False))
        event.prevent_default()
        event.stop()


def scrollbar_mouse_scroll_up(self: ScrollBar, event: events.MouseScrollUp) -> None:
    """Pan horizontal scrollbars left on vertical wheel ticks over the horizontal scrollbar track."""
    scrollbar_pan_horizontal(self, -float(HORIZONTAL_WHEEL_CELLS), event)


def scrollbar_mouse_scroll_down(self: ScrollBar, event: events.MouseScrollDown) -> None:
    """Pan horizontal scrollbars right on vertical wheel ticks over the horizontal scrollbar track."""
    scrollbar_pan_horizontal(self, float(HORIZONTAL_WHEEL_CELLS), event)


def scrollbar_mouse_scroll_left(self: ScrollBar, event: events.MouseScrollLeft) -> None:
    """Pan horizontal scrollbars left on two-finger horizontal trackpad swipes over the track."""
    scrollbar_pan_horizontal(self, -float(HORIZONTAL_WHEEL_CELLS), event)


def scrollbar_mouse_scroll_right(self: ScrollBar, event: events.MouseScrollRight) -> None:
    """Pan horizontal scrollbars right on two-finger horizontal trackpad swipes over the track."""
    scrollbar_pan_horizontal(self, float(HORIZONTAL_WHEEL_CELLS), event)
