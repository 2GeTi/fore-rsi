# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Outer-edge half-cell scrollbar renderer registered on Textual's public `ScrollBar.renderer`."""

from __future__ import annotations

from rich.color import Color
from rich.segment import Segment, Segments
from rich.style import Style
from textual.scrollbar import ScrollBar, ScrollBarRender

__all__ = ["install_thin_scrollbar"]

_BACK = Color.parse("#555555")
_BAR = Color.parse("bright_magenta")


def _scrollbar_thumb_metrics(
    track_size: int, virtual_size: float, window_size: float, position: float
) -> tuple[int, int]:
    """Compute `(start_index, thumb_len)` for rendering a 1:1 outer-edge thumb."""
    if track_size <= 0 or window_size <= 0 or virtual_size <= window_size:
        return (0, 0)
    max_scroll = float(virtual_size - window_size)
    thumb_len = max(1, min(track_size, round(window_size * track_size / virtual_size)))
    travel = max(0, track_size - thumb_len)
    ratio = max(0.0, min(1.0, position / max_scroll)) if max_scroll > 0 else 0.0
    return (max(0, min(travel, round(travel * ratio))), thumb_len)


class _ThinScrollBarRender(ScrollBarRender):
    """Render outer-edge half-cell scrollbars (`▐` vertical, `▄` horizontal) using Textual's public click/grab metas."""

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
        width = thickness if vertical else 1
        track_len = max(0, int(size))
        start, length = _scrollbar_thumb_metrics(track_len, virtual_size, window_size, position)
        upper_track = Segment(
            " " * width, Style(bgcolor=back_color, meta={"@mouse.down": "scroll_up"})
        )
        lower_track = Segment(
            " " * width, Style(bgcolor=back_color, meta={"@mouse.down": "scroll_down"})
        )
        if length > 0:
            thumb_style = Style(color=bar_color, bgcolor=back_color, meta={"@mouse.down": "grab"})
            thumb_seg = Segment(("▐" if vertical else "▄") * width, thumb_style)
            segs = (
                [upper_track] * start
                + [thumb_seg] * length
                + [lower_track] * max(0, track_len - start - length)
            )
        else:
            segs = [Segment(" " * width, Style(bgcolor=back_color))] * track_len
        if vertical or thickness <= 1:
            return Segments(segs, new_lines=vertical)
        rows = [
            seg
            for row_idx in range(thickness)
            for seg in (*segs, *([Segment.line()] if row_idx + 1 < thickness else []))
        ]
        return Segments(rows, new_lines=False)


def install_thin_scrollbar() -> None:
    """Register `_ThinScrollBarRender` on Textual's public `ScrollBar.renderer` hook."""
    if ScrollBar.renderer is not _ThinScrollBarRender:
        ScrollBar.renderer = _ThinScrollBarRender
