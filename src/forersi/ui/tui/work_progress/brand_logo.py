# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""ForeRSI brand mark renderer and empty-canvas widget for `Work progress`."""

from __future__ import annotations

from rich.cells import cell_len
from rich.console import RenderableType
from rich.style import Style
from rich.text import Text
from textual.widgets import Static

__all__ = [
    "EmptyBrandState",
    "render_empty_brand_state",
]

FULL_LOCKUP_WIDTH = 59
COMPACT_ICON_WIDTH = 13
MINI_ICON_WIDTH = 7
LOGO_CELL_ROWS = 7

MINI_HEX_SUBPIXEL_ROWS: tuple[str, ...] = (
    "..CCC..",
    ".CS.SC.",
    "CS.I.CN",
    ".NCCCN.",
    "..NNN..",
    ".......",
)

DARK_LOGO_PALETTE: dict[str, str] = {
    "N": "#1c386c",
    "D": "#2a529e",
    "C": "#3e72e4",
    "B": "#5492f6",
    "S": "#38bdf8",
    "I": "#e0f2fe",
    "F": "#f2f5fc",
    "1": "#58a6ff",
    "2": "#38bdf8",
    "3": "#22d3ee",
}

LIGHT_LOGO_PALETTE: dict[str, str] = {
    "N": "#0e1e3e",
    "D": "#183a74",
    "C": "#2254d2",
    "B": "#3470e8",
    "S": "#0ca4e8",
    "I": "#94dafc",
    "F": "#0c1830",
    "1": "#1c64ec",
    "2": "#1284e8",
    "3": "#089ad8",
}

LOGO_SUBPIXEL_ROWS: tuple[str, ...] = (
    ".....CC....................................................",
    "...CCBBB...................................................",
    ".BCS...SBB.................................................",
    "CB.ISSS..CCN....FFFFFF.....................11111...22222.33",
    "CSIS.....CCN....FF.........................11..11.22.....33",
    "C.S...I..CCN....FF......FFFF..F.FF..FFFF...11..11.22.....33",
    "C.S..III.CCN....FFFFF..FF..FF.FFF..FF..FF..11111...2222..33",
    "C.S..SSS.CCN....FF.....FF..FF.FF...FFFFFF..11.11......22.33",
    "C.S...S..CCN....FF.....FF..FF.FF...FF......11..11.....22.33",
    "CSIBB..BBCNN....FF.....FF..FF.FF...FF..FF..11..11.22..22.33",
    "DND.SBBBSDNN....FF......FFFF..FF....FFFF...11..11..2222..33",
    ".NND...DDDN................................................",
    "...NNNDDD..................................................",
    ".....ND....................................................",
)


class EmptyBrandState(Static):
    """Centered ForeRSI brand lockup and live status subtitle for the empty graph canvas.

    Mounted as `#empty` inside `WorkProgressApp`. Re-evaluates available cell geometry and active
    dark/light theme on every render pass so terminal resizes and divider drags switch cleanly
    between the full horizontal lockup, compact stacked mark, and single-line fallback.
    """

    ALLOW_SELECT = False

    def __init__(self, message: str = "", *, id: str | None = None) -> None:
        """Initialize the empty-state widget with localized status `message`."""
        super().__init__(id=id, markup=False)
        self.auto_links = False
        self.message = message

    def set_message(self, message: str) -> None:
        """Update the status subtitle below the brand mark and schedule a repaint if changed."""
        if self.message != message:
            self.message = message
            self.refresh()

    def render(self) -> RenderableType:
        """Render the ForeRSI brand mark adapted to current widget dimensions and theme."""
        return render_empty_brand_state(
            self.message,
            width=self.content_size.width,
            height=self.content_size.height,
            light_theme=not self.app.current_theme.dark,
        )


def render_empty_brand_state(
    message: str,
    *,
    width: int,
    height: int,
    light_theme: bool = False,
) -> Text:
    """Build a horizontally centered Rich `Text` block showing the ForeRSI logo above `message`.

    Layout selection by available `(width, height)`:
        `width >= 61` and `height >= 9` --> 59x7 half-block icon + `ForeRSI` lockup + subtitle
        `width >= 18` and `height >= 9` --> 13x7 half-block icon + styled `ForeRSI` + subtitle
        `width >= 18` and `height >= 5` --> 7x3 half-block mark + inline `ForeRSI` + subtitle
        smaller viewports               --> single-line `◆ ForeRSI · <message>` fallback
    """
    palette = LIGHT_LOGO_PALETTE if light_theme else DARK_LOGO_PALETTE
    canvas_width = max(1, width)

    if canvas_width >= FULL_LOCKUP_WIDTH + 2 and height >= LOGO_CELL_ROWS + 2:
        out = render_halfblock_rows(
            LOGO_SUBPIXEL_ROWS,
            columns=FULL_LOCKUP_WIDTH,
            canvas_width=canvas_width,
            palette=palette,
        )
        out.append("\n\n" if height >= LOGO_CELL_ROWS + 3 else "\n")
        append_centered_message(out, message, canvas_width=canvas_width)
        return out

    if canvas_width >= COMPACT_ICON_WIDTH + 5 and height >= LOGO_CELL_ROWS + 2:
        out = render_halfblock_rows(
            LOGO_SUBPIXEL_ROWS,
            columns=COMPACT_ICON_WIDTH,
            canvas_width=canvas_width,
            palette=palette,
        )
        out.append("\n")
        wordmark_pad = max(0, (canvas_width - 7) // 2)
        if wordmark_pad:
            out.append(" " * wordmark_pad)
        append_wordmark(out, palette=palette)
        out.append("\n")
        append_centered_message(out, message, canvas_width=canvas_width)
        return out

    if canvas_width >= MINI_ICON_WIDTH + 11 and height >= 5:
        out = render_mini_lockup(canvas_width=canvas_width, palette=palette)
        out.append("\n")
        append_centered_message(out, message, canvas_width=canvas_width)
        return out

    inline = Text(no_wrap=True, overflow="ellipsis")
    inline_cells = 10 + (3 + cell_len(message) if message else 0)
    if canvas_width > inline_cells:
        inline.append(" " * ((canvas_width - inline_cells) // 2))
    inline.append("◆ ", Style(color=palette["S"], bold=True))
    append_wordmark(inline, palette=palette)
    if message:
        inline.append(f" · {message}", style="dim")
    return inline


def render_halfblock_rows(
    subpixel_rows: tuple[str, ...],
    *,
    columns: int,
    canvas_width: int,
    palette: dict[str, str],
) -> Text:
    """Convert pairs of subpixel rows into `▀`/`▄` cells with transparent outer edges."""
    out = Text(no_wrap=True, overflow="ellipsis")
    left_pad = " " * max(0, (canvas_width - columns) // 2)
    for row_idx in range(len(subpixel_rows) // 2):
        if row_idx:
            out.append("\n")
        if left_pad:
            out.append(left_pad)
        top_row = subpixel_rows[row_idx * 2]
        bottom_row = subpixel_rows[row_idx * 2 + 1]
        active_cols = 0
        for col_idx in range(columns - 1, -1, -1):
            if top_row[col_idx] != "." or bottom_row[col_idx] != ".":
                active_cols = col_idx + 1
                break
        append_halfblock_span(out, top_row, bottom_row, columns=active_cols, palette=palette)
    return out


def render_mini_lockup(*, canvas_width: int, palette: dict[str, str]) -> Text:
    """Render the 3-row 7x5 half-block hexagon paired horizontally with `ForeRSI`."""
    out = Text(no_wrap=True, overflow="ellipsis")
    left_pad = " " * max(0, (canvas_width - (MINI_ICON_WIDTH + 8)) // 2)
    for row_idx in range(len(MINI_HEX_SUBPIXEL_ROWS) // 2):
        if row_idx:
            out.append("\n")
        if left_pad:
            out.append(left_pad)
        append_halfblock_span(
            out,
            MINI_HEX_SUBPIXEL_ROWS[row_idx * 2],
            MINI_HEX_SUBPIXEL_ROWS[row_idx * 2 + 1],
            columns=MINI_ICON_WIDTH,
            palette=palette,
        )
        if row_idx == 1:
            out.append(" ")
            append_wordmark(out, palette=palette)
    return out


def append_halfblock_span(
    target: Text,
    top_row: str,
    bottom_row: str,
    *,
    columns: int,
    palette: dict[str, str],
) -> None:
    """Append `columns` half-block cells combining `top_row` and `bottom_row` subpixels."""
    for col_idx in range(columns):
        top_color = palette.get(top_row[col_idx])
        bottom_color = palette.get(bottom_row[col_idx])
        if top_color is None and bottom_color is None:
            target.append(" ")
        elif top_color is not None and bottom_color is None:
            target.append("▀", Style(color=top_color))
        elif top_color is None and bottom_color is not None:
            target.append("▄", Style(color=bottom_color))
        else:
            target.append("▀", Style(color=top_color, bgcolor=bottom_color))


def append_wordmark(target: Text, *, palette: dict[str, str]) -> None:
    """Append the styled `ForeRSI` typographic wordmark using `palette`."""
    target.append("Fore", Style(color=palette["F"], bold=True))
    target.append("R", Style(color=palette["1"], bold=True))
    target.append("S", Style(color=palette["2"], bold=True))
    target.append("I", Style(color=palette["3"], bold=True))


def append_centered_message(target: Text, message: str, *, canvas_width: int) -> None:
    """Append `message` centered within `canvas_width` in muted style."""
    if not message:
        return
    msg_width = cell_len(message)
    pad = max(0, (canvas_width - msg_width) // 2)
    if pad:
        target.append(" " * pad)
    target.append(message, style="dim")
