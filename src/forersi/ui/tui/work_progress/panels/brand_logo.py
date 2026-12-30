# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""ForeRSI brand mark renderer and empty-canvas widget for `Work progress`."""

from __future__ import annotations

from rich.cells import cell_len
from rich.console import RenderableType
from rich.style import Style
from rich.text import Text
from textual.widgets import Static

__all__ = ["EmptyBrandState", "render_empty_brand_state"]

_MINI_HEX = ("..CCC..", ".CS.SC.", "CS.I.CN", ".NCCCN.", "..NNN..", ".......")
_PAL_KEYS = "NDCBSIF123"
_PAL_DARK = {
    k: v
    for k, v in zip(
        _PAL_KEYS,
        (
            "#1c386c",
            "#2a529e",
            "#3e72e4",
            "#5492f6",
            "#38bdf8",
            "#e0f2fe",
            "#f2f5fc",
            "#58a6ff",
            "#38bdf8",
            "#22d3ee",
        ),
        strict=True,
    )
}
_PAL_LIGHT = {
    k: v
    for k, v in zip(
        _PAL_KEYS,
        (
            "#0e1e3e",
            "#183a74",
            "#2254d2",
            "#3470e8",
            "#0ca4e8",
            "#94dafc",
            "#0c1830",
            "#1c64ec",
            "#1284e8",
            "#089ad8",
        ),
        strict=True,
    )
}
_LOGO_PX = (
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
    """Centered ForeRSI brand lockup and status subtitle for the empty graph canvas."""

    ALLOW_SELECT = False

    def __init__(self, message: str = "", *, id: str | None = None) -> None:
        super().__init__(id=id, markup=False)
        self.auto_links, self.message = False, message

    def set_message(self, message: str) -> None:
        if self.message != message:
            self.message = message
            self.refresh()

    def render(self) -> RenderableType:
        return render_empty_brand_state(
            self.message,
            width=self.content_size.width,
            height=self.content_size.height,
            light_theme=not self.app.current_theme.dark,
        )


def _wordmark(target: Text, pal: dict[str, str]) -> None:
    for txt, key in (("Fore", "F"), ("R", "1"), ("S", "2"), ("I", "3")):
        target.append(txt, Style(color=pal[key], bold=True))


def _halfblocks(
    rows: tuple[str, ...], cols: int, width: int, pal: dict[str, str], *, mini: bool = False
) -> Text:
    out = Text(no_wrap=True, overflow="ellipsis")
    pad = " " * max(0, (width - (cols + 8 if mini else cols)) // 2)
    for r in range(len(rows) // 2):
        if r:
            out.append("\n")
        if pad:
            out.append(pad)
        top, bot = rows[r * 2], rows[r * 2 + 1]
        active = (
            cols
            if mini
            else max((c + 1 for c in range(cols) if top[c] != "." or bot[c] != "."), default=0)
        )
        for i in range(active):
            tc, bc = pal.get(top[i]), pal.get(bot[i])
            if tc is None and bc is None:
                out.append(" ")
            elif bc is None:
                out.append("▀", Style(color=tc))
            elif tc is None:
                out.append("▄", Style(color=bc))
            else:
                out.append("▀", Style(color=tc, bgcolor=bc))
        if mini and r == 1:
            out.append(" ")
            _wordmark(out, pal)
    return out


def render_empty_brand_state(
    message: str, *, width: int, height: int, light_theme: bool = False
) -> Text:
    """Build a horizontally centered Rich `Text` showing the ForeRSI logo above `message`."""
    pal, w = (_PAL_LIGHT if light_theme else _PAL_DARK), max(1, width)
    if w >= 61 and height >= 9:
        out = _halfblocks(_LOGO_PX, 59, w, pal)
        out.append("\n\n" if height >= 10 else "\n")
    elif w >= 18 and height >= 9:
        out = _halfblocks(_LOGO_PX, 13, w, pal)
        out.append("\n" + " " * max(0, (w - 7) // 2))
        _wordmark(out, pal)
        out.append("\n")
    elif w >= 18 and height >= 5:
        out = _halfblocks(_MINI_HEX, 7, w, pal, mini=True)
        out.append("\n")
    else:
        inline = Text(no_wrap=True, overflow="ellipsis")
        cells = 10 + (2 + cell_len(message) if message else 0)
        if w > cells:
            inline.append(" " * ((w - cells) // 2))
        inline.append("◆ ", Style(color=pal["S"], bold=True))
        _wordmark(inline, pal)
        if message:
            inline.append(f"  {message}", style="dim")
        return inline
    if message:
        if (pad := max(0, (w - cell_len(message)) // 2)) > 0:
            out.append(" " * pad)
        out.append(message, style="dim")
    return out
