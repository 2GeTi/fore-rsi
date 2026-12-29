# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure zero-UI 2D grid geometry, box-drawing masks, and stdlib Unicode width primitives.

Shared leaf module with zero Textual, Rich, or i18n dependencies so widget-free layout engines
(`team_layout.py`) and canvas widgets (`canvas_view.py`) share one authoritative geometry source.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterator

__all__ = [
    "ARROWHEAD",
    "BOX_LINE_GLYPHS",
    "BRIDGE_CROSS_GLYPH",
    "LINE_DOWN",
    "LINE_LEFT",
    "LINE_RIGHT",
    "LINE_UP",
    "NARROW_VIEWPORT_THRESHOLD",
    "char_cell_width",
    "display_cell_width",
    "iter_display_clusters",
    "node_midpoint",
]

ARROWHEAD = "►"
BRIDGE_CROSS_GLYPH = "╪"
NARROW_VIEWPORT_THRESHOLD = 86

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

_VARIATION_SELECTORS: frozenset[str] = frozenset({"\ufe0e", "\ufe0f"})
_ZWJ = "\u200d"


def node_midpoint(y: int, height: int) -> int:
    """Return the vertical center row of a card or 1-row pass-through rail."""
    return y + height // 2


def char_cell_width(ch: str) -> int:
    """Return terminal display cell width (`0`, `1`, or `2`) for one Unicode codepoint."""
    if not ch:
        return 0
    code = ord(ch)
    if code < 32 or 0x7F <= code < 0xA0:
        return 0
    if unicodedata.category(ch) in ("Mn", "Me", "Cf"):
        return 0
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    return 1


def display_cell_width(text: str) -> int:
    """Return total terminal display cell width for `text` using stdlib `unicodedata`."""
    return sum(char_cell_width(ch) for ch in text)


def _is_regional_indicator(ch: str) -> bool:
    code = ord(ch)
    return 0x1F1E6 <= code <= 0x1F1FF


def _is_skin_tone_modifier(ch: str) -> bool:
    code = ord(ch)
    return 0x1F3FB <= code <= 0x1F3FF


def _extends_previous_cluster(ch: str) -> bool:
    return (
        ch in _VARIATION_SELECTORS
        or ch == _ZWJ
        or _is_skin_tone_modifier(ch)
        or unicodedata.category(ch) in ("Mn", "Me")
    )


def iter_display_clusters(text: str) -> Iterator[str]:
    """Yield grapheme-preserving display clusters so truncation never splits combining or ZWJ runs."""
    n = len(text)
    idx = 0
    while idx < n:
        start = idx
        first = text[idx]
        idx += 1
        if _is_regional_indicator(first) and idx < n and _is_regional_indicator(text[idx]):
            idx += 1
        while idx < n:
            nxt = text[idx]
            if nxt == _ZWJ:
                idx += 1
                if idx < n:
                    idx += 1
                continue
            if _extends_previous_cluster(nxt):
                idx += 1
                continue
            break
        yield text[start:idx]
