# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Unified zero-`rich.table.Table` fixed-column alignment renderer for `Work progress` panels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from rich.cells import cell_len
from rich.text import Text

__all__ = [
    "ColumnSpec",
    "distribute_equal_widths",
    "render_aligned_row",
    "render_aligned_table",
    "render_header_bar",
    "render_two_line_rows",
]


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    """Declarative column layout specification for `render_aligned_table`."""

    header: Text | str
    justify: Literal["left", "right"] = "left"
    flex: bool = False
    min_width: int = 1
    max_width: int | None = None
    header_style: str = "bold"


def _to_text(value: Text | str, style: str = "") -> Text:
    return value.copy() if isinstance(value, Text) else Text(value, style=style)


def _cell_w(cell: Text | str) -> int:
    if isinstance(cell, Text):
        return max((sub.cell_len for sub in cell.split("\n")), default=0)
    return max((cell_len(part) for part in cell.split("\n")), default=0)


def _fit_aligned_cell(cell: Text | str, width: int, *, right: bool = False) -> Text:
    """Truncate or pad single-line `cell` to exact `width` display columns."""
    out = _to_text(cell)
    out.no_wrap = True
    if out.cell_len > width:
        out.truncate(max(1, width), overflow="ellipsis")
    if (pad := width - out.cell_len) <= 0:
        return out
    return Text.assemble(" " * pad, out) if right else Text.assemble(out, " " * pad)


def distribute_equal_widths(total_budget: int, count: int, *, min_width: int = 8) -> list[int]:
    """Divide `total_budget` across `count` columns as evenly as possible."""
    if count <= 0:
        return []
    base = max(min_width, total_budget // count)
    rem = max(0, total_budget - base * count)
    return [base + (1 if i < rem else 0) for i in range(count)]


def _solve_column_widths(
    columns: Sequence[ColumnSpec],
    rows: Sequence[Sequence[Text | str]],
    *,
    budget: int,
    gap: int = 2,
    indent: str = "  ",
    show_header: bool = True,
) -> list[int]:
    """Solve column widths within `budget`, allocating slack to `flex=True` columns."""
    ncols = len(columns)
    if not ncols:
        return []
    ws = [max(c.min_width, _cell_w(c.header) if show_header else 0) for c in columns]
    for row in rows:
        for i, cell in enumerate(row[:ncols]):
            ws[i] = max(ws[i], _cell_w(cell))
    for i, col in enumerate(columns):
        if col.max_width is not None:
            ws[i] = min(ws[i], col.max_width)
    avail = max(12, budget - cell_len(indent) - gap * max(0, ncols - 1))
    flex = [i for i, c in enumerate(columns) if c.flex]
    if flex:
        fixed = sum(ws[i] for i in range(ncols) if i not in flex)
        rem = max(sum(columns[i].min_width for i in flex), avail - fixed)
        shares = [rem] if len(flex) == 1 else distribute_equal_widths(rem, len(flex), min_width=4)
        for fi, share in zip(flex, shares, strict=False):
            cap = columns[fi].max_width
            ws[fi] = max(
                columns[fi].min_width,
                min(ws[fi], share) if cap is None else min(ws[fi], share, cap),
            )
    elif (excess := sum(ws) - avail) > 0:
        while excess > 0:
            widest = max(range(ncols), key=lambda i: ws[i] - columns[i].min_width)
            if ws[widest] <= columns[widest].min_width:
                break
            ws[widest] -= 1
            excess -= 1
    return ws


def render_aligned_row(
    cells: Sequence[Text | str],
    widths: Sequence[int],
    right_flags: Sequence[bool],
    *,
    gap: int = 2,
    indent: str = "  ",
) -> list[Text]:
    """Assemble 1- or multi-line aligned rows into flat `Text` lines with exact padding."""
    split = [_to_text(c).split("\n") for c in cells]
    nlines = max((len(lines) for lines in split), default=1)
    sep, out = " " * gap, []
    for li in range(nlines):
        row = Text(indent, no_wrap=True) if indent else Text(no_wrap=True)
        for ci, (clines, cw, is_r) in enumerate(zip(split, widths, right_flags, strict=False)):
            if ci:
                row.append(sep)
            part = clines[li] if li < len(clines) else Text("")
            row.append_text(_fit_aligned_cell(part, cw, right=is_r))
        out.append(row)
    return out


def render_aligned_table(
    columns: Sequence[ColumnSpec],
    rows: Sequence[Sequence[Text | str]],
    *,
    budget: int,
    gap: int = 2,
    indent: str = "  ",
    show_header: bool = True,
    widths: Sequence[int] | None = None,
) -> list[Text]:
    """Render an aligned fixed-column table directly as `Text` lines."""
    if not columns:
        return []
    ws = (
        list(widths)
        if widths is not None
        else _solve_column_widths(
            columns, rows, budget=budget, gap=gap, indent=indent, show_header=show_header
        )
    )
    rf = [c.justify == "right" for c in columns]
    lines: list[Text] = []
    if show_header:
        hdrs = [_to_text(c.header, c.header_style) for c in columns]
        lines.extend(render_aligned_row(hdrs, ws, rf, gap=gap, indent=indent))
    for row in rows:
        lines.extend(render_aligned_row(row, ws, rf, gap=gap, indent=indent))
    return lines


def render_two_line_rows(
    *,
    label_header: Text | str,
    rows: Sequence[tuple[Text, Sequence[Text | str]]],
    metric_headers: Sequence[Text | str],
    budget: int,
    indent: str = "  ",
    sub_indent: str = "    ",
    gap: int = 2,
) -> list[Text]:
    """Render narrow-viewport 2-line rows: label on line 1, aligned metrics on line 2."""
    if not rows:
        return []
    m_cols = [ColumnSpec(h, justify="right") for h in metric_headers]
    ws = _solve_column_widths(
        m_cols, [m for _, m in rows], budget=budget, gap=gap, indent=sub_indent
    )
    rf = [True] * len(m_cols)
    hdrs = [_to_text(h, "dim") for h in metric_headers]
    out: list[Text] = [Text.assemble(indent, _to_text(label_header, "bold"), no_wrap=True)]
    out.extend(render_aligned_row(hdrs, ws, rf, gap=gap, indent=sub_indent))
    for lbl, metrics in rows:
        out.append(Text.assemble(indent, lbl, no_wrap=True))
        out.extend(render_aligned_row(metrics, ws, rf, gap=gap, indent=sub_indent))
    return out


def render_header_bar(left: Text, right: Text, *, width: int) -> Text:
    """Render a single-line left/right header bar without `Table.grid` overhead."""
    if not right.plain:
        return left
    return Text.assemble(left, " " * max(2, width - left.cell_len - right.cell_len), right)
