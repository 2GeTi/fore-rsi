# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure-string formatting, CJK width measurement, and balanced chunking helpers for TUI panels.

Zero Rich or Textual runtime dependencies so display-model modules (`overview_model.py`) and
Rich/Textual renderers (`detail_widgets.py`, `overview_tab.py`, `overview_benchmark.py`) share
one canonical implementation without pulling UI frameworks on import.
"""

from __future__ import annotations

import re
import unicodedata

from forersi.utils.math_text import CODE_SPAN_OR_FENCE_RE, clean_inline_latex

__all__ = [
    "MARKDOWN_EMPH_RE",
    "MARKDOWN_LINK_RE",
    "clean_goal_display",
    "display_cell_len",
    "format_overview_number",
    "normalize_prose_markdown",
    "split_balanced_chunks",
    "split_markdown_h2_sections",
    "strip_markdown_inline",
    "summarize_goal_preview",
    "summarize_lead_text",
]

MARKDOWN_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\([^()\n]+\)")
MARKDOWN_EMPH_RE = re.compile(r"(\*\*|__)(.+?)\1")


def display_cell_len(text: str) -> int:
    """Approximate terminal column width of `text` (2 cells for wide CJK chars, 1 otherwise)."""
    total = 0
    for ch in text:
        total += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return total


def summarize_lead_text(text: str, max_cells: int) -> tuple[str, bool]:
    """Extract a clean lead clause/sentence up to `max_cells` display columns without mid-word cuts."""
    single = " ".join(text.split())
    if display_cell_len(single) <= max_cells:
        return single, False

    chars: list[str] = []
    cells = 0
    best_sentence_cut = -1
    best_clause_cut = -1
    best_space_cut = -1
    min_cut_cells = int(max_cells * 0.52)

    for idx, ch in enumerate(single):
        w = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if cells + w > max_cells - 1:
            break
        chars.append(ch)
        cells += w
        if cells >= min_cut_cells:
            next_ch = single[idx + 1] if idx + 1 < len(single) else ""
            if ch in "。！？；" or (ch in ".;" and next_ch == " "):
                best_sentence_cut = len(chars)
            elif ch in "：，" or (ch in ":," and next_ch == " "):
                best_clause_cut = len(chars)
            elif ch == " ":
                best_space_cut = len(chars)

    if best_sentence_cut > 0:
        cut = "".join(chars[:best_sentence_cut]).rstrip(" ；;：:，,")
        return cut, True
    if best_clause_cut > 0:
        cut = "".join(chars[:best_clause_cut]).rstrip(" ；;：:，,") + "…"
        return cut, True
    if best_space_cut > 0:
        cut = "".join(chars[:best_space_cut]).rstrip() + "…"
        return cut, True
    return "".join(chars).rstrip() + "…", True


def normalize_prose_markdown(text: str) -> str:
    """Unescape literal `\\n` and `\\\"` sequences outside inline backticks and fenced code blocks."""
    if not text or ("\\n" not in text and '\\"' not in text):
        return text
    parts = CODE_SPAN_OR_FENCE_RE.split(text)
    normalized: list[str] = []
    has_escaped_newline = "\\n" in text
    for idx, chunk in enumerate(parts):
        if idx % 2 == 1:
            normalized.append(chunk)
        else:
            updated = chunk.replace("\\r\\n", "\n").replace("\\n", "\n")
            if has_escaped_newline:
                updated = updated.replace('\\"', '"')
            normalized.append(updated)
    return "".join(normalized)


def strip_markdown_inline(text: str) -> str:
    """Strip Markdown list/emphasis/link syntax, backticks, and inline LaTeX for clean previews."""
    expanded = normalize_prose_markdown(text)
    cleaned = re.sub(r"(?:^|\n)\s*(?:>+|\#{1,6}|[-*+•]|\d+\.)\s+", " ", expanded.strip())
    cleaned = MARKDOWN_LINK_RE.sub(r"\1", cleaned)
    cleaned = MARKDOWN_EMPH_RE.sub(r"\2", cleaned)
    cleaned = clean_inline_latex(cleaned)
    return " ".join(cleaned.replace("`", "").split())


def summarize_goal_preview(goal: str, max_cells: int) -> str:
    """Build a clean 1–2 line goal preview, stripping verbose parenthetical specs when collapsing."""
    de_parenthesized = re.sub(r"\s*[（(][^（）()]{14,}[)）]", "", goal)
    de_parenthesized = " ".join(de_parenthesized.split())
    candidate = de_parenthesized if len(de_parenthesized) >= 24 else goal
    snippet, _ = summarize_lead_text(candidate, max_cells)
    for open_ch, close_ch in (("（", "）"), ("(", ")")):
        if snippet.count(open_ch) > snippet.count(close_ch):
            pos = snippet.rfind(open_ch)
            if pos >= 12:
                snippet = snippet[:pos].rstrip(" ，,：:；;") + "…"
    return snippet


def split_balanced_chunks[T](items: list[T], max_cols: int) -> list[list[T]]:
    """Split `items` into balanced chunks of at most `max_cols` without 1-column orphans."""
    total = len(items)
    if total <= max_cols:
        return [items]
    num_chunks = (total + max_cols - 1) // max_cols
    base_size, remainder = divmod(total, num_chunks)
    chunks: list[list[T]] = []
    offset = 0
    for idx in range(num_chunks):
        size = base_size + (1 if idx < remainder else 0)
        chunks.append(items[offset : offset + size])
        offset += size
    return chunks


def split_markdown_h2_sections(source: str) -> tuple[str, list[tuple[str, str]]]:
    """Split Markdown `source` outside fenced code blocks into `(preamble, [(h2_title, body), ...])`."""
    normalized = normalize_prose_markdown(source).lstrip("\ufeff").strip()
    if not normalized:
        return ("", [])
    preamble_lines: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    in_fence = False
    fence_marker = ""
    for raw_line in normalized.splitlines():
        stripped = raw_line.lstrip()
        if stripped.startswith(("```", "~~~")):
            marker = stripped[:3]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
                fence_marker = ""
        if not in_fence and (h2_match := re.match(r"^##[ \t]+(.+)$", raw_line.strip())):
            sections.append((h2_match.group(1).strip(), []))
            continue
        if sections:
            sections[-1][1].append(raw_line)
        else:
            preamble_lines.append(raw_line)
    return (
        "\n".join(preamble_lines).strip(),
        [(title, "\n".join(body_lines).strip()) for title, body_lines in sections],
    )


def clean_goal_display(goal: str) -> str:
    """Strip parenthesized commit SHAs (`(297e54fd...)`) from `goal` for clean Overview reading."""
    expanded = normalize_prose_markdown(goal)
    cleaned = re.sub(
        r"([0-9A-Za-z])\s*[（(][0-9a-fA-F]{12,40}[)）]\s*(?=[\u4e00-\u9fff])",
        r"\1 ",
        expanded,
    )
    return re.sub(r"\s*[（(][0-9a-fA-F]{12,40}[)）]", "", cleaned).strip()


def format_overview_number(value: float) -> str:
    """Format a benchmark float concisely (`14723`, `1000`, `28.4`, `0.0125`) without `e+04` noise."""
    if 1_000 <= abs(value) < 1_000_000 or (abs(value) >= 100 and value == round(value)):
        return f"{round(value)}"
    return f"{value:.4g}"
