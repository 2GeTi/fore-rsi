# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Selectable Rich/Textual detail surfaces, Markdown blocks, and safe file-preview helpers."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import ClassVar

from rich.console import Console, ConsoleOptions, JustifyMethod, RenderableType, RenderResult
from rich.markdown import CodeBlock, Heading, Markdown, MarkdownElement
from rich.segment import Segment
from rich.style import Style
from rich.syntax import Syntax
from rich.text import Text
from textual import events
from textual.content import Content
from textual.geometry import Size
from textual.selection import Selection
from textual.widgets import Static

from .i18n import COLOR_BLUE

__all__ = [
    "PROSE_MAX_WIDTH",
    "TABLE_MAX_WIDTH",
    "CleanCodeBlock",
    "CleanHeading",
    "CleanMarkdown",
    "DisclosureBody",
    "MaxWidthBlock",
    "OverviewNoteBlock",
    "SelectableBody",
    "clean_goal_display",
    "display_cell_len",
    "format_metric_column_header",
    "format_overview_number",
    "normalize_prose_markdown",
    "read_companion_preview",
    "read_document",
    "renderable_to_selectable_text",
    "section_heading",
    "split_balanced_chunks",
    "split_markdown_h2_sections",
    "strip_markdown_inline",
    "summarize_goal_preview",
    "summarize_lead_text",
]

PROSE_MAX_WIDTH = 96
TABLE_MAX_WIDTH = 116


class SelectableBody(Static):
    """Width-aware Rich renderable surface supporting mouse text selection and `@click` actions."""

    def __init__(self, *, id: str | None = None) -> None:
        """Initialize an empty selectable body widget."""
        super().__init__(id=id, markup=False)
        self.raw_renderable: RenderableType = Text("")
        self.cached_width: int = -1
        self.cached_lines: int = 1
        self.cached_visual: Content | None = None

    def set_renderable(self, renderable: RenderableType) -> None:
        """Store `renderable`, invalidate cached visual strips, and trigger layout refresh."""
        self.raw_renderable = renderable
        self.cached_width = -1
        self.cached_visual = None
        self.refresh(layout=True)

    def on_resize(self, event: events.Resize) -> None:
        """Re-wrap `self.raw_renderable` whenever the container width changes."""
        if event.size.width > 0 and event.size.width != self.cached_width:
            self.cached_visual = None
            self.refresh(layout=True)

    def on_show(self) -> None:
        """Re-wrap `self.raw_renderable` if the terminal resized while this tab was hidden."""
        if self.content_size.width > 0 and self.content_size.width != self.cached_width:
            self.cached_visual = None
            self.refresh(layout=True)

    def ensure_visual(self, width: int) -> Content:
        """Render `self.raw_renderable` into a `Content` visual at `width` if not cached."""
        target_width = max(20, width)
        if self.cached_visual is None or target_width != self.cached_width:
            self.cached_width = target_width
            rendered = renderable_to_selectable_text(
                self.app.console, self.raw_renderable, target_width
            )
            self.cached_lines = rendered.plain.count("\n") + 1
            self.cached_visual = Content.from_rich_text(rendered, console=self.app.console)
        return self.cached_visual

    def render(self) -> Content:
        """Return the current width-wrapped `Content` visual with selection offsets intact."""
        width = self.content_size.width or max(20, self.app.size.width - 4)
        return self.ensure_visual(width)

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        """Return exact wrapped line count at `width` for `VerticalScroll` sizing."""
        self.ensure_visual(width)
        return self.cached_lines

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        """Extract mouse-selected characters from the rendered `Content` visual."""
        width = self.content_size.width or max(20, self.app.size.width - 4)
        extracted = selection.extract(str(self.ensure_visual(width)))
        cleaned = "\n".join(
            "" if not line.strip() else line.rstrip()
            for line in extracted.splitlines()
        )
        return cleaned, "\n"


class MaxWidthBlock:
    """Cap `renderable` to a comfortable reading measure (`max_width`) with optional `indent`."""

    def __init__(
        self,
        renderable: RenderableType,
        *,
        max_width: int | None = PROSE_MAX_WIDTH,
        indent: str = "",
    ) -> None:
        """Bind `renderable`, optional maximum total width (`None` for full width), and `indent`."""
        self.renderable = renderable
        self.max_width = max_width
        self.indent = indent

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """Yield wrapped lines capped at `self.max_width` (or `options.max_width` when `None`)."""
        effective = (
            options.max_width
            if self.max_width is None
            else min(options.max_width, self.max_width)
        )
        inner_width = max(16, effective - len(self.indent))
        prefix = Segment(self.indent) if self.indent else None
        newline = Segment.line()
        lines = console.render_lines(
            self.renderable, options.update_width(inner_width), pad=False
        )
        while lines and not any(segment.text.strip() for segment in lines[0]):
            lines.pop(0)
        while lines and not any(segment.text.strip() for segment in lines[-1]):
            lines.pop()
        for line in lines:
            if prefix is not None:
                yield prefix
            yield from line
            yield newline


class OverviewNoteBlock:
    """Render an exploration's concise takeaway indented behind a subtle `     │ ` rail."""

    def __init__(self, renderable: RenderableType, *, max_width: int = PROSE_MAX_WIDTH) -> None:
        """Bind `renderable` and maximum total line width."""
        self.renderable = renderable
        self.max_width = max_width

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """Yield lines prefixed with `     │ ` and capped at `self.max_width`."""
        rail_text = "     │ "
        effective = min(options.max_width, self.max_width)
        inner_width = max(16, effective - len(rail_text))
        rail = Segment(rail_text, Style(dim=True))
        newline = Segment.line()
        for line in console.render_lines(
            self.renderable, options.update_width(inner_width), pad=False
        ):
            yield rail
            yield from line
            yield newline


class DisclosureBody:
    """Render an expanded collapsible body inside a quiet `  │ ` left vertical guide rail."""

    def __init__(self, renderable: RenderableType) -> None:
        """Wrap `renderable` so its rendered lines are indented behind a dim vertical bar."""
        self.renderable = renderable

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """Yield trimmed lines of `self.renderable` prefixed with `  │ `."""
        inner_width = max(12, options.max_width - 4)
        lines = console.render_lines(
            self.renderable, options.update_width(inner_width), pad=False
        )
        while lines and not any(segment.text.strip() for segment in lines[0]):
            lines.pop(0)
        while lines and not any(segment.text.strip() for segment in lines[-1]):
            lines.pop()
        rail = Segment("  │ ", Style(dim=True))
        newline = Segment.line()
        for line in lines:
            yield rail
            yield from line
            yield newline


class CleanCodeBlock(CodeBlock):
    """Render fenced Markdown code blocks on the terminal's native background with a `│` rail."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """Yield syntax-highlighted lines without opaque dark-theme background boxes."""
        code = str(self.text).rstrip()
        inner_width = max(12, options.max_width - 4)
        syntax = Syntax(
            code,
            self.lexer_name,
            theme="ansi_light",
            word_wrap=True,
            background_color="default",
        )
        rail = Segment("  │ ", Style(dim=True))
        newline = Segment.line()
        for line in console.render_lines(syntax, options.update_width(inner_width), pad=False):
            yield rail
            yield from line
            yield newline


class CleanHeading(Heading):
    """Left-align all Markdown heading levels (`h1`–`h6`) without centered banners."""

    LEVEL_ALIGN: ClassVar[dict[str, JustifyMethod]] = {}


class CleanMarkdown(Markdown):
    """Markdown renderer avoiding centered H1 banners and forced black code backgrounds."""

    elements: ClassVar[dict[str, type[MarkdownElement]]] = {
        **Markdown.elements,
        "heading_open": CleanHeading,
        "fence": CleanCodeBlock,
        "code_block": CleanCodeBlock,
    }


def section_heading(title: str, subtitle: str = "") -> Text:
    """Build a calm `▍ Title  subtitle` visual anchor for major sections."""
    heading = Text()
    heading.append("▍ ", style=f"bold {COLOR_BLUE}")
    heading.append(title, style="bold")
    if subtitle:
        heading.append(f"   {subtitle}", style="dim")
    return heading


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


CODE_SPAN_OR_FENCE_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")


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
    """Strip noisy leading Markdown list markers and backticks for compact 1-line previews."""
    expanded = normalize_prose_markdown(text)
    cleaned = re.sub(r"(?:^|\n)\s*(?:[-*+•]|\d+\.)\s+", " ", expanded.strip())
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


def split_balanced_chunks(items: list, max_cols: int) -> list[list]:
    """Split `items` into balanced chunks of at most `max_cols` without 1-column orphans."""
    total = len(items)
    if total <= max_cols:
        return [items]
    num_chunks = (total + max_cols - 1) // max_cols
    base_size, remainder = divmod(total, num_chunks)
    chunks: list[list] = []
    offset = 0
    for idx in range(num_chunks):
        size = base_size + (1 if idx < remainder else 0)
        chunks.append(items[offset : offset + size])
        offset += size
    return chunks


def format_metric_column_header(metric: str, short_unit: str, arrow: str) -> str:
    """Format a clean <=2-line benchmark column header (`output token\\nthroughput (tok/s) ↑`)."""
    unit_suffix = f"({short_unit}) {arrow}" if short_unit else arrow
    cleaned = metric.strip()
    if "_" not in cleaned:
        return f"{cleaned}\n{unit_suffix}"
    words = [part for part in cleaned.split("_") if part]
    humanized = " ".join(words)
    if len(humanized) <= 18 or len(words) <= 1:
        return f"{humanized}\n{unit_suffix}"
    mid = len(humanized) // 2
    splits = [idx for idx, ch in enumerate(humanized) if ch == " "]
    best = min(splits, key=lambda idx: abs(idx - mid))
    return f"{humanized[:best]}\n{humanized[best + 1 :]} {unit_suffix}"


def renderable_to_selectable_text(
    console: Console,
    renderable: RenderableType,
    width: int,
) -> Text:
    """Flatten `renderable` at `width` into a `rich.text.Text` preserving styles and `@click` meta."""
    if isinstance(renderable, Text) and "\n" not in renderable.plain and renderable.cell_len <= width:
        return renderable
    lines = console.render_lines(
        renderable, console.options.update_width(max(20, width)), pad=False
    )
    output = Text(no_wrap=True)
    for line_idx, segments in enumerate(lines):
        if line_idx:
            output.append("\n")
        wrote_chars = False
        for segment in segments:
            if segment.control:
                continue
            if segment.text:
                wrote_chars = True
                output.append(segment.text, style=segment.style)
        if not wrote_chars:
            # Keep a 1-space cell on blank spacer rows so Textual's compositor always resolves a line offset.
            output.append(" ")
    return output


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


def read_document(path: Path, report_directory: Path | None) -> str:
    """Read UTF-8 text from `path`, enforcing symlink-free containment when `report_directory` is set."""
    resolved_root = report_directory.resolve() if report_directory is not None else None
    if resolved_root is not None and (
        path.resolve(strict=True) != path or not path.is_relative_to(resolved_root)
    ):
        raise PermissionError("Report is no longer at its published location.")
    return path.read_text(encoding="utf-8")


def read_companion_preview(
    path: Path, root_directory: Path | None, *, max_bytes: int = 65_536
) -> tuple[str, bool]:
    """Read a bounded preview of companion asset `path`, returning `(text, is_binary)`."""
    resolved_root = root_directory.resolve() if root_directory is not None else None
    if resolved_root is not None and (
        path.resolve(strict=True) != path or not path.is_relative_to(resolved_root)
    ):
        raise PermissionError("Companion file is outside its published knowledge directory.")
    with path.open("rb") as handle:
        sample = handle.read(max_bytes + 1)
    if b"\x00" in sample:
        return ("", True)
    truncated = len(sample) > max_bytes
    chunk = sample[:max_bytes]
    try:
        decoded = (
            chunk.decode("utf-8", errors="ignore") + "\n… (truncated preview)"
            if truncated
            else chunk.decode("utf-8")
        )
    except UnicodeDecodeError:
        return ("", True)
    return (decoded, False)
