# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Selectable Rich/Textual detail surfaces, Markdown blocks, and safe file-preview helpers."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import ClassVar

from rich.cells import cell_len, chop_cells
from rich.console import (
    Console,
    ConsoleOptions,
    JustifyMethod,
    OverflowMethod,
    RenderableType,
    RenderResult,
)
from rich.containers import Lines
from rich.markdown import CodeBlock, Heading, Markdown, MarkdownContext, MarkdownElement, Paragraph
from rich.segment import Segment
from rich.style import Style
from rich.syntax import Syntax
from rich.text import Text, TextType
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
    "CleanParagraph",
    "DisclosureBody",
    "MaxWidthBlock",
    "OverviewNoteBlock",
    "ProseText",
    "SelectableBody",
    "clean_goal_display",
    "clean_inline_latex",
    "display_cell_len",
    "divide_cjk_line",
    "format_inline_code_title",
    "format_metric_column_header",
    "format_overview_number",
    "normalize_prose_markdown",
    "read_companion_preview",
    "read_document",
    "render_latex_math",
    "render_markdown_math",
    "renderable_to_selectable_text",
    "section_heading",
    "split_balanced_chunks",
    "split_markdown_h2_sections",
    "strip_markdown_inline",
    "summarize_goal_preview",
    "summarize_lead_text",
]

PROSE_MAX_WIDTH = 108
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
        self.visual_cache: dict[int, tuple[Content, int]] = {}

    def set_renderable(self, renderable: RenderableType) -> None:
        """Store `renderable`, invalidate cached visual strips, and trigger layout refresh."""
        self.raw_renderable = renderable
        self.cached_width = -1
        self.cached_visual = None
        self.visual_cache.clear()
        self.refresh(layout=True)

    def on_resize(self, event: events.Resize) -> None:
        """Re-wrap `self.raw_renderable` whenever the container width changes."""
        if event.size.width > 0 and event.size.width != self.cached_width:
            self.refresh(layout=True)

    def on_show(self) -> None:
        """Re-wrap `self.raw_renderable` if the terminal resized while this tab was hidden."""
        if self.content_size.width > 0 and self.content_size.width != self.cached_width:
            self.refresh(layout=True)

    def ensure_visual(self, width: int) -> Content:
        """Render `self.raw_renderable` into a `Content` visual at `width`, caching +/-1 scrollbar widths."""
        target_width = max(20, width)
        hit = self.visual_cache.get(target_width)
        if hit is not None:
            self.cached_visual, self.cached_lines = hit
            self.cached_width = target_width
            return self.cached_visual
        rendered = renderable_to_selectable_text(
            self.app.console, self.raw_renderable, target_width
        )
        line_count = rendered.plain.count("\n") + 1
        visual = Content.from_rich_text(rendered, console=self.app.console)
        if len(self.visual_cache) >= 3:
            self.visual_cache.pop(next(iter(self.visual_cache)))
        self.visual_cache[target_width] = (visual, line_count)
        self.cached_width = target_width
        self.cached_lines = line_count
        self.cached_visual = visual
        return visual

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
            "" if not line.strip() else line.rstrip() for line in extracted.splitlines()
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
            options.max_width if self.max_width is None else min(options.max_width, self.max_width)
        )
        inner_width = max(16, effective - len(self.indent))
        prefix = Segment(self.indent) if self.indent else None
        newline = Segment.line()
        lines = console.render_lines(self.renderable, options.update_width(inner_width), pad=False)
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
    """Render an exploration's concise takeaway or callout behind a left vertical rail."""

    def __init__(
        self,
        renderable: RenderableType,
        *,
        max_width: int = PROSE_MAX_WIDTH,
        rail_text: str = "     │ ",
        rail_style: Style | None = None,
    ) -> None:
        """Bind `renderable`, rail prefix/style, and maximum total line width."""
        self.renderable = renderable
        self.max_width = max_width
        self.rail_text = rail_text
        self.rail_style = rail_style if rail_style is not None else Style(dim=True)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """Yield lines prefixed with `self.rail_text` and capped at `self.max_width`."""
        effective = min(options.max_width, self.max_width)
        inner_width = max(16, effective - cell_len(self.rail_text))
        rail = Segment(self.rail_text, self.rail_style)
        newline = Segment.line()
        for line in console.render_lines(
            self.renderable, options.update_width(inner_width), pad=False
        ):
            yield rail
            yield from line
            yield newline


class DisclosureBody:
    """Render an expanded collapsible body inside a quiet `  │ ` left vertical guide rail."""

    def __init__(
        self,
        renderable: RenderableType,
        *,
        max_width: int | None = None,
        cache_key: tuple[object, ...] | None = None,
        cache_store: dict[tuple[object, ...], list[list[Segment]]] | None = None,
    ) -> None:
        """Wrap `renderable` behind a dim rail, optionally caching rendered segment lines."""
        self.renderable = renderable
        self.max_width = max_width
        self.cache_key = cache_key
        self.cache_store = cache_store

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """Yield trimmed lines of `self.renderable` prefixed with `  │ `."""
        effective_outer = (
            options.max_width if self.max_width is None else min(options.max_width, self.max_width)
        )
        inner_width = max(12, effective_outer - 4)
        full_key = (*self.cache_key, inner_width) if self.cache_key is not None else None
        lines: list[list[Segment]] | None = (
            self.cache_store.get(full_key)
            if (full_key is not None and self.cache_store is not None)
            else None
        )
        if lines is None:
            rendered = console.render_lines(
                self.renderable, options.update_width(inner_width), pad=False
            )
            while rendered and not any(segment.text.strip() for segment in rendered[0]):
                rendered.pop(0)
            while rendered and not any(segment.text.strip() for segment in rendered[-1]):
                rendered.pop()
            lines = rendered
            if full_key is not None and self.cache_store is not None:
                if len(self.cache_store) >= 128:
                    self.cache_store.pop(next(iter(self.cache_store)))
                self.cache_store[full_key] = lines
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


CJK_WORD_UNIT_RE = re.compile(
    r"\s*(?:"
    r"[（《【「『“‘]*"
    r"[\u2e80-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]"
    r"[，。、；：！？）》】」』”’…—·]*"
    r"|"
    r"[^\s\u2e80-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]+"
    r"[，。、；：！？）》】」』”’…]*"
    r")\s*"
)


def divide_cjk_line(text: str, width: int, *, fold: bool = True) -> list[int]:
    """Compute wrap break offsets across mixed CJK and Latin text without orphan punctuation."""
    if width <= 1 or not text:
        return []
    breaks: list[int] = []
    cell_offset = 0
    pos = 0
    while match := CJK_WORD_UNIT_RE.match(text, pos):
        start, end = match.span()
        token = match.group(0)
        pos = end
        stripped_len = cell_len(token.rstrip())
        full_len = cell_len(token)
        if cell_offset + stripped_len <= width:
            cell_offset += full_len
            continue
        if stripped_len > width:
            if fold:
                if cell_offset and start:
                    breaks.append(start)
                chunks = chop_cells(token, width=width)
                offset = start
                for idx, chunk in enumerate(chunks):
                    if idx > 0 and offset:
                        breaks.append(offset)
                    if idx == len(chunks) - 1:
                        cell_offset = cell_len(chunk)
                    else:
                        offset += len(chunk)
            else:
                if start:
                    breaks.append(start)
                cell_offset = full_len
        elif cell_offset and start:
            breaks.append(start)
            cell_offset = full_len
        else:
            cell_offset += full_len
    return breaks


class ProseText(Text):
    """`rich.text.Text` subclass wrapping mixed Chinese and English prose smoothly at full width."""

    def wrap(
        self,
        console: Console,
        width: int,
        *,
        justify: JustifyMethod | None = None,
        overflow: OverflowMethod | None = None,
        tab_size: int = 8,
        no_wrap: bool | None = None,
    ) -> Lines:
        """Wrap lines using CJK-kinsoku break units so mixed technical prose leaves no gaps."""
        wrap_justify: JustifyMethod = justify or self.justify or "left"
        wrap_overflow: OverflowMethod = overflow or self.overflow or "fold"
        effective_no_wrap = (
            (self.no_wrap if no_wrap is None else no_wrap) or False or overflow == "ignore"
        )
        lines = Lines()
        for line in self.split(allow_blank=True):
            if "\t" in line.plain:
                line.expand_tabs(tab_size)
            if effective_no_wrap:
                if overflow == "ignore":
                    lines.append(line)
                    continue
                new_lines = Lines([line])
            else:
                offsets = divide_cjk_line(line.plain, width, fold=wrap_overflow == "fold")
                new_lines = line.divide(offsets)
                for subline in new_lines:
                    subline.rstrip_end(width)
            new_lines.justify(
                console,
                width,
                justify=wrap_justify,
                overflow=wrap_overflow,
            )
            lines.extend(new_lines)
        return lines


class CleanParagraph(Paragraph):
    """Markdown paragraph using `ProseText` for natural CJK + Latin wrapping."""

    def on_enter(self, context: MarkdownContext) -> None:
        """Bind a left-aligned `ProseText` buffer on paragraph entry."""
        self.style = context.enter_style(self.style_name)
        self.text = ProseText(justify="left")

    def on_text(self, context: MarkdownContext, text: TextType) -> None:
        """Append inline text runs with active Markdown span styling."""
        self.text.append(text, context.current_style if isinstance(text, str) else None)


class CleanHeading(Heading):
    """Left-align all Markdown heading levels (`h1`–`h6`) without centered banners."""

    LEVEL_ALIGN: ClassVar[dict[str, JustifyMethod]] = {}

    def on_enter(self, context: MarkdownContext) -> None:
        """Bind a left-aligned `ProseText` buffer on heading entry."""
        self.style = context.enter_style(self.style_name)
        self.text = ProseText(justify="left")


class CleanMarkdown(Markdown):
    """Markdown renderer with Unicode math, CJK-aware wrapping, left headings, and native code rails."""

    elements: ClassVar[dict[str, type[MarkdownElement]]] = {
        **Markdown.elements,
        "paragraph_open": CleanParagraph,
        "heading_open": CleanHeading,
        "fence": CleanCodeBlock,
        "code_block": CleanCodeBlock,
    }

    def __init__(
        self,
        markup: str,
        code_theme: str = "monokai",
        justify: JustifyMethod | None = None,
        style: str | Style = "none",
        hyperlinks: bool = True,
        inline_code_lexer: str | None = None,
        inline_code_theme: str | None = None,
    ) -> None:
        """Pre-render display and inline LaTeX math outside code fences before parsing Markdown."""
        super().__init__(
            render_markdown_math(markup),
            code_theme=code_theme,
            justify=justify,
            style=style,
            hyperlinks=hyperlinks,
            inline_code_lexer=inline_code_lexer,
            inline_code_theme=inline_code_theme,
        )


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


CODE_SPAN_OR_FENCE_RE = re.compile(r"(````[\s\S]*?````|```[\s\S]*?```|`[^`\n]+`)")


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


LATEX_DISPLAY_DOLLAR_RE = re.compile(r"\$\$([\s\S]+?)\$\$")
LATEX_DISPLAY_BRACKET_RE = re.compile(r"\\\[([\s\S]+?)\\\]")
LATEX_INLINE_PAREN_RE = re.compile(r"\\\(([^\n]+?)\\\)")
LATEX_INLINE_DOLLAR_RE = re.compile(
    r"(?<!\\)(?<!\$)\$(?!\$)(?!\s)([^\n$]{1,180}?)(?<!\s)(?<!\\)\$(?![0-9$])"
)
PURE_CURRENCY_SPAN_RE = re.compile(r"^[0-9][0-9,]*(?:\.[0-9]+)?(?:\s*[A-Za-z]{0,4})?$")
CURRENCY_LEAD_PROSE_RE = re.compile(
    r"^[0-9][0-9,]*(?:\.[0-9]+)?[KMBkmb]?(?:\s+USD)?[\s，。、；：）)]"
)
COMPOUND_MATH_EXPR_RE = re.compile(r"[+\-=/ ]")
COMPACT_SCRIPT_TOKEN_RE = re.compile(r"^[^\s+\-=/(),]+$")
SIMPLE_ALNUM_TOKEN_RE = re.compile(r"^[A-Za-z0-9]+$")

MATHBB_MAP: dict[str, str] = {
    "C": "ℂ",
    "E": "𝔼",
    "F": "𝔽",
    "N": "ℕ",
    "P": "ℙ",
    "Q": "ℚ",
    "R": "ℝ",
    "Z": "ℤ",
}
SUPERSCRIPT_MAP = str.maketrans(
    "0123456789+-=()niT",
    "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱᵀ",
)
SUPERSCRIPT_CHARS = frozenset("0123456789+-=()niT")
SUBSCRIPT_MAP = str.maketrans(
    "0123456789+-=()aehijklmnoprstuvx",
    "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ",
)
SUBSCRIPT_CHARS = frozenset("0123456789+-=()aehijklmnoprstuvx")
COMBINING_ACCENTS: dict[str, str] = {
    "hat": "\u0302",
    "widehat": "\u0302",
    "bar": "\u0304",
    "overline": "\u0304",
    "tilde": "\u0303",
    "widetilde": "\u0303",
    "vec": "\u20d7",
    "dot": "\u0307",
}
TEXT_WRAPPER_COMMANDS = frozenset(
    {
        "text",
        "textbf",
        "textit",
        "textrm",
        "textsf",
        "texttt",
        "mathrm",
        "mathbf",
        "mathsf",
        "mathtt",
        "mathcal",
        "mathit",
        "operatorname",
    }
)
IGNORED_MODIFIER_COMMANDS = frozenset(
    {
        "left",
        "right",
        "middle",
        "big",
        "Big",
        "bigg",
        "Bigg",
        "bigl",
        "bigr",
        "Bigl",
        "Bigr",
        "biggl",
        "biggr",
        "limits",
        "nolimits",
        "displaystyle",
        "textstyle",
        "scriptstyle",
        "nonumber",
    }
)
NAMED_OPERATOR_COMMANDS = frozenset(
    {
        "arg",
        "cos",
        "cosh",
        "deg",
        "det",
        "dim",
        "exp",
        "gcd",
        "hom",
        "inf",
        "ker",
        "lg",
        "lim",
        "limsup",
        "liminf",
        "ln",
        "log",
        "max",
        "min",
        "Pr",
        "rank",
        "sin",
        "sinh",
        "sup",
        "tan",
        "tanh",
        "tr",
    }
)
LATEX_COMMAND_SYMBOLS: dict[str, str] = {
    # Greek lowercase & uppercase
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "ϑ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "varpi": "ϖ",
    "rho": "ρ",
    "varrho": "ϱ",
    "sigma": "σ",
    "varsigma": "ς",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Upsilon": "Υ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    "ell": "ℓ",
    "hbar": "ℏ",
    "partial": "∂",
    "nabla": "∇",
    "infty": "∞",
    "aleph": "ℵ",
    # Relations & comparisons
    "le": "≤",
    "leq": "≤",
    "leqslant": "≤",
    "ge": "≥",
    "geq": "≥",
    "geqslant": "≥",
    "ne": "≠",
    "neq": "≠",
    "approx": "≈",
    "sim": "~",
    "simeq": "≃",
    "cong": "≅",
    "equiv": "≡",
    "propto": "∝",
    "ll": "≪",
    "gg": "≫",
    "prec": "≺",
    "preceq": "⪯",
    "succ": "≻",
    "succeq": "⪰",
    "perp": "⊥",
    "parallel": "∥",
    "mid": "|",
    # Set & logic operators
    "in": "∈",
    "notin": "∉",
    "ni": "∋",
    "subset": "⊂",
    "subseteq": "⊆",
    "supset": "⊃",
    "supseteq": "⊇",
    "cup": "∪",
    "bigcup": "⋃",
    "cap": "∩",
    "bigcap": "⋂",
    "setminus": "∖",
    "emptyset": "∅",
    "varnothing": "∅",
    "forall": "∀",
    "exists": "∃",
    "nexists": "∄",
    "land": "∧",
    "wedge": "∧",
    "lor": "∨",
    "vee": "∨",
    "neg": "¬",
    "lnot": "¬",
    # Arithmetic & algebraic operators
    "times": "×",
    "cdot": "·",
    "div": "÷",
    "pm": "±",
    "mp": "∓",
    "oplus": "⊕",
    "bigoplus": "⨁",
    "otimes": "⊗",
    "bigotimes": "⨂",
    "odot": "⊙",
    "star": "⋆",
    "ast": "*",
    "circ": "∘",
    "bullet": "•",
    "dagger": "†",
    "ddagger": "‡",
    "top": "⊤",
    "bot": "⊥",
    "sum": "∑",
    "prod": "∏",
    "coprod": "∐",
    "int": "∫",
    "oint": "∮",
    # Delimiters, arrows & punctuation
    "langle": "⟨",
    "rangle": "⟩",
    "lfloor": "⌊",
    "rfloor": "⌋",
    "lceil": "⌈",
    "rceil": "⌉",
    "Vert": "‖",
    "vert": "|",
    "to": "→",
    "rightarrow": "→",
    "longrightarrow": "→",
    "leftarrow": "←",
    "longleftarrow": "←",
    "leftrightarrow": "↔",
    "mapsto": "↦",
    "longmapsto": "↦",
    "Rightarrow": "⇒",
    "implies": "⇒",
    "Leftarrow": "⇐",
    "impliedby": "⇐",
    "Leftrightarrow": "⇔",
    "iff": "⇔",
    "uparrow": "↑",
    "downarrow": "↓",
    "dots": "…",
    "ldots": "…",
    "cdots": "⋯",
    "vdots": "⋮",
    "ddots": "⋱",
    "quad": "  ",
    "qquad": "   ",
    "bmod": " mod ",
}


def extract_balanced_group(
    text: str, pos: int, open_ch: str = "{", close_ch: str = "}"
) -> tuple[str, int] | None:
    """Read a balanced `{...}` or `[...]` group at `pos`, returning `(inner_content, next_pos)`."""
    while pos < len(text) and text[pos] == " ":
        pos += 1
    if pos >= len(text) or text[pos] != open_ch:
        return None
    depth = 1
    idx = pos + 1
    start = idx
    while idx < len(text) and depth > 0:
        ch = text[idx]
        if ch == "\\" and idx + 1 < len(text):
            idx += 2
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return (text[start:idx], idx + 1)
        idx += 1
    return (text[start:], len(text))


def extract_script_atom(text: str, pos: int) -> tuple[str, int]:
    """Extract the argument of `^` or `_` starting at `pos` (`{...}`, `\\cmd`, or single char)."""
    if grouped := extract_balanced_group(text, pos):
        return (render_latex_math(grouped[0]), grouped[1])
    while pos < len(text) and text[pos] == " ":
        pos += 1
    if pos >= len(text):
        return ("", pos)
    if text[pos] == "\\":
        end = pos + 1
        if end < len(text) and text[end].isalpha():
            while end < len(text) and text[end].isalpha():
                end += 1
        elif end < len(text):
            end += 1
        return (render_latex_math(text[pos:end]), end)
    return (text[pos], pos + 1)


def format_superscript(rendered: str) -> str:
    """Format a rendered exponent using Unicode superscripts when complete, else `^token` / `^(expr)`."""
    val = rendered.strip()
    if not val:
        return ""
    if all(ch in SUPERSCRIPT_CHARS for ch in val):
        return val.translate(SUPERSCRIPT_MAP)
    if len(val) == 1 or COMPACT_SCRIPT_TOKEN_RE.match(val):
        return f"^{val}"
    return f"^({val})"


def format_subscript(rendered: str) -> str:
    """Format short numeric/index subscripts in Unicode (`c₀`, `B₂₁`, `xᵢ₊₁`), and word tags as `_eff`."""
    val = rendered.strip()
    if not val:
        return ""
    alpha_count = sum(1 for ch in val if ch.isalpha())
    if alpha_count <= 1 and all(ch in SUBSCRIPT_CHARS for ch in val):
        return val.translate(SUBSCRIPT_MAP)
    if len(val) == 1 or COMPACT_SCRIPT_TOKEN_RE.match(val):
        return f"_{val}"
    return f"_({val})"


def wrap_fraction_term(term: str) -> str:
    """Parenthesize compound numerators or denominators so inline `a/b` remains unambiguous."""
    cleaned = term.strip()
    if (
        len(cleaned) > 1
        and COMPOUND_MATH_EXPR_RE.search(cleaned)
        and not (cleaned.startswith("(") and cleaned.endswith(")"))
    ):
        return f"({cleaned})"
    return cleaned


def render_latex_math(expr: str) -> str:
    """Convert a LaTeX math expression into clean, monospace-aligned Unicode math text."""
    text = expr.replace("{,}", ",").strip()
    if not text:
        return ""
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch == "\\":
            if pos + 1 >= n:
                pos += 1
                continue
            nxt = text[pos + 1]
            if not nxt.isalpha():
                escaped = {
                    "{": "{",
                    "}": "}",
                    "%": "%",
                    "&": "&",
                    "_": "_",
                    "#": "#",
                    "$": "$",
                    "|": "‖",
                    ",": " ",
                    ";": " ",
                    ":": " ",
                    " ": " ",
                    "!": "",
                    "\\": "\n",
                }.get(nxt, nxt)
                out.append(escaped)
                pos += 2
                continue
            end = pos + 1
            while end < n and text[end].isalpha():
                end += 1
            cmd = text[pos + 1 : end]
            pos = end

            if cmd in ("begin", "end"):
                if env_grp := extract_balanced_group(text, pos):
                    pos = env_grp[1]
                continue
            if cmd in IGNORED_MODIFIER_COMMANDS:
                while pos < n and text[pos] == " ":
                    pos += 1
                continue
            if cmd in TEXT_WRAPPER_COMMANDS:
                if grp := extract_balanced_group(text, pos):
                    out.append(render_latex_math(grp[0]))
                    pos = grp[1]
                continue
            if cmd == "mathbb":
                if grp := extract_balanced_group(text, pos):
                    inner = render_latex_math(grp[0]).strip()
                    out.append(MATHBB_MAP.get(inner, inner))
                    pos = grp[1]
                continue
            if cmd in ("frac", "dfrac", "tfrac"):
                num_grp = extract_balanced_group(text, pos)
                if num_grp is not None:
                    den_grp = extract_balanced_group(text, num_grp[1])
                    if den_grp is not None:
                        num_s = wrap_fraction_term(render_latex_math(num_grp[0]))
                        den_s = wrap_fraction_term(render_latex_math(den_grp[0]))
                        frac_s = f"{num_s}/{den_s}"
                        next_idx = den_grp[1]
                        while next_idx < n and text[next_idx] == " ":
                            next_idx += 1
                        if next_idx < n and (text[next_idx].isalnum() or text[next_idx] == "("):
                            frac_s = f"({frac_s})"
                        out.append(frac_s)
                        pos = den_grp[1]
                        continue
            if cmd == "binom":
                top_grp = extract_balanced_group(text, pos)
                if top_grp is not None:
                    bot_grp = extract_balanced_group(text, top_grp[1])
                    if bot_grp is not None:
                        out.append(
                            f"C({render_latex_math(top_grp[0])}, {render_latex_math(bot_grp[0])})"
                        )
                        pos = bot_grp[1]
                        continue
            if cmd == "sqrt":
                deg_grp = extract_balanced_group(text, pos, "[", "]")
                arg_pos = deg_grp[1] if deg_grp is not None else pos
                if rad_grp := extract_balanced_group(text, arg_pos):
                    rad_s = render_latex_math(rad_grp[0]).strip()
                    prefix = (
                        f"{format_superscript(render_latex_math(deg_grp[0]))}√"
                        if deg_grp is not None
                        else "√"
                    )
                    if len(rad_s) <= 2 and SIMPLE_ALNUM_TOKEN_RE.match(rad_s):
                        out.append(f"{prefix}{rad_s}")
                    else:
                        out.append(f"{prefix}({rad_s})")
                    pos = rad_grp[1]
                    continue
            if cmd == "pmod" and (grp := extract_balanced_group(text, pos)):
                out.append(f" (mod {render_latex_math(grp[0]).strip()})")
                pos = grp[1]
                continue
            if (accent := COMBINING_ACCENTS.get(cmd)) and (
                grp := extract_balanced_group(text, pos)
            ):
                inner = render_latex_math(grp[0]).strip()
                if len(inner) == 1:
                    out.append(f"{inner}{accent}")
                elif inner:
                    out.append(f"{inner[0]}{accent}{inner[1:]}")
                pos = grp[1]
                continue
            if cmd in NAMED_OPERATOR_COMMANDS:
                if out and out[-1] and out[-1][-1].isalnum():
                    out.append(" ")
                out.append(cmd)
                if pos < n and text[pos].isalpha():
                    out.append(" ")
                continue
            if sym := LATEX_COMMAND_SYMBOLS.get(cmd):
                if sym.isalpha() and out and out[-1] and out[-1][-1].isalnum():
                    out.append(" ")
                out.append(sym)
                if pos < n and text[pos] == " ":
                    if pos + 1 < n and text[pos + 1] not in ")]},.;:^_ ":
                        out.append(" ")
                    pos += 1
                continue
            out.append(cmd)
            continue

        if ch == "^":
            atom, pos = extract_script_atom(text, pos + 1)
            out.append(format_superscript(atom))
            continue
        if ch == "_":
            atom, pos = extract_script_atom(text, pos + 1)
            out.append(format_subscript(atom))
            continue
        if ch == "{" and (grp := extract_balanced_group(text, pos)):
            out.append(render_latex_math(grp[0]))
            pos = grp[1]
            continue
        if ch == "&":
            out.append(" ")
            pos += 1
            continue
        out.append(ch)
        pos += 1

    rendered_lines = [" ".join(line.split()) for line in "".join(out).splitlines()]
    return "\n".join(line for line in rendered_lines if line)


def is_likely_math_dollar_span(expr: str) -> bool:
    """Distinguish `$math$` spans from accidental prose between two USD `$1,000` amounts."""
    stripped = expr.strip()
    if not stripped or expr[0].isspace() or expr[-1].isspace():
        return False
    if PURE_CURRENCY_SPAN_RE.match(stripped):
        return False
    if CURRENCY_LEAD_PROSE_RE.match(stripped) and any(
        "\u4e00" <= ch <= "\u9fff" for ch in stripped
    ):
        return False
    return not (
        stripped[0].isdigit()
        and not any(
            tok in stripped for tok in ("\\", "^", "_", "=", "<", ">", "+", "-", "*", "/", "%")
        )
    )


def render_markdown_math(source: str) -> str:
    """Render display (`$$...$$`, `\\[...\\]`) and inline (`$...$`, `\\(...\\)`) math outside code spans."""
    if not source or ("$" not in source and "\\" not in source):
        return source

    def convert_chunk(chunk: str) -> str:
        def replace_display(match: re.Match[str]) -> str:
            rendered = render_latex_math(match.group(1))
            if not rendered:
                return ""
            quoted = "\n".join(f"> {line}" for line in rendered.splitlines())
            return f"\n\n{quoted}\n\n"

        updated = LATEX_DISPLAY_DOLLAR_RE.sub(replace_display, chunk)
        updated = LATEX_DISPLAY_BRACKET_RE.sub(replace_display, updated)
        updated = LATEX_INLINE_PAREN_RE.sub(lambda m: render_latex_math(m.group(1)), updated)

        def replace_inline_dollar(match: re.Match[str]) -> str:
            inner = match.group(1)
            if inner is None or not is_likely_math_dollar_span(inner):
                return match.group(0)
            return render_latex_math(inner)

        return LATEX_INLINE_DOLLAR_RE.sub(replace_inline_dollar, updated)

    parts = CODE_SPAN_OR_FENCE_RE.split(source)
    return "".join(
        chunk if idx % 2 == 1 else convert_chunk(chunk) for idx, chunk in enumerate(parts)
    )


MARKDOWN_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\([^()\n]+\)")
MARKDOWN_EMPH_RE = re.compile(r"(\*\*|__)(.+?)\1")
INLINE_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")


def clean_inline_latex(text: str) -> str:
    """Convert inline and display LaTeX math in titles or single-line summaries into Unicode."""
    if "$" not in text and "\\" not in text:
        return text
    return " ".join(render_markdown_math(text).replace("\n> ", " ").split())


def format_inline_code_title(
    title: str,
    *,
    base_style: Style,
    code_style: Style | None = None,
) -> Text:
    """Format an inline title, converting `$...$` math and styling `` `code` `` spans cleanly."""
    cleaned = clean_inline_latex(MARKDOWN_EMPH_RE.sub(r"\2", MARKDOWN_LINK_RE.sub(r"\1", title)))
    out = Text()
    effective_code_style = code_style or base_style
    pos = 0
    for match in INLINE_CODE_SPAN_RE.finditer(cleaned):
        if match.start() > pos:
            out.append(cleaned[pos : match.start()], style=base_style)
        out.append(match.group(1), style=effective_code_style)
        pos = match.end()
    if pos < len(cleaned):
        out.append(cleaned[pos:], style=base_style)
    return out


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


def format_metric_column_header(
    metric: str,
    short_unit: str,
    arrow: str,
    *,
    is_zh: bool = False,
) -> str:
    """Format a clean <=2-line benchmark column header (`输出吞吐量\\n(tok/s) ↑`)."""
    from forersi.reporting.chart_layout import localize_metric_identifier

    unit_suffix = f"({short_unit}) {arrow}" if short_unit else arrow
    cleaned = metric.strip()
    if is_zh:
        zh_title = localize_metric_identifier(cleaned, is_zh=True)
        return f"{zh_title}\n{unit_suffix}"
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
    if (
        isinstance(renderable, Text)
        and "\n" not in renderable.plain
        and renderable.cell_len <= width
    ):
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
