# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Selectable Rich/Textual detail surfaces, ANSI/truecolor TUI themes, action pills, and safe file previews."""

from __future__ import annotations

import os
import re
import unicodedata
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar, Protocol, cast

from rich.cells import cell_len, chop_cells
from rich.console import (
    Console,
    ConsoleOptions,
    Group,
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
from textual.app import App
from textual.containers import Vertical
from textual.content import Content
from textual.geometry import Size
from textual.selection import Selection
from textual.theme import Theme
from textual.widgets import Static

from forersi.config import WorkflowConfig
from forersi.ui.tui.work_progress.i18n import COLOR_BLUE
from forersi.utils.math_text import (
    CODE_SPAN_OR_FENCE_RE,
    clean_inline_latex,
    render_latex_math,
    render_markdown_math,
)

__all__ = [
    "FORERSI_ANSI_DARK_THEME",
    "FORERSI_ANSI_LIGHT_THEME",
    "PROSE_MAX_WIDTH",
    "TABLE_MAX_WIDTH",
    "WORK_PROGRESS_APP_CSS",
    "CleanCodeBlock",
    "CleanHeading",
    "CleanMarkdown",
    "CleanParagraph",
    "DisclosureBody",
    "MaxWidthBlock",
    "OverviewNoteBlock",
    "ProgressDivider",
    "ProgressPanels",
    "ProseText",
    "SelectableBody",
    "SplitPanelHost",
    "clean_goal_display",
    "clean_inline_latex",
    "client_light_marker_signature",
    "display_cell_len",
    "divide_cjk_line",
    "format_action_button",
    "format_inline_code_title",
    "format_inline_disclosure_button",
    "format_overview_number",
    "install_forersi_ansi_themes",
    "normalize_prose_markdown",
    "read_client_light_signal",
    "read_companion_preview",
    "read_document",
    "render_latex_math",
    "render_markdown_math",
    "renderable_to_selectable_text",
    "resolve_tui_theme_config",
    "section_heading",
    "set_active_syntax_light_theme",
    "split_balanced_chunks",
    "split_markdown_h2_sections",
    "strip_markdown_inline",
    "summarize_goal_preview",
    "summarize_lead_text",
    "syntax_theme_for_light",
    "with_forersi_css_variables",
]

PROSE_MAX_WIDTH = 108
TABLE_MAX_WIDTH = 116
CLIENT_LIGHT_FILENAME = ".client-light"
FORERSI_ANSI_DARK_THEME = "forersi-ansi-dark"
FORERSI_ANSI_LIGHT_THEME = "forersi-ansi-light"
ANSI_THEME_ALIASES: dict[str, str] = {
    "ansi-dark": FORERSI_ANSI_DARK_THEME,
    "ansi-light": FORERSI_ANSI_LIGHT_THEME,
    FORERSI_ANSI_DARK_THEME: FORERSI_ANSI_DARK_THEME,
    FORERSI_ANSI_LIGHT_THEME: FORERSI_ANSI_LIGHT_THEME,
}
ACTIVE_SYNTAX_LIGHT_THEME = False

_CJK_RANGES = r"\u2e80-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af"
_CJK_OPEN_PUNCT = r"（《【「『“‘"
_OPEN_PUNCT = rf"{_CJK_OPEN_PUNCT}("
_CLOSE_PUNCT = r"，。、；：！？）》】」』”’…)\]"
_NON_CJK_CORE = rf"[^ \t\r\n\f\v\u00a0{_CJK_RANGES}{_CJK_OPEN_PUNCT}]+"
_NON_CJK_WORD = rf"[{_CJK_OPEN_PUNCT}]*{_NON_CJK_CORE}"
CJK_WORD_UNIT_RE = re.compile(
    rf"[ \t\r\n\f\v]*(?:"
    rf"[{_OPEN_PUNCT}]*[{_CJK_RANGES}]{{1,6}}\u00a0{_NON_CJK_WORD}(?:\u00a0(?:{_NON_CJK_WORD}|[{_OPEN_PUNCT}]*[{_CJK_RANGES}]))*[{_CLOSE_PUNCT}]*"
    rf"|"
    rf"[{_OPEN_PUNCT}]*[{_CJK_RANGES}][{_CLOSE_PUNCT}—·]*"
    rf"|"
    rf"{_NON_CJK_WORD}(?:\u00a0(?:{_NON_CJK_WORD}|[{_OPEN_PUNCT}]*[{_CJK_RANGES}]))*[{_CLOSE_PUNCT}]*"
    rf"|"
    rf"[{_CJK_OPEN_PUNCT}\u00a0]+"
    rf")[ \t\r\n\f\v]*"
)
_TOKEN_BREAK_DELIMS = frozenset("/-_?&=:#+~")
_CLOSING_PUNCT_CHARS = frozenset(").,:;!?]}`'\"，。、；：！？）》】」』”’…")
MARKDOWN_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\([^()\n]+\)")
MARKDOWN_EMPH_RE = re.compile(r"(\*\*|__)(.+?)\1")
INLINE_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")

WORK_PROGRESS_APP_CSS = """
Screen { background: $background; color: $text; }
Screen *:disabled, Screen *:disabled:can-focus {
    opacity: 1 !important;
    text-opacity: 1 !important;
}
Screen > .screen--selection { background: #dbeafe; color: #1e3a8a; }
Screen * {
    scrollbar-size: 1 1;
    scrollbar-background: $background;
    scrollbar-background-hover: $background;
    scrollbar-background-active: $background;
    scrollbar-color: $text-muted;
    scrollbar-color-hover: #2f6fed;
    scrollbar-color-active: #2f6fed;
    link-style: none;
    link-background: transparent;
    link-background-hover: transparent;
    link-color-hover: #2f6fed;
    link-style-hover: underline;
}
Screen Input {
    scrollbar-size-horizontal: 0;
}
Tooltip, Tooltip:ansi, Toast, Toast:ansi {
    background: $surface;
    color: $surface-text;
    border: round #64748b;
    padding: 0 1;
}
ToastRack, ToastRack:ansi {
    background: transparent;
}
#masthead { height: 2; padding: 0 2; }
#graph-tabs { height: 2; width: auto; }
#graph-tabs > #tabs-scroll,
#graph-tabs #tabs-list-bar,
#graph-tabs #tabs-list { width: auto; min-width: 0; }
#graph-tabs Underline { width: 100%; }
#session-status { width: 1fr; min-width: 0; height: 1; padding: 0; content-align: right top; text-wrap: nowrap; text-overflow: ellipsis; }
#session-status-bar { width: 100%; height: 1; padding: 0 1; content-align: left top; text-wrap: nowrap; text-overflow: ellipsis; }
#session-cost { width: auto; height: 1; padding: 0 0 0 1; text-wrap: nowrap; }
#toggle-details,
#toggle-details:hover,
#toggle-details.-active,
#toggle-details:focus,
#graph-zoom > Button,
#graph-zoom > Button:hover,
#graph-zoom > Button:focus,
#graph-zoom > Button.-active {
    height: 1;
    min-height: 1;
    border: none !important;
    background: $background !important;
    tint: transparent;
    text-style: bold !important;
}
#graph-zoom { width: auto; height: 1; padding: 0 1; }
#graph-zoom > Button { width: 5; min-width: 5; margin-left: 1; padding: 0; color: $text; }
#graph-zoom > #graph-zoom-reset { width: 8; min-width: 8; color: #2f6fed; }
#toggle-details { width: auto; min-width: 5; margin-right: 2; padding: 0; color: #2f6fed; }
#toggle-details:hover, #graph-zoom > Button:hover {
    background: $background !important;
    color: #2f6fed !important;
}
#graph-zoom > Button:disabled,
#graph-zoom > Button:disabled:hover,
#graph-zoom > Button:disabled:focus {
    height: 1;
    min-height: 1;
    border: none !important;
    background: $background !important;
    color: $text-disabled !important;
    tint: transparent;
    text-style: dim !important;
}
#pause-bar {
    layout: horizontal;
    height: auto;
    margin: 0 2 1 2;
    padding: 0;
    background: $background;
    color: $text;
    align-vertical: middle;
}
#pause-bar.-stacked { layout: vertical; }
#pause-bar-text {
    width: 1fr;
    min-width: 0;
    height: 1;
    color: $text;
    content-align: left middle;
    text-wrap: nowrap;
    text-overflow: ellipsis;
}
#pause-bar.-stacked > #pause-bar-text { width: 100%; }
#pause-bar-actions { width: auto; height: 1; align-vertical: middle; }
#pause-bar.-stacked > #pause-bar-actions { width: 100%; align-horizontal: right; }
#pause-bar-actions > Button,
#pause-bar-actions > Button:hover,
#pause-bar-actions > Button:focus,
#pause-bar-actions > Button.-active {
    width: auto;
    min-width: 0;
    height: 1;
    min-height: 1;
    margin-left: 1;
    padding: 0;
    border: none !important;
    tint: transparent;
    text-style: bold !important;
}
#pause-btn-primary { background: #2563eb !important; color: #ffffff !important; }
#pause-btn-primary:hover, #pause-btn-primary:focus, #pause-btn-primary.-active {
    background: #1d4ed8 !important;
    color: #ffffff !important;
}
.pause-secondary-btn { background: $background !important; color: $text-muted !important; }
#pause-btn-details { color: #2f6fed !important; }
.pause-secondary-btn:hover, .pause-secondary-btn:focus, .pause-secondary-btn.-active,
#pause-btn-details:hover, #pause-btn-details:focus, #pause-btn-details.-active {
    background: $background !important;
    color: #2f6fed !important;
}
#progress-panels { height: 1fr; }
#graphs { height: 1fr; padding: 0 2; overflow: hidden; }
#details { height: 1fr; }
#empty { height: 1fr; width: 1fr; content-align: left middle; color: $text-muted; }
#panel-divider { height: 1; }
#resize-handle { height: 1; width: 1fr; color: $text-muted; }
#resize-handle:hover, #resize-handle.-dragging { color: #2f6fed; }
#detail-bar { height: 2; padding: 0 2; }
#detail-tabs { height: 2; width: 1fr; }
#detail-switcher { height: 1fr; }
.detail-pane { height: 1fr; padding: 1 2; }
Tab { height: 1; padding: 0 1; background: $background; }
Tab:hover { color: #2f6fed; background: $background; }
Tab.-active, #detail-tabs:focus .-active, #graph-tabs:focus .-active {
    color: #2f6fed;
    background: $background;
    text-style: bold;
}
#detail-tabs .underline--bar, #detail-tabs:focus .underline--bar,
#graph-tabs .underline--bar, #graph-tabs:focus .underline--bar {
    color: #2f6fed;
    background: $background;
}
"""


class SelectableBody(Static):
    """Width-aware Rich renderable surface supporting mouse text selection and `@click` actions."""

    def __init__(self, *, id: str | None = None) -> None:
        """Initialize an empty selectable body widget."""
        super().__init__(id=id, markup=False)
        self.raw_renderable: RenderableType = Text("")
        self.cache_token: int | None = None
        self.cached_width: int = -1
        self.cached_lines: int = 1
        self.cached_visual: Content | None = None
        self.action_lines: dict[str, int] = {}
        self.visual_cache: dict[tuple[int, int, bool], tuple[Content, int, dict[str, int]]] = {}

    @property
    def link_style(self) -> Style:
        """Preserve each `@click` span's own semantic foreground color without `$link-color` gray override."""
        return self.styles.link_style

    def set_renderable(
        self,
        renderable: RenderableType,
        *,
        cache_token: int | None = None,
    ) -> None:
        """Store `renderable`, retaining bounded LRU visual strips when `cache_token` is provided."""
        self.raw_renderable = renderable
        self.cache_token = cache_token
        self.cached_width = -1
        self.cached_visual = None
        self.action_lines = {}
        if cache_token is None:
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
        """Render `self.raw_renderable` into a `Content` visual at `width`, caching recent states."""
        target_width = max(20, width)
        token_key = -id(self.raw_renderable) if self.cache_token is None else self.cache_token
        cache_key = (token_key, target_width, ACTIVE_SYNTAX_LIGHT_THEME)
        hit = self.visual_cache.get(cache_key)
        if hit is not None:
            self.visual_cache[cache_key] = self.visual_cache.pop(cache_key)
            self.cached_visual, self.cached_lines, self.action_lines = hit
            self.cached_width = target_width
            return self.cached_visual
        rendered = renderable_to_selectable_text(
            self.app.console, self.raw_renderable, target_width
        )
        action_lines: dict[str, int] = {}
        for span in rendered.spans:
            if isinstance(span.style, Style):
                click_act = span.style.meta.get("@click")
                if isinstance(click_act, str) and click_act not in action_lines:
                    action_lines[click_act] = rendered.plain.count("\n", 0, span.start)
        line_count = rendered.plain.count("\n") + 1
        visual = Content.from_rich_text(rendered, console=self.app.console)
        if len(self.visual_cache) >= 10:
            self.visual_cache.pop(next(iter(self.visual_cache)))
        self.visual_cache[cache_key] = (visual, line_count, action_lines)
        self.cached_width = target_width
        self.cached_lines = line_count
        self.cached_visual = visual
        self.action_lines = action_lines
        return visual

    def find_action_line(self, action: str) -> int | None:
        """Return the 0-based wrapped line offset of `@click` `action` at the active body width."""
        width = self.content_size.width or max(20, self.app.size.width - 4)
        self.ensure_visual(width)
        return self.action_lines.get(action)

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
        self._selectable_cache: tuple[int, bool, list[Text]] | None = None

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
        self._selectable_cache: tuple[int, bool, list[Text]] | None = None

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
        full_key = (
            (*self.cache_key, inner_width, ACTIVE_SYNTAX_LIGHT_THEME)
            if self.cache_key is not None
            else None
        )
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
            theme=syntax_theme_for_light(ACTIVE_SYNTAX_LIGHT_THEME),
            word_wrap=True,
            background_color="default",
        )
        rail = Segment("  │ ", Style(dim=True))
        newline = Segment.line()
        for line in console.render_lines(syntax, options.update_width(inner_width), pad=False):
            yield rail
            yield from line
            yield newline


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


class SplitPanelHost(Protocol):
    """Split-panel resize callbacks implemented by `WorkProgressApp`."""

    def begin_split_drag(self) -> None:
        """Suspend overlays while dragging `ProgressDivider`."""
        ...

    def end_split_drag(self) -> None:
        """Restore overlays once `ProgressDivider` dragging ends."""
        ...

    def resize_panels(self, screen_y: int) -> None:
        """Update upper/lower panel split from mouse `screen_y`."""
        ...

    def apply_split(self) -> None:
        """Reapply current upper/lower split heights after container resize."""
        ...


class ProgressDivider(Static):
    """Draggable horizontal `─` rule separating `#graphs` and `#details`."""

    ALLOW_SELECT = False

    def __init__(self) -> None:
        """Initialize the divider handle in its non-dragging state."""
        super().__init__(id="resize-handle")
        self.dragging = False
        self.hovered = False

    @property
    def split_host(self) -> SplitPanelHost:
        """Return the owning `SplitPanelHost` (`WorkProgressApp`) instance."""
        return cast("SplitPanelHost", self.app)

    def render(self) -> Text:
        """Fill the divider width with horizontal box-drawing characters (`━` when hovered/dragging)."""
        glyph = "━" if (self.hovered or self.dragging) and not self.disabled else "─"
        return Text(glyph * self.size.width)

    def on_enter(self) -> None:
        """Highlight with a bold rule as soon as the pointer enters the divider row."""
        if not self.hovered:
            self.hovered = True
            self.refresh()

    def on_leave(self) -> None:
        """Restore the resting hairline rule when the pointer leaves and is not dragging."""
        if self.hovered:
            self.hovered = False
            self.refresh()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        """Begin mouse-capture resizing when left-clicked."""
        if event.button == 1 and not self.disabled:
            self.dragging = True
            self.add_class("-dragging")
            self.split_host.begin_split_drag()
            self.capture_mouse()
            self.refresh()
            event.stop()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        """Update panel heights continuously while dragging."""
        if self.dragging:
            self.split_host.resize_panels(event.screen_offset.y)
            event.stop()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        """Commit the final split position and release mouse capture."""
        if self.dragging:
            self.dragging = False
            self.remove_class("-dragging")
            self.split_host.resize_panels(event.screen_offset.y)
            self.release_mouse()
            self.split_host.end_split_drag()
            self.refresh()
            event.stop()

    def on_mouse_release(self, _event: events.MouseRelease) -> None:
        """Clear drag styling cleanly if mouse capture is released externally."""
        if self.dragging:
            self.dragging = False
            self.remove_class("-dragging")
            self.split_host.end_split_drag()
            self.refresh()


class ProgressPanels(Vertical):
    """Vertical split container reapplying `SplitPanelHost.apply_split()` on terminal resize."""

    def on_resize(self) -> None:
        """Recompute upper-graph and lower-detail heights whenever the pane dimensions change."""
        cast("SplitPanelHost", self.app).apply_split()


def install_forersi_ansi_themes(app: App[Any]) -> None:
    """Register ANSI-background themes (`Screen` `ansi_default`) with crisp dark/light `$surface` & `$panel` fills."""
    app.register_theme(
        Theme(
            name=FORERSI_ANSI_DARK_THEME,
            primary="#2f6fed",
            secondary="#0ea5e9",
            warning="#f59e0b",
            error="#e11d48",
            success="#10b981",
            accent="#22c55e",
            foreground="ansi_default",
            background="ansi_default",
            surface="#1e2430",
            panel="#283244",
            dark=True,
            variables={
                "text": "ansi_default",
                "text-muted": "#94a3b8",
                "text-disabled": "#64748b",
                "surface-text": "#f1f5f9",
            },
        )
    )
    app.register_theme(
        Theme(
            name=FORERSI_ANSI_LIGHT_THEME,
            primary="#2563eb",
            secondary="#0284c7",
            warning="#b45309",
            error="#be123c",
            success="#047857",
            accent="#059669",
            foreground="#0f172a",
            background="#f8fafc",
            surface="#e6ebf2",
            panel="#d8e0ec",
            dark=False,
            variables={
                "text": "#0f172a",
                "text-muted": "#475569",
                "text-disabled": "#94a3b8",
            },
        )
    )


def with_forersi_css_variables(variables: dict[str, str]) -> dict[str, str]:
    """Provide theme-aware defaults for ForeRSI CSS variables across built-in Textual themes."""
    variables.setdefault("surface-text", variables.get("text", "ansi_default"))
    return variables


def resolve_tui_theme_config(
    session_directory: Path | None = None,
    *,
    trust_client_light: bool = True,
) -> tuple[bool, str]:
    """Resolve `(ansi_color, theme_name)` from `TEXTUAL_THEME`, live `.client-light`, or `COLORFGBG`."""
    env_theme = (os.environ.get("TEXTUAL_THEME") or "").strip()
    if env_theme:
        mapped = ANSI_THEME_ALIASES.get(env_theme, env_theme)
        return mapped in (FORERSI_ANSI_DARK_THEME, FORERSI_ANSI_LIGHT_THEME), mapped
    if trust_client_light:
        client_light = read_client_light_signal(session_directory)
        if client_light is not None:
            return True, (FORERSI_ANSI_LIGHT_THEME if client_light else FORERSI_ANSI_DARK_THEME)
    colorfgbg = (os.environ.get("COLORFGBG") or "").strip()
    if ";" in colorfgbg and colorfgbg.rsplit(";", 1)[-1].strip() in ("7", "15"):
        return True, FORERSI_ANSI_LIGHT_THEME
    return True, FORERSI_ANSI_DARK_THEME


def _resolve_client_light_marker(session_directory: Path | None) -> Path | None:
    """Locate `<root_session>/runtime/.client-light` walking upward out of `subworkflows/`."""
    if session_directory is None:
        return None
    current = session_directory.resolve()
    candidates = [current]
    while current.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
        current = current.parent.parent
        candidates.append(current)
    for root_dir in candidates:
        marker = root_dir / WorkflowConfig.RUNTIME_DIR_NAME / CLIENT_LIGHT_FILENAME
        with suppress(OSError):
            if marker.is_file():
                return marker
    return None


def client_light_marker_signature(session_directory: Path | None) -> tuple[int, int] | None:
    """Return `(mtime_ns, size)` for `.client-light` so offline viewers detect live writes only."""
    marker = _resolve_client_light_marker(session_directory)
    if marker is None:
        return None
    with suppress(OSError):
        st = marker.stat()
        return (st.st_mtime_ns, st.st_size)
    return None


def read_client_light_signal(session_directory: Path | None) -> bool | None:
    """Read `<root_session>/runtime/.client-light` synced by `forersi-terminal`, or `None` when absent."""
    marker = _resolve_client_light_marker(session_directory)
    if marker is None:
        return None
    with suppress(OSError, UnicodeError):
        raw = marker.read_text(encoding="utf-8", errors="ignore").strip()
        if raw == "1":
            return True
        if raw == "0":
            return False
    return None


def set_active_syntax_light_theme(light_theme: bool) -> None:
    """Sync the active dark/light syntax palette used by Rich `CleanCodeBlock` renders."""
    global ACTIVE_SYNTAX_LIGHT_THEME
    ACTIVE_SYNTAX_LIGHT_THEME = bool(light_theme)


def syntax_theme_for_light(light_theme: bool) -> str:
    """Return the Rich `Syntax` ANSI theme matching `light_theme`."""
    return "ansi_light" if light_theme else "ansi_dark"


def format_action_button(
    label: str,
    *,
    action: str,
    color: str = COLOR_BLUE,
) -> Text:
    """Build a crisp transparent `[label]` clickable Rich action pill with semantic foreground color."""
    return Text(
        f"[{label.strip()}]",
        style=Style(color=color, bold=True, meta={"@click": action}),
        no_wrap=True,
    )


def format_inline_disclosure_button(
    *,
    expanded: bool,
    expand_label: str,
    collapse_label: str,
    action: str,
    color: str = COLOR_BLUE,
) -> Text:
    """Build a unified inline disclosure pill (`[▸ Expand]` collapsed vs `[▾ Collapse]` expanded)."""
    glyph = "▾" if expanded else "▸"
    label = (
        "\u00a0".join(collapse_label.split()) if expanded else "\u00a0".join(expand_label.split())
    )
    return format_action_button(
        f"{glyph}\u00a0{label}",
        action=action,
        color=color,
    )


def _fold_overlong_token(token: str, width: int) -> list[str]:
    """Split an unspaced path or URL across `width` cells without orphan closing punctuation."""
    if width <= 4:
        return chop_cells(token, width=width)
    chunks: list[str] = []
    rem = token
    min_delim_cells = max(4, width // 2)
    while cell_len(rem.rstrip(" \t\r\n\f\v")) > width:
        first_chunk = chop_cells(rem, width=width)[0]
        hard_idx = max(1, len(first_chunk))
        best_delim_idx = 0
        for idx in range(hard_idx, 1, -1):
            if rem[idx - 1] not in _TOKEN_BREAK_DELIMS:
                continue
            if cell_len(rem[:idx]) < min_delim_cells:
                break
            tail = rem[idx:].lstrip(" \t\r\n\f\v")
            if tail and tail[0] not in _CLOSING_PUNCT_CHARS:
                best_delim_idx = idx
                break
        if best_delim_idx > 0:
            cut_idx = best_delim_idx
        else:
            cut_idx = hard_idx
            min_pull_idx = max(1, hard_idx - 4)
            while cut_idx > min_pull_idx:
                tail = rem[cut_idx:].rstrip(" \t\r\n\f\v")
                tail_core = tail.rstrip("".join(_CLOSING_PUNCT_CHARS))
                if tail and (tail[0] in _CLOSING_PUNCT_CHARS or cell_len(tail_core) < 2):
                    cut_idx -= 1
                    continue
                break
        chunks.append(rem[:cut_idx])
        rem = rem[cut_idx:]
    if rem:
        chunks.append(rem)
    return chunks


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
        stripped_len = cell_len(token.rstrip(" \t\r\n\f\v"))
        full_len = cell_len(token)
        if cell_offset + stripped_len <= width:
            cell_offset += full_len
            continue
        if stripped_len > width:
            if fold:
                if cell_offset and start:
                    breaks.append(start)
                chunks = _fold_overlong_token(token, width)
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


def renderable_to_selectable_text(
    console: Console,
    renderable: RenderableType,
    width: int,
) -> Text:
    """Flatten `renderable` at `width` into a `rich.text.Text` preserving styles and `@click` meta."""
    eff_width = max(20, width)
    if (
        isinstance(renderable, Text)
        and "\n" not in renderable.plain
        and renderable.cell_len <= eff_width
    ):
        return renderable if renderable.plain else Text(" ", no_wrap=True)
    if isinstance(renderable, Group):
        pieces: list[Text] = []
        opts = console.options.update_width(eff_width)
        for child in renderable.renderables:
            if isinstance(child, Text) and "\n" not in child.plain and child.cell_len <= eff_width:
                pieces.append(child if child.plain else Text(" ", no_wrap=True))
                continue
            cached_sel = getattr(child, "_selectable_cache", None)
            if (
                cached_sel is not None
                and cached_sel[0] == eff_width
                and cached_sel[1] == ACTIVE_SYNTAX_LIGHT_THEME
            ):
                pieces.extend(cached_sel[2])
                continue
            child_rows: list[Text] = []
            for segments in console.render_lines(child, opts, pad=False):
                row = Text(no_wrap=True)
                wrote = False
                for seg in segments:
                    if not seg.control and seg.text:
                        wrote = True
                        row.append(seg.text, style=seg.style)
                if not wrote:
                    row.append(" ")
                child_rows.append(row)
            if isinstance(child, (MaxWidthBlock, OverviewNoteBlock)):
                child._selectable_cache = (eff_width, ACTIVE_SYNTAX_LIGHT_THEME, child_rows)
            pieces.extend(child_rows)
        return Text("\n", no_wrap=True).join(pieces) if pieces else Text(" ", no_wrap=True)
    lines = console.render_lines(renderable, console.options.update_width(eff_width), pad=False)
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
