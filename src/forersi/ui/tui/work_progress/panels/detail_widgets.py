# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Selectable Rich/Textual detail surfaces, ANSI/truecolor TUI themes, CSS, and file previews."""

from __future__ import annotations

import os
import re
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

# Wheel-safe stylesheet using strictly Textual's 7 standard theme variables.
WORK_PROGRESS_APP_CSS = """
Screen { background: $background; color: $text; }
Screen *:disabled, Screen *:disabled:can-focus { opacity: 1 !important; text-opacity: 1 !important; }
Screen > .screen--selection { background: #dbeafe; color: #1e3a8a; }
Screen * { scrollbar-size: 1 1; scrollbar-background: $background; scrollbar-background-hover: $background; scrollbar-background-active: $background; scrollbar-color: $text-muted; scrollbar-color-hover: #2f6fed; scrollbar-color-active: #2f6fed; link-style: none; link-background: transparent; link-background-hover: transparent; link-color-hover: #2f6fed; link-style-hover: underline; }
Screen Input { scrollbar-size-horizontal: 0; }
Tooltip, Tooltip:ansi, Toast, Toast:ansi { background: $surface; color: $text; border: round #64748b; padding: 0 1; }
ToastRack, ToastRack:ansi { background: transparent; }
#masthead { height: 2; padding: 0 2; }
#graph-tabs { height: 2; width: auto; }
#graph-tabs > #tabs-scroll, #graph-tabs #tabs-list-bar, #graph-tabs #tabs-list { width: auto; min-width: 0; }
#graph-tabs Underline { width: 100%; }
#session-status { width: 1fr; min-width: 0; height: 1; padding: 0; content-align: right top; text-wrap: nowrap; text-overflow: ellipsis; }
#session-status-bar { width: 100%; height: 1; padding: 0 1; content-align: left top; text-wrap: nowrap; text-overflow: ellipsis; }
#session-cost { width: auto; height: 1; padding: 0 0 0 1; text-wrap: nowrap; }
#toggle-details, #toggle-details:hover, #toggle-details.-active, #toggle-details:focus, #graph-zoom > Button, #graph-zoom > Button:hover, #graph-zoom > Button:focus, #graph-zoom > Button.-active { height: 1; min-height: 1; border: none !important; background: $background !important; tint: transparent; text-style: bold !important; }
#graph-zoom { width: auto; height: 1; padding: 0 1; }
#graph-zoom > Button { width: 5; min-width: 5; margin-left: 1; padding: 0; color: $text; }
#graph-zoom > #graph-zoom-reset { width: 8; min-width: 8; color: #2f6fed; }
#toggle-details { width: auto; min-width: 5; margin-right: 2; padding: 0; color: #2f6fed; }
#toggle-details:hover, #graph-zoom > Button:hover { background: $background !important; color: #2f6fed !important; }
#graph-zoom > Button:disabled, #graph-zoom > Button:disabled:hover, #graph-zoom > Button:disabled:focus { height: 1; min-height: 1; border: none !important; background: $background !important; color: $text-disabled !important; tint: transparent; text-style: dim !important; }
#pause-bar { layout: horizontal; height: auto; margin: 0 2 1 2; padding: 0; background: $background; color: $text; align-vertical: middle; }
#pause-bar.-stacked { layout: vertical; }
#pause-bar-text { width: 1fr; min-width: 0; height: 1; color: $text; content-align: left middle; text-wrap: nowrap; text-overflow: ellipsis; }
#pause-bar.-stacked > #pause-bar-text { width: 100%; }
#pause-bar-actions { width: auto; height: 1; align-vertical: middle; }
#pause-bar.-stacked > #pause-bar-actions { width: 100%; align-horizontal: right; }
#pause-bar-actions > Button, #pause-bar-actions > Button:hover, #pause-bar-actions > Button:focus, #pause-bar-actions > Button.-active { width: auto; min-width: 0; height: 1; min-height: 1; margin-left: 1; padding: 0; border: none !important; tint: transparent; text-style: bold !important; }
#pause-btn-primary { background: #2563eb !important; color: #ffffff !important; }
#pause-btn-primary:hover, #pause-btn-primary:focus, #pause-btn-primary.-active { background: #1d4ed8 !important; color: #ffffff !important; }
.pause-secondary-btn { background: $background !important; color: $text-muted !important; }
#pause-btn-details { color: #2f6fed !important; }
.pause-secondary-btn:hover, .pause-secondary-btn:focus, .pause-secondary-btn.-active, #pause-btn-details:hover, #pause-btn-details:focus, #pause-btn-details.-active { background: $background !important; color: #2f6fed !important; }
#progress-panels, #details, #detail-switcher { height: 1fr; }
#graphs { height: 1fr; padding: 0 2; overflow: hidden; }
#empty { height: 1fr; width: 1fr; content-align: left middle; color: $text-muted; }
#panel-divider { height: 1; }
#resize-handle { height: 1; width: 1fr; color: $text-muted; }
#resize-handle:hover, #resize-handle.-dragging { color: #2f6fed; }
#detail-bar { height: 2; padding: 0 2; }
#detail-tabs { height: 2; width: 1fr; }
.detail-pane { height: 1fr; padding: 1 2; }
Tab { height: 1; padding: 0 1; background: $background; }
Tab:hover { color: #2f6fed; background: $background; }
Tab.-active, #detail-tabs:focus .-active, #graph-tabs:focus .-active { color: #2f6fed; background: $background; text-style: bold; }
#detail-tabs .underline--bar, #detail-tabs:focus .underline--bar, #graph-tabs .underline--bar, #graph-tabs:focus .underline--bar { color: #2f6fed; background: $background; }
"""

_CJK = r"\u2e80-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af"
_CJK_OPEN = r"（《【「『“‘"
_OPEN, _CLOSE = rf"{_CJK_OPEN}(", r"，。、；：！？）》】」』”’…)\]"
_NON_CJK = rf"[{_CJK_OPEN}]*[^ \t\r\n\f\v\u00a0{_CJK}{_CJK_OPEN}]+"
CJK_WORD_UNIT_RE = re.compile(
    rf"[ \t\r\n\f\v]*(?:[{_OPEN}]*[{_CJK}]{{1,6}}\u00a0{_NON_CJK}(?:\u00a0(?:{_NON_CJK}|[{_OPEN}]*[{_CJK}]))*[{_CLOSE}]*"
    rf"|[{_OPEN}]*[{_CJK}][{_CLOSE}—·]*|{_NON_CJK}(?:\u00a0(?:{_NON_CJK}|[{_OPEN}]*[{_CJK}]))*[{_CLOSE}]*"
    rf"|[{_CJK_OPEN}\u00a0]+)[ \t\r\n\f\v]*"
)
_BREAK_DELIMS = frozenset("/-_?&=:#+~")
_CLOSE_PUNCT = frozenset(").,:;!?]}`'\"，。、；：！？）》】」』”’…")
_MD_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\([^()\n]+\)")
_MD_EMPH_RE = re.compile(r"(\*\*|__)(.+?)\1")
_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")


class SelectableBody(Static):
    """Width-aware Rich surface supporting mouse text selection and `@click` actions."""

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id, markup=False)
        self.raw_renderable: RenderableType = Text("")
        self.cache_token: int | None = None
        self.cached_width, self.cached_lines = -1, 1
        self.cached_visual: Content | None = None
        self.action_lines: dict[str, int] = {}
        self.visual_cache: dict[tuple[int, int, bool], tuple[Content, int, dict[str, int]]] = {}

    @property
    def link_style(self) -> Style:
        return self.styles.link_style

    def set_renderable(self, renderable: RenderableType, *, cache_token: int | None = None) -> None:
        self.raw_renderable, self.cache_token = renderable, cache_token
        self.cached_width, self.cached_visual, self.action_lines = -1, None, {}
        if cache_token is None:
            self.visual_cache.clear()
        self.refresh(layout=True)

    def on_resize(self, event: events.Resize) -> None:
        if event.size.width > 0 and event.size.width != self.cached_width:
            self.refresh(layout=True)

    def on_show(self) -> None:
        if self.content_size.width > 0 and self.content_size.width != self.cached_width:
            self.refresh(layout=True)

    def _w(self) -> int:
        return self.content_size.width or max(20, self.app.size.width - 4)

    def ensure_visual(self, width: int) -> Content:
        tw = max(20, width)
        tok = -id(self.raw_renderable) if self.cache_token is None else self.cache_token
        key = (tok, tw, ACTIVE_SYNTAX_LIGHT_THEME)
        if (hit := self.visual_cache.get(key)) is not None:
            self.visual_cache[key] = self.visual_cache.pop(key)
            self.cached_visual, self.cached_lines, self.action_lines = hit
            self.cached_width = tw
            return self.cached_visual
        rendered = renderable_to_selectable_text(self.app.console, self.raw_renderable, tw)
        acts: dict[str, int] = {}
        for sp in rendered.spans:
            if isinstance(sp.style, Style) and isinstance(a := sp.style.meta.get("@click"), str):
                acts.setdefault(a, rendered.plain.count("\n", 0, sp.start))
        nlines = rendered.plain.count("\n") + 1
        visual = Content.from_rich_text(rendered, console=self.app.console)
        if len(self.visual_cache) >= 10:
            self.visual_cache.pop(next(iter(self.visual_cache)))
        self.visual_cache[key] = (visual, nlines, acts)
        self.cached_width, self.cached_lines, self.cached_visual, self.action_lines = (
            tw,
            nlines,
            visual,
            acts,
        )
        return visual

    def find_action_line(self, action: str) -> int | None:
        self.ensure_visual(self._w())
        return self.action_lines.get(action)

    def render(self) -> Content:
        return self.ensure_visual(self._w())

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        self.ensure_visual(width)
        return self.cached_lines

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        text = selection.extract(str(self.ensure_visual(self._w())))
        return "\n".join("" if not ln.strip() else ln.rstrip() for ln in text.splitlines()), "\n"


class _RailBlock:
    """Width-capped, optionally left-railed and segment-cached block wrapper."""

    def __init__(
        self,
        renderable: RenderableType,
        *,
        max_width: int | None = PROSE_MAX_WIDTH,
        prefix_text: str = "",
        prefix_style: Style | None = None,
        trim_blank_edges: bool = True,
        min_inner_width: int = 16,
        cache_key: tuple[object, ...] | None = None,
        cache_store: dict[tuple[object, ...], list[list[Segment]]] | None = None,
    ) -> None:
        self.renderable, self.max_width = renderable, max_width
        self.prefix_text, self.prefix_style = prefix_text, prefix_style
        self.trim_blank_edges, self.min_inner_width = trim_blank_edges, min_inner_width
        self.cache_key, self.cache_store = cache_key, cache_store
        self._selectable_cache: tuple[int, bool, list[Text]] | None = None

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        eff = (
            options.max_width if self.max_width is None else min(options.max_width, self.max_width)
        )
        inner = max(self.min_inner_width, eff - cell_len(self.prefix_text))
        fkey = (*self.cache_key, inner, ACTIVE_SYNTAX_LIGHT_THEME) if self.cache_key else None
        store = self.cache_store
        lines = store.get(fkey) if (fkey is not None and store is not None) else None
        if lines is None:
            lines = console.render_lines(self.renderable, options.update_width(inner), pad=False)
            if self.trim_blank_edges:
                while lines and not any(s.text.strip() for s in lines[0]):
                    lines.pop(0)
                while lines and not any(s.text.strip() for s in lines[-1]):
                    lines.pop()
            if fkey is not None and store is not None:
                if len(store) >= 128:
                    store.pop(next(iter(store)))
                store[fkey] = lines
        prefix = Segment(self.prefix_text, self.prefix_style) if self.prefix_text else None
        nl = Segment.line()
        for line in lines:
            if prefix is not None:
                yield prefix
            yield from line
            yield nl


class MaxWidthBlock(_RailBlock):
    """Cap `renderable` to `max_width` with optional `indent`."""

    def __init__(
        self,
        renderable: RenderableType,
        *,
        max_width: int | None = PROSE_MAX_WIDTH,
        indent: str = "",
    ) -> None:
        super().__init__(renderable, max_width=max_width, prefix_text=indent)


class OverviewNoteBlock(_RailBlock):
    """Render a concise takeaway behind a left vertical rail."""

    def __init__(
        self,
        renderable: RenderableType,
        *,
        max_width: int = PROSE_MAX_WIDTH,
        rail_text: str = "     │ ",
        rail_style: Style | None = None,
    ) -> None:
        pstyle = Style(dim=True) if rail_style is None else rail_style
        super().__init__(
            renderable,
            max_width=max_width,
            prefix_text=rail_text,
            prefix_style=pstyle,
            trim_blank_edges=False,
        )


class DisclosureBody(_RailBlock):
    """Render an expanded collapsible body behind a `  │ ` guide rail."""

    def __init__(self, renderable: RenderableType, **kwargs: Any) -> None:
        super().__init__(
            renderable,
            prefix_text="  │ ",
            prefix_style=Style(dim=True),
            min_inner_width=12,
            **kwargs,
        )


class CleanCodeBlock(CodeBlock):
    """Render fenced Markdown code blocks on native background with a `│` rail."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        syn = Syntax(
            str(self.text).rstrip(),
            self.lexer_name,
            theme=syntax_theme_for_light(ACTIVE_SYNTAX_LIGHT_THEME),
            word_wrap=True,
            background_color="default",
        )
        rail, nl = Segment("  │ ", Style(dim=True)), Segment.line()
        for line in console.render_lines(
            syn, options.update_width(max(12, options.max_width - 4)), pad=False
        ):
            yield rail
            yield from line
            yield nl


class ProseText(Text):
    """`rich.text.Text` wrapping mixed CJK and Latin prose at full width."""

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
        w_just: JustifyMethod = justify or self.justify or "left"
        w_over: OverflowMethod = overflow or self.overflow or "fold"
        nw = (self.no_wrap if no_wrap is None else no_wrap) or False or overflow == "ignore"
        lines = Lines()
        for line in self.split(allow_blank=True):
            if "\t" in line.plain:
                line.expand_tabs(tab_size)
            if nw:
                if overflow == "ignore":
                    lines.append(line)
                    continue
                new_lines = Lines([line])
            else:
                new_lines = line.divide(divide_cjk_line(line.plain, width, fold=(w_over == "fold")))
                for sub in new_lines:
                    sub.rstrip_end(width)
            new_lines.justify(console, width, justify=w_just, overflow=w_over)
            lines.extend(new_lines)
        return lines


class CleanParagraph(Paragraph):
    def on_enter(self, context: MarkdownContext) -> None:
        self.style, self.text = context.enter_style(self.style_name), ProseText(justify="left")

    def on_text(self, context: MarkdownContext, text: TextType) -> None:
        self.text.append(text, context.current_style if isinstance(text, str) else None)


class CleanHeading(Heading):
    LEVEL_ALIGN: ClassVar[dict[str, JustifyMethod]] = {}

    def on_enter(self, context: MarkdownContext) -> None:
        self.style, self.text = context.enter_style(self.style_name), ProseText(justify="left")


class CleanMarkdown(Markdown):
    """Markdown renderer with Unicode math, CJK wrapping, left headings, and code rails."""

    elements: ClassVar[dict[str, type[MarkdownElement]]] = {
        **Markdown.elements,
        "paragraph_open": CleanParagraph,
        "heading_open": CleanHeading,
        "fence": CleanCodeBlock,
        "code_block": CleanCodeBlock,
    }

    def __init__(self, markup: str, **kwargs: Any) -> None:
        super().__init__(render_markdown_math(markup), **kwargs)


class SplitPanelHost(Protocol):
    def begin_split_drag(self) -> None: ...
    def end_split_drag(self) -> None: ...
    def resize_panels(self, screen_y: int) -> None: ...
    def apply_split(self) -> None: ...


class ProgressDivider(Static):
    """Draggable horizontal `─` rule separating `#graphs` and `#details`."""

    ALLOW_SELECT = False

    def __init__(self) -> None:
        super().__init__(id="resize-handle")
        self.dragging = self.hovered = False

    @property
    def split_host(self) -> SplitPanelHost:
        return cast("SplitPanelHost", self.app)

    def render(self) -> Text:
        return Text(
            ("━" if (self.hovered or self.dragging) and not self.disabled else "─")
            * self.size.width
        )

    def on_enter(self) -> None:
        if not self.hovered:
            self.hovered = True
            self.refresh()

    def on_leave(self) -> None:
        if self.hovered:
            self.hovered = False
            self.refresh()

    def on_mouse_down(self, event: events.MouseDown) -> None:
        if event.button == 1 and not self.disabled:
            self.dragging = True
            self.add_class("-dragging")
            self.split_host.begin_split_drag()
            self.capture_mouse()
            self.refresh()
            event.stop()

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self.dragging:
            self.split_host.resize_panels(event.screen_offset.y)
            event.stop()

    def _finish_drag(self, screen_y: int | None = None) -> None:
        if not self.dragging:
            return
        self.dragging = False
        self.remove_class("-dragging")
        if screen_y is not None:
            self.split_host.resize_panels(screen_y)
            self.release_mouse()
        self.split_host.end_split_drag()
        self.refresh()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        if self.dragging:
            self._finish_drag(event.screen_offset.y)
            event.stop()

    def on_mouse_release(self, _event: events.MouseRelease) -> None:
        self._finish_drag()


class ProgressPanels(Vertical):
    def on_resize(self) -> None:
        cast("SplitPanelHost", self.app).apply_split()


def install_forersi_ansi_themes(app: App[Any]) -> None:
    """Register ANSI dark/light themes defining all 7 standard Textual CSS variables."""
    app.register_theme(
        Theme(
            name=FORERSI_ANSI_DARK_THEME,
            dark=True,
            foreground="ansi_default",
            background="ansi_default",
            primary="#2f6fed",
            secondary="#0ea5e9",
            warning="#f59e0b",
            error="#e11d48",
            success="#10b981",
            accent="#22c55e",
            surface="#1e2430",
            panel="#283244",
            variables={"text": "ansi_default", "text-muted": "#94a3b8", "text-disabled": "#64748b"},
        )
    )
    app.register_theme(
        Theme(
            name=FORERSI_ANSI_LIGHT_THEME,
            dark=False,
            foreground="ansi_default",
            background="ansi_default",
            primary="#2563eb",
            secondary="#0284c7",
            warning="#b45309",
            error="#be123c",
            success="#047857",
            accent="#059669",
            surface="#e6ebf2",
            panel="#d8e0ec",
            variables={"text": "ansi_default", "text-muted": "#64748b", "text-disabled": "#94a3b8"},
        )
    )


def resolve_tui_theme_config(
    session_directory: Path | None = None, *, client_light_override: bool | None = None
) -> tuple[bool, str]:
    """Resolve `(ansi_color, theme_name)` from `TEXTUAL_THEME`, `.client-light`, or `COLORFGBG`."""
    if env := (os.environ.get("TEXTUAL_THEME") or "").strip():
        mapped = ANSI_THEME_ALIASES.get(env, env)
        return mapped in (FORERSI_ANSI_DARK_THEME, FORERSI_ANSI_LIGHT_THEME), mapped
    light = (
        read_client_light_signal(session_directory)
        if client_light_override is None
        else client_light_override
    )
    if light is not None:
        return True, (FORERSI_ANSI_LIGHT_THEME if light else FORERSI_ANSI_DARK_THEME)
    fgbg = (os.environ.get("COLORFGBG") or "").strip()
    if ";" in fgbg and fgbg.rsplit(";", 1)[-1].strip() in ("7", "15"):
        return True, FORERSI_ANSI_LIGHT_THEME
    return True, FORERSI_ANSI_DARK_THEME


def read_client_light_signal(session_directory: Path | None) -> bool | None:
    """Read `<root_session>/runtime/.client-light` synced by `forersi-terminal`."""
    if session_directory is None:
        return None
    cur = session_directory.resolve()
    while True:
        marker = cur / WorkflowConfig.RUNTIME_DIR_NAME / CLIENT_LIGHT_FILENAME
        with suppress(OSError, UnicodeError):
            if marker.is_file():
                raw = marker.read_text(encoding="utf-8", errors="ignore").strip()
                if raw in ("0", "1"):
                    return raw == "1"
        if cur.parent.name != WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
            return None
        cur = cur.parent.parent


def set_active_syntax_light_theme(light_theme: bool) -> None:
    global ACTIVE_SYNTAX_LIGHT_THEME
    ACTIVE_SYNTAX_LIGHT_THEME = bool(light_theme)


def syntax_theme_for_light(light_theme: bool) -> str:
    return "ansi_light" if light_theme else "ansi_dark"


def format_action_button(label: str, *, action: str, color: str = COLOR_BLUE) -> Text:
    st = Style(color=color, bold=True, meta={"@click": action})
    return Text(f"[{label.strip()}]", style=st, no_wrap=True)


def format_inline_disclosure_button(
    *, expanded: bool, expand_label: str, collapse_label: str, action: str, color: str = COLOR_BLUE
) -> Text:
    glyph = "▴" if expanded else "▾"
    label = "\u00a0".join((collapse_label if expanded else expand_label).split())
    return format_action_button(f"{glyph}\u00a0{label}", action=action, color=color)


def section_heading(title: str, subtitle: str = "") -> Text:
    out = Text.assemble(("▍ ", f"bold {COLOR_BLUE}"), (title, "bold"))
    if subtitle:
        out.append(f"   {subtitle}", style="dim")
    return out


def display_cell_len(text: str) -> int:
    return cell_len(text)


def _fold_overlong_token(token: str, width: int) -> list[str]:
    if width <= 4:
        return chop_cells(token, width=width)
    chunks, rem, min_delim, close_s = [], token, max(4, width // 2), "".join(_CLOSE_PUNCT)
    while cell_len(rem.rstrip(" \t\r\n\f\v")) > width:
        hard = max(1, len(chop_cells(rem, width=width)[0]))
        cut = 0
        for idx in range(hard, 1, -1):
            if rem[idx - 1] not in _BREAK_DELIMS:
                continue
            if cell_len(rem[:idx]) < min_delim:
                break
            tail = rem[idx:].lstrip(" \t\r\n\f\v")
            if tail and tail[0] not in _CLOSE_PUNCT:
                cut = idx
                break
        if not cut:
            cut = hard
            while cut > max(1, hard - 4):
                tail = rem[cut:].rstrip(" \t\r\n\f\v")
                if tail and (tail[0] in _CLOSE_PUNCT or cell_len(tail.rstrip(close_s)) < 2):
                    cut -= 1
                    continue
                break
        chunks.append(rem[:cut])
        rem = rem[cut:]
    return [*chunks, rem] if rem else chunks


def divide_cjk_line(text: str, width: int, *, fold: bool = True) -> list[int]:
    """Compute wrap break offsets across mixed CJK and Latin text without orphan punctuation."""
    if width <= 1 or not text:
        return []
    breaks: list[int] = []
    offset = pos = 0
    while m := CJK_WORD_UNIT_RE.match(text, pos):
        start, pos = m.span()
        tok = m.group(0)
        slen, flen = cell_len(tok.rstrip(" \t\r\n\f\v")), cell_len(tok)
        if offset + slen <= width:
            offset += flen
        elif slen > width and fold:
            if offset and start:
                breaks.append(start)
            chunks = _fold_overlong_token(tok, width)
            cur = start
            for idx, ch in enumerate(chunks):
                if idx > 0 and cur:
                    breaks.append(cur)
                if idx == len(chunks) - 1:
                    offset = cell_len(ch)
                else:
                    cur += len(ch)
        elif slen > width or (offset and start):
            if start:
                breaks.append(start)
            offset = flen
        else:
            offset += flen
    return breaks


def summarize_lead_text(text: str, max_cells: int) -> tuple[str, bool]:
    """Extract a clean lead clause/sentence up to `max_cells` columns."""
    single = " ".join(text.split())
    if cell_len(single) <= max_cells:
        return single, False
    chars: list[str] = []
    cells, sent, clause, space, min_cut = 0, -1, -1, -1, int(max_cells * 0.52)
    for idx, ch in enumerate(single):
        w = cell_len(ch)
        if cells + w > max_cells - 1:
            break
        chars.append(ch)
        cells += w
        if cells >= min_cut:
            nxt = single[idx + 1] if idx + 1 < len(single) else ""
            if ch in "。！？；" or (ch in ".;" and nxt == " "):
                sent = len(chars)
            elif ch in "：，" or (ch in ":," and nxt == " "):
                clause = len(chars)
            elif ch == " ":
                space = len(chars)
    if sent > 0:
        return "".join(chars[:sent]).rstrip(" ；;：:，,"), True
    if clause > 0:
        return "".join(chars[:clause]).rstrip(" ；;：:，,") + "…", True
    if space > 0:
        return "".join(chars[:space]).rstrip() + "…", True
    return "".join(chars).rstrip() + "…", True


def normalize_prose_markdown(text: str) -> str:
    if not text or ("\\n" not in text and '\\"' not in text):
        return text
    has_nl = "\\n" in text
    parts = CODE_SPAN_OR_FENCE_RE.split(text)
    for i in range(0, len(parts), 2):
        c = parts[i].replace("\\r\\n", "\n").replace("\\n", "\n")
        parts[i] = c.replace('\\"', '"') if has_nl else c
    return "".join(parts)


def format_inline_code_title(
    title: str, *, base_style: Style, code_style: Style | None = None
) -> Text:
    cleaned = clean_inline_latex(_MD_EMPH_RE.sub(r"\2", _MD_LINK_RE.sub(r"\1", title)))
    out, pos = Text(), 0
    # Explicit `is None` guard so an unstyled `Style()` (falsy in Rich) is preserved.
    cstyle = base_style if code_style is None else code_style
    for m in _CODE_SPAN_RE.finditer(cleaned):
        if m.start() > pos:
            out.append(cleaned[pos : m.start()], style=base_style)
        out.append(m.group(1), style=cstyle)
        pos = m.end()
    if pos < len(cleaned):
        out.append(cleaned[pos:], style=base_style)
    return out


def strip_markdown_inline(text: str) -> str:
    s = re.sub(
        r"(?:^|\n)\s*(?:>+|\#{1,6}|[-*+•]|\d+\.)\s+", " ", normalize_prose_markdown(text).strip()
    )
    s = clean_inline_latex(_MD_EMPH_RE.sub(r"\2", _MD_LINK_RE.sub(r"\1", s)))
    return " ".join(s.replace("`", "").split())


def summarize_goal_preview(goal: str, max_cells: int) -> str:
    de_paren = " ".join(re.sub(r"\s*[（(][^（）()]{14,}[)）]", "", goal).split())
    snip, _ = summarize_lead_text(de_paren if len(de_paren) >= 24 else goal, max_cells)
    for op, cl in (("（", "）"), ("(", ")")):
        if snip.count(op) > snip.count(cl) and (pos := snip.rfind(op)) >= 12:
            snip = snip[:pos].rstrip(" ，,：:；;") + "…"
    return snip


def split_balanced_chunks(items: list[Any], max_cols: int) -> list[list[Any]]:
    total = len(items)
    if total <= max_cols:
        return [items]
    n = (total + max_cols - 1) // max_cols
    base, rem = divmod(total, n)
    chunks, off = [], 0
    for i in range(n):
        sz = base + (1 if i < rem else 0)
        chunks.append(items[off : off + sz])
        off += sz
    return chunks


def _segments_to_rows(
    console: Console, renderable: RenderableType, opts: ConsoleOptions
) -> list[Text]:
    rows: list[Text] = []
    for segs in console.render_lines(renderable, opts, pad=False):
        row = Text(no_wrap=True)
        for seg in segs:
            if not seg.control and seg.text:
                row.append(seg.text, style=seg.style)
        rows.append(row if row.plain else Text(" ", no_wrap=True))
    return rows


def renderable_to_selectable_text(console: Console, renderable: RenderableType, width: int) -> Text:
    """Flatten `renderable` at `width` into a `rich.text.Text` preserving styles and `@click`."""
    ew = max(20, width)
    if isinstance(renderable, Text) and "\n" not in renderable.plain and renderable.cell_len <= ew:
        return renderable if renderable.plain else Text(" ", no_wrap=True)
    opts = console.options.update_width(ew)
    if isinstance(renderable, Group):
        pieces: list[Text] = []
        for child in renderable.renderables:
            if isinstance(child, Text) and "\n" not in child.plain and child.cell_len <= ew:
                pieces.append(child if child.plain else Text(" ", no_wrap=True))
                continue
            cached = getattr(child, "_selectable_cache", None)
            if cached is not None and cached[0] == ew and cached[1] == ACTIVE_SYNTAX_LIGHT_THEME:
                pieces.extend(cached[2])
                continue
            crows = _segments_to_rows(console, child, opts)
            if isinstance(child, (MaxWidthBlock, OverviewNoteBlock)):
                child._selectable_cache = (ew, ACTIVE_SYNTAX_LIGHT_THEME, crows)
            pieces.extend(crows)
        return Text("\n", no_wrap=True).join(pieces) if pieces else Text(" ", no_wrap=True)
    rows = _segments_to_rows(console, renderable, opts)
    return Text("\n", no_wrap=True).join(rows) if rows else Text(" ", no_wrap=True)


def split_markdown_h2_sections(source: str) -> tuple[str, list[tuple[str, str]]]:
    norm = normalize_prose_markdown(source).lstrip("\ufeff").strip()
    if not norm:
        return ("", [])
    pre: list[str] = []
    secs: list[tuple[str, list[str]]] = []
    fence = ""
    for line in norm.splitlines():
        st = line.lstrip()
        if st.startswith(("```", "~~~")):
            mk = st[:3]
            fence = "" if fence == mk else (fence or mk)
        if not fence and (m := re.match(r"^##[ \t]+(.+)$", line.strip())):
            secs.append((m.group(1).strip(), []))
        elif secs:
            secs[-1][1].append(line)
        else:
            pre.append(line)
    return "\n".join(pre).strip(), [(t, "\n".join(b).strip()) for t, b in secs]


def clean_goal_display(goal: str) -> str:
    s = re.sub(
        r"([0-9A-Za-z])\s*[（(][0-9a-fA-F]{12,40}[)）]\s*(?=[\u4e00-\u9fff])",
        r"\1 ",
        normalize_prose_markdown(goal),
    )
    return re.sub(r"\s*[（(][0-9a-fA-F]{12,40}[)）]", "", s).strip()


def format_overview_number(value: float) -> str:
    if 1_000 <= abs(value) < 1_000_000 or (abs(value) >= 100 and value == round(value)):
        return f"{round(value)}"
    return f"{value:.4g}"


def _check_contained(path: Path, root: Path | None, msg: str) -> None:
    resolved = root.resolve() if root is not None else None
    if resolved is not None and (
        path.resolve(strict=True) != path or not path.is_relative_to(resolved)
    ):
        raise PermissionError(msg)


def read_document(path: Path, report_directory: Path | None) -> str:
    _check_contained(path, report_directory, "Report is no longer at its published location.")
    return path.read_text(encoding="utf-8")


def read_companion_preview(
    path: Path, root_directory: Path | None, *, max_bytes: int = 65_536
) -> tuple[str, bool]:
    _check_contained(
        path, root_directory, "Companion file is outside its published knowledge directory."
    )
    with path.open("rb") as handle:
        sample = handle.read(max_bytes + 1)
    if b"\x00" in sample:
        return ("", True)
    chunk = sample[:max_bytes]
    try:
        if len(sample) > max_bytes:
            return (chunk.decode("utf-8", errors="ignore") + "\n… (truncated preview)", False)
        return (chunk.decode("utf-8"), False)
    except UnicodeDecodeError:
        return ("", True)
