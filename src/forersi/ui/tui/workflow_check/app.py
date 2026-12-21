# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Thin stateful Textual application shell for the interactive `forersi check` inspector."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import ClassVar

from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import ContentSwitcher, Static, Tab, Tabs

from forersi.config import Config, UiLanguage, read_ui_language, ui_language_path
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.workflow_check import (
    WorkflowCheckBundle,
    WorkflowCognitiveCheckResult,
    run_workflow_cognitive_check,
)

from ..work_progress.app import MARKDOWN_CONSOLE_THEME
from ..work_progress.detail_widgets import (
    FORERSI_ANSI_LIGHT_THEME,
    SelectableBody,
    install_forersi_ansi_themes,
    resolve_tui_theme_config,
    set_active_syntax_light_theme,
)
from ..work_progress.scrollbar import install_thin_scrollbar
from .tab_views import (
    build_contracts_renderable,
    build_sections_renderables,
    build_walkthrough_renderable,
)
from .view_models import (
    TAB_DOM_IDS,
    VIEW_PANE_DOM_IDS,
    WIDE_CATALOG_MIN_COLUMNS,
    CheckInspectorEntry,
    CheckTabKey,
    WalkthroughPhase,
    build_context_banner,
    build_inspector_entries,
    build_masthead_badges,
    combined_tool_count,
    find_entry_index_for_target,
    format_tab_label,
)

__all__ = [
    "CognitiveWalkthroughRunner",
    "WorkflowCheckApp",
]

type CognitiveWalkthroughRunner = Callable[
    [WorkflowCheckBundle, Config, Sequence[Path]],
    Awaitable[WorkflowCognitiveCheckResult],
]

TAB_KEYS_BY_DOM_ID: dict[str, CheckTabKey] = {
    dom_id: tab_key for tab_key, dom_id in TAB_DOM_IDS.items()
}


async def default_cognitive_runner(
    bundle: WorkflowCheckBundle,
    config: Config,
    reference_directories: Sequence[Path],
) -> WorkflowCognitiveCheckResult:
    """Invoke the standard single-turn read-only Layer-2 cognitive walkthrough."""
    return await run_workflow_cognitive_check(
        bundle,
        config=config,
        reference_directories=reference_directories,
    )


class WorkflowCheckApp(App[int], inherit_bindings=False):
    """Interactive zero-side-effect TUI for `forersi check`.

    Mounts immediately (`< 0.4s`) after Layer-1 static contract verification so operators can
    browse `StateGraph` topologies, live FastMCP tool signatures, 100% untruncated `M0..M3`
    rendered prompts, and `--reference/shared/` evaluation scripts while Layer-2 single-turn
    cognitive walkthrough executes asynchronously in the background.

    Lifecycle flow:
        mount Layer-1 bundle (< 0.4s) --> render tabs (1 Walkthrough, 2 State & Tools, 3 Prompts & Files)
          +-- bundle.violations non-empty --> highlight violations & jump links (0 LLM tokens spent)
          +-- Layer-1 clean               --> launch background `cognitive_runner` + 1s stopwatch
                                          --> update masthead token/USD badge & Markdown report on finish
        operator presses `q` / `Ctrl+C`   --> cancel in-flight task cleanly --> return exit status
    """

    ENABLE_COMMAND_PALETTE = False
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("q", "quit_inspector", show=False),
        Binding("ctrl+c", "quit_inspector", show=False),
        Binding("1", "switch_tab('walkthrough')", show=False),
        Binding("2", "switch_tab('contracts')", show=False),
        Binding("3", "switch_tab('sections')", show=False),
        Binding("j,down,n,right_square_bracket", "step_entry(1)", show=False),
        Binding("k,up,p,left_square_bracket", "step_entry(-1)", show=False),
        Binding("l,L", "toggle_language", show=False),
        Binding("r", "retry_walkthrough", show=False),
    ]

    CSS = """
    Screen { background: $background; color: $text; }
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
    #masthead { height: 2; padding: 0 2; }
    #view-tabs { height: 2; width: auto; }
    #view-tabs > #tabs-scroll,
    #view-tabs #tabs-list-bar,
    #view-tabs #tabs-list { width: auto; min-width: 0; }
    #view-tabs Underline { width: 100%; }
    #masthead-status {
        width: 1fr;
        height: 1;
        padding: 0 1;
        content-align: right top;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }
    #masthead-cost {
        width: auto;
        height: 1;
        padding: 0 0 0 1;
        text-wrap: nowrap;
    }
    #context-bar {
        height: 2;
        margin: 0 2 1 2;
        padding: 0 1;
        background: $surface;
        color: $text;
    }
    #view-switcher { height: 1fr; }
    .check-scroll-pane { height: 1fr; padding: 0 2 1 2; }
    #pane-sections { height: 1fr; padding: 0 2 1 2; }
    #narrow-selector {
        height: 2;
        margin: 0 0 1 0;
        padding: 0 1;
        background: $surface;
    }
    #sections-split { height: 1fr; }
    #catalog-scroll {
        width: 42;
        height: 1fr;
        padding: 0 1 0 0;
        border-right: tall $panel;
    }
    #reader-scroll {
        width: 1fr;
        height: 1fr;
        padding: 0 0 0 2;
    }
    #reader-scroll.-full-width {
        padding: 0;
    }
    Tab { height: 1; padding: 0 1; background: $background; }
    Tab:hover { color: #2f6fed; background: $background; }
    Tab.-active, #view-tabs:focus .-active {
        color: #2f6fed;
        background: $background;
        text-style: bold;
    }
    #view-tabs .underline--bar, #view-tabs:focus .underline--bar {
        color: #2f6fed;
        background: $background;
    }
    """

    def __init__(
        self,
        *,
        bundle: WorkflowCheckBundle,
        config: Config,
        reference_directories: Sequence[Path] = (),
        cognitive_runner: CognitiveWalkthroughRunner = default_cognitive_runner,
        persist_language: bool = True,
    ) -> None:
        """Bind verified `bundle`, CLI `config`, inspector entries, and async walkthrough runner."""
        install_thin_scrollbar()
        ansi_color, initial_theme = resolve_tui_theme_config(None)
        super().__init__(ansi_color=ansi_color)
        self.console.push_theme(MARKDOWN_CONSOLE_THEME)
        install_forersi_ansi_themes(self)
        self.theme = initial_theme
        set_active_syntax_light_theme(initial_theme == FORERSI_ANSI_LIGHT_THEME)

        self.bundle = bundle
        self.config = config
        self.reference_directories = tuple(reference_directories)
        self.cognitive_runner = cognitive_runner
        self.persist_language = persist_language
        self.language: UiLanguage = read_ui_language(ui_language_path())

        self.active_tab: CheckTabKey = "walkthrough"
        self.entries: tuple[CheckInspectorEntry, ...] = build_inspector_entries(bundle)
        self.selected_index: int = 0
        self.compact_layout: bool = False

        self.phase: WalkthroughPhase = "skipped_violations" if bundle.violations else "running"
        self.started_monotonic: float = time.monotonic()
        self.cognitive_task: asyncio.Task[None] | None = None
        self.cognitive_result: WorkflowCognitiveCheckResult | None = None
        self.cognitive_error: str | None = None
        self.cancelled_by_user: bool = False

    def compose(self) -> ComposeResult:
        """Compose the top masthead, workflow context strip, and three disjoint-ID view panes."""
        with Horizontal(id="masthead"):
            yield Tabs(
                Tab(self.tab_label("walkthrough"), id=TAB_DOM_IDS["walkthrough"]),
                Tab(self.tab_label("contracts"), id=TAB_DOM_IDS["contracts"]),
                Tab(self.tab_label("sections"), id=TAB_DOM_IDS["sections"]),
                id="view-tabs",
            )
            yield Static("", id="masthead-status", markup=False)
            yield Static("", id="masthead-cost", markup=False)
        yield Static("", id="context-bar", markup=False)
        with ContentSwitcher(initial=VIEW_PANE_DOM_IDS["walkthrough"], id="view-switcher"):
            with VerticalScroll(id=VIEW_PANE_DOM_IDS["walkthrough"], classes="check-scroll-pane"):
                yield SelectableBody(id="walkthrough-body")
            with VerticalScroll(id=VIEW_PANE_DOM_IDS["contracts"], classes="check-scroll-pane"):
                yield SelectableBody(id="contracts-body")
            with Vertical(id=VIEW_PANE_DOM_IDS["sections"]):
                yield Static("", id="narrow-selector", markup=False)
                with Horizontal(id="sections-split"):
                    with VerticalScroll(id="catalog-scroll"):
                        yield SelectableBody(id="catalog-body")
                    with VerticalScroll(id="reader-scroll"):
                        yield SelectableBody(id="reader-body")

    def on_mount(self) -> None:
        """Render initial static views immediately and start background cognitive walkthrough."""
        self.sync_responsive_mode(self.size.width)
        self.refresh_all_surfaces()
        self.set_interval(1.0, self.tick_stopwatch)
        if not self.bundle.violations:
            self.start_walkthrough_task()

    def on_resize(self, event: events.Resize) -> None:
        """Adapt Tab 3 master-detail vs compact top-selector layout and re-render banners."""
        changed = self.sync_responsive_mode(event.size.width)
        self.refresh_header_and_context()
        if changed:
            self.refresh_sections_surface()

    @on(events.TextSelected)
    def copy_selected_text(self) -> None:
        """Copy mouse-selected text directly to the terminal/OS clipboard via OSC 52."""
        if selected := self.screen.get_selected_text():
            self.copy_to_clipboard(selected)

    @on(Tabs.TabActivated, "#view-tabs")
    def handle_tab_activated(self, event: Tabs.TabActivated) -> None:
        """Switch the active inspector pane when a masthead `Tab` is clicked or activated."""
        if event.tab is None or not event.tab.id:
            return
        tab_key = TAB_KEYS_BY_DOM_ID.get(event.tab.id)
        if tab_key is not None:
            self.active_tab = tab_key
            self.query_one("#view-switcher", ContentSwitcher).current = VIEW_PANE_DOM_IDS[tab_key]

    # ------------------------------------------------------------------
    # Read-only queries
    # ------------------------------------------------------------------

    def tab_label(self, tab_key: CheckTabKey) -> str:
        """Return the localized masthead tab label for `tab_key`."""
        return format_tab_label(
            tab_key,
            language=self.language,
            compact=self.compact_layout,
            tool_count=combined_tool_count(self.bundle),
            entry_count=len(self.entries),
        )

    def is_light_theme(self) -> bool:
        """Return `True` when the active Textual theme is light."""
        return self.theme == FORERSI_ANSI_LIGHT_THEME

    # ------------------------------------------------------------------
    # State transitions & interactive actions
    # ------------------------------------------------------------------

    def start_walkthrough_task(self) -> None:
        """Launch or restart the background Layer-2 single-turn cognitive walkthrough."""
        if self.cognitive_task is not None and not self.cognitive_task.done():
            return
        self.phase = "running"
        self.cognitive_error = None
        self.cognitive_result = None
        self.started_monotonic = time.monotonic()
        self.refresh_header_and_context()
        self.refresh_walkthrough_surface()
        self.cognitive_task = asyncio.create_task(self.execute_walkthrough())

    async def execute_walkthrough(self) -> None:
        """Run `cognitive_runner` in background and refresh UI badges and report upon completion."""
        try:
            result = await self.cognitive_runner(
                self.bundle,
                self.config,
                self.reference_directories,
            )
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.cognitive_error = str(error)
            self.phase = "error"
        else:
            self.cognitive_result = result
            self.phase = "completed"
        self.refresh_header_and_context()
        self.refresh_walkthrough_surface()

    def tick_stopwatch(self) -> None:
        """Refresh the live elapsed-seconds counter while Layer-2 is running."""
        if self.phase == "running":
            self.refresh_header_and_context()
            if self.active_tab == "walkthrough":
                self.refresh_walkthrough_surface()

    def action_switch_tab(self, tab_target: str) -> None:
        """Activate `walkthrough`, `contracts`, or `sections` view."""
        cleaned = tab_target.removesuffix("-tab")
        if cleaned not in ("walkthrough", "contracts", "sections"):
            return
        tab_key: CheckTabKey = cleaned
        self.active_tab = tab_key
        self.query_one("#view-tabs", Tabs).active = TAB_DOM_IDS[tab_key]
        self.query_one("#view-switcher", ContentSwitcher).current = VIEW_PANE_DOM_IDS[tab_key]

    def action_select_entry(self, index: int) -> None:
        """Select prompt/file entry `index` in Tab 3 and scroll its reader back to top."""
        if not self.entries:
            return
        self.selected_index = max(0, min(int(index), len(self.entries) - 1))
        if self.active_tab != "sections":
            self.action_switch_tab("sections")
        self.refresh_sections_surface()
        with suppress(Exception):
            self.query_one("#reader-scroll", VerticalScroll).scroll_home(animate=False)

    def action_step_entry(self, delta: int) -> None:
        """Step forward or backward through Tab 3 rendered prompts and context files."""
        if not self.entries or self.active_tab != "sections":
            return
        next_idx = (self.selected_index + int(delta)) % len(self.entries)
        self.action_select_entry(next_idx)

    def action_jump_template(self, template_or_state: str) -> None:
        """Jump from Tab 1/2 straight to the matching rendered cross-section in Tab 3."""
        matched_idx = find_entry_index_for_target(self.entries, template_or_state)
        if matched_idx is not None:
            self.action_select_entry(matched_idx)
            return
        self.action_switch_tab("sections")

    def action_toggle_language(self) -> None:
        """Switch UI chrome between English (`en`) and Chinese (`zh`)."""
        self.language = "zh" if self.language == "en" else "en"
        if self.persist_language:
            with suppress(OSError):
                write_private_text(ui_language_path(), f"{self.language}\n")
        self.sync_tab_labels()
        self.refresh_all_surfaces()

    def action_retry_walkthrough(self) -> None:
        """Retry Layer-2 cognitive walkthrough after a transient harness or network error."""
        if self.phase == "error" and not self.bundle.violations:
            self.start_walkthrough_task()

    async def action_quit_inspector(self) -> None:
        """Cancel any in-flight walkthrough subprocess cleanly and close the TUI."""
        if self.cognitive_task is not None and not self.cognitive_task.done():
            self.cancelled_by_user = True
            self.cognitive_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.cognitive_task
        exit_code = 1 if (self.bundle.violations or self.cognitive_error) else 0
        self.exit(exit_code)

    # ------------------------------------------------------------------
    # DOM surface synchronization
    # ------------------------------------------------------------------

    def sync_tab_labels(self) -> None:
        """Update every masthead `Tab` widget label using its unique `#nav-tab-*` DOM ID."""
        for tab_key, dom_id in TAB_DOM_IDS.items():
            with suppress(Exception):
                self.query_one(f"#{dom_id}", Tab).label = self.tab_label(tab_key)

    def sync_responsive_mode(self, width: int) -> bool:
        """Switch Tab 3 between two-column master-detail and compact full-width mode."""
        effective_width = width if width > 0 else 144
        want_compact = effective_width < WIDE_CATALOG_MIN_COLUMNS
        changed = want_compact != self.compact_layout
        self.compact_layout = want_compact
        if changed:
            self.sync_tab_labels()
        with suppress(Exception):
            catalog = self.query_one("#catalog-scroll", VerticalScroll)
            narrow_bar = self.query_one("#narrow-selector", Static)
            reader = self.query_one("#reader-scroll", VerticalScroll)
            catalog.display = not want_compact
            narrow_bar.display = want_compact
            if want_compact:
                reader.add_class("-full-width")
            else:
                reader.remove_class("-full-width")
        return changed

    def refresh_all_surfaces(self) -> None:
        """Re-render masthead, context bar, and all three inspector panes."""
        self.refresh_header_and_context()
        self.refresh_walkthrough_surface()
        self.refresh_contracts_surface()
        self.refresh_sections_surface()

    def refresh_header_and_context(self) -> None:
        """Update top-right live stopwatch, honest token/USD badge, and context strip."""
        elapsed = max(0.0, time.monotonic() - self.started_monotonic)
        status_text, cost_text = build_masthead_badges(
            bundle=self.bundle,
            config=self.config,
            phase=self.phase,
            elapsed_seconds=elapsed,
            cognitive_result=self.cognitive_result,
            language=self.language,
            compact=self.compact_layout,
        )
        self.query_one("#masthead-status", Static).update(status_text)
        self.query_one("#masthead-cost", Static).update(cost_text)

        banner = build_context_banner(
            bundle=self.bundle,
            config=self.config,
            reference_directories=self.reference_directories,
            language=self.language,
            compact=self.compact_layout,
            terminal_width=self.size.width,
        )
        self.query_one("#context-bar", Static).update(banner)

    def refresh_walkthrough_surface(self) -> None:
        """Update Tab 1 `SelectableBody` with the latest Layer-1 & Layer-2 walkthrough state."""
        elapsed = max(0.0, time.monotonic() - self.started_monotonic)
        renderable = build_walkthrough_renderable(
            bundle=self.bundle,
            config=self.config,
            phase=self.phase,
            elapsed_seconds=elapsed,
            cognitive_result=self.cognitive_result,
            cognitive_error=self.cognitive_error,
            language=self.language,
            light_theme=self.is_light_theme(),
        )
        self.query_one("#walkthrough-body", SelectableBody).set_renderable(renderable)

    def refresh_contracts_surface(self) -> None:
        """Update Tab 2 `SelectableBody` with `StateGraph` topologies and FastMCP schemas."""
        renderable = build_contracts_renderable(
            bundle=self.bundle,
            language=self.language,
        )
        self.query_one("#contracts-body", SelectableBody).set_renderable(renderable)

    def refresh_sections_surface(self) -> None:
        """Update Tab 3 selector, catalog, and 100% untruncated prompt/script reader."""
        narrow_bar, catalog_view, reader_view = build_sections_renderables(
            entries=self.entries,
            selected_index=self.selected_index,
            language=self.language,
            light_theme=self.is_light_theme(),
            terminal_width=self.size.width,
        )
        self.query_one("#narrow-selector", Static).update(narrow_bar)
        self.query_one("#catalog-body", SelectableBody).set_renderable(catalog_view)
        self.query_one("#reader-body", SelectableBody).set_renderable(reader_view)
