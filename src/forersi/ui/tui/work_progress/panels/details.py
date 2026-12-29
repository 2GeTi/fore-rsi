# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lower detail pane controller, file-preview caches, and shared/knowledge views."""

from __future__ import annotations

import asyncio
import re
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from rich.console import Group, RenderableType
from rich.markdown import Markdown
from rich.segment import Segment
from rich.style import Style
from rich.syntax import Syntax
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import ContentSwitcher, Tab, Tabs

from forersi.ui.tui.work_progress.graphs.sidecar_models import (
    CheckerVerdictNode,
    KnowledgeCardNode,
    WatchdogAuditNode,
    extract_watchdog_review_number,
)
from forersi.ui.tui.work_progress.graphs.team_cards import describe_member_activity
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    localize_knowledge_category,
    localize_workgroup_name,
)
from forersi.ui.tui.work_progress.panels.cost_tab import render_cost_view
from forersi.ui.tui.work_progress.panels.detail_widgets import (
    PROSE_MAX_WIDTH,
    TABLE_MAX_WIDTH,
    CleanMarkdown,
    DisclosureBody,
    MaxWidthBlock,
    OverviewNoteBlock,
    ProseText,
    SelectableBody,
    clean_inline_latex,
    format_inline_code_title,
    format_inline_disclosure_button,
    normalize_prose_markdown,
    read_companion_preview,
    read_document,
    section_heading,
    split_markdown_h2_sections,
    strip_markdown_inline,
    summarize_lead_text,
    syntax_theme_for_light,
)
from forersi.ui.tui.work_progress.panels.node_tabs import (
    clean_inline_record_markdown,
    render_experiments_view,
    render_proposal_view,
    render_provisional_proposal_view,
)
from forersi.ui.tui.work_progress.panels.overview_model import (
    OVERVIEW_NOTE_CELLS,
    BenchmarkSkeletonModel,
    build_overview_render_context,
)
from forersi.ui.tui.work_progress.panels.overview_tab import render_overview_view
from forersi.ui.tui.work_progress.session.node_projection import ProvisionalNode
from forersi.ui.tui.work_progress.session.node_timing import provisional_timing_signature
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.knowledge.markdown import HTML_COMMENT_RE
from forersi.workflow_runtimes.types import BASELINE_ID

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.app import WorkProgressApp
    from forersi.workflow_runtimes.knowledge.shared_docs import SharedDocEntry
    from forersi.workflow_runtimes.knowledge.store import CompanionAsset, KnowledgeEntry

__all__ = [
    "SESSION_TABS",
    "ProgressDetails",
]

SESSION_TABS = ("overview-tab", "cost-tab", "shared-tab", "knowledge-tab")
TAB_PANES: dict[str, tuple[str, str]] = {
    "overview-tab": ("overview-pane", "overview-body"),
    "cost-tab": ("cost-pane", "cost-body"),
    "shared-tab": ("shared-pane", "shared-body"),
    "knowledge-tab": ("knowledge-pane", "knowledge-body"),
    "proposal-tab": ("proposal-pane", "proposal-body"),
    "experiment": ("experiment-pane", "experiment-body"),
    "watchdog-tab": ("watchdog-pane", "watchdog-body"),
}
CHANNEL_MESSAGE_HEADING_RE = re.compile(
    r"^###\s+\[([0-9]{4}-([0-9]{2}-[0-9]{2}\s+[0-9]{2}:[0-9]{2})(?::[0-9]{2})?)\]\s+`?([^`\n]+?)`?\s*->\s*`?([^`\n]+?)`?\s*$",
    flags=re.MULTILINE,
)
SHARED_FILE_KIND_LABELS: dict[str, str] = {
    ".md": "Doc",
    ".markdown": "Doc",
    ".py": "Python",
    ".c": "C",
    ".cc": "C++",
    ".cpp": "C++",
    ".cxx": "C++",
    ".h": "C/C++",
    ".hpp": "C++",
    ".cu": "CUDA",
    ".cuh": "CUDA",
    ".rs": "Rust",
    ".sh": "Shell",
    ".bash": "Shell",
    ".zsh": "Shell",
    ".sql": "SQL",
    ".lua": "Lua",
    ".json": "Config",
    ".toml": "Config",
    ".yaml": "Config",
    ".yml": "Config",
    ".csv": "Data",
}
SYNTAX_LEXERS_BY_SUFFIX: dict[str, str] = {
    ".py": "python",
    ".j2": "jinja",
    ".jinja": "jinja",
    ".jinja2": "jinja",
    ".sh": "bash",
    ".bash": "bash",
    ".cu": "cpp",
    ".cuh": "cpp",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".c": "c",
    ".h": "c",
    ".hpp": "cpp",
    ".rs": "rust",
    ".sql": "sql",
    ".patch": "diff",
    ".diff": "diff",
    ".json": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
}


class ProgressDetails(Vertical):
    """Render session-wide tabs (`Overview`, `Cost & usage`, `Knowledge`) and selected node details.

    Owned by `WorkProgressApp`. Keeps `#detail-bar` strictly static (left-aligned tabs only),
    switches pre-mounted `ContentSwitcher` panes in O(1), and delegates `Overview`, `Cost & usage`,
    and node `Proposal`/`Experiments` rendering to focused view modules.
    """

    def __init__(self) -> None:
        """Initialize tab state, progressive-disclosure toggles, and per-pane render caches."""
        super().__init__(id="details")
        self.tab = "overview-tab"
        self.node_tab = "proposal-tab"
        self.pinned_session_tab = True
        self.section_states: dict[str, bool] = {}
        self.expanded_knowledge_keys: set[str] = set()
        self.expanded_knowledge_asset_keys: set[str] = set()
        self.expanded_shared_keys: set[str] = set()
        self.toggled_shared_keys: set[str] = set()
        self.file_cache: dict[Path, tuple[int, int, str, RenderableType | None]] = {}
        self.markdown_cache: OrderedDict[str, Markdown] = OrderedDict()
        self.disclosed_lines_cache: dict[tuple[object, ...], list[list[Segment]]] = {}
        self.pane_signatures: dict[str, object] = {}
        self.pane_render_history: dict[str, list[tuple[object, int, RenderableType]]] = {}
        self.overview_static_cache: (
            tuple[object, list[RenderableType], list[RenderableType]] | None
        ) = None
        self.overview_benchmark_cache: tuple[object, BenchmarkSkeletonModel] | None = None
        self._next_render_token: int = 1
        self.last_resize_width: int = -1
        self.read_error = ""

    @property
    def app(self) -> WorkProgressApp:
        """Return the owning `WorkProgressApp` instance."""
        return cast("WorkProgressApp", super().app)

    def compose(self) -> ComposeResult:
        """Mount the static left-aligned tab strip above pre-mounted `ContentSwitcher` panes."""
        with Horizontal(id="detail-bar"):
            tabs = Tabs(
                Tab(self.app.tr("Overview"), id="overview-tab"),
                Tab(self.app.tr("Cost & usage"), id="cost-tab"),
                Tab(self.app.tr("Message space"), id="shared-tab"),
                Tab(self.app.tr("Knowledge"), id="knowledge-tab"),
                Tab(self.app.tr("Proposal"), id="proposal-tab"),
                Tab(self.app.tr("Experiments"), id="experiment"),
                Tab(self.app.tr("Watchdog report"), id="watchdog-tab"),
                id="detail-tabs",
            )
            tabs.can_focus = False
            yield tabs
        with ContentSwitcher(initial="overview-pane", id="detail-switcher"):
            for pane_id, body_id in TAB_PANES.values():
                pane = DetailScroll(id=pane_id, classes="detail-pane")
                pane.can_focus = False
                with pane:
                    yield DetailBody(id=body_id)

    # ------------------------------------------------------------------
    # Tab synchronization, selection dispatch, and tab events
    # ------------------------------------------------------------------

    def reset_for_session(self) -> None:
        """Clear session-scoped render caches and node disclosures when switching sessions."""
        self.pane_signatures.clear()
        self.pane_render_history.clear()
        self.disclosed_lines_cache.clear()
        self.overview_static_cache = None
        self.overview_benchmark_cache = None
        self.reset_node_state()

    async def refresh_for_theme(self) -> None:
        """Clear theme-sensitive syntax/render caches and repaint after a dark/light switch."""
        self.file_cache.clear()
        self.pane_signatures.clear()
        self.pane_render_history.clear()
        self.overview_static_cache = None
        self.overview_benchmark_cache = None
        await self.refresh_file()
        self.show_selection()

    def reveal_knowledge_entry(self, entry: KnowledgeEntry) -> None:
        """Expand `entry` and its enclosing category sections when selected on the knowledge graph."""
        self.expanded_knowledge_keys.add(entry.unique_key)
        cat_label = localize_knowledge_category(entry.category_title, self.app.language)
        for sec_key in (
            "kb:all",
            "kb:session",
            "kb:mounted",
            f"kb:all:cat:{cat_label}",
            f"kb:session:cat:{cat_label}",
            f"kb:mounted:cat:{cat_label}",
        ):
            self.section_states[sec_key] = True

    def reset_node_state(self) -> None:
        """Collapse node-scoped disclosures and clear file errors when switching graph nodes."""
        for key in [k for k in self.section_states if k.startswith("node:")]:
            self.section_states.pop(key, None)
        self.read_error = ""

    def is_section_expanded(self, section_key: str, *, default: bool = True) -> bool:
        """Return whether `section_key` is currently expanded (`default` when untouched)."""
        return self.section_states.get(section_key, default)

    def toggle_section(self, section_key: str, *, default: bool = True) -> None:
        """Flip the expanded/collapsed state of `section_key`."""
        self.section_states[section_key] = not self.section_states.get(section_key, default)

    def discard_entry_companion_keys(self, entry_key: str) -> None:
        """Clear expanded companion-file disclosure keys belonging to `entry_key`."""
        prefix = f"{entry_key}::asset::"
        for key in [k for k in self.expanded_knowledge_asset_keys if k.startswith(prefix)]:
            self.expanded_knowledge_asset_keys.discard(key)

    def scroll_active_home(self) -> None:
        """Reset scroll position of the currently active tab pane without animation."""
        pane_id, _ = TAB_PANES.get(self.tab, ("overview-pane", "overview-body"))
        self.query_one(f"#{pane_id}", VerticalScroll).scroll_home(animate=False)

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        """Keep unhandled scroll-up ticks over `#detail-bar` inside `#details`."""
        event.stop()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        """Keep unhandled scroll-down ticks over `#detail-bar` inside `#details`."""
        event.stop()

    def on_mouse_scroll_left(self, event: events.MouseScrollLeft) -> None:
        """Keep horizontal trackpad ticks over `#details` isolated from `#graphs`."""
        event.stop()

    def on_mouse_scroll_right(self, event: events.MouseScrollRight) -> None:
        """Keep horizontal trackpad ticks over `#details` isolated from `#graphs`."""
        event.stop()

    def _lookup_cached_pane_render(
        self,
        pane_id: str,
        signature: object,
    ) -> tuple[int, RenderableType] | None:
        """Return `(token_id, renderable)` if `signature` is in `pane_id`'s bounded recent LRU."""
        entries = self.pane_render_history.get(pane_id)
        if not entries:
            return None
        for idx, (saved_sig, tok, saved_renderable) in enumerate(entries):
            if saved_sig == signature:
                if idx != len(entries) - 1:
                    entries.append(entries.pop(idx))
                return (tok, saved_renderable)
        return None

    def update_pane_if_changed(
        self,
        pane_id: str,
        body_id: str,
        signature: object,
        content: RenderableType,
    ) -> None:
        """Update `#<body_id>` only when `signature` differs from its last rendered value."""
        if self.pane_signatures.get(pane_id) == signature:
            return
        self.pane_signatures[pane_id] = signature
        hit = self._lookup_cached_pane_render(pane_id, signature)
        if hit is not None:
            token_id, resolved_content = hit
        else:
            token_id = self._next_render_token
            self._next_render_token += 1
            resolved_content = content
            history = self.pane_render_history.setdefault(pane_id, [])
            if len(history) >= 6:
                history.pop(0)
            history.append((signature, token_id, resolved_content))
        self.query_one(f"#{body_id}", SelectableBody).set_renderable(
            resolved_content,
            cache_token=token_id,
        )

    def sync_tabs_for_selection(self, *, node_clicked: bool = False) -> None:
        """Update visible tabs and active tab selection to match `self.app.selected`."""
        selected = self.app.selected
        view = self.app.view
        snap = view.snapshot
        is_watchdog = view.selected_watchdog_report(selected) is not None
        is_provisional = isinstance(selected, ProvisionalNode)
        has_item = view.selected_exploration_item(selected) is not None
        has_proposal = has_item or is_provisional
        is_knowledge_node = isinstance(selected, KnowledgeCardNode) or (
            isinstance(selected, CheckerVerdictNode) and selected.verdict == "knowledge_verified"
        )
        has_shared = bool(snap.shared_entries)
        has_knowledge = bool(snap.knowledge_entries)

        self.query_one("#overview-tab", Tab).display = True
        self.query_one("#cost-tab", Tab).display = True
        self.query_one("#shared-tab", Tab).display = has_shared
        self.query_one("#knowledge-tab", Tab).display = has_knowledge
        self.query_one("#proposal-tab", Tab).display = has_proposal
        self.query_one("#experiment", Tab).display = has_item
        self.query_one("#watchdog-tab", Tab).display = is_watchdog

        if node_clicked:
            if is_knowledge_node and has_knowledge:
                self.pinned_session_tab = True
                self.tab = "knowledge-tab"
            elif is_watchdog and not has_item:
                self.pinned_session_tab = False
                self.tab = "watchdog-tab"
            elif has_item and is_watchdog:
                self.pinned_session_tab = False
                if self.tab not in ("proposal-tab", "experiment", "watchdog-tab"):
                    self.tab = "watchdog-tab"
            elif is_provisional:
                self.pinned_session_tab = False
                self.tab = "proposal-tab"
            elif has_item:
                self.pinned_session_tab = False
                self.tab = self.node_tab
            else:
                self.pinned_session_tab = True
                self.tab = "overview-tab"
        elif self.pinned_session_tab and (
            self.tab == "cost-tab"
            or (self.tab == "shared-tab" and has_shared)
            or (self.tab == "knowledge-tab" and has_knowledge)
        ):
            pass
        elif (not is_watchdog and not has_proposal) or (
            self.pinned_session_tab
            and (bool(snap.task_goal) or snap.has_task_report or not has_proposal)
        ):
            if (
                self.tab not in ("overview-tab", "cost-tab")
                and not (self.tab == "shared-tab" and has_shared)
                and not (self.tab == "knowledge-tab" and has_knowledge)
            ):
                self.tab = "overview-tab"
        elif has_item and is_watchdog:
            if self.tab not in ("proposal-tab", "experiment", "watchdog-tab"):
                self.tab = "watchdog-tab"
        elif is_watchdog:
            self.tab = "watchdog-tab"
        elif is_provisional:
            self.tab = "proposal-tab"
        else:
            self.tab = self.node_tab

        tabs = self.query_one("#detail-tabs", Tabs)
        if tabs.active != self.tab:
            with tabs.prevent(Tabs.TabActivated):
                tabs.active = self.tab

    def on_resize(self, event: events.Resize) -> None:
        """Reflow responsive `Overview`, `Cost & usage`, `Proposal`, and `Experiments` views on resize."""
        if event.size.width <= 0 or event.size.width == self.last_resize_width:
            return
        self.last_resize_width = event.size.width
        if self.is_mounted and self.tab in (
            "overview-tab",
            "cost-tab",
            "proposal-tab",
            "experiment",
        ):
            self.show_selection()

    def available_content_width(self) -> int:
        """Return usable inner character width of `ProgressDetails` for adaptive table layout.

        Subtracts the `.detail-pane` horizontal padding (`2 + 2`) and its 1-cell vertical
        scrollbar so right-aligned table columns never lose their last cell to the scrollbar.
        """
        raw_width = self.size.width or self.app.size.width or TABLE_MAX_WIDTH
        return max(32, raw_width - 5)

    def show_selection(self) -> None:
        """Switch `#detail-switcher` to the active tab and refresh its body only if changed."""
        self.sync_tabs_for_selection()
        selected = self.app.selected
        view = self.app.view
        snap = view.snapshot
        lang = self.app.language
        pane_id, body_id = TAB_PANES[self.tab]
        switcher = self.query_one("#detail-switcher", ContentSwitcher)
        if switcher.current != pane_id:
            switcher.current = pane_id

        is_root = view.is_root_view
        session_scope = (view.session_directory, is_root)
        section_sig = tuple(sorted(self.section_states.items()))
        # Mode 1a: Leftmost session-wide `Overview` (concise goal, highlights, metrics, branches).
        if self.tab == "overview-tab":
            overview_ctx = build_overview_render_context(
                self,
                describe_member=lambda member, state: describe_member_activity(
                    member,
                    state,
                    snapshot=snap.team_snapshot,
                    language=lang,
                    effective_items_by_id=view.effective_items_by_id,
                ),
            )
            sig = overview_ctx.pane_signature
            if self.pane_signatures.get(pane_id) != sig:
                hit = self._lookup_cached_pane_render(pane_id, sig)
                self.update_pane_if_changed(
                    pane_id,
                    body_id,
                    sig,
                    hit[1] if hit is not None else render_overview_view(self, context=overview_ctx),
                )
            return

        # Mode 1b: Session-wide `Cost & usage` breakdown (`<session>/runtime/usage.json`).
        if self.tab == "cost-tab":
            pause_target = snap.pause_alerts.active_bar_target
            pause_sig = (
                pause_target.diagnostic
                if pause_target is not None
                else view.current_pause_diagnostic()
            )
            usage = snap.usage_summary
            hb_sig = tuple(sorted(snap.task_budgets.harness_budgets.items()))
            members_sig = tuple(
                (m.workgroup, m.agent, m.role, m.harness, m.models, m.usage) for m in usage.members
            )
            node_titles_sig = tuple(
                (it.exploration_id, it.name, it.reused_from) for it in snap.items
            )
            sig = (
                session_scope,
                lang,
                self.available_content_width(),
                usage.total,
                tuple(usage.by_harness.items()),
                tuple(usage.by_role.items()),
                tuple(usage.by_model.items()),
                snap.task_budgets.time_budget,
                snap.task_budgets.token_budget,
                snap.task_budgets.cost_budget,
                snap.pause_at_cost_usd,
                snap.pause_effective_spent_usd,
                hb_sig,
                snap.team_snapshot.quota_notices,
                snap.team_snapshot.oauth_pools,
                tuple(
                    (m.workgroup, m.agent, m.account_profile, m.account_label)
                    for m in snap.team_snapshot.members
                ),
                snap.workflow_state,
                snap.stop_reason,
                pause_sig,
                usage.experiment_seconds,
                usage.experiment_unit_seconds,
                round(usage.active_seconds or 0.0),
                members_sig,
                tuple(usage.by_node.items()),
                node_titles_sig,
                usage.unpriced_models,
                view.resource_telemetry,
                view.active_nodes_timing_signature(include_minutes=True),
                section_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, render_cost_view(self, usage))
            return

        # Mode 1c: Session-wide `Message space` (`<session>/shared/`).
        if self.tab == "shared-tab":
            expanded_sigs = tuple(
                (entry.key, self.file_cache.get(entry.path, (0, 0))[0])
                for entry in snap.shared_entries
                if self.is_shared_entry_expanded(entry)
            )
            sig = (
                session_scope,
                lang,
                snap.shared_entries,
                frozenset(self.expanded_shared_keys),
                frozenset(self.toggled_shared_keys),
                expanded_sigs,
                section_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, self.render_shared_view())
            return

        # Mode 1d: Session-wide `Knowledge` (`<session>/knowledge/` & mounted packages).
        if self.tab == "knowledge-tab":
            expanded_sigs = tuple(
                (
                    key,
                    self.file_cache.get(entry.path, (0, 0))[:2],
                    tuple(
                        (
                            asset.relative_path,
                            asset.origin,
                            asset_key in self.expanded_knowledge_asset_keys,
                            self.file_cache.get(asset.path, (0, 0))[:2]
                            if asset_key in self.expanded_knowledge_asset_keys
                            else (asset.mtime_ns, asset.size_bytes),
                        )
                        for asset in entry.companion_assets
                        for asset_key in (_companion_asset_key(key, asset.relative_path),)
                    ),
                )
                for entry in snap.knowledge_entries
                if (key := entry.unique_key) in self.expanded_knowledge_keys
            )
            sig = (
                session_scope,
                lang,
                snap.knowledge_entries,
                frozenset(self.expanded_knowledge_keys),
                frozenset(self.expanded_knowledge_asset_keys),
                expanded_sigs,
                section_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, self.render_knowledge_view())
            return

        # Mode 2: Watchdog or standalone Checker Markdown review selected from `ExplorationGraph`.
        selected_report = view.selected_watchdog_report(selected)
        selected_item = view.selected_exploration_item(selected)
        if selected_report is not None and (self.tab == "watchdog-tab" or selected_item is None):
            fallback_idx = (
                snap.report_paths.index(selected_report) + 1
                if selected_report in snap.report_paths
                else 1
            )
            number = (
                selected.review_number
                if isinstance(selected, WatchdogAuditNode)
                else (
                    selected.review_number
                    if (
                        isinstance(selected, CheckerVerdictNode)
                        and selected.review_number is not None
                    )
                    else extract_watchdog_review_number(selected_report, fallback=fallback_idx)
                )
            )
            report_title_key = "Review report" if view.is_checker_report_view else "Watchdog report"
            cached = self.file_cache.get(selected_report)
            stamp_subtitle = snap.report_timestamps.get(selected_report, "")
            sig = (
                session_scope,
                lang,
                selected_report,
                number,
                report_title_key,
                stamp_subtitle,
                snap.report_paths,
                cached[:2] if cached else None,
                self.read_error,
                section_sig,
            )
            if self.pane_signatures.get(pane_id) == sig:
                return
            header = section_heading(
                f"{self.app.tr(report_title_key)} #{number}",
                stamp_subtitle,
            )
            if self.read_error:
                review_body: RenderableType = Text(
                    f"{self.app.tr('Cannot read file')}: {self.read_error}"
                )
            elif cached is not None and cached[3] is not None:
                review_body = self.render_watchdog_markdown_sections(
                    number=number,
                    raw_text=cached[2],
                    fallback_markdown=cached[3],
                )
            else:
                review_body = Text(f"  {self.app.tr('Loading report…')}", style="dim")
            self.update_pane_if_changed(pane_id, body_id, sig, Group(header, Text(""), review_body))
            return

        # Mode 2b: Provisional pre-node authoring seat selected from `ExplorationGraph`.
        if isinstance(selected, ProvisionalNode):
            elapsed_s, has_elapsed = view.resolve_provisional_timing(selected)
            member_usage = next(
                (
                    m
                    for m in snap.usage_summary.members
                    if m.agent == selected.agent
                    and (not selected.workgroup or m.workgroup == selected.workgroup)
                ),
                None,
            )
            sig = (
                session_scope,
                lang,
                self.available_content_width(),
                selected,
                view.show_live_progress,
                view.is_completed_session,
                provisional_timing_signature(elapsed_s, has_elapsed=has_elapsed),
                member_usage.usage if member_usage is not None else None,
                section_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(
                    pane_id,
                    body_id,
                    sig,
                    render_provisional_proposal_view(
                        self,
                        selected,
                        elapsed_seconds=elapsed_s,
                        has_elapsed=has_elapsed,
                    ),
                )
            return

        # Mode 3: Exploration node (`Proposal` or `Experiments` tab).
        item = selected_item
        if item is None:
            self.update_pane_if_changed(pane_id, body_id, (session_scope, lang, None), Text(""))
            return

        vis = view.node_visual(item)
        status_label = vis.label
        blocker = vis.blocker
        timings_sig = view.resolve_item_phase_timings(
            item,
            status=vis.status,
            subphase=vis.subphase,
        ).display_signature()
        avail_width = self.available_content_width()
        eff_baselines = view.effective_baselines
        eff_items_by_id = view.effective_items_by_id
        baseline_sig = tuple(
            (key, base.value, base.source.exploration_id)
            for key, base in sorted(eff_baselines.items())
        )
        parent_id_set = set(item.parent_exploration_ids) | {BASELINE_ID}
        parent_items_sig = tuple(it for eid, it in eff_items_by_id.items() if eid in parent_id_set)
        node_usage_sig = (
            snap.usage_summary.by_node.get(item.exploration_id)
            if item.exploration_id is not None
            else None
        )
        node_sessions_sig = snap.node_inner_sessions.get(item.exploration_id or "", ())
        acct_sig = (
            snap.team_snapshot.oauth_pools,
            tuple(
                (m.workgroup, m.agent, m.account_profile, m.account_label)
                for m in snap.team_snapshot.members
            ),
        )
        if self.tab == "experiment":
            sig = (
                session_scope,
                lang,
                avail_width,
                item,
                status_label,
                timings_sig,
                baseline_sig,
                parent_items_sig,
                node_usage_sig,
                node_sessions_sig,
                acct_sig,
                section_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(
                    pane_id, body_id, sig, render_experiments_view(self, item)
                )
            return

        record_path = self.item_record_path(item)
        record_cached = self.file_cache.get(record_path) if record_path is not None else None
        sig = (
            session_scope,
            lang,
            avail_width,
            item,
            acct_sig,
            status_label,
            blocker,
            timings_sig,
            baseline_sig,
            parent_items_sig,
            snap.team_snapshot.members,
            node_usage_sig,
            node_sessions_sig,
            record_cached[:2] if record_cached else None,
            section_sig,
        )
        if self.pane_signatures.get(pane_id) != sig:
            self.update_pane_if_changed(pane_id, body_id, sig, render_proposal_view(self, item))

    @on(Tabs.TabActivated, "#detail-tabs")
    async def on_tabs_tab_activated(self, event: Tabs.TabActivated) -> None:
        """Switch active tab in O(1), remember node tab preference, and load uncached files."""
        if event.tab.id is None:
            return
        self.tab = event.tab.id
        self.pinned_session_tab = self.tab in SESSION_TABS
        if self.tab in ("proposal-tab", "experiment"):
            self.node_tab = self.tab
        self.read_error = ""
        self.show_selection()
        await self.refresh_file()

    # ------------------------------------------------------------------
    # `Message space` (`shared/`) and `Knowledge` (`knowledge/`)
    # ------------------------------------------------------------------

    def render_knowledge_view(self) -> RenderableType:
        """Render expandable session `knowledge/` and mounted knowledge package articles."""
        knowledge_entries = self.app.view.snapshot.knowledge_entries
        if not knowledge_entries:
            return Text(self.app.tr("No knowledge entries yet"), style="dim")

        session_entries = [e for e in knowledge_entries if e.source == "session"]
        mounted_entries = [e for e in knowledge_entries if e.source != "session"]
        parts: list[RenderableType] = []
        sections = (
            ("kb:session", "Session knowledge", session_entries),
            ("kb:mounted", "Mounted knowledge", mounted_entries),
        )
        active_sections = [(k, lbl, items) for k, lbl, items in sections if items]
        if len(active_sections) == 1:
            active_sections = [("kb:all", "Knowledge", active_sections[0][2])]

        for sec_key, label_key, entries in active_sections:
            if parts:
                parts.append(Text(""))
            sec_heading, sec_expanded = self.collapsible_section_heading(
                self.app.tr(label_key),
                section_key=sec_key,
                subtitle=str(len(entries)),
            )
            parts.append(sec_heading)
            if not sec_expanded:
                continue

            by_category: dict[str, list[KnowledgeEntry]] = defaultdict(list)
            for entry in entries:
                cat_label = localize_knowledge_category(entry.category_title, self.app.language)
                by_category[cat_label].append(entry)
            use_category_groups = len(by_category) >= 2 and len(entries) >= 4
            if use_category_groups:
                for cat_idx, (cat_title, cat_entries) in enumerate(by_category.items()):
                    if cat_idx > 0:
                        parts.append(Text(""))
                    cat_heading, cat_expanded = self.collapsible_section_heading(
                        cat_title,
                        section_key=f"{sec_key}:cat:{cat_title}",
                        subtitle=str(len(cat_entries)),
                        indent="  ",
                    )
                    parts.append(cat_heading)
                    if cat_expanded:
                        self.append_knowledge_entry_rows(
                            parts,
                            cat_entries,
                            indent="    ",
                            show_category_badge=False,
                        )
            else:
                self.append_knowledge_entry_rows(
                    parts,
                    entries,
                    indent="  ",
                    show_category_badge=True,
                )
        return Group(*parts)

    def append_knowledge_entry_rows(
        self,
        parts: list[RenderableType],
        entries: list[KnowledgeEntry],
        *,
        indent: str,
        show_category_badge: bool,
    ) -> None:
        """Append expandable knowledge article headers, default-collapsed companion rows, and collapse pills."""
        for idx, entry in enumerate(entries):
            if idx > 0:
                parts.append(Text(""))
            entry_key = entry.unique_key
            expanded = entry_key in self.expanded_knowledge_keys
            companion_assets = entry.companion_assets
            local_asset_count = sum(1 for asset in companion_assets if asset.origin == "local")
            if not companion_assets:
                files_tag = ""
            elif entry.package_origin not in ("local", "user", "session") and local_asset_count > 0:
                files_tag = self.app.tr("{count} files ({local_count} local)").format(
                    count=len(companion_assets),
                    local_count=local_asset_count,
                )
            elif len(companion_assets) == 1:
                files_tag = self.app.tr("1 file")
            else:
                files_tag = self.app.tr("{count} files").format(count=len(companion_assets))

            if entry.source == "session":
                pkg_tag = self.app.tr("Session entry")
            elif entry.package_origin in ("local", "user"):
                local_lbl = self.app.tr("local")
                pkg_tag = f"{entry.package_name} ({local_lbl})" if entry.package_name else local_lbl
            else:
                pkg_tag = entry.package_name
            badge_bits: list[str] = []
            if pkg_tag:
                badge_bits.append(pkg_tag)
            if show_category_badge:
                badge_bits.append(
                    localize_knowledge_category(entry.category_title, self.app.language)
                )
            if files_tag:
                badge_bits.append(files_tag)
            badge = "  ".join(badge_bits)
            parts.append(
                self.collapsible_header(
                    entry.title,
                    expanded=expanded,
                    action=f"toggle_knowledge_entry({entry_key!r})",
                    badge=badge,
                    indent=indent,
                )
            )
            if expanded:
                body = self.render_disclosed_document(
                    entry.path, fallback=entry.summary, title=entry.title
                )
                doc_sig = self.file_cache.get(entry.path, (0, 0))[:2]
                expanded_blocks: list[RenderableType] = [
                    MaxWidthBlock(body, max_width=PROSE_MAX_WIDTH)
                ]
                asset_sigs: list[tuple[str, str, bool, int, int]] = []
                if companion_assets:
                    expanded_blocks.append(Text(""))
                    expanded_blocks.append(
                        Text(
                            self.app.tr("Companion files ({count})").format(
                                count=len(companion_assets)
                            ),
                            style="bold",
                        )
                    )
                    for asset in companion_assets:
                        asset_key = _companion_asset_key(entry_key, asset.relative_path)
                        asset_expanded = asset_key in self.expanded_knowledge_asset_keys
                        origin_lbl, stats_lbl = self.companion_asset_meta_badge(asset)
                        expanded_blocks.append(
                            self.render_companion_asset_header(
                                asset.relative_path,
                                expanded=asset_expanded,
                                action=f"toggle_knowledge_asset({asset_key!r})",
                                origin_label=origin_lbl,
                                is_local=(asset.origin == "local"),
                                stats_label=stats_lbl,
                            )
                        )
                        if asset_expanded:
                            cached_asset = self.file_cache.get(asset.path)
                            is_md_asset = asset.path.suffix.lower() in (".md", ".markdown")
                            asset_max_w = PROSE_MAX_WIDTH if is_md_asset else TABLE_MAX_WIDTH
                            if cached_asset is None:
                                asset_sigs.append(
                                    (
                                        asset.relative_path,
                                        asset.origin,
                                        True,
                                        asset.mtime_ns,
                                        asset.size_bytes,
                                    )
                                )
                                asset_preview: RenderableType = Text(
                                    self.app.tr("Loading file…"),
                                    style="dim",
                                )
                            elif cached_asset[3] is None:
                                asset_sigs.append(
                                    (
                                        asset.relative_path,
                                        asset.origin,
                                        True,
                                        cached_asset[0],
                                        cached_asset[1],
                                    )
                                )
                                asset_preview = Text(
                                    f"({self.app.tr('Empty file')})",
                                    style="dim",
                                )
                            else:
                                asset_sigs.append(
                                    (
                                        asset.relative_path,
                                        asset.origin,
                                        True,
                                        cached_asset[0],
                                        cached_asset[1],
                                    )
                                )
                                asset_preview = cached_asset[3]
                            collapse_file_btn = format_inline_disclosure_button(
                                expanded=True,
                                expand_label=self.app.tr("Expand"),
                                collapse_label=self.app.tr("Collapse file"),
                                action=f"collapse_knowledge_asset({asset_key!r})",
                            )
                            expanded_blocks.append(
                                OverviewNoteBlock(
                                    Group(asset_preview, Text(""), collapse_file_btn),
                                    max_width=asset_max_w,
                                    rail_text="  │ ",
                                )
                            )
                        else:
                            asset_sigs.append(
                                (
                                    asset.relative_path,
                                    asset.origin,
                                    False,
                                    asset.mtime_ns,
                                    asset.size_bytes,
                                )
                            )
                expanded_blocks.append(Text(""))
                expanded_blocks.append(
                    format_inline_disclosure_button(
                        expanded=True,
                        expand_label=self.app.tr("Expand"),
                        collapse_label=self.app.tr("Collapse entry"),
                        action=f"collapse_knowledge_entry({entry_key!r})",
                    )
                )
                parts.append(
                    DisclosureBody(
                        Group(*expanded_blocks),
                        cache_key=(
                            "kb_entry",
                            entry_key,
                            doc_sig,
                            tuple(asset_sigs),
                            self.app.language,
                        ),
                        cache_store=self.disclosed_lines_cache,
                    )
                )
            elif entry.summary:
                cleaned_summary = strip_markdown_inline(entry.summary)
                snippet, _ = summarize_lead_text(cleaned_summary, OVERVIEW_NOTE_CELLS)
                parts.append(
                    MaxWidthBlock(
                        ProseText(snippet, style="dim"),
                        max_width=PROSE_MAX_WIDTH,
                        indent=f"{indent}  ",
                    )
                )

    def companion_asset_meta_badge(self, asset: CompanionAsset) -> tuple[str, str]:
        """Format `(origin_label, stats_label)` purely from off-thread `CompanionAsset` fields."""
        origin_label = self.app.tr(asset.origin)
        size_str = _format_companion_byte_size(asset.size_bytes)
        if asset.line_count is None:
            stats_label = self.app.tr("binary ({size})").format(size=size_str)
        elif asset.line_count == 1:
            stats_label = (
                self.app.tr("1 line ({size})").format(size=size_str).replace("1 ", "1\u00a0", 1)
            )
        else:
            prefix = f"{asset.line_count} "
            stats_label = (
                self.app.tr("{count} lines ({size})")
                .format(count=asset.line_count, size=size_str)
                .replace(prefix, f"{asset.line_count}\u00a0", 1)
            )
        return (origin_label, stats_label)

    def render_companion_asset_header(
        self,
        relative_path: str,
        *,
        expanded: bool,
        action: str,
        origin_label: str,
        is_local: bool,
        stats_label: str,
    ) -> ProseText:
        """Build a clean single-line `▸ code_refs.md  公开  28 行 (1.1 KB)` disclosure header."""
        click_meta = {"@click": action}
        link_style = Style(color=COLOR_BLUE, bold=expanded, meta=click_meta)
        icon = "▾" if expanded else "▸"
        header = ProseText(justify="left")
        header.append(f"{icon}\u00a0{relative_path}", style=link_style)
        origin_style = (
            Style(color=COLOR_AMBER, bold=True, meta=click_meta)
            if is_local
            else Style(dim=True, meta=click_meta)
        )
        header.append(f"  {origin_label}", style=origin_style)
        header.append(f"  {stats_label}", style=Style(dim=True, meta=click_meta))
        return header

    def scroll_anchor_if_above(
        self,
        pane_id: str,
        body_id: str,
        header_action: str,
        *,
        before_scroll_y: float,
    ) -> None:
        """Smoothly keep a collapsed section, card, or companion file header in view."""
        pane = self.query_one(f"#{pane_id}", VerticalScroll)
        body = self.query_one(f"#{body_id}", SelectableBody)
        target_line = body.find_action_line(header_action)
        if target_line is None or before_scroll_y <= target_line:
            return
        desired_y = max(0, target_line - 1)
        pane.scroll_to(y=desired_y, animate=False)
        self.app.call_after_refresh(lambda: pane.scroll_to(y=desired_y, animate=False))

    def is_shared_entry_expanded(self, entry: SharedDocEntry) -> bool:
        """Return whether `entry` is expanded (`shared/messages/global.md` opens by default)."""
        if entry.key in self.toggled_shared_keys:
            return entry.key in self.expanded_shared_keys
        if entry.key in self.expanded_shared_keys:
            return True
        return entry.key == "shared/messages/global.md" and entry.message_count > 0

    def render_shared_view(self) -> RenderableType:
        """Render expandable cross-workgroup messages and files from `<session>/shared/`."""
        entries = self.app.view.snapshot.shared_entries
        if not entries:
            return Text(self.app.tr("No messages in message space yet"), style="dim")

        by_group: dict[str, list[SharedDocEntry]] = defaultdict(list)
        for entry in entries:
            by_group[entry.group].append(entry)

        def shared_group_rank(group_key: str) -> tuple[int, str]:
            if group_key == "messages (global)":
                return (0, "")
            if group_key.startswith("workgroup:"):
                return (1, group_key)
            if group_key == "messages (direct)":
                return (2, "")
            if group_key == "":
                return (3, "")
            return (4, group_key)

        folder_label_keys = {
            "benchmarks": "Shared benchmarks",
            "profiles": "Shared profiles",
            "tools": "Shared tools",
            "sim": "Shared simulators",
            "scripts": "Shared scripts",
            "fixtures": "Shared fixtures",
        }
        group_order = sorted(by_group, key=shared_group_rank)
        parts: list[RenderableType] = []
        for group in group_order:
            group_entries = by_group[group]
            if not group_entries:
                continue
            if parts:
                parts.append(Text(""))
            count = len(group_entries)
            if group == "":
                heading = self.app.tr("Global shared")
            elif group == "messages (global)":
                heading = self.app.tr("Global messages")
            elif group.startswith("workgroup:"):
                wg_name = localize_workgroup_name(
                    group.removeprefix("workgroup:"), self.app.language
                )
                heading = self.app.tr("Workgroup {name}").format(name=wg_name)
            elif group == "messages (direct)":
                heading = self.app.tr("Direct messages")
            elif folder_key := folder_label_keys.get(group):
                heading = self.app.tr(folder_key)
            elif self.app.language == "zh":
                heading = self.app.tr("Shared module {name}").format(name=group)
            else:
                heading = group
            group_heading, group_expanded = self.collapsible_section_heading(
                heading,
                section_key=f"shared:group:{group or 'global'}",
                subtitle=str(count),
            )
            parts.append(group_heading)
            if not group_expanded:
                continue
            for idx, entry in enumerate(group_entries):
                if idx > 0:
                    parts.append(Text(""))
                expanded = self.is_shared_entry_expanded(entry)
                display_title = format_shared_entry_title(self, entry)
                parts.append(
                    self.collapsible_header(
                        display_title,
                        expanded=expanded,
                        action=f"toggle_shared_entry({entry.key!r})",
                        badge=format_shared_entry_badge(self, entry),
                        indent="  ",
                    )
                )
                if expanded:
                    if entry.is_message_channel:
                        body = self.render_disclosed_message_channel(
                            entry.path,
                            fallback=self.app.tr("Loading file…"),
                        )
                    else:
                        body = self.render_disclosed_document(
                            entry.path,
                            fallback=self.app.tr("Loading file…"),
                            title=entry.title if entry.is_markdown else None,
                        )
                    max_w = PROSE_MAX_WIDTH if entry.is_markdown else TABLE_MAX_WIDTH
                    file_sig = self.file_cache.get(entry.path, (0, 0))[:2]
                    cache_k = (
                        ("shared", entry.key, file_sig, self.app.language)
                        if file_sig != (0, 0)
                        else None
                    )
                    parts.append(
                        DisclosureBody(
                            body,
                            max_width=max_w,
                            cache_key=cache_k,
                            cache_store=self.disclosed_lines_cache,
                        )
                    )
                elif entry.summary:
                    cleaned_summary = strip_markdown_inline(entry.summary)
                    snippet, _ = summarize_lead_text(cleaned_summary, OVERVIEW_NOTE_CELLS)
                    parts.append(
                        MaxWidthBlock(
                            ProseText(snippet, style="dim"),
                            max_width=PROSE_MAX_WIDTH,
                            indent="    ",
                        )
                    )
        return Group(*parts)

    def render_disclosed_message_channel(self, path: Path, *, fallback: str) -> RenderableType:
        """Format an expanded message channel newest-first with localized `sender → target   time` headers."""
        cached = self.file_cache.get(path)
        raw_source = cached[2] if (cached is not None and cached[3] is not None) else ""
        if not raw_source.strip():
            return Text(fallback, style="dim")
        source = raw_source.lstrip("\ufeff").strip()
        lines = source.splitlines()
        if lines and lines[0].lstrip().startswith("# "):
            source = "\n".join(lines[1:]).strip()

        matches = list(CHANNEL_MESSAGE_HEADING_RE.finditer(source))
        if not matches:
            return self.cached_markdown(source) if source else Text(fallback, style="dim")

        lang = self.app.language
        formatted_messages: list[str] = []
        total = len(matches)
        for idx, match in enumerate(matches):
            stamp = match.group(2).strip()
            sender = format_message_endpoint(match.group(3).strip(), lang, self.app.tr)
            target = format_message_endpoint(match.group(4).strip(), lang, self.app.tr)
            body_start = match.end()
            body_end = matches[idx + 1].start() if idx + 1 < total else len(source)
            body = source[body_start:body_end].strip()
            header = f"#### {sender} → {target}   {stamp}"
            formatted_messages.append(f"{header}\n\n{body}" if body else header)

        formatted_messages.reverse()
        combined = "\n\n---\n\n".join(formatted_messages).strip()
        return self.cached_markdown(combined) if combined else Text(fallback, style="dim")

    def render_disclosed_document(
        self, path: Path, *, fallback: str, title: str | None
    ) -> RenderableType:
        """Render a cached preview, omitting a leading Markdown heading that repeats the title."""
        cached = self.file_cache.get(path)
        if cached is None:
            return Text(fallback, style="dim")
        if cached[3] is None:
            return (
                Text(fallback, style="dim")
                if fallback and fallback != self.app.tr("Loading file…")
                else Text(f"({self.app.tr('Empty file')})", style="dim")
            )
        if title is None:
            return cached[3]

        source = cached[2].lstrip("\ufeff").lstrip()
        while comment := HTML_COMMENT_RE.match(source):
            source = source[comment.end() :].lstrip()
        heading, _, body = source.partition("\n")
        prefix = re.match(r"#{1,6}[ \t]+", heading)
        if prefix and HTML_COMMENT_RE.sub("", heading[prefix.end() :]).strip() == title:
            stripped_body = body.strip()
            return (
                self.cached_markdown(stripped_body)
                if stripped_body
                else Text(fallback, style="dim")
            )
        return cached[3]

    def render_watchdog_markdown_sections(
        self,
        *,
        number: int,
        raw_text: str,
        fallback_markdown: RenderableType,
    ) -> RenderableType:
        """Render a Watchdog review with collapsible `##` sections when 2+ sections exist."""
        preamble, h2_sections = split_markdown_h2_sections(raw_text)
        if len(h2_sections) < 2:
            return MaxWidthBlock(fallback_markdown, max_width=PROSE_MAX_WIDTH, indent="  ")
        blocks: list[RenderableType] = []
        if preamble:
            lead_lines = preamble.splitlines()
            if lead_lines and re.match(r"^#[ \t]+", lead_lines[0].strip()):
                preamble = "\n".join(lead_lines[1:]).strip()
            if preamble:
                blocks.append(
                    MaxWidthBlock(
                        self.cached_markdown(preamble),
                        max_width=PROSE_MAX_WIDTH,
                        indent="  ",
                    )
                )
        for idx, (sec_title, sec_body) in enumerate(h2_sections):
            if blocks:
                blocks.append(Text(""))
            sec_heading, sec_expanded = self.collapsible_section_heading(
                sec_title,
                section_key=f"watchdog:{number}:{idx}",
                indent="  ",
            )
            blocks.append(sec_heading)
            if sec_expanded and sec_body:
                blocks.append(
                    DisclosureBody(
                        MaxWidthBlock(self.cached_markdown(sec_body), max_width=PROSE_MAX_WIDTH)
                    )
                )
        return Group(*blocks)

    # ------------------------------------------------------------------
    # Shared disclosure header and Markdown file-caching helpers
    # ------------------------------------------------------------------

    def collapsible_section_heading(
        self,
        title: str,
        *,
        section_key: str,
        subtitle: str = "",
        default_expanded: bool = True,
        indent: str = "",
        action: str | None = None,
    ) -> tuple[ProseText, bool]:
        """Build a clickable `▍ ▾/▸ Title   subtitle` major section header and return `(heading, expanded)`."""
        expanded = self.is_section_expanded(section_key, default=default_expanded)
        resolved_action = (
            action
            if action is not None
            else f"toggle_section({section_key!r}, {default_expanded!r})"
        )
        icon = "▾" if expanded else "▸"
        clean_title = clean_inline_latex(title.replace("`", ""))
        heading = ProseText(indent, justify="left")
        if not indent:
            heading.append(
                "▍\u00a0",
                style=Style(color=COLOR_BLUE, bold=True, meta={"@click": resolved_action}),
            )
            heading.append(
                f"{icon}\u00a0",
                style=Style(color=COLOR_BLUE, meta={"@click": resolved_action}),
            )
            heading.append(
                clean_title,
                style=Style(bold=True, meta={"@click": resolved_action}),
            )
        else:
            heading.append(
                f"{icon}\u00a0{clean_title}",
                style=Style(
                    color=COLOR_BLUE,
                    bold=expanded,
                    meta={"@click": resolved_action},
                ),
            )
        if subtitle:
            heading.append(f"   {subtitle}", style="dim")
        return heading, expanded

    def collapsible_header(
        self,
        title: str,
        *,
        expanded: bool,
        action: str,
        badge: str = "",
        indent: str = "",
    ) -> ProseText:
        """Build a clean minimal `▸/▾ Title  badge` clickable disclosure header."""
        link_style = Style(color=COLOR_BLUE, bold=expanded, meta={"@click": action})
        code_style = Style(color=COLOR_BLUE, bold=True, meta={"@click": action})
        icon = "▾" if expanded else "▸"
        header = ProseText(indent, justify="left")
        header.append(f"{icon}\u00a0", style=link_style)
        header.append_text(
            format_inline_code_title(title, base_style=link_style, code_style=code_style)
        )
        if badge:
            header.append(f"  {badge}", style="dim")
        return header

    def item_record_path(self, item: ExplorationItem) -> Path | None:
        """Return `<session>/explorations/<id>-<name>/record.md` for `item`, or `None`."""
        resolved = self.app.view.resolve_item_record_path(item)
        return resolved[0] if resolved is not None else None

    def cached_markdown(self, source: str) -> Markdown:
        """Return an LRU-cached `CleanMarkdown` instance for `source` across node switches."""
        normalized = normalize_prose_markdown(source)
        cached = self.markdown_cache.get(normalized)
        if cached is not None:
            self.markdown_cache.move_to_end(normalized)
            return cached
        rendered = CleanMarkdown(normalized)
        self.markdown_cache[normalized] = rendered
        while len(self.markdown_cache) > 256:
            self.markdown_cache.popitem(last=False)
        return rendered

    async def cache_markdown_file(
        self,
        path: Path,
        root: Path | None,
        *,
        allow_binary: bool = False,
        record_item: ExplorationItem | None = None,
    ) -> tuple[bool, str]:
        """Stat, read, and parse `path` off-thread when `(mtime_ns, size)` changes."""
        cached = self.file_cache.get(path)
        prev_signature = cached[:2] if cached is not None else None
        is_light = not self.app.current_theme.dark

        def stat_and_parse() -> tuple[
            Literal["missing", "unchanged", "loaded"],
            tuple[int, int] | None,
            str,
            RenderableType | None,
            tuple[str, Markdown] | None,
        ]:
            try:
                st = path.stat()
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                return ("missing", None, "", None, None)
            if prev_signature is not None and sig == prev_signature:
                return ("unchanged", sig, "", None, None)

            if allow_binary:
                raw_text, is_binary = read_companion_preview(path, root)
                if is_binary:
                    return (
                        "loaded",
                        sig,
                        "",
                        CleanMarkdown(f"*({st.st_size:,} bytes binary file)*"),
                        None,
                    )
            else:
                raw_text = read_document(path, root)
            stripped_text = raw_text.strip()
            if not stripped_text:
                return ("loaded", sig, raw_text, None, None)
            if record_item is not None:
                cleaned_record = clean_inline_record_markdown(
                    raw_text,
                    item=record_item,
                )
                norm_record = normalize_prose_markdown(cleaned_record)
                prewarmed_record = (
                    (norm_record, CleanMarkdown(norm_record)) if norm_record.strip() else None
                )
                return ("loaded", sig, raw_text, None, prewarmed_record)
            if path.suffix.lower() in (".md", ".markdown"):
                return ("loaded", sig, raw_text, CleanMarkdown(stripped_text), None)
            lexer = SYNTAX_LEXERS_BY_SUFFIX.get(path.suffix.lower(), "text")
            code_lines = stripped_text.splitlines()
            max_preview_lines = 240
            if len(code_lines) > max_preview_lines:
                omitted = len(code_lines) - max_preview_lines
                preview_text = (
                    "\n".join(code_lines[:max_preview_lines])
                    + f"\n\n# … ({omitted} more lines in {path.name})"
                )
            else:
                preview_text = stripped_text
            return (
                "loaded",
                sig,
                raw_text,
                Syntax(
                    preview_text,
                    lexer,
                    theme=syntax_theme_for_light(is_light),
                    word_wrap=True,
                    background_color="default",
                ),
                None,
            )

        try:
            outcome, signature, text, rendered_doc, prewarmed = await asyncio.to_thread(
                stat_and_parse
            )
            if outcome == "missing" or signature is None:
                removed = self.file_cache.pop(path, None) is not None
                return (removed, "")
            if outcome == "unchanged":
                return (False, "")
            if prewarmed is not None:
                norm_key, md_obj = prewarmed
                self.markdown_cache[norm_key] = md_obj
                self.markdown_cache.move_to_end(norm_key)
                while len(self.markdown_cache) > 256:
                    self.markdown_cache.popitem(last=False)
            self.file_cache[path] = (signature[0], signature[1], text, rendered_doc)
            return (True, "")
        except (OSError, UnicodeError) as exc:
            self.file_cache.pop(path, None)
            return (True, str(exc))

    async def refresh_file(self) -> None:
        """Load expanded shared/knowledge/record entries or Watchdog/Checker Markdown when changed."""
        if self.tab == "shared-tab":
            await self.refresh_expanded_shared_files()
            return
        if self.tab == "knowledge-tab":
            await self.refresh_expanded_knowledge_files()
            return
        view = self.app.view
        selected_report = view.selected_watchdog_report(self.app.selected)
        selected_item = view.selected_exploration_item(self.app.selected)
        if selected_report is not None and (self.tab == "watchdog-tab" or selected_item is None):
            changed, error = await self.cache_markdown_file(
                selected_report, self.app.watchdog_reports_directory
            )
            if view.selected_watchdog_report(self.app.selected) != selected_report:
                return
            if changed or error != self.read_error:
                self.read_error = error
                self.show_selection()
            return
        if selected_item is not None and self.tab == "proposal-tab":
            resolved_rec = view.resolve_item_record_path(selected_item)
            if resolved_rec is not None:
                record_path, record_root = resolved_rec
                changed, _ = await self.cache_markdown_file(
                    record_path,
                    record_root,
                    record_item=selected_item,
                )
                if (
                    changed
                    and view.selected_exploration_item(self.app.selected) == selected_item
                    and self.tab == "proposal-tab"
                ):
                    self.show_selection()

    async def refresh_expanded_shared_files(self) -> None:
        """Load and cache any expanded `Message space` documents or files when changed."""
        updated = False
        for entry in self.app.view.snapshot.shared_entries:
            if not self.is_shared_entry_expanded(entry):
                continue
            changed, _ = await self.cache_markdown_file(entry.path, entry.root)
            updated = updated or changed
        if updated and self.tab == "shared-tab":
            self.show_selection()

    async def refresh_expanded_knowledge_files(self) -> None:
        """Load and cache expanded knowledge Markdown articles and only explicitly expanded companion files."""
        updated = False
        for entry in self.app.view.snapshot.knowledge_entries:
            entry_key = entry.unique_key
            if entry_key not in self.expanded_knowledge_keys:
                continue
            entry_root = entry.path.parent.parent.resolve()
            changed, _ = await self.cache_markdown_file(entry.path, entry_root)
            updated = updated or changed
            for asset in entry.companion_assets:
                asset_key = _companion_asset_key(entry_key, asset.relative_path)
                if asset_key not in self.expanded_knowledge_asset_keys:
                    continue
                asset_changed, _ = await self.cache_markdown_file(
                    asset.path,
                    asset.containment_root,
                    allow_binary=True,
                )
                updated = updated or asset_changed
        if updated and self.tab == "knowledge-tab":
            self.show_selection()


class DetailBody(SelectableBody):
    """Selectable detail surface handling local section, shared, and knowledge disclosure clicks."""

    @property
    def _details(self) -> ProgressDetails:
        """Return the enclosing `ProgressDetails` owner."""
        return cast("WorkProgressApp", self.app).details

    async def action_toggle_knowledge_entry(self, entry_key: str) -> None:
        """Expand or collapse one knowledge article inside `ProgressDetails`."""
        details = self._details
        if entry_key in details.expanded_knowledge_keys:
            details.expanded_knowledge_keys.remove(entry_key)
            details.discard_entry_companion_keys(entry_key)
            details.show_selection()
            return
        details.expanded_knowledge_keys.add(entry_key)
        await details.refresh_file()
        details.show_selection()

    def action_collapse_knowledge_entry(self, entry_key: str) -> None:
        """Collapse `entry_key` from its bottom pill and keep its header smoothly in view."""
        details = self._details
        if entry_key not in details.expanded_knowledge_keys:
            return
        before_y = details.query_one("#knowledge-pane", VerticalScroll).scroll_y
        details.expanded_knowledge_keys.discard(entry_key)
        details.discard_entry_companion_keys(entry_key)
        details.show_selection()
        details.scroll_anchor_if_above(
            "knowledge-pane",
            "knowledge-body",
            f"toggle_knowledge_entry({entry_key!r})",
            before_scroll_y=before_y,
        )

    async def action_toggle_knowledge_asset(self, asset_key: str) -> None:
        """Expand or collapse one companion file inside an expanded knowledge card."""
        details = self._details
        if asset_key in details.expanded_knowledge_asset_keys:
            details.expanded_knowledge_asset_keys.discard(asset_key)
            details.show_selection()
            return
        details.expanded_knowledge_asset_keys.add(asset_key)
        await details.refresh_file()
        details.show_selection()

    def action_collapse_knowledge_asset(self, asset_key: str) -> None:
        """Collapse `asset_key` from its bottom pill and keep its header smoothly in view."""
        details = self._details
        if asset_key not in details.expanded_knowledge_asset_keys:
            return
        before_y = details.query_one("#knowledge-pane", VerticalScroll).scroll_y
        details.expanded_knowledge_asset_keys.discard(asset_key)
        details.show_selection()
        details.scroll_anchor_if_above(
            "knowledge-pane",
            "knowledge-body",
            f"toggle_knowledge_asset({asset_key!r})",
            before_scroll_y=before_y,
        )

    async def action_toggle_shared_entry(self, entry_key: str) -> None:
        """Expand or collapse one shared profile, runbook, or benchmark script."""
        details = self._details
        entry = next(
            (e for e in details.app.view.snapshot.shared_entries if e.key == entry_key),
            None,
        )
        currently_open = (
            details.is_shared_entry_expanded(entry)
            if entry is not None
            else (entry_key in details.expanded_shared_keys)
        )
        details.toggled_shared_keys.add(entry_key)
        if currently_open:
            details.expanded_shared_keys.discard(entry_key)
            details.show_selection()
            return
        details.expanded_shared_keys.add(entry_key)
        await details.refresh_file()
        details.show_selection()

    def action_toggle_section(self, section_key: str, default_expanded: bool = True) -> None:
        """Expand or collapse any section across `Overview`, `Cost`, `Proposal`, or `Experiments`."""
        details = self._details
        was_expanded = details.is_section_expanded(section_key, default=default_expanded)
        overview_anchor = {
            "overview:goal_full": "toggle_section('overview:goal', True)",
            "overview:pause_diag_full": "toggle_section('overview:pause_diag', True)",
        }.get(section_key)
        before_y = (
            details.query_one("#overview-pane", VerticalScroll).scroll_y
            if (was_expanded and overview_anchor is not None)
            else 0.0
        )
        details.toggle_section(section_key, default=default_expanded)
        details.show_selection()
        if was_expanded and overview_anchor is not None:
            details.scroll_anchor_if_above(
                "overview-pane",
                "overview-body",
                overview_anchor,
                before_scroll_y=before_y,
            )


class DetailScroll(VerticalScroll):
    """Vertical detail scroller keeping trackpad scroll ticks strictly isolated inside `#details`."""

    def on_mouse_scroll_left(self, event: events.MouseScrollLeft) -> None:
        """Absorb diagonal horizontal trackpad ticks inside `#details` so `#graphs` never jitters."""
        event.stop()

    def on_mouse_scroll_right(self, event: events.MouseScrollRight) -> None:
        """Absorb diagonal horizontal trackpad ticks inside `#details` so `#graphs` never jitters."""
        event.stop()


def format_message_endpoint(raw: str, language: str, tr: object) -> str:
    """Format `watchdogs/watchdog-1`, `workgroup:explorers`, or `global` into a clean human label."""
    translate_fn = tr if callable(tr) else (lambda s: s)
    cleaned = raw.strip()
    if cleaned == "global":
        return str(translate_fn("Team broadcast"))
    if cleaned.startswith("workgroup:"):
        wg = cleaned.removeprefix("workgroup:").strip()
        return localize_workgroup_name(wg, "zh" if language == "zh" else "en")
    if cleaned.startswith("member:"):
        cleaned = cleaned.removeprefix("member:").strip()
    if "/" in cleaned:
        wg, agent = cleaned.split("/", 1)
        wg_label = localize_workgroup_name(wg, "zh" if language == "zh" else "en")
        return f"{wg_label} / `{agent}`"
    return f"`{cleaned}`" if cleaned else "—"


def format_shared_entry_title(details: ProgressDetails, entry: SharedDocEntry) -> str:
    """Format a localized, non-repetitive title for `Message space` channels and shared files."""
    app = details.app
    if not entry.is_message_channel:
        return entry.title
    if entry.scope == "global":
        return app.tr("Team broadcast")
    if entry.scope == "workgroup":
        return app.tr("Group channel")
    if "/" in entry.audience:
        wg, agent = entry.audience.split("/", 1)
        return f"{localize_workgroup_name(wg, app.language)} / {agent}"
    return entry.audience


def _companion_asset_key(entry_key: str, relative_path: str) -> str:
    """Build a collision-free disclosure key for one companion file under `entry_key`."""
    return f"{entry_key}::asset::{relative_path}"


def _format_companion_byte_size(size_bytes: int) -> str:
    """Format byte size concisely with non-breaking unit spaces (`780\u00a0B`, `1.4\u00a0KB`)."""
    if size_bytes < 1024:
        return f"{size_bytes}\u00a0B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f}\u00a0KB"
    return f"{size_bytes / (1024 * 1024):.1f}\u00a0MB"


def format_shared_entry_badge(details: ProgressDetails, entry: SharedDocEntry) -> str:
    """Build a concise `Message space` metadata badge with file-type tags and message timestamps."""
    app = details.app
    size_part = entry.badge.rpartition("  ")[2].strip() or entry.badge
    bits: list[str] = []
    if entry.is_message_channel:
        if entry.message_count > 0:
            bits.append(app.tr("{count} msgs").format(count=entry.message_count))
        if entry.latest_timestamp:
            bits.append(app.tr("latest {time}").format(time=entry.latest_timestamp))
    else:
        if kind_key := SHARED_FILE_KIND_LABELS.get(entry.path.suffix.lower()):
            bits.append(app.tr(kind_key))
        if entry.scope == "member" or (
            entry.scope == "workgroup" and not entry.group.startswith("workgroup:")
        ):
            bits.append(entry.audience)
        if entry.title != entry.path.name:
            bits.append(entry.key)
    if size_part:
        bits.append(size_part)
    return "  ".join(bits)
