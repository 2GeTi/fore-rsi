# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lower detail pane controller, file-preview caches, and shared/knowledge views."""

from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Group, RenderableType
from rich.markdown import Markdown
from rich.style import Style
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import ContentSwitcher, Tab, Tabs

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.knowledge_base import HTML_COMMENT_RE

from .cost_tab import render_cost_view
from .detail_widgets import (
    PROSE_MAX_WIDTH,
    TABLE_MAX_WIDTH,
    CleanMarkdown,
    DisclosureBody,
    MaxWidthBlock,
    SelectableBody,
    read_companion_preview,
    read_document,
    section_heading,
    summarize_lead_text,
)
from .exploration_graph import MetaWorkflowNode
from .i18n import COLOR_BLUE
from .node_tabs import render_experiments_view, render_proposal_view
from .overview_tab import OVERVIEW_NOTE_CELLS, render_overview_view
from .workflow_tab import active_meta_package_view, render_workflow_view

if TYPE_CHECKING:
    from forersi.workflow_runtimes.knowledge_base import KnowledgeEntry
    from forersi.workflow_runtimes.shared_docs import SharedDocEntry

__all__ = [
    "SESSION_TABS",
    "ProgressDetails",
]

SESSION_TABS = ("overview-tab", "workflow-tab", "cost-tab", "shared-tab", "knowledge-tab")
TAB_PANES: dict[str, tuple[str, str]] = {
    "overview-tab": ("overview-pane", "overview-body"),
    "workflow-tab": ("workflow-pane", "workflow-body"),
    "cost-tab": ("cost-pane", "cost-body"),
    "shared-tab": ("shared-pane", "shared-body"),
    "knowledge-tab": ("knowledge-pane", "knowledge-body"),
    "proposal-tab": ("proposal-pane", "proposal-body"),
    "experiment": ("experiment-pane", "experiment-body"),
    "watchdog-tab": ("watchdog-pane", "watchdog-body"),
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
        self.goal_expanded = False
        self.spec_expanded = False
        self.commands_expanded = False
        self.controls_expanded = False
        self.record_expanded = False
        self.result_expanded = False
        self.members_expanded = False
        self.expanded_knowledge_keys: set[str] = set()
        self.expanded_shared_keys: set[str] = set()
        self.expanded_meta_files: set[str] = set()
        self.expanded_base_patches: set[str] = set()
        self.file_cache: dict[Path, tuple[int, int, str, Markdown | None]] = {}
        self.markdown_cache: dict[str, Markdown] = {}
        self.pane_signatures: dict[str, object] = {}
        self.read_error = ""

    def compose(self) -> ComposeResult:
        """Mount the static left-aligned tab strip above pre-mounted `ContentSwitcher` panes."""
        with Horizontal(id="detail-bar"):
            tabs = Tabs(
                Tab(self.app.tr("Overview"), id="overview-tab"),
                Tab(self.app.tr("Workflow"), id="workflow-tab"),
                Tab(self.app.tr("Cost & usage"), id="cost-tab"),
                Tab(self.app.tr("Message space"), id="shared-tab"),
                Tab(self.app.tr("Task knowledge"), id="knowledge-tab"),
                Tab(self.app.tr("Proposal"), id="proposal-tab"),
                Tab(self.app.tr("Experiments"), id="experiment"),
                Tab(self.app.tr("Watchdog report"), id="watchdog-tab"),
                id="detail-tabs",
            )
            tabs.can_focus = False
            yield tabs
        with ContentSwitcher(initial="overview-pane", id="detail-switcher"):
            for pane_id, body_id in TAB_PANES.values():
                pane = VerticalScroll(id=pane_id, classes="detail-pane")
                pane.can_focus = False
                with pane:
                    yield SelectableBody(id=body_id)

    # ------------------------------------------------------------------
    # Tab synchronization, selection dispatch, and tab events
    # ------------------------------------------------------------------

    def reset_node_state(self) -> None:
        """Collapse node-scoped disclosures and clear file errors when switching graph nodes."""
        self.spec_expanded = False
        self.commands_expanded = False
        self.controls_expanded = False
        self.record_expanded = False
        self.result_expanded = False
        self.read_error = ""

    def scroll_active_home(self) -> None:
        """Reset scroll position of the currently active tab pane without animation."""
        pane_id, _ = TAB_PANES.get(self.tab, ("overview-pane", "overview-body"))
        self.query_one(f"#{pane_id}", VerticalScroll).scroll_home(animate=False)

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
        self.query_one(f"#{body_id}", SelectableBody).set_renderable(content)

    def sync_tabs_for_selection(self, *, node_clicked: bool = False) -> None:
        """Update visible tabs and active tab selection to match `self.app.selected`."""
        selected = self.app.selected
        is_watchdog = isinstance(selected, Path)
        is_meta_node = isinstance(selected, MetaWorkflowNode)
        has_item = isinstance(selected, ExplorationItem)
        has_meta = self.app.meta_manifest is not None
        has_shared = bool(self.app.shared_entries)
        has_knowledge = bool(self.app.knowledge_entries or self.app.meta_knowledge_entries)

        self.query_one("#overview-tab", Tab).display = True
        self.query_one("#workflow-tab", Tab).display = has_meta
        self.query_one("#cost-tab", Tab).display = True
        self.query_one("#shared-tab", Tab).display = has_shared
        self.query_one("#knowledge-tab", Tab).display = has_knowledge
        self.query_one("#proposal-tab", Tab).display = has_item
        self.query_one("#experiment", Tab).display = has_item
        self.query_one("#watchdog-tab", Tab).display = is_watchdog

        if node_clicked:
            if is_watchdog:
                self.pinned_session_tab = False
                self.tab = "watchdog-tab"
            elif is_meta_node and has_meta:
                self.pinned_session_tab = True
                self.tab = "workflow-tab"
            elif has_item:
                self.pinned_session_tab = False
                self.tab = self.node_tab
            else:
                self.pinned_session_tab = True
                self.tab = "overview-tab"
        elif self.pinned_session_tab and (
            self.tab == "cost-tab"
            or (self.tab == "workflow-tab" and has_meta)
            or (self.tab == "shared-tab" and has_shared)
            or (self.tab == "knowledge-tab" and has_knowledge)
        ):
            pass
        elif (not is_watchdog and not has_item) or (
            self.pinned_session_tab
            and (bool(self.app.task_goal) or self.app.has_task_report or not has_item)
        ):
            if (
                self.tab not in ("overview-tab", "cost-tab")
                and not (self.tab == "workflow-tab" and has_meta)
                and not (self.tab == "shared-tab" and has_shared)
                and not (self.tab == "knowledge-tab" and has_knowledge)
            ):
                self.tab = "overview-tab"
        elif is_watchdog:
            self.tab = "watchdog-tab"
        else:
            self.tab = self.node_tab

        tabs = self.query_one("#detail-tabs", Tabs)
        if tabs.active != self.tab:
            with tabs.prevent(Tabs.TabActivated):
                tabs.active = self.tab

    def on_resize(self) -> None:
        """Reflow responsive `Overview` and `Experiments` tables when the pane width changes."""
        if self.is_mounted and self.tab in ("overview-tab", "experiment"):
            self.show_selection()

    def available_content_width(self) -> int:
        """Return usable inner character width of `ProgressDetails` for adaptive table layout."""
        raw_width = self.size.width or self.app.size.width or TABLE_MAX_WIDTH
        return max(72, raw_width - 4)

    def show_selection(self) -> None:
        """Switch `#detail-switcher` to the active tab and refresh its body only if changed."""
        self.sync_tabs_for_selection()
        selected = self.app.selected
        lang = self.app.language
        pane_id, body_id = TAB_PANES[self.tab]
        switcher = self.query_one("#detail-switcher", ContentSwitcher)
        if switcher.current != pane_id:
            switcher.current = pane_id

        # Mode 1a: Leftmost session-wide `Overview` (concise goal, highlights, metrics, branches).
        if self.tab == "overview-tab":
            baseline_sig = tuple(
                (key, base.value, base.source.exploration_id)
                for key, base in sorted(self.app.baselines.items())
            )
            avail_width = self.available_content_width()
            sig = (
                lang,
                avail_width,
                self.app.task_goal,
                self.goal_expanded,
                self.app.workflow_state,
                self.app.task_stop,
                self.app.has_task_report,
                self.app.session_progress,
                self.app.team_snapshot.members,
                self.app.meta_manifest,
                tuple(self.app.items),
                baseline_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, render_overview_view(self))
            return

        # Mode 1a-meta: Session-wide `Workflow` (`<session>/meta_workflow/`).
        if self.tab == "workflow-tab":
            manifest = self.app.meta_manifest
            active_files, active_pkg_dir, snapshot_rev = active_meta_package_view(self.app)
            pkg_file_sigs = tuple(
                (rel, self.file_cache.get(path, (0, 0))[0])
                for rel, path in active_files
                if rel in self.expanded_meta_files
            )
            patch_sigs = (
                tuple(
                    (
                        patch.slug,
                        self.file_cache.get(self.app.meta_store.directory / patch.rationale_file, (0, 0))[0],
                        self.file_cache.get(self.app.meta_store.directory / patch.patch_file, (0, 0))[0],
                    )
                    for patch in manifest.base_patches
                    if patch.slug in self.expanded_base_patches
                )
                if manifest is not None
                else ()
            )
            sig = (
                lang,
                manifest,
                self.app.show_live_progress,
                selected if isinstance(selected, MetaWorkflowNode) else None,
                snapshot_rev,
                active_pkg_dir,
                tuple(active_files),
                frozenset(self.expanded_meta_files),
                frozenset(self.expanded_base_patches),
                pkg_file_sigs,
                patch_sigs,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, render_workflow_view(self))
            return

        # Mode 1b: Session-wide `Cost & usage` breakdown (`<session>/runtime/usage.json`).
        if self.tab == "cost-tab":
            usage = self.app.usage_summary
            sig = (
                lang,
                usage.total,
                usage.experiment_seconds,
                usage.experiment_unit_seconds,
                round(usage.active_seconds or 0.0),
                len(usage.members),
                tuple(usage.by_node.items()),
                usage.unpriced_models,
                self.app.task_budgets,
                self.members_expanded,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(
                    pane_id, body_id, sig, render_cost_view(self, usage)
                )
            return

        # Mode 1c: Session-wide `Message space` (`<session>/shared/`).
        if self.tab == "shared-tab":
            expanded_sigs = tuple(
                (entry.key, self.file_cache.get(entry.path, (0, 0))[0])
                for entry in self.app.shared_entries
                if entry.key in self.expanded_shared_keys
            )
            sig = (
                lang,
                tuple(self.app.shared_entries),
                frozenset(self.expanded_shared_keys),
                expanded_sigs,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, self.render_shared_view())
            return

        # Mode 1d: Session-wide `Knowledge` & `Meta-knowledge` (`<session>/knowledge_base/`).
        if self.tab == "knowledge-tab":
            expanded_sigs = tuple(
                (
                    key,
                    self.file_cache.get(entry.path, (0, 0))[0],
                    tuple(
                        (asset, self.file_cache.get(asset, (0, 0))[0])
                        for asset in entry.list_asset_files()
                    ),
                )
                for entry in (*self.app.knowledge_entries, *self.app.meta_knowledge_entries)
                if (key := f"{entry.kind}/{entry.relative_path}") in self.expanded_knowledge_keys
            )
            sig = (
                lang,
                tuple(self.app.knowledge_entries),
                tuple(self.app.meta_knowledge_entries),
                frozenset(self.expanded_knowledge_keys),
                expanded_sigs,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, self.render_knowledge_view())
            return

        # Mode 2: Watchdog Markdown review selected from `ExplorationGraph`.
        if isinstance(selected, Path):
            number = (
                self.app.report_paths.index(selected) + 1
                if selected in self.app.report_paths
                else 1
            )
            rel_path = selected.relative_to(self.app.session_directory)
            cached = self.file_cache.get(selected)
            sig = (lang, selected, number, cached[:2] if cached else None, self.read_error)
            if self.pane_signatures.get(pane_id) == sig:
                return
            header = section_heading(
                f"{self.app.tr('Watchdog report')} #{number}",
                rel_path.as_posix(),
            )
            if self.read_error:
                review_body: RenderableType = Text(
                    f"{self.app.tr('Cannot read file')}: {self.read_error}"
                )
            elif cached is not None and cached[3] is not None:
                review_body = MaxWidthBlock(cached[3], max_width=PROSE_MAX_WIDTH, indent="  ")
            else:
                review_body = Text(f"  {self.app.tr('Loading report…')}", style="dim")
            self.update_pane_if_changed(
                pane_id, body_id, sig, Group(header, Text(""), review_body)
            )
            return

        # Mode 3: Exploration node (`Proposal` or `Experiments` tab).
        if not isinstance(selected, ExplorationItem):
            self.update_pane_if_changed(pane_id, body_id, (lang, None), Text(""))
            return
        item = selected

        status_label = self.app.exploration_status_label(self.app.display_status(item), item)
        blocker = self.app.item_blocker(item)
        if self.tab == "experiment":
            baseline_sig = tuple(
                (key, base.value, base.source.exploration_id)
                for key, base in self.app.baselines.items()
            )
            parent_id_set = set(item.parent_exploration_ids) | {BASELINE_ID}
            parent_items_sig = tuple(
                it for it in self.app.items if it.exploration_id in parent_id_set
            )
            sig = (
                lang,
                self.available_content_width(),
                item,
                status_label,
                baseline_sig,
                parent_items_sig,
                self.app.usage_summary.by_node.get(item.exploration_id)
                if item.exploration_id is not None
                else None,
                self.spec_expanded,
                self.commands_expanded,
                self.controls_expanded,
                self.result_expanded,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(
                    pane_id, body_id, sig, render_experiments_view(self, item)
                )
            return

        record_path = self.item_record_path(item)
        record_cached = self.file_cache.get(record_path) if record_path is not None else None
        sig = (
            lang,
            item,
            status_label,
            blocker,
            self.app.usage_summary.by_node.get(item.exploration_id)
            if item.exploration_id is not None
            else None,
            self.spec_expanded,
            self.commands_expanded,
            self.record_expanded,
            record_cached[:2] if record_cached else None,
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
    # `Message space` (`shared/`) and `Task knowledge` (`knowledge_base/`)
    # ------------------------------------------------------------------

    def render_knowledge_view(self) -> RenderableType:
        """Render expandable session `knowledge` and `meta-knowledge` entries."""
        knowledge_entries: list[KnowledgeEntry] = self.app.knowledge_entries
        meta_entries: list[KnowledgeEntry] = self.app.meta_knowledge_entries
        if not knowledge_entries and not meta_entries:
            return Text(self.app.tr("No knowledge entries yet"), style="dim")

        parts: list[RenderableType] = []
        sections = (
            ("Domain knowledge ({count})", knowledge_entries),
            ("Meta-knowledge ({count})", meta_entries),
        )
        for label_template, entries in sections:
            if not entries:
                continue
            if parts:
                parts.append(Text(""))
            parts.append(section_heading(self.app.tr(label_template).format(count=len(entries))))
            for idx, entry in enumerate(entries):
                if idx > 0:
                    parts.append(Text(""))
                entry_key = f"{entry.kind}/{entry.relative_path}"
                expanded = entry_key in self.expanded_knowledge_keys
                assets = entry.list_asset_files()
                badge = (
                    f"{entry.category_title} · "
                    + self.app.tr("+{count} files").format(count=len(assets))
                    if assets
                    else entry.category_title
                )
                parts.append(
                    self.collapsible_header(
                        entry.title,
                        expanded=expanded,
                        action=f"app.toggle_knowledge_entry({entry_key!r})",
                        badge=badge,
                        indent="  ",
                    )
                )
                if expanded:
                    body = self.render_disclosed_document(
                        entry.path, fallback=entry.summary, title=entry.title
                    )
                    expanded_blocks: list[RenderableType] = [
                        MaxWidthBlock(body, max_width=PROSE_MAX_WIDTH)
                    ]
                    if assets:
                        assets_root = entry.assets_directory.resolve()
                        expanded_blocks.append(Text(""))
                        expanded_blocks.append(
                            Text(
                                self.app.tr("Companion files ({count})").format(count=len(assets)),
                                style="bold",
                            )
                        )
                        for asset in assets:
                            rel_asset = asset.relative_to(assets_root).as_posix()
                            expanded_blocks.append(Text(f"• {rel_asset}", style="cyan"))
                            cached_asset = self.file_cache.get(asset)
                            if cached_asset is not None and cached_asset[3] is not None:
                                expanded_blocks.append(
                                    MaxWidthBlock(cached_asset[3], max_width=TABLE_MAX_WIDTH)
                                )
                    parts.append(DisclosureBody(Group(*expanded_blocks)))
                elif entry.summary:
                    snippet, _ = summarize_lead_text(entry.summary, OVERVIEW_NOTE_CELLS)
                    parts.append(
                        MaxWidthBlock(
                            Text(snippet, style="dim"),
                            max_width=PROSE_MAX_WIDTH,
                            indent="    ",
                        )
                    )
        return Group(*parts)

    def render_shared_view(self) -> RenderableType:
        """Render expandable cross-workgroup messages and files from `<session>/shared/`."""
        entries: list[SharedDocEntry] = self.app.shared_entries
        if not entries:
            return Text(self.app.tr("No messages in message space yet"), style="dim")

        by_group: dict[str, list[SharedDocEntry]] = defaultdict(list)
        for entry in entries:
            by_group[entry.group].append(entry)

        group_order = sorted(by_group, key=lambda g: (0 if g == "" else 1, g))
        parts: list[RenderableType] = []
        for group in group_order:
            group_entries = by_group[group]
            if not group_entries:
                continue
            if parts:
                parts.append(Text(""))
            heading = (
                self.app.tr("Message space ({count})").format(count=len(group_entries))
                if group == ""
                else f"{group} ({len(group_entries)})"
            )
            parts.append(section_heading(heading))
            for idx, entry in enumerate(group_entries):
                if idx > 0:
                    parts.append(Text(""))
                expanded = entry.key in self.expanded_shared_keys
                parts.append(
                    self.collapsible_header(
                        entry.title,
                        expanded=expanded,
                        action=f"app.toggle_shared_entry({entry.key!r})",
                        badge=entry.badge,
                        indent="  ",
                    )
                )
                if expanded:
                    body = self.render_disclosed_document(
                        entry.path,
                        fallback=self.app.tr("Loading report…"),
                        title=entry.title if entry.is_markdown else None,
                    )
                    max_w = PROSE_MAX_WIDTH if entry.is_markdown else TABLE_MAX_WIDTH
                    parts.append(DisclosureBody(MaxWidthBlock(body, max_width=max_w)))
                elif entry.summary:
                    snippet, _ = summarize_lead_text(entry.summary, OVERVIEW_NOTE_CELLS)
                    parts.append(
                        MaxWidthBlock(
                            Text(snippet, style="dim"),
                            max_width=PROSE_MAX_WIDTH,
                            indent="    ",
                        )
                    )
        return Group(*parts)

    def render_disclosed_document(
        self, path: Path, *, fallback: str, title: str | None
    ) -> RenderableType:
        """Render a cached preview, omitting a leading Markdown heading that repeats the title."""
        cached = self.file_cache.get(path)
        if cached is None or cached[3] is None:
            return Text(fallback, style="dim")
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

    # ------------------------------------------------------------------
    # Shared disclosure header and Markdown file-caching helpers
    # ------------------------------------------------------------------

    def collapsible_header(
        self,
        title: str,
        *,
        expanded: bool,
        action: str,
        badge: str = "",
        indent: str = "",
    ) -> Text:
        """Build a clean minimal `▸/▾ Title  badge` clickable disclosure header."""
        link_style = Style(color=COLOR_BLUE, bold=expanded, meta={"@click": action})
        icon = "▾" if expanded else "▸"
        header = Text(indent)
        header.append(f"{icon} {title}", style=link_style)
        if badge:
            header.append(f"  {badge}", style="dim")
        return header

    def item_record_path(self, item: ExplorationItem) -> Path | None:
        """Return `<session>/explorations/<id>-<name>/record.md` for `item`, or `None`."""
        if item.exploration_id is None:
            return None
        return self.app.pool.exploration_record_path(item.exploration_id, name=item.name)

    def cached_markdown(self, source: str) -> Markdown:
        """Return a cached `CleanMarkdown` instance for `source`, bounding cache size."""
        cached = self.markdown_cache.get(source)
        if cached is not None:
            return cached
        if len(self.markdown_cache) >= 64:
            self.markdown_cache.clear()
        rendered = CleanMarkdown(source)
        self.markdown_cache[source] = rendered
        return rendered

    async def cache_markdown_file(
        self,
        path: Path,
        root: Path | None,
        *,
        allow_binary: bool = False,
    ) -> tuple[bool, str]:
        """Update `self.file_cache[path]` when `(mtime_ns, size)` changes, returning `(changed, error)`."""
        try:
            stat = path.stat()
            signature = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            removed = self.file_cache.pop(path, None) is not None
            return (removed, "")

        cached = self.file_cache.get(path)
        if cached is not None and cached[:2] == signature:
            return (False, "")

        try:
            if allow_binary:
                text, is_binary = await asyncio.to_thread(read_companion_preview, path, root)
                if is_binary:
                    rendered_md: Markdown | None = CleanMarkdown(
                        f"*({stat.st_size:,} bytes binary file)*"
                    )
                    self.file_cache[path] = (signature[0], signature[1], "", rendered_md)
                    return (True, "")
            else:
                text = await asyncio.to_thread(read_document, path, root)
            stripped = text.strip()
            if not stripped:
                rendered_md = None
            elif path.suffix.lower() in (".md", ".markdown"):
                rendered_md = CleanMarkdown(stripped)
            else:
                lexer = {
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
                }.get(path.suffix.lower(), "text")
                rendered_md = CleanMarkdown(f"````{lexer}\n{stripped}\n````")
            self.file_cache[path] = (signature[0], signature[1], text, rendered_md)
            return (True, "")
        except (OSError, UnicodeError) as exc:
            self.file_cache.pop(path, None)
            return (True, str(exc))

    async def refresh_file(self) -> None:
        """Load expanded workflow/shared/knowledge/record entries or Watchdog Markdown when changed."""
        if self.tab == "workflow-tab":
            await self.refresh_expanded_meta_files()
            return
        if self.tab == "shared-tab":
            await self.refresh_expanded_shared_files()
            return
        if self.tab == "knowledge-tab":
            await self.refresh_expanded_knowledge_files()
            return
        selected = self.app.selected
        if (
            self.tab == "proposal-tab"
            and self.record_expanded
            and isinstance(selected, ExplorationItem)
        ):
            record_path = self.item_record_path(selected)
            if record_path is not None:
                changed, _ = await self.cache_markdown_file(
                    record_path, self.app.pool.directory.resolve()
                )
                if changed and self.app.selected == selected and self.tab == "proposal-tab":
                    self.show_selection()
            return
        if not isinstance(selected, Path):
            return

        changed, error = await self.cache_markdown_file(
            selected, self.app.watchdog_reports.directory
        )
        if self.app.selected != selected:
            return
        if changed or error != self.read_error:
            self.read_error = error
            self.show_selection()

    async def refresh_expanded_meta_files(self) -> None:
        """Load and cache any expanded `Workflow` package files or `base_patches` when changed."""
        manifest = self.app.meta_manifest
        if manifest is None:
            return
        store = self.app.meta_store
        meta_root = store.directory.resolve()
        active_files, _, _ = active_meta_package_view(self.app)
        updated = False
        for rel_file, file_path in active_files:
            if rel_file not in self.expanded_meta_files:
                continue
            changed, _ = await self.cache_markdown_file(file_path, meta_root)
            updated = updated or changed
        for patch in manifest.base_patches:
            if patch.slug not in self.expanded_base_patches:
                continue
            r_changed, _ = await self.cache_markdown_file(
                store.directory / patch.rationale_file, meta_root
            )
            d_changed, _ = await self.cache_markdown_file(
                store.directory / patch.patch_file, meta_root
            )
            updated = updated or r_changed or d_changed
        if updated and self.tab == "workflow-tab":
            self.show_selection()

    async def refresh_expanded_shared_files(self) -> None:
        """Load and cache any expanded `Message space` documents or files when changed."""
        updated = False
        for entry in self.app.shared_entries:
            if entry.key not in self.expanded_shared_keys:
                continue
            changed, _ = await self.cache_markdown_file(entry.path, entry.root)
            updated = updated or changed
        if updated and self.tab == "shared-tab":
            self.show_selection()

    async def refresh_expanded_knowledge_files(self) -> None:
        """Load and cache any expanded session knowledge Markdown and companion files when changed."""
        all_entries = (*self.app.knowledge_entries, *self.app.meta_knowledge_entries)
        updated = False
        for entry in all_entries:
            entry_key = f"{entry.kind}/{entry.relative_path}"
            if entry_key not in self.expanded_knowledge_keys:
                continue
            entry_root = entry.path.parent.parent.resolve()
            changed, _ = await self.cache_markdown_file(entry.path, entry_root)
            updated = updated or changed
            for asset in entry.list_asset_files():
                asset_changed, _ = await self.cache_markdown_file(
                    asset, entry_root, allow_binary=True
                )
                updated = updated or asset_changed
        if updated and self.tab == "knowledge-tab":
            self.show_selection()
