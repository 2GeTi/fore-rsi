# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lower detail pane controller, off-thread file caches, and shared/knowledge views."""

from __future__ import annotations

import asyncio
import re
import subprocess
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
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

from forersi.ui.tui.work_progress.graphs.dag_layout import ProvisionalNode
from forersi.ui.tui.work_progress.graphs.sidecar_graphs import (
    CheckerVerdictNode,
    KnowledgeCardNode,
    WatchdogAuditNode,
    extract_watchdog_review_number,
)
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
from forersi.ui.tui.work_progress.panels.overview_tab import (
    OVERVIEW_NOTE_CELLS,
    active_prenode_activities,
    render_overview_view,
)
from forersi.ui.tui.work_progress.session.node_timing import provisional_timing_signature
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.knowledge.shared_docs import MESSAGE_HEADER_RE
from forersi.workflow_runtimes.knowledge.store import HTML_COMMENT_RE
from forersi.workflow_runtimes.types import BASELINE_ID

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.app import WorkProgressApp
    from forersi.workflow_runtimes.knowledge.shared_docs import SharedDocEntry
    from forersi.workflow_runtimes.knowledge.store import CompanionAsset, KnowledgeEntry

type DetailTabId = Literal[
    "overview-tab",
    "cost-tab",
    "shared-tab",
    "knowledge-tab",
    "proposal-tab",
    "experiment",
    "watchdog-tab",
]
type NodeTabId = Literal["proposal-tab", "experiment", "watchdog-tab"]

__all__ = ["SESSION_TABS", "TAB_PANES", "DetailTabId", "NodeTabId", "ProgressDetails"]

_LIVE_PROGRESS_STATUSES = frozenset(
    {"selecting", "exploring", "queued_for_experiment", "pending_confirmation"}
)
_WORKSPACE_PROGRESS_TTL_SECONDS = 5.0
_MAX_FILE_CACHE = 128
_MAX_WORKSPACE_PROGRESS_CACHE = 128


@dataclass(frozen=True, slots=True)
class LiveWorkspaceProgress:
    """Zero-token read-only snapshot of live edits inside an in-progress node workspace."""

    tracked_files: int
    insertions: int
    deletions: int
    untracked_files: int
    preview_lines: tuple[str, ...]


def _probe_live_workspace_progress(ws_path: Path) -> LiveWorkspaceProgress | None:
    """Inspect git working-tree edits off-thread with a strict timeout and zero mutations."""
    if not ws_path.is_dir() or not (ws_path / ".git").exists():
        return None
    try:
        st = subprocess.run(
            ["git", "-C", str(ws_path), "status", "--porcelain=v1", "--untracked-files=normal"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=BACKGROUND_PROCESS_FLAGS,
            timeout=1.5,
            check=False,
        )
        if st.returncode != 0:
            return None
        diff = subprocess.run(
            ["git", "-C", str(ws_path), "diff", "--numstat", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=BACKGROUND_PROCESS_FLAGS,
            timeout=1.5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    numstat: dict[str, tuple[int, int]] = {}
    total_ins = 0
    total_del = 0
    if diff.returncode == 0:
        for raw in diff.stdout.splitlines():
            parts = raw.split("\t", 2)
            if len(parts) != 3:
                continue
            ins = int(parts[0]) if parts[0].isdigit() else 0
            dels = int(parts[1]) if parts[1].isdigit() else 0
            total_ins += ins
            total_del += dels
            numstat[parts[2].strip()] = (ins, dels)

    tracked: list[tuple[str, str]] = []
    untracked: list[str] = []
    for line in st.stdout.splitlines():
        if len(line) < 4:
            continue
        code = line[:2]
        rel = line[3:].strip()
        if not rel:
            continue
        if code == "??":
            untracked.append(rel)
        else:
            tracked.append((code.strip() or "M", rel))

    preview: list[str] = []
    for code, rel in tracked[:6]:
        if rel in numstat:
            ins, dels = numstat[rel]
            preview.append(f"{code} {rel} (+{ins} / -{dels})")
        else:
            preview.append(f"{code} {rel}")
    rem_slots = max(0, 6 - len(preview))
    for rel in untracked[:rem_slots]:
        preview.append(f"+ {rel}")
    return LiveWorkspaceProgress(
        tracked_files=len(tracked),
        insertions=total_ins,
        deletions=total_del,
        untracked_files=len(untracked),
        preview_lines=tuple(preview),
    )


SESSION_TABS: tuple[DetailTabId, ...] = (
    "overview-tab",
    "cost-tab",
    "shared-tab",
    "knowledge-tab",
)
_TAB_META: tuple[tuple[DetailTabId, str, str, str], ...] = (
    ("overview-tab", "overview-pane", "overview-body", "Overview"),
    ("cost-tab", "cost-pane", "cost-body", "Cost & usage"),
    ("shared-tab", "shared-pane", "shared-body", "Message space"),
    ("knowledge-tab", "knowledge-pane", "knowledge-body", "Knowledge"),
    ("proposal-tab", "proposal-pane", "proposal-body", "Proposal"),
    ("experiment", "experiment-pane", "experiment-body", "Experiments"),
    ("watchdog-tab", "watchdog-pane", "watchdog-body", "Watchdog report"),
)
TAB_PANES: dict[DetailTabId, tuple[str, str]] = {t: (p, b) for t, p, b, _ in _TAB_META}


def _file_kind_and_lexer(suffix: str) -> tuple[str, str]:
    s = suffix.lower()
    if s in (".md", ".markdown"):
        return ("Doc", "markdown")
    if s == ".py":
        return ("Python", "python")
    if s in (".cu", ".cuh"):
        return ("CUDA", "cpp")
    if s in (".cc", ".cpp", ".cxx", ".hpp"):
        return ("C++", "cpp")
    if s in (".c", ".h"):
        return ("C" if s == ".c" else "C/C++", "c")
    if s in (".sh", ".bash", ".zsh"):
        return ("Shell", "bash")
    if s in (".json", ".toml", ".yaml", ".yml"):
        return ("Config", "yaml" if s == ".yml" else s[1:])
    if s in (".j2", ".jinja", ".jinja2"):
        return ("", "jinja")
    if s in (".patch", ".diff"):
        return ("", "diff")
    return (
        {"rs": "Rust", "sql": "SQL", "lua": "Lua", "csv": "Data"}.get(s[1:], ""),
        {"rs": "rust", "sql": "sql"}.get(s[1:], "text"),
    )


class ProgressDetails(Vertical):
    """Render session-wide tabs and node detail panes with off-thread file caching."""

    def __init__(self) -> None:
        super().__init__(id="details")
        self.tab: DetailTabId = "overview-tab"
        self.node_tab: NodeTabId = "proposal-tab"
        self.pinned_session_tab = True
        self.section_states: dict[str, bool] = {}
        self.expanded_knowledge_keys: set[str] = set()
        self.expanded_knowledge_asset_keys: set[str] = set()
        self.expanded_shared_keys: set[str] = set()
        self.toggled_shared_keys: set[str] = set()
        self.file_cache: OrderedDict[Path, tuple[int, int, str, RenderableType | None]] = (
            OrderedDict()
        )
        self.workspace_progress_cache: OrderedDict[
            Path, tuple[float, LiveWorkspaceProgress | None]
        ] = OrderedDict()
        self.markdown_cache: OrderedDict[str, Markdown] = OrderedDict()
        self.disclosed_lines_cache: dict[tuple[object, ...], list[list[Segment]]] = {}
        self.pane_signatures: dict[str, object] = {}
        self.pane_render_history: dict[str, list[tuple[object, int, RenderableType]]] = {}
        self.overview_static_cache: (
            tuple[object, list[RenderableType], list[RenderableType]] | None
        ) = None
        self.overview_benchmark_cache: tuple[object, object] | None = None
        self._next_render_token, self.last_resize_width, self.read_error = 1, -1, ""

    @property
    def app(self) -> WorkProgressApp:
        return cast("WorkProgressApp", super().app)

    def compose(self) -> ComposeResult:
        with Horizontal(id="detail-bar"):
            tabs = Tabs(
                *(Tab(self.app.tr(lbl), id=tid) for tid, _, _, lbl in _TAB_META), id="detail-tabs"
            )
            tabs.can_focus = False
            yield tabs
        with ContentSwitcher(initial="overview-pane", id="detail-switcher"):
            for _, pane_id, body_id, _ in _TAB_META:
                pane = DetailScroll(id=pane_id, classes="detail-pane")
                pane.can_focus = False
                with pane:
                    yield SelectableBody(id=body_id)

    def reset_node_state(self) -> None:
        for k in [k for k in self.section_states if k.startswith("node:")]:
            self.section_states.pop(k, None)
        self.read_error = ""

    def is_section_expanded(self, section_key: str, *, default: bool = True) -> bool:
        return self.section_states.get(section_key, default)

    def toggle_section(self, section_key: str, *, default: bool = True) -> None:
        self.section_states[section_key] = not self.section_states.get(section_key, default)

    def discard_entry_companion_keys(self, entry_key: str) -> None:
        pfx = f"{entry_key}::asset::"
        self.expanded_knowledge_asset_keys = {
            k for k in self.expanded_knowledge_asset_keys if not k.startswith(pfx)
        }

    def scroll_active_home(self) -> None:
        pane_id = TAB_PANES.get(self.tab, ("overview-pane", "overview-body"))[0]
        self.query_one(f"#{pane_id}", VerticalScroll).scroll_home(animate=False)

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        event.stop()

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        event.stop()

    def on_mouse_scroll_left(self, event: events.MouseScrollLeft) -> None:
        event.stop()

    def on_mouse_scroll_right(self, event: events.MouseScrollRight) -> None:
        event.stop()

    def _cached_pane(self, pane_id: str, sig: object) -> tuple[int, RenderableType] | None:
        entries = self.pane_render_history.get(pane_id) or []
        for idx, (s, tok, rend) in enumerate(entries):
            if s == sig:
                if idx != len(entries) - 1:
                    entries.append(entries.pop(idx))
                return (tok, rend)
        return None

    def update_pane_if_changed(
        self, pane_id: str, body_id: str, sig: object, content: RenderableType
    ) -> None:
        if self.pane_signatures.get(pane_id) == sig:
            return
        self.pane_signatures[pane_id] = sig
        if (hit := self._cached_pane(pane_id, sig)) is not None:
            tok, resolved = hit
        else:
            tok, resolved = self._next_render_token, content
            self._next_render_token += 1
            hist = self.pane_render_history.setdefault(pane_id, [])
            if len(hist) >= 6:
                hist.pop(0)
            hist.append((sig, tok, resolved))
        self.query_one(f"#{body_id}", SelectableBody).set_renderable(resolved, cache_token=tok)

    def sync_tabs_for_selection(self, *, node_clicked: bool = False) -> None:
        app, sel = self.app, self.app.selected
        is_wd, is_prov = app.selected_watchdog_report is not None, isinstance(sel, ProvisionalNode)
        has_item = app.selected_exploration_item is not None
        has_prop = has_item or is_prov
        is_kb = isinstance(sel, KnowledgeCardNode) or (
            isinstance(sel, CheckerVerdictNode) and sel.verdict == "knowledge_verified"
        )
        has_sh, has_kb = bool(app.shared_entries), bool(app.knowledge_entries)
        for tid, vis in (
            ("#overview-tab", True),
            ("#cost-tab", True),
            ("#shared-tab", has_sh),
            ("#knowledge-tab", has_kb),
            ("#proposal-tab", has_prop),
            ("#experiment", has_item),
            ("#watchdog-tab", is_wd),
        ):
            self.query_one(tid, Tab).display = vis

        valid_sess = (
            self.tab in ("overview-tab", "cost-tab")
            or (self.tab == "shared-tab" and has_sh)
            or (self.tab == "knowledge-tab" and has_kb)
        )
        if node_clicked:
            if is_kb and has_kb:
                self.pinned_session_tab, self.tab = True, "knowledge-tab"
            elif is_wd and not has_item:
                self.pinned_session_tab, self.tab = False, "watchdog-tab"
            elif has_item and is_wd:
                self.pinned_session_tab = False
                if self.tab not in ("proposal-tab", "experiment", "watchdog-tab"):
                    self.tab = "watchdog-tab"
            elif is_prov:
                self.pinned_session_tab, self.tab = False, "proposal-tab"
            elif has_item:
                self.pinned_session_tab, self.tab = False, self.node_tab
            else:
                self.pinned_session_tab, self.tab = True, "overview-tab"
        elif self.pinned_session_tab and valid_sess and self.tab != "overview-tab":
            pass
        elif (not is_wd and not has_prop) or (
            self.pinned_session_tab and (bool(app.task_goal) or app.has_task_report or not has_prop)
        ):
            if not valid_sess:
                self.tab = "overview-tab"
        elif has_item and is_wd:
            if self.tab not in ("proposal-tab", "experiment", "watchdog-tab"):
                self.tab = "watchdog-tab"
        elif is_wd:
            self.tab = "watchdog-tab"
        else:
            self.tab = "proposal-tab" if is_prov else self.node_tab

        tabs = self.query_one("#detail-tabs", Tabs)
        if tabs.active != self.tab:
            with tabs.prevent(Tabs.TabActivated):
                tabs.active = self.tab

    def on_resize(self, event: events.Resize) -> None:
        if event.size.width > 0 and event.size.width != self.last_resize_width:
            self.last_resize_width = event.size.width
            if self.is_mounted and self.tab in (
                "overview-tab",
                "cost-tab",
                "proposal-tab",
                "experiment",
            ):
                self.show_selection()

    def available_content_width(self) -> int:
        return max(32, (self.size.width or self.app.size.width or TABLE_MAX_WIDTH) - 5)

    def _acct_sig(self) -> tuple[object, ...]:
        ms = self.app.team_snapshot.members
        return (
            self.app.team_snapshot.oauth_pools,
            tuple((m.workgroup, m.agent, m.account_profile, m.account_label) for m in ms),
        )

    def show_selection(self) -> None:
        """Switch `#detail-switcher` to the active tab and refresh its body only if changed."""
        self.sync_tabs_for_selection()
        pane_id, body_id = TAB_PANES[self.tab]
        switcher = self.query_one("#detail-switcher", ContentSwitcher)
        if switcher.current != pane_id:
            switcher.current = pane_id

        app, w = self.app, self.available_content_width()
        scope = (app.session_directory, app.is_root_view, app.language)
        sec_sig = tuple(sorted(self.section_states.items()))
        pt = app.resolve_pause_alerts().active_bar_target
        p_sig = pt.diagnostic if pt is not None else app.current_pause_diagnostic()

        if self.tab == "overview-tab":
            cv = getattr(app, "charts_view", None)
            base_sig = tuple(
                (k, b.value, b.source.exploration_id) for k, b in sorted(app.baselines.items())
            )
            sig: object = (
                scope,
                w,
                app.task_goal,
                app.workflow_state,
                app.stop_reason,
                app.task_stop,
                app.show_live_progress,
                round(app.usage_summary.active_seconds or 0.0) // 60,
                p_sig,
                app.has_task_report,
                tuple(app.report_paths),
                app.session_progress,
                tuple(active_prenode_activities(self)),
                app.active_nodes_timing_signature(include_minutes=True),
                app.pool_version,
                len(app.items),
                app.root_inner_sessions if app.is_root_view else (),
                getattr(app, "inner_experiment_pulse", None) if app.is_root_view else None,
                getattr(app, "resource_telemetry", None),
                base_sig,
                self._acct_sig(),
                getattr(cv, "chart_kind", "milestones"),
                getattr(cv, "y_mode", "raw"),
                sec_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                hit = self._cached_pane(pane_id, sig)
                self.update_pane_if_changed(
                    pane_id, body_id, sig, hit[1] if hit else render_overview_view(self)
                )
            return

        if self.tab == "cost-tab":
            u, tb = app.usage_summary, app.task_budgets
            mem_sig = tuple(
                (m.workgroup, m.agent, m.role, m.harness, m.models, m.usage) for m in u.members
            )
            item_sig = tuple((it.exploration_id, it.name, it.reused_from) for it in app.items)
            eff_spent = getattr(app, "pause_effective_spent_usd", None)
            seg = getattr(app, "pause_segment_usd", None)
            budget_sig = (
                tb.time_budget,
                tb.token_budget,
                tb.cost_budget,
                getattr(app, "pause_at_cost_usd", None),
                round(eff_spent, 2) if eff_spent is not None else None,
                (round(seg[0], 2), round(seg[1], 2)) if isinstance(seg, tuple) else None,
                tuple(sorted(tb.harness_budgets.items())),
            )
            sig = (
                scope,
                w,
                u.total,
                tuple(u.by_harness.items()),
                tuple(u.by_role.items()),
                tuple(u.by_model.items()),
                budget_sig,
                app.team_snapshot.quota_notices,
                self._acct_sig(),
                app.workflow_state,
                app.stop_reason,
                p_sig,
                u.experiment_seconds,
                u.experiment_unit_seconds,
                round(u.active_seconds or 0.0),
                mem_sig,
                tuple(u.by_node.items()),
                item_sig,
                u.unpriced_models,
                getattr(app, "resource_telemetry", None),
                app.active_nodes_timing_signature(include_minutes=True),
                sec_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, render_cost_view(self, u))
            return

        if self.tab == "shared-tab":
            esigs = tuple(
                (e.key, self.file_cache.get(e.path, (0, 0))[0])
                for e in app.shared_entries
                if self.is_shared_entry_expanded(e)
            )
            sig = (
                scope,
                tuple(app.shared_entries),
                frozenset(self.expanded_shared_keys),
                frozenset(self.toggled_shared_keys),
                esigs,
                sec_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, self.render_shared_view())
            return

        if self.tab == "knowledge-tab":
            esigs = tuple(
                (
                    k,
                    self.file_cache.get(e.path, (0, 0))[:2],
                    tuple(
                        (
                            a.relative_path,
                            a.origin,
                            ak in self.expanded_knowledge_asset_keys,
                            self.file_cache.get(a.path, (0, 0))[:2]
                            if ak in self.expanded_knowledge_asset_keys
                            else (a.mtime_ns, a.size_bytes),
                        )
                        for a in e.companion_assets
                        for ak in (_asset_key(k, a.relative_path),)
                    ),
                )
                for e in app.knowledge_entries
                if (k := e.unique_key) in self.expanded_knowledge_keys
            )
            sig = (
                scope,
                tuple(app.knowledge_entries),
                frozenset(self.expanded_knowledge_keys),
                frozenset(self.expanded_knowledge_asset_keys),
                esigs,
                sec_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(pane_id, body_id, sig, self.render_knowledge_view())
            return

        self._show_node_tab(pane_id, body_id, scope, w, sec_sig)

    def _show_node_tab(
        self,
        pane_id: str,
        body_id: str,
        scope: tuple[object, ...],
        w: int,
        sec_sig: tuple[object, ...],
    ) -> None:
        app, sel = self.app, self.app.selected
        if (rep := app.selected_watchdog_report) is not None and (
            self.tab == "watchdog-tab" or app.selected_exploration_item is None
        ):
            fb = app.report_paths.index(rep) + 1 if rep in app.report_paths else 1
            if isinstance(sel, WatchdogAuditNode) or (
                isinstance(sel, CheckerVerdictNode) and sel.review_number is not None
            ):
                num = sel.review_number
            else:
                num = extract_watchdog_review_number(rep, fallback=fb)
            tkey = "Review report" if app.is_checker_report_view else "Watchdog report"
            cached, stamp = self.file_cache.get(rep), app.report_timestamps.get(rep, "")
            sig: object = (
                scope,
                rep,
                num,
                tkey,
                stamp,
                tuple(app.report_paths),
                cached[:2] if cached else None,
                self.read_error,
                sec_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                if self.read_error:
                    body: RenderableType = Text(f"{app.tr('Cannot read file')}: {self.read_error}")
                elif cached is not None and cached[3] is not None:
                    body = self.render_watchdog_markdown_sections(
                        number=num if num is not None else 0,
                        raw_text=cached[2],
                        fallback_markdown=cached[3],
                    )
                else:
                    body = Text(f"  {app.tr('Loading report…')}", style="dim")
                self.update_pane_if_changed(
                    pane_id,
                    body_id,
                    sig,
                    Group(section_heading(f"{app.tr(tkey)} #{num}", stamp), Text(""), body),
                )
            return

        if isinstance(sel, ProvisionalNode):
            el_s, has_e = app.resolve_provisional_timing(sel)
            mu = next(
                (
                    m
                    for m in app.usage_summary.members
                    if m.agent == sel.agent and (not sel.workgroup or m.workgroup == sel.workgroup)
                ),
                None,
            )
            sig = (
                scope,
                w,
                sel,
                app.show_live_progress,
                app.is_completed_session,
                provisional_timing_signature(el_s, has_elapsed=has_e),
                mu.usage if mu else None,
                sec_sig,
            )
            if self.pane_signatures.get(pane_id) != sig:
                self.update_pane_if_changed(
                    pane_id,
                    body_id,
                    sig,
                    render_provisional_proposal_view(
                        self, sel, elapsed_seconds=el_s, has_elapsed=has_e
                    ),
                )
            return

        if (item := app.selected_exploration_item) is None:
            self.update_pane_if_changed(pane_id, body_id, (scope, None), Text(""))
            return

        vis = app.node_visual(item)
        tsig = app.resolve_item_phase_timings(
            item, status=vis.status, subphase=vis.subphase
        ).display_signature()
        bsig = tuple(
            (k, b.value, b.source.exploration_id)
            for k, b in sorted(app.effective_baselines.items())
        )
        pids = set(item.parent_exploration_ids) | {BASELINE_ID}
        psig = tuple(it for eid, it in app.effective_items_by_id.items() if eid in pids)
        nu = (
            app.usage_summary.by_node.get(item.exploration_id)
            if item.exploration_id is not None
            else None
        )
        ns = app.node_inner_sessions.get(item.exploration_id or "", ())
        base_node_sig = (
            scope,
            w,
            item,
            vis.label,
            tsig,
            bsig,
            psig,
            nu,
            ns,
            self._acct_sig(),
            sec_sig,
        )
        if self.tab == "experiment":
            if self.pane_signatures.get(pane_id) != base_node_sig:
                self.update_pane_if_changed(
                    pane_id, body_id, base_node_sig, render_experiments_view(self, item)
                )
            return
        rp = self.item_record_path(item)
        rc = self.file_cache.get(rp) if rp is not None else None
        ws_prog = self.cached_workspace_progress(item)
        prop_sig = (
            base_node_sig,
            vis.blocker,
            app.team_snapshot.members,
            rc[:2] if rc else None,
            ws_prog,
        )
        if self.pane_signatures.get(pane_id) != prop_sig:
            self.update_pane_if_changed(
                pane_id, body_id, prop_sig, render_proposal_view(self, item)
            )

    @on(Tabs.TabActivated, "#detail-tabs")
    async def on_tabs_tab_activated(self, event: Tabs.TabActivated) -> None:
        if event.tab.id is None or event.tab.id not in TAB_PANES:
            return
        tab_id = cast("DetailTabId", event.tab.id)
        self.tab = tab_id
        self.pinned_session_tab = self.tab in SESSION_TABS
        if tab_id in ("proposal-tab", "experiment"):
            self.node_tab = cast("NodeTabId", tab_id)
        self.read_error = ""
        self.show_selection()
        await self.refresh_file()

    def render_knowledge_view(self) -> RenderableType:
        entries: list[KnowledgeEntry] = self.app.knowledge_entries
        if not entries:
            return Text(self.app.tr("No knowledge entries yet"), style="dim")
        sess, mnt = (
            [e for e in entries if e.source == "session"],
            [e for e in entries if e.source != "session"],
        )
        active = [
            (k, lbl, es)
            for k, lbl, es in (
                ("kb:session", "Session knowledge", sess),
                ("kb:mounted", "Mounted knowledge", mnt),
            )
            if es
        ]
        if len(active) == 1:
            active = [("kb:all", "Knowledge", active[0][2])]
        parts: list[RenderableType] = []
        for sk, lk, es in active:
            if parts:
                parts.append(Text(""))
            sh, se = self.collapsible_section_heading(
                self.app.tr(lk), section_key=sk, subtitle=str(len(es))
            )
            parts.append(sh)
            if not se:
                continue
            by_cat: dict[str, list[KnowledgeEntry]] = defaultdict(list)
            for e in es:
                by_cat[localize_knowledge_category(e.category_title, self.app.language)].append(e)
            if len(by_cat) >= 2 and len(es) >= 4:
                for ci, (ct, ces) in enumerate(by_cat.items()):
                    if ci:
                        parts.append(Text(""))
                    ch, ce = self.collapsible_section_heading(
                        ct, section_key=f"{sk}:cat:{ct}", subtitle=str(len(ces)), indent="  "
                    )
                    parts.append(ch)
                    if ce:
                        self._append_kb_rows(parts, ces, "    ", False)
            else:
                self._append_kb_rows(parts, es, "  ", True)
        return Group(*parts)

    def _append_kb_rows(
        self,
        parts: list[RenderableType],
        entries: list[KnowledgeEntry],
        indent: str,
        show_cat: bool,
    ) -> None:
        tr = self.app.tr
        for idx, e in enumerate(entries):
            if idx:
                parts.append(Text(""))
            ek, exp, assets = (
                e.unique_key,
                e.unique_key in self.expanded_knowledge_keys,
                e.companion_assets,
            )
            loc_n = sum(1 for a in assets if a.origin == "local")
            ftag = ""
            if assets:
                if e.package_origin not in ("local", "user", "session") and loc_n:
                    ftag = tr("{count} files ({local_count} local)").format(
                        count=len(assets), local_count=loc_n
                    )
                else:
                    ftag = (
                        tr("1 file")
                        if len(assets) == 1
                        else tr("{count} files").format(count=len(assets))
                    )
            if e.source == "session":
                ptag = tr("Session entry")
            elif e.package_origin in ("local", "user"):
                ptag = f"{e.package_name} ({tr('local')})" if e.package_name else tr("local")
            else:
                ptag = e.package_name
            ctag = (
                localize_knowledge_category(e.category_title, self.app.language) if show_cat else ""
            )
            badge = "  ".join(b for b in (ptag, ctag, ftag) if b)
            parts.append(
                self.collapsible_header(
                    e.title,
                    expanded=exp,
                    action=f"app.toggle_knowledge_entry({ek!r})",
                    badge=badge,
                    indent=indent,
                )
            )
            if exp:
                parts.append(self._kb_disclosure(e, ek))
            elif e.summary:
                lead = summarize_lead_text(strip_markdown_inline(e.summary), OVERVIEW_NOTE_CELLS)[0]
                parts.append(
                    MaxWidthBlock(
                        ProseText(lead, style="dim"),
                        max_width=PROSE_MAX_WIDTH,
                        indent=f"{indent}  ",
                    )
                )

    def _kb_disclosure(self, e: KnowledgeEntry, ek: str) -> DisclosureBody:
        tr = self.app.tr
        doc_sig = self.file_cache.get(e.path, (0, 0))[:2]
        eb: list[RenderableType] = [
            MaxWidthBlock(
                self.render_disclosed_document(e.path, fallback=e.summary, title=e.title),
                max_width=PROSE_MAX_WIDTH,
            )
        ]
        asigs = []
        if e.companion_assets:
            eb.extend(
                (
                    Text(""),
                    Text(
                        tr("Companion files ({count})").format(count=len(e.companion_assets)),
                        style="bold",
                    ),
                )
            )
            for a in e.companion_assets:
                ak = _asset_key(ek, a.relative_path)
                aexp = ak in self.expanded_knowledge_asset_keys
                ol, sl = _asset_badge(tr, a)
                ck = {"@click": f"app.toggle_knowledge_asset({ak!r})"}
                hd = ProseText(justify="left")
                hd.append(
                    f"{'▾' if aexp else '▸'}\u00a0{a.relative_path}",
                    style=Style(color=COLOR_BLUE, bold=aexp, meta=ck),
                )
                hd.append(
                    f"  {ol}",
                    style=Style(color=COLOR_AMBER, bold=True, meta=ck)
                    if a.origin == "local"
                    else Style(dim=True, meta=ck),
                )
                hd.append(f"  {sl}", style=Style(dim=True, meta=ck))
                eb.append(hd)
                if aexp:
                    ca = self.file_cache.get(a.path)
                    asigs.append(
                        (
                            a.relative_path,
                            a.origin,
                            True,
                            *(ca[:2] if ca else (a.mtime_ns, a.size_bytes)),
                        )
                    )
                    prev: RenderableType = (
                        Text(tr("Loading file…"), style="dim")
                        if ca is None
                        else (
                            Text(f"({tr('Empty file')})", style="dim") if ca[3] is None else ca[3]
                        )
                    )
                    cbtn = format_inline_disclosure_button(
                        expanded=True,
                        expand_label=tr("Expand"),
                        collapse_label=tr("Collapse file"),
                        action=f"app.collapse_knowledge_asset({ak!r})",
                    )
                    mw = (
                        PROSE_MAX_WIDTH
                        if a.path.suffix.lower() in (".md", ".markdown")
                        else TABLE_MAX_WIDTH
                    )
                    eb.append(
                        OverviewNoteBlock(
                            Group(prev, Text(""), cbtn), max_width=mw, rail_text="  │ "
                        )
                    )
                else:
                    asigs.append((a.relative_path, a.origin, False, a.mtime_ns, a.size_bytes))
        eb.extend(
            (
                Text(""),
                format_inline_disclosure_button(
                    expanded=True,
                    expand_label=tr("Expand"),
                    collapse_label=tr("Collapse entry"),
                    action=f"app.collapse_knowledge_entry({ek!r})",
                ),
            )
        )
        return DisclosureBody(
            Group(*eb),
            cache_key=("kb_entry", ek, doc_sig, tuple(asigs), self.app.language),
            cache_store=self.disclosed_lines_cache,
        )

    def scroll_anchor_if_above(
        self, pane_id: str, body_id: str, header_action: str, *, before_scroll_y: float
    ) -> None:
        pane = self.query_one(f"#{pane_id}", VerticalScroll)
        t_line = self.query_one(f"#{body_id}", SelectableBody).find_action_line(header_action)
        if t_line is not None and before_scroll_y > t_line:
            dy = max(0, t_line - 1)
            pane.scroll_to(y=dy, animate=False)
            self.app.call_after_refresh(lambda: pane.scroll_to(y=dy, animate=False))

    def is_shared_entry_expanded(self, entry: SharedDocEntry) -> bool:
        if entry.key in self.toggled_shared_keys:
            return entry.key in self.expanded_shared_keys
        return entry.key in self.expanded_shared_keys or (
            entry.key == "runtime/messages/global.md" and entry.message_count > 0
        )

    def render_shared_view(self) -> RenderableType:
        entries, tr = self.app.shared_entries, self.app.tr
        if not entries:
            return Text(tr("No messages in message space yet"), style="dim")
        by_grp: dict[str, list[SharedDocEntry]] = defaultdict(list)
        for e in entries:
            by_grp[e.group].append(e)

        def _rank(g: str) -> tuple[int, str]:
            if g == "messages (global)":
                return (0, "")
            if g.startswith("workgroup:"):
                return (1, g)
            if g == "messages (direct)":
                return (2, "")
            return (3, g)

        parts: list[RenderableType] = []
        for grp in sorted(by_grp, key=_rank):
            ges = by_grp[grp]
            if not ges:
                continue
            if parts:
                parts.append(Text(""))
            if grp == "messages (global)":
                hd_t = tr("Global messages")
            elif grp.startswith("workgroup:"):
                hd_t = tr("Workgroup {name}").format(
                    name=localize_workgroup_name(grp.removeprefix("workgroup:"), self.app.language)
                )
            elif grp == "messages (direct)":
                hd_t = tr("Direct messages")
            else:
                hd_t = grp or tr("Global messages")
            gh, ge = self.collapsible_section_heading(
                hd_t, section_key=f"shared:group:{grp or 'global'}", subtitle=str(len(ges))
            )
            parts.append(gh)
            if not ge:
                continue
            for idx, e in enumerate(ges):
                if idx:
                    parts.append(Text(""))
                exp = self.is_shared_entry_expanded(e)
                parts.append(
                    self.collapsible_header(
                        _shared_title(self, e),
                        expanded=exp,
                        action=f"app.toggle_shared_entry({e.key!r})",
                        badge=_shared_badge(self, e),
                        indent="  ",
                    )
                )
                if exp:
                    fb = tr("Loading file…")
                    body = self.render_disclosed_message_channel(e.path, fallback=fb)
                    fsig = self.file_cache.get(e.path, (0, 0))[:2]
                    ckey = ("shared", e.key, fsig, self.app.language) if fsig != (0, 0) else None
                    parts.append(
                        DisclosureBody(
                            body,
                            max_width=PROSE_MAX_WIDTH,
                            cache_key=ckey,
                            cache_store=self.disclosed_lines_cache,
                        )
                    )
                elif e.summary:
                    lead = summarize_lead_text(
                        strip_markdown_inline(e.summary), OVERVIEW_NOTE_CELLS
                    )[0]
                    parts.append(
                        MaxWidthBlock(
                            ProseText(lead, style="dim"), max_width=PROSE_MAX_WIDTH, indent="    "
                        )
                    )
        return Group(*parts)

    def render_disclosed_message_channel(self, path: Path, *, fallback: str) -> RenderableType:
        c = self.file_cache.get(path)
        raw = c[2] if (c is not None and c[3] is not None) else ""
        if not raw.strip():
            return Text(fallback, style="dim")
        src = raw.lstrip("\ufeff").strip()
        lines = src.splitlines()
        if lines and lines[0].lstrip().startswith("# "):
            src = "\n".join(lines[1:]).strip()
        matches = list(MESSAGE_HEADER_RE.finditer(src))
        if not matches:
            return self.cached_markdown(src) if src else Text(fallback, style="dim")
        lead_notice = src[: matches[0].start()].strip()
        msgs = []
        for i, m in enumerate(matches):
            body = src[
                m.end() : (matches[i + 1].start() if i + 1 < len(matches) else len(src))
            ].strip()
            hd = f"#### {_msg_endpoint(m.group(3), self.app.language, self.app.tr)} → {_msg_endpoint(m.group(4), self.app.language, self.app.tr)}   {m.group(2).strip()}"
            msgs.append(f"{hd}\n\n{body}" if body else hd)
        ordered = list(reversed(msgs))
        if lead_notice.startswith("*… ("):
            ordered.append(lead_notice)
        comb = "\n\n---\n\n".join(ordered).strip()
        return self.cached_markdown(comb) if comb else Text(fallback, style="dim")

    def render_disclosed_document(
        self, path: Path, *, fallback: str, title: str | None
    ) -> RenderableType:
        c = self.file_cache.get(path)
        if c is None:
            return Text(fallback, style="dim")
        if c[3] is None:
            return (
                Text(fallback, style="dim")
                if (fallback and fallback != self.app.tr("Loading file…"))
                else Text(f"({self.app.tr('Empty file')})", style="dim")
            )
        if title is None:
            return c[3]
        src = c[2].lstrip("\ufeff").lstrip()
        while cm := HTML_COMMENT_RE.match(src):
            src = src[cm.end() :].lstrip()
        head, _, body = src.partition("\n")
        if (pm := re.match(r"#{1,6}[ \t]+", head)) and HTML_COMMENT_RE.sub(
            "", head[pm.end() :]
        ).strip() == title:
            return (
                self.cached_markdown(body.strip()) if body.strip() else Text(fallback, style="dim")
            )
        return c[3]

    def render_watchdog_markdown_sections(
        self, *, number: int, raw_text: str, fallback_markdown: RenderableType
    ) -> RenderableType:
        pre, secs = split_markdown_h2_sections(raw_text)
        if len(secs) < 2:
            return MaxWidthBlock(fallback_markdown, max_width=PROSE_MAX_WIDTH, indent="  ")
        blocks: list[RenderableType] = []
        if pre:
            ls = pre.splitlines()
            if ls and re.match(r"^#[ \t]+", ls[0].strip()):
                pre = "\n".join(ls[1:]).strip()
            if pre:
                blocks.append(
                    MaxWidthBlock(self.cached_markdown(pre), max_width=PROSE_MAX_WIDTH, indent="  ")
                )
        for idx, (st, sb) in enumerate(secs):
            if blocks:
                blocks.append(Text(""))
            sh, se = self.collapsible_section_heading(
                st, section_key=f"watchdog:{number}:{idx}", indent="  "
            )
            blocks.append(sh)
            if se and sb:
                blocks.append(
                    DisclosureBody(
                        MaxWidthBlock(self.cached_markdown(sb), max_width=PROSE_MAX_WIDTH)
                    )
                )
        return Group(*blocks)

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
        exp = self.is_section_expanded(section_key, default=default_expanded)
        act = (
            action
            if action is not None
            else f"app.toggle_section({section_key!r}, {default_expanded!r})"
        )
        icon, ct, ck = (
            ("▾" if exp else "▸"),
            clean_inline_latex(title.replace("`", "")),
            {"@click": act},
        )
        hd = ProseText(indent, justify="left")
        if not indent:
            hd.append("▍\u00a0", style=Style(color=COLOR_BLUE, bold=True, meta=ck))
            hd.append(f"{icon}\u00a0", style=Style(color=COLOR_BLUE, meta=ck))
            hd.append(ct, style=Style(bold=True, meta=ck))
        else:
            hd.append(f"{icon}\u00a0{ct}", style=Style(color=COLOR_BLUE, bold=exp, meta=ck))
        if subtitle:
            hd.append(f"   {subtitle}", style="dim")
        return hd, exp

    def collapsible_header(
        self, title: str, *, expanded: bool, action: str, badge: str = "", indent: str = ""
    ) -> ProseText:
        ck = {"@click": action}
        ls = Style(color=COLOR_BLUE, bold=expanded, meta=ck)
        hd = ProseText(indent, justify="left")
        hd.append(f"{'▾' if expanded else '▸'}\u00a0", style=ls)
        hd.append_text(
            format_inline_code_title(
                title, base_style=ls, code_style=Style(color=COLOR_BLUE, bold=True, meta=ck)
            )
        )
        if badge:
            hd.append(f"  {badge}", style="dim")
        return hd

    def item_record_path(self, item: ExplorationItem) -> Path | None:
        return res[0] if (res := self.app.resolve_item_record_path(item)) is not None else None

    def cached_markdown(self, source: str) -> Markdown:
        norm = normalize_prose_markdown(source)
        if (c := self.markdown_cache.get(norm)) is not None:
            self.markdown_cache.move_to_end(norm)
            return c
        rend = CleanMarkdown(norm)
        self.markdown_cache[norm] = rend
        while len(self.markdown_cache) > 256:
            self.markdown_cache.popitem(last=False)
        return rend

    async def cache_markdown_file(
        self,
        path: Path,
        root: Path | None,
        *,
        allow_binary: bool = False,
        record_item: ExplorationItem | None = None,
        resolve_root_parent_depth: int = 0,
    ) -> tuple[bool, str]:
        """Stat, read, and parse `path` off-thread when `(mtime_ns, size)` changes."""
        prev_sig = self.file_cache[path][:2] if path in self.file_cache else None
        is_light = not self.app.current_theme.dark

        def _work() -> tuple[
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
            if prev_sig is not None and sig == prev_sig:
                return ("unchanged", sig, "", None, None)
            eff = root
            if eff is None and resolve_root_parent_depth > 0:
                eff = path.parents[resolve_root_parent_depth - 1].resolve()
            if allow_binary:
                raw, is_bin = read_companion_preview(path, eff)
                if is_bin:
                    return (
                        "loaded",
                        sig,
                        "",
                        CleanMarkdown(f"*({st.st_size:,} bytes binary file)*"),
                        None,
                    )
            else:
                raw = read_document(path, eff)
            stripped = raw.strip()
            if not stripped:
                return ("loaded", sig, raw, None, None)
            if record_item is not None:
                norm_r = normalize_prose_markdown(
                    clean_inline_record_markdown(raw, item=record_item)
                )
                return (
                    "loaded",
                    sig,
                    raw,
                    None,
                    (norm_r, CleanMarkdown(norm_r)) if norm_r.strip() else None,
                )
            if path.suffix.lower() in (".md", ".markdown"):
                return ("loaded", sig, raw, CleanMarkdown(stripped), None)
            ls = stripped.splitlines()
            prev = (
                "\n".join(ls[:240]) + f"\n\n# … ({len(ls) - 240} more lines in {path.name})"
                if len(ls) > 240
                else stripped
            )
            _, lex = _file_kind_and_lexer(path.suffix)
            return (
                "loaded",
                sig,
                raw,
                Syntax(
                    prev,
                    lex,
                    theme=syntax_theme_for_light(is_light),
                    word_wrap=True,
                    background_color="default",
                ),
                None,
            )

        try:
            outcome, sig, txt, doc, pre = await asyncio.to_thread(_work)
            if outcome == "missing" or sig is None:
                return (self.file_cache.pop(path, None) is not None, "")
            if outcome == "unchanged":
                if path in self.file_cache:
                    self.file_cache.move_to_end(path)
                return (False, "")
            if pre is not None:
                self.markdown_cache[pre[0]] = pre[1]
                self.markdown_cache.move_to_end(pre[0])
                while len(self.markdown_cache) > 256:
                    self.markdown_cache.popitem(last=False)
            self.file_cache[path] = (sig[0], sig[1], txt, doc)
            self.file_cache.move_to_end(path)
            while len(self.file_cache) > _MAX_FILE_CACHE:
                self.file_cache.popitem(last=False)
            return (True, "")
        except (OSError, UnicodeError) as exc:
            self.file_cache.pop(path, None)
            return (True, str(exc))

    async def refresh_file(self) -> None:
        if self.tab == "shared-tab":
            updated = False
            for e in self.app.shared_entries:
                if self.is_shared_entry_expanded(e):
                    updated = (await self.cache_markdown_file(e.path, e.root))[0] or updated
            if updated and self.tab == "shared-tab":
                self.show_selection()
        elif self.tab == "knowledge-tab":
            updated = False
            for e in self.app.knowledge_entries:
                if (ek := e.unique_key) not in self.expanded_knowledge_keys:
                    continue
                updated = (
                    await self.cache_markdown_file(e.path, None, resolve_root_parent_depth=2)
                )[0] or updated
                for a in e.companion_assets:
                    if _asset_key(ek, a.relative_path) in self.expanded_knowledge_asset_keys:
                        updated = (
                            await self.cache_markdown_file(
                                a.path, a.containment_root, allow_binary=True
                            )
                        )[0] or updated
            if updated and self.tab == "knowledge-tab":
                self.show_selection()
        elif (rep := self.app.selected_watchdog_report) is not None and (
            self.tab == "watchdog-tab" or self.app.selected_exploration_item is None
        ):
            wdir = self.app.watchdog_reports.directory if self.app.watchdog_reports else rep.parent
            changed, err = await self.cache_markdown_file(rep, wdir)
            if self.app.selected_watchdog_report == rep and (changed or err != self.read_error):
                self.read_error = err
                self.show_selection()
        elif (it := self.app.selected_exploration_item) is not None and self.tab == "proposal-tab":
            changed = False
            if (rec := self.app.resolve_item_record_path(it)) is not None:
                changed = (await self.cache_markdown_file(rec[0], rec[1], record_item=it))[0]
            if it.status in _LIVE_PROGRESS_STATUSES and it.code_workspace_path:
                changed = (
                    await self.cache_workspace_progress(Path(it.code_workspace_path))
                ) or changed
            if changed and self.app.selected_exploration_item == it and self.tab == "proposal-tab":
                self.show_selection()

    def cached_workspace_progress(self, item: ExplorationItem) -> LiveWorkspaceProgress | None:
        """Return cached zero-token live workspace diff summary for an active node, if any."""
        if item.status not in _LIVE_PROGRESS_STATUSES or not item.code_workspace_path:
            return None
        ws_path = Path(item.code_workspace_path).expanduser()
        entry = self.workspace_progress_cache.get(ws_path)
        if entry is None:
            return None
        self.workspace_progress_cache.move_to_end(ws_path)
        return entry[1]

    async def cache_workspace_progress(self, ws_path: Path) -> bool:
        """Refresh `workspace_progress_cache[ws_path]` off-thread with a short TTL."""
        resolved = ws_path.expanduser()
        now = time.monotonic()
        prev = self.workspace_progress_cache.get(resolved)
        if prev is not None and (now - prev[0]) < _WORKSPACE_PROGRESS_TTL_SECONDS:
            self.workspace_progress_cache.move_to_end(resolved)
            return False
        latest = await asyncio.to_thread(_probe_live_workspace_progress, resolved)
        self.workspace_progress_cache[resolved] = (now, latest)
        self.workspace_progress_cache.move_to_end(resolved)
        while len(self.workspace_progress_cache) > _MAX_WORKSPACE_PROGRESS_CACHE:
            self.workspace_progress_cache.popitem(last=False)
        return prev is None or prev[1] != latest


class DetailScroll(VerticalScroll):
    def on_mouse_scroll_left(self, event: events.MouseScrollLeft) -> None:
        event.stop()

    def on_mouse_scroll_right(self, event: events.MouseScrollRight) -> None:
        event.stop()


def _asset_key(entry_key: str, relative_path: str) -> str:
    return f"{entry_key}::asset::{relative_path}"


def _asset_badge(tr: object, asset: CompanionAsset) -> tuple[str, str]:
    tfn = tr if callable(tr) else (lambda s: s)
    b = asset.size_bytes
    sz = (
        f"{b}\u00a0B"
        if b < 1024
        else (f"{b / 1024:.1f}\u00a0KB" if b < 1048576 else f"{b / 1048576:.1f}\u00a0MB")
    )
    if asset.line_count is None:
        st = str(tfn("binary ({size})")).format(size=sz)
    elif asset.line_count == 1:
        st = str(tfn("1 line ({size})")).format(size=sz).replace("1 ", "1\u00a0", 1)
    else:
        st = (
            str(tfn("{count} lines ({size})"))
            .format(count=asset.line_count, size=sz)
            .replace(f"{asset.line_count} ", f"{asset.line_count}\u00a0", 1)
        )
    return (str(tfn(asset.origin)), st)


def _msg_endpoint(raw: str, language: str, tr: object) -> str:
    c = raw.strip()
    if c == "global":
        return str(tr("Team broadcast")) if callable(tr) else "Team broadcast"
    lang: Literal["zh", "en"] = "zh" if language == "zh" else "en"
    if c.startswith("workgroup:"):
        return localize_workgroup_name(c.removeprefix("workgroup:").strip(), lang)
    c = c.removeprefix("member:").strip()
    if "/" in c:
        wg, ag = c.split("/", 1)
        return f"{localize_workgroup_name(wg, lang)} / `{ag}`"
    return f"`{c}`" if c else "—"


def _shared_title(details: ProgressDetails, entry: SharedDocEntry) -> str:
    app = details.app
    if entry.scope in ("global", "workgroup"):
        return app.tr("Team broadcast" if entry.scope == "global" else "Group channel")
    if "/" in entry.audience:
        wg, ag = entry.audience.split("/", 1)
        return f"{localize_workgroup_name(wg, app.language)} / {ag}"
    return entry.audience


def _shared_badge(details: ProgressDetails, entry: SharedDocEntry) -> str:
    tr = details.app.tr
    size_part = entry.badge.rpartition("  ")[2].strip() or entry.badge
    bits: list[str] = []
    if entry.message_count > 0:
        bits.append(tr("{count} msgs").format(count=entry.message_count))
    if entry.latest_timestamp:
        bits.append(tr("latest {time}").format(time=entry.latest_timestamp))
    if size_part:
        bits.append(size_part)
    return "  ".join(bits)
