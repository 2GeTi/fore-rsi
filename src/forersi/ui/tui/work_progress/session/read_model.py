# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner async `SessionReadModel` unifying all TUI session caches off the event loop."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

from forersi import reporting as _rep
from forersi.agent_runtimes import account_profiles as _ap
from forersi.agent_runtimes.base_runtime import COMPLETED_WORKFLOW_TOKENS, TERMINAL_PANE_STATES
from forersi.agent_runtimes.quota_monitor import is_profile_quota_healthy
from forersi.agent_runtimes.usage.saved_transcript import (
    count_member_tool_calls,
    discover_saved_members,
    infer_member_role_name,
)
from forersi.agent_runtimes.usage.store import split_member_reference
from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    collect_session_usage,
    read_fast_initial_session_usage,
)
from forersi.config import UiLanguage, WorkflowConfig
from forersi.reporting.task_report import build_report_comparison_groups
from forersi.sessions.location import owns_native_harness_storage, resolve_remote_ssh_mirror
from forersi.sessions.manager import resolve_session_storage
from forersi.sessions.remote_responder import (
    REMOTE_HOST_RESOURCES_RELATIVE_PATH,
    sample_host_resources,
)
from forersi.ui.tui.work_progress.graphs import sidecar_graphs as _sg
from forersi.ui.tui.work_progress.i18n import PauseDiagnostic, clean_model_label
from forersi.ui.tui.work_progress.panels.detail_widgets import read_client_light_signal
from forersi.ui.tui.work_progress.runtime import (
    installed_ui_package_mtime_ns,
    progress_runtime_stamp_path,
)
from forersi.ui.tui.work_progress.session import node_timing as _nt
from forersi.ui.tui.work_progress.session import pause_recovery as _pr
from forersi.ui.tui.work_progress.session import resource_status as _rs
from forersi.ui.tui.work_progress.session import subworkflows as _sw
from forersi.ui.tui.work_progress.session import team_snapshot as _ts
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    PoolChangeMonitor,
    SessionProgress,
)
from forersi.workflow_runtimes.exploration_pool import task_state as _tst
from forersi.workflow_runtimes.exploration_pool.task import Task, read_task_active_windows
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    effective_quota_auto_resume_enabled,
    quota_auto_resume_due_signature,
)
from forersi.workflow_runtimes.handoffs.roster import read_saved_role_quota_caps
from forersi.workflow_runtimes.knowledge.shared_docs import (
    SharedDocEntry,
    SharedDocs,
    resolve_session_brief_path,
)
from forersi.workflow_runtimes.knowledge.store import (
    KnowledgeEntry,
    KnowledgeStore,
    discover_effective_session_knowledge_roots,
)
from forersi.workflow_runtimes.monitoring.activity_log import (
    ACTIVITY_LOG_FILENAME,
    read_activity_records,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    EffectiveSessionBudgetSnapshot,
    OperatorPauseState,
    read_operator_pause_state,
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.subworkflows import SubworkflowBinding, discover_session_subworkflows
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "ClientSignalsSnapshot",
    "SessionReadModel",
    "SessionViewSnapshot",
    "load_off_view_budget_context",
]

HOST_CACHE_TTL_SECONDS = 5.0
_VALID_STATES = {s.value for s in WorkflowState}


def _rt(sdir: Path) -> Path:
    return sdir / WorkflowConfig.RUNTIME_DIR_NAME


@dataclass(frozen=True, slots=True)
class ClientSignalsSnapshot:
    client_light: bool | None = None
    client_kitty: bool = False
    client_ssh: bool = False
    cell_aspect: float = 0.5


@dataclass(frozen=True, slots=True)
class OffViewBudgetContext:
    usage_summary: SessionUsageSummary
    workflow_state: WorkflowState | None
    pause_diag: PauseDiagnostic | None


@dataclass(frozen=True, slots=True)
class SessionViewSnapshot:
    pool_changed: bool
    pool_revision: int
    items: tuple[ExplorationItem, ...]
    session_progress: SessionProgress
    baselines: dict[_rep.ComparisonKey, _rep.MeasuredBaseline]
    comparable_groups: dict[_rep.ComparisonKey, list[_rep.Observation]]
    report_paths: tuple[Path, ...]
    task_goal: str
    task_budgets: _tst.TaskBudgets
    task_stop: _tst.TaskStop | None
    workflow_name: str
    supports_progress_charts: bool
    workflow_state: WorkflowState | None
    standby_live: bool
    stop_reason: str | None
    workflow_signature: tuple[int, int] | None
    stopping_mode: Literal["pause", "finish"] | None
    has_task_report: bool
    usage_summary: SessionUsageSummary
    knowledge_entries: tuple[KnowledgeEntry, ...]
    shared_entries: tuple[SharedDocEntry, ...]
    team_snapshot: _ts.AgentTeamSnapshot
    node_projection: _ts.NodeStatusProjection
    phase_timing_context: _nt.SessionPhaseTimingContext
    node_inner_sessions: dict[str, tuple[_sw.NodeInnerSession, ...]]
    root_inner_sessions: tuple[_sw.InnerSessionSummary, ...]
    root_workflow_state: WorkflowState | None
    root_standby_live: bool
    root_stop_reason: str | None
    root_task_stop: _tst.TaskStop | None
    root_workflow_signature: tuple[int, int] | None
    root_stopping_mode: Literal["pause", "finish"] | None
    ssh_disconnect_error: str | None
    root_ssh_disconnect_error: str | None
    resource_telemetry: _rs.ResourceTelemetrySnapshot
    inner_experiment_pulse: _rs.InnerExperimentPulse | None
    reference_models: dict[str, str]
    viewed_auto_resume: bool
    root_auto_resume: bool
    pause_diagnostic: PauseDiagnostic | None
    root_pause_diagnostic: PauseDiagnostic | None
    pause_alerts: _pr.PauseAlertResolution
    due_child_auto_resumes: tuple[tuple[str, Path, tuple[int, int]], ...]
    archive_stamp_sig: tuple[int, int] | None
    ui_package_mtime_ns: int
    client_signals: ClientSignalsSnapshot = field(default_factory=ClientSignalsSnapshot)
    pause_at_cost_usd: float | None = None
    pause_effective_spent_usd: float | None = None
    pause_segment_usd: tuple[float, float] | None = None
    sidecar_projection: _sg.SidecarViewProjection | None = None
    report_timestamps: Mapping[Path, str] = field(default_factory=dict)
    item_record_paths: Mapping[str, tuple[Path, Path]] = field(default_factory=dict)
    effective_budget: EffectiveSessionBudgetSnapshot | None = None

    def data_signature(self) -> tuple[object, ...]:
        u, cs, sp, eb = (
            self.usage_summary,
            self.client_signals,
            self.sidecar_projection,
            self.effective_budget,
        )
        return (
            self.pool_revision,
            self.task_goal,
            self.task_budgets,
            self.task_stop,
            self.workflow_name,
            self.supports_progress_charts,
            self.workflow_state,
            self.standby_live,
            self.stop_reason,
            self.stopping_mode,
            self.pause_at_cost_usd,
            self.pause_effective_spent_usd,
            self.pause_segment_usd,
            self.report_paths,
            self.has_task_report,
            u.total,
            u.experiment_seconds,
            u.experiment_unit_seconds,
            (
                eb.is_coupled,
                eb.combined_usage.total,
                round(eb.effective_elapsed_seconds),
            )
            if eb is not None and eb.is_coupled
            else None,
            self.knowledge_entries,
            self.shared_entries,
            self.team_snapshot,
            self.node_projection,
            self.phase_timing_context.lease_status_signature(),
            self.node_inner_sessions,
            self.resource_telemetry,
            self.inner_experiment_pulse,
            self.ssh_disconnect_error,
            self.reference_models,
            self.viewed_auto_resume,
            self.root_auto_resume,
            self.pause_alerts,
            cs.client_kitty,
            cs.client_ssh,
            sp.graph_signature() if sp is not None else None,
        )


class _TickBag:
    def __init__(self) -> None:
        self._j: dict[Path, dict[str, object] | None] = {}
        self._w: dict[Path, Mapping[str, object] | None] = {}
        self._s: dict[Path, _tst.TaskStop | None] = {}
        self._sub: dict[Path, tuple[SubworkflowBinding, ...]] = {}
        self._op: dict[Path, OperatorPauseState | None] = {}

    def json_obj(self, p: Path) -> dict[str, object] | None:
        return self._j.setdefault(p, _sw.read_json_object(p)) if p not in self._j else self._j[p]

    def wf(self, d: Path) -> Mapping[str, object] | None:
        return (
            self._w.setdefault(d, WorkflowRunner.read_workflow_session(d))
            if d not in self._w
            else self._w[d]
        )

    def stop(self, d: Path) -> _tst.TaskStop | None:
        return self._s.setdefault(d, _tst.read_task_stop(d)) if d not in self._s else self._s[d]

    def subs(self, d: Path) -> tuple[SubworkflowBinding, ...]:
        return (
            self._sub.setdefault(d, tuple(discover_session_subworkflows(d)))
            if d not in self._sub
            else self._sub[d]
        )

    def op_pause(self, d: Path) -> OperatorPauseState | None:
        return (
            self._op.setdefault(d, read_operator_pause_state(d))
            if d not in self._op
            else self._op[d]
        )


class SessionReadModel:
    """Single-owner async read model managing all disk, SQLite, usage, timing, and resource caches."""

    def __init__(self, session_directory: Path) -> None:
        res = session_directory.resolve()
        self.root_session_directory = self.session_directory = res
        self.inner_stats_cache: _sw.ChildSessionStatsCache = {}
        self.sidecar_graph_cache = _sg.SidecarGraphPollCache()
        self._report_stamps: dict[Path, tuple[tuple[int, int], str]] = {}
        self._host_cache: tuple[float, Path, _rs.HostResourceSnapshot] | None = None
        self._res_cache: tuple[object, _rs.ResourceTelemetrySnapshot] | None = None
        self._pulse_cache: tuple[object, _rs.InnerExperimentPulse | None] | None = None
        self._inner_act_cache: dict[Path, tuple[object, _nt.ActivityIndex]] = {}
        self._root_pool_cache: (
            tuple[Path, tuple[int, int], tuple[int, int] | None, list[ExplorationItem]] | None
        ) = None
        self.reload_poll_tick = self.pool_revision = self.cached_ui_package_mtime_ns = 0
        self._closed = False
        self.pool: ExplorationPool | None = None
        self.pool_monitor: PoolChangeMonitor | None = None
        self.watchdog_reports: WatchdogReports | None = None
        self.knowledge_store: KnowledgeStore | None = None
        self.shared_docs: SharedDocs | None = None
        self._reset_caches(res)

    def _reset_caches(self, target_dir: Path) -> None:
        self.session_directory = target_dir.resolve()
        rt = _rt(self.session_directory)
        self.task_report_path = self.session_directory / "report.md"
        self.task_dir = rt / _tst.TASK_DIR_NAME
        self.checkpoint_path = rt / "workflow" / "checkpoint.json"
        self.agent_states_path = rt / "agent_states.json"
        self.activity_path = rt / ACTIVITY_LOG_FILENAME
        self.elapsed_path = self.task_dir / _tst.TASK_ELAPSED_FILENAME
        self.items: list[ExplorationItem] = []
        self.item_record_paths: dict[str, tuple[Path, Path]] = {}
        self.session_progress = SessionProgress()
        self.baselines: dict[_rep.ComparisonKey, _rep.MeasuredBaseline] = {}
        self.comparable_groups: dict[_rep.ComparisonKey, list[_rep.Observation]] = {}
        self.last_raw_state: str | None = "__uninitialized__"
        self.task_goal, self.task_budgets = "", _tst.TaskBudgets()
        self.task_goal_sig: tuple[Path, int, int] | None = None
        self.team_state_sig: object = None
        self.team_snapshot = _ts.AgentTeamSnapshot()
        self._act_sig: object = None
        self._act_idx = _nt.ActivityIndex()
        self._timing_sig: object = None
        self._timing_ctx = _nt.SessionPhaseTimingContext()
        self._res_cache = self._pulse_cache = None
        self.usage_poll_tick = 0
        self.live_usage_synced = False
        self.usage_summary = SessionUsageSummary()
        self.effective_budget: EffectiveSessionBudgetSnapshot | None = None
        self._eff_budget_sig: object = None
        self.reference_models: dict[str, str] = {}
        self.sidecar_graph_cache.clear()

    def _ensure_stores_sync(self) -> None:
        if self.pool_monitor is not None:
            return
        self.pool = ExplorationPool(self.session_directory, read_only=True)
        self.pool_monitor = self.pool.open_change_monitor()
        self.watchdog_reports = WatchdogReports(_watchdog_dir(self.session_directory))
        kb_dir = _sg.resolve_viewer_knowledge_directory(
            self.session_directory, root_session_directory=self.root_session_directory
        )
        self.knowledge_store = KnowledgeStore(
            self.session_directory,
            directory=kb_dir,
            package_roots=discover_effective_session_knowledge_roots(self.session_directory),
        )
        self.shared_docs = SharedDocs(self.session_directory)
        if self.cached_ui_package_mtime_ns == 0:
            self.cached_ui_package_mtime_ns = installed_ui_package_mtime_ns()

    @property
    def closed(self) -> bool:
        return self._closed or (self.pool_monitor is not None and self.pool_monitor.closed)

    def invalidate_task_metadata(self) -> None:
        self.task_goal_sig = None
        self.effective_budget = None
        self._eff_budget_sig = None

    def invalidate_team_cache(self) -> None:
        self.team_state_sig = None

    async def rebind(self, target_dir: Path) -> None:
        await asyncio.to_thread(self._rebind_sync, target_dir)

    def _rebind_sync(self, target_dir: Path) -> None:
        if self.pool_monitor is not None:
            self.pool_monitor.close()
            self.pool_monitor = None
        self.pool = None
        self._reset_caches(target_dir)
        self._ensure_stores_sync()

    async def close(self) -> None:
        self._closed = True
        await asyncio.to_thread(self._close_sync)

    def _close_sync(self) -> None:
        if self.pool_monitor is not None:
            self.pool_monitor.close()

    async def poll_client_signals(self) -> ClientSignalsSnapshot:
        return await asyncio.to_thread(_read_client_signals_snapshot, self.root_session_directory)

    async def poll(
        self, *, is_root_view: bool, language: UiLanguage, entry_archive_path: Path | None
    ) -> SessionViewSnapshot:
        return await asyncio.to_thread(self._poll_sync, is_root_view, language, entry_archive_path)

    def _read_root_pool_items(self, root_dir: Path) -> list[ExplorationItem]:
        """Read root `ExplorationPool` items with `(lineage.sqlite3, lineage.sqlite3-wal)` mtime caching."""
        db_path = root_dir / "explorations" / "lineage.sqlite3"
        wal_path = Path(f"{db_path}-wal")
        db_sig = _sw.file_stat_signature(db_path)
        if db_sig is None:
            self._root_pool_cache = None
            return []
        wal_sig = _sw.file_stat_signature(wal_path)
        cached = self._root_pool_cache
        if (
            cached is not None
            and cached[0] == root_dir
            and cached[1] == db_sig
            and cached[2] == wal_sig
        ):
            return cached[3]
        items: list[ExplorationItem] = []
        with suppress(OSError, sqlite3.Error, ValueError):
            items = ExplorationPool(root_dir, read_only=True).list()
        post_db_sig = _sw.file_stat_signature(db_path) or db_sig
        post_wal_sig = _sw.file_stat_signature(wal_path)
        self._root_pool_cache = (root_dir, post_db_sig, post_wal_sig, items)
        return items

    def _poll_sync(
        self, is_root_view: bool, language: UiLanguage, entry_archive_path: Path | None
    ) -> SessionViewSnapshot:
        """Poll all session stores, SQLite pools, usage ledgers, timing, and alerts off the UI loop.

        Called by `SessionReadModel.poll` inside a worker thread on every 1.0s refresh tick.
        Returns an immutable `SessionViewSnapshot` with per-tick JSON/file memoization and mtime caches.
        """
        self._ensure_stores_sync()
        assert (
            self.pool
            and self.pool_monitor
            and self.watchdog_reports
            and self.knowledge_store
            and self.shared_docs
        )
        tick_bag = _TickBag()
        session_dir, root_dir = self.session_directory, self.root_session_directory
        workflow_record = tick_bag.wf(session_dir)
        raw_state = (
            None
            if workflow_record is None
            else str(workflow_record.get("state", WorkflowState.UNKNOWN))
        )
        state_changed = raw_state != self.last_raw_state
        self.last_raw_state = raw_state

        pool_changed = self.pool_monitor.poll()
        if pool_changed or state_changed:
            try:
                next_items, next_progress = self.pool.read_progress()
            except (OSError, sqlite3.Error, ValueError):
                self.pool_monitor.mark_dirty()
                pool_changed = False
            else:
                if (
                    pool_changed
                    or next_items != self.items
                    or next_progress != self.session_progress
                ):
                    self.pool_revision += 1
                    pool_changed = True
                self.items, self.session_progress = next_items, next_progress
                pool_root = self.pool.directory.resolve()
                self.item_record_paths = {
                    item.exploration_id: (
                        self.pool.exploration_record_path(item.exploration_id),
                        pool_root,
                    )
                    for item in self.items
                    if item.exploration_id is not None
                }
                baseline_index, groups = build_report_comparison_groups(
                    self.items,
                    include_stage_history=True,
                    current_elapsed_seconds=self.usage_summary.active_seconds,
                )
                self.comparable_groups = groups
                self.baselines = {
                    key: baseline
                    for key, observations in groups.items()
                    if (baseline := _rep.comparison_baseline(observations, baseline_index))
                    is not None
                }
                for item in self.items:
                    if (
                        item.reused_from
                        and not item.explorer_model
                        and item.reused_from not in self.reference_models
                    ):
                        self.reference_models[item.reused_from] = _ref_creator_model(
                            session_dir, item.reused_from
                        )

        checkpoint = tick_bag.json_obj(self.checkpoint_path)
        agent_states = tick_bag.json_obj(self.agent_states_path)
        subworkflows = tick_bag.subs(session_dir)
        raw_workflow_name = (
            str(workflow_record.get("workflow_name") or "").strip()
            if isinstance(workflow_record, Mapping)
            else ""
        )
        watchdog_dir = _watchdog_dir(session_dir, checkpoint, raw_workflow_name)
        if watchdog_dir / "watchdog" != self.watchdog_reports.directory:
            self.watchdog_reports = WatchdogReports(watchdog_dir)
        report_paths = tuple(self.watchdog_reports.list())
        report_stamps = self._report_ts(report_paths)
        task_goal, task_budgets = self._read_task_meta(tick_bag)
        task_stop = tick_bag.stop(session_dir)
        has_task_report = self.task_report_path.is_file()

        knowledge_dir = _sg.resolve_viewer_knowledge_directory(
            session_dir, checkpoint, root_session_directory=root_dir
        )
        if knowledge_dir != self.knowledge_store.directory:
            self.knowledge_store = KnowledgeStore(session_dir, directory=knowledge_dir)
        self.knowledge_store.package_roots = discover_effective_session_knowledge_roots(session_dir)
        knowledge_entries = tuple(self.knowledge_store.list_all())
        shared_entries = tuple(self.shared_docs.list_entries())

        timing_ctx = self._poll_timing(tick_bag, agent_states, checkpoint, subworkflows)
        workflow_name, supports_charts, workflow_state, standby_live, stop_reason = _parse_wf(
            workflow_record, bool(self.items and not report_paths)
        )
        sidecar_projection = self.sidecar_graph_cache.poll(
            session_directory=session_dir,
            root_session_directory=root_dir,
            workflow_name=workflow_name,
            raw_ckpt=checkpoint,
            knowledge_entries=knowledge_entries,
            report_paths=report_paths,
            language=language,
        )
        record_paths = {
            **(
                sidecar_projection.target_record_paths
                if (sidecar_projection and sidecar_projection.target_record_paths)
                else {}
            ),
            **self.item_record_paths,
        }
        team_snapshot = self._poll_team(
            report_paths,
            agent_states,
            checkpoint,
            workflow_record,
            timing_ctx,
            language,
            sidecar_projection,
        )
        node_inner_sessions = _sw.resolve_node_inner_sessions(
            session_dir,
            self.items,
            checkpoint,
            stats_cache=self.inner_stats_cache,
            discovered_subworkflows=subworkflows,
        )
        workflow_sig = _sw.file_stat_signature(
            WorkflowRunner.runtime_directory(session_dir) / WorkflowConfig.SESSION_RECORD_NAME
        )

        if is_root_view:
            root_workflow, root_task_stop, root_workflow_sig = (
                workflow_record,
                task_stop,
                workflow_sig,
            )
            root_inner_sessions = _sw.summarize_inner_sessions(
                session_dir,
                self.items,
                checkpoint,
                node_inner_sessions,
                stats_cache=self.inner_stats_cache,
                discovered_subworkflows=subworkflows,
            )
            inner_pulse = self._poll_pulse(tick_bag, checkpoint)
        else:
            root_workflow, root_task_stop = tick_bag.wf(root_dir), tick_bag.stop(root_dir)
            root_workflow_sig = _sw.file_stat_signature(
                WorkflowRunner.runtime_directory(root_dir) / WorkflowConfig.SESSION_RECORD_NAME
            )
            root_checkpoint = tick_bag.json_obj(_rt(root_dir) / "workflow" / "checkpoint.json")
            root_subworkflows = tick_bag.subs(root_dir)
            root_items = self._read_root_pool_items(root_dir)
            root_node_inner = _sw.resolve_node_inner_sessions(
                root_dir,
                root_items,
                root_checkpoint,
                stats_cache=self.inner_stats_cache,
                discovered_subworkflows=root_subworkflows,
            )
            root_inner_sessions = _sw.summarize_inner_sessions(
                root_dir,
                root_items,
                root_checkpoint,
                root_node_inner,
                stats_cache=self.inner_stats_cache,
                discovered_subworkflows=root_subworkflows,
            )
            inner_pulse = None

        usage_summary = self._poll_usage(raw_state, pool_changed, state_changed)
        eff_budget = self._poll_effective_budget(
            session_dir,
            task_budgets=task_budgets,
            usage_summary=usage_summary,
            pool_changed=pool_changed,
            state_changed=state_changed,
        )
        effective_budgets = eff_budget.budgets if eff_budget.is_coupled else task_budgets
        budget_usage = eff_budget.combined_usage if eff_budget.is_coupled else usage_summary
        resource_telemetry = self._poll_resources(tick_bag, checkpoint)
        _, _, root_state, root_standby_live, root_stop_reason = _parse_wf(root_workflow, False)
        root_stopping_mode = _stopping_mode(root_workflow, root_state, root_dir)
        viewed_stopping_mode = (
            root_stopping_mode
            if is_root_view
            else _stopping_mode(workflow_record, workflow_state, session_dir)
        )
        ssh_error = _ssh_err(session_dir)
        root_ssh_error = ssh_error if is_root_view else _ssh_err(root_dir)
        root_auto_resume = effective_quota_auto_resume_enabled(root_dir)
        viewed_auto_resume = (
            root_auto_resume
            if is_root_view
            else effective_quota_auto_resume_enabled(
                session_dir,
                fallback_enabled=root_auto_resume
                and any(
                    c.managed and c.directory.resolve() == session_dir for c in root_inner_sessions
                ),
            )
        )
        viewed_op_pause = tick_bag.op_pause(session_dir)
        root_op_pause = viewed_op_pause if is_root_view else tick_bag.op_pause(root_dir)
        viewed_pause_at = (
            viewed_op_pause.active_target_cost_usd if viewed_op_pause is not None else None
        )
        root_pause_at = root_op_pause.active_target_cost_usd if root_op_pause is not None else None
        is_managed_inner = not is_root_view and any(
            c.managed and c.directory.resolve() == session_dir for c in root_inner_sessions
        )
        inherited_root_pause = (
            viewed_pause_at is None and is_managed_inner and root_pause_at is not None
        )
        active_op_pause = root_op_pause if inherited_root_pause else viewed_op_pause
        pause_at_usd = root_pause_at if inherited_root_pause else viewed_pause_at
        if inherited_root_pause:
            pause_spent_usd: float | None = resolve_effective_session_budget_and_usage(
                root_dir,
            ).combined_usage.total.cost_usd
        elif eff_budget.is_coupled or pause_at_usd is not None:
            pause_spent_usd = eff_budget.combined_usage.total.cost_usd
        else:
            pause_spent_usd = None
        pause_segment_usd = (
            (
                max(
                    0.0,
                    (pause_spent_usd if pause_spent_usd is not None else 0.0)
                    - active_op_pause.baseline_cost_usd,
                ),
                active_op_pause.pause_after_cost_usd,
            )
            if (pause_at_usd is not None and active_op_pause is not None)
            else None
        )

        pause_diag = _pr.diagnose_session_pause(
            session_dir,
            state_value=workflow_state.value if workflow_state else None,
            stop_reason=stop_reason,
            task_stop=task_stop,
            workflow_signature=workflow_sig,
            language=language,
            auto_resume_enabled=viewed_auto_resume,
            ssh_disconnect_error=ssh_error,
            operator_pause_state=viewed_op_pause,
        )
        root_pause_diag = (
            pause_diag
            if is_root_view
            else _pr.diagnose_session_pause(
                root_dir,
                state_value=root_state.value if root_state else None,
                stop_reason=root_stop_reason,
                task_stop=root_task_stop,
                workflow_signature=root_workflow_sig,
                language=language,
                auto_resume_enabled=root_auto_resume,
                ssh_disconnect_error=root_ssh_error,
                operator_pause_state=root_op_pause,
            )
        )
        viewed_live = (
            task_stop is None
            and ssh_error is None
            and viewed_stopping_mode is None
            and workflow_state in (None, WorkflowState.RUNNING)
        )
        viewed_completed = workflow_state == WorkflowState.COMPLETED or bool(
            task_stop and task_stop.is_natural_completion
        )
        node_projection = _ts.build_node_status_projection(
            self.items,
            team_snapshot=team_snapshot,
            phase_timing_context=timing_ctx,
            session_progress=self.session_progress,
            baselines=self.baselines,
            live=viewed_live,
            completed=viewed_completed,
            terminal_stopped=bool(
                (task_stop and not task_stop.is_budget_limit) or viewed_stopping_mode == "finish"
            ),
            language=language,
        )
        root_live = (
            root_state in (None, WorkflowState.RUNNING)
            and root_task_stop is None
            and root_ssh_error is None
            and root_stopping_mode is None
        )
        pause_alerts = _pr.resolve_pause_alert_targets(
            viewed_directory=session_dir,
            root_directory=root_dir,
            is_root_view=is_root_view,
            viewed_live=viewed_live,
            root_live=root_live,
            viewed_diagnostic=pause_diag,
            root_diagnostic=root_pause_diag,
            inner_sessions=root_inner_sessions,
            language=language,
            viewed_auto_resume=viewed_auto_resume,
            root_auto_resume=root_auto_resume,
            viewed_budgets=effective_budgets,
            viewed_usage=budget_usage,
        )
        due_child_resumes = _due_child_resumes(
            root_dir,
            root_inner_sessions,
            root_task_stop,
            root_state,
            root_pause_diag,
            root_stopping_mode,
            root_auto_resume,
        )
        client_signals = _read_client_signals_snapshot(root_dir)
        archive_stamp = (
            _sw.file_stat_signature(progress_runtime_stamp_path(entry_archive_path))
            if entry_archive_path
            else None
        )
        self.reload_poll_tick += 1
        if self.reload_poll_tick % 3 == 0:
            self.cached_ui_package_mtime_ns = installed_ui_package_mtime_ns()

        return SessionViewSnapshot(
            pool_changed,
            self.pool_revision,
            tuple(self.items),
            self.session_progress,
            dict(self.baselines),
            {k: list(v) for k, v in self.comparable_groups.items()},
            report_paths,
            task_goal,
            effective_budgets,
            task_stop,
            workflow_name,
            supports_charts,
            workflow_state,
            standby_live,
            stop_reason,
            workflow_sig,
            viewed_stopping_mode,
            has_task_report,
            usage_summary,
            knowledge_entries,
            shared_entries,
            team_snapshot,
            node_projection,
            timing_ctx,
            node_inner_sessions,
            root_inner_sessions,
            root_state,
            root_standby_live,
            root_stop_reason,
            root_task_stop,
            root_workflow_sig,
            root_stopping_mode,
            ssh_error,
            root_ssh_error,
            resource_telemetry,
            inner_pulse,
            dict(self.reference_models),
            viewed_auto_resume,
            root_auto_resume,
            pause_diag,
            root_pause_diag,
            pause_alerts,
            due_child_resumes,
            archive_stamp,
            self.cached_ui_package_mtime_ns,
            client_signals,
            pause_at_usd,
            pause_spent_usd,
            pause_segment_usd,
            sidecar_projection,
            report_stamps,
            record_paths,
            eff_budget,
        )

    def _report_ts(self, paths: Sequence[Path]) -> dict[Path, str]:
        out: dict[Path, str] = {}
        for p in paths:
            if (sig := _sw.file_stat_signature(p)) is None:
                continue
            hit = self._report_stamps.get(p)
            if hit is not None and hit[0] == sig:
                out[p] = hit[1]
            else:
                ts = datetime.fromtimestamp(sig[0] / 1_000_000_000).strftime("%m-%d %H:%M")
                self._report_stamps[p] = (sig, ts)
                out[p] = ts
        return out

    def _poll_timing(
        self,
        bag: _TickBag,
        states: Mapping[str, object] | None,
        ckpt: Mapping[str, object] | None,
        subs: Sequence[SubworkflowBinding],
    ) -> _nt.SessionPhaseTimingContext:
        s_sigs = tuple(
            (b.directory, _sw.file_stat_signature(_rt(b.directory) / ACTIVITY_LOG_FILENAME))
            for b in subs
            if b.directory.is_dir() and b.directory != self.session_directory
        )
        sidecar_state_sigs = tuple(
            (b.directory, _sw.file_stat_signature(_rt(b.directory) / "agent_states.json"))
            for b in subs
            if b.directory.is_dir()
            and b.directory != self.session_directory
            and b.name.startswith("sidecar-")
        )
        asig = (_sw.file_stat_signature(self.activity_path), s_sigs)
        esig = _sw.file_stat_signature(self.elapsed_path)
        comb = (
            asig,
            _sw.file_stat_signature(self.agent_states_path),
            sidecar_state_sigs,
            _sw.file_stat_signature(self.checkpoint_path),
            esig,
        )
        if comb == self._timing_sig:
            return self._timing_ctx
        s_el, wins = read_task_active_windows(self.session_directory) if esig else (None, ())
        if asig != self._act_sig:
            recs = list(read_activity_records(self.session_directory))
            for b in subs:
                if (
                    b.directory.is_dir()
                    and b.directory != self.session_directory
                    and b.name.startswith("sidecar-")
                ):
                    recs.extend(read_activity_records(b.directory))
            self._act_idx = _nt.index_activity_records(
                recs, has_ledger_file=self.activity_path.is_file()
            )
            self._act_sig = asig
        extra = [
            st
            for b in subs
            if b.directory.is_dir()
            and b.directory != self.session_directory
            and b.name.startswith("sidecar-")
            and isinstance(st := bag.json_obj(_rt(b.directory) / "agent_states.json"), Mapping)
        ]
        self._timing_sig = comb
        self._timing_ctx = _nt.build_phase_timing_context(
            activity_index=self._act_idx,
            saved_elapsed=s_el,
            active_windows=wins,
            raw_agent_states=states,
            raw_checkpoint=ckpt,
            extra_state_maps=extra,
        )
        return self._timing_ctx

    def _poll_resources(
        self, bag: _TickBag, ckpt: Mapping[str, object] | None
    ) -> _rs.ResourceTelemetrySnapshot:
        tdir, delegated = _rs.resolve_compute_owner_directory(
            self.session_directory, outer_ckpt=ckpt
        )
        rssh, rroot = resolve_remote_ssh_mirror(self.session_directory)
        t_rt = _rt(tdir)
        t_task = t_rt / _tst.TASK_DIR_NAME
        rsigs = tuple(
            (p.name, _sw.file_stat_signature(p))
            for p in (sorted(t_task.glob("revision_*.json")) if t_task.is_dir() else ())
        )
        db_path = tdir / "explorations" / "lineage.sqlite3"
        sig = (
            tdir,
            delegated,
            rssh,
            _sw.file_stat_signature(t_rt / "workflow" / "checkpoint.json"),
            _sw.file_stat_signature(db_path),
            _sw.file_stat_signature(Path(f"{db_path}-wal")),
            rsigs,
            _sw.file_stat_signature(rroot / REMOTE_HOST_RESOURCES_RELATIVE_PATH) if rssh else None,
            len(self.items),
        )
        now = time.monotonic()
        fresh_h = (
            self._host_cache is not None and (now - self._host_cache[0]) < HOST_CACHE_TTL_SECONDS
        )
        if self._res_cache and self._res_cache[0] == sig and (rssh is not None or fresh_h):
            return self._res_cache[1]
        conf, online, dep = _rs.read_revision_resource_pools(tdir)
        tck = ckpt if not delegated else bag.json_obj(t_rt / "workflow" / "checkpoint.json")
        fb: Sequence[ExplorationItem] = () if delegated else self.items
        if not fb and (tdir / "explorations" / "lineage.sqlite3").is_file():
            with suppress(OSError, sqlite3.Error, ValueError, TypeError):
                fb = ExplorationPool(tdir, read_only=True).list()
        if rssh is not None:
            host = _rs.parse_host_resource_snapshot(
                bag.json_obj(rroot / REMOTE_HOST_RESOURCES_RELATIVE_PATH) or {},
                remote_ssh_target=rssh,
            )
        elif fresh_h and self._host_cache is not None and self._host_cache[1] == tdir:
            host = self._host_cache[2]
        else:
            host = _rs.parse_host_resource_snapshot(sample_host_resources(tdir))
            self._host_cache = (now, tdir, host)
        snap = _rs.build_resource_telemetry(
            tdir,
            delegated=delegated,
            configured_units=conf,
            online_units=online,
            deployment_summary=dep,
            raw_ckpt=tck,
            fallback_items=fb,
            host=host,
        )
        self._res_cache = (sig, snap)
        return snap

    def _poll_pulse(
        self, bag: _TickBag, ckpt: Mapping[str, object] | None
    ) -> _rs.InnerExperimentPulse | None:
        if not ckpt:
            return None
        tdir, delegated = _rs.resolve_compute_owner_directory(
            self.session_directory, outer_ckpt=ckpt
        )
        if not delegated:
            return None
        rt, dbp = _rt(tdir), tdir / "explorations" / "lineage.sqlite3"
        ap = rt / ACTIVITY_LOG_FILENAME
        sig = (
            _sw.file_stat_signature(self.checkpoint_path),
            tdir,
            _sw.file_stat_signature(dbp),
            _sw.file_stat_signature(Path(f"{dbp}-wal")),
            _sw.file_stat_signature(rt / "workflow" / "checkpoint.json"),
            _sw.file_stat_signature(rt / "agent_states.json"),
            _sw.file_stat_signature(ap),
            _sw.file_stat_signature(
                resolve_session_brief_path(tdir, _tst.REFERENCE_LANDMARKS_FILENAME)
            ),
        )
        if self._pulse_cache and self._pulse_cache[0] == sig:
            return self._pulse_cache[1]
        inner_items: list[ExplorationItem] = []
        if dbp.is_file():
            with suppress(OSError, sqlite3.Error, ValueError, TypeError):
                inner_items = ExplorationPool(tdir, read_only=True).list()
        if not inner_items:
            self._pulse_cache = (sig, None)
            return None
        asig = _sw.file_stat_signature(ap)
        hit = self._inner_act_cache.get(tdir)
        if hit and hit[0] == asig:
            aidx = hit[1]
        else:
            aidx = _nt.index_activity_records(
                read_activity_records(tdir), has_ledger_file=ap.is_file()
            )
            self._inner_act_cache[tdir] = (asig, aidx)
        sel, wins = read_task_active_windows(tdir)
        itctx = _nt.build_phase_timing_context(
            activity_index=aidx,
            saved_elapsed=sel,
            active_windows=wins,
            raw_agent_states=bag.json_obj(rt / "agent_states.json"),
            raw_checkpoint=bag.json_obj(rt / "workflow" / "checkpoint.json"),
        )
        pulse = _rs.build_inner_experiment_pulse(
            target_dir=tdir,
            outer_ckpt=ckpt,
            inner_items=inner_items,
            inner_timing_ctx=itctx,
            landmarks=_tst.read_reference_landmarks(tdir),
        )
        self._pulse_cache = (sig, pulse)
        return pulse

    def _poll_usage(
        self, raw_st: str | None, pool_changed: bool, st_changed: bool
    ) -> SessionUsageSummary:
        tick = self.usage_poll_tick
        self.usage_poll_tick += 1
        usage = (
            read_fast_initial_session_usage(self.session_directory, items=self.items)
            if tick == 0
            else None
        )
        if usage is None and raw_st == WorkflowState.RUNNING.value:
            usage_file = self.session_directory / "runtime" / "usage.json"
            with suppress(OSError):
                if (
                    usage_file.is_file()
                    and 0.0 <= (time.time() - usage_file.stat().st_mtime) < 30.0
                ):
                    usage = read_fast_initial_session_usage(
                        self.session_directory, items=self.items
                    )
                    if usage is not None:
                        self.live_usage_synced = True
        if usage is None:
            if (
                not self.live_usage_synced
                or pool_changed
                or st_changed
                or (raw_st == WorkflowState.RUNNING.value and tick % 6 == 0)
            ):
                usage = collect_session_usage(self.session_directory, items=self.items)
                self.live_usage_synced = True
            else:
                usage = self.usage_summary
        self.usage_summary = usage
        return usage

    def _poll_effective_budget(
        self,
        session_dir: Path,
        *,
        task_budgets: _tst.TaskBudgets,
        usage_summary: SessionUsageSummary,
        pool_changed: bool,
        state_changed: bool,
    ) -> EffectiveSessionBudgetSnapshot:
        coupled_refresh_bucket = (
            self.usage_poll_tick // 6
            if (self.effective_budget is not None and self.effective_budget.is_coupled)
            else 0
        )
        sig = (
            session_dir,
            task_budgets,
            usage_summary.total,
            round(usage_summary.active_seconds or 0.0),
            coupled_refresh_bucket,
        )
        if (
            self.effective_budget is not None
            and not pool_changed
            and not state_changed
            and sig == self._eff_budget_sig
        ):
            return self.effective_budget
        eff = resolve_effective_session_budget_and_usage(
            session_dir,
            own_usage=usage_summary,
            active_seconds=usage_summary.active_seconds,
        )
        self.effective_budget = eff
        self._eff_budget_sig = sig
        return eff

    def _poll_team(
        self,
        rpaths: tuple[Path, ...],
        states: Mapping[str, object] | None,
        ckpt: Mapping[str, object] | None,
        wf: Mapping[str, object] | None,
        tctx: _nt.SessionPhaseTimingContext,
        lang: UiLanguage,
        sp: _sg.SidecarViewProjection | None,
    ) -> _ts.AgentTeamSnapshot:
        sdir = self.session_directory
        rnames = tuple(p.name for p in rpaths)
        isig = tuple(
            (
                i.exploration_id,
                i.status,
                i.workgroup_name,
                i.explorer_name,
                i.explorer_model,
                i.checker_name,
                i.checker_model,
                i.experimenter_name,
                i.experimenter_model,
            )
            for i in self.items
        )
        rsigs = tuple(
            (str(lt), _sw.file_stat_signature(lt))
            for r in dict.fromkeys((sdir, self.root_session_directory))
            if (lt := _latest_rev(_rt(r) / _tst.TASK_DIR_NAME)) is not None
        )
        comb = (
            _sw.file_stat_signature(self.agent_states_path),
            _sw.file_stat_signature(self.checkpoint_path),
            _ap.session_oauth_state_signature(
                sdir, include_host_profiles=owns_native_harness_storage(sdir)
            ),
            rsigs,
            rnames,
            isig,
            self.session_progress.explorer_slots,
            tuple(sorted(tctx.active_leases_by_node.items())),
            lang,
            sp.team_context_cards if sp else _sg.companion_sidecar_stat_signature(sdir),
        )
        if comb == self.team_state_sig:
            return self.team_snapshot
        cb = (
            _sg.build_own_sidecar_delivery_bundle(sdir, sp)
            if sp
            else _sg.read_companion_sidecar_bundle(sdir, items=self.items, language=lang)
        )
        est, cb = _enrich_oauth_pools(sdir, states, cb, wf)
        fb, disc, caps = self._tx_fallbacks(est, ckpt)
        self.team_state_sig = comb
        self.team_snapshot = _ts.build_agent_team_snapshot(
            est,
            ckpt,
            items=self.items,
            explorer_slots=self.session_progress.explorer_slots,
            watchdog_review_count=len(rpaths),
            report_names=rnames,
            phase_timing_context=tctx,
            fallback_tool_calls=fb,
            discovered_saved_members=disc,
            role_quota_caps=caps,
            companion_bundle=cb,
            context_cards=sp.team_context_cards if sp else (),
        )
        return self.team_snapshot

    def _tx_fallbacks(
        self, states: Mapping[str, object] | None, ckpt: Mapping[str, object] | None
    ) -> tuple[
        dict[tuple[str, str], int], dict[tuple[str, str], tuple[str, str]], dict[str, int | None]
    ]:
        raw_rm = states.get("members") if isinstance(states, Mapping) else None
        rm: list[object] = raw_rm if isinstance(raw_rm, list) else []
        missing, rec = set(), set()
        for e in rm:
            if not isinstance(e, Mapping):
                continue
            wg, ag = str(e.get("workgroup") or "").strip(), str(e.get("agent") or "").strip()
            if not wg or not ag:
                continue
            rec.add((wg, ag))
            tc = e.get("tool_calls")
            if (
                not isinstance(tc, int)
                or isinstance(tc, bool)
                or (self.last_raw_state != WorkflowState.RUNNING.value and tc == 0)
            ):
                missing.add((wg, ag))
        disc: dict[tuple[str, str], tuple[str, str]] = {}
        legacy = (
            isinstance(ckpt, Mapping)
            and ckpt.get("workgroup_members") is None
            and "explorer_pool_slots" not in ckpt
            and "experimenter_pool_agents" not in ckpt
        )
        done = (self.last_raw_state or "").strip().lower() in COMPLETED_WORKFLOW_TOKENS
        if raw_rm is None or (legacy and not done):
            for wg, ag in discover_saved_members(self.session_directory):
                disc[wg, ag] = (infer_member_role_name(wg, ag), "retired" if done else "paused")
                if (wg, ag) not in rec:
                    missing.add((wg, ag))
        elif missing or self.last_raw_state != WorkflowState.RUNNING.value:
            missing.update(
                p for p in discover_saved_members(self.session_directory) if p not in rec
            )
        return (
            {p: count_member_tool_calls(self.session_directory, p[0], p[1]) for p in missing},
            disc,
            read_saved_role_quota_caps(self.session_directory),
        )

    def _read_task_meta(self, bag: _TickBag) -> tuple[str, _tst.TaskBudgets]:
        if (lrev := _latest_rev(self.task_dir)) is not None:
            sig = _sw.file_stat_signature(lrev)
            if sig and (lrev, *sig) == self.task_goal_sig:
                return (self.task_goal, self.task_budgets)
            if (pay := bag.json_obj(lrev)) is None:
                return (self.task_goal, self.task_budgets)
            self.task_goal, self.task_budgets = (
                str(pay.get("goal") or "").strip(),
                _tst.parse_task_budgets(pay),
            )
            if sig:
                self.task_goal_sig = (lrev, *sig)
            return (self.task_goal, self.task_budgets)
        sig = _sw.file_stat_signature(self.task_report_path)
        if sig is None:
            self.task_goal_sig, self.task_goal, self.task_budgets = None, "", _tst.TaskBudgets()
            return ("", _tst.TaskBudgets())
        if (self.task_report_path, *sig) == self.task_goal_sig:
            return (self.task_goal, self.task_budgets)
        try:
            text = self.task_report_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return (self.task_goal, self.task_budgets)
        self.task_goal_sig, self.task_goal, self.task_budgets = (
            (self.task_report_path, *sig),
            _goal_from_md(text),
            _tst.TaskBudgets(),
        )
        return (self.task_goal, self.task_budgets)


def _read_client_signals_snapshot(root_session_directory: Path) -> ClientSignalsSnapshot:
    rt = _rt(root_session_directory)

    def _flag(name: str) -> bool:
        with suppress(OSError, UnicodeError):
            return (rt / name).is_file() and (rt / name).read_text(
                "utf-8", errors="ignore"
            ).strip() == "1"
        return False

    aspect = 0.5
    with suppress(OSError, UnicodeError, ValueError):
        if (cp := rt / ".client-cell-size").is_file() and len(
            ps := cp.read_text("utf-8", errors="ignore").strip().split()
        ) >= 2:
            w, h = float(ps[0]), float(ps[1])
            if w > 0.0 and h > 0.0:
                aspect = max(0.25, min(1.0, w / h))
    return ClientSignalsSnapshot(
        read_client_light_signal(root_session_directory),
        _flag(".client-kitty"),
        _flag(".client-ssh"),
        aspect,
    )


def load_off_view_budget_context(
    target_dir: Path, *, language: UiLanguage, auto_resume_enabled: bool
) -> OffViewBudgetContext:
    eff = resolve_effective_session_budget_and_usage(target_dir)
    usage = eff.combined_usage if eff.is_coupled else eff.own_usage
    wf = WorkflowRunner.read_workflow_session(target_dir) or {}
    rst = str(wf.get("state") or "")
    wf_st = WorkflowState(rst) if rst in _VALID_STATES else None
    sig = _sw.file_stat_signature(
        WorkflowRunner.runtime_directory(target_dir) / WorkflowConfig.SESSION_RECORD_NAME
    )
    pdiag = _pr.diagnose_session_pause(
        target_dir,
        state_value=wf_st.value if wf_st else None,
        stop_reason=cast("str | None", wf.get("stop_reason")),
        task_stop=Task(target_dir, auto_start_clock=False).recorded_stop,
        workflow_signature=sig,
        language=language,
        auto_resume_enabled=auto_resume_enabled,
        ssh_disconnect_error=_ssh_err(target_dir),
    )
    return OffViewBudgetContext(usage, wf_st, pdiag)


def _latest_rev(task_dir: Path) -> Path | None:
    if not task_dir.is_dir():
        return None
    n, latest = 1, None
    while (c := task_dir / f"revision_{n}.json").is_file():
        latest, n = c, n + 1
    return latest


def _parse_wf(
    wf: Mapping[str, object] | None, fb_charts: bool
) -> tuple[str, bool, WorkflowState | None, bool, str | None]:
    if wf is None:
        return ("", fb_charts, None, False, None)
    wfn, rch, rst = (
        str(wf.get("workflow_name") or ""),
        wf.get("supports_progress_charts"),
        str(wf.get("state", WorkflowState.UNKNOWN)),
    )
    sup = (
        rch
        if isinstance(rch, bool)
        else bool(wfn and not wfn.startswith("sidecar-") and wfn != "forersi-maintain")
    )
    st = WorkflowState(rst) if rst in _VALID_STATES else WorkflowState.UNKNOWN
    return (
        wfn,
        sup,
        st,
        bool(wf.get("standby_live")),
        str(wf["stop_reason"]) if wf.get("stop_reason") else None,
    )


def _stopping_mode(
    wf: Mapping[str, object] | None, r_st: WorkflowState | None, rdir: Path
) -> Literal["pause", "finish"] | None:
    if r_st != WorkflowState.RUNNING:
        return None
    if wf and wf.get("stopping_mode") in ("pause", "finish"):
        return cast("Literal['pause', 'finish']", wf["stopping_mode"])
    if (sf := WorkflowRunner.stop_request_path(rdir)).is_file():
        with suppress(OSError):
            return (
                "finish"
                if sf.read_text("utf-8", errors="replace").strip().lower() == "finish"
                else "pause"
            )
        return "pause"
    return None


def _watchdog_dir(sdir: Path, ckpt: Mapping[str, object] | None = None, wf_name: str = "") -> Path:
    res = sdir.resolve()
    if (res / "watchdog" / "published.json").is_file():
        return res
    tok = wf_name.strip().lower()
    if not (
        tok.startswith("sidecar-watchdog")
        or (not tok and res.name.lower().startswith("sidecar-watchdog"))
    ):
        return res
    if (
        ckpt
        and isinstance(rt := ckpt.get("target_session") or ckpt.get("target_session_dir"), str)
        and rt.strip()
        and ((tp := Path(rt.strip()).expanduser()) / "watchdog" / "published.json").is_file()
    ):
        return tp.resolve()
    if (
        res.parent.name == "subworkflows"
        and (res.parent.parent / "watchdog" / "published.json").is_file()
    ):
        return res.parent.parent
    return res


def _ssh_err(sdir: Path) -> str | None:
    if not (mk := WorkflowRunner.runtime_directory(sdir) / ".client-ssh-error").is_file():
        return None
    with suppress(OSError):
        return mk.read_text("utf-8", errors="replace").strip() or None
    return None


def _enrich_oauth_pools(
    session_dir: Path,
    raw_states: Mapping[str, object] | None,
    companion_bundle: _sg.CompanionSidecarBundle,
    workflow_record: Mapping[str, object] | None,
) -> tuple[dict[str, object] | None, _sg.CompanionSidecarBundle]:
    """Attach live or recorded OAuth pool summaries and per-seat account bindings onto team states."""
    owns_storage = owns_native_harness_storage(session_dir)
    if raw_states is None and not companion_bundle.raw_members and not owns_storage:
        return (None, companion_bundle)
    merged: dict[str, object] = dict(raw_states) if isinstance(raw_states, Mapping) else {}
    raw_members = merged.get("members")
    member_list = (
        [dict(m) for m in raw_members if isinstance(m, Mapping)]
        if isinstance(raw_members, list)
        else []
    )
    companion_pairs = [(name, dict(raw_m)) for name, raw_m in companion_bundle.raw_members]
    all_members = [*member_list, *(raw_m for _, raw_m in companion_pairs)]
    if member_list:
        merged["members"] = member_list

    existing_pools = merged.get("oauth_pools")
    pools: dict[str, dict[str, object]] = (
        {
            str(k): dict(v)
            for k, v in existing_pools.items()
            if isinstance(k, str) and isinstance(v, Mapping)
        }
        if isinstance(existing_pools, Mapping)
        else (
            {
                str(e["harness"]): dict(e)
                for e in existing_pools
                if isinstance(e, Mapping) and isinstance(e.get("harness"), str)
            }
            if isinstance(existing_pools, list)
            else {}
        )
    )
    wf_map = workflow_record or {}
    default_harness = _tst.normalize_budget_harness_key(str(wf_map.get("harness") or "antigravity"))
    session_inactive = str(wf_map.get("state") or "").strip().lower() in (
        "stopped",
        "completed",
        "failed",
    )

    def _member_harness(member: Mapping[str, object]) -> str:
        raw_harness = str(member.get("harness") or "").strip()
        return _tst.normalize_budget_harness_key(raw_harness) if raw_harness else default_harness

    if not owns_storage:
        for harness, pool_entry in pools.items():
            raw_enabled = pool_entry.get("enabled_profiles")
            enabled_list = raw_enabled if isinstance(raw_enabled, list) else []
            label_by_id = {
                str(e["profile_id"]).strip(): str(e.get("label") or e["profile_id"]).strip()
                for e in enabled_list
                if isinstance(e, Mapping) and e.get("profile_id")
            }
            raw_bindings = pool_entry.get("seat_bindings")
            seat_bindings = (
                {str(k).strip().lower(): str(v).strip() for k, v in raw_bindings.items() if k and v}
                if isinstance(raw_bindings, Mapping)
                else {}
            )
            for member in all_members:
                workgroup = str(member.get("workgroup") or "").strip()
                agent = str(member.get("agent") or "").strip()
                if _member_harness(member) != harness or not workgroup or not agent:
                    continue
                profile_id = str(member.get("account_profile") or "").strip()
                if not profile_id:
                    _, _, _, base_full_seat = _ap.normalize_member_base_seat(workgroup, agent)
                    if bound := seat_bindings.get(
                        f"{workgroup}/{agent}".lower()
                    ) or seat_bindings.get(base_full_seat):
                        member["account_profile"] = bound
                        member["account_label"] = label_by_id.get(bound, bound)
                elif (
                    not str(member.get("account_label") or "").strip() and profile_id in label_by_id
                ):
                    member["account_label"] = label_by_id[profile_id]
    else:
        for harness in sorted(_ap.ISOLATED_PROFILE_HARNESSES):
            if _ap.describe_session_auth(harness, session_dir).mode == "api_key":
                pools.pop(harness, None)
                continue
            pool = _ap.describe_session_oauth_pool(harness, session_dir)
            if (
                len(pool.enabled_profiles) < 2
                and not pool.restrict_profiles
                and not pool.seat_leases
                and not pool.assignments
            ):
                continue
            saved_by_id = {p.profile_id: p for p in _ap.list_account_profiles(harness)}
            enabled_by_id = {p.profile_id: p for p in pool.enabled_profiles}
            enabled_by_fp = {
                p.fingerprint: p.profile_id for p in pool.enabled_profiles if p.fingerprint
            }
            health = _ap.summarize_session_oauth_pool_health(
                harness, session_dir, members=all_members
            )
            prior_bindings = pools.get(harness, {}).get("seat_bindings")
            seat_bindings = (
                {
                    str(k).strip().lower(): str(v).strip()
                    for k, v in prior_bindings.items()
                    if k and v
                }
                if isinstance(prior_bindings, Mapping)
                else {}
            )
            for seat_key, lease in pool.seat_leases.items():
                if resolved_pid := (
                    enabled_by_fp.get(lease.fingerprint, lease.profile_id)
                    if lease.fingerprint
                    else lease.profile_id
                ):
                    seat_bindings[seat_key] = resolved_pid
            for member in all_members:
                workgroup = str(member.get("workgroup") or "").strip()
                agent = str(member.get("agent") or "").strip()
                if _member_harness(member) != harness or not workgroup or not agent:
                    continue
                _, _, _, base_full_seat = _ap.normalize_member_base_seat(workgroup, agent)
                exact_key = f"{workgroup}/{agent}".lower()
                member_state = str(member.get("state") or "ready").strip().lower()
                profile_id = str(member.get("account_profile") or "").strip()
                model_name = str(member["model"]).strip() if member.get("model") else None
                if member_state in TERMINAL_PANE_STATES:
                    if profile_id and not profile_id.startswith("api_key:"):
                        seat_bindings.setdefault(exact_key, profile_id)
                        seat_bindings.setdefault(base_full_seat, profile_id)
                        if (
                            not str(member.get("account_label") or "").strip()
                            and (profile_obj := saved_by_id.get(profile_id))
                            and profile_obj.label
                        ):
                            member["account_label"] = profile_obj.label
                    elif not profile_id and (
                        fallback_pid := seat_bindings.get(exact_key)
                        or seat_bindings.get(base_full_seat)
                    ):
                        profile_obj = saved_by_id.get(fallback_pid)
                        member["account_profile"] = fallback_pid
                        member["account_label"] = (
                            profile_obj.label
                            if (profile_obj and profile_obj.label)
                            else fallback_pid
                        )
                    continue
                active_ids = (
                    tuple(
                        str(x).strip()
                        for x in member["item_ids"]
                        if x is not None and str(x).strip()
                    )
                    if isinstance(member.get("item_ids"), list)
                    else ()
                )
                mid_conv = _ap.is_member_mid_conversation(
                    member_state=member_state,
                    active_item_ids=active_ids,
                    has_saved_conversation=bool(
                        member.get("native_session_id") or member.get("transcript_path")
                    ),
                    inactive_all=session_inactive,
                )
                keep_current = bool(
                    mid_conv
                    and profile_id
                    and not profile_id.startswith("api_key:")
                    and (
                        (not session_inactive and member_state in ("running", "queued"))
                        or (
                            profile_id in enabled_by_id
                            and is_profile_quota_healthy(
                                harness, enabled_by_id[profile_id], model=model_name
                            )
                        )
                    )
                )
                resolved_pid = (
                    None
                    if keep_current
                    else _ap.resolve_member_session_oauth_profile_id(
                        harness, session_dir, workgroup, agent, default_model=model_name
                    )
                )
                effective_pid = (
                    profile_id
                    if keep_current
                    else (
                        resolved_pid
                        if (resolved_pid and resolved_pid != _ap.SIGNED_OUT_PROFILE_ID)
                        else profile_id
                    )
                )
                if effective_pid and not effective_pid.startswith("api_key:"):
                    profile_obj = enabled_by_id.get(effective_pid) or saved_by_id.get(effective_pid)
                    member["account_profile"] = effective_pid
                    member["account_label"] = (
                        profile_obj.label if (profile_obj and profile_obj.label) else effective_pid
                    )
                    seat_bindings[exact_key] = seat_bindings[base_full_seat] = effective_pid
            pools[harness] = {
                "restrict_profiles": pool.restrict_profiles,
                "enabled_count": health.enabled_count,
                "total_saved_count": health.total_saved_count,
                "healthy_count": health.healthy_count,
                "cooling_count": health.cooling_count,
                "earliest_reset_eta": health.earliest_reset_eta,
                "family_pools": [
                    {
                        "family": fam.family,
                        "enabled_count": fam.enabled_count,
                        "healthy_count": fam.healthy_count,
                        "cooling_count": fam.cooling_count,
                        "earliest_reset_eta": fam.earliest_reset_eta,
                    }
                    for fam in health.family_pools
                ],
                "enabled_profiles": [
                    {"profile_id": p.profile_id, "label": p.label} for p in pool.enabled_profiles
                ],
                "assignments": dict(pool.assignments),
                "seat_bindings": seat_bindings,
            }
    if pools:
        merged["oauth_pools"] = pools
    return (
        merged or (dict(raw_states) if raw_states is not None else None),
        replace(companion_bundle, raw_members=tuple(companion_pairs))
        if companion_pairs
        else companion_bundle,
    )


def _due_child_resumes(
    rdir: Path,
    inners: Sequence[_sw.InnerSessionSummary],
    rstop: _tst.TaskStop | None,
    rst: WorkflowState | None,
    rdiag: PauseDiagnostic | None,
    rsmode: Literal["pause", "finish"] | None,
    rauto: bool,
) -> tuple[tuple[str, Path, tuple[int, int]], ...]:
    allows = rstop is None and (
        rst == WorkflowState.RUNNING
        or (rst == WorkflowState.STOPPED and rdiag is not None and rdiag.kind == "quota")
    )
    if rsmode is not None or not inners or not allows:
        return ()
    sub_r = (rdir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    due = []
    for ch in inners:
        if not ch.actionable or ch.live or ch.state != WorkflowState.STOPPED.value:
            continue
        cd = ch.directory.resolve()
        if cd.parent != sub_r and (
            sig := quota_auto_resume_due_signature(cd, fallback_enabled=rauto and ch.managed)
        ):
            due.append((ch.name, cd.parent, sig))
    return tuple(due)


def _ref_creator_model(sdir: Path, reused_from: str) -> str:
    out_r, cur, vis = sdir.parent, reused_from, set()
    for _ in range(4):
        if cur in vis:
            break
        vis.add(cur)
        rs, sep, rid = cur.rpartition(" #")
        if not sep or not rs.strip() or not rid.strip():
            break
        rd = out_r / rs.strip()
        if not rd.is_dir():
            with suppress(OSError):
                rd = resolve_session_storage(rs.strip(), out_r) / rs.strip()
        if not rd.is_dir():
            break
        src: ExplorationItem | None = None
        with suppress(OSError, sqlite3.Error, ValueError):
            src = ExplorationPool(rd, read_only=True).get(rid.strip())
        if src is None:
            break
        if src.explorer_model:
            return clean_model_label(src.explorer_model)
        if src.reused_from:
            cur = src.reused_from
            continue
        return (
            _saved_agent_model(rd, src.workgroup_name, src.explorer_name)
            if src.explorer_name
            else ""
        )
    return ""


def _saved_agent_model(sdir: Path, wg: str | None, ag: str) -> str:
    wh, bare = split_member_reference(ag)
    cands, ewg = {bare, ag.strip()} - {""}, wg or wh or None
    for fname in ("agent_states.json", "usage.json"):
        with suppress(OSError, ValueError):
            data = json.loads((sdir / "runtime" / fname).read_text("utf-8"))
            for e in data.get("members", ()):
                if (
                    not isinstance(e, dict)
                    or e.get("agent") not in cands
                    or (ewg and e.get("workgroup") != ewg)
                ):
                    continue
                if raw := str(e.get("model") or "").strip():
                    return clean_model_label(raw)
                if isinstance(bm := e.get("by_model"), dict) and bm:
                    best = max(
                        bm.items(),
                        key=lambda kv: (
                            int(kv[1].get("total_tokens", 0)) if isinstance(kv[1], dict) else 0
                        ),
                    )[0]
                    if best:
                        return clean_model_label(str(best))
                if isinstance(ms := e.get("models"), list) and ms and ms[0]:
                    return clean_model_label(str(ms[0]))
    return ""


def _goal_from_md(text: str) -> str:
    in_g, buf = False, []
    for ln in text.splitlines():
        st = ln.strip()
        if st in ("## Goal", "## 优化目标"):
            in_g = True
        elif in_g:
            if st.startswith("## "):
                break
            buf.append(ln)
    return "\n".join(buf).strip()
