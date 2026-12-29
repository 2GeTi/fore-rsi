# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only background session snapshot polling and incremental mtime/SQLite caches for `WorkProgressApp`."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    describe_session_auth,
    list_account_profiles,
    normalize_member_base_seat,
)
from forersi.agent_runtimes.base_runtime import TERMINAL_PANE_STATES
from forersi.agent_runtimes.quota_monitor import is_profile_quota_healthy
from forersi.agent_runtimes.session_profiles import (
    describe_session_oauth_pool,
    is_member_mid_conversation,
    resolve_member_session_oauth_profile_id,
    session_oauth_state_signature,
    summarize_session_oauth_pool_health,
)
from forersi.agent_runtimes.usage.store import split_member_reference
from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    collect_session_usage,
    read_fast_initial_session_usage,
)
from forersi.config import UiLanguage, WorkflowConfig
from forersi.reporting import (
    ComparisonKey,
    MeasuredBaseline,
    Observation,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from forersi.sessions.location import owns_native_harness_storage
from forersi.sessions.manager import resolve_session_storage
from forersi.sessions.remote_mirror import format_ssh_sync_warning_entry
from forersi.ui.tui.work_progress.graphs.sidecar_graphs import (
    CompanionSidecarBundle,
    SidecarGraphPollCache,
    SidecarViewProjection,
    build_own_sidecar_delivery_bundle,
    companion_sidecar_stat_signature,
    read_companion_sidecar_bundle,
    resolve_viewer_knowledge_directory,
)
from forersi.ui.tui.work_progress.i18n import PauseDiagnostic, clean_model_label
from forersi.ui.tui.work_progress.runtime import (
    installed_ui_package_mtime_ns,
    progress_runtime_stamp_path,
)
from forersi.ui.tui.work_progress.session.node_projection import (
    NodeStatusProjection,
    build_node_status_projection,
)
from forersi.ui.tui.work_progress.session.node_timing import (
    PhaseTimingPollCache,
    SessionPhaseTimingContext,
)
from forersi.ui.tui.work_progress.session.pause_recovery import (
    PauseAlertResolution,
    diagnose_session_pause,
    resolve_pause_alert_targets,
)
from forersi.ui.tui.work_progress.session.resource_status import (
    InnerExperimentPulse,
    ResourceTelemetrySnapshot,
    read_inner_experiment_pulse,
    read_resource_telemetry,
)
from forersi.ui.tui.work_progress.session.subworkflows import (
    ChildSessionStatsCache,
    InnerSessionSummary,
    NodeInnerSession,
    file_stat_signature,
    read_json_object,
    resolve_node_inner_sessions,
    summarize_inner_sessions,
)
from forersi.ui.tui.work_progress.session.team_snapshot import (
    AgentTeamSnapshot,
    build_agent_team_snapshot,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    PoolChangeMonitor,
    SessionProgress,
)
from forersi.workflow_runtimes.exploration_pool.task import Task
from forersi.workflow_runtimes.exploration_pool.task_state import (
    TASK_DIR_NAME,
    TaskBudgets,
    TaskStop,
    normalize_budget_harness_key,
    parse_task_budgets,
    read_task_stop,
)
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    effective_quota_auto_resume_enabled,
    quota_auto_resume_due_signature,
)
from forersi.workflow_runtimes.knowledge.shared_docs import SharedDocEntry, SharedDocs
from forersi.workflow_runtimes.knowledge.store import (
    KnowledgeEntry,
    KnowledgeStore,
    discover_effective_session_knowledge_roots,
)
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.runtime.subworkflows import (
    discover_session_subworkflows,
)
from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
    "SessionPollCache",
    "SessionViewSnapshot",
    "load_off_view_budget_context",
]


@dataclass(frozen=True, slots=True)
class SessionViewSnapshot:
    """Immutable read-only projection of a viewed session and its enclosing root session."""

    pool_changed: bool
    pool_revision: int
    items: tuple[ExplorationItem, ...]
    session_progress: SessionProgress
    baselines: dict[ComparisonKey, MeasuredBaseline]
    comparable_groups: dict[ComparisonKey, list[Observation]]
    report_paths: tuple[Path, ...]
    task_goal: str
    task_budgets: TaskBudgets
    task_stop: TaskStop | None
    workflow_name: str
    supports_progress_charts: bool
    workflow_state: WorkflowState | None
    standby_live: bool
    stop_reason: str | None
    pause_at_cost_usd: float | None
    pause_effective_spent_usd: float | None
    workflow_signature: tuple[int, int] | None
    has_task_report: bool
    usage_summary: SessionUsageSummary
    knowledge_entries: tuple[KnowledgeEntry, ...]
    shared_entries: tuple[SharedDocEntry, ...]
    team_snapshot: AgentTeamSnapshot
    node_projection: NodeStatusProjection
    phase_timing_context: SessionPhaseTimingContext
    node_inner_sessions: dict[str, tuple[NodeInnerSession, ...]]
    root_inner_sessions: tuple[InnerSessionSummary, ...]
    root_workflow_state: WorkflowState | None
    root_standby_live: bool
    root_stop_reason: str | None
    root_task_stop: TaskStop | None
    root_workflow_signature: tuple[int, int] | None
    root_stopping_mode: Literal["pause", "finish"] | None
    ssh_disconnect_error: str | None
    root_ssh_disconnect_error: str | None
    resource_telemetry: ResourceTelemetrySnapshot
    inner_experiment_pulse: InnerExperimentPulse | None
    reference_models: dict[str, str]
    viewed_auto_resume: bool
    root_auto_resume: bool
    pause_diagnostic: PauseDiagnostic | None
    root_pause_diagnostic: PauseDiagnostic | None
    pause_alerts: PauseAlertResolution
    due_child_auto_resumes: tuple[tuple[str, Path, tuple[int, int]], ...]
    archive_stamp_sig: tuple[int, int] | None
    ui_package_mtime_ns: int
    sidecar_projection: SidecarViewProjection | None = None
    report_timestamps: Mapping[Path, str] = field(default_factory=dict)
    item_record_paths: Mapping[str, tuple[Path, Path]] = field(default_factory=dict)
    ssh_sync_warnings: tuple[tuple[str, str, str], ...] = ()

    def data_signature(self) -> tuple[object, ...]:
        """Return the structural tuple controlling full `WorkProgressApp.redraw()` passes."""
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
            self.pause_at_cost_usd,
            round(self.pause_effective_spent_usd, 2)
            if self.pause_effective_spent_usd is not None
            else None,
            self.report_paths,
            self.has_task_report,
            self.usage_summary.total,
            self.usage_summary.experiment_seconds,
            self.usage_summary.experiment_unit_seconds,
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
            self.sidecar_projection.graph_signature()
            if self.sidecar_projection is not None
            else None,
        )


@dataclass(frozen=True, slots=True)
class _OffViewBudgetContext:
    """Read-only usage and pause state loaded off-thread for an unviewed `BudgetHarnessModal` target."""

    usage_summary: SessionUsageSummary
    workflow_state: WorkflowState | None
    pause_diag: PauseDiagnostic | None


class SessionPollCache:
    """Single-worker incremental disk/SQLite poll cache producing immutable `SessionViewSnapshot`s.

    Isolates all synchronous SQLite queries, JSON parsing, usage aggregation, and directory scans
    inside `asyncio.to_thread` so the Textual UI event loop never blocks or races on shared fields.
    """

    def __init__(self, session_directory: Path) -> None:
        """Bind read-only session stores to `session_directory`."""
        resolved = session_directory.resolve()
        self.root_session_directory = resolved
        self.session_directory = resolved
        self.inner_stats_cache: ChildSessionStatsCache = {}
        self.sidecar_graph_cache = SidecarGraphPollCache()
        self._report_stamp_cache: dict[Path, tuple[tuple[int, int], str]] = {}
        self.reload_poll_tick = 0
        self.pool_revision = 0
        self.cached_ui_package_mtime_ns = installed_ui_package_mtime_ns()
        self.bind_session_stores(resolved)

    @property
    def closed(self) -> bool:
        """Return `True` once the active `PoolChangeMonitor` has been closed."""
        return self.pool_monitor.closed

    def bind_session_stores(self, target_dir: Path) -> None:
        """Initialize read-only stores and per-session incremental caches for `target_dir`."""
        self.session_directory = target_dir.resolve()
        self.task_report_path = self.session_directory / "report.md"
        self.task_dir = self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
        self.checkpoint_path = (
            self.session_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / "workflow"
            / "checkpoint.json"
        )
        self.agent_states_path = (
            self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
        )
        self.pool = ExplorationPool(self.session_directory, read_only=True)
        self.pool_monitor: PoolChangeMonitor = self.pool.open_change_monitor()
        self.watchdog_reports = WatchdogReports(
            _resolve_watchdog_reports_directory(self.session_directory)
        )
        self.knowledge_store = KnowledgeStore(
            self.session_directory,
            directory=resolve_viewer_knowledge_directory(
                self.session_directory,
                root_session_directory=self.root_session_directory,
            ),
            package_roots=discover_effective_session_knowledge_roots(self.session_directory),
        )
        self.shared_docs = SharedDocs(self.session_directory)
        self.items: list[ExplorationItem] = []
        self.item_record_paths: dict[str, tuple[Path, Path]] = {}
        self.session_progress = SessionProgress()
        self.baselines: dict[ComparisonKey, MeasuredBaseline] = {}
        self.comparable_groups: dict[ComparisonKey, list[Observation]] = {}
        self.last_raw_state: str | None = "__uninitialized__"
        self.task_goal = ""
        self.task_budgets = TaskBudgets()
        self.task_goal_sig: tuple[Path, int, int] | None = None
        self.team_state_sig: object = None
        self.team_snapshot = AgentTeamSnapshot()
        self.phase_timing_cache = PhaseTimingPollCache(self.session_directory)
        self.usage_poll_tick = 0
        self.live_usage_synced = False
        self.usage_summary = SessionUsageSummary()
        self.cached_pause_effective_spent_usd: float | None = None
        self.cached_pause_effective_sig: object = None
        self.reference_models: dict[str, str] = {}
        self.sidecar_graph_cache.clear()

    def rebind(self, target_dir: Path) -> None:
        """Close the previous SQLite change monitor and re-point stores to `target_dir`."""
        self.close()
        self.bind_session_stores(target_dir)

    def close(self) -> None:
        """Close `self.pool_monitor` thread-safely once any in-flight `poll()` completes."""
        self.pool_monitor.close()

    def invalidate_task_metadata(self) -> None:
        """Force the next `poll()` to re-read `revision_<N>.json` task budgets and goal."""
        self.task_goal_sig = None

    def poll(
        self,
        *,
        is_root_view: bool,
        language: UiLanguage,
        entry_archive_path: Path | None,
    ) -> SessionViewSnapshot:
        """Read incremental session updates on a worker thread and return an immutable snapshot."""
        workflow = WorkflowRunner.read_workflow_session(self.session_directory)
        raw_state = None if workflow is None else str(workflow.get("state", WorkflowState.UNKNOWN))
        state_changed = raw_state != self.last_raw_state
        self.last_raw_state = raw_state

        pool_changed = self.pool_monitor.poll()
        if pool_changed or state_changed:
            try:
                next_items, next_progress = self.pool.read_progress()
            except (OSError, sqlite3.Error, ValueError):
                # Transient WAL/checkpoint read failure: retain last good snapshot and retry next tick.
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
                self.items = next_items
                self.session_progress = next_progress
                pool_root = self.pool.directory.resolve()
                self.item_record_paths = {
                    it.exploration_id: (
                        self.pool.exploration_record_path(it.exploration_id, name=it.name),
                        pool_root,
                    )
                    for it in self.items
                    if it.exploration_id is not None
                }
                baseline_index, groups = group_measurements(self.items)
                self.comparable_groups = comparable_groups(self.items, groups)
                self.baselines = {
                    key: baseline
                    for key, observations in groups.items()
                    if (baseline := comparison_baseline(observations, baseline_index)) is not None
                }
                for item in self.items:
                    if (
                        item.reused_from
                        and not item.explorer_model
                        and item.reused_from not in self.reference_models
                    ):
                        self.reference_models[item.reused_from] = _resolve_reference_creator_model(
                            self.session_directory,
                            item.reused_from,
                        )

        raw_ckpt = read_json_object(self.checkpoint_path)
        raw_wf_name = (
            str(workflow.get("workflow_name") or "").strip()
            if isinstance(workflow, Mapping)
            else ""
        )
        resolved_watchdog_dir = _resolve_watchdog_reports_directory(
            self.session_directory,
            raw_ckpt,
            workflow_name=raw_wf_name,
        )
        if resolved_watchdog_dir / "watchdog" != self.watchdog_reports.directory:
            self.watchdog_reports = WatchdogReports(resolved_watchdog_dir)
        report_paths = tuple(self.watchdog_reports.list())
        report_timestamps: dict[Path, str] = {}
        for r_path in report_paths:
            r_sig = file_stat_signature(r_path)
            if r_sig is None:
                continue
            cached_stamp = self._report_stamp_cache.get(r_path)
            if cached_stamp is not None and cached_stamp[0] == r_sig:
                report_timestamps[r_path] = cached_stamp[1]
            else:
                formatted_ts = datetime.fromtimestamp(r_sig[0] / 1_000_000_000).strftime(
                    "%m-%d %H:%M"
                )
                self._report_stamp_cache[r_path] = (r_sig, formatted_ts)
                report_timestamps[r_path] = formatted_ts
        task_goal, task_budgets = self.read_task_metadata()
        task_stop = read_task_stop(self.session_directory)
        has_task_report = self.task_report_path.is_file()
        resolved_kb_dir = resolve_viewer_knowledge_directory(
            self.session_directory,
            raw_ckpt,
            root_session_directory=self.root_session_directory,
        )
        if resolved_kb_dir != self.knowledge_store.directory:
            self.knowledge_store = KnowledgeStore(
                self.session_directory,
                directory=resolved_kb_dir,
            )
        self.knowledge_store.package_roots = discover_effective_session_knowledge_roots(
            self.session_directory
        )
        knowledge_entries = tuple(self.knowledge_store.list_all())
        shared_entries = tuple(self.shared_docs.list_entries())
        phase_timing_context = self.phase_timing_cache.poll(raw_checkpoint=raw_ckpt)
        workflow_name, supports_charts, workflow_state, standby_live, stop_reason = (
            _parse_workflow_record(
                workflow,
                fallback_charts=bool(self.items and not report_paths),
            )
        )
        from forersi.workflow_runtimes.runtime.workflow_runner import read_operator_pause_state

        pause_at_cost_usd = read_operator_pause_state(self.session_directory).pause_at_cost_usd
        sidecar_projection = self.sidecar_graph_cache.poll(
            session_directory=self.session_directory,
            root_session_directory=self.root_session_directory,
            workflow_name=workflow_name,
            raw_ckpt=raw_ckpt,
            knowledge_entries=knowledge_entries,
            report_paths=report_paths,
            language=language,
        )
        effective_record_paths: dict[str, tuple[Path, Path]] = (
            dict(sidecar_projection.target_record_paths)
            if sidecar_projection is not None and sidecar_projection.target_record_paths
            else {}
        )
        effective_record_paths.update(self.item_record_paths)
        discovered_subs = discover_session_subworkflows(self.session_directory)
        team_snapshot = self.read_team_snapshot(
            report_paths,
            raw_ckpt=raw_ckpt,
            phase_timing_context=phase_timing_context,
            language=language,
            sidecar_projection=sidecar_projection,
        )
        node_inner_sessions = resolve_node_inner_sessions(
            self.session_directory,
            self.items,
            raw_ckpt,
            stats_cache=self.inner_stats_cache,
            discovered_subworkflows=discovered_subs,
        )
        workflow_signature = file_stat_signature(
            WorkflowRunner.runtime_directory(self.session_directory)
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        if is_root_view:
            root_workflow = workflow
            root_task_stop = task_stop
            root_workflow_signature = workflow_signature
            root_inner_sessions = summarize_inner_sessions(
                self.session_directory,
                self.items,
                raw_ckpt,
                node_inner_sessions,
                stats_cache=self.inner_stats_cache,
                discovered_subworkflows=discovered_subs,
            )
            inner_experiment_pulse = read_inner_experiment_pulse(self.session_directory)
        else:
            root_workflow = WorkflowRunner.read_workflow_session(self.root_session_directory)
            root_task_stop = read_task_stop(self.root_session_directory)
            root_workflow_signature = file_stat_signature(
                WorkflowRunner.runtime_directory(self.root_session_directory)
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            root_ckpt = read_json_object(
                self.root_session_directory
                / WorkflowConfig.RUNTIME_DIR_NAME
                / "workflow"
                / "checkpoint.json"
            )
            root_items: list[ExplorationItem] = []
            if (self.root_session_directory / "explorations" / "lineage.sqlite3").is_file():
                try:
                    root_items = ExplorationPool(self.root_session_directory, read_only=True).list()
                except (OSError, sqlite3.Error, ValueError):
                    root_items = []
            root_subs = discover_session_subworkflows(self.root_session_directory)
            root_node_sessions = resolve_node_inner_sessions(
                self.root_session_directory,
                root_items,
                root_ckpt,
                stats_cache=self.inner_stats_cache,
                discovered_subworkflows=root_subs,
            )
            root_inner_sessions = summarize_inner_sessions(
                self.root_session_directory,
                root_items,
                root_ckpt,
                root_node_sessions,
                stats_cache=self.inner_stats_cache,
                discovered_subworkflows=root_subs,
            )
            inner_experiment_pulse = None

        usage = self.poll_usage_summary(
            raw_state=raw_state,
            pool_changed=pool_changed,
            state_changed=state_changed,
        )
        pause_effective_spent_usd: float | None = None
        if pause_at_cost_usd is None:
            self.cached_pause_effective_spent_usd = None
            self.cached_pause_effective_sig = None
        else:
            from forersi.workflow_runtimes.monitoring.budget_pacing import (
                PARENT_OUTER_SESSION_FILENAME,
                resolve_effective_session_budget_and_usage,
            )

            managed_children = tuple(child for child in root_inner_sessions if child.managed)
            has_parent_pointer = (
                self.session_directory
                / WorkflowConfig.RUNTIME_DIR_NAME
                / PARENT_OUTER_SESSION_FILENAME
            ).is_file()
            is_potentially_coupled = (
                bool(managed_children)
                or has_parent_pointer
                or not is_root_view
                or workflow_name == "rsi-default"
            )
            if not is_potentially_coupled:
                pause_effective_spent_usd = usage.total.cost_usd
                self.cached_pause_effective_spent_usd = pause_effective_spent_usd
                self.cached_pause_effective_sig = None
            else:
                child_usage_sigs = tuple(
                    (
                        child.directory,
                        file_stat_signature(
                            child.directory / WorkflowConfig.RUNTIME_DIR_NAME / "usage.json"
                        ),
                        child.state,
                    )
                    for child in managed_children
                )
                root_usage_sig = (
                    None
                    if is_root_view
                    else file_stat_signature(
                        self.root_session_directory
                        / WorkflowConfig.RUNTIME_DIR_NAME
                        / "usage.json"
                    )
                )
                spend_sig: object = (
                    round(usage.total.cost_usd, 6),
                    usage.total.total_tokens,
                    root_usage_sig,
                    child_usage_sigs,
                )
                any_coupled_running = raw_state == WorkflowState.RUNNING.value or any(
                    child.state == WorkflowState.RUNNING.value for child in managed_children
                )
                if (
                    self.cached_pause_effective_spent_usd is None
                    or spend_sig != self.cached_pause_effective_sig
                    or (any_coupled_running and self.usage_poll_tick % 3 == 0)
                ):
                    self.cached_pause_effective_spent_usd = (
                        resolve_effective_session_budget_and_usage(
                            self.session_directory,
                            own_usage=usage,
                        ).combined_usage.total.cost_usd
                    )
                    self.cached_pause_effective_sig = spend_sig
                pause_effective_spent_usd = self.cached_pause_effective_spent_usd
        resource_telemetry = read_resource_telemetry(self.session_directory, self.items)

        _, _, root_workflow_state, root_standby_live, root_stop_reason = _parse_workflow_record(
            root_workflow,
            fallback_charts=False,
        )
        root_stopping_mode = _resolve_running_stopping_mode(
            root_workflow,
            root_workflow_state=root_workflow_state,
            root_session_directory=self.root_session_directory,
        )
        ssh_disconnect_error = _read_ssh_disconnect_marker(self.session_directory)
        root_ssh_disconnect_error = (
            ssh_disconnect_error
            if is_root_view
            else _read_ssh_disconnect_marker(self.root_session_directory)
        )
        ssh_sync_warnings = _read_ssh_sync_warnings_marker(self.root_session_directory)
        root_auto_resume = effective_quota_auto_resume_enabled(self.root_session_directory)
        viewed_auto_resume = (
            root_auto_resume
            if is_root_view
            else effective_quota_auto_resume_enabled(
                self.session_directory,
                fallback_enabled=root_auto_resume
                and any(
                    child.managed and child.directory.resolve() == self.session_directory
                    for child in root_inner_sessions
                ),
            )
        )
        pause_diagnostic = diagnose_session_pause(
            self.session_directory,
            state_value=workflow_state.value if workflow_state is not None else None,
            stop_reason=stop_reason,
            task_stop=task_stop,
            workflow_signature=workflow_signature,
            language=language,
            auto_resume_enabled=viewed_auto_resume,
            ssh_disconnect_error=ssh_disconnect_error,
        )
        root_pause_diagnostic = (
            pause_diagnostic
            if is_root_view
            else diagnose_session_pause(
                self.root_session_directory,
                state_value=root_workflow_state.value if root_workflow_state is not None else None,
                stop_reason=root_stop_reason,
                task_stop=root_task_stop,
                workflow_signature=root_workflow_signature,
                language=language,
                auto_resume_enabled=root_auto_resume,
                ssh_disconnect_error=root_ssh_disconnect_error,
            )
        )
        viewed_live = (
            task_stop is None
            and ssh_disconnect_error is None
            and workflow_state in (None, WorkflowState.RUNNING)
        )
        viewed_completed = workflow_state == WorkflowState.COMPLETED or (
            task_stop is not None and task_stop.is_natural_completion
        )
        viewed_terminal_stopped = task_stop is not None and not task_stop.is_budget_limit
        node_projection = build_node_status_projection(
            self.items,
            team_snapshot=team_snapshot,
            phase_timing_context=phase_timing_context,
            session_progress=self.session_progress,
            baselines=self.baselines,
            live=viewed_live,
            completed=viewed_completed,
            terminal_stopped=viewed_terminal_stopped,
            language=language,
        )
        root_live = (
            root_workflow_state in (None, WorkflowState.RUNNING)
            and root_task_stop is None
            and root_ssh_disconnect_error is None
        )
        pause_alerts = resolve_pause_alert_targets(
            viewed_directory=self.session_directory,
            root_directory=self.root_session_directory,
            is_root_view=is_root_view,
            viewed_live=viewed_live,
            root_live=root_live,
            viewed_diagnostic=pause_diagnostic,
            root_diagnostic=root_pause_diagnostic,
            inner_sessions=root_inner_sessions,
            language=language,
            viewed_auto_resume=viewed_auto_resume,
            root_auto_resume=root_auto_resume,
            viewed_budgets=task_budgets,
            viewed_usage=usage,
        )
        due_child_auto_resumes = _collect_due_child_auto_resumes(
            self.root_session_directory,
            root_inner_sessions=root_inner_sessions,
            root_task_stop=root_task_stop,
            root_workflow_state=root_workflow_state,
            root_diag=root_pause_diagnostic,
            root_stopping_mode=root_stopping_mode,
            root_auto_resume=root_auto_resume,
        )

        archive_stamp_sig = (
            file_stat_signature(progress_runtime_stamp_path(entry_archive_path))
            if entry_archive_path is not None
            else None
        )
        self.reload_poll_tick += 1
        if self.reload_poll_tick % 3 == 0:
            self.cached_ui_package_mtime_ns = installed_ui_package_mtime_ns()

        return SessionViewSnapshot(
            pool_changed=pool_changed,
            pool_revision=self.pool_revision,
            items=tuple(self.items),
            session_progress=self.session_progress,
            baselines=dict(self.baselines),
            comparable_groups={k: list(v) for k, v in self.comparable_groups.items()},
            report_paths=report_paths,
            task_goal=task_goal,
            task_budgets=task_budgets,
            task_stop=task_stop,
            workflow_name=workflow_name,
            supports_progress_charts=supports_charts,
            workflow_state=workflow_state,
            standby_live=standby_live,
            stop_reason=stop_reason,
            pause_at_cost_usd=pause_at_cost_usd,
            pause_effective_spent_usd=pause_effective_spent_usd,
            workflow_signature=workflow_signature,
            has_task_report=has_task_report,
            usage_summary=usage,
            knowledge_entries=knowledge_entries,
            shared_entries=shared_entries,
            team_snapshot=team_snapshot,
            node_projection=node_projection,
            phase_timing_context=phase_timing_context,
            node_inner_sessions=node_inner_sessions,
            root_inner_sessions=root_inner_sessions,
            root_workflow_state=root_workflow_state,
            root_standby_live=root_standby_live,
            root_stop_reason=root_stop_reason,
            root_task_stop=root_task_stop,
            root_workflow_signature=root_workflow_signature,
            root_stopping_mode=root_stopping_mode,
            ssh_disconnect_error=ssh_disconnect_error,
            root_ssh_disconnect_error=root_ssh_disconnect_error,
            resource_telemetry=resource_telemetry,
            inner_experiment_pulse=inner_experiment_pulse,
            reference_models=dict(self.reference_models),
            viewed_auto_resume=viewed_auto_resume,
            root_auto_resume=root_auto_resume,
            pause_diagnostic=pause_diagnostic,
            root_pause_diagnostic=root_pause_diagnostic,
            pause_alerts=pause_alerts,
            due_child_auto_resumes=due_child_auto_resumes,
            archive_stamp_sig=archive_stamp_sig,
            ui_package_mtime_ns=self.cached_ui_package_mtime_ns,
            sidecar_projection=sidecar_projection,
            report_timestamps=report_timestamps,
            item_record_paths=effective_record_paths,
            ssh_sync_warnings=ssh_sync_warnings,
        )

    def poll_usage_summary(
        self,
        *,
        raw_state: str | None,
        pool_changed: bool,
        state_changed: bool,
    ) -> SessionUsageSummary:
        """Read initial fast `usage.json` on tick 0 and refresh live transcripts on bounded cadence."""
        tick = self.usage_poll_tick
        self.usage_poll_tick += 1
        usage: SessionUsageSummary | None = None
        if tick == 0:
            usage = read_fast_initial_session_usage(self.session_directory, items=self.items)
        if usage is None:
            is_running = raw_state == WorkflowState.RUNNING.value
            scan_usage = (
                not self.live_usage_synced
                or pool_changed
                or state_changed
                or (is_running and tick % 3 == 0)
            )
            if scan_usage:
                usage = collect_session_usage(self.session_directory, items=self.items)
                self.live_usage_synced = True
            else:
                usage = self.usage_summary
        self.usage_summary = usage
        return usage

    def read_team_snapshot(
        self,
        report_paths: tuple[Path, ...],
        *,
        raw_ckpt: Mapping[str, object] | None = None,
        phase_timing_context: SessionPhaseTimingContext | None = None,
        language: UiLanguage = "en",
        sidecar_projection: SidecarViewProjection | None = None,
    ) -> AgentTeamSnapshot:
        """Read `runtime/agent_states.json` + `checkpoint.json` + companion sidecars into `AgentTeamSnapshot`."""
        states_sig = file_stat_signature(self.agent_states_path)
        ckpt_sig = file_stat_signature(self.checkpoint_path)
        owns_local_auth = owns_native_harness_storage(self.session_directory)
        oauth_pool_sigs = session_oauth_state_signature(
            self.session_directory,
            include_host_profiles=owns_local_auth,
        )
        report_names = tuple(p.name for p in report_paths)
        items_sig = tuple(
            (
                it.exploration_id,
                it.status,
                it.workgroup_name,
                it.explorer_name,
                it.explorer_model,
                it.checker_name,
                it.checker_model,
                it.experimenter_name,
                it.experimenter_model,
            )
            for it in self.items
        )
        slots_sig = self.session_progress.explorer_slots
        leases_sig = (
            tuple(sorted(phase_timing_context.active_leases_by_node.items()))
            if phase_timing_context is not None
            else ()
        )
        companion_sig = (
            sidecar_projection.team_context_cards
            if sidecar_projection is not None
            else companion_sidecar_stat_signature(self.session_directory)
        )
        task_rev_sigs: list[tuple[str, tuple[int, int] | None]] = []
        for t_root in dict.fromkeys((self.session_directory, self.root_session_directory)):
            t_dir = t_root / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
            rev_idx = 1
            latest_rev_path: Path | None = None
            while (cand_rev := t_dir / f"revision_{rev_idx}.json").is_file():
                latest_rev_path = cand_rev
                rev_idx += 1
            if latest_rev_path is not None:
                task_rev_sigs.append((str(latest_rev_path), file_stat_signature(latest_rev_path)))
        combined_sig = (
            states_sig,
            ckpt_sig,
            oauth_pool_sigs,
            tuple(task_rev_sigs),
            report_names,
            items_sig,
            slots_sig,
            leases_sig,
            language,
            companion_sig,
        )
        if combined_sig == self.team_state_sig:
            return self.team_snapshot
        raw_states = read_json_object(self.agent_states_path) if states_sig is not None else None
        companion_bundle = (
            build_own_sidecar_delivery_bundle(self.session_directory, sidecar_projection)
            if sidecar_projection is not None
            else read_companion_sidecar_bundle(
                self.session_directory,
                items=self.items,
                language=language,
            )
        )
        raw_states, companion_bundle = _enrich_team_oauth_pools_and_members(
            self.session_directory,
            raw_states,
            companion_bundle,
        )
        if raw_ckpt is None and ckpt_sig is not None:
            raw_ckpt = read_json_object(self.checkpoint_path)
        fallback_tool_calls, discovered_saved_members, role_quota_caps = (
            self._resolve_team_transcript_fallbacks(raw_states, raw_ckpt)
        )
        self.team_state_sig = combined_sig
        self.team_snapshot = build_agent_team_snapshot(
            raw_states,
            raw_ckpt,
            items=self.items,
            explorer_slots=slots_sig,
            watchdog_review_count=len(report_paths),
            report_names=report_names,
            phase_timing_context=phase_timing_context,
            fallback_tool_calls=fallback_tool_calls,
            discovered_saved_members=discovered_saved_members,
            role_quota_caps=role_quota_caps,
            companion_bundle=companion_bundle,
            context_cards=(
                sidecar_projection.team_context_cards if sidecar_projection is not None else ()
            ),
        )
        return self.team_snapshot

    def _resolve_team_transcript_fallbacks(
        self,
        raw_states: Mapping[str, object] | None,
        raw_ckpt: Mapping[str, object] | None = None,
    ) -> tuple[
        dict[tuple[str, str], int],
        dict[tuple[str, str], tuple[str, str]],
        dict[str, int | None],
    ]:
        """Backfill `tool_calls` and saved members from transcripts when `agent_states.json` is absent or legacy."""
        from forersi.agent_runtimes.base_runtime import COMPLETED_WORKFLOW_TOKENS
        from forersi.agent_runtimes.usage.saved_transcript import (
            discover_saved_members,
            infer_member_role_name,
        )
        from forersi.workflow_runtimes.handoffs.roster import read_saved_role_quota_caps
        from forersi.workflow_runtimes.monitoring.activity_pulse import count_member_tool_calls

        raw_members = (
            raw_states.get("members")
            if isinstance(raw_states, Mapping) and isinstance(raw_states.get("members"), list)
            else None
        )
        missing_pairs: set[tuple[str, str]] = set()
        recorded_pairs: set[tuple[str, str]] = set()
        if isinstance(raw_members, list):
            for entry in raw_members:
                if not isinstance(entry, Mapping):
                    continue
                wg = str(entry.get("workgroup") or "").strip()
                ag = str(entry.get("agent") or "").strip()
                if not wg or not ag:
                    continue
                recorded_pairs.add((wg, ag))
                raw_tc = entry.get("tool_calls")
                if (
                    not isinstance(raw_tc, int)
                    or isinstance(raw_tc, bool)
                    or (self.last_raw_state != WorkflowState.RUNNING.value and raw_tc == 0)
                ):
                    missing_pairs.add((wg, ag))

        discovered_saved: dict[tuple[str, str], tuple[str, str]] = {}
        is_legacy_scalar_ckpt = (
            isinstance(raw_ckpt, Mapping)
            and raw_ckpt.get("workgroup_members") is None
            and "explorer_pool_slots" not in raw_ckpt
            and "experimenter_pool_agents" not in raw_ckpt
        )
        normalized_wf = (self.last_raw_state or "").strip().lower()
        completed = normalized_wf in COMPLETED_WORKFLOW_TOKENS
        default_saved_state = "retired" if completed else "paused"
        if raw_members is None or (is_legacy_scalar_ckpt and not completed):
            for wg, ag in discover_saved_members(self.session_directory):
                discovered_saved[wg, ag] = (infer_member_role_name(wg, ag), default_saved_state)
                if (wg, ag) not in recorded_pairs:
                    missing_pairs.add((wg, ag))
        elif missing_pairs or self.last_raw_state != WorkflowState.RUNNING.value:
            for pair in discover_saved_members(self.session_directory):
                if pair not in recorded_pairs:
                    missing_pairs.add(pair)

        fallback_steps = {
            (wg, ag): count_member_tool_calls(self.session_directory, wg, ag)
            for wg, ag in missing_pairs
        }
        role_quota_caps = read_saved_role_quota_caps(self.session_directory)
        return (fallback_steps, discovered_saved, role_quota_caps)

    def read_task_metadata(self) -> tuple[str, TaskBudgets]:
        """Read the latest accepted task goal and budgets from `revision_<N>.json` or `report.md`."""
        revision_number = 1
        latest_revision: Path | None = None
        while (candidate := self.task_dir / f"revision_{revision_number}.json").is_file():
            latest_revision = candidate
            revision_number += 1
        if latest_revision is not None:
            sig = file_stat_signature(latest_revision)
            if sig is not None and (latest_revision, *sig) == self.task_goal_sig:
                return (self.task_goal, self.task_budgets)
            payload = read_json_object(latest_revision)
            if payload is None:
                return (self.task_goal, self.task_budgets)
            self.task_goal = str(payload.get("goal") or "").strip()
            self.task_budgets = parse_task_budgets(payload)
            if sig is not None:
                self.task_goal_sig = (latest_revision, *sig)
            return (self.task_goal, self.task_budgets)

        sig = file_stat_signature(self.task_report_path)
        if sig is None:
            self.task_goal_sig = None
            self.task_goal = ""
            self.task_budgets = TaskBudgets()
            return ("", TaskBudgets())
        if (self.task_report_path, *sig) == self.task_goal_sig:
            return (self.task_goal, self.task_budgets)
        try:
            report_text = self.task_report_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return (self.task_goal, self.task_budgets)
        self.task_goal_sig = (self.task_report_path, *sig)
        self.task_goal = _extract_goal_from_report_markdown(report_text)
        self.task_budgets = TaskBudgets()
        return (self.task_goal, self.task_budgets)


def load_off_view_budget_context(
    target_dir: Path,
    *,
    language: UiLanguage,
    auto_resume_enabled: bool,
) -> _OffViewBudgetContext:
    """Load usage, workflow state, and pause diagnosis off-thread for `BudgetHarnessModal`."""
    usage_summary = collect_session_usage(target_dir)
    workflow_record = WorkflowRunner.read_workflow_session(target_dir) or {}
    raw_state = str(workflow_record.get("state") or "")
    workflow_state = (
        WorkflowState(raw_state) if raw_state in {s.value for s in WorkflowState} else None
    )
    task_stop = Task(target_dir, auto_start_clock=False).recorded_stop
    workflow_sig = file_stat_signature(
        WorkflowRunner.runtime_directory(target_dir) / WorkflowConfig.SESSION_RECORD_NAME
    )
    pause_diag = diagnose_session_pause(
        target_dir,
        state_value=workflow_state.value if workflow_state is not None else None,
        stop_reason=cast("str | None", workflow_record.get("stop_reason")),
        task_stop=task_stop,
        workflow_signature=workflow_sig,
        language=language,
        auto_resume_enabled=auto_resume_enabled,
        ssh_disconnect_error=_read_ssh_disconnect_marker(target_dir),
    )
    return _OffViewBudgetContext(
        usage_summary=usage_summary,
        workflow_state=workflow_state,
        pause_diag=pause_diag,
    )


def _parse_workflow_record(
    workflow: Mapping[str, object] | None,
    *,
    fallback_charts: bool,
) -> tuple[str, bool, WorkflowState | None, bool, str | None]:
    """Extract `(workflow_name, supports_charts, state, standby_live, stop_reason)` from `workflow.json`."""
    if workflow is None:
        return ("", fallback_charts, None, False, None)
    workflow_name = str(workflow.get("workflow_name") or "")
    raw_chart_support = workflow.get("supports_progress_charts")
    if isinstance(raw_chart_support, bool):
        supports_charts = raw_chart_support
    else:
        supports_charts = bool(
            workflow_name
            and not workflow_name.startswith("sidecar-")
            and workflow_name != "forersi-maintain"
        )
    raw_state = str(workflow.get("state", WorkflowState.UNKNOWN))
    valid_states = {s.value for s in WorkflowState}
    state = WorkflowState(raw_state) if raw_state in valid_states else WorkflowState.UNKNOWN
    standby_live = bool(workflow.get("standby_live"))
    stop_reason = str(workflow["stop_reason"]) if workflow.get("stop_reason") else None
    return (workflow_name, supports_charts, state, standby_live, stop_reason)


def _resolve_running_stopping_mode(
    workflow: Mapping[str, object] | None,
    *,
    root_workflow_state: WorkflowState | None,
    root_session_directory: Path,
) -> Literal["pause", "finish"] | None:
    """Return active shutdown mode (`'pause'` or `'finish'`) while `root_workflow_state` is `RUNNING`."""
    if root_workflow_state != WorkflowState.RUNNING:
        return None
    if workflow is not None:
        raw_mode = workflow.get("stopping_mode")
        if raw_mode == "finish":
            return "finish"
        if raw_mode == "pause":
            return "pause"
    stop_file = WorkflowRunner.stop_request_path(root_session_directory)
    if stop_file.is_file():
        try:
            payload = stop_file.read_text(encoding="utf-8", errors="replace").strip().lower()
        except OSError:
            return "pause"
        return "finish" if payload == "finish" else "pause"
    return None


def _resolve_watchdog_reports_directory(
    session_dir: Path,
    raw_ckpt: Mapping[str, object] | None = None,
    *,
    workflow_name: str = "",
) -> Path:
    """Resolve the session directory owning `watchdog/published.json` without cross-sidecar leaks."""
    resolved = session_dir.resolve()
    if (resolved / "watchdog" / "published.json").is_file():
        return resolved
    wf_token = workflow_name.strip().lower()
    is_watchdog_sidecar = wf_token.startswith("sidecar-watchdog") or (
        not wf_token and resolved.name.lower().startswith("sidecar-watchdog")
    )
    if not is_watchdog_sidecar:
        return resolved
    if raw_ckpt is not None:
        raw_target = raw_ckpt.get("target_session") or raw_ckpt.get("target_session_dir")
        if isinstance(raw_target, str) and raw_target.strip():
            target_path = Path(raw_target.strip()).expanduser()
            if (target_path / "watchdog" / "published.json").is_file():
                return target_path.resolve()
    if resolved.parent.name == "subworkflows":
        parent_session = resolved.parent.parent
        if (parent_session / "watchdog" / "published.json").is_file():
            return parent_session
    return resolved


def _read_ssh_disconnect_marker(session_directory: Path) -> str | None:
    """Read `<session>/runtime/.client-ssh-error` when a local `--ssh` mirror stream dropped."""
    marker = WorkflowRunner.runtime_directory(session_directory) / ".client-ssh-error"
    if not marker.is_file():
        return None
    try:
        content = marker.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    return content or None


def _read_ssh_sync_warnings_marker(
    session_directory: Path,
) -> tuple[tuple[str, str, str], ...]:
    """Read `<session>/runtime/.client-ssh-sync-warnings.json` as `(path, reason, label)` tuples."""
    marker = WorkflowRunner.runtime_directory(session_directory) / ".client-ssh-sync-warnings.json"
    if not marker.is_file():
        return ()
    try:
        parsed = json.loads(marker.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError, ValueError):
        return ()
    if not isinstance(parsed, Mapping):
        return ()
    raw_warnings = parsed.get("warnings")
    if not isinstance(raw_warnings, list):
        return ()
    entries: list[tuple[str, str, str]] = []
    for item in raw_warnings:
        if not isinstance(item, Mapping):
            continue
        path = str(item.get("path") or "").strip()
        if not path:
            continue
        reason = str(item.get("reason") or "").strip()
        entries.append((path, reason, format_ssh_sync_warning_entry(item)))
    entries.sort(key=lambda entry: (entry[0], entry[1]))
    return tuple(entries)


def _enrich_team_oauth_pools_and_members(
    session_directory: Path,
    raw_states: dict[str, object] | None,
    companion_bundle: CompanionSidecarBundle,
) -> tuple[dict[str, object] | None, CompanionSidecarBundle]:
    """Refresh live `oauth_pools` health and seat account bindings across main and sidecar members."""
    owns_local_auth = owns_native_harness_storage(session_directory)
    if raw_states is None and not companion_bundle.raw_members and not owns_local_auth:
        return (None, companion_bundle)

    merged: dict[str, object] = dict(raw_states) if isinstance(raw_states, Mapping) else {}
    base_members = merged.get("members")
    members_list: list[dict[str, object]] = (
        [dict(m) for m in base_members if isinstance(m, Mapping)]
        if isinstance(base_members, list)
        else []
    )
    companion_pairs: list[tuple[str, dict[str, object]]] = [
        (sub_name, dict(raw_m)) for sub_name, raw_m in companion_bundle.raw_members
    ]
    all_member_dicts: list[dict[str, object]] = [
        *members_list,
        *(raw_m for _, raw_m in companion_pairs),
    ]
    if members_list:
        merged["members"] = members_list

    existing_pools = merged.get("oauth_pools")
    pools_map: dict[str, dict[str, object]] = {}
    if isinstance(existing_pools, Mapping):
        for k, v in existing_pools.items():
            if isinstance(k, str) and isinstance(v, Mapping):
                pools_map[str(k)] = dict(v)
    elif isinstance(existing_pools, list):
        for entry in existing_pools:
            if isinstance(entry, Mapping) and isinstance(entry.get("harness"), str):
                pools_map[str(entry["harness"])] = dict(entry)
    wf_rec = (
        read_json_object(
            session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )
    default_harness = normalize_budget_harness_key(str(wf_rec.get("harness") or "antigravity"))
    wf_state_str = str(wf_rec.get("state") or "").strip().lower()
    inactive_all = wf_state_str in ("stopped", "completed", "failed")

    if not owns_local_auth:
        for harness, p_entry in pools_map.items():
            raw_ep = p_entry.get("enabled_profiles")
            label_by_id = {
                str(ep["profile_id"]).strip(): str(ep.get("label") or ep["profile_id"]).strip()
                for ep in (raw_ep if isinstance(raw_ep, list) else ())
                if isinstance(ep, Mapping) and ep.get("profile_id")
            }
            raw_sb = p_entry.get("seat_bindings")
            seat_bindings = (
                {str(k).strip().lower(): str(v).strip() for k, v in raw_sb.items() if k and v}
                if isinstance(raw_sb, Mapping)
                else {}
            )
            for m in all_member_dicts:
                raw_mh = str(m.get("harness") or "").strip()
                mh = normalize_budget_harness_key(raw_mh) if raw_mh else default_harness
                if mh != harness:
                    continue
                wg_m = str(m.get("workgroup") or "").strip()
                ag_m = str(m.get("agent") or "").strip()
                pid_m = str(m.get("account_profile") or "").strip()
                if not wg_m or not ag_m:
                    continue
                _, _, _, base_full = normalize_member_base_seat(wg_m, ag_m)
                if not pid_m:
                    bound_pid = seat_bindings.get(f"{wg_m}/{ag_m}".lower()) or seat_bindings.get(
                        base_full
                    )
                    if bound_pid:
                        m["account_profile"] = bound_pid
                        m["account_label"] = label_by_id.get(bound_pid, bound_pid)
                elif not str(m.get("account_label") or "").strip() and pid_m in label_by_id:
                    m["account_label"] = label_by_id[pid_m]
        if pools_map:
            merged["oauth_pools"] = pools_map
        updated_bundle = (
            replace(companion_bundle, raw_members=tuple(companion_pairs))
            if companion_pairs
            else companion_bundle
        )
        return (merged if merged else raw_states, updated_bundle)

    for harness in sorted(ISOLATED_PROFILE_HARNESSES):
        if describe_session_auth(harness, session_directory).mode == "api_key":
            pools_map.pop(harness, None)
            continue
        pool = describe_session_oauth_pool(harness, session_directory)
        if (
            len(pool.enabled_profiles) < 2
            and not pool.restrict_profiles
            and not pool.seat_leases
            and not pool.assignments
        ):
            continue
        all_saved = list_account_profiles(harness)
        saved_by_id = {p.profile_id: p for p in all_saved}
        enabled_by_id = {p.profile_id: p for p in pool.enabled_profiles}
        enabled_by_fp = {
            p.fingerprint: p.profile_id for p in pool.enabled_profiles if p.fingerprint
        }
        health = summarize_session_oauth_pool_health(
            harness,
            session_directory,
            members=all_member_dicts,
        )
        prior_entry = pools_map.get(harness, {})
        prior_sb = prior_entry.get("seat_bindings")
        seat_bindings = (
            {str(k).strip().lower(): str(v).strip() for k, v in prior_sb.items() if k and v}
            if isinstance(prior_sb, Mapping)
            else {}
        )
        for seat_key, lease in pool.seat_leases.items():
            resolved_lease_pid = (
                enabled_by_fp.get(lease.fingerprint, lease.profile_id)
                if lease.fingerprint
                else lease.profile_id
            )
            if resolved_lease_pid:
                seat_bindings[seat_key] = resolved_lease_pid

        for m in all_member_dicts:
            raw_mh = str(m.get("harness") or "").strip()
            mh = normalize_budget_harness_key(raw_mh) if raw_mh else default_harness
            if mh != harness:
                continue
            wg_m = str(m.get("workgroup") or "").strip()
            ag_m = str(m.get("agent") or "").strip()
            if not wg_m or not ag_m:
                continue
            _, _, _, base_full = normalize_member_base_seat(wg_m, ag_m)
            exact_key = f"{wg_m}/{ag_m}".lower()
            st_m = str(m.get("state") or "ready").strip().lower()
            pid_m = str(m.get("account_profile") or "").strip()
            model_m = str(m["model"]).strip() if m.get("model") else None

            if st_m in TERMINAL_PANE_STATES:
                if pid_m and not pid_m.startswith("api_key:"):
                    seat_bindings.setdefault(exact_key, pid_m)
                    seat_bindings.setdefault(base_full, pid_m)
                    if not str(m.get("account_label") or "").strip():
                        prof_obj = saved_by_id.get(pid_m)
                        if prof_obj is not None and prof_obj.label:
                            m["account_label"] = prof_obj.label
                elif not pid_m:
                    fallback_pid = seat_bindings.get(exact_key) or seat_bindings.get(base_full)
                    if fallback_pid:
                        prof_obj = saved_by_id.get(fallback_pid)
                        m["account_profile"] = fallback_pid
                        m["account_label"] = (
                            prof_obj.label
                            if (prof_obj is not None and prof_obj.label)
                            else fallback_pid
                        )
                continue

            raw_items_m = m.get("item_ids")
            item_ids_m = (
                tuple(str(x).strip() for x in raw_items_m if x is not None and str(x).strip())
                if isinstance(raw_items_m, list)
                else ()
            )
            has_conv_m = bool(m.get("native_session_id") or m.get("transcript_path"))
            mid_conv = is_member_mid_conversation(
                member_state=st_m,
                active_item_ids=item_ids_m,
                has_saved_conversation=has_conv_m,
                inactive_all=inactive_all,
            )
            actively_executing = not inactive_all and st_m in ("running", "queued")
            keep_existing = bool(
                mid_conv
                and pid_m
                and not pid_m.startswith("api_key:")
                and (
                    actively_executing
                    or (
                        pid_m in enabled_by_id
                        and is_profile_quota_healthy(
                            harness,
                            enabled_by_id[pid_m],
                            model=model_m,
                        )
                    )
                )
            )
            if keep_existing:
                effective_pid = pid_m
            else:
                resolved_pid = resolve_member_session_oauth_profile_id(
                    harness,
                    session_directory,
                    wg_m,
                    ag_m,
                    default_model=model_m,
                )
                effective_pid = (
                    resolved_pid
                    if (resolved_pid and resolved_pid != SIGNED_OUT_PROFILE_ID)
                    else pid_m
                )

            if effective_pid and not effective_pid.startswith("api_key:"):
                prof_obj = enabled_by_id.get(effective_pid) or saved_by_id.get(effective_pid)
                m["account_profile"] = effective_pid
                m["account_label"] = (
                    prof_obj.label if (prof_obj is not None and prof_obj.label) else effective_pid
                )
                seat_bindings[exact_key] = effective_pid
                seat_bindings[base_full] = effective_pid

        pools_map[harness] = {
            "restrict_profiles": pool.restrict_profiles,
            "enabled_count": health.enabled_count,
            "total_saved_count": health.total_saved_count,
            "healthy_count": health.healthy_count,
            "cooling_count": health.cooling_count,
            "earliest_reset_eta": health.earliest_reset_eta,
            "family_pools": [
                {
                    "family": fp.family,
                    "enabled_count": fp.enabled_count,
                    "healthy_count": fp.healthy_count,
                    "cooling_count": fp.cooling_count,
                    "earliest_reset_eta": fp.earliest_reset_eta,
                }
                for fp in health.family_pools
            ],
            "enabled_profiles": [
                {"profile_id": p.profile_id, "label": p.label} for p in pool.enabled_profiles
            ],
            "assignments": dict(pool.assignments),
            "seat_bindings": seat_bindings,
        }
    if pools_map:
        merged["oauth_pools"] = pools_map

    updated_bundle = (
        replace(companion_bundle, raw_members=tuple(companion_pairs))
        if companion_pairs
        else companion_bundle
    )
    return (merged if merged else raw_states, updated_bundle)


def _collect_due_child_auto_resumes(
    root_session_directory: Path,
    *,
    root_inner_sessions: Sequence[InnerSessionSummary],
    root_task_stop: TaskStop | None,
    root_workflow_state: WorkflowState | None,
    root_diag: PauseDiagnostic | None,
    root_stopping_mode: Literal["pause", "finish"] | None,
    root_auto_resume: bool,
) -> tuple[tuple[str, Path, tuple[int, int]], ...]:
    """Identify `(child_name, parent_dir, due_sig)` managed child sessions due for quota auto-resume."""
    root_allows_child_auto_resume = root_task_stop is None and (
        root_workflow_state == WorkflowState.RUNNING
        or (
            root_workflow_state == WorkflowState.STOPPED
            and root_diag is not None
            and root_diag.kind == "quota"
        )
    )
    if not (root_stopping_mode is None and root_inner_sessions and root_allows_child_auto_resume):
        return ()
    subwf_root = (root_session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    due_entries: list[tuple[str, Path, tuple[int, int]]] = []
    for child in root_inner_sessions:
        if not child.actionable or child.live or child.state != WorkflowState.STOPPED.value:
            continue
        child_dir = child.directory.resolve()
        if child_dir.parent == subwf_root:
            continue
        due_sig = quota_auto_resume_due_signature(
            child_dir,
            fallback_enabled=root_auto_resume and child.managed,
        )
        if due_sig is not None:
            due_entries.append((child.name, child_dir.parent, due_sig))
    return tuple(due_entries)


def _resolve_reference_creator_model(session_dir: Path, reused_from: str) -> str:
    """Resolve a `--reference` node's original creator model off-thread from sibling SQLite/JSON."""
    output_root = session_dir.parent
    current_reference = reused_from
    visited: set[str] = set()
    for _ in range(4):
        if current_reference in visited:
            break
        visited.add(current_reference)
        reference_session, separator, reference_id = current_reference.rpartition(" #")
        if not separator or not reference_session.strip() or not reference_id.strip():
            break
        reference_name = reference_session.strip()
        reference_dir = output_root / reference_name
        if not reference_dir.is_dir():
            with suppress(OSError):
                reference_dir = (
                    resolve_session_storage(reference_name, output_root) / reference_name
                )
        if not reference_dir.is_dir():
            break
        source_item: ExplorationItem | None = None
        with suppress(OSError, sqlite3.Error, ValueError):
            source_item = ExplorationPool(reference_dir, read_only=True).get(reference_id.strip())
        if source_item is None:
            break
        if source_item.explorer_model:
            return clean_model_label(source_item.explorer_model)
        if source_item.reused_from:
            current_reference = source_item.reused_from
            continue
        if source_item.explorer_name:
            return _read_saved_agent_model(
                reference_dir,
                source_item.workgroup_name,
                source_item.explorer_name,
            )
        break
    return ""


def _read_saved_agent_model(
    session_dir: Path,
    workgroup_name: str | None,
    agent_name: str,
) -> str:
    """Read `(workgroup_name, agent_name)`'s primary model off-thread from saved JSON snapshots."""
    wg_hint, bare_agent = split_member_reference(agent_name)
    agent_candidates = {bare_agent, agent_name.strip()} - {""}
    effective_wg = workgroup_name or wg_hint or None
    with suppress(OSError, ValueError):
        states = json.loads((session_dir / "runtime" / "agent_states.json").read_text("utf-8"))
        for entry in states.get("members", ()):
            if (
                isinstance(entry, dict)
                and entry.get("agent") in agent_candidates
                and (not effective_wg or entry.get("workgroup") == effective_wg)
                and (raw := str(entry.get("model") or "").strip())
            ):
                return clean_model_label(raw)
    with suppress(OSError, ValueError):
        usage = json.loads((session_dir / "runtime" / "usage.json").read_text("utf-8"))
        for entry in usage.get("members", ()):
            if (
                isinstance(entry, dict)
                and entry.get("agent") in agent_candidates
                and (not effective_wg or entry.get("workgroup") == effective_wg)
            ):
                by_model = entry.get("by_model")
                if isinstance(by_model, dict) and by_model:
                    best = max(
                        by_model.items(),
                        key=lambda kv: (
                            int(kv[1].get("total_tokens", 0)) if isinstance(kv[1], dict) else 0
                        ),
                    )[0]
                    if best:
                        return clean_model_label(str(best))
                models = entry.get("models")
                if isinstance(models, list) and models and models[0]:
                    return clean_model_label(str(models[0]))
    return ""


def _extract_goal_from_report_markdown(markdown_text: str) -> str:
    """Extract the `## Goal` / `## 优化目标` section body from a standalone `report.md`."""
    in_goal = False
    collected: list[str] = []
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped in ("## Goal", "## 优化目标"):
            in_goal = True
            continue
        if in_goal:
            if stripped.startswith("## "):
                break
            collected.append(line)
    return "\n".join(collected).strip()
