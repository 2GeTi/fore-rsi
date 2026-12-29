# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner viewed-session state machine, snapshot projection, and derived queries for `WorkProgressApp`.

Data flow:
    SessionPollCache.poll() (worker thread)
      --> SessionViewSnapshot (immutable)
      --> SessionViewState.apply_snapshot(...)
      --> SnapshotApplyResult (changed, clock/tick flags, toast, auto-resume triggers)
      --> WorkProgressApp & panels/graphs read `app.view.snapshot` + derived queries
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.agent_runtimes.usage.summary import SessionUsageSummary
from forersi.config import UiLanguage
from forersi.reporting import ComparisonKey, MeasuredBaseline
from forersi.ui.tui.work_progress.graphs.dag_layout import GraphNode, nodes_equal
from forersi.ui.tui.work_progress.graphs.sidecar_models import (
    CheckerVerdictNode,
    WatchdogAuditNode,
)
from forersi.ui.tui.work_progress.i18n import (
    STATUS_STYLES,
    DisplayStatus,
    PauseDiagnostic,
    translate,
)
from forersi.ui.tui.work_progress.session.node_projection import (
    NodeStatusProjection,
    NodeVisualState,
    ProvisionalNode,
    build_active_nodes_timing_signature,
    build_node_status_projection,
    item_matches_provisional_seat,
)
from forersi.ui.tui.work_progress.session.node_timing import (
    LiveActiveClock,
    NodePhaseTimings,
    SessionPhaseTimingContext,
    resolve_node_phase_timings,
    resolve_provisional_elapsed_seconds,
)
from forersi.ui.tui.work_progress.session.resource_status import (
    HostResourceSnapshot,
    ResourceTelemetrySnapshot,
)
from forersi.ui.tui.work_progress.session.team_snapshot import AgentTeamSnapshot
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, SessionProgress
from forersi.workflow_runtimes.exploration_pool.task_state import TaskBudgets, TaskStop
from forersi.workflow_runtimes.runtime.subworkflows import resolve_enclosing_parent_session_dir
from forersi.workflow_runtimes.types import WorkflowState

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.session.pause_recovery import PauseAlertResolution
    from forersi.ui.tui.work_progress.session.snapshot import SessionViewSnapshot

__all__ = [
    "SessionViewState",
    "SnapshotApplyResult",
    "empty_session_snapshot",
]

_PAUSE_TOAST_KINDS = frozenset({"quota", "auth", "budget", "deadline", "spend_pause"})
_PAUSE_TOAST_DEBOUNCE_SECONDS = 3.5

_EMPTY_HOST_TELEMETRY = HostResourceSnapshot(
    os_arch="",
    cpu_cores=0,
    load_1m=None,
    ram_total_gib=None,
    disk_free_gib=0.0,
    disk_total_gib=0.0,
    disk_used_pct=0.0,
)
_EMPTY_RESOURCE_TELEMETRY = ResourceTelemetrySnapshot(
    source_session_name="",
    is_delegated_inner=False,
    configured_count=0,
    online_count=0,
    in_use_count=0,
    deployment_summary="",
    slots=(),
    host=_EMPTY_HOST_TELEMETRY,
)


def empty_session_snapshot() -> SessionViewSnapshot:
    """Return a zero-value immutable `SessionViewSnapshot` used before the first background poll."""
    from forersi.ui.tui.work_progress.session.pause_recovery import PauseAlertResolution
    from forersi.ui.tui.work_progress.session.snapshot import SessionViewSnapshot

    return SessionViewSnapshot(
        pool_changed=False,
        pool_revision=0,
        items=(),
        session_progress=SessionProgress(),
        baselines={},
        comparable_groups={},
        report_paths=(),
        task_goal="",
        task_budgets=TaskBudgets(),
        task_stop=None,
        workflow_name="",
        supports_progress_charts=False,
        workflow_state=None,
        standby_live=False,
        stop_reason=None,
        pause_at_cost_usd=None,
        pause_effective_spent_usd=None,
        workflow_signature=None,
        has_task_report=False,
        usage_summary=SessionUsageSummary(),
        knowledge_entries=(),
        shared_entries=(),
        team_snapshot=AgentTeamSnapshot(),
        node_projection=NodeStatusProjection(),
        phase_timing_context=SessionPhaseTimingContext(),
        node_inner_sessions={},
        root_inner_sessions=(),
        root_workflow_state=None,
        root_standby_live=False,
        root_stop_reason=None,
        root_task_stop=None,
        root_workflow_signature=None,
        root_stopping_mode=None,
        ssh_disconnect_error=None,
        root_ssh_disconnect_error=None,
        resource_telemetry=_EMPTY_RESOURCE_TELEMETRY,
        inner_experiment_pulse=None,
        reference_models={},
        viewed_auto_resume=False,
        root_auto_resume=False,
        pause_diagnostic=None,
        root_pause_diagnostic=None,
        pause_alerts=PauseAlertResolution(None, None, None),
        due_child_auto_resumes=(),
        archive_stamp_sig=None,
        ui_package_mtime_ns=0,
    )


@dataclass(frozen=True, slots=True)
class SnapshotApplyResult:
    """Structured UI delta produced when `SessionViewState.apply_snapshot` commits a new poll."""

    changed: bool
    pool_changed: bool
    clock_changed: bool
    live_second_ticked: bool
    now_epoch: float
    has_graph_data: bool
    pause_toast: str | None = None
    should_auto_resume_root: bool = False
    due_child_resumes: tuple[tuple[str, Path], ...] = ()


class SessionViewState:
    """Single-owner holder for viewed-session snapshot state, drill-down stack, and derived queries.

    Replaces flat mirror attributes on `WorkProgressApp` with one immutable `SessionViewSnapshot`
    plus minimal UI-session overlay state (drill-down stack, optimistic stop/resume flags, live
    active clock, and notification deduplication keys). Performs zero disk I/O and owns zero
    Textual widgets.
    """

    def __init__(self, root_session_directory: Path) -> None:
        """Initialize empty viewed-session state anchored at `root_session_directory`."""
        resolved = root_session_directory.resolve()
        self.root_session_directory = resolved
        self.session_directory = resolved
        self.view_stack: list[tuple[Path, str | None]] = []
        self.snapshot: SessionViewSnapshot = empty_session_snapshot()
        self.has_polled_snapshot = False
        self.items_by_id: dict[str, ExplorationItem] = {}
        self._node_visuals_by_id: dict[str, NodeVisualState] = {}
        self.pool_version = 0
        self.resuming_session = False
        self.stopping_mode: Literal["pause", "finish"] | None = None

        self._live_clock = LiveActiveClock()
        self._last_pool_revision = -1
        self._last_data_signature: object = None
        self._last_workflow_sig: tuple[int, int] | None = None
        self._last_pause_masthead = ""
        self._last_pause_toast_at = 0.0
        self._auto_resumed_quota_sigs: set[tuple[int, int]] = set()
        self._auto_resumed_child_quota_sigs: set[tuple[str, tuple[int, int]]] = set()
        self._last_ssh_sync_warning_keys: tuple[tuple[str, str], ...] = ()

    # -------------------------------------------------------------------------
    # Single-owner state mutations
    # -------------------------------------------------------------------------

    def reset_for_session(
        self,
        target_directory: Path,
        *,
        next_stack: list[tuple[Path, str | None]],
    ) -> None:
        """Reset viewed-session state atomically when drilling into or returning from a nested session.

        Purpose: keep `session_directory`, `view_stack`, `snapshot`, and incremental caches aligned
        with a newly bound `SessionPollCache` target while preserving root-level auto-resume history.
        Caller: `WorkProgressApp._switch_viewed_session()`.
        Side effects: replaces `snapshot` with an empty snapshot, clears `items_by_id` and
        per-session dedup keys, resets `_live_clock`, and increments `pool_version`.
        Failure invariants: pure in-memory mutation; cannot fail partially across stores.
        """
        self.view_stack = next_stack
        self.session_directory = target_directory.resolve()
        preserved_root_inner = self.snapshot.root_inner_sessions
        preserved_root_state = self.snapshot.root_workflow_state
        preserved_root_standby = self.snapshot.root_standby_live
        preserved_root_stop = self.snapshot.root_task_stop
        preserved_root_stopping = self.snapshot.root_stopping_mode
        preserved_root_auto = self.snapshot.root_auto_resume
        preserved_root_diag = self.snapshot.root_pause_diagnostic
        self.snapshot = replace(
            empty_session_snapshot(),
            root_inner_sessions=preserved_root_inner,
            root_workflow_state=preserved_root_state,
            root_standby_live=preserved_root_standby,
            root_task_stop=preserved_root_stop,
            root_stopping_mode=preserved_root_stopping,
            root_auto_resume=preserved_root_auto,
            root_pause_diagnostic=preserved_root_diag,
        )
        self.has_polled_snapshot = False
        self.items_by_id = {}
        self._node_visuals_by_id = {}
        self._live_clock = LiveActiveClock()
        self._last_data_signature = None
        self._last_workflow_sig = None
        self._last_pause_masthead = ""
        self._last_pool_revision = -1
        self.pool_version += 1

    def apply_snapshot(
        self,
        snapshot: SessionViewSnapshot,
        *,
        in_managed_pane: bool,
        charts_tab_shown: bool,
        charts_tab_available: bool,
        active_graph_mode: str,
        inline_charts_available: bool,
        charts_displayed: bool,
        now_epoch: float | None = None,
    ) -> SnapshotApplyResult:
        """Commit an off-thread `SessionViewSnapshot` and compute the exact UI update delta.

        Purpose: replace the active snapshot atomically, reconcile `stopping_mode`, debounce pause
        toasts, deduplicate root/child quota auto-resume triggers, and advance the 1-second clock.
        Caller: `WorkProgressApp._poll_session_state()`.
        Output & side effects: updates `self.snapshot`, `items_by_id`, `pool_version`, dedup sets,
        and `_live_clock`; returns a frozen `SnapshotApplyResult` driving targeted UI repaints.
        Failure invariants: pure in-memory transition; never performs I/O or mutates DOM widgets.
        """
        prev_snapshot = self.snapshot
        prev_state = prev_snapshot.workflow_state
        prev_wf_sig = self._last_workflow_sig
        prev_root_inner = prev_snapshot.root_inner_sessions

        clock_changed = round(snapshot.usage_summary.active_seconds or 0.0) != round(
            prev_snapshot.usage_summary.active_seconds or 0.0
        )
        next_sig = snapshot.data_signature()
        changed = snapshot.pool_changed or (next_sig != self._last_data_signature)
        if (
            snapshot.pool_changed
            or snapshot.pool_revision != self._last_pool_revision
            or len(snapshot.items) != len(prev_snapshot.items)
        ):
            self.pool_version += 1
            self.items_by_id = {
                item.exploration_id: item
                for item in snapshot.items
                if item.exploration_id is not None
            }
        self._last_pool_revision = snapshot.pool_revision
        self._last_data_signature = next_sig
        self._last_workflow_sig = snapshot.workflow_signature
        self.snapshot = snapshot
        self._node_visuals_by_id = snapshot.node_projection.status_map()
        self.has_polled_snapshot = True

        pause_diag = self.current_pause_diagnostic()
        current_masthead = pause_diag.short_masthead if pause_diag is not None else ""
        if current_masthead != self._last_pause_masthead:
            self._last_pause_masthead = current_masthead
            changed = True

        pause_toast: str | None = None
        if (
            pause_diag is not None
            and pause_diag.kind in _PAUSE_TOAST_KINDS
            and prev_wf_sig is not None
            and snapshot.workflow_signature != prev_wf_sig
            and (prev_state == WorkflowState.RUNNING or not snapshot.standby_live)
            and (time.monotonic() - self._last_pause_toast_at) > _PAUSE_TOAST_DEBOUNCE_SECONDS
        ):
            self._last_pause_toast_at = time.monotonic()
            pause_toast = pause_diag.toast

        should_auto_resume_root = False
        root_diag = self.root_pause_diagnostic()
        if (
            root_diag is not None
            and root_diag.auto_resume_ready
            and snapshot.root_workflow_signature is not None
            and snapshot.root_workflow_signature not in self._auto_resumed_quota_sigs
            and self.can_resume_session
            and not self.resuming_session
            and self.stopping_mode is None
            and in_managed_pane
        ):
            self._auto_resumed_quota_sigs.add(snapshot.root_workflow_signature)
            should_auto_resume_root = True

        if (
            self.stopping_mode == "pause" and snapshot.root_workflow_state != WorkflowState.RUNNING
        ) or (
            self.stopping_mode == "finish"
            and (
                (
                    snapshot.root_task_stop is not None
                    and not snapshot.root_task_stop.is_budget_limit
                )
                or snapshot.root_workflow_state == WorkflowState.COMPLETED
            )
        ):
            self.stopping_mode = None
            changed = True

        if snapshot.root_inner_sessions != prev_root_inner and self.is_root_view:
            changed = True

        due_child_resumes: list[tuple[str, Path]] = []
        if self.effective_stopping_mode is None and in_managed_pane:
            for child_name, child_parent_dir, due_sig in snapshot.due_child_auto_resumes:
                if (child_name, due_sig) not in self._auto_resumed_child_quota_sigs:
                    self._auto_resumed_child_quota_sigs.add((child_name, due_sig))
                    due_child_resumes.append((child_name, child_parent_dir))

        if charts_tab_available != charts_tab_shown or (
            active_graph_mode == "charts" and inline_charts_available != charts_displayed
        ):
            changed = True

        if not self.show_live_progress:
            self._live_clock.reset_live_watermark()

        current_epoch = time.time() if now_epoch is None else now_epoch
        live_clock = self.live_active_seconds(now_epoch=current_epoch)
        live_second = int(live_clock) if live_clock is not None else int(current_epoch)
        live_second_ticked = self.show_live_progress and (
            live_second != self._live_clock.last_tick_second
        )
        if self.show_live_progress:
            self._live_clock.last_tick_second = live_second

        return SnapshotApplyResult(
            changed=changed,
            pool_changed=snapshot.pool_changed,
            clock_changed=clock_changed,
            live_second_ticked=live_second_ticked,
            now_epoch=current_epoch,
            has_graph_data=self.has_graph_nodes,
            pause_toast=pause_toast,
            should_auto_resume_root=should_auto_resume_root,
            due_child_resumes=tuple(due_child_resumes),
        )

    def reset_pause_toast_cooldown(self) -> None:
        """Allow an immediate pause notification after an explicit user resume attempt."""
        self._last_pause_toast_at = 0.0

    def reproject_for_language(self, language: UiLanguage) -> None:
        """Re-project localized `NodeStatusProjection` synchronously on UI language switches."""
        snap = self.snapshot
        terminal_stopped = snap.task_stop is not None and not snap.task_stop.is_budget_limit
        next_projection = build_node_status_projection(
            snap.items,
            team_snapshot=snap.team_snapshot,
            phase_timing_context=snap.phase_timing_context,
            session_progress=snap.session_progress,
            baselines=self.effective_baselines,
            live=self.show_live_progress,
            completed=self.is_completed_session,
            terminal_stopped=terminal_stopped,
            language=language,
        )
        self.snapshot = replace(snap, node_projection=next_projection)
        self._node_visuals_by_id = next_projection.status_map()

    def apply_autoresume_toggle(
        self,
        target_directory: Path,
        *,
        enabled: bool,
        pause_alerts: PauseAlertResolution,
    ) -> None:
        """Commit an optimistic `#pause-bar` auto-resume toggle onto `self.snapshot`."""
        resolved_target = target_directory.resolve()
        viewed_auto = (
            enabled
            if resolved_target == self.session_directory
            else self.snapshot.viewed_auto_resume
        )
        root_auto = (
            enabled
            if resolved_target == self.root_session_directory
            else self.snapshot.root_auto_resume
        )
        self.snapshot = replace(
            self.snapshot,
            pause_alerts=pause_alerts,
            viewed_auto_resume=viewed_auto,
            root_auto_resume=root_auto,
        )

    def consume_ssh_sync_warning_notice(
        self,
        language: UiLanguage,
        *,
        viewer_active: bool,
    ) -> str | None:
        """Return a localized SSH mirror warning once per `(path, reason)` set while visible."""
        warnings = self.snapshot.ssh_sync_warnings
        if not warnings:
            self._last_ssh_sync_warning_keys = ()
            return None
        if not viewer_active:
            return None
        warning_keys = tuple((path, reason) for path, reason, _ in warnings)
        if warning_keys == self._last_ssh_sync_warning_keys:
            return None
        self._last_ssh_sync_warning_keys = warning_keys
        labels = [label for _, _, label in warnings]
        shown = ", ".join(labels[:3])
        if len(labels) > 3:
            shown += f" (+{len(labels) - 3})"
        return translate("Remote SSH mirror skipped oversized file(s): {files}", language).format(
            files=shown
        )

    # -------------------------------------------------------------------------
    # Read-only session queries & derived lifecycle properties
    # -------------------------------------------------------------------------

    @property
    def is_root_view(self) -> bool:
        """Return `True` when inspecting the outer session rather than a nested inner session."""
        return not self.view_stack

    @property
    def resource_telemetry(self) -> ResourceTelemetrySnapshot | None:
        """Return polled `ResourceTelemetrySnapshot`, or `None` before the first poll completes."""
        return self.snapshot.resource_telemetry if self.has_polled_snapshot else None

    @property
    def effective_items_by_id(self) -> dict[str, ExplorationItem]:
        """Return local `items_by_id`, falling back to `sidecar-checker`'s target session items."""
        if self.items_by_id:
            return self.items_by_id
        proj = self.snapshot.sidecar_projection
        if proj is not None and proj.target_items_by_id:
            return dict(proj.target_items_by_id)
        return {}

    @property
    def effective_baselines(self) -> dict[ComparisonKey, MeasuredBaseline]:
        """Return local `baselines`, falling back to `sidecar-checker`'s target session baselines."""
        if self.snapshot.baselines:
            return self.snapshot.baselines
        proj = self.snapshot.sidecar_projection
        if proj is not None and proj.target_baselines:
            return dict(proj.target_baselines)
        return {}

    @property
    def is_checker_report_view(self) -> bool:
        """Return `True` when `#watchdog-tab` displays standalone `Checker` verification reports."""
        proj = self.snapshot.sidecar_projection
        return proj is not None and proj.family == "checker"

    @property
    def show_live_progress(self) -> bool:
        """Return `True` while the workflow is still running without a recorded `TaskStop` or SSH drop."""
        snap = self.snapshot
        return (
            snap.task_stop is None
            and snap.ssh_disconnect_error is None
            and snap.workflow_state in (None, WorkflowState.RUNNING)
        )

    @property
    def is_completed_session(self) -> bool:
        """Return `True` when the viewed session reached completion or its declared stop condition."""
        snap = self.snapshot
        return snap.workflow_state == WorkflowState.COMPLETED or (
            snap.task_stop is not None and snap.task_stop.is_natural_completion
        )

    @property
    def effective_root_workflow_state(self) -> WorkflowState | None:
        """Return active root `WorkflowState`, reading directly from `workflow_state` on root view."""
        return (
            self.snapshot.workflow_state if self.is_root_view else self.snapshot.root_workflow_state
        )

    @property
    def effective_root_task_stop(self) -> TaskStop | None:
        """Return active root `TaskStop`, reading directly from `task_stop` on root view."""
        return self.snapshot.task_stop if self.is_root_view else self.snapshot.root_task_stop

    @property
    def can_resume_session(self) -> bool:
        """Return `True` whenever the root session is stopped, completed, failed, or interrupted."""
        return self.effective_root_workflow_state in {
            WorkflowState.STOPPED,
            WorkflowState.COMPLETED,
            WorkflowState.FAILED,
            WorkflowState.INTERRUPTED,
        }

    @property
    def can_pause_session(self) -> bool:
        """Return `True` while a live root workflow is actively running and can be paused."""
        return (
            self.effective_root_workflow_state == WorkflowState.RUNNING
            and self.effective_root_task_stop is None
        )

    @property
    def can_finish_session(self) -> bool:
        """Return `True` when the root task has not been finalized (`condition`/`operator`/`completed`)."""
        stop = self.effective_root_task_stop
        return (stop is None or stop.is_budget_limit) and self.effective_root_workflow_state in {
            WorkflowState.RUNNING,
            WorkflowState.STOPPED,
            WorkflowState.FAILED,
            WorkflowState.INTERRUPTED,
        }

    @property
    def effective_stopping_mode(self) -> Literal["pause", "finish"] | None:
        """Return active pause/finish transition mode from either local UI action or host shutdown."""
        if self.stopping_mode is not None:
            return self.stopping_mode
        if self.effective_root_workflow_state == WorkflowState.RUNNING:
            return self.snapshot.root_stopping_mode
        return None

    @property
    def provisional_nodes(self) -> tuple[ProvisionalNode, ...]:
        """Return the current snapshot's pre-computed pre-node `ProvisionalNode` cards in O(1)."""
        return self.snapshot.node_projection.provisional_nodes

    @property
    def has_graph_nodes(self) -> bool:
        """Return `True` when the leftmost graph view has at least one renderable node."""
        snap = self.snapshot
        if snap.sidecar_projection is not None:
            return bool(self.sidecar_graph_nodes())
        return bool(snap.items or self.provisional_nodes or snap.report_paths)

    @property
    def has_team_nodes(self) -> bool:
        """Return `True` when the `Agent team` canvas has members, context cards, or pending slots."""
        team = self.snapshot.team_snapshot
        return bool(team.members or team.context_cards or team.pending_explorer_slots > 0)

    def is_independently_actionable_session(self, target_dir: Path | None = None) -> bool:
        """Return `True` when `target_dir` owns a standalone host process eligible for `resume`.

        In-process attached sidecars under `<parent>/subworkflows/<name>` (`actionable=False`) are
        driven by their parent workflow process and must never spawn detached orphan hosts.
        """
        resolved = (target_dir or self.session_directory).resolve()
        if resolve_enclosing_parent_session_dir(resolved) is not None:
            return False
        if resolved == self.root_session_directory:
            return True
        matched = next(
            (s for s in self.snapshot.root_inner_sessions if s.directory.resolve() == resolved),
            None,
        )
        return matched.actionable if matched is not None else True

    def sidecar_graph_nodes(self) -> tuple[GraphNode, ...]:
        """Return the active sidecar's upper-graph domain nodes when viewing a `sidecar-*` run."""
        proj = self.snapshot.sidecar_projection
        if proj is None:
            return ()
        if proj.family == "knowledge":
            return proj.knowledge_nodes
        if proj.family == "checker":
            return proj.checker_nodes
        return proj.watchdog_nodes

    def selected_exploration_item(self, selected: GraphNode | None) -> ExplorationItem | None:
        """Return the selected `ExplorationItem` (including `CheckerVerdictNode.item`), or `None`."""
        if isinstance(selected, ExplorationItem):
            return selected
        if isinstance(selected, CheckerVerdictNode):
            return selected.item
        return None

    def selected_watchdog_report(self, selected: GraphNode | None) -> Path | None:
        """Return the selected Watchdog or standalone Checker report `Path`, or `None`."""
        if isinstance(selected, Path):
            return selected
        if isinstance(selected, WatchdogAuditNode):
            return selected.report_path
        if isinstance(selected, CheckerVerdictNode) and selected.report_path is not None:
            return selected.report_path
        proj = self.snapshot.sidecar_projection
        if proj is not None and proj.family == "checker" and self.snapshot.report_paths:
            return self.snapshot.report_paths[-1]
        return None

    def resolve_item_record_path(self, item: ExplorationItem) -> tuple[Path, Path] | None:
        """Return off-thread precomputed `(record_path, root_dir)` for `item` with zero disk I/O."""
        if item.exploration_id is None:
            return None
        return self.snapshot.item_record_paths.get(item.exploration_id)

    def resolve_selection(
        self,
        current: GraphNode | None,
        requested: GraphNode | None = None,
    ) -> GraphNode | None:
        """Reconcile the active selection against the latest snapshot without losing node continuity.

        Handles sidecar views (`knowledge`, `checker`, `watchdog`), provisional card promotion to a
        registered `ExplorationItem`, Watchdog report paths, and deterministic fallback ordering.
        """
        candidate = current if requested is None else requested
        proj = self.snapshot.sidecar_projection
        if proj is not None:
            return _resolve_sidecar_selection(proj.family, self.sidecar_graph_nodes(), candidate)
        return _resolve_exploration_selection(
            items=self.snapshot.items,
            provisional=self.provisional_nodes,
            report_paths=self.snapshot.report_paths,
            candidate=candidate,
        )

    def node_visual(self, item: ExplorationItem) -> NodeVisualState:
        """Return the current snapshot's single-owner `NodeVisualState` for `item` in O(1)."""
        if item.exploration_id is not None and (
            cached := self._node_visuals_by_id.get(item.exploration_id)
        ):
            return cached
        return self.snapshot.node_projection.visual_for(
            item,
            team_snapshot=self.snapshot.team_snapshot,
            phase_timing_context=self.snapshot.phase_timing_context,
            session_progress=self.snapshot.session_progress,
            baselines=self.effective_baselines,
            items_by_id=self.effective_items_by_id,
        )

    def status_bucket_label(self, status: DisplayStatus) -> str:
        """Return localized summary bucket text (`Exploring (Paused)`, `Mature`) for `status`."""
        return self.snapshot.node_projection.status_label_for_key(status)

    def status_phase_label(self, status: DisplayStatus, language: UiLanguage) -> str:
        """Return localized phase badge text uniformly across task workflows and meta-workflows."""
        return translate(STATUS_STYLES[status][0], language)

    def live_active_seconds(self, *, now_epoch: float | None = None) -> float | None:
        """Return a smooth monotonic 1-second active session clock while running, or static active time."""
        snap = self.snapshot
        return self._live_clock.resolve(
            show_live_progress=self.show_live_progress,
            workflow_state=snap.workflow_state,
            context=snap.phase_timing_context,
            fallback_active_seconds=snap.usage_summary.active_seconds,
            has_running_member_turns=any(
                m.state == "running" and m.turn_started_at_seconds is not None
                for m in snap.team_snapshot.members
            ),
            now_epoch=now_epoch,
        )

    def resolve_item_phase_timings(
        self,
        item: ExplorationItem | None,
        *,
        status: DisplayStatus | None = None,
        subphase: str | None = None,
        now_epoch: float | None = None,
    ) -> NodePhaseTimings:
        """Resolve single-owner `NodePhaseTimings` for `item` against the current session clock."""
        if item is None:
            return NodePhaseTimings()
        vis = self.node_visual(item)
        resolved_status = vis.status if status is None else status
        resolved_subphase = vis.subphase if subphase is None else subphase
        current_epoch = time.time() if now_epoch is None else now_epoch
        return resolve_node_phase_timings(
            item,
            status=resolved_status,
            subphase=resolved_subphase,
            inactive=bool(vis.inactive_label),
            show_live_progress=self.show_live_progress,
            live_active_seconds=self.live_active_seconds(now_epoch=current_epoch),
            now_epoch=current_epoch,
            context=self.snapshot.phase_timing_context,
        )

    def resolve_provisional_timing(
        self,
        node: ProvisionalNode,
        *,
        now_epoch: float | None = None,
    ) -> tuple[int, bool]:
        """Resolve `(elapsed_seconds, has_elapsed)` for `node` on the pause-excluded active clock."""
        current_epoch = time.time() if now_epoch is None else now_epoch
        return resolve_provisional_elapsed_seconds(
            node.turn_started_at_seconds,
            workgroup=node.workgroup,
            agent=node.agent,
            step=node.step,
            show_live_progress=self.show_live_progress,
            live_active_seconds=self.live_active_seconds(now_epoch=current_epoch),
            context=self.snapshot.phase_timing_context,
        )

    def active_nodes_timing_signature(
        self,
        *,
        include_minutes: bool,
        now_epoch: float | None = None,
    ) -> tuple[tuple[object, ...], ...]:
        """Return in-flight node status and timing signatures for deduplicated UI render caches."""
        current_epoch = time.time() if now_epoch is None else now_epoch
        return build_active_nodes_timing_signature(
            self.snapshot.items,
            self.snapshot.node_projection,
            phase_timing_context=self.snapshot.phase_timing_context,
            show_live_progress=self.show_live_progress,
            live_active_seconds=self.live_active_seconds(now_epoch=current_epoch),
            now_epoch=current_epoch,
            include_minutes=include_minutes,
        )

    def current_pause_diagnostic(self) -> PauseDiagnostic | None:
        """Return off-thread polled localized pause/stop diagnosis for the currently viewed session."""
        return self.snapshot.pause_diagnostic

    def root_pause_diagnostic(self) -> PauseDiagnostic | None:
        """Return off-thread polled localized pause/stop diagnosis for the root session."""
        return (
            self.snapshot.pause_diagnostic
            if self.is_root_view
            else self.snapshot.root_pause_diagnostic
        )

    def sidebar_budget_attention(
        self,
        resolution: PauseAlertResolution | None = None,
    ) -> str:
        """Return sidebar attention tag (`'auth'`, `'ready'`, `'action'`, or `''`) for `账号与预算`."""
        from forersi.ui.tui.work_progress.session.pause_recovery import (
            resolve_sidebar_budget_attention,
        )

        resolved = self.snapshot.pause_alerts if resolution is None else resolution
        team = self.snapshot.team_snapshot
        return resolve_sidebar_budget_attention(
            root_diag=self.root_pause_diagnostic(),
            child_diag=resolved.child_target.diagnostic
            if resolved.child_target is not None
            else None,
            quota_notices=team.quota_notices if self.show_live_progress else (),
            oauth_pools=team.oauth_pools if self.show_live_progress else (),
        )

    def base_graph_tab_label(self) -> str:
        """Return the base English tab title for the leftmost upper graph tab."""
        proj = self.snapshot.sidecar_projection
        if proj is not None:
            return {
                "knowledge": "Knowledge graph",
                "checker": "Review verdicts",
                "watchdog": "Oversight timeline",
            }[proj.family]
        if not self.snapshot.items and not self.provisional_nodes and self.snapshot.report_paths:
            return "Oversight steps"
        return "Exploration graph"

    def empty_message(self, language: UiLanguage) -> str:
        """Return the localized placeholder for an empty exploration graph or overview."""
        snap = self.snapshot
        if snap.sidecar_projection is not None:
            if snap.sidecar_projection.family == "knowledge":
                return translate("No knowledge entries yet", language)
            if snap.sidecar_projection.family == "checker":
                return translate("Waiting for candidate reviews…", language)
            return translate("Waiting for Watchdog check-in…", language)
        if self.show_live_progress and not snap.items:
            if (slots := snap.session_progress.explorer_slots) is not None:
                active, quota = slots
                if quota == 0:
                    return translate(
                        "New explorations are paused." if active else "Exploration is paused.",
                        language,
                    )
                return translate("Waiting for baseline #0 to be registered…", language)
            if not snap.task_goal and not snap.has_task_report:
                return translate("Waiting for task submission…", language)
        return translate("No explorations to display", language)


# -------------------------------------------------------------------------
# Pure selection reconciliation helpers
# -------------------------------------------------------------------------


def _resolve_sidecar_selection(
    family: str,
    sidecar_nodes: tuple[GraphNode, ...],
    candidate: GraphNode | None,
) -> GraphNode | None:
    """Preserve a valid sidecar node selection or pick the family's default focal node."""
    matched = next((node for node in sidecar_nodes if nodes_equal(node, candidate)), None)
    if matched is not None:
        return matched
    if not sidecar_nodes:
        return None
    if family == "knowledge":
        return sidecar_nodes[0]
    if family == "checker":
        return next(
            (
                node
                for node in sidecar_nodes
                if isinstance(node, CheckerVerdictNode) and node.verdict == "reviewing"
            ),
            next(
                (
                    node
                    for node in reversed(sidecar_nodes)
                    if isinstance(node, CheckerVerdictNode)
                    and node.verdict != "knowledge_verified"
                    and node.exploration_id != "0"
                ),
                sidecar_nodes[-1],
            ),
        )
    return sidecar_nodes[-1]


def _resolve_exploration_selection(
    *,
    items: tuple[ExplorationItem, ...],
    provisional: tuple[ProvisionalNode, ...],
    report_paths: tuple[Path, ...],
    candidate: GraphNode | None,
) -> GraphNode | None:
    """Reconcile DAG selection across items, promoted provisional cards, and Watchdog reports."""
    resolved: GraphNode | None = None
    if isinstance(candidate, Path) and candidate in report_paths:
        resolved = candidate
    elif isinstance(candidate, ProvisionalNode):
        matched_prov = next((p for p in provisional if nodes_equal(p, candidate)), None)
        if matched_prov is not None:
            resolved = matched_prov
        else:
            sel_root = candidate.prior_agents[0] if candidate.prior_agents else candidate.agent
            sel_prefix, sel_seat, _ = parse_member_seat_and_generation(sel_root)
            resolved = next(
                (
                    it
                    for it in reversed(items)
                    if it.exploration_id is not None
                    and not it.reused_from
                    and not it.branch_stop_reason
                    and it.status not in ("mature", "retired", "rejected")
                    and item_matches_provisional_seat(
                        it,
                        workgroup=candidate.workgroup,
                        agent=candidate.agent,
                        prefix=sel_prefix.lower(),
                        seat=sel_seat,
                    )
                ),
                None,
            )
    else:
        old_id = candidate.exploration_id if isinstance(candidate, ExplorationItem) else None
        resolved = next((item for item in items if item.exploration_id == old_id), None)
    if resolved is not None:
        return resolved
    if items:
        return items[0]
    if provisional:
        return provisional[0]
    if report_paths:
        return report_paths[-1]
    return None
