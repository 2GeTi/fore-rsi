# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Task-layer `TaskDefaultWorkflow` uniting declarative small-step state graphs, Stigmergy, and overlays.

Preserves 100% of the public Custom Workflow SDK (`docs/workflows.md`), SQLite/JSON storage schemas,
`Work progress` TUI `team_graph_metadata()`, `forersi run/attach/standby/resume/stop/--reference`,
and `<session>/runtime/.workflow-switch` with `<1ms` automatic fault rollback:

    Coordinator (submit_task)
        --> ExplorerPoolDriver (EXPLORER_STATE_GRAPH slots)
            +-- ExperimentLeaseTable (EXPERIMENTER_STATE_GRAPH workers & unit leases)
            +-- AttachedCheckerSidecar (fresh cross-family blind promotion & stop checks)
            +-- AttachedWatchdogSidecar (anomaly-triggered steer, kick_and_respawn & pool repair)
            +-> AttachedKnowledgeLiveSidecar (zero-idle-token empirical knowledge curation)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import traceback
import weakref
from collections.abc import Callable, Coroutine, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

from jinja2 import TemplateError
from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes import canonical_harness_name, find_saved_member_harnesses
from forersi.agent_runtimes.tool_mcp import AgentTool
from forersi.agent_runtimes.usage_store import (
    parse_member_seat_and_generation,
    resolve_canonical_member_target,
)
from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting import (
    BASELINE_ID,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from forersi.reporting.frontier_lineage import rank_mature_frontier_nodes
from forersi.utils.prompt_renderer import render_prompt_from_dirs
from forersi.workflow_runtimes import HandoffSection
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.codebase_hotspots import write_codebase_hotspots
from forersi.workflow_runtimes.coordinator_loop import run_resident_coordinator_loop
from forersi.workflow_runtimes.experiment_report import ExperimentReport
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.exploration_pool import (
    record_markdown as render_exploration_record_markdown,
)
from forersi.workflow_runtimes.knowledge import (
    snapshot_session_knowledge,
)
from forersi.workflow_runtimes.loader import (
    append_workflow_transition_history,
    archive_prior_session_workflow,
    evict_dynamic_workflow_package,
)
from forersi.workflow_runtimes.member_state_snapshot import build_saved_member_state_entry
from forersi.workflow_runtimes.metric_comparisons import evaluate_landmark_gaps
from forersi.workflow_runtimes.oversight_spend import resolve_effective_session_budget_and_usage
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_location import (
    PORTABLE_ACTIVE_WORKFLOW_DIR_NAME,
    PORTABLE_WORKFLOW_DIR_NAME,
    read_session_workflow_record,
    rebase_session_internal_path,
    resolve_archived_workflow_source,
    resolve_local_workflow_spec_dir,
)
from forersi.workflow_runtimes.shared_docs import (
    CODEBASE_HOTSPOTS_FILENAME,
    NETWORK_REACHABILITY_ENV_VAR,
)
from forersi.workflow_runtimes.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.skills import snapshot_session_skills
from forersi.workflow_runtimes.task import Task, TaskRevision, TaskStop
from forersi.workflow_runtimes.task_pool_workflow import (
    SESSION_RECOVERY_COALESCE_KEY,
    TaskPoolWorkflow,
    operator_intent_file_path,
    record_operator_intent,
)
from forersi.workflow_runtimes.task_state import (
    DEFAULT_IMPASSE_RESTUDY_STREAK,
    DEFAULT_KNOWLEDGE_CURATION_INTERVAL,
    DEFAULT_MAX_INFLIGHT_SYNTHESES,
    DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES,
    DEFAULT_WATCHDOG_REFLECTION_INTERVAL,
    ExplorationCadencePolicy,
    is_cadence_override_superseded,
    read_reference_landmarks,
    read_task_cadence_revisions,
)
from forersi.workflow_runtimes.turn1_briefing import (
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
    retire_unspawned_member_onto_successor_seat,
)
from forersi.workflow_runtimes.turn_errors import (
    archive_and_reset_git_workspace,
    snapshot_git_workspace_patch,
)
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.workspace_change_ledger import (
    collect_workspace_file_deltas,
    collect_workspace_numstat_lines,
    resolve_clean_parent_git_commit,
)
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
    is_git_working_tree_dirty,
    resolve_git_head,
)
from forersi.workflow_runtimes.workspace_reclamation import (
    reclaim_retired_workspaces,
)
from forersi.workflows.sidecar.checker.attach import AttachedCheckerSidecar
from forersi.workflows.sidecar.knowledge.live.attach import AttachedKnowledgeLiveSidecar
from forersi.workflows.sidecar.watchdog.attach import run_attached_watchdog_sidecar

from . import KNOWLEDGE_DIR, PROMPTS_DIR
from .checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    EXPLORERS_WORKGROUP_NAME,
    EvaluationMode,
    NextAction,
    TaskDefaultWorkflowCheckpoint,
    load_checkpoint,
    save_checkpoint,
)
from .experimenter_driver import ExperimentLeaseTable
from .explorer_driver import ExplorerPoolDriver
from .lease_teardown import (
    drain_active_experiment_leases,
    is_pid_alive,
    teardown_invalidated_node_lease,
    teardown_kicked_explorer_slot_lease,
    teardown_owner_experiment_leases,
    teardown_saved_checkpoint_leases,
)
from .overlay import (
    ACTIVE_WORKFLOW_STATE_NAME,
    HOT_SWITCH_INCOMPATIBLE_OVERRIDES,
    MAX_OVERLAY_FALLBACK_STACK,
    OVERLAY_HOOK_RUNTIME_ERRORS,
    WORKFLOW_SWITCH_REQUEST_NAME,
    WorkflowOverlay,
    WorkflowValidationError,
    compile_workflow_overlay,
    find_hot_switch_incompatible_overrides,
    normalize_team_role_allocations,
    write_active_workflow_state,
)
from .promotion_hooks import (
    DEFAULT_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS,
    MATURE_PROMOTION_HOOK_FILENAME,
    MATURE_PROMOTION_HOOK_TIMEOUT_ENV_VAR,
    MAX_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS,
    MaturePromotionHookRunner,
    execute_default_mature_promotion_hook,
)
from .state_machine import ExperimenterStep, ExplorerSlot, ExplorerStep
from .tools import CoordinatorAgent, ExperimenterAgent, ExplorerAgent

__all__ = [
    "HOT_SWITCH_INCOMPATIBLE_OVERRIDES",
    "MATURE_PROMOTION_HOOK_TIMEOUT_ENV_VAR",
    "TaskDefaultWorkflow",
    "WorkflowOverlay",
    "WorkflowValidationError",
    "find_hot_switch_incompatible_overrides",
]

OVERLAY_COMPILE_ERRORS = (
    ImportError,
    OSError,
    RuntimeError,
    SyntaxError,
    TemplateError,
    TypeError,
    ValueError,
)


class TaskDefaultWorkflow(TaskPoolWorkflow):
    """Task-layer workflow driven by declarative multi-branch small-step state graphs and Stigmergy."""

    workflow_name = "task-default"
    TARGET_PROFILE_FILENAME: ClassVar[str] = "target_profile.md"
    REFERENCE_LANDMARKS_FILENAME: ClassVar[str] = "reference_landmarks.json"
    RUNBOOK_FILENAME: ClassVar[str] = "experiment_runbook.md"
    MATURE_PROMOTION_HOOK_FILENAME: ClassVar[str] = MATURE_PROMOTION_HOOK_FILENAME
    mature_promotion_hook_default_timeout_seconds: ClassVar[float] = (
        DEFAULT_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS
    )
    mature_promotion_hook_max_timeout_seconds: ClassVar[float] = (
        MAX_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS
    )
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge: ClassVar[tuple[str | Path, ...]] = ("general",)
    knowledge_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_DIR,)
    uses_resident_coordinator: ClassVar[bool] = True
    explorer_quota_cap: int | None = None
    companion_role_names: ClassVar[frozenset[str]] = frozenset({"Checker", "Watchdog", "Knowledge"})
    required_team_role_names: ClassVar[tuple[str, ...]] = ("Explorer", "Checker")
    watchdog_preemptable_role_names: ClassVar[frozenset[str]] = frozenset(
        {
            ExplorerAgent.role_name,
            ExperimenterAgent.role_name,
        }
    )

    exploration_roles = (ExplorerAgent,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        ExplorerAgent.role_name: ExplorerAgent,
        ExperimenterAgent.role_name: ExperimenterAgent,
    }

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        self.node_overlays: dict[str, WorkflowOverlay | None] = {}
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.target_profile_path = (self.shared_directory / self.TARGET_PROFILE_FILENAME).resolve()
        self.reference_landmarks_path = (
            self.shared_directory / self.REFERENCE_LANDMARKS_FILENAME
        ).resolve()
        self.runbook_path = (self.shared_directory / self.RUNBOOK_FILENAME).resolve()
        self.checkpoint = TaskDefaultWorkflowCheckpoint()
        self.coordinator: CoordinatorAgent | None = None

        self.base_prompts_dirs = tuple(
            dict.fromkeys(
                Path(p).resolve()
                for cls in type(self).__mro__
                if issubclass(cls, TaskDefaultWorkflow)
                and cls.__module__.startswith("forersi.workflows.")
                for p in getattr(cls, "prompts_dirs", ())
            )
        ) or (PROMPTS_DIR.resolve(),)
        self.base_knowledge_roots = self.effective_knowledge_roots() or tuple(
            Path(p).resolve() for p in self.knowledge_dirs
        )

        self.explorer_quota_cap: int | None = type(self).explorer_quota_cap
        self.host_workflow: TaskDefaultWorkflow = self
        self.active_overlay: WorkflowOverlay | None = None
        self.overlay_fallback_stack: list[WorkflowOverlay] = []
        self.rolled_back_overlays: weakref.WeakSet[type[TaskDefaultWorkflow]] = weakref.WeakSet()
        self.syncing_overlay_team = False
        self.overlay_resync_task: asyncio.Task[None] | None = None

        self.watchdog_wake = asyncio.Event()
        self.watchdog_wake_reasons: list[str] = []
        self.watchdog_urgent_reasons: set[str] = set()
        self.watchdog_accountability_queue: list[tuple[str, str]] = []
        self.watchdog_sidecar_running = False
        self.promotion_hooks = MaturePromotionHookRunner(self)

        self.checker_sidecar = AttachedCheckerSidecar(
            self,
            parent_prompts_getter=self.active_prompts_dirs,
            validate_conclusion_fn=lambda item, adopted, publish, summary: (
                self.validate_conclusion_submission(
                    item,
                    action="start_new_round",
                    analysis_summary=summary,
                    adopted_conditions=adopted,
                    publish=publish,
                )
            ),
        )
        self.knowledge_live_sidecar = AttachedKnowledgeLiveSidecar(
            self,
            checker_sidecar=self.checker_sidecar,
        )
        self.experiments = ExperimentLeaseTable(self)
        self.explorers = ExplorerPoolDriver(self)
        self._active_pool_workspace_id: str | None = None
        self._pool_tasks: set[asyncio.Task[Any]] = set()
        self._pool_tasks_changed = asyncio.Event()

    # ------------------------------------------------------------------
    # Primary lifecycle entry points and offline session recovery
    # ------------------------------------------------------------------

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Coordinate startup intake, standby/resume, dynamic worker pools, and attached sidecars.

        Called by `BaseWorkflow.run()` inside the active MCP host and task group.

        Execution flow:
            restore_saved_state (if resume/standby) --> start Coordinator
                --> spawn stop/resume/.workflow-switch/report watchers + receive_task
                --> wait_until_active & TaskRevision ready --> sync hardware units & start clock
                --> run ExplorerSlot loops + Experimenter workers + Watchdog sidecar + extra workers
                --> on stop signal or worker fault: cancel workers & close Checker sidecar
                --> finalize_run_outcome() (None on confirmed completion, STOPPED on pause/stop)
        """
        if self.task.current_task is not None and not self.subworkflow_reparse_task:
            await self.apply_saved_task_quotas(self.task.current_task)
        if self.resume or self.standby:
            self.restore_saved_state()
            if self.task.current_task is not None and not self.subworkflow_reparse_task:
                await self.apply_saved_task_quotas(self.task.current_task)

        needs_operator_update = (
            bool(workspace_id)
            and self.subworkflow_pane_prefix is None
            and self.resume
            and not self.standby
            and (self.task.recorded_stop is not None or self.prior_state == WorkflowState.COMPLETED)
        )
        self.can_clear_task_stop = bool(self.resume or self.standby)

        coordinator = await self.start_coordinator_or_standby(
            CoordinatorAgent,
            workspace_id,
            saved_coordinator_name=self.checkpoint.coordinator_name,
        )
        if self.resume and (self.standby or not needs_operator_update):
            coordinator.add_to_inbox(
                self.build_resume_notice(needs_operator_update),
                coalesce_key=SESSION_RECOVERY_COALESCE_KEY,
            )

        self.subflow_tasks.create_task(self.watch_stop_requests())
        self.subflow_tasks.create_task(self.watch_resume_requests())
        self.subflow_tasks.create_task(self.watch_workflow_switches())
        self.subflow_tasks.create_task(self.publish_task_reports())
        if self.is_resident_coordinator_enabled():
            receive_task_worker = (
                self.subflow_tasks.create_task(coordinator.receive_task())
                if self.subworkflow_reparse_task
                else None
            )
            if not self.subworkflow_reparse_task:
                self.subflow_tasks.create_task(run_resident_coordinator_loop(self, coordinator))
        else:
            receive_task_worker = self.subflow_tasks.create_task(coordinator.receive_task())
        if not self.standby and needs_operator_update:
            self.subflow_tasks.create_task(self.prompt_coordinator_for_resume_decision())

        if (
            not self.standby
            and not needs_operator_update
            and (
                (self.task.current_task is not None and not self.subworkflow_reparse_task)
                or self.config.task is not None
            )
        ):
            await self.activate_from_coordinator()

        await self.wait_until_active()
        if self.shutting_down or self.stop_requested.is_set():
            if not self.was_activated and self.prior_state is not None:
                return cast("Literal[WorkflowState.STOPPED] | None", self.prior_state)
            return WorkflowState.STOPPED

        if self.subworkflow_reparse_task and receive_task_worker is not None:
            stop_task = asyncio.create_task(self.stop_requested.wait())
            try:
                await asyncio.wait(
                    {receive_task_worker, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                stop_task.cancel()
                await asyncio.gather(stop_task, return_exceptions=True)
            if receive_task_worker.done() and not receive_task_worker.cancelled():
                if (err := receive_task_worker.exception()) is not None:
                    raise err
                self.subworkflow_reparse_task = False
                if self.is_resident_coordinator_enabled():
                    self.subflow_tasks.create_task(run_resident_coordinator_loop(self, coordinator))

        revision = self.task.current_task or await self.task.wait_for_revision()
        if revision is None or self.shutting_down or self.stop_requested.is_set():
            return WorkflowState.STOPPED

        self.was_activated = True
        self.can_clear_task_stop = False
        if not self.subworkflow_reparse_task:
            await self.apply_saved_task_quotas(revision)
        self.experiments.sync_units_from_revision()
        self.sync_exploration_policy_from_revision()
        self._reconcile_unspawned_pool_quotas()
        await self._ensure_codebase_hotspots_if_ready()
        self.task.start_clock()
        self.save_checkpoint()
        self.request_report_refresh()

        self._active_pool_workspace_id = workspace_id
        self._pool_tasks.clear()
        self._pool_tasks_changed.clear()
        self.ensure_worker_pool_capacity()
        self.publish_agent_states()
        await sync_workflow_sidebar_panes(self)
        await self.checker_sidecar.ensure_ready_if_enabled(revision)
        self.spawn_pool_worker_task(run_attached_watchdog_sidecar(self))
        self.spawn_pool_worker_task(self.knowledge_live_sidecar.run())
        for extra_coro in self.extra_subflow_workers(workspace_id, revision):
            self.spawn_pool_worker_task(extra_coro)

        stop_waiter = asyncio.create_task(
            self.wait_for_first_signal(
                self.task.wait_for_stop(),
                self.stop_requested.wait(),
            )
        )
        try:
            while not stop_waiter.done() and self._pool_tasks:
                self._pool_tasks_changed.clear()
                change_waiter = asyncio.create_task(self._pool_tasks_changed.wait())
                try:
                    done, _ = await asyncio.wait(
                        {*tuple(self._pool_tasks), stop_waiter, change_waiter},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    if not change_waiter.done():
                        change_waiter.cancel()
                        await asyncio.gather(change_waiter, return_exceptions=True)
                for finished in done:
                    if finished in (stop_waiter, change_waiter):
                        continue
                    self._pool_tasks.discard(finished)
                    if (
                        not finished.cancelled()
                        and (worker_err := finished.exception()) is not None
                    ):
                        raise worker_err
                if self.should_stop_execution():
                    break
        finally:
            self._active_pool_workspace_id = None
            stop_waiter.cancel()
            active_exc = sys.exc_info()[1]
            if active_exc is not None:
                self.pausing_on_shutdown = True
            active_handles = tuple(self._pool_tasks)
            self._pool_tasks.clear()
            self.explorers.clear_slot_tasks()
            wave_handles = self.experiments.clear_worker_tasks()
            for task_handle in (*active_handles, *wave_handles):
                if not task_handle.done():
                    task_handle.cancel()
            await asyncio.gather(
                stop_waiter, *active_handles, *wave_handles, return_exceptions=True
            )
            cancelled_hard_stop = (
                isinstance(active_exc, asyncio.CancelledError) and not self.standby
            )
            task_stop = self.task.recorded_stop
            is_terminal_stop = (
                task_stop is not None and not task_stop.is_budget_limit
            ) or cancelled_hard_stop
            if self.experiments.active_leases and is_terminal_stop:
                stop_reason = (
                    f"Workflow finalized ({task_stop.cause}): {task_stop.reason}"
                    if task_stop is not None and not task_stop.is_budget_limit
                    else (task_stop.reason if task_stop is not None else "Workflow host terminated")
                )
                await drain_active_experiment_leases(
                    self.experiments,
                    reason=stop_reason,
                    requeue=task_stop is None or task_stop.is_budget_limit,
                )
            await self.promotion_hooks.drain()
            await self.experiments.deterministic.drain_settlements()
            concluding_completed = self.is_concluding_as_completed(active_exc)
            await self.knowledge_live_sidecar.close(completed=concluding_completed)
            await self.checker_sidecar.close(completed=concluding_completed)

        return await self.finalize_run_outcome()

    def refresh_codebase_hotspots(self) -> Path | None:
        """Refresh `shared/codebase_hotspots.md` from the top-ranked `mature` frontier checkout (or `#0`)."""
        pool_items = self.exploration_pool.list()
        ranked_mature = rank_mature_frontier_nodes(pool_items, include_baseline=True)
        source_ws = next(
            (
                Path(it.code_workspace_path)
                for it in ranked_mature
                if it.code_workspace_path and Path(it.code_workspace_path).is_dir()
            ),
            None,
        )
        if source_ws is None:
            with suppress(FileNotFoundError):
                base_it = self.exploration_pool.get(BASELINE_ID)
                if base_it.code_workspace_path and Path(base_it.code_workspace_path).is_dir():
                    source_ws = Path(base_it.code_workspace_path)
        if source_ws is None:
            return None
        return write_codebase_hotspots(source_ws, self.shared_directory)

    async def _ensure_codebase_hotspots_if_ready(self) -> None:
        """Populate `shared/codebase_hotspots.md` on activation/resume when a baseline checkout exists."""
        if (
            self.shared_directory / CODEBASE_HOTSPOTS_FILENAME
        ).is_file() or not self.has_baseline_item():
            return
        await asyncio.to_thread(self.refresh_codebase_hotspots)

    async def finalize_run_outcome(self) -> Literal[WorkflowState.STOPPED] | None:
        """Settle terminal stop vs resumable pause vs natural completion on exit."""
        task_stop = self.task.recorded_stop
        if task_stop is None:
            self.save_checkpoint()
            self.report_outcome = (
                self.operator_pause_reason
                or "Workflow paused before completion. Run `forersi resume` to continue."
            )
            return WorkflowState.STOPPED

        if task_stop.is_budget_limit:
            self.save_checkpoint()
            self.report_outcome = task_stop.reason
            return WorkflowState.STOPPED

        reason = task_stop.reason
        await drain_active_experiment_leases(
            self.experiments,
            reason=f"Workflow finalized ({task_stop.cause}): {reason}",
            requeue=False,
        )
        for active_eid, active_lease in list(self.experiments.active_leases.items()):
            if not active_lease.interrupted:
                self.experiments.active_leases.pop(active_eid, None)
        self.experiments.fifo_queue.clear()
        for item in self.exploration_pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                baseline_ok = item.exploration_id == BASELINE_ID and (
                    not item.experiment_spec or any(m.status == "valid" for m in item.measurements)
                )
                self.exploration_pool.update(
                    item.exploration_id,
                    status="mature" if baseline_ok else "retired",
                    branch_stop_reason=reason,
                )
        self.workgroups.clear_pending_inboxes()
        await asyncio.to_thread(
            reclaim_retired_workspaces,
            self.exploration_pool,
            self.workspaces_directory,
            shared_cache=self.shared_cache,
        )
        self.save_checkpoint()
        self.report_outcome = f"{reason}\n\n{task_stop.evidence}" if task_stop.evidence else reason
        return WorkflowState.STOPPED if task_stop.cause == "operator" else None

    async def close_workflow(self) -> None:
        """Close `Task` submission intake, wake pool monitors, and drain overlay/hook tasks."""
        await super().close_workflow()
        if self.overlay_resync_task is not None and not self.overlay_resync_task.done():
            self.overlay_resync_task.cancel()
            await asyncio.gather(self.overlay_resync_task, return_exceptions=True)
        self.overlay_resync_task = None
        await self.promotion_hooks.drain(force_cancel=True)

    @classmethod
    def validate_saved_session(cls, session_directory: Path) -> None:
        """Verify base session stores and `TaskDefaultWorkflowCheckpoint` compatibility."""
        super().validate_saved_session(session_directory)
        try:
            load_checkpoint(session_directory)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(
                f"Session {session_directory.name!r} uses an incompatible or corrupted saved format "
                f"({error}); delete it with 'forersi delete --session {session_directory.name}'."
            ) from error

    @classmethod
    async def cleanup_stopped_session_resources(
        cls,
        session_directory: Path,
        *,
        reason: str,
        retire: bool = False,
    ) -> None:
        """Tear down persisted `checkpoint.json` hardware experiment leases on explicit stop or delete."""
        await teardown_saved_checkpoint_leases(
            session_directory,
            reason=reason,
            retire=retire,
        )

    @classmethod
    async def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize an already-paused session offline from `forersi stop` or the UI."""
        task = Task(session_directory, auto_start_clock=False)
        if task.current_task is None:
            return
        stop = task.record_operator_stop(reason.strip())
        pool = ExplorationPool(
            session_directory,
            elapsed_clock=lambda: task.elapsed_seconds,
        )
        pool.clear_open_active_work_spans()
        for item in pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                baseline_ok = item.exploration_id == BASELINE_ID and (
                    not item.experiment_spec or any(m.status == "valid" for m in item.measurements)
                )
                pool.update(
                    item.exploration_id,
                    status="mature" if baseline_ok else "retired",
                    branch_stop_reason=stop.reason,
                )
        await cls.cleanup_stopped_session_resources(
            session_directory,
            reason=f"Workflow finalized (operator): {stop.reason}",
            retire=True,
        )
        ckpt = load_checkpoint(session_directory)
        ckpt.pending_agent_inboxes.clear()
        save_checkpoint(session_directory, ckpt)
        await asyncio.to_thread(
            cls.finalize_stopped_pool_artifacts,
            session_directory,
            pool,
            task.current_task.task_submission.goal,
            stop.reason,
        )

    # ------------------------------------------------------------------
    # Read-only session, quota, TUI, telemetry, and briefing queries
    # ------------------------------------------------------------------

    @staticmethod
    def workflow_switch_request_path(session_directory: Path) -> Path:
        """Return `<session>/runtime/.workflow-switch`."""
        return WorkflowRunner.runtime_directory(session_directory) / WORKFLOW_SWITCH_REQUEST_NAME

    def active_workflow_state_path(self) -> Path:
        """Return `<session>/runtime/active_workflow.json`."""
        return WorkflowRunner.runtime_directory(self.session_directory) / ACTIVE_WORKFLOW_STATE_NAME

    @property
    def active_pool_workspace_id(self) -> str | None:
        """Return `workspace_id` while the active worker pool is running inside `run_workflow`."""
        return self._active_pool_workspace_id

    def spawn_pool_worker_task(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        """Register and wake supervision on a worker coroutine inside `run_workflow`'s live task pool."""
        task_handle = asyncio.create_task(coro)
        self._pool_tasks.add(task_handle)
        self._pool_tasks_changed.set()
        return task_handle

    def ensure_worker_pool_capacity(self) -> None:
        """Align `ExplorerSlot` and `Experimenter` worker coroutines with current authorized capacities."""
        self.explorers.ensure_slot_capacity(self.authorized_explorer_slots())
        self.experiments.ensure_worker_capacity(self.authorized_experimenter_slots())

    def should_stop_execution(self) -> bool:
        """Return `True` when shutdown, operator pause, or a terminal `TaskStop` has latched."""
        return self.shutting_down or self.stop_requested.is_set() or self.task.should_stop

    def has_baseline_item(self) -> bool:
        """Return `True` when `#0` exists in `ExplorationPool`."""
        try:
            self.exploration_pool.get(BASELINE_ID)
            return True
        except FileNotFoundError:
            return False

    def is_baseline_workspace_unmodified(self, item: ExplorationItem) -> bool:
        """Return `True` when `#0` checkout has zero post-snapshot or candidate code modifications."""
        if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
            return False
        ws_path = Path(item.code_workspace_path).resolve()
        current_fp = compute_workspace_fingerprint(ws_path)
        if (
            item.submitted_workspace_fingerprint
            and current_fp != item.submitted_workspace_fingerprint
        ):
            return False
        if (
            item.verified_workspace_fingerprint
            and current_fp != item.verified_workspace_fingerprint
        ):
            return False

        record = read_session_workflow_record(self.session_directory) or {}
        raw_wd = record.get("working_directory")
        root_wd = (
            Path(raw_wd.strip()).expanduser().resolve()
            if isinstance(raw_wd, str)
            and raw_wd.strip()
            and Path(raw_wd.strip()).expanduser().is_dir()
            else self.agent_working_directory
        )
        if (ws_path / ".git").exists():
            if is_git_working_tree_dirty(ws_path):
                return False
            if (
                root_wd is not None
                and root_wd.is_dir()
                and root_wd != ws_path
                and not root_wd.is_relative_to(self.session_directory.resolve())
                and resolve_clean_parent_git_commit(
                    ws_path,
                    baseline_workspace_path=root_wd,
                    baseline_fingerprint=None,
                )
                is not None
            ):
                return (
                    len(collect_workspace_file_deltas(ws_path, baseline_workspace_path=root_wd))
                    == 0
                )
            return True

        if (
            root_wd is not None
            and root_wd.is_dir()
            and root_wd != ws_path
            and not root_wd.is_relative_to(self.session_directory.resolve())
        ):
            return len(collect_workspace_file_deltas(ws_path, baseline_workspace_path=root_wd)) == 0
        return False

    def _current_target_profile_sha256(self) -> str:
        """Return the SHA-256 hex digest of `shared/target_profile.md`, or `''` if absent/empty."""
        if not self.target_profile_path.is_file():
            return ""
        with suppress(OSError):
            raw = self.target_profile_path.read_bytes()
            if raw.strip():
                return hashlib.sha256(raw).hexdigest()
        return ""

    def record_baseline_measured_profile_digest(self) -> None:
        """Snapshot `shared/target_profile.md`'s digest when `#0` measurement lands on disk."""
        if self.checkpoint.target_profile_baseline_calibrated:
            return
        self.checkpoint.baseline_measured_profile_sha256 = self._current_target_profile_sha256()

    def refresh_baseline_profile_calibration(self) -> bool:
        """Latch `target_profile_baseline_calibrated` once `target_profile.md` is written or updated after `#0` is measured."""
        if self.checkpoint.target_profile_baseline_calibrated:
            return True
        if self.checkpoint.baseline_measured_profile_sha256 is None:
            return False
        current_sha = self._current_target_profile_sha256()
        if current_sha and current_sha != self.checkpoint.baseline_measured_profile_sha256:
            self.checkpoint.target_profile_baseline_calibrated = True
            return True
        return False

    def has_team_experimenter(self) -> bool:
        """Return `True` when `Experimenter` holds active quota in the current `TaskRevision`."""
        rev = self.task.current_task
        if rev is None:
            return True
        eff = self.effective_team_roles(rev.task_submission.agent_team.roles)
        return any(a.quota != 0 for a in eff.get(ExperimenterAgent.role_name, ()))

    def authorized_explorer_slots(self) -> int:
        """Return the operator-authorized maximum concurrent `Explorer` count (`>= 1`)."""
        raw_cap = self.agent_scheduler.max_role_slots(ExplorerAgent)
        cap = 4 if raw_cap is None else max(1, int(raw_cap))
        if self.explorer_quota_cap is not None:
            cap = min(cap, max(1, int(self.explorer_quota_cap)))
        return cap

    def authorized_experimenter_slots(self) -> int:
        """Return the operator-authorized maximum concurrent `Experimenter` count."""
        if not self.has_team_experimenter():
            return 0
        raw_cap = self.agent_scheduler.max_concurrent_role(ExperimenterAgent)
        return (
            max(1, len(self.experiments.resource_units))
            if raw_cap == "unlimited"
            else max(1, int(raw_cap))
        )

    def remaining_budget_ratio(self) -> float | None:
        """Return the tightest remaining `(time, token, cost)` ratio in `[0.0, 1.0]`, or `None` if unbounded."""
        eff = resolve_effective_session_budget_and_usage(
            self.session_directory,
            own_usage=self.cached_usage_summary,
            active_seconds=self.task.elapsed_seconds,
        )
        budgets = eff.budgets
        combined = eff.combined_usage.total
        ratios: list[float] = []
        if budgets.time_budget and budgets.time_budget > 0:
            ratios.append(
                max(0.0, 1.0 - (eff.effective_elapsed_seconds / float(budgets.time_budget)))
            )
        if budgets.token_budget and budgets.token_budget > 0:
            ratios.append(max(0.0, 1.0 - (combined.total_tokens / float(budgets.token_budget))))
        if budgets.cost_budget and budgets.cost_budget > 0:
            ratios.append(max(0.0, 1.0 - (combined.cost_usd / float(budgets.cost_budget))))
        return min(ratios) if ratios else None

    def effective_exploration_policy(self) -> ExplorationCadencePolicy:
        """Resolve active synthesis concurrency, merge spacing, impasse-restudy, and knowledge thresholds."""
        rev = self.task.current_task
        constraints = rev.task_submission.constraints if rev is not None else None
        base_max = (
            int(constraints.max_inflight_syntheses)
            if constraints is not None
            else DEFAULT_MAX_INFLIGHT_SYNTHESES
        )
        base_gap = (
            int(constraints.min_non_merge_nodes_between_syntheses)
            if constraints is not None
            else DEFAULT_MIN_NON_MERGE_NODES_BETWEEN_SYNTHESES
        )
        base_streak = (
            int(constraints.impasse_restudy_streak)
            if constraints is not None
            else DEFAULT_IMPASSE_RESTUDY_STREAK
        )
        base_kb = (
            int(constraints.knowledge_curation_interval)
            if (constraints is not None and constraints.knowledge_curation_interval is not None)
            else max(DEFAULT_KNOWLEDGE_CURATION_INTERVAL, self.authorized_explorer_slots())
        )
        base_wd = (
            int(constraints.watchdog_reflection_interval)
            if constraints is not None
            else DEFAULT_WATCHDOG_REFLECTION_INTERVAL
        )
        ovr_max = self.checkpoint.max_inflight_syntheses_override
        ovr_gap = self.checkpoint.min_non_merge_nodes_between_syntheses_override
        ovr_streak = self.checkpoint.impasse_restudy_streak_override
        ovr_kb = self.checkpoint.knowledge_curation_interval_override
        ovr_wd = self.checkpoint.watchdog_reflection_interval_override
        eff_max = max(0, int(ovr_max)) if ovr_max is not None else max(0, base_max)
        eff_gap = max(0, int(ovr_gap)) if ovr_gap is not None else max(0, base_gap)
        eff_streak = max(1, int(ovr_streak)) if ovr_streak is not None else max(1, base_streak)
        eff_kb = max(0, int(ovr_kb)) if ovr_kb is not None else max(0, base_kb)
        eff_wd = max(0, int(ovr_wd)) if ovr_wd is not None else max(0, base_wd)
        has_overrides = (
            (ovr_max is not None and eff_max != base_max)
            or (ovr_gap is not None and eff_gap != base_gap)
            or (ovr_streak is not None and eff_streak != base_streak)
            or (ovr_kb is not None and eff_kb != base_kb)
            or (ovr_wd is not None and eff_wd != base_wd)
        )
        return ExplorationCadencePolicy(
            max_inflight_syntheses=eff_max,
            min_non_merge_nodes_between_syntheses=eff_gap,
            impasse_restudy_streak=eff_streak,
            knowledge_curation_interval=eff_kb,
            watchdog_reflection_interval=eff_wd,
            has_overrides=has_overrides,
        )

    def sync_exploration_policy_from_revision(
        self,
        *,
        previous: TaskRevision | None = None,
        current: TaskRevision | None = None,
    ) -> None:
        """Preserve Watchdog cadence overrides across unrelated revisions while yielding to explicit `TaskConstraints` edits."""
        rev = current or self.task.current_task
        if rev is None:
            return
        ckpt = self.checkpoint
        has_any_override = (
            ckpt.max_inflight_syntheses_override is not None
            or ckpt.min_non_merge_nodes_between_syntheses_override is not None
            or ckpt.impasse_restudy_streak_override is not None
            or ckpt.knowledge_curation_interval_override is not None
            or ckpt.watchdog_reflection_interval_override is not None
        )
        if not has_any_override:
            ckpt.exploration_policy_revision = 0
            return

        policy_rev = int(ckpt.exploration_policy_revision or 0)
        recorded_rev = (
            next(
                (
                    candidate
                    for candidate in self.task.task_revisions
                    if candidate.revision_number == policy_rev
                ),
                previous,
            )
            if policy_rev > 0
            else previous
        )
        recorded_c = recorded_rev.task_submission.constraints if recorded_rev is not None else None
        curr_c = rev.task_submission.constraints
        explicit_revs = read_task_cadence_revisions(self.session_directory)
        eff_policy_rev = (
            policy_rev
            if policy_rev > 0
            else (previous.revision_number if previous is not None else 0)
        )
        if is_cadence_override_superseded(
            "max_inflight_syntheses",
            policy_revision=eff_policy_rev,
            latest_revision=rev.revision_number,
            current_value=curr_c.max_inflight_syntheses,
            recorded_value=recorded_c.max_inflight_syntheses if recorded_c is not None else None,
            explicit_cadence_revisions=explicit_revs,
        ):
            ckpt.max_inflight_syntheses_override = None
        if is_cadence_override_superseded(
            "min_non_merge_nodes_between_syntheses",
            policy_revision=eff_policy_rev,
            latest_revision=rev.revision_number,
            current_value=curr_c.min_non_merge_nodes_between_syntheses,
            recorded_value=(
                recorded_c.min_non_merge_nodes_between_syntheses if recorded_c is not None else None
            ),
            explicit_cadence_revisions=explicit_revs,
        ):
            ckpt.min_non_merge_nodes_between_syntheses_override = None
        if is_cadence_override_superseded(
            "impasse_restudy_streak",
            policy_revision=eff_policy_rev,
            latest_revision=rev.revision_number,
            current_value=curr_c.impasse_restudy_streak,
            recorded_value=recorded_c.impasse_restudy_streak if recorded_c is not None else None,
            explicit_cadence_revisions=explicit_revs,
        ):
            ckpt.impasse_restudy_streak_override = None
        if is_cadence_override_superseded(
            "knowledge_curation_interval",
            policy_revision=eff_policy_rev,
            latest_revision=rev.revision_number,
            current_value=curr_c.knowledge_curation_interval,
            recorded_value=(
                recorded_c.knowledge_curation_interval if recorded_c is not None else None
            ),
            explicit_cadence_revisions=explicit_revs,
            has_recorded_revision=recorded_c is not None,
        ):
            ckpt.knowledge_curation_interval_override = None
        if is_cadence_override_superseded(
            "watchdog_reflection_interval",
            policy_revision=eff_policy_rev,
            latest_revision=rev.revision_number,
            current_value=curr_c.watchdog_reflection_interval,
            recorded_value=(
                recorded_c.watchdog_reflection_interval if recorded_c is not None else None
            ),
            explicit_cadence_revisions=explicit_revs,
        ):
            ckpt.watchdog_reflection_interval_override = None

        still_has_override = (
            ckpt.max_inflight_syntheses_override is not None
            or ckpt.min_non_merge_nodes_between_syntheses_override is not None
            or ckpt.impasse_restudy_streak_override is not None
            or ckpt.knowledge_curation_interval_override is not None
            or ckpt.watchdog_reflection_interval_override is not None
        )
        ckpt.exploration_policy_revision = rev.revision_number if still_has_override else 0

    def apply_watchdog_exploration_policy(
        self,
        *,
        max_inflight_syntheses: int | None = None,
        min_non_merge_nodes_between_syntheses: int | None = None,
        impasse_restudy_streak: int | None = None,
        knowledge_curation_interval: int | None = None,
        watchdog_reflection_interval: int | None = None,
    ) -> dict[str, int]:
        """Atomically persist Watchdog-tuned synthesis, restudy, knowledge, and reflection cadence overrides."""
        applied: dict[str, int] = {}
        if max_inflight_syntheses is not None:
            clean_max = max(0, int(max_inflight_syntheses))
            self.checkpoint.max_inflight_syntheses_override = clean_max
            applied["max_inflight_syntheses"] = clean_max
        if min_non_merge_nodes_between_syntheses is not None:
            clean_gap = max(0, int(min_non_merge_nodes_between_syntheses))
            self.checkpoint.min_non_merge_nodes_between_syntheses_override = clean_gap
            applied["min_non_merge_nodes_between_syntheses"] = clean_gap
        if impasse_restudy_streak is not None:
            clean_streak = max(1, int(impasse_restudy_streak))
            self.checkpoint.impasse_restudy_streak_override = clean_streak
            applied["impasse_restudy_streak"] = clean_streak
        if knowledge_curation_interval is not None:
            clean_kb = max(0, int(knowledge_curation_interval))
            self.checkpoint.knowledge_curation_interval_override = clean_kb
            applied["knowledge_curation_interval"] = clean_kb
        if watchdog_reflection_interval is not None:
            clean_wd = max(0, int(watchdog_reflection_interval))
            self.checkpoint.watchdog_reflection_interval_override = clean_wd
            applied["watchdog_reflection_interval"] = clean_wd
        if not applied:
            return {}
        rev = self.task.current_task
        self.checkpoint.exploration_policy_revision = rev.revision_number if rev is not None else 1
        self.save_checkpoint()
        if "knowledge_curation_interval" in applied:
            self.notify_knowledge_curation_progress()
        self.explorers.wake_all()
        self.request_report_refresh()
        return applied

    def notify_knowledge_curation_progress(self) -> None:
        """Wake `AttachedKnowledgeLiveSidecar` to check settled nodes and bounded scouting triggers."""
        if not self.shutting_down:
            self.knowledge_live_sidecar.notify_progress()

    def request_knowledge_curation_flush(
        self,
        *,
        reason: str = "",
        scout_focus: str | None = None,
        flush_unsettled_batch: bool = True,
    ) -> None:
        """Request an immediate `AttachedKnowledgeLiveSidecar` curation flush and/or blind-spot scout."""
        _ = reason
        if self.shutting_down:
            return
        if flush_unsettled_batch:
            self.knowledge_live_sidecar.request_flush(scout_focus=scout_focus)
        elif scout_focus and scout_focus.strip():
            self.knowledge_live_sidecar.request_scout(scout_focus)

    def _iter_active_saved_member_specs(
        self,
    ) -> list[tuple[str, str, str, str, str | None, tuple[str, ...]]]:
        """Collect `(workgroup, agent_name, role_name, live_state, step, item_ids)` across active slots."""
        specs: list[tuple[str, str, str, str, str | None, tuple[str, ...]]] = []
        seen: set[tuple[str, str]] = set()
        if self.explorers.slots:
            desired_exp_slots = (
                self.explorers.desired_active_slots() if self.task.current_task is not None else 0
            )
            for slot in tuple(self.explorers.slots):
                if slot.agent is not None:
                    if slot.agent.state in (AgentState.RETIRED, AgentState.FAILED):
                        continue
                    explorer_name = slot.agent.agent_name
                else:
                    is_active_logical = (
                        bool(slot.saved_agent_name)
                        or slot.active_item_id is not None
                        or slot.slot_index < desired_exp_slots
                        or self.explorers.primary_study_owner_slot == slot.slot_index
                        or self.explorers.baseline_claim_owner_slot == slot.slot_index
                    )
                    if not is_active_logical:
                        continue
                    explorer_name = self.explorers.resolve_slot_seat_name(
                        slot.slot_index,
                        slot.saved_agent_name,
                    )
                pair = (EXPLORERS_WORKGROUP_NAME, explorer_name)
                if pair in seen:
                    continue
                seen.add(pair)
                step_val = str(slot.state)
                is_waiting = slot.is_waiting_externally
                live_state = "waiting" if is_waiting else "sleeping"
                item_ids = (slot.active_item_id,) if slot.active_item_id else ()
                specs.append(
                    (
                        EXPLORERS_WORKGROUP_NAME,
                        explorer_name,
                        ExplorerAgent.role_name,
                        live_state,
                        step_val if is_waiting else None,
                        item_ids,
                    )
                )
        else:
            desired_exp_slots = (
                self.explorers.desired_active_slots() if self.task.current_task is not None else 0
            )
            saved_slots = list(self.checkpoint.explorer_pool_slots)
            for idx, saved in enumerate(saved_slots):
                if saved.dormant and saved.item_id is None and idx >= desired_exp_slots:
                    continue
                explorer_name = self.explorers.resolve_slot_seat_name(idx, saved.explorer_name)
                if not explorer_name:
                    continue
                pair = (EXPLORERS_WORKGROUP_NAME, explorer_name)
                if pair in seen:
                    continue
                seen.add(pair)
                is_waiting = ExplorerSlot.is_checkpoint_waiting_externally(
                    saved.step_state, saved.item_id
                )
                live_state = "waiting" if is_waiting else "sleeping"
                item_ids = (saved.item_id,) if saved.item_id else ()
                specs.append(
                    (
                        EXPLORERS_WORKGROUP_NAME,
                        explorer_name,
                        ExplorerAgent.role_name,
                        live_state,
                        saved.step_state if is_waiting else None,
                        item_ids,
                    )
                )
            for idx in range(len(saved_slots), desired_exp_slots):
                explorer_name = self.explorers.resolve_slot_seat_name(idx)
                pair = (EXPLORERS_WORKGROUP_NAME, explorer_name)
                if pair in seen:
                    continue
                seen.add(pair)
                specs.append(
                    (
                        EXPLORERS_WORKGROUP_NAME,
                        explorer_name,
                        ExplorerAgent.role_name,
                        "sleeping",
                        None,
                        (),
                    )
                )

        if self.has_team_experimenter() or bool(self.experiments.active_leases):
            exp_names = self.experiments.active_slot_agent_names() or list(
                self.checkpoint.experimenter_pool_agents
            )
            desired_exp = max(1, self.authorized_experimenter_slots())
            for idx, exp_name in enumerate(exp_names):
                if not exp_name:
                    continue
                pair = (EXPERIMENTERS_WORKGROUP_NAME, exp_name)
                if pair in seen:
                    continue
                seen.add(pair)
                if self.experiments.active_leases:
                    owned_ids = tuple(
                        self.experiments.owned_lease_ids_for_worker(
                            idx,
                            None,
                            desired_workers=desired_exp,
                        )
                    )
                else:
                    owned_ids = tuple(
                        eid
                        for eid, saved_run in self.checkpoint.interrupted_runs.items()
                        if (saved_run.owner or "") == exp_name or (idx == 0 and not saved_run.owner)
                    )
                is_waiting = bool(owned_ids)
                specs.append(
                    (
                        EXPERIMENTERS_WORKGROUP_NAME,
                        exp_name,
                        ExperimenterAgent.role_name,
                        "waiting" if is_waiting else "sleeping",
                        ExperimenterStep.CHECK_EXPERIMENTS.value if is_waiting else None,
                        owned_ids,
                    )
                )
        return specs

    def paused_checkpoint_members(self) -> set[tuple[str, str]]:
        """Return `(workgroup, agent)` identities active when paused for `standby` pane mounting."""
        if self.prior_state == WorkflowState.COMPLETED and not self.active_event.is_set():
            return set()
        paused: set[tuple[str, str]] = set()
        coord_name = (
            self.coordinator.agent_name
            if self.coordinator is not None
            else self.checkpoint.coordinator_name
        )
        if coord_name:
            paused.add((self.config.GLOBAL_WORKGROUP_NAME, coord_name))
        for wg_name, ag_name, _, _, _, _ in self._iter_active_saved_member_specs():
            paused.add((wg_name, ag_name))
        return paused

    def saved_live_member_states(self) -> dict[tuple[str, str], str]:
        """Return `(workgroup_name, agent_name) -> state` for active checkpointed members on resume."""
        if self.prior_state == WorkflowState.COMPLETED and not self.active_event.is_set():
            return {}
        states: dict[tuple[str, str], str] = {}
        coord_name = (
            self.coordinator.agent_name
            if self.coordinator is not None
            else self.checkpoint.coordinator_name
        )
        if coord_name:
            states[self.config.GLOBAL_WORKGROUP_NAME, coord_name] = "ready"
        for wg_name, ag_name, _, live_state, _, _ in self._iter_active_saved_member_specs():
            states[wg_name, ag_name] = live_state
        return states

    def uninstantiated_member_state_entries(
        self,
        *,
        paused_all: bool = False,
    ) -> Sequence[dict[str, object]]:
        """Return `agent_states.json` member entries for active slots whose agents have not spawned yet."""
        if self.prior_state == WorkflowState.COMPLETED and not self.active_event.is_set():
            return ()
        entries: list[dict[str, object]] = []
        for (
            wg_name,
            ag_name,
            role_name,
            live_state,
            step,
            item_ids,
        ) in self._iter_active_saved_member_specs():
            group = self.workgroups.workgroups_by_name.get(wg_name)
            if group is not None and ag_name in group.agents:
                continue
            entries.append(
                build_saved_member_state_entry(
                    self,
                    workgroup=wg_name,
                    agent_name=ag_name,
                    role_name=role_name,
                    state=live_state,
                    step=step,
                    item_ids=item_ids,
                    paused_all=paused_all,
                )
            )
        return entries

    def owns_workgroup_member_names_externally(self, workgroup_name: str) -> bool:
        """Manage `explorers` and `experimenters` seat identities exclusively in per-slot state."""
        return workgroup_name in (EXPLORERS_WORKGROUP_NAME, EXPERIMENTERS_WORKGROUP_NAME)

    def bound_unspawned_member_names(self, workgroup_name: str) -> tuple[str, ...]:
        """Return saved slot/worker member names awaiting lazy instantiation in `workgroup_name`."""
        names: list[str] = list(super().bound_unspawned_member_names(workgroup_name))
        group = self.workgroups.workgroups_by_name.get(workgroup_name)
        if workgroup_name == EXPLORERS_WORKGROUP_NAME:
            if self.explorers.slots:
                names.extend(
                    slot.saved_agent_name for slot in self.explorers.slots if slot.saved_agent_name
                )
            else:
                names.extend(
                    slot.explorer_name
                    for slot in self.checkpoint.explorer_pool_slots
                    if slot.explorer_name and (not slot.dormant or slot.item_id is not None)
                )
        elif workgroup_name == EXPERIMENTERS_WORKGROUP_NAME and (
            self.has_team_experimenter() or bool(self.experiments.active_leases)
        ):
            if self.experiments.saved_agent_names:
                names.extend(self.experiments.saved_agent_names)
            else:
                names.extend(self.checkpoint.experimenter_pool_agents)
        return tuple(
            dict.fromkeys(
                name
                for name in names
                if name and (group is None or not group.is_member_retired(name))
            )
        )

    def saved_workgroup_member_names(self, workgroup_name: str) -> tuple[str, ...]:
        """Return saved and 0-token steerable member names belonging to `workgroup_name`."""
        names: list[str] = list(self.bound_unspawned_member_names(workgroup_name))
        group = self.workgroups.workgroups_by_name.get(workgroup_name)
        if workgroup_name == EXPLORERS_WORKGROUP_NAME:
            names.extend(self.explorers.active_slot_agent_names())
        elif workgroup_name == EXPERIMENTERS_WORKGROUP_NAME and (
            self.has_team_experimenter() or bool(self.experiments.active_leases)
        ):
            names.extend(self.experiments.active_slot_agent_names())
        return tuple(
            dict.fromkeys(
                name
                for name in names
                if name and (group is None or not group.is_member_retired(name))
            )
        )

    def logical_workgroup_names(self) -> tuple[str, ...]:
        """Include `explorers` and `experimenters` pools even before their first member spawns."""
        extra = [EXPLORERS_WORKGROUP_NAME]
        if self.has_team_experimenter() or bool(self.experiments.active_leases):
            extra.append(EXPERIMENTERS_WORKGROUP_NAME)
        return tuple(dict.fromkeys((*super().logical_workgroup_names(), *extra)))

    def team_graph_metadata(self) -> dict[str, object]:
        """Publish live topology, slot scaling, and hardware queues for `Work progress -> Agent team`."""
        items = self.exploration_pool.list()
        queued_ids = [
            it.exploration_id
            for it in items
            if it.exploration_id and it.status == "queued_for_experiment"
        ]
        running_explorer_item_ids = {
            slot.active_item_id
            for slot in self.explorers.slots
            if slot.active_item_id
            and slot.agent is not None
            and slot.agent.state == AgentState.RUNNING
        }
        pending_conclusions = [
            it.exploration_id
            for it in items
            if it.exploration_id
            and it.status == "exploring"
            and (
                bool(it.experiment_result)
                or bool(it.measurements)
                or it.measured_at_seconds is not None
            )
            and it.exploration_id not in running_explorer_item_ids
        ]
        pending_reviews = [
            f"#{it.exploration_id}"
            for it in items
            if it.exploration_id and it.status == "pending_confirmation"
        ]
        authors = {
            it.exploration_id: it.explorer_name
            for it in items
            if it.exploration_id and it.explorer_name
        }
        desired = self.explorers.desired_active_slots() if self.task.current_task else 0
        max_auth = self.authorized_explorer_slots() if self.task.current_task else 0
        active_explorers = sum(
            1
            for s in self.explorers.slots
            if s.agent is not None and s.agent.state == AgentState.RUNNING
        )
        hardware_leases = [
            {
                "item_id": eid,
                "owner": (
                    f"{EXPERIMENTERS_WORKGROUP_NAME}/{lease.owner}"
                    if lease.owner and "/" not in lease.owner
                    else lease.owner
                ),
                "units": list(lease.units),
                "pid": lease.pid,
                "pid_running": bool(lease.pid is not None and is_pid_alive(lease.pid)),
                "interrupted": bool(lease.interrupted),
                "evaluation_mode": lease.evaluation_mode,
                "execution_mode": lease.execution_mode,
                "started_at_epoch": (
                    round(lease.started_at_epoch, 3)
                    if lease.started_at_epoch is not None and lease.started_at_epoch > 0.0
                    else None
                ),
                "started_at_elapsed": (
                    round(lease.started_at_elapsed, 3)
                    if lease.started_at_elapsed is not None and lease.started_at_elapsed >= 0.0
                    else None
                ),
                "estimated_seconds": lease.estimated_seconds,
                "live_target_seconds": lease.live_target_seconds,
                "experiment_commands": list(lease.experiment_commands),
                "shared_pipeline": bool(lease.shared_pipeline),
                "co_lease_standby": bool(lease.co_lease_standby),
                "is_inline_fast_screen": bool(lease.is_inline_fast_screen),
            }
            for eid, lease in tuple(self.experiments.active_leases.items())
        ]
        items_by_id = {it.exploration_id: it for it in items if it.exploration_id}
        ordered_queued_ids = self.experiments.ordered_queued_ids()
        ordered_queued_experiments: list[dict[str, object]] = []
        for eid in ordered_queued_ids:
            q_item = items_by_id.get(eid)
            if q_item is None:
                continue
            mode = self.experiments.queued_modes.get(eid, "full")
            tier_rank = self.experiments.queue_priority_tier(eid, q_item)
            tier_label = (
                "baseline"
                if tier_rank == 0
                else (
                    "screen_verified_full"
                    if tier_rank == 1
                    else ("screen" if tier_rank == 2 else "unscreened_full")
                )
            )
            q_since = self.experiments.queued_since_epoch.get(eid)
            q_since_el = self.experiments.queued_since_elapsed.get(eid)
            ordered_queued_experiments.append(
                {
                    "item_id": eid,
                    "evaluation_mode": mode,
                    "tier": tier_label,
                    "required_units": max(1, int(q_item.required_units)),
                    "deferred": eid in self.experiments.deferred_until_queue_change,
                    "queued_at_epoch": round(q_since, 3) if q_since else None,
                    "queued_at_elapsed": (round(q_since_el, 3) if q_since_el is not None else None),
                }
            )
        busy_epoch = self.experiments.last_hardware_busy_epoch
        last_busy = round(busy_epoch, 3) if (busy_epoch is not None and busy_epoch > 0.0) else None
        node_queued = {
            eid: round(sec, 3)
            for eid, sec in tuple(self.experiments.node_queued_seconds.items())
            if sec > 0.0
        }
        meta: dict[str, object] = {
            "explorer_slots": [active_explorers, max_auth],
            "pending_explorer_slots": max(0, desired - len(self.explorers.slots)),
            "queued_experiment_ids": queued_ids,
            "ordered_queued_experiments": ordered_queued_experiments,
            "node_queued_seconds": node_queued,
            "pending_conclusion_ids": pending_conclusions,
            "experiment_authors": authors,
            "hardware_leases": hardware_leases,
            "experiment_resource_units": len(self.experiments.resource_units),
            "free_experiment_units": len(self.experiments.free_units()),
            "last_hardware_busy_epoch": last_busy,
            "authored_workgroups": [EXPLORERS_WORKGROUP_NAME],
            "deterministic_contract_active": self.experiments.deterministic.contract is not None,
            "deterministic_fault_reason": self.experiments.deterministic.fault_reason,
            "control_pools": ["watchdogs", "checkers", "knowledge"],
        }
        if pending_reviews:
            meta["pool_queues"] = {"checkers": pending_reviews}
        return meta

    def pace_telemetry(self) -> dict[str, object] | None:
        """Return O(1) session budgets, runtime, hardware unit leases, and spend telemetry."""
        rev = self.task.current_task
        if rev is None:
            return None
        eff = resolve_effective_session_budget_and_usage(
            self.session_directory,
            own_usage=self.cached_usage_summary,
            active_seconds=self.task.elapsed_seconds,
        )
        budgets = eff.budgets
        combined = eff.combined_usage.total
        leased_count = sum(len(lease.units) for lease in self.experiments.active_leases.values())
        return {
            "elapsed_seconds": round(eff.effective_elapsed_seconds, 1),
            "time_budget_seconds": budgets.time_budget,
            "used_tokens": combined.total_tokens if eff.is_coupled else self.task.used_tokens,
            "token_budget": budgets.token_budget,
            "used_cost_usd": round(
                combined.cost_usd if eff.is_coupled else self.task.used_cost_usd,
                4,
            ),
            "cost_budget_usd": budgets.cost_budget,
            "experiment_units_total": len(self.experiments.resource_units),
            "experiment_units_leased": leased_count,
            "experiment_queue_depth": len(self.experiments.fifo_queue),
            "desired_active_explorers": self.explorers.desired_active_slots(),
        }

    def comparison_catalog_summary(self) -> list[dict[str, object]]:
        """Build compact `#0` baseline, frontier, and external reference-frame rows for role prompts."""
        items = self.exploration_pool.list()
        if not items:
            return []
        landmarks = read_reference_landmarks(self.session_directory)
        baseline_settled = any(
            it.exploration_id == BASELINE_ID and it.status in ("mature", "retired") for it in items
        )
        baseline_idx, groups = group_measurements(items, include_stage_history=False)
        groups = comparable_groups(items, groups)
        catalog: list[dict[str, object]] = []
        for key, obs_list in groups.items():
            valid_obs = [o for o in obs_list if o.measurement.value is not None]
            if not valid_obs:
                continue
            condition, metric, unit, direction = key
            base = comparison_baseline(obs_list, baseline_idx)
            higher = direction == "higher"
            best = max(
                valid_obs,
                key=lambda o: (
                    float(o.measurement.value or 0.0)
                    if higher
                    else -float(o.measurement.value or 0.0)
                ),
            )
            best_val = float(best.measurement.value or 0.0)
            row: dict[str, object] = {
                "condition": condition,
                "metric": metric,
                "unit": unit,
                "direction": direction,
                "baseline_value": base.value if base is not None else None,
                "baseline_settled": baseline_settled,
                "best_value": best.measurement.value,
                "best_item_id": best.exploration_id,
            }
            gaps = evaluate_landmark_gaps(key, best_val, landmarks)
            if gaps.matched_landmarks:
                row["landmarks"] = [lm.to_dict() for lm in gaps.matched_landmarks]
            if gaps.strongest_floor is not None:
                row["strongest_floor"] = gaps.strongest_floor.to_dict()
                row["best_vs_floor_pct"] = (
                    round(gaps.vs_floor.relative_vs_anchor_pct, 2)
                    if gaps.vs_floor is not None
                    and gaps.vs_floor.relative_vs_anchor_pct is not None
                    else None
                )
            if gaps.strongest_target is not None:
                row["strongest_target"] = gaps.strongest_target.to_dict()
                row["best_vs_target_pct"] = (
                    round(gaps.vs_target.relative_vs_anchor_pct, 2)
                    if gaps.vs_target is not None
                    and gaps.vs_target.relative_vs_anchor_pct is not None
                    else None
                )
            catalog.append(row)
        return catalog

    def active_workflow_source(self) -> str:
        """Return active workflow spec or mounted overlay path governing newly created nodes."""
        overlay = self.dispatch_overlay(self.active_overlay)
        return str(overlay.package_dir) if overlay is not None else str(self.config.workflow_name)

    def active_prompts_dirs(self) -> tuple[Path, ...]:
        """Return active prompt directories (overlay-first when mounted)."""
        overlay = self.dispatch_overlay(self.active_overlay)
        return (
            overlay.prompts_dirs
            if overlay is not None
            else tuple(Path(p).resolve() for p in self.prompts_dirs)
        )

    def overlay_for_node(self, exploration_id: str | None) -> WorkflowOverlay | None:
        """Return pinned `WorkflowOverlay` for `exploration_id`, or `self.active_overlay`."""
        if self is not self.host_workflow:
            return None
        if exploration_id and exploration_id in self.node_overlays:
            pinned = self.node_overlays[exploration_id]
            if pinned is None:
                return None
            if pinned.workflow_cls not in self.rolled_back_overlays:
                return pinned
        return self.dispatch_overlay(self.active_overlay)

    def dispatch_overlay(self, overlay: WorkflowOverlay | None) -> WorkflowOverlay | None:
        """Return `overlay` on the host workflow, or `None` inside `super()` delegate calls."""
        if (
            overlay is None
            or self is not self.host_workflow
            or overlay.workflow_cls in self.rolled_back_overlays
        ):
            return None
        return overlay

    def default_compaction_reanchor_paths(self, target_agent: BaseAgent) -> tuple[Path, ...]:
        """Return built-in Stigmergy priority paths (excluding inline `operator_intent.md`) after compaction."""
        priority = [
            path
            for path in (
                self.target_profile_path,
                self.knowledge_store.session_index_path,
                self.reference_landmarks_path,
                self.runbook_path,
                self.frontier_brief_path,
            )
            if path.is_file()
        ]
        for extra in super().compaction_reanchor_paths(target_agent):
            if len(priority) >= 6:
                break
            if extra not in priority:
                priority.append(extra)
        return tuple(priority)

    # ------------------------------------------------------------------
    # State mutations, checkpointing, Watchdog actions, and `.workflow-switch`
    # ------------------------------------------------------------------

    def live_protected_workspace_ids(self) -> set[str]:
        """Protect bound Explorer slots, active experiment leases, and in-flight promotion hooks."""
        protected = super().live_protected_workspace_ids()
        for slot in tuple(self.explorers.slots):
            if slot.active_item_id:
                protected.add(slot.active_item_id)
        protected.update(tuple(self.experiments.active_leases.keys()))
        protected.update(tuple(self.promotion_hooks.in_flight_tasks.keys()))
        return protected

    def resolve_saved_member_agent_config(
        self,
        role_name: str,
        agent_name: str,
        *,
        preferred_harness: str | None = None,
    ) -> AgentConfig | None:
        """Resolve atomic `(harness, model, effort)` for unspawned slot/worker seats and retired members."""
        base_cfg = super().resolve_saved_member_agent_config(
            role_name,
            agent_name,
            preferred_harness=preferred_harness,
        )
        if preferred_harness is not None:
            return base_cfg
        if role_name == ExplorerAgent.role_name:
            matched_slot = next(
                (
                    s
                    for s in tuple(self.explorers.slots)
                    if self.explorers.resolve_slot_seat_name(s.slot_index, s.saved_agent_name)
                    == agent_name
                ),
                None,
            )
            role_quotas = self.agent_scheduler.quotas.get(ExplorerAgent, {})
            has_configured_quotas = any(s[1] is not None for s in tuple(role_quotas))
            if matched_slot is not None or has_configured_quotas:
                pref_settings = (
                    matched_slot.preferred_settings if matched_slot is not None else None
                )
                if (
                    pref_settings is None
                    and matched_slot is not None
                    and matched_slot.active_item_id
                ):
                    with suppress(FileNotFoundError):
                        bound_item = self.exploration_pool.get(matched_slot.active_item_id)
                        if bound_item.explorer_model:
                            pref_settings = next(
                                (
                                    settings
                                    for settings, lim in tuple(role_quotas.items())
                                    if lim != 0 and settings[1] == bound_item.explorer_model
                                ),
                                None,
                            )
                if pref_settings is None and base_cfg is not None:
                    pref_settings = (
                        canonical_harness_name(base_cfg.harness),
                        base_cfg.model,
                        base_cfg.effort,
                    )
                chosen_settings = (
                    pref_settings
                    if (
                        pref_settings is not None
                        and role_quotas.get(pref_settings, 0) != 0
                        and not self.agent_scheduler.is_pair_exhausted(
                            pref_settings[0], pref_settings[1]
                        )
                    )
                    else next(
                        (
                            settings
                            for settings, lim in tuple(role_quotas.items())
                            if lim != 0
                            and not self.agent_scheduler.is_pair_exhausted(settings[0], settings[1])
                        ),
                        pref_settings,
                    )
                )
                if chosen_settings is not None and chosen_settings[1] is not None:
                    pref_profile = (
                        matched_slot.preferred_profile if matched_slot is not None else None
                    )
                    return AgentConfig(
                        harness=chosen_settings[0],
                        model=chosen_settings[1],
                        effort=chosen_settings[2],
                        max_subagents=base_cfg.max_subagents if base_cfg is not None else None,
                        auto_compact_tokens=self.agent_scheduler.auto_compact_tokens,
                        specialty=(
                            pref_profile[0]
                            if pref_profile is not None
                            else (base_cfg.specialty if base_cfg is not None else "")
                        ),
                        skills=(
                            pref_profile[1]
                            if pref_profile is not None
                            else (base_cfg.skills if base_cfg is not None else ())
                        ),
                        knowledge=(
                            pref_profile[2]
                            if pref_profile is not None
                            else (base_cfg.knowledge if base_cfg is not None else ())
                        ),
                    )
        elif role_name == ExperimenterAgent.role_name:
            role_quotas = self.agent_scheduler.quotas.get(ExperimenterAgent, {})
            chosen_exp = next(
                (
                    settings
                    for settings, lim in tuple(role_quotas.items())
                    if lim != 0
                    and not self.agent_scheduler.is_pair_exhausted(settings[0], settings[1])
                ),
                None,
            )
            if chosen_exp is not None:
                return AgentConfig(
                    harness=chosen_exp[0],
                    model=chosen_exp[1],
                    effort=chosen_exp[2],
                    max_subagents=base_cfg.max_subagents if base_cfg is not None else None,
                    auto_compact_tokens=self.agent_scheduler.auto_compact_tokens,
                    specialty=base_cfg.specialty if base_cfg is not None else "",
                    skills=base_cfg.skills if base_cfg is not None else (),
                    knowledge=base_cfg.knowledge if base_cfg is not None else (),
                )
        return base_cfg

    def save_checkpoint(self) -> None:
        """Atomically persist `<session>/runtime/workflow/checkpoint.json`."""
        if self.standby or self.storage_abandoned:
            return
        self.task.flush_elapsed()
        retired_records: dict[str, list[str]] = {
            name: list(paths) for name, paths in self.checkpoint.retired_records.items()
        }
        for group in tuple(self.workgroups.values()):
            for name, paths in tuple(group.retired_records.items()):
                wg_part, sep, ag_part = name.partition("/")
                wg_name = wg_part.strip() if sep and wg_part.strip() else group.workgroup_name
                ag_name = ag_part.strip() if sep else name.strip()
                if paths or (
                    wg_name
                    and ag_name
                    and find_saved_member_harnesses(self.session_directory, wg_name, ag_name)
                ):
                    retired_records[name] = list(
                        dict.fromkeys((*retired_records.get(name, ()), *(str(p) for p in paths)))
                    )
        self.checkpoint = self.checkpoint.model_copy(
            update={
                "agent_name_counters": dict(self.agent_scheduler.agent_name_counters),
                "coordinator_name": self.workgroups.global_workgroup.saved_agent_names.get(
                    CoordinatorAgent.role_name,
                    self.checkpoint.coordinator_name,
                ),
                "experimenter_pool_agents": self.experiments.snapshot_agent_names(),
                "last_infra_frontier_id": self.experiments.last_infra_frontier_id,
                "proactive_infra_ready": self.experiments.proactive_infra_ready,
                "proactive_infra_settled_eval_count": (
                    self.experiments.proactive_infra_settled_eval_count
                ),
                "deterministic_scheduler": self.experiments.deterministic.snapshot(),
                "explorer_pool_slots": self.explorers.snapshot_slot_checkpoints(),
                "queued_experiments": self.experiments.snapshot_queue(),
                "queued_since_elapsed": {
                    eid: round(sec, 3) for eid, sec in self.experiments.queued_since_elapsed.items()
                },
                "node_queued_seconds": {
                    eid: round(sec, 3)
                    for eid, sec in self.experiments.node_queued_seconds.items()
                    if sec > 0.0
                },
                "interrupted_runs": self.experiments.snapshot_interrupted_runs(),
                "pending_agent_inboxes": self.workgroups.snapshot_pending_inboxes(),
                "retired_records": retired_records,
                "coordinator_decision_log": list(self.coordinator_decision_log),
                "coordinator_open_watchpoints": list(self.coordinator_open_watchpoints),
            }
        )
        save_checkpoint(self.session_directory, self.checkpoint)

    def has_pending_closeout_request(self) -> bool:
        """Return `True` when a promoted candidate is awaiting `VERIFY_CLOSEOUT` sign-off."""
        return bool(
            self.checkpoint.pending_closeout_candidate_id and self.task.recorded_stop is None
        )

    def pending_closeout_candidate_id(self) -> str | None:
        """Return the exploration item ID currently awaiting `VERIFY_CLOSEOUT`, if any."""
        return self.checkpoint.pending_closeout_candidate_id

    def describe_pending_closeout_request(self) -> str:
        """Describe a persisted closeout audit request after `forersi resume`."""
        cid = self.checkpoint.pending_closeout_candidate_id
        cond = (self.checkpoint.pending_stop_condition or "").strip()
        ev = (self.checkpoint.pending_stop_evidence or "").strip()
        is_finish = self.checkpoint.pending_closeout_is_finish
        if cond and is_finish:
            prefix = f"Candidate `#{cid}` whole-task `finish` + stop condition `{cond}`: "
        elif cond:
            prefix = f"Candidate `#{cid}` stop condition `{cond}`: "
        elif is_finish:
            prefix = f"Candidate `#{cid}` open-ended `finish` closeout: "
        else:
            prefix = f"Candidate `#{cid}` closeout verification: "
        return prefix + (ev or "Verify deliverables on disk against `shared/operator_intent.md`.")

    def enqueue_coordinator_followup_directions(
        self,
        directions: Sequence[str],
        *,
        source_summary: str = "",
    ) -> None:
        """Push resident `Coordinator` follow-up directions into `checkpoint.requested_directions` and wake slots."""
        cleaned = [d.strip() for d in directions if d and d.strip()]
        if not cleaned:
            return
        claimed = {
            s.suggested_direction
            for s in tuple(self.explorers.slots)
            if s.active_item_id is None and s.suggested_direction
        }
        for direction in cleaned:
            if direction not in claimed and direction not in self.checkpoint.requested_directions:
                self.checkpoint.requested_directions.append(direction)
        _ = source_summary
        self.explorers.wake_all(reconsider_parked=False)

    async def apply_coordinator_closeout_verdict(
        self,
        *,
        approved: bool,
        summary: str,
        followup_directions: Sequence[str] = (),
    ) -> dict[str, object]:
        """Execute deferred `on_mature_promoted` + `TaskStop` on `approved=True`, or resume slots on `False`."""
        cid = self.checkpoint.pending_closeout_candidate_id
        hook_due = bool(self.checkpoint.pending_closeout_hook_due)
        stop_cond = self.checkpoint.pending_stop_condition
        is_finish = bool(self.checkpoint.pending_closeout_is_finish)
        prior_evidence = (self.checkpoint.pending_stop_evidence or "").strip()

        if approved:
            if hook_due and cid:
                with suppress(FileNotFoundError):
                    closeout_item = self.exploration_pool.get(cid)
                    await self.promotion_hooks.execute_confirmed_closeout_hook(closeout_item)
            self.checkpoint.pending_closeout_hook_due = False
            self.checkpoint.pending_closeout_candidate_id = None
            self.checkpoint.pending_stop_condition = None
            self.checkpoint.pending_stop_evidence = None
            self.checkpoint.pending_closeout_is_finish = False
            await self.knowledge_live_sidecar.flush_tail_before_closeout()
            if self.task.recorded_stop is None:
                rev = self.task.current_task
                merged_evidence = (
                    f"{prior_evidence}\nCoordinator closeout verification: {summary}".strip()
                    if prior_evidence
                    else summary
                )
                default_reason = (
                    "Coordinator verified final `finish` deliverable"
                    if is_finish
                    else "Coordinator verified final closeout"
                )
                self.task.record_stop(
                    TaskStop(
                        cause="condition",
                        reason=stop_cond if stop_cond else default_reason,
                        revision_number=rev.revision_number if rev is not None else 1,
                        evidence=merged_evidence,
                    )
                )
            self.save_checkpoint()
            return {"approved": True, "candidate_id": cid, "summary": summary}

        self.checkpoint.pending_closeout_hook_due = False
        self.checkpoint.pending_closeout_candidate_id = None
        self.checkpoint.pending_stop_condition = None
        self.checkpoint.pending_stop_evidence = None
        self.checkpoint.pending_closeout_is_finish = False
        cleaned_dirs = [d.strip() for d in followup_directions if d and d.strip()] or [summary]
        self.enqueue_coordinator_followup_directions(cleaned_dirs, source_summary=summary)
        record_operator_intent(
            self.session_directory,
            source="Coordinator closeout follow-up",
            note=(
                f"Hold off on closing out `#{cid or '?'}` — items still open:\n{summary}\n"
                + "\n".join(f"- {d}" for d in cleaned_dirs)
            ),
        )
        await self.relay_operator_intent_update(
            f"Hold off on closing out `#{cid or '?'}` — items still open:\n{summary}",
            sender="coordinator",
        )
        self.save_checkpoint()
        return {"approved": False, "candidate_id": cid, "followup_directions": cleaned_dirs}

    def restore_saved_state(self) -> None:
        """Restore `checkpoint.json`, member counters, retired transcripts, and subflow drivers."""
        self.checkpoint = load_checkpoint(self.session_directory)
        self.coordinator_decision_log = list(self.checkpoint.coordinator_decision_log)
        self.coordinator_open_watchpoints = list(self.checkpoint.coordinator_open_watchpoints)
        self.agent_scheduler.agent_name_counters.update(self.checkpoint.agent_name_counters)
        if self.checkpoint.coordinator_name:
            self.workgroups.global_workgroup.saved_agent_names[CoordinatorAgent.role_name] = (
                self.checkpoint.coordinator_name
            )
        for member_name, paths in self.checkpoint.retired_records.items():
            wg_name, sep, _ = member_name.partition("/")
            group = (
                self.workgroups.global_workgroup
                if not sep or wg_name == self.config.GLOBAL_WORKGROUP_NAME
                else self.workgroups.ensure(wg_name)
            )
            group.retired_records[member_name] = tuple(
                Path(rebase_session_internal_path(p, self.session_directory)) for p in paths
            )
        self.workgroups.restore_pending_inboxes(self.checkpoint.pending_agent_inboxes)
        if self.has_baseline_item():
            with suppress(FileNotFoundError):
                if self.exploration_pool.get(BASELINE_ID).status == "mature":
                    self.checkpoint.baseline_settled = True
        self.restore_active_workflow_overlay()
        self.restore_pinned_node_overlays()
        self.sync_exploration_policy_from_revision()
        self.experiments.restore_from_checkpoint()
        self.explorers.restore_from_checkpoint()
        if any(slot.saved_agent_name for slot in self.explorers.slots):
            self.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
        if self.experiments.saved_agent_names:
            self.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)

    def request_report_refresh(self) -> None:
        """Prune settled node workflow pins and wake the background `report.md` publisher."""
        self.prune_settled_node_overlays()
        super().request_report_refresh()

    async def relay_operator_intent_update(
        self,
        notice: str,
        *,
        sender: str = "coordinator",
    ) -> list[str]:
        """Wake idle pools and `Watchdog` after an `operator_intent.md` update without preempting active turns."""
        _ = sender
        cleaned = notice.strip()
        if not cleaned or self.shutting_down:
            return []
        if self.watchdog_sidecar_running:
            self.request_watchdog_review("operator_intent_updated")
        self.explorers.wake_all()
        self.experiments.mark_proactive_infra_dirty()
        self.save_checkpoint()
        return []

    def notify_operator_direction_queued(
        self,
        notice: str,
        *,
        sender: str = "coordinator",
    ) -> list[str]:
        """Wake idle `Explorer` slots so `SELECT_DIRECTION` picks up `checkpoint.requested_directions`."""
        _ = sender
        if not notice.strip() or self.shutting_down:
            return []
        self.explorers.wake_all(reconsider_parked=False)
        self.save_checkpoint()
        return []

    async def reconcile_live_quota_recovery(self) -> bool:
        """Restore recovered primary quotas, rotate excess fallback workers, and wake waiting loops."""
        recovered = await super().reconcile_live_quota_recovery()
        if not recovered or self.shutting_down:
            return recovered
        if self.checker_sidecar.subworkflow is not None:
            await self.checker_sidecar.subworkflow.agent_scheduler.sync_exhaustion_from(
                self.agent_scheduler
            )
        if self.knowledge_live_sidecar.subworkflow is not None:
            await self.knowledge_live_sidecar.subworkflow.agent_scheduler.sync_exhaustion_from(
                self.agent_scheduler
            )
        await self.explorers.rotate_over_quota_idle_agents()
        await self.experiments.rotate_over_quota_idle_agents()
        self.explorers.wake_all()
        self.experiments.notify_queue()
        self.coordinator_wake_event.set()
        return True

    async def on_coordinator_task_revised(
        self,
        previous: TaskRevision,
        current: TaskRevision,
    ) -> None:
        """Sync units and role pools; notify idle loops quietly only when non-scheduling requirements changed."""
        self.experiments.sync_units_from_revision(previous=previous, current=current)
        self.sync_exploration_policy_from_revision(previous=previous, current=current)
        self.ensure_worker_pool_capacity()
        await self.checker_sidecar.ensure_ready_if_enabled(current)
        self.notify_knowledge_curation_progress()
        await self.explorers.rotate_over_quota_idle_agents()
        await self.experiments.rotate_over_quota_idle_agents()
        if not self.same_task_requirements(previous, current):
            intent_path = operator_intent_file_path(self.session_directory)
            notice = (
                f"Task requirements updated to revision #{current.revision_number} in "
                f"`{intent_path}`."
            )
            await self.relay_operator_intent_update(notice, sender="coordinator")
            return
        self.explorers.wake_all()
        self.experiments.mark_proactive_infra_dirty()
        self.save_checkpoint()

    def _reconcile_unspawned_pool_quotas(self) -> None:
        """Align unspawned `Explorer` and `Experimenter` saved slots with current role quotas."""
        if self.task.current_task is None or self.subworkflow_reparse_task:
            return
        self.explorers._trim_idle_slots(self.authorized_explorer_slots())
        self.checkpoint.explorer_pool_slots = self.explorers.snapshot_slot_checkpoints()
        max_exp = self.authorized_experimenter_slots()
        desired_workers = (
            min(max_exp, max(1, len(self.experiments.resource_units))) if max_exp > 0 else 0
        )
        if self.experiments._trim_unspawned_over_quota_saved_names(desired_workers):
            self.checkpoint.experimenter_pool_agents = list(self.experiments.saved_agent_names)

    async def on_standby_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply external `TaskRevision` quota edits and trim idle saved pool seats in `standby`."""
        prior_revision = (
            self.task.task_revisions[-2] if len(self.task.task_revisions) >= 2 else None
        )
        await self.apply_saved_task_quotas(revision)
        self.experiments.sync_units_from_revision(previous=prior_revision, current=revision)
        self.sync_exploration_policy_from_revision(previous=prior_revision, current=revision)
        self._reconcile_unspawned_pool_quotas()
        self.publish_agent_states(paused_all=self.standby)
        await sync_workflow_sidebar_panes(self)

    async def on_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply externally persisted `TaskRevision` updates, rotating idle over-quota workers immediately."""
        prior_revision = (
            self.task.task_revisions[-2] if len(self.task.task_revisions) >= 2 else None
        )
        await super().on_external_task_revision(revision)
        self.experiments.sync_units_from_revision(previous=prior_revision, current=revision)
        self.sync_exploration_policy_from_revision(previous=prior_revision, current=revision)
        self.ensure_worker_pool_capacity()
        await self.checker_sidecar.ensure_ready_if_enabled(revision)
        self.notify_knowledge_curation_progress()
        await self.explorers.rotate_over_quota_idle_agents()
        await self.experiments.rotate_over_quota_idle_agents()
        self.explorers.wake_all()
        self.experiments.mark_proactive_infra_dirty()
        self.save_checkpoint()

    def mark_watchdog_sidecar_running(self, *, running: bool) -> None:
        """Record whether the attached `sidecar-watchdog` subworkflow is active."""
        self.watchdog_sidecar_running = running

    def request_watchdog_review(self, reason: str, *, urgent: bool = False) -> None:
        """Wake `sidecar-watchdog` on an explicit anomaly signal (`Checker` drift, lease or hook fault)."""
        cleaned = reason.strip()
        if cleaned:
            if cleaned not in self.watchdog_wake_reasons:
                self.watchdog_wake_reasons.append(cleaned)
            if urgent:
                self.watchdog_urgent_reasons.add(cleaned)
        self.watchdog_wake.set()

    def consume_watchdog_wake_reasons(self) -> tuple[str, ...]:
        """Drain pending explicit anomaly wake reasons for `sidecar-watchdog`."""
        self.watchdog_wake.clear()
        reasons = tuple(self.watchdog_wake_reasons)
        self.watchdog_wake_reasons.clear()
        return reasons

    def consume_watchdog_urgent_reasons(self) -> frozenset[str]:
        """Drain explicit wake reasons marked `urgent=True` since the last Watchdog poll."""
        urgent_set = frozenset(self.watchdog_urgent_reasons)
        self.watchdog_urgent_reasons.clear()
        return urgent_set

    def record_checker_directional_rejection(self, exploration_id: str, reason: str) -> None:
        """Queue a directional/bloat rejection for Watchdog missed-interception joint accountability."""
        self.watchdog_accountability_queue.append((exploration_id, reason))
        if self.watchdog_sidecar_running:
            self.request_watchdog_review(
                f"Checker rejected node #{exploration_id} on premise_or_bloat; check joint accountability.",
                urgent=True,
            )

    def consume_watchdog_accountability_faults(
        self,
        observed_node_ids: Sequence[str],
    ) -> list[tuple[str, str]]:
        """Pop `(node_id, reason)` pairs where `Watchdog` previously passed `node_id` via `observe`."""
        observed = set(observed_node_ids)
        matched = [pair for pair in self.watchdog_accountability_queue if pair[0] in observed]
        self.watchdog_accountability_queue.clear()
        return matched

    def notify_team_message_received(
        self,
        *,
        direct: bool,
        urgent: bool,
        target: str | None = None,
    ) -> None:
        """Wake resting or 0-token `Explorer` / `Experimenter` seats when addressed by a direct message."""
        _ = urgent
        if not direct:
            return
        wg_part, sep, _ = (target or "").partition("/")
        clean_wg = wg_part.strip() if sep else ""
        if clean_wg == EXPLORERS_WORKGROUP_NAME:
            self.explorers.wake_all(reconsider_parked=False)
        elif clean_wg == EXPERIMENTERS_WORKGROUP_NAME:
            self.experiments.notify_queue()
        else:
            self.explorers.wake_all(reconsider_parked=False)
            self.experiments.notify_queue()

    async def execute_watchdog_steers(
        self,
        steers: Mapping[str, str],
        *,
        sender: str,
        preempt: bool = True,
    ) -> list[str]:
        """Deliver `Watchdog` guidance via queued `inbox` (default) or urgent `preempt_and_steer`."""
        delivered: list[str] = []
        woke_explorer = False
        woke_experimenter = False
        workgroup_members = tuple(
            member for wg in tuple(self.workgroups.values()) for member in wg.agents.values()
        )
        eligible_members = tuple(
            m
            for m in dict.fromkeys(
                (
                    *tuple(self.agent_scheduler.active_agents),
                    *tuple(self.agent_scheduler.dormant_agents),
                    *workgroup_members,
                )
            )
            if not m.agent_runtime.closed
            and m.state not in (AgentState.RETIRED, AgentState.FAILED)
            and m.role_name in self.watchdog_preemptable_role_names
        )
        members_by_full = {m.get_full_name(): m for m in eligible_members}
        live_canonical = tuple(members_by_full)
        root_wf = self.team_root_workflow()
        for raw_target, text in steers.items():
            target = raw_target.strip().strip("\"'`").strip()
            matched_full = resolve_canonical_member_target(target, live_canonical)
            member = members_by_full.get(matched_full) if matched_full is not None else None
            if member is not None:
                full_name = member.get_full_name()
                if preempt:
                    await member.preempt_and_steer(text, sender=sender)
                    delivered.append(full_name)
                else:
                    root_wf.shared_docs.append_message(
                        sender=sender,
                        scope="member",
                        audience=full_name,
                        message=text,
                    )
                    if await self.deliver_agent_notice(
                        member,
                        text,
                        sender=sender,
                        steer=False,
                        recipient=full_name,
                    ):
                        delivered.append(full_name)
                if member.role_name == ExplorerAgent.role_name:
                    woke_explorer = True
                elif member.role_name == ExperimenterAgent.role_name:
                    woke_experimenter = True
                continue

            slot = self._match_watchdog_explorer_slot(target)
            if slot is not None:
                saved_short = self.explorers.resolve_slot_seat_name(
                    slot.slot_index,
                    slot.saved_agent_name,
                )
                slot.saved_agent_name = saved_short
                full_name = f"{EXPLORERS_WORKGROUP_NAME}/{saved_short}"
                root_wf.shared_docs.append_message(
                    sender=sender,
                    scope="member",
                    audience=full_name,
                    message=text,
                )
                exp_group = self.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
                exp_group.stash_saved_inbox(
                    saved_short,
                    [{"sender": sender, "message": text, "recipient": full_name}],
                )
                self.save_checkpoint()
                delivered.append(full_name)
                woke_explorer = True
                continue

            experimenter_short = self._match_watchdog_experimenter_seat(target)
            if experimenter_short is not None:
                slot_names_now = self.experiments.active_slot_agent_names()
                if experimenter_short in slot_names_now:
                    self.experiments._set_worker_saved_agent_name(
                        slot_names_now.index(experimenter_short),
                        experimenter_short,
                    )
                full_name = f"{EXPERIMENTERS_WORKGROUP_NAME}/{experimenter_short}"
                root_wf.shared_docs.append_message(
                    sender=sender,
                    scope="member",
                    audience=full_name,
                    message=text,
                )
                exp_group = self.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
                exp_group.stash_saved_inbox(
                    experimenter_short,
                    [{"sender": sender, "message": text, "recipient": full_name}],
                )
                self.save_checkpoint()
                delivered.append(full_name)
                woke_experimenter = True
        if woke_explorer:
            self.explorers.wake_all(reconsider_parked=False)
        if woke_experimenter:
            self.experiments.notify_queue()
        return delivered

    def _match_watchdog_explorer_slot(self, target: str) -> ExplorerSlot | None:
        """Resolve an `ExplorerSlot` by live/saved seat, predecessor generation, slot alias, or `#<item_id>`."""
        if ExplorerAgent.role_name not in self.watchdog_preemptable_role_names:
            return None
        clean = target.strip().strip("\"'`").strip()
        if not clean:
            return None
        item_token = clean.lstrip("#") if clean.startswith("#") else ""
        slots = tuple(self.explorers.slots)
        slot_by_canonical: dict[str, ExplorerSlot] = {}
        for slot in slots:
            if slot.agent is not None and clean in (
                slot.agent.get_full_name(),
                slot.agent.agent_name,
            ):
                return slot
            default_short = (
                slot.agent.agent_name
                if slot.agent is not None
                and slot.agent.state not in (AgentState.RETIRED, AgentState.FAILED)
                else self.explorers.resolve_slot_seat_name(slot.slot_index, slot.saved_agent_name)
            )
            full_key = f"{EXPLORERS_WORKGROUP_NAME}/{default_short}"
            slot_by_canonical[full_key] = slot
            aliases = {
                default_short,
                full_key,
                f"slot-{slot.slot_index}",
                f"{EXPLORERS_WORKGROUP_NAME}/slot-{slot.slot_index}",
                f"explorer-{slot.slot_index + 1}",
                f"{EXPLORERS_WORKGROUP_NAME}/explorer-{slot.slot_index + 1}",
            }
            if clean in aliases:
                return slot
            if item_token and slot.active_item_id == item_token:
                return slot
        resolved_full = resolve_canonical_member_target(clean, tuple(slot_by_canonical))
        return slot_by_canonical.get(resolved_full) if resolved_full is not None else None

    def _match_watchdog_experimenter_seat(self, target: str) -> str | None:
        """Resolve a 0-token waiting `Experimenter` seat name across predecessor generations and `_`/`-`."""
        if ExperimenterAgent.role_name not in self.watchdog_preemptable_role_names:
            return None
        clean = target.strip().strip("\"'`").strip()
        if not clean:
            return None
        slot_names = self.experiments.active_slot_agent_names()
        if not slot_names:
            return None
        canonical_by_full = {
            f"{EXPERIMENTERS_WORKGROUP_NAME}/{short_name}": short_name for short_name in slot_names
        }
        resolved_full = resolve_canonical_member_target(clean, tuple(canonical_by_full))
        return canonical_by_full.get(resolved_full) if resolved_full is not None else None

    def _resolve_item_patch_base(self, item: ExplorationItem) -> tuple[str | None, str | None]:
        """Resolve `(base_workspace_path, base_git_commit)` from `item`'s clean parent node or root checkout."""
        item_ws = (
            Path(item.code_workspace_path).resolve()
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
            else None
        )
        parent_ids: list[str] = []
        if item.provisioned_from_parent_id:
            parent_ids.append(item.provisioned_from_parent_id)
        for pid in item.parent_exploration_ids:
            if pid and pid not in parent_ids:
                parent_ids.append(pid)
        if item.exploration_id != BASELINE_ID and BASELINE_ID not in parent_ids:
            parent_ids.append(BASELINE_ID)
        for pid in parent_ids:
            with suppress(FileNotFoundError):
                parent_item = self.exploration_pool.get(pid)
                parent_ws_path = (
                    Path(parent_item.code_workspace_path).resolve()
                    if parent_item.code_workspace_path
                    and Path(parent_item.code_workspace_path).is_dir()
                    else None
                )
                parent_fp = (
                    parent_item.verified_workspace_fingerprint
                    or parent_item.submitted_workspace_fingerprint
                )
                parent_commit = (
                    resolve_clean_parent_git_commit(
                        item_ws,
                        baseline_workspace_path=parent_ws_path,
                        baseline_fingerprint=parent_fp,
                    )
                    if item_ws is not None
                    else (resolve_git_head(parent_ws_path) if parent_ws_path is not None else None)
                )
                if parent_ws_path is not None or parent_commit is not None:
                    return (
                        str(parent_ws_path) if parent_ws_path is not None else None,
                        parent_commit,
                    )
        record = read_session_workflow_record(self.session_directory) or {}
        raw_wd = record.get("working_directory")
        if isinstance(raw_wd, str) and raw_wd.strip():
            root_path = Path(raw_wd.strip()).expanduser()
            if root_path.is_dir():
                resolved_root = root_path.resolve()
                return str(resolved_root), resolve_git_head(resolved_root)
        return None, None

    def _enrich_preserved_node_briefing(
        self,
        slot: ExplorerSlot,
        briefing: Turn1Briefing,
        *,
        archive_patch: str | None,
    ) -> Turn1Briefing:
        """Append live workspace diff summary, safety patch path, and preserved slot drafts to `briefing`."""
        facts = list(briefing.verified_code_and_env_facts)
        if slot.active_item_id:
            with suppress(FileNotFoundError):
                item = self.exploration_pool.get(slot.active_item_id)
                item_dir = self.exploration_pool.item_directory(slot.active_item_id, item.name)
                ws_block = ""
                if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                    ws_lines = collect_workspace_numstat_lines(Path(item.code_workspace_path))
                    if ws_lines:
                        ws_block = "\n" + "\n".join(ws_lines)
                patch_note = f" | safety_patch=`{archive_patch}`" if archive_patch else ""
                facts.append(
                    VerifiedFact(
                        source=str((item_dir / item.exploration_record_path).resolve()),
                        fact=(
                            f"Preserved candidate `#{slot.active_item_id}` (`{item.name}`) in step "
                            f"`{slot.state}` (workspace=`{item.code_workspace_path}`{patch_note}). "
                            f"Inspect existing edits before modifying or submitting.{ws_block}"
                        ),
                    )
                )
        return briefing.model_copy(update={"verified_code_and_env_facts": tuple(facts)})

    async def execute_watchdog_kick(
        self,
        target_member: str,
        *,
        briefing: Turn1Briefing,
        reason: str,
        requires_restudy: bool,
        preserve_node: bool = False,
        sender: str,
    ) -> bool:
        """Execute `<1s` decentralized `kick_and_respawn` on `target_member` and tear down held leases."""
        target = target_member.strip().strip("\"'`").strip()
        slot = self._match_watchdog_explorer_slot(target)
        if slot is not None:
            if slot.state == ExplorerStep.BLIND_CHECK:
                return False
            if slot.state == ExplorerStep.AWAIT_EXPERIMENT and slot.active_item_id == BASELINE_ID:
                return False

            slot_short_name = (
                slot.agent.agent_name
                if slot.agent is not None
                else self.explorers.resolve_slot_seat_name(slot.slot_index, slot.saved_agent_name)
            )
            slot_member_name = (
                slot.agent.get_full_name()
                if slot.agent is not None
                else f"{EXPLORERS_WORKGROUP_NAME}/{slot_short_name}"
            )
            effective_preserve = (
                True
                if slot.active_item_id == BASELINE_ID
                else (preserve_node and slot.active_item_id is not None)
            )
            active_eid = slot.active_item_id
            reset_ws: str | None = None
            snapshot_ws: str | None = None
            archive_patch: str | None = None
            base_ws: str | None = None
            base_commit: str | None = None

            if active_eid:
                with suppress(FileNotFoundError):
                    item = self.exploration_pool.get(active_eid)
                    base_ws, base_commit = await asyncio.to_thread(
                        self._resolve_item_patch_base,
                        item,
                    )
                    if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                        attempts_dir = (
                            self.exploration_pool.item_directory(active_eid, item.name) / "attempts"
                        )
                        seq = (
                            len(list(attempts_dir.glob("attempt-*.patch"))) + 1
                            if attempts_dir.is_dir()
                            else 1
                        )
                        archive_patch = str(attempts_dir / f"attempt-{seq}.patch")
                        if effective_preserve:
                            snapshot_ws = item.code_workspace_path
                        else:
                            reset_ws = item.code_workspace_path

            if slot.state == ExplorerStep.BLIND_CHECK:
                return False

            if effective_preserve:
                slot.kick_preserve_node = True
                slot.kick_reset_target = (
                    slot.state
                    if active_eid == BASELINE_ID
                    else (
                        ExplorerStep.CONCLUDE_EXPLORATION
                        if slot.state == ExplorerStep.CONCLUDE_EXPLORATION
                        else ExplorerStep.IMPLEMENT_AND_PROBE
                    )
                )
                briefing = await asyncio.to_thread(
                    self._enrich_preserved_node_briefing,
                    slot,
                    briefing,
                    archive_patch=archive_patch,
                )
            else:
                slot.kick_preserve_node = False
                if requires_restudy or (preserve_node and slot.state == ExplorerStep.STUDY_PRIMARY):
                    reset_target = (
                        ExplorerStep.STUDY_PRIMARY
                        if self.explorers.primary_study_owner_slot in (None, slot.slot_index)
                        else self.explorers.default_reset_origin()
                    )
                elif not self.has_baseline_item():
                    if preserve_node and slot.state in (
                        ExplorerStep.ADOPT_REFERENCE,
                        ExplorerStep.PREPARE_BASELINE,
                    ):
                        reset_target = slot.state
                    else:
                        reset_target = self.explorers.default_reset_origin()
                else:
                    reset_target = ExplorerStep.SELECT_DIRECTION
                slot.kick_reset_target = reset_target

            if active_eid and active_eid != BASELINE_ID:
                await teardown_kicked_explorer_slot_lease(
                    self.experiments,
                    active_item_id=active_eid,
                    explorer_member_name=slot_member_name,
                    kick_reason=reason,
                    preserve_node=effective_preserve,
                    notify_waiters=False,
                )

            live_agent = slot.agent
            if live_agent is not None:
                directive = KickDirective(
                    reason=reason,
                    sender=sender,
                    briefing=briefing,
                    reset_workspace_path=reset_ws,
                    snapshot_workspace_path=snapshot_ws,
                    archive_patch_path=archive_patch,
                    base_workspace_path=base_ws,
                    base_git_commit=base_commit,
                )
                was_mid_turn = (
                    live_agent.foreground_turn_lock.locked() or live_agent.agent_runtime.turn_active
                )
                kicked = await live_agent.kick_and_respawn(directive)
                if kicked or slot.agent is not None:
                    if kicked and not was_mid_turn:
                        self.explorers.apply_resting_kick_transition(
                            slot,
                            effective_preserve=effective_preserve,
                            kick_reason=reason,
                        )
                        self.save_checkpoint()
                    if active_eid and (ev := self.experiments.item_events.get(active_eid)):
                        ev.set()
                    self.explorers.wake_all(reconsider_parked=False)
                    return kicked
                slot_short_name = slot.saved_agent_name or live_agent.agent_name
                slot_member_name = f"{EXPLORERS_WORKGROUP_NAME}/{slot_short_name}"

            base_checkout = Path(base_ws) if base_ws else None
            if reset_ws:
                await asyncio.to_thread(
                    archive_and_reset_git_workspace,
                    Path(reset_ws),
                    Path(archive_patch) if archive_patch else None,
                    base_checkout=base_checkout,
                    base_git_commit=base_commit,
                )
            elif snapshot_ws and archive_patch:
                await asyncio.to_thread(
                    snapshot_git_workspace_patch,
                    Path(snapshot_ws),
                    Path(archive_patch),
                    base_checkout=base_checkout,
                    base_git_commit=base_commit,
                )

            exp_group = self.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
            next_short = await asyncio.to_thread(
                retire_unspawned_member_onto_successor_seat,
                self,
                exp_group,
                slot_short_name,
                role_name=ExplorerAgent.role_name,
                reason=reason,
                briefing=briefing,
                kind=briefing.kind,
                force_advance=(active_eid is not None),
            )
            slot.saved_agent_name = next_short
            self.explorers.apply_resting_kick_transition(
                slot,
                effective_preserve=effective_preserve,
                kick_reason=reason,
            )
            self.save_checkpoint()
            self.publish_agent_states()
            await sync_workflow_sidebar_panes(self)
            if active_eid and (ev := self.experiments.item_events.get(active_eid)):
                ev.set()
            self.explorers.wake_all(reconsider_parked=False)
            return True

        workgroup_exp_members = tuple(
            member for wg in tuple(self.workgroups.values()) for member in wg.agents.values()
        )
        live_exp_members = tuple(
            m
            for m in dict.fromkeys(
                (
                    *tuple(self.agent_scheduler.active_agents),
                    *tuple(self.agent_scheduler.dormant_agents),
                    *workgroup_exp_members,
                )
            )
            if not m.agent_runtime.closed
            and m.state not in (AgentState.RETIRED, AgentState.FAILED)
            and m.role_name == ExperimenterAgent.role_name
            and m.role_name in self.watchdog_preemptable_role_names
        )
        exp_by_full = {m.get_full_name(): m for m in live_exp_members}
        matched_exp_full = resolve_canonical_member_target(target, tuple(exp_by_full))
        exp_member = exp_by_full.get(matched_exp_full) if matched_exp_full is not None else None
        if exp_member is not None:
            await teardown_owner_experiment_leases(
                self.experiments,
                exp_member.agent_name,
                reason=f"Watchdog kick on {exp_member.get_full_name()}: {reason}",
                requeue=True,
            )
            kicked = await exp_member.kick_and_respawn(
                KickDirective(
                    reason=reason,
                    sender=sender,
                    briefing=briefing,
                )
            )
            self.experiments.notify_queue()
            return kicked

        experimenter_short = self._match_watchdog_experimenter_seat(target)
        if experimenter_short is None:
            return False

        prior_exp_full = f"{EXPERIMENTERS_WORKGROUP_NAME}/{experimenter_short}"
        await teardown_owner_experiment_leases(
            self.experiments,
            experimenter_short,
            reason=f"Watchdog kick on {prior_exp_full}: {reason}",
            requeue=True,
        )
        exp_group = self.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
        slot_names_now = self.experiments.active_slot_agent_names()
        if experimenter_short in self.experiments.saved_agent_names:
            worker_idx = self.experiments.saved_agent_names.index(experimenter_short)
        elif experimenter_short in slot_names_now:
            worker_idx = slot_names_now.index(experimenter_short)
        else:
            worker_idx = max(0, parse_member_seat_and_generation(experimenter_short)[1] - 1)
        next_exp_short = await asyncio.to_thread(
            retire_unspawned_member_onto_successor_seat,
            self,
            exp_group,
            experimenter_short,
            role_name=ExperimenterAgent.role_name,
            reason=reason,
            briefing=briefing,
            kind=briefing.kind,
        )
        self.experiments._set_worker_saved_agent_name(worker_idx, next_exp_short)
        self.save_checkpoint()
        self.publish_agent_states()
        await sync_workflow_sidebar_panes(self)
        self.experiments.mark_proactive_infra_dirty()
        self.experiments.notify_queue()
        return True

    async def execute_watchdog_pool_repair(
        self,
        *,
        invalidate_node_ids: Sequence[str],
        demote_mature_node_ids: Sequence[str],
        role_quotas: Mapping[str, int | Literal["unlimited"]],
        reason: str,
    ) -> dict[str, object]:
        """Apply verified measurement invalidation (with lease teardown), `mature` demotion, or quota repair."""
        invalidated: list[str] = []
        demoted: list[str] = []
        for raw_id in invalidate_node_ids:
            eid = raw_id.strip().lstrip("#")
            if eid and eid != BASELINE_ID:
                with suppress(FileNotFoundError):
                    self.exploration_pool.get(eid)
                    await teardown_invalidated_node_lease(
                        self.experiments,
                        eid,
                        invalidation_reason=reason,
                    )
                    self.exploration_pool.invalidate_measurements(
                        eid,
                        f"Watchdog invalidated measurements: {reason}",
                    )
                    invalidated.append(eid)
        for raw_id in demote_mature_node_ids:
            eid = raw_id.strip().lstrip("#")
            if eid and eid != BASELINE_ID:
                with suppress(FileNotFoundError):
                    item = self.exploration_pool.get(eid)
                    if item.status == "mature":
                        self.exploration_pool.update(
                            eid,
                            status="retired",
                            adopted_conditions=[],
                            branch_stop_reason=f"Demoted by Watchdog: {reason}",
                        )
                        demoted.append(eid)
        updated_quotas = await self.apply_watchdog_role_quotas(
            role_quotas,
            required_role_names=self.required_team_role_names,
        )
        if updated_quotas:
            self.ensure_worker_pool_capacity()
            if rev := self.task.current_task:
                await self.checker_sidecar.ensure_ready_if_enabled(rev)
            self.notify_knowledge_curation_progress()
            self.watchdog_wake.set()
            await self.explorers.rotate_over_quota_idle_agents()
            await self.experiments.rotate_over_quota_idle_agents()
            self.experiments.notify_queue()
        self.explorers.wake_all()
        if invalidated or demoted or updated_quotas:
            self.save_checkpoint()
        if demoted:
            await asyncio.to_thread(self.refresh_codebase_hotspots)
            self.notify_knowledge_curation_progress()
        return {
            "invalidated": invalidated,
            "demoted": demoted,
            "updated_role_quotas": updated_quotas,
        }

    def restore_active_workflow_overlay(self) -> None:
        """Restore `self.active_overlay` (and prior fallback entry) from `<session>/runtime/active_workflow.json` on resume."""
        state_path = self.active_workflow_state_path()
        if not state_path.is_file():
            return
        try:
            payload = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return
        if not isinstance(payload, Mapping):
            return

        status = str(payload.get("status") or "").strip()
        if status == "active":
            raw_target = str(payload.get("workflow_dir") or "").strip()
        elif status in ("rolled_back", "rejected"):
            raw_target = str(payload.get("fallback_dir") or "").strip()
        else:
            return
        if not raw_target:
            return

        saved_host_spec = str(payload.get("host_workflow_spec") or "").strip()
        current_host_spec = str(self.config.workflow_name).strip()
        launch_dir = resolve_local_workflow_spec_dir(current_host_spec)
        saved_host_dir = (
            resolve_local_workflow_spec_dir(
                rebase_session_internal_path(saved_host_spec, self.session_directory)
            )
            if saved_host_spec
            else None
        )
        is_portable_launch = (
            launch_dir is not None and launch_dir.name == PORTABLE_WORKFLOW_DIR_NAME
        )
        saved_record_spec = ""
        record_file = self.runtime_directory / WorkflowConfig.SESSION_RECORD_NAME
        if record_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                rec = json.loads(record_file.read_text(encoding="utf-8"))
                if isinstance(rec, Mapping):
                    saved_record_spec = str(rec.get("workflow_spec") or "").strip()
        is_default_builtin_config = (
            current_host_spec == self.workflow_name and saved_record_spec == saved_host_spec
        )
        if (
            saved_host_spec
            and current_host_spec != saved_host_spec
            and not is_portable_launch
            and not is_default_builtin_config
            and (
                launch_dir is None
                or saved_host_dir is None
                or launch_dir.resolve() != saved_host_dir.resolve()
            )
        ):
            return

        target_dir = resolve_saved_overlay_directory(
            self.session_directory,
            raw_target,
            allow_portable_active=(status == "active"),
        )
        if target_dir is None or (
            launch_dir is not None and target_dir.resolve() == launch_dir.resolve()
        ):
            return

        try:
            overlay = compile_workflow_overlay(self, target_dir.resolve())
        except OVERLAY_COMPILE_ERRORS as error:
            logger.warning(
                "Skipping unresolvable saved active workflow overlay {}: {}",
                target_dir,
                error,
            )
            return

        if status == "active":
            raw_prev = str(payload.get("previous_workflow_dir") or "").strip()
            if raw_prev:
                prev_dir = resolve_saved_overlay_directory(
                    self.session_directory,
                    raw_prev,
                    allow_portable_active=False,
                )
                if (
                    prev_dir is not None
                    and prev_dir.resolve() != overlay.package_dir
                    and (launch_dir is None or prev_dir.resolve() != launch_dir.resolve())
                ):
                    with suppress(*OVERLAY_COMPILE_ERRORS):
                        self.overlay_fallback_stack.append(
                            compile_workflow_overlay(self, prev_dir.resolve())
                        )

        self._snapshot_overlay_packages(overlay)
        self.active_overlay = overlay
        self.apply_active_overlay_assets()

    def restore_pinned_node_overlays(self) -> None:
        """Reconstruct `self.node_overlays` from `ExplorationItem.workflow_source` on resume."""
        current_source = self.active_workflow_source()
        root_source = str(self.config.workflow_name)
        cached_by_dir: dict[Path, WorkflowOverlay] = {}
        for item in self.exploration_pool.list():
            eid = item.exploration_id
            src = item.workflow_source
            if not eid or item.status not in ACTIVE_EXPLORATION_STATUSES:
                continue
            if not src or src == current_source:
                continue
            if src == root_source:
                self.node_overlays[eid] = None
                continue
            src_path = Path(rebase_session_internal_path(src, self.session_directory)).expanduser()
            if src_path.is_file() and src_path.name == "workflow.py":
                src_path = src_path.parent
            if not src_path.is_dir():
                archived = resolve_archived_workflow_source(self.session_directory, src)
                if archived is None:
                    continue
                src_path = archived
            resolved = src_path.resolve()
            if resolved not in cached_by_dir:
                try:
                    cached_by_dir[resolved] = compile_workflow_overlay(self, resolved)
                except OVERLAY_COMPILE_ERRORS as error:
                    logger.warning(
                        "Skipping unresolvable pinned node overlay {} for #{}: {}",
                        resolved,
                        eid,
                        error,
                    )
            if resolved in cached_by_dir:
                self.node_overlays[eid] = cached_by_dir[resolved]

    def pin_node_workflow(self, exploration_id: str) -> None:
        """Pin the active workflow overlay onto `exploration_id` so in-flight rules stay consistent."""
        self.prune_settled_node_overlays()
        if exploration_id:
            self.node_overlays.setdefault(exploration_id, self.active_overlay)

    def prune_settled_node_overlays(self) -> None:
        """Drop settled node pins and evict unused dynamic overlays."""
        if not self.node_overlays:
            return
        dropped_list: list[WorkflowOverlay] = []
        for eid in tuple(self.node_overlays):
            try:
                settled = self.exploration_pool.get(eid).status not in ACTIVE_EXPLORATION_STATUSES
            except FileNotFoundError:
                settled = True
            if settled and (dropped := self.node_overlays.pop(eid, None)) is not None:
                dropped_list.append(dropped)
        for dropped in dropped_list:
            self.evict_overlay_if_unused(dropped)

    def evict_overlay_if_unused(self, overlay: WorkflowOverlay | None) -> None:
        """Evict `overlay`'s dynamic `sys.modules` entry once unreferenced."""
        if overlay is None:
            return
        referenced: set[type[TaskDefaultWorkflow]] = set()
        if self.active_overlay is not None:
            referenced.add(self.active_overlay.workflow_cls)
        for stacked in self.overlay_fallback_stack:
            referenced.add(stacked.workflow_cls)
        for pinned in self.node_overlays.values():
            if pinned is not None:
                referenced.add(pinned.workflow_cls)
        if overlay.workflow_cls not in referenced:
            evict_dynamic_workflow_package(
                overlay.workflow_cls,
                force=False,
                ignore_referrers=(overlay, overlay.delegate),
            )

    async def activate_workflow_directory(self, candidate_dir: Path) -> WorkflowOverlay:
        """Hot-switch this live session to `candidate_dir` while pinning in-flight nodes.

        Called directly or by `watch_workflow_switches` on `<session>/runtime/.workflow-switch`.

        Hot-switch & rollback flow:
            compile_workflow_overlay(candidate_dir)
                --> archive prior workflow snapshot + pin in-flight nodes to prior overlay
                --> push prior active_overlay onto fallback stack (max 3) & mount new overlay
                --> apply_active_overlay_assets() + write active_workflow.json + sync_live_overlay_team()
                --> [on subsequent hook/template fault]: rollback_overlay() in <1ms to fallback stack
        """
        overlay = await asyncio.to_thread(compile_workflow_overlay, self, candidate_dir)
        if overlay.resolved_extra_knowledge or overlay.resolved_extra_skills:
            await asyncio.to_thread(self._snapshot_overlay_packages, overlay)
        switched_at = round(self.task.elapsed_seconds, 3)
        with suppress(OSError):
            await asyncio.to_thread(
                archive_prior_session_workflow,
                self.session_directory,
                overlay.package_dir,
                action="hot_switch",
                switched_at_elapsed_seconds=switched_at,
            )
        for item in self.exploration_pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                self.pin_node_workflow(item.exploration_id)

        previous_dir = (
            self.active_overlay.package_dir
            if self.active_overlay is not None
            and self.active_overlay.package_dir != overlay.package_dir
            else None
        )
        if (
            self.active_overlay is not None
            and self.active_overlay.package_dir != overlay.package_dir
        ):
            self.overlay_fallback_stack.append(self.active_overlay)
            while len(self.overlay_fallback_stack) > MAX_OVERLAY_FALLBACK_STACK:
                dropped = self.overlay_fallback_stack.pop(0)
                self.evict_overlay_if_unused(dropped)
        self.active_overlay = overlay
        self.apply_active_overlay_assets()
        if not self.storage_abandoned:
            await asyncio.to_thread(
                write_active_workflow_state,
                self.session_directory,
                host_workflow_spec=str(self.config.workflow_name),
                status="active",
                workflow_dir=overlay.package_dir,
                class_name=overlay.workflow_cls.__name__,
                previous_dir=previous_dir,
                switched_at_elapsed_seconds=switched_at,
            )
        await self.sync_live_overlay_team()
        return overlay

    async def watch_workflow_switches(self) -> None:
        """Watch `<session>/runtime/.workflow-switch` for live workflow directory hot-switches."""
        request_file = self.workflow_switch_request_path(self.session_directory)
        while not self.shutting_down:
            if request_file.is_file():
                raw_target = ""
                try:
                    raw_target = request_file.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    raw_target = ""
                finally:
                    request_file.unlink(missing_ok=True)
                if raw_target:
                    try:
                        await self.activate_workflow_directory(Path(raw_target))
                    except OVERLAY_COMPILE_ERRORS as error:
                        logger.warning("Rejected live workflow switch to {}: {}", raw_target, error)
                        if not self.storage_abandoned:
                            err_tb = traceback.format_exc()
                            await asyncio.to_thread(
                                write_active_workflow_state,
                                self.session_directory,
                                host_workflow_spec=str(self.config.workflow_name),
                                status="rejected",
                                workflow_dir=Path(raw_target).expanduser(),
                                fallback_dir=(
                                    self.active_overlay.package_dir if self.active_overlay else None
                                ),
                                error=err_tb,
                                switched_at_elapsed_seconds=self.task.elapsed_seconds,
                            )
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)

    def on_session_knowledge_refreshed(self) -> None:
        """Sync `base_knowledge_roots`, active overlay assets, idle worker prompts, and `report.md`."""
        self.base_knowledge_roots = self.effective_knowledge_roots() or tuple(
            Path(p).resolve() for p in self.knowledge_dirs
        )
        super().on_session_knowledge_refreshed()
        if hasattr(self, "explorers"):
            self.apply_active_overlay_assets()

    def _snapshot_overlay_packages(self, overlay: WorkflowOverlay) -> None:
        """Materialize pre-resolved overlay `knowledge` and `skills` into session snapshots."""
        if overlay.resolved_extra_knowledge:
            self.session_knowledge = snapshot_session_knowledge(
                self.session_directory,
                overlay.resolved_extra_knowledge,
                additive=True,
            )
            self._sync_scheduler_available_knowledge()
            self.base_knowledge_roots = (
                self.effective_knowledge_roots() or self.base_knowledge_roots
            )
        if overlay.resolved_extra_skills:
            self.session_skills = snapshot_session_skills(
                self.session_directory,
                overlay.resolved_extra_skills,
                additive=True,
            )
            self._sync_scheduler_available_skills()

    def apply_active_overlay_assets(self) -> None:
        """Sync `knowledge_store.package_roots`, `explorer_quota_cap`, extra tools, and system prompts."""
        overlay = self.active_overlay
        if overlay is None:
            self.knowledge_store.package_roots = self.base_knowledge_roots
            cap = type(self).explorer_quota_cap
        else:
            self.knowledge_store.package_roots = tuple(
                dict.fromkeys((*overlay.knowledge_dirs, *self.base_knowledge_roots))
            )
            raw_cap = getattr(overlay.workflow_cls, "explorer_quota_cap", None)
            cap = (
                raw_cap
                if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) and raw_cap >= 1
                else None
            )
        self.explorer_quota_cap = cap
        for member in (
            *tuple(self.agent_scheduler.active_agents),
            *tuple(self.agent_scheduler.dormant_agents),
        ):
            member.agent_runtime.skill_directories = member.mounted_skill_directories()
            member.sync_extra_role_tools(self.extra_role_tools(member))
            if isinstance(member, ExperimenterAgent) or (
                isinstance(member, ExplorerAgent)
                and (member.bound_slot is None or member.bound_slot.active_item_id is None)
            ):
                member.refresh_system_prompt()
        self.explorers.wake_all()

    async def sync_live_overlay_team(self) -> None:
        """Re-apply `effective_team_roles` onto `AgentScheduler` and sidecars after hot-switch."""
        current_rev = self.task.current_task
        if current_rev is None or self.syncing_overlay_team:
            return
        self.syncing_overlay_team = True
        try:
            team = current_rev.task_submission.agent_team
            effective_roles = await self.with_standby_harness_allocations(
                self.effective_team_roles(team.roles),
                constraints=current_rev.task_submission.constraints,
            )
            async with self.agent_scheduler.role_quota_update(
                effective_roles,
                auto_compact_tokens=team.effective_auto_compact_tokens,
                elastic_slots=team.elastic_slots,
            ):
                pass
            await self.checker_sidecar.ensure_ready_if_enabled(current_rev)
            self.notify_knowledge_curation_progress()
            self.ensure_worker_pool_capacity()
            self.explorers.wake_all()
            self.experiments.notify_queue()
        finally:
            self.syncing_overlay_team = False

    def rollback_overlay(
        self,
        failed_overlay: WorkflowOverlay,
        hook_name: str,
        error: BaseException,
    ) -> None:
        """Roll back a faulting `WorkflowOverlay` in `<1ms` to the previous healthy version."""
        _ = hook_name
        tb = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        was_active = self.active_overlay is failed_overlay
        self.rolled_back_overlays.add(failed_overlay.workflow_cls)
        self.overlay_fallback_stack = [
            c
            for c in self.overlay_fallback_stack
            if c.workflow_cls is not failed_overlay.workflow_cls
        ]
        for nid in [
            eid
            for eid, pinned in self.node_overlays.items()
            if pinned is not None and pinned.workflow_cls is failed_overlay.workflow_cls
        ]:
            self.node_overlays.pop(nid, None)
        if was_active:
            next_overlay: WorkflowOverlay | None = None
            while self.overlay_fallback_stack:
                cand = self.overlay_fallback_stack.pop()
                if cand.workflow_cls not in self.rolled_back_overlays:
                    next_overlay = cand
                    break
            self.active_overlay = next_overlay
            self.apply_active_overlay_assets()
            if not self.syncing_overlay_team and not self.shutting_down and self.task.current_task:
                with suppress(RuntimeError):
                    loop = asyncio.get_running_loop()
                    if self.overlay_resync_task is None or self.overlay_resync_task.done():
                        self.overlay_resync_task = loop.create_task(self.sync_live_overlay_team())
            fallback_target = self.active_overlay.package_dir if self.active_overlay else None
            switched_at = round(self.task.elapsed_seconds, 3)
            with suppress(OSError):
                append_workflow_transition_history(
                    self.session_directory,
                    action="rollback",
                    previous_workflow_spec=str(failed_overlay.package_dir),
                    next_workflow_spec=(
                        str(fallback_target) if fallback_target else str(self.config.workflow_name)
                    ),
                    switched_at_elapsed_seconds=switched_at,
                )
            if not self.storage_abandoned:
                write_active_workflow_state(
                    self.session_directory,
                    host_workflow_spec=str(self.config.workflow_name),
                    status="rolled_back",
                    workflow_dir=failed_overlay.package_dir,
                    class_name=failed_overlay.workflow_cls.__name__,
                    fallback_dir=fallback_target,
                    error=tb,
                    switched_at_elapsed_seconds=switched_at,
                    snapshot_portable=False,
                )
        evict_dynamic_workflow_package(failed_overlay.workflow_cls, force=True)

    def invoke_overlay_hook(
        self,
        hook_name: str,
        default_fn: Callable[..., Any],
        *args: object,
        overlay: WorkflowOverlay | None = None,
        allow_validation_rejection: bool = False,
        **kwargs: object,
    ) -> Any:
        """Invoke `hook_name` on `overlay`, rolling back in `<1ms` on unhandled runtime errors.

        Intentional validation rejections raised as `WorkflowValidationError` (or `ToolError`) from
        `validate_*` hooks (`allow_validation_rejection=True`) propagate to the calling MCP tool;
        accidental `ValueError` exceptions (`json.JSONDecodeError`, `pydantic.ValidationError`, parse
        faults) and `OVERLAY_HOOK_RUNTIME_ERRORS` trigger `<1ms` `rollback_overlay`.
        """
        target = self.dispatch_overlay(self.active_overlay if overlay is None else overlay)
        if target is None:
            return default_fn(*args, **kwargs)
        candidate_fn = getattr(target.workflow_cls, hook_name, None)
        root_fn = getattr(type(self), hook_name, None)
        base_fn = getattr(TaskDefaultWorkflow, hook_name, None)
        if not callable(candidate_fn) or candidate_fn is root_fn or candidate_fn is base_fn:
            return default_fn(*args, **kwargs)
        try:
            return candidate_fn(target.delegate, *args, **kwargs)
        except (WorkflowValidationError, ToolError) as error:
            if allow_validation_rejection:
                raise
            self.rollback_overlay(target, hook_name, error)
        except OVERLAY_HOOK_RUNTIME_ERRORS as error:
            self.rollback_overlay(target, hook_name, error)
        return default_fn(*args, **kwargs)

    # ------------------------------------------------------------------
    # Public Custom Workflow SDK hooks (`docs/workflows.md`)
    # ------------------------------------------------------------------

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Prioritize Stigmergy task requirements, profile, runbook, and frontier brief paths."""
        if agent.role_name == "Checker":
            return ()
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is None:
            return self.default_compaction_reanchor_paths(agent)
        raw = self.invoke_overlay_hook(
            "compaction_reanchor_paths",
            self.default_compaction_reanchor_paths,
            agent,
            overlay=overlay,
        )
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            self.rollback_overlay(
                overlay, "compaction_reanchor_paths", TypeError("Expected Sequence[Path]")
            )
            return self.default_compaction_reanchor_paths(agent)
        return tuple(
            Path(item) for item in raw if isinstance(item, (str, Path)) and Path(item).is_file()
        )

    def handoff_sections(self, agent: BaseAgent) -> tuple[HandoffSection, ...]:
        """Return task-pool Turn-1 handoff sections for non-blind roles."""
        if agent.role_name == "Checker":
            return ()
        base_fn = super().handoff_sections
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is None:
            return base_fn(agent)
        raw = self.invoke_overlay_hook(
            "handoff_sections",
            base_fn,
            agent,
            overlay=overlay,
        )
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            self.rollback_overlay(
                overlay, "handoff_sections", TypeError("Expected Sequence[HandoffSection]")
            )
            return base_fn(agent)
        return tuple(raw)  # type: ignore[arg-type]

    def effective_team_roles(
        self,
        roles: Mapping[str, Sequence[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Return non-entry team role allocations derived from `TaskSubmission.agent_team.roles`."""
        base_roles = {
            name: list(allocs)
            for name, allocs in roles.items()
            if name != CoordinatorAgent.role_name
        }
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is None:
            return base_roles
        raw = self.invoke_overlay_hook(
            "effective_team_roles",
            lambda r: r,
            base_roles,
            overlay=overlay,
        )
        try:
            return normalize_team_role_allocations(
                raw,
                allowed_roles={*self.agent_roles, *self.companion_role_names},
                required_role_names=self.required_team_role_names,
                entry_role_name=CoordinatorAgent.role_name,
            )
        except (TypeError, ValueError) as error:
            self.rollback_overlay(overlay, "effective_team_roles", error)
            return base_roles

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Return workflow-injected extra MCP tools for `agent`."""
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is None:
            return super().extra_role_tools(agent)
        raw = self.invoke_overlay_hook(
            "extra_role_tools",
            super().extra_role_tools,
            agent,
            overlay=overlay,
        )
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            self.rollback_overlay(
                overlay, "extra_role_tools", TypeError("Expected Sequence[AgentTool]")
            )
            return super().extra_role_tools(agent)
        return tuple(tool for tool in raw if callable(tool))

    def extra_subflow_workers(
        self,
        workspace_id: str,
        start_revision: TaskRevision,
    ) -> Sequence[Coroutine[Any, Any, object]]:
        """Return any subclass background coroutines supervised alongside exploration."""
        _ = workspace_id, start_revision
        return ()

    def validate_direction_submission(
        self,
        submission: ExplorationSubmission,
        record_markdown: str | None = None,
    ) -> None:
        """Validate a derived candidate direction proposal before SQLite registration."""
        if not submission.parent_exploration_ids:
            raise WorkflowValidationError(
                "Derived exploration proposals require at least one parent anchor in `parent_exploration_ids`."
            )
        effective_record = (
            render_exploration_record_markdown(
                ExplorationItem(**submission.model_dump(), status="exploring")
            )
            if record_markdown is None
            else record_markdown
        )
        if not effective_record.strip():
            raise WorkflowValidationError(
                "Provide a non-empty mechanism hypothesis and expected net delta in `description`."
            )
        if (
            submission.code_workspace_path is not None
            and not Path(submission.code_workspace_path).expanduser().is_dir()
        ):
            raise WorkflowValidationError(
                f"Declared `code_workspace_path` does not exist on disk: `{submission.code_workspace_path}`."
            )
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is not None:
            self.invoke_overlay_hook(
                "validate_direction_submission",
                lambda _s, _r: None,
                submission,
                effective_record,
                overlay=overlay,
                allow_validation_rejection=True,
            )

    def validate_exploration_submission(
        self,
        item: ExplorationItem,
        *,
        record_markdown: str | None = None,
        experiment_spec: str | None,
        evaluation_mode: EvaluationMode | None,
    ) -> None:
        """Validate physical submission contracts and dispatch optional workflow-overlay hooks."""
        effective_record = (
            render_exploration_record_markdown(item) if record_markdown is None else record_markdown
        )
        if not effective_record.strip():
            raise WorkflowValidationError(
                "Provide a non-empty `description` and concise `probe_summary` when submitting an exploration update."
            )
        if (
            evaluation_mode is not None
            and not (experiment_spec or "").strip()
            and not item.target_metrics
        ):
            raise WorkflowValidationError(
                "Pass concrete evaluation flags/invariants in `experiment_spec` or declare `target_metrics` before queuing an experiment."
            )
        overlay = self.overlay_for_node(item.exploration_id)
        if overlay is not None:
            self.invoke_overlay_hook(
                "validate_exploration_submission",
                lambda *_a, **_kw: None,
                item,
                overlay=overlay,
                allow_validation_rejection=True,
                record_markdown=effective_record,
                experiment_spec=experiment_spec,
                evaluation_mode=evaluation_mode,
            )

    def validate_experiment_report(
        self,
        item: ExplorationItem,
        report: ExperimentReport,
    ) -> None:
        """Validate physical cleanup, evidence, and `artifacts/` contracts on `ExperimentReport` before persisting."""
        if not report.resources_released:
            raise WorkflowValidationError(
                "Release all per-item processes, ports, and hardware locks and set `resources_released=true` in `experiment_report.json` before submitting."
            )
        if not (report.summary or "").strip() and not report.text.strip():
            raise WorkflowValidationError(
                "Provide a non-empty `experiment_summary` in `experiment_report.json` before submitting."
            )
        valid_rows = [m for m in report.measurements if m.status == "valid"]
        if valid_rows:
            if any(m.value is None or not m.evidence.strip() for m in valid_rows):
                raise WorkflowValidationError(
                    "Every `'valid'` measurement row requires a finite numeric `value` and a non-empty `evidence` citation."
                )
            if not any(cmd.strip() for cmd in report.experiment_commands):
                raise WorkflowValidationError(
                    "Record the executed evaluation command(s) in `experiment_commands` when reporting `'valid'` measurements."
                )
            if (
                item.code_workspace_path
                and not Path(item.code_workspace_path).expanduser().is_dir()
            ):
                raise WorkflowValidationError(
                    f"Candidate workspace `{item.code_workspace_path}` is missing on disk for `'valid'` report submission."
                )
            if item.exploration_id:
                item_dir: Path | None = None
                with suppress(FileNotFoundError):
                    self.exploration_pool.get(item.exploration_id)
                    item_dir = self.exploration_pool.item_directory(item.exploration_id, item.name)
                if item_dir is not None:
                    artifacts_dir = item_dir / "artifacts"
                    has_artifacts = False
                    if artifacts_dir.is_dir():
                        with suppress(OSError):
                            has_artifacts = any(artifacts_dir.iterdir())
                    if not has_artifacts:
                        raise WorkflowValidationError(
                            f"Reporting `'valid'` measurements on `#{item.exploration_id}` requires non-empty raw evaluation outputs under `{artifacts_dir}`."
                        )
        overlay = self.overlay_for_node(item.exploration_id)
        if overlay is not None:
            self.invoke_overlay_hook(
                "validate_experiment_report",
                lambda _i, _r: None,
                item,
                report,
                overlay=overlay,
                allow_validation_rejection=True,
            )

    def validate_conclusion_submission(
        self,
        item: ExplorationItem,
        *,
        action: NextAction,
        analysis_summary: str,
        adopted_conditions: Sequence[str],
        publish: bool,
        conclusion_markdown: str | None = None,
    ) -> None:
        """Validate physical workspace and `'valid'`-measurement backing on conclusion or promotion submissions."""
        if not analysis_summary.strip():
            raise WorkflowValidationError(
                "Provide a non-empty `analysis_summary` explaining the measured outcome or promotion basis."
            )
        clean_adopted = [c.strip() for c in adopted_conditions if c and c.strip()]
        if (publish or action == "finish") and item.exploration_id != BASELINE_ID:
            if item.drifted_during_measurement() or (
                item.verified_workspace_fingerprint
                and item.submitted_workspace_fingerprint
                and item.verified_workspace_fingerprint != item.submitted_workspace_fingerprint
            ):
                raise WorkflowValidationError(
                    f"Cannot promote `#{item.exploration_id}` because its workspace fingerprint "
                    f"drifted from the measured checkout "
                    f"(`submitted={item.submitted_workspace_fingerprint}`, "
                    f"`verified={item.verified_workspace_fingerprint}`). Re-evaluate the current "
                    "checkout first."
                )
            if (
                self.has_team_experimenter()
                and (
                    item.prior_retry_evaluations
                    or item.prior_stage_evaluations
                    or item.experiment_result is not None
                    or item.measurements
                )
                and not (
                    item.measurements
                    and (
                        not item.code_workspace_path
                        or item.verified_workspace_fingerprint is not None
                    )
                )
            ):
                raise WorkflowValidationError(
                    f"Cannot promote `#{item.exploration_id}` without settled measurements "
                    "matching its verified workspace fingerprint."
                )
            if item.code_workspace_path:
                ws_dir = Path(item.code_workspace_path).expanduser()
                if not ws_dir.is_dir():
                    raise WorkflowValidationError(
                        f"Cannot promote `#{item.exploration_id}` because its checkout "
                        f"`{item.code_workspace_path}` is missing on disk."
                    )
                if item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint:
                    live_fp = compute_workspace_fingerprint(ws_dir.resolve())
                    if (
                        item.verified_workspace_fingerprint
                        and live_fp != item.verified_workspace_fingerprint
                    ):
                        raise WorkflowValidationError(
                            f"Cannot promote `#{item.exploration_id}` because live checkout "
                            f"`{ws_dir}` (`{live_fp}`) was modified after measurement "
                            f"(`verified={item.verified_workspace_fingerprint}`). Re-evaluate or "
                            "revert unmeasured edits first."
                        )
                    if (
                        item.submitted_workspace_fingerprint
                        and live_fp != item.submitted_workspace_fingerprint
                    ):
                        raise WorkflowValidationError(
                            f"Cannot promote `#{item.exploration_id}` because live checkout "
                            f"`{ws_dir}` (`{live_fp}`) was modified after submission "
                            f"(`submitted={item.submitted_workspace_fingerprint}`). Re-submit and "
                            "verify the current checkout first."
                        )
            if clean_adopted:
                adoptable = set(item.adoptable_conditions)
                unbacked = [cond for cond in clean_adopted if cond not in adoptable]
                if unbacked:
                    raise WorkflowValidationError(
                        f"Cannot adopt condition(s) {unbacked!r} on `#{item.exploration_id}` without all-`'valid'` measurements "
                        f"(adoptable conditions: {sorted(adoptable)!r}); pass `adopted_conditions=[]` for stepping-stone promotions or run a valid evaluation first."
                    )
        overlay = self.overlay_for_node(item.exploration_id)
        if overlay is not None:
            self.invoke_overlay_hook(
                "validate_conclusion_submission",
                lambda *_a, **_kw: None,
                item,
                overlay=overlay,
                allow_validation_rejection=True,
                action=action,
                analysis_summary=analysis_summary,
                adopted_conditions=adopted_conditions,
                publish=publish,
                conclusion_markdown=conclusion_markdown,
            )

    async def on_mature_promoted(self, item: ExplorationItem) -> Path | None:
        """Publish verified deliverables after `BLIND_CHECK` commits `item` as `mature` in SQLite.

        Public Custom Workflow SDK hook (`docs/workflows.md`): subclasses may override this async
        method; the default implementation runs `<session>/shared/on_mature_promoted.py` when
        present with `--session-dir`, `--exploration-id`, `--workspace` and `FRSI_*` environment
        variables, capturing stdout/stderr atomically to `<session>/runtime/hooks/on_mature_promoted-<id>.log`
        without rolling back promotion on non-zero exit.
        """
        return await execute_default_mature_promotion_hook(self, item)

    def extra_prompt_context(self) -> dict[str, object]:
        """Return workflow-scoped Jinja2 variables merged into `render_role_prompt`."""
        intent_file = operator_intent_file_path(self.session_directory)
        policy = self.effective_exploration_policy()
        return {
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
            "overview_report_path": self.overview_report_path,
            "frontier_brief_path": self.frontier_brief_path,
            "pool_directory": self.exploration_pool.directory.resolve(),
            "shared_directory": self.shared_directory,
            "shared_docs": self.shared_docs,
            "shared_cache": self.shared_cache,
            "operator_intent_path": intent_file,
            "operator_intent_exists": intent_file.is_file(),
            "target_profile_path": self.target_profile_path,
            "reference_landmarks_path": self.reference_landmarks_path,
            "runbook_path": self.runbook_path,
            "network_reachability": (
                self.checkpoint.network_reachability
                or os.environ.get(NETWORK_REACHABILITY_ENV_VAR, "").strip().lower()
                or "unknown"
            ),
            "knowledge_store": self.knowledge_store,
            "reference_sessions": self.reference_sessions,
            "session_skills": self.session_skills,
            "session_skills_directory": (
                (self.session_skills_root / "skills").resolve() if self.session_skills else None
            ),
            "session_knowledge": self.session_knowledge,
            "session_knowledge_directory": (
                self.session_knowledge_root.resolve() if self.session_knowledge else None
            ),
            "pace_telemetry": self.pace_telemetry(),
            "has_experimenter": self.has_team_experimenter(),
            "exploration_policy": policy,
            "max_inflight_syntheses": policy.max_inflight_syntheses,
            "min_non_merge_nodes_between_syntheses": policy.min_non_merge_nodes_between_syntheses,
            "impasse_restudy_streak": policy.impasse_restudy_streak,
            "knowledge_curation_interval": policy.knowledge_curation_interval,
            "watchdog_reflection_interval": policy.watchdog_reflection_interval,
        }

    def active_prompt_context(self, exploration_id: str | None = None) -> dict[str, object]:
        """Return active workflow and node-pinned overlay Jinja2 variables for `exploration_id`."""
        overlay = self.overlay_for_node(exploration_id)
        base_ctx = dict(self.extra_prompt_context())
        if overlay is not None:
            extra = self.invoke_overlay_hook(
                "extra_prompt_context",
                lambda: base_ctx,
                overlay=overlay,
            )
            if isinstance(extra, Mapping):
                base_ctx = {**base_ctx, **extra}
        return base_ctx

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, object] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template` across active or node-pinned prompt roots with `<1ms` fault rollback."""
        overlay = self.overlay_for_node(exploration_id)
        merged: dict[str, object] = {
            **self.active_prompt_context(exploration_id),
            **(context or {}),
        }
        if template.startswith("coordinator/"):
            merged.setdefault("global_situation_snapshot", self.global_situation_snapshot())
            merged.setdefault("discoverable_skills", self.discoverable_optional_skills())
            merged.setdefault(
                "discoverable_knowledge",
                self.discoverable_optional_knowledge(),
            )
        if overlay is not None:
            try:
                return render_prompt_from_dirs(template, overlay.prompts_dirs, merged)
            except (TemplateError, TypeError, ValueError) as error:
                self.rollback_overlay(overlay, f"render_role_prompt({template})", error)
        return render_prompt_from_dirs(template, self.prompts_dirs, merged)


def resolve_saved_overlay_directory(
    session_directory: Path,
    raw_target: str,
    *,
    allow_portable_active: bool,
) -> Path | None:
    """Resolve a saved `active_workflow.json` directory across local, portable, or archived snapshots."""
    rebased = rebase_session_internal_path(raw_target, session_directory)
    resolved_dir = resolve_local_workflow_spec_dir(rebased)
    if resolved_dir is not None:
        return resolved_dir
    if allow_portable_active:
        portable_active = (
            WorkflowRunner.runtime_directory(session_directory) / PORTABLE_ACTIVE_WORKFLOW_DIR_NAME
        )
        if (portable_active / "workflow.py").is_file():
            return portable_active.resolve()
    return resolve_archived_workflow_source(session_directory, raw_target)
