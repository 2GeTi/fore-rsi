# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Task-layer `TaskDefaultWorkflow` uniting declarative small-step state graphs, Stigmergy, and overlays.

Preserves 100% of the public Custom Workflow SDK (`docs/workflows.md`), SQLite/JSON storage schemas,
`Work progress` TUI `team_graph_metadata()`, `forersi run/attach/standby/resume/stop/--reference`,
and `<session>/runtime/.workflow-switch` with `<1ms` automatic fault rollback:

    Coordinator (submit_task / rebalance_team_quotas)
        --> ExplorerPoolDriver (EXPLORER_STATE_GRAPH slots)
            +-- ExperimentLeaseTable (EXPERIMENTER_STATE_GRAPH workers & unit leases)
            +-- WorkflowOverlayController (live .workflow-switch & <1ms rollback in overlay.py)
            +-- AttachedCheckerSidecar (fresh cross-family blind promotion & stop checks)
            +-- AttachedWatchdogSidecar (anomaly-triggered steer, kick_and_respawn & pool repair)
            +-> AttachedKnowledgeLiveSidecar (zero-idle-token empirical knowledge curation)
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import time
from collections.abc import Coroutine, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

from jinja2 import TemplateError
from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes.tools.tool_mcp import AgentTool
from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.reporting.frontier_lineage import rank_mature_frontier_nodes
from forersi.sessions.location import read_session_workflow_record
from forersi.utils.paths import safe_expanduser
from forersi.utils.prompt_renderer import render_prompt_from_dirs
from forersi.workflow_runtimes import HandoffSection
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.evaluation.report import ExperimentReport
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.exploration_pool import (
    record_markdown as render_exploration_record_markdown,
)
from forersi.workflow_runtimes.exploration_pool.coordinator_loop import (
    CoordinatorStep,
    run_resident_coordinator_loop,
    write_coordinator_register,
)
from forersi.workflow_runtimes.exploration_pool.operator_intent import (
    operator_intent_file_path,
    record_operator_intent,
)
from forersi.workflow_runtimes.exploration_pool.pool_lifecycle import (
    SESSION_RECOVERY_COALESCE_KEY,
    build_resume_notice,
    collect_checkpoint_retired_records,
    prompt_coordinator_for_resume_decision,
    restore_common_checkpoint_fields,
    start_coordinator_or_standby,
    watch_resume_requests,
    watch_stop_requests,
)
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision, TaskStop
from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow
from forersi.workflow_runtimes.exploration_pool.task_state import (
    ExplorationCadencePolicy,
    resolve_default_knowledge_curation_interval,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.exploration_pool.team_quotas import (
    apply_watchdog_cadence_overrides,
    sync_checkpoint_cadence_overrides,
)
from forersi.workflow_runtimes.handoffs.briefing import Turn1Briefing
from forersi.workflow_runtimes.handoffs.roster import MAX_ON_DEMAND_PARALLEL_CHECKERS
from forersi.workflow_runtimes.knowledge.resolver import SnapshottedKnowledge
from forersi.workflow_runtimes.knowledge.shared_docs import (
    CODEBASE_HOTSPOTS_FILENAME,
    NETWORK_REACHABILITY_ENV_VAR,
)
from forersi.workflow_runtimes.knowledge.skills import SnapshottedSkill
from forersi.workflow_runtimes.monitoring.budget_pacing import redact_worker_budget_figures
from forersi.workflow_runtimes.monitoring.member_snapshot import SavedMemberSpec
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.monitoring.team_queueing import collect_team_queueing_snapshot
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.runtime.run_settlement import (
    drain_tasks_uncancelled,
    run_teardown_sequence,
)
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workspaces.diff_collector import (
    collect_workspace_file_deltas,
    resolve_clean_parent_git_commit,
)
from forersi.workflow_runtimes.workspaces.hotspots import write_codebase_hotspots
from forersi.workflow_runtimes.workspaces.provisioning import (
    compute_workspace_fingerprint,
    is_git_working_tree_dirty,
)
from forersi.workflow_runtimes.workspaces.reclamation import reclaim_retired_workspaces
from forersi.workflows.sidecar.checker.attach import AttachedCheckerSidecar
from forersi.workflows.sidecar.knowledge.live.attach import AttachedKnowledgeLiveSidecar
from forersi.workflows.sidecar.knowledge.probe_env import (
    ResolvedProbeEnvironment,
    apply_probe_shell_environment,
    resolve_target_probe_environment,
)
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
from .coordinator_agent import CoordinatorAgent
from .experimenter_agent import ExperimenterAgent
from .experimenter_driver import ExperimentLeaseTable
from .explorer_agent import ExplorerAgent
from .explorer_driver import ExplorerPoolDriver
from .lease_teardown import (
    drain_active_experiment_leases,
    teardown_saved_checkpoint_leases,
)
from .overlay import (
    BASE_VALIDATED_HOOK,
    WorkflowOverlay,
    WorkflowOverlayController,
    WorkflowValidationError,
    find_non_compositional_overlay_hooks,
    merge_overlay_knowledge_mounts,
    merge_overlay_skill_mounts,
    normalize_team_role_allocations,
)
from .pool_telemetry import (
    build_comparison_catalog_summary,
    build_pace_telemetry,
    build_team_graph_metadata,
    evaluate_team_ratio_imbalance,
    iter_active_saved_member_specs,
    resolve_saved_member_agent_config,
    resolve_sidebar_wait_target,
)
from .promotion_hooks import (
    DEFAULT_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS,
    MATURE_PROMOTION_HOOK_FILENAME,
    MAX_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS,
    MaturePromotionHookRunner,
    execute_default_mature_promotion_hook,
    format_mature_promotion_hook_contract,
)
from .reference_adoption import (
    import_reference_session_knowledge,
    is_uncalibrated_shell_target_profile,
)
from .watchdog_actions import (
    execute_watchdog_kick,
    execute_watchdog_pool_repair,
    execute_watchdog_steers,
    watchdog_kick_block_reason,
)

__all__ = ["TaskDefaultWorkflow"]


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
    default_requires_warm_state_hygiene: ClassVar[bool] = False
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
        self._base_session_skills: tuple[SnapshottedSkill, ...] = ()
        self._base_session_knowledge: tuple[SnapshottedKnowledge, ...] = ()
        self.overlays = WorkflowOverlayController(self)
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.overlays.refresh_base_knowledge_roots()
        self.target_profile_path = (self.shared_directory / self.TARGET_PROFILE_FILENAME).resolve()
        self.reference_landmarks_path = (
            self.shared_directory / self.REFERENCE_LANDMARKS_FILENAME
        ).resolve()
        self.runbook_path = (self.shared_directory / self.RUNBOOK_FILENAME).resolve()
        self.checkpoint = TaskDefaultWorkflowCheckpoint()
        self.coordinator: CoordinatorAgent | None = None

        self._explorer_quota_cap: int | None = type(self)._class_explorer_quota_cap()
        self.promotion_hooks = MaturePromotionHookRunner(self)
        self.checker_sidecar = AttachedCheckerSidecar(
            self,
            parent_prompts_getter=self.active_prompts_dirs,
            validate_conclusion_fn=lambda item, publish, summary: (
                self.validate_conclusion_submission(
                    item,
                    action="start_new_round",
                    analysis_summary=summary,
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
        self._last_ratio_monitor_monotonic: float = 0.0
        self._last_checker_burst_wake_monotonic: float = 0.0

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
        self.overlays.bind_running_loop()
        if self.task.current_task is not None and not self.subworkflow_reparse_task:
            await self.team_quotas.apply_saved_task_quotas(self.task.current_task)
        if self.resume or self.standby:
            self.restore_saved_state()
            if self.task.current_task is not None and not self.subworkflow_reparse_task:
                await self.team_quotas.apply_saved_task_quotas(self.task.current_task)

        needs_operator_update = (
            bool(workspace_id)
            and self.subworkflow_pane_prefix is None
            and self.resume
            and not self.standby
            and (self.task.recorded_stop is not None or self.prior_state == WorkflowState.COMPLETED)
        )
        self.can_clear_task_stop = bool(self.resume or self.standby)

        coordinator = await start_coordinator_or_standby(
            self,
            CoordinatorAgent,
            workspace_id,
            saved_coordinator_name=self.checkpoint.coordinator_name,
        )
        if self.resume and (self.standby or not needs_operator_update):
            coordinator.add_to_inbox(
                build_resume_notice(self, needs_operator_update),
                coalesce_key=SESSION_RECOVERY_COALESCE_KEY,
            )

        self.subflow_tasks.create_task(watch_stop_requests(self))
        self.subflow_tasks.create_task(watch_resume_requests(self))
        self.subflow_tasks.create_task(self.overlays.watch_switches())
        self.subflow_tasks.create_task(self.report_publisher.run_report_publisher_loop())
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
            self.subflow_tasks.create_task(prompt_coordinator_for_resume_decision(self))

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
            await self.team_quotas.apply_saved_task_quotas(revision)
        self.experiments.sync_units_from_revision()
        self.sync_exploration_policy_from_revision()
        self._sync_authorized_worker_concurrency_cap(revision, is_operator_revision=False)
        self._reconcile_unspawned_pool_quotas()
        if self.reference_sessions:
            await asyncio.to_thread(import_reference_session_knowledge, self)
        await self._ensure_codebase_hotspots_if_ready()
        self.task.start_clock()
        self.save_checkpoint()
        self.request_report_refresh()
        self.promotion_hooks.schedule_pending_resume_hooks()

        self._active_pool_workspace_id = workspace_id
        self._pool_tasks.clear()
        self._pool_tasks_changed.clear()
        stop_waiter = asyncio.create_task(
            self.wait_for_first_signal(
                self.task.wait_for_stop(),
                self.stop_requested.wait(),
            )
        )
        settled_return: Literal[WorkflowState.STOPPED] | None = None
        try:
            self.ensure_worker_pool_capacity()
            self.publish_agent_states()
            await sync_workflow_sidebar_panes(self)
            await self.checker_sidecar.ensure_ready_if_enabled(revision)
            if not self.should_stop_execution():
                self.spawn_pool_worker_task(run_attached_watchdog_sidecar(self))
                self.spawn_pool_worker_task(self.knowledge_live_sidecar.run())
                for extra_coro in self.extra_subflow_workers(workspace_id, revision):
                    self.spawn_pool_worker_task(extra_coro)

            while not stop_waiter.done() and not self.should_stop_execution() and self._pool_tasks:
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
            active_exc = sys.exc_info()[1]
            self._latch_pool_primary_exit(active_exc)
            if active_exc is not None and not self.run_settlement.is_completed:
                self.pausing_on_shutdown = True
            active_handles = tuple(self._pool_tasks)
            self._pool_tasks.clear()
            self.explorers.clear_slot_tasks()
            wave_handles = self.experiments.clear_worker_tasks()
            concluding_completed = self.is_concluding_as_completed(active_exc)

            async def _drain_leases_and_hooks() -> None:
                cancelled_hard_stop = (
                    isinstance(active_exc, asyncio.CancelledError)
                    and not self.standby
                    and not concluding_completed
                )
                task_stop = self.task.recorded_stop
                is_terminal_stop = (
                    task_stop is not None and not task_stop.is_budget_limit
                ) or cancelled_hard_stop
                if self.experiments.active_leases and is_terminal_stop:
                    stop_reason = (
                        f"Workflow finalized ({task_stop.cause}): {task_stop.reason}"
                        if task_stop is not None and not task_stop.is_budget_limit
                        else (
                            task_stop.reason
                            if task_stop is not None
                            else "Workflow host terminated"
                        )
                    )
                    await drain_active_experiment_leases(
                        self.experiments,
                        reason=stop_reason,
                        requeue=task_stop is None or task_stop.is_budget_limit,
                    )
                await self.promotion_hooks.drain()
                await self.experiments.deterministic.drain_settlements()

            async def _finalize_if_clean_exit() -> None:
                nonlocal settled_return
                if active_exc is None or (
                    isinstance(active_exc, asyncio.CancelledError)
                    and not self.standby
                    and not self.storage_abandoned
                ):
                    settled_return = await self.finalize_run_outcome()

            await run_teardown_sequence(
                lambda: drain_tasks_uncancelled(
                    (stop_waiter, *active_handles, *wave_handles),
                    cancel=True,
                ),
                _drain_leases_and_hooks,
                lambda: self.knowledge_live_sidecar.close(completed=concluding_completed),
                lambda: self.checker_sidecar.close(completed=concluding_completed),
                _finalize_if_clean_exit,
            )

        return settled_return

    def _latch_pool_primary_exit(self, active_exception: BaseException | None) -> None:
        """Idempotently latch `TaskDefaultWorkflow`'s primary outcome before sidecar/lease teardown."""
        if active_exception is not None:
            self.run_settlement.latch_exception(self, active_exception)
            return
        task_stop = self.task.recorded_stop
        if task_stop is None:
            outcome_text = (
                self.operator_pause_reason
                or "Workflow paused before completion. Run `forersi resume` to continue."
            )
            self.run_settlement.latch_outcome(self, completed=False, report_outcome=outcome_text)
            return
        if task_stop.is_budget_limit:
            self.run_settlement.latch_outcome(
                self,
                completed=False,
                report_outcome=task_stop.reason,
            )
            return
        outcome_text = (
            f"{task_stop.reason}\n\n{task_stop.evidence}"
            if task_stop.evidence
            else task_stop.reason
        )
        self.run_settlement.latch_outcome(
            self,
            completed=task_stop.cause != "operator",
            report_outcome=outcome_text,
        )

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
        worker_reason = redact_worker_budget_figures(reason)
        for item in self.exploration_pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                baseline_ok = item.exploration_id == BASELINE_ID and (
                    not item.experiment_spec or any(m.status == "valid" for m in item.measurements)
                )
                self.exploration_pool.update(
                    item.exploration_id,
                    status="mature" if baseline_ok else "retired",
                    branch_stop_reason=worker_reason,
                )
        self.workgroups.clear_pending_inboxes()
        await self.explorers.release_all_scratch_workspaces()
        self.save_checkpoint()
        self.report_outcome = f"{reason}\n\n{task_stop.evidence}" if task_stop.evidence else reason
        reclaim_task = asyncio.create_task(
            asyncio.to_thread(
                reclaim_retired_workspaces,
                self.exploration_pool,
                self.workspaces_directory,
                shared_cache=self.shared_cache,
            )
        )
        await drain_tasks_uncancelled((reclaim_task,), cancel=False)
        return WorkflowState.STOPPED if task_stop.cause == "operator" else None

    async def close_workflow(self) -> None:
        """Close overlay resyncs, attached sidecars, `Task` submission intake, and promotion hooks."""
        self.watchdog_wake.set()
        concluding_completed = self.is_concluding_as_completed()

        await run_teardown_sequence(
            self.overlays.close,
            lambda: self.knowledge_live_sidecar.close(completed=concluding_completed),
            lambda: self.checker_sidecar.close(completed=concluding_completed),
            super().close_workflow,
            lambda: self.promotion_hooks.drain(force_cancel=True),
        )

    @classmethod
    def validate_workflow_subclass_contracts(cls) -> tuple[str, ...]:
        """Verify compositional `super()` delegation across overridden `WorkflowOverlayController` hooks."""
        return tuple(find_non_compositional_overlay_hooks(cls))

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
    def reset_paused_stop_checkpoint(cls, session_directory: Path) -> None:
        ckpt = load_checkpoint(session_directory)
        ckpt.pending_agent_inboxes.clear()
        save_checkpoint(session_directory, ckpt)

    # ------------------------------------------------------------------
    # Read-only session, quota, TUI, telemetry, and overlay queries
    # ------------------------------------------------------------------

    @classmethod
    def _class_explorer_quota_cap(cls) -> int | None:
        """Read any integer `explorer_quota_cap` declared on a `TaskDefaultWorkflow` subclass."""
        for base in cls.__mro__:
            if base is TaskDefaultWorkflow or base.__name__ == "TaskDefaultWorkflow":
                break
            if "explorer_quota_cap" in base.__dict__:
                raw_val = base.__dict__["explorer_quota_cap"]
                if isinstance(raw_val, int) and not isinstance(raw_val, bool) and raw_val >= 1:
                    return raw_val
                if raw_val is None:
                    return None
        return None

    @property
    def explorer_quota_cap(self) -> int | None:
        """Return active explorer concurrency cap (delegating reads to host on overlay delegates)."""
        host = self.__dict__.get("_overlay_host")
        if host is not None:
            return host.explorer_quota_cap
        return self._explorer_quota_cap

    @explorer_quota_cap.setter
    def explorer_quota_cap(self, value: int | None) -> None:
        if "_overlay_host" in self.__dict__:
            return
        self._explorer_quota_cap = value

    def __getattr__(self, name: str) -> Any:
        """Read through host attributes on stateless overlay policy delegates without aliasing `__dict__`."""
        host = self.__dict__.get("_overlay_host")
        if host is not None:
            return getattr(host, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @property
    def base_session_skills(self) -> tuple[SnapshottedSkill, ...]:
        """Return base session skills without transient active-overlay additions."""
        host = self.__dict__.get("_overlay_host")
        if host is not None:
            return host.base_session_skills
        return self._base_session_skills

    @property
    def base_session_knowledge(self) -> tuple[SnapshottedKnowledge, ...]:
        """Return base session knowledge packages without transient active-overlay additions."""
        host = self.__dict__.get("_overlay_host")
        if host is not None:
            return host.base_session_knowledge
        return self._base_session_knowledge

    @property
    def session_skills(self) -> tuple[SnapshottedSkill, ...]:
        """Return declarative derived skill mounts (base session skills plus active overlay skills)."""
        host = self.__dict__.get("_overlay_host")
        if host is not None:
            binding = self.__dict__.get("_overlay_binding")
            if isinstance(binding, WorkflowOverlay):
                return merge_overlay_skill_mounts(
                    host.base_session_skills,
                    binding.snapshotted_extra_skills,
                )
            return host.session_skills
        overlay = self.active_overlay
        if overlay is None or not overlay.snapshotted_extra_skills:
            return self._base_session_skills
        return merge_overlay_skill_mounts(
            self._base_session_skills,
            overlay.snapshotted_extra_skills,
        )

    @session_skills.setter
    def session_skills(self, value: tuple[SnapshottedSkill, ...]) -> None:
        if "_overlay_host" in self.__dict__:
            return
        self._base_session_skills = tuple(value)

    @property
    def session_knowledge(self) -> tuple[SnapshottedKnowledge, ...]:
        """Return declarative derived knowledge mounts (base packages plus active overlay packages)."""
        host = self.__dict__.get("_overlay_host")
        if host is not None:
            binding = self.__dict__.get("_overlay_binding")
            if isinstance(binding, WorkflowOverlay):
                return merge_overlay_knowledge_mounts(
                    host.base_session_knowledge,
                    binding.snapshotted_extra_knowledge,
                )
            return host.session_knowledge
        overlay = self.active_overlay
        if overlay is None or not overlay.snapshotted_extra_knowledge:
            return self._base_session_knowledge
        return merge_overlay_knowledge_mounts(
            self._base_session_knowledge,
            overlay.snapshotted_extra_knowledge,
        )

    @session_knowledge.setter
    def session_knowledge(self, value: tuple[SnapshottedKnowledge, ...]) -> None:
        if "_overlay_host" in self.__dict__:
            return
        self._base_session_knowledge = tuple(value)

    @property
    def active_overlay(self) -> WorkflowOverlay | None:
        """Return the currently mounted `.workflow-switch` `WorkflowOverlay`, if any."""
        return self.overlays.active_overlay

    @property
    def node_overlays(self) -> dict[str, WorkflowOverlay | None]:
        """Return the mapping of in-flight node IDs pinned to their starting `WorkflowOverlay`."""
        return self.overlays.node_overlays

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
        self.experiments.workers.ensure_capacity(self.experiments.desired_worker_count())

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
        expanded_wd = (
            safe_expanduser(raw_wd.strip())
            if isinstance(raw_wd, str) and raw_wd.strip()
            else None
        )
        root_wd = (
            expanded_wd.resolve()
            if expanded_wd is not None and expanded_wd.is_dir()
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
        """Latch `target_profile_baseline_calibrated` once a non-shell `target_profile.md` is written after `#0`."""
        if is_uncalibrated_shell_target_profile(self.target_profile_path):
            self.checkpoint.target_profile_baseline_calibrated = False
            return False
        if self.checkpoint.target_profile_baseline_calibrated:
            return True
        if self.checkpoint.baseline_measured_profile_sha256 is None:
            return False
        current_sha = self._current_target_profile_sha256()
        if (
            current_sha
            and current_sha != self.checkpoint.baseline_measured_profile_sha256
            and current_sha != self.checkpoint.inherited_target_profile_sha256
        ):
            self.checkpoint.target_profile_baseline_calibrated = True
            return True
        return False

    async def apply_explorer_probe_environment(
        self,
        agent: BaseAgent,
    ) -> ResolvedProbeEnvironment:
        """Symmetrically inject stable task-level probe env (`FORERSI_PROBE_PYTHON`, `PYTHONPATH`, `LD_LIBRARY_PATH`) into an `Explorer` shell."""
        live_rev = self.task.current_task
        live_env = (
            live_rev.task_submission.environment_variables
            if live_rev is not None and live_rev.task_submission.environment_variables
            else None
        )
        fallback_wd = (
            self.working_directory
            if self.working_directory.is_dir()
            else self.agent_working_directory
        )
        resolved = await asyncio.to_thread(
            resolve_target_probe_environment,
            self.session_directory,
            live_env_vars=live_env,
            fallback_working_dir=fallback_wd,
            include_workspace_roots=False,
        )
        return apply_probe_shell_environment(agent, resolved)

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

    def effective_exploration_policy(self) -> ExplorationCadencePolicy:
        """Resolve active synthesis concurrency, merge spacing, impasse-restudy, and knowledge thresholds."""
        rev = self.task.current_task
        ckpt_data = self.checkpoint.model_dump(mode="json")
        policy = resolve_exploration_cadence_policy(
            self.session_directory,
            revision_payload=rev.task_submission.model_dump(mode="json")
            if rev is not None
            else None,
            revision_number=rev.revision_number if rev is not None else 0,
            checkpoint_data=ckpt_data,
        )
        if self.checkpoint.knowledge_curation_interval_override is None and (
            rev is None or rev.task_submission.constraints.knowledge_curation_interval is None
        ):
            dyn_kb = resolve_default_knowledge_curation_interval(
                self.session_directory,
                payload=rev.task_submission.model_dump(mode="json") if rev is not None else None,
                explorer_slots=self.authorized_explorer_slots(),
            )
            if dyn_kb != policy.knowledge_curation_interval:
                return ExplorationCadencePolicy(
                    max_inflight_syntheses=policy.max_inflight_syntheses,
                    min_non_merge_nodes_between_syntheses=policy.min_non_merge_nodes_between_syntheses,
                    impasse_restudy_streak=policy.impasse_restudy_streak,
                    knowledge_curation_interval=dyn_kb,
                    watchdog_reflection_interval=policy.watchdog_reflection_interval,
                    has_overrides=policy.has_overrides,
                )
        return policy

    def sync_exploration_policy_from_revision(
        self,
        *,
        previous: TaskRevision | None = None,
        current: TaskRevision | None = None,
    ) -> None:
        """Preserve Watchdog cadence overrides across unrelated revisions while yielding to explicit `TaskConstraints` edits."""
        sync_checkpoint_cadence_overrides(
            self,
            (
                "max_inflight_syntheses",
                "min_non_merge_nodes_between_syntheses",
                "impasse_restudy_streak",
                "knowledge_curation_interval",
                "watchdog_reflection_interval",
            ),
            previous=previous,
            current=current,
        )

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
        applied = apply_watchdog_cadence_overrides(
            self,
            max_inflight_syntheses=max_inflight_syntheses,
            min_non_merge_nodes_between_syntheses=min_non_merge_nodes_between_syntheses,
            impasse_restudy_streak=impasse_restudy_streak,
            knowledge_curation_interval=knowledge_curation_interval,
            watchdog_reflection_interval=watchdog_reflection_interval,
            persist_synthesis_fields=True,
        )
        if applied:
            self.explorers.wake_all()
            self.request_report_refresh()
        return applied

    def on_coordinator_resumed(self) -> None:
        """Wake `Explorer` and `Experimenter` pools after `Coordinator.resume_workflow`."""
        self.explorers.wake_all()
        self.experiments.notify_queue()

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
        for wg_name, ag_name, _, _, _, _ in iter_active_saved_member_specs(self):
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
        for wg_name, ag_name, _, live_state, _, _ in iter_active_saved_member_specs(self):
            states[wg_name, ag_name] = live_state
        return states

    def uninstantiated_member_state_specs(self) -> Sequence[SavedMemberSpec]:
        """Return pure in-memory specs for active slots whose agents have not spawned yet."""
        if self.prior_state == WorkflowState.COMPLETED and not self.active_event.is_set():
            return ()
        specs: list[SavedMemberSpec] = []
        for (
            wg_name,
            ag_name,
            role_name,
            live_state,
            step,
            item_ids,
        ) in iter_active_saved_member_specs(self):
            group = self.workgroups.workgroups_by_name.get(wg_name)
            if group is not None and ag_name in group.agents:
                continue
            specs.append(
                SavedMemberSpec(
                    workgroup=wg_name,
                    agent_name=ag_name,
                    role_name=role_name,
                    state=live_state,
                    step=step,
                    item_ids=item_ids,
                )
            )
        return specs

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
            if self.experiments.seats.saved_agent_names:
                names.extend(self.experiments.seats.saved_agent_names)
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
            names.extend(self.experiments.seats.active_slot_agent_names())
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
        return build_team_graph_metadata(self)

    def pace_telemetry(self) -> dict[str, object] | None:
        """Return O(1) session budgets, runtime, physical-unit deduplicated leases, and spend telemetry."""
        return build_pace_telemetry(self)

    def comparison_catalog_summary(self, *, max_inline_series: int = 16) -> list[dict[str, object]]:
        """Build compact `#0` baseline, frontier, and external reference-frame rows for role prompts."""
        return build_comparison_catalog_summary(self, max_inline_series=max_inline_series)

    def active_workflow_source(self) -> str:
        """Return active workflow spec or mounted overlay path governing newly created nodes."""
        return self.overlays.active_source(self)

    def active_prompts_dirs(self) -> tuple[Path, ...]:
        """Return active prompt directories (overlay-first when mounted)."""
        return self.overlays.active_prompts_dirs(self)

    def overlay_for_node(self, exploration_id: str | None) -> WorkflowOverlay | None:
        """Return pinned `WorkflowOverlay` for `exploration_id`, or `self.active_overlay`."""
        return self.overlays.for_node(self, exploration_id)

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
    # State mutations, checkpointing, adaptive team ratios, and Watchdog actions
    # ------------------------------------------------------------------

    def live_protected_workspace_ids(self) -> set[str]:
        """Protect bound Explorer slots, scratch parent anchors, active experiment leases, and promotion hooks."""
        protected = super().live_protected_workspace_ids()
        for slot in tuple(self.explorers.slots):
            if slot.active_item_id:
                protected.add(slot.active_item_id)
            if slot.scratch_workspace_path and slot.scratch_parent_id:
                protected.add(slot.scratch_parent_id)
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
        return resolve_saved_member_agent_config(
            self,
            base_cfg,
            role_name,
            agent_name,
            preferred_harness=preferred_harness,
        )

    def save_checkpoint(self) -> None:
        """Atomically persist `<session>/runtime/workflow/checkpoint.json`."""
        if self.standby or self.storage_abandoned:
            return
        retired_records = collect_checkpoint_retired_records(self, self.checkpoint.retired_records)
        snapshot = self.checkpoint.model_copy(
            update={
                "agent_name_counters": dict(self.agent_scheduler.agent_name_counters),
                "coordinator_name": self.workgroups.global_workgroup.saved_agent_names.get(
                    CoordinatorAgent.role_name,
                    self.checkpoint.coordinator_name,
                ),
                "experimenter_pool_agents": self.experiments.seats.snapshot_agent_names(),
                "last_infra_frontier_id": self.experiments.maintenance.last_infra_frontier_id,
                "proactive_infra_ready": self.experiments.maintenance.proactive_infra_ready,
                "proactive_infra_settled_eval_count": (
                    self.experiments.maintenance.proactive_infra_settled_eval_count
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
                "pending_promotion_hook_ids": self.promotion_hooks.snapshot_pending_ids(),
                "retired_records": retired_records,
                "coordinator_decision_log": list(self.coordinator_decision_log),
                "coordinator_open_watchpoints": list(self.coordinator_open_watchpoints),
            }
        )
        self.checkpoint = snapshot
        checkpoint_json = snapshot.model_dump_json(indent=2, exclude_none=True) + "\n"
        elapsed_snapshot = self.task.snapshot_elapsed_json()

        def _flush() -> None:
            if self.standby or self.storage_abandoned:
                return
            if elapsed_snapshot is not None:
                elapsed_seq, elapsed_json = elapsed_snapshot
                self.task.write_elapsed_json(elapsed_json, seq=elapsed_seq)
            save_checkpoint(self.session_directory, serialized_json=checkpoint_json)

        self.schedule_checkpoint_flush(_flush)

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
        """Restore `checkpoint.json`, member counters, retired transcripts, overlays, and subflow drivers."""
        self.checkpoint = load_checkpoint(self.session_directory)
        restore_common_checkpoint_fields(
            self,
            self.checkpoint,
            coordinator_role_name=CoordinatorAgent.role_name,
        )
        if self.has_baseline_item():
            with suppress(FileNotFoundError):
                if self.exploration_pool.get(BASELINE_ID).status == "mature":
                    self.checkpoint.baseline_settled = True
        self.overlays.restore_active_overlay()
        self.overlays.restore_pinned_node_overlays()
        self.sync_exploration_policy_from_revision()
        self.promotion_hooks.restore_from_checkpoint()
        self.experiments.restore_from_checkpoint()
        self.explorers.restore_from_checkpoint()
        if any(slot.saved_agent_name for slot in self.explorers.slots):
            self.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
        if self.experiments.seats.saved_agent_names:
            self.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)

    def request_report_refresh(self) -> None:
        """Prune settled node workflow pins and wake the background `report.md` publisher."""
        self.overlays.prune_settled_pins()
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
        self.experiments.maintenance.mark_proactive_infra_dirty()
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
        await self.experiments.seats.rotate_over_quota_idle_agents()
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
        self._sync_authorized_worker_concurrency_cap(current, is_operator_revision=True)
        self.ensure_worker_pool_capacity()
        await self.checker_sidecar.ensure_ready_if_enabled(current)
        await self.knowledge_live_sidecar.sync_with_parent(current)
        self.notify_knowledge_curation_progress()
        await self.explorers.rotate_over_quota_idle_agents()
        await self.experiments.seats.rotate_over_quota_idle_agents()
        if not self.same_task_requirements(previous, current):
            intent_path = operator_intent_file_path(self.session_directory)
            notice = (
                f"Task requirements updated to revision #{current.revision_number} in "
                f"`{intent_path}`."
            )
            await self.relay_operator_intent_update(notice, sender="coordinator")
            return
        self.explorers.wake_all()
        self.experiments.maintenance.mark_proactive_infra_dirty()
        self.save_checkpoint()

    def _sync_authorized_worker_concurrency_cap(
        self,
        revision: TaskRevision | None,
        *,
        is_operator_revision: bool,
    ) -> int | None:
        """Maintain the operator-authorized `Explorer + Experimenter` concurrency envelope."""
        if revision is None:
            return self.checkpoint.authorized_worker_concurrency_cap
        has_unseen_revision = (
            revision.revision_number > self.checkpoint.authorized_worker_concurrency_cap_revision
        )
        should_sync = (
            is_operator_revision
            or has_unseen_revision
            or self.checkpoint.authorized_worker_concurrency_cap is None
        )
        if not should_sync:
            return self.checkpoint.authorized_worker_concurrency_cap
        eff_roles = self.effective_team_roles(revision.task_submission.agent_team.roles)
        worker_total: int | None = 0
        for role_name in (ExplorerAgent.role_name, ExperimenterAgent.role_name):
            for alloc in eff_roles.get(role_name, ()):
                if alloc.quota == "unlimited":
                    worker_total = None
                    break
                if isinstance(alloc.quota, int) and alloc.quota > 0:
                    assert worker_total is not None
                    worker_total += alloc.quota
            if worker_total is None:
                break
        self.checkpoint.authorized_worker_concurrency_cap_revision = max(
            self.checkpoint.authorized_worker_concurrency_cap_revision,
            revision.revision_number,
        )
        if worker_total is None:
            self.checkpoint.authorized_worker_concurrency_cap = None
            return None
        self.checkpoint.authorized_worker_concurrency_cap = max(1, worker_total)
        return self.checkpoint.authorized_worker_concurrency_cap

    async def maybe_emit_periodic_coordinator_events(self) -> None:
        """Emit hysteresis-gated `checkpoint_review` to resident `Coordinator` at 0 LLM tokens."""
        if (
            not self.is_resident_coordinator_enabled()
            or self.task.current_task is None
            or self.should_stop_execution()
        ):
            return
        now_mono = time.monotonic()
        if (now_mono - self._last_ratio_monitor_monotonic) < 10.0:
            return
        self._last_ratio_monitor_monotonic = now_mono
        snap = await asyncio.to_thread(
            collect_team_queueing_snapshot,
            self.session_directory,
            items=self.exploration_pool.list(),
            usage=self.cached_usage_summary,
            active_seconds=self.task.elapsed_seconds,
        )
        result = evaluate_team_ratio_imbalance(self, snapshot=snap)
        if result is None:
            return
        summary, snap = result
        is_checker_burst = snap.pending_check_count > max(1, snap.checker_quota)
        if is_checker_burst:
            if (now_mono - self._last_checker_burst_wake_monotonic) < 30.0:
                return
            self._last_checker_burst_wake_monotonic = now_mono
        else:
            self.checkpoint.last_team_ratio_review_elapsed = round(
                float(self.task.elapsed_seconds), 3
            )
            self.save_checkpoint()
        self.emit_coordinator_event(
            kind="checkpoint_review",
            source="team-ratio-monitor",
            coalesce_key="team_ratio_rebalance",
            summary=summary,
        )

    async def apply_coordinator_team_ratio_rebalance(
        self,
        role_quotas: Mapping[str, int],
        *,
        reason: str,
        operator_override: bool = False,
    ) -> dict[str, object]:
        """Adapt `Explorer / Experimenter / Checker` quotas under Coordinator ownership with hysteresis and graceful draining.

        Enforces:
          1. Physical-cycle hysteresis cooldown (`max(t_explore, t_eval, 60s)`) between automated
             adjustments (exempting pure upward `Checker` bursts when `pending_check_count > Checker`
             or explicit `operator_override=True`).
          2. Operator-authorized `Explorer + Experimenter` total concurrency envelope when
             `elastic_slots` is disabled and `operator_override=False` (free cross-role reallocation
             within the envelope, while `Checker` scales up on demand and sleeps at 0 tokens when idle).
          3. Graceful draining on shrink: bound in-flight `Explorer` nodes and leased `Experimenter`
             workers finish uninterrupted with intact KV context before retiring.
        """
        self.task.reload_external_revisions()
        rev = self.task.current_task
        if rev is None:
            raise ToolError("No active task revision exists yet; call `submit_task` first.")
        cleaned_reason = " ".join(reason.split()).strip()
        if not cleaned_reason:
            raise ToolError(
                "`reason` must explain the physical queueing cause for this ratio change."
            )
        if not role_quotas:
            raise ToolError("`role_quotas` must include at least one role quota target.")

        allowed_roles = {*self.agent_roles, *self.companion_role_names} - {
            CoordinatorAgent.role_name
        }
        unknown_roles = sorted(set(role_quotas) - allowed_roles)
        if unknown_roles:
            raise ToolError(
                f"Unknown role(s) {unknown_roles}; allowed roles: {sorted(allowed_roles)}."
            )

        snap = await asyncio.to_thread(
            collect_team_queueing_snapshot,
            self.session_directory,
            items=self.exploration_pool.list(),
            usage=self.cached_usage_summary,
            active_seconds=self.task.elapsed_seconds,
        )
        normalized: dict[str, int] = {}
        for role_name, raw_q in role_quotas.items():
            min_q = 1 if role_name in self.required_team_role_names else 0
            target_q = int(raw_q)
            if target_q < min_q:
                raise ToolError(f"Role `{role_name}` is required and must keep `quota >= {min_q}`.")
            normalized[role_name] = target_q

        is_pure_checker_burst_up = (
            set(normalized) == {"Checker"}
            and normalized["Checker"] > snap.checker_quota
            and snap.pending_check_count > max(1, snap.checker_quota)
        )
        elapsed_now = float(self.task.elapsed_seconds)
        physical_cycle_s = snap.physical_cycle_seconds
        if (
            not operator_override
            and not is_pure_checker_burst_up
            and self.checkpoint.last_team_ratio_rebalance_elapsed is not None
        ):
            elapsed_since = max(
                0.0, elapsed_now - float(self.checkpoint.last_team_ratio_rebalance_elapsed)
            )
            if elapsed_since < physical_cycle_s:
                remaining_s = round(physical_cycle_s - elapsed_since, 1)
                return {
                    "applied": False,
                    "cooldown_active": True,
                    "remaining_cooldown_seconds": remaining_s,
                    "physical_cycle_seconds": round(physical_cycle_s, 1),
                    "current_quotas": {
                        "Explorer": snap.explorer_quota,
                        "Experimenter": snap.experimenter_quota,
                        "Checker": snap.checker_quota,
                    },
                    "message": (
                        f"Hysteresis cooldown active ({remaining_s}s remaining of "
                        f"{round(physical_cycle_s, 1)}s physical cycle); wait before adjusting "
                        "Explorer/Experimenter quotas again."
                    ),
                }

        new_explorer = normalized.get(ExplorerAgent.role_name, snap.explorer_quota)
        new_experimenter = normalized.get(ExperimenterAgent.role_name, snap.experimenter_quota)
        team_elastic = bool(
            self.config.elastic_slots or rev.task_submission.agent_team.elastic_slots is True
        )
        worker_cap = self._sync_authorized_worker_concurrency_cap(rev, is_operator_revision=False)
        if (
            not operator_override
            and not team_elastic
            and worker_cap is not None
            and (new_explorer + new_experimenter) > worker_cap
        ):
            raise ToolError(
                f"Requested `Explorer={new_explorer} + Experimenter={new_experimenter} = "
                f"{new_explorer + new_experimenter}` exceeds the operator-authorized worker "
                f"concurrency envelope of `{worker_cap}` (without `--elastic-slots`). Shift "
                "capacity across roles within the envelope or ask the user to raise concurrency."
            )

        if not operator_override and "Checker" in normalized:
            checker_ceiling = max(
                snap.checker_quota,
                MAX_ON_DEMAND_PARALLEL_CHECKERS,
                new_explorer,
            )
            if normalized["Checker"] > checker_ceiling:
                normalized["Checker"] = checker_ceiling

        try:
            updated = await self.team_quotas.rebalance(
                normalized,
                required_role_names=self.required_team_role_names,
                persist_revision=True,
            )
        except ValueError as err:
            raise ToolError(str(err)) from err
        if not updated:
            return {"applied": False, "updated_role_quotas": {}}

        active_rev = self.task.current_task
        if operator_override and (
            ExplorerAgent.role_name in updated or ExperimenterAgent.role_name in updated
        ):
            self._sync_authorized_worker_concurrency_cap(
                active_rev,
                is_operator_revision=True,
            )
        elif active_rev is not None:
            self.checkpoint.authorized_worker_concurrency_cap_revision = max(
                self.checkpoint.authorized_worker_concurrency_cap_revision,
                active_rev.revision_number,
            )

        if not is_pure_checker_burst_up:
            self.checkpoint.last_team_ratio_rebalance_elapsed = round(elapsed_now, 3)
        self.checkpoint.last_team_ratio_review_elapsed = round(elapsed_now, 3)

        self.ensure_worker_pool_capacity()
        if active_rev is not None:
            await self.checker_sidecar.ensure_ready_if_enabled(active_rev)
            await self.knowledge_live_sidecar.sync_with_parent(active_rev)
        self.notify_knowledge_curation_progress()
        await self.explorers.rotate_over_quota_idle_agents()
        await self.experiments.seats.rotate_over_quota_idle_agents()
        self.explorers.wake_all(reconsider_parked=False)
        self.experiments.notify_queue()
        self.request_report_refresh()

        auth_exp = self.authorized_explorer_slots()
        draining_explorers = [
            f"#{s.active_item_id}"
            for s in self.explorers.slots
            if s.slot_index >= auth_exp and s.active_item_id is not None
        ]
        desired_v = self.experiments.desired_worker_count()
        draining_experimenters = self.experiments.seats.draining_worker_names(desired_v)

        self.coordinator_decision_log.append(
            f"REBALANCE_TEAM_QUOTAS {dict(updated)}: {cleaned_reason}"
        )
        if self.is_resident_coordinator_enabled():
            write_coordinator_register(
                self,
                active_state=CoordinatorStep.RESIDENT_WATCH,
                recent_decisions=tuple(self.coordinator_decision_log),
                open_watchpoints=tuple(self.coordinator_open_watchpoints),
            )
        self.save_checkpoint()
        self.publish_agent_states()
        return {
            "applied": True,
            "updated_role_quotas": dict(updated),
            "physical_cycle_seconds": round(physical_cycle_s, 1),
            "next_rebalance_eligible_at_elapsed": round(elapsed_now + physical_cycle_s, 1),
            "draining_in_flight_explorers": draining_explorers,
            "draining_in_flight_experimenters": draining_experimenters,
            "reason": cleaned_reason,
        }

    def _reconcile_unspawned_pool_quotas(self) -> None:
        """Align unspawned `Explorer` and `Experimenter` saved slots with current role quotas."""
        if self.task.current_task is None or self.subworkflow_reparse_task:
            return
        self.explorers.trim_idle_slots(self.authorized_explorer_slots())
        self.checkpoint.explorer_pool_slots = self.explorers.snapshot_slot_checkpoints()
        desired_workers = self.experiments.desired_worker_count()
        if self.experiments.seats.trim_unspawned_over_quota_saved_names(desired_workers):
            self.checkpoint.experimenter_pool_agents = list(
                self.experiments.seats.saved_agent_names
            )

    async def on_standby_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply external `TaskRevision` quota edits and trim idle saved pool seats in `standby`."""
        prior_revision = (
            self.task.task_revisions[-2] if len(self.task.task_revisions) >= 2 else None
        )
        await self.team_quotas.apply_saved_task_quotas(revision)
        self.experiments.sync_units_from_revision(previous=prior_revision, current=revision)
        self.sync_exploration_policy_from_revision(previous=prior_revision, current=revision)
        self._sync_authorized_worker_concurrency_cap(revision, is_operator_revision=True)
        self._reconcile_unspawned_pool_quotas()
        self.save_checkpoint()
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
        self._sync_authorized_worker_concurrency_cap(revision, is_operator_revision=True)
        self.ensure_worker_pool_capacity()
        await self.checker_sidecar.ensure_ready_if_enabled(revision)
        await self.knowledge_live_sidecar.sync_with_parent(revision)
        self.notify_knowledge_curation_progress()
        await self.explorers.rotate_over_quota_idle_agents()
        await self.experiments.seats.rotate_over_quota_idle_agents()
        self.explorers.wake_all()
        self.experiments.maintenance.mark_proactive_infra_dirty()
        self.save_checkpoint()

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

    def watchdog_kick_block_reason(self, target_member: str) -> str | None:
        """Return a rejection reason when `target_member` is in `BLIND_CHECK` or `#0 AWAIT_EXPERIMENT`."""
        return watchdog_kick_block_reason(self, target_member)

    async def execute_watchdog_steers(
        self,
        steers: Mapping[str, str],
        *,
        sender: str,
        preempt: bool = True,
    ) -> list[str]:
        """Deliver `Watchdog` guidance via queued `inbox` (default) or urgent `preempt_and_steer`."""
        return await execute_watchdog_steers(self, steers, sender=sender, preempt=preempt)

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
        return await execute_watchdog_kick(
            self,
            target_member,
            briefing=briefing,
            reason=reason,
            requires_restudy=requires_restudy,
            preserve_node=preserve_node,
            sender=sender,
        )

    async def execute_watchdog_pool_repair(
        self,
        *,
        invalidate_node_ids: Sequence[str],
        demote_mature_node_ids: Sequence[str],
        role_quotas: Mapping[str, int | Literal["unlimited"]],
        reason: str,
    ) -> dict[str, object]:
        """Apply verified measurement invalidation (with lease teardown), `mature` demotion, or quota repair."""
        return await execute_watchdog_pool_repair(
            self,
            invalidate_node_ids=invalidate_node_ids,
            demote_mature_node_ids=demote_mature_node_ids,
            role_quotas=role_quotas,
            reason=reason,
        )

    def pin_node_workflow(self, exploration_id: str) -> None:
        """Pin the active workflow overlay onto `exploration_id` so in-flight rules stay consistent."""
        self.overlays.pin_node(exploration_id)

    async def activate_workflow_directory(
        self,
        candidate_dir: Path,
        *,
        push_to_fallback: bool = True,
    ) -> WorkflowOverlay:
        """Hot-switch this live session to an immutable inner snapshot of `candidate_dir`."""
        return await self.overlays.activate_directory(
            candidate_dir,
            push_to_fallback=push_to_fallback,
        )

    async def rollback_workflow_directory(
        self,
        fallback_dir: Path,
        *,
        revoked_dir: Path | None = None,
        reason: str = "",
    ) -> WorkflowOverlay | None:
        """Explicitly revoke a rejected overlay and roll back to `fallback_dir`."""
        return await self.overlays.rollback_directory(
            fallback_dir,
            revoked_dir=revoked_dir,
            reason=reason,
        )

    def rollback_overlay(
        self,
        failed_overlay: WorkflowOverlay,
        hook_name: str,
        error: BaseException,
    ) -> None:
        """Roll back a faulting `WorkflowOverlay` in `<1ms` to the previous healthy version."""
        self.overlays.rollback(failed_overlay, hook_name, error)

    def on_session_knowledge_refreshed(self) -> None:
        """Sync `base_knowledge_roots`, active overlay assets, idle worker prompts, and `report.md`."""
        self.overlays.refresh_base_knowledge_roots()
        super().on_session_knowledge_refreshed()
        if hasattr(self, "explorers"):
            self.overlays.apply_active_assets()

    # ------------------------------------------------------------------
    # Public Custom Workflow SDK hooks (`docs/workflows.md`)
    # ------------------------------------------------------------------

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Prioritize Stigmergy task requirements, profile, runbook, and frontier brief paths."""
        if agent.role_name == "Checker":
            return ()
        overlay = self.overlays.dispatch(self, self.overlays.active_overlay)
        if overlay is None:
            return self.default_compaction_reanchor_paths(agent)
        raw = self.overlays.invoke_hook(
            self,
            "compaction_reanchor_paths",
            self.default_compaction_reanchor_paths,
            agent,
            overlay=overlay,
        )
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            self.overlays.rollback(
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
        overlay = self.overlays.dispatch(self, self.overlays.active_overlay)
        if overlay is None:
            return base_fn(agent)
        raw = self.overlays.invoke_hook(
            self,
            "handoff_sections",
            base_fn,
            agent,
            overlay=overlay,
        )
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            self.overlays.rollback(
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
        overlay = self.overlays.dispatch(self, self.overlays.active_overlay)
        if overlay is None:
            return base_roles
        raw = self.overlays.invoke_hook(
            self,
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
            self.overlays.rollback(overlay, "effective_team_roles", error)
            return base_roles

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Return workflow-injected extra MCP tools for `agent`."""
        overlay = self.overlays.dispatch(self, self.overlays.active_overlay)
        if overlay is None:
            return super().extra_role_tools(agent)
        raw = self.overlays.invoke_hook(
            self,
            "extra_role_tools",
            super().extra_role_tools,
            agent,
            overlay=overlay,
        )
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            self.overlays.rollback(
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
        if (
            "_overlay_host" in self.__dict__
            and BASE_VALIDATED_HOOK.get() == "validate_direction_submission"
        ):
            return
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
        if submission.code_workspace_path is not None:
            ws_dir = safe_expanduser(submission.code_workspace_path)
            if ws_dir is None or not ws_dir.is_dir():
                raise WorkflowValidationError(
                    f"Declared `code_workspace_path` does not exist on disk: `{submission.code_workspace_path}`."
                )
        overlay = self.overlays.dispatch(self, self.overlays.active_overlay)
        if overlay is not None:
            self.overlays.invoke_hook(
                self,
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
        if (
            "_overlay_host" in self.__dict__
            and BASE_VALIDATED_HOOK.get() == "validate_exploration_submission"
        ):
            return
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
        overlay = self.overlays.for_node(self, item.exploration_id)
        if overlay is not None:
            self.overlays.invoke_hook(
                self,
                "validate_exploration_submission",
                lambda *_a, **_kw: None,
                item,
                overlay=overlay,
                allow_validation_rejection=True,
                record_markdown=effective_record,
                experiment_spec=experiment_spec,
                evaluation_mode=evaluation_mode,
            )

    def requires_warm_state_hygiene(self) -> bool:
        """Return whether completed non-`#0` warm/hot runs require a `warm_state_hygiene` receipt."""
        active_contract = self.experiments.deterministic.contract
        if active_contract is not None and active_contract.requires_warm_state_hygiene is not None:
            return bool(active_contract.requires_warm_state_hygiene)
        return bool(self.default_requires_warm_state_hygiene)

    def validate_experiment_report(
        self,
        item: ExplorationItem,
        report: ExperimentReport,
    ) -> None:
        """Validate physical cleanup, evidence, and `artifacts/` contracts on `ExperimentReport` before persisting."""
        if (
            "_overlay_host" in self.__dict__
            and BASE_VALIDATED_HOOK.get() == "validate_experiment_report"
        ):
            return
        if not report.resources_released:
            raise WorkflowValidationError(
                "Release all per-item processes, ports, and hardware locks and set `resources_released=true` in `experiment_report.json` before submitting."
            )
        if not (report.summary or "").strip() and not report.text.strip():
            raise WorkflowValidationError(
                "Provide a non-empty `experiment_summary` in `experiment_report.json` before submitting."
            )
        eff_exec_mode = report.execution_mode or item.execution_mode
        has_comparable_rows = any(
            m.status in ("valid", "reference") and m.value is not None for m in report.measurements
        )
        has_failed_rows = any(m.status == "failed" for m in report.measurements)
        if (
            item.exploration_id != BASELINE_ID
            and eff_exec_mode in ("warm_reuse", "hot_reload")
            and has_comparable_rows
            and not has_failed_rows
            and report.warm_state_hygiene is None
        ):
            if self.requires_warm_state_hygiene():
                raise WorkflowValidationError(
                    f"Completed `{eff_exec_mode}` report on `#{item.exploration_id}` must include "
                    "`warm_state_hygiene` (`mutable_state_flushed=true`, `flushed_surfaces=[...]`, "
                    "`cached_hit_residual=0.0`, `expected_workload_units`, `observed_workload_units`, "
                    "and local `artifacts/...` `evidence`) as required by the active stateful "
                    "`evaluation_contract` or workflow."
                )
            logger.warning(
                "Completed `{}` report on #{} omitted optional `warm_state_hygiene` receipt "
                "(allowed for stateless resident workers; blind Checker verifies workload parity "
                "and state isolation directly from `artifacts/`).",
                eff_exec_mode,
                item.exploration_id,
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
            if item.code_workspace_path and not Path(item.code_workspace_path).is_dir():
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
        overlay = self.overlays.for_node(self, item.exploration_id)
        if overlay is not None:
            self.overlays.invoke_hook(
                self,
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
        publish: bool,
        conclusion_markdown: str | None = None,
    ) -> None:
        """Validate physical workspace and measurement integrity on conclusion or promotion submissions."""
        if (
            "_overlay_host" in self.__dict__
            and BASE_VALIDATED_HOOK.get() == "validate_conclusion_submission"
        ):
            return
        if not analysis_summary.strip():
            raise WorkflowValidationError(
                "Provide a non-empty `analysis_summary` explaining the measured outcome or promotion basis."
            )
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
                ws_dir = Path(item.code_workspace_path)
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
        overlay = self.overlays.for_node(self, item.exploration_id)
        if overlay is not None:
            self.overlays.invoke_hook(
                self,
                "validate_conclusion_submission",
                lambda *_a, **_kw: None,
                item,
                overlay=overlay,
                allow_validation_rejection=True,
                action=action,
                analysis_summary=analysis_summary,
                publish=publish,
                conclusion_markdown=conclusion_markdown,
            )

    async def on_mature_promoted(self, item: ExplorationItem) -> Path | None:
        """Publish verified deliverables after `BLIND_CHECK` commits `item` as `mature` in SQLite.

        Public Custom Workflow SDK hook (`docs/workflows.md`): subclasses may override this async
        method; the default implementation runs `<session>/shared/on_mature_promoted.py` when
        present with `--session-dir`, `--exploration-id`, `--workspace` and `FRSI_SESSION_DIR`,
        `FRSI_EXPLORATION_ID`, `FRSI_WORKSPACE`, `FRSI_ITEM_DIR`, `FRSI_ARTIFACTS_DIR`, and
        `FRSI_PRIVATE_EVAL_DIR` environment variables, capturing stdout/stderr atomically to
        `<session>/runtime/hooks/on_mature_promoted-<id>.log` without rolling back promotion on
        non-zero exit.
        """
        return await execute_default_mature_promotion_hook(self, item)

    def effective_sidebar_wait_target(
        self,
        agent: BaseAgent,
        state: str | None = None,
    ) -> str:
        """Resolve specific node/stage wait target tokens (`eval:#12`, `review:#12`, `review`, `eval`)."""
        eff_state = state if state is not None else self.effective_sidebar_state(agent)
        resolved = resolve_sidebar_wait_target(self, agent, eff_state)
        if resolved is not None:
            return resolved
        return super().effective_sidebar_wait_target(agent, eff_state)

    def record_node_queued_wait(self, exploration_id: str, wait_seconds: float) -> None:
        """Credit lock-queue wait seconds onto `self.experiments.node_queued_seconds[exploration_id]`."""
        if not exploration_id or wait_seconds <= 0.0:
            return
        self.experiments.node_queued_seconds[exploration_id] = round(
            self.experiments.node_queued_seconds.get(exploration_id, 0.0) + float(wait_seconds),
            3,
        )

    def extra_prompt_context(self) -> dict[str, object]:
        """Return workflow-scoped Jinja2 variables merged into `render_role_prompt`."""
        intent_file = operator_intent_file_path(self.session_directory)
        policy = self.effective_exploration_policy()
        return {
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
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
            "mature_promotion_hook_contract": format_mature_promotion_hook_contract(),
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
        base_ctx = dict(self.extra_prompt_context())
        while (overlay := self.overlays.for_node(self, exploration_id)) is not None:
            extra = self.overlays.invoke_hook(
                self,
                "extra_prompt_context",
                lambda: base_ctx,
                overlay=overlay,
            )
            if self.overlays.for_node(self, exploration_id) is overlay:
                return {**base_ctx, **extra} if isinstance(extra, Mapping) else base_ctx
        return base_ctx

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, object] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template` across active or node-pinned prompt roots with `<1ms` fault rollback."""
        merged: dict[str, object] = {
            **self.active_prompt_context(exploration_id),
            **(context or {}),
        }
        self.apply_coordinator_prompt_defaults(template, merged)
        overlay = self.overlays.for_node(self, exploration_id)
        if overlay is not None:
            try:
                return render_prompt_from_dirs(template, overlay.prompts_dirs, merged)
            except (TemplateError, TypeError, ValueError) as error:
                self.overlays.rollback(overlay, f"render_role_prompt({template})", error)
                fallback_merged: dict[str, object] = {
                    **self.active_prompt_context(exploration_id),
                    **(context or {}),
                }
                self.apply_coordinator_prompt_defaults(template, fallback_merged)
                fallback_dirs = self.active_prompts_dirs()
                if fallback_dirs != tuple(Path(p).resolve() for p in self.prompts_dirs):
                    try:
                        return render_prompt_from_dirs(template, fallback_dirs, fallback_merged)
                    except (TemplateError, TypeError, ValueError) as fallback_error:
                        if (fallback_overlay := self.overlays.active_overlay) is not None:
                            self.overlays.rollback(
                                fallback_overlay,
                                f"render_role_prompt({template})",
                                fallback_error,
                            )
                merged = fallback_merged
        return render_prompt_from_dirs(template, self.prompts_dirs, merged)
