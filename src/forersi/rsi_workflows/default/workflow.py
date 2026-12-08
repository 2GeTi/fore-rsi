# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `default` RSI workflow orchestrating task intake, exploration, experiments, and oversight.

`DefaultWorkflow` binds the session's `Task` history and `ExplorationPool` store to five
collaborating roles (`Coordinator`, `Explorer`, `Checker`, `Experimenter`, `Watchdog`)
and keeps `<session>/report.md` synchronized with live and terminal pool updates.
"""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import traceback
from collections.abc import Coroutine, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, ClassVar, Literal

from jinja2 import TemplateError
from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.tool_mcp import AgentTool
from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    format_token_count,
    format_usd,
)
from forersi.config import AgentConfig, WorkflowConfig, user_pricing_path
from forersi.reporting import BASELINE_ID
from forersi.reporting.frontier_brief import FRONTIER_BRIEF_FILENAME
from forersi.reporting.task_report import write_task_report
from forersi.rsi_workflows import load_workflow_class_from_directory
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts, render_prompt_from_dirs
from forersi.utils.terminal import run_terminal
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.base_agent import (
    TURN_RUNTIME_EXCEPTIONS,
    AgentState,
    AgentTurnError,
    BaseAgent,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.base_workflow import BaseWorkflow, ReferenceSession
from forersi.workflow_runtimes.experiment_report import ExperimentReport
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
    ExplorationSubmission,
    format_seconds,
)
from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.shared_docs import SharedDocs
from forersi.workflow_runtimes.task import Task, TaskRevision, TaskStop
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from . import KNOWLEDGE_BASE_DIR, PROMPTS_DIR
from .agents.checker import CheckerAgent
from .agents.coordinator import CoordinatorAgent
from .agents.coordinator.tools import check_team_backends_ready
from .agents.experimenter import ExperimenterAgent
from .agents.explorer import ExplorerAgent
from .agents.explorer.tools import NextAction
from .agents.watchdog.agent import WatchdogAgent
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    EXPERIMENTERS_WORKGROUP_NAME,
    EXPLORERS_WORKGROUP_NAME,
    WATCHDOGS_WORKGROUP_NAME,
    DefaultWorkflowCheckpoint,
    EvaluationMode,
    InboxNoticeCheckpoint,
    load_checkpoint,
    save_checkpoint,
)
from .subflows.checker_pool import CheckerPool
from .subflows.experiment_subflow import ExperimentSubflow
from .subflows.exploration_subflow import ExplorationSubflow
from .subflows.watchdog_subflow import run_watchdog_subflow
from .workspaces import reclaim_retired_workspaces

WORKFLOW_SWITCH_REQUEST_NAME = ".workflow-switch"
SUPERVISOR_STEER_REQUEST_NAME = ".supervisor-steer"
SUPERVISOR_STEER_RECEIPT_NAME = "supervisor_steer_receipt.json"
ACTIVE_WORKFLOW_STATE_NAME = "active_workflow.json"
SCHEDULING_TASK_FIELDS: dict[str, Any] = {
    "agent_team": {
        "roles",
        "watchdog_interval_seconds",
        "context_window_tokens",
        "auto_compact_percent",
    },
    "constraints": {
        "resources": {"experiment_resources"},
        "time_budget": True,
        "token_budget": True,
        "cost_budget": True,
    },
}
OVERLAY_HOOK_RUNTIME_ERRORS = (
    ArithmeticError,
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
)


class DefaultWorkflow(BaseWorkflow):
    """Coordinate the five-role feedback loop from Coordinator task intake through final reporting.

        Role responsibilities:
        Coordinator  --> parse user prompts / `--task` file into versioned `TaskSubmission`s
        Explorer     --> study codebase/literature, propose directions, implement changes, conclude items
        Checker      --> verify task invariants, cross-condition trade-offs, `mature` promotions, & stops
        Experimenter --> self-select from pending menu, lease resources, run commands, & report metrics
        Watchdog     --> run live diagnostic checks, steer peers, rebalance quotas/resources, & curate KB
    """

    workflow_name = "default"
    supports_standby = True
    WORKSPACES_DIR_NAME: ClassVar[str] = "workspaces"
    TARGET_PROFILE_FILENAME: ClassVar[str] = "target_profile.md"
    RUNBOOK_FILENAME: ClassVar[str] = "experiment_runbook.md"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_BASE_DIR,)
    explorer_quota_cap: int | None = None

    exploration_roles = (ExplorerAgent, CheckerAgent)
    agent_roles: ClassVar[dict[str, type[BaseAgent]]] = {
        role.role_name: role
        for role in (CoordinatorAgent, *exploration_roles, ExperimenterAgent, WatchdogAgent)
    }

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Create session `Task` state, writable `ExplorationPool`, and live report trigger."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.workspaces_directory = (self.session_directory / self.WORKSPACES_DIR_NAME).resolve()
        self.overview_report_path = (self.session_directory / "report.md").resolve()
        self.shared_docs = SharedDocs(self.session_directory)
        self.shared_directory = self.shared_docs.directory.resolve()
        self.target_profile_path = (self.shared_directory / self.TARGET_PROFILE_FILENAME).resolve()
        self.runbook_path = (self.shared_directory / self.RUNBOOK_FILENAME).resolve()
        self.task = Task(self.session_directory, auto_start_clock=False)
        self.exploration_pool = ExplorationPool(
            self.session_directory,
            elapsed_clock=lambda: self.task.elapsed_seconds,
        )
        self.frontier_brief_path = (
            self.exploration_pool.directory / FRONTIER_BRIEF_FILENAME
        ).resolve()
        self.knowledge_base = KnowledgeBase(
            self.session_directory,
            builtin_roots=self.knowledge_base_dirs,
        )
        self.initial_reference_resolved = asyncio.Event()
        if not self.reference_sessions or not self.exploration_pool.is_empty():
            self.initial_reference_resolved.set()
        self.checkpoint = DefaultWorkflowCheckpoint()
        self.subflows_restored = True
        self.active_event = asyncio.Event()
        self.was_activated = False
        self.stop_requested = asyncio.Event()
        self.operator_pause_reason: str | None = None
        self.can_clear_task_stop = False
        self.resume_guidance_sent = False
        self.coordinator: CoordinatorAgent | None = None
        self.report_requested = asyncio.Event()
        self.report_lock = asyncio.Lock()
        self.report_dirty_seq = 0
        self.report_flushed_seq = 0
        self.cached_compute_totals: tuple[int, int, int] = (-1, 0, 0)
        self.report_outcome: str | None = None
        self.watchdog_wake = asyncio.Event()
        self.watchdog_wake_reasons: list[str] = []
        self.watchdog_next_interval_seconds: float | None = None
        self.watchdog_wake_settled_target: int | None = None
        self.exploration_pool.on_update = self.request_report_refresh
        self.knowledge_base.on_update = self.request_report_refresh
        self.base_knowledge_roots = tuple(Path(p).resolve() for p in self.knowledge_base_dirs)
        self.explorer_quota_cap: int | None = type(self).explorer_quota_cap
        self.host_workflow: DefaultWorkflow = self
        self.active_overlay: WorkflowOverlay | None = None
        self.overlay_fallback_stack: list[WorkflowOverlay] = []
        self.rolled_back_overlays: set[type[DefaultWorkflow]] = set()
        self.node_overlays: dict[str, WorkflowOverlay | None] = {}
        self.syncing_overlay_team = False
        self.overlay_resync_task: asyncio.Task[None] | None = None
        self.checker_pool: CheckerPool | None = None
        self.standby_viewer_runtimes: list[ object ] = []
        self.exploration: ExplorationSubflow
        self.experiments: ExperimentSubflow

    @classmethod
    def validate_saved_session(cls, session_directory: Path) -> None:
        """Verify base session stores and `DefaultWorkflowCheckpoint` compatibility."""
        super().validate_saved_session(session_directory)
        try:
            load_checkpoint(session_directory)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(
                f"Session {session_directory.name!r} uses an incompatible or corrupted saved format "
                f"and cannot be opened ({error}); delete it with "
                f"'forersi delete --session {session_directory.name}' or choose a new session name."
            ) from error

    async def run(self, workspace_id: str) -> WorkflowState:
        """Execute `BaseWorkflow.run` and write the final `report.md` snapshot after all agents close."""
        paused_by_fault = False
        try:
            try:
                return await super().run(workspace_id)
            except* AgentTurnError as faults:
                first_fault = faults.exceptions[0]
                if not self.stop_reason:
                    self.stop_reason = str(first_fault)
                logger.error("Workflow paused on runtime/quota fault: {}", first_fault)
                paused_by_fault = True
        finally:
            if self.report_outcome is not None and self.task.current_task is not None:
                await self.publish_task_report(outcome=self.report_outcome)
        assert paused_by_fault
        return WorkflowState.STOPPED

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Supervise Coordinator task intake, standby/resume activation, and team subflows.

        Called by `BaseWorkflow.run`. Returns `WorkflowState.STOPPED` when halted by a task
        deadline or confirmed stop condition, or `None` when all branches settle normally.

        Orchestration flow:
            [resume] load `checkpoint.json` & restore saved role quotas
                --> start `CoordinatorAgent` (`PAUSED` in standby, active otherwise)
                --> [standby or stopped/completed] wait on `active_event` (`watch_resume_requests` / MCP tools)
                --> `ensure_subflows_restored` --> start task clock & `wait_for_stop`
                --> await `TaskRevision` --> run `ExplorationSubflow`, `ExperimentSubflow`,
                    `Watchdog`, `relay_task_revisions`, and `publish_task_reports`
                --> [finally] pause clock, cancel workers, and `finalize_progress`
        """
        self.checker_pool = CheckerPool(self, workspace_id)
        self.exploration = ExplorationSubflow(self, workspace_id)
        self.experiments = ExperimentSubflow(self, workspace_id)
        self.subflows_restored = not self.resume

        if self.resume:
            self.prepare_resumed_identities()
            if (existing_revision := self.task.current_task) is not None:
                saved_team = existing_revision.task_submission.agent_team
                team_roles = self.effective_team_roles(saved_team.roles)
                async with self.agent_scheduler.role_quota_update(
                    team_roles,
                    context_window_tokens=saved_team.effective_context_window_tokens,
                    auto_compact_percent=saved_team.effective_auto_compact_percent,
                ):
                    pass

        needs_operator_update = self.resume and (
            self.task.recorded_stop is not None or self.prior_state == WorkflowState.COMPLETED
        )
        self.can_clear_task_stop = self.resume

        # Stage 1: Launch the user-facing Coordinator (paused in standby so Work progress keeps focus).
        if self.standby:
            from forersi.agent_runtimes.saved_transcript import (
                mount_standby_member_runtimes,
            )

            expected_coord = self.checkpoint.coordinator_name or CoordinatorAgent.role_name.lower()
            coordinator, standby_runtimes = await asyncio.gather(
                self.start_entry_agent(
                    CoordinatorAgent,
                    workspace_id,
                    focus_pane=False,
                    initial_state=AgentState.PAUSED,
                ),
                mount_standby_member_runtimes(
                    self.session_directory,
                    workspace_id,
                    tool_mcp_host=self.tool_mcp_host,
                    default_harness=self.config.harness_or_default,
                    role_configs=self.saved_standby_role_configs(),
                    paused_members=self.paused_checkpoint_members(),
                    skip_members=((self.workgroups.global_workgroup.workgroup_name, expected_coord),),
                ),
            )
            self.coordinator = coordinator
            self.standby_viewer_runtimes = list(standby_runtimes)
        else:
            coordinator = await self.start_entry_agent(
                CoordinatorAgent,
                workspace_id,
                focus_pane=True,
                initial_state=None,
            )
            self.coordinator = coordinator
            self.save_checkpoint()
        if self.resume and (self.standby or not needs_operator_update):
            coordinator.inbox = [
                entry
                for entry in coordinator.inbox
                if not str(entry.get("message", "")).startswith("[Session recovery]")
            ]
            coordinator.add_to_inbox(self.build_resume_notice(needs_operator_update))

        operator_stop_waiter = self.subflow_tasks.create_task(self.stop_requested.wait())
        workers: list[asyncio.Task[object]] = [
            operator_stop_waiter,
            self.subflow_tasks.create_task(self.watch_resume_requests()),
            self.subflow_tasks.create_task(self.watch_stop_requests()),
            self.subflow_tasks.create_task(self.watch_workflow_switches()),
            self.subflow_tasks.create_task(coordinator.receive_task()),
        ]
        if not self.standby and needs_operator_update:
            workers.append(
                self.subflow_tasks.create_task(self.prompt_coordinator_for_resume_decision())
            )
        completed = False
        paused_by_fault = False
        try:
            if not self.standby and not needs_operator_update:
                await self.activate_from_coordinator()
            await self.wait_until_active()
            if not self.stop_requested.is_set():
                self.ensure_subflows_restored()

                self.task.start_clock()
                self.on_usage_updated(self.collect_usage())
                task_stop_waiter = self.subflow_tasks.create_task(self.task.wait_for_stop())
                workers.append(task_stop_waiter)

                # Stage 2: Start team subflows once revision 1 (or the resumed revision) is active.
                start_revision = await self.task.wait_for_revision()
                if start_revision is not None and not self.stop_requested.is_set():
                    self.task.start_clock()
                    self.on_usage_updated(self.collect_usage())
                    if not self.task.should_stop and not self.stop_requested.is_set():
                        extra_workers = tuple(
                            self.extra_subflow_workers(workspace_id, start_revision)
                        )
                        workers.extend((
                            self.subflow_tasks.create_task(self.relay_task_revisions(start_revision)),
                            self.subflow_tasks.create_task(self.experiments.run()),
                            self.subflow_tasks.create_task(run_watchdog_subflow(self, workspace_id)),
                            self.subflow_tasks.create_task(self.publish_task_reports()),
                            *(self.subflow_tasks.create_task(coro) for coro in extra_workers),
                        ))
                        exploration = self.subflow_tasks.create_task(self.exploration.run())
                        workers.append(exploration)
                        await asyncio.wait(
                            (exploration, task_stop_waiter, operator_stop_waiter),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if not self.task.should_stop and not self.stop_requested.is_set():
                            exploration.result()
                            completed = True
        except BaseException as error:
            self.shutting_down = True
            if (fault := first_recoverable_fault(error)) is not None:
                paused_by_fault = True
                self.stop_reason = str(fault)
                self.operator_pause_reason = (
                    f"{fault} Run `forersi resume` after resolving the issue to continue."
                )
                logger.error("Workflow paused on recoverable fault: {}", fault)
            else:
                raise
        finally:
            # Stage 3: Pause active clock, close intake, cancel workers, and persist checkpoint / outcome.
            self.shutting_down = True
            self.task.close_submissions()
            task_stop = None if completed or not self.was_activated else self.task.stop_decision
            if task_stop is not None and not self.stop_reason:
                self.stop_reason = task_stop.reason
            for worker in workers:
                if not worker.done() and not worker.cancelling():
                    worker.cancel()
            results = await asyncio.gather(*workers, return_exceptions=True)
            for res in results:
                if isinstance(res, BaseException) and (fault := first_recoverable_fault(res)) is not None:
                    paused_by_fault = True
                    if not self.stop_reason:
                        self.stop_reason = str(fault)
                    if not self.operator_pause_reason:
                        self.operator_pause_reason = (
                            f"{fault} Run `forersi resume` after resolving the issue to continue."
                        )
            if self.was_activated or paused_by_fault:
                self.finalize_progress(completed=completed, task_stop=task_stop)
            await self.release_standby_viewer_runtimes(preserve_panes=False)
            if self.stop_requested.is_set():
                # Give `ToolMcpHost` time to flush the `stop_workflow` HTTP reply to the Coordinator CLI.
                await asyncio.sleep(0.25)
        if not self.was_activated and not paused_by_fault and self.prior_state is not None:
            return self.prior_state  # type: ignore[return-value]
        if task_stop is not None or self.stop_requested.is_set() or paused_by_fault:
            return WorkflowState.STOPPED
        return None

    async def wait_until_active(self) -> None:
        """Block until the workflow transitions out of standby or awaiting-update mode."""
        await self.active_event.wait()

    def paused_checkpoint_members(self) -> set[tuple[str, str]]:
        """Return `(workgroup_name, agent_name)` pairs active at pause when not `COMPLETED`."""
        if self.prior_state == WorkflowState.COMPLETED:
            return set()
        paused: set[tuple[str, str]] = set()
        if self.checkpoint.coordinator_name:
            paused.add((self.config.GLOBAL_WORKGROUP_NAME, self.checkpoint.coordinator_name))
        for wd_name in self.checkpoint.watchdog_pool_agents:
            paused.add((WATCHDOGS_WORKGROUP_NAME, wd_name))
        for checker_name in self.checkpoint.checker_pool_agents:
            paused.add((CHECKERS_WORKGROUP_NAME, checker_name))
        for exp_name in self.checkpoint.experimenter_pool_agents:
            paused.add((EXPERIMENTERS_WORKGROUP_NAME, exp_name))
        for slot in self.checkpoint.explorer_pool_slots:
            if slot.explorer_name:
                paused.add((EXPLORERS_WORKGROUP_NAME, slot.explorer_name))
        return paused

    def saved_standby_role_configs(self) -> dict[str, AgentConfig]:
        """Resolve one default `AgentConfig` per team role from the saved `TaskRevision` for standby viewing."""
        configs: dict[str, AgentConfig] = {}
        default_harness = self.config.harness_or_default
        if (existing_revision := self.task.current_task) is None:
            return configs
        saved_team = existing_revision.task_submission.agent_team
        for role_name, allocations in self.effective_team_roles(saved_team.roles).items():
            if not allocations:
                continue
            chosen = next((a for a in allocations if a.quota != 0), allocations[0])
            configs[role_name] = AgentConfig(
                harness=chosen.harness or default_harness,
                model=chosen.model,
                effort=chosen.effort,
                max_subagents=chosen.max_subagents,
                context_window_tokens=saved_team.effective_context_window_tokens,
                auto_compact_percent=saved_team.effective_auto_compact_percent,
            )
        return configs

    async def release_standby_viewer_runtimes(self, *, preserve_panes: bool) -> None:
        """Close standby viewer runtimes, preserving dormant panes in place when resuming live work."""
        if not self.standby_viewer_runtimes:
            return
        runtimes = list(self.standby_viewer_runtimes)
        self.standby_viewer_runtimes.clear()
        if preserve_panes:
            await asyncio.gather(
                *(rt.handoff_to_dormant() for rt in runtimes),  # type: ignore[attr-defined]
                return_exceptions=True,
            )
        else:
            await asyncio.gather(
                *(rt.close(fast=True) for rt in runtimes),  # type: ignore[attr-defined]
                return_exceptions=True,
            )

    def bind_reference_sessions(self, reference_sessions: Sequence[ReferenceSession]) -> None:
        """Bind read-only `--reference` sessions and gate Experimenter seed study until adoption resolves."""
        super().bind_reference_sessions(reference_sessions)
        if self.reference_sessions and self.exploration_pool.is_empty():
            self.initial_reference_resolved.clear()
        else:
            self.initial_reference_resolved.set()

    def has_target_profile(self) -> bool:
        """Return whether a non-empty `shared/target_profile.md` already exists on disk."""
        try:
            return self.target_profile_path.is_file() and self.target_profile_path.stat().st_size > 0
        except OSError:
            return False

    def has_experiment_runbook(self) -> bool:
        """Return whether a non-empty `shared/experiment_runbook.md` already exists on disk."""
        try:
            return self.runbook_path.is_file() and self.runbook_path.stat().st_size > 0
        except OSError:
            return False

    def ensure_subflows_restored(self) -> None:
        """Restore subflow queues and group checkpoints once before mutating resumed subflows."""
        if self.reference_sessions and self.exploration_pool.is_empty():
            self.initial_reference_resolved.clear()
        else:
            self.initial_reference_resolved.set()
        if self.subflows_restored:
            return
        self.subflows_restored = True
        if self.resume and self.task.current_task is not None:
            if self.checker_pool is not None:
                self.checker_pool.restore_from_checkpoint(self.checkpoint)
            self.experiments.restore_from_checkpoint(self.checkpoint)
            self.exploration.restore_from_checkpoint(self.checkpoint)
            if not self.has_experiment_runbook() or self.experiments.has_runnable_team_work():
                self.experiments.request_team_update(None, self.task.current_task)

    async def activate_from_coordinator(self, *, force_search_slots: bool = False) -> None:
        """Promote a standby or awaiting-update workflow into live `RUNNING` execution."""
        await self.release_standby_viewer_runtimes(preserve_panes=True)
        self.operator_pause_reason = None
        self.stop_reason = None
        self.can_clear_task_stop = False
        self.ensure_subflows_restored()
        if force_search_slots:
            self.exploration.clear_idle_search_states()
        if self.on_resumed is not None:
            self.on_resumed()
        if self.coordinator is not None and self.coordinator.state == AgentState.PAUSED:
            await self.coordinator.set_state(AgentState.READY)
        self.was_activated = True
        self.active_event.set()
        self.save_checkpoint()

    @property
    def is_resumable_shutdown(self) -> bool:
        """Return whether an active stop/shutdown preserves in-flight branches and experiments for resume."""
        stop = self.task.stop_decision
        if stop is not None:
            return stop.is_budget_limit
        return self.shutting_down

    def request_operator_stop(
        self,
        reason: str,
        *,
        finish_task: bool,
    ) -> Literal["paused", "finished"]:
        """Handle `stop_workflow` from the Coordinator by pausing resumably or latching `TaskStop`."""
        cleaned = reason.strip()
        if finish_task and self.task.current_task is not None:
            self.ensure_subflows_restored()
            self.standby = False
            self.was_activated = True
            stop = self.task.record_operator_stop(cleaned)
            self.stop_reason = stop.reason
            mode: Literal["paused", "finished"] = "finished"
        else:
            if self.was_activated or self.prior_state != WorkflowState.COMPLETED:
                self.operator_pause_reason = f"Paused by user request: {cleaned}"
                self.stop_reason = self.operator_pause_reason
            mode = "paused"
        self.shutting_down = True
        self.task.close_submissions()
        self.stop_requested.set()
        self.active_event.set()
        return mode

    async def watch_stop_requests(self) -> None:
        """Watch `<session>/runtime/.stop-request` (`pause` or `finish`) from UI controls."""
        request_file = WorkflowRunner.stop_request_path(self.session_directory)
        while not self.shutting_down:
            if request_file.is_file():
                try:
                    raw = request_file.read_text(encoding="utf-8", errors="replace").strip().lower()
                except OSError:
                    raw = "pause"
                finally:
                    request_file.unlink(missing_ok=True)
                finish_task = raw == "finish"
                reason = "Stopped from UI" if finish_task else "Paused from UI"
                self.request_operator_stop(reason, finish_task=finish_task)
                return
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)

    @staticmethod
    def finalize_paused_session_stop(session_directory: Path, reason: str) -> None:
        """Finalize an already-paused session offline when the user clicks `Terminate` (`finish`)."""
        task = Task(session_directory)
        if task.current_task is None:
            return
        stop = task.record_operator_stop(reason.strip())
        pool = ExplorationPool(session_directory)
        checkpoint = load_checkpoint(session_directory)
        interrupted_ids = set(checkpoint.interrupted_runs)
        for item in pool.list():
            if item.exploration_id is None:
                continue
            if item.status == "experimenting" or item.exploration_id in interrupted_ids:
                status = "mature" if item.exploration_id == BASELINE_ID else "retired"
                pool.update(
                    item.exploration_id,
                    status=status,
                    cleanup_pending=True,
                    branch_stop_reason=stop.reason,
                )
            elif item.status in ACTIVE_EXPLORATION_STATUSES:
                status = "mature" if item.exploration_id == BASELINE_ID else "retired"
                pool.update(
                    item.exploration_id,
                    status=status,
                    branch_stop_reason=stop.reason,
                )
        updated_ckpt = checkpoint.model_copy(
            update={
                "explorer_pool_slots": [],
                "pending_conclusion_items": [],
                "pending_implementation_items": [],
                "pending_implementation_feedback": {},
                "pending_continuation_parents": [],
                "requested_directions": [],
                "experiment_queue_hints": {},
                "interrupted_runs": {},
                "pending_agent_inboxes": {},
            }
        )
        save_checkpoint(session_directory, updated_ckpt)
        record_path = (
            WorkflowRunner.runtime_directory(session_directory) / WorkflowConfig.SESSION_RECORD_NAME
        )
        if record_path.is_file():
            try:
                record = json.loads(record_path.read_text(encoding="utf-8"))
                record["state"] = WorkflowState.STOPPED.value
                record["stop_reason"] = stop.reason
                write_private_text(record_path, json.dumps(record, indent=2) + "\n")
            except (OSError, UnicodeError, json.JSONDecodeError):
                pass
        write_task_report(
            pool,
            task.current_task.task_submission.goal,
            outcome=stop.reason,
        )

    async def watch_resume_requests(self) -> None:
        """Watch `<session>/runtime/.resume-request` from `WorkProgressApp` or `forersi resume` while in standby.

        When the session can continue automatically, activates team execution immediately; when
        a completed or stopped task awaits user instructions, unpauses and focuses the Coordinator
        while keeping standby `prior_state` intact until `activate_from_coordinator` runs.
        """
        request_file = WorkflowRunner.resume_request_path(self.session_directory)
        while not self.active_event.is_set() and not self.shutting_down:
            if request_file.is_file():
                try:
                    can_auto_run = (
                        (self.task.current_task is not None or self.config.task is not None)
                        and self.task.recorded_stop is None
                        and self.prior_state != WorkflowState.COMPLETED
                    )
                    if can_auto_run:
                        problem = await check_team_backends_ready(self)
                        if problem is None:
                            await self.activate_from_coordinator()
                            return
                        if self.coordinator is not None:
                            self.coordinator.add_to_inbox(
                                f"Cannot auto-resume session: {problem} Run `forersi resume` in a terminal "
                                "to authenticate interactively, or update `agent_team.roles` with `submit_task`."
                            )
                    if self.coordinator is not None:
                        if self.coordinator.state == AgentState.PAUSED:
                            await self.coordinator.set_state(AgentState.READY)
                        terminal_id = self.coordinator.agent_runtime.terminal_id
                        if terminal_id is not None:
                            await run_terminal(
                                ["agent", "focus", terminal_id],
                                self.coordinator.agent_runtime.terminal_session_name,
                                capture_output=True,
                            )
                        self.subflow_tasks.create_task(
                            self.prompt_coordinator_for_resume_decision()
                        )
                finally:
                    request_file.unlink(missing_ok=True)
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)

    async def prompt_coordinator_for_resume_decision(self) -> None:
        """Greet the operator in the Coordinator pane when a stopped/completed task needs guidance."""
        coordinator = self.coordinator
        if (
            self.resume_guidance_sent
            or coordinator is None
            or self.shutting_down
            or self.active_event.is_set()
        ):
            return
        self.resume_guidance_sent = True
        notice = self.build_resume_notice(needs_operator_update=True)
        prompt = (
            f"{notice}\n\n"
            "Briefly summarize in 1-2 sentences why this session previously stopped and ask the user "
            "how they would like to proceed (do not call `resume_workflow` or `submit_task` until the "
            "user confirms their choice)."
        )
        try:
            await coordinator.run_unstructured_turn(prompt, step="resume_guidance")
        except TURN_RUNTIME_EXCEPTIONS as error:
            logger.warning("Coordinator resume greeting skipped after turn error: {}", error)

    def prepare_resumed_identities(self) -> None:
        """Load `checkpoint.json` and restore sequence counters, Coordinator name, and transcripts."""
        self.checkpoint = load_checkpoint(self.session_directory)
        self.agent_scheduler.agent_name_counters.update(self.checkpoint.agent_name_counters)
        if self.checkpoint.coordinator_name is not None:
            self.workgroups.global_workgroup.saved_agent_names[
                CoordinatorAgent.role_name
            ] = self.checkpoint.coordinator_name
        for member_name, paths in self.checkpoint.retired_records.items():
            self.workgroups.global_workgroup.retired_records[member_name] = tuple(
                Path(path) for path in paths
            )
        for member_key, notices in self.checkpoint.pending_agent_inboxes.items():
            workgroup_name, sep, agent_name = member_key.partition("/")
            if not sep or not workgroup_name or not agent_name or not notices:
                continue
            group = (
                self.workgroups.global_workgroup
                if workgroup_name == self.config.GLOBAL_WORKGROUP_NAME
                else self.workgroups.ensure(workgroup_name)
            )
            group.stash_saved_inbox(
                agent_name,
                [{"sender": entry.sender, "message": entry.message} for entry in notices],
            )
        state_file = self.active_workflow_state_path()
        if state_file.is_file():
            with suppress(OSError, ValueError, TypeError, json.JSONDecodeError):
                payload = json.loads(state_file.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and payload.get("status") == "active":
                    raw_dir = str(payload.get("workflow_dir") or "").strip()
                    saved_host = str(payload.get("host_workflow_spec") or "").strip()
                    cur_host = str(self.config.workflow_name).strip()
                    if (
                        raw_dir
                        and Path(raw_dir).is_dir()
                        and (not saved_host or saved_host == cur_host)
                        and Path(raw_dir).resolve()
                        != (Path(cur_host).resolve() if Path(cur_host).exists() else None)
                    ):
                        self.mount_workflow_overlay(Path(raw_dir))
                    elif saved_host and saved_host != cur_host:
                        state_file.unlink(missing_ok=True)
        self.restore_pinned_node_overlays()

    def build_resume_notice(self, needs_operator_update: bool) -> str:
        """Build a concise inbox summary orienting the resumed Coordinator."""
        items = self.exploration_pool.list()
        counts: dict[str, int] = {}
        for item in items:
            counts[item.status] = counts.get(item.status, 0) + 1
        summary = ", ".join(f"{status}={count}" for status, count in sorted(counts.items())) or "empty"
        revision = self.task.current_task
        rev_text = (
            f"task revision {revision.revision_number} ({revision.revision_file_path.resolve()})"
            if revision is not None
            else "no accepted task yet"
        )
        elapsed = f"{self.task.elapsed_seconds:.1f}s"
        usage_note = ""
        if self.task.used_tokens > 0:
            cost_suffix = f" ({format_usd(self.task.used_cost_usd)})" if self.task.used_cost_usd > 0 else ""
            usage_note = f"; accumulated usage: {format_token_count(self.task.used_tokens)} tokens{cost_suffix}"
        if self.standby:
            mode = (
                "Session opened in standby inspection mode. Team execution is paused until "
                "the user asks to continue (call `resume_workflow` or `submit_task`)."
            )
        elif needs_operator_update:
            recorded_stop = self.task.recorded_stop
            reason = (
                recorded_stop.reason
                if recorded_stop is not None
                else "All prior exploration branches finished."
            )
            if recorded_stop is None:
                next_action = "call `resume_workflow`, `submit_task`, or `request_exploration_direction` to continue."
            elif recorded_stop.cause == "operator":
                next_action = "call `resume_workflow` to continue under the current task, or `submit_task` to revise requirements."
            elif recorded_stop.cause in ("deadline", "budget"):
                next_action = (
                    "call `submit_task` with an updated `time_budget`, `token_budget`, "
                    "or `cost_budget` to continue."
                )
            else:
                next_action = "call `submit_task` with updated `stop_conditions` or budgets to continue."
            mode = f"Session resumed in interactive mode ({reason}). Wait for the user's instructions, then {next_action}"
        else:
            mode = "Session resumed; in-flight workgroups and experiments are continuing."
        return (
            f"[Session recovery] Prior state: {self.prior_state or 'unknown'}; {rev_text}; "
            f"accumulated active runtime: {elapsed}{usage_note}; pool items: {summary}. {mode}"
        )

    def save_checkpoint(self) -> None:
        """Persist `runtime/workflow/checkpoint.json` and the task clock.

        Flushing `runtime/task/elapsed.json` at the same cadence bounds how much active runtime a
        host crash or forced kill can lose before `time_budget` is re-evaluated on resume.
        """
        if self.storage_abandoned:
            return
        self.task.flush_elapsed()
        if not hasattr(self, "exploration") or not hasattr(self, "experiments"):
            return
        watchdog_agents = dict(self.checkpoint.watchdog_pool_agents)
        if (wd_group := self.workgroups.workgroups_by_name.get(WATCHDOGS_WORKGROUP_NAME)) is not None:
            for member_name in wd_group.saved_member_names:
                watchdog_agents.setdefault(member_name, 0)
            for wd_member in wd_group.members_of_role(WatchdogAgent):
                watchdog_agents[wd_member.agent_name] = max(
                    watchdog_agents.get(wd_member.agent_name, 0),
                    wd_member.review_number,
                )

        retired_records: dict[str, list[str]] = {
            name: list(paths) for name, paths in self.checkpoint.retired_records.items()
        }
        for group in self.workgroups.values():
            for name, paths in group.retired_records.items():
                if paths:
                    existing_paths = retired_records.get(name, [])
                    retired_records[name] = list(
                        dict.fromkeys((*existing_paths, *(str(path) for path in paths)))
                    )

        pending_inboxes = self.snapshot_pending_agent_inboxes()
        if not self.subflows_restored:
            self.checkpoint = self.checkpoint.model_copy(
                update={
                    "agent_name_counters": dict(self.agent_scheduler.agent_name_counters),
                    "coordinator_name": self.workgroups.global_workgroup.saved_agent_names.get(
                        CoordinatorAgent.role_name, self.checkpoint.coordinator_name
                    ),
                    "watchdog_pool_agents": watchdog_agents,
                    "pending_agent_inboxes": pending_inboxes,
                    "retired_records": retired_records,
                }
            )
            save_checkpoint(self.session_directory, self.checkpoint)
            return

        self.checkpoint = DefaultWorkflowCheckpoint(
            agent_name_counters=dict(self.agent_scheduler.agent_name_counters),
            coordinator_name=self.workgroups.global_workgroup.saved_agent_names.get(
                CoordinatorAgent.role_name, self.checkpoint.coordinator_name
            ),
            baseline_settled=self.exploration.baseline_settled,
            baseline_attempts=self.exploration.baseline_attempts,
            watchdog_pool_agents=watchdog_agents,
            checker_pool_agents=(
                self.checker_pool.snapshot_agent_names()
                if self.checker_pool is not None
                else []
            ),
            experimenter_pool_agents=self.experiments.snapshot_agent_names(),
            explorer_pool_slots=self.exploration.snapshot_slot_checkpoints(),
            pending_conclusion_items=self.exploration.snapshot_pending_conclusions(),
            pending_implementation_items=self.exploration.snapshot_pending_implementations(),
            pending_implementation_feedback=self.exploration.snapshot_pending_implementation_feedback(),
            pending_continuation_parents=list(self.exploration.pending_continuation_parents),
            requested_directions=list(self.exploration.requested_directions),
            experiment_queue_hints=self.experiments.snapshot_queue_hints(),
            interrupted_runs=self.experiments.snapshot_interrupted_runs(),
            pending_agent_inboxes=pending_inboxes,
            retired_records=retired_records,
        )
        save_checkpoint(self.session_directory, self.checkpoint)

    def snapshot_pending_agent_inboxes(self) -> dict[str, list[InboxNoticeCheckpoint]]:
        """Snapshot unread workflow/Watchdog notices across saved workgroup buffers and live agents."""
        snapshots: dict[str, list[InboxNoticeCheckpoint]] = {}
        for group in self.workgroups.values():
            for agent_name, saved_entries in group.saved_inboxes.items():
                items = [
                    InboxNoticeCheckpoint(sender=str(e["sender"]), message=str(e["message"]))
                    for e in saved_entries
                    if e.get("message")
                ]
                if items:
                    snapshots[f"{group.workgroup_name}/{agent_name}"] = items
            for agent_name, agent in group.agents.items():
                if not agent.inbox:
                    continue
                items = [
                    InboxNoticeCheckpoint(sender=str(e["sender"]), message=str(e["message"]))
                    for e in agent.inbox
                    if e.get("message")
                ]
                if items:
                    key = f"{group.workgroup_name}/{agent_name}"
                    snapshots.setdefault(key, []).extend(items)
        return snapshots

    def clear_pending_agent_inboxes(self) -> None:
        """Clear saved and live unread agent inbox buffers when the workflow finalizes completely."""
        for group in self.workgroups.values():
            group.saved_inboxes.clear()
            for agent in group.agents.values():
                agent.inbox.clear()

    async def close_workflow(self) -> None:
        """Close `Task` submission intake and drain any background overlay resync on shutdown."""
        self.task.close_submissions()
        if self.overlay_resync_task is not None and not self.overlay_resync_task.done():
            self.overlay_resync_task.cancel()
            await asyncio.gather(self.overlay_resync_task, return_exceptions=True)
        self.overlay_resync_task = None

    def on_usage_updated(self, summary: SessionUsageSummary) -> None:
        """Evaluate cumulative `token_budget` and `cost_budget` against live session usage."""
        if not self.shutting_down:
            self.task.record_usage(
                total_tokens=summary.total.total_tokens,
                cost_usd=summary.total.cost_usd,
            )

    def request_watchdog_review(self, reason: str) -> None:
        """Signal `run_watchdog_subflow` to run an early anomaly-driven review once cooldown elapses."""
        cleaned = reason.strip()
        if cleaned and cleaned not in self.watchdog_wake_reasons:
            self.watchdog_wake_reasons.append(cleaned)
        self.watchdog_wake.set()

    def consume_watchdog_wake_reasons(self) -> tuple[str, ...]:
        """Drain and return pending anomaly wake reasons while clearing `self.watchdog_wake`."""
        self.watchdog_wake.clear()
        reasons = tuple(self.watchdog_wake_reasons)
        self.watchdog_wake_reasons.clear()
        return reasons

    def configure_watchdog_wakeup(
        self,
        *,
        next_review_after_seconds: int | None = None,
        wake_after_settled_nodes: int | None = None,
        validate_only: bool = False,
    ) -> dict[str, int]:
        """Validate or record Watchdog-chosen time and settled-node wakeup conditions for its next audit."""
        if next_review_after_seconds is not None and (
            isinstance(next_review_after_seconds, bool)
            or not isinstance(next_review_after_seconds, int)
            or next_review_after_seconds < 60
        ):
            raise ValueError("next_review_after_seconds must be an integer >= 60 seconds.")
        if wake_after_settled_nodes is not None and (
            isinstance(wake_after_settled_nodes, bool)
            or not isinstance(wake_after_settled_nodes, int)
            or wake_after_settled_nodes < 1
        ):
            raise ValueError("wake_after_settled_nodes must be an integer >= 1.")
        if validate_only:
            return {}
        scheduled: dict[str, int] = {}
        if next_review_after_seconds is not None:
            self.watchdog_next_interval_seconds = float(next_review_after_seconds)
            scheduled["next_review_after_seconds"] = next_review_after_seconds
        if wake_after_settled_nodes is not None:
            self.watchdog_wake_settled_target = wake_after_settled_nodes
            if hasattr(self, "exploration"):
                self.exploration.settled_since_watchdog = 0
            scheduled["wake_after_settled_nodes"] = wake_after_settled_nodes
        return scheduled

    async def deliver_agent_notice(
        self,
        agent: BaseAgent,
        message: str,
        *,
        sender: BaseAgent | None = None,
        steer: bool = True,
    ) -> None:
        """Deliver `message` via bounded mid-turn `steer` when `agent` is `RUNNING`, else via `inbox`."""
        if steer and agent.state == AgentState.RUNNING:
            try:
                async with asyncio.timeout(5.0):
                    await agent.send_message(message, mode="steer")
                return
            except (TimeoutError, *TURN_RUNTIME_EXCEPTIONS) as error:
                logger.warning(
                    "Could not steer {} immediately; queued notice for next turn: {}",
                    agent.get_full_name(),
                    error,
                )
        if agent.state not in (AgentState.RETIRED, AgentState.FAILED):
            agent.add_to_inbox(message, sender=sender)
            self.save_checkpoint()

    @staticmethod
    def same_task_requirements(
        first: TaskRevision | None,
        second: TaskRevision | None,
    ) -> bool:
        """Return True when `first` and `second` share identical non-scheduling task requirements."""
        if first is None or second is None:
            return False
        if first is second:
            return True
        return (
            first.task_submission.model_dump(exclude=SCHEDULING_TASK_FIELDS)
            == second.task_submission.model_dump(exclude=SCHEDULING_TASK_FIELDS)
        )

    async def deliver_watchdog_nudges(
        self,
        watchdog: WatchdogAgent,
        report_path: Path,
        nudges: Mapping[str, str] | None,
    ) -> None:
        """Deliver Watchdog review nudges natively to active internal teammates.

        Skips delivery if task requirements changed mid-audit or if a target names the user-facing
        `Coordinator`. `RUNNING` teammates receive an immediate native `steer` (falling back to
        `inbox` if settled or unreachable), and idle/sleeping teammates receive the notice at their
        next turn boundary.
        """
        if not nudges or not self.same_task_requirements(
            watchdog.review_revision, self.task.current_task
        ):
            return
        active_by_name = {
            agent.get_full_name(): agent for agent in tuple(self.agent_scheduler.active_agents)
        }
        header = f"[Watchdog #{watchdog.review_number} (`{report_path}`)]"
        for raw_target, raw_text in nudges.items():
            target = raw_target.strip()
            text = raw_text.strip()
            if not target or not text:
                continue
            member = active_by_name.get(target)
            if member is None or member is watchdog or member is self.coordinator:
                logger.debug("Skipping Watchdog nudge to non-team or inactive member {}", target)
                continue
            await self.deliver_agent_notice(member, f"{header}\n{text}", sender=watchdog, steer=True)

    async def apply_watchdog_rebalance(
        self,
        *,
        reviewed_revision: TaskRevision | None,
        role_quotas: Mapping[str, int | Literal["unlimited"]] | None = None,
        role_allocations: Mapping[str, Sequence[AgentAllocation]] | None = None,
        experiment_resource_units: Mapping[str, str] | None = None,
        validate_only: bool = False,
    ) -> dict[str, object]:
        """Validate or commit live Watchdog role/model allocation and `experiment_resources.units` adjustments."""
        if (
            not role_quotas
            and not role_allocations
            and experiment_resource_units is None
        ):
            return {}
        current_rev = self.task.current_task
        if (
            current_rev is None
            or not self.same_task_requirements(reviewed_revision, current_rev)
            or self.task.should_stop
            or self.task.submissions_closed
        ):
            return {}

        submission = current_rev.task_submission
        updated_roles = {r: list(allocs) for r, allocs in submission.agent_team.roles.items()}
        applied_quotas: dict[str, int | str] = {}
        applied_allocations: dict[str, list[dict[str, object]]] = {}
        required_role_names = {r.role_name for r in self.exploration_roles}
        valid_rebalance_roles = sorted(
            k
            for k in self.agent_scheduler.role_classes
            if k not in (CoordinatorAgent.role_name, WatchdogAgent.role_name)
        )
        normalized_quota_roles = {r.strip() for r in (role_quotas or {})}

        for raw_role, alloc_seq in (role_allocations or {}).items():
            role_name = raw_role.strip()
            if role_name in (CoordinatorAgent.role_name, WatchdogAgent.role_name):
                raise ValueError(
                    "Watchdog may rebalance Explorer, Checker, or Experimenter allocations, not Coordinator or Watchdog."
                )
            if role_name not in self.agent_scheduler.role_classes:
                raise ValueError(
                    f"Unknown rebalance role {role_name!r} (valid: {', '.join(valid_rebalance_roles)})."
                )
            if role_name in normalized_quota_roles:
                raise ValueError(
                    f"Specify {role_name!r} in either role_allocations or role_quotas, not both."
                )
            resolved_allocs = list(alloc_seq)
            has_nonzero = any(
                a.quota == "unlimited" or int(a.quota) > 0 for a in resolved_allocs
            )
            existing_allocs = updated_roles.get(role_name, [])
            if not existing_allocs and has_nonzero:
                raise ValueError(
                    f"Role {role_name!r} is omitted from agent_team.roles (external/disabled mode) and cannot be enabled without operator authorization."
                )
            if role_name in required_role_names and not has_nonzero:
                raise ValueError(
                    f"{role_name} total quota across all model allocations must remain at least 1 while the session is active."
                )
            if existing_allocs or resolved_allocs:
                updated_roles[role_name] = resolved_allocs
            applied_allocations[role_name] = [
                a.model_dump(mode="json", exclude_none=True) for a in resolved_allocs
            ]

        for raw_role, target_quota in (role_quotas or {}).items():
            role_name = raw_role.strip()
            if role_name in (CoordinatorAgent.role_name, WatchdogAgent.role_name):
                raise ValueError(
                    "Watchdog may rebalance Explorer, Checker, or Experimenter quotas, not Coordinator or Watchdog."
                )
            if role_name not in self.agent_scheduler.role_classes:
                raise ValueError(
                    f"Unknown rebalance role {role_name!r} (valid: {', '.join(valid_rebalance_roles)})."
                )
            if target_quota != "unlimited" and (
                isinstance(target_quota, bool)
                or not isinstance(target_quota, int)
                or target_quota < 0
            ):
                raise ValueError(
                    f"Quota for {role_name!r} must be a non-negative integer or 'unlimited', got {target_quota!r}."
                )
            if role_name in required_role_names and target_quota == 0:
                raise ValueError(f"{role_name} quota must remain at least 1 while the session is active.")

            existing_allocs = updated_roles.get(role_name, [])
            if not existing_allocs:
                if target_quota == 0:
                    continue
                raise ValueError(
                    f"Role {role_name!r} is omitted from agent_team.roles (external/disabled mode) and cannot be enabled without operator authorization."
                )
            updated_roles[role_name] = scale_allocation_quotas(existing_allocs, target_quota)
            applied_quotas[role_name] = target_quota

        updated_resources = submission.constraints.resources
        applied_units: list[str] | None = None
        if experiment_resource_units is not None:
            clean_units = {
                k.strip(): v.strip()
                for k, v in experiment_resource_units.items()
                if k.strip() and v.strip()
            }
            if not clean_units:
                raise ValueError(
                    "experiment_resource_units must contain at least one non-empty unit ID and description."
                )
            updated_exp_res = updated_resources.experiment_resources.model_copy(
                update={"units": clean_units}
            )
            updated_resources = updated_resources.model_copy(
                update={"experiment_resources": updated_exp_res}
            )
            applied_units = list(clean_units)

        updated_team = submission.agent_team.model_copy(update={"roles": updated_roles})
        updated_constraints = submission.constraints.model_copy(
            update={"resources": updated_resources}
        )
        updated_submission = submission.model_copy(
            update={"agent_team": updated_team, "constraints": updated_constraints}
        )
        if hasattr(self, "experiments"):
            self.experiments.validate_execution_mode(updated_submission)
        effective_roles = self.effective_team_roles(updated_roles)
        prior_effective_roles = self.effective_team_roles(submission.agent_team.roles)

        default_harness = canonical_harness_name(self.default_agent_config.harness)
        prior_targets = {
            (
                canonical_harness_name(a.harness) if a.harness is not None else default_harness,
                a.model,
            )
            for r_name, allocs in prior_effective_roles.items()
            if r_name != CoordinatorAgent.role_name
            for a in allocs
        }
        added_roles: dict[str, list[AgentAllocation]] = {}
        for r_name, allocs in effective_roles.items():
            if r_name == CoordinatorAgent.role_name or not any(a.quota != 0 for a in allocs):
                continue
            novel = [
                a
                for a in allocs
                if (
                    canonical_harness_name(a.harness) if a.harness is not None else default_harness,
                    a.model,
                )
                not in prior_targets
            ]
            if novel:
                added_roles[r_name] = novel
        if added_roles:
            from .agents.coordinator.tools import (
                check_team_backends_ready,
                find_unpriced_budget_models,
            )

            if updated_submission.constraints.cost_budget is not None and (
                unpriced := find_unpriced_budget_models(
                    self, added_roles, self.collect_usage()
                )
            ):
                models_text = ", ".join(repr(name) for name in unpriced)
                raise ValueError(
                    "constraints.cost_budget requires USD pricing for every active model, "
                    f"but no rate was found for {models_text} (configure {user_pricing_path()})."
                )
            if problem := await check_team_backends_ready(self, added_roles):
                raise ValueError(problem)

        if validate_only or (
            effective_roles == prior_effective_roles
            and updated_resources == submission.constraints.resources
        ):
            return {}

        prior_quota_event = self.agent_scheduler.quota_changed
        async with self.agent_scheduler.role_quota_update(
            effective_roles,
            context_window_tokens=updated_team.effective_context_window_tokens,
            auto_compact_percent=updated_team.effective_auto_compact_percent,
        ):
            new_revision = self.task.publish_task(updated_submission)
        if self.agent_scheduler.quota_changed is prior_quota_event:
            prior_quota_event.set()
            self.agent_scheduler.quota_changed = asyncio.Event()
        if hasattr(self, "experiments"):
            self.experiments.request_team_update(current_rev, new_revision)
        if self.checker_pool is not None:
            await self.checker_pool.reconcile_idle_members()
        if hasattr(self, "exploration"):
            self.exploration.publish_explorer_slots()
            self.exploration.wake_dispatcher()
        out: dict[str, object] = {"rebalanced_task_revision": new_revision.revision_number}
        if applied_quotas:
            out["applied_role_quotas"] = applied_quotas
        if applied_allocations:
            out["applied_role_allocations"] = applied_allocations
        if applied_units is not None:
            out["applied_experiment_resource_units"] = applied_units
        return out

    # ------------------------------------------------------------------
    # Live fault-isolated workflow directory switching & customization hooks
    # ------------------------------------------------------------------

    @staticmethod
    def workflow_switch_request_path(session_directory: Path) -> Path:
        """Return `<session>/runtime/.workflow-switch` polled for live workflow directory switches."""
        return WorkflowRunner.runtime_directory(session_directory) / WORKFLOW_SWITCH_REQUEST_NAME

    @staticmethod
    def supervisor_steer_request_path(session_directory: Path) -> Path:
        """Return `<session>/runtime/.supervisor-steer` polled for Layer-2 surgical steering."""
        return WorkflowRunner.runtime_directory(session_directory) / SUPERVISOR_STEER_REQUEST_NAME

    def active_workflow_state_path(self) -> Path:
        """Return `<session>/runtime/active_workflow.json` recording active/rolled-back switches."""
        return WorkflowRunner.runtime_directory(self.session_directory) / ACTIVE_WORKFLOW_STATE_NAME

    @staticmethod
    def supervisor_steer_receipt_path(session_directory: Path) -> Path:
        """Return `<session>/runtime/supervisor_steer_receipt.json` written after steering requests."""
        return WorkflowRunner.runtime_directory(session_directory) / SUPERVISOR_STEER_RECEIPT_NAME

    def active_workflow_source(self) -> str:
        """Return the canonical workflow spec or mounted overlay directory governing new nodes."""
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is not None:
            return str(overlay.package_dir)
        return str(self.config.workflow_name)

    def restore_pinned_node_overlays(self) -> None:
        """Reconstruct `self.node_overlays` from persisted `ExplorationItem.workflow_source` on resume."""
        current_source = self.active_workflow_source()
        root_source = str(self.config.workflow_name)
        cached_by_dir: dict[Path, WorkflowOverlay] = {}
        for item in self.exploration_pool.list():
            eid = item.exploration_id
            src = item.workflow_source
            if not eid or eid == BASELINE_ID or item.status not in ACTIVE_EXPLORATION_STATUSES:
                continue
            if not src or src == current_source:
                continue
            if src == root_source:
                self.node_overlays[eid] = None
                continue
            src_path = Path(src).expanduser()
            if not src_path.is_dir():
                continue
            resolved = src_path.resolve()
            if resolved not in cached_by_dir:
                with suppress(Exception):
                    cached_by_dir[resolved] = self.build_workflow_overlay(resolved)
            if resolved in cached_by_dir:
                self.node_overlays[eid] = cached_by_dir[resolved]

    def pin_node_workflow(self, exploration_id: str) -> None:
        """Pin the workflow version active when `exploration_id` starts so in-flight rules stay consistent."""
        if exploration_id and exploration_id != BASELINE_ID:
            self.node_overlays.setdefault(exploration_id, self.active_overlay)

    def overlay_for_node(self, exploration_id: str | None) -> WorkflowOverlay | None:
        """Return the pinned `WorkflowOverlay` for an in-flight node, or `self.active_overlay` for new work."""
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
        """Return `overlay` on the root host workflow, or `None` inside `overlay.delegate` `super()` calls."""
        if (
            overlay is None
            or self is not self.host_workflow
            or overlay.workflow_cls in self.rolled_back_overlays
        ):
            return None
        return overlay

    def build_workflow_overlay(self, candidate_dir: Path) -> WorkflowOverlay:
        """Load and smoke-render `<candidate_dir>/workflow.py` into a `WorkflowOverlay` without mounting."""
        loaded_cls = load_workflow_class_from_directory(candidate_dir)
        if not issubclass(loaded_cls, DefaultWorkflow):
            raise TypeError(
                f"Candidate workflow {candidate_dir} ({loaded_cls.__name__}) must subclass DefaultWorkflow."
            )
        delegate = object.__new__(loaded_cls)
        delegate.__dict__ = self.__dict__
        resolved_dir = candidate_dir.expanduser().resolve()
        extra_prompts = tuple(Path(p).resolve() for p in getattr(loaded_cls, "prompts_dirs", ()))
        merged_prompts = tuple(
            dict.fromkeys((*extra_prompts, *(Path(p).resolve() for p in type(self).prompts_dirs)))
        )
        extra_kb = tuple(Path(p).resolve() for p in getattr(loaded_cls, "knowledge_base_dirs", ()))
        merged_kb = tuple(dict.fromkeys((*extra_kb, *self.base_knowledge_roots)))
        overlay = WorkflowOverlay(
            package_dir=resolved_dir,
            workflow_cls=loaded_cls,
            delegate=delegate,
            prompts_dirs=merged_prompts,
            knowledge_base_dirs=merged_kb,
        )
        overlay_ctx = dict(self.extra_prompt_context())
        extra_fn = getattr(loaded_cls, "extra_prompt_context", None)
        if callable(extra_fn) and extra_fn is not DefaultWorkflow.extra_prompt_context:
            extra_map = extra_fn(delegate)
            if isinstance(extra_map, Mapping):
                overlay_ctx.update(extra_map)
        test_ctx = {
            **overlay_ctx,
            "role_name": CoordinatorAgent.role_name,
            "workgroup_name": CHECKERS_WORKGROUP_NAME,
            "exploration_database": self.exploration_pool.database_path.resolve(),
            "shared_cache": self.shared_cache,
        }
        for tpl in (
            "common/system.j2",
            "explorer/system.j2",
            "checker/system.j2",
            "experimenter/system.j2",
            "watchdog/system.j2",
        ):
            render_prompt_from_dirs(tpl, overlay.prompts_dirs, test_ctx)
        return overlay

    def mount_workflow_overlay(self, candidate_dir: Path) -> WorkflowOverlay:
        """Load `<candidate_dir>/workflow.py` in an isolated namespace and activate it onto `self`."""
        overlay = self.build_workflow_overlay(candidate_dir)
        if self.active_overlay is not None and self.active_overlay.package_dir != overlay.package_dir:
            self.overlay_fallback_stack.append(self.active_overlay)
        self.active_overlay = overlay
        self.apply_active_overlay_assets()
        self.write_workflow_switch_state(
            "active",
            workflow_dir=overlay.package_dir,
            class_name=overlay.workflow_cls.__name__,
        )
        logger.info(
            "Activated live workflow directory {} ({})",
            overlay.package_dir,
            overlay.workflow_cls.__name__,
        )
        return overlay

    async def activate_workflow_directory(self, candidate_dir: Path) -> WorkflowOverlay:
        """Hot-switch this live session to `candidate_dir` while keeping in-flight nodes on their start version."""
        for item in self.exploration_pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                self.pin_node_workflow(item.exploration_id)
        overlay = self.mount_workflow_overlay(candidate_dir)
        await self.sync_live_overlay_team()
        return overlay

    async def watch_workflow_switches(self) -> None:
        """Watch `<session>/runtime/.workflow-switch` and `.supervisor-steer` for Layer-2 controls."""
        request_file = self.workflow_switch_request_path(self.session_directory)
        steer_file = self.supervisor_steer_request_path(self.session_directory)
        while not self.shutting_down:
            if steer_file.is_file():
                await self.consume_supervisor_steer_requests(steer_file)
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
                    except Exception as error:  # noqa: BLE001
                        tb = traceback.format_exc()
                        logger.warning("Rejected live workflow switch to {}: {}", raw_target, error)
                        self.write_workflow_switch_state(
                            "rejected",
                            workflow_dir=Path(raw_target).expanduser(),
                            error=tb,
                        )
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)

    async def consume_supervisor_steer_requests(self, steer_file: Path) -> None:
        """Execute surgical Layer-2 Supervisor nudges, queue cancellations, direction injections, & rebalances."""
        try:
            raw_lines = steer_file.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return
        finally:
            steer_file.unlink(missing_ok=True)

        nudged: list[str] = []
        cancelled: list[str] = []
        skipped_cancels: list[str] = []
        queued_dirs: list[str] = []
        rebalance_summary: dict[str, object] = {}
        errors: list[str] = []
        last_request_id: str | None = None

        for raw_line in raw_lines:
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            if isinstance(req_id := payload.get("request_id"), str) and req_id:
                last_request_id = req_id

            target = str(payload.get("target") or "").strip()
            message = str(payload.get("message") or "").strip()
            nudges_map: dict[str, str] = {}
            if target and message:
                nudges_map[target] = message
            if isinstance(extra_nudges := payload.get("nudges"), dict):
                for k, v in extra_nudges.items():
                    ks, vs = str(k).strip(), str(v).strip()
                    if ks and vs:
                        nudges_map[ks] = vs

            for tgt, msg in nudges_map.items():
                lower_target = tgt.lower()
                if lower_target in ("watchdog", "watchdogs"):
                    self.request_watchdog_review(f"Layer-2 Supervisor: {msg}")
                    nudged.append("watchdog")
                    continue
                notice = f"[Layer-2 Supervisor] {msg}"
                if lower_target == "all_explorers":
                    ex_group = self.workgroups.workgroups_by_name.get(EXPLORERS_WORKGROUP_NAME)
                    if ex_group is not None:
                        for member in ex_group.members_of_role(ExplorerAgent):
                            await self.deliver_agent_notice(member, notice, steer=True)
                            nudged.append(member.get_full_name())
                    continue
                for group in self.workgroups.values():
                    for member in group.agents.values():
                        if isinstance(member, CoordinatorAgent):
                            continue
                        if tgt in (member.get_full_name(), member.agent_name):
                            await self.deliver_agent_notice(member, notice, steer=True)
                            nudged.append(member.get_full_name())

            if (
                isinstance(cancels := payload.get("cancel_queued_experiments"), dict)
                and not self.task.should_stop
            ):
                for raw_id, raw_reason in cancels.items():
                    item_id = str(raw_id).strip()
                    reason = str(raw_reason).strip()
                    if not item_id or not reason:
                        continue
                    note = f"[Layer-2 Supervisor] {reason}"
                    if hasattr(self, "experiments"):
                        ok = self.experiments.cancel_queued_experiment(item_id, note)
                    else:
                        try:
                            queued_item = self.exploration_pool.get(item_id)
                        except (FileNotFoundError, KeyError):
                            queued_item = None
                        ok = bool(
                            queued_item is not None
                            and item_id != BASELINE_ID
                            and queued_item.status == "queued_for_experiment"
                            and item_id not in self.checkpoint.interrupted_runs
                        )
                        if ok:
                            self.exploration_pool.update(
                                item_id,
                                status="retired",
                                branch_stop_reason=f"Retired from experiment queue by Supervisor: {note}",
                            )
                    if ok:
                        cancelled.append(item_id)
                    else:
                        skipped_cancels.append(item_id)

            if (
                isinstance(directions := payload.get("requested_directions"), list)
                and not self.task.should_stop
            ):
                checkpoint_dirty = False
                for raw_dir in dict.fromkeys(str(d).strip() for d in directions if str(d).strip()):
                    if hasattr(self, "exploration"):
                        self.exploration.request_direction(raw_dir)
                    else:
                        self.checkpoint.requested_directions.append(raw_dir)
                        checkpoint_dirty = True
                    queued_dirs.append(raw_dir)
                if checkpoint_dirty:
                    save_checkpoint(self.session_directory, self.checkpoint)

            raw_quotas = payload.get("role_quotas")
            raw_allocs = payload.get("role_allocations")
            raw_units = payload.get("experiment_resource_units")
            if (
                isinstance(raw_quotas, dict)
                or isinstance(raw_allocs, dict)
                or isinstance(raw_units, dict)
            ) and not self.task.should_stop:
                try:
                    parsed_allocs: dict[str, list[AgentAllocation]] | None = None
                    if isinstance(raw_allocs, dict):
                        parsed_allocs = {
                            str(role): [
                                AgentAllocation.model_validate(entry)
                                for entry in entries
                                if isinstance(entry, dict)
                            ]
                            for role, entries in raw_allocs.items()
                            if isinstance(entries, list)
                        }
                    reb = await self.apply_watchdog_rebalance(
                        reviewed_revision=self.task.current_task,
                        role_quotas=raw_quotas if isinstance(raw_quotas, dict) else None,
                        role_allocations=parsed_allocs,
                        experiment_resource_units=raw_units if isinstance(raw_units, dict) else None,
                    )
                    rebalance_summary.update(reb)
                except (ValueError, TypeError) as error:
                    errors.append(str(error))

        receipt = {
            "request_id": last_request_id,
            "nudged": nudged,
            "cancelled_queued_experiments": cancelled,
            "skipped_queued_cancellations": skipped_cancels,
            "queued_directions": queued_dirs,
            **rebalance_summary,
            "errors": errors,
        }
        with suppress(OSError):
            write_private_text(
                self.supervisor_steer_receipt_path(self.session_directory),
                json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
            )

    def apply_active_overlay_assets(self) -> None:
        """Synchronize `knowledge_base.builtin_roots`, `explorer_quota_cap`, tools, and idle prompts."""
        overlay = self.active_overlay
        if overlay is None:
            self.knowledge_base.builtin_roots = self.base_knowledge_roots
            cap = type(self).explorer_quota_cap
        else:
            self.knowledge_base.builtin_roots = overlay.knowledge_base_dirs
            raw_cap = getattr(overlay.workflow_cls, "explorer_quota_cap", None)
            cap = raw_cap if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) and raw_cap >= 1 else None
        if self.explorer_quota_cap != cap:
            self.explorer_quota_cap = cap
            if hasattr(self, "exploration"):
                self.exploration.publish_explorer_slots()
                self.exploration.wake_dispatcher()
        for member in (*self.agent_scheduler.active_agents, *self.agent_scheduler.dormant_agents):
            member.sync_extra_role_tools(self.extra_role_tools(member))
        common_prompt = self.render_role_prompt("common/system.j2")
        db_path = self.exploration_pool.database_path.resolve()
        for member in (*self.agent_scheduler.active_agents, *self.agent_scheduler.dormant_agents):
            if isinstance(member, ExplorerAgent) and member.current_exploration_item_id is not None:
                continue
            role_prompt: str | None = None
            if isinstance(member, ExplorerAgent):
                role_prompt = self.render_role_prompt(
                    "explorer/system.j2",
                    {"exploration_database": db_path, "shared_cache": self.shared_cache},
                )
            elif isinstance(member, CheckerAgent):
                role_prompt = self.render_role_prompt(
                    "checker/system.j2",
                    {"workgroup_name": member.workgroup.workgroup_name, "exploration_database": db_path},
                )
            elif isinstance(member, ExperimenterAgent):
                role_prompt = self.render_role_prompt("experimenter/system.j2")
            elif isinstance(member, WatchdogAgent):
                role_prompt = self.render_role_prompt("watchdog/system.j2")
            if role_prompt is not None:
                member.update_system_prompt(merge_prompts([common_prompt, role_prompt]))

    async def sync_live_overlay_team(self) -> None:
        """Apply updated `effective_team_roles` and wake pool schedulers after a live workflow switch."""
        current_rev = self.task.current_task
        if current_rev is None or self.syncing_overlay_team:
            return
        self.syncing_overlay_team = True
        try:
            prior_quota_event = self.agent_scheduler.quota_changed
            team = current_rev.task_submission.agent_team
            effective_roles = self.effective_team_roles(team.roles)
            async with self.agent_scheduler.role_quota_update(
                effective_roles,
                context_window_tokens=team.effective_context_window_tokens,
                auto_compact_percent=team.effective_auto_compact_percent,
            ):
                pass
            if self.agent_scheduler.quota_changed is prior_quota_event:
                prior_quota_event.set()
                self.agent_scheduler.quota_changed = asyncio.Event()
            if hasattr(self, "experiments"):
                self.experiments.request_team_update(None, current_rev)
            if self.checker_pool is not None:
                await self.checker_pool.reconcile_idle_members()
            if hasattr(self, "exploration"):
                self.exploration.publish_explorer_slots()
                self.exploration.wake_dispatcher()
        finally:
            self.syncing_overlay_team = False

    def rollback_overlay(self, failed_overlay: WorkflowOverlay, hook_name: str, error: BaseException) -> None:
        """Roll back a faulting `WorkflowOverlay` in `<1ms` to the previous stable version or `#0` root."""
        tb = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        self.rolled_back_overlays.add(failed_overlay.workflow_cls)
        if self.active_overlay is failed_overlay:
            next_overlay: WorkflowOverlay | None = None
            while self.overlay_fallback_stack:
                candidate = self.overlay_fallback_stack.pop()
                if candidate.workflow_cls not in self.rolled_back_overlays:
                    next_overlay = candidate
                    break
            self.active_overlay = next_overlay
            self.apply_active_overlay_assets()
            if (
                not self.syncing_overlay_team
                and not self.shutting_down
                and self.task.current_task is not None
            ):
                with suppress(RuntimeError):
                    loop = asyncio.get_running_loop()
                    if self.overlay_resync_task is None or self.overlay_resync_task.done():
                        self.overlay_resync_task = loop.create_task(self.sync_live_overlay_team())
        logger.warning(
            "Evolved workflow hook {} failed ({}); rolled back {} immediately: {}",
            hook_name,
            type(error).__name__,
            failed_overlay.package_dir,
            error,
        )
        self.write_workflow_switch_state(
            "rolled_back",
            workflow_dir=failed_overlay.package_dir,
            class_name=failed_overlay.workflow_cls.__name__,
            fallback_dir=self.active_overlay.package_dir if self.active_overlay is not None else None,
            error=tb,
        )

    def write_workflow_switch_state(
        self,
        status: Literal["active", "rolled_back", "rejected"],
        *,
        workflow_dir: Path,
        class_name: str = "",
        fallback_dir: Path | None = None,
        error: str | None = None,
    ) -> None:
        """Persist `<session>/runtime/active_workflow.json` for companion/outer workflow inspection."""
        if self.storage_abandoned:
            return
        payload = {
            "status": status,
            "workflow_dir": str(workflow_dir),
            "class_name": class_name,
            "host_workflow_spec": str(self.config.workflow_name),
            "fallback_dir": str(fallback_dir) if fallback_dir is not None else None,
            "error": error,
        }
        with suppress(OSError):
            write_private_text(self.active_workflow_state_path(), json.dumps(payload, indent=2) + "\n")

    def invoke_overlay_hook(
        self,
        hook_name: str,
        default_fn: Any,
        *args: object,
        overlay: WorkflowOverlay | None = None,
        propagate_value_error: bool = True,
        **kwargs: object,
    ) -> Any:
        """Invoke `hook_name` on `overlay` when overridden, rolling back in `<1ms` on unhandled errors."""
        target_overlay = self.dispatch_overlay(
            self.active_overlay if overlay is None else overlay
        )
        if target_overlay is None:
            return default_fn(*args, **kwargs)
        candidate_fn = getattr(target_overlay.workflow_cls, hook_name, None)
        root_fn = getattr(type(self), hook_name, None)
        base_fn = getattr(DefaultWorkflow, hook_name, None)
        if not callable(candidate_fn) or candidate_fn is root_fn or candidate_fn is base_fn:
            return default_fn(*args, **kwargs)
        try:
            return candidate_fn(target_overlay.delegate, *args, **kwargs)
        except ValueError as error:
            if propagate_value_error:
                raise
            self.rollback_overlay(target_overlay, hook_name, error)
        except OVERLAY_HOOK_RUNTIME_ERRORS as error:
            self.rollback_overlay(target_overlay, hook_name, error)
        return default_fn(*args, **kwargs)

    def base_effective_team_roles(
        self,
        roles: Mapping[str, Sequence[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Return baseline non-entry role allocations from `TaskSubmission.agent_team.roles`."""
        return {
            role_name: list(allocations)
            for role_name, allocations in roles.items()
            if role_name != CoordinatorAgent.role_name
        }

    def effective_team_roles(
        self,
        roles: Mapping[str, Sequence[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Return non-entry team role allocations derived from `TaskSubmission.agent_team.roles`."""
        base_roles = self.base_effective_team_roles(roles)
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is None:
            return base_roles
        raw = self.invoke_overlay_hook(
            "effective_team_roles",
            lambda r: r,
            base_roles,
            overlay=overlay,
            propagate_value_error=False,
        )
        try:
            return normalize_team_role_allocations(
                raw,
                allowed_roles=self.agent_roles,
                exploration_roles=self.exploration_roles,
            )
        except (TypeError, ValueError) as error:
            self.rollback_overlay(overlay, "effective_team_roles", error)
            return base_roles

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Return workflow-injected extra MCP tools for `agent`, delegating to `active_overlay` when set."""
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is None:
            return super().extra_role_tools(agent)
        raw = self.invoke_overlay_hook(
            "extra_role_tools",
            super().extra_role_tools,
            agent,
            overlay=overlay,
            propagate_value_error=False,
        )
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            self.rollback_overlay(
                overlay,
                "extra_role_tools",
                TypeError(f"extra_role_tools expected Sequence, got {type(raw).__name__}"),
            )
            return super().extra_role_tools(agent)
        return tuple(tool for tool in raw if callable(tool))

    def role_conversation_reset_tokens(
        self,
        role_name: str,
        *,
        continuous: bool = False,
    ) -> int | None:
        """Return conversation token rotation threshold for `role_name`."""
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is None:
            return super().role_conversation_reset_tokens(role_name, continuous=continuous)
        result = self.invoke_overlay_hook(
            "role_conversation_reset_tokens",
            super().role_conversation_reset_tokens,
            role_name,
            overlay=overlay,
            propagate_value_error=False,
            continuous=continuous,
        )
        if result is None or (isinstance(result, int) and not isinstance(result, bool) and result >= 1):
            return result
        self.rollback_overlay(
            overlay,
            "role_conversation_reset_tokens",
            ValueError(f"Invalid reset token threshold: {result!r}"),
        )
        return super().role_conversation_reset_tokens(role_name, continuous=continuous)

    def extra_subflow_workers(
        self,
        workspace_id: str,
        start_revision: TaskRevision,
    ) -> Sequence[Coroutine[Any, Any, object]]:
        """Prepare any subclass subflow state and return background coroutines supervised with exploration."""
        return ()

    def validate_direction_submission(
        self,
        submission: ExplorationSubmission,
        record_markdown: str,
    ) -> None:
        """Validate a candidate direction proposal before SQLite registration."""
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is not None:
            self.invoke_overlay_hook(
                "validate_direction_submission",
                lambda _s, _r: None,
                submission,
                record_markdown,
                overlay=overlay,
            )

    def validate_exploration_submission(
        self,
        item: ExplorationItem,
        *,
        record_markdown: str,
        experiment_spec: str | None,
        evaluation_mode: EvaluationMode | None,
    ) -> None:
        """Validate an Explorer's implementation notes and `experiment_spec` before review/dispatch."""
        overlay = self.overlay_for_node(item.exploration_id)
        if overlay is not None:
            self.invoke_overlay_hook(
                "validate_exploration_submission",
                lambda *_a, **_kw: None,
                item,
                overlay=overlay,
                record_markdown=record_markdown,
                experiment_spec=experiment_spec,
                evaluation_mode=evaluation_mode,
            )

    def validate_experiment_report(
        self,
        item: ExplorationItem,
        report: ExperimentReport,
    ) -> None:
        """Validate a parsed `ExperimentReport` before persisting measurements into `ExplorationPool`."""
        overlay = self.overlay_for_node(item.exploration_id)
        if overlay is not None:
            self.invoke_overlay_hook(
                "validate_experiment_report",
                lambda _i, _r: None,
                item,
                report,
                overlay=overlay,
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
        """Validate an Explorer's conclusion, retry/advance request, or adoption before pool update."""
        overlay = self.overlay_for_node(item.exploration_id)
        if overlay is not None:
            self.invoke_overlay_hook(
                "validate_conclusion_submission",
                lambda *_a, **_kw: None,
                item,
                overlay=overlay,
                action=action,
                analysis_summary=analysis_summary,
                adopted_conditions=adopted_conditions,
                publish=publish,
                conclusion_markdown=conclusion_markdown,
            )

    def base_watchdog_interval_seconds(
        self,
        interval_seconds: int | None,
        *,
        time_budget: float | None = None,
    ) -> float:
        """Return default Watchdog audit cadence in seconds (`<= time_budget / 3` when bounded)."""
        base_interval = float(interval_seconds if interval_seconds is not None else 3600)
        if time_budget is not None:
            return min(base_interval, max(300.0, time_budget / 3.0))
        return base_interval

    def effective_watchdog_interval_seconds(
        self,
        interval_seconds: int | None,
        *,
        time_budget: float | None = None,
    ) -> float:
        """Return effective Watchdog audit cadence in seconds (`<= time_budget / 3` when bounded)."""
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is None:
            return self.base_watchdog_interval_seconds(interval_seconds, time_budget=time_budget)
        result = self.invoke_overlay_hook(
            "effective_watchdog_interval_seconds",
            self.base_watchdog_interval_seconds,
            interval_seconds,
            overlay=overlay,
            propagate_value_error=False,
            time_budget=time_budget,
        )
        if (
            not isinstance(result, bool)
            and isinstance(result, (int, float))
            and math.isfinite(result)
            and result >= 60.0
        ):
            return float(result)
        self.rollback_overlay(
            overlay,
            "effective_watchdog_interval_seconds",
            ValueError(f"Invalid Watchdog interval: {result!r}"),
        )
        return self.base_watchdog_interval_seconds(interval_seconds, time_budget=time_budget)

    def active_prompts_dirs(self, *, exploration_id: str | None = None) -> tuple[Path, ...]:
        """Return ordered Jinja2 prompt search roots active for `exploration_id` or this workflow."""
        overlay = self.overlay_for_node(exploration_id)
        if overlay is not None:
            return overlay.prompts_dirs
        return self.prompts_dirs

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, object] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render role template `template` across active or node-pinned prompt roots with fault fallback."""
        overlay = self.overlay_for_node(exploration_id)
        base_ctx = self.extra_prompt_context()
        if overlay is not None:
            extra = self.invoke_overlay_hook(
                "extra_prompt_context",
                lambda: base_ctx,
                overlay=overlay,
                propagate_value_error=False,
            )
            if isinstance(extra, Mapping):
                base_ctx = {**base_ctx, **extra, "pace_telemetry": base_ctx["pace_telemetry"]}
        merged_context = {**base_ctx, **(context or {})}
        if overlay is not None:
            try:
                return render_prompt_from_dirs(template, overlay.prompts_dirs, merged_context)
            except TemplateError as error:
                self.rollback_overlay(overlay, f"render_role_prompt({template})", error)
        return render_prompt_from_dirs(template, self.prompts_dirs, merged_context)

    def base_prompt_context(self) -> dict[str, object]:
        """Return base workflow-scoped Jinja2 variables merged into `render_role_prompt`."""
        return {
            "overview_report_path": self.overview_report_path,
            "frontier_brief_path": self.frontier_brief_path,
            "pool_directory": self.exploration_pool.directory.resolve(),
            "shared_directory": self.shared_directory,
            "target_profile_path": self.target_profile_path,
            "runbook_path": self.runbook_path,
            "knowledge_base": self.knowledge_base,
            "reference_sessions": self.reference_sessions,
            "pace_telemetry": self.pace_telemetry(),
        }

    def extra_prompt_context(self) -> dict[str, object]:
        """Return workflow-scoped Jinja2 variables merged into every `render_role_prompt` call."""
        return self.base_prompt_context()

    def pace_telemetry(self) -> dict[str, object] | None:
        """Return O(1) factual session runtime, experiment compute, token/USD spend, and cache rate.

        Surfaced across role prompts strictly to curb process waste (raw log dumps, cold restarts,
        and unscreened hardware runs) without exposing countdowns or shallow-count scoreboards.
        """
        if self.task.current_task is None:
            return None
        self.ensure_node_usage_loaded()
        elapsed = self.task.elapsed_seconds
        usage = self.cached_usage_summary
        tot = usage.total if usage is not None else None
        has_tokens = tot is not None and tot.total_tokens > 0
        if self.cached_compute_totals[0] != self.report_dirty_seq:
            wall_secs = 0
            unit_secs = 0
            for item in self.exploration_pool.list():
                secs = item.total_experiment_seconds()
                if secs > 0:
                    wall_secs += secs
                    unit_secs += secs * max(1, item.required_units)
            self.cached_compute_totals = (self.report_dirty_seq, wall_secs, unit_secs)
        _, pool_wall, pool_unit = self.cached_compute_totals
        exp_wall = max(pool_wall, usage.experiment_seconds if usage is not None else 0)
        exp_unit = max(pool_unit, usage.experiment_unit_seconds if usage is not None else 0)
        if elapsed < 1.0 and not has_tokens and exp_wall <= 0:
            return None

        telemetry: dict[str, object] = {}
        if elapsed >= 1.0:
            telemetry["active_runtime"] = format_seconds(round(elapsed))
            telemetry["elapsed_seconds"] = round(elapsed)
        if has_tokens and tot is not None:
            telemetry["session_tokens"] = format_token_count(tot.total_tokens)
            telemetry["session_calls"] = tot.turns
            if tot.has_cost:
                telemetry["session_cost_usd"] = format_usd(
                    tot.cost_usd, partial=bool(usage and usage.unpriced_models)
                )
            if tot.cache_hit_rate is not None:
                telemetry["cache_hit_rate"] = f"{tot.cache_hit_rate * 100:.0f}%"
        if exp_wall > 0:
            telemetry["experiment_compute"] = (
                f"{format_seconds(exp_wall)} wall ({format_seconds(exp_unit)} unit-time)"
                if exp_unit > exp_wall
                else format_seconds(exp_wall)
            )
        return telemetry

    def node_spend_telemetry(self, exploration_id: str | None) -> dict[str, object] | None:
        """Return O(1) accumulated turns, tokens, USD cost, and experiment duration for `exploration_id`."""
        if not exploration_id:
            return None
        self.ensure_node_usage_loaded()
        node_u = self.by_node_usage.get(exploration_id)
        exp_secs = 0
        with suppress(FileNotFoundError):
            item = self.exploration_pool.get(exploration_id)
            exp_secs = sum(max(0, s) for s in item.prior_stage_durations) + (
                item.experiment_duration_seconds or 0
            )
        has_usage = node_u is not None and (node_u.total_tokens > 0 or node_u.cost_usd > 0.0)
        if not has_usage and exp_secs <= 0:
            return None
        spend: dict[str, object] = {"exploration_id": exploration_id}
        if has_usage and node_u is not None:
            spend["turns"] = node_u.turns
            spend["tokens"] = format_token_count(node_u.total_tokens)
            if node_u.has_cost:
                spend["cost_usd"] = format_usd(
                    node_u.cost_usd, partial=node_u.unpriced_tokens > 0
                )
        if exp_secs > 0:
            spend["experiment_compute"] = format_seconds(exp_secs)
        return spend

    # ------------------------------------------------------------------
    # Live task-revision relay, shutdown finalization, and report sync
    # ------------------------------------------------------------------

    async def relay_task_revisions(self, previous: TaskRevision) -> None:
        """Deliver subsequent task revisions to active team members without disrupting scheduling drains.

        Revision delivery policy:
            [new revision published]
                +-- scheduling/quota/budget only --> queue inbox notice for each agent's next turn
                +-> goal or requirement changed  --> steer `RUNNING` agents immediately; inbox others
            [task stopped or intake closed] --> END
        """
        # Invariant: Role quotas, Watchdog cadence, experiment units, and time/token/cost budgets
        # are applied by their owning schedulers after in-flight turns drain; steering running
        # agents for scheduling-only edits would interrupt active measurements unnecessarily.
        while (current := await self.task.wait_for_revision(after=previous)) is not None:
            if current.task_submission.goal != previous.task_submission.goal:
                self.request_report_refresh()
            self.exploration.wake_dispatcher()
            changed_requirements = not self.same_task_requirements(previous, current)
            await self.update_task_to_agents(current, steer=changed_requirements)
            previous = current

    async def update_task_to_agents(self, task_revision: TaskRevision, *, steer: bool) -> None:
        """Send a `task_revision` notice to every active agent via live `steer` or turn inbox.

        A steer that cannot reach its agent (control channel lost, or the agent retired while
        delivery yielded) falls back to the inbox so one unreachable pane never cancels the
        team's subflows.
        """
        message = (
            f"Task revision {task_revision.revision_number} is available. "
            f"Read {task_revision.revision_file_path.resolve()} for the current requirements."
        )
        for agent in tuple(self.agent_scheduler.active_agents):
            if self.task.should_stop:
                return
            if agent is self.coordinator or agent not in self.agent_scheduler.active_agents:
                continue  # Skip Coordinator (who authored the revision) and agents retired mid-loop.
            agent_message = message
            if steer and isinstance(agent, ExperimenterAgent):
                agent_message += (
                    " Do not restart a measurement already issued. If its authorization or limits "
                    "changed, stop the affected work and report the actual outcome and cleanup status."
                )
            await self.deliver_agent_notice(agent, agent_message, steer=steer)
        if steer and hasattr(self, "experiments"):
            now = monotonic()
            woke_any = False
            for entry in self.experiments.entries.values():
                if entry.phase == "running" and entry.running is not None:
                    entry.running.next_check_at = min(entry.running.next_check_at, now)
                    woke_any = True
            if woke_any:
                self.experiments.tracking_changed.set()
                self.experiments.dispatch_requested.set()

    def finalize_progress(self, *, completed: bool, task_stop: TaskStop | None) -> None:
        """Finalize exploration items on completion/task-stop, or checkpoint resumable state on pause."""
        if self.storage_abandoned or self.task.current_task is None:
            return
        if completed:
            self.exploration.clear_group_states()
            self.clear_pending_agent_inboxes()
            self.experiments.entries.clear()
            self.experiments.restored_pins.clear()
            self.experiments.restored_hints.clear()
            reclaim_retired_workspaces(
                self.exploration_pool,
                self.workspaces_directory,
                shared_cache=self.shared_cache,
            )
            self.save_checkpoint()
            self.report_outcome = "Exploration finished. No further work was scheduled."
            return
        if task_stop is None:
            # Session pause (`Ctrl+C` / `forersi stop` / Coordinator pause / quota or network pause):
            # keep in-flight items resumable on disk.
            self.save_checkpoint()
            self.report_outcome = (
                self.operator_pause_reason
                or "Workflow paused before exploration finished. Run `forersi resume` to continue."
            )
            return

        if task_stop.is_budget_limit:
            # Time/token/cost budget reached: latch `stop.json` and publish the budget outcome in
            # `report.md`, while preserving in-flight workgroups, checkouts, and experiment leases
            # on disk so raising the budget on `forersi resume` continues without losing active
            # work (and clicking `Terminate` can still finalize and reclaim branches later).
            self.save_checkpoint()
            self.report_outcome = task_stop.reason
            return

        reason = task_stop.reason
        self.experiments.stop_pending_experiments(reason)
        for item in self.exploration_pool.list():
            if item.status in ("pending_confirmation", "approved", "exploring"):
                assert item.exploration_id is not None
                status = "mature" if item.exploration_id == BASELINE_ID else "retired"
                self.exploration_pool.update(
                    item.exploration_id, status=status, branch_stop_reason=reason,
                )
        self.exploration.clear_group_states()
        self.clear_pending_agent_inboxes()
        reclaim_retired_workspaces(
            self.exploration_pool,
            self.workspaces_directory,
            shared_cache=self.shared_cache,
        )
        self.save_checkpoint()
        self.report_outcome = (
            f"{reason}\n\n{task_stop.evidence}" if task_stop.evidence else reason
        )

    def request_report_refresh(self) -> None:
        """Prune settled node workflow pins, mark `<session>/report.md` dirty, and wake report publisher."""
        if self.node_overlays:
            for eid in tuple(self.node_overlays):
                with suppress(FileNotFoundError):
                    if self.exploration_pool.get(eid).status not in ACTIVE_EXPLORATION_STATUSES:
                        self.node_overlays.pop(eid, None)
        self.report_dirty_seq += 1
        self.report_requested.set()

    async def ensure_fresh_report(self) -> Path:
        """Flush `<session>/report.md` and `explorations/frontier_brief.md` if dirty, coalescing in-flight refreshes."""
        if (
            self.task.current_task is not None
            and not self.exploration_pool.is_empty()
            and (
                self.report_requested.is_set()
                or self.report_flushed_seq < self.report_dirty_seq
                or not self.overview_report_path.is_file()
                or not self.frontier_brief_path.is_file()
            )
        ):
            needed_seq = max(1, self.report_dirty_seq)
            self.report_requested.clear()
            await self.publish_task_report(min_seq=needed_seq)
        return self.overview_report_path

    async def publish_task_reports(self) -> None:
        """Coalesce `ExplorationPool` update signals and refresh `report.md` in the background."""
        while True:
            self.report_requested.clear()
            ok = await self.publish_task_report(min_seq=max(1, self.report_dirty_seq))
            if (not ok and not self.report_requested.is_set()) or (
                self.report_flushed_seq >= self.report_dirty_seq
            ):
                await self.report_requested.wait()

    async def publish_task_report(
        self,
        *,
        outcome: str | None = None,
        min_seq: int | None = None,
    ) -> bool:
        """Render `<session>/report.md`, `explorations/frontier_brief.md`, `runtime/usage.json`, and charts.

        Called by `publish_task_reports` on pool updates, `ensure_fresh_report` before agent turns,
        and `run` for the final outcome. `min_seq` singleflight-coalesces concurrent callers so
        parallel agent turns await one in-flight render instead of re-rendering charts back-to-back.
        Returns `True` when the requested snapshot is fresh on disk, or `False` on caught I/O errors.
        """
        if self.storage_abandoned:
            return True
        revision = self.task.current_task
        assert revision is not None

        def render_snapshot() -> SessionUsageSummary:
            items = self.exploration_pool.list()
            usage = self.flush_usage(
                active_seconds=self.task.elapsed_seconds,
                items=items,
            )
            write_task_report(
                self.exploration_pool,
                revision.task_submission.goal,
                outcome=outcome,
                usage=usage,
                knowledge_base=self.knowledge_base,
            )
            return usage

        async with self.report_lock:
            if (
                outcome is None
                and min_seq is not None
                and self.report_flushed_seq >= min_seq
                and self.overview_report_path.is_file()
                and self.frontier_brief_path.is_file()
            ):
                return True
            captured_seq = max(1, self.report_dirty_seq)
            publication = asyncio.create_task(asyncio.to_thread(render_snapshot))
            # Invariant: Wait for any in-flight staged file replacement to finish before propagating cancellation.
            try:
                usage_snapshot = await asyncio.shield(publication)
            except asyncio.CancelledError:
                await asyncio.gather(publication, return_exceptions=True)
                raise
            except (OSError, sqlite3.Error, RuntimeError, ValueError, ArithmeticError):
                logger.exception("Could not refresh {}", self.overview_report_path)
                return False
            else:
                self.report_flushed_seq = max(self.report_flushed_seq, captured_seq)
                self.on_usage_updated(usage_snapshot)
                return True


@dataclass(frozen=True, slots=True)
class WorkflowOverlay:
    """Isolated candidate workflow directory hot-mounted onto a live `DefaultWorkflow` session."""

    package_dir: Path
    workflow_cls: type[DefaultWorkflow]
    delegate: DefaultWorkflow
    prompts_dirs: tuple[Path, ...]
    knowledge_base_dirs: tuple[Path, ...]


def normalize_team_role_allocations(
    raw_roles: object,
    *,
    allowed_roles: Mapping[str, type[BaseAgent]],
    exploration_roles: Sequence[type[BaseAgent]],
) -> dict[str, list[AgentAllocation]]:
    """Validate and normalize a `Mapping[str, Sequence[AgentAllocation]]` returned by `effective_team_roles`."""
    if not isinstance(raw_roles, Mapping):
        raise TypeError(
            f"effective_team_roles must return a Mapping[str, Sequence[AgentAllocation]], got {type(raw_roles).__name__}."
        )
    normalized: dict[str, list[AgentAllocation]] = {}
    for role_name, raw_allocs in raw_roles.items():
        if not isinstance(role_name, str) or role_name == CoordinatorAgent.role_name:
            continue
        if role_name not in allowed_roles:
            valid = ", ".join(sorted(k for k in allowed_roles if k != CoordinatorAgent.role_name))
            raise ValueError(
                f"Unknown role {role_name!r} in effective_team_roles (valid: {valid})."
            )
        if isinstance(raw_allocs, (str, bytes)) or not isinstance(raw_allocs, Sequence):
            raise TypeError(
                f"effective_team_roles[{role_name!r}] must be a Sequence[AgentAllocation]."
            )
        parsed_list: list[AgentAllocation] = []
        for item in raw_allocs:
            if isinstance(item, AgentAllocation):
                parsed_list.append(item)
            elif isinstance(item, Mapping):
                parsed_list.append(AgentAllocation.model_validate(dict(item)))
            else:
                raise TypeError(
                    f"Invalid allocation {item!r} in effective_team_roles[{role_name!r}]."
                )
        normalized[role_name] = parsed_list

    for req_role in exploration_roles:
        allocs = normalized.get(req_role.role_name, ())
        if not any(a.quota == "unlimited" or a.quota > 0 for a in allocs):
            raise ValueError(
                f"effective_team_roles must retain nonzero quota for {req_role.role_name!r}."
            )
    return normalized


def scale_allocation_quotas(
    allocs: Sequence[AgentAllocation],
    target_quota: int | Literal["unlimited"],
) -> list[AgentAllocation]:
    """Distribute `target_quota` proportionally across `allocs`, preserving integer sums."""
    if not allocs:
        return []
    if target_quota == "unlimited":
        return [
            allocs[0].model_copy(update={"quota": "unlimited"}),
            *allocs[1:],
        ]
    if len(allocs) == 1:
        return [allocs[0].model_copy(update={"quota": target_quota})]
    weights = [
        1 if alloc.quota == "unlimited" else max(0, int(alloc.quota))
        for alloc in allocs
    ]
    total_w = sum(weights)
    if total_w <= 0:
        weights = [1] * len(allocs)
        total_w = len(allocs)
    exact = [target_quota * w / total_w for w in weights]
    floors = [int(val) for val in exact]
    remainder = target_quota - sum(floors)
    order = sorted(
        range(len(allocs)),
        key=lambda idx: (-(exact[idx] - floors[idx]), idx),
    )
    for idx in order[:remainder]:
        floors[idx] += 1
    return [
        alloc.model_copy(update={"quota": floors[idx]})
        for idx, alloc in enumerate(allocs)
    ]
