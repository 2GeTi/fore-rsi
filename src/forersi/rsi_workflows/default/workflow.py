# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `default` RSI workflow orchestrating task intake, exploration, experiments, and oversight.

`DefaultWorkflow` binds the session's `Task` history and `ExplorationPool` store to five
collaborating roles (`Coordinator`, `Explorer`, `Checker`, `Experimenter`, `Watchdog`)
and keeps `<session>/report.md` synchronized with live and terminal pool updates.
"""

import asyncio
import json
import sqlite3
from collections.abc import Coroutine, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import Any, ClassVar, Literal

from loguru import logger

from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    format_token_count,
    format_usd,
)
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.reporting.frontier_brief import FRONTIER_BRIEF_FILENAME
from forersi.reporting.task_report import write_task_report
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import render_prompt_from_dirs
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
    DefaultWorkflowCheckpoint,
    EvaluationMode,
    ExperimenterGroupCheckpoint,
    load_checkpoint,
    save_checkpoint,
)
from .subflows.checker_pool import CHECKERS_WORKGROUP_NAME, CheckerPool
from .subflows.experiment_subflow import ExperimentSubflow
from .subflows.exploration_subflow import ExplorationSubflow
from .subflows.watchdog_subflow import run_watchdog_subflow
from .workspaces import inside_directory, reclaim_retired_workspaces, same_directory


class DefaultWorkflow(BaseWorkflow):
    """Coordinate the five-role feedback loop from Coordinator task intake through final reporting.

    Role responsibilities:
        Coordinator  --> parse user prompts / `--task` file into versioned `TaskSubmission`s
        Explorer     --> study codebase, propose directions, implement changes, conclude items
        Checker      --> study task/codebase/knowledge base, review feasibility, work, progress, & stops
        Experimenter --> lease shared test resources, run approved commands, verify cleanup & metrics
        Watchdog     --> audit records and transcripts on a timer, remind peers, publish reviews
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
        self.exploration_pool.on_update = self.request_report_refresh
        self.knowledge_base.on_update = self.request_report_refresh
        self.explorer_quota_cap: int | None = type(self).explorer_quota_cap
        self.checker_pool: CheckerPool | None = None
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
                team_roles = self.effective_team_roles(
                    existing_revision.task_submission.agent_team.roles
                )
                async with self.agent_scheduler.role_quota_update(team_roles):
                    pass

        needs_operator_update = self.resume and (
            self.task.recorded_stop is not None or self.prior_state == WorkflowState.COMPLETED
        )
        self.can_clear_task_stop = self.resume

        # Stage 1: Launch the user-facing Coordinator (paused in standby so Work progress keeps focus).
        coordinator = await self.start_entry_agent(
            CoordinatorAgent,
            workspace_id,
            focus_pane=not self.standby,
            initial_state=AgentState.PAUSED if self.standby else None,
        )
        self.coordinator = coordinator
        if self.standby:
            from forersi.agent_runtimes.saved_transcript import (
                mount_saved_member_panes,
            )

            await mount_saved_member_panes(
                self.session_directory.name,
                self.session_directory,
                workspace_id,
                paused_members=self.paused_checkpoint_members(),
                skip_members=((coordinator.workgroup.workgroup_name, coordinator.agent_name),),
            )
        else:
            self.save_checkpoint()
        if self.resume and (self.standby or not needs_operator_update):
            coordinator.add_to_inbox(self.build_resume_notice(needs_operator_update))

        operator_stop_waiter = self.subflow_tasks.create_task(self.stop_requested.wait())
        workers: list[asyncio.Task[object]] = [
            operator_stop_waiter,
            self.subflow_tasks.create_task(self.watch_resume_requests()),
            self.subflow_tasks.create_task(self.watch_stop_requests()),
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
        if self.checkpoint.watchdog is not None:
            wg_name, wd_name, _ = self.checkpoint.watchdog
            paused.add((wg_name, wd_name))
        for meta_agent_name in self.checkpoint.meta_members.values():
            paused.add(("meta", meta_agent_name))
        for checker_name in self.checkpoint.checker_pool_agents:
            paused.add((CHECKERS_WORKGROUP_NAME, checker_name))
        for exp_member in self.checkpoint.experimenter_groups:
            paused.add((exp_member.workgroup_name, exp_member.experimenter_name))
        for group in self.checkpoint.exploration_groups:
            if group.explorer_name:
                paused.add((group.workgroup_name, group.explorer_name))
        return paused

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
                "exploration_groups": [],
                "experiment_queue_hints": {},
                "interrupted_runs": {},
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
        self.workgroups.workgroup_sequence = self.checkpoint.workgroup_sequence
        self.agent_scheduler.agent_name_counters.update(self.checkpoint.agent_name_counters)
        if self.checkpoint.coordinator_name is not None:
            self.workgroups.global_workgroup.saved_agent_names[
                CoordinatorAgent.role_name
            ] = self.checkpoint.coordinator_name
        for member_name, paths in self.checkpoint.retired_records.items():
            self.workgroups.global_workgroup.retired_records[member_name] = tuple(
                Path(path) for path in paths
            )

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
        watchdog_entry = self.checkpoint.watchdog
        if (wd_group := self.workgroups.workgroups_by_name.get("watchdog")) is not None:
            wd_name = wd_group.saved_agent_names.get(WatchdogAgent.role_name)
            if wd_name is not None:
                review_num = watchdog_entry[2] if watchdog_entry is not None else 0
                if wd_group.agents:
                    review_num = max(review_num, wd_group.member(WatchdogAgent).review_number)
                watchdog_entry = ("watchdog", wd_name, review_num)

        meta_members = dict(self.checkpoint.meta_members)
        if (meta_group := self.workgroups.workgroups_by_name.get("meta")) is not None:
            meta_members.update(meta_group.saved_agent_names)
            for agent in meta_group.agents.values():
                meta_members[agent.role_name] = agent.agent_name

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

        if not self.subflows_restored:
            self.checkpoint = self.checkpoint.model_copy(
                update={
                    "workgroup_sequence": self.workgroups.workgroup_sequence,
                    "agent_name_counters": dict(self.agent_scheduler.agent_name_counters),
                    "coordinator_name": self.workgroups.global_workgroup.saved_agent_names.get(
                        CoordinatorAgent.role_name, self.checkpoint.coordinator_name
                    ),
                    "meta_members": meta_members,
                    "retired_records": retired_records,
                }
            )
            save_checkpoint(self.session_directory, self.checkpoint)
            return

        experimenter_groups = [
            ExperimenterGroupCheckpoint(
                workgroup_name=member.workgroup.workgroup_name,
                experimenter_name=member.agent_name,
            )
            for member in self.experiments.members
        ]
        seen_members = {
            (entry.workgroup_name, entry.experimenter_name) for entry in experimenter_groups
        }
        for pending in self.experiments.saved_experimenter_groups:
            key = (pending.workgroup_name, pending.experimenter_name)
            if key not in seen_members:
                seen_members.add(key)
                experimenter_groups.append(pending)

        self.checkpoint = DefaultWorkflowCheckpoint(
            workgroup_sequence=self.workgroups.workgroup_sequence,
            agent_name_counters=dict(self.agent_scheduler.agent_name_counters),
            coordinator_name=self.workgroups.global_workgroup.saved_agent_names.get(
                CoordinatorAgent.role_name, self.checkpoint.coordinator_name
            ),
            baseline_workgroup=(
                self.exploration.baseline_group.workgroup_name
                if self.exploration.baseline_group is not None
                else self.checkpoint.baseline_workgroup
            ),
            baseline_settled=self.exploration.baseline_settled,
            baseline_attempts=self.exploration.baseline_attempts,
            watchdog=watchdog_entry,
            meta_members=meta_members,
            checker_pool_agents=(
                self.checker_pool.snapshot_agent_names()
                if self.checker_pool is not None
                else []
            ),
            experimenter_groups=experimenter_groups,
            exploration_groups=self.exploration.snapshot_group_checkpoints(),
            requested_directions=list(self.exploration.requested_directions),
            experiment_queue_hints=self.experiments.snapshot_queue_hints(),
            interrupted_runs=self.experiments.snapshot_interrupted_runs(),
            retired_records=retired_records,
        )
        save_checkpoint(self.session_directory, self.checkpoint)

    async def close_workflow(self) -> None:
        """Close `Task` submission intake when `BaseWorkflow` initiates shutdown."""
        self.task.close_submissions()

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

    async def deliver_watchdog_nudges(
        self,
        watchdog: WatchdogAgent,
        report_path: Path,
        nudges: Mapping[str, str] | None,
    ) -> None:
        """Deliver Watchdog review nudges natively to active internal teammates.

        Skips delivery if the reviewed `TaskRevision` was superseded mid-audit or if a target
        names the user-facing `Coordinator`. `RUNNING` teammates receive an immediate native
        `steer` (falling back to `inbox` if settled or unreachable), and idle/sleeping
        teammates receive the notice at their next turn boundary.
        """
        if not nudges or watchdog.review_revision is not self.task.current_task:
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

    def effective_team_roles(
        self,
        roles: Mapping[str, Sequence[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Return non-entry team role allocations derived from `TaskSubmission.agent_team.roles`."""
        return {
            role_name: list(allocations)
            for role_name, allocations in roles.items()
            if role_name != CoordinatorAgent.role_name
        }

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
        """Validate a candidate direction proposal before SQLite registration.

        Subclasses and Layer-2 evolved `workflow.py` packages may override this hook and raise
        `ValueError` with an actionable message to reject malformed or invariant-violating
        proposals inside `submit_exploration_item` without consuming a `Checker` review turn.
        """
        _ = (submission, record_markdown)

    def validate_exploration_submission(
        self,
        item: ExplorationItem,
        *,
        record_markdown: str,
        experiment_spec: str | None,
        evaluation_mode: EvaluationMode | None,
    ) -> None:
        """Validate an Explorer's implementation notes and `experiment_spec` before review/dispatch.

        Subclasses and Layer-2 evolved `workflow.py` packages may override this hook and raise
        `ValueError` inside `submit_exploration_update` to enforce deterministic task invariants
        (such as mandatory zero-GPU preflight checks or resource/memory bounds) before queueing.
        """
        _ = (item, record_markdown, experiment_spec, evaluation_mode)

    def validate_experiment_report(
        self,
        item: ExplorationItem,
        report: ExperimentReport,
    ) -> None:
        """Validate a parsed `ExperimentReport` before persisting measurements into `ExplorationPool`.

        Subclasses and Layer-2 evolved `workflow.py` packages may override this hook and raise
        `ValueError` inside `submit_experiment_report` / `relay_experiment_result` when task-level
        fidelity or measurement completeness invariants are unmet.
        """
        _ = (item, report)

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
        """Validate an Explorer's conclusion, retry/advance request, or adoption before pool update.

        Subclasses and Layer-2 evolved `workflow.py` packages may override this hook and raise
        `ValueError` inside `submit_next_action` to enforce stage-promotion, retry-ceiling, or
        publication/adoption invariants deterministically.
        """
        _ = (item, action, analysis_summary, adopted_conditions, publish, conclusion_markdown)

    def effective_watchdog_interval_seconds(
        self,
        interval_seconds: int | None,
        *,
        time_budget: float | None = None,
    ) -> float:
        """Return effective Watchdog audit cadence in seconds (`<= time_budget / 3` when bounded)."""
        base_interval = float(interval_seconds if interval_seconds is not None else 3600)
        if time_budget is not None:
            return min(base_interval, max(300.0, time_budget / 3.0))
        return base_interval

    def can_fast_track_screen(
        self,
        item: ExplorationItem,
        *,
        evaluation_mode: EvaluationMode | None = None,
        had_checker_feedback: bool = False,
    ) -> bool:
        """Return True when a first-stage single-parent, single-unit `"screen"` probe passes preflight.

        Risk-tiered gating keeps `CheckerPool` mandatory on baseline `#0`, prior Checker reworks,
        stage promotions (`prior_stage_durations`), retries (`attempt` archives / `estimated_seconds`),
        multi-parent syntheses, multi-unit jobs, full or unclassified sweeps, zero-run milestones,
        and shared/parent checkouts, while fast-tracking unmeasured stage-0 `"screen"` probes.
        """
        item_id = item.exploration_id
        if not item_id or item_id == BASELINE_ID or had_checker_feedback or evaluation_mode != "screen":
            return False
        pool = self.exploration_pool
        item_dir = pool.item_directory(item_id, item.name)
        if (
            len(item.parent_exploration_ids) != 1
            or not (item.experiment_spec and item.experiment_spec.strip())
            or (item.required_units or 1) != 1
            or item.prior_stage_durations
            or item.experiment_result is not None
            or item.estimated_seconds is not None
            or not item.code_workspace_path
            or pool.archived_attempt_count(item_id, name=item.name) > 0
        ):
            return False

        checkout = Path(item.code_workspace_path)
        if checkout.is_symlink() or not checkout.is_dir():
            return False
        resolved_checkout = checkout.resolve()
        code_root = self.workspaces_directory.resolve()
        if not inside_directory(resolved_checkout, code_root) or same_directory(
            resolved_checkout, code_root
        ):
            return False
        if not any(entry.name != ".git" for entry in resolved_checkout.iterdir()):
            return False
        if pool.shares_workspace_checkout(item_id, resolved_checkout):
            return False

        record_file = item_dir / "record.md"
        return record_file.is_file() and record_file.stat().st_size > 0

    def active_prompts_dirs(self) -> tuple[Path, ...]:
        """Return ordered Jinja2 prompt search roots active for this workflow instance."""
        return self.prompts_dirs

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, object] | None = None,
    ) -> str:
        """Render role template `template` across `self.active_prompts_dirs()` with workflow context.

        Called by `Coordinator`, `Explorer`, `Checker`, `Experimenter`, and `Watchdog` so domain
        or meta-evolved workflows override only the templates and context variables that differ
        while inheriting shared role orchestration and fallback templates.
        """
        merged_context = {**self.extra_prompt_context(), **(context or {})}
        return render_prompt_from_dirs(template, self.active_prompts_dirs(), merged_context)

    def extra_prompt_context(self) -> dict[str, object]:
        """Return workflow-scoped Jinja2 variables merged into every `render_role_prompt` call."""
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
        scheduling_fields = {
            "agent_team": {"roles", "watchdog_interval_seconds"},
            "constraints": {
                "resources": {"experiment_resources"},
                "time_budget": True,
                "token_budget": True,
                "cost_budget": True,
            },
        }
        while (current := await self.task.wait_for_revision(after=previous)) is not None:
            if current.task_submission.goal != previous.task_submission.goal:
                self.request_report_refresh()
            self.exploration.wake_dispatcher()
            changed_requirements = (
                current.task_submission.model_dump(exclude=scheduling_fields)
                != previous.task_submission.model_dump(exclude=scheduling_fields)
            )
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
        """Mark `<session>/report.md` dirty and wake the background coalescing publisher."""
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
