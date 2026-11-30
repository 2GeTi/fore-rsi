# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `default` RSI workflow orchestrating task intake, exploration, experiments, and oversight.

`DefaultWorkflow` binds the session's `Task` history and `ExplorationPool` store to five
collaborating roles (`Coordinator`, `Explorer`, `Checker`, `Experimenter`, `Watchdog`)
and keeps `<session>/report.md` synchronized with live and terminal pool updates.
"""

import asyncio
from pathlib import Path
from typing import ClassVar, Literal

from fore_rsi.config import WorkflowConfig
from fore_rsi.reporting import BASELINE_ID
from fore_rsi.reporting.task_report import write_task_report
from fore_rsi.utils.terminal import run_terminal
from fore_rsi.workflow_runtimes.base_agent import AgentState, BaseAgent
from fore_rsi.workflow_runtimes.base_workflow import BaseWorkflow
from fore_rsi.workflow_runtimes.exploration_pool import ExplorationPool
from fore_rsi.workflow_runtimes.run_state import WorkflowState
from fore_rsi.workflow_runtimes.task import Task, TaskRevision, TaskStop

from .agents.checker import CheckerAgent
from .agents.coordinator import CoordinatorAgent
from .agents.experimenter import ExperimenterAgent
from .agents.explorer import ExplorerAgent
from .agents.watchdog.agent import WatchdogAgent
from .checkpoint import (
    DefaultWorkflowCheckpoint,
    ExperimenterGroupCheckpoint,
    load_checkpoint,
    save_checkpoint,
)
from .subflows.experiment_subflow import ExperimentSubflow
from .subflows.exploration_subflow import ExplorationSubflow
from .subflows.watchdog_subflow import run_watchdog_subflow


class DefaultWorkflow(BaseWorkflow):
    """Coordinate the five-role feedback loop from Coordinator task intake through final reporting.

    Role responsibilities:
        Coordinator  --> parse user prompts / `--task` file into versioned `TaskSubmission`s
        Explorer     --> study codebase, propose directions, implement changes, conclude items
        Checker      --> gate proposals, implementations, progress claims, and whole-task stops
        Experimenter --> claim test resources, run approved commands, verify cleanup & metrics
        Watchdog     --> audit records and transcripts on a timer, remind peers, publish reviews
    """

    workflow_name = "default"

    exploration_roles = (ExplorerAgent, CheckerAgent)
    agent_roles: ClassVar[dict[str, type[BaseAgent]]] = {
        role.role_name: role
        for role in (CoordinatorAgent, *exploration_roles, ExperimenterAgent, WatchdogAgent)
    }

    def __init__(self, config: WorkflowConfig, session_directory: Path) -> None:
        """Create session `Task` state, writable `ExplorationPool`, and live report trigger."""
        super().__init__(config, session_directory)
        self.task = Task(session_directory, auto_start_clock=False)
        self.exploration_pool = ExplorationPool(session_directory)
        self.checkpoint = DefaultWorkflowCheckpoint()
        self.subflows_restored = True
        self.active_gate = asyncio.Event()
        self.can_clear_task_stop = False
        self.force_search_slots = False
        self.coordinator: CoordinatorAgent | None = None
        self.report_requested = asyncio.Event()
        self.report_outcome: str | None = None
        self.exploration_pool.on_update = self.report_requested.set
        self.exploration: ExplorationSubflow
        self.experiments: ExperimentSubflow

    async def run(self, workspace_id: str) -> WorkflowState:
        """Execute `BaseWorkflow.run` and write the final `report.md` snapshot after all agents close."""
        try:
            return await super().run(workspace_id)
        finally:
            if self.report_outcome is not None:
                await self.publish_task_report(outcome=self.report_outcome)

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Supervise Coordinator task intake, standby/resume activation, and team subflows.

        Called by `BaseWorkflow.run`. Returns `WorkflowState.STOPPED` when halted by a task
        deadline or confirmed stop condition, or `None` when all branches settle normally.

        Orchestration flow:
            [resume] load `checkpoint.json` & restore saved role quotas
                --> start `CoordinatorAgent` (`PAUSED` in standby, active otherwise)
                --> [standby or stopped/completed] wait on `active_gate` (`watch_resume_requests` / MCP tools)
                --> `ensure_subflows_restored` --> start task clock & `wait_for_stop`
                --> await `TaskRevision` --> run `ExplorationSubflow`, `ExperimentSubflow`,
                    `Watchdog`, `relay_task_revisions`, and `publish_task_reports`
                --> [finally] pause clock, cancel workers, and `finalize_progress`
        """
        (self.session_directory / WorkflowConfig.RESUME_REQUEST_NAME).unlink(missing_ok=True)
        self.exploration = ExplorationSubflow(self, workspace_id)
        self.experiments = ExperimentSubflow(self, workspace_id)
        self.subflows_restored = not self.resume

        if self.resume:
            self.prepare_resumed_identities()
            if (existing_revision := self.task.current_task) is not None:
                async with self.agent_scheduler.role_quota_update(
                    existing_revision.task_submission.agent_team.roles
                ):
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
        if not self.standby:
            self.save_checkpoint()
        if self.resume:
            coordinator.add_to_inbox(self.build_resume_notice(needs_operator_update))

        workers: list[asyncio.Task[object]] = [
            self.subflow_tasks.create_task(self.watch_resume_requests()),
            self.subflow_tasks.create_task(coordinator.receive_task()),
        ]
        completed = False
        try:
            if not self.standby and not needs_operator_update:
                await self.activate_from_coordinator()
            await self.wait_until_active()
            self.ensure_subflows_restored()

            self.task.start_clock()
            task_stop_waiter = self.subflow_tasks.create_task(self.task.wait_for_stop())
            workers.append(task_stop_waiter)

            # Stage 2: Start team subflows once revision 1 (or the resumed revision) is active.
            start_revision = await self.task.wait_for_revision()
            if start_revision is not None:
                self.task.start_clock()
                workers.extend((
                    self.subflow_tasks.create_task(self.relay_task_revisions(start_revision)),
                    self.subflow_tasks.create_task(self.experiments.run()),
                    self.subflow_tasks.create_task(run_watchdog_subflow(self, workspace_id)),
                    self.subflow_tasks.create_task(self.publish_task_reports()),
                ))
                exploration = self.subflow_tasks.create_task(self.exploration.run())
                workers.append(exploration)
                await asyncio.wait((exploration, task_stop_waiter), return_when=asyncio.FIRST_COMPLETED)
                if not self.task.should_stop:
                    exploration.result()
                    completed = True
        except BaseException:
            self.shutting_down = True
            raise
        finally:
            # Stage 3: Pause active clock, close intake, cancel workers, and persist checkpoint / outcome.
            self.task.close_submissions()
            task_stop = None if completed or not self.active_gate.is_set() else self.task.stop_decision
            for worker in workers:
                if not worker.done() and not worker.cancelling():
                    worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            if self.active_gate.is_set():
                self.finalize_progress(completed=completed, task_stop=task_stop)
        return WorkflowState.STOPPED if task_stop is not None else None

    async def wait_until_active(self) -> None:
        """Block until the workflow transitions out of standby or awaiting-update mode."""
        await self.active_gate.wait()

    def ensure_subflows_restored(self) -> None:
        """Restore subflow queues and group checkpoints once before mutating resumed subflows."""
        if self.subflows_restored:
            return
        self.subflows_restored = True
        if self.resume and self.task.current_task is not None:
            self.experiments.restore_from_checkpoint(self.checkpoint)
            self.exploration.restore_from_checkpoint(self.checkpoint)
            if self.experiments.experimenter_fork_source is not None and not (
                self.experiments.team_experiments.keys() - self.experiments.awaiting_cleanup
            ):
                self.experiments.resume_team_deferred = True
            else:
                self.experiments.request_team_update(None, self.task.current_task)

    async def activate_from_coordinator(self, *, force_search_slots: bool = False) -> None:
        """Promote a standby or awaiting-update workflow into live `RUNNING` execution."""
        if force_search_slots:
            self.force_search_slots = True
        self.ensure_subflows_restored()
        if self.on_resumed is not None:
            self.on_resumed()
        if self.coordinator is not None and self.coordinator.state == AgentState.PAUSED:
            await self.coordinator.set_state(AgentState.READY)
        self.active_gate.set()
        self.save_checkpoint()

    async def watch_resume_requests(self) -> None:
        """Watch `<session>/.resume-request` from `WorkProgressApp` while awaiting activation."""
        request_file = self.session_directory / WorkflowConfig.RESUME_REQUEST_NAME
        while not self.active_gate.is_set() and not self.shutting_down:
            if request_file.is_file():
                request_file.unlink(missing_ok=True)
                can_auto_run = (
                    (self.task.current_task is not None or self.config.task is not None)
                    and self.task.recorded_stop is None
                    and self.prior_state != WorkflowState.COMPLETED
                )
                if can_auto_run:
                    await self.activate_from_coordinator()
                    return
                if self.on_resumed is not None:
                    self.on_resumed()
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
                return
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)

    def prepare_resumed_identities(self) -> None:
        """Load `checkpoint.json` and restore sequence counters, Coordinator name, and transcripts."""
        self.checkpoint = load_checkpoint(
            self.session_directory, self.default_agent_config.harness
        )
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
        if self.standby:
            mode = (
                "Session opened in standby inspection mode. Team execution is paused until "
                "the user asks to continue (call `resume_workflow` or `submit_task`)."
            )
        elif needs_operator_update:
            reason = (
                self.task.recorded_stop.reason
                if self.task.recorded_stop is not None
                else "All prior exploration branches finished."
            )
            mode = (
                f"Session resumed in interactive mode ({reason}). Wait for the user's instructions, "
                "then call `submit_task` (or `resume_workflow` / `request_exploration_direction`) to continue."
            )
        else:
            mode = "Session resumed; in-flight workgroups and experiments are continuing."
        return (
            f"[Session recovery] Prior state: {self.prior_state or 'unknown'}; {rev_text}; "
            f"accumulated active runtime: {elapsed}; pool items: {summary}. {mode}"
        )

    def save_checkpoint(self) -> None:
        """Persist `checkpoint.json` capturing current identities, fork snapshots, and active group stages."""
        if not hasattr(self, "exploration") or not hasattr(self, "experiments"):
            return
        explorer_snapshot = (
            self.exploration.explorer_fork_source.runtime_source.identifier
            if self.exploration.explorer_fork_source is not None
            else self.checkpoint.explorer_fork_snapshot
        )
        experimenter_snapshot = (
            self.experiments.experimenter_fork_source.runtime_source.identifier
            if self.experiments.experimenter_fork_source is not None
            else self.checkpoint.experimenter_fork_snapshot
        )
        watchdog_entry = self.checkpoint.watchdog
        if (wd_group := self.workgroups.workgroups_by_name.get("watchdog")) is not None:
            wd_name = wd_group.saved_agent_names.get(WatchdogAgent.role_name)
            if wd_name is not None:
                review_num = watchdog_entry[2] if watchdog_entry is not None else 0
                if wd_group.agents:
                    review_num = max(review_num, wd_group.member(WatchdogAgent).review_number)
                watchdog_entry = ("watchdog", wd_name, review_num)

        retired_records: dict[str, list[str]] = dict(self.checkpoint.retired_records)
        for group in self.workgroups.values():
            for name, paths in group.retired_records.items():
                if paths:
                    retired_records[name] = [str(path) for path in paths]

        if not self.subflows_restored:
            self.checkpoint = self.checkpoint.model_copy(
                update={
                    "workgroup_sequence": self.workgroups.workgroup_sequence,
                    "agent_name_counters": dict(self.agent_scheduler.agent_name_counters),
                    "coordinator_name": self.workgroups.global_workgroup.saved_agent_names.get(
                        CoordinatorAgent.role_name, self.checkpoint.coordinator_name
                    ),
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
            for member in self.experiments.member_resources
        ]
        seen_wg = {entry.workgroup_name for entry in experimenter_groups}
        for pending in self.experiments.saved_experimenter_groups:
            if pending.workgroup_name not in seen_wg:
                experimenter_groups.append(pending)

        self.checkpoint = DefaultWorkflowCheckpoint(
            workgroup_sequence=self.workgroups.workgroup_sequence,
            agent_name_counters=dict(self.agent_scheduler.agent_name_counters),
            coordinator_name=self.workgroups.global_workgroup.saved_agent_names.get(
                CoordinatorAgent.role_name, self.checkpoint.coordinator_name
            ),
            explorer_fork_snapshot=explorer_snapshot,
            experimenter_fork_snapshot=experimenter_snapshot,
            baseline_workgroup=(
                self.exploration.baseline_group.workgroup_name
                if self.exploration.baseline_group is not None
                else self.checkpoint.baseline_workgroup
            ),
            baseline_settled=self.exploration.baseline_settled,
            baseline_attempts=self.exploration.baseline_attempts,
            watchdog=watchdog_entry,
            experimenter_groups=experimenter_groups,
            exploration_groups=self.exploration.snapshot_group_checkpoints(),
            requested_directions=list(self.exploration.requested_directions),
            previous_quota=self.exploration.previous_quota,
            new_slot_searches=self.exploration.new_slot_searches,
            replacement_searches=self.exploration.replacement_searches,
            interrupted_experiments=sorted(self.experiments.interrupted_experiments),
            retired_records=retired_records,
        )
        save_checkpoint(self.session_directory, self.checkpoint)

    async def close_workflow(self) -> None:
        """Close `Task` submission intake when `BaseWorkflow` initiates shutdown."""
        self.task.close_submissions()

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
        # Invariant: Role quotas, Watchdog cadence, experiment units, and time budgets are applied
        # by their owning schedulers after in-flight turns drain; steering running agents for
        # scheduling-only edits would interrupt active measurements unnecessarily.
        scheduling_fields = {
            "agent_team": {"roles", "watchdog_interval_seconds"},
            "constraints": {"resources": {"experiment_resources"}, "time_budget": True},
        }
        while (current := await self.task.wait_for_revision(after=previous)) is not None:
            if current.task_submission.goal != previous.task_submission.goal:
                self.report_requested.set()
            changed_requirements = (
                current.task_submission.model_dump(exclude=scheduling_fields)
                != previous.task_submission.model_dump(exclude=scheduling_fields)
            )
            await self.update_task_to_agents(current, steer=changed_requirements)
            previous = current

    async def update_task_to_agents(self, task_revision: TaskRevision, *, steer: bool) -> None:
        """Send a `task_revision` notice to every active agent via live `steer` or turn inbox.

        Retained fork seeds are excluded from `agent_scheduler.active_agents` so their
        shared baseline histories remain untouched.
        """
        message = (
            f"Task revision {task_revision.revision_number} is available. "
            f"Read {task_revision.revision_file_path.resolve()} for the current requirements."
        )
        for agent in tuple(self.agent_scheduler.active_agents):
            if self.task.should_stop:
                return
            if agent not in self.agent_scheduler.active_agents:
                continue  # Agent retired while an earlier `send_message` yielded.
            if steer and agent.state == AgentState.RUNNING:
                update = message
                if isinstance(agent, ExperimenterAgent):
                    update += (
                        " Do not restart a measurement already issued. If its authorization or limits "
                        "changed, stop the affected work and report the actual outcome and cleanup status."
                    )
                await agent.send_message(update, mode="steer")
            elif agent.state not in (AgentState.RETIRED, AgentState.FAILED):
                agent.add_to_inbox(message)

    def finalize_progress(self, *, completed: bool, task_stop: TaskStop | None) -> None:
        """Finalize exploration items on completion/task-stop, or checkpoint resumable state on pause."""
        if self.task.current_task is None:
            return
        if completed:
            self.exploration.group_states.clear()
            self.save_checkpoint()
            self.report_outcome = "Exploration finished. No further work was scheduled."
            return
        if task_stop is None:
            # Session pause (`Ctrl+C` / `fore-rsi stop`): keep in-flight items resumable on disk.
            self.save_checkpoint()
            self.report_outcome = (
                "Workflow paused before exploration finished. Run `fore-rsi resume` to continue."
            )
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
        self.exploration.group_states.clear()
        self.save_checkpoint()
        self.report_outcome = (
            f"{reason}\n\n{task_stop.evidence}" if task_stop.evidence else reason
        )

    async def publish_task_reports(self) -> None:
        """Coalesce `ExplorationPool` update signals and refresh `report.md` serially in the background."""
        while True:
            self.report_requested.clear()
            await self.publish_task_report()
            await self.report_requested.wait()

    async def publish_task_report(self, *, outcome: str | None = None) -> None:
        """Render `<session>/report.md` and progress charts on a worker thread, shielded from mid-write cancel."""
        revision = self.task.current_task
        assert revision is not None
        publication = asyncio.create_task(
            asyncio.to_thread(
                write_task_report,
                self.exploration_pool,
                revision.task_submission.goal,
                outcome=outcome,
            )
        )
        # Invariant: Wait for any in-flight staged file replacement to finish before propagating cancellation.
        try:
            await asyncio.shield(publication)
        except asyncio.CancelledError:
            await publication
            raise
