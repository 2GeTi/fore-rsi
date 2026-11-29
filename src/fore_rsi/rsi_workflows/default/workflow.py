# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Default workflow entry point and general-purpose collaboration stages."""

import asyncio
from dataclasses import replace
from pathlib import Path
from typing import ClassVar, Literal

from fore_rsi.config import WorkflowConfig
from fore_rsi.reporting.task_report import write_task_report
from fore_rsi.workflow_runtimes.base_agent import AgentState, BaseAgent
from fore_rsi.workflow_runtimes.base_workflow import BaseWorkflow
from fore_rsi.workflow_runtimes.run_state import WorkflowState
from fore_rsi.workflow_runtimes.task import TaskRevision, TaskStop

from .agents.checker import CheckerAgent
from .agents.coordinator import CoordinatorAgent
from .agents.experimenter import ExperimenterAgent
from .agents.explorer import ExplorerAgent
from .agents.watchdog.agent import WatchdogAgent
from .subflows.experiment_subflow import ExperimentSubflow
from .subflows.exploration_subflow import ExplorationSubflow
from .subflows.watchdog_subflow import run_watchdog_subflow


class DefaultWorkflow(BaseWorkflow):
    """Run a general-purpose team workflow for tasks such as inference optimization."""

    workflow_name = "default"

    exploration_roles = (ExplorerAgent, CheckerAgent)
    agent_roles: ClassVar[dict[str, type[BaseAgent]]] = {
        role.role_name: role for role in (CoordinatorAgent, *exploration_roles, ExperimenterAgent, WatchdogAgent)
    }

    def __init__(self, config: WorkflowConfig, session_directory: Path) -> None:
        """Connect exploration updates to the session report before starting the team."""
        super().__init__(config, session_directory)
        self.report_requested = asyncio.Event()
        self.report_outcome: str | None = None
        self.exploration_pool.on_update = self.report_requested.set
        self.exploration: ExplorationSubflow
        self.experiments: ExperimentSubflow

    async def run(self, workspace_id: str) -> WorkflowState:
        """Publish the final snapshot after resident agents and their reporting tools have closed."""
        try:
            return await super().run(workspace_id)
        finally:
            if self.report_outcome is not None:
                await self.publish_task_report(outcome=self.report_outcome)

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Supervise task intake and the team until exploration finishes or a task-wide stop takes effect.

        START --> create Coordinator --> wait for its first task submission

        [first task accepted] --> start concurrent subflows
            +-- exploration --> review directions and candidates --> submit approved experiments
            +-- experiments --> publish report on the item --> original group resumes analysis
            +-- task updates --> notify members of the latest revision
            +-- pool updates --> refresh the task report and its figures
            +-- watchdog --> review progress when enabled

        [exploration finished or task stopped] --> settle subflows --> publish final report --> END
        """
        self.exploration = ExplorationSubflow(self, workspace_id)
        self.experiments = ExperimentSubflow(self, workspace_id)
        coordinator = await self.agent_scheduler.create_agent(
            agent_class=CoordinatorAgent,
            workgroup=self.workgroups.global_workgroup,
            agent_config=replace(
                self.default_agent_config,
                model=self.config.entry_model,
                effort=self.config.entry_effort,
            ),
            workflow=self,
            workspace_id=workspace_id,
            is_entry_agent=True,
        )
        task_stop_waiter = self.subflow_tasks.create_task(self.task.wait_for_stop())
        first_submission = self.subflow_tasks.create_task(coordinator.receive_task())
        workers = [first_submission, task_stop_waiter]
        completed = False
        try:
            # The deadline starts at publication, even if the Coordinator's native turn is still settling.
            await asyncio.wait((first_submission, task_stop_waiter), return_when=asyncio.FIRST_COMPLETED)
            start_revision = None if self.task.should_stop else first_submission.result()
            if start_revision is not None:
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
                    exploration.result()  # Includes the experiments requested by the exploration groups.
                    completed = True
        finally:
            self.task.close_submissions()
            task_stop = None if completed else self.task.stop_decision
            for worker in workers:
                if not worker.done() and not worker.cancelling():
                    worker.cancel()
            # Measurement cancellation can still add evidence or report unconfirmed cleanup.
            await asyncio.gather(*workers, return_exceptions=True)
            self.finalize_progress(completed=completed, task_stop=task_stop)
        return WorkflowState.STOPPED if task_stop is not None else None

    async def relay_task_revisions(self, previous: TaskRevision) -> None:
        """Relay the latest revision without interrupting a turn for a scheduling-only change.

        [new revision] --> scheduling only --> queue a notice for the next turn
                       +-> changed requirements --> steer running members; notify others
        [task stopped or intake closed] --> END
        """
        while (current := await self.task.wait_for_revision(after=previous)) is not None:
            if current.task_submission.goal != previous.task_submission.goal:
                self.report_requested.set()
            # The experiment team applies new model slots and measurement resources after its runs drain.
            # Steering those native turns here would interrupt the work it is waiting to finish.
            scheduling = {
                "agent_team": {"roles", "watchdog_interval_seconds"},
                "constraints": {"resources": {"experiment_resources"}, "time_budget": True},
            }
            changed_requirements = (current.task_submission.model_dump(exclude=scheduling)
                                    != previous.task_submission.model_dump(exclude=scheduling))
            await self.update_task_to_agents(current, steer=changed_requirements)
            previous = current

    async def update_task_to_agents(self, task_revision: TaskRevision, *, steer: bool) -> None:
        """Deliver requirements to live members; quota-only updates wait for their next prompt."""
        message = (
            f"Task revision {task_revision.revision_number} is available. "
            f"Read {task_revision.revision_file_path.resolve()} for the current requirements."
        )
        # Retained seeds still own their panes but do not take work or task revisions.
        for agent in tuple(self.agent_scheduler.active_agents):
            if self.task.should_stop:
                return
            if agent not in self.agent_scheduler.active_agents:
                continue  # An earlier delivery may have yielded while this member left its slot.
            if steer and agent.state == AgentState.RUNNING:
                update = message
                if isinstance(agent, ExperimenterAgent):
                    update += (" Do not restart a measurement already issued. If its authorization or limits "
                               "changed, stop the affected work and report the actual outcome and cleanup status.")
                await agent.send_message(update, mode="steer")
            elif agent.state not in (AgentState.RETIRED, AgentState.FAILED):
                agent.add_to_inbox(message)

    def finalize_progress(self, *, completed: bool, task_stop: TaskStop | None) -> None:
        """After workers settle, close unfinished items and record the outcome for the final report."""
        if self.task.current_task is None:
            return
        if completed:
            self.report_outcome = "Exploration finished. No further work was scheduled."
            return

        reason = task_stop.reason if task_stop else "Workflow interrupted before exploration finished."
        self.experiments.stop_pending_experiments(reason)
        for item in self.exploration_pool.list():
            if item.status in ("pending_confirmation", "approved", "exploring"):
                assert item.exploration_id is not None
                self.exploration_pool.update(item.exploration_id, status="retired", branch_stop_reason=reason)
        self.report_outcome = f"{reason}\n\n{task_stop.evidence}" if task_stop and task_stop.evidence else reason

    async def publish_task_reports(self) -> None:
        """Refresh the live report serially as the exploration graph changes."""
        while True:
            # Clear before reading: changes during rendering request another pass, not a competing writer.
            self.report_requested.clear()
            await self.publish_task_report()
            await self.report_requested.wait()

    async def publish_task_report(self, *, outcome: str | None = None) -> None:
        """Write one reader-facing snapshot without holding up experiment or MCP turns."""
        revision = self.task.current_task
        assert revision is not None  # Reporting starts with the first accepted task.
        publication = asyncio.create_task(asyncio.to_thread(
            write_task_report, self.exploration_pool, revision.task_submission.goal, outcome=outcome,
        ))
        try:
            await asyncio.shield(publication)
        except asyncio.CancelledError:
            # A render thread cannot be cancelled. Finish its file writes before releasing session storage.
            await publication
            raise
