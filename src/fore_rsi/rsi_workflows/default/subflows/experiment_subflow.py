# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Coordinate the Experimenter team, resource unit claims, and measurement execution.

When the task enables `Experimenter` allocations, `ExperimentSubflow` starts the first
resident `Experimenter` to study deployment and evaluation workflows, captures a
`ForkSnapshot` for additional teammates up to the configured quota, coordinates exclusive
claims over `experiment_resources.units`, and dispatches approved experiments (prioritizing
baseline `#0` at the head of the queue). When `Experimenter` is omitted, items wait in
`external_experiments` for operator reports relayed via the Coordinator.
"""

import asyncio
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from fore_rsi.agent_runtimes import get_agent_runtime_class
from fore_rsi.agent_runtimes.base_runtime import RuntimeForkSource
from fore_rsi.reporting import BASELINE_ID
from fore_rsi.workflow_runtimes.base_agent import AgentState, ForkSnapshot
from fore_rsi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    ExperimentReport,
    ExperimentReportSubmission,
)
from fore_rsi.workflow_runtimes.exploration_pool import read_submission
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from ..agents.experimenter import ExperimenterAgent
from ..checkpoint import DefaultWorkflowCheckpoint, ExperimenterGroupCheckpoint

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.task import TaskRevision, TaskSubmission

    from ..workflow import DefaultWorkflow


class ExperimentSubflow:
    """Own resident Experimenters, exclusive resource unit assignments, and experiment report delivery.

    Subflow lifecycle:
        [first task / quota or resource revision]
            --> drain active measurements & replies --> `prepare_experiment_team`
                --> first Experimenter `study_framework` & `snapshot_fork_source` --> `resize_team` --> `coordinate_resources`
        [idle Experimenter with claimed units]
            --> `measure_exploration_item` (`#0` first, then FIFO) --> `finish_measurement`
                +-- `resources_released` True  --> resolve Explorer's Future & free Experimenter
                +-- `resources_released` False --> hold assignment (`cleanup_pending`) until `confirm_cleanup`
    """

    def __init__(self, workflow: "DefaultWorkflow", workspace_id: str) -> None:
        """Initialize resource tracking tables and FIFO queues; team startup waits for revision 1."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.exploration_pool = workflow.exploration_pool
        self.dispatch_requested = asyncio.Event()
        self.pending_team_revision: TaskRevision | None = None
        self.coordination_blocker: str | None = None
        self.last_offered_experiment_id: str | None = None
        self.experimenter_fork_source: ForkSnapshot | None = None
        self.starting_group: asyncio.Task[Workgroup] | None = None
        self.resource_units: dict[str, str] = {}
        # `None` before initial selection; `()` represents an explicit standby choice holding no units.
        self.member_resources: dict[ExperimenterAgent, tuple[str, ...] | None] = {}
        self.initial_selection: TaskRevision | None = None
        self.replying_members: set[ExperimenterAgent] = set()

        # Each queued item maps to the Future awaited by its originating `ExplorationSubflow` workgroup.
        self.team_experiments: dict[str, asyncio.Future[str]] = {}
        self.external_experiments: dict[str, asyncio.Future[str]] = {}
        self.assigned_experiments: dict[str, ExperimenterAgent] = {}
        self.awaiting_cleanup: set[str] = set()
        self.interrupted_experiments: set[str] = set()
        self.saved_experimenter_groups: deque[ExperimenterGroupCheckpoint] = deque()
        self.resume_team_deferred = False

    async def run(self) -> None:
        """Coordinate team sizing, resource selection, and FIFO dispatch until the workflow stops.

        Called by `DefaultWorkflow.run_workflow`.

        Dispatch loop:
            resolve_queue_blocker (re-offer standby queue or surface unclaimed blocker)
                --> [if `pending_team_revision` and drained] --> launch `prepare_experiment_team`
                --> [if `can_start_measurements` or draining] --> `dispatch_to_idle_experimenters`
                --> publish waiting-queue blocker to `ExplorationPool` --> await `dispatch_requested`
        """
        preparation: asyncio.Task[None] | None = None
        try:
            async with asyncio.TaskGroup() as tasks:
                while not self.workflow.task.should_stop:
                    self.dispatch_requested.clear()
                    if self.resume_team_deferred and (
                        self.team_experiments.keys() - self.awaiting_cleanup
                    ):
                        self.resume_team_deferred = False
                        if self.pending_team_revision is None:
                            self.pending_team_revision = self.workflow.task.current_task
                    blocker = self.resolve_queue_blocker()

                    revision = self.pending_team_revision
                    can_prepare_team = (
                        revision is not None
                        and (preparation is None or preparation.done())
                        and not self.assigned_experiments
                        and not self.replying_members
                    )
                    if can_prepare_team:
                        assert revision is not None
                        preparation = tasks.create_task(self.prepare_experiment_team(revision))
                        preparation.add_done_callback(lambda _: self.dispatch_requested.set())

                    # Invariant: Even while new measurement claims are paused for a team resize,
                    # idle Experimenters may still answer peer messages needed by draining runs.
                    if self.can_start_measurements or self.assigned_experiments:
                        self.dispatch_to_idle_experimenters(tasks)

                    waiting_items = (
                        self.team_experiments.keys()
                        - self.assigned_experiments.keys()
                        - self.awaiting_cleanup
                    )
                    self.exploration_pool.set_experiment_blocker(blocker, waiting_items)
                    await self.dispatch_requested.wait()
        finally:
            self.exploration_pool.set_experiment_blocker(None, set())

    # ------------------------------------------------------------------
    # Team sizing and exclusive resource unit allocation
    # ------------------------------------------------------------------

    async def prepare_experiment_team(self, revision: "TaskRevision") -> None:
        """Size the Experimenter pool for `revision` and run sequential resource coordination.

        Team preparation flow:
            derive `resource_units` & `team_size`
                --> [first startup] start first Experimenter --> `study_framework` --> `snapshot_fork_source`
                --> `resize_team` (retire surplus, fork additions from `experimenter_fork_source`)
                --> `coordinate_resources` (sequential `choose_resources` turns)
                --> clear `pending_team_revision` & notify global inbox on coordination blocker
        """
        if self.workflow.task.should_stop:
            return
        self.coordination_blocker = None
        self.resource_units = revision.task_submission.constraints.resources.experiment_resources.units or {
            "shared": "Use the task's undivided measurement budget exclusively within its stated limits."
        }
        enabled = revision.task_submission.agent_team.roles.get(ExperimenterAgent.role_name)
        quota = (
            self.workflow.agent_scheduler.max_concurrent_workgroups((ExperimenterAgent,))
            if enabled
            else 0
        )
        team_size = len(self.resource_units) if quota == "unlimited" else quota
        if team_size and self.experimenter_fork_source is None:
            first = await self.start_experimenter(fork_source=None)
            if first is None:
                return
            try:
                if self.workflow.task.should_stop:
                    await first.workgroup.close_members()
                    return
                await first.study_framework(self.workflow.task.current_revision_file)
                if self.workflow.task.should_stop:
                    await first.workgroup.close_members()
                    return
                self.experimenter_fork_source = await first.snapshot_fork_source()
            except BaseException:
                await first.workgroup.close_members()
                raise
            self.member_resources[first] = None
            self.workflow.save_checkpoint()
            self.initial_selection = revision
        elif team_size and not self.member_resources:
            self.initial_selection = revision

        await self.resize_team(revision, team_size)
        if self.workflow.task.should_stop or self.pending_team_revision is not revision:
            return
        blocker = await self.coordinate_resources(revision)
        self.initial_selection = None
        if self.pending_team_revision is revision:
            self.pending_team_revision = None
            self.coordination_blocker = blocker
            if blocker:
                notice = f"Experiments remain queued: {blocker} Resubmit the task to retry resource coordination."
                logger.warning("{}", notice)
                for member in self.workflow.workgroups.global_workgroup.agents.values():
                    member.add_to_inbox(notice)
            elif any(member.state == AgentState.FAILED for member in self.member_resources):
                self.pending_team_revision = self.workflow.task.current_task
                self.dispatch_requested.set()

    async def resize_team(self, revision: "TaskRevision", team_size: int) -> None:
        """Retire surplus/ineligible Experimenters and fork new members from `experimenter_fork_source`."""
        while self.pending_team_revision is revision:
            groups = [member.workgroup for member in self.member_resources]
            retiring = self.workflow.agent_scheduler.select_workgroup_to_retire(groups, capacity=team_size)
            if retiring is None:
                break
            member = retiring.member(ExperimenterAgent)
            await retiring.close_members()
            del self.member_resources[member]
            self.workflow.save_checkpoint()

        while (
            len(self.member_resources) < team_size
            and self.pending_team_revision is revision
            and not self.workflow.task.should_stop
        ):
            member = await self.start_experimenter(fork_source=self.experimenter_fork_source)
            if member is None:
                return
            self.member_resources[member] = None
            self.workflow.save_checkpoint()

    async def coordinate_resources(self, revision: "TaskRevision") -> str | None:
        """Prompt each resident Experimenter in order to claim free units from `self.resource_units`.

        During `initial_selection`, each settled member wakes `dispatch_requested` immediately so
        early Experimenters can begin measuring queued items while later teammates finish selecting.
        """
        offered_item = self.last_offered_experiment_id = next(iter(self.team_experiments), None)
        last_blocker: str | None = None
        for member in self.member_resources:
            self.member_resources[member] = None
        for member in self.member_resources:
            queued_record = None
            if (
                offered_item is not None
                and offered_item in self.team_experiments
                and offered_item not in self.assigned_experiments
            ):
                queued_record = self.exploration_pool.exploration_record_path(offered_item)
            blocker = await member.choose_resources(revision, queued_record=queued_record)
            if self.workflow.task.should_stop or self.pending_team_revision is not revision:
                return None
            if blocker:
                formatted = f"{member.get_full_name()}: {blocker}"
                if self.initial_selection is not revision:
                    return formatted
                # Startup selection failure on one member leaves earlier members free to run work.
                last_blocker = formatted
                self.member_resources[member] = None
                logger.warning(
                    "{} could not select measurement resources: {}",
                    member.get_full_name(),
                    blocker,
                )
            self.dispatch_requested.set()
        if not any(self.member_resources.values()) and last_blocker is not None:
            return last_blocker
        return None

    def set_member_resources(
        self, member: ExperimenterAgent, resource_ids: list[str], reason: str,
    ) -> dict[str, object]:
        """Validate and atomically update `member`'s held resource units (`set_experiment_resources` MCP tool).

        Enforces exclusive unit ownership across `self.member_resources` without yielding
        between conflict checks and assignment, then notifies peer Experimenters via inbox.
        """
        # Stage 1: Verify task liveness and that `member` is in an authorized selection, reply, or measurement turn.
        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        if member not in self.member_resources or member.state in (AgentState.RETIRED, AgentState.FAILED):
            raise ValueError("Only resident Experimenters may claim measurement resources.")
        if member.choosing_for is not None:
            member.require_tool_submission("set_experiment_resources")
            if self.pending_team_revision is not member.choosing_for:
                raise ValueError("The team allocation changed. Wait for the revised selection turn.")
        else:
            if not self.can_start_measurements:
                raise ValueError("Resource changes are paused until the team finishes reallocating.")
            if member not in self.replying_members:
                member.require_tool_submission("submit_experiment_report")
                assert member.step_tool_calls is not None
                if member not in self.assigned_experiments.values() or member.step_tool_calls.attempt_number != 1:
                    raise ValueError("Change resources during measurement or an assigned coordination turn.")

        # Stage 2: Verify every requested unit exists in `resource_units` and is not held by another member.
        requested = tuple(dict.fromkeys(resource_ids))
        for unit in requested:
            if unit not in self.resource_units:
                raise ValueError(f"Unknown resource {unit!r}. Choose from {', '.join(self.resource_units)}.")
            for owner, held in self.member_resources.items():
                if owner is not member and held and unit in held:
                    raise ValueError(f"{unit} belongs to {owner.get_full_name()}. Coordinate its release first.")

        # Stage 3: Commit the allocation, notify teammates, log active item notes, and wake dispatch.
        self.member_resources[member] = requested
        held_summary = ", ".join(requested) or "no units (standby)"
        notice = f"{member.get_full_name()} now holds {held_summary}. {reason}"
        for teammate in self.member_resources:
            if teammate is not member:
                teammate.add_to_inbox(notice)
        for item_id, owner in self.assigned_experiments.items():
            if owner is member:
                self.exploration_pool.append_record(item_id, notice)
        self.dispatch_requested.set()
        return {"your_resources": list(requested), "team_allocations": self.resource_assignments()}

    def request_team_update(
        self, previous: "TaskRevision | None", revision: "TaskRevision",
    ) -> None:
        """Schedule team resizing and resource coordination when `submit_task` changes quotas or units.

        Also re-runs coordination on an identical task replay when a coordination blocker,
        all-standby queue, or unsettled member selection is waiting for retry.
        """
        submission = revision.task_submission
        retry_allocation = (
            self.coordination_blocker is not None
            or self.standby_queue_head is not None
            or (self.pending_team_revision is None and None in self.member_resources.values())
        )
        if previous is not None and not retry_allocation:
            previous_submission = previous.task_submission
            role = ExperimenterAgent.role_name
            same_roles = submission.agent_team.roles.get(role) == previous_submission.agent_team.roles.get(role)
            same_resources = (
                submission.constraints.resources.experiment_resources
                == previous_submission.constraints.resources.experiment_resources
            )
            if same_roles and same_resources:
                return
        self.resume_team_deferred = False
        self.pending_team_revision = revision
        self.coordination_blocker = None
        if self.starting_group is not None:
            self.starting_group.cancel()
            self.starting_group = None
        self.dispatch_requested.set()

    def validate_execution_mode(self, submission: "TaskSubmission") -> None:
        """Reject removing `Experimenter` from `agent_team.roles` while `team_experiments` is non-empty.

        Called by `submit_task` before committing a new task revision.
        """
        team_measures = submission.agent_team.roles.get(ExperimenterAgent.role_name)
        if not team_measures and self.team_experiments:
            raise ValueError(
                "Finish the team measurements before switching to external execution. "
                "Set the Experimenter quota to zero to pause new starts."
            )

    # ------------------------------------------------------------------
    # Experiment queueing, execution, and report / cleanup completion
    # ------------------------------------------------------------------

    def queue_exploration_item_for_experiment(
        self, exploration_item_id: str,
    ) -> asyncio.Future[str] | None:
        """Enqueue an approved exploration item for measurement and return its completion `Future`.

        Called by `ExplorationSubflow.implement_and_review_item`.

        Routing flow:
            `Experimenter` role present --> `team_experiments` FIFO queue --> wake Experimenter dispatch
            `Experimenter` role omitted --> `external_experiments` map   --> record `experiment_report.json` path
        """
        if self.workflow.task.should_stop:
            return None
        exploration_item = self.exploration_pool.get(exploration_item_id)
        if exploration_item.experiment_result is not None:
            raise ValueError(
                f"Exploration item {exploration_item_id} already has a report. Submit a child item for new work."
            )
        if (
            exploration_item.status != "exploring"
            or not exploration_item.code_workspace_path
            or not exploration_item.experiment_commands
        ):
            raise ValueError(f"Exploration item {exploration_item_id} has no runnable experiment.")

        revision = self.workflow.task.current_task
        assert revision is not None
        team_measures = bool(revision.task_submission.agent_team.roles.get(ExperimenterAgent.role_name))
        owner = "Experimenter queue" if team_measures else "External operator"
        commands = "\n".join(exploration_item.experiment_commands)
        record = (
            f"\n## Experiment\n\nAssigned to: {owner}\n\n"
            f"Working directory: `{exploration_item.code_workspace_path}`\n\n```sh\n{commands}\n```\n"
        )
        if not team_measures:
            path = self.exploration_pool.item_file(
                exploration_item_id, EXPERIMENT_REPORT_FILENAME, name=exploration_item.name,
            )
            record += f"\nExternal report file: `{path}`\n"
        self.exploration_pool.update(
            exploration_item_id, status="queued_for_experiment", record_entry=record,
        )
        completion = asyncio.get_running_loop().create_future()
        if team_measures:
            # Prioritize baseline `#0` (and its command-fix retries) ahead of queued candidates.
            if exploration_item_id == BASELINE_ID:
                self.team_experiments = {
                    exploration_item_id: completion,
                    **self.team_experiments,
                }
            else:
                self.team_experiments[exploration_item_id] = completion
        else:
            self.external_experiments[exploration_item_id] = completion
        self.dispatch_requested.set()
        return completion

    def dispatch_to_idle_experimenters(self, tasks: asyncio.TaskGroup) -> None:
        """Dispatch unread peer reply requests first, then FIFO measurements to idle Experimenters."""
        busy = set(self.assigned_experiments.values()) | self.replying_members
        waiting = iter(
            item_id
            for item_id in self.team_experiments
            if item_id not in self.assigned_experiments and item_id not in self.awaiting_cleanup
        )
        for member, resources in self.member_resources.items():
            if self.workflow.task.should_stop:
                return
            if (
                member in busy
                or member.choosing_for is not None
                or resources is None
                or member.state == AgentState.FAILED
            ):
                continue
            if member.has_reply_request:
                self.replying_members.add(member)
                tasks.create_task(self.handle_team_question(member))
            elif (
                self.can_start_measurements
                and resources
                and (exploration_item_id := next(waiting, None)) is not None
            ):
                self.assigned_experiments[exploration_item_id] = member
                tasks.create_task(self.measure_exploration_item(member, exploration_item_id))

    async def measure_exploration_item(
        self, member: ExperimenterAgent, exploration_item_id: str,
    ) -> None:
        """Execute `exploration_item_id` on `member` and record its report and cleanup status.

        Measurement lifecycle:
            record resource grant & `status="experimenting"` --> `member.run_experiment`
                --> `finish_measurement` (in `finally` with unsettled fallback on cancel/error)
                --> schedule team repair if `member` entered `FAILED` --> wake dispatch
        """
        if not self.can_start_measurements:
            del self.assigned_experiments[exploration_item_id]
            self.dispatch_requested.set()
            return
        resources = self.member_resources[member]
        assert resources
        grant = f"{member.get_full_name()} holds {', '.join(resources)} for item {exploration_item_id}."
        self.exploration_pool.append_record(exploration_item_id, f"\n{grant}\n")
        self.exploration_pool.update(exploration_item_id, status="experimenting")
        report: ExperimentReport | None = None
        try:
            report = await member.run_experiment(exploration_item_id, grant)
        finally:
            if report is None and self.workflow.shutting_down and not self.workflow.task.should_stop:
                # Fast session shutdown: leave the item resumable so an Experimenter inspects and resumes on restart.
                self.interrupted_experiments.add(exploration_item_id)
                self.assigned_experiments.pop(exploration_item_id, None)
                self.exploration_pool.append_record(
                    exploration_item_id,
                    "\nSession stopped while measurement was in progress; Experimenter will inspect and resume on restart.\n",
                )
                self.workflow.save_checkpoint()
            else:
                self.interrupted_experiments.discard(exploration_item_id)
                self.finish_measurement(
                    exploration_item_id,
                    report or member.unsettled_report("Measurement interrupted."),
                )
                self.workflow.save_checkpoint()
                if member.state == AgentState.FAILED and self.pending_team_revision is None:
                    self.pending_team_revision = self.workflow.task.current_task
                self.dispatch_requested.set()

    async def handle_team_question(self, member: ExperimenterAgent) -> None:
        """Run a non-measurement turn so idle `member` can answer peer messages or release units."""
        try:
            if (
                not self.workflow.task.should_stop
                and member.has_reply_request
                and (self.can_start_measurements or self.assigned_experiments)
            ):
                await member.reply_to_teammates()
        finally:
            self.replying_members.remove(member)
            if member.state == AgentState.FAILED and self.pending_team_revision is None:
                self.pending_team_revision = self.workflow.task.current_task
            self.dispatch_requested.set()

    def finish_measurement(
        self,
        exploration_item_id: str,
        report: ExperimentReport,
        *,
        cleanup_evidence: str | None = None,
    ) -> None:
        """Persist `report` into `ExplorationPool` and resolve the Explorer's Future once cleanup is confirmed.

        Invariant: When `report.resources_released` is False, `exploration_item_id` stays in
        `assigned_experiments` (or `external_experiments`) with `cleanup_pending=True` so the
        Experimenter cannot reuse leaked hardware until `confirm_cleanup` releases the hold.
        """
        stop_reason = self.workflow.task.stop_reason
        status = "experimenting"
        if report.resources_released:
            if stop_reason is not None:
                status = "mature" if exploration_item_id == BASELINE_ID else "retired"
            else:
                status = "exploring"
        record = (
            f"\n**Cleanup confirmed:** {cleanup_evidence}\n"
            if cleanup_evidence is not None
            else f"\n**Experiment result:**\n\n{report.text}\n"
        )
        if not report.resources_released:
            record += (
                "\nCleanup unconfirmed. Verify that jobs have stopped and resources "
                "have been released before reusing them.\n"
            )
        self.exploration_pool.update(
            exploration_item_id,
            record_entry=record,
            parent_entries=report.parent_record_entries() if cleanup_evidence is None else None,
            experiment_result=report.text,
            experiment_summary=report.summary,
            measurements=report.measurements,
            cleanup_pending=not report.resources_released,
            status=status,
            branch_stop_reason=stop_reason,
        )
        if not report.resources_released:
            return
        self.awaiting_cleanup.discard(exploration_item_id)
        if exploration_item_id in self.external_experiments:
            completion = self.external_experiments.pop(exploration_item_id)
        else:
            self.assigned_experiments.pop(exploration_item_id, None)
            completion = self.team_experiments.pop(exploration_item_id)
        completion.set_result(exploration_item_id)
        self.dispatch_requested.set()

    def record_member_report(self, member: ExperimenterAgent) -> str:
        """Validate `experiment_report.json` for `member`'s assigned item (`submit_experiment_report` MCP tool)."""
        for exploration_item_id, owner in self.assigned_experiments.items():
            if owner is member:
                member.report = self.read_experiment_report(exploration_item_id)
                return exploration_item_id
        raise ValueError("No experiment is assigned to this member.")

    def record_external_report(self, exploration_item_id: str) -> None:
        """Accept an operator-written `experiment_report.json` (`relay_experiment_result` MCP tool)."""
        if exploration_item_id not in self.external_experiments:
            raise ValueError(
                f"Exploration item {exploration_item_id} is not waiting for an external report."
            )
        report = self.read_experiment_report(exploration_item_id)
        if not report.resources_released:
            raise ValueError(
                "Confirm that the operator released the resources before relaying the report."
            )
        self.finish_measurement(exploration_item_id, report)

    def confirm_cleanup(self, exploration_item_id: str, evidence: str) -> None:
        """Release a `cleanup_pending` experiment hold (`confirm_experiment_cleanup` MCP tool)."""
        if (
            exploration_item_id in self.assigned_experiments
            or exploration_item_id in self.awaiting_cleanup
            or exploration_item_id in self.external_experiments
        ):
            item = self.exploration_pool.get(exploration_item_id)
            if item.cleanup_pending:
                report = ExperimentReport(
                    text=f"{item.experiment_result}\n\nCleanup confirmed: {evidence}",
                    summary=item.experiment_summary,
                    resources_released=True,
                    measurements=item.measurements,
                )
                self.finish_measurement(exploration_item_id, report, cleanup_evidence=evidence)
                return
        raise ValueError(
            f"No resources are awaiting cleanup for exploration item {exploration_item_id}."
        )

    def stop_pending_experiments(self, reason: str) -> None:
        """Cancel unstarted `queued_for_experiment` items on task stop while preserving `cleanup_pending` holds.

        Called by `DefaultWorkflow.finalize_progress` after subflow tasks are cancelled.
        """
        for item_id, completion in tuple(self.team_experiments.items()):
            item = self.exploration_pool.get(item_id)
            if item.status == "queued_for_experiment":
                self.assigned_experiments.pop(item_id, None)
                self.team_experiments.pop(item_id)
                completion.cancel()
                self.exploration_pool.append_record(item_id, "\nStopped before measurement started.\n")
                status = "mature" if item_id == BASELINE_ID else "retired"
                self.exploration_pool.update(item_id, status=status, branch_stop_reason=reason)
            else:
                self.exploration_pool.update(item_id, branch_stop_reason=reason)

        for item_id in self.external_experiments:
            item = self.exploration_pool.get(item_id)
            if not item.cleanup_pending:
                self.finish_measurement(
                    item_id,
                    ExperimentReport(
                        "No external report was received. Verify whether the operator started or still owns any work.",
                        "No report",
                        resources_released=False,
                    ),
                )
            self.exploration_pool.update(item_id, branch_stop_reason=reason)

    # ------------------------------------------------------------------
    # Checkpoint recovery, scheduling predicates, and startup helpers
    # ------------------------------------------------------------------

    def restore_from_checkpoint(self, checkpoint: DefaultWorkflowCheckpoint) -> None:
        """Restore `experimenter_fork_source`, resident group names, and interrupted item flags."""
        self.interrupted_experiments = set(checkpoint.interrupted_experiments)
        self.saved_experimenter_groups = deque(checkpoint.experimenter_groups)
        if checkpoint.experimenter_fork_snapshot is not None:
            runtime_class = get_agent_runtime_class(self.workflow.default_agent_config.harness)
            snapshot = ForkSnapshot(
                role=ExperimenterAgent,
                runtime_source=RuntimeForkSource(
                    runtime_class.harness_name,
                    self.workflow.session_directory,
                    checkpoint.experimenter_fork_snapshot,
                ),
            )
            if snapshot.is_available():
                self.experimenter_fork_source = snapshot

    def requeue_saved_experiment(self, exploration_item_id: str) -> asyncio.Future[str]:
        """Re-enqueue a `queued_for_experiment` or `experimenting` item during session resume."""
        item = self.exploration_pool.get(exploration_item_id)
        revision = self.workflow.task.current_task
        assert revision is not None
        team_measures = bool(
            revision.task_submission.agent_team.roles.get(ExperimenterAgent.role_name)
        )
        completion = asyncio.get_running_loop().create_future()
        if item.cleanup_pending and item.experiment_result is not None:
            if item.branch_stop_reason is not None:
                self.exploration_pool.update(exploration_item_id, branch_stop_reason=None)
            if team_measures:
                self.awaiting_cleanup.add(exploration_item_id)
                self.team_experiments[exploration_item_id] = completion
            else:
                self.external_experiments[exploration_item_id] = completion
            self.dispatch_requested.set()
            return completion

        was_running = item.status == "experimenting"
        if was_running:
            self.interrupted_experiments.add(exploration_item_id)
            if team_measures:
                report_path = self.exploration_pool.item_file(
                    exploration_item_id, EXPERIMENT_REPORT_FILENAME, name=item.name
                )
                report_path.unlink(missing_ok=True)
                self.exploration_pool.update(
                    exploration_item_id,
                    status="queued_for_experiment",
                    cleanup_pending=False,
                    experiment_result=None,
                    experiment_summary=None,
                    measurements=[],
                    branch_stop_reason=None,
                )
            elif item.branch_stop_reason is not None:
                self.exploration_pool.update(exploration_item_id, branch_stop_reason=None)
        elif item.branch_stop_reason is not None:
            self.exploration_pool.update(exploration_item_id, branch_stop_reason=None)

        if team_measures:
            if was_running or exploration_item_id == BASELINE_ID:
                self.team_experiments = {
                    exploration_item_id: completion,
                    **self.team_experiments,
                }
            else:
                self.team_experiments[exploration_item_id] = completion
        else:
            self.external_experiments[exploration_item_id] = completion
        self.dispatch_requested.set()
        return completion

    @property
    def can_start_measurements(self) -> bool:
        """Return True when resident Experimenters with claimed units may claim new queue items."""
        revision = self.pending_team_revision
        return (
            not self.workflow.task.should_stop
            and not self.external_experiments
            and not self.coordination_blocker
            and (revision is None or revision is self.initial_selection)
        )

    @property
    def standby_queue_head(self) -> str | None:
        """Return the oldest queued item ID when all settled Experimenters chose standby (`()`), else `None`."""
        if (
            self.pending_team_revision is not None
            or not self.team_experiments
            or not self.member_resources
            or self.assigned_experiments
            or self.external_experiments
            or self.replying_members
        ):
            return None
        for member, resources in self.member_resources.items():
            if (
                member.state != AgentState.FAILED
                and resources is not None
                and (resources or member.has_reply_request)
            ):
                return None
        return next(iter(self.team_experiments))

    def resolve_queue_blocker(self) -> str | None:
        """Trigger resource re-selection when new work hits an all-standby team, or return a blocker string."""
        blocker = self.coordination_blocker
        standby_item = self.standby_queue_head
        if standby_item is not None and blocker is None:
            if standby_item == self.last_offered_experiment_id:
                blocker = (
                    f"No Experimenter claimed resources for item {standby_item}. "
                    "Resubmit the task to retry."
                )
            else:
                self.pending_team_revision = self.workflow.task.current_task
        return blocker

    def resource_assignments(self) -> dict[str, tuple[str, ...] | None]:
        """Return `{full_agent_name: held_unit_ids_or_None}` for prompt rendering and tool responses."""
        return {member.get_full_name(): units for member, units in self.member_resources.items()}

    def read_experiment_report(self, exploration_item_id: str) -> ExperimentReport:
        """Read and validate `experiment_report.json` and its cited evidence for `exploration_item_id`."""
        item = self.exploration_pool.get(exploration_item_id)
        path = self.exploration_pool.item_file(
            exploration_item_id, EXPERIMENT_REPORT_FILENAME, name=item.name,
        )
        report = read_submission(path, ExperimentReportSubmission).report_for(exploration_item_id)
        local_roots = [self.workflow.session_directory]
        if item.code_workspace_path:
            local_roots.append(Path(item.code_workspace_path))
        report.validate_measurements(
            self.exploration_pool.ancestor_ids(exploration_item_id),
            local_roots=local_roots,
            relative_base=path.parent,
        )
        return report

    async def start_experimenter(
        self, *, fork_source: ForkSnapshot | None,
    ) -> ExperimenterAgent | None:
        """Launch one `ExperimenterAgent` workgroup (resuming a saved member when available)."""
        workgroup_name: str | None = None
        saved_names: dict[str, str] | None = None
        claimed_saved: ExperimenterGroupCheckpoint | None = None
        while self.saved_experimenter_groups:
            saved = self.saved_experimenter_groups.popleft()
            if saved.workgroup_name not in self.workflow.workgroups:
                workgroup_name = saved.workgroup_name
                saved_names = {ExperimenterAgent.role_name: saved.experimenter_name}
                claimed_saved = saved
                break
        succeeded = False
        try:
            async with asyncio.TaskGroup() as startup:
                launch = self.starting_group = startup.create_task(
                    self.workflow.workgroups.create(
                        workspace_id=self.workspace_id,
                        workgroup_name=workgroup_name,
                        agents=(ExperimenterAgent,),
                        fork_source=fork_source,
                        saved_agent_names=saved_names,
                    )
                )
            if not launch.cancelled():
                succeeded = True
                return launch.result().member(ExperimenterAgent)
            return None
        finally:
            self.starting_group = None
            if not succeeded and claimed_saved is not None and claimed_saved.workgroup_name not in self.workflow.workgroups:
                self.saved_experimenter_groups.appendleft(claimed_saved)
