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
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Literal

import psutil
from loguru import logger

from fore_rsi.agent_runtimes import get_agent_runtime_class
from fore_rsi.agent_runtimes.base_runtime import RuntimeForkSource
from fore_rsi.reporting import BASELINE_ID
from fore_rsi.workflow_runtimes.agent_scheduler import Quota
from fore_rsi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    ForkSnapshot,
    first_recoverable_fault,
)
from fore_rsi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    ExperimentReport,
    ExperimentReportSubmission,
)
from fore_rsi.workflow_runtimes.exploration_pool import read_submission
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from ..agents.experimenter import ExperimenterAgent
from ..checkpoint import (
    DefaultWorkflowCheckpoint,
    ExperimenterGroupCheckpoint,
    InterruptedRunCheckpoint,
)

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.task import TaskRevision, TaskSubmission

    from ..workflow import DefaultWorkflow

DEFAULT_CHECK_INTERVAL_SECONDS = 60.0
MIN_CHECK_INTERVAL_SECONDS = 5.0
MAX_CHECK_INTERVAL_SECONDS = 1800.0
PID_POLL_INTERVAL_SECONDS = 2.0

type ExperimentTrackingState = Literal["running", "waiting_for_capacity"]


@dataclass
class RunningExperiment:
    """Live tracking record for one background experiment owned by a resident Experimenter."""

    exploration_id: str
    owner: ExperimenterAgent
    started_at: float
    next_check_at: float
    check_interval_seconds: float = DEFAULT_CHECK_INTERVAL_SECONDS
    note: str = ""
    pid: int | None = None
    pid_created_at: float | None = None
    pid_exited: bool = False
    # Units pinned by this run until it settles.
    units: tuple[str, ...] = ()

    def refresh_pid(self, now: float) -> None:
        """Mark `pid_exited` and advance `next_check_at` to `now` if the tracked local PID exited."""
        if (
            self.pid is not None
            and not self.pid_exited
            and not is_tracked_pid_running(self.pid, self.pid_created_at)
        ):
            self.pid_exited = True
            self.next_check_at = min(self.next_check_at, now)


class ExperimentSubflow:
    """Own resident Experimenters, resource unit assignments, and multiplexed experiment tracking.

    Subflow lifecycle:
        [first task / quota or resource revision]
            --> drain active measurements & turns --> `prepare_experiment_team`
                --> first Experimenter `study_framework` & `snapshot_fork_source` --> `resize_team` --> `coordinate_resources`
        [idle Experimenter between turns]
            --> Priority 1: `handle_team_question` (unread peer reply requests)
            --> Priority 2: `check_member_experiments` (PID exited or `next_check_at` elapsed)
            --> Priority 3: `measure_exploration_item` (`#0` first, then FIFO non-deferred items)
                +-- `submit_experiment_report`  --> resolve Explorer's Future (or hold `cleanup_pending`)
                +-- `track_experiment(running)` --> keep in `running_experiments`; free turn for next item
                +-- `track_experiment(waiting_for_capacity)` --> park until an active run finishes
    """

    def __init__(self, workflow: "DefaultWorkflow", workspace_id: str) -> None:
        """Initialize resource tracking tables, background run registry, and FIFO queues."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.exploration_pool = workflow.exploration_pool
        self.dispatch_requested = asyncio.Event()
        self.tracking_changed = asyncio.Event()
        self.pending_team_revision: TaskRevision | None = None
        self.coordination_blocker: str | None = None
        self.consecutive_selection_failures = 0
        self.last_offered_experiment_id: str | None = None
        self.experimenter_fork_source: ForkSnapshot | None = None
        self.starting_group: asyncio.Task[Workgroup] | None = None
        self.resource_units: dict[str, str] = {}
        # `None` before initial selection; `()` represents an explicit standby choice holding no units.
        self.member_resources: dict[ExperimenterAgent, tuple[str, ...] | None] = {}
        self.initial_selection: TaskRevision | None = None
        self.busy_members: set[ExperimenterAgent] = set()

        # Each queued item maps to the Future awaited by its originating `ExplorationSubflow` workgroup.
        self.team_experiments: dict[str, asyncio.Future[str]] = {}
        self.external_experiments: dict[str, asyncio.Future[str]] = {}
        self.assigned_experiments: dict[str, ExperimenterAgent] = {}
        self.running_experiments: dict[str, RunningExperiment] = {}
        self.deferred_by: dict[str, set[ExperimenterAgent]] = {}
        self.awaiting_cleanup: set[str] = set()
        self.cleanup_hold_units: dict[str, tuple[str, ...]] = {}
        # Measurements interrupted by a session stop, keyed by item, until resumed or settled.
        self.interrupted_runs: dict[str, InterruptedRunCheckpoint] = {}
        self.restored_member_units: dict[ExperimenterAgent, tuple[str, ...]] = {}
        self.saved_experimenter_groups: deque[ExperimenterGroupCheckpoint] = deque()
        self.resume_team_deferred = False

    async def run(self) -> None:
        """Coordinate team sizing, background-run reminders, and multiplexed dispatch until stop.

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
                watcher = tasks.create_task(self.watch_running_experiments())
                try:
                    while not self.workflow.task.should_stop:
                        self.dispatch_requested.clear()
                        if self.resume_team_deferred and (
                            (self.team_experiments.keys() - self.awaiting_cleanup)
                            or self.interrupted_runs
                            or self.running_experiments
                        ):
                            self.resume_team_deferred = False
                            if self.pending_team_revision is None:
                                self.pending_team_revision = self.workflow.task.current_task
                        blocker = self.resolve_queue_blocker()

                        revision = self.pending_team_revision
                        can_prepare_team = (
                            revision is not None
                            and (preparation is None or preparation.done())
                            and not (self.assigned_experiments.keys() - self.awaiting_cleanup)
                            and not self.busy_members
                        )
                        if can_prepare_team:
                            assert revision is not None
                            preparation = tasks.create_task(self.prepare_experiment_team(revision))
                            preparation.add_done_callback(lambda _: self.dispatch_requested.set())

                        # Invariant: Even while new measurement claims are paused for a team resize,
                        # idle Experimenters still check draining background runs and answer peers.
                        if self.can_start_measurements or self.assigned_experiments:
                            self.dispatch_to_idle_experimenters(tasks)

                        self.exploration_pool.set_experiment_blocker(
                            blocker, set(self.unassigned_waiting_ids)
                        )
                        await self.dispatch_requested.wait()
                finally:
                    watcher.cancel()
        finally:
            self.exploration_pool.set_experiment_blocker(None, set())
            if self.workflow.shutting_down and not self.workflow.task.should_stop:
                had_deferred = bool(self.deferred_by)
                self.clear_all_deferrals()
                had_running = bool(self.running_experiments)
                for item_id, run in tuple(self.running_experiments.items()):
                    self.record_fast_shutdown_interruption(item_id, run)
                if had_running or had_deferred:
                    self.workflow.save_checkpoint()

    # ------------------------------------------------------------------
    # Team sizing and exclusive resource unit allocation
    # ------------------------------------------------------------------

    async def prepare_experiment_team(self, revision: "TaskRevision") -> None:
        """Size the Experimenter pool for `revision` and run sequential resource coordination.

        Team preparation flow:
            derive `resource_units` & `team_size`
                --> [first startup] start first Experimenter --> `study_framework` --> `snapshot_fork_source`
                --> `resize_team` (retire surplus, fork additions from `experimenter_fork_source`)
                --> `adopt_interrupted_runs` (pin resumed owners' units before anyone re-selects)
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
        try:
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
            self.adopt_interrupted_runs()
            blocker = await self.coordinate_resources(revision)
            self.initial_selection = None
            for member in tuple(self.member_resources):
                if member.state == AgentState.FAILED:
                    self.settle_failed_member_runs(member)
            if self.pending_team_revision is revision:
                has_failed_member = any(
                    member.state == AgentState.FAILED for member in self.member_resources
                )
                if has_failed_member and self.consecutive_selection_failures < self.workflow.config.max_attempts:
                    self.consecutive_selection_failures += 1
                    self.pending_team_revision = self.workflow.task.current_task
                    self.dispatch_requested.set()
                    return
                if has_failed_member:
                    raise AgentTransientTurnError(
                        blocker or "Experimenter resource selection failed repeatedly."
                    )
                self.consecutive_selection_failures = 0
                self.pending_team_revision = None
                self.coordination_blocker = blocker
                if blocker:
                    notice = f"Experiments remain queued: {blocker} Resubmit the task to retry resource coordination."
                    logger.warning("{}", notice)
                    for member in self.workflow.workgroups.global_workgroup.agents.values():
                        member.add_to_inbox(notice)
                if hasattr(self.workflow, "exploration"):
                    self.workflow.exploration.dispatch_requested.set()
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise

    async def resize_team(self, revision: "TaskRevision", team_size: int) -> None:
        """Retire surplus/ineligible Experimenters and fork new members from `experimenter_fork_source`."""
        while self.pending_team_revision is revision:
            groups = [member.workgroup for member in self.member_resources]
            retiring = self.workflow.agent_scheduler.select_workgroup_to_retire(groups, capacity=team_size)
            if retiring is None:
                break
            member = retiring.member(ExperimenterAgent)
            prior_units = tuple(self.member_resources.get(member) or ())
            await retiring.close_members()
            del self.member_resources[member]
            self.restored_member_units.pop(member, None)
            for item_id in tuple(self.awaiting_cleanup):
                if self.assigned_experiments.get(item_id) is member:
                    if item_id not in self.cleanup_hold_units and prior_units:
                        self.cleanup_hold_units[item_id] = prior_units
                    del self.assigned_experiments[item_id]
            self.clear_member_deferrals(member)
            self.settle_abandoned_member_affinities(
                member, "Experimenter retired before resuming interrupted measurement."
            )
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

    def adopt_interrupted_runs(self) -> None:
        """Bind resumed `interrupted_runs` to live Experimenters, re-attach live PIDs, and pin units.

        Called by `prepare_experiment_team` after `resize_team` and before `coordinate_resources`
        so active processes and cleanup holds keep their owner and hardware units exclusively:
            +-- owner restarted & cleanup hold  --> bind `assigned_experiments` & pin units
            +-- owner restarted & PID alive     --> re-attach `RunningExperiment` & pin units
            +-- owner restarted & PID dead/none --> keep head-queued with owner affinity & pin units
            +-- owner could not restart         --> reserve saved units under a `cleanup_pending` hold
        """
        if not self.interrupted_runs:
            return
        members_by_id: dict[str, ExperimenterAgent] = {}
        for member in self.member_resources:
            if member.state not in (AgentState.RETIRED, AgentState.FAILED):
                members_by_id[member.get_full_name()] = member
                members_by_id[member.agent_name] = member

        claimed_units: set[str] = {
            unit
            for item_id in self.awaiting_cleanup
            if item_id not in self.interrupted_runs
            and (
                (hold_owner := self.assigned_experiments.get(item_id)) is None
                or hold_owner not in self.member_resources
                or hold_owner.state in (AgentState.RETIRED, AgentState.FAILED)
            )
            for unit in self.cleanup_hold_units.get(item_id, ())
            if unit in self.resource_units
        }
        for held in self.member_resources.values():
            if held:
                claimed_units.update(held)

        # Process unstarted owners first so their cleanup holds reserve units before live peers.
        ordered_runs = sorted(
            self.interrupted_runs.items(),
            key=lambda entry: 0
            if entry[1].owner is not None and entry[1].owner not in members_by_id
            else 1,
        )
        for item_id, saved in ordered_runs:
            if item_id not in self.team_experiments:
                self.interrupted_runs.pop(item_id, None)
                continue
            pid_alive = (
                saved.pid is not None
                and is_tracked_pid_running(saved.pid, saved.pid_created_at)
            )
            owner = members_by_id.get(saved.owner) if saved.owner is not None else None
            if saved.owner is None and pid_alive and members_by_id:
                owner = next(iter(members_by_id.values()))

            raw_units = saved.units or (
                list(self.restored_member_units.get(owner, ())) if owner is not None else []
            )
            owner_held = set(self.member_resources.get(owner) or ()) if owner is not None else set()
            valid_units = tuple(
                unit
                for unit in dict.fromkeys(raw_units)
                if unit in self.resource_units and (unit not in claimed_units or unit in owner_held)
            )

            if owner is None and (saved.owner is not None or pid_alive):
                if valid_units:
                    self.cleanup_hold_units[item_id] = valid_units
                    claimed_units.update(valid_units)
                if item_id not in self.awaiting_cleanup:
                    pid_info = f" (PID {saved.pid})" if saved.pid is not None else ""
                    note_info = f": {saved.note}" if saved.note else ""
                    owner_label = saved.owner or "Prior Experimenter"
                    self.finish_measurement(
                        item_id,
                        ExperimentReport(
                            f"No experiment report was received.\n\n"
                            f"{owner_label}{pid_info} could not be resumed{note_info}.\n"
                            "Resource cleanup is unconfirmed.",
                            "Interrupted (cleanup unconfirmed)",
                            resources_released=False,
                        ),
                    )
                self.interrupted_runs.pop(item_id, None)
                continue

            if owner is None:
                continue

            if valid_units:
                merged = tuple(dict.fromkeys((*owner_held, *valid_units)))
                self.member_resources[owner] = merged
                claimed_units.update(merged)

            if item_id in self.awaiting_cleanup:
                self.assigned_experiments[item_id] = owner
                if valid_units:
                    self.cleanup_hold_units[item_id] = valid_units
                self.interrupted_runs.pop(item_id, None)
                continue

            if pid_alive:
                assert saved.pid is not None
                now = monotonic()
                pinned_now = tuple(self.member_resources.get(owner) or valid_units)
                self.assigned_experiments[item_id] = owner
                self.running_experiments[item_id] = RunningExperiment(
                    exploration_id=item_id,
                    owner=owner,
                    started_at=now,
                    next_check_at=now + MIN_CHECK_INTERVAL_SECONDS,
                    check_interval_seconds=DEFAULT_CHECK_INTERVAL_SECONDS,
                    note=saved.note or "Re-attached running process on session resume",
                    pid=saved.pid,
                    pid_created_at=saved.pid_created_at,
                    pid_exited=False,
                    units=pinned_now,
                )
                self.interrupted_runs.pop(item_id, None)
                summary_detail = saved.note or f"PID {saved.pid}"
                self.exploration_pool.update(
                    item_id,
                    status="experimenting",
                    experiment_summary=f"[Running on {owner.get_full_name()}] {summary_detail}",
                    branch_stop_reason=None,
                )
                self.tracking_changed.set()
                continue

            saved.owner = owner.get_full_name()
            saved.units = list(valid_units)
            item = self.exploration_pool.get(item_id)
            if item.status == "experimenting":
                self.exploration_pool.update(
                    item_id,
                    status="queued_for_experiment",
                    experiment_summary=None if item.experiment_result is None else item.experiment_summary,
                    branch_stop_reason=None,
                )

    async def coordinate_resources(self, revision: "TaskRevision") -> str | None:
        """Prompt each resident Experimenter in order to claim free units from `self.resource_units`.

        Preserves units pinned by active `RunningExperiment`s, `cleanup_pending` holds, or
        owner-affine interrupted runs. During `initial_selection`, each settled member wakes
        `dispatch_requested` immediately so early Experimenters can begin measuring queued items
        while later teammates finish selecting.
        """
        self.clear_all_deferrals()
        offered_item = self.last_offered_experiment_id = next(
            iter(self.unassigned_waiting_ids), None
        )
        last_blocker: str | None = None
        for member in self.member_resources:
            pinned = self.pinned_member_units(member)
            self.member_resources[member] = pinned if pinned else None
        unconfigured_remaining = sum(
            1 for held in self.member_resources.values() if held is None
        )
        for member in self.member_resources:
            pinned = self.pinned_member_units(member)
            claimed = set(self.reserved_unassigned_units()) | {
                unit for held in self.member_resources.values() if held for unit in held
            }
            free_units = set(self.resource_units) - claimed
            if pinned and (not free_units or unconfigured_remaining > 0):
                self.dispatch_requested.set()
                continue
            if self.member_resources[member] is None:
                unconfigured_remaining = max(0, unconfigured_remaining - 1)
            queued_record = None
            if offered_item is not None and offered_item in self.unassigned_waiting_ids:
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
                self.member_resources[member] = pinned if pinned else None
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
        # Stage 1: Verify task liveness and that `member` is in an authorized selection, check, reply, or launch turn.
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
            calls = member.active_step_calls
            if (
                member not in self.busy_members
                or not member.allow_resource_changes
                or (calls is not None and calls.attempt_number != 1)
            ):
                raise ValueError(
                    "Change resources during an active measurement, status check, or coordination turn."
                )

        # Stage 2: Verify every requested unit exists in `resource_units`, keeps pinned units, and is free.
        requested = tuple(dict.fromkeys(resource_ids))
        pinned = self.pinned_member_units(member)
        missing_pinned = [unit for unit in pinned if unit not in requested]
        if missing_pinned:
            raise ValueError(
                f"Finish and clean up your active experiments before releasing {', '.join(missing_pinned)}."
            )
        if not requested and any(
            owner is member for owner in self.assigned_experiments.values()
        ):
            raise ValueError(
                "Finish and clean up your active experiments before releasing all resource units to standby."
            )
        for unit in requested:
            if unit not in self.resource_units:
                raise ValueError(f"Unknown resource {unit!r}. Choose from {', '.join(self.resource_units)}.")
            if (blocker_item := self.reserved_unit_blocker(unit, member)) is not None:
                raise ValueError(
                    f"{unit} is still held by unsettled experiment #{blocker_item} awaiting cleanup confirmation."
                )
            for owner, held in self.member_resources.items():
                if owner is not member and held and unit in held:
                    raise ValueError(f"{unit} belongs to {owner.get_full_name()}. Coordinate its release first.")

        # Stage 3: Commit the allocation, clear capacity deferrals, notify teammates, and wake dispatch.
        self.member_resources[member] = requested
        self.clear_member_deferrals(member)
        held_summary = ", ".join(requested) or "no units (standby)"
        notice = f"{member.get_full_name()} now holds {held_summary}. {reason}"
        for teammate in self.member_resources:
            if teammate is not member:
                teammate.add_to_inbox(notice)
        for item_id, owner in self.assigned_experiments.items():
            if owner is member:
                self.exploration_pool.append_record(item_id, notice)
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.dispatch_requested.set()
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
        self.consecutive_selection_failures = 0
        self.pending_team_revision = revision
        self.coordination_blocker = None
        if self.starting_group is not None:
            self.starting_group.cancel()
            self.starting_group = None
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.dispatch_requested.set()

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

    async def watch_running_experiments(self) -> None:
        """Poll tracked local PIDs and reminder timers, waking idle owners when runs become due."""
        while not self.workflow.task.should_stop:
            self.tracking_changed.clear()
            if not self.running_experiments:
                await self.tracking_changed.wait()
                continue

            now = monotonic()
            next_wakeup: float | None = None
            for run in tuple(self.running_experiments.values()):
                run.refresh_pid(now)
                if run.pid_exited or now >= run.next_check_at:
                    if run.owner in self.busy_members:
                        continue
                    self.dispatch_requested.set()
                    wake_at = now + 1.0
                else:
                    wake_at = run.next_check_at
                    if run.pid is not None and not run.pid_exited:
                        wake_at = min(wake_at, now + PID_POLL_INTERVAL_SECONDS)

                if next_wakeup is None or wake_at < next_wakeup:
                    next_wakeup = wake_at

            if next_wakeup is None:
                await self.tracking_changed.wait()
                continue
            delay = max(0.2, next_wakeup - monotonic())
            with suppress(TimeoutError):
                await asyncio.wait_for(self.tracking_changed.wait(), timeout=delay)

    def dispatch_to_idle_experimenters(self, tasks: asyncio.TaskGroup) -> None:
        """Dispatch peer replies, due background checks, or new FIFO items to idle Experimenters.

        Priority per idle member (ordered lightest-loaded first):
            1. `handle_team_question`     — unread peer message requesting a reply
            2. `check_member_experiments` — tracked PID exited or `next_check_at` elapsed
            3. `measure_exploration_item` — oldest unassigned item not deferred on this member
        """
        candidates = [
            (len(self.member_running_ids(member)), index, member, resources)
            for index, (member, resources) in enumerate(self.member_resources.items())
            if member not in self.busy_members
            and member.choosing_for is None
            and resources is not None
            and member.state != AgentState.FAILED
        ]
        candidates.sort(key=lambda entry: (entry[0], entry[1]))

        for _, _, member, resources in candidates:
            if self.workflow.task.should_stop:
                return
            if not self.member_running_ids(member) and not self.member_has_cleanup_hold(member):
                self.clear_member_deferrals(member)
            if member.has_reply_request:
                self.busy_members.add(member)
                tasks.create_task(self.handle_team_question(member))
                continue
            if due_ids := self.due_running_ids(member):
                self.busy_members.add(member)
                tasks.create_task(self.check_member_experiments(member, due_ids))
                continue
            if (
                not self.can_start_measurements
                or not resources
                or self.member_has_cleanup_hold(member)
            ):
                continue
            exploration_item_id = next(
                (
                    item_id
                    for item_id in self.team_experiments
                    if item_id not in self.assigned_experiments
                    and item_id not in self.awaiting_cleanup
                    and member not in self.deferred_by.get(item_id, ())
                    and self.accepts_experiment_member(item_id, member)
                ),
                None,
            )
            if exploration_item_id is not None:
                self.assigned_experiments[exploration_item_id] = member
                self.busy_members.add(member)
                if hasattr(self.workflow, "exploration"):
                    self.workflow.exploration.dispatch_requested.set()
                tasks.create_task(self.measure_exploration_item(member, exploration_item_id))

    async def measure_exploration_item(
        self, member: ExperimenterAgent, exploration_item_id: str,
    ) -> None:
        """Start or complete `exploration_item_id` on `member` (`submit_experiment_report` or `track_experiment`).

        Measurement turn lifecycle:
            record resource grant & `status="experimenting"` --> `member.run_experiment`
                +-- `submit_experiment_report`  --> already committed in `record_member_report`
                +-- `track_experiment(running)` --> stays in `running_experiments` for watcher checks
                +-- `track_experiment(waiting_for_capacity)` --> returned to queue in `deferred_by`
                +-- unsettled / error / cancel  --> resumable on fast shutdown, else `unsettled_report`
        """
        failure_reason: str | None = None
        try:
            if not self.can_start_measurements:
                if self.assigned_experiments.get(exploration_item_id) is member:
                    del self.assigned_experiments[exploration_item_id]
                return
            resources = self.member_resources[member]
            assert resources
            grant = f"{member.get_full_name()} holds {', '.join(resources)} for item {exploration_item_id}."
            self.exploration_pool.update(
                exploration_item_id,
                status="experimenting",
                experiment_summary=f"[Starting on {member.get_full_name()}]",
                record_entry=f"\n{grant}\n",
            )
            self.workflow.save_checkpoint()
            failure_reason = await member.run_experiment(exploration_item_id, grant)
        except AgentQuotaExhaustedError:
            self.workflow.shutting_down = True
            raise
        finally:
            self.busy_members.discard(member)
            if (
                self.assigned_experiments.get(exploration_item_id) is member
                and exploration_item_id not in self.running_experiments
                and exploration_item_id not in self.awaiting_cleanup
            ):
                if self.workflow.shutting_down and not self.workflow.task.should_stop:
                    self.record_fast_shutdown_interruption(exploration_item_id, owner=member)
                else:
                    self.interrupted_runs.pop(exploration_item_id, None)
                    self.finish_measurement(
                        exploration_item_id,
                        member.unsettled_report(failure_reason or "Measurement interrupted."),
                    )
            self.settle_failed_member_runs(member)
            self.workflow.save_checkpoint()
            if not self.workflow.shutting_down:
                self.dispatch_requested.set()

    async def check_member_experiments(
        self, member: ExperimenterAgent, due_ids: tuple[str, ...],
    ) -> None:
        """Run a status-check turn on `member` for due or exited background experiments."""
        failure_reason: str | None = None
        try:
            if not self.workflow.task.should_stop:
                failure_reason = await member.check_experiments(due_ids)
        except AgentQuotaExhaustedError:
            self.workflow.shutting_down = True
            raise
        finally:
            self.busy_members.discard(member)
            for item_id in due_ids:
                run = self.running_experiments.get(item_id)
                if run is not None and run.owner is member and item_id not in member.turn_settled_ids:
                    if self.workflow.shutting_down and not self.workflow.task.should_stop:
                        self.record_fast_shutdown_interruption(item_id, run)
                    else:
                        self.finish_measurement(
                            item_id,
                            member.unsettled_report(
                                failure_reason or "Experiment status check did not settle."
                            ),
                        )
            self.settle_failed_member_runs(member)
            self.workflow.save_checkpoint()
            if not self.workflow.shutting_down:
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
        except AgentQuotaExhaustedError:
            self.workflow.shutting_down = True
            raise
        finally:
            self.busy_members.discard(member)
            self.settle_failed_member_runs(member)
            if not self.workflow.shutting_down:
                self.dispatch_requested.set()

    def track_member_experiment(
        self,
        member: ExperimenterAgent,
        exploration_id: str,
        state: ExperimentTrackingState,
        note: str,
        *,
        pid: int | None = None,
        check_after_seconds: float = DEFAULT_CHECK_INTERVAL_SECONDS,
        resource_ids: list[str] | None = None,
    ) -> dict[str, object]:
        """Register or refresh background tracking or capacity deferral (`track_experiment` MCP tool)."""
        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        if (
            self.assigned_experiments.get(exploration_id) is not member
            or exploration_id in self.awaiting_cleanup
        ):
            raise ValueError(
                f"Exploration item {exploration_id!r} is not an active unsettled assignment on your session."
            )

        if state == "waiting_for_capacity":
            if exploration_id in self.running_experiments:
                raise ValueError(
                    f"Experiment {exploration_id!r} is already running in the background; "
                    "keep tracking it with state='running' or submit its report."
                )
            active_ids = self.member_running_ids(member)
            if not active_ids and not self.member_has_cleanup_hold(member):
                raise ValueError(
                    "You have no other active experiments occupying your held resources; "
                    "run this item now, coordinate additional units, or submit a blocker report."
                )
            self.assigned_experiments.pop(exploration_id, None)
            self.deferred_by.setdefault(exploration_id, set()).add(member)
            self.exploration_pool.update(
                exploration_id,
                status="queued_for_experiment",
                experiment_summary=f"[Waiting for capacity on {member.get_full_name()}] {note}",
                record_entry=f"\nDeferred by {member.get_full_name()} (waiting for capacity): {note}\n",
            )
            member.turn_settled_ids.add(exploration_id)
            self.dispatch_requested.set()
            if hasattr(self.workflow, "exploration"):
                self.workflow.exploration.dispatch_requested.set()
            return {
                "exploration_id": exploration_id,
                "state": "waiting_for_capacity",
                "active_runs": list(active_ids),
            }

        if pid is not None and pid < 0:
            raise ValueError("pid must be a positive OS process ID (or 0 / omitted when no local PID applies).")
        interval = max(
            MIN_CHECK_INTERVAL_SECONDS,
            min(MAX_CHECK_INTERVAL_SECONDS, float(check_after_seconds)),
        )
        now = monotonic()
        existing = self.running_experiments.get(exploration_id)
        tracked_pid: int | None = None
        pid_created_at: float | None = None
        pid_exited = False
        if pid is not None and pid > 0:
            tracked_pid = pid
            pid_created_at = tracked_pid_create_time(pid)
            pid_exited = not is_tracked_pid_running(pid, pid_created_at)
        elif (
            pid is None
            and existing is not None
            and existing.pid is not None
            and not existing.pid_exited
            and is_tracked_pid_running(existing.pid, existing.pid_created_at)
        ):
            tracked_pid = existing.pid
            pid_created_at = existing.pid_created_at

        next_check_at = now if pid_exited else now + interval
        started_at = existing.started_at if existing is not None else now
        member_held = tuple(self.member_resources.get(member) or ())
        if not member_held:
            raise ValueError("Claim at least one resource unit before running an experiment in the background.")
        if resource_ids is not None:
            held_units = tuple(dict.fromkeys(resource_ids))
            if not held_units or any(unit not in member_held for unit in held_units):
                raise ValueError(
                    f"resource_ids must be a non-empty subset of your held units ({', '.join(member_held)})."
                )
        elif existing is not None and existing.units:
            preserved = tuple(unit for unit in existing.units if unit in member_held)
            held_units = preserved or member_held
        else:
            held_units = member_held
        self.running_experiments[exploration_id] = RunningExperiment(
            exploration_id=exploration_id,
            owner=member,
            started_at=started_at,
            next_check_at=next_check_at,
            check_interval_seconds=interval,
            note=note,
            pid=tracked_pid,
            pid_created_at=pid_created_at,
            pid_exited=pid_exited,
            units=held_units,
        )
        self.interrupted_runs.pop(exploration_id, None)

        record_entry = None
        if existing is None or existing.note != note:
            stamp = datetime.now(UTC).astimezone().strftime("%H:%M:%S")
            pid_suffix = f" (PID {tracked_pid})" if tracked_pid is not None else ""
            record_entry = f"\n- [{stamp}] Running on {member.get_full_name()}{pid_suffix}: {note}\n"
        self.exploration_pool.update(
            exploration_id,
            status="experimenting",
            experiment_summary=f"[Running on {member.get_full_name()}] {note}",
            record_entry=record_entry,
        )
        member.turn_settled_ids.add(exploration_id)
        self.workflow.save_checkpoint()
        self.tracking_changed.set()
        self.dispatch_requested.set()
        result: dict[str, object] = {
            "exploration_id": exploration_id,
            "state": "running",
            "pid": tracked_pid,
            "pid_running": (not pid_exited) if tracked_pid is not None else None,
            "next_check_in_seconds": round(max(0.0, next_check_at - now), 1),
        }
        if pid_exited and tracked_pid is not None:
            result["notice"] = (
                f"Process {tracked_pid} has already exited; submit_experiment_report now if finished, "
                "or inspect its output on the immediate status check."
            )
        return result

    def list_member_experiments(self, member: ExperimenterAgent) -> dict[str, object]:
        """Return live status of `member`'s active background runs, held units, and queued items."""
        return {
            "your_resources": list(self.member_resources.get(member) or ()),
            "team_allocations": self.resource_assignments(),
            "active_runs": self.describe_member_runs(member),
            "queued_items": [
                {
                    "exploration_id": item_id,
                    "name": self.exploration_pool.get(item_id).name,
                    "deferred_on_you": member in self.deferred_by.get(item_id, ()),
                }
                for item_id in self.team_experiments
                if item_id not in self.assigned_experiments and item_id not in self.awaiting_cleanup
            ],
        }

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
        prior_run = self.running_experiments.pop(exploration_item_id, None)
        prior_saved = self.interrupted_runs.get(exploration_item_id)
        self.deferred_by.pop(exploration_item_id, None)
        self.tracking_changed.set()

        owner = self.assigned_experiments.get(exploration_item_id) or (
            prior_run.owner if prior_run is not None else None
        )
        held_units: tuple[str, ...] = ()
        if prior_run is not None and prior_run.units:
            held_units = prior_run.units
        elif owner is not None and self.member_resources.get(owner):
            held_units = tuple(self.member_resources.get(owner) or ())
        elif prior_saved is not None and prior_saved.units:
            held_units = tuple(prior_saved.units)
        elif exploration_item_id in self.cleanup_hold_units:
            held_units = self.cleanup_hold_units[exploration_item_id]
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
            if exploration_item_id not in self.external_experiments:
                self.awaiting_cleanup.add(exploration_item_id)
                if held_units:
                    self.cleanup_hold_units[exploration_item_id] = held_units
                if owner is not None:
                    self.assigned_experiments[exploration_item_id] = owner
                    self.interrupted_runs.pop(exploration_item_id, None)
            return
        self.interrupted_runs.pop(exploration_item_id, None)
        self.cleanup_hold_units.pop(exploration_item_id, None)
        self.awaiting_cleanup.discard(exploration_item_id)
        if exploration_item_id in self.external_experiments:
            completion = self.external_experiments.pop(exploration_item_id)
        else:
            self.assigned_experiments.pop(exploration_item_id, None)
            completion = self.team_experiments.pop(exploration_item_id)
        if owner is not None:
            self.clear_member_deferrals(owner)
        if not completion.done():
            completion.set_result(exploration_item_id)
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.dispatch_requested.set()

    def record_member_report(
        self, member: ExperimenterAgent, exploration_id: str | None = None,
    ) -> str:
        """Validate `<item>/experiment_report.json` and commit measurement completion (`submit_experiment_report`)."""
        owned = [
            item_id
            for item_id, owner in self.assigned_experiments.items()
            if owner is member and item_id not in self.awaiting_cleanup
        ]
        if exploration_id is None:
            if len(owned) == 1:
                exploration_id = owned[0]
            elif not owned:
                raise ValueError("No unsettled experiment is assigned to this member.")
            else:
                raise ValueError(
                    f"Multiple experiments are assigned to you ({', '.join(owned)}); "
                    "pass exploration_id explicitly."
                )
        elif exploration_id not in owned:
            raise ValueError(
                f"Exploration item {exploration_id!r} is not an active unsettled assignment on your session."
            )
        report = self.read_experiment_report(exploration_id)
        self.finish_measurement(exploration_id, report)
        member.turn_settled_ids.add(exploration_id)
        return exploration_id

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
                self.last_offered_experiment_id = None
                report = ExperimentReport(
                    text=f"{item.experiment_result}\n\nCleanup confirmed: {evidence}",
                    summary=item.experiment_summary,
                    resources_released=True,
                    measurements=item.measurements,
                )
                self.finish_measurement(exploration_item_id, report, cleanup_evidence=evidence)
                self.workflow.save_checkpoint()
                return
        raise ValueError(
            f"No resources are awaiting cleanup for exploration item {exploration_item_id}."
        )

    def stop_pending_experiments(self, reason: str) -> None:
        """Cancel unstarted `queued_for_experiment` items and flag active background runs on task stop.

        Called by `DefaultWorkflow.finalize_progress` after subflow tasks are cancelled.
        """
        for item_id, run in tuple(self.running_experiments.items()):
            self.finish_measurement(
                item_id,
                run.owner.unsettled_report(
                    f"Task stopped while background experiment was running ({run.note})."
                ),
            )
        self.tracking_changed.set()

        for item_id, completion in tuple(self.team_experiments.items()):
            item = self.exploration_pool.get(item_id)
            if item_id in self.interrupted_runs and not item.cleanup_pending:
                saved_run = self.interrupted_runs[item_id]
                detail = f" ({saved_run.note})" if saved_run.note else ""
                self.finish_measurement(
                    item_id,
                    ExperimentReport(
                        f"No experiment report was received.\n\n"
                        f"Task stopped before interrupted measurement settled{detail}.\n"
                        "Resource cleanup is unconfirmed.",
                        "No report",
                        resources_released=False,
                    ),
                )
                self.interrupted_runs.pop(item_id, None)
            elif item.status == "queued_for_experiment":
                self.assigned_experiments.pop(item_id, None)
                self.deferred_by.pop(item_id, None)
                self.interrupted_runs.pop(item_id, None)
                self.team_experiments.pop(item_id)
                completion.cancel()
                self.exploration_pool.append_record(item_id, "\nStopped before measurement started.\n")
                status = "mature" if item_id == BASELINE_ID else "retired"
                self.exploration_pool.update(
                    item_id,
                    status=status,
                    experiment_summary=None if item.experiment_result is None else item.experiment_summary,
                    branch_stop_reason=reason,
                )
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
        """Restore `experimenter_fork_source`, prioritized resident group names, and `interrupted_runs`."""
        self.interrupted_runs = {
            item_id: entry.model_copy(deep=True)
            for item_id, entry in checkpoint.interrupted_runs.items()
        }
        priority_owners = {
            entry.owner for entry in self.interrupted_runs.values() if entry.owner is not None
        }
        ordered_groups = sorted(
            (entry.model_copy(deep=True) for entry in checkpoint.experimenter_groups),
            key=lambda entry: 0
            if (
                entry.experimenter_name in priority_owners
                or f"{entry.workgroup_name}/{entry.experimenter_name}" in priority_owners
            )
            else 1,
        )
        self.saved_experimenter_groups = deque(ordered_groups)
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
        """Re-enqueue or settle a `queued_for_experiment` or `experimenting` item on session resume.

        Resume routing for `experimenting` items (never deleting `experiment_report.json`):
            +-- valid `experiment_report.json` & tracked PID not running --> `finish_measurement`
            +-- tracked PID still alive                                  --> keep `experimenting`; re-attach in `adopt_interrupted_runs`
            +-- dead or absent PID                                       --> head-queue with owner affinity & pinned units
        """
        item = self.exploration_pool.get(exploration_item_id)
        revision = self.workflow.task.current_task
        assert revision is not None
        team_measures = bool(
            revision.task_submission.agent_team.roles.get(ExperimenterAgent.role_name)
        )
        completion = asyncio.get_running_loop().create_future()
        saved_run = self.interrupted_runs.get(exploration_item_id)
        if item.cleanup_pending and item.experiment_result is not None:
            if item.branch_stop_reason is not None:
                self.exploration_pool.update(exploration_item_id, branch_stop_reason=None)
            if team_measures:
                self.awaiting_cleanup.add(exploration_item_id)
                self.team_experiments[exploration_item_id] = completion
                if saved_run is not None and saved_run.units:
                    self.cleanup_hold_units[exploration_item_id] = tuple(saved_run.units)
            else:
                self.external_experiments[exploration_item_id] = completion
            self.dispatch_requested.set()
            return completion

        was_running = item.status == "experimenting"
        if was_running:
            pid_alive = (
                saved_run is not None
                and saved_run.pid is not None
                and is_tracked_pid_running(saved_run.pid, saved_run.pid_created_at)
            )
            report_path = self.exploration_pool.item_file(
                exploration_item_id, EXPERIMENT_REPORT_FILENAME, name=item.name
            )
            if report_path.is_file():
                try:
                    report = self.read_experiment_report(exploration_item_id)
                except (OSError, ValueError) as error:
                    if saved_run is None:
                        saved_run = InterruptedRunCheckpoint()
                        self.interrupted_runs[exploration_item_id] = saved_run
                    validation_note = (
                        f"existing {EXPERIMENT_REPORT_FILENAME} failed validation ({error})"
                    )
                    saved_run.note = (
                        f"{saved_run.note}; {validation_note}" if saved_run.note else validation_note
                    )
                else:
                    if not pid_alive:
                        if team_measures:
                            self.team_experiments[exploration_item_id] = completion
                        else:
                            self.external_experiments[exploration_item_id] = completion
                        self.finish_measurement(exploration_item_id, report)
                        return completion
                    assert saved_run is not None and saved_run.pid is not None
                    live_note = (
                        f"{EXPERIMENT_REPORT_FILENAME} is present on disk while PID {saved_run.pid} "
                        "is still running; verify cleanup before submitting"
                    )
                    saved_run.note = (
                        f"{saved_run.note}; {live_note}" if saved_run.note else live_note
                    )

            if team_measures:
                if saved_run is None:
                    saved_run = InterruptedRunCheckpoint()
                    self.interrupted_runs[exploration_item_id] = saved_run
                if pid_alive:
                    if item.branch_stop_reason is not None:
                        self.exploration_pool.update(exploration_item_id, branch_stop_reason=None)
                else:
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
        else:
            self.interrupted_runs.pop(exploration_item_id, None)
            if item.branch_stop_reason is not None or (
                item.experiment_result is None and item.experiment_summary is not None
            ):
                self.exploration_pool.update(
                    exploration_item_id,
                    branch_stop_reason=None,
                    experiment_summary=None if item.experiment_result is None else item.experiment_summary,
                )

        if team_measures:
            if exploration_item_id == BASELINE_ID:
                self.team_experiments = {
                    exploration_item_id: completion,
                    **self.team_experiments,
                }
            elif was_running:
                head = {
                    item_id: fut
                    for item_id, fut in self.team_experiments.items()
                    if item_id == BASELINE_ID or item_id in self.interrupted_runs
                }
                tail = {
                    item_id: fut
                    for item_id, fut in self.team_experiments.items()
                    if item_id not in head
                }
                self.team_experiments = {**head, exploration_item_id: completion, **tail}
            else:
                self.team_experiments[exploration_item_id] = completion
        else:
            self.external_experiments[exploration_item_id] = completion
        self.dispatch_requested.set()
        return completion

    def record_fast_shutdown_interruption(
        self,
        exploration_item_id: str,
        run: RunningExperiment | None = None,
        *,
        owner: ExperimenterAgent | None = None,
    ) -> None:
        """Record owner, held units, and tracked process metadata when a session stops fast."""
        self.running_experiments.pop(exploration_item_id, None)
        assigned_owner = self.assigned_experiments.pop(exploration_item_id, None)
        effective_owner = (
            run.owner if run is not None else (owner if owner is not None else assigned_owner)
        )
        prior = self.interrupted_runs.get(exploration_item_id)
        units: tuple[str, ...] = ()
        if run is not None and run.units:
            units = run.units
        elif effective_owner is not None and self.member_resources.get(effective_owner):
            units = tuple(self.member_resources.get(effective_owner) or ())
        elif prior is not None and prior.units:
            units = tuple(prior.units)

        note = run.note if run is not None else (prior.note if prior is not None else "")
        pid = run.pid if run is not None else (prior.pid if prior is not None else None)
        pid_created_at = (
            run.pid_created_at
            if run is not None
            else (prior.pid_created_at if prior is not None else None)
        )
        owner_name = (
            effective_owner.get_full_name()
            if effective_owner is not None
            else (prior.owner if prior is not None else None)
        )
        self.interrupted_runs[exploration_item_id] = InterruptedRunCheckpoint(
            owner=owner_name,
            units=list(units),
            pid=pid,
            pid_created_at=pid_created_at,
            note=note,
        )
        pid_part = f"PID {pid}, " if pid is not None else ""
        summary_text = f"{pid_part}{note}".strip(", ")
        detail = f" ({summary_text})" if summary_text else ""
        record_note = (
            f"\nSession stopped while measurement was in progress{detail}; "
            "Experimenter will inspect and resume on restart.\n"
        )
        item = self.exploration_pool.get(exploration_item_id)
        if item.experiment_result is None:
            if pid is not None and is_tracked_pid_running(pid, pid_created_at):
                paused_summary: str | None = (
                    f"[Session paused; PID {pid} still running] {note}".strip()
                )
            elif summary_text:
                paused_summary = f"[Paused] {summary_text}"
            else:
                paused_summary = None
            self.exploration_pool.update(
                exploration_item_id,
                experiment_summary=paused_summary,
                record_entry=record_note,
            )
        else:
            self.exploration_pool.append_record(exploration_item_id, record_note)

    def snapshot_interrupted_runs(self) -> dict[str, InterruptedRunCheckpoint]:
        """Serialize resumable interrupted, live, and cleanup-pending runs for `checkpoint.json`."""
        snapshot: dict[str, InterruptedRunCheckpoint] = {
            item_id: entry.model_copy(deep=True)
            for item_id, entry in self.interrupted_runs.items()
        }
        for item_id, run in self.running_experiments.items():
            snapshot[item_id] = InterruptedRunCheckpoint(
                owner=run.owner.get_full_name(),
                units=list(run.units or (self.member_resources.get(run.owner) or ())),
                pid=run.pid,
                pid_created_at=run.pid_created_at,
                note=run.note,
            )
        for item_id, owner in self.assigned_experiments.items():
            if item_id in snapshot:
                continue
            units = (
                self.cleanup_hold_units.get(item_id)
                or tuple(self.member_resources.get(owner) or ())
            )
            snapshot[item_id] = InterruptedRunCheckpoint(
                owner=owner.get_full_name(),
                units=list(units),
            )
        for item_id in self.awaiting_cleanup:
            if item_id not in snapshot and item_id in self.cleanup_hold_units:
                snapshot[item_id] = InterruptedRunCheckpoint(
                    units=list(self.cleanup_hold_units[item_id]),
                )
        return dict(sorted(snapshot.items()))

    def settle_failed_member_runs(self, member: ExperimenterAgent) -> None:
        """Convert any remaining background or affine interrupted runs on a `FAILED` Experimenter into cleanup holds."""
        if member.state != AgentState.FAILED or self.workflow.shutting_down:
            return
        for item_id, run in tuple(self.running_experiments.items()):
            if run.owner is member:
                self.finish_measurement(
                    item_id,
                    member.unsettled_report(
                        f"Experimenter failed while background experiment was active ({run.note})."
                    ),
                )
        self.settle_abandoned_member_affinities(
            member, "Experimenter failed before resuming interrupted measurement."
        )
        if self.pending_team_revision is None:
            self.pending_team_revision = self.workflow.task.current_task

    def settle_abandoned_member_affinities(
        self, member: ExperimenterAgent, reason: str,
    ) -> None:
        """Convert unassigned `interrupted_runs` pinned to `member` into `cleanup_pending` holds."""
        identities = {member.get_full_name(), member.agent_name}
        for item_id, saved in tuple(self.interrupted_runs.items()):
            if (
                saved.owner in identities
                and item_id in self.team_experiments
                and item_id not in self.assigned_experiments
                and item_id not in self.awaiting_cleanup
            ):
                if saved.units:
                    self.cleanup_hold_units[item_id] = tuple(
                        unit for unit in saved.units if unit in self.resource_units
                    )
                self.finish_measurement(item_id, member.unsettled_report(reason))
                self.interrupted_runs.pop(item_id, None)

    def accepts_experiment_member(
        self, exploration_item_id: str, member: ExperimenterAgent,
    ) -> bool:
        """Return whether `member` may claim `exploration_item_id` under interrupted-run owner affinity."""
        saved = self.interrupted_runs.get(exploration_item_id)
        if saved is None or saved.owner is None:
            return True
        return saved.owner in (member.get_full_name(), member.agent_name)

    def pinned_member_units(self, member: ExperimenterAgent) -> tuple[str, ...]:
        """Return valid resource unit IDs currently pinned to `member` by unsettled runs or holds."""
        units: list[str] = []
        identities = {member.get_full_name(), member.agent_name}
        for run in self.running_experiments.values():
            if run.owner is member:
                units.extend(run.units)
        for item_id in self.awaiting_cleanup:
            if self.assigned_experiments.get(item_id) is member:
                units.extend(
                    self.cleanup_hold_units.get(item_id)
                    or (self.member_resources.get(member) or ())
                )
        for item_id, saved in self.interrupted_runs.items():
            if item_id in self.team_experiments and saved.owner in identities:
                units.extend(saved.units)
        return tuple(
            unit for unit in dict.fromkeys(units) if unit in self.resource_units
        )

    def reserved_unassigned_units(self) -> tuple[str, ...]:
        """Return valid unit IDs locked by `cleanup_pending` holds with no active resident owner."""
        units: list[str] = []
        for item_id in self.awaiting_cleanup:
            owner = self.assigned_experiments.get(item_id)
            if owner is None or owner not in self.member_resources or owner.state in (
                AgentState.RETIRED,
                AgentState.FAILED,
            ):
                units.extend(self.cleanup_hold_units.get(item_id, ()))
        return tuple(
            unit for unit in dict.fromkeys(units) if unit in self.resource_units
        )

    def reserved_unit_blocker(
        self, unit: str, requester: ExperimenterAgent,
    ) -> str | None:
        """Return the `cleanup_pending` item ID blocking `requester` from claiming `unit`, or `None`."""
        for item_id in self.awaiting_cleanup:
            owner = self.assigned_experiments.get(item_id)
            if owner is requester and owner.state not in (AgentState.RETIRED, AgentState.FAILED):
                continue
            if unit in self.cleanup_hold_units.get(item_id, ()):
                return item_id
        return None

    def member_running_ids(self, member: ExperimenterAgent) -> tuple[str, ...]:
        """Return exploration IDs currently tracked in `running_experiments` for `member`."""
        return tuple(
            item_id for item_id, run in self.running_experiments.items() if run.owner is member
        )

    def due_running_ids(self, member: ExperimenterAgent) -> tuple[str, ...]:
        """Return `member`'s tracked background runs whose PID exited or reminder timer elapsed."""
        now = monotonic()
        due: list[str] = []
        for item_id, run in self.running_experiments.items():
            if run.owner is not member:
                continue
            run.refresh_pid(now)
            if run.pid_exited or now >= run.next_check_at:
                due.append(item_id)
        return tuple(due)

    def describe_member_runs(
        self, member: ExperimenterAgent, *, exclude_id: str | None = None,
    ) -> list[dict[str, object]]:
        """Build structured snapshots of `member`'s active background runs for prompts and `list_experiments`."""
        now = monotonic()
        entries: list[dict[str, object]] = []
        for item_id, run in self.running_experiments.items():
            if run.owner is not member or item_id == exclude_id:
                continue
            run.refresh_pid(now)
            item = self.exploration_pool.get(item_id)
            entries.append({
                "exploration_id": item_id,
                "name": item.name,
                "elapsed_seconds": int(max(0.0, now - run.started_at)),
                "pid": run.pid,
                "pid_running": (not run.pid_exited) if run.pid is not None else None,
                "seconds_until_check": int(max(0.0, run.next_check_at - now)),
                "units": list(run.units),
                "note": run.note,
                "code_workspace_path": item.code_workspace_path,
                "exploration_record_path": str(
                    self.exploration_pool.exploration_record_path(item_id, name=item.name)
                ),
                "report_path": str(
                    self.exploration_pool.item_file(item_id, EXPERIMENT_REPORT_FILENAME, name=item.name)
                ),
            })
        return entries

    def member_has_cleanup_hold(self, member: ExperimenterAgent) -> bool:
        """Return True when `member` owns an experiment awaiting operator cleanup confirmation."""
        return any(
            item_id in self.awaiting_cleanup and owner is member
            for item_id, owner in self.assigned_experiments.items()
        )

    def clear_member_deferrals(self, member: ExperimenterAgent) -> None:
        """Clear `waiting_for_capacity` deferrals recorded by `member` after capacity frees up."""
        for item_id in tuple(self.deferred_by):
            members = self.deferred_by[item_id]
            members.discard(member)
            if not members:
                del self.deferred_by[item_id]
                self.clear_deferred_summary(item_id)

    def clear_all_deferrals(self) -> None:
        """Clear all `waiting_for_capacity` deferrals and their transient pool summaries."""
        for item_id in tuple(self.deferred_by):
            del self.deferred_by[item_id]
            self.clear_deferred_summary(item_id)

    def clear_deferred_summary(self, item_id: str) -> None:
        """Clear a transient `[Waiting for capacity ...]` summary once `item_id` is unblocked."""
        if item_id not in self.team_experiments:
            return
        item = self.exploration_pool.get(item_id)
        if item.experiment_result is None and (item.experiment_summary or "").startswith(
            "[Waiting for capacity "
        ):
            self.exploration_pool.update(item_id, experiment_summary=None)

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

    def has_backfill_headroom(self, explorer_quota: Quota) -> bool:
        """Return True when the experiment queue can accept additional backfilled branches.

        Called by `ExplorationSubflow.plan_direction_searches` before opening elastic backfill
        workgroups for slots vacated by `waiting_for_experiment`. Keeps GPUs continuously fed
        while preventing unbounded blind Round-1 queue buildup when benchmarks outlast coding.
        """
        revision = self.workflow.task.current_task
        if (
            revision is None
            or self.workflow.task.should_stop
            or self.coordination_blocker is not None
        ):
            return False
        enabled = revision.task_submission.agent_team.roles.get(ExperimenterAgent.role_name)
        if not enabled:
            cap = 2 if explorer_quota == "unlimited" else explorer_quota
            return len(self.external_experiments) < cap

        if (
            self.standby_queue_head is not None
            and self.standby_queue_head == self.last_offered_experiment_id
        ):
            return False
        if self.pending_team_revision is None and self.member_resources:
            has_usable_member = any(
                member.state != AgentState.FAILED
                and (units is None or (bool(units) and not self.member_has_cleanup_hold(member)))
                for member, units in self.member_resources.items()
            )
            if not has_usable_member:
                return False

        exp_quota = self.workflow.agent_scheduler.max_concurrent_workgroups((ExperimenterAgent,))
        if exp_quota != "unlimited" and exp_quota <= 0:
            return False
        units = (
            len(revision.task_submission.constraints.resources.experiment_resources.units)
            or 1
        )
        parallelism = units if exp_quota == "unlimited" else max(units, exp_quota)
        explorer_cap = 2 * parallelism if explorer_quota == "unlimited" else explorer_quota
        max_unassigned = max(explorer_cap, 2 * parallelism)
        active_and_waiting = len(self.team_experiments.keys() - self.awaiting_cleanup)
        unassigned = len(self.unassigned_waiting_ids)
        return (
            unassigned < max_unassigned
            and active_and_waiting < parallelism + max_unassigned
        )

    @property
    def unassigned_waiting_ids(self) -> tuple[str, ...]:
        """Return queued team experiment IDs that are neither assigned nor awaiting cleanup."""
        return tuple(
            item_id
            for item_id in self.team_experiments
            if item_id not in self.assigned_experiments and item_id not in self.awaiting_cleanup
        )

    @property
    def standby_queue_head(self) -> str | None:
        """Return the oldest waiting item ID when standby Experimenters exist and none can run work."""
        waiting = self.unassigned_waiting_ids
        if (
            not waiting
            or self.pending_team_revision is not None
            or not self.member_resources
            or (self.assigned_experiments.keys() - self.awaiting_cleanup)
            or self.external_experiments
            or self.busy_members
        ):
            return None
        has_standby = False
        for member, resources in self.member_resources.items():
            if member.state == AgentState.FAILED:
                continue
            if resources is None or member.has_reply_request:
                return None
            if resources and not self.member_has_cleanup_hold(member):
                return None
            if resources == ():
                has_standby = True
        return waiting[0] if has_standby else None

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
        """Return `{full_agent_name: held_unit_ids_or_None}` (plus unassigned cleanup holds) for prompts and tools."""
        assignments: dict[str, tuple[str, ...] | None] = {
            member.get_full_name(): units for member, units in self.member_resources.items()
        }
        for item_id in self.awaiting_cleanup:
            owner = self.assigned_experiments.get(item_id)
            if (
                owner is None
                or owner not in self.member_resources
                or owner.state in (AgentState.RETIRED, AgentState.FAILED)
            ):
                units = tuple(
                    unit
                    for unit in self.cleanup_hold_units.get(item_id, ())
                    if unit in self.resource_units
                )
                if units:
                    assignments[f"cleanup-pending #{item_id}"] = units
        return assignments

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
                member = launch.result().member(ExperimenterAgent)
                if claimed_saved is not None and claimed_saved.units:
                    self.restored_member_units[member] = tuple(claimed_saved.units)
                return member
            return None
        finally:
            self.starting_group = None
            if not succeeded and claimed_saved is not None and claimed_saved.workgroup_name not in self.workflow.workgroups:
                self.saved_experimenter_groups.appendleft(claimed_saved)


def tracked_pid_create_time(pid: int) -> float | None:
    """Return `psutil.Process(pid).create_time()` when readable, or `None` if exited or restricted."""
    if pid <= 0:
        return None
    try:
        return psutil.Process(pid).create_time()
    except (psutil.Error, OSError):
        return None


def is_tracked_pid_running(pid: int, created_at: float | None) -> bool:
    """Return True when local `pid` exists, matches `created_at`, and has not exited into zombie state."""
    if pid <= 0:
        return False
    try:
        proc = psutil.Process(pid)
        if created_at is not None and abs(proc.create_time() - created_at) > 1.0:
            return False
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False
    except psutil.AccessDenied:
        return created_at is None and psutil.pid_exists(pid)
    except (psutil.Error, OSError):
        return False
