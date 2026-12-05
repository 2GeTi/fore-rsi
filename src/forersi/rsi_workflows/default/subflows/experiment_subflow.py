# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Coordinate the Experimenter team, measurement dispatch, and experiment report settlement.

When the task enables `Experimenter` allocations, `ExperimentSubflow` reuses an existing
`shared/experiment_runbook.md` (or prepares one once on the first resident `Experimenter`),
starts resident `Experimenter`s from clean zero-context conversations up to the configured
quota, tracks each queued or active run in a single cohesive `ExperimentEntry` inside
`self.entries`, delegates shared-pool exclusivity and warm lineage ranking to
`experiment_leases.py` and checkpoint/fault recovery to `experiment_recovery.py`, and dispatches
approved experiments with baseline `#0` priority and multi-unit anti-starvation coalescing.
When `Experimenter` is omitted, entries use `mode="external"` and wait for operator reports
relayed via the Coordinator.
"""

import asyncio
from collections import deque
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Literal

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    extract_quota_errors,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentReport,
    ExperimentReportSubmission,
)
from forersi.workflow_runtimes.exploration_pool import (
    format_seconds,
    read_submission,
)
from forersi.workflow_runtimes.workgroup import Workgroup

from ..agents.experimenter import ExperimenterAgent
from ..checkpoint import (
    DefaultWorkflowCheckpoint,
    EvaluationMode,
    ExperimenterGroupCheckpoint,
    ExperimentQueueHint,
    InterruptedRunCheckpoint,
    QueuePriority,
)
from .experiment_leases import (
    cleanup_blocked_units,
    clear_member_deferrals,
    describe_member_runs,
    describe_member_warm_state,
    describe_peer_runs,
    detach_member_warm_ownership,
    free_units,
    free_units_excluding,
    interrupted_item_units,
    member_leased_units,
    member_warm_affinity,
    ordered_waiting_ids,
    queued_experiment_summaries,
    record_fast_lane_dispatch,
    record_unit_warm_state,
    resolve_queue_blocker,
    resource_assignments,
    reusable_member_units,
    unblock_satisfied_deferrals,
    unit_warm_level,
    validate_lease_units,
)
from .experiment_recovery import (
    adopt_interrupted_runs,
    discard_experimenter_member,
    failover_exhausted_experimenter,
    record_fast_shutdown_interruption,
    recover_transient_experimenter,
    requeue_saved_experiment,
    restore_from_checkpoint,
    settle_abandoned_member_affinities,
    settle_failed_member_runs,
    snapshot_interrupted_runs,
)
from .experiment_tracking import (
    DEFAULT_CHECK_INTERVAL_SECONDS,
    MAX_CHECK_INTERVAL_SECONDS,
    MIN_CHECK_INTERVAL_SECONDS,
    MIN_OVERRUN_CHECK_SECONDS,
    PID_POLL_INTERVAL_SECONDS,
    PID_STALL_CHECK_INTERVAL_SECONDS,
    ExperimentEntry,
    MemberCapacityMode,
    RunningExperiment,
    UnitWarmState,
    derive_resource_units,
    is_tracked_pid_running,
    tracked_pid_create_time,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision, TaskSubmission

    from ..workflow import DefaultWorkflow

CONTINUOUS_PIPELINE_RESET_TOKENS = 180_000
EXPERIMENTS_WORKGROUP_NAME = "experiments"

type ExperimentTrackingState = Literal["running", "waiting_for_capacity"]


class ExperimentSubflow:
    """Own resident Experimenters and the cohesive `entries` table of queued/active experiments.

    Subflow lifecycle:
        [first task / quota or resource revision]
            --> drain active launch/check turns --> `prepare_experiment_team`
                --> await `initial_reference_resolved` --> `resize_team` (seed `experiment_runbook.md`
                    once when absent; start zero-context resident Experimenters) --> `adopt_interrupted_runs`
        [idle Experimenter between turns]
            --> Priority 1: `check_member_experiments` (PID exited or `next_check_at` elapsed)
            --> Priority 2: capacity-aware `measure_exploration_items` (`#0` first, anti-starvation FIFO)
                +-- `submit_experiment_report`  --> release lease to shared pool & resolve Future
                +-- `track_experiment(running)` --> keep lease in `entry.running`; free turn
                +-- `track_experiment(waiting_for_capacity)` --> return lease to pool & coalesce units
    """

    def __init__(self, workflow: "DefaultWorkflow", workspace_id: str) -> None:
        """Initialize shared resource pool, cohesive `entries` map, and Experimenter roster."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.exploration_pool = workflow.exploration_pool

        # Single source of truth for every queued, launching, running, or cleanup-held experiment.
        self.entries: dict[str, ExperimentEntry] = {}
        self.restored_pins: dict[str, InterruptedRunCheckpoint] = {}
        self.restored_hints: dict[str, ExperimentQueueHint] = {}

        self.resource_units: dict[str, str] = {}
        self.unit_warm_states: dict[str, UnitWarmState] = {}
        self.members: list[ExperimenterAgent] = []
        self.dormant_members: list[ExperimenterAgent] = []
        self.busy_members: set[ExperimenterAgent] = set()
        self.member_capacity: dict[ExperimenterAgent, MemberCapacityMode] = {}
        self.saved_experimenter_groups: deque[ExperimenterGroupCheckpoint] = deque()

        self.pending_team_revision: TaskRevision | None = None
        self.starting_groups: set[asyncio.Task[object]] = set()
        self.runbook_study_attempted = False
        self.consecutive_team_failures = 0
        self.consecutive_experiment_failures = 0
        self.dispatch_requested = asyncio.Event()
        self.tracking_changed = asyncio.Event()

    async def run(self) -> None:
        """Coordinate team sizing, background-run reminders, and shared-pool dispatch until stop.

        Called by `DefaultWorkflow.run_workflow`.

        Dispatch loop:
            [if lazy resume now has runnable work] --> schedule `pending_team_revision`
            [if `pending_team_revision` and drained] --> launch `prepare_experiment_team`
                --> [if 100% idle pool] clear stale `deferred_by`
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
                        current_task = self.workflow.task.current_task
                        if (
                            current_task is not None
                            and self.pending_team_revision is None
                            and not self.members
                            and not self.starting_groups
                            and self.has_runnable_team_work()
                            and any(
                                alloc.quota != 0
                                for alloc in current_task.task_submission.agent_team.roles.get(
                                    ExperimenterAgent.role_name, ()
                                )
                            )
                        ):
                            self.pending_team_revision = current_task

                        revision = self.pending_team_revision
                        has_active = any(e.is_active_assignment for e in self.entries.values())
                        can_prepare_team = (
                            revision is not None
                            and (preparation is None or preparation.done())
                            and not has_active
                            and not self.busy_members
                        )
                        if can_prepare_team:
                            assert revision is not None
                            preparation = tasks.create_task(self.prepare_experiment_team(revision))
                            preparation.add_done_callback(lambda _: self.dispatch_requested.set())

                        has_cleanup = any(
                            e.mode == "team" and e.phase == "cleanup_pending"
                            for e in self.entries.values()
                        )
                        if not has_active and not has_cleanup and not self.busy_members:
                            for entry in self.entries.values():
                                entry.deferred_by.clear()

                        # Invariant: Even while new measurement claims are paused for a team resize,
                        # idle Experimenters still check draining background runs.
                        if self.can_start_measurements or has_active:
                            self.dispatch_to_idle_experimenters(tasks)

                        blocker = resolve_queue_blocker(self)
                        self.exploration_pool.set_experiment_blocker(
                            blocker, set(self.unassigned_waiting_ids)
                        )
                        await self.dispatch_requested.wait()
                finally:
                    watcher.cancel()
        finally:
            self.exploration_pool.set_experiment_blocker(None, set())
            if self.workflow.is_resumable_shutdown:
                changed = False
                for item_id, entry in tuple(self.entries.items()):
                    if entry.deferred_by:
                        entry.deferred_by.clear()
                        changed = True
                    if entry.phase == "running":
                        record_fast_shutdown_interruption(self, item_id)
                        changed = True
                if changed:
                    self.workflow.save_checkpoint()

    # ------------------------------------------------------------------
    # Team sizing and MCP lease / capacity controls
    # ------------------------------------------------------------------

    async def prepare_experiment_team(self, revision: "TaskRevision") -> None:
        """Size the resident Experimenter pool and refresh `resource_units` for `revision`.

        Team preparation flow:
            refresh `resource_units` & prune obsolete unit IDs from active/cleanup leases
                --> `resize_team` (retire surplus/failed, seed & start up to `team_size`)
                --> `adopt_interrupted_runs` (re-attach live PIDs & pin interrupted leases)
                --> clear `deferred_by` & `pending_team_revision` --> wake dispatch
        """
        if self.workflow.task.should_stop:
            return
        self.resource_units = derive_resource_units(revision.task_submission)
        for entry in self.entries.values():
            if entry.leased_units:
                entry.leased_units = tuple(
                    unit for unit in entry.leased_units if unit in self.resource_units
                )

        enabled = revision.task_submission.agent_team.roles.get(ExperimenterAgent.role_name)
        if enabled:
            for entry in self.entries.values():
                if entry.mode == "external" and entry.phase == "queued":
                    entry.mode = "team"
        quota = (
            self.workflow.agent_scheduler.max_concurrent_workgroups((ExperimenterAgent,))
            if enabled
            else 0
        )
        team_size = len(self.resource_units) if quota == "unlimited" else quota
        if team_size > 0 and not self.workflow.initial_reference_resolved.is_set():
            await self.workflow.initial_reference_resolved.wait()
            if self.workflow.task.should_stop or self.pending_team_revision is not revision:
                return
        try:
            await self.resize_team(revision, team_size)
            if self.workflow.task.should_stop or self.pending_team_revision is not revision:
                return
            adopt_interrupted_runs(self)
            for member in tuple(self.members):
                if member.state == AgentState.FAILED:
                    settle_failed_member_runs(self, member)
            if self.pending_team_revision is revision:
                has_failed_member = any(
                    member.state == AgentState.FAILED for member in self.members
                )
                if (
                    has_failed_member
                    and self.consecutive_team_failures < self.workflow.config.max_attempts
                ):
                    self.consecutive_team_failures += 1
                    self.pending_team_revision = self.workflow.task.current_task
                    self.dispatch_requested.set()
                    return
                if has_failed_member:
                    raise AgentTransientTurnError("Experimenter startup failed repeatedly.")
                self.consecutive_team_failures = 0
                for entry in self.entries.values():
                    entry.deferred_by.clear()
                self.pending_team_revision = None
                self.workflow.save_checkpoint()
                self.dispatch_requested.set()
                if hasattr(self.workflow, "exploration"):
                    self.workflow.exploration.wake_dispatcher()
        except AgentTransientTurnError:
            if self.consecutive_team_failures < self.workflow.config.max_attempts:
                self.consecutive_team_failures += 1
                self.pending_team_revision = self.workflow.task.current_task
                self.dispatch_requested.set()
                return
            self.workflow.shutting_down = True
            raise
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise

    async def resize_team(self, revision: "TaskRevision", team_size: int) -> None:
        """Park surplus Experimenters dormant (keeping panes open), discard failed ones, and scale up to `team_size`."""
        scheduler = self.workflow.agent_scheduler
        while self.pending_team_revision is revision:
            retiring = scheduler.select_agent_to_retire(self.members, capacity=team_size)
            if retiring is None:
                break
            cfg = retiring.agent_runtime.agent_config
            model_exhausted = (
                canonical_harness_name(cfg.harness),
                cfg.model,
            ) in scheduler.exhausted_models
            if retiring.state == AgentState.FAILED or model_exhausted:
                await discard_experimenter_member(self, retiring)
            else:
                await retiring.park_in_place()
                if retiring not in self.dormant_members:
                    self.dormant_members.append(retiring)
                self.members.remove(retiring)
                self.member_capacity.pop(retiring, None)
                detach_member_warm_ownership(self, retiring)
                clear_member_deferrals(self, retiring)
            settle_abandoned_member_affinities(
                self, retiring, "Experimenter retired before resuming interrupted measurement."
            )
            self.workflow.save_checkpoint()

        while (
            len(self.members) < team_size
            and self.pending_team_revision is revision
            and not self.workflow.task.should_stop
        ):
            # Reactivate dormant members or seed `experiment_runbook.md` on one member first;
            # once the runbook is ready, launch remaining resident Experimenters concurrently.
            need_serial_step = bool(self.dormant_members) or (
                not self.workflow.has_experiment_runbook() and not self.runbook_study_attempted
            )
            batch_size = 1 if need_serial_step else (team_size - len(self.members))
            outcomes = await asyncio.gather(
                *(self.start_experimenter() for _ in range(batch_size)),
                return_exceptions=True,
            )
            started_any = False
            quota_exhausted: list[AgentQuotaExhaustedError] = []
            cancelled_error: asyncio.CancelledError | None = None
            fatal_error: BaseException | None = None
            for outcome in outcomes:
                if isinstance(outcome, asyncio.CancelledError):
                    if cancelled_error is None:
                        cancelled_error = outcome
                elif isinstance(outcome, BaseException):
                    if q_errs := extract_quota_errors(outcome):
                        quota_exhausted.extend(q_errs)
                    elif fatal_error is None:
                        fatal_error = outcome
                elif outcome is not None:
                    self.members.append(outcome)
                    started_any = True
            if started_any:
                self.workflow.save_checkpoint()
            if cancelled_error is not None:
                raise cancelled_error
            if fatal_error is not None:
                raise fatal_error
            if quota_exhausted:
                recovered = [
                    await self.workflow.agent_scheduler.report_quota_exhausted(item.agent)
                    for item in quota_exhausted
                    if item.agent is not None
                ]
                if recovered and all(recovered):
                    updated_quota = self.workflow.agent_scheduler.max_concurrent_workgroups(
                        (ExperimenterAgent,)
                    )
                    team_size = (
                        len(self.resource_units)
                        if updated_quota == "unlimited"
                        else updated_quota
                    )
                    logger.warning(
                        "Model quota exhausted while starting Experimenter; failing over to remaining healthy model slots: {}",
                        quota_exhausted[0],
                    )
                    continue
                raise quota_exhausted[0]
            if not started_any:
                return

    def can_expand_member_lease(self, member: ExperimenterAgent) -> bool:
        """Return True during initial launch/check/reactive turns, False on settle-only retries."""
        if member not in self.busy_members:
            return False
        calls = member.active_step_calls
        return calls is None or (calls.step != "settle_experiments" and calls.attempt_number == 1)

    def set_member_resources(
        self,
        member: ExperimenterAgent,
        resource_ids: list[str],
        reason: str,
        *,
        exploration_id: str | None = None,
    ) -> dict[str, object]:
        """Atomically expand, shrink, or swap the resource lease for an active experiment (`set_experiment_resources`)."""
        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        if member not in self.members or member.state in (AgentState.RETIRED, AgentState.FAILED):
            raise ValueError("Only active resident Experimenters may lease measurement resources.")
        has_active = any(e.is_active_assignment for e in self.entries.values())
        if not self.can_start_measurements and not has_active:
            raise ValueError("Resource lease changes are paused while the team resizes.")
        if not self.can_expand_member_lease(member):
            raise ValueError(
                "Adjust experiment resource leases during the initial launch or status-check turn."
            )

        target_id = self.resolve_owned_experiment_id(member, exploration_id)
        entry = self.entries[target_id]
        requested = validate_lease_units(
            self, member, target_id, resource_ids, allow_new_free_units=True
        )
        prior_units = entry.leased_units
        entry.leased_units = requested
        if entry.phase == "running" and entry.running is not None:
            added_units = set(requested) - set(prior_units)
            if added_units:
                target_item = self.exploration_pool.get(target_id)
                record_unit_warm_state(
                    self,
                    added_units,
                    owner=member,
                    item_id=target_id,
                    parent_ids=target_item.parent_exploration_ids,
                    note=entry.running.note or reason,
                )

        notice = f"{member.get_full_name()} leased {', '.join(requested)} for item {target_id}. {reason}"
        self.exploration_pool.append_record(target_id, f"\n{notice}\n")
        if set(prior_units) - set(requested):
            unblock_satisfied_deferrals(self, released_owner=member)
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()
        return {
            "exploration_id": target_id,
            "leased_resources": list(requested),
            "free_resources": list(free_units(self)),
            "active_leases": resource_assignments(self),
        }

    def set_member_capacity(
        self,
        member: ExperimenterAgent,
        accept_additional: bool,
        reason: str,
        *,
        pause_member: bool = False,
    ) -> dict[str, object]:
        """Record an Experimenter's leased-unit multiplexing opt-in or host-saturation pause."""
        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        if member not in self.members or member.state in (AgentState.RETIRED, AgentState.FAILED):
            raise ValueError("Only active resident Experimenters may update capacity.")
        if accept_additional and pause_member:
            raise ValueError("Cannot set both accept_additional=True and pause_member=True.")

        has_active_load = any(
            e.is_active_assignment and e.owner is member for e in self.entries.values()
        )
        if accept_additional:
            self.member_capacity[member] = "multiplex_once"
            clear_member_deferrals(self, member)
        elif pause_member and has_active_load:
            self.member_capacity[member] = "paused"
        else:
            self.member_capacity.pop(member, None)

        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()
        mode = self.member_capacity.get(member, "normal")
        return {
            "accept_additional": mode == "multiplex_once",
            "new_dispatches_paused": mode == "paused",
            "reason": reason,
            "free_resources": list(free_units(self)),
            "queued_count": len(self.unassigned_waiting_ids),
        }

    def request_team_update(
        self,
        previous: "TaskRevision | None",
        revision: "TaskRevision",
    ) -> None:
        """Schedule team resizing and pool refresh when `submit_task` changes quotas or `experiment_resources`."""
        submission = revision.task_submission
        has_failed = any(member.state == AgentState.FAILED for member in self.members)
        if previous is not None and not has_failed:
            previous_submission = previous.task_submission
            role = ExperimenterAgent.role_name
            same_roles = (
                submission.agent_team.roles.get(role)
                == previous_submission.agent_team.roles.get(role)
            )
            same_resources = (
                submission.constraints.resources.experiment_resources
                == previous_submission.constraints.resources.experiment_resources
            )
            if same_roles and same_resources:
                return
        self.consecutive_team_failures = 0
        self.pending_team_revision = revision
        for launch_task in tuple(self.starting_groups):
            launch_task.cancel()
        self.starting_groups.clear()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()

    def validate_execution_mode(self, submission: "TaskSubmission") -> None:
        """Reject removing `Experimenter` from `agent_team.roles` while team entries remain unsettled."""
        team_measures = submission.agent_team.roles.get(ExperimenterAgent.role_name)
        if not team_measures and any(e.mode == "team" for e in self.entries.values()):
            raise ValueError(
                "Finish the team measurements before switching to external execution. "
                "Set the Experimenter quota to zero to pause new starts."
            )

    # ------------------------------------------------------------------
    # Experiment queueing, capacity-aware dispatch, and completion
    # ------------------------------------------------------------------

    def queue_exploration_item_for_experiment(
        self,
        exploration_item_id: str,
        *,
        priority: QueuePriority | None = None,
        evaluation_mode: EvaluationMode | None = None,
    ) -> asyncio.Future[str] | None:
        """Enqueue an approved exploration item for measurement and return its completion `Future`.

        Called by `ExplorationSubflow.implement_and_review_item`.

        Routing flow:
            `Experimenter` role present --> `ExperimentEntry(mode='team', phase='queued')`
            `Experimenter` role omitted --> `ExperimentEntry(mode='external', phase='queued')`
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
            or not exploration_item.experiment_spec
        ):
            raise ValueError(f"Exploration item {exploration_item_id} has no runnable experiment.")

        revision = self.workflow.task.current_task
        assert revision is not None
        team_measures = bool(
            revision.task_submission.agent_team.roles.get(ExperimenterAgent.role_name)
        )
        owner_label = "Experimenter queue" if team_measures else "External operator"
        units_line = (
            f"Required resource units: {exploration_item.required_units}\n\n"
            if exploration_item.required_units > 1
            else ""
        )
        record = (
            f"\n## Experiment\n\nAssigned to: {owner_label}\n\n{units_line}"
            f"Working directory: `{exploration_item.code_workspace_path}`\n\n"
            f"{exploration_item.experiment_spec}\n"
        )
        if not team_measures:
            path = self.exploration_pool.item_file(
                exploration_item_id,
                EXPERIMENT_REPORT_FILENAME,
                name=exploration_item.name,
            )
            md_path = path.with_name(EXPERIMENT_REPORT_MARKDOWN_FILENAME)
            record += f"\nExternal report Markdown: `{md_path}`\nExternal report file: `{path}`\n"
        self.exploration_pool.update(
            exploration_item_id,
            status="queued_for_experiment",
            record_entry=record,
        )
        completion: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        entry = ExperimentEntry(
            exploration_id=exploration_item_id,
            completion=completion,
            mode="team" if team_measures else "external",
            hint=ExperimentQueueHint(
                priority=priority or "normal",
                evaluation_mode=evaluation_mode,
            ),
        )
        if team_measures and exploration_item_id == BASELINE_ID:
            self.entries = {exploration_item_id: entry, **self.entries}
        else:
            self.entries[exploration_item_id] = entry
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        return completion

    async def watch_running_experiments(self) -> None:
        """Poll tracked local PIDs and reminder timers, waking idle owners when runs become due."""
        while not self.workflow.task.should_stop:
            self.tracking_changed.clear()
            running_entries = [
                entry
                for entry in self.entries.values()
                if entry.phase == "running" and entry.running is not None
            ]
            if not running_entries:
                await self.tracking_changed.wait()
                continue

            now = monotonic()
            next_wakeup: float | None = None
            for entry in running_entries:
                run = entry.running
                if run is None:
                    continue
                artifacts_dir, estimated_seconds = self.item_artifacts_and_estimate(
                    entry.exploration_id
                )
                run.refresh_pid(
                    now,
                    artifacts_dir=artifacts_dir,
                    estimated_seconds=estimated_seconds,
                )
                if run.pid_exited or now >= run.next_check_at:
                    if entry.owner in self.busy_members:
                        continue
                    self.dispatch_requested.set()
                    wake_at = now + 1.0
                else:
                    wake_at = run.next_check_at
                    if estimated_seconds is not None and not run.overrun_woken:
                        overrun_at = run.started_at + max(
                            float(estimated_seconds) * 1.25,
                            float(estimated_seconds) + MIN_OVERRUN_CHECK_SECONDS,
                        )
                        wake_at = min(wake_at, overrun_at)
                    if (run.pid is not None and not run.pid_exited) or not run.report_ready_woken:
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
        """Dispatch due background checks or capacity-matched FIFO batches across idle Experimenters.

        Priority & anti-starvation scheduling:
            1. `check_member_experiments`  — tracked PID exited or `next_check_at` elapsed
            2. `measure_exploration_items` — queue-order matching across idle Experimenters
               (spreading items evenly across lightest-loaded members and batching multiple
               free-unit items onto the same turn when free units exceed idle Experimenters),
               while reserving `free_units` for waiting multi-unit items whenever draining
               active runs can satisfy their `required_units`
        """
        idle_entries = [
            (len(self.member_running_ids(member)), index, member)
            for index, member in enumerate(self.members)
            if member not in self.busy_members
            and member.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        idle_entries.sort(key=lambda row: (row[0], row[1]))

        available_members: list[ExperimenterAgent] = []
        member_order: dict[ExperimenterAgent, int] = {}
        for _, index, member in idle_entries:
            if self.workflow.task.should_stop:
                return
            if due_ids := self.due_running_ids(member):
                self.busy_members.add(member)
                tasks.create_task(self.check_member_experiments(member, due_ids))
                continue
            if self.can_start_measurements:
                available_members.append(member)
                member_order[member] = index

        if not available_members or not self.resource_units:
            return

        total_units = len(self.resource_units)
        healthy_pool_size = total_units - len(cleanup_blocked_units(self))
        active_non_cleanup = sum(1 for e in self.entries.values() if e.is_active_assignment)
        reserved_free_count = 0
        batches: dict[ExperimenterAgent, list[str]] = {}
        now = monotonic()
        considered: set[str] = set()

        while available_members and not self.workflow.task.should_stop:
            free = free_units(self)
            usable_free = free[reserved_free_count:] if reserved_free_count < len(free) else ()
            item_id = next(
                (
                    cid
                    for cid in ordered_waiting_ids(
                        self,
                        active_warm_members=available_members,
                        free_pool=usable_free,
                        now=now,
                    )
                    if cid not in considered
                ),
                None,
            )
            if item_id is None:
                break
            considered.add(item_id)
            entry = self.entries[item_id]
            item = self.exploration_pool.get(item_id)
            raw_need = max(1, item.required_units)
            needed = 1 if raw_need > total_units else raw_need

            ordered_candidates = sorted(
                available_members,
                key=lambda m: (
                    -member_warm_affinity(self, item, m, usable_free, now),
                    len(self.member_running_ids(m)) + len(batches.get(m, ())),
                    member_order[m],
                ),
            )
            matched_member: ExperimenterAgent | None = None
            initial_lease: tuple[str, ...] = ()
            used_multiplex = False
            free_set = set(usable_free)
            warm_free_entries = sorted(
                (-lvl, idx, unit)
                for idx, unit in enumerate(usable_free)
                if (lvl := unit_warm_level(self, item, unit, free_set, now)) >= 1
            )
            preferred_warm = tuple(unit for _, _, unit in warm_free_entries)
            for member in ordered_candidates:
                if member in entry.deferred_by:
                    continue
                if not self.accepts_experiment_member(entry, member):
                    continue
                existing_batch = batches.get(member, ())
                if existing_batch and (
                    item_id == BASELINE_ID or BASELINE_ID in existing_batch
                ):
                    continue
                cap_mode = self.member_capacity.get(member, "normal")
                has_existing_load = bool(self.member_running_ids(member)) or bool(existing_batch)
                if (
                    cap_mode == "paused"
                    and has_existing_load
                    and entry.resume_pin is None
                ):
                    continue
                pinned_for_item = interrupted_item_units(self, item_id, member)
                member_warm = tuple(
                    unit
                    for unit in preferred_warm
                    if (st := self.unit_warm_states.get(unit)) is not None and st.owner is member
                )
                combined_free = tuple(
                    dict.fromkeys((*pinned_for_item, *member_warm, *preferred_warm, *usable_free))
                )
                if len(combined_free) >= needed:
                    matched_member = member
                    initial_lease = combined_free[:needed]
                    break
                # Multiplex onto a member's already-leased units ONLY when the Experimenter
                # proactively advertised headroom via `set_experiment_capacity(accept_additional=True)`,
                # has no unstarted batch item queued in this wave, and no earlier multi-unit item
                # is coalescing units (`reserved_free_count == 0`).
                if (
                    needed == 1
                    and not existing_batch
                    and reserved_free_count == 0
                    and cap_mode == "multiplex_once"
                ):
                    own_units = reusable_member_units(self, member)
                    accessible = tuple(dict.fromkeys((*combined_free, *own_units)))
                    if accessible:
                        matched_member = member
                        initial_lease = accessible[:1]
                        used_multiplex = True
                        break

            if matched_member is not None:
                record_fast_lane_dispatch(self, item_id)
                if self.member_capacity.get(matched_member) == "multiplex_once":
                    self.member_capacity.pop(matched_member, None)
                if used_multiplex:
                    available_members.remove(matched_member)
                entry.assign_launch(matched_member, initial_lease, monotonic())
                batches.setdefault(matched_member, []).append(item_id)
                active_non_cleanup += 1
            elif (
                needed > len(usable_free)
                and needed <= healthy_pool_size
                and active_non_cleanup > 0
            ):
                # Reserve currently free units so active runs drain into a full multi-unit grant
                # instead of letting trailing 1-unit items starve `item_id`.
                reserved_free_count = min(len(free), reserved_free_count + needed)

        if not batches:
            return
        for member, item_ids in batches.items():
            self.busy_members.add(member)
            tasks.create_task(self.measure_exploration_items(member, tuple(item_ids)))
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()

    async def measure_exploration_items(
        self,
        member: ExperimenterAgent,
        exploration_item_ids: tuple[str, ...],
    ) -> None:
        """Start or complete one or more concurrently assigned items on `member`.

        Measurement turn lifecycle:
            record initial shared-pool leases & `status="experimenting"` --> `member.run_experiments`
                +-- `submit_experiment_report`  --> lease released to shared pool in `finish_measurement`
                +-- `track_experiment(running)` --> lease retained in `entry.running` for watcher
                +-- `track_experiment(waiting_for_capacity)` --> lease returned to shared pool
                +-- unsettled / error / cancel  --> resumable on fast shutdown, else `cleanup_pending`
        """
        failure_reason: str | None = None
        member.turn_settled_ids.clear()
        try:
            if not self.can_start_measurements:
                for item_id in exploration_item_ids:
                    entry = self.entries.get(item_id)
                    if entry is not None and entry.phase == "launching" and entry.owner is member:
                        entry.cancel_unstarted_launch()
                return
            free = free_units(self)
            assignments: list[tuple[str, str]] = []
            for item_id in exploration_item_ids:
                leased = self.entries[item_id].leased_units
                assert leased
                grant = (
                    f"Leased for item {item_id}: {', '.join(leased)} "
                    f"(free shared pool: {', '.join(free) or 'none'})."
                )
                record_note = (
                    f"{member.get_full_name()} leased {', '.join(leased)} for item {item_id}."
                )
                self.exploration_pool.update(
                    item_id,
                    status="experimenting",
                    experimenter_name=member.agent_name,
                    experiment_summary=None,
                    record_entry=f"\n{record_note}\n",
                )
                assignments.append((item_id, grant))
            self.workflow.save_checkpoint()
            if (
                self.workflow.has_experiment_runbook()
                and not member.agent_runtime.has_active_foreground_work()
                and not member.agent_runtime.awaiting_background_tasks
            ):
                running_ids = self.member_running_ids(member)
                if not running_ids:
                    await member.reset_conversation_if_bloated()
                elif all(
                    (run := self.entries[rid].running) is not None and run.pid is not None
                    for rid in running_ids
                    if rid in self.entries
                ):
                    await member.reset_conversation_if_bloated(
                        max_prompt_tokens=CONTINUOUS_PIPELINE_RESET_TOKENS,
                        continuous=True,
                    )
            failure_reason = await member.run_experiments(assignments)
            self.consecutive_team_failures = 0
        except AgentQuotaExhaustedError as error:
            await failover_exhausted_experimenter(self, member, error)
        except AgentTransientTurnError as error:
            await recover_transient_experimenter(self, member, error)
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        finally:
            self.busy_members.discard(member)
            for item_id in exploration_item_ids:
                entry = self.entries.get(item_id)
                if entry is not None and entry.phase == "launching" and entry.owner is member:
                    if self.workflow.is_resumable_shutdown:
                        record_fast_shutdown_interruption(self, item_id, fallback_owner=member)
                    else:
                        self.finish_measurement(
                            item_id,
                            member.unsettled_report(failure_reason or "Measurement interrupted."),
                        )
            settle_failed_member_runs(self, member)
            self.workflow.save_checkpoint()
            if not self.workflow.shutting_down:
                self.dispatch_requested.set()

    async def check_member_experiments(
        self,
        member: ExperimenterAgent,
        due_ids: tuple[str, ...],
    ) -> None:
        """Run a status-check turn on `member` for due or exited background experiments."""
        failure_reason: str | None = None
        member.turn_settled_ids.clear()
        try:
            if not self.workflow.task.should_stop:
                failure_reason = await member.check_experiments(due_ids)
                self.consecutive_team_failures = 0
        except AgentQuotaExhaustedError as error:
            await failover_exhausted_experimenter(self, member, error)
        except AgentTransientTurnError as error:
            await recover_transient_experimenter(self, member, error)
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        finally:
            self.busy_members.discard(member)
            for item_id in due_ids:
                entry = self.entries.get(item_id)
                if (
                    entry is not None
                    and entry.phase == "running"
                    and entry.owner is member
                    and item_id not in member.turn_settled_ids
                ):
                    if self.workflow.is_resumable_shutdown:
                        record_fast_shutdown_interruption(self, item_id, fallback_owner=member)
                    else:
                        self.finish_measurement(
                            item_id,
                            member.unsettled_report(
                                failure_reason or "Experiment status check did not settle."
                            ),
                        )
            settle_failed_member_runs(self, member)
            self.workflow.save_checkpoint()
            if not self.workflow.shutting_down:
                self.dispatch_requested.set()

    def track_member_experiment(
        self,
        member: ExperimenterAgent,
        exploration_id: str,
        state: ExperimentTrackingState,
        note: str,
        *,
        experiment_commands: list[str] | None = None,
        estimated_seconds: int | None = None,
        pid: int | None = None,
        check_after_seconds: float | None = None,
        resource_ids: list[str] | None = None,
        required_units: int | None = None,
    ) -> dict[str, object]:
        """Register background execution or team-wide capacity deferral (`track_experiment` MCP tool)."""
        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        entry = self.entries.get(exploration_id)
        if entry is None or not entry.is_active_assignment or entry.owner is not member:
            raise ValueError(
                f"Exploration item {exploration_id!r} is not an active unsettled assignment on your session."
            )

        if state == "waiting_for_capacity":
            return self.defer_member_experiment(
                member, entry, note, required_units=required_units
            )

        item = self.exploration_pool.get(exploration_id)
        existing = entry.running
        resolved_commands = (
            experiment_commands if experiment_commands is not None else item.experiment_commands
        )
        resolved_estimate = (
            estimated_seconds if estimated_seconds is not None else item.estimated_seconds
        )
        if existing is None and not resolved_commands:
            raise ValueError(
                "Supply non-empty experiment_commands (the concrete command(s) launched for this run) "
                "when tracking state='running'."
            )

        if pid is not None and pid < 0:
            raise ValueError(
                "pid must be a positive OS process ID (or 0 / omitted when no local PID applies)."
            )
        tracked_pid: int | None = None
        pid_created_at: float | None = None
        pid_exited = False
        if pid is not None and pid > 0:
            tracked_pid = pid
            pid_created_at = tracked_pid_create_time(pid)
            pid_exited = not is_tracked_pid_running(pid, pid_created_at)
        elif pid is None and existing is not None and existing.pid is not None:
            previous_pid_exited = existing.pid_exited or not is_tracked_pid_running(
                existing.pid,
                existing.pid_created_at,
            )
            if not previous_pid_exited:
                tracked_pid = existing.pid
                pid_created_at = existing.pid_created_at

        now = monotonic()
        started_at = existing.started_at if existing is not None else now
        remaining_estimate = (
            max(0.0, resolved_estimate - (now - started_at))
            if resolved_estimate is not None
            else None
        )

        # Stage: When a local wrapper PID is tracked (`watch_running_experiments` polls OS exit every
        # 2s and samples process-tree/artifact activity every 15s), bound the fallback reminder to
        # the estimate overrun horizon (or `PID_STALL_CHECK_INTERVAL_SECONDS` when unestimated)
        # unless the Experimenter explicitly requested `check_after_seconds`.
        if check_after_seconds is not None:
            interval = max(
                MIN_CHECK_INTERVAL_SECONDS,
                min(MAX_CHECK_INTERVAL_SECONDS, float(check_after_seconds)),
            )
        elif tracked_pid is not None:
            if remaining_estimate is not None:
                interval = min(
                    MAX_CHECK_INTERVAL_SECONDS,
                    max(MIN_OVERRUN_CHECK_SECONDS, remaining_estimate * 1.25 + 30.0),
                )
            else:
                interval = PID_STALL_CHECK_INTERVAL_SECONDS
        else:
            interval = DEFAULT_CHECK_INTERVAL_SECONDS

        next_check_at = now if pid_exited else now + interval
        current_lease = entry.leased_units
        if resource_ids is not None:
            leased_units = validate_lease_units(
                self,
                member,
                exploration_id,
                resource_ids,
                allow_new_free_units=self.can_expand_member_lease(member),
            )
        else:
            leased_units = tuple(unit for unit in current_lease if unit in self.resource_units)
            if not leased_units:
                raise ValueError(
                    "Lease at least one resource unit with set_experiment_resources before tracking a running experiment."
                )

        same_pid = (
            existing is not None and tracked_pid is not None and tracked_pid == existing.pid
        )
        overrun_deadline = (
            started_at
            + max(
                float(resolved_estimate) * 1.25,
                float(resolved_estimate) + MIN_OVERRUN_CHECK_SECONDS,
            )
            if resolved_estimate is not None
            else None
        )
        entry.start_running(
            member,
            leased_units,
            RunningExperiment(
                started_at=started_at,
                next_check_at=next_check_at,
                note=note,
                pid=tracked_pid,
                pid_created_at=pid_created_at,
                pid_exited=pid_exited,
                last_sampled_at=existing.last_sampled_at if same_pid else 0.0,
                last_activity_at=now,
                last_activity_signature=existing.last_activity_signature if same_pid else None,
                stall_wake_count=existing.stall_wake_count if same_pid else 0,
                overrun_woken=overrun_deadline is not None and now >= overrun_deadline,
                wake_reason="pid_exited" if pid_exited else None,
            ),
        )
        if set(current_lease) - set(leased_units):
            unblock_satisfied_deferrals(self, released_owner=member)

        record_entry = None
        commands_changed = resolved_commands != item.experiment_commands
        if (
            existing is None
            or existing.note != note
            or current_lease != leased_units
            or commands_changed
        ):
            stamp = datetime.now(UTC).astimezone().strftime("%H:%M:%S")
            pid_suffix = f" (PID {tracked_pid})" if tracked_pid is not None else ""
            units_text = ", ".join(leased_units)
            est_suffix = (
                f" (est. {format_seconds(resolved_estimate)})"
                if resolved_estimate is not None
                else ""
            )
            entry_lines = [
                f"\n- [{stamp}] Running on {member.get_full_name()} [{units_text}]{est_suffix}{pid_suffix}: {note}"
            ]
            if commands_changed:
                cmd_block = "\n".join(resolved_commands)
                entry_lines.append(f"\n```sh\n{cmd_block}\n```")
            record_entry = "\n".join(entry_lines) + "\n"
        record_unit_warm_state(
            self,
            leased_units,
            owner=member,
            item_id=exploration_id,
            parent_ids=item.parent_exploration_ids,
            note=note,
            now=now,
        )
        self.exploration_pool.update(
            exploration_id,
            status="experimenting",
            experiment_commands=resolved_commands,
            estimated_seconds=resolved_estimate,
            experiment_summary=None,
            record_entry=record_entry,
        )
        member.turn_settled_ids.add(exploration_id)
        self.workflow.save_checkpoint()
        self.tracking_changed.set()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()
        result: dict[str, object] = {
            "exploration_id": exploration_id,
            "state": "running",
            "leased_resources": list(leased_units),
            "free_resources": list(free_units(self)),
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

    def defer_member_experiment(
        self,
        member: ExperimenterAgent,
        entry: ExperimentEntry,
        note: str,
        *,
        required_units: int | None = None,
    ) -> dict[str, object]:
        """Return an unstarted experiment's pre-lease to the shared pool and wait for capacity."""
        exploration_id = entry.exploration_id
        if entry.phase == "running":
            raise ValueError(
                f"Experiment {exploration_id!r} is already running in the background; "
                "keep tracking it with state='running' or submit its report."
            )
        total_units = len(self.resource_units)
        if required_units is not None and required_units < 1:
            raise ValueError("required_units must be at least 1.")
        item = self.exploration_pool.get(exploration_id)
        eff_req = required_units if required_units is not None else item.required_units
        if eff_req > total_units:
            raise ValueError(
                f"required_units ({eff_req}) exceeds total configured resource units "
                f"({total_units}: {', '.join(self.resource_units)}). Submit an experiment report "
                "documenting the resource blocker instead of waiting indefinitely."
            )
        other_claiming = any(
            other_id != exploration_id
            and other.mode == "team"
            and (
                other.phase in ("launching", "running", "cleanup_pending")
                or other.resume_pin is not None
            )
            for other_id, other in self.entries.items()
        )
        if not other_claiming:
            raise ValueError(
                f"All configured resource units ({', '.join(self.resource_units)}) are currently free; "
                f"claim the units you need with set_experiment_resources and run item {exploration_id!r} now, "
                "or submit a blocker report."
            )

        prior_pin = entry.defer_to_queue(member)
        if self.member_capacity.get(member) == "multiplex_once":
            self.member_capacity.pop(member, None)
        unit_word = "unit" if eff_req == 1 else "units"
        pool_updates: dict[str, object] = {
            "status": "queued_for_experiment",
            "experiment_summary": None,
            "record_entry": (
                f"\nDeferred by {member.get_full_name()} (waiting for {eff_req} {unit_word}): {note}\n"
            ),
        }
        if eff_req != item.required_units:
            pool_updates["required_units"] = eff_req
        self.exploration_pool.update(exploration_id, **pool_updates)
        member.turn_settled_ids.add(exploration_id)
        if prior_pin is not None and prior_pin.units:
            unblock_satisfied_deferrals(self, exclude_item_id=exploration_id)
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()
        return {
            "exploration_id": exploration_id,
            "state": "waiting_for_capacity",
            "required_units": eff_req,
            "free_resources": list(free_units(self)),
        }

    def list_member_experiments(self, member: ExperimenterAgent) -> dict[str, object]:
        """Return live status of shared free resources, active leases, `member`'s runs, peer runs, and queue."""
        mode = self.member_capacity.get(member, "normal")
        return {
            "your_leased_resources": list(member_leased_units(self, member)),
            "your_warm_state": describe_member_warm_state(self, member),
            "accepting_additional_concurrent": mode == "multiplex_once",
            "new_dispatches_paused": mode == "paused",
            "free_resources": list(free_units(self)),
            "active_leases": resource_assignments(self),
            "active_runs": describe_member_runs(self, member),
            "peer_active_runs": describe_peer_runs(self, member),
            "queued_items": queued_experiment_summaries(self, member),
        }

    def finish_measurement(
        self,
        exploration_item_id: str,
        report: ExperimentReport,
        *,
        cleanup_evidence: str | None = None,
    ) -> None:
        """Persist `report` into `ExplorationPool`, return released leases to the shared pool, and resolve Futures.

        Invariant: When `report.resources_released` is False on a team run, `entry` transitions to
        `phase='cleanup_pending'` keeping `entry.leased_units` locked until `confirm_cleanup` runs.
        """
        entry = self.entries.get(exploration_item_id)
        assert entry is not None, f"Unknown unsettled experiment {exploration_item_id!r}"
        owner = entry.owner
        started_at = entry.started_at
        held_units = entry.claimed_units(self.resource_units)
        had_explicit_units = bool(
            entry.leased_units or (entry.resume_pin is not None and entry.resume_pin.units)
        )
        if entry.running is not None:
            self.tracking_changed.set()

        stop_reason = self.workflow.task.stop_reason
        status = "experimenting"
        if report.resources_released:
            if stop_reason is not None:
                status = "mature" if exploration_item_id == BASELINE_ID else "retired"
            else:
                status = "exploring"
        item = self.exploration_pool.get(exploration_item_id)
        final_commands = report.experiment_commands or item.experiment_commands
        final_estimate = (
            report.estimated_seconds
            if report.estimated_seconds is not None
            else item.estimated_seconds
        )
        measured_seconds = (
            max(0, round(monotonic() - started_at))
            if cleanup_evidence is None and started_at is not None
            else None
        )
        duration_line = (
            f"Measured wall-clock duration: {measured_seconds}s\n\n"
            if measured_seconds is not None
            else ""
        )
        commands_section = (
            "Executed commands:\n\n```sh\n" + "\n".join(final_commands) + "\n```\n\n"
            if cleanup_evidence is None and final_commands and not item.experiment_commands
            else ""
        )
        record = (
            f"\n**Cleanup confirmed:** {cleanup_evidence}\n"
            if cleanup_evidence is not None
            else f"\n**Experiment result:**\n\n{duration_line}{commands_section}{report.text}\n"
        )
        if not report.resources_released:
            record += (
                "\nCleanup unconfirmed. Verify that jobs have stopped and resources "
                "have been released before reusing them.\n"
            )
        duration_fields: dict[str, object] = {
            "experiment_commands": final_commands,
            "estimated_seconds": final_estimate,
        }
        if measured_seconds is not None:
            duration_fields["experiment_duration_seconds"] = measured_seconds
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
            **duration_fields,
        )
        if any(m.status != "failed" for m in report.measurements):
            self.consecutive_experiment_failures = 0
        elif report.measurements and report.resources_released:
            self.consecutive_experiment_failures += 1
            node_failures = self.exploration_pool.archived_attempt_count(exploration_item_id) + 1
            if (
                self.consecutive_experiment_failures >= 3
                and self.consecutive_experiment_failures % 3 == 0
            ):
                self.workflow.request_watchdog_review(
                    f"{self.consecutive_experiment_failures} consecutive experiments recorded only "
                    "failed measurements; audit shared environment, harness, or preflight gaps."
                )
            elif node_failures >= 3 and node_failures % 3 == 0:
                self.workflow.request_watchdog_review(
                    f"Item #{exploration_item_id} failed {node_failures} in-node experiment "
                    "attempts; audit whether repeated preflight or harness bugs are burning compute."
                )

        if not report.resources_released:
            if entry.mode == "team":
                locked = (
                    held_units
                    if had_explicit_units
                    else free_units_excluding(self, exploration_item_id)
                )
                entry.hold_for_cleanup(locked)
            else:
                entry.phase = "cleanup_pending"
            return

        self.entries.pop(exploration_item_id, None)
        if owner is not None:
            mode = self.member_capacity.get(owner)
            if mode == "paused" or (
                mode == "multiplex_once" and not self.member_running_ids(owner)
            ):
                self.member_capacity.pop(owner, None)
            if cleanup_evidence is None:
                all_failed = bool(report.measurements) and all(
                    m.status == "failed" for m in report.measurements
                )
                if all_failed:
                    for unit in held_units:
                        self.unit_warm_states.pop(unit, None)
                else:
                    record_unit_warm_state(
                        self,
                        held_units,
                        owner=owner,
                        item_id=exploration_item_id,
                        parent_ids=item.parent_exploration_ids,
                        note=report.summary or "",
                    )
        unblock_satisfied_deferrals(self, released_owner=owner)
        if not entry.completion.done():
            entry.completion.set_result(exploration_item_id)
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()

    def record_member_report(
        self,
        member: ExperimenterAgent,
        exploration_id: str | None = None,
    ) -> str:
        """Validate `<item>/experiment_report.json` and commit measurement completion (`submit_experiment_report`)."""
        target_id = self.resolve_owned_experiment_id(member, exploration_id)
        report = self.read_experiment_report(target_id)
        self.finish_measurement(target_id, report)
        member.turn_settled_ids.add(target_id)
        return target_id

    def record_external_report(self, exploration_item_id: str) -> None:
        """Accept an operator-written `experiment_report.json` (`relay_experiment_result` MCP tool)."""
        entry = self.entries.get(exploration_item_id)
        if entry is None or entry.mode != "external":
            raise ValueError(
                f"Exploration item {exploration_item_id} is not waiting for an external report."
            )
        report = self.read_experiment_report(exploration_item_id, external=True)
        if not report.resources_released:
            raise ValueError(
                "Confirm that the operator released the resources before relaying the report."
            )
        self.finish_measurement(exploration_item_id, report)

    def confirm_cleanup(self, exploration_item_id: str, evidence: str) -> None:
        """Release a `cleanup_pending` experiment hold (`confirm_experiment_cleanup` MCP tool)."""
        entry = self.entries.get(exploration_item_id)
        if entry is not None:
            item = self.exploration_pool.get(exploration_item_id)
            if item.cleanup_pending:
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
        """Cancel unstarted `queued_for_experiment` items and flag active background runs on task stop."""
        for item_id, entry in tuple(self.entries.items()):
            if entry.phase == "running" and entry.owner is not None:
                note = entry.running.note if entry.running is not None else ""
                self.finish_measurement(
                    item_id,
                    entry.owner.unsettled_report(
                        f"Task stopped while background experiment was running ({note})."
                    ),
                )
        self.tracking_changed.set()

        for item_id, entry in tuple(self.entries.items()):
            item = self.exploration_pool.get(item_id)
            if entry.mode == "external":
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
                continue

            if entry.resume_pin is not None and not item.cleanup_pending:
                saved_run = entry.resume_pin
                if saved_run.units:
                    entry.leased_units = tuple(
                        unit for unit in saved_run.units if unit in self.resource_units
                    )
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
            elif item.status == "queued_for_experiment":
                self.entries.pop(item_id, None)
                entry.completion.cancel()
                self.exploration_pool.append_record(
                    item_id, "\nStopped before measurement started.\n"
                )
                status = "mature" if item_id == BASELINE_ID else "retired"
                self.exploration_pool.update(
                    item_id,
                    status=status,
                    experiment_summary=(
                        None if item.experiment_result is None else item.experiment_summary
                    ),
                    branch_stop_reason=reason,
                )
            else:
                self.exploration_pool.update(item_id, branch_stop_reason=reason)

    # ------------------------------------------------------------------
    # Checkpoint persistence, member ownership queries, and startup
    # ------------------------------------------------------------------

    def restore_from_checkpoint(self, checkpoint: DefaultWorkflowCheckpoint) -> None:
        """Restore prioritized resident Experimenter group names and saved resume state."""
        restore_from_checkpoint(self, checkpoint)

    def requeue_saved_experiment(self, exploration_item_id: str) -> asyncio.Future[str]:
        """Re-enqueue or settle a `queued_for_experiment` or `experimenting` item on session resume."""
        return requeue_saved_experiment(self, exploration_item_id)

    def snapshot_interrupted_runs(self) -> dict[str, InterruptedRunCheckpoint]:
        """Serialize resumable interrupted, live, and cleanup-pending leases for `checkpoint.json`."""
        return snapshot_interrupted_runs(self)

    def snapshot_queue_hints(self) -> dict[str, ExperimentQueueHint]:
        """Serialize active queued-item scheduling hints for `checkpoint.json`."""
        snapshots = {
            item_id: hint.model_copy(deep=True)
            for item_id, hint in self.restored_hints.items()
        }
        for item_id, entry in self.entries.items():
            if (
                entry.mode == "team"
                and entry.phase != "cleanup_pending"
                and (entry.hint.priority != "normal" or entry.hint.evaluation_mode is not None)
            ):
                snapshots[item_id] = entry.hint.model_copy(deep=True)
        return snapshots

    def has_runnable_team_work(self) -> bool:
        """Return True when any team entry is queued, launching, or running."""
        return any(
            entry.mode == "team" and entry.phase != "cleanup_pending"
            for entry in self.entries.values()
        )

    def accepts_experiment_member(
        self,
        entry: ExperimentEntry,
        member: ExperimenterAgent,
    ) -> bool:
        """Return whether `member` may claim `entry` under interrupted-run owner affinity."""
        if entry.resume_pin is None or entry.resume_pin.owner is None:
            return True
        return entry.resume_pin.owner in (member.get_full_name(), member.agent_name)

    def resolve_owned_experiment_id(
        self,
        member: ExperimenterAgent,
        exploration_id: str | None,
    ) -> str:
        """Resolve and validate `exploration_id` among `member`'s active assignments."""
        owned = [
            item_id
            for item_id, entry in self.entries.items()
            if entry.is_active_assignment and entry.owner is member
        ]
        if exploration_id is None:
            if len(owned) == 1:
                return owned[0]
            if not owned:
                raise ValueError("No unsettled experiment is currently assigned to your session.")
            raise ValueError(
                f"Multiple experiments are assigned to you ({', '.join(owned)}); "
                "pass exploration_id explicitly."
            )
        if exploration_id not in owned:
            raise ValueError(
                f"Exploration item {exploration_id!r} is not an active unsettled assignment on your session."
            )
        return exploration_id

    def member_running_ids(self, member: ExperimenterAgent) -> tuple[str, ...]:
        """Return exploration IDs currently in `phase='running'` on `member`."""
        return tuple(
            item_id
            for item_id, entry in self.entries.items()
            if entry.phase == "running" and entry.owner is member
        )

    def item_artifacts_and_estimate(self, item_id: str) -> tuple[Path, int | None]:
        """Return the resolved `artifacts/` directory and `estimated_seconds` for `item_id`."""
        item = self.exploration_pool.get(item_id)
        artifacts_dir = (
            self.exploration_pool.item_directory(item_id, item.name) / "artifacts"
        ).resolve()
        return artifacts_dir, item.estimated_seconds

    def due_running_ids(self, member: ExperimenterAgent) -> tuple[str, ...]:
        """Return `member`'s tracked background runs whose PID exited, stalled, overran, or became due."""
        now = monotonic()
        due: list[str] = []
        for item_id, entry in self.entries.items():
            if entry.phase != "running" or entry.owner is not member or entry.running is None:
                continue
            run = entry.running
            artifacts_dir, estimated_seconds = self.item_artifacts_and_estimate(item_id)
            run.refresh_pid(now, artifacts_dir=artifacts_dir, estimated_seconds=estimated_seconds)
            if run.pid_exited or now >= run.next_check_at:
                due.append(item_id)
        return tuple(due)

    @property
    def can_start_measurements(self) -> bool:
        """Return True when resident Experimenters may start new queued measurements."""
        return (
            not self.workflow.task.should_stop
            and not any(e.mode == "external" for e in self.entries.values())
            and self.pending_team_revision is None
        )

    @property
    def unassigned_waiting_ids(self) -> tuple[str, ...]:
        """Return unassigned queued IDs ordered against currently available Experimenters and free units."""
        active_members = [
            m
            for m in self.members
            if m not in self.busy_members
            and m.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        return ordered_waiting_ids(
            self,
            active_warm_members=active_members,
            free_pool=free_units(self),
        )

    def read_experiment_report(
        self,
        exploration_item_id: str,
        *,
        external: bool = False,
    ) -> ExperimentReport:
        """Read and validate `experiment_report.json` (+ `experiment_report.md`) and cited evidence."""
        item = self.exploration_pool.get(exploration_item_id)
        path = self.exploration_pool.item_file(
            exploration_item_id,
            EXPERIMENT_REPORT_FILENAME,
            name=item.name,
        )
        report = read_submission(path, ExperimentReportSubmission).report_for(
            exploration_item_id,
            report_markdown_path=path.with_name(EXPERIMENT_REPORT_MARKDOWN_FILENAME),
        )
        local_roots = [self.workflow.session_directory]
        if item.code_workspace_path:
            local_roots.append(Path(item.code_workspace_path))
        entry = self.entries.get(exploration_item_id)
        is_external = external or (entry is not None and entry.mode == "external")
        if (
            report.measurements
            and not (report.experiment_commands or item.experiment_commands)
            and not is_external
        ):
            raise ValueError(
                "Include non-empty experiment_commands in experiment_report.json recording "
                "the concrete shell command(s) executed for this measurement."
            )
        report.validate_measurements(
            self.exploration_pool.ancestor_ids(exploration_item_id),
            local_roots=local_roots,
            relative_base=path.parent,
        )
        self.workflow.validate_experiment_report(item, report)
        return report

    def ensure_experimenter_workgroup(self, workgroup_name: str) -> Workgroup:
        """Return or register the shared `Workgroup` hosting `Experimenter` members."""
        if workgroup_name in self.workflow.workgroups:
            return self.workflow.workgroups[workgroup_name]
        group = Workgroup(workgroup_name)
        self.workflow.workgroups.workgroups_by_name[workgroup_name] = group
        return group

    def retain_retired_group_records(self, group: Workgroup) -> None:
        """Merge `group.retired_records` into `global_workgroup` before removing an empty group."""
        for name, paths in group.retired_records.items():
            if paths:
                prior = self.workflow.workgroups.global_workgroup.retired_records.get(name, ())
                self.workflow.workgroups.global_workgroup.retired_records[name] = tuple(
                    dict.fromkeys((*prior, *paths))
                )

    async def start_experimenter(self) -> ExperimenterAgent | None:
        """Reactivate a dormant `ExperimenterAgent` if available, else launch and seed one in `experiments`.

        Launch flow:
            reactivate healthy `dormant_members` first (discarding `FAILED` / model-exhausted ones)
                --> else claim `saved_experimenter_groups` identity (or allocate fresh in `experiments`)
                --> `agent_scheduler.create_agent(ExperimenterAgent)`
                --> run `study_framework` once if `shared/experiment_runbook.md` is absent
                +-- [cancel / quota failure] --> discard member & restore unclaimed saved entry
        """
        for dormant in tuple(self.dormant_members):
            if await self.workflow.agent_scheduler.reactivate_agent(dormant):
                self.dormant_members.remove(dormant)
                return dormant
            cfg = dormant.agent_runtime.agent_config
            if (
                dormant.state == AgentState.FAILED
                or (canonical_harness_name(cfg.harness), cfg.model)
                in self.workflow.agent_scheduler.exhausted_models
            ):
                self.dormant_members.remove(dormant)
                await dormant.workgroup.discard_member(dormant)

        active_identities = {
            (member.workgroup.workgroup_name, member.agent_name) for member in self.members
        }
        target_group_name = EXPERIMENTS_WORKGROUP_NAME
        saved_member_name: str | None = None
        claimed_saved: ExperimenterGroupCheckpoint | None = None
        while self.saved_experimenter_groups:
            saved = self.saved_experimenter_groups.popleft()
            if (saved.workgroup_name, saved.experimenter_name) not in active_identities:
                target_group_name = saved.workgroup_name
                saved_member_name = saved.experimenter_name
                claimed_saved = saved
                break
        created_group: Workgroup | None = None
        persisted_member_name: str | None = None
        succeeded = False
        failed_by_quota = False

        async def create_and_seed() -> ExperimenterAgent | None:
            nonlocal created_group, persisted_member_name
            group = created_group = self.ensure_experimenter_workgroup(target_group_name)
            member = await self.workflow.agent_scheduler.create_agent(
                agent_class=ExperimenterAgent,
                workgroup=group,
                workflow=self.workflow,
                workspace_id=self.workspace_id,
                is_entry_agent=False,
                saved_agent_name=saved_member_name,
            )
            if member.agent_runtime.has_saved_conversation():
                persisted_member_name = member.agent_name
            if not self.workflow.has_experiment_runbook() and not self.runbook_study_attempted:
                try:
                    if self.workflow.task.should_stop:
                        await group.discard_member(member)
                        return None
                    await member.study_framework(self.workflow.task.current_revision_file)
                    self.runbook_study_attempted = True
                    self.workflow.save_checkpoint()
                except BaseException as error:
                    if extract_quota_errors(error):
                        nonlocal failed_by_quota
                        failed_by_quota = True
                        if (
                            group.saved_agent_names.get(ExperimenterAgent.role_name)
                            == member.agent_name
                        ):
                            group.saved_agent_names.pop(ExperimenterAgent.role_name, None)
                    await group.discard_member(member)
                    raise
            return member

        launch = asyncio.create_task(create_and_seed())
        self.starting_groups.add(launch)
        try:
            try:
                member = await launch
            except asyncio.CancelledError:
                launch.cancel()
                with suppress(asyncio.CancelledError):
                    await launch
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
                return None
            if member is not None:
                succeeded = True
                return member
            return None
        finally:
            self.starting_groups.discard(launch)
            if not succeeded:
                if (
                    created_group is not None
                    and not created_group.agents
                    and created_group.workgroup_name != self.workflow.config.GLOBAL_WORKGROUP_NAME
                ):
                    self.retain_retired_group_records(created_group)
                    self.workflow.workgroups.workgroups_by_name.pop(
                        created_group.workgroup_name, None
                    )
                live_names = (
                    {agent.agent_name for agent in created_group.agents}
                    if created_group is not None
                    else set()
                )
                if (
                    not failed_by_quota
                    and claimed_saved is not None
                    and claimed_saved.experimenter_name not in live_names
                ):
                    self.saved_experimenter_groups.appendleft(claimed_saved)
                elif (
                    not failed_by_quota
                    and created_group is not None
                    and persisted_member_name is not None
                    and persisted_member_name not in live_names
                ):
                    self.saved_experimenter_groups.appendleft(
                        ExperimenterGroupCheckpoint(
                            workgroup_name=created_group.workgroup_name,
                            experimenter_name=persisted_member_name,
                        )
                    )
