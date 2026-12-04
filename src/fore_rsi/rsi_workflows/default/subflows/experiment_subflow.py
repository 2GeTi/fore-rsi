# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Coordinate the Experimenter team, shared resource pool leases, and measurement execution.

When the task enables `Experimenter` allocations, `ExperimentSubflow` reuses an existing
`shared/experiment_runbook.md` (or prepares one once on the first resident `Experimenter`),
starts resident `Experimenter`s from clean zero-context conversations up to the configured
quota, manages `experiment_resources.units` as a shared free pool with dynamic per-experiment
leases, and dispatches approved experiments with baseline `#0` priority and multi-unit
anti-starvation coalescing. When `Experimenter` is omitted, items wait in `external_experiments`
for operator reports relayed via the Coordinator.
"""

import asyncio
from collections import deque
from collections.abc import Collection, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from stat import S_ISREG
from time import monotonic
from typing import TYPE_CHECKING, Literal

import psutil
from loguru import logger

from fore_rsi.agent_runtimes import canonical_harness_name
from fore_rsi.reporting import BASELINE_ID
from fore_rsi.workflow_runtimes.base_agent import (
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    extract_quota_errors,
    first_recoverable_fault,
)
from fore_rsi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentReport,
    ExperimentReportSubmission,
)
from fore_rsi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    format_seconds,
    read_submission,
)
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from ..agents.experimenter import ExperimenterAgent
from ..checkpoint import (
    DefaultWorkflowCheckpoint,
    EvaluationMode,
    ExperimenterGroupCheckpoint,
    ExperimentQueueHint,
    InterruptedRunCheckpoint,
    QueuePriority,
)

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.task import TaskRevision, TaskSubmission

    from ..workflow import DefaultWorkflow

DEFAULT_CHECK_INTERVAL_SECONDS = 60.0
PID_STALL_CHECK_INTERVAL_SECONDS = 300.0
PROCESS_TREE_STALL_SECONDS = 180.0
ACTIVITY_SAMPLE_INTERVAL_SECONDS = 15.0
MIN_OVERRUN_CHECK_SECONDS = 45.0
MIN_CHECK_INTERVAL_SECONDS = 5.0
MAX_CHECK_INTERVAL_SECONDS = 1800.0
PID_POLL_INTERVAL_SECONDS = 2.0
MAX_FAST_LANE_BYPASSES = 3
WARM_REUSE_WINDOW_SECONDS = 900.0
CONTINUOUS_PIPELINE_RESET_TOKENS = 180_000
EXPERIMENTS_WORKGROUP_NAME = "experiments"

type ExperimentTrackingState = Literal["running", "waiting_for_capacity"]


@dataclass
class UnitWarmState:
    """Ephemeral warm lineage and cache/daemon state held on a physical resource unit."""

    owner: ExperimenterAgent | None = None
    last_item_id: str | None = None
    lineage_ids: frozenset[str] = frozenset()
    note: str = ""
    updated_at: float = 0.0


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
    # Units leased by this run until it settles.
    units: tuple[str, ...] = ()
    last_sampled_at: float = 0.0
    last_activity_at: float = 0.0
    last_activity_signature: tuple[object, ...] | None = None
    stall_wake_count: int = 0
    overrun_woken: bool = False
    wake_reason: str | None = None

    def refresh_pid(
        self,
        now: float,
        *,
        artifacts_dir: Path | None = None,
        estimated_seconds: int | None = None,
    ) -> None:
        """Refresh PID exit, process-tree/artifact stall state, and estimate-overrun wakeups."""
        if self.last_activity_at <= 0.0:
            self.last_activity_at = self.started_at
        if (
            self.pid is not None
            and not self.pid_exited
            and not is_tracked_pid_running(self.pid, self.pid_created_at)
        ):
            self.pid_exited = True
            self.wake_reason = "pid_exited"
            self.next_check_at = min(self.next_check_at, now)
            return

        if (
            estimated_seconds is not None
            and not self.overrun_woken
            and (now - self.started_at)
            >= max(float(estimated_seconds) * 1.25, float(estimated_seconds) + MIN_OVERRUN_CHECK_SECONDS)
        ):
            self.overrun_woken = True
            self.wake_reason = "overran_estimate"
            self.next_check_at = min(self.next_check_at, now)

        if self.pid is None or self.pid_exited:
            return
        if (now - self.last_sampled_at) < ACTIVITY_SAMPLE_INTERVAL_SECONDS:
            return
        self.last_sampled_at = now
        sig = (
            sample_process_tree_activity(self.pid, self.pid_created_at),
            sample_directory_activity(artifacts_dir),
        )
        if self.last_activity_signature is None:
            self.last_activity_signature = sig
            self.last_activity_at = now
            return
        if sig != self.last_activity_signature:
            self.last_activity_signature = sig
            self.last_activity_at = now
            if self.wake_reason == "stalled_process_tree":
                self.wake_reason = None
            return
        stall_threshold = min(
            MAX_CHECK_INTERVAL_SECONDS,
            PROCESS_TREE_STALL_SECONDS * (2 ** min(3, self.stall_wake_count)),
        )
        if (now - self.last_activity_at) >= stall_threshold:
            self.stall_wake_count += 1
            self.last_activity_at = now
            self.wake_reason = "stalled_process_tree"
            self.next_check_at = min(self.next_check_at, now)


class ExperimentSubflow:
    """Own resident Experimenters, shared-pool per-experiment leases, and multiplexed tracking.

    Subflow lifecycle:
        [first task / quota or resource revision]
            --> drain active measurements & turns --> `prepare_experiment_team`
                --> await `initial_reference_resolved` --> `resize_team` (seed `experiment_runbook.md`
                    once when absent; start zero-context resident Experimenters) --> `adopt_interrupted_runs`
        [idle Experimenter between turns]
            --> Priority 1: `check_member_experiments` (PID exited or `next_check_at` elapsed)
            --> Priority 2: capacity-aware `measure_exploration_items` (`#0` first, anti-starvation FIFO)
                +-- `submit_experiment_report`  --> release lease to shared pool & resolve Future
                +-- `track_experiment(running)` --> keep lease in `running_experiments`; free turn
                +-- `track_experiment(waiting_for_capacity)` --> return lease to pool & coalesce units
    """

    def __init__(self, workflow: "DefaultWorkflow", workspace_id: str) -> None:
        """Initialize shared resource pool, per-experiment lease table, and FIFO queues."""
        self.workflow = workflow
        self.workspace_id = workspace_id
        self.exploration_pool = workflow.exploration_pool
        self.dispatch_requested = asyncio.Event()
        self.tracking_changed = asyncio.Event()
        self.pending_team_revision: TaskRevision | None = None
        self.consecutive_team_failures = 0
        self.consecutive_experiment_failures = 0
        self.starting_groups: set[asyncio.Task[object]] = set()
        self.resource_units: dict[str, str] = {}
        self.members: list[ExperimenterAgent] = []
        self.dormant_members: list[ExperimenterAgent] = []
        # Single source of truth mapping `exploration_id -> leased_unit_ids` for active turns,
        # background `running_experiments`, and `awaiting_cleanup` holds.
        self.experiment_leases: dict[str, tuple[str, ...]] = {}
        self.busy_members: set[ExperimenterAgent] = set()

        # Each queued item maps to the Future awaited by its originating `ExplorationSubflow` workgroup.
        self.team_experiments: dict[str, asyncio.Future[str]] = {}
        self.external_experiments: dict[str, asyncio.Future[str]] = {}
        self.assigned_experiments: dict[str, ExperimenterAgent] = {}
        self.running_experiments: dict[str, RunningExperiment] = {}
        self.dispatch_started_at: dict[str, float] = {}
        # Per-member concurrency override (`True`: multiplex leased units; `False`: pause member dispatches).
        self.member_capacity_overrides: dict[ExperimenterAgent, bool] = {}
        self.unit_warm_states: dict[str, UnitWarmState] = {}
        self.queue_hints: dict[str, ExperimentQueueHint] = {}
        self.deferred_by: dict[str, set[ExperimenterAgent]] = {}
        self.fast_lane_bypasses: dict[str, int] = {}
        self.awaiting_cleanup: set[str] = set()
        # Measurements interrupted by a session stop, keyed by item, until resumed or settled.
        self.interrupted_runs: dict[str, InterruptedRunCheckpoint] = {}
        self.saved_experimenter_groups: deque[ExperimenterGroupCheckpoint] = deque()
        self.resume_team_deferred = False
        self.runbook_study_attempted = False

    async def run(self) -> None:
        """Coordinate team sizing, background-run reminders, and shared-pool dispatch until stop.

        Called by `DefaultWorkflow.run_workflow`.

        Dispatch loop:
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
                        if self.resume_team_deferred and (
                            (self.team_experiments.keys() - self.awaiting_cleanup)
                            or self.interrupted_runs
                            or self.running_experiments
                        ):
                            self.resume_team_deferred = False
                            if self.pending_team_revision is None:
                                self.pending_team_revision = self.workflow.task.current_task

                        revision = self.pending_team_revision
                        can_prepare_team = (
                            revision is not None
                            and (preparation is None or preparation.done())
                            and not self.assigned_experiments
                            and not self.busy_members
                        )
                        if can_prepare_team:
                            assert revision is not None
                            preparation = tasks.create_task(self.prepare_experiment_team(revision))
                            preparation.add_done_callback(lambda _: self.dispatch_requested.set())

                        if (
                            self.deferred_by
                            and not self.assigned_experiments
                            and not self.awaiting_cleanup
                            and not self.busy_members
                        ):
                            self.clear_all_deferrals()

                        # Invariant: Even while new measurement claims are paused for a team resize,
                        # idle Experimenters still check draining background runs and answer peers.
                        if self.can_start_measurements or self.assigned_experiments:
                            self.dispatch_to_idle_experimenters(tasks)

                        blocker = self.resolve_queue_blocker()
                        self.exploration_pool.set_experiment_blocker(
                            blocker, set(self.unassigned_waiting_ids)
                        )
                        await self.dispatch_requested.wait()
                finally:
                    watcher.cancel()
        finally:
            self.exploration_pool.set_experiment_blocker(None, set())
            if self.workflow.is_resumable_shutdown:
                had_deferred = bool(self.deferred_by)
                self.clear_all_deferrals()
                had_running = bool(self.running_experiments)
                for item_id, run in tuple(self.running_experiments.items()):
                    self.record_fast_shutdown_interruption(item_id, run)
                if had_running or had_deferred:
                    self.workflow.save_checkpoint()

    # ------------------------------------------------------------------
    # Team sizing and shared resource pool lease management
    # ------------------------------------------------------------------

    async def prepare_experiment_team(self, revision: "TaskRevision") -> None:
        """Size the resident Experimenter pool and refresh `resource_units` for `revision`.

        Team preparation flow:
            refresh `resource_units` & prune obsolete unit IDs from cleanup holds
                --> `resize_team` (retire surplus/failed, seed & fork up to `team_size`)
                --> `adopt_interrupted_runs` (re-attach live PIDs & pin interrupted leases)
                --> clear `deferred_by` & `pending_team_revision` --> wake dispatch
        """
        if self.workflow.task.should_stop:
            return
        self.resource_units = derive_resource_units(revision.task_submission)
        for item_id, held in tuple(self.experiment_leases.items()):
            filtered = tuple(unit for unit in held if unit in self.resource_units)
            if filtered:
                self.experiment_leases[item_id] = filtered
            else:
                self.experiment_leases.pop(item_id, None)

        enabled = revision.task_submission.agent_team.roles.get(ExperimenterAgent.role_name)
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
            self.adopt_interrupted_runs()
            for member in tuple(self.members):
                if member.state == AgentState.FAILED:
                    self.settle_failed_member_runs(member)
            if self.pending_team_revision is revision:
                has_failed_member = any(member.state == AgentState.FAILED for member in self.members)
                if has_failed_member and self.consecutive_team_failures < self.workflow.config.max_attempts:
                    self.consecutive_team_failures += 1
                    self.pending_team_revision = self.workflow.task.current_task
                    self.dispatch_requested.set()
                    return
                if has_failed_member:
                    raise AgentTransientTurnError("Experimenter startup failed repeatedly.")
                self.consecutive_team_failures = 0
                self.clear_all_deferrals()
                self.pending_team_revision = None
                self.workflow.save_checkpoint()
                self.dispatch_requested.set()
                if hasattr(self.workflow, "exploration"):
                    self.workflow.exploration.dispatch_requested.set()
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
        """Park surplus Experimenters dormant (keeping panes open), discard failed ones, and scale up to `team_size`.

        Resize flow:
            retire surplus/exhausted idle members (`FAILED`/exhausted -> `discard_member`, healthy -> `dormant_members`)
                --> while `len(members) < team_size` & work demands launch: `start_experimenter()`
                --> commit `resource_units` & unblock satisfied capacity deferrals
        """
        scheduler = self.workflow.agent_scheduler
        while self.pending_team_revision is revision:
            retiring = scheduler.select_agent_to_retire(
                self.members, capacity=team_size
            )
            if retiring is None:
                break
            group = retiring.workgroup
            cfg = retiring.agent_runtime.agent_config
            model_exhausted = (
                canonical_harness_name(cfg.harness),
                cfg.model,
            ) in scheduler.exhausted_models
            if retiring.state == AgentState.FAILED or model_exhausted:
                await group.discard_member(retiring)
                if not group.agents and group.workgroup_name != self.workflow.config.GLOBAL_WORKGROUP_NAME:
                    self.retain_retired_group_records(group)
                    self.workflow.workgroups.workgroups_by_name.pop(group.workgroup_name, None)
            else:
                await retiring.park_in_place()
                if retiring not in self.dormant_members:
                    self.dormant_members.append(retiring)
            self.members.remove(retiring)
            self.member_capacity_overrides.pop(retiring, None)
            self.detach_member_warm_ownership(retiring)
            self.clear_member_deferrals(retiring)
            self.settle_abandoned_member_affinities(
                retiring, "Experimenter retired before resuming interrupted measurement."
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

    def adopt_interrupted_runs(self) -> None:
        """Bind resumed `interrupted_runs` to live Experimenters, re-attach live PIDs, and pin leases.

        Called by `prepare_experiment_team` after `resize_team` so active processes and cleanup
        holds preserve their hardware units exclusively:
            +-- cleanup hold / unstarted owner  --> lock `experiment_leases` in `awaiting_cleanup`
            +-- owner restarted & PID alive     --> re-attach `RunningExperiment` & lock `experiment_leases`
            +-- owner restarted & PID dead/none --> keep head-queued with owner affinity & saved units
        """
        if not self.interrupted_runs:
            return
        members_by_id: dict[str, ExperimenterAgent] = {}
        for member in self.members:
            if member.state not in (AgentState.RETIRED, AgentState.FAILED):
                members_by_id[member.get_full_name()] = member
                members_by_id[member.agent_name] = member

        claimed_units: set[str] = self.cleanup_blocked_units() | {
            unit
            for item_id, units in self.experiment_leases.items()
            if item_id not in self.interrupted_runs
            for unit in units
            if unit in self.resource_units
        }

        # Order (0) unstarted-owner / cleanup holds first, (1) explicit saved-unit runs second,
        # and (2) unit-less fallback runs last so fallbacks never steal saved or cleanup units.
        ordered_runs = sorted(
            self.interrupted_runs.items(),
            key=lambda entry: (
                0
                if (
                    entry[0] in self.awaiting_cleanup
                    or (entry[1].owner is not None and entry[1].owner not in members_by_id)
                )
                else (1 if entry[1].units else 2)
            ),
        )
        for item_id, saved in ordered_runs:
            if item_id not in self.team_experiments:
                self.interrupted_runs.pop(item_id, None)
                continue
            if item_id in self.awaiting_cleanup:
                valid_cleanup = tuple(
                    unit
                    for unit in dict.fromkeys(saved.units)
                    if unit in self.resource_units and unit not in (claimed_units - set(self.experiment_leases.get(item_id, ())))
                )
                if valid_cleanup:
                    self.experiment_leases[item_id] = valid_cleanup
                    claimed_units.update(valid_cleanup)
                else:
                    self.experiment_leases.pop(item_id, None)
                self.interrupted_runs.pop(item_id, None)
                continue

            pid_alive = (
                saved.pid is not None
                and is_tracked_pid_running(saved.pid, saved.pid_created_at)
            )
            owner = members_by_id.get(saved.owner) if saved.owner is not None else None
            if saved.owner is None and members_by_id:
                owner = next(iter(members_by_id.values()))

            owner_leased = set(self.reusable_member_units(owner)) if owner is not None else set()
            blocked_cleanup = self.cleanup_blocked_units()
            valid_units = tuple(
                unit
                for unit in dict.fromkeys(saved.units)
                if unit in self.resource_units
                and (unit not in claimed_units or (unit in owner_leased and unit not in blocked_cleanup))
            )

            if owner is None and (saved.owner is not None or pid_alive):
                if valid_units:
                    self.experiment_leases[item_id] = valid_units
                    claimed_units.update(valid_units)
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
                self.interrupted_runs.pop(item_id, None)
                continue

            if pid_alive:
                assert saved.pid is not None
                leased_now = valid_units
                if not leased_now:
                    fallback = next(
                        (unit for unit in self.resource_units if unit not in claimed_units),
                        None,
                    )
                    if fallback is not None:
                        leased_now = (fallback,)
                    elif owner_leased:
                        leased_now = (next(iter(owner_leased)),)
                if not leased_now:
                    note_info = f": {saved.note}" if saved.note else ""
                    self.finish_measurement(
                        item_id,
                        ExperimentReport(
                            f"No experiment report was received.\n\n"
                            f"Running PID {saved.pid} has no available resource unit after pool update{note_info}.\n"
                            "Resource cleanup is unconfirmed.",
                            "Interrupted (cleanup unconfirmed)",
                            resources_released=False,
                        ),
                    )
                    self.interrupted_runs.pop(item_id, None)
                    continue
                now = monotonic()
                adopted_item = self.exploration_pool.get(item_id)
                adopted_note = saved.note or "Re-attached running process on session resume"
                self.assigned_experiments[item_id] = owner
                self.experiment_leases[item_id] = leased_now
                claimed_units.update(leased_now)
                self.running_experiments[item_id] = RunningExperiment(
                    exploration_id=item_id,
                    owner=owner,
                    started_at=now,
                    next_check_at=now + MIN_CHECK_INTERVAL_SECONDS,
                    check_interval_seconds=DEFAULT_CHECK_INTERVAL_SECONDS,
                    note=adopted_note,
                    pid=saved.pid,
                    pid_created_at=saved.pid_created_at,
                    pid_exited=False,
                    units=leased_now,
                )
                adopted_lineage = frozenset({item_id, *adopted_item.parent_exploration_ids})
                for unit in leased_now:
                    self.unit_warm_states[unit] = UnitWarmState(
                        owner=owner,
                        last_item_id=item_id,
                        lineage_ids=adopted_lineage,
                        note=adopted_note,
                        updated_at=now,
                    )
                self.interrupted_runs.pop(item_id, None)
                self.exploration_pool.update(
                    item_id,
                    status="experimenting",
                    experiment_summary=None,
                    branch_stop_reason=None,
                )
                self.tracking_changed.set()
                continue

            saved.owner = owner.get_full_name()
            saved.units = list(valid_units)
            claimed_units.update(valid_units)
            item = self.exploration_pool.get(item_id)
            if item.status == "experimenting":
                self.exploration_pool.update(
                    item_id,
                    status="queued_for_experiment",
                    experiment_summary=None if item.experiment_result is None else item.experiment_summary,
                    branch_stop_reason=None,
                )

    def set_member_resources(
        self,
        member: ExperimenterAgent,
        resource_ids: list[str],
        reason: str,
        *,
        exploration_id: str | None = None,
    ) -> dict[str, object]:
        """Atomically expand, shrink, or swap the resource lease for an active experiment (`set_experiment_resources`).

        Claims free units directly from `self.resource_units` without peer messaging while
        guaranteeing cross-member exclusivity across `self.experiment_leases`.
        """
        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        if member not in self.members or member.state in (AgentState.RETIRED, AgentState.FAILED):
            raise ValueError("Only active resident Experimenters may lease measurement resources.")
        if not self.can_start_measurements and not self.assigned_experiments:
            raise ValueError("Resource lease changes are paused while the team resizes.")
        calls = member.active_step_calls
        if (
            member not in self.busy_members
            or not member.allow_resource_changes
            or (calls is not None and calls.attempt_number != 1)
        ):
            raise ValueError(
                "Adjust experiment resource leases during the initial launch, status-check, or teammate-reply turn."
            )

        target_id = self.resolve_owned_experiment_id(member, exploration_id)
        requested = self.validate_lease_units(
            member, target_id, resource_ids, allow_new_free_units=True
        )
        prior_units = self.experiment_leases.get(target_id, ())
        self.experiment_leases[target_id] = requested
        if target_id in self.running_experiments:
            active_run = self.running_experiments[target_id]
            active_run.units = requested
            added_units = set(requested) - set(prior_units)
            if added_units:
                now = monotonic()
                target_item = self.exploration_pool.get(target_id)
                lineage = frozenset({target_id, *target_item.parent_exploration_ids})
                for unit in added_units:
                    self.unit_warm_states[unit] = UnitWarmState(
                        owner=member,
                        last_item_id=target_id,
                        lineage_ids=lineage,
                        note=active_run.note or reason,
                        updated_at=now,
                    )

        notice = f"{member.get_full_name()} leased {', '.join(requested)} for item {target_id}. {reason}"
        self.exploration_pool.append_record(target_id, f"\n{notice}\n")
        if set(prior_units) - set(requested):
            self.unblock_satisfied_deferrals(released_owner=member)
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.dispatch_requested.set()
        return {
            "exploration_id": target_id,
            "leased_resources": list(requested),
            "free_resources": list(self.free_units()),
            "active_leases": self.resource_assignments(),
        }

    def set_member_capacity(
        self,
        member: ExperimenterAgent,
        accept_additional: bool,
        reason: str,
        *,
        pause_member: bool = False,
    ) -> dict[str, object]:
        """Record an Experimenter's leased-unit multiplexing opt-in or host-saturation pause.

        Separates leased-unit multiplexing (`accept_additional=True`) from whole-member dispatch
        holds (`pause_member=True`) so `accept_additional=False` never blocks automatic dispatch
        onto dedicated free pool units while preserving host-saturation brakes when needed.
        """
        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        if member not in self.members or member.state in (AgentState.RETIRED, AgentState.FAILED):
            raise ValueError("Only active resident Experimenters may update capacity.")
        if accept_additional and pause_member:
            raise ValueError("Cannot set both accept_additional=True and pause_member=True.")

        has_active_load = bool(self.member_running_ids(member)) or any(
            owner is member for owner in self.assigned_experiments.values()
        )
        if accept_additional:
            self.member_capacity_overrides[member] = True
            self.clear_member_deferrals(member)
        elif pause_member and has_active_load:
            self.member_capacity_overrides[member] = False
        else:
            self.member_capacity_overrides.pop(member, None)

        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.dispatch_requested.set()
        override = self.member_capacity_overrides.get(member)
        return {
            "accept_additional": override is True,
            "new_dispatches_paused": override is False,
            "reason": reason,
            "free_resources": list(self.free_units()),
            "queued_count": len(self.unassigned_waiting_ids),
        }

    def request_team_update(
        self, previous: "TaskRevision | None", revision: "TaskRevision",
    ) -> None:
        """Schedule team resizing and pool refresh when `submit_task` changes quotas or `experiment_resources`."""
        submission = revision.task_submission
        has_failed = any(member.state == AgentState.FAILED for member in self.members)
        if previous is not None and not has_failed:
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
        self.consecutive_team_failures = 0
        self.pending_team_revision = revision
        for launch_task in tuple(self.starting_groups):
            launch_task.cancel()
        self.starting_groups.clear()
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
            `Experimenter` role present --> `team_experiments` queue --> wake Experimenter dispatch
            `Experimenter` role omitted --> `external_experiments` map --> record `experiment_report.json` path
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
        team_measures = bool(revision.task_submission.agent_team.roles.get(ExperimenterAgent.role_name))
        owner = "Experimenter queue" if team_measures else "External operator"
        units_line = (
            f"Required resource units: {exploration_item.required_units}\n\n"
            if exploration_item.required_units > 1
            else ""
        )
        record = (
            f"\n## Experiment\n\nAssigned to: {owner}\n\n{units_line}"
            f"Working directory: `{exploration_item.code_workspace_path}`\n\n"
            f"{exploration_item.experiment_spec}\n"
        )
        if not team_measures:
            path = self.exploration_pool.item_file(
                exploration_item_id, EXPERIMENT_REPORT_FILENAME, name=exploration_item.name,
            )
            record += f"\nExternal report file: `{path}`\n"
        self.exploration_pool.update(
            exploration_item_id, status="queued_for_experiment", record_entry=record,
        )
        if priority is not None or evaluation_mode is not None:
            self.queue_hints[exploration_item_id] = ExperimentQueueHint(
                priority=priority or "normal",
                evaluation_mode=evaluation_mode,
            )
        else:
            self.queue_hints.pop(exploration_item_id, None)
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
        self.workflow.save_checkpoint()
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
            for item_id, run in tuple(self.running_experiments.items()):
                artifacts_dir, estimated_seconds = self.item_artifacts_and_estimate(item_id)
                run.refresh_pid(
                    now,
                    artifacts_dir=artifacts_dir,
                    estimated_seconds=estimated_seconds,
                )
                if run.pid_exited or now >= run.next_check_at:
                    if run.owner in self.busy_members:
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
        idle_entries.sort(key=lambda entry: (entry[0], entry[1]))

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
        healthy_pool_size = total_units - len(self.cleanup_blocked_units())
        active_non_cleanup = len(self.assigned_experiments)
        reserved_free_count = 0
        batches: dict[ExperimenterAgent, list[str]] = {}
        now = monotonic()
        considered: set[str] = set()

        while available_members and not self.workflow.task.should_stop:
            free = self.free_units()
            usable_free = free[reserved_free_count:] if reserved_free_count < len(free) else ()
            item_id = next(
                (
                    cid
                    for cid in self.ordered_waiting_ids(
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
            item = self.exploration_pool.get(item_id)
            raw_need = max(1, item.required_units)
            needed = 1 if raw_need > total_units else raw_need

            ordered_candidates = sorted(
                available_members,
                key=lambda m: (
                    -self.member_warm_affinity(item, m, usable_free, now),
                    len(self.member_running_ids(m)) + len(batches.get(m, ())),
                    member_order[m],
                ),
            )
            matched_member: ExperimenterAgent | None = None
            initial_lease: tuple[str, ...] = ()
            used_multiplex = False
            free_set = set(usable_free)
            warm_free_entries = [
                (-lvl, idx, unit)
                for idx, unit in enumerate(usable_free)
                if (lvl := self.unit_warm_level(item, unit, free_set, now)) >= 1
            ]
            warm_free_entries.sort()
            preferred_warm = tuple(unit for _, _, unit in warm_free_entries)
            for member in ordered_candidates:
                if member in self.deferred_by.get(item_id, ()):
                    continue
                if not self.accepts_experiment_member(item_id, member):
                    continue
                existing_batch = batches.get(member, ())
                if existing_batch and (
                    item_id == BASELINE_ID or BASELINE_ID in existing_batch
                ):
                    continue
                capacity_override = self.member_capacity_overrides.get(member)
                has_existing_load = bool(self.member_running_ids(member)) or bool(existing_batch)
                if (
                    capacity_override is False
                    and has_existing_load
                    and item_id not in self.interrupted_runs
                ):
                    continue
                pinned_for_item = self.interrupted_item_units(item_id, member)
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
                    and capacity_override is True
                ):
                    own_units = self.reusable_member_units(member)
                    accessible = tuple(dict.fromkeys((*combined_free, *own_units)))
                    if accessible:
                        matched_member = member
                        initial_lease = accessible[:1]
                        used_multiplex = True
                        break

            if matched_member is not None:
                self.record_fast_lane_dispatch(item_id)
                if self.member_capacity_overrides.get(matched_member) is True:
                    self.member_capacity_overrides.pop(matched_member, None)
                if used_multiplex:
                    available_members.remove(matched_member)
                self.assigned_experiments[item_id] = matched_member
                self.experiment_leases[item_id] = initial_lease
                self.dispatch_started_at[item_id] = monotonic()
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
            self.workflow.exploration.dispatch_requested.set()

    async def measure_exploration_items(
        self, member: ExperimenterAgent, exploration_item_ids: tuple[str, ...],
    ) -> None:
        """Start or complete one or more concurrently assigned items on `member`.

        Measurement turn lifecycle:
            record initial shared-pool leases & `status="experimenting"` --> `member.run_experiments`
                +-- `submit_experiment_report`  --> lease released to shared pool in `finish_measurement`
                +-- `track_experiment(running)` --> lease retained in `running_experiments` for watcher
                +-- `track_experiment(waiting_for_capacity)` --> lease returned to shared pool
                +-- unsettled / error / cancel  --> resumable on fast shutdown, else `cleanup_pending`
        """
        failure_reason: str | None = None
        member.turn_settled_ids.clear()
        try:
            if not self.can_start_measurements:
                for item_id in exploration_item_ids:
                    if self.assigned_experiments.get(item_id) is member:
                        del self.assigned_experiments[item_id]
                        self.experiment_leases.pop(item_id, None)
                        self.dispatch_started_at.pop(item_id, None)
                return
            free = self.free_units()
            assignments: list[tuple[str, str]] = []
            for item_id in exploration_item_ids:
                leased = self.experiment_leases.get(item_id, ())
                assert leased
                grant = (
                    f"Leased for item {item_id}: {', '.join(leased)} "
                    f"(free shared pool: {', '.join(free) or 'none'})."
                )
                record_note = f"{member.get_full_name()} leased {', '.join(leased)} for item {item_id}."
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
                and not getattr(member.agent_runtime, "awaiting_background_tasks", False)
            ):
                running_ids = self.member_running_ids(member)
                if not running_ids:
                    await member.reset_conversation_if_bloated()
                elif all(
                    (run := self.running_experiments.get(rid)) is not None and run.pid is not None
                    for rid in running_ids
                ):
                    await member.reset_conversation_if_bloated(
                        max_prompt_tokens=CONTINUOUS_PIPELINE_RESET_TOKENS
                    )
            failure_reason = await member.run_experiments(assignments)
            self.consecutive_team_failures = 0
        except AgentQuotaExhaustedError as error:
            await self.failover_exhausted_experimenter(member, error)
        except AgentTransientTurnError as error:
            await self.recover_transient_experimenter(member, error)
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        finally:
            self.busy_members.discard(member)
            for item_id in exploration_item_ids:
                if (
                    self.assigned_experiments.get(item_id) is member
                    and item_id not in self.running_experiments
                    and item_id not in self.awaiting_cleanup
                ):
                    if self.workflow.is_resumable_shutdown:
                        self.record_fast_shutdown_interruption(item_id, owner=member)
                    else:
                        self.interrupted_runs.pop(item_id, None)
                        self.finish_measurement(
                            item_id,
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
        member.turn_settled_ids.clear()
        try:
            if not self.workflow.task.should_stop:
                failure_reason = await member.check_experiments(due_ids)
                self.consecutive_team_failures = 0
        except AgentQuotaExhaustedError as error:
            await self.failover_exhausted_experimenter(member, error)
        except AgentTransientTurnError as error:
            await self.recover_transient_experimenter(member, error)
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        finally:
            self.busy_members.discard(member)
            for item_id in due_ids:
                run = self.running_experiments.get(item_id)
                if run is not None and run.owner is member and item_id not in member.turn_settled_ids:
                    if self.workflow.is_resumable_shutdown:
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
        if (
            self.assigned_experiments.get(exploration_id) is not member
            or exploration_id in self.awaiting_cleanup
        ):
            raise ValueError(
                f"Exploration item {exploration_id!r} is not an active unsettled assignment on your session."
            )

        if state == "waiting_for_capacity":
            return self.defer_member_experiment(
                member, exploration_id, note, required_units=required_units
            )

        item = self.exploration_pool.get(exploration_id)
        existing = self.running_experiments.get(exploration_id)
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
            raise ValueError("pid must be a positive OS process ID (or 0 / omitted when no local PID applies).")
        tracked_pid: int | None = None
        pid_created_at: float | None = None
        pid_exited = False
        previous_pid_exited = False
        if pid is not None and pid > 0:
            tracked_pid = pid
            pid_created_at = tracked_pid_create_time(pid)
            pid_exited = not is_tracked_pid_running(pid, pid_created_at)
        elif pid is None and existing is not None and existing.pid is not None:
            # Use an exited PID to suppress the warning without carrying it into scheduling.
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
            if resolved_estimate is not None else None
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
        current_lease = self.experiment_leases.get(exploration_id) or (
            existing.units if existing is not None else ()
        )
        calls = member.active_step_calls
        can_expand = member.allow_resource_changes and (calls is None or calls.attempt_number == 1)
        if resource_ids is not None:
            leased_units = self.validate_lease_units(
                member,
                exploration_id,
                resource_ids,
                allow_new_free_units=can_expand,
            )
        else:
            leased_units = tuple(unit for unit in current_lease if unit in self.resource_units)
            if not leased_units:
                raise ValueError(
                    "Lease at least one resource unit with set_experiment_resources before tracking a running experiment."
                )

        same_pid = (
            existing is not None
            and tracked_pid is not None
            and tracked_pid == existing.pid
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
        self.experiment_leases[exploration_id] = leased_units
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
            units=leased_units,
            last_sampled_at=existing.last_sampled_at if same_pid else 0.0,
            last_activity_at=now,
            last_activity_signature=existing.last_activity_signature if same_pid else None,
            stall_wake_count=existing.stall_wake_count if same_pid else 0,
            overrun_woken=overrun_deadline is not None and now >= overrun_deadline,
            wake_reason="pid_exited" if pid_exited else None,
        )
        self.interrupted_runs.pop(exploration_id, None)
        self.fast_lane_bypasses.pop(exploration_id, None)
        if set(current_lease) - set(leased_units):
            self.unblock_satisfied_deferrals(released_owner=member)

        record_entry = None
        commands_changed = resolved_commands != item.experiment_commands
        if (
            existing is None
            or existing.note != note
            or existing.units != leased_units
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
        lineage = frozenset({exploration_id, *item.parent_exploration_ids})
        for unit in leased_units:
            self.unit_warm_states[unit] = UnitWarmState(
                owner=member,
                last_item_id=exploration_id,
                lineage_ids=lineage,
                note=note,
                updated_at=now,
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
            self.workflow.exploration.dispatch_requested.set()
        result: dict[str, object] = {
            "exploration_id": exploration_id,
            "state": "running",
            "leased_resources": list(leased_units),
            "free_resources": list(self.free_units()),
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
        exploration_id: str,
        note: str,
        *,
        required_units: int | None = None,
    ) -> dict[str, object]:
        """Return an unstarted experiment's pre-lease to the shared pool and wait for capacity."""
        if exploration_id in self.running_experiments:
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
        other_interrupted = {
            item_id
            for item_id in self.interrupted_runs
            if item_id != exploration_id and item_id in self.team_experiments
        }
        other_active = (
            (self.assigned_experiments.keys() - {exploration_id})
            | self.awaiting_cleanup
            | other_interrupted
        )
        if not other_active:
            raise ValueError(
                f"All configured resource units ({', '.join(self.resource_units)}) are currently free; "
                f"claim the units you need with set_experiment_resources and run item {exploration_id!r} now, "
                "or submit a blocker report."
            )

        self.assigned_experiments.pop(exploration_id, None)
        self.experiment_leases.pop(exploration_id, None)
        self.dispatch_started_at.pop(exploration_id, None)
        prior_interrupted = self.interrupted_runs.pop(exploration_id, None)
        self.deferred_by.setdefault(exploration_id, set()).add(member)
        if self.member_capacity_overrides.get(member) is True:
            self.member_capacity_overrides.pop(member, None)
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
        if prior_interrupted is not None and prior_interrupted.units:
            self.unblock_satisfied_deferrals(exclude_item_id=exploration_id)
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.dispatch_requested.set()
        return {
            "exploration_id": exploration_id,
            "state": "waiting_for_capacity",
            "required_units": eff_req,
            "free_resources": list(self.free_units()),
        }

    def queued_experiment_summaries(
        self,
        member: ExperimenterAgent | None = None,
        *,
        exclude_id: str | None = None,
    ) -> list[dict[str, object]]:
        """Return concise metadata for unassigned queued items in dispatch priority order."""
        entries: list[dict[str, object]] = []
        active_members = [
            m
            for m in self.members
            if m not in self.busy_members and m.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        ordered = self.ordered_waiting_ids(
            active_warm_members=active_members or ([member] if member is not None else ()),
            free_pool=self.free_units(),
        )
        for item_id in ordered:
            if item_id == exclude_id:
                continue
            item = self.exploration_pool.get(item_id)
            hint = self.queue_hints.get(item_id)
            row: dict[str, object] = {
                "exploration_id": item_id,
                "name": item.name,
                "parents": list(item.parent_exploration_ids),
                "priority": hint.priority if hint is not None else "normal",
                "required_units": item.required_units,
                "prior_stages": len(item.prior_stage_durations),
            }
            if hint is not None and hint.evaluation_mode is not None:
                row["evaluation_mode"] = hint.evaluation_mode
            if item.estimated_seconds is not None:
                row["estimated_seconds"] = item.estimated_seconds
            if item.experiment_spec:
                row["spec_preview"] = " ".join(item.experiment_spec.split())[:140]
            if member is not None:
                row["deferred_on_you"] = member in self.deferred_by.get(item_id, ())
            entries.append(row)
        return entries

    def list_member_experiments(self, member: ExperimenterAgent) -> dict[str, object]:
        """Return live status of shared free resources, active leases, `member`'s runs, peer runs, and queue."""
        override = self.member_capacity_overrides.get(member)
        return {
            "your_leased_resources": list(self.member_leased_units(member)),
            "your_warm_state": self.describe_member_warm_state(member),
            "accepting_additional_concurrent": override is True,
            "new_dispatches_paused": override is False,
            "free_resources": list(self.free_units()),
            "active_leases": self.resource_assignments(),
            "active_runs": self.describe_member_runs(member),
            "peer_active_runs": self.describe_peer_runs(member),
            "queued_items": self.queued_experiment_summaries(member),
        }

    def watchdog_snapshot(self) -> dict[str, object]:
        """Return live running-experiment durations, resource leases, and queue depth for Watchdog audits."""
        now = monotonic()
        running = []
        for item_id, run in self.running_experiments.items():
            artifacts_dir, estimated_seconds = self.item_artifacts_and_estimate(item_id)
            run.refresh_pid(now, artifacts_dir=artifacts_dir, estimated_seconds=estimated_seconds)
            item = self.exploration_pool.get(item_id)
            running.append({
                "exploration_id": item_id,
                "name": item.name,
                "owner": run.owner.get_full_name(),
                "estimated_seconds": item.estimated_seconds,
                "units": list(self.experiment_leases.get(item_id, run.units)),
                "elapsed_seconds": int(max(0.0, now - run.started_at)),
                "wake_reason": run.wake_reason,
                "note": run.note,
            })
        return {
            "free_resources": list(self.free_units()),
            "active_leases": self.resource_assignments(),
            "running_experiments": running,
            "queued_experiments": self.queued_experiment_summaries(),
        }

    def finish_measurement(
        self,
        exploration_item_id: str,
        report: ExperimentReport,
        *,
        cleanup_evidence: str | None = None,
    ) -> None:
        """Persist `report` into `ExplorationPool`, return released leases to the shared pool, and resolve Futures.

        Invariant: When `report.resources_released` is False, `exploration_item_id` stays in
        `awaiting_cleanup` and `experiment_leases[exploration_item_id]` remains locked so no
        Experimenter can reuse uncleaned units until `confirm_cleanup` confirms cleanup.
        """
        prior_run = self.running_experiments.pop(exploration_item_id, None)
        dispatched_at = self.dispatch_started_at.pop(exploration_item_id, None)
        started_at = prior_run.started_at if prior_run is not None else dispatched_at
        prior_saved = self.interrupted_runs.get(exploration_item_id)
        prior_lease = self.experiment_leases.get(exploration_item_id, ())
        self.deferred_by.pop(exploration_item_id, None)
        self.tracking_changed.set()

        owner = self.assigned_experiments.get(exploration_item_id) or (
            prior_run.owner if prior_run is not None else None
        )
        held_units: tuple[str, ...] = ()
        if prior_lease:
            held_units = prior_lease
        elif prior_run is not None and prior_run.units:
            held_units = prior_run.units
        elif prior_saved is not None and prior_saved.units:
            held_units = tuple(
                unit for unit in prior_saved.units if unit in self.resource_units
            )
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
            if (
                self.consecutive_experiment_failures >= 3
                and self.consecutive_experiment_failures % 3 == 0
            ):
                self.workflow.request_watchdog_review(
                    f"{self.consecutive_experiment_failures} consecutive experiments recorded only "
                    "failed measurements; audit shared environment, harness, or preflight gaps."
                )
        if not report.resources_released:
            if exploration_item_id not in self.external_experiments:
                self.awaiting_cleanup.add(exploration_item_id)
                had_known_units = bool(
                    prior_lease
                    or (prior_run is not None and prior_run.units)
                    or (prior_saved is not None and prior_saved.units)
                )
                locked_units = (
                    held_units
                    if had_known_units
                    else self.free_units_excluding(exploration_item_id)
                )
                if locked_units:
                    self.experiment_leases[exploration_item_id] = locked_units
                else:
                    self.experiment_leases.pop(exploration_item_id, None)
                self.assigned_experiments.pop(exploration_item_id, None)
                self.interrupted_runs.pop(exploration_item_id, None)
            return

        self.interrupted_runs.pop(exploration_item_id, None)
        self.experiment_leases.pop(exploration_item_id, None)
        self.fast_lane_bypasses.pop(exploration_item_id, None)
        self.queue_hints.pop(exploration_item_id, None)
        self.awaiting_cleanup.discard(exploration_item_id)
        if exploration_item_id in self.external_experiments:
            completion = self.external_experiments.pop(exploration_item_id)
        else:
            self.assigned_experiments.pop(exploration_item_id, None)
            completion = self.team_experiments.pop(exploration_item_id)
        if owner is not None:
            override = self.member_capacity_overrides.get(owner)
            if override is False or (override is True and not self.member_running_ids(owner)):
                self.member_capacity_overrides.pop(owner, None)
            if cleanup_evidence is None:
                all_failed = bool(report.measurements) and all(
                    m.status == "failed" for m in report.measurements
                )
                now = monotonic()
                lineage = frozenset({exploration_item_id, *item.parent_exploration_ids})
                for unit in held_units:
                    if all_failed:
                        self.unit_warm_states.pop(unit, None)
                    else:
                        self.unit_warm_states[unit] = UnitWarmState(
                            owner=owner,
                            last_item_id=exploration_item_id,
                            lineage_ids=lineage,
                            note=report.summary or "",
                            updated_at=now,
                        )
        self.unblock_satisfied_deferrals(released_owner=owner)
        if not completion.done():
            completion.set_result(exploration_item_id)
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.dispatch_requested.set()

    def record_member_report(
        self, member: ExperimenterAgent, exploration_id: str | None = None,
    ) -> str:
        """Validate `<item>/experiment_report.json` and commit measurement completion (`submit_experiment_report`)."""
        target_id = self.resolve_owned_experiment_id(member, exploration_id)
        report = self.read_experiment_report(target_id)
        self.finish_measurement(target_id, report)
        member.turn_settled_ids.add(target_id)
        return target_id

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
                if saved_run.units:
                    self.experiment_leases[item_id] = tuple(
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
                self.interrupted_runs.pop(item_id, None)
            elif item.status == "queued_for_experiment":
                self.assigned_experiments.pop(item_id, None)
                self.experiment_leases.pop(item_id, None)
                self.fast_lane_bypasses.pop(item_id, None)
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
    # Checkpoint recovery, shared-pool lease queries, and startup helpers
    # ------------------------------------------------------------------

    def restore_from_checkpoint(self, checkpoint: DefaultWorkflowCheckpoint) -> None:
        """Restore prioritized resident Experimenter group names and `interrupted_runs`."""
        if self.workflow.task.current_task is not None:
            self.resource_units = derive_resource_units(
                self.workflow.task.current_task.task_submission
            )
        self.interrupted_runs = {
            item_id: entry.model_copy(deep=True)
            for item_id, entry in checkpoint.interrupted_runs.items()
        }
        self.queue_hints = {
            item_id: hint.model_copy(deep=True)
            for item_id, hint in checkpoint.experiment_queue_hints.items()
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

    def requeue_saved_experiment(self, exploration_item_id: str) -> asyncio.Future[str]:
        """Re-enqueue or settle a `queued_for_experiment` or `experimenting` item on session resume.

        Resume routing for `experimenting` items (never deleting `experiment_report.json`):
            +-- valid `experiment_report.json` & tracked PID not running --> `finish_measurement`
            +-- tracked PID still alive                                  --> keep `experimenting`; re-attach in `adopt_interrupted_runs`
            +-- dead or absent PID                                       --> head-queue with owner affinity & saved units
        """
        item = self.exploration_pool.get(exploration_item_id)
        revision = self.workflow.task.current_task
        assert revision is not None
        if not self.resource_units:
            self.resource_units = derive_resource_units(revision.task_submission)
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
                self.interrupted_runs.pop(exploration_item_id, None)
                if saved_run is None:
                    unclaimed = self.free_units_excluding(exploration_item_id)
                    if unclaimed:
                        self.experiment_leases[exploration_item_id] = unclaimed
                elif saved_run.units:
                    valid = tuple(unit for unit in saved_run.units if unit in self.resource_units)
                    if valid:
                        self.experiment_leases[exploration_item_id] = valid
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
        """Record owner, leased units, and tracked process metadata when a session stops fast."""
        self.running_experiments.pop(exploration_item_id, None)
        assigned_owner = self.assigned_experiments.pop(exploration_item_id, None)
        leased_units = self.experiment_leases.pop(exploration_item_id, ())
        effective_owner = (
            run.owner if run is not None else (owner if owner is not None else assigned_owner)
        )
        prior = self.interrupted_runs.get(exploration_item_id)
        units: tuple[str, ...] = ()
        if leased_units:
            units = leased_units
        elif run is not None and run.units:
            units = run.units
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
            self.exploration_pool.update(
                exploration_item_id,
                experiment_summary=None,
                record_entry=record_note,
            )
        else:
            self.exploration_pool.append_record(exploration_item_id, record_note)

    def snapshot_interrupted_runs(self) -> dict[str, InterruptedRunCheckpoint]:
        """Serialize resumable interrupted, live, and cleanup-pending leases for `checkpoint.json`."""
        snapshot: dict[str, InterruptedRunCheckpoint] = {
            item_id: entry.model_copy(deep=True)
            for item_id, entry in self.interrupted_runs.items()
        }
        for item_id, run in self.running_experiments.items():
            snapshot[item_id] = InterruptedRunCheckpoint(
                owner=run.owner.get_full_name(),
                units=list(self.experiment_leases.get(item_id, run.units)),
                pid=run.pid,
                pid_created_at=run.pid_created_at,
                note=run.note,
            )
        for item_id, owner in self.assigned_experiments.items():
            if item_id in snapshot:
                continue
            snapshot[item_id] = InterruptedRunCheckpoint(
                owner=owner.get_full_name(),
                units=list(self.experiment_leases.get(item_id, ())),
            )
        for item_id in self.awaiting_cleanup:
            if item_id not in snapshot and self.experiment_leases.get(item_id):
                snapshot[item_id] = InterruptedRunCheckpoint(
                    units=list(self.experiment_leases[item_id]),
                )
        return dict(sorted(snapshot.items()))

    async def failover_exhausted_experimenter(
        self, member: ExperimenterAgent, error: AgentQuotaExhaustedError
    ) -> None:
        """Fail over an exhausted Experimenter to remaining healthy model slots while preserving active runs."""
        if not await self.workflow.agent_scheduler.report_quota_exhausted(member):
            self.workflow.shutting_down = True
            raise error

        identities = {member.get_full_name(), member.agent_name}
        for item_id, run in tuple(self.running_experiments.items()):
            if run.owner is member:
                self.record_fast_shutdown_interruption(item_id, run, owner=member)
                if item_id in self.interrupted_runs:
                    self.interrupted_runs[item_id].owner = None
        for item_id, assigned_owner in tuple(self.assigned_experiments.items()):
            if assigned_owner is member and item_id not in self.awaiting_cleanup:
                self.record_fast_shutdown_interruption(item_id, owner=member)
                if item_id in self.interrupted_runs:
                    self.interrupted_runs[item_id].owner = None
        for saved in self.interrupted_runs.values():
            if saved.owner in identities:
                saved.owner = None

        self.busy_members.discard(member)
        self.member_capacity_overrides.pop(member, None)
        self.detach_member_warm_ownership(member)
        self.clear_member_deferrals(member)
        if member in self.members:
            self.members.remove(member)
        group = member.workgroup
        if group.saved_agent_names.get(ExperimenterAgent.role_name) == member.agent_name:
            group.saved_agent_names.pop(ExperimenterAgent.role_name, None)
        await group.discard_member(member)
        if not group.agents and group.workgroup_name != self.workflow.config.GLOBAL_WORKGROUP_NAME:
            self.retain_retired_group_records(group)
            self.workflow.workgroups.workgroups_by_name.pop(group.workgroup_name, None)
        if self.pending_team_revision is None:
            self.pending_team_revision = self.workflow.task.current_task
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        logger.warning(
            "Model quota exhausted on {}; failing over to remaining healthy Experimenter slots: {}",
            member.get_full_name(),
            error,
        )

    async def recover_transient_experimenter(
        self, member: ExperimenterAgent, error: AgentTransientTurnError
    ) -> None:
        """Preserve active runs in `interrupted_runs` and restart `member`, or pause on repeated outages."""
        if self.consecutive_team_failures >= self.workflow.config.max_attempts:
            self.workflow.shutting_down = True
            raise error
        self.consecutive_team_failures += 1

        for item_id, run in tuple(self.running_experiments.items()):
            if run.owner is member:
                self.record_fast_shutdown_interruption(item_id, run, owner=member)
        for item_id, assigned_owner in tuple(self.assigned_experiments.items()):
            if assigned_owner is member and item_id not in self.awaiting_cleanup:
                self.record_fast_shutdown_interruption(item_id, owner=member)

        self.busy_members.discard(member)
        self.member_capacity_overrides.pop(member, None)
        self.detach_member_warm_ownership(member)
        self.clear_member_deferrals(member)
        if member in self.members:
            self.members.remove(member)
        group = member.workgroup
        saved_entry = ExperimenterGroupCheckpoint(
            workgroup_name=group.workgroup_name,
            experimenter_name=member.agent_name,
        )
        await group.discard_member(member)
        if not group.agents and group.workgroup_name != self.workflow.config.GLOBAL_WORKGROUP_NAME:
            self.retain_retired_group_records(group)
            self.workflow.workgroups.workgroups_by_name.pop(group.workgroup_name, None)
        if saved_entry not in self.saved_experimenter_groups:
            self.saved_experimenter_groups.appendleft(saved_entry)
        if self.pending_team_revision is None:
            self.pending_team_revision = self.workflow.task.current_task
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        logger.warning(
            "Transient runtime failure on {} (recovery {}/{}); preserving active runs and reopening saved session: {}",
            member.get_full_name(),
            self.consecutive_team_failures,
            self.workflow.config.max_attempts,
            error,
        )

    def settle_failed_member_runs(self, member: ExperimenterAgent) -> None:
        """Convert any remaining background or affine interrupted runs on a `FAILED` Experimenter into cleanup holds."""
        if member.state != AgentState.FAILED or self.workflow.shutting_down:
            return
        self.member_capacity_overrides.pop(member, None)
        self.detach_member_warm_ownership(member)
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
                    valid = tuple(unit for unit in saved.units if unit in self.resource_units)
                    if valid:
                        self.experiment_leases[item_id] = valid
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

    def resolve_owned_experiment_id(
        self, member: ExperimenterAgent, exploration_id: str | None,
    ) -> str:
        """Resolve and validate `exploration_id` among `member`'s active non-cleanup assignments."""
        owned = [
            item_id
            for item_id, owner in self.assigned_experiments.items()
            if owner is member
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

    def free_units(self) -> tuple[str, ...]:
        """Return configured resource unit IDs not currently leased or reserved by an interrupted run."""
        return self.free_units_excluding(None)

    def free_units_excluding(self, exclude_item_id: str | None) -> tuple[str, ...]:
        """Return configured unit IDs free when ignoring `exclude_item_id`'s own lease/interrupted pin."""
        claimed: set[str] = {
            unit
            for item_id, units in self.experiment_leases.items()
            if item_id != exclude_item_id
            for unit in units
        }
        for item_id, saved in self.interrupted_runs.items():
            if item_id != exclude_item_id and item_id in self.team_experiments:
                claimed.update(saved.units)
        return tuple(unit for unit in self.resource_units if unit not in claimed)

    def member_leased_units(self, member: ExperimenterAgent) -> tuple[str, ...]:
        """Return valid unit IDs currently leased across all assignments owned by `member`."""
        units: list[str] = []
        for item_id, owner in self.assigned_experiments.items():
            if owner is member:
                units.extend(self.experiment_leases.get(item_id, ()))
        return tuple(unit for unit in dict.fromkeys(units) if unit in self.resource_units)

    def reusable_member_units(self, member: ExperimenterAgent) -> tuple[str, ...]:
        """Return valid unit IDs leased by `member`'s active runs and free of cleanup holds."""
        blocked = self.cleanup_blocked_units()
        return tuple(
            unit
            for unit in self.member_leased_units(member)
            if unit not in blocked
        )

    def cleanup_blocked_units(self) -> set[str]:
        """Return valid unit IDs locked by unconfirmed `awaiting_cleanup` holds."""
        return {
            unit
            for item_id in self.awaiting_cleanup
            for unit in self.experiment_leases.get(item_id, ())
            if unit in self.resource_units
        }

    def cleanup_unit_blocker(self, unit: str) -> str | None:
        """Return the `awaiting_cleanup` item ID locking `unit`, or `None`."""
        for item_id in self.awaiting_cleanup:
            if unit in self.experiment_leases.get(item_id, ()):
                return item_id
        return None

    def interrupted_unit_blocker(
        self, unit: str, requester: ExperimenterAgent, target_id: str,
    ) -> str | None:
        """Return the interrupted item ID reserving `unit` for another member/item, or `None`."""
        identities = {requester.get_full_name(), requester.agent_name}
        for item_id, saved in self.interrupted_runs.items():
            if item_id == target_id or item_id not in self.team_experiments:
                continue
            if unit in saved.units and saved.owner not in identities:
                return item_id
        return None

    def other_member_leasing_unit(
        self, unit: str, requester: ExperimenterAgent,
    ) -> ExperimenterAgent | None:
        """Return another active `ExperimenterAgent` currently leasing `unit`, or `None`."""
        for item_id, owner in self.assigned_experiments.items():
            if owner is not requester and unit in self.experiment_leases.get(item_id, ()):
                return owner
        return None

    def interrupted_item_units(
        self, item_id: str, member: ExperimenterAgent,
    ) -> tuple[str, ...]:
        """Return valid, unblocked saved units for `item_id` when resumed by `member`."""
        saved = self.interrupted_runs.get(item_id)
        if saved is None or not saved.units:
            return ()
        blocked = self.cleanup_blocked_units()
        return tuple(
            unit
            for unit in dict.fromkeys(saved.units)
            if unit in self.resource_units
            and unit not in blocked
            and self.other_member_leasing_unit(unit, member) is None
            and self.interrupted_unit_blocker(unit, member, item_id) is None
        )

    def validate_lease_units(
        self,
        member: ExperimenterAgent,
        target_id: str,
        resource_ids: list[str],
        *,
        allow_new_free_units: bool,
    ) -> tuple[str, ...]:
        """Validate `resource_ids` for `target_id` on `member` against shared-pool exclusivity."""
        requested = tuple(dict.fromkeys(resource_ids))
        if not requested:
            raise ValueError(
                "resource_ids cannot be empty for an active experiment. "
                "Call track_experiment(..., state='waiting_for_capacity') to defer an unstarted item."
            )
        allowed_existing = set(self.experiment_leases.get(target_id, ())) | set(
            self.reusable_member_units(member)
        )
        for unit in requested:
            if unit not in self.resource_units:
                raise ValueError(
                    f"Unknown resource {unit!r}. Choose from {', '.join(self.resource_units)}."
                )
            if (
                unit not in self.experiment_leases.get(target_id, ())
                and (blocker_item := self.cleanup_unit_blocker(unit)) is not None
            ):
                raise ValueError(
                    f"{unit} is held by unsettled experiment #{blocker_item} awaiting cleanup confirmation."
                )
            if (interrupted_item := self.interrupted_unit_blocker(unit, member, target_id)) is not None:
                raise ValueError(
                    f"{unit} is reserved for interrupted experiment #{interrupted_item} until inspected."
                )
            if (other_owner := self.other_member_leasing_unit(unit, member)) is not None:
                raise ValueError(
                    f"{unit} is currently leased by {other_owner.get_full_name()}. "
                    f"Free shared-pool units: {list(self.free_units()) or 'none'}."
                )
            if not allow_new_free_units and allowed_existing and unit not in allowed_existing:
                raise ValueError(
                    f"Cannot expand lease to {unit!r} during a settle-only retry turn; "
                    f"keep within {sorted(allowed_existing)}."
                )
        return requested

    def effective_required_units(self, item_id: str) -> int:
        """Return the positive unit count declared on `item_id` in `ExplorationPool`."""
        return max(1, self.exploration_pool.get(item_id).required_units)

    def member_running_ids(self, member: ExperimenterAgent) -> tuple[str, ...]:
        """Return exploration IDs currently tracked in `running_experiments` for `member`."""
        return tuple(
            item_id for item_id, run in self.running_experiments.items() if run.owner is member
        )

    def item_artifacts_and_estimate(self, item_id: str) -> tuple[Path, int | None]:
        """Return the resolved `artifacts/` directory and `estimated_seconds` for `item_id`."""
        item = self.exploration_pool.get(item_id)
        artifacts_dir = (self.exploration_pool.item_directory(item_id, item.name) / "artifacts").resolve()
        return artifacts_dir, item.estimated_seconds

    def due_running_ids(self, member: ExperimenterAgent) -> tuple[str, ...]:
        """Return `member`'s tracked background runs whose PID exited, stalled, overran, or became due."""
        now = monotonic()
        due: list[str] = []
        for item_id, run in self.running_experiments.items():
            if run.owner is not member:
                continue
            artifacts_dir, estimated_seconds = self.item_artifacts_and_estimate(item_id)
            run.refresh_pid(now, artifacts_dir=artifacts_dir, estimated_seconds=estimated_seconds)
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
            item = self.exploration_pool.get(item_id)
            artifacts_dir = (self.exploration_pool.item_directory(item_id, item.name) / "artifacts").resolve()
            run.refresh_pid(now, artifacts_dir=artifacts_dir, estimated_seconds=item.estimated_seconds)
            entries.append({
                "exploration_id": item_id,
                "name": item.name,
                "estimated_seconds": item.estimated_seconds,
                "elapsed_seconds": int(max(0.0, now - run.started_at)),
                "pid": run.pid,
                "pid_running": (not run.pid_exited) if run.pid is not None else None,
                "wake_reason": run.wake_reason,
                "seconds_until_check": int(max(0.0, run.next_check_at - now)),
                "units": list(self.experiment_leases.get(item_id, run.units)),
                "experiment_commands": list(item.experiment_commands),
                "note": run.note,
                "code_workspace_path": item.code_workspace_path,
                "artifacts_directory": str(artifacts_dir),
                "exploration_record_path": str(
                    self.exploration_pool.exploration_record_path(item_id, name=item.name)
                ),
                "report_path": str(
                    self.exploration_pool.item_file(item_id, EXPERIMENT_REPORT_FILENAME, name=item.name)
                ),
                "report_markdown_path": str(
                    self.exploration_pool.item_file(
                        item_id, EXPERIMENT_REPORT_MARKDOWN_FILENAME, name=item.name
                    )
                ),
            })
        return entries

    def describe_peer_runs(self, member: ExperimenterAgent) -> list[dict[str, object]]:
        """Build concise placement snapshots of peer Experimenters' active or launching runs."""
        now = monotonic()
        entries: list[dict[str, object]] = []
        for item_id, run in self.running_experiments.items():
            if run.owner is member:
                continue
            item = self.exploration_pool.get(item_id)
            artifacts_dir = (self.exploration_pool.item_directory(item_id, item.name) / "artifacts").resolve()
            run.refresh_pid(now, artifacts_dir=artifacts_dir, estimated_seconds=item.estimated_seconds)
            entries.append({
                "owner": run.owner.get_full_name(),
                "exploration_id": item_id,
                "name": item.name,
                "state": "running",
                "units": list(self.experiment_leases.get(item_id, run.units)),
                "elapsed_seconds": int(max(0.0, now - run.started_at)),
                "estimated_seconds": item.estimated_seconds,
                "note": run.note,
            })
        for item_id, owner in self.assigned_experiments.items():
            if owner is member or item_id in self.running_experiments or item_id in self.awaiting_cleanup:
                continue
            item = self.exploration_pool.get(item_id)
            started = self.dispatch_started_at.get(item_id, now)
            entries.append({
                "owner": owner.get_full_name(),
                "exploration_id": item_id,
                "name": item.name,
                "state": "launching",
                "units": list(self.experiment_leases.get(item_id, ())),
                "elapsed_seconds": int(max(0.0, now - started)),
                "estimated_seconds": item.estimated_seconds,
                "note": "launching in parallel turn",
            })
        return entries

    def unblock_satisfied_deferrals(
        self,
        *,
        released_owner: ExperimenterAgent | None = None,
        exclude_item_id: str | None = None,
    ) -> None:
        """Wake `waiting_for_capacity` items whose `required_units` now fit in `free_units`."""
        if released_owner is not None:
            self.clear_member_deferrals(released_owner)
        free_count = len(self.free_units())
        if free_count <= 0:
            return
        total_units = max(1, len(self.resource_units))
        for item_id in tuple(self.deferred_by):
            if item_id == exclude_item_id:
                continue
            raw_need = self.effective_required_units(item_id)
            needed = 1 if raw_need > total_units else raw_need
            if free_count >= needed:
                del self.deferred_by[item_id]

    def clear_member_deferrals(self, member: ExperimenterAgent) -> None:
        """Clear `waiting_for_capacity` deferrals recorded by `member` after capacity frees up."""
        for item_id in tuple(self.deferred_by):
            members = self.deferred_by[item_id]
            members.discard(member)
            if not members:
                del self.deferred_by[item_id]

    def clear_all_deferrals(self) -> None:
        """Clear all `waiting_for_capacity` deferrals."""
        self.deferred_by.clear()

    @property
    def can_start_measurements(self) -> bool:
        """Return True when resident Experimenters may start new queued measurements."""
        return (
            not self.workflow.task.should_stop
            and not self.external_experiments
            and self.pending_team_revision is None
        )

    def detach_member_warm_ownership(self, member: ExperimenterAgent) -> None:
        """Clear `owner` references to a retired/failed `member` while keeping unit cache warmth."""
        for warm in self.unit_warm_states.values():
            if warm.owner is member:
                warm.owner = None

    def snapshot_queue_hints(self) -> dict[str, ExperimentQueueHint]:
        """Serialize active queued-item scheduling hints for `checkpoint.json`."""
        return {
            item_id: hint.model_copy(deep=True)
            for item_id, hint in self.queue_hints.items()
            if item_id in self.team_experiments and item_id not in self.awaiting_cleanup
        }

    def describe_member_warm_state(
        self, member: ExperimenterAgent,
    ) -> list[dict[str, object]] | None:
        """Return fresh per-unit warm lineage snapshots last touched by `member`, or `None`."""
        now = monotonic()
        leased_by_member = set(self.member_leased_units(member))
        snapshots: list[dict[str, object]] = []
        for unit, warm in self.unit_warm_states.items():
            if warm.owner is not member or unit not in self.resource_units:
                continue
            age = now - warm.updated_at
            if unit not in leased_by_member and age > WARM_REUSE_WINDOW_SECONDS:
                continue
            snapshots.append({
                "unit": unit,
                "last_exploration_id": warm.last_item_id,
                "age_seconds": int(max(0.0, age)),
                "note": warm.note,
            })
        return snapshots or None

    def unit_warm_level(
        self,
        item: ExplorationItem,
        unit: str,
        free_set: set[str],
        now: float,
    ) -> int:
        """Return lineage warm-reuse level (`0..3`) between `item` and physical `unit`."""
        warm = self.unit_warm_states.get(unit)
        if warm is None or unit not in self.resource_units:
            return 0
        if unit in free_set and (now - warm.updated_at) > WARM_REUSE_WINDOW_SECONDS:
            return 0
        if item.exploration_id is not None and item.exploration_id == warm.last_item_id:
            return 3
        if (
            warm.last_item_id is not None
            and warm.last_item_id != BASELINE_ID
            and warm.last_item_id in item.parent_exploration_ids
        ):
            return 2
        shared_parents = (frozenset(item.parent_exploration_ids) - {BASELINE_ID}) & (
            warm.lineage_ids - {BASELINE_ID}
        )
        return 1 if shared_parents else 0

    def member_warm_affinity(
        self,
        item: ExplorationItem,
        member: ExperimenterAgent,
        free_pool: Collection[str],
        now: float,
    ) -> int:
        """Score how strongly `member` owns a currently accessible warm unit matching `item`."""
        free_set = set(free_pool)
        accessible = free_set | set(self.member_leased_units(member))
        best = 0
        for unit in accessible:
            warm = self.unit_warm_states.get(unit)
            if warm is None or warm.owner is not member:
                continue
            best = max(best, self.unit_warm_level(item, unit, free_set, now))
        return best

    def item_dispatch_key(
        self,
        item: ExplorationItem,
        *,
        active_warm_members: Sequence[ExperimenterAgent] = (),
        free_pool: Collection[str] = (),
        now: float | None = None,
    ) -> tuple[int, int, int, int, int, int]:
        """Return deterministic dispatch tuple `(starved_gate, -hot_unit, -hot_owner, tier, mode, est)`.

        Orders `#0`/resumed items first in `ordered_waiting_ids`, then:
            1. `starved_gate`: promotes runnable items bypassed `>= MAX_FAST_LANE_BYPASSES` times
            2. `-hot_unit` / `-hot_owner`: grabs ephemeral warm state (`advance_experiment` on the
               same node `3`, or direct child `2`) while its physical unit is still free in `free_pool`
            3. `tier`: compounds high-leverage work (`high` priority, multi-parent syntheses, and
               fast stage screens `0`; targeted `"screen"` checks, stage promotions, and coalescing
               multi-unit runs `1`; normal full evaluations `2`; `low` priority `3`)
            4. `mode` / `est`: runs fast screens ahead of full benchmarks before FIFO tie-breaking
        """
        stamp = monotonic() if now is None else now
        item_id = item.exploration_id or ""
        bypasses = self.fast_lane_bypasses.get(item_id, 0)
        starved_gate = 0 if bypasses >= MAX_FAST_LANE_BYPASSES else 1

        free_set = set(free_pool)
        best_free_unit = max(
            (self.unit_warm_level(item, u, free_set, stamp) for u in free_pool),
            default=0,
        )
        hot_unit = best_free_unit if best_free_unit >= 2 else 0
        idle_set = set(active_warm_members)
        hot_owner = (
            1
            if hot_unit >= 2
            and any(
                (st := self.unit_warm_states.get(u)) is not None
                and st.owner in idle_set
                and self.unit_warm_level(item, u, free_set, stamp) == best_free_unit
                for u in free_pool
            )
            else 0
        )

        hint = self.queue_hints.get(item_id)
        priority = hint.priority if hint is not None else "normal"
        eval_mode = hint.evaluation_mode if hint is not None else None
        is_synthesis = len(item.parent_exploration_ids) > 1
        is_stage_promo = any(s > 0 for s in item.prior_stage_durations)
        is_coalescing = item_id in self.deferred_by or (
            max(1, item.required_units) > 1 and bypasses >= 1
        )
        is_screen = eval_mode == "screen"
        if priority == "high" or is_synthesis or (is_stage_promo and is_screen):
            tier = 0
        elif is_screen or is_stage_promo or is_coalescing:
            tier = 1
        elif priority == "low":
            tier = 3
        else:
            tier = 2

        mode_rank = 0 if is_screen else (1 if eval_mode is None else 2)
        est_rank = item.estimated_seconds if item.estimated_seconds is not None else 300
        return (starved_gate, -hot_unit, -hot_owner, tier, mode_rank, est_rank)

    def ordered_waiting_ids(
        self,
        *,
        active_warm_members: Sequence[ExperimenterAgent] = (),
        free_pool: Collection[str] = (),
        now: float | None = None,
    ) -> tuple[str, ...]:
        """Order unassigned queued IDs by `#0`/resumed head, dispatch tuple, and FIFO arrival."""
        stamp = monotonic() if now is None else now
        head: list[str] = []
        candidates: list[tuple[tuple[int, int, int, int, int, int], int, str]] = []
        for queue_index, item_id in enumerate(self.team_experiments):
            if item_id in self.assigned_experiments or item_id in self.awaiting_cleanup:
                continue
            if item_id == BASELINE_ID or item_id in self.interrupted_runs:
                head.append(item_id)
                continue
            item = self.exploration_pool.get(item_id)
            key = self.item_dispatch_key(
                item,
                active_warm_members=active_warm_members,
                free_pool=free_pool,
                now=stamp,
            )
            candidates.append((key, queue_index, item_id))
        candidates.sort()
        return (*head, *(entry[2] for entry in candidates))

    @property
    def unassigned_waiting_ids(self) -> tuple[str, ...]:
        """Return unassigned queued IDs ordered against currently available Experimenters and free units."""
        active_members = [
            m
            for m in self.members
            if m not in self.busy_members and m.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        return self.ordered_waiting_ids(
            active_warm_members=active_members,
            free_pool=self.free_units(),
        )

    def record_fast_lane_dispatch(self, dispatched_id: str) -> None:
        """Increment anti-starvation counters only on older runnable items bypassed by `dispatched_id`."""
        self.fast_lane_bypasses.pop(dispatched_id, None)
        if dispatched_id == BASELINE_ID or dispatched_id in self.interrupted_runs:
            return
        total_units = max(1, len(self.resource_units))
        healthy_pool_size = max(1, total_units - len(self.cleanup_blocked_units()))
        free_pool = self.free_units()
        now = monotonic()
        active_members = [
            m
            for m in self.members
            if m not in self.busy_members and m.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        dispatched_key = self.item_dispatch_key(
            self.exploration_pool.get(dispatched_id),
            active_warm_members=active_members,
            free_pool=free_pool,
            now=now,
        )
        for older_id in self.team_experiments:
            if older_id == dispatched_id:
                break
            if (
                older_id in self.assigned_experiments
                or older_id in self.awaiting_cleanup
                or older_id == BASELINE_ID
                or older_id in self.interrupted_runs
            ):
                continue
            older_item = self.exploration_pool.get(older_id)
            raw_need = max(1, older_item.required_units)
            older_need = 1 if raw_need > total_units else raw_need
            if older_need > healthy_pool_size:
                continue
            older_key = self.item_dispatch_key(
                older_item,
                active_warm_members=active_members,
                free_pool=free_pool,
                now=now,
            )
            if dispatched_key < older_key:
                self.fast_lane_bypasses[older_id] = self.fast_lane_bypasses.get(older_id, 0) + 1

    def resolve_queue_blocker(self) -> str | None:
        """Return an operator-visible blocker banner when queued items are stalled on cleanup holds."""
        waiting = self.unassigned_waiting_ids
        if (
            not waiting
            or self.pending_team_revision is not None
            or self.external_experiments
            or self.busy_members
            or self.assigned_experiments
        ):
            return None
        if not self.members:
            return None
        live_members = [
            member
            for member in self.members
            if member.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        if not live_members:
            return "All Experimenter agents failed; run `fore-rsi resume` or revise the task to recover."
        if self.awaiting_cleanup:
            hold_list = ", ".join(f"#{cid}" for cid in sorted(self.awaiting_cleanup))
            return (
                f"Item {waiting[0]} is waiting for resources held by unconfirmed cleanup ({hold_list}). "
                "Verify cleanup and ask the Coordinator to call confirm_experiment_cleanup."
            )
        return None

    def resource_assignments(self) -> dict[str, tuple[str, ...]]:
        """Return `{owner_or_hold: leased_unit_ids}` across resident members and cleanup holds."""
        assignments: dict[str, tuple[str, ...]] = {
            member.get_full_name(): self.member_leased_units(member)
            for member in self.members
        }
        for item_id in sorted(self.awaiting_cleanup):
            units = tuple(
                unit
                for unit in self.experiment_leases.get(item_id, ())
                if unit in self.resource_units
            )
            if units:
                assignments[f"cleanup-pending #{item_id}"] = units
        return assignments

    def read_experiment_report(self, exploration_item_id: str) -> ExperimentReport:
        """Read and validate `experiment_report.json` (+ `experiment_report.md`) and cited evidence."""
        item = self.exploration_pool.get(exploration_item_id)
        path = self.exploration_pool.item_file(
            exploration_item_id, EXPERIMENT_REPORT_FILENAME, name=item.name,
        )
        report = read_submission(path, ExperimentReportSubmission).report_for(
            exploration_item_id,
            report_markdown_path=path.with_name(EXPERIMENT_REPORT_MARKDOWN_FILENAME),
        )
        local_roots = [self.workflow.session_directory]
        if item.code_workspace_path:
            local_roots.append(Path(item.code_workspace_path))
        if (
            report.measurements
            and not (report.experiment_commands or item.experiment_commands)
            and exploration_item_id not in self.external_experiments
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
                        if group.saved_agent_names.get(ExperimenterAgent.role_name) == member.agent_name:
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


def derive_resource_units(submission: "TaskSubmission") -> dict[str, str]:
    """Return configured `experiment_resources.units`, or the default `'shared'` pool entry."""
    return submission.constraints.resources.experiment_resources.units or {
        "shared": "Use the task's undivided measurement budget exclusively within its stated limits."
    }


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


def sample_process_tree_activity(
    pid: int, created_at: float | None,
) -> tuple[float, int, tuple[tuple[int, float], ...]] | None:
    """Sample cumulative CPU, OS I/O bytes, and live child identities across `pid`'s process tree."""
    if pid <= 0:
        return None
    try:
        root = psutil.Process(pid)
        if created_at is not None and abs(root.create_time() - created_at) > 1.0:
            return None
        processes = [root, *root.children(recursive=True)]
    except (psutil.Error, OSError):
        return None

    total_cpu = 0.0
    total_io = 0
    child_identities: list[tuple[int, float]] = []
    for index, proc in enumerate(processes):
        try:
            times = proc.cpu_times()
            total_cpu += float(times.user + times.system)
            total_cpu += float(
                getattr(times, "children_user", 0.0) + getattr(times, "children_system", 0.0)
            )
            with suppress(psutil.Error, OSError, AttributeError):
                io_fn = getattr(proc, "io_counters", None)
                if io_fn is not None:
                    io = io_fn()
                    total_io += int(
                        getattr(io, "read_chars", io.read_bytes)
                        + getattr(io, "write_chars", io.write_bytes)
                    )
            if index > 0:
                child_identities.append((proc.pid, round(proc.create_time(), 1)))
        except (psutil.Error, OSError):
            continue
    child_identities.sort()
    return (round(total_cpu, 2), total_io, tuple(child_identities))


def sample_directory_activity(directory: Path | None) -> tuple[int, int, int]:
    """Return `(file_count, latest_mtime_ns, total_bytes)` across regular files under `directory`."""
    if directory is None or not directory.is_dir():
        return (0, 0, 0)
    count = 0
    latest_mtime_ns = 0
    total_bytes = 0
    try:
        for candidate in directory.rglob("*"):
            try:
                st = candidate.stat(follow_symlinks=False)
            except OSError:
                continue
            if not S_ISREG(st.st_mode):
                continue
            count += 1
            latest_mtime_ns = max(latest_mtime_ns, st.st_mtime_ns)
            total_bytes += st.st_size
    except OSError:
        return (count, latest_mtime_ns, total_bytes)
    return (count, latest_mtime_ns, total_bytes)
