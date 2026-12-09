# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Coordinate the Experimenter team, menu self-selection, and experiment report settlement.

When the task enables `Experimenter` allocations, `ExperimentSubflow` reuses an existing
`shared/experiment_runbook.md` (or prepares one once on the first resident `Experimenter`),
starts resident `Experimenter`s from clean zero-context conversations up to the configured
quota, tracks each queued or active run in a single cohesive `ExperimentEntry` inside
`self.entries`, delegates shared-pool exclusivity and warm lineage tracking to
`experiment_leases.py` and checkpoint/fault recovery to `experiment_recovery.py`, settles
mandatory `#0` and resumed interrupted runs first, and wakes idle `Experimenter`s to inspect the
full pending candidate menu and atomically claim or return queued items themselves.
When `Experimenter` is omitted, entries use `mode="external"` and wait for operator reports
relayed via the Coordinator.
"""

import asyncio
from collections import Counter, deque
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
    EXPERIMENTERS_WORKGROUP_NAME,
    DefaultWorkflowCheckpoint,
    EvaluationMode,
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
    describe_warm_units,
    detach_member_warm_ownership,
    detect_measurement_anomalies,
    free_units,
    free_units_excluding,
    interrupted_item_units,
    member_leased_units,
    member_warm_affinity,
    ordered_waiting_ids,
    queued_experiment_summaries,
    record_unit_warm_state,
    resolve_queue_blocker,
    resource_assignments,
    reusable_member_units,
    time_weighted_unit_utilization,
    unblock_satisfied_deferrals,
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
    AUTO_EARLY_CHECK_MIN_ESTIMATE_SECONDS,
    DEFAULT_CHECK_INTERVAL_SECONDS,
    EXTERNAL_CAPACITY_BACKOFF_SECONDS,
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
            --> Priority 2: `#0` / resumed `measure_exploration_items`, else candidate menu `select_and_measure_menu`
                +-- `claim_experiment`          --> atomically lease free/multiplexed units on chosen item
                +-- `return_queued_experiment`  --> retire duplicate/falsified item or return fixable spec defect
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
        self.active_menu_members: set[ExperimenterAgent] = set()
        self.member_capacity: dict[ExperimenterAgent, MemberCapacityMode] = {}
        self.saved_experimenter_names: deque[str] = deque()

        self.pending_team_revision: TaskRevision | None = None
        self.prepared_team_revision: TaskRevision | None = None
        self.retiring_in_flight: set[ExperimenterAgent] = set()
        self.starting_groups: set[asyncio.Task[object]] = set()
        self.runbook_study_attempted = False
        self.cleanup_in_progress = False
        self.last_cleanup_attempt_at = 0.0
        self.consecutive_team_failures = 0
        self.consecutive_experiment_failures = 0
        self.consecutive_fast_bounces = 0
        self.reported_anomaly_keys: set[str] = set()
        self.last_low_utilization_alert_at = 0.0
        self.dispatch_requested = asyncio.Event()
        self.tracking_changed = asyncio.Event()

    async def run(self) -> None:
        """Coordinate team sizing, background-run reminders, and shared-pool dispatch until stop.

        Called by `DefaultWorkflow.run_workflow`.

        Dispatch loop:
            [if lazy resume now has runnable work] --> schedule `pending_team_revision`
            [if `pending_team_revision` needs online sync/retire] --> launch `prepare_experiment_team`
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
                                for alloc in self.workflow.effective_team_roles(
                                    current_task.task_submission.agent_team.roles
                                ).get(ExperimenterAgent.role_name, ())
                            )
                        ):
                            self.pending_team_revision = current_task
                            self.prepared_team_revision = None

                        revision = self.pending_team_revision
                        has_active = any(e.is_active_assignment for e in self.entries.values())
                        can_prepare_team = (
                            revision is not None
                            and (preparation is None or preparation.done())
                            and self.should_run_team_preparation(revision)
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
                        # idle Experimenters still check draining background runs and clear cleanup holds.
                        if self.can_start_measurements or has_active or has_cleanup:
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
        self.sync_resource_units(revision)

        enabled = bool(
            self.workflow.effective_team_roles(
                revision.task_submission.agent_team.roles
            ).get(ExperimenterAgent.role_name)
        )
        if enabled:
            for entry in self.entries.values():
                if entry.mode == "external" and entry.phase == "queued":
                    entry.mode = "team"
        team_size = self.target_team_size_for(revision)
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
                if member.state == AgentState.FAILED and member not in self.busy_members:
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
                    self.schedule_team_recovery()
                    self.dispatch_requested.set()
                    return
                if has_failed_member:
                    raise AgentTransientTurnError("Experimenter startup failed repeatedly.")
                self.consecutive_team_failures = 0
                self.prepared_team_revision = revision
                for entry in self.entries.values():
                    entry.deferred_by.clear()
                if not self.has_pending_retirements(team_size):
                    self.pending_team_revision = None
                self.workflow.save_checkpoint()
                self.dispatch_requested.set()
                if hasattr(self.workflow, "exploration"):
                    self.workflow.exploration.wake_dispatcher()
        except AgentTransientTurnError:
            if self.consecutive_team_failures < self.workflow.config.max_attempts:
                self.consecutive_team_failures += 1
                self.schedule_team_recovery()
                self.dispatch_requested.set()
                return
            self.workflow.shutting_down = True
            raise
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise

    def sync_resource_units(self, revision: "TaskRevision") -> None:
        """Synchronously update `resource_units` and prune removed unit IDs from held leases."""
        self.resource_units = derive_resource_units(revision.task_submission)
        for entry in self.entries.values():
            if entry.leased_units:
                entry.leased_units = tuple(
                    unit for unit in entry.leased_units if unit in self.resource_units
                )

    def target_team_size_for(self, revision: "TaskRevision") -> int:
        """Return the desired resident Experimenter pool size for `revision`."""
        effective_roles = self.workflow.effective_team_roles(
            revision.task_submission.agent_team.roles
        )
        if not effective_roles.get(ExperimenterAgent.role_name):
            return 0
        quota = self.workflow.agent_scheduler.max_concurrent_workgroups((ExperimenterAgent,))
        units = derive_resource_units(revision.task_submission)
        return len(units) if quota == "unlimited" else int(quota)

    def is_member_retirable(self, member: ExperimenterAgent) -> bool:
        """Return True when `member` is idle (or `FAILED`) and holds no active experiment assignment."""
        if member in self.busy_members:
            return False
        if member.state == AgentState.FAILED:
            return True
        return not any(
            entry.is_active_assignment and entry.owner is member
            for entry in self.entries.values()
        )

    def has_pending_retirements(self, team_size: int) -> bool:
        """Return True when any active member still exceeds `team_size`, failed, or holds an over-quota slot."""
        if len(self.members) > team_size:
            return True
        return (
            self.workflow.agent_scheduler.select_agent_to_retire(
                self.members, capacity=team_size
            )
            is not None
        )

    def planned_retiring_members(self) -> frozenset[ExperimenterAgent]:
        """Return the subset of `self.members` slated to drain and retire under `pending_team_revision`."""
        planned: set[ExperimenterAgent] = set(self.retiring_in_flight)
        scheduler = self.workflow.agent_scheduler
        for member in self.members:
            cfg = member.agent_runtime.agent_config
            if (
                member.state == AgentState.FAILED
                or (canonical_harness_name(cfg.harness), cfg.model) in scheduler.exhausted_models
            ):
                planned.add(member)
        revision = self.pending_team_revision
        if revision is None:
            return frozenset(planned)

        target_size = self.target_team_size_for(revision)
        ordered = [
            *(m for m in self.members if not self.is_member_retirable(m)),
            *(m for m in self.members if self.is_member_retirable(m)),
        ]
        slot_counts = Counter(scheduler.active_agents.values())
        for member in reversed(ordered):
            if member in planned:
                continue
            slot = scheduler.active_agents.get(member)
            if slot is None:
                planned.add(member)
                continue
            role, settings = slot
            limit = scheduler.quotas.get(role, {}).get(settings, 0)
            if limit != "unlimited" and slot_counts[slot] > int(limit):
                planned.add(member)
                slot_counts[slot] -= 1
        remaining = [m for m in ordered if m not in planned]
        if len(remaining) > target_size:
            for member in remaining[max(0, target_size) :]:
                planned.add(member)
        return frozenset(planned)

    def should_run_team_preparation(self, revision: "TaskRevision") -> bool:
        """Return True when `revision` needs its initial sync or now has a newly idle surplus member to retire."""
        if self.prepared_team_revision is not revision:
            return True
        team_size = self.target_team_size_for(revision)
        if len(self.members) < team_size:
            return True
        retirable = [m for m in self.members if self.is_member_retirable(m)]
        idle_capacity = max(0, len(retirable) - max(0, len(self.members) - team_size))
        return (
            self.workflow.agent_scheduler.select_agent_to_retire(
                retirable, capacity=idle_capacity
            )
            is not None
        )

    def schedule_team_recovery(self) -> None:
        """Schedule an immediate team-pool recovery pass for the current task revision."""
        if (current := self.workflow.task.current_task) is not None:
            self.pending_team_revision = current
            self.prepared_team_revision = None

    async def resize_team(self, revision: "TaskRevision", team_size: int) -> None:
        """Park idle surplus Experimenters dormant (keeping panes open), discard failed ones, and scale up to `team_size`."""
        scheduler = self.workflow.agent_scheduler
        while self.pending_team_revision is revision:
            retirable = [m for m in self.members if self.is_member_retirable(m)]
            idle_capacity = max(0, len(retirable) - max(0, len(self.members) - team_size))
            retiring = scheduler.select_agent_to_retire(retirable, capacity=idle_capacity)
            if retiring is None:
                break
            cfg = retiring.agent_runtime.agent_config
            model_exhausted = (
                canonical_harness_name(cfg.harness),
                cfg.model,
            ) in scheduler.exhausted_models
            if retiring.state == AgentState.FAILED or model_exhausted:
                self.retiring_in_flight.add(retiring)
                try:
                    await discard_experimenter_member(self, retiring)
                finally:
                    self.retiring_in_flight.discard(retiring)
            else:
                self.retiring_in_flight.add(retiring)
                try:
                    await retiring.park_in_place()
                    if retiring not in self.dormant_members:
                        self.dormant_members.append(retiring)
                    if retiring in self.members:
                        self.members.remove(retiring)
                    self.member_capacity.pop(retiring, None)
                    detach_member_warm_ownership(self, retiring)
                    clear_member_deferrals(self, retiring)
                finally:
                    self.retiring_in_flight.discard(retiring)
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
        return calls is None or (
            calls.expected.step != "settle_experiments" and calls.attempt_number == 1
        )

    def claim_member_experiment(
        self,
        member: ExperimenterAgent,
        exploration_id: str,
        resource_ids: list[str],
        reason: str,
    ) -> dict[str, object]:
        """Atomically claim a queued candidate from the menu onto `member` with `resource_ids`."""
        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        if member not in self.members or member.state in (AgentState.RETIRED, AgentState.FAILED):
            raise ValueError("Only active resident Experimenters may claim experiments.")
        clean_id = exploration_id.strip()
        entry = self.entries.get(clean_id)
        remaining_ids = [
            str(row["exploration_id"])
            for row in queued_experiment_summaries(self, member, exclude_id=clean_id)
        ]
        if entry is None:
            raise ValueError(
                f"Exploration item {clean_id!r} is no longer in the experiment queue. "
                f"Remaining unclaimed queued items: {remaining_ids}; free resources: {list(free_units(self))}."
            )
        if entry.is_active_assignment:
            if entry.owner is member:
                updated = self.set_member_resources(
                    member, resource_ids, reason, exploration_id=clean_id
                )
                return {**updated, **self.item_menu_paths(clean_id)}
            holder = entry.owner.get_full_name() if entry.owner is not None else "another Experimenter"
            raise ValueError(
                f"Item #{clean_id} was already claimed by {holder} on {list(entry.leased_units)}. "
                f"Remaining unclaimed queued items: {remaining_ids}; free resources: {list(free_units(self))}."
            )
        if not self.can_start_measurements:
            raise ValueError("New experiment claims are paused while the team resizes.")
        if not entry.is_team_waiting:
            raise ValueError(
                f"Item #{clean_id} cannot be claimed in phase {entry.phase!r}. "
                f"Remaining unclaimed queued items: {remaining_ids}; free resources: {list(free_units(self))}."
            )
        if not self.accepts_experiment_member(entry, member):
            raise ValueError(
                f"Interrupted item #{clean_id} is reserved for {entry.resume_pin.owner if entry.resume_pin else 'its prior owner'}."
            )
        if not self.can_expand_member_lease(member):
            raise ValueError("Claim new experiments during an initial menu or launch turn, not a settle-only retry.")

        free_before = set(free_units(self))
        requested = validate_lease_units(
            self, member, clean_id, resource_ids, allow_new_free_units=True
        )
        item = self.exploration_pool.get(clean_id)
        total_units = max(1, len(self.resource_units))
        raw_need = max(1, item.required_units)
        needed = 1 if raw_need > total_units else raw_need
        if len(requested) < needed:
            raise ValueError(
                f"Item #{clean_id} requires at least {needed} resource unit(s), got {list(requested)}. "
                "Claim enough units or call track_experiment(..., state='waiting_for_capacity', required_units=...)."
            )
        if not any(unit in free_before for unit in requested) and self.member_capacity.get(member) == "multiplex_once":
            self.member_capacity.pop(member, None)

        entry.assign_launch(member, requested, monotonic(), note=reason.strip())
        member.turn_claimed_ids.add(clean_id)
        member.record_turn_node_id(clean_id)
        notice = f"{member.get_full_name()} claimed item {clean_id} on {', '.join(requested)}. {reason.strip()}"
        self.exploration_pool.update(
            clean_id,
            status="experimenting",
            experimenter_name=member.agent_name,
            experimenter_model=member.agent_runtime.agent_config.model,
            experiment_summary=None,
            record_entry=f"\n{notice}\n",
        )
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()
        return {
            "exploration_id": clean_id,
            "leased_resources": list(requested),
            "free_resources": list(free_units(self)),
            "active_leases": resource_assignments(self),
            "peer_active_runs": describe_peer_runs(self, member),
            **self.item_menu_paths(clean_id),
        }

    def return_member_queued_experiment(
        self,
        member: ExperimenterAgent,
        exploration_id: str,
        reason: str,
        *,
        retire: bool = True,
        resources_released: bool = True,
    ) -> dict[str, object]:
        """Return or retire a queued, claimed, or pre-measurement crashed candidate cleanly."""
        from ..workspaces import reclaim_retired_workspaces

        if (stop_reason := self.workflow.task.stop_reason) is not None:
            raise ValueError(stop_reason)
        if member not in self.members or member.state in (AgentState.RETIRED, AgentState.FAILED):
            raise ValueError("Only active resident Experimenters may return queued experiments.")
        clean_id = exploration_id.strip()
        clean_reason = reason.strip()
        if not clean_id or not clean_reason:
            raise ValueError("Both exploration_id and a concrete reason are required.")
        if clean_id == BASELINE_ID:
            raise ValueError("Baseline #0 must be measured or reported via submit_experiment_report, not returned.")

        entry = self.entries.get(clean_id)
        if entry is None:
            raise ValueError(f"Exploration item {clean_id!r} is no longer in the experiment queue.")
        if entry.resume_pin is not None:
            raise ValueError(
                f"Item #{clean_id} is an interrupted run holding a resume pin; inspect and settle it directly."
            )
        if entry.phase == "cleanup_pending":
            raise ValueError(
                f"Item #{clean_id} is awaiting cleanup confirmation; call confirm_experiment_cleanup instead."
            )
        if entry.phase in ("launching", "running") and entry.owner is not member:
            holder = entry.owner.get_full_name() if entry.owner is not None else "another Experimenter"
            raise ValueError(f"Item #{clean_id} is currently owned by {holder}.")
        if entry.phase == "running":
            if retire:
                raise ValueError(
                    f"Item #{clean_id} already started a process; use retire=False to fast-bounce a pre-measurement "
                    "crash back to its Explorer, or call submit_experiment_report to settle measured findings."
                )
            if not resources_released:
                raise ValueError(
                    f"Stop processes and release locks for item #{clean_id} before fast-bouncing with resources_released=True."
                )
            if (
                entry.running is not None
                and entry.running.pid is not None
                and is_tracked_pid_running(entry.running.pid, entry.running.pid_created_at)
            ):
                raise ValueError(
                    f"Background process {entry.running.pid} for item #{clean_id} is still alive; "
                    "terminate it and verify resources are clean before fast-bouncing."
                )

        self.exploration_pool.get(clean_id)
        had_leased = bool(entry.leased_units)
        was_running = entry.running is not None
        held_units = entry.claimed_units(self.resource_units)
        self.entries.pop(clean_id, None)
        if was_running:
            self.tracking_changed.set()
            for unit in held_units:
                self.unit_warm_states.pop(unit, None)
        mode = self.member_capacity.get(member)
        if mode == "paused" or (mode == "multiplex_once" and not self.member_running_ids(member)):
            self.member_capacity.pop(member, None)
        member.turn_claimed_ids.discard(clean_id)
        member.turn_settled_ids.add(clean_id)
        member.record_turn_node_id(clean_id)
        actor = member.get_full_name()
        exploration = getattr(self.workflow, "exploration", None)

        entry.completion.cancel()
        if retire:
            stop_note = f"Retired from experiment queue by {actor}: {clean_reason}"
            self.exploration_pool.update(
                clean_id,
                status="retired",
                cleanup_pending=False,
                experiment_summary=f"Retired from queue ({member.agent_name}): {clean_reason}"[:240],
                branch_stop_reason=stop_note,
                record_entry=f"\n**Retired from experiment queue ({actor}):** {clean_reason}\n",
            )
            if exploration is not None:
                exploration.release_node_conversations(clean_id)
            protected = (
                exploration.active_continuation_parent_ids()
                if exploration is not None
                else ()
            )
            reclaim_retired_workspaces(
                self.exploration_pool,
                self.workflow.workspaces_directory,
                protected_parent_ids=protected,
                shared_cache=self.workflow.shared_cache,
            )
        else:
            self.consecutive_fast_bounces += 1
            bounce_feedback = (
                f"Pre-measurement fast-bounce from {actor} (repair directly in-node and verify via "
                f"shared/local preflight before re-submitting):\n\n{clean_reason}"
            )
            self.exploration_pool.update(
                clean_id,
                status="exploring",
                cleanup_pending=False,
                experiment_result=None,
                experiment_summary=f"Fast-bounced pre-measurement: {clean_reason}"[:240],
                measurements=[],
                record_entry=f"\n**Returned to Explorer pre-measurement ({actor}):** {clean_reason}\n",
            )
            if exploration is not None:
                exploration.enqueue_fast_fix_implementation(clean_id, feedback=bounce_feedback)
            if self.consecutive_fast_bounces >= 2 and self.consecutive_fast_bounces % 2 == 0:
                self.workflow.request_watchdog_review(
                    f"{self.consecutive_fast_bounces} consecutive candidates fast-bounced before valid "
                    "measurement; audit whether Explorers and shared/ preflight scripts are missing "
                    "symbol, compilation, or command/startup verification."
                )

        if had_leased:
            unblock_satisfied_deferrals(self, released_owner=member, exclude_item_id=clean_id)
        self.workflow.save_checkpoint()
        self.workflow.request_report_refresh()
        self.dispatch_requested.set()
        if exploration is not None:
            exploration.wake_dispatcher()
        return {
            "exploration_id": clean_id,
            "status": "retired" if retire else "returned_to_explorer",
            "free_resources": list(free_units(self)),
            "queued_count": len(self.unassigned_waiting_ids),
        }

    def item_menu_paths(self, item_id: str) -> dict[str, str]:
        """Return workspace, artifact, record, and report file paths for `item_id`."""
        item = self.exploration_pool.get(item_id)
        artifacts_dir = (
            self.exploration_pool.item_directory(item_id, item.name) / "artifacts"
        ).resolve()
        return {
            "code_workspace_path": str(item.code_workspace_path or ""),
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
        }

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
        if entry.phase == "launching" and reason.strip():
            entry.launch_note = reason.strip()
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
            "peer_active_runs": describe_peer_runs(self, member),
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
        role = ExperimenterAgent.role_name
        same_roles = False
        if previous is not None and not has_failed:
            previous_submission = previous.task_submission
            same_roles = (
                self.workflow.effective_team_roles(submission.agent_team.roles).get(role)
                == self.workflow.effective_team_roles(
                    previous_submission.agent_team.roles
                ).get(role)
            )
            same_resources = (
                submission.constraints.resources.experiment_resources
                == previous_submission.constraints.resources.experiment_resources
            )
            if same_roles and same_resources:
                return
        self.consecutive_team_failures = 0
        self.sync_resource_units(revision)
        self.pending_team_revision = revision
        self.prepared_team_revision = None
        if not same_roles:
            for launch_task in tuple(self.starting_groups):
                launch_task.cancel()
            self.starting_groups.clear()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()

    def validate_execution_mode(self, submission: "TaskSubmission") -> None:
        """Reject removing `Experimenter` from `agent_team.roles` while team entries remain unsettled."""
        team_measures = self.workflow.effective_team_roles(submission.agent_team.roles).get(
            ExperimenterAgent.role_name
        )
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

        Called by `ExplorationSubflow.implement_item` and baseline measurement setup.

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
            self.workflow.effective_team_roles(revision.task_submission.agent_team.roles).get(
                ExperimenterAgent.role_name
            )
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
        saved_hint = self.restored_hints.pop(exploration_item_id, None)
        resolved_priority = (
            priority
            if priority is not None
            else (saved_hint.priority if saved_hint is not None else "normal")
        )
        resolved_eval_mode = (
            evaluation_mode
            if evaluation_mode is not None
            else (saved_hint.evaluation_mode if saved_hint is not None else None)
        )
        completion: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        entry = ExperimentEntry(
            exploration_id=exploration_item_id,
            completion=completion,
            mode="team" if team_measures else "external",
            hint=ExperimentQueueHint(
                priority=resolved_priority,
                evaluation_mode=resolved_eval_mode,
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
        """Poll tracked local PIDs, reminder timers, and external-capacity backoff deadlines."""
        while not self.workflow.task.should_stop:
            self.tracking_changed.clear()
            running_entries = [
                entry
                for entry in self.entries.values()
                if entry.phase == "running" and entry.running is not None
            ]
            backoff_entries = [
                entry
                for entry in self.entries.values()
                if entry.is_team_waiting and entry.retry_not_before > 0.0
            ]
            cleanup_retry_at = (
                self.last_cleanup_attempt_at + EXTERNAL_CAPACITY_BACKOFF_SECONDS
                if (
                    self.last_cleanup_attempt_at > 0.0
                    and not self.cleanup_in_progress
                    and bool(self.pool_cleanup_pending_ids())
                )
                else 0.0
            )
            if not running_entries and not backoff_entries and cleanup_retry_at <= 0.0:
                await self.tracking_changed.wait()
                continue

            now = monotonic()
            next_wakeup: float | None = None
            if cleanup_retry_at > 0.0:
                if now >= cleanup_retry_at:
                    self.last_cleanup_attempt_at = 0.0
                    self.dispatch_requested.set()
                else:
                    next_wakeup = cleanup_retry_at
            for b_entry in backoff_entries:
                if now >= b_entry.retry_not_before:
                    b_entry.retry_not_before = 0.0
                    b_entry.deferred_by.clear()
                    self.dispatch_requested.set()
                elif next_wakeup is None or b_entry.retry_not_before < next_wakeup:
                    next_wakeup = b_entry.retry_not_before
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
        """Dispatch due checks, mandatory `#0`/resumed pins, or candidate menu waves to idle Experimenters.

        Priority scheduling:
            1. `check_member_experiments`    — tracked PID exited or `next_check_at` elapsed
            2. `measure_exploration_items`   — mandatory `#0` baseline and `resume_pin` recovery runs
            3. `select_and_measure_menu`     — candidate menu self-selection across free/multiplexed units
               (honoring multi-unit `waiting_for_capacity` coalescing reservations)
            4. `reclaim_member_cleanup_holds` — verify and release `cleanup_pending` resource locks
        """
        idle_entries = [
            (len(self.member_running_ids(member)), index, member)
            for index, member in enumerate(self.members)
            if member not in self.busy_members
            and member.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        idle_entries.sort(key=lambda row: (row[0], row[1]))

        idle_for_cleanup: list[ExperimenterAgent] = []
        available_members: list[ExperimenterAgent] = []
        member_order: dict[ExperimenterAgent, int] = {}
        retiring_set = self.planned_retiring_members()
        can_claim = self.can_start_measurements
        for _, index, member in idle_entries:
            if self.workflow.task.should_stop:
                return
            if due_ids := self.due_running_ids(member):
                self.busy_members.add(member)
                tasks.create_task(self.check_member_experiments(member, due_ids))
                continue
            idle_for_cleanup.append(member)
            if can_claim and member not in retiring_set:
                available_members.append(member)
                member_order[member] = index

        if not idle_for_cleanup or not self.resource_units:
            return

        total_units = len(self.resource_units)
        now = monotonic()
        pinned_batches: dict[ExperimenterAgent, list[str]] = {}

        # Stage 1: Settle mandatory non-choice head items (`#0` baseline & `resume_pin` recoveries).
        mandatory_ids = [
            cid
            for cid in ordered_waiting_ids(self, now=now)
            if cid == BASELINE_ID or self.entries[cid].resume_pin is not None
        ]
        for item_id in mandatory_ids:
            if not available_members or self.workflow.task.should_stop:
                break
            entry = self.entries[item_id]
            item = self.exploration_pool.get(item_id)
            raw_need = max(1, item.required_units)
            needed = 1 if raw_need > total_units else raw_need
            free = free_units(self)
            ordered_candidates = sorted(
                available_members,
                key=lambda m: (
                    -member_warm_affinity(self, item, m, free, now),
                    len(self.member_running_ids(m)) + len(pinned_batches.get(m, ())),
                    member_order[m],
                ),
            )
            matched_member: ExperimenterAgent | None = None
            initial_lease: tuple[str, ...] = ()
            for member in ordered_candidates:
                if member in entry.deferred_by or not self.accepts_experiment_member(entry, member):
                    continue
                existing_batch = pinned_batches.get(member, ())
                if existing_batch and (item_id == BASELINE_ID or BASELINE_ID in existing_batch):
                    continue
                cap_mode = self.member_capacity.get(member, "normal")
                has_load = bool(self.member_running_ids(member)) or bool(existing_batch)
                if cap_mode == "paused" and has_load and entry.resume_pin is None:
                    continue
                pinned_for_item = interrupted_item_units(self, item_id, member)
                combined_free = tuple(dict.fromkeys((*pinned_for_item, *free)))
                if len(combined_free) >= needed:
                    matched_member = member
                    initial_lease = combined_free[:needed]
                    break
            if matched_member is not None:
                entry.assign_launch(matched_member, initial_lease, monotonic())
                pinned_batches.setdefault(matched_member, []).append(item_id)

        for member, item_ids in pinned_batches.items():
            self.busy_members.add(member)
            if member in available_members:
                available_members.remove(member)
            tasks.create_task(self.measure_exploration_items(member, tuple(item_ids)))

        # Stage 2: Wake idle Experimenters into a candidate menu self-selection wave.
        waiting_candidates = [
            cid
            for cid in ordered_waiting_ids(self, now=now)
            if cid != BASELINE_ID and self.entries[cid].resume_pin is None
        ]
        woke_menu = False
        if available_members and waiting_candidates and not self.workflow.task.should_stop:
            usable_free, has_coalescing = self.usable_menu_free_units()
            actionable_by_member: dict[ExperimenterAgent, tuple[str, ...]] = {}
            actionable_union: set[str] = set()
            for member in available_members:
                act_ids = self.actionable_menu_ids(
                    member,
                    waiting_candidates,
                    usable_free=usable_free,
                    has_coalescing_hold=has_coalescing,
                )
                if act_ids:
                    actionable_by_member[member] = act_ids
                    actionable_union.update(act_ids)

            if actionable_by_member and actionable_union:
                eligible_members = list(actionable_by_member)
                uncommitted_menu = [
                    m
                    for m in self.active_menu_members
                    if not m.turn_claimed_ids
                    and not m.turn_settled_ids
                    and m.state not in (AgentState.RETIRED, AgentState.FAILED)
                ]
                multiplex_slots = (
                    sum(
                        1
                        for m in dict.fromkeys((*eligible_members, *uncommitted_menu))
                        if self.member_capacity.get(m) == "multiplex_once"
                        and bool(reusable_member_units(self, m))
                    )
                    if not has_coalescing
                    else 0
                )
                capacity_slots = len(usable_free) + multiplex_slots
                needed_slots = max(
                    0,
                    min(len(actionable_union), capacity_slots) - len(uncommitted_menu),
                )
                wave_size = min(len(eligible_members), needed_slots)
                if wave_size > 0:
                    def member_wave_key(m: ExperimenterAgent) -> tuple[int, int, int, int]:
                        best_warm = max(
                            (
                                member_warm_affinity(
                                    self,
                                    self.exploration_pool.get(cid),
                                    m,
                                    usable_free,
                                    now,
                                )
                                for cid in actionable_by_member[m]
                            ),
                            default=0,
                        )
                        mux_rank = (
                            0
                            if not usable_free and self.member_capacity.get(m) == "multiplex_once"
                            else 1
                        )
                        return (-best_warm, mux_rank, len(self.member_running_ids(m)), member_order[m])

                    wave_members = sorted(eligible_members, key=member_wave_key)[:wave_size]
                    all_wave_members = [*uncommitted_menu, *wave_members]
                    menu_snapshot = tuple(waiting_candidates)
                    for wave_idx, member in enumerate(wave_members):
                        member.turn_settled_ids.clear()
                        member.turn_claimed_ids.clear()
                        self.busy_members.add(member)
                        self.active_menu_members.add(member)
                        peers = tuple(
                            peer.get_full_name()
                            for peer in all_wave_members
                            if peer is not member
                        )
                        tasks.create_task(
                            self.select_and_measure_menu(
                                member,
                                menu_snapshot,
                                wave_index=len(uncommitted_menu) + wave_idx + 1,
                                wave_size=len(all_wave_members),
                                wave_peers=peers,
                            )
                        )
                    woke_menu = True

        unassigned_members = [m for m in idle_for_cleanup if m not in self.busy_members]
        cleanup_ids = self.pool_cleanup_pending_ids()
        if (
            cleanup_ids
            and unassigned_members
            and not self.cleanup_in_progress
            and (
                self.last_cleanup_attempt_at <= 0.0
                or (now - self.last_cleanup_attempt_at) >= EXTERNAL_CAPACITY_BACKOFF_SECONDS
            )
        ):
            reclaimer = unassigned_members[0]
            if hasattr(reclaimer, "reclaim_cleanup_holds"):
                self.cleanup_in_progress = True
                self.busy_members.add(reclaimer)
                tasks.create_task(self.reclaim_member_cleanup_holds(reclaimer, cleanup_ids))

        if (pinned_batches or woke_menu) and hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()

    def usable_menu_free_units(self) -> tuple[tuple[str, ...], bool]:
        """Return `(free_units, has_coalescing_hold)` without freezing free units away from 1-unit menu items."""
        free = free_units(self)
        if not free:
            return (), False
        total_units = max(1, len(self.resource_units))
        healthy_pool_size = total_units - len(cleanup_blocked_units(self))
        active_non_cleanup = sum(1 for e in self.entries.values() if e.is_active_assignment)
        if active_non_cleanup <= 0:
            return free, False
        has_coalescing = False
        for item_id, entry in self.entries.items():
            if not entry.is_team_waiting or not entry.deferred_by:
                continue
            raw_need = max(1, self.exploration_pool.get(item_id).required_units)
            needed = 1 if raw_need > total_units else raw_need
            if needed > 1 and needed <= healthy_pool_size and len(free) < needed:
                has_coalescing = True
                break
        return free, has_coalescing

    def actionable_menu_ids(
        self,
        member: ExperimenterAgent,
        candidate_ids: tuple[str, ...] | list[str],
        *,
        usable_free: tuple[str, ...],
        has_coalescing_hold: bool,
    ) -> tuple[str, ...]:
        """Return candidate IDs in `candidate_ids` that `member` can currently claim or act upon."""
        cap_mode = self.member_capacity.get(member, "normal")
        if cap_mode == "paused" and bool(self.member_running_ids(member)):
            return ()
        total_units = max(1, len(self.resource_units))
        can_multiplex = (
            not has_coalescing_hold
            and cap_mode == "multiplex_once"
            and bool(reusable_member_units(self, member))
        )
        actionable: list[str] = []
        for cid in candidate_ids:
            entry = self.entries.get(cid)
            if entry is None or not entry.is_team_waiting or member in entry.deferred_by:
                continue
            item = self.exploration_pool.get(cid)
            raw_need = max(1, item.required_units)
            needed = 1 if raw_need > total_units else raw_need
            if len(usable_free) >= needed or (needed == 1 and can_multiplex):
                actionable.append(cid)
        return tuple(actionable)

    def has_actionable_menu_capacity(self, member: ExperimenterAgent) -> bool:
        """Return True while at least one unclaimed candidate can still be claimed by `member`."""
        if not self.can_start_measurements:
            return False
        waiting_candidates = [
            cid
            for cid in ordered_waiting_ids(self)
            if cid != BASELINE_ID and self.entries[cid].resume_pin is None
        ]
        if not waiting_candidates:
            return False
        usable_free, has_coalescing = self.usable_menu_free_units()
        return bool(
            self.actionable_menu_ids(
                member,
                waiting_candidates,
                usable_free=usable_free,
                has_coalescing_hold=has_coalescing,
            )
        )

    async def select_and_measure_menu(
        self,
        member: ExperimenterAgent,
        menu_item_ids: tuple[str, ...],
        *,
        wave_index: int = 1,
        wave_size: int = 1,
        wave_peers: tuple[str, ...] = (),
    ) -> None:
        """Wake `member` to self-select, claim, launch, or return items from `menu_item_ids`."""
        failure_reason: str | None = None
        member.turn_settled_ids.clear()
        member.turn_claimed_ids.clear()
        try:
            if not self.can_start_measurements:
                return
            if (
                self.workflow.has_experiment_runbook()
                and not member.agent_runtime.has_active_foreground_work()
                and not member.agent_runtime.awaiting_background_tasks
            ):
                running_ids = self.member_running_ids(member)
                if not running_ids:
                    await member.reset_conversation_if_bloated(
                        max_prompt_tokens=member.DEFAULT_CONVERSATION_RESET_TOKENS,
                        continuous=False,
                    )
                elif all(
                    (run := self.entries[rid].running) is not None and run.pid is not None
                    for rid in running_ids
                    if rid in self.entries
                ):
                    await member.reset_conversation_if_bloated(
                        max_prompt_tokens=CONTINUOUS_PIPELINE_RESET_TOKENS,
                        continuous=True,
                    )
            failure_reason = await member.run_experiments(
                (),
                menu_item_ids=menu_item_ids,
                wave_index=wave_index,
                wave_size=wave_size,
                wave_peers=wave_peers,
            )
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
            self.active_menu_members.discard(member)
            self.busy_members.discard(member)
            for item_id in tuple(member.turn_claimed_ids):
                entry = self.entries.get(item_id)
                if entry is not None and entry.phase == "launching" and entry.owner is member:
                    if self.workflow.is_resumable_shutdown:
                        record_fast_shutdown_interruption(self, item_id, fallback_owner=member)
                    else:
                        self.finish_measurement(
                            item_id,
                            member.unsettled_report(failure_reason or "Measurement interrupted."),
                        )
            if (
                failure_reason is not None
                and not member.turn_settled_ids
                and not member.turn_claimed_ids
                and not self.workflow.shutting_down
            ):
                backoff = monotonic() + EXTERNAL_CAPACITY_BACKOFF_SECONDS
                for cid in menu_item_ids:
                    if (c_entry := self.entries.get(cid)) is not None and c_entry.is_team_waiting:
                        c_entry.retry_not_before = max(c_entry.retry_not_before, backoff)
                self.tracking_changed.set()
            settle_failed_member_runs(self, member)
            self.workflow.save_checkpoint()
            if not self.workflow.shutting_down:
                self.dispatch_requested.set()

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
        member.turn_claimed_ids.clear()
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
                    experimenter_model=member.agent_runtime.agent_config.model,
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
                    await member.reset_conversation_if_bloated(
                        max_prompt_tokens=member.DEFAULT_CONVERSATION_RESET_TOKENS,
                        continuous=False,
                    )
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
            for item_id in (*exploration_item_ids, *tuple(member.turn_claimed_ids)):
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
        member.turn_claimed_ids.clear()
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

    async def reclaim_member_cleanup_holds(
        self,
        member: ExperimenterAgent,
        cleanup_ids: tuple[str, ...],
    ) -> None:
        """Dispatch an idle Experimenter to verify and release `cleanup_pending` resource holds."""
        try:
            if not self.workflow.task.should_stop:
                await member.reclaim_cleanup_holds(cleanup_ids)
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
            self.cleanup_in_progress = False
            self.busy_members.discard(member)
            still_held = self.pool_cleanup_pending_ids()
            if still_held:
                self.last_cleanup_attempt_at = monotonic()
                self.tracking_changed.set()
            else:
                self.last_cleanup_attempt_at = 0.0
            self.workflow.save_checkpoint()
            if not self.workflow.shutting_down:
                self.dispatch_requested.set()

    def pool_cleanup_pending_ids(self) -> tuple[str, ...]:
        """Return sorted exploration IDs holding `cleanup_pending` resources in `ExplorationPool`."""
        held: list[str] = []
        for item_id, entry in self.entries.items():
            if entry.mode != "team" or entry.phase != "cleanup_pending":
                continue
            with suppress(FileNotFoundError):
                if self.exploration_pool.get(item_id).cleanup_pending:
                    held.append(item_id)
        return tuple(sorted(held, key=lambda key: (0, int(key)) if key.isdecimal() else (1, key)))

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
        if entry is None:
            raise ValueError(
                f"Exploration item {exploration_id!r} is not an active unsettled or queued experiment."
            )
        if entry.is_team_waiting:
            if state == "waiting_for_capacity":
                return self.defer_member_experiment(
                    member, entry, note, required_units=required_units
                )
            if not resource_ids:
                raise ValueError(
                    f"Item #{exploration_id} has not been claimed yet; call claim_experiment(exploration_id={exploration_id!r}, "
                    "resource_ids=[...], reason=...) first or pass resource_ids=[...] to claim and track in one call."
                )
            self.claim_member_experiment(member, exploration_id, resource_ids, note)
            entry = self.entries[exploration_id]
        elif not entry.is_active_assignment or entry.owner is not member:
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

        # Stage: Schedule one automatic early-progress inspection (`early_progress_check`) on long
        # candidate runs (`>= 240s`) when not already inspected; otherwise bound the fallback
        # reminder to the estimate overrun horizon so OS `pid` exit wakes within 2s without churn.
        prior_early_done = existing is not None and (
            existing.early_check_woken or existing.early_check_scheduled
        )
        early_check_scheduled = False
        if check_after_seconds is not None:
            interval = max(
                MIN_CHECK_INTERVAL_SECONDS,
                min(MAX_CHECK_INTERVAL_SECONDS, float(check_after_seconds)),
            )
            early_check_scheduled = True
        elif tracked_pid is not None:
            if (
                exploration_id != BASELINE_ID
                and not prior_early_done
                and resolved_estimate is not None
                and resolved_estimate >= AUTO_EARLY_CHECK_MIN_ESTIMATE_SECONDS
                and (now - started_at) < 90.0
            ):
                interval = min(240.0, max(90.0, float(resolved_estimate) * 0.35))
                early_check_scheduled = True
            elif remaining_estimate is not None and remaining_estimate > 0:
                interval = min(
                    MAX_CHECK_INTERVAL_SECONDS,
                    max(MIN_OVERRUN_CHECK_SECONDS, remaining_estimate * 1.25 + 30.0),
                )
            elif (
                remaining_estimate is not None
                and existing is not None
                and not existing.overrun_woken
            ):
                interval = MIN_OVERRUN_CHECK_SECONDS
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
                early_check_scheduled=early_check_scheduled,
                early_check_woken=bool(
                    existing is not None and (existing.early_check_woken or existing.early_check_scheduled)
                    and not early_check_scheduled
                ),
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
        if (
            entry.phase == "running"
            and entry.running is not None
            and entry.running.pid is not None
            and is_tracked_pid_running(entry.running.pid, entry.running.pid_created_at)
        ):
            raise ValueError(
                f"Background process {entry.running.pid} for experiment {exploration_id!r} is still alive; "
                "terminate it first before deferring to waiting_for_capacity, keep tracking with state='running', "
                "or submit its report."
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
        free_after_release = len(free_units_excluding(self, exploration_id))
        waiting_on_peer_lease = other_claiming and free_after_release < eff_req
        now = monotonic()
        backoff_until = 0.0 if waiting_on_peer_lease else now + EXTERNAL_CAPACITY_BACKOFF_SECONDS

        had_running = entry.running is not None
        healthy_peers = [
            m
            for m in self.members
            if m.state not in (AgentState.RETIRED, AgentState.FAILED)
        ]
        entry.defer_to_queue(
            member,
            peers=healthy_peers,
            backoff_until=backoff_until,
        )
        member.turn_claimed_ids.discard(exploration_id)
        member.record_turn_node_id(exploration_id)
        if had_running or backoff_until > 0.0:
            self.tracking_changed.set()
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
        if had_running:
            unblock_satisfied_deferrals(self, exclude_item_id=exploration_id)
        self.workflow.save_checkpoint()
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()
        result: dict[str, object] = {
            "exploration_id": exploration_id,
            "state": "waiting_for_capacity",
            "required_units": eff_req,
            "free_resources": list(free_units(self)),
        }
        if backoff_until > 0.0:
            result["retry_after_seconds"] = EXTERNAL_CAPACITY_BACKOFF_SECONDS
        return result

    def list_member_experiments(self, member: ExperimenterAgent) -> dict[str, object]:
        """Return live status of shared free resources, warm units, active leases, runs, and menu."""
        mode = self.member_capacity.get(member, "normal")
        return {
            "your_leased_resources": list(member_leased_units(self, member)),
            "your_warm_state": describe_member_warm_state(self, member),
            "warm_resources": describe_warm_units(self),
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
        running_warm_note = (
            entry.running.note
            if entry.running is not None and entry.running.note
            else ""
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
            self.consecutive_fast_bounces = 0
        elif report.resources_released:
            self.consecutive_experiment_failures += 1
            node_failures = self.exploration_pool.archived_attempt_count(exploration_item_id) + 1
            fast_crash = measured_seconds is not None and measured_seconds < 120
            if fast_crash and self.consecutive_experiment_failures >= 2:
                self.workflow.request_watchdog_review(
                    f"{self.consecutive_experiment_failures} consecutive experiments failed rapidly "
                    f"(latest #{exploration_item_id} in {measured_seconds}s with zero valid metrics); "
                    "audit command/path provenance, shared preflight checks, and fast-bounce usage."
                )
            elif (
                self.consecutive_experiment_failures >= 3
                and self.consecutive_experiment_failures % 3 == 0
            ):
                self.workflow.request_watchdog_review(
                    f"{self.consecutive_experiment_failures} consecutive experiments recorded no valid "
                    "measurements; audit shared environment, command provenance, or preflight gaps."
                )
            elif node_failures >= 3 and node_failures % 3 == 0:
                self.workflow.request_watchdog_review(
                    f"Item #{exploration_item_id} failed {node_failures} in-node experiment "
                    "attempts; audit whether repeated preflight or harness bugs are burning compute."
                )

        if cleanup_evidence is None and exploration_item_id != BASELINE_ID:
            for anom_key, anom_msg in detect_measurement_anomalies(self.exploration_pool):
                if anom_key not in self.reported_anomaly_keys:
                    self.reported_anomaly_keys.add(anom_key)
                    self.workflow.request_watchdog_review(anom_msg)
            total_units = len(self.resource_units)
            elapsed = self.workflow.task.elapsed_seconds
            now_mono = monotonic()
            if (
                total_units >= 2
                and elapsed >= 600.0
                and now_mono - self.last_low_utilization_alert_at >= 900.0
            ):
                _, _, ratio = time_weighted_unit_utilization(self, now=now_mono)
                if ratio is not None and ratio < 0.40:
                    self.last_low_utilization_alert_at = now_mono
                    self.workflow.request_watchdog_review(
                        f"Time-weighted multi-unit utilization is {ratio:.0%} across {total_units} "
                        "resource units; audit Experimenter/Explorer flow balance, warm preflight, "
                        "and idle-unit parallel condition/ablation waves."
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
                    preserved_warm_note = running_warm_note or next(
                        (
                            st.note
                            for u in held_units
                            if (st := self.unit_warm_states.get(u)) is not None and st.note
                        ),
                        report.summary or "",
                    )
                    record_unit_warm_state(
                        self,
                        held_units,
                        owner=owner,
                        item_id=exploration_item_id,
                        parent_ids=item.parent_exploration_ids,
                        note=preserved_warm_note,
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
                if (exploration := getattr(self.workflow, "exploration", None)) is not None:
                    exploration.release_node_conversations(item_id)
            else:
                self.exploration_pool.update(item_id, branch_stop_reason=reason)

    def cancel_queued_experiment(self, exploration_item_id: str, reason: str) -> bool:
        """Retire an unstarted `queued_for_experiment` item (`Watchdog` deduplication/pruning).

        Refuses to cancel baseline `#0`, active/running hardware jobs, or interrupted runs holding a
        `resume_pin`, returning `False` cleanly whenever the item has already launched or settled.
        """
        from ..workspaces import reclaim_retired_workspaces

        clean_id = exploration_item_id.strip()
        clean_reason = reason.strip()
        if not clean_id or clean_id == BASELINE_ID or not clean_reason:
            return False
        entry = self.entries.get(clean_id)
        if entry is None or entry.phase != "queued" or entry.resume_pin is not None:
            return False
        try:
            item = self.exploration_pool.get(clean_id)
        except KeyError:
            return False
        if item.status != "queued_for_experiment":
            return False

        self.entries.pop(clean_id, None)
        entry.completion.cancel()
        stop_note = f"Retired from experiment queue by Watchdog: {clean_reason}"
        self.exploration_pool.update(
            clean_id,
            status="retired",
            experiment_summary=None if item.experiment_result is None else item.experiment_summary,
            branch_stop_reason=stop_note,
            record_entry=f"\n**Retired from experiment queue (Watchdog):** {clean_reason}\n",
        )
        exploration = getattr(self.workflow, "exploration", None)
        if exploration is not None:
            exploration.release_node_conversations(clean_id)
        protected = (
            exploration.active_continuation_parent_ids()
            if exploration is not None
            else ()
        )
        reclaim_retired_workspaces(
            self.exploration_pool,
            self.workflow.workspaces_directory,
            protected_parent_ids=protected,
            shared_cache=self.workflow.shared_cache,
        )
        self.workflow.save_checkpoint()
        self.workflow.request_report_refresh()
        self.dispatch_requested.set()
        if exploration is not None:
            exploration.wake_dispatcher()
        return True

    def estimated_queue_drain_seconds(self) -> float:
        """Estimate parallel makespan seconds for `resource_units` to drain active + queued runs."""
        loads, _ = self.projected_unit_loads()
        return max(loads, default=0.0)

    def estimated_new_run_completion_seconds(self) -> float:
        """Estimate earliest wall-clock seconds until a newly queued 1-unit screen run could finish."""
        loads, default_screen = self.projected_unit_loads()
        if not loads:
            return 0.0
        return min(loads) + default_screen

    def estimated_new_branch_valid_seconds(self) -> float | None:
        """Estimate minimum wall-clock seconds for a cold branch to code and finish one evaluation.

        Returns `None` until at least 2 non-baseline candidates have settled with positive
        evaluation durations, and uses the fastest observed stage evaluation plus half of
        first-quartile coding duration so fast screens and endgame syntheses on idle GPUs remain
        open until even a minimal evaluation cycle cannot fit before deadline.
        """
        items = self.exploration_pool.list()
        settled_candidates = [
            it
            for it in items
            if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
        ]
        eval_durations: list[float] = []
        settled_with_eval = 0
        for it in settled_candidates:
            stage_durs = [float(d) for d in it.prior_stage_durations if d and d > 0]
            if it.experiment_duration_seconds is not None and it.experiment_duration_seconds > 0:
                stage_durs.append(float(it.experiment_duration_seconds))
            if stage_durs:
                settled_with_eval += 1
                eval_durations.extend(stage_durs)
        if settled_with_eval < 2 or not eval_durations:
            return None
        explore_durations = sorted(
            non_exp
            for it in settled_candidates
            if (
                non_exp := float(
                    (it.node_duration_seconds() or 0) - it.total_experiment_seconds()
                )
            )
            > 0.0
        )
        min_eval = min(eval_durations)
        q1_explore = explore_durations[len(explore_durations) // 4] if explore_durations else 0.0
        loads, _ = self.projected_unit_loads()
        min_unit_load = min(loads, default=0.0)
        return max(min_unit_load, 0.5 * q1_explore) + min_eval

    def projected_unit_loads(self) -> tuple[list[float], float]:
        """Project remaining wall-clock load across `resource_units` for active + queued runs."""
        if not self.entries:
            return [], 0.0
        measured = sorted(
            float(item.experiment_duration_seconds)
            for item in self.exploration_pool.list()
            if item.experiment_duration_seconds is not None and item.experiment_duration_seconds > 0
        )
        default_full = measured[len(measured) // 2] if measured else 300.0
        default_screen = min(default_full, 120.0)
        unit_keys = tuple(self.resource_units) if self.resource_units else ("default",)
        capacity = max(1, len(unit_keys))
        unit_loads: dict[str, float] = dict.fromkeys(unit_keys, 0.0)
        now = monotonic()
        queued_loads: list[tuple[int, float]] = []
        found = False
        for item_id, entry in self.entries.items():
            if entry.phase == "cleanup_pending":
                leased_clean = [u for u in entry.leased_units if u in unit_loads]
                if leased_clean:
                    found = True
                    for unit_id in leased_clean:
                        unit_loads[unit_id] = max(unit_loads[unit_id], 30.0)
                continue
            if entry.phase not in ("queued", "launching", "running"):
                continue
            try:
                item = self.exploration_pool.get(item_id)
            except (FileNotFoundError, KeyError):
                continue
            found = True
            units = min(capacity, max(1, len(entry.leased_units) or item.required_units))
            est = (
                float(item.estimated_seconds)
                if item.estimated_seconds is not None and item.estimated_seconds > 0
                else (default_screen if entry.hint.evaluation_mode == "screen" else default_full)
            )
            if entry.phase == "running" and entry.running is not None:
                elapsed = max(0.0, now - entry.running.started_at)
                rem = max(30.0, est - elapsed)
            else:
                rem = est
            pinned_units = (
                [u for u in entry.leased_units if u in unit_loads]
                if entry.phase in ("running", "launching")
                else []
            )
            if pinned_units:
                for unit_id in pinned_units:
                    unit_loads[unit_id] = max(unit_loads[unit_id], rem)
            else:
                queued_loads.append((units, rem))
        loads = list(unit_loads.values())
        for units, rem in queued_loads:
            loads.sort()
            start_at = loads[units - 1]
            for idx in range(units):
                loads[idx] = start_at + rem
        return (loads if found else []), default_screen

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
        """Return True when any team entry is queued, launching, running, or awaiting cleanup."""
        return any(
            entry.mode == "team"
            and (entry.phase != "cleanup_pending" or bool(self.pool_cleanup_pending_ids()))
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
        if self.workflow.task.should_stop or any(
            e.mode == "external" for e in self.entries.values()
        ):
            return False
        if (revision := self.pending_team_revision) is not None:
            if (
                not self.workflow.has_experiment_runbook()
                and not self.runbook_study_attempted
            ):
                return False
            if self.prepared_team_revision is not revision and any(
                e.mode == "team" and e.resume_pin is not None
                for e in self.entries.values()
            ):
                return False
            target_size = self.target_team_size_for(revision)
            if target_size <= 0:
                return False
            retiring_set = self.planned_retiring_members()
            if self.members and all(member in retiring_set for member in self.members):
                return False
        return True

    @property
    def unassigned_waiting_ids(self) -> tuple[str, ...]:
        """Return unassigned queued IDs (`#0`/resumed first, then candidate arrival order)."""
        return ordered_waiting_ids(self)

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

    def ensure_experimenter_workgroup(self, workgroup_name: str = EXPERIMENTERS_WORKGROUP_NAME) -> Workgroup:
        """Return or register the shared `experimenters` pool `Workgroup`."""
        return self.workflow.workgroups.ensure(workgroup_name)

    def snapshot_agent_names(self) -> list[str]:
        """Return active, dormant, and saved `experimenters` member names for `checkpoint.json`."""
        seen: list[str] = [member.agent_name for member in (*self.members, *self.dormant_members)]
        for pending in self.saved_experimenter_names:
            if pending not in seen:
                seen.append(pending)
        return seen

    def retain_retired_group_records(self, group: Workgroup) -> None:
        """Merge `group.retired_records` into `global_workgroup` before removing an empty group."""
        for name, paths in group.retired_records.items():
            if paths:
                prior = self.workflow.workgroups.global_workgroup.retired_records.get(name, ())
                self.workflow.workgroups.global_workgroup.retired_records[name] = tuple(
                    dict.fromkeys((*prior, *paths))
                )

    async def start_experimenter(self) -> ExperimenterAgent | None:
        """Reactivate a dormant `ExperimenterAgent` if available, else launch and seed one in `experimenters`.

        Launch flow:
            reactivate healthy `dormant_members` first (discarding `FAILED` / model-exhausted ones)
                --> else claim `saved_experimenter_names` identity (or allocate fresh in `experimenters`)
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

        active_names = {member.agent_name for member in (*self.members, *self.dormant_members)}
        saved_member_name: str | None = None
        while self.saved_experimenter_names:
            candidate_name = self.saved_experimenter_names.popleft()
            if candidate_name not in active_names:
                saved_member_name = candidate_name
                break
        created_group: Workgroup | None = None
        persisted_member_name: str | None = None
        succeeded = False
        failed_by_quota = False

        async def create_and_seed() -> ExperimenterAgent | None:
            nonlocal created_group, persisted_member_name
            group = created_group = self.ensure_experimenter_workgroup(EXPERIMENTERS_WORKGROUP_NAME)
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
                    set(created_group.agents)
                    if created_group is not None
                    else set()
                )
                if (
                    not failed_by_quota
                    and saved_member_name is not None
                    and saved_member_name not in live_names
                ):
                    self.saved_experimenter_names.appendleft(saved_member_name)
                elif (
                    not failed_by_quota
                    and persisted_member_name is not None
                    and persisted_member_name not in live_names
                ):
                    self.saved_experimenter_names.appendleft(persisted_member_name)
