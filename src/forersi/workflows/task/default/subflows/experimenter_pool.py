# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Worker-pool sizing, wave dispatch, PID/timer polling, and failover for `Experimenter`s."""

from __future__ import annotations

import asyncio
from collections import Counter, deque
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, ClassVar, cast

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import (
    AgentNonRetryableTurnError,
    AgentQuotaExhaustedError,
    AgentState,
    AgentTransientTurnError,
    AgentTurnError,
    extract_quota_errors,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationPool
from forersi.workflow_runtimes.workgroup import Workgroup

from ..agents.experimenter import ExperimenterAgent
from ..checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    ExperimentQueueHint,
    InterruptedRunCheckpoint,
    TaskDefaultWorkflowCheckpoint,
)
from .experiment_leases import (
    cleanup_blocked_units,
    clear_member_deferrals,
    detach_member_warm_ownership,
    free_units,
    interrupted_item_units,
    member_warm_affinity,
    ordered_waiting_ids,
    record_unit_warm_state,
    reusable_member_units,
)
from .experiment_recovery import (
    adopt_interrupted_runs_async,
    discard_experimenter_member,
    failover_exhausted_experimenter,
    has_spawnable_saved_inbox,
    purge_exhausted_saved_experimenter,
    reactivatable_dormant_experimenters,
    recover_transient_experimenter,
    requeue_saved_experiment,
    restore_from_checkpoint,
    retire_removed_experimenter_role,
    settle_abandoned_member_affinities,
    settle_failed_member_runs,
    snapshot_interrupted_runs,
    sync_experimenter_workgroup,
)
from .experiment_tracking import (
    EXTERNAL_CAPACITY_BACKOFF_SECONDS,
    MIN_OVERRUN_CHECK_SECONDS,
    PID_POLL_INTERVAL_SECONDS,
    PID_STALL_CHECK_INTERVAL_SECONDS,
    ExperimentEntry,
    MemberCapacityMode,
    UnitWarmState,
    derive_resource_units,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision, TaskSubmission

    from ..workflow import TaskDefaultWorkflow

__all__ = ["ExperimenterPoolBase"]


class ExperimenterPoolBase:
    """Manage resident `Experimenter` workers, quota resizing, PID polling, and wave dispatch."""

    TEAM_RECOVERY_BACKOFF_SCHEDULE_SECONDS: ClassVar[tuple[float, ...]] = (15.0, 30.0, 60.0, 120.0)

    workflow: TaskDefaultWorkflow
    workspace_id: str
    exploration_pool: ExplorationPool
    entries: dict[str, ExperimentEntry]
    active_background_work_ids: set[str]
    parent_background_work_ids: set[str]
    restored_pins: dict[str, InterruptedRunCheckpoint]
    restored_hints: dict[str, ExperimentQueueHint]
    resource_units: dict[str, str]
    unit_warm_states: dict[str, UnitWarmState]
    members: list[ExperimenterAgent]
    dormant_members: list[ExperimenterAgent]
    busy_members: set[ExperimenterAgent]
    active_menu_members: set[ExperimenterAgent]
    member_capacity: dict[ExperimenterAgent, MemberCapacityMode]
    saved_experimenter_names: deque[str]
    pending_team_revision: TaskRevision | None
    prepared_team_revision: TaskRevision | None
    retiring_in_flight: set[ExperimenterAgent]
    starting_groups: set[asyncio.Task[object]]
    running: bool
    runbook_study_attempted: bool
    runbook_study_in_progress: bool
    runbook_challenged: bool
    infra_turn_in_progress: bool
    cleanup_in_progress: bool
    last_cleanup_attempt_at: float
    consecutive_team_failures: int
    team_recovery_not_before: float
    member_retry_not_before: dict[ExperimenterAgent, float]
    pid_refresh_lock: asyncio.Lock
    calibration_history: list[dict[str, object]]
    dispatch_requested: asyncio.Event
    tracking_changed: asyncio.Event

    # Business-flow coroutines implemented by `ExperimentSubflow`:
    async def select_and_measure_menu(
        self,
        member: ExperimenterAgent,
        menu_item_ids: tuple[str, ...],
        *,
        wave_index: int = 1,
        wave_size: int = 1,
        wave_peers: tuple[str, ...] = (),
        triage_only: bool = False,
    ) -> None:
        """Let `member` self-select, assess, or evaluate items from `menu_item_ids`."""
        raise NotImplementedError

    async def measure_exploration_items(
        self, member: ExperimenterAgent, exploration_item_ids: tuple[str, ...]
    ) -> None:
        """Run evaluation and report collection for `exploration_item_ids` on `member`."""
        raise NotImplementedError

    async def check_member_experiments(
        self, member: ExperimenterAgent, due_ids: tuple[str, ...]
    ) -> None:
        """Check live or settled background experiments `due_ids` owned by `member`."""
        raise NotImplementedError

    async def reclaim_member_cleanup_holds(
        self, member: ExperimenterAgent, cleanup_ids: tuple[str, ...]
    ) -> None:
        """Reclaim cleanup holds `cleanup_ids` on `member` before new measurements launch."""
        raise NotImplementedError

    def pool_cleanup_pending_ids(self) -> tuple[str, ...]:
        """Return candidate IDs awaiting remote or local resource cleanup."""
        raise NotImplementedError

    def is_stopping(self) -> bool:
        """Return True when the task stopped or a resumable stop/pause signal was raised."""
        return self.workflow.task.should_stop or self.workflow.stop_requested.is_set()

    def wake_dispatchers(self) -> None:
        """Wake both `ExperimentSubflow` and `ExplorationSubflow` dispatchers."""
        self.dispatch_requested.set()
        if hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()

    def wake_if_lazy_work_pending(self) -> None:
        """Wake `ExperimentSubflow` when unspawned lazy-resume slots receive runnable work."""
        if (
            not self.members
            and not self.starting_groups
            and self.pending_team_revision is None
            and self.has_runnable_team_work()
        ):
            self.dispatch_requested.set()

    def is_member_unusable(self, member: ExperimenterAgent) -> bool:
        """Return True when `member` failed or its configured harness/model pair is quota-exhausted."""
        config = member.agent_runtime.agent_config
        return member.state == AgentState.FAILED or self.workflow.agent_scheduler.is_pair_exhausted(
            canonical_harness_name(config.harness), config.model
        )

    async def prepare_experiment_team(self, revision: TaskRevision) -> None:
        """Size the resident Experimenter pool and refresh `resource_units` for `revision`."""
        subflow = cast("Any", self)
        if self.is_stopping():
            return
        self.sync_resource_units(revision)

        if self.workflow.has_team_experimenter(revision):
            for entry in self.entries.values():
                if entry.mode == "external" and entry.phase == "queued":
                    entry.mode = "team"
        team_size = self.target_team_size_for(revision)
        if team_size > 0 and not self.workflow.initial_reference_resolved.is_set():
            await self.workflow.wait_for_first_signal(
                self.workflow.initial_reference_resolved.wait(),
                self.workflow.stop_requested.wait(),
            )
            if self.is_stopping() or self.pending_team_revision is not revision:
                return
        try:
            await self.resize_team(revision, team_size)
            if self.is_stopping() or self.pending_team_revision is not revision:
                return
            await adopt_interrupted_runs_async(subflow)
            for member in tuple(self.members):
                if member.state == AgentState.FAILED and member not in self.busy_members:
                    settle_failed_member_runs(subflow, member)
            if self.pending_team_revision is revision:
                if any(member.state == AgentState.FAILED for member in self.members):
                    if self.consecutive_team_failures < self.workflow.config.max_attempts:
                        self.record_startup_backoff("Experimenter startup left FAILED member(s)")
                        return
                    raise AgentTransientTurnError("Experimenter startup failed repeatedly.")
                # Only clear startup retry wait here; `consecutive_team_failures` resets only after
                # an actual Experimenter LLM turn succeeds so crash-after-start loops escalate backoff.
                self.team_recovery_not_before = 0.0
                self.prepared_team_revision = revision
                for entry in self.entries.values():
                    entry.deferred_by.clear()
                if not self.has_pending_retirements(team_size):
                    self.pending_team_revision = None
                self.workflow.save_checkpoint()
                self.wake_dispatchers()
        except AgentTransientTurnError as error:
            if self.consecutive_team_failures < self.workflow.config.max_attempts:
                self.record_startup_backoff(f"Experimenter startup hit transient error ({error})")
                return
            self.workflow.shutting_down = True
            raise
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise

    def sync_resource_units(self, revision: TaskRevision) -> None:
        """Synchronously update `resource_units` and prune removed unit IDs from held leases."""
        self.resource_units = derive_resource_units(revision.task_submission)
        for entry in self.entries.values():
            if entry.leased_units:
                entry.leased_units = tuple(
                    unit for unit in entry.leased_units if unit in self.resource_units
                )

    def target_team_size_for(self, revision: TaskRevision) -> int:
        """Return the desired resident Experimenter pool size for `revision`."""
        if not self.workflow.has_team_experimenter(revision):
            return 0
        scheduler = self.workflow.agent_scheduler
        quota = scheduler.max_concurrent_workgroups((ExperimenterAgent,))
        units = derive_resource_units(revision.task_submission)
        if quota == "unlimited":
            return len(units)
        max_slots = scheduler.max_role_slots(ExperimenterAgent, quota)
        if scheduler.is_role_elastic(ExperimenterAgent) and max_slots is not None:
            return min(max(int(quota), len(units)), max_slots)
        return int(quota)

    def is_member_retirable(self, member: ExperimenterAgent) -> bool:
        """Return True when `member` is idle (or `FAILED`) and holds no active experiment assignment."""
        if member in self.busy_members:
            return False
        if member.state == AgentState.FAILED:
            return True
        return not any(
            entry.is_active_assignment and entry.owner is member for entry in self.entries.values()
        )

    def has_pending_retirements(self, team_size: int) -> bool:
        """Return True when any active member still exceeds `team_size`, failed, or holds an over-quota slot."""
        if len(self.members) > team_size:
            return True
        return (
            self.workflow.agent_scheduler.select_agent_to_retire(self.members, capacity=team_size)
            is not None
        )

    def planned_retiring_members(self) -> frozenset[ExperimenterAgent]:
        """Return the subset of `self.members` slated to drain and retire under `pending_team_revision`."""
        planned: set[ExperimenterAgent] = {
            *self.retiring_in_flight,
            *(m for m in self.members if self.is_member_unusable(m)),
        }
        if (revision := self.pending_team_revision) is None:
            return frozenset(planned)
        target_size = self.target_team_size_for(revision)
        ordered = sorted(self.members, key=self.is_member_retirable)
        scheduler = self.workflow.agent_scheduler
        slot_counts = Counter(scheduler.active_agents.values())
        for member in reversed(ordered):
            if member in planned:
                continue
            slot = scheduler.active_agents.get(member)
            limit = scheduler.quotas.get(slot[0], {}).get(slot[1], 0) if slot else 0
            if slot is None or (limit != "unlimited" and slot_counts[slot] > int(limit)):
                planned.add(member)
                if slot is not None:
                    slot_counts[slot] -= 1
        remaining = [m for m in ordered if m not in planned]
        planned.update(remaining[max(0, target_size) :])
        return frozenset(planned)

    def should_run_team_preparation(self, revision: TaskRevision) -> bool:
        """Return True when `revision` needs its initial sync or now has a newly idle surplus member to retire."""
        if self.team_recovery_not_before > 0.0 and monotonic() < self.team_recovery_not_before:
            return False
        if self.prepared_team_revision is not revision:
            return True
        team_size = self.target_team_size_for(revision)
        if len(self.members) < team_size:
            return True
        retirable = [m for m in self.members if self.is_member_retirable(m)]
        idle_capacity = max(0, len(retirable) - max(0, len(self.members) - team_size))
        return (
            self.workflow.agent_scheduler.select_agent_to_retire(retirable, capacity=idle_capacity)
            is not None
        )

    def record_startup_backoff(self, summary: str) -> None:
        """Increment `consecutive_team_failures`, log recovery backoff, and wake the dispatcher."""
        self.consecutive_team_failures += 1
        backoff = self.next_team_recovery_backoff()
        logger.warning(
            "{} (recovery {}/{}); backing off {:.0f}s before retry.",
            summary,
            self.consecutive_team_failures,
            self.workflow.config.max_attempts,
            backoff,
        )
        self.schedule_team_recovery(backoff_seconds=backoff)
        self.dispatch_requested.set()

    def next_team_recovery_backoff(self) -> float:
        """Return bounded exponential backoff (`15s -> 30s -> 60s -> 120s`) for consecutive failures."""
        schedule = self.TEAM_RECOVERY_BACKOFF_SCHEDULE_SECONDS
        index = min(max(0, self.consecutive_team_failures - 1), len(schedule) - 1)
        return schedule[index]

    def schedule_team_recovery(
        self,
        *,
        backoff_seconds: float = 0.0,
        clear_backoff: bool = False,
    ) -> None:
        """Schedule a team-pool recovery pass without clobbering active backoff unless `clear_backoff=True`."""
        if (current := self.workflow.task.current_task) is not None:
            self.pending_team_revision = current
            self.prepared_team_revision = None
            if backoff_seconds > 0.0:
                self.team_recovery_not_before = max(
                    self.team_recovery_not_before,
                    monotonic() + backoff_seconds,
                )
                self.tracking_changed.set()
            elif clear_backoff:
                self.team_recovery_not_before = 0.0

    async def resize_team(self, revision: TaskRevision, team_size: int) -> None:
        """Park idle surplus Experimenters dormant, discard failed/removed ones, and scale up to `team_size`."""
        subflow = cast("Any", self)
        scheduler = self.workflow.agent_scheduler
        role_removed = not self.workflow.has_team_experimenter(revision)
        while self.pending_team_revision is revision and not self.is_stopping():
            retirable = [m for m in self.members if self.is_member_retirable(m)]
            idle_capacity = max(0, len(retirable) - max(0, len(self.members) - team_size))
            retiring = scheduler.select_agent_to_retire(retirable, capacity=idle_capacity)
            if retiring is None:
                break
            self.retiring_in_flight.add(retiring)
            try:
                unusable = self.is_member_unusable(retiring)
                if unusable or role_removed:
                    await discard_experimenter_member(subflow, retiring, clear_saved_name=unusable)
                else:
                    await retiring.park_in_place()
                    if retiring not in self.dormant_members:
                        self.dormant_members.append(retiring)
                    if retiring in self.members:
                        self.members.remove(retiring)
                    self.member_capacity.pop(retiring, None)
                    detach_member_warm_ownership(subflow, retiring)
                    clear_member_deferrals(subflow, retiring)
            finally:
                self.retiring_in_flight.discard(retiring)
            settle_abandoned_member_affinities(
                subflow, retiring, "Experimenter retired before resuming interrupted measurement."
            )
            self.workflow.save_checkpoint()
        if role_removed and self.pending_team_revision is revision and not self.is_stopping():
            await retire_removed_experimenter_role(subflow)

        while (
            len(self.members) < team_size
            and self.pending_team_revision is revision
            and not self.is_stopping()
        ):
            batch_size = (
                1
                if self.dormant_members
                or (self.workflow.needs_runbook_study() and not self.runbook_study_attempted)
                else team_size - len(self.members)
            )
            pending = {asyncio.create_task(self.start_experimenter()) for _ in range(batch_size)}
            started_any = False
            quota_exhausted: list[AgentQuotaExhaustedError] = []
            cancelled_error: asyncio.CancelledError | None = None
            fatal_error: BaseException | None = None
            try:
                while pending:
                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for finished in done:
                        if finished.cancelled():
                            cancelled_error = cancelled_error or asyncio.CancelledError()
                        elif (exc := finished.exception()) is not None:
                            if q_errs := extract_quota_errors(exc):
                                quota_exhausted.extend(q_errs)
                            elif fatal_error is None:
                                fatal_error = exc
                        elif (outcome := finished.result()) is not None:
                            self.members.append(outcome)
                            started_any = True
                            self.workflow.save_checkpoint()
                            self.dispatch_requested.set()
            except asyncio.CancelledError:
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                raise
            if err := cancelled_error or fatal_error:
                raise err
            if quota_exhausted:
                recovered: list[bool] = []
                group_for_purge = self.workflow.workgroups.workgroups_by_name.get(
                    EXPERIMENTERS_WORKGROUP_NAME
                )
                for item in quota_exhausted:
                    if item.agent is None:
                        continue
                    slot_recovered = await scheduler.report_quota_exhausted(
                        item.agent, reason=str(item)
                    )
                    recovered.append(slot_recovered)
                    agent_config = item.agent.agent_runtime.agent_config
                    pair_retained = slot_recovered and not scheduler.is_pair_exhausted(
                        canonical_harness_name(agent_config.harness), agent_config.model
                    )
                    if pair_retained:
                        if item.agent.agent_name not in self.saved_experimenter_names:
                            self.saved_experimenter_names.appendleft(item.agent.agent_name)
                    elif group_for_purge is not None:
                        purge_exhausted_saved_experimenter(
                            cast("Any", self), group_for_purge, item.agent.agent_name
                        )
                if recovered and all(recovered):
                    updated_quota = scheduler.max_concurrent_workgroups((ExperimenterAgent,))
                    team_size = (
                        len(self.resource_units) if updated_quota == "unlimited" else updated_quota
                    )
                    logger.warning(
                        "Model quota exhausted while starting Experimenter; failing over to remaining healthy model slots: {}",
                        quota_exhausted[0],
                    )
                    continue
                raise quota_exhausted[0]
            if not started_any:
                return

    def request_team_update(
        self,
        previous: TaskRevision | None,
        revision: TaskRevision,
    ) -> None:
        """Schedule team resizing and pool refresh when `submit_task` changes quotas or `experiment_resources`."""
        sync_experimenter_workgroup(cast("Any", self), EXPERIMENTERS_WORKGROUP_NAME)
        revisions = self.workflow.task.task_revisions
        prior = previous or (
            revisions[-2] if len(revisions) >= 2 and revisions[-1] is revision else None
        )
        has_team = self.workflow.has_team_experimenter
        if prior is None or has_team(prior) != has_team(revision):
            self.workflow.refresh_unbound_explorer_prompts()
        submission = revision.task_submission
        has_failed = any(member.state == AgentState.FAILED for member in self.members)
        role = ExperimenterAgent.role_name
        same_roles = False
        if previous is not None and not has_failed:
            prev_sub = previous.task_submission
            eff_roles = self.workflow.effective_team_roles
            same_roles = eff_roles(submission.agent_team.roles).get(role) == eff_roles(
                prev_sub.agent_team.roles
            ).get(role)
            if (
                same_roles
                and submission.constraints.resources.experiment_resources
                == prev_sub.constraints.resources.experiment_resources
                and submission.agent_team.elastic_slots == prev_sub.agent_team.elastic_slots
            ):
                return
        self.consecutive_team_failures = 0
        self.team_recovery_not_before = 0.0
        self.member_retry_not_before.clear()
        self.sync_resource_units(revision)
        self.pending_team_revision = revision
        self.prepared_team_revision = None
        if not same_roles:
            for launch_task in tuple(self.starting_groups):
                launch_task.cancel()
            self.starting_groups.clear()
        self.wake_dispatchers()

    def validate_execution_mode(self, submission: TaskSubmission) -> None:
        """Reject removing `Experimenter` from `agent_team.roles` while team entries remain unsettled."""
        roles = self.workflow.effective_team_roles(submission.agent_team.roles)
        if not roles.get(ExperimenterAgent.role_name) and any(
            entry.mode == "team" for entry in self.entries.values()
        ):
            raise ValueError(
                "Finish the team measurements before switching to external execution. "
                "Set the Experimenter quota to zero to pause new starts."
            )

    async def watch_running_experiments(self) -> None:
        """Poll tracked local PIDs, reminder timers, and external-capacity backoff deadlines."""
        next_reconciliation = monotonic() + PID_STALL_CHECK_INTERVAL_SECONDS
        while not self.is_stopping():
            self.tracking_changed.clear()
            now = monotonic()
            if now >= next_reconciliation:
                self.dispatch_requested.set()
                next_reconciliation = now + PID_STALL_CHECK_INTERVAL_SECONDS
            cleanup_retry_at = (
                self.last_cleanup_attempt_at + EXTERNAL_CAPACITY_BACKOFF_SECONDS
                if self.last_cleanup_attempt_at > 0.0
                and not self.cleanup_in_progress
                and bool(self.pool_cleanup_pending_ids())
                else 0.0
            )
            next_wakeup = next_reconciliation
            for member_obj, retry_at in tuple(self.member_retry_not_before.items()):
                if member_obj not in self.members or now >= retry_at:
                    self.member_retry_not_before.pop(member_obj, None)
                    self.dispatch_requested.set()
                else:
                    next_wakeup = min(next_wakeup, retry_at)
            for attr, deadline in (
                ("team_recovery_not_before", self.team_recovery_not_before),
                ("last_cleanup_attempt_at", cleanup_retry_at),
            ):
                if deadline > 0.0:
                    if now >= deadline:
                        setattr(self, attr, 0.0)
                        self.dispatch_requested.set()
                    else:
                        next_wakeup = min(next_wakeup, deadline)
            for b_entry in tuple(self.entries.values()):
                if b_entry.is_team_waiting and b_entry.retry_not_before > 0.0:
                    if now >= b_entry.retry_not_before:
                        b_entry.retry_not_before = 0.0
                        b_entry.deferred_by.clear()
                        self.dispatch_requested.set()
                    else:
                        next_wakeup = min(next_wakeup, b_entry.retry_not_before)
            await self.refresh_active_run_pids_async(now)
            for entry in tuple(self.entries.values()):
                if entry.phase != "running" or (run := entry.running) is None:
                    continue
                if entry.retry_not_before > 0.0:
                    if now < entry.retry_not_before:
                        next_wakeup = min(next_wakeup, entry.retry_not_before)
                        continue
                    entry.retry_not_before = 0.0
                _, estimated_seconds = self.item_artifacts_and_estimate(entry.exploration_id)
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
                next_wakeup = min(next_wakeup, wake_at)

            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self.workflow.wait_for_first_signal(
                        self.tracking_changed.wait(),
                        self.workflow.stop_requested.wait(),
                    ),
                    timeout=max(0.2, next_wakeup - monotonic()),
                )

    async def refresh_active_run_pids_async(self, now: float) -> None:
        """Serialize off-thread `run.refresh_pid` probes across `watch_running_experiments` and dispatch."""
        async with self.pid_refresh_lock:
            for entry in tuple(self.entries.values()):
                if (
                    entry.mode != "team"
                    or entry.phase != "running"
                    or (run := entry.running) is None
                ):
                    continue
                artifacts_dir, estimated = self.item_artifacts_and_estimate(entry.exploration_id)
                await asyncio.to_thread(
                    run.refresh_pid, now, artifacts_dir=artifacts_dir, estimated_seconds=estimated
                )
                if run.exited_at is not None:
                    self.finish_background_active_work(entry.exploration_id, ended_at=run.exited_at)

    def dispatch_to_idle_experimenters(
        self,
        tasks: asyncio.TaskGroup,
        *,
        refresh_pids: bool = True,
    ) -> None:
        """Dispatch due checks, mandatory `#0`/resumed pins, candidate waves, or inbox requests."""
        subflow = cast("Any", self)
        dispatch_now = monotonic()
        idle_entries: list[tuple[int, int, ExperimenterAgent]] = []
        for index, member in enumerate(self.members):
            if member in self.busy_members or member.state in (
                AgentState.RETIRED,
                AgentState.FAILED,
            ):
                continue
            if (member_backoff := self.member_retry_not_before.get(member, 0.0)) > 0.0:
                if dispatch_now < member_backoff:
                    continue
                self.member_retry_not_before.pop(member, None)
            idle_entries.append((len(self.member_running_ids(member)), index, member))
        idle_entries.sort()

        idle_for_cleanup: list[ExperimenterAgent] = []
        available_members: list[ExperimenterAgent] = []
        member_order: dict[ExperimenterAgent, int] = {}
        retiring_set = self.planned_retiring_members()
        can_claim = self.can_start_measurements
        for _, index, member in idle_entries:
            if self.is_stopping():
                return
            if due_ids := self.due_running_ids(member, refresh_pids=refresh_pids):
                self.busy_members.add(member)
                tasks.create_task(self.check_member_experiments(member, due_ids))
                continue
            idle_for_cleanup.append(member)
            if can_claim and member not in retiring_set:
                available_members.append(member)
                member_order[member] = index

        def maybe_dispatch_inbox_request() -> bool:
            if (
                self.infra_turn_in_progress
                or not can_claim
                or not available_members
                or self.is_stopping()
            ):
                return False
            eligible = [
                member for member in available_members if member.has_actionable_inbox_request()
            ]
            if not eligible:
                return False
            target = min(eligible, key=lambda member: self.member_capacity.get(member) == "paused")
            self.infra_turn_in_progress = True
            self.busy_members.add(target)
            available_members.remove(target)
            tasks.create_task(self.run_member_infrastructure_turn(target))
            return True

        if not idle_for_cleanup:
            return
        if not self.resource_units:
            if maybe_dispatch_inbox_request() and hasattr(self.workflow, "exploration"):
                self.workflow.exploration.wake_dispatcher()
            return

        total_units = len(self.resource_units)
        now = monotonic()
        pinned_batches: dict[ExperimenterAgent, list[str]] = {}

        # Keep cleanup from starving behind an endless stream of new measurements.
        cleanup_ids = self.pool_cleanup_pending_ids()
        if (
            cleanup_ids
            and not self.cleanup_in_progress
            and (
                self.last_cleanup_attempt_at <= 0.0
                or now - self.last_cleanup_attempt_at >= EXTERNAL_CAPACITY_BACKOFF_SECONDS
            )
        ):
            oldest = min((self.entries[cid] for cid in cleanup_ids), key=lambda e: e.cleanup_since)
            reclaimer = min(
                idle_for_cleanup,
                key=lambda m: (m in retiring_set, m.agent_name == oldest.last_reclaimer),
            )
            for cid in cleanup_ids:
                self.entries[cid].last_reclaimer = reclaimer.agent_name
            self.cleanup_in_progress = True
            self.busy_members.add(reclaimer)
            if reclaimer in available_members:
                available_members.remove(reclaimer)
            tasks.create_task(self.reclaim_member_cleanup_holds(reclaimer, cleanup_ids))

        # Stage 1: Settle mandatory non-choice head items (`#0` baseline & `resume_pin` recoveries).
        for item_id in (
            cid
            for cid in ordered_waiting_ids(subflow, now=now)
            if cid == BASELINE_ID or self.entries[cid].resume_pin is not None
        ):
            if not available_members or self.is_stopping():
                break
            entry = self.entries[item_id]
            item = self.exploration_pool.get(item_id)
            needed = 1 if (raw_need := max(1, item.required_units)) > total_units else raw_need
            free = free_units(subflow)
            ordered_candidates = sorted(
                available_members,
                key=lambda m: (
                    -member_warm_affinity(subflow, item, m, free, now),
                    len(self.member_running_ids(m)) + len(pinned_batches.get(m, ())),
                    member_order[m],
                ),
            )
            for member in ordered_candidates:
                if member in entry.deferred_by or not self.accepts_experiment_member(entry, member):
                    continue
                existing_batch = pinned_batches.get(member, ())
                if existing_batch and (item_id == BASELINE_ID or BASELINE_ID in existing_batch):
                    continue
                has_load = bool(self.member_running_ids(member)) or bool(existing_batch)
                if (
                    self.member_capacity.get(member, "normal") == "paused"
                    and has_load
                    and entry.resume_pin is None
                ):
                    continue
                combined_free = tuple(
                    dict.fromkeys((*interrupted_item_units(subflow, item_id, member), *free))
                )
                if len(combined_free) >= needed:
                    entry.assign_launch(member, combined_free[:needed], monotonic())
                    pinned_batches.setdefault(member, []).append(item_id)
                    break

        for member, item_ids in pinned_batches.items():
            self.busy_members.add(member)
            if member in available_members:
                available_members.remove(member)
            tasks.create_task(self.measure_exploration_items(member, tuple(item_ids)))

        # Stage 2: Wake idle Experimenters into a candidate menu self-selection wave.
        waiting_candidates = [
            cid
            for cid in ordered_waiting_ids(subflow, now=now)
            if cid != BASELINE_ID and self.entries[cid].resume_pin is None
        ]
        woke_menu = False
        if available_members and waiting_candidates and not self.is_stopping():
            usable_free, has_coalescing = self.usable_menu_free_units()
            actionable_by_member: dict[ExperimenterAgent, tuple[str, ...]] = {}
            actionable_union: set[str] = set()
            for member in available_members:
                if act_ids := self.actionable_menu_ids(
                    member,
                    waiting_candidates,
                    usable_free=usable_free,
                    has_coalescing_hold=has_coalescing,
                ):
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
                        and bool(reusable_member_units(subflow, m))
                    )
                    if not has_coalescing
                    else 0
                )
                needed_slots = max(
                    0,
                    min(len(actionable_union), len(usable_free) + multiplex_slots)
                    - len(uncommitted_menu),
                )
                if (wave_size := min(len(eligible_members), needed_slots)) > 0:

                    def member_wave_key(m: ExperimenterAgent) -> tuple[int, bool, int, int]:
                        best_warm = max(
                            (
                                member_warm_affinity(
                                    subflow, self.exploration_pool.get(cid), m, usable_free, now
                                )
                                for cid in actionable_by_member[m]
                            ),
                            default=0,
                        )
                        is_mux = not usable_free and self.member_capacity.get(m) == "multiplex_once"
                        return (
                            -best_warm,
                            not is_mux,
                            len(self.member_running_ids(m)),
                            member_order[m],
                        )

                    wave_members = sorted(eligible_members, key=member_wave_key)[:wave_size]
                    all_wave_members = [*uncommitted_menu, *wave_members]
                    menu_snapshot = tuple(waiting_candidates)
                    for wave_idx, member in enumerate(wave_members):
                        member.turn_settled_ids.clear()
                        member.turn_claimed_ids.clear()
                        self.busy_members.add(member)
                        self.active_menu_members.add(member)
                        available_members.remove(member)
                        peers = tuple(
                            peer.get_full_name() for peer in all_wave_members if peer is not member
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

        # Stage 3: When all hardware units are busy (`not woke_menu`), wake 1 idle Experimenter to
        # prune noise, fast-bounce defects, and pre-rank `>= 2` unassessed candidates in background.
        if (
            not woke_menu
            and not self.active_menu_members
            and can_claim
            and waiting_candidates
            and not self.is_stopping()
        ):
            unassessed_waiting = [
                cid
                for cid in waiting_candidates
                if self.entries[cid].hint.assessed_gain_pct is None
                and not self.entries[cid].hint.deferred
            ]
            triage_candidates = [
                m
                for m in available_members
                if m not in self.busy_members
                and self.member_capacity.get(m) != "paused"
                and type(m).run_experiments is ExperimenterAgent.run_experiments
            ]
            if len(unassessed_waiting) >= 2 and triage_candidates:
                triage_member = min(
                    triage_candidates,
                    key=lambda m: (len(self.member_running_ids(m)), member_order[m]),
                )
                triage_member.turn_settled_ids.clear()
                triage_member.turn_claimed_ids.clear()
                triage_member.turn_assessed_ids.clear()
                self.busy_members.add(triage_member)
                self.active_menu_members.add(triage_member)
                available_members.remove(triage_member)
                tasks.create_task(
                    self.select_and_measure_menu(
                        triage_member, tuple(waiting_candidates), triage_only=True
                    )
                )
                woke_menu = True

        if available_members:
            woke_menu = maybe_dispatch_inbox_request() or woke_menu
        if (pinned_batches or woke_menu) and hasattr(self.workflow, "exploration"):
            self.workflow.exploration.wake_dispatcher()

    async def run_member_infrastructure_turn(self, member: ExperimenterAgent) -> None:
        """Execute one targeted teammate or Watchdog infrastructure maintenance turn on `member`."""
        subflow = cast("Any", self)
        try:
            if not self.is_stopping():
                await member.study_framework(
                    self.workflow.task.current_revision_file, maintenance_mode="inbox_request"
                )
                if not self.is_stopping():
                    self.consecutive_team_failures = 0
                    if self.pending_team_revision is None:
                        self.team_recovery_not_before = 0.0
                    self.member_retry_not_before.pop(member, None)
                    await subflow.maybe_rotate_settled_experimenter(member)
        except AgentQuotaExhaustedError as error:
            await failover_exhausted_experimenter(subflow, member, error)
        except AgentTransientTurnError as error:
            await recover_transient_experimenter(subflow, member, error)
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        finally:
            self.infra_turn_in_progress = False
            self.busy_members.discard(member)
            settle_failed_member_runs(subflow, member)
            self.workflow.save_checkpoint()
            if not self.workflow.shutting_down:
                self.wake_dispatchers()

    def usable_menu_free_units(self) -> tuple[tuple[str, ...], bool]:
        """Return `(free_units, has_coalescing_hold)` without freezing free units away from 1-unit menu items."""
        subflow = cast("Any", self)
        free = free_units(subflow)
        if not free:
            return (), False
        total_units = max(1, len(self.resource_units))
        healthy_pool_size = total_units - len(cleanup_blocked_units(subflow))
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
        subflow = cast("Any", self)
        cap_mode = self.member_capacity.get(member, "normal")
        if cap_mode == "paused" and bool(self.member_running_ids(member)):
            return ()
        total_units = max(1, len(self.resource_units))
        can_multiplex = (
            not has_coalescing_hold
            and cap_mode == "multiplex_once"
            and bool(reusable_member_units(subflow, member))
        )
        actionable: list[str] = []
        for cid in candidate_ids:
            entry = self.entries.get(cid)
            if entry is None or not entry.is_team_waiting or member in entry.deferred_by:
                continue
            raw_need = max(1, self.exploration_pool.get(cid).required_units)
            needed = 1 if raw_need > total_units else raw_need
            if len(usable_free) >= needed or (needed == 1 and can_multiplex):
                actionable.append(cid)
        return tuple(actionable)

    def has_actionable_menu_capacity(self, member: ExperimenterAgent) -> bool:
        """Return True while at least one unclaimed candidate can still be claimed by `member`."""
        if not self.can_start_measurements:
            return False
        waiting = [
            cid
            for cid in ordered_waiting_ids(cast("Any", self))
            if cid != BASELINE_ID and self.entries[cid].resume_pin is None
        ]
        if not waiting:
            return False
        free, has_coalescing = self.usable_menu_free_units()
        return bool(
            self.actionable_menu_ids(
                member, waiting, usable_free=free, has_coalescing_hold=has_coalescing
            )
        )

    def restore_from_checkpoint(self, checkpoint: TaskDefaultWorkflowCheckpoint) -> None:
        """Restore prioritized resident Experimenter group names and saved resume state."""
        restore_from_checkpoint(cast("Any", self), checkpoint)

    def requeue_saved_experiment(self, exploration_item_id: str) -> asyncio.Future[str]:
        """Re-enqueue or settle a `queued_for_experiment` or `experimenting` item on session resume."""
        return requeue_saved_experiment(cast("Any", self), exploration_item_id)

    def snapshot_interrupted_runs(self) -> dict[str, InterruptedRunCheckpoint]:
        """Serialize resumable interrupted, live, and cleanup-pending leases for `checkpoint.json`."""
        return snapshot_interrupted_runs(cast("Any", self))

    def snapshot_queue_hints(self) -> dict[str, ExperimentQueueHint]:
        """Serialize active queued-item scheduling hints for `checkpoint.json`."""
        snapshots = {
            item_id: hint.model_copy(deep=True) for item_id, hint in self.restored_hints.items()
        }
        for item_id, entry in self.entries.items():
            is_saved_hint = entry.mode == "team" and entry.phase != "cleanup_pending"
            if is_saved_hint and entry.hint.is_non_default:
                snapshots[item_id] = entry.hint.model_copy(deep=True)
        return snapshots

    def snapshot_calibration_history(self) -> list[dict[str, object]]:
        """Serialize recent Experimenter prediction-calibration rows for `checkpoint.json`."""
        return [dict(row) for row in self.calibration_history[-12:]]

    def has_runnable_team_work(self) -> bool:
        """Return True when any team entry or spawnable/live targeted inbox request is runnable."""
        if any(
            entry.mode == "team"
            and (entry.phase != "cleanup_pending" or bool(self.pool_cleanup_pending_ids()))
            for entry in self.entries.values()
        ):
            return True
        current_task = self.workflow.task.current_task
        if (
            current_task is None
            or not self.workflow.agent_scheduler.has_healthy_role_quota(ExperimenterAgent)
            or (team_size := self.target_team_size_for(current_task)) <= 0
        ):
            return False
        retiring = self.planned_retiring_members()
        if any(
            member not in retiring and member.has_actionable_inbox_request()
            for member in self.members
        ):
            return True
        if (open_slots := team_size - len(self.members)) <= 0:
            return False
        reactivatable = reactivatable_dormant_experimenters(cast("Any", self))
        if any(dormant.has_actionable_inbox_request() for dormant in reactivatable[:open_slots]):
            return True
        return has_spawnable_saved_inbox(cast("Any", self), open_slots - len(reactivatable))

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

    def due_running_ids(
        self, member: ExperimenterAgent, *, refresh_pids: bool = True
    ) -> tuple[str, ...]:
        """Return `member`'s tracked background runs whose PID exited, stalled, overran, or became due."""
        now = monotonic()
        due: list[str] = []
        for item_id, entry in self.entries.items():
            if (
                entry.phase != "running"
                or entry.owner is not member
                or (run := entry.running) is None
            ):
                continue
            if entry.retry_not_before > 0.0:
                if now < entry.retry_not_before:
                    continue
                entry.retry_not_before = 0.0
            if refresh_pids:
                artifacts_dir, estimated = self.item_artifacts_and_estimate(item_id)
                run.refresh_pid(now, artifacts_dir=artifacts_dir, estimated_seconds=estimated)
                if run.exited_at is not None:
                    self.finish_background_active_work(item_id, ended_at=run.exited_at)
            if run.pid_exited or now >= run.next_check_at:
                due.append(item_id)
        return tuple(due)

    @property
    def is_wave0_runbook_blocking(self) -> bool:
        """Return True while `ExperimentSubflow` is running or queued to bring up `experiment_runbook.md`."""
        if self.runbook_study_in_progress:
            return True
        if (
            not self.running
            or self.is_stopping()
            or self.runbook_study_attempted
            or bool(self.members)
            or bool(self.dormant_members)
            or not self.workflow.needs_runbook_study()
        ):
            return False
        rev = self.pending_team_revision or self.workflow.task.current_task
        return rev is not None and self.target_team_size_for(rev) > 0

    @property
    def can_start_measurements(self) -> bool:
        """Return True when resident Experimenters may start new queued measurements."""
        if (
            self.is_stopping()
            or self.runbook_study_in_progress
            or any(e.mode == "external" for e in self.entries.values())
        ):
            return False
        if (revision := self.pending_team_revision) is not None:
            if self.workflow.needs_runbook_study() and not self.runbook_study_attempted:
                return False
            if self.prepared_team_revision is not revision and any(
                e.mode == "team" and e.resume_pin is not None for e in self.entries.values()
            ):
                return False
            if self.target_team_size_for(revision) <= 0 or (
                self.members and all(m in self.planned_retiring_members() for m in self.members)
            ):
                return False
        return True

    @property
    def unassigned_waiting_ids(self) -> tuple[str, ...]:
        """Return unassigned queued IDs (`#0`/resumed first, then candidate arrival order)."""
        return ordered_waiting_ids(cast("Any", self))

    def start_background_active_work(self, exploration_id: str) -> None:
        """Open a 1D active-work span on `ExplorationPool` for a detached background experiment run."""
        if exploration_id in self.active_background_work_ids:
            return
        self.active_background_work_ids.add(exploration_id)
        self.exploration_pool.begin_active_work_span(exploration_id)
        if self.workflow.begin_parent_subworkflow_active_work():
            self.parent_background_work_ids.add(exploration_id)

    def finish_background_active_work(
        self,
        exploration_id: str,
        *,
        ended_at: float | None = None,
    ) -> None:
        """Close the background 1D active-work span at actual exit time on the session clock."""
        if exploration_id not in self.active_background_work_ids:
            return
        self.active_background_work_ids.discard(exploration_id)
        had_parent = exploration_id in self.parent_background_work_ids
        self.parent_background_work_ids.discard(exploration_id)
        if self.workflow.storage_abandoned:
            return
        if had_parent:
            self.workflow.end_parent_subworkflow_active_work()
        ended_at_elapsed = self.exploration_pool.sample_elapsed_seconds()
        if ended_at_elapsed is not None and ended_at is not None:
            lag = max(0.0, monotonic() - float(ended_at))
            ended_at_elapsed = max(0.0, ended_at_elapsed - lag)
        self.exploration_pool.end_active_work_span(
            exploration_id, ended_at_elapsed=ended_at_elapsed
        )

    def ensure_experimenter_workgroup(
        self, workgroup_name: str = EXPERIMENTERS_WORKGROUP_NAME
    ) -> Workgroup:
        """Return or register the shared `experimenters` pool `Workgroup`."""
        synced = sync_experimenter_workgroup(cast("Any", self), workgroup_name)
        return synced or self.workflow.workgroups.ensure(
            workgroup_name, saved_member_names=tuple(self.saved_experimenter_names)
        )

    def snapshot_agent_names(self) -> list[str]:
        """Return active, dormant, starting, and saved `experimenters` member names for `checkpoint.json`."""
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        live = (member.agent_name for member in (*self.members, *self.dormant_members))
        return list(
            dict.fromkeys((*live, *(group.agents if group else ()), *self.saved_experimenter_names))
        )

    def prune_empty_workgroup(self, group: Workgroup | None) -> None:
        """Retain retired records and unregister `group` when inactive and no live/saved members remain."""
        keep_experimenters = (
            group is not None
            and group.workgroup_name == EXPERIMENTERS_WORKGROUP_NAME
            and self.workflow.has_team_experimenter()
        )
        if (
            group is None
            or keep_experimenters
            or bool(group.agents or group.saved_member_names or group.saved_inboxes)
            or group.workgroup_name == self.workflow.config.GLOBAL_WORKGROUP_NAME
        ):
            return
        global_retired = self.workflow.workgroups.global_workgroup.retired_records
        for name, paths in group.retired_records.items():
            if paths:
                merged = dict.fromkeys((*(global_retired.get(name, ())), *paths))
                global_retired[name] = tuple(merged)
        self.workflow.workgroups.workgroups_by_name.pop(group.workgroup_name, None)

    async def start_experimenter(self) -> ExperimenterAgent | None:
        """Reactivate a dormant `ExperimenterAgent` if available, else launch and seed one in `experimenters`."""
        for dormant in tuple(self.dormant_members):
            if await self.workflow.agent_scheduler.reactivate_agent(dormant):
                self.dormant_members.remove(dormant)
                self.runbook_study_attempted = True
                return dormant
            if self.is_member_unusable(dormant):
                self.dormant_members.remove(dormant)
                await discard_experimenter_member(cast("Any", self), dormant, clear_saved_name=True)

        active_names = {member.agent_name for member in (*self.members, *self.dormant_members)}
        saved_member_name: str | None = None
        while self.saved_experimenter_names and saved_member_name is None:
            if (candidate_name := self.saved_experimenter_names.popleft()) not in active_names:
                saved_member_name = candidate_name
        created_group: Workgroup | None = None
        spawned_member_name: str | None = None
        persisted_member_name: str | None = None
        succeeded = False
        failed_by_quota = False

        async def create_and_seed() -> ExperimenterAgent | None:
            nonlocal created_group, spawned_member_name, persisted_member_name, failed_by_quota
            group = created_group = self.ensure_experimenter_workgroup(EXPERIMENTERS_WORKGROUP_NAME)
            scheduler = self.workflow.agent_scheduler
            quota = scheduler.max_concurrent_workgroups((ExperimenterAgent,))
            allow_elastic = (
                quota != "unlimited"
                and scheduler.is_role_elastic(ExperimenterAgent)
                and len(self.members) >= int(quota)
            )
            member = await scheduler.create_agent(
                agent_class=ExperimenterAgent,
                workgroup=group,
                workflow=self.workflow,
                workspace_id=self.workspace_id,
                is_entry_agent=False,
                saved_agent_name=saved_member_name,
                allow_over_quota=allow_elastic,
            )
            spawned_member_name = member.agent_name
            if member.agent_name in group.saved_member_names:
                group.saved_member_names.remove(member.agent_name)
            group.saved_agent_names.setdefault(ExperimenterAgent.role_name, member.agent_name)
            if member.agent_runtime.has_saved_conversation():
                persisted_member_name = member.agent_name
            if not self.workflow.needs_runbook_study():
                self.runbook_study_attempted = True
            elif not self.runbook_study_attempted and not self.runbook_study_in_progress:
                self.runbook_study_attempted = True
                self.runbook_study_in_progress = True
                runbook_study_completed = False
                try:
                    revision_file = self.workflow.task.current_revision_file
                    for run_step, reset_on_stop in (
                        (lambda: member.study_framework(revision_file), True),
                        (lambda: self.maybe_challenge_wave0_runbook(member), False),
                    ):
                        if not self.is_stopping():
                            await run_step()
                            if reset_on_stop and not self.is_stopping():
                                self.consecutive_team_failures = 0
                                self.workflow.reference_runbook_needs_refresh = False
                        if self.is_stopping():
                            if member.agent_runtime.has_saved_conversation():
                                persisted_member_name = member.agent_name
                            if reset_on_stop or not self.workflow.has_experiment_runbook():
                                self.runbook_study_attempted = False
                            await group.discard_member(member)
                            return None
                    if not self.unit_warm_states and self.resource_units:
                        record_unit_warm_state(
                            cast("Any", self),
                            (next(iter(self.resource_units)),),
                            owner=member,
                            item_id=BASELINE_ID,
                            parent_ids=(),
                            note=f"Startup bring-up warm unit (see {self.workflow.runbook_path.name})",
                        )
                    self.workflow.save_checkpoint()
                    runbook_study_completed = True
                except BaseException as error:
                    if (
                        not self.workflow.has_experiment_runbook()
                        or self.workflow.reference_runbook_needs_refresh
                    ):
                        self.runbook_study_attempted = False
                    if extract_quota_errors(error):
                        failed_by_quota = True
                    await group.discard_member(member)
                    raise
                finally:
                    self.runbook_study_in_progress = False
                    self.wake_dispatchers()
                if runbook_study_completed:
                    self.workflow.maybe_request_foundation_watchdog_review()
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
                if (current := asyncio.current_task()) is not None and current.cancelling():
                    raise
                return None
            succeeded = member is not None
            return member
        finally:
            self.starting_groups.discard(launch)
            if not succeeded:
                quota_errs: list[AgentQuotaExhaustedError] = []
                if (
                    launch.done()
                    and not launch.cancelled()
                    and (launch_exc := launch.exception()) is not None
                ):
                    quota_errs = extract_quota_errors(launch_exc)
                    if quota_errs:
                        failed_by_quota = True
                live_names = set(created_group.agents) if created_group is not None else set()
                restore_name = (
                    saved_member_name
                    if saved_member_name is not None and saved_member_name not in live_names
                    else persisted_member_name
                )
                if (
                    failed_by_quota
                    and created_group is not None
                    and not any(err.agent is not None for err in quota_errs)
                ):
                    for dead_name in {saved_member_name, spawned_member_name, restore_name}:
                        purge_exhausted_saved_experimenter(
                            cast("Any", self), created_group, dead_name
                        )
                elif (
                    not failed_by_quota
                    and restore_name is not None
                    and restore_name not in live_names
                ):
                    self.saved_experimenter_names.appendleft(restore_name)
                if created_group is not None:
                    sync_experimenter_workgroup(cast("Any", self), created_group.workgroup_name)
                self.prune_empty_workgroup(created_group)

    async def maybe_challenge_wave0_runbook(self, member: ExperimenterAgent) -> None:
        """Run one fault-isolated Mode-A Socratic check on Wave-0 `experiment_runbook.md` before Wave-1 releases."""
        if (
            self.runbook_challenged
            or self.is_stopping()
            or not self.workflow.has_experiment_runbook()
            or self.workflow.checker_sidecar is None
        ):
            return
        self.runbook_challenged = True
        artifact_paths: list[Path | str] = [self.workflow.runbook_path]
        if self.workflow.shared_directory.is_dir():
            artifact_paths.extend(
                path
                for path in sorted(self.workflow.shared_directory.iterdir())
                if path.is_file() and path != self.workflow.runbook_path
            )
        with suppress(FileNotFoundError, KeyError):
            if base_ws := self.exploration_pool.get(BASELINE_ID).code_workspace_path:
                artifact_paths.append(base_ws)
        challenge_note: str | None = None
        try:
            challenge_note = await self.workflow.checker_sidecar.challenge_member(
                member,
                target_member=member.get_full_name(),
                trigger_reason=(
                    "Experimenter completed Wave-0 experiment_runbook.md; verify all-host "
                    "environment parity, stale `--reference` path removal, default validation "
                    "checks, resource locks, bounded timeouts, and process-group cleanup before "
                    "releasing Wave-1."
                ),
                artifact_paths=artifact_paths,
                topics=("eval", "oversight"),
                node_ids=(BASELINE_ID,),
            )
        except (AgentTurnError, OSError) as err:
            logger.warning("Skipping advisory Wave-0 runbook Socratic challenge: {}", err)
            return
        if challenge_note and not self.is_stopping():
            try:
                await member.run_unstructured_turn(
                    f"{challenge_note}\n\n"
                    f"Verify and resolve any lock-safety, cleanup, or parity gaps in "
                    f"`{self.workflow.runbook_path}` and `{self.workflow.shared_directory}` "
                    "before Wave-1 launches.",
                    step="study_framework",
                )
                self.workflow.request_report_refresh()
            except (AgentQuotaExhaustedError, AgentNonRetryableTurnError):
                raise
            except (AgentTransientTurnError, OSError) as err:
                if member.state == AgentState.FAILED:
                    raise
                logger.warning("Wave-0 runbook challenge follow-up skipped after error: {}", err)
