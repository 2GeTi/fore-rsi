# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `ExperimentLeaseTable` for hardware units, active leases, and objective queues.

Owns hardware unit inventory (`resource_units`), active/co-leased/interrupted hardware leases
(`active_leases`), four-tier objective evaluation queues (`fifo_queue`, `queued_modes`), queue-wait
watermarks, and 0-token wakeup signals (`queue_wake`, `item_events`). Composes orthogonal
single-owner subsystems without shallow forwarding shims:
  - `self.deterministic` (`DeterministicEvalScheduler`): 0-token affinity-wave execution plane
  - `self.seats` (`ExperimenterSeatPool`): worker seat lifecycle, per-worker locks, and rotations
  - `self.reports` (`ExperimentReportIO`): report commits, `#0` references, and run handoff archive
  - `self.maintenance` (`ExperimenterMaintenanceController`): `shared/` lock turns & idle infra
  - `self.workers` (`ExperimenterWorkerPool`): `EXPERIMENTER_STATE_GRAPH` measurement worker loop

Lease & queue lifecycle:
    enqueue_experiment(eid, mode) --> open_queue_wait --> queue_wake + deterministic wave supervisor
                                  +-> maintenance.maybe_preempt_idle_maintenance(eid)
    claim_units(eid, owner, ...)  --> partition unit ownership --> allocate free or co-leased units
                                  --> close_queue_wait --> ActiveExperimentLease (shared_pipeline/standby)
    release_item_lease / return_queued_item --> pop_active_lease_and_advance_standby --> notify_queue
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.evaluation.report import ExecutionMode
from forersi.workflow_runtimes.exploration_pool import ExplorationItem

from .checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    EvaluationMode,
    InterruptedRunCheckpoint,
    is_canonical_evaluation_mode,
)
from .deterministic_scheduler import DeterministicEvalScheduler, is_deterministic_lease
from .experiment_report_io import ExperimentReportIO
from .experiment_timing import (
    calibrate_experiment_duration_estimate,
    close_queue_wait,
    open_queue_wait,
    pop_active_lease_and_advance_standby,
    resolve_tracked_lease_duration_targets,
    restore_checkpoint_leases_and_queue,
    settle_lease_standby_wait,
)
from .experimenter_agent import ExperimenterAgent
from .experimenter_maintenance import ExperimenterMaintenanceController
from .experimenter_seats import ExperimenterSeatPool, has_oversight_inbox_message
from .experimenter_worker import ExperimenterWorkerPool
from .frontier_infra_audit import has_idle_proactive_infra_window
from .lease_teardown import is_pid_alive
from .state_machine import ActiveExperimentLease

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task import TaskRevision

    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ExperimentLeaseTable",
]


@dataclass(frozen=True, slots=True)
class _UnitOwnershipPartition:
    """Snapshot of free, co-leasable same-owner, peer-held, and dirty interrupted hardware units."""

    available: tuple[str, ...]
    same_owner: tuple[str, ...]
    other_owner: frozenset[str]
    dirty_interrupted: frozenset[str]


class ExperimentLeaseTable:
    """Single natural owner of hardware units, active leases, evaluation queues, and wait signals."""

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self.workflow = workflow
        self.resource_units: dict[str, str] = {"default": "Shared execution slot"}
        self.active_leases: dict[str, ActiveExperimentLease] = {}
        self.fifo_queue: deque[str] = deque()
        self.queued_modes: dict[str, EvaluationMode] = {}
        self.queued_since_epoch: dict[str, float] = {}
        self.queued_since_elapsed: dict[str, float] = {}
        self.node_queued_seconds: dict[str, float] = {}
        self.last_hardware_busy_epoch: float | None = None
        self.last_hardware_busy_elapsed: float | None = None
        self.deferred_until_queue_change: set[str] = set()
        self.item_events: dict[str, asyncio.Event] = {}
        self.queue_wake: asyncio.Event = asyncio.Event()
        self.runbook_ready: bool = False
        self.reference_adoption_resolved: bool = False
        self.deterministic: DeterministicEvalScheduler = DeterministicEvalScheduler(self)
        self.seats: ExperimenterSeatPool = ExperimenterSeatPool(self)
        self.reports: ExperimentReportIO = ExperimentReportIO(self)
        self.maintenance: ExperimenterMaintenanceController = ExperimenterMaintenanceController(
            self
        )
        self.workers: ExperimenterWorkerPool = ExperimenterWorkerPool(self)

    # ------------------------------------------------------------------
    # Read-only unit, queue, ownership, & checkpoint queries
    # ------------------------------------------------------------------

    def desired_worker_count(self) -> int:
        """Return desired concurrent `Experimenter` workers given 0-token contract state and units."""
        max_exp = self.workflow.authorized_experimenter_slots()
        if max_exp <= 0:
            return 0
        if self.deterministic.contract is not None and self.deterministic.fault_reason is None:
            return 1
        return min(max_exp, max(1, len(self.resource_units)))

    def owned_lease_ids_for_worker(
        self,
        worker_index: int,
        agent: ExperimenterAgent | None,
        *,
        desired_workers: int,
    ) -> list[str]:
        """Return active or interrupted lease IDs belonging to `worker_index` (even before `agent` spawns)."""
        slot_owner = (
            agent.agent_name if agent is not None else self.seats.saved_agent_name_for(worker_index)
        )
        known_slot_owners: set[str] = set(self.seats.saved_agent_names[: max(1, desired_workers)])
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        if group is not None:
            for member in group.members_of_role(ExperimenterAgent):
                if member.state not in (AgentState.RETIRED, AgentState.FAILED):
                    known_slot_owners.add(member.agent_name)

        matched: list[str] = []
        for eid, lease in self.active_leases.items():
            if (not lease.interrupted and is_deterministic_lease(lease)) or (
                self.deterministic.is_pending_resume_cleanup(eid)
            ):
                continue
            is_direct_owner = bool(slot_owner and lease.owner == slot_owner)
            is_adopted_orphan = worker_index == 0 and (
                not lease.owner or lease.owner not in known_slot_owners
            )
            if is_direct_owner or is_adopted_orphan:
                matched.append(eid)
        return matched

    def has_pending_oversight_inbox(self) -> bool:
        """Return `True` when any eligible `Experimenter` worker has unread oversight/system mail.

        Covers live seats, Stage-2 starting members in `workgroup.agents` after `pop_saved_inbox`
        and before `_live_worker_agents` binds, and dormant seats with healthy quota.
        """
        if not (self.runbook_ready or self.workflow.runbook_path.is_file()):
            return False
        desired_workers = self.desired_worker_count()
        if desired_workers <= 0:
            return False
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        for worker_idx in range(desired_workers):
            live = self.seats.live_agent(worker_idx)
            if (
                live is not None
                and not live.agent_runtime.closed
                and live.state not in (AgentState.RETIRED, AgentState.FAILED)
            ):
                if has_oversight_inbox_message(live.inbox):
                    return True
                continue
            if group is not None:
                expected_name = self.seats.expected_worker_seat_name(worker_idx)
                starting = group.agents.get(expected_name)
                if (
                    starting is not None
                    and not starting.agent_runtime.closed
                    and starting.state
                    not in (AgentState.RETIRED, AgentState.FAILED, AgentState.QUOTA_EXHAUSTED)
                    and has_oversight_inbox_message(starting.inbox)
                ):
                    return True
            if (
                self.seats.worker_has_saved_inbox(worker_idx, oversight_only=True)
                and not self.workflow.has_pending_closeout_request()
                and self.workflow.agent_scheduler.has_healthy_quota((ExperimenterAgent,))
            ):
                return True
        return False

    def free_units(self) -> list[str]:
        """Return currently unleased unit IDs in deterministic configuration order."""
        leased = {u for lease in self.active_leases.values() for u in lease.units}
        return [u for u in self.resource_units if u not in leased]

    def is_lease_due(self, exploration_id: str, *, now: float | None = None) -> bool:
        """Return `True` when `exploration_id`'s tracked PID exited or its check timer elapsed."""
        lease = self.active_leases.get(exploration_id)
        if lease is None:
            return False
        if lease.pid is not None and not is_pid_alive(lease.pid):
            return True
        current = time.monotonic() if now is None else now
        return lease.due_at_monotonic <= current

    def queued_unit_requirements(self, *, llm_only: bool = False) -> dict[str, int]:
        """Read each non-deferred queued item's unit demand once per scheduling decision."""
        if llm_only and (
            self.deterministic.fault_reason is not None or self.maintenance.study_in_progress
        ):
            return {}
        total_units = max(1, len(self.resource_units))
        requirements: dict[str, int] = {}
        for eid in dict.fromkeys(self.fifo_queue):
            if eid in self.deferred_until_queue_change:
                continue
            if llm_only and self.deterministic.covers_item(eid):
                continue
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "queued_for_experiment":
                    requirements[eid] = max(1, min(int(item.required_units or 1), total_units))
        return requirements

    def count_claimable_queued_experiments(self, *, llm_only: bool = False) -> int:
        """Compute the maximum number of queued candidates disjoint workers can claim concurrently."""
        remaining_free = len(self.free_units())
        if remaining_free <= 0:
            return 0
        claimable = 0
        for needed in sorted(self.queued_unit_requirements(llm_only=llm_only).values()):
            if needed > remaining_free:
                break
            remaining_free -= needed
            claimable += 1
        return claimable

    def has_claimable_queued_experiment(
        self,
        *,
        worker_index: int | None = None,
        llm_only: bool = False,
        owner: str | None = None,
    ) -> bool:
        """Return `True` when this worker is eligible to claim queued work without blocking idle peers."""
        claimable = self.count_claimable_queued_experiments(llm_only=llm_only)
        if claimable <= 0:
            return False
        effective_owner = (owner or "").strip() or self.seats.resolve_worker_owner_name(
            worker_index
        )
        if llm_only and effective_owner:
            allowance, ready_peers, _ = self.recommended_batch_claim_limit(owner=effective_owner)
            if allowance <= 0:
                return False
            owner_has_active_lease = any(
                lease.owner == effective_owner and not lease.interrupted
                for lease in self.active_leases.values()
            )
            if owner_has_active_lease and ready_peers > 0 and claimable <= ready_peers:
                return False
        if worker_index is None:
            return True
        return claimable > self.workers.other_workers_in_run_step(worker_index)

    def recommended_batch_claim_limit(
        self,
        *,
        owner: str | None = None,
        first_item_units: int = 1,
        target_ids: Sequence[str] = (),
    ) -> tuple[int, int, int]:
        """Compute `(new_claim_allowance, ready_peer_groups, claimable_queue_len)` across parallel groups."""
        desired_workers = max(1, self.desired_worker_count())
        requirements = self.queued_unit_requirements(llm_only=True)
        claimable_q = len(requirements)
        # Reserve capacity for the first still-queued target in the caller's order.
        first_item_units = next(
            (requirements[eid] for eid in target_ids if eid in requirements), first_item_units
        )
        owner_clean = (owner or "").strip()
        active_owners = {
            lease.owner
            for lease in self.active_leases.values()
            if lease.owner and not lease.interrupted
        }
        owner_active_count = sum(
            1
            for lease in self.active_leases.values()
            if owner_clean and lease.owner == owner_clean and not lease.interrupted
        )
        other_leased_owners = len(active_owners - ({owner_clean} if owner_clean else set()))
        unleased_peer_slots = max(0, desired_workers - other_leased_owners - 1)
        free_u = len(self.free_units())
        min_peer_unit = min(requirements.values(), default=1)
        units_for_peers = (
            free_u if owner_active_count > 0 else max(0, free_u - max(1, int(first_item_units)))
        )
        ready_peer_groups = (
            min(unleased_peer_slots, units_for_peers // max(1, min_peer_unit))
            if unleased_peer_slots > 0
            else 0
        )
        if claimable_q == 0:
            return 0, ready_peer_groups, 0
        if ready_peer_groups <= 0:
            return min(claimable_q, max(1, 5 - owner_active_count)), 0, claimable_q
        fair_total = min(
            5, max(1, math.ceil((owner_active_count + claimable_q) / (1 + ready_peer_groups)))
        )
        allowance = max(0, min(claimable_q, fair_total - owner_active_count))
        return allowance, ready_peer_groups, claimable_q

    def snapshot_queue(self) -> list[tuple[str, EvaluationMode]]:
        """Keep FIFO order and requested workload, including runs awaiting their report."""
        return [
            (eid, self.queued_modes.get(eid, "full"))
            for eid in (*self.reports.unreported_run_ids(), *self.fifo_queue)
        ]

    def snapshot_interrupted_runs(self) -> dict[str, InterruptedRunCheckpoint]:
        """Serialize active hardware leases for `checkpoint.json` and `Work progress` TUI."""
        return {
            eid: InterruptedRunCheckpoint(
                owner=lease.owner or None,
                units=list(lease.units),
                unit_descriptions=dict(lease.unit_descriptions),
                pid=lease.pid,
                note=lease.note,
                cleanup_command=lease.cleanup_command,
                interrupted=lease.interrupted,
                last_cleanup_status=lease.last_cleanup_status,
                evaluation_mode=lease.evaluation_mode,
                execution_mode=lease.execution_mode,
                topology_key=lease.topology_key,
                is_inline_fast_screen=lease.is_inline_fast_screen,
                started_at_epoch=lease.started_at_epoch,
                started_at_elapsed=lease.started_at_elapsed,
                experiment_commands=list(lease.experiment_commands),
                estimated_seconds=lease.estimated_seconds,
                live_target_seconds=lease.live_target_seconds,
                shared_pipeline=lease.shared_pipeline,
                co_lease_standby=lease.co_lease_standby,
                promoted_standby_seconds=lease.promoted_standby_seconds,
            )
            for eid, lease in self.active_leases.items()
        }

    @staticmethod
    def has_prior_screen_evidence(item: ExplorationItem) -> bool:
        """Return `True` when `item` already completed at least one non-failed prior evaluation stage."""
        return any(
            any(m.status != "failed" and m.value is not None for m in stage.measurements)
            for stage in item.prior_stage_evaluations
        )

    def queue_priority_tier(
        self,
        eid: str,
        item: ExplorationItem,
        *,
        evaluation_mode: EvaluationMode | None = None,
    ) -> int:
        """Return objective 4-tier queue priority (`0: #0`, `1: screen->full`, `2: screen`, `3: bare full`)."""
        if eid == BASELINE_ID:
            return 0
        mode = (
            evaluation_mode if evaluation_mode is not None else self.queued_modes.get(eid, "full")
        )
        is_canon = is_canonical_evaluation_mode(mode, self.deterministic.contract)
        if is_canon and self.has_prior_screen_evidence(item):
            return 1
        return 2 if not is_canon else 3

    def queue_priority_key(
        self,
        eid: str,
        item: ExplorationItem,
        *,
        evaluation_mode: EvaluationMode | None = None,
    ) -> tuple[int, int]:
        """Return objective `(tier, sub_tier)` sort key (`#0 -> screen-verified full -> non-canonical rungs by descending tier -> bare full`)."""
        tier = self.queue_priority_tier(eid, item, evaluation_mode=evaluation_mode)
        if tier == 2 and self.deterministic.contract is not None:
            mode = (
                evaluation_mode
                if evaluation_mode is not None
                else self.queued_modes.get(eid, "screen")
            )
            rung = self.deterministic.contract.resolve_rung(mode)
            if rung is not None:
                return (tier, -int(rung.tier))
        return (tier, 0)

    def ordered_queued_ids(self, *, exclude_deferred: bool = False) -> list[str]:
        """Return `queued_for_experiment` IDs ordered strictly by objective evaluation tier."""
        eligible: list[tuple[str, ExplorationItem]] = []
        for eid in list(self.fifo_queue):
            if exclude_deferred and eid in self.deferred_until_queue_change:
                continue
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "queued_for_experiment":
                    eligible.append((eid, item))
        return [
            eid
            for eid, _ in sorted(
                eligible, key=lambda pair: self.queue_priority_key(pair[0], pair[1])
            )
        ]

    # ------------------------------------------------------------------
    # Hardware unit inventory, queue mutations, leases, & zero-token waits
    # ------------------------------------------------------------------

    def sync_units_from_revision(
        self,
        *,
        previous: TaskRevision | None = None,
        current: TaskRevision | None = None,
    ) -> None:
        """Sync `resource_units` from `TaskRevision`, keeping dynamic units unless edited explicitly."""
        rev = current or self.workflow.task.current_task
        if rev is None:
            return
        configured_now = self._configured_units_for_revision(rev)
        saved_dynamic = {
            str(k).strip(): str(v).strip()
            for k, v in self.workflow.checkpoint.experiment_resource_units.items()
            if str(k).strip()
        }
        explicitly_changed = False
        if previous is not None:
            explicitly_changed = self._configured_units_for_revision(previous) != configured_now
        elif (
            saved_dynamic
            and self.workflow.checkpoint.experiment_resource_units_revision > 0
            and rev.revision_number != self.workflow.checkpoint.experiment_resource_units_revision
        ):
            recorded_rev = next(
                (
                    r
                    for r in self.workflow.task.task_revisions
                    if r.revision_number
                    == self.workflow.checkpoint.experiment_resource_units_revision
                ),
                None,
            )
            if recorded_rev is not None:
                explicitly_changed = (
                    self._configured_units_for_revision(recorded_rev) != configured_now
                )

        # Only the current inventory grants capacity. Active leases independently
        # reserve their IDs in free_units(), even if a unit is registered again.
        self.resource_units = configured_now
        if explicitly_changed:
            self.workflow.checkpoint.experiment_resource_units = {}
            self.workflow.checkpoint.experiment_resource_units_revision = 0
        elif saved_dynamic:
            self.resource_units = saved_dynamic
            self.workflow.checkpoint.experiment_resource_units = dict(saved_dynamic)
            self.workflow.checkpoint.experiment_resource_units_revision = rev.revision_number

    @staticmethod
    def normalize_resource_units(units: Mapping[str, str]) -> dict[str, str]:
        """Validate and trim a non-empty `{unit_id: description}` capacity mapping."""
        if not units:
            raise ValueError("`resource_units` must contain at least one unit ID and description.")
        cleaned: dict[str, str] = {}
        for raw_id, raw_desc in units.items():
            unit_id = str(raw_id).strip()
            description = str(raw_desc).strip()
            if not unit_id or not description:
                raise ValueError(
                    "`resource_units` keys and descriptions must all be non-empty strings."
                )
            if unit_id in cleaned:
                raise ValueError(
                    f"`resource_units` contains duplicate unit ID {unit_id!r} after trimming whitespace."
                )
            cleaned[unit_id] = description
        return cleaned

    def update_resource_units(self, units: Mapping[str, str]) -> None:
        """Persist dynamically registered `resource_units`, grow authorized workers, and wake pools."""
        cleaned = self.normalize_resource_units(units)
        self.resource_units = cleaned
        rev = self.workflow.task.current_task
        self.workflow.checkpoint.experiment_resource_units = dict(cleaned)
        self.workflow.checkpoint.experiment_resource_units_revision = (
            rev.revision_number if rev is not None else 1
        )
        self.deferred_until_queue_change.clear()
        self.workflow.ensure_worker_pool_capacity()
        self.notify_queue()
        self.workflow.explorers.wake_all()
        self.workflow.save_checkpoint()

    def clear_worker_tasks(self) -> tuple[asyncio.Task[None], ...]:
        """Clear tracked worker, maintenance, seat, and deterministic wave handles on teardown."""
        stopped = self.deterministic.stop_wave_tasks()
        self.workers.clear_tasks()
        self.maintenance.clear_preemption_state()
        self.seats.clear_live_state()
        return stopped

    def restore_from_checkpoint(self) -> None:
        """Reconstruct `fifo_queue`, `active_leases`, deterministic scheduler, seats, maintenance, and `runbook_ready`."""
        self.runbook_ready = self.workflow.runbook_path.is_file()
        self.reference_adoption_resolved = self.workflow.has_baseline_item()
        self.maintenance.restore_from_checkpoint()
        self.seats.restore_saved_agent_names(self.workflow.checkpoint.experimenter_pool_agents)
        self.sync_units_from_revision()
        restore_checkpoint_leases_and_queue(self)
        self.deterministic.restore_from_checkpoint(self.workflow.checkpoint.deterministic_scheduler)
        if (
            self.workflow.task.current_task is not None
            and not self.workflow.subworkflow_reparse_task
        ):
            desired_workers = self.desired_worker_count()
            if self.seats.trim_unspawned_over_quota_saved_names(desired_workers):
                self.workflow.checkpoint.experimenter_pool_agents = list(
                    self.seats.saved_agent_names
                )

    def notify_queue(self) -> None:
        """Wake sleeping `Experimenter` workers immediately when queue, unit, or inbox state changes."""
        prior = self.queue_wake
        self.queue_wake = asyncio.Event()
        prior.set()

    def enqueue_experiment(
        self,
        exploration_id: str,
        *,
        evaluation_mode: EvaluationMode = "full",
    ) -> None:
        """Add `exploration_id` to the measurement queue (`#0` and ladder screen probes prioritized)."""
        eid = exploration_id.strip()
        self.deferred_until_queue_change.discard(eid)
        self.queued_modes[eid] = evaluation_mode
        open_queue_wait(self, eid)
        event = self.item_events.setdefault(eid, asyncio.Event())
        event.clear()
        if eid not in self.fifo_queue and eid not in self.active_leases:
            if eid == BASELINE_ID:
                self.fifo_queue.appendleft(eid)
            else:
                self.fifo_queue.append(eid)
            self.deterministic.on_enqueued(eid)
        self.deterministic.ensure_wave_supervisor()
        self.workflow.publish_agent_states()
        self.notify_queue()
        self.maintenance.maybe_preempt_idle_maintenance(eid)

    async def wait_until_measured(self, exploration_id: str) -> None:
        """Sleep at 0 LLM tokens until `exploration_id` leaves `queued_for_experiment`/`experimenting`."""
        eid = exploration_id.strip()
        while not self.workflow.should_stop_execution():
            item = self.workflow.exploration_pool.get(eid)
            if item.status not in ("queued_for_experiment", "experimenting"):
                return
            event = self.item_events.setdefault(eid, asyncio.Event())
            await self.workflow.wait_for_first_signal(
                event.wait(),
                self.workflow.stop_requested.wait(),
                self.workflow.task.wait_for_stop(),
            )
            event.clear()

    async def wait_for_due_leases(
        self,
        owned_ids: list[str],
        *,
        agent: ExperimenterAgent | None = None,
        worker_index: int | None = None,
    ) -> None:
        """Sleep at 0 LLM tokens until a tracked lease is due/exited, quota retires `agent`, or free units can run queued items."""
        while not self.workflow.should_stop_execution():
            wake_signal = self.queue_wake
            now = time.monotonic()
            live_leases = [
                self.active_leases[eid] for eid in owned_ids if eid in self.active_leases
            ]
            if not live_leases or any(
                self.is_lease_due(lease.item_id, now=now) for lease in live_leases
            ):
                return
            if agent is not None and (
                agent.state in (AgentState.RETIRED, AgentState.FAILED)
                or self.workflow.agent_scheduler.is_agent_over_quota(agent)
            ):
                return
            if self.has_claimable_queued_experiment(
                worker_index=worker_index,
                llm_only=True,
                owner=self.seats.resolve_worker_owner_name(worker_index, agent),
            ):
                return

            earliest_due = min(
                (
                    lease.due_at_monotonic
                    if lease.due_at_monotonic > 0.0
                    else (now + max(1.0, lease.check_after_seconds))
                )
                for lease in live_leases
            )
            remaining = earliest_due - now
            if remaining <= 0:
                return
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self.workflow.wait_for_first_signal(
                        wake_signal.wait(),
                        self.workflow.stop_requested.wait(),
                        self.workflow.task.wait_for_stop(),
                    ),
                    timeout=min(0.5, remaining),
                )

    def claim_units(
        self,
        exploration_id: str,
        *,
        owner: str,
        resource_ids: list[str] | None,
        note: str = "",
        experimenter_model: str | None = None,
        execution_mode: ExecutionMode | None = None,
        topology_key: str | None = None,
        is_inline_fast_screen: bool = False,
        recalibrate_estimate: bool = False,
        allow_mature_baseline_calibration: bool = False,
    ) -> ActiveExperimentLease:
        """Atomically lease free or same-owner co-leased hardware units onto `exploration_id` for `owner`.

        Purpose:
            Validate requested or automatic unit grants, update/extend an existing same-owner
            lease, or allocate a brand-new `ActiveExperimentLease` (marking `shared_pipeline` and
            `co_lease_standby` whenever units overlap existing leases).
        Callers:
            `ExperimenterAgent.claim_experiment`, `ExperimenterAgent.track_experiment`,
            `ExperimenterWorkerPool._step_run_experiment`, `DeterministicEvalScheduler`, and
            `inline_fast_screen`.
        Outputs & side effects:
            Returns the active `ActiveExperimentLease`; removes `eid` from `fifo_queue`, closes
            queue wait, updates `ExplorationPool` status to `experimenting`, publishes agent
            states, and notifies idle peers when appropriate.
        Failure & rollback invariants:
            Validates unit availability and item status before mutating `active_leases` or
            `ExplorationPool`, raising `ValueError` on any violation.
        """
        eid = exploration_id.strip()
        requested: list[str] = []
        if resource_ids:
            requested = [str(u).strip() for u in resource_ids]
            if any(not u for u in requested) or len(set(requested)) != len(requested):
                raise ValueError("Explicit `resource_ids` must be non-empty and distinct.")
        ownership = self._partition_unit_ownership(eid, owner=owner)

        if existing := self.active_leases.get(eid):
            return self._update_existing_lease(
                eid,
                existing,
                owner=owner,
                requested=requested,
                ownership=ownership,
                execution_mode=execution_mode,
                topology_key=topology_key,
                is_inline_fast_screen=is_inline_fast_screen,
                recalibrate_estimate=recalibrate_estimate,
            )

        item = self.workflow.exploration_pool.get(eid)
        is_mature_base_cal = bool(
            allow_mature_baseline_calibration
            and eid == BASELINE_ID
            and item.status == "mature"
            and any(m.status == "valid" and m.value is not None for m in item.measurements)
        )
        if not is_mature_base_cal and item.status not in ("queued_for_experiment", "experimenting"):
            raise ValueError(f"Item `#{eid}` is `{item.status}`, not `queued_for_experiment`.")

        needed = max(1, min(int(item.required_units or 1), len(self.resource_units)))
        if requested:
            self._validate_requested_units(requested, owner=owner, ownership=ownership)
            chosen_units = tuple(requested)
        elif len(ownership.same_owner) >= needed:
            chosen_units = ownership.same_owner[:needed]
        elif not ownership.same_owner and len(ownership.available) >= needed:
            chosen_units = ownership.available[:needed]
        elif len(ownership.same_owner) + len(ownership.available) >= needed:
            combined = [
                *ownership.same_owner,
                *(u for u in ownership.available if u not in ownership.same_owner),
            ]
            chosen_units = tuple(combined[:needed])
        else:
            raise ValueError(
                f"Need {needed} unit(s) for `#{eid}`, only {len(ownership.available)} free and "
                f"{len(ownership.same_owner)} co-leasable on `{owner}`."
            )

        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        close_queue_wait(self, eid)
        self.deferred_until_queue_change.discard(eid)
        mode = self.queued_modes.get(eid, "full")
        eff_topo = (topology_key or item.topology_key or "default").strip() or "default"
        calibrated_estimate, _ = calibrate_experiment_duration_estimate(
            self.workflow.exploration_pool.list(),
            mode,
            execution_mode=execution_mode,
            explorer_expected_seconds=item.expected_duration_seconds,
            target_conditions=[tm.condition for tm in item.target_metrics],
            target_scopes=[tm.scope for tm in item.target_metrics],
            topology_key=eff_topo,
            required_units=item.required_units,
        )
        now_mono = time.monotonic()
        now_epoch = time.time()
        started_elapsed = round(self.workflow.sample_active_work_clock(), 3)
        self.last_hardware_busy_epoch = now_epoch
        self.last_hardware_busy_elapsed = started_elapsed
        is_co_leased = False
        chosen_set = set(chosen_units)
        for other_lease in self.active_leases.values():
            if set(other_lease.units) & chosen_set:
                other_lease.shared_pipeline = True
                is_co_leased = True
        lease = ActiveExperimentLease(
            item_id=eid,
            owner=owner,
            units=chosen_units,
            unit_descriptions={uid: self.resource_units[uid] for uid in chosen_units},
            evaluation_mode=mode,
            execution_mode=execution_mode,
            topology_key=eff_topo,
            is_inline_fast_screen=is_inline_fast_screen,
            note=note,
            due_at_monotonic=now_mono + 15.0,
            started_at_monotonic=now_mono,
            started_at_epoch=now_epoch,
            started_at_elapsed=started_elapsed,
            estimated_seconds=calibrated_estimate,
            shared_pipeline=is_co_leased,
            co_lease_standby=is_co_leased,
        )
        self.active_leases[eid] = lease
        if not is_mature_base_cal:
            claim_updates: dict[str, object] = {
                "status": "experimenting",
                "experimenter_name": owner,
                "experimenter_model": experimenter_model,
                "estimated_seconds": calibrated_estimate,
                "topology_key": eff_topo,
            }
            if execution_mode is not None:
                claim_updates["execution_mode"] = execution_mode
            self.workflow.exploration_pool.update(eid, claim_updates)
        self.workflow.publish_agent_states()
        if has_idle_proactive_infra_window(self) or any(
            ag.inbox for ag in self.seats.live_agents()
        ):
            self.notify_queue()
        return lease

    def release_item_lease(
        self,
        exploration_id: str,
        *,
        requeue: bool = False,
        deferred: bool = False,
    ) -> None:
        """Release any hardware units held by `exploration_id` and optionally re-queue it."""
        eid = exploration_id.strip()
        released_lease = pop_active_lease_and_advance_standby(self, eid)
        if released_lease is not None:
            self.last_hardware_busy_epoch = time.time()
            self.last_hardware_busy_elapsed = round(self.workflow.sample_active_work_clock(), 3)
            self.deferred_until_queue_change.clear()
        if deferred:
            self.deferred_until_queue_change.add(eid)
        if requeue:
            requeued_normal = False
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status in ("queued_for_experiment", "experimenting"):
                    if item.status == "experimenting":
                        self.workflow.exploration_pool.update(
                            eid, status="queued_for_experiment", estimated_seconds=None
                        )
                    open_queue_wait(self, eid)
                    if eid not in self.fifo_queue:
                        self.fifo_queue.append(eid)
                    self.deterministic.on_item_released(eid, requeued=True)
                    requeued_normal = True
            if not requeued_normal:
                self.queued_modes.pop(eid, None)
                self.deterministic.on_item_released(
                    eid,
                    requeued=False,
                    aborted_calibration_mode=(
                        released_lease.evaluation_mode if released_lease is not None else None
                    ),
                )
        else:
            self.deterministic.on_item_released(eid, requeued=False)
        self.workflow.publish_agent_states()
        self.notify_queue()

    def return_queued_item(
        self,
        exploration_id: str,
        *,
        reason: str,
        retire: bool = False,
    ) -> None:
        """Return a queued/active item back to `exploring` (or `retired`) and wake its Explorer."""
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
        if item.status not in ("queued_for_experiment", "experimenting"):
            raise ValueError(
                f"Item `#{eid}` is `{item.status}`, not awaiting measurement; verify host "
                "cleanup and call `release_interrupted_lease` to free any residual leased units."
            )
        if pop_active_lease_and_advance_standby(self, eid) is not None:
            self.last_hardware_busy_epoch = time.time()
            self.last_hardware_busy_elapsed = round(self.workflow.sample_active_work_clock(), 3)
        self.reports.restore_unreported_standby_wait(eid)
        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        self.queued_modes.pop(eid, None)
        self.deterministic.on_item_released(eid, requeued=False)
        close_queue_wait(self, eid)
        self.deferred_until_queue_change.clear()
        if retire:
            self.workflow.exploration_pool.update(
                eid, status="retired", branch_stop_reason=reason, estimated_seconds=None
            )
        else:
            self.workflow.exploration_pool.update(
                eid,
                status="exploring",
                experiment_summary=f"Bounced before measurement: {reason}",
                estimated_seconds=None,
            )
        if ev := self.item_events.get(eid):
            ev.set()
        self.workflow.publish_agent_states()
        self.notify_queue()

    def adopt_worker_leases(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        desired_workers: int,
    ) -> list[str]:
        """Re-bind every lease matching `worker_index` onto `agent.agent_name` and return their IDs."""
        owned = self.owned_lease_ids_for_worker(
            worker_index, agent, desired_workers=desired_workers
        )
        for adopted_eid in owned:
            if (adopted_lease := self.active_leases.get(adopted_eid)) is not None:
                adopted_lease.owner = agent.agent_name
        return owned

    def transfer_owned_leases(self, prior_owner: str, new_owner: str) -> None:
        """Hand off active leases and `contract_owner` from `prior_owner` to `new_owner` safely."""
        if not prior_owner or prior_owner == new_owner:
            return
        for lease in self.active_leases.values():
            if lease.owner == prior_owner:
                lease.owner = new_owner
        if self.deterministic.contract_owner == prior_owner:
            self.deterministic.contract_owner = new_owner or None

    def reorder_unit_group_leases(
        self,
        unit_group: tuple[str, ...],
        ordered_group_ids: Sequence[str],
    ) -> None:
        """Atomically reorder active/standby leases on `unit_group` after affinity replanning."""
        if not ordered_group_ids:
            return
        if len(ordered_group_ids) > 1:
            for gid in ordered_group_ids:
                if g_lease := self.active_leases.get(gid):
                    g_lease.shared_pipeline = True

        now_elapsed = round(self.workflow.sample_active_work_clock(), 3)
        now_epoch = time.time()
        now_mono = time.monotonic()
        lead_eid = ordered_group_ids[0]
        for gid in ordered_group_ids:
            g_lease = self.active_leases.get(gid)
            if g_lease is None or g_lease.units != unit_group:
                continue
            if gid == lead_eid:
                if g_lease.co_lease_standby:
                    settle_lease_standby_wait(
                        self,
                        g_lease,
                        now_elapsed=now_elapsed,
                        now_epoch=now_epoch,
                        now_monotonic=now_mono,
                    )
            elif not g_lease.co_lease_standby:
                g_lease.co_lease_standby = True
                g_lease.started_at_elapsed = now_elapsed
                g_lease.started_at_epoch = now_epoch
                g_lease.started_at_monotonic = now_mono

        ordered_present = [
            (gid, lease)
            for gid in ordered_group_ids
            if (lease := self.active_leases.get(gid)) is not None
        ]
        group_id_set = set(ordered_group_ids)
        reordered_leases: dict[str, ActiveExperimentLease] = {}
        inserted = False
        for existing_eid, existing_lease in self.active_leases.items():
            if existing_eid in group_id_set:
                if not inserted:
                    reordered_leases.update(ordered_present)
                    inserted = True
            else:
                reordered_leases[existing_eid] = existing_lease
        if not inserted:
            reordered_leases.update(ordered_present)
        self.active_leases = reordered_leases

    # ------------------------------------------------------------------
    # Private unit-partitioning and lease-validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _configured_units_for_revision(revision: TaskRevision | None) -> dict[str, str]:
        if revision is None:
            return {"default": "Shared execution slot"}
        configured = dict(revision.task_submission.constraints.resources.experiment_resources.units)
        cleaned = {str(k).strip(): str(v).strip() for k, v in configured.items() if str(k).strip()}
        return cleaned or {"default": "Shared execution slot"}

    def _partition_unit_ownership(self, eid: str, *, owner: str) -> _UnitOwnershipPartition:
        available = tuple(self.free_units())
        other_owner = frozenset(
            u
            for other_eid, other_lease in self.active_leases.items()
            if other_eid != eid and other_lease.owner != owner
            for u in other_lease.units
        )
        dirty_interrupted = frozenset(
            u
            for other_eid, other_lease in self.active_leases.items()
            if other_eid != eid and other_lease.interrupted
            for u in other_lease.units
        )
        same_owner = tuple(
            u
            for u in self.resource_units
            if u not in available and u not in other_owner and u not in dirty_interrupted
        )
        return _UnitOwnershipPartition(
            available=available,
            same_owner=same_owner,
            other_owner=other_owner,
            dirty_interrupted=dirty_interrupted,
        )

    def _validate_requested_units(
        self,
        requested: Sequence[str],
        *,
        owner: str,
        ownership: _UnitOwnershipPartition,
        allowed_existing: Sequence[str] = (),
    ) -> None:
        unknown = [
            u for u in requested if u not in self.resource_units and u not in allowed_existing
        ]
        if unknown:
            raise ValueError(
                f"Unknown resource unit ID(s) {unknown} "
                f"(configured units: {list(self.resource_units)})."
            )
        check_units = [u for u in requested if u not in allowed_existing]
        if busy_other := [u for u in check_units if u in ownership.other_owner]:
            raise ValueError(
                f"Requested unit(s) {busy_other} are currently leased by another Experimenter "
                f"(free: {list(ownership.available)}, held by `{owner}`: {list(ownership.same_owner)})."
            )
        if dirty := [u for u in check_units if u in ownership.dirty_interrupted]:
            raise ValueError(
                f"Requested unit(s) {dirty} have an interrupted lease awaiting cleanup "
                "verification; call `release_interrupted_lease` first."
            )

    def _update_existing_lease(
        self,
        eid: str,
        existing: ActiveExperimentLease,
        *,
        owner: str,
        requested: Sequence[str],
        ownership: _UnitOwnershipPartition,
        execution_mode: ExecutionMode | None,
        topology_key: str | None,
        is_inline_fast_screen: bool,
        recalibrate_estimate: bool,
    ) -> ActiveExperimentLease:
        if existing.owner != owner:
            raise ValueError(f"Item `#{eid}` is already leased by `{existing.owner}`.")
        prev_topo = existing.topology_key
        if topology_key is not None:
            existing.topology_key = topology_key.strip() or "default"
        topo_changed = topology_key is not None and existing.topology_key != prev_topo
        if is_inline_fast_screen:
            existing.is_inline_fast_screen = True
        if (
            (execution_mode is not None and existing.execution_mode != execution_mode)
            or topo_changed
            or recalibrate_estimate
        ):
            prev_exec = existing.execution_mode
            eff_exec = execution_mode if execution_mode is not None else existing.execution_mode
            if recalibrate_estimate:
                existing.estimated_seconds = None
            existing.execution_mode = eff_exec
            item_now = self.workflow.exploration_pool.get(eid)
            recalibrated, live_target = resolve_tracked_lease_duration_targets(
                self.workflow.exploration_pool.list(),
                lease=existing,
                explorer_expected_seconds=item_now.expected_duration_seconds,
                target_conditions=[tm.condition for tm in item_now.target_metrics],
                target_scopes=[tm.scope for tm in item_now.target_metrics],
                topology_key=existing.topology_key,
                required_units=item_now.required_units,
                execution_mode=eff_exec,
                previous_execution_mode=prev_exec,
                previous_topology_key=prev_topo if topo_changed else None,
            )
            existing.estimated_seconds = recalibrated
            existing.live_target_seconds = live_target
            if item_now.status != "mature":
                pool_exec_updates: dict[str, object] = {
                    "estimated_seconds": recalibrated,
                    "topology_key": existing.topology_key,
                }
                if eff_exec is not None:
                    pool_exec_updates["execution_mode"] = eff_exec
                self.workflow.exploration_pool.update(eid, pool_exec_updates)
            self.workflow.publish_agent_states()
        if not requested or tuple(requested) == existing.units:
            return existing
        self._validate_requested_units(
            requested,
            owner=owner,
            ownership=ownership,
            allowed_existing=existing.units,
        )
        if extra_units := [u for u in requested if u not in existing.units]:
            existing.units = (*existing.units, *extra_units)
            for uid in extra_units:
                existing.unit_descriptions[uid] = self.resource_units[uid]
            existing_set = set(existing.units)
            for other_eid, other_lease in self.active_leases.items():
                if other_eid != eid and (set(other_lease.units) & existing_set):
                    other_lease.shared_pipeline = True
                    existing.shared_pipeline = True
            self.workflow.publish_agent_states()
        return existing
