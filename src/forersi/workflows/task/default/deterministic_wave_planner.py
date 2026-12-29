# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner affinity wave dispatcher, off-lease pre-check cache, and batch packing plane.

Exclusively owns per-candidate wave arrival order, anti-starvation bypass counters, and
`(fingerprint, resident_topology)` pre-check caches (`WaveAffinityPlanner`), plus stateless
candidate pre-check execution (`run_item_precheck`):

    dispatch_waves (under wave_dispatch_lock; never acquires shared_rw_lock write lock)
        --> prune finished runners --> guard contract/fault/drain/runbook
        --> Priority 0 `#0` reference calibration claim (if pending)
        --> parallel off-lease pre-checks cached by `(fingerprint, resident_topology)`
        --> pack parallel unit groups (1 standby cap, wide anti-starvation, idle steals)
        --> Phase 1 synchronous zero-await `claim_units` across assigned & stolen batches
        --> Phase 2 per-group topology pre-checks, affinity replan, and runner launch
            +-- [fault/drain mid-Phase-2] --> release unstarted leases on remaining groups
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.evaluation.ladder import (
    AUTO_EVAL_AGENT_NAME,
    DeterministicEvalContract,
)
from forersi.workflow_runtimes.evaluation.wave_planning import (
    MAX_AFFINITY_BYPASS_COUNT,
    CandidatePrecheckOutcome,
    PlannedWaveRun,
    WaveCandidateDescriptor,
    order_wave_candidates_by_affinity,
    run_candidate_wave_precheck,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem

from .baseline_calibration import pending_baseline_calibration_rungs
from .checkpoint import EvaluationMode
from .deterministic_execution import resolve_primary_parent_workspace
from .state_machine import ActiveExperimentLease

if TYPE_CHECKING:
    from .deterministic_scheduler import DeterministicEvalScheduler

__all__ = [
    "WaveAffinityPlanner",
    "run_item_precheck",
]

_MAX_CO_LEASE_STANDBY_PER_GROUP = 1


async def run_item_precheck(
    scheduler: DeterministicEvalScheduler,
    contract: DeterministicEvalContract,
    item: ExplorationItem,
    *,
    evaluation_mode: EvaluationMode,
    resident_topology: str | None,
) -> CandidatePrecheckOutcome | None:
    """Run `<0.1s` off-lease workspace pre-check under non-blocking `shared_rw_lock` read guard.

    Returns `None` without blocking `wave_dispatch_lock` when a shared-harness write or drain is
    already active so callers can yield cleanly without caching or bouncing.
    """
    async with scheduler.shared_rw_lock.try_read_lock() as acquired:
        if not acquired:
            return None
        workflow = scheduler.workflow
        eid = item.exploration_id or ""
        return await run_candidate_wave_precheck(
            contract=contract,
            session_directory=workflow.session_directory,
            shared_directory=workflow.shared_directory,
            item_directory=workflow.exploration_pool.item_directory(eid, item.name),
            workspace_path=(
                Path(item.code_workspace_path).resolve()
                if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
                else None
            ),
            parent_workspace_path=resolve_primary_parent_workspace(workflow, item),
            exploration_id=eid,
            evaluation_mode=evaluation_mode,
            experiment_spec=item.experiment_spec,
            resident_topology=resident_topology,
        )


def _is_unstarted_auto_standby(lease: ActiveExperimentLease) -> bool:
    return (
        lease.owner == AUTO_EVAL_AGENT_NAME
        and not lease.interrupted
        and lease.co_lease_standby
        and lease.pid is None
        and not lease.experiment_commands
    )


def _precheck_uses_resident_topology(contract: DeterministicEvalContract) -> bool:
    cmd = contract.precheck_command or ""
    return "{resident_topology}" in cmd or "FRSI_RESIDENT_TOPOLOGY" in cmd


@dataclass(slots=True)
class _QueuedWaveEntry:
    """Arrival order, anti-starvation count, and `(fingerprint, resident_topology)` pre-check cache."""

    arrival_order: int
    affinity_bypasses: int = 0
    bypassed_by: set[str] = field(default_factory=set)
    precheck_cache: dict[tuple[str, str], CandidatePrecheckOutcome] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _WaveDispatchPlan:
    assigned_by_group: dict[tuple[str, ...], list[tuple[str, CandidatePrecheckOutcome]]]
    mature_cal_stolen_modes: dict[str, EvaluationMode]
    released_narrow_standby: bool


class WaveAffinityPlanner:
    """Single owner of wave dispatch, arrival order, anti-starvation counts, and pre-check cache."""

    def __init__(self, scheduler: DeterministicEvalScheduler) -> None:
        self._scheduler = scheduler
        self._entries: dict[str, _QueuedWaveEntry] = {}
        self._arrival_counter: int = 0

    # ------------------------------------------------------------------
    # Queue-entry lifecycle and stale pre-check eviction
    # ------------------------------------------------------------------

    def record_arrival(self, exploration_id: str) -> _QueuedWaveEntry:
        """Register or return the wave arrival entry for `exploration_id`."""
        eid = exploration_id.strip()
        if existing := self._entries.get(eid):
            return existing
        self._arrival_counter += 1
        created = _QueuedWaveEntry(arrival_order=self._arrival_counter)
        self._entries[eid] = created
        return created

    def discard(self, exploration_id: str) -> None:
        """Remove `exploration_id` from volatile wave arrival and pre-check tracking."""
        self._entries.pop(exploration_id.strip(), None)

    def reset_for_queue(self, queued_ids: Sequence[str]) -> None:
        """Clear volatile wave tracking and re-seed arrival order from `queued_ids`."""
        self._entries.clear()
        for qid in queued_ids:
            self.record_arrival(qid)

    def evict_stale_prechecks(
        self,
        *,
        cleared_topo: str | None,
        still_resident: set[str],
        cleanup_ran: bool,
    ) -> None:
        """Evict cached warm/hot-reload pre-check outcomes invalidated by topology teardown."""
        for wave_entry in self._entries.values():
            if not wave_entry.precheck_cache:
                continue
            stale_keys = [
                cache_key
                for cache_key, cached_outcome in wave_entry.precheck_cache.items()
                if (
                    cleared_topo is not None
                    and cache_key[1] == cleared_topo
                    and cleared_topo not in still_resident
                )
                or (
                    cleanup_ran
                    and cache_key[1] == ""
                    and (
                        cached_outcome.warm_reuse_compatible
                        or cached_outcome.hot_reload_compatible
                        or cached_outcome.explicit_execution_mode in ("warm_reuse", "hot_reload")
                    )
                )
            ]
            for stale_key in stale_keys:
                wave_entry.precheck_cache.pop(stale_key, None)

    # ------------------------------------------------------------------
    # Read-only group-topology inspection
    # ------------------------------------------------------------------

    def pinned_active_lease(self, unit_group: tuple[str, ...]) -> ActiveExperimentLease | None:
        """Return only the lease that has physically entered execution on `unit_group`."""
        return next(
            (
                lease
                for lease in self._scheduler.table.active_leases.values()
                if lease.owner == AUTO_EVAL_AGENT_NAME
                and lease.units == unit_group
                and not lease.interrupted
                and not lease.co_lease_standby
                and (lease.pid is not None or bool(lease.experiment_commands))
            ),
            None,
        )

    def unit_group_effective_topology(self, unit_group: tuple[str, ...]) -> str | None:
        """Return the live running lease's topology key or the group's warm resident topology."""
        if (pinned := self.pinned_active_lease(unit_group)) is not None:
            return pinned.topology_key or "default"
        return self._scheduler.resident_topology_by_group.get(",".join(unit_group))

    # ------------------------------------------------------------------
    # Top-level wave dispatch, topology pre-checks, and affinity replan
    # ------------------------------------------------------------------

    async def dispatch_waves(self) -> None:
        """Pre-check queued batches off-lease, pack parallel unit groups, and co-lease waves.

        Purpose: run the complete 0-token dispatch pass under `wave_dispatch_lock` without ever
            acquiring `shared_rw_lock` write access.
        Caller: `WaveRunnerPool._run_wave_supervisor`, `WaveRunnerPool._run_unit_group_wave`.
        Output and side effects: claims Priority-0 `#0` calibrations, bounces invalid checkouts,
            packs/steals affinity waves, spawns per-group runners, and saves checkpoint on changes.
        Failure invariants: Phase 1 claims are synchronous with zero `await`; any mid-Phase-2 fault
            or shared write drain releases all remaining unstarted group leases back to the queue.
        """
        scheduler = self._scheduler
        table, workflow = scheduler.table, scheduler.workflow
        async with scheduler.wave_dispatch_lock:
            scheduler.runners.prune_finished_runners()
            contract = scheduler.contract
            if (
                contract is None
                or scheduler.fault_reason is not None
                or scheduler.is_draining_for_shared_write
                or not (table.runbook_ready or workflow.runbook_path.is_file())
            ):
                return

            # Stage: Priority 0 incremental `#0` reference calibration when `#0` is already mature.
            self._try_claim_pending_baseline_calibration()

            candidate_ids = [
                eid
                for eid in table.ordered_queued_ids(exclude_deferred=True)
                if scheduler.can_evaluate(eid)
            ]
            has_stealable_standby = bool(table.free_units()) and any(
                _is_unstarted_auto_standby(lease)
                and self.pinned_active_lease(lease.units) is not None
                for lease in table.active_leases.values()
            )
            if not candidate_ids and not has_stealable_standby:
                return

            # Stage: off-lease parallel pre-check & invalid candidate bounce.
            surviving = await self._precheck_queued_candidates(contract, candidate_ids)
            if (
                scheduler.fault_reason is not None
                or scheduler.contract is None
                or scheduler.is_draining_for_shared_write
            ):
                return

            # Stage: pack parallel unit groups (1 standby cap, wide guard, idle steals).
            plan = self._plan_wave_assignments_and_steals(contract, surviving)
            if not plan.assigned_by_group:
                if plan.released_narrow_standby:
                    workflow.save_checkpoint()
                    workflow.publish_agent_states()
                return

            # Stage: two-phase atomic claim + topology pre-check + runner launch.
            claimed_any = await self._commit_wave_assignments(plan)
            if claimed_any or plan.released_narrow_standby:
                workflow.save_checkpoint()
                workflow.publish_agent_states()

    async def ensure_group_topology_prechecks(self, unit_group: tuple[str, ...]) -> None:
        """Populate per-group `(fingerprint, anchor_topology)` pre-checks when `precheck_command` reads topology."""
        scheduler = self._scheduler
        table, workflow, contract = scheduler.table, scheduler.workflow, scheduler.contract
        if (
            contract is None
            or scheduler.is_draining_for_shared_write
            or not _precheck_uses_resident_topology(contract)
        ):
            return
        anchor_topo = (self.unit_group_effective_topology(unit_group) or "").strip()
        pinned = self.pinned_active_lease(unit_group)
        targets: list[tuple[str, ExplorationItem, str, str]] = []
        for lease in list(table.active_leases.values()):
            if (
                lease.owner != AUTO_EVAL_AGENT_NAME
                or lease.units != unit_group
                or lease.interrupted
                or lease is pinned
            ):
                continue
            with suppress(FileNotFoundError):
                item = workflow.exploration_pool.get(lease.item_id)
                fp = item.submitted_workspace_fingerprint or ""
                if (fp, anchor_topo) not in self.record_arrival(lease.item_id).precheck_cache:
                    targets.append((lease.item_id, item, fp, anchor_topo))
        if not targets:
            return

        outcomes = await asyncio.gather(
            *(
                run_item_precheck(
                    scheduler,
                    contract,
                    item,
                    evaluation_mode=(
                        table.active_leases[eid].evaluation_mode
                        if eid in table.active_leases
                        else table.queued_modes.get(eid, "full")
                    ),
                    resident_topology=anchor_topo or None,
                )
                for eid, item, _, _ in targets
            )
        )
        self._apply_precheck_outcomes(
            targets,
            outcomes,
            fault_prefix="Group pre-check fault",
            release_group_on_fault=unit_group,
        )

    def replan_unit_group_wave_order(self, unit_group: tuple[str, ...]) -> None:
        """Reorder unstarted co-leased candidates on `unit_group` against live resident topology."""
        scheduler = self._scheduler
        table, workflow, contract = scheduler.table, scheduler.workflow, scheduler.contract
        if contract is None:
            return
        group_leases = [
            lease
            for lease in table.active_leases.values()
            if lease.owner == AUTO_EVAL_AGENT_NAME
            and lease.units == unit_group
            and not lease.interrupted
        ]
        if not group_leases:
            return

        pinned_active = self.pinned_active_lease(unit_group)
        reorder_targets = [
            lease for lease in group_leases if pinned_active is None or lease is not pinned_active
        ]
        anchor_topology = (
            (pinned_active.topology_key or "default")
            if pinned_active is not None
            else scheduler.resident_topology_by_group.get(",".join(unit_group))
        )

        descriptors: list[WaveCandidateDescriptor] = []
        for idx, lease in enumerate(reorder_targets):
            eid = lease.item_id
            try:
                item = workflow.exploration_pool.get(eid)
            except FileNotFoundError:
                continue
            tier = table.queue_priority_tier(eid, item, evaluation_mode=lease.evaluation_mode)
            entry = self.record_arrival(eid)
            meta = self._lookup_entry_precheck(
                contract,
                entry,
                item.submitted_workspace_fingerprint or "",
                anchor_topology,
            )
            descriptors.append(
                WaveCandidateDescriptor(
                    exploration_id=eid,
                    priority_tier=tier,
                    estimated_seconds=max(1, int(lease.estimated_seconds or 60)),
                    topology_key=meta.topology_key,
                    hot_reload_compatible=meta.hot_reload_compatible,
                    warm_reuse_compatible=meta.warm_reuse_compatible,
                    explicit_execution_mode=meta.explicit_execution_mode,
                    affinity_bypasses=entry.affinity_bypasses,
                    arrival_order=entry.arrival_order or idx,
                )
            )

        planned_runs: list[PlannedWaveRun] = order_wave_candidates_by_affinity(
            descriptors,
            resident_topology=anchor_topology,
            max_affinity_bypasses=MAX_AFFINITY_BYPASS_COUNT,
        )
        if not planned_runs and pinned_active is None:
            return

        for run_slot in planned_runs:
            if target_lease := table.active_leases.get(run_slot.exploration_id):
                with suppress(ValueError):
                    table.claim_units(
                        target_lease.item_id,
                        owner=target_lease.owner,
                        resource_ids=list(target_lease.units),
                        note=target_lease.note,
                        experimenter_model=None,
                        execution_mode=run_slot.planned_execution_mode,
                        topology_key=run_slot.topology_key,
                    )
            for bypassed_eid in run_slot.bypassed_ids:
                b_entry = self.record_arrival(bypassed_eid)
                if run_slot.exploration_id not in b_entry.bypassed_by:
                    b_entry.bypassed_by.add(run_slot.exploration_id)
                    b_entry.affinity_bypasses += 1

        ordered_group_ids: list[str] = []
        if pinned_active is not None:
            ordered_group_ids.append(pinned_active.item_id)
        ordered_group_ids.extend(r.exploration_id for r in planned_runs)
        table.reorder_unit_group_leases(unit_group, ordered_group_ids)

    # ------------------------------------------------------------------
    # Private dispatch stages, pre-check adjudication, and affinity helpers
    # ------------------------------------------------------------------

    def _try_claim_pending_baseline_calibration(self) -> None:
        scheduler = self._scheduler
        table, workflow = scheduler.table, scheduler.workflow
        pending_cal_rungs = pending_baseline_calibration_rungs(scheduler)
        if not pending_cal_rungs or BASELINE_ID in table.active_leases:
            return
        next_cal_rung = pending_cal_rungs[0]
        with suppress(FileNotFoundError):
            base_item = workflow.exploration_pool.get(BASELINE_ID)
            needed_u = max(
                1, min(int(base_item.required_units or 1), max(1, len(table.resource_units)))
            )
            free_u = list(table.free_units())
            cal_group: tuple[str, ...] | None = (
                tuple(free_u[:needed_u])
                if len(free_u) >= needed_u
                else next(
                    (
                        grp
                        for grp in scheduler.runners.active_runner_groups()
                        if len(grp) == needed_u
                    ),
                    None,
                )
            )
            if cal_group is None:
                return
            prev_queued_mode = table.queued_modes.get(BASELINE_ID)
            table.queued_modes[BASELINE_ID] = next_cal_rung
            try:
                table.claim_units(
                    BASELINE_ID,
                    owner=AUTO_EVAL_AGENT_NAME,
                    resource_ids=list(cal_group),
                    note=f"0-token #0 ladder calibration ({next_cal_rung})",
                    allow_mature_baseline_calibration=True,
                )
            except ValueError:
                if prev_queued_mode is None:
                    table.queued_modes.pop(BASELINE_ID, None)
                else:
                    table.queued_modes[BASELINE_ID] = prev_queued_mode
            else:
                scheduler.attempted_baseline_cal_rungs.add(next_cal_rung.lower())
                self.replan_unit_group_wave_order(cal_group)
                scheduler.runners.ensure_group_runner(cal_group, check_active_lease=False)
                workflow.save_checkpoint()
                workflow.publish_agent_states()

    async def _precheck_queued_candidates(
        self,
        contract: DeterministicEvalContract,
        candidate_ids: Sequence[str],
    ) -> list[tuple[str, ExplorationItem, str, _QueuedWaveEntry]]:
        if not candidate_ids:
            return []
        scheduler = self._scheduler
        table, workflow = scheduler.table, scheduler.workflow

        uses_res_topo = _precheck_uses_resident_topology(contract)
        if uses_res_topo:
            topo_set = {
                (self.unit_group_effective_topology(grp) or "").strip()
                for grp in scheduler.runners.active_runner_groups()
            } | {t.strip() for t in scheduler.resident_topology_by_group.values() if t.strip()}
            if table.free_units() or not topo_set:
                topo_set.add("")
            target_topos: tuple[str, ...] = tuple(sorted(topo_set))
        else:
            target_topos = ("",)

        items_by_id = {
            it.exploration_id: it for it in workflow.exploration_pool.list() if it.exploration_id
        }
        need_precheck: list[tuple[str, ExplorationItem, str, str]] = []
        for eid in candidate_ids:
            item = items_by_id.get(eid)
            if item is None or item.status != "queued_for_experiment":
                continue
            entry = self.record_arrival(eid)
            fp = item.submitted_workspace_fingerprint or ""
            for topo_key in target_topos:
                if (fp, topo_key) not in entry.precheck_cache:
                    need_precheck.append((eid, item, fp, topo_key))

        if need_precheck:
            outcomes = await asyncio.gather(
                *(
                    run_item_precheck(
                        scheduler,
                        contract,
                        item,
                        evaluation_mode=table.queued_modes.get(eid, "full"),
                        resident_topology=(topo_key or None) if uses_res_topo else None,
                    )
                    for eid, item, _, topo_key in need_precheck
                )
            )
            if not self._apply_precheck_outcomes(
                need_precheck,
                outcomes,
                fault_prefix="Off-lease pre-check fault",
            ):
                return []

        surviving: list[tuple[str, ExplorationItem, str, _QueuedWaveEntry]] = []
        for eid in table.ordered_queued_ids(exclude_deferred=True):
            if not scheduler.can_evaluate(eid):
                continue
            with suppress(FileNotFoundError):
                live_item = workflow.exploration_pool.get(eid)
                if live_item.status == "queued_for_experiment":
                    surviving.append(
                        (
                            eid,
                            live_item,
                            live_item.submitted_workspace_fingerprint or "",
                            self.record_arrival(eid),
                        )
                    )
        return surviving

    def _plan_wave_assignments_and_steals(
        self,
        contract: DeterministicEvalContract,
        surviving: Sequence[tuple[str, ExplorationItem, str, _QueuedWaveEntry]],
    ) -> _WaveDispatchPlan:
        scheduler = self._scheduler
        table, workflow = scheduler.table, scheduler.workflow
        total_units = max(1, len(table.resource_units))
        available_free = list(table.free_units())
        target_groups_by_size: dict[int, list[tuple[str, ...]]] = {}
        for active_grp in scheduler.runners.active_runner_groups():
            target_groups_by_size.setdefault(len(active_grp), []).append(active_grp)

        standby_count_by_group: dict[tuple[str, ...], int] = {}
        for lease in table.active_leases.values():
            if _is_unstarted_auto_standby(lease):
                standby_count_by_group[lease.units] = standby_count_by_group.get(lease.units, 0) + 1

        assigned_by_group: dict[tuple[str, ...], list[tuple[str, CandidatePrecheckOutcome]]] = {}
        rr_cursor: dict[int, int] = {}
        blocked_wider_needed = 0
        blocked_wider_key: tuple[int, int] | None = None

        def _record_blocked_wider(needed_units: int, priority_key: tuple[int, int]) -> None:
            nonlocal blocked_wider_needed, blocked_wider_key
            if blocked_wider_key is None or priority_key < blocked_wider_key:
                blocked_wider_key = priority_key
                blocked_wider_needed = needed_units
            elif priority_key == blocked_wider_key:
                blocked_wider_needed = max(blocked_wider_needed, needed_units)

        for eid, item, _, _ in surviving:
            needed = max(1, min(int(item.required_units or 1), total_units))
            if (
                needed > 1
                and len(available_free) < needed
                and not target_groups_by_size.get(needed)
            ):
                _record_blocked_wider(needed, table.queue_priority_key(eid, item))

        for eid, item, fp, entry in surviving:
            needed = max(1, min(int(item.required_units or 1), total_units))
            key = table.queue_priority_key(eid, item)
            if (
                blocked_wider_key is not None
                and needed < blocked_wider_needed
                and key >= blocked_wider_key
            ):
                continue
            if len(available_free) >= needed:
                new_grp = tuple(available_free[:needed])
                del available_free[:needed]
                target_groups_by_size.setdefault(needed, []).append(new_grp)
                grp_topo = scheduler.resident_topology_by_group.get(",".join(new_grp))
                assigned_by_group.setdefault(new_grp, []).append(
                    (eid, self._lookup_entry_precheck(contract, entry, fp, grp_topo))
                )
                continue
            matching_groups = target_groups_by_size.get(needed, [])
            if not matching_groups:
                if needed > 1:
                    _record_blocked_wider(needed, key)
                continue
            eligible_groups = [
                grp
                for grp in matching_groups
                if standby_count_by_group.get(grp, 0) < _MAX_CO_LEASE_STANDBY_PER_GROUP
            ]
            if not eligible_groups:
                continue
            preferred = next(
                (
                    grp
                    for grp in eligible_groups
                    if (eff_topo := self.unit_group_effective_topology(grp))
                    and self._matches_group_affinity(
                        self._lookup_entry_precheck(contract, entry, fp, eff_topo),
                        eff_topo,
                    )
                ),
                None,
            )
            if preferred is None:
                idx = rr_cursor.get(needed, 0) % len(eligible_groups)
                rr_cursor[needed] = idx + 1
                preferred = eligible_groups[idx]
            standby_count_by_group[preferred] = standby_count_by_group.get(preferred, 0) + 1
            pref_topo = self.unit_group_effective_topology(preferred)
            assigned_by_group.setdefault(preferred, []).append(
                (eid, self._lookup_entry_precheck(contract, entry, fp, pref_topo))
            )

        # Evict lower-priority narrow unstarted standbys so a blocked wider job cannot starve.
        released_narrow_standby = False
        if blocked_wider_needed > 0 and blocked_wider_key is not None:
            for s_eid, s_lease in list(table.active_leases.items()):
                if (
                    s_eid != BASELINE_ID
                    and _is_unstarted_auto_standby(s_lease)
                    and len(s_lease.units) < blocked_wider_needed
                    and self._lease_priority_key(s_eid, s_lease) >= blocked_wider_key
                ):
                    table.release_item_lease(s_eid, requeue=True)
                    released_narrow_standby = True

        # Steal unstarted lookahead standbys from busy groups onto newly idle free units.
        mature_cal_stolen_modes: dict[str, EvaluationMode] = {}
        if available_free and blocked_wider_needed == 0:
            stealable = sorted(
                (
                    (
                        self._lease_priority_key(s_eid, s_lease),
                        self.record_arrival(s_eid).arrival_order,
                        s_eid,
                        s_lease,
                    )
                    for s_eid, s_lease in list(table.active_leases.items())
                    if _is_unstarted_auto_standby(s_lease)
                    and self.pinned_active_lease(s_lease.units) is not None
                ),
                key=lambda row: (row[0], row[1]),
            )
            for _, _, s_eid, s_lease in stealable:
                needed = len(s_lease.units)
                if needed <= 0 or len(available_free) < needed:
                    continue
                live_lease = table.active_leases.get(s_eid)
                if live_lease is None or not _is_unstarted_auto_standby(live_lease):
                    continue
                s_fp = ""
                is_mature_base_cal = False
                with suppress(FileNotFoundError):
                    s_item_now = workflow.exploration_pool.get(s_eid)
                    s_fp = s_item_now.submitted_workspace_fingerprint or ""
                    is_mature_base_cal = s_eid == BASELINE_ID and s_item_now.status == "mature"
                stolen_mode = live_lease.evaluation_mode
                new_grp = tuple(available_free[:needed])
                del available_free[:needed]
                table.release_item_lease(s_eid, requeue=True)
                if is_mature_base_cal:
                    mature_cal_stolen_modes[s_eid] = stolen_mode
                    table.queued_modes[s_eid] = stolen_mode
                grp_topo = scheduler.resident_topology_by_group.get(",".join(new_grp))
                outcome = self._lookup_entry_precheck(
                    contract, self.record_arrival(s_eid), s_fp, grp_topo
                )
                assigned_by_group.setdefault(new_grp, []).append((s_eid, outcome))

        return _WaveDispatchPlan(
            assigned_by_group=assigned_by_group,
            mature_cal_stolen_modes=mature_cal_stolen_modes,
            released_narrow_standby=released_narrow_standby,
        )

    async def _commit_wave_assignments(self, plan: _WaveDispatchPlan) -> bool:
        scheduler = self._scheduler
        table = scheduler.table
        # Phase 1 (synchronous, zero `await`): atomically claim all assigned & stolen leases.
        claimed_any = False
        claimed_groups: list[tuple[str, ...]] = []
        for unit_group, batch_pairs in plan.assigned_by_group.items():
            group_claimed = False
            for eid, outcome in batch_pairs:
                stolen_cal_mode = plan.mature_cal_stolen_modes.get(eid)
                with suppress(ValueError):
                    table.claim_units(
                        eid,
                        owner=AUTO_EVAL_AGENT_NAME,
                        resource_ids=list(unit_group),
                        note=(
                            f"0-token #0 ladder calibration ({stolen_cal_mode})"
                            if stolen_cal_mode is not None
                            else "0-token deterministic affinity wave"
                        ),
                        experimenter_model=None,
                        topology_key=outcome.topology_key,
                        allow_mature_baseline_calibration=(stolen_cal_mode is not None),
                    )
                    if stolen_cal_mode is not None:
                        scheduler.attempted_baseline_cal_rungs.add(stolen_cal_mode.lower())
                    scheduler.aborted_eval_items.discard(eid)
                    claimed_any = True
                    group_claimed = True
            if group_claimed:
                claimed_groups.append(unit_group)

        # Phase 2: run topology pre-checks, replan wave order, and spawn runners; release all
        # remaining unstarted group leases if a fault or shared write drain starts mid-Phase-2.
        for idx, unit_group in enumerate(claimed_groups):
            if (
                scheduler.fault_reason is not None
                or scheduler.contract is None
                or scheduler.is_draining_for_shared_write
            ):
                for rem_group in claimed_groups[idx:]:
                    scheduler.runners.release_unstarted_group_leases(rem_group)
                break
            await self.ensure_group_topology_prechecks(unit_group)
            if (
                scheduler.fault_reason is not None
                or scheduler.contract is None
                or scheduler.is_draining_for_shared_write
            ):
                for rem_group in claimed_groups[idx:]:
                    scheduler.runners.release_unstarted_group_leases(rem_group)
                break
            self.replan_unit_group_wave_order(unit_group)
            scheduler.runners.ensure_group_runner(unit_group, check_active_lease=True)
        return claimed_any

    def _apply_precheck_outcomes(
        self,
        targets: Sequence[tuple[str, ExplorationItem, str, str]],
        outcomes: Sequence[CandidatePrecheckOutcome | None],
        *,
        fault_prefix: str,
        release_group_on_fault: tuple[str, ...] | None = None,
    ) -> bool:
        scheduler = self._scheduler
        if (
            scheduler.contract is None
            or scheduler.fault_reason is not None
            or scheduler.is_draining_for_shared_write
            or any(outcome is None for outcome in outcomes)
        ):
            return False
        bounced_ids: set[str] = set()
        for (eid, _, fp, topo_key), outcome in zip(targets, outcomes, strict=True):
            if outcome is None or eid in bounced_ids:
                continue
            if outcome.is_infra_fault:
                if release_group_on_fault is not None:
                    scheduler.runners.release_unstarted_group_leases(release_group_on_fault)
                scheduler.trip_eval_fault(f"{fault_prefix} on `#{eid}`: {outcome.bounce_reason}")
                return False
            if not outcome.ok and eid != BASELINE_ID:
                bounced_ids.add(eid)
                scheduler.table.return_queued_item(
                    eid,
                    reason=outcome.bounce_reason or "Rejected by pre-check.",
                    retire=False,
                )
            else:
                self.record_arrival(eid).precheck_cache[(fp, topo_key)] = outcome
        if bounced_ids:
            scheduler.workflow.explorers.wake_all()
            scheduler.workflow.save_checkpoint()
        return True

    def _lease_priority_key(
        self,
        exploration_id: str,
        lease: ActiveExperimentLease,
    ) -> tuple[int, int]:
        with suppress(FileNotFoundError):
            item = self._scheduler.workflow.exploration_pool.get(exploration_id)
            return self._scheduler.table.queue_priority_key(
                exploration_id, item, evaluation_mode=lease.evaluation_mode
            )
        return (3, 0)

    @staticmethod
    def _lookup_entry_precheck(
        contract: DeterministicEvalContract,
        entry: _QueuedWaveEntry,
        fingerprint: str,
        resident_topology: str | None,
    ) -> CandidatePrecheckOutcome:
        topo_key = (
            (resident_topology or "").strip() if _precheck_uses_resident_topology(contract) else ""
        )
        if cached := entry.precheck_cache.get((fingerprint, topo_key)):
            return cached
        if fallback := entry.precheck_cache.get((fingerprint, "")):
            return fallback
        return CandidatePrecheckOutcome(
            ok=True,
            warm_reuse_compatible=contract.supports_warm_reuse,
        )

    @staticmethod
    def _matches_group_affinity(
        outcome: CandidatePrecheckOutcome,
        effective_topology: str,
    ) -> bool:
        if outcome.explicit_execution_mode == "cold_start":
            return False
        if outcome.explicit_execution_mode in ("hot_reload", "warm_reuse"):
            return outcome.topology_key == effective_topology
        return outcome.topology_key == effective_topology and (
            outcome.hot_reload_compatible or outcome.warm_reuse_compatible
        )
