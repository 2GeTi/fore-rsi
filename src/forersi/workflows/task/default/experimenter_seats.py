# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `ExperimenterSeatPool` for seat lifecycle, two-phase quota rotation, and failover.

Exclusively owns per-worker `ExperimenterAgent` bindings, saved logical seat names, preferred
`(ModelSettings, AllocationProfileTuple)` continuity across generations, and per-worker lifecycle
locks (`self._worker_locks`). Coordinates lease-preserving handoffs with `ExperimentLeaseTable`
without ever terminating healthy running benchmark processes:

    ensure_worker_agent(worker_index)
        --> acquire per-worker lock (_worker_locks[worker_index])
        --> retire over-quota idle agent onto successor seat + transfer_owned_leases
        --> spawn replacement via agent_scheduler preserving preferred settings/profile
        --> adopt owned leases + save checkpoint & publish agent states

    rotate_over_quota_idle_agents() (two-pass downward-quota safety)
        --> Pass 1: retire excess workers (idx >= desired) first, then highest-index over-quota
        --> trim unspawned trailing saved_agent_names without active leases
        --> Pass 2: spawn replacements only for eligible workers after slots are freed

    handle_experimenter_quota_failover(worker_index, agent, quota_err)
        --> before_replace: prepare successor, build lease-preserving briefing, transfer_owned_leases
        --> resolve_workflow_quota_exhaustion(workflow, ..., before_replace=...)
        --> finalize_quota_failover_handoff + notify_queue (running hardware leases stay alive)
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.handoffs.briefing import (
    PendingSeatLeaseRelease,
    Turn1Briefing,
    VerifiedFact,
    active_role_harnesses,
    archive_unspawned_member_retirement,
    build_default_boundary_briefing,
    check_boundary_rotation_due,
    finalize_quota_failover_handoff,
    prepare_quota_failover_successor,
    release_pending_seat_leases,
    retire_agent_onto_successor_seat,
)
from forersi.workflow_runtimes.handoffs.turn_errors import AgentQuotaExhaustedError
from forersi.workflow_runtimes.runtime.agent_scheduler import AllocationProfileTuple, ModelSettings
from forersi.workflow_runtimes.runtime.quota_lifecycle import resolve_workflow_quota_exhaustion
from forersi.workflow_runtimes.state_graph import InboxMessage, is_direct_oversight_sender

from .checkpoint import EXPERIMENTERS_WORKGROUP_NAME
from .deterministic_scheduler import is_deterministic_lease
from .experimenter_agent import ExperimenterAgent

if TYPE_CHECKING:
    from .experimenter_driver import ExperimentLeaseTable

__all__ = [
    "ExperimenterSeatPool",
    "has_oversight_inbox_message",
]


def has_oversight_inbox_message(messages: Sequence[InboxMessage]) -> bool:
    """Return `True` when any unread notice comes from an oversight, coordination, or system sender."""
    return any(is_direct_oversight_sender(str(entry.get("sender") or "")) for entry in messages)


class ExperimenterSeatPool:
    """Single natural owner of `Experimenter` worker seats, per-worker locks, and quota rotations."""

    def __init__(self, table: ExperimentLeaseTable) -> None:
        self.table = table
        self.saved_agent_names: list[str] = []
        self._live_worker_agents: dict[int, ExperimenterAgent] = {}
        self._preferred_worker_settings: dict[
            int, tuple[ModelSettings, AllocationProfileTuple]
        ] = {}
        self._worker_locks: dict[int, asyncio.Lock] = {}

    # ------------------------------------------------------------------
    # Read-only seat, live-worker, and checkpoint queries
    # ------------------------------------------------------------------

    def live_agent(
        self,
        worker_index: int,
        default: ExperimenterAgent | None = None,
    ) -> ExperimenterAgent | None:
        """Return the currently tracked live `ExperimenterAgent` on `worker_index`, or `default`."""
        return self._live_worker_agents.get(worker_index, default)

    def live_agents(self) -> tuple[ExperimenterAgent, ...]:
        """Return a snapshot tuple of all currently tracked live `ExperimenterAgent` instances."""
        return tuple(self._live_worker_agents.values())

    def saved_agent_name_for(self, worker_index: int) -> str:
        """Return the saved logical seat name at `worker_index`, or `""` when unset."""
        if 0 <= worker_index < len(self.saved_agent_names):
            return self.saved_agent_names[worker_index]
        return ""

    def resolve_worker_owner_name(
        self,
        worker_index: int | None,
        agent: ExperimenterAgent | None = None,
    ) -> str | None:
        """Resolve the logical Experimenter seat name for `worker_index` or `agent`."""
        if agent is not None and agent.agent_name.strip():
            return agent.agent_name.strip()
        if worker_index is None:
            return None
        live = self._live_worker_agents.get(worker_index)
        if live is not None and live.agent_name.strip():
            return live.agent_name.strip()
        if 0 <= worker_index < len(self.saved_agent_names):
            saved = self.saved_agent_names[worker_index].strip()
            if saved:
                return saved
        return None

    def draining_worker_names(self, desired_workers: int) -> list[str]:
        """Return active excess worker seat names still draining in-flight hardware leases."""
        return [
            ag.agent_name
            for w_idx, ag in self._live_worker_agents.items()
            if w_idx >= desired_workers
            and bool(
                self.table.owned_lease_ids_for_worker(
                    w_idx,
                    ag,
                    desired_workers=desired_workers,
                )
            )
        ]

    def find_worker_index_for_agent(
        self,
        agent_name: str,
        desired_workers: int,
    ) -> int | None:
        """Resolve which worker slot (`0 <= idx < desired_workers`) owns `agent_name`."""
        target = agent_name.strip()
        if not target or desired_workers <= 0:
            return None
        group = self.table.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        for idx in range(desired_workers):
            live = self._live_worker_agents.get(idx)
            if (
                live is not None
                and not live.agent_runtime.closed
                and live.state not in (AgentState.RETIRED, AgentState.FAILED)
                and live.agent_name == target
            ):
                return idx
        for idx in range(min(desired_workers, len(self.saved_agent_names))):
            saved_name = self.saved_agent_names[idx]
            if saved_name == target and (group is None or not group.is_member_retired(saved_name)):
                return idx
        _, seat_num, _ = parse_member_seat_and_generation(target)
        seat_idx = seat_num - 1
        if 0 <= seat_idx < desired_workers:
            live = self._live_worker_agents.get(seat_idx)
            if (
                live is not None
                and not live.agent_runtime.closed
                and live.state not in (AgentState.RETIRED, AgentState.FAILED)
            ):
                return seat_idx
            if seat_idx < len(self.saved_agent_names) and self.saved_agent_names[seat_idx]:
                saved_seat = self.saved_agent_names[seat_idx]
                if group is None or not group.is_member_retired(saved_seat):
                    return seat_idx
        return None

    def resolve_worker_seat_name(
        self,
        worker_index: int,
        explicit_name: str | None = None,
    ) -> str:
        """Resolve the active or next non-retired `Experimenter` seat name for `worker_index`."""
        return self.table.workflow.resolve_workgroup_seat_name(
            EXPERIMENTERS_WORKGROUP_NAME,
            "experimenter",
            worker_index + 1,
            explicit_name=explicit_name,
        )

    def expected_worker_seat_name(self, worker_index: int) -> str:
        """Resolve the deterministic logical seat name (`experimenter-1`, `experimenter-1-2`, ...) for `worker_index`."""
        live = self._live_worker_agents.get(worker_index)
        if (
            live is not None
            and not live.agent_runtime.closed
            and live.state not in (AgentState.RETIRED, AgentState.FAILED)
        ):
            return live.agent_name
        if worker_index < len(self.saved_agent_names) and self.saved_agent_names[worker_index]:
            return self.resolve_worker_seat_name(
                worker_index,
                self.saved_agent_names[worker_index],
            )
        ckpt_names = self.table.workflow.checkpoint.experimenter_pool_agents
        if worker_index < len(ckpt_names) and ckpt_names[worker_index]:
            return self.resolve_worker_seat_name(worker_index, ckpt_names[worker_index])
        return self.resolve_worker_seat_name(worker_index)

    def worker_has_saved_inbox(
        self,
        worker_index: int,
        *,
        oversight_only: bool = False,
    ) -> bool:
        """Return whether `EXPERIMENTERS_WORKGROUP_NAME.saved_inboxes` holds unread mail for `worker_index`."""
        workflow = self.table.workflow
        group = workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        if group is None or not group.saved_inboxes:
            return False
        expected_name = self.expected_worker_seat_name(worker_index)
        saved = group.peek_saved_inbox(
            expected_name,
            role_prefix="experimenter",
            extra_reserved_names=workflow.saved_workgroup_member_names(
                EXPERIMENTERS_WORKGROUP_NAME
            ),
        )
        if not oversight_only:
            return bool(saved)
        return has_oversight_inbox_message(saved)

    def snapshot_agent_names(self) -> list[str]:
        """Return slot-indexed active and saved `Experimenter` member names for `checkpoint.json`.

        Purpose:
            Persist active and resting logical seat names without re-introducing retired members.
        Callers:
            `TaskDefaultWorkflow.build_checkpoint`.
        Outputs & side effects:
            Pure read-only `list[str]`; zero mutations.
        Failure & rollback invariants:
            Deduplicates names across slots and trims trailing empty placeholders.
        """
        workflow = self.table.workflow
        group = workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        highest_idx = max(
            len(self.saved_agent_names) - 1,
            max(self._live_worker_agents, default=-1),
        )
        merged: list[str] = []
        seen: set[str] = set()
        for idx in range(highest_idx + 1):
            live_member = self._live_worker_agents.get(idx)
            resolved_name = ""
            if (
                live_member is not None
                and not live_member.agent_runtime.closed
                and not live_member.state.is_terminal
                and (group is None or not group.is_member_retired(live_member.agent_name))
            ):
                resolved_name = live_member.agent_name
            elif idx < len(self.saved_agent_names):
                saved_name = self.saved_agent_names[idx]
                if saved_name and (group is None or not group.is_member_retired(saved_name)):
                    resolved_name = saved_name
            if resolved_name and resolved_name in seen:
                resolved_name = ""
            if resolved_name:
                seen.add(resolved_name)
            merged.append(resolved_name)
        if group is not None:
            for member in group.members_of_role(ExperimenterAgent):
                if (
                    not member.agent_runtime.closed
                    and not member.state.is_terminal
                    and not group.is_member_retired(member.agent_name)
                    and member.agent_name not in seen
                ):
                    seen.add(member.agent_name)
                    merged.append(member.agent_name)
        while merged and not merged[-1]:
            merged.pop()
        return merged

    def active_slot_agent_names(self) -> list[str]:
        """Return logical `Experimenter` seat names across live workers and 0-token waiting slots.

        Purpose:
            Project every authorized or lease-holding logical seat for `Work progress`, Watchdog
            target matching, and saved-inbox routing even before a worker spawns.
        Callers:
            `TaskDefaultWorkflow` projection and Watchdog steer/kick matching.
        Outputs & side effects:
            Ensures the `experimenters` workgroup exists; performs zero agent spawns or writes.
        Failure & rollback invariants:
            Never resurrects retired seat names from checkpoint history.
        """
        workflow = self.table.workflow
        has_experimenter = workflow.has_team_experimenter()
        has_llm_leases = any(
            lease.interrupted or not is_deterministic_lease(lease)
            for lease in self.table.active_leases.values()
        )
        if not has_experimenter and not has_llm_leases:
            return []
        desired_workers = self.table.desired_worker_count() if has_experimenter else 0
        ckpt_names = list(workflow.checkpoint.experimenter_pool_agents)
        slot_bound = max(
            desired_workers,
            len(self.saved_agent_names),
            len(ckpt_names),
            (max(self._live_worker_agents) + 1) if self._live_worker_agents else 0,
            1 if has_llm_leases else 0,
        )
        group = workflow.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
        names: list[str] = []
        for idx in range(slot_bound):
            live = self._live_worker_agents.get(idx)
            if (
                live is not None
                and not live.agent_runtime.closed
                and live.state not in (AgentState.RETIRED, AgentState.FAILED)
            ):
                chosen = live.agent_name
            elif idx < len(self.saved_agent_names) and self.saved_agent_names[idx]:
                chosen = self.resolve_worker_seat_name(idx, self.saved_agent_names[idx])
            elif (
                idx < len(ckpt_names)
                and ckpt_names[idx]
                and not group.is_member_retired(ckpt_names[idx])
                and (
                    idx < desired_workers
                    or any(
                        lease.owner == ckpt_names[idx]
                        for lease in self.table.active_leases.values()
                    )
                )
            ):
                chosen = self.resolve_worker_seat_name(idx, ckpt_names[idx])
            elif idx < desired_workers or (idx == 0 and has_llm_leases):
                chosen = self.resolve_worker_seat_name(idx)
            else:
                continue
            if chosen and chosen not in names:
                names.append(chosen)
        for member in group.members_of_role(ExperimenterAgent):
            if (
                not member.agent_runtime.closed
                and member.state not in (AgentState.RETIRED, AgentState.FAILED)
                and member.agent_name not in names
            ):
                names.append(member.agent_name)
        return names

    # ------------------------------------------------------------------
    # Seat state mutations, per-worker lifecycle, two-phase rotation, & failover
    # ------------------------------------------------------------------

    def clear_live_state(self) -> None:
        """Drop live worker bindings and preferred settings on workflow teardown."""
        self._live_worker_agents.clear()
        self._preferred_worker_settings.clear()

    def drop_live_worker_agent(
        self,
        worker_index: int,
        agent: ExperimenterAgent | None,
    ) -> None:
        """Unbind `agent` from `worker_index` only if it is still the active live binding."""
        if agent is not None and self._live_worker_agents.get(worker_index) is agent:
            self._live_worker_agents.pop(worker_index, None)

    def is_live_worker_agent(
        self,
        worker_index: int,
        agent: ExperimenterAgent | None,
    ) -> bool:
        """Verify `agent` is still the live bound worker instance before dispatching a turn.

        Clears stale closed/retired/failed bindings on `worker_index` so subsequent loops respawn
        cleanly.
        """
        if (
            agent is None
            or self._live_worker_agents.get(worker_index) is not agent
            or agent.agent_runtime.closed
            or agent.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            self.drop_live_worker_agent(worker_index, agent)
            return False
        return True

    def restore_saved_agent_names(self, raw_names: Sequence[str]) -> None:
        """Rehydrate slot-indexed `saved_agent_names` from checkpoint, resolving retired seats."""
        self.saved_agent_names = [
            self.resolve_worker_seat_name(idx, raw_name) if raw_name else ""
            for idx, raw_name in enumerate(raw_names)
        ]

    def set_worker_saved_agent_name(self, worker_index: int, agent_name: str) -> None:
        """Record `agent_name` into `self.saved_agent_names[worker_index]`, extending empty slots."""
        while len(self.saved_agent_names) <= worker_index:
            self.saved_agent_names.append("")
        self.saved_agent_names[worker_index] = agent_name

    def trim_unspawned_over_quota_saved_names(self, desired_workers: int) -> bool:
        """Trim and archive unspawned trailing `saved_agent_names` slots above `desired_workers`.

        Purpose:
            Keep persisted seat counts aligned with downward quota cuts while leaving any seat
            that owns a live worker or active hardware lease untouched. Must run on the event
            loop thread (use `_trim_unspawned_over_quota_saved_names_async` from async callers).
        Callers:
            `ExperimentLeaseTable.restore_from_checkpoint` and
            `TaskDefaultWorkflow._reconcile_unspawned_pool_quotas`.
        Outputs & side effects:
            Returns `True` when at least one unspawned slot was archived and removed.
        Failure & rollback invariants:
            Never removes a saved name referenced by `table.active_leases`.
        """
        candidates = self._collect_unspawned_trim_candidates(desired_workers)
        trimmed_any = False
        for w_idx, saved_name in candidates:
            self.saved_agent_names[w_idx] = ""
            archive_unspawned_member_retirement(
                self.table.workflow,
                EXPERIMENTERS_WORKGROUP_NAME,
                saved_name,
            )
            trimmed_any = True
        if trimmed_any:
            while self.saved_agent_names and not self.saved_agent_names[-1]:
                self.saved_agent_names.pop()
        return trimmed_any

    async def retire_worker_agent_if_over_quota(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        preserve_seat: bool = True,
    ) -> bool:
        """Acquire the per-worker lock, re-verify live binding, and retire over-quota `agent`.

        Purpose:
            Serialize external over-quota retirements (excess-slot and `AWAIT_QUEUE` paths) with
            `ensure_worker_agent` and `rotate_over_quota_idle_agents` so the same worker instance
            can never be retired twice or split lease ownership across racing callers.
        Callers:
            `ExperimenterWorkerPool.run_worker`.
        Outputs & side effects:
            Returns `True` when `agent` was retired; transfers active hardware leases via
            `table.transfer_owned_leases` without terminating background benchmark processes,
            trims trailing empty saved names when `preserve_seat=False`, persists checkpoint, and
            publishes updated agent states.
        Failure & rollback invariants:
            Acquires only `self._worker_lock(worker_index)` so peer workers never stall; returns
            `False` with zero mutations if `agent` is no longer bound to `worker_index` or
            `can_retire_if_over_quota()` is false.
        """
        async with self._worker_lock(worker_index):
            if self._live_worker_agents.get(worker_index) is not agent:
                return False
            retired = await self._retire_worker_agent_if_over_quota_locked(
                worker_index,
                agent,
                preserve_seat=preserve_seat,
            )
            if retired:
                if not preserve_seat:
                    while self.saved_agent_names and not self.saved_agent_names[-1]:
                        self.saved_agent_names.pop()
                    self.table.workflow.save_checkpoint()
                self.table.workflow.publish_agent_states()
                if (
                    not self.table.deterministic.is_draining_for_shared_write
                    and self.table.deterministic.has_pending_work()
                ):
                    self.table.notify_queue()
            return retired

    async def rotate_worker_agent_if_needed(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
    ) -> ExperimenterAgent | None:
        """Retire a watermark-due `ExperimenterAgent` onto `experimenter-N-2` while preserving leases.

        Purpose:
            Perform lossless post-compaction `55%` context-watermark rotation at clean step
            boundaries, preserving `(harness, model, effort)`, seat specialty/skills, and live
            hardware leases across generations.
        Callers:
            `ExperimenterWorkerPool.run_worker` at step boundaries.
        Outputs & side effects:
            Returns `agent` unchanged if rotation is not due; returns `None` after retiring onto
            its successor seat, transferring leases, and optionally binding an idle OAuth switch.
        Failure & rollback invariants:
            Serialized strictly by `self._worker_lock(worker_index)`.
        """
        reason = check_boundary_rotation_due(agent)
        if reason is None:
            return agent
        async with self._worker_lock(worker_index):
            if agent.state in (AgentState.RETIRED, AgentState.FAILED):
                return None
            prior_short = agent.agent_name
            cfg = agent.agent_runtime.agent_config
            self._preferred_worker_settings[worker_index] = self._capture_worker_settings_pair(
                agent
            )
            has_owned = any(
                lease.owner == prior_short for lease in self.table.active_leases.values()
            )
            pending_acct_switch = not has_owned and agent.needs_boundary_seat_account_switch()
            briefing = self._build_lease_handoff_briefing(agent) if has_owned else None
            successor_name = await retire_agent_onto_successor_seat(
                agent,
                reason=reason,
                briefing=briefing,
            )
            self.drop_live_worker_agent(worker_index, agent)
            self.set_worker_saved_agent_name(worker_index, successor_name)
            self.table.transfer_owned_leases(prior_short, successor_name)
            if pending_acct_switch:
                from forersi.agent_runtimes.account_profiles import bind_member_session_oauth_lease

                await asyncio.to_thread(
                    bind_member_session_oauth_lease,
                    cfg.harness,
                    self.table.workflow.session_directory,
                    agent.workgroup.workgroup_name,
                    successor_name,
                    default_model=cfg.model,
                    allow_idle_ignition=True,
                )
            self.table.workflow.save_checkpoint()
            self.table.workflow.publish_agent_states()
            return None

    async def ensure_worker_agent(
        self,
        worker_index: int,
        workspace_id: str,
        current: ExperimenterAgent | None,
        *,
        park_idle: bool = False,
    ) -> ExperimenterAgent:
        """Return a live quota-eligible `ExperimenterAgent` for `worker_index`, preserving active leases.

        Serialized per-worker via `self._worker_lock(worker_index)` so a worker awaiting
        `agent_scheduler.create_agent()` after a downward quota revision never blocks peer workers
        from retiring over-quota agents and freeing scheduler capacity.
        """
        workflow = self.table.workflow
        async with self._worker_lock(worker_index):
            group = workflow.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
            await group.reactivate_members(workflow)
            active = self._live_worker_agents.get(worker_index, current)
            if (
                active is not None
                and not active.agent_runtime.closed
                and active.state not in (AgentState.RETIRED, AgentState.FAILED)
            ):
                retired = await self._retire_worker_agent_if_over_quota_locked(
                    worker_index,
                    active,
                )
                if not retired:
                    self._live_worker_agents[worker_index] = active
                    return active
            elif active is not None:
                self.drop_live_worker_agent(worker_index, active)
            saved_name = self.expected_worker_seat_name(worker_index)
            desired_workers = max(1, self.table.desired_worker_count())
            has_pending_wait = bool(
                self.table.owned_lease_ids_for_worker(
                    worker_index,
                    None,
                    desired_workers=desired_workers,
                )
            ) or bool(self.table.fifo_queue and self.table.active_leases)
            initial_state = (
                AgentState.WAITING
                if has_pending_wait
                else (AgentState.SLEEPING if park_idle else None)
            )
            pref_entry = self._preferred_worker_settings.get(worker_index)
            created = await workflow.agent_scheduler.create_agent(
                agent_class=ExperimenterAgent,
                workgroup=group,
                workflow=workflow,
                workspace_id=workspace_id,
                is_entry_agent=False,
                initial_state=initial_state,
                saved_agent_name=saved_name,
                preferred_settings=pref_entry[0] if pref_entry is not None else None,
                preferred_profile=pref_entry[1] if pref_entry is not None else None,
            )
            self._live_worker_agents[worker_index] = created
            self.set_worker_saved_agent_name(worker_index, created.agent_name)
            self.table.adopt_worker_leases(worker_index, created, desired_workers=desired_workers)
            workflow.save_checkpoint()
            workflow.publish_agent_states()
            return created

    async def rotate_over_quota_idle_agents(self) -> None:
        """Retire all idle over-quota `Experimenter` workers first, then spawn eligible replacements.

        Two-pass ordering retires excess workers (`worker_index >= desired_workers`) before
        highest-index eligible workers so downward quota cuts release scheduler slots without
        needlessly cycling kept workers or blocking before excess workers retire.
        """
        workflow = self.table.workflow
        desired_workers = self.table.desired_worker_count()
        workspace_id = workflow.active_pool_workspace_id
        workers_to_replace: list[int] = []
        retired_any = False

        # Pass 1: retire excess workers first, then highest-index eligible over-quota workers.
        # Active workers holding hardware leases on a still-healthy model drain gracefully
        # until their leases settle so in-flight evaluations and KV context stay intact.
        ordered_workers = sorted(
            tuple(self._live_worker_agents.items()),
            key=lambda pair: (pair[0] < desired_workers, -pair[0]),
        )
        for w_idx, current_agent in ordered_workers:
            if current_agent.agent_runtime.closed or current_agent.state in (
                AgentState.RETIRED,
                AgentState.FAILED,
            ):
                self.drop_live_worker_agent(w_idx, current_agent)
                continue
            if not workflow.agent_scheduler.is_agent_over_quota(current_agent):
                continue
            if (
                current_agent.foreground_turn_lock.locked()
                or current_agent.agent_runtime.turn_active
            ):
                continue
            live_desired = self.table.desired_worker_count()
            has_active_leases = bool(
                self.table.owned_lease_ids_for_worker(
                    w_idx,
                    current_agent,
                    desired_workers=live_desired,
                )
            )
            if (
                has_active_leases
                and not workflow.agent_scheduler.is_agent_model_removed_or_exhausted(current_agent)
            ):
                continue
            async with self._worker_lock(w_idx):
                if self._live_worker_agents.get(w_idx) is not current_agent:
                    continue
                live_desired = self.table.desired_worker_count()
                preserve_seat = w_idx < live_desired
                retired = await self._retire_worker_agent_if_over_quota_locked(
                    w_idx,
                    current_agent,
                    preserve_seat=preserve_seat,
                )
                if retired:
                    retired_any = True
                    if workspace_id is not None and preserve_seat:
                        workers_to_replace.append(w_idx)

        if await self._trim_unspawned_over_quota_saved_names_async(
            self.table.desired_worker_count()
        ):
            retired_any = True

        if retired_any:
            while self.saved_agent_names and not self.saved_agent_names[-1]:
                self.saved_agent_names.pop()
            workflow.save_checkpoint()
            workflow.publish_agent_states()

        # Pass 2: spawn replacements only for eligible workers once all over-quota slots are freed.
        if workspace_id is not None:
            for w_idx in sorted(workers_to_replace):
                if w_idx >= self.table.desired_worker_count():
                    continue
                if not workflow.agent_scheduler.has_healthy_quota((ExperimenterAgent,)):
                    break
                try:
                    await self.ensure_worker_agent(
                        w_idx,
                        workspace_id,
                        None,
                        park_idle=True,
                    )
                except AgentQuotaExhaustedError as quota_err:
                    logger.warning(
                        "Deferred idle Experimenter replacement on worker #{} until quota recovers: {}",
                        w_idx,
                        quota_err,
                    )
                    break
        self.table.notify_queue()

    async def handle_experimenter_quota_failover(
        self,
        worker_index: int,
        agent: ExperimenterAgent | None,
        error: AgentQuotaExhaustedError,
    ) -> None:
        """Fail over `worker_index` onto backup quota when available, or pause with leases intact.

        Purpose:
            Handle `AgentQuotaExhaustedError` on an `Experimenter` slot by promoting the seat onto
            its successor, transferring any active hardware leases without killing healthy running
            processes, and delegating quota exhaustion resolution to `resolve_workflow_quota_exhaustion`.
        Callers:
            `ExperimenterWorkerPool.run_worker` and
            `ExperimenterMaintenanceController._run_authorized_shared_turn`.
        Outputs & side effects:
            Updates `saved_agent_names`, `_preferred_worker_settings`, and lease ownership; re-raises
            `error` when no backup quota or pause recovery is available.
        Failure & rollback invariants:
            Never tears down active hardware benchmark processes on quota failover.
        """
        workflow = self.table.workflow
        target_agent = (
            error.agent if isinstance(error.agent, ExperimenterAgent) else None
        ) or agent
        prior_short = target_agent.agent_name if target_agent is not None else ""
        prior_full = target_agent.get_full_name() if target_agent is not None else ""
        successor_short = ""
        failover_briefing: Turn1Briefing | None = None
        had_saved_history = False

        async def _assign_worker_successor_before_replace() -> None:
            nonlocal successor_short, failover_briefing, had_saved_history
            if target_agent is None:
                return
            has_owned = any(
                lease.owner == prior_short for lease in self.table.active_leases.values()
            )
            for w_idx, live in list(self._live_worker_agents.items()):
                if live is target_agent:
                    self._live_worker_agents.pop(w_idx, None)
            had_saved_history, successor_short = await prepare_quota_failover_successor(
                workflow,
                target_agent,
                force_history=has_owned,
            )
            if had_saved_history or has_owned:
                failover_briefing = (
                    self._build_lease_handoff_briefing(target_agent)
                    if has_owned
                    else await asyncio.to_thread(
                        build_default_boundary_briefing,
                        target_agent,
                        kind="boundary",
                    )
                )
            if successor_short:
                self.set_worker_saved_agent_name(worker_index, successor_short)
            self._preferred_worker_settings[worker_index] = self._capture_worker_settings_pair(
                target_agent
            )
            if successor_short and successor_short != prior_short:
                self.table.transfer_owned_leases(prior_short, successor_short)

        live_to_discard = (
            target_agent
            if (
                target_agent is not None
                and target_agent.agent_name in target_agent.workgroup.agents
            )
            else None
        )
        if not await resolve_workflow_quota_exhaustion(
            workflow,
            live_to_discard,
            error,
            required_roles=(ExperimenterAgent,),
            before_replace=_assign_worker_successor_before_replace,
        ):
            raise error
        if target_agent is not None:
            if had_saved_history:
                await finalize_quota_failover_handoff(
                    workflow,
                    target_agent,
                    prior_short=prior_short,
                    prior_full=prior_full,
                    successor_short=successor_short,
                    error=error,
                    briefing=failover_briefing,
                )
            self.table.notify_queue()
        return None

    # ------------------------------------------------------------------
    # Private seat lock, retirement, disk-scan, briefing, and settings helpers
    # ------------------------------------------------------------------

    def _worker_lock(self, worker_index: int) -> asyncio.Lock:
        """Return the per-worker agent lifecycle lock so one waiting worker never blocks peers."""
        return self._worker_locks.setdefault(worker_index, asyncio.Lock())

    def _is_unspawned_trimmable_slot(self, worker_index: int, saved_name: str) -> bool:
        """Return `True` when `worker_index` is unlocked, holds no live worker, and `saved_name` owns no active lease."""
        if not saved_name:
            return False
        slot_lock = self._worker_locks.get(worker_index)
        if slot_lock is not None and slot_lock.locked():
            return False
        live_on_slot = self._live_worker_agents.get(worker_index)
        if (
            live_on_slot is not None
            and not live_on_slot.agent_runtime.closed
            and not live_on_slot.state.is_terminal
        ):
            return False
        return not any(lease.owner == saved_name for lease in self.table.active_leases.values())

    def _collect_unspawned_trim_candidates(self, desired_workers: int) -> list[tuple[int, str]]:
        """Collect `(worker_index, saved_name)` trailing over-quota slots eligible for trimming."""
        candidates: list[tuple[int, str]] = []
        for w_idx in range(len(self.saved_agent_names) - 1, desired_workers - 1, -1):
            saved_name = self.saved_agent_names[w_idx]
            if self._is_unspawned_trimmable_slot(w_idx, saved_name):
                candidates.append((w_idx, saved_name))
        return candidates

    async def _trim_unspawned_over_quota_saved_names_async(self, desired_workers: int) -> bool:
        """Trim unspawned trailing slots with off-loop read-only disk scan and event-loop state commits.

        Purpose:
            Prevent cross-thread mutation or iteration over shared event-loop state
            (`active_leases`, `saved_agent_names`, `workgroups`, `checkpoint`) while still
            keeping saved-transcript filesystem scans off the event loop.
        Callers:
            `rotate_over_quota_idle_agents`.
        Outputs & side effects:
            Returns `True` when at least one unspawned trailing slot was archived and removed.
        Failure & rollback invariants:
            Re-verifies on the event loop after `await` that each candidate slot is still above
            `desired_workers`, unspawned, and holds no active hardware leases before mutating state.
        """
        candidates = self._collect_unspawned_trim_candidates(desired_workers)
        if not candidates:
            return False
        candidate_names = tuple(dict.fromkeys(name for _, name in candidates))
        scanned_history = await asyncio.to_thread(
            _scan_unspawned_member_disk_history,
            self.table.workflow.session_directory,
            EXPERIMENTERS_WORKGROUP_NAME,
            candidate_names,
        )
        trimmed_any = False
        pending_oauth_releases: list[PendingSeatLeaseRelease] = []
        workflow = self.table.workflow
        live_desired = self.table.desired_worker_count()
        effective_desired = max(desired_workers, live_desired)
        for w_idx, saved_name in candidates:
            if (
                w_idx < effective_desired
                or w_idx >= len(self.saved_agent_names)
                or self.saved_agent_names[w_idx] != saved_name
                or not self._is_unspawned_trimmable_slot(w_idx, saved_name)
            ):
                continue
            self.saved_agent_names[w_idx] = ""
            files, has_history = scanned_history.get(saved_name, ((), False))
            archive_unspawned_member_retirement(
                workflow,
                EXPERIMENTERS_WORKGROUP_NAME,
                saved_name,
                explicit_files=files,
                has_saved_history=has_history,
                pending_oauth_releases=pending_oauth_releases,
            )
            trimmed_any = True
        if trimmed_any:
            while self.saved_agent_names and not self.saved_agent_names[-1]:
                self.saved_agent_names.pop()
        if pending_oauth_releases:
            await asyncio.to_thread(
                release_pending_seat_leases,
                workflow.session_directory,
                pending_oauth_releases,
            )
        return trimmed_any

    async def _retire_worker_agent_if_over_quota_locked(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        preserve_seat: bool = True,
    ) -> bool:
        """Retire idle over-quota `agent` while the caller holds `self._worker_lock(worker_index)`.

        Transfers active hardware leases via `table.transfer_owned_leases` without terminating
        background experiment processes.
        """
        if not agent.can_retire_if_over_quota():
            return False
        prior_full = agent.get_full_name()
        prior_short = agent.agent_name
        has_owned = any(
            lease.owner == prior_short for lease in self.table.active_leases.values()
        ) or bool(
            self.table.owned_lease_ids_for_worker(
                worker_index,
                agent,
                desired_workers=self.table.desired_worker_count(),
            )
        )
        # Graceful draining: never retire a leased Experimenter on a healthy same-model shrink;
        # keep its KV context intact until active leases settle, retiring only on model removal/exhaustion.
        if (
            has_owned
            and not self.table.workflow.agent_scheduler.is_agent_model_removed_or_exhausted(agent)
        ):
            return False
        if preserve_seat:
            briefing = (
                self._build_lease_handoff_briefing(agent)
                if has_owned
                else await asyncio.to_thread(
                    build_default_boundary_briefing,
                    agent,
                    kind="boundary",
                )
            )
            prior_harness = normalize_budget_harness_key(agent.agent_runtime.harness_name)
            successor_name = await retire_agent_onto_successor_seat(
                agent,
                reason=f"Live backend/model switch from {prior_full}",
                briefing=briefing,
                planned=False,
                release_oauth_lease=(
                    prior_harness
                    not in active_role_harnesses(self.table.workflow, ExperimenterAgent)
                ),
            )
            self.drop_live_worker_agent(worker_index, agent)
            self.set_worker_saved_agent_name(worker_index, successor_name)
            self.table.transfer_owned_leases(prior_short, successor_name)
            self.table.workflow.save_checkpoint()
            return True
        if not await agent.retire_if_over_quota():
            return False
        self.drop_live_worker_agent(worker_index, agent)
        if (
            worker_index < len(self.saved_agent_names)
            and self.saved_agent_names[worker_index] == prior_short
        ):
            self.saved_agent_names[worker_index] = ""
        self.table.transfer_owned_leases(prior_short, "")
        return True

    def _build_lease_handoff_briefing(self, prior_agent: ExperimenterAgent) -> Turn1Briefing:
        """Build a `Turn1Briefing` preserving in-flight background hardware leases across switch."""
        facts = [
            VerifiedFact(
                source=str(self.table.workflow.runbook_path),
                fact=line.lstrip("- ").strip(),
            )
            for line in prior_agent.handoff_state_lines()
            if line.strip()
        ]
        return Turn1Briefing(
            kind="boundary",
            clarified_stage_goal=(
                "Continue monitoring and settling preserved in-flight hardware leases and queued "
                "experiments on the newly configured Experimenter backend without disturbing live "
                "background processes."
            ),
            verified_code_and_env_facts=tuple(facts),
        )

    def _capture_worker_settings_pair(
        self,
        agent: ExperimenterAgent,
    ) -> tuple[ModelSettings, AllocationProfileTuple]:
        cfg = agent.agent_runtime.agent_config
        prior_slot = self.table.workflow.agent_scheduler.active_agents.get(agent)
        settings: ModelSettings = (
            prior_slot[1]
            if prior_slot is not None
            else (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
        )
        return settings, (agent.specialty, cfg.skills, cfg.knowledge)


def _scan_unspawned_member_disk_history(
    session_directory: Path,
    workgroup_name: str,
    candidate_names: tuple[str, ...],
) -> dict[str, tuple[tuple[Path, ...], bool]]:
    """Read-only off-loop disk scan collecting `(transcript_files, has_harness_history)` per candidate."""
    from forersi.agent_runtimes import find_saved_member_harnesses
    from forersi.agent_runtimes.usage.saved_transcript import list_saved_member_transcript_files

    scanned: dict[str, tuple[tuple[Path, ...], bool]] = {}
    for saved_name in candidate_names:
        files = tuple(
            list_saved_member_transcript_files(session_directory, workgroup_name, saved_name)
        )
        has_harness = bool(files) or bool(
            find_saved_member_harnesses(session_directory, workgroup_name, saved_name)
        )
        scanned[saved_name] = (files, has_harness)
    return scanned
