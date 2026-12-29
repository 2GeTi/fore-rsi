# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Explorer seat lifecycle, single-node model family lock, over-quota rotation, and fault isolation.

Single owner of per-slot lifecycle locks (`_slot_locks`), protecting peer retirement liveness so a
slot waiting in `agent_scheduler.create_agent()` after a downward quota cut never deadlocks sibling
slots trying to release capacity. Enforces:
  - Single-node model family hard lock (same-family wait on temporary exhaustion; deterministic
    retirement preserving attribution, `workspace.patch`, `measurements`, and `artifacts/` only
    when the operator explicitly removes that family from `Explorer` quotas).
  - Two-pass over-quota idle rotation (retire excess/highest-index seats first, spawn regular
    replacements second) and overflow seat yielding without thundering-herd self-retirement.
  - Post-compaction `55%` watermark rotation onto `-2`/`-3` with pending boundary OAuth binding.
  - 3-tier conversation-local window fault isolation that never retires an unfalsified candidate.

Seat lifecycle flow:
    ensure_slot_agent(slot) [per-slot lock]
        --> reactivate workgroup --> retire over-quota if needed --> create_agent(required_family)
        +-- [429 quota exhausted] --> handle_quota_failover() (backup same-family or in-place wait)
        +-- [family removed]      --> settle_removed_family_slot() (deterministic retire, 0 cross-family LLM)
        +-- [window turn fault]   --> isolate_slot_turn_fault() (streak 1 heal -> streak 2 rotate -> pause)
"""

from __future__ import annotations

import asyncio
from collections import Counter
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name, find_saved_member_harnesses
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.exploration_pool import ACTIVE_EXPLORATION_STATUSES, ExplorationItem
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.handoffs.briefing import (
    Turn1Briefing,
    active_role_harnesses,
    archive_unspawned_member_retirement_async,
    build_default_boundary_briefing,
    check_boundary_rotation_due,
    clear_pending_turn1_briefing,
    finalize_quota_failover_handoff,
    prepare_quota_failover_successor,
    retire_agent_onto_successor_seat,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentQuotaExhaustedError,
    AgentTurnError,
    MemberTurnFaultGuard,
    isolate_local_worker_fault,
)
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.runtime.agent_scheduler import ModelSettings, infer_model_family
from forersi.workflow_runtimes.runtime.quota_lifecycle import resolve_workflow_quota_exhaustion

from .checkpoint import EXPLORERS_WORKGROUP_NAME
from .explorer_agent import ExplorerAgent
from .explorer_briefings import ARTIFACTS_DIR_NAME, build_quota_failover_briefing
from .state_machine import ExplorerSlot, ExplorerStep

if TYPE_CHECKING:
    from .explorer_driver import ExplorerPoolDriver

__all__ = [
    "ExplorerSeatManager",
]


class ExplorerSeatManager:
    """Single owner of per-slot `ExplorerAgent` lifecycle locks, family locks, and quota failover."""

    def __init__(self, driver: ExplorerPoolDriver) -> None:
        self._driver = driver
        self._slot_locks: dict[int, asyncio.Lock] = {}

    # ------------------------------------------------------------------
    # Read-only seat lock queries, family locking, and overflow accounting
    # ------------------------------------------------------------------

    def slot_lock(self, slot_index: int) -> asyncio.Lock:
        """Return the per-slot agent lifecycle lock so one waiting slot never blocks peer retirements."""
        return self._slot_locks.setdefault(slot_index, asyncio.Lock())

    def is_slot_locked(self, slot_index: int) -> bool:
        """Return whether `slot_index`'s lifecycle lock is currently held."""
        lock = self._slot_locks.get(slot_index)
        return lock is not None and lock.locked()

    def pop_slot_lock(self, slot_index: int) -> None:
        """Remove the tracked per-slot lock entry after an unbound overflow slot is trimmed."""
        self._slot_locks.pop(slot_index, None)

    def locked_slot_model_family(self, slot: ExplorerSlot) -> str | None:
        """Return the locked model family for `slot` while `slot.active_item_id` is unsettled.

        Enforces the single-node family invariant: an exploration node never switches across
        model families mid-node. When a family remains configured and is temporarily quota-depleted,
        the slot waits for same-family recovery; when the operator explicitly removes that family
        from `Explorer`'s declared quotas (`has_configured_role_family == False`), `run_slot_loop`
        retires the unsettled node deterministically without starting a cross-family LLM turn.
        """
        if slot.active_item_id is None:
            return None
        if slot.agent is not None:
            cfg = slot.agent.agent_runtime.agent_config
            return infer_model_family(cfg.harness, cfg.model)
        if slot.preferred_settings is not None:
            return infer_model_family(slot.preferred_settings[0], slot.preferred_settings[1])
        wf = self._driver.workflow
        with suppress(FileNotFoundError):
            bound_item = wf.exploration_pool.get(slot.active_item_id)
            member_lookup = bound_item.explorer_name or slot.saved_agent_name
            saved_harnesses = (
                find_saved_member_harnesses(
                    wf.session_directory,
                    EXPLORERS_WORKGROUP_NAME,
                    member_lookup,
                    include_seat_lineage=True,
                )
                if member_lookup
                else ()
            )
            item_harness = saved_harnesses[0] if saved_harnesses else ""
            if bound_item.explorer_model or item_harness:
                return infer_model_family(item_harness, bound_item.explorer_model)
        if slot.saved_agent_name:
            saved_harnesses = find_saved_member_harnesses(
                wf.session_directory,
                EXPLORERS_WORKGROUP_NAME,
                slot.saved_agent_name,
                include_seat_lineage=True,
            )
            if saved_harnesses:
                return infer_model_family(saved_harnesses[0], None)
            saved_cfg = wf.resolve_saved_member_agent_config(
                ExplorerAgent.role_name,
                slot.saved_agent_name,
            )
            if saved_cfg is not None and (saved_cfg.model or saved_cfg.harness):
                return infer_model_family(saved_cfg.harness, saved_cfg.model)
        return None

    def slot_effective_model_family(self, slot: ExplorerSlot) -> str | None:
        """Infer the model family currently held or preferred by `slot` (bound or unbound)."""
        if slot.agent is not None:
            cfg = slot.agent.agent_runtime.agent_config
            return infer_model_family(cfg.harness, cfg.model)
        if slot.active_item_id is not None:
            return self.locked_slot_model_family(slot)
        if slot.preferred_settings is not None:
            return infer_model_family(slot.preferred_settings[0], slot.preferred_settings[1])
        if slot.saved_agent_name:
            saved_cfg = self._driver.workflow.resolve_saved_member_agent_config(
                ExplorerAgent.role_name,
                slot.saved_agent_name,
            )
            if saved_cfg is not None and (saved_cfg.model or saved_cfg.harness):
                return infer_model_family(saved_cfg.harness, saved_cfg.model)
        return None

    def resolve_slot_preferred_settings(
        self,
        slot: ExplorerSlot,
    ) -> tuple[
        Any,
        tuple[str, tuple[str, ...], tuple[str, ...]] | None,
    ]:
        """Resolve `(preferred_settings, preferred_profile)` across seat rotations and resume."""
        wf = self._driver.workflow
        pref_settings = slot.preferred_settings
        pref_profile = slot.preferred_profile
        role_quotas = wf.agent_scheduler.quotas.get(ExplorerAgent, {})
        if pref_settings is None and slot.active_item_id:
            with suppress(FileNotFoundError):
                bound_item = wf.exploration_pool.get(slot.active_item_id)
                if bound_item.explorer_model:
                    matched = next(
                        (
                            settings
                            for settings, lim in role_quotas.items()
                            if lim != 0 and settings[1] == bound_item.explorer_model
                        ),
                        None,
                    )
                    if matched is not None:
                        pref_settings = matched
        if (pref_settings is None or pref_profile is None) and slot.saved_agent_name:
            saved_cfg = wf.resolve_saved_member_agent_config(
                ExplorerAgent.role_name,
                slot.saved_agent_name,
            )
            if saved_cfg is not None:
                if pref_settings is None:
                    pref_settings = (
                        canonical_harness_name(saved_cfg.harness),
                        saved_cfg.model,
                        saved_cfg.effort,
                    )
                if pref_profile is None and (
                    saved_cfg.specialty or saved_cfg.skills or saved_cfg.knowledge
                ):
                    pref_profile = (
                        saved_cfg.specialty,
                        saved_cfg.skills,
                        saved_cfg.knowledge,
                    )
        return pref_settings, pref_profile

    def count_elastic_passive_waiting_slots(self, *, max_slots: int, base_quota: int) -> int:
        """Count externally waiting slots strictly within per-`(ExplorerAgent, settings)` elastic headroom."""
        total_headroom = max(0, max_slots - base_quota)
        if total_headroom <= 0:
            return 0
        scheduler = self._driver.workflow.agent_scheduler
        role_quotas = scheduler.quotas.get(ExplorerAgent, {})
        if not role_quotas:
            return 0
        waiting_by_settings: Counter[ModelSettings] = Counter()
        for slot in self._driver.slots:
            if not slot.is_waiting_externally:
                continue
            resolved: ModelSettings | None = None
            if slot.agent is not None:
                bound = scheduler.active_agents.get(slot.agent)
                if bound is not None:
                    resolved = bound[1]
                else:
                    cfg = slot.agent.agent_runtime.agent_config
                    resolved = (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
            if resolved is None:
                pref_settings, _ = self.resolve_slot_preferred_settings(slot)
                if isinstance(pref_settings, tuple) and len(pref_settings) == 3:
                    resolved = (
                        canonical_harness_name(str(pref_settings[0])),
                        pref_settings[1],
                        pref_settings[2],
                    )
            if resolved is None:
                continue
            if resolved not in role_quotas:
                resolved = next(
                    (s for s in role_quotas if s[:2] == resolved[:2]),
                    next((s for s in role_quotas if resolved[1] and s[1] == resolved[1]), None),
                )
            if resolved is not None and resolved in role_quotas:
                waiting_by_settings[resolved] += 1

        elastic_waiting = 0
        for settings, wait_cnt in waiting_by_settings.items():
            base_lim = role_quotas.get(settings, 0)
            if scheduler.is_pair_exhausted(settings[0], settings[1]) or base_lim == 0:
                continue
            slot_cap = scheduler.max_role_slots(ExplorerAgent, base_lim, settings=settings)
            if slot_cap is None or base_lim == "unlimited":
                elastic_waiting += wait_cnt
            else:
                bucket_headroom = max(0, int(slot_cap) - int(base_lim))
                elastic_waiting += min(wait_cnt, bucket_headroom)
        return min(total_headroom, elastic_waiting)

    def should_yield_seat_to_bound_overflow(self, candidate_slot: ExplorerSlot) -> bool:
        """Return whether `candidate_slot` is among excess regular slots needed by draining overflow nodes.

        Computes the exact seat budget left after accounting for active non-yielding regular slots
        and draining bound overflow slots (`slot_index >= authorized`, `active_item_id is not None`,
        `state != AWAIT_EXPERIMENT`). Passive `AWAIT_EXPERIMENT` regular slots holding a live agent
        yield first, followed only by the highest-index idle unbound regular slots needed to cover
        the overflow deficit, avoiding thundering-herd self-retirement when 1 overflow node drains.
        """
        driver = self._driver
        wf = driver.workflow
        authorized = wf.authorized_explorer_slots()
        if candidate_slot.slot_index >= authorized:
            return False
        if (
            driver.primary_study_owner_slot == candidate_slot.slot_index
            or driver.baseline_claim_owner_slot == candidate_slot.slot_index
        ):
            return False
        is_unbound_regular = candidate_slot.active_item_id is None
        is_passive_await_with_agent = (
            candidate_slot.active_item_id is not None
            and candidate_slot.state == ExplorerStep.AWAIT_EXPERIMENT
            and candidate_slot.agent is not None
        )
        if not (is_unbound_regular or is_passive_await_with_agent):
            return False

        scheduler = wf.agent_scheduler
        draining_overflow: list[tuple[ExplorerSlot, str | None]] = []
        for peer in driver.slots:
            if (
                peer.slot_index < authorized
                or peer.active_item_id is None
                or peer.state == ExplorerStep.AWAIT_EXPERIMENT
            ):
                continue
            peer_family = self.locked_slot_model_family(peer)
            if peer_family is not None and (
                not scheduler.has_configured_role_family(ExplorerAgent, peer_family)
                or not scheduler.has_healthy_role_quota(
                    ExplorerAgent,
                    required_family=peer_family,
                )
            ):
                continue
            draining_overflow.append((peer, peer_family))
        if not draining_overflow:
            return False

        family_caps: dict[str, int | None] = {}
        for settings, limit in tuple(scheduler.quotas.get(ExplorerAgent, {}).items()):
            if scheduler.is_pair_exhausted(settings[0], settings[1]):
                continue
            fam = infer_model_family(settings[0], settings[1])
            slot_cap = scheduler.max_role_slots(ExplorerAgent, limit, settings=settings)
            if slot_cap is None:
                family_caps[fam] = None
            elif fam not in family_caps:
                family_caps[fam] = slot_cap
            elif family_caps[fam] is not None:
                family_caps[fam] = int(family_caps[fam] or 0) + slot_cap

        committed_total = len(draining_overflow)
        committed_by_family: Counter[str] = Counter(
            fam for _, fam in draining_overflow if fam is not None
        )
        yieldable_regular: list[ExplorerSlot] = []
        for reg in driver.slots:
            if reg.slot_index >= authorized:
                continue
            reg_is_foundation = (
                driver.primary_study_owner_slot == reg.slot_index
                or driver.baseline_claim_owner_slot == reg.slot_index
            )
            reg_yieldable = not reg_is_foundation and (
                reg.active_item_id is None
                or (reg.state == ExplorerStep.AWAIT_EXPERIMENT and reg.agent is not None)
            )
            if reg_yieldable:
                yieldable_regular.append(reg)
            else:
                committed_total += 1
                if (reg_fam := self.slot_effective_model_family(reg)) is not None:
                    committed_by_family[reg_fam] += 1

        available_total = max(0, authorized - committed_total)
        available_by_family: dict[str, int | None] = {
            fam: (None if cap is None else max(0, cap - committed_by_family[fam]))
            for fam, cap in family_caps.items()
        }
        # Keep active `SELECT_DIRECTION` slots running in ascending index order; passive
        # `AWAIT_EXPERIMENT` holders and highest-index unbound slots fall outside the kept budget.
        ordered_yieldable = sorted(
            yieldable_regular,
            key=lambda s: (0 if s.active_item_id is None else 1, s.slot_index),
        )
        kept_total = 0
        kept_by_family: Counter[str] = Counter()
        for reg in ordered_yieldable:
            reg_fam = self.slot_effective_model_family(reg)
            fam_avail = available_by_family.get(reg_fam) if reg_fam is not None else None
            can_keep = kept_total < available_total and (
                reg_fam is None
                or reg_fam not in available_by_family
                or fam_avail is None
                or kept_by_family[reg_fam] < fam_avail
            )
            if reg is candidate_slot:
                return not can_keep
            if can_keep:
                kept_total += 1
                if reg_fam is not None:
                    kept_by_family[reg_fam] += 1
        return False

    def session_has_other_live_progress(self, waiting_slot: ExplorerSlot) -> bool:
        """Return whether sibling Explorer families or Experimenter runs can still advance."""
        wf = self._driver.workflow
        if wf.agent_scheduler.has_healthy_role_quota(ExplorerAgent):
            for peer in self._driver.slots:
                if peer is waiting_slot:
                    continue
                peer_family = self.locked_slot_model_family(peer)
                if peer_family is None or wf.agent_scheduler.has_healthy_role_quota(
                    ExplorerAgent,
                    required_family=peer_family,
                ):
                    return True
        return bool(wf.experiments.active_leases) or bool(wf.experiments.fifo_queue)

    # ------------------------------------------------------------------
    # Seat creation, yielding, rotation, quota failover, and fault recovery
    # ------------------------------------------------------------------

    async def ensure_slot_agent(
        self,
        slot: ExplorerSlot,
        workspace_id: str,
        *,
        park_idle: bool = False,
    ) -> ExplorerAgent:
        """Ensure one live quota-eligible `ExplorerAgent` bound to `slot`.

        Serialized per-slot via `self.slot_lock(slot.slot_index)` rather than a pool-wide lock so
        a slot awaiting `agent_scheduler.create_agent()` after a downward quota revision never
        blocks peer slots from retiring over-quota agents and releasing scheduler capacity.
        """
        driver = self._driver
        wf = driver.workflow
        async with self.slot_lock(slot.slot_index):
            group = wf.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
            await group.reactivate_members(wf)
            existing = slot.agent
            if (
                existing is not None
                and not existing.agent_runtime.closed
                and existing.state not in (AgentState.RETIRED, AgentState.FAILED)
                and not await self._retire_slot_agent_if_over_quota(slot)
            ):
                return existing
            if existing is not None and (
                existing.agent_runtime.closed
                or existing.state in (AgentState.RETIRED, AgentState.FAILED)
            ):
                slot.agent = None
            initial_state = (
                AgentState.WAITING
                if slot.is_waiting_externally
                else (AgentState.SLEEPING if park_idle else None)
            )
            pref_settings, pref_profile = self.resolve_slot_preferred_settings(slot)
            locked_family = self.locked_slot_model_family(slot)
            is_overflow = slot.slot_index >= wf.authorized_explorer_slots()
            if is_overflow and slot.active_item_id is not None:
                driver.wake_all(reconsider_parked=False)
            created = await wf.agent_scheduler.create_agent(
                agent_class=ExplorerAgent,
                workgroup=group,
                workflow=wf,
                workspace_id=workspace_id,
                is_entry_agent=False,
                initial_state=initial_state,
                saved_agent_name=driver.resolve_slot_seat_name(
                    slot.slot_index,
                    slot.saved_agent_name,
                ),
                preferred_settings=pref_settings,
                preferred_profile=pref_profile,
                required_family=locked_family,
            )
            slot.agent = created
            slot.saved_agent_name = created.agent_name
            created.bound_slot = slot
            if slot.active_item_id is not None:
                with suppress(FileNotFoundError):
                    bound_item = wf.exploration_pool.get(slot.active_item_id)
                    if (
                        bound_item.status in ACTIVE_EXPLORATION_STATUSES
                        and bound_item.explorer_name != created.agent_name
                    ):
                        active_model = (
                            created.agent_runtime.model_selection()[0]
                            or created.agent_runtime.agent_config.model
                            or bound_item.explorer_model
                        )
                        wf.exploration_pool.update(
                            slot.active_item_id,
                            explorer_name=created.agent_name,
                            explorer_model=active_model,
                        )
                        wf.request_report_refresh()
            await wf.apply_explorer_probe_environment(created)
            wf.save_checkpoint()
            wf.publish_agent_states()
            if slot.slot_index >= wf.authorized_explorer_slots():
                driver.wake_all(reconsider_parked=False)
            return created

    async def release_sleeping_slot_agent_if_needed(
        self,
        slot: ExplorerSlot,
        *,
        is_unbound_overflow: bool,
        is_yielding_to_bound_overflow: bool,
    ) -> None:
        """Release a sleeping slot's live agent under its per-slot lock when excess, yielding, or over-quota."""
        wf = self._driver.workflow
        if slot.agent is None or not (
            is_unbound_overflow
            or is_yielding_to_bound_overflow
            or wf.agent_scheduler.is_agent_over_quota(slot.agent)
        ):
            return
        async with self.slot_lock(slot.slot_index):
            if is_unbound_overflow and slot.agent is not None:
                await self._discard_idle_slot_agent(slot, clear_saved_name=True)
            elif (
                is_yielding_to_bound_overflow
                and slot.agent is not None
                and self.should_yield_seat_to_bound_overflow(slot)
            ):
                await self._yield_idle_slot_agent_preserving_identity(slot)
            else:
                await self._retire_slot_agent_if_over_quota(slot)

    async def release_awaiting_slot_agent_if_needed(
        self,
        slot: ExplorerSlot,
        *,
        family_removed: bool,
    ) -> None:
        """Release an `AWAIT_EXPERIMENT` slot's live agent under its per-slot lock when needed."""
        wf = self._driver.workflow
        if slot.agent is None or not (
            family_removed
            or self.should_yield_seat_to_bound_overflow(slot)
            or wf.agent_scheduler.is_agent_model_removed_or_exhausted(slot.agent)
        ):
            return
        async with self.slot_lock(slot.slot_index):
            if slot.agent is not None and family_removed:
                await self._discard_idle_slot_agent(slot, clear_saved_name=False)
            elif slot.agent is not None and self.should_yield_seat_to_bound_overflow(slot):
                await self._yield_idle_slot_agent_preserving_identity(slot)
            elif slot.agent is not None:
                await self._retire_slot_agent_if_over_quota(slot)

    async def rotate_over_quota_idle_agents(self) -> None:
        """Retire all idle over-quota `Explorer` agents first, then spawn eligible replacements.

        Two-pass ordering retires non-eligible excess slots before eligible slots (highest index
        first) so downward quota cuts drop occupancy without needlessly cycling kept low-index
        slots or blocking behind `create_agent()` before peer excess slots release capacity.
        """
        driver = self._driver
        wf = driver.workflow
        desired = driver.desired_active_slots()
        workspace_id = wf.active_pool_workspace_id
        slots_to_replace: list[ExplorerSlot] = []
        retired_any = False

        def is_eligible(slot: ExplorerSlot) -> bool:
            return (
                slot.active_item_id is not None
                or slot.slot_index < desired
                or driver.primary_study_owner_slot == slot.slot_index
                or driver.baseline_claim_owner_slot == slot.slot_index
            )

        # Pass 1: retire excess slots first, then highest-index eligible over-quota slots.
        ordered_slots = sorted(
            tuple(driver.slots),
            key=lambda s: (is_eligible(s), -s.slot_index),
        )
        for slot in ordered_slots:
            agent = slot.agent
            if (
                agent is None
                or agent.agent_runtime.closed
                or agent.state in (AgentState.RETIRED, AgentState.FAILED)
            ):
                if agent is not None and agent.agent_runtime.closed:
                    slot.agent = None
                continue
            if not wf.agent_scheduler.is_agent_over_quota(agent):
                continue
            if (
                slot.active_item_id is not None
                and not wf.agent_scheduler.is_agent_model_removed_or_exhausted(agent)
            ):
                continue
            if agent.foreground_turn_lock.locked() or agent.agent_runtime.turn_active:
                continue
            async with self.slot_lock(slot.slot_index):
                if await self._retire_slot_agent_if_over_quota(slot):
                    retired_any = True
                    if workspace_id is not None and is_eligible(slot):
                        slots_to_replace.append(slot)
        if retired_any:
            driver.trim_idle_slots(wf.authorized_explorer_slots())
            wf.save_checkpoint()
            wf.publish_agent_states()
            driver.wake_all(reconsider_parked=False)

        # Pass 2: spawn replacements only for regular eligible slots once over-quota agents are
        # freed; bound overflow slots (`slot_index >= authorized`) acquire a seat in `run_slot_loop`.
        if workspace_id is not None:
            authorized = wf.authorized_explorer_slots()
            for slot in sorted(slots_to_replace, key=lambda s: s.slot_index):
                if slot.slot_index >= authorized or self.should_yield_seat_to_bound_overflow(slot):
                    continue
                locked_family = self.locked_slot_model_family(slot)
                if locked_family is not None and not (
                    wf.agent_scheduler.has_configured_role_family(ExplorerAgent, locked_family)
                ):
                    continue
                if not wf.agent_scheduler.has_healthy_quota(
                    (ExplorerAgent,),
                    required_family=locked_family,
                ):
                    continue
                try:
                    await self.ensure_slot_agent(slot, workspace_id, park_idle=True)
                except AgentQuotaExhaustedError as quota_err:
                    logger.warning(
                        "Deferred idle Explorer replacement on slot #{} until quota recovers: {}",
                        slot.slot_index,
                        quota_err,
                    )

    async def rotate_slot_agent_if_needed(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
    ) -> bool:
        """Recycle `agent` onto `explorer-N-2` when the post-compaction watermark is due."""
        reason = check_boundary_rotation_due(agent)
        if reason is None:
            return False
        wf = self._driver.workflow
        async with self.slot_lock(slot.slot_index):
            if slot.agent is not agent or agent.state in (AgentState.RETIRED, AgentState.FAILED):
                return False
            cfg = agent.agent_runtime.agent_config
            prior_slot = wf.agent_scheduler.active_agents.get(agent)
            slot.preferred_settings = (
                prior_slot[1]
                if prior_slot is not None
                else (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
            )
            slot.preferred_profile = (agent.specialty, cfg.skills, cfg.knowledge)
            pending_acct_switch = agent.needs_boundary_seat_account_switch()
            successor_name = await retire_agent_onto_successor_seat(agent, reason=reason)
            slot.agent = None
            slot.saved_agent_name = successor_name
            if pending_acct_switch:
                from forersi.agent_runtimes.account_profiles import bind_member_session_oauth_lease

                await asyncio.to_thread(
                    bind_member_session_oauth_lease,
                    cfg.harness,
                    wf.session_directory,
                    EXPLORERS_WORKGROUP_NAME,
                    successor_name,
                    default_model=cfg.model,
                    allow_idle_ignition=True,
                )
            wf.save_checkpoint()
            wf.publish_agent_states()
            return True

    async def handle_quota_failover(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        error: AgentQuotaExhaustedError,
    ) -> None:
        """Report quota depletion on `agent`; fail over onto backup quota or pause `agent` in place."""
        driver = self._driver
        wf = driver.workflow
        prior_full_name = agent.get_full_name()
        workgroup = agent.workgroup

        def preserve_slot_on_pause() -> None:
            if driver.primary_study_owner_slot == slot.slot_index:
                driver.primary_study_owner_slot = None
            if driver.baseline_claim_owner_slot == slot.slot_index:
                driver.baseline_claim_owner_slot = None

        prior_short = agent.agent_name
        successor_short = ""
        failover_briefing: Turn1Briefing | None = None
        had_saved_history = False

        async def assign_slot_successor_before_replace() -> None:
            nonlocal successor_short, failover_briefing, had_saved_history
            slot.agent = None
            had_saved_history, successor_short = await prepare_quota_failover_successor(
                wf,
                agent,
                force_history=(slot.active_item_id is not None),
            )
            slot.saved_agent_name = successor_short
            if slot.active_item_id is not None:
                failover_briefing = await asyncio.to_thread(
                    build_quota_failover_briefing,
                    wf,
                    slot,
                    prior_member=prior_full_name,
                )
            elif had_saved_history:
                failover_briefing = await asyncio.to_thread(
                    build_default_boundary_briefing,
                    agent,
                    kind="boundary",
                )

        locked_family = self.locked_slot_model_family(slot)
        live_to_discard = agent if prior_short in workgroup.agents else None
        replaced = await resolve_workflow_quota_exhaustion(
            wf,
            live_to_discard,
            error,
            required_roles=(ExplorerAgent,),
            required_family=locked_family,
            on_pause=preserve_slot_on_pause,
            before_replace=assign_slot_successor_before_replace,
        )
        if not replaced:
            if locked_family is not None and self.session_has_other_live_progress(slot):
                await agent.set_state(AgentState.QUOTA_EXHAUSTED)
                wf.publish_agent_states()
                return
            raise error
        if had_saved_history:
            await finalize_quota_failover_handoff(
                wf,
                agent,
                prior_short=prior_short,
                prior_full=prior_full_name,
                successor_short=successor_short,
                error=error,
                briefing=failover_briefing,
            )

    async def settle_removed_family_slot(
        self,
        slot: ExplorerSlot,
        *,
        locked_family: str,
    ) -> None:
        """Deterministically retire an unsettled node whose locked model family was removed.

        Preserves the node's original `explorer_name`, `explorer_model`, `workspace.patch`, and any
        completed `measurements` / `artifacts/` without launching a cross-family LLM turn, then
        resets `slot` back to a clean unbound origin so currently configured families can start
        fresh nodes legally.
        """
        driver = self._driver
        wf = driver.workflow
        eid = slot.active_item_id
        if eid is None:
            return

        prior_model_label: str | None = None
        async with self.slot_lock(slot.slot_index):
            prior_agent = slot.agent
            prior_short_name = (
                prior_agent.agent_name if prior_agent is not None else slot.saved_agent_name
            )
            retiring_slot = slot.slot_index >= wf.authorized_explorer_slots()
            remaining_harnesses = active_role_harnesses(wf, ExplorerAgent)
            if prior_agent is not None:
                prior_model_label = (
                    prior_agent.agent_runtime.model_selection()[0]
                    or prior_agent.agent_runtime.agent_config.model
                )
                prior_full = prior_agent.get_full_name()
                prior_harness = normalize_budget_harness_key(
                    prior_agent.agent_runtime.harness_name
                )
                await prior_agent.workgroup.discard_member(
                    prior_agent,
                    forget_saved_name=True,
                    release_oauth_lease=(
                        retiring_slot or prior_harness not in remaining_harnesses
                    ),
                )
                clear_pending_turn1_briefing(
                    wf.workflow_runtime_directory,
                    prior_full,
                )
                slot.agent = None
                had_unspawned_history = False
            elif prior_short_name:
                had_unspawned_history = await archive_unspawned_member_retirement_async(
                    wf,
                    EXPLORERS_WORKGROUP_NAME,
                    prior_short_name,
                    release_oauth_lease=True,
                    preserve_harnesses=() if retiring_slot else remaining_harnesses,
                )
            else:
                had_unspawned_history = False
            if prior_short_name:
                clear_pending_turn1_briefing(
                    wf.workflow_runtime_directory,
                    f"{EXPLORERS_WORKGROUP_NAME}/{prior_short_name}",
                )
            slot.preferred_settings = None
            slot.preferred_profile = None
            if slot.slot_index >= wf.authorized_explorer_slots():
                slot.saved_agent_name = None
            elif prior_short_name and (prior_agent is not None or had_unspawned_history):
                group = wf.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
                slot.saved_agent_name = group.allocate_successor_member_name(prior_short_name)
            else:
                slot.saved_agent_name = prior_short_name

        item: ExplorationItem | None = None
        with suppress(FileNotFoundError):
            item = wf.exploration_pool.get(eid)

        if item is not None:
            if eid == BASELINE_ID:
                if item.status != "mature":
                    has_valid_base_metrics = any(
                        m.status == "valid" and m.value is not None for m in item.measurements
                    )
                    has_no_eval_spec = (
                        not (item.experiment_spec or "").strip() and not item.target_metrics
                    )
                    unmodified_base = await asyncio.to_thread(
                        wf.is_baseline_workspace_unmodified,
                        item,
                    )
                    if unmodified_base and (has_valid_base_metrics or has_no_eval_spec):
                        next_step = await driver.fast_promote_unmodified_baseline(
                            slot,
                            item,
                            analysis_summary=(
                                f"Unmodified baseline `#0` settled deterministically by host after "
                                f"model family `{locked_family}` was removed from Explorer allocations."
                            ),
                        )
                        slot.state = next_step
                        wf.save_checkpoint()
                        wf.publish_agent_states()
                        return
                    wf.exploration_pool.remove_unsettled_baseline()
                    if driver.baseline_claim_owner_slot == slot.slot_index:
                        driver.baseline_claim_owner_slot = None
            elif item.status not in ("mature", "retired"):
                recorded_model = item.explorer_model or prior_model_label or locked_family
                preserved_parts: list[str] = ["workspace.patch (if modified)"]
                if item.measurements:
                    preserved_parts.append(f"{len(item.measurements)} recorded measurement(s)")
                artifacts_dir = (
                    wf.exploration_pool.item_directory(eid, item.name) / ARTIFACTS_DIR_NAME
                )
                if artifacts_dir.is_dir():
                    with suppress(OSError):
                        if any(artifacts_dir.iterdir()):
                            preserved_parts.append("raw artifacts/")
                stop_reason = (
                    f"Retired deterministically without cross-family continuation after original "
                    f"model family `{locked_family}` (`{recorded_model}`) was removed from "
                    f"configured Explorer allocations ({', '.join(preserved_parts)} preserved on "
                    "disk for reuse by subsequent branches)."
                )
                pending = slot.pending_conclusion
                await driver.settle_retired_candidate(
                    slot,
                    item,
                    reason=stop_reason,
                    reusable_contributions=(
                        pending.reusable_contributions if pending is not None else None
                    ),
                    analysis_summary=(pending.analysis_summary if pending is not None else None),
                )

        slot.active_item_id = None
        slot.continuation_parent_id = None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        slot.kick_reset_target = None
        slot.kick_preserve_node = False
        slot.mark_prenode_settled(wf.task.elapsed_seconds)
        slot.state = driver.default_reset_origin()
        wf.save_checkpoint()
        wf.publish_agent_states()
        wf.request_report_refresh()
        driver.wake_all()

    async def isolate_slot_turn_fault(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        error: AgentTurnError,
        *,
        fault_guard: MemberTurnFaultGuard | None = None,
    ) -> None:
        """Heal or rotate an `Explorer` conversation window while preserving unfalsified candidates.

        Bound candidates never auto-retire or lose their CoW workspace on window turn faults:
          - streak 1: heal in place via `isolate_local_worker_fault`
          - streak 2 (`#1+`): rotate onto a clean successor seat with preserved in-flight briefing
          - streak >= 3 (or `#0` streak 2): flush heritage, save checkpoint, and pause cleanly
        """
        driver = self._driver
        wf = driver.workflow
        active_eid = slot.active_item_id
        fault_key = f"{slot.state}:{active_eid or 'unbound'}"
        streak = fault_guard.record_local_fault(fault_key) if fault_guard is not None else 1

        if active_eid:
            if streak == 1:
                await isolate_local_worker_fault(agent, reason=f"{slot.state}: {error}")
                wf.request_watchdog_review(
                    f"explorer_window_turn_fault_healed(node=#{active_eid},step={slot.state},streak=1)",
                    urgent=False,
                )
                wf.save_checkpoint()
                return
            if streak == 2 and active_eid != BASELINE_ID:
                prior_full = agent.get_full_name()
                in_flight_briefing = await asyncio.to_thread(
                    build_quota_failover_briefing,
                    wf,
                    slot,
                    prior_member=prior_full,
                )
                async with self.slot_lock(slot.slot_index):
                    if slot.agent is not agent or agent.state in (
                        AgentState.RETIRED,
                        AgentState.FAILED,
                    ):
                        return
                    successor_name = await retire_agent_onto_successor_seat(
                        agent,
                        reason=f"Conversation turn fault in {slot.state}: {error}",
                        briefing=in_flight_briefing,
                        planned=False,
                    )
                    slot.agent = None
                    slot.saved_agent_name = successor_name
                    wf.request_watchdog_review(
                        f"explorer_window_turn_fault_rotated(node=#{active_eid},step={slot.state},successor={successor_name})",
                        urgent=True,
                    )
                    wf.save_checkpoint()
                    wf.publish_agent_states()
                return

            # Stage: Repeated window turn faults on a bound candidate never retire unfalsified work
            # or reclaim its CoW workspace. Flush live heritage, save checkpoint, and enter
            # resumable pause symmetrically with blind-check fault isolation.
            await isolate_local_worker_fault(agent, reason=f"{slot.state}: {error}")
            if fault_guard is not None:
                fault_guard.reset()
            wf.request_watchdog_review(
                f"explorer_window_turn_fault_paused(node=#{active_eid},step={slot.state},streak={streak})",
                urgent=True,
            )
            wf.save_checkpoint()
            raise error

        await isolate_local_worker_fault(agent, reason=f"{slot.state}: {error}")
        if streak == 1:
            wf.save_checkpoint()
            return
        if fault_guard is not None:
            fault_guard.reset()
        if slot.state == ExplorerStep.STUDY_PRIMARY and driver.is_foundation_ready():
            if driver.primary_study_owner_slot == slot.slot_index:
                driver.primary_study_owner_slot = None
            wf.checkpoint.impasse_restudy_pending = False
            slot.study_mode = None
            slot.state = ExplorerStep.SELECT_DIRECTION
            wf.save_checkpoint()
            driver.wake_all()
            return
        if (
            slot.state == ExplorerStep.SELECT_DIRECTION
            and active_eid is None
            and self.session_has_other_live_progress(slot)
        ):
            driver.return_direction(slot)
            slot.no_viable_direction_parked = True
            slot.mark_prenode_settled(wf.task.elapsed_seconds)
            wf.request_watchdog_review(
                f"explorer_slot_parked_on_fault(slot={slot.slot_index})",
                urgent=True,
            )
            wf.save_checkpoint()
            return
        if driver.primary_study_owner_slot == slot.slot_index:
            driver.primary_study_owner_slot = None
        if driver.baseline_claim_owner_slot == slot.slot_index:
            driver.baseline_claim_owner_slot = None
        wf.save_checkpoint()
        raise error

    # ------------------------------------------------------------------
    # Internal per-slot lock-held retirement and yielding primitives
    # ------------------------------------------------------------------

    async def _discard_idle_slot_agent(
        self,
        slot: ExplorerSlot,
        *,
        clear_saved_name: bool,
    ) -> bool:
        """Close an idle `slot.agent` and clear stale preferences, waking waiting peers."""
        agent = slot.agent
        if (
            agent is None
            or agent.foreground_turn_lock.locked()
            or agent.agent_runtime.turn_active
            or agent.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            return False
        wf = self._driver.workflow
        await agent.workgroup.discard_member(
            agent,
            forget_saved_name=clear_saved_name,
            record_retired=clear_saved_name,
        )
        slot.agent = None
        slot.preferred_settings = None
        slot.preferred_profile = None
        if clear_saved_name:
            slot.saved_agent_name = None
        wf.save_checkpoint()
        wf.publish_agent_states()
        await sync_workflow_sidebar_panes(wf)
        self._driver.wake_all(reconsider_parked=False)
        return True

    async def _yield_idle_slot_agent_preserving_identity(self, slot: ExplorerSlot) -> bool:
        """Close `slot.agent` to free a scheduler seat for a draining overflow node without bumping `-2`."""
        agent = slot.agent
        if (
            agent is None
            or agent.foreground_turn_lock.locked()
            or agent.agent_runtime.turn_active
            or agent.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            return False
        wf = self._driver.workflow
        cfg = agent.agent_runtime.agent_config
        prior_slot = wf.agent_scheduler.active_agents.get(agent)
        slot.preferred_settings = (
            prior_slot[1]
            if prior_slot is not None
            else (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
        )
        slot.preferred_profile = (agent.specialty, cfg.skills, cfg.knowledge)
        preserved_name = agent.agent_name
        await agent.workgroup.discard_member(
            agent,
            forget_saved_name=False,
            record_retired=False,
        )
        slot.agent = None
        slot.saved_agent_name = preserved_name
        wf.save_checkpoint()
        wf.publish_agent_states()
        await sync_workflow_sidebar_panes(wf)
        self._driver.wake_all(reconsider_parked=False)
        return True

    async def _retire_slot_agent_if_over_quota(self, slot: ExplorerSlot) -> bool:
        """Retire idle over-quota `slot.agent` under `self.slot_lock(slot.slot_index)` onto its successor."""
        agent = slot.agent
        if agent is None or not agent.can_retire_if_over_quota():
            return False
        driver = self._driver
        wf = driver.workflow
        # Graceful draining: never retire a bound in-flight Explorer on a healthy same-model shrink;
        # let the node finish with intact KV context, retiring only on model removal or exhaustion.
        if (
            slot.active_item_id is not None
            and not wf.agent_scheduler.is_agent_model_removed_or_exhausted(agent)
        ):
            return False
        locked_family = self.locked_slot_model_family(slot)
        family_still_configured = locked_family is None or (
            wf.agent_scheduler.has_configured_role_family(ExplorerAgent, locked_family)
        )
        if (
            locked_family is not None
            and family_still_configured
            and not wf.agent_scheduler.has_healthy_role_quota(
                ExplorerAgent,
                required_family=locked_family,
            )
        ):
            return False
        prior_full_name = agent.get_full_name()
        keep_seat = (
            slot.slot_index < wf.authorized_explorer_slots()
            or (slot.active_item_id is not None and family_still_configured)
            or driver.primary_study_owner_slot == slot.slot_index
            or driver.baseline_claim_owner_slot == slot.slot_index
        )
        if keep_seat:
            if slot.active_item_id is not None and family_still_configured:
                failover_briefing = await asyncio.to_thread(
                    build_quota_failover_briefing,
                    wf,
                    slot,
                    prior_member=prior_full_name,
                )
            else:
                failover_briefing = await asyncio.to_thread(
                    build_default_boundary_briefing,
                    agent,
                    kind="boundary",
                )
            prior_harness = normalize_budget_harness_key(agent.agent_runtime.harness_name)
            successor_name = await retire_agent_onto_successor_seat(
                agent,
                reason=f"Live backend/model switch from {prior_full_name}",
                briefing=failover_briefing,
                planned=False,
                release_oauth_lease=(
                    prior_harness not in active_role_harnesses(wf, ExplorerAgent)
                ),
            )
            slot.saved_agent_name = successor_name
        else:
            if not await agent.retire_if_over_quota():
                return False
            slot.saved_agent_name = None
        slot.agent = None
        slot.preferred_settings = None
        slot.preferred_profile = None
        wf.save_checkpoint()
        return True
