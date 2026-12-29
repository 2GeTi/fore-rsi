# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Table-driven `EXPLORER_STATE_GRAPH` slot executor, foundation bring-up, and CoW scratch control.

`ExplorerPoolDriver` is the single owner of `ExplorerSlot` state transitions, dual-track cold-start
single-writer claims (`primary_study_owner_slot` and `baseline_claim_owner_slot`), unbound `#0`
auto-settlement watching, `SELECT_DIRECTION` stagger gating, impasse restudy routing, and CoW
scratch workspaces. Orthogonal subsystems live in sibling package modules imported relatively so
Layer-2 `.workflow-switch` dynamic clones stay self-contained:
  - `.explorer_briefings`: read-only step prompt assembly, anti-poisoning anchor selection, briefings
  - `.explorer_seats`: per-slot lifecycle locks, family locks, over-quota rotation, fault isolation
  - `.explorer_blind_check`: independent `BLIND_CHECK` sign-off, Option-A patch archive & respawn
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    compute_settled_since_primary_advance,
    count_trailing_closed_door_candidates,
    is_unprobed_draft_retirement,
    is_zero_hardware_local_retirement,
    measure_self_retire_escalation,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    read_no_external_benchmarks_confirmed,
    read_reference_landmarks,
)
from forersi.workflow_runtimes.handoffs.briefing import archive_unspawned_member_retirement
from forersi.workflow_runtimes.handoffs.history import refresh_seat_live_heritage
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentStepSubmissionError,
    AgentTransientTurnError,
    AgentTurnError,
    MemberTurnFaultGuard,
    is_closed_runtime_turn_race,
    is_conversation_local_turn_fault,
)
from forersi.workflow_runtimes.monitoring.session_monitor import (
    count_settled_candidates_behind_external_reference,
    read_active_explorer_slot_count,
)
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.workspaces.provisioning import (
    compute_workspace_fingerprint,
    remove_provisioned_workspace,
)
from forersi.workflow_runtimes.workspaces.reclamation import (
    archive_pool_item_workspace,
    provision_workspace_from_parent,
    register_active_switch_temp_path,
    unregister_active_switch_temp_path,
)

from .checkpoint import (
    EXPLORERS_WORKGROUP_NAME,
    ExplorerSlotCheckpoint,
    PendingConclusionCheckpoint,
)
from .explorer_agent import ExplorerAgent
from .explorer_blind_check import ExplorerBlindCheckRunner, extract_checker_followup_notes
from .explorer_briefings import build_slot_step_prompt, select_starting_anchor_entries
from .explorer_seats import ExplorerSeatManager
from .reference_adoption import is_uncalibrated_shell_target_profile
from .state_machine import (
    EXPLORER_STATE_GRAPH,
    ExplorerSlot,
    ExplorerStep,
    PendingConclusionSubmission,
    compute_desired_active_explorers,
)

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ExplorerPoolDriver",
]

_SELECT_DIRECTION_STAGGER_SECONDS = 20.0
_FOUNDATION_STUDY_MODES: frozenset[str] = frozenset(
    {
        "cold_start",
        "calibrate_baseline",
        "refresh_reference_ceiling",
    }
)


class ExplorerPoolDriver:
    """Single owner of `ExplorerSlot` instances, dynamic slot scaling, and `EXPLORER_STATE_GRAPH` turns."""

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self.workflow = workflow
        self.slots: list[ExplorerSlot] = []
        self._slot_wake = asyncio.Event()
        self.primary_study_owner_slot: int | None = None
        self.baseline_claim_owner_slot: int | None = None
        self.last_all_parked_restudy_pool_count: int = -1
        self.has_published_blocker: bool = False
        self._slot_tasks: dict[int, asyncio.Task[None]] = {}
        self._unbound_baseline_task: asyncio.Task[None] | None = None
        self._select_direction_active_slot: int | None = None
        self._select_direction_released = asyncio.Event()
        self._seats = ExplorerSeatManager(self)
        self._blind_check = ExplorerBlindCheckRunner(self, self._seats)

    # ------------------------------------------------------------------
    # Core slot execution loop
    # ------------------------------------------------------------------

    async def run_slot_loop(self, slot: ExplorerSlot, workspace_id: str) -> None:
        """Drive `slot` across `EXPLORER_STATE_GRAPH` with elastic zero-token sleep and clean kick resets.

        Called by `TaskDefaultWorkflow.run_workflow` as one background coroutine per `ExplorerSlot`.
        Persists `checkpoint.json` on every validated `EXPLORER_STATE_GRAPH` step transition, retires
        poisoned in-flight nodes on `AgentKickedTurnError`, and fails over onto backup quota on
        `AgentQuotaExhaustedError`.

        Slot step loop:
            wake = self._slot_wake  # captured before any await to prevent lost wakeups
            claim_foundation_state_if_needed() + desired_active_slots()
                +-- [removed model family on non-AWAIT_EXPERIMENT node] --> settle_removed_family_slot()
                +-- [above desired cap / awaiting single-writer / yielding / parked] --> 0-token wait
                +-- [AWAIT_EXPERIMENT] --> wait_until_measured() --> CONCLUDE | IMPLEMENT | SELECT
                +-- [BLIND_CHECK] --> ExplorerBlindCheckRunner.execute_step()
                +-> stagger gate (SELECT_DIRECTION) --> build_slot_step_prompt()
                    --> agent.request_submission() --> validate_transition()
                    +-- [unmodified #0 queued] --> unbind #0 -> ensure_unbound_baseline_watcher()
        """
        fault_guard = MemberTurnFaultGuard()

        while not self.workflow.should_stop_execution():
            if slot not in self.slots:
                return
            # Capture the wake event before any await (including sidebar pane sync on sleep).
            wake = self._slot_wake
            if slot.active_item_id is None and slot.state.requires_active_item:
                self.heal_orphan_bound_slot(slot)
                continue
            locked_family = self._seats.locked_slot_model_family(slot)
            if (
                slot.active_item_id is not None
                and slot.state != ExplorerStep.AWAIT_EXPERIMENT
                and locked_family is not None
                and not self.workflow.agent_scheduler.has_configured_role_family(
                    ExplorerAgent,
                    locked_family,
                )
            ):
                await self._seats.settle_removed_family_slot(
                    slot,
                    locked_family=locked_family,
                )
                continue

            can_proceed = self.claim_foundation_state_if_needed(slot)
            desired = self.desired_active_slots()
            has_available_direction = bool(slot.suggested_direction) or bool(
                self.workflow.checkpoint.requested_directions
            )
            has_unread_mail = bool(
                slot.agent is not None and slot.agent.inbox
            ) or self._slot_has_saved_inbox(slot)
            if slot.no_viable_direction_parked and has_unread_mail:
                slot.no_viable_direction_parked = False
            parked = (
                slot.no_viable_direction_parked
                and slot.state == ExplorerStep.SELECT_DIRECTION
                and slot.active_item_id is None
                and not has_available_direction
            )
            if (
                parked
                and can_proceed
                and slot.slot_index < desired
                and not self.has_published_blocker
                and self.is_all_parked_deadlock()
            ):
                resolved_step = self.resolve_all_parked_impasse(
                    slot,
                    reason="all active Explorer slots parked with empty experiment queue",
                )
                if resolved_step == ExplorerStep.STUDY_PRIMARY:
                    parked = False
                    slot.state = ExplorerStep.STUDY_PRIMARY
                    self.workflow.save_checkpoint()

            family_quota_blocked = (
                slot.active_item_id is not None
                and slot.state != ExplorerStep.AWAIT_EXPERIMENT
                and locked_family is not None
                and not self.workflow.agent_scheduler.has_healthy_role_quota(
                    ExplorerAgent,
                    required_family=locked_family,
                )
            )
            if family_quota_blocked and not self._seats.session_has_other_live_progress(slot):
                reason = self.workflow.agent_scheduler.describe_role_exhaustion(
                    ExplorerAgent,
                    required_family=locked_family,
                )
                raise AgentQuotaExhaustedError(
                    f"Explorer slot #{slot.slot_index} bound to #{slot.active_item_id} has no "
                    f"healthy quota in locked model family {locked_family!r}: {reason}"
                )
            is_yielding_to_bound_overflow = (
                slot.active_item_id is None
                and self._seats.should_yield_seat_to_bound_overflow(slot)
            )
            should_sleep = (
                not can_proceed
                or family_quota_blocked
                or is_yielding_to_bound_overflow
                or (self.workflow.has_pending_closeout_request() and slot.active_item_id is None)
                or (
                    slot.active_item_id is None
                    and slot.slot_index >= desired
                    and not (
                        has_unread_mail
                        and slot.slot_index < self.workflow.authorized_explorer_slots()
                    )
                    and self.primary_study_owner_slot != slot.slot_index
                    and self.baseline_claim_owner_slot != slot.slot_index
                )
                or parked
            )
            if should_sleep:
                await self.release_slot_scratch_workspace(slot)
                if slot.active_item_id is None and self.return_direction(slot):
                    self.workflow.save_checkpoint()
                    self.wake_all(reconsider_parked=False)
                is_unbound_overflow_slot = (
                    slot.active_item_id is None
                    and slot.slot_index >= self.workflow.authorized_explorer_slots()
                    and self.primary_study_owner_slot != slot.slot_index
                    and self.baseline_claim_owner_slot != slot.slot_index
                )
                await self._seats.release_sleeping_slot_agent_if_needed(
                    slot,
                    is_unbound_overflow=is_unbound_overflow_slot,
                    is_yielding_to_bound_overflow=is_yielding_to_bound_overflow,
                )
                if (
                    is_unbound_overflow_slot
                    and slot.agent is None
                    and self.slots
                    and self.slots[-1] is slot
                ):
                    self.slots.pop()
                    self._slot_tasks.pop(slot.slot_index, None)
                    self._seats.pop_slot_lock(slot.slot_index)
                    self.trim_idle_slots(self.workflow.authorized_explorer_slots())
                    self.workflow.save_checkpoint()
                    self.workflow.publish_agent_states()
                    await sync_workflow_sidebar_panes(self.workflow)
                    return
                self.workflow.publish_agent_states()
                if slot.agent is None:
                    await sync_workflow_sidebar_panes(self.workflow)
                await self.workflow.wait_for_first_signal(
                    wake.wait(),
                    self.workflow.stop_requested.wait(),
                    self.workflow.task.wait_for_stop(),
                )
                continue

            if slot.state == ExplorerStep.AWAIT_EXPERIMENT:
                if slot.active_item_id is None:
                    self.heal_orphan_bound_slot(slot)
                    continue
                if slot.agent is not None:
                    slot.agent.step_next_state = None
                    family_removed = (
                        locked_family is not None
                        and not self.workflow.agent_scheduler.has_configured_role_family(
                            ExplorerAgent,
                            locked_family,
                        )
                    )
                    await self._seats.release_awaiting_slot_agent_if_needed(
                        slot,
                        family_removed=family_removed,
                    )
                if slot.agent is None and not slot.saved_agent_name:
                    bound_explorer_name: str | None = None
                    if slot.active_item_id:
                        with suppress(FileNotFoundError):
                            bound_explorer_name = self.workflow.exploration_pool.get(
                                slot.active_item_id
                            ).explorer_name
                    slot.saved_agent_name = self.resolve_slot_seat_name(
                        slot.slot_index,
                        bound_explorer_name,
                    )
                self.workflow.publish_agent_states()
                if slot.agent is None:
                    await sync_workflow_sidebar_panes(self.workflow)
                if slot.state != ExplorerStep.AWAIT_EXPERIMENT or slot.active_item_id is None:
                    if slot.active_item_id is None and slot.state.requires_active_item:
                        self.heal_orphan_bound_slot(slot)
                    continue
                watched_item_id = slot.active_item_id
                await self.workflow.experiments.wait_until_measured(watched_item_id)
                if self.workflow.should_stop_execution():
                    return
                if (
                    slot.state != ExplorerStep.AWAIT_EXPERIMENT
                    or slot.active_item_id != watched_item_id
                ):
                    if slot.agent is not None:
                        await self._seats.rotate_slot_agent_if_needed(slot, slot.agent)
                    continue
                item = self.workflow.exploration_pool.get(watched_item_id)
                if item.status == "retired":
                    slot.active_item_id = None
                    slot.kick_preserve_node = False
                    next_step = self._resolve_unbound_kick_target(
                        slot,
                        slot.kick_reset_target,
                        claim_study_owner=True,
                    )
                    slot.kick_reset_target = None
                elif item.status == "exploring" and not item.experiment_result:
                    slot.kick_reset_target = None
                    slot.kick_preserve_node = False
                    slot.feedback = item.experiment_summary
                    next_step = ExplorerStep.IMPLEMENT_AND_PROBE
                else:
                    slot.kick_reset_target = None
                    slot.kick_preserve_node = False
                    next_step = ExplorerStep.CONCLUDE_EXPLORATION
                EXPLORER_STATE_GRAPH.validate_transition(
                    slot.state,
                    next_step,
                    is_kick_reset=(
                        next_step in EXPLORER_STATE_GRAPH.reset_origins and item.status == "retired"
                    ),
                )
                slot.state = next_step
                self.workflow.save_checkpoint()
                if slot.agent is not None:
                    await self._seats.rotate_slot_agent_if_needed(slot, slot.agent)
                continue

            # Claim a queued direction atomically before `ensure_slot_agent` yields so a single
            # requested direction activates only one parked slot rather than a thundering herd.
            if (
                slot.state == ExplorerStep.SELECT_DIRECTION
                and slot.active_item_id is None
                and slot.suggested_direction is None
                and self.workflow.checkpoint.requested_directions
            ):
                slot.suggested_direction = self.workflow.checkpoint.requested_directions.pop(0)
                slot.no_viable_direction_parked = False
                self.workflow.save_checkpoint()

            try:
                agent = await self._seats.ensure_slot_agent(slot, workspace_id)
                if (
                    slot.state == ExplorerStep.SELECT_DIRECTION
                    and slot.active_item_id is None
                    and agent.needs_boundary_seat_account_switch()
                ):
                    await agent.apply_pending_seat_account_switch()
            except AgentQuotaExhaustedError as quota_err:
                startup_agent = (
                    quota_err.agent if isinstance(quota_err.agent, ExplorerAgent) else None
                )
                if startup_agent is not None:
                    await self._seats.handle_quota_failover(
                        slot,
                        startup_agent,
                        quota_err,
                    )
                    continue
                locked_family = self._seats.locked_slot_model_family(slot)
                if self.workflow.agent_scheduler.has_healthy_role_quota(
                    ExplorerAgent,
                    required_family=locked_family,
                ):
                    self.workflow.save_checkpoint()
                    self.workflow.publish_agent_states()
                    continue
                if self.primary_study_owner_slot == slot.slot_index:
                    self.primary_study_owner_slot = None
                if self.baseline_claim_owner_slot == slot.slot_index:
                    self.baseline_claim_owner_slot = None
                self.workflow.save_checkpoint()
                self.workflow.publish_agent_states()
                if locked_family is not None and self._seats.session_has_other_live_progress(slot):
                    continue
                raise

            agent.bound_slot = slot
            agent.step_next_state = None
            agent.step_completed_ready = False
            agent._inline_screen_rounds_in_turn = 0
            agent._settled_inline_screen_in_turn = False

            if slot.active_item_id is None and slot.state.requires_active_item:
                self.heal_orphan_bound_slot(slot)
                continue

            if slot.state == ExplorerStep.BLIND_CHECK:
                if (
                    slot.agent is not agent
                    or agent.agent_runtime.closed
                    or agent.state in (AgentState.RETIRED, AgentState.FAILED)
                ):
                    if slot.agent is agent:
                        slot.agent = None
                    continue
                self.workflow.publish_agent_states()
                await self._blind_check.execute_step(slot, agent)
                self.workflow.save_checkpoint()
                self.workflow.publish_agent_states()
                await self._seats.rotate_slot_agent_if_needed(slot, agent)
                continue

            dispatched_state = slot.state
            spec = EXPLORER_STATE_GRAPH.get(dispatched_state)
            if spec.template is None:
                continue
            agent.refresh_system_prompt(exploration_id=slot.active_item_id)
            holding_select_gate = False
            if (
                slot.state == ExplorerStep.SELECT_DIRECTION
                and slot.active_item_id is None
                and not slot.suggested_direction
            ):
                stagger_deadline = time.monotonic() + _SELECT_DIRECTION_STAGGER_SECONDS
                while (
                    self._select_direction_active_slot is not None
                    and self._select_direction_active_slot != slot.slot_index
                    and not self.workflow.should_stop_execution()
                ):
                    remaining_stagger = stagger_deadline - time.monotonic()
                    if remaining_stagger <= 0.0:
                        break
                    gate_event = self._select_direction_released
                    with suppress(TimeoutError):
                        await asyncio.wait_for(
                            self.workflow.wait_for_first_signal(
                                gate_event.wait(),
                                self.workflow.stop_requested.wait(),
                                self.workflow.task.wait_for_stop(),
                            ),
                            timeout=remaining_stagger,
                        )
                if self.workflow.should_stop_execution():
                    return
                if self._select_direction_active_slot is None:
                    self._select_direction_active_slot = slot.slot_index
                    holding_select_gate = True

            # Only a runnable slot reaches this point. Claim the next turn before prompt I/O
            # gives the previous turn's idle callback a chance to tear down its daemon.
            try:
                if (
                    agent.state == AgentState.SLEEPING
                    and not agent.pending_tool_refresh
                    and agent.agent_runtime.can_reuse_headless_turn()
                ):
                    await agent.set_state(AgentState.QUEUED)
                pool_items_all = self.workflow.exploration_pool.list()
                await self._ensure_select_direction_scratch_workspace(slot, pool_items_all)
                if slot.state != dispatched_state or (
                    slot.active_item_id is None and slot.state.requires_active_item
                ):
                    if slot.active_item_id is None and slot.state.requires_active_item:
                        self.heal_orphan_bound_slot(slot)
                    continue
                prompt = await build_slot_step_prompt(
                    self.workflow,
                    slot,
                    agent,
                    template=spec.template,
                    slots=self.slots,
                    primary_study_owner_slot=self.primary_study_owner_slot,
                    pool_items_all=pool_items_all,
                )
                if (
                    slot.agent is not agent
                    or agent.agent_runtime.closed
                    or agent.state in (AgentState.RETIRED, AgentState.FAILED)
                ):
                    if slot.agent is agent:
                        slot.agent = None
                    continue
                if slot.state != dispatched_state or (
                    slot.active_item_id is None and slot.state.requires_active_item
                ):
                    if slot.active_item_id is None and slot.state.requires_active_item:
                        self.heal_orphan_bound_slot(slot)
                    continue

                usage_nodes = (
                    (slot.active_item_id,)
                    if (slot.active_item_id and slot.active_item_id != BASELINE_ID)
                    else ()
                )
                prior_bound = agent.temporary_bound_node_ids
                agent.temporary_bound_node_ids = usage_nodes
                try:
                    submitted = await agent.request_submission(
                        prompt,
                        spec.expected_tool_calls(),
                        retry_prompt=(
                            (
                                lambda bound_ag=agent: (
                                    "Your checkout has unmeasured edits after the latest inline "
                                    "fast-screen (or `implement_and_probe` is not yet settled): "
                                    "evaluate or fix the current checkout via "
                                    "`submit_exploration_update`, promote an unchanged verified "
                                    "winner via `submit_exploration_update(..., "
                                    "evaluation_mode='full')`, revert unmeasured edits, or retire "
                                    "cleanly via `submit_exploration_update(..., "
                                    "has_experiment=False, disproof_summary=...)` without "
                                    "repeating your prose."
                                    if bound_ag._inline_screen_rounds_in_turn > 0
                                    else None
                                )
                            )
                            if slot.state == ExplorerStep.IMPLEMENT_AND_PROBE
                            else None
                        ),
                        is_step_complete=(
                            (
                                lambda bound_ag=agent: (
                                    bound_ag.step_completed_ready
                                    or (
                                        bound_ag.state != AgentState.RUNNING
                                        and bound_ag._settled_inline_screen_in_turn
                                    )
                                )
                            )
                            if slot.state == ExplorerStep.IMPLEMENT_AND_PROBE
                            else None
                        ),
                        post_turn_check=(
                            (
                                lambda bound_slot=slot, bound_ag=agent: (
                                    self._reconcile_post_turn_inline_screen_checkout(
                                        bound_slot,
                                        bound_ag,
                                    )
                                )
                            )
                            if slot.state == ExplorerStep.IMPLEMENT_AND_PROBE
                            else None
                        ),
                    )
                finally:
                    agent.temporary_bound_node_ids = prior_bound
                if not submitted or agent.step_next_state is None:
                    raise AgentStepSubmissionError(
                        f"{agent.get_full_name()} did not call {sorted(spec.exit_tools)} in `{slot.state}`.",
                        agent=agent,
                        step=str(slot.state),
                    )
                fault_guard.reset()
                next_state = agent.step_next_state
                EXPLORER_STATE_GRAPH.validate_transition(
                    slot.state,
                    next_state,
                    trigger=str(slot.state),
                )
                was_select = slot.state == ExplorerStep.SELECT_DIRECTION
                was_study = slot.state == ExplorerStep.STUDY_PRIMARY
                was_adopt_ref = slot.state == ExplorerStep.ADOPT_REFERENCE
                was_prepare_baseline = slot.state in (
                    ExplorerStep.PREPARE_BASELINE,
                    ExplorerStep.ADOPT_REFERENCE,
                )
                slot.state = next_state
                if (
                    was_select
                    and next_state == ExplorerStep.IMPLEMENT_AND_PROBE
                    and slot.active_item_id is not None
                    and slot.active_item_id != BASELINE_ID
                ):
                    self._forward_parent_checker_followups(slot, agent)
                unbound_baseline_now = False
                if (
                    was_prepare_baseline
                    and slot.active_item_id == BASELINE_ID
                    and next_state == ExplorerStep.AWAIT_EXPERIMENT
                    and self.workflow.has_team_experimenter()
                ):
                    with suppress(FileNotFoundError):
                        base_item = self.workflow.exploration_pool.get(BASELINE_ID)
                        can_unbind_baseline = base_item.status in (
                            "queued_for_experiment",
                            "experimenting",
                        ) or (
                            base_item.status == "exploring"
                            and bool(base_item.experiment_result)
                            and any(
                                m.status == "valid" and m.value is not None
                                for m in base_item.measurements
                            )
                            and not any(m.status == "failed" for m in base_item.measurements)
                        )
                        if can_unbind_baseline and await asyncio.to_thread(
                            self.workflow.is_baseline_workspace_unmodified,
                            base_item,
                        ):
                            slot.active_item_id = None
                            slot.pending_conclusion = None
                            slot.prose_fix_used = False
                            slot.feedback = None
                            slot.state = ExplorerStep.SELECT_DIRECTION
                            next_state = ExplorerStep.SELECT_DIRECTION
                            if self.baseline_claim_owner_slot == slot.slot_index:
                                self.baseline_claim_owner_slot = None
                            unbound_baseline_now = True
                if (
                    slot.active_item_id is not None
                    or slot.no_viable_direction_parked
                    or unbound_baseline_now
                    or (was_adopt_ref and self.workflow.has_baseline_item())
                ):
                    slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
                if next_state in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE):
                    self.baseline_claim_owner_slot = slot.slot_index
                if unbound_baseline_now:
                    self.ensure_unbound_baseline_watcher(include_exploring=True)
                    self.wake_all()
                elif (
                    was_study
                    and next_state != ExplorerStep.STUDY_PRIMARY
                    and self.primary_study_owner_slot == slot.slot_index
                ):
                    self.primary_study_owner_slot = None
                    self.wake_all()
                elif next_state in (ExplorerStep.AWAIT_EXPERIMENT, ExplorerStep.BLIND_CHECK):
                    # Passive wait frees elastic capacity before new measurement evidence arrives.
                    self.wake_all(reconsider_parked=False)
                self.workflow.save_checkpoint()
                if agent.post_submission_quota_error is not None:
                    post_quota_err = agent.post_submission_quota_error
                    agent.post_submission_quota_error = None
                    await self._seats.handle_quota_failover(
                        slot,
                        agent,
                        post_quota_err,
                    )
                    continue
                if next_state != ExplorerStep.BLIND_CHECK:
                    await self._seats.rotate_slot_agent_if_needed(slot, agent)
            except AgentKickedTurnError as kick:
                fault_guard.reset()
                await self.release_slot_scratch_workspace(slot)
                self.apply_in_flight_kick_reset(slot, kick)
                slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
                self._sync_foundation_owner_claims(slot, slot.state)
                self.workflow.save_checkpoint()
            except AgentTransientTurnError as transient_err:
                if fault_guard.should_backoff_transient(
                    max_attempts=self.workflow.config.max_attempts
                ):
                    await asyncio.sleep(1.0)
                    continue
                try:
                    await self.workflow.record_member_turn_usage_async(
                        agent,
                        node_ids=agent.active_usage_node_ids() or agent.temporary_bound_node_ids,
                    )
                except (OSError, ValueError) as exc:
                    logger.debug(
                        "Failed to flush member turn usage before transient fault pause for {}: {}",
                        agent.get_full_name(),
                        exc,
                    )
                try:
                    await asyncio.to_thread(refresh_seat_live_heritage, agent)
                except (OSError, ValueError) as exc:
                    logger.debug(
                        "Failed to refresh seat live heritage before transient fault pause for {}: {}",
                        agent.get_full_name(),
                        exc,
                    )
                self.workflow.request_watchdog_review(
                    f"explorer_transient_fault_paused("
                    f"node=#{slot.active_item_id or 'unbound'},step={slot.state})",
                    urgent=True,
                )
                self.workflow.save_checkpoint()
                raise transient_err
            except AgentQuotaExhaustedError as quota_err:
                await self._seats.handle_quota_failover(
                    slot,
                    agent,
                    quota_err,
                )
            except AgentTurnError as turn_err:
                if not is_conversation_local_turn_fault(
                    turn_err,
                    model_verified=agent.ensure_model_verified_from_history(),
                ):
                    raise
                await self._seats.isolate_slot_turn_fault(
                    slot,
                    agent,
                    turn_err,
                    fault_guard=fault_guard,
                )
            except RuntimeError as rt_err:
                if is_closed_runtime_turn_race(
                    rt_err,
                    agent,
                    workflow_stopping=self.workflow.should_stop_execution(),
                ):
                    if slot.agent is agent:
                        slot.agent = None
                    continue
                raise
            finally:
                if holding_select_gate and self._select_direction_active_slot == slot.slot_index:
                    self._select_direction_active_slot = None
                    prior_gate = self._select_direction_released
                    self._select_direction_released = asyncio.Event()
                    prior_gate.set()
                if agent.state == AgentState.QUEUED:
                    await agent.set_state(agent.idle_state)

    # ------------------------------------------------------------------
    # Read-only slot scaling, foundation readiness, and checkpoint queries
    # ------------------------------------------------------------------

    def is_foundation_ready(self) -> bool:
        """Return `True` once `#0`, calibrated `target_profile.md`, and `experiment_runbook.md` are ready."""
        self.workflow.refresh_baseline_profile_calibration()
        has_settled_base = (
            self.workflow.has_baseline_item() and self.workflow.checkpoint.baseline_settled
        )
        has_calibrated_profile = (
            self.workflow.target_profile_path.is_file()
            and self.workflow.checkpoint.target_profile_baseline_calibrated
        )
        runbook_ok = (
            not self.workflow.has_team_experimenter()
            or self.workflow.experiments.runbook_ready
            or self.workflow.runbook_path.is_file()
        )
        return has_settled_base and has_calibrated_profile and runbook_ok

    def is_foundation_study_active(self) -> bool:
        """Return `True` only when `primary_study_owner_slot` is executing a foundation study mode."""
        owner_idx = self.primary_study_owner_slot
        if owner_idx is None:
            return False
        if not self.is_foundation_ready():
            return True
        if 0 <= owner_idx < len(self.slots):
            return (self.slots[owner_idx].study_mode or "cold_start") in _FOUNDATION_STUDY_MODES
        return True

    def desired_active_slots(self) -> int:
        """Compute current dynamic active `Explorer` slot target (`1..authorized_max`)."""
        max_slots = self.workflow.authorized_explorer_slots()
        foundation_ready = self.is_foundation_ready()
        foundation_study = self.is_foundation_study_active()
        has_base = self.workflow.has_baseline_item()
        has_calibrated_profile = (
            self.workflow.target_profile_path.is_file()
            and not is_uncalibrated_shell_target_profile(self.workflow.target_profile_path)
        )
        parallel_cold_start = max_slots >= 2 and (
            not self.workflow.reference_sessions or (has_base and has_calibrated_profile)
        )
        mid_run_study_slots = (
            1 if (self.primary_study_owner_slot is not None and not foundation_study) else 0
        )
        in_flight_bound = sum(1 for s in self.slots if s.active_item_id is not None)
        raw_base_quota = self.workflow.agent_scheduler.max_concurrent_role(ExplorerAgent)
        base_quota = (
            max_slots
            if raw_base_quota == "unlimited"
            else max(1, min(max_slots, int(raw_base_quota)))
        )
        is_elastic = self.workflow.agent_scheduler.is_role_elastic(ExplorerAgent)
        passive_waiting = (
            self._seats.count_elastic_passive_waiting_slots(
                max_slots=max_slots,
                base_quota=base_quota,
            )
            if is_elastic
            else 0
        )
        return compute_desired_active_explorers(
            authorized_max_slots=max_slots,
            foundation_ready=foundation_ready,
            primary_study_in_progress=foundation_study,
            suggested_orthogonal_tracks=self.workflow.checkpoint.suggested_orthogonal_tracks,
            requested_directions_count=self._pending_directions_count(),
            total_experiment_units=len(self.workflow.experiments.resource_units),
            in_flight_bound_slots=in_flight_bound,
            parallel_cold_start_baseline=parallel_cold_start,
            mid_run_study_slots=mid_run_study_slots,
            base_role_quota=base_quota,
            passive_waiting_slots=passive_waiting,
            elastic_slots=is_elastic,
        )

    def resolve_slot_seat_name(
        self,
        slot_index: int,
        explicit_name: str | None = None,
    ) -> str:
        """Resolve the active or next non-retired `Explorer` seat name for `slot_index`."""
        return self.workflow.resolve_workgroup_seat_name(
            EXPLORERS_WORKGROUP_NAME,
            "explorer",
            slot_index + 1,
            explicit_name=explicit_name,
        )

    def active_slot_agent_names(self) -> list[str]:
        """Return logical `Explorer` seat names across live workers and 0-token waiting/sleeping slots."""
        desired = self.desired_active_slots() if self.workflow.task.current_task is not None else 0
        names: list[str] = []
        if self.slots:
            for slot in tuple(self.slots):
                is_active_logical = (
                    bool(slot.saved_agent_name)
                    or slot.active_item_id is not None
                    or slot.slot_index < desired
                    or self.primary_study_owner_slot == slot.slot_index
                    or self.baseline_claim_owner_slot == slot.slot_index
                )
                if (
                    slot.agent is not None
                    and not slot.agent.agent_runtime.closed
                    and slot.agent.state not in (AgentState.RETIRED, AgentState.FAILED)
                ):
                    chosen = slot.agent.agent_name
                elif is_active_logical:
                    chosen = self.resolve_slot_seat_name(slot.slot_index, slot.saved_agent_name)
                else:
                    continue
                if chosen and chosen not in names:
                    names.append(chosen)
        else:
            saved_slots = list(self.workflow.checkpoint.explorer_pool_slots)
            for idx, saved in enumerate(saved_slots):
                if not saved.dormant or saved.item_id is not None or idx < desired:
                    chosen = self.resolve_slot_seat_name(idx, saved.explorer_name)
                    if chosen and chosen not in names:
                        names.append(chosen)
            for idx in range(len(saved_slots), desired):
                chosen = self.resolve_slot_seat_name(idx)
                if chosen not in names:
                    names.append(chosen)
        group = self.workflow.workgroups.workgroups_by_name.get(EXPLORERS_WORKGROUP_NAME)
        if group is not None:
            for member in group.members_of_role(ExplorerAgent):
                if (
                    not member.agent_runtime.closed
                    and member.state not in (AgentState.RETIRED, AgentState.FAILED)
                    and member.agent_name not in names
                ):
                    names.append(member.agent_name)
        return names

    def snapshot_slot_checkpoints(self) -> list[ExplorerSlotCheckpoint]:
        """Serialize `ExplorerSlot` states for `checkpoint.json`."""
        out: list[ExplorerSlotCheckpoint] = []
        for slot in self.slots:
            name = (
                slot.agent.agent_name
                if slot.agent is not None
                else self.resolve_slot_seat_name(slot.slot_index, slot.saved_agent_name)
            )
            effective_state = self._resolve_effective_slot_step(slot)
            is_spawned = (
                (
                    slot.agent is not None
                    and slot.agent.state not in (AgentState.RETIRED, AgentState.FAILED)
                )
                or bool(slot.saved_agent_name)
                or (slot.active_item_id is not None)
            )
            out.append(
                ExplorerSlotCheckpoint(
                    explorer_name=name,
                    step_state=str(effective_state),
                    item_id=slot.active_item_id,
                    suggested_direction=(
                        slot.suggested_direction if slot.active_item_id is None else None
                    ),
                    prose_fix_used=(slot.prose_fix_used and slot.active_item_id is not None),
                    dormant=not is_spawned,
                    no_viable_direction_parked=(
                        slot.no_viable_direction_parked
                        and slot.active_item_id is None
                        and effective_state == ExplorerStep.SELECT_DIRECTION
                    ),
                    prenode_settled_at_elapsed=slot.prenode_settled_at_elapsed,
                    pending_conclusion=(
                        PendingConclusionCheckpoint(
                            exploration_id=slot.pending_conclusion.exploration_id,
                            action=slot.pending_conclusion.action,
                            analysis_summary=slot.pending_conclusion.analysis_summary,
                            adopted_conditions=slot.pending_conclusion.adopted_conditions,
                            publish=slot.pending_conclusion.publish,
                            reusable_contributions=slot.pending_conclusion.reusable_contributions,
                        )
                        if (slot.active_item_id is not None and slot.pending_conclusion is not None)
                        else None
                    ),
                )
            )
        return out

    def is_all_parked_deadlock(self) -> bool:
        """Return `True` when every active Explorer slot is parked and zero candidates or leases remain."""
        if (
            self.primary_study_owner_slot is not None
            or self.baseline_claim_owner_slot is not None
            or self._pending_directions_count() > 0
            or self.workflow.experiments.fifo_queue
            or self.workflow.experiments.active_leases
        ):
            return False
        desired = max(1, min(self.desired_active_slots(), len(self.slots)))
        eligible_slots = self.slots[:desired]
        if not eligible_slots:
            return False
        if any(s.active_item_id is not None for s in self.slots):
            return False
        if not all(s.no_viable_direction_parked for s in eligible_slots):
            return False
        items = self.workflow.exploration_pool.list()
        return bool(items) and not any(it.status in ACTIVE_EXPLORATION_STATUSES for it in items)

    def default_reset_origin(self) -> ExplorerStep:
        """Return the baseline-aware clean origin step for an unbound `ExplorerSlot`."""
        if self.workflow.has_baseline_item():
            return ExplorerStep.SELECT_DIRECTION
        if self.workflow.reference_sessions:
            return ExplorerStep.ADOPT_REFERENCE
        return ExplorerStep.PREPARE_BASELINE

    # ------------------------------------------------------------------
    # Capacity, checkpoint recovery, scratch workspaces, and foundation claims
    # ------------------------------------------------------------------

    def heal_orphan_bound_slot(self, slot: ExplorerSlot) -> ExplorerStep:
        """Self-heal an unbound slot stuck on a node-bound step, log a warning, and persist."""
        prior_step = slot.state
        healed_step = self._resolve_effective_slot_step(slot)
        slot.state = healed_step
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        slot.no_viable_direction_parked = False
        slot.kick_reset_target = None
        slot.kick_preserve_node = False
        if slot.agent is not None:
            slot.agent.step_next_state = None
        if healed_step != ExplorerStep.STUDY_PRIMARY:
            slot.study_mode = None
        self._sync_foundation_owner_claims(slot, healed_step)
        slot_label = (
            slot.agent.agent_name
            if slot.agent is not None
            else self.resolve_slot_seat_name(slot.slot_index, slot.saved_agent_name)
        )
        logger.warning(
            "Self-healed orphan Explorer slot #{} ({}) from node-bound step `{}` "
            "with `active_item_id=None` to `{}`.",
            slot.slot_index,
            slot_label,
            prior_step,
            healed_step,
        )
        self.workflow.save_checkpoint()
        self.workflow.publish_agent_states()
        return healed_step

    def restore_from_checkpoint(self) -> None:
        """Restore `ExplorerSlot` step positions and reconcile interrupted pool items."""
        saved_slots = list(self.workflow.checkpoint.explorer_pool_slots)
        authorized_slots = self.workflow.authorized_explorer_slots()
        self.slots = []
        self.primary_study_owner_slot = None
        self.baseline_claim_owner_slot = None
        claimed_items: set[str] = set()
        for idx, saved in enumerate(saved_slots):
            try:
                step = ExplorerStep(saved.step_state)
            except ValueError:
                step = ExplorerStep.SELECT_DIRECTION
            item_id = (saved.item_id or "").strip() or None
            restored_pending_conclusion: PendingConclusionSubmission | None = None
            healed_orphan_step = False
            if item_id is not None and item_id in claimed_items:
                logger.warning(
                    "Self-healing duplicate Explorer slot #{} ({}) sharing already-claimed "
                    "node `#{}` to `select_direction`.",
                    idx,
                    saved.explorer_name,
                    item_id,
                )
                item_id = None
                step = ExplorerStep.SELECT_DIRECTION
                healed_orphan_step = True
            elif item_id:
                try:
                    item = self.workflow.exploration_pool.get(item_id)
                    if item.status == "pending_confirmation":
                        if (
                            saved.pending_conclusion is not None
                            and saved.pending_conclusion.exploration_id == item_id
                        ):
                            step = ExplorerStep.BLIND_CHECK
                            restored_pending_conclusion = PendingConclusionSubmission(
                                exploration_id=saved.pending_conclusion.exploration_id,
                                action=saved.pending_conclusion.action,
                                analysis_summary=saved.pending_conclusion.analysis_summary,
                                adopted_conditions=saved.pending_conclusion.adopted_conditions,
                                publish=saved.pending_conclusion.publish,
                                reusable_contributions=(
                                    saved.pending_conclusion.reusable_contributions
                                ),
                            )
                        else:
                            self.workflow.exploration_pool.update(item_id, status="exploring")
                            step = ExplorerStep.CONCLUDE_EXPLORATION
                    elif item.status in ("queued_for_experiment", "experimenting"):
                        step = ExplorerStep.AWAIT_EXPERIMENT
                    elif item.status == "exploring":
                        step = (
                            ExplorerStep.CONCLUDE_EXPLORATION
                            if item.experiment_result
                            else ExplorerStep.IMPLEMENT_AND_PROBE
                        )
                    else:
                        item_id = None
                        step = ExplorerStep.SELECT_DIRECTION
                except FileNotFoundError:
                    item_id = None
                    step = ExplorerStep.SELECT_DIRECTION
            if item_id:
                claimed_items.add(item_id)
            if item_id is None and step.requires_active_item:
                logger.warning(
                    "Self-healing orphan Explorer slot #{} ({}) from node-bound step `{}` "
                    "with `item_id=None` to `select_direction`.",
                    idx,
                    saved.explorer_name,
                    step,
                )
                step = ExplorerStep.SELECT_DIRECTION
                restored_pending_conclusion = None
                healed_orphan_step = True
            restored_study_mode = None
            if step == ExplorerStep.STUDY_PRIMARY and item_id is None:
                if self.primary_study_owner_slot is None and idx < authorized_slots:
                    self.primary_study_owner_slot = idx
                    if (
                        not self.workflow.target_profile_path.is_file()
                        and not self.workflow.reference_sessions
                    ):
                        restored_study_mode = "cold_start"
                    elif (
                        self.workflow.checkpoint.baseline_settled
                        and not self.workflow.checkpoint.target_profile_baseline_calibrated
                    ):
                        restored_study_mode = "calibrate_baseline"
                    elif self.workflow.checkpoint.impasse_restudy_pending:
                        restored_study_mode = "restudy_impasse"
                    else:
                        restored_study_mode = "self_requested"
                else:
                    step = ExplorerStep.SELECT_DIRECTION
                    healed_orphan_step = True
            elif (
                step in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE)
                and item_id is None
            ):
                if self.workflow.has_baseline_item():
                    logger.warning(
                        "Self-healing Explorer slot #{} ({}) from stale `{}` to "
                        "`select_direction` because baseline `#0` already exists.",
                        idx,
                        saved.explorer_name,
                        step,
                    )
                    step = ExplorerStep.SELECT_DIRECTION
                    healed_orphan_step = True
                elif self.baseline_claim_owner_slot is None and idx < authorized_slots:
                    self.baseline_claim_owner_slot = idx
                else:
                    step = ExplorerStep.SELECT_DIRECTION
                    healed_orphan_step = True
            restored_saved_name = (
                None
                if (saved.dormant and item_id is None)
                else self.resolve_slot_seat_name(idx, saved.explorer_name)
            )
            self.slots.append(
                ExplorerSlot(
                    slot_index=idx,
                    saved_agent_name=restored_saved_name,
                    state=step,
                    study_mode=restored_study_mode,  # type: ignore[arg-type]
                    active_item_id=item_id,
                    suggested_direction=saved.suggested_direction if item_id is None else None,
                    prose_fix_used=(saved.prose_fix_used and item_id is not None),
                    prenode_settled_at_elapsed=saved.prenode_settled_at_elapsed,
                    no_viable_direction_parked=(
                        saved.no_viable_direction_parked
                        and not healed_orphan_step
                        and item_id is None
                        and step == ExplorerStep.SELECT_DIRECTION
                    ),
                    pending_conclusion=restored_pending_conclusion,
                )
            )

        self.trim_idle_slots(authorized_slots)

        for item in self.workflow.exploration_pool.list():
            eid = item.exploration_id
            if not eid or eid in claimed_items:
                continue
            if item.status == "pending_confirmation":
                self.workflow.exploration_pool.update(eid, status="exploring")
                item = self.workflow.exploration_pool.get(eid)
            if item.status in ("exploring", "queued_for_experiment", "experimenting"):
                if (
                    eid == BASELINE_ID
                    and item.status in ("queued_for_experiment", "experimenting")
                    and self.workflow.has_team_experimenter()
                ):
                    continue
                step = (
                    ExplorerStep.AWAIT_EXPERIMENT
                    if item.status in ("queued_for_experiment", "experimenting")
                    else (
                        ExplorerStep.CONCLUDE_EXPLORATION
                        if item.experiment_result
                        else ExplorerStep.IMPLEMENT_AND_PROBE
                    )
                )
                free_slot = next(
                    (
                        s
                        for s in self.slots
                        if s.active_item_id is None
                        and self.primary_study_owner_slot != s.slot_index
                        and self.baseline_claim_owner_slot != s.slot_index
                    ),
                    None,
                )
                if free_slot is not None:
                    self.return_direction(free_slot)
                    free_slot.active_item_id = eid
                    free_slot.state = step
                    free_slot.study_mode = None
                    free_slot.no_viable_direction_parked = False
                    if not free_slot.saved_agent_name:
                        free_slot.saved_agent_name = self.resolve_slot_seat_name(
                            free_slot.slot_index,
                            item.explorer_name,
                        )
                else:
                    next_idx = len(self.slots)
                    self.slots.append(
                        ExplorerSlot(
                            slot_index=next_idx,
                            saved_agent_name=self.resolve_slot_seat_name(
                                next_idx,
                                item.explorer_name,
                            ),
                            state=step,
                            active_item_id=eid,
                        )
                    )
                claimed_items.add(eid)

    def trim_idle_slots(self, max_slots: int) -> None:
        """Trim unbound, agentless trailing overflow slots, archive transcripts, and return directions."""
        cap = max(1, int(max_slots))
        current_task: asyncio.Task[Any] | None = None
        with suppress(RuntimeError):
            current_task = asyncio.current_task()
        returned_any = False
        while len(self.slots) > cap:
            tail = self.slots[-1]
            worker = self._slot_tasks.get(tail.slot_index)
            if (
                tail.active_item_id is not None
                or tail.agent is not None
                or self._seats.is_slot_locked(tail.slot_index)
                or (worker is not None and worker is current_task)
                or self.primary_study_owner_slot == tail.slot_index
                or self.baseline_claim_owner_slot == tail.slot_index
            ):
                break
            self.slots.pop()
            if tail.saved_agent_name:
                archive_unspawned_member_retirement(
                    self.workflow,
                    EXPLORERS_WORKGROUP_NAME,
                    tail.saved_agent_name,
                )
            if self.return_direction(tail):
                returned_any = True
            self._slot_tasks.pop(tail.slot_index, None)
            self._seats.pop_slot_lock(tail.slot_index)
            if worker is not None and not worker.done():
                worker.cancel()
        if returned_any:
            self.wake_all(reconsider_parked=False)

    def ensure_slot_capacity(self, max_slots: int) -> None:
        """Align `self.slots` with `max_slots` (preserving bound overflow slots) and spawn worker tasks."""
        target_cap = max(1, int(max_slots))
        self.trim_idle_slots(target_cap)
        while len(self.slots) < target_cap:
            self.slots.append(ExplorerSlot(slot_index=len(self.slots)))
        workspace_id = self.workflow.active_pool_workspace_id
        if workspace_id is None or self.workflow.should_stop_execution():
            return
        ordered_slots = sorted(
            self.slots,
            key=lambda s: (
                0
                if (
                    s.active_item_id is not None
                    or self.primary_study_owner_slot == s.slot_index
                    or self.baseline_claim_owner_slot == s.slot_index
                )
                else 1,
                s.slot_index,
            ),
        )
        for slot in ordered_slots:
            existing = self._slot_tasks.get(slot.slot_index)
            if existing is None or existing.done():
                self._slot_tasks[slot.slot_index] = self.workflow.spawn_pool_worker_task(
                    self.run_slot_loop(slot, workspace_id)
                )
        self.ensure_unbound_baseline_watcher()

    def clear_slot_tasks(self) -> None:
        """Clear tracked `run_slot_loop` handles when `run_workflow` tears down."""
        self._slot_tasks.clear()
        self._unbound_baseline_task = None
        self._select_direction_active_slot = None

    def ensure_unbound_baseline_watcher(self, *, include_exploring: bool = False) -> None:
        """Start the 0-token background watcher when `#0` is queued/measuring without a bound Explorer slot."""
        if (
            self.workflow.should_stop_execution()
            or not self.workflow.has_team_experimenter()
            or any(s.active_item_id == BASELINE_ID for s in self.slots)
        ):
            return
        try:
            base_item = self.workflow.exploration_pool.get(BASELINE_ID)
        except FileNotFoundError:
            return
        allowed_statuses = (
            ("queued_for_experiment", "experimenting", "exploring")
            if include_exploring
            else ("queued_for_experiment", "experimenting")
        )
        if base_item.status not in allowed_statuses:
            return
        existing = self._unbound_baseline_task
        if existing is None or existing.done():
            self._unbound_baseline_task = self.workflow.spawn_pool_worker_task(
                self._watch_unbound_baseline()
            )

    def wake_all(self, *, reconsider_parked: bool = True) -> None:
        """Wake waiting `ExplorerSlot` coroutines; reopen all parked searches only on new evidence."""
        if reconsider_parked:
            for slot in self.slots:
                slot.no_viable_direction_parked = False
        if (
            self.has_published_blocker
            and (reconsider_parked or self._pending_directions_count() > 0)
            and not self.workflow.storage_abandoned
        ):
            self.has_published_blocker = False
            with suppress(OSError, PermissionError):
                self.workflow.exploration_pool.set_experiment_blocker(None)
        prior = self._slot_wake
        self._slot_wake = asyncio.Event()
        prior.set()

    def return_direction(self, slot: ExplorerSlot) -> bool:
        """Return an unfinished `slot.suggested_direction` to the head of `requested_directions`."""
        direction = slot.suggested_direction
        if not direction:
            return False
        slot.suggested_direction = None
        directions = self.workflow.checkpoint.requested_directions
        if direction in directions:
            directions.remove(direction)
        directions.insert(0, direction)
        return True

    async def rotate_over_quota_idle_agents(self) -> None:
        """Retire idle over-quota `Explorer` agents in two passes and replace regular eligible slots."""
        await self._seats.rotate_over_quota_idle_agents()

    def clear_slot_scratch_workspace_binding(self, slot: ExplorerSlot) -> None:
        """Unregister and clear `slot`'s `SELECT_DIRECTION` scratch binding after in-place promotion."""
        raw_ws = slot.scratch_workspace_path
        slot.scratch_workspace_path = None
        slot.scratch_parent_id = None
        if raw_ws:
            unregister_active_switch_temp_path(Path(raw_ws))

    async def release_slot_scratch_workspace(self, slot: ExplorerSlot) -> None:
        """Remove `slot`'s temporary `.select-slot-<idx>` CoW checkout if present."""
        raw_ws = slot.scratch_workspace_path
        slot.scratch_workspace_path = None
        slot.scratch_parent_id = None
        if not raw_ws:
            return
        ws_path = Path(raw_ws)
        unregister_active_switch_temp_path(ws_path)
        if ws_path.exists():
            await asyncio.to_thread(remove_provisioned_workspace, ws_path)

    async def release_all_scratch_workspaces(self) -> None:
        """Release all active `SELECT_DIRECTION` scratch workspaces during workflow shutdown."""
        for slot in tuple(self.slots):
            await self.release_slot_scratch_workspace(slot)

    def claim_foundation_state_if_needed(self, slot: ExplorerSlot) -> bool:
        """Assign cold-start `STUDY_PRIMARY`, parallel `#0` setup, or baseline calibration cleanly."""
        has_base = self.workflow.has_baseline_item()
        if has_base:
            self.baseline_claim_owner_slot = None
        if slot.active_item_id is not None:
            return True
        if slot.slot_index >= self.workflow.authorized_explorer_slots():
            return False

        self.workflow.refresh_baseline_profile_calibration()
        allow_parallel_cold_start_baseline = (
            not self.workflow.reference_sessions and self.workflow.authorized_explorer_slots() >= 2
        )

        # Stage 1: Cold-start `target_profile.md` overlapped with `#0` bring-up when `slots >= 2`.
        if not self.workflow.target_profile_path.is_file() and not self.workflow.reference_sessions:
            if (
                self.primary_study_owner_slot in (None, slot.slot_index)
                and self.baseline_claim_owner_slot != slot.slot_index
            ):
                self.primary_study_owner_slot = slot.slot_index
                slot.state = ExplorerStep.STUDY_PRIMARY
                slot.study_mode = "cold_start"
                return True
            if (
                allow_parallel_cold_start_baseline
                and not has_base
                and self.baseline_claim_owner_slot in (None, slot.slot_index)
            ):
                self.baseline_claim_owner_slot = slot.slot_index
                slot.state = ExplorerStep.PREPARE_BASELINE
                return True
            return False

        # Stage 2: `#0` baseline or `--reference` adoption owned by a single non-study slot.
        if not has_base:
            if self.primary_study_owner_slot == slot.slot_index:
                return True
            if self.baseline_claim_owner_slot not in (None, slot.slot_index):
                return False
            if self.primary_study_owner_slot is not None and not allow_parallel_cold_start_baseline:
                return False
            self.baseline_claim_owner_slot = slot.slot_index
            if slot.state not in (
                ExplorerStep.STUDY_PRIMARY,
                ExplorerStep.ADOPT_REFERENCE,
                ExplorerStep.PREPARE_BASELINE,
            ):
                slot.state = (
                    ExplorerStep.ADOPT_REFERENCE
                    if self.workflow.reference_sessions
                    else ExplorerStep.PREPARE_BASELINE
                )
            return True

        if slot.state in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE):
            slot.state = ExplorerStep.SELECT_DIRECTION
        if self.primary_study_owner_slot == slot.slot_index:
            return True
        if is_uncalibrated_shell_target_profile(self.workflow.target_profile_path):
            if self.primary_study_owner_slot in (None, slot.slot_index):
                self.primary_study_owner_slot = slot.slot_index
                slot.state = ExplorerStep.STUDY_PRIMARY
                slot.study_mode = (
                    "calibrate_baseline"
                    if self.workflow.checkpoint.baseline_settled
                    else "cold_start"
                )
                return True
            return False

        # Stage 2b: If an unbound `#0` bounced or failed measurement and needs Explorer follow-up,
        # bind this unbound slot to fix or conclude `#0` (only when the 0-token watcher is inactive).
        watcher_active = (
            self._unbound_baseline_task is not None and not self._unbound_baseline_task.done()
        )
        if (
            self.workflow.has_team_experimenter()
            and not watcher_active
            and self.primary_study_owner_slot != slot.slot_index
            and not any(s.active_item_id == BASELINE_ID for s in self.slots)
        ):
            with suppress(FileNotFoundError):
                base_item = self.workflow.exploration_pool.get(BASELINE_ID)
                if base_item.status == "exploring":
                    slot.active_item_id = BASELINE_ID
                    slot.feedback = base_item.experiment_summary
                    slot.state = (
                        ExplorerStep.CONCLUDE_EXPLORATION
                        if base_item.experiment_result
                        else ExplorerStep.IMPLEMENT_AND_PROBE
                    )
                    self.workflow.save_checkpoint()
                    return True

        # Stage 3: Single-writer `#0` baseline calibration without freezing peer CPU
        # exploration slots once `#0` and `target_profile.md` exist.
        if (
            self.workflow.checkpoint.baseline_settled
            and not self.workflow.checkpoint.target_profile_baseline_calibrated
        ):
            if self.primary_study_owner_slot in (None, slot.slot_index):
                self.primary_study_owner_slot = slot.slot_index
                slot.state = ExplorerStep.STUDY_PRIMARY
                slot.study_mode = "calibrate_baseline"
            return True

        # Stage 4: Foundation is ready. Mid-run single-writer restudy (`restudy_impasse` /
        # `self_requested`) claims `primary_study_owner_slot` without freezing healthy peer slots.
        if self.workflow.checkpoint.impasse_restudy_pending and self.primary_study_owner_slot in (
            None,
            slot.slot_index,
        ):
            self.primary_study_owner_slot = slot.slot_index
            slot.state = ExplorerStep.STUDY_PRIMARY
            slot.study_mode = "restudy_impasse"
            return True

        return True

    def resolve_all_parked_impasse(
        self,
        trigger_slot: ExplorerSlot,
        *,
        reason: str,
        member_name: str | None = None,
    ) -> ExplorerStep:
        """Wake Watchdog when a slot parks, and route to `STUDY_PRIMARY` or escalate if all slots deadlock."""
        trigger_slot.no_viable_direction_parked = True
        summary_reason = " ".join(reason.split())[:180]
        resolved_member = (
            member_name
            or (trigger_slot.agent.get_full_name() if trigger_slot.agent is not None else None)
            or (
                f"{EXPLORERS_WORKGROUP_NAME}/{trigger_slot.saved_agent_name}"
                if trigger_slot.saved_agent_name
                else f"{EXPLORERS_WORKGROUP_NAME}/slot-{trigger_slot.slot_index}"
            )
        )
        if not self.is_all_parked_deadlock():
            self.workflow.request_watchdog_review(
                f"explorer_reported_no_viable_direction("
                f"member={resolved_member},slot={trigger_slot.slot_index},"
                f"reason={summary_reason or 'unspecified'})",
                urgent=False,
            )
            return ExplorerStep.SELECT_DIRECTION

        items = self.workflow.exploration_pool.list()
        pool_count = len(items)
        if self.last_all_parked_restudy_pool_count != pool_count:
            self.last_all_parked_restudy_pool_count = pool_count
            trigger_slot.no_viable_direction_parked = False
            trigger_slot.study_mode = "restudy_impasse"
            self.primary_study_owner_slot = trigger_slot.slot_index
            self.workflow.checkpoint.impasse_restudy_pending = True
            self.workflow.request_watchdog_review(
                f"explorer_reported_no_viable_direction("
                f"member={resolved_member},slot={trigger_slot.slot_index},"
                f"reason={summary_reason or 'unspecified'}); "
                f"all_explorer_slots_parked_restudy(pool_nodes={pool_count})",
                urgent=True,
            )
            return ExplorerStep.STUDY_PRIMARY

        desired = max(1, min(self.desired_active_slots(), len(self.slots)))
        blocker = (
            f"All {desired} active Explorer slot(s) parked via report_no_viable_direction "
            f"after restudy_impasse ({summary_reason})"
        )
        with suppress(OSError, PermissionError):
            self.workflow.exploration_pool.set_experiment_blocker(blocker)
            self.has_published_blocker = True
        self.workflow.request_watchdog_review(
            f"explorer_reported_no_viable_direction("
            f"member={resolved_member},slot={trigger_slot.slot_index},"
            f"reason={summary_reason or 'unspecified'}); "
            f"all_explorer_slots_parked_impasse(pool_nodes={pool_count})",
            urgent=True,
        )
        if self.workflow.is_resident_coordinator_enabled():
            self.workflow.emit_coordinator_event(
                kind="escalation_request",
                source="explorer-impasse",
                coalesce_key="all_slots_parked_impasse",
                summary=(
                    f"{blocker}. All active Explorer slots remain parked even after "
                    "`restudy_impasse`; inspect `shared/target_profile.md`, `knowledge/index.md`, "
                    "`shared/experiment_runbook.md`, and recent raw `artifacts/` to verify "
                    "whether evaluation budgets, hardware concurrency, baseline floor, or "
                    "task constraints are blocking further progress."
                ),
            )
        return ExplorerStep.SELECT_DIRECTION

    # ------------------------------------------------------------------
    # Candidate settlement, impasse restudy, and kick transitions
    # ------------------------------------------------------------------

    def complete_slot_settlement_next_step(
        self,
        slot: ExplorerSlot,
        *,
        is_baseline: bool,
    ) -> ExplorerStep:
        """Reset `slot` after a mature promotion and claim fallback `#0` calibration when still needed."""
        slot.active_item_id = None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
        needs_fallback_calibration = (
            is_baseline
            and not self.workflow.checkpoint.target_profile_baseline_calibrated
            and self.primary_study_owner_slot in (None, slot.slot_index)
        )
        if needs_fallback_calibration:
            slot.study_mode = "calibrate_baseline"
            self.primary_study_owner_slot = slot.slot_index
            return ExplorerStep.STUDY_PRIMARY
        return ExplorerStep.SELECT_DIRECTION

    async def fast_promote_unmodified_baseline(
        self,
        slot: ExplorerSlot,
        item: ExplorationItem,
        *,
        analysis_summary: str,
        reusable_contributions: Sequence[str] | None = None,
    ) -> ExplorerStep:
        """Promote an unmodified `#0` baseline measured by `Experimenter` directly to `mature`."""
        await self._promote_unmodified_baseline_record(
            item,
            analysis_summary=analysis_summary,
            reusable_contributions=reusable_contributions,
        )
        next_step = self.complete_slot_settlement_next_step(slot, is_baseline=True)
        self.wake_all()
        return next_step

    async def settle_retired_candidate(
        self,
        slot: ExplorerSlot,
        item: ExplorationItem,
        *,
        reason: str,
        continue_as_parent: bool = False,
        reusable_contributions: Sequence[str] | None = None,
        analysis_summary: str | None = None,
    ) -> None:
        """Settle `item` as `retired`, archive its diff, notify peers, reclaim checkouts, and wake."""
        eid = item.exploration_id
        assert eid is not None
        await asyncio.to_thread(
            archive_pool_item_workspace,
            self.workflow.exploration_pool,
            item,
        )
        resolved_summary = (
            analysis_summary.strip()
            if analysis_summary is not None and analysis_summary.strip()
            else reason
        )
        retired_updates: dict[str, Any] = {
            "status": "retired",
            "branch_stop_reason": reason,
            "analysis_summary": resolved_summary,
        }
        if reusable_contributions is not None:
            retired_updates["reusable_contributions"] = list(reusable_contributions)
        self.workflow.exploration_pool.update(eid, retired_updates)
        settled_retired = self.workflow.exploration_pool.get(eid)
        if eid != BASELINE_ID and not is_unprobed_draft_retirement(settled_retired):
            await self._broadcast_falsification_summary_to_peers(
                source_slot=slot,
                retired_item=settled_retired,
                reason=resolved_summary,
            )
        self.workflow.notify_knowledge_curation_progress()
        slot.active_item_id = None
        slot.continuation_parent_id = eid if continue_as_parent else None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
        self.workflow.request_workspace_reclamation()
        self.wake_all()

    def should_route_slot_to_impasse_study(
        self,
        slot: ExplorerSlot,
        *,
        newly_settled_item: ExplorationItem | None = None,
    ) -> bool:
        """Claim single-writer `STUDY_PRIMARY` (`restudy_impasse`) when substantive frontier attempts stalled."""
        if (
            self.workflow.checkpoint.impasse_restudy_pending
            or self.primary_study_owner_slot not in (None, slot.slot_index)
        ):
            return False
        if newly_settled_item is not None and is_unprobed_draft_retirement(newly_settled_item):
            return False
        impasse_streak = max(
            1,
            int(self.workflow.effective_exploration_policy().impasse_restudy_streak),
        )
        items = self.workflow.exploration_pool.list()
        settled = [
            it
            for it in items
            if it.exploration_id != BASELINE_ID
            and it.status in ("mature", "retired")
            and not is_unprobed_draft_retirement(it)
            and not is_zero_hardware_local_retirement(it)
        ]
        hardware_settled_delta = (
            len(settled) - self.workflow.checkpoint.last_impasse_restudy_settled_count
        )
        self_retire_escalation = measure_self_retire_escalation(
            items,
            active_explorer_slots=read_active_explorer_slot_count(self.workflow.session_directory),
        )
        net_state = (self.workflow.checkpoint.network_reachability or "").strip().lower()
        no_benchmarks = read_no_external_benchmarks_confirmed(self.workflow.session_directory)
        closed_door_streak = (
            count_trailing_closed_door_candidates(
                items,
                no_external_benchmarks=no_benchmarks,
                workflow_name=self.workflow.workflow_name,
            )
            if net_state != "offline"
            else 0
        )
        if (
            hardware_settled_delta < impasse_streak
            and not self_retire_escalation
            and closed_door_streak < impasse_streak
        ):
            return False
        landmarks = read_reference_landmarks(self.workflow.session_directory)
        stagnant_streak = (
            compute_settled_since_primary_advance(items, landmarks=landmarks)
            if hardware_settled_delta >= impasse_streak
            else 0
        )
        ref_lag = (
            count_settled_candidates_behind_external_reference(
                self.workflow.session_directory,
                items,
            )
            if hardware_settled_delta >= impasse_streak
            else 0
        )
        tail = settled[-impasse_streak:] if hardware_settled_delta >= impasse_streak else []
        if (
            self_retire_escalation
            or closed_door_streak >= impasse_streak
            or stagnant_streak >= impasse_streak
            or ref_lag >= impasse_streak
            or (len(tail) == impasse_streak and all(it.status == "retired" for it in tail))
        ):
            self.workflow.checkpoint.last_impasse_restudy_settled_count = len(settled)
            self.workflow.checkpoint.impasse_restudy_pending = True
            slot.study_mode = "restudy_impasse"
            self.primary_study_owner_slot = slot.slot_index
            if (
                self.workflow.is_resident_coordinator_enabled()
                and not self.workflow.watchdog_sidecar_running
            ):
                impasse_reasons: list[str] = []
                if self_retire_escalation:
                    impasse_reasons.append(f"local self-retire streak (`{self_retire_escalation}`)")
                if closed_door_streak >= impasse_streak:
                    impasse_reasons.append(
                        f"`{closed_door_streak}` consecutive closed-door candidates with zero external primary sources"
                    )
                if stagnant_streak >= impasse_streak:
                    impasse_reasons.append(
                        f"`{stagnant_streak}` consecutive settled candidates without primary advance"
                    )
                if ref_lag >= impasse_streak:
                    impasse_reasons.append(
                        f"`{ref_lag}` settled candidates lagging external reference floors"
                    )
                if len(tail) == impasse_streak and all(it.status == "retired" for it in tail):
                    tail_ids = ", ".join(f"`#{it.exploration_id}`" for it in tail)
                    impasse_reasons.append(
                        f"all `{impasse_streak}` recent settled candidates retired ({tail_ids})"
                    )
                slot_label = (
                    slot.agent.get_full_name()
                    if slot.agent is not None
                    else (slot.saved_agent_name or f"slot-{slot.slot_index}")
                )
                self.workflow.emit_coordinator_event(
                    kind="checkpoint_review",
                    source="explorer-impasse",
                    coalesce_key="impasse_checkpoint",
                    summary=(
                        f"Adverse impasse checkpoint triggered ({'; '.join(impasse_reasons)}); "
                        f"`{slot_label}` routed to `restudy_impasse`. Audit whether shared "
                        "evaluation budgets, hardware concurrency, proxy splits, starting "
                        "baseline floor, or role allocations are blocking progress."
                    ),
                )
            return True
        return False

    def apply_in_flight_kick_reset(
        self,
        slot: ExplorerSlot,
        kick: AgentKickedTurnError,
    ) -> None:
        """Apply `preserve_node` in-place continuation or retire a poisoned node back to a clean origin."""
        preserve_in_place = False
        if slot.active_item_id == BASELINE_ID:
            preserve_in_place = slot.state in (
                ExplorerStep.IMPLEMENT_AND_PROBE,
                ExplorerStep.CONCLUDE_EXPLORATION,
            )
            target = slot.state if preserve_in_place else self.default_reset_origin()
        elif slot.active_item_id:
            eid = slot.active_item_id
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                item_alive = item.status in (
                    "exploring",
                    "pending_confirmation",
                    "queued_for_experiment",
                    "experimenting",
                )
                if slot.kick_preserve_node and item_alive:
                    if item.status == "pending_confirmation":
                        self.workflow.exploration_pool.update(eid, status="exploring")
                    preserve_in_place = True
                elif item.status in ("exploring", "pending_confirmation"):
                    self.workflow.exploration_pool.update(
                        eid,
                        status="retired",
                        branch_stop_reason=f"Watchdog circuit-breaker respawn: {kick.directive.reason}",
                    )
                    self.workflow.notify_knowledge_curation_progress()
            if preserve_in_place:
                target = (
                    ExplorerStep.CONCLUDE_EXPLORATION
                    if slot.state == ExplorerStep.CONCLUDE_EXPLORATION
                    else ExplorerStep.IMPLEMENT_AND_PROBE
                )
            else:
                slot.active_item_id = None
                target = self._resolve_unbound_kick_target(
                    slot,
                    slot.kick_reset_target,
                    claim_study_owner=True,
                )
        else:
            target = self._resolve_unbound_kick_target(
                slot,
                slot.kick_reset_target,
                claim_study_owner=True,
            )

        slot.kick_reset_target = None
        slot.kick_preserve_node = False
        slot.no_viable_direction_parked = False
        if target == ExplorerStep.STUDY_PRIMARY:
            slot.study_mode = "self_requested"
        EXPLORER_STATE_GRAPH.validate_transition(
            slot.state,
            target,
            trigger="kick_and_respawn",
            is_kick_reset=True,
            preserve_in_place=preserve_in_place,
        )
        slot.state = target
        if not preserve_in_place:
            if self.return_direction(slot):
                self.wake_all(reconsider_parked=False)
            slot.pending_conclusion = None
            slot.prose_fix_used = False
            slot.feedback = None

    def apply_resting_kick_transition(
        self,
        slot: ExplorerSlot,
        *,
        effective_preserve: bool,
        kick_reason: str,
    ) -> None:
        """Transition a resting or 0-token `ExplorerSlot` (including `AWAIT_EXPERIMENT`) after a kick reset."""
        prior_state = slot.state
        active_eid = slot.active_item_id
        preserve_in_place = False

        if effective_preserve and active_eid == BASELINE_ID:
            preserve_in_place = prior_state in (
                ExplorerStep.IMPLEMENT_AND_PROBE,
                ExplorerStep.CONCLUDE_EXPLORATION,
            )
            target = prior_state if preserve_in_place else self.default_reset_origin()
        elif effective_preserve and active_eid:
            item: ExplorationItem | None = None
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(active_eid)
                if item.status == "pending_confirmation":
                    self.workflow.exploration_pool.update(active_eid, status="exploring")
                    item = self.workflow.exploration_pool.get(active_eid)
            if prior_state == ExplorerStep.AWAIT_EXPERIMENT:
                if item is not None and item.experiment_result:
                    target = ExplorerStep.CONCLUDE_EXPLORATION
                else:
                    if item is not None and item.experiment_summary:
                        slot.feedback = item.experiment_summary
                    target = ExplorerStep.IMPLEMENT_AND_PROBE
            elif prior_state == ExplorerStep.CONCLUDE_EXPLORATION:
                preserve_in_place = True
                target = ExplorerStep.CONCLUDE_EXPLORATION
            else:
                preserve_in_place = prior_state == ExplorerStep.IMPLEMENT_AND_PROBE
                target = ExplorerStep.IMPLEMENT_AND_PROBE
        else:
            if active_eid and active_eid != BASELINE_ID:
                with suppress(FileNotFoundError):
                    cur_item = self.workflow.exploration_pool.get(active_eid)
                    if cur_item.status in ACTIVE_EXPLORATION_STATUSES:
                        self.workflow.exploration_pool.update(
                            active_eid,
                            status="retired",
                            branch_stop_reason=f"Watchdog circuit-breaker respawn: {kick_reason}",
                        )
                        self.workflow.notify_knowledge_curation_progress()
            slot.active_item_id = None
            if self.return_direction(slot):
                self.wake_all(reconsider_parked=False)
            slot.pending_conclusion = None
            slot.prose_fix_used = False
            slot.feedback = None
            target = self._resolve_unbound_kick_target(
                slot,
                slot.kick_reset_target,
                claim_study_owner=True,
            )

        slot.kick_reset_target = None
        slot.kick_preserve_node = False
        slot.no_viable_direction_parked = False
        slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
        self._sync_foundation_owner_claims(slot, target)
        if target == ExplorerStep.STUDY_PRIMARY:
            slot.study_mode = slot.study_mode or "self_requested"

        use_kick_reset = target in EXPLORER_STATE_GRAPH.reset_origins or preserve_in_place
        if not use_kick_reset and target == prior_state:
            slot.state = target
            return
        EXPLORER_STATE_GRAPH.validate_transition(
            prior_state,
            target,
            trigger="kick_and_respawn",
            is_kick_reset=use_kick_reset,
            preserve_in_place=preserve_in_place,
        )
        slot.state = target

    # ------------------------------------------------------------------
    # Internal baseline watcher, peer broadcast, reconciliation, and CoW helpers
    # ------------------------------------------------------------------

    async def _watch_unbound_baseline(self) -> None:
        """Auto-promote an unmodified unbound `#0` once measured, or wake an Explorer if it bounced/failed."""
        wake_needed = False
        try:
            try:
                await self.workflow.experiments.wait_until_measured(BASELINE_ID)
            except FileNotFoundError:
                return
            if self.workflow.should_stop_execution():
                return
            if any(s.active_item_id == BASELINE_ID for s in self.slots):
                return
            try:
                item = self.workflow.exploration_pool.get(BASELINE_ID)
            except FileNotFoundError:
                return
            if item.status in ("mature", "retired"):
                return
            has_valid = any(m.status == "valid" and m.value is not None for m in item.measurements)
            has_failed = any(m.status == "failed" for m in item.measurements)
            if (
                item.status != "exploring"
                or not item.experiment_result
                or not has_valid
                or has_failed
            ):
                wake_needed = True
                return
            unmodified = await asyncio.to_thread(
                self.workflow.is_baseline_workspace_unmodified,
                item,
            )
            if self.workflow.should_stop_execution():
                return
            if any(s.active_item_id == BASELINE_ID for s in self.slots):
                return
            try:
                fresh_item = self.workflow.exploration_pool.get(BASELINE_ID)
            except FileNotFoundError:
                return
            fresh_has_valid = any(
                m.status == "valid" and m.value is not None for m in fresh_item.measurements
            )
            fresh_has_failed = any(m.status == "failed" for m in fresh_item.measurements)
            if (
                unmodified
                and fresh_item.status == "exploring"
                and fresh_item.experiment_result
                and fresh_has_valid
                and not fresh_has_failed
            ):
                summary = (
                    fresh_item.experiment_summary
                    or "Unmodified baseline `#0` measured cleanly by Experimenter and settled as `mature`."
                )
                await self._promote_unmodified_baseline_record(
                    fresh_item,
                    analysis_summary=summary,
                )
                self.workflow.save_checkpoint()
                self.workflow.publish_agent_states()
            wake_needed = True
        except (OSError, sqlite3.Error, ValueError, RuntimeError) as err:
            logger.warning(
                "Unbound `#0` background watcher encountered a recoverable error; "
                "falling back to Explorer Stage 2b: {}",
                err,
            )
            wake_needed = True
        finally:
            if self._unbound_baseline_task is asyncio.current_task():
                self._unbound_baseline_task = None
            if wake_needed and not self.workflow.should_stop_execution():
                self.wake_all()

    async def _promote_unmodified_baseline_record(
        self,
        item: ExplorationItem,
        *,
        analysis_summary: str,
        reusable_contributions: Sequence[str] | None = None,
    ) -> None:
        """Commit unmodified `#0` as `mature`, refresh hotspots, and trigger promotion hooks."""
        prior_status = item.status
        mature_updates: dict[str, Any] = {
            "status": "mature",
            "adopted_conditions": [],
            "analysis_summary": analysis_summary,
            "checker_name": None,
            "checker_model": None,
        }
        if reusable_contributions is not None:
            mature_updates["reusable_contributions"] = list(reusable_contributions)
        self.workflow.exploration_pool.update(BASELINE_ID, mature_updates)
        self.workflow.checkpoint.baseline_settled = True
        self.workflow.refresh_baseline_profile_calibration()
        self.workflow.notify_knowledge_curation_progress()
        promoted_item = self.workflow.exploration_pool.get(BASELINE_ID)
        await asyncio.to_thread(self.workflow.refresh_codebase_hotspots)
        await self.workflow.promotion_hooks.schedule_or_await(
            promoted_item,
            prior_status=prior_status,
            wait=False,
        )
        if self.workflow.is_resident_coordinator_enabled() and (
            not self.workflow.checkpoint.post_baseline_ratio_reviewed
            or not self.workflow.watchdog_sidecar_running
        ):
            self.workflow.checkpoint.post_baseline_ratio_reviewed = True
            self.workflow.emit_coordinator_event(
                kind="checkpoint_review",
                source="baseline-fast-track",
                candidate_id=BASELINE_ID,
                coalesce_key="post_baseline_ratio_review",
                summary=(
                    f"Baseline `#0` (`{item.name}`) settled as `mature` with initial empirical "
                    "stage timings. Inspect `Team queueing & supply-demand ledger` and tune "
                    "`Explorer / Experimenter / Checker` ratios via `rebalance_team_quotas` "
                    f"if warranted: {analysis_summary}"
                ),
            )

    def _forward_parent_checker_followups(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
    ) -> None:
        """Forward persisted Blind Checker follow-up notes from direct parents into a new child turn."""
        child_id = slot.active_item_id
        if not child_id:
            return
        try:
            child_item = self.workflow.exploration_pool.get(child_id)
        except FileNotFoundError:
            return
        inherited_blocks: list[str] = []
        seen_parents: set[str] = set()
        for raw_pid in child_item.parent_exploration_ids:
            pid = raw_pid.strip()
            if not pid or pid in seen_parents:
                continue
            seen_parents.add(pid)
            with suppress(FileNotFoundError):
                parent_item = self.workflow.exploration_pool.get(pid)
                note_block = extract_checker_followup_notes(parent_item.causal_notes)
                if note_block:
                    inherited_blocks.append(f"From parent `#{pid}` ({parent_item.name}):\n{note_block}")
        if not inherited_blocks:
            return
        agent.add_to_inbox(
            (
                f"Inherited Blind Checker follow-up notes for child `#{child_id}` "
                "(resolve these local cleanups while editing this branch):\n"
                + "\n".join(inherited_blocks)
            ),
            sender="workflow",
            coalesce_key=f"parent_followup:{child_id}",
            recipient=agent.get_full_name(),
        )

    async def _broadcast_falsification_summary_to_peers(
        self,
        *,
        source_slot: ExplorerSlot,
        retired_item: ExplorationItem,
        reason: str,
    ) -> None:
        """Queue one compact coalesced falsification pointer to overlapping peer Explorer seats."""
        eid = retired_item.exploration_id
        if not eid:
            return
        source_label = (
            source_slot.agent.get_full_name()
            if source_slot.agent is not None
            else f"{EXPLORERS_WORKGROUP_NAME}/{source_slot.saved_agent_name or f'explorer-{source_slot.slot_index + 1}'}"
        )
        item_dir = self.workflow.exploration_pool.item_directory(eid, retired_item.name)
        record_path = item_dir / retired_item.exploration_record_path
        fam = (retired_item.mechanism_family or "").strip()
        fam_clause = f" (family `{fam}`)" if fam else ""
        brief_reason = " ".join(reason.split())[:160]
        notice = (
            f"Peer dead end `#{eid}` ({retired_item.name}){fam_clause}: {brief_reason}. "
            f"See `{record_path}` before repeating this premise."
        )
        retired_parents = {pid for pid in retired_item.parent_exploration_ids if pid != BASELINE_ID}
        source_specialty = (
            (source_slot.agent.specialty or "").strip().lower()
            if source_slot.agent is not None
            else ""
        )
        desired_slots = self.desired_active_slots()
        coalesce_key = "peer_falsification"
        for peer in self.slots:
            if peer is source_slot or peer.agent is None:
                continue
            peer_agent = peer.agent
            if peer_agent.agent_runtime.closed or peer_agent.state in (
                AgentState.RETIRED,
                AgentState.FAILED,
                AgentState.SLEEPING,
            ):
                continue
            if peer.active_item_id is None and (
                peer.slot_index >= desired_slots or peer.no_viable_direction_parked
            ):
                continue
            same_domain = False
            if peer.active_item_id:
                with suppress(FileNotFoundError):
                    peer_item = self.workflow.exploration_pool.get(peer.active_item_id)
                    if (
                        fam and (peer_item.mechanism_family or "").strip().lower() == fam.lower()
                    ) or bool(retired_parents & set(peer_item.parent_exploration_ids)):
                        same_domain = True
            if (
                source_specialty
                and (peer_agent.specialty or "").strip().lower() == source_specialty
            ):
                same_domain = True
            if not same_domain:
                continue
            with suppress(OSError, ValueError, RuntimeError):
                await self.workflow.deliver_agent_notice(
                    peer_agent,
                    notice,
                    sender=source_label,
                    steer=False,
                    coalesce_key=coalesce_key,
                    recipient=peer_agent.get_full_name(),
                )

    async def _reconcile_post_turn_inline_screen_checkout(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
    ) -> None:
        """Verify off the event loop that post-screen turn exits match `verified_workspace_fingerprint`."""
        if agent.step_completed_ready or not agent._settled_inline_screen_in_turn:
            return
        eid = (slot.active_item_id or "").strip()
        if not eid:
            agent._settled_inline_screen_in_turn = False
            agent.step_next_state = None
            return
        try:
            item = self.workflow.exploration_pool.get(eid)
        except FileNotFoundError:
            agent._settled_inline_screen_in_turn = False
            agent.step_next_state = None
            return
        verified_ok = bool(item.measurements) and not item.drifted_during_measurement()
        if verified_ok and item.code_workspace_path:
            ws_dir = Path(item.code_workspace_path)
            if ws_dir.is_dir() and item.verified_workspace_fingerprint:
                live_fp = await asyncio.to_thread(compute_workspace_fingerprint, ws_dir)
                verified_ok = live_fp == item.verified_workspace_fingerprint
            else:
                verified_ok = False
        if not verified_ok:
            agent._settled_inline_screen_in_turn = False
            agent.step_next_state = None

    def _pending_directions_count(self) -> int:
        """Count queued plus unbound-slot-claimed operator/Coordinator directions."""
        claimed_unbound = sum(
            1 for s in self.slots if s.active_item_id is None and bool(s.suggested_direction)
        )
        return len(self.workflow.checkpoint.requested_directions) + claimed_unbound

    def _slot_has_saved_inbox(self, slot: ExplorerSlot) -> bool:
        """Return whether `EXPLORERS_WORKGROUP_NAME.saved_inboxes` holds unread mail for `slot`."""
        group = self.workflow.workgroups.workgroups_by_name.get(EXPLORERS_WORKGROUP_NAME)
        if group is None or not group.saved_inboxes:
            return False
        expected_name = (
            slot.agent.agent_name
            if slot.agent is not None
            else self.resolve_slot_seat_name(slot.slot_index, slot.saved_agent_name)
        )
        return group.has_saved_inbox_for(
            expected_name,
            role_prefix="explorer",
            extra_reserved_names=self.workflow.saved_workgroup_member_names(
                EXPLORERS_WORKGROUP_NAME
            ),
        )

    def _resolve_preferred_scratch_parent(
        self,
        continuation_parent_id: str | None,
        pool_items_all: list[ExplorationItem],
    ) -> str | None:
        continuation_mature: ExplorationItem | None = None
        if continuation_parent_id:
            with suppress(FileNotFoundError):
                cont = self.workflow.exploration_pool.get(continuation_parent_id)
                if cont.status == "mature":
                    continuation_mature = cont
        anchors = select_starting_anchor_entries(
            self.workflow.exploration_pool,
            pool_items_all,
            continuation_mature=continuation_mature,
        )
        return anchors[0]["exploration_id"] if anchors else None

    async def _ensure_select_direction_scratch_workspace(
        self,
        slot: ExplorerSlot,
        pool_items_all: list[ExplorationItem],
    ) -> None:
        """Provision `<workspaces>/.select-slot-<idx>` from `slot`'s top `mature` anchor for `<15s` probes."""
        if slot.state != ExplorerStep.SELECT_DIRECTION or slot.active_item_id is not None:
            await self.release_slot_scratch_workspace(slot)
            return
        preferred_parent = await asyncio.to_thread(
            self._resolve_preferred_scratch_parent,
            slot.continuation_parent_id,
            pool_items_all,
        )
        if not preferred_parent:
            return
        if (
            slot.scratch_workspace_path
            and slot.scratch_parent_id == preferred_parent
            and Path(slot.scratch_workspace_path).is_dir()
        ):
            return
        await self.release_slot_scratch_workspace(slot)
        scratch_ws = (
            self.workflow.workspaces_directory / f".select-slot-{slot.slot_index}"
        ).resolve()
        register_active_switch_temp_path(scratch_ws)
        if scratch_ws.exists():
            await asyncio.to_thread(remove_provisioned_workspace, scratch_ws)
        ok = await asyncio.to_thread(
            provision_workspace_from_parent,
            self.workflow.exploration_pool,
            preferred_parent,
            scratch_ws,
        )
        if ok and scratch_ws.is_dir():
            slot.scratch_workspace_path = str(scratch_ws)
            slot.scratch_parent_id = preferred_parent
        else:
            unregister_active_switch_temp_path(scratch_ws)

    def _resolve_unbound_kick_target(
        self,
        slot: ExplorerSlot,
        requested: ExplorerStep | None,
        *,
        claim_study_owner: bool = False,
    ) -> ExplorerStep:
        """Resolve a baseline- and single-writer-safe target step after retiring an unbound slot."""
        if requested == ExplorerStep.STUDY_PRIMARY:
            if self.primary_study_owner_slot in (None, slot.slot_index):
                if claim_study_owner:
                    self.primary_study_owner_slot = slot.slot_index
                    slot.study_mode = "self_requested"
                return ExplorerStep.STUDY_PRIMARY
            return self.default_reset_origin()
        if not self.workflow.has_baseline_item():
            return (
                requested
                if requested in (ExplorerStep.ADOPT_REFERENCE, ExplorerStep.PREPARE_BASELINE)
                else self.default_reset_origin()
            )
        return ExplorerStep.SELECT_DIRECTION

    def _resolve_effective_slot_step(self, slot: ExplorerSlot) -> ExplorerStep:
        """Return a state-invariant-consistent `ExplorerStep` for `slot` without mutating it.

        Prevents split-brain serialization or recovery whenever a mid-turn settlement tool clears
        `slot.active_item_id` (or commits `#0`) before `run_slot_loop` applies `agent.step_next_state`.
        """
        step = slot.state
        if slot.active_item_id is not None:
            return step
        pending_next = slot.agent.step_next_state if slot.agent is not None else None
        if step.requires_active_item:
            if (
                pending_next is not None
                and not pending_next.requires_active_item
                and (
                    pending_next != ExplorerStep.STUDY_PRIMARY
                    or self.primary_study_owner_slot == slot.slot_index
                )
                and (
                    pending_next
                    not in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE)
                    or not self.workflow.has_baseline_item()
                )
            ):
                return pending_next
            if self.primary_study_owner_slot == slot.slot_index:
                return ExplorerStep.STUDY_PRIMARY
            return ExplorerStep.SELECT_DIRECTION
        if (
            step in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE)
            and self.workflow.has_baseline_item()
        ):
            if self.primary_study_owner_slot == slot.slot_index:
                return ExplorerStep.STUDY_PRIMARY
            return ExplorerStep.SELECT_DIRECTION
        return step

    def _sync_foundation_owner_claims(
        self,
        slot: ExplorerSlot,
        target: ExplorerStep,
    ) -> None:
        """Align single-writer study and baseline ownership markers after a slot transition."""
        if target == ExplorerStep.STUDY_PRIMARY:
            if self.primary_study_owner_slot in (None, slot.slot_index):
                self.primary_study_owner_slot = slot.slot_index
        elif self.primary_study_owner_slot == slot.slot_index:
            self.primary_study_owner_slot = None
        if target in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE):
            if self.baseline_claim_owner_slot in (None, slot.slot_index):
                self.baseline_claim_owner_slot = slot.slot_index
        elif self.baseline_claim_owner_slot == slot.slot_index:
            self.baseline_claim_owner_slot = None
