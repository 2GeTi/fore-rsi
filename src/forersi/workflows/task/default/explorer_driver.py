# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Table-driven `EXPLORER_STATE_GRAPH` slot executor, dynamic elastic scaling, and Option-A respawn."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name, find_saved_member_harnesses
from forersi.agent_runtimes.saved_transcript import (
    discover_saved_members,
    list_saved_member_transcript_files,
)
from forersi.config import WorkflowConfig
from forersi.reporting import (
    BASELINE_ID,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from forersi.reporting.frontier_lineage import rank_mature_frontier_nodes
from forersi.utils.prompt_renderer import format_human_catalog_summary, merge_prompts
from forersi.workflow_runtimes.agent_scheduler import ModelSettings, infer_model_family
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
)
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
    compute_settled_since_primary_advance,
    count_trailing_closed_door_candidates,
    find_unabsorbed_adoptable_nodes,
    format_synthesis_cadence_summary,
    is_zero_hardware_local_retirement,
    measure_self_retire_escalation,
    summarize_evaluation_turnaround_telemetry,
)
from forersi.workflow_runtimes.metric_comparisons import (
    format_node_expectation_reconciliation,
    format_recorded_measurement_comparisons,
)
from forersi.workflow_runtimes.pool_handoff import (
    collect_recent_dead_end_autopsies,
)
from forersi.workflow_runtimes.seat_heritage import persist_rotation_seat_heritage
from forersi.workflow_runtimes.session_monitor import (
    count_settled_candidates_behind_external_reference,
    read_active_explorer_slot_count,
)
from forersi.workflow_runtimes.shared_docs import (
    CODEBASE_HOTSPOTS_FILENAME,
    extract_target_profile_top_bottleneck,
    probe_network_reachability,
)
from forersi.workflow_runtimes.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.task_pool_workflow import (
    operator_intent_digest,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.task_state import (
    DEFAULT_IMPASSE_RESTUDY_STREAK,
    TaskStop,
    read_no_external_benchmarks_confirmed,
    read_reference_landmarks,
    record_checker_falsified_landmarks,
)
from forersi.workflow_runtimes.telemetry_header import extract_dead_end_triples
from forersi.workflow_runtimes.turn1_briefing import (
    DeadEndAutopsy,
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
    build_default_boundary_briefing,
    check_boundary_rotation_due,
    clear_pending_turn1_briefing,
    retire_agent_onto_successor_seat,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentStepSubmissionError,
    AgentTransientTurnError,
    AgentTurnError,
    MemberTurnFaultGuard,
    is_closed_runtime_turn_race,
    is_conversation_local_turn_fault,
    isolate_local_worker_fault,
)
from forersi.workflow_runtimes.working_register import append_working_register_reminder
from forersi.workflow_runtimes.workspace_change_ledger import collect_workspace_numstat_lines
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
    is_populated_checkout_directory,
)
from forersi.workflow_runtimes.workspace_reclamation import (
    archive_pool_item_workspace,
    resolve_parent_checkout_source,
)
from forersi.workflows.principles import resolve_principle_paths
from forersi.workflows.sidecar.checker.checker import (
    PublicationCandidateSpec,
)

from .checkpoint import EXPLORERS_WORKGROUP_NAME, ExplorerSlotCheckpoint
from .experiment_timing import calibrate_experiment_duration_estimate
from .state_machine import (
    EXPLORER_STATE_GRAPH,
    ExplorerSlot,
    ExplorerStep,
    compute_desired_active_explorers,
)
from .tools import ExplorerAgent

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ExplorerPoolDriver",
]

ARTIFACTS_DIR_NAME = "artifacts"
IMPASSE_RESTUDY_STREAK = DEFAULT_IMPASSE_RESTUDY_STREAK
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
        self._slot_locks: dict[int, asyncio.Lock] = {}
        self._checker_faulted_nodes: set[str] = set()

    def _slot_lock(self, slot_index: int) -> asyncio.Lock:
        """Return the per-slot agent lifecycle lock so one waiting slot never blocks peer retirements."""
        return self._slot_locks.setdefault(slot_index, asyncio.Lock())

    async def run_slot_loop(self, slot: ExplorerSlot, workspace_id: str) -> None:
        """Drive `slot` across `EXPLORER_STATE_GRAPH` with elastic zero-token sleep and clean kick resets.

        Called by `TaskDefaultWorkflow.run_workflow` as one background coroutine per `ExplorerSlot`.
        Persists `checkpoint.json` on every validated `EXPLORER_STATE_GRAPH` step transition, retires
        poisoned in-flight nodes on `AgentKickedTurnError`, and fails over onto backup quota on
        `AgentQuotaExhaustedError`.

        Slot step loop:
            claim_foundation_state_if_needed() + desired_active_slots()
                +-- [removed model family on non-AWAIT_EXPERIMENT node] --> deterministic host retirement
                +-- [above desired cap / awaiting single-writer / yielding / parked] --> 0-token event wait
                +-- [AWAIT_EXPERIMENT] --> wait_until_measured() --> CONCLUDE | IMPLEMENT (bounced) | SELECT
                +-- [BLIND_CHECK] --> Checker review --> mature | 1-shot prose fix | Option-A kick respawn
                +-> render_slot_step_prompt() --> agent.request_submission() --> validate_transition()
        """
        fault_guard = MemberTurnFaultGuard()

        while not self.workflow.should_stop_execution():
            if slot not in self.slots:
                return
            # Capture the wake event before any await (including sidebar pane sync on sleep).
            wake = self._slot_wake
            locked_family = self._locked_slot_model_family(slot)
            if (
                slot.active_item_id is not None
                and slot.state != ExplorerStep.AWAIT_EXPERIMENT
                and locked_family is not None
                and not self.workflow.agent_scheduler.has_configured_role_family(
                    ExplorerAgent,
                    locked_family,
                )
            ):
                await self._settle_removed_family_slot(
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
            if family_quota_blocked and not self._session_has_other_live_progress(slot):
                reason = self.workflow.agent_scheduler._describe_role_exhaustion(
                    ExplorerAgent,
                    required_family=locked_family,
                )
                raise AgentQuotaExhaustedError(
                    f"Explorer slot #{slot.slot_index} bound to #{slot.active_item_id} has no "
                    f"healthy quota in locked model family {locked_family!r}: {reason}"
                )
            is_yielding_to_bound_overflow = (
                slot.active_item_id is None and self._should_yield_seat_to_bound_overflow(slot)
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
                if slot.active_item_id is None and self._return_direction(slot):
                    self.workflow.save_checkpoint()
                    self.wake_all(reconsider_parked=False)
                is_unbound_overflow_slot = (
                    slot.active_item_id is None
                    and slot.slot_index >= self.workflow.authorized_explorer_slots()
                    and self.primary_study_owner_slot != slot.slot_index
                    and self.baseline_claim_owner_slot != slot.slot_index
                )
                if slot.agent is not None and (
                    is_unbound_overflow_slot
                    or is_yielding_to_bound_overflow
                    or self.workflow.agent_scheduler.is_agent_over_quota(slot.agent)
                ):
                    async with self._slot_lock(slot.slot_index):
                        if is_unbound_overflow_slot and slot.agent is not None:
                            await self._discard_idle_slot_agent(slot, clear_saved_name=True)
                        elif (
                            is_yielding_to_bound_overflow
                            and slot.agent is not None
                            and self._should_yield_seat_to_bound_overflow(slot)
                        ):
                            await self._yield_idle_slot_agent_preserving_identity(slot)
                        else:
                            await self._retire_slot_agent_if_over_quota(slot)
                if (
                    is_unbound_overflow_slot
                    and slot.agent is None
                    and self.slots
                    and self.slots[-1] is slot
                ):
                    self.slots.pop()
                    self._slot_tasks.pop(slot.slot_index, None)
                    self._slot_locks.pop(slot.slot_index, None)
                    self._trim_idle_slots(self.workflow.authorized_explorer_slots())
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
                assert slot.active_item_id is not None
                if slot.agent is not None:
                    slot.agent.step_next_state = None
                    family_removed = (
                        locked_family is not None
                        and not self.workflow.agent_scheduler.has_configured_role_family(
                            ExplorerAgent,
                            locked_family,
                        )
                    )
                    if (
                        family_removed
                        or self._should_yield_seat_to_bound_overflow(slot)
                        or self.workflow.agent_scheduler.is_agent_over_quota(slot.agent)
                    ):
                        async with self._slot_lock(slot.slot_index):
                            if slot.agent is not None and family_removed:
                                await self._discard_idle_slot_agent(slot, clear_saved_name=False)
                            elif (
                                slot.agent is not None
                                and self._should_yield_seat_to_bound_overflow(slot)
                            ):
                                await self._yield_idle_slot_agent_preserving_identity(slot)
                            elif slot.agent is not None:
                                await self._retire_slot_agent_if_over_quota(slot)
                    if slot.agent is not None:
                        expected_wait = self._estimate_slot_experiment_wait_seconds(slot)
                        if expected_wait > 0.0:
                            await self._rotate_slot_agent_if_needed(
                                slot,
                                slot.agent,
                                expected_wait_seconds=expected_wait,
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
                watched_item_id = slot.active_item_id
                assert watched_item_id is not None
                await self.workflow.experiments.wait_until_measured(watched_item_id)
                if self.workflow.should_stop_execution():
                    return
                if (
                    slot.state != ExplorerStep.AWAIT_EXPERIMENT
                    or slot.active_item_id != watched_item_id
                ):
                    if slot.agent is not None:
                        await self._rotate_slot_agent_if_needed(slot, slot.agent)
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
                    await self._rotate_slot_agent_if_needed(
                        slot,
                        slot.agent,
                        at_node_boundary=(
                            slot.active_item_id is None
                            and slot.state == ExplorerStep.SELECT_DIRECTION
                        ),
                    )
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
                agent = await self.ensure_slot_agent(slot, workspace_id)
                if (
                    slot.state == ExplorerStep.SELECT_DIRECTION
                    and slot.active_item_id is None
                    and agent.needs_boundary_seat_account_switch()
                ):
                    if (
                        agent.agent_runtime.has_saved_conversation()
                        and await self._rotate_slot_agent_if_needed(
                            slot,
                            agent,
                            at_node_boundary=True,
                        )
                    ):
                        agent = await self.ensure_slot_agent(slot, workspace_id)
                    await agent.apply_pending_seat_account_switch()
            except AgentQuotaExhaustedError as quota_err:
                startup_agent = (
                    quota_err.agent if isinstance(quota_err.agent, ExplorerAgent) else None
                )
                if startup_agent is not None:
                    await self.handle_explorer_quota_failover(
                        slot,
                        startup_agent,
                        quota_err,
                    )
                    continue
                locked_family = self._locked_slot_model_family(slot)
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
                if locked_family is not None and self._session_has_other_live_progress(slot):
                    continue
                raise
            agent.bound_slot = slot
            agent.step_next_state = None
            agent.step_completed_ready = False
            agent._inline_screen_rounds_in_turn = 0
            agent._settled_inline_screen_in_turn = False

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
                await self.execute_blind_check_step(slot, agent)
                self.workflow.save_checkpoint()
                self.workflow.publish_agent_states()
                await self._rotate_slot_agent_if_needed(
                    slot,
                    agent,
                    at_node_boundary=(
                        slot.active_item_id is None and slot.state == ExplorerStep.SELECT_DIRECTION
                    ),
                )
                continue

            spec = EXPLORER_STATE_GRAPH.get(slot.state)
            assert spec.template is not None
            agent.refresh_system_prompt(exploration_id=slot.active_item_id)
            # Only a runnable slot reaches this point. Claim the next turn before prompt I/O
            # gives the previous turn's idle callback a chance to tear down its daemon.
            try:
                if (
                    agent.state == AgentState.SLEEPING
                    and not agent.pending_tool_refresh
                    and agent.agent_runtime.can_reuse_headless_turn()
                ):
                    await agent.set_state(AgentState.QUEUED)
                prompt = await self.build_slot_step_prompt(
                    slot,
                    agent,
                    template=spec.template,
                )
                if (
                    slot.agent is not agent
                    or agent.agent_runtime.closed
                    or agent.state in (AgentState.RETIRED, AgentState.FAILED)
                ):
                    if slot.agent is agent:
                        slot.agent = None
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
                                "Your checkout has unmeasured edits after the latest inline "
                                "fast-screen (or `implement_and_probe` is not yet settled): "
                                "evaluate or fix the current checkout via `submit_exploration_update`, "
                                "promote an unchanged verified winner via "
                                "`submit_exploration_update(..., evaluation_mode='full')`, revert "
                                "unmeasured edits, or retire cleanly via "
                                "`submit_exploration_update(..., has_experiment=False, "
                                "disproof_summary=...)` without repeating your prose."
                            )
                            if slot.state == ExplorerStep.IMPLEMENT_AND_PROBE
                            else (
                                f"Your visible analysis is already in context: call one of "
                                f"{', '.join(f'`{t}`' for t in sorted(spec.exit_tools))} directly now "
                                f"to complete `{slot.state}` without repeating your prose."
                            )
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
                was_study = slot.state == ExplorerStep.STUDY_PRIMARY
                was_adopt_ref = slot.state == ExplorerStep.ADOPT_REFERENCE
                slot.state = next_state
                if (
                    slot.active_item_id is not None
                    or slot.no_viable_direction_parked
                    or (was_adopt_ref and self.workflow.has_baseline_item())
                ):
                    slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
                if next_state in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE):
                    self.baseline_claim_owner_slot = slot.slot_index
                if (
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
                    await self.handle_explorer_quota_failover(
                        slot,
                        agent,
                        post_quota_err,
                    )
                    continue
                if next_state != ExplorerStep.BLIND_CHECK:
                    await self._rotate_slot_agent_if_needed(
                        slot,
                        agent,
                        at_node_boundary=(
                            slot.active_item_id is None
                            and next_state == ExplorerStep.SELECT_DIRECTION
                        ),
                    )

            except AgentKickedTurnError as kick:
                fault_guard.reset()
                self.apply_in_flight_kick_reset(slot, kick)
                slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
                if slot.state == ExplorerStep.STUDY_PRIMARY:
                    if self.primary_study_owner_slot in (None, slot.slot_index):
                        self.primary_study_owner_slot = slot.slot_index
                elif self.primary_study_owner_slot == slot.slot_index:
                    self.primary_study_owner_slot = None
                if slot.state in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE):
                    if self.baseline_claim_owner_slot in (None, slot.slot_index):
                        self.baseline_claim_owner_slot = slot.slot_index
                elif self.baseline_claim_owner_slot == slot.slot_index:
                    self.baseline_claim_owner_slot = None
                self.workflow.save_checkpoint()
            except AgentTransientTurnError as transient_err:
                if fault_guard.should_backoff_transient(
                    max_attempts=self.workflow.config.max_attempts
                ):
                    await asyncio.sleep(1.0)
                    continue
                if not is_conversation_local_turn_fault(
                    transient_err,
                    model_verified=agent.ensure_model_verified_from_history(),
                    include_exhausted_transient=True,
                ):
                    raise
                await self._isolate_slot_turn_fault(
                    slot,
                    agent,
                    transient_err,
                )
            except AgentQuotaExhaustedError as quota_err:
                await self.handle_explorer_quota_failover(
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
                await self._isolate_slot_turn_fault(
                    slot,
                    agent,
                    turn_err,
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
                if agent.state == AgentState.QUEUED:
                    await agent.set_state(agent.idle_state)

    # ------------------------------------------------------------------
    # Read-only slot scaling, focus snapshots, and step prompt assembly
    # ------------------------------------------------------------------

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

    def _pending_directions_count(self) -> int:
        """Count queued plus unbound-slot-claimed operator/Coordinator directions."""
        claimed_unbound = sum(
            1 for s in self.slots if s.active_item_id is None and bool(s.suggested_direction)
        )
        return len(self.workflow.checkpoint.requested_directions) + claimed_unbound

    def _return_direction(self, slot: ExplorerSlot) -> bool:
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

    def desired_active_slots(self) -> int:
        """Compute current dynamic active `Explorer` slot target (`1..authorized_max`)."""
        max_slots = self.workflow.authorized_explorer_slots()
        foundation_ready = self.is_foundation_ready()
        foundation_study = self.is_foundation_study_active()
        has_base = self.workflow.has_baseline_item()
        parallel_cold_start = max_slots >= 2 and (
            not self.workflow.reference_sessions
            or (has_base and self.workflow.target_profile_path.is_file())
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
            self._count_elastic_passive_waiting_slots(max_slots=max_slots, base_quota=base_quota)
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

    def _count_elastic_passive_waiting_slots(self, *, max_slots: int, base_quota: int) -> int:
        """Count externally waiting slots strictly within per-`(ExplorerAgent, settings)` elastic headroom."""
        total_headroom = max(0, max_slots - base_quota)
        if total_headroom <= 0:
            return 0
        scheduler = self.workflow.agent_scheduler
        role_quotas = scheduler.quotas.get(ExplorerAgent, {})
        if not role_quotas:
            return 0
        waiting_by_settings: Counter[ModelSettings] = Counter()
        for slot in self.slots:
            if not slot.is_waiting_externally:
                continue
            resolved: ModelSettings | None = None
            if slot.agent is not None:
                bound = scheduler.active_agents.get(slot.agent) or scheduler.dormant_agents.get(
                    slot.agent
                )
                if bound is not None:
                    resolved = bound[1]
                else:
                    cfg = slot.agent.agent_runtime.agent_config
                    resolved = (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
            if resolved is None:
                pref_settings, _ = self._resolve_slot_preferred_settings(slot)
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

    def resolve_slot_seat_name(
        self,
        slot_index: int,
        explicit_name: str | None = None,
    ) -> str:
        """Resolve the active or next non-retired `Explorer` seat name for `slot_index`."""
        group = self.workflow.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
        prefix = f"{EXPLORERS_WORKGROUP_NAME}/"
        for full_key, raw_paths in self.workflow.checkpoint.retired_records.items():
            if full_key.startswith(prefix) and full_key not in group.retired_records:
                group.retired_records[full_key] = tuple(Path(p) for p in raw_paths)
        clean_explicit = (explicit_name or "").strip()
        if clean_explicit and not group.is_member_retired(clean_explicit):
            return clean_explicit
        historical_names = tuple(
            ag_name
            for wg_name, ag_name in discover_saved_members(self.workflow.session_directory)
            if wg_name == EXPLORERS_WORKGROUP_NAME
        )
        if clean_explicit:
            return group.allocate_successor_member_name(
                clean_explicit,
                historical_names=historical_names,
            )
        return group.resolve_logical_seat_member_name(
            "explorer",
            slot_index + 1,
            historical_names=historical_names,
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
                    step_state=str(slot.state),
                    item_id=slot.active_item_id,
                    suggested_direction=(
                        slot.suggested_direction if slot.active_item_id is None else None
                    ),
                    prose_fix_used=slot.prose_fix_used,
                    dormant=not is_spawned,
                    no_viable_direction_parked=(
                        slot.no_viable_direction_parked and slot.active_item_id is None
                    ),
                    prenode_settled_at_elapsed=slot.prenode_settled_at_elapsed,
                )
            )
        return out

    def _render_slot_step_body(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        *,
        template: str,
        pool_items_all: list[ExplorationItem],
    ) -> tuple[str, list[str], Path | None, bool]:
        """Render `common/user.j2` + the active small-step `.j2` template body on the event loop."""
        rev = self.workflow.task.current_task
        assert rev is not None
        user_hdr = self.workflow.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": agent.workgroup.workgroup_name,
                "viewer_member": agent.get_full_name(),
            },
            exploration_id=slot.active_item_id,
        )
        register_reanchor_due = agent.reanchor_due
        compaction_reanchor_due = agent.compaction_reanchor_due
        reanchor_paths = [
            operator_intent_file_path(self.workflow.session_directory),
            *(
                [self.workflow.reference_landmarks_path]
                if self.workflow.reference_landmarks_path.is_file()
                else []
            ),
            *resolve_principle_paths(("eval", "oversight", "code_style")),
        ]
        hotspots_candidate = self.workflow.shared_directory / CODEBASE_HOTSPOTS_FILENAME
        agent.dispatched_step_turns += 1
        ctx: dict[str, Any] = {
            "feedback": slot.feedback,
            "member_specialty": agent.specialty,
            "mounted_skills": agent.mounted_skills(),
            **agent.seat_prompt_knowledge_context(self.workflow.knowledge_store),
            "comparison_catalog": self.workflow.comparison_catalog_summary(),
            "codebase_hotspots_path": (
                hotspots_candidate if hotspots_candidate.is_file() else None
            ),
            "compaction_reanchor_due": compaction_reanchor_due,
            "principle_reanchor_paths": reanchor_paths,
        }

        if slot.state == ExplorerStep.STUDY_PRIMARY:
            reachability = (
                self.workflow.checkpoint.network_reachability or probe_network_reachability()
            )
            self.workflow.checkpoint.network_reachability = reachability
            ctx.update(
                {
                    "study_mode": slot.study_mode or "cold_start",
                    "study_rounds": self.workflow.checkpoint.study_rounds,
                    "literature_dir": self.workflow.shared_cache.literature_dir,
                    "network_reachability": reachability,
                    "tool": "complete_primary_study",
                }
            )
        elif slot.state in (ExplorerStep.ADOPT_REFERENCE, ExplorerStep.PREPARE_BASELINE):
            ctx.update(
                {
                    "can_adopt_references": bool(
                        self.workflow.reference_sessions and not self.workflow.has_baseline_item()
                    ),
                    "target_profile_exists": self.workflow.target_profile_path.is_file(),
                    "adoption_tool": "submit_reference_adoption",
                    "tool": "submit_exploration_item",
                }
            )
        elif slot.state == ExplorerStep.SELECT_DIRECTION:
            continuation_mature: ExplorationItem | None = None
            continuation_snapshot: ExplorationItem | None = None
            if slot.continuation_parent_id:
                with suppress(FileNotFoundError):
                    cont_item = self.workflow.exploration_pool.get(slot.continuation_parent_id)
                    if cont_item.status == "mature":
                        continuation_mature = cont_item
                    else:
                        continuation_snapshot = cont_item
            if continuation_snapshot is not None and continuation_snapshot.exploration_id:
                cdir = self.workflow.exploration_pool.item_directory(
                    continuation_snapshot.exploration_id,
                    continuation_snapshot.name,
                )
                ctx["continuation_snapshot_item"] = continuation_snapshot
                ctx["continuation_snapshot_record_path"] = (
                    cdir / continuation_snapshot.exploration_record_path
                )
            policy_now = self.workflow.effective_exploration_policy()
            items_by_id_now = {
                it.exploration_id: it for it in pool_items_all if it.exploration_id is not None
            }
            stagnant_now = compute_settled_since_primary_advance(
                pool_items_all,
                landmarks=read_reference_landmarks(self.workflow.session_directory),
            )
            ctx.update(
                {
                    "starting_anchors": _select_starting_anchor_entries(
                        self.workflow.exploration_pool,
                        pool_items_all,
                        continuation_mature=continuation_mature,
                    ),
                    "peer_slot_activities": _collect_peer_slot_activities(
                        self.slots,
                        pool_items_all,
                        viewer_slot_index=slot.slot_index,
                    ),
                    "synthesis_cadence_summary": format_synthesis_cadence_summary(
                        pool_items_all,
                        max_inflight_merges=policy_now.max_inflight_syntheses,
                        min_non_merge_spacing=policy_now.min_non_merge_nodes_between_syntheses,
                    ),
                    "eval_turnaround_summary": summarize_evaluation_turnaround_telemetry(
                        pool_items_all
                    ),
                    "top_bottleneck_summary": extract_target_profile_top_bottleneck(
                        self.workflow.shared_directory,
                        max_chars=240,
                    ),
                    "dead_end_triples": extract_dead_end_triples(
                        pool_items_all,
                        items_by_id_now,
                        limit=5,
                    ),
                    "suggested_direction": slot.suggested_direction,
                    "settled_since_primary_advance": stagnant_now,
                    "tool": "submit_exploration_item",
                    "study_tool": "request_primary_study",
                }
            )
        elif slot.state in (ExplorerStep.IMPLEMENT_AND_PROBE, ExplorerStep.CONCLUDE_EXPLORATION):
            assert slot.active_item_id is not None
            if (
                slot.state == ExplorerStep.CONCLUDE_EXPLORATION
                and slot.active_item_id == BASELINE_ID
                and self.workflow.checkpoint.baseline_measured_profile_sha256 is None
            ):
                self.workflow.record_baseline_measured_profile_digest()
            item = self.workflow.exploration_pool.get(slot.active_item_id)
            if (
                slot.state == ExplorerStep.IMPLEMENT_AND_PROBE
                and slot.active_item_id != BASELINE_ID
                and not item.prior_stage_evaluations
                and not item.experiment_result
            ):
                ctx["active_peer_summaries"] = [
                    f"`#{peer.exploration_id}` {peer.name} ({peer.status})"
                    for peer in pool_items_all
                    if peer.exploration_id not in (None, BASELINE_ID, slot.active_item_id)
                    and peer.status in ACTIVE_EXPLORATION_STATUSES
                ]
            item_dir = self.workflow.exploration_pool.item_directory(slot.active_item_id, item.name)
            parent_ws: list[tuple[str, str]] = []
            for pid in item.parent_exploration_ids:
                with suppress(FileNotFoundError):
                    p_it = self.workflow.exploration_pool.get(pid)
                    if p_it.code_workspace_path and Path(p_it.code_workspace_path).is_dir():
                        parent_ws.append((pid, p_it.code_workspace_path))
            reachability = (
                self.workflow.checkpoint.network_reachability or probe_network_reachability()
            )
            self.workflow.checkpoint.network_reachability = reachability
            primary_parent_id = (
                item.parent_exploration_ids[0] if item.parent_exploration_ids else None
            )
            primary_parent_fallback = bool(
                primary_parent_id
                and item.provisioned_from_parent_id
                and item.provisioned_from_parent_id != primary_parent_id
            )
            report_md_candidate = item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME
            recorded_measurement_lines: list[str] = []
            expectation_reconciliation_lines: list[str] = []
            if slot.state == ExplorerStep.CONCLUDE_EXPLORATION and item.measurements:
                items_by_id = {
                    it.exploration_id: it for it in pool_items_all if it.exploration_id is not None
                }
                base_idx, m_groups = group_measurements(pool_items_all)
                baselines_by_key = {
                    k: comparison_baseline(obs, base_idx)
                    for k, obs in comparable_groups(pool_items_all, m_groups).items()
                }
                m_rows, align_notes = format_recorded_measurement_comparisons(
                    item,
                    items_by_id,
                    baselines_by_key,
                    read_reference_landmarks(self.workflow.session_directory),
                )
                recorded_measurement_lines = [*m_rows, *align_notes]
                expectation_reconciliation_lines = format_node_expectation_reconciliation(
                    item,
                    items_by_id,
                    baselines_by_key,
                )
            ctx.update(
                {
                    "exploration_item": item,
                    "exploration_record_path": item_dir / item.exploration_record_path,
                    "artifacts_directory": item_dir / ARTIFACTS_DIR_NAME,
                    "experiment_report_json_path": item_dir / EXPERIMENT_REPORT_FILENAME,
                    "experiment_report_markdown_path": (
                        report_md_candidate if report_md_candidate.is_file() else None
                    ),
                    "recorded_measurement_lines": recorded_measurement_lines,
                    "expectation_reconciliation_lines": expectation_reconciliation_lines,
                    "eval_turnaround_summary": summarize_evaluation_turnaround_telemetry(
                        pool_items_all
                    ),
                    "network_reachability": reachability,
                    "parent_workspaces": parent_ws,
                    "parent_workspace_path": parent_ws[0][1] if parent_ws else None,
                    "primary_parent_id": primary_parent_id,
                    "primary_parent_fallback": primary_parent_fallback,
                    "provisioned_from_parent_id": item.provisioned_from_parent_id,
                    "calibrate_target_profile": (
                        slot.active_item_id == BASELINE_ID
                        and not self.workflow.checkpoint.target_profile_baseline_calibrated
                        and self.primary_study_owner_slot in (None, slot.slot_index)
                    ),
                    "inline_fast_screen_available": (
                        slot.state == ExplorerStep.IMPLEMENT_AND_PROBE
                        and slot.active_item_id != BASELINE_ID
                        and self.workflow.experiments.deterministic.can_run_inline_fast_screen(
                            slot.active_item_id,
                            required_units=item.required_units,
                        )
                    ),
                    "tool": (
                        "submit_exploration_update"
                        if slot.state == ExplorerStep.IMPLEMENT_AND_PROBE
                        else "submit_next_action"
                    ),
                }
            )

        body = self.workflow.render_role_prompt(
            template,
            ctx,
            exploration_id=slot.active_item_id,
        )
        merged = merge_prompts([user_hdr, body])
        active_ws: Path | None = None
        slot_rows: list[str] = [
            f"- Slot #{slot.slot_index}: step=`{slot.state}`, active_node=`{slot.active_item_id or 'none'}`"
        ]
        if slot.active_item_id:
            with suppress(FileNotFoundError):
                active_node = self.workflow.exploration_pool.get(slot.active_item_id)
                if (
                    active_node.code_workspace_path
                    and Path(active_node.code_workspace_path).is_dir()
                ):
                    active_ws = Path(active_node.code_workspace_path).resolve()
                slot_rows.append(
                    f"- Active node `#{slot.active_item_id}` (`{active_node.name}`): "
                    f"parents={list(active_node.parent_exploration_ids)}, "
                    f"provisioned_base=`#{active_node.provisioned_from_parent_id or 'root'}`, "
                    f"workspace=`{active_node.code_workspace_path}`"
                )
        if slot.suggested_direction:
            slot_rows.append(f"- Queued requested direction: {slot.suggested_direction}")
        if slot.feedback:
            slot_rows.append(f"- Active step feedback: {slot.feedback}")
        return merged, slot_rows, active_ws, register_reanchor_due

    def render_slot_step_prompt(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        *,
        template: str,
    ) -> str:
        """Render `common/user.j2` + the active small-step `.j2` template with exact disk paths."""
        pool_items_all = self.workflow.exploration_pool.list()
        merged, slot_rows, active_ws, compaction_reanchor_due = self._render_slot_step_body(
            slot,
            agent,
            template=template,
            pool_items_all=pool_items_all,
        )
        return append_working_register_reminder(
            merged,
            self.workflow.session_directory,
            active_step=str(slot.state),
            active_member=agent.get_full_name(),
            compaction_events=agent.observed_compaction_events,
            compaction_reanchor_due=compaction_reanchor_due,
            dynamic_sections=(("Active Explorer Slot State & Invariants", slot_rows),),
            active_workspace=active_ws,
            default_topics=("eval", "oversight", "code_style"),
            items=tuple(pool_items_all),
        )

    async def build_slot_step_prompt(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        *,
        template: str,
    ) -> str:
        """Assemble the active step prompt while offloading disk scans and network probes off the event loop."""
        if not self.workflow.checkpoint.network_reachability and slot.state in (
            ExplorerStep.STUDY_PRIMARY,
            ExplorerStep.IMPLEMENT_AND_PROBE,
            ExplorerStep.CONCLUDE_EXPLORATION,
        ):
            self.workflow.checkpoint.network_reachability = await asyncio.to_thread(
                probe_network_reachability
            )
        pool_items_all = self.workflow.exploration_pool.list()
        items_snapshot = tuple(pool_items_all)
        merged, slot_rows, active_ws, compaction_reanchor_due = self._render_slot_step_body(
            slot,
            agent,
            template=template,
            pool_items_all=pool_items_all,
        )
        return await asyncio.to_thread(
            append_working_register_reminder,
            merged,
            self.workflow.session_directory,
            active_step=str(slot.state),
            active_member=agent.get_full_name(),
            compaction_events=agent.observed_compaction_events,
            compaction_reanchor_due=compaction_reanchor_due,
            dynamic_sections=(("Active Explorer Slot State & Invariants", tuple(slot_rows)),),
            active_workspace=active_ws,
            default_topics=("eval", "oversight", "code_style"),
            items=items_snapshot,
        )

    def build_slot_depoisoned_briefing(
        self,
        slot: ExplorerSlot,
        *,
        reason: str,
        latest_autopsy: DeadEndAutopsy | None = None,
        latest_candidate_key: tuple[str, str] | None = None,
    ) -> Turn1Briefing:
        """Synthesize a four-section `Turn1Briefing` grounded in Stigmergy disk excerpts."""
        _ = slot
        wf = self.workflow
        facts: list[VerifiedFact] = []
        rev = wf.task.current_task
        intent_path = operator_intent_file_path(wf.session_directory)
        intent_exists = intent_path.is_file()
        if rev is not None:
            sub = rev.task_submission
            goal_line = (
                f"Active task revision r{rev.revision_number} (`{rev.revision_file_path.resolve()}`; "
                f"full goal and constraints in `{intent_path.resolve()}`)"
                if intent_exists
                else f"Task goal: {sub.goal.strip()}"
            )
            facts.append(
                VerifiedFact(
                    source=str(rev.revision_file_path.resolve()),
                    fact=(
                        f"{goal_line}\n"
                        f"Workspaces root: `{wf.workspaces_directory.resolve()}` | "
                        f"Shared directory: `{wf.shared_directory.resolve()}` | "
                        f"Shared cache: `{wf.shared_cache.root.resolve()}`"
                    ),
                )
            )
        facts.append(
            VerifiedFact(
                source=str(wf.shared_cache.root.resolve()),
                fact=(
                    f"Shared literature cache: `{wf.shared_cache.literature_dir.resolve()}` | "
                    f"Shared external repos cache: `{wf.shared_cache.repos_dir.resolve()}`"
                ),
            )
        )
        archive_root = (
            wf.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "reference_shared_archive"
        )
        if archive_root.is_dir():
            archived_names = sorted(p.name for p in archive_root.iterdir() if p.is_dir())
            if archived_names:
                facts.append(
                    VerifiedFact(
                        source=str(archive_root.resolve()),
                        fact=(
                            "Read-only archive of prior `--reference` `shared/` scripts & history: "
                            f"`{archive_root.resolve()}` ({', '.join(archived_names)})"
                        ),
                    )
                )
        if intent_exists:
            digest = operator_intent_digest(intent_path)
            size_bytes = 0
            with suppress(OSError):
                size_bytes = intent_path.stat().st_size
            facts.append(
                VerifiedFact(
                    source=str(intent_path.resolve()),
                    fact=(
                        f"Task requirements & user notes (`shared/operator_intent.md`, "
                        f"sha256=`{digest}`, {size_bytes:,} bytes). Read `{intent_path.resolve()}` "
                        "in full on Turn 1 before selecting or implementing a direction."
                    ),
                )
            )
        for doc_path, label, limit in (
            (
                wf.target_profile_path,
                "Calibrated bottleneck model & fast probes (`target_profile.md`)",
                2800,
            ),
            (
                wf.knowledge_store.session_index_path,
                "Session empirical knowledge index (`knowledge/index.md`)",
                2000,
            ),
            (
                wf.reference_landmarks_path,
                "Calibrated external reference landmarks (`reference_landmarks.json`)",
                1600,
            ),
            (
                wf.runbook_path,
                "Verified hardware units, locks & canonical commands (`experiment_runbook.md`)",
                2400,
            ),
            (
                wf.frontier_brief_path,
                "Live `#0` vs `mature` frontier scoreboard (`frontier_brief.md`)",
                2200,
            ),
        ):
            if excerpt := read_bounded_excerpt(doc_path, max_chars=limit):
                facts.append(
                    VerifiedFact(
                        source=str(doc_path.resolve()),
                        fact=f"{label}:\n{excerpt}",
                    )
                )
        if catalog := wf.comparison_catalog_summary():
            facts.append(
                VerifiedFact(
                    source=str(wf.exploration_pool.database_path.resolve()),
                    fact=(
                        "Verified `#0` vs strongest frontier measurements: "
                        f"{format_human_catalog_summary(catalog)[:1800]}"
                    ),
                )
            )
        dead_ends = collect_recent_dead_end_autopsies(
            wf.exploration_pool.list(),
            max_entries=6,
            latest_autopsy=latest_autopsy,
            latest_candidate_key=latest_candidate_key,
            patch_path_resolver=lambda it: (
                wf.exploration_pool.item_file(it.exploration_id, "workspace.patch", name=it.name)
                if it.exploration_id is not None
                else None
            ),
        )
        stops = list(rev.task_submission.constraints.stop_conditions) if rev is not None else []
        return Turn1Briefing(
            kind="kick",
            attribution_categories=("stochastic_worker_drift",),
            clarified_stage_goal=(
                "Run a `<15s` read-only feasibility/call-chain probe against the chosen parent "
                "checkout when applicable, then register and validate one cohesive, independently "
                "falsifiable mechanism hypothesis (or orthogonal synthesis / `adopted_conditions=[]` "
                "stepping stone) grounded in primary sources and `target_profile.md`."
            ),
            applicable_principles=(
                "Inspect firsthand raw content beyond `git diff` (`git diff` only locates changed files; read complete post-edit target source modules plus upstream callers and downstream consumers end to end, complete rendered prompts/docs, and raw `artifacts/` step-by-step or sample-by-sample behavior distributions and raw execution logs rather than diff hunks, summaries, or counters), and re-read relevant principle and code/doc style files in full.",
                "Stand on the strongest permissible external floor (`cache/repos/`, solvers, or reference assets) by reading full core modules to reproduce, warm-start, or absorb at parity before layering original mechanisms; on open problems with no external floor, redesign the dominant bottleneck rather than micro-tuning weak baselines.",
                "Separate wiring smoke checks from `<5-15s` bottleneck capability probes that test real headroom and intermediate physical observables on representative hard sub-problems; retire low-headroom or disproved premises immediately via `has_experiment=false, disproof_summary=...`.",
                "Train and optimize thoroughly along the convergence trajectory to the expected target level (stopping early only when the asymptote plateaus far below target), open raw `artifacts/` directly after every run to dissect behavior distributions and loss breakdowns, and keep single-owner deep modules free of shallow single-caller micro-helpers, wrapper glue, or newly added unit tests.",
            ),
            observed_defect_phenomena=(reason[:600],),
            verified_code_and_env_facts=tuple(facts),
            falsified_dead_ends=dead_ends,
            invariants_and_acceptance=(
                "Preserve 100% `#0` workload, dataset, precision, and invariant parity on all `valid` runs.",
                "Keep candidate checkouts free of scratch clutter and leave shared host dependencies/harnesses to `Experimenter`.",
                f"Whole-task stop conditions: {stops}",
            ),
        )

    # ------------------------------------------------------------------
    # Slot state transitions, blind Checker settlement, and failover
    # ------------------------------------------------------------------

    def restore_from_checkpoint(self) -> None:
        """Restore `ExplorerSlot` step positions and reconcile interrupted pool items."""
        saved_slots = list(self.workflow.checkpoint.explorer_pool_slots)
        self.slots = []
        self.primary_study_owner_slot = None
        self.baseline_claim_owner_slot = None
        claimed_items: set[str] = set()
        for idx, saved in enumerate(saved_slots):
            try:
                step = ExplorerStep(saved.step_state)
            except ValueError:
                step = ExplorerStep.SELECT_DIRECTION
            item_id = saved.item_id
            if item_id:
                try:
                    item = self.workflow.exploration_pool.get(item_id)
                    if item.status == "pending_confirmation":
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
            restored_study_mode = None
            if step == ExplorerStep.STUDY_PRIMARY and item_id is None:
                if self.primary_study_owner_slot is None:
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
            elif (
                step in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE)
                and item_id is None
                and not self.workflow.has_baseline_item()
            ):
                if self.baseline_claim_owner_slot is None:
                    self.baseline_claim_owner_slot = idx
                else:
                    step = ExplorerStep.SELECT_DIRECTION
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
                    prose_fix_used=saved.prose_fix_used,
                    prenode_settled_at_elapsed=saved.prenode_settled_at_elapsed,
                )
            )

        self._trim_idle_slots(self.workflow.authorized_explorer_slots())

        for item in self.workflow.exploration_pool.list():
            eid = item.exploration_id
            if not eid or eid in claimed_items:
                continue
            if item.status == "pending_confirmation":
                self.workflow.exploration_pool.update(eid, status="exploring")
                item = self.workflow.exploration_pool.get(eid)
            if item.status in ("exploring", "queued_for_experiment", "experimenting"):
                step = (
                    ExplorerStep.AWAIT_EXPERIMENT
                    if item.status in ("queued_for_experiment", "experimenting")
                    else (
                        ExplorerStep.CONCLUDE_EXPLORATION
                        if item.experiment_result
                        else ExplorerStep.IMPLEMENT_AND_PROBE
                    )
                )
                free_slot = next((s for s in self.slots if s.active_item_id is None), None)
                if free_slot is not None:
                    self._return_direction(free_slot)
                    free_slot.active_item_id = eid
                    free_slot.state = step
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

    def _trim_idle_slots(self, max_slots: int) -> None:
        """Trim unbound, agentless trailing overflow slots, archive saved transcripts, and return directions."""
        cap = max(1, int(max_slots))
        current_task: asyncio.Task[Any] | None = None
        with suppress(RuntimeError):
            current_task = asyncio.current_task()
        returned_any = False
        exp_group = self.workflow.workgroups.workgroups_by_name.get(EXPLORERS_WORKGROUP_NAME)
        while len(self.slots) > cap:
            tail = self.slots[-1]
            slot_lock = self._slot_locks.get(tail.slot_index)
            worker = self._slot_tasks.get(tail.slot_index)
            if (
                tail.active_item_id is not None
                or tail.agent is not None
                or (slot_lock is not None and slot_lock.locked())
                or (worker is not None and worker is current_task)
                or self.primary_study_owner_slot == tail.slot_index
                or self.baseline_claim_owner_slot == tail.slot_index
            ):
                break
            self.slots.pop()
            if tail.saved_agent_name:
                files = tuple(
                    list_saved_member_transcript_files(
                        self.workflow.session_directory,
                        EXPLORERS_WORKGROUP_NAME,
                        tail.saved_agent_name,
                    )
                )
                has_history = bool(files) or bool(
                    find_saved_member_harnesses(
                        self.workflow.session_directory,
                        EXPLORERS_WORKGROUP_NAME,
                        tail.saved_agent_name,
                    )
                )
                if has_history:
                    target_group = exp_group or self.workflow.workgroups.ensure(
                        EXPLORERS_WORKGROUP_NAME
                    )
                    exp_group = target_group
                    target_group.consume_saved_member_name(tail.saved_agent_name)
                    full_key = f"{EXPLORERS_WORKGROUP_NAME}/{tail.saved_agent_name}"
                    merged = tuple(
                        dict.fromkeys((*target_group.retired_records.get(full_key, ()), *files))
                    )
                    target_group.retired_records[full_key] = merged
                    self.workflow.checkpoint.retired_records[full_key] = [str(p) for p in merged]
                elif exp_group is not None:
                    exp_group.consume_saved_member_name(tail.saved_agent_name)
            if self._return_direction(tail):
                returned_any = True
            self._slot_tasks.pop(tail.slot_index, None)
            self._slot_locks.pop(tail.slot_index, None)
            if worker is not None and not worker.done():
                worker.cancel()
        if returned_any:
            self.wake_all(reconsider_parked=False)

    def ensure_slot_capacity(self, max_slots: int) -> None:
        """Align `self.slots` with `max_slots` (preserving bound overflow slots) and spawn worker tasks."""
        target_cap = max(1, int(max_slots))
        self._trim_idle_slots(target_cap)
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

    def clear_slot_tasks(self) -> None:
        """Clear tracked `run_slot_loop` handles when `run_workflow` tears down."""
        self._slot_tasks.clear()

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

    def is_all_parked_deadlock(self) -> bool:
        """Return True when every active Explorer slot is parked and zero candidates or leases remain."""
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
        if not self.workflow.target_profile_path.is_file():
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

    async def execute_blind_check_step(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
    ) -> None:
        """Run fresh cross-family blind `Checker` sign-off and apply approval, 1-shot prose fix, or Option-A respawn."""
        pending = slot.pending_conclusion
        if pending is None or slot.active_item_id is None:
            slot.state = ExplorerStep.SELECT_DIRECTION
            return
        eid = pending.exploration_id
        item = self.workflow.exploration_pool.get(eid)
        is_base = eid == BASELINE_ID
        is_finish = pending.action == "finish"

        spec = PublicationCandidateSpec(
            exploration_id=eid,
            is_baseline=is_base,
            publish=pending.publish,
            is_finish=is_finish,
            requested_adopted_conditions=pending.adopted_conditions,
            author_claim_headline=pending.analysis_summary,
        )
        try:
            (
                check,
                checker_name,
                checker_model,
            ) = await self.workflow.checker_sidecar.review_publication([spec], author=agent)
            self._checker_faulted_nodes.discard(eid)
        except AgentTurnError as checker_err:
            if not is_conversation_local_turn_fault(checker_err, include_exhausted_transient=True):
                raise
            await self._isolate_blind_check_fault(
                slot, item=item, pending=pending, error=checker_err
            )
            return
        verdict = check.verdicts[0]
        if verdict.falsified_landmark_labels:
            record_checker_falsified_landmarks(
                self.workflow.session_directory,
                verdict.falsified_landmark_labels,
                falsified_by_node_id=eid,
            )
            self.workflow.request_report_refresh()

        if verdict.approved:
            prior_status = item.status
            mature_updates: dict[str, Any] = {
                "status": "mature",
                "adopted_conditions": [] if is_base else list(verdict.adopted_conditions),
                "analysis_summary": pending.analysis_summary,
                "checker_name": checker_name,
                "checker_model": checker_model,
            }
            if pending.reusable_contributions is not None:
                mature_updates["reusable_contributions"] = list(pending.reusable_contributions)
            self.workflow.exploration_pool.update(eid, mature_updates)
            if not is_base:
                self.workflow.notify_knowledge_curation_progress()

            if is_base:
                self.workflow.checkpoint.baseline_settled = True
                self.workflow.refresh_baseline_profile_calibration()

            promoted_item = self.workflow.exploration_pool.get(eid)
            await asyncio.to_thread(self.workflow.refresh_codebase_hotspots)
            is_closeout_candidate = bool(
                check.stop_confirmation is not None or (is_finish and not is_base)
            )
            use_resident_closeout = bool(
                is_closeout_candidate
                and self.workflow.is_resident_coordinator_enabled()
                and self.workflow.coordinator is not None
            )

            if use_resident_closeout:
                stop_cond_txt = (
                    check.stop_confirmation.stop_condition
                    if check.stop_confirmation is not None
                    else None
                )
                stop_ev_txt = (
                    check.stop_confirmation.reason
                    if check.stop_confirmation is not None
                    else verdict.reason
                )
                self.workflow.checkpoint.pending_closeout_candidate_id = eid
                self.workflow.checkpoint.pending_closeout_hook_due = True
                self.workflow.checkpoint.pending_stop_condition = stop_cond_txt
                self.workflow.checkpoint.pending_stop_evidence = stop_ev_txt
                self.workflow.checkpoint.pending_closeout_is_finish = bool(is_finish)
                self.workflow.save_checkpoint()
                cond_clause = (
                    f"confirmed stop_condition `{stop_cond_txt}`"
                    if stop_cond_txt
                    else "proposed `action='finish'` open-ended closeout"
                )
                self.workflow.emit_coordinator_event(
                    kind="closeout_request",
                    source="blind-checker",
                    candidate_id=eid,
                    coalesce_key="active_closeout",
                    summary=(
                        f"Blind Checker approved candidate `#{eid}` (`{item.name}`) and {cond_clause}: "
                        f"{stop_ev_txt}"
                    ),
                )
            else:
                await self.workflow.promotion_hooks.schedule_or_await(
                    promoted_item,
                    prior_status=prior_status,
                    wait=is_closeout_candidate,
                )
                if is_closeout_candidate:
                    await self.workflow.knowledge_live_sidecar.flush_tail_before_closeout()
                    rev = self.workflow.task.current_task
                    if check.stop_confirmation is not None:
                        self.workflow.task.record_stop(
                            TaskStop(
                                cause="condition",
                                reason=check.stop_confirmation.stop_condition,
                                revision_number=rev.revision_number if rev is not None else 1,
                                evidence=check.stop_confirmation.reason,
                            )
                        )
                    else:
                        self.workflow.task.record_stop(
                            TaskStop(
                                cause="condition",
                                reason="Verified final candidate deliverable",
                                revision_number=rev.revision_number if rev is not None else 1,
                                evidence=verdict.reason,
                            )
                        )
                elif (
                    self.workflow.is_resident_coordinator_enabled()
                    and not self.workflow.watchdog_sidecar_running
                ):
                    milestone_kind = (
                        f"Baseline `#0` (`{item.name}`) settled as `mature`"
                        if is_base
                        else f"Candidate `#{eid}` (`{item.name}`) promoted to `mature` (adopted: {list(verdict.adopted_conditions)})"
                    )
                    self.workflow.emit_coordinator_event(
                        kind="checkpoint_review",
                        source="blind-checker",
                        candidate_id=eid,
                        coalesce_key="stage_checkpoint",
                        summary=f"{milestone_kind}: {verdict.reason}",
                    )

            slot.active_item_id = None
            slot.pending_conclusion = None
            slot.prose_fix_used = False
            slot.feedback = None
            slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
            agent.note_unit_settled_in_window()
            needs_fallback_calibration = (
                is_base
                and not self.workflow.checkpoint.target_profile_baseline_calibrated
                and self.primary_study_owner_slot in (None, slot.slot_index)
            )
            next_step = (
                ExplorerStep.STUDY_PRIMARY
                if needs_fallback_calibration
                else ExplorerStep.SELECT_DIRECTION
            )
            if next_step == ExplorerStep.STUDY_PRIMARY:
                slot.study_mode = "calibrate_baseline"
                self.primary_study_owner_slot = slot.slot_index
            EXPLORER_STATE_GRAPH.validate_transition(ExplorerStep.BLIND_CHECK, next_step)
            slot.state = next_step
            self.wake_all()
            return

        if verdict.rejection_kind == "prose_only" and not slot.prose_fix_used and not is_base:
            slot.prose_fix_used = True
            slot.pending_conclusion = None
            slot.feedback = verdict.reason
            self.workflow.exploration_pool.update(eid, status="exploring")
            EXPLORER_STATE_GRAPH.validate_transition(
                ExplorerStep.BLIND_CHECK,
                ExplorerStep.CONCLUDE_EXPLORATION,
            )
            slot.state = ExplorerStep.CONCLUDE_EXPLORATION
            return

        if is_base:
            slot.pending_conclusion = None
            slot.feedback = verdict.reason
            self.workflow.exploration_pool.update(eid, status="exploring")
            slot.state = ExplorerStep.CONCLUDE_EXPLORATION
            return

        # Stage: Option-A directional, premise, parity, regression, or bloat rejection on `#1+`.
        patch_path = await asyncio.to_thread(
            archive_pool_item_workspace,
            self.workflow.exploration_pool,
            item,
        )

        if verdict.invalidate_measurements:
            self.workflow.exploration_pool.invalidate_measurements(
                eid,
                f"Blind Checker invalidated measurements ({verdict.rejection_kind}): {verdict.reason}",
                retire=True,
                pending_analysis_summary=pending.analysis_summary,
                pending_reusable_contributions=pending.reusable_contributions,
                checker_name=checker_name,
                checker_model=checker_model,
            )
        else:
            pool_updates: dict[str, Any] = {
                "status": "retired",
                "branch_stop_reason": f"Blind Checker rejected ({verdict.rejection_kind}): {verdict.reason}",
                "analysis_summary": pending.analysis_summary,
                "checker_name": checker_name,
                "checker_model": checker_model,
            }
            if pending.reusable_contributions is not None:
                pool_updates["reusable_contributions"] = list(pending.reusable_contributions)
            self.workflow.exploration_pool.update(eid, pool_updates)
        self.workflow.notify_knowledge_curation_progress()
        self.workflow.record_checker_directional_rejection(eid, verdict.reason)

        autopsy = DeadEndAutopsy(
            attempted_route=f"#{eid} ({item.name}): {item.description}".replace("```", "`"),
            physical_falsification=verdict.reason.replace("```", "`"),
            archived_patch_path=str(patch_path) if patch_path.is_file() else None,
        )
        briefing = self.build_slot_depoisoned_briefing(
            slot,
            reason=verdict.reason,
            latest_autopsy=autopsy,
            latest_candidate_key=(eid, item.name),
        )
        await agent.kick_and_respawn(
            KickDirective(
                reason=f"Checker Option-A directional/bloat rejection on #{eid}: {verdict.reason[:180]}",
                sender=checker_name,
                briefing=briefing,
            )
        )
        slot.active_item_id = None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
        next_step = (
            ExplorerStep.STUDY_PRIMARY
            if self.should_route_slot_to_impasse_study(slot)
            else ExplorerStep.SELECT_DIRECTION
        )
        EXPLORER_STATE_GRAPH.validate_transition(ExplorerStep.BLIND_CHECK, next_step)
        slot.state = next_step
        self.wake_all()

    async def _isolate_blind_check_fault(
        self,
        slot: ExplorerSlot,
        *,
        item: ExplorationItem,
        pending: Any,
        error: AgentTurnError,
    ) -> None:
        """Bound repeated blind `Checker` submission faults locally without halting peer seats."""
        eid = item.exploration_id or pending.exploration_id
        if eid not in self._checker_faulted_nodes:
            self._checker_faulted_nodes.add(eid)
            slot.pending_conclusion = None
            slot.feedback = f"Blind Checker verification on `#{eid}` did not complete ({error}); verify artifacts and re-submit `submit_next_action`."
            self.workflow.exploration_pool.update(eid, status="exploring")
            slot.state = ExplorerStep.CONCLUDE_EXPLORATION
            self.workflow.request_watchdog_review(f"blind_checker_fault(node=#{eid})", urgent=True)
            return
        self._checker_faulted_nodes.discard(eid)
        if eid == BASELINE_ID:
            slot.pending_conclusion = None
            self.workflow.exploration_pool.update(eid, status="exploring")
            slot.state = ExplorerStep.CONCLUDE_EXPLORATION
            raise error
        reason = (
            f"Retired locally after 2 blind Checker verification rounds failed to submit ({error})."
        )
        await self.settle_retired_candidate(
            slot,
            item,
            reason=reason,
            reusable_contributions=pending.reusable_contributions,
            outcome="retired (checker turn fault)",
            analysis_summary=pending.analysis_summary,
        )
        slot.state = ExplorerStep.SELECT_DIRECTION
        self.workflow.request_watchdog_review(
            f"blind_checker_fault_retired(node=#{eid})", urgent=True
        )

    async def _isolate_slot_turn_fault(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        error: AgentTurnError,
    ) -> None:
        """Isolate a persistent single-slot turn fault after `BaseAgent`'s fresh Turn-1 retry."""
        await isolate_local_worker_fault(agent, reason=f"{slot.state}: {error}")
        active_eid = slot.active_item_id
        if active_eid and active_eid != BASELINE_ID:
            with suppress(FileNotFoundError):
                bound_item = self.workflow.exploration_pool.get(active_eid)
                if bound_item.status in ACTIVE_EXPLORATION_STATUSES:
                    await self.settle_retired_candidate(
                        slot,
                        bound_item,
                        reason=f"Retired locally after repeated turn faults in `{slot.state}` ({error}).",
                        outcome="retired (slot turn fault)",
                    )
            slot.active_item_id = None
            slot.pending_conclusion = None
            slot.prose_fix_used = False
            slot.feedback = None
            slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
            agent.note_unit_settled_in_window()
            slot.state = self.default_reset_origin()
            self.workflow.request_watchdog_review(
                f"explorer_slot_fault_retired(node=#{active_eid})", urgent=True
            )
            self.workflow.save_checkpoint()
            return
        if slot.state == ExplorerStep.STUDY_PRIMARY and self.is_foundation_ready():
            if self.primary_study_owner_slot == slot.slot_index:
                self.primary_study_owner_slot = None
            self.workflow.checkpoint.impasse_restudy_pending = False
            slot.study_mode = None
            slot.state = ExplorerStep.SELECT_DIRECTION
            self.workflow.save_checkpoint()
            self.wake_all()
            return
        if (
            slot.state == ExplorerStep.SELECT_DIRECTION
            and active_eid is None
            and self._session_has_other_live_progress(slot)
        ):
            self._return_direction(slot)
            slot.no_viable_direction_parked = True
            slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
            self.workflow.request_watchdog_review(
                f"explorer_slot_parked_on_fault(slot={slot.slot_index})", urgent=True
            )
            self.workflow.save_checkpoint()
            return
        if self.primary_study_owner_slot == slot.slot_index:
            self.primary_study_owner_slot = None
        if self.baseline_claim_owner_slot == slot.slot_index:
            self.baseline_claim_owner_slot = None
        self.workflow.save_checkpoint()
        raise error

    async def fast_promote_unmodified_baseline(
        self,
        slot: ExplorerSlot,
        item: ExplorationItem,
        *,
        analysis_summary: str,
        reusable_contributions: Sequence[str] | None = None,
    ) -> ExplorerStep:
        """Promote an unmodified `#0` baseline measured by `Experimenter` directly to `mature`."""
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
        promoted_item = self.workflow.exploration_pool.get(BASELINE_ID)
        await asyncio.to_thread(self.workflow.refresh_codebase_hotspots)
        await self.workflow.promotion_hooks.schedule_or_await(
            promoted_item,
            prior_status=prior_status,
            wait=False,
        )
        if (
            self.workflow.is_resident_coordinator_enabled()
            and not self.workflow.watchdog_sidecar_running
        ):
            self.workflow.emit_coordinator_event(
                kind="checkpoint_review",
                source="baseline-fast-track",
                candidate_id=BASELINE_ID,
                coalesce_key="stage_checkpoint",
                summary=f"Baseline `#0` (`{item.name}`) settled as `mature`: {analysis_summary}",
            )
        slot.active_item_id = None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
        if slot.agent is not None:
            slot.agent.note_unit_settled_in_window()
        needs_fallback_calibration = (
            not self.workflow.checkpoint.target_profile_baseline_calibrated
            and self.primary_study_owner_slot in (None, slot.slot_index)
        )
        next_step = (
            ExplorerStep.STUDY_PRIMARY
            if needs_fallback_calibration
            else ExplorerStep.SELECT_DIRECTION
        )
        if next_step == ExplorerStep.STUDY_PRIMARY:
            slot.study_mode = "calibrate_baseline"
            self.primary_study_owner_slot = slot.slot_index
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
        outcome: str = "retired",
        analysis_summary: str | None = None,
    ) -> None:
        """Settle `item` as `retired`, archive its diff, and wake peer Explorer slots."""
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
        _ = outcome
        self.workflow.notify_knowledge_curation_progress()
        slot.active_item_id = None
        slot.continuation_parent_id = eid if continue_as_parent else None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
        if slot.agent is not None:
            slot.agent.note_unit_settled_in_window()
        self.wake_all()

    def should_route_slot_to_impasse_study(
        self,
        slot: ExplorerSlot,
        *,
        newly_settled_item: ExplorationItem | None = None,
    ) -> bool:
        """Claim single-writer `STUDY_PRIMARY` (`restudy_impasse`) when hardware-evaluated frontier advances stalled."""
        if (
            self.workflow.checkpoint.impasse_restudy_pending
            or self.primary_study_owner_slot not in (None, slot.slot_index)
        ):
            return False
        if newly_settled_item is not None and is_zero_hardware_local_retirement(newly_settled_item):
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

    def default_reset_origin(self) -> ExplorerStep:
        """Return the baseline-aware clean origin step for an unbound `ExplorerSlot`."""
        if self.workflow.has_baseline_item():
            return ExplorerStep.SELECT_DIRECTION
        if self.workflow.reference_sessions:
            return ExplorerStep.ADOPT_REFERENCE
        return ExplorerStep.PREPARE_BASELINE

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

    def build_quota_failover_briefing(
        self,
        slot: ExplorerSlot,
        *,
        prior_member: str,
        reason: str,
    ) -> Turn1Briefing:
        """Synthesize a compact `kind='boundary'` `Turn1Briefing` preserving in-flight work across 429 profile failover."""
        _ = reason
        facts: list[VerifiedFact] = []
        active_eid = slot.active_item_id
        if active_eid:
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(active_eid)
                item_dir = self.workflow.exploration_pool.item_directory(active_eid, item.name)
                ws_summary = ""
                if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                    ws_lines = collect_workspace_numstat_lines(Path(item.code_workspace_path))
                    if ws_lines:
                        ws_summary = " | Changed files: " + "; ".join(
                            ln.lstrip("- ").strip() for ln in ws_lines[:6]
                        )
                facts.append(
                    VerifiedFact(
                        source=str((item_dir / item.exploration_record_path).resolve()),
                        fact=(
                            f"Preserved in-flight node `#{active_eid}` (`{item.name}`) at step "
                            f"`{slot.state}` (status=`{item.status}`, workspace=`{item.code_workspace_path}`). "
                            f"Previous account profile on `{prior_member}` hit quota exhaustion; "
                            f"continue directly from the existing workspace and `record.md` without re-starting.{ws_summary}"
                        ),
                    )
                )
        hotspots_path = self.workflow.shared_directory / "codebase_hotspots.md"
        if hotspots_path.is_file():
            facts.append(
                VerifiedFact(
                    source=str(hotspots_path.resolve()),
                    fact="Codebase hotspot symbol spans (`Lstart-Lend`) for targeted module reads.",
                )
            )
        stage_goal = (
            f"Resume candidate `#{active_eid}` in `{slot.state}` on the failover account profile, "
            f"inspecting the preserved workspace and `record.md` first before completing the current step."
            if active_eid
            else f"Resume `{slot.state}` cleanly on the failover account profile."
        )
        rev = self.workflow.task.current_task
        stops = list(rev.task_submission.constraints.stop_conditions) if rev is not None else []
        invariants = (
            *((f"Whole-task stop conditions: {stops}",) if stops else ()),
            "Inspect preserved workspace files and raw `artifacts/` firsthand before submitting.",
        )
        return Turn1Briefing(
            kind="boundary",
            clarified_stage_goal=stage_goal,
            verified_code_and_env_facts=tuple(facts),
            invariants_and_acceptance=invariants,
        )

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
            item_alive = False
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
            if self._return_direction(slot):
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
            if self._return_direction(slot):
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
        if target == ExplorerStep.STUDY_PRIMARY:
            if self.primary_study_owner_slot in (None, slot.slot_index):
                self.primary_study_owner_slot = slot.slot_index
            slot.study_mode = slot.study_mode or "self_requested"
        elif self.primary_study_owner_slot == slot.slot_index:
            self.primary_study_owner_slot = None
        if target in (ExplorerStep.PREPARE_BASELINE, ExplorerStep.ADOPT_REFERENCE):
            if self.baseline_claim_owner_slot in (None, slot.slot_index):
                self.baseline_claim_owner_slot = slot.slot_index
        elif self.baseline_claim_owner_slot == slot.slot_index:
            self.baseline_claim_owner_slot = None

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

    def _locked_slot_model_family(self, slot: ExplorerSlot) -> str | None:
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
        with suppress(FileNotFoundError):
            bound_item = self.workflow.exploration_pool.get(slot.active_item_id)
            member_lookup = bound_item.explorer_name or slot.saved_agent_name
            saved_harnesses = (
                find_saved_member_harnesses(
                    self.workflow.session_directory,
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
                self.workflow.session_directory,
                EXPLORERS_WORKGROUP_NAME,
                slot.saved_agent_name,
                include_seat_lineage=True,
            )
            if saved_harnesses:
                return infer_model_family(saved_harnesses[0], None)
            saved_cfg = self.workflow.resolve_saved_member_agent_config(
                ExplorerAgent.role_name,
                slot.saved_agent_name,
            )
            if saved_cfg is not None and (saved_cfg.model or saved_cfg.harness):
                return infer_model_family(saved_cfg.harness, saved_cfg.model)
        return None

    def _slot_effective_model_family(self, slot: ExplorerSlot) -> str | None:
        """Infer the model family currently held or preferred by `slot` (bound or unbound)."""
        if slot.agent is not None:
            cfg = slot.agent.agent_runtime.agent_config
            return infer_model_family(cfg.harness, cfg.model)
        if slot.active_item_id is not None:
            return self._locked_slot_model_family(slot)
        if slot.preferred_settings is not None:
            return infer_model_family(slot.preferred_settings[0], slot.preferred_settings[1])
        if slot.saved_agent_name:
            saved_cfg = self.workflow.resolve_saved_member_agent_config(
                ExplorerAgent.role_name,
                slot.saved_agent_name,
            )
            if saved_cfg is not None and (saved_cfg.model or saved_cfg.harness):
                return infer_model_family(saved_cfg.harness, saved_cfg.model)
        return None

    def _should_yield_seat_to_bound_overflow(self, candidate_slot: ExplorerSlot) -> bool:
        """Return whether `candidate_slot` is among the excess regular slots needed by draining overflow nodes.

        Computes the exact seat budget left after accounting for active non-yielding regular slots
        and draining bound overflow slots (`slot_index >= authorized`, `active_item_id is not None`,
        `state != AWAIT_EXPERIMENT`). Passive `AWAIT_EXPERIMENT` regular slots holding a live agent
        yield first, followed only by the highest-index idle unbound regular slots needed to cover
        the overflow deficit, avoiding thundering-herd self-retirement when 1 overflow node drains.
        """
        authorized = self.workflow.authorized_explorer_slots()
        if candidate_slot.slot_index >= authorized:
            return False
        if (
            self.primary_study_owner_slot == candidate_slot.slot_index
            or self.baseline_claim_owner_slot == candidate_slot.slot_index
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

        scheduler = self.workflow.agent_scheduler
        draining_overflow: list[tuple[ExplorerSlot, str | None]] = []
        for peer in self.slots:
            if (
                peer.slot_index < authorized
                or peer.active_item_id is None
                or peer.state == ExplorerStep.AWAIT_EXPERIMENT
            ):
                continue
            peer_family = self._locked_slot_model_family(peer)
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
        for reg in self.slots:
            if reg.slot_index >= authorized:
                continue
            reg_is_foundation = (
                self.primary_study_owner_slot == reg.slot_index
                or self.baseline_claim_owner_slot == reg.slot_index
            )
            reg_yieldable = not reg_is_foundation and (
                reg.active_item_id is None
                or (reg.state == ExplorerStep.AWAIT_EXPERIMENT and reg.agent is not None)
            )
            if reg_yieldable:
                yieldable_regular.append(reg)
            else:
                committed_total += 1
                if (reg_fam := self._slot_effective_model_family(reg)) is not None:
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
            reg_fam = self._slot_effective_model_family(reg)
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
        self.workflow.save_checkpoint()
        self.workflow.publish_agent_states()
        await sync_workflow_sidebar_panes(self.workflow)
        self.wake_all(reconsider_parked=False)
        return True

    async def _yield_idle_slot_agent_preserving_identity(self, slot: ExplorerSlot) -> bool:
        """Close `slot.agent` to free a scheduler seat for a draining overflow node without bumping `-2`."""
        agent = slot.agent
        if agent is None:
            return False
        if (
            agent.foreground_turn_lock.locked()
            or agent.agent_runtime.turn_active
            or agent.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            return False
        cfg = agent.agent_runtime.agent_config
        prior_slot = self.workflow.agent_scheduler.active_agents.get(agent)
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
        self.workflow.save_checkpoint()
        self.workflow.publish_agent_states()
        await sync_workflow_sidebar_panes(self.workflow)
        self.wake_all(reconsider_parked=False)
        return True

    async def _settle_removed_family_slot(
        self,
        slot: ExplorerSlot,
        *,
        locked_family: str,
    ) -> None:
        """Deterministically retire an unsettled node whose locked model family was removed from `Explorer`.

        Preserves the node's original `explorer_name`, `explorer_model`, `workspace.patch`, and any
        completed `measurements` / `artifacts/` without launching a cross-family LLM turn, then
        resets `slot` back to a clean unbound origin so currently configured families can start
        fresh nodes legally.
        """
        eid = slot.active_item_id
        if eid is None:
            return

        prior_model_label: str | None = None
        async with self._slot_lock(slot.slot_index):
            prior_agent = slot.agent
            prior_short_name = (
                prior_agent.agent_name if prior_agent is not None else slot.saved_agent_name
            )
            prior_files: tuple[Path, ...] = ()
            if prior_agent is not None:
                prior_model_label = (
                    prior_agent.agent_runtime.model_selection()[0]
                    or prior_agent.agent_runtime.agent_config.model
                )
                prior_full = prior_agent.get_full_name()
                await prior_agent.workgroup.discard_member(prior_agent, forget_saved_name=True)
                clear_pending_turn1_briefing(
                    self.workflow.workflow_runtime_directory,
                    prior_full,
                )
                slot.agent = None
            elif prior_short_name:
                prior_files = tuple(
                    await asyncio.to_thread(
                        list_saved_member_transcript_files,
                        self.workflow.session_directory,
                        EXPLORERS_WORKGROUP_NAME,
                        prior_short_name,
                    )
                )
                has_saved_harness = bool(prior_files) or bool(
                    find_saved_member_harnesses(
                        self.workflow.session_directory,
                        EXPLORERS_WORKGROUP_NAME,
                        prior_short_name,
                    )
                )
                if has_saved_harness:
                    group = self.workflow.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
                    group.consume_saved_member_name(prior_short_name)
                    full_key = f"{EXPLORERS_WORKGROUP_NAME}/{prior_short_name}"
                    group.retired_records[full_key] = tuple(
                        dict.fromkeys((*group.retired_records.get(full_key, ()), *prior_files))
                    )
            if prior_short_name:
                clear_pending_turn1_briefing(
                    self.workflow.workflow_runtime_directory,
                    f"{EXPLORERS_WORKGROUP_NAME}/{prior_short_name}",
                )
            slot.preferred_settings = None
            slot.preferred_profile = None
            if slot.slot_index >= self.workflow.authorized_explorer_slots():
                slot.saved_agent_name = None
            elif prior_short_name and (
                prior_agent is not None
                or bool(prior_files)
                or bool(
                    find_saved_member_harnesses(
                        self.workflow.session_directory,
                        EXPLORERS_WORKGROUP_NAME,
                        prior_short_name,
                    )
                )
            ):
                group = self.workflow.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
                slot.saved_agent_name = group.allocate_successor_member_name(prior_short_name)
            else:
                slot.saved_agent_name = prior_short_name

        item: ExplorationItem | None = None
        with suppress(FileNotFoundError):
            item = self.workflow.exploration_pool.get(eid)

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
                        self.workflow.is_baseline_workspace_unmodified,
                        item,
                    )
                    if unmodified_base and (has_valid_base_metrics or has_no_eval_spec):
                        next_step = await self.fast_promote_unmodified_baseline(
                            slot,
                            item,
                            analysis_summary=(
                                f"Unmodified baseline `#0` settled deterministically by host after "
                                f"model family `{locked_family}` was removed from Explorer allocations."
                            ),
                        )
                        slot.state = next_step
                        self.workflow.save_checkpoint()
                        self.workflow.publish_agent_states()
                        return
                    self.workflow.exploration_pool.remove_unsettled_baseline()
                    if self.baseline_claim_owner_slot == slot.slot_index:
                        self.baseline_claim_owner_slot = None
            elif item.status not in ("mature", "retired"):
                recorded_model = item.explorer_model or prior_model_label or locked_family
                preserved_parts: list[str] = ["workspace.patch (if modified)"]
                if item.measurements:
                    preserved_parts.append(f"{len(item.measurements)} recorded measurement(s)")
                artifacts_dir = (
                    self.workflow.exploration_pool.item_directory(eid, item.name)
                    / ARTIFACTS_DIR_NAME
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
                await self.settle_retired_candidate(
                    slot,
                    item,
                    reason=stop_reason,
                    reusable_contributions=(
                        pending.reusable_contributions if pending is not None else None
                    ),
                    outcome="retired (model family removed)",
                    analysis_summary=(pending.analysis_summary if pending is not None else None),
                )

        slot.active_item_id = None
        slot.continuation_parent_id = None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        slot.kick_reset_target = None
        slot.kick_preserve_node = False
        slot.mark_prenode_settled(self.workflow.task.elapsed_seconds)
        slot.state = self.default_reset_origin()
        self.workflow.save_checkpoint()
        self.workflow.publish_agent_states()
        self.workflow.request_report_refresh()
        self.wake_all()

    def _session_has_other_live_progress(self, waiting_slot: ExplorerSlot) -> bool:
        """Return whether sibling Explorer families or Experimenter runs can still advance."""
        if self.workflow.agent_scheduler.has_healthy_role_quota(ExplorerAgent):
            for peer in self.slots:
                if peer is waiting_slot:
                    continue
                peer_family = self._locked_slot_model_family(peer)
                if peer_family is None or self.workflow.agent_scheduler.has_healthy_role_quota(
                    ExplorerAgent,
                    required_family=peer_family,
                ):
                    return True
        return bool(self.workflow.experiments.active_leases) or bool(
            self.workflow.experiments.fifo_queue
        )

    async def _retire_slot_agent_if_over_quota(
        self,
        slot: ExplorerSlot,
    ) -> bool:
        """Retire idle over-quota `slot.agent` under `self._slot_lock(slot.slot_index)` onto its successor seat."""
        agent = slot.agent
        if agent is None or not agent.can_retire_if_over_quota():
            return False
        locked_family = self._locked_slot_model_family(slot)
        family_still_configured = locked_family is None or (
            self.workflow.agent_scheduler.has_configured_role_family(ExplorerAgent, locked_family)
        )
        if (
            locked_family is not None
            and family_still_configured
            and not self.workflow.agent_scheduler.has_healthy_role_quota(
                ExplorerAgent,
                required_family=locked_family,
            )
        ):
            return False
        prior_full_name = agent.get_full_name()
        keep_seat = (
            slot.slot_index < self.workflow.authorized_explorer_slots()
            or (slot.active_item_id is not None and family_still_configured)
            or self.primary_study_owner_slot == slot.slot_index
            or self.baseline_claim_owner_slot == slot.slot_index
        )
        if keep_seat:
            if slot.active_item_id is not None and family_still_configured:
                failover_briefing = await asyncio.to_thread(
                    self.build_quota_failover_briefing,
                    slot,
                    prior_member=prior_full_name,
                    reason="Live backend/model allocation switch",
                )
            else:
                failover_briefing = await asyncio.to_thread(
                    build_default_boundary_briefing,
                    agent,
                    kind="boundary",
                )
            successor_name = await retire_agent_onto_successor_seat(
                agent,
                reason=f"Live backend/model switch from {prior_full_name}",
                briefing=failover_briefing,
                planned=False,
            )
            slot.saved_agent_name = successor_name
        else:
            if not await agent.retire_if_over_quota():
                return False
            slot.saved_agent_name = None
        slot.agent = None
        slot.preferred_settings = None
        slot.preferred_profile = None
        self.workflow.save_checkpoint()
        return True

    def _estimate_slot_experiment_wait_seconds(self, slot: ExplorerSlot) -> float:
        """Estimate total queue-drain + benchmark seconds expected during `AWAIT_EXPERIMENT`."""
        eid = slot.active_item_id
        if not eid:
            return 0.0
        pool_items = self.workflow.exploration_pool.list()
        items_by_id = {it.exploration_id: it for it in pool_items if it.exploration_id is not None}
        exps = self.workflow.experiments
        mode = exps.queued_modes.get(eid, "full")
        target_item = items_by_id.get(eid)
        active_lease = exps.active_leases.get(eid)
        own_target = (
            (active_lease.live_target_seconds or active_lease.estimated_seconds)
            if active_lease is not None
            else None
        ) or (target_item.estimated_seconds if target_item is not None else None)
        own_est = (
            float(own_target)
            if own_target
            else float(
                calibrate_experiment_duration_estimate(
                    pool_items,
                    mode,
                    execution_mode=(
                        active_lease.execution_mode if active_lease is not None else None
                    ),
                    explorer_expected_seconds=(
                        target_item.expected_duration_seconds if target_item is not None else None
                    ),
                )[0]
            )
        )
        if active_lease is not None and not active_lease.co_lease_standby:
            already_ran = active_lease.elapsed_seconds()
            return max(5.0, own_est - float(already_ran))

        total_units = max(1, len(exps.resource_units))
        ahead_unit_seconds = 0.0
        for lid, lease in exps.active_leases.items():
            if lid == eid:
                continue
            l_item = items_by_id.get(lid)
            l_target = lease.live_target_seconds or lease.estimated_seconds
            l_est = (
                float(l_target)
                if l_target
                else float(
                    calibrate_experiment_duration_estimate(
                        pool_items,
                        lease.evaluation_mode,
                        execution_mode=lease.execution_mode,
                        explorer_expected_seconds=(
                            l_item.expected_duration_seconds if l_item is not None else None
                        ),
                    )[0]
                )
            )
            l_ran = float(lease.elapsed_seconds()) if not lease.co_lease_standby else 0.0
            l_rem = max(5.0, l_est - l_ran)
            ahead_unit_seconds += l_rem * max(1, len(lease.units))
        for qid in exps.fifo_queue:
            if qid == eid:
                break
            q_item = items_by_id.get(qid)
            q_mode = exps.queued_modes.get(qid, "full")
            q_est = (
                float(q_item.estimated_seconds)
                if q_item is not None and q_item.estimated_seconds
                else float(
                    calibrate_experiment_duration_estimate(
                        pool_items,
                        q_mode,
                        explorer_expected_seconds=(
                            q_item.expected_duration_seconds if q_item is not None else None
                        ),
                    )[0]
                )
            )
            q_units = max(1, int(q_item.required_units or 1)) if q_item is not None else 1
            ahead_unit_seconds += q_est * min(total_units, q_units)
        return round(own_est + ahead_unit_seconds / float(total_units), 1)

    async def _rotate_slot_agent_if_needed(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        *,
        expected_wait_seconds: float = 0.0,
        at_node_boundary: bool = False,
    ) -> bool:
        """Recycle `agent` onto `explorer-N-2` on watermark bloat, inter-node bloat, or pre-wait cache expiry."""
        reason = check_boundary_rotation_due(
            agent,
            expected_wait_seconds=expected_wait_seconds,
            at_node_boundary=at_node_boundary,
        )
        if reason is None:
            return False
        async with self._slot_lock(slot.slot_index):
            if slot.agent is not agent or agent.state in (AgentState.RETIRED, AgentState.FAILED):
                return False
            cfg = agent.agent_runtime.agent_config
            prior_slot = self.workflow.agent_scheduler.active_agents.get(agent)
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
                from forersi.agent_runtimes.session_profiles import bind_member_session_oauth_lease

                await asyncio.to_thread(
                    bind_member_session_oauth_lease,
                    cfg.harness,
                    self.workflow.session_directory,
                    EXPLORERS_WORKGROUP_NAME,
                    successor_name,
                    default_model=cfg.model,
                    allow_idle_ignition=True,
                )
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
            return True

    def _resolve_slot_preferred_settings(
        self,
        slot: ExplorerSlot,
    ) -> tuple[
        Any,
        tuple[str, tuple[str, ...], tuple[str, ...]] | None,
    ]:
        """Resolve `(preferred_settings, preferred_profile)` across seat rotations and checkpoint resume."""
        pref_settings = slot.preferred_settings
        pref_profile = slot.preferred_profile
        role_quotas = self.workflow.agent_scheduler.quotas.get(ExplorerAgent, {})
        if pref_settings is None and slot.active_item_id:
            with suppress(FileNotFoundError):
                bound_item = self.workflow.exploration_pool.get(slot.active_item_id)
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
            saved_cfg = self.workflow.resolve_saved_member_agent_config(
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

    async def ensure_slot_agent(
        self,
        slot: ExplorerSlot,
        workspace_id: str,
        *,
        park_idle: bool = False,
    ) -> ExplorerAgent:
        """Ensure one live quota-eligible `ExplorerAgent` bound to `slot`.

        Serialized per-slot via `self._slot_lock(slot.slot_index)` rather than a pool-wide lock so
        a slot awaiting `agent_scheduler.create_agent()` after a downward quota revision never
        blocks peer slots from retiring over-quota agents and releasing scheduler capacity.
        """
        async with self._slot_lock(slot.slot_index):
            group = self.workflow.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
            await group.reactivate_members(self.workflow)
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
            pref_settings, pref_profile = self._resolve_slot_preferred_settings(slot)
            locked_family = self._locked_slot_model_family(slot)
            is_overflow = slot.slot_index >= self.workflow.authorized_explorer_slots()
            if is_overflow and slot.active_item_id is not None:
                self.wake_all(reconsider_parked=False)
            created = await self.workflow.agent_scheduler.create_agent(
                agent_class=ExplorerAgent,
                workgroup=group,
                workflow=self.workflow,
                workspace_id=workspace_id,
                is_entry_agent=False,
                initial_state=initial_state,
                saved_agent_name=self.resolve_slot_seat_name(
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
                    bound_item = self.workflow.exploration_pool.get(slot.active_item_id)
                    if (
                        bound_item.status in ACTIVE_EXPLORATION_STATUSES
                        and bound_item.explorer_name != created.agent_name
                    ):
                        active_model = (
                            created.agent_runtime.model_selection()[0]
                            or created.agent_runtime.agent_config.model
                            or bound_item.explorer_model
                        )
                        self.workflow.exploration_pool.update(
                            slot.active_item_id,
                            explorer_name=created.agent_name,
                            explorer_model=active_model,
                        )
                        self.workflow.request_report_refresh()
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
            if slot.slot_index >= self.workflow.authorized_explorer_slots():
                self.wake_all(reconsider_parked=False)
            return created

    async def rotate_over_quota_idle_agents(self) -> None:
        """Retire all idle over-quota `Explorer` agents first, then spawn eligible replacements.

        Two-pass ordering retires non-eligible excess slots before eligible slots (highest index
        first) so downward quota cuts drop occupancy without needlessly cycling kept low-index
        slots or blocking behind `create_agent()` before peer excess slots release capacity.
        """
        desired = self.desired_active_slots()
        workspace_id = self.workflow.active_pool_workspace_id
        slots_to_replace: list[ExplorerSlot] = []
        retired_any = False

        def is_eligible(slot: ExplorerSlot) -> bool:
            return (
                slot.active_item_id is not None
                or slot.slot_index < desired
                or self.primary_study_owner_slot == slot.slot_index
                or self.baseline_claim_owner_slot == slot.slot_index
            )

        # Pass 1: retire excess slots first, then highest-index eligible over-quota slots.
        ordered_slots = sorted(
            tuple(self.slots),
            key=lambda s: (is_eligible(s), -s.slot_index),
        )
        for slot in ordered_slots:
            agent = slot.agent
            if (
                agent is None
                or agent.agent_runtime.closed
                or agent.state
                in (
                    AgentState.RETIRED,
                    AgentState.FAILED,
                )
            ):
                if agent is not None and agent.agent_runtime.closed:
                    slot.agent = None
                continue
            if not self.workflow.agent_scheduler.is_agent_over_quota(agent):
                continue
            if agent.foreground_turn_lock.locked() or agent.agent_runtime.turn_active:
                continue
            async with self._slot_lock(slot.slot_index):
                if await self._retire_slot_agent_if_over_quota(slot):
                    retired_any = True
                    if workspace_id is not None and is_eligible(slot):
                        slots_to_replace.append(slot)
        if retired_any:
            self._trim_idle_slots(self.workflow.authorized_explorer_slots())
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
            self.wake_all(reconsider_parked=False)

        # Pass 2: spawn replacements only for regular eligible slots once over-quota agents are freed;
        # bound overflow slots (`slot_index >= authorized`) acquire a seat asynchronously in `run_slot_loop`.
        if workspace_id is not None:
            authorized = self.workflow.authorized_explorer_slots()
            for slot in sorted(slots_to_replace, key=lambda s: s.slot_index):
                if slot.slot_index >= authorized or self._should_yield_seat_to_bound_overflow(slot):
                    continue
                locked_family = self._locked_slot_model_family(slot)
                if locked_family is not None and not (
                    self.workflow.agent_scheduler.has_configured_role_family(
                        ExplorerAgent,
                        locked_family,
                    )
                ):
                    continue
                if not self.workflow.agent_scheduler.has_healthy_quota(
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

    async def handle_explorer_quota_failover(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        error: AgentQuotaExhaustedError,
    ) -> None:
        """Report quota depletion on `agent`; fail over onto backup quota or pause `agent` in place."""
        prior_full_name = agent.get_full_name()
        workgroup = agent.workgroup

        def preserve_slot_on_pause() -> None:
            if self.primary_study_owner_slot == slot.slot_index:
                self.primary_study_owner_slot = None
            if self.baseline_claim_owner_slot == slot.slot_index:
                self.baseline_claim_owner_slot = None

        prior_short = agent.agent_name
        successor_short = ""
        failover_briefing: Turn1Briefing | None = None
        had_saved_history = False

        async def assign_slot_successor_before_replace() -> None:
            nonlocal successor_short, failover_briefing, had_saved_history
            prior_files = agent.agent_runtime.conversation_files() or tuple(
                await asyncio.to_thread(
                    list_saved_member_transcript_files,
                    self.workflow.session_directory,
                    workgroup.workgroup_name,
                    prior_short,
                )
            )
            had_saved_history = prior_short in workgroup.agents or bool(prior_files)
            if slot.active_item_id is not None:
                failover_briefing = await asyncio.to_thread(
                    self.build_quota_failover_briefing,
                    slot,
                    prior_member=prior_full_name,
                    reason=str(error),
                )
            elif had_saved_history:
                failover_briefing = await asyncio.to_thread(
                    build_default_boundary_briefing,
                    agent,
                    kind="boundary",
                )
            slot.agent = None
            if had_saved_history:
                workgroup.consume_saved_member_name(prior_short)
                if prior_short not in workgroup.agents and prior_files:
                    workgroup.retired_records[prior_full_name] = tuple(
                        dict.fromkeys(
                            (*workgroup.retired_records.get(prior_full_name, ()), *prior_files)
                        )
                    )
                successor_short = workgroup.allocate_successor_member_name(prior_short)
                slot.saved_agent_name = successor_short
            else:
                successor_short = prior_short
                slot.saved_agent_name = prior_short

        locked_family = self._locked_slot_model_family(slot)
        live_to_discard = agent if prior_short in workgroup.agents else None
        replaced = await self.workflow.resolve_quota_exhaustion(
            live_to_discard,
            error,
            required_roles=(ExplorerAgent,),
            required_family=locked_family,
            on_pause=preserve_slot_on_pause,
            before_replace=assign_slot_successor_before_replace,
        )
        if not replaced:
            if locked_family is not None and self._session_has_other_live_progress(slot):
                await agent.set_state(AgentState.QUOTA_EXHAUSTED)
                self.workflow.publish_agent_states()
                return
            raise error
        if had_saved_history and successor_short and successor_short != prior_short:
            if moved_inbox := workgroup.saved_inboxes.pop(prior_short, None):
                workgroup.stash_saved_inbox(successor_short, moved_inbox, prepend=True)
            await asyncio.to_thread(
                persist_rotation_seat_heritage,
                agent,
                predecessor_member=prior_full_name,
                target_agent_name=successor_short,
            )
            write_pending_turn1_briefing(
                self.workflow.workflow_runtime_directory,
                f"{EXPLORERS_WORKGROUP_NAME}/{successor_short}",
                kind="boundary",
                reason=f"Quota failover from {prior_full_name}: {error}",
                role=agent.role_name,
                slot_reserved=True,
                briefing=failover_briefing,
                predecessor_member=prior_full_name,
                ledger_member=prior_full_name,
            )
            self.workflow.save_checkpoint()


def _select_starting_anchor_entries(
    pool: ExplorationPool,
    pool_items: list[ExplorationItem],
    *,
    continuation_mature: ExplorationItem | None = None,
) -> list[dict[str, str]]:
    """Build a diverse menu of verified starting checkouts plus dedicated unabsorbed adoptable nodes."""
    ranked_mature = rank_mature_frontier_nodes(pool_items, include_baseline=True)
    baseline_item = next(
        (it for it in ranked_mature if it.exploration_id == BASELINE_ID),
        None,
    )
    selected: list[tuple[ExplorationItem, str]] = []
    seen_ids: set[str] = set()
    seen_families: set[str] = set()

    def add_anchor(item: ExplorationItem, role: str) -> bool:
        eid = item.exploration_id
        if not eid or eid in seen_ids:
            return False
        seen_ids.add(eid)
        if item.mechanism_family:
            seen_families.add(item.mechanism_family.lower())
        selected.append((item, role))
        return True

    if continuation_mature is not None:
        add_anchor(continuation_mature, "direct continuation from your previous turn")

    non_base_ranked = [it for it in ranked_mature if it.exploration_id != BASELINE_ID]
    scored_ranked = [it for it in non_base_ranked if it.adopted_conditions]
    primary_leader = (
        scored_ranked[0] if scored_ranked else (non_base_ranked[0] if non_base_ranked else None)
    )
    primary_leader_id = (
        primary_leader.exploration_id
        if primary_leader is not None and primary_leader.exploration_id
        else BASELINE_ID
    )

    frontier_count = 0
    if primary_leader is not None:
        top_role = (
            "current overall score leader (one option; branch elsewhere for orthogonal or leaner routes)"
            if primary_leader.adopted_conditions
            else "verified mature stepping-stone anchor"
        )
        if add_anchor(primary_leader, top_role):
            frontier_count += 1

    for candidate in non_base_ranked:
        if frontier_count >= 3:
            break
        if candidate is primary_leader:
            continue
        fam_key = candidate.mechanism_family.lower() if candidate.mechanism_family else ""
        if fam_key and fam_key not in seen_families:
            role = (
                "mature anchor from a distinct mechanism family"
                if candidate.adopted_conditions
                else "stepping-stone anchor from a distinct mechanism family"
            )
            if add_anchor(candidate, role):
                frontier_count += 1

    if frontier_count < 3 and len(scored_ranked) >= 2:
        earlier_lean = min(
            scored_ranked[1:],
            key=lambda cand: (
                int(cand.exploration_id)
                if cand.exploration_id is not None and cand.exploration_id.isdecimal()
                else 10**9
            ),
        )
        if add_anchor(
            earlier_lean,
            "earlier mature anchor (cleaner base for orthogonal paradigm branching)",
        ):
            frontier_count += 1

    unabsorbed = find_unabsorbed_adoptable_nodes(
        pool_items,
        primary_leader_id=primary_leader_id,
    )
    unabsorbed_added = 0
    leader_tag = f"#{primary_leader_id}"
    unabsorbed_groups: tuple[tuple[Sequence[ExplorationItem], str, bool], ...] = (
        (
            unabsorbed.stepping_stones,
            f"unabsorbed mature stepping stone (not yet in {leader_tag} ancestry; pass directly in parent_exploration_ids to absorb or branch)",
            False,
        ),
        (
            unabsorbed.orthogonal_mature,
            f"unabsorbed orthogonal mature branch (not yet merged into {leader_tag} ancestry; pass in parent_exploration_ids to synthesize or extend)",
            False,
        ),
        (
            unabsorbed.reusable_retired,
            f"unabsorbed retired node with reusable contributions (not yet in {leader_tag} ancestry; pair with a mature anchor in parent_exploration_ids to absorb)",
            True,
        ),
    )
    for group_items, group_role, check_reconstructible in unabsorbed_groups:
        for cand in group_items:
            if unabsorbed_added >= 4:
                break
            if check_reconstructible and not (
                is_populated_checkout_directory(cand.code_workspace_path)
                or resolve_parent_checkout_source(pool, cand.exploration_id or "") is not None
            ):
                continue
            if add_anchor(cand, group_role):
                unabsorbed_added += 1

    if baseline_item is not None:
        add_anchor(
            baseline_item,
            "clean baseline root (for fresh high-ceiling paradigm departures)",
        )

    entries: list[dict[str, str]] = []
    for item, role in selected:
        assert item.exploration_id is not None
        pdir = pool.item_directory(item.exploration_id, item.name)
        patch_file = pdir / "workspace.patch"
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            checkout_display = item.code_workspace_path
        elif patch_file.is_file():
            checkout_display = f"archived snapshot (diff at {patch_file}; auto-restored on branch)"
        else:
            checkout_display = "archived git snapshot (auto-restored on branch)"
        entries.append(
            {
                "exploration_id": item.exploration_id,
                "name": item.name,
                "role": role,
                "mechanism_family": item.mechanism_family,
                "reusable_contributions": "; ".join(item.reusable_contributions),
                "code_workspace_path": checkout_display,
                "record_path": str(pdir / item.exploration_record_path),
            }
        )
    return entries


def _collect_peer_slot_activities(
    slots: list[ExplorerSlot],
    pool_items: list[ExplorationItem],
    *,
    viewer_slot_index: int,
) -> list[str]:
    """Summarize active peer Explorer slots' in-flight nodes, parent sets, skills, or live focuses."""
    items_by_id = {it.exploration_id: it for it in pool_items if it.exploration_id is not None}
    activities: list[str] = []
    for peer in slots:
        if peer.slot_index == viewer_slot_index:
            continue
        label = (
            peer.agent.agent_name
            if peer.agent is not None
            else (peer.saved_agent_name or f"explorer-{peer.slot_index + 1}")
        )
        skills_tag = ""
        if peer.agent is not None:
            peer_cfg = peer.agent.agent_runtime.agent_config
            if peer_cfg.skills:
                mounted = [s.slug for s in peer.agent.mounted_skills()]
                if mounted:
                    skills_tag += f", skills: {', '.join(mounted)}"
            if peer_cfg.knowledge:
                mounted_kbs = [kb.slug for kb in peer.agent.mounted_knowledge()]
                if mounted_kbs:
                    skills_tag += f", knowledge: {', '.join(mounted_kbs)}"
        if peer.active_item_id and peer.active_item_id in items_by_id:
            active_it = items_by_id[peer.active_item_id]
            if active_it.status not in ACTIVE_EXPLORATION_STATUSES:
                continue
            fam_txt = (
                f", family `{active_it.mechanism_family}`" if active_it.mechanism_family else ""
            )
            unique_parents = list(dict.fromkeys(active_it.parent_exploration_ids))
            parents_txt = ", ".join(f"#{pid}" for pid in unique_parents) or "root"
            merge_tag = " [multi-parent merge]" if len(unique_parents) > 1 else ""
            activities.append(
                f"`{label}` on `#{peer.active_item_id}` ({active_it.name}{fam_txt}, "
                f"parents: {parents_txt}{merge_tag}, step `{peer.state}`{skills_tag})"
            )
        elif (
            peer.state == ExplorerStep.SELECT_DIRECTION
            and peer.active_item_id is None
            and not peer.no_viable_direction_parked
            and peer.suggested_direction
        ):
            request = " ".join(peer.suggested_direction.split())
            preview = request[:140] + ("..." if len(request) > 140 else "")
            activities.append(
                f"`{label}` considering a request (unregistered){skills_tag}: {preview}"
            )
    return activities


def read_bounded_excerpt(path: Path, *, max_chars: int) -> str:
    """Read non-empty lines from `path` up to `max_chars` without breaking mid-line."""
    if not path.is_file():
        return ""
    with suppress(OSError):
        lines = [
            line.rstrip()
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
        if not lines:
            return ""
        collected: list[str] = []
        used = 0
        for line in lines:
            if used + len(line) + 1 > max_chars:
                break
            collected.append(line)
            used += len(line) + 1
        return "\n".join(collected)
    return ""
