# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""5-step `EXPLORER_STATE_GRAPH` driver with single-source SQLite recovery and blind-check gating.

Drives `1..20` symmetric `ExplorerSlot` coroutines across `STUDY <-> SELECT_DIRECTION <-> WORK <-> AWAIT_EXPERIMENT`
plus sole settlement gate `WORK -> BLIND_CHECK -> (SELECT_DIRECTION | WORK | STUDY)`.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.reporting import BASELINE_ID
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.exploration_pool import ACTIVE_EXPLORATION_STATUSES
from forersi.workflow_runtimes.exploration_pool import task_state as _ts
from forersi.workflow_runtimes.handoffs import briefing as _br
from forersi.workflow_runtimes.handoffs import turn_errors as _te
from forersi.workflow_runtimes.handoffs.register import append_working_register_reminder
from forersi.workflow_runtimes.knowledge.shared_docs import probe_network_reachability
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.workspaces import reclamation as _reclaim
from forersi.workflows.sidecar.checker.checker import PublicationCandidateSpec, SubmissionIntent

from .checkpoint import EXPLORERS_WORKGROUP_NAME, PendingCheckCheckpoint
from .state_machine import (
    EXPLORER_STATE_GRAPH,
    ExplorerSlot,
    ExplorerStep,
    PendingCheckSubmission,
    collect_peer_slot_activities,
    compute_desired_active_explorers,
)
from .tools import ExplorerAgent

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = ["ExplorerPoolDriver"]


class ExplorerPoolDriver:
    """Single owner of `ExplorerSlot` coroutines, slot scaling, and 5-step `EXPLORER_STATE_GRAPH` turns."""

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self.workflow = workflow
        self.slots: list[ExplorerSlot] = []
        self._slot_wake = asyncio.Event()
        self.has_published_blocker: bool = False
        self._slot_tasks: dict[int, asyncio.Task[None]] = {}
        self._slot_locks: dict[int, asyncio.Lock] = {}
        self._direction_selection_event = asyncio.Event()
        self._direction_selection_inflight: int = 0
        self._checker_fault_streaks: dict[str, int] = {}

    def _slot_lock(self, slot_index: int) -> asyncio.Lock:
        return self._slot_locks.setdefault(slot_index, asyncio.Lock())

    def notify_direction_selection_limit_changed(self) -> None:
        """Wake slots waiting to enter `SELECT_DIRECTION` after Coordinator/Watchdog tunes the cap."""
        self._direction_selection_event.set()

    async def _acquire_direction_selection_slot(self, slot: ExplorerSlot) -> bool:
        """Wait until concurrent `SELECT_DIRECTION` turns stay within the live dynamic cap (default 2)."""
        wf = self.workflow
        while True:
            if wf.should_stop_execution() or slot not in self.slots:
                return False
            limit = max(
                1,
                wf.effective_exploration_policy().max_concurrent_direction_selections,
            )
            if self._direction_selection_inflight < limit:
                self._direction_selection_inflight += 1
                return True
            self._direction_selection_event.clear()
            await wf.wait_for_first_signal(
                self._direction_selection_event.wait(),
                wf.stop_requested.wait(),
                wf.task.wait_for_stop(),
            )

    def _release_direction_selection_slot(self) -> None:
        self._direction_selection_inflight = max(0, self._direction_selection_inflight - 1)
        self._direction_selection_event.set()

    # Primary 5-step slot loop

    async def run_slot_loop(self, slot: ExplorerSlot, workspace_id: str) -> None:
        """Drive `slot` across `STUDY <-> SELECT_DIRECTION <-> WORK <-> AWAIT_EXPERIMENT` and `BLIND_CHECK`."""
        wf, guard = self.workflow, _te.MemberTurnFaultGuard()
        while not wf.should_stop_execution() and slot in self.slots:
            if await self._sleep_if_ineligible(slot, wake=self._slot_wake):
                continue
            if slot.state == ExplorerStep.AWAIT_EXPERIMENT:
                await self._run_await_experiment_step(slot)
                continue
            if (
                slot.state == ExplorerStep.SELECT_DIRECTION
                and slot.active_item_id is None
                and slot.suggested_direction is None
                and wf.checkpoint.requested_directions
            ):
                slot.suggested_direction = wf.checkpoint.requested_directions.pop(0)
                slot.no_viable_direction_parked = False
                wf.save_checkpoint()
            if (agent := await self._acquire_runnable_agent(slot, workspace_id)) is None:
                continue
            agent.bound_slot, agent.step_next_state = slot, None
            if slot.state == ExplorerStep.BLIND_CHECK:
                wf.publish_agent_states()
                await self.execute_blind_check_step(slot, agent)
                wf.save_checkpoint()
                wf.publish_agent_states()
                await self._rotate_slot_agent_if_needed(slot, agent)
            elif slot.state == ExplorerStep.SELECT_DIRECTION:
                if not await self._acquire_direction_selection_slot(slot):
                    break
                try:
                    if wf.should_stop_execution() or slot not in self.slots:
                        break
                    await self._run_llm_step_turn(slot, agent, fault_guard=guard)
                finally:
                    self._release_direction_selection_slot()
            else:
                await self._run_llm_step_turn(slot, agent, fault_guard=guard)

    async def _sleep_if_ineligible(self, slot: ExplorerSlot, *, wake: asyncio.Event) -> bool:
        """Park `slot` at 0 tokens when over cap, parked, or awaiting closeout."""
        wf = self.workflow
        desired, auth = self.desired_active_slots(), wf.authorized_explorer_slots()
        group = wf.workgroups.workgroups_by_name.get(EXPLORERS_WORKGROUP_NAME)
        seat = (
            slot.agent.agent_name
            if slot.agent
            else self.resolve_slot_seat_name(slot.slot_index, slot.saved_agent_name)
        )
        reserved = wf.saved_workgroup_member_names(EXPLORERS_WORKGROUP_NAME)
        has_mail = bool(slot.agent and slot.agent.inbox) or bool(
            group
            and group.has_saved_inbox_for(
                seat, role_prefix="explorer", extra_reserved_names=reserved
            )
        )
        was_parked = slot.no_viable_direction_parked
        slot.no_viable_direction_parked = slot.no_viable_direction_parked and not has_mail
        if was_parked and not slot.no_viable_direction_parked:
            self._clear_published_blocker()
        idle = slot.active_item_id is None
        has_dir = bool(slot.suggested_direction or wf.checkpoint.requested_directions)
        parked = (
            idle
            and slot.no_viable_direction_parked
            and slot.state == ExplorerStep.SELECT_DIRECTION
            and not has_dir
        )
        if parked and slot.slot_index < desired and not self.has_published_blocker:
            self.publish_all_parked_stall_if_needed(member=seat)
        over_cap = idle and slot.slot_index >= desired and not (has_mail and slot.slot_index < auth)
        if not (parked or over_cap or (wf.has_pending_closeout_request() and idle)):
            return False

        if idle and self._return_direction(slot):
            wf.save_checkpoint()
            self.wake_all(reconsider_parked=False)
        is_overflow = idle and slot.slot_index >= auth
        if slot.agent and (is_overflow or wf.agent_scheduler.is_agent_over_quota(slot.agent)):
            async with self._slot_lock(slot.slot_index):
                await self._retire_slot_agent_if_over_quota(slot, force_overflow=is_overflow)
        if is_overflow and slot.agent is None and self.slots and self.slots[-1] is slot:
            self._trim_idle_slots(auth, allow_current_task=True)
            wf.save_checkpoint()
            wf.publish_agent_states()
            await sync_workflow_sidebar_panes(wf)
            return True
        wf.publish_agent_states()
        if slot.agent is None:
            await sync_workflow_sidebar_panes(wf)
        await wf.wait_for_first_signal(
            wake.wait(), wf.stop_requested.wait(), wf.task.wait_for_stop()
        )
        return True

    async def _acquire_runnable_agent(
        self, slot: ExplorerSlot, workspace_id: str
    ) -> ExplorerAgent | None:
        wf = self.workflow
        try:
            agent = await self.ensure_slot_agent(slot, workspace_id)
            if (
                slot.state in (ExplorerStep.STUDY, ExplorerStep.REFLECT, ExplorerStep.SELECT_DIRECTION)
                and slot.active_item_id is None
                and agent.needs_boundary_seat_account_switch()
            ):
                await agent.apply_pending_seat_account_switch()
        except _te.AgentQuotaExhaustedError as err:
            if isinstance(err.agent, ExplorerAgent):
                await self.handle_explorer_quota_failover(slot, err.agent, err)
                return None
            wf.save_checkpoint()
            wf.publish_agent_states()
            if wf.agent_scheduler.has_healthy_role_quota(ExplorerAgent):
                return None
            raise
        if slot.agent is not agent or agent.agent_runtime.closed or agent.state.is_terminal:
            slot.agent = None if slot.agent is agent else slot.agent
            return None
        return agent

    async def _run_llm_step_turn(
        self, slot: ExplorerSlot, agent: ExplorerAgent, *, fault_guard: _te.MemberTurnFaultGuard
    ) -> None:
        """Execute one `STUDY`, `SELECT_DIRECTION`, or `WORK` turn and validate its state transition."""
        wf, spec = self.workflow, EXPLORER_STATE_GRAPH.get(slot.state)
        assert spec.template is not None
        agent.refresh_system_prompt(exploration_id=slot.active_item_id)
        try:
            if (
                agent.state == AgentState.SLEEPING
                and not agent.pending_tool_refresh
                and agent.agent_runtime.can_reuse_headless_turn()
            ):
                await agent.set_state(AgentState.QUEUED)
            prompt = await self.build_slot_step_prompt(slot, agent, template=spec.template)
            if slot.agent is not agent or agent.agent_runtime.closed or agent.state.is_terminal:
                slot.agent = None if slot.agent is agent else slot.agent
                return
            prior_bound, eid = agent.temporary_bound_node_ids, slot.active_item_id
            agent.temporary_bound_node_ids = (eid,) if (eid and eid != BASELINE_ID) else ()
            try:
                submitted = await agent.request_submission(prompt, spec.expected_tool_calls())
            finally:
                agent.temporary_bound_node_ids = prior_bound
            if not submitted or agent.step_next_state is None:
                msg = f"{agent.get_full_name()} did not call {sorted(spec.exit_tools)} in `{slot.state}`."
                raise _te.AgentStepSubmissionError(msg, agent=agent, step=str(slot.state))
            fault_guard.reset()
            nxt = agent.step_next_state
            EXPLORER_STATE_GRAPH.validate_transition(slot.state, nxt, trigger=str(slot.state))
            slot.state = nxt
            if nxt in (ExplorerStep.AWAIT_EXPERIMENT, ExplorerStep.BLIND_CHECK):
                self.wake_all(reconsider_parked=False)
            wf.save_checkpoint()
            if (post_err := agent.post_submission_quota_error) is not None:
                agent.post_submission_quota_error = None
                await self.handle_explorer_quota_failover(slot, agent, post_err)
            elif nxt != ExplorerStep.BLIND_CHECK:
                await self._rotate_slot_agent_if_needed(slot, agent)
        except _te.AgentKickedTurnError as kick:
            fault_guard.reset()
            self.apply_kick_transition(
                slot, preserve=slot.kick_preserve_node, reason=kick.directive.reason
            )
            wf.save_checkpoint()
        except _te.AgentTransientTurnError as err:
            if fault_guard.should_backoff_transient(max_attempts=wf.config.max_attempts):
                await asyncio.sleep(1.0)
                return
            with suppress(OSError, ValueError):
                ids = agent.active_usage_node_ids() or agent.temporary_bound_node_ids
                wf.record_member_turn_usage(agent, node_ids=ids)
            tag = f"explorer_transient_fault_paused(node=#{slot.active_item_id or 'unbound'},step={slot.state})"
            wf.request_watchdog_review(tag, urgent=True)
            wf.save_checkpoint()
            raise err
        except _te.AgentQuotaExhaustedError as err:
            await self.handle_explorer_quota_failover(slot, agent, err)
        except _te.AgentTurnError as err:
            if not _te.is_conversation_local_turn_fault(
                err, model_verified=agent.ensure_model_verified_from_history()
            ):
                raise
            await self._isolate_slot_turn_fault(slot, agent, err, fault_guard=fault_guard)
        except RuntimeError as err:
            if _te.is_closed_runtime_turn_race(
                err, agent, workflow_stopping=wf.should_stop_execution()
            ):
                slot.agent = None if slot.agent is agent else slot.agent
                return
            raise
        finally:
            if agent.state == AgentState.QUEUED:
                await agent.set_state(agent.idle_state)

    async def _run_await_experiment_step(self, slot: ExplorerSlot) -> None:
        """Zero-token wait until `Experimenter.submit_result` or `return_experiment` wakes `slot` to `WORK`."""
        wf, wid = self.workflow, slot.active_item_id
        if wid is None:
            slot.state = ExplorerStep.SELECT_DIRECTION
            return
        if slot.agent:
            slot.agent.step_next_state = None
            if slot.agent.can_retire_if_over_quota():
                async with self._slot_lock(slot.slot_index):
                    await self._retire_slot_agent_if_over_quota(slot)
        if slot.agent is None and not slot.saved_agent_name:
            bound = None
            with suppress(FileNotFoundError):
                bound = wf.exploration_pool.get(wid).explorer_name
            slot.saved_agent_name = self.resolve_slot_seat_name(slot.slot_index, bound)
        wf.publish_agent_states()
        if slot.agent is None:
            await sync_workflow_sidebar_panes(wf)
        await wf.experiments.wait_until_measured(wid)
        if wf.should_stop_execution():
            return
        if slot.state == ExplorerStep.AWAIT_EXPERIMENT and slot.active_item_id == wid:
            item = wf.exploration_pool.get(wid)
            retired = item.status == "retired"
            if retired:
                slot.active_item_id = None
                origins = EXPLORER_STATE_GRAPH.reset_origins
                nxt = (
                    slot.kick_reset_target
                    if slot.kick_reset_target in origins
                    else ExplorerStep.SELECT_DIRECTION
                )
            else:
                if not item.experiment_result and item.experiment_summary:
                    slot.feedback = item.experiment_summary
                nxt = ExplorerStep.WORK
            slot.kick_preserve_node, slot.kick_reset_target = False, None
            EXPLORER_STATE_GRAPH.validate_transition(
                slot.state,
                nxt,
                is_kick_reset=(retired and nxt in EXPLORER_STATE_GRAPH.reset_origins),
            )
            slot.state = nxt
            wf.save_checkpoint()
        if slot.agent:
            await self._rotate_slot_agent_if_needed(slot, slot.agent)

    # Unique BLIND_CHECK exit gate (Checker decides SELECT_DIRECTION | WORK | STUDY)

    async def execute_blind_check_step(self, slot: ExplorerSlot, agent: ExplorerAgent) -> None:
        """Run blind `Checker` review for accept or retire requests and route by Checker's verdict."""
        wf, pending = self.workflow, slot.pending_check
        if pending is None or slot.active_item_id is None:
            slot.state = ExplorerStep.WORK if slot.active_item_id else ExplorerStep.SELECT_DIRECTION
            return
        eid, pool = pending.exploration_id, wf.exploration_pool
        item = pool.get(eid)
        is_base = eid == BASELINE_ID
        is_retire, is_finish = pending.intent == "retire", pending.intent == "finish"
        submission_intent: SubmissionIntent = (
            "finish" if is_finish else ("retire" if is_retire else "promote")
        )
        spec = PublicationCandidateSpec(
            exploration_id=eid,
            submission_intent=submission_intent,
            is_baseline=is_base,
            publish=not is_retire,
            is_finish=is_finish,
            requested_adopted_conditions=() if is_retire else pending.adopted_conditions,
            author_claim_headline=(
                f"[Retire request] {pending.summary}".strip()
                if is_retire
                else pending.summary
            ),
        )
        try:
            check, c_name, c_model = await wf.checker_sidecar.review_publication(
                [spec], author=agent
            )
            self._checker_fault_streaks.pop(eid, None)
        except _te.AgentTurnError as err:
            if not _te.is_conversation_local_turn_fault(err, include_exhausted_transient=True):
                raise
            streak = self._checker_fault_streaks[eid] = self._checker_fault_streaks.get(eid, 0) + 1
            slot.active_item_id, slot.pending_check = eid, pending
            slot.state = ExplorerStep.BLIND_CHECK
            wf.save_checkpoint()
            wf.request_watchdog_review(
                f"blind_checker_turn_fault(node=#{eid},streak={streak})", urgent=True
            )
            if streak < 3:
                logger.warning("Blind Checker fault on #{} ({}/3); retrying: {}", eid, streak, err)
                await asyncio.sleep(2.0)
                return
            self._checker_fault_streaks.pop(eid, None)
            raise

        verdict = check.verdicts[0]
        raw_out, raw_next = verdict.outcome, verdict.next_step
        feedback = (verdict.feedback or verdict.reason).strip()
        is_accept = raw_out == "accept"
        is_ret = not is_base and raw_out == "retire"
        meta: dict[str, Any] = {
            "checker_name": c_name,
            "checker_model": c_model,
            "checker_conclusion": verdict.reason.strip(),
        }
        if pending.reusable_contributions is not None:
            meta["reusable_contributions"] = list(pending.reusable_contributions)

        if is_accept:
            adoptable = set(item.adoptable_conditions)
            adopted = [] if is_base else [c for c in pending.adopted_conditions if c in adoptable]
            pool.update(eid, {**meta, "status": "mature", "adopted_conditions": adopted})
            wf.checkpoint.baseline_settled = wf.checkpoint.baseline_settled or is_base
            await wf.handle_approved_candidate_closeout(
                eid,
                item,
                is_base=is_base,
                is_finish=is_finish,
                stop_confirmation=check.stop_confirmation,
                reason=verdict.reason,
                adopted=adopted,
            )
        else:
            if is_ret:
                await asyncio.to_thread(_reclaim.archive_pool_item_workspace, pool, item)
                meta["status"] = "retired"
                meta["branch_stop_reason"] = verdict.reason.strip()
                pool.update(eid, meta)
                await asyncio.to_thread(
                    _reclaim.reclaim_retired_workspaces,
                    pool,
                    wf.workspaces_directory,
                    protected_parent_ids=wf.live_protected_workspace_ids(),
                    shared_cache=wf.shared_cache,
                )
            else:
                pool.update(eid, {**meta, "status": "exploring"})
                slot.pending_check, slot.feedback = None, feedback

        settled = is_accept or is_ret
        if settled:
            wf.notify_knowledge_curation_progress()
            slot.active_item_id, slot.pending_check = None, None
            slot.feedback = (
                f"Node #{eid} ({raw_out}) Checker feedback: {feedback}" if feedback else None
            )
            if raw_next == "study":
                nxt = ExplorerStep.STUDY
            elif raw_next == "reflect":
                nxt = ExplorerStep.REFLECT
            else:
                nxt = ExplorerStep.SELECT_DIRECTION
        else:
            if raw_next == "study":
                nxt = ExplorerStep.STUDY
            elif raw_next == "reflect":
                nxt = ExplorerStep.REFLECT
            else:
                nxt = ExplorerStep.WORK
        EXPLORER_STATE_GRAPH.validate_transition(ExplorerStep.BLIND_CHECK, nxt)
        slot.state = nxt
        if settled:
            self.wake_all()

    # Single-source SQLite recovery, scaling, and prompt assembly

    def restore_from_checkpoint(self) -> None:
        """Restore seat names from `checkpoint.json` and derive ALL active bindings from `lineage.sqlite3`."""
        wf, pool, dstep = self.workflow, self.workflow.exploration_pool, self.default_reset_origin()
        self.slots = [
            ExplorerSlot(
                slot_index=i,
                saved_agent_name=self.resolve_slot_seat_name(i, n or None),
                state=dstep,
            )
            for i, n in enumerate(wf.checkpoint.explorer_pool_agents)
        ]
        for item in pool.list():
            eid = item.exploration_id
            if not eid or item.status not in (
                "exploring",
                "queued_for_experiment",
                "experimenting",
                "pending_confirmation",
            ):
                continue
            saved_pending = (
                wf.checkpoint.pending_checks.get(eid)
                if item.status == "pending_confirmation"
                else None
            )
            restored_pending: PendingCheckSubmission | None = None
            if item.status == "pending_confirmation":
                if saved_pending is not None:
                    restored_pending = PendingCheckSubmission(
                        exploration_id=eid,
                        intent=saved_pending.intent,
                        summary=saved_pending.summary,
                        adopted_conditions=tuple(saved_pending.adopted_conditions),
                        reusable_contributions=(
                            tuple(saved_pending.reusable_contributions)
                            if saved_pending.reusable_contributions is not None
                            else None
                        ),
                    )
                    step = ExplorerStep.BLIND_CHECK
                else:
                    pool.update(eid, status="exploring")
                    step = ExplorerStep.WORK
            elif item.status in ("queued_for_experiment", "experimenting"):
                step = ExplorerStep.AWAIT_EXPERIMENT
            else:
                step = ExplorerStep.WORK
            free = [s for s in self.slots if s.active_item_id is None]
            matched = [
                s for s in free if item.explorer_name and s.saved_agent_name == item.explorer_name
            ]
            target = matched[0] if matched else (free[0] if free else None)
            if target is None:
                target = ExplorerSlot(slot_index=len(self.slots), state=step)
                self.slots.append(target)
            target.active_item_id, target.state, target.pending_check = eid, step, restored_pending
            if not target.saved_agent_name:
                target.saved_agent_name = self.resolve_slot_seat_name(
                    target.slot_index, item.explorer_name
                )
        self._trim_idle_slots(wf.authorized_explorer_slots())

    def snapshot_pending_checks(self) -> dict[str, PendingCheckCheckpoint]:
        """Serialize active in-flight `BLIND_CHECK` submissions for pause/resume continuity."""
        out: dict[str, PendingCheckCheckpoint] = {}
        for slot in self.slots:
            pending = slot.pending_check
            if (
                pending is None
                or slot.active_item_id is None
                or slot.state != ExplorerStep.BLIND_CHECK
            ):
                continue
            out[pending.exploration_id] = PendingCheckCheckpoint(
                exploration_id=pending.exploration_id,
                intent=pending.intent,
                summary=pending.summary,
                adopted_conditions=list(pending.adopted_conditions),
                reusable_contributions=(
                    list(pending.reusable_contributions)
                    if pending.reusable_contributions is not None
                    else None
                ),
            )
        return out

    def snapshot_agent_names(self) -> list[str]:
        """Serialize ordered Explorer seat names for `checkpoint.json` (zero shadow slot state)."""
        out: list[str] = []
        for s in self.slots:
            if s.agent and not s.agent.state.is_terminal:
                out.append(s.agent.agent_name)
            elif s.saved_agent_name or s.active_item_id is not None:
                out.append(s.saved_agent_name or self.resolve_slot_seat_name(s.slot_index))
        return out

    def desired_active_slots(self) -> int:
        """Compute current dynamic active `Explorer` slot target (`1..authorized_max`)."""
        wf, cp = self.workflow, self.workflow.checkpoint
        max_s = wf.authorized_explorer_slots()
        raw_base = wf.agent_scheduler.max_concurrent_role(ExplorerAgent)
        base_q = max_s if raw_base == "unlimited" else max(1, min(max_s, int(raw_base)))
        elastic = wf.agent_scheduler.is_role_elastic(ExplorerAgent)
        return compute_desired_active_explorers(
            authorized_max_slots=max_s,
            baseline_ready=bool(cp.baseline_settled),
            suggested_orthogonal_tracks=cp.suggested_orthogonal_tracks,
            requested_directions_count=self._pending_directions_count(),
            in_flight_bound_slots=sum(1 for s in self.slots if s.active_item_id is not None),
            greenfield_baseline_pending=(wf.is_greenfield_task() and not cp.baseline_settled),
            base_role_quota=base_q,
            passive_waiting_slots=sum(1 for s in self.slots if s.is_waiting_externally)
            if elastic
            else 0,
            elastic_slots=elastic,
        )

    def resolve_slot_seat_name(self, slot_index: int, explicit_name: str | None = None) -> str:
        return self.workflow.resolve_workgroup_seat_name(
            EXPLORERS_WORKGROUP_NAME, "explorer", slot_index + 1, explicit_name=explicit_name
        )

    def active_slot_agent_names(self) -> list[str]:
        """Return logical `Explorer` seat names across live workers and sleeping/waiting slots."""
        wf = self.workflow
        desired = self.desired_active_slots() if wf.task.current_task is not None else 0
        raw: list[str] = []
        if self.slots:
            for s in tuple(self.slots):
                if s.agent and not s.agent.agent_runtime.closed and not s.agent.state.is_terminal:
                    raw.append(s.agent.agent_name)
                elif s.saved_agent_name or s.active_item_id is not None or s.slot_index < desired:
                    raw.append(self.resolve_slot_seat_name(s.slot_index, s.saved_agent_name))
        else:
            saved = list(wf.checkpoint.explorer_pool_agents)
            for i in range(max(len(saved), desired)):
                raw.append(self.resolve_slot_seat_name(i, saved[i] if i < len(saved) else None))
        return list(dict.fromkeys(n for n in raw if n))

    def ensure_slot_capacity(self, max_slots: int) -> None:
        """Align `self.slots` with `max_slots` and spawn worker coroutines."""
        wf, cap = self.workflow, max(1, int(max_slots))
        self._trim_idle_slots(cap)
        while len(self.slots) < cap:
            # Brand-new cold-start slots start symmetrically in lock-free `STUDY` so late-joining
            # Explorers can orient on code, verifiers, SharedCache, and external literature before
            # claiming a direction (and may leave `STUDY` immediately once grounded).
            self.slots.append(ExplorerSlot(slot_index=len(self.slots), state=ExplorerStep.STUDY))
        if (wid := wf.active_pool_workspace_id) is None or wf.should_stop_execution():
            return
        for s in sorted(self.slots, key=lambda x: (x.active_item_id is None, x.slot_index)):
            if (ex := self._slot_tasks.get(s.slot_index)) is None or ex.done():
                self._slot_tasks[s.slot_index] = wf.spawn_pool_worker_task(
                    self.run_slot_loop(s, wid)
                )

    def clear_slot_tasks(self) -> None:
        self._slot_tasks.clear()

    def is_all_slots_parked(self) -> bool:
        """Return `True` when every eligible Explorer slot is parked with zero active items or queue."""
        if (
            self._pending_directions_count() > 0
            or self.workflow.experiments.fifo_queue
            or any(s.active_item_id is not None for s in self.slots)
        ):
            return False
        desired = max(1, min(self.desired_active_slots(), len(self.slots)))
        eligible = self.slots[:desired]
        return bool(eligible) and all(
            s.no_viable_direction_parked and s.state == ExplorerStep.SELECT_DIRECTION
            for s in eligible
        )

    def publish_all_parked_stall_if_needed(
        self,
        *,
        member: str = "",
        reason: str = "",
    ) -> bool:
        """Publish `experiment_blocker` and trigger urgent Watchdog review when all Explorer slots stall."""
        if not self.is_all_slots_parked():
            return False
        desired = max(1, min(self.desired_active_slots(), len(self.slots)))
        summary = " ".join(reason.split())[:180] or "no viable direction reported"
        blocker = (
            f"All {desired} active Explorer slot(s) parked via report_no_viable_direction "
            f"({summary})"
        )
        if not self.has_published_blocker and not self.workflow.storage_abandoned:
            with suppress(OSError, PermissionError):
                self.workflow.exploration_pool.set_experiment_blocker(blocker)
                self.has_published_blocker = True
        member_tag = member.strip() or "explorers"
        self.workflow.request_watchdog_review(
            f"all_explorer_slots_parked(slots={desired},member={member_tag},reason={summary})",
            urgent=True,
        )
        if self.workflow.is_resident_coordinator_enabled():
            self.workflow.emit_coordinator_event(
                kind="escalation_request",
                source="explorer-impasse",
                coalesce_key="all_slots_parked_impasse",
                summary=blocker,
            )
        return True

    def _clear_published_blocker(self) -> None:
        if self.has_published_blocker and not self.workflow.storage_abandoned:
            self.has_published_blocker = False
            with suppress(OSError, PermissionError):
                self.workflow.exploration_pool.set_experiment_blocker(None)

    def wake_all(self, *, reconsider_parked: bool = True) -> None:
        """Wake waiting `ExplorerSlot` coroutines."""
        if reconsider_parked:
            for s in self.slots:
                s.no_viable_direction_parked = False
        if (
            reconsider_parked
            or self._pending_directions_count() > 0
            or not self.is_all_slots_parked()
        ):
            self._clear_published_blocker()
        prior, self._slot_wake = self._slot_wake, asyncio.Event()
        prior.set()

    async def build_slot_step_prompt(
        self, slot: ExplorerSlot, agent: ExplorerAgent, *, template: str
    ) -> str:
        """Assemble the active 5-step prompt with mtime-sorted `SharedCache` and visible peer state."""
        wf, pool = self.workflow, self.workflow.exploration_pool
        if not wf.checkpoint.network_reachability:
            wf.checkpoint.network_reachability = await asyncio.to_thread(probe_network_reachability)
        items = pool.list()
        lit, repos = await asyncio.to_thread(
            _list_recent_cache_entries, wf.shared_cache.literature_dir, wf.shared_cache.repos_dir
        )
        hdr = {
            "viewer_workgroup": agent.workgroup.workgroup_name,
            "viewer_member": agent.get_full_name(),
        }
        user_hdr = wf.render_role_prompt("common/user.j2", hdr, exploration_id=slot.active_item_id)
        reanchor_due, compaction_due = agent.reanchor_due, agent.compaction_reanchor_due
        agent.dispatched_step_turns += 1
        reanchor = [
            wf.operator_intent_path,
            *resolve_principle_paths(("eval", "oversight", "code_style")),
        ]
        if wf.reference_landmarks_path.is_file():
            reanchor.insert(1, wf.reference_landmarks_path)
        ctx: dict[str, Any] = {
            "feedback": slot.feedback,
            **agent.seat_prompt_knowledge_context(wf.knowledge_store),
            "comparison_catalog": wf.comparison_catalog_summary(),
            "peer_slot_activities": collect_peer_slot_activities(
                self.slots, items, viewer_slot_index=slot.slot_index
            ),
            "reference_directories": [str(r.directory.resolve()) for r in wf.reference_sessions],
            "cached_literature_names": list(lit),
            "cached_repo_names": list(repos),
            "time_budget_seconds": _ts.resolve_effective_time_budget(wf.session_directory),
            "is_greenfield": wf.is_greenfield_task(),
            "has_baseline": wf.has_baseline_item(),
            "compaction_reanchor_due": compaction_due,
            "principle_reanchor_paths": reanchor,
        }
        active = next((i for i in items if i.exploration_id == slot.active_item_id), None)
        ws_str = active.code_workspace_path if active else ""
        ws = Path(ws_str).resolve() if (ws_str and Path(ws_str).is_dir()) else None
        if slot.state == ExplorerStep.STUDY:
            ctx.update(
                study_rounds=wf.checkpoint.study_rounds,
                active_item=active,
                active_workspace_path=str(ws) if ws else None,
            )
        elif slot.state == ExplorerStep.REFLECT:
            ctx.update(
                active_item=active,
                active_workspace_path=str(ws) if ws else None,
            )
        elif slot.state == ExplorerStep.SELECT_DIRECTION:
            ctx.update(suggested_direction=slot.suggested_direction)
        elif slot.state == ExplorerStep.WORK and active and slot.active_item_id:
            item_dir = pool.item_directory(slot.active_item_id, active.name)
            by_id = {i.exploration_id: i for i in items if i.exploration_id}
            p_ws = [
                (pid, p.code_workspace_path)
                for pid in active.parent_exploration_ids
                if (p := by_id.get(pid))
                and p.code_workspace_path
                and Path(p.code_workspace_path).is_dir()
            ]
            ctx.update(
                exploration_item=active,
                exploration_record_path=item_dir / active.exploration_record_path,
                artifacts_directory=item_dir / "artifacts",
                parent_workspaces=p_ws,
                provisioned_from_parent_id=active.provisioned_from_parent_id,
                experiment_results=active.results_for_viewer("explorer"),
            )
        body = wf.render_role_prompt(template, ctx, exploration_id=slot.active_item_id)
        return await asyncio.to_thread(
            append_working_register_reminder,
            merge_prompts([user_hdr, body]),
            wf.session_directory,
            active_step=str(slot.state),
            active_member=agent.get_full_name(),
            compaction_events=agent.observed_compaction_events,
            compaction_reanchor_due=reanchor_due,
            active_workspace=ws,
            default_topics=("eval", "oversight", "code_style"),
            items=tuple(items),
        )

    # Kick resets, seat lifecycle, compaction rotation, and quota failover

    def default_reset_origin(self) -> ExplorerStep:
        ready = self.workflow.checkpoint.baseline_settled or self.workflow.has_baseline_item()
        return ExplorerStep.SELECT_DIRECTION if ready else ExplorerStep.STUDY

    def apply_kick_transition(self, slot: ExplorerSlot, *, preserve: bool, reason: str) -> None:
        """Apply in-flight or resting Watchdog kick reset cleanly onto the 5-step graph."""
        wf, pool = self.workflow, self.workflow.exploration_pool
        prior, eid, in_place = slot.state, slot.active_item_id, False
        if (preserve or eid == BASELINE_ID) and eid:
            with suppress(FileNotFoundError):
                if pool.get(eid).status == "pending_confirmation":
                    pool.update(eid, status="exploring")
            target = ExplorerStep.STUDY if prior == ExplorerStep.STUDY else ExplorerStep.WORK
            in_place = target == prior
        else:
            if eid and eid != BASELINE_ID:
                with suppress(FileNotFoundError):
                    if pool.get(eid).status in ACTIVE_EXPLORATION_STATUSES:
                        pool.update(
                            eid,
                            status="retired",
                            branch_stop_reason=f"Watchdog circuit-breaker respawn: {reason}",
                        )
                        wf.notify_knowledge_curation_progress()
            slot.active_item_id = slot.pending_check = slot.feedback = None
            if self._return_direction(slot):
                self.wake_all(reconsider_parked=False)
            origins = EXPLORER_STATE_GRAPH.reset_origins
            target = (
                slot.kick_reset_target
                if slot.kick_reset_target in origins
                else self.default_reset_origin()
            )
        slot.kick_reset_target = None
        slot.kick_preserve_node = slot.no_viable_direction_parked = False
        use_kick = target in EXPLORER_STATE_GRAPH.reset_origins or in_place
        if use_kick or target != prior:
            EXPLORER_STATE_GRAPH.validate_transition(
                prior,
                target,
                trigger="kick_and_respawn",
                is_kick_reset=use_kick,
                preserve_in_place=in_place,
            )
        slot.state = target

    async def ensure_slot_agent(
        self, slot: ExplorerSlot, workspace_id: str, *, park_idle: bool = False
    ) -> ExplorerAgent:
        """Ensure one live quota-eligible `ExplorerAgent` bound to `slot`."""
        wf = self.workflow
        async with self._slot_lock(slot.slot_index):
            group = wf.workgroups.ensure(EXPLORERS_WORKGROUP_NAME)
            await group.reactivate_members(wf)
            if (ex := slot.agent) is not None:
                alive = not ex.agent_runtime.closed and not ex.state.is_terminal
                if alive and not await self._retire_slot_agent_if_over_quota(slot):
                    group.drain_saved_inbox_into(
                        ex,
                        role_prefix="explorer",
                        extra_reserved_names=wf.saved_workgroup_member_names(
                            EXPLORERS_WORKGROUP_NAME
                        ),
                    )
                    return ex
                if not alive:
                    slot.agent = None
            pref_s, pref_p = slot.preferred_settings, slot.preferred_profile
            if (pref_s is None or pref_p is None) and slot.saved_agent_name:
                cfg = wf.resolve_saved_member_agent_config(
                    ExplorerAgent.role_name, slot.saved_agent_name
                )
                if cfg is not None:
                    pref_s = pref_s or (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
                    if pref_p is None and (cfg.specialty or cfg.skills or cfg.knowledge):
                        pref_p = (cfg.specialty, cfg.skills, cfg.knowledge)
            init_st = (
                AgentState.WAITING
                if slot.is_waiting_externally
                else (AgentState.SLEEPING if park_idle else None)
            )
            seat_name = self.resolve_slot_seat_name(slot.slot_index, slot.saved_agent_name)
            created = await wf.agent_scheduler.create_agent(
                agent_class=ExplorerAgent,
                workgroup=group,
                workflow=wf,
                workspace_id=workspace_id,
                is_entry_agent=False,
                initial_state=init_st,
                saved_agent_name=seat_name,
                preferred_settings=pref_s,
                preferred_profile=pref_p,
            )
            slot.agent = created
            slot.saved_agent_name = created.agent_name
            created.bound_slot = slot
            if slot.active_item_id is not None:
                with suppress(FileNotFoundError):
                    bound = wf.exploration_pool.get(slot.active_item_id)
                    if (
                        bound.status in ACTIVE_EXPLORATION_STATUSES
                        and bound.explorer_name != created.agent_name
                    ):
                        rt = created.agent_runtime
                        model = (
                            rt.model_selection()[0] or rt.agent_config.model or bound.explorer_model
                        )
                        wf.exploration_pool.update(
                            slot.active_item_id,
                            explorer_name=created.agent_name,
                            explorer_model=model,
                        )
                        wf.request_report_refresh()
            wf.save_checkpoint()
            wf.publish_agent_states()
            return created

    async def rotate_over_quota_idle_agents(self) -> None:
        """Retire idle over-quota `Explorer` agents and wake slot loops asynchronously."""
        wf, desired = (
            self.workflow,
            self.desired_active_slots(),
        )
        retired = False
        order = sorted(
            tuple(self.slots),
            key=lambda s: (s.active_item_id is not None or s.slot_index < desired, -s.slot_index),
        )
        for slot in order:
            if (ag := slot.agent) is None:
                continue
            if ag.agent_runtime.closed:
                slot.agent = None
                continue
            if not ag.can_retire_if_over_quota():
                continue
            async with self._slot_lock(slot.slot_index):
                if await self._retire_slot_agent_if_over_quota(slot):
                    retired = True
        if retired:
            self._trim_idle_slots(wf.authorized_explorer_slots())
            wf.save_checkpoint()
            wf.publish_agent_states()
            self.wake_all(reconsider_parked=False)

    async def handle_explorer_quota_failover(
        self, slot: ExplorerSlot, agent: ExplorerAgent, error: _te.AgentQuotaExhaustedError
    ) -> None:
        """Fail over onto backup quota or pause `agent` without losing in-flight node state."""
        wf, prior_full, prior_short = self.workflow, agent.get_full_name(), agent.agent_name
        successor, doc, had_history = "", None, False

        async def _prepare() -> None:
            nonlocal successor, doc, had_history
            slot.agent = None
            had_history, successor = await _br.prepare_quota_failover_successor(
                wf, agent, force_history=(slot.active_item_id is not None)
            )
            slot.saved_agent_name = successor
            if had_history:
                doc = await asyncio.to_thread(
                    _br.build_default_boundary_briefing, agent, kind="boundary"
                )

        live = agent if prior_short in agent.workgroup.agents else None
        if not await wf.resolve_quota_exhaustion(
            live, error, required_roles=(ExplorerAgent,), before_replace=_prepare
        ):
            raise error
        if had_history:
            await _br.finalize_quota_failover_handoff(
                wf,
                agent,
                prior_short=prior_short,
                prior_full=prior_full,
                successor_short=successor,
                error=error,
                briefing=doc,
            )

    def _pending_directions_count(self) -> int:
        return len(self.workflow.checkpoint.requested_directions) + sum(
            1 for s in self.slots if s.active_item_id is None and bool(s.suggested_direction)
        )

    def _return_direction(self, slot: ExplorerSlot) -> bool:
        if not (direction := slot.suggested_direction):
            return False
        slot.suggested_direction = None
        dirs = self.workflow.checkpoint.requested_directions
        if direction in dirs:
            dirs.remove(direction)
        dirs.insert(0, direction)
        return True

    def _trim_idle_slots(self, max_slots: int, *, allow_current_task: bool = False) -> None:
        cap, current, returned = max(1, int(max_slots)), None, False
        with suppress(RuntimeError):
            current = asyncio.current_task()
        while len(self.slots) > cap:
            tail = self.slots[-1]
            lock, worker = (
                self._slot_locks.get(tail.slot_index),
                self._slot_tasks.get(tail.slot_index),
            )
            busy = (
                tail.active_item_id is not None
                or tail.agent is not None
                or bool(lock and lock.locked())
            )
            if busy or (not allow_current_task and worker is current):
                break
            self.slots.pop()
            if tail.saved_agent_name:
                _br.archive_unspawned_member_retirement(
                    self.workflow, EXPLORERS_WORKGROUP_NAME, tail.saved_agent_name
                )
            returned = self._return_direction(tail) or returned
            self._slot_tasks.pop(tail.slot_index, None)
            self._slot_locks.pop(tail.slot_index, None)
            if worker and worker is not current and not worker.done():
                worker.cancel()
        if returned:
            self.wake_all(reconsider_parked=False)

    async def _isolate_slot_turn_fault(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        error: _te.AgentTurnError,
        *,
        fault_guard: _te.MemberTurnFaultGuard,
    ) -> None:
        eid = slot.active_item_id
        streak = fault_guard.record_local_fault(f"{slot.state}:{eid or 'unbound'}")
        reason = f"Conversation turn fault in {slot.state}: {error}"
        if eid and streak == 2 and eid != BASELINE_ID:
            doc = await asyncio.to_thread(
                _br.build_default_boundary_briefing, agent, kind="boundary"
            )
            await self._handoff_slot_seat(slot, agent, reason=reason, briefing=doc, planned=False)
            return
        await _te.isolate_local_worker_fault(agent, reason=f"{slot.state}: {error}")
        self.workflow.save_checkpoint()
        if streak != 1:
            fault_guard.reset()
            raise error

    async def _handoff_slot_seat(
        self,
        slot: ExplorerSlot,
        agent: ExplorerAgent,
        *,
        reason: str,
        briefing: _br.Turn1Briefing | None = None,
        planned: bool = True,
    ) -> str:
        successor = await _br.retire_agent_onto_successor_seat(
            agent, reason=reason, briefing=briefing, planned=planned
        )
        slot.agent, slot.saved_agent_name = None, successor
        self.workflow.save_checkpoint()
        self.workflow.publish_agent_states()
        return successor

    async def _retire_slot_agent_if_over_quota(
        self, slot: ExplorerSlot, *, force_overflow: bool = False
    ) -> bool:
        if (ag := slot.agent) is None:
            return False
        if force_overflow:
            busy = (
                ag.foreground_turn_lock.locked()
                or ag.agent_runtime.turn_active
                or ag.state.is_terminal
            )
            if busy:
                return False
            await ag.workgroup.discard_member(ag, forget_saved_name=True, record_retired=True)
            slot.agent = slot.saved_agent_name = None
        else:
            if not ag.can_retire_if_over_quota():
                return False
            if slot.active_item_id is not None:
                # Preserve agents holding an active in-flight node across headcount shrinks;
                # only hand off mid-node when the agent's model was removed (quota == 0) or depleted.
                sched = self.workflow.agent_scheduler
                sched_slot = sched.active_agents.get(ag) or sched.dormant_agents.get(ag)
                if sched_slot is not None:
                    role_cls, settings = sched_slot
                    limit = sched.quotas.get(role_cls, {}).get(settings, 0)
                    if limit != 0 and not sched.is_pair_exhausted(settings[0], settings[1]):
                        return False
            if (
                slot.slot_index < self.workflow.authorized_explorer_slots()
                or slot.active_item_id is not None
            ):
                doc = await asyncio.to_thread(
                    _br.build_default_boundary_briefing, ag, kind="boundary"
                )
                reason = f"Live model switch from {ag.get_full_name()}"
                await self._handoff_slot_seat(slot, ag, reason=reason, briefing=doc, planned=False)
            else:
                if not await ag.retire_if_over_quota():
                    return False
                slot.agent = slot.saved_agent_name = None
                self.workflow.save_checkpoint()
        slot.preferred_settings = slot.preferred_profile = None
        return True

    async def _rotate_slot_agent_if_needed(self, slot: ExplorerSlot, agent: ExplorerAgent) -> bool:
        """Rotate `agent` onto its successor seat only on the unified 2x 512K compaction 55% watermark."""
        if (reason := _br.check_boundary_rotation_due(agent)) is None:
            return False
        wf = self.workflow
        async with self._slot_lock(slot.slot_index):
            if slot.agent is not agent or agent.state.is_terminal:
                return False
            cfg = agent.agent_runtime.agent_config
            active = wf.agent_scheduler.active_agents.get(agent)
            fallback = (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
            slot.preferred_settings = active[1] if active else fallback
            slot.preferred_profile = (agent.specialty, cfg.skills, cfg.knowledge)
            pending_acct = agent.needs_boundary_seat_account_switch()
            successor = await self._handoff_slot_seat(slot, agent, reason=reason, planned=True)
            if pending_acct:
                from forersi.agent_runtimes.account_profiles import bind_member_session_oauth_lease

                await asyncio.to_thread(
                    bind_member_session_oauth_lease,
                    cfg.harness,
                    wf.session_directory,
                    EXPLORERS_WORKGROUP_NAME,
                    successor,
                    default_model=cfg.model,
                    allow_idle_ignition=True,
                )
            return True


def _list_recent_cache_entries(
    lit_dir: Path | None, repos_dir: Path | None, *, limit: int = 10
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """List `SharedCache` literature and repos sorted by newest modification time first."""

    def _recent(d: Path | None, *, dirs_only: bool) -> tuple[str, ...]:
        if not d or not d.is_dir():
            return ()
        ranked: list[tuple[float, str]] = []
        with suppress(OSError):
            for e in d.iterdir():
                if not e.name.startswith(".") and (not dirs_only or e.is_dir()):
                    with suppress(OSError):
                        ranked.append((e.stat().st_mtime, e.name))
        ranked.sort(key=lambda pair: (-pair[0], pair[1]))
        return tuple(name for _, name in ranked[:limit])

    return _recent(lit_dir, dirs_only=False), _recent(repos_dir, dirs_only=True)
