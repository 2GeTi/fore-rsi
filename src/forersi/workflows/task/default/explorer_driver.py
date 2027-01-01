# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""6-step `EXPLORER_STATE_GRAPH` driver with single-source SQLite recovery and blind-check gating.

Drives `1..20` symmetric `ExplorerSlot` coroutines across `STUDY <-> SELECT_DIRECTION <-> WORK <-> AWAIT_EXPERIMENT`
plus sole settlement gate `WORK -> BLIND_CHECK -> (SELECT_DIRECTION | WORK | STUDY)`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.usage.transcript_heritage import resolve_logical_seat_identity
from forersi.reporting import BASELINE_ID
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    SETTLED_EXPLORATION_STATUSES,
    ExplorationItem,
)
from forersi.workflow_runtimes.exploration_pool import task_state as _ts
from forersi.workflow_runtimes.handoffs import briefing as _br
from forersi.workflow_runtimes.handoffs import turn_errors as _te
from forersi.workflow_runtimes.handoffs.register import append_working_register_reminder
from forersi.workflow_runtimes.knowledge.shared_docs import probe_network_reachability
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.workspaces import reclamation as _reclaim
from forersi.workflows.sidecar.checker.checker import PublicationCandidateSpec

from .checkpoint import EXPLORERS_WORKGROUP_NAME, PendingCheckCheckpoint
from .state_machine import (
    EXPLORER_STATE_GRAPH,
    ExplorerSlot,
    ExplorerStep,
    PendingCheckSubmission,
    choose_exploration_lens,
    collect_peer_slot_activities,
    compute_desired_active_explorers,
    summarize_lineage_concentration,
)
from .tools import ExplorerAgent

if TYPE_CHECKING:
    from .workflow import TaskDefaultWorkflow

__all__ = ["ExplorerPoolDriver"]


class ExplorerPoolDriver:
    """Single owner of `ExplorerSlot` coroutines, slot scaling, and 6-step `EXPLORER_STATE_GRAPH` turns."""

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self.workflow = workflow
        self.slots: list[ExplorerSlot] = []
        self._slot_wake = asyncio.Event()
        self._slot_tasks: dict[int, asyncio.Task[None]] = {}
        self._slot_locks: dict[int, asyncio.Lock] = {}
        self._direction_selection_event = asyncio.Event()
        self._direction_selection_epoch: int = 0
        self._direction_selection_inflight: int = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._auto_allocate_lock = asyncio.Lock()
        self._checker_fault_streaks: dict[str, int] = {}

    def _capture_loop(self) -> asyncio.AbstractEventLoop | None:
        with suppress(RuntimeError):
            loop = asyncio.get_running_loop()
            if not loop.is_closed():
                self._loop = loop
                return loop
        return self._loop

    def _run_on_loop_threadsafe(self, callback: Callable[[], object]) -> None:
        running: asyncio.AbstractEventLoop | None = None
        with suppress(RuntimeError):
            running = asyncio.get_running_loop()
        if running is not None:
            if not running.is_closed():
                self._loop = running
            callback()
            return
        loop = self._loop
        if loop is not None and not loop.is_closed():
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(callback)
            return
        callback()

    def _signal_direction_selection_waiters(self) -> None:
        def _do_signal() -> None:
            self._direction_selection_epoch += 1
            prior, self._direction_selection_event = (
                self._direction_selection_event,
                asyncio.Event(),
            )
            prior.set()

        self._run_on_loop_threadsafe(_do_signal)

    def slot_has_committed_direction(self, slot: ExplorerSlot) -> bool:
        """Return `True` when `slot` owns an active node whose direction is already committed."""
        if slot.active_item_id is None:
            return False
        with suppress(FileNotFoundError):
            return bool(self.workflow.exploration_pool.get(slot.active_item_id).direction_committed)
        return False

    async def _maybe_auto_allocate_node(self, slot: ExplorerSlot, agent: ExplorerAgent) -> None:
        """Auto-allocate `#N` (`status="selecting"`) and `workspaces/<N>/` for an eligible active slot."""
        if slot.active_item_id is not None or slot.state not in (
            ExplorerStep.STUDY,
            ExplorerStep.REFLECT,
            ExplorerStep.SELECT_DIRECTION,
        ):
            return
        wf = self.workflow
        async with self._auto_allocate_lock:
            if slot.active_item_id is not None:
                return
            has_base = wf.has_baseline_item()
            if not has_base and slot.slot_index != 0:
                return
            is_base = not has_base
            rev = wf.task.current_task
            rev_num = rev.revision_number if rev is not None else 1
            rt = agent.agent_runtime
            model = rt.model_selection()[0] or rt.agent_config.model
            eid = wf.exploration_pool.add(
                ExplorationItem(
                    exploration_id=BASELINE_ID if is_base else None,
                    name="Baseline #0" if is_base else "Exploring",
                    description=(
                        "Preparing baseline #0." if is_base else "Selecting exploration direction."
                    ),
                    parent_exploration_ids=[],
                    status="selecting",
                    direction_committed=False,
                    workgroup_name=agent.workgroup.workgroup_name,
                    explorer_name=agent.agent_name,
                    explorer_model=model,
                    workflow_source=wf.active_workflow_source(),
                ),
                task_revision_number=rev_num,
            )
            ws = (wf.workspaces_directory / str(eid)).resolve()
            ws.mkdir(mode=0o755, parents=True, exist_ok=True)
            wf.exploration_pool.update(
                eid,
                name="Baseline #0" if is_base else f"Node #{eid}",
                code_workspace_path=str(ws),
            )
            slot.active_item_id = eid
            slot.experiment_return_step = None
            wf.save_checkpoint()
            wf.publish_agent_states()

    def _slot_lock(self, slot_index: int) -> asyncio.Lock:
        return self._slot_locks.setdefault(slot_index, asyncio.Lock())

    def notify_direction_selection_limit_changed(self) -> None:
        """Wake slots waiting to enter `SELECT_DIRECTION` after Coordinator/Watchdog tunes the cap."""
        self._signal_direction_selection_waiters()

    async def _acquire_direction_selection_slot(
        self, slot: ExplorerSlot, agent: ExplorerAgent | None = None
    ) -> bool:
        """Wait until concurrent `SELECT_DIRECTION` turns stay within the live dynamic cap (default 2)."""
        self._capture_loop()
        wf = self.workflow
        queued_marked = False
        try:
            while True:
                if wf.should_stop_execution() or slot not in self.slots:
                    return False
                base_limit = max(
                    1,
                    wf.effective_exploration_policy().max_concurrent_direction_selections,
                )
                # Gently scale the default 2-slot cap with team size (3 on 12 seats) while respecting explicit overrides.
                limit = (
                    max(base_limit, (wf.authorized_explorer_slots() + 3) // 4)
                    if base_limit == 2
                    else base_limit
                )
                if self._direction_selection_inflight < limit:
                    self._direction_selection_inflight += 1
                    return True
                if (
                    agent is not None
                    and not queued_marked
                    and not agent.state.is_terminal
                    and agent.state != AgentState.QUEUED
                ):
                    await agent.set_state(AgentState.QUEUED)
                    queued_marked = True
                    # Re-check stop/membership/capacity immediately after yielding across set_state.
                    continue
                wait_event = self._direction_selection_event
                await wf.wait_for_first_signal(
                    wait_event.wait(),
                    wf.stop_requested.wait(),
                    wf.task.wait_for_stop(),
                )
        finally:
            if (
                queued_marked
                and agent is not None
                and agent.state == AgentState.QUEUED
                and (wf.should_stop_execution() or slot not in self.slots)
            ):
                await agent.set_state(agent.idle_state)

    def _release_direction_selection_slot(self) -> None:
        self._direction_selection_inflight = max(0, self._direction_selection_inflight - 1)
        self._signal_direction_selection_waiters()

    # Primary 6-step slot loop

    async def run_slot_loop(self, slot: ExplorerSlot, workspace_id: str) -> None:
        """Drive `slot` across `STUDY <-> SELECT_DIRECTION <-> WORK <-> AWAIT_EXPERIMENT` and `BLIND_CHECK`."""
        self._capture_loop()
        wf, guard = self.workflow, _te.MemberTurnFaultGuard()
        try:
            while not wf.should_stop_execution() and slot in self.slots:
                if await self._sleep_if_ineligible(slot, wake=self._slot_wake):
                    continue
                if slot.state == ExplorerStep.AWAIT_EXPERIMENT:
                    await self._run_await_experiment_step(slot)
                    continue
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
                    if not await self._acquire_direction_selection_slot(slot, agent):
                        break
                    try:
                        if wf.should_stop_execution() or slot not in self.slots:
                            break
                        if (
                            slot.agent is not agent
                            or agent.agent_runtime.closed
                            or agent.state.is_terminal
                        ):
                            continue
                        if (
                            not self.slot_has_committed_direction(slot)
                            and slot.suggested_direction is None
                            and wf.checkpoint.requested_directions
                        ):
                            claimed_dirs = {
                                s.suggested_direction
                                for s in self.slots
                                if s is not slot
                                and not self.slot_has_committed_direction(s)
                                and s.suggested_direction
                            }
                            next_dir = next(
                                (
                                    d
                                    for d in wf.checkpoint.requested_directions
                                    if d not in claimed_dirs
                                ),
                                None,
                            )
                            if next_dir is not None:
                                slot.suggested_direction = next_dir
                        if slot.active_item_id is None:
                            await self._maybe_auto_allocate_node(slot, agent)
                        await self._run_llm_step_turn(slot, agent, fault_guard=guard)
                    finally:
                        if agent.state == AgentState.QUEUED:
                            await agent.set_state(agent.idle_state)
                        self._release_direction_selection_slot()
                else:
                    if slot.active_item_id is None and slot.state in (
                        ExplorerStep.STUDY,
                        ExplorerStep.REFLECT,
                    ):
                        await self._maybe_auto_allocate_node(slot, agent)
                    await self._run_llm_step_turn(slot, agent, fault_guard=guard)
        finally:
            returned_dir = not self.slot_has_committed_direction(slot) and self._return_direction(
                slot
            )
            if returned_dir and not wf.should_stop_execution():
                self.wake_all()

    async def _sleep_if_ineligible(self, slot: ExplorerSlot, *, wake: asyncio.Event) -> bool:
        """Park `slot` at 0 tokens when over cap or awaiting closeout."""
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
        idle = slot.active_item_id is None
        over_cap = idle and slot.slot_index >= desired and not (has_mail and slot.slot_index < auth)
        if not (over_cap or (wf.has_pending_closeout_request() and idle)):
            return False

        if idle and self._return_direction(slot):
            wf.save_checkpoint()
            self.wake_all()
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
                slot.state
                in (ExplorerStep.STUDY, ExplorerStep.REFLECT, ExplorerStep.SELECT_DIRECTION)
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
                self.wake_all()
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
            item: ExplorationItem | None = None
            with suppress(FileNotFoundError):
                item = wf.exploration_pool.get(wid)
            settled_externally = item is None or item.status in SETTLED_EXPLORATION_STATUSES
            if settled_externally:
                wf.experiments.pop_returned_reason(wid)
                stop_reason = (item.branch_stop_reason or "").strip() if item is not None else ""
                checker_note = (item.checker_conclusion or "").strip() if item is not None else ""
                detail = stop_reason or checker_note
                if item is None:
                    slot.feedback = f"Node #{wid} was removed from the exploration pool while awaiting experiment."
                elif detail:
                    slot.feedback = f"Node #{wid} ({item.status}): {detail}"
                else:
                    slot.feedback = (
                        f"Node #{wid} became `{item.status}` externally while awaiting experiment."
                    )
                slot.active_item_id = None
                slot.pending_check = None
                slot.clear_active_node_tracking()
                origins = EXPLORER_STATE_GRAPH.reset_origins
                nxt = (
                    slot.kick_reset_target
                    if slot.kick_reset_target in origins
                    else ExplorerStep.SELECT_DIRECTION
                )
            else:
                assert item is not None
                returned_reason = wf.experiments.pop_returned_reason(wid)
                if returned_reason:
                    slot.feedback = f"Experimenter returned #{wid}: {returned_reason}"
                elif item.experiment_summary and (
                    not item.experiment_result
                    or item.experiment_summary.lower().startswith("returned:")
                ):
                    slot.feedback = item.experiment_summary
                if not item.direction_committed:
                    nxt = (
                        slot.experiment_return_step
                        if slot.experiment_return_step
                        in (ExplorerStep.SELECT_DIRECTION, ExplorerStep.STUDY)
                        else ExplorerStep.SELECT_DIRECTION
                    )
                else:
                    nxt = ExplorerStep.WORK
            slot.experiment_return_step = None
            slot.kick_preserve_node, slot.kick_reset_target = False, None
            EXPLORER_STATE_GRAPH.validate_transition(
                slot.state,
                nxt,
                is_kick_reset=(settled_externally and nxt in EXPLORER_STATE_GRAPH.reset_origins),
            )
            slot.state = nxt
            wf.save_checkpoint()
            if settled_externally:
                self.wake_all()
        if slot.agent:
            await self._rotate_slot_agent_if_needed(slot, slot.agent)

    # Unique BLIND_CHECK exit gate (Checker decides SELECT_DIRECTION | WORK | STUDY)

    async def execute_blind_check_step(self, slot: ExplorerSlot, agent: ExplorerAgent) -> None:
        """Run blind `Checker` review and settle into `mature`, `reference`, `retired`, or `exploring`."""
        wf, pending = self.workflow, slot.pending_check
        if pending is None or slot.active_item_id is None:
            slot.state = (
                ExplorerStep.WORK
                if (slot.active_item_id and self.slot_has_committed_direction(slot))
                else ExplorerStep.SELECT_DIRECTION
            )
            return
        eid, pool = pending.exploration_id, wf.exploration_pool
        item = pool.get(eid)
        is_base = eid == BASELINE_ID
        spec = PublicationCandidateSpec(
            exploration_id=eid,
            is_baseline=is_base,
            author_claim_headline=pending.summary,
            submission_token=pending.submission_token,
        )
        try:
            check, c_name, c_model = await wf.checker_sidecar.review_publication(
                [spec], author=agent
            )
            self._checker_fault_streaks.pop(eid, None)
        except _te.AgentQuotaExhaustedError:
            slot.active_item_id, slot.pending_check = eid, pending
            slot.state = ExplorerStep.BLIND_CHECK
            wf.save_checkpoint()
            wf.publish_agent_states()
            raise
        except _te.AgentTurnError as err:
            streak = self._checker_fault_streaks[eid] = self._checker_fault_streaks.get(eid, 0) + 1
            max_faults = max(2, wf.config.max_attempts)
            live_err_item: ExplorationItem | None = None
            with suppress(FileNotFoundError):
                live_err_item = pool.get(eid)
            if live_err_item is None or live_err_item.status in SETTLED_EXPLORATION_STATUSES:
                self._checker_fault_streaks.pop(eid, None)
                live_status = live_err_item.status if live_err_item is not None else "retired"
                slot.active_item_id = None
                slot.pending_check = None
                slot.experiment_return_step = None
                slot.clear_active_node_tracking()
                slot.feedback = f"Node #{eid} became `{live_status}` during blind check."
                EXPLORER_STATE_GRAPH.validate_transition(
                    ExplorerStep.BLIND_CHECK, ExplorerStep.SELECT_DIRECTION
                )
                slot.state = ExplorerStep.SELECT_DIRECTION
                wf.save_checkpoint()
                self.wake_all()
                return
            if streak >= max_faults:
                self._checker_fault_streaks.pop(eid, None)
                if live_err_item.status == "pending_confirmation":
                    pool.update(
                        eid,
                        status="exploring" if live_err_item.direction_committed else "selecting",
                    )
                slot.pending_check = None
                slot.feedback = (
                    f"Blind Checker failed {streak} consecutive times on #{eid} ({err}); "
                    "returning branch so you can simplify/verify artifacts or retry submission."
                )
                nxt = (
                    ExplorerStep.WORK
                    if live_err_item.direction_committed
                    else ExplorerStep.SELECT_DIRECTION
                )
                EXPLORER_STATE_GRAPH.validate_transition(ExplorerStep.BLIND_CHECK, nxt)
                slot.state = nxt
                wf.save_checkpoint()
                wf.request_watchdog_review(
                    f"blind_checker_turn_fault_exhausted(node=#{eid},streak={streak})",
                    urgent=True,
                )
                logger.error(
                    "Blind Checker turn fault exhausted on #{} after {} consecutive attempts; returning branch to {}: {}",
                    eid,
                    streak,
                    nxt,
                    err,
                )
                return
            slot.active_item_id, slot.pending_check = eid, pending
            slot.state = ExplorerStep.BLIND_CHECK
            wf.save_checkpoint()
            wf.request_watchdog_review(
                f"blind_checker_turn_fault(node=#{eid},streak={streak}/{max_faults})",
                urgent=True,
            )
            backoff_s = min(30.0, 2.0 * (2 ** min(streak - 1, 4)))
            logger.warning(
                "Blind Checker turn fault on #{} (streak={}/{}); isolating without crashing workflow and retrying in {:.0f}s: {}",
                eid,
                streak,
                max_faults,
                backoff_s,
                err,
            )
            if not wf.should_stop_execution():
                await wf.wait_for_first_signal(
                    asyncio.sleep(backoff_s),
                    wf.stop_requested.wait(),
                    wf.task.wait_for_stop(),
                )
            return

        verdict = check.verdicts[0]
        raw_out, raw_next = verdict.outcome, verdict.next_step
        feedback = (verdict.feedback or verdict.reason).strip()
        is_mature = raw_out == "mature"
        is_reference = not is_base and raw_out == "reference"
        is_ret = not is_base and raw_out == "retire"
        meta: dict[str, Any] = {
            "checker_name": c_name,
            "checker_model": c_model,
            "checker_conclusion": verdict.reason.strip(),
        }
        settled = is_mature or is_reference or is_ret
        if settled and not is_base and item.name == f"Node #{eid}":
            raw_title = (item.analysis_summary or verdict.reason or "").strip()
            first_line = next((ln.strip() for ln in raw_title.splitlines() if ln.strip()), "")
            concise = " ".join(first_line.split()).strip(" .:-")
            if concise:
                meta["name"] = concise[:72].rstrip(" ,;:-") if len(concise) > 72 else concise

        live_item: ExplorationItem | None = None
        with suppress(FileNotFoundError):
            live_item = pool.get(eid)
        if live_item is None or live_item.status in SETTLED_EXPLORATION_STATUSES:
            live_status = live_item.status if live_item is not None else "retired"
            if live_item is not None:
                if live_status == "retired":
                    await asyncio.to_thread(_reclaim.archive_pool_item_workspace, pool, live_item)
                pool.update(eid, meta)
                existing_stop = (live_item.branch_stop_reason or "").strip()
                if existing_stop and existing_stop not in feedback:
                    feedback = f"{existing_stop} | {feedback}".strip(" |")
            is_mature, is_reference, is_ret, settled = False, False, False, True
            raw_out = live_status
        elif is_mature:
            mature_updates: dict[str, Any] = {**meta, "status": "mature"}
            if pending.reusable_contributions is not None:
                mature_updates["reusable_contributions"] = list(pending.reusable_contributions)
            pool.update(eid, mature_updates)
            wf.checkpoint.baseline_settled = wf.checkpoint.baseline_settled or is_base
            await wf.handle_approved_candidate_closeout(
                eid,
                live_item,
                is_base=is_base,
                stop_confirmation=check.stop_confirmation,
                reason=verdict.reason,
            )
        elif is_reference:
            reference_updates: dict[str, Any] = {**meta, "status": "reference"}
            if pending.reusable_contributions is not None:
                reference_updates["reusable_contributions"] = list(pending.reusable_contributions)
            pool.update(eid, reference_updates)
        elif is_ret:
            await asyncio.to_thread(_reclaim.archive_pool_item_workspace, pool, live_item)
            meta["status"] = "retired"
            meta["reusable_contributions"] = []
            pool.update(eid, meta)
        else:
            revise_updates: dict[str, Any] = {
                **meta,
                "status": "exploring" if live_item.direction_committed else "selecting",
            }
            pool.update(eid, revise_updates)
            slot.pending_check, slot.feedback = None, feedback

        if settled:
            if verdict.falsified_landmark_labels:
                from forersi.workflow_runtimes.exploration_pool.task_state import (
                    mark_landmarks_falsified_by_checker,
                )

                marked = await asyncio.to_thread(
                    mark_landmarks_falsified_by_checker,
                    wf.session_directory,
                    verdict.falsified_landmark_labels,
                    node_id=eid,
                )
                if marked > 0:
                    wf.request_report_refresh()
            if verdict.recalibration_targets:
                targets_str = ", ".join(
                    f"#{t.strip().lstrip('#')}"
                    for t in verdict.recalibration_targets
                    if t.strip().lstrip("#")
                )
                if targets_str:
                    wf.request_watchdog_review(
                        reason=f"Checker #{eid} ({raw_out}) flagged recalibration targets: {targets_str}",
                        urgent=True,
                    )
            wf.notify_knowledge_curation_progress()
            slot.active_item_id, slot.pending_check, slot.experiment_return_step = None, None, None
            slot.clear_active_node_tracking()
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
            elif not item.direction_committed:
                nxt = ExplorerStep.SELECT_DIRECTION
            else:
                nxt = ExplorerStep.WORK
        EXPLORER_STATE_GRAPH.validate_transition(ExplorerStep.BLIND_CHECK, nxt)
        slot.state = nxt
        if settled:
            self.wake_all()

    # Single-source SQLite recovery, scaling, and prompt assembly

    def restore_from_checkpoint(self) -> None:
        """Restore seat names and active steps from `checkpoint.json` with 3-tier slot matching."""
        wf, pool, dstep = self.workflow, self.workflow.exploration_pool, self.default_reset_origin()
        self.slots = [
            ExplorerSlot(
                slot_index=i,
                saved_agent_name=self.resolve_slot_seat_name(i, n or None),
                state=dstep,
            )
            for i, n in enumerate(wf.checkpoint.explorer_pool_agents)
        ]
        saved_active_steps = wf.checkpoint.explorer_active_steps or {}
        pending_assignments: list[
            tuple[
                ExplorationItem,
                ExplorerStep,
                PendingCheckSubmission | None,
                ExplorerStep | None,
            ]
        ] = []
        for item in pool.list():
            eid = item.exploration_id
            if not eid or item.status not in ACTIVE_EXPLORATION_STATUSES:
                continue
            saved_pending = (
                wf.checkpoint.pending_checks.get(eid)
                if item.status == "pending_confirmation"
                else None
            )
            restored_pending: PendingCheckSubmission | None = None
            restored_return_step: ExplorerStep | None = None
            saved_step = saved_active_steps.get(eid)
            if item.status == "pending_confirmation":
                if saved_pending is not None:
                    restored_pending = PendingCheckSubmission(
                        exploration_id=eid,
                        summary=saved_pending.summary,
                        reusable_contributions=(
                            tuple(saved_pending.reusable_contributions)
                            if saved_pending.reusable_contributions is not None
                            else None
                        ),
                        submission_token=saved_pending.submission_token,
                    )
                    step = ExplorerStep.BLIND_CHECK
                else:
                    restore_status = "exploring" if item.direction_committed else "selecting"
                    pool.update(eid, status=restore_status)
                    step = (
                        ExplorerStep.WORK
                        if item.direction_committed
                        else ExplorerStep.SELECT_DIRECTION
                    )
            elif item.status in ("queued_for_experiment", "experimenting"):
                step = ExplorerStep.AWAIT_EXPERIMENT
                saved_ret = (wf.checkpoint.experiment_return_steps or {}).get(eid)
                if saved_ret in (
                    str(ExplorerStep.STUDY),
                    str(ExplorerStep.SELECT_DIRECTION),
                    str(ExplorerStep.WORK),
                ):
                    restored_return_step = ExplorerStep(saved_ret)
                else:
                    restored_return_step = (
                        ExplorerStep.WORK
                        if item.direction_committed
                        else ExplorerStep.SELECT_DIRECTION
                    )
            elif item.status == "selecting":
                if saved_step in (
                    str(ExplorerStep.STUDY),
                    str(ExplorerStep.SELECT_DIRECTION),
                    str(ExplorerStep.REFLECT),
                ):
                    step = ExplorerStep(saved_step)
                else:
                    step = (
                        ExplorerStep.STUDY
                        if (eid == BASELINE_ID and wf.checkpoint.study_rounds == 0)
                        else ExplorerStep.SELECT_DIRECTION
                    )
            elif item.status == "approved" and not item.direction_committed:
                if saved_step in (
                    str(ExplorerStep.STUDY),
                    str(ExplorerStep.SELECT_DIRECTION),
                    str(ExplorerStep.REFLECT),
                ):
                    step = ExplorerStep(saved_step)
                else:
                    step = ExplorerStep.SELECT_DIRECTION
            else:
                if saved_step in (
                    str(ExplorerStep.STUDY),
                    str(ExplorerStep.REFLECT),
                    str(ExplorerStep.WORK),
                ):
                    step = ExplorerStep(saved_step)
                else:
                    step = ExplorerStep.WORK
            pending_assignments.append((item, step, restored_pending, restored_return_step))

        def _logical_seat(name: str | None) -> str:
            cleaned = (name or "").strip()
            if not cleaned:
                return ""
            return resolve_logical_seat_identity(EXPLORERS_WORKGROUP_NAME, cleaned)[0]

        def _bind_to_slot(
            target: ExplorerSlot,
            item: ExplorationItem,
            step: ExplorerStep,
            restored_pending: PendingCheckSubmission | None,
            restored_return_step: ExplorerStep | None,
        ) -> None:
            target.active_item_id = item.exploration_id
            target.state = step
            target.pending_check = restored_pending
            target.experiment_return_step = restored_return_step
            if not target.saved_agent_name:
                target.saved_agent_name = self.resolve_slot_seat_name(
                    target.slot_index, item.explorer_name
                )

        # Tier 1: exact generation seat name match.
        unassigned: list[
            tuple[
                ExplorationItem,
                ExplorerStep,
                PendingCheckSubmission | None,
                ExplorerStep | None,
            ]
        ] = []
        for entry in pending_assignments:
            item, step, restored_pending, restored_return_step = entry
            exact = next(
                (
                    s
                    for s in self.slots
                    if s.active_item_id is None
                    and item.explorer_name
                    and s.saved_agent_name == item.explorer_name
                ),
                None,
            )
            if exact is not None:
                _bind_to_slot(exact, item, step, restored_pending, restored_return_step)
            else:
                unassigned.append(entry)

        # Tier 2: logical seat match (preserves slot ownership across `-2 -> -3` rotations).
        orphans: list[
            tuple[
                ExplorationItem,
                ExplorerStep,
                PendingCheckSubmission | None,
                ExplorerStep | None,
            ]
        ] = []
        for entry in unassigned:
            item, step, restored_pending, restored_return_step = entry
            item_logical = _logical_seat(item.explorer_name)
            logical_match = (
                next(
                    (
                        s
                        for s in self.slots
                        if s.active_item_id is None
                        and _logical_seat(
                            s.saved_agent_name or self.resolve_slot_seat_name(s.slot_index, None)
                        )
                        == item_logical
                    ),
                    None,
                )
                if item_logical
                else None
            )
            if logical_match is not None:
                _bind_to_slot(logical_match, item, step, restored_pending, restored_return_step)
            else:
                orphans.append(entry)

        # Tier 3: fallback only for genuinely orphaned items (e.g. shrunk slot quota).
        for item, step, restored_pending, restored_return_step in orphans:
            target = next((s for s in self.slots if s.active_item_id is None), None)
            if target is None:
                target = ExplorerSlot(slot_index=len(self.slots), state=step)
                self.slots.append(target)
            _bind_to_slot(target, item, step, restored_pending, restored_return_step)

        self._trim_idle_slots(wf.authorized_explorer_slots())

    def snapshot_active_steps(self) -> dict[str, str]:
        """Serialize active Explorer cognitive steps (`study`, `select_direction`, `reflect`, `work`)."""
        persistable = (
            ExplorerStep.STUDY,
            ExplorerStep.SELECT_DIRECTION,
            ExplorerStep.REFLECT,
            ExplorerStep.WORK,
        )
        out: dict[str, str] = {}
        for slot in self.slots:
            if slot.active_item_id is None:
                continue
            step = (
                slot.agent.step_next_state
                if (slot.agent is not None and slot.agent.step_next_state is not None)
                else slot.state
            )
            if step in persistable:
                out[slot.active_item_id] = str(step)
        return out

    def snapshot_experiment_return_steps(self) -> dict[str, str]:
        """Serialize active and mid-turn `AWAIT_EXPERIMENT` return steps for pause/resume continuity."""
        out: dict[str, str] = {}
        for slot in self.slots:
            if (
                slot.active_item_id is not None
                and slot.experiment_return_step is not None
                and (
                    slot.state == ExplorerStep.AWAIT_EXPERIMENT
                    or (
                        slot.agent is not None
                        and slot.agent.step_next_state == ExplorerStep.AWAIT_EXPERIMENT
                    )
                )
            ):
                out[slot.active_item_id] = str(slot.experiment_return_step)
        return out

    def snapshot_pending_checks(self) -> dict[str, PendingCheckCheckpoint]:
        """Serialize active and mid-turn `BLIND_CHECK` submissions for pause/resume continuity."""
        out: dict[str, PendingCheckCheckpoint] = {}
        for slot in self.slots:
            pending = slot.pending_check
            if (
                pending is None
                or slot.active_item_id is None
                or pending.exploration_id != slot.active_item_id
                or (
                    slot.state != ExplorerStep.BLIND_CHECK
                    and not (
                        slot.agent is not None
                        and slot.agent.step_next_state == ExplorerStep.BLIND_CHECK
                    )
                )
            ):
                continue
            out[pending.exploration_id] = PendingCheckCheckpoint(
                exploration_id=pending.exploration_id,
                summary=pending.summary,
                reusable_contributions=(
                    list(pending.reusable_contributions)
                    if pending.reusable_contributions is not None
                    else None
                ),
                submission_token=pending.submission_token,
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

    def wake_all(self) -> None:
        """Wake waiting `ExplorerSlot` coroutines and direction-selection waiters safely across threads."""

        def _do_wake() -> None:
            prior, self._slot_wake = self._slot_wake, asyncio.Event()
            prior.set()
            self._direction_selection_epoch += 1
            prior_dir, self._direction_selection_event = (
                self._direction_selection_event,
                asyncio.Event(),
            )
            prior_dir.set()

        self._run_on_loop_threadsafe(_do_wake)

    async def build_slot_step_prompt(
        self, slot: ExplorerSlot, agent: ExplorerAgent, *, template: str
    ) -> str:
        """Assemble the active 6-step prompt with mtime-sorted `SharedCache` and visible peer state."""
        wf, pool = self.workflow, self.workflow.exploration_pool
        if not wf.checkpoint.network_reachability:
            wf.checkpoint.network_reachability = await asyncio.to_thread(probe_network_reachability)
        items = pool.list()
        hdr = {
            "viewer_workgroup": agent.workgroup.workgroup_name,
            "viewer_member": agent.get_full_name(),
        }
        user_hdr = wf.render_role_prompt("common/user.j2", hdr, exploration_id=slot.active_item_id)
        reanchor_due, compaction_due = agent.reanchor_due, agent.compaction_reanchor_due
        agent.dispatched_step_turns += 1
        reanchor = [
            *resolve_principle_paths(("eval", "oversight", "code_style")),
        ]
        if wf.reference_landmarks_path.is_file():
            reanchor.insert(0, wf.reference_landmarks_path)
        active = next((i for i in items if i.exploration_id == slot.active_item_id), None)
        is_opening_baseline = (not wf.has_baseline_item()) or (
            slot.active_item_id == BASELINE_ID
            and active is not None
            and not active.direction_committed
        )
        ctx: dict[str, Any] = {
            "feedback": slot.feedback,
            **agent.seat_prompt_knowledge_context(wf.knowledge_store),
            "comparison_catalog": wf.comparison_catalog_summary(),
            "lineage_concentration": summarize_lineage_concentration(items),
            "peer_slot_activities": collect_peer_slot_activities(
                self.slots, items, viewer_slot_index=slot.slot_index
            ),
            "reference_directories": [str(r.directory.resolve()) for r in wf.reference_sessions],
            "time_budget_seconds": _ts.resolve_effective_time_budget(wf.session_directory),
            "is_greenfield": wf.is_greenfield_task(),
            "has_baseline": not is_opening_baseline,
            "compaction_reanchor_due": compaction_due,
            "principle_reanchor_paths": reanchor,
        }
        ws_str = active.code_workspace_path if active else ""
        ws = Path(ws_str).resolve() if (ws_str and Path(ws_str).is_dir()) else None
        active_item_dir = (
            pool.item_directory(slot.active_item_id)
            if (active is not None and slot.active_item_id)
            else None
        )
        lens_label: str | None = None
        lens_guidance: str | None = None
        if (
            slot.state in (ExplorerStep.STUDY, ExplorerStep.SELECT_DIRECTION)
            and not is_opening_baseline
            and not slot.suggested_direction
            and (active is None or not active.direction_committed)
        ):
            _, lens_label, lens_guidance = choose_exploration_lens(
                active_slot=slot,
                item_id=slot.active_item_id,
            )
        if slot.state == ExplorerStep.STUDY:
            ctx.update(
                study_rounds=wf.checkpoint.study_rounds,
                active_item=active,
                active_workspace_path=str(ws) if ws else None,
                artifacts_directory=(active_item_dir / "artifacts") if active_item_dir else None,
                experiment_results=active.results_for_viewer("explorer") if active else [],
                exploration_lens_label=lens_label,
                exploration_lens_guidance=lens_guidance,
            )
        elif slot.state == ExplorerStep.REFLECT:
            ctx.update(
                active_item=active,
                active_workspace_path=str(ws) if ws else None,
                artifacts_directory=(active_item_dir / "artifacts") if active_item_dir else None,
            )
        elif slot.state == ExplorerStep.SELECT_DIRECTION:
            ctx.update(
                suggested_direction=slot.suggested_direction,
                active_item=active,
                active_workspace_path=str(ws) if ws else None,
                artifacts_directory=(active_item_dir / "artifacts") if active_item_dir else None,
                experiment_results=active.results_for_viewer("explorer") if active else [],
                exploration_lens_label=lens_label,
                exploration_lens_guidance=lens_guidance,
            )
        elif slot.state == ExplorerStep.WORK and active and slot.active_item_id:
            assert active_item_dir is not None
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
                exploration_record_path=active_item_dir / active.exploration_record_path,
                artifacts_directory=active_item_dir / "artifacts",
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
        """Apply in-flight or resting Watchdog kick reset cleanly onto the 6-step graph."""
        wf, pool = self.workflow, self.workflow.exploration_pool
        prior, eid, in_place = slot.state, slot.active_item_id, False
        if (preserve or eid == BASELINE_ID) and eid:
            committed = True
            with suppress(FileNotFoundError):
                cur_item = pool.get(eid)
                committed = bool(cur_item.direction_committed)
                if cur_item.status == "pending_confirmation":
                    pool.update(eid, status="exploring" if committed else "selecting")
            if prior == ExplorerStep.STUDY:
                target = ExplorerStep.STUDY
            elif not committed:
                target = ExplorerStep.SELECT_DIRECTION
            else:
                target = ExplorerStep.WORK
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
            slot.experiment_return_step = None
            slot.clear_active_node_tracking()
            if self._return_direction(slot):
                self.wake_all()
            origins = EXPLORER_STATE_GRAPH.reset_origins
            target = (
                slot.kick_reset_target
                if slot.kick_reset_target in origins
                else self.default_reset_origin()
            )
        slot.kick_reset_target = None
        slot.kick_preserve_node = False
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
            self.wake_all()

    async def handle_explorer_quota_failover(
        self, slot: ExplorerSlot, agent: ExplorerAgent, error: _te.AgentQuotaExhaustedError
    ) -> None:
        """Fail over onto backup quota or pause `agent` without losing in-flight node state."""
        wf, prior_full, prior_short = self.workflow, agent.get_full_name(), agent.agent_name
        successor, doc, had_history = "", None, False

        async def _prepare() -> None:
            nonlocal successor, doc, had_history
            slot.agent = None
            slot.preferred_settings = slot.preferred_profile = None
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
        pending = set(self.workflow.checkpoint.requested_directions)
        for s in self.slots:
            if not self.slot_has_committed_direction(s) and s.suggested_direction:
                pending.add(s.suggested_direction)
        return len(pending)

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
            self.wake_all()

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
            cfg = agent.agent_runtime.agent_config
            active = self.workflow.agent_scheduler.active_agents.get(agent)
            fallback = (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
            slot.preferred_settings = active[1] if active else fallback
            slot.preferred_profile = (agent.specialty, cfg.skills, cfg.knowledge)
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
                    limit = sched.slot_quota(role_cls, settings)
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
            doc = await asyncio.to_thread(
                _br.build_default_boundary_briefing, agent, kind="boundary"
            )
            successor = await self._handoff_slot_seat(
                slot, agent, reason=reason, briefing=doc, planned=True
            )
            if pending_acct:
                from forersi.agent_runtimes.account_profiles import bind_member_session_oauth_lease

                await asyncio.to_thread(
                    bind_member_session_oauth_lease,
                    cfg.harness,
                    wf.session_directory,
                    EXPLORERS_WORKGROUP_NAME,
                    successor,
                    default_model=cfg.model,
                )
            return True
