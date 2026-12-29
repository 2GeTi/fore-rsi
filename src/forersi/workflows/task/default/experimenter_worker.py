# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `ExperimenterWorkerPool` for `EXPERIMENTER_STATE_GRAPH` measurement worker loops.

Exclusively owns worker coroutine task handles (`_worker_tasks`) and active `RUN_EXPERIMENT` slot
membership (`_workers_in_run_step`), delegating `shared/`-scoped study, fault-repair, proactive
frontier infra, and inbox maintenance turns to `ExperimentLeaseTable.maintenance`:

    STUDY_ENVIRONMENT --> table.maintenance.run_study_environment(...)
        --> AWAIT_QUEUE (0-token condition wait until owned leases, fault, inbox, infra, or queue)
            +-- [active leases owned]   --> CHECK_EXPERIMENTS (wait_for_due_leases -> settle/re-track)
            +-- [fault / inbox / infra] --> table.maintenance.*
            +-> [claimable LLM work]    --> RUN_EXPERIMENT (direct #0 lease or fair-share #1+ menu)
    [AgentKickedTurnError]      --> teardown_owner_experiment_leases(..., requeue=True) --> AWAIT_QUEUE
    [AgentQuotaExhaustedError]  --> release untracked claims & failover (running leases preserved)
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from typing import TYPE_CHECKING

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.handoffs.turn_errors import (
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

from .experimenter_agent import ExperimenterAgent
from .experimenter_prompts import render_check_experiments_prompt, render_run_experiment_prompt
from .experimenter_seats import has_oversight_inbox_message
from .frontier_infra_audit import has_idle_proactive_infra_window
from .lease_teardown import teardown_owner_experiment_leases
from .state_machine import EXPERIMENTER_STATE_GRAPH, ExperimenterStep

if TYPE_CHECKING:
    from .experimenter_driver import ExperimentLeaseTable
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ExperimenterWorkerPool",
]


class ExperimenterWorkerPool:
    """Single natural owner of `Experimenter` worker coroutines and measurement state transitions."""

    def __init__(self, table: ExperimentLeaseTable) -> None:
        self.table = table
        self._worker_tasks: dict[int, asyncio.Task[None]] = {}
        self._workers_in_run_step: set[int] = set()

    @property
    def workflow(self) -> TaskDefaultWorkflow:
        return self.table.workflow

    # ------------------------------------------------------------------
    # Read-only run-step queries & worker-pool lifecycle
    # ------------------------------------------------------------------

    def is_worker_in_run_step(self, worker_index: int) -> bool:
        """Return `True` while `worker_index` is actively executing `RUN_EXPERIMENT`."""
        return worker_index in self._workers_in_run_step

    def other_workers_in_run_step(self, worker_index: int) -> int:
        """Return count of peer `Experimenter` slots currently executing `RUN_EXPERIMENT`."""
        return len(self._workers_in_run_step - {worker_index})

    def ensure_capacity(self, max_workers: int) -> None:
        """Spawn any missing `run_worker` coroutines up to `max_workers` when the workflow is active."""
        workspace_id = self.workflow.active_pool_workspace_id
        if workspace_id is None or self.workflow.should_stop_execution():
            return
        self.table.deterministic.ensure_wave_supervisor()
        for worker_idx in range(max(0, int(max_workers))):
            existing = self._worker_tasks.get(worker_idx)
            if existing is None or existing.done():
                self._worker_tasks[worker_idx] = self.workflow.spawn_pool_worker_task(
                    self.run_worker(worker_idx, workspace_id)
                )

    def clear_tasks(self) -> None:
        """Clear tracked worker coroutine handles and active run-step membership on teardown."""
        self._worker_tasks.clear()
        self._workers_in_run_step.clear()

    # ------------------------------------------------------------------
    # Primary EXPERIMENTER_STATE_GRAPH worker loop
    # ------------------------------------------------------------------

    async def run_worker(
        self,
        worker_index: int,
        workspace_id: str,
    ) -> None:
        """Drive one `Experimenter` worker slot across `EXPERIMENTER_STATE_GRAPH`.

        Purpose:
            Coordinate environment study, 0-token queue waiting, maintenance delegation, and
            active `RUN_EXPERIMENT` / `CHECK_EXPERIMENTS` turns for a single worker slot.
        Callers:
            `ExperimenterWorkerPool.ensure_capacity`.
        Outputs & side effects:
            Advances hardware leases, `ExplorationPool` reports, seat rotations, and checkpoints.
        Failure & rollback invariants:
            Releases and requeues held leases on `AgentKickedTurnError`, isolates conversation-local
            turn faults via `MemberTurnFaultGuard`, and preserves live running hardware leases across
            `AgentQuotaExhaustedError` failover and live backend switches.
        """
        state = (
            ExperimenterStep.STUDY_ENVIRONMENT
            if (worker_index == 0 and not self.table.runbook_ready)
            else ExperimenterStep.AWAIT_QUEUE
        )
        agent: ExperimenterAgent | None = None
        fault_guard = MemberTurnFaultGuard()

        while not self.workflow.should_stop_execution():
            wake_signal = self.table.queue_wake
            agent = self.table.seats.live_agent(worker_index, agent)
            if agent is not None and (
                agent.agent_runtime.closed or agent.state in (AgentState.RETIRED, AgentState.FAILED)
            ):
                self.table.seats.drop_live_worker_agent(worker_index, agent)
                agent = None
            desired_workers = self.table.desired_worker_count()
            my_leases = self.table.owned_lease_ids_for_worker(
                worker_index,
                agent,
                desired_workers=desired_workers,
            )
            if (
                worker_index >= desired_workers
                and not my_leases
                and state != ExperimenterStep.STUDY_ENVIRONMENT
            ):
                if (
                    agent is not None
                    and self.workflow.agent_scheduler.is_agent_over_quota(agent)
                    and await self.table.seats.retire_worker_agent_if_over_quota(
                        worker_index,
                        agent,
                        preserve_seat=False,
                    )
                ):
                    agent = None
                await self._wait_for_queue_signal(wake_signal)
                continue

            if state == ExperimenterStep.STUDY_ENVIRONMENT:
                state, agent = await self.table.maintenance.run_study_environment(
                    worker_index, workspace_id, agent, wake_signal
                )
                continue

            if state == ExperimenterStep.AWAIT_QUEUE:
                state, agent = await self._step_await_queue(
                    worker_index,
                    workspace_id,
                    agent,
                    desired_workers=desired_workers,
                    my_leases=my_leases,
                    wake_signal=wake_signal,
                )
                continue

            if worker_index >= desired_workers and (
                agent is None
                or self.workflow.agent_scheduler.is_agent_model_removed_or_exhausted(agent)
            ):
                if agent is not None:
                    retired = await self.table.seats.retire_worker_agent_if_over_quota(
                        worker_index,
                        agent,
                        preserve_seat=False,
                    )
                    if retired or not self.table.seats.is_live_worker_agent(worker_index, agent):
                        agent = None
                    if not retired:
                        self.workflow.save_checkpoint()
                        self.workflow.publish_agent_states()
                else:
                    for eid in my_leases:
                        if (lease := self.table.active_leases.get(eid)) is not None:
                            lease.owner = ""
                    self.workflow.save_checkpoint()
                    self.workflow.publish_agent_states()
                self.table.notify_queue()
                state = ExperimenterStep.AWAIT_QUEUE
                continue

            try:
                agent = await self.table.seats.ensure_worker_agent(
                    worker_index, workspace_id, agent
                )
            except AgentQuotaExhaustedError as quota_err:
                agent = await self.table.seats.handle_experimenter_quota_failover(
                    worker_index,
                    self.table.seats.live_agent(worker_index),
                    quota_err,
                )
                state = ExperimenterStep.AWAIT_QUEUE
                continue

            self.table.adopt_worker_leases(worker_index, agent, desired_workers=desired_workers)
            assert self.workflow.task.current_task is not None
            agent.claimed_in_turn.clear()
            agent.settled_in_turn.clear()
            agent.tracked_in_turn.clear()

            try:
                if state == ExperimenterStep.RUN_EXPERIMENT:
                    step_done, next_state, agent = await self._step_run_experiment(
                        worker_index, agent, desired_workers=desired_workers
                    )
                else:
                    owned_ids = self.table.owned_lease_ids_for_worker(
                        worker_index, agent, desired_workers=desired_workers
                    )
                    if not owned_ids:
                        state = ExperimenterStep.AWAIT_QUEUE
                        continue
                    await self.table.wait_for_due_leases(
                        owned_ids, agent=agent, worker_index=worker_index
                    )
                    if self.workflow.should_stop_execution():
                        return
                    agent = await self.table.seats.ensure_worker_agent(
                        worker_index,
                        workspace_id,
                        self.table.seats.live_agent(worker_index, agent),
                    )
                    step_done, next_state, agent = await self._step_check_experiments(
                        worker_index, agent, desired_workers=desired_workers
                    )
                if not step_done:
                    state = next_state
                    continue

                assert agent is not None
                self.table.reports.requeue_unreported_runs_for_owner(agent.agent_name)
                fault_guard.reset()
                still_owned = [
                    eid
                    for eid, lease in self.table.active_leases.items()
                    if lease.owner == agent.agent_name
                ]
                post_state = (
                    ExperimenterStep.CHECK_EXPERIMENTS
                    if still_owned
                    else ExperimenterStep.AWAIT_QUEUE
                )
                EXPERIMENTER_STATE_GRAPH.validate_transition(state, post_state)
                state = post_state
                if still_owned:
                    self.workflow.save_checkpoint()
                agent = await self.table.seats.rotate_worker_agent_if_needed(worker_index, agent)
            except AgentKickedTurnError:
                assert agent is not None
                self.table.reports.requeue_unreported_runs_for_owner(agent.agent_name)
                await teardown_owner_experiment_leases(
                    self.table,
                    agent.agent_name,
                    reason=f"Experimenter {agent.agent_name} kicked and respawned",
                    requeue=True,
                )
                state = ExperimenterStep.AWAIT_QUEUE
            except (AgentTransientTurnError, AgentTurnError) as turn_err:
                assert agent is not None
                is_transient = isinstance(turn_err, AgentTransientTurnError)
                self.table.reports.requeue_unreported_runs_for_owner(agent.agent_name)
                if is_transient and fault_guard.should_backoff_transient(
                    max_attempts=self.workflow.config.max_attempts
                ):
                    await asyncio.sleep(1.0)
                    continue
                self._release_untracked_turn_claims(agent)
                if not is_conversation_local_turn_fault(
                    turn_err,
                    model_verified=agent.ensure_model_verified_from_history(),
                    include_exhausted_transient=is_transient,
                ):
                    raise
                streak = fault_guard.record_local_fault(str(state))
                await isolate_local_worker_fault(agent, reason=f"{state}: {turn_err}")
                state = ExperimenterStep.AWAIT_QUEUE
                if streak >= 2:
                    fault_guard.reset()
                    raise
            except AgentQuotaExhaustedError as quota_err:
                live_ag = self.table.seats.live_agent(worker_index)
                if agent is not None and (live_ag is agent or quota_err.agent is agent):
                    self._release_untracked_turn_claims(agent)
                    self.table.reports.requeue_unreported_runs_for_owner(agent.agent_name)
                agent = await self.table.seats.handle_experimenter_quota_failover(
                    worker_index, live_ag, quota_err
                )
                state = ExperimenterStep.AWAIT_QUEUE
            except RuntimeError as rt_err:
                if agent is not None and is_closed_runtime_turn_race(
                    rt_err,
                    agent,
                    workflow_stopping=self.workflow.should_stop_execution(),
                ):
                    self._release_untracked_turn_claims(agent)
                    self.table.reports.requeue_unreported_runs_for_owner(agent.agent_name)
                    self.table.seats.drop_live_worker_agent(worker_index, agent)
                    agent = None
                    state = ExperimenterStep.AWAIT_QUEUE
                    continue
                raise

    # ------------------------------------------------------------------
    # Step handlers: AWAIT_QUEUE, RUN_EXPERIMENT, CHECK_EXPERIMENTS
    # ------------------------------------------------------------------

    async def _step_await_queue(
        self,
        worker_index: int,
        workspace_id: str,
        agent: ExperimenterAgent | None,
        *,
        desired_workers: int,
        my_leases: Sequence[str],
        wake_signal: asyncio.Event,
    ) -> tuple[ExperimenterStep, ExperimenterAgent | None]:
        """Dispatch `AWAIT_QUEUE` work: owned leases, fault repair, inbox/infra maintenance, or runs."""
        maint = self.table.maintenance
        if not self.table.runbook_ready and self.workflow.runbook_path.is_file():
            self.table.runbook_ready = True
        if my_leases:
            EXPERIMENTER_STATE_GRAPH.validate_transition(
                ExperimenterStep.AWAIT_QUEUE,
                ExperimenterStep.CHECK_EXPERIMENTS,
            )
            return ExperimenterStep.CHECK_EXPERIMENTS, agent
        if agent is not None and agent.needs_boundary_seat_account_switch():
            await agent.apply_pending_seat_account_switch()

        infra_worker_idx = maint.preferred_infra_worker_index(
            desired_workers, for_fault_repair=True
        )
        if (
            (worker_index > 0 and not self.table.runbook_ready)
            or (
                self.table.deterministic.fault_reason is not None
                and worker_index != infra_worker_idx
            )
            or maint.study_in_progress
        ):
            await self._wait_for_queue_signal(wake_signal)
            return ExperimenterStep.AWAIT_QUEUE, agent

        while self.table.fifo_queue:
            head = self.table.fifo_queue[0]
            try:
                if self.workflow.exploration_pool.get(head).status == "queued_for_experiment":
                    break
            except FileNotFoundError:
                pass
            self.table.fifo_queue.popleft()

        self.table.deterministic.ensure_wave_supervisor()
        if (
            self.table.deterministic.fault_reason
            and worker_index == infra_worker_idx
            and self.table.runbook_ready
            and not maint.study_in_progress
        ):
            agent = await maint.run_deterministic_fault_repair(worker_index, workspace_id, agent)
            return ExperimenterStep.AWAIT_QUEUE, agent

        has_claimable = self.table.has_claimable_queued_experiment(
            worker_index=worker_index,
            llm_only=True,
            owner=self.table.seats.resolve_worker_owner_name(worker_index, agent),
        )
        agent, has_inbox, has_oversight_inbox, failed_over = await self._prepare_idle_worker_inbox(
            worker_index,
            workspace_id,
            agent,
            desired_workers=desired_workers,
            has_claimable=has_claimable,
        )
        if failed_over:
            return ExperimenterStep.AWAIT_QUEUE, agent

        if not has_claimable and not has_inbox:
            handled_infra, agent = await maint.maybe_run_proactive_frontier_infra(
                worker_index, workspace_id, agent, desired_workers=desired_workers
            )
            if not handled_infra:
                await self._wait_for_queue_signal(wake_signal)
            return ExperimenterStep.AWAIT_QUEUE, agent

        if (
            has_inbox
            and not has_claimable
            and agent is not None
            and (
                has_oversight_inbox
                or (
                    not self.table.has_claimable_queued_experiment()
                    and self.table.deterministic.can_enter_idle_shared_maintenance()
                )
            )
        ):
            agent = await maint.run_inbox_maintenance(
                worker_index, agent, has_oversight_inbox=has_oversight_inbox
            )
            return ExperimenterStep.AWAIT_QUEUE, agent

        if not has_claimable:
            await self._wait_for_queue_signal(wake_signal)
            return ExperimenterStep.AWAIT_QUEUE, agent

        EXPERIMENTER_STATE_GRAPH.validate_transition(
            ExperimenterStep.AWAIT_QUEUE,
            ExperimenterStep.RUN_EXPERIMENT,
        )
        return ExperimenterStep.RUN_EXPERIMENT, agent

    async def _prepare_idle_worker_inbox(
        self,
        worker_index: int,
        workspace_id: str,
        agent: ExperimenterAgent | None,
        *,
        desired_workers: int,
        has_claimable: bool,
    ) -> tuple[ExperimenterAgent | None, bool, bool, bool]:
        """Reconcile over-quota idle seats and dormant saved-inbox wakeups before idle dispatch."""
        has_inbox = bool(agent is not None and agent.inbox)
        has_oversight_inbox = bool(agent is not None and has_oversight_inbox_message(agent.inbox))
        if agent is not None and self.workflow.agent_scheduler.is_agent_over_quota(agent):
            if worker_index < desired_workers and self.workflow.agent_scheduler.has_healthy_quota(
                (ExperimenterAgent,)
            ):
                try:
                    agent = await self.table.seats.ensure_worker_agent(
                        worker_index, workspace_id, agent, park_idle=True
                    )
                    return (
                        agent,
                        bool(agent.inbox),
                        has_oversight_inbox_message(agent.inbox),
                        False,
                    )
                except AgentQuotaExhaustedError as quota_err:
                    next_ag = await self.table.seats.handle_experimenter_quota_failover(
                        worker_index, self.table.seats.live_agent(worker_index), quota_err
                    )
                    return next_ag, False, False, True
            if await self.table.seats.retire_worker_agent_if_over_quota(
                worker_index, agent
            ) or not self.table.seats.is_live_worker_agent(worker_index, agent):
                agent = None
                has_inbox = False
                has_oversight_inbox = False

        if (
            not has_claimable
            and not has_inbox
            and agent is None
            and worker_index < desired_workers
            and self.table.runbook_ready
            and not self.workflow.has_pending_closeout_request()
            and (
                self.table.seats.worker_has_saved_inbox(worker_index, oversight_only=True)
                or (
                    self.table.deterministic.can_enter_idle_shared_maintenance()
                    and self.table.seats.worker_has_saved_inbox(worker_index)
                )
            )
        ):
            try:
                agent = await self.table.seats.ensure_worker_agent(
                    worker_index, workspace_id, agent
                )
                return (
                    agent,
                    bool(agent.inbox),
                    has_oversight_inbox_message(agent.inbox),
                    False,
                )
            except AgentQuotaExhaustedError as quota_err:
                next_ag = await self.table.seats.handle_experimenter_quota_failover(
                    worker_index, self.table.seats.live_agent(worker_index), quota_err
                )
                return next_ag, False, False, True
        return agent, has_inbox, has_oversight_inbox, False

    async def _step_run_experiment(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        desired_workers: int,
    ) -> tuple[bool, ExperimenterStep, ExperimenterAgent | None]:
        """Run one `RUN_EXPERIMENT` turn (direct `#0` lease or fair-share `#1+` candidate menu)."""
        if (
            self.table.deterministic.fault_reason is not None
            or self.table.maintenance.study_in_progress
        ):
            EXPERIMENTER_STATE_GRAPH.validate_transition(
                ExperimenterStep.RUN_EXPERIMENT, ExperimenterStep.AWAIT_QUEUE
            )
            return False, ExperimenterStep.AWAIT_QUEUE, agent

        direct_id: str | None = None
        if (
            self.table.fifo_queue
            and self.table.fifo_queue[0] == BASELINE_ID
            and self.table.free_units()
            and not self.table.deterministic.covers_item(BASELINE_ID)
        ):
            with suppress(ValueError):
                self.table.claim_units(
                    BASELINE_ID,
                    owner=agent.agent_name,
                    resource_ids=None,
                    experimenter_model=agent.agent_runtime.agent_config.model,
                )
                direct_id = BASELINE_ID
                agent.claimed_in_turn.add(BASELINE_ID)
                self.workflow.save_checkpoint()

        menu_ids = [
            qid
            for qid in self.table.ordered_queued_ids(exclude_deferred=True)
            if not self.table.deterministic.covers_item(qid)
        ]
        if direct_id is None:
            if not menu_ids:
                return (
                    False,
                    self._yield_from_run_experiment(
                        worker_index, agent, desired_workers=desired_workers
                    ),
                    agent,
                )
            claim_allowance, ready_peers, _ = self.table.recommended_batch_claim_limit(
                owner=agent.agent_name, target_ids=menu_ids
            )
            if claim_allowance <= 0:
                next_idle = self._yield_from_run_experiment(
                    worker_index, agent, desired_workers=desired_workers
                )
                if ready_peers > 0:
                    self.table.notify_queue()
                return False, next_idle, agent

        self._workers_in_run_step.add(worker_index)
        try:
            run_prompt = render_run_experiment_prompt(
                self.table,
                agent,
                direct_id=direct_id,
                menu_ids=menu_ids,
            )

            def _run_turn_all_claims_handled(bound_agent: ExperimenterAgent = agent) -> bool:
                has_progress_or_drained = (
                    bool(bound_agent.claimed_in_turn)
                    or bool(bound_agent.tracked_in_turn)
                    or bool(bound_agent.settled_in_turn)
                    or not self.table.has_claimable_queued_experiment(
                        llm_only=True, owner=bound_agent.agent_name
                    )
                )
                return has_progress_or_drained and self._all_lease_ids_handled_in_turn(
                    bound_agent, bound_agent.claimed_in_turn
                )

            def _release_untracked_direct(
                bound_direct_id: str | None = direct_id,
                bound_agent: ExperimenterAgent = agent,
            ) -> None:
                if (
                    bound_direct_id is not None
                    and bound_direct_id in self.table.active_leases
                    and bound_direct_id not in bound_agent.tracked_in_turn
                ):
                    self.table.release_item_lease(bound_direct_id, requeue=True)

            if not await self._execute_measurement_turn(
                worker_index=worker_index,
                agent=agent,
                step=ExperimenterStep.RUN_EXPERIMENT,
                prompt=run_prompt,
                retry_prompt=(
                    "Your visible analysis is already in context: ensure every claimed "
                    "candidate has called `submit_experiment_report`, `track_experiment`, "
                    "`return_queued_experiment`, or `release_interrupted_lease` directly "
                    "now without repeating your prose."
                ),
                error_message=(
                    f"{agent.get_full_name()} did not settle or track claimed runs in `RUN_EXPERIMENT`."
                ),
                is_complete_fn=_run_turn_all_claims_handled,
                on_dead_before_turn=_release_untracked_direct,
            ):
                return False, ExperimenterStep.RUN_EXPERIMENT, None
            return True, ExperimenterStep.RUN_EXPERIMENT, agent
        finally:
            self._workers_in_run_step.discard(worker_index)
            if self.table.count_claimable_queued_experiments(llm_only=True) > len(
                self._workers_in_run_step
            ) or has_idle_proactive_infra_window(self.table):
                self.table.notify_queue()

    async def _step_check_experiments(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        desired_workers: int,
    ) -> tuple[bool, ExperimenterStep, ExperimenterAgent | None]:
        """Settle, re-track, or chain new claims for due leases owned by `agent`."""
        owned_ids = self.table.adopt_worker_leases(
            worker_index, agent, desired_workers=desired_workers
        )
        live_owned_ids = [eid for eid in owned_ids if eid in self.table.active_leases]
        if not live_owned_ids:
            return False, ExperimenterStep.AWAIT_QUEUE, agent

        now = time.monotonic()
        due_ids = [eid for eid in live_owned_ids if self.table.is_lease_due(eid, now=now)]
        if not due_ids:
            if self.table.has_claimable_queued_experiment(
                worker_index=worker_index, llm_only=True, owner=agent.agent_name
            ):
                EXPERIMENTER_STATE_GRAPH.validate_transition(
                    ExperimenterStep.CHECK_EXPERIMENTS, ExperimenterStep.RUN_EXPERIMENT
                )
                return False, ExperimenterStep.RUN_EXPERIMENT, agent
            return False, ExperimenterStep.CHECK_EXPERIMENTS, agent

        queued_menu_ids = (
            []
            if (
                self.table.deterministic.fault_reason is not None
                or self.table.maintenance.study_in_progress
            )
            else [
                qid
                for qid in self.table.ordered_queued_ids(exclude_deferred=True)
                if not self.table.deterministic.covers_item(qid)
            ]
        )
        check_prompt = render_check_experiments_prompt(
            self.table,
            agent,
            due_ids=due_ids,
            live_owned_ids=live_owned_ids,
            queued_menu_ids=queued_menu_ids,
        )
        if not await self._execute_measurement_turn(
            worker_index=worker_index,
            agent=agent,
            step=ExperimenterStep.CHECK_EXPERIMENTS,
            prompt=check_prompt,
            retry_prompt=(
                "Your visible analysis is already in context: call "
                "`submit_experiment_report`, `track_experiment`, "
                "`return_queued_experiment`, or `release_interrupted_lease` for "
                "every due and newly claimed run directly now without repeating prose."
            ),
            error_message=(
                f"{agent.get_full_name()} did not settle or re-track due runs in `CHECK_EXPERIMENTS`."
            ),
            is_complete_fn=lambda bound_agent=agent, bound_due=tuple(due_ids): (
                self._all_lease_ids_handled_in_turn(
                    bound_agent, (*bound_due, *bound_agent.claimed_in_turn)
                )
            ),
        ):
            return False, ExperimenterStep.CHECK_EXPERIMENTS, None
        return True, ExperimenterStep.CHECK_EXPERIMENTS, agent

    # ------------------------------------------------------------------
    # Private wait, yield, claim-cleanup, & measurement turn helpers
    # ------------------------------------------------------------------

    async def _wait_for_queue_signal(self, wake_signal: asyncio.Event) -> None:
        await self.workflow.wait_for_first_signal(
            wake_signal.wait(),
            self.workflow.stop_requested.wait(),
            self.workflow.task.wait_for_stop(),
        )

    def _yield_from_run_experiment(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        desired_workers: int,
    ) -> ExperimenterStep:
        next_idle = (
            ExperimenterStep.CHECK_EXPERIMENTS
            if self.table.owned_lease_ids_for_worker(
                worker_index, agent, desired_workers=desired_workers
            )
            else ExperimenterStep.AWAIT_QUEUE
        )
        EXPERIMENTER_STATE_GRAPH.validate_transition(ExperimenterStep.RUN_EXPERIMENT, next_idle)
        return next_idle

    def _release_untracked_turn_claims(self, agent: ExperimenterAgent) -> None:
        """Re-queue any candidate claimed in the current turn that exited without a live `pid`."""
        for cid in tuple(agent.claimed_in_turn):
            if cid in agent.tracked_in_turn or cid in agent.settled_in_turn:
                continue
            lease = self.table.active_leases.get(cid)
            if lease is not None and lease.owner == agent.agent_name and lease.pid is None:
                self.table.release_item_lease(cid, requeue=True)

    def _all_lease_ids_handled_in_turn(
        self,
        agent: ExperimenterAgent,
        target_ids: Sequence[str] | set[str],
    ) -> bool:
        return all(
            cid not in self.table.active_leases
            or cid in agent.tracked_in_turn
            or cid in agent.settled_in_turn
            for cid in target_ids
        )

    async def _execute_measurement_turn(
        self,
        *,
        worker_index: int,
        agent: ExperimenterAgent,
        step: ExperimenterStep,
        prompt: str,
        retry_prompt: str,
        error_message: str,
        is_complete_fn: Callable[[], bool],
        on_dead_before_turn: Callable[[], None] | None = None,
    ) -> bool:
        if not self.table.seats.is_live_worker_agent(worker_index, agent):
            if on_dead_before_turn is not None:
                on_dead_before_turn()
            return False
        spec = EXPERIMENTER_STATE_GRAPH.get(step)
        agent.run_turn_started_monotonic = time.monotonic()
        try:
            submitted = await agent.request_submission(
                prompt,
                spec.expected_tool_calls(),
                retry_prompt=retry_prompt,
                is_step_complete=is_complete_fn,
            )
            if not submitted and not is_complete_fn():
                raise AgentStepSubmissionError(error_message, agent=agent, step=str(step))
            return True
        finally:
            agent.run_turn_started_monotonic = None
            self._release_untracked_turn_claims(agent)
            self.table.reports.requeue_unreported_runs_for_owner(agent.agent_name)
            if (
                not self.table.deterministic.is_draining_for_shared_write
                and self.table.deterministic.has_pending_work()
            ):
                self.table.notify_queue()
