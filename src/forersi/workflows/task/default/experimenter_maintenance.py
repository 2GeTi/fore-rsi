# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `ExperimenterMaintenanceController` for `shared/` lock turns and idle frontier infra.

Exclusively owns `study_in_progress`, proactive frontier infrastructure checkpoint watermarks
(`last_infra_frontier_id`, `proactive_infra_ready`, `proactive_infra_turns_on_frontier`,
`proactive_infra_settled_eval_count`), and idle-maintenance preemption state.

Shared-edit turn classes:
    Mandatory / oversight (`idle_maintenance_mode=None`, `wait=True` writer-preferring lock):
        - `STUDY_ENVIRONMENT` initial bring-up
        - `deterministic_fault_repair` (pinned to `contract_owner` when free)
        - `host_maintenance` for `Coordinator` / `Watchdog` / `Supervisor` mail (`AgentState.WAITING` drain)
    Opportunistic idle (`wait=False` non-blocking try-lock + `<1.5s` queue preemption):
        - `proactive_frontier_infra` (off-loop `asyncio.to_thread` gap/freshness audit)
        - routine peer `host_maintenance`
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING, Literal

from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.exploration_pool.task_state import resolve_effective_time_budget
from forersi.workflow_runtimes.handoffs.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentStepSubmissionError,
    AgentTransientTurnError,
    AgentTurnError,
    is_closed_runtime_turn_race,
    is_conversation_local_turn_fault,
    isolate_local_worker_fault,
)
from forersi.workflow_runtimes.state_graph import ExpectedToolCalls

from .checkpoint import EXPERIMENTERS_WORKGROUP_NAME
from .experimenter_agent import ExperimenterAgent
from .experimenter_prompts import render_experimenter_prompt
from .frontier_infra_audit import (
    ARTIFACTS_DIR_NAME,
    audit_frontier_infra_gaps,
    count_settled_evaluations,
    prepare_idle_infra_snapshot,
    resolve_proactive_infra_frontier_item,
    should_wake_proactive_infra_on_frontier,
)
from .state_machine import EXPERIMENTER_STATE_GRAPH, ExperimenterStep

if TYPE_CHECKING:
    from .experimenter_driver import ExperimentLeaseTable
    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ExperimenterMaintenanceController",
]

type _IdleMaintenanceMode = Literal["proactive_frontier_infra", "host_maintenance"]


class ExperimenterMaintenanceController:
    """Single natural owner of `shared/` study/repair turns, proactive infra state, and preemption."""

    def __init__(self, table: ExperimentLeaseTable) -> None:
        self.table = table
        self.study_in_progress: bool = False
        self.last_infra_frontier_id: str | None = None
        self.proactive_infra_ready: bool = False
        self.proactive_infra_turns_on_frontier: int = 0
        self.proactive_infra_settled_eval_count: int = 0
        self._idle_maintenance_agent: ExperimenterAgent | None = None
        self._idle_maintenance_mode: _IdleMaintenanceMode | None = None
        self._idle_maintenance_preempted: bool = False

    @property
    def workflow(self) -> TaskDefaultWorkflow:
        return self.table.workflow

    # ------------------------------------------------------------------
    # Read-only pinned infra-worker selection
    # ------------------------------------------------------------------

    def preferred_infra_worker_index(
        self,
        desired_workers: int,
        *,
        for_fault_repair: bool = False,
    ) -> int:
        """Select the authoritative worker slot for `deterministic_fault_repair` and `proactive_frontier_infra`.

        Priority:
            1. `deterministic.contract_owner` preserving warm context whenever eligible (for fault
               repair, also pinned when holding only an interrupted lease awaiting cleanup).
            2. An already-live or saved warm non-retired available `Experimenter` seat.
            3. Lowest available slot, falling back to `owner_idx` or `0`.
        """
        if desired_workers <= 1:
            return 0
        owner_idx: int | None = None
        if owner_name := self.table.deterministic.contract_owner:
            owner_idx = self.table.seats.find_worker_index_for_agent(owner_name, desired_workers)
            if owner_idx is not None:
                owner_eligible = (
                    not self._worker_has_non_interrupted_active_lease(owner_idx, desired_workers)
                    if for_fault_repair
                    else self._is_worker_available_for_infra(owner_idx, desired_workers)
                )
                if owner_eligible:
                    return owner_idx
        for idx in range(desired_workers):
            live = self.table.seats.live_agent(idx)
            if (
                live is not None
                and not live.agent_runtime.closed
                and live.state not in (AgentState.RETIRED, AgentState.FAILED)
                and self._is_worker_available_for_infra(idx, desired_workers)
            ):
                return idx
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        saved_names = self.table.seats.saved_agent_names
        for idx in range(min(desired_workers, len(saved_names))):
            saved_name = saved_names[idx]
            if (
                saved_name
                and (group is None or not group.is_member_retired(saved_name))
                and self._is_worker_available_for_infra(idx, desired_workers)
            ):
                return idx
        for idx in range(desired_workers):
            if self._is_worker_available_for_infra(idx, desired_workers):
                return idx
        return owner_idx if owner_idx is not None else 0

    # ------------------------------------------------------------------
    # Checkpoint sync, dirtying, teardown reset, & queue preemption
    # ------------------------------------------------------------------

    def restore_from_checkpoint(self) -> None:
        """Restore proactive frontier infrastructure watermarks from `workflow.checkpoint`."""
        ckpt = self.workflow.checkpoint
        self.last_infra_frontier_id = ckpt.last_infra_frontier_id
        self.proactive_infra_ready = bool(
            self.last_infra_frontier_id and ckpt.proactive_infra_ready
        )
        self.proactive_infra_turns_on_frontier = 0
        self.proactive_infra_settled_eval_count = int(ckpt.proactive_infra_settled_eval_count or 0)

    def clear_preemption_state(self) -> None:
        """Reset transient idle-maintenance preemption tracking on workflow teardown."""
        self._idle_maintenance_agent = None
        self._idle_maintenance_mode = None
        self._idle_maintenance_preempted = False

    def mark_proactive_infra_dirty(self) -> None:
        """Re-allow idle `proactive_frontier_infra` iteration after new messages, steers, or revisions."""
        if self.proactive_infra_ready or self.workflow.checkpoint.proactive_infra_ready:
            self.proactive_infra_ready = False
            self.workflow.checkpoint.proactive_infra_ready = False
        self.proactive_infra_turns_on_frontier = 0
        self.table.notify_queue()

    def maybe_preempt_idle_maintenance(self, exploration_id: str) -> None:
        """Preempt an in-flight opportunistic idle turn when `exploration_id` needs capacity.

        Purpose:
            Ensure newly queued formal experiments never wait behind optional idle turns holding
            `shared/` locks or the sole worker slot.
        Callers:
            `ExperimentLeaseTable.enqueue_experiment`.
        Outputs & side effects:
            Schedules a one-shot preemption task on `workflow.subflow_tasks` and sets
            `_idle_maintenance_preempted = True` to deduplicate burst enqueues.
        Failure & rollback invariants:
            No-op when no idle turn is active, already preempted, stopping, or outside a loop.
        """
        maint_agent = self._idle_maintenance_agent
        maint_mode = self._idle_maintenance_mode
        if (
            maint_agent is None
            or maint_mode is None
            or self._idle_maintenance_preempted
            or self.workflow.should_stop_execution()
            or not self._should_preempt_idle_maintenance(maint_agent)
        ):
            return
        self._idle_maintenance_preempted = True
        with suppress(RuntimeError):
            asyncio.get_running_loop()
            self.workflow.subflow_tasks.create_task(
                self._preempt_idle_maintenance_for_queued_candidate(
                    maint_agent,
                    exploration_id,
                    mode=maint_mode,
                )
            )

    # ------------------------------------------------------------------
    # Shared-lock turn entry points
    # ------------------------------------------------------------------

    async def run_study_environment(
        self,
        worker_index: int,
        workspace_id: str,
        agent: ExperimenterAgent | None,
        wake_signal: asyncio.Event,
    ) -> tuple[ExperimenterStep, ExperimenterAgent | None]:
        """Run initial `STUDY_ENVIRONMENT` bring-up to author `shared/experiment_runbook.md`."""
        if self.workflow.runbook_path.is_file():
            self.table.runbook_ready = True
        if self.table.runbook_ready or self.study_in_progress:
            return ExperimenterStep.AWAIT_QUEUE, agent
        if (
            self.workflow.reference_sessions
            and not self.table.reference_adoption_resolved
            and not self.workflow.has_baseline_item()
        ):
            await self.workflow.wait_for_first_signal(
                wake_signal.wait(),
                self.workflow.stop_requested.wait(),
                self.workflow.task.wait_for_stop(),
            )
            return ExperimenterStep.STUDY_ENVIRONMENT, agent

        self.study_in_progress = True
        try:
            agent = await self.table.seats.ensure_worker_agent(worker_index, workspace_id, agent)
            if not self.table.seats.is_live_worker_agent(worker_index, agent):
                return ExperimenterStep.STUDY_ENVIRONMENT, None
            baseline_item = (
                self.workflow.exploration_pool.get(BASELINE_ID)
                if self.workflow.has_baseline_item()
                else None
            )
            study_prompt = render_experimenter_prompt(
                self.table,
                agent,
                "experimenter/study_framework.j2",
                {
                    "workspaces_directory": self.workflow.workspaces_directory,
                    "resource_units": dict(self.table.resource_units),
                    "refresh_existing": self.workflow.runbook_path.is_file(),
                    "time_budget_seconds": resolve_effective_time_budget(
                        self.workflow.session_directory
                    ),
                    "baseline_registered": baseline_item is not None,
                    "baseline_workspace_path": (
                        baseline_item.code_workspace_path if baseline_item is not None else None
                    ),
                    "baseline_experiment_spec": (
                        baseline_item.experiment_spec if baseline_item is not None else None
                    ),
                    "baseline_experiment_commands": (
                        list(baseline_item.experiment_commands) if baseline_item is not None else []
                    ),
                },
            )
            spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.STUDY_ENVIRONMENT)
            submitted, agent = await self._run_authorized_shared_turn(
                worker_index=worker_index,
                agent=agent,
                prompt=study_prompt,
                step_label=str(ExperimenterStep.STUDY_ENVIRONMENT),
                expected_tools=spec.expected_tool_calls(),
                retry_prompt=(
                    f"Your visible analysis is already in context: ensure "
                    f"`{self.workflow.runbook_path}` is saved on disk and call "
                    "`complete_environment_study` directly without repeating your prose."
                ),
                is_step_complete=self.workflow.runbook_path.is_file,
            )
            if submitted is None:
                if self.workflow.runbook_path.is_file():
                    self.table.runbook_ready = True
                    return ExperimenterStep.AWAIT_QUEUE, agent
                return ExperimenterStep.STUDY_ENVIRONMENT, agent
            if not submitted and not self.workflow.runbook_path.is_file():
                assert agent is not None
                raise AgentStepSubmissionError(
                    f"{agent.get_full_name()} did not complete `STUDY_ENVIRONMENT`.",
                    agent=agent,
                    step=str(ExperimenterStep.STUDY_ENVIRONMENT),
                )
            self.table.runbook_ready = self.workflow.runbook_path.is_file()
            assert agent is not None
            self.table.deterministic.ensure_wave_supervisor()
            self.table.notify_queue()
            self.workflow.explorers.wake_all()
            EXPERIMENTER_STATE_GRAPH.validate_transition(
                ExperimenterStep.STUDY_ENVIRONMENT,
                ExperimenterStep.AWAIT_QUEUE,
            )
            return (
                ExperimenterStep.AWAIT_QUEUE,
                await self.table.seats.rotate_worker_agent_if_needed(worker_index, agent),
            )
        finally:
            self.study_in_progress = False
            self.table.notify_queue()

    async def run_deterministic_fault_repair(
        self,
        worker_index: int,
        workspace_id: str,
        agent: ExperimenterAgent | None,
    ) -> ExperimenterAgent | None:
        """Run one writer-preferring `STUDY_ENVIRONMENT` turn to repair a deterministic harness fault."""
        fault_note = self.table.deterministic.fault_reason
        EXPERIMENTER_STATE_GRAPH.validate_transition(
            ExperimenterStep.AWAIT_QUEUE,
            ExperimenterStep.STUDY_ENVIRONMENT,
        )
        self.study_in_progress = True
        try:
            agent = await self.table.seats.ensure_worker_agent(worker_index, workspace_id, agent)
            if not self.table.seats.is_live_worker_agent(worker_index, agent):
                return None
            repair_prompt = render_experimenter_prompt(
                self.table,
                agent,
                "experimenter/study_framework.j2",
                {
                    "maintenance_mode": "deterministic_fault_repair",
                    "deterministic_fault_reason": fault_note,
                    "eval_contract": (
                        self.table.deterministic.contract.model_dump(mode="json")
                        if self.table.deterministic.contract is not None
                        else None
                    ),
                    "free_units": self.table.free_units(),
                    "allocations": {
                        eid: list(lease.units) for eid, lease in self.table.active_leases.items()
                    },
                    "queued_experiments": self.table.ordered_queued_ids(),
                },
            )
            spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.STUDY_ENVIRONMENT)
            submitted, agent = await self._run_authorized_shared_turn(
                worker_index=worker_index,
                agent=agent,
                prompt=repair_prompt,
                step_label="deterministic_fault_repair",
                expected_tools=spec.expected_tool_calls(),
                retry_prompt=(
                    f"Your fault diagnosis is already in context: ensure "
                    f"`{self.workflow.runbook_path}` and repaired `shared/` scripts "
                    "are saved on disk, then call `complete_environment_study` "
                    "(passing updated `evaluation_contract` or `clear_evaluation_contract=True`) "
                    "directly without repeating prose."
                ),
            )
            if submitted is None:
                return agent
            if not submitted:
                assert agent is not None
                raise AgentStepSubmissionError(
                    f"{agent.get_full_name()} did not complete `deterministic_fault_repair`.",
                    agent=agent,
                    step="deterministic_fault_repair",
                )
            if self.table.deterministic.fault_reason == fault_note:
                if self.table.deterministic.contract is not None:
                    try:
                        await self.table.deterministic.register_contract(
                            self.table.deterministic.contract,
                            owner_id=agent.agent_name if agent is not None else None,
                        )
                    except ValueError as contract_err:
                        self.table.deterministic.fault_reason = str(contract_err)
                        self.workflow.save_checkpoint()
                else:
                    self.table.deterministic.fault_reason = None
                    self.workflow.save_checkpoint()
                    self.workflow.ensure_worker_pool_capacity()
            EXPERIMENTER_STATE_GRAPH.validate_transition(
                ExperimenterStep.STUDY_ENVIRONMENT,
                ExperimenterStep.AWAIT_QUEUE,
            )
            self.table.notify_queue()
            assert agent is not None
            return await self.table.seats.rotate_worker_agent_if_needed(worker_index, agent)
        finally:
            self.study_in_progress = False
            self.table.notify_queue()

    async def maybe_run_proactive_frontier_infra(
        self,
        worker_index: int,
        workspace_id: str,
        agent: ExperimenterAgent | None,
        *,
        desired_workers: int,
    ) -> tuple[bool, ExperimenterAgent | None]:
        """Scan and run one bounded opportunistic `proactive_frontier_infra` turn when hardware is idle."""
        eligible = (
            worker_index == self.preferred_infra_worker_index(desired_workers)
            and worker_index < desired_workers
            and self.table.runbook_ready
            and not self.study_in_progress
            and self.table.deterministic.fault_reason is None
            and not self.workflow.has_pending_closeout_request()
            and bool(self.table.free_units())
            and not self.table.has_claimable_queued_experiment()
            and self.table.deterministic.can_enter_idle_shared_maintenance()
        )
        proactive_frontier = (
            resolve_proactive_infra_frontier_item(self.workflow) if eligible else None
        )
        if proactive_frontier is None or proactive_frontier.exploration_id is None:
            return False, agent

        target_frontier_id = proactive_frontier.exploration_id
        settled_eval_count = count_settled_evaluations(self.workflow)
        should_rescan = (
            self.proactive_infra_ready
            and settled_eval_count > self.proactive_infra_settled_eval_count
        )
        if target_frontier_id != self.last_infra_frontier_id or should_rescan:
            prior_frontier_id = self.last_infra_frontier_id
            needs_infra = await asyncio.to_thread(
                should_wake_proactive_infra_on_frontier,
                self.table,
                proactive_frontier,
                agent,
                prior_frontier_id=prior_frontier_id,
            )
            if needs_infra or target_frontier_id != prior_frontier_id:
                self.proactive_infra_turns_on_frontier = 0
            self._persist_proactive_infra_state(
                target_frontier_id,
                ready=not needs_infra,
                settled_eval_count=settled_eval_count,
                save=not needs_infra,
            )

        if (
            self.proactive_infra_ready
            or self.study_in_progress
            or self.table.deterministic.fault_reason is not None
            or self.table.has_claimable_queued_experiment()
            or not self.table.deterministic.can_enter_idle_shared_maintenance()
        ):
            return False, agent

        EXPERIMENTER_STATE_GRAPH.validate_transition(
            ExperimenterStep.AWAIT_QUEUE,
            ExperimenterStep.STUDY_ENVIRONMENT,
        )
        self.study_in_progress = True
        try:
            agent = await self.table.seats.ensure_worker_agent(worker_index, workspace_id, agent)
            if (
                not self.table.seats.is_live_worker_agent(worker_index, agent)
                or self.table.has_claimable_queued_experiment()
                or not self.table.deterministic.can_enter_idle_shared_maintenance()
                or bool(agent.inbox)
            ):
                if not self.table.seats.is_live_worker_agent(worker_index, agent):
                    agent = None
                return True, agent

            agent.completed_infra_ready = None
            infra_gaps, idle_efficiency_brief = await asyncio.to_thread(
                prepare_idle_infra_snapshot,
                self.workflow,
                proactive_frontier,
                agent,
            )
            frontier_dir = self.workflow.exploration_pool.item_directory(
                target_frontier_id, proactive_frontier.name
            )
            infra_prompt = render_experimenter_prompt(
                self.table,
                agent,
                "experimenter/study_framework.j2",
                {
                    "maintenance_mode": "proactive_frontier_infra",
                    "free_units": self.table.free_units(),
                    "allocations": {
                        eid: list(lease.units) for eid, lease in self.table.active_leases.items()
                    },
                    "frontier_exploration_id": target_frontier_id,
                    "frontier_item": proactive_frontier,
                    "frontier_workspace_path": proactive_frontier.code_workspace_path,
                    "frontier_artifacts_directory": frontier_dir / ARTIFACTS_DIR_NAME,
                    "comparison_catalog": self.workflow.comparison_catalog_summary(),
                    "idle_efficiency_brief": idle_efficiency_brief,
                    "objective_infra_gaps": infra_gaps,
                    "proactive_infra_turn_index": self.proactive_infra_turns_on_frontier + 1,
                },
            )
            spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.STUDY_ENVIRONMENT)
            infra_preempted: list[bool] = [False]
            submitted, agent = await self._run_authorized_shared_turn(
                worker_index=worker_index,
                agent=agent,
                prompt=infra_prompt,
                step_label="proactive_frontier_infra",
                expected_tools=spec.expected_tool_calls(),
                retry_prompt=(
                    f"Your visible infrastructure analysis is already in context: "
                    f"save `{self.workflow.runbook_path}` and call "
                    "`complete_environment_study` directly without repeating prose."
                ),
                on_local_fault_settle_frontier_id=target_frontier_id,
                idle_maintenance_mode="proactive_frontier_infra",
                idle_preempted_out=infra_preempted,
            )
            if submitted is None:
                return True, agent
            if not submitted and not infra_preempted[0]:
                assert agent is not None
                raise AgentStepSubmissionError(
                    f"{agent.get_full_name()} did not call `complete_environment_study`.",
                    agent=agent,
                    step="proactive_frontier_infra",
                )
            assert agent is not None
            if infra_preempted[0]:
                infra_settled = False
            else:
                self.proactive_infra_turns_on_frontier += 1
                remaining_gaps = await asyncio.to_thread(
                    audit_frontier_infra_gaps,
                    self.workflow,
                    proactive_frontier,
                    agent,
                )
                max_gap_attempts = max(2, len(infra_gaps) + 1)
                infra_settled = (
                    False
                    if agent.completed_infra_ready is False
                    else (
                        True
                        if not remaining_gaps
                        else (
                            bool(agent.completed_infra_ready)
                            and self.proactive_infra_turns_on_frontier >= max_gap_attempts
                        )
                    )
                )
            self._persist_proactive_infra_state(
                target_frontier_id,
                ready=infra_settled,
                settled_eval_count=count_settled_evaluations(self.workflow),
                save=True,
            )
            EXPERIMENTER_STATE_GRAPH.validate_transition(
                ExperimenterStep.STUDY_ENVIRONMENT,
                ExperimenterStep.AWAIT_QUEUE,
            )
            return True, await self.table.seats.rotate_worker_agent_if_needed(worker_index, agent)
        finally:
            self.study_in_progress = False
            self.table.notify_queue()

    async def run_inbox_maintenance(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        has_oversight_inbox: bool,
    ) -> ExperimenterAgent | None:
        """Run one `host_maintenance` turn (writer-preferring for oversight mail, non-blocking for peers)."""
        if not self.table.seats.is_live_worker_agent(worker_index, agent):
            return None
        bound_agent = agent

        def _render_maint_prompt(target_agent: ExperimenterAgent = bound_agent) -> str:
            return render_experimenter_prompt(
                self.table,
                target_agent,
                "experimenter/study_framework.j2",
                {
                    "maintenance_mode": "inbox_request",
                    "allocations": {
                        eid: list(lease.units) for eid, lease in self.table.active_leases.items()
                    },
                },
            )

        try:
            _, next_agent = await self._run_authorized_shared_turn(
                worker_index=worker_index,
                agent=agent,
                prompt=_render_maint_prompt,
                step_label="host_maintenance",
                idle_maintenance_mode=None if has_oversight_inbox else "host_maintenance",
            )
            return next_agent
        finally:
            self.table.notify_queue()

    # ------------------------------------------------------------------
    # Private shared-lock scope, checkpoint sync, preemption, & slot checks
    # ------------------------------------------------------------------

    def _persist_proactive_infra_state(
        self,
        frontier_id: str,
        *,
        ready: bool,
        settled_eval_count: int | None = None,
        save: bool = False,
    ) -> None:
        self.last_infra_frontier_id = frontier_id
        self.proactive_infra_ready = ready
        self.workflow.checkpoint.last_infra_frontier_id = frontier_id
        self.workflow.checkpoint.proactive_infra_ready = ready
        if settled_eval_count is not None:
            self.proactive_infra_settled_eval_count = settled_eval_count
            self.workflow.checkpoint.proactive_infra_settled_eval_count = settled_eval_count
        if save:
            self.workflow.save_checkpoint()

    def _is_worker_available_for_infra(
        self,
        worker_index: int,
        desired_workers: int,
    ) -> bool:
        if (
            worker_index < 0
            or worker_index >= desired_workers
            or self.table.workers.is_worker_in_run_step(worker_index)
        ):
            return False
        live = self.table.seats.live_agent(worker_index)
        return not self.table.owned_lease_ids_for_worker(
            worker_index,
            live,
            desired_workers=desired_workers,
        )

    def _worker_has_non_interrupted_active_lease(
        self,
        worker_index: int,
        desired_workers: int,
    ) -> bool:
        if self.table.workers.is_worker_in_run_step(worker_index):
            return True
        live = self.table.seats.live_agent(worker_index)
        owned_ids = self.table.owned_lease_ids_for_worker(
            worker_index,
            live,
            desired_workers=desired_workers,
        )
        return any(
            (lease := self.table.active_leases.get(eid)) is not None and not lease.interrupted
            for eid in owned_ids
        )

    def _should_preempt_idle_maintenance(self, maint_agent: ExperimenterAgent) -> bool:
        if (
            self.table.deterministic.contract is not None
            and self.table.deterministic.fault_reason is None
            and bool(self.table.free_units())
        ):
            return True
        desired_workers = self.table.desired_worker_count()
        leased_peer_owners = {
            lease.owner
            for lease in self.table.active_leases.values()
            if lease.owner and lease.owner != maint_agent.agent_name
        }
        idle_peer_workers = max(0, desired_workers - len(leased_peer_owners) - 1)
        if idle_peer_workers <= 0:
            return True
        non_deferred_units = self.table.queued_unit_requirements().values()
        if not non_deferred_units:
            return False
        spare_free_units = max(0, len(self.table.free_units()) - 1)
        return (
            len(non_deferred_units) > idle_peer_workers
            or sum(non_deferred_units) > spare_free_units
        )

    async def _preempt_idle_maintenance_for_queued_candidate(
        self,
        agent: ExperimenterAgent,
        exploration_id: str,
        *,
        mode: _IdleMaintenanceMode,
    ) -> None:
        if mode == "host_maintenance":
            notice = (
                f"Formal experiment candidate `#{exploration_id}` just entered the measurement queue "
                "and is waiting for your `shared/` maintenance lock to release. Finish any atomic "
                f"`shared/` write right now, leave `{self.workflow.runbook_path}` consistent, and "
                "end this maintenance turn immediately so the host re-seals `shared/` automatically "
                "and starts evaluation without delay."
            )
        else:
            notice = (
                f"Formal experiment candidate `#{exploration_id}` just entered the measurement queue. "
                f"Wrap up your current atomic `shared/` write immediately, release any temporary "
                f"hardware lock or diagnostic probe, update `{self.workflow.runbook_path}`, and call "
                "`complete_environment_study` right away so candidate evaluation starts without delay."
            )
        steered = await agent.preempt_and_steer(notice, sender="workflow", queue_if_idle=False)
        if not steered and self._idle_maintenance_agent is agent:
            self._idle_maintenance_preempted = False

    async def _run_authorized_shared_turn(
        self,
        *,
        worker_index: int,
        agent: ExperimenterAgent,
        prompt: str | Callable[[], str],
        step_label: str,
        expected_tools: ExpectedToolCalls | None = None,
        retry_prompt: str | None = None,
        is_step_complete: Callable[[], bool] | None = None,
        on_local_fault_settle_frontier_id: str | None = None,
        idle_maintenance_mode: _IdleMaintenanceMode | None = None,
        idle_preempted_out: list[bool] | None = None,
    ) -> tuple[bool | None, ExperimenterAgent | None]:
        """Run one `STUDY_ENVIRONMENT` or maintenance turn under `authorized_shared_edit_scope`."""
        is_idle = idle_maintenance_mode is not None
        waiting_for_readers = False
        try:
            if is_idle and (
                self.table.has_claimable_queued_experiment()
                or not self.table.deterministic.can_enter_idle_shared_maintenance()
            ):
                if idle_preempted_out is not None:
                    idle_preempted_out[0] = True
                return None, agent
            if not is_idle and self.table.deterministic.shared_rw_lock.active_readers > 0:
                await agent.set_state(AgentState.WAITING)
                waiting_for_readers = True
            async with self.table.deterministic.authorized_shared_edit_scope(
                owner_id=agent.agent_name,
                wait=not is_idle,
            ) as lock_acquired:
                waiting_for_readers = False
                if not lock_acquired:
                    if idle_preempted_out is not None:
                        idle_preempted_out[0] = True
                    return None, agent
                if is_idle:
                    if (
                        self.table.has_claimable_queued_experiment()
                        or self.table.deterministic.has_pending_work()
                    ):
                        if idle_preempted_out is not None:
                            idle_preempted_out[0] = True
                        return None, agent
                    self._idle_maintenance_agent = agent
                    self._idle_maintenance_mode = idle_maintenance_mode
                    self._idle_maintenance_preempted = False
                resolved_prompt = prompt if isinstance(prompt, str) else prompt()
                try:
                    if expected_tools is None:
                        await agent.run_unstructured_turn(resolved_prompt, step=step_label)
                        return True, agent
                    submitted = await agent.request_submission(
                        resolved_prompt,
                        expected_tools,
                        retry_prompt=retry_prompt,
                        is_step_complete=is_step_complete,
                    )
                    return submitted, agent
                finally:
                    if is_idle and self._idle_maintenance_agent is agent:
                        if idle_preempted_out is not None and self._idle_maintenance_preempted:
                            idle_preempted_out[0] = True
                        self._idle_maintenance_agent = None
                        self._idle_maintenance_mode = None
                        self._idle_maintenance_preempted = False
        except (AgentKickedTurnError, AgentTransientTurnError):
            await asyncio.sleep(0.5)
            return None, agent
        except AgentQuotaExhaustedError as quota_err:
            live_ag = agent if self.table.seats.live_agent(worker_index) is agent else None
            next_ag = await self.table.seats.handle_experimenter_quota_failover(
                worker_index,
                live_ag,
                quota_err,
            )
            return None, next_ag
        except AgentTurnError as turn_err:
            if is_conversation_local_turn_fault(
                turn_err,
                model_verified=agent.ensure_model_verified_from_history(),
            ):
                if on_local_fault_settle_frontier_id is not None:
                    self._persist_proactive_infra_state(
                        on_local_fault_settle_frontier_id,
                        ready=True,
                        save=True,
                    )
                await isolate_local_worker_fault(agent, reason=f"{step_label}: {turn_err}")
                return None, agent
            raise
        except RuntimeError as rt_err:
            if is_closed_runtime_turn_race(
                rt_err,
                agent,
                workflow_stopping=self.workflow.should_stop_execution(),
            ):
                self.table.seats.drop_live_worker_agent(worker_index, agent)
                return None, None
            raise
        finally:
            if (
                waiting_for_readers
                and agent.state == AgentState.WAITING
                and not self.workflow.should_stop_execution()
            ):
                with suppress(Exception):
                    await agent.set_state(agent.idle_state)
