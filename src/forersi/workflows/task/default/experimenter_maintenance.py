# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `ExperimenterMaintenanceController` for `shared/` lock turns and concurrent infra.

Exclusively owns `study_in_progress`, `proactive_infra_in_progress`, proactive frontier
infrastructure checkpoint watermarks (`last_infra_frontier_id`, `proactive_infra_ready`,
`proactive_infra_turns_on_frontier`, `proactive_infra_settled_eval_count`), and maintenance
preemption state.

Maintenance turn classes:
    Exclusive `shared/`-write (`hold_shared_write_lock=True`, writer-preferring gentle drain):
        - `STUDY_ENVIRONMENT` initial bring-up (`study_in_progress=True`)
        - `deterministic_fault_repair` (`study_in_progress=True`, pinned to `contract_owner` when free)
        - `host_maintenance` for `Coordinator` / `Watchdog` / `Supervisor` mail (`AgentState.WAITING` drain)
    Concurrent lock-free (`hold_shared_write_lock=False`, zero blocking of 0-token waves):
        - `proactive_frontier_infra` (`proactive_infra_in_progress=True`, off-loop gap/freshness audit,
          host utilization checks, profiling, and isolated staging; only acquires short write lock
          inside `register_evaluation_contract` / `complete_environment_study` when promoting staged files)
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
from .deterministic_scheduler import is_deterministic_lease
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
        self.proactive_infra_in_progress: bool = False
        self.last_infra_frontier_id: str | None = None
        self.proactive_infra_ready: bool = False
        self.proactive_infra_turns_on_frontier: int = 0
        self.proactive_infra_settled_eval_count: int = 0
        self._idle_maintenance_turns: dict[ExperimenterAgent, _IdleMaintenanceMode] = {}
        self._preempted_idle_agents: set[ExperimenterAgent] = set()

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
                    (
                        not self._worker_has_non_interrupted_active_lease(
                            owner_idx, desired_workers
                        )
                        and not self._is_worker_in_concurrent_maintenance(owner_idx)
                    )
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
        self.proactive_infra_in_progress = False
        self._idle_maintenance_turns.clear()
        self._preempted_idle_agents.clear()

    def mark_proactive_infra_dirty(self) -> None:
        """Re-allow idle `proactive_frontier_infra` iteration after new messages, steers, or revisions."""
        if self.proactive_infra_ready or self.workflow.checkpoint.proactive_infra_ready:
            self.proactive_infra_ready = False
            self.workflow.checkpoint.proactive_infra_ready = False
        self.proactive_infra_turns_on_frontier = 0
        self.table.notify_queue()

    def maybe_preempt_idle_maintenance(self, exploration_id: str) -> None:
        """Preempt in-flight concurrent maintenance seat(s) when `exploration_id` needs LLM capacity.

        Purpose:
            Ensure newly queued LLM-managed experiments never wait behind optional maintenance
            turns when not enough idle peer `Experimenter` seats are free to claim them.
        Callers:
            `ExperimentLeaseTable.enqueue_experiment`.
        Outputs & side effects:
            Schedules one-shot preemption tasks on `workflow.subflow_tasks` and records each
            targeted seat in `_preempted_idle_agents` to deduplicate burst enqueues.
        Failure & rollback invariants:
            No-op when no concurrent maintenance turn is active, all active turns are already
            preempted, stopping, or outside an event loop.
        """
        if not self._idle_maintenance_turns or self.workflow.should_stop_execution():
            return
        for maint_agent, maint_mode in tuple(self._idle_maintenance_turns.items()):
            if maint_agent in self._preempted_idle_agents:
                continue
            if not self._should_preempt_idle_maintenance(maint_agent):
                continue
            self._preempted_idle_agents.add(maint_agent)
            with suppress(RuntimeError):
                asyncio.get_running_loop()
                self.workflow.subflow_tasks.create_task(
                    self._preempt_idle_maintenance_for_queued_candidate(
                        maint_agent,
                        exploration_id,
                        mode=maint_mode,
                    )
                )

    def preempt_concurrent_maintenance(
        self,
        *,
        reason: str,
        exclude_agent_name: str | None = None,
    ) -> None:
        """Preempt active concurrent maintenance turns when a fault or exclusive `shared/` write starts."""
        if not self._idle_maintenance_turns or self.workflow.should_stop_execution():
            return
        excluded = (exclude_agent_name or "").strip()
        for maint_agent, maint_mode in tuple(self._idle_maintenance_turns.items()):
            if (excluded and maint_agent.agent_name == excluded) or (
                maint_agent in self._preempted_idle_agents
            ):
                continue
            self._preempted_idle_agents.add(maint_agent)
            notice = (
                f"{reason} End this concurrent maintenance turn immediately without modifying "
                "`shared/` or registering stale contracts."
                if maint_mode == "host_maintenance"
                else f"{reason} Wrap up immediately without modifying `shared/` or registering stale "
                "contracts, and call `complete_environment_study(infra_ready=False)` right away."
            )
            with suppress(RuntimeError):
                asyncio.get_running_loop()
                self.workflow.subflow_tasks.create_task(
                    self._deliver_idle_preemption(maint_agent, notice)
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
                        await self.table.deterministic.commit_shared_update(
                            self.table.deterministic.contract,
                            owner_id=agent.agent_name if agent is not None else None,
                            allow_defer=False,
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
        """Scan and run one bounded concurrent `proactive_frontier_infra` turn without blocking waves."""
        owner_name = self.table.seats.resolve_worker_owner_name(worker_index, agent)
        eligible = (
            worker_index == self.preferred_infra_worker_index(desired_workers)
            and worker_index < desired_workers
            and self.table.runbook_ready
            and not self.study_in_progress
            and not self.proactive_infra_in_progress
            and self.table.deterministic.fault_reason is None
            and not self.table.deterministic.is_draining_for_shared_write
            and not self.workflow.has_pending_closeout_request()
            and not self.table.has_claimable_queued_experiment(
                worker_index=worker_index,
                llm_only=True,
                owner=owner_name,
            )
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
            or self.proactive_infra_in_progress
            or self.table.deterministic.fault_reason is not None
            or self.table.deterministic.is_draining_for_shared_write
            or self.table.has_claimable_queued_experiment(
                worker_index=worker_index,
                llm_only=True,
                owner=owner_name,
            )
        ):
            return False, agent

        EXPERIMENTER_STATE_GRAPH.validate_transition(
            ExperimenterStep.AWAIT_QUEUE,
            ExperimenterStep.STUDY_ENVIRONMENT,
        )
        self.proactive_infra_in_progress = True
        try:
            agent = await self.table.seats.ensure_worker_agent(worker_index, workspace_id, agent)
            if (
                not self.table.seats.is_live_worker_agent(worker_index, agent)
                or self.study_in_progress
                or self.table.deterministic.fault_reason is not None
                or self.table.deterministic.is_draining_for_shared_write
                or self.table.has_claimable_queued_experiment(
                    worker_index=worker_index,
                    llm_only=True,
                    owner=agent.agent_name,
                )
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
            eval_staging_dir = (
                self.workflow.runtime_directory / "eval_staging" / agent.agent_name
            ).resolve()
            infra_prompt = render_experimenter_prompt(
                self.table,
                agent,
                "experimenter/study_framework.j2",
                {
                    "maintenance_mode": "proactive_frontier_infra",
                    "shared_write_lock_held": False,
                    "sealed_shared_active": bool(
                        self.table.deterministic.contract is not None
                        and self.table.deterministic.readonly_manifest is not None
                    ),
                    "eval_staging_directory": eval_staging_dir,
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
                infra_settled = agent.completed_infra_ready is not False and (
                    not remaining_gaps
                    or (
                        bool(agent.completed_infra_ready)
                        and (
                            self.proactive_infra_turns_on_frontier >= max_gap_attempts
                            or not self.table.free_units()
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
            self.proactive_infra_in_progress = False
            self.table.notify_queue()

    async def run_inbox_maintenance(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        has_oversight_inbox: bool,
    ) -> ExperimenterAgent | None:
        """Run one `host_maintenance` turn (exclusive write lock for oversight mail, concurrent for peers)."""
        if not self.table.seats.is_live_worker_agent(worker_index, agent):
            return None
        bound_agent = agent
        eval_staging_dir = (
            self.workflow.runtime_directory / "eval_staging" / agent.agent_name
        ).resolve()

        def _render_maint_prompt(target_agent: ExperimenterAgent = bound_agent) -> str:
            return render_experimenter_prompt(
                self.table,
                target_agent,
                "experimenter/study_framework.j2",
                {
                    "maintenance_mode": "inbox_request",
                    "shared_write_lock_held": has_oversight_inbox,
                    "sealed_shared_active": bool(
                        self.table.deterministic.contract is not None
                        and self.table.deterministic.readonly_manifest is not None
                    ),
                    "eval_staging_directory": eval_staging_dir,
                    "free_units": self.table.free_units(),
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

    def _is_worker_in_concurrent_maintenance(self, worker_index: int) -> bool:
        live = self.table.seats.live_agent(worker_index)
        return live is not None and live in self._idle_maintenance_turns

    def _is_worker_available_for_infra(
        self,
        worker_index: int,
        desired_workers: int,
    ) -> bool:
        if (
            worker_index < 0
            or worker_index >= desired_workers
            or self.table.workers.is_worker_in_run_step(worker_index)
            or self._is_worker_in_concurrent_maintenance(worker_index)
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
        llm_queued_units = self.table.queued_unit_requirements(llm_only=True)
        if not llm_queued_units:
            return False
        desired_workers = self.table.desired_worker_count()
        busy_peer_names = {
            lease.owner
            for lease in self.table.active_leases.values()
            if lease.owner
            and lease.owner != maint_agent.agent_name
            and not is_deterministic_lease(lease)
        } | {
            peer.agent_name
            for peer in self._idle_maintenance_turns
            if peer is not maint_agent and peer not in self._preempted_idle_agents
        }
        idle_peer_workers = max(0, desired_workers - len(busy_peer_names) - 1)
        if idle_peer_workers <= 0:
            return True
        spare_free_units = len(self.table.free_units())
        return (
            len(llm_queued_units) > idle_peer_workers
            or sum(llm_queued_units.values()) > spare_free_units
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
                f"Formal experiment candidate `#{exploration_id}` just entered the LLM measurement "
                "queue and needs your Experimenter seat. Finish any quick host/staging step right "
                f"now, leave `{self.workflow.runbook_path}` consistent, and end this maintenance "
                "turn immediately so candidate evaluation starts without delay."
            )
        else:
            notice = (
                f"Formal experiment candidate `#{exploration_id}` just entered the LLM measurement "
                "queue and needs your Experimenter seat. Wrap up your current diagnostic or "
                f"staging step immediately, release any temporary probe, update "
                f"`{self.workflow.runbook_path}`, and call `complete_environment_study` right away "
                "so candidate evaluation starts without delay."
            )
        await self._deliver_idle_preemption(agent, notice)

    async def _deliver_idle_preemption(self, agent: ExperimenterAgent, notice: str) -> None:
        steered = await agent.preempt_and_steer(notice, sender="workflow", queue_if_idle=False)
        if not steered:
            self._preempted_idle_agents.discard(agent)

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
        """Run one `STUDY_ENVIRONMENT` or maintenance turn (exclusive lock for study/oversight, lock-free concurrently)."""
        is_concurrent = idle_maintenance_mode is not None
        waiting_for_readers = False

        async def _dispatch_turn() -> tuple[bool, ExperimenterAgent]:
            resolved_prompt = prompt if isinstance(prompt, str) else prompt()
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

        try:
            if is_concurrent:
                if (
                    self.study_in_progress
                    or self.table.deterministic.fault_reason is not None
                    or self.table.deterministic.is_draining_for_shared_write
                    or self.table.has_claimable_queued_experiment(
                        worker_index=worker_index,
                        llm_only=True,
                        owner=agent.agent_name,
                    )
                ):
                    if idle_preempted_out is not None:
                        idle_preempted_out[0] = True
                    return None, agent
                self._idle_maintenance_turns[agent] = idle_maintenance_mode
                self._preempted_idle_agents.discard(agent)
                agent.concurrent_maintenance_epoch = self.table.deterministic.shared_write_epoch
                try:
                    return await _dispatch_turn()
                finally:
                    agent.concurrent_maintenance_epoch = None
                    was_preempted = agent in self._preempted_idle_agents
                    self._idle_maintenance_turns.pop(agent, None)
                    self._preempted_idle_agents.discard(agent)
                    if idle_preempted_out is not None and was_preempted:
                        idle_preempted_out[0] = True

            self.preempt_concurrent_maintenance(
                reason="An exclusive `shared/` study, fault repair, or oversight directive is starting.",
                exclude_agent_name=agent.agent_name,
            )
            if (
                self.table.deterministic.shared_rw_lock.active_readers > 0
                or self.table.deterministic.shared_rw_lock.has_writer_or_waiting
            ):
                await agent.set_state(AgentState.WAITING)
                waiting_for_readers = True
            async with self.table.deterministic.authorized_shared_edit_scope(
                owner_id=agent.agent_name,
            ):
                waiting_for_readers = False
                return await _dispatch_turn()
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
