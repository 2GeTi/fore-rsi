# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `ExperimentLeaseTable` and `EXPERIMENTER_STATE_GRAPH` pool driver.

Owns hardware unit inventory, active leases, four-tier objective evaluation queues, queue-wait
signals, and the `EXPERIMENTER_STATE_GRAPH` worker loop. Composes orthogonal single-owner
subsystems without shallow forwarding shims:
  - `self.deterministic` (`DeterministicEvalScheduler`): 0-token affinity-wave execution plane
  - `self.seats` (`ExperimenterSeatPool`): worker seat lifecycle, per-worker locks, and quota rotations
  - `self.reports` (`ExperimentReportIO`): report validation/commits, `#0` reference baselines, and
    `CompletedUnreportedRun` handoff archive
  - `.frontier_infra_audit`: pure read-only frontier diagnostic freshness and gap auditing
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any, Literal

from forersi.reporting import (
    BASELINE_ID,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.evaluation.metrics import format_declared_expected_vs_parents
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExecutionMode,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    map_superseded_parents,
    summarize_evaluation_turnaround_telemetry,
)
from forersi.workflow_runtimes.exploration_pool.operator_intent import operator_intent_file_path
from forersi.workflow_runtimes.exploration_pool.task_state import resolve_effective_time_budget
from forersi.workflow_runtimes.handoffs.register import append_working_register_reminder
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
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.state_graph import (
    ExpectedToolCalls,
    InboxMessage,
    is_direct_oversight_sender,
)

from .checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    EvaluationMode,
    InterruptedRunCheckpoint,
    is_canonical_evaluation_mode,
)
from .deterministic_scheduler import DeterministicEvalScheduler, is_deterministic_lease
from .experiment_report_io import ExperimentReportIO
from .experiment_timing import (
    calibrate_experiment_duration_estimate,
    close_queue_wait,
    open_queue_wait,
    pop_active_lease_and_advance_standby,
    resolve_tracked_lease_duration_targets,
    restore_checkpoint_leases_and_queue,
    settle_lease_standby_wait,
)
from .experimenter_agent import ExperimenterAgent
from .experimenter_seats import ExperimenterSeatPool
from .frontier_infra_audit import (
    ARTIFACTS_DIR_NAME,
    audit_frontier_infra_gaps,
    count_settled_evaluations,
    has_idle_proactive_infra_window,
    prepare_idle_infra_snapshot,
    resolve_proactive_infra_frontier_item,
    should_wake_proactive_infra_on_frontier,
)
from .lease_teardown import is_pid_alive, teardown_owner_experiment_leases
from .state_machine import (
    EXPERIMENTER_STATE_GRAPH,
    ActiveExperimentLease,
    ExperimenterStep,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task import TaskRevision

    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ExperimentLeaseTable",
]


def _has_oversight_inbox_message(messages: Sequence[InboxMessage]) -> bool:
    """Return `True` when any unread notice comes from an oversight, coordination, or system sender."""
    return any(is_direct_oversight_sender(str(entry.get("sender") or "")) for entry in messages)


class ExperimentLeaseTable:
    """Single natural owner of hardware units, active leases, evaluation queues, and `Experimenter` workers."""

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self.workflow = workflow
        self.resource_units: dict[str, str] = {"default": "Shared execution slot"}
        self.active_leases: dict[str, ActiveExperimentLease] = {}
        self.fifo_queue: deque[str] = deque()
        self.queued_modes: dict[str, EvaluationMode] = {}
        self.queued_since_epoch: dict[str, float] = {}
        self.queued_since_elapsed: dict[str, float] = {}
        self.node_queued_seconds: dict[str, float] = {}
        self.last_hardware_busy_epoch: float | None = None
        self.last_hardware_busy_elapsed: float | None = None
        self.deferred_until_queue_change: set[str] = set()
        self.item_events: dict[str, asyncio.Event] = {}
        self.queue_wake: asyncio.Event = asyncio.Event()
        self.runbook_ready: bool = False
        self.study_in_progress: bool = False
        self.reference_adoption_resolved: bool = False
        self.last_infra_frontier_id: str | None = None
        self.proactive_infra_ready: bool = False
        self.proactive_infra_turns_on_frontier: int = 0
        self.proactive_infra_settled_eval_count: int = 0
        self.deterministic: DeterministicEvalScheduler = DeterministicEvalScheduler(self)
        self.seats: ExperimenterSeatPool = ExperimenterSeatPool(self)
        self.reports: ExperimentReportIO = ExperimentReportIO(self)
        self._worker_tasks: dict[int, asyncio.Task[None]] = {}
        self._idle_maintenance_agent: ExperimenterAgent | None = None
        self._idle_maintenance_mode: (
            Literal["proactive_frontier_infra", "host_maintenance"] | None
        ) = None
        self._idle_maintenance_preempted: bool = False
        self._workers_in_run_step: set[int] = set()

    # ------------------------------------------------------------------
    # Primary worker state-machine loop
    # ------------------------------------------------------------------

    def desired_worker_count(self) -> int:
        """Return desired concurrent `Experimenter` workers given 0-token contract state and units.

        Once a healthy 0-token `DeterministicEvalContract` drives parallel unit waves directly,
        steady-state execution only needs 1 dormant `Experimenter` seat to maintain the ladder
        and repair faults; pure LLM interactive evaluation scales up to
        `min(authorized_experimenter_slots, len(resource_units))`.
        """
        max_exp = self.workflow.authorized_experimenter_slots()
        if max_exp <= 0:
            return 0
        if self.deterministic.contract is not None and self.deterministic.fault_reason is None:
            return 1
        return min(max_exp, max(1, len(self.resource_units)))

    async def run_experimenter_worker(
        self,
        worker_index: int,
        workspace_id: str,
    ) -> None:
        """Drive one `Experimenter` worker slot across `EXPERIMENTER_STATE_GRAPH`.

        Called by `TaskDefaultWorkflow.run_workflow` for each authorized `Experimenter` slot.
        Releases and requeues held hardware leases on `AgentKickedTurnError`, while preserving
        live background experiment leases across `AgentQuotaExhaustedError` failover and live
        backend switches so running measurements never lose in-flight progress.

        Worker step loop:
            STUDY_ENVIRONMENT (worker 0 writes shared/experiment_runbook.md)
                --> AWAIT_QUEUE (0-token condition wait until free unit + queued item or inbox notice)
                    +-- [active leases owned] --> CHECK_EXPERIMENTS (wait_for_due_leases -> settle/re-track)
                    +-- [inbox maintenance]   --> host_maintenance turn (atomic shared/ repair)
                    +-> [queued item + unit]  --> RUN_EXPERIMENT (direct #0 lease or concurrent #1+ menu)
        """
        state = (
            ExperimenterStep.STUDY_ENVIRONMENT
            if (worker_index == 0 and not self.runbook_ready)
            else ExperimenterStep.AWAIT_QUEUE
        )
        agent: ExperimenterAgent | None = None
        fault_guard = MemberTurnFaultGuard()

        while not self.workflow.should_stop_execution():
            wake_signal = self.queue_wake
            agent = self.seats.live_agent(worker_index, agent)
            if agent is not None and (
                agent.agent_runtime.closed or agent.state in (AgentState.RETIRED, AgentState.FAILED)
            ):
                self.seats.drop_live_worker_agent(worker_index, agent)
                agent = None
            desired_workers = self.desired_worker_count()
            my_leases = self.owned_lease_ids_for_worker(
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
                    and await self.seats.retire_worker_agent_if_over_quota(
                        worker_index,
                        agent,
                        preserve_seat=False,
                    )
                ):
                    agent = None
                await self.workflow.wait_for_first_signal(
                    wake_signal.wait(),
                    self.workflow.stop_requested.wait(),
                    self.workflow.task.wait_for_stop(),
                )
                continue

            if state == ExperimenterStep.STUDY_ENVIRONMENT:
                if self.workflow.runbook_path.is_file():
                    self.runbook_ready = True
                if self.runbook_ready or self.study_in_progress:
                    state = ExperimenterStep.AWAIT_QUEUE
                    continue
                if (
                    self.workflow.reference_sessions
                    and not self.reference_adoption_resolved
                    and not self.workflow.has_baseline_item()
                ):
                    await self.workflow.wait_for_first_signal(
                        wake_signal.wait(),
                        self.workflow.stop_requested.wait(),
                        self.workflow.task.wait_for_stop(),
                    )
                    continue
                self.study_in_progress = True
                try:
                    agent = await self.seats.ensure_worker_agent(worker_index, workspace_id, agent)
                    if not self.seats.is_live_worker_agent(worker_index, agent):
                        agent = None
                        continue
                    baseline_item = (
                        self.workflow.exploration_pool.get(BASELINE_ID)
                        if self.workflow.has_baseline_item()
                        else None
                    )
                    effective_time_budget = resolve_effective_time_budget(
                        self.workflow.session_directory
                    )
                    study_prompt = self.render_worker_prompt(
                        agent,
                        "experimenter/study_framework.j2",
                        {
                            "workspaces_directory": self.workflow.workspaces_directory,
                            "resource_units": dict(self.resource_units),
                            "refresh_existing": self.workflow.runbook_path.is_file(),
                            "time_budget_seconds": effective_time_budget,
                            "baseline_registered": baseline_item is not None,
                            "baseline_workspace_path": (
                                baseline_item.code_workspace_path
                                if baseline_item is not None
                                else None
                            ),
                            "baseline_experiment_spec": (
                                baseline_item.experiment_spec if baseline_item is not None else None
                            ),
                            "baseline_experiment_commands": (
                                list(baseline_item.experiment_commands)
                                if baseline_item is not None
                                else []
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
                            self.runbook_ready = True
                            state = ExperimenterStep.AWAIT_QUEUE
                        continue
                    if not submitted and not self.workflow.runbook_path.is_file():
                        assert agent is not None
                        raise AgentStepSubmissionError(
                            f"{agent.get_full_name()} did not complete `STUDY_ENVIRONMENT`.",
                            agent=agent,
                            step=str(ExperimenterStep.STUDY_ENVIRONMENT),
                        )
                    self.runbook_ready = self.workflow.runbook_path.is_file()
                    assert agent is not None
                    self.deterministic.ensure_wave_supervisor()
                    self.notify_queue()
                    self.workflow.explorers.wake_all()
                    EXPERIMENTER_STATE_GRAPH.validate_transition(
                        state, ExperimenterStep.AWAIT_QUEUE
                    )
                    state = ExperimenterStep.AWAIT_QUEUE
                    agent = await self.seats.rotate_worker_agent_if_needed(worker_index, agent)
                finally:
                    self.study_in_progress = False
                    self.notify_queue()
                continue

            if state == ExperimenterStep.AWAIT_QUEUE:
                if not self.runbook_ready and self.workflow.runbook_path.is_file():
                    self.runbook_ready = True
                if my_leases:
                    EXPERIMENTER_STATE_GRAPH.validate_transition(
                        state, ExperimenterStep.CHECK_EXPERIMENTS
                    )
                    state = ExperimenterStep.CHECK_EXPERIMENTS
                    continue
                if agent is not None and agent.needs_boundary_seat_account_switch():
                    await agent.apply_pending_seat_account_switch()
                infra_worker_idx = self._preferred_infra_worker_index(
                    desired_workers,
                    for_fault_repair=True,
                )
                if (
                    (worker_index > 0 and not self.runbook_ready)
                    or (
                        self.deterministic.fault_reason is not None
                        and worker_index != infra_worker_idx
                    )
                    or self.study_in_progress
                ):
                    await self.workflow.wait_for_first_signal(
                        wake_signal.wait(),
                        self.workflow.stop_requested.wait(),
                        self.workflow.task.wait_for_stop(),
                    )
                    continue
                while self.fifo_queue:
                    head = self.fifo_queue[0]
                    try:
                        if (
                            self.workflow.exploration_pool.get(head).status
                            == "queued_for_experiment"
                        ):
                            break
                    except FileNotFoundError:
                        pass
                    self.fifo_queue.popleft()

                self.deterministic.ensure_wave_supervisor()
                if (
                    self.deterministic.fault_reason
                    and worker_index == infra_worker_idx
                    and self.runbook_ready
                    and not self.study_in_progress
                ):
                    fault_note = self.deterministic.fault_reason
                    EXPERIMENTER_STATE_GRAPH.validate_transition(
                        state, ExperimenterStep.STUDY_ENVIRONMENT
                    )
                    self.study_in_progress = True
                    try:
                        agent = await self.seats.ensure_worker_agent(
                            worker_index, workspace_id, agent
                        )
                        if not self.seats.is_live_worker_agent(worker_index, agent):
                            agent = None
                            continue
                        repair_prompt = self.render_worker_prompt(
                            agent,
                            "experimenter/study_framework.j2",
                            {
                                "maintenance_mode": "deterministic_fault_repair",
                                "deterministic_fault_reason": fault_note,
                                "eval_contract": (
                                    self.deterministic.contract.model_dump(mode="json")
                                    if self.deterministic.contract is not None
                                    else None
                                ),
                                "free_units": self.free_units(),
                                "allocations": {
                                    eid: list(lease.units)
                                    for eid, lease in self.active_leases.items()
                                },
                                "queued_experiments": self.ordered_queued_ids(),
                            },
                        )
                        spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.STUDY_ENVIRONMENT)
                        submitted_repair, agent = await self._run_authorized_shared_turn(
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
                        if submitted_repair is None:
                            continue
                        if not submitted_repair:
                            assert agent is not None
                            raise AgentStepSubmissionError(
                                f"{agent.get_full_name()} did not complete `deterministic_fault_repair`.",
                                agent=agent,
                                step="deterministic_fault_repair",
                            )
                        if self.deterministic.fault_reason == fault_note:
                            if self.deterministic.contract is not None:
                                try:
                                    await self.deterministic.register_contract(
                                        self.deterministic.contract,
                                        owner_id=agent.agent_name if agent is not None else None,
                                    )
                                except ValueError as contract_err:
                                    self.deterministic.fault_reason = str(contract_err)
                                    self.workflow.save_checkpoint()
                            else:
                                self.deterministic.fault_reason = None
                                self.workflow.save_checkpoint()
                                self.workflow.ensure_worker_pool_capacity()
                        EXPERIMENTER_STATE_GRAPH.validate_transition(
                            ExperimenterStep.STUDY_ENVIRONMENT,
                            ExperimenterStep.AWAIT_QUEUE,
                        )
                        self.notify_queue()
                        assert agent is not None
                        agent = await self.seats.rotate_worker_agent_if_needed(worker_index, agent)
                    finally:
                        self.study_in_progress = False
                        self.notify_queue()
                    continue

                has_claimable = self.has_claimable_queued_experiment(
                    worker_index=worker_index,
                    llm_only=True,
                    owner=self.seats.resolve_worker_owner_name(worker_index, agent),
                )
                has_inbox = bool(agent is not None and agent.inbox)
                has_oversight_inbox = bool(
                    agent is not None and _has_oversight_inbox_message(agent.inbox)
                )
                if agent is not None and self.workflow.agent_scheduler.is_agent_over_quota(agent):
                    if (
                        worker_index < desired_workers
                        and self.workflow.agent_scheduler.has_healthy_quota((ExperimenterAgent,))
                    ):
                        try:
                            agent = await self.seats.ensure_worker_agent(
                                worker_index,
                                workspace_id,
                                agent,
                                park_idle=True,
                            )
                            has_inbox = bool(agent.inbox)
                            has_oversight_inbox = _has_oversight_inbox_message(agent.inbox)
                        except AgentQuotaExhaustedError as quota_err:
                            live_ag = self.seats.live_agent(worker_index)
                            agent = await self.seats.handle_experimenter_quota_failover(
                                worker_index,
                                live_ag,
                                quota_err,
                            )
                            has_inbox = False
                            has_oversight_inbox = False
                            continue
                    elif await self.seats.retire_worker_agent_if_over_quota(
                        worker_index, agent
                    ) or not self.seats.is_live_worker_agent(worker_index, agent):
                        agent = None
                        has_inbox = False
                        has_oversight_inbox = False
                if (
                    not has_claimable
                    and not has_inbox
                    and agent is None
                    and worker_index < desired_workers
                    and self.runbook_ready
                    and not self.workflow.has_pending_closeout_request()
                    and (
                        self.seats.worker_has_saved_inbox(worker_index, oversight_only=True)
                        or (
                            self.deterministic.can_enter_idle_shared_maintenance()
                            and self.seats.worker_has_saved_inbox(worker_index)
                        )
                    )
                ):
                    try:
                        agent = await self.seats.ensure_worker_agent(
                            worker_index,
                            workspace_id,
                            agent,
                        )
                        has_inbox = bool(agent.inbox)
                        has_oversight_inbox = _has_oversight_inbox_message(agent.inbox)
                    except AgentQuotaExhaustedError as quota_err:
                        live_ag = self.seats.live_agent(worker_index)
                        agent = await self.seats.handle_experimenter_quota_failover(
                            worker_index,
                            live_ag,
                            quota_err,
                        )
                        has_inbox = False
                        has_oversight_inbox = False
                        continue
                if not has_claimable and not has_inbox:
                    proactive_frontier = (
                        resolve_proactive_infra_frontier_item(self.workflow)
                        if (
                            worker_index == self._preferred_infra_worker_index(desired_workers)
                            and worker_index < desired_workers
                            and self.runbook_ready
                            and not self.study_in_progress
                            and self.deterministic.fault_reason is None
                            and not self.workflow.has_pending_closeout_request()
                            and bool(self.free_units())
                            and not self.has_claimable_queued_experiment()
                            and self.deterministic.can_enter_idle_shared_maintenance()
                        )
                        else None
                    )
                    if (
                        proactive_frontier is not None
                        and proactive_frontier.exploration_id is not None
                    ):
                        target_frontier_id = proactive_frontier.exploration_id
                        settled_eval_count = count_settled_evaluations(self.workflow)
                        should_rescan_same_frontier = (
                            self.proactive_infra_ready
                            and settled_eval_count > self.proactive_infra_settled_eval_count
                        )
                        if (
                            target_frontier_id != self.last_infra_frontier_id
                            or should_rescan_same_frontier
                        ):
                            prior_frontier_id = self.last_infra_frontier_id
                            needs_frontier_infra = await asyncio.to_thread(
                                should_wake_proactive_infra_on_frontier,
                                self,
                                proactive_frontier,
                                agent,
                                prior_frontier_id=prior_frontier_id,
                            )
                            self.last_infra_frontier_id = target_frontier_id
                            self.proactive_infra_ready = not needs_frontier_infra
                            if needs_frontier_infra or target_frontier_id != prior_frontier_id:
                                self.proactive_infra_turns_on_frontier = 0
                            self.proactive_infra_settled_eval_count = settled_eval_count
                            self.workflow.checkpoint.last_infra_frontier_id = target_frontier_id
                            self.workflow.checkpoint.proactive_infra_ready = (
                                self.proactive_infra_ready
                            )
                            self.workflow.checkpoint.proactive_infra_settled_eval_count = (
                                self.proactive_infra_settled_eval_count
                            )
                            if self.proactive_infra_ready:
                                self.workflow.save_checkpoint()
                    if (
                        proactive_frontier is not None
                        and proactive_frontier.exploration_id is not None
                        and not self.proactive_infra_ready
                        and not self.study_in_progress
                        and self.deterministic.fault_reason is None
                        and not self.has_claimable_queued_experiment()
                        and self.deterministic.can_enter_idle_shared_maintenance()
                    ):
                        target_frontier_id = proactive_frontier.exploration_id
                        EXPERIMENTER_STATE_GRAPH.validate_transition(
                            state, ExperimenterStep.STUDY_ENVIRONMENT
                        )
                        self.study_in_progress = True
                        try:
                            agent = await self.seats.ensure_worker_agent(
                                worker_index, workspace_id, agent
                            )
                            if (
                                not self.seats.is_live_worker_agent(worker_index, agent)
                                or self.has_claimable_queued_experiment()
                                or not self.deterministic.can_enter_idle_shared_maintenance()
                                or bool(agent.inbox)
                            ):
                                if not self.seats.is_live_worker_agent(worker_index, agent):
                                    agent = None
                                continue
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
                            infra_prompt = self.render_worker_prompt(
                                agent,
                                "experimenter/study_framework.j2",
                                {
                                    "maintenance_mode": "proactive_frontier_infra",
                                    "free_units": self.free_units(),
                                    "allocations": {
                                        eid: list(lease.units)
                                        for eid, lease in self.active_leases.items()
                                    },
                                    "frontier_exploration_id": target_frontier_id,
                                    "frontier_item": proactive_frontier,
                                    "frontier_workspace_path": proactive_frontier.code_workspace_path,
                                    "frontier_artifacts_directory": frontier_dir
                                    / ARTIFACTS_DIR_NAME,
                                    "comparison_catalog": self.workflow.comparison_catalog_summary(),
                                    "idle_efficiency_brief": idle_efficiency_brief,
                                    "objective_infra_gaps": infra_gaps,
                                    "proactive_infra_turn_index": (
                                        self.proactive_infra_turns_on_frontier + 1
                                    ),
                                },
                            )
                            spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.STUDY_ENVIRONMENT)
                            infra_preempted: list[bool] = [False]
                            submitted_infra, agent = await self._run_authorized_shared_turn(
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
                            if submitted_infra is None:
                                continue
                            if not submitted_infra and not infra_preempted[0]:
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
                                            and self.proactive_infra_turns_on_frontier
                                            >= max_gap_attempts
                                        )
                                    )
                                )
                            self.last_infra_frontier_id = target_frontier_id
                            self.proactive_infra_ready = infra_settled
                            self.proactive_infra_settled_eval_count = count_settled_evaluations(
                                self.workflow
                            )
                            self.workflow.checkpoint.last_infra_frontier_id = target_frontier_id
                            self.workflow.checkpoint.proactive_infra_ready = infra_settled
                            self.workflow.checkpoint.proactive_infra_settled_eval_count = (
                                self.proactive_infra_settled_eval_count
                            )
                            self.workflow.save_checkpoint()
                            EXPERIMENTER_STATE_GRAPH.validate_transition(
                                ExperimenterStep.STUDY_ENVIRONMENT,
                                ExperimenterStep.AWAIT_QUEUE,
                            )
                            agent = await self.seats.rotate_worker_agent_if_needed(
                                worker_index, agent
                            )
                        finally:
                            self.study_in_progress = False
                            self.notify_queue()
                        continue

                    await self.workflow.wait_for_first_signal(
                        wake_signal.wait(),
                        self.workflow.stop_requested.wait(),
                        self.workflow.task.wait_for_stop(),
                    )
                    continue

                if (
                    has_inbox
                    and not has_claimable
                    and agent is not None
                    and (
                        has_oversight_inbox
                        or (
                            not self.has_claimable_queued_experiment()
                            and self.deterministic.can_enter_idle_shared_maintenance()
                        )
                    )
                ):
                    if not self.seats.is_live_worker_agent(worker_index, agent):
                        agent = None
                        continue
                    bound_maint_agent = agent

                    def _render_maint_prompt(
                        target_agent: ExperimenterAgent = bound_maint_agent,
                    ) -> str:
                        return self.render_worker_prompt(
                            target_agent,
                            "experimenter/study_framework.j2",
                            {
                                "maintenance_mode": "inbox_request",
                                "allocations": {
                                    eid: list(lease.units)
                                    for eid, lease in self.active_leases.items()
                                },
                            },
                        )

                    try:
                        _, agent = await self._run_authorized_shared_turn(
                            worker_index=worker_index,
                            agent=agent,
                            prompt=_render_maint_prompt,
                            step_label="host_maintenance",
                            idle_maintenance_mode=(
                                None if has_oversight_inbox else "host_maintenance"
                            ),
                        )
                    finally:
                        self.notify_queue()
                    continue

                if not has_claimable:
                    await self.workflow.wait_for_first_signal(
                        wake_signal.wait(),
                        self.workflow.stop_requested.wait(),
                        self.workflow.task.wait_for_stop(),
                    )
                    continue

                EXPERIMENTER_STATE_GRAPH.validate_transition(state, ExperimenterStep.RUN_EXPERIMENT)
                state = ExperimenterStep.RUN_EXPERIMENT
                continue

            if worker_index >= desired_workers and (
                agent is None
                or self.workflow.agent_scheduler.is_agent_model_removed_or_exhausted(agent)
            ):
                if agent is not None:
                    retired = await self.seats.retire_worker_agent_if_over_quota(
                        worker_index,
                        agent,
                        preserve_seat=False,
                    )
                    if retired or not self.seats.is_live_worker_agent(worker_index, agent):
                        agent = None
                    if not retired:
                        self.workflow.save_checkpoint()
                        self.workflow.publish_agent_states()
                else:
                    for eid in my_leases:
                        lease = self.active_leases.get(eid)
                        if lease is not None:
                            lease.owner = ""
                    self.workflow.save_checkpoint()
                    self.workflow.publish_agent_states()
                self.notify_queue()
                state = ExperimenterStep.AWAIT_QUEUE
                continue

            try:
                agent = await self.seats.ensure_worker_agent(worker_index, workspace_id, agent)
            except AgentQuotaExhaustedError as quota_err:
                live_ag = self.seats.live_agent(worker_index)
                agent = await self.seats.handle_experimenter_quota_failover(
                    worker_index,
                    live_ag,
                    quota_err,
                )
                state = ExperimenterStep.AWAIT_QUEUE
                continue
            self.adopt_worker_leases(worker_index, agent, desired_workers=desired_workers)
            assert self.workflow.task.current_task is not None
            agent.claimed_in_turn.clear()
            agent.settled_in_turn.clear()
            agent.tracked_in_turn.clear()

            try:
                if state == ExperimenterStep.RUN_EXPERIMENT:
                    if self.deterministic.fault_reason is not None or self.study_in_progress:
                        EXPERIMENTER_STATE_GRAPH.validate_transition(
                            state, ExperimenterStep.AWAIT_QUEUE
                        )
                        state = ExperimenterStep.AWAIT_QUEUE
                        continue
                    direct_id: str | None = None
                    if (
                        self.fifo_queue
                        and self.fifo_queue[0] == BASELINE_ID
                        and self.free_units()
                        and not self.deterministic.covers_item(BASELINE_ID)
                    ):
                        with suppress(ValueError):
                            self.claim_units(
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
                        for qid in self.ordered_queued_ids(exclude_deferred=True)
                        if not self.deterministic.covers_item(qid)
                    ]
                    if direct_id is None and not menu_ids:
                        next_idle_step = (
                            ExperimenterStep.CHECK_EXPERIMENTS
                            if self.owned_lease_ids_for_worker(
                                worker_index,
                                agent,
                                desired_workers=desired_workers,
                            )
                            else ExperimenterStep.AWAIT_QUEUE
                        )
                        EXPERIMENTER_STATE_GRAPH.validate_transition(state, next_idle_step)
                        state = next_idle_step
                        continue

                    if direct_id is None:
                        claim_allowance, ready_peers, _ = self.recommended_batch_claim_limit(
                            owner=agent.agent_name,
                            target_ids=menu_ids,
                        )
                        if claim_allowance <= 0:
                            next_idle_step = (
                                ExperimenterStep.CHECK_EXPERIMENTS
                                if self.owned_lease_ids_for_worker(
                                    worker_index,
                                    agent,
                                    desired_workers=desired_workers,
                                )
                                else ExperimenterStep.AWAIT_QUEUE
                            )
                            EXPERIMENTER_STATE_GRAPH.validate_transition(state, next_idle_step)
                            state = next_idle_step
                            if ready_peers > 0:
                                self.notify_queue()
                            continue

                    self._workers_in_run_step.add(worker_index)
                    try:
                        pool_snapshot = self.workflow.exploration_pool.list()
                        common_ctx = self._common_measurement_prompt_context(
                            agent,
                            pool_items=pool_snapshot,
                            queued_experiments=menu_ids,
                        )
                        common_ctx["active_experiments"] = [
                            self.build_item_prompt_entry(eid, pool_items=pool_snapshot)
                            for eid, lease in self.active_leases.items()
                            if lease.owner == agent.agent_name and eid != direct_id
                        ]
                        if direct_id is not None:
                            run_prompt = self.render_worker_prompt(
                                agent,
                                "experimenter/run_experiment.j2",
                                {
                                    **common_ctx,
                                    "menu_mode": False,
                                    "assigned_entries": [
                                        self.build_item_prompt_entry(
                                            direct_id, pool_items=pool_snapshot
                                        )
                                    ],
                                },
                                exploration_id=direct_id,
                            )
                        else:
                            run_prompt = self.render_worker_prompt(
                                agent,
                                "experimenter/run_experiment.j2",
                                {
                                    **common_ctx,
                                    "menu_mode": True,
                                    "menu_entries": self._queued_menu_entries(
                                        menu_ids, pool_items=pool_snapshot
                                    ),
                                    "assigned_entries": [],
                                },
                            )

                        def _run_turn_all_claims_handled(
                            bound_agent: ExperimenterAgent = agent,
                        ) -> bool:
                            has_progress_or_drained = (
                                bool(bound_agent.claimed_in_turn)
                                or bool(bound_agent.tracked_in_turn)
                                or bool(bound_agent.settled_in_turn)
                                or not self.has_claimable_queued_experiment(
                                    llm_only=True,
                                    owner=bound_agent.agent_name,
                                )
                            )
                            return has_progress_or_drained and self._all_lease_ids_handled_in_turn(
                                bound_agent,
                                bound_agent.claimed_in_turn,
                            )

                        def _release_untracked_direct(
                            bound_direct_id: str | None = direct_id,
                            bound_agent: ExperimenterAgent = agent,
                        ) -> None:
                            if (
                                bound_direct_id is not None
                                and bound_direct_id in self.active_leases
                                and bound_direct_id not in bound_agent.tracked_in_turn
                            ):
                                self.release_item_lease(bound_direct_id, requeue=True)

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
                            agent = None
                            continue
                    finally:
                        self._workers_in_run_step.discard(worker_index)
                        if (
                            self.count_claimable_queued_experiments(llm_only=True)
                            > len(self._workers_in_run_step)
                            or has_idle_proactive_infra_window(self)
                        ):
                            self.notify_queue()
                else:
                    owned_ids = self.owned_lease_ids_for_worker(
                        worker_index,
                        agent,
                        desired_workers=desired_workers,
                    )
                    if not owned_ids:
                        state = ExperimenterStep.AWAIT_QUEUE
                        continue
                    await self.wait_for_due_leases(
                        owned_ids,
                        agent=agent,
                        worker_index=worker_index,
                    )
                    if self.workflow.should_stop_execution():
                        return
                    agent = await self.seats.ensure_worker_agent(
                        worker_index,
                        workspace_id,
                        self.seats.live_agent(worker_index, agent),
                    )
                    owned_ids = self.adopt_worker_leases(
                        worker_index,
                        agent,
                        desired_workers=desired_workers,
                    )
                    live_owned_ids = [eid for eid in owned_ids if eid in self.active_leases]
                    if not live_owned_ids:
                        state = ExperimenterStep.AWAIT_QUEUE
                        continue
                    now = time.monotonic()
                    due_ids = [eid for eid in live_owned_ids if self.is_lease_due(eid, now=now)]
                    if not due_ids:
                        if self.has_claimable_queued_experiment(
                            worker_index=worker_index,
                            llm_only=True,
                            owner=agent.agent_name,
                        ):
                            EXPERIMENTER_STATE_GRAPH.validate_transition(
                                state, ExperimenterStep.RUN_EXPERIMENT
                            )
                            state = ExperimenterStep.RUN_EXPERIMENT
                            continue
                        continue
                    pool_snapshot = self.workflow.exploration_pool.list()
                    queued_menu_ids = (
                        []
                        if (self.deterministic.fault_reason is not None or self.study_in_progress)
                        else [
                            qid
                            for qid in self.ordered_queued_ids(exclude_deferred=True)
                            if not self.deterministic.covers_item(qid)
                        ]
                    )
                    common_ctx = self._common_measurement_prompt_context(
                        agent,
                        pool_items=pool_snapshot,
                        queued_experiments=self.ordered_queued_ids(),
                    )
                    check_prompt = self.render_worker_prompt(
                        agent,
                        "experimenter/check_experiments.j2",
                        {
                            **common_ctx,
                            "due_runs": [
                                self.build_item_prompt_entry(eid, pool_items=pool_snapshot)
                                for eid in due_ids
                            ],
                            "other_active_runs": [
                                self.build_item_prompt_entry(eid, pool_items=pool_snapshot)
                                for eid in live_owned_ids
                                if eid not in due_ids
                            ],
                            "queued_entries": self._queued_menu_entries(
                                queued_menu_ids, pool_items=pool_snapshot
                            ),
                        },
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
                                bound_agent,
                                (*bound_due, *bound_agent.claimed_in_turn),
                            )
                        ),
                    ):
                        agent = None
                        continue

                self.reports.requeue_unreported_runs_for_owner(agent.agent_name)
                fault_guard.reset()
                still_owned = [
                    eid
                    for eid, lease in self.active_leases.items()
                    if lease.owner == agent.agent_name
                ]
                next_state = (
                    ExperimenterStep.CHECK_EXPERIMENTS
                    if still_owned
                    else ExperimenterStep.AWAIT_QUEUE
                )
                EXPERIMENTER_STATE_GRAPH.validate_transition(state, next_state)
                state = next_state
                if still_owned:
                    self.workflow.save_checkpoint()
                agent = await self.seats.rotate_worker_agent_if_needed(worker_index, agent)
            except AgentKickedTurnError:
                self.reports.requeue_unreported_runs_for_owner(agent.agent_name)
                await teardown_owner_experiment_leases(
                    self,
                    agent.agent_name,
                    reason=f"Experimenter {agent.agent_name} kicked and respawned",
                    requeue=True,
                )
                state = ExperimenterStep.AWAIT_QUEUE
            except (AgentTransientTurnError, AgentTurnError) as turn_err:
                is_transient = isinstance(turn_err, AgentTransientTurnError)
                self.reports.requeue_unreported_runs_for_owner(agent.agent_name)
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
                live_ag = self.seats.live_agent(worker_index)
                if agent is not None and (live_ag is agent or quota_err.agent is agent):
                    self._release_untracked_turn_claims(agent)
                    self.reports.requeue_unreported_runs_for_owner(agent.agent_name)
                agent = await self.seats.handle_experimenter_quota_failover(
                    worker_index,
                    live_ag,
                    quota_err,
                )
                state = ExperimenterStep.AWAIT_QUEUE
            except RuntimeError as rt_err:
                if is_closed_runtime_turn_race(
                    rt_err,
                    agent,
                    workflow_stopping=self.workflow.should_stop_execution(),
                ):
                    self._release_untracked_turn_claims(agent)
                    self.reports.requeue_unreported_runs_for_owner(agent.agent_name)
                    self.seats.drop_live_worker_agent(worker_index, agent)
                    agent = None
                    state = ExperimenterStep.AWAIT_QUEUE
                    continue
                raise

    # ------------------------------------------------------------------
    # Read-only unit, queue, checkpoint, and prompt queries
    # ------------------------------------------------------------------

    def owned_lease_ids_for_worker(
        self,
        worker_index: int,
        agent: ExperimenterAgent | None,
        *,
        desired_workers: int,
    ) -> list[str]:
        """Return active or interrupted lease IDs belonging to `worker_index` (even before `agent` spawns).

        Matches `agent.agent_name` or `self.seats.saved_agent_name_for(worker_index)` so
        `forersi resume` wakes directly into `CHECK_EXPERIMENTS` without waiting on `Coordinator`,
        while letting `worker_index == 0` adopt unowned or scaled-down orphaned leases. Skips
        deterministic leases and leases still guarded by `deterministic.is_pending_resume_cleanup`.
        """
        slot_owner = (
            agent.agent_name
            if agent is not None
            else self.seats.saved_agent_name_for(worker_index)
        )
        known_slot_owners: set[str] = set(self.seats.saved_agent_names[: max(1, desired_workers)])
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        if group is not None:
            for member in group.members_of_role(ExperimenterAgent):
                if member.state not in (AgentState.RETIRED, AgentState.FAILED):
                    known_slot_owners.add(member.agent_name)

        matched: list[str] = []
        for eid, lease in self.active_leases.items():
            if (not lease.interrupted and is_deterministic_lease(lease)) or (
                self.deterministic.is_pending_resume_cleanup(eid)
            ):
                continue
            is_direct_owner = bool(slot_owner and lease.owner == slot_owner)
            is_adopted_orphan = worker_index == 0 and (
                not lease.owner or lease.owner not in known_slot_owners
            )
            if is_direct_owner or is_adopted_orphan:
                matched.append(eid)
        return matched

    def has_pending_oversight_inbox(self) -> bool:
        """Return `True` when any eligible `Experimenter` worker has unread oversight/system mail.

        Purpose: let 0-token wave dispatch, standby promotion, and inline fast-screen gently drain
            active waves as soon as `Coordinator`, `Watchdog`, or `Supervisor` posts a maintenance
            directive, including across the Stage-2 startup window after `pop_saved_inbox` moves
            mail onto a starting member in `workgroup.agents` before `_live_worker_agents` binds.
        Caller: `DeterministicEvalScheduler.is_draining_for_shared_write`.
        Output and side effects: pure read-only `bool`; zero state mutation.
        Failure invariants: returns `False` when no Experimenter slots are authorized, runbook is
            unready, Stage-2 startup fails and rolls back `workgroup.agents`, or a dormant seat
            has closeout pending or no healthy quota to spawn.
        """
        if not (self.runbook_ready or self.workflow.runbook_path.is_file()):
            return False
        desired_workers = self.desired_worker_count()
        if desired_workers <= 0:
            return False
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        for worker_idx in range(desired_workers):
            live = self.seats.live_agent(worker_idx)
            if (
                live is not None
                and not live.agent_runtime.closed
                and live.state not in (AgentState.RETIRED, AgentState.FAILED)
            ):
                if _has_oversight_inbox_message(live.inbox):
                    return True
                continue
            if group is not None:
                expected_name = self.seats.expected_worker_seat_name(worker_idx)
                starting = group.agents.get(expected_name)
                if (
                    starting is not None
                    and not starting.agent_runtime.closed
                    and starting.state
                    not in (AgentState.RETIRED, AgentState.FAILED, AgentState.QUOTA_EXHAUSTED)
                    and _has_oversight_inbox_message(starting.inbox)
                ):
                    return True
            if (
                self.seats.worker_has_saved_inbox(worker_idx, oversight_only=True)
                and not self.workflow.has_pending_closeout_request()
                and self.workflow.agent_scheduler.has_healthy_quota((ExperimenterAgent,))
            ):
                return True
        return False

    def free_units(self) -> list[str]:
        """Return currently unleased unit IDs in deterministic configuration order."""
        leased = {u for lease in self.active_leases.values() for u in lease.units}
        return [u for u in self.resource_units if u not in leased]

    def is_lease_due(self, exploration_id: str, *, now: float | None = None) -> bool:
        """Return `True` when `exploration_id`'s tracked PID exited or its check timer elapsed."""
        lease = self.active_leases.get(exploration_id)
        if lease is None:
            return False
        if lease.pid is not None and not is_pid_alive(lease.pid):
            return True
        current = time.monotonic() if now is None else now
        return lease.due_at_monotonic <= current

    def count_claimable_queued_experiments(self, *, llm_only: bool = False) -> int:
        """Compute the maximum number of queued candidates disjoint workers can claim concurrently.

        Purpose:
            Solve maximum-cardinality 1D unit packing over `self.free_units()` by greedily
            accumulating sorted ascending candidate unit demands (`needed <= remaining_free`),
            capping parallel `Experimenter` wakeups to true disjoint hardware capacity.
        Callers:
            `has_claimable_queued_experiment` and `run_experimenter_worker` (`RUN_EXPERIMENT` exit).
        Outputs & side effects:
            Pure read-only `int >= 0`; zero mutations.
        Failure & rollback invariants:
            Skips missing or non-queued pool items via `_queued_unit_requirements()`; returns `0`
            whenever `free_units()` is empty or cannot fit the smallest queued candidate.
        """
        remaining_free = len(self.free_units())
        if remaining_free <= 0:
            return 0
        claimable = 0
        for needed in sorted(self._queued_unit_requirements(llm_only=llm_only).values()):
            if needed > remaining_free:
                break
            remaining_free -= needed
            claimable += 1
        return claimable

    def has_claimable_queued_experiment(
        self,
        *,
        worker_index: int | None = None,
        llm_only: bool = False,
        owner: str | None = None,
    ) -> bool:
        """Return `True` when this worker is eligible to claim queued work without blocking idle peers.

        Unifies wakeup gating with `recommended_batch_claim_limit` so a busy seat whose fair
        claim allowance is `0` (or whose free units belong to unleased idle peer groups) never
        wakes into `RUN_EXPERIMENT`, never occupies `_workers_in_run_step`, and never triggers
        a `deferred_for_idle_peers` livelock.
        """
        claimable = self.count_claimable_queued_experiments(llm_only=llm_only)
        if claimable <= 0:
            return False
        effective_owner = (owner or "").strip() or self.seats.resolve_worker_owner_name(
            worker_index
        )
        if llm_only and effective_owner:
            allowance, ready_peers, _ = self.recommended_batch_claim_limit(owner=effective_owner)
            if allowance <= 0:
                return False
            owner_has_active_lease = any(
                lease.owner == effective_owner and not lease.interrupted
                for lease in self.active_leases.values()
            )
            if owner_has_active_lease and ready_peers > 0 and claimable <= ready_peers:
                return False
        if worker_index is None:
            return True
        other_runners = len(self._workers_in_run_step - {worker_index})
        return claimable > other_runners

    def recommended_batch_claim_limit(
        self,
        *,
        owner: str | None = None,
        first_item_units: int = 1,
        target_ids: Sequence[str] = (),
    ) -> tuple[int, int, int]:
        """Compute `(new_claim_allowance, ready_peer_groups, claimable_queue_len)` across parallel groups.

        When unleased peer `Experimenter` worker slots and spare free hardware units can run in
        parallel (`ready_peer_groups > 0`), caps automatic batch claims to the
        fair parallel share `min(5, ceil((owner_active + claimable_queue_len) / (1 + ready_peer_groups)))`
        so multi-unit hardware saturates concurrently before surplus candidates co-lease onto one group.
        """
        desired_workers = max(1, self.desired_worker_count())
        requirements = self._queued_unit_requirements(llm_only=True)
        claimable_q = len(requirements)
        # A peer may have claimed the leading target since the menu was rendered.
        # Reserve capacity for the first still-queued target in the caller's order.
        first_item_units = next(
            (requirements[eid] for eid in target_ids if eid in requirements), first_item_units
        )

        owner_clean = (owner or "").strip()
        active_owners = {
            lease.owner
            for lease in self.active_leases.values()
            if lease.owner and not lease.interrupted
        }
        owner_active_count = sum(
            1
            for lease in self.active_leases.values()
            if owner_clean and lease.owner == owner_clean and not lease.interrupted
        )
        other_leased_owners = len(active_owners - ({owner_clean} if owner_clean else set()))
        unleased_peer_slots = max(0, desired_workers - other_leased_owners - 1)

        free_u = len(self.free_units())
        min_peer_unit = min(requirements.values(), default=1)

        units_for_peers = (
            free_u if owner_active_count > 0 else max(0, free_u - max(1, int(first_item_units)))
        )
        ready_peer_groups = (
            min(unleased_peer_slots, units_for_peers // max(1, min_peer_unit))
            if unleased_peer_slots > 0
            else 0
        )
        if claimable_q == 0:
            return 0, ready_peer_groups, 0
        if ready_peer_groups <= 0:
            allowance = min(claimable_q, max(1, 5 - owner_active_count))
            return allowance, 0, claimable_q

        total_work = owner_active_count + claimable_q
        fair_total = min(5, max(1, math.ceil(total_work / (1 + ready_peer_groups))))
        allowance = max(0, min(claimable_q, fair_total - owner_active_count))
        return allowance, ready_peer_groups, claimable_q

    def snapshot_queue(self) -> list[tuple[str, EvaluationMode]]:
        """Keep FIFO order and requested workload, including runs awaiting their report."""
        return [
            (eid, self.queued_modes.get(eid, "full"))
            for eid in (*self.reports.unreported_run_ids(), *self.fifo_queue)
        ]

    def snapshot_interrupted_runs(self) -> dict[str, InterruptedRunCheckpoint]:
        """Serialize active hardware leases for `checkpoint.json` and `Work progress` TUI."""
        return {
            eid: InterruptedRunCheckpoint(
                owner=lease.owner or None,
                units=list(lease.units),
                unit_descriptions=dict(lease.unit_descriptions),
                pid=lease.pid,
                note=lease.note,
                cleanup_command=lease.cleanup_command,
                interrupted=lease.interrupted,
                last_cleanup_status=lease.last_cleanup_status,
                evaluation_mode=lease.evaluation_mode,
                execution_mode=lease.execution_mode,
                topology_key=lease.topology_key,
                is_inline_fast_screen=lease.is_inline_fast_screen,
                started_at_epoch=lease.started_at_epoch,
                started_at_elapsed=lease.started_at_elapsed,
                experiment_commands=list(lease.experiment_commands),
                estimated_seconds=lease.estimated_seconds,
                live_target_seconds=lease.live_target_seconds,
                shared_pipeline=lease.shared_pipeline,
                co_lease_standby=lease.co_lease_standby,
                promoted_standby_seconds=lease.promoted_standby_seconds,
            )
            for eid, lease in self.active_leases.items()
        }

    def queue_priority_tier(
        self,
        eid: str,
        item: ExplorationItem,
        *,
        evaluation_mode: EvaluationMode | None = None,
    ) -> int:
        """Return objective 4-tier queue priority (`0: #0`, `1: screen->full`, `2: screen`, `3: bare full`)."""
        if eid == BASELINE_ID:
            return 0
        mode = (
            evaluation_mode if evaluation_mode is not None else self.queued_modes.get(eid, "full")
        )
        is_canon = is_canonical_evaluation_mode(mode, self.deterministic.contract)
        if is_canon and self._has_prior_screen_evidence(item):
            return 1
        if not is_canon:
            return 2
        return 3

    def queue_priority_key(
        self,
        eid: str,
        item: ExplorationItem,
        *,
        evaluation_mode: EvaluationMode | None = None,
    ) -> tuple[int, int]:
        """Return objective `(tier, sub_tier)` sort key (`#0 -> screen-verified full -> non-canonical rungs by descending tier -> bare full`)."""
        tier = self.queue_priority_tier(eid, item, evaluation_mode=evaluation_mode)
        if tier == 2 and self.deterministic.contract is not None:
            mode = (
                evaluation_mode
                if evaluation_mode is not None
                else self.queued_modes.get(eid, "screen")
            )
            rung = self.deterministic.contract.resolve_rung(mode)
            if rung is not None:
                return (tier, -int(rung.tier))
        return (tier, 0)

    def ordered_queued_ids(self, *, exclude_deferred: bool = False) -> list[str]:
        """Return `queued_for_experiment` IDs ordered strictly by objective evaluation tier (`#0 -> screen-verified full -> non-canonical rungs by tier -> bare full`)."""
        eligible: list[tuple[str, ExplorationItem]] = []
        for eid in list(self.fifo_queue):
            if exclude_deferred and eid in self.deferred_until_queue_change:
                continue
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "queued_for_experiment":
                    eligible.append((eid, item))

        ordered = sorted(
            eligible,
            key=lambda pair: self.queue_priority_key(pair[0], pair[1]),
        )
        return [eid for eid, _ in ordered]

    def build_item_prompt_entry(
        self,
        eid: str,
        *,
        pool_items: Sequence[ExplorationItem] | None = None,
    ) -> dict[str, Any]:
        """Build template dictionary for one queued or leased experiment item."""
        item = self.workflow.exploration_pool.get(eid)
        item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
        lease = self.active_leases.get(eid)
        eval_mode = (
            lease.evaluation_mode if lease is not None else self.queued_modes.get(eid, "full")
        )
        prior_screen = self._has_prior_screen_evidence(item)
        tier_num = self.queue_priority_tier(eid, item, evaluation_mode=eval_mode)
        tier_labels = {
            0: "baseline",
            1: "screen_verified_full",
            2: "screen",
            3: "unscreened_full",
        }
        return {
            "exploration_id": eid,
            "name": item.name,
            "exploration_item": item,
            "item_directory": item_dir,
            "ancestor_ids": list(item.parent_exploration_ids),
            "code_workspace_path": item.code_workspace_path,
            "exploration_record_path": item_dir / item.exploration_record_path,
            "artifacts_directory": item_dir / ARTIFACTS_DIR_NAME,
            "report_path": item_dir / EXPERIMENT_REPORT_FILENAME,
            "report_markdown_path": item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME,
            "leased_units": list(lease.units) if lease is not None else [],
            "units": list(lease.units) if lease is not None else [],
            "resource_grant": ", ".join(lease.units) if lease is not None else "menu_claim",
            "evaluation_mode": eval_mode,
            "execution_mode": lease.execution_mode if lease is not None else item.execution_mode,
            "topology_key": (
                lease.topology_key
                if lease is not None and lease.topology_key
                else item.topology_key
            )
            or "default",
            "expected_duration_seconds": item.expected_duration_seconds,
            "has_prior_screen_evidence": prior_screen,
            "queue_priority_tier": tier_labels.get(tier_num, "unscreened_full"),
            "declared_expected_summary": self._summarize_declared_expected_metrics(
                item,
                evaluation_mode=eval_mode,
                pool_items=pool_items,
            ),
            "explorer_model": item.explorer_model,
            "mechanism_family": item.mechanism_family,
            "resumed_interrupted": bool(lease and lease.interrupted),
            "interrupted": bool(lease and lease.interrupted),
            "interrupted_note": lease.note if (lease and lease.interrupted) else "",
            "cleanup_command": lease.cleanup_command if lease else "",
            "last_cleanup_status": lease.last_cleanup_status if lease else "",
            "elapsed_seconds": lease.elapsed_seconds() if lease is not None else 0,
            "pid": lease.pid if lease else None,
            "pid_running": is_pid_alive(lease.pid) if lease else False,
            "note": lease.note if lease else "",
            "experiment_commands": list(lease.experiment_commands) if lease else [],
            "estimated_seconds": lease.estimated_seconds if lease else None,
        }

    def render_worker_prompt(
        self,
        agent: ExperimenterAgent,
        template: str,
        context: dict[str, Any],
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `common/user.j2` + `template` for `agent`."""
        register_reanchor_due = agent.reanchor_due
        compacted_now = agent.compaction_reanchor_due
        enriched = dict(context)
        enriched.setdefault("member_specialty", agent.specialty)
        enriched.setdefault("mounted_skills", agent.mounted_skills())
        for kb_key, kb_val in agent.seat_prompt_knowledge_context(
            self.workflow.knowledge_store
        ).items():
            enriched.setdefault(kb_key, kb_val)
        enriched.setdefault("compaction_reanchor_due", compacted_now)
        enriched.setdefault(
            "principle_reanchor_paths",
            [
                str(operator_intent_file_path(self.workflow.session_directory)),
                *(str(p) for p in resolve_principle_paths(("eval", "oversight", "code_style"))),
            ],
        )
        pool_items_now = self.workflow.exploration_pool.list()
        enriched.setdefault(
            "eval_turnaround_summary",
            summarize_evaluation_turnaround_telemetry(pool_items_now),
        )
        agent.dispatched_step_turns += 1
        user_hdr = self.workflow.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": agent.workgroup.workgroup_name,
                "viewer_member": agent.get_full_name(),
            },
            exploration_id=exploration_id,
        )
        body = self.workflow.render_role_prompt(
            template,
            enriched,
            exploration_id=exploration_id,
        )
        merged = merge_prompts([user_hdr, body])
        own_leases = [
            f"- Lease `#{lid}`: units={list(lease.units)}, mode=`{lease.evaluation_mode}`"
            f"{f', execution_mode=`{lease.execution_mode}`' if lease.execution_mode else ''}, "
            f"estimated={lease.estimated_seconds}s, "
            f"pid={lease.pid} ({'running' if is_pid_alive(lease.pid) else 'not running'})"
            for lid, lease in sorted(self.active_leases.items())
            if lease.owner == agent.agent_name or not lease.owner
        ]
        queued_now = self.ordered_queued_ids()
        queue_lines = [
            f"- Queued ({len(queued_now)}): "
            + (
                ", ".join(
                    f"`#{qid}` ({self.queued_modes.get(qid, 'full')})" for qid in queued_now[:8]
                )
                or "empty"
            ),
            f"- Free evaluation units ({len(self.free_units())}/{len(self.resource_units)}): "
            + (", ".join(f"`{uid}`" for uid in self.free_units()[:8]) or "none"),
            f"- Shared runbook: `{self.workflow.runbook_path}` ({'ready' if self.workflow.runbook_path.is_file() else 'pending'})",
        ]
        dyn_sections: list[tuple[str, Sequence[str]]] = [
            ("Evaluation Queue, Units & Active Leases", (*queue_lines, *own_leases)),
        ]
        return append_working_register_reminder(
            merged,
            self.workflow.session_directory,
            active_step=agent.active_step_name or template,
            active_member=agent.get_full_name(),
            compaction_events=agent.observed_compaction_events,
            compaction_reanchor_due=register_reanchor_due,
            dynamic_sections=dyn_sections,
            default_topics=("eval", "oversight", "code_style"),
            items=pool_items_now,
        )

    # ------------------------------------------------------------------
    # Hardware unit inventory, queue mutations, leases, & zero-token waits
    # ------------------------------------------------------------------

    def sync_units_from_revision(
        self,
        *,
        previous: TaskRevision | None = None,
        current: TaskRevision | None = None,
    ) -> None:
        """Sync `resource_units` from `TaskRevision`, keeping dynamic units unless edited explicitly."""
        rev = current or self.workflow.task.current_task
        if rev is None:
            return
        configured_now = self._configured_units_for_revision(rev)
        saved_dynamic = {
            str(k).strip(): str(v).strip()
            for k, v in self.workflow.checkpoint.experiment_resource_units.items()
            if str(k).strip()
        }
        explicitly_changed = False
        if previous is not None:
            explicitly_changed = self._configured_units_for_revision(previous) != configured_now
        elif (
            saved_dynamic
            and self.workflow.checkpoint.experiment_resource_units_revision > 0
            and rev.revision_number != self.workflow.checkpoint.experiment_resource_units_revision
        ):
            recorded_rev = next(
                (
                    r
                    for r in self.workflow.task.task_revisions
                    if r.revision_number
                    == self.workflow.checkpoint.experiment_resource_units_revision
                ),
                None,
            )
            if recorded_rev is not None:
                explicitly_changed = (
                    self._configured_units_for_revision(recorded_rev) != configured_now
                )

        # Only the current inventory grants capacity. Active leases independently
        # reserve their IDs in free_units(), even if a unit is registered again.
        self.resource_units = configured_now
        if explicitly_changed:
            self.workflow.checkpoint.experiment_resource_units = {}
            self.workflow.checkpoint.experiment_resource_units_revision = 0
        elif saved_dynamic:
            self.resource_units = saved_dynamic
            self.workflow.checkpoint.experiment_resource_units = dict(saved_dynamic)
            self.workflow.checkpoint.experiment_resource_units_revision = rev.revision_number

    @staticmethod
    def normalize_resource_units(units: Mapping[str, str]) -> dict[str, str]:
        """Validate and trim a non-empty `{unit_id: description}` capacity mapping."""
        if not units:
            raise ValueError("`resource_units` must contain at least one unit ID and description.")
        cleaned: dict[str, str] = {}
        for raw_id, raw_desc in units.items():
            unit_id = str(raw_id).strip()
            description = str(raw_desc).strip()
            if not unit_id or not description:
                raise ValueError(
                    "`resource_units` keys and descriptions must all be non-empty strings."
                )
            if unit_id in cleaned:
                raise ValueError(
                    f"`resource_units` contains duplicate unit ID {unit_id!r} after trimming whitespace."
                )
            cleaned[unit_id] = description
        return cleaned

    def update_resource_units(self, units: Mapping[str, str]) -> None:
        """Persist dynamically registered `resource_units`, grow authorized workers, and wake pools."""
        cleaned = self.normalize_resource_units(units)
        self.resource_units = cleaned
        rev = self.workflow.task.current_task
        self.workflow.checkpoint.experiment_resource_units = dict(cleaned)
        self.workflow.checkpoint.experiment_resource_units_revision = (
            rev.revision_number if rev is not None else 1
        )
        self.deferred_until_queue_change.clear()
        self.workflow.ensure_worker_pool_capacity()
        self.notify_queue()
        self.workflow.explorers.wake_all()
        self.workflow.save_checkpoint()

    def ensure_worker_capacity(self, max_workers: int) -> None:
        """Spawn any missing `run_experimenter_worker` coroutines up to `max_workers` when running."""
        workspace_id = self.workflow.active_pool_workspace_id
        if workspace_id is None or self.workflow.should_stop_execution():
            return
        self.deterministic.ensure_wave_supervisor()
        for worker_idx in range(max(0, int(max_workers))):
            existing = self._worker_tasks.get(worker_idx)
            if existing is None or existing.done():
                self._worker_tasks[worker_idx] = self.workflow.spawn_pool_worker_task(
                    self.run_experimenter_worker(worker_idx, workspace_id)
                )

    def clear_worker_tasks(self) -> tuple[asyncio.Task[None], ...]:
        """Clear tracked `run_experimenter_worker` and deterministic wave handles on teardown."""
        stopped = self.deterministic.stop_wave_tasks()
        self._worker_tasks.clear()
        self.seats.clear_live_state()
        self._workers_in_run_step.clear()
        return stopped

    def mark_proactive_infra_dirty(self) -> None:
        """Re-allow idle `proactive_frontier_infra` iteration after new messages, steers, or revisions."""
        if self.proactive_infra_ready or self.workflow.checkpoint.proactive_infra_ready:
            self.proactive_infra_ready = False
            self.workflow.checkpoint.proactive_infra_ready = False
        self.proactive_infra_turns_on_frontier = 0
        self.notify_queue()

    def restore_from_checkpoint(self) -> None:
        """Reconstruct `fifo_queue`, `active_leases`, deterministic scheduler, seats, and `runbook_ready`."""
        self.runbook_ready = self.workflow.runbook_path.is_file()
        self.reference_adoption_resolved = self.workflow.has_baseline_item()
        self.last_infra_frontier_id = self.workflow.checkpoint.last_infra_frontier_id
        self.proactive_infra_ready = bool(
            self.last_infra_frontier_id and self.workflow.checkpoint.proactive_infra_ready
        )
        self.proactive_infra_settled_eval_count = int(
            self.workflow.checkpoint.proactive_infra_settled_eval_count or 0
        )
        self.seats.restore_saved_agent_names(self.workflow.checkpoint.experimenter_pool_agents)
        self.sync_units_from_revision()
        restore_checkpoint_leases_and_queue(self)
        self.deterministic.restore_from_checkpoint(self.workflow.checkpoint.deterministic_scheduler)
        if (
            self.workflow.task.current_task is not None
            and not self.workflow.subworkflow_reparse_task
        ):
            desired_workers = self.desired_worker_count()
            if self.seats.trim_unspawned_over_quota_saved_names(desired_workers):
                self.workflow.checkpoint.experimenter_pool_agents = list(
                    self.seats.saved_agent_names
                )

    def notify_queue(self) -> None:
        """Wake sleeping `Experimenter` workers immediately when queue, unit, or inbox state changes."""
        prior = self.queue_wake
        self.queue_wake = asyncio.Event()
        prior.set()

    def enqueue_experiment(
        self,
        exploration_id: str,
        *,
        evaluation_mode: EvaluationMode = "full",
    ) -> None:
        """Add `exploration_id` to the measurement queue (`#0` and ladder screen probes prioritized)."""
        eid = exploration_id.strip()
        self.deferred_until_queue_change.discard(eid)
        self.queued_modes[eid] = evaluation_mode
        open_queue_wait(self, eid)
        event = self.item_events.setdefault(eid, asyncio.Event())
        event.clear()
        if eid not in self.fifo_queue and eid not in self.active_leases:
            if eid == BASELINE_ID:
                self.fifo_queue.appendleft(eid)
            else:
                self.fifo_queue.append(eid)
            self.deterministic.on_enqueued(eid)
        self.deterministic.ensure_wave_supervisor()
        self.workflow.publish_agent_states()
        self.notify_queue()
        maint_agent = self._idle_maintenance_agent
        maint_mode = self._idle_maintenance_mode
        if (
            maint_agent is not None
            and maint_mode is not None
            and not self._idle_maintenance_preempted
            and not self.workflow.should_stop_execution()
            and self._should_preempt_idle_maintenance(maint_agent)
        ):
            self._idle_maintenance_preempted = True
            with suppress(RuntimeError):
                asyncio.get_running_loop()
                self.workflow.subflow_tasks.create_task(
                    self._preempt_idle_maintenance_for_queued_candidate(
                        maint_agent,
                        eid,
                        mode=maint_mode,
                    )
                )

    async def wait_until_measured(self, exploration_id: str) -> None:
        """Sleep at 0 LLM tokens until `exploration_id` leaves `queued_for_experiment`/`experimenting`."""
        eid = exploration_id.strip()
        while not self.workflow.should_stop_execution():
            item = self.workflow.exploration_pool.get(eid)
            if item.status not in ("queued_for_experiment", "experimenting"):
                return
            event = self.item_events.setdefault(eid, asyncio.Event())
            await self.workflow.wait_for_first_signal(
                event.wait(),
                self.workflow.stop_requested.wait(),
                self.workflow.task.wait_for_stop(),
            )
            event.clear()

    async def wait_for_due_leases(
        self,
        owned_ids: list[str],
        *,
        agent: ExperimenterAgent | None = None,
        worker_index: int | None = None,
    ) -> None:
        """Sleep at 0 LLM tokens until a tracked lease is due/exited, quota retires `agent`, or free units can run queued items.

        Uses `llm_only=True` when polling `has_claimable_queued_experiment` so deterministic-covered
        queue entries never spin `CHECK_EXPERIMENTS` in a zero-sleep busy loop.
        """
        while not self.workflow.should_stop_execution():
            wake_signal = self.queue_wake
            now = time.monotonic()
            live_leases = [
                self.active_leases[eid] for eid in owned_ids if eid in self.active_leases
            ]
            if not live_leases:
                return
            if any(self.is_lease_due(lease.item_id, now=now) for lease in live_leases):
                return
            if agent is not None and (
                agent.state in (AgentState.RETIRED, AgentState.FAILED)
                or self.workflow.agent_scheduler.is_agent_over_quota(agent)
            ):
                return
            if self.has_claimable_queued_experiment(
                worker_index=worker_index,
                llm_only=True,
                owner=self.seats.resolve_worker_owner_name(worker_index, agent),
            ):
                return

            earliest_due = min(
                (
                    lease.due_at_monotonic
                    if lease.due_at_monotonic > 0.0
                    else (now + max(1.0, lease.check_after_seconds))
                )
                for lease in live_leases
            )
            remaining = earliest_due - now
            if remaining <= 0:
                return
            sleep_window = min(0.5, remaining)
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self.workflow.wait_for_first_signal(
                        wake_signal.wait(),
                        self.workflow.stop_requested.wait(),
                        self.workflow.task.wait_for_stop(),
                    ),
                    timeout=sleep_window,
                )

    def claim_units(
        self,
        exploration_id: str,
        *,
        owner: str,
        resource_ids: list[str] | None,
        note: str = "",
        experimenter_model: str | None = None,
        execution_mode: ExecutionMode | None = None,
        topology_key: str | None = None,
        is_inline_fast_screen: bool = False,
        recalibrate_estimate: bool = False,
        allow_mature_baseline_calibration: bool = False,
    ) -> ActiveExperimentLease:
        """Atomically lease free or same-owner co-leased hardware units onto `exploration_id` for `owner`."""
        eid = exploration_id.strip()
        requested: list[str] = []
        if resource_ids:
            requested = [str(u).strip() for u in resource_ids]
            if any(not u for u in requested) or len(set(requested)) != len(requested):
                raise ValueError("Explicit `resource_ids` must be non-empty and distinct.")

        available = self.free_units()
        other_owner_units = {
            u
            for other_eid, other_lease in self.active_leases.items()
            if other_eid != eid and other_lease.owner != owner
            for u in other_lease.units
        }
        dirty_interrupted_units = {
            u
            for other_eid, other_lease in self.active_leases.items()
            if other_eid != eid and other_lease.interrupted
            for u in other_lease.units
        }
        same_owner_units = [
            u
            for u in self.resource_units
            if u not in available
            and u not in other_owner_units
            and u not in dirty_interrupted_units
        ]
        if existing := self.active_leases.get(eid):
            if existing.owner != owner:
                raise ValueError(f"Item `#{eid}` is already leased by `{existing.owner}`.")
            prev_topo = existing.topology_key
            if topology_key is not None:
                existing.topology_key = topology_key.strip() or "default"
            topo_changed = topology_key is not None and existing.topology_key != prev_topo
            if is_inline_fast_screen:
                existing.is_inline_fast_screen = True
            if (
                (execution_mode is not None and existing.execution_mode != execution_mode)
                or topo_changed
                or recalibrate_estimate
            ):
                prev_exec = existing.execution_mode
                eff_exec = execution_mode if execution_mode is not None else existing.execution_mode
                if recalibrate_estimate:
                    existing.estimated_seconds = None
                existing.execution_mode = eff_exec
                item_now = self.workflow.exploration_pool.get(eid)
                recalibrated, live_target = resolve_tracked_lease_duration_targets(
                    self.workflow.exploration_pool.list(),
                    lease=existing,
                    explorer_expected_seconds=item_now.expected_duration_seconds,
                    target_conditions=[tm.condition for tm in item_now.target_metrics],
                    target_scopes=[tm.scope for tm in item_now.target_metrics],
                    topology_key=existing.topology_key,
                    required_units=item_now.required_units,
                    execution_mode=eff_exec,
                    previous_execution_mode=prev_exec,
                    previous_topology_key=prev_topo if topo_changed else None,
                )
                existing.estimated_seconds = recalibrated
                existing.live_target_seconds = live_target
                if item_now.status != "mature":
                    pool_exec_updates: dict[str, object] = {
                        "estimated_seconds": recalibrated,
                        "topology_key": existing.topology_key,
                    }
                    if eff_exec is not None:
                        pool_exec_updates["execution_mode"] = eff_exec
                    self.workflow.exploration_pool.update(eid, pool_exec_updates)
                self.workflow.publish_agent_states()
            if not requested or tuple(requested) == existing.units:
                return existing
            self._validate_requested_units(
                requested,
                owner=owner,
                available=available,
                same_owner_units=same_owner_units,
                other_owner_units=other_owner_units,
                dirty_interrupted_units=dirty_interrupted_units,
                allowed_existing=existing.units,
            )
            if extra_units := [u for u in requested if u not in existing.units]:
                existing.units = (*existing.units, *extra_units)
                for uid in extra_units:
                    existing.unit_descriptions[uid] = self.resource_units[uid]
                for other_eid, other_lease in self.active_leases.items():
                    if other_eid != eid and (set(other_lease.units) & set(existing.units)):
                        other_lease.shared_pipeline = True
                        existing.shared_pipeline = True
                self.workflow.publish_agent_states()
            return existing

        item = self.workflow.exploration_pool.get(eid)
        is_mature_base_cal = bool(
            allow_mature_baseline_calibration
            and eid == BASELINE_ID
            and item.status == "mature"
            and any(m.status == "valid" and m.value is not None for m in item.measurements)
        )
        if not is_mature_base_cal and item.status not in ("queued_for_experiment", "experimenting"):
            raise ValueError(f"Item `#{eid}` is `{item.status}`, not `queued_for_experiment`.")

        needed = max(1, min(int(item.required_units or 1), len(self.resource_units)))
        if requested:
            self._validate_requested_units(
                requested,
                owner=owner,
                available=available,
                same_owner_units=same_owner_units,
                other_owner_units=other_owner_units,
                dirty_interrupted_units=dirty_interrupted_units,
            )
            chosen_units = tuple(requested)
        else:
            if len(same_owner_units) >= needed:
                chosen_units = tuple(same_owner_units[:needed])
            elif not same_owner_units and len(available) >= needed:
                chosen_units = tuple(available[:needed])
            elif len(same_owner_units) + len(available) >= needed:
                combined = [
                    *same_owner_units,
                    *(u for u in available if u not in same_owner_units),
                ]
                chosen_units = tuple(combined[:needed])
            else:
                raise ValueError(
                    f"Need {needed} unit(s) for `#{eid}`, only {len(available)} free and "
                    f"{len(same_owner_units)} co-leasable on `{owner}`."
                )

        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        close_queue_wait(self, eid)
        self.deferred_until_queue_change.discard(eid)
        mode = self.queued_modes.get(eid, "full")
        eff_topo = (topology_key or item.topology_key or "default").strip() or "default"
        calibrated_estimate, _ = calibrate_experiment_duration_estimate(
            self.workflow.exploration_pool.list(),
            mode,
            execution_mode=execution_mode,
            explorer_expected_seconds=item.expected_duration_seconds,
            target_conditions=[tm.condition for tm in item.target_metrics],
            target_scopes=[tm.scope for tm in item.target_metrics],
            topology_key=eff_topo,
            required_units=item.required_units,
        )
        now_mono = time.monotonic()
        now_epoch = time.time()
        started_elapsed = round(self.workflow.sample_active_work_clock(), 3)
        self.last_hardware_busy_epoch = now_epoch
        self.last_hardware_busy_elapsed = started_elapsed
        is_co_leased = False
        for other_lease in self.active_leases.values():
            if set(other_lease.units) & set(chosen_units):
                other_lease.shared_pipeline = True
                is_co_leased = True
        lease = ActiveExperimentLease(
            item_id=eid,
            owner=owner,
            units=chosen_units,
            unit_descriptions={uid: self.resource_units[uid] for uid in chosen_units},
            evaluation_mode=mode,
            execution_mode=execution_mode,
            topology_key=eff_topo,
            is_inline_fast_screen=is_inline_fast_screen,
            note=note,
            due_at_monotonic=now_mono + 15.0,
            started_at_monotonic=now_mono,
            started_at_epoch=now_epoch,
            started_at_elapsed=started_elapsed,
            estimated_seconds=calibrated_estimate,
            shared_pipeline=is_co_leased,
            co_lease_standby=is_co_leased,
        )
        self.active_leases[eid] = lease
        if not is_mature_base_cal:
            claim_updates: dict[str, object] = {
                "status": "experimenting",
                "experimenter_name": owner,
                "experimenter_model": experimenter_model,
                "estimated_seconds": calibrated_estimate,
                "topology_key": eff_topo,
            }
            if execution_mode is not None:
                claim_updates["execution_mode"] = execution_mode
            self.workflow.exploration_pool.update(eid, claim_updates)
        self.workflow.publish_agent_states()
        if has_idle_proactive_infra_window(self) or any(
            ag.inbox for ag in self.seats.live_agents()
        ):
            self.notify_queue()
        return lease

    def release_item_lease(
        self,
        exploration_id: str,
        *,
        requeue: bool = False,
        deferred: bool = False,
    ) -> None:
        """Release any hardware units held by `exploration_id`."""
        eid = exploration_id.strip()
        released_lease = pop_active_lease_and_advance_standby(self, eid)
        if released_lease is not None:
            self.last_hardware_busy_epoch = time.time()
            self.last_hardware_busy_elapsed = round(self.workflow.sample_active_work_clock(), 3)
            self.deferred_until_queue_change.clear()
        if deferred:
            self.deferred_until_queue_change.add(eid)
        if requeue:
            requeued_normal = False
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status in ("queued_for_experiment", "experimenting"):
                    if item.status == "experimenting":
                        self.workflow.exploration_pool.update(
                            eid,
                            status="queued_for_experiment",
                            estimated_seconds=None,
                        )
                    open_queue_wait(self, eid)
                    if eid not in self.fifo_queue:
                        self.fifo_queue.append(eid)
                    self.deterministic.on_item_released(eid, requeued=True)
                    requeued_normal = True
            if not requeued_normal:
                self.queued_modes.pop(eid, None)
                self.deterministic.on_item_released(
                    eid,
                    requeued=False,
                    aborted_calibration_mode=(
                        released_lease.evaluation_mode if released_lease is not None else None
                    ),
                )
        else:
            self.deterministic.on_item_released(eid, requeued=False)
        self.workflow.publish_agent_states()
        self.notify_queue()

    def return_queued_item(
        self,
        exploration_id: str,
        *,
        reason: str,
        retire: bool = False,
    ) -> None:
        """Return a queued/active item back to `exploring` (or `retired`) and wake its Explorer."""
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
        if item.status not in ("queued_for_experiment", "experimenting"):
            raise ValueError(
                f"Item `#{eid}` is `{item.status}`, not awaiting measurement; verify host "
                "cleanup and call `release_interrupted_lease` to free any residual leased units."
            )
        if pop_active_lease_and_advance_standby(self, eid) is not None:
            self.last_hardware_busy_epoch = time.time()
            self.last_hardware_busy_elapsed = round(self.workflow.sample_active_work_clock(), 3)
        self.reports.restore_unreported_standby_wait(eid)
        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        self.queued_modes.pop(eid, None)
        self.deterministic.on_item_released(eid, requeued=False)
        close_queue_wait(self, eid)
        self.deferred_until_queue_change.clear()
        if retire:
            self.workflow.exploration_pool.update(
                eid,
                status="retired",
                branch_stop_reason=reason,
                estimated_seconds=None,
            )
        else:
            self.workflow.exploration_pool.update(
                eid,
                status="exploring",
                experiment_summary=f"Bounced before measurement: {reason}",
                estimated_seconds=None,
            )
        if ev := self.item_events.get(eid):
            ev.set()
        self.workflow.publish_agent_states()
        self.notify_queue()

    def adopt_worker_leases(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        desired_workers: int,
    ) -> list[str]:
        """Re-bind every lease matching `worker_index` onto `agent.agent_name` and return their IDs."""
        owned = self.owned_lease_ids_for_worker(
            worker_index,
            agent,
            desired_workers=desired_workers,
        )
        for adopted_eid in owned:
            if (adopted_lease := self.active_leases.get(adopted_eid)) is not None:
                adopted_lease.owner = agent.agent_name
        return owned

    def transfer_owned_leases(self, prior_owner: str, new_owner: str) -> None:
        """Hand off active leases and `contract_owner` from `prior_owner` to `new_owner` safely."""
        if not prior_owner or prior_owner == new_owner:
            return
        for lease in self.active_leases.values():
            if lease.owner == prior_owner:
                lease.owner = new_owner
        if self.deterministic.contract_owner == prior_owner:
            self.deterministic.contract_owner = new_owner or None

    def reorder_unit_group_leases(
        self,
        unit_group: tuple[str, ...],
        ordered_group_ids: Sequence[str],
    ) -> None:
        """Atomically reorder active/standby leases on `unit_group` after affinity replanning."""
        if not ordered_group_ids:
            return
        if len(ordered_group_ids) > 1:
            for gid in ordered_group_ids:
                if g_lease := self.active_leases.get(gid):
                    g_lease.shared_pipeline = True

        now_elapsed = round(self.workflow.sample_active_work_clock(), 3)
        now_epoch = time.time()
        now_mono = time.monotonic()
        lead_eid = ordered_group_ids[0]
        for gid in ordered_group_ids:
            g_lease = self.active_leases.get(gid)
            if g_lease is None or g_lease.units != unit_group:
                continue
            if gid == lead_eid:
                if g_lease.co_lease_standby:
                    settle_lease_standby_wait(
                        self,
                        g_lease,
                        now_elapsed=now_elapsed,
                        now_epoch=now_epoch,
                        now_monotonic=now_mono,
                    )
            elif not g_lease.co_lease_standby:
                g_lease.co_lease_standby = True
                g_lease.started_at_elapsed = now_elapsed
                g_lease.started_at_epoch = now_epoch
                g_lease.started_at_monotonic = now_mono

        group_id_set = set(ordered_group_ids)
        reordered_leases: dict[str, ActiveExperimentLease] = {}
        inserted = False
        for existing_eid, existing_lease in list(self.active_leases.items()):
            if existing_eid in group_id_set:
                if not inserted:
                    for gid in ordered_group_ids:
                        if (target_lease := self.active_leases.get(gid)) is not None:
                            reordered_leases[gid] = target_lease
                    inserted = True
            else:
                reordered_leases[existing_eid] = existing_lease
        if not inserted:
            for gid in ordered_group_ids:
                if (target_lease := self.active_leases.get(gid)) is not None:
                    reordered_leases[gid] = target_lease
        self.active_leases = reordered_leases

    # ------------------------------------------------------------------
    # Private queue, prompt, maintenance preemption, & turn-execution helpers
    # ------------------------------------------------------------------

    def _queued_unit_requirements(self, *, llm_only: bool = False) -> dict[str, int]:
        """Read each non-deferred queued item's unit demand once per scheduling decision."""
        if llm_only and (self.deterministic.fault_reason is not None or self.study_in_progress):
            return {}
        total_units = max(1, len(self.resource_units))
        requirements: dict[str, int] = {}
        for eid in dict.fromkeys(self.fifo_queue):
            if eid in self.deferred_until_queue_change:
                continue
            if llm_only and self.deterministic.covers_item(eid):
                continue
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "queued_for_experiment":
                    requirements[eid] = max(1, min(int(item.required_units or 1), total_units))
        return requirements

    def _summarize_declared_expected_metrics(
        self,
        item: ExplorationItem,
        *,
        evaluation_mode: EvaluationMode,
        pool_items: Sequence[ExplorationItem] | None = None,
    ) -> str:
        """Format a single objective pre-run `expected_value` summary line for queue triage."""
        if item.exploration_id == BASELINE_ID:
            return ""
        all_items = (
            list(pool_items) if pool_items is not None else self.workflow.exploration_pool.list()
        )
        items_by_id = {it.exploration_id: it for it in all_items if it.exploration_id is not None}
        base_idx, m_groups = group_measurements(all_items)
        baselines_by_key = {
            k: comparison_baseline(obs, base_idx)
            for k, obs in comparable_groups(all_items, m_groups).items()
        }
        known_ref = {
            m.condition.strip().lower()
            for it in all_items
            for m in it.measurements
            if m.status == "reference" and m.value is not None
        }
        known_valid = {
            m.condition.strip().lower()
            for it in all_items
            for m in it.measurements
            if m.status == "valid" and m.value is not None
        }
        return format_declared_expected_vs_parents(
            item,
            items_by_id,
            baselines_by_key,
            evaluation_mode=evaluation_mode,
            known_ref_conditions=known_ref,
            known_valid_conditions=known_valid,
            max_targets=4,
        )

    def _queued_menu_entries(
        self,
        queued_ids: Sequence[str],
        *,
        pool_items: Sequence[ExplorationItem] | None = None,
    ) -> list[dict[str, Any]]:
        """Build queued-candidate entries carrying `declared_expected_summary` and `superseded parent` lineage notes."""
        if not queued_ids:
            return []
        resolved_pool = (
            list(pool_items) if pool_items is not None else self.workflow.exploration_pool.list()
        )
        superseded = map_superseded_parents(resolved_pool)
        return [
            {
                **self.build_item_prompt_entry(eid, pool_items=resolved_pool),
                "superseded_parents": superseded.get(eid, ""),
            }
            for eid in queued_ids
        ]

    @staticmethod
    def _has_prior_screen_evidence(item: ExplorationItem) -> bool:
        """Return `True` when `item` already completed at least one non-failed prior evaluation stage."""
        return any(
            any(m.status != "failed" and m.value is not None for m in stage.measurements)
            for stage in item.prior_stage_evaluations
        )

    @staticmethod
    def _configured_units_for_revision(revision: TaskRevision | None) -> dict[str, str]:
        """Normalize `experiment_resources.units` declared on `revision`."""
        if revision is None:
            return {"default": "Shared execution slot"}
        configured = dict(revision.task_submission.constraints.resources.experiment_resources.units)
        cleaned = {str(k).strip(): str(v).strip() for k, v in configured.items() if str(k).strip()}
        return cleaned or {"default": "Shared execution slot"}

    def _should_preempt_idle_maintenance(self, maint_agent: ExperimenterAgent) -> bool:
        """Return `True` when holding `shared/` write scope or the worker slot blocks a queued candidate."""
        if (
            self.deterministic.contract is not None
            and self.deterministic.fault_reason is None
            and bool(self.free_units())
        ):
            return True
        desired_workers = self.desired_worker_count()
        leased_peer_owners = {
            lease.owner
            for lease in self.active_leases.values()
            if lease.owner and lease.owner != maint_agent.agent_name
        }
        idle_peer_workers = max(0, desired_workers - len(leased_peer_owners) - 1)
        if idle_peer_workers <= 0:
            return True

        non_deferred_units = self._queued_unit_requirements().values()
        if not non_deferred_units:
            return False
        spare_free_units = max(0, len(self.free_units()) - 1)
        return (
            len(non_deferred_units) > idle_peer_workers
            or sum(non_deferred_units) > spare_free_units
        )

    async def _preempt_idle_maintenance_for_queued_candidate(
        self,
        agent: ExperimenterAgent,
        exploration_id: str,
        *,
        mode: Literal["proactive_frontier_infra", "host_maintenance"],
    ) -> None:
        """Steer an in-flight idle maintenance turn to release `shared/` locks and evaluate `exploration_id`."""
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

    def _validate_requested_units(
        self,
        requested: Sequence[str],
        *,
        owner: str,
        available: Sequence[str],
        same_owner_units: Sequence[str],
        other_owner_units: set[str],
        dirty_interrupted_units: set[str],
        allowed_existing: Sequence[str] = (),
    ) -> None:
        unknown = [
            u for u in requested if u not in self.resource_units and u not in allowed_existing
        ]
        if unknown:
            raise ValueError(
                f"Unknown resource unit ID(s) {unknown} "
                f"(configured units: {list(self.resource_units)})."
            )
        check_units = [u for u in requested if u not in allowed_existing]
        if busy_other := [u for u in check_units if u in other_owner_units]:
            raise ValueError(
                f"Requested unit(s) {busy_other} are currently leased by another Experimenter "
                f"(free: {list(available)}, held by `{owner}`: {list(same_owner_units)})."
            )
        if dirty := [u for u in check_units if u in dirty_interrupted_units]:
            raise ValueError(
                f"Requested unit(s) {dirty} have an interrupted lease awaiting cleanup "
                "verification; call `release_interrupted_lease` first."
            )

    def _release_untracked_turn_claims(self, agent: ExperimenterAgent) -> None:
        """Re-queue any candidate claimed in the current turn that exited without a live `pid`."""
        for cid in tuple(agent.claimed_in_turn):
            if cid in agent.tracked_in_turn or cid in agent.settled_in_turn:
                continue
            lease = self.active_leases.get(cid)
            if lease is not None and lease.owner == agent.agent_name and lease.pid is None:
                self.release_item_lease(cid, requeue=True)

    def _is_worker_available_for_infra(
        self,
        worker_index: int,
        desired_workers: int,
    ) -> bool:
        """Return `True` when `worker_index` is in-bounds and not busy with an LLM lease."""
        if worker_index < 0 or worker_index >= desired_workers:
            return False
        if worker_index in self._workers_in_run_step:
            return False
        live = self.seats.live_agent(worker_index)
        return not self.owned_lease_ids_for_worker(
            worker_index,
            live,
            desired_workers=desired_workers,
        )

    def _worker_has_non_interrupted_active_lease(
        self,
        worker_index: int,
        desired_workers: int,
    ) -> bool:
        """Return `True` when `worker_index` holds an active non-interrupted LLM hardware lease."""
        if worker_index in self._workers_in_run_step:
            return True
        live = self.seats.live_agent(worker_index)
        owned_ids = self.owned_lease_ids_for_worker(
            worker_index,
            live,
            desired_workers=desired_workers,
        )
        return any(
            (lease := self.active_leases.get(eid)) is not None and not lease.interrupted
            for eid in owned_ids
        )

    def _preferred_infra_worker_index(
        self,
        desired_workers: int,
        *,
        for_fault_repair: bool = False,
    ) -> int:
        """Select the single authoritative worker slot for `deterministic_fault_repair` and `proactive_frontier_infra`.

        Priority:
            1. The seat that authored and registered `deterministic.contract` (`contract_owner`),
               preserving its warm context whenever it is available (for fault repair, also pinned
               when it only holds an interrupted lease awaiting cleanup rather than a live run).
            2. An already-live or saved warm available `Experimenter` seat (handling pre-fix
               checkpoints such as `["", "experimenter-2"]` where `contract_owner` was absent, or
               when `contract_owner` is occupied with a long-running non-interrupted LLM lease).
            3. The lowest available worker slot, falling back to `owner_idx` or `0`.
        """
        if desired_workers <= 1:
            return 0
        owner_idx: int | None = None
        if owner_name := self.deterministic.contract_owner:
            owner_idx = self.seats.find_worker_index_for_agent(owner_name, desired_workers)
            if owner_idx is not None:
                owner_eligible = (
                    not self._worker_has_non_interrupted_active_lease(owner_idx, desired_workers)
                    if for_fault_repair
                    else self._is_worker_available_for_infra(owner_idx, desired_workers)
                )
                if owner_eligible:
                    return owner_idx
        for idx in range(desired_workers):
            live = self.seats.live_agent(idx)
            if (
                live is not None
                and not live.agent_runtime.closed
                and live.state not in (AgentState.RETIRED, AgentState.FAILED)
                and self._is_worker_available_for_infra(idx, desired_workers)
            ):
                return idx
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        saved_names = self.seats.saved_agent_names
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

    def _all_lease_ids_handled_in_turn(
        self,
        agent: ExperimenterAgent,
        target_ids: Sequence[str] | set[str],
    ) -> bool:
        return all(
            cid not in self.active_leases
            or cid in agent.tracked_in_turn
            or cid in agent.settled_in_turn
            for cid in target_ids
        )

    def _common_measurement_prompt_context(
        self,
        agent: ExperimenterAgent,
        *,
        pool_items: Sequence[ExplorationItem],
        queued_experiments: Sequence[str],
    ) -> dict[str, Any]:
        rec_batch, ready_peers, _ = self.recommended_batch_claim_limit(owner=agent.agent_name)
        return {
            "free_units": self.free_units(),
            "allocations": {
                eid: {"owner": lease.owner, "units": list(lease.units)}
                for eid, lease in self.active_leases.items()
            },
            "peer_active_experiments": [
                self.build_item_prompt_entry(eid, pool_items=pool_items)
                for eid, lease in self.active_leases.items()
                if lease.owner and lease.owner != agent.agent_name
            ],
            "queued_experiments": list(queued_experiments),
            "recommended_batch_limit": rec_batch,
            "ready_peer_experimenter_groups": ready_peers,
            "comparison_catalog": self.workflow.comparison_catalog_summary(),
            "tool": "submit_experiment_report",
            "track_tool": "track_experiment",
            "claim_tool": "claim_experiment",
            "return_tool": "return_queued_experiment",
            "release_tool": "release_interrupted_lease",
        }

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
        if not self.seats.is_live_worker_agent(worker_index, agent):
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
            self.reports.requeue_unreported_runs_for_owner(agent.agent_name)
            if (
                not self.deterministic.is_draining_for_shared_write
                and self.deterministic.has_pending_work()
            ):
                self.notify_queue()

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
        idle_maintenance_mode: Literal["proactive_frontier_infra", "host_maintenance"] | None = None,
        idle_preempted_out: list[bool] | None = None,
    ) -> tuple[bool | None, ExperimenterAgent | None]:
        """Run one `STUDY_ENVIRONMENT` or maintenance turn under `authorized_shared_edit_scope`.

        Mandatory and oversight turns (`STUDY_ENVIRONMENT`, `deterministic_fault_repair`, and
        `Coordinator`/`Watchdog`/`Supervisor` `host_maintenance`, all with `idle_maintenance_mode=None`)
        wait on the writer-preferring `shared/` lock so active read-locked waves finish naturally
        while new waves pause until the repair lands without starvation. Opportunistic idle
        maintenance (`proactive_frontier_infra` and routine peer `host_maintenance`) uses a
        non-blocking try-lock (`wait=False`) and re-checks pending queue work before invoking the
        LLM so long-running read-locked evaluations and free slots are never head-of-line blocked.
        """
        is_idle_maintenance = idle_maintenance_mode is not None
        waiting_for_readers = False
        try:
            if is_idle_maintenance and (
                self.has_claimable_queued_experiment()
                or not self.deterministic.can_enter_idle_shared_maintenance()
            ):
                if idle_preempted_out is not None:
                    idle_preempted_out[0] = True
                return None, agent
            if not is_idle_maintenance and self.deterministic.shared_rw_lock.active_readers > 0:
                await agent.set_state(AgentState.WAITING)
                waiting_for_readers = True
            async with self.deterministic.authorized_shared_edit_scope(
                owner_id=agent.agent_name,
                wait=not is_idle_maintenance,
            ) as lock_acquired:
                waiting_for_readers = False
                if not lock_acquired:
                    if idle_preempted_out is not None:
                        idle_preempted_out[0] = True
                    return None, agent
                if is_idle_maintenance:
                    if (
                        self.has_claimable_queued_experiment()
                        or self.deterministic.has_pending_work()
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
                    if is_idle_maintenance and self._idle_maintenance_agent is agent:
                        if idle_preempted_out is not None and self._idle_maintenance_preempted:
                            idle_preempted_out[0] = True
                        self._idle_maintenance_agent = None
                        self._idle_maintenance_mode = None
                        self._idle_maintenance_preempted = False
        except (AgentKickedTurnError, AgentTransientTurnError):
            await asyncio.sleep(0.5)
            return None, agent
        except AgentQuotaExhaustedError as quota_err:
            live_ag = agent if self.seats.live_agent(worker_index) is agent else None
            next_ag = await self.seats.handle_experimenter_quota_failover(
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
                    self.last_infra_frontier_id = on_local_fault_settle_frontier_id
                    self.proactive_infra_ready = True
                    self.workflow.checkpoint.last_infra_frontier_id = (
                        on_local_fault_settle_frontier_id
                    )
                    self.workflow.checkpoint.proactive_infra_ready = True
                    self.workflow.save_checkpoint()
                await isolate_local_worker_fault(agent, reason=f"{step_label}: {turn_err}")
                return None, agent
            raise
        except RuntimeError as rt_err:
            if is_closed_runtime_turn_race(
                rt_err,
                agent,
                workflow_stopping=self.workflow.should_stop_execution(),
            ):
                self.seats.drop_live_worker_agent(worker_index, agent)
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
