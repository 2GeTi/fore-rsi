# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `ExperimentLeaseTable` and `EXPERIMENTER_STATE_GRAPH` pool driver."""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.reporting import (
    BASELINE_ID,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from forersi.reporting.frontier_lineage import rank_mature_frontier_nodes
from forersi.utils.paths import read_json_object, write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME
from forersi.workflow_runtimes.evaluation.metrics import (
    compute_ancestors_map,
    format_declared_expected_vs_parents,
)
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExecutionMode,
    ExperimentMetricResult,
    ExperimentReport,
    ExperimentReportSubmission,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    format_seconds,
    map_superseded_parents,
    summarize_evaluation_turnaround_telemetry,
    summarize_execution_efficiency,
)
from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import operator_intent_file_path
from forersi.workflow_runtimes.exploration_pool.task_state import resolve_effective_time_budget
from forersi.workflow_runtimes.handoffs.briefing import (
    Turn1Briefing,
    VerifiedFact,
    archive_unspawned_member_retirement,
    build_default_boundary_briefing,
    check_boundary_rotation_due,
    finalize_quota_failover_handoff,
    prepare_quota_failover_successor,
    retire_agent_onto_successor_seat,
)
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
from forersi.workflow_runtimes.monitoring.budget_pacing import resolve_session_proportional_pacing
from forersi.workflow_runtimes.runtime.agent_scheduler import AllocationProfileTuple, ModelSettings
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.workspaces.provisioning import compute_workspace_fingerprint

from .checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    EvaluationMode,
    InterruptedRunCheckpoint,
    is_canonical_evaluation_mode,
)
from .deterministic_scheduler import DeterministicEvalScheduler, is_deterministic_lease
from .experiment_timing import (
    calibrate_experiment_duration_estimate,
    close_queue_wait,
    open_queue_wait,
    pop_active_lease_and_advance_standby,
    reconcile_completed_lease_queue_wait,
    resolve_settled_experiment_timing,
    resolve_tracked_lease_duration_targets,
    restore_checkpoint_leases_and_queue,
    settle_lease_standby_wait,
)
from .experimenter_agent import ExperimenterAgent
from .lease_teardown import (
    is_pid_alive,
    resolve_cleanup_item_paths,
    run_lease_cleanup_command,
    teardown_owner_experiment_leases,
    terminate_local_pid_tree,
)
from .state_machine import (
    EXPERIMENTER_STATE_GRAPH,
    ActiveExperimentLease,
    CompletedUnreportedRun,
    ExperimenterStep,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task import TaskRevision

    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ExperimentLeaseTable",
]

ARTIFACTS_DIR_NAME = "artifacts"
_STANDARD_SHARED_DOCS: frozenset[str] = frozenset(
    {
        "operator_intent.md",
        "target_profile.md",
        "experiment_runbook.md",
        "reference_landmarks.json",
        "codebase_hotspots.md",
        "upstream_graduation.md",
    }
)


@dataclass(frozen=True, slots=True)
class _FrontierDiagnosticSnapshot:
    """Single-pass filesystem snapshot of `shared/` scripts and frontier diagnostic freshness."""

    shared_names: tuple[str, ...]
    artifact_names: tuple[str, ...]
    latest_diag_rel: str | None
    latest_diag_mtime: float | None
    frontier_mtime: float | None
    settled_since_diag: int

    def is_stale_for(self, frontier_id: str) -> bool:
        """Return `True` when `latest_diag_mtime` predates non-`#0` `frontier_id` settlement."""
        return bool(
            frontier_id != BASELINE_ID
            and self.latest_diag_mtime is not None
            and self.frontier_mtime is not None
            and self.latest_diag_mtime + 1.0 < self.frontier_mtime
        )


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
        self.saved_agent_names: list[str] = []
        self._worker_tasks: dict[int, asyncio.Task[None]] = {}
        self._live_worker_agents: dict[int, ExperimenterAgent] = {}
        self._preferred_worker_settings: dict[
            int, tuple[ModelSettings, AllocationProfileTuple]
        ] = {}
        self._worker_locks: dict[int, asyncio.Lock] = {}
        self._idle_maintenance_agent: ExperimenterAgent | None = None
        self._idle_maintenance_mode: (
            Literal["proactive_frontier_infra", "host_maintenance"] | None
        ) = None
        self._idle_maintenance_preempted: bool = False
        self._completed_unreported_runs: dict[str, CompletedUnreportedRun] = {}
        self._workers_in_run_step: set[int] = set()

    def desired_worker_count(self) -> int:
        """Return desired concurrent `Experimenter` workers given 0-token contract state and hardware units.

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

    def _worker_lock(self, worker_index: int) -> asyncio.Lock:
        """Return the per-worker agent lifecycle lock so one waiting worker never blocks peer retirements."""
        return self._worker_locks.setdefault(worker_index, asyncio.Lock())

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
            agent = self._live_worker_agents.get(worker_index, agent)
            if agent is not None and (
                agent.agent_runtime.closed or agent.state in (AgentState.RETIRED, AgentState.FAILED)
            ):
                if self._live_worker_agents.get(worker_index) is agent:
                    self._live_worker_agents.pop(worker_index, None)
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
                if agent is not None and self.workflow.agent_scheduler.is_agent_over_quota(agent):
                    async with self._worker_lock(worker_index):
                        retired = await self._retire_worker_agent_if_over_quota(
                            worker_index,
                            agent,
                            preserve_seat=False,
                        )
                        if retired:
                            while self.saved_agent_names and not self.saved_agent_names[-1]:
                                self.saved_agent_names.pop()
                            self.workflow.save_checkpoint()
                            self.workflow.publish_agent_states()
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
                    agent = await self.ensure_worker_agent(worker_index, workspace_id, agent)
                    if not self._is_live_worker_agent(worker_index, agent):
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
                    agent = await self._rotate_worker_agent_if_needed(worker_index, agent)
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
                        agent = await self.ensure_worker_agent(worker_index, workspace_id, agent)
                        if not self._is_live_worker_agent(worker_index, agent):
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
                        agent = await self._rotate_worker_agent_if_needed(worker_index, agent)
                    finally:
                        self.study_in_progress = False
                        self.notify_queue()
                    continue

                has_claimable = self.has_claimable_queued_experiment(
                    worker_index=worker_index,
                    llm_only=True,
                    owner=self._resolve_worker_owner_name(worker_index, agent),
                )
                has_inbox = bool(agent is not None and agent.inbox)
                if agent is not None and self.workflow.agent_scheduler.is_agent_over_quota(agent):
                    if (
                        worker_index < desired_workers
                        and self.workflow.agent_scheduler.has_healthy_quota((ExperimenterAgent,))
                    ):
                        try:
                            agent = await self.ensure_worker_agent(
                                worker_index,
                                workspace_id,
                                agent,
                                park_idle=True,
                            )
                            has_inbox = bool(agent.inbox)
                        except AgentQuotaExhaustedError as quota_err:
                            live_ag = self._live_worker_agents.get(worker_index)
                            agent = await self.handle_experimenter_quota_failover(
                                worker_index,
                                live_ag,
                                quota_err,
                            )
                            has_inbox = False
                            continue
                    else:
                        async with self._worker_lock(worker_index):
                            retired = await self._retire_worker_agent_if_over_quota(
                                worker_index,
                                agent,
                            )
                        if retired:
                            agent = None
                            has_inbox = False
                if (
                    not has_claimable
                    and not has_inbox
                    and agent is None
                    and worker_index < desired_workers
                    and self.runbook_ready
                    and not self.workflow.has_pending_closeout_request()
                    and self._worker_has_saved_inbox(worker_index)
                ):
                    try:
                        agent = await self.ensure_worker_agent(
                            worker_index,
                            workspace_id,
                            agent,
                        )
                        has_inbox = bool(agent.inbox)
                    except AgentQuotaExhaustedError as quota_err:
                        live_ag = self._live_worker_agents.get(worker_index)
                        agent = await self.handle_experimenter_quota_failover(
                            worker_index,
                            live_ag,
                            quota_err,
                        )
                        has_inbox = False
                        continue
                if not has_claimable and not has_inbox:
                    proactive_frontier = (
                        self.resolve_proactive_infra_frontier_item()
                        if (
                            worker_index == self._preferred_infra_worker_index(desired_workers)
                            and worker_index < desired_workers
                            and self.runbook_ready
                            and not self.study_in_progress
                            and not self.workflow.has_pending_closeout_request()
                            and bool(self.free_units())
                            and not self.has_claimable_queued_experiment()
                        )
                        else None
                    )
                    if (
                        proactive_frontier is not None
                        and proactive_frontier.exploration_id is not None
                    ):
                        target_frontier_id = proactive_frontier.exploration_id
                        settled_eval_count = self._count_settled_evaluations()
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
                                self._should_wake_proactive_infra_on_frontier,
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
                    ):
                        target_frontier_id = proactive_frontier.exploration_id
                        EXPERIMENTER_STATE_GRAPH.validate_transition(
                            state, ExperimenterStep.STUDY_ENVIRONMENT
                        )
                        self.study_in_progress = True
                        try:
                            agent = await self.ensure_worker_agent(
                                worker_index, workspace_id, agent
                            )
                            if (
                                not self._is_live_worker_agent(worker_index, agent)
                                or self.has_claimable_queued_experiment()
                                or bool(agent.inbox)
                            ):
                                if not self._is_live_worker_agent(worker_index, agent):
                                    agent = None
                                continue
                            agent.completed_infra_ready = None
                            infra_gaps, idle_efficiency_brief = await asyncio.to_thread(
                                self._prepare_idle_infra_snapshot,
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
                                    self.audit_frontier_infra_gaps,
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
                            self.proactive_infra_settled_eval_count = (
                                self._count_settled_evaluations()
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
                            agent = await self._rotate_worker_agent_if_needed(worker_index, agent)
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
                    and not self.has_claimable_queued_experiment()
                    and agent is not None
                ):
                    if not self._is_live_worker_agent(worker_index, agent):
                        agent = None
                        continue
                    maint_prompt = self.render_worker_prompt(
                        agent,
                        "experimenter/study_framework.j2",
                        {
                            "maintenance_mode": "inbox_request",
                            "allocations": {
                                eid: list(lease.units) for eid, lease in self.active_leases.items()
                            },
                        },
                    )
                    try:
                        _, agent = await self._run_authorized_shared_turn(
                            worker_index=worker_index,
                            agent=agent,
                            prompt=maint_prompt,
                            step_label="host_maintenance",
                            idle_maintenance_mode="host_maintenance",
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
                    async with self._worker_lock(worker_index):
                        await self._retire_worker_agent_if_over_quota(
                            worker_index,
                            agent,
                            preserve_seat=False,
                        )
                    agent = None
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
                agent = await self.ensure_worker_agent(worker_index, workspace_id, agent)
            except AgentQuotaExhaustedError as quota_err:
                live_ag = self._live_worker_agents.get(worker_index)
                agent = await self.handle_experimenter_quota_failover(
                    worker_index,
                    live_ag,
                    quota_err,
                )
                state = ExperimenterStep.AWAIT_QUEUE
                continue
            self._adopt_worker_leases(worker_index, agent, desired_workers=desired_workers)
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
                            or self._has_idle_proactive_infra_window()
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
                    agent = await self.ensure_worker_agent(
                        worker_index,
                        workspace_id,
                        self._live_worker_agents.get(worker_index, agent),
                    )
                    owned_ids = self._adopt_worker_leases(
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

                self._requeue_unreported_runs_for_owner(agent.agent_name)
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
                agent = await self._rotate_worker_agent_if_needed(worker_index, agent)
            except AgentKickedTurnError:
                self._requeue_unreported_runs_for_owner(agent.agent_name)
                await teardown_owner_experiment_leases(
                    self,
                    agent.agent_name,
                    reason=f"Experimenter {agent.agent_name} kicked and respawned",
                    requeue=True,
                )
                state = ExperimenterStep.AWAIT_QUEUE
            except (AgentTransientTurnError, AgentTurnError) as turn_err:
                is_transient = isinstance(turn_err, AgentTransientTurnError)
                self._requeue_unreported_runs_for_owner(agent.agent_name)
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
                live_ag = self._live_worker_agents.get(worker_index)
                if agent is not None and (live_ag is agent or quota_err.agent is agent):
                    self._release_untracked_turn_claims(agent)
                    self._requeue_unreported_runs_for_owner(agent.agent_name)
                agent = await self.handle_experimenter_quota_failover(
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
                    self._requeue_unreported_runs_for_owner(agent.agent_name)
                    if self._live_worker_agents.get(worker_index) is agent:
                        self._live_worker_agents.pop(worker_index, None)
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

        Matches `agent.agent_name` or `self.saved_agent_names[worker_index]` so `forersi resume`
        wakes directly into `CHECK_EXPERIMENTS` without waiting on `Coordinator`, while letting
        `worker_index == 0` adopt unowned or scaled-down orphaned leases.
        """
        slot_owner = (
            agent.agent_name
            if agent is not None
            else (
                self.saved_agent_names[worker_index]
                if worker_index < len(self.saved_agent_names)
                else ""
            )
        )
        known_slot_owners: set[str] = set(self.saved_agent_names[: max(1, desired_workers)])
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

    def _resolve_worker_owner_name(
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
        effective_owner = (owner or "").strip() or self._resolve_worker_owner_name(worker_index)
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
            for eid in (*self._completed_unreported_runs, *self.fifo_queue)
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

    def open_queue_wait(
        self,
        exploration_id: str,
        *,
        now_epoch: float | None = None,
    ) -> None:
        """Record active-clock and wall-clock queue entry timestamps via `experiment_timing`."""
        open_queue_wait(self, exploration_id, now_epoch=now_epoch)

    def close_queue_wait(self, exploration_id: str) -> float:
        """Close any open queue-wait window on `exploration_id` and accumulate active queued seconds."""
        return close_queue_wait(self, exploration_id)

    def snapshot_agent_names(self) -> list[str]:
        """Return slot-indexed active and saved `Experimenter` member names for `checkpoint.json`."""
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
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

    def _resolve_worker_seat_name(
        self,
        worker_index: int,
        explicit_name: str | None = None,
    ) -> str:
        """Resolve the active or next non-retired `Experimenter` seat name for `worker_index`."""
        return self.workflow.resolve_workgroup_seat_name(
            EXPERIMENTERS_WORKGROUP_NAME,
            "experimenter",
            worker_index + 1,
            explicit_name=explicit_name,
        )

    def _expected_worker_seat_name(self, worker_index: int) -> str:
        """Resolve the deterministic logical seat name (`experimenter-1`, `experimenter-1-2`, ...) for `worker_index`."""
        live = self._live_worker_agents.get(worker_index)
        if (
            live is not None
            and not live.agent_runtime.closed
            and live.state not in (AgentState.RETIRED, AgentState.FAILED)
        ):
            return live.agent_name
        if worker_index < len(self.saved_agent_names) and self.saved_agent_names[worker_index]:
            return self._resolve_worker_seat_name(
                worker_index,
                self.saved_agent_names[worker_index],
            )
        ckpt_names = self.workflow.checkpoint.experimenter_pool_agents
        if worker_index < len(ckpt_names) and ckpt_names[worker_index]:
            return self._resolve_worker_seat_name(worker_index, ckpt_names[worker_index])
        return self._resolve_worker_seat_name(worker_index)

    def _worker_has_saved_inbox(self, worker_index: int) -> bool:
        """Return whether `EXPERIMENTERS_WORKGROUP_NAME.saved_inboxes` holds unread mail for `worker_index`."""
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        if group is None or not group.saved_inboxes:
            return False
        expected_name = self._expected_worker_seat_name(worker_index)
        return group.has_saved_inbox_for(
            expected_name,
            role_prefix="experimenter",
            extra_reserved_names=self.workflow.saved_workgroup_member_names(
                EXPERIMENTERS_WORKGROUP_NAME
            ),
        )

    def active_slot_agent_names(self) -> list[str]:
        """Return logical `Experimenter` seat names across live workers and 0-token waiting slots."""
        has_experimenter = self.workflow.has_team_experimenter()
        has_llm_leases = any(
            lease.interrupted or not is_deterministic_lease(lease)
            for lease in self.active_leases.values()
        )
        if not has_experimenter and not has_llm_leases:
            return []
        desired_workers = self.desired_worker_count() if has_experimenter else 0
        ckpt_names = list(self.workflow.checkpoint.experimenter_pool_agents)
        slot_bound = max(
            desired_workers,
            len(self.saved_agent_names),
            len(ckpt_names),
            (max(self._live_worker_agents) + 1) if self._live_worker_agents else 0,
            1 if has_llm_leases else 0,
        )
        group = self.workflow.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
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
                chosen = self._resolve_worker_seat_name(idx, self.saved_agent_names[idx])
            elif (
                idx < len(ckpt_names)
                and ckpt_names[idx]
                and not group.is_member_retired(ckpt_names[idx])
                and (
                    idx < desired_workers
                    or any(lease.owner == ckpt_names[idx] for lease in self.active_leases.values())
                )
            ):
                chosen = self._resolve_worker_seat_name(idx, ckpt_names[idx])
            elif idx < desired_workers or (idx == 0 and has_llm_leases):
                chosen = self._resolve_worker_seat_name(idx)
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
    # Hardware unit leases, queue mutations, report commits, and failover
    # ------------------------------------------------------------------

    def sync_units_from_revision(
        self,
        *,
        previous: TaskRevision | None = None,
        current: TaskRevision | None = None,
    ) -> None:
        """Sync `resource_units` from `TaskRevision`, keeping dynamic units unless the revision explicitly edited `experiment_resources.units`."""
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
        """Persist dynamically registered `resource_units`, grow authorized workers, and wake `Experimenter` + `Explorer` pools."""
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
        """Spawn any missing `run_experimenter_worker` coroutines up to `max_workers` when the pool is running."""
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
        self._live_worker_agents.clear()
        self._preferred_worker_settings.clear()
        self._workers_in_run_step.clear()
        return stopped

    def mark_proactive_infra_dirty(self) -> None:
        """Re-allow idle `proactive_frontier_infra` iteration after new messages, steers, or revisions."""
        if self.proactive_infra_ready or self.workflow.checkpoint.proactive_infra_ready:
            self.proactive_infra_ready = False
            self.workflow.checkpoint.proactive_infra_ready = False
        self.proactive_infra_turns_on_frontier = 0
        self.notify_queue()

    def _count_settled_evaluations(
        self, pool_items: Sequence[ExplorationItem] | None = None
    ) -> int:
        """Count non-rejected, non-imported nodes carrying settled empirical measurements."""
        items = (
            list(pool_items) if pool_items is not None else self.workflow.exploration_pool.list()
        )
        return sum(
            1
            for it in items
            if it.exploration_id
            and it.reused_from is None
            and it.status != "rejected"
            and (bool(it.measurements) or bool(it.prior_stage_evaluations))
        )

    def _should_wake_proactive_infra_on_frontier(
        self,
        frontier_item: ExplorationItem,
        agent: ExperimenterAgent | None,
        *,
        prior_frontier_id: str | None,
    ) -> bool:
        """Return `True` only when concrete gaps or amortized positive-ROI turnaround opportunities exist."""
        items = self.workflow.exploration_pool.list()
        diag = self._inspect_frontier_diagnostic_freshness(frontier_item, items)
        if self.audit_frontier_infra_gaps(
            frontier_item,
            agent,
            pool_items=items,
            _diag=diag,
        ):
            return True

        screen_sec, has_screen = calibrate_experiment_duration_estimate(items, "screen")
        full_sec, has_full = calibrate_experiment_duration_estimate(items, "full")
        total_load = 0.0
        total_span = 0.0
        timed_runs = 0
        for it in items:
            if not it.exploration_id or it.reused_from is not None or it.status == "rejected":
                continue
            for load_s, eval_s in (
                *(
                    (st.startup_load_seconds, st.active_eval_seconds)
                    for st in it.prior_stage_evaluations
                ),
                (it.startup_load_seconds, it.active_eval_seconds),
            ):
                if load_s is not None and eval_s is not None and (load_s + eval_s) > 0.0:
                    total_load += float(load_s)
                    total_span += float(load_s) + float(eval_s)
                    timed_runs += 1

        avg_load_sec = (total_load / timed_runs) if timed_runs > 0 else 0.0
        pacing = resolve_session_proportional_pacing(
            self.workflow.session_directory,
            usage=self.workflow.cached_usage_summary,
            active_seconds=self.workflow.task.elapsed_seconds,
            eval_duration_p50_seconds=(float(full_sec) if has_full else None),
        )
        needs_initial_contract = prior_frontier_id is None and self.deterministic.contract is None
        amortized = pacing.is_proactive_infra_amortized(
            eval_duration_p50_seconds=(float(full_sec) if has_full else 0.0),
            startup_load_p50_seconds=avg_load_sec,
            explorer_slots=max(1, self.workflow.authorized_explorer_slots()),
            include_deterministic_contract_savings=needs_initial_contract,
        )
        if not amortized:
            return False

        if needs_initial_contract:
            return True

        if has_screen and has_full and full_sec >= 30 and (screen_sec / float(full_sec)) >= 0.55:
            return True

        if (
            timed_runs >= 2
            and (total_span / timed_runs) >= 20.0
            and (total_load / total_span) >= 0.45
        ):
            return True

        if prior_frontier_id and prior_frontier_id != frontier_item.exploration_id:
            has_diag_or_heavy = diag.latest_diag_rel is not None or (has_full and full_sec >= 60)
            if has_diag_or_heavy:
                prior_item = next(
                    (it for it in items if it.exploration_id == prior_frontier_id),
                    None,
                )
                if (
                    prior_item is not None
                    and self._max_relative_valid_gain_pct(
                        frontier_item,
                        prior_item,
                    )
                    >= 10.0
                ):
                    return True
        return False

    @staticmethod
    def _max_relative_valid_gain_pct(
        current_item: ExplorationItem,
        prior_item: ExplorationItem,
    ) -> float:
        """Compute maximum relative percentage improvement across shared canonical `valid` metrics."""
        prior_by_key = {
            (m.condition, m.metric, m.unit): float(m.value)
            for m in prior_item.measurements
            if m.status == "valid" and m.value is not None
        }
        best_pct = 0.0
        for row in current_item.measurements:
            if row.status != "valid" or row.value is None:
                continue
            ref = prior_by_key.get((row.condition, row.metric, row.unit))
            if ref is None or abs(ref) <= 1e-12:
                continue
            cur = float(row.value)
            gain = (
                ((cur - ref) / abs(ref)) * 100.0
                if row.direction == "higher"
                else ((ref - cur) / abs(ref)) * 100.0
            )
            if gain > best_pct:
                best_pct = gain
        return best_pct

    def resolve_proactive_infra_frontier_item(self) -> Any:
        """Return the latest measured `#0` baseline or `mature` frontier node eligible for idle infra polish."""
        items = self.workflow.exploration_pool.list()
        if not items:
            return None
        measured_mature = [
            it
            for it in items
            if it.exploration_id
            and it.status == "mature"
            and any(m.status == "valid" and m.value is not None for m in it.measurements)
        ]
        if measured_mature:
            non_base_ranked = rank_mature_frontier_nodes(measured_mature)
            if non_base_ranked and measured_mature[-1].exploration_id == BASELINE_ID:
                return non_base_ranked[0]
            return measured_mature[-1]
        with suppress(FileNotFoundError):
            base_item = self.workflow.exploration_pool.get(BASELINE_ID)
            if any(m.status == "valid" and m.value is not None for m in base_item.measurements):
                return base_item
        return None

    def _has_idle_proactive_infra_window(self) -> bool:
        """Return `True` when spare `free_units()` can run `proactive_frontier_infra` after queue drain."""
        if (
            self.study_in_progress
            or not self.free_units()
            or self.has_claimable_queued_experiment()
        ):
            return False
        if self.deterministic.fault_reason is not None:
            return True
        if not self.proactive_infra_ready:
            return self.resolve_proactive_infra_frontier_item() is not None
        frontier = self.resolve_proactive_infra_frontier_item()
        if (
            frontier is None
            or frontier.exploration_id is None
            or frontier.exploration_id == self.last_infra_frontier_id
        ):
            return False
        return self._should_wake_proactive_infra_on_frontier(
            frontier,
            None,
            prior_frontier_id=self.last_infra_frontier_id,
        )

    def _prepare_idle_infra_snapshot(
        self,
        frontier_item: ExplorationItem,
        agent: ExperimenterAgent | None,
    ) -> tuple[list[str], list[str]]:
        """Collect `(objective_infra_gaps, idle_efficiency_brief)` off the event loop in one disk scan."""
        items = self.workflow.exploration_pool.list()
        diag = self._inspect_frontier_diagnostic_freshness(frontier_item, items)
        gaps = self.audit_frontier_infra_gaps(
            frontier_item,
            agent,
            pool_items=items,
            _diag=diag,
        )
        brief = self.build_idle_efficiency_brief(
            frontier_item,
            pool_items=items,
            _diag=diag,
        )
        return gaps, brief

    def _inspect_frontier_diagnostic_freshness(
        self,
        frontier_item: ExplorationItem,
        items: Sequence[ExplorationItem],
    ) -> _FrontierDiagnosticSnapshot:
        """Inspect `shared/` and frontier `artifacts/` once and compare diagnostic mtime vs frontier settlement."""
        fid = frontier_item.exploration_id or BASELINE_ID
        shared_dir = self.workflow.shared_directory
        frontier_dir = self.workflow.exploration_pool.item_directory(fid, frontier_item.name)
        frontier_artifacts = frontier_dir / ARTIFACTS_DIR_NAME
        shared_names: list[str] = []
        artifact_names: list[str] = []
        latest_diag_rel: str | None = None
        latest_diag_mtime: float | None = None

        def record_diag_candidate(path: Path, rel_low: str, display_rel: str) -> None:
            nonlocal latest_diag_rel, latest_diag_mtime
            base_name = rel_low.rsplit("/", 1)[-1]
            if base_name in _STANDARD_SHARED_DOCS or rel_low.startswith("messages/"):
                return
            if base_name != "findings.json" and not (
                any(
                    tok in base_name
                    for tok in ("findings", "inventory", "profile", "trace", "bottleneck")
                )
                and base_name.endswith((".json", ".csv", ".txt", ".md"))
            ):
                return
            with suppress(OSError):
                mtime = path.stat().st_mtime
                if latest_diag_mtime is None or mtime > latest_diag_mtime:
                    latest_diag_mtime = mtime
                    latest_diag_rel = display_rel

        for scan_root, bucket, prefix in (
            (shared_dir, shared_names, "shared"),
            (frontier_artifacts, artifact_names, f"#{fid}/artifacts"),
        ):
            if not scan_root.is_dir():
                continue
            with suppress(OSError):
                for p in scan_root.rglob("*"):
                    if not p.is_file() or any(
                        part.startswith(".") or part == "__pycache__"
                        for part in p.relative_to(scan_root).parts
                    ):
                        continue
                    rel_posix = p.relative_to(scan_root).as_posix()
                    rel_low = rel_posix.lower()
                    bucket.append(rel_low)
                    record_diag_candidate(p, rel_low, f"{prefix}/{rel_posix}")

        frontier_mtimes = []
        for anchor in (frontier_dir / EXPERIMENT_REPORT_FILENAME, frontier_dir / "record.md"):
            with suppress(OSError):
                if anchor.is_file():
                    frontier_mtimes.append(anchor.stat().st_mtime)
        frontier_mtime = max(frontier_mtimes) if frontier_mtimes else None

        settled_since_diag = 0
        if latest_diag_mtime is not None:
            for it in items:
                if not it.exploration_id or it.reused_from is not None or it.status == "rejected":
                    continue
                rep_file = (
                    self.workflow.exploration_pool.item_directory(it.exploration_id, it.name)
                    / EXPERIMENT_REPORT_FILENAME
                )
                with suppress(OSError):
                    if rep_file.is_file() and rep_file.stat().st_mtime > latest_diag_mtime + 1.0:
                        settled_since_diag += 1

        return _FrontierDiagnosticSnapshot(
            shared_names=tuple(shared_names),
            artifact_names=tuple(artifact_names),
            latest_diag_rel=latest_diag_rel,
            latest_diag_mtime=latest_diag_mtime,
            frontier_mtime=frontier_mtime,
            settled_since_diag=settled_since_diag,
        )

    def build_idle_efficiency_brief(
        self,
        frontier_item: ExplorationItem,
        *,
        pool_items: Sequence[ExplorationItem] | None = None,
        _diag: _FrontierDiagnosticSnapshot | None = None,
    ) -> list[str]:
        """Build a domain-neutral 3-line evaluation turnaround and artifact-freshness ledger for idle reflection."""
        items = (
            list(pool_items) if pool_items is not None else self.workflow.exploration_pool.list()
        )
        fid = frontier_item.exploration_id or BASELINE_ID
        exec_eff = summarize_execution_efficiency(items)

        recent_tags: list[str] = []
        for it in items:
            if not it.exploration_id or it.reused_from is not None or it.status == "rejected":
                continue
            stage_tuples = [
                (
                    st.execution_mode,
                    st.startup_load_seconds,
                    st.active_eval_seconds,
                    float(st.duration_seconds) if st.duration_seconds > 0 else 0.0,
                )
                for st in it.prior_stage_evaluations
            ]
            if (
                it.experiment_result is not None
                or it.measurements
                or it.execution_mode is not None
                or it.startup_load_seconds is not None
                or it.active_eval_seconds is not None
                or (it.experiment_duration_seconds or 0) > 0
            ):
                stage_tuples.append(
                    (
                        it.execution_mode,
                        it.startup_load_seconds,
                        it.active_eval_seconds,
                        float(it.experiment_duration_seconds or 0),
                    )
                )
            for mode, load_s, eval_s, wall_s in stage_tuples:
                timed_span = (
                    float(load_s or 0.0) + float(eval_s or 0.0)
                    if (load_s is not None or eval_s is not None)
                    else 0.0
                )
                effective_dur = timed_span if timed_span > 0.0 else wall_s
                span_txt = (
                    f"load {round(float(load_s or 0.0))}s / eval {round(float(eval_s or 0.0))}s"
                    if (load_s is not None or eval_s is not None)
                    else (
                        format_seconds(round(effective_dur))
                        if effective_dur > 0.0
                        else "unrecorded duration"
                    )
                )
                recent_tags.append(f"`#{it.exploration_id}` {mode or 'unclassified'} ({span_txt})")

        recent_clause = f"; latest runs: {', '.join(recent_tags[-4:])}" if recent_tags else ""
        lines = [
            f"Launch & timing split across {exec_eff.total_runs} evaluation(s): "
            f"{exec_eff.format_summary()}{recent_clause}."
        ]
        if turnaround_line := summarize_evaluation_turnaround_telemetry(items):
            lines.append(f"Turnaround & screening funnel: {turnaround_line}.")

        diag = _diag or self._inspect_frontier_diagnostic_freshness(frontier_item, items)
        helper_scripts = sum(
            1
            for name in diag.shared_names
            if name.endswith((".py", ".sh", ".bash")) and not name.startswith("messages/")
        )
        if diag.latest_diag_rel is not None and diag.latest_diag_mtime is not None:
            if diag.is_stale_for(fid) or diag.settled_since_diag > 0:
                lag_note = (
                    f"{diag.settled_since_diag} evaluated node(s) settled since its last update"
                    if diag.settled_since_diag > 0
                    else f"older than frontier `#{fid}` settlement"
                )
                lines.append(
                    f"On-disk diagnostics vs current frontier `#{fid}`: `{diag.latest_diag_rel}` "
                    f"is behind `#{fid}` ({lag_note}); `shared/` currently holds {helper_scripts} script(s)."
                )
            else:
                lines.append(
                    f"On-disk diagnostics vs current frontier `#{fid}`: `{diag.latest_diag_rel}` "
                    f"is current with `#{fid}` (`shared/` holds {helper_scripts} script(s))."
                )
        else:
            lines.append(
                f"On-disk diagnostics vs current frontier `#{fid}`: `shared/` holds "
                f"{helper_scripts} reusable script(s) and no separate diagnostic/profile file yet."
            )
        return lines

    def audit_frontier_infra_gaps(
        self,
        frontier_item: ExplorationItem,
        agent: ExperimenterAgent | None,
        *,
        pool_items: Sequence[ExplorationItem] | None = None,
        _diag: _FrontierDiagnosticSnapshot | None = None,
    ) -> list[str]:
        """Audit missing or stale on-disk frontier evaluation, diagnostic, and mounted-skill acceleration artifacts."""
        fid = frontier_item.exploration_id or BASELINE_ID
        items = (
            list(pool_items) if pool_items is not None else self.workflow.exploration_pool.list()
        )
        gaps: list[str] = []

        base_item = next((it for it in items if it.exploration_id == BASELINE_ID), None)
        if base_item is not None:
            base_covered = {
                (m.condition, m.metric)
                for m in base_item.measurements
                if m.status in ("valid", "reference") and m.value is not None
            }
            missing_screen_pairs: list[str] = []
            seen_screen: set[tuple[str, str]] = set()
            for cand in items:
                if cand.exploration_id == BASELINE_ID or cand.status == "rejected":
                    continue
                for row in (
                    *cand.measurements,
                    *(m for st in cand.prior_stage_evaluations for m in st.measurements),
                ):
                    pair = (row.condition, row.metric)
                    if (
                        row.status == "reference"
                        and row.value is not None
                        and pair not in base_covered
                        and pair not in seen_screen
                    ):
                        seen_screen.add(pair)
                        missing_screen_pairs.append(f"`{row.condition} / {row.metric}`")
            if missing_screen_pairs:
                shown = ", ".join(missing_screen_pairs[:5])
                more = (
                    f" (+{len(missing_screen_pairs) - 5} more)"
                    if len(missing_screen_pairs) > 5
                    else ""
                )
                gaps.append(
                    f"Missing `#0` fast-screen `status='reference'` baseline(s) for active screen "
                    f"condition(s) {shown}{more}: measure on unedited `#0` and commit via "
                    "`record_baseline_reference_measurements`."
                )

        mounted = (
            agent.mounted_skills() if agent is not None else tuple(self.workflow.session_skills)
        )
        if not mounted:
            return gaps

        shared_dir = self.workflow.shared_directory
        diag = _diag or self._inspect_frontier_diagnostic_freshness(frontier_item, items)
        all_names = (*diag.shared_names, *diag.artifact_names)
        diag_stale_for_frontier = diag.is_stale_for(fid)

        findings_skills: list[str] = []
        profile_skills: list[str] = []
        hot_skills: list[str] = []
        replay_skills: list[str] = []
        for sk in mounted:
            slug_low = sk.slug.lower()
            body_low = sk.description.lower()
            with suppress(OSError):
                body_low = sk.skill_file.read_text(encoding="utf-8", errors="replace").lower()
            if "findings.json" in body_low:
                findings_skills.append(f"`{sk.slug}`")
            elif "profile" in slug_low or "stage_trace_inventory" in body_low:
                profile_skills.append(f"`{sk.slug}`")
            if (
                "hot-reload" in slug_low
                or "hot_hook" in body_low
                or "hot_rebind" in body_low
                or "hot_extension" in body_low
            ):
                hot_skills.append(f"`{sk.slug}`")
            if "replay-layer" in slug_low or "layer_capture_replay" in body_low:
                replay_skills.append(f"`{sk.slug}`")

        if findings_skills and not any(name.endswith("findings.json") for name in all_names):
            gaps.append(
                f"Mounted diagnostic skill(s) {', '.join(findings_skills)} declare `findings.json`, "
                f"but `{shared_dir / 'findings.json'}` has not been produced on disk yet for "
                f"frontier `#{fid}`."
            )
        elif findings_skills and diag_stale_for_frontier:
            lag_clause = (
                f" ({diag.settled_since_diag} evaluated node(s) settled since `{diag.latest_diag_rel}` was updated)"
                if diag.settled_since_diag > 0
                else ""
            )
            gaps.append(
                f"Mounted diagnostic skill(s) {', '.join(findings_skills)} have stale diagnostic "
                f"output `{diag.latest_diag_rel}` predating current frontier `#{fid}`{lag_clause}; "
                f"re-profile `#{fid}` into `{shared_dir / 'findings.json'}` so Explorers target "
                "live bottleneck shares."
            )
        elif profile_skills and diag.latest_diag_rel is None:
            gaps.append(
                f"Mounted profiling skill(s) {', '.join(profile_skills)} have no stage/hotspot "
                f"profile output staged in `{shared_dir}/` for frontier `#{fid}` yet."
            )
        elif profile_skills and diag_stale_for_frontier:
            gaps.append(
                f"Mounted profiling skill(s) {', '.join(profile_skills)} output `{diag.latest_diag_rel}` "
                f"predates current frontier `#{fid}`; refresh the profile against `#{fid}`."
            )

        exec_eff = summarize_execution_efficiency(items)
        has_hot_harness = any(
            any(tok in name for tok in ("hot_hook", "hot_rebind", "hot_extension", "hot_reload"))
            for name in diag.shared_names
        )
        if hot_skills and (
            not has_hot_harness
            or (exec_eff.cold_start_runs >= 1 and exec_eff.warm_or_hot_runs == 0)
        ):
            gaps.append(
                f"Mounted live hot-reload skill(s) {', '.join(hot_skills)} have "
                f"{exec_eff.warm_or_hot_runs}/{max(1, exec_eff.classified_runs)} warm/hot runs "
                f"and hot_harness_staged={has_hot_harness}; stage and end-to-end verify a live "
                f"hot-reload or resident warm-reuse harness in `{shared_dir}/` against "
                f"frontier `#{fid}` (keeping healthy warm services alive across queue lulls)."
            )

        if replay_skills:
            has_replay = any(
                any(tok in name for tok in ("capture", "replay")) for name in diag.shared_names
            )
            if not has_replay and self.workflow.shared_cache.root.is_dir():
                with suppress(OSError):
                    has_replay = any(
                        "capture" in p.name.lower()
                        for p in self.workflow.shared_cache.root.rglob("*")
                        if p.is_dir()
                    )
            if not has_replay:
                gaps.append(
                    f"Mounted sublayer replay skill(s) {', '.join(replay_skills)} have no staged "
                    f"`<5s` capture/replay script or snapshot in `{shared_dir}/` or "
                    f"`{self.workflow.shared_cache.root}/` yet."
                )

        return gaps

    def restore_from_checkpoint(self) -> None:
        """Reconstruct `fifo_queue`, `active_leases`, deterministic scheduler, and `runbook_ready` on resume."""
        self.runbook_ready = self.workflow.runbook_path.is_file()
        self.reference_adoption_resolved = self.workflow.has_baseline_item()
        self.last_infra_frontier_id = self.workflow.checkpoint.last_infra_frontier_id
        self.proactive_infra_ready = bool(
            self.last_infra_frontier_id and self.workflow.checkpoint.proactive_infra_ready
        )
        self.proactive_infra_settled_eval_count = int(
            self.workflow.checkpoint.proactive_infra_settled_eval_count or 0
        )
        self.saved_agent_names = [
            self._resolve_worker_seat_name(idx, raw_name) if raw_name else ""
            for idx, raw_name in enumerate(self.workflow.checkpoint.experimenter_pool_agents)
        ]
        self.sync_units_from_revision()
        restore_checkpoint_leases_and_queue(self)
        self.deterministic.restore_from_checkpoint(self.workflow.checkpoint.deterministic_scheduler)
        if (
            self.workflow.task.current_task is not None
            and not self.workflow.subworkflow_reparse_task
        ):
            desired_workers = self.desired_worker_count()
            if self._trim_unspawned_over_quota_saved_names(desired_workers):
                self.workflow.checkpoint.experimenter_pool_agents = list(self.saved_agent_names)

    @staticmethod
    def _configured_units_for_revision(revision: TaskRevision | None) -> dict[str, str]:
        """Normalize `experiment_resources.units` declared on `revision`."""
        if revision is None:
            return {"default": "Shared execution slot"}
        configured = dict(revision.task_submission.constraints.resources.experiment_resources.units)
        cleaned = {str(k).strip(): str(v).strip() for k, v in configured.items() if str(k).strip()}
        return cleaned or {"default": "Shared execution slot"}

    def notify_queue(self) -> None:
        """Wake sleeping `Experimenter` workers immediately when queue, unit, or inbox state changes."""
        prior = self.queue_wake
        self.queue_wake = asyncio.Event()
        prior.set()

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
        self.open_queue_wait(eid)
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
        self.close_queue_wait(eid)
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
        if self._has_idle_proactive_infra_window() or any(
            ag.inbox for ag in self._live_worker_agents.values()
        ):
            self.notify_queue()
        return lease

    def finish_hardware_run_and_release_units(
        self,
        exploration_id: str,
        *,
        owner: str,
    ) -> list[str]:
        """Free `exploration_id`'s leased hardware units immediately after benchmark exit while preserving measured runtime for `submit_experiment_report`."""
        eid = exploration_id.strip()
        lease = self.active_leases.get(eid)
        if lease is None:
            if eid in self._completed_unreported_runs:
                return []
            raise ValueError(f"Item `#{eid}` does not hold an active hardware lease.")
        if lease.owner and lease.owner != owner:
            raise ValueError(f"Item `#{eid}` is leased by `{lease.owner}`, not `{owner}`.")
        sibling_pids = {
            other.pid
            for other_eid, other in self.active_leases.items()
            if other_eid != eid and other.pid is not None
        }
        if lease.pid is not None and lease.pid not in sibling_pids and is_pid_alive(lease.pid):
            raise ValueError(
                f"Tracked detached PID {lease.pid} on `#{eid}` is still alive; wait for benchmark "
                "completion (or terminate leftover child processes) before releasing hardware units."
            )
        still_leased = {
            u
            for other_eid, other in self.active_leases.items()
            if other_eid != eid
            for u in other.units
        }
        freed_units = [u for u in lease.units if u not in still_leased]
        now_mono = time.monotonic()
        now_epoch = time.time()
        cur_elapsed = round(self.workflow.sample_active_work_clock(), 3)
        duration_seconds = lease.measured_duration_seconds(
            now_monotonic=now_mono,
            now_epoch=now_epoch,
        )
        unsettled_standby = (
            max(0.0, cur_elapsed - lease.started_at_elapsed)
            if (lease.co_lease_standby and lease.started_at_elapsed is not None)
            else 0.0
        )
        promoted_standby = 0.0 if lease.co_lease_standby else lease.promoted_standby_seconds
        post_promote = (
            0.0
            if lease.co_lease_standby
            else (
                max(0.0, cur_elapsed - lease.started_at_elapsed)
                if lease.started_at_elapsed is not None
                else float("inf")
            )
        )
        unit_count = max(1, len(lease.units))
        is_shared = lease.shared_pipeline
        pop_active_lease_and_advance_standby(
            self,
            eid,
            settle_released_standby=False,
            now_elapsed=cur_elapsed,
            now_epoch=now_epoch,
            now_monotonic=now_mono,
        )
        self._completed_unreported_runs[eid] = CompletedUnreportedRun(
            owner=owner,
            duration_seconds=duration_seconds,
            leased_unit_count=unit_count,
            shared_pipeline=is_shared,
            unsettled_standby_window=unsettled_standby,
            promoted_standby_seconds=promoted_standby,
            post_promote_window=post_promote,
        )
        self.last_hardware_busy_epoch = now_epoch
        self.last_hardware_busy_elapsed = cur_elapsed
        self.deferred_until_queue_change.clear()
        self.workflow.publish_agent_states()
        self.notify_queue()
        return freed_units

    def _release_untracked_turn_claims(self, agent: ExperimenterAgent) -> None:
        """Re-queue any candidate claimed in the current turn that exited without a live `pid`."""
        for cid in tuple(agent.claimed_in_turn):
            if cid in agent.tracked_in_turn or cid in agent.settled_in_turn:
                continue
            lease = self.active_leases.get(cid)
            if lease is not None and lease.owner == agent.agent_name and lease.pid is None:
                self.release_item_lease(cid, requeue=True)

    def _requeue_unreported_runs_for_owner(self, owner: str) -> None:
        """Re-queue any run whose units were released mid-turn if the turn exited before `submit_experiment_report`."""
        requeued_any = False
        for eid, unreported in list(self._completed_unreported_runs.items()):
            if unreported.owner and unreported.owner != owner:
                continue
            self._completed_unreported_runs.pop(eid, None)
            if unreported.unsettled_standby_window > 0.0:
                self.node_queued_seconds[eid] = round(
                    self.node_queued_seconds.get(eid, 0.0) + unreported.unsettled_standby_window,
                    3,
                )
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "experimenting" and eid not in self.active_leases:
                    self.workflow.exploration_pool.update(
                        eid,
                        status="queued_for_experiment",
                        estimated_seconds=None,
                    )
                    self.open_queue_wait(eid)
                    if eid not in self.fifo_queue:
                        self.fifo_queue.appendleft(eid)
                    requeued_any = True
        if requeued_any:
            self.workflow.publish_agent_states()
            self.notify_queue()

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
                    self.open_queue_wait(eid)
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

    def _allowed_report_settlement_statuses(self, experimenter_name: str) -> tuple[str, ...]:
        if not self.workflow.has_team_experimenter() and experimenter_name == "coordinator":
            return ("exploring", "queued_for_experiment", "experimenting")
        return ("queued_for_experiment", "experimenting")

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
        if (
            unreported := self._completed_unreported_runs.pop(eid, None)
        ) is not None and unreported.unsettled_standby_window > 0.0:
            self.node_queued_seconds[eid] = round(
                self.node_queued_seconds.get(eid, 0.0) + unreported.unsettled_standby_window,
                3,
            )
        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        self.queued_modes.pop(eid, None)
        self.deterministic.on_item_released(eid, requeued=False)
        self.close_queue_wait(eid)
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

    def _inspect_settlement_lease_state(
        self,
        eid: str,
        experimenter_name: str,
    ) -> tuple[ExplorationItem, ActiveExperimentLease | None, bool, bool]:
        """Validate item settlement eligibility and return `(item, lease, pid_shared, cleanup_shared)`."""
        item = self.workflow.exploration_pool.get(eid)
        if item.status not in self._allowed_report_settlement_statuses(experimenter_name):
            raise ValueError(
                f"Item `#{eid}` is already `{item.status}`, not awaiting measurement; verify host "
                "cleanup and call `release_interrupted_lease` to free any residual leased units."
            )
        cur_lease = self.active_leases.get(eid)
        if cur_lease is None or experimenter_name == AUTO_EVAL_AGENT_NAME:
            return item, cur_lease, False, False
        siblings = [other for other_id, other in self.active_leases.items() if other_id != eid]
        pid_shared = bool(
            cur_lease.pid is not None and any(other.pid == cur_lease.pid for other in siblings)
        )
        cleanup_shared = bool(
            cur_lease.cleanup_command
            and any(other.cleanup_command == cur_lease.cleanup_command for other in siblings)
        )
        return item, cur_lease, pid_shared, cleanup_shared

    def publish_report_from_disk(
        self,
        exploration_id: str,
        *,
        experimenter_name: str,
        experimenter_model: str | None,
        verified_workspace_fingerprint: str | None = None,
        settled_at_monotonic: float | None = None,
        settled_at_epoch: float | None = None,
        settled_at_elapsed: float | None = None,
        fallback_started_monotonic: float | None = None,
        retain_active_lease: bool = False,
        _prechecked_item: ExplorationItem | None = None,
    ) -> ExperimentReportSubmission:
        """Validate `<item_dir>/experiment_report.json` (plus optional `.md`), update `ExplorationPool`, and free lease."""
        eid = exploration_id.strip()
        if _prechecked_item is not None:
            item = _prechecked_item
            cur_lease_pre = self.active_leases.get(eid)
        else:
            item, cur_lease_pre, pid_shared, _ = self._inspect_settlement_lease_state(
                eid,
                experimenter_name,
            )
            if cur_lease_pre is not None and experimenter_name != AUTO_EVAL_AGENT_NAME:
                if (
                    cur_lease_pre.pid is not None
                    and not pid_shared
                    and is_pid_alive(cur_lease_pre.pid)
                ):
                    raise ValueError(
                        f"Tracked local PID {cur_lease_pre.pid} on `#{eid}` is still alive; "
                        "terminate leftover processes (or verify cleanup and call "
                        "`release_interrupted_lease`) before submitting `experiment_report.json`."
                    )
                if cur_lease_pre.interrupted:
                    raise ValueError(
                        f"Hardware lease on `#{eid}` (units={list(cur_lease_pre.units)}) is marked "
                        f"`interrupted=True` with unconfirmed cleanup "
                        f"({cur_lease_pre.last_cleanup_status or 'cleanup pending'}); verify host "
                        "cleanup and call `release_interrupted_lease` before freeing leased units."
                    )
        item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
        report_json = item_dir / EXPERIMENT_REPORT_FILENAME
        report_md = item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME
        if not report_json.is_file():
            raise ValueError(f"Write `{report_json}` before calling `submit_experiment_report`.")

        raw_payload = json.loads(report_json.read_text(encoding="utf-8"))
        submission = ExperimentReportSubmission.model_validate(raw_payload)
        if submission.exploration_id.strip() != eid:
            raise ValueError(
                f"`experiment_report.json` exploration_id {submission.exploration_id!r} mismatches {eid!r}."
            )
        report = submission.report_for(eid, report_markdown_path=report_md)
        pre_exec_mode = (
            submission.execution_mode
            if submission.execution_mode is not None
            else (
                cur_lease_pre.execution_mode if cur_lease_pre is not None else item.execution_mode
            )
        )
        if report.execution_mode is None and pre_exec_mode is not None:
            report = replace(report, execution_mode=pre_exec_mode)
        ancestors_map = compute_ancestors_map(self.workflow.exploration_pool.list())
        local_roots = [item_dir, self.workflow.session_directory]
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            local_roots.append(Path(item.code_workspace_path).resolve())
        report.validate_measurements(
            ancestor_ids=ancestors_map.get(eid, frozenset()),
            local_roots=tuple(local_roots),
            relative_base=item_dir,
        )
        self.workflow.validate_experiment_report(item, report)

        if verified_workspace_fingerprint is not None:
            verified_fp: str | None = verified_workspace_fingerprint
        elif item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            verified_fp = compute_workspace_fingerprint(Path(item.code_workspace_path))
        else:
            verified_fp = item.submitted_workspace_fingerprint

        end_mono = time.monotonic() if settled_at_monotonic is None else settled_at_monotonic
        end_epoch = time.time() if settled_at_epoch is None else settled_at_epoch
        end_elapsed = (
            round(self.workflow.sample_active_work_clock(), 3)
            if settled_at_elapsed is None
            else round(settled_at_elapsed, 3)
        )
        cur_lease = self.active_leases.get(eid)
        if (
            cur_lease is not None
            and (cur_lease.interrupted or retain_active_lease)
            and experimenter_name == AUTO_EVAL_AGENT_NAME
        ):
            lease: ActiveExperimentLease | None = cur_lease
        else:
            lease = pop_active_lease_and_advance_standby(
                self,
                eid,
                settle_released_standby=False,
                now_elapsed=end_elapsed,
                now_epoch=end_epoch,
                now_monotonic=end_mono,
            )
        if lease is not None:
            self.last_hardware_busy_epoch = end_epoch
            self.last_hardware_busy_elapsed = end_elapsed
        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        self.queued_modes.pop(eid, None)
        self.deterministic.on_item_released(eid, requeued=False)
        self.close_queue_wait(eid)
        self.deferred_until_queue_change.clear()

        resolved_commands = (
            list(submission.experiment_commands)
            or (
                list(lease.experiment_commands)
                if lease is not None and lease.experiment_commands
                else []
            )
            or list(item.experiment_commands)
        )
        pre_released = self._completed_unreported_runs.pop(eid, None)
        if pre_released is not None and lease is None:
            self.last_hardware_busy_epoch = end_epoch
            self.last_hardware_busy_elapsed = end_elapsed
        duration_seconds, unit_seconds, resolved_estimate = resolve_settled_experiment_timing(
            submission=submission,
            item=item,
            lease=lease,
            pre_released=pre_released,
            end_mono=end_mono,
            end_epoch=end_epoch,
            fallback_started_monotonic=fallback_started_monotonic,
            max_inventory_units=len(self.resource_units),
        )
        reconcile_completed_lease_queue_wait(
            self,
            eid,
            lease=lease,
            pre_released=pre_released,
            settled_duration_seconds=duration_seconds,
            end_elapsed=end_elapsed,
        )

        resolved_exec_mode = (
            submission.execution_mode
            if submission.execution_mode is not None
            else (lease.execution_mode if lease is not None else item.execution_mode)
        )
        resolved_topology_key = (
            (lease.topology_key if lease is not None and lease.topology_key else item.topology_key)
            or "default"
        ).strip() or "default"
        pool_updates: dict[str, object] = {
            "status": "exploring",
            "experiment_result": report.text,
            "experiment_summary": submission.experiment_summary,
            "measurements": list(submission.measurements),
            "experiment_commands": resolved_commands,
            "estimated_seconds": resolved_estimate,
            "execution_mode": resolved_exec_mode,
            "topology_key": resolved_topology_key,
            "startup_load_seconds": submission.startup_load_seconds,
            "active_eval_seconds": submission.active_eval_seconds,
            "profile_paths": list(submission.profile_paths),
            "experimenter_name": experimenter_name,
            "experimenter_model": experimenter_model,
            "verified_workspace_fingerprint": verified_fp,
        }
        if duration_seconds is not None and unit_seconds is not None:
            pool_updates["experiment_duration_seconds"] = duration_seconds
            pool_updates["experiment_unit_seconds"] = unit_seconds

        self.workflow.exploration_pool.update(
            eid,
            pool_updates,
            parent_entries=report.parent_record_entries(),
        )
        if eid == BASELINE_ID and any(
            m.status != "failed" and m.value is not None for m in submission.measurements
        ):
            self.workflow.record_baseline_measured_profile_digest()
        elif eid != BASELINE_ID:
            self.deterministic.on_new_reference_condition_observed(submission.measurements)
        if ev := self.item_events.get(eid):
            ev.set()
        self.workflow.publish_agent_states()
        self.notify_queue()
        return submission

    async def publish_report_from_disk_async(
        self,
        exploration_id: str,
        *,
        experimenter_name: str,
        experimenter_model: str | None,
        fallback_started_monotonic: float | None = None,
        retain_active_lease: bool = False,
    ) -> ExperimentReportSubmission:
        """Resolve async interrupted-lease teardown and fingerprint off-loop before `publish_report_from_disk`."""
        settled_mono = time.monotonic()
        settled_epoch = time.time()
        settled_elapsed = round(self.workflow.sample_active_work_clock(), 3)
        eid = exploration_id.strip()
        item, cur_lease, pid_shared, cleanup_shared = self._inspect_settlement_lease_state(
            eid,
            experimenter_name,
        )
        if cur_lease is not None and experimenter_name != AUTO_EVAL_AGENT_NAME:
            has_unshared_pid = cur_lease.pid is not None and not pid_shared
            if cur_lease.interrupted:
                if not cur_lease.cleanup_command and not has_unshared_pid:
                    raise ValueError(
                        f"Hardware lease on `#{eid}` (units={list(cur_lease.units)}) is marked "
                        f"`interrupted=True` ({cur_lease.last_cleanup_status or 'cleanup pending'}); "
                        "verify host cleanup and call `release_interrupted_lease` with a "
                        "`verification_note` before freeing leased units."
                    )
                if cur_lease.cleanup_command and not cleanup_shared:
                    cleanup_item_dir, cleanup_ws_path, cleanup_parent_ws = (
                        resolve_cleanup_item_paths(self.workflow.exploration_pool, eid)
                    )
                    contract = self.deterministic.contract
                    resolved_rung = (
                        contract.resolve_rung(cur_lease.evaluation_mode)
                        if contract is not None
                        else None
                    )
                    cmd_ok, cmd_status, _ = await run_lease_cleanup_command(
                        self.workflow.session_directory,
                        self.workflow.runtime_directory,
                        eid,
                        cur_lease.cleanup_command,
                        reason=f"Experimenter submit_experiment_report ({experimenter_name})",
                        leased_units=cur_lease.units,
                        shared_directory=self.workflow.shared_directory,
                        item_directory=cleanup_item_dir,
                        workspace_path=cleanup_ws_path,
                        parent_workspace_path=cleanup_parent_ws,
                        resident_topology=self.deterministic.resident_topology_by_group.get(
                            ",".join(cur_lease.units)
                        ),
                        evaluation_mode=cur_lease.evaluation_mode,
                        rung_id=resolved_rung.rung_id if resolved_rung is not None else None,
                        evaluation_scope=(
                            contract.scope_for(cur_lease.evaluation_mode)
                            if contract is not None
                            else None
                        ),
                        execution_mode=cur_lease.execution_mode,
                        topology_key=cur_lease.topology_key,
                        milestone_file=contract.milestone_file if contract is not None else None,
                    )
                    if not cmd_ok:
                        cur_lease.interrupted = True
                        cur_lease.last_cleanup_status = cmd_status
                        self.workflow.save_checkpoint()
                        raise ValueError(
                            f"Registered `cleanup_command` on interrupted lease `#{eid}` did not "
                            f"exit 0 ({cmd_status}). Inspect the target host directly and call "
                            "`release_interrupted_lease` (with `run_cleanup_command=False` once "
                            f"verified clean) before releasing units {list(cur_lease.units)}."
                        )
                if (
                    has_unshared_pid
                    and is_pid_alive(cur_lease.pid)
                    and not await terminate_local_pid_tree(cur_lease.pid)
                ):
                    cur_lease.interrupted = True
                    cur_lease.last_cleanup_status = f"local_pid_alive:{cur_lease.pid}"
                    self.workflow.save_checkpoint()
                    raise ValueError(
                        f"Local PID {cur_lease.pid} on interrupted lease `#{eid}` is still alive; "
                        f"terminate it and call `release_interrupted_lease` before releasing units "
                        f"{list(cur_lease.units)}."
                    )
                cur_lease.interrupted = False
                cur_lease.last_cleanup_status = ""
                if not pid_shared:
                    cur_lease.pid = None
            elif has_unshared_pid and is_pid_alive(cur_lease.pid):
                raise ValueError(
                    f"Tracked local PID {cur_lease.pid} on `#{eid}` is still alive; wait for "
                    "benchmark completion or terminate leftover child processes before calling "
                    "`submit_experiment_report`."
                )
        verified_fp = (
            await asyncio.to_thread(compute_workspace_fingerprint, Path(item.code_workspace_path))
            if item.code_workspace_path and Path(item.code_workspace_path).is_dir()
            else item.submitted_workspace_fingerprint
        )
        return self.publish_report_from_disk(
            eid,
            experimenter_name=experimenter_name,
            experimenter_model=experimenter_model,
            verified_workspace_fingerprint=verified_fp,
            settled_at_monotonic=settled_mono,
            settled_at_epoch=settled_epoch,
            settled_at_elapsed=settled_elapsed,
            fallback_started_monotonic=fallback_started_monotonic,
            retain_active_lease=retain_active_lease,
            _prechecked_item=item,
        )

    def record_baseline_reference_measurements(
        self,
        measurements: Sequence[ExperimentMetricResult],
        *,
        summary: str = "",
        experiment_commands: Sequence[str] = (),
        experimenter_name: str,
        experimenter_model: str | None = None,
    ) -> tuple[int, list[str]]:
        """Append or update `status='reference'` fast-screen baselines on `#0` without altering `#0.status` or `valid` metrics."""
        if not self.workflow.has_baseline_item():
            raise ValueError(
                "Baseline `#0` is not registered yet; wait until `#0` exists before recording reference baselines."
            )
        if not measurements:
            raise ValueError(
                "Pass at least one `status='reference'` measurement for baseline `#0`."
            )
        incoming = list(measurements)
        for row in incoming:
            if row.status != "reference" or row.value is None:
                raise ValueError(
                    f"Every measurement in `record_baseline_reference_measurements` must have "
                    f"`status='reference'` and a finite numeric `value` (got condition={row.condition!r}, "
                    f"metric={row.metric!r}, status={row.status!r}, value={row.value!r})."
                )

        item = self.workflow.exploration_pool.get(BASELINE_ID)
        item_dir = self.workflow.exploration_pool.item_directory(BASELINE_ID, item.name)
        local_roots = [item_dir, self.workflow.session_directory]
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            local_roots.append(Path(item.code_workspace_path).resolve())

        clean_commands = [cmd.strip() for cmd in experiment_commands if str(cmd).strip()]
        validation_report = ExperimentReport(
            text=summary.strip() or "Baseline #0 reference calibration",
            summary=summary.strip() or None,
            resources_released=True,
            measurements=incoming,
            experiment_commands=clean_commands,
        )
        validation_report.validate_measurements(
            ancestor_ids=frozenset(),
            local_roots=tuple(local_roots),
            relative_base=item_dir,
        )

        valid_conditions = {m.condition for m in item.measurements if m.status == "valid"}
        merged = list(item.measurements)
        index_by_pair = {(m.condition, m.metric): idx for idx, m in enumerate(merged)}
        touched_conditions: list[str] = []
        for row in incoming:
            pair = (row.condition, row.metric)
            if pair in index_by_pair and merged[index_by_pair[pair]].status == "valid":
                raise ValueError(
                    f"Baseline `#0` already has a canonical `status='valid'` measurement for "
                    f"`{row.condition} / {row.metric}`; `record_baseline_reference_measurements` "
                    "never overwrites `valid` baselines."
                )
            if row.condition in valid_conditions and item.status not in ("mature", "retired"):
                raise ValueError(
                    f"Condition {row.condition!r} carries pending `status='valid'` measurements on "
                    "unsettled `#0`; promote `#0` first or use a distinct `<condition>_screen` name."
                )
            if pair in index_by_pair:
                merged[index_by_pair[pair]] = row
            else:
                index_by_pair[pair] = len(merged)
                merged.append(row)
            if row.condition not in touched_conditions:
                touched_conditions.append(row.condition)

        merged_commands = list(item.experiment_commands)
        for cmd in clean_commands:
            if cmd not in merged_commands:
                merged_commands.append(cmd)

        updates: dict[str, object] = {
            "measurements": merged,
            "experiment_commands": merged_commands,
        }
        if item.measured_at_seconds is not None:
            updates["measured_at_seconds"] = item.measured_at_seconds
        if not item.experimenter_name:
            updates["experimenter_name"] = experimenter_name
            updates["experimenter_model"] = experimenter_model
        if not item.experiment_summary and summary.strip():
            updates["experiment_summary"] = " ".join(summary.split())

        note_lines = [
            f"### Reference Baseline Calibration ({', '.join(f'`{c}`' for c in touched_conditions)})"
        ]
        if summary.strip():
            note_lines.append(summary.strip())
        for row in incoming:
            note_lines.append(
                f"- `{row.condition} / {row.metric}`: {row.value} {row.unit} "
                f"({row.direction} is better; `reference`) — `{row.evidence}`"
            )
        self.workflow.exploration_pool.update(
            BASELINE_ID,
            updates,
            record_entry="\n".join(note_lines),
        )

        report_json = item_dir / EXPERIMENT_REPORT_FILENAME
        try:
            payload = read_json_object(report_json)
            if payload is not None:
                payload["measurements"] = [m.model_dump(mode="json") for m in merged]
                if merged_commands:
                    payload["experiment_commands"] = merged_commands
                write_private_text(report_json, json.dumps(payload, indent=2) + "\n")
        except OSError as error:
            logger.warning("Failed to update baseline report JSON {}: {}", report_json, error)

        self.workflow.request_report_refresh()
        self.workflow.save_checkpoint()
        return len(incoming), touched_conditions

    async def wait_for_due_leases(
        self,
        owned_ids: list[str],
        *,
        agent: ExperimenterAgent | None = None,
        worker_index: int | None = None,
    ) -> None:
        """Sleep at 0 LLM tokens until a tracked lease is due/exited, quota retires `agent`, or free units can run queued items."""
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
                owner=self._resolve_worker_owner_name(worker_index, agent),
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

    def _build_lease_handoff_briefing(self, prior_agent: ExperimenterAgent) -> Turn1Briefing:
        """Build a `Turn1Briefing` preserving in-flight background hardware leases across backend hot-switch."""
        facts = [
            VerifiedFact(
                source=str(self.workflow.runbook_path),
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

    def _set_worker_saved_agent_name(self, worker_index: int, agent_name: str) -> None:
        """Record `agent_name` into `self.saved_agent_names[worker_index]`, extending empty slots as needed."""
        while len(self.saved_agent_names) <= worker_index:
            self.saved_agent_names.append("")
        self.saved_agent_names[worker_index] = agent_name

    async def _retire_worker_agent_if_over_quota(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        preserve_seat: bool = True,
    ) -> bool:
        """Retire idle over-quota `agent` onto its successor seat while keeping running `active_leases` untouched."""
        if not agent.can_retire_if_over_quota():
            return False
        prior_full = agent.get_full_name()
        prior_short = agent.agent_name
        has_owned = any(
            lease.owner == prior_short for lease in self.active_leases.values()
        ) or bool(
            self.owned_lease_ids_for_worker(
                worker_index,
                agent,
                desired_workers=self.desired_worker_count(),
            )
        )
        # Graceful draining: never retire a leased Experimenter on a healthy same-model shrink;
        # keep its KV context intact until active leases settle, retiring only on model removal/exhaustion.
        if (
            has_owned
            and not self.workflow.agent_scheduler.is_agent_model_removed_or_exhausted(agent)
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
            successor_name = await retire_agent_onto_successor_seat(
                agent,
                reason=f"Live backend/model switch from {prior_full}",
                briefing=briefing,
                planned=False,
            )
            if self._live_worker_agents.get(worker_index) is agent:
                self._live_worker_agents.pop(worker_index, None)
            self._set_worker_saved_agent_name(worker_index, successor_name)
            self._transfer_owned_leases(prior_short, successor_name)
            self.workflow.save_checkpoint()
            return True
        if not await agent.retire_if_over_quota():
            return False
        if self._live_worker_agents.get(worker_index) is agent:
            self._live_worker_agents.pop(worker_index, None)
        if (
            worker_index < len(self.saved_agent_names)
            and self.saved_agent_names[worker_index] == prior_short
        ):
            self.saved_agent_names[worker_index] = ""
        self._transfer_owned_leases(prior_short, "")
        return True

    def _capture_worker_settings_pair(
        self,
        agent: ExperimenterAgent,
    ) -> tuple[ModelSettings, AllocationProfileTuple]:
        cfg = agent.agent_runtime.agent_config
        prior_slot = self.workflow.agent_scheduler.active_agents.get(agent)
        settings: ModelSettings = (
            prior_slot[1]
            if prior_slot is not None
            else (canonical_harness_name(cfg.harness), cfg.model, cfg.effort)
        )
        return settings, (agent.specialty, cfg.skills, cfg.knowledge)

    async def _rotate_worker_agent_if_needed(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
    ) -> ExperimenterAgent | None:
        """Retire a watermark-due `ExperimenterAgent` onto `experimenter-N-2`."""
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
            has_owned = any(lease.owner == prior_short for lease in self.active_leases.values())
            pending_acct_switch = not has_owned and agent.needs_boundary_seat_account_switch()
            briefing = self._build_lease_handoff_briefing(agent) if has_owned else None
            successor_name = await retire_agent_onto_successor_seat(
                agent,
                reason=reason,
                briefing=briefing,
            )
            if self._live_worker_agents.get(worker_index) is agent:
                self._live_worker_agents.pop(worker_index, None)
            self._set_worker_saved_agent_name(worker_index, successor_name)
            self._transfer_owned_leases(prior_short, successor_name)
            if pending_acct_switch:
                from forersi.agent_runtimes.account_profiles import bind_member_session_oauth_lease

                await asyncio.to_thread(
                    bind_member_session_oauth_lease,
                    cfg.harness,
                    self.workflow.session_directory,
                    agent.workgroup.workgroup_name,
                    successor_name,
                    default_model=cfg.model,
                    allow_idle_ignition=True,
                )
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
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
        async with self._worker_lock(worker_index):
            group = self.workflow.workgroups.ensure(EXPERIMENTERS_WORKGROUP_NAME)
            await group.reactivate_members(self.workflow)
            active = self._live_worker_agents.get(worker_index, current)
            if (
                active is not None
                and not active.agent_runtime.closed
                and active.state not in (AgentState.RETIRED, AgentState.FAILED)
            ):
                retired = await self._retire_worker_agent_if_over_quota(
                    worker_index,
                    active,
                )
                if not retired:
                    self._live_worker_agents[worker_index] = active
                    return active
            elif active is not None and self._live_worker_agents.get(worker_index) is active:
                self._live_worker_agents.pop(worker_index, None)
            saved_name = self._expected_worker_seat_name(worker_index)
            desired_workers = max(1, self.desired_worker_count())
            has_pending_wait = bool(
                self.owned_lease_ids_for_worker(
                    worker_index,
                    None,
                    desired_workers=desired_workers,
                )
            ) or bool(self.fifo_queue and self.active_leases)
            initial_state = (
                AgentState.WAITING
                if has_pending_wait
                else (AgentState.SLEEPING if park_idle else None)
            )
            pref_entry = self._preferred_worker_settings.get(worker_index)
            created = await self.workflow.agent_scheduler.create_agent(
                agent_class=ExperimenterAgent,
                workgroup=group,
                workflow=self.workflow,
                workspace_id=workspace_id,
                is_entry_agent=False,
                initial_state=initial_state,
                saved_agent_name=saved_name,
                preferred_settings=pref_entry[0] if pref_entry is not None else None,
                preferred_profile=pref_entry[1] if pref_entry is not None else None,
            )
            self._live_worker_agents[worker_index] = created
            self._set_worker_saved_agent_name(worker_index, created.agent_name)
            self._adopt_worker_leases(worker_index, created, desired_workers=desired_workers)
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
            return created

    def _trim_unspawned_over_quota_saved_names(self, desired_workers: int) -> bool:
        """Trim and archive unspawned trailing `saved_agent_names` slots above `desired_workers`."""
        trimmed_any = False
        for w_idx in range(len(self.saved_agent_names) - 1, desired_workers - 1, -1):
            live_on_slot = self._live_worker_agents.get(w_idx)
            if (
                live_on_slot is not None
                and not live_on_slot.agent_runtime.closed
                and not live_on_slot.state.is_terminal
            ):
                continue
            saved_name = self.saved_agent_names[w_idx]
            if not saved_name:
                continue
            if any(lease.owner == saved_name for lease in self.active_leases.values()):
                continue
            self.saved_agent_names[w_idx] = ""
            archive_unspawned_member_retirement(
                self.workflow,
                EXPERIMENTERS_WORKGROUP_NAME,
                saved_name,
            )
            trimmed_any = True
        if trimmed_any:
            while self.saved_agent_names and not self.saved_agent_names[-1]:
                self.saved_agent_names.pop()
        return trimmed_any

    async def rotate_over_quota_idle_agents(self) -> None:
        """Retire all idle over-quota `Experimenter` workers first, then spawn eligible replacements.

        Two-pass ordering retires excess workers (`worker_index >= desired_workers`) before
        highest-index eligible workers so downward quota cuts release scheduler slots without
        needlessly cycling kept workers or blocking before excess workers retire.
        """
        desired_workers = self.desired_worker_count()
        workspace_id = self.workflow.active_pool_workspace_id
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
                self._live_worker_agents.pop(w_idx, None)
                continue
            if not self.workflow.agent_scheduler.is_agent_over_quota(current_agent):
                continue
            if (
                current_agent.foreground_turn_lock.locked()
                or current_agent.agent_runtime.turn_active
            ):
                continue
            has_active_leases = bool(
                self.owned_lease_ids_for_worker(
                    w_idx,
                    current_agent,
                    desired_workers=desired_workers,
                )
            )
            if (
                has_active_leases
                and not self.workflow.agent_scheduler.is_agent_model_removed_or_exhausted(
                    current_agent
                )
            ):
                continue
            async with self._worker_lock(w_idx):
                if self._live_worker_agents.get(w_idx) is not current_agent:
                    continue
                preserve_seat = w_idx < desired_workers
                retired = await self._retire_worker_agent_if_over_quota(
                    w_idx,
                    current_agent,
                    preserve_seat=preserve_seat,
                )
                if retired:
                    retired_any = True
                    if workspace_id is not None and preserve_seat:
                        workers_to_replace.append(w_idx)

        if await asyncio.to_thread(
            self._trim_unspawned_over_quota_saved_names,
            desired_workers,
        ):
            retired_any = True

        if retired_any:
            while self.saved_agent_names and not self.saved_agent_names[-1]:
                self.saved_agent_names.pop()
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()

        # Pass 2: spawn replacements only for eligible workers once all over-quota slots are freed.
        if workspace_id is not None:
            for w_idx in sorted(workers_to_replace):
                if not self.workflow.agent_scheduler.has_healthy_quota((ExperimenterAgent,)):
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
        self.notify_queue()

    async def handle_experimenter_quota_failover(
        self,
        worker_index: int,
        agent: ExperimenterAgent | None,
        error: AgentQuotaExhaustedError,
    ) -> None:
        """Fail over `worker_index` onto backup quota when available, or pause with leases intact."""
        target_agent = (
            error.agent if isinstance(error.agent, ExperimenterAgent) else None
        ) or agent
        prior_short = target_agent.agent_name if target_agent is not None else ""
        prior_full = target_agent.get_full_name() if target_agent is not None else ""
        successor_short = ""
        failover_briefing: Turn1Briefing | None = None
        had_saved_history = False

        async def assign_worker_successor_before_replace() -> None:
            nonlocal successor_short, failover_briefing, had_saved_history
            if target_agent is None:
                return
            has_owned = any(lease.owner == prior_short for lease in self.active_leases.values())
            for w_idx, live in list(self._live_worker_agents.items()):
                if live is target_agent:
                    self._live_worker_agents.pop(w_idx, None)
            had_saved_history, successor_short = await prepare_quota_failover_successor(
                self.workflow,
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
                self._set_worker_saved_agent_name(worker_index, successor_short)
            self._preferred_worker_settings[worker_index] = self._capture_worker_settings_pair(
                target_agent
            )
            if successor_short and successor_short != prior_short:
                self._transfer_owned_leases(prior_short, successor_short)

        live_to_discard = (
            target_agent
            if (
                target_agent is not None
                and target_agent.agent_name in target_agent.workgroup.agents
            )
            else None
        )
        if not await self.workflow.resolve_quota_exhaustion(
            live_to_discard,
            error,
            required_roles=(ExperimenterAgent,),
            before_replace=assign_worker_successor_before_replace,
        ):
            raise error
        if target_agent is not None:
            if had_saved_history:
                await finalize_quota_failover_handoff(
                    self.workflow,
                    target_agent,
                    prior_short=prior_short,
                    prior_full=prior_full,
                    successor_short=successor_short,
                    error=error,
                    briefing=failover_briefing,
                )
            self.notify_queue()
        return None

    # ------------------------------------------------------------------
    # Single-owner 0-token deterministic affinity waves, RW-locked `shared/` seal, & inline screen
    # ------------------------------------------------------------------

    def _adopt_worker_leases(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        desired_workers: int,
    ) -> list[str]:
        owned = self.owned_lease_ids_for_worker(
            worker_index,
            agent,
            desired_workers=desired_workers,
        )
        for adopted_eid in owned:
            if (adopted_lease := self.active_leases.get(adopted_eid)) is not None:
                adopted_lease.owner = agent.agent_name
        return owned

    def _transfer_owned_leases(self, prior_owner: str, new_owner: str) -> None:
        if not prior_owner or prior_owner == new_owner:
            return
        for lease in self.active_leases.values():
            if lease.owner == prior_owner:
                lease.owner = new_owner
        if self.deterministic.contract_owner == prior_owner:
            self.deterministic.contract_owner = new_owner or None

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
        live = self._live_worker_agents.get(worker_index)
        return not self.owned_lease_ids_for_worker(
            worker_index,
            live,
            desired_workers=desired_workers,
        )

    def _find_worker_index_for_agent(
        self,
        agent_name: str,
        desired_workers: int,
    ) -> int | None:
        """Resolve which worker slot (`0 <= idx < desired_workers`) owns `agent_name`."""
        target = agent_name.strip()
        if not target or desired_workers <= 0:
            return None
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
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
            if (
                saved_name == target
                and (group is None or not group.is_member_retired(saved_name))
            ):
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

    def _worker_has_non_interrupted_active_lease(
        self,
        worker_index: int,
        desired_workers: int,
    ) -> bool:
        """Return `True` when `worker_index` holds an active non-interrupted LLM hardware lease."""
        if worker_index in self._workers_in_run_step:
            return True
        live = self._live_worker_agents.get(worker_index)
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
            owner_idx = self._find_worker_index_for_agent(owner_name, desired_workers)
            if owner_idx is not None:
                owner_eligible = (
                    not self._worker_has_non_interrupted_active_lease(owner_idx, desired_workers)
                    if for_fault_repair
                    else self._is_worker_available_for_infra(owner_idx, desired_workers)
                )
                if owner_eligible:
                    return owner_idx
        for idx in range(desired_workers):
            live = self._live_worker_agents.get(idx)
            if (
                live is not None
                and not live.agent_runtime.closed
                and live.state not in (AgentState.RETIRED, AgentState.FAILED)
                and self._is_worker_available_for_infra(idx, desired_workers)
            ):
                return idx
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        for idx in range(min(desired_workers, len(self.saved_agent_names))):
            saved_name = self.saved_agent_names[idx]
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
        is_complete_fn: Any,
        on_dead_before_turn: Any = None,
    ) -> bool:
        if not self._is_live_worker_agent(worker_index, agent):
            if callable(on_dead_before_turn):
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
            self._requeue_unreported_runs_for_owner(agent.agent_name)

    def _is_live_worker_agent(
        self,
        worker_index: int,
        agent: ExperimenterAgent | None,
    ) -> bool:
        """Verify `agent` is still the live bound worker instance before dispatching a turn."""
        if (
            agent is None
            or self._live_worker_agents.get(worker_index) is not agent
            or agent.agent_runtime.closed
            or agent.state in (AgentState.RETIRED, AgentState.FAILED)
        ):
            if agent is not None and self._live_worker_agents.get(worker_index) is agent:
                self._live_worker_agents.pop(worker_index, None)
            return False
        return True

    async def _run_authorized_shared_turn(
        self,
        *,
        worker_index: int,
        agent: ExperimenterAgent,
        prompt: str,
        step_label: str,
        expected_tools: Any = None,
        retry_prompt: str | None = None,
        is_step_complete: Any = None,
        on_local_fault_settle_frontier_id: str | None = None,
        idle_maintenance_mode: Literal["proactive_frontier_infra", "host_maintenance"]
        | None = None,
        idle_preempted_out: list[bool] | None = None,
    ) -> tuple[bool | None, ExperimenterAgent | None]:
        """Run one `STUDY_ENVIRONMENT` or maintenance turn under `authorized_shared_edit_scope`."""
        try:
            async with self.deterministic.authorized_shared_edit_scope(owner_id=agent.agent_name):
                if idle_maintenance_mode is not None:
                    if self.has_claimable_queued_experiment():
                        if idle_preempted_out is not None:
                            idle_preempted_out[0] = True
                        return None, agent
                    self._idle_maintenance_agent = agent
                    self._idle_maintenance_mode = idle_maintenance_mode
                    self._idle_maintenance_preempted = False
                try:
                    if expected_tools is None:
                        await agent.run_unstructured_turn(prompt, step=step_label)
                        return True, agent
                    submitted = await agent.request_submission(
                        prompt,
                        expected_tools,
                        retry_prompt=retry_prompt,
                        is_step_complete=is_step_complete,
                    )
                    return submitted, agent
                finally:
                    if idle_maintenance_mode is not None and self._idle_maintenance_agent is agent:
                        if idle_preempted_out is not None and self._idle_maintenance_preempted:
                            idle_preempted_out[0] = True
                        self._idle_maintenance_agent = None
                        self._idle_maintenance_mode = None
                        self._idle_maintenance_preempted = False
        except (AgentKickedTurnError, AgentTransientTurnError):
            await asyncio.sleep(0.5)
            return None, agent
        except AgentQuotaExhaustedError as quota_err:
            live_ag = agent if self._live_worker_agents.get(worker_index) is agent else None
            next_ag = await self.handle_experimenter_quota_failover(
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
                if self._live_worker_agents.get(worker_index) is agent:
                    self._live_worker_agents.pop(worker_index, None)
                return None, None
            raise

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

    def restore_unreported_standby_wait(self, exploration_id: str) -> None:
        """Roll back pre-released standby timing onto `node_queued_seconds` on report failure."""
        eid = exploration_id.strip()
        unreported = self._completed_unreported_runs.pop(eid, None)
        if unreported is not None and unreported.unsettled_standby_window > 0.0:
            self.node_queued_seconds[eid] = round(
                self.node_queued_seconds.get(eid, 0.0) + unreported.unsettled_standby_window,
                3,
            )
