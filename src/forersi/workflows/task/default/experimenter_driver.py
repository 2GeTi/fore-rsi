# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `ExperimentLeaseTable` and `EXPERIMENTER_STATE_GRAPH` pool driver."""

from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from forersi.reporting import BASELINE_ID
from forersi.reporting.frontier_lineage import rank_mature_frontier_nodes
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentMetricResult,
    ExperimentReport,
    ExperimentReportSubmission,
)
from forersi.workflow_runtimes.metric_comparisons import compute_ancestors_map
from forersi.workflow_runtimes.task_pool_workflow import operator_intent_file_path
from forersi.workflow_runtimes.turn1_briefing import (
    Turn1Briefing,
    VerifiedFact,
    rebind_pending_turn1_briefing,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.turn_errors import (
    AgentKickedTurnError,
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
)
from forersi.workflow_runtimes.working_register import should_replenish_full_principles
from forersi.workflow_runtimes.workspace_provisioning import compute_workspace_fingerprint
from forersi.workflows.principles import resolve_principle_paths

from .checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    EvaluationMode,
    InterruptedRunCheckpoint,
)
from .lease_teardown import is_pid_alive, teardown_owner_experiment_leases
from .state_machine import (
    EXPERIMENTER_STATE_GRAPH,
    ActiveExperimentLease,
    ExperimenterStep,
)
from .tools import ExperimenterAgent

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from .workflow import TaskDefaultWorkflow

__all__ = [
    "ExperimentLeaseTable",
]

ARTIFACTS_DIR_NAME = "artifacts"


class ExperimentLeaseTable:
    """Single natural owner of assignable hardware units, active leases, and the experiment queue."""

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self.workflow = workflow
        self.resource_units: dict[str, str] = {"default": "Shared execution slot"}
        self.active_leases: dict[str, ActiveExperimentLease] = {}
        self.fifo_queue: deque[str] = deque()
        self.queued_modes: dict[str, EvaluationMode] = {}
        self.deferred_until_queue_change: set[str] = set()
        self.item_events: dict[str, asyncio.Event] = {}
        self.queue_wake: asyncio.Event = asyncio.Event()
        self.runbook_ready: bool = False
        self.study_in_progress: bool = False
        self.reference_adoption_resolved: bool = False
        self.last_infra_frontier_id: str | None = None
        self.proactive_infra_ready: bool = False
        self.saved_agent_names: list[str] = []
        self._worker_tasks: dict[int, asyncio.Task[None]] = {}
        self._live_worker_agents: dict[int, ExperimenterAgent] = {}
        self._pending_handoff_by_worker: dict[int, str] = {}
        self._worker_locks: dict[int, asyncio.Lock] = {}
        self._proactive_infra_agent: ExperimenterAgent | None = None
        self._proactive_infra_preempted: bool = False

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

        while not self.workflow.should_stop_execution():
            wake_signal = self.queue_wake
            agent = self._live_worker_agents.get(worker_index, agent)
            if agent is not None and agent.state in (AgentState.RETIRED, AgentState.FAILED):
                agent = None
            max_exp = self.workflow.authorized_experimenter_slots()
            desired_workers = min(max_exp, max(1, len(self.resource_units)))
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
                        retired, _, _ = await self._retire_worker_agent_if_over_quota(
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
                    rev = self.workflow.task.current_task
                    assert rev is not None
                    baseline_item = (
                        self.workflow.exploration_pool.get(BASELINE_ID)
                        if self.workflow.has_baseline_item()
                        else None
                    )
                    study_prompt = self.render_worker_prompt(
                        agent,
                        "experimenter/study_framework.j2",
                        {
                            "task_file": rev.revision_file_path.resolve(),
                            "workspaces_directory": self.workflow.workspaces_directory,
                            "resource_units": dict(self.resource_units),
                            "free_units": self.free_units(),
                            "allocations": {},
                            "refresh_existing": self.workflow.runbook_path.is_file(),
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
                    await agent.request_submission(
                        study_prompt,
                        spec.expected_tool_calls(),
                        retry_prompt=(
                            f"Your visible analysis is already in context: ensure "
                            f"`{self.workflow.runbook_path}` is saved on disk and call "
                            "`complete_environment_study` directly without repeating your prose."
                        ),
                        is_step_complete=self.workflow.runbook_path.is_file,
                    )
                    self.runbook_ready = self.workflow.runbook_path.is_file()
                    self.workflow.explorers.wake_all()
                    EXPERIMENTER_STATE_GRAPH.validate_transition(
                        state, ExperimenterStep.AWAIT_QUEUE
                    )
                    state = ExperimenterStep.AWAIT_QUEUE
                except (AgentKickedTurnError, AgentTransientTurnError):
                    await asyncio.sleep(0.5)
                except AgentQuotaExhaustedError as quota_err:
                    agent = await self.handle_experimenter_quota_failover(agent, quota_err)
                finally:
                    self.study_in_progress = False
                continue

            if state == ExperimenterStep.AWAIT_QUEUE:
                if worker_index > 0 and not self.runbook_ready:
                    await asyncio.sleep(0.2)
                    continue
                if my_leases:
                    EXPERIMENTER_STATE_GRAPH.validate_transition(
                        state, ExperimenterStep.CHECK_EXPERIMENTS
                    )
                    state = ExperimenterStep.CHECK_EXPERIMENTS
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

                has_claimable = self.has_claimable_queued_experiment()
                has_inbox = bool(agent is not None and agent.inbox)
                if agent is not None and self.workflow.agent_scheduler.is_agent_over_quota(agent):
                    if (
                        worker_index < desired_workers
                        and self.workflow.agent_scheduler.has_healthy_quota((ExperimenterAgent,))
                    ):
                        agent = await self.ensure_worker_agent(
                            worker_index,
                            workspace_id,
                            agent,
                            park_idle=True,
                        )
                        has_inbox = bool(agent.inbox)
                    else:
                        await self._retire_worker_agent_if_over_quota(worker_index, agent)
                        agent = None
                        has_inbox = False
                if not has_claimable and not has_inbox:
                    proactive_frontier = (
                        self.resolve_proactive_infra_frontier_item()
                        if (
                            worker_index == 0
                            and self.runbook_ready
                            and not self.study_in_progress
                            and not self.workflow.has_pending_closeout_request()
                            and bool(self.free_units())
                        )
                        else None
                    )
                    if (
                        proactive_frontier is not None
                        and proactive_frontier.exploration_id is not None
                    ):
                        target_frontier_id = proactive_frontier.exploration_id
                        if target_frontier_id != self.last_infra_frontier_id:
                            self.last_infra_frontier_id = target_frontier_id
                            self.proactive_infra_ready = False
                            self.workflow.checkpoint.last_infra_frontier_id = target_frontier_id
                            self.workflow.checkpoint.proactive_infra_ready = False
                    if (
                        proactive_frontier is not None
                        and proactive_frontier.exploration_id is not None
                        and not self.proactive_infra_ready
                    ):
                        target_frontier_id = proactive_frontier.exploration_id
                        EXPERIMENTER_STATE_GRAPH.validate_transition(
                            state, ExperimenterStep.STUDY_ENVIRONMENT
                        )
                        self.study_in_progress = True
                        self._proactive_infra_preempted = False
                        try:
                            agent = await self.ensure_worker_agent(
                                worker_index, workspace_id, agent
                            )
                            if self.has_claimable_queued_experiment() or bool(agent.inbox):
                                continue
                            agent.completed_infra_ready = True
                            self._proactive_infra_agent = agent
                            rev = self.workflow.task.current_task
                            assert rev is not None
                            frontier_dir = self.workflow.exploration_pool.item_directory(
                                target_frontier_id, proactive_frontier.name
                            )
                            infra_prompt = self.render_worker_prompt(
                                agent,
                                "experimenter/study_framework.j2",
                                {
                                    "maintenance_mode": "proactive_frontier_infra",
                                    "task_file": rev.revision_file_path.resolve(),
                                    "resource_units": dict(self.resource_units),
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
                                },
                            )
                            spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.STUDY_ENVIRONMENT)
                            await agent.request_submission(
                                infra_prompt,
                                spec.expected_tool_calls(),
                                retry_prompt=(
                                    f"Your visible infrastructure analysis is already in context: "
                                    f"save `{self.workflow.runbook_path}` and call "
                                    "`complete_environment_study` directly without repeating prose."
                                ),
                            )
                            infra_settled = not self._proactive_infra_preempted and bool(
                                agent.completed_infra_ready
                            )
                            self.last_infra_frontier_id = target_frontier_id
                            self.proactive_infra_ready = infra_settled
                            self.workflow.checkpoint.last_infra_frontier_id = target_frontier_id
                            self.workflow.checkpoint.proactive_infra_ready = infra_settled
                            self.workflow.save_checkpoint()
                            EXPERIMENTER_STATE_GRAPH.validate_transition(
                                ExperimenterStep.STUDY_ENVIRONMENT,
                                ExperimenterStep.AWAIT_QUEUE,
                            )
                            agent = await self._rotate_worker_agent_if_needed(worker_index, agent)
                        except (AgentKickedTurnError, AgentTransientTurnError):
                            await asyncio.sleep(0.5)
                        except AgentQuotaExhaustedError as quota_err:
                            agent = await self.handle_experimenter_quota_failover(agent, quota_err)
                        finally:
                            self._proactive_infra_agent = None
                            self._proactive_infra_preempted = False
                            self.study_in_progress = False
                        continue

                    await self.workflow.wait_for_first_signal(
                        wake_signal.wait(),
                        self.workflow.stop_requested.wait(),
                        self.workflow.task.wait_for_stop(),
                    )
                    continue

                if has_inbox and not has_claimable and agent is not None:
                    rev = self.workflow.task.current_task
                    assert rev is not None
                    maint_prompt = self.render_worker_prompt(
                        agent,
                        "experimenter/study_framework.j2",
                        {
                            "maintenance_mode": "inbox_request",
                            "task_file": rev.revision_file_path.resolve(),
                            "resource_units": dict(self.resource_units),
                            "free_units": self.free_units(),
                            "allocations": {
                                eid: list(lease.units) for eid, lease in self.active_leases.items()
                            },
                        },
                    )
                    try:
                        await agent.run_unstructured_turn(
                            maint_prompt,
                            step="host_maintenance",
                        )
                    except (AgentKickedTurnError, AgentTransientTurnError):
                        await asyncio.sleep(0.5)
                    except AgentQuotaExhaustedError as quota_err:
                        agent = await self.handle_experimenter_quota_failover(agent, quota_err)
                    continue

                EXPERIMENTER_STATE_GRAPH.validate_transition(state, ExperimenterStep.RUN_EXPERIMENT)
                state = ExperimenterStep.RUN_EXPERIMENT
                continue

            agent = await self.ensure_worker_agent(worker_index, workspace_id, agent)
            for adopted_eid in self.owned_lease_ids_for_worker(
                worker_index,
                agent,
                desired_workers=desired_workers,
            ):
                if (adopted_lease := self.active_leases.get(adopted_eid)) is not None:
                    adopted_lease.owner = agent.agent_name
            rev = self.workflow.task.current_task
            assert rev is not None
            agent.settled_in_turn.clear()
            agent.tracked_in_turn.clear()

            try:
                if state == ExperimenterStep.RUN_EXPERIMENT:
                    direct_id: str | None = None
                    if self.fifo_queue and self.fifo_queue[0] == BASELINE_ID and self.free_units():
                        with suppress(ValueError):
                            self.claim_units(
                                BASELINE_ID,
                                owner=agent.agent_name,
                                resource_ids=None,
                                experimenter_model=agent.agent_runtime.agent_config.model,
                            )
                            direct_id = BASELINE_ID
                            self.workflow.save_checkpoint()

                    menu_ids = self._ordered_queued_ids(exclude_deferred=True)
                    if direct_id is None and not menu_ids:
                        EXPERIMENTER_STATE_GRAPH.validate_transition(
                            state, ExperimenterStep.AWAIT_QUEUE
                        )
                        state = ExperimenterStep.AWAIT_QUEUE
                        continue

                    owned_active = [
                        self.build_item_prompt_entry(eid)
                        for eid, lease in self.active_leases.items()
                        if lease.owner == agent.agent_name and eid != direct_id
                    ]
                    peer_active_runs = [
                        self.build_item_prompt_entry(eid)
                        for eid, lease in self.active_leases.items()
                        if lease.owner and lease.owner != agent.agent_name
                    ]
                    common_ctx: dict[str, Any] = {
                        "task_file": rev.revision_file_path.resolve(),
                        "inventory": dict(self.resource_units),
                        "free_units": self.free_units(),
                        "allocations": {
                            eid: {"owner": lease.owner, "units": list(lease.units)}
                            for eid, lease in self.active_leases.items()
                        },
                        "active_experiments": owned_active,
                        "peer_active_experiments": peer_active_runs,
                        "queued_experiments": menu_ids,
                        "comparison_catalog": self.workflow.comparison_catalog_summary(),
                        "tool": "submit_experiment_report",
                        "track_tool": "track_experiment",
                        "claim_tool": "claim_experiment",
                        "return_tool": "return_queued_experiment",
                        "release_tool": "release_interrupted_lease",
                    }
                    if direct_id is not None:
                        run_prompt = self.render_worker_prompt(
                            agent,
                            "experimenter/run_experiment.j2",
                            {
                                **common_ctx,
                                "menu_mode": False,
                                "assigned_entries": [self.build_item_prompt_entry(direct_id)],
                                "node_spend": None,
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
                                "menu_entries": [
                                    self.build_item_prompt_entry(eid) for eid in menu_ids
                                ],
                                "assigned_entries": [],
                            },
                        )

                    spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.RUN_EXPERIMENT)
                    agent.run_turn_started_monotonic = time.monotonic()
                    try:
                        await agent.request_submission(
                            run_prompt,
                            spec.expected_tool_calls(),
                            retry_prompt=(
                                "Your visible analysis is already in context: call "
                                "`submit_experiment_report`, `track_experiment`, "
                                "`return_queued_experiment`, or `release_interrupted_lease` directly "
                                "now without repeating your prose."
                            ),
                        )
                    finally:
                        agent.run_turn_started_monotonic = None
                else:
                    owned_ids = self.owned_lease_ids_for_worker(
                        worker_index,
                        agent,
                        desired_workers=desired_workers,
                    )
                    if not owned_ids:
                        state = ExperimenterStep.AWAIT_QUEUE
                        continue
                    await self.wait_for_due_leases(owned_ids, agent=agent)
                    if self.workflow.should_stop_execution():
                        return
                    agent = await self.ensure_worker_agent(
                        worker_index,
                        workspace_id,
                        self._live_worker_agents.get(worker_index, agent),
                    )
                    for adopted_eid in self.owned_lease_ids_for_worker(
                        worker_index,
                        agent,
                        desired_workers=desired_workers,
                    ):
                        if (adopted_lease := self.active_leases.get(adopted_eid)) is not None:
                            adopted_lease.owner = agent.agent_name
                    owned_ids = self.owned_lease_ids_for_worker(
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
                        if self.has_claimable_queued_experiment():
                            EXPERIMENTER_STATE_GRAPH.validate_transition(
                                state, ExperimenterStep.RUN_EXPERIMENT
                            )
                            state = ExperimenterStep.RUN_EXPERIMENT
                            continue
                        if agent.inbox:
                            maint_prompt = self.render_worker_prompt(
                                agent,
                                "experimenter/study_framework.j2",
                                {
                                    "maintenance_mode": "inbox_request",
                                    "task_file": rev.revision_file_path.resolve(),
                                    "resource_units": dict(self.resource_units),
                                    "free_units": self.free_units(),
                                    "allocations": {
                                        eid: list(lease.units)
                                        for eid, lease in self.active_leases.items()
                                    },
                                },
                            )
                            await agent.run_unstructured_turn(
                                maint_prompt,
                                step="host_maintenance",
                            )
                            agent = await self._rotate_worker_agent_if_needed(worker_index, agent)
                        continue
                    due_runs = [self.build_item_prompt_entry(eid) for eid in due_ids]
                    other_active_runs = [
                        self.build_item_prompt_entry(eid)
                        for eid in live_owned_ids
                        if eid not in due_ids
                    ]
                    your_resources = {
                        uid: self.active_leases[eid].unit_descriptions.get(
                            uid,
                            self.resource_units.get(uid, "Withdrawn unit (host unknown)"),
                        )
                        for eid in live_owned_ids
                        for uid in self.active_leases[eid].units
                    }
                    peer_active = [
                        self.build_item_prompt_entry(eid)
                        for eid, lease in self.active_leases.items()
                        if lease.owner and lease.owner != agent.agent_name
                    ]
                    check_prompt = self.render_worker_prompt(
                        agent,
                        "experimenter/check_experiments.j2",
                        {
                            "task_file": rev.revision_file_path.resolve(),
                            "your_resources": your_resources,
                            "free_units": self.free_units(),
                            "allocations": {
                                eid: {"owner": lease.owner, "units": list(lease.units)}
                                for eid, lease in self.active_leases.items()
                            },
                            "due_runs": due_runs,
                            "other_active_runs": other_active_runs,
                            "peer_active_experiments": peer_active,
                            "queued_experiments": self._ordered_queued_ids(),
                            "comparison_catalog": self.workflow.comparison_catalog_summary(),
                            "tool": "submit_experiment_report",
                            "track_tool": "track_experiment",
                            "return_tool": "return_queued_experiment",
                            "release_tool": "release_interrupted_lease",
                        },
                    )
                    spec = EXPERIMENTER_STATE_GRAPH.get(ExperimenterStep.CHECK_EXPERIMENTS)
                    await agent.request_submission(
                        check_prompt,
                        spec.expected_tool_calls(),
                        retry_prompt=(
                            "Your visible analysis is already in context: call "
                            "`submit_experiment_report`, `track_experiment`, "
                            "`return_queued_experiment`, or `release_interrupted_lease` for your "
                            "due run(s) directly now without repeating your prose."
                        ),
                    )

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
                await teardown_owner_experiment_leases(
                    self,
                    agent.agent_name,
                    reason=f"Experimenter {agent.agent_name} kicked and respawned",
                    requeue=True,
                )
                state = ExperimenterStep.AWAIT_QUEUE
            except AgentTransientTurnError:
                await asyncio.sleep(1.0)
            except AgentQuotaExhaustedError as quota_err:
                agent = await self.handle_experimenter_quota_failover(agent, quota_err)
                state = ExperimenterStep.AWAIT_QUEUE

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

    def is_lease_due(self, exploration_id: str, *, now: float | None = None) -> bool:
        """Return `True` when `exploration_id`'s tracked PID exited or its check timer elapsed."""
        lease = self.active_leases.get(exploration_id)
        if lease is None:
            return False
        if lease.pid is not None and not is_pid_alive(lease.pid):
            return True
        current = time.monotonic() if now is None else now
        return lease.due_at_monotonic <= current

    def has_claimable_queued_experiment(self) -> bool:
        """Return `True` when a non-deferred `queued_for_experiment` item fits in `self.free_units()`."""
        free_count = len(self.free_units())
        if free_count <= 0 or not self.fifo_queue:
            return False
        total_units = max(1, len(self.resource_units))
        for eid in list(self.fifo_queue):
            if eid in self.deferred_until_queue_change:
                continue
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "queued_for_experiment":
                    needed = max(1, min(int(item.required_units or 1), total_units))
                    if free_count >= needed:
                        return True
        return False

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
                started_at_epoch=lease.started_at_epoch,
                experiment_commands=list(lease.experiment_commands),
                estimated_seconds=lease.estimated_seconds,
            )
            for eid, lease in self.active_leases.items()
        }

    def snapshot_agent_names(self) -> list[str]:
        """Return active/saved `Experimenter` member names for `checkpoint.json`."""
        group = self.workflow.workgroups.workgroups_by_name.get(EXPERIMENTERS_WORKGROUP_NAME)
        if group is None:
            return list(self.saved_agent_names)
        names = [m.agent_name for m in group.members_of_role(ExperimenterAgent)]
        return names or list(self.saved_agent_names)

    def build_item_prompt_entry(self, eid: str) -> dict[str, Any]:
        """Build template dictionary for one queued or leased experiment item."""
        item = self.workflow.exploration_pool.get(eid)
        item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
        lease = self.active_leases.get(eid)
        return {
            "exploration_id": eid,
            "name": item.name,
            "exploration_item": item,
            "ancestor_ids": list(item.parent_exploration_ids),
            "code_workspace_path": item.code_workspace_path,
            "exploration_record_path": item_dir / item.exploration_record_path,
            "artifacts_directory": item_dir / ARTIFACTS_DIR_NAME,
            "report_path": item_dir / EXPERIMENT_REPORT_FILENAME,
            "report_markdown_path": item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME,
            "leased_units": list(lease.units) if lease is not None else [],
            "units": list(lease.units) if lease is not None else [],
            "resource_grant": ", ".join(lease.units) if lease is not None else "menu_claim",
            "evaluation_mode": (
                lease.evaluation_mode if lease is not None else self.queued_modes.get(eid, "full")
            ),
            "requested_direction": False,
            "warm_free_units": self.free_units(),
            "coalescing_capacity": False,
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

    def _ordered_queued_ids(self, *, exclude_deferred: bool = False) -> list[str]:
        """Return `queued_for_experiment` IDs with `evaluation_mode=='screen'` stably prioritized first."""
        eligible: list[str] = []
        for eid in list(self.fifo_queue):
            if exclude_deferred and eid in self.deferred_until_queue_change:
                continue
            with suppress(FileNotFoundError):
                if self.workflow.exploration_pool.get(eid).status == "queued_for_experiment":
                    eligible.append(eid)
        return sorted(
            eligible,
            key=lambda eid: (
                0 if eid == BASELINE_ID else (1 if self.queued_modes.get(eid) == "screen" else 2)
            ),
        )

    def snapshot_status_for_agent(self, agent_name: str) -> dict[str, object]:
        """Return structured status for `list_experiments` MCP tool calls."""
        queued_entries = []
        for eid in self._ordered_queued_ids():
            with suppress(FileNotFoundError):
                entry = self.build_item_prompt_entry(eid)
                queued_entries.append(
                    {
                        "exploration_id": eid,
                        "name": entry["name"],
                        "required_units": entry["exploration_item"].required_units,
                        "code_workspace_path": str(entry["code_workspace_path"] or ""),
                        "exploration_record_path": str(entry["exploration_record_path"]),
                        "evaluation_mode": entry["evaluation_mode"],
                    }
                )
        active_entries = []
        for eid, lease in list(self.active_leases.items()):
            if lease.owner == agent_name or not lease.owner:
                with suppress(FileNotFoundError):
                    entry = self.build_item_prompt_entry(eid)
                    active_entries.append(
                        {
                            "exploration_id": eid,
                            "name": entry["name"],
                            "leased_units": list(lease.units),
                            "pid": lease.pid,
                            "pid_running": entry["pid_running"],
                            "cleanup_command": lease.cleanup_command,
                            "interrupted": lease.interrupted,
                            "last_cleanup_status": lease.last_cleanup_status,
                            "code_workspace_path": str(entry["code_workspace_path"] or ""),
                            "artifacts_directory": str(entry["artifacts_directory"]),
                            "exploration_record_path": str(entry["exploration_record_path"]),
                            "report_path": str(entry["report_path"]),
                            "report_markdown_path": str(entry["report_markdown_path"]),
                        }
                    )
        return {
            "free_resources": self.free_units(),
            "resource_inventory": dict(self.resource_units),
            "queued_items": queued_entries,
            "active_runs": active_entries,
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
        compacted_now = agent.reanchor_due
        enriched = dict(context)
        enriched.setdefault("member_specialty", agent.specialty)
        enriched.setdefault("mounted_skills", agent.mounted_skills())
        enriched.setdefault("compaction_reanchor_due", compacted_now)
        enriched.setdefault(
            "principle_reanchor_paths",
            [
                str(operator_intent_file_path(self.workflow.session_directory)),
                *(str(p) for p in resolve_principle_paths(("eval", "oversight", "code_style"))),
            ],
        )
        enriched.setdefault(
            "replenish_full_principles",
            should_replenish_full_principles(
                turn_index=len(self.workflow.exploration_pool.list()) + 1,
                compacted=compacted_now,
            ),
        )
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
        return merge_prompts([user_hdr, body])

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
        for worker_idx in range(max(0, int(max_workers))):
            existing = self._worker_tasks.get(worker_idx)
            if existing is None or existing.done():
                self._worker_tasks[worker_idx] = self.workflow.spawn_pool_worker_task(
                    self.run_experimenter_worker(worker_idx, workspace_id)
                )

    def clear_worker_tasks(self) -> None:
        """Clear tracked `run_experimenter_worker` handles when `run_workflow` tears down."""
        self._worker_tasks.clear()
        self._live_worker_agents.clear()
        self._pending_handoff_by_worker.clear()

    def mark_proactive_infra_dirty(self) -> None:
        """Re-allow idle `proactive_frontier_infra` iteration after new messages, steers, or revisions."""
        if self.proactive_infra_ready or self.workflow.checkpoint.proactive_infra_ready:
            self.proactive_infra_ready = False
            self.workflow.checkpoint.proactive_infra_ready = False
        self.notify_queue()

    def restore_from_checkpoint(self) -> None:
        """Reconstruct `fifo_queue`, `active_leases`, `resource_units`, and `runbook_ready` on resume."""
        self.runbook_ready = self.workflow.runbook_path.is_file()
        self.reference_adoption_resolved = self.workflow.has_baseline_item()
        self.last_infra_frontier_id = self.workflow.checkpoint.last_infra_frontier_id
        self.proactive_infra_ready = bool(
            self.last_infra_frontier_id and self.workflow.checkpoint.proactive_infra_ready
        )
        self.saved_agent_names = list(self.workflow.checkpoint.experimenter_pool_agents)
        self.sync_units_from_revision()
        for eid, saved in self.workflow.checkpoint.interrupted_runs.items():
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "experimenting" or saved.interrupted:
                    restored_epoch = (
                        float(saved.started_at_epoch)
                        if saved.started_at_epoch is not None and saved.started_at_epoch > 0.0
                        else None
                    )
                    restored_mono = (
                        time.monotonic() - max(0.0, time.time() - restored_epoch)
                        if restored_epoch is not None
                        else None
                    )
                    self.active_leases[eid] = ActiveExperimentLease(
                        item_id=eid,
                        owner=saved.owner or "",
                        units=tuple(saved.units),
                        unit_descriptions={
                            uid: (
                                saved.unit_descriptions[uid]
                                if uid in saved.unit_descriptions
                                else self.resource_units[uid]
                            )
                            for uid in saved.units
                            if uid in saved.unit_descriptions or uid in self.resource_units
                        },
                        evaluation_mode=saved.evaluation_mode or "full",
                        pid=saved.pid,
                        note=saved.note,
                        cleanup_command=saved.cleanup_command,
                        interrupted=bool(saved.interrupted),
                        last_cleanup_status=saved.last_cleanup_status,
                        due_at_monotonic=0.0,
                        started_at_monotonic=restored_mono,
                        started_at_epoch=restored_epoch,
                        experiment_commands=tuple(saved.experiment_commands),
                        estimated_seconds=saved.estimated_seconds,
                    )
        for item in self.workflow.exploration_pool.list():
            eid = item.exploration_id
            if not eid:
                continue
            if (
                item.status == "queued_for_experiment"
                and eid not in self.fifo_queue
                and eid not in self.active_leases
            ):
                if eid == BASELINE_ID:
                    self.fifo_queue.appendleft(eid)
                else:
                    self.fifo_queue.append(eid)
            elif item.status == "experimenting" and eid not in self.active_leases:
                self.workflow.exploration_pool.update(eid, status="queued_for_experiment")
                self.fifo_queue.appendleft(eid)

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

    def enqueue_experiment(
        self,
        exploration_id: str,
        *,
        evaluation_mode: EvaluationMode = "full",
    ) -> None:
        """Add `exploration_id` to the measurement queue (`#0` and `screen` probes prioritized)."""
        eid = exploration_id.strip()
        self.deferred_until_queue_change.discard(eid)
        self.queued_modes[eid] = evaluation_mode
        event = self.item_events.setdefault(eid, asyncio.Event())
        event.clear()
        if eid not in self.fifo_queue and eid not in self.active_leases:
            if eid == BASELINE_ID:
                self.fifo_queue.appendleft(eid)
            else:
                self.fifo_queue.append(eid)
        self.workflow.publish_agent_states()
        self.notify_queue()
        infra_agent = self._proactive_infra_agent
        if (
            infra_agent is not None
            and not self._proactive_infra_preempted
            and not self.workflow.should_stop_execution()
        ):
            self._proactive_infra_preempted = True
            with suppress(RuntimeError):
                asyncio.get_running_loop()
                self.workflow.subflow_tasks.create_task(
                    self._preempt_proactive_infra_for_queued_candidate(infra_agent, eid)
                )

    async def _preempt_proactive_infra_for_queued_candidate(
        self,
        agent: ExperimenterAgent,
        exploration_id: str,
    ) -> None:
        """Steer an in-flight `proactive_frontier_infra` turn to release locks and evaluate `exploration_id`."""
        await agent.preempt_and_steer(
            f"Formal experiment candidate `#{exploration_id}` just entered the measurement queue. "
            f"Wrap up your current atomic `shared/` write immediately, release any temporary "
            f"hardware lock or diagnostic probe, update `{self.workflow.runbook_path}`, and call "
            "`complete_environment_study` right away so candidate evaluation starts without delay.",
            sender="workflow",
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

    def claim_units(
        self,
        exploration_id: str,
        *,
        owner: str,
        resource_ids: list[str] | None,
        note: str = "",
        experimenter_model: str | None = None,
    ) -> ActiveExperimentLease:
        """Atomically lease free hardware units onto `exploration_id` for `owner`."""
        eid = exploration_id.strip()
        requested: list[str] = []
        if resource_ids:
            requested = [str(u).strip() for u in resource_ids]
            if any(not u for u in requested) or len(set(requested)) != len(requested):
                raise ValueError("Explicit `resource_ids` must be non-empty and distinct.")

        available = self.free_units()
        if existing := self.active_leases.get(eid):
            if existing.owner != owner:
                raise ValueError(f"Item `#{eid}` is already leased by `{existing.owner}`.")
            if not requested or tuple(requested) == existing.units:
                return existing
            unknown = [
                u for u in requested if u not in self.resource_units and u not in existing.units
            ]
            if unknown:
                raise ValueError(
                    f"Unknown resource unit ID(s) {unknown} "
                    f"(configured units: {list(self.resource_units)})."
                )
            extra_units = [u for u in requested if u not in existing.units]
            busy = [u for u in extra_units if u not in available]
            if busy:
                raise ValueError(
                    f"Requested unit(s) {busy} are currently leased (free: {available})."
                )
            if extra_units:
                existing.units = (*existing.units, *extra_units)
                for uid in extra_units:
                    existing.unit_descriptions[uid] = self.resource_units[uid]
                self.workflow.publish_agent_states()
            return existing

        item = self.workflow.exploration_pool.get(eid)
        if item.status not in ("queued_for_experiment", "experimenting"):
            raise ValueError(f"Item `#{eid}` is `{item.status}`, not `queued_for_experiment`.")

        needed = max(1, min(int(item.required_units or 1), len(self.resource_units)))
        if requested:
            unknown = [u for u in requested if u not in self.resource_units]
            if unknown:
                raise ValueError(
                    f"Unknown resource unit ID(s) {unknown} "
                    f"(configured units: {list(self.resource_units)})."
                )
            busy = [u for u in requested if u not in available]
            if busy:
                raise ValueError(
                    f"Requested unit(s) {busy} are currently leased (free: {available})."
                )
            chosen_units = tuple(requested)
        else:
            if len(available) < needed:
                raise ValueError(
                    f"Need {needed} free unit(s) for `#{eid}`, only {len(available)} free."
                )
            chosen_units = tuple(available[:needed])

        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        self.deferred_until_queue_change.discard(eid)
        mode = self.queued_modes.get(eid, "full")
        now_mono = time.monotonic()
        now_epoch = time.time()
        lease = ActiveExperimentLease(
            item_id=eid,
            owner=owner,
            units=chosen_units,
            unit_descriptions={uid: self.resource_units[uid] for uid in chosen_units},
            evaluation_mode=mode,
            note=note,
            due_at_monotonic=now_mono + 15.0,
            started_at_monotonic=now_mono,
            started_at_epoch=now_epoch,
        )
        self.active_leases[eid] = lease
        self.workflow.exploration_pool.update(
            eid,
            status="experimenting",
            experimenter_name=owner,
            experimenter_model=experimenter_model,
        )
        self.workflow.publish_agent_states()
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
        had_lease = self.active_leases.pop(eid, None) is not None
        if had_lease:
            self.deferred_until_queue_change.clear()
        if deferred:
            self.deferred_until_queue_change.add(eid)
        if requeue:
            with suppress(FileNotFoundError):
                item = self.workflow.exploration_pool.get(eid)
                if item.status == "experimenting":
                    self.workflow.exploration_pool.update(eid, status="queued_for_experiment")
                if eid not in self.fifo_queue:
                    self.fifo_queue.append(eid)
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
        self.active_leases.pop(eid, None)
        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        self.queued_modes.pop(eid, None)
        self.deferred_until_queue_change.clear()
        if retire:
            self.workflow.exploration_pool.update(
                eid,
                status="retired",
                branch_stop_reason=reason,
            )
        else:
            self.workflow.exploration_pool.update(
                eid,
                status="exploring",
                experiment_summary=f"Bounced before measurement: {reason}",
            )
        if ev := self.item_events.get(eid):
            ev.set()
        self.workflow.publish_agent_states()
        self.notify_queue()

    def publish_report_from_disk(
        self,
        exploration_id: str,
        *,
        experimenter_name: str,
        experimenter_model: str | None,
        verified_workspace_fingerprint: str | None = None,
        settled_at_monotonic: float | None = None,
        settled_at_epoch: float | None = None,
        fallback_started_monotonic: float | None = None,
    ) -> ExperimentReportSubmission:
        """Validate `<item_dir>/experiment_report.json` + `.md`, update `ExplorationPool`, and free lease."""
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
        item_dir = self.workflow.exploration_pool.item_directory(eid, item.name)
        report_json = item_dir / EXPERIMENT_REPORT_FILENAME
        report_md = item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME
        if not report_json.is_file():
            raise ValueError(f"Write `{report_json}` before calling `submit_experiment_report`.")
        if not report_md.is_file():
            raise ValueError(f"Write `{report_md}` before calling `submit_experiment_report`.")

        raw_payload = json.loads(report_json.read_text(encoding="utf-8"))
        submission = ExperimentReportSubmission.model_validate(raw_payload)
        if submission.exploration_id.strip() != eid:
            raise ValueError(
                f"`experiment_report.json` exploration_id {submission.exploration_id!r} mismatches {eid!r}."
            )
        report = submission.report_for(eid, report_markdown_path=report_md)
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
        lease = self.active_leases.pop(eid, None)
        if eid in self.fifo_queue:
            self.fifo_queue.remove(eid)
        self.queued_modes.pop(eid, None)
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
        resolved_estimate = (
            submission.estimated_seconds
            if submission.estimated_seconds is not None
            else (
                lease.estimated_seconds
                if lease is not None and lease.estimated_seconds is not None
                else item.estimated_seconds
            )
        )
        duration_seconds: int | None = None
        leased_unit_count = max(1, int(item.required_units or 1))
        if lease is not None:
            duration_seconds = lease.measured_duration_seconds(
                now_monotonic=end_mono,
                now_epoch=end_epoch,
            )
            if lease.units:
                leased_unit_count = max(1, len(lease.units))
        elif fallback_started_monotonic is not None:
            raw_span = max(0.0, end_mono - fallback_started_monotonic)
            duration_seconds = max(1, round(raw_span)) if raw_span > 0.0 else 0
            leased_unit_count = max(
                1,
                min(int(item.required_units or 1), max(1, len(self.resource_units))),
            )

        pool_updates: dict[str, object] = {
            "status": "exploring",
            "experiment_result": str(report_json),
            "experiment_summary": submission.experiment_summary,
            "measurements": list(submission.measurements),
            "experiment_commands": resolved_commands,
            "estimated_seconds": resolved_estimate,
            "experimenter_name": experimenter_name,
            "experimenter_model": experimenter_model,
            "verified_workspace_fingerprint": verified_fp,
        }
        if duration_seconds is not None:
            pool_updates["experiment_duration_seconds"] = duration_seconds
            pool_updates["experiment_unit_seconds"] = duration_seconds * leased_unit_count

        self.workflow.exploration_pool.update(
            eid,
            pool_updates,
            parent_entries=report.parent_record_entries(),
        )
        if eid == BASELINE_ID and any(
            m.status != "failed" and m.value is not None for m in submission.measurements
        ):
            self.workflow.record_baseline_measured_profile_digest()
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
    ) -> ExperimentReportSubmission:
        """Compute workspace fingerprint off the event loop before committing `publish_report_from_disk`."""
        settled_mono = time.monotonic()
        settled_epoch = time.time()
        eid = exploration_id.strip()
        item = self.workflow.exploration_pool.get(eid)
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
            fallback_started_monotonic=fallback_started_monotonic,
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
        if report_json.is_file():
            with suppress(OSError, ValueError):
                payload = json.loads(report_json.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    payload["measurements"] = [m.model_dump(mode="json") for m in merged]
                    if merged_commands:
                        payload["experiment_commands"] = merged_commands
                    write_private_text(report_json, json.dumps(payload, indent=2) + "\n")

        self.workflow.request_report_refresh()
        self.workflow.save_checkpoint()
        return len(incoming), touched_conditions

    async def wait_for_due_leases(
        self,
        owned_ids: list[str],
        *,
        agent: ExperimenterAgent | None = None,
    ) -> None:
        """Sleep at 0 LLM tokens until a tracked lease is due/exited, an inbox/steer arrives, or a queued item can claim free units."""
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
                agent.inbox
                or agent.state in (AgentState.RETIRED, AgentState.FAILED)
                or self.workflow.agent_scheduler.is_agent_over_quota(agent)
            ):
                return
            if self.has_claimable_queued_experiment():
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

    async def _retire_worker_agent_if_over_quota(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
        *,
        preserve_seat: bool = True,
    ) -> tuple[bool, str | None, str | None]:
        """Retire idle over-quota `agent` while keeping its running `active_leases` untouched."""
        has_owned = any(lease.owner == agent.agent_name for lease in self.active_leases.values())
        briefing = self._build_lease_handoff_briefing(agent) if has_owned else None
        prior_full = agent.get_full_name()
        prior_short = agent.agent_name
        if not await agent.retire_if_over_quota():
            return False, None, None
        if self._live_worker_agents.get(worker_index) is agent:
            self._live_worker_agents.pop(worker_index, None)
        if (
            worker_index < len(self.saved_agent_names)
            and self.saved_agent_names[worker_index] == prior_short
        ):
            self.saved_agent_names[worker_index] = (
                agent.workgroup.allocate_successor_member_name(prior_short) if preserve_seat else ""
            )
        for lease in self.active_leases.values():
            if lease.owner == prior_short:
                lease.owner = ""
        handoff_member: str | None = None
        if briefing is not None:
            write_pending_turn1_briefing(
                self.workflow.workflow_runtime_directory,
                prior_full,
                kind="boundary",
                reason=f"Live backend/model switch from {prior_full}",
                role=agent.role_name,
                slot_reserved=True,
                briefing=briefing,
            )
            handoff_member = prior_full
            self._pending_handoff_by_worker[worker_index] = prior_full
        return True, prior_short, handoff_member

    async def _rotate_worker_agent_if_needed(
        self,
        worker_index: int,
        agent: ExperimenterAgent,
    ) -> ExperimenterAgent | None:
        """Retire a watermark-degraded `ExperimenterAgent` into `RETIRED` and advance its seat (`experimenter-N-2`)."""
        from forersi.workflow_runtimes.turn1_briefing import (
            check_boundary_rotation_due,
            retire_agent_onto_successor_seat,
        )

        reason = check_boundary_rotation_due(agent)
        if reason is None:
            return agent
        async with self._worker_lock(worker_index):
            if agent.state in (AgentState.RETIRED, AgentState.FAILED):
                return None
            prior_short = agent.agent_name
            has_owned = any(lease.owner == prior_short for lease in self.active_leases.values())
            briefing = self._build_lease_handoff_briefing(agent) if has_owned else None
            successor_name = await retire_agent_onto_successor_seat(
                agent,
                reason=reason,
                briefing=briefing,
            )
            if self._live_worker_agents.get(worker_index) is agent:
                self._live_worker_agents.pop(worker_index, None)
            if worker_index < len(self.saved_agent_names):
                self.saved_agent_names[worker_index] = successor_name
            else:
                while len(self.saved_agent_names) < worker_index:
                    self.saved_agent_names.append("")
                self.saved_agent_names.append(successor_name)
            for lease in self.active_leases.values():
                if lease.owner == prior_short:
                    lease.owner = successor_name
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
            handoff_from: str | None = None
            if active is not None and active.state not in (AgentState.RETIRED, AgentState.FAILED):
                retired, _, handoff_from = await self._retire_worker_agent_if_over_quota(
                    worker_index,
                    active,
                )
                if not retired:
                    self._live_worker_agents[worker_index] = active
                    return active
            pending_handoff = self._pending_handoff_by_worker.pop(worker_index, None)
            if handoff_from is None:
                handoff_from = pending_handoff
            saved_name = (
                self.saved_agent_names[worker_index]
                if (
                    worker_index < len(self.saved_agent_names)
                    and self.saved_agent_names[worker_index]
                )
                else None
            )
            max_exp = self.workflow.authorized_experimenter_slots()
            desired_workers = min(max_exp, max(1, len(self.resource_units))) if max_exp > 0 else 1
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
            created = await self.workflow.agent_scheduler.create_agent(
                agent_class=ExperimenterAgent,
                workgroup=group,
                workflow=self.workflow,
                workspace_id=workspace_id,
                is_entry_agent=False,
                initial_state=initial_state,
                saved_agent_name=saved_name,
            )
            self._live_worker_agents[worker_index] = created
            if worker_index < len(self.saved_agent_names):
                self.saved_agent_names[worker_index] = created.agent_name
            else:
                while len(self.saved_agent_names) < worker_index:
                    self.saved_agent_names.append("")
                self.saved_agent_names.append(created.agent_name)
            for adopted_eid in self.owned_lease_ids_for_worker(
                worker_index,
                created,
                desired_workers=desired_workers,
            ):
                if (adopted_lease := self.active_leases.get(adopted_eid)) is not None:
                    adopted_lease.owner = created.agent_name
            if handoff_from:
                rebind_pending_turn1_briefing(
                    self.workflow.workflow_runtime_directory,
                    handoff_from,
                    created.get_full_name(),
                )
            self.workflow.save_checkpoint()
            self.workflow.publish_agent_states()
            return created

    async def rotate_over_quota_idle_agents(self) -> None:
        """Retire all idle over-quota `Experimenter` workers first, then spawn eligible replacements.

        Two-pass ordering retires excess workers (`worker_index >= desired_workers`) before
        highest-index eligible workers so downward quota cuts release scheduler slots without
        needlessly cycling kept workers or blocking before excess workers retire.
        """
        max_exp = self.workflow.authorized_experimenter_slots()
        desired_workers = min(max_exp, max(1, len(self.resource_units))) if max_exp > 0 else 0
        workspace_id = self.workflow.active_pool_workspace_id
        workers_to_replace: list[int] = []
        retired_any = False

        # Pass 1: retire excess workers first, then highest-index eligible over-quota workers.
        ordered_workers = sorted(
            self._live_worker_agents.items(),
            key=lambda pair: (pair[0] < desired_workers, -pair[0]),
        )
        for w_idx, current_agent in ordered_workers:
            if current_agent.state in (AgentState.RETIRED, AgentState.FAILED):
                self._live_worker_agents.pop(w_idx, None)
                continue
            if not self.workflow.agent_scheduler.is_agent_over_quota(current_agent):
                continue
            if (
                current_agent.foreground_turn_lock.locked()
                or current_agent.agent_runtime.turn_active
            ):
                continue
            async with self._worker_lock(w_idx):
                if self._live_worker_agents.get(w_idx) is not current_agent:
                    continue
                preserve_seat = w_idx < desired_workers
                retired, _, _ = await self._retire_worker_agent_if_over_quota(
                    w_idx,
                    current_agent,
                    preserve_seat=preserve_seat,
                )
                if retired:
                    retired_any = True
                    if workspace_id is not None and preserve_seat:
                        workers_to_replace.append(w_idx)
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
                await self.ensure_worker_agent(
                    w_idx,
                    workspace_id,
                    None,
                    park_idle=True,
                )
        self.notify_queue()

    async def handle_experimenter_quota_failover(
        self,
        agent: ExperimenterAgent | None,
        error: AgentQuotaExhaustedError,
    ) -> None:
        """Fail over onto backup quota when available, or pause `agent` in place with its leases intact."""

        def handoff_leases_before_replace() -> None:
            if agent is None:
                return
            prior_full = agent.get_full_name()
            prior_short = agent.agent_name
            has_owned = any(lease.owner == prior_short for lease in self.active_leases.values())
            briefing = self._build_lease_handoff_briefing(agent) if has_owned else None
            matched_worker_idx: int | None = None
            for w_idx, live in list(self._live_worker_agents.items()):
                if live is agent:
                    matched_worker_idx = w_idx
                    self._live_worker_agents.pop(w_idx, None)
                    if (
                        w_idx < len(self.saved_agent_names)
                        and self.saved_agent_names[w_idx] == prior_short
                    ):
                        self.saved_agent_names[w_idx] = (
                            agent.workgroup.allocate_successor_member_name(prior_short)
                        )
            for lease in self.active_leases.values():
                if lease.owner == prior_short:
                    lease.owner = ""
            if briefing is not None:
                write_pending_turn1_briefing(
                    self.workflow.workflow_runtime_directory,
                    prior_full,
                    kind="boundary",
                    reason=f"Quota failover from {prior_full}: {error}",
                    role=agent.role_name,
                    slot_reserved=True,
                    briefing=briefing,
                )
                self._pending_handoff_by_worker[
                    0 if matched_worker_idx is None else matched_worker_idx
                ] = prior_full

        if not await self.workflow.resolve_quota_exhaustion(
            agent,
            error,
            required_roles=(ExperimenterAgent,),
            before_replace=handoff_leases_before_replace,
        ):
            raise error
        if agent is not None:
            self.notify_queue()
        return None
