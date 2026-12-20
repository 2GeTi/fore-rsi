# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Clean-slate `TaskDefaultWorkflow` uniting declarative small-step state graphs, Stigmergy, and overlays.

Preserves 100% of the public Custom Workflow SDK (`docs/workflows.md`), SQLite/JSON storage schemas,
`Work progress` TUI `team_graph_metadata()`, `forersi run/attach/standby/resume/stop/--reference`,
and `<session>/runtime/.workflow-switch` with `<1ms` automatic fault rollback while replacing
~18,700 lines of fragmented patch glue with single-owner drivers.
"""

from __future__ import annotations

import asyncio
import json
import math
import traceback
import weakref
from collections import deque
from collections.abc import Callable, Collection, Coroutine, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

from jinja2 import TemplateError
from jinja2 import meta as jinja_meta
from jinja2 import nodes as jinja_nodes
from loguru import logger

from forersi.agent_runtimes.tool_mcp import AgentTool
from forersi.config import WorkflowConfig
from forersi.reporting import (
    BASELINE_ID,
    comparable_groups,
    comparison_baseline,
    group_measurements,
)
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import (
    build_prompt_environment,
    render_prompt_from_dirs,
)
from forersi.workflow_runtimes import HandoffSection
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.base_agent import (
    AgentState,
    AgentTurnError,
    BaseAgent,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.experiment_report import ExperimentReport
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationPool,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.loader import (
    append_workflow_transition_history,
    archive_prior_session_workflow,
    evict_dynamic_workflow_package,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_location import (
    rebase_session_internal_path,
    resolve_archived_workflow_source,
)
from forersi.workflow_runtimes.session_snapshots import snapshot_active_workflow_overlay
from forersi.workflow_runtimes.task import Task, TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    TaskPoolWorkflow,
    append_decision_ledger_entry,
    decision_ledger_file_path,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.task_state import read_task_budgets
from forersi.workflow_runtimes.turn1_briefing import (
    DeadEndAutopsy,
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
)
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.workspace_patches import (
    archive_retired_workspace,
    reclaim_retired_workspaces,
)
from forersi.workflows.sidecar.checker import PROMPTS_DIR as SIDECAR_CHECKER_PROMPTS_DIR
from forersi.workflows.sidecar.checker.attach import AttachedCheckerSidecar
from forersi.workflows.sidecar.watchdog import PROMPTS_DIR as SIDECAR_WATCHDOG_PROMPTS_DIR
from forersi.workflows.sidecar.watchdog.attach import run_attached_watchdog_sidecar

from . import KNOWLEDGE_BASE_DIR, PROMPTS_DIR
from .checkpoint import (
    EXPERIMENTERS_WORKGROUP_NAME,
    EXPLORERS_WORKGROUP_NAME,
    EvaluationMode,
    NextAction,
    TaskDefaultWorkflowCheckpoint,
    load_checkpoint,
    save_checkpoint,
)
from .experimenter_driver import ExperimentLeaseTable
from .explorer_driver import IMPASSE_RESTUDY_STREAK, ExplorerPoolDriver
from .state_machine import ExplorerSlot, ExplorerStep
from .tools import CoordinatorAgent, ExperimenterAgent, ExplorerAgent

__all__ = [
    "HOT_SWITCH_INCOMPATIBLE_OVERRIDES",
    "TaskDefaultWorkflow",
    "WorkflowOverlay",
    "find_hot_switch_incompatible_overrides",
]

WORKFLOW_SWITCH_REQUEST_NAME = ".workflow-switch"
ACTIVE_WORKFLOW_STATE_NAME = "active_workflow.json"
MAX_OVERLAY_FALLBACK_STACK = 3
HOT_SWITCH_INCOMPATIBLE_OVERRIDES: tuple[str, ...] = (
    "__init__",
    "agent_roles",
    "extra_subflow_workers",
)
OVERLAY_HOOK_RUNTIME_ERRORS = (
    ArithmeticError,
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
)


@dataclass(frozen=True, slots=True)
class WorkflowOverlay:
    """Isolated candidate workflow directory hot-mounted onto a live `TaskDefaultWorkflow` session."""

    package_dir: Path
    workflow_cls: type[TaskDefaultWorkflow]
    delegate: TaskDefaultWorkflow
    prompts_dirs: tuple[Path, ...]
    knowledge_base_dirs: tuple[Path, ...]


def find_hot_switch_incompatible_overrides(workflow_class: type[BaseWorkflow]) -> list[str]:
    """Return structural class attributes overridden by candidate code that break `hot_switch` parity."""
    found: list[str] = []
    for cls in workflow_class.__mro__:
        if (
            cls is BaseWorkflow
            or cls is object
            or cls.__module__.startswith(("forersi.workflows.", "forersi.workflow_runtimes."))
        ):
            break
        for attr_name in HOT_SWITCH_INCOMPATIBLE_OVERRIDES:
            if attr_name in cls.__dict__ and attr_name not in found:
                found.append(attr_name)
    return found


def collect_optional_include_templates(parsed_ast: jinja_nodes.Template) -> set[str]:
    """Collect static template names marked `ignore missing` across `{% include %}` AST nodes."""
    optional_names: set[str] = set()
    for node in parsed_ast.find_all(jinja_nodes.Include):
        if not getattr(node, "ignore_missing", False):
            continue
        target = node.template
        if isinstance(target, jinja_nodes.Const) and isinstance(target.value, str):
            optional_names.add(target.value)
        elif isinstance(target, (jinja_nodes.List, jinja_nodes.Tuple)):
            for item in target.items:
                if isinstance(item, jinja_nodes.Const) and isinstance(item.value, str):
                    optional_names.add(item.value)
    return optional_names


def normalize_team_role_allocations(
    raw_roles: object,
    *,
    allowed_roles: Collection[str],
    required_role_names: Sequence[str],
) -> dict[str, list[AgentAllocation]]:
    """Validate and normalize a `Mapping[str, Sequence[AgentAllocation]]` from `effective_team_roles`."""
    if not isinstance(raw_roles, Mapping):
        raise TypeError(
            f"effective_team_roles must return a Mapping, got {type(raw_roles).__name__}."
        )
    normalized: dict[str, list[AgentAllocation]] = {}
    for role_name, raw_allocs in raw_roles.items():
        if not isinstance(role_name, str) or role_name == CoordinatorAgent.role_name:
            continue
        if role_name not in allowed_roles:
            raise ValueError(f"Unknown role {role_name!r} in effective_team_roles.")
        if isinstance(raw_allocs, (str, bytes)) or not isinstance(raw_allocs, Sequence):
            raise TypeError(f"effective_team_roles[{role_name!r}] must be a Sequence.")
        parsed_list = [
            item
            if isinstance(item, AgentAllocation)
            else AgentAllocation.model_validate(dict(item))
            for item in raw_allocs
        ]
        normalized[role_name] = parsed_list
    for req_role_name in required_role_names:
        allocs = normalized.get(req_role_name, ())
        if not any(a.quota == "unlimited" or a.quota > 0 for a in allocs):
            raise ValueError(
                f"effective_team_roles must retain nonzero quota for {req_role_name!r}."
            )
    return normalized


class TaskDefaultWorkflow(TaskPoolWorkflow):
    """Task-layer workflow driven by declarative multi-branch small-step state graphs and Stigmergy."""

    workflow_name = "task-default"
    TARGET_PROFILE_FILENAME: ClassVar[str] = "target_profile.md"
    RUNBOOK_FILENAME: ClassVar[str] = "experiment_runbook.md"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_BASE_DIR,)
    explorer_quota_cap: int | None = None
    companion_role_names: ClassVar[frozenset[str]] = frozenset({"Checker", "Watchdog"})
    required_team_role_names: ClassVar[tuple[str, ...]] = ("Explorer", "Checker")

    exploration_roles = (ExplorerAgent,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        ExplorerAgent.role_name: ExplorerAgent,
        ExperimenterAgent.role_name: ExperimenterAgent,
    }

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        self.node_overlays: dict[str, WorkflowOverlay | None] = {}
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.target_profile_path = (self.shared_directory / self.TARGET_PROFILE_FILENAME).resolve()
        self.runbook_path = (self.shared_directory / self.RUNBOOK_FILENAME).resolve()
        self.reference_profile_needs_refresh = False
        self.reference_runbook_needs_refresh = False
        self.checkpoint = TaskDefaultWorkflowCheckpoint()
        self.coordinator: CoordinatorAgent | None = None

        self.base_prompts_dirs = tuple(
            dict.fromkeys(
                Path(p).resolve()
                for cls in type(self).__mro__
                if issubclass(cls, TaskDefaultWorkflow)
                and cls.__module__.startswith("forersi.workflows.")
                for p in getattr(cls, "prompts_dirs", ())
            )
        ) or (PROMPTS_DIR.resolve(),)
        self.base_knowledge_roots = tuple(
            dict.fromkeys(
                Path(p).resolve()
                for cls in type(self).__mro__
                if issubclass(cls, TaskDefaultWorkflow)
                and cls.__module__.startswith("forersi.workflows.")
                for p in getattr(cls, "knowledge_base_dirs", ())
            )
        ) or tuple(Path(p).resolve() for p in self.knowledge_base_dirs)

        self.explorer_quota_cap: int | None = type(self).explorer_quota_cap
        self.host_workflow: TaskDefaultWorkflow = self
        self.active_overlay: WorkflowOverlay | None = None
        self.overlay_fallback_stack: list[WorkflowOverlay] = []
        self.rolled_back_overlays: weakref.WeakSet[type[TaskDefaultWorkflow]] = weakref.WeakSet()
        self.syncing_overlay_team = False
        self.overlay_resync_task: asyncio.Task[None] | None = None

        self.watchdog_wake = asyncio.Event()
        self.watchdog_wake_reasons: list[str] = []
        self.watchdog_accountability_queue: list[tuple[str, str]] = []
        self.watchdog_sidecar_running = False

        self.checker_sidecar = AttachedCheckerSidecar(
            self,
            parent_prompts_getter=self.active_prompts_dirs,
            validate_conclusion_fn=lambda item, adopted, publish, summary: (
                self.validate_conclusion_submission(
                    item,
                    action="start_new_round",
                    analysis_summary=summary,
                    adopted_conditions=adopted,
                    publish=publish,
                )
            ),
        )
        self.experiments = ExperimentLeaseTable(self)
        self.explorers = ExplorerPoolDriver(self)

    # ------------------------------------------------------------------
    # Lifecycle, recovery, TUI `team_graph_metadata`, and checkpointing
    # ------------------------------------------------------------------

    @classmethod
    def validate_saved_session(cls, session_directory: Path) -> None:
        """Verify base session stores and `TaskDefaultWorkflowCheckpoint` compatibility."""
        super().validate_saved_session(session_directory)
        try:
            load_checkpoint(session_directory)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(
                f"Session {session_directory.name!r} uses an incompatible or corrupted saved format "
                f"({error}); delete it with 'forersi delete --session {session_directory.name}'."
            ) from error

    @classmethod
    def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize an already-paused session offline from `forersi stop` or the UI."""
        task = Task(session_directory, auto_start_clock=False)
        if task.current_task is None:
            return
        stop = task.record_operator_stop(reason.strip())
        pool = ExplorationPool(
            session_directory,
            elapsed_clock=lambda: task.elapsed_seconds,
        )
        pool.clear_open_active_work_spans()
        for item in pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                pool.update(
                    item.exploration_id,
                    status="retired",
                    branch_stop_reason=stop.reason,
                )
        ckpt = load_checkpoint(session_directory)
        ckpt.interrupted_runs.clear()
        ckpt.pending_agent_inboxes.clear()
        save_checkpoint(session_directory, ckpt)
        cls.finalize_stopped_pool_artifacts(
            session_directory,
            pool,
            task.current_task.task_submission.goal,
            stop.reason,
        )

    def should_stop_execution(self) -> bool:
        """Return `True` when shutdown, operator pause, or a terminal `TaskStop` has latched."""
        return self.shutting_down or self.stop_requested.is_set() or self.task.should_stop

    def has_baseline_item(self) -> bool:
        """Return `True` when `#0` exists in `ExplorationPool`."""
        try:
            self.exploration_pool.get(BASELINE_ID)
            return True
        except FileNotFoundError:
            return False

    def has_target_profile(self) -> bool:
        """Return `True` when `shared/target_profile.md` exists and is non-empty."""
        return self.target_profile_path.is_file() and self.target_profile_path.stat().st_size > 0

    def has_experiment_runbook(self) -> bool:
        """Return `True` when `shared/experiment_runbook.md` exists and is non-empty."""
        return self.runbook_path.is_file() and self.runbook_path.stat().st_size > 0

    def has_team_experimenter(self) -> bool:
        """Return `True` when `Experimenter` holds active quota in the current `TaskRevision`."""
        rev = self.task.current_task
        if rev is None:
            return True
        eff = self.effective_team_roles(rev.task_submission.agent_team.roles)
        return any(a.quota != 0 for a in eff.get(ExperimenterAgent.role_name, ()))

    def authorized_explorer_slots(self) -> int:
        """Return the operator-authorized maximum concurrent `Explorer` count (`>= 1`)."""
        raw_cap = self.agent_scheduler.max_role_slots(ExplorerAgent)
        cap = 4 if raw_cap is None else max(1, int(raw_cap))
        if self.explorer_quota_cap is not None:
            cap = min(cap, max(1, int(self.explorer_quota_cap)))
        return cap

    def authorized_experimenter_slots(self) -> int:
        """Return the operator-authorized maximum concurrent `Experimenter` count."""
        if not self.has_team_experimenter():
            return 0
        raw_cap = self.agent_scheduler.max_concurrent_role(ExperimenterAgent)
        return (
            max(1, len(self.experiments.resource_units))
            if raw_cap == "unlimited"
            else max(1, int(raw_cap))
        )

    def remaining_budget_ratio(self) -> float | None:
        """Return the tightest remaining `(time, token, cost)` ratio in `[0.0, 1.0]`, or `None` if unbounded."""
        budgets = read_task_budgets(self.session_directory)
        ratios: list[float] = []
        if budgets.time_budget and budgets.time_budget > 0:
            ratios.append(max(0.0, 1.0 - (self.task.elapsed_seconds / float(budgets.time_budget))))
        if budgets.token_budget and budgets.token_budget > 0:
            ratios.append(max(0.0, 1.0 - (self.task.used_tokens / float(budgets.token_budget))))
        if budgets.cost_budget and budgets.cost_budget > 0:
            ratios.append(max(0.0, 1.0 - (self.task.used_cost_usd / float(budgets.cost_budget))))
        return min(ratios) if ratios else None

    def wake_explorers(self) -> None:
        """Wake sleeping or dynamically parked `ExplorerSlot` workers."""
        self.explorers.wake_all()

    def live_selecting_focuses(self) -> tuple[str, ...]:
        """Expose live direction-selection focuses to `report.md` and `frontier_brief.md`."""
        return self.explorers.live_focuses()

    def paused_checkpoint_members(self) -> set[tuple[str, str]]:
        """Return `(workgroup, agent)` identities active when paused for `standby` pane mounting."""
        if self.prior_state == WorkflowState.COMPLETED:
            return set()
        paused: set[tuple[str, str]] = set()
        if self.checkpoint.coordinator_name:
            paused.add((self.config.GLOBAL_WORKGROUP_NAME, self.checkpoint.coordinator_name))
        for slot in self.checkpoint.explorer_pool_slots:
            if not slot.dormant:
                paused.add((EXPLORERS_WORKGROUP_NAME, slot.explorer_name))
        for exp_name in self.checkpoint.experimenter_pool_agents:
            paused.add((EXPERIMENTERS_WORKGROUP_NAME, exp_name))
        return paused

    def team_graph_metadata(self) -> dict[str, object]:
        """Publish live topology, slot scaling, and hardware queues for `Work progress -> Agent team`."""
        items = self.exploration_pool.list()
        queued_ids = [
            it.exploration_id
            for it in items
            if it.exploration_id and it.status == "queued_for_experiment"
        ]
        pending_conclusions = [
            it.exploration_id
            for it in items
            if it.exploration_id and it.status == "pending_confirmation"
        ]
        authors = {
            it.exploration_id: it.explorer_name
            for it in items
            if it.exploration_id and it.explorer_name
        }
        desired = self.explorers.desired_active_slots() if self.task.current_task else 0
        max_auth = self.authorized_explorer_slots() if self.task.current_task else 0
        active_explorers = sum(
            1
            for s in self.explorers.slots
            if s.agent is not None and s.agent.state == AgentState.RUNNING
        )
        return {
            "explorer_slots": [active_explorers, max_auth],
            "pending_explorer_slots": max(0, desired - len(self.explorers.slots)),
            "queued_experiment_ids": queued_ids,
            "pending_conclusion_ids": pending_conclusions,
            "experiment_authors": authors,
            "authored_workgroups": [EXPLORERS_WORKGROUP_NAME],
            "control_pools": ["watchdogs", "checkers"],
        }

    def save_checkpoint(self) -> None:
        """Atomically persist `<session>/runtime/workflow/checkpoint.json`."""
        if self.standby or self.storage_abandoned:
            return
        self.task.flush_elapsed()
        retired_records: dict[str, list[str]] = {
            name: list(paths) for name, paths in self.checkpoint.retired_records.items()
        }
        for group in self.workgroups.values():
            for name, paths in group.retired_records.items():
                if paths:
                    retired_records[name] = list(
                        dict.fromkeys((*retired_records.get(name, ()), *(str(p) for p in paths)))
                    )
        self.checkpoint = self.checkpoint.model_copy(
            update={
                "agent_name_counters": dict(self.agent_scheduler.agent_name_counters),
                "coordinator_name": self.workgroups.global_workgroup.saved_agent_names.get(
                    CoordinatorAgent.role_name,
                    self.checkpoint.coordinator_name,
                ),
                "experimenter_pool_agents": self.experiments.snapshot_agent_names(),
                "explorer_pool_slots": self.explorers.snapshot_slot_checkpoints(),
                "interrupted_runs": self.experiments.snapshot_interrupted_runs(),
                "pending_agent_inboxes": self.workgroups.snapshot_pending_inboxes(),
                "retired_records": retired_records,
            }
        )
        save_checkpoint(self.session_directory, self.checkpoint)

    def restore_saved_state(self) -> None:
        """Restore `checkpoint.json`, member counters, retired transcripts, and subflow drivers."""
        self.checkpoint = load_checkpoint(self.session_directory)
        self.agent_scheduler.agent_name_counters.update(self.checkpoint.agent_name_counters)
        if self.checkpoint.coordinator_name:
            self.workgroups.global_workgroup.saved_agent_names[CoordinatorAgent.role_name] = (
                self.checkpoint.coordinator_name
            )
        for member_name, paths in self.checkpoint.retired_records.items():
            wg_name, sep, _ = member_name.partition("/")
            group = (
                self.workgroups.global_workgroup
                if not sep or wg_name == self.config.GLOBAL_WORKGROUP_NAME
                else self.workgroups.ensure(wg_name)
            )
            group.retired_records[member_name] = tuple(
                Path(rebase_session_internal_path(p, self.session_directory)) for p in paths
            )
        self.workgroups.restore_pending_inboxes(self.checkpoint.pending_agent_inboxes)
        if self.has_baseline_item():
            with suppress(FileNotFoundError):
                if self.exploration_pool.get(BASELINE_ID).status == "mature":
                    self.checkpoint.baseline_settled = True
        self.restore_pinned_node_overlays()
        self.experiments.restore_from_checkpoint()
        self.explorers.restore_from_checkpoint()

    async def run(self, workspace_id: str) -> WorkflowState:
        """Execute `BaseWorkflow.run`, pausing resumably on recoverable faults, and flush `report.md`."""
        paused_by_fault = False
        try:
            try:
                return await super().run(workspace_id)
            except* AgentTurnError as faults:
                recoverable = first_recoverable_fault(faults)
                if recoverable is None and self.task.current_task is None:
                    raise
                first_fault = recoverable or faults.exceptions[0]
                if not self.stop_reason:
                    self.stop_reason = str(first_fault)
                self.report_outcome = self.report_outcome or self.stop_reason
                logger.error("Workflow paused on runtime/quota fault: {}", first_fault)
                paused_by_fault = True
                self.save_checkpoint()
        finally:
            if paused_by_fault:
                self.publish_agent_states(paused_all=True)
            if not self.standby and not self.storage_abandoned:
                if self.task.current_task is not None:
                    await self.publish_task_report(
                        outcome=self.report_outcome
                        or (self.task.recorded_stop.reason if self.task.recorded_stop else None)
                        or self.stop_reason
                    )
                else:
                    self.flush_usage(
                        active_seconds=self.task.elapsed_seconds,
                        items=self.exploration_pool.list(),
                    )
        return WorkflowState.STOPPED

    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Coordinate startup intake, standby/resume, dynamic worker pools, and attached sidecars."""
        if self.resume or self.standby:
            self.restore_saved_state()
            if self.task.current_task is not None and not self.subworkflow_reparse_task:
                await self.apply_saved_task_quotas(self.task.current_task)

        needs_operator_update = (
            bool(workspace_id)
            and self.subworkflow_pane_prefix is None
            and self.resume
            and not self.standby
            and (self.task.recorded_stop is not None or self.prior_state == WorkflowState.COMPLETED)
        )
        self.can_clear_task_stop = bool(self.resume or self.standby)

        coordinator = await self.start_coordinator_or_standby(
            CoordinatorAgent,
            workspace_id,
            saved_coordinator_name=self.checkpoint.coordinator_name,
        )
        if self.resume and (self.standby or not needs_operator_update):
            coordinator.inbox = [
                e
                for e in coordinator.inbox
                if not str(e.get("message", "")).startswith("[Session recovery]")
            ]
            coordinator.add_to_inbox(self.build_resume_notice(needs_operator_update))

        self.subflow_tasks.create_task(self.watch_stop_requests())
        self.subflow_tasks.create_task(self.watch_resume_requests())
        self.subflow_tasks.create_task(self.watch_workflow_switches())
        self.subflow_tasks.create_task(self.publish_task_reports())
        receive_task_worker = self.subflow_tasks.create_task(coordinator.receive_task())
        if not self.standby and needs_operator_update:
            self.subflow_tasks.create_task(self.prompt_coordinator_for_resume_decision())

        if (
            not self.standby
            and not needs_operator_update
            and (
                (self.task.current_task is not None and not self.subworkflow_reparse_task)
                or self.config.task is not None
            )
        ):
            await self.activate_from_coordinator()

        await self.wait_until_active()
        if self.shutting_down or self.stop_requested.is_set():
            if not self.was_activated and self.prior_state is not None:
                return cast("Literal[WorkflowState.STOPPED] | None", self.prior_state)
            return WorkflowState.STOPPED

        if self.subworkflow_reparse_task:
            stop_task = asyncio.create_task(self.stop_requested.wait())
            try:
                await asyncio.wait(
                    {receive_task_worker, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                stop_task.cancel()
                await asyncio.gather(stop_task, return_exceptions=True)
            if receive_task_worker.done() and not receive_task_worker.cancelled():
                if (err := receive_task_worker.exception()) is not None:
                    raise err
                self.subworkflow_reparse_task = False

        revision = self.task.current_task or await self.task.wait_for_revision()
        if revision is None or self.shutting_down or self.stop_requested.is_set():
            return WorkflowState.STOPPED

        self.was_activated = True
        self.can_clear_task_stop = False
        self.experiments.sync_units_from_revision()
        self.task.start_clock()
        self.save_checkpoint()
        self.request_report_refresh()

        max_explorers = max(self.authorized_explorer_slots(), len(self.explorers.slots), 1)
        self.explorers.ensure_slot_capacity(max_explorers)
        max_experimenters = self.authorized_experimenter_slots()

        pool_tasks: list[asyncio.Task[Any]] = [
            asyncio.create_task(self.explorers.run_slot_loop(slot, workspace_id))
            for slot in self.explorers.slots
        ]
        for exp_idx in range(max_experimenters):
            pool_tasks.append(
                asyncio.create_task(self.experiments.run_experimenter_worker(exp_idx, workspace_id))
            )
        pool_tasks.append(asyncio.create_task(run_attached_watchdog_sidecar(self)))
        for extra_coro in self.extra_subflow_workers(workspace_id, revision):
            pool_tasks.append(asyncio.create_task(extra_coro))

        stop_waiter = asyncio.create_task(
            self.wait_for_first_signal(
                self.task.wait_for_stop(),
                self.stop_requested.wait(),
            )
        )
        try:
            done, _ = await asyncio.wait(
                {*pool_tasks, stop_waiter},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for finished in done:
                if (
                    finished is not stop_waiter
                    and not finished.cancelled()
                    and (worker_err := finished.exception()) is not None
                ):
                    raise worker_err
        finally:
            stop_waiter.cancel()
            for t in pool_tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(stop_waiter, *pool_tasks, return_exceptions=True)
            await self.checker_sidecar.close()

        return self.finalize_run_outcome()

    def finalize_run_outcome(self) -> Literal[WorkflowState.STOPPED] | None:
        """Settle terminal stop vs resumable pause vs natural completion on exit."""
        task_stop = self.task.recorded_stop
        if task_stop is None:
            self.save_checkpoint()
            self.report_outcome = (
                self.operator_pause_reason
                or "Workflow paused before completion. Run `forersi resume` to continue."
            )
            return WorkflowState.STOPPED

        if task_stop.is_budget_limit:
            self.save_checkpoint()
            self.report_outcome = task_stop.reason
            return WorkflowState.STOPPED

        reason = task_stop.reason
        self.experiments.active_leases.clear()
        self.experiments.fifo_queue.clear()
        for item in self.exploration_pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                baseline_ok = item.exploration_id == BASELINE_ID and (
                    not item.experiment_spec or any(m.status == "valid" for m in item.measurements)
                )
                self.exploration_pool.update(
                    item.exploration_id,
                    status="mature" if baseline_ok else "retired",
                    branch_stop_reason=reason,
                )
        self.workgroups.clear_pending_inboxes()
        reclaim_retired_workspaces(
            self.exploration_pool,
            self.workspaces_directory,
            shared_cache=self.shared_cache,
        )
        self.save_checkpoint()
        self.report_outcome = f"{reason}\n\n{task_stop.evidence}" if task_stop.evidence else reason
        return WorkflowState.STOPPED if task_stop.cause == "operator" else None

    async def close_workflow(self) -> None:
        """Close `Task` submission intake and drain background overlay resync tasks."""
        self.task.close_submissions()
        if self.overlay_resync_task is not None and not self.overlay_resync_task.done():
            self.overlay_resync_task.cancel()
            await asyncio.gather(self.overlay_resync_task, return_exceptions=True)
        self.overlay_resync_task = None

    async def on_coordinator_task_revised(
        self,
        previous: TaskRevision,
        current: TaskRevision,
    ) -> None:
        """Sync units, grow slots if authorized quota expanded, and steer healthy in-flight workers."""
        self.experiments.sync_units_from_revision()
        new_max = self.authorized_explorer_slots()
        self.explorers.ensure_slot_capacity(new_max)
        await self.checker_sidecar.sync_with_parent(current)
        if not self.same_task_requirements(previous, current):
            intent_path = operator_intent_file_path(self.session_directory)
            notice = (
                f"Task charter updated to revision #{current.revision_number}; "
                f"re-read `{current.revision_file_path.resolve()}` and `{intent_path}`."
            )
            for slot in self.explorers.slots:
                if slot.agent is not None and slot.agent.state == AgentState.RUNNING:
                    await slot.agent.preempt_and_steer(notice, sender="coordinator")
        self.wake_explorers()
        self.experiments.notify_queue()

    # ------------------------------------------------------------------
    # Candidate retirement, impasse tracking, Turn-1 briefing & Watchdog hooks
    # ------------------------------------------------------------------

    def settle_retired_candidate(
        self,
        slot: ExplorerSlot,
        item: ExplorationItem,
        *,
        reason: str,
        continue_as_parent: bool = False,
    ) -> None:
        """Settle `item` as `retired`, archive its diff, and update impasse restudy counters."""
        eid = item.exploration_id
        assert eid is not None
        patch_path = self.exploration_pool.item_file(eid, "workspace.patch", name=item.name)
        if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
            with suppress(Exception):
                archive_retired_workspace(Path(item.code_workspace_path), patch_path)
        self.exploration_pool.update(
            eid,
            status="retired",
            branch_stop_reason=reason,
            analysis_summary=reason,
        )
        append_decision_ledger_entry(
            self.session_directory,
            candidate_id=eid,
            title=item.name,
            outcome="retired",
            rationale=reason,
        )
        slot.active_item_id = None
        slot.continuation_parent_id = eid if continue_as_parent else None
        slot.pending_conclusion = None
        slot.prose_fix_used = False
        slot.feedback = None
        self.wake_explorers()

    def should_route_slot_to_impasse_study(self, slot: ExplorerSlot) -> bool:
        """Return `True` when consecutive settled candidates stalled and single-writer restudy is due."""
        settled = [
            it
            for it in self.exploration_pool.list()
            if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
        ]
        if (
            len(settled) - self.checkpoint.last_impasse_restudy_settled_count
            < IMPASSE_RESTUDY_STREAK
        ):
            return False
        tail = settled[-IMPASSE_RESTUDY_STREAK:]
        if len(tail) == IMPASSE_RESTUDY_STREAK and all(it.status == "retired" for it in tail):
            self.checkpoint.last_impasse_restudy_settled_count = len(settled)
            self.checkpoint.impasse_restudy_pending = True
            slot.study_mode = "restudy_impasse"
            self.explorers.primary_study_owner_slot = slot.slot_index
            return True
        return False

    def build_slot_depoisoned_briefing(
        self,
        slot: ExplorerSlot,
        *,
        reason: str,
        latest_autopsy: DeadEndAutopsy | None = None,
    ) -> Turn1Briefing:
        """Synthesize a rich four-section `Turn1Briefing` grounded in Stigmergy disk excerpts."""

        def read_bounded_excerpt(path: Path, *, max_chars: int) -> str:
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

        facts: list[VerifiedFact] = []
        rev = self.task.current_task
        if rev is not None:
            sub = rev.task_submission
            facts.append(
                VerifiedFact(
                    source=str(rev.revision_file_path.resolve()),
                    fact=(
                        f"Task goal: {sub.goal.strip()[:900]}\n"
                        f"Workspaces root: `{self.workspaces_directory.resolve()}` | "
                        f"Shared directory: `{self.shared_directory.resolve()}` | "
                        f"Shared cache: `{self.shared_cache.root.resolve()}`"
                    ),
                )
            )
        for doc_path, label, limit in (
            (
                operator_intent_file_path(self.session_directory),
                "Operator task charter (`operator_intent.md`)",
                2600,
            ),
            (
                self.target_profile_path,
                "Calibrated bottleneck model & fast probes (`target_profile.md`)",
                2800,
            ),
            (
                self.runbook_path,
                "Verified hardware units, locks & canonical commands (`experiment_runbook.md`)",
                2400,
            ),
            (
                self.frontier_brief_path,
                "Live `#0` vs `mature` frontier scoreboard (`frontier_brief.md`)",
                2200,
            ),
            (
                decision_ledger_file_path(self.session_directory),
                "Session decision & falsification ledger (`decision_ledger.md`)",
                1600,
            ),
        ):
            if excerpt := read_bounded_excerpt(doc_path, max_chars=limit):
                facts.append(
                    VerifiedFact(
                        source=str(doc_path.resolve()),
                        fact=f"{label}:\n{excerpt}",
                    )
                )
        if catalog := self.comparison_catalog_summary():
            facts.append(
                VerifiedFact(
                    source=str(self.exploration_pool.database_path.resolve()),
                    fact=f"Verified `#0` vs strongest frontier measurements: {json.dumps(catalog, ensure_ascii=False)[:1800]}",
                )
            )
        dead_ends = list(slot.dead_ends[-6:])
        if latest_autopsy is not None and latest_autopsy not in dead_ends:
            dead_ends.append(latest_autopsy)
        for settled_item in reversed(self.exploration_pool.list()):
            if len(dead_ends) >= 6:
                break
            if (
                settled_item.exploration_id
                and settled_item.exploration_id != BASELINE_ID
                and settled_item.status == "retired"
                and settled_item.branch_stop_reason
            ):
                route = f"#{settled_item.exploration_id} ({settled_item.name})"
                if not any(d.attempted_route == route for d in dead_ends):
                    patch_file = self.exploration_pool.item_file(
                        settled_item.exploration_id,
                        "workspace.patch",
                        name=settled_item.name,
                    )
                    dead_ends.append(
                        DeadEndAutopsy(
                            attempted_route=route,
                            physical_falsification=settled_item.branch_stop_reason[:400],
                            archived_patch_path=str(patch_file) if patch_file.is_file() else None,
                        )
                    )
        stops = list(rev.task_submission.constraints.stop_conditions) if rev is not None else []
        return Turn1Briefing(
            kind="kick",
            attribution_categories=("stochastic_worker_drift",),
            clarified_stage_goal=(
                "Select and validate a distinct single-variable mechanism from a clean `mature` parent "
                "after verifying primary upstream sources, bottleneck headroom in `target_profile.md`, "
                "and a `<5-15s` discriminating local probe aligned with `#0`."
            ),
            applicable_principles=(
                "Read primary upstream source code/papers and `target_profile.md` before writing code; distrust pretraining guesses.",
                "Verify every hypothesis with a `<5-15s` discriminating local probe before queueing full runs, retiring disproved premises immediately via `has_experiment=false, disproof_summary=...`.",
                "Keep changes single-owner and clean; never stack wrapper glue, regex bans, multi-fallback stacks, or repeat falsified dead ends.",
                "Reconcile pre-run metric/observable predictions candidly against raw `artifacts/` and deliver 100% of the operator charter scope without silent scope shrinkage.",
            ),
            observed_defect_phenomena=(reason[:600],),
            verified_code_and_env_facts=tuple(facts),
            falsified_dead_ends=tuple(dead_ends),
            invariants_and_acceptance=(
                "Preserve 100% `#0` workload, dataset, precision, and invariant parity on all `valid` runs.",
                "Keep candidate checkouts free of scratch clutter and leave shared host dependencies/harnesses to `Experimenter`.",
                f"Whole-task stop conditions: {stops}",
            ),
        )

    def mark_watchdog_sidecar_running(self, running: bool) -> None:
        """Record whether the attached `sidecar-watchdog` subworkflow is active."""
        self.watchdog_sidecar_running = running

    def request_watchdog_review(self, reason: str, *, urgent: bool = False) -> None:
        """Wake `sidecar-watchdog` on an explicit anomaly signal (`Checker` drift or missed interception)."""
        _ = urgent
        cleaned = reason.strip()
        if cleaned and cleaned not in self.watchdog_wake_reasons:
            self.watchdog_wake_reasons.append(cleaned)
        self.watchdog_wake.set()

    def consume_watchdog_wake_reasons(self) -> tuple[str, ...]:
        """Drain pending explicit anomaly wake reasons for `sidecar-watchdog`."""
        self.watchdog_wake.clear()
        reasons = tuple(self.watchdog_wake_reasons)
        self.watchdog_wake_reasons.clear()
        return reasons

    def record_watchdog_audit_started(self) -> None:
        """Hook invoked when an anomaly-triggered Watchdog triage turn starts."""

    def record_watchdog_audit_completed(self) -> None:
        """Hook invoked when an anomaly-triggered Watchdog triage turn settles."""

    def record_checker_directional_rejection(self, exploration_id: str, reason: str) -> None:
        """Queue a directional/bloat rejection for Watchdog missed-interception joint accountability."""
        self.watchdog_accountability_queue.append((exploration_id, reason))
        if self.watchdog_sidecar_running:
            self.request_watchdog_review(
                f"Checker rejected node #{exploration_id} on premise_or_bloat; check joint accountability.",
                urgent=True,
            )

    def consume_watchdog_accountability_faults(
        self,
        observed_node_ids: Sequence[str],
    ) -> list[tuple[str, str]]:
        """Pop `(node_id, reason)` pairs where `Watchdog` previously passed `node_id` via `observe`."""
        observed = set(observed_node_ids)
        matched = [pair for pair in self.watchdog_accountability_queue if pair[0] in observed]
        self.watchdog_accountability_queue.clear()
        return matched

    async def execute_watchdog_steers(
        self,
        steers: Mapping[str, str],
        *,
        sender: str,
    ) -> list[str]:
        """Deliver out-of-band `preempt_and_steer` factual updates to healthy in-flight workers."""
        delivered: list[str] = []
        members = (
            *self.agent_scheduler.active_agents,
            *self.agent_scheduler.dormant_agents,
        )
        for raw_target, text in steers.items():
            target = raw_target.strip()
            member = next(
                (
                    m
                    for m in members
                    if target in (m.get_full_name(), m.agent_name)
                    and m.role_name not in ("Coordinator", "Checker", "Watchdog")
                ),
                None,
            )
            if member is not None:
                await member.preempt_and_steer(text, sender=sender)
                delivered.append(member.get_full_name())
        return delivered

    async def execute_watchdog_kick(
        self,
        target_member: str,
        *,
        briefing: Turn1Briefing,
        reason: str,
        requires_restudy: bool,
        sender: str,
    ) -> bool:
        """Execute `<1s` decentralized `kick_and_respawn` on `target_member` without blocking on `Coordinator`."""
        target = target_member.strip()
        slot = next(
            (
                s
                for s in self.explorers.slots
                if s.agent is not None and target in (s.agent.get_full_name(), s.agent.agent_name)
            ),
            None,
        )
        if slot is None or slot.agent is None:
            return False

        reset_ws: str | None = None
        archive_patch: str | None = None
        if slot.active_item_id and slot.active_item_id != BASELINE_ID:
            with suppress(FileNotFoundError):
                item = self.exploration_pool.get(slot.active_item_id)
                if item.code_workspace_path and Path(item.code_workspace_path).is_dir():
                    reset_ws = item.code_workspace_path
                    attempts_dir = (
                        self.exploration_pool.item_directory(slot.active_item_id, item.name)
                        / "attempts"
                    )
                    seq = (
                        len(list(attempts_dir.glob("attempt-*.patch"))) + 1
                        if attempts_dir.is_dir()
                        else 1
                    )
                    archive_patch = str(attempts_dir / f"attempt-{seq}.patch")

        slot.kick_reset_target = (
            ExplorerStep.STUDY_PRIMARY if requires_restudy else ExplorerStep.SELECT_DIRECTION
        )
        return await slot.agent.kick_and_respawn(
            KickDirective(
                reason=reason,
                sender=sender,
                briefing=briefing,
                reset_workspace_path=reset_ws,
                archive_patch_path=archive_patch,
            )
        )

    async def execute_watchdog_pool_repair(
        self,
        *,
        invalidate_node_ids: Sequence[str],
        demote_mature_node_ids: Sequence[str],
        role_quotas: Mapping[str, int | Literal["unlimited"]],
        reason: str,
    ) -> dict[str, object]:
        """Apply verified measurement invalidation, `mature` node demotion, or quota repair."""
        invalidated: list[str] = []
        demoted: list[str] = []
        updated_quotas: dict[str, int | Literal["unlimited"]] = {}
        for raw_id in invalidate_node_ids:
            eid = raw_id.strip().lstrip("#")
            if eid and eid != BASELINE_ID:
                with suppress(FileNotFoundError):
                    self.exploration_pool.update(eid, measurements=[])
                    invalidated.append(eid)
        for raw_id in demote_mature_node_ids:
            eid = raw_id.strip().lstrip("#")
            if eid and eid != BASELINE_ID:
                with suppress(FileNotFoundError):
                    item = self.exploration_pool.get(eid)
                    if item.status == "mature":
                        self.exploration_pool.update(
                            eid,
                            status="retired",
                            branch_stop_reason=f"Demoted by Watchdog: {reason}",
                        )
                        demoted.append(eid)
        rev = self.task.current_task
        if role_quotas and rev is not None:
            allowed_roles = (
                {*self.agent_roles, *self.companion_role_names}
                - {CoordinatorAgent.role_name}
            )
            roles_map = self.effective_team_roles(rev.task_submission.agent_team.roles)
            for raw_role, raw_quota in role_quotas.items():
                role_name = str(raw_role).strip()
                if role_name not in allowed_roles:
                    continue
                norm_quota: int | Literal["unlimited"] = (
                    "unlimited"
                    if raw_quota == "unlimited"
                    else max(
                        1 if role_name == ExplorerAgent.role_name else 0,
                        int(raw_quota),
                    )
                )
                if role_name == ExplorerAgent.role_name:
                    self.explorer_quota_cap = (
                        None if norm_quota == "unlimited" else int(norm_quota)
                    )
                existing = roles_map.get(role_name, [])
                if existing:
                    roles_map[role_name] = [
                        existing[0].model_copy(update={"quota": norm_quota}),
                        *existing[1:],
                    ]
                else:
                    roles_map[role_name] = [
                        AgentAllocation.model_validate({"quota": norm_quota})
                    ]
                updated_quotas[role_name] = norm_quota
            if updated_quotas:
                team = rev.task_submission.agent_team
                effective = await self.with_standby_harness_allocations(
                    roles_map,
                    constraints=rev.task_submission.constraints,
                )
                async with self.agent_scheduler.role_quota_update(
                    effective,
                    context_window_tokens=team.effective_context_window_tokens,
                    auto_compact_percent=team.effective_auto_compact_percent,
                    elastic_slots=team.elastic_slots,
                ):
                    pass
                self.experiments.notify_queue()
        self.wake_explorers()
        return {
            "invalidated": invalidated,
            "demoted": demoted,
            "updated_role_quotas": updated_quotas,
        }

    def comparison_catalog_summary(self) -> list[dict[str, object]]:
        """Build compact `#0` baseline vs strongest frontier summary rows for role prompts."""
        items = self.exploration_pool.list()
        if not items:
            return []
        baseline_idx, groups = group_measurements(items, include_stage_history=False)
        groups = comparable_groups(items, groups)
        catalog: list[dict[str, object]] = []
        for key, obs_list in groups.items():
            valid_obs = [o for o in obs_list if o.measurement.value is not None]
            if not valid_obs:
                continue
            condition, metric, unit, direction = key
            base = comparison_baseline(obs_list, baseline_idx)
            higher = direction == "higher"
            best = max(
                valid_obs,
                key=lambda o: (
                    float(o.measurement.value or 0.0)
                    if higher
                    else -float(o.measurement.value or 0.0)
                ),
            )
            catalog.append(
                {
                    "condition": condition,
                    "metric": metric,
                    "unit": unit,
                    "direction": direction,
                    "baseline_value": base.value if base is not None else None,
                    "best_value": best.measurement.value,
                    "best_item_id": best.exploration_id,
                }
            )
        return catalog

    # ------------------------------------------------------------------
    # Live `.workflow-switch`, `<1ms` fault rollback, and Public SDK hooks
    # ------------------------------------------------------------------

    @staticmethod
    def workflow_switch_request_path(session_directory: Path) -> Path:
        """Return `<session>/runtime/.workflow-switch`."""
        return WorkflowRunner.runtime_directory(session_directory) / WORKFLOW_SWITCH_REQUEST_NAME

    def active_workflow_state_path(self) -> Path:
        """Return `<session>/runtime/active_workflow.json`."""
        return WorkflowRunner.runtime_directory(self.session_directory) / ACTIVE_WORKFLOW_STATE_NAME

    def active_workflow_source(self) -> str:
        """Return active workflow spec or mounted overlay path governing newly created nodes."""
        overlay = self.dispatch_overlay(self.active_overlay)
        return str(overlay.package_dir) if overlay is not None else str(self.config.workflow_name)

    def restore_pinned_node_overlays(self) -> None:
        """Reconstruct `self.node_overlays` from `ExplorationItem.workflow_source` on resume."""
        current_source = self.active_workflow_source()
        root_source = str(self.config.workflow_name)
        cached_by_dir: dict[Path, WorkflowOverlay] = {}
        for item in self.exploration_pool.list():
            eid = item.exploration_id
            src = item.workflow_source
            if not eid or eid == BASELINE_ID or item.status not in ACTIVE_EXPLORATION_STATUSES:
                continue
            if not src or src == current_source:
                continue
            if src == root_source:
                self.node_overlays[eid] = None
                continue
            src_path = Path(rebase_session_internal_path(src, self.session_directory)).expanduser()
            if not src_path.is_dir():
                archived = resolve_archived_workflow_source(self.session_directory, src)
                if archived is None:
                    continue
                src_path = archived
            resolved = src_path.resolve()
            if resolved not in cached_by_dir:
                with suppress(Exception):
                    cached_by_dir[resolved] = self.build_workflow_overlay(resolved)
            if resolved in cached_by_dir:
                self.node_overlays[eid] = cached_by_dir[resolved]

    def pin_node_workflow(self, exploration_id: str) -> None:
        """Pin the active workflow overlay onto `exploration_id` so in-flight rules stay consistent."""
        self.prune_settled_node_overlays()
        if exploration_id and exploration_id != BASELINE_ID:
            self.node_overlays.setdefault(exploration_id, self.active_overlay)

    def evict_overlay_if_unused(self, overlay: WorkflowOverlay | None) -> None:
        """Evict `overlay`'s dynamic `sys.modules` entry once unreferenced."""
        if overlay is None:
            return
        referenced: set[type[TaskDefaultWorkflow]] = set()
        if self.active_overlay is not None:
            referenced.add(self.active_overlay.workflow_cls)
        for stacked in self.overlay_fallback_stack:
            referenced.add(stacked.workflow_cls)
        for pinned in self.node_overlays.values():
            if pinned is not None:
                referenced.add(pinned.workflow_cls)
        if overlay.workflow_cls not in referenced:
            evict_dynamic_workflow_package(
                overlay.workflow_cls,
                force=False,
                ignore_referrers=(overlay, overlay.delegate),
            )

    def prune_settled_node_overlays(self) -> None:
        """Drop settled node pins and evict unused dynamic overlays."""
        if not self.node_overlays:
            return
        dropped_list: list[WorkflowOverlay] = []
        for eid in tuple(self.node_overlays):
            try:
                settled = self.exploration_pool.get(eid).status not in ACTIVE_EXPLORATION_STATUSES
            except FileNotFoundError:
                settled = True
            if settled and (dropped := self.node_overlays.pop(eid, None)) is not None:
                dropped_list.append(dropped)
        for dropped in dropped_list:
            self.evict_overlay_if_unused(dropped)

    def overlay_for_node(self, exploration_id: str | None) -> WorkflowOverlay | None:
        """Return pinned `WorkflowOverlay` for `exploration_id`, or `self.active_overlay`."""
        if self is not self.host_workflow:
            return None
        if exploration_id and exploration_id in self.node_overlays:
            pinned = self.node_overlays[exploration_id]
            if pinned is None:
                return None
            if pinned.workflow_cls not in self.rolled_back_overlays:
                return pinned
        return self.dispatch_overlay(self.active_overlay)

    def dispatch_overlay(self, overlay: WorkflowOverlay | None) -> WorkflowOverlay | None:
        """Return `overlay` on the host workflow, or `None` inside `super()` delegate calls."""
        if (
            overlay is None
            or self is not self.host_workflow
            or overlay.workflow_cls in self.rolled_back_overlays
        ):
            return None
        return overlay

    def active_prompts_dirs(self) -> tuple[Path, ...]:
        """Return active prompt directories (overlay-first when mounted)."""
        overlay = self.dispatch_overlay(self.active_overlay)
        return (
            overlay.prompts_dirs
            if overlay is not None
            else tuple(Path(p).resolve() for p in self.prompts_dirs)
        )

    def build_workflow_overlay(self, candidate_dir: Path) -> WorkflowOverlay:
        """Load and smoke-render `<candidate_dir>/workflow.py` into a `WorkflowOverlay`."""
        loaded_cls = load_workflow_class_from_directory(candidate_dir)
        is_default_family = issubclass(loaded_cls, TaskDefaultWorkflow) or any(
            base.__name__ == "TaskDefaultWorkflow" and hasattr(base, "activate_workflow_directory")
            for base in loaded_cls.__mro__
        )
        if not is_default_family:
            raise TypeError(
                f"Candidate workflow {candidate_dir} ({loaded_cls.__name__}) must subclass TaskDefaultWorkflow."
            )
        if incompatible := find_hot_switch_incompatible_overrides(loaded_cls):
            raise TypeError(
                f"Candidate workflow {candidate_dir} overrides {incompatible} incompatible with live hot-switch."
            )
        workflow_type = cast("type[TaskDefaultWorkflow]", loaded_cls)
        delegate = object.__new__(workflow_type)
        delegate.__dict__ = self.__dict__
        resolved_dir = candidate_dir.expanduser().resolve()
        extra_prompts = tuple(
            Path(p).resolve()
            for p in getattr(workflow_type, "prompts_dirs", ())
            if Path(p).resolve() not in self.base_prompts_dirs
        )
        merged_prompts = tuple(dict.fromkeys((*extra_prompts, *self.base_prompts_dirs)))
        extra_kb = tuple(
            Path(p).resolve()
            for p in getattr(workflow_type, "knowledge_base_dirs", ())
            if Path(p).resolve() not in self.base_knowledge_roots
        )
        merged_kb = tuple(dict.fromkeys((*extra_kb, *self.base_knowledge_roots)))
        overlay = WorkflowOverlay(
            package_dir=resolved_dir,
            workflow_cls=workflow_type,
            delegate=delegate,
            prompts_dirs=merged_prompts,
            knowledge_base_dirs=merged_kb,
        )
        overlay_ctx = dict(self.extra_prompt_context())
        extra_fn = getattr(loaded_cls, "extra_prompt_context", None)
        if callable(extra_fn) and extra_fn is not TaskDefaultWorkflow.extra_prompt_context:
            extra_map = extra_fn(delegate)
            if isinstance(extra_map, Mapping):
                overlay_ctx.update(extra_map)
        test_ctx = {
            **overlay_ctx,
            "role_name": CoordinatorAgent.role_name,
            "workgroup_name": "checkers",
            "exploration_database": self.exploration_pool.database_path.resolve(),
            "shared_cache": self.shared_cache,
        }
        for tpl in ("common/system.j2", "explorer/system.j2", "experimenter/system.j2"):
            render_prompt_from_dirs(tpl, overlay.prompts_dirs, test_ctx)
        if (resolved_dir / "prompts" / "checker" / "system.j2").is_file():
            render_prompt_from_dirs(
                "checker/system.j2",
                (*overlay.prompts_dirs, SIDECAR_CHECKER_PROMPTS_DIR),
                test_ctx,
            )
        if (resolved_dir / "prompts" / "auditor" / "system.j2").is_file():
            render_prompt_from_dirs(
                "auditor/system.j2",
                (*overlay.prompts_dirs, SIDECAR_WATCHDOG_PROMPTS_DIR),
                test_ctx,
            )
        candidate_prompts_root = resolved_dir / "prompts"
        if candidate_prompts_root.is_dir():
            compile_env = build_prompt_environment(
                (*overlay.prompts_dirs, SIDECAR_CHECKER_PROMPTS_DIR, SIDECAR_WATCHDOG_PROMPTS_DIR)
            )
            checked_refs: set[str] = set()
            pending_refs: deque[str] = deque()
            for tpl_path in sorted(candidate_prompts_root.rglob("*.j2")):
                if not tpl_path.is_file():
                    continue
                rel_name = tpl_path.relative_to(candidate_prompts_root).as_posix()
                parsed_ast = compile_env.parse(tpl_path.read_text(encoding="utf-8"))
                compile_env.get_template(rel_name)
                checked_refs.add(rel_name)
                optional_inc = collect_optional_include_templates(parsed_ast)
                for ref in jinja_meta.find_referenced_templates(parsed_ast):
                    if (
                        isinstance(ref, str)
                        and ref
                        and ref not in optional_inc
                        and ref not in checked_refs
                    ):
                        pending_refs.append(ref)
            while pending_refs:
                ref_name = pending_refs.popleft()
                if ref_name in checked_refs:
                    continue
                checked_refs.add(ref_name)
                compile_env.get_template(ref_name)
        return overlay

    async def activate_workflow_directory(self, candidate_dir: Path) -> WorkflowOverlay:
        """Hot-switch this live session to `candidate_dir` while pinning in-flight nodes."""
        overlay = self.build_workflow_overlay(candidate_dir)
        switched_at = round(self.task.elapsed_seconds, 3)
        with suppress(OSError):
            archive_prior_session_workflow(
                self.session_directory,
                overlay.package_dir,
                action="hot_switch",
                switched_at_elapsed_seconds=switched_at,
            )
        for item in self.exploration_pool.list():
            if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                self.pin_node_workflow(item.exploration_id)

        previous_dir = (
            self.active_overlay.package_dir
            if self.active_overlay is not None
            and self.active_overlay.package_dir != overlay.package_dir
            else None
        )
        if (
            self.active_overlay is not None
            and self.active_overlay.package_dir != overlay.package_dir
        ):
            self.overlay_fallback_stack.append(self.active_overlay)
            while len(self.overlay_fallback_stack) > MAX_OVERLAY_FALLBACK_STACK:
                dropped = self.overlay_fallback_stack.pop(0)
                self.evict_overlay_if_unused(dropped)
        self.active_overlay = overlay
        self.apply_active_overlay_assets()
        self.write_workflow_switch_state(
            "active",
            workflow_dir=overlay.package_dir,
            class_name=overlay.workflow_cls.__name__,
            previous_dir=previous_dir,
            switched_at_elapsed_seconds=switched_at,
        )
        await self.sync_live_overlay_team()
        return overlay

    async def watch_workflow_switches(self) -> None:
        """Watch `<session>/runtime/.workflow-switch` for live workflow directory hot-switches."""
        request_file = self.workflow_switch_request_path(self.session_directory)
        while not self.shutting_down:
            if request_file.is_file():
                raw_target = ""
                try:
                    raw_target = request_file.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    raw_target = ""
                finally:
                    request_file.unlink(missing_ok=True)
                if raw_target:
                    try:
                        await self.activate_workflow_directory(Path(raw_target))
                    except Exception as error:
                        logger.warning("Rejected live workflow switch to {}: {}", raw_target, error)
                        self.write_workflow_switch_state(
                            "rejected",
                            workflow_dir=Path(raw_target).expanduser(),
                            fallback_dir=(
                                self.active_overlay.package_dir if self.active_overlay else None
                            ),
                            error=traceback.format_exc(),
                        )
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)

    def apply_active_overlay_assets(self) -> None:
        """Sync `knowledge_base.builtin_roots`, `explorer_quota_cap`, extra tools, and system prompts."""
        overlay = self.active_overlay
        if overlay is None:
            self.knowledge_base.builtin_roots = self.base_knowledge_roots
            cap = type(self).explorer_quota_cap
        else:
            self.knowledge_base.builtin_roots = overlay.knowledge_base_dirs
            raw_cap = getattr(overlay.workflow_cls, "explorer_quota_cap", None)
            cap = (
                raw_cap
                if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) and raw_cap >= 1
                else None
            )
        self.explorer_quota_cap = cap
        for member in (*self.agent_scheduler.active_agents, *self.agent_scheduler.dormant_agents):
            member.sync_extra_role_tools(self.extra_role_tools(member))
            if isinstance(member, ExperimenterAgent) or (
                isinstance(member, ExplorerAgent)
                and (member.bound_slot is None or member.bound_slot.active_item_id is None)
            ):
                member.refresh_system_prompt()
        self.wake_explorers()

    async def sync_live_overlay_team(self) -> None:
        """Re-apply `effective_team_roles` onto `AgentScheduler` and sidecars after hot-switch."""
        current_rev = self.task.current_task
        if current_rev is None or self.syncing_overlay_team:
            return
        self.syncing_overlay_team = True
        try:
            team = current_rev.task_submission.agent_team
            effective_roles = await self.with_standby_harness_allocations(
                self.effective_team_roles(team.roles),
                constraints=current_rev.task_submission.constraints,
            )
            async with self.agent_scheduler.role_quota_update(
                effective_roles,
                context_window_tokens=team.effective_context_window_tokens,
                auto_compact_percent=team.effective_auto_compact_percent,
                elastic_slots=team.elastic_slots,
            ):
                pass
            await self.checker_sidecar.sync_with_parent(current_rev)
            self.wake_explorers()
            self.experiments.notify_queue()
        finally:
            self.syncing_overlay_team = False

    def rollback_overlay(
        self,
        failed_overlay: WorkflowOverlay,
        hook_name: str,
        error: BaseException,
    ) -> None:
        """Roll back a faulting `WorkflowOverlay` in `<1ms` to the previous healthy version."""
        tb = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        was_active = self.active_overlay is failed_overlay
        self.rolled_back_overlays.add(failed_overlay.workflow_cls)
        self.overlay_fallback_stack = [
            c
            for c in self.overlay_fallback_stack
            if c.workflow_cls is not failed_overlay.workflow_cls
        ]
        for nid in [
            eid
            for eid, pinned in self.node_overlays.items()
            if pinned is not None and pinned.workflow_cls is failed_overlay.workflow_cls
        ]:
            self.node_overlays.pop(nid, None)
        if was_active:
            next_overlay: WorkflowOverlay | None = None
            while self.overlay_fallback_stack:
                cand = self.overlay_fallback_stack.pop()
                if cand.workflow_cls not in self.rolled_back_overlays:
                    next_overlay = cand
                    break
            self.active_overlay = next_overlay
            self.apply_active_overlay_assets()
            if not self.syncing_overlay_team and not self.shutting_down and self.task.current_task:
                with suppress(RuntimeError):
                    loop = asyncio.get_running_loop()
                    if self.overlay_resync_task is None or self.overlay_resync_task.done():
                        self.overlay_resync_task = loop.create_task(self.sync_live_overlay_team())
            fallback_target = self.active_overlay.package_dir if self.active_overlay else None
            switched_at = round(self.task.elapsed_seconds, 3)
            with suppress(OSError):
                append_workflow_transition_history(
                    self.session_directory,
                    action="rollback",
                    previous_workflow_spec=str(failed_overlay.package_dir),
                    next_workflow_spec=(
                        str(fallback_target) if fallback_target else str(self.config.workflow_name)
                    ),
                    switched_at_elapsed_seconds=switched_at,
                )
            self.write_workflow_switch_state(
                "rolled_back",
                workflow_dir=failed_overlay.package_dir,
                class_name=failed_overlay.workflow_cls.__name__,
                fallback_dir=fallback_target,
                error=tb,
                switched_at_elapsed_seconds=switched_at,
            )
        self.evict_overlay_if_unused(failed_overlay)

    def write_workflow_switch_state(
        self,
        status: Literal["active", "rolled_back", "rejected"],
        *,
        workflow_dir: Path,
        class_name: str = "",
        fallback_dir: Path | None = None,
        previous_dir: Path | None = None,
        error: str | None = None,
        switched_at_elapsed_seconds: float | None = None,
    ) -> None:
        """Persist `<session>/runtime/active_workflow.json`."""
        if self.storage_abandoned:
            return
        payload = {
            "status": status,
            "workflow_dir": str(workflow_dir),
            "class_name": class_name,
            "host_workflow_spec": str(self.config.workflow_name),
            "fallback_dir": str(fallback_dir) if fallback_dir is not None else None,
            "previous_workflow_dir": str(previous_dir) if previous_dir is not None else None,
            "switched_at_elapsed_seconds": round(
                float(
                    switched_at_elapsed_seconds
                    if switched_at_elapsed_seconds is not None
                    else self.task.elapsed_seconds
                ),
                3,
            ),
            "error": error,
        }
        with suppress(OSError):
            write_private_text(
                self.active_workflow_state_path(), json.dumps(payload, indent=2) + "\n"
            )
            snapshot_active_workflow_overlay(self.session_directory)

    def invoke_overlay_hook(
        self,
        hook_name: str,
        default_fn: Callable[..., Any],
        *args: object,
        overlay: WorkflowOverlay | None = None,
        propagate_value_error: bool = True,
        **kwargs: object,
    ) -> Any:
        """Invoke `hook_name` on `overlay`, rolling back in `<1ms` on unhandled runtime errors."""
        target = self.dispatch_overlay(self.active_overlay if overlay is None else overlay)
        if target is None:
            return default_fn(*args, **kwargs)
        candidate_fn = getattr(target.workflow_cls, hook_name, None)
        root_fn = getattr(type(self), hook_name, None)
        base_fn = getattr(TaskDefaultWorkflow, hook_name, None)
        if not callable(candidate_fn) or candidate_fn is root_fn or candidate_fn is base_fn:
            return default_fn(*args, **kwargs)
        try:
            return candidate_fn(target.delegate, *args, **kwargs)
        except ValueError as error:
            if propagate_value_error:
                raise
            self.rollback_overlay(target, hook_name, error)
        except OVERLAY_HOOK_RUNTIME_ERRORS as error:
            self.rollback_overlay(target, hook_name, error)
        return default_fn(*args, **kwargs)

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Prioritize Stigmergy charter, profile, runbook, and frontier brief paths."""
        if agent.role_name == "Checker":
            return ()
        base_super = super().compaction_reanchor_paths

        def default_paths(target_agent: BaseAgent) -> tuple[Path, ...]:
            priority = [
                p
                for p in (
                    operator_intent_file_path(self.session_directory),
                    decision_ledger_file_path(self.session_directory),
                    self.target_profile_path,
                    self.runbook_path,
                    self.frontier_brief_path,
                )
                if p.is_file()
            ]
            for extra in base_super(target_agent):
                if len(priority) >= 7:
                    break
                if extra not in priority:
                    priority.append(extra)
            return tuple(priority)

        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is None:
            return default_paths(agent)
        raw = self.invoke_overlay_hook(
            "compaction_reanchor_paths",
            default_paths,
            agent,
            overlay=overlay,
            propagate_value_error=False,
        )
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            self.rollback_overlay(
                overlay, "compaction_reanchor_paths", TypeError("Expected Sequence[Path]")
            )
            return default_paths(agent)
        return tuple(
            Path(item) for item in raw if isinstance(item, (str, Path)) and Path(item).is_file()
        )

    def handoff_sections(self, agent: BaseAgent) -> tuple[HandoffSection, ...]:
        """Return task-pool Turn-1 handoff sections for non-blind roles."""
        if agent.role_name == "Checker":
            return ()
        base_fn = super().handoff_sections
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is None:
            return base_fn(agent)
        raw = self.invoke_overlay_hook(
            "handoff_sections",
            base_fn,
            agent,
            overlay=overlay,
            propagate_value_error=False,
        )
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            self.rollback_overlay(
                overlay, "handoff_sections", TypeError("Expected Sequence[HandoffSection]")
            )
            return base_fn(agent)
        return tuple(raw)  # type: ignore[arg-type]

    def effective_team_roles(
        self,
        roles: Mapping[str, Sequence[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Return non-entry team role allocations derived from `TaskSubmission.agent_team.roles`."""
        base_roles = {
            name: list(allocs)
            for name, allocs in roles.items()
            if name != CoordinatorAgent.role_name
        }
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is None:
            return base_roles
        raw = self.invoke_overlay_hook(
            "effective_team_roles",
            lambda r: r,
            base_roles,
            overlay=overlay,
            propagate_value_error=False,
        )
        try:
            return normalize_team_role_allocations(
                raw,
                allowed_roles={*self.agent_roles, *self.companion_role_names},
                required_role_names=self.required_team_role_names,
            )
        except (TypeError, ValueError) as error:
            self.rollback_overlay(overlay, "effective_team_roles", error)
            return base_roles

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Return workflow-injected extra MCP tools for `agent`."""
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is None:
            return super().extra_role_tools(agent)
        raw = self.invoke_overlay_hook(
            "extra_role_tools",
            super().extra_role_tools,
            agent,
            overlay=overlay,
            propagate_value_error=False,
        )
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            self.rollback_overlay(
                overlay, "extra_role_tools", TypeError("Expected Sequence[AgentTool]")
            )
            return super().extra_role_tools(agent)
        return tuple(tool for tool in raw if callable(tool))

    def extra_subflow_workers(
        self,
        workspace_id: str,
        start_revision: TaskRevision,
    ) -> Sequence[Coroutine[Any, Any, object]]:
        """Return any subclass background coroutines supervised alongside exploration."""
        _ = workspace_id, start_revision
        return ()

    def validate_direction_submission(
        self,
        submission: ExplorationSubmission,
        record_markdown: str,
    ) -> None:
        """Validate a candidate direction proposal before SQLite registration."""
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is not None:
            self.invoke_overlay_hook(
                "validate_direction_submission",
                lambda _s, _r: None,
                submission,
                record_markdown,
                overlay=overlay,
            )

    def validate_exploration_submission(
        self,
        item: ExplorationItem,
        *,
        record_markdown: str,
        experiment_spec: str | None,
        evaluation_mode: EvaluationMode | None,
    ) -> None:
        """Validate an Explorer's implementation notes and `experiment_spec` before dispatch."""
        overlay = self.overlay_for_node(item.exploration_id)
        if overlay is not None:
            self.invoke_overlay_hook(
                "validate_exploration_submission",
                lambda *_a, **_kw: None,
                item,
                overlay=overlay,
                record_markdown=record_markdown,
                experiment_spec=experiment_spec,
                evaluation_mode=evaluation_mode,
            )

    def validate_experiment_report(
        self,
        item: ExplorationItem,
        report: ExperimentReport,
    ) -> None:
        """Validate a parsed `ExperimentReport` before persisting measurements."""
        overlay = self.overlay_for_node(item.exploration_id)
        if overlay is not None:
            self.invoke_overlay_hook(
                "validate_experiment_report",
                lambda _i, _r: None,
                item,
                report,
                overlay=overlay,
            )

    def validate_conclusion_submission(
        self,
        item: ExplorationItem,
        *,
        action: NextAction,
        analysis_summary: str,
        adopted_conditions: Sequence[str],
        publish: bool,
        conclusion_markdown: str | None = None,
    ) -> None:
        """Validate an Explorer's conclusion or promotion submission."""
        overlay = self.overlay_for_node(item.exploration_id)
        if overlay is not None:
            self.invoke_overlay_hook(
                "validate_conclusion_submission",
                lambda *_a, **_kw: None,
                item,
                overlay=overlay,
                action=action,
                analysis_summary=analysis_summary,
                adopted_conditions=adopted_conditions,
                publish=publish,
                conclusion_markdown=conclusion_markdown,
            )

    def effective_watchdog_interval_seconds(
        self,
        interval_seconds: int | None,
        *,
        time_budget: float | None = None,
    ) -> float:
        """Retained public SDK hook returning Watchdog fallback interval bounds."""
        overlay = self.dispatch_overlay(self.active_overlay)
        if overlay is None:
            return self.base_watchdog_interval_seconds(interval_seconds, time_budget=time_budget)
        result = self.invoke_overlay_hook(
            "effective_watchdog_interval_seconds",
            self.base_watchdog_interval_seconds,
            interval_seconds,
            overlay=overlay,
            propagate_value_error=False,
            time_budget=time_budget,
        )
        if (
            not isinstance(result, bool)
            and isinstance(result, (int, float))
            and math.isfinite(result)
            and result >= 60.0
        ):
            return float(result)
        self.rollback_overlay(
            overlay, "effective_watchdog_interval_seconds", ValueError("Invalid interval")
        )
        return self.base_watchdog_interval_seconds(interval_seconds, time_budget=time_budget)

    def pace_telemetry(self) -> dict[str, object] | None:
        """Return O(1) session budgets, runtime, hardware unit leases, and spend telemetry."""
        rev = self.task.current_task
        if rev is None:
            return None
        constraints = rev.task_submission.constraints
        leased_count = sum(len(lease.units) for lease in self.experiments.active_leases.values())
        return {
            "elapsed_seconds": round(self.task.elapsed_seconds, 1),
            "time_budget_seconds": constraints.time_budget,
            "used_tokens": self.task.used_tokens,
            "token_budget": constraints.token_budget,
            "used_cost_usd": round(self.task.used_cost_usd, 4),
            "cost_budget_usd": constraints.cost_budget,
            "experiment_units_total": len(self.experiments.resource_units),
            "experiment_units_leased": leased_count,
            "experiment_queue_depth": len(self.experiments.fifo_queue),
            "desired_active_explorers": self.explorers.desired_active_slots(),
        }

    def base_prompt_context(self) -> dict[str, object]:
        """Return base workflow-scoped Jinja2 variables merged into `render_role_prompt`."""
        return {
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
            "overview_report_path": self.overview_report_path,
            "frontier_brief_path": self.frontier_brief_path,
            "pool_directory": self.exploration_pool.directory.resolve(),
            "shared_directory": self.shared_directory,
            "shared_docs": self.shared_docs,
            "shared_cache": self.shared_cache,
            "target_profile_path": self.target_profile_path,
            "runbook_path": self.runbook_path,
            "knowledge_base": self.knowledge_base,
            "reference_sessions": self.reference_sessions,
            "pace_telemetry": self.pace_telemetry(),
            "has_experimenter": self.has_team_experimenter(),
        }

    def extra_prompt_context(self) -> dict[str, object]:
        """Return workflow-scoped Jinja2 variables merged into `render_role_prompt`."""
        return self.base_prompt_context()

    def active_prompt_context(self, exploration_id: str | None = None) -> dict[str, object]:
        """Return active workflow and node-pinned overlay Jinja2 variables for `exploration_id`."""
        overlay = self.overlay_for_node(exploration_id)
        base_ctx = dict(self.extra_prompt_context())
        if overlay is not None:
            extra = self.invoke_overlay_hook(
                "extra_prompt_context",
                lambda: base_ctx,
                overlay=overlay,
                propagate_value_error=False,
            )
            if isinstance(extra, Mapping):
                base_ctx = {**base_ctx, **extra}
        return base_ctx

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, object] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template` across active or node-pinned prompt roots with `<1ms` fault rollback."""
        overlay = self.overlay_for_node(exploration_id)
        merged: dict[str, object] = {
            **self.active_prompt_context(exploration_id),
            **(context or {}),
        }
        if template.startswith("coordinator/"):
            merged.setdefault("global_situation_snapshot", self.global_situation_snapshot())
        if overlay is not None:
            try:
                return render_prompt_from_dirs(template, overlay.prompts_dirs, merged)
            except (TemplateError, TypeError, ValueError) as error:
                self.rollback_overlay(overlay, f"render_role_prompt({template})", error)
        return render_prompt_from_dirs(template, self.prompts_dirs, merged)

    def request_report_refresh(self) -> None:
        """Prune settled node workflow pins and wake the background `report.md` publisher."""
        self.prune_settled_node_overlays()
        super().request_report_refresh()
