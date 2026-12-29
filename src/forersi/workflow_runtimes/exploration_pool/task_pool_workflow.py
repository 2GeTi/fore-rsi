# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared `Task` + `ExplorationPool` workflow base class and composed single-owner controllers.

Both Task-layer workflows (`TaskDefaultWorkflow`, `TaskInferenceWorkflow`) and Workflow-layer /
Maintenance / Sidecar workflows (`RsiDefaultWorkflow`, `ForersiMaintainWorkflow`, `sidecar-*`)
inherit `TaskPoolWorkflow`, which binds shared session stores (`Task`, `ExplorationPool`,
`SharedDocs`, `KnowledgeStore`) and composes three orthogonal single-owner controllers:
  - `report_publisher` (`TaskReportPublisher`): single-flight `report.md` / `frontier_brief.md`
    publication and background retired-workspace reclamation
  - `team_quotas` (`TeamQuotaController`): standby harness failover discovery, Watchdog
    same-revision quota overrides, and atomic `TaskRevision` team quota rebalancing
  - `budget_guard` (`CoupledBudgetGuard`): coupled outer+inner budget watermarks, off-loop
    polling, and `runtime/operator_pause.json` one-shot spend checkpoints

Session standby/resume/stop watchers, offline stop finalization, and shared checkpoint recovery
live in sibling `pool_lifecycle.py`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Coroutine, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar, Literal

from loguru import logger

from forersi.agent_runtimes.usage.saved_transcript import discover_saved_members
from forersi.agent_runtimes.usage.summary import SessionUsageSummary
from forersi.config import WorkflowConfig
from forersi.sessions.location import rebase_session_internal_path
from forersi.utils.paths import read_json_object, write_private_text
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.evaluation.metrics import FRONTIER_BRIEF_FILENAME
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationPool,
)
from forersi.workflow_runtimes.exploration_pool.coordinator_loop import (
    CoordinatorEventKind,
    enqueue_coordinator_event,
)
from forersi.workflow_runtimes.exploration_pool.coupled_budget import CoupledBudgetGuard
from forersi.workflow_runtimes.exploration_pool.operator_intent import operator_intent_file_path
from forersi.workflow_runtimes.exploration_pool.pool_lifecycle import (
    finalize_paused_pool_session_stop,
)
from forersi.workflow_runtimes.exploration_pool.report_publisher import TaskReportPublisher
from forersi.workflow_runtimes.exploration_pool.task import Task, TaskRevision, TaskStop
from forersi.workflow_runtimes.exploration_pool.task_submission import (
    sync_live_session_record_flags,
)
from forersi.workflow_runtimes.exploration_pool.team_quotas import TeamQuotaController
from forersi.workflow_runtimes.handoffs.briefing import HandoffSection
from forersi.workflow_runtimes.handoffs.intent_projection import (
    build_operator_intent_pointer_lines,
)
from forersi.workflow_runtimes.knowledge.resolver import discover_unmounted_session_knowledge
from forersi.workflow_runtimes.knowledge.shared_docs import OPERATOR_INTENT_FILENAME
from forersi.workflow_runtimes.knowledge.skills import discover_unmounted_session_skills
from forersi.workflow_runtimes.knowledge.store import KnowledgeStore
from forersi.workflow_runtimes.monitoring.budget_pacing import EffectiveSessionBudgetSnapshot
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.monitoring.status_header import build_session_overview
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.runtime.persistence import mark_workflow_stopping_mode
from forersi.workflow_runtimes.runtime.session_records import session_record_file
from forersi.workflow_runtimes.standards import PRINCIPLES_DIR
from forersi.workflow_runtimes.types import BASELINE_ID, WorkflowState

__all__ = [
    "TaskPoolWorkflow",
]

_SCHEDULING_TASK_FIELDS: dict[str, Any] = {
    "agent_team": {
        "roles",
        "watchdog_interval_seconds",
        "auto_compact_tokens",
    },
    "constraints": {
        "resources": {"experiment_resources"},
        "time_budget": True,
        "token_budget": True,
        "cost_budget": True,
        "harness_budgets": True,
        "max_inflight_syntheses": True,
        "min_non_merge_nodes_between_syntheses": True,
        "impasse_restudy_streak": True,
        "knowledge_curation_interval": True,
        "watchdog_reflection_interval": True,
    },
    "extra_knowledge": True,
}


class TaskPoolWorkflow(BaseWorkflow):
    """Shared `Task` + `ExplorationPool` workflow base class composing single-owner controllers.

    Lifecycle owned by `TaskPoolWorkflow`:
        `__init__` --> bind `Task`, `ExplorationPool`, `SharedDocs`, `KnowledgeStore`
                   --> compose `report_publisher`, `team_quotas`, and `budget_guard`
        `activate_from_coordinator` --> reconcile `operator_pause.json`, load quotas/usage, set `active_event`
        `request_operator_stop` / `enter_operator_pause` --> latch stop/pause mode & wake all waiters
        `close_workflow` / `after_run_teardown` --> drain workspace reclamation & flush final `report.md`
    """

    supports_standby = True
    supports_progress_charts: ClassVar[bool] = True
    WORKSPACES_DIR_NAME: ClassVar[str] = "workspaces"
    owns_exploration_pool: ClassVar[bool] = True
    QUOTA_RECOVERY_POLL_INTERVAL_SECONDS: ClassVar[float] = 1.5
    COUPLED_BUDGET_POLL_INTERVAL_SECONDS: ClassVar[float] = 3.0

    attached_parent: TaskPoolWorkflow | None = None
    knowledge_live_sidecar: Any = None

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize shared session stores, lifecycle events, and composed single-owner controllers."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.workspaces_directory = (self.session_directory / self.WORKSPACES_DIR_NAME).resolve()
        self.overview_report_path = (self.session_directory / "report.md").resolve()
        self.task = Task(self.session_directory, auto_start_clock=False)
        exploration_db_path = (
            self.session_directory / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        )
        self.exploration_pool = ExplorationPool(
            self.session_directory,
            read_only=(not self.owns_exploration_pool and not exploration_db_path.is_file()),
            elapsed_clock=lambda: self.task.elapsed_seconds,
        )
        self.exploration_pool.clear_open_active_work_spans()
        self.frontier_brief_path = (
            self.exploration_pool.directory / FRONTIER_BRIEF_FILENAME
        ).resolve()
        self.knowledge_store = KnowledgeStore(
            self.session_directory,
            package_roots=(self.effective_knowledge_roots() or self.knowledge_dirs),
        )
        self.coordinator: Any = None
        self.coordinator_wake_event = asyncio.Event()
        self.coordinator_decision_log: list[str] = []
        self.coordinator_open_watchpoints: list[str] = []
        self.active_event = asyncio.Event()
        self.was_activated = False
        self.stop_requested = asyncio.Event()
        self.operator_pause_reason: str | None = None
        self.can_clear_task_stop = False
        self.resume_guidance_sent = False
        self.watchdog_sidecar_running = False
        self.watchdog_wake = asyncio.Event()
        self._watchdog_wake_reasons: list[str] = []
        self._watchdog_urgent_reasons: set[str] = set()
        self._watchdog_accountability_queue: list[tuple[str, str]] = []
        self.team_quotas = TeamQuotaController(self)
        self.budget_guard = CoupledBudgetGuard(self)
        self.report_publisher = TaskReportPublisher(self)
        self.exploration_pool.on_update = self.request_report_refresh
        if self.owns_exploration_pool and not self.exploration_pool.read_only:
            self.exploration_pool.on_settled = self.report_publisher.request_workspace_reclamation

    # ------------------------------------------------------------------
    # Read-only session, prompt, handoff, and closeout queries
    # ------------------------------------------------------------------

    def has_owned_exploration_pool(self) -> bool:
        """Return `True` when this workflow owns its local session `ExplorationPool` and reports."""
        return self.owns_exploration_pool and self.attached_parent is None

    def is_resident_coordinator_enabled(self) -> bool:
        """Return `True` when this top-level workflow runs the 5-state resident `Coordinator` loop."""
        return bool(self.uses_resident_coordinator and self.attached_parent is None)

    def is_concluding_as_completed(
        self,
        active_exception: BaseException | None = None,
    ) -> bool:
        """Return whether this workflow is concluding naturally (`COMPLETED`) rather than pausing."""
        if self.run_settlement.is_latched:
            return self.run_settlement.is_completed
        if (
            self.pausing_on_shutdown
            or active_exception is not None
            or self.operator_pause_reason is not None
            or bool(self.stop_reason)
            or self.stop_requested.is_set()
            or self.is_operator_host_stopping()
        ):
            return False
        task_stop = self.task.recorded_stop
        return task_stop is not None and task_stop.is_natural_completion

    def effective_team_roles(
        self,
        roles: Mapping[str, list[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Normalize declared role allocations into effective `AgentScheduler` role tables."""
        return {name: list(allocs) for name, allocs in roles.items()}

    def extra_prompt_context(self) -> dict[str, Any]:
        """Return extra template variables exposed to every `render_role_prompt` call."""
        return {}

    def global_situation_snapshot(self) -> str:
        """Build a zero-LLM read-only Stigmergy snapshot for `Coordinator` operator interactions."""
        return build_session_overview(self)

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Return existing task-pool session reference files (excluding inline `operator_intent.md`)."""
        if agent.role_name == "Checker":
            return ()
        paths: list[Path] = []
        intent_path = operator_intent_file_path(self.session_directory)
        shared_dir = intent_path.parent
        if shared_dir.is_dir():
            with suppress(OSError):
                for doc in sorted(shared_dir.glob("*.md")):
                    if (
                        doc.is_file()
                        and not doc.name.startswith(".")
                        and doc.name != OPERATOR_INTENT_FILENAME
                        and doc not in paths
                    ):
                        paths.append(doc)
                        if len(paths) >= 6:
                            break
        if self.frontier_brief_path.is_file() and self.frontier_brief_path not in paths:
            paths.append(self.frontier_brief_path)
        return tuple(paths)

    def handoff_sections(self, agent: BaseAgent) -> tuple[HandoffSection, ...]:
        """Return non-duplicated task revision directives and `operator_intent.md` pointer for non-blind roles."""
        if agent.role_name == "Checker":
            return ()
        directive_lines: list[str] = []
        intent_path = operator_intent_file_path(self.session_directory)
        if (current_rev := self.task.current_task) is not None:
            intent_exists = intent_path.is_file()
            rev_path = current_rev.revision_file_path.resolve()
            if intent_exists:
                directive_lines.append(
                    f"- Active task revision: r{current_rev.revision_number} (`{rev_path}`)"
                )
            else:
                full_goal = " ".join(current_rev.task_submission.goal.split())
                directive_lines.append(
                    f"- Task r{current_rev.revision_number} (`{rev_path}`): {full_goal}"
                )
            if joined_stops := "; ".join(
                " ".join(str(c).split())
                for c in current_rev.task_submission.constraints.stop_conditions
                if str(c).strip()
            ):
                directive_lines.append(f"- Stop conditions: {joined_stops}")
            if current_rev.task_submission.task_comments and not intent_exists:
                for comment in current_rev.task_submission.task_comments:
                    if cleaned := " ".join(str(comment).split()):
                        directive_lines.append(f"- Task comment: {cleaned}")
        directive_lines.extend(build_operator_intent_pointer_lines(self.session_directory))
        return (("Task Requirements & Notes", tuple(directive_lines)),) if directive_lines else ()

    def has_pending_closeout_request(self) -> bool:
        """Return `True` when a candidate closeout audit is persisted and awaiting Coordinator sign-off."""
        return False

    def pending_closeout_candidate_id(self) -> str | None:
        """Return the exploration item ID currently awaiting `VERIFY_CLOSEOUT`, if any."""
        return None

    def describe_pending_closeout_request(self) -> str:
        """Describe a persisted closeout audit request after `forersi resume`."""
        cid = self.pending_closeout_candidate_id()
        return (
            f"Resumed closeout audit for candidate `#{cid}`; verify deliverables against `shared/operator_intent.md`."
            if cid
            else "Resumed session closeout audit; verify deliverables against `shared/operator_intent.md`."
        )

    def build_coordinator_candidate_context(self, candidate_id: str | None) -> str:
        """Format concise primary path pointers for `candidate_id` on `Coordinator` turns."""
        if not candidate_id:
            return ""
        with suppress(Exception):
            item = self.exploration_pool.get(candidate_id)
            item_dir = self.exploration_pool.item_directory(candidate_id, item.name)
            ws_clause = (
                f", workspace=`{item.code_workspace_path}`" if item.code_workspace_path else ""
            )
            return (
                f"Candidate `#{candidate_id}` (`{item.name}`, status=`{item.status}`): "
                f"item_dir=`{item_dir}`{ws_clause}"
            )
        return f"Candidate `#{candidate_id}`"

    def live_protected_workspace_ids(self) -> set[str]:
        """Return candidate IDs whose checkouts are actively bound to runtime tasks or hooks."""
        cid = self.pending_closeout_candidate_id()
        return {str(cid)} if cid else set()

    def apply_coordinator_prompt_defaults(
        self,
        template: str,
        merged: dict[str, Any],
    ) -> None:
        """Populate single-owner `overview_report_path` and `coordinator/` prompt context defaults."""
        if template.startswith(("coordinator/", "watchdog/", "supervisor/")):
            merged.setdefault("overview_report_path", self.overview_report_path)
        else:
            merged.pop("overview_report_path", None)
        if template.startswith("coordinator/"):
            is_fresh_initial_parse = (
                template == "coordinator/parse_task.j2"
                and self.task.current_task is None
                and self.exploration_pool.is_empty()
            )
            merged.setdefault(
                "global_situation_snapshot",
                "" if is_fresh_initial_parse else self.global_situation_snapshot(),
            )
            merged.setdefault(
                "discoverable_skills",
                discover_unmounted_session_skills(self.working_directory, self.session_skills),
            )
            merged.setdefault(
                "discoverable_knowledge",
                discover_unmounted_session_knowledge(
                    self.working_directory,
                    self.session_knowledge,
                ),
            )

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template` from `prompts_dirs` with shared session paths and stores."""
        intent_file = operator_intent_file_path(self.session_directory)
        merged: dict[str, Any] = {
            "session_directory": self.session_directory,
            "workspaces_directory": self.workspaces_directory,
            "shared_directory": self.shared_directory,
            "shared_docs": self.shared_docs,
            "shared_cache": self.shared_cache,
            "knowledge_store": self.knowledge_store,
            "operator_intent_path": intent_file,
            "operator_intent_exists": intent_file.is_file(),
            "core_principles_disk_path": (PRINCIPLES_DIR / "core_principles.j2").resolve(),
            "frontier_brief_path": self.frontier_brief_path,
            "reference_sessions": self.reference_sessions,
            "session_skills": self.session_skills,
            "session_skills_directory": (
                (self.session_skills_root / "skills").resolve() if self.session_skills else None
            ),
            "session_knowledge": self.session_knowledge,
            "session_knowledge_directory": (
                self.session_knowledge_root.resolve() if self.session_knowledge else None
            ),
            **self.extra_prompt_context(),
        }
        self.apply_coordinator_prompt_defaults(template, merged)
        if context:
            merged.update(context)
        return super().render_role_prompt(template, merged, exploration_id=exploration_id)

    @staticmethod
    def same_task_requirements(
        first: TaskRevision | None,
        second: TaskRevision | None,
    ) -> bool:
        """Return `True` when `first` and `second` share identical non-scheduling task requirements."""
        if first is None or second is None:
            return False
        if first is second:
            return True
        return first.task_submission.model_dump(
            exclude=_SCHEDULING_TASK_FIELDS
        ) == second.task_submission.model_dump(exclude=_SCHEDULING_TASK_FIELDS)

    @staticmethod
    async def wait_for_first_signal(*signals: Coroutine[Any, Any, object]) -> None:
        """Wait for the first coroutine in `signals` to finish and cancel/drain all siblings."""
        waiters = tuple(asyncio.create_task(sig) for sig in signals)
        try:
            await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for waiter in waiters:
                if not waiter.done():
                    waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)

    # ------------------------------------------------------------------
    # Activation, revision, stop/pause, teardown, and seat resolution
    # ------------------------------------------------------------------

    async def activate_from_coordinator(
        self,
        *,
        preserve_pause_at_cost: bool = False,
    ) -> None:
        """Promote a standby or awaiting-update workflow into live `RUNNING` execution."""
        if self.standby or self.stop_reason:
            from forersi.workflow_runtimes.handoffs.quota_recovery import activate_due_quota_profile

            activate_due_quota_profile(self.session_directory)
        self.task.reload_external_revisions()
        if self.task.current_task is not None and not self.subworkflow_reparse_task:
            await self.team_quotas.apply_saved_task_quotas(self.task.current_task)
        if self.standby:
            self.budget_guard.consume_operator_pause_on_activation(
                preserve_pause_at_cost=preserve_pause_at_cost
            )
        else:
            self.budget_guard.sync_external_pause_at_cost(force=True)
        self.operator_pause_reason = None
        self.stop_reason = None
        self.can_clear_task_stop = bool(self.subworkflow_reparse_task)
        if self.standby:
            self.standby = False
            self.resume = True
        if not self.storage_abandoned:
            await self.usage_ledger.ensure_node_usage_loaded_async()
        if self.on_resumed is not None:
            self.on_resumed()
        if self.coordinator is not None and self.coordinator.state in (
            AgentState.PAUSED,
            AgentState.QUOTA_EXHAUSTED,
            AgentState.FAILED,
            AgentState.RETIRED,
        ):
            self.set_harness_auth_required(self.coordinator.agent_runtime.harness_name, False)
            await self.coordinator.set_state(AgentState.READY)
        self.was_activated = True
        self.active_event.set()
        self.report_publisher.request_workspace_reclamation()
        self.save_checkpoint()
        self.publish_agent_states()
        await sync_workflow_sidebar_panes(self)

    async def wait_until_active(self) -> None:
        """Block until `active_event` or `stop_requested` fires."""
        if self.active_event.is_set() or self.stop_requested.is_set():
            return
        await self.wait_for_first_signal(
            self.active_event.wait(),
            self.stop_requested.wait(),
        )

    async def on_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply externally persisted `TaskRevision` updates (such as live UI budget/model edits)."""
        await self.team_quotas.apply_saved_task_quotas(revision)
        has_revision_auto_resume = (
            revision.task_submission.constraints.auto_resume_on_quota_reset is not None
        )
        sync_live_session_record_flags(
            self,
            sync_auto_resume=has_revision_auto_resume,
            auto_resume_configured=has_revision_auto_resume,
        )
        self.request_report_refresh()

    async def on_standby_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply external `TaskRevision` quota updates and refresh states/panes while in `standby`."""
        await self.team_quotas.apply_saved_task_quotas(revision)
        self.publish_agent_states(paused_all=self.standby)
        await sync_workflow_sidebar_panes(self)

    def on_turn_fault_pause(self, stop_reason: str) -> None:
        """Latch `report_outcome` and save `checkpoint.json` when pausing on a recoverable turn fault."""
        if not self.report_outcome or self.report_outcome == self.operator_pause_reason:
            self.report_outcome = stop_reason
        self.save_checkpoint()

    def after_operator_stop(self, *, finish_task: bool) -> None:
        """Wake subclass monitors after `request_operator_stop` or `enter_operator_pause` latches shutdown."""
        _ = finish_task

    def enter_operator_pause(self, reason: str) -> None:
        """Latch a clean resumable operator pause without recording a terminal `TaskStop`."""
        self.operator_pause_reason = reason
        self.stop_reason = reason
        self.report_outcome = reason
        self.shutting_down = True
        mark_workflow_stopping_mode(self, "pause")
        self._wake_all_for_shutdown()
        self.after_operator_stop(finish_task=False)

    def request_operator_stop(
        self,
        reason: str,
        *,
        finish_task: bool = False,
    ) -> Literal["paused", "finished"]:
        """Record a resumable operator pause (`finish_task=False`) or task stop (`finish_task=True`)."""
        if self.run_settlement.is_latched:
            self.shutting_down = True
            self._wake_all_for_shutdown()
            self.after_operator_stop(finish_task=False)
            return "paused"
        cleaned = reason.strip() or ("Stopped by operator" if finish_task else "Paused by operator")
        if finish_task and self.task.current_task is not None:
            self.standby = False
            self.was_activated = True
            stop = self.task.record_operator_stop(cleaned)
            self.stop_reason = stop.reason
            self.report_outcome = stop.reason
            mode: Literal["paused", "finished"] = "finished"
        else:
            if self.was_activated or self.prior_state != WorkflowState.COMPLETED:
                self.operator_pause_reason = f"Paused by user request: {cleaned}"
                self.stop_reason = self.operator_pause_reason
            mode = "paused"
        self.shutting_down = True
        mark_workflow_stopping_mode(self, "finish" if finish_task else "pause")
        self._wake_all_for_shutdown()
        self.after_operator_stop(finish_task=finish_task)
        return mode

    def notify_host_cancellation(self) -> None:
        """Wake active pool, sidecar, and Coordinator waiters immediately on host cancellation."""
        self._wake_all_for_shutdown()

    async def close_workflow(self) -> None:
        """Close `Task` submission intake, drain single-flight workspace reclamation, and wake monitors."""
        self._wake_all_for_shutdown()
        await self.report_publisher.drain_workspace_reclamation()

    async def after_run_teardown(self) -> None:
        """Flush `<session>/report.md` or `<session>/runtime/usage.json` after member sessions close."""
        if self.standby or self.storage_abandoned:
            return
        if self.task.current_task is not None and self.has_owned_exploration_pool():
            outcome_text = (
                self.report_outcome
                or (self.task.recorded_stop.reason if self.task.recorded_stop else None)
                or self.stop_reason
            )
            await self.report_publisher.publish_task_report(outcome=outcome_text)
        else:
            await self.flush_usage_async(
                active_seconds=self.task.elapsed_seconds,
                items=(self.exploration_pool.list() if self.has_owned_exploration_pool() else ()),
                force=True,
            )

    def on_session_knowledge_refreshed(self) -> None:
        """Refresh `knowledge_store.package_roots`, `runtime/workflow.json`, and `report.md` after snapshotting."""
        self.knowledge_store.package_roots = self.effective_knowledge_roots() or self.knowledge_dirs
        record_path = session_record_file(self.session_directory)
        try:
            record = read_json_object(record_path)
            if record is not None:
                record["knowledge"] = [kb.slug for kb in self.session_knowledge]
                write_private_text(record_path, json.dumps(record, indent=2) + "\n")
        except OSError as error:
            logger.warning(
                "Failed to update session knowledge metadata at {}: {}", record_path, error
            )
        self.request_report_refresh()

    def request_report_refresh(self) -> None:
        """Mark `<session>/report.md` dirty and wake the background report publisher (thread-safe)."""
        self.report_publisher.request_report_refresh()

    def request_workspace_reclamation(self) -> None:
        """Schedule single-flight coalesced background reclamation of settled workspaces (thread-safe)."""
        self.report_publisher.request_workspace_reclamation()

    def on_usage_updated(self, summary: SessionUsageSummary) -> None:
        """Enforce cumulative whole-task, coupled outer+inner, spend-pause, and per-harness caps."""
        self.budget_guard.on_usage_updated(summary)

    def on_coupled_budget_snapshot(
        self,
        eff: EffectiveSessionBudgetSnapshot | None,
    ) -> EffectiveSessionBudgetSnapshot | None:
        """Apply a pre-computed `EffectiveSessionBudgetSnapshot` in memory without disk I/O."""
        return self.budget_guard.apply_coupled_snapshot(eff)

    def poll_pause_at_cost_limit(
        self,
        *,
        coupled_snapshot: EffectiveSessionBudgetSnapshot | None = None,
    ) -> None:
        """Re-evaluate local or authoritative outer `pause_at_cost_usd` against effective spend."""
        self.budget_guard.poll_pause_at_cost_limit(coupled_snapshot=coupled_snapshot)

    async def handle_harness_budget_exhausted(self, harness_key: str, reason: str) -> None:
        """Fail over active role quotas off `harness_key`, or pause if no healthy harness remains."""
        has_fallback = await self.agent_scheduler.report_harness_exhausted(harness_key, reason)
        if not has_fallback and not self.shutting_down and not self.run_settlement.is_latched:
            self.stop_reason = (
                f"Per-harness budget reached ({reason}) and no fallback harness is configured."
            )
            self.operator_pause_reason = self.stop_reason
            self.report_outcome = self.stop_reason
            self.run_settlement.latch_outcome(
                self,
                completed=False,
                report_outcome=self.stop_reason,
            )
            self._wake_all_for_shutdown()
            self.after_operator_stop(finish_task=False)

    @classmethod
    async def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize an already-paused pool session offline from `forersi stop` or the UI."""
        await finalize_paused_pool_session_stop(cls, session_directory, reason)

    @classmethod
    def reset_paused_stop_checkpoint(cls, session_directory: Path) -> None:
        """Hook for subclasses to clear pending inboxes/cycle state in `checkpoint.json` on offline stop."""
        _ = session_directory

    def resolve_workgroup_seat_name(
        self,
        workgroup_name: str,
        role_prefix: str,
        seat_number: int,
        *,
        explicit_name: str | None = None,
        rebase_paths: bool = False,
    ) -> str:
        """Sync `checkpoint.retired_records` onto `workgroup_name` and resolve the active logical seat name."""
        group = self.workgroups.ensure(workgroup_name)
        prefix = f"{workgroup_name}/"
        retired_map = getattr(getattr(self, "checkpoint", None), "retired_records", {})
        if isinstance(retired_map, Mapping):
            for full_key, raw_paths in retired_map.items():
                if full_key.startswith(prefix) and full_key not in group.retired_records:
                    group.retired_records[full_key] = tuple(
                        Path(
                            rebase_session_internal_path(p, self.session_directory)
                            if rebase_paths
                            else p
                        )
                        for p in raw_paths
                    )
        clean_explicit = (explicit_name or "").strip()
        if clean_explicit and not group.is_member_retired(clean_explicit):
            return clean_explicit
        historical_names = tuple(
            ag_name
            for wg_name, ag_name in discover_saved_members(self.session_directory)
            if wg_name == workgroup_name
        )
        if clean_explicit:
            return group.allocate_successor_member_name(
                clean_explicit,
                historical_names=historical_names,
            )
        return group.resolve_logical_seat_member_name(
            role_prefix,
            seat_number,
            historical_names=historical_names,
        )

    # ------------------------------------------------------------------
    # Resident Coordinator, Watchdog, Knowledge, and pool-mutation hooks
    # ------------------------------------------------------------------

    def emit_coordinator_event(
        self,
        *,
        kind: CoordinatorEventKind,
        summary: str,
        source: str = "workflow",
        candidate_id: str | None = None,
        coalesce_key: str = "",
        relay_to_team: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path | None:
        """Persist a cross-process `CoordinatorEvent` on disk and wake any in-process resident Coordinator."""
        path = enqueue_coordinator_event(
            self.session_directory,
            kind=kind,
            summary=summary,
            source=source,
            candidate_id=candidate_id,
            coalesce_key=coalesce_key,
            relay_to_team=relay_to_team,
            metadata=metadata,
        )
        self.coordinator_wake_event.set()
        return path

    async def maybe_emit_periodic_coordinator_events(self) -> None:
        """Zero-token hook polled during `RESIDENT_WATCH` to emit hysteresis-gated Coordinator events."""

    def enqueue_coordinator_followup_directions(
        self,
        directions: Sequence[str],
        *,
        source_summary: str = "",
    ) -> None:
        """Record follow-up exploration or deliverable directions emitted by resident `Coordinator`."""
        _ = directions, source_summary

    async def apply_coordinator_closeout_verdict(
        self,
        *,
        approved: bool,
        summary: str,
        followup_directions: Sequence[str] = (),
    ) -> dict[str, object]:
        """Settle `VERIFY_CLOSEOUT` by executing deferred closeout hooks + `TaskStop` or resuming work."""
        _ = followup_directions
        if approved and self.task.recorded_stop is None:
            rev = self.task.current_task
            self.task.record_stop(
                TaskStop(
                    cause="condition",
                    reason="Coordinator verified final closeout",
                    revision_number=rev.revision_number if rev is not None else 1,
                    evidence=summary,
                )
            )
        return {"approved": approved, "summary": summary}

    def notify_intent_ambiguity(self, note: str, *, source: str = "sidecar-watchdog") -> None:
        """Deliver a non-blocking task-requirement ambiguity or shared-constraint escalation to `Coordinator`."""
        cleaned = note.strip()
        if not cleaned or self.shutting_down:
            return
        if self.is_resident_coordinator_enabled():
            digest = hashlib.sha256(" ".join(cleaned.split()).encode("utf-8")).hexdigest()[:12]
            self.emit_coordinator_event(
                kind="escalation_request",
                source=source,
                summary=cleaned,
                coalesce_key=f"ambiguity:{source}:{digest}",
            )
            return
        if self.coordinator is not None:
            self.coordinator.deliver_inbox_message(cleaned, sender=source)

    def record_upstream_graduation_note(
        self,
        note: str,
        *,
        source: str = "sidecar-watchdog",
        review_number: int | None = None,
        inspected_paths: Sequence[str] = (),
    ) -> Path:
        """Append a deduplicated workflow/harness/runtime gap to `<session>/shared/upstream_graduation.md`."""
        handoff_path = (self.shared_directory / "upstream_graduation.md").resolve()
        handoff_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        cleaned = note.strip()
        if not cleaned:
            return handoff_path
        existing = (
            handoff_path.read_text(encoding="utf-8", errors="replace")
            if handoff_path.is_file()
            else ""
        )
        if " ".join(cleaned.split()) not in " ".join(existing.split()):
            stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
            header = (
                "# Upstream Graduation Handoff\n\n"
                f"- Session: `{self.session_directory.resolve()}`\n\n"
                "## Verified Workflow, Harness, and Runtime Gaps\n"
            )
            base = existing.rstrip() if existing.strip() else header.rstrip()
            rev_tag = f" check-in #{review_number}" if review_number is not None else ""
            evidence = ", ".join(f"`{p}`" for p in list(inspected_paths)[:6] if str(p).strip())
            lines = [f"\n\n### [{stamp}] `{source}`{rev_tag}", cleaned]
            if evidence:
                lines.append(f"- Primary evidence: {evidence}")
            write_private_text(handoff_path, base + "\n".join(lines) + "\n")
        if not self.shutting_down:
            digest = hashlib.sha256(" ".join(cleaned.split()).encode("utf-8")).hexdigest()[:12]
            self.emit_coordinator_event(
                kind="intent_notice",
                source=source,
                summary=f"Recorded upstream graduation note in `{handoff_path}`: {cleaned}",
                coalesce_key=f"upstream_graduation:{digest}",
                relay_to_team=False,
            )
        return handoff_path

    async def relay_operator_intent_update(
        self,
        notice: str,
        *,
        sender: str = "coordinator",
    ) -> list[str]:
        """Relay an `operator_intent.md` update from `Coordinator` to running team members and `Checker`."""
        _ = notice, sender
        return []

    def record_node_queued_wait(self, exploration_id: str, wait_seconds: float) -> None:
        """Optional single-owner hook crediting lock-queue wait seconds onto `exploration_id`."""
        _ = (exploration_id, wait_seconds)

    def mark_watchdog_sidecar_running(self, *, running: bool) -> None:
        """Record whether the attached `sidecar-watchdog` subworkflow is currently active."""
        self.watchdog_sidecar_running = running

    def request_watchdog_review(self, reason: str, *, urgent: bool = False) -> None:
        """Wake attached `sidecar-watchdog` on an explicit anomaly or Checker rejection signal."""
        cleaned = reason.strip()
        if cleaned:
            if cleaned not in self._watchdog_wake_reasons:
                self._watchdog_wake_reasons.append(cleaned)
            if urgent:
                self._watchdog_urgent_reasons.add(cleaned)
        self.watchdog_wake.set()

    def consume_watchdog_wake_reasons(self) -> tuple[str, ...]:
        """Drain pending explicit anomaly wake reasons for attached `sidecar-watchdog`."""
        self.watchdog_wake.clear()
        reasons = tuple(self._watchdog_wake_reasons)
        self._watchdog_wake_reasons.clear()
        return reasons

    def consume_watchdog_urgent_reasons(self) -> frozenset[str]:
        """Drain explicit wake reasons marked `urgent=True` since the last Watchdog poll."""
        urgent_set = frozenset(self._watchdog_urgent_reasons)
        self._watchdog_urgent_reasons.clear()
        return urgent_set

    def record_checker_directional_rejection(self, exploration_id: str, reason: str) -> None:
        """Queue a `premise_or_bloat` Checker rejection for Watchdog joint-accountability review."""
        self._watchdog_accountability_queue.append((exploration_id, reason))
        if self.watchdog_sidecar_running:
            self.request_watchdog_review(
                f"Checker rejected candidate #{exploration_id} on premise_or_bloat; check joint accountability.",
                urgent=True,
            )

    def consume_watchdog_accountability_faults(
        self,
        observed_node_ids: Sequence[str],
    ) -> list[tuple[str, str]]:
        """Pop `(node_id, reason)` pairs where `Watchdog` previously passed `node_id` via `observe`."""
        observed = set(observed_node_ids)
        matched = [pair for pair in self._watchdog_accountability_queue if pair[0] in observed]
        self._watchdog_accountability_queue.clear()
        return matched

    def notify_knowledge_curation_progress(self) -> None:
        """Wake attached `AttachedKnowledgeLiveSidecar` when settled candidates or intervals change."""
        kb_sidecar = self.knowledge_live_sidecar
        if not self.shutting_down and kb_sidecar is not None:
            kb_sidecar.notify_progress()

    def on_coordinator_resumed(self) -> None:
        """Wake waiting role loops after `Coordinator.resume_workflow` activates execution."""
        notify_fn = getattr(self, "notify_operator_interrupt", None)
        if callable(notify_fn):
            notify_fn()

    def request_knowledge_curation_flush(
        self,
        *,
        reason: str = "",
        scout_focus: str | None = None,
        flush_unsettled_batch: bool = True,
        target_layer: Literal["auto", "inner", "outer"] = "auto",
    ) -> None:
        """Request an immediate `AttachedKnowledgeLiveSidecar` curation flush and/or scout."""
        _ = (reason, target_layer)
        kb_sidecar = self.knowledge_live_sidecar
        if self.shutting_down or kb_sidecar is None:
            return
        if flush_unsettled_batch:
            kb_sidecar.request_flush(scout_focus=scout_focus)
        elif scout_focus and scout_focus.strip():
            kb_sidecar.request_scout(scout_focus)

    def apply_coordinator_knowledge_curation_directive(
        self,
        *,
        reason: str,
        flush_knowledge_curation: bool = False,
        knowledge_scout_focus: str | None = None,
        target_layer: Literal["auto", "inner", "outer"] | None = None,
    ) -> dict[str, object]:
        """Dispatch Coordinator `flush_knowledge_curation` / `knowledge_scout_focus` and format response fields."""
        clean_focus = " ".join((knowledge_scout_focus or "").split()) or None
        if flush_knowledge_curation or clean_focus is not None:
            self.request_knowledge_curation_flush(
                reason=reason,
                scout_focus=clean_focus,
                flush_unsettled_batch=bool(flush_knowledge_curation),
                target_layer=target_layer or "auto",
            )
        else:
            self.notify_knowledge_curation_progress()
        out: dict[str, object] = {
            "knowledge_curation_flushed": bool(flush_knowledge_curation),
            "knowledge_scout_focus": clean_focus,
        }
        if target_layer is not None:
            out["knowledge_target_layer"] = target_layer
        return out

    def apply_watchdog_pool_mutations(
        self,
        *,
        invalidate_node_ids: Sequence[str],
        demote_mature_node_ids: Sequence[str],
        reason: str,
        active_id_attr: str = "",
    ) -> tuple[list[str], list[str]]:
        """Invalidate flawed measurements or demote `mature` candidates synchronously."""
        ckpt = getattr(self, "checkpoint", None)
        invalidated: list[str] = []
        demoted: list[str] = []
        for raw_id in invalidate_node_ids:
            eid = raw_id.strip().lstrip("#")
            if eid and eid != BASELINE_ID:
                with suppress(FileNotFoundError):
                    self.exploration_pool.invalidate_measurements(
                        eid,
                        f"Watchdog invalidated measurements: {reason}",
                    )
                    invalidated.append(eid)
                    if (
                        ckpt is not None
                        and active_id_attr
                        and getattr(ckpt, active_id_attr, None) == eid
                        and self.exploration_pool.get(eid).status != "mature"
                    ):
                        setattr(ckpt, active_id_attr, None)
        for raw_id in demote_mature_node_ids:
            eid = raw_id.strip().lstrip("#")
            if eid and eid != BASELINE_ID:
                with suppress(FileNotFoundError):
                    item = self.exploration_pool.get(eid)
                    if item.status == "mature":
                        self.exploration_pool.update(
                            eid,
                            status="retired",
                            adopted_conditions=[],
                            branch_stop_reason=f"Demoted by Watchdog: {reason}",
                        )
                        demoted.append(eid)
                        if (
                            ckpt is not None
                            and active_id_attr
                            and getattr(ckpt, active_id_attr, None) == eid
                        ):
                            setattr(ckpt, active_id_attr, None)
        return invalidated, demoted

    # ------------------------------------------------------------------
    # Internal shutdown waiter wakeup
    # ------------------------------------------------------------------

    def _wake_all_for_shutdown(self) -> None:
        """Close task intake and set every workflow wait event symmetrically on stop or cancel."""
        self.task.close_submissions()
        self.stop_requested.set()
        self.coordinator_wake_event.set()
        self.active_event.set()
        self.report_publisher.wake_for_shutdown()
