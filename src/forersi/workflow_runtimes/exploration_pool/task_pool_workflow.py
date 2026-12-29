# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared `Task` + `ExplorationPool` workflow base class and `Coordinator` lifecycle primitives.

Both Task-layer workflows (`TaskDefaultWorkflow`, `TaskInferenceWorkflow`) and Workflow-layer RSI workflows
(`RsiDefaultWorkflow`) operate over the same session stores (`Task`, `ExplorationPool`,
`SharedDocs`, `KnowledgeStore`), standby/resume/stop control files, singleflight `report.md` /
`frontier_brief.md` publishing, and entry `Coordinator` task intake. `TaskPoolWorkflow` and
`BaseCoordinatorAgent` own that shared session lifecycle in one place so concrete workflows only
implement their role orchestration and domain validation rules.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Collection, Coroutine, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, TypeVar

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field, ValidationError

from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from forersi.agent_runtimes.authentication import (
    STANDBY_HARNESS_MODELS,
    default_effort_for_harness_model,
    default_harness_allocation_model,
    default_harness_effort,
    has_fast_local_harness_credentials,
    normalize_and_validate_harness_model_effort,
)
from forersi.agent_runtimes.base_runtime import member_pane_key
from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.agent_runtimes.usage.pricing import resolve_model_pricing
from forersi.agent_runtimes.usage.summary import (
    MemberUsage,
    SessionUsageSummary,
    build_session_usage_summary,
    collect_session_usage,
    format_token_count,
    format_usd,
    normalize_short_harness,
    save_session_usage,
)
from forersi.config import (
    AgentConfig,
    CanonicalHarness,
    Config,
    WorkflowConfig,
    user_pricing_path,
)
from forersi.sessions.snapshots import (
    snapshot_external_baseline_workspace,
    snapshot_portable_harness_storage,
)
from forersi.utils.paths import read_json_object, write_private_text
from forersi.utils.prompt_renderer import merge_prompts, render_prompt_from_dirs
from forersi.utils.terminal import call_terminal_rpc, run_terminal, terminal_session_snapshot
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow, monotonic_max_token_usage
from forersi.workflow_runtimes.evaluation.metrics import FRONTIER_BRIEF_FILENAME
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationPool,
)
from forersi.workflow_runtimes.exploration_pool.coordinator_loop import (
    CoordinatorEventKind,
    CoordinatorStep,
    coordinator_events_path,
    enqueue_coordinator_event,
    pop_coordinator_events,
    write_coordinator_register,
)
from forersi.workflow_runtimes.exploration_pool.task import (
    Task,
    TaskConstraints,
    TaskRevision,
    TaskStop,
    TaskSubmission,
    check_team_backends_ready,
    find_unpriced_budget_models,
    read_task_budgets,
    write_discovered_landmarks,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    CADENCE_CONSTRAINT_FIELDS,
    CADENCE_DEFAULT_VALUES,
    is_cadence_override_superseded,
    knowledge_curation_requests_path,
    pop_knowledge_curation_request,
    read_latest_task_revision_with_number,
    read_task_cadence_revisions,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.handoffs.briefing import (
    TURN1_DISK_VERIFICATION_CONTRACT,
    HandoffSection,
    Turn1Briefing,
    VerifiedFact,
    write_pending_turn1_briefing,
)
from forersi.workflow_runtimes.handoffs.turn_errors import (
    TURN_RUNTIME_EXCEPTIONS,
    AgentStepSubmissionError,
    extract_quota_errors,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    OPERATOR_INTENT_FILENAME,
    split_operator_intent_document,
)
from forersi.workflow_runtimes.knowledge.store import (
    KnowledgeStore,
    discover_persisted_session_knowledge_roots,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    EffectiveSessionBudgetSnapshot,
    read_parent_outer_session_dir,
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.runtime.run_settlement import drain_tasks_uncancelled
from forersi.workflow_runtimes.runtime.workflow_runner import (
    WorkflowRunner,
    operator_pause_record_path,
    read_operator_pause_state,
    write_operator_pause_state,
)
from forersi.workflow_runtimes.state_graph import ExpectedToolCalls
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspaces.reclamation import reclaim_retired_workspaces

CoordinatorT = TypeVar("CoordinatorT", bound="BaseAgent")

SESSION_RECOVERY_COALESCE_KEY = "session_recovery"
SCHEDULING_TASK_FIELDS: dict[str, Any] = {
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
OPERATOR_INTENT_STATE_FILENAME = ".operator-intent-revision.json"
LEAD_STANDBY_ROLE_NAMES: frozenset[str] = frozenset(
    {"Supervisor", "Maintainer", "Checker", "Watchdog", "Auditor", "Knowledge"}
)

__all__ = [
    "BaseCoordinatorAgent",
    "SubmissionFileInput",
    "TaskPoolWorkflow",
    "TaskSubmissionInput",
    "bump_operator_intent_revision",
    "commit_coordinator_task_submission",
    "coordinator_events_path",
    "coordinator_transcript_paths",
    "enqueue_coordinator_event",
    "extract_operator_raw_texts",
    "format_operator_steering_directive",
    "is_task_charter_intent_source",
    "normalize_and_validate_team_allocations",
    "operator_intent_digest",
    "operator_intent_file_path",
    "record_operator_intent",
    "record_task_submission_intent",
    "resolve_coordinator_task_submission",
    "resume_pool_workflow",
    "scrub_unauthorized_quota_switches",
    "stop_pool_workflow",
]

TaskSubmissionInput = Annotated[
    TaskSubmission | None,
    Field(
        description=(
            "Inline `TaskSubmission` payload (omit or leave null when passing `submission_file`)."
        )
    ),
]
SubmissionFileInput = Annotated[
    str | None,
    Field(
        description=(
            "Path (relative to the session directory or absolute) to a UTF-8 JSON file containing "
            "the `TaskSubmission` object. Recommended for detailed, CJK, or shell-quoted task specs "
            "(especially on `agy`) so large nested payloads are never dropped in transit."
        )
    ),
]


class TaskPoolWorkflow(BaseWorkflow):
    """Shared `Task` + `ExplorationPool` workflow lifecycle, standby/resume control, and reporting.

    Lifecycle owned by `TaskPoolWorkflow`:
        `__init__` --> bind `Task`, `ExplorationPool`, `SharedDocs`, `KnowledgeStore`, & report dirty triggers
        `start_coordinator_or_standby`
            +-- `self.standby` --> dormant `Coordinator` + `mount_saved_member_panes`
            +-- active launch  --> focused entry `Coordinator`
        background watchers:
            `watch_stop_requests`   --> `.stop-request` (`pause` | `finish`) -> `request_operator_stop`
            `watch_resume_requests` --> `.resume-request` -> auto-activate or wake `Coordinator`
            `publish_task_reports`  --> singleflight shielded `write_task_report` + `flush_usage`
    """

    supports_standby = True
    supports_progress_charts: ClassVar[bool] = True
    WORKSPACES_DIR_NAME: ClassVar[str] = "workspaces"
    owns_exploration_pool: ClassVar[bool] = True

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize shared session stores, standby/stop events, and coalesced report triggers."""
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
        self.report_requested = asyncio.Event()
        self.report_lock = asyncio.Lock()
        self.frontier_brief_lock = asyncio.Lock()
        self.report_publisher_active = False
        self.report_dirty_seq = 0
        self.report_flushed_seq = 0
        self.last_published_kb_sig: tuple[tuple[str, int, int], ...] = ()
        self.cached_standby_targets: tuple[tuple[CanonicalHarness, str, str], ...] | None = None
        self._watchdog_quota_overrides: tuple[int, dict[str, int | Literal["unlimited"]]] = (0, {})
        self.watchdog_sidecar_running = False
        self.watchdog_wake = asyncio.Event()
        self._watchdog_wake_reasons: list[str] = []
        self._watchdog_urgent_reasons: set[str] = set()
        self._watchdog_accountability_queue: list[tuple[str, str]] = []
        self._workspace_reclaim_dirty = False
        self._workspace_reclaim_task: asyncio.Task[None] | None = None
        self._operator_pause_file_sig: tuple[int, int, int] | None = None
        self._outer_operator_pause_cache: tuple[
            Path | None, tuple[int, int, int] | None, tuple[int, float] | None
        ] = (None, None, None)
        self._live_outer_pause_latch: tuple[Path, int, float] | None = None
        self._event_loop: asyncio.AbstractEventLoop | None = None
        with suppress(RuntimeError):
            self._event_loop = asyncio.get_running_loop()
        self.exploration_pool.on_update = self.request_report_refresh
        if self.owns_exploration_pool and not self.exploration_pool.read_only:
            self.exploration_pool.on_settled = self.request_workspace_reclamation
        self.knowledge_store.on_update = self.request_report_refresh

    def has_owned_exploration_pool(self) -> bool:
        """Return `True` when this workflow owns its local session `ExplorationPool` and reports."""
        return self.owns_exploration_pool and getattr(self, "attached_parent", None) is None

    def on_turn_fault_pause(self, stop_reason: str) -> None:
        """Latch `report_outcome` and save `checkpoint.json` when pausing on a recoverable turn fault."""
        if not self.report_outcome or self.report_outcome == self.operator_pause_reason:
            self.report_outcome = stop_reason
        self.save_checkpoint()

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
            await self.publish_task_report(outcome=outcome_text)
        else:
            self.flush_usage(
                active_seconds=self.task.elapsed_seconds,
                items=(self.exploration_pool.list() if self.has_owned_exploration_pool() else ()),
                force=True,
            )

    def on_session_knowledge_refreshed(self) -> None:
        """Refresh `self.knowledge_store.package_roots`, `runtime/workflow.json`, and `report.md` after dynamic knowledge snapshotting."""
        if hasattr(self, "knowledge_store"):
            self.knowledge_store.package_roots = (
                self.effective_knowledge_roots() or self.knowledge_dirs
            )
        record_path = (
            WorkflowRunner.runtime_directory(self.session_directory)
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        try:
            record = read_json_object(record_path)
            if record is not None:
                record["knowledge"] = [kb.slug for kb in self.session_knowledge]
                write_private_text(record_path, json.dumps(record, indent=2) + "\n")
        except OSError as error:
            logger.warning(
                "Failed to update session knowledge metadata at {}: {}", record_path, error
            )
        if hasattr(self, "report_requested"):
            self.request_report_refresh()

    async def start_coordinator_or_standby(
        self,
        coordinator_class: type[CoordinatorT],
        workspace_id: str,
        *,
        saved_coordinator_name: str | None = None,
    ) -> CoordinatorT:
        """Start `coordinator_class` live, or mount dormant standby panes when `self.standby` is set."""
        from forersi.agent_runtimes import get_agent_runtime_class
        from forersi.agent_runtimes.usage.saved_transcript import mount_saved_member_panes
        from forersi.workflow_runtimes.monitoring.member_snapshot import (
            read_preserved_pause_member_states,
        )

        is_completed_standby = self.standby and self.prior_state == WorkflowState.COMPLETED
        if self.standby:
            expected_coord = saved_coordinator_name or coordinator_class.role_name.lower()
            global_wg = self.workgroups.global_workgroup.workgroup_name
            base_coord_key = member_pane_key(global_wg, expected_coord)
            coord_key = (
                f"forersi.inner.{self.subworkflow_pane_prefix}.{base_coord_key}"
                if self.subworkflow_pane_prefix
                else base_coord_key
            )
            await self.focus_work_progress_if_viewing_key(coord_key)
            active_paused = set() if is_completed_standby else self.paused_checkpoint_members()
            preserved_states = read_preserved_pause_member_states(
                self.runtime_directory,
                active_paused_members=active_paused,
            )
            if is_completed_standby:
                preserved_states = {
                    pair: st for pair, st in preserved_states.items() if st == "failed"
                }
            prior_coord_state = preserved_states.get((global_wg, expected_coord))
            if prior_coord_state == "failed":
                coord_initial_state = AgentState.FAILED
            elif is_completed_standby:
                coord_initial_state = AgentState.RETIRED
            elif prior_coord_state == "quota_exhausted":
                coord_initial_state = AgentState.QUOTA_EXHAUSTED
            else:
                coord_initial_state = AgentState.PAUSED
                if prior_coord_state == "auth_required":
                    entry_harness = normalize_short_harness(
                        get_agent_runtime_class(self.default_agent_config.harness).harness_name
                    )
                    if entry_harness:
                        self.auth_required_harnesses.add(entry_harness)
            coordinator, _ = await asyncio.gather(
                self.start_entry_agent(
                    coordinator_class,
                    workspace_id,
                    focus_pane=False,
                    dormant=True,
                    initial_state=coord_initial_state,
                ),
                mount_saved_member_panes(
                    self.terminal_session_name,
                    self.session_directory,
                    workspace_id,
                    paused_members=active_paused,
                    member_states=preserved_states or None,
                    role_configs=self.saved_standby_role_configs(),
                    skip_members=((global_wg, expected_coord),),
                    inner_session_name=self.subworkflow_pane_prefix,
                ),
            )
            coordinator.on_entry_activated = self.on_standby_coordinator_activated
        else:
            coordinator = await self.start_entry_agent(
                coordinator_class,
                workspace_id,
                focus_pane=(self.subworkflow_pane_prefix is None),
                initial_state=None,
            )
            if self.resume:
                live_states = self.saved_live_member_states()
                fallback_state = (
                    "retired" if (live_states or self.paused_checkpoint_members()) else "sleeping"
                )
                await mount_saved_member_panes(
                    self.terminal_session_name,
                    self.session_directory,
                    workspace_id,
                    member_states=live_states,
                    default_state=fallback_state,
                    role_configs=self.saved_standby_role_configs(),
                    skip_members=(
                        (
                            self.workgroups.global_workgroup.workgroup_name,
                            coordinator.agent_name,
                        ),
                    ),
                    inner_session_name=self.subworkflow_pane_prefix,
                )
        self.coordinator = coordinator
        self.workgroups.global_workgroup.saved_agent_names[coordinator_class.role_name] = (
            coordinator.agent_name
        )
        if self.standby:
            if is_completed_standby:
                self.publish_agent_states(completed_all=True)
            else:
                self.publish_agent_states(paused_all=True)
        else:
            self.save_checkpoint()
            self.publish_agent_states()
        return coordinator

    async def focus_work_progress_if_viewing_key(self, managed_key: str) -> None:
        """Move attached viewport focus back to `Work progress` before mounting `managed_key` in standby `PAUSED`.

        Ensures a session transitioning directly from active execution into `standby` presents
        `Work progress` while `coordinator` rests dormant in `PAUSED`, so clicking `coordinator`
        in the sidebar reliably emits `pane.focused` and wakes its interactive CLI into `READY`.
        """
        session_name = self.terminal_session_name
        with suppress(OSError, ValueError, RuntimeError):
            snapshot = await terminal_session_snapshot(session_name)
            if snapshot is None:
                return
            raw_viewed = snapshot.get("viewed_pane_ids")
            raw_panes = snapshot.get("panes")
            if not isinstance(raw_viewed, list) or not isinstance(raw_panes, list):
                return
            viewed_ids = {str(v) for v in raw_viewed}
            coord_pane_id = next(
                (
                    str(entry["pane_id"])
                    for entry in raw_panes
                    if isinstance(entry, dict)
                    and entry.get("managed_key") == managed_key
                    and entry.get("pane_id")
                ),
                None,
            )
            if coord_pane_id is None or coord_pane_id not in viewed_ids:
                return
            progress_pane_id = next(
                (
                    str(entry["pane_id"])
                    for entry in raw_panes
                    if isinstance(entry, dict)
                    and entry.get("managed_key") == Config.WORK_PROGRESS_PANE_KEY
                    and entry.get("pane_id")
                ),
                None,
            )
            if (
                progress_pane_id
                and progress_pane_id != coord_pane_id
                and await call_terminal_rpc(
                    session_name, "pane.focus", {"pane_id": progress_pane_id}
                )
                is None
            ):
                await run_terminal(
                    ["pane", "focus", progress_pane_id], session_name, capture_output=True
                )

    def on_standby_coordinator_activated(self) -> None:
        """Greet and orient the user when clicking a dormant standby Coordinator wakes it to `READY`."""
        if (
            self.shutting_down
            or self.active_event.is_set()
            or self.resume_guidance_sent
            or (
                self.task.current_task is None
                and self.task.recorded_stop is None
                and not self.stop_reason
                and self.prior_state != WorkflowState.COMPLETED
            )
        ):
            return
        self.subflow_tasks.create_task(self.prompt_coordinator_for_resume_decision())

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
        from forersi.workflow_runtimes.handoffs.register import build_operator_intent_pointer_lines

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

    def effective_team_roles(
        self,
        roles: Mapping[str, list[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Normalize declared role allocations into effective `AgentScheduler` role tables."""
        return {name: list(allocs) for name, allocs in roles.items()}

    def effective_revision_team_roles(
        self,
        revision: TaskRevision | None = None,
    ) -> dict[str, list[AgentAllocation]]:
        """Return `effective_team_roles` for `revision` with same-revision Watchdog quota overrides applied."""
        active_rev = revision or self.task.current_task
        if active_rev is None:
            return {}
        roles_map = self.effective_team_roles(active_rev.task_submission.agent_team.roles)
        override_rev, overrides = self._watchdog_quota_overrides
        if overrides and override_rev == active_rev.revision_number:
            allowed_roles = {*self.agent_roles, *self.companion_role_names} - {"Coordinator"}
            for role_name, target_quota in overrides.items():
                if role_name in allowed_roles:
                    self._repair_role_quota(roles_map, role_name, target_quota)
        return roles_map

    async def resolve_standby_harness_targets(
        self,
    ) -> tuple[tuple[CanonicalHarness, str, str], ...]:
        """Discover locally installed and authenticated standby `(harness, lead_model, pool_model)` targets.

        Cached per workflow process so multi-hour runs automatically fail over across other
        locally signed-in backends (`codex`, `claude`, `antigravity`, `pi`) without pausing or
        dropping warm compute reservations when one harness hits a rolling quota window.
        """
        if self.cached_standby_targets is not None:
            return self.cached_standby_targets
        if os.environ.get("FORERSI_ENABLE_STANDBY_FAILOVER") != "1":
            self.cached_standby_targets = ()
            return ()

        fast_candidates: list[tuple[CanonicalHarness, str, str]] = []
        for hk, lead_m, pool_m in STANDBY_HARNESS_MODELS:
            installed, has_creds = has_fast_local_harness_credentials(hk)
            if hk == "antigravity" and installed and not has_creds:
                from forersi.agent_runtimes.antigravity.runtime import AntigravityAgentRuntime

                has_creds = bool(
                    AntigravityAgentRuntime.session_gemini_api_keys(self.session_directory)
                )
            if installed and has_creds:
                fast_candidates.append((hk, lead_m, pool_m))

        async def verify_candidate(
            candidate: tuple[CanonicalHarness, str, str],
        ) -> tuple[CanonicalHarness, str, str] | None:
            hk, lead_m, pool_m = candidate
            rt_cls = get_agent_runtime_class(hk)
            try:
                async with asyncio.timeout(5.0):
                    lead_ok = await rt_cls.can_open_standby(
                        model=lead_m,
                        session_dir=self.session_directory,
                    )
                    pool_ok = (
                        lead_ok
                        if pool_m == lead_m
                        else await rt_cls.can_open_standby(
                            model=pool_m,
                            session_dir=self.session_directory,
                        )
                    )
                if lead_ok and pool_ok:
                    return candidate
            except (TimeoutError, OSError, ValueError, RuntimeError):
                return None
            return None

        verified = (
            await asyncio.gather(*(verify_candidate(cand) for cand in fast_candidates))
            if fast_candidates
            else ()
        )
        self.cached_standby_targets = tuple(item for item in verified if item is not None)
        return self.cached_standby_targets

    async def with_standby_harness_allocations(
        self,
        effective_roles: Mapping[str, Sequence[AgentAllocation]],
        *,
        constraints: TaskConstraints | None = None,
    ) -> dict[str, list[AgentAllocation]]:
        """Append `quota=0` standby allocations for verified signed-in fallback harnesses onto active roles."""
        normalized: dict[str, list[AgentAllocation]] = {
            role_name: list(allocs) for role_name, allocs in effective_roles.items()
        }
        targets = await self.resolve_standby_harness_targets()
        if not targets:
            return normalized

        require_priced = constraints is not None and constraints.cost_budget is not None
        blocked_harnesses: set[str] = set(self.agent_scheduler.exhausted_harnesses)
        blocked_harnesses.update(self.task.exhausted_harness_budgets())
        if constraints is not None:
            for harness_key, harness_budget in constraints.normalized_harness_budgets().items():
                if harness_budget.token_budget == 0 or (
                    harness_budget.cost_budget is not None and harness_budget.cost_budget <= 0.0
                ):
                    blocked_harnesses.add(harness_key)

        default_harness = canonical_harness_name(self.default_agent_config.harness)
        for role_name, allocs in normalized.items():
            if role_name == "Coordinator" or not any(item.quota != 0 for item in allocs):
                continue
            present = {
                canonical_harness_name(item.harness)
                if item.harness is not None
                else default_harness
                for item in allocs
            }
            is_lead_role = role_name in LEAD_STANDBY_ROLE_NAMES
            for hk, lead_m, pool_m in targets:
                if hk in present or hk in blocked_harnesses:
                    continue
                chosen_model = lead_m if is_lead_role else pool_m
                if require_priced and resolve_model_pricing(chosen_model) is None:
                    continue
                allocs.append(
                    AgentAllocation(
                        harness=hk,
                        model=chosen_model,
                        effort=default_harness_effort(hk),
                        quota=0,
                    )
                )
                present.add(hk)
        return normalized

    def _repair_role_quota(
        self,
        roles: dict[str, list[AgentAllocation]],
        role: str,
        quota: int | Literal["unlimited"],
    ) -> None:
        """Apply one Watchdog total across the role's ordered model allocations.

        Shrink from the tail and grow the last active allocation, as in the budget UI.
        Keep standby rows and their specialties available for backend failover.
        """
        allocations = roles.get(role)
        if not allocations:
            donor = next((a for group in roles.values() for a in group if a.quota != 0), None)
            if donor is not None:
                fallback_alloc = donor.model_copy(
                    update={"quota": quota, "specialty": "", "skills": (), "knowledge": ()}
                )
            else:
                fallback_model = self.config.entry_model or default_harness_allocation_model(
                    self.config.harness_or_default,
                    session_directory=self.session_directory,
                )
                fallback_alloc = AgentAllocation(
                    model=fallback_model,
                    effort=self.config.entry_effort
                    or default_effort_for_harness_model(
                        self.config.harness_or_default,
                        fallback_model,
                        session_directory=self.session_directory,
                    ),
                    quota=quota,
                )
            roles[role] = [fallback_alloc]
            return

        updated = list(allocations)
        last_active = 0
        remaining = quota
        for index, allocation in enumerate(allocations):
            current = allocation.quota
            if current == 0:
                continue
            last_active = index
            if remaining == "unlimited":
                if current == "unlimited":
                    return
                continue
            assigned = remaining if current == "unlimited" else min(remaining, current)
            remaining -= assigned
            if assigned != current:
                updated[index] = allocation.model_copy(update={"quota": assigned})
        if remaining:
            target = updated[last_active]
            total = "unlimited" if remaining == "unlimited" else int(target.quota) + remaining
            updated[last_active] = target.model_copy(update={"quota": total})
        roles[role] = updated

    async def rebalance_team_quotas(
        self,
        role_quotas: Mapping[str, int | Literal["unlimited"]],
        *,
        required_role_names: Collection[str] = (),
        persist_revision: bool = True,
    ) -> dict[str, int | Literal["unlimited"]]:
        """Atomically update role quotas on the active revision (single-owner Coordinator path).

        When `persist_revision=True` (default for Coordinator rebalancing), publishes a
        scheduling-only `TaskRevision` (`agent_team.roles` only, so `same_task_requirements`
        stays `True` with zero worker inbox interruption and full pause/resume persistence).
        When `persist_revision=False` (Watchdog same-revision pool repair), updates the
        in-memory revision override table and refreshes `AgentScheduler` live.
        """
        rev = self.task.current_task
        if not role_quotas or rev is None:
            return {}
        allowed_roles = {*self.agent_roles, *self.companion_role_names} - {"Coordinator"}
        required_set = set(required_role_names)
        prior_rev, prior_overrides = self._watchdog_quota_overrides
        merged_overrides: dict[str, int | Literal["unlimited"]] = (
            dict(prior_overrides) if prior_rev == rev.revision_number else {}
        )
        updated_quotas: dict[str, int | Literal["unlimited"]] = {}
        for raw_role, raw_quota in role_quotas.items():
            role_name = str(raw_role).strip()
            if role_name not in allowed_roles:
                continue
            min_quota = 1 if role_name in required_set else 0
            norm_quota: int | Literal["unlimited"] = (
                "unlimited" if raw_quota == "unlimited" else max(min_quota, int(raw_quota))
            )
            merged_overrides[role_name] = norm_quota
            updated_quotas[role_name] = norm_quota
        if not updated_quotas:
            return {}

        if persist_revision:
            def _apply_role_quotas(
                latest_rev: TaskRevision,
            ) -> dict[str, list[AgentAllocation]]:
                roles_map = self.effective_revision_team_roles(latest_rev)
                for role_name, target_quota in updated_quotas.items():
                    self._repair_role_quota(roles_map, role_name, target_quota)
                return roles_map

            new_rev = self.task.update_team_roles_atomic(_apply_role_quotas)
            if new_rev is None:
                return {}
            updated_team = new_rev.task_submission.agent_team
            effective = await self.with_standby_harness_allocations(
                updated_team.roles,
                constraints=new_rev.task_submission.constraints,
            )
            async with self.agent_scheduler.role_quota_update(
                effective,
                auto_compact_tokens=updated_team.effective_auto_compact_tokens,
                elastic_slots=updated_team.elastic_slots,
            ):
                self._watchdog_quota_overrides = (0, {})
            return updated_quotas

        self._watchdog_quota_overrides = (rev.revision_number, merged_overrides)
        roles_map = self.effective_revision_team_roles(rev)
        team = rev.task_submission.agent_team
        effective = await self.with_standby_harness_allocations(
            roles_map,
            constraints=rev.task_submission.constraints,
        )
        async with self.agent_scheduler.role_quota_update(
            effective,
            auto_compact_tokens=team.effective_auto_compact_tokens,
            elastic_slots=team.elastic_slots,
        ):
            pass
        return updated_quotas

    async def apply_watchdog_role_quotas(
        self,
        role_quotas: Mapping[str, int | Literal["unlimited"]],
        *,
        required_role_names: Collection[str] = (),
    ) -> dict[str, int | Literal["unlimited"]]:
        """Apply Watchdog role quota overrides across multi-model allocations on the active revision."""
        return await self.rebalance_team_quotas(
            role_quotas,
            required_role_names=required_role_names,
            persist_revision=False,
        )

    async def apply_saved_task_quotas(self, revision: TaskRevision) -> None:
        """Restore `AgentScheduler` role quotas and context thresholds from `revision`."""
        self._watchdog_quota_overrides = (0, {})
        sub = revision.task_submission
        team = sub.agent_team
        if sub.constraints.auto_resume_on_quota_reset is not None:
            self.config.auto_resume_on_quota_reset = bool(
                sub.constraints.auto_resume_on_quota_reset
            )
        if team.elastic_slots is not None:
            self.config.elastic_slots = bool(team.elastic_slots)
        effective = await self.with_standby_harness_allocations(
            self.effective_team_roles(team.roles),
            constraints=sub.constraints,
        )
        async with self.agent_scheduler.role_quota_update(
            effective,
            auto_compact_tokens=team.effective_auto_compact_tokens,
            elastic_slots=team.elastic_slots,
        ):
            pass

    async def on_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply externally persisted `TaskRevision` updates (such as live UI budget/model edits)."""
        await self.apply_saved_task_quotas(revision)
        has_revision_auto_resume = (
            revision.task_submission.constraints.auto_resume_on_quota_reset is not None
        )
        sync_live_session_record_flags(
            self,
            sync_auto_resume=has_revision_auto_resume,
            auto_resume_configured=has_revision_auto_resume,
        )
        self.request_report_refresh()

    def extra_prompt_context(self) -> dict[str, Any]:
        """Return extra template variables exposed to every `render_role_prompt` call."""
        return {}

    def global_situation_snapshot(self) -> str:
        """Build a zero-LLM read-only Stigmergy snapshot for `Coordinator` operator interactions."""
        from forersi.workflow_runtimes.monitoring.status_header import (
            build_session_overview,
        )

        return build_session_overview(self)

    def is_resident_coordinator_enabled(self) -> bool:
        """Return `True` when this top-level workflow runs the 5-state resident `Coordinator` loop."""
        return bool(
            self.uses_resident_coordinator and getattr(self, "attached_parent", None) is None
        )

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
            self.coordinator.deliver_inbox_message(
                cleaned,
                sender=source,
            )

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

    async def drain_coordinator_events_if_non_resident(self) -> int:
        """Drain `intent_notice` rows from `coordinator_events.jsonl` on workflows without resident loop."""
        if self.is_resident_coordinator_enabled() or self.coordinator is None or self.shutting_down:
            return 0
        if not self.active_event.is_set():
            return 0
        try:
            events = await asyncio.to_thread(
                pop_coordinator_events,
                self.session_directory,
                kind="intent_notice",
                coalesce_all_of_kind=True,
            )
        except (OSError, TimeoutError) as lock_err:
            logger.warning(
                "Skipping non-resident coordinator event drain due to queue lock/IO error: {}",
                lock_err,
            )
            return 0
        for ev in events:
            self.coordinator.deliver_inbox_message(
                ev.summary,
                sender=ev.source,
                coalesce_key=ev.coalesce_key or None,
            )
            if ev.relay_to_team:
                await self.relay_operator_intent_update(ev.summary, sender=ev.source)
        return len(events)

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
        kb_sidecar = getattr(self, "knowledge_live_sidecar", None)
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
        kb_sidecar = getattr(self, "knowledge_live_sidecar", None)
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

    def _apply_watchdog_cadence_overrides(
        self,
        *,
        max_inflight_syntheses: int | None = None,
        min_non_merge_nodes_between_syntheses: int | None = None,
        impasse_restudy_streak: int | None = None,
        knowledge_curation_interval: int | None = None,
        watchdog_reflection_interval: int | None = None,
        persist_synthesis_fields: bool = False,
    ) -> dict[str, int]:
        """Validate Watchdog cadence values and persist supported `*_override` fields onto `self.checkpoint`."""
        specs: tuple[tuple[str, int | None, int, bool], ...] = (
            ("max_inflight_syntheses", max_inflight_syntheses, 0, persist_synthesis_fields),
            (
                "min_non_merge_nodes_between_syntheses",
                min_non_merge_nodes_between_syntheses,
                0,
                persist_synthesis_fields,
            ),
            ("impasse_restudy_streak", impasse_restudy_streak, 1, persist_synthesis_fields),
            ("knowledge_curation_interval", knowledge_curation_interval, 0, True),
            ("watchdog_reflection_interval", watchdog_reflection_interval, 0, True),
        )
        applied: dict[str, int] = {}
        persisted_any = False
        ckpt: Any = getattr(self, "checkpoint", None)
        for field_name, raw_val, floor, should_persist in specs:
            if raw_val is None:
                continue
            cleaned = max(floor, int(raw_val))
            applied[field_name] = cleaned
            if should_persist and ckpt is not None and hasattr(ckpt, f"{field_name}_override"):
                setattr(ckpt, f"{field_name}_override", cleaned)
                persisted_any = True
        if persisted_any and ckpt is not None:
            rev = self.task.current_task
            ckpt.exploration_policy_revision = rev.revision_number if rev is not None else 1
            self.save_checkpoint()
        if "knowledge_curation_interval" in applied:
            self.notify_knowledge_curation_progress()
        return applied

    def _sync_checkpoint_cadence_overrides(
        self,
        fields: Sequence[str],
        *,
        previous: TaskRevision | None = None,
        current: TaskRevision | None = None,
    ) -> TaskRevision | None:
        """Yield Watchdog cadence overrides on `self.checkpoint` when superseded by `TaskConstraints`."""
        rev = current or self.task.current_task
        ckpt: Any = getattr(self, "checkpoint", None)
        if rev is None or ckpt is None:
            return rev
        tracked = [f for f in fields if hasattr(ckpt, f"{f}_override")]
        if not tracked:
            return rev
        if not any(getattr(ckpt, f"{f}_override", None) is not None for f in tracked):
            if hasattr(ckpt, "exploration_policy_revision"):
                ckpt.exploration_policy_revision = 0
            return rev
        policy_rev = int(getattr(ckpt, "exploration_policy_revision", 0) or 0)
        recorded_rev = (
            next(
                (cand for cand in self.task.task_revisions if cand.revision_number == policy_rev),
                previous,
            )
            if policy_rev > 0
            else previous
        )
        recorded_c = recorded_rev.task_submission.constraints if recorded_rev is not None else None
        curr_c = rev.task_submission.constraints
        explicit_revs = read_task_cadence_revisions(self.session_directory)
        eff_policy_rev = (
            policy_rev
            if policy_rev > 0
            else (previous.revision_number if previous is not None else 0)
        )
        for field_name in tracked:
            if is_cadence_override_superseded(
                field_name,
                policy_revision=eff_policy_rev,
                latest_revision=rev.revision_number,
                current_value=getattr(curr_c, field_name),
                recorded_value=(
                    getattr(recorded_c, field_name) if recorded_c is not None else None
                ),
                explicit_cadence_revisions=explicit_revs,
                has_recorded_revision=(
                    recorded_c is not None if field_name == "knowledge_curation_interval" else True
                ),
            ):
                setattr(ckpt, f"{field_name}_override", None)
        if hasattr(ckpt, "exploration_policy_revision"):
            still_has = any(getattr(ckpt, f"{f}_override", None) is not None for f in tracked)
            ckpt.exploration_policy_revision = rev.revision_number if still_has else 0
        return rev

    def _apply_coordinator_prompt_defaults(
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
            merged.setdefault("discoverable_skills", self.discoverable_optional_skills())
            merged.setdefault(
                "discoverable_knowledge",
                self.discoverable_optional_knowledge(),
            )

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template` from `prompts_dirs` with shared session paths and stores."""
        _ = exploration_id
        from forersi.workflow_runtimes.standards import PRINCIPLES_DIR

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
        self._apply_coordinator_prompt_defaults(template, merged)
        if context:
            merged.update(context)
        return render_prompt_from_dirs(template, self.prompts_dirs, merged)

    async def on_standby_external_task_revision(self, revision: TaskRevision) -> None:
        """Apply external `TaskRevision` quota updates and refresh states/panes while in `standby`."""
        await self.apply_saved_task_quotas(revision)
        self.publish_agent_states(paused_all=self.standby)
        await sync_workflow_sidebar_panes(self)

    async def _poll_external_task_revision(self) -> None:
        """Consume any newly persisted external `TaskRevision` across both live and `standby` modes."""
        ext_rev = self.task.reload_external_revisions()
        if ext_rev is None or self.shutting_down:
            return
        if self.active_event.is_set():
            await self.on_external_task_revision(ext_rev)
        else:
            await self.on_standby_external_task_revision(ext_rev)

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
            await self.apply_saved_task_quotas(self.task.current_task)
        if self.standby:
            self._consume_operator_pause_on_activation(
                preserve_pause_at_cost=preserve_pause_at_cost
            )
        else:
            self._sync_external_pause_at_cost(force=True)
        self.operator_pause_reason = None
        self.stop_reason = None
        self.can_clear_task_stop = bool(self.subworkflow_reparse_task)
        if self.standby:
            self.standby = False
            self.resume = True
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
        self.request_workspace_reclamation()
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

    def is_concluding_as_completed(
        self,
        active_exception: BaseException | None = None,
    ) -> bool:
        """Return whether this workflow is concluding naturally (`COMPLETED`) rather than pausing."""
        if self._run_settlement.is_latched:
            return self._run_settlement.is_completed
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

    def before_finish_operator_stop(self) -> None:
        """Run subclass preparation before recording a terminal operator `TaskStop`."""

    def after_operator_stop(self, *, finish_task: bool) -> None:
        """Wake subclass monitors after `request_operator_stop` latches shutdown."""
        _ = finish_task

    def request_operator_stop(
        self,
        reason: str,
        *,
        finish_task: bool = False,
    ) -> Literal["paused", "finished"]:
        """Record a resumable operator pause (`finish_task=False`) or task stop (`finish_task=True`)."""
        if self._run_settlement.is_latched:
            self.shutting_down = True
            self.task.close_submissions()
            self.stop_requested.set()
            self.coordinator_wake_event.set()
            self.active_event.set()
            self.report_requested.set()
            self.after_operator_stop(finish_task=False)
            return "paused"
        cleaned = reason.strip() or ("Stopped by operator" if finish_task else "Paused by operator")
        if finish_task and self.task.current_task is not None:
            self.before_finish_operator_stop()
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
        self.mark_session_stopping_mode("finish" if finish_task else "pause")
        self.task.close_submissions()
        self.stop_requested.set()
        self.coordinator_wake_event.set()
        self.active_event.set()
        self.report_requested.set()
        self.after_operator_stop(finish_task=finish_task)
        return mode

    def notify_host_cancellation(self) -> None:
        """Wake active pool, sidecar, and Coordinator waiters immediately on host cancellation."""
        self.task.close_submissions()
        self.stop_requested.set()
        self.coordinator_wake_event.set()
        self.active_event.set()
        self.report_requested.set()

    async def close_workflow(self) -> None:
        """Close `Task` submission intake, drain single-flight workspace reclamation, and wake monitors."""
        self.task.close_submissions()
        self.stop_requested.set()
        self.coordinator_wake_event.set()
        self.active_event.set()
        self.report_requested.set()
        self._workspace_reclaim_dirty = False
        if self._workspace_reclaim_task is not None and not self._workspace_reclaim_task.done():
            await drain_tasks_uncancelled((self._workspace_reclaim_task,), cancel=False)
        self._workspace_reclaim_task = None

    def live_protected_workspace_ids(self) -> set[str]:
        """Return candidate IDs whose checkouts are actively bound to runtime tasks or hooks."""
        protected: set[str] = set()
        pending_closeout = getattr(self, "pending_closeout_candidate_id", None)
        if callable(pending_closeout) and (cid := pending_closeout()):
            protected.add(str(cid))
        return protected

    def request_workspace_reclamation(self) -> None:
        """Schedule single-flight coalesced background reclamation of settled workspaces (thread-safe)."""
        if not self.owns_exploration_pool or self.exploration_pool.read_only:
            return
        self._workspace_reclaim_dirty = True
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is not None:
            self._event_loop = running_loop
            self._ensure_workspace_reclaim_task(running_loop)
            return
        loop = self._event_loop
        if loop is not None and not loop.is_closed():
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(self._ensure_workspace_reclaim_task, loop)

    def _ensure_workspace_reclaim_task(self, loop: asyncio.AbstractEventLoop) -> None:
        """Spawn at most one background `_drain_workspace_reclamation` coroutine while active."""
        if self.shutting_down or self.standby or self.storage_abandoned:
            return
        if self._workspace_reclaim_task is None or self._workspace_reclaim_task.done():
            self._workspace_reclaim_task = loop.create_task(
                self._drain_workspace_reclamation(),
                name="reclaim-retired-workspaces",
            )

    async def _drain_workspace_reclamation(self) -> None:
        """Archive `workspace.patch` and reclaim eligible retired/historical checkouts off the event loop."""
        while (
            self._workspace_reclaim_dirty
            and not self.shutting_down
            and not self.standby
            and not self.storage_abandoned
        ):
            self._workspace_reclaim_dirty = False
            protected = frozenset(self.live_protected_workspace_ids())
            reclaim_call = asyncio.create_task(
                asyncio.to_thread(
                    reclaim_retired_workspaces,
                    self.exploration_pool,
                    self.workspaces_directory,
                    protected_parent_ids=protected,
                    shared_cache=self.shared_cache,
                )
            )
            try:
                await asyncio.shield(reclaim_call)
            except asyncio.CancelledError:
                await asyncio.gather(reclaim_call, return_exceptions=True)
                raise
            except (OSError, sqlite3.Error, ValueError, subprocess.SubprocessError) as error:
                logger.warning("Background retired-workspace reclamation skipped: {}", error)

    async def watch_stop_requests(self) -> None:
        """Watch `<session>/runtime/.stop-request`, external task revisions, coupled budgets, and events."""
        request_file = WorkflowRunner.stop_request_path(self.session_directory)
        while not self.shutting_down:
            await self._poll_external_task_revision()
            self._sync_external_pause_at_cost()
            if self.active_event.is_set() and not self.shutting_down:
                self.drain_external_knowledge_curation_requests()
                await self.reconcile_live_quota_recovery()
                eff = self._check_coupled_session_budget_limit()
                self._poll_pause_at_cost_limit(coupled_snapshot=eff)
            if not self.shutting_down:
                if self.is_resident_coordinator_enabled():
                    if coordinator_events_path(self.session_directory).is_file():
                        self.coordinator_wake_event.set()
                else:
                    await self.drain_coordinator_events_if_non_resident()
            if self.shutting_down or self._run_settlement.is_latched:
                return
            if request_file.is_file():
                try:
                    raw = request_file.read_text(encoding="utf-8", errors="replace").strip().lower()
                except OSError:
                    raw = "pause"
                finally:
                    request_file.unlink(missing_ok=True)
                if self.shutting_down or self._run_settlement.is_latched:
                    return
                finish_task = raw == "finish"
                reason = "Stopped from UI" if finish_task else "Paused from UI"
                self.request_operator_stop(reason, finish_task=finish_task)
                return
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)

    def drain_external_knowledge_curation_requests(self) -> bool:
        """Consume cross-process `knowledge_curation_requests.json` once `TaskRevision` #1 is persisted."""
        if self.task.current_task is None:
            return False
        flush_hook = getattr(self, "request_knowledge_curation_flush", None)
        if not callable(flush_hook):
            return False
        if not knowledge_curation_requests_path(self.session_directory).is_file():
            return False
        req = pop_knowledge_curation_request(self.session_directory)
        if req is None:
            return False
        if req.scout_focuses:
            for idx, focus in enumerate(req.scout_focuses):
                flush_hook(
                    reason=req.reason,
                    scout_focus=focus,
                    flush_unsettled_batch=(req.flush_unsettled_batch and idx == 0),
                )
        elif req.flush_unsettled_batch:
            flush_hook(
                reason=req.reason,
                scout_focus=None,
                flush_unsettled_batch=True,
            )
        return True

    async def watch_resume_requests(self) -> None:
        """Watch `<session>/runtime/.resume-request` and client presence while in standby."""
        request_file = WorkflowRunner.resume_request_path(self.session_directory)
        while not self.active_event.is_set() and not self.shutting_down:
            await self._poll_external_task_revision()
            if request_file.is_file():
                try:
                    try:
                        req_mode = (
                            request_file.read_text(encoding="utf-8", errors="replace")
                            .strip()
                            .lower()
                        )
                    except OSError:
                        req_mode = "resume"
                    can_auto_run = (
                        req_mode != "coordinator"
                        and (self.task.current_task is not None or self.config.task is not None)
                        and self.task.recorded_stop is None
                        and self.prior_state != WorkflowState.COMPLETED
                    )
                    if can_auto_run:
                        problem = await check_team_backends_ready(self)
                        if problem is None:
                            await self.activate_from_coordinator(
                                preserve_pause_at_cost=(
                                    req_mode in ("resume_preserve_pause", "auto_resume")
                                )
                            )
                            return
                        if self.coordinator is not None:
                            self.coordinator.add_to_inbox(
                                f"Cannot auto-resume session: {problem} Run `forersi resume` in a "
                                "terminal to authenticate interactively, or update `agent_team.roles` "
                                "with `submit_task`."
                            )
                    if self.coordinator is not None:
                        await self.coordinator.agent_runtime.activate_for_viewer()
                        self.set_harness_auth_required(
                            self.coordinator.agent_runtime.harness_name,
                            False,
                        )
                        if self.coordinator.state in (
                            AgentState.PAUSED,
                            AgentState.QUOTA_EXHAUSTED,
                            AgentState.FAILED,
                            AgentState.RETIRED,
                        ):
                            await self.coordinator.set_state(AgentState.READY)
                        else:
                            self.publish_agent_states()
                            await self.coordinator.agent_runtime.publish_agent_state_to_pane(
                                self.effective_sidebar_state(self.coordinator)
                            )
                        terminal_id = self.coordinator.agent_runtime.terminal_id
                        if terminal_id is not None:
                            await run_terminal(
                                ["agent", "focus", terminal_id],
                                self.coordinator.agent_runtime.terminal_session_name,
                                capture_output=True,
                            )
                        if not self.resume_guidance_sent:
                            self.subflow_tasks.create_task(
                                self.prompt_coordinator_for_resume_decision()
                            )
                finally:
                    request_file.unlink(missing_ok=True)
            if await self.should_exit_unattached_standby(is_active=self.active_event.is_set()):
                self.stop_requested.set()
                return
            await asyncio.sleep(WorkflowConfig.STOP_POLL_INTERVAL_SECONDS)

    def build_resume_notice(
        self,
        needs_operator_update: bool,
        *,
        default_completion_reason: str = "Prior workflow run finished.",
        idle_resume_actions: str = "call `resume_workflow` or `submit_task` to continue.",
    ) -> str:
        """Build a concise natural recovery note orienting the resumed `Coordinator`."""
        revision = self.task.current_task
        rev_clause = (
            f" on task revision {revision.revision_number} (`{revision.revision_file_path.resolve()}`)"
            if revision is not None
            else " before any task submission was accepted"
        )
        recorded_stop = self.task.recorded_stop
        reason = (
            recorded_stop.reason
            if recorded_stop is not None
            else (self.stop_reason or default_completion_reason)
        ).rstrip(".")
        if recorded_stop is None:
            next_action = idle_resume_actions
        elif recorded_stop.cause == "operator":
            next_action = (
                "call `resume_workflow` to continue under the current task, or `submit_task` "
                "to revise requirements."
            )
        elif recorded_stop.cause in ("deadline", "budget"):
            next_action = (
                "call `submit_task` with an updated `time_budget`, `token_budget`, "
                "or `cost_budget` to continue."
            )
        else:
            next_action = (
                "call `submit_task` with updated `stop_conditions` or budgets to continue."
            )
        if self.standby:
            return (
                f"We are paused in standby{rev_clause} ({reason}). "
                "Team execution stays paused until the user confirms how they would like to "
                f"proceed; once confirmed, {next_action}"
            )
        if needs_operator_update:
            return (
                f"This session previously stopped{rev_clause} ({reason}). "
                f"Wait for the user's instructions, then {next_action}"
            )
        return (
            f"Session resumed{rev_clause}; in-flight workgroups and tasks are "
            "continuing where they left off."
        )

    async def prompt_coordinator_for_resume_decision(self) -> None:
        """Greet the operator in the Coordinator pane when a stopped/completed task needs guidance."""
        coordinator = self.coordinator
        if (
            self.resume_guidance_sent
            or coordinator is None
            or self.shutting_down
            or self.active_event.is_set()
        ):
            return
        self.resume_guidance_sent = True
        coordinator.inbox = [
            entry
            for entry in coordinator.inbox
            if entry.get("coalesce_key") != SESSION_RECOVERY_COALESCE_KEY
        ]
        notice = self.build_resume_notice(needs_operator_update=True)
        prompt = (
            f"{notice}\n\n"
            "Briefly summarize in 1-2 sentences why this session previously stopped and ask the "
            "user how they would like to proceed (do not call `resume_workflow` or `submit_task` "
            "until the user confirms their choice)."
        )
        while not self.shutting_down:
            try:
                await coordinator.run_unstructured_turn(prompt, step="resume_guidance")
                break
            except TURN_RUNTIME_EXCEPTIONS as error:
                if await coordinator.try_recover_coordinator_quota(error):
                    continue
                logger.warning("Coordinator resume greeting skipped after turn error: {}", error)
                break

    def _check_coupled_session_budget_limit(
        self,
        own_usage: SessionUsageSummary | None = None,
    ) -> EffectiveSessionBudgetSnapshot | None:
        """Enforce the authoritative outer `TaskRevision` budget across coupled outer+inner RSI processes."""
        if (
            self.shutting_down
            or self.subworkflow_reparse_task
            or self.task.recorded_stop is not None
        ):
            return None
        eff = resolve_effective_session_budget_and_usage(
            self.session_directory,
            own_usage=own_usage if own_usage is not None else self.cached_usage_summary,
            active_seconds=self.task.elapsed_seconds,
        )
        if not eff.is_coupled:
            return eff
        budgets = eff.budgets
        combined = eff.combined_usage
        rev = self.task.current_task
        rev_num = rev.revision_number if rev is not None else 1
        if budgets.cost_budget is not None and combined.total.cost_usd >= budgets.cost_budget:
            self.task.record_stop(
                TaskStop(
                    cause="budget",
                    reason=(
                        f"Combined outer+inner cost budget reached "
                        f"({format_usd(combined.total.cost_usd)} / {format_usd(budgets.cost_budget)})."
                    ),
                    revision_number=rev_num,
                )
            )
        elif (
            budgets.token_budget is not None and combined.total.total_tokens >= budgets.token_budget
        ):
            self.task.record_stop(
                TaskStop(
                    cause="budget",
                    reason=(
                        f"Combined outer+inner token budget reached "
                        f"({format_token_count(combined.total.total_tokens)} / {format_token_count(budgets.token_budget)})."
                    ),
                    revision_number=rev_num,
                )
            )
        elif (
            budgets.time_budget is not None and eff.effective_elapsed_seconds >= budgets.time_budget
        ):
            self.task.record_stop(
                TaskStop(
                    cause="deadline",
                    reason=(
                        f"Combined outer+inner time budget reached "
                        f"({eff.effective_elapsed_seconds:.0f}s / {budgets.time_budget:.0f}s)."
                    ),
                    revision_number=rev_num,
                )
            )
        return eff

    def _stat_operator_pause_file(
        self,
        session_directory: Path | None = None,
    ) -> tuple[int, int, int] | None:
        """Return `(mtime_ns, size, inode)` for `runtime/operator_pause.json`, or `None` if absent."""
        target_dir = self.session_directory if session_directory is None else session_directory
        try:
            st = operator_pause_record_path(target_dir).stat()
            return (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            return None

    def _read_coupled_outer_pause_at_cost(
        self,
        outer_session_dir: Path | None,
    ) -> float | None:
        """Read the authoritative outer session's active `pause_at_cost_usd` watermark safely.

        Only mirrors the outer watermark while the outer session is actively `RUNNING` (and not
        parked with `armed_for_next_resume=True`), or when this inner process already observed that
        exact `(outer_dir, rev)` watermark while the outer session was `RUNNING` before an abrupt
        mid-run outer crash (`INTERRUPTED`). Standalone `forersi resume --session <inner>` while
        the outer session is stopped/standby never inherits a stale unconsumed outer watermark.
        """
        if outer_session_dir is None:
            return None
        resolved_outer = outer_session_dir.resolve()
        sig = self._stat_operator_pause_file(resolved_outer)
        cached_dir, cached_sig, cached_entry = self._outer_operator_pause_cache
        if cached_dir == resolved_outer and cached_sig == sig:
            entry = cached_entry
        else:
            if sig is None:
                entry = None
            else:
                state = read_operator_pause_state(resolved_outer)
                entry = (
                    (state.rev, state.pause_at_cost_usd)
                    if state.pause_at_cost_usd is not None and not state.armed_for_next_resume
                    else None
                )
            self._outer_operator_pause_cache = (resolved_outer, sig, entry)
        if entry is None:
            if (
                self._live_outer_pause_latch is not None
                and self._live_outer_pause_latch[0] == resolved_outer
            ):
                self._live_outer_pause_latch = None
            return None

        outer_rev, outer_target = entry
        observed_state = WorkflowState.UNKNOWN
        with suppress(OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            rec = WorkflowRunner.read_workflow_session(resolved_outer)
            if isinstance(rec, Mapping):
                observed_state = WorkflowState(str(rec.get("state") or WorkflowState.UNKNOWN.value))
        if observed_state == WorkflowState.RUNNING:
            self._live_outer_pause_latch = (resolved_outer, outer_rev, outer_target)
            return outer_target
        if (
            observed_state == WorkflowState.INTERRUPTED
            and self._live_outer_pause_latch == (resolved_outer, outer_rev, outer_target)
        ):
            return outer_target
        return None

    def _resolve_effective_pause_target(
        self,
        coupled_snapshot: EffectiveSessionBudgetSnapshot | None = None,
    ) -> tuple[float | None, bool]:
        """Return `(pause_target_usd, from_outer_watermark)` picking the tighter active ceiling."""
        local_target = self.pause_at_cost_usd
        outer_target: float | None = None
        if (
            coupled_snapshot is not None
            and coupled_snapshot.is_coupled
            and not coupled_snapshot.is_outer_session
            and coupled_snapshot.outer_session_directory is not None
        ):
            outer_target = self._read_coupled_outer_pause_at_cost(
                coupled_snapshot.outer_session_directory
            )
        if local_target is not None and outer_target is not None:
            if outer_target < local_target:
                return outer_target, True
            return local_target, False
        if outer_target is not None:
            return outer_target, True
        if local_target is not None:
            return local_target, False
        return None, False

    def _sync_external_pause_at_cost(self, *, force: bool = False) -> None:
        """Reload `pause_at_cost_usd` when `runtime/operator_pause.json` is updated by TUI or SSH."""
        if self.shutting_down or self.storage_abandoned:
            return
        sig = self._stat_operator_pause_file()
        if not force and sig == self._operator_pause_file_sig:
            return
        self._operator_pause_file_sig = sig
        if sig is None:
            self.pause_at_cost_usd = None
            return
        self.pause_at_cost_usd = read_operator_pause_state(self.session_directory).pause_at_cost_usd

    def _consume_operator_pause_on_activation(self, *, preserve_pause_at_cost: bool) -> None:
        """Reconcile `runtime/operator_pause.json` when transitioning from standby into `RUNNING`."""
        if self.storage_abandoned:
            self.pause_at_cost_usd = None
            return
        disk_state = read_operator_pause_state(self.session_directory)
        next_target = (
            disk_state.pause_at_cost_usd
            if (preserve_pause_at_cost or disk_state.armed_for_next_resume)
            else None
        )
        write_operator_pause_state(
            self.session_directory,
            pause_at_cost_usd=next_target,
            armed_for_next_resume=False,
            triggered_pause=None,
        )
        self.pause_at_cost_usd = next_target
        self._operator_pause_file_sig = self._stat_operator_pause_file()

    def _check_pause_at_cost_limit(
        self,
        current_cost_usd: float,
        *,
        coupled_snapshot: EffectiveSessionBudgetSnapshot | None = None,
    ) -> bool:
        """Trigger a clean lossless review pause once `current_cost_usd` reaches the active watermark."""
        target, from_outer = self._resolve_effective_pause_target(coupled_snapshot)
        if (
            target is None
            or self.shutting_down
            or self.standby
            or self._run_settlement.is_latched
            or current_cost_usd < target
        ):
            return False
        if from_outer:
            self._live_outer_pause_latch = None
        self._trigger_spend_checkpoint_pause(current_cost_usd, target)
        return True

    def _poll_pause_at_cost_limit(
        self,
        *,
        coupled_snapshot: EffectiveSessionBudgetSnapshot | None = None,
    ) -> None:
        """Re-evaluate local or authoritative outer `pause_at_cost_usd` against effective spend."""
        if self.shutting_down or self.standby or self._run_settlement.is_latched:
            return
        eff = coupled_snapshot
        if eff is None:
            eff = resolve_effective_session_budget_and_usage(
                self.session_directory,
                own_usage=self.cached_usage_summary,
                active_seconds=self.task.elapsed_seconds,
            )
        target, _ = self._resolve_effective_pause_target(eff)
        if target is None:
            return
        if eff.is_coupled:
            effective_cost = max(self.task.used_cost_usd, eff.combined_usage.total.cost_usd)
        else:
            cached_cost = (
                self.cached_usage_summary.total.cost_usd
                if self.cached_usage_summary is not None
                else 0.0
            )
            effective_cost = max(self.task.used_cost_usd, cached_cost)
        self._check_pause_at_cost_limit(effective_cost, coupled_snapshot=eff)

    def _trigger_spend_checkpoint_pause(
        self,
        current_cost_usd: float,
        target_cost_usd: float,
    ) -> None:
        """Consume `pause_at_cost_usd`, record operator-only details, and pause cleanly without `TaskStop`."""
        self.pause_at_cost_usd = None
        if not self.storage_abandoned:
            write_operator_pause_state(
                self.session_directory,
                pause_at_cost_usd=None,
                armed_for_next_resume=False,
                triggered_pause=(current_cost_usd, target_cost_usd),
            )
            self._operator_pause_file_sig = self._stat_operator_pause_file()
        neutral_reason = "Paused by user request."
        self.operator_pause_reason = neutral_reason
        self.stop_reason = neutral_reason
        self.report_outcome = neutral_reason
        self.shutting_down = True
        self.mark_session_stopping_mode("pause")
        self.task.close_submissions()
        self.stop_requested.set()
        self.coordinator_wake_event.set()
        self.active_event.set()
        self.report_requested.set()
        self.after_operator_stop(finish_task=False)

    def on_usage_updated(self, summary: SessionUsageSummary) -> None:
        """Enforce cumulative whole-task, coupled outer+inner, one-shot spend-pause, and per-harness caps."""
        if self.shutting_down:
            return
        if self.subworkflow_reparse_task:
            self.task.sync_usage(
                total_tokens=summary.total.total_tokens,
                cost_usd=summary.total.cost_usd,
                by_harness=summary.by_harness,
                priced_tokens=summary.total.priced_tokens,
                unpriced_tokens=summary.total.unpriced_tokens,
            )
            return
        self.task.record_usage(
            total_tokens=summary.total.total_tokens,
            cost_usd=summary.total.cost_usd,
            by_harness=summary.by_harness,
            priced_tokens=summary.total.priced_tokens,
            unpriced_tokens=summary.total.unpriced_tokens,
        )
        eff = self._check_coupled_session_budget_limit(own_usage=summary)
        effective_cost = (
            max(self.task.used_cost_usd, eff.combined_usage.total.cost_usd)
            if eff is not None and eff.is_coupled
            else max(self.task.used_cost_usd, summary.total.cost_usd)
        )
        if self.task.should_stop or self._check_pause_at_cost_limit(
            effective_cost, coupled_snapshot=eff
        ):
            return
        for hk, reason in self.task.exhausted_harness_budgets().items():
            if hk not in self.agent_scheduler.exhausted_harnesses:
                self.subflow_tasks.create_task(self.handle_harness_budget_exhausted(hk, reason))

    async def handle_harness_budget_exhausted(self, harness_key: str, reason: str) -> None:
        """Fail over active role quotas off `harness_key`, or pause if no healthy harness remains."""
        has_fallback = await self.agent_scheduler.report_harness_exhausted(harness_key, reason)
        if not has_fallback and not self.shutting_down and not self._run_settlement.is_latched:
            self.stop_reason = (
                f"Per-harness budget reached ({reason}) and no fallback harness is configured."
            )
            self.operator_pause_reason = self.stop_reason
            self.report_outcome = self.stop_reason
            self._run_settlement.latch_outcome(
                self,
                completed=False,
                report_outcome=self.stop_reason,
            )
            self.task.close_submissions()
            self.stop_requested.set()
            self.active_event.set()
            self.report_requested.set()
            self.after_operator_stop(finish_task=False)

    def request_report_refresh(self) -> None:
        """Mark `<session>/report.md` dirty and wake the background report publisher (thread-safe)."""
        self.report_dirty_seq = max(self.report_dirty_seq, self.report_flushed_seq) + 1
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is not None:
            self._event_loop = running_loop
            self.report_requested.set()
            return
        loop = self._event_loop
        if loop is not None and not loop.is_closed():
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(self.report_requested.set)
                return
        self.report_requested.set()

    async def ensure_fresh_report(self, *, wait_for_full_report: bool | None = None) -> Path:
        """Refresh `frontier_brief.md` immediately and flush or wake `report.md` publication.

        When the background `publish_task_reports` loop is active (and `wait_for_full_report` is
        not `True`), updates `explorations/frontier_brief.md` under its lightweight
        `frontier_brief_lock` (`<20ms`) and wakes `publish_task_reports` asynchronously so
        agent turns and MCP tools never block behind Matplotlib chart rendering. When no
        background publisher is active or during shutdown/finalization, flushes `publish_task_report`
        synchronously.
        """
        kb_dirty = self.knowledge_store.combined_signature() != self.last_published_kb_sig
        report_missing = not self.overview_report_path.is_file()
        is_dirty = self.task.current_task is not None and (
            self.report_requested.is_set()
            or self.report_flushed_seq < self.report_dirty_seq
            or kb_dirty
            or report_missing
            or not self.frontier_brief_path.is_file()
        )
        if is_dirty:
            use_fast_brief = wait_for_full_report is False or (
                wait_for_full_report is None
                and self.report_publisher_active
                and not self.shutting_down
            )
            if use_fast_brief:
                await self.refresh_frontier_brief()
                if kb_dirty or report_missing or self.report_flushed_seq >= self.report_dirty_seq:
                    self.request_report_refresh()
                else:
                    self.report_requested.set()
            else:
                needed_seq = max(self.report_dirty_seq, self.report_flushed_seq) + 1
                self.report_dirty_seq = needed_seq
                self.report_requested.clear()
                await self.publish_task_report(min_seq=needed_seq)
        return self.overview_report_path

    async def refresh_frontier_brief(self, *, outcome: str | None = None) -> None:
        """Refresh `explorations/frontier_brief.md` under `frontier_brief_lock` (decoupled from charts)."""
        if self.storage_abandoned:
            return
        revision = self.task.current_task
        if revision is None:
            return
        effective_outcome = outcome if outcome is not None else self.report_outcome
        async with self.frontier_brief_lock:
            brief_task = asyncio.create_task(
                asyncio.to_thread(
                    self.render_session_frontier_brief,
                    self.exploration_pool,
                    revision.task_submission.goal,
                    outcome=effective_outcome,
                    usage=self.cached_usage_summary,
                    knowledge_store=self.knowledge_store,
                )
            )
            # Invariant: Wait for any in-flight brief/archive write before releasing `frontier_brief_lock`.
            try:
                await asyncio.shield(brief_task)
            except asyncio.CancelledError:
                await asyncio.gather(brief_task, return_exceptions=True)
                raise
            except (OSError, sqlite3.Error, ValueError) as error:
                logger.warning("Could not refresh {}: {}", self.frontier_brief_path, error)

    async def publish_task_reports(self) -> None:
        """Coalesce `ExplorationPool` update signals and refresh `report.md` in the background."""
        self.report_publisher_active = True
        try:
            while not self.shutting_down:
                self.report_requested.clear()
                if self.storage_abandoned or self.task.current_task is None:
                    await self.report_requested.wait()
                    continue
                ok = await self.publish_task_report(min_seq=max(1, self.report_dirty_seq))
                if self.shutting_down:
                    return
                if (not ok and not self.report_requested.is_set()) or (
                    self.report_flushed_seq >= self.report_dirty_seq
                ):
                    await self.report_requested.wait()
        finally:
            self.report_publisher_active = False

    async def publish_task_report(
        self,
        *,
        outcome: str | None = None,
        min_seq: int | None = None,
    ) -> bool:
        """Render `<session>/report.md`, `explorations/frontier_brief.md`, `runtime/usage.json`, and charts."""
        if self.storage_abandoned:
            return False
        revision = self.task.current_task
        if revision is None:
            return False
        effective_outcome = outcome if outcome is not None else self.report_outcome

        async with self.report_lock:
            if (
                outcome is None
                and min_seq is not None
                and self.report_flushed_seq >= min_seq
                and self.overview_report_path.is_file()
                and self.frontier_brief_path.is_file()
            ):
                return True
            if self.pending_usage_handle is not None:
                self.pending_usage_handle.cancel()
                self.pending_usage_handle = None
            self.pending_usage_summary = None
            self.ensure_node_usage_loaded()

            active_secs = self.task.elapsed_seconds
            snap_by_node = dict(self.by_node_usage)
            snap_watermarks = dict(self.member_usage_watermarks)
            snap_ephemeral = tuple(
                m for key, m in self.cached_member_usages.items() if key[2].startswith("ephemeral:")
            )
            role_names = tuple(self.agent_roles.keys())

            now_mono = time.monotonic()
            recently_snapshotted = (
                not self.shutting_down
                and self.last_portable_snapshot_at is not None
                and (now_mono - self.last_portable_snapshot_at) < 5.0
            )
            should_snapshot_harnesses = not recently_snapshotted and (
                effective_outcome is not None
                or self.shutting_down
                or self.last_portable_snapshot_at is None
                or (now_mono - self.last_portable_snapshot_at)
                >= self.PORTABLE_SNAPSHOT_MIN_INTERVAL_SECONDS
            )
            skip_baseline_copy = self.is_operator_host_stopping()

            def render_snapshot() -> SessionUsageSummary:
                if should_snapshot_harnesses:
                    snapshot_portable_harness_storage(self.session_directory)
                items = self.exploration_pool.list()
                usage = collect_session_usage(
                    self.session_directory,
                    role_names=role_names,
                    active_seconds=active_secs,
                    items=items,
                    by_node=snap_by_node,
                    member_watermarks=snap_watermarks,
                )
                if snap_ephemeral:
                    usage = build_session_usage_summary(
                        (*usage.members, *snap_ephemeral),
                        by_node=usage.by_node,
                        member_watermarks=usage.member_watermarks,
                        active_seconds=usage.active_seconds,
                        experiment_seconds=usage.experiment_seconds,
                        experiment_unit_seconds=usage.experiment_unit_seconds,
                    )
                self.render_session_report(
                    self.exploration_pool,
                    revision.task_submission.goal,
                    outcome=effective_outcome,
                    usage=usage,
                    knowledge_store=self.knowledge_store,
                    write_brief=False,
                )
                if not skip_baseline_copy:
                    snapshot_external_baseline_workspace(self.session_directory)
                return usage

            captured_seq = max(1, self.report_dirty_seq)
            publication = asyncio.create_task(asyncio.to_thread(render_snapshot))
            # Invariant: Wait for any in-flight staged file replacement to finish before propagating cancellation.
            try:
                usage_snapshot = await asyncio.shield(publication)
            except asyncio.CancelledError:
                await asyncio.gather(publication, return_exceptions=True)
                raise
            except (OSError, sqlite3.Error, RuntimeError, ValueError, ArithmeticError):
                logger.exception("Could not refresh {}", self.overview_report_path)
                return False
            else:
                merged_members: dict[tuple[str, str, str], MemberUsage] = dict(
                    self.cached_member_usages
                )
                for member in usage_snapshot.members:
                    mkey = (member.workgroup, member.agent, member.harness)
                    existing_m = merged_members.get(mkey)
                    if existing_m is None or (
                        member.usage.total_tokens,
                        member.usage.turns,
                        member.usage.cost_usd,
                    ) >= (
                        existing_m.usage.total_tokens,
                        existing_m.usage.turns,
                        existing_m.usage.cost_usd,
                    ):
                        merged_members[mkey] = member
                self.cached_member_usages = merged_members

                for nid, nusage in usage_snapshot.by_node.items():
                    prev_n = self.by_node_usage.get(nid)
                    self.by_node_usage[nid] = (
                        nusage if prev_n is None else monotonic_max_token_usage(prev_n, nusage)
                    )
                for wkey, wusage in usage_snapshot.member_watermarks.items():
                    prev_w = self.member_usage_watermarks.get(wkey)
                    self.member_usage_watermarks[wkey] = (
                        wusage if prev_w is None else monotonic_max_token_usage(prev_w, wusage)
                    )
                merged_summary = build_session_usage_summary(
                    tuple(self.cached_member_usages.values()),
                    by_node=self.by_node_usage,
                    member_watermarks=self.member_usage_watermarks,
                    active_seconds=max(
                        int(self.task.elapsed_seconds),
                        usage_snapshot.active_seconds or 0,
                    )
                    or usage_snapshot.active_seconds,
                    experiment_seconds=usage_snapshot.experiment_seconds,
                    experiment_unit_seconds=usage_snapshot.experiment_unit_seconds,
                )
                self.cached_usage_summary = merged_summary
                if should_snapshot_harnesses:
                    self.last_portable_snapshot_at = time.monotonic()
                if not self.storage_abandoned and not merged_summary.is_empty:
                    try:
                        save_session_usage(self.session_directory, merged_summary)
                    except OSError as error:
                        logger.warning(
                            "Could not persist session usage summary for {}: {}",
                            self.session_directory,
                            error,
                        )
                await self.refresh_frontier_brief(outcome=effective_outcome)
                self.report_flushed_seq = max(self.report_flushed_seq, captured_seq)
                self.last_published_kb_sig = self.knowledge_store.combined_signature()
                self.notify_usage_listeners(merged_summary)
                return True

    @classmethod
    def _reset_paused_stop_checkpoint(cls, session_directory: Path) -> None:
        """Hook for subclasses to clear pending inboxes/cycle state in `checkpoint.json` on offline stop."""
        _ = session_directory

    @classmethod
    async def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize an already-paused pool session offline from `forersi stop` or the UI."""
        from forersi.workflow_runtimes.base_workflow import redact_worker_budget_figures
        from forersi.workflow_runtimes.exploration_pool import ACTIVE_EXPLORATION_STATUSES
        from forersi.workflow_runtimes.types import BASELINE_ID

        task = Task(session_directory, auto_start_clock=False)
        if task.current_task is None:
            return
        stop = task.record_operator_stop(reason.strip())
        db_path = session_directory / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        has_owned_pool = cls.owns_exploration_pool or db_path.is_file()
        pool = ExplorationPool(
            session_directory,
            read_only=not has_owned_pool,
            elapsed_clock=lambda: task.elapsed_seconds,
        )
        if has_owned_pool:
            pool.clear_open_active_work_spans()
            worker_stop_reason = redact_worker_budget_figures(stop.reason)
            for item in pool.list():
                if item.exploration_id and item.status in ACTIVE_EXPLORATION_STATUSES:
                    baseline_ok = (
                        cls.owns_exploration_pool
                        and item.exploration_id == BASELINE_ID
                        and (
                            not item.experiment_spec
                            or any(m.status == "valid" for m in item.measurements)
                        )
                    )
                    pool.update(
                        item.exploration_id,
                        status="mature" if baseline_ok else "retired",
                        branch_stop_reason=worker_stop_reason,
                    )
        await cls.cleanup_stopped_session_resources(
            session_directory,
            reason=f"Workflow finalized (operator): {stop.reason}",
            retire=True,
        )
        cls._reset_paused_stop_checkpoint(session_directory)
        await asyncio.to_thread(
            cls.finalize_stopped_pool_artifacts,
            session_directory,
            pool,
            task.current_task.task_submission.goal,
            stop.reason,
        )

    @classmethod
    def finalize_stopped_pool_artifacts(
        cls,
        session_directory: Path,
        pool: ExplorationPool,
        goal: str,
        stop_reason: str,
    ) -> None:
        """Update `runtime/workflow.json`, reclaim retired checkouts, and render final `report.md`."""
        record_path = (
            WorkflowRunner.runtime_directory(session_directory) / WorkflowConfig.SESSION_RECORD_NAME
        )
        try:
            record = read_json_object(record_path)
            if record is not None:
                record["state"] = WorkflowState.STOPPED.value
                record["stop_reason"] = stop_reason
                write_private_text(record_path, json.dumps(record, indent=2) + "\n")
        except OSError as error:
            logger.warning("Failed to finalize workflow record at {}: {}", record_path, error)
        with suppress(OSError):
            coordinator_events_path(session_directory).unlink(missing_ok=True)
            knowledge_curation_requests_path(session_directory).unlink(missing_ok=True)
        reclaim_retired_workspaces(
            pool,
            (session_directory / cls.WORKSPACES_DIR_NAME).resolve(),
        )
        persisted_roots = discover_persisted_session_knowledge_roots(session_directory)
        cls.render_session_report(
            pool,
            goal,
            outcome=stop_reason,
            knowledge_store=KnowledgeStore(
                session_directory,
                package_roots=persisted_roots or cls.knowledge_dirs,
            ),
        )

    def _collect_checkpoint_retired_records(
        self,
        seed_records: Mapping[str, Sequence[str]],
    ) -> dict[str, list[str]]:
        """Merge persisted `seed_records` with live `workgroup.retired_records` owning saved transcripts."""
        from forersi.agent_runtimes import find_saved_member_harnesses

        retired_records: dict[str, list[str]] = {
            name: list(paths) for name, paths in seed_records.items()
        }
        for group in tuple(self.workgroups.values()):
            for name, paths in tuple(group.retired_records.items()):
                wg_part, sep, ag_part = name.partition("/")
                wg_name = wg_part.strip() if sep and wg_part.strip() else group.workgroup_name
                ag_name = ag_part.strip() if sep else name.strip()
                if paths or (
                    wg_name
                    and ag_name
                    and find_saved_member_harnesses(self.session_directory, wg_name, ag_name)
                ):
                    retired_records[name] = list(
                        dict.fromkeys((*retired_records.get(name, ()), *(str(p) for p in paths)))
                    )
        return retired_records

    def _restore_common_checkpoint_fields(
        self,
        checkpoint: Any,
        *,
        coordinator_role_name: str = "Coordinator",
    ) -> None:
        """Restore `agent_name_counters`, `retired_records`, `coordinator_name`, and `pending_agent_inboxes`."""
        from forersi.sessions.location import rebase_session_internal_path

        self.coordinator_decision_log = list(getattr(checkpoint, "coordinator_decision_log", ()))
        self.coordinator_open_watchpoints = list(
            getattr(checkpoint, "coordinator_open_watchpoints", ())
        )
        self.agent_scheduler.agent_name_counters.update(checkpoint.agent_name_counters)
        if checkpoint.coordinator_name:
            self.workgroups.global_workgroup.saved_agent_names[coordinator_role_name] = (
                checkpoint.coordinator_name
            )
        for member_name, paths in checkpoint.retired_records.items():
            wg_name, sep, _ = member_name.partition("/")
            group = (
                self.workgroups.global_workgroup
                if not sep or wg_name == self.config.GLOBAL_WORKGROUP_NAME
                else self.workgroups.ensure(wg_name)
            )
            group.retired_records[member_name] = tuple(
                Path(rebase_session_internal_path(p, self.session_directory)) for p in paths
            )
        self.workgroups.restore_pending_inboxes(checkpoint.pending_agent_inboxes)

    def _apply_watchdog_pool_mutations(
        self,
        *,
        invalidate_node_ids: Sequence[str],
        demote_mature_node_ids: Sequence[str],
        reason: str,
        active_id_attr: str = "",
    ) -> tuple[list[str], list[str]]:
        """Invalidate flawed measurements or demote `mature` candidates synchronously."""
        from forersi.workflow_runtimes.types import BASELINE_ID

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
        from forersi.agent_runtimes.usage.saved_transcript import discover_saved_members
        from forersi.sessions.location import rebase_session_internal_path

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

    @staticmethod
    def same_task_requirements(
        first: TaskRevision | None,
        second: TaskRevision | None,
    ) -> bool:
        """Return True when `first` and `second` share identical non-scheduling task requirements."""
        if first is None or second is None:
            return False
        if first is second:
            return True
        return first.task_submission.model_dump(
            exclude=SCHEDULING_TASK_FIELDS
        ) == second.task_submission.model_dump(exclude=SCHEDULING_TASK_FIELDS)


class BaseCoordinatorAgent(BaseAgent):
    """Shared user-facing `Coordinator` entry agent for `TaskPoolWorkflow` subclasses."""

    role_name = "Coordinator"
    activity_kind = "coordinating"
    operator_chat_owned = True
    parse_task_tools = ExpectedToolCalls(step="parse_task", tools=frozenset({"submit_task"}))
    ROTATION_QUIET_SETTLE_SECONDS: ClassVar[float] = 1.2

    def participates_in_node_active_work(self) -> bool:
        """Operator intake and chat turns on `Coordinator` never bind or block exploration nodes."""
        return False

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: TaskPoolWorkflow,
        coordinator_tools: Sequence[Callable[..., Awaitable[Any]]],
    ) -> None:
        """Bind `coordinator_tools` + `rotate_coordinator_session` and render Coordinator prompts."""
        self.workflow: Any = workflow
        self.task = workflow.task
        self.operator_rotation_requested = False
        self.operator_rotation_requested_at = 0.0
        self.operator_rotation_in_flight = False
        tools = [register_agent_tool(tool, workflow=workflow) for tool in coordinator_tools]
        for builtin_tool in (self.resume_workflow, self.stop_workflow):
            if not any(existing.__name__ == builtin_tool.__name__ for existing in tools):
                tools.append(register_agent_tool(builtin_tool, workflow=workflow))
        if not any(tool.__name__ == rotate_coordinator_session.__name__ for tool in tools):
            tools.append(register_agent_tool(rotate_coordinator_session, coordinator=self))
        if workflow.is_resident_coordinator_enabled():
            tools.extend(
                [
                    register_agent_tool(self.complete_escalation_arbitration),
                    register_agent_tool(self.complete_checkpoint_review),
                    register_agent_tool(self.complete_closeout_verification),
                ]
            )
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2", {"role_name": self.role_name}),
                workflow.render_role_prompt(
                    "coordinator/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    def deliver_inbox_message(
        self,
        message: str,
        *,
        sender: BaseAgent | str | None = "workflow",
        coalesce_key: str | None = None,
    ) -> None:
        """Record a non-blocking workflow or outer-layer notice in `Coordinator`'s inbox."""
        cleaned = message.strip()
        if not cleaned:
            return
        self.add_to_inbox(cleaned, sender=sender, coalesce_key=coalesce_key)

    async def resume_workflow(self, *, workflow: TaskPoolWorkflow) -> dict[str, object]:
        """Resume execution of a paused, stopped, or standby workflow session."""
        rev = await resume_pool_workflow(workflow)
        await workflow.activate_from_coordinator()
        workflow.on_coordinator_resumed()
        return {
            "resumed": True,
            "revision_number": rev.revision_number,
            "resumed_revision_number": rev.revision_number,
        }

    async def stop_workflow(
        self,
        reason: str,
        *,
        finish_task: bool = False,
        workflow: TaskPoolWorkflow,
    ) -> dict[str, object]:
        """Pause resumably (`finish_task=False`) or conclude (`finish_task=True`) the active session."""
        cleaned = reason.strip()
        if not cleaned:
            raise ToolError("`reason` must be non-empty.")
        return stop_pool_workflow(workflow, cleaned, finish_task=finish_task)

    def _prepare_coordinator_settlement(
        self,
        tool_name: str,
        summary: str,
        followup_directions: Sequence[str] | None,
    ) -> tuple[str, list[str]]:
        self.require_tool_submission(tool_name)
        cleaned_summary = summary.strip()
        if not cleaned_summary:
            raise ToolError("`summary` must be non-empty.")
        cleaned_dirs = [
            item.strip() for item in (followup_directions or ()) if item and item.strip()
        ]
        return cleaned_summary, cleaned_dirs

    def _finalize_coordinator_settlement(
        self,
        step: CoordinatorStep,
        log_label: str,
        cleaned_summary: str,
    ) -> None:
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
        self.workflow.coordinator_decision_log.append(f"[{stamp}] {log_label}: {cleaned_summary}")
        write_coordinator_register(
            self.workflow,
            active_state=step,
            recent_decisions=tuple(self.workflow.coordinator_decision_log),
            open_watchpoints=tuple(self.workflow.coordinator_open_watchpoints),
        )
        self.workflow.save_checkpoint()

    async def complete_escalation_arbitration(
        self,
        summary: str,
        *,
        clarified_intent_update: str | None = None,
        followup_directions: list[str] | None = None,
    ) -> dict[str, object]:
        """Settle `ARBITRATE_ESCALATION` with a primary-evidence decision and optional team follow-up."""
        cleaned_summary, cleaned_directions = self._prepare_coordinator_settlement(
            "complete_escalation_arbitration", summary, followup_directions
        )
        if clarified_intent_update and clarified_intent_update.strip():
            clarified = clarified_intent_update.strip()
            record_operator_intent(
                self.workflow.session_directory,
                source="Task requirement clarification",
                note=clarified,
            )
            await self.workflow.relay_operator_intent_update(
                clarified,
                sender=self.get_full_name(),
            )
        if cleaned_directions:
            self.workflow.enqueue_coordinator_followup_directions(
                cleaned_directions,
                source_summary=cleaned_summary,
            )
        self._finalize_coordinator_settlement(
            CoordinatorStep.ARBITRATE_ESCALATION, "ARBITRATE_ESCALATION", cleaned_summary
        )
        return {"arbitrated": True, "summary": cleaned_summary}

    async def complete_checkpoint_review(
        self,
        summary: str,
        *,
        aligned_with_user_intent: bool = True,
        followup_directions: list[str] | None = None,
        open_watchpoints: list[str] | None = None,
    ) -> dict[str, object]:
        """Settle `REVIEW_CHECKPOINT` after auditing stage alignment against original user intent and budget."""
        cleaned_summary, cleaned_directions = self._prepare_coordinator_settlement(
            "complete_checkpoint_review", summary, followup_directions
        )
        if open_watchpoints is not None:
            self.workflow.coordinator_open_watchpoints = [
                wp.strip() for wp in open_watchpoints if wp and wp.strip()
            ]
        if not aligned_with_user_intent or cleaned_directions:
            if cleaned_directions:
                self.workflow.enqueue_coordinator_followup_directions(
                    cleaned_directions,
                    source_summary=cleaned_summary,
                )
            await self.workflow.relay_operator_intent_update(
                cleaned_summary,
                sender=self.get_full_name(),
            )
        status_tag = "aligned" if aligned_with_user_intent else "course-corrected"
        self._finalize_coordinator_settlement(
            CoordinatorStep.REVIEW_CHECKPOINT,
            f"REVIEW_CHECKPOINT ({status_tag})",
            cleaned_summary,
        )
        return {"reviewed": True, "aligned_with_user_intent": bool(aligned_with_user_intent)}

    async def complete_closeout_verification(
        self,
        approved: bool,
        summary: str,
        *,
        inspected_primary_paths: list[str] | None = None,
        followup_directions: list[str] | None = None,
    ) -> dict[str, object]:
        """Settle `VERIFY_CLOSEOUT` by approving final closeout hooks + `TaskStop` or returning gaps to workers."""
        cleaned_summary, cleaned_directions = self._prepare_coordinator_settlement(
            "complete_closeout_verification", summary, followup_directions
        )
        for raw_path in (p.strip() for p in (inspected_primary_paths or ()) if p and p.strip()):
            resolved = Path(raw_path).expanduser()
            if not resolved.is_absolute():
                resolved = (self.workflow.session_directory / resolved).resolve()
            if not resolved.exists():
                raise ToolError(
                    f"`inspected_primary_paths` entry `{raw_path}` does not exist on disk."
                )
        if not approved and not cleaned_directions:
            cleaned_directions = [cleaned_summary]
        verdict_tag = "approved" if approved else "rejected_for_followup"
        stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
        self.workflow.coordinator_decision_log.append(
            f"[{stamp}] VERIFY_CLOSEOUT ({verdict_tag}): {cleaned_summary}"
        )
        result = await self.workflow.apply_coordinator_closeout_verdict(
            approved=bool(approved),
            summary=cleaned_summary,
            followup_directions=cleaned_directions,
        )
        write_coordinator_register(
            self.workflow,
            active_state=CoordinatorStep.VERIFY_CLOSEOUT,
            recent_decisions=tuple(self.workflow.coordinator_decision_log),
            open_watchpoints=tuple(self.workflow.coordinator_open_watchpoints),
        )
        self.workflow.save_checkpoint()
        return result

    def request_operator_confirmed_rotation(self, *, from_ui: bool = False) -> dict[str, object]:
        """Arm an operator-confirmed lossless Coordinator refresh for execution on turn settle."""
        self.operator_rotation_requested = True
        self.operator_rotation_requested_at = time.monotonic()
        if not from_ui:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                loop.create_task(self.await_and_execute_operator_rotation())
        return {
            "scheduled": True,
            "instruction": (
                "Reply in one short plain sentence confirming that the Coordinator conversation is "
                "refreshing now with full verbatim user history and live ledgers, and make no "
                "further tool calls."
            ),
        }

    async def await_and_execute_operator_rotation(self) -> None:
        """Poll briefly after `rotate_coordinator_session` so the 1-line acknowledgment settles first."""
        deadline = time.monotonic() + 30.0
        while not self.workflow.shutting_down and time.monotonic() < deadline:
            await asyncio.sleep(0.3)
            if not self.operator_rotation_requested:
                return
            if await self.poll_operator_confirmed_rotation():
                return

    def is_operator_rotation_busy(self) -> bool:
        """Return whether an active turn or recent transcript write is still settling on Coordinator."""
        if (
            self.operator_rotation_in_flight
            or self.foreground_turn_lock.locked()
            or self.agent_runtime.is_operator_turn_busy()
        ):
            return True
        now = time.monotonic()
        if (now - self.operator_rotation_requested_at) < self.ROTATION_QUIET_SETTLE_SECONDS:
            return True
        if (
            self.agent_runtime.last_stream_activity_at > 0.0
            and (now - self.agent_runtime.last_stream_activity_at)
            < self.ROTATION_QUIET_SETTLE_SECONDS
        ):
            return True
        wall_now = time.time()
        for path in self.agent_runtime.conversation_files():
            with suppress(OSError):
                if (wall_now - path.stat().st_mtime) < self.ROTATION_QUIET_SETTLE_SECONDS:
                    return True
        return False

    async def poll_operator_confirmed_rotation(self) -> bool:
        """Execute a pending operator-confirmed Coordinator refresh once the active turn is idle."""
        if (
            not self.operator_rotation_requested
            or self.workflow.shutting_down
            or self.is_operator_rotation_busy()
        ):
            return False
        return await self.execute_operator_confirmed_rotation()

    def build_coordinator_handoff_briefing(self) -> Turn1Briefing:
        """Assemble Payload Class 1 on-disk state anchors alongside deterministic user dialogue heritage."""
        shared_dir = self.workflow.shared_directory
        verified: list[VerifiedFact] = []
        intent_file = shared_dir / "operator_intent.md"
        if intent_file.is_file():
            verified.append(
                VerifiedFact(
                    source=str(intent_file),
                    fact="Live task requirements and active user notes.",
                )
            )
        coord_reg = write_coordinator_register(
            self.workflow,
            active_state=CoordinatorStep.RESIDENT_WATCH,
            recent_decisions=tuple(self.workflow.coordinator_decision_log),
            open_watchpoints=tuple(self.workflow.coordinator_open_watchpoints),
        )
        if coord_reg.is_file():
            verified.append(
                VerifiedFact(
                    source=str(coord_reg),
                    fact="Persistent Coordinator working register across shifts (charter, budget, decisions, open watchpoints).",
                )
            )
        return Turn1Briefing(
            kind="boundary",
            clarified_stage_goal=(
                "Seamless operator-confirmed Coordinator session continuation. Use the verbatim "
                "chronological user prompts, recent visible dialogue window, and live session "
                "ledgers below as your authoritative state anchor so completed earlier requests "
                "are distinguished from active open threads."
            ),
            applicable_principles=(
                "Preserve natural partnership continuity and exact user preferences without "
                "repeating already-answered setup questions.",
                "Decode true user value into `shared/operator_intent.md` and answer status "
                "questions directly from live session state without interrupting healthy workers.",
            ),
            verified_code_and_env_facts=tuple(verified),
            invariants_and_acceptance=(
                TURN1_DISK_VERIFICATION_CONTRACT,
                "Greet the user in one concise natural sentence confirming the refreshed "
                "Coordinator window is ready and aligned with the latest active thread.",
            ),
        )

    def build_store_recovery_handoff_briefing(self) -> Turn1Briefing:
        """Include both `shared/operator_intent.md` and `coordinator_register.md` on store recovery."""
        return self.build_coordinator_handoff_briefing()

    async def execute_operator_confirmed_rotation(self) -> bool:
        """Archive the degraded Coordinator transcript, rebind in place, and deliver Class-1 heritage.

        Rotation flow:
            flush turn usage --> reset_conversation(allow_operator_chat_reset=True)
                             --> rebind_live_entry_pane(focus=False) on `forersi_entry`
                             --> write_pending_turn1_briefing(kind="boundary", Class-1 heritage)
                             --> run_unstructured_turn("coordinator_handoff") into fresh window
        """
        if self.operator_rotation_in_flight or self.workflow.shutting_down:
            return False
        self.operator_rotation_in_flight = True
        self.operator_rotation_requested = False
        try:
            with suppress(OSError, ValueError, sqlite3.Error):
                self.workflow.record_member_turn_usage(self)
            briefing = self.build_coordinator_handoff_briefing()
            reset_ok = await self.reset_conversation(allow_operator_chat_reset=True)
            if not reset_ok:
                return False
            write_pending_turn1_briefing(
                self.workflow.workflow_runtime_directory,
                self.get_full_name(),
                kind="boundary",
                reason="operator_confirmed_coordinator_rotation",
                role=self.role_name,
                planned=True,
                briefing=briefing,
            )
            await self.run_unstructured_turn(
                "Your Coordinator conversation was refreshed on user confirmation. Read the "
                "Dimension-1 immediate shift heritage file (and Dimension-2 cumulative seat "
                "lineage file when multi-shift) listed at the top of your Turn-1 briefing in full "
                "via `read_file`, verify `shared/operator_intent.md` and your Coordinator "
                "register on disk, and post one short natural sentence letting the user know the "
                "refreshed window is ready.",
                step="coordinator_handoff",
            )
            self.workflow.publish_agent_states()
            return True
        finally:
            self.operator_rotation_in_flight = False

    async def receive_task(self) -> None:
        """Parse `--task` once when configured; subsequent Coordinator turns are operator-driven."""
        task_file = self.workflow_config.task
        reparse = bool(getattr(self.workflow, "subworkflow_reparse_task", False))
        if task_file is None or (self.task.current_task is not None and not reparse):
            return
        if self.workflow.standby:
            await self.workflow.wait_until_active()
        reparse = bool(getattr(self.workflow, "subworkflow_reparse_task", False))
        if self.workflow.shutting_down or (self.task.current_task is not None and not reparse):
            return
        from forersi.sessions.location import PORTABLE_TASK_FILENAME
        from forersi.workflow_runtimes.exploration_pool.starter_tasks import builtin_task_data_dir

        startup_task_file = task_file
        if builtin_task_data_dir(task_file) is not None:
            portable_task = (
                self.workflow.session_directory
                / WorkflowConfig.RUNTIME_DIR_NAME
                / "task"
                / PORTABLE_TASK_FILENAME
            )
            if portable_task.is_file() and (portable_task.parent / "data").is_dir():
                startup_task_file = portable_task.resolve()
        submission_path = (
            self.workflow.session_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / "task"
            / "submission.json"
        ).resolve()
        effective_entry_model = (
            self.workflow.config.entry_model or self.workflow.default_agent_config.model
        )
        effective_entry_effort = (
            self.workflow.config.entry_effort
            if self.workflow.config.entry_effort is not None
            else (
                self.workflow.default_agent_config.effort
                if self.workflow.config.entry_model is None
                else None
            )
        )
        startup_intake_block = await asyncio.to_thread(
            _build_startup_intake_context,
            startup_task_file,
            session_directory=self.workflow.session_directory,
            working_directory=self.workflow.working_directory,
            default_harness=canonical_harness_name(self.workflow.default_agent_config.harness),
            default_model=effective_entry_model,
            default_effort=effective_entry_effort,
            entry_model=self.workflow.config.entry_model,
        )
        submission_file_hint = (
            "For detailed, CJK, or shell-quoted task specs (especially on `agy`), write the "
            f"`TaskSubmission` JSON object directly to `{submission_path}` via `write_file` "
            "and call `submit_task(submission_file=...)` instead of nesting the entire payload inline."
        )
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/user.j2",
                    {
                        "viewer_workgroup": self.workgroup.workgroup_name,
                        "viewer_member": self.get_full_name(),
                        "include_shared_messages": False,
                    },
                ),
                self.workflow.render_role_prompt(
                    "coordinator/parse_task.j2",
                    {"startup_task_file": str(startup_task_file)},
                ),
                startup_intake_block,
                submission_file_hint,
            ]
        )
        submitted = False
        while not self.workflow.shutting_down:
            try:
                submitted = await self.request_submission(
                    prompt,
                    self.parse_task_tools,
                    max_attempts=2,
                    retry_prompt=(
                        f"Your task analysis for `{startup_task_file}` is already in context: "
                        f"write the `TaskSubmission` JSON to `{submission_path}` if not yet "
                        "written and call `submit_task(submission_file=...)` directly now without "
                        "repeating prior reads or prose."
                    ),
                )
                break
            except BaseException as error:
                if await self.try_recover_coordinator_quota(error):
                    continue
                if first_recoverable_fault(error) is not None:
                    if not await asyncio.to_thread(self.has_substantive_work_history):
                        try:
                            await self.agent_runtime.discard_unsettled_conversation(
                                rebind_entry_pane=False
                            )
                        except TURN_RUNTIME_EXCEPTIONS as exc:
                            logger.debug(
                                "Failed to discard unsettled Coordinator conversation on recoverable fault for {}: {}",
                                self.get_full_name(),
                                exc,
                            )
                    self.workflow.shutting_down = True
                raise
        if not submitted:
            attempts = min(self.workflow_config.max_attempts, 2)
            raise AgentStepSubmissionError(
                f"{self.agent_name} did not submit {startup_task_file} after {attempts} attempts.",
                agent=self,
                step=self.parse_task_tools.step,
            )
        self.workflow.subworkflow_reparse_task = False

    async def try_recover_coordinator_quota(self, error: BaseException) -> bool:
        """Report Coordinator quota exhaustion and reconnect onto a rotated backup account when available."""
        quota_errors = extract_quota_errors(error)
        if not quota_errors or self.workflow.shutting_down:
            return False
        scheduler = self.workflow.agent_scheduler
        agent_config = self.agent_runtime.agent_config
        harness = canonical_harness_name(agent_config.harness)
        if not quota_errors[0].quota_reported:
            await scheduler.report_quota_exhausted(self, reason=str(quota_errors[0]))
            quota_errors[0].quota_reported = True
        if scheduler.is_pair_exhausted(harness, agent_config.model):
            return False
        if self.state in (
            AgentState.FAILED,
            AgentState.PAUSED,
            AgentState.QUOTA_EXHAUSTED,
        ):
            await self.set_state(self.idle_state)
        reconnected = await self.refresh_tools_if_needed()
        if (
            not self.agent_runtime.dormant
            and not self.agent_runtime.closed
            and not self.agent_runtime.headless_active
        ):
            return reconnected and not self.agent_runtime.profile_reload_pending
        return not self.agent_runtime.profile_reload_pending


_MAX_INLINE_STARTUP_TASK_BYTES = 24_576


def _build_startup_intake_context(
    startup_task_file: Path,
    *,
    session_directory: Path | None = None,
    working_directory: Path,
    default_harness: str,
    default_model: str | None,
    default_effort: str | None,
    entry_model: str | None = None,
) -> str:
    """Build a zero-LLM startup intake block with host facts, pool health, sibling `data/`, and inline task text.

    Called by `BaseCoordinatorAgent.receive_task` so self-contained `--task` intake settles in
    1-2 tool calls without exploratory `read_file` / `ls` / `nproc` shell probes or guessing
    signed-in OAuth model-family health when `--model` is omitted.
    """
    from forersi.agent_runtimes.account_profiles import (
        format_session_model_family_readiness_line,
    )

    resolved_task = startup_task_file.expanduser().resolve()
    model_desc = (
        f"`{default_model}`"
        if default_model
        else "harness native default (`AgentAllocation.model` is required in `submit_task`: pick an exact canonical slug from a healthy signed-in family below)"
    )
    effort_desc = (
        f"`{default_effort}` (omit `effort` in `submit_task` to inherit)"
        if default_effort
        else "default (omit `effort` to inherit)"
    )
    lines: list[str] = [
        "Pre-verified startup environment snapshot (no exploratory shell sweep needed):",
        f"- Host CPUs: `{os.cpu_count() or 1}` logical core(s); Python: `{sys.executable}`; "
        f"working directory: `{working_directory.resolve()}`",
        f"- Active default backend: harness=`{default_harness}`, model={model_desc}, "
        f"effort={effort_desc}",
    ]
    if pool_health_line := format_session_model_family_readiness_line(
        session_directory,
        default_harness=default_harness,
        entry_model=entry_model if entry_model is not None else default_model,
    ):
        lines.append(pool_health_line)
    sibling_data = resolved_task.parent / "data"
    if sibling_data.is_dir():
        data_entries: list[str] = []
        with suppress(OSError):
            data_entries = sorted(
                entry.name for entry in sibling_data.iterdir() if not entry.name.startswith(".")
            )
        shown = ", ".join(f"`{name}`" for name in data_entries[:16]) or "empty"
        more = f" (+{len(data_entries) - 16} more)" if len(data_entries) > 16 else ""
        lines.append(
            f"- Bundled sibling `data/` directory: `{sibling_data.resolve()}` ({shown}{more})"
        )
    if resolved_task.is_file():
        with suppress(OSError, UnicodeError):
            raw_bytes = resolved_task.read_bytes()
            if len(raw_bytes) <= _MAX_INLINE_STARTUP_TASK_BYTES:
                task_text = raw_bytes.decode("utf-8", errors="replace").strip()
                if task_text:
                    max_ticks = max(
                        (len(m.group(0)) for m in re.finditer(r"`+", task_text)),
                        default=2,
                    )
                    fence = "`" * max(3, max_ticks + 1)
                    lines.extend(
                        [
                            "",
                            f"Verbatim contents of `{resolved_task}`:",
                            f"{fence}markdown",
                            task_text,
                            fence,
                        ]
                    )
    return "\n".join(lines)


def resolve_coordinator_task_submission(
    task_submission: TaskSubmission | None,
    submission_file: str | None,
    *,
    session_directory: Path,
) -> TaskSubmission:
    """Resolve `TaskSubmission` from inline MCP args or a UTF-8 JSON file on disk."""
    clean_file = submission_file.strip() if submission_file else ""
    if task_submission is not None and clean_file:
        raise ToolError("Pass either `task_submission` or `submission_file`, not both.")
    if task_submission is not None:
        return task_submission
    if not clean_file:
        suggested_path = (
            session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "submission.json"
        ).resolve()
        raise ToolError(
            "Provide either `task_submission` or `submission_file`. If an inline "
            "`task_submission` arrived as `null`, the harness dropped a large or deeply "
            "quoted payload during tool-call serialization: write the JSON object via "
            f"`write_file` to `{suggested_path}` and call `submit_task(submission_file=...)`."
        )
    candidate = Path(clean_file).expanduser()
    resolved = (
        candidate.resolve()
        if candidate.is_absolute()
        else (session_directory / candidate).resolve()
    )
    if not resolved.is_file():
        raise ToolError(f"`submission_file` does not exist or is not a file: {resolved}")
    try:
        raw_text = resolved.read_text(encoding="utf-8")
        return TaskSubmission.model_validate_json(raw_text)
    except (OSError, UnicodeDecodeError, ValidationError) as error:
        raise ToolError(f"Invalid task submission in `{resolved}`: {error}") from error


_ELASTIC_SLOTS_USER_TOKENS: tuple[str, ...] = (
    "elastic_slots",
    "elastic-slots",
    "elastic slots",
    "弹性槽",
    "弹性并发",
    "弹性扩容",
)
_AUTO_RESUME_USER_TOKENS: tuple[str, ...] = (
    "auto_resume_on_quota_reset",
    "auto-resume-on-quota-reset",
    "auto_resume",
    "auto-resume",
    "自动续跑",
    "额度重置自动恢复",
    "配额重置自动恢复",
)


def extract_operator_raw_texts(workflow: TaskPoolWorkflow) -> str:
    """Collect raw `--task` file text and operator user turns (excluding Coordinator tool args)."""
    chunks: list[str] = []
    candidate_files: list[Path] = []
    candidate_session_dirs: list[Path] = [workflow.session_directory]
    if workflow.config.task is not None:
        candidate_files.append(workflow.config.task.expanduser())
    if (
        outer_dir := read_parent_outer_session_dir(workflow.session_directory)
    ) is not None and outer_dir.resolve() != workflow.session_directory.resolve():
        candidate_session_dirs.append(outer_dir)
    for sess_dir in candidate_session_dirs:
        candidate_files.append(
            sess_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "source_task.md"
        )
    seen_files: set[Path] = set()
    for task_path in candidate_files:
        resolved_task = task_path.expanduser().resolve()
        if resolved_task in seen_files:
            continue
        seen_files.add(resolved_task)
        if resolved_task.is_file():
            with suppress(OSError, UnicodeDecodeError):
                chunks.append(resolved_task.read_text(encoding="utf-8", errors="replace"))
    seen_txs: set[Path] = set()
    for sess_dir in candidate_session_dirs:
        for tx_raw in coordinator_transcript_paths(sess_dir):
            tx_path = Path(tx_raw).expanduser().resolve()
            if tx_path in seen_txs or not tx_path.is_file():
                continue
            seen_txs.add(tx_path)
            with suppress(OSError, UnicodeDecodeError):
                for raw_line in tx_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    stripped = raw_line.strip()
                    if not stripped.startswith("{"):
                        continue
                    with suppress(json.JSONDecodeError):
                        rec = json.loads(stripped)
                        if not isinstance(rec, Mapping):
                            continue
                        rtype = str(rec.get("type") or "")
                        if rtype == "USER_INPUT" and isinstance(rec.get("content"), str):
                            chunks.append(rec["content"])
                        elif (
                            isinstance(msg := rec.get("message"), Mapping)
                            and msg.get("role") == "user"
                        ):
                            content = msg.get("content")
                            if isinstance(content, str):
                                chunks.append(content)
                            elif isinstance(content, list):
                                for blk in content:
                                    if isinstance(blk, Mapping) and blk.get("type") == "text":
                                        chunks.append(str(blk.get("text") or ""))
                        elif (
                            rtype == "event_msg"
                            and isinstance(pl := rec.get("payload"), Mapping)
                            and pl.get("type") == "user_message"
                        ):
                            chunks.append(str(pl.get("message") or ""))
    return "\n".join(chunks).lower()


def scrub_unauthorized_quota_switches(
    workflow: TaskPoolWorkflow,
    task_submission: TaskSubmission,
    effective_roles: Mapping[str, list[AgentAllocation]],
    *,
    disk_auto_resume: bool | None,
) -> tuple[TaskSubmission, dict[str, list[AgentAllocation]]]:
    """Keep default-off `elastic_slots` and `auto_resume_on_quota_reset` off unless user-authorized."""
    team = task_submission.agent_team
    has_model_elastic = team.elastic_slots is True or any(
        alloc.elastic_slots is True
        for allocs in (*team.roles.values(), *effective_roles.values())
        for alloc in allocs
    )
    has_model_auto_resume = (
        disk_auto_resume is None
        and not workflow.config.auto_resume_on_quota_reset
        and task_submission.constraints.auto_resume_on_quota_reset is True
    )
    if not (not workflow.config.elastic_slots and has_model_elastic) and not has_model_auto_resume:
        return task_submission, {k: list(v) for k, v in effective_roles.items()}

    operator_text = extract_operator_raw_texts(workflow)
    cleaned_effective = {k: list(v) for k, v in effective_roles.items()}
    updated_sub = task_submission

    if (
        not workflow.config.elastic_slots
        and has_model_elastic
        and not any(tok in operator_text for tok in _ELASTIC_SLOTS_USER_TOKENS)
    ):
        scrubbed_team_roles = {
            rname: [
                alloc.model_copy(update={"elastic_slots": None})
                if alloc.elastic_slots is True
                else alloc
                for alloc in rallocs
            ]
            for rname, rallocs in team.roles.items()
        }
        cleaned_effective = {
            rname: [
                alloc.model_copy(update={"elastic_slots": None})
                if alloc.elastic_slots is True
                else alloc
                for alloc in rallocs
            ]
            for rname, rallocs in cleaned_effective.items()
        }
        updated_sub = updated_sub.model_copy(
            update={
                "agent_team": team.model_copy(
                    update={
                        "elastic_slots": None if team.elastic_slots is True else team.elastic_slots,
                        "roles": scrubbed_team_roles,
                    }
                )
            }
        )

    if has_model_auto_resume and not any(tok in operator_text for tok in _AUTO_RESUME_USER_TOKENS):
        updated_sub = updated_sub.model_copy(
            update={
                "constraints": updated_sub.constraints.model_copy(
                    update={"auto_resume_on_quota_reset": None}
                )
            }
        )
    return updated_sub, cleaned_effective


def normalize_and_validate_team_allocations(
    workflow: TaskPoolWorkflow,
    roles: Mapping[str, Sequence[AgentAllocation]],
    *,
    error_prefix: str = "Task declaration was not accepted",
) -> dict[str, list[AgentAllocation]]:
    """Canonicalize and validate every `(harness, model, effort)` tuple in `roles` before admission.

    Called by `commit_coordinator_task_submission` and Layer-2 inner submission validation so
    display names normalize into executable canonical slugs, standalone models never inherit
    unsupported `--effort`, and unrecognized models or invalid effort tiers fail cleanly in-turn
    with `ToolError` regardless of whether `cost_budget` is set.
    """
    allowed_entry_models = (workflow.config.entry_model,) if workflow.config.entry_model else ()
    normalized_roles: dict[str, list[AgentAllocation]] = {}
    for role_name, allocations in roles.items():
        cleaned_allocs: list[AgentAllocation] = []
        for alloc in allocations:
            norm_h = canonical_harness_name(alloc.harness or workflow.config.harness_or_default)
            try:
                norm_model, norm_effort = normalize_and_validate_harness_model_effort(
                    norm_h,
                    alloc.model,
                    alloc.effort,
                    default_effort=workflow.config.entry_effort,
                    allowed_models=allowed_entry_models,
                    session_directory=workflow.session_directory,
                )
            except ValueError as error:
                raise ToolError(f"{error_prefix}: role {role_name!r}: {error}") from error
            if norm_model != alloc.model or norm_effort != alloc.effort:
                cleaned_allocs.append(
                    alloc.model_copy(update={"model": norm_model, "effort": norm_effort})
                )
            else:
                cleaned_allocs.append(alloc)
        normalized_roles[role_name] = cleaned_allocs
    return normalized_roles


async def commit_coordinator_task_submission(
    workflow: TaskPoolWorkflow,
    task_submission: TaskSubmission,
    effective_roles: Mapping[str, list[AgentAllocation]],
    *,
    before_backend_check: Callable[[], None] | None = None,
) -> tuple[TaskRevision | None, TaskRevision]:
    """Validate model/effort pairs, pricing, custom pre-checks, and backend auth, then commit quotas."""
    # Break import cycle with quota_recovery -> workflow_runtimes.
    from forersi.workflow_runtimes.handoffs.quota_recovery import quota_auto_resume_preference

    explicit_cadence_fields = set(
        task_submission.constraints.model_fields_set & set(CADENCE_CONSTRAINT_FIELDS)
    )
    if (prior_task := workflow.task.current_task) is not None:
        prior_constraints = prior_task.task_submission.constraints
        carried_cadence = {
            field_name: getattr(prior_constraints, field_name)
            for field_name in CADENCE_CONSTRAINT_FIELDS
            if field_name not in explicit_cadence_fields
        }
        if carried_cadence:
            task_submission = task_submission.model_copy(
                update={
                    "constraints": task_submission.constraints.model_copy(update=carried_cadence)
                }
            )

    disk_auto_resume = (
        quota_auto_resume_preference(workflow.session_directory)
        if workflow.task.current_task is None
        else (True if workflow.config.auto_resume_on_quota_reset else None)
    )
    task_submission, effective_roles = scrub_unauthorized_quota_switches(
        workflow,
        task_submission,
        effective_roles,
        disk_auto_resume=disk_auto_resume,
    )

    normalized_declared_roles = normalize_and_validate_team_allocations(
        workflow,
        task_submission.agent_team.roles,
    )
    effective_roles = normalize_and_validate_team_allocations(
        workflow,
        effective_roles,
    )
    task_submission = task_submission.model_copy(
        update={
            "agent_team": task_submission.agent_team.model_copy(
                update={"roles": normalized_declared_roles}
            )
        }
    )

    if workflow.task.current_task is None:
        if disk_auto_resume is not None:
            workflow.config.auto_resume_on_quota_reset = disk_auto_resume
            if task_submission.constraints.auto_resume_on_quota_reset is None:
                task_submission = task_submission.model_copy(
                    update={
                        "constraints": task_submission.constraints.model_copy(
                            update={"auto_resume_on_quota_reset": disk_auto_resume}
                        )
                    }
                )
        elif (
            workflow.config.auto_resume_on_quota_reset
            and task_submission.constraints.auto_resume_on_quota_reset is None
        ):
            task_submission = task_submission.model_copy(
                update={
                    "constraints": task_submission.constraints.model_copy(
                        update={"auto_resume_on_quota_reset": True}
                    )
                }
            )
    usage_summary = workflow.collect_usage()
    workflow.task.sync_usage(
        total_tokens=usage_summary.total.total_tokens,
        cost_usd=usage_summary.total.cost_usd,
        by_harness=usage_summary.by_harness,
        priced_tokens=usage_summary.total.priced_tokens,
        unpriced_tokens=usage_summary.total.unpriced_tokens,
    )
    parent_outer_dir = (
        read_parent_outer_session_dir(workflow.session_directory)
        if workflow.task.current_task is None
        else None
    )
    requires_priced_models = task_submission.constraints.cost_budget is not None or (
        parent_outer_dir is not None and read_task_budgets(parent_outer_dir).cost_budget is not None
    )
    if requires_priced_models and (
        unpriced := find_unpriced_budget_models(workflow, effective_roles, usage_summary)
    ):
        models_text = ", ".join(repr(name) for name in unpriced)
        raise ToolError(
            "Task declaration was not accepted: constraints.cost_budget requires USD pricing "
            f"for every active model, but no rate was found for {models_text}. Configure "
            f"per-1M-token USD rates in {user_pricing_path()} or use constraints.token_budget instead."
        )
    if parent_outer_dir is not None:
        inherited_cadence: dict[str, object] = {}
        outer_rev_num, outer_rev_payload = read_latest_task_revision_with_number(parent_outer_dir)
        if outer_rev_num > 0:
            outer_cadence = resolve_exploration_cadence_policy(
                parent_outer_dir,
                revision_payload=outer_rev_payload,
                revision_number=outer_rev_num,
            )
            inherited_cadence["watchdog_reflection_interval"] = (
                outer_cadence.watchdog_reflection_interval
            )
            for field_name in CADENCE_CONSTRAINT_FIELDS:
                if field_name == "watchdog_reflection_interval":
                    continue
                outer_val = getattr(outer_cadence, field_name)
                if (
                    outer_val != CADENCE_DEFAULT_VALUES[field_name]
                    or outer_rev_num > 1
                    or outer_cadence.has_overrides
                    or field_name not in explicit_cadence_fields
                ):
                    inherited_cadence[field_name] = outer_val
            explicit_cadence_fields.update(inherited_cadence.keys())
        task_submission = task_submission.model_copy(
            update={
                "constraints": task_submission.constraints.model_copy(
                    update={
                        **inherited_cadence,
                        "cost_budget": None,
                        "token_budget": None,
                        "time_budget": None,
                        "harness_budgets": {},
                    }
                )
            }
        )

    if before_backend_check is not None:
        before_backend_check()

    if problem := await check_team_backends_ready(workflow, effective_roles):
        raise ToolError(f"Task declaration was not accepted: {problem}")

    requested_skill_specs = list(
        dict.fromkeys(
            cleaned
            for allocs in effective_roles.values()
            for alloc in allocs
            for raw_skill in alloc.skills
            if raw_skill and (cleaned := raw_skill.strip())
        )
    )
    missing_skills = [
        spec
        for spec in requested_skill_specs
        if spec not in workflow.agent_scheduler.available_session_skill_names
    ]
    if missing_skills:
        try:
            workflow.refresh_session_skills(
                missing_skills,
                working_directory=workflow.working_directory,
            )
        except ValueError as error:
            raise ToolError(f"Task declaration was not accepted: {error}") from error

    from forersi.workflow_runtimes.knowledge.resolver import parse_knowledge_slice_spec

    explicit_extra_kbs = [
        cleaned
        for raw_kb in task_submission.extra_knowledge
        if raw_kb and (cleaned := raw_kb.strip())
    ]
    alloc_kb_specs = [
        cleaned
        for allocs in effective_roles.values()
        for alloc in allocs
        for raw_kb in alloc.knowledge
        if raw_kb and (cleaned := raw_kb.strip())
    ]
    available_kbs_lower = {
        item.lower() for item in workflow.agent_scheduler.available_session_knowledge_names
    }
    missing_alloc_kbs: list[str] = []
    for spec in alloc_kb_specs:
        try:
            pkg_tok, _ = parse_knowledge_slice_spec(spec)
        except ValueError as error:
            raise ToolError(f"Task declaration was not accepted: {error}") from error
        if (
            pkg_tok not in workflow.agent_scheduler.available_session_knowledge_names
            and pkg_tok.lower() not in available_kbs_lower
        ):
            missing_alloc_kbs.append(spec)
    kbs_to_snapshot = list(dict.fromkeys([*explicit_extra_kbs, *missing_alloc_kbs]))
    if kbs_to_snapshot:
        try:
            workflow.refresh_session_knowledge(
                kbs_to_snapshot,
                working_directory=workflow.working_directory,
            )
        except ValueError as error:
            raise ToolError(f"Task declaration was not accepted: {error}") from error

    try:
        team = task_submission.agent_team
        scheduler_roles = await workflow.with_standby_harness_allocations(
            effective_roles,
            constraints=task_submission.constraints,
        )
        async with workflow.agent_scheduler.role_quota_update(
            scheduler_roles,
            auto_compact_tokens=team.effective_auto_compact_tokens,
            elastic_slots=team.elastic_slots,
        ):
            workflow._watchdog_quota_overrides = (0, {})
            previous = workflow.task.current_task
            force_new_revision = False
            if previous is not None and explicit_cadence_fields:
                wf_ckpt = getattr(workflow, "checkpoint", None)
                if wf_ckpt is not None and any(
                    getattr(wf_ckpt, f"{f}_override", None) is not None
                    for f in explicit_cadence_fields
                ):
                    force_new_revision = True
                if not force_new_revision and callable(
                    eff_pol_fn := getattr(workflow, "effective_exploration_policy", None)
                ):
                    eff_pol = eff_pol_fn()
                    if eff_pol.has_overrides or any(
                        getattr(eff_pol, f) != getattr(task_submission.constraints, f)
                        for f in explicit_cadence_fields
                    ):
                        force_new_revision = True
                if not force_new_revision and callable(
                    list_inners := getattr(
                        workflow, "list_existing_managed_inner_directories", None
                    )
                ):
                    for inner_dir in list_inners():
                        inner_pol = resolve_exploration_cadence_policy(inner_dir)
                        if inner_pol.has_overrides or any(
                            getattr(inner_pol, f) != getattr(task_submission.constraints, f)
                            for f in explicit_cadence_fields
                        ):
                            force_new_revision = True
                            break
            revision = workflow.task.publish_task(
                task_submission,
                allow_clear_stop=workflow.can_clear_task_stop,
                explicit_cadence_fields=frozenset(explicit_cadence_fields),
                force_new_revision=force_new_revision,
            )
            workflow.subworkflow_reparse_task = False
            workflow.can_clear_task_stop = False
            has_submission_auto_resume = (
                task_submission.constraints.auto_resume_on_quota_reset is not None
            )
            if has_submission_auto_resume:
                workflow.config.auto_resume_on_quota_reset = bool(
                    task_submission.constraints.auto_resume_on_quota_reset
                )
            if team.elastic_slots is not None:
                workflow.config.elastic_slots = bool(team.elastic_slots)
            if has_submission_auto_resume or team.elastic_slots is not None:
                sync_live_session_record_flags(
                    workflow,
                    sync_auto_resume=has_submission_auto_resume,
                    auto_resume_configured=has_submission_auto_resume,
                )
    except ValueError as error:
        raise ToolError(f"Task declaration was not accepted: {error}") from error
    record_task_submission_intent(
        workflow.session_directory,
        previous,
        revision,
        task_file=workflow.config.task,
    )
    if task_submission.reference_benchmarks:
        try:
            write_discovered_landmarks(
                workflow.session_directory,
                task_submission.reference_benchmarks,
            )
        except OSError as error:
            logger.warning(
                "Could not persist discovered reference landmarks for {}: {}",
                workflow.session_directory,
                error,
            )
    try:
        write_coordinator_register(
            workflow,
            active_state=CoordinatorStep.RESIDENT_WATCH,
            recent_decisions=tuple(workflow.coordinator_decision_log),
            open_watchpoints=tuple(workflow.coordinator_open_watchpoints),
        )
    except (OSError, sqlite3.Error, ValueError) as error:
        logger.warning(
            "Could not refresh coordinator register for {}: {}",
            workflow.session_directory,
            error,
        )
    return previous, revision


def operator_intent_file_path(session_directory: Path) -> Path:
    """Return `<session>/shared/operator_intent.md` holding durable user-to-Coordinator directives."""
    return (session_directory / "shared" / OPERATOR_INTENT_FILENAME).resolve()


def read_operator_intent_revision(session_directory: Path) -> int:
    """Return the persisted monotonic write counter for runtime `record_operator_intent` updates."""
    state_path = (
        WorkflowRunner.runtime_directory(session_directory) / OPERATOR_INTENT_STATE_FILENAME
    )
    if not state_path.is_file():
        return 0
    with suppress(OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            raw_revision = payload.get("revision")
            if isinstance(raw_revision, int) and not isinstance(raw_revision, bool):
                return max(0, raw_revision)
    return 0


def operator_intent_digest(*intent_paths: Path) -> str:
    """Return a content-addressed SHA-256 digest across `intent_paths` (immune to `cp -r` `mtime` shifts)."""
    hasher = hashlib.sha256()
    matched = False
    for index, candidate in enumerate(intent_paths):
        if candidate.is_file():
            with suppress(OSError):
                hasher.update(f"{index}:".encode())
                hasher.update(candidate.read_bytes())
                hasher.update(b"\0")
                matched = True
    return hasher.hexdigest()[:16] if matched else ""


def coordinator_transcript_paths(session_directory: Path) -> list[str]:
    """Return saved `global/coordinator*` transcript paths on disk for verbatim operator context."""
    from forersi.agent_runtimes.usage.saved_transcript import (
        discover_saved_members,
        list_saved_member_transcript_files,
    )

    paths: list[str] = []
    with suppress(OSError, ValueError):
        for workgroup_name, agent_name in sorted(discover_saved_members(session_directory)):
            if workgroup_name == WorkflowConfig.GLOBAL_WORKGROUP_NAME and agent_name.startswith(
                "coordinator"
            ):
                paths.extend(
                    str(path_entry.resolve())
                    for path_entry in list_saved_member_transcript_files(
                        session_directory, workgroup_name, agent_name
                    )
                )
    return paths


def bump_operator_intent_revision(session_directory: Path) -> int:
    """Increment and persist `<session>/runtime/.operator-intent-revision.json`."""
    next_revision = read_operator_intent_revision(session_directory) + 1
    state_path = (
        WorkflowRunner.runtime_directory(session_directory) / OPERATOR_INTENT_STATE_FILENAME
    )
    state_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(state_path, json.dumps({"revision": next_revision}) + "\n")
    return next_revision


_TASK_CHARTER_INTENT_SOURCE_PREFIXES: tuple[str, ...] = (
    "Task requirements (revision #",
    "Active task requirements (revision #",
    "Consolidated active task requirements (revisions #",
    "Coordinator expanded task charter (revision #",
    "Task revision #",
)
_SINGLE_SLOT_INTENT_SOURCES: frozenset[str] = frozenset(
    {
        "Coordinator closeout follow-up",
    }
)


def is_task_charter_intent_source(source_title: str) -> bool:
    """Return whether `source_title` denotes a synthesized task-charter or revision-update block."""
    return source_title.strip().startswith(_TASK_CHARTER_INTENT_SOURCE_PREFIXES)


def _extract_block_user_request_text(body_text: str) -> str:
    """Extract normalized `### User request` body text from a persisted `operator_intent.md` block."""
    marker = "### User request"
    if marker not in body_text:
        return " ".join(body_text.split())
    after = body_text.split(marker, 1)[1]
    next_heading = re.search(r"(?m)^###\s+", after)
    core = after[: next_heading.start()] if next_heading is not None else after
    return " ".join(core.split())


def record_operator_intent(
    session_directory: Path,
    *,
    source: str,
    note: str,
    interpreted_intent: str | None = None,
    expanded_checks: Sequence[str] | None = None,
) -> Path | None:
    """Write or update `shared/operator_intent.md` in place without stacking multi-revision essays."""
    cleaned = note.strip()
    if not cleaned:
        return None
    target = operator_intent_file_path(session_directory)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
    header = (
        "# Task Requirements & Verification Notes\n\n"
        "Single-truth active task charter and durable user directives across sibling surfaces "
        "(historical `submit_task` revisions are archived under `runtime/task/revision_*.json`). "
        "`Coordinator`, `Supervisor`, `Watchdog`, and blind `Checker` keep every requirement "
        "verified against primary on-disk evidence."
    )
    existing = ""
    if target.is_file():
        with suppress(OSError):
            existing = target.read_text(encoding="utf-8")
    preamble, existing_blocks = split_operator_intent_document(existing)
    if not preamble:
        preamble = header

    clean_source = source.strip()
    clean_intent = (interpreted_intent or "").strip()
    clean_checks = [
        item.strip() for item in (expanded_checks or ()) if isinstance(item, str) and item.strip()
    ]
    sections: list[str] = [f"### User request\n\n{cleaned}"]
    if clean_intent:
        sections.append(f"### Underlying goal & context\n\n{clean_intent}")
    if clean_checks:
        bullets = "\n".join(f"- {chk}" for chk in clean_checks)
        sections.append(f"### Expanded checks\n\n{bullets}")
    if not clean_intent or not clean_checks:
        sections.append(
            "### Follow-up checks\n\n"
            "- Carry this requirement across affected sibling surfaces and lifecycle states, and "
            "verify against primary on-disk evidence."
        )
    joined_sections = "\n\n".join(sections).strip()
    normalized_body = " ".join(joined_sections.split())
    new_block = f"## [{stamp}] {clean_source}\n\n{joined_sections}"

    is_charter_revision = is_task_charter_intent_source(clean_source)
    is_single_slot = clean_source in _SINGLE_SLOT_INTENT_SOURCES
    if not is_charter_revision and any(
        " ".join(prev_body.split()) == normalized_body for _, _, prev_body in existing_blocks
    ):
        return target

    kept_blocks: list[str] = []
    replaced = False
    for full_block, prev_source, prev_body in existing_blocks:
        if is_charter_revision and is_task_charter_intent_source(prev_source):
            if not replaced:
                kept_blocks.append(new_block)
                replaced = True
            continue
        if is_charter_revision and prev_source in (
            "User direction request (`Coordinator`)",
            "Task requirement clarification",
        ):
            prior_req = _extract_block_user_request_text(prev_body)
            if prior_req and prior_req in normalized_body:
                continue
        if is_single_slot and prev_source == clean_source:
            if not replaced:
                kept_blocks.append(new_block)
                replaced = True
            continue
        kept_blocks.append(full_block)
    if not replaced:
        kept_blocks.append(new_block)

    if len(kept_blocks) == len(existing_blocks) and all(
        " ".join(new_blk.split("\n", 1)[-1].split()) == " ".join(old_body.split())
        and new_blk.split("\n", 1)[0].partition("] ")[2].strip() == old_source
        for new_blk, (_, old_source, old_body) in zip(kept_blocks, existing_blocks, strict=False)
    ):
        return target

    rendered = "\n\n".join([preamble, *kept_blocks]).rstrip() + "\n"
    write_private_text(target, rendered)
    bump_operator_intent_revision(session_directory)
    return target


async def resume_pool_workflow(workflow: TaskPoolWorkflow) -> TaskRevision:
    """Validate and clear an operator stop on `workflow` before resuming team execution."""
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("No accepted task exists yet; call submit_task to start the session.")
    if workflow.task.submissions_closed:
        raise ToolError("This workflow is shutting down and cannot be resumed.")
    if problem := await check_team_backends_ready(workflow):
        raise ToolError(f"Cannot resume workflow: {problem}")
    recorded_stop = workflow.task.recorded_stop
    if recorded_stop is not None:
        if recorded_stop.cause == "operator":
            workflow.task.clear_stop()
        else:
            raise ToolError(
                f"{recorded_stop.reason} Update constraints.time_budget, constraints.token_budget, "
                "constraints.cost_budget, or constraints.stop_conditions with submit_task to continue."
            )
    return revision


def stop_pool_workflow(
    workflow: TaskPoolWorkflow,
    reason: str,
    *,
    finish_task: bool = False,
) -> dict[str, object]:
    """Pause (`finish_task=False`) or conclude (`finish_task=True`) `workflow` from Coordinator."""
    if workflow.shutting_down:
        return {"stopping": True, "mode": "finished" if finish_task else "paused"}
    mode = workflow.request_operator_stop(reason, finish_task=finish_task)
    return {"stopping": True, "mode": mode, "reason": reason}


def sync_live_session_record_flags(
    workflow: TaskPoolWorkflow,
    *,
    sync_auto_resume: bool = True,
    auto_resume_configured: bool = False,
) -> None:
    """Persist `auto_resume_on_quota_reset` and `elastic_slots` into `runtime/workflow.json` and sync helpers."""
    # Break import cycle with quota_recovery -> workflow_runtimes.
    from forersi.workflow_runtimes.handoffs.quota_recovery import (
        spawn_detached_host_guardian,
        stop_detached_recovery_helpers,
    )

    updates: dict[str, object] = {"elastic_slots": workflow.config.elastic_slots}
    if sync_auto_resume:
        updates["auto_resume_on_quota_reset"] = workflow.config.auto_resume_on_quota_reset
        if auto_resume_configured or workflow.config.auto_resume_on_quota_reset:
            updates["auto_resume_configured"] = True
    WorkflowRunner.update_session_record_fields(workflow.session_directory, updates)
    if sync_auto_resume:
        if workflow.config.auto_resume_on_quota_reset and not workflow.standby:
            spawn_detached_host_guardian(
                workflow.session_directory.name,
                workflow.session_directory,
            )
        elif not workflow.config.auto_resume_on_quota_reset:
            stop_detached_recovery_helpers(workflow.session_directory)


def format_task_comments(raw_comments: Sequence[str] | str | None) -> str:
    """Normalize `TaskSubmission.task_comments` (`list[str]`) into clean Markdown bullet lines."""
    if isinstance(raw_comments, str):
        return raw_comments.strip()
    if not raw_comments:
        return ""
    lines = [
        comment.strip() for comment in raw_comments if isinstance(comment, str) and comment.strip()
    ]
    return "\n".join(f"- {line}" for line in lines)


def _raw_comment_items(raw_comments: Sequence[str] | str | None) -> list[str]:
    """Return non-empty stripped comment items preserving exact verbatim user wording."""
    if isinstance(raw_comments, str):
        cleaned = raw_comments.strip()
        return [cleaned] if cleaned else []
    if not raw_comments:
        return []
    return [
        comment.strip() for comment in raw_comments if isinstance(comment, str) and comment.strip()
    ]


_MARKDOWN_DECOR_RE = re.compile(r"[#*`~|]+|(?<![A-Za-z0-9])_{1,2}(?![A-Za-z0-9])")


def _normalize_clause_for_coverage(text: str) -> str:
    """Strip decorative Markdown markers and collapse whitespace while keeping all numbers, comparators, and negations."""
    stripped = re.sub(r"^\s*(?:>+\s*)?(?:[-*+•]|\d+[.)])\s+", "", text.strip())
    stripped = _MARKDOWN_DECOR_RE.sub(" ", stripped)
    return " ".join(stripped.lower().split())


def _is_clause_covered(clause_text: str, *, normalized_covered: str) -> bool:
    """Return `True` only when `clause_text` appears verbatim after decorative Markdown normalization."""
    norm_clause = _normalize_clause_for_coverage(clause_text)
    if not norm_clause:
        return True
    return norm_clause in normalized_covered


def _uncovered_source_task_clauses(
    raw_task_text: str,
    *,
    covered_text: str,
) -> str:
    """Return verbatim clauses from `raw_task_text` not covered verbatim by `covered_text`."""
    normalized_covered = _normalize_clause_for_coverage(covered_text)
    uncovered_paragraphs: list[str] = []
    seen_norm: set[str] = set()
    for paragraph in re.split(r"\n\s*\n", raw_task_text.strip()):
        cleaned = paragraph.strip()
        if not cleaned:
            continue
        if _is_clause_covered(cleaned, normalized_covered=normalized_covered):
            continue
        kept_lines: list[str] = []
        pending_heading: str | None = None
        for raw_line in cleaned.splitlines():
            line_clean = raw_line.strip()
            if not line_clean or set(line_clean) <= {"-", "=", "*", "_", "`"}:
                continue
            if line_clean.startswith("#"):
                pending_heading = raw_line.rstrip()
                continue
            norm_line = _normalize_clause_for_coverage(line_clean)
            if not norm_line or norm_line in seen_norm:
                continue
            if _is_clause_covered(line_clean, normalized_covered=normalized_covered):
                continue
            seen_norm.add(norm_line)
            if pending_heading is not None:
                kept_lines.append(pending_heading)
                pending_heading = None
            kept_lines.append(raw_line.rstrip())
        if kept_lines:
            uncovered_paragraphs.append("\n".join(kept_lines))
    return "\n\n".join(uncovered_paragraphs).strip()


def record_task_submission_intent(
    session_directory: Path,
    previous: TaskRevision | None,
    current: TaskRevision,
    *,
    task_file: Path | None = None,
) -> None:
    """Synthesize one active single-truth task charter in `shared/operator_intent.md`.

    Replaces prior `Task requirements (revision #...)` / `Task revision #...` blocks in place so
    multi-wave revisions (`revision_1..N`, archived in `runtime/task/revision_*.json`) never stack
    duplicate multi-version essays into `shared/operator_intent.md`, while preserving every
    uncovered original `--task` clause across all revisions (`#1..N`) via lossless normalized
    containment plus a single on-disk pointer to the original task archive.
    """
    submission = current.task_submission
    current_comment_items = list(dict.fromkeys(_raw_comment_items(submission.task_comments)))
    if previous is not None:
        prev_sub = previous.task_submission
        prev_comment_items = list(dict.fromkeys(_raw_comment_items(prev_sub.task_comments)))
        if (
            submission.goal.strip() == prev_sub.goal.strip()
            and current_comment_items == prev_comment_items
            and list(submission.constraints.stop_conditions)
            == list(prev_sub.constraints.stop_conditions)
            and dict(submission.constraints.common_constraints)
            == dict(prev_sub.constraints.common_constraints)
        ):
            return

    goal_text = submission.goal.strip()
    norm_goal = _normalize_clause_for_coverage(goal_text)
    deduped_comments = [
        item
        for item in current_comment_items
        if not _is_clause_covered(item, normalized_covered=norm_goal)
    ]
    comments_markdown = format_task_comments(deduped_comments)
    covered_charter_text = "\n\n".join(part for part in (goal_text, comments_markdown) if part)

    source_candidates: list[tuple[str, Path]] = []
    if task_file is not None:
        expanded_task_file = task_file.expanduser()
        source_candidates.append((expanded_task_file.name, expanded_task_file))
    portable_source = (
        WorkflowRunner.runtime_directory(session_directory) / "task" / "source_task.md"
    )
    source_candidates.append((portable_source.name, portable_source))

    uncovered_source_label = ""
    uncovered_source_text = ""
    resolved_source_archive: Path | None = (
        portable_source.resolve() if portable_source.is_file() else None
    )
    for label, candidate_path in source_candidates:
        if not candidate_path.is_file():
            continue
        if resolved_source_archive is None:
            resolved_source_archive = candidate_path.resolve()
        with suppress(OSError, UnicodeDecodeError):
            raw_task_text = candidate_path.read_text(encoding="utf-8", errors="replace").strip()
            if raw_task_text:
                uncovered_source_label = label
                uncovered_source_text = _uncovered_source_task_clauses(
                    raw_task_text,
                    covered_text=covered_charter_text,
                )
                break

    raw_parts: list[str] = []
    if goal_text:
        raw_parts.append(f"Goal:\n{goal_text}")
    if uncovered_source_text:
        raw_parts.append(
            f"Uncovered original task clauses (`{uncovered_source_label}`):\n{uncovered_source_text}"
        )
    if resolved_source_archive is not None:
        raw_parts.append(f"Original `--task` archive on disk: `{resolved_source_archive}`")

    interpreted_parts: list[str] = []
    if comments_markdown:
        interpreted_parts.append(comments_markdown)
    if submission.constraints.stop_conditions:
        joined_stops = "; ".join(
            str(s).strip() for s in submission.constraints.stop_conditions if str(s).strip()
        )
        if joined_stops:
            interpreted_parts.append(f"Stop conditions: {joined_stops}")
    if submission.constraints.common_constraints:
        joined_common = "; ".join(
            f"{k}={v}"
            for k, v in submission.constraints.common_constraints.items()
            if str(k).strip()
        )
        if joined_common:
            interpreted_parts.append(f"Common invariants: {joined_common}")
    if raw_parts or interpreted_parts:
        record_operator_intent(
            session_directory,
            source=f"Task requirements (revision #{current.revision_number})",
            note="\n\n".join(raw_parts) if raw_parts else (goal_text or comments_markdown),
            interpreted_intent="\n".join(interpreted_parts) if interpreted_parts else None,
        )


def format_operator_steering_directive(
    note: str,
    *,
    interpreted_intent: str | None = None,
    expanded_checks: Sequence[str] | None = None,
) -> str:
    """Combine a verbatim user note with optional interpreted intent and concrete checks."""
    parts = [note.strip()]
    if interpreted_intent and interpreted_intent.strip():
        parts.append(interpreted_intent.strip())
    if expanded_checks:
        checks = [c.strip() for c in expanded_checks if c and c.strip()]
        if checks:
            parts.append("Make sure we cover: " + "; ".join(checks))
    return "\n".join(part for part in parts if part).strip()


async def rotate_coordinator_session(*, coordinator: BaseCoordinatorAgent) -> dict[str, object]:
    """Refresh this Coordinator conversation losslessly after explicit user confirmation."""
    return coordinator.request_operator_confirmed_rotation()
