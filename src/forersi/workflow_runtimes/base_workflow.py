# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base workflow runtime and reusable cache layout shared by built-in and custom workflows."""

from __future__ import annotations

import asyncio
import inspect
import math
import os
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from forersi.agent_runtimes.authentication import (
    default_effort_for_harness_model,
    default_harness_model,
)
from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    normalize_short_harness,
)
from forersi.config import AgentConfig, ReasoningEffort, WorkflowConfig
from forersi.sessions.location import (
    read_session_workflow_record,
    resolve_session_agent_working_directory,
)
from forersi.utils.paths import (
    prune_covered_directories,
    resolve_project_path,
    safe_expanduser,
)
from forersi.utils.prompt_renderer import render_prompt_from_dirs
from forersi.workflow_runtimes.handoffs.briefing import HandoffSection
from forersi.workflow_runtimes.knowledge.resolver import (
    SnapshottedKnowledge,
    inherit_reference_session_knowledge,
    initialize_session_knowledge,
    load_snapshotted_session_knowledge,
    resolve_knowledge_specs,
    session_knowledge_snapshots_root,
    snapshot_session_knowledge,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    SharedDocs,
    SharedVisibilityScope,
)
from forersi.workflow_runtimes.knowledge.skills import (
    SnapshottedSkill,
    inherit_reference_session_skills,
    initialize_session_skills,
    resolve_skill_specs,
    session_skills_root,
    snapshot_session_skills,
)
from forersi.workflow_runtimes.monitoring.activity_log import ActivityRecord, append_activity_record
from forersi.workflow_runtimes.monitoring.member_snapshot import (
    SavedMemberSpec,
    capture_workflow_agent_states_snapshot,
    resolve_effective_member_state,
    write_workflow_agent_states_snapshot,
)
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.monitoring.usage_ledger import SessionUsageLedger
from forersi.workflow_runtimes.runtime.operator_lifecycle import load_persisted_member_tool_calls
from forersi.workflow_runtimes.runtime.persistence import CoalescedDiskWriter
from forersi.workflow_runtimes.runtime.quota_lifecycle import (
    reconcile_workflow_quota_recovery,
    resolve_saved_member_config,
)
from forersi.workflow_runtimes.runtime.run_settlement import (
    RunSettlement,
    drain_tasks_uncancelled,
    execute_workflow_run,
)
from forersi.workflow_runtimes.runtime.session_teardown import (
    cleanup_subworkflow_stopped_resources,
    finalize_paused_workflow_session,
)
from forersi.workflow_runtimes.runtime.team_messaging import (
    deliver_workflow_agent_notice,
    send_workflow_team_message,
)
from forersi.workflow_runtimes.types import AgentState, RoleActivityKind, WorkflowState
from forersi.workflow_runtimes.workspaces.provisioning import (
    prune_git_common_dir,
    prune_git_worktrees,
)

if TYPE_CHECKING:
    from forersi.agent_runtimes.lifecycle.cache_lifecycle import EndpointCacheSamplePool
    from forersi.agent_runtimes.tools.tool_mcp import AgentTool, ToolMcpHost
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
    from forersi.workflow_runtimes.exploration_pool.task import TaskSubmission
    from forersi.workflow_runtimes.knowledge.store import KnowledgeStore
    from forersi.workflow_runtimes.runtime.agent_scheduler import AgentScheduler
    from forersi.workflow_runtimes.runtime.subworkflows import SubworkflowResult
    from forersi.workflow_runtimes.workgroup import Workgroup, Workgroups

__all__ = [
    "BaseWorkflow",
    "ReferenceSession",
    "SharedCache",
]


@dataclass(frozen=True)
class ReferenceSession:
    """Read-only prior session directory exposed to a new workflow run via `--reference`."""

    name: str
    directory: Path

    @property
    def report_path(self) -> Path | None:
        """Return `<directory>/report.md` when present, else `None`."""
        candidate = self.directory / "report.md"
        return candidate if candidate.is_file() else None

    @property
    def explorations_dir(self) -> Path | None:
        """Return `<directory>/explorations` when present, else `None`."""
        candidate = self.directory / "explorations"
        return candidate if candidate.is_dir() else None

    @property
    def workspaces_dir(self) -> Path | None:
        """Return `<directory>/workspaces` when present, else `None`."""
        candidate = self.directory / "workspaces"
        return candidate if candidate.is_dir() else None

    @property
    def knowledge_dir(self) -> Path | None:
        """Return `<directory>/knowledge` when present, else `None`."""
        candidate = self.directory / "knowledge"
        return candidate if candidate.is_dir() else None

    @property
    def shared_dir(self) -> Path | None:
        """Return `<directory>/shared` when present, else `None`."""
        candidate = self.directory / "shared"
        return candidate if candidate.is_dir() else None


@dataclass(frozen=True)
class SharedCache:
    """Cross-branch and cross-session reusable cache layout (`--cache-dir`).

    Owned by `BaseWorkflow.shared_cache` and preserved across `forersi delete` so source
    repositories, compiler/JIT artifacts, prepared virtual environments, and workflow-scoped
    caches are reused across branches and future sessions instead of duplicated per run.

    Directory namespaces (created lazily by their consumers):
        `<root>/repos/`              — shared base Git clones/mirrors backing candidate worktrees & external baselines
        `<root>/literature/`         — shared unpacked full-text papers (LaTeX/HTML/PDF) and primary specs
        `<root>/envs/`               — reusable native virtual environments and toolchains
        `<root>/workflows/<name>/`   — isolated cross-session cache owned by workflow `<name>`
    """

    root: Path

    @property
    def repos_dir(self) -> Path:
        """Return `<cache-dir>/repos` for shared Git repositories and worktree bases."""
        return self.root / "repos"

    @property
    def literature_dir(self) -> Path:
        """Return `<cache-dir>/literature` for reusable unpacked full-text papers and specs."""
        return self.root / "literature"

    @property
    def envs_dir(self) -> Path:
        """Return `<cache-dir>/envs` for reusable host virtual environments and tools."""
        return self.root / "envs"

    def workflow_dir(self, workflow_name: str) -> Path:
        """Return `<cache-dir>/workflows/<workflow_name>` for workflow-specific reusable assets."""
        slug = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in workflow_name).strip(
            "-"
        )
        if not slug:
            raise ValueError(f"Invalid workflow cache namespace: {workflow_name!r}")
        return self.root / "workflows" / slug

    def prune_worktrees(self) -> None:
        """Prune stale Git worktree entries across cached repositories after session deletion."""
        if not self.repos_dir.is_dir():
            return
        for entry in self.repos_dir.iterdir():
            if not entry.is_dir():
                continue
            if (entry / ".git").exists():
                prune_git_worktrees(entry)
            elif (entry / "HEAD").is_file():
                prune_git_common_dir(entry)


class BaseWorkflow(ABC):
    """Lifecycle, storage, and scheduling base class for ForeRSI workflows.

    Subclasses declare `workflow_name` and `agent_roles`, then implement
    `run_workflow(workspace_id)` to create agents in workgroups and coordinate
    their turns. `WorkflowRunner` wraps `run()` with the local MCP HTTP server
    and persistent `runtime/workflow.json` state tracking.

    Storage layout exposed to every workflow:
        `self.session_directory`          — `<output-dir>/<session>/` (user-facing deliverables root)
        `self.runtime_directory`          — `<session>/runtime/` (host, harness, and task state)
        `self.workflow_runtime_directory` — `<session>/runtime/workflow/` (workflow checkpoints)
        `self.cache_directory`            — `<cache-dir>/` (cross-session reusable cache root)
        `self.shared_cache`               — typed `SharedCache` view over `self.cache_directory`

    Execution lifecycle:
        WorkflowRunner.run()
            --> enter subflow_tasks TaskGroup
                --> run_workflow(workspace_id)
                --> finally: drain_background_persistence() -> close_workflow()
            --> await remaining subflow_tasks
            --> finally: close_members() on every registered Workgroup
            --> return WorkflowState.STOPPED or WorkflowState.COMPLETED
    """

    workflow_name: ClassVar[str]
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {}
    companion_role_names: ClassVar[frozenset[str]] = frozenset()
    companion_role_activity_kinds: ClassVar[Mapping[str, RoleActivityKind]] = {}
    # Role names eligible for inbound `sidecar-watchdog` `preempt_and_steer` and
    # `kick_and_respawn` actions. Read by `execute_watchdog_steers`, `execute_watchdog_kick`,
    # `sidecar-watchdog` target validation, and `forersi check` orchestration IR extraction.
    watchdog_preemptable_role_names: ClassVar[frozenset[str]] = frozenset()
    workflow_package_dir: ClassVar[Path | None] = None
    prompts_dirs: ClassVar[tuple[Path, ...]] = ()
    knowledge: ClassVar[tuple[str | Path, ...]] = ()
    knowledge_dirs: ClassVar[tuple[Path, ...]] = ()
    skills: ClassVar[tuple[str | Path, ...]] = ()
    # Opening a saved session runs `run_workflow` in standby only when the workflow keeps its
    # team idle until `self.standby` clears; other workflows open the read-only viewer instead.
    supports_standby: ClassVar[bool] = False
    supports_progress_charts: ClassVar[bool] = False
    uses_resident_coordinator: ClassVar[bool] = False
    # Only workflows that operate directly on the launch repository checkout (such as
    # `ForersiMaintainWorkflow`) bind `agent_working_directory` to that checkout root; all other
    # workflows isolate CLI agents under `<user_state_dir>/session-cwds/<session_uuid>/`.
    binds_launch_repository_cwd: ClassVar[bool] = False
    PORTABLE_SNAPSHOT_MIN_INTERVAL_SECONDS: ClassVar[float] = 180.0
    BACKGROUND_PERSIST_COALESCE_SECONDS: ClassVar[float] = 0.15

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize workflow settings, storage paths, MCP hosting, role scheduling, and workgroups."""
        self.config = config
        self.session_directory = session_directory.resolve()
        default_model = default_harness_model(
            config.harness_or_default,
            session_directory=self.session_directory,
        )
        default_effort = default_effort_for_harness_model(
            config.harness_or_default,
            default_model,
            session_directory=self.session_directory,
        )
        self.default_agent_config = AgentConfig(
            harness=config.harness_or_default,
            model=default_model,
            effort=default_effort,
        )
        self.runtime_directory = self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME
        self.workflow_runtime_directory = (
            self.runtime_directory / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        )
        saved_record = read_session_workflow_record(self.session_directory)
        raw_saved_wd = saved_record.get("working_directory") if saved_record is not None else None
        expanded_saved_wd = (
            safe_expanduser(raw_saved_wd)
            if isinstance(raw_saved_wd, str) and raw_saved_wd.strip()
            else None
        )
        self.working_directory: Path = (
            expanded_saved_wd.resolve()
            if expanded_saved_wd is not None and expanded_saved_wd.is_dir()
            else Path.cwd().resolve()
        )
        (
            self.session_uuid,
            self.agent_working_directory,
            self.context_scope_root,
        ) = resolve_session_agent_working_directory(
            self.session_directory,
            binds_launch_repository_cwd=self.binds_launch_repository_cwd,
            launch_working_directory=self.working_directory,
            record=saved_record,
        )
        self.cache_directory = (
            cache_directory.resolve()
            if cache_directory is not None
            else resolve_project_path(Path("./cache"))
        )
        self.shared_cache = SharedCache(self.cache_directory)
        self.shared_docs = SharedDocs(self.session_directory)
        self.shared_directory = self.shared_docs.directory.resolve()
        self.reference_sessions: tuple[ReferenceSession, ...] = ()
        self.session_skills_root: Path = session_skills_root(self.session_directory)
        self.session_skills: tuple[SnapshottedSkill, ...] = ()
        self.session_knowledge_root: Path = session_knowledge_snapshots_root(self.session_directory)
        self.session_knowledge: tuple[SnapshottedKnowledge, ...] = ()
        self.custom_knowledge_dirs: tuple[Path, ...] = ()
        self._unsnapshotted_custom_kb_dirs: tuple[Path, ...] = ()

        from forersi.agent_runtimes.tools.tool_mcp import ToolMcpHost
        from forersi.workflow_runtimes.runtime.agent_scheduler import AgentScheduler
        from forersi.workflow_runtimes.workgroup import Workgroups

        self.subflow_tasks = asyncio.TaskGroup()
        self.tool_mcp_host: ToolMcpHost = ToolMcpHost()
        self.agent_scheduler: AgentScheduler = AgentScheduler(
            role_classes=self.agent_roles,
            default_harness=self.default_agent_config.harness,
            companion_role_names=self.companion_role_names,
            default_elastic_slots=config.elastic_slots,
            session_directory=self.session_directory,
        )
        self._initialize_session_skills()
        self._initialize_session_knowledge()
        self.workgroups: Workgroups = Workgroups(self)
        self.terminal_session_name: str = self.session_directory.name
        self.expected_terminal_socket: Path | None = None
        self.subworkflow_pane_prefix: str | None = None
        self.active_workspace_id: str = ""
        self.resume = False
        self.subworkflow_reparse_task = False
        self.standby = False
        self.prior_state: WorkflowState | None = None
        self.on_resumed: Callable[[], None] | None = None
        self.operator_transcript_sigs: dict[str, tuple[tuple[str, int, int], ...]] = {}
        self.member_tool_call_counts: dict[str, int] = load_persisted_member_tool_calls(
            self.runtime_directory
        )
        self.saved_tool_calls_warmed: bool = False
        self.shutting_down = False
        self.host_cancelled = False
        self.run_settlement = RunSettlement()
        self.pausing_on_shutdown = False
        self.storage_abandoned = False
        self.stop_reason: str | None = None
        self.report_outcome: str | None = None
        self.pause_at_cost_usd: float | None = None
        self.usage_ledger: SessionUsageLedger = SessionUsageLedger(self)
        self.last_published_states_entry: tuple[tuple[int, int] | None, str] | None = None
        self.async_persistence_enabled: bool = False
        self._agent_states_writer = CoalescedDiskWriter(
            "agent-states-writer",
            coalesce_seconds=self.BACKGROUND_PERSIST_COALESCE_SECONDS,
        )
        self._checkpoint_writer = CoalescedDiskWriter(
            "checkpoint-writer",
            coalesce_seconds=self.BACKGROUND_PERSIST_COALESCE_SECONDS,
        )
        self.workflow_started_monotonic: float = time.monotonic()
        self.parent_usage_listener: Callable[[SessionUsageSummary], None] | None = None
        self.parent_auth_listener: Callable[[str, bool], None] | None = None
        self.parent_active_work_target: tuple[BaseWorkflow, str] | None = None
        self.enclosing_parent_workflow: BaseWorkflow | None = None
        self.active_subworkflows: dict[str, BaseWorkflow] = {}
        self.auth_required_harnesses: set[str] = set()
        self.auth_badge_sync_tasks: set[asyncio.Task[None]] = set()

    # ------------------------------------------------------------------
    # Primary execution lifecycle and subworkflow / entry-agent API
    # ------------------------------------------------------------------

    @abstractmethod
    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Run workflow orchestration in `workspace_id`.

        Return `WorkflowState.STOPPED` when halted by a deadline, stop condition, or
        exhausted step budget, or `None` when the workflow finishes normally.
        """
        ...

    async def run(self, workspace_id: str) -> WorkflowState:
        """Execute `run_workflow`, drain `subflow_tasks`, and close all agent sessions concurrently."""
        return await execute_workflow_run(self, workspace_id)

    async def close_workflow(self) -> None:
        """Optional hook invoked as `run_workflow` exits, before awaiting `subflow_tasks`."""

    async def after_run_teardown(self) -> None:
        """Run optional post-close report or usage publication after all member runtimes close."""

    def on_turn_fault_pause(self, stop_reason: str) -> None:
        """Persist resumable checkpoint state before closing members when a turn fault pauses execution."""
        _ = stop_reason
        self.save_checkpoint()

    def notify_host_cancellation(self) -> None:
        """Wake workflow event loops immediately when the host receives `.stop-<pid>` or `SIGTERM`."""

    def mark_host_cancelled(self) -> None:
        """Latch explicit operator/host cancellation and cascade it to active in-process subworkflows."""
        self.host_cancelled = True
        self.shutting_down = True
        self.notify_host_cancellation()
        for child_workflow in tuple(self.active_subworkflows.values()):
            if not child_workflow.host_cancelled:
                child_workflow.mark_host_cancelled()

    def is_operator_host_stopping(self) -> bool:
        """Return `True` when this host or its root/enclosing parent is tearing down on explicit operator stop."""
        if self.host_cancelled:
            return True
        if self.expected_terminal_socket is not None and not self.expected_terminal_socket.exists():
            return True
        if (
            self.enclosing_parent_workflow is not None
            and self.enclosing_parent_workflow.is_operator_host_stopping()
        ):
            return True
        stop_name = f".stop-{os.getpid()}"
        if (self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / stop_name).is_file():
            return True
        from forersi.workflow_runtimes.runtime.subworkflows import resolve_root_owning_session_dir

        root_dir = resolve_root_owning_session_dir(self.session_directory)
        return (
            root_dir != self.session_directory
            and (root_dir / WorkflowConfig.RUNTIME_DIR_NAME / stop_name).is_file()
        )

    async def start_entry_agent[AgentT: BaseAgent](
        self,
        agent_class: type[AgentT],
        workspace_id: str,
        *,
        workgroup: Workgroup | None = None,
        focus_pane: bool = True,
        dormant: bool = False,
        initial_state: AgentState | None = None,
    ) -> AgentT:
        """Start the primary user-facing agent with CLI `--model` and `--effort` overrides.

        Called by workflow subclasses inside `run_workflow` (e.g. `CoordinatorAgent` in
        `TaskDefaultWorkflow`). Focuses the agent's pane in `workspace_id` when `focus_pane=True`,
        or mounts it as a zero-PTY dormant pane in standby when `dormant=True`.
        """
        target_group = workgroup if workgroup is not None else self.workgroups.global_workgroup
        entry_model = (
            self.config.entry_model
            if self.config.entry_model is not None
            else self.default_agent_config.model
        )
        entry_effort = (
            self.config.entry_effort
            if self.config.entry_effort is not None
            else _default_entry_agent_effort(
                self.config.harness_or_default,
                entry_model,
                role_name=agent_class.role_name,
                session_directory=self.session_directory,
            )
        )
        has_entry_override = entry_model is not None or entry_effort is not None
        entry_config = (
            replace(
                self.default_agent_config,
                model=entry_model,
                effort=entry_effort,
            )
            if has_entry_override
            else None
        )
        headless_only = not workspace_id
        return await self.agent_scheduler.create_agent(
            agent_class=agent_class,
            workgroup=target_group,
            agent_config=entry_config,
            workflow=self,
            workspace_id=workspace_id,
            is_entry_agent=True,
            focus_pane=focus_pane and not headless_only,
            dormant=dormant or headless_only,
            initial_state=initial_state,
        )

    async def run_subworkflow(
        self,
        workflow: str | Path | type[BaseWorkflow],
        *,
        task: str | Path | TaskSubmission,
        name: str | None = None,
        node_id: str | None = None,
        references: Sequence[str | Path] = (),
        harness: str | None = None,
        model: str | None = None,
        effort: ReasoningEffort | None = None,
        max_attempts: int | None = None,
        resume: bool | None = None,
        configure_workflow: Callable[[BaseWorkflow], None] | None = None,
    ) -> SubworkflowResult:
        """Execute or resume a subordinate workflow under `<session>/subworkflows/<name>/`.

        Shares this session's loopback `ToolMcpHost` and `SharedCache` (plus the active terminal
        workspace under `forersi.inner.<name>.*` for 1st-level subworkflows), rolls token/USD spend
        up into this session (and `node_id` when supplied) for unified cost accounting and budget
        enforcement, and publishes `<session>/runtime/subworkflows.json` so `Work progress`
        displays the run directly with 1-click drill-down.
        """
        from forersi.workflow_runtimes.runtime.subworkflows import execute_subworkflow

        return await execute_subworkflow(
            self,
            workflow,
            task=task,
            name=name,
            node_id=node_id,
            references=references,
            harness=harness,
            model=model,
            effort=effort,
            max_attempts=max_attempts,
            resume=resume,
            configure_workflow=configure_workflow,
        )

    # ------------------------------------------------------------------
    # Session skills, knowledge snapshots, and `--reference` inheritance
    # ------------------------------------------------------------------

    def refresh_session_skills(
        self,
        extra_specs: Sequence[str | Path] = (),
        *,
        working_directory: Path | None = None,
    ) -> tuple[SnapshottedSkill, ...]:
        """Additively snapshot `extra_specs` into `<session>/runtime/skills/` (used by hot-switch overlays)."""
        if extra_specs:
            resolved_extra = resolve_skill_specs(
                extra_specs,
                working_directory=working_directory or self._workflow_skill_base_dir(),
            )
            self.session_skills = snapshot_session_skills(
                self.session_directory,
                resolved_extra,
                additive=True,
            )
            self.sync_scheduler_available_skills()
        return self.session_skills

    def sync_scheduler_available_skills(self) -> None:
        """Publish active session skill slugs and names to `self.agent_scheduler` for allocation checks."""
        self.agent_scheduler.available_session_skill_names = frozenset(
            {
                *(skill.slug for skill in self.session_skills),
                *(skill.name for skill in self.session_skills),
            }
        )

    def effective_knowledge_roots(self) -> tuple[Path, ...]:
        """Return ordered read-only `KnowledgeStore.package_roots` backed by session snapshots and custom overlays."""
        return tuple(
            dict.fromkeys(
                (
                    *(kb.directory for kb in self.session_knowledge),
                    *self._unsnapshotted_custom_kb_dirs,
                )
            )
        )

    def refresh_session_knowledge(
        self,
        extra_specs: Sequence[str | Path] = (),
        *,
        working_directory: Path | None = None,
    ) -> tuple[SnapshottedKnowledge, ...]:
        """Additively snapshot `extra_specs` or reload persisted `<session>/runtime/knowledge/` views."""
        if extra_specs:
            resolved_extra = resolve_knowledge_specs(
                extra_specs,
                working_directory=working_directory or self._workflow_skill_base_dir(),
            )
            self.session_knowledge = snapshot_session_knowledge(
                self.session_directory,
                resolved_extra,
                additive=True,
            )
            self.session_knowledge_root = session_knowledge_snapshots_root(self.session_directory)
            self.sync_scheduler_available_knowledge()
            self.on_session_knowledge_refreshed()
        elif reloaded := load_snapshotted_session_knowledge(self.session_directory):
            self.session_knowledge = reloaded
            self.session_knowledge_root = session_knowledge_snapshots_root(self.session_directory)
            self.sync_scheduler_available_knowledge()
        return self.session_knowledge

    def on_session_knowledge_refreshed(self) -> None:
        """Optional hook invoked after `refresh_session_knowledge` updates session snapshots."""

    def sync_scheduler_available_knowledge(self) -> None:
        """Publish active session knowledge package slugs, names, and categories to `self.agent_scheduler`."""
        self.agent_scheduler.available_session_knowledge_names = frozenset(
            {
                *(kb.slug for kb in self.session_knowledge),
                *(kb.name for kb in self.session_knowledge),
            }
        )
        cat_map: dict[str, frozenset[str]] = {}
        for kb in self.session_knowledge:
            cats = frozenset((*kb.available_categories(), *kb.shadowed_categories()))
            cat_map[kb.slug.lower()] = cats
            cat_map[kb.name.lower()] = cats
        self.agent_scheduler.available_session_knowledge_categories = cat_map

    def bind_reference_sessions(self, reference_sessions: Sequence[ReferenceSession]) -> None:
        """Bind read-only prior sessions supplied via `--reference` and inherit their snapshotted skills and knowledge bases."""
        self.reference_sessions = tuple(reference_sessions)
        ref_dirs = tuple(ref.directory for ref in self.reference_sessions)
        updated_skills = inherit_reference_session_skills(
            self.session_directory,
            ref_dirs,
            self.session_skills,
            workflow_base_dir=self._workflow_skill_base_dir(),
        )
        if updated_skills is not None:
            self.session_skills = updated_skills
            self.sync_scheduler_available_skills()

        updated_knowledge = inherit_reference_session_knowledge(
            self.session_directory,
            ref_dirs,
            self.session_knowledge,
        )
        if updated_knowledge is not None:
            self.session_knowledge = updated_knowledge
            self.session_knowledge_root = session_knowledge_snapshots_root(self.session_directory)
            self.sync_scheduler_available_knowledge()
            self.on_session_knowledge_refreshed()

    # ------------------------------------------------------------------
    # Subclass contracts, prompt/directory hooks, and workgroup seats
    # ------------------------------------------------------------------

    def save_checkpoint(self) -> None:
        """Persist workflow-specific checkpoint state to disk (overridden by stateful subclasses)."""

    def paused_checkpoint_members(self) -> set[tuple[str, str]]:
        """Return `(workgroup_name, agent_name)` pairs active at pause when not `COMPLETED`."""
        return set()

    def saved_live_member_states(self) -> dict[tuple[str, str], str]:
        """Return `(workgroup_name, agent_name) -> state` for active checkpointed members on resume."""
        return {}

    def uninstantiated_member_state_specs(self) -> Sequence[SavedMemberSpec]:
        """Return pure in-memory specs for active or retired saved members not yet instantiated."""
        return ()

    def owns_workgroup_member_names_externally(self, workgroup_name: str) -> bool:
        """Return `True` when `workgroup_name` owns seat names per slot rather than scalar `saved_agent_names`."""
        _ = workgroup_name
        return False

    def bound_unspawned_member_names(self, workgroup_name: str) -> tuple[str, ...]:
        """Return persisted or slot-bound unspawned member names reserved in `workgroup_name`."""
        group = self.workgroups.workgroups_by_name.get(workgroup_name)
        if group is None:
            return ()
        scalar_names = (
            ()
            if self.owns_workgroup_member_names_externally(workgroup_name)
            else tuple(group.saved_agent_names.values())
        )
        return tuple(
            dict.fromkeys(
                name
                for name in (*group.saved_member_names, *scalar_names)
                if name and not group.is_member_retired(name)
            )
        )

    def saved_workgroup_member_names(self, workgroup_name: str) -> tuple[str, ...]:
        """Return saved member names belonging to `workgroup_name` awaiting lazy re-instantiation."""
        return self.bound_unspawned_member_names(workgroup_name)

    def logical_workgroup_names(self) -> tuple[str, ...]:
        """Return registered and uninstantiated logical workgroup names owned by this workflow."""
        names: list[str] = list(self.workgroups.workgroups_by_name)
        for spec in self.uninstantiated_member_state_specs():
            wg = spec.workgroup.strip()
            if wg and not spec.require_saved_history and wg not in names:
                names.append(wg)
        return tuple(names)

    def team_root_workflow(self) -> BaseWorkflow:
        """Return the enclosing root workflow owning shared team messaging across attached sidecars."""
        root: BaseWorkflow = self
        seen: set[int] = {id(root)}
        while (
            root.enclosing_parent_workflow is not None
            and id(root.enclosing_parent_workflow) not in seen
        ):
            root = root.enclosing_parent_workflow
            seen.add(id(root))
        return root

    def iter_team_workflows(self) -> tuple[BaseWorkflow, ...]:
        """Return `(root, *attached_subworkflows)` participating in shared team roster and messaging."""
        root = self.team_root_workflow()
        ordered: list[BaseWorkflow] = [root]
        queue: list[BaseWorkflow] = [root]
        seen: set[int] = {id(root)}
        while queue:
            current = queue.pop(0)
            for child in tuple(current.active_subworkflows.values()):
                if child.shutting_down or child.storage_abandoned or id(child) in seen:
                    continue
                seen.add(id(child))
                ordered.append(child)
                queue.append(child)
        return tuple(ordered)

    def notify_team_message_received(
        self,
        *,
        direct: bool,
        urgent: bool,
        target: str | None = None,
    ) -> None:
        """Optional hook waking resting or 0-token workflow seats when addressed by teammates."""
        _ = direct, urgent, target

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Return additional workflow-bound MCP tools registered on `agent` alongside its core tools."""
        _ = agent
        return ()

    def compaction_reanchor_paths(self, agent: BaseAgent) -> tuple[Path, ...]:
        """Return optional workflow reference files to re-read after compaction or context rotation."""
        _ = agent
        return ()

    def handoff_sections(self, agent: BaseAgent) -> tuple[HandoffSection, ...]:
        """Return optional `(heading, lines)` sections included in `agent`'s rotation handoff card."""
        _ = agent
        return ()

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Return deduplicated host directories all roles in this workflow may access outside `Path.cwd()`."""
        # Break import cycle with session_monitor -> base_workflow.
        from forersi.workflow_runtimes.monitoring.session_monitor import (
            collect_target_accessible_directories,
        )

        pool = getattr(self, "exploration_pool", None)
        candidates: list[Path] = [
            *collect_target_accessible_directories(self.session_directory, pool=pool),
            self.cache_directory.expanduser().resolve(),
        ]
        for reference in self.reference_sessions:
            candidates.extend(collect_target_accessible_directories(reference.directory))
        return prune_covered_directories(candidates)

    @classmethod
    def declared_role_activity_kinds(cls) -> dict[str, RoleActivityKind]:
        """Return `{role_name: RoleActivityKind}` declared by `agent_roles` and companion sidecars."""
        kinds: dict[str, RoleActivityKind] = {
            role_name: role_cls.activity_kind for role_name, role_cls in cls.agent_roles.items()
        }
        for comp_name in sorted(cls.companion_role_names):
            if comp_name in kinds:
                continue
            if comp_name in cls.companion_role_activity_kinds:
                kinds[comp_name] = cls.companion_role_activity_kinds[comp_name]
                continue
            with suppress(Exception):
                from forersi.workflow_runtimes.runtime.loader import (
                    companion_sidecar_workflow_name,
                    load_workflow_class,
                )

                sidecar_cls = load_workflow_class(companion_sidecar_workflow_name(comp_name))
                comp_role_cls = sidecar_cls.agent_roles.get(comp_name)
                if comp_role_cls is not None:
                    kinds[comp_name] = comp_role_cls.activity_kind
        return kinds

    @classmethod
    def validate_workflow_subclass_contracts(cls) -> tuple[str, ...]:
        """Return any static subclass contract violations checked during `forersi check`."""
        return ()

    def team_graph_metadata(self) -> dict[str, object]:
        """Return optional workflow-neutral pool queues and cross-pool links for `AgentTeamGraph`.

        Custom workflows and meta-workflows may return `{"pool_queues": {workgroup: [label, ...]},
        "active_links": [{"from_workgroup": src, "to_workgroup": dst}, ...]}` so `Work progress`
        renders arbitrary pool topologies and live collaboration wires without hardcoded role names.
        """
        return {}

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template` from `prompts_dirs` with `context`."""
        _ = exploration_id
        merged_context = dict(context) if context is not None else {}
        if self.config.cost_budget is not None:
            merged_context.setdefault("cli_cost_budget", self.config.cost_budget)
        if self.config.time_budget is not None:
            merged_context.setdefault("cli_time_budget", self.config.time_budget)
        return render_prompt_from_dirs(
            template,
            self.prompts_dirs,
            merged_context,
        )

    @classmethod
    def resolve_coupled_inner_workflow_spec(
        cls,
        *,
        task_text: str = "",
        reference_workflow_specs: Sequence[str] = (),
    ) -> str | None:
        """Return the inner workflow spec supervised by an outer meta-workflow, or `None`."""
        _ = task_text, reference_workflow_specs
        return None

    @classmethod
    def validate_saved_session(cls, session_directory: Path) -> None:
        """Verify persisted session stores in `session_directory` before reopening or resuming."""
        from forersi.workflow_runtimes.exploration_pool import ExplorationPool
        from forersi.workflow_runtimes.exploration_pool.task import Task
        from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports

        try:
            ExplorationPool(session_directory, read_only=True).read_progress()
            Task(session_directory, auto_start_clock=False)
            WatchdogReports(session_directory).list()
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as error:
            raise ValueError(
                f"Session {session_directory.name!r} uses an incompatible or corrupted saved format "
                f"and cannot be opened ({error}); delete it with "
                f"'forersi delete --session {session_directory.name}' or choose a new session name."
            ) from error

    # ------------------------------------------------------------------
    # Usage ledger, active-work accounting, and activity logging
    # ------------------------------------------------------------------

    @property
    def cached_usage_summary(self) -> SessionUsageSummary | None:
        """Return the latest cached `SessionUsageSummary` held by `self.usage_ledger`."""
        return self.usage_ledger.cached_usage_summary

    @property
    def endpoint_cache_sample_pool(self) -> EndpointCacheSamplePool:
        """Return the root workflow's single-owner `EndpointCacheSamplePool` across team & sidecars."""
        return self.team_root_workflow().usage_ledger.endpoint_cache_sample_pool

    def collect_usage(
        self,
        *,
        active_seconds: float | None = None,
        items: Sequence[ExplorationItem] | None = None,
    ) -> SessionUsageSummary:
        """Collect deduplicated LLM token usage, USD cost, and runtime metrics for this session."""
        return self.usage_ledger.collect_usage(active_seconds=active_seconds, items=items)

    async def record_member_turn_usage_async(
        self,
        agent: BaseAgent,
        *,
        node_ids: Sequence[str] = (),
        uncancelled: bool = False,
    ) -> None:
        """Attribute a member's newly consumed tokens/cost off the event loop."""
        await self.usage_ledger.record_member_turn_usage_async(
            agent,
            node_ids=node_ids,
            uncancelled=uncancelled,
        )

    def hydrate_member_prompt_trace(self, agent: BaseAgent) -> None:
        """Seed `agent`'s active conversation prompt metrics and model verification from disk on resume."""
        self.usage_ledger.hydrate_member_prompt_trace(agent)

    async def flush_usage_async(
        self,
        *,
        active_seconds: float | None = None,
        items: Sequence[ExplorationItem] | None = None,
        force: bool = False,
    ) -> SessionUsageSummary:
        """Persist session usage off-loop via the singleflight writer and throttled snapshots."""
        return await self.usage_ledger.flush_usage_async(
            active_seconds=active_seconds,
            items=items,
            force=force,
        )

    def notify_usage_listeners(self, summary: SessionUsageSummary) -> None:
        """Invoke `on_usage_updated` and propagate nested subworkflow spend to any parent workflow."""
        self.on_usage_updated(summary)
        if self.parent_usage_listener is not None:
            self.parent_usage_listener(summary)

    def on_usage_updated(self, summary: SessionUsageSummary) -> None:
        """Optional event-loop hook invoked when turn or report usage snapshots are refreshed."""

    def active_work_pool(self) -> ExplorationPool | None:
        """Return the owning `ExplorationPool` for per-node active work tracking, if any."""
        if self.storage_abandoned:
            return None
        if (parent := self._attached_parent_workflow()) is not None:
            return None if parent.storage_abandoned else parent.active_work_pool()
        if not getattr(self, "owns_exploration_pool", True):
            return None
        return getattr(self, "exploration_pool", None)

    def sample_active_work_clock(self) -> float:
        """Return pause-excluded active session seconds, delegating attached sidecars to their parent."""
        if (parent := self._attached_parent_workflow()) is not None:
            return parent.sample_active_work_clock()
        task_elapsed = getattr(getattr(self, "task", None), "elapsed_seconds", None)
        if isinstance(task_elapsed, int | float) and not isinstance(task_elapsed, bool):
            return max(0.0, float(task_elapsed))
        pool = self.active_work_pool()
        if pool is not None and (elapsed := pool.sample_elapsed_seconds()) is not None:
            return elapsed
        return max(0.0, time.monotonic() - self.workflow_started_monotonic)

    def is_active_work_clock_running(self) -> bool:
        """Return `True` once the active session clock has started ticking (after initial `submit_task`)."""
        if (parent := self._attached_parent_workflow()) is not None:
            return parent.is_active_work_clock_running()
        task_store = getattr(self, "task", None)
        if task_store is not None:
            return getattr(task_store, "active_since", None) is not None
        return True

    def begin_member_active_work(
        self,
        node_ids: Sequence[str],
        *,
        started_at_elapsed: float | None = None,
    ) -> tuple[str, ...]:
        """Open a live 1D active-work span when a turn segment is bound to a single node."""
        pool = self.active_work_pool()
        clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
        if pool is None or self.storage_abandoned or not clean_ids:
            return ()
        if len(clean_ids) == 1:
            pool.begin_active_work_span(clean_ids[0], started_at_elapsed=started_at_elapsed)
        return clean_ids

    def end_member_active_work_span(
        self,
        node_id: str,
        *,
        ended_at_elapsed: float | None = None,
    ) -> None:
        """Close one live 1D turn active-work span reference on `node_id`."""
        pool = self.active_work_pool()
        if pool is None or self.storage_abandoned or not node_id:
            return
        pool.end_active_work_span(node_id, ended_at_elapsed=ended_at_elapsed)

    def begin_parent_subworkflow_active_work(self) -> bool:
        """Open one 1D active-work span reference on any bound parent-workflow exploration node."""
        target = self.parent_active_work_target
        if target is None or self.storage_abandoned:
            return False
        parent_workflow, parent_node_id = target
        if parent_workflow.storage_abandoned:
            return False
        parent_pool = parent_workflow.active_work_pool()
        if parent_pool is None:
            return False
        parent_pool.begin_active_work_span(parent_node_id)
        return True

    def end_parent_subworkflow_active_work(self) -> None:
        """Close one 1D active-work span reference on any bound parent-workflow exploration node."""
        target = self.parent_active_work_target
        if target is None or self.storage_abandoned:
            return
        parent_workflow, parent_node_id = target
        if parent_workflow.storage_abandoned:
            return
        parent_pool = parent_workflow.active_work_pool()
        if parent_pool is None:
            return
        parent_pool.end_active_work_span(parent_node_id)

    def credit_multi_node_segment(
        self,
        node_ids: Sequence[str],
        *,
        started_clock: float,
        ended_clock: float,
        earliest_started_at: float | None = None,
    ) -> dict[str, float]:
        """Credit a multi-node (or one-shot) turn segment `[started_clock, ended_clock]` without 1D span overlap."""
        pool = self.active_work_pool()
        clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
        elapsed = max(0.0, float(ended_clock) - float(started_clock))
        if pool is None or self.storage_abandoned or not clean_ids or elapsed <= 0.0:
            return {}
        share = elapsed / len(clean_ids)
        credited: dict[str, float] = {}
        for node_id in clean_ids:
            claimed = pool.claim_active_work_segment(
                node_id,
                float(started_clock),
                float(ended_clock),
                max_seconds=share,
                earliest_started_at=earliest_started_at,
            )
            if claimed > 0.0:
                credited[node_id] = claimed
        return credited

    def record_member_activity_span(
        self,
        agent: BaseAgent,
        *,
        step: str,
        node_ids: Sequence[str],
        started_clock: float,
        ended_clock: float,
        pre_clock_seconds: float = 0.0,
        is_intervention: bool = False,
    ) -> None:
        """Persist one completed `[started_clock, ended_clock]` turn/segment interval to `activity.jsonl`."""
        owner = self
        seen: set[int] = {id(owner)}
        while (parent := owner._attached_parent_workflow()) is not None:
            if parent.storage_abandoned or id(parent) in seen:
                return
            seen.add(id(parent))
            owner = parent
        if owner.storage_abandoned:
            return
        clean_pre_clock = (
            max(0.0, float(pre_clock_seconds)) if math.isfinite(float(pre_clock_seconds)) else 0.0
        )
        if ended_clock <= started_clock and clean_pre_clock <= 0.0:
            return
        append_activity_record(
            owner.runtime_directory,
            ActivityRecord(
                workgroup=agent.workgroup.workgroup_name,
                agent=agent.agent_name,
                role=agent.role_name,
                kind=agent.activity_kind,
                step=step,
                node_ids=tuple(dict.fromkeys(nid for nid in node_ids if nid)),
                start_seconds=started_clock,
                end_seconds=ended_clock,
                is_intervention=is_intervention,
                pre_clock_seconds=clean_pre_clock,
            ),
        )

    def on_member_turn_attempt_started(self, agent: BaseAgent | None = None) -> None:
        """Run workflow-level pre-attempt accounting hooks when an agent turn attempt begins."""
        _ = agent

    def on_member_step_active_work_finished(
        self,
        agent: BaseAgent | None = None,
        *,
        unsynced_credited_by_node: Mapping[str, float] | None = None,
    ) -> None:
        """Run workflow-level cleanup hooks when an agent step or cycle scope exits."""
        _ = agent, unsynced_credited_by_node

    def on_member_turn_attempt_finished(
        self,
        agent: BaseAgent | None = None,
        *,
        credited_by_node: Mapping[str, float],
        started_clock: float,
        ended_clock: float,
    ) -> None:
        """Run workflow-level post-attempt hooks when an agent turn attempt settles."""
        _ = agent, credited_by_node, started_clock, ended_clock

    # ------------------------------------------------------------------
    # Sidebar badges, auth status, and coalesced background persistence
    # ------------------------------------------------------------------

    def effective_sidebar_state(self, agent: BaseAgent) -> str:
        """Return `agent`'s published state, surfacing `'auth_required'` on entry/Coordinator and resting waits."""
        return resolve_effective_member_state(self, agent)

    def effective_sidebar_wait_target(
        self,
        agent: BaseAgent,
        state: str | None = None,
    ) -> str:
        """Return a compact language-neutral wait target code (`eval:#12`, `review`, `inner`, etc.)."""
        if self.shutting_down or self.standby:
            return ""
        eff_state = state if state is not None else self.effective_sidebar_state(agent)
        if eff_state not in ("waiting", "queued", "sleeping"):
            return ""
        if eff_state == "queued":
            return "slot"
        role_name = agent.role_name
        if role_name == "Supervisor":
            return "inner"
        if eff_state != "waiting":
            return ""
        if role_name == "Checker":
            return "review"
        if role_name == "Experimenter":
            return "eval"
        if role_name == "Knowledge":
            return "curation"
        active_ids = agent.active_usage_node_ids()
        if active_ids:
            nid = active_ids[0]
            pool = self.active_work_pool()
            if pool is not None:
                with suppress(FileNotFoundError, sqlite3.Error):
                    item = pool.get(nid)
                    if item.status in ("queued_for_experiment", "experimenting"):
                        return f"eval:#{nid}"
                    if item.status == "pending_confirmation":
                        return f"review:#{nid}"
        return ""

    def set_harness_auth_required(self, harness_name: str, required: bool) -> None:
        """Update live sign-in-required status for `harness_name` and refresh Coordinator/sidebar badges."""
        key = normalize_short_harness(harness_name)
        if not key:
            return
        changed = False
        if required:
            if key not in self.auth_required_harnesses:
                self.auth_required_harnesses.add(key)
                changed = True
        elif key in self.auth_required_harnesses:
            self.auth_required_harnesses.discard(key)
            changed = True
        if self.parent_auth_listener is not None:
            self.parent_auth_listener(key, required)
        if not changed:
            return
        self.publish_agent_states()
        if self.shutting_down:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(sync_workflow_sidebar_panes(self, include_live_panes=True))
        self.auth_badge_sync_tasks.add(task)
        task.add_done_callback(self.auth_badge_sync_tasks.discard)

    def publish_agent_states(
        self,
        *,
        paused_all: bool = False,
        completed_all: bool = False,
    ) -> None:
        """Persist `<session>/runtime/agent_states.json` off-loop during active runs, or synchronously."""
        snapshot = capture_workflow_agent_states_snapshot(
            self,
            paused_all=paused_all,
            completed_all=completed_all,
        )
        if snapshot is None:
            return
        force_sync = (
            paused_all
            or completed_all
            or self.shutting_down
            or self.standby
            or not self.async_persistence_enabled
        )
        self._agent_states_writer.schedule(
            lambda: write_workflow_agent_states_snapshot(self, snapshot),
            force_sync=force_sync,
            can_coalesce=self._can_coalesce_background_writes,
        )

    def schedule_checkpoint_flush(self, flush_fn: Callable[[], None]) -> None:
        """Flush a pre-serialized checkpoint snapshot off-loop during active runs, or synchronously."""
        force_sync = self.shutting_down or self.standby or not self.async_persistence_enabled
        self._checkpoint_writer.schedule(
            flush_fn,
            force_sync=force_sync,
            can_coalesce=self._can_coalesce_background_writes,
        )

    async def flush_checkpoint_now(self, flush_fn: Callable[[], None]) -> None:
        """Await an off-loop checkpoint flush serialized under the single checkpoint write guard."""
        await self._checkpoint_writer.flush_now(flush_fn)

    async def drain_background_persistence(self) -> None:
        """Disable async write offloading and drain all in-flight persistence and badge sync tasks."""
        self.async_persistence_enabled = False
        await self._checkpoint_writer.drain()
        await self._agent_states_writer.drain()
        if pending_badge_tasks := tuple(
            task for task in self.auth_badge_sync_tasks if not task.done()
        ):
            await drain_tasks_uncancelled(pending_badge_tasks, cancel=True)

    # ------------------------------------------------------------------
    # Team messaging, quota recovery, reporting, and offline teardown
    # ------------------------------------------------------------------

    async def deliver_agent_notice(
        self,
        agent: BaseAgent,
        message: str,
        *,
        sender: BaseAgent | str | None = None,
        steer: bool = False,
        coalesce_key: str | None = None,
        recipient: str | None = None,
    ) -> bool:
        """Queue `message` into `agent`'s inbox by default, or steer mid-turn only when `steer=True`."""
        return await deliver_workflow_agent_notice(
            self,
            agent,
            message,
            sender=sender,
            steer=steer,
            coalesce_key=coalesce_key,
            recipient=recipient,
        )

    async def send_team_message(
        self,
        *,
        sender: BaseAgent,
        scope: SharedVisibilityScope = "member",
        message: str,
        target: str | None = None,
        urgent: bool = False,
    ) -> dict[str, object]:
        """Persist a scoped message and deliver point-to-point `scope="member"` notices."""
        return await send_workflow_team_message(
            self,
            sender=sender,
            scope=scope,
            message=message,
            target=target,
            urgent=urgent,
        )

    def resolve_saved_member_agent_config(
        self,
        role_name: str,
        agent_name: str,
        *,
        preferred_harness: str | None = None,
    ) -> AgentConfig | None:
        """Resolve slice-accurate `AgentConfig` for a saved member from the persisted `TaskRevision`."""
        return resolve_saved_member_config(
            self,
            role_name,
            agent_name,
            preferred_harness=preferred_harness,
        )

    async def reconcile_live_quota_recovery(self) -> bool:
        """Restore recovered primary model quotas, reload switched entry credentials, and clear `QUOTA_EXHAUSTED` badges."""
        return await reconcile_workflow_quota_recovery(self)

    @classmethod
    def render_session_report(
        cls,
        pool: ExplorationPool,
        goal: str,
        *,
        outcome: str | None = None,
        usage: SessionUsageSummary | None = None,
        knowledge_store: KnowledgeStore | None = None,
        write_brief: bool = True,
        render_charts: bool = True,
        chart_abort_event: threading.Event | None = None,
    ) -> None:
        """Render `<session>/report.md` (and optional `frontier_brief.md`) via the default report publisher."""
        from forersi.reporting.task_report import write_task_report

        write_task_report(
            pool,
            goal,
            outcome=outcome,
            usage=usage,
            knowledge_store=knowledge_store,
            write_brief=write_brief,
            render_charts=render_charts,
            chart_abort_event=chart_abort_event,
        )

    @classmethod
    def render_session_frontier_brief(
        cls,
        pool: ExplorationPool,
        goal: str,
        *,
        outcome: str | None = None,
        usage: SessionUsageSummary | None = None,
        knowledge_store: KnowledgeStore | None = None,
    ) -> None:
        """Render `<session>/explorations/frontier_brief.md` via the default brief publisher."""
        from forersi.reporting.frontier_brief import write_frontier_brief

        write_frontier_brief(
            pool,
            goal,
            outcome=outcome,
            usage=usage,
            knowledge_store=knowledge_store,
        )

    @classmethod
    async def cleanup_stopped_session_resources(
        cls,
        session_directory: Path,
        *,
        reason: str,
        retire: bool = False,
    ) -> None:
        """Release persisted background or external session resources on explicit stop or delete."""
        await cleanup_subworkflow_stopped_resources(
            session_directory,
            reason=reason,
            retire=retire,
        )

    @classmethod
    async def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize an already-paused session offline when the user terminates it from the UI."""
        await finalize_paused_workflow_session(
            cls,
            session_directory,
            reason,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _attached_parent_workflow(self) -> BaseWorkflow | None:
        attached_parent = getattr(self, "attached_parent", None)
        if isinstance(attached_parent, BaseWorkflow) and attached_parent is not self:
            return attached_parent
        return None

    def _can_coalesce_background_writes(self) -> bool:
        return self.async_persistence_enabled and not self.shutting_down

    def _workflow_skill_base_dir(self) -> Path:
        """Return the base directory used to resolve relative paths in `cls.skills`."""
        if self.workflow_package_dir is not None:
            return Path(self.workflow_package_dir).expanduser().resolve()
        with suppress(OSError, TypeError):
            return Path(inspect.getfile(type(self))).resolve().parent
        return Path.cwd().resolve()

    def _initialize_session_skills(self) -> None:
        """Resolve `cls.skills` + `config.skills` and materialize `<session>/runtime/skills/`."""
        self.session_skills = initialize_session_skills(
            self.session_directory,
            declared_skills=self.skills,
            config_skills=self.config.skills,
            workflow_base_dir=self._workflow_skill_base_dir(),
        )
        self.sync_scheduler_available_skills()

    def _initialize_session_knowledge(self) -> None:
        """Resolve `cls.knowledge`, custom `cls.knowledge_dirs`, and `config.knowledge` into `<session>/runtime/knowledge/`."""
        assembly = initialize_session_knowledge(
            self.session_directory,
            declared_knowledge=self.knowledge,
            declared_knowledge_dirs=self.knowledge_dirs,
            config_knowledge=self.config.knowledge,
            working_directory=self.working_directory,
            workflow_base_dir=self._workflow_skill_base_dir(),
        )
        self.session_knowledge = assembly.snapshots
        self.session_knowledge_root = assembly.snapshots_root
        self.custom_knowledge_dirs = assembly.custom_dirs
        self._unsnapshotted_custom_kb_dirs = assembly.unsnapshotted_custom_dirs
        self.sync_scheduler_available_knowledge()


def _default_entry_agent_effort(
    harness: str,
    model: str | None,
    *,
    role_name: str,
    session_directory: Path | None = None,
) -> ReasoningEffort | None:
    """Use lean `low` effort for Coordinator cold-start intake when supported, else harness default."""
    base_default = default_effort_for_harness_model(
        harness,
        model,
        session_directory=session_directory,
    )
    if base_default is None or role_name.strip().lower() != "coordinator":
        return base_default
    from forersi.agent_runtimes import canonical_harness_name
    from forersi.agent_runtimes.authentication import HARNESS_SUPPORTED_EFFORTS

    canonical = canonical_harness_name(harness)
    if "low" not in HARNESS_SUPPORTED_EFFORTS.get(canonical, frozenset()):
        return base_default
    if canonical == "antigravity" and model:
        from forersi.agent_runtimes.antigravity.customizations import agy_model_supported_efforts

        supported = agy_model_supported_efforts(model)
        if supported is not None and "low" not in supported:
            return base_default
    return "low"
