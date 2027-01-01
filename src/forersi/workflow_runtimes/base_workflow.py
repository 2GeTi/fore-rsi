# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base workflow runtime and reusable cache layout shared by built-in and custom workflows."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
import re
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from subprocess import CalledProcessError
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeVar
from uuid import uuid4

from loguru import logger

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.authentication import (
    default_effort_for_harness_model,
    default_harness_model,
)
from forersi.agent_runtimes.base_runtime import AgentRuntime
from forersi.agent_runtimes.usage.store import (
    resolve_canonical_member_target,
    stat_sig,
)
from forersi.agent_runtimes.usage.summary import (
    MemberUsage,
    SessionUsageSummary,
    TokenUsage,
    build_session_usage_summary,
    collect_session_usage,
    collect_single_member_usage,
    latest_member_prompt_tokens,
    normalize_short_harness,
    read_saved_session_usage,
    save_session_usage,
)
from forersi.config import AgentConfig, ReasoningEffort, WorkflowConfig, user_state_dir
from forersi.sessions.location import (
    SESSION_CWDS_DIR_NAME,
    ensure_isolated_session_cwd,
    is_isolated_session_cwd,
    read_session_workflow_record,
    resolve_enclosing_git_root,
)
from forersi.utils.paths import (
    prune_covered_directories,
    read_json_object,
    remove_directory_tree,
    resolve_project_path,
    write_private_text,
)
from forersi.utils.prompt_renderer import render_prompt_from_dirs
from forersi.workflow_runtimes._run_settlement import (
    _RunSettlement,
    drain_tasks_uncancelled,
    execute_workflow_run,
)
from forersi.workflow_runtimes.base_agent import AgentState
from forersi.workflow_runtimes.handoffs.briefing import (
    HandoffSection,
    has_pending_turn1_briefing,
)
from forersi.workflow_runtimes.knowledge.resolver import (
    ResolvedKnowledge,
    SnapshottedKnowledge,
    discover_available_knowledge,
    is_knowledge_package_dir,
    load_snapshotted_session_knowledge,
    resolve_builtin_knowledge_dir,
    resolve_knowledge_specs,
    session_knowledge_snapshots_root,
    snapshot_session_knowledge,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    SharedDocs,
    SharedVisibilityScope,
    normalize_team_message_newlines,
)
from forersi.workflow_runtimes.knowledge.skills import (
    ResolvedSkill,
    SnapshottedSkill,
    discover_available_skills,
    load_snapshotted_session_skills,
    resolve_skill_specs,
    session_skills_root,
    snapshot_session_skills,
)
from forersi.workflow_runtimes.monitoring.activity_log import ActivityRecord, append_activity_record
from forersi.workflow_runtimes.monitoring.member_snapshot import (
    list_workflow_team_members,
    publish_workflow_agent_states,
    resolve_effective_member_state,
)
from forersi.workflow_runtimes.monitoring.sidebar_panes import sync_workflow_sidebar_panes
from forersi.workflow_runtimes.types import RoleActivityKind, WorkflowState
from forersi.workflow_runtimes.workspaces.provisioning import (
    prune_git_common_dir,
    prune_git_worktrees,
)

if TYPE_CHECKING:
    from forersi.agent_runtimes.tools.playwright_mcp import SharedPlaywrightMcpServer
    from forersi.agent_runtimes.tools.tool_mcp import AgentTool, ToolMcpHost
    from forersi.agent_runtimes.usage.store import PromptTokenTrace
    from forersi.workflow_runtimes.agent_scheduler import AgentAllocation, AgentScheduler
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
    from forersi.workflow_runtimes.exploration_pool.task import Task, TaskSubmission
    from forersi.workflow_runtimes.handoffs.turn_errors import AgentQuotaExhaustedError
    from forersi.workflow_runtimes.knowledge.store import KnowledgeStore
    from forersi.workflow_runtimes.state_graph import InboxMessage
    from forersi.workflow_runtimes.subworkflows import SubworkflowResult
    from forersi.workflow_runtimes.workgroup import Workgroup, Workgroups

__all__ = [
    "AgentT",
    "BaseWorkflow",
    "ReferenceSession",
    "SharedCache",
    "monotonic_max_token_usage",
]

AgentT = TypeVar("AgentT", bound="BaseAgent")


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


@dataclass(frozen=True)
class SharedCache:
    """Cross-branch and cross-session reusable heavy infrastructure cache (`--cache-dir`).

    Owned by `BaseWorkflow.shared_cache` and preserved across `forersi delete` so heavy
    host-level assets (prepared virtual environments, compiler/JIT caches, model weights,
    datasets, and workflow-scoped caches) are reused across sessions without redownloading
    or rebuilding. Ephemeral external papers and cloned reference repos belong in each
    session's isolated `<session>/runtime/research/{literature,repos}` directory so fresh
    sessions never inherit cross-project clutter or anchor on stale downloads.

    Directory namespaces (created lazily by their consumers):
        `<root>/envs/`               — reusable native virtual environments and toolchains
        `<root>/workflows/<name>/`   — isolated cross-session cache owned by workflow `<name>`
        `<root>/repos/`              — optional offline pre-staged repos and legacy worktree bases
        `<root>/literature/`         — optional offline pre-staged full-text papers and specs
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
                --> finally: close_workflow()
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
    owns_exploration_pool: ClassVar[bool] = True
    # Only workflows that operate directly on the launch repository checkout (such as
    # `ForersiMaintainWorkflow`) bind `agent_working_directory` to that checkout root; all other
    # workflows isolate CLI agents under `<user_state_dir>/session-cwds/<session_uuid>/`.
    binds_launch_repository_cwd: ClassVar[bool] = False
    PORTABLE_SNAPSHOT_MIN_INTERVAL_SECONDS: ClassVar[float] = 180.0
    COORDINATOR_ROTATE_REQUEST_NAME: ClassVar[str] = "coordinator_rotate.request"

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize workflow settings, storage paths, MCP hosting, role scheduling, and workgroups."""
        self.config = config
        self.cli_cost_budget: float | None = None
        self.cli_time_budget: float | None = None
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
        self.research_directory = (self.runtime_directory / "research").resolve()
        self.research_repos_dir = self.research_directory / "repos"
        self.research_literature_dir = self.research_directory / "literature"
        saved_record = read_session_workflow_record(self.session_directory)
        raw_saved_wd = saved_record.get("working_directory") if saved_record is not None else None
        self.working_directory: Path = (
            Path(raw_saved_wd).expanduser().resolve()
            if isinstance(raw_saved_wd, str)
            and raw_saved_wd.strip()
            and Path(raw_saved_wd).expanduser().is_dir()
            else Path.cwd().resolve()
        )
        (
            self.session_uuid,
            self.agent_working_directory,
            self.context_scope_root,
        ) = self._compute_session_agent_working_directory(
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
        self.reference_sessions: tuple[ReferenceSession, ...] = ()
        self.session_skills_root: Path = session_skills_root(self.session_directory)
        self.session_skills: tuple[SnapshottedSkill, ...] = ()
        self.session_knowledge_root: Path = session_knowledge_snapshots_root(self.session_directory)
        self.session_knowledge: tuple[SnapshottedKnowledge, ...] = ()
        self.custom_knowledge_dirs: tuple[Path, ...] = ()
        self._unsnapshotted_custom_kb_dirs: tuple[Path, ...] = ()
        from forersi.agent_runtimes.tools.playwright_mcp import (
            SharedPlaywrightMcpServer,
            bind_playwright_mcp_server,
        )
        from forersi.agent_runtimes.tools.tool_mcp import ToolMcpHost
        from forersi.workflow_runtimes.agent_scheduler import AgentScheduler
        from forersi.workflow_runtimes.workgroup import Workgroups

        self.subflow_tasks = asyncio.TaskGroup()
        self.tool_mcp_host: ToolMcpHost = ToolMcpHost()
        self.playwright_mcp: SharedPlaywrightMcpServer | None = SharedPlaywrightMcpServer(
            working_directory=lambda: self.agent_working_directory,
        )
        self._owns_playwright_mcp: bool = True
        bind_playwright_mcp_server(self.tool_mcp_host, self.playwright_mcp)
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
        self._expected_terminal_socket: Path | None = None
        self.subworkflow_pane_prefix: str | None = None
        self.active_workspace_id: str = ""
        self.resume = False
        self.subworkflow_reparse_task = False
        self.standby = False
        self.prior_state: WorkflowState | None = None
        self.on_resumed: Callable[[], None] | None = None
        self.operator_transcript_sigs: dict[str, tuple[tuple[str, int, int], ...]] = {}
        self.member_tool_call_counts: dict[str, int] = self._load_persisted_member_tool_calls()
        self._saved_tool_calls_warmed = False
        self.shutting_down = False
        self.host_cancelled = False
        self._run_settlement = _RunSettlement()
        self.pausing_on_shutdown = False
        self.storage_abandoned = False
        self.stop_reason: str | None = None
        self.report_outcome: str | None = None
        self._usage_lock = threading.RLock()
        self._event_loop: asyncio.AbstractEventLoop | None = None
        with suppress(RuntimeError):
            self._event_loop = asyncio.get_running_loop()
        self.node_usage_loaded = False
        self.by_node_usage: dict[str, TokenUsage] = {}
        self.member_usage_watermarks: dict[str, TokenUsage] = {}
        self.cached_member_usages: dict[tuple[str, str, str], MemberUsage] = {}
        self.cached_usage_summary: SessionUsageSummary | None = None
        self.pending_usage_summary: SessionUsageSummary | None = None
        self.pending_usage_handle: asyncio.TimerHandle | None = None
        self.last_usage_written_at: float = 0.0
        self._last_subworkflow_usage_refresh_at: float = 0.0
        self._pending_subworkflow_usage_handle: asyncio.TimerHandle | None = None
        self._subworkflow_usage_refresh_task: asyncio.Task[None] | None = None
        self._subworkflow_usage_refresh_dirty: bool = False
        self.last_portable_snapshot_at: float | None = None
        self.portable_snapshot_task: asyncio.Task[None] | None = None
        self._last_quota_reconcile_mono: float = 0.0
        self._last_oauth_state_sig: tuple[object, ...] | None = None
        self.last_published_states_entry: tuple[tuple[int, int] | None, str] | None = None
        self.standby_started_at: float = time.monotonic()
        self.workflow_started_monotonic: float = self.standby_started_at
        self.standby_last_client_check: float = 0.0
        self.standby_saw_terminal_server: bool = False
        self.standby_saw_attached_client: bool = False
        self.standby_unattached_since: float | None = None
        self.parent_usage_listener: Callable[[], None] | None = None
        self.parent_auth_listener: Callable[[str, bool], None] | None = None
        self.parent_active_work_target: tuple[BaseWorkflow, str] | None = None
        self.enclosing_parent_workflow: BaseWorkflow | None = None
        self.active_subworkflows: dict[str, BaseWorkflow] = {}
        self.auth_required_harnesses: set[str] = set()
        self.auth_badge_sync_tasks: set[asyncio.Task[None]] = set()
        self._entry_handoff_tasks: dict[str, asyncio.Task[None]] = {}

    @staticmethod
    def _compute_session_agent_working_directory(
        *,
        binds_launch_repository_cwd: bool,
        launch_working_directory: Path,
        record: Mapping[str, object] | None = None,
        existing_uuid: str | None = None,
    ) -> tuple[str, Path, Path]:
        """Compute `(session_uuid, agent_working_directory, context_scope_root)` in memory without disk writes."""
        safe_uuid_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
        session_uuid = ""
        if record is not None:
            raw_uuid = record.get("session_uuid")
            if isinstance(raw_uuid, str) and safe_uuid_re.fullmatch(raw_uuid.strip()):
                session_uuid = raw_uuid.strip()
            if not session_uuid:
                raw_agent_cwd = record.get("agent_working_directory")
                if isinstance(raw_agent_cwd, str) and raw_agent_cwd.strip():
                    normalized = raw_agent_cwd.strip().replace("\\", "/").rstrip("/")
                    marker = f"/{SESSION_CWDS_DIR_NAME}/"
                    if marker in normalized:
                        tail = normalized.rsplit(marker, 1)[-1]
                        if safe_uuid_re.fullmatch(tail):
                            session_uuid = tail
        if not session_uuid and existing_uuid and safe_uuid_re.fullmatch(existing_uuid.strip()):
            session_uuid = existing_uuid.strip()
        if not session_uuid:
            session_uuid = uuid4().hex

        if not binds_launch_repository_cwd:
            isolated = (user_state_dir() / SESSION_CWDS_DIR_NAME / session_uuid).resolve()
            return session_uuid, isolated, isolated

        if record is not None:
            raw_saved = record.get("agent_working_directory")
            if isinstance(raw_saved, str) and raw_saved.strip():
                saved_candidate = Path(raw_saved.strip()).expanduser()
                if saved_candidate.is_dir():
                    resolved_saved = saved_candidate.resolve()
                    raw_scope = record.get("context_scope_root")
                    scope_root = (
                        Path(raw_scope.strip()).expanduser().resolve()
                        if isinstance(raw_scope, str)
                        and raw_scope.strip()
                        and Path(raw_scope.strip()).expanduser().is_dir()
                        else resolved_saved
                    )
                    return session_uuid, resolved_saved, scope_root

        repo_root = resolve_enclosing_git_root(launch_working_directory)
        return session_uuid, repo_root, repo_root

    def ensure_agent_working_directory(self) -> Path:
        """Materialize `<user_state_dir>/session-cwds/<session_uuid>` and `.owner.json` on actual launch."""
        if not self.binds_launch_repository_cwd:
            isolated = ensure_isolated_session_cwd(self.session_uuid)
            self.agent_working_directory = isolated
            self.context_scope_root = isolated
            owner_file = isolated / ".owner.json"
            with suppress(OSError):
                write_private_text(
                    owner_file,
                    json.dumps(
                        {
                            "session_dir": str(self.session_directory.resolve()),
                            "session_name": self.session_directory.name,
                            "pid": os.getpid(),
                            "created_at": time.time(),
                        }
                    )
                    + "\n",
                )
            return isolated
        return self.agent_working_directory

    @staticmethod
    def cleanup_orphaned_session_cwds(
        active_session_uuid: str | None = None,
        *,
        stale_unowned_seconds: float = 86_400.0,
    ) -> int:
        """Prune orphaned `session-cwds/<uuid>` directories whose owning session no longer exists."""
        cwds_root = (user_state_dir() / SESSION_CWDS_DIR_NAME).resolve()
        if not cwds_root.is_dir():
            return 0
        now = time.time()
        removed = 0
        entries: list[Path] = []
        with suppress(OSError):
            entries = list(cwds_root.iterdir())
        for entry in entries:
            if not entry.is_dir() or entry.is_symlink():
                continue
            if active_session_uuid and entry.name == active_session_uuid:
                continue
            if not is_isolated_session_cwd(entry):
                continue
            owner_file = entry / ".owner.json"
            if owner_file.is_file():
                payload = read_json_object(owner_file)
                raw_session_dir = payload.get("session_dir") if isinstance(payload, dict) else None
                if (
                    isinstance(raw_session_dir, str)
                    and raw_session_dir.strip()
                    and not Path(raw_session_dir).expanduser().exists()
                ):
                    remove_directory_tree(entry, ignore_errors=True)
                    removed += 1
                continue
            with suppress(OSError):
                st = entry.stat()
                if (now - st.st_mtime) < stale_unowned_seconds:
                    continue
                children = [child.name for child in entry.iterdir()]
                if not children or children == [".git"]:
                    remove_directory_tree(entry, ignore_errors=True)
                    removed += 1
        return removed

    def _workflow_skill_base_dir(self) -> Path:
        """Return the base directory used to resolve relative paths in `cls.skills`."""
        if self.workflow_package_dir is not None:
            return Path(self.workflow_package_dir).expanduser().resolve()
        with suppress(OSError, TypeError):
            return Path(inspect.getfile(type(self))).resolve().parent
        return Path.cwd().resolve()

    def _initialize_session_skills(self) -> None:
        """Resolve `cls.skills` + `config.skills` and materialize `<session>/runtime/skills/`."""
        has_existing = (self.session_skills_root / "skills").is_dir()
        resolved_list = []
        if self.skills:
            resolved_list.extend(
                resolve_skill_specs(self.skills, working_directory=self._workflow_skill_base_dir())
            )
        if self.config.skills:
            resolved_list.extend(
                resolve_skill_specs(self.config.skills, working_directory=Path.cwd().resolve())
            )
        if resolved_list:
            self.session_skills = snapshot_session_skills(
                self.session_directory,
                resolved_list,
                additive=has_existing,
            )
        elif has_existing:
            self.session_skills = load_snapshotted_session_skills(self.session_directory)
        else:
            self.session_skills = ()
        self._sync_scheduler_available_skills()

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
            self._sync_scheduler_available_skills()
        return self.session_skills

    def _sync_scheduler_available_skills(self) -> None:
        """Publish active session skill slugs and names to `self.agent_scheduler` for allocation checks."""
        self.agent_scheduler.available_session_skill_names = frozenset(
            {
                *(skill.slug for skill in self.session_skills),
                *(skill.name for skill in self.session_skills),
            }
        )

    def discoverable_optional_skills(self) -> tuple[ResolvedSkill, ...]:
        """Return valid optional skills in `local/skills/` and `skills/` not yet snapshotted onto this session."""
        mounted_keys = {
            *(skill.slug.lower() for skill in self.session_skills),
            *(skill.name.lower() for skill in self.session_skills),
            *(str(Path(skill.source_directory).resolve()) for skill in self.session_skills),
        }
        discovered = discover_available_skills(self.working_directory)
        return tuple(
            item
            for item in discovered
            if item.slug.lower() not in mounted_keys
            and item.name.lower() not in mounted_keys
            and str(item.source_directory.resolve()) not in mounted_keys
        )

    def _resolve_declared_knowledge_spec(self, spec: str | Path) -> tuple[ResolvedKnowledge, ...]:
        """Resolve a `cls.knowledge` spec against `working_directory`, falling back to the workflow package dir."""
        raw = str(spec).strip()
        wf_dir = self._workflow_skill_base_dir()
        if raw.startswith("."):
            return resolve_knowledge_specs((spec,), working_directory=wf_dir)
        try:
            return resolve_knowledge_specs((spec,), working_directory=self.working_directory)
        except ValueError:
            if wf_dir != self.working_directory:
                return resolve_knowledge_specs((spec,), working_directory=wf_dir)
            raise

    def _initialize_session_knowledge(self) -> None:
        """Resolve `cls.knowledge`, custom `cls.knowledge_dirs`, and `config.knowledge` into `<session>/runtime/knowledge/`."""
        existing_snapshots = load_snapshotted_session_knowledge(self.session_directory)
        has_existing = bool(existing_snapshots)
        existing_names = {
            *(snap.slug.lower() for snap in existing_snapshots),
            *(snap.name.lower() for snap in existing_snapshots),
        }
        existing_sources = {
            str(Path(snap.source_directory).expanduser().resolve())
            for snap in existing_snapshots
            if snap.source_directory
        }

        declared_specs_resolved: list[ResolvedKnowledge] = []
        for spec in self.knowledge:
            declared_specs_resolved.extend(self._resolve_declared_knowledge_spec(spec))
        default_builtin_dirs = {
            resolve_builtin_knowledge_dir(item.name).resolve() for item in declared_specs_resolved
        } | {item.source_directory.resolve() for item in declared_specs_resolved}

        custom_dirs: list[Path] = []
        custom_resolved: list[ResolvedKnowledge] = []
        unsnapshotted_custom: list[Path] = []
        for raw_dir in self.knowledge_dirs:
            resolved_dir = Path(raw_dir).expanduser().resolve()
            if resolved_dir in default_builtin_dirs or resolved_dir in custom_dirs:
                continue
            custom_dirs.append(resolved_dir)
            if has_existing and (
                resolved_dir.name.lower() in existing_names or str(resolved_dir) in existing_sources
            ):
                continue
            if is_knowledge_package_dir(resolved_dir):
                try:
                    custom_resolved.extend(
                        resolve_knowledge_specs(
                            (resolved_dir,),
                            working_directory=self._workflow_skill_base_dir(),
                        )
                    )
                except ValueError:
                    unsnapshotted_custom.append(resolved_dir)
            elif resolved_dir.is_dir():
                unsnapshotted_custom.append(resolved_dir)
        self.custom_knowledge_dirs = tuple(custom_dirs)
        self._unsnapshotted_custom_kb_dirs = tuple(unsnapshotted_custom)

        default_to_snapshot = [
            item
            for item in (*custom_resolved, *declared_specs_resolved)
            if not has_existing
            or (
                item.slug.lower() not in existing_names
                and item.name.lower() not in existing_names
                and str(item.source_directory.resolve()) not in existing_sources
            )
        ]

        cli_resolved: list[ResolvedKnowledge] = []
        if self.config.knowledge:
            cli_resolved.extend(
                resolve_knowledge_specs(
                    self.config.knowledge,
                    working_directory=Path.cwd().resolve(),
                )
            )

        resolved_list = [*default_to_snapshot, *cli_resolved]
        if resolved_list:
            self.session_knowledge = snapshot_session_knowledge(
                self.session_directory,
                resolved_list,
                additive=has_existing,
            )
            self.session_knowledge_root = session_knowledge_snapshots_root(self.session_directory)
        elif has_existing:
            self.session_knowledge = existing_snapshots
        else:
            self.session_knowledge = ()
        self._sync_scheduler_available_knowledge()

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
        """Additively snapshot `extra_specs` into `<session>/runtime/knowledge/` and refresh live views."""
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
            self._sync_scheduler_available_knowledge()
            self.on_session_knowledge_refreshed()
        return self.session_knowledge

    def on_session_knowledge_refreshed(self) -> None:
        """Optional hook invoked after `refresh_session_knowledge` updates session snapshots."""

    def _sync_scheduler_available_knowledge(self) -> None:
        """Publish active session knowledge package slugs, names, and categories to `self.agent_scheduler`."""
        self.agent_scheduler.available_session_knowledge_names = frozenset(
            {
                *(kb.slug for kb in self.session_knowledge),
                *(kb.name for kb in self.session_knowledge),
            }
        )
        cat_map: dict[str, frozenset[str]] = {}
        for kb in self.session_knowledge:
            cats = frozenset(kb.available_categories())
            cat_map[kb.slug.lower()] = cats
            cat_map[kb.name.lower()] = cats
        self.agent_scheduler.available_session_knowledge_categories = cat_map

    def discoverable_optional_knowledge(self) -> tuple[ResolvedKnowledge, ...]:
        """Return valid optional knowledge packages in `local/knowledge/` and `knowledge/` not yet snapshotted onto this session."""
        mounted_keys = {
            *(kb.slug.lower() for kb in self.session_knowledge),
            *(kb.name.lower() for kb in self.session_knowledge),
            *(
                str(Path(kb.source_directory).resolve())
                for kb in self.session_knowledge
                if kb.source_directory
            ),
        }
        layer_dedicated_builtins = frozenset({"workflows"})
        discovered = discover_available_knowledge(working_directory=self.working_directory)
        return tuple(
            item
            for item in discovered
            if not (item.origin == "builtin" and item.slug.lower() in layer_dedicated_builtins)
            and item.slug.lower() not in mounted_keys
            and item.name.lower() not in mounted_keys
            and str(item.source_directory.resolve()) not in mounted_keys
        )

    @abstractmethod
    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Run workflow orchestration in `workspace_id`.

        Return `WorkflowState.STOPPED` when halted by a deadline, stop condition, or
        exhausted step budget, or `None` when the workflow finishes normally.
        """
        ...

    async def close_workflow(self) -> None:
        """Optional hook invoked as `run_workflow` exits, before awaiting `subflow_tasks`."""
        self._cancel_pending_subworkflow_usage_refresh()
        task = self._subworkflow_usage_refresh_task
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        self._subworkflow_usage_refresh_task = None

    def notify_host_cancellation(self) -> None:
        """Wake workflow event loops immediately when the host receives `.stop-<pid>` or `SIGTERM`."""

    def _cancel_entry_handoff_tasks(self) -> None:
        """Cancel any in-flight background entry-pane Turn-1 handoff tasks."""
        for task in tuple(self._entry_handoff_tasks.values()):
            if not task.done():
                task.cancel()
        self._entry_handoff_tasks.clear()

    def _spawn_entry_handoff_task(self, agent: BaseAgent) -> asyncio.Task[None] | None:
        """Launch `agent.dispatch_pending_entry_handoff_if_needed()` as a single-flight background task."""
        member_key = agent.get_full_name()
        existing = self._entry_handoff_tasks.get(member_key)
        if existing is not None and not existing.done():
            return existing
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None

        async def _run_handoff() -> None:
            try:
                dispatched = await agent.dispatch_pending_entry_handoff_if_needed()
                if dispatched and not self.shutting_down:
                    self.publish_agent_states()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                logger.warning(
                    "Background entry handoff for {} did not complete: {}",
                    member_key,
                    error,
                )
            finally:
                if self._entry_handoff_tasks.get(member_key) is task:
                    self._entry_handoff_tasks.pop(member_key, None)

        task = loop.create_task(_run_handoff())
        self._entry_handoff_tasks[member_key] = task
        return task

    def mark_host_cancelled(self) -> None:
        """Latch explicit operator/host cancellation and cascade it to active in-process subworkflows."""
        self.host_cancelled = True
        self.shutting_down = True
        self._cancel_entry_handoff_tasks()
        self.notify_host_cancellation()
        for child_workflow in tuple(self.active_subworkflows.values()):
            if not child_workflow.host_cancelled:
                child_workflow.mark_host_cancelled()

    def is_operator_host_stopping(self) -> bool:
        """Return `True` when this host or its root/enclosing parent is tearing down on explicit operator stop."""
        if self.host_cancelled:
            return True
        if (
            self._expected_terminal_socket is not None
            and not self._expected_terminal_socket.exists()
        ):
            return True
        if (
            self.enclosing_parent_workflow is not None
            and self.enclosing_parent_workflow.is_operator_host_stopping()
        ):
            return True
        stop_name = f".stop-{os.getpid()}"
        if (self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / stop_name).is_file():
            return True
        from forersi.workflow_runtimes.subworkflows import resolve_root_owning_session_dir

        root_dir = resolve_root_owning_session_dir(self.session_directory)
        return (
            root_dir != self.session_directory
            and (root_dir / WorkflowConfig.RUNTIME_DIR_NAME / stop_name).is_file()
        )

    def on_turn_fault_pause(self, stop_reason: str) -> None:
        """Persist resumable checkpoint state before closing members when a turn fault pauses execution."""
        _ = stop_reason
        self.save_checkpoint()

    async def after_run_teardown(self) -> None:
        """Run optional post-close report or usage publication after all member runtimes close."""

    async def _close_playwright_mcp(self) -> None:
        """Deterministically reap this workflow's owned shared Playwright MCP server tree."""
        if not self._owns_playwright_mcp or self.playwright_mcp is None:
            return
        close_task = asyncio.create_task(self.playwright_mcp.close())
        caught_cancel = await drain_tasks_uncancelled((close_task,), cancel=False)
        if caught_cancel:
            raise asyncio.CancelledError

    async def run(self, workspace_id: str) -> WorkflowState:
        """Execute `run_workflow`, drain `subflow_tasks`, and close all agent sessions concurrently."""
        self._event_loop = asyncio.get_running_loop()
        try:
            return await execute_workflow_run(self, workspace_id)
        finally:
            self._cancel_entry_handoff_tasks()
            await self._close_playwright_mcp()

    async def start_entry_agent(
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
            else default_effort_for_harness_model(
                self.config.harness_or_default,
                entry_model,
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

    def bind_reference_sessions(self, reference_sessions: Sequence[ReferenceSession]) -> None:
        """Bind read-only prior sessions supplied via `--reference` and inherit their snapshotted skills and knowledge bases."""
        self.reference_sessions = tuple(reference_sessions)
        existing_keys = {
            *(skill.slug.lower() for skill in self.session_skills),
            *(skill.name.lower() for skill in self.session_skills),
            *(str(Path(skill.source_directory).resolve()) for skill in self.session_skills),
        }
        inherited_dirs: list[Path] = []
        for ref in self.reference_sessions:
            for snap in load_snapshotted_session_skills(ref.directory):
                if (
                    snap.skill_file.is_file()
                    and snap.slug.lower() not in existing_keys
                    and snap.name.lower() not in existing_keys
                    and snap.directory not in inherited_dirs
                ):
                    inherited_dirs.append(snap.directory)
        if inherited_dirs:
            with suppress(OSError, ValueError):
                self.refresh_session_skills(inherited_dirs)

        existing_kb_keys = {
            *(kb.slug.lower() for kb in self.session_knowledge),
            *(kb.name.lower() for kb in self.session_knowledge),
            *(
                str(Path(kb.source_directory).resolve())
                for kb in self.session_knowledge
                if kb.source_directory
            ),
        }
        inherited_kbs: list[ResolvedKnowledge] = []
        for ref in self.reference_sessions:
            for snap_kb in load_snapshotted_session_knowledge(ref.directory):
                if (
                    is_knowledge_package_dir(snap_kb.directory)
                    and snap_kb.slug.lower() not in existing_kb_keys
                    and snap_kb.name.lower() not in existing_kb_keys
                ):
                    existing_kb_keys.add(snap_kb.slug.lower())
                    existing_kb_keys.add(snap_kb.name.lower())
                    inherited_kbs.append(
                        ResolvedKnowledge(
                            slug=snap_kb.slug,
                            name=snap_kb.name,
                            description=snap_kb.description,
                            entry_count=snap_kb.entry_count,
                            source_directory=snap_kb.directory,
                            origin=snap_kb.origin,
                            local_overlay_files=snap_kb.local_overlay_files,
                        )
                    )
        if inherited_kbs:
            with suppress(OSError, ValueError):
                self.session_knowledge = snapshot_session_knowledge(
                    self.session_directory,
                    inherited_kbs,
                    additive=True,
                )
                self.session_knowledge_root = session_knowledge_snapshots_root(
                    self.session_directory
                )
                self._sync_scheduler_available_knowledge()
                self.on_session_knowledge_refreshed()

    def has_progress_charts(self) -> bool:
        """Return whether this workflow produces or proxies numeric benchmark progress charts."""
        return self.supports_progress_charts

    def save_checkpoint(self) -> None:
        """Persist workflow-specific checkpoint state to disk (overridden by stateful subclasses)."""

    @property
    def workers_paused_awaiting_resume(self) -> bool:
        """Return `True` when non-Coordinator workers are paused while Coordinator stays live."""
        return False

    def paused_checkpoint_members(self) -> set[tuple[str, str]]:
        """Return `(workgroup_name, agent_name)` pairs active at pause when not `COMPLETED`."""
        return set()

    def saved_live_member_states(self) -> dict[tuple[str, str], str]:
        """Return `(workgroup_name, agent_name) -> state` for active checkpointed members on resume."""
        return {}

    def uninstantiated_member_state_entries(
        self,
        *,
        paused_all: bool = False,
    ) -> Sequence[dict[str, object]]:
        """Return `agent_states.json` member entries for active checkpointed members not yet instantiated."""
        _ = paused_all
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
        for entry in self.uninstantiated_member_state_entries():
            wg = str(entry.get("workgroup") or "").strip()
            if wg and wg not in names:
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

    def _attached_parent(self) -> BaseWorkflow | None:
        """Return the enclosing parent workflow when this workflow runs as an attached sidecar."""
        return None

    def _task_store(self) -> Task | None:
        """Return the workflow's `Task` store when owned by this workflow subclass, else `None`."""
        return None

    def _exploration_pool(self) -> ExplorationPool | None:
        """Return the workflow's `ExplorationPool` when owned by this workflow subclass, else `None`."""
        return None

    def effective_team_roles(
        self,
        roles: Mapping[str, Sequence[AgentAllocation]],
    ) -> dict[str, list[AgentAllocation]]:
        """Normalize declared role allocations into effective `AgentScheduler` role tables."""
        return {name: list(allocs) for name, allocs in roles.items()}

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Return deduplicated host directories all roles in this workflow may access outside `Path.cwd()`."""
        # Break import cycle with session_snapshot -> base_workflow.
        from forersi.workflow_runtimes.monitoring.session_snapshot import (
            collect_target_accessible_directories,
        )

        pool = self._exploration_pool()
        candidates: list[Path] = [
            *collect_target_accessible_directories(
                self.session_directory,
                pool=pool,
                exclude_private_eval=True,
            ),
            self.cache_directory.expanduser().resolve(),
        ]
        for reference in self.reference_sessions:
            candidates.extend(
                collect_target_accessible_directories(
                    reference.directory,
                    exclude_private_eval=True,
                )
            )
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
            try:
                from forersi.workflow_runtimes.loader import (
                    companion_sidecar_workflow_name,
                    load_workflow_class,
                )

                sidecar_cls = load_workflow_class(companion_sidecar_workflow_name(comp_name))
                comp_role_cls = sidecar_cls.agent_roles.get(comp_name)
                if comp_role_cls is not None:
                    kinds[comp_name] = comp_role_cls.activity_kind
            except Exception as exc:
                logger.warning(
                    "Failed to resolve companion role activity kind for {}: {}",
                    comp_name,
                    exc,
                )
        return kinds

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
        return render_prompt_from_dirs(
            template,
            self.prompts_dirs,
            dict(context) if context is not None else {},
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
        import sqlite3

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

    def saved_standby_role_configs(self) -> dict[str, AgentConfig]:
        """Resolve one default `AgentConfig` per team role from the saved `TaskRevision` for standby viewing."""
        configs: dict[str, AgentConfig] = {}
        task_store = self._task_store()
        existing_revision = task_store.current_task if task_store is not None else None
        if existing_revision is None:
            return configs
        default_harness = self.config.harness_or_default
        saved_team = existing_revision.task_submission.agent_team
        role_map = self.effective_team_roles(saved_team.roles)
        for role_name, allocations in role_map.items():
            if not allocations:
                continue
            chosen = next((a for a in allocations if a.quota != 0), allocations[0])
            configs[role_name] = AgentConfig(
                harness=chosen.harness or default_harness,
                model=chosen.model,
                effort=chosen.effort,
                max_subagents=chosen.max_subagents,
                auto_compact_tokens=saved_team.effective_auto_compact_tokens,
                specialty=chosen.specialty,
                skills=chosen.skills,
                knowledge=chosen.knowledge,
            )
        return configs

    def resolve_saved_member_agent_config(
        self,
        role_name: str,
        agent_name: str,
        *,
        preferred_harness: str | None = None,
    ) -> AgentConfig | None:
        """Resolve slice-accurate `AgentConfig` (with atomic `(harness, model, effort)`, `specialty`, `skills`, and `knowledge`) for a saved member."""
        task_store = self._task_store()
        existing_revision = task_store.current_task if task_store is not None else None
        if existing_revision is None:
            return None
        default_harness = self.config.harness_or_default
        canonical_default = canonical_harness_name(default_harness)
        target_canonical = (
            canonical_harness_name(preferred_harness)
            if preferred_harness and preferred_harness.strip()
            else None
        )
        saved_team = existing_revision.task_submission.agent_team
        role_map = self.effective_team_roles(saved_team.roles)
        raw_role_allocs = list(role_map.get(role_name, ()))
        allocations = [a for a in raw_role_allocs if a.quota != 0]
        if target_canonical is not None:
            matching_nonzero = [
                a
                for a in allocations
                if canonical_harness_name(a.harness or canonical_default) == target_canonical
            ]
            if matching_nonzero:
                allocations = matching_nonzero
            else:
                matching_any_role = [
                    a
                    for a in raw_role_allocs
                    if canonical_harness_name(a.harness or canonical_default) == target_canonical
                ]
                if matching_any_role:
                    allocations = matching_any_role
                else:
                    donor_match = next(
                        (
                            a
                            for donor_allocs in role_map.values()
                            for a in donor_allocs
                            if canonical_harness_name(a.harness or canonical_default)
                            == target_canonical
                        ),
                        None,
                    )
                    if donor_match is not None:
                        return AgentConfig(
                            harness=donor_match.harness or target_canonical,
                            model=donor_match.model,
                            effort=donor_match.effort,
                            max_subagents=donor_match.max_subagents,
                            auto_compact_tokens=saved_team.effective_auto_compact_tokens,
                        )
                    return None
        if not allocations:
            fallback_cfg = self.saved_standby_role_configs().get(role_name)
            if (
                fallback_cfg is not None
                and target_canonical is not None
                and canonical_harness_name(fallback_cfg.harness) != target_canonical
            ):
                return None
            return fallback_cfg
        from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation

        _, seat_num, _ = parse_member_seat_and_generation(agent_name)
        slot_number: int | None = seat_num if seat_num >= 1 else None
        chosen = allocations[0]
        if slot_number is not None and len(allocations) > 1:
            running = 0
            for alloc in allocations:
                if alloc.quota == "unlimited":
                    chosen = alloc
                    break
                running += int(alloc.quota)
                if slot_number <= running:
                    chosen = alloc
                    break
            else:
                chosen = allocations[-1]
        return AgentConfig(
            harness=chosen.harness or default_harness,
            model=chosen.model,
            effort=chosen.effort,
            max_subagents=chosen.max_subagents,
            auto_compact_tokens=saved_team.effective_auto_compact_tokens,
            specialty=chosen.specialty,
            skills=chosen.skills,
            knowledge=chosen.knowledge,
        )

    async def should_exit_unattached_standby(self, *, is_active: bool) -> bool:
        """Return `True` when an unactivated standby host loses all attached terminal clients."""
        if not self.standby or is_active:
            return False
        now = time.monotonic()
        check_interval = (
            2.0
            if (self.standby_saw_attached_client and self.standby_unattached_since is None)
            else 0.5
        )
        if now - self.standby_last_client_check < check_interval:
            return False
        self.standby_last_client_check = now
        from forersi.utils.terminal import terminal_attached_clients

        attached = await terminal_attached_clients(self.terminal_session_name)
        if attached is None:
            return self.standby_saw_terminal_server
        self.standby_saw_terminal_server = True
        if attached > 0:
            self.standby_saw_attached_client = True
            self.standby_unattached_since = None
            return False
        if self.standby_saw_attached_client:
            if self.standby_unattached_since is None:
                self.standby_unattached_since = now
                return False
            return now - self.standby_unattached_since >= 1.5
        return now - self.standby_started_at >= 15.0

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
        is_live_refresh: bool = False,
    ) -> None:
        """Render `<session>/report.md` (and optional `exploration_map.md`) via the default report publisher."""
        from forersi.reporting.task_report import write_task_report

        write_task_report(
            pool,
            goal,
            outcome=outcome,
            usage=usage,
            knowledge_store=knowledge_store,
            write_brief=write_brief,
            is_live_refresh=is_live_refresh,
        )

    @classmethod
    def render_session_exploration_map(
        cls,
        pool: ExplorationPool,
        goal: str,
        *,
        outcome: str | None = None,
        usage: SessionUsageSummary | None = None,
        knowledge_store: KnowledgeStore | None = None,
    ) -> None:
        """Render `<session>/explorations/exploration_map.md` via the default map publisher."""
        from forersi.reporting.exploration_map import write_exploration_map

        write_exploration_map(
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
        from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

        sub_root = session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        if not sub_root.is_dir():
            return
        resolved_self = (
            session_directory.resolve() if session_directory.exists() else session_directory
        )
        child_dirs: list[Path] = []
        with suppress(OSError):
            child_dirs = [
                entry
                for entry in sorted(sub_root.iterdir())
                if entry.is_dir() and not entry.is_symlink()
            ]
        for child_dir in child_dirs:
            if child_dir.resolve() == resolved_self:
                continue
            child_cls = WorkflowRunner.resolve_saved_workflow_class(child_dir)
            await child_cls.cleanup_stopped_session_resources(
                child_dir,
                reason=reason,
                retire=retire,
            )

    @classmethod
    async def finalize_paused_session_stop(cls, session_directory: Path, reason: str) -> None:
        """Finalize an already-paused session offline when the user terminates it from the UI."""
        from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

        stop_reason = reason.strip()
        await cls.cleanup_stopped_session_resources(
            session_directory,
            reason=f"Workflow finalized (operator): {stop_reason}",
            retire=False,
        )

        def _update_record_on_disk() -> None:
            record_path = (
                WorkflowRunner.runtime_directory(session_directory)
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            try:
                record = read_json_object(record_path)
                if record is not None:
                    record["state"] = WorkflowState.STOPPED.value
                    record["stop_reason"] = stop_reason
                    write_private_text(record_path, json.dumps(record, indent=2) + "\n")
            except OSError as error:
                logger.warning("Failed to finalize workflow record at {}: {}", record_path, error)

        await asyncio.to_thread(_update_record_on_disk)

    def collect_usage(
        self,
        *,
        active_seconds: float | None = None,
        items: Sequence[ExplorationItem] | None = None,
    ) -> SessionUsageSummary:
        """Collect deduplicated LLM token usage, USD cost, and runtime metrics for this session."""
        with self._usage_lock:
            by_node_snapshot = dict(self.by_node_usage) if self.node_usage_loaded else None
            watermarks_snapshot = (
                dict(self.member_usage_watermarks) if self.node_usage_loaded else None
            )
        summary = collect_session_usage(
            self.session_directory,
            role_names=self.agent_roles.keys(),
            active_seconds=active_seconds,
            items=items,
            by_node=by_node_snapshot,
            member_watermarks=watermarks_snapshot,
        )
        return self.commit_collected_usage_snapshot(
            summary,
            active_seconds=active_seconds,
            persist=False,
            notify=False,
        )

    def ensure_node_usage_loaded(self) -> None:
        """Seed in-memory per-node usage and member watermarks from saved `runtime/usage.json` once."""
        with self._usage_lock:
            if self.node_usage_loaded:
                return
            saved = read_saved_session_usage(self.session_directory)
            if saved is not None:
                self.by_node_usage = dict(saved.by_node)
                self.member_usage_watermarks = dict(saved.member_watermarks)
                self.cached_member_usages = {
                    (m.workgroup, m.agent, m.harness): m for m in saved.members
                }
                self.cached_usage_summary = saved
            if self.resume:
                # Snapshot any pre-existing member transcripts lacking or exceeding a saved watermark
                # before the first resumed turn executes, preventing pre-crash spend from bleeding onto new nodes.
                live_baseline = self.collect_usage()
                for member in live_baseline.members:
                    wm_key = f"{member.workgroup}/{member.agent}/{member.harness}"
                    existing_wm = self.member_usage_watermarks.get(wm_key)
                    if (
                        existing_wm is None
                        or member.usage.total_tokens > existing_wm.total_tokens
                        or member.usage.cost_usd > existing_wm.cost_usd
                    ):
                        self.member_usage_watermarks[wm_key] = (
                            member.usage
                            if existing_wm is None
                            else existing_wm.merge_max(member.usage)
                        )
            self.node_usage_loaded = True

    def snapshot_usage_collection_inputs(
        self,
    ) -> tuple[dict[str, TokenUsage], dict[str, TokenUsage], tuple[MemberUsage, ...]]:
        """Cancel pending coalesced usage writes and return locked snapshots for off-loop collection."""
        self._cancel_pending_usage_handle()
        self.ensure_node_usage_loaded()
        with self._usage_lock:
            self.pending_usage_summary = None
            return (
                dict(self.by_node_usage),
                dict(self.member_usage_watermarks),
                tuple(
                    member
                    for key, member in self.cached_member_usages.items()
                    if key[2].startswith("ephemeral:")
                ),
            )

    def commit_collected_usage_snapshot(
        self,
        usage_snapshot: SessionUsageSummary,
        *,
        active_seconds: float | None = None,
        persist: bool = True,
        notify: bool = True,
    ) -> SessionUsageSummary:
        """Monotonically merge an off-loop collected usage snapshot under `_usage_lock`, persist, and notify."""
        with self._usage_lock:
            merged_members = dict(self.cached_member_usages)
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

            prev_summary = self.cached_usage_summary
            live_active = float(active_seconds) if active_seconds is not None else 0.0
            snap_active = (
                float(usage_snapshot.active_seconds) if usage_snapshot.active_seconds else 0.0
            )
            prev_active = (
                float(prev_summary.active_seconds)
                if prev_summary is not None and prev_summary.active_seconds
                else 0.0
            )
            best_active = max(live_active, snap_active, prev_active)
            resolved_active: float | None = (
                best_active if best_active > 0.0 else usage_snapshot.active_seconds
            )
            resolved_exp_secs = (
                usage_snapshot.experiment_seconds
                if usage_snapshot.experiment_seconds is not None
                else (prev_summary.experiment_seconds if prev_summary is not None else None)
            )
            resolved_exp_unit_secs = (
                usage_snapshot.experiment_unit_seconds
                if usage_snapshot.experiment_unit_seconds is not None
                else (prev_summary.experiment_unit_seconds if prev_summary is not None else None)
            )
            merged_summary = build_session_usage_summary(
                tuple(self.cached_member_usages.values()),
                by_node=dict(self.by_node_usage),
                member_watermarks=dict(self.member_usage_watermarks),
                active_seconds=resolved_active,
                experiment_seconds=resolved_exp_secs,
                experiment_unit_seconds=resolved_exp_unit_secs,
            )
            self.cached_usage_summary = merged_summary
            if persist:
                self.pending_usage_summary = None
            elif self.pending_usage_summary is not None:
                self.pending_usage_summary = merged_summary
        if persist:
            self._cancel_pending_usage_handle()
            if not self.storage_abandoned and not merged_summary.is_empty:
                try:
                    save_session_usage(self.session_directory, merged_summary)
                    with self._usage_lock:
                        self.last_usage_written_at = time.monotonic()
                except OSError as error:
                    logger.warning(
                        "Could not persist session usage summary for {}: {}",
                        self.session_directory,
                        error,
                    )
        if notify:
            self.notify_usage_listeners(merged_summary)
        return merged_summary

    def active_work_pool(self) -> ExplorationPool | None:
        """Return the owning `ExplorationPool` for per-node active work tracking, if any."""
        if self.storage_abandoned:
            return None
        attached_parent = self._attached_parent()
        if attached_parent is not None and attached_parent is not self:
            return None if attached_parent.storage_abandoned else attached_parent.active_work_pool()
        if not self.owns_exploration_pool:
            return None
        return self._exploration_pool()

    def sample_active_work_clock(self) -> float:
        """Return pause-excluded active session seconds, delegating attached sidecars to their parent."""
        attached_parent = self._attached_parent()
        if attached_parent is not None and attached_parent is not self:
            return attached_parent.sample_active_work_clock()
        task_store = self._task_store()
        if task_store is not None:
            return max(0.0, float(task_store.elapsed_seconds))
        pool = self.active_work_pool()
        if pool is not None and (elapsed := pool.sample_elapsed_seconds()) is not None:
            return elapsed
        return max(0.0, time.monotonic() - self.workflow_started_monotonic)

    def is_active_work_clock_running(self) -> bool:
        """Return `True` once the active session clock has started ticking (after initial `submit_task`)."""
        attached_parent = self._attached_parent()
        if attached_parent is not None and attached_parent is not self:
            return attached_parent.is_active_work_clock_running()
        task_store = self._task_store()
        if task_store is not None:
            return task_store.active_since is not None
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

    def activity_log_runtime_directory(self) -> Path | None:
        """Return the runtime directory owning `activity.jsonl` (delegating attached sidecars to parent)."""
        attached_parent = self._attached_parent()
        if attached_parent is not None and attached_parent is not self:
            if attached_parent.storage_abandoned:
                return None
            return attached_parent.activity_log_runtime_directory()
        if self.storage_abandoned:
            return None
        return self.runtime_directory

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
        target_runtime = self.activity_log_runtime_directory()
        clean_pre_clock = (
            max(0.0, float(pre_clock_seconds)) if math.isfinite(float(pre_clock_seconds)) else 0.0
        )
        if target_runtime is None or (ended_clock <= started_clock and clean_pre_clock <= 0.0):
            return
        append_activity_record(
            target_runtime,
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

    def record_member_turn_usage(
        self,
        agent: BaseAgent,
        *,
        node_ids: Sequence[str] = (),
    ) -> None:
        """Attribute a member's newly consumed tokens/cost since its last turn watermark to `node_ids`.

        Called from `BaseAgent` at the end of every settled or interrupted workflow turn. Reads
        only the finishing member's transcript(s) in O(1) (`collect_single_member_usage`) and
        coalesces burst `runtime/usage.json` writes so large agent fleets avoid O(N^2) disk scans.
        """
        with suppress(OSError, ValueError):
            self.ensure_node_usage_loaded()
            with self._usage_lock:
                needs_initial_collect = (
                    self.cached_usage_summary is None and not self.cached_member_usages
                )
            if needs_initial_collect:
                self.collect_usage()
            short_harness = normalize_short_harness(agent.agent_runtime.harness_name)
            workgroup_name = agent.workgroup.workgroup_name
            agent_name = agent.agent_name
            member_key = (workgroup_name, agent_name, short_harness)

            live_member = collect_single_member_usage(
                self.session_directory,
                workgroup=workgroup_name,
                agent=agent_name,
                harness=short_harness,
                role_names=self.agent_roles.keys(),
            )
            with self._usage_lock:
                prior_member = self.cached_member_usages.get(member_key)
                matched = (
                    live_member
                    if live_member is not None
                    and (
                        prior_member is None
                        or live_member.usage.total_tokens >= prior_member.usage.total_tokens
                    )
                    else prior_member
                )
                if matched is None:
                    cached_summary = self.cached_usage_summary
                else:
                    self.cached_member_usages[member_key] = matched
                    cached_summary = None
            if matched is None:
                if cached_summary is not None:
                    self.notify_usage_listeners(cached_summary)
                return

            self.seed_runtime_model_from_usage(agent, matched.active_prompt_trace)
            trace = matched.active_prompt_trace
            observe_prompt = getattr(agent, "observe_turn_prompt_tokens", None)
            if callable(observe_prompt):
                if trace is not None and (
                    trace.latest_prompt_tokens > 0
                    or trace.compaction_events > 0
                    or trace.call_count > 0
                ):
                    observe_prompt(
                        trace.latest_prompt_tokens,
                        compaction_events=trace.compaction_events,
                        call_count=trace.call_count,
                        conversation_key=trace.conversation_key,
                    )
                elif trace is None:
                    latest_prompt = latest_member_prompt_tokens(
                        self.session_directory,
                        workgroup_name,
                        agent_name,
                        short_harness,
                    )
                    if latest_prompt > 0:
                        observe_prompt(latest_prompt)
            wm_key = f"{matched.workgroup}/{matched.agent}/{matched.harness}"
            with self._usage_lock:
                previous = self.member_usage_watermarks.get(wm_key, TokenUsage())
                delta = matched.usage.subtract(previous)
                if delta.total_tokens <= 0 and delta.cost_usd <= 0.0:
                    if wm_key not in self.member_usage_watermarks:
                        self.member_usage_watermarks[wm_key] = matched.usage
                    updated_idle = self.build_cached_usage_summary()
                    self.cached_usage_summary = updated_idle
                    should_persist = False
                    updated = updated_idle
                else:
                    self.member_usage_watermarks[wm_key] = matched.usage
                    clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
                    if clean_ids:
                        for node_id, share in zip(
                            clean_ids, delta.split(len(clean_ids)), strict=True
                        ):
                            self.by_node_usage[node_id] = self.by_node_usage.get(
                                node_id, TokenUsage()
                            ).add(share)
                    updated = self.build_cached_usage_summary()
                    self.cached_usage_summary = updated
                    should_persist = not updated.is_empty
            if should_persist:
                self.persist_usage_coalesced(updated)
            self.notify_usage_listeners(updated)

    def resolved_live_active_seconds(self) -> float | None:
        """Return active `Task` elapsed seconds when positive, else cached `active_seconds`."""
        task_store = self._task_store()
        live_active = int(task_store.elapsed_seconds) if task_store is not None else 0
        if live_active > 0:
            return live_active
        return (
            self.cached_usage_summary.active_seconds
            if self.cached_usage_summary is not None
            else None
        )

    def build_cached_usage_summary(self) -> SessionUsageSummary:
        """Assemble a `SessionUsageSummary` from in-memory cached members, nodes, and watermarks."""
        with self._usage_lock:
            members_snapshot = tuple(self.cached_member_usages.values())
            by_node_snapshot = dict(self.by_node_usage)
            watermarks_snapshot = dict(self.member_usage_watermarks)
            cached = self.cached_usage_summary
        return build_session_usage_summary(
            members_snapshot,
            by_node=by_node_snapshot,
            member_watermarks=watermarks_snapshot,
            active_seconds=self.resolved_live_active_seconds(),
            experiment_seconds=cached.experiment_seconds if cached is not None else 0,
            experiment_unit_seconds=cached.experiment_unit_seconds if cached is not None else 0,
        )

    @staticmethod
    def seed_runtime_model_from_usage(agent: BaseAgent, trace: PromptTokenTrace | None) -> None:
        """Seed `live_model_selection` from the root transcript model while preserving `--effort`."""
        runtime = agent.agent_runtime
        if (
            trace is None
            or not trace.root_model
            or not isinstance(runtime, AgentRuntime)
            or runtime.live_model_selection is not None
        ):
            return
        runtime.record_model_selection(trace.root_model, runtime.agent_config.effort)

    @staticmethod
    def _configured_model_verified_in_history(
        configured_model: str | None,
        recorded_models: Sequence[str],
    ) -> bool:
        """Return whether `configured_model` already completed historical calls in `recorded_models`."""
        if not recorded_models:
            return False
        if not configured_model or not configured_model.strip():
            return True
        from forersi.agent_runtimes.account_profiles import models_match_quota_key
        from forersi.agent_runtimes.usage.pricing import pricing_slug_candidates

        configured_slugs = set(pricing_slug_candidates(configured_model))
        for recorded in recorded_models:
            if not recorded:
                continue
            if models_match_quota_key(configured_model, recorded):
                return True
            if configured_slugs and not configured_slugs.isdisjoint(
                pricing_slug_candidates(recorded)
            ):
                return True
        return False

    def hydrate_member_prompt_trace(self, agent: BaseAgent) -> None:
        """Seed `agent`'s active conversation prompt metrics and model verification from disk on resume."""
        if self.storage_abandoned:
            return
        with suppress(OSError, ValueError):
            matched = collect_single_member_usage(
                self.session_directory,
                workgroup=agent.workgroup.workgroup_name,
                agent=agent.agent_name,
                harness=normalize_short_harness(agent.agent_runtime.harness_name),
                role_names=self.agent_roles.keys(),
            )
            trace = matched.active_prompt_trace if matched is not None else None
            self.seed_runtime_model_from_usage(agent, trace)
            if (
                matched is not None
                and matched.usage.total_tokens > 0
                and self._configured_model_verified_in_history(
                    agent.agent_runtime.agent_config.model,
                    matched.models,
                )
            ):
                agent.model_verified = True
            if trace is not None and (
                trace.latest_prompt_tokens > 0
                or trace.compaction_events > 0
                or trace.call_count > 0
            ):
                agent.seed_active_prompt_trace(
                    latest_prompt_tokens=trace.latest_prompt_tokens,
                    peak_prompt_tokens=trace.peak_prompt_tokens,
                    compaction_events=trace.compaction_events,
                    call_count=trace.call_count,
                    conversation_key=trace.conversation_key,
                )
            agent.hydrate_operator_intent_delivery_if_needed()

    def record_ephemeral_member_usage(
        self,
        agent: BaseAgent,
        *,
        harness: str,
        model_label: str,
        call_usage: TokenUsage,
        node_ids: Sequence[str] = (),
    ) -> None:
        """Fold one headless `delegate_subagent` call into cached and persisted session usage."""
        if self.storage_abandoned:
            return
        with suppress(OSError, ValueError):
            self.ensure_node_usage_loaded()
            with self._usage_lock:
                needs_initial_collect = (
                    self.cached_usage_summary is None and not self.cached_member_usages
                )
            if needs_initial_collect:
                self.collect_usage()
            with self._usage_lock:
                clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
                if clean_ids:
                    for node_id, share in zip(
                        clean_ids, call_usage.split(len(clean_ids)), strict=True
                    ):
                        self.by_node_usage[node_id] = self.by_node_usage.get(
                            node_id, TokenUsage()
                        ).add(share)

                eph_harness = f"ephemeral:{harness}"
                workgroup_name = agent.workgroup.workgroup_name
                agent_name = agent.agent_name
                member_key = (workgroup_name, agent_name, eph_harness)
                prior = self.cached_member_usages.get(member_key)
                if prior is None:
                    self.cached_member_usages[member_key] = MemberUsage(
                        workgroup=workgroup_name,
                        agent=agent_name,
                        role=agent.role_name,
                        harness=eph_harness,
                        models=(model_label,),
                        usage=call_usage,
                        by_model={model_label: call_usage},
                    )
                else:
                    merged_by_model = dict(prior.by_model)
                    merged_by_model[model_label] = merged_by_model.get(
                        model_label, TokenUsage()
                    ).add(call_usage)
                    merged_models = (
                        prior.models
                        if model_label in prior.models
                        else (*prior.models, model_label)
                    )
                    self.cached_member_usages[member_key] = replace(
                        prior,
                        role=agent.role_name,
                        models=merged_models,
                        usage=prior.usage.add(call_usage),
                        by_model=merged_by_model,
                    )

                updated = self.build_cached_usage_summary()
                self.cached_usage_summary = updated
                self.pending_usage_summary = None
            self._cancel_pending_usage_handle()
            if not updated.is_empty:
                save_session_usage(self.session_directory, updated)
                self.last_usage_written_at = time.monotonic()
            self.notify_usage_listeners(updated)

    def list_team_members(
        self,
        *,
        caller: BaseAgent | None = None,
        role: str | None = None,
        workgroup: str | None = None,
        node_id: str | None = None,
        include_retired: bool = False,
    ) -> list[dict[str, object]]:
        """Return live team member identities, active steps/nodes, harnesses, and native session IDs."""
        return list_workflow_team_members(
            self,
            caller=caller,
            role=role,
            workgroup=workgroup,
            node_id=node_id,
            include_retired=include_retired,
        )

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
        from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
        from forersi.workflow_runtimes.handoffs.turn_errors import TURN_RUNTIME_EXCEPTIONS
        from forersi.workflow_runtimes.state_graph import format_direct_speaker_note

        sender_label = BaseAgent.sender_label(sender)
        if steer and agent.state == AgentState.RUNNING:
            steered_msg = format_direct_speaker_note(sender_label, message, multi_speaker=False)
            try:
                async with asyncio.timeout(5.0):
                    if await agent.send_message(steered_msg, mode="steer", sender=sender):
                        return True
            except (TimeoutError, *TURN_RUNTIME_EXCEPTIONS) as error:
                logger.warning(
                    "Could not steer {} immediately; queued notice for next turn: {}",
                    agent.get_full_name(),
                    error,
                )
        can_queue = (
            agent.state != AgentState.FAILED
            and not agent.agent_runtime.closed
            and (agent.state != AgentState.RETIRED or agent in self.agent_scheduler.dormant_agents)
        )
        if can_queue:
            agent.add_to_inbox(
                message,
                sender=sender,
                coalesce_key=coalesce_key,
                recipient=recipient,
            )
            self.save_checkpoint()
            return True
        return False

    async def send_team_message(
        self,
        *,
        sender: BaseAgent,
        scope: SharedVisibilityScope = "member",
        message: str,
        target: str | None = None,
        urgent: bool = False,
    ) -> dict[str, object]:
        """Persist a scoped message and deliver point-to-point `scope="member"` notices.

        Visibility and delivery contract:
            - Worker execution roles (`Explorer`, `Experimenter`, `Maintainer`, `Knowledge`, and any
              non-orchestration/non-oversight role) are restricted strictly to 1-to-1
              `scope="member"` when a specific teammate's immediate action is required; calls with
              `scope="global"` or `"workgroup"` are declined without writing broadcast files so
              shared findings stay in `record.md`, `target_profile.md`, and `runtime/eval/workers/`.
            - `scope="member"` writes `runtime/messages/direct/<wg>--<agent>.md` and delivers into
              the single addressed teammate's inbox (`<workgroup>/<agent>` or unambiguous `<agent>`).
            - `scope="global"` / `"workgroup"` (orchestration and oversight roles only) write
              statically to `runtime/messages/` without fanning out into worker inboxes.
        """
        if scope not in ("global", "workgroup", "member"):
            raise ValueError("scope must be one of: 'global', 'workgroup', 'member'.")
        clean_msg = normalize_team_message_newlines(message).strip()
        if not clean_msg:
            raise ValueError("message must be non-empty.")
        if len(clean_msg) > 4000:
            raise ValueError(
                "message exceeds 4000 characters; write detailed artifacts on disk "
                "(e.g. `record.md`, `target_profile.md`, or `runtime/eval/workers/`) "
                "and reference the file path in your message."
            )

        sender_id = sender.get_full_name()
        delivered_to: list[str] = []
        team_workflows = self.iter_team_workflows()
        root_wf = team_workflows[0]

        def is_entry_or_coordinator(candidate: BaseAgent) -> bool:
            return (
                candidate.agent_runtime.operator_chat_owned or candidate.role_name == "Coordinator"
            )

        def has_resident_coordinator(owner_wf: BaseWorkflow) -> bool:
            enabled_fn = getattr(owner_wf, "is_resident_coordinator_enabled", None)
            return bool(
                callable(enabled_fn)
                and enabled_fn()
                and callable(getattr(owner_wf, "emit_coordinator_event", None))
            )

        def emit_resident_coordinator_escalation(
            owner_wf: BaseWorkflow,
            *,
            coalesce_key: str,
        ) -> None:
            emit_fn = getattr(owner_wf, "emit_coordinator_event", None)
            if callable(emit_fn):
                emit_fn(
                    kind="escalation_request",
                    source=sender_id,
                    coalesce_key=coalesce_key,
                    summary=clean_msg,
                )

        def coordinator_message_coalesce_key() -> str:
            digest = hashlib.sha256(" ".join(clean_msg.split()).encode("utf-8")).hexdigest()[:12]
            return f"team_message:{sender_id}:{digest}"

        def is_orchestration_or_oversight(candidate: BaseAgent) -> bool:
            return is_entry_or_coordinator(candidate) or candidate.activity_kind in (
                "coordinating",
                "supervising",
                "oversight",
            )

        if scope != "member" and not is_orchestration_or_oversight(sender):
            return {
                "delivered": False,
                "scope": scope,
                "delivered_to": [],
                "guidance": (
                    "Execution roles only use 1-to-1 `scope='member'` with a specific "
                    "`target='<workgroup>/<member>'` when that single teammate must take concrete "
                    "action. Record shared findings, falsifications, and evaluation scripts on disk "
                    "in `record.md`, `target_profile.md`, or `runtime/eval/workers/`."
                ),
            }

        def iter_searchable_groups() -> list[tuple[BaseWorkflow, Workgroup]]:
            pairs: list[tuple[BaseWorkflow, Workgroup]] = []
            for owner_wf in team_workflows:
                seen_wgs: set[str] = set()
                for candidate_group in tuple(owner_wf.workgroups.values()):
                    wg_name = candidate_group.workgroup_name
                    seen_wgs.add(wg_name)
                    if owner_wf is not root_wf and wg_name == owner_wf.config.GLOBAL_WORKGROUP_NAME:
                        continue
                    pairs.append((owner_wf, candidate_group))
                for cand_wg in owner_wf.logical_workgroup_names():
                    if (
                        not cand_wg
                        or cand_wg in seen_wgs
                        or cand_wg == "checkers"
                        or (
                            owner_wf is not root_wf
                            and cand_wg == owner_wf.config.GLOBAL_WORKGROUP_NAME
                        )
                    ):
                        continue
                    if owner_wf.saved_workgroup_member_names(cand_wg):
                        seen_wgs.add(cand_wg)
                        pairs.append((owner_wf, owner_wf.workgroups.ensure(cand_wg)))
            return pairs

        if scope == "global":
            if target is not None and target.strip() and target.strip().lower() != "global":
                raise ValueError("Omit `target` (or pass 'global') when scope='global'.")
            resolved_audience = "global"
            channel_path = await asyncio.to_thread(
                root_wf.shared_docs.append_message,
                sender=sender_id,
                scope="global",
                audience="global",
                message=clean_msg,
            )
            return {
                "scope": scope,
                "audience": resolved_audience,
                "delivered_to": delivered_to,
                "channel_path": str(channel_path),
            }

        if scope == "workgroup":
            raw_workgroup = (
                target.strip() if target and target.strip() else sender.workgroup.workgroup_name
            )
            searchable_groups = iter_searchable_groups()
            matched_pair: tuple[BaseWorkflow, Workgroup] | None = next(
                (
                    (owner_wf, candidate_group)
                    for owner_wf, candidate_group in searchable_groups
                    if candidate_group.workgroup_name == raw_workgroup
                ),
                None,
            )
            if matched_pair is None:
                lowered = raw_workgroup.lower()
                lowered_stem = lowered.rstrip("s")
                matched_workgroups = [
                    (owner_wf, candidate_group)
                    for owner_wf, candidate_group in searchable_groups
                    if candidate_group.workgroup_name.lower() == lowered
                    or (
                        bool(lowered_stem)
                        and candidate_group.workgroup_name.lower().rstrip("s") == lowered_stem
                    )
                    or any(
                        a.role_name.lower() == lowered
                        for a in tuple(candidate_group.agents.values())
                    )
                ]
                if len(matched_workgroups) == 1:
                    matched_pair = matched_workgroups[0]
            if matched_pair is None:
                known = sorted(
                    {
                        candidate_group.workgroup_name
                        for owner_wf, candidate_group in searchable_groups
                        if candidate_group.workgroup_name
                        not in (owner_wf.config.GLOBAL_WORKGROUP_NAME, "checkers")
                    }
                )
                raise ValueError(
                    f"Unknown workgroup {raw_workgroup!r} (available workgroups: {known or list(self.workgroups)})."
                )
            matched_wf, matched_group = matched_pair
            if matched_group.workgroup_name == "checkers" or any(
                a.role_name == "Checker" for a in tuple(matched_group.agents.values())
            ):
                raise ValueError("Independent Checker workgroups do not accept team messages.")
            if (
                matched_group.workgroup_name == matched_wf.config.GLOBAL_WORKGROUP_NAME
                and all(is_entry_or_coordinator(a) for a in tuple(matched_group.agents.values()))
                and not matched_wf.saved_workgroup_member_names(matched_group.workgroup_name)
            ):
                raise ValueError(
                    "Use scope='global' to log a session-wide note rather than targeting the Coordinator workgroup."
                )
            resolved_audience = matched_group.workgroup_name
            channel_path = await asyncio.to_thread(
                root_wf.shared_docs.append_message,
                sender=sender_id,
                scope="workgroup",
                audience=resolved_audience,
                message=clean_msg,
            )
            return {
                "scope": scope,
                "audience": resolved_audience,
                "delivered_to": delivered_to,
                "channel_path": str(channel_path),
            }

        raw_member = target.strip() if target and target.strip() else ""
        if not raw_member:
            raise ValueError(
                "Pass `target='<workgroup>/<agent>'` (or unambiguous `'<agent>'`) when scope='member'."
            )
        searchable_groups = iter_searchable_groups()
        target_pair: tuple[BaseWorkflow, BaseAgent] | None = None
        saved_target: tuple[BaseWorkflow, Workgroup, str] | None = None
        if "/" in raw_member:
            workgroup_part, agent_part = raw_member.split("/", 1)
            wg_clean, ag_clean = workgroup_part.strip(), agent_part.strip()
            for owner_wf, matched_group in searchable_groups:
                if matched_group.workgroup_name != wg_clean:
                    continue
                found_agent = matched_group.agents.get(ag_clean)
                if found_agent is not None:
                    target_pair = (owner_wf, found_agent)
                    break
                if ag_clean in owner_wf.saved_workgroup_member_names(matched_group.workgroup_name):
                    saved_target = (owner_wf, matched_group, ag_clean)
                    break
        else:
            matches = [
                (owner_wf, member)
                for owner_wf, candidate_group in searchable_groups
                for member in tuple(candidate_group.agents.values())
                if member.agent_name == raw_member
            ]
            if len(matches) > 1:
                options = [m.get_full_name() for _, m in matches]
                raise ValueError(
                    f"Ambiguous member name {raw_member!r}; qualify as `<workgroup>/<agent>` ({options})."
                )
            if len(matches) == 1:
                target_pair = matches[0]
            else:
                saved_matches = [
                    (owner_wf, candidate_group, raw_member)
                    for owner_wf, candidate_group in searchable_groups
                    if raw_member
                    in owner_wf.saved_workgroup_member_names(candidate_group.workgroup_name)
                ]
                if len(saved_matches) == 1:
                    saved_target = saved_matches[0]

        if target_pair is None and saved_target is None:
            live_roster: dict[str, tuple[BaseWorkflow, BaseAgent]] = {}
            saved_roster: dict[str, tuple[BaseWorkflow, Workgroup, str]] = {}
            for owner_wf, candidate_group in searchable_groups:
                for member in tuple(candidate_group.agents.values()):
                    live_roster[member.get_full_name()] = (owner_wf, member)
                for saved_name in owner_wf.saved_workgroup_member_names(
                    candidate_group.workgroup_name
                ):
                    full_saved = f"{candidate_group.workgroup_name}/{saved_name}"
                    if full_saved not in live_roster:
                        saved_roster[full_saved] = (owner_wf, candidate_group, saved_name)
            resolved_seat = resolve_canonical_member_target(
                raw_member,
                (*live_roster, *saved_roster),
            )
            if resolved_seat is not None:
                if resolved_seat in live_roster:
                    target_pair = live_roster[resolved_seat]
                elif resolved_seat in saved_roster:
                    saved_target = saved_roster[resolved_seat]

        if target_pair is not None:
            target_wf, target_agent = target_pair
            if target_agent is sender:
                raise ValueError("Cannot send a direct message to yourself.")
            if target_agent.role_name == "Checker":
                raise ValueError("Independent Checker agents do not accept team messages.")
            target_is_resident_coordinator = (
                target_agent.role_name == "Coordinator" and has_resident_coordinator(target_wf)
            )
            if is_entry_or_coordinator(target_agent) and not target_is_resident_coordinator:
                raise ValueError("The user-facing entry pane does not accept peer team messages.")
            effective_urgent = bool(urgent) and is_orchestration_or_oversight(sender)
            resolved_audience = target_agent.get_full_name()
            logical_audience = target_agent.logical_seat_full_name
            channel_path = await asyncio.to_thread(
                root_wf.shared_docs.append_message,
                sender=sender_id,
                scope="member",
                audience=logical_audience,
                message=clean_msg,
            )
            coord_coalesce_key = (
                coordinator_message_coalesce_key() if target_is_resident_coordinator else None
            )
            if target_is_resident_coordinator:
                steered = (
                    effective_urgent
                    and target_agent.state == AgentState.RUNNING
                    and await target_agent.preempt_and_steer(
                        clean_msg,
                        sender=sender,
                        queue_if_idle=False,
                    )
                )
                if not steered:
                    emit_resident_coordinator_escalation(
                        target_wf,
                        coalesce_key=coord_coalesce_key or f"team_message:{sender_id}",
                    )
                delivered_to.append(resolved_audience)
                target_wf.notify_team_message_received(
                    direct=True,
                    urgent=effective_urgent,
                    target=resolved_audience,
                )
            elif await target_wf.deliver_agent_notice(
                target_agent,
                clean_msg,
                sender=sender,
                steer=effective_urgent,
                coalesce_key=None,
                recipient=resolved_audience,
            ):
                delivered_to.append(resolved_audience)
                target_wf.notify_team_message_received(
                    direct=True,
                    urgent=effective_urgent,
                    target=resolved_audience,
                )
            return {
                "scope": scope,
                "audience": resolved_audience,
                "delivered_to": delivered_to,
                "channel_path": str(channel_path),
            }

        if saved_target is not None:
            saved_wf, saved_workgroup, saved_name = saved_target
            if saved_workgroup.workgroup_name == "checkers":
                raise ValueError("Independent Checker agents do not accept team messages.")
            is_saved_coordinator = (
                saved_workgroup.workgroup_name == saved_wf.config.GLOBAL_WORKGROUP_NAME
                and (
                    saved_name.lower() == "coordinator"
                    or saved_workgroup.saved_agent_names.get("Coordinator") == saved_name
                )
            )
            if is_saved_coordinator and not has_resident_coordinator(saved_wf):
                raise ValueError("The user-facing entry pane does not accept peer team messages.")
            resolved_audience = f"{saved_workgroup.workgroup_name}/{saved_name}"
            if resolved_audience == sender_id:
                raise ValueError("Cannot send a direct message to yourself.")
            effective_urgent_saved = bool(urgent) and is_orchestration_or_oversight(sender)
            from forersi.agent_runtimes.usage.transcript_heritage import (
                resolve_logical_seat_identity,
            )

            _, logical_saved_audience, _ = resolve_logical_seat_identity(
                saved_workgroup.workgroup_name,
                saved_name,
            )
            channel_path = await asyncio.to_thread(
                root_wf.shared_docs.append_message,
                sender=sender_id,
                scope="member",
                audience=logical_saved_audience,
                message=clean_msg,
            )
            saved_coord_key = coordinator_message_coalesce_key() if is_saved_coordinator else None
            if is_saved_coordinator:
                emit_resident_coordinator_escalation(
                    saved_wf,
                    coalesce_key=saved_coord_key or f"team_message:{sender_id}",
                )
            else:
                saved_notice: InboxMessage = {
                    "sender": sender_id,
                    "message": clean_msg,
                    "recipient": resolved_audience,
                }
                saved_workgroup.stash_saved_inbox(saved_name, [saved_notice])
                await asyncio.to_thread(saved_wf.save_checkpoint)
            delivered_to.append(resolved_audience)
            saved_wf.notify_team_message_received(
                direct=True,
                urgent=effective_urgent_saved,
                target=resolved_audience,
            )
            return {
                "scope": scope,
                "audience": resolved_audience,
                "delivered_to": delivered_to,
                "channel_path": str(channel_path),
            }

        # Buffer direct messages addressed to `knowledge/knowledge-1` even before `#0` settles and
        # `sidecar-knowledge-live` finishes mounting into `active_subworkflows`.
        norm_member = raw_member.strip().lower()
        if norm_member in ("knowledge/knowledge-1", "knowledge-1", "knowledge"):
            kb_sidecar = getattr(root_wf, "knowledge_live_sidecar", None)
            enqueue_fn = getattr(kb_sidecar, "enqueue_watchdog_note", None)
            is_enabled_fn = getattr(kb_sidecar, "is_enabled", None)
            kb_enabled = (
                bool(is_enabled_fn())
                if callable(is_enabled_fn)
                else not getattr(kb_sidecar, "closing", False)
            )
            if callable(enqueue_fn) and kb_enabled:
                resolved_audience = "knowledge/knowledge-1"
                effective_urgent_kb = bool(urgent) and is_orchestration_or_oversight(sender)
                channel_path = await asyncio.to_thread(
                    root_wf.shared_docs.append_message,
                    sender=sender_id,
                    scope="member",
                    audience=resolved_audience,
                    message=clean_msg,
                )
                enqueued = enqueue_fn(clean_msg, urgent=effective_urgent_kb, sender=sender_id)
                if inspect.isawaitable(enqueued):
                    await enqueued
                delivered_to.append(resolved_audience)
                return {
                    "scope": scope,
                    "audience": resolved_audience,
                    "delivered_to": delivered_to,
                    "channel_path": str(channel_path),
                }

        known_members = [
            m["member"]
            for m in self.list_team_members(caller=sender, include_retired=True)
            if not m.get("is_self")
            and m.get("role") != "Checker"
            and (m.get("role") != "Coordinator" or has_resident_coordinator(root_wf))
        ]
        raise ValueError(f"Unknown team member {raw_member!r} (eligible members: {known_members}).")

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
        """Persist `<session>/runtime/agent_states.json` for real-time `Agent team` visualization."""
        publish_workflow_agent_states(
            self,
            paused_all=paused_all,
            completed_all=completed_all,
        )

    def mark_session_stopping_mode(self, mode: Literal["pause", "finish"]) -> None:
        """Mark an active `RUNNING` `runtime/workflow.json` as shutting down (`pause` or `finish`).

        Bridges the cleanup/snapshot window between `publish_agent_states(paused_all=True)` and
        `WorkflowRunner.write_session_record(WorkflowState.STOPPED)` so UI sidebars show
        `Pausing…` / `Stopping…` instead of reverting to `Status: Running` + `[|| Pause]`.
        """
        if self.standby or self.storage_abandoned:
            return
        record_path = (
            self.session_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        try:
            record = read_json_object(record_path)
            if (
                record is not None
                and record.get("state") == WorkflowState.RUNNING.value
                and record.get("stopping_mode") != mode
            ):
                if mode == "pause" and record.get("stopping_mode") == "finish":
                    return
                record["stopping_mode"] = mode
                write_private_text(record_path, json.dumps(record, indent=2) + "\n")
        except OSError as error:
            logger.warning("Failed to update stopping mode at {}: {}", record_path, error)

    async def resolve_quota_exhaustion(
        self,
        agent: BaseAgent | None,
        error: AgentQuotaExhaustedError,
        *,
        required_roles: Sequence[type[BaseAgent]],
        required_family: str | None = None,
        sync_target_scheduler: AgentScheduler | None = None,
        on_pause: Callable[[], None] | None = None,
        before_replace: Callable[[], Awaitable[None] | None] | None = None,
    ) -> bool:
        """Single-owner quota-exhaustion decision: switch/replace onto healthy quota (`True`) or pause (`False`).

        Resolution flow:
            report_quota_exhausted(agent) (+ optional parent scheduler sync)
                +-- same `(harness, model)` still healthy in place (account failover succeeded)
                |     --> reload runtime credentials in place, keep original `agent_name`, return `True`
                +-- has_healthy_quota(required_roles, required_family=required_family)?
                    +-- False --> run `on_pause()`, keep `agent` & saved member name in place,
                    |             save checkpoint, publish states, return `False`
                    +-- True  --> run `before_replace()`, `discard_member(..., forget_saved_name=True)`,
                                  save checkpoint, publish states, return `True`
        """
        reported_agent = error.agent or agent
        if reported_agent is not None and not error.quota_reported:
            await self.agent_scheduler.report_quota_exhausted(reported_agent, reason=str(error))
            error.quota_reported = True
        if sync_target_scheduler is not None:
            await sync_target_scheduler.sync_exhaustion_from(self.agent_scheduler)
        if reported_agent is not None:
            rep_harness = canonical_harness_name(reported_agent.agent_runtime.harness_name)
            rep_model = reported_agent.agent_runtime.agent_config.model
            same_model_healthy = not self.agent_scheduler.is_pair_exhausted(rep_harness, rep_model)
            live_member_reusable = agent is None or (
                not agent.agent_runtime.closed
                and not self.agent_scheduler.is_agent_over_quota(agent)
            )
            if same_model_healthy and live_member_reusable:
                reloaded_in_place = True
                if agent is not None:
                    had_work = await asyncio.to_thread(agent.has_substantive_work_history)
                    rt = agent.agent_runtime
                    if not had_work:
                        try:
                            await rt.discard_unsettled_conversation(rebind_entry_pane=True)
                        except (OSError, RuntimeError, ValueError, CalledProcessError) as exc:
                            logger.debug(
                                "Failed to discard unsettled conversation during in-place credential failover for {}: {}",
                                agent.get_full_name(),
                                exc,
                            )
                        agent.clear_prompt_observation_state()
                    if had_work or rt.dormant or rt.has_pending_credential_reload():
                        rt.profile_reload_pending = True
                        try:
                            reloaded_in_place = bool(await rt.try_reload_mid_turn_credentials())
                        except (OSError, RuntimeError, ValueError, CalledProcessError) as exc:
                            logger.debug(
                                "Failed to reload mid-turn credentials for {}: {}",
                                agent.get_full_name(),
                                exc,
                            )
                            reloaded_in_place = False
                if reloaded_in_place:
                    if agent is not None:
                        agent.post_submission_quota_error = None
                        self.set_harness_auth_required(agent.agent_runtime.harness_name, False)
                        if agent.state == AgentState.QUOTA_EXHAUSTED:
                            await agent.set_state(agent.idle_state)
                    self.save_checkpoint()
                    self.publish_agent_states()
                    return True
        if not self.agent_scheduler.has_healthy_quota(
            required_roles,
            required_family=required_family,
        ):
            if on_pause is not None:
                on_pause()
            self.save_checkpoint()
            self.publish_agent_states()
            return False
        target_member = agent or reported_agent
        had_substantive_work = (
            await asyncio.to_thread(target_member.has_substantive_work_history)
            if target_member is not None
            else True
        )
        if target_member is not None and not had_substantive_work:
            await target_member.discard_unsettled_conversation(rebind_entry_pane=False)
        if before_replace is not None:
            maybe_coro = before_replace()
            if inspect.isawaitable(maybe_coro):
                await maybe_coro
        if agent is not None:
            await agent.workgroup.discard_member(
                agent,
                forget_saved_name=had_substantive_work,
                record_retired=had_substantive_work,
            )
        self.save_checkpoint()
        self.publish_agent_states()
        return True

    async def reconcile_live_quota_recovery(self) -> bool:
        """Restore recovered primary model quotas, reload switched entry credentials, and clear `QUOTA_EXHAUSTED` badges."""
        if self.standby or self.shutting_down:
            return False
        workgroups_snapshot = tuple(self.workgroups.values())
        live_agents = tuple(
            agent
            for group in workgroups_snapshot
            for agent in tuple(group.agents.values())
            if not agent.agent_runtime.closed
        )
        has_exhausted_member = any(
            agent.state == AgentState.QUOTA_EXHAUSTED for agent in live_agents
        )
        has_flagged_reload = any(
            agent.agent_runtime.profile_reload_pending for agent in live_agents
        )
        active_children = tuple(
            child
            for child in tuple(self.active_subworkflows.values())
            if not child.shutting_down and not child.storage_abandoned
        )
        has_subworkflow_in_mem_work = any(
            child.agent_scheduler.has_depleted_quota_shift
            or any(
                not a.agent_runtime.closed
                and (
                    a.state == AgentState.QUOTA_EXHAUSTED or a.agent_runtime.profile_reload_pending
                )
                for g in tuple(child.workgroups.values())
                for a in tuple(g.agents.values())
            )
            for child in active_children
        )
        needs_immediate_reconcile = (
            self.agent_scheduler.has_depleted_quota_shift
            or has_exhausted_member
            or has_flagged_reload
            or has_subworkflow_in_mem_work
        )
        now_mono = time.monotonic()
        min_gap = 2.0 if needs_immediate_reconcile else 5.0
        if (now_mono - self._last_quota_reconcile_mono) < min_gap:
            return False
        self._last_quota_reconcile_mono = now_mono
        if not needs_immediate_reconcile:
            from forersi.agent_runtimes.account_profiles import session_oauth_state_signature

            oauth_sig = await asyncio.to_thread(
                session_oauth_state_signature,
                self.session_directory,
                include_host_profiles=True,
            )
            if oauth_sig == self._last_oauth_state_sig:
                return False
            self._last_oauth_state_sig = oauth_sig

        has_pending_cred_reload = has_flagged_reload or await asyncio.to_thread(
            lambda: any(
                agent.agent_runtime.has_pending_credential_reload() for agent in live_agents
            )
        )
        has_subworkflow_work = has_subworkflow_in_mem_work or await asyncio.to_thread(
            lambda: any(
                any(
                    not a.agent_runtime.closed and a.agent_runtime.has_pending_credential_reload()
                    for g in tuple(child.workgroups.values())
                    for a in tuple(g.agents.values())
                )
                for child in active_children
            )
        )
        if (
            not self.agent_scheduler.has_depleted_quota_shift
            and not has_exhausted_member
            and not has_pending_cred_reload
            and not has_subworkflow_work
        ):
            return False

        scheduler_recovered = await self.agent_scheduler.reconcile_quota_recovery()
        badge_recovered = False
        reloaded_idle_pane = False
        for group in tuple(self.workgroups.values()):
            for agent in tuple(group.agents.values()):
                runtime = agent.agent_runtime
                if runtime.closed:
                    continue
                cfg = runtime.agent_config
                pair_healthy = not self.agent_scheduler.is_pair_exhausted(
                    canonical_harness_name(cfg.harness),
                    cfg.model,
                )
                runtime.sync_profile_reload_if_needed()
                is_entry_or_coord = runtime.is_entry_pane or agent.role_name == "Coordinator"
                if pair_healthy:
                    agent.post_submission_quota_error = None
                if agent.state == AgentState.QUOTA_EXHAUSTED and pair_healthy:
                    await agent.set_state(
                        AgentState.READY if is_entry_or_coord else agent.idle_state
                    )
                    badge_recovered = True
                if (
                    pair_healthy
                    and is_entry_or_coord
                    and not runtime.dormant
                    and not runtime.headless_active
                ):
                    with suppress(OSError, RuntimeError, ValueError):
                        if await self._reconcile_idle_entry_or_coordinator_account(agent):
                            reloaded_idle_pane = True

        subworkflow_recovered = False
        for child in tuple(self.active_subworkflows.values()):
            if child.shutting_down or child.storage_abandoned:
                continue
            synced = await child.agent_scheduler.sync_exhaustion_from(self.agent_scheduler)
            child_rec = await child.reconcile_live_quota_recovery()
            if synced or child_rec:
                subworkflow_recovered = True

        if scheduler_recovered or badge_recovered or reloaded_idle_pane or subworkflow_recovered:
            self.publish_agent_states()
            await sync_workflow_sidebar_panes(self, include_live_panes=True)
            return True
        return False

    def _resolve_event_loop(self) -> tuple[asyncio.AbstractEventLoop | None, bool]:
        """Return `(loop, is_current_thread)` for safely marshaling asyncio callbacks off worker threads."""
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            loop = self._event_loop
            if loop is not None and not loop.is_closed():
                return loop, False
            return None, False
        self._event_loop = running
        return running, True

    def _cancel_pending_usage_handle(self) -> None:
        """Cancel `self.pending_usage_handle` safely from either the event-loop thread or a worker thread."""
        loop, on_loop = self._resolve_event_loop()
        if loop is not None and not on_loop:

            def _cancel() -> None:
                if self.pending_usage_handle is not None:
                    self.pending_usage_handle.cancel()
                    self.pending_usage_handle = None

            with suppress(RuntimeError):
                loop.call_soon_threadsafe(_cancel)
            return
        if self.pending_usage_handle is not None:
            self.pending_usage_handle.cancel()
            self.pending_usage_handle = None

    def persist_usage_coalesced(self, summary: SessionUsageSummary) -> None:
        """Write `runtime/usage.json` immediately on idle or coalesce rapid multi-agent bursts."""
        if self.storage_abandoned or summary.is_empty:
            return
        with self._usage_lock:
            self.pending_usage_summary = summary
            should_coalesce = (time.monotonic() - self.last_usage_written_at) < 2.0
        if should_coalesce:
            loop, on_loop = self._resolve_event_loop()
            if loop is not None:

                def _schedule() -> None:
                    if self.pending_usage_handle is None:
                        self.pending_usage_handle = loop.call_later(2.0, self.flush_pending_usage)

                if on_loop:
                    _schedule()
                else:
                    with suppress(RuntimeError):
                        loop.call_soon_threadsafe(_schedule)
                return
        self.flush_pending_usage()

    def flush_pending_usage(self) -> None:
        """Write any pending coalesced `SessionUsageSummary` snapshot to `runtime/usage.json`."""
        self._cancel_pending_usage_handle()
        with self._usage_lock:
            summary = self.pending_usage_summary
            self.pending_usage_summary = None
        if summary is None or self.storage_abandoned or summary.is_empty:
            return
        with suppress(OSError):
            save_session_usage(self.session_directory, summary)
            self.last_usage_written_at = time.monotonic()
        loop, on_loop = self._resolve_event_loop()
        if loop is not None and not on_loop:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(self.schedule_portable_harness_snapshot)
            return
        self.schedule_portable_harness_snapshot()

    def schedule_portable_harness_snapshot(
        self, *, force: bool = False
    ) -> asyncio.Task[None] | None:
        """Offload throttled portable harness transcript mirroring to a background worker thread."""
        if self.storage_abandoned or self.standby or self.shutting_down:
            return None
        existing = self.portable_snapshot_task
        if existing is not None and not existing.done():
            return existing
        now = time.monotonic()
        if (
            not force
            and self.last_portable_snapshot_at is not None
            and (now - self.last_portable_snapshot_at) < self.PORTABLE_SNAPSHOT_MIN_INTERVAL_SECONDS
        ):
            return None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        self.last_portable_snapshot_at = now

        async def run_snapshot() -> None:
            try:
                # Break import cycle with session_snapshots -> agent_runtimes.
                from forersi.sessions.snapshots import (
                    snapshot_portable_harness_storage,
                )

                await asyncio.to_thread(snapshot_portable_harness_storage, self.session_directory)
                self.last_portable_snapshot_at = time.monotonic()
            except (OSError, sqlite3.Error):
                pass
            finally:
                if self.portable_snapshot_task is task:
                    self.portable_snapshot_task = None

        task = loop.create_task(run_snapshot())
        self.portable_snapshot_task = task
        return task

    def flush_usage(
        self,
        *,
        active_seconds: float | None = None,
        items: Sequence[ExplorationItem] | None = None,
        force: bool = False,
    ) -> SessionUsageSummary:
        """Collect session usage and persist `<session>/runtime/usage.json` when non-empty."""
        self._cancel_pending_usage_handle()
        with self._usage_lock:
            self.pending_usage_summary = None
        if self.storage_abandoned:
            return SessionUsageSummary()
        force_flush = force or self.shutting_down
        now = time.monotonic()
        if self.last_portable_snapshot_at is None or (now - self.last_portable_snapshot_at) >= 5.0:
            with suppress(OSError):
                # Break import cycle with session_snapshots -> agent_runtimes.
                from forersi.sessions.snapshots import (
                    snapshot_portable_harness_storage,
                )

                snapshot_portable_harness_storage(self.session_directory)
                self.last_portable_snapshot_at = time.monotonic()
        if (
            not force_flush
            and active_seconds is None
            and items is None
            and self.cached_usage_summary is not None
            and (time.monotonic() - self.last_usage_written_at) < 1.5
        ):
            return self.cached_usage_summary
        summary = self.collect_usage(active_seconds=active_seconds, items=items)
        if not summary.is_empty:
            save_session_usage(self.session_directory, summary)
            self.last_usage_written_at = time.monotonic()
        return summary

    def notify_usage_listeners(self, summary: SessionUsageSummary) -> None:
        """Invoke `on_usage_updated` and propagate nested subworkflow spend to any parent workflow."""
        loop, on_loop = self._resolve_event_loop()
        if loop is not None and not on_loop:

            def _dispatch() -> None:
                self.on_usage_updated(summary)
                if self.parent_usage_listener is not None:
                    self.parent_usage_listener()

            with suppress(RuntimeError):
                loop.call_soon_threadsafe(_dispatch)
            return
        self.on_usage_updated(summary)
        if self.parent_usage_listener is not None:
            self.parent_usage_listener()

    def _cancel_pending_subworkflow_usage_refresh(self) -> None:
        """Cancel any deferred subworkflow usage refresh timer safely across threads."""
        loop, on_loop = self._resolve_event_loop()
        if loop is not None and not on_loop:

            def _cancel() -> None:
                if self._pending_subworkflow_usage_handle is not None:
                    self._pending_subworkflow_usage_handle.cancel()
                    self._pending_subworkflow_usage_handle = None
                self._subworkflow_usage_refresh_dirty = False

            with suppress(RuntimeError):
                loop.call_soon_threadsafe(_cancel)
            return
        if self._pending_subworkflow_usage_handle is not None:
            self._pending_subworkflow_usage_handle.cancel()
            self._pending_subworkflow_usage_handle = None
        self._subworkflow_usage_refresh_dirty = False

    def _collect_subworkflow_usage_off_loop(
        self,
        active_seconds: float | None,
    ) -> SessionUsageSummary | None:
        if self.storage_abandoned:
            return None
        with suppress(OSError, ValueError):
            self.ensure_node_usage_loaded()
            return self.collect_usage(active_seconds=active_seconds)
        return None

    def _on_deferred_subworkflow_usage_timer(self) -> None:
        self._pending_subworkflow_usage_handle = None
        if self.storage_abandoned or self.shutting_down:
            return
        self.refresh_from_subworkflow_usage()

    def _start_subworkflow_usage_refresh_task(self, loop: asyncio.AbstractEventLoop) -> None:
        if self.storage_abandoned or self.shutting_down:
            return
        self._last_subworkflow_usage_refresh_at = time.monotonic()
        self._subworkflow_usage_refresh_dirty = False
        active_seconds = self.resolved_live_active_seconds()

        async def _run_refresh() -> None:
            try:
                updated = await asyncio.to_thread(
                    self._collect_subworkflow_usage_off_loop,
                    active_seconds,
                )
                if updated is None or self.storage_abandoned:
                    return
                if not updated.is_empty:
                    if self.shutting_down:
                        await asyncio.to_thread(save_session_usage, self.session_directory, updated)
                        with self._usage_lock:
                            self.last_usage_written_at = time.monotonic()
                    else:
                        self.persist_usage_coalesced(updated)
                self.notify_usage_listeners(updated)
            except asyncio.CancelledError:
                raise
            except (OSError, ValueError):
                pass
            finally:
                if self._subworkflow_usage_refresh_task is task:
                    self._subworkflow_usage_refresh_task = None
                if (
                    self._subworkflow_usage_refresh_dirty
                    and not self.storage_abandoned
                    and not self.shutting_down
                ):
                    self._subworkflow_usage_refresh_dirty = False
                    self.refresh_from_subworkflow_usage()

        task = loop.create_task(_run_refresh())
        self._subworkflow_usage_refresh_task = task

    def refresh_from_subworkflow_usage(self) -> None:
        """Fold live nested subworkflow usage deltas into this parent session's summary and budgets."""
        if self.storage_abandoned:
            return
        loop, on_loop = self._resolve_event_loop()
        if loop is not None and not on_loop:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(self.refresh_from_subworkflow_usage)
            return
        if loop is None:
            now_mono = time.monotonic()
            if (
                not self.shutting_down
                and (now_mono - self._last_subworkflow_usage_refresh_at) < 5.0
            ):
                return
            self._last_subworkflow_usage_refresh_at = now_mono
            updated = self._collect_subworkflow_usage_off_loop(self.resolved_live_active_seconds())
            if updated is None or self.storage_abandoned:
                return
            if not updated.is_empty:
                if self.shutting_down:
                    with suppress(OSError):
                        save_session_usage(self.session_directory, updated)
                        with self._usage_lock:
                            self.last_usage_written_at = time.monotonic()
                else:
                    self.persist_usage_coalesced(updated)
            self.notify_usage_listeners(updated)
            return
        if self.shutting_down:
            self._cancel_pending_subworkflow_usage_refresh()
            return
        if (
            self._subworkflow_usage_refresh_task is not None
            and not self._subworkflow_usage_refresh_task.done()
        ):
            self._subworkflow_usage_refresh_dirty = True
            return
        now_mono = time.monotonic()
        elapsed = now_mono - self._last_subworkflow_usage_refresh_at
        if elapsed < 5.0:
            if self._pending_subworkflow_usage_handle is None:
                delay = max(0.05, 5.0 - elapsed)
                self._pending_subworkflow_usage_handle = loop.call_later(
                    delay,
                    self._on_deferred_subworkflow_usage_timer,
                )
            return
        self._cancel_pending_subworkflow_usage_refresh()
        self._start_subworkflow_usage_refresh_task(loop)

    @staticmethod
    def coordinator_rotate_request_path(session_directory: Path) -> Path:
        """Return `<session>/runtime/workflow/coordinator_rotate.request` written by TUI refresh."""
        return (
            session_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
            / BaseWorkflow.COORDINATOR_ROTATE_REQUEST_NAME
        )

    def _load_persisted_member_tool_calls(self) -> dict[str, int]:
        """Seed in-memory `member_tool_call_counts` from existing `<session>/runtime/agent_states.json`."""
        states_file = self.runtime_directory / "agent_states.json"
        if not states_file.is_file():
            return {}
        seeded: dict[str, int] = {}
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed = json.loads(states_file.read_text(encoding="utf-8"))
            raw_members = parsed.get("members") if isinstance(parsed, Mapping) else None
            if isinstance(raw_members, list):
                for entry in raw_members:
                    if not isinstance(entry, Mapping):
                        continue
                    wg = str(entry.get("workgroup") or "").strip()
                    ag = str(entry.get("agent") or "").strip()
                    raw_tc = entry.get("tool_calls")
                    if wg and ag and isinstance(raw_tc, int) and not isinstance(raw_tc, bool):
                        seeded[f"{wg}/{ag}"] = max(0, int(raw_tc))
        return seeded

    async def refresh_member_tool_calls(
        self,
        *,
        include_saved: bool = False,
    ) -> bool:
        """Refresh `self.member_tool_call_counts` off the `asyncio` event loop for team and header views."""
        from forersi.agent_runtimes.usage.saved_transcript import (
            count_member_tool_calls,
            discover_saved_members,
        )

        live_targets: list[tuple[str, str, BaseAgent, tuple[Path, ...]]] = []
        for group in tuple(self.workgroups.values()):
            for agent in tuple(group.agents.values()):
                runtime = agent.agent_runtime
                if runtime.closed:
                    continue
                if self.standby and not include_saved and runtime.dormant:
                    continue
                live_targets.append(
                    (
                        group.workgroup_name,
                        agent.agent_name,
                        agent,
                        runtime.conversation_files(),
                    )
                )

        known_saved_pairs: set[tuple[str, str]] = set()
        if include_saved:
            known_saved_pairs.update(self.paused_checkpoint_members())
            known_saved_pairs.update(self.saved_live_member_states())
            for group in tuple(self.workgroups.values()):
                for full_key in tuple(group.retired_records):
                    wg_part, sep, ag_part = full_key.partition("/")
                    wg_name = wg_part.strip() if sep and wg_part.strip() else group.workgroup_name
                    ag_name = ag_part.strip() if sep else full_key.strip()
                    if wg_name and ag_name:
                        known_saved_pairs.add((wg_name, ag_name))

        session_dir = self.session_directory

        persisted_counts = dict(self.member_tool_call_counts)
        already_warmed = self._saved_tool_calls_warmed

        def _compute_off_loop() -> dict[tuple[str, str], int]:
            computed: dict[tuple[str, str], int] = {}
            live_pairs: set[tuple[str, str]] = set()
            for wg_name, ag_name, _agent, active_files in live_targets:
                pair = (wg_name, ag_name)
                live_pairs.add(pair)
                computed[pair] = count_member_tool_calls(
                    session_dir,
                    wg_name,
                    ag_name,
                    active_files=active_files,
                )
            if include_saved:
                all_saved = known_saved_pairs | discover_saved_members(session_dir)
                for wg_name, ag_name in all_saved - live_pairs:
                    member_key = f"{wg_name}/{ag_name}"
                    if already_warmed and member_key in persisted_counts:
                        continue
                    if persisted_counts.get(member_key, 0) > 0:
                        continue
                    computed[wg_name, ag_name] = count_member_tool_calls(
                        session_dir,
                        wg_name,
                        ag_name,
                    )
            return computed

        if not live_targets and not include_saved:
            return False

        computed_counts = await asyncio.to_thread(_compute_off_loop)
        snapshot_dirty = False
        live_agent_by_pair = {(wg, ag): agent for wg, ag, agent, _ in live_targets}
        for (wg_name, ag_name), steps in computed_counts.items():
            member_key = f"{wg_name}/{ag_name}"
            if self.member_tool_call_counts.get(member_key) != steps:
                self.member_tool_call_counts[member_key] = steps
                snapshot_dirty = True
            live_agent = live_agent_by_pair.get((wg_name, ag_name))
            if live_agent is not None:
                live_agent.agent_runtime.desired_pane_tool_calls = steps
        if include_saved:
            self._saved_tool_calls_warmed = True
        return snapshot_dirty

    COURTESY_OPERATOR_TYPING_QUIET_MS: ClassVar[float] = 12_000.0

    async def _is_operator_typing_active(self, agent: BaseAgent) -> bool:
        """Return `True` when a human operator typed in `agent`'s live pane within the quiet window."""
        runtime = agent.agent_runtime
        if runtime.closed or runtime.dormant or runtime.headless_active:
            return False
        latest_in_ms = await runtime.latest_operator_input_unix_ms()
        editor_ms = getattr(runtime, "last_editor_change_unix_ms", None)
        if isinstance(editor_ms, int | float) and not isinstance(editor_ms, bool) and editor_ms > 0:
            latest_in_ms = (
                max(int(latest_in_ms), int(editor_ms))
                if latest_in_ms is not None
                else int(editor_ms)
            )
        if latest_in_ms is None or latest_in_ms <= 0:
            return False
        now_ms = time.time() * 1000.0
        delta_ms = now_ms - float(latest_in_ms)
        if delta_ms < 0.0 or delta_ms >= self.COURTESY_OPERATOR_TYPING_QUIET_MS:
            return False
        latest_transcript_ms = 0.0
        for path in runtime.conversation_files():
            with suppress(OSError):
                latest_transcript_ms = max(latest_transcript_ms, path.stat().st_mtime * 1000.0)
        return not (
            latest_transcript_ms > 0.0 and float(latest_in_ms) <= (latest_transcript_ms - 250.0)
        )

    async def _reconcile_idle_entry_or_coordinator_account(self, agent: BaseAgent) -> bool:
        """Switch or refresh an idle `Coordinator` account in place while preserving conversation ID."""
        runtime = agent.agent_runtime
        if (
            runtime.closed
            or (self.standby and runtime.dormant)
            or agent.foreground_turn_lock.locked()
            or runtime.turn_active
            or runtime.is_operator_turn_busy()
            or bool(getattr(agent, "operator_rotation_in_flight", False))
            or bool(getattr(agent, "_entry_handoff_in_flight", False))
        ):
            return False

        pane_live = not runtime.dormant and runtime.has_live_pane_process()
        if (
            pane_live
            and not agent.state.is_terminal
            and not agent.state.is_paused_like
            and (
                has_pending_turn1_briefing(agent)
                or getattr(runtime, "pending_missing_session_briefing_reason", None) is not None
            )
        ):
            member_key = agent.get_full_name()
            existing_task = self._entry_handoff_tasks.get(member_key)
            if existing_task is not None and not existing_task.done():
                return False
            if await self._is_operator_typing_active(agent):
                return False
            self._spawn_entry_handoff_task(agent)
            return False

        if agent.needs_boundary_seat_account_switch():
            if await self._is_operator_typing_active(agent):
                return False
            return await agent.apply_pending_seat_account_switch()

        if runtime.sync_profile_reload_if_needed():
            if await self._is_operator_typing_active(agent):
                return False
            return await agent.refresh_tools_if_needed()
        return False

    async def poll_operator_chat_lifecycle(self) -> None:
        """Sync operator chat watermarks, live member tool-call step badges, and confirmed rotations."""
        if self.storage_abandoned or self.shutting_down:
            return
        has_woken_standby_agent = any(
            not agent.agent_runtime.closed and not agent.agent_runtime.dormant
            for group in tuple(self.workgroups.values())
            for agent in tuple(group.agents.values())
        )
        if self.standby and not has_woken_standby_agent and self._saved_tool_calls_warmed:
            return
        rotate_req = self.coordinator_rotate_request_path(self.session_directory)
        ui_requested = rotate_req.is_file()
        states_dirty = False
        for group in tuple(self.workgroups.values()):
            for agent in tuple(group.agents.values()):
                if agent.agent_runtime.closed or (self.standby and agent.agent_runtime.dormant):
                    continue
                if agent.agent_runtime.operator_chat_owned or agent.role_name == "Coordinator":
                    with suppress(OSError, ValueError, RuntimeError):
                        if await self._reconcile_idle_entry_or_coordinator_account(agent):
                            states_dirty = True
                if not agent.agent_runtime.operator_chat_owned:
                    continue
                files = agent.agent_runtime.conversation_files()
                sig = tuple(
                    (str(path), st[0], st[1])
                    for path in files
                    if (st := stat_sig(path)) is not None
                )
                member_key = agent.get_full_name()
                if sig and sig != self.operator_transcript_sigs.get(member_key):
                    self.operator_transcript_sigs[member_key] = sig
                    prior_compactions = agent.observed_compaction_events
                    prior_tokens = agent.last_observed_prompt_tokens
                    prior_calls = agent.observed_call_count
                    with suppress(OSError, ValueError, sqlite3.Error):
                        await asyncio.to_thread(self.record_member_turn_usage, agent)
                    if (
                        agent.observed_compaction_events != prior_compactions
                        or agent.last_observed_prompt_tokens != prior_tokens
                        or agent.observed_call_count != prior_calls
                    ):
                        states_dirty = True
                execute_rot = getattr(agent, "poll_operator_confirmed_rotation", None)
                if callable(execute_rot):
                    if ui_requested:
                        request_fn = getattr(agent, "request_operator_confirmed_rotation", None)
                        if callable(request_fn):
                            request_fn(from_ui=True)
                        with suppress(OSError):
                            rotate_req.unlink(missing_ok=True)
                        ui_requested = False
                    await execute_rot()
        need_saved_backfill = not self._saved_tool_calls_warmed
        steps_dirty = await self.refresh_member_tool_calls(include_saved=need_saved_backfill)
        if states_dirty or steps_dirty:
            self.publish_agent_states()
        if need_saved_backfill and steps_dirty and self.standby:
            await sync_workflow_sidebar_panes(self, include_live_panes=True)

    def on_usage_updated(self, summary: SessionUsageSummary) -> None:
        """Optional event-loop hook invoked when turn or report usage snapshots are refreshed."""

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
        if self.is_operator_host_stopping():
            raise asyncio.CancelledError(
                "Aborted subworkflow launch because parent host is stopping."
            )

        from forersi.workflow_runtimes.exploration_pool.task import Task, TaskSubmission
        from forersi.workflow_runtimes.subworkflows import (
            SubworkflowBinding,
            build_subworkflow_result,
            materialize_subworkflow_task,
            reclaim_disabled_subworkflow_if_empty,
            resolve_resumable_subworkflow_name,
            resolve_subworkflow_target,
            subworkflows_directory,
            summarize_subworkflow_outcome,
            upsert_subworkflow_binding,
        )
        from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

        workflow_cls, workflow_spec = resolve_subworkflow_target(workflow)
        clean_node_id = node_id.strip() if node_id and node_id.strip() else None
        sub_root = subworkflows_directory(self.session_directory)
        sub_name, should_resume = resolve_resumable_subworkflow_name(
            self.session_directory,
            workflow_name=workflow_cls.workflow_name,
            requested_name=name,
            node_id=clean_node_id,
            resume=resume,
        )
        sub_dir = (sub_root / sub_name).resolve()
        had_existing_record = (
            sub_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        ).is_file()
        digest_file = sub_dir / WorkflowConfig.RUNTIME_DIR_NAME / "subworkflow_task.sha256"
        previous_task_digest = (
            digest_file.read_text(encoding="utf-8").strip() if digest_file.is_file() else None
        )
        current_task_digest: str | None = None
        if isinstance(task, TaskSubmission):
            pre_submission: TaskSubmission | None = task
            task_path: Path | None = None
        else:
            pre_submission = None
            task_path = materialize_subworkflow_task(task, subworkflow_directory=sub_dir)
            current_task_digest = hashlib.sha256(task_path.read_bytes()).hexdigest()

        child_config = WorkflowConfig(
            workflow_name=workflow_spec,
            task=task_path,
            references=tuple(str(ref) for ref in references if str(ref).strip()),
            harness=harness or self.default_agent_config.harness,
            entry_model=model if model is not None else self.config.entry_model,
            entry_effort=effort if effort is not None else self.config.entry_effort,
            max_attempts=max_attempts if max_attempts is not None else self.config.max_attempts,
            elastic_slots=self.config.elastic_slots,
            auto_resume_on_quota_reset=self.config.auto_resume_on_quota_reset,
        )
        if not self.storage_abandoned:
            self.runtime_directory.mkdir(parents=True, exist_ok=True)
        runner = WorkflowRunner(
            workflow_class=workflow_cls,
            workflow_config=child_config,
            session_name=sub_name,
            output_dir=sub_root,
            cache_dir=self.cache_directory,
            resume=should_resume,
            workflow_spec=workflow_spec,
            shared_tool_mcp_host=self.tool_mcp_host,
            parent_node_id=clean_node_id,
            override_references=bool(child_config.references),
        )
        runner.workflow.playwright_mcp = self.playwright_mcp
        runner.workflow._owns_playwright_mcp = False

        async def _abort_if_parent_stopping() -> None:
            if not self.is_operator_host_stopping():
                return
            runner.workflow.mark_host_cancelled()
            runner.workflow.enclosing_parent_workflow = None
            if not had_existing_record and not runner.record_path.is_file():
                await reclaim_disabled_subworkflow_if_empty(
                    self.session_directory,
                    sub_name,
                    isolated_agent_working_directory=runner.workflow.agent_working_directory,
                )
            raise asyncio.CancelledError(
                f"Aborted subworkflow `{sub_name}` launch because parent host is stopping."
            )

        await _abort_if_parent_stopping()
        child_task_store = getattr(runner.workflow, "task", None)
        if should_resume:
            if isinstance(child_task_store, Task) and child_task_store.recorded_stop is not None:
                child_task_store.clear_stop()
            if runner.prior_state == WorkflowState.COMPLETED:
                runner.prior_state = WorkflowState.STOPPED
                runner.workflow.prior_state = WorkflowState.STOPPED
        if pre_submission is not None and isinstance(child_task_store, Task):
            current_rev = child_task_store.current_task
            if current_rev is None or current_rev.task_submission != pre_submission:
                child_task_store.publish_task(pre_submission, allow_clear_stop=True)
            with suppress(OSError):
                digest_file.unlink(missing_ok=True)
        elif (
            should_resume
            and current_task_digest is not None
            and isinstance(child_task_store, Task)
            and child_task_store.current_task is not None
            and previous_task_digest != current_task_digest
        ):
            runner.workflow.subworkflow_reparse_task = True
        runner.workflow.enclosing_parent_workflow = self
        if configure_workflow is not None:
            configure_workflow(runner.workflow)
        await _abort_if_parent_stopping()
        runner.workflow.parent_usage_listener = self.refresh_from_subworkflow_usage
        runner.workflow.parent_auth_listener = self.set_harness_auth_required
        if not self.storage_abandoned:
            upsert_subworkflow_binding(
                self.session_directory,
                SubworkflowBinding(
                    name=sub_name,
                    workflow_name=workflow_cls.workflow_name,
                    directory=sub_dir,
                    node_id=clean_node_id,
                    state=WorkflowState.RUNNING.value,
                ),
            )

        final_state = WorkflowState.FAILED
        summary = ""
        runner.workflow.parent_active_work_target = (
            (self, clean_node_id)
            if clean_node_id is not None
            and not self.storage_abandoned
            and self.active_work_pool() is not None
            else self.parent_active_work_target
        )
        self.active_subworkflows[sub_name] = runner.workflow
        try:
            child_workspace_id = (
                self.active_workspace_id if self.subworkflow_pane_prefix is None else ""
            )
            if child_workspace_id:
                runner.workflow.terminal_session_name = self.terminal_session_name
                runner.workflow.subworkflow_pane_prefix = sub_name
            final_state = await runner.run(child_workspace_id)
        except BaseException as error:
            if self.storage_abandoned:
                runner.workflow.storage_abandoned = True
            final_state, swallow = runner.workflow._run_settlement.resolve_exception_state(
                runner.workflow,
                error,
                stop_marker_exists=self.is_operator_host_stopping(),
            )
            if not swallow:
                raise
        finally:
            self.active_subworkflows.pop(sub_name, None)
            runner.workflow.enclosing_parent_workflow = None
            runner.workflow.parent_active_work_target = None
            if self.storage_abandoned:
                runner.workflow.storage_abandoned = True
            if (
                current_task_digest is not None
                and not runner.workflow.storage_abandoned
                and isinstance(child_task_store, Task)
                and child_task_store.current_task is not None
                and not runner.workflow.subworkflow_reparse_task
            ):
                try:
                    write_private_text(digest_file, f"{current_task_digest}\n")
                except OSError as error:
                    logger.warning(
                        "Failed to persist subworkflow task digest {}: {}", digest_file, error
                    )
            runner.workflow.parent_usage_listener = None
            runner.workflow.parent_auth_listener = None
            summary = summarize_subworkflow_outcome(
                sub_dir,
                fallback_reason=runner.workflow.stop_reason or "",
            )
            if not runner.workflow.standby and not runner.workflow.storage_abandoned:
                with suppress(OSError, ValueError):
                    await asyncio.to_thread(runner.workflow.flush_usage, force=True)
            if not self.storage_abandoned:
                upsert_subworkflow_binding(
                    self.session_directory,
                    SubworkflowBinding(
                        name=sub_name,
                        workflow_name=workflow_cls.workflow_name,
                        directory=sub_dir,
                        node_id=clean_node_id,
                        state=final_state.value,
                        summary=summary,
                    ),
                )
                self.refresh_from_subworkflow_usage()

        return build_subworkflow_result(
            name=sub_name,
            workflow_name=workflow_cls.workflow_name,
            state=final_state,
            subworkflow_directory=sub_dir,
            node_id=clean_node_id,
            summary=summary,
            usage=runner.workflow.collect_usage(),
        )


def redact_worker_budget_figures(text: str) -> str:
    """Strip explicit USD dollar figures from worker-visible `branch_stop_reason` strings."""
    if not text or ("$" not in text and "USD" not in text):
        return text
    without_parens = re.sub(r"\s*\([^()\n]*(?:\$\d|\bUSD\b)[^()\n]*\)", "", text)
    redacted = re.sub(
        r"(?:<=|>=|<|>|~)?\$\d[\d,]*(?:\.\d+)?(?:\s*USD)?|\b\d[\d,]*(?:\.\d+)?\s*USD\b",
        "configured budget",
        without_parens,
    )
    return " ".join(redacted.split()).strip()


def monotonic_max_token_usage(left: TokenUsage, right: TokenUsage) -> TokenUsage:
    """Return monotonic maximum across two `TokenUsage` snapshots, preserving priced/unpriced totals."""
    return left.merge_max(right)
