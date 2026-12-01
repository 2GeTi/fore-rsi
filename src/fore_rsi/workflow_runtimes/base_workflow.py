# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base workflow runtime and reusable cache layout shared by built-in and custom workflows."""

import asyncio
import json
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from loguru import logger

from fore_rsi.agent_runtimes.tool_mcp import ToolMcpHost
from fore_rsi.agent_runtimes.usage import (
    SessionUsageSummary,
    collect_session_usage,
    save_session_usage,
)
from fore_rsi.config import AgentConfig, WorkflowConfig
from fore_rsi.utils.paths import resolve_project_path, write_private_text
from fore_rsi.workflow_runtimes.agent_scheduler import AgentScheduler
from fore_rsi.workflow_runtimes.base_agent import AgentState, BaseAgent
from fore_rsi.workflow_runtimes.run_state import WorkflowState
from fore_rsi.workflow_runtimes.workgroup import Workgroup, Workgroups

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.exploration_pool import ExplorationItem


@dataclass(frozen=True)
class SharedCache:
    """Cross-branch and cross-session reusable cache layout (`--cache-dir`).

    Owned by `BaseWorkflow.shared_cache` and preserved across `fore-rsi delete` so source
    repositories, compiler/JIT artifacts, prepared virtual environments, and workflow-scoped
    caches are reused across branches and future sessions instead of duplicated per run.

    Directory namespaces (created lazily by their consumers):
        `<root>/repos/`              — shared base Git clones/mirrors backing candidate worktrees
        `<root>/build/`              — compiler, kernel, JIT, and package caches
        `<root>/envs/`               — reusable native virtual environments and toolchains
        `<root>/workflows/<name>/`   — isolated cross-session cache owned by workflow `<name>`
    """

    root: Path

    @property
    def repos_dir(self) -> Path:
        """Return `<cache-dir>/repos` for shared Git repositories and worktree bases."""
        return self.root / "repos"

    @property
    def build_dir(self) -> Path:
        """Return `<cache-dir>/build` for persistent compiler, JIT, and package caches."""
        return self.root / "build"

    @property
    def envs_dir(self) -> Path:
        """Return `<cache-dir>/envs` for reusable host virtual environments and tools."""
        return self.root / "envs"

    def workflow_dir(self, workflow_name: str) -> Path:
        """Return `<cache-dir>/workflows/<workflow_name>` for workflow-specific reusable assets."""
        slug = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in workflow_name).strip("-")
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
            if not ((entry / ".git").exists() or (entry / "HEAD").is_file()):
                continue
            with suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    ["git", "-C", str(entry), "worktree", "prune"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=10,
                    check=False,
                )


class BaseWorkflow(ABC):
    """Lifecycle, storage, and scheduling base class for ForeRSI workflows.

    Subclasses declare `workflow_name` and `agent_roles`, then implement
    `run_workflow(workspace_id)` to create agents in workgroups and coordinate
    their turns. `WorkflowRunner` wraps `run()` with the local MCP HTTP server
    and persistent `runtime/workflow.json` state tracking.

    Storage layout exposed to every workflow:
        `self.session_directory`          — `<output-dir>/<session>/` (user-facing deliverables root)
        `self.runtime_directory`          — `<session>/runtime/` (host, harness, and task state)
        `self.workflow_runtime_directory` — `<session>/runtime/workflow/` (workflow checkpoints & drafts)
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
    # Opening a saved session runs `run_workflow` in standby only when the workflow keeps its
    # team idle until `self.standby` clears; other workflows open the read-only viewer instead.
    supports_standby: ClassVar[bool] = False

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        """Initialize workflow settings, storage paths, MCP hosting, role scheduling, and workgroups."""
        self.config = config
        self.default_agent_config = AgentConfig(harness=config.harness_or_default)
        self.session_directory = session_directory.resolve()
        self.runtime_directory = self.session_directory / WorkflowConfig.RUNTIME_DIR_NAME
        self.workflow_runtime_directory = (
            self.runtime_directory / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        )
        resolved_cache = (
            cache_directory.resolve()
            if cache_directory is not None
            else resolve_project_path(Path("./cache"))
        )
        self.bind_cache_directory(resolved_cache)
        self.subflow_tasks = asyncio.TaskGroup()
        self.tool_mcp_host = ToolMcpHost()
        self.agent_scheduler = AgentScheduler(
            role_classes=self.agent_roles,
            default_harness=self.default_agent_config.harness,
        )
        self.workgroups = Workgroups(self)
        self.resume = False
        self.standby = False
        self.prior_state: WorkflowState | None = None
        self.on_resumed: Callable[[], None] | None = None
        self.shutting_down = False
        self.stop_reason: str | None = None

    def bind_cache_directory(self, cache_directory: Path) -> None:
        """Bind `self.cache_directory` and `self.shared_cache` to `cache_directory`."""
        self.cache_directory = cache_directory.resolve()
        self.shared_cache = SharedCache(self.cache_directory)

    def collect_usage(
        self,
        *,
        active_seconds: float | None = None,
        items: Sequence["ExplorationItem"] | None = None,
    ) -> SessionUsageSummary:
        """Collect deduplicated LLM token usage, USD cost, and runtime metrics for this session."""
        return collect_session_usage(
            self.session_directory,
            role_names=self.agent_roles.keys(),
            active_seconds=active_seconds,
            items=items,
        )

    def publish_agent_states(self) -> None:
        """Persist `<session>/runtime/agent_states.json` for real-time `Agent team` visualization."""
        members: list[dict[str, object]] = []
        for wg in self.workgroups.values():
            for agent in wg.agents.values():
                cfg = agent.agent_runtime.agent_config
                members.append(
                    {
                        "workgroup": wg.workgroup_name,
                        "agent": agent.agent_name,
                        "role": agent.role_name,
                        "state": agent.state.value,
                        "step": agent.active_step_name,
                        "model": cfg.model,
                        "effort": cfg.effort,
                    }
                )
        with suppress(OSError):
            self.runtime_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(
                self.runtime_directory / "agent_states.json",
                json.dumps({"members": members}, ensure_ascii=False) + "\n",
            )

    def flush_usage(
        self,
        *,
        active_seconds: float | None = None,
        items: Sequence["ExplorationItem"] | None = None,
    ) -> SessionUsageSummary:
        """Collect session usage and persist `<session>/runtime/usage.json` when non-empty."""
        summary = self.collect_usage(active_seconds=active_seconds, items=items)
        if not summary.is_empty:
            save_session_usage(self.session_directory, summary)
        return summary

    async def run(self, workspace_id: str) -> WorkflowState:
        """Execute `run_workflow`, drain `subflow_tasks`, and close all agent sessions concurrently.

        Called by `WorkflowRunner.run` while `self.tool_mcp_host` is serving role tools.
        """
        try:
            async with self.subflow_tasks:
                try:
                    outcome = await self.run_workflow(workspace_id)
                except BaseException:
                    self.shutting_down = True
                    raise
                finally:
                    await self.close_workflow()
        finally:
            self.shutting_down = True
            if self.workgroups:
                results = await asyncio.gather(
                    *(workgroup.close_members() for workgroup in self.workgroups.values()),
                    return_exceptions=True,
                )
                for result in results:
                    if isinstance(result, asyncio.CancelledError):
                        raise result
                    if isinstance(result, BaseException):
                        logger.warning("Workgroup member cleanup failed during shutdown: {}", result)
        return outcome or WorkflowState.COMPLETED

    async def start_entry_agent[AgentT: BaseAgent](
        self,
        agent_class: type[AgentT],
        workspace_id: str,
        *,
        workgroup: Workgroup | None = None,
        focus_pane: bool = True,
        initial_state: AgentState | None = None,
    ) -> AgentT:
        """Start the primary user-facing agent with CLI `--model` and `--effort` overrides.

        Called by workflow subclasses inside `run_workflow` (e.g. `CoordinatorAgent` in
        `DefaultWorkflow`). Focuses the agent's pane in `workspace_id` when `focus_pane=True`.
        """
        target_group = workgroup if workgroup is not None else self.workgroups.global_workgroup
        has_cli_override = (
            self.config.entry_model is not None or self.config.entry_effort is not None
        )
        entry_config = (
            replace(
                self.default_agent_config,
                model=self.config.entry_model,
                effort=self.config.entry_effort,
            )
            if has_cli_override
            else None
        )
        return await self.agent_scheduler.create_agent(
            agent_class=agent_class,
            workgroup=target_group,
            agent_config=entry_config,
            workflow=self,
            workspace_id=workspace_id,
            is_entry_agent=True,
            focus_pane=focus_pane,
            initial_state=initial_state,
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
