# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Base workflow runtime shared by built-in and custom ForeRSI workflows."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import ClassVar, Literal

from loguru import logger

from fore_rsi.agent_runtimes.tool_mcp import ToolMcpHost
from fore_rsi.config import AgentConfig, WorkflowConfig
from fore_rsi.workflow_runtimes.agent_scheduler import AgentScheduler
from fore_rsi.workflow_runtimes.base_agent import AgentState, BaseAgent
from fore_rsi.workflow_runtimes.run_state import WorkflowState
from fore_rsi.workflow_runtimes.workgroup import Workgroup, Workgroups


class BaseWorkflow(ABC):
    """Lifecycle and scheduling base class for ForeRSI workflows.

    Subclasses declare `workflow_name` and `agent_roles`, then implement
    `run_workflow(workspace_id)` to create agents in workgroups and coordinate
    their turns. `WorkflowRunner` wraps `run()` with the local MCP HTTP server
    and persistent `workflow.json` state tracking.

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

    def __init__(self, config: WorkflowConfig, session_directory: Path) -> None:
        """Initialize workflow settings, MCP tool hosting, role scheduling, and workgroups."""
        self.config = config
        self.default_agent_config = AgentConfig(harness=config.harness_or_default)
        self.session_directory = session_directory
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
