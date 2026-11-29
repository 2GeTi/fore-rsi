# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Execution interface and discovery metadata shared by ForeRSI workflows."""

import asyncio
from abc import ABC, abstractmethod
from contextlib import AsyncExitStack
from pathlib import Path
from typing import ClassVar, Literal

from fore_rsi.agent_runtimes.tool_mcp import ToolMcpHost
from fore_rsi.config import AgentConfig, WorkflowConfig
from fore_rsi.workflow_runtimes.agent_scheduler import AgentScheduler
from fore_rsi.workflow_runtimes.base_agent import BaseAgent
from fore_rsi.workflow_runtimes.exploration_pool import ExplorationPool
from fore_rsi.workflow_runtimes.run_state import WorkflowState
from fore_rsi.workflow_runtimes.task import Task
from fore_rsi.workflow_runtimes.workgroup import Workgroups


class BaseWorkflow(ABC):
    """Base class for named workflows invoked and supervised by WorkflowRunner."""

    # Name selected by --workflow, independent of the module and class names.
    workflow_name: ClassVar[str]
    agent_roles: ClassVar[dict[str, type[BaseAgent]]]

    def __init__(self, config: WorkflowConfig, session_directory: Path) -> None:
        """Bind workflow settings and storage, then initialize scheduling and workgroups."""
        self.config = config
        self.default_agent_config = AgentConfig(harness=config.harness_or_default)
        self.session_directory = session_directory
        self.task = Task(session_directory)
        self.exploration_pool = ExplorationPool(session_directory)
        self.subflow_tasks = asyncio.TaskGroup()
        self.tool_mcp_host = ToolMcpHost()
        self.agent_scheduler = AgentScheduler(
            role_classes=self.agent_roles,
        )
        self.workgroups = Workgroups(self)

    async def run(self, workspace_id: str) -> WorkflowState:
        """Return the workflow's outcome after all subflows exit and its agents are released."""
        try:
            async with self.subflow_tasks:
                try:
                    outcome = await self.run_workflow(workspace_id)
                finally:
                    await self.close_workflow()
        finally:
            async with AsyncExitStack() as cleanup:
                for workgroup in self.workgroups.values():
                    cleanup.push_async_callback(workgroup.close_members)
        return outcome or WorkflowState.COMPLETED

    @abstractmethod
    async def run_workflow(self, workspace_id: str) -> Literal[WorkflowState.STOPPED] | None:
        """Run in the prepared workspace, returning STOPPED for an explicit workflow stop."""
        ...

    async def close_workflow(self) -> None:
        """Stop accepting task revisions before leaving the subflow task group."""
        self.task.close_submissions()
