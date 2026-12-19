# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Entry `CoordinatorAgent` parsing RSI workflow task declarations and relaying operator steering."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forersi.config import AgentConfig
from forersi.workflow_runtimes.task_pool_workflow import BaseCoordinatorAgent
from forersi.workflow_runtimes.workgroup import Workgroup

from .tools import resume_workflow, steer_supervisor, stop_workflow, submit_task

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow

__all__ = ["CoordinatorAgent"]


class CoordinatorAgent(BaseCoordinatorAgent):
    """User-facing entry agent publishing RSI workflow task declarations and relaying steering.

    Interaction flows:
        [with `--task FILE`]  --> `receive_task()` prompts `parse_task.j2` --> `submit_task`
        [interactive session] --> user chats in Coordinator pane          --> `submit_task`
        [live steering]       --> `steer_supervisor` / `resume_workflow` / `stop_workflow`
    """

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> None:
        """Bind Workflow-layer Coordinator MCP tools and render its system prompt."""
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(submit_task, steer_supervisor, resume_workflow, stop_workflow),
        )
