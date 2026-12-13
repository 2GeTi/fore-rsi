# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""User-facing Coordinator role for the built-in `task-default` workflow."""

from typing import TYPE_CHECKING

from forersi.config import AgentConfig
from forersi.workflow_runtimes.task_pool_workflow import BaseCoordinatorAgent
from forersi.workflow_runtimes.workgroup import Workgroup

from .tools import (
    confirm_experiment_cleanup,
    relay_experiment_result,
    request_exploration_direction,
    resume_workflow,
    stop_workflow,
    submit_task,
)

if TYPE_CHECKING:
    from ...workflow import TaskDefaultWorkflow

__all__ = ["CoordinatorAgent"]


class CoordinatorAgent(BaseCoordinatorAgent):
    """Primary user-facing agent that publishes task revisions and relays operator actions.

    Interaction flows:
        [with `--task FILE`]  --> `receive_task()` prompts `parse_task.j2` --> `submit_task` --> revision 1
        [interactive session] --> user chats in Coordinator pane          --> `submit_task` --> revision 1..N
        [user steering]       --> `request_exploration_direction` / `resume_workflow` / `stop_workflow`
        [external operator]   --> `relay_experiment_result` / `confirm_experiment_cleanup`
    """

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "TaskDefaultWorkflow",
    ) -> None:
        """Bind Coordinator MCP tools to `workflow` and render its system prompt."""
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(
                submit_task,
                resume_workflow,
                stop_workflow,
                request_exploration_direction,
                relay_experiment_result,
                confirm_experiment_cleanup,
            ),
        )
