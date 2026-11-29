# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Coordinator role for the default collaboration workflow."""

from typing import TYPE_CHECKING

from fore_rsi.agent_runtimes.tool_mcp import register_agent_tool
from fore_rsi.config import AgentConfig
from fore_rsi.rsi_workflows.default import PROMPTS_DIR
from fore_rsi.ui.tui.notifications import show_task_start_hint
from fore_rsi.utils.prompt_renderer import merge_prompts, render_prompt
from fore_rsi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from .tools import (
    confirm_experiment_cleanup,
    relay_experiment_result,
    request_exploration_direction,
    submit_task,
)

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.task import TaskRevision

    from ...workflow import DefaultWorkflow


class CoordinatorAgent(BaseAgent):
    """Handle user requests and coordinate the default workflow's team."""

    role_name = "Coordinator"
    parse_task_tools = ExpectedToolCalls(step="parse_task", tools=frozenset({submit_task.__name__}))

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "DefaultWorkflow",
    ) -> None:
        """Bind the Coordinator's tools and instructions to this workflow session."""
        self.task = workflow.task
        tools = [register_agent_tool(tool, workflow=workflow) for tool in (
            submit_task, request_exploration_direction, relay_experiment_result, confirm_experiment_cleanup,
        )]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                render_prompt(PROMPTS_DIR / "common/system.j2"),
                render_prompt(PROMPTS_DIR / "coordinator/system.j2", {
                    "role_name": self.role_name,
                    "startup_task": workflow.config.task if workflow.config.interactive else None,
                }),
            ]
        )

    async def receive_task(self) -> "TaskRevision | None":
        """Wait for the user's first instruction in a terminal or submit the task file in batch mode.

        [interactive] --> user's message --> submit_task --> first revision
        [batch file]  --> parse_task     --> submit_task --> first revision
        """
        task_file = self.workflow_config.task
        if self.workflow_config.interactive:
            if task_file is not None and self.task.current_task is None:
                await show_task_start_hint(self.agent_runtime.terminal_session_name, task_file)
        elif task_file is not None:
            prompt = merge_prompts([
                render_prompt(PROMPTS_DIR / "common/user.j2"),
                render_prompt(PROMPTS_DIR / "coordinator/parse_task.j2", {"startup_task_file": str(task_file)}),
            ])
            if not await self.request_submission(prompt, self.parse_task_tools):
                raise RuntimeError(f"{self.agent_name} did not submit {task_file} after {self.workflow_config.max_attempts} attempts.")
        return await self.task.wait_for_revision()
