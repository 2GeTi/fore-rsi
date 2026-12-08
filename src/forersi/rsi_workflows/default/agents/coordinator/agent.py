# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Entry `CoordinatorAgent` parsing RSI workflow task declarations and relaying operator steering."""

from __future__ import annotations

from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import (
    BaseAgent,
    ExpectedToolCalls,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.workgroup import Workgroup

from .tools import resume_workflow, steer_supervisor, stop_workflow, submit_task

if TYPE_CHECKING:
    from ...workflow import DefaultRsiWorkflow

__all__ = ["CoordinatorAgent"]


class CoordinatorAgent(BaseAgent):
    """User-facing entry agent publishing Layer-2 RSI task declarations and relaying steering.

    Interaction flows:
        [with `--task FILE`]  --> `receive_task()` prompts `parse_task.j2` --> `submit_task`
        [interactive session] --> user chats in Coordinator pane          --> `submit_task`
        [live steering]       --> `steer_supervisor` / `resume_workflow` / `stop_workflow`
    """

    role_name = "Coordinator"
    parse_task_tools = ExpectedToolCalls(
        step="parse_task",
        tools=frozenset({submit_task.__name__}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: DefaultRsiWorkflow,
    ) -> None:
        """Bind Layer-2 Coordinator MCP tools and render its system prompt."""
        self.workflow = workflow
        self.task = workflow.task
        tools = [
            *(
                register_agent_tool(tool, workflow=workflow)
                for tool in (submit_task, steer_supervisor, resume_workflow, stop_workflow)
            ),
            *workflow.extra_role_tools(self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "coordinator/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    async def receive_task(self) -> None:
        """Parse `--task` once when supplied; subsequent Coordinator turns are operator-driven."""
        task_file = self.workflow_config.task
        if task_file is None or self.task.current_task is not None:
            return
        if self.workflow.standby:
            await self.workflow.wait_until_active()
        if self.workflow.shutting_down or self.task.current_task is not None:
            return
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt("common/user.j2"),
                self.workflow.render_role_prompt(
                    "coordinator/parse_task.j2",
                    {"startup_task_file": str(task_file)},
                ),
            ]
        )
        try:
            submitted = await self.request_submission(
                prompt,
                self.parse_task_tools,
                max_attempts=2,
                retry_prompt=(
                    f"Using the task declaration you already read at `{task_file}`, call "
                    "`submit_task` now without re-reading unchanged files."
                ),
            )
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        if not submitted:
            attempts = min(self.workflow_config.max_attempts, 2)
            raise RuntimeError(
                f"{self.agent_name} did not submit {task_file} after {attempts} attempts."
            )
