# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""User-facing Coordinator role for the built-in `default` RSI workflow.

`CoordinatorAgent` runs as the workflow's entry agent in the global workgroup, translating
startup `--task` files and interactive user instructions into versioned `TaskSubmission`
declarations and relaying external experiment reports or resource-cleanup confirmations.
"""

from typing import TYPE_CHECKING

from fore_rsi.agent_runtimes.tool_mcp import register_agent_tool
from fore_rsi.config import AgentConfig
from fore_rsi.rsi_workflows.default import PROMPTS_DIR
from fore_rsi.utils.prompt_renderer import merge_prompts, render_prompt
from fore_rsi.workflow_runtimes.base_agent import (
    BaseAgent,
    ExpectedToolCalls,
    first_recoverable_fault,
)
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from .tools import (
    confirm_experiment_cleanup,
    relay_experiment_result,
    request_exploration_direction,
    resume_workflow,
    stop_workflow,
    submit_task,
)

if TYPE_CHECKING:
    from ...workflow import DefaultWorkflow


class CoordinatorAgent(BaseAgent):
    """Primary user-facing agent that publishes task revisions and relays operator actions.

    Interaction flows:
        [with `--task FILE`]  --> `receive_task()` prompts `parse_task.j2` --> `submit_task` --> revision 1
        [interactive session] --> user chats in Coordinator pane          --> `submit_task` --> revision 1..N
        [mid-run steering]    --> `request_exploration_direction` / `relay_experiment_result` / `confirm_experiment_cleanup`
    """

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
        """Bind Coordinator MCP tools to `workflow` and render its system prompt."""
        self.workflow = workflow
        self.task = workflow.task
        tools = [
            register_agent_tool(tool, workflow=workflow)
            for tool in (
                submit_task,
                resume_workflow,
                stop_workflow,
                request_exploration_direction,
                relay_experiment_result,
                confirm_experiment_cleanup,
            )
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                render_prompt(PROMPTS_DIR / "common/system.j2"),
                render_prompt(
                    PROMPTS_DIR / "coordinator/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    async def receive_task(self) -> None:
        """Parse and publish the startup `--task` file when configured; no-op in pure chat sessions.

        Launched as a background task by `DefaultWorkflow.run_workflow`.

        Startup task flow:
            `--task` omitted  --> return immediately (user drives Coordinator interactively)
            `--task` supplied --> render `parse_task.j2` --> `request_submission(submit_task)`
                +-- submitted --> `Task.publish_task` wakes `DefaultWorkflow` to launch subflows
                +-- exhausted --> raise `RuntimeError` to fail session startup cleanly
        """
        task_file = self.workflow_config.task
        if task_file is None or self.task.current_task is not None:
            return
        if self.workflow.standby:
            await self.workflow.wait_until_active()
            if self.task.current_task is not None:
                return
        prompt = merge_prompts(
            [
                render_prompt(PROMPTS_DIR / "common/user.j2"),
                render_prompt(
                    PROMPTS_DIR / "coordinator/parse_task.j2",
                    {"startup_task_file": str(task_file)},
                ),
            ]
        )
        try:
            submitted = await self.request_submission(prompt, self.parse_task_tools)
        except BaseException as error:
            if first_recoverable_fault(error) is not None:
                self.workflow.shutting_down = True
            raise
        if not submitted:
            raise RuntimeError(
                f"{self.agent_name} did not submit {task_file} after {self.workflow_config.max_attempts} attempts."
            )
