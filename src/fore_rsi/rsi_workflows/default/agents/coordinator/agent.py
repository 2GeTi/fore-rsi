# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""User-facing Coordinator role for the built-in `default` RSI workflow.

`CoordinatorAgent` runs as the workflow's entry agent in the global workgroup, translating
startup `--task` files and interactive user instructions into versioned `TaskSubmission`
declarations and relaying operator commands or external experiment results.
"""

from typing import TYPE_CHECKING

from fore_rsi.agent_runtimes.tool_mcp import register_agent_tool
from fore_rsi.config import AgentConfig
from fore_rsi.utils.prompt_renderer import merge_prompts
from fore_rsi.workflow_runtimes.base_agent import (
    BaseAgent,
    ExpectedToolCalls,
    first_recoverable_fault,
)
from fore_rsi.workflow_runtimes.exploration_pool import query_explorations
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
        [user steering]       --> `request_exploration_direction` / `resume_workflow` / `stop_workflow`
        [external operator]   --> `relay_experiment_result` / `confirm_experiment_cleanup`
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
            *(
                register_agent_tool(tool, workflow=workflow)
                for tool in (
                    submit_task,
                    resume_workflow,
                    stop_workflow,
                    request_exploration_direction,
                    relay_experiment_result,
                    confirm_experiment_cleanup,
                )
            ),
            register_agent_tool(query_explorations, exploration_pool=workflow.exploration_pool),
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
        """Parse `--task` once when configured; subsequent Coordinator turns are strictly user-driven.

        Launched as a background task by `DefaultWorkflow.run_workflow`.

        Startup intake flow:
            `--task` omitted or revision 1 already accepted --> return immediately
            `--task` supplied --> [await standby activation] --> `parse_task.j2` --> `submit_task`
        """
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
                    "`submit_task` now to register the task without repeating prior reads."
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
