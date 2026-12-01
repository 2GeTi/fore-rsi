# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""User-facing Coordinator role for the built-in `default` RSI workflow.

`CoordinatorAgent` runs as the workflow's entry agent in the global workgroup, translating
startup `--task` files and interactive user instructions into versioned `TaskSubmission`
declarations and relaying external experiment reports or resource-cleanup confirmations.
"""

import asyncio
from typing import TYPE_CHECKING

from fore_rsi.agent_runtimes.tool_mcp import register_agent_tool
from fore_rsi.config import AgentConfig
from fore_rsi.utils.prompt_renderer import merge_prompts
from fore_rsi.workflow_runtimes.base_agent import (
    AgentState,
    AgentTransientTurnError,
    BaseAgent,
    ExpectedToolCalls,
    InboxMessage,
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
        self.peer_inbox_ready = asyncio.Event()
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
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "coordinator/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    async def receive_task(self) -> None:
        """Parse `--task` when configured, then process teammate escalations while the run is active.

        Launched as a background task by `DefaultWorkflow.run_workflow`.

        Coordinator loop:
            `--task` supplied --> render `parse_task.j2` --> `request_submission(submit_task)`
            wait until workflow active & revision 1 published
                --> `serve_team_inbox()`: wake on peer messages (e.g. Watchdog / Experimenter escalations)
                    and execute authorized Coordinator actions (`request_exploration_direction`,
                    `confirm_experiment_cleanup`, or `send_team_message`)
        """
        task_file = self.workflow_config.task
        if task_file is not None and self.task.current_task is None:
            if self.workflow.standby:
                await self.workflow.wait_until_active()
            if not self.workflow.shutting_down and self.task.current_task is None:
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

        await self.workflow.wait_until_active()
        if self.workflow.shutting_down or await self.task.wait_for_revision() is None:
            return
        await self.serve_team_inbox()

    async def serve_team_inbox(self) -> None:
        """Wake the Coordinator only when teammates queue actionable escalations."""
        prompt = (
            "Handle the unread teammate message(s) above within the active task's authorized boundaries: "
            "if a teammate or Watchdog identified a high-value synthesis or investigation to queue, call "
            "`request_exploration_direction`; if a teammate provided verified evidence clearing a "
            "`cleanup_pending` hold, call `confirm_experiment_cleanup`; and reply via `send_team_message` "
            "when `request_reply` is true. Do not change user-declared goals, stop conditions, or resource "
            "limits without user instructions."
        )
        while not self.workflow.shutting_down and not self.task.should_stop:
            self.peer_inbox_ready.clear()
            self.inbox[:] = [
                entry for entry in self.inbox if self.is_actionable_inbox_entry(entry)
            ]
            if not self.inbox:
                await self.peer_inbox_ready.wait()
                continue
            if self.state == AgentState.PAUSED:
                await asyncio.sleep(1.0)
                continue
            try:
                await self.run_unstructured_turn(prompt, step="handle_team_inbox")
            except AgentTransientTurnError:
                await asyncio.sleep(5.0)
            except BaseException as error:
                if first_recoverable_fault(error) is not None:
                    self.workflow.shutting_down = True
                raise

    def is_actionable_inbox_entry(self, entry: InboxMessage) -> bool:
        """Return whether `entry` warrants waking the user-facing Coordinator conversation pane.

        Drops internal `"workflow"` revision echoes and passive (`request_reply=False`) status
        broadcasts from non-Watchdog teammates unless an item has `cleanup_pending=True`.
        """
        sender = entry["sender"]
        if sender == "workflow":
            return False
        if entry["request_reply"] or sender.startswith("watchdog/"):
            return True
        return any(item.cleanup_pending for item in self.workflow.exploration_pool.list())

    def on_inbox_message(self, *, sender: BaseAgent | None, request_reply: bool) -> None:
        """Wake `serve_team_inbox` whenever a message arrives so it can filter or handle it."""
        self.peer_inbox_ready.set()
