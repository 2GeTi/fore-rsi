# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Review proposed directions, experiment handoffs and requests to finish a workgroup."""

from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from fore_rsi.agent_runtimes.tool_mcp import (
    AgentTool,
    register_agent_tool,
)
from fore_rsi.config import AgentConfig
from fore_rsi.rsi_workflows.default import PROMPTS_DIR
from fore_rsi.utils.prompt_renderer import merge_prompts, render_prompt
from fore_rsi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from .tools import (
    ExplorationCheck,
    FinishCheck,
    TaskStopConfirmation,
    submit_direction_check,
    submit_exploration_check,
    submit_finish_check,
    submit_progress_check,
)

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.task import TaskRevision

    from ...workflow import DefaultWorkflow


class CheckerAgent(BaseAgent):
    """Return a decision and its evidence to the exploration step that requested the review."""

    role_name = "Checker"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "DefaultWorkflow",
    ) -> None:
        """Bind the review tools and give this Checker read access to the exploration records."""
        self.workflow = workflow
        self.direction_check: tuple[bool, str] | None = None
        self.finish_check: FinishCheck | None = None
        self.exploration_check: ExplorationCheck | None = None
        self.progress_check: tuple[bool, str] | None = None
        self.current_review: tuple[TaskRevision, str] | None = None
        self.pending_task_stop: tuple[TaskRevision, TaskStopConfirmation] | None = None
        tools = [register_agent_tool(tool, checker=self) for tool in (
            submit_direction_check, submit_exploration_check, submit_progress_check, submit_finish_check,
        )]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts([
            render_prompt(PROMPTS_DIR / "common/system.j2"),
            render_prompt(PROMPTS_DIR / "checker/system.j2", {
                "workgroup_name": workgroup.workgroup_name,
                "exploration_database": workflow.exploration_pool.database_path.resolve(),
            }),
        ])

    async def review_direction(self, exploration_item_id: str) -> tuple[bool, str] | None:
        """Review the pending item's proposal and bind the decision tool to that same ID."""
        if await self.request_review("check_direction", submit_direction_check, exploration_item_id):
            return self.direction_check
        return None

    async def review_exploration(self, exploration_item_id: str) -> ExplorationCheck | None:
        """Review the implementation and whether a measurement is needed for its stated claim."""
        submitted = await self.request_review("check_exploration", submit_exploration_check, exploration_item_id)
        return self.exploration_check if submitted else None

    async def review_progress(
        self, exploration_item_id: str, conclusion: str,
    ) -> tuple[bool, str] | None:
        """Independently check the completed item's contribution before opening a new round."""
        submitted = await self.request_review(
            "check_progress", submit_progress_check, exploration_item_id, conclusion=conclusion,
        )
        return self.progress_check if submitted else None

    async def review_finish(self, exploration_item_id: str, reason: str, *, attempts_left: int) -> FinishCheck | None:
        """Return the settled finish decision within the workgroup's remaining review budget."""
        submitted = await self.request_review(
            "check_finish", submit_finish_check, exploration_item_id, reason=reason, attempts_left=attempts_left,
        )
        return self.finish_check if submitted else None

    def submit_task_stop(self, confirmation: TaskStopConfirmation) -> None:
        """Bind the condition and cited evidence to the task revision in this Checker prompt."""
        assert self.current_review is not None
        revision, exploration_item_id = self.current_review
        if confirmation.condition not in revision.task_submission.constraints.stop_conditions:
            raise ToolError("task_stop.condition must match a declared whole-task stop condition verbatim.")
        self.workflow.exploration_pool.append_record(exploration_item_id, (
            f"\n**Task stop condition reviewed (revision {revision.revision_number}):** {confirmation.condition}\n\n"
            f"{confirmation.reason}\n"
        ))
        self.pending_task_stop = revision, confirmation

    def apply_task_stop(self) -> bool:
        """Apply a settled confirmation after the requesting branch persists its review outcome."""
        if self.pending_task_stop is None:
            return False
        revision, confirmation = self.pending_task_stop
        self.pending_task_stop = None
        return self.workflow.task.confirm_stop_condition(revision, confirmation.condition, confirmation.reason)

    async def request_review(
        self, step: str, tool: AgentTool, exploration_item_id: str, *, attempts_left: int | None = None, **context: object,
    ) -> bool:
        """Present the current task, item and record together, then collect the decision for this review."""
        revision = self.workflow.task.current_task
        assert revision is not None  # The workflow starts exploration after the first task submission.
        exploration_pool = self.workflow.exploration_pool
        exploration_item = exploration_pool.get(exploration_item_id)
        name = tool.__name__
        context.update(
            exploration_item=exploration_item.model_dump_json(include={
                "exploration_id", "name", "description", "parent_exploration_ids", "code_workspace_path",
                "experiment_commands", "experiment_summary",
            }, exclude_none=True),
            exploration_record_path=exploration_pool.exploration_record_path(exploration_item_id, name=exploration_item.name),
            stop_conditions=revision.task_submission.constraints.stop_conditions,
            tool=name,
        )
        prompt = merge_prompts([
            render_prompt(PROMPTS_DIR / "common/user.j2"),
            f"Current task: {revision.revision_file_path.resolve()}",
            render_prompt(PROMPTS_DIR / "checker" / f"{step}.j2", context),
        ])
        expected = ExpectedToolCalls(step=step, tools=frozenset({name}))
        self.pending_task_stop = None
        self.current_review = revision, exploration_item_id
        submitted = False
        try:
            submitted = await self.request_submission(
                prompt, expected, max_attempts=attempts_left,
                retry_prompt=f"Continue the same review and submit your decision with `{name}` using the evidence gathered.",
            )
            return submitted
        finally:
            self.current_review = None
            if not submitted:
                self.pending_task_stop = None
