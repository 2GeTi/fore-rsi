# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Checker role gating direction proposals, implementations, progress claims, and task stops.

Each Explorer workgroup has its own dedicated `CheckerAgent` so reviews inspect concrete
code, artifacts, and `exploration_record.md` entries independently of the Explorer's conversation.
"""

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
    """Independent workgroup reviewer for Explorer proposals, implementations, and conclusions.

    Review gates driven by `ExplorationSubflow`:
        `review_direction`   --> `submit_direction_check`   (approve/reject proposed direction)
        `review_exploration` --> `submit_exploration_check` (approve/rework/retire implementation)
        `review_progress`    --> `submit_progress_check`    (verify new finding before next round)
        `review_finish`      --> `submit_finish_check`      (approve/reject workgroup completion)

    Two-phase task-stop protocol:
        MCP tool receives `task_stop` --> `submit_task_stop()` validates & logs evidence on item
            --> `ExplorationSubflow` persists branch status --> `apply_task_stop()` latches `Task`
    """

    role_name = "Checker"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "DefaultWorkflow",
    ) -> None:
        """Bind Checker review MCP tools to `self` and configure workgroup-scoped instructions."""
        self.workflow = workflow
        self.direction_check: tuple[bool, str] | None = None
        self.finish_check: FinishCheck | None = None
        self.exploration_check: ExplorationCheck | None = None
        self.progress_check: tuple[bool, str] | None = None
        self.current_review: tuple[TaskRevision, str] | None = None
        self.pending_task_stop: tuple[TaskRevision, TaskStopConfirmation] | None = None
        tools = [
            register_agent_tool(tool, checker=self)
            for tool in (
                submit_direction_check,
                submit_exploration_check,
                submit_progress_check,
                submit_finish_check,
            )
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts([
            render_prompt(PROMPTS_DIR / "common/system.j2"),
            render_prompt(PROMPTS_DIR / "checker/system.j2", {
                "workgroup_name": workgroup.workgroup_name,
                "exploration_database": workflow.exploration_pool.database_path.resolve(),
            }),
        ])

    # ------------------------------------------------------------------
    # ExplorationSubflow review entry points
    # ------------------------------------------------------------------

    async def review_direction(self, exploration_item_id: str) -> tuple[bool, str] | None:
        """Review `exploration_item_id`'s pending proposal and return `(approved, reason)` or `None`.

        Called by `ExplorationSubflow.select_direction`.
        """
        if await self.request_review("check_direction", submit_direction_check, exploration_item_id):
            return self.direction_check
        return None

    async def review_exploration(self, exploration_item_id: str) -> ExplorationCheck | None:
        """Review `exploration_item_id`'s implementation and experiment plan; return `ExplorationCheck`.

        Called by `ExplorationSubflow.implement_and_review_item`.
        """
        submitted = await self.request_review("check_exploration", submit_exploration_check, exploration_item_id)
        return self.exploration_check if submitted else None

    async def review_progress(
        self, exploration_item_id: str, conclusion: str,
    ) -> tuple[bool, str] | None:
        """Verify whether `exploration_item_id` contributed new evidence before opening another round.

        Called by `ExplorationSubflow.review_continuation`; returns `(made_progress, reason)`.
        """
        submitted = await self.request_review(
            "check_progress", submit_progress_check, exploration_item_id, conclusion=conclusion,
        )
        return self.progress_check if submitted else None

    async def review_finish(
        self, exploration_item_id: str, reason: str, *, attempts_left: int,
    ) -> FinishCheck | None:
        """Review an Explorer's request to finish its branch within `attempts_left` remaining turns.

        Called by `ExplorationSubflow.conclude_item`.
        """
        submitted = await self.request_review(
            "check_finish", submit_finish_check, exploration_item_id, reason=reason, attempts_left=attempts_left,
        )
        return self.finish_check if submitted else None

    # ------------------------------------------------------------------
    # Whole-task stop staging and shared review turn runner
    # ------------------------------------------------------------------

    def submit_task_stop(self, confirmation: TaskStopConfirmation) -> None:
        """Validate `confirmation.condition` against the reviewed task revision and stage it for `apply_task_stop`.

        Called inside Checker MCP tools (`submit_exploration_check`, `submit_progress_check`,
        `submit_finish_check`) before the native review turn settles.
        """
        assert self.current_review is not None
        revision, exploration_item_id = self.current_review
        if confirmation.condition not in revision.task_submission.constraints.stop_conditions:
            raise ToolError("task_stop.condition must match a declared whole-task stop condition verbatim.")
        item = self.workflow.exploration_pool.get(exploration_item_id)
        if exploration_item_id != "0" and (
            (item.experiment_result is not None and item.experiment_tier != "full")
            or (
                item.experiment_result is None
                and (bool(item.prior_experiment_tiers) or bool(item.experiment_commands))
            )
        ):
            stage_label = (
                item.experiment_tier
                if item.experiment_result is not None or item.experiment_commands
                else item.prior_experiment_tiers[-1]
            )
            raise ToolError(
                f"Whole-task stop conditions cannot be confirmed from an unmeasured or {stage_label!r} "
                "screening stage; complete 'full' evaluation first."
            )
        self.workflow.exploration_pool.append_record(exploration_item_id, (
            f"\n**Task stop condition reviewed (revision {revision.revision_number}):** {confirmation.condition}\n\n"
            f"{confirmation.reason}\n"
        ))
        self.pending_task_stop = revision, confirmation

    def apply_task_stop(self) -> bool:
        """Commit any staged `pending_task_stop` to `workflow.task` after branch state is persisted.

        Called by `ExplorationSubflow` right after updating the item's `mature`/`retired`
        status so `DefaultWorkflow.finalize_progress` never overwrites the triggering item.
        """
        if self.pending_task_stop is None:
            return False
        revision, confirmation = self.pending_task_stop
        self.pending_task_stop = None
        return self.workflow.task.confirm_stop_condition(revision, confirmation.condition, confirmation.reason)

    async def request_review(
        self,
        step: str,
        tool: AgentTool,
        exploration_item_id: str,
        *,
        attempts_left: int | None = None,
        **context: object,
    ) -> bool:
        """Render `checker/<step>.j2` with the active task and item metadata, then collect `tool`'s verdict.

        Review turn lifecycle:
            snapshot `(current_task, exploration_item_id)` in `self.current_review`
                --> render prompt & `request_submission(tool)`
                --> clear `current_review` (and discard `pending_task_stop` if turn failed)
        """
        revision = self.workflow.task.current_task
        assert revision is not None  # Exploration starts only after revision 1 is published.
        exploration_pool = self.workflow.exploration_pool
        exploration_item = exploration_pool.get(exploration_item_id)
        name = tool.__name__
        context.update(
            exploration_item=exploration_item.model_dump_json(include={
                "exploration_id", "name", "description", "parent_exploration_ids", "code_workspace_path",
                "experiment_commands", "experiment_tier", "prior_experiment_tiers",
                "required_units", "target_metrics", "experiment_summary",
            }, exclude_none=True),
            exploration_record_path=exploration_pool.exploration_record_path(
                exploration_item_id, name=exploration_item.name,
            ),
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
                prompt,
                expected,
                max_attempts=attempts_left,
                retry_prompt=f"Continue the same review and submit your decision with `{name}` using the evidence gathered.",
            )
            return submitted
        finally:
            self.current_review = None
            if not submitted:
                self.pending_task_stop = None
