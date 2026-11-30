# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Explorer role driving baseline preparation, direction proposals, implementation, and conclusions.

The initial `workgroup-1` `ExplorerAgent` studies the framework, registers baseline `#0`,
captures a `ForkSnapshot` for parallel sibling workgroups, and concludes `#0`'s baseline
measurement before continuing into normal candidate rounds in its own pane.
"""

from pathlib import Path
from typing import TYPE_CHECKING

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
    EXPLORATION_CONCLUSION_FILENAME,
    EXPLORATION_UPDATE_FILENAME,
    NextAction,
    report_no_viable_direction,
    submit_exploration_item,
    submit_exploration_update,
    submit_next_action,
)

if TYPE_CHECKING:
    from ...workflow import DefaultWorkflow


class ExplorerAgent(BaseAgent):
    """Own one Explorer conversation; `ExplorationPool` and `ExplorationSubflow` own durable items.

    Step progression across baseline and forked sessions:
        [workgroup-1]   `study_framework` --> `prepare_baseline` (`#0`) --> `snapshot_fork_source`
                            --> [optional `#0` measurement & `conclude_exploration`] --> candidate rounds
        [forked groups] `propose_direction` --> `explore_item` --> [experiment] --> `conclude_exploration`
    """

    role_name = "Explorer"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "DefaultWorkflow",
    ) -> None:
        """Bind Explorer MCP tools to `self` so forked members never mutate the seed's state."""
        self.workflow = workflow
        self.code_directory = (workflow.session_directory / "code").resolve()
        self.current_exploration_item_id: str | None = None
        self.required_parent_exploration_id: str | None = None
        self.submission_path: Path | None = None
        self.submitted_parent_entries: dict[str, str] = {}
        self.next_action: tuple[NextAction, str, bool] | None = None
        tools = (
            submit_exploration_item,
            report_no_viable_direction,
            submit_exploration_update,
            submit_next_action,
        )
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            tools=[register_agent_tool(tool, explorer=self) for tool in tools],
        )
        self.system_prompt = merge_prompts(
            [
                render_prompt(PROMPTS_DIR / "common/system.j2"),
                render_prompt(
                    PROMPTS_DIR / "explorer/system.j2",
                    {
                        "exploration_database": workflow.exploration_pool.database_path.resolve(),
                    },
                ),
            ]
        )

    # ------------------------------------------------------------------
    # Seed initialization and per-round exploration steps
    # ------------------------------------------------------------------

    async def study_framework(self, task_file: Path) -> None:
        """Study the task requirements and repository architecture in the seed conversation before forking.

        Called once on the seed Explorer by `ExplorationSubflow.initialize_explorers`.
        """
        prompt = merge_prompts(
            [
                render_prompt(PROMPTS_DIR / "common/user.j2"),
                render_prompt(PROMPTS_DIR / "explorer/study_framework.j2", {"task_file": task_file}),
            ]
        )
        await self.send_message(prompt)
        await self.wait_for_settle()

    async def prepare_baseline(self) -> None:
        """Prepare the shared baseline checkout under `<session>/code/` and register item `#0`.

        Called once on the seed Explorer by `ExplorationSubflow.initialize_explorers`.
        """
        self.code_directory.mkdir(parents=True, exist_ok=True)
        if not await self.request_step("prepare_baseline", submit_exploration_item):
            raise RuntimeError(f"{self.agent_name} did not register the baseline.")

    async def propose_direction(
        self, feedback: str | None, required_parent_exploration_id: str | None,
    ) -> str | None:
        """Propose a candidate direction and return its registered item ID, or `None` if none remains.

        Called under `direction_selection_lock` by `ExplorationSubflow.select_direction`:
            prompt `select_direction.j2`
                +-- calls `submit_exploration_item`      --> returns `current_exploration_item_id`
                +-- calls `report_no_viable_direction`   --> returns `None`
                +-- attempts exhausted without tool call --> returns `None`
        """
        self.current_exploration_item_id = None
        self.required_parent_exploration_id = required_parent_exploration_id
        if await self.request_step(
            "select_direction", submit_exploration_item, report_no_viable_direction,
            exploration_item_id=required_parent_exploration_id, feedback=feedback,
        ):
            return self.current_exploration_item_id
        return None

    async def explore_item(self, exploration_item_id: str, feedback: str | None) -> bool:
        """Implement or revise `exploration_item_id` and submit `exploration_update.json` for review.

        Called by `ExplorationSubflow.implement_and_review_item`; populates
        `self.submitted_parent_entries` for deferred parent attribution upon Checker approval.
        """
        self.current_exploration_item_id = exploration_item_id
        self.submitted_parent_entries = {}
        path = self.workflow.exploration_pool.item_file(exploration_item_id, EXPLORATION_UPDATE_FILENAME)
        ancestors = sorted(
            self.workflow.exploration_pool.ancestor_ids(exploration_item_id),
            key=lambda key: (0, int(key)) if key.isdecimal() else (1, key),
        )
        return await self.request_step(
            "exploration", submit_exploration_update, submission_path=path,
            feedback=feedback, exploration_item_id=exploration_item_id, ancestor_ids=ancestors,
        )

    async def conclude_exploration(
        self, exploration_item_id: str, feedback: str | None
    ) -> tuple[NextAction, str, bool] | None:
        """Analyze `exploration_item_id`'s evidence and submit `(action, analysis_summary, publish)`.

        Called by `ExplorationSubflow.conclude_item`. Re-binds `current_exploration_item_id`
        explicitly because a group resuming after a quota pause may have recreated its Explorer.
        """
        self.current_exploration_item_id = exploration_item_id
        self.next_action = None
        path = self.workflow.exploration_pool.item_file(exploration_item_id, EXPLORATION_CONCLUSION_FILENAME)
        if await self.request_step(
            "conclude_exploration", submit_next_action, submission_path=path,
            exploration_item_id=exploration_item_id, feedback=feedback,
        ):
            return self.next_action
        return None

    # ------------------------------------------------------------------
    # Shared JSON-draft + MCP submission step runner
    # ------------------------------------------------------------------

    async def request_step(
        self,
        step: str,
        tool: AgentTool,
        *alternatives: AgentTool,
        exploration_item_id: str | None = None,
        submission_path: Path | None = None,
        **context: object,
    ) -> bool:
        """Prepare `submission_path`, render `explorer/<step>.j2`, and await a valid MCP submission.

        Step execution flow:
            clear stale `submission_path` --> render prompt with task, pool item & draft path
                --> `request_submission` (keeps draft file intact across validation retries)
                --> clear `self.submission_path` on exit
        """
        name = tool.__name__
        if submission_path is None:
            path = self.agent_runtime.get_agent_file_path(".exploration_proposal.json")
            submission_path = path.parent.resolve() / path.name
        submission_path.unlink(missing_ok=True)
        exploration_pool = self.workflow.exploration_pool
        context.update(
            task_file=self.workflow.task.current_revision_file,
            code_directory=self.code_directory,
            tool=name,
            submission_path=submission_path,
            comparison_catalog=exploration_pool.comparison_catalog(),
        )
        if exploration_item_id is not None:
            exploration_item = exploration_pool.get(exploration_item_id)
            context.update(
                exploration_item=exploration_item,
                exploration_record_path=exploration_pool.exploration_record_path(
                    exploration_item_id, name=exploration_item.name,
                ),
            )
        prompt = render_prompt(PROMPTS_DIR / "explorer" / f"{step}.j2", context)
        choices = [name, *(alternative.__name__ for alternative in alternatives)]
        expected = ExpectedToolCalls(step=step, tools=frozenset(choices), require_all=False)
        self.submission_path = submission_path
        try:
            return await self.request_submission(
                prompt,
                expected,
                retry_prompt=(
                    f"Write or correct `{submission_path}` for the same step and call `{name}` again."
                    + (f" If no viable direction remains, call `{choices[1]}` instead." if alternatives else "")
                ),
            )
        finally:
            self.submission_path = None
