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
from fore_rsi.utils.prompt_renderer import merge_prompts
from fore_rsi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from fore_rsi.workflow_runtimes.knowledge_base import record_knowledge_entry
from fore_rsi.workflow_runtimes.workgroup import Workgroup

from .tools import (
    NextAction,
    report_no_viable_direction,
    submit_exploration_item,
    submit_exploration_update,
    submit_next_action,
    submit_reference_adoption,
)

if TYPE_CHECKING:
    from ...reference_adoption import ReferenceAdoptionPlan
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
        self.workspaces_directory = workflow.workspaces_directory
        self.drafts_directory = workflow.workflow_runtime_directory / "drafts"
        self.current_exploration_item_id: str | None = None
        self.required_parent_exploration_id: str | None = None
        self.reported_no_viable_direction = False
        self.submission_path: Path | None = None
        self.submitted_parent_entries: dict[str, str] = {}
        self.next_action: tuple[NextAction, str, bool] | None = None
        self.staged_reference_adoption: ReferenceAdoptionPlan | None = None
        tools: list[AgentTool] = [
            submit_exploration_item,
            report_no_viable_direction,
            submit_exploration_update,
            submit_next_action,
        ]
        if workflow.reference_sessions:
            tools.append(submit_reference_adoption)
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            tools=[
                *(register_agent_tool(tool, explorer=self) for tool in tools),
                register_agent_tool(record_knowledge_entry, knowledge_base=workflow.knowledge_base),
            ],
        )
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "explorer/system.j2",
                    {
                        "exploration_database": workflow.exploration_pool.database_path.resolve(),
                        "shared_cache": workflow.shared_cache,
                    },
                ),
            ]
        )

    # ------------------------------------------------------------------
    # Seed initialization and per-round exploration steps
    # ------------------------------------------------------------------

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute Explorer turns to `current_exploration_item_id` when bound to a node."""
        return (self.current_exploration_item_id,) if self.current_exploration_item_id is not None else ()

    async def study_framework(self, task_file: Path) -> None:
        """Study the task requirements and repository architecture in the seed conversation before forking.

        Called once on the seed Explorer by `ExplorationSubflow.initialize_explorers`.
        """
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt("common/user.j2"),
                self.workflow.render_role_prompt(
                    "explorer/study_framework.j2",
                    {
                        "task_file": task_file,
                        "shared_cache": self.workflow.shared_cache,
                    },
                ),
            ]
        )
        await self.run_unstructured_turn(prompt, step="study_framework")

    async def prepare_baseline(
        self,
        *,
        allow_reference_adoption: bool = True,
        feedback: str | None = None,
    ) -> None:
        """Prepare the starting `#0` checkout or stage compatible `--reference` nodes for review.

        Called on the seed Explorer by `ExplorationSubflow.initialize_empty_pool`.
        """
        self.workspaces_directory.mkdir(parents=True, exist_ok=True)
        self.staged_reference_adoption = None
        can_adopt = allow_reference_adoption and bool(self.workflow.reference_sessions)
        alternatives = (submit_reference_adoption,) if can_adopt else ()
        if not await self.request_step(
            "prepare_baseline",
            submit_exploration_item,
            *alternatives,
            can_adopt_references=can_adopt,
            adoption_tool=submit_reference_adoption.__name__,
            feedback=feedback,
        ):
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
        self.reported_no_viable_direction = False
        if await self.request_step(
            "select_direction", submit_exploration_item, report_no_viable_direction,
            exploration_item_id=required_parent_exploration_id, feedback=feedback,
        ):
            return self.current_exploration_item_id
        return None

    async def explore_item(self, exploration_item_id: str, feedback: str | None) -> bool:
        """Implement or revise `exploration_item_id` and submit its update draft for review.

        Called by `ExplorationSubflow.implement_and_review_item`; populates
        `self.submitted_parent_entries` for deferred parent attribution upon Checker approval.
        """
        self.current_exploration_item_id = exploration_item_id
        self.submitted_parent_entries = {}
        path = self.drafts_directory / f"item-{exploration_item_id}-update.json"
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
        path = self.drafts_directory / f"item-{exploration_item_id}-conclusion.json"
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
        """Prepare `submission_path` under `runtime/workflow/drafts/`, render prompt, and await submission.

        Step execution flow:
            clear stale `submission_path` --> render prompt with task, cache, pool item & draft path
                --> `request_submission` (keeps draft file intact across validation retries)
                --> unlink consumed draft on success & clear `self.submission_path` on exit
        """
        name = tool.__name__
        if submission_path is None:
            submission_path = (
                self.drafts_directory
                / f"{self.workgroup.workgroup_name}-{self.agent_name}-proposal.json"
            )
        submission_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        submission_path = submission_path.resolve()
        submission_path.unlink(missing_ok=True)
        await self.workflow.ensure_fresh_report()
        exploration_pool = self.workflow.exploration_pool
        context.update(
            task_file=self.workflow.task.current_revision_file,
            workspaces_directory=self.workspaces_directory,
            shared_cache=self.workflow.shared_cache,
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
        prompt = self.workflow.render_role_prompt(f"explorer/{step}.j2", context)
        choices = [name, *(alternative.__name__ for alternative in alternatives)]
        expected = ExpectedToolCalls(step=step, tools=frozenset(choices), require_all=False)
        self.submission_path = submission_path
        submitted = False
        if not alternatives:
            retry_note = f"Write or correct `{submission_path}` for the same step and call `{name}` again."
        elif step == "select_direction":
            retry_note = (
                f"Write or correct `{submission_path}` for the same step and call `{name}` again. "
                f"If no viable direction remains, call `{choices[1]}` instead."
            )
        else:
            choice_list = ", ".join(f"`{choice}`" for choice in choices)
            retry_note = (
                f"Write or correct `{submission_path}` for the chosen option and call one of: {choice_list}."
            )
        try:
            submitted = await self.request_submission(
                prompt,
                expected,
                retry_prompt=retry_note,
            )
            return submitted
        finally:
            self.submission_path = None
            if submitted:
                submission_path.unlink(missing_ok=True)
