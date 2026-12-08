# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Explorer role driving baseline preparation, direction proposals, implementation, and conclusions.

When `shared/target_profile.md` is not yet on disk, `explorer-1` in `explorers` distills a reusable
target profile once before registering baseline `#0` (or adopting `--reference` nodes); each new
exploration node starts from a clean zero-context conversation, keeps one coherent session within
that node's coding loop, consults `frontier_brief.md`, `shared/`, and `knowledge_base/` via native
file tools, writes Markdown notes to `.md` draft files, and submits typed metadata via MCP tools.
"""

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import (
    AgentTool,
    register_agent_tool,
)
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
)
from forersi.workflow_runtimes.knowledge_base import record_knowledge_entry
from forersi.workflow_runtimes.workgroup import Workgroup

from ...workspaces import read_bounded_markdown, summarize_workspace_diff
from .tools import (
    ConclusionDecision,
    report_no_viable_direction,
    submit_exploration_item,
    submit_exploration_update,
    submit_next_action,
    submit_reference_adoption,
)

if TYPE_CHECKING:
    from ...checkpoint import EvaluationMode
    from ...reference_adoption import ReferenceAdoptionPlan
    from ...workflow import DefaultWorkflow


class ExplorerAgent(BaseAgent):
    """Own one Explorer conversation in `explorers`; `ExplorationPool` and `ExplorationSubflow` own items.

    Step progression across per-node Explorer sessions:
        [explorer-1] `study_framework` (when `target_profile.md` absent) --> `prepare_baseline` (`#0`)
                         --> [optional `#0` measurement & `conclude_exploration`] --> candidate rounds
        [explorer-k] `propose_direction` --> `explore_item` --> [async GPU queue] --> `conclude_exploration`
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
        """Bind Explorer MCP tools to `self` and configure pool-scoped system instructions."""
        self.workflow = workflow
        self.workspaces_directory = workflow.workspaces_directory
        self.drafts_directory = workflow.workflow_runtime_directory / "drafts"
        self.current_exploration_item_id: str | None = None
        self.required_parent_exploration_id: str | None = None
        self.reported_no_viable_direction = False
        self.record_draft_path: Path | None = None
        self.spec_draft_path: Path | None = None
        self.submitted_evaluation_mode: EvaluationMode | None = None
        self.next_action: ConclusionDecision | None = None
        self.staged_reference_adoption: ReferenceAdoptionPlan | None = None
        self.warm_node_session = False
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
    # Target-profile bootstrap and per-round exploration steps
    # ------------------------------------------------------------------

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute Explorer turns to `current_exploration_item_id` when bound to a node."""
        return (self.current_exploration_item_id,) if self.current_exploration_item_id is not None else ()

    async def study_framework(self, task_file: Path) -> None:
        """Distill task invariants, repository architecture, and hot paths into `shared/target_profile.md`.

        Called once by `ExplorationSubflow.ensure_target_profile` only when `target_profile.md`
        does not yet exist on disk.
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
        if not self.workflow.has_target_profile() and not self.workflow.task.should_stop:
            await self.run_unstructured_turn(
                f"Write the distilled codebase and target profile directly to `{self.workflow.target_profile_path}` "
                "now so all Explorers, Checkers, Experimenters, and Watchdogs can consult it on demand.",
                step="study_framework",
            )

    async def prepare_baseline(
        self,
        *,
        allow_reference_adoption: bool = True,
        feedback: str | None = None,
    ) -> None:
        """Prepare the starting `#0` checkout or stage compatible `--reference` nodes for review.

        Called on the lead `Explorer` in `explorers` by `initialize_empty_pool`.
        """
        self.workspaces_directory.mkdir(parents=True, exist_ok=True)
        self.staged_reference_adoption = None
        can_adopt = allow_reference_adoption and bool(self.workflow.reference_sessions)
        alternatives = (submit_reference_adoption,) if can_adopt else ()
        prefix = f"{self.workgroup.workgroup_name}-{self.agent_name}"
        if not await self.request_step(
            "prepare_baseline",
            submit_exploration_item,
            *alternatives,
            record_draft_path=self.drafts_directory / f"{prefix}-record.md",
            spec_draft_path=self.drafts_directory / f"{prefix}-spec.md",
            can_adopt_references=can_adopt,
            adoption_tool=submit_reference_adoption.__name__,
            feedback=feedback,
        ):
            raise RuntimeError(f"{self.agent_name} did not register the baseline.")

    async def propose_direction(
        self, feedback: str | None, required_parent_exploration_id: str | None,
    ) -> str | None:
        """Propose a candidate direction and return its registered item ID, or `None` if none remains.

        Called concurrently across workgroups by `ExplorationSubflow.select_direction`:
            prompt `select_direction.j2`
                +-- writes `<wg>-<agent>-record.md` & calls `submit_exploration_item` --> item ID
                +-- calls `report_no_viable_direction`                                --> `None`
                +-- attempts exhausted without tool call                              --> `None`
        """
        self.current_exploration_item_id = None
        self.required_parent_exploration_id = required_parent_exploration_id
        self.reported_no_viable_direction = False
        prefix = f"{self.workgroup.workgroup_name}-{self.agent_name}"
        selecting_peers = (
            self.workflow.exploration.selecting_peer_names(exclude=self)
            if hasattr(self.workflow, "exploration")
            else []
        )
        explorer_lane: str | None = None
        if hasattr(self.workflow, "exploration"):
            slot_names = sorted(
                {self.agent_name, *self.workflow.exploration.slots.keys()},
                key=lambda name: (0, int(name.rsplit("-", 1)[-1]))
                if "-" in name and name.rsplit("-", 1)[-1].isdecimal()
                else (1, name),
            )
            quota = self.workflow.exploration.explorer_pool_quota()
            lane_total = max(len(slot_names), quota if isinstance(quota, int) else 0)
            if lane_total > 1 and self.agent_name in slot_names:
                explorer_lane = f"{slot_names.index(self.agent_name) + 1}/{lane_total}"
        explorer_tier = self.workflow.agent_scheduler.agent_tier(self)
        has_strong_peers = self.workflow.agent_scheduler.role_has_active_tier(
            ExplorerAgent, "strong"
        )
        slot = (
            self.workflow.exploration.slot_for_explorer(self)
            if hasattr(self.workflow, "exploration")
            else None
        )
        if await self.request_step(
            "select_direction",
            submit_exploration_item,
            report_no_viable_direction,
            record_draft_path=self.drafts_directory / f"{prefix}-record.md",
            exploration_item_id=required_parent_exploration_id,
            feedback=feedback,
            explorer_name=self.agent_name,
            explorer_lane=explorer_lane,
            explorer_tier=explorer_tier,
            has_strong_peers=has_strong_peers,
            suggested_direction_tier=(
                slot.suggested_direction_tier if slot is not None else None
            ),
            selecting_peers=selecting_peers,
            active_items=self.workflow.exploration_pool.active_items_summary(),
        ):
            return self.current_exploration_item_id
        return None

    async def explore_item(self, exploration_item_id: str, feedback: str | None) -> bool:
        """Implement or revise `exploration_item_id` and submit its `.md` notes + optional spec."""
        self.current_exploration_item_id = exploration_item_id
        self.submitted_evaluation_mode = None
        ancestors = sorted(
            self.workflow.exploration_pool.ancestor_ids(exploration_item_id),
            key=lambda key: (0, int(key)) if key.isdecimal() else (1, key),
        )
        return await self.request_step(
            "exploration",
            submit_exploration_update,
            record_draft_path=self.drafts_directory / f"item-{exploration_item_id}-record.md",
            spec_draft_path=self.drafts_directory / f"item-{exploration_item_id}-spec.md",
            feedback=feedback,
            exploration_item_id=exploration_item_id,
            ancestor_ids=ancestors,
        )

    async def conclude_exploration(
        self, exploration_item_id: str, feedback: str | None
    ) -> ConclusionDecision | None:
        """Submit `ConclusionDecision` after analyzing the item's recorded evidence.

        Called by `ExplorationSubflow.conclude_item`. Re-binds `current_exploration_item_id`
        explicitly because a group resuming after a quota pause may have recreated its Explorer.
        """
        self.current_exploration_item_id = exploration_item_id
        self.next_action = None
        if await self.request_step(
            "conclude_exploration",
            submit_next_action,
            record_draft_path=self.drafts_directory / f"item-{exploration_item_id}-conclusion.md",
            exploration_item_id=exploration_item_id,
            feedback=feedback,
        ):
            return self.next_action
        return None

    # ------------------------------------------------------------------
    # Shared Markdown-draft + MCP submission step runner
    # ------------------------------------------------------------------

    async def request_step(
        self,
        step: str,
        tool: AgentTool,
        *alternatives: AgentTool,
        record_draft_path: Path,
        spec_draft_path: Path | None = None,
        exploration_item_id: str | None = None,
        **context: object,
    ) -> bool:
        """Prepare `.md` draft paths under `runtime/workflow/drafts/`, render prompt, and await MCP call.

        Step execution flow:
            clear stale `.md` draft(s) --> render prompt with task, cache, pool item & `.md` paths
                --> `request_submission` (keeps `.md` draft files intact across validation retries)
                --> unlink consumed `.md` draft(s) on success & clear draft pointers on exit
        """
        name = tool.__name__
        self.drafts_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        record_draft_path = record_draft_path.resolve()
        record_draft_path.unlink(missing_ok=True)
        if spec_draft_path is not None:
            spec_draft_path = spec_draft_path.resolve()
            spec_draft_path.unlink(missing_ok=True)

        await self.workflow.ensure_fresh_report()
        exploration_pool = self.workflow.exploration_pool
        context.update(
            task_file=self.workflow.task.current_revision_file,
            workspaces_directory=self.workspaces_directory,
            shared_cache=self.workflow.shared_cache,
            tool=name,
            record_draft_path=record_draft_path,
            spec_draft_path=spec_draft_path,
            comparison_catalog=exploration_pool.comparison_catalog(),
        )
        if exploration_item_id is not None:
            exploration_item = exploration_pool.get(exploration_item_id)
            item_dir = exploration_pool.item_directory(
                exploration_item_id, exploration_item.name
            )
            record_path = exploration_pool.exploration_record_path(
                exploration_item_id,
                name=exploration_item.name,
            )
            prior_retries = exploration_pool.archived_attempt_count(
                exploration_item_id, name=exploration_item.name
            )
            include_prior_context = (
                step == "conclude_exploration"
                and not (self.warm_node_session and not context.get("feedback"))
            )
            record_excerpt = (
                read_bounded_markdown(record_path, max_chars=6_000)
                if include_prior_context
                else None
            )
            workspace_diff_excerpt = (
                await asyncio.to_thread(
                    summarize_workspace_diff,
                    exploration_item.code_workspace_path,
                    max_chars=4_000,
                )
                if include_prior_context and exploration_item_id != "0"
                else None
            )
            experiment_report_excerpt = (
                read_bounded_markdown(item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME, max_chars=6_000)
                if step == "conclude_exploration" and exploration_item.experiment_result is not None
                else None
            )
            context.update(
                exploration_item=exploration_item,
                exploration_record_path=record_path,
                warm_node_session=self.warm_node_session if step == "conclude_exploration" else False,
                record_excerpt=record_excerpt,
                workspace_diff_excerpt=workspace_diff_excerpt,
                experiment_report_excerpt=experiment_report_excerpt,
                prior_retries=prior_retries,
                in_node_rounds=len(exploration_item.prior_stage_durations) + prior_retries,
                node_spend=self.workflow.node_spend_telemetry(exploration_item_id),
            )
        pinned_node_id = exploration_item_id if step != "select_direction" else None
        prompt = self.workflow.render_role_prompt(
            f"explorer/{step}.j2",
            context,
            exploration_id=pinned_node_id,
        )
        choices = [name, *(alternative.__name__ for alternative in alternatives)]
        expected = ExpectedToolCalls(step=step, tools=frozenset(choices), require_all=False)
        self.record_draft_path = record_draft_path
        self.spec_draft_path = spec_draft_path
        submitted = False
        if not alternatives:
            retry_note = (
                f"Ensure `{record_draft_path}`"
                + (f" (and `{spec_draft_path}` if needed)" if spec_draft_path is not None else "")
                + f" is written and call `{name}` with valid arguments."
            )
        elif step == "select_direction":
            retry_note = (
                f"Ensure `{record_draft_path}` is written and call `{name}` with valid arguments, "
                f"or call `{choices[1]}` if no viable direction remains."
            )
        else:
            choice_list = ", ".join(f"`{choice}`" for choice in choices)
            retry_note = (
                f"Ensure the required Markdown draft file is written (when registering `#0`) "
                f"and call one of: {choice_list}."
            )
        try:
            submitted = await self.request_submission(
                prompt,
                expected,
                retry_prompt=retry_note,
            )
            return submitted
        finally:
            self.record_draft_path = None
            self.spec_draft_path = None
            if submitted:
                record_draft_path.unlink(missing_ok=True)
                if spec_draft_path is not None:
                    spec_draft_path.unlink(missing_ok=True)
