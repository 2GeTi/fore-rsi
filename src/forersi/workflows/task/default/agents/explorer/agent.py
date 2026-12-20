# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Explorer role driving baseline preparation, direction proposals, implementation, and conclusions.

When `shared/target_profile.md` is not yet on disk on cold start, `explorer-1` registers baseline
`#0` while a peer Explorer (`explorer-2` when `Explorer` quota >= 2) distills `target_profile.md`
in parallel (falling back to `explorer-1` after `#0` queues, or concludes if unmeasured, when
quota == 1, or refreshing adopted `--reference` profiles after adoption); each `Explorer` maintains a continuous conversation across each active node (rotating cleanly via
an on-disk handoff card only at settled round boundaries when accumulated compactions or high turn
watermarks warrant it), reading `frontier_brief.md`, `shared/`, and `knowledge_base/` via native
file tools and submitting typed metadata via MCP tools.
"""

import asyncio
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

import anyio

from forersi.agent_runtimes.base_runtime import MessageDeliveryMode
from forersi.agent_runtimes.tool_mcp import (
    AgentTool,
    register_agent_tool,
)
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
)
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_provisioning import is_populated_checkout_directory

from ...checkpoint import TargetProfileStudyMode
from .lineage import find_unmerged_component_leaders
from .tools import (
    ConclusionDecision,
    announce_exploration_focus,
    report_no_viable_direction,
    submit_exploration_item,
    submit_exploration_update,
    submit_next_action,
    submit_reference_adoption,
    switch_primary_parent,
)

if TYPE_CHECKING:
    from ...checkpoint import EvaluationMode
    from ...reference_adoption import ReferenceAdoptionPlan
    from ...workflow import TaskDefaultWorkflow

__all__ = ["ExplorerAgent"]


class ExplorerAgent(BaseAgent):
    """Own one Explorer conversation in `explorers`; `ExplorationPool` and `ExplorationSubflow` own items.

    Step progression across per-node Explorer sessions:
        [Wave-0 cold start] `explorer-1` `prepare_baseline` (`#0`) || `explorer-2` `study_framework`
                            (`target_profile.md`, when quota >= 2; else `explorer-1` after `#0` queues or concludes)
                            --> [optional `#0` measurement & `conclude_exploration`] --> candidate rounds
        [explorer-k] `propose_direction` (register + CoW-provision) --> `explore_item` (implement / checkpoint)
                     --> [async experiment queue] --> `conclude_exploration`
    """

    role_name = "Explorer"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "TaskDefaultWorkflow",
    ) -> None:
        """Bind Explorer MCP tools to `self` and configure pool-scoped system instructions."""
        self.workflow = workflow
        self.workspaces_directory = workflow.workspaces_directory
        self.drafts_directory = workflow.workflow_runtime_directory / "drafts"
        self.current_exploration_item_id: str | None = None
        self.primary_parent_lock = asyncio.Lock()
        self.required_parent_exploration_id: str | None = None
        self.reported_no_viable_direction = False
        self.record_draft_path: Path | None = None
        self.spec_draft_path: Path | None = None
        self.submitted_evaluation_mode: EvaluationMode | None = None
        self.turn_submitted_update_id: str | None = None
        self.turn_continue_exploring: bool = False
        self.next_action: ConclusionDecision | None = None
        self.staged_reference_adoption: ReferenceAdoptionPlan | None = None
        self.unadopted_reflection: dict[str, object] | None = None
        self.active_study_mode: TargetProfileStudyMode | None = None
        self.calibrate_target_profile_in_conclude: bool = False
        tools: list[AgentTool] = [
            announce_exploration_focus,
            submit_exploration_item,
            report_no_viable_direction,
            switch_primary_parent,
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
            tools=[register_agent_tool(tool, explorer=self) for tool in tools],
        )
        self.refresh_system_prompt()

    def refresh_system_prompt(self, *, exploration_id: str | None = None) -> None:
        """Synchronize `system_prompt` with the active or node-pinned workflow when idle or binding."""
        if exploration_id is None and self.current_exploration_item_id is not None:
            return
        rendered = merge_prompts(
            [
                self.workflow.render_role_prompt("common/system.j2", exploration_id=exploration_id),
                self.workflow.render_role_prompt(
                    "explorer/system.j2",
                    {
                        "exploration_database": self.workflow.exploration_pool.database_path.resolve(),
                        "shared_cache": self.workflow.shared_cache,
                    },
                    exploration_id=exploration_id,
                ),
            ]
        )
        if rendered != self.system_prompt:
            self.update_system_prompt(rendered)

    def compaction_reanchor_paths(self) -> tuple[Path, ...]:
        """Append any in-progress step draft onto workflow-level reference files after compaction."""
        paths = super().compaction_reanchor_paths()
        if (
            self.record_draft_path is not None
            and self.record_draft_path.is_file()
            and self.record_draft_path not in paths
        ):
            return (*paths, self.record_draft_path)
        return paths

    # ------------------------------------------------------------------
    # Target-profile bootstrap and per-round exploration steps
    # ------------------------------------------------------------------

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute Explorer turns to `current_exploration_item_id` when bound to a node."""
        return (
            (self.current_exploration_item_id,)
            if self.current_exploration_item_id is not None
            else ()
        )

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Summarize this Explorer's recent authored outcomes and active continuation assignment."""
        lines: list[str] = []
        if self.required_parent_exploration_id:
            lines.append(
                f"- Assigned primary parent for next round: #{self.required_parent_exploration_id}"
            )
        authored = [
            item
            for item in self.workflow.exploration_pool.list()
            if item.exploration_id and item.explorer_name == self.agent_name
        ]
        for item in authored[-4:]:
            detail = (
                ", ".join(item.adopted_conditions)
                if item.adopted_conditions
                else " ".join(
                    (
                        item.branch_stop_reason
                        or item.analysis_summary
                        or item.experiment_summary
                        or item.status
                    ).split()
                )[:120]
            )
            lines.append(
                f"- Authored #{item.exploration_id} {' '.join(item.name.split())[:60]} [{item.status}]: {detail}"
            )
        return tuple(lines)

    async def study_framework(self, task_file: Path) -> None:
        """Author, calibrate, or re-study `shared/target_profile.md` across cold start, `#0`, and plateaus."""
        previous_item_id = self.current_exploration_item_id
        self.current_exploration_item_id = None
        self.refresh_system_prompt()
        try:
            study_mode = (
                self.active_study_mode or self.workflow.target_profile_study_mode() or "cold_start"
            )
            refresh_existing = study_mode == "cold_start" and self.workflow.has_target_profile()
            baseline_registered = False
            baseline_workspace: str | None = None
            baseline_measurements: list[dict[str, object]] = []
            baseline_artifacts_dir: str | None = None
            with suppress(FileNotFoundError, KeyError):
                baseline_item = self.workflow.exploration_pool.get(BASELINE_ID)
                baseline_registered = True
                baseline_workspace = baseline_item.code_workspace_path
                baseline_measurements = baseline_item.model_dump(mode="json")["measurements"]
                cand_artifacts = (
                    self.workflow.exploration_pool.item_directory(BASELINE_ID, baseline_item.name)
                    / "artifacts"
                ).resolve()
                if cand_artifacts.is_dir():
                    baseline_artifacts_dir = str(cand_artifacts)
            recent_discrepancies = (
                self.workflow.recent_prediction_discrepancies(limit=6)
                if study_mode == "restudy_impasse"
                else []
            )
            prompt = self.render_user_prompt(
                "explorer/study_framework.j2",
                {
                    "task_file": task_file,
                    "shared_cache": self.workflow.shared_cache,
                    "study_mode": study_mode,
                    "refresh_existing": refresh_existing,
                    "baseline_registered": baseline_registered,
                    "baseline_workspace_path": baseline_workspace,
                    "baseline_measurements": baseline_measurements,
                    "baseline_artifacts_directory": baseline_artifacts_dir,
                    "recent_settled_discrepancies": recent_discrepancies,
                },
            )
            await self.run_unstructured_turn(prompt, step="study_framework")
            if (
                not self.workflow.has_target_profile()
                and not self.workflow.task.should_stop
                and not self.workflow.stop_requested.is_set()
            ):
                await self.run_unstructured_turn(
                    f"Write the target profile directly to `{self.workflow.target_profile_path}` now.",
                    step="study_framework",
                )
            if not (self.workflow.task.should_stop or self.workflow.stop_requested.is_set()):
                self.workflow.request_report_refresh()
        finally:
            self.current_exploration_item_id = previous_item_id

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
        self.current_exploration_item_id = None
        self.refresh_system_prompt()
        self.staged_reference_adoption = None
        can_adopt = allow_reference_adoption and bool(self.workflow.reference_sessions)
        alternatives = (submit_reference_adoption,) if can_adopt else ()
        prefix = f"{self.workgroup.workgroup_name}-{self.agent_name}"
        try:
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
        finally:
            self.current_exploration_item_id = None
            self.refresh_system_prompt()

    async def propose_direction(
        self,
        feedback: str | None,
        required_parent_exploration_id: str | None,
    ) -> str | None:
        """Select and register a candidate node (and provision its checkout), or return `None`.

        Called concurrently across workgroups by `ExplorationSubflow.select_direction`:
            prompt `select_direction.j2`
                +-- `submit_exploration_item` (provisions workspace immediately) --> item ID
                +-- `report_no_viable_direction` --> `None`
                +-- attempts exhausted without tool call --> `None`
        """
        self.current_exploration_item_id = None
        self.required_parent_exploration_id = required_parent_exploration_id
        self.reported_no_viable_direction = False
        try:
            prefix = f"{self.workgroup.workgroup_name}-{self.agent_name}"
            selecting_peers = (
                self.workflow.exploration.selecting_peer_names(exclude=self)
                if hasattr(self.workflow, "exploration")
                else []
            )
            if await self.request_step(
                "select_direction",
                submit_exploration_item,
                report_no_viable_direction,
                record_draft_path=self.drafts_directory / f"{prefix}-record.md",
                exploration_item_id=required_parent_exploration_id,
                feedback=feedback,
                explorer_name=self.agent_name,
                selecting_peers=selecting_peers,
                active_items=self.workflow.exploration_pool.active_items_summary(),
                unmerged_component_leaders=find_unmerged_component_leaders(
                    self.workflow.exploration_pool
                ),
                unadopted_reflection=self.unadopted_reflection,
            ):
                return self.current_exploration_item_id
            return None
        finally:
            self.required_parent_exploration_id = None

    async def explore_item(self, exploration_item_id: str, feedback: str | None) -> bool:
        """Implement or revise `exploration_item_id` and submit its `.md` notes + optional spec."""
        self.current_exploration_item_id = exploration_item_id
        self.refresh_system_prompt(exploration_id=exploration_item_id)
        self.submitted_evaluation_mode = None
        self.turn_submitted_update_id = None
        self.turn_continue_exploring = False
        try:
            return await self.request_step(
                "exploration",
                submit_exploration_update,
                record_draft_path=self.drafts_directory / f"item-{exploration_item_id}-record.md",
                spec_draft_path=self.drafts_directory / f"item-{exploration_item_id}-spec.md",
                feedback=feedback,
                exploration_item_id=exploration_item_id,
            )
        finally:
            # A tool request may still be provisioning a checkout after its native turn exits.
            # Disarm it before the subflow can retire, reclaim, or reassign this item.
            await self.drain_primary_parent_switch()
            self.current_exploration_item_id = None
            self.refresh_system_prompt()

    async def conclude_exploration(
        self, exploration_item_id: str, feedback: str | None
    ) -> ConclusionDecision | None:
        """Submit `ConclusionDecision` after analyzing the item's recorded evidence.

        Called by `ExplorationSubflow.conclude_item`. Re-binds `current_exploration_item_id`
        explicitly because a group resuming after a quota pause may have recreated its Explorer.
        """
        self.current_exploration_item_id = exploration_item_id
        self.refresh_system_prompt(exploration_id=exploration_item_id)
        self.next_action = None
        try:
            if await self.request_step(
                "conclude_exploration",
                submit_next_action,
                record_draft_path=self.drafts_directory
                / f"item-{exploration_item_id}-conclusion.md",
                exploration_item_id=exploration_item_id,
                feedback=feedback,
                calibrate_target_profile=self.calibrate_target_profile_in_conclude,
            ):
                return self.next_action
            return None
        finally:
            self.current_exploration_item_id = None
            self.refresh_system_prompt()

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        sender: BaseAgent | str | None = None,
        expected_tool_calls: ExpectedToolCalls | None = None,
        completion_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Wait for any in-flight parent switch to settle before a retry can edit the checkout."""
        if mode == "queue" and self.primary_parent_lock.locked():
            await self.drain_primary_parent_switch()
        return await super().send_message(
            message,
            mode,
            sender=sender,
            expected_tool_calls=expected_tool_calls,
            completion_check=completion_check,
        )

    async def close(self) -> None:
        """Finish any pending checkout rollback before failover releases this Explorer."""
        try:
            await self.drain_primary_parent_switch()
        finally:
            await super().close()

    async def drain_primary_parent_switch(self) -> None:
        """Disarm a late tool call and wait until its workspace has been committed or restored."""
        if self.active_step_calls is not None:
            self.step_tool_calls = None
        with anyio.CancelScope(shield=True):
            async with self.primary_parent_lock:
                pass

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
                --> unlink `.md` draft(s) and clear draft pointers on exit (success, non-submission, or error)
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
            item_dir = exploration_pool.item_directory(exploration_item_id, exploration_item.name)
            record_path = exploration_pool.exploration_record_path(
                exploration_item_id,
                name=exploration_item.name,
            )
            prior_retries = exploration_pool.archived_attempt_count(
                exploration_item_id, name=exploration_item.name
            )
            primary_parent_id = (
                exploration_item.parent_exploration_ids[0]
                if exploration_item.parent_exploration_ids
                else None
            )
            provisioned_from_parent_id = exploration_item.provisioned_from_parent_id
            primary_parent_fallback = bool(
                primary_parent_id is not None
                and provisioned_from_parent_id is not None
                and provisioned_from_parent_id != primary_parent_id
            )
            expected_primary_parent_id = provisioned_from_parent_id or primary_parent_id
            primary_parent_workspace: str | None = None
            parent_workspaces: list[tuple[str, str]] = []
            parent_lookup_ids = list(
                dict.fromkeys(
                    [
                        *exploration_item.parent_exploration_ids,
                        *([provisioned_from_parent_id] if provisioned_from_parent_id else []),
                    ]
                )
            )
            for parent_id in parent_lookup_ids:
                with suppress(FileNotFoundError):
                    parent_item = exploration_pool.get(parent_id)
                    if is_populated_checkout_directory(parent_item.code_workspace_path):
                        assert parent_item.code_workspace_path is not None
                        if parent_id == expected_primary_parent_id:
                            primary_parent_workspace = parent_item.code_workspace_path
                        parent_workspaces.append((parent_id, parent_item.code_workspace_path))
                    else:
                        patch_path = (
                            exploration_pool.item_directory(parent_id, parent_item.name)
                            / "workspace.patch"
                        )
                        if patch_path.is_file():
                            parent_workspaces.append((parent_id, str(patch_path.resolve())))
            report_md = item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME
            context.update(
                exploration_item=exploration_item,
                exploration_record_path=record_path,
                primary_parent_id=primary_parent_id,
                provisioned_from_parent_id=provisioned_from_parent_id,
                primary_parent_fallback=primary_parent_fallback,
                parent_workspace_path=primary_parent_workspace,
                parent_workspaces=parent_workspaces,
                experiment_report_markdown_path=report_md.resolve()
                if report_md.is_file()
                else None,
                artifacts_directory=(item_dir / "artifacts").resolve(),
                prior_retries=prior_retries,
                in_node_rounds=len(exploration_item.prior_stage_durations) + prior_retries,
                node_spend=self.workflow.node_spend_telemetry(exploration_item_id),
            )
        pinned_node_id = exploration_item_id if step != "select_direction" else None
        prompt = (
            self.render_user_prompt(f"explorer/{step}.j2", context, exploration_id=pinned_node_id)
            if step in ("prepare_baseline", "select_direction", "exploration")
            else self.workflow.render_role_prompt(
                f"explorer/{step}.j2", context, exploration_id=pinned_node_id
            )
        )
        choices = [name, *(alternative.__name__ for alternative in alternatives)]
        expected = ExpectedToolCalls(step=step, tools=frozenset(choices), require_all=False)
        self.record_draft_path = record_draft_path
        self.spec_draft_path = spec_draft_path
        retry_note: str
        if not alternatives:
            retry_note = (
                f"Ensure `{record_draft_path}`"
                + (f" (and `{spec_draft_path}` if needed)" if spec_draft_path is not None else "")
                + f" is written and call `{name}` with valid arguments."
            )
        elif step == "select_direction":
            retry_note = (
                f"Ensure `{record_draft_path}` is written and call `{name}` to register your node "
                f"(implementation starts in the next `exploration` turn), or call "
                f"`{report_no_viable_direction.__name__}` if no viable direction remains."
            )
        else:
            choice_list = ", ".join(f"`{choice}`" for choice in choices)
            retry_note = (
                f"Ensure the required Markdown draft file is written (when registering `#0`) "
                f"and call one of: {choice_list}."
            )
        try:
            return await self.request_submission(
                prompt,
                expected,
                retry_prompt=retry_note,
            )
        finally:
            self.record_draft_path = None
            self.spec_draft_path = None
            record_draft_path.unlink(missing_ok=True)
            if spec_draft_path is not None:
                spec_draft_path.unlink(missing_ok=True)

    def render_user_prompt(
        self,
        template_name: str,
        context: dict[str, object],
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `common/user.j2` followed by `template_name` for this Explorer member."""
        user_header = self.workflow.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": self.workgroup.workgroup_name,
                "viewer_member": self.get_full_name(),
            },
            exploration_id=exploration_id,
        )
        step_body = self.workflow.render_role_prompt(
            template_name, context, exploration_id=exploration_id
        )
        return merge_prompts([user_header, step_body])
