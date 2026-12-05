# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Checker role reviewing direction proposals, implementations, progress claims, and task stops.

`CheckerPool` manages resident `CheckerAgent` reviewers in the shared `checkers` workgroup,
resetting conversations between reviews and consulting `explorations/frontier_brief.md`,
`shared/target_profile.md`, `shared/experiment_runbook.md`, `knowledge_base/`, concrete source
diffs, `record.md`, and `artifacts/` on demand.
"""

import asyncio
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes.tool_mcp import (
    AgentTool,
    register_agent_tool,
)
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
)
from forersi.workflow_runtimes.exploration_pool import query_explorations
from forersi.workflow_runtimes.workgroup import Workgroup

from ...workspaces import read_bounded_markdown, summarize_workspace_diff
from .tools import (
    ExplorationCheck,
    FinishCheck,
    ProgressCheck,
    TaskStopConfirmation,
    submit_direction_check,
    submit_exploration_check,
    submit_finish_check,
    submit_progress_check,
    submit_reference_check,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from ...workflow import DefaultWorkflow


class CheckerAgent(BaseAgent):
    """Independent workgroup reviewer for Explorer proposals, implementations, and conclusions.

    Review stages driven by `ExplorationSubflow`:
        `review_reference_adoption` --> `submit_reference_check`   (approve/reject `--reference` plan)
        `review_directions`         --> `submit_direction_check`   (approve/reject proposed direction(s))
        `review_exploration`        --> `submit_exploration_check` (approve/rework/retire implementation)
        `review_progress`           --> `submit_progress_check`    (verify new finding before next round)
        `review_finish`             --> `submit_finish_check`      (approve/reject workgroup completion)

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
        self.active_direction_batch_ids: tuple[str, ...] = ()
        self.direction_decisions: dict[str, tuple[bool, str]] = {}
        self.on_direction_decided: Callable[[str, tuple[bool, str]], None] | None = None
        self.finish_check: FinishCheck | None = None
        self.exploration_check: ExplorationCheck | None = None
        self.progress_check: ProgressCheck | None = None
        self.reference_check: tuple[bool, str] | None = None
        self.current_review: tuple[TaskRevision, str] | None = None
        self.pending_task_stop: tuple[TaskRevision, TaskStopConfirmation] | None = None
        role_tools: list[AgentTool] = [
            submit_direction_check,
            submit_exploration_check,
            submit_progress_check,
            submit_finish_check,
        ]
        if workflow.reference_sessions:
            role_tools.append(submit_reference_check)
        tools = [
            *(register_agent_tool(tool, checker=self) for tool in role_tools),
            register_agent_tool(query_explorations, exploration_pool=workflow.exploration_pool),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts([
            workflow.render_role_prompt("common/system.j2"),
            workflow.render_role_prompt("checker/system.j2", {
                "workgroup_name": workgroup.workgroup_name,
                "exploration_database": workflow.exploration_pool.database_path.resolve(),
            }),
        ])

    # ------------------------------------------------------------------
    # ExplorationSubflow review entry points
    # ------------------------------------------------------------------

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute Checker review turns to the exploration node(s) currently under review."""
        if self.active_direction_batch_ids:
            return self.active_direction_batch_ids
        return (self.current_review[1],) if self.current_review is not None else ()

    async def review_directions(
        self,
        exploration_item_ids: Sequence[str],
        *,
        on_decided: Callable[[str, tuple[bool, str]], None] | None = None,
    ) -> dict[str, tuple[bool, str]]:
        """Review one or more pending direction proposals side by side in a single Checker turn.

        Called by `CheckerPool` so concurrent direction proposals share a single context load,
        calibrate quality against one another, and deduplicate overlapping mechanisms in place:
            render `check_direction.j2` (single or batch) --> `submit_direction_check` per item
                +-- all items decided        --> return `{item_id: (approved, reason)}`
                +-- partial progress on turn --> reset retry counter & prompt only unsettled IDs
                +-- attempts exhausted       --> return decisions recorded so far
        """
        batch_ids = tuple(dict.fromkeys(exploration_item_ids))
        if not batch_ids:
            return {}
        revision = self.workflow.task.current_task
        assert revision is not None
        await self.workflow.ensure_fresh_report()
        exploration_pool = self.workflow.exploration_pool
        batch_id_set = set(batch_ids)
        include_fields = {
            "exploration_id",
            "name",
            "description",
            "parent_exploration_ids",
            "code_workspace_path",
            "required_units",
            "target_metrics",
        }
        batch_entries: list[dict[str, object]] = []
        per_record_budget = max(2_000, 8_000 // len(batch_ids))
        for item_id in batch_ids:
            item = exploration_pool.get(item_id)
            record_path = exploration_pool.exploration_record_path(item_id, name=item.name)
            batch_entries.append({
                "exploration_id": item_id,
                "name": item.name,
                "exploration_item": item.model_dump_json(include=include_fields, exclude_none=True),
                "exploration_record_path": record_path,
                "record_excerpt": read_bounded_markdown(record_path, max_chars=per_record_budget),
            })

        primary = batch_entries[0]
        frontier_brief_excerpt = read_bounded_markdown(
            self.workflow.frontier_brief_path, max_chars=6_000
        )
        active_items = [
            entry
            for entry in exploration_pool.active_items_summary()
            if str(entry.get("id", "")) not in batch_id_set
        ]
        tool_name = submit_direction_check.__name__
        prompt = merge_prompts([
            self.workflow.render_role_prompt("common/user.j2"),
            f"Current task: {revision.revision_file_path.resolve()}",
            self.workflow.render_role_prompt(
                "checker/check_direction.j2",
                {
                    "exploration_item": primary["exploration_item"],
                    "exploration_record_path": primary["exploration_record_path"],
                    "record_excerpt": primary["record_excerpt"],
                    "frontier_brief_excerpt": frontier_brief_excerpt,
                    "batch_items": batch_entries if len(batch_entries) > 1 else [],
                    "batch_item_ids": list(batch_ids),
                    "active_items": active_items,
                    "tool": tool_name,
                },
            ),
        ])

        def build_retry_prompt(remaining: tuple[str, ...]) -> str:
            if len(batch_ids) == 1:
                return (
                    f"Continue the same review and submit your decision with "
                    f"`{tool_name}(approved=..., reason=...)` using the evidence gathered."
                )
            return (
                f"Submit direction decisions ONLY for the remaining undecided item(s) {list(remaining)} "
                f"by calling `{tool_name}(exploration_id=..., approved=..., reason=...)` for each one "
                "without repeating items already decided."
            )

        expected = ExpectedToolCalls(step="check_direction", tools=frozenset({tool_name}))
        limit = max(1, self.workflow_config.max_attempts)
        attempts_used = 0
        self.direction_decisions = {}
        self.active_direction_batch_ids = batch_ids
        self.on_direction_decided = on_decided
        self.current_review = (revision, batch_ids[0])
        current_prompt = prompt
        try:
            while attempts_used < limit:
                remaining = self.unsettled_direction_ids()
                if not remaining:
                    break
                previous_remaining = len(remaining)
                retry_prompt = build_retry_prompt(remaining)
                submitted = await self.request_submission(
                    current_prompt,
                    expected,
                    max_attempts=limit - attempts_used,
                    retry_prompt=retry_prompt,
                    is_step_complete=lambda: not self.unsettled_direction_ids(),
                )
                remaining = self.unsettled_direction_ids()
                if not remaining:
                    break
                if len(remaining) < previous_remaining:
                    attempts_used = 0
                else:
                    attempts_used += (
                        self.step_tool_calls.attempt_number if self.step_tool_calls else 1
                    )
                    if not submitted:
                        break
                current_prompt = build_retry_prompt(remaining)
            return dict(self.direction_decisions)
        finally:
            self.active_direction_batch_ids = ()
            self.on_direction_decided = None
            self.current_review = None

    async def review_exploration(self, exploration_item_id: str) -> ExplorationCheck | None:
        """Review `exploration_item_id`'s implementation and experiment plan; return `ExplorationCheck`.

        Called by `ExplorationSubflow.implement_and_review_item`.
        """
        submitted = await self.request_review("check_exploration", submit_exploration_check, exploration_item_id)
        return self.exploration_check if submitted else None

    async def review_progress(
        self, exploration_item_id: str, conclusion: str, *, publish: bool,
    ) -> ProgressCheck | None:
        """Verify whether `exploration_item_id` may finalize (`approved`) and contributed `made_progress`."""
        submitted = await self.request_review(
            "check_progress", submit_progress_check, exploration_item_id, conclusion=conclusion, publish=publish,
        )
        return self.progress_check if submitted else None

    async def review_finish(
        self, exploration_item_id: str, reason: str, *, attempts_left: int, publish: bool,
    ) -> FinishCheck | None:
        """Review an Explorer's request to finish its branch within `attempts_left` remaining turns.

        Called by `ExplorationSubflow.conclude_item`.
        """
        submitted = await self.request_review(
            "check_finish", submit_finish_check, exploration_item_id,
            reason=reason, attempts_left=attempts_left, publish=publish,
        )
        return self.finish_check if submitted else None

    async def review_reference_adoption(
        self, plan_summary: str,
    ) -> tuple[bool, str] | None:
        """Audit a staged `--reference` node/knowledge adoption plan against the active task.

        Called by `ExplorationSubflow.initialize_empty_pool` before materializing imported nodes.
        """
        revision = self.workflow.task.current_task
        assert revision is not None
        tool_name = submit_reference_check.__name__
        prompt = merge_prompts([
            self.workflow.render_role_prompt("common/user.j2"),
            f"Current task: {revision.revision_file_path.resolve()}",
            self.workflow.render_role_prompt(
                "checker/check_reference_adoption.j2",
                {
                    "plan_summary": plan_summary,
                    "tool": tool_name,
                },
            ),
        ])
        self.reference_check = None
        submitted = await self.request_submission(
            prompt,
            ExpectedToolCalls(step="check_reference_adoption", tools=frozenset({tool_name})),
            retry_prompt=(
                f"Continue the same review and submit your decision with `{tool_name}(approved=..., reason=...)`."
            ),
        )
        return self.reference_check if submitted else None

    # ------------------------------------------------------------------
    # Direction batch resolution, whole-task stop staging, and turn runner
    # ------------------------------------------------------------------

    def resolve_direction_review_id(self, exploration_id: str | None) -> str:
        """Validate and return the target item ID for a `submit_direction_check` tool call."""
        batch_ids = self.active_direction_batch_ids
        if not batch_ids:
            if self.current_review is None:
                raise ToolError("No direction review is currently active.")
            target_id = self.current_review[1]
            if exploration_id is not None and exploration_id != target_id:
                raise ToolError(
                    f"Direction check must target active item {target_id!r}, not {exploration_id!r}."
                )
            return target_id
        if exploration_id is None:
            if len(batch_ids) == 1:
                target_id = batch_ids[0]
            else:
                remaining = list(self.unsettled_direction_ids())
                raise ToolError(
                    f"Batch direction review is active for {list(batch_ids)} (remaining: {remaining}); "
                    "pass `exploration_id` explicitly on every `submit_direction_check` call."
                )
        else:
            target_id = exploration_id
            if target_id not in batch_ids:
                raise ToolError(
                    f"Item {target_id!r} is not in your assigned review batch {list(batch_ids)}."
                )
        if target_id in self.direction_decisions:
            remaining = list(self.unsettled_direction_ids())
            raise ToolError(
                f"Decision for item {target_id!r} was already recorded; remaining undecided items: {remaining}."
            )
        return target_id

    def record_direction_decision(self, exploration_id: str, approved: bool, reason: str) -> None:
        """Store `(approved, reason)` for `exploration_id` and notify any waiting batch caller immediately."""
        verdict = (approved, reason)
        self.direction_decisions[exploration_id] = verdict
        if self.on_direction_decided is not None:
            self.on_direction_decided(exploration_id, verdict)

    def unsettled_direction_ids(self) -> tuple[str, ...]:
        """Return item IDs in `active_direction_batch_ids` that do not yet have a recorded decision."""
        return tuple(
            item_id for item_id in self.active_direction_batch_ids if item_id not in self.direction_decisions
        )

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
        item_dir = self.workflow.exploration_pool.item_directory(exploration_item_id, item.name)
        uses_experiments = bool(
            revision.task_submission.agent_team.roles.get("Experimenter")
            or item.experiment_spec
            or any(s > 0 for s in item.prior_stage_durations)
            or any(item_dir.glob("experiment_report.stage-*"))
            or item.experiment_result is not None
        )
        if (
            exploration_item_id != "0"
            and uses_experiments
            and not any(m.status == "valid" for m in item.measurements)
        ):
            raise ToolError(
                "Whole-task stop conditions require at least one 'valid' measurement on the completed item; "
                "exploratory 'reference' checks or unmeasured stages cannot end the task."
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
        await self.workflow.ensure_fresh_report()
        exploration_pool = self.workflow.exploration_pool
        exploration_item = exploration_pool.get(exploration_item_id)
        item_dir = exploration_pool.item_directory(exploration_item_id, exploration_item.name)
        prior_retries = exploration_pool.archived_attempt_count(
            exploration_item_id, name=exploration_item.name
        )
        in_node_rounds = len(exploration_item.prior_stage_durations) + prior_retries
        name = tool.__name__
        record_path = exploration_pool.exploration_record_path(
            exploration_item_id, name=exploration_item.name,
        )
        report_path = item_dir / EXPERIMENT_REPORT_FILENAME
        report_md_path = item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME
        workspace_diff_excerpt = (
            await asyncio.to_thread(
                summarize_workspace_diff, exploration_item.code_workspace_path
            )
            if step == "check_exploration" and exploration_item_id != "0"
            else None
        )
        experiment_report_excerpt = (
            read_bounded_markdown(report_md_path, max_chars=6_000)
            if step in ("check_progress", "check_finish")
            else None
        )
        context.update(
            exploration_item=exploration_item.model_dump_json(include={
                "exploration_id", "name", "description", "parent_exploration_ids", "code_workspace_path",
                "reused_from", "experiment_spec", "experiment_commands", "estimated_seconds",
                "prior_stage_durations", "prior_stage_evaluations", "experiment_duration_seconds",
                "required_units", "target_metrics", "experiment_summary", "measurements",
            }, exclude_none=True),
            exploration_record_path=record_path,
            experiment_report_path=report_path if report_path.is_file() else None,
            record_excerpt=read_bounded_markdown(record_path, max_chars=8_000),
            workspace_diff_excerpt=workspace_diff_excerpt,
            experiment_report_excerpt=experiment_report_excerpt,
            prior_retries=prior_retries,
            in_node_rounds=in_node_rounds,
            node_spend=self.workflow.node_spend_telemetry(exploration_item_id),
            active_items=exploration_pool.active_items_summary(exclude_id=exploration_item_id),
            stop_conditions=revision.task_submission.constraints.stop_conditions,
            tool=name,
        )
        prompt = merge_prompts([
            self.workflow.render_role_prompt("common/user.j2"),
            f"Current task: {revision.revision_file_path.resolve()}",
            self.workflow.render_role_prompt(f"checker/{step}.j2", context),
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
