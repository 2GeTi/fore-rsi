# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent Checker role auditing `mature` publications, task-finish claims, and `--reference` adoption.

`CheckerPool` manages heterogeneous `CheckerAgent` reviewers in the shared `checkers` pool,
coalescing ready `publish=True` and `finish` candidates into side-by-side batches that share
project context within a single review batch and reset conversations cleanly afterwards.
"""

from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
)
from forersi.workflow_runtimes.workgroup import Workgroup

from ...checkpoint import EXPERIMENTERS_WORKGROUP_NAME, EXPLORERS_WORKGROUP_NAME
from .tools import (
    PublicationCheck,
    ReferenceCheckDecision,
    TaskStopConfirmation,
    submit_publication_check,
    validate_reference_check,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task import TaskRevision

    from ...workflow import DefaultWorkflow

__all__ = [
    "CheckerAgent",
    "PublicationCandidateSpec",
]


@dataclass(frozen=True)
class PublicationCandidateSpec:
    """Candidate metadata passed to `CheckerAgent.review_publications`."""

    exploration_id: str
    conclusion: str
    publish: bool
    is_finish: bool


class CheckerAgent(BaseAgent):
    """Independent batch reviewer for `mature` promotions, branch/task finish, and `--reference` adoption.

    Review stages driven by `CheckerPool`:
        `review_reference_adoption` --> `submit_reference_check`   (approve/reject `--reference` plan)
        `review_publications`       --> `submit_publication_check` (batch-audit `mature` & `finish` items)

    Two-phase task-stop protocol:
        MCP tool receives `task_stop` --> `stage_task_stop()` validates & logs evidence on item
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
        """Bind Checker review MCP tools to `self` and configure pool-scoped instructions."""
        self.workflow = workflow
        self.active_batch_ids: tuple[str, ...] = ()
        self.publication_decisions: dict[str, PublicationCheck] = {}
        self.on_publication_decided: Callable[[str, PublicationCheck], None] | None = None
        self.current_revision: TaskRevision | None = None
        self.pending_task_stops: dict[str, tuple[TaskRevision, TaskStopConfirmation]] = {}
        tools = [register_agent_tool(submit_publication_check, checker=self)]
        step_models = (ReferenceCheckDecision,) if workflow.reference_sessions else ()
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            tools=tools,
            step_models=step_models,
        )
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "checker/system.j2",
                    {
                        "workgroup_name": workgroup.workgroup_name,
                        "exploration_database": workflow.exploration_pool.database_path.resolve(),
                    },
                ),
            ]
        )

    # ------------------------------------------------------------------
    # CheckerPool review entry points
    # ------------------------------------------------------------------

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute Checker review turns to the exploration node(s) currently under review."""
        return self.active_batch_ids

    async def review_publications(
        self,
        candidates: Sequence[PublicationCandidateSpec],
        *,
        on_decided: Callable[[str, PublicationCheck], None] | None = None,
    ) -> dict[str, PublicationCheck]:
        """Audit one or more `mature` publication / `finish` requests side by side in one turn.

        Called by `CheckerPool.execute_publication_batch` so concurrent high-stakes candidates share
        one load of `target_profile.md` and `frontier_brief.md` while comparing diffs and raw
        measurements side by side:
            render `check_publication.j2` --> `submit_publication_check` per candidate
                +-- all items decided        --> return `{item_id: PublicationCheck}`
                +-- partial progress on turn --> reset retry counter & prompt remaining IDs only
                +-- attempts exhausted       --> return decisions recorded so far
        """
        deduped: dict[str, PublicationCandidateSpec] = {}
        for spec in candidates:
            deduped.setdefault(spec.exploration_id, spec)
        batch_ids = tuple(deduped)
        if not batch_ids:
            return {}
        revision = self.workflow.task.current_task
        assert revision is not None
        await self.workflow.ensure_fresh_report()
        exploration_pool = self.workflow.exploration_pool

        include_fields = {
            "exploration_id",
            "name",
            "description",
            "parent_exploration_ids",
            "code_workspace_path",
            "reused_from",
            "experiment_spec",
            "experiment_commands",
            "estimated_seconds",
            "prior_stage_durations",
            "prior_stage_evaluations",
            "experiment_duration_seconds",
            "required_units",
            "target_metrics",
            "experiment_summary",
            "measurements",
            "adopted_conditions",
        }
        all_records = self.workflow.conversation_records()
        experimenter_transcripts: dict[str, list[str]] = {
            name: [str(p) for p in paths]
            for name, (_, paths) in all_records.items()
            if name.startswith(f"{EXPERIMENTERS_WORKGROUP_NAME}/") and paths
        }
        batch_entries: list[dict[str, object]] = []
        for item_id, spec in deduped.items():
            item = exploration_pool.get(item_id)
            item_dir = exploration_pool.item_directory(item_id, item.name)
            record_path = exploration_pool.exploration_record_path(item_id, name=item.name)
            report_path = item_dir / EXPERIMENT_REPORT_FILENAME
            report_md_path = item_dir / EXPERIMENT_REPORT_MARKDOWN_FILENAME
            primary_parent_ws: str | None = None
            if item.parent_exploration_ids:
                with suppress(FileNotFoundError):
                    primary_parent_ws = exploration_pool.get(
                        item.parent_exploration_ids[0]
                    ).code_workspace_path
            prior_retries = exploration_pool.archived_attempt_count(item_id, name=item.name)
            author_key = (
                f"{item.workgroup_name or EXPLORERS_WORKGROUP_NAME}/{item.explorer_name}"
                if item.explorer_name
                else ""
            )
            author_transcripts = [
                str(p) for p in (all_records.get(author_key, ("", ()))[1] if author_key else ())
            ]
            batch_entries.append(
                {
                    "exploration_id": item_id,
                    "name": item.name,
                    "publish": spec.publish,
                    "is_finish": spec.is_finish,
                    "conclusion": spec.conclusion,
                    "exploration_item": item.model_dump_json(
                        include=include_fields, exclude_none=True
                    ),
                    "code_workspace_path": item.code_workspace_path,
                    "parent_workspace_path": primary_parent_ws,
                    "exploration_record_path": record_path,
                    "experiment_report_markdown_path": (
                        report_md_path.resolve() if report_md_path.is_file() else None
                    ),
                    "experiment_report_path": report_path if report_path.is_file() else None,
                    "artifacts_directory": (item_dir / "artifacts").resolve(),
                    "author_member": author_key or None,
                    "author_transcripts": author_transcripts,
                    "executed_commands": list(item.experiment_commands),
                    "in_node_rounds": len(item.prior_stage_durations) + prior_retries,
                    "node_spend": self.workflow.node_spend_telemetry(item_id),
                }
            )

        tool_name = submit_publication_check.__name__
        pinned_id = batch_ids[0] if len(batch_ids) == 1 else None
        viewer_ctx = {
            "viewer_workgroup": self.workgroup.workgroup_name,
            "viewer_member": self.get_full_name(),
            "include_shared_messages": False,
        }
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/user.j2", viewer_ctx, exploration_id=pinned_id
                ),
                f"Current task: {revision.revision_file_path.resolve()}",
                self.workflow.render_role_prompt(
                    "checker/check_publication.j2",
                    {
                        "batch_items": batch_entries,
                        "batch_item_ids": list(batch_ids),
                        "experimenter_transcripts": experimenter_transcripts,
                        "runbook_path": self.workflow.runbook_path,
                        "stop_conditions": revision.task_submission.constraints.stop_conditions,
                        "tool": tool_name,
                    },
                    exploration_id=pinned_id,
                ),
            ]
        )

        def build_retry_prompt(remaining: tuple[str, ...]) -> str:
            if len(batch_ids) == 1:
                return (
                    f"Continue the same review and submit your decision with "
                    f"`{tool_name}(approved=..., made_progress=..., reason=...)` using the evidence gathered."
                )
            return (
                f"Submit publication decisions ONLY for the remaining undecided candidate(s) {list(remaining)} "
                f"by calling `{tool_name}(exploration_id=..., approved=..., made_progress=..., reason=...)` "
                "for each one without repeating items already decided."
            )

        expected = ExpectedToolCalls(step="check_publication", tools=frozenset({tool_name}))
        limit = max(1, self.workflow_config.max_attempts)
        attempts_used = 0
        self.publication_decisions = {}
        self.active_batch_ids = batch_ids
        self.on_publication_decided = on_decided
        self.current_revision = revision
        current_prompt = prompt
        try:
            while attempts_used < limit:
                remaining = self.unsettled_publication_ids()
                if not remaining:
                    break
                previous_remaining = len(remaining)
                retry_prompt = build_retry_prompt(remaining)
                submitted = await self.request_submission(
                    current_prompt,
                    expected,
                    max_attempts=limit - attempts_used,
                    retry_prompt=retry_prompt,
                    is_step_complete=lambda: not self.unsettled_publication_ids(),
                )
                remaining = self.unsettled_publication_ids()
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
            return dict(self.publication_decisions)
        finally:
            for unsettled_id in self.unsettled_publication_ids():
                self.pending_task_stops.pop(unsettled_id, None)
            self.active_batch_ids = ()
            self.on_publication_decided = None
            self.current_revision = None

    async def review_reference_adoption(
        self,
        plan_summary: str,
    ) -> tuple[bool, str] | None:
        """Audit a staged `--reference` node/knowledge adoption plan against the active task.

        Called by `ExplorationSubflow.initialize_empty_pool` before materializing imported nodes.
        """
        revision = self.workflow.task.current_task
        assert revision is not None
        tool_name = ReferenceCheckDecision.tool_name
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/user.j2",
                    {
                        "viewer_workgroup": self.workgroup.workgroup_name,
                        "viewer_member": self.get_full_name(),
                        "include_shared_messages": False,
                    },
                ),
                f"Current task: {revision.revision_file_path.resolve()}",
                self.workflow.render_role_prompt(
                    "checker/check_reference_adoption.j2",
                    {
                        "plan_summary": plan_summary,
                        "tool": tool_name,
                    },
                ),
            ]
        )
        verdict = await self.ask(
            prompt,
            ReferenceCheckDecision,
            step="check_reference_adoption",
            validate=lambda item: validate_reference_check(self, item),
            retry_prompt=(
                f"Continue the same review and submit your decision with `{tool_name}(approved=..., reason=...)`."
            ),
            allow_incomplete=True,
        )
        return (verdict.approved, verdict.reason) if verdict is not None else None

    # ------------------------------------------------------------------
    # Batch resolution and two-phase whole-task stop staging
    # ------------------------------------------------------------------

    def resolve_publication_review_id(self, exploration_id: str | None) -> str:
        """Validate and return the target item ID for a `submit_publication_check` tool call."""
        batch_ids = self.active_batch_ids
        if not batch_ids:
            raise ToolError("No publication review is currently active.")
        if exploration_id is None:
            if len(batch_ids) == 1:
                target_id = batch_ids[0]
            else:
                remaining = list(self.unsettled_publication_ids())
                raise ToolError(
                    f"Batch publication review is active for {list(batch_ids)} (remaining: {remaining}); "
                    "pass `exploration_id` explicitly on every `submit_publication_check` call."
                )
        else:
            target_id = exploration_id
            if target_id not in batch_ids:
                raise ToolError(
                    f"Item {target_id!r} is not in your assigned review batch {list(batch_ids)}."
                )
        if target_id in self.publication_decisions:
            remaining = list(self.unsettled_publication_ids())
            raise ToolError(
                f"Decision for item {target_id!r} was already recorded; remaining undecided items: {remaining}."
            )
        return target_id

    def record_publication_decision(self, exploration_id: str, verdict: PublicationCheck) -> None:
        """Store `verdict` for `exploration_id` and notify any waiting batch caller immediately."""
        self.publication_decisions[exploration_id] = verdict
        if self.on_publication_decided is not None:
            self.on_publication_decided(exploration_id, verdict)

    def unsettled_publication_ids(self) -> tuple[str, ...]:
        """Return item IDs in `active_batch_ids` that do not yet have a recorded decision."""
        return tuple(
            item_id
            for item_id in self.active_batch_ids
            if item_id not in self.publication_decisions
        )

    def stage_task_stop(self, exploration_item_id: str, confirmation: TaskStopConfirmation) -> None:
        """Validate `confirmation.condition` against the reviewed task revision and stage it for `apply_task_stop`."""
        assert self.current_revision is not None
        revision = self.current_revision
        if confirmation.condition not in revision.task_submission.constraints.stop_conditions:
            raise ToolError(
                "task_stop.condition must match a declared whole-task stop condition verbatim."
            )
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
        self.workflow.exploration_pool.append_record(
            exploration_item_id,
            (
                f"\n**Task stop condition reviewed (revision {revision.revision_number}):** {confirmation.condition}\n\n"
                f"{confirmation.reason}\n"
            ),
        )
        self.pending_task_stops[exploration_item_id] = (revision, confirmation)

    def apply_task_stop(self, exploration_item_id: str) -> bool:
        """Commit any staged `pending_task_stops[exploration_item_id]` after branch state is persisted."""
        staged = self.pending_task_stops.pop(exploration_item_id, None)
        if staged is None:
            return False
        revision, confirmation = staged
        return self.workflow.task.confirm_stop_condition(
            revision, confirmation.condition, confirmation.reason
        )
