# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""`SupervisorAgent` driving unified workflow authoring, live inner-session oversight, and promotion."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.session_monitor import (
    SessionSnapshot,
    build_monitored_session_context,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    coordinator_transcript_paths,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workgroup import Workgroup

from .tools import (
    SupervisionTurnDecision,
    commit_supervision_turn,
    create_workflow_candidate,
)

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow

__all__ = ["SupervisorAgent"]


class SupervisorAgent(BaseAgent):
    """Unified workflow architect and live inner-session lead in `RsiDefaultWorkflow`.

    `Supervisor` keeps one continuous auto-compacted conversation across diagnosis, direct workflow
    editing under `workspaces/<id>-<slug>/`, Bash-native inner-session operations, and iterative
    refinement while relying on an independent `Checker` for `mature` promotion and `finish`:

        attach ground-truth inner session paths, metric catalog, usage, & transcript paths
            --> render `supervisor/supervise.j2` (covers initial `#0` setup and ongoing supervision)
            --> inspect primary inner conversation transcripts, full modules/callers, & raw `artifacts/`
            --> `create_workflow_candidate` + edit `workspaces/<id>-<slug>/` & `record.md` directly
            --> start / hot-switch / reload / stop inner session directly via Bash
            --> `ask(SupervisionTurnDecision)` (`observe` / `retire_candidate` / `promote_candidate` / `finish`)
    """

    role_name = "Supervisor"
    step_models = (SupervisionTurnDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> None:
        """Bind candidate allocation and typed turn submission tools."""
        self.workflow = workflow
        self.reports = WatchdogReports(workflow.session_directory)
        self.review_number = workflow.checkpoint.supervisor_review_number
        self.review_path: Path | None = None
        self.active_candidate_id: str | None = None
        tools = [
            register_agent_tool(create_workflow_candidate, supervisor=self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "supervisor/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute supervision and authoring token spend to the active or observed candidate."""
        cid = self.active_candidate_id or self.workflow.checkpoint.observing_candidate_id
        return (cid,) if cid else ()

    async def run_supervision_turn(
        self,
        revision: TaskRevision,
        *,
        wake_reasons: tuple[str, ...],
        inner_snapshot: SessionSnapshot | None,
        feedback: str | None = None,
    ) -> SupervisionTurnDecision:
        """Execute one reactive supervision and workflow authoring turn in the continuous conversation."""
        self.review_number = len(self.reports.published_names()) + 1
        review_path = self.reports.start_review(self.agent_name, self.review_number)
        self.review_path = review_path
        self.active_candidate_id = self.workflow.checkpoint.observing_candidate_id

        await self.workflow.ensure_fresh_report()
        pool_items: list[ExplorationItem] = self.workflow.exploration_pool.list()
        from ...subflows.supervision_subflow import evaluate_rsi_stage_machine

        inner_context = build_monitored_session_context(
            self.workflow.session_directory.parent,
            self.workflow.checkpoint.active_inner_session,
        )
        rsi_stage = evaluate_rsi_stage_machine(
            self.workflow,
            inner_snapshot,
            inner_context,
            pre_deadline_woken="approaching_outer_time_budget" in wake_reasons,
        )
        self.workflow.checkpoint.current_stage = str(rsi_stage["stage"])
        outer_intent = operator_intent_file_path(self.workflow.session_directory)
        context = {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "operator_intent_path": outer_intent,
            "operator_intent_exists": outer_intent.is_file(),
            "coordinator_transcript_paths": coordinator_transcript_paths(
                self.workflow.session_directory
            ),
            "wake_reasons": wake_reasons,
            "rsi_stage": rsi_stage,
            "inner_snapshot": inner_snapshot.to_dict() if inner_snapshot is not None else None,
            "inner_context": inner_context,
            "active_inner_session": self.workflow.checkpoint.active_inner_session,
            "managed_inner_sessions": tuple(self.workflow.checkpoint.managed_inner_sessions),
            "observing_candidate_id": self.workflow.checkpoint.observing_candidate_id,
            "feedback": feedback,
            "baseline_path": self.workflow.baseline_workspace_path(),
            "pool_items": pool_items,
            "review_path": review_path,
            "workspaces_directory": self.workflow.workspaces_directory,
            "output_directory": self.workflow.session_directory.parent.resolve(),
            "reference_sessions": self.workflow.reference_sessions,
            "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
            "budget_status": self.workflow.task.budget_status(),
            "spend_telemetry": self.workflow.combined_spend_telemetry(),
            "create_tool": create_workflow_candidate.__name__,
            "tool": SupervisionTurnDecision.tool_name,
        }
        prompt = merge_prompts(
            [
                self.workflow.render_role_prompt(
                    "common/user.j2",
                    {
                        "viewer_workgroup": self.workgroup.workgroup_name,
                        "viewer_member": self.get_full_name(),
                    },
                ),
                self.workflow.render_role_prompt("supervisor/supervise.j2", context),
            ]
        )
        return await self.ask(
            prompt,
            SupervisionTurnDecision,
            step="supervise_workflow",
            validate=lambda item: commit_supervision_turn(self, item),
            retry_prompt=(
                f"Complete this turn and submit your decision via `{SupervisionTurnDecision.tool_name}`."
            ),
        )
