# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent `CheckerAgent` auditing `Supervisor` `mature` promotions and `finish` requests."""

from __future__ import annotations

from typing import TYPE_CHECKING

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
from forersi.workflow_runtimes.workgroup import Workgroup

from .tools import WorkflowCheckDecision, validate_workflow_check

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow
    from ..supervisor.tools import SupervisionTurnDecision

__all__ = ["CheckerAgent"]


class CheckerAgent(BaseAgent):
    """Independent auditor verifying candidate workflow quality and inner empirical evidence.

    `Checker` wakes only on `promote_candidate` (`mature` settlement) and `finish`, resetting its
    conversation before every audit so architectural bloat, missed symmetric paths, prompt walls,
    or survivorship-biased inner metrics are reviewed without author confirmation bias:

        `reset_conversation` (fresh independent audit context)
            --> render `checker/check_workflow.j2` (candidate file paths & live inner session paths)
            --> read full candidate files, callers, `record.md`, & raw inner `ExplorationPool` / `artifacts/`
            --> `ask(WorkflowCheckDecision)` (`approved=True` -> `mature` / `COMPLETED`;
                                              `approved=False` -> immediate `Supervisor` rework)
    """

    role_name = "Checker"
    step_models = (WorkflowCheckDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> None:
        """Register `WorkflowCheckDecision` MCP submission and render Checker instructions."""
        self.workflow = workflow
        self.active_candidate_id: str | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "checker/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute audit token spend to the candidate workflow currently under review."""
        return (self.active_candidate_id,) if self.active_candidate_id else ()

    async def review_workflow_submission(
        self,
        revision: TaskRevision,
        *,
        decision: SupervisionTurnDecision,
        candidate: ExplorationItem | None,
        inner_snapshot: SessionSnapshot | None,
    ) -> WorkflowCheckDecision:
        """Run a fresh-context independent audit on `candidate` (`promote_candidate`) or `finish`."""
        await self.agent_runtime.reset_conversation()
        self.active_candidate_id = candidate.exploration_id if candidate is not None else None
        try:
            record_path = None
            if candidate is not None and candidate.exploration_id is not None:
                item_dir = self.workflow.exploration_pool.item_directory(
                    candidate.exploration_id,
                    candidate.name,
                )
                record_path = (item_dir / candidate.exploration_record_path).resolve()

            self.workflow.sync_inner_session_candidate_bindings()
            cand_sessions = (
                tuple(
                    self.workflow.checkpoint.candidate_inner_sessions.get(
                        candidate.exploration_id, ()
                    )
                )
                if candidate is not None and candidate.exploration_id is not None
                else ()
            )
            primary_inner = self.workflow.checkpoint.active_inner_session or (
                cand_sessions[-1] if cand_sessions else None
            )
            inner_context = build_monitored_session_context(
                self.workflow.session_directory.parent,
                primary_inner,
            )
            outer_intent = operator_intent_file_path(self.workflow.session_directory)
            context = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "operator_intent_path": outer_intent if outer_intent.is_file() else None,
                "coordinator_transcript_paths": coordinator_transcript_paths(
                    self.workflow.session_directory
                ),
                "is_finish": decision.action == "finish",
                "candidate": candidate,
                "record_path": record_path,
                "analysis_summary": decision.analysis_summary,
                "experiment_summary": decision.experiment_summary,
                "proposed_measurements": [m.model_dump(mode="json") for m in decision.measurements],
                "confirmed_stop_condition": decision.confirmed_stop_condition,
                "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
                "active_inner_session": primary_inner,
                "output_directory": self.workflow.session_directory.parent.resolve(),
                "managed_inner_sessions": tuple(self.workflow.checkpoint.managed_inner_sessions),
                "candidate_inner_sessions": dict(self.workflow.checkpoint.candidate_inner_sessions),
                "inner_snapshot": inner_snapshot.to_dict() if inner_snapshot is not None else None,
                "inner_context": inner_context,
                "spend_telemetry": self.workflow.combined_spend_telemetry(),
                "baseline_path": self.workflow.baseline_workspace_path(),
                "pool_items": self.workflow.exploration_pool.list(),
                "tool": WorkflowCheckDecision.tool_name,
            }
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
                    self.workflow.render_role_prompt("checker/check_workflow.j2", context),
                ]
            )
            return await self.ask(
                prompt,
                WorkflowCheckDecision,
                step="check_workflow",
                validate=lambda item: validate_workflow_check(self.workflow, item),
                retry_prompt=(
                    f"Complete your independent audit and submit your verdict via "
                    f"`{WorkflowCheckDecision.tool_name}`."
                ),
            )
        finally:
            self.active_candidate_id = None
