# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent 3-pass `CheckerAgent` auditing `Supervisor` `mature` promotions and `finish` requests."""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.loader import load_workflow_class_from_directory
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
from forersi.workflows.maintain.craft_audit import audit_fore_rsi_craft

from .tools import (
    InnerEvidenceAndDynamicsAudit,
    WorkflowCheckDecision,
    WorkflowCodeAndCraftAudit,
    validate_inner_evidence_and_dynamics_audit,
    validate_workflow_check,
    validate_workflow_code_and_craft_audit,
)

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow
    from ..supervisor.tools import SupervisionTurnDecision

__all__ = ["CheckerAgent"]


class CheckerAgent(BaseAgent):
    """Independent 3-pass auditor verifying candidate workflow quality and inner empirical evidence.

    `Checker` wakes only on `promote_candidate` (`mature` settlement) and `finish`, resetting its
    conversation before every audit and executing three focused sequential passes so neither workflow
    code/prompt craft nor raw inner empirical evidence is skimmed:

        `reset_conversation` (fresh independent audit context)
            --> Pass 1 `checker/pass1_code_and_craft.j2`
                --> `ask(WorkflowCodeAndCraftAudit)` (full candidate `.py`/`.j2` reads, Bash load/lint,
                                                      three-way split, optimization-task-agnosticism, zero `_foo`/buzzwords)
            --> Pass 2 `checker/pass2_inner_evidence.j2`
                --> `ask(InnerEvidenceAndDynamicsAudit)` (raw inner transcripts/`artifacts/`/`lineage.sqlite3`,
                                                          100% workload parity, real frontier velocity & synthesis)
            --> Pass 3 `checker/check_workflow.j2`
                --> `ask(WorkflowCheckDecision)` (deterministic cross-pass gate blocking `approved=True`
                                                  whenever Pass 1 or Pass 2 recorded defects)
    """

    role_name = "Checker"
    step_models = (
        WorkflowCodeAndCraftAudit,
        InnerEvidenceAndDynamicsAudit,
        WorkflowCheckDecision,
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> None:
        """Register 3-pass `Checker` MCP submissions and render Checker instructions."""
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
        """Run a fresh-context 3-pass independent audit on `candidate` (`promote_candidate`) or `finish`."""
        await self.agent_runtime.reset_conversation()
        self.active_candidate_id = candidate.exploration_id if candidate is not None else None
        try:
            record_path = None
            candidate_dir: Path | None = None
            inherited_prompt_directories: list[str] = []
            if candidate is not None and candidate.exploration_id is not None:
                item_directory = self.workflow.exploration_pool.item_directory(
                    candidate.exploration_id,
                    candidate.name,
                )
                record_path = (item_directory / candidate.exploration_record_path).resolve()
                if candidate.code_workspace_path and Path(candidate.code_workspace_path).is_dir():
                    candidate_dir = Path(candidate.code_workspace_path).resolve()
                    with suppress(Exception):
                        loaded_class = load_workflow_class_from_directory(candidate_dir)
                        for prompt_dir in getattr(loaded_class, "prompts_dirs", ()):
                            resolved_prompt_dir = Path(prompt_dir).resolve()
                            if (
                                resolved_prompt_dir.is_dir()
                                and not resolved_prompt_dir.is_relative_to(candidate_dir)
                            ):
                                inherited_prompt_directories.append(str(resolved_prompt_dir))

            self.workflow.sync_inner_session_candidate_bindings()
            candidate_sessions = (
                tuple(
                    self.workflow.checkpoint.candidate_inner_sessions.get(
                        candidate.exploration_id, ()
                    )
                )
                if candidate is not None and candidate.exploration_id is not None
                else ()
            )
            primary_inner_session = self.workflow.checkpoint.active_inner_session or (
                candidate_sessions[-1] if candidate_sessions else None
            )
            inner_context = build_monitored_session_context(
                self.workflow.session_directory.parent,
                primary_inner_session,
            )
            inner_session_directory = (
                Path(str(inner_context["session_directory"])).resolve()
                if isinstance(inner_context, dict) and inner_context.get("session_directory")
                else None
            )
            has_inner_records = bool(
                isinstance(inner_context, dict)
                and (
                    inner_context.get("all_transcript_paths") or inner_context.get("nodes_summary")
                )
            )
            craft_telemetry = (
                audit_fore_rsi_craft(candidate_dir).format_markdown_summary()
                if candidate_dir is not None and candidate_dir.is_dir()
                else ""
            )
            outer_intent_path = operator_intent_file_path(self.workflow.session_directory)
            base_context = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "operator_intent_path": outer_intent_path if outer_intent_path.is_file() else None,
                "coordinator_transcript_paths": coordinator_transcript_paths(
                    self.workflow.session_directory
                ),
                "is_finish": decision.action == "finish",
                "candidate": candidate,
                "record_path": record_path,
                "craft_telemetry": craft_telemetry,
                "inherited_prompt_directories": tuple(inherited_prompt_directories),
                "analysis_summary": decision.analysis_summary,
                "experiment_summary": decision.experiment_summary,
                "proposed_measurements": [
                    measurement.model_dump(mode="json") for measurement in decision.measurements
                ],
                "confirmed_stop_condition": decision.confirmed_stop_condition,
                "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
                "active_inner_session": primary_inner_session,
                "output_directory": self.workflow.session_directory.parent.resolve(),
                "managed_inner_sessions": tuple(self.workflow.checkpoint.managed_inner_sessions),
                "candidate_inner_sessions": dict(self.workflow.checkpoint.candidate_inner_sessions),
                "inner_snapshot": inner_snapshot.to_dict() if inner_snapshot is not None else None,
                "inner_context": inner_context,
                "spend_telemetry": self.workflow.combined_spend_telemetry(),
                "baseline_path": self.workflow.baseline_workspace_path(),
                "pool_items": self.workflow.exploration_pool.list(),
            }
            user_header = self.workflow.render_role_prompt(
                "common/user.j2",
                {
                    "viewer_workgroup": self.workgroup.workgroup_name,
                    "viewer_member": self.get_full_name(),
                    "include_shared_messages": False,
                },
            )
            pass1_prompt = merge_prompts(
                [
                    user_header,
                    self.workflow.render_role_prompt(
                        "checker/pass1_code_and_craft.j2",
                        {**base_context, "step_tool": WorkflowCodeAndCraftAudit.tool_name},
                    ),
                ]
            )
            pass1 = await self.ask(
                pass1_prompt,
                WorkflowCodeAndCraftAudit,
                step="pass1_workflow_code_and_craft_audit",
                validate=lambda item: validate_workflow_code_and_craft_audit(
                    self.workflow,
                    item,
                    candidate_directory=candidate_dir,
                ),
                retry_prompt=(
                    f"Read complete candidate workflow files, verify load/render/lints in Bash, and submit `{WorkflowCodeAndCraftAudit.tool_name}`."
                ),
            )

            pass2_prompt = self.workflow.render_role_prompt(
                "checker/pass2_inner_evidence.j2",
                {
                    **base_context,
                    "pass1": pass1.model_dump(),
                    "step_tool": InnerEvidenceAndDynamicsAudit.tool_name,
                },
            )
            pass2 = await self.ask(
                pass2_prompt,
                InnerEvidenceAndDynamicsAudit,
                step="pass2_inner_evidence_and_dynamics_audit",
                validate=lambda item: validate_inner_evidence_and_dynamics_audit(
                    self.workflow,
                    item,
                    has_inner_records=has_inner_records,
                    inner_session_directory=inner_session_directory,
                ),
                retry_prompt=(
                    f"Inspect raw inner session transcripts, artifacts, and deliverables firsthand and submit `{InnerEvidenceAndDynamicsAudit.tool_name}`."
                ),
            )

            pass3_prompt = self.workflow.render_role_prompt(
                "checker/check_workflow.j2",
                {
                    **base_context,
                    "pass1": pass1.model_dump(),
                    "pass2": pass2.model_dump(),
                    "tool": WorkflowCheckDecision.tool_name,
                },
            )
            return await self.ask(
                pass3_prompt,
                WorkflowCheckDecision,
                step="check_workflow",
                validate=lambda item: validate_workflow_check(
                    self.workflow,
                    item,
                    pass1=pass1,
                    pass2=pass2,
                ),
                retry_prompt=(
                    f"Synthesize Pass 1 and Pass 2 consistently and submit your verdict via "
                    f"`{WorkflowCheckDecision.tool_name}`."
                ),
            )
        finally:
            self.active_candidate_id = None
