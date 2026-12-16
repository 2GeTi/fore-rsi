# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Independent blind `CheckerAgent` executing 4-pass full-module ForeRSI repository and PR audits."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    coordinator_transcript_paths,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.maintain.craft_audit import audit_fore_rsi_craft

from .tools import (
    MaintenanceCheckDecision,
    Pass1FunctionalReview,
    Pass2ArchitectureAndAgnosticismReview,
    Pass3CraftUiAndDocsReview,
    validate_maintenance_check,
    validate_pass1_functional_review,
    validate_pass2_architecture_review,
    validate_pass3_craft_and_docs_review,
)

if TYPE_CHECKING:
    from ...workflow import ForersiMaintainWorkflow
    from ..maintainer.tools import MaintenanceTurnDecision

__all__ = ["CheckerAgent"]


class CheckerAgent(BaseAgent):
    """Independent 4-pass auditor verifying repository consolidations and PR reviews step by step.

    Four-pass blind audit flow:
        `reset_conversation` (fresh blind context)
            --> Pass 1 `checker/pass1_functional.j2`
                --> `ask(Pass1FunctionalReview)` (motivation/premise, full-module reads, failure & symmetric paths)
            --> Pass 2 `checker/pass2_architecture.j2`
                --> `ask(Pass2ArchitectureAndAgnosticismReview)` (`git log -S/-L`, blank-slate subtraction,
                                                                  single-owner layout, optimization-task-agnosticism)
            --> Pass 3 `checker/pass3_craft_and_docs.j2`
                --> `ask(Pass3CraftUiAndDocsReview)` (command-backed `_foo`/naming/ordering/SPDX/ASCII-docstring,
                                                      UI/copy, anti-buzzword prose, bold-free EN/ZH docs)
            --> Pass 4 `checker/pass4_verdict.j2`
                --> `ask(MaintenanceCheckDecision)` (local verification gates, PR auth boundary, deterministic
                                                      zero-defect gate blocking `approved=True` if Passes 1–3 failed)
    """

    role_name = "Checker"
    step_models = (
        Pass1FunctionalReview,
        Pass2ArchitectureAndAgnosticismReview,
        Pass3CraftUiAndDocsReview,
        MaintenanceCheckDecision,
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: ForersiMaintainWorkflow,
    ) -> None:
        """Register 4-pass blind review schemas and render Checker system instructions."""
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
        """Attribute audit token spend to the candidate worktree currently under review."""
        return (self.active_candidate_id,) if self.active_candidate_id else ()

    async def review_maintenance_submission(
        self,
        revision: TaskRevision,
        *,
        decision: MaintenanceTurnDecision,
        candidate: ExplorationItem | None,
    ) -> MaintenanceCheckDecision:
        """Execute a fresh-context 4-pass full-module blind review on `candidate` or `finish`."""
        await self.agent_runtime.reset_conversation()
        self.active_candidate_id = candidate.exploration_id if candidate is not None else None
        try:
            record_path = None
            candidate_worktree: Path | None = None
            if candidate is not None and candidate.exploration_id is not None:
                item_directory = self.workflow.exploration_pool.item_directory(
                    candidate.exploration_id,
                    candidate.name,
                )
                record_path = (item_directory / candidate.exploration_record_path).resolve()
                if candidate.code_workspace_path and Path(candidate.code_workspace_path).is_dir():
                    candidate_worktree = Path(candidate.code_workspace_path).resolve()
            resolved_repository_root = self.workflow.checkpoint.repository_root or str(Path.cwd())
            audit_base = candidate_worktree or Path(resolved_repository_root).resolve()
            craft_telemetry = audit_fore_rsi_craft(audit_base).format_markdown_summary()
            intent_path = operator_intent_file_path(self.workflow.session_directory)
            base_context: dict[str, object] = {
                "revision": revision.revision_number,
                "task_file": revision.revision_file_path.resolve(),
                "operator_intent_path": intent_path if intent_path.is_file() else None,
                "coordinator_transcript_paths": coordinator_transcript_paths(
                    self.workflow.session_directory
                ),
                "maintenance_mode": self.workflow.checkpoint.active_mode,
                "is_finish": decision.action == "finish",
                "candidate": candidate,
                "record_path": record_path,
                "report_path": decision.report_path,
                "analysis_summary": decision.analysis_summary,
                "experiment_summary": decision.experiment_summary,
                "confirmed_stop_condition": decision.confirmed_stop_condition,
                "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
                "repository_root": resolved_repository_root,
                "allow_remote_pr_actions": self.workflow.checkpoint.allow_remote_pr_actions,
                "pool_items": self.workflow.exploration_pool.list(),
                "craft_telemetry": craft_telemetry,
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
                        "checker/pass1_functional.j2",
                        {**base_context, "step_tool": Pass1FunctionalReview.tool_name},
                    ),
                ]
            )
            pass1 = await self.ask(
                pass1_prompt,
                Pass1FunctionalReview,
                step="pass1_functional_and_symmetric_review",
                validate=lambda item: validate_pass1_functional_review(
                    self.workflow,
                    item,
                    base_directory=audit_base,
                ),
                retry_prompt=f"Read complete owning and caller modules and submit `{Pass1FunctionalReview.tool_name}`.",
            )

            pass2_prompt = self.workflow.render_role_prompt(
                "checker/pass2_architecture.j2",
                {
                    **base_context,
                    "pass1": pass1.model_dump(),
                    "step_tool": Pass2ArchitectureAndAgnosticismReview.tool_name,
                },
            )
            pass2 = await self.ask(
                pass2_prompt,
                Pass2ArchitectureAndAgnosticismReview,
                step="pass2_architecture_and_task_agnosticism_review",
                validate=lambda item: validate_pass2_architecture_review(
                    self.workflow,
                    item,
                    base_directory=audit_base,
                ),
                retry_prompt=(
                    f"Inspect historical invariants, blank-slate subtraction, and optimization-task-agnosticism, then submit `{Pass2ArchitectureAndAgnosticismReview.tool_name}`."
                ),
            )

            pass3_prompt = self.workflow.render_role_prompt(
                "checker/pass3_craft_and_docs.j2",
                {
                    **base_context,
                    "pass1": pass1.model_dump(),
                    "pass2": pass2.model_dump(),
                    "step_tool": Pass3CraftUiAndDocsReview.tool_name,
                },
            )
            combined_inspected: Sequence[str] = (
                *pass1.complete_modules_read,
                *pass2.inspected_files,
            )
            pass3 = await self.ask(
                pass3_prompt,
                Pass3CraftUiAndDocsReview,
                step="pass3_code_ui_and_docs_craft_review",
                validate=lambda item: validate_pass3_craft_and_docs_review(
                    self.workflow,
                    item,
                    base_directory=audit_base,
                    inspected_paths=combined_inspected,
                ),
                retry_prompt=(
                    f"Run concrete checks for `_foo`, naming, SPDX headers, docstrings, UI/buzzwords, and bold-free EN/ZH docs, then submit `{Pass3CraftUiAndDocsReview.tool_name}`."
                ),
            )

            pass4_prompt = self.workflow.render_role_prompt(
                "checker/pass4_verdict.j2",
                {
                    **base_context,
                    "pass1": pass1.model_dump(),
                    "pass2": pass2.model_dump(),
                    "pass3": pass3.model_dump(),
                    "tool": MaintenanceCheckDecision.tool_name,
                },
            )
            return await self.ask(
                pass4_prompt,
                MaintenanceCheckDecision,
                step="pass4_gates_and_final_verdict",
                validate=lambda item: validate_maintenance_check(
                    self.workflow,
                    item,
                    pass1=pass1,
                    pass2=pass2,
                    pass3=pass3,
                ),
                retry_prompt=(
                    f"Verify local gates and PR authorization and submit your consistent verdict via `{MaintenanceCheckDecision.tool_name}`."
                ),
            )
        finally:
            self.active_candidate_id = None
