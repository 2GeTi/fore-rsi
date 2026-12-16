# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""`MaintainerAgent` executing the multi-step ForeRSI repository maintenance and PR review state machine."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    coordinator_transcript_paths,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.maintain.craft_audit import audit_fore_rsi_craft

from .tools import (
    BlankSlateDesignPlan,
    CraftAndSymmetrySelfAudit,
    HistoryAndImpactAudit,
    MaintenanceDeepIssueExcavation,
    MaintenanceTurnDecision,
    ModuleArchitectureSelfAudit,
    WorktreeImplementationReport,
    WorktreeVerificationReport,
    commit_maintenance_turn,
    create_maintenance_candidate,
    resolve_active_maintainer_worktree,
    validate_blank_slate_plan,
    validate_craft_and_symmetry_self_audit,
    validate_history_and_impact_audit,
    validate_maintenance_deep_issue_excavation,
    validate_module_architecture_self_audit,
    validate_worktree_implementation_report,
    validate_worktree_verification_report,
)

if TYPE_CHECKING:
    from ...workflow import ForersiMaintainWorkflow

__all__ = ["MaintainerAgent"]


class MaintainerAgent(BaseAgent):
    """Primary Layer-3 maintainer consolidating discoveries into blank-slate code or reviewing PRs.

    Multi-step state machine per cycle:
        Step 1 `maintainer/audit_history.j2`
            --> `ask(HistoryAndImpactAudit)` (`git log -S/-L`, `--reference` transcripts, symmetric paths)
            +-- ANY defect / `review_pr` / `Checker` or operator correction detected:
                  --> Step 2 `maintainer/excavate_deeper_issues.j2`
                      --> `ask(MaintenanceDeepIssueExcavation)` (sweep initial drafts, sibling modules & deeper root causes)
        Step 3 `maintainer/plan_design.j2`
            --> `ask(BlankSlateDesignPlan)` (single-owner directory layout, deletions, gate plan)
        [when `requires_new_worktree_execution=True`]
            --> Step 4 `maintainer/implement_worktree.j2`
                --> `create_maintenance_candidate` (isolated Git worktree) + edit/delete or check out PR
                --> `ask(WorktreeImplementationReport)`
            --> Step 5 `maintainer/audit_module_architecture.j2`
                --> live AST `craft_audit` telemetry + single-owner decomposition, anti-fragmentation,
                    top-down ordering, and code-aligned ASCII docstring audit (`ask(ModuleArchitectureSelfAudit)`)
            --> Step 6 `maintainer/audit_craft_and_symmetry.j2`
                --> deterministic `craft_audit` gate + 3-OS/4-harness symmetry, task-agnosticism, UI & bilingual docs
                --> `ask(CraftAndSymmetrySelfAudit)` (fix any hit in place before running test suites)
            --> Step 7 `maintainer/execute_worktree.j2`
                --> run full local verification gates (`cargo`, `pre-commit`, `twine`, `verify_e2e.py`)
                --> `ask(WorktreeVerificationReport)` (enforces local green gate & remote-PR authorization)
        Step 8 `maintainer/decide_turn.j2`
            --> `ask(MaintenanceTurnDecision)` (`continue_iteration` / `retire_candidate` / `promote_candidate` / `finish`)
    """

    role_name = "Maintainer"
    step_models = (
        HistoryAndImpactAudit,
        MaintenanceDeepIssueExcavation,
        BlankSlateDesignPlan,
        WorktreeImplementationReport,
        ModuleArchitectureSelfAudit,
        CraftAndSymmetrySelfAudit,
        WorktreeVerificationReport,
        MaintenanceTurnDecision,
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: ForersiMaintainWorkflow,
    ) -> None:
        """Bind worktree candidate creation and multi-step submission models."""
        self.workflow = workflow
        self.reports = WatchdogReports(workflow.session_directory)
        self.review_number = workflow.checkpoint.review_number
        self.review_path: Path | None = None
        self.active_candidate_id: str | None = workflow.checkpoint.active_candidate_id
        self.current_audit: HistoryAndImpactAudit | None = None
        self.current_excavation: MaintenanceDeepIssueExcavation | None = None
        self.current_plan: BlankSlateDesignPlan | None = None
        self.current_implementation: WorktreeImplementationReport | None = None
        self.current_architecture_audit: ModuleArchitectureSelfAudit | None = None
        self.current_craft_audit: CraftAndSymmetrySelfAudit | None = None
        self.current_verification: WorktreeVerificationReport | None = None
        tools = [register_agent_tool(create_maintenance_candidate, maintainer=self)]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "maintainer/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute maintainer token spend to the active worktree candidate."""
        candidate_id = self.active_candidate_id or self.workflow.checkpoint.active_candidate_id
        return (candidate_id,) if candidate_id else ()

    async def run_maintenance_cycle(
        self,
        revision: TaskRevision,
        *,
        wake_reasons: tuple[str, ...],
        feedback: str | None = None,
    ) -> MaintenanceTurnDecision:
        """Execute all sequential steps of one repository consolidation or PR review cycle."""
        intent_path = operator_intent_file_path(self.workflow.session_directory)
        intent_mtime_ns = intent_path.stat().st_mtime_ns if intent_path.is_file() else 0
        started_steering_revision = int(self.workflow.checkpoint.steering_revision)
        cycle_signature: list[object] = [
            int(revision.revision_number),
            feedback or "",
            intent_mtime_ns,
            started_steering_revision,
        ]
        cycle = self.workflow.start_resumable_cycle(
            self,
            revision_number=int(revision.revision_number),
            cycle_signature=cycle_signature,
            next_review_number=len(self.reports.published_names()) + 1,
        )
        self.review_number = cycle.review_number
        self.review_path = cycle.review_path
        self.current_audit = None
        self.current_excavation = None
        self.current_plan = None
        self.current_implementation = None
        self.current_architecture_audit = None
        self.current_craft_audit = None
        self.current_verification = None

        await self.workflow.ensure_fresh_report()
        base_context: dict[str, object] = {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "operator_intent_path": intent_path,
            "operator_intent_exists": intent_path.is_file(),
            "coordinator_transcript_paths": coordinator_transcript_paths(
                self.workflow.session_directory
            ),
            "wake_reasons": wake_reasons,
            "feedback": feedback,
            "repository_root": self.workflow.checkpoint.repository_root or str(Path.cwd()),
            "allow_remote_pr_actions": self.workflow.checkpoint.allow_remote_pr_actions,
            "pool_items": self.workflow.exploration_pool.list(),
            "workspaces_directory": self.workflow.workspaces_directory,
            "review_path": self.review_path,
            "reference_sessions": self.workflow.reference_sessions,
            "stop_conditions": tuple(revision.task_submission.constraints.stop_conditions),
            "create_tool": create_maintenance_candidate.__name__,
        }

        def sync_restored_candidate(
            item: WorktreeImplementationReport | WorktreeVerificationReport,
        ) -> None:
            self.active_candidate_id = item.candidate_id

        try:
            self.workflow.checkpoint.current_stage = "history_and_impact"
            audit = await cycle.run_step(
                "audit",
                HistoryAndImpactAudit,
                template="maintainer/audit_history.j2",
                context={**base_context, "step_tool": HistoryAndImpactAudit.tool_name},
                step="audit_history_and_impact",
                validate=lambda item: validate_history_and_impact_audit(self, item),
                retry_prompt=(
                    f"Complete historical and symmetric-path audit and submit `{HistoryAndImpactAudit.tool_name}`."
                ),
            )
            self.current_audit = audit

            if bool(
                (feedback and feedback.strip())
                or "operator_steering" in wake_reasons
                or audit.initial_issues_found
                or audit.mode in ("audit", "review_pr")
            ):
                self.workflow.checkpoint.current_stage = "deep_issue_excavation"
                self.current_excavation = await cycle.run_step(
                    "excavation",
                    MaintenanceDeepIssueExcavation,
                    template="maintainer/excavate_deeper_issues.j2",
                    context={
                        **base_context,
                        "audit": audit.model_dump(),
                        "step_tool": MaintenanceDeepIssueExcavation.tool_name,
                    },
                    step="excavate_earlier_and_deeper_issues",
                    validate=lambda item: validate_maintenance_deep_issue_excavation(self, item),
                    retry_prompt=(
                        f"Audit initial drafts and untouched sibling modules for deeper missed issues and submit `{MaintenanceDeepIssueExcavation.tool_name}`."
                    ),
                )

            excavation_dump = (
                self.current_excavation.model_dump()
                if self.current_excavation is not None
                else None
            )

            self.workflow.checkpoint.current_stage = "blank_slate_plan"
            plan = await cycle.run_step(
                "plan",
                BlankSlateDesignPlan,
                template="maintainer/plan_design.j2",
                context={
                    **base_context,
                    "pool_items": self.workflow.exploration_pool.list(),
                    "audit": audit.model_dump(),
                    "excavation": excavation_dump,
                    "step_tool": BlankSlateDesignPlan.tool_name,
                },
                step="plan_blank_slate_design",
                validate=lambda item: validate_blank_slate_plan(self, item),
                retry_prompt=(
                    f"Submit your blank-slate design and verification plan via `{BlankSlateDesignPlan.tool_name}`."
                ),
            )
            self.current_plan = plan

            implementation_dump: dict[str, object] | None = None
            architecture_audit_dump: dict[str, object] | None = None
            craft_audit_dump: dict[str, object] | None = None
            verification_dump: dict[str, object] | None = None
            if plan.requires_new_worktree_execution:
                self.workflow.checkpoint.current_stage = "worktree_implementation"
                implementation = await cycle.run_step(
                    "implementation",
                    WorktreeImplementationReport,
                    template="maintainer/implement_worktree.j2",
                    context={
                        **base_context,
                        "pool_items": self.workflow.exploration_pool.list(),
                        "audit": audit.model_dump(),
                        "excavation": excavation_dump,
                        "plan": plan.model_dump(),
                        "step_tool": WorktreeImplementationReport.tool_name,
                    },
                    step="implement_worktree_changes",
                    validate=lambda item: validate_worktree_implementation_report(self, item),
                    on_restored=sync_restored_candidate,
                    retry_prompt=(
                        f"Allocate/use the candidate worktree, complete code/doc changes and deletions, and submit `{WorktreeImplementationReport.tool_name}`."
                    ),
                )
                self.current_implementation = implementation
                implementation_dump = implementation.model_dump()

                worktree_root = resolve_active_maintainer_worktree(self)
                worktree_context = {
                    "active_worktree_path": str(worktree_root),
                }
                craft_telemetry = audit_fore_rsi_craft(
                    worktree_root,
                    target_paths=implementation.touched_or_reviewed_files,
                    expected_deleted_paths=[
                        *plan.superseded_paths_to_delete,
                        *implementation.deleted_paths,
                    ],
                ).format_markdown_summary()

                self.workflow.checkpoint.current_stage = "module_architecture_audit"
                architecture_audit = await cycle.run_step(
                    "architecture_audit",
                    ModuleArchitectureSelfAudit,
                    template="maintainer/audit_module_architecture.j2",
                    context={
                        **base_context,
                        **worktree_context,
                        "pool_items": self.workflow.exploration_pool.list(),
                        "audit": audit.model_dump(),
                        "excavation": excavation_dump,
                        "plan": plan.model_dump(),
                        "implementation": implementation_dump,
                        "craft_telemetry": craft_telemetry,
                        "step_tool": ModuleArchitectureSelfAudit.tool_name,
                    },
                    step="audit_module_architecture",
                    validate=lambda item: validate_module_architecture_self_audit(self, item),
                    retry_prompt=(
                        "Fix any hard `craft_audit` violation in place, resolve all AST structural "
                        f"advisories, and submit `{ModuleArchitectureSelfAudit.tool_name}`."
                    ),
                )
                self.current_architecture_audit = architecture_audit
                architecture_audit_dump = architecture_audit.model_dump()

                refreshed_craft_telemetry = audit_fore_rsi_craft(
                    worktree_root,
                    target_paths=implementation.touched_or_reviewed_files,
                    expected_deleted_paths=[
                        *plan.superseded_paths_to_delete,
                        *implementation.deleted_paths,
                    ],
                ).format_markdown_summary()

                self.workflow.checkpoint.current_stage = "craft_and_symmetry_audit"
                craft_audit = await cycle.run_step(
                    "craft_audit",
                    CraftAndSymmetrySelfAudit,
                    template="maintainer/audit_craft_and_symmetry.j2",
                    context={
                        **base_context,
                        **worktree_context,
                        "pool_items": self.workflow.exploration_pool.list(),
                        "audit": audit.model_dump(),
                        "excavation": excavation_dump,
                        "plan": plan.model_dump(),
                        "implementation": implementation_dump,
                        "architecture_audit": architecture_audit_dump,
                        "craft_telemetry": refreshed_craft_telemetry,
                        "step_tool": CraftAndSymmetrySelfAudit.tool_name,
                    },
                    step="audit_craft_and_symmetry",
                    validate=lambda item: validate_craft_and_symmetry_self_audit(self, item),
                    retry_prompt=(
                        f"Execute symmetry, task-agnosticism, UI, and doc checks across the worktree and submit `{CraftAndSymmetrySelfAudit.tool_name}`."
                    ),
                )
                self.current_craft_audit = craft_audit
                craft_audit_dump = craft_audit.model_dump()

                self.workflow.checkpoint.current_stage = "worktree_and_gates"
                verification = await cycle.run_step(
                    "verification",
                    WorktreeVerificationReport,
                    template="maintainer/execute_worktree.j2",
                    context={
                        **base_context,
                        **worktree_context,
                        "pool_items": self.workflow.exploration_pool.list(),
                        "audit": audit.model_dump(),
                        "excavation": excavation_dump,
                        "plan": plan.model_dump(),
                        "implementation": implementation_dump,
                        "architecture_audit": architecture_audit_dump,
                        "craft_audit": craft_audit_dump,
                        "step_tool": WorktreeVerificationReport.tool_name,
                    },
                    step="execute_worktree_and_gates",
                    validate=lambda item: validate_worktree_verification_report(self, item),
                    on_restored=sync_restored_candidate,
                    retry_prompt=(
                        f"Run the full local verification suite inside the candidate worktree and submit `{WorktreeVerificationReport.tool_name}`."
                    ),
                )
                self.current_verification = verification
                verification_dump = verification.model_dump()

            self.workflow.checkpoint.current_stage = "settlement"
            decision = await cycle.run_step(
                None,
                MaintenanceTurnDecision,
                template="maintainer/decide_turn.j2",
                context={
                    **base_context,
                    "active_worktree_path": str(resolve_active_maintainer_worktree(self)),
                    "pool_items": self.workflow.exploration_pool.list(),
                    "audit": audit.model_dump(),
                    "excavation": excavation_dump,
                    "plan": plan.model_dump(),
                    "implementation": implementation_dump,
                    "architecture_audit": architecture_audit_dump,
                    "craft_audit": craft_audit_dump,
                    "verification": verification_dump,
                    "tool": MaintenanceTurnDecision.tool_name,
                },
                step="commit_maintenance_decision",
                validate=lambda item: commit_maintenance_turn(self, item),
                retry_prompt=f"Finalize this cycle via `{MaintenanceTurnDecision.tool_name}`.",
            )
            self.workflow.checkpoint.pending_cycle_state.clear()
            return decision
        finally:
            self.current_audit = None
            self.current_excavation = None
            self.current_plan = None
            self.current_implementation = None
            self.current_architecture_audit = None
            self.current_craft_audit = None
            self.current_verification = None
