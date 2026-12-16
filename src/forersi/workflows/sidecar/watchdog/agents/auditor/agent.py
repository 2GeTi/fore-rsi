# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous warm `AuditorAgent` executing 4-step session oversight and staging blind-checked interventions."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    knowledge_template_path,
)
from forersi.workflow_runtimes.knowledge_trees import KnowledgeTreeDiff
from forersi.workflow_runtimes.session_monitor import (
    SessionSnapshot,
    build_monitored_session_context,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import operator_intent_file_path
from forersi.workflow_runtimes.workgroup import Workgroup

from .tools import (
    WatchdogAuditDecision,
    WatchdogDeepIssueExcavation,
    WatchdogDynamicsDiagnosis,
    WatchdogEvidenceAudit,
    commit_watchdog_audit,
    stage_knowledge_intervention,
    validate_watchdog_deep_issue_excavation,
    validate_watchdog_dynamics_diagnosis,
    validate_watchdog_evidence_audit,
)

if TYPE_CHECKING:
    from ...workflow import SidecarWatchdogWorkflow

__all__ = ["AuditorAgent"]


class AuditorAgent(BaseAgent):
    """Stateful 4-step oversight lead diagnosing bottlenecks, steering peers, and staging verified repairs.

    `Auditor` maintains one continuous auto-compacted conversation across the session's lifetime and
    executes a checkpointed multi-step state machine on each wakeup so raw transcripts, evaluation parity,
    and deeper sibling root causes are never skimmed:

        Step 1 `auditor/inspect_evidence.j2`
            --> `ask(WatchdogEvidenceAudit)` (raw transcripts, `artifacts/`, 100% workload parity, `discovered_issues`)
        Step 2 `auditor/diagnose_dynamics.j2`
            --> `ask(WatchdogDynamicsDiagnosis)` (plateau vs jumps, unmerged leaders, screening speed, quotas & craft)
            +-- ANY issue / inaccurate measurement / unmerged leader / stagnation / `feedback` detected:
                  --> Step 3 `auditor/excavate_deeper_issues.j2`
                      --> `ask(WatchdogDeepIssueExcavation)` (sweep untouched sibling roles, earlier nodes & KB)
        Step 4 `auditor/review.j2`
            --> write `<draft_report_path>` + `ask(WatchdogAuditDecision)` (`observe` with nudges/directions,
                                                                            or blind-checked `intervene`)
    """

    role_name = "Auditor"
    step_models = (
        WatchdogEvidenceAudit,
        WatchdogDynamicsDiagnosis,
        WatchdogDeepIssueExcavation,
        WatchdogAuditDecision,
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> None:
        """Bind `stage_knowledge_intervention` and 4-step `Auditor` submission models."""
        self.workflow = workflow
        self.review_number = workflow.checkpoint.review_number
        self.current_draft_report_path: Path | None = None
        self.last_validated_diff: KnowledgeTreeDiff | None = None
        self.current_evidence: WatchdogEvidenceAudit | None = None
        self.current_diagnosis: WatchdogDynamicsDiagnosis | None = None
        self.current_excavation: WatchdogDeepIssueExcavation | None = None
        tools = [
            register_agent_tool(stage_knowledge_intervention, auditor=self),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def refresh_system_prompt(self) -> None:
        """Render or refresh `Auditor` system instructions against active prompt directories."""
        self.update_system_prompt(
            merge_prompts(
                [
                    self.workflow.render_role_prompt("common/system.j2"),
                    self.workflow.render_role_prompt(
                        "auditor/system.j2",
                        {
                            "role_name": self.role_name,
                            "domain_template_path": knowledge_template_path(
                                KNOWLEDGE_KIND, language="en"
                            ),
                            "meta_template_path": knowledge_template_path(
                                META_KNOWLEDGE_KIND, language="en"
                            ),
                        },
                    ),
                ]
            )
        )

    async def run_audit_turn(
        self,
        revision: TaskRevision,
        *,
        target_session_dir: Path,
        wake_reasons: tuple[str, ...],
        target_snapshot: SessionSnapshot | None,
        feedback: str | None = None,
    ) -> tuple[WatchdogAuditDecision, Path, dict[str, object]]:
        """Execute one checkpointed multi-step `Auditor` turn and return `(decision, draft_report_path, target_context)`."""
        sidecar_intent = operator_intent_file_path(self.workflow.session_directory)
        target_intent = operator_intent_file_path(target_session_dir)
        intent_mtime_ns = max(
            sidecar_intent.stat().st_mtime_ns if sidecar_intent.is_file() else 0,
            target_intent.stat().st_mtime_ns if target_intent.is_file() else 0,
        )
        started_steering_revision = int(self.workflow.checkpoint.steering_revision)
        target_signature: list[object] | None = (
            [
                target_snapshot.session_name,
                target_snapshot.state,
                target_snapshot.settled_items,
                target_snapshot.mature_items,
                target_snapshot.failed_attempts,
            ]
            if target_snapshot is not None
            else None
        )
        cycle_signature: list[object] = [
            int(revision.revision_number),
            str(target_session_dir.resolve()),
            feedback or "",
            intent_mtime_ns,
            started_steering_revision,
            target_signature,
        ]
        cycle = self.workflow.start_resumable_cycle(
            self,
            revision_number=int(revision.revision_number),
            cycle_signature=cycle_signature,
            next_review_number=self.workflow.checkpoint.review_number + 1,
            path_key="draft_report_path",
        )
        self.review_number = cycle.review_number
        draft_report_path = cycle.review_path
        self.current_draft_report_path = draft_report_path
        self.current_evidence = None
        self.current_diagnosis = None
        self.current_excavation = None

        target_context = (
            build_monitored_session_context(
                target_session_dir.parent,
                str(target_session_dir),
            )
            or {}
        )
        has_target_records = bool(
            target_context.get("all_transcript_paths")
            or target_context.get("nodes_summary")
            or (target_session_dir / "explorations" / "lineage.sqlite3").is_file()
        )
        parent = self.workflow.attached_parent
        target_task_file = revision.revision_file_path.resolve()
        live_queues: dict[str, object] = {}
        if parent is not None:
            if parent.task.current_task is not None:
                target_task_file = parent.task.current_task.revision_file_path.resolve()
            experiment_subflow = getattr(parent, "experiments", None)
            if experiment_subflow is not None and hasattr(experiment_subflow, "entries"):
                live_queues["experiment_entries"] = [
                    {
                        "item_id": item_id,
                        "phase": entry.phase,
                        "leased_units": list(entry.leased_units),
                    }
                    for item_id, entry in experiment_subflow.entries.items()
                ]
            exploration_subflow = getattr(parent, "exploration", None)
            if exploration_subflow is not None:
                live_queues["settled_candidates_total"] = getattr(
                    exploration_subflow, "settled_candidates_total", 0
                )
                live_queues["unpromoted_settled_streak"] = getattr(
                    exploration_subflow, "unpromoted_settled_streak", 0
                )
                live_queues["ready_to_conclude"] = list(
                    getattr(exploration_subflow, "ready_to_conclude", ())
                )

        base_context: dict[str, object] = {
            "revision": revision.revision_number,
            "task_file": target_task_file,
            "review_number": self.review_number,
            "draft_report_path": draft_report_path.resolve(),
            "target_session_dir": target_session_dir.resolve(),
            "is_attached": parent is not None,
            "wake_reasons": wake_reasons,
            "target_snapshot": target_snapshot.to_dict() if target_snapshot else None,
            "target_context": target_context,
            "live_queues": live_queues,
            "active_staged_candidate_id": self.workflow.checkpoint.active_candidate_id,
            "staged_items": self.workflow.exploration_pool.list(),
            "feedback": feedback,
            "stage_tool": stage_knowledge_intervention.__name__,
            "tool": WatchdogAuditDecision.tool_name,
        }
        try:
            self.workflow.checkpoint.current_stage = "evidence_inspection"
            evidence = await cycle.run_step(
                "evidence",
                WatchdogEvidenceAudit,
                template="auditor/inspect_evidence.j2",
                context={**base_context, "step_tool": WatchdogEvidenceAudit.tool_name},
                step=f"watchdog_evidence_{self.review_number}",
                validate=lambda item: validate_watchdog_evidence_audit(
                    self,
                    item,
                    target_dir=target_session_dir,
                    has_target_records=has_target_records,
                ),
                retry_prompt=(
                    f"Read raw target transcripts, artifacts, and evaluation harnesses and submit `{WatchdogEvidenceAudit.tool_name}`."
                ),
            )
            self.current_evidence = evidence

            self.workflow.checkpoint.current_stage = "dynamics_diagnosis"
            diagnosis = await cycle.run_step(
                "diagnosis",
                WatchdogDynamicsDiagnosis,
                template="auditor/diagnose_dynamics.j2",
                context={
                    **base_context,
                    "evidence": evidence.model_dump(),
                    "step_tool": WatchdogDynamicsDiagnosis.tool_name,
                },
                step=f"watchdog_dynamics_{self.review_number}",
                validate=lambda item: validate_watchdog_dynamics_diagnosis(self, item),
                retry_prompt=(
                    f"Diagnose all 4 research dynamics dimensions and submit `{WatchdogDynamicsDiagnosis.tool_name}`."
                ),
            )
            self.current_diagnosis = diagnosis

            any_issue_discovered = bool(
                evidence.discovered_issues
                or not evidence.evaluation_complete_and_accurate
                or evidence.inaccurate_node_ids
                or evidence.abandoned_fixable_failure_ids
                or diagnosis.discovered_issues
                or diagnosis.unmerged_leader_ids
                or diagnosis.stagnating_in_shallow_tweaks
                or (feedback and feedback.strip())
                or "operator_steering" in wake_reasons
            )
            if any_issue_discovered:
                self.workflow.checkpoint.current_stage = "deep_issue_excavation"
                self.current_excavation = await cycle.run_step(
                    "excavation",
                    WatchdogDeepIssueExcavation,
                    template="auditor/excavate_deeper_issues.j2",
                    context={
                        **base_context,
                        "evidence": evidence.model_dump(),
                        "diagnosis": diagnosis.model_dump(),
                        "step_tool": WatchdogDeepIssueExcavation.tool_name,
                    },
                    step=f"watchdog_excavation_{self.review_number}",
                    validate=lambda item: validate_watchdog_deep_issue_excavation(
                        self,
                        item,
                        target_dir=target_session_dir,
                        has_target_records=has_target_records,
                    ),
                    retry_prompt=(
                        f"Inspect untouched sibling roles and earlier node records for deeper missed issues and submit `{WatchdogDeepIssueExcavation.tool_name}`."
                    ),
                )

            self.workflow.checkpoint.current_stage = "action_settlement"
            decision = await cycle.run_step(
                "decision",
                WatchdogAuditDecision,
                template="auditor/review.j2",
                context={
                    **base_context,
                    "active_staged_candidate_id": self.workflow.checkpoint.active_candidate_id,
                    "staged_items": self.workflow.exploration_pool.list(),
                    "evidence": evidence.model_dump(),
                    "diagnosis": diagnosis.model_dump(),
                    "excavation": (
                        self.current_excavation.model_dump()
                        if self.current_excavation is not None
                        else None
                    ),
                },
                step=f"watchdog_review_{self.review_number}",
                validate=lambda item: commit_watchdog_audit(self, item),
                on_restored=lambda item: commit_watchdog_audit(self, item),
                retry_prompt=(
                    f"Write your review to `{draft_report_path}` and submit a consistent action via `{WatchdogAuditDecision.tool_name}`."
                ),
            )
            return decision, draft_report_path, target_context
        finally:
            self.current_evidence = None
            self.current_diagnosis = None
            self.current_excavation = None
