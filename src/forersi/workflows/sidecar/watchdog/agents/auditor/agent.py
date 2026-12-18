# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous warm `AuditorAgent` executing 5-step strategic-brain oversight and quality-gate interventions."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    knowledge_template_path,
)
from forersi.workflow_runtimes.session_monitor import (
    SessionSnapshot,
    build_monitored_session_context,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    operator_intent_digest,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.workgroup import Workgroup

from .baseline_snapshot import (
    advance_baseline_before_settlement,
    ensure_pending_watchdog_baseline,
)
from .baseline_store import TargetMutableSnapshot, clear_pending_watchdog_baseline
from .tools import (
    WatchdogAuditDecision,
    WatchdogCeilingAndExternalBenchmark,
    WatchdogDeepIssueExcavation,
    WatchdogDynamicsDiagnosis,
    WatchdogEvidenceAudit,
    commit_watchdog_audit,
    validate_watchdog_ceiling_benchmark,
    validate_watchdog_deep_issue_excavation,
    validate_watchdog_dynamics_diagnosis,
    validate_watchdog_evidence_audit,
)

if TYPE_CHECKING:
    from ...workflow import SidecarWatchdogWorkflow

__all__ = ["AuditorAgent"]


class AuditorAgent(BaseAgent):
    """Stateful 5-step team brain enforcing quality standards, external SOTA vision, and verified repairs.

    `Auditor` maintains one continuous auto-compacted conversation across the session's lifetime and
    executes a checkpointed 5-step state machine on each wakeup so contract standards, external SOTA
    ceilings, portfolio coverage, and deeper sibling root causes are never skimmed:

        Step 1 `auditor/inspect_evidence.j2`
            --> `ask(WatchdogEvidenceAudit)` (hard task/`operator_intent.md` standards, 100% parity,
                                              `inaccurate_node_ids`, `tainted_mature_node_ids`)
        Step 2 `auditor/benchmark_ceiling.j2`
            --> `ask(WatchdogCeilingAndExternalBenchmark)` (external SOTA/papers/repos & true physical/
                                                            mathematical/design ceiling gap)
        Step 3 `auditor/diagnose_dynamics.j2`
            --> `ask(WatchdogDynamicsDiagnosis)` (portfolio coverage, deep-work protection, multi-parent
                                                  synthesis, mid-run `shared/` evolution, quotas & craft)
            +-- ANY defect / tainted `mature` / ceiling blind spot / unstaffed objective / unmerged leader
                / shallow stagnation / `feedback` detected:
                  --> Step 4 `auditor/excavate_deeper_issues.j2`
                      --> `ask(WatchdogDeepIssueExcavation)` (sweep untouched roles, earlier nodes & KB)
        Step 5 `auditor/review.j2`
            --> directly repair any target `shared/`, `knowledge_base/`, `workspaces/`, or
                `operator_intent.md` files on disk + write `<draft_report_path>`
            --> `ask(WatchdogAuditDecision)` (`observe` with nudges/directions, or blind-checked `intervene`)
    """

    role_name = "Auditor"
    full_filesystem_access = True
    step_models = (
        WatchdogEvidenceAudit,
        WatchdogCeilingAndExternalBenchmark,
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
        """Initialize 5-step `Auditor` submission models with full filesystem authority."""
        self.workflow = workflow
        self.review_number = workflow.checkpoint.review_number
        self.current_draft_report_path: Path | None = None
        self.pre_turn_mutable_snapshot: TargetMutableSnapshot | None = None
        self.current_evidence: WatchdogEvidenceAudit | None = None
        self.current_ceiling: WatchdogCeilingAndExternalBenchmark | None = None
        self.current_diagnosis: WatchdogDynamicsDiagnosis | None = None
        self.current_excavation: WatchdogDeepIssueExcavation | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.refresh_system_prompt()

    def clear_turn_mutable_snapshot(self) -> None:
        """Clear the pre-review baseline snapshot in memory and on disk once an audit settles."""
        self.pre_turn_mutable_snapshot = None
        clear_pending_watchdog_baseline(self.workflow.session_directory)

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
        """Execute one checkpointed 5-step `Auditor` turn and return `(decision, draft_report_path, target_context)`.

        5-step `Auditor` state machine (`ResumableCycleSession`):
            `start_resumable_cycle` (Steps 1-4 cached by `cycle_signature`)
                --> Step 1 (`"evidence"`): `WatchdogEvidenceAudit` (hard contracts, parity, tainted `mature` check)
                --> Step 2 (`"ceiling"`):  `WatchdogCeilingAndExternalBenchmark` (external SOTA & ceiling gap)
                --> Step 3 (`"diagnosis"`): `WatchdogDynamicsDiagnosis` (portfolio, deep work, synthesis, `shared/` speed)
                +-- `any_issue_discovered` --> Step 4 (`"excavation"`): `WatchdogDeepIssueExcavation`
                --> Step 5 (`None`, uncached live settlement): `WatchdogAuditDecision` (`commit_watchdog_audit`)
        """
        sidecar_intent = operator_intent_file_path(self.workflow.session_directory)
        target_intent = operator_intent_file_path(target_session_dir)
        intent_digest = operator_intent_digest(sidecar_intent, target_intent)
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
        target_identity = (
            "attached"
            if self.workflow.attached_parent is not None
            else target_session_dir.resolve().name
        )
        cycle_signature: list[object] = [
            int(revision.revision_number),
            target_identity,
            feedback or "",
            intent_digest,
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
        self.pre_turn_mutable_snapshot = ensure_pending_watchdog_baseline(
            target_session_dir,
            review_number=self.review_number,
            workflow=self.workflow,
            auditor=self,
        )
        self.current_evidence = None
        self.current_ceiling = None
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
        target_task_file = self.workflow.resolve_target_task_file(target_session_dir, revision)
        live_queues: dict[str, object] = {}
        if parent is not None:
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
            "feedback": feedback,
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

            self.workflow.checkpoint.current_stage = "ceiling_benchmark"
            ceiling = await cycle.run_step(
                "ceiling",
                WatchdogCeilingAndExternalBenchmark,
                template="auditor/benchmark_ceiling.j2",
                context={
                    **base_context,
                    "evidence": evidence.model_dump(),
                    "step_tool": WatchdogCeilingAndExternalBenchmark.tool_name,
                },
                step=f"watchdog_ceiling_{self.review_number}",
                validate=lambda item: validate_watchdog_ceiling_benchmark(self, item),
                retry_prompt=(
                    "Survey external SOTA/literature (when permitted) or compute concrete physical/"
                    f"mathematical/design ceiling bounds and submit `{WatchdogCeilingAndExternalBenchmark.tool_name}`."
                ),
            )
            self.current_ceiling = ceiling

            self.workflow.checkpoint.current_stage = "dynamics_diagnosis"
            diagnosis = await cycle.run_step(
                "diagnosis",
                WatchdogDynamicsDiagnosis,
                template="auditor/diagnose_dynamics.j2",
                context={
                    **base_context,
                    "evidence": evidence.model_dump(),
                    "ceiling": ceiling.model_dump(),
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
                or evidence.tainted_mature_node_ids
                or evidence.abandoned_fixable_failure_ids
                or ceiling.discovered_issues
                or diagnosis.discovered_issues
                or diagnosis.unstaffed_or_neglected_objectives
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
                        "ceiling": ceiling.model_dump(),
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

            if self.pre_turn_mutable_snapshot is not None:
                self.pre_turn_mutable_snapshot = advance_baseline_before_settlement(
                    self.pre_turn_mutable_snapshot,
                    target_session_dir,
                    workflow=self.workflow,
                    auditor=self,
                )
            self.workflow.checkpoint.current_stage = "action_settlement"
            decision = await cycle.run_step(
                None,
                WatchdogAuditDecision,
                template="auditor/review.j2",
                context={
                    **base_context,
                    "evidence": evidence.model_dump(),
                    "ceiling": ceiling.model_dump(),
                    "diagnosis": diagnosis.model_dump(),
                    "excavation": (
                        self.current_excavation.model_dump()
                        if self.current_excavation is not None
                        else None
                    ),
                },
                step=f"watchdog_review_{self.review_number}",
                validate=lambda item: commit_watchdog_audit(self, item),
                retry_prompt=(
                    f"Write your review to `{draft_report_path}` and submit a consistent action via `{WatchdogAuditDecision.tool_name}`."
                ),
            )
            return decision, draft_report_path, target_context
        finally:
            self.current_evidence = None
            self.current_ceiling = None
            self.current_diagnosis = None
            self.current_excavation = None
