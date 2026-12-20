# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""`SupervisorAgent` driving 2-step workflow supervision, delta-only authoring, and promotion."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import BASELINE_ID, ExplorationItem
from forersi.workflow_runtimes.session_monitor import (
    SessionSnapshot,
    build_monitored_session_context,
    write_and_summarize_monitored_context,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    coordinator_transcript_paths,
    decision_ledger_file_path,
    operator_intent_digest,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.principles import resolve_principle_paths

from .tools import (
    EvidenceAndDynamicsReview,
    SupervisionTurnDecision,
    commit_supervision_turn,
    create_workflow_candidate,
    validate_evidence_and_dynamics_review,
)

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow

__all__ = ["SupervisorAgent"]

type PreEditDesignChallengeRunner = Callable[
    [EvidenceAndDynamicsReview, Path], Awaitable[str | None]
]


class SupervisorAgent(BaseAgent):
    """Unified 2-step workflow architect and live inner-session lead in `RsiDefaultWorkflow`."""

    role_name = "Supervisor"
    step_models = (EvidenceAndDynamicsReview, SupervisionTurnDecision)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> None:
        """Bind candidate allocation and 2-step typed submission tools."""
        self.workflow = workflow
        self.reports = WatchdogReports(workflow.session_directory)
        self.review_number = workflow.checkpoint.supervisor_review_number
        self.review_path: Path | None = None
        self.active_candidate_id: str | None = None
        self.current_review: EvidenceAndDynamicsReview | None = None
        self.in_bootstrap_turn: bool = False
        self.last_turn_evolved: bool = False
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
        candidate_id = self.active_candidate_id or self.workflow.checkpoint.observing_candidate_id
        return (candidate_id,) if candidate_id else ()

    async def run_supervision_turn(
        self,
        revision: TaskRevision,
        *,
        wake_reasons: tuple[str, ...],
        inner_snapshot: SessionSnapshot | None,
        feedback: str | None = None,
        pre_edit_challenge: PreEditDesignChallengeRunner | None = None,
    ) -> SupervisionTurnDecision:
        """Execute bootstrap or the 2-step primary-evidence diagnosis and settlement flow."""
        outer_intent_path = operator_intent_file_path(self.workflow.session_directory)
        intent_digest = operator_intent_digest(outer_intent_path)
        inner_signature: list[object] | None = (
            [
                inner_snapshot.session_name,
                inner_snapshot.state,
                inner_snapshot.active_workflow_status or "",
                inner_snapshot.settled_items,
                inner_snapshot.mature_items,
                inner_snapshot.failed_attempts,
                inner_snapshot.watchdog_interventions_count,
            ]
            if inner_snapshot is not None
            else None
        )
        started_steering_revision = int(self.workflow.checkpoint.steering_revision)
        cycle_signature: list[object] = [
            int(revision.revision_number),
            feedback or "",
            intent_digest,
            started_steering_revision,
            inner_signature,
        ]
        cycle = self.workflow.start_resumable_cycle(
            self,
            revision_number=int(revision.revision_number),
            cycle_signature=cycle_signature,
            next_review_number=len(self.reports.published_names()) + 1,
        )
        review_path = cycle.review_path
        self.review_number = cycle.review_number
        self.review_path = review_path
        self.active_candidate_id = self.workflow.checkpoint.observing_candidate_id
        if (
            self.active_candidate_id is None
            and inner_snapshot is not None
            and self.workflow.active_candidate_id_for_inner_snapshot(inner_snapshot) == BASELINE_ID
        ):
            self.active_candidate_id = BASELINE_ID
        self.current_review = None
        self.last_turn_evolved = False

        await self.workflow.ensure_fresh_report()
        pool_items: list[ExplorationItem] = self.workflow.exploration_pool.list()
        from ...subflows.supervision_subflow import evaluate_rsi_stage_machine

        inner_context = build_monitored_session_context(
            self.workflow.session_directory.parent,
            self.workflow.checkpoint.active_inner_session,
        )
        inner_snapshot_path, compact_inner_context = write_and_summarize_monitored_context(
            self.workflow.session_directory,
            inner_context,
        )
        pre_deadline_woken = "approaching_outer_time_budget" in wake_reasons
        rsi_stage = evaluate_rsi_stage_machine(
            self.workflow,
            inner_snapshot,
            inner_context,
            pre_deadline_woken=pre_deadline_woken,
        )
        self.workflow.checkpoint.current_stage = str(rsi_stage["stage"])
        decision_ledger_path = decision_ledger_file_path(self.workflow.session_directory)
        principle_paths = [
            str(path)
            for path in resolve_principle_paths(("oversight", "eval", "code_style", "ui_copy"))
        ]
        compact_context: dict[str, object] = {
            "revision": revision.revision_number,
            "task_file": revision.revision_file_path.resolve(),
            "operator_intent_path": outer_intent_path,
            "operator_intent_exists": outer_intent_path.is_file(),
            "decision_ledger_path": (
                str(decision_ledger_path) if decision_ledger_path.is_file() else None
            ),
            "principle_paths": principle_paths,
            "state_card_path": str(cycle.state_card_path),
            "coordinator_transcript_paths": coordinator_transcript_paths(
                self.workflow.session_directory
            ),
            "wake_reasons": wake_reasons,
            "rsi_stage": rsi_stage,
            "active_inner_session": self.workflow.checkpoint.active_inner_session,
            "managed_inner_sessions": tuple(self.workflow.checkpoint.managed_inner_sessions),
            "observing_candidate_id": self.workflow.checkpoint.observing_candidate_id,
            "auto_resume_on_quota_reset": self.workflow.config.auto_resume_on_quota_reset,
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
        full_step1_context: dict[str, object] = {
            **compact_context,
            "inner_snapshot": inner_snapshot.to_dict() if inner_snapshot is not None else None,
            "inner_context_snapshot_path": (
                str(inner_snapshot_path) if inner_snapshot_path is not None else None
            ),
            "inner_context": compact_inner_context,
        }

        self.current_review = None
        if not pool_items:
            self.in_bootstrap_turn = True
            try:
                decision = await cycle.run_step(
                    None,
                    SupervisionTurnDecision,
                    template="supervisor/supervise.j2",
                    context=full_step1_context,
                    step="bootstrap_workflow",
                    validate=lambda item: commit_supervision_turn(
                        self,
                        item,
                        inner_snapshot=inner_snapshot,
                        inner_context=inner_context,
                        wake_reasons=wake_reasons,
                        feedback=feedback,
                    ),
                    retry_prompt=(
                        f"Initialize `#0` and submit via `{SupervisionTurnDecision.tool_name}`."
                    ),
                )
            finally:
                self.in_bootstrap_turn = False
            self.last_turn_evolved = bool(
                decision.deployment_mode and decision.deployment_mode != "retire_falsified"
            )
            self.workflow.checkpoint.pending_cycle_state.clear()
            return decision

        has_inner_records = bool(
            isinstance(inner_context, dict)
            and (inner_context.get("all_transcript_paths") or inner_context.get("nodes_summary"))
        )

        try:
            with self.track_cycle_active_work():
                review = await cycle.run_step(
                    "review",
                    EvidenceAndDynamicsReview,
                    template="supervisor/inspect_and_diagnose.j2",
                    context={
                        **full_step1_context,
                        "step_tool": EvidenceAndDynamicsReview.tool_name,
                    },
                    step="inspect_and_diagnose_inner",
                    validate=lambda item: validate_evidence_and_dynamics_review(
                        self,
                        item,
                        has_inner_records=has_inner_records,
                        inner_snapshot=inner_snapshot,
                        inner_context=inner_context,
                        wake_reasons=wake_reasons,
                        feedback=feedback,
                    ),
                    retry_prompt=(
                        f"Read raw inner transcripts/artifacts, respect active-workflow maturity, and submit `{EvidenceAndDynamicsReview.tool_name}`."
                    ),
                )
                self.current_review = review
                if review.upstream_host_gaps:
                    self.workflow.record_upstream_host_gaps(
                        [gap.model_dump(mode="json") for gap in review.upstream_host_gaps]
                    )

                raw_anomalies = rsi_stage.get("anomalies")
                stage_anomalies = (
                    [str(item) for item in raw_anomalies if str(item).strip()]
                    if isinstance(raw_anomalies, list)
                    else []
                )
                carryover_open = [*stage_anomalies, *review.discovered_issues]
                cycle.write_state_card(
                    [
                        f"# RSI Cycle #{self.review_number} State Card",
                        f"- Inner: `{self.workflow.checkpoint.active_inner_session}` | observing=`#{self.workflow.checkpoint.observing_candidate_id or 'none'}` | stage=`{rsi_stage['stage']}`",
                        f"- Parity ok={review.evaluation_complete_and_accurate}, requires_change={review.requires_workflow_change}, structural={review.is_structural_change}",
                        f"- Bottleneck: {(review.target_bottleneck_summary or review.prior_workflow_effect)[:280]}",
                    ],
                    carryover_items=carryover_open,
                )

                challenge_note: str | None = None
                if review.requires_workflow_change and review.is_structural_change:
                    plan_artifact_path = (
                        self.workflow.session_directory
                        / self.workflow.config.RUNTIME_DIR_NAME
                        / self.workflow.config.WORKFLOW_RUNTIME_DIR_NAME
                        / f"design_plan_cycle_{self.review_number}.json"
                    )
                    plan_artifact_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    write_private_text(
                        plan_artifact_path,
                        json.dumps(review.model_dump(mode="json"), indent=2, ensure_ascii=False)
                        + "\n",
                    )
                    if pre_edit_challenge is not None:
                        cached_challenge = cycle.saved_cycle.get("pre_edit_challenge")
                        if isinstance(cached_challenge, str):
                            challenge_note = cached_challenge or None
                        else:
                            challenge_note = await pre_edit_challenge(review, plan_artifact_path)
                            cycle.saved_cycle["pre_edit_challenge"] = challenge_note or ""
                            self.workflow.persist_cycle_step(
                                cycle.saved_cycle,
                                expected_steering_revision=started_steering_revision,
                            )

                decision = await cycle.run_step(
                    None,
                    SupervisionTurnDecision,
                    template="supervisor/decide_turn.j2",
                    context={
                        **compact_context,
                        "pool_items": self.workflow.exploration_pool.list(),
                        "pre_edit_challenge": challenge_note,
                        "review": {
                            "evaluation_complete_and_accurate": review.evaluation_complete_and_accurate,
                            "inaccurate_node_ids": review.inaccurate_node_ids,
                            "requires_workflow_change": review.requires_workflow_change,
                            "is_structural_change": review.is_structural_change,
                            "target_bottleneck_summary": review.target_bottleneck_summary,
                            "superseded_rules_or_shims_to_delete": review.superseded_rules_or_shims_to_delete,
                        },
                        "tool": SupervisionTurnDecision.tool_name,
                    },
                    step="commit_supervision_decision",
                    validate=lambda item: commit_supervision_turn(
                        self,
                        item,
                        inner_snapshot=inner_snapshot,
                        inner_context=inner_context,
                        wake_reasons=wake_reasons,
                        feedback=feedback,
                    ),
                    retry_prompt=(
                        f"Complete any delta-only workflow verification and submit via `{SupervisionTurnDecision.tool_name}`."
                    ),
                )
                self.last_turn_evolved = bool(
                    (decision.deployment_mode and decision.deployment_mode != "retire_falsified")
                    or decision.changed_files
                )
                self.workflow.checkpoint.pending_cycle_state.clear()
                return decision
        finally:
            self.workflow.sync_inner_session_candidate_bindings()
            self.current_review = None
