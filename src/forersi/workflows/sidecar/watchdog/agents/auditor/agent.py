# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous warm `AuditorAgent` running a 2–3 step oversight loop with isolated staging."""

from __future__ import annotations

from collections.abc import Mapping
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
    write_and_summarize_monitored_context,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    operator_intent_digest,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.principles import resolve_principle_paths

from .staging import (
    StagedDiffSummary,
    WatchdogStagingArea,
    collect_staged_changes,
    prepare_watchdog_staging,
)
from .tools import (
    WatchdogAuditDecision,
    WatchdogDeepIssueExcavation,
    WatchdogInspectionAudit,
    commit_watchdog_audit,
    is_urgent_watchdog_incident,
    validate_watchdog_deep_issue_excavation,
    validate_watchdog_inspection,
)

if TYPE_CHECKING:
    from ...workflow import SidecarWatchdogWorkflow

__all__ = [
    "AUDITOR_PLANE_NAMES",
    "AuditorAgent",
    "build_watchdog_coverage_cursor",
    "determine_executed_watchdog_planes",
]

AUDITOR_PLANE_NAMES: tuple[str, ...] = (
    "plane_1_contracts_and_gatekeeping",
    "plane_2_ceiling_and_sota",
    "plane_3_dynamics_and_portfolio",
    "plane_4_deep_excavation",
    "plane_5_repairs_and_settlement",
)


class AuditorAgent(BaseAgent):
    """Stateful 2–3 step session overseer coordinating teammate nudges and staged repairs.

    `Auditor` keeps a continuous conversation across active review cycles (rotating cleanly via
    an on-disk handoff card only at settled cycle boundaries on accumulated degradation) and
    executes a lean checkpointed state machine on each wakeup:

        Step 1 `auditor/inspect_and_diagnose.j2`
            --> `ask(WatchdogInspectionAudit)` (primary transcripts, contracts/parity, role health,
                                                portfolio, resources, and on-demand SOTA/ceiling)
            +-- ANY defect / anomaly / `feedback` AND not `urgent_incident_mode`:
                  --> Step 2 `auditor/excavate_deeper_issues.j2`
                      --> `ask(WatchdogDeepIssueExcavation)` (sweep untouched roles & earlier records)
        Step 3 `auditor/review.j2`
            --> prepare `<sidecar>/runtime/workflow/staging/review-<N>/{shared,knowledge_base}/`
            --> stage repairs strictly inside staging + write `<draft_report_path>`
            --> `ask(WatchdogAuditDecision)` (`observe` for nudges/directions, or blind-checked `intervene`)
    """

    role_name = "Auditor"
    step_models = (
        WatchdogInspectionAudit,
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
        """Initialize 2–3 step `Auditor` submission models without global filesystem escape."""
        self.workflow = workflow
        self.review_number = workflow.checkpoint.review_number
        self.current_draft_report_path: Path | None = None
        self.current_staging: WatchdogStagingArea | None = None
        self.current_inspection: WatchdogInspectionAudit | None = None
        self.current_excavation: WatchdogDeepIssueExcavation | None = None
        self.last_audited_cursor_update: dict[str, object] | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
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
    ) -> tuple[
        WatchdogAuditDecision,
        Path,
        dict[str, object],
        WatchdogStagingArea,
        StagedDiffSummary,
    ]:
        """Execute one checkpointed 2–3 step `Auditor` turn with isolated staging for file edits."""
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
        self.current_staging = None
        self.current_inspection = None
        self.current_excavation = None

        parent = self.workflow.attached_parent
        target_context = (
            build_monitored_session_context(
                target_session_dir.parent,
                str(target_session_dir),
                live_task=getattr(parent, "task", None) if parent is not None else None,
            )
            or {}
        )
        coverage_cursor, cursor_snapshot = build_watchdog_coverage_cursor(
            self.workflow.checkpoint,
            target_context,
        )
        snapshot_path, compact_target_context = write_and_summarize_monitored_context(
            self.workflow.session_directory,
            target_context,
            coverage_cursor=coverage_cursor,
        )
        has_target_records = bool(
            target_context.get("all_transcript_paths")
            or target_context.get("nodes_summary")
            or (target_session_dir / "explorations" / "lineage.sqlite3").is_file()
        )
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

        urgent_incident_mode = is_urgent_watchdog_incident(wake_reasons)
        principle_paths = [
            str(path) for path in resolve_principle_paths(("oversight", "eval", "ui_copy"))
        ]
        # Write full `target_context` to `<sidecar>/runtime/target_context_snapshot.json` and pass
        # ONLY its path + compact `O(1)` `<=3 KB` summary in Step 1; later steps read `state_card_path`.
        shared_step_context: dict[str, object] = {
            "revision": revision.revision_number,
            "task_file": target_task_file,
            "review_number": self.review_number,
            "draft_report_path": draft_report_path.resolve(),
            "target_session_dir": target_session_dir.resolve(),
            "is_attached": parent is not None,
            "urgent_incident_mode": urgent_incident_mode,
            "wake_reasons": wake_reasons,
            "principle_paths": principle_paths,
            "state_card_path": str(cycle.state_card_path),
            "target_context_snapshot_path": str(snapshot_path)
            if snapshot_path is not None
            else None,
            "coverage_cursor": coverage_cursor,
            "feedback": feedback,
            "tool": WatchdogAuditDecision.tool_name,
        }
        try:
            self.workflow.checkpoint.current_stage = "inspection"
            inspection = await cycle.run_step(
                "inspection",
                WatchdogInspectionAudit,
                template="auditor/inspect_and_diagnose.j2",
                context={
                    **shared_step_context,
                    "target_snapshot": target_snapshot.to_dict() if target_snapshot else None,
                    "target_context": compact_target_context,
                    "live_queues": live_queues,
                    "step_tool": WatchdogInspectionAudit.tool_name,
                },
                step=f"watchdog_inspection_{self.review_number}",
                validate=lambda item: validate_watchdog_inspection(
                    self,
                    item,
                    target_dir=target_session_dir,
                    has_target_records=has_target_records,
                ),
                retry_prompt=(
                    f"Read raw target transcripts, artifacts, and evaluation harnesses and submit `{WatchdogInspectionAudit.tool_name}`."
                ),
            )
            self.current_inspection = inspection
            carryover_open = [
                *inspection.discovered_issues,
                *(f"tainted mature #{nid}" for nid in inspection.tainted_mature_node_ids),
                *(f"inaccurate measurements #{nid}" for nid in inspection.inaccurate_node_ids),
                *(
                    f"unstaffed objective: {obj}"
                    for obj in inspection.unstaffed_or_neglected_objectives
                ),
                *(f"unmerged leader #{lid}" for lid in inspection.unmerged_leader_ids),
            ]
            cycle.write_state_card(
                [
                    f"# Watchdog Cycle #{self.review_number} State Card",
                    f"- Target: `{target_session_dir.resolve()}` (`attached={parent is not None}`, `urgent={urgent_incident_mode}`)",
                    f"- Wake reasons: {', '.join(wake_reasons)}",
                    f"- Parity ok: {inspection.evaluation_complete_and_accurate} | inaccurate={inspection.inaccurate_node_ids} | tainted_mature={inspection.tainted_mature_node_ids}",
                    f"- Flags: unstaffed={inspection.unstaffed_or_neglected_objectives}, unmerged={inspection.unmerged_leader_ids}, shallow={inspection.stagnating_in_shallow_tweaks}",
                    f"- Summary: {inspection.summary[:320]}",
                ],
                carryover_items=carryover_open,
            )

            any_issue_discovered = bool(
                inspection.discovered_issues
                or not inspection.evaluation_complete_and_accurate
                or inspection.inaccurate_node_ids
                or inspection.tainted_mature_node_ids
                or inspection.abandoned_fixable_failure_ids
                or inspection.unstaffed_or_neglected_objectives
                or inspection.unmerged_leader_ids
                or inspection.stagnating_in_shallow_tweaks
                or (feedback and feedback.strip())
                or "operator_steering" in wake_reasons
            )
            if any_issue_discovered and not urgent_incident_mode:
                self.workflow.checkpoint.current_stage = "deep_issue_excavation"
                self.current_excavation = await cycle.run_step(
                    "excavation",
                    WatchdogDeepIssueExcavation,
                    template="auditor/excavate_deeper_issues.j2",
                    context={
                        **shared_step_context,
                        "inspection_issues": inspection.discovered_issues,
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

            staging = prepare_watchdog_staging(
                self.workflow.session_directory,
                target_session_dir,
                review_number=self.review_number,
            )
            self.current_staging = staging
            self.workflow.checkpoint.current_stage = "action_settlement"
            decision = await cycle.run_step(
                None,
                WatchdogAuditDecision,
                template="auditor/review.j2",
                context={
                    **shared_step_context,
                    "live_queues": live_queues,
                    "staging_root": staging.staging_root,
                    "staged_shared_dir": staging.shared_dir,
                    "staged_knowledge_base_dir": staging.knowledge_base_dir,
                    "inaccurate_node_ids": inspection.inaccurate_node_ids,
                    "tainted_mature_node_ids": inspection.tainted_mature_node_ids,
                    "unstaffed_or_neglected_objectives": inspection.unstaffed_or_neglected_objectives,
                    "unmerged_leader_ids": inspection.unmerged_leader_ids,
                    "stagnating_in_shallow_tweaks": inspection.stagnating_in_shallow_tweaks,
                    "planned_actions": (
                        self.current_excavation.planned_actions
                        if self.current_excavation is not None
                        else []
                    ),
                },
                step=f"watchdog_review_{self.review_number}",
                validate=lambda item: commit_watchdog_audit(self, item),
                retry_prompt=(
                    f"Write your review to `{draft_report_path}` (staging any `shared/` or `knowledge_base/` edits under `{staging.staging_root}`) and submit `{WatchdogAuditDecision.tool_name}`."
                ),
            )
            executed_planes = determine_executed_watchdog_planes(
                inspection,
                self.current_excavation,
                decision,
            )
            self.last_audited_cursor_update = {
                **cursor_snapshot,
                "executed_planes": executed_planes,
                "review_number": self.review_number,
            }
            staged_diff = collect_staged_changes(staging)
            return decision, draft_report_path, compact_target_context or {}, staging, staged_diff
        finally:
            self.current_inspection = None
            self.current_excavation = None
            self.current_staging = None


def build_watchdog_coverage_cursor(
    checkpoint: object,
    target_context: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    """Compute Step-1 coverage cursor (delta since `last_audited_node_id`, spend delta, stalest planes)."""
    last_node_raw = getattr(checkpoint, "last_audited_node_id", None)
    last_node_id = str(last_node_raw) if isinstance(last_node_raw, str) and last_node_raw else None
    last_node_num = int(last_node_id) if last_node_id and last_node_id.isdigit() else -1
    last_turns = int(getattr(checkpoint, "last_audited_total_turns", 0) or 0)
    last_cost = float(getattr(checkpoint, "last_audited_cost_usd", 0.0) or 0.0)
    raw_planes = getattr(checkpoint, "plane_last_audited_review", None)
    plane_map: dict[str, int] = (
        {str(k): int(v) for k, v in raw_planes.items() if isinstance(k, str) and isinstance(v, int)}
        if isinstance(raw_planes, Mapping)
        else {}
    )

    raw_nodes = target_context.get("nodes_summary")
    nodes = (
        [row for row in raw_nodes if isinstance(row, Mapping)]
        if isinstance(raw_nodes, list)
        else []
    )
    newest_node_id: str | None = last_node_id
    newest_node_num = last_node_num
    new_node_ids: list[str] = []
    for row in nodes:
        node_id = str(row.get("id") or "").strip()
        if not node_id:
            continue
        if node_id.isdigit():
            num = int(node_id)
            if num > newest_node_num:
                newest_node_num = num
                newest_node_id = node_id
            if last_node_id is None or num > last_node_num:
                new_node_ids.append(node_id)
        elif last_node_id is None or node_id != last_node_id:
            newest_node_id = node_id
            new_node_ids.append(node_id)

    raw_usage = target_context.get("usage")
    usage_map = raw_usage if isinstance(raw_usage, Mapping) else {}
    current_turns = int(usage_map.get("total_turns") or 0)
    current_cost = float(usage_map.get("cost_usd") or 0.0)
    delta_turns = max(0, current_turns - last_turns)
    delta_cost = round(max(0.0, current_cost - last_cost), 4)

    stalest_planes = sorted(
        AUDITOR_PLANE_NAMES,
        key=lambda plane: (plane_map.get(plane, 0), AUDITOR_PLANE_NAMES.index(plane)),
    )[:3]

    cursor_for_prompt: dict[str, object] = {
        "last_audited_node_id": last_node_id,
        "new_nodes_since_last_audit": len(new_node_ids),
        "new_node_ids_sample": new_node_ids[-8:],
        "delta_turns": delta_turns,
        "delta_cost_usd": delta_cost,
        "plane_last_audited_review": {
            plane: plane_map.get(plane, 0) for plane in AUDITOR_PLANE_NAMES
        },
        "stalest_planes": stalest_planes,
    }
    cursor_snapshot: dict[str, object] = {
        "last_audited_node_id": newest_node_id,
        "last_audited_total_turns": current_turns,
        "last_audited_cost_usd": round(current_cost, 4),
    }
    return cursor_for_prompt, cursor_snapshot


def determine_executed_watchdog_planes(
    inspection: WatchdogInspectionAudit,
    excavation: WatchdogDeepIssueExcavation | None,
    decision: WatchdogAuditDecision,
) -> tuple[str, ...]:
    """Return only the oversight planes substantively executed during one Watchdog review."""
    executed: list[str] = [AUDITOR_PLANE_NAMES[0], AUDITOR_PLANE_NAMES[2]]
    if inspection.external_sota_and_ceiling_notes.strip():
        executed.append(AUDITOR_PLANE_NAMES[1])
    if excavation is not None:
        executed.append(AUDITOR_PLANE_NAMES[3])
    if decision.action == "intervene" or bool(decision.nudges or decision.requested_directions):
        executed.append(AUDITOR_PLANE_NAMES[4])
    return tuple(executed)
