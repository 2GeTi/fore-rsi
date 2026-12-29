# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents, schemas, and step-gated MCP tools for Workflow-layer `RsiDefaultWorkflow`.

Owns the structured Pydantic contracts (`EvidenceAndDynamicsReview`, `SupervisionTurnDecision`,
`WorkflowCodeAndCraftAudit`, `WorkflowCheckDecision`) and role agents (`CoordinatorAgent`,
`SupervisorAgent`, `CheckerAgent`). Candidate overlay seeding/validation lives in
`candidate_overlay.py`, inner-session staging lives in `inner_sessions.py`, and inner duration
calibration lives in `inner_telemetry.py` (all re-exported cleanly in `__all__`).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.sessions.location import resolve_local_workflow_spec_dir
from forersi.utils.paths import read_jsonl_objects, safe_expanduser, write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult, MetricTarget
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationNameInput,
    ExplorationSubmission,
    validate_and_select_parent_anchors,
)
from forersi.workflow_runtimes.exploration_pool.coordinator import BaseCoordinatorAgent
from forersi.workflow_runtimes.exploration_pool.lead_tools import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.exploration_pool.task import AgentAllocation, AgentTeam
from forersi.workflow_runtimes.exploration_pool.task_submission import (
    SubmissionFileInput,
    TaskSubmissionInput,
    resolve_coordinator_task_submission,
)
from forersi.workflow_runtimes.monitoring.session_monitor import (
    filter_non_report_primary_paths,
    resolve_inspected_primary_path,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.monitoring.telemetry_snapshot import (
    collect_session_telemetry_metrics,
)
from forersi.workflow_runtimes.runtime.loader import copy_workflow_tree
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.sidecar.watchdog.wakeup_monitor import WATCHDOG_CAUSAL_RESET_FILENAME
from forersi.workflows.task.default.overlay import (
    ACTIVE_WORKFLOW_STATE_NAME,
    WORKFLOW_SWITCH_REQUEST_NAME,
    effective_active_workflow_dir,
    parse_workflow_switch_request,
    write_workflow_switch_request,
)

from .candidate_overlay import (
    seed_baseline_workflow_candidate,
    supervisor_principle_file_paths,
    validate_candidate_workflow_directory,
    write_latest_rsi_review_ledger,
)
from .checkpoint import MIN_OUTER_WAKE_EVENTS, FirstLapHypothesis
from .inner_bootstrap import (
    stage_managed_inner_session_files,
    validate_and_snapshot_inner_submission,
)
from .inner_sessions import validate_non_recursive_inner_session
from .inner_telemetry import derive_inner_verification_horizon_seconds

if TYPE_CHECKING:
    from .workflow import RsiDefaultWorkflow

type SupervisionAction = Literal["observe", "retire_candidate", "promote_candidate", "finish"]
type WorkflowDeploymentMode = Literal[
    "hot_switch",
    "resume_reload",
    "clean_relaunch",
    "ready_for_promotion",
    "retire_falsified",
]
type RsiRejectionKind = Literal["none", "premise_or_bloat", "local_defect"]

__all__ = [
    "CheckerAgent",
    "CoordinatorAgent",
    "EvidenceAndDynamicsReview",
    "InnerRoleAllocation",
    "RsiRejectionKind",
    "SupervisionAction",
    "SupervisionTurnDecision",
    "SupervisorAgent",
    "UpstreamHostGap",
    "WorkflowCheckDecision",
    "WorkflowCodeAndCraftAudit",
    "WorkflowDeploymentMode",
]

_RUNTIME_METADATA_ONLY_FILENAMES: frozenset[str] = frozenset(
    {
        "active_workflow.json",
        "agent_states.json",
        "checkpoint.json",
        "subworkflows.json",
        "usage.json",
        "workflow.json",
    }
)


# ------------------------------------------------------------------
# Structured supervision and 2-pass blind-review Pydantic schemas
# ------------------------------------------------------------------


class InnerRoleAllocation(BaseModel):
    """Structured inner Task-layer role entry avoiding free-key JSON maps under MCP schemas."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["Explorer", "Experimenter", "Checker", "Watchdog", "Knowledge"]
    allocations: list[AgentAllocation] = Field(min_length=1)


class UpstreamHostGap(BaseModel):
    """Verified host read-only layer limitation recorded into `shared/upstream_graduation.md`."""

    model_config = ConfigDict(extra="forbid")

    host_file_line: RequiredText
    evidence_path: RequiredText
    summary: RequiredText


class EvidenceAndDynamicsReview(BaseModel):
    """Step-1 primary evidence inspection, 1-step wave observation, or single-mechanism evolution scope."""

    model_config = ConfigDict(extra="forbid")

    inspected_files: list[str] = Field(default_factory=list)
    reanchored_principles_and_raw_evidence: str = ""
    corruption_self_and_inner_audit: RequiredText = Field(
        description=(
            "Honest self-and-inner check: whether you read complete inner business modules, "
            "`shared/` primary files, and raw `artifacts/` directly, how fast the active workflow "
            "(baseline `#0` or `.workflow-switch` candidate) is closing external-floor/target gaps "
            "relative to budget burned (including recent hardware idle rate, zero-diff churn, "
            "external grounding, and turn compaction health), and how inner workers, `Watchdog`, "
            "and `Checker` performed."
        ),
    )
    evaluation_complete_and_accurate: bool = True
    inaccurate_node_ids: list[str] = Field(default_factory=list)
    prior_workflow_effect: RequiredText
    dynamics_and_imbalance_diagnosis: RequiredText = "Primary dynamics not summarized separately."
    discovered_issues: list[str] = Field(default_factory=list)
    upstream_host_gaps: list[UpstreamHostGap] = Field(default_factory=list)
    resolved_or_falsified_host_gaps: list[str] = Field(default_factory=list)
    requires_workflow_change: bool = Field(
        description=(
            "Set `True` when target-gap closure lags budget burned or recurring multi-seat waste "
            "persists and a `<1ms`-rollback-protected structural L2 mechanism beats letting `#0` "
            "crawl in place; never set `False` behind tiny incremental ticks, zero-based necessity, "
            "or a prior failed candidate while recurring bottlenecks remain open."
        ),
    )
    ready_to_settle_candidate_or_finish: bool = False
    is_structural_change: bool = False
    target_bottleneck_summary: str | None = None
    superseded_rules_or_shims_to_delete: list[str] = Field(default_factory=list)
    next_check_after_seconds: int | None = Field(default=None, ge=10)
    wake_after_inner_events: int | None = Field(
        default=None,
        ge=MIN_OUTER_WAKE_EVENTS,
    )


class SupervisionTurnDecision(BaseModel):
    """Step-2 workflow evolution staging, live `.workflow-switch`, or turn settlement decision."""

    model_config = ConfigDict(extra="forbid")

    action: SupervisionAction
    report_path: str | None = None
    deployment_mode: WorkflowDeploymentMode | None = None
    deployed_inner_session: str | None = None
    changed_files: list[str] = Field(default_factory=list)
    verification_commands: list[str] = Field(default_factory=list)
    inspected_candidate_modules: list[str] = Field(default_factory=list)
    next_check_after_seconds: int | None = Field(default=None, ge=10)
    wake_after_inner_events: int | None = Field(
        default=None,
        ge=MIN_OUTER_WAKE_EVENTS,
    )
    first_lap_hypothesis: FirstLapHypothesis | None = None
    active_inner_session: str | None = None
    observing_candidate_id: str | None = None
    candidate_id: str | None = None
    analysis_summary: str | None = Field(
        default=None,
        description=(
            "Concise summary of unmet user targets from `shared/operator_intent.md`, verified "
            "inner/workflow findings versus open gaps, applied principles, and anti-corruption check."
        ),
    )
    experiment_summary: str | None = None
    measurements: list[ExperimentMetricResult] = Field(default_factory=list)
    confirmed_stop_condition: str | None = None
    finalize_session: bool = False
    continue_immediately: bool = False


class WorkflowCodeAndCraftAudit(BaseModel):
    """Pass-1 blind check of candidate workflow diff ledger, delta-only layout, and task-agnostic craft."""

    model_config = ConfigDict(extra="forbid")

    inspected_candidate_files: list[str] = Field(min_length=1)
    verification_commands_run: list[str] = Field(min_length=1)
    blank_slate_and_three_way_split_clean: bool
    optimization_task_agnostic_and_craft_clean: bool
    code_and_prompt_findings: RequiredText
    code_and_prompt_defects: list[str] = Field(default_factory=list)


class WorkflowCheckDecision(BaseModel):
    """Pass-2 inner-evidence check and final blind `Checker` verdict."""

    model_config = ConfigDict(extra="forbid")

    inspected_inner_records: list[str] = Field(default_factory=list)
    evaluation_workload_parity_verified: bool = True
    substantive_velocity_and_synthesis_verified: bool = True
    evidence_and_dynamics_defects: list[str] = Field(default_factory=list)
    approved: bool
    rejection_kind: RsiRejectionKind | None = None
    falsified_host_gaps: list[str] = Field(default_factory=list)
    reason: RequiredText
    followup_notes: list[str] = Field(default_factory=list)
    confirmed_stop_condition: str | None = None


# ------------------------------------------------------------------
# Role agents (`CoordinatorAgent`, `SupervisorAgent`, `CheckerAgent`)
# ------------------------------------------------------------------


class CoordinatorAgent(BaseCoordinatorAgent):
    """Entry `Coordinator` for `RsiDefaultWorkflow`."""

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> None:
        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(
                self.submit_task,
                self.steer_supervisor,
            ),
        )

    async def submit_task(
        self,
        task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
        *,
        inner_workflow: str | None = None,
        inner_roles: list[InnerRoleAllocation] | None = None,
        inner_task_file: str | None = None,
        auto_launch_inner_session: bool | None = None,
        flush_knowledge_curation: bool = False,
        knowledge_scout_focus: str | None = None,
        knowledge_target_layer: Literal["auto", "inner", "outer"] = "auto",
        workflow: RsiDefaultWorkflow,
    ) -> dict[str, object]:
        """Submit or revise the outer Workflow-layer evolution task (`constraints.*` govern outer + inner total)."""
        clean_inner_wf = (
            inner_workflow.strip() if inner_workflow and inner_workflow.strip() else None
        )
        if clean_inner_wf is not None and (
            clean_inner_wf == workflow.workflow_name or clean_inner_wf.startswith("sidecar-")
        ):
            raise ToolError(
                f"`inner_workflow` must be a Task-layer workflow (such as `'task-default'`, `'task-inference'`, "
                f"or a workflow directory), never `{clean_inner_wf}`."
            )
        parsed_outer_sub = resolve_coordinator_task_submission(
            task_submission,
            submission_file,
            session_directory=workflow.session_directory,
        )
        normalized_inner_roles: dict[str, list[dict[str, object]]] = {}
        scrubbed_role_map: dict[str, list[AgentAllocation]] = {}
        if inner_roles:
            validated_role_map: dict[str, list[AgentAllocation]] = {}
            for raw_entry in inner_roles:
                try:
                    entry = (
                        raw_entry
                        if isinstance(raw_entry, InnerRoleAllocation)
                        else InnerRoleAllocation.model_validate(raw_entry)
                    )
                except ValidationError as error:
                    raise ToolError(str(error)) from error
                validated_role_map[entry.role] = list(entry.allocations)
            probe_inner_sub = parsed_outer_sub.model_copy(
                update={
                    "agent_team": AgentTeam(
                        roles=validated_role_map,
                        team_comments=list(parsed_outer_sub.agent_team.team_comments),
                        auto_compact_tokens=parsed_outer_sub.agent_team.auto_compact_tokens,
                        elastic_slots=parsed_outer_sub.agent_team.elastic_slots,
                    )
                }
            )
            _, scrubbed_role_map = await validate_and_snapshot_inner_submission(
                workflow,
                probe_inner_sub,
                target_workflow_spec=(clean_inner_wf or workflow.checkpoint.staged_inner_workflow),
                inner_dir=None,
            )
            normalized_inner_roles = {
                rname: [alloc.model_dump(mode="json") for alloc in rallocs]
                for rname, rallocs in scrubbed_role_map.items()
            }
        clean_inner_task = (
            inner_task_file.strip() if inner_task_file and inner_task_file.strip() else None
        )
        prior_staged_wf = workflow.checkpoint.staged_inner_workflow
        prior_staged_roles = dict(workflow.checkpoint.staged_inner_roles)
        prior_staged_task = workflow.checkpoint.staged_inner_task_file
        prior_auto_launch = workflow.checkpoint.auto_launch_inner_session
        if clean_inner_wf is not None:
            workflow.checkpoint.staged_inner_workflow = clean_inner_wf
        if normalized_inner_roles:
            workflow.checkpoint.staged_inner_roles = normalized_inner_roles
        if clean_inner_task is not None:
            workflow.checkpoint.staged_inner_task_file = clean_inner_task
        if auto_launch_inner_session is not None:
            workflow.checkpoint.auto_launch_inner_session = bool(auto_launch_inner_session)
        workflow.save_checkpoint()
        workflow._pending_inner_roles_sync = scrubbed_role_map or None
        try:
            result = await submit_lead_checker_task(
                parsed_outer_sub,
                None,
                workflow=workflow,
                role_guidance="Allocate `Supervisor` and `Checker` quotas >= 1.",
            )
        except BaseException:
            workflow.checkpoint.staged_inner_workflow = prior_staged_wf
            workflow.checkpoint.staged_inner_roles = prior_staged_roles
            workflow.checkpoint.staged_inner_task_file = prior_staged_task
            workflow.checkpoint.auto_launch_inner_session = prior_auto_launch
            workflow.save_checkpoint()
            raise
        finally:
            remaining_roles = workflow._pending_inner_roles_sync
            workflow._pending_inner_roles_sync = None
        if remaining_roles:
            workflow.sync_outer_inner_roles_to_managed_inners(remaining_roles)
        workflow.sync_outer_operator_intent_to_inner()
        return {
            **result,
            **workflow.apply_coordinator_knowledge_curation_directive(
                reason="Coordinator requested live knowledge curation or blind-spot scouting.",
                flush_knowledge_curation=flush_knowledge_curation,
                knowledge_scout_focus=knowledge_scout_focus,
                target_layer=knowledge_target_layer,
            ),
        }

    async def steer_supervisor(
        self,
        note: RequiredText,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        urgent: bool = False,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> dict[str, str]:
        """Deliver an operator directive and expanded intent checks to `Supervisor` (`urgent=True` preempts active turn)."""
        return await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
            urgent=urgent,
            workflow=workflow,
        )


class SupervisorAgent(BaseAgent):
    """Workflow-layer `Supervisor` diagnosing inner runs and staging live `.workflow-switch` overlays."""

    role_name = "Supervisor"
    activity_kind = "supervising"

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> None:
        self.workflow = workflow
        self.current_review: EvidenceAndDynamicsReview | None = None
        self.pending_turn_decision: SupervisionTurnDecision | None = None
        self.active_candidate_id: str | None = None
        self.awaiting_blind_check: bool = False
        self.blind_check_candidate_id: str | None = None

        tools = [
            register_agent_tool(self.prepare_managed_inner_session),
            register_agent_tool(self.attach_inner_session),
            register_agent_tool(self.submit_evidence_and_dynamics_review),
            register_agent_tool(self.create_workflow_candidate),
            register_agent_tool(self.switch_inner_workflow),
            register_agent_tool(self.replace_inner_watchdog),
            register_agent_tool(self.submit_supervision_turn),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def extra_system_prompt_context(self) -> dict[str, object]:
        return {"principle_paths": supervisor_principle_file_paths()}

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose the active unsettled or blind-checked candidate ID for `agent_states.json` and usage."""
        if self.awaiting_blind_check and self.blind_check_candidate_id:
            return (self.blind_check_candidate_id,)
        cid = self.active_candidate_id
        if not cid:
            return ()
        with suppress(FileNotFoundError, OSError, sqlite3.Error, ValueError):
            item = self.workflow.exploration_pool.get(cid)
            if item.status not in ACTIVE_EXPLORATION_STATUSES or item.branch_stop_reason:
                self.active_candidate_id = None
                return ()
        return (cid,)

    def has_inflight_external_wait(self) -> bool:
        """Return `True` while waiting at zero tokens on a live running inner session or blind review."""
        return (
            self.awaiting_blind_check
            or bool(self.workflow.checkpoint.pending_closeout_due)
            or self.workflow.has_live_running_inner_session()
        )

    async def prepare_managed_inner_session(
        self,
        target_inner_session: str,
        *,
        candidate_id: str | None = None,
        inner_task_file: str | None = None,
        inner_task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
    ) -> dict[str, object]:
        """Pre-stage a managed inner Task-layer session (`parent_outer_session.json`, optional `revision_1.json`, `operator_intent.md`)."""
        return await stage_managed_inner_session_files(
            self.workflow,
            target_inner_session,
            candidate_id=candidate_id or self.active_candidate_id,
            inner_task_file=inner_task_file,
            inner_task_submission=inner_task_submission,
            submission_file=submission_file,
            fallback_harness=self.agent_runtime.agent_config.harness,
            fallback_model=self.agent_runtime.agent_config.model,
            fallback_effort=self.agent_runtime.agent_config.effort,
        )

    async def attach_inner_session(
        self,
        target_inner_session: str,
        *,
        candidate_id: str | None = None,
        managed: bool = True,
    ) -> dict[str, object]:
        """Validate and bind an inner Task-layer session, stopping and rejecting recursive `rsi-default` launches."""
        inner_dir, inner_workflow_name = await validate_non_recursive_inner_session(
            self.workflow,
            target_inner_session,
            require_existing_record=True,
        )
        cleaned_ref = target_inner_session.strip()
        if managed:
            self.workflow.register_managed_inner_session(cleaned_ref, make_active=True)
        else:
            self.workflow.bind_active_inner_session(cleaned_ref)
        effective_cid = (candidate_id or self.active_candidate_id or "").strip().lstrip("#")
        if effective_cid:
            self.workflow.record_candidate_inner_session(
                effective_cid,
                cleaned_ref,
                register_managed=managed,
            )
        self.workflow.save_checkpoint()
        return {
            "attached_inner_session": inner_dir.name,
            "session_directory": str(inner_dir),
            "workflow_name": inner_workflow_name,
            "managed": managed,
        }

    async def submit_evidence_and_dynamics_review(
        self,
        prior_workflow_effect: str,
        corruption_self_and_inner_audit: str,
        *,
        requires_workflow_change: bool,
        inspected_files: list[str] | None = None,
        reanchored_principles_and_raw_evidence: str = "",
        evaluation_complete_and_accurate: bool = True,
        inaccurate_node_ids: list[str] | None = None,
        dynamics_and_imbalance_diagnosis: str = "Primary dynamics not summarized separately.",
        discovered_issues: list[str] | None = None,
        upstream_host_gaps: list[UpstreamHostGap] | None = None,
        resolved_or_falsified_host_gaps: list[str] | None = None,
        ready_to_settle_candidate_or_finish: bool = False,
        is_structural_change: bool = False,
        target_bottleneck_summary: str | None = None,
        superseded_rules_or_shims_to_delete: list[str] | None = None,
        next_check_after_seconds: int | None = None,
        wake_after_inner_events: int | None = None,
    ) -> dict[str, object]:
        """Submit Step-1 primary inner-evidence diagnosis (settles pure wave observation in 1 step when `requires_workflow_change=False`)."""
        self.require_tool_submission("submit_evidence_and_dynamics_review")
        try:
            review = EvidenceAndDynamicsReview(
                inspected_files=inspected_files or [],
                reanchored_principles_and_raw_evidence=reanchored_principles_and_raw_evidence.strip(),
                corruption_self_and_inner_audit=corruption_self_and_inner_audit,
                evaluation_complete_and_accurate=evaluation_complete_and_accurate,
                inaccurate_node_ids=inaccurate_node_ids or [],
                prior_workflow_effect=prior_workflow_effect,
                dynamics_and_imbalance_diagnosis=dynamics_and_imbalance_diagnosis,
                discovered_issues=discovered_issues or [],
                upstream_host_gaps=upstream_host_gaps or [],
                resolved_or_falsified_host_gaps=resolved_or_falsified_host_gaps or [],
                requires_workflow_change=requires_workflow_change,
                ready_to_settle_candidate_or_finish=ready_to_settle_candidate_or_finish,
                is_structural_change=is_structural_change,
                target_bottleneck_summary=target_bottleneck_summary,
                superseded_rules_or_shims_to_delete=superseded_rules_or_shims_to_delete or [],
                next_check_after_seconds=next_check_after_seconds,
                wake_after_inner_events=wake_after_inner_events,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        inspected_session_dirs = _resolve_inspected_session_dirs(
            self.workflow,
            candidate_id=self.active_candidate_id,
        )

        verified: list[str] = []
        for raw in review.inspected_files:
            resolved_path = resolve_inspected_primary_path(
                raw,
                session_dirs=inspected_session_dirs,
            )
            if resolved_path is None:
                raise ToolError(f"`inspected_files` path `{raw}` does not exist on disk.")
            verified.append(str(resolved_path))
        primary_evidence = [
            path
            for path in filter_non_report_primary_paths(verified)
            if Path(path).name not in _RUNTIME_METADATA_ONLY_FILENAMES
        ]
        if verified and not primary_evidence:
            raise ToolError(
                "`inspected_files` cannot contain only derived summary Markdown (`record.md`, "
                "`watchdog/*.md`) or runtime metadata (`checkpoint.json`, `workflow.json`); "
                "inspect primary inner `shared/{target_profile.md,reference_landmarks.json}`, "
                "`knowledge/`, candidate business source files under `workspaces/`, raw `artifacts/`, "
                "`lineage.sqlite3`, or transcripts."
            )
        if review.requires_workflow_change and not (
            review.target_bottleneck_summary and review.target_bottleneck_summary.strip()
        ):
            raise ToolError(
                "Provide `target_bottleneck_summary` when `requires_workflow_change=True`."
            )
        if review.resolved_or_falsified_host_gaps:
            self.workflow.reconcile_upstream_host_gaps(
                resolved_or_falsified_locs=review.resolved_or_falsified_host_gaps,
                flush_handoff=False,
            )
        if review.upstream_host_gaps:
            self.workflow.record_upstream_host_gaps(
                [g.model_dump(mode="json") for g in review.upstream_host_gaps],
                candidate_id=(
                    self.active_candidate_id or self.workflow.checkpoint.observing_candidate_id
                ),
                flush_handoff=False,
            )
        if review.upstream_host_gaps or review.resolved_or_falsified_host_gaps:
            await asyncio.to_thread(self.workflow.write_upstream_graduation_handoff)
        self.current_review = review.model_copy(update={"inspected_files": verified})
        await asyncio.to_thread(write_latest_rsi_review_ledger, self.workflow, self.current_review)
        return {
            "recorded": True,
            "requires_workflow_change": review.requires_workflow_change,
            "next_check_after_seconds": review.next_check_after_seconds,
            "wake_after_inner_events": review.wake_after_inner_events,
        }

    async def create_workflow_candidate(
        self,
        name: ExplorationNameInput,
        description: str,
        source_workflow: str | None = None,
        parent_exploration_ids: list[str] | None = None,
        primary_parent_id: str | None = None,
        target_inner_session: str | None = None,
        target_metrics: list[MetricTarget] | None = None,
        measurements: list[ExperimentMetricResult] | None = None,
    ) -> dict[str, object]:
        """Allocate `#0` baseline or a delta-only candidate workflow overlay under `workspaces/<id>-<slug>/`."""
        rev = self.workflow.task.current_task
        if rev is None:
            raise ToolError("No active TaskRevision.")
        clean_source = (
            source_workflow.strip() if source_workflow and source_workflow.strip() else None
        )
        is_empty = self.workflow.exploration_pool.is_empty()
        if is_empty and clean_source is not None:
            seeded = await seed_baseline_workflow_candidate(
                self.workflow,
                source_workflow=clean_source,
                name=name,
                description=description,
                target_inner_session=target_inner_session,
                target_metrics=target_metrics,
                measurements=measurements,
                workgroup_name=self.workgroup.workgroup_name,
                actor_name=self.agent_name,
                actor_model=self.agent_runtime.agent_config.model,
            )
            self.active_candidate_id = (
                str(seeded["candidate_id"])
                if str(seeded.get("status") or "") in ACTIVE_EXPLORATION_STATUSES
                else None
            )
            return seeded

        chosen_parent: str | None = None
        try:
            if is_empty:
                parent_ids: list[str] = []
            else:
                parent_ids, chosen_parent = validate_and_select_parent_anchors(
                    self.workflow.exploration_pool,
                    parent_exploration_ids or [BASELINE_ID],
                    primary_parent_id=primary_parent_id,
                )
            sub = ExplorationSubmission(
                name=name.strip(),
                description=description.strip(),
                parent_exploration_ids=parent_ids,
                target_metrics=target_metrics or [],
            )
        except (ValidationError, ValueError) as error:
            raise ToolError(str(error)) from error

        model_name = self.agent_runtime.agent_config.model
        item = ExplorationItem(
            **sub.model_dump(),
            provisioned_from_parent_id=chosen_parent,
            status="exploring",
            workgroup_name=self.workgroup.workgroup_name,
            explorer_name=self.agent_name,
            explorer_model=model_name,
            workflow_source=self.workflow.active_workflow_source(),
        )

        self.workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        cid = self.workflow.exploration_pool.add(
            item,
            task_revision_number=rev.revision_number,
            record_entry=f"# Candidate: {sub.name}\n\n{sub.description}\n",
            workspace_root=self.workflow.workspaces_directory,
        )
        created = self.workflow.exploration_pool.get(cid)
        assert created.code_workspace_path is not None
        ws_dir = Path(created.code_workspace_path).resolve()

        if chosen_parent is not None:
            parent_item = self.workflow.exploration_pool.get(chosen_parent)
            if parent_item.code_workspace_path and Path(parent_item.code_workspace_path).is_dir():
                await asyncio.to_thread(
                    copy_workflow_tree,
                    Path(parent_item.code_workspace_path).resolve(),
                    ws_dir,
                )
            else:
                ws_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        else:
            ws_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        if target_inner_session and target_inner_session.strip():
            await validate_non_recursive_inner_session(
                self.workflow,
                target_inner_session.strip(),
                require_existing_record=False,
            )
            self.workflow.register_managed_inner_session(
                target_inner_session.strip(), make_active=True
            )
            self.workflow.record_candidate_inner_session(
                cid, target_inner_session.strip(), register_managed=True
            )
        if cid == BASELINE_ID:
            self.workflow.checkpoint.cold_start_baseline = True
        self.active_candidate_id = cid if created.status in ACTIVE_EXPLORATION_STATUSES else None
        self.workflow.save_checkpoint()
        rec_path = (
            self.workflow.exploration_pool.item_directory(cid, created.name)
            / created.exploration_record_path
        )
        return {
            "candidate_id": cid,
            "status": created.status,
            "workspace_path": str(ws_dir),
            "record_path": str(rec_path),
        }

    async def switch_inner_workflow(
        self,
        candidate_id: str,
        target_inner_session: str | None = None,
        target_mechanism: str = "",
        expected_observable_delta: str = "",
        falsification_signal: str = "",
        verification_horizon_sec: int | None = None,
    ) -> dict[str, object]:
        """Verify candidate workflow hygiene/loadability, write `.workflow-switch`, and record a `FirstLapHypothesis`."""
        cid = candidate_id.strip().lstrip("#")
        item = self.workflow.exploration_pool.get(cid)
        if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
            raise ToolError(f"Candidate `#{cid}` has no workflow directory on disk.")
        cand_dir = Path(item.code_workspace_path).resolve()
        await asyncio.to_thread(
            validate_candidate_workflow_directory,
            cand_dir,
            label=f"Candidate `#{cid}`",
            require_hot_switch_compatible=True,
        )

        inner_ref = (
            target_inner_session or self.workflow.checkpoint.active_inner_session or ""
        ).strip()
        if not inner_ref:
            raise ToolError("Specify `target_inner_session` or bind `active_inner_session` first.")
        inner_dir, _ = await validate_non_recursive_inner_session(
            self.workflow,
            inner_ref,
            require_existing_record=False,
        )
        switch_file = write_workflow_switch_request(
            inner_dir,
            action="deploy",
            workflow_dir=cand_dir,
            reason=target_mechanism.strip() or item.name,
        )
        self.workflow.register_managed_inner_session(inner_ref, make_active=True)
        self.workflow.record_candidate_inner_session(cid, inner_ref, register_managed=True)
        self.workflow.checkpoint.observing_candidate_id = cid

        telemetry = await asyncio.to_thread(collect_session_telemetry_metrics, inner_dir)
        raw_elapsed = telemetry.get("elapsed_seconds")
        elapsed_at_switch = float(raw_elapsed) if isinstance(raw_elapsed, (int, float)) else 0.0
        resolved_horizon = (
            max(1, int(verification_horizon_sec))
            if verification_horizon_sec is not None
            else derive_inner_verification_horizon_seconds(
                self.workflow,
                inner_dir,
                fallback_elapsed_seconds=elapsed_at_switch,
            )
        )
        hyp = FirstLapHypothesis(
            switched_workflow_dir=str(cand_dir),
            target_mechanism=target_mechanism.strip() or item.name,
            expected_observable_delta=expected_observable_delta.strip()
            or (item.description or "")[:240],
            falsification_signal=falsification_signal.strip()
            or "No new slot adopts the deployed workflow or expected mechanism stalls past horizon.",
            verification_horizon_sec=resolved_horizon,
            switched_at_elapsed=elapsed_at_switch,
        )
        self.workflow.checkpoint.first_lap_hypothesis = hyp
        if resolved_horizon is not None:
            self.workflow.checkpoint.next_check_after_seconds = min(
                self.workflow.checkpoint.next_check_after_seconds,
                resolved_horizon,
            )
        self.workflow.save_checkpoint()
        return {
            "switched_inner_session": inner_dir.name,
            "candidate_dir": str(cand_dir),
            "switch_file": str(switch_file),
            "switch_status": "staged_async_for_next_inner_checkpoint",
            "first_lap_hypothesis": hyp.model_dump(mode="json"),
        }

    async def replace_inner_watchdog(
        self,
        evidence_summary: str,
        target_inner_session: str | None = None,
    ) -> dict[str, object]:
        """Trigger a causal clean-slate reset of an inner `Watchdog` caught rubber-stamping or micromanaging."""
        inner_ref = (
            target_inner_session or self.workflow.checkpoint.active_inner_session or ""
        ).strip()
        if not inner_ref:
            raise ToolError("No active inner session bound.")
        _, _, inner_dir = resolve_monitored_session_target(
            self.workflow.session_directory.parent.resolve(), inner_ref
        )
        marker = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / WATCHDOG_CAUSAL_RESET_FILENAME
        marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(marker, evidence_summary.strip() + "\n")
        return {"watchdog_reset_scheduled": inner_dir.name}

    async def submit_supervision_turn(
        self,
        action: SupervisionAction,
        *,
        candidate_id: str | None = None,
        deployment_mode: WorkflowDeploymentMode | None = None,
        deployed_inner_session: str | None = None,
        active_inner_session: str | None = None,
        observing_candidate_id: str | None = None,
        changed_files: list[str] | None = None,
        inspected_candidate_modules: list[str] | None = None,
        verification_commands: list[str] | None = None,
        analysis_summary: str | None = None,
        experiment_summary: str | None = None,
        measurements: list[ExperimentMetricResult] | None = None,
        confirmed_stop_condition: str | None = None,
        finalize_session: bool = False,
        continue_immediately: bool = False,
        next_check_after_seconds: int | None = None,
        wake_after_inner_events: int | None = None,
        first_lap_hypothesis: FirstLapHypothesis | None = None,
    ) -> dict[str, object]:
        """Submit Step-2 workflow supervision decision."""
        self.require_tool_submission("submit_supervision_turn")
        if self.workflow.exploration_pool.is_empty():
            raise ToolError("Register `#0` via `create_workflow_candidate` before submitting.")
        try:
            decision = SupervisionTurnDecision(
                action=action,
                candidate_id=candidate_id,
                deployment_mode=deployment_mode,
                deployed_inner_session=deployed_inner_session,
                active_inner_session=active_inner_session,
                observing_candidate_id=observing_candidate_id,
                changed_files=changed_files or [],
                inspected_candidate_modules=inspected_candidate_modules or [],
                verification_commands=verification_commands or [],
                analysis_summary=analysis_summary,
                experiment_summary=experiment_summary,
                measurements=measurements or [],
                confirmed_stop_condition=confirmed_stop_condition,
                finalize_session=finalize_session,
                continue_immediately=continue_immediately,
                next_check_after_seconds=next_check_after_seconds,
                wake_after_inner_events=wake_after_inner_events,
                first_lap_hypothesis=first_lap_hypothesis,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        if decision.active_inner_session:
            await validate_non_recursive_inner_session(
                self.workflow,
                decision.active_inner_session,
                require_existing_record=False,
            )
            self.workflow.register_managed_inner_session(
                decision.active_inner_session, make_active=True
            )
        if decision.action == "promote_candidate":
            cid = (decision.candidate_id or self.active_candidate_id or "").strip().lstrip("#")
            if not cid:
                raise ToolError("`action='promote_candidate'` requires `candidate_id`.")
            cand_item = self.workflow.exploration_pool.get(cid)
            if cand_item.code_workspace_path and Path(cand_item.code_workspace_path).is_dir():
                cand_dir = Path(cand_item.code_workspace_path).resolve()
                await asyncio.to_thread(
                    validate_candidate_workflow_directory,
                    cand_dir,
                    label=f"Candidate `#{cid}`",
                    require_hot_switch_compatible=(decision.deployment_mode == "hot_switch"),
                )
                if cid != BASELINE_ID and (
                    decision.deployed_inner_session
                    or self.workflow.checkpoint.active_inner_session
                    or self.workflow.checkpoint.candidate_inner_sessions.get(cid)
                ):
                    await asyncio.to_thread(
                        _verify_candidate_inner_adoption_on_disk,
                        self.workflow,
                        candidate_id=cid,
                        cand_dir=cand_dir,
                        deployment_mode=decision.deployment_mode,
                        deployed_inner_session=decision.deployed_inner_session,
                    )
            decision = decision.model_copy(update={"candidate_id": cid})

        self.pending_turn_decision = decision
        return {"recorded": True, "action": decision.action}


class CheckerAgent(BaseAgent):
    """Fresh-context 2-pass blind `Checker` verifying evolved workflow packages and inner evidence."""

    role_name = "Checker"
    mounts_session_skills = False
    mounts_session_knowledge = False
    allows_team_messaging = False
    workspace_permission = "read_exec"
    activity_kind = "reviewing"
    pass1_tools = ExpectedToolCalls(
        step="rsi_checker_pass1",
        tools=frozenset({"submit_workflow_code_and_craft_audit"}),
    )
    pass2_tools = ExpectedToolCalls(
        step="rsi_checker_pass2",
        tools=frozenset({"submit_workflow_check"}),
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> None:
        self.workflow = workflow
        self.active_candidate_id: str | None = None
        self.pending_pass1: WorkflowCodeAndCraftAudit | None = None
        self.pending_pass2: WorkflowCheckDecision | None = None
        self.audit_candidate_dir: Path | None = None

        tools = [
            register_agent_tool(self.submit_workflow_code_and_craft_audit),
            register_agent_tool(self.submit_workflow_check),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.update_system_prompt(
            merge_prompts(
                [
                    workflow.render_role_prompt("common/system.j2", {"role_name": self.role_name}),
                    workflow.render_role_prompt(
                        "checker/system.j2",
                        {"role_name": self.role_name},
                    ),
                ]
            )
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Expose the candidate workflow ID currently under 2-pass blind review."""
        return (self.active_candidate_id,) if self.active_candidate_id else ()

    async def submit_workflow_code_and_craft_audit(
        self,
        inspected_candidate_files: list[str],
        verification_commands_run: list[str],
        *,
        blank_slate_and_three_way_split_clean: bool,
        optimization_task_agnostic_and_craft_clean: bool,
        code_and_prompt_findings: str,
        code_and_prompt_defects: list[str] | None = None,
    ) -> dict[str, object]:
        """Submit Pass-1 blind audit of candidate workflow diff ledger and mechanical hygiene."""
        self.require_tool_submission("submit_workflow_code_and_craft_audit")
        try:
            audit = WorkflowCodeAndCraftAudit(
                inspected_candidate_files=inspected_candidate_files,
                verification_commands_run=verification_commands_run,
                blank_slate_and_three_way_split_clean=blank_slate_and_three_way_split_clean,
                optimization_task_agnostic_and_craft_clean=optimization_task_agnostic_and_craft_clean,
                code_and_prompt_findings=code_and_prompt_findings,
                code_and_prompt_defects=code_and_prompt_defects or [],
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        for raw in audit.inspected_candidate_files:
            p = safe_expanduser(raw.strip())
            if p is None or not p.exists():
                raise ToolError(f"`inspected_candidate_files` entry `{raw}` does not exist.")
        if (
            self.audit_candidate_dir is not None
            and self.audit_candidate_dir.is_dir()
            and not audit.code_and_prompt_defects
        ):
            await asyncio.to_thread(
                validate_candidate_workflow_directory,
                self.audit_candidate_dir,
                label="Audited workflow candidate",
            )
        self.pending_pass1 = audit
        return {"recorded": True}

    async def submit_workflow_check(
        self,
        *,
        approved: bool,
        reason: str,
        inspected_inner_records: list[str] | None = None,
        evaluation_workload_parity_verified: bool = True,
        substantive_velocity_and_synthesis_verified: bool = True,
        evidence_and_dynamics_defects: list[str] | None = None,
        rejection_kind: RsiRejectionKind | None = None,
        falsified_host_gaps: list[str] | None = None,
        followup_notes: list[str] | None = None,
        confirmed_stop_condition: str | None = None,
    ) -> dict[str, object]:
        """Submit Pass-2 inner primary-evidence verification and final verdict."""
        self.require_tool_submission("submit_workflow_check")
        try:
            decision = WorkflowCheckDecision(
                inspected_inner_records=inspected_inner_records or [],
                evaluation_workload_parity_verified=evaluation_workload_parity_verified,
                substantive_velocity_and_synthesis_verified=substantive_velocity_and_synthesis_verified,
                evidence_and_dynamics_defects=evidence_and_dynamics_defects or [],
                approved=approved,
                rejection_kind=rejection_kind,
                falsified_host_gaps=falsified_host_gaps or [],
                reason=reason,
                followup_notes=followup_notes or [],
                confirmed_stop_condition=confirmed_stop_condition,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        inspected_session_dirs = _resolve_inspected_session_dirs(
            self.workflow,
            candidate_id=self.active_candidate_id,
        )
        for raw in decision.inspected_inner_records:
            if (
                resolve_inspected_primary_path(
                    raw,
                    session_dirs=inspected_session_dirs,
                )
                is None
            ):
                raise ToolError(f"`inspected_inner_records` entry `{raw}` does not exist.")
        if (
            decision.approved
            and self.pending_pass1 is not None
            and (
                not self.pending_pass1.blank_slate_and_three_way_split_clean
                or not self.pending_pass1.optimization_task_agnostic_and_craft_clean
                or self.pending_pass1.code_and_prompt_defects
                or decision.evidence_and_dynamics_defects
            )
        ):
            raise ToolError("Cannot set `approved=True` while Pass-1 or Pass-2 defects remain.")
        if decision.confirmed_stop_condition:
            rev = self.workflow.task.current_task
            allowed = list(rev.task_submission.constraints.stop_conditions) if rev else []
            if allowed and decision.confirmed_stop_condition not in allowed:
                raise ToolError(f"`confirmed_stop_condition` must be in {allowed!r}.")
        self.pending_pass2 = decision
        return {"recorded": True, "approved": decision.approved}


def _resolve_inspected_session_dirs(
    workflow: RsiDefaultWorkflow,
    *,
    candidate_id: str | None = None,
) -> list[Path]:
    """Return outer + managed inner session directories for reclaimed-workspace path resolution."""
    inspected_session_dirs: list[Path] = [workflow.session_directory]
    output_root = workflow.session_directory.parent.resolve()
    bound_refs = (
        workflow.checkpoint.candidate_inner_sessions.get(candidate_id, ()) if candidate_id else ()
    )
    inner_refs = [
        ref.strip()
        for ref in (
            workflow.checkpoint.active_inner_session,
            *workflow.checkpoint.managed_inner_sessions,
            *bound_refs,
        )
        if ref and ref.strip()
    ]
    for ref in dict.fromkeys(inner_refs):
        with suppress(ValueError):
            _, _, inner_dir = resolve_monitored_session_target(output_root, ref)
            if inner_dir not in inspected_session_dirs:
                inspected_session_dirs.append(inner_dir)
    return inspected_session_dirs


def _matches_candidate_workflow_path(raw_path: object, cand_dir: Path) -> bool:
    """Return `True` when a saved `workflow_dir` / `workflow_spec` resolves to `cand_dir`."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return False
    resolved_dir = resolve_local_workflow_spec_dir(raw_path.strip())
    if resolved_dir is not None and resolved_dir.resolve() == cand_dir:
        return True
    if (expanded := safe_expanduser(raw_path.strip())) is not None:
        with suppress(OSError):
            raw_p = expanded.resolve()
            if raw_p == cand_dir or (raw_p.name == "workflow.py" and raw_p.parent == cand_dir):
                return True
    return False


def _verify_candidate_inner_adoption_on_disk(
    workflow: RsiDefaultWorkflow,
    *,
    candidate_id: str,
    cand_dir: Path,
    deployment_mode: WorkflowDeploymentMode | None,
    deployed_inner_session: str | None,
) -> None:
    """Verify concrete on-disk inner adoption evidence across `hot_switch`, `resume_reload`, and `clean_relaunch`."""
    output_root = workflow.session_directory.parent.resolve()
    raw_refs: list[str] = []
    if deployed_inner_session and deployed_inner_session.strip():
        raw_refs.append(deployed_inner_session.strip())
    if workflow.checkpoint.active_inner_session:
        raw_refs.append(workflow.checkpoint.active_inner_session.strip())
    for bound_ref in workflow.checkpoint.candidate_inner_sessions.get(candidate_id, ()):
        if bound_ref and bound_ref.strip():
            raw_refs.append(bound_ref.strip())

    target_dirs: list[Path] = []
    for ref in dict.fromkeys(raw_refs):
        with suppress(ValueError):
            _, _, candidate_inner = resolve_monitored_session_target(output_root, ref)
            resolved_inner = candidate_inner.resolve()
            if resolved_inner not in target_dirs:
                target_dirs.append(resolved_inner)
    if not target_dirs:
        return

    primary_inner = target_dirs[0]
    primary_runtime = primary_inner / WorkflowConfig.RUNTIME_DIR_NAME
    pending_switch = primary_runtime / WORKFLOW_SWITCH_REQUEST_NAME
    if pending_switch.is_file():
        pending_req = None
        with suppress(OSError):
            pending_req = parse_workflow_switch_request(
                pending_switch.read_text(encoding="utf-8", errors="replace")
            )
        if (
            pending_req is not None
            and pending_req.action == "deploy"
            and _matches_candidate_workflow_path(str(pending_req.workflow_dir), cand_dir)
        ):
            raise ToolError(
                f"Candidate `#{candidate_id}` is still staged in `{pending_switch}` awaiting "
                "inner turn-boundary adoption; submit `action='observe'` first and "
                "verify post-switch inner execution before `promote_candidate`."
            )

    def _active_workflow_adopted(runtime_dir: Path) -> tuple[bool, bool]:
        active_wf_path = runtime_dir / ACTIVE_WORKFLOW_STATE_NAME
        if not active_wf_path.is_file():
            return False, False
        try:
            active_payload = json.loads(active_wf_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False, False
        if not isinstance(active_payload, dict):
            return False, False
        status = str(active_payload.get("status") or "").strip().lower()
        eff_dir = effective_active_workflow_dir(active_payload)
        is_effective_active = eff_dir is not None and _matches_candidate_workflow_path(
            str(eff_dir), cand_dir
        )
        is_rejected_or_rolled_back = (
            status in ("rolled_back", "rejected")
            and _matches_candidate_workflow_path(active_payload.get("workflow_dir"), cand_dir)
            and not is_effective_active
        )
        return is_effective_active, is_rejected_or_rolled_back

    def _workflow_record_adopted(runtime_dir: Path) -> bool:
        rec_path = runtime_dir / WorkflowConfig.SESSION_RECORD_NAME
        if not rec_path.is_file():
            return False
        try:
            rec_payload = json.loads(rec_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(rec_payload, dict):
            return False
        return _matches_candidate_workflow_path(rec_payload.get("workflow_spec"), cand_dir)

    def _history_reload_adopted(runtime_dir: Path) -> bool:
        history_path = runtime_dir / "workflow_archive" / "history.jsonl"
        if not history_path.is_file():
            return False
        entries = read_jsonl_objects(history_path)
        for entry in reversed(entries):
            action = str(entry.get("action") or "").strip().lower()
            if action == "rollback" and _matches_candidate_workflow_path(
                entry.get("previous_workflow_spec"), cand_dir
            ):
                return False
            if action == "resume_reload" and _matches_candidate_workflow_path(
                entry.get("next_workflow_dir"), cand_dir
            ):
                return True
        return False

    if deployment_mode == "clean_relaunch":
        for inner_dir in target_dirs:
            runtime_dir = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME
            _, rolled_back = _active_workflow_adopted(runtime_dir)
            if not rolled_back and _workflow_record_adopted(runtime_dir):
                return
        raise ToolError(
            f"Candidate `#{candidate_id}` declared `deployment_mode='clean_relaunch'`, but no "
            "attached or `deployed_inner_session` `runtime/workflow.json` records `workflow_spec` "
            f"pointing to `{cand_dir}`. Relaunch and attach the inner session on `{cand_dir}` "
            "before calling `promote_candidate`."
        )

    if deployment_mode == "resume_reload":
        for inner_dir in target_dirs:
            runtime_dir = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME
            active_ok, rolled_back = _active_workflow_adopted(runtime_dir)
            if not _workflow_record_adopted(runtime_dir):
                continue
            if _history_reload_adopted(runtime_dir):
                return
            if not rolled_back and (
                active_ok or not (runtime_dir / ACTIVE_WORKFLOW_STATE_NAME).is_file()
            ):
                return
        raise ToolError(
            f"Candidate `#{candidate_id}` declared `deployment_mode='resume_reload'`, but no "
            "managed inner session's `runtime/workflow.json` (`workflow_spec`) confirms reload onto "
            f"`{cand_dir}`. Run `forersi resume --workflow {cand_dir}` and observe post-reload "
            "execution before calling `promote_candidate`."
        )

    if not (primary_runtime / WorkflowConfig.SESSION_RECORD_NAME).is_file():
        return
    active_ok, rolled_back = _active_workflow_adopted(primary_runtime)
    if rolled_back or (not active_ok and not _workflow_record_adopted(primary_runtime)):
        active_wf_path = primary_runtime / ACTIVE_WORKFLOW_STATE_NAME
        raise ToolError(
            f"Candidate `#{candidate_id}` has not been adopted as active in `{active_wf_path}` "
            "yet (or was rolled back on fault); deploy via `switch_inner_workflow` "
            "and `action='observe'` so post-switch inner nodes execute cleanly before "
            "`promote_candidate`."
        )
