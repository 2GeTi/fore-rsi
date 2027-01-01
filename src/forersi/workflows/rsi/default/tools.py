# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents, schemas, and immutable workflow switching tools for `RsiDefaultWorkflow`."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.account_profiles import seed_child_session_oauth_profiles
from forersi.agent_runtimes.authentication import (
    default_effort_for_harness_model,
    default_harness_allocation_model,
)
from forersi.agent_runtimes.tools.tool_mcp import register_agent_tool
from forersi.config import AgentConfig, WorkflowConfig, user_pricing_path
from forersi.reporting import BASELINE_ID
from forersi.sessions.host import HOST_STARTUP_TIMEOUT_SECONDS
from forersi.sessions.manager import find_terminal_session, stop_workflow_and_terminal
from forersi.sessions.snapshots import snapshot_active_workflow_overlay
from forersi.utils.paths import AGENT_ACCESSIBLE_DIR_MODE, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.coordinator_agent import (
    BaseCoordinatorAgent,
    SubmissionFileInput,
    TaskSubmissionInput,
    normalize_and_validate_team_allocations,
    record_task_submission_intent,
    resolve_coordinator_task_submission,
    scrub_unauthorized_quota_switches,
)
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult, MetricTarget
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    SETTLED_EXPLORATION_STATUSES,
    ExplorationItem,
    ExplorationNameInput,
    ExplorationSubmission,
    validate_and_select_parent_anchors,
)
from forersi.workflow_runtimes.exploration_pool.task import (
    AgentAllocation,
    Task,
    TaskSubmission,
    check_team_backends_ready,
    find_unpriced_budget_models,
    write_discovered_landmarks,
)
from forersi.workflow_runtimes.handoffs.quota_recovery import detached_recovery_process_env
from forersi.workflow_runtimes.knowledge.resolver import (
    resolve_knowledge_specs,
    snapshot_session_knowledge,
)
from forersi.workflow_runtimes.lead_checker_workflow import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.loader import (
    append_workflow_transition_history,
    archive_prior_session_workflow,
    copy_workflow_tree,
    detect_active_session_workflow_spec,
    discover_builtin_workflows,
    load_workflow_class_from_directory,
    resolve_local_workflow_directory,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    ensure_inner_session_attachable,
    write_parent_outer_session_pointer,
)
from forersi.workflow_runtimes.monitoring.session_snapshot import (
    collect_session_telemetry_metrics,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.standards import PRINCIPLES_DIR, resolve_principle_paths
from forersi.workflow_runtimes.types import RequiredText, WorkflowState
from forersi.workflow_runtimes.workflow_check.hygiene import check_workflow_hygiene
from forersi.workflow_runtimes.workflow_check.static_contracts import verify_workflow_templates
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.workgroup import Workgroup

from .checkpoint import DEFAULT_OUTER_WAKE_EVENTS, MIN_OUTER_WAKE_EVENTS, FirstLapHypothesis

if TYPE_CHECKING:
    from .workflow import RsiDefaultWorkflow

type SupervisionAction = Literal["observe", "retire_candidate", "promote_candidate", "finish"]
type RsiRejectionKind = Literal["none", "premise_or_bloat", "local_defect"]

__all__ = [
    "CheckerAgent",
    "CoordinatorAgent",
    "InnerRoleAllocation",
    "RsiRejectionKind",
    "SupervisionAction",
    "SupervisionTurnDecision",
    "SupervisorAgent",
    "WorkflowCheckDecision",
    "allocate_workflow_candidate",
    "commit_supervision_turn",
    "is_disallowed_inner_workflow_class",
    "is_disallowed_inner_workflow_name",
    "pause_inner_session",
    "read_inner_previous_workflow_dir",
    "read_inner_workflow_dir",
    "reload_inner_session_with_workflow",
    "run_detached_inner_cli",
    "stage_managed_inner_session_files",
    "supervisor_principle_file_paths",
    "validate_candidate_workflow_directory",
    "validate_non_recursive_inner_session",
    "validate_workflow_check",
]

_ACTIVE_WORKFLOW_FILE = "active_workflow.json"
_DISALLOWED_INNER_WORKFLOW_NAMES: frozenset[str] = frozenset({"rsi-default", "forersi-maintain"})


def is_disallowed_inner_workflow_name(name: str) -> bool:
    """Return `True` when `name` targets Layer-2 `rsi-default`, Layer-3 `forersi-maintain`, or a sidecar."""
    cleaned = name.strip().lower()
    return cleaned in _DISALLOWED_INNER_WORKFLOW_NAMES or cleaned.startswith("sidecar-")


def is_disallowed_inner_workflow_class(workflow_cls: type[object]) -> bool:
    """Return `True` when `workflow_cls` is not a valid Layer-1 Task workflow target."""
    from forersi.workflows.maintain.default.workflow import ForersiMaintainWorkflow

    from .workflow import RsiDefaultWorkflow

    wf_name = str(getattr(workflow_cls, "workflow_name", "") or "").strip()
    return is_disallowed_inner_workflow_name(wf_name) or issubclass(
        workflow_cls, (RsiDefaultWorkflow, ForersiMaintainWorkflow)
    )


def _reject_disallowed_inner_workflow_spec(spec: str, *, field_name: str) -> None:
    if is_disallowed_inner_workflow_name(spec):
        raise ToolError(f"`{field_name}` must be a Task-layer workflow, never `{spec}`.")
    candidate_path = Path(spec).expanduser()
    if candidate_path.is_dir():
        try:
            loaded_cls = load_workflow_class_from_directory(candidate_path.resolve())
        except Exception:
            return
        if is_disallowed_inner_workflow_class(loaded_cls):
            wf_name = str(getattr(loaded_cls, "workflow_name", "") or spec).strip()
            raise ToolError(f"`{field_name}` must be a Task-layer workflow, never `{wf_name}`.")


class InnerRoleAllocation(BaseModel):
    """Structured inner Task-layer role entry avoiding free-key JSON maps under MCP schemas."""

    model_config = ConfigDict(extra="forbid")
    role: Literal["Explorer", "Experimenter", "Checker", "Watchdog", "Knowledge"]
    allocations: list[AgentAllocation] = Field(min_length=1)


class SupervisionTurnDecision(BaseModel):
    """Single-turn supervision settlement: observe, retire, promote, or finish."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_supervision_turn"
    action: SupervisionAction
    active_inner_session: str | None = None
    candidate_id: str | None = None
    observing_candidate_id: str | None = None
    analysis_summary: str | None = None
    experiment_summary: str | None = None
    measurements: list[ExperimentMetricResult] = Field(default_factory=list)
    confirmed_stop_condition: str | None = None
    finalize_session: bool = False
    continue_immediately: bool = False
    next_check_after_seconds: int | None = Field(default=None, ge=60)
    wake_after_inner_events: int = Field(
        default=DEFAULT_OUTER_WAKE_EVENTS, ge=MIN_OUTER_WAKE_EVENTS
    )
    first_lap_hypothesis: FirstLapHypothesis | None = None


class WorkflowCheckDecision(BaseModel):
    """Zero-history blind `Checker` verdict comparing candidate against clean `v0` and inner evidence."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_workflow_check"
    inspected_files: list[str] = Field(min_length=1)
    approved: bool
    rejection_kind: RsiRejectionKind | None = None
    reason: RequiredText
    followup_notes: list[str] = Field(default_factory=list)
    confirmed_stop_condition: str | None = None


class CoordinatorAgent(BaseCoordinatorAgent):
    """Entry `Coordinator` publishing combined outer + inner task declarations."""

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
            coordinator_tools=(self.submit_task, self.steer_supervisor),
        )

    async def submit_task(
        self,
        task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
        *,
        attach_inner_session: str | None = None,
        inner_workflow: str | None = None,
        inner_roles: list[InnerRoleAllocation] | None = None,
        inner_task_file: str | None = None,
        auto_launch_inner_session: bool | None = None,
        workflow: RsiDefaultWorkflow,
    ) -> dict[str, object]:
        """Submit or revise the combined outer + managed inner task declaration."""
        clean_wf = inner_workflow.strip() if inner_workflow and inner_workflow.strip() else None
        if clean_wf is not None:
            _reject_disallowed_inner_workflow_spec(clean_wf, field_name="inner_workflow")
        raw_attach = (
            attach_inner_session.strip()
            if attach_inner_session and attach_inner_session.strip()
            else (workflow.config.attach_inner or "").strip()
        )
        attached_inner_dir: Path | None = None
        if raw_attach:
            attached_inner_dir, _ = await validate_non_recursive_inner_session(
                workflow, raw_attach, require_existing_record=True
            )
            if attached_inner_dir.resolve() in workflow.reference_session_directories():
                raise ToolError(
                    f"Cannot attach read-only `--reference` session `{raw_attach}` as managed inner."
                )
            try:
                ensure_inner_session_attachable(attached_inner_dir, workflow.session_directory)
            except ValueError as error:
                raise ToolError(str(error)) from error
        parsed = resolve_coordinator_task_submission(
            task_submission, submission_file, session_directory=workflow.session_directory
        )
        normalized_roles: dict[str, list[dict[str, object]]] = {}
        if inner_roles:
            role_map: dict[str, list[AgentAllocation]] = {}
            for raw_entry in inner_roles:
                entry = (
                    raw_entry
                    if isinstance(raw_entry, InnerRoleAllocation)
                    else InnerRoleAllocation.model_validate(raw_entry)
                )
                role_map[entry.role] = list(entry.allocations)
            inner_watchdog = [
                alloc
                for alloc in role_map.get("Watchdog", ())
                if alloc.quota == "unlimited" or (isinstance(alloc.quota, int) and alloc.quota > 0)
            ]
            has_outer_watchdog = any(
                alloc.quota == "unlimited" or (isinstance(alloc.quota, int) and alloc.quota > 0)
                for alloc in parsed.agent_team.roles.get("Watchdog", ())
            )
            if inner_watchdog and not has_outer_watchdog:
                updated_outer_roles = dict(parsed.agent_team.roles)
                updated_outer_roles["Watchdog"] = inner_watchdog
                parsed = parsed.model_copy(
                    update={
                        "agent_team": parsed.agent_team.model_copy(
                            update={"roles": updated_outer_roles}
                        )
                    }
                )
            _, scrubbed = await _validate_inner_submission(
                workflow,
                parsed.model_copy(
                    update={"agent_team": parsed.agent_team.model_copy(update={"roles": role_map})}
                ),
            )
            normalized_roles = {
                role: [alloc.model_dump(mode="json") for alloc in allocs]
                for role, allocs in scrubbed.items()
            }
        result = await submit_lead_checker_task(
            parsed,
            None,
            workflow=workflow,
            role_guidance="Allocate `Supervisor` and `Checker` >= 1.",
        )
        if attached_inner_dir is not None:
            workflow.checkpoint.staged_inner_session = str(attached_inner_dir)
        if clean_wf is not None:
            workflow.checkpoint.staged_inner_workflow = clean_wf
        if normalized_roles:
            workflow.checkpoint.staged_inner_roles = normalized_roles
        if inner_task_file and inner_task_file.strip():
            workflow.checkpoint.staged_inner_task_file = inner_task_file.strip()
        if auto_launch_inner_session is not None:
            workflow.checkpoint.auto_launch_inner_session = bool(auto_launch_inner_session)
        workflow.save_checkpoint()
        for existing_inner in workflow.list_existing_managed_inner_directories():
            with suppress(OSError, ValueError):
                workflow.clear_coupled_inner_local_budgets(existing_inner)
        workflow.sync_outer_operator_intent_to_inner()
        return dict(result)

    async def steer_supervisor(
        self,
        note: RequiredText,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> dict[str, str]:
        """Deliver an operator steering note to `Supervisor`."""
        return await steer_lead_member_tool(
            note,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
            workflow=workflow,
        )


class SupervisorAgent(BaseAgent):
    """Workflow-layer `Supervisor` diagnosing inner runs and evolving immutable workflow directories."""

    role_name = "Supervisor"
    activity_kind = "supervising"
    enables_knowledge_search = True
    step_models = (SupervisionTurnDecision,)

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
        self.awaiting_blind_check = False
        self.blind_check_candidate_id: str | None = None
        tools = [
            register_agent_tool(self.prepare_managed_inner_session),
            register_agent_tool(self.attach_inner_session),
            register_agent_tool(self.create_workflow_candidate),
            register_agent_tool(self.switch_inner_workflow),
            register_agent_tool(self.record_upstream_issue),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.refresh_system_prompt()

    def extra_system_prompt_context(self) -> dict[str, object]:
        return {
            "principle_paths": supervisor_principle_file_paths(),
            "upstream_issues_path": self.workflow.upstream_issues_path(),
        }

    def active_usage_node_ids(self) -> tuple[str, ...]:
        if self.awaiting_blind_check and self.blind_check_candidate_id:
            return (self.blind_check_candidate_id,)
        if self.active_candidate_id:
            with suppress(FileNotFoundError, OSError, sqlite3.Error, ValueError):
                item = self.workflow.exploration_pool.get(self.active_candidate_id)
                if item.status not in ACTIVE_EXPLORATION_STATUSES or item.branch_stop_reason:
                    self.active_candidate_id = None
                    return ()
            return (self.active_candidate_id,)
        return ()

    def has_inflight_external_wait(self) -> bool:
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
        """Pre-stage `<inner>` with `parent_outer_session.json`, delegated budgets, and single-Watchdog defaults."""
        cfg = self.agent_runtime.agent_config
        return await stage_managed_inner_session_files(
            self.workflow,
            target_inner_session,
            candidate_id=candidate_id or self.active_candidate_id,
            inner_task_file=inner_task_file,
            inner_task_submission=inner_task_submission,
            submission_file=submission_file,
            fallback_cfg=cfg,
        )

    async def attach_inner_session(
        self, target_inner_session: str, *, candidate_id: str | None = None, managed: bool = True
    ) -> dict[str, object]:
        """Validate and bind a non-recursive inner Task-layer session."""
        inner_dir, inner_wf_name = await validate_non_recursive_inner_session(
            self.workflow, target_inner_session, require_existing_record=True
        )
        cleaned = target_inner_session.strip()
        if managed:
            try:
                ensure_inner_session_attachable(inner_dir, self.workflow.session_directory)
                self.workflow.register_managed_inner_session(cleaned, make_active=True)
            except ValueError as error:
                raise ToolError(str(error)) from error
        else:
            self.workflow.checkpoint.active_inner_session = cleaned
        if cid := (candidate_id or self.active_candidate_id or "").strip().lstrip("#"):
            self.workflow.record_candidate_inner_session(cid, cleaned, register_managed=managed)
        if managed:
            self.workflow.reanchor_operator_pause_for_attached_inner()
        self.workflow.save_checkpoint()
        return {
            "attached_inner_session": inner_dir.name,
            "session_directory": str(inner_dir),
            "workflow_name": inner_wf_name,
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
        """Allocate `#0` (`v0`) baseline or a new immutable workflow directory under `workspaces/<id>/`."""
        result = await allocate_workflow_candidate(
            self.workflow,
            name=name,
            description=description,
            source_workflow=source_workflow,
            parent_exploration_ids=parent_exploration_ids,
            primary_parent_id=primary_parent_id,
            target_inner_session=target_inner_session,
            target_metrics=target_metrics,
            measurements=measurements,
            workgroup_name=self.workgroup.workgroup_name,
            actor_name=self.agent_name,
            actor_model=self.agent_runtime.agent_config.model,
        )
        self.active_candidate_id = (
            str(result["candidate_id"])
            if str(result.get("status") or "") in ACTIVE_EXPLORATION_STATUSES
            else None
        )
        return result

    async def switch_inner_workflow(
        self,
        candidate_id: str,
        target_inner_session: str | None = None,
        target_mechanism: str = "",
        expected_observable_delta: str = "",
        falsification_signal: str = "",
        verification_horizon_sec: int | None = None,
    ) -> dict[str, object]:
        """Validate immutable workflow directory `candidate_id` and switch `<inner>` at a clean step boundary (`0` rolls back to `v0`)."""
        cid = candidate_id.strip().lstrip("#")
        item = self.workflow.exploration_pool.get(cid)
        if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
            raise ToolError(f"Candidate `#{cid}` has no workflow directory on disk.")
        cand_dir = Path(item.code_workspace_path).resolve()
        await asyncio.to_thread(
            validate_candidate_workflow_directory, cand_dir, label=f"Candidate `#{cid}`"
        )
        inner_ref = (
            target_inner_session or self.workflow.checkpoint.active_inner_session or ""
        ).strip()
        if not inner_ref:
            raise ToolError("Specify `target_inner_session` or bind `active_inner_session` first.")
        inner_dir, _ = await validate_non_recursive_inner_session(self.workflow, inner_ref)
        try:
            ensure_inner_session_attachable(inner_dir, self.workflow.session_directory)
        except ValueError as error:
            raise ToolError(str(error)) from error
        prev_dir = read_inner_workflow_dir(inner_dir) or (
            str(p) if (p := self.workflow.baseline_workspace_path()) else None
        )
        ok, err = await reload_inner_session_with_workflow(
            inner_dir,
            target_workflow_dir=cand_dir,
            previous_workflow_dir=Path(prev_dir) if prev_dir else None,
        )
        if not ok:
            raise ToolError(f"Switch to `{cand_dir}` failed: {err}")
        self.workflow.register_managed_inner_session(inner_ref, make_active=True)
        self.workflow.record_candidate_inner_session(cid, inner_ref, register_managed=True)
        elapsed = float(
            (await asyncio.to_thread(collect_session_telemetry_metrics, inner_dir)).get(
                "elapsed_seconds"
            )
            or 0.0
        )
        if cid == BASELINE_ID:
            self.workflow.checkpoint.observing_candidate_id = (
                self.workflow.checkpoint.first_lap_hypothesis
            ) = None
        else:
            from forersi.workflow_runtimes.monitoring.budget_pacing import (
                compute_proportional_pacing,
            )

            rev = self.workflow.task.current_task
            time_budget = rev.task_submission.constraints.time_budget if rev is not None else None
            default_horizon = compute_proportional_pacing(
                time_budget_seconds=time_budget,
                elapsed_seconds=self.workflow.task.elapsed_seconds,
                is_coupled_rsi=True,
                configured_watchdog_default=1800,
            ).outer_verification_horizon_seconds
            eff_horizon = max(
                60,
                int(
                    verification_horizon_sec
                    if verification_horizon_sec is not None
                    else default_horizon
                ),
            )
            hyp = FirstLapHypothesis(
                switched_workflow_dir=str(cand_dir),
                previous_workflow_dir=prev_dir,
                target_mechanism=target_mechanism.strip() or item.name,
                expected_observable_delta=expected_observable_delta.strip()
                or (item.description or "")[:240],
                falsification_signal=falsification_signal.strip()
                or "Expected behavioral delta absent in inner trajectories.",
                verification_horizon_sec=eff_horizon,
                switched_at_elapsed=elapsed,
            )
            (
                self.workflow.checkpoint.observing_candidate_id,
                self.workflow.checkpoint.first_lap_hypothesis,
            ) = cid, hyp
            cur_next = self.workflow.checkpoint.next_check_after_seconds
            self.workflow.checkpoint.next_check_after_seconds = (
                min(cur_next, hyp.verification_horizon_sec)
                if cur_next is not None
                else hyp.verification_horizon_sec
            )
        self.workflow.save_checkpoint()
        return {
            "switched_inner_session": inner_dir.name,
            "candidate_id": cid,
            "candidate_dir": str(cand_dir),
            "rolled_back_to_v0": cid == BASELINE_ID,
        }

    async def record_upstream_issue(
        self, location: RequiredText, summary: RequiredText, evidence_path: str = ""
    ) -> dict[str, str]:
        """Log a verified platform/runtime bug into plain Markdown `<session>/upstream_issues.md` instead of patching around it."""
        return {
            "upstream_issues_path": str(
                await asyncio.to_thread(
                    self.workflow.record_upstream_issue,
                    location,
                    summary,
                    evidence_path=evidence_path,
                )
            ),
            "recorded": "true",
        }


class CheckerAgent(BaseAgent):
    """Fresh zero-history blind `Checker` verifying evolved workflow directories and inner evidence."""

    role_name = "Checker"
    mounts_session_skills = False
    mounts_session_knowledge = False
    allows_team_messaging = False
    activity_kind = "reviewing"
    step_models = (WorkflowCheckDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: RsiDefaultWorkflow,
    ) -> None:
        self.workflow, self.active_candidate_id = workflow, None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2", {"role_name": self.role_name}),
                workflow.render_role_prompt("checker/system.j2", {"role_name": self.role_name}),
            ]
        )

    def active_usage_node_ids(self) -> tuple[str, ...]:
        return (self.active_candidate_id,) if self.active_candidate_id else ()


async def commit_supervision_turn(
    supervisor: SupervisorAgent, decision: SupervisionTurnDecision
) -> SupervisionTurnDecision:
    """Validate `Supervisor` turn submission against pool state and candidate syntax/hygiene."""
    wf = supervisor.workflow
    if wf.exploration_pool.is_empty():
        raise ToolError("Register `#0` via `create_workflow_candidate` before submitting.")
    if decision.active_inner_session:
        await validate_non_recursive_inner_session(wf, decision.active_inner_session)
        wf.register_managed_inner_session(decision.active_inner_session, make_active=True)
    cid = (
        (
            decision.candidate_id
            or supervisor.active_candidate_id
            or wf.checkpoint.observing_candidate_id
            or ""
        )
        .strip()
        .lstrip("#")
    )
    if decision.action in ("retire_candidate", "promote_candidate"):
        if not cid:
            raise ToolError(f"`action={decision.action!r}` requires `candidate_id`.")
        if cid == BASELINE_ID:
            raise ToolError(
                f"`action={decision.action!r}` cannot target baseline `#{BASELINE_ID}`."
            )
        try:
            cand = wf.exploration_pool.get(cid)
        except FileNotFoundError as error:
            raise ToolError(
                f"Candidate `#{cid}` does not exist in the exploration pool."
            ) from error
        if cand.status in SETTLED_EXPLORATION_STATUSES:
            raise ToolError(
                f"Candidate `#{cid}` is already settled (`{cand.status}`) and cannot be {decision.action}."
            )
        if (
            decision.action == "promote_candidate"
            and cand.code_workspace_path
            and Path(cand.code_workspace_path).is_dir()
        ):
            await asyncio.to_thread(
                validate_candidate_workflow_directory,
                Path(cand.code_workspace_path).resolve(),
                label=f"Candidate `#{cid}`",
            )
        decision = decision.model_copy(update={"candidate_id": cid})
    elif decision.action == "finish" and cid:
        try:
            wf.exploration_pool.get(cid)
        except FileNotFoundError as error:
            raise ToolError(
                f"Candidate `#{cid}` does not exist in the exploration pool."
            ) from error
        decision = decision.model_copy(update={"candidate_id": cid})
    return decision


def validate_workflow_check(
    workflow: RsiDefaultWorkflow,
    decision: WorkflowCheckDecision,
    *,
    audit_candidate_dir: Path | None,
) -> WorkflowCheckDecision:
    """Validate blind `Checker` verdict files, candidate directory syntax, and stop condition."""
    for raw in decision.inspected_files:
        if not Path(raw.strip()).expanduser().exists():
            raise ToolError(f"`inspected_files` entry `{raw}` does not exist on disk.")
    if decision.approved and audit_candidate_dir and audit_candidate_dir.is_dir():
        validate_candidate_workflow_directory(
            audit_candidate_dir, label="Audited workflow candidate"
        )
    if decision.confirmed_stop_condition:
        rev = workflow.task.current_task
        allowed = list(rev.task_submission.constraints.stop_conditions) if rev else []
        if allowed and decision.confirmed_stop_condition not in allowed:
            raise ToolError(f"`confirmed_stop_condition` must be in {allowed!r}.")
    return decision


async def allocate_workflow_candidate(
    workflow: RsiDefaultWorkflow,
    *,
    name: str | None = None,
    description: str | None = None,
    source_workflow: str | None = None,
    parent_exploration_ids: list[str] | None = None,
    primary_parent_id: str | None = None,
    target_inner_session: str | None = None,
    target_metrics: list[MetricTarget] | None = None,
    measurements: list[ExperimentMetricResult] | None = None,
    workgroup_name: str = "supervisors",
    actor_name: str = "host-bootstrap",
    actor_model: str | None = None,
) -> dict[str, object]:
    """Allocate `#0` (`v0`) baseline or a derived immutable workflow directory."""
    if (rev := workflow.task.current_task) is None:
        raise ToolError("No active TaskRevision.")
    clean_source = source_workflow.strip() if source_workflow and source_workflow.strip() else None
    is_empty = workflow.exploration_pool.is_empty()
    seeding_v0 = is_empty and clean_source is not None
    if seeding_v0 and clean_source is not None:
        _reject_disallowed_inner_workflow_spec(clean_source, field_name="source_workflow")
    try:
        parent_ids, chosen_parent = (
            ([], None)
            if is_empty
            else validate_and_select_parent_anchors(
                workflow.exploration_pool,
                parent_exploration_ids or [BASELINE_ID],
                primary_parent_id=primary_parent_id,
                require_mature_anchor=True,
            )
        )
        sub = ExplorationSubmission(
            name=name.strip() if name and name.strip() else f"Baseline v0 ({clean_source})",
            description=description.strip()
            if description and description.strip()
            else f"Clean immutable v0 workflow baseline derived from `{clean_source}`.",
            parent_exploration_ids=parent_ids,
            target_metrics=target_metrics or [],
        )
    except (ValidationError, ValueError) as error:
        raise ToolError(str(error)) from error

    item = ExplorationItem(
        **sub.model_dump(),
        provisioned_from_parent_id=chosen_parent,
        status="mature" if seeding_v0 else "exploring",
        experiment_result="succeeded" if seeding_v0 else None,
        experiment_summary=f"Clean v0 baseline ({clean_source})." if seeding_v0 else None,
        analysis_summary="Registered starting workflow baseline #0 (v0)." if seeding_v0 else None,
        measurements=list(measurements or ()),
        workgroup_name=workgroup_name,
        explorer_name=actor_name,
        explorer_model=actor_model,
        checker_name=actor_name if seeding_v0 else None,
        checker_model=actor_model if seeding_v0 else None,
        workflow_source=clean_source or str(workflow.config.workflow_name),
    )
    workflow.workspaces_directory.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
    cid = workflow.exploration_pool.add(
        item,
        task_revision_number=rev.revision_number,
        record_entry=f"# Candidate: {sub.name}\n\n{sub.description}\n",
        workspace_root=workflow.workspaces_directory,
    )
    created = workflow.exploration_pool.get(cid)
    assert created.code_workspace_path is not None
    ws_dir = Path(created.code_workspace_path).resolve()
    if seeding_v0 and clean_source is not None:
        builtins = await asyncio.to_thread(discover_builtin_workflows)
        if clean_source in builtins:
            await asyncio.to_thread(
                _scaffold_v0_dir, ws_dir, clean_source, builtins[clean_source].target
            )
        else:
            if not (src := Path(clean_source).expanduser().resolve()).is_dir():
                raise ToolError(f"`source_workflow` directory not found: {src}")
            await asyncio.to_thread(copy_workflow_tree, src, ws_dir)
    elif (
        chosen_parent is not None
        and (pws := workflow.exploration_pool.get(chosen_parent).code_workspace_path)
        and Path(pws).is_dir()
    ):
        await asyncio.to_thread(copy_workflow_tree, Path(pws).resolve(), ws_dir)
    else:
        ws_dir.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
    if target_inner_session and target_inner_session.strip():
        await validate_non_recursive_inner_session(workflow, target_inner_session.strip())
        workflow.register_managed_inner_session(target_inner_session.strip(), make_active=True)
        workflow.record_candidate_inner_session(
            cid, target_inner_session.strip(), register_managed=True
        )
    workflow.save_checkpoint()
    return {
        "candidate_id": cid,
        "status": created.status,
        "workspace_path": str(ws_dir),
        "record_path": str(
            workflow.exploration_pool.item_directory(cid) / created.exploration_record_path
        ),
    }


def _scaffold_v0_dir(target_dir: Path, builtin_name: str, builtin_target: str) -> None:
    module_path, _, cls_name = builtin_target.partition(":")
    derived = f"Evolved{cls_name}"
    target_dir.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
    write_private_text(
        target_dir / "README.md",
        f"# `{derived}`\n\nImmutable workflow derived from `{builtin_name}`.\n",
    )
    write_private_text(
        target_dir / "workflow.py",
        "# SPDX-License-Identifier: Apache-2.0\n# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
        f'"""Immutable workflow directory derived from `{builtin_name}`."""\n\nfrom pathlib import Path\nfrom typing import ClassVar\n\n'
        f'from {module_path} import {cls_name}\n\n__all__ = ["{derived}"]\n\nWORKFLOW_DIR = Path(__file__).resolve().parent\n\n\n'
        f'class {derived}({cls_name}):\n    workflow_name = "{builtin_name}"\n'
        f'    prompts_dirs: ClassVar[tuple[Path, ...]] = (WORKFLOW_DIR / "prompts", *{cls_name}.prompts_dirs)\n',
    )


def read_inner_workflow_dir(inner_dir: Path) -> str | None:
    """Read the active immutable workflow directory path for `inner_dir`, if recorded."""
    spec = detect_active_session_workflow_spec(inner_dir)
    if not spec:
        return None
    resolved = resolve_local_workflow_directory(spec, base_dir=inner_dir)
    return str(resolved) if resolved is not None else None


def read_inner_previous_workflow_dir(inner_dir: Path) -> Path | None:
    """Read `previous_workflow_dir` from `<inner>/runtime/active_workflow.json` when present on disk."""
    active_file = WorkflowRunner.runtime_directory(inner_dir) / _ACTIVE_WORKFLOW_FILE
    if not active_file.is_file():
        return None
    with suppress(OSError, UnicodeError, json.JSONDecodeError, ValueError):
        payload = json.loads(active_file.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            raw_prev = payload.get("previous_workflow_dir")
            if isinstance(raw_prev, str) and raw_prev.strip():
                candidate = Path(raw_prev.strip()).expanduser().resolve()
                if candidate.is_dir():
                    return candidate
    return None


async def pause_inner_session(
    inner_dir: Path,
    *,
    timeout_seconds: float = 45.0,
    silent: bool = False,
    clear_request_on_timeout: bool = True,
) -> bool:
    """Request cooperative clean-boundary pause without killing background experiments."""
    rec = WorkflowRunner.read_workflow_session(inner_dir)
    if not rec or str(rec.get("state") or "").strip().lower() != WorkflowState.RUNNING.value:
        return True
    stop_req_path = WorkflowRunner.stop_request_path(inner_dir)
    write_private_text(stop_req_path, "silent_pause\n" if silent else "pause\n")
    deadline = monotonic() + timeout_seconds
    while monotonic() < deadline:
        cur = WorkflowRunner.read_workflow_session(inner_dir)
        if (
            cur is None
            or str(cur.get("state") or "").strip().lower() != WorkflowState.RUNNING.value
        ):
            return True
        await asyncio.sleep(1.0)
    final_rec = WorkflowRunner.read_workflow_session(inner_dir)
    paused = (
        final_rec is None
        or str(final_rec.get("state") or "").strip().lower() != WorkflowState.RUNNING.value
    )
    if not paused and clear_request_on_timeout:
        with suppress(OSError):
            stop_req_path.unlink(missing_ok=True)
    return paused


def _read_launch_log_tail(log_path: Path, *, max_bytes: int = 4096) -> str:
    if not log_path.is_file():
        return ""
    with suppress(OSError):
        data = log_path.read_bytes()
        if len(data) > max_bytes:
            data = data[-max_bytes:]
        return data.decode("utf-8", errors="replace").strip()
    return ""


async def run_detached_inner_cli(
    inner_dir: Path, cmd: Sequence[str], *, cwd: Path
) -> tuple[bool, str]:
    """Spawn detached `forersi run/resume` and wait for `<inner>/runtime/workflow.json` to reach `RUNNING`."""

    def _host_identity(record: Mapping[str, object] | None) -> tuple[object, object, str]:
        if not isinstance(record, Mapping):
            return (None, None, "")
        return (
            record.get("pid"),
            record.get("process_created_at"),
            str(record.get("workflow_spec") or "").strip(),
        )

    pre_launch_identity = _host_identity(
        await asyncio.to_thread(WorkflowRunner.read_workflow_session, inner_dir)
    )
    rt_dir = WorkflowRunner.runtime_directory(inner_dir)
    launch_log_path = rt_dir / "inner_launch.log"
    proc: asyncio.subprocess.Process | None = None
    succeeded = False
    try:
        log_handle = None
        try:
            rt_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            log_fd = os.open(
                launch_log_path,
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                0o600,
            )
            log_handle = os.fdopen(log_fd, "wb")
            stdio_target: int | object = log_handle
        except OSError:
            if log_handle is not None:
                with suppress(OSError):
                    log_handle.close()
                log_handle = None
            stdio_target = subprocess.DEVNULL
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(cwd),
                env=detached_recovery_process_env(),
                stdin=subprocess.DEVNULL,
                stdout=stdio_target,  # type: ignore[arg-type]
                stderr=stdio_target,  # type: ignore[arg-type]
                start_new_session=(os.name != "nt"),
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
        finally:
            if log_handle is not None:
                with suppress(OSError):
                    log_handle.close()

        deadline = monotonic() + HOST_STARTUP_TIMEOUT_SECONDS
        while monotonic() < deadline:
            rec = await asyncio.to_thread(WorkflowRunner.read_workflow_session, inner_dir)
            if isinstance(rec, Mapping):
                st = str(rec.get("state") or "").strip().lower()
                has_valid_pid = WorkflowRunner.has_valid_process_identity(
                    rec.get("pid"), rec.get("process_created_at")
                )
                if (
                    st == WorkflowState.RUNNING.value
                    and has_valid_pid
                    and (_host_identity(rec) != pre_launch_identity or proc.returncode == 0)
                ):
                    succeeded = True
                    return True, ""
                if (
                    st in (WorkflowState.STOPPED.value, WorkflowState.INTERRUPTED.value, "failed")
                    and proc.returncode is not None
                ):
                    break
            if proc.returncode is not None and proc.returncode != 0:
                break
            await asyncio.sleep(1.0)
        if proc.returncode is None:
            with suppress(TimeoutError, ProcessLookupError, OSError):
                await asyncio.wait_for(proc.wait(), timeout=1.0)
        err_text = await asyncio.to_thread(_read_launch_log_tail, launch_log_path)
        return False, err_text or "Inner session failed to reach RUNNING."
    except Exception as error:
        return False, str(error)
    finally:
        if not succeeded and proc is not None and proc.returncode is None:
            with suppress(ProcessLookupError, OSError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                with suppress(ProcessLookupError, OSError):
                    proc.kill()
                with suppress(TimeoutError, OSError):
                    await asyncio.wait_for(proc.wait(), timeout=1.0)


async def reload_inner_session_with_workflow(
    inner_dir: Path, *, target_workflow_dir: Path, previous_workflow_dir: Path | None
) -> tuple[bool, str]:
    """Switch `inner_dir` to `target_workflow_dir` at a clean step boundary, rolling back on failure."""
    target, prev = (
        target_workflow_dir.resolve(),
        previous_workflow_dir.resolve() if previous_workflow_dir else None,
    )
    rt = WorkflowRunner.runtime_directory(inner_dir)

    async def read_elapsed_seconds() -> float:
        return float(
            (await asyncio.to_thread(collect_session_telemetry_metrics, inner_dir)).get(
                "elapsed_seconds"
            )
            or 0.0
        )

    def write_rec(
        status: str, *, elapsed_seconds: float, err: str | None = None, fb: Path | None = None
    ) -> None:
        rt.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(
            rt / _ACTIVE_WORKFLOW_FILE,
            json.dumps(
                {
                    "status": status,
                    "workflow_dir": str(target),
                    "previous_workflow_dir": str(prev) if prev else None,
                    "fallback_dir": str(fb) if fb else None,
                    "switched_at_elapsed_seconds": round(elapsed_seconds, 3),
                    "error": err,
                },
                indent=2,
            )
            + "\n",
        )
        if status == "active":
            snapshot_active_workflow_overlay(inner_dir)

    if not (rt / WorkflowConfig.SESSION_RECORD_NAME).is_file():
        initial_elapsed = await read_elapsed_seconds()
        await asyncio.to_thread(write_rec, "active", elapsed_seconds=initial_elapsed)
        return True, ""
    if not await pause_inner_session(inner_dir):
        return (
            False,
            "Timed out waiting for inner session to pause at clean step boundary "
            "(removed any unread `.stop-request`; check inner session status before retrying).",
        )
    # Read fresh post-pause elapsed telemetry after the inner host has flushed its final clock/usage.
    elapsed = await read_elapsed_seconds()
    with suppress(OSError):
        await asyncio.to_thread(
            archive_prior_session_workflow,
            inner_dir,
            target,
            action="switch",
            switched_at_elapsed_seconds=elapsed,
        )
    base_cmd = [
        sys.executable,
        "-m",
        "forersi",
        "resume",
        "--detach",
        "--session",
        inner_dir.name,
        "--output-dir",
        str(inner_dir.parent.resolve()),
        "--workflow",
    ]
    ok, err = await run_detached_inner_cli(
        inner_dir, [*base_cmd, str(target)], cwd=inner_dir.parent.resolve()
    )
    if ok:
        await asyncio.to_thread(write_rec, "active", elapsed_seconds=elapsed)
        return True, ""
    rb_ok = False
    rb_err = "No previous workflow directory available for rollback."
    if prev and prev.is_dir():
        rb_ok, rb_err = await run_detached_inner_cli(
            inner_dir, [*base_cmd, str(prev)], cwd=inner_dir.parent.resolve()
        )
    with suppress(OSError):
        await asyncio.to_thread(
            append_workflow_transition_history,
            inner_dir,
            action="rollback" if rb_ok else "rollback_failed",
            previous_workflow_spec=str(target),
            next_workflow_spec=str(prev) if prev else "task-default",
            switched_at_elapsed_seconds=elapsed,
        )
    if rb_ok:
        await asyncio.to_thread(write_rec, "rolled_back", elapsed_seconds=elapsed, err=err, fb=prev)
        return False, f"{err} (rolled back to `{prev}`)"
    full_err = f"{err} (rollback_failed to `{prev}`: {rb_err})"
    await asyncio.to_thread(
        write_rec, "rollback_failed", elapsed_seconds=elapsed, err=full_err, fb=prev
    )
    return False, full_err


def validate_candidate_workflow_directory(cand_dir: Path, *, label: str) -> None:
    """Verify mechanical hygiene, Python syntax/import load, non-recursive role type, and `.j2` templates."""
    if (hygiene := check_workflow_hygiene(cand_dir, knowledge_source="builtin")).violations:
        raise ToolError(f"{label} failed mechanical hygiene: {list(hygiene.violations)}")
    try:
        loaded_cls = load_workflow_class_from_directory(cand_dir)
    except Exception as error:
        raise ToolError(f"{label} failed syntax/import load: {error}") from error
    wf_name = str(getattr(loaded_cls, "workflow_name", "") or "").strip()
    if is_disallowed_inner_workflow_class(loaded_cls):
        raise ToolError(f"{label} must be a Task-layer workflow, not `{wf_name}`.")
    if (prompts_root := cand_dir / "prompts").is_dir():
        candidate_prompt_dirs = tuple(
            dict.fromkeys(
                [
                    prompts_root.resolve(),
                    *(Path(p).resolve() for p in getattr(loaded_cls, "prompts_dirs", ())),
                ]
            )
        )
        _, template_violations = verify_workflow_templates(wf_name, candidate_prompt_dirs)
        if template_violations:
            raise ToolError(f"{label} failed template checks: {template_violations}")


def _zero_inner_watchdog_roles(
    roles: Mapping[str, Sequence[AgentAllocation]],
    fallback_alloc: AgentAllocation | None = None,
) -> dict[str, list[AgentAllocation]]:
    """Force inner `Watchdog` quota to `0` so outer `rsi-default` runs the sole unified `Watchdog`."""
    cleaned: dict[str, list[AgentAllocation]] = {k: list(v) for k, v in roles.items()}
    existing_wd = cleaned.get("Watchdog")
    if existing_wd:
        cleaned["Watchdog"] = [alloc.model_copy(update={"quota": 0}) for alloc in existing_wd]
    else:
        donor = fallback_alloc or next((a for allocs in cleaned.values() for a in allocs), None)
        if donor is not None:
            cleaned["Watchdog"] = [donor.model_copy(update={"quota": 0})]
    return cleaned


async def _validate_inner_submission(
    workflow: RsiDefaultWorkflow, inner_submission: TaskSubmission
) -> tuple[TaskSubmission, dict[str, list[AgentAllocation]]]:
    raw_roles = _zero_inner_watchdog_roles(inner_submission.agent_team.roles)
    sub, scrubbed = scrub_unauthorized_quota_switches(
        workflow,
        inner_submission,
        raw_roles,
        disk_auto_resume=bool(workflow.config.auto_resume_on_quota_reset),
    )
    scrubbed = normalize_and_validate_team_allocations(
        workflow, scrubbed, error_prefix="Inner task declaration was not accepted"
    )
    scrubbed = _zero_inner_watchdog_roles(scrubbed)
    outer_rev = workflow.task.current_task
    if (
        (outer_rev is not None and outer_rev.task_submission.constraints.cost_budget is not None)
        or sub.constraints.cost_budget is not None
    ) and (
        unpriced := find_unpriced_budget_models(
            workflow,
            scrubbed,
            workflow.cached_usage_summary or await asyncio.to_thread(workflow.collect_usage),
        )
    ):
        raise ToolError(
            f"Inner task requires USD pricing for {unpriced!r}; configure {user_pricing_path()}."
        )
    if problem := await check_team_backends_ready(workflow, scrubbed):
        raise ToolError(f"Inner task declaration was not accepted: {problem}")
    return sub, scrubbed


async def stage_managed_inner_session_files(
    workflow: RsiDefaultWorkflow,
    target_inner_session: str,
    *,
    candidate_id: str | None = None,
    inner_task_file: str | None = None,
    inner_task_submission: TaskSubmissionInput = None,
    submission_file: SubmissionFileInput = None,
    fallback_cfg: AgentConfig | None = None,
    register_managed: bool = True,
) -> dict[str, object]:
    """Pre-stage `<inner>` with `parent_outer_session.json`, delegated budgets, and single-Watchdog defaults."""
    if (outer_rev := workflow.task.current_task) is None:
        raise ToolError("No active outer `TaskRevision` exists yet.")
    inner_dir, _ = await validate_non_recursive_inner_session(workflow, target_inner_session)
    if inner_dir.resolve() in workflow.reference_session_directories():
        raise ToolError(f"`{target_inner_session}` is a read-only `--reference` session.")
    if (WorkflowRunner.runtime_directory(inner_dir) / WorkflowConfig.SESSION_RECORD_NAME).is_file():
        raise ToolError(
            f"Inner session `{inner_dir.name}` already exists; use `attach_inner_session`."
        )
    explicit_task: Path | None = None
    if inner_task_file and inner_task_file.strip():
        raw = Path(inner_task_file.strip()).expanduser()
        explicit_task = (
            raw.resolve() if raw.is_absolute() else (workflow.working_directory / raw).resolve()
        )
        if not explicit_task.is_file():
            raise ToolError(f"`inner_task_file` does not exist: {explicit_task}")
    inner_dir.mkdir(mode=AGENT_ACCESSIBLE_DIR_MODE, parents=True, exist_ok=True)
    pointer = write_parent_outer_session_pointer(inner_dir, workflow.session_directory)
    with suppress(OSError, ValueError):
        await asyncio.to_thread(
            seed_child_session_oauth_profiles,
            workflow.session_directory,
            inner_dir,
            fallback_specs=workflow.config.account_profiles,
            default_harness=workflow.config.harness_or_default,
        )

    base_sub: TaskSubmission | None = None
    if inner_task_submission is not None or bool(submission_file and submission_file.strip()):
        base_sub = resolve_coordinator_task_submission(
            inner_task_submission, submission_file, session_directory=workflow.session_directory
        )
    elif explicit_task is None or bool(workflow.checkpoint.staged_inner_roles):
        outer_sub = outer_rev.task_submission
        harness = canonical_harness_name(
            (fallback_cfg.harness if fallback_cfg else None)
            or workflow.config.harness
            or workflow.default_agent_config.harness
        )
        model = (
            (fallback_cfg.model if fallback_cfg else None)
            or workflow.config.entry_model
            or default_harness_allocation_model(
                harness, session_directory=workflow.session_directory
            )
        )
        alloc = AgentAllocation(
            harness=harness,
            model=model,
            effort=(fallback_cfg.effort if fallback_cfg else None)
            or workflow.config.entry_effort
            or default_effort_for_harness_model(
                harness, model, session_directory=workflow.session_directory
            ),
            quota=1,
        )
        roles: dict[str, list[AgentAllocation]] = {}
        for role_name, raw_allocs in workflow.checkpoint.staged_inner_roles.items():
            with suppress(ValidationError):
                if parsed_allocs := [
                    AgentAllocation.model_validate(a, strict=False) for a in raw_allocs
                ]:
                    roles[role_name] = parsed_allocs
        roles.setdefault("Explorer", [alloc.model_copy()])
        chk = (outer_sub.agent_team.roles.get("Checker") or [alloc])[0].model_copy(
            update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()}
        )
        roles.setdefault("Checker", [chk])
        roles.setdefault("Experimenter", [alloc.model_copy()])
        roles = _zero_inner_watchdog_roles(roles, fallback_alloc=alloc)
        base_sub = outer_sub.model_copy(
            update={"agent_team": outer_sub.agent_team.model_copy(update={"roles": roles})}
        )

    inner_rev_path: str | None = None
    inner_knowledge_specs: list[str] = []
    if base_sub is not None:
        sub, scrubbed = await _validate_inner_submission(workflow, base_sub)
        filtered_extra_kb = [
            spec.strip()
            for spec in sub.extra_knowledge
            if spec.strip()
            and spec.strip().lower() != "workflows"
            and not spec.strip().lower().startswith("workflows/")
        ]
        prepared = sub.model_copy(
            update={
                "agent_team": sub.agent_team.model_copy(update={"roles": scrubbed}),
                "extra_knowledge": filtered_extra_kb,
                "constraints": sub.constraints.model_copy(
                    update={
                        "cost_budget": None,
                        "token_budget": None,
                        "time_budget": None,
                        "harness_budgets": {},
                    }
                ),
            }
        )
        inner_rev = Task(inner_dir, auto_start_clock=False).publish_task(prepared)
        inner_rev_path = str(inner_rev.revision_file_path)
        record_task_submission_intent(
            inner_dir, None, inner_rev, task_file=explicit_task or workflow.config.task
        )
        if prepared.reference_benchmarks:
            with suppress(OSError):
                write_discovered_landmarks(inner_dir, prepared.reference_benchmarks)
        inner_knowledge_specs.extend(filtered_extra_kb)

    for raw_cli_kb in workflow.config.knowledge:
        cleaned_kb = raw_cli_kb.strip()
        if (
            cleaned_kb
            and cleaned_kb.lower() != "workflows"
            and not cleaned_kb.lower().startswith("workflows/")
            and cleaned_kb not in inner_knowledge_specs
        ):
            inner_knowledge_specs.append(cleaned_kb)
    if inner_knowledge_specs:
        with suppress(OSError, ValueError):
            resolved_kbs = await asyncio.to_thread(
                resolve_knowledge_specs,
                inner_knowledge_specs,
                working_directory=workflow.working_directory,
            )
            if resolved_kbs:
                await asyncio.to_thread(
                    snapshot_session_knowledge,
                    inner_dir,
                    resolved_kbs,
                    additive=True,
                )

    if register_managed:
        workflow.register_managed_inner_session(target_inner_session.strip(), make_active=True)
        if cid := (candidate_id or "").strip().lstrip("#"):
            workflow.record_candidate_inner_session(
                cid, target_inner_session.strip(), register_managed=True
            )
    workflow.sync_outer_operator_intent_to_inner(inner_dir)
    workflow.save_checkpoint()
    return {
        "prepared_inner_session": inner_dir.name,
        "session_directory": str(inner_dir),
        "parent_outer_session_file": str(pointer),
        "inner_task_file": str(explicit_task) if explicit_task else None,
        "inner_references": [str(ref.directory.resolve()) for ref in workflow.reference_sessions],
        "inner_knowledge": inner_knowledge_specs,
        "revision_file": inner_rev_path,
        "budget_owner": str(workflow.session_directory),
    }


def supervisor_principle_file_paths() -> tuple[Path, ...]:
    repo_root = next(
        (
            c.resolve()
            for c in (PRINCIPLES_DIR.parents[3], Path.cwd())
            if (c / "docs" / "code-style.md").is_file()
        ),
        None,
    )
    return resolve_principle_paths(
        ("oversight", "eval", "code_style", "code_review"), repository_root=repo_root
    )


async def validate_non_recursive_inner_session(
    workflow: RsiDefaultWorkflow, inner_ref: str, *, require_existing_record: bool = False
) -> tuple[Path, str]:
    """Reject self-reference or recursive `rsi-default` inner sessions."""
    if not inner_ref.strip():
        raise ToolError("`target_inner_session` cannot be empty.")
    try:
        resolved = resolve_monitored_session_target(
            workflow.session_directory.parent.resolve(), inner_ref.strip()
        )[2].resolve()
    except ValueError as error:
        raise ToolError(str(error)) from error
    if resolved == workflow.session_directory.resolve():
        raise ToolError("Inner session cannot be the outer `rsi-default` session itself.")
    rec_file = WorkflowRunner.runtime_directory(resolved) / WorkflowConfig.SESSION_RECORD_NAME
    raw_rec = WorkflowRunner.read_workflow_session(resolved) if rec_file.is_file() else None
    if require_existing_record and not rec_file.is_file():
        raise ToolError(
            f"Inner session `{inner_ref.strip()}` has no `runtime/workflow.json` on disk."
        )
    inferred = WorkflowRunner.infer_saved_workflow_name(resolved, raw_rec) if raw_rec else ""
    raw_spec = str((raw_rec or {}).get("workflow_spec") or "").strip()
    if inferred.startswith("sidecar-") or raw_spec.startswith("sidecar-"):
        raise ToolError(
            f"Inner session `{resolved.name}` uses sidecar workflow `{inferred or raw_spec}`; "
            "attach a Task-layer session instead."
        )
    if inferred == "forersi-maintain" or raw_spec == "forersi-maintain":
        raise ToolError(
            f"Inner session `{resolved.name}` uses Layer-3 workflow `forersi-maintain`; "
            "attach a Task-layer session instead."
        )
    if inferred == workflow.workflow_name or raw_spec == workflow.workflow_name:
        if rec_file.is_file():
            with suppress(Exception):
                await stop_workflow_and_terminal(
                    resolved.name,
                    resolved.parent,
                    await find_terminal_session(resolved.name),
                    best_effort=True,
                    allow_relocated_record=True,
                )
        raise ToolError(
            f"Inner session `{resolved.name}` is recursive `rsi-default` and was stopped."
        )
    if raw_rec is not None:
        with suppress(Exception):
            saved_cls = WorkflowRunner.resolve_saved_workflow_class(resolved, raw_rec)
            if is_disallowed_inner_workflow_class(saved_cls):
                saved_name = str(getattr(saved_cls, "workflow_name", "") or inferred or raw_spec)
                raise ToolError(
                    f"Inner session `{resolved.name}` uses non-Task workflow `{saved_name}`; "
                    "attach a Task-layer session instead."
                )
    return resolved, (inferred or WorkflowConfig.LEGACY_SAVED_WORKFLOW_FALLBACK)
