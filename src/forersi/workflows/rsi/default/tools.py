# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role agents, schemas, and step-gated MCP tools for Workflow-layer `RsiDefaultWorkflow`."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.prompt_renderer import merge_prompts
from forersi.utils.text import contains_cjk
from forersi.workflow_runtimes.base_agent import BaseAgent, ExpectedToolCalls
from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult, MetricTarget
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationSubmission
from forersi.workflow_runtimes.hygiene import check_workflow_hygiene
from forersi.workflow_runtimes.lead_checker_workflow import (
    steer_lead_member_tool,
    submit_lead_checker_task,
)
from forersi.workflow_runtimes.loader import (
    copy_workflow_tree,
    discover_builtin_workflows,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.session_monitor import (
    filter_non_report_primary_paths,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.task import TaskSubmission
from forersi.workflow_runtimes.task_pool_workflow import (
    BaseCoordinatorAgent,
    resume_pool_workflow,
    stop_pool_workflow,
)
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflows.sidecar.watchdog.watchdog_loop import WATCHDOG_CAUSAL_RESET_FILENAME
from forersi.workflows.task.default.workflow import find_hot_switch_incompatible_overrides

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
    "RsiRejectionKind",
    "SupervisionAction",
    "SupervisionTurnDecision",
    "SupervisorAgent",
    "UpstreamHostGap",
    "WorkflowCheckDecision",
    "WorkflowCodeAndCraftAudit",
    "WorkflowDeploymentMode",
    "scaffold_overlay_workflow_directory",
]


class UpstreamHostGap(BaseModel):
    """Verified host read-only layer limitation recorded into `shared/upstream_graduation.md`."""

    model_config = ConfigDict(extra="forbid")

    host_file_line: RequiredText
    evidence_path: RequiredText
    summary: RequiredText


class EvidenceAndDynamicsReview(BaseModel):
    """Step-1 primary evidence inspection and single-mechanism evolution scope (zero static `settled==0` lock)."""

    model_config = ConfigDict(extra="forbid")

    inspected_files: list[str] = Field(default_factory=list)
    evaluation_complete_and_accurate: bool = True
    inaccurate_node_ids: list[str] = Field(default_factory=list)
    prior_workflow_effect: RequiredText
    dynamics_and_imbalance_diagnosis: RequiredText = "Healthy inner dynamics."
    discovered_issues: list[str] = Field(default_factory=list)
    upstream_host_gaps: list[UpstreamHostGap] = Field(default_factory=list)
    requires_workflow_change: bool
    is_structural_change: bool = False
    target_bottleneck_summary: str | None = None
    superseded_rules_or_shims_to_delete: list[str] = Field(default_factory=list)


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
    next_check_after_seconds: int = Field(default=1800, ge=10)
    wake_after_inner_events: int = Field(default=4, ge=1)
    active_inner_session: str | None = None
    observing_candidate_id: str | None = None
    candidate_id: str | None = None
    analysis_summary: str | None = None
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
    reason: RequiredText
    followup_notes: list[str] = Field(default_factory=list)
    confirmed_stop_condition: str | None = None


def scaffold_overlay_workflow_directory(
    target_dir: Path,
    *,
    builtin_name: str,
    builtin_target: str,
) -> None:
    """Create a minimal delta-only overlay skeleton subclassing `builtin_target`."""
    module_path, _, cls_name = builtin_target.partition(":")
    derived_name = f"Evolved{cls_name}"
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        target_dir / "README.md",
        f"# `{derived_name}`\n\nDelta-only workflow overlay derived from `{builtin_name}`.\n",
    )
    write_private_text(
        target_dir / "workflow.py",
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
        f'"""Delta-only workflow overlay derived from `{builtin_name}`."""\n\n'
        "from pathlib import Path\n"
        "from typing import ClassVar\n\n"
        f"from {module_path} import {cls_name}\n\n"
        f'__all__ = ["{derived_name}"]\n\n'
        "WORKFLOW_DIR = Path(__file__).resolve().parent\n\n\n"
        f"class {derived_name}({cls_name}):\n"
        f'    """Delta-only `{builtin_name}` overlay."""\n\n'
        f'    workflow_name = "{builtin_name}"\n'
        "    prompts_dirs: ClassVar[tuple[Path, ...]] = (\n"
        '        WORKFLOW_DIR / "prompts",\n'
        f"        *{cls_name}.prompts_dirs,\n"
        "    )\n",
    )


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
        async def submit_task(
            task_submission: TaskSubmission, *, workflow: RsiDefaultWorkflow
        ) -> dict[str, int]:
            """Submit or revise the outer Workflow-layer evolution task."""
            return await submit_lead_checker_task(
                task_submission,
                workflow=workflow,
                role_guidance="Allocate `Supervisor` and cross-family `Checker` quotas >= 1.",
            )

        async def steer_supervisor(
            note: RequiredText,
            interpreted_intent: str | None = None,
            expanded_checks: list[str] | None = None,
            *,
            workflow: RsiDefaultWorkflow,
        ) -> dict[str, str]:
            """Deliver an operator directive and expanded intent checks to `Supervisor`."""
            return await steer_lead_member_tool(
                note,
                interpreted_intent=interpreted_intent,
                expanded_checks=expanded_checks,
                workflow=workflow,
            )

        async def resume_workflow(*, workflow: RsiDefaultWorkflow) -> dict[str, int]:
            """Resume a paused `rsi-default` session."""
            rev = await resume_pool_workflow(workflow)
            await workflow.activate_from_coordinator()
            return {"resumed_revision_number": rev.revision_number}

        async def stop_workflow(
            reason: str, finish_task: bool = False, *, workflow: RsiDefaultWorkflow
        ) -> dict[str, object]:
            """Pause or conclude `rsi-default`."""
            return stop_pool_workflow(workflow, reason, finish_task=finish_task)

        super().__init__(
            agent_name,
            workgroup,
            agent_config,
            workflow=workflow,
            coordinator_tools=(submit_task, steer_supervisor, resume_workflow, stop_workflow),
        )


class SupervisorAgent(BaseAgent):
    """Workflow-layer `Supervisor` diagnosing inner runs and staging live `.workflow-switch` overlays."""

    role_name = "Supervisor"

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

        tools = [
            register_agent_tool(self.submit_evidence_and_dynamics_review),
            register_agent_tool(self.create_workflow_candidate),
            register_agent_tool(self.switch_inner_workflow),
            register_agent_tool(self.replace_inner_watchdog),
            register_agent_tool(self.submit_supervision_turn),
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
        """Expose the active candidate workflow ID for `agent_states.json` and per-node usage."""
        return (self.active_candidate_id,) if self.active_candidate_id else ()

    async def submit_evidence_and_dynamics_review(
        self,
        prior_workflow_effect: str,
        requires_workflow_change: bool,
        inspected_files: list[str] | None = None,
        evaluation_complete_and_accurate: bool = True,
        inaccurate_node_ids: list[str] | None = None,
        dynamics_and_imbalance_diagnosis: str = "Healthy inner dynamics.",
        discovered_issues: list[str] | None = None,
        upstream_host_gaps: list[UpstreamHostGap] | None = None,
        is_structural_change: bool = False,
        target_bottleneck_summary: str | None = None,
        superseded_rules_or_shims_to_delete: list[str] | None = None,
    ) -> dict[str, object]:
        """Submit Step-1 primary inner-evidence diagnosis (allows immediate rescue even when `settled == 0`)."""
        self.require_tool_submission("submit_evidence_and_dynamics_review")
        try:
            review = EvidenceAndDynamicsReview(
                inspected_files=inspected_files or [],
                evaluation_complete_and_accurate=evaluation_complete_and_accurate,
                inaccurate_node_ids=inaccurate_node_ids or [],
                prior_workflow_effect=prior_workflow_effect,
                dynamics_and_imbalance_diagnosis=dynamics_and_imbalance_diagnosis,
                discovered_issues=discovered_issues or [],
                upstream_host_gaps=upstream_host_gaps or [],
                requires_workflow_change=requires_workflow_change,
                is_structural_change=is_structural_change,
                target_bottleneck_summary=target_bottleneck_summary,
                superseded_rules_or_shims_to_delete=superseded_rules_or_shims_to_delete or [],
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        verified: list[str] = []
        for raw in review.inspected_files:
            p = Path(raw.strip()).expanduser()
            if not p.exists():
                raise ToolError(f"`inspected_files` path `{raw}` does not exist on disk.")
            verified.append(str(p.resolve()))
        if verified and not filter_non_report_primary_paths(verified):
            raise ToolError(
                "`inspected_files` cannot contain only derived summary Markdown; inspect `lineage.sqlite3`, transcripts, or `artifacts/`."
            )
        if review.requires_workflow_change and not (
            review.target_bottleneck_summary and review.target_bottleneck_summary.strip()
        ):
            raise ToolError(
                "Provide `target_bottleneck_summary` when `requires_workflow_change=True`."
            )
        if review.upstream_host_gaps:
            self.workflow.record_upstream_host_gaps(
                [g.model_dump(mode="json") for g in review.upstream_host_gaps]
            )
        self.current_review = review.model_copy(update={"inspected_files": verified})
        return {"recorded": True, "requires_workflow_change": review.requires_workflow_change}

    async def create_workflow_candidate(
        self,
        name: str,
        description: str,
        source_workflow: str | None = None,
        parent_exploration_ids: list[str] | None = None,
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
        builtins = discover_builtin_workflows()
        parent_ids = (
            []
            if is_empty
            else [p.strip() for p in (parent_exploration_ids or [BASELINE_ID]) if p.strip()]
        )

        try:
            sub = ExplorationSubmission(
                name=name.strip(),
                description=description.strip(),
                parent_exploration_ids=parent_ids,
                target_metrics=target_metrics or [],
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        model_name = self.agent_runtime.agent_config.model
        is_seeded_base = is_empty and clean_source is not None
        if is_seeded_base:
            is_zh = contains_cjk(rev.task_submission.goal)
            item = ExplorationItem(
                **sub.model_dump(),
                status="mature",
                experiment_result="succeeded",
                experiment_summary=(
                    f"基线工作流快照（{clean_source}）。"
                    if is_zh
                    else f"Baseline workflow snapshot ({clean_source})."
                ),
                analysis_summary=(
                    "已登记初始工作流基线 #0。"
                    if is_zh
                    else "Registered starting workflow baseline #0."
                ),
                measurements=list(measurements or ()),
                workgroup_name=self.workgroup.workgroup_name,
                explorer_name=self.agent_name,
                explorer_model=model_name,
                checker_name=self.agent_name,
                checker_model=model_name,
                workflow_source=clean_source,
            )
        else:
            item = ExplorationItem(
                **sub.model_dump(),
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

        if is_empty and clean_source is not None:
            if clean_source in builtins:
                decl = builtins[clean_source]
                scaffold_overlay_workflow_directory(
                    ws_dir,
                    builtin_name=clean_source,
                    builtin_target=decl.target,
                )
            else:
                src_path = Path(clean_source).expanduser().resolve()
                if not src_path.is_dir():
                    raise ToolError(f"`source_workflow` directory not found: {src_path}")
                copy_workflow_tree(src_path, ws_dir)
        elif parent_ids:
            parent_item = self.workflow.exploration_pool.get(parent_ids[0])
            if parent_item.code_workspace_path and Path(parent_item.code_workspace_path).is_dir():
                copy_workflow_tree(Path(parent_item.code_workspace_path).resolve(), ws_dir)
            else:
                ws_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        else:
            ws_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        if target_inner_session and target_inner_session.strip():
            self.workflow.register_managed_inner_session(
                target_inner_session.strip(), make_active=True
            )
            self.workflow.record_candidate_inner_session(
                cid, target_inner_session.strip(), register_managed=True
            )
        if cid == BASELINE_ID:
            self.workflow.checkpoint.cold_start_baseline = not is_seeded_base
        self.active_candidate_id = cid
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
    ) -> dict[str, object]:
        """Verify candidate workflow hygiene/loadability and write `<inner>/runtime/.workflow-switch`."""
        cid = candidate_id.strip().lstrip("#")
        item = self.workflow.exploration_pool.get(cid)
        if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
            raise ToolError(f"Candidate `#{cid}` has no workflow directory on disk.")
        cand_dir = Path(item.code_workspace_path).resolve()
        hygiene = check_workflow_hygiene(cand_dir, knowledge_source="builtin")
        if hygiene.violations:
            raise ToolError(
                f"Candidate `#{cid}` failed mechanical hygiene: {list(hygiene.violations)}"
            )
        loaded_cls = load_workflow_class_from_directory(cand_dir)
        if incompatible := find_hot_switch_incompatible_overrides(loaded_cls):
            raise ToolError(
                f"Candidate `#{cid}` overrides {incompatible} incompatible with live `.workflow-switch`."
            )

        inner_ref = (
            target_inner_session or self.workflow.checkpoint.active_inner_session or ""
        ).strip()
        if not inner_ref:
            raise ToolError("Specify `target_inner_session` or bind `active_inner_session` first.")
        _, _, inner_dir = resolve_monitored_session_target(
            self.workflow.session_directory.parent.resolve(), inner_ref
        )
        switch_file = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / ".workflow-switch"
        switch_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(switch_file, str(cand_dir) + "\n")
        self.workflow.register_managed_inner_session(inner_ref, make_active=True)
        self.workflow.record_candidate_inner_session(cid, inner_ref, register_managed=True)
        self.workflow.checkpoint.observing_candidate_id = cid
        self.workflow.save_checkpoint()
        return {"switched_inner_session": inner_dir.name, "candidate_dir": str(cand_dir)}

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
        candidate_id: str | None = None,
        deployment_mode: WorkflowDeploymentMode | None = None,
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
        next_check_after_seconds: int = 1800,
        wake_after_inner_events: int = 4,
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
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        if decision.active_inner_session:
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
                hygiene = check_workflow_hygiene(cand_dir, knowledge_source="builtin")
                if hygiene.violations:
                    raise ToolError(
                        f"Candidate `#{cid}` failed mechanical hygiene: {list(hygiene.violations)}"
                    )
                load_workflow_class_from_directory(cand_dir)
                if (
                    decision.deployment_mode == "hot_switch"
                    and self.workflow.checkpoint.active_inner_session
                ):
                    _, _, inner_dir = resolve_monitored_session_target(
                        self.workflow.session_directory.parent.resolve(),
                        self.workflow.checkpoint.active_inner_session,
                    )
                    if inner_dir.is_dir():
                        sw = inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / ".workflow-switch"
                        sw.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                        write_private_text(sw, str(cand_dir) + "\n")
            decision = decision.model_copy(update={"candidate_id": cid})

        self.pending_turn_decision = decision
        return {"recorded": True, "action": decision.action}


class CheckerAgent(BaseAgent):
    """Fresh-context 2-pass blind `Checker` verifying evolved workflow packages and inner evidence."""

    role_name = "Checker"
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
        self.pending_pass1: WorkflowCodeAndCraftAudit | None = None
        self.pending_pass2: WorkflowCheckDecision | None = None
        self.audit_candidate_dir: Path | None = None

        tools = [
            register_agent_tool(self.submit_workflow_code_and_craft_audit),
            register_agent_tool(self.submit_workflow_check),
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt(
                    "checker/system.j2",
                    {"role_name": self.role_name},
                ),
            ]
        )

    async def submit_workflow_code_and_craft_audit(
        self,
        inspected_candidate_files: list[str],
        verification_commands_run: list[str],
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
            if not Path(raw.strip()).expanduser().exists():
                raise ToolError(f"`inspected_candidate_files` entry `{raw}` does not exist.")
        if (
            self.audit_candidate_dir is not None
            and self.audit_candidate_dir.is_dir()
            and not audit.code_and_prompt_defects
        ):
            report = check_workflow_hygiene(self.audit_candidate_dir, knowledge_source="builtin")
            if report.violations:
                raise ToolError(f"Mechanical hygiene violations: {list(report.violations)}")
        self.pending_pass1 = audit
        return {"recorded": True}

    async def submit_workflow_check(
        self,
        approved: bool,
        reason: str,
        inspected_inner_records: list[str] | None = None,
        evaluation_workload_parity_verified: bool = True,
        substantive_velocity_and_synthesis_verified: bool = True,
        evidence_and_dynamics_defects: list[str] | None = None,
        rejection_kind: RsiRejectionKind | None = None,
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
                reason=reason,
                followup_notes=followup_notes or [],
                confirmed_stop_condition=confirmed_stop_condition,
            )
        except ValidationError as error:
            raise ToolError(str(error)) from error

        for raw in decision.inspected_inner_records:
            if not Path(raw.strip()).expanduser().exists():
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
