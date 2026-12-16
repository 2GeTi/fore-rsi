# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Transactional MCP tools and turn submission schema for `SupervisorAgent`."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.utils.text import contains_cjk
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.experiment_report import (
    ExperimentMetricResult,
    ExperimentReport,
    MetricTarget,
)
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_BASE_DIR_NAME,
    validate_knowledge_tree,
)
from forersi.workflow_runtimes.knowledge_trees import copy_knowledge_tree
from forersi.workflow_runtimes.loader import (
    copy_workflow_tree,
    discover_builtin_workflows,
    load_workflow_class,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflows.maintain.craft_audit import audit_fore_rsi_craft

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow
    from .agent import SupervisorAgent

__all__ = [
    "DeepIssueExcavation",
    "PrimaryEvidenceCheck",
    "ResearchDynamicsDiagnosis",
    "SupervisionAction",
    "SupervisionTurnDecision",
    "WorkflowArchitectureAndCraftAudit",
    "WorkflowChangeExecution",
    "WorkflowDeploymentMode",
    "WorkflowDesignPlan",
    "commit_supervision_turn",
    "create_workflow_candidate",
    "require_candidate_item",
    "resolve_parent_workspace_path",
    "scaffold_overlay_workflow_directory",
    "validate_deep_issue_excavation",
    "validate_primary_evidence_check",
    "validate_research_dynamics_diagnosis",
    "validate_workflow_architecture_and_craft_audit",
    "validate_workflow_change_execution",
    "validate_workflow_design_plan",
    "verify_workflow_directory",
]

type SupervisionAction = Literal[
    "observe",
    "retire_candidate",
    "promote_candidate",
    "finish",
]

type WorkflowDeploymentMode = Literal[
    "hot_switch",
    "resume_reload",
    "clean_relaunch",
    "ready_for_promotion",
    "retire_falsified",
]


class PrimaryEvidenceCheck(BaseModel):
    """Step-1 primary evidence check verifying raw inner transcripts, evaluation completeness, and prior candidate effect."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    tool_name: ClassVar[str] = "submit_primary_evidence_check"

    inspected_files: list[str] = Field(
        default_factory=list,
        description="Absolute paths of raw inner transcripts, evaluation logs, deliverables, or source files read firsthand in Step 1.",
    )
    evaluation_complete_and_accurate: bool = Field(
        description=(
            "True only when `#0` and candidate runs verify the complete target workload or "
            "deliverable criteria accurately without premature cutoffs, missing samples, or disallowed shortcuts."
        )
    )
    inaccurate_node_ids: list[str] = Field(
        default_factory=list,
        description="Inner node `#ID`s whose recorded results or checks were incomplete, truncated, or incomparable against `#0`.",
    )
    primary_objective_making_substantive_gains: bool = Field(
        validation_alias=AliasChoices(
            "primary_objective_making_substantive_gains",
            "primary_metric_making_substantive_gains",
        ),
        description=(
            "True only when recent settled inner nodes are delivering meaningful forward gains toward "
            "the task's true performance, generalization, or design/UX ceiling rather than stalling in shallow tweaks."
        ),
    )
    prior_workflow_effect: RequiredText = Field(
        description="Concrete factual assessment of how the currently running workflow affected inner agent behavior and outcome gains."
    )
    discovered_issues: list[str] = Field(
        default_factory=list,
        description=(
            "Every concrete flaw, code smell, evaluation quirk, unmerged win, slow turnaround step, "
            "quota mismatch, overstated knowledge entry, or rough deliverable detail spotted in Step 1 "
            "(any non-empty entry triggers comprehensive deep-issue excavation)."
        ),
    )

    @property
    def primary_metric_making_substantive_gains(self) -> bool:
        """Expose alias accessor for callers checking primary objective progress."""
        return self.primary_objective_making_substantive_gains


class ResearchDynamicsDiagnosis(BaseModel):
    """Step-2 structured diagnosis across exploration depth, synthesis, feedback speed, and resources."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_research_dynamics_diagnosis"

    exploration_depth_assessment: RequiredText = Field(
        description=(
            "Whether inner Explorers decompose high-ceiling multi-step designs into verified "
            "`mature` stepping stones (`adopted_conditions=[]`) or hide in safe local tweaks."
        )
    )
    synthesis_assessment: RequiredText = Field(
        description=(
            "Whether complementary `mature` wins across sub-problems, design surfaces, or fast "
            "screens are merged promptly into one verified trunk."
        )
    )
    feedback_speed_assessment: RequiredText = Field(
        description=(
            "Whether fast offline checks, warm reusable setups, and progressive screens eliminate "
            "cold-start waits and wasted queue time."
        )
    )
    resource_and_deliverable_assessment: RequiredText = Field(
        description=(
            "Whether role quotas, compute/execution slots, SSD headroom, continuous conversations, "
            "and human-facing deliverables/reports/charts are healthy and free of clutter."
        )
    )
    discovered_issues: list[str] = Field(
        default_factory=list,
        description=(
            "Any workflow, coordination, turnaround, quota, code-craft, or deliverable issue "
            "uncovered across the four dimensions (triggers deep-issue excavation whenever non-empty)."
        ),
    )
    requires_workflow_change: bool = Field(
        description=(
            "True whenever evaluation results are inaccurate, the primary objective is plateauing on "
            "the active workflow version, synthesis is blocked, or a workflow/session improvement is needed."
        )
    )
    target_bottleneck_summary: str | None = Field(
        default=None,
        description="Exact root-cause mechanism to fix when `requires_workflow_change=True`.",
    )


class DeepIssueExcavation(BaseModel):
    """Dedicated deep-sweep step triggered whenever ANY issue, anomaly, stagnation, or correction is discovered."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_deep_issue_excavation"

    additional_inspected_files: list[str] = Field(
        default_factory=list,
        description=(
            "Absolute paths of untouched collaborating role prompts/hooks, earlier inner node records, "
            "or `shared/` / `knowledge_base/` files newly audited during this deep sweep."
        ),
    )
    earlier_missed_issues: list[str] = Field(
        default_factory=list,
        description=(
            "Concrete earlier-turn or sibling defects uncovered across collaborating roles, "
            "evaluation harnesses, `knowledge_base/`, or symmetric lifecycle paths."
        ),
    )
    deeper_root_cause: RequiredText = Field(
        description=(
            "Underlying structural workflow, code, or incentive root cause explaining why the "
            "discovered issue and all earlier missed sibling issues occurred."
        ),
    )
    unified_fix_surfaces: list[str] = Field(
        default_factory=list,
        description=(
            "Complete list of workflow Python hooks, collaborating `.j2` role prompts, and symmetric "
            "paths to fix together in one clean cut."
        ),
    )
    requires_workflow_change: bool = Field(
        description=(
            "True whenever workflow authoring/deployment is required (must stay True when Step 2 "
            "set `requires_workflow_change=True`, and escalates False -> True whenever deep excavation "
            "uncovers an upstream workflow defect)."
        ),
    )


class WorkflowDesignPlan(BaseModel):
    """Principle-guided blank-slate design step executed after comprehensive discovery and before editing workflow files."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_workflow_design_plan"

    root_causes_addressed: list[str] = Field(
        default_factory=list,
        description="All initial findings and excavated earlier/sibling root causes resolved together by this design.",
    )
    historical_designs_and_pitfalls_checked: RequiredText = Field(
        description=(
            "Historical rationale (`git log -S/-L`, child workflow template/hook inheritance, hot-switch "
            "contracts) protected by existing code plus previously falsified pitfalls (`retired` workflow "
            "candidates, `runtime/workflow_archive/`, `--reference` postmortems, `meta-knowledge/`) avoided."
        ),
    )
    three_way_ownership_plan: RequiredText = Field(
        description=(
            "Exact blank-slate partition across single-owner workflow Python sub-modules/hooks (splitting "
            "multi-responsibility god-files and lifting shared parsers/state-machine helpers into one owner), "
            "concise principle-level `.j2` role prompts, and autonomous self-repair / `knowledge_base/`."
        ),
    )
    optimization_task_agnostic_check: RequiredText = Field(
        description=(
            "Verification that general workflow mechanics and prompts hold naturally across disparate "
            "optimization tasks (such as inference, design, and Kaggle) and scale cleanly over the next 6 months."
        ),
    )
    superseded_rules_or_shims_to_delete: list[str] = Field(
        default_factory=list,
        description="Stacked prompt exceptions, redundant helpers, or legacy shims verified safe to subtract in the same cut.",
    )
    forward_simulation_and_verification_plan: RequiredText = Field(
        description=(
            "Adversarial multi-hour multi-agent incentive check plus exact local Bash verification "
            "commands and inner-session deployment boundary."
        ),
    )


class WorkflowChangeExecution(BaseModel):
    """Repair, local verification, and deployment record for a candidate workflow directory."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_workflow_change_execution"

    candidate_id: RequiredText = Field(
        description="Candidate workflow `#ID` created or refined during execution (or settled candidate `#ID`)."
    )
    changed_files: list[str] = Field(
        default_factory=list,
        description="Workflow `.py`, `.j2`, or `knowledge_base/` files modified or verified.",
    )
    verification_commands: list[str] = Field(
        default_factory=list,
        description="Local Bash verification commands executed to confirm clean imports and template rendering.",
    )
    deployment_mode: WorkflowDeploymentMode = Field(
        description="How the candidate was applied: 'hot_switch', 'resume_reload', 'clean_relaunch', 'ready_for_promotion', or 'retire_falsified'."
    )
    expected_behavior_shift: RequiredText = Field(
        description="Observable change in inner agent behavior and target outcome advance rate expected on the next wakeup."
    )


class WorkflowArchitectureAndCraftAudit(BaseModel):
    """Post-edit AST-backed module-decomposition, top-down ordering, and code/prompt craft audit."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_workflow_architecture_and_craft_audit"

    inspected_candidate_modules: list[str] = Field(
        default_factory=list,
        description="Complete candidate `.py`, `.j2`, or `knowledge_base/` files read end to end after editing.",
    )
    single_owner_decomposition_check: RequiredText = Field(
        description=(
            "Verification that workflow Python code is partitioned along single state/decision ownership "
            "under `agents/<role>/` and `subflows/` without multi-responsibility god-files, mechanical "
            "single-caller helper fragmentation, 1-line forwarding shells, parallel mutable `dict`s, "
            "reverse host callbacks, or copy-pasted parsers/cycle-runners."
        )
    )
    top_down_order_and_prompt_craft_check: RequiredText = Field(
        description=(
            "Verification that primary classes/entry points sit on screen 1 ahead of helpers, all names "
            "are complete and unabbreviated (zero `_foo`), multi-stage flows carry code-aligned ASCII "
            "diagrams, and `.j2` prompts stay concise, optimization-task-agnostic, and free of buzzwords."
        )
    )
    advisory_resolutions: list[str] = Field(
        default_factory=list,
        description=(
            "Concrete in-place refactorings or single-owner justifications for each AST structural "
            "advisory reported by `craft_audit` (`[]` only when zero advisories were flagged)."
        ),
    )
    unresolved_defects: list[str] = Field(
        default_factory=list,
        description="Remaining architecture or craft defects (`[]` only after fixing every flaw in place).",
    )


class SupervisionTurnDecision(BaseModel):
    """Commit this turn's supervision decision and optional Markdown review report.

    - `'observe'`: sleep at zero LLM cost on `SessionMonitor` (`next_check_after_seconds >= 10`).
    - `'retire_candidate'`: retire `candidate_id` (`status='retired'`) and archive/reclaim its workspace.
    - `'promote_candidate'`: submit `candidate_id` for independent `Checker` audit to promote to `'mature'`.
    - `'finish'`: request independent `Checker` audit to conclude the RSI session once at least one
      authored or refined workflow directory has been promoted to `'mature'`.
    """

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_supervision_turn"

    action: SupervisionAction = Field(
        description="Turn outcome: 'observe', 'retire_candidate', 'promote_candidate', or 'finish'."
    )
    report_path: str | None = Field(
        default=None,
        description="Absolute path of the supervision Markdown review written for this turn, if any.",
    )
    next_check_after_seconds: int = Field(
        default=1800,
        description="Maximum zero-token fallback sleep interval in seconds (`>= 60`) when `action='observe'`.",
    )
    wake_after_inner_events: int = Field(
        default=4,
        description="Number of inner stage/node settlements (`>= 1`) triggering routine wakeup (baseline, Watchdog reports, and faults wake immediately).",
    )
    active_inner_session: str | None = Field(
        default=None,
        description="Inner session name or directory monitored by `SessionMonitor`.",
    )
    observing_candidate_id: str | None = Field(
        default=None,
        description="Candidate workflow `#ID` currently deployed onto `active_inner_session`.",
    )
    candidate_id: str | None = Field(
        default=None,
        description="Target candidate workflow `#ID` for `retire_candidate` or `promote_candidate`.",
    )
    analysis_summary: str | None = Field(
        default=None,
        description="Causal mechanism and empirical summary for `retire_candidate`, `promote_candidate`, or `finish`.",
    )
    experiment_summary: str | None = Field(
        default=None,
        description="Short single-line empirical outcome label recorded on the candidate node.",
    )
    measurements: list[ExperimentMetricResult] = Field(
        default_factory=list,
        description="Quantitative inner-run metrics recorded when settling `candidate_id`.",
    )
    confirmed_stop_condition: str | None = Field(
        default=None,
        description="Exact string from `constraints.stop_conditions` when `action='finish'` satisfies one.",
    )
    continue_immediately: bool = Field(
        default=False,
        description=(
            "When `True` on `action='promote_candidate'` or `action='retire_candidate'`, wake "
            "`Supervisor` immediately after settlement (`0s` delay) to branch and deploy the next "
            "stage from a `'mature'` parent."
        ),
    )


async def create_workflow_candidate(
    name: RequiredText,
    description: RequiredText,
    source_workflow: str | None = None,
    parent_exploration_ids: list[str] | None = None,
    target_inner_session: str | None = None,
    target_metrics: list[MetricTarget] | None = None,
    measurements: list[ExperimentMetricResult] | None = None,
    *,
    supervisor: SupervisorAgent,
) -> dict[str, object]:
    """Allocate `#0` or a branched candidate workflow directory `workspaces/<id>-<slug>/`.

    - Existing starting workflow (`ExplorationPool` empty + `source_workflow` set to any built-in
      workflow name or an existing workflow directory path): snapshots that workflow into
      `workspaces/0-<slug>/` as `#0` (`status='mature'`).
    - Cold-start from scratch (`ExplorationPool` empty + `source_workflow` omitted): allocates an
      empty `workspaces/0-<slug>/` directory (`#0`, `status='exploring'`) for direct authoring.
    - Iterative evolution (`ExplorationPool` non-empty): copies the primary parent workflow
      directory (`parent_exploration_ids`, default `['0']`) into `workspaces/<id>-<slug>/`
      (`status='exploring'`) for direct editing.
    """
    workflow = supervisor.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("Cannot create a workflow candidate before a task revision is active.")

    clean_source = source_workflow.strip() if source_workflow and source_workflow.strip() else None
    raw_parents = [
        parent_id.strip()
        for parent_id in (parent_exploration_ids or ())
        if parent_id and parent_id.strip()
    ]
    is_pool_empty = workflow.exploration_pool.is_empty()

    source_directory: Path | None = None
    builtin_declaration = (
        discover_builtin_workflows().get(clean_source)
        if clean_source is not None and not Path(clean_source).exists()
        else None
    )
    builtin_workflow_class: type[BaseWorkflow] | None = None
    if is_pool_empty:
        if raw_parents:
            raise ToolError(
                "ExplorationPool is empty: omit `parent_exploration_ids` and either pass "
                "`source_workflow` to snapshot an existing starting workflow as `#0` or leave "
                "`source_workflow` unset to create `#0` from scratch."
            )
        parent_ids: list[str] = []
        if clean_source is not None:
            if builtin_declaration is not None:
                builtin_workflow_class = load_workflow_class(clean_source)
                source_directory = Path(inspect.getfile(builtin_workflow_class)).resolve().parent
            else:
                candidate_source = Path(clean_source).expanduser()
                if not candidate_source.is_absolute():
                    in_session = (workflow.session_directory / candidate_source).resolve()
                    candidate_source = (
                        in_session if in_session.exists() else candidate_source.resolve()
                    )
                else:
                    candidate_source = candidate_source.resolve()
                if not candidate_source.is_dir():
                    raise ToolError(
                        f"Baseline workflow directory does not exist: {candidate_source} "
                        "(pass an existing directory path, a built-in workflow name such as "
                        "'task-default', 'task-inference', 'rsi-default', 'forersi-maintain', "
                        "or 'sidecar-*', or omit `source_workflow` for cold-start creation)."
                    )
                source_directory = candidate_source
            try:
                if builtin_workflow_class is None:
                    verify_workflow_directory(source_directory)
            except Exception as error:
                raise ToolError(
                    f"Baseline workflow at {source_directory} could not be loaded: {error}"
                ) from error
    else:
        if clean_source is not None:
            baseline_item = workflow.exploration_pool.get(BASELINE_ID)
            raise ToolError(
                f"Baseline #0 is already registered at {baseline_item.code_workspace_path}; "
                "omit `source_workflow` and branch `#1..#N` via `parent_exploration_ids`."
            )
        parent_ids = list(dict.fromkeys(raw_parents or [BASELINE_ID]))
        for parent_id in parent_ids:
            parent_item = require_candidate_item(workflow, parent_id)
            if parent_item.status != "mature":
                raise ToolError(
                    f"Parent workflow #{parent_id} has status {parent_item.status!r} (only 'mature' "
                    f"workflows may be branched). Refine #{parent_id} in place inside "
                    f"`{parent_item.code_workspace_path}`, promote a verified #{parent_id} to 'mature' "
                    "first via `submit_supervision_turn(action='promote_candidate', "
                    f"candidate_id={parent_id!r}, continue_immediately=True)`, or retire a falsified "
                    "draft and branch from a 'mature' ancestor."
                )

    try:
        submission = ExplorationSubmission(
            name=name.strip(),
            description=description.strip(),
            parent_exploration_ids=parent_ids,
            target_metrics=list(target_metrics or ()),
        )
    except ValidationError as error:
        raise ToolError(f"Invalid candidate metadata: {error}") from error

    supervisor_config = supervisor.agent_runtime.agent_config
    is_seeded_baseline = is_pool_empty and source_directory is not None and clean_source is not None
    if is_seeded_baseline:
        assert clean_source is not None
        valid_conditions = list(
            dict.fromkeys(
                measurement.condition
                for measurement in (measurements or ())
                if measurement.status == "valid"
            )
        )
        is_chinese = contains_cjk(
            revision.task_submission.goal if revision is not None else submission.name
        )
        candidate_item = ExplorationItem(
            **submission.model_dump(),
            status="mature",
            experiment_result="succeeded",
            experiment_summary=(
                f"基线工作流快照（{clean_source}）。"
                if is_chinese
                else f"Baseline workflow snapshot ({clean_source})."
            ),
            analysis_summary=(
                "已登记初始工作流基线 #0。"
                if is_chinese
                else "Registered starting workflow baseline #0."
            ),
            measurements=list(measurements or ()),
            adopted_conditions=valid_conditions,
            workgroup_name=supervisor.workgroup.workgroup_name,
            explorer_name=supervisor.agent_name,
            explorer_model=supervisor_config.model,
            checker_name=supervisor.agent_name,
            checker_model=supervisor_config.model,
            workflow_source=clean_source,
        )
        record_entry = (
            f"# Baseline #0 — {submission.name}\n\n"
            f"- Source spec: `{clean_source}`\n\n{submission.description}\n"
        )
    else:
        candidate_item = ExplorationItem(
            **submission.model_dump(),
            status="exploring",
            workgroup_name=supervisor.workgroup.workgroup_name,
            explorer_name=supervisor.agent_name,
            explorer_model=supervisor_config.model,
            workflow_source=workflow.active_workflow_source(),
        )
        record_entry = (
            f"# Candidate #{len(workflow.exploration_pool.list())} — {submission.name}\n\n"
            f"{submission.description}\n"
        )

    workflow.workspaces_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    assigned_id = workflow.exploration_pool.add(
        candidate_item,
        task_revision_number=revision.revision_number,
        record_entry=record_entry,
        workspace_root=workflow.workspaces_directory,
    )
    assert candidate_item.code_workspace_path is not None
    canonical_workspace = Path(candidate_item.code_workspace_path).resolve()
    if source_directory is not None:
        if (
            builtin_declaration is not None
            and clean_source is not None
            and builtin_workflow_class is not None
        ):
            scaffold_overlay_workflow_directory(
                canonical_workspace,
                builtin_name=clean_source,
                builtin_target=builtin_declaration.target,
                builtin_workflow_class=builtin_workflow_class,
                source_directory=source_directory,
            )
        else:
            copy_workflow_tree(source_directory, canonical_workspace)
    else:
        parent_workspace = resolve_parent_workspace_path(workflow, candidate_item)
        if parent_workspace is not None and parent_workspace.is_dir():
            copy_workflow_tree(parent_workspace, canonical_workspace)
        else:
            canonical_workspace.mkdir(mode=0o700, parents=True, exist_ok=True)

    if target_inner_session and target_inner_session.strip():
        clean_target = target_inner_session.strip()
        workflow.bind_active_inner_session(clean_target)
        workflow.record_candidate_inner_session(
            assigned_id,
            clean_target,
            register_managed=True,
        )
    if assigned_id == BASELINE_ID:
        workflow.checkpoint.cold_start_baseline = not is_seeded_baseline
    if not is_seeded_baseline:
        supervisor.active_candidate_id = assigned_id

    workflow.shared_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    record_path = (
        workflow.exploration_pool.item_directory(assigned_id, candidate_item.name)
        / candidate_item.exploration_record_path
    )
    workflow.save_checkpoint()
    return {
        "candidate_id": assigned_id,
        "status": candidate_item.status,
        "workspace_path": str(canonical_workspace),
        "record_path": str(record_path),
    }


def validate_primary_evidence_check(
    supervisor: SupervisorAgent,
    check: PrimaryEvidenceCheck,
    *,
    has_inner_records: bool,
) -> PrimaryEvidenceCheck:
    """Ensure Step 1 actually read existing primary files before moving to bottleneck diagnosis."""
    cleaned_paths: list[str] = []
    for raw_path in check.inspected_files:
        candidate_path = raw_path.strip()
        if not candidate_path:
            continue
        resolved = Path(candidate_path).expanduser()
        if not resolved.is_absolute():
            resolved = (supervisor.workflow.session_directory / resolved).resolve()
        if not resolved.exists():
            raise ToolError(
                f"Inspected path `{candidate_path}` does not exist on disk; read real inner "
                "transcripts, artifacts, or database files and pass their actual paths."
            )
        cleaned_paths.append(str(resolved))
    if has_inner_records and not cleaned_paths:
        raise ToolError(
            "Active inner session records exist on disk, but `inspected_files` is empty. "
            "Read primary inner transcripts and evaluation logs firsthand before submitting Step 1."
        )
    if cleaned_paths and not filter_non_report_primary_paths(cleaned_paths):
        raise ToolError(
            "`inspected_files` lists only derived summary reports (`report.md`, `frontier_brief.md`, "
            "`record.md`, `experiment_report.md`, or `watchdog/` digests). Read raw `runtime/harnesses/` "
            "transcripts, `lineage.sqlite3`, raw `artifacts/` outputs, `shared/` scripts, or candidate checkouts directly."
        )
    if not check.evaluation_complete_and_accurate and not check.inaccurate_node_ids:
        raise ToolError(
            "Specify which inner node `#ID`s had incomplete or inaccurate results in "
            "`inaccurate_node_ids` (use `['0']` when `#0` itself is affected)."
        )
    cleaned_issues = [issue.strip() for issue in check.discovered_issues if issue and issue.strip()]
    return check.model_copy(
        update={
            "inspected_files": cleaned_paths,
            "discovered_issues": cleaned_issues,
        }
    )


def validate_research_dynamics_diagnosis(
    supervisor: SupervisorAgent,
    diagnosis: ResearchDynamicsDiagnosis,
    *,
    evidence: PrimaryEvidenceCheck,
    stagnating_on_current_workflow: bool,
    pre_deadline_woken: bool,
) -> ResearchDynamicsDiagnosis:
    """Enforce Step-2 action gate so inner stagnation or inaccurate evaluations never slip into passive sleep."""
    _ = supervisor
    if not evidence.evaluation_complete_and_accurate and not diagnosis.requires_workflow_change:
        raise ToolError(
            "Step 1 reported incomplete or inaccurate inner evaluation results; set "
            "`requires_workflow_change=True` and specify `target_bottleneck_summary` to fix the "
            "evaluation flow instead of sleeping."
        )
    if (
        stagnating_on_current_workflow
        and not evidence.primary_objective_making_substantive_gains
        and not pre_deadline_woken
        and not diagnosis.requires_workflow_change
    ):
        raise ToolError(
            "The inner primary objective is stagnating across recent settled nodes on the active "
            "workflow version (slot utilization alone is hygiene, not progress). Set "
            "`requires_workflow_change=True` and specify `target_bottleneck_summary` to upgrade "
            "the inner workflow's research dynamics."
        )
    if diagnosis.requires_workflow_change and not (
        diagnosis.target_bottleneck_summary and diagnosis.target_bottleneck_summary.strip()
    ):
        raise ToolError(
            "Provide a concrete `target_bottleneck_summary` whenever `requires_workflow_change=True`."
        )
    cleaned_issues = [
        issue.strip() for issue in diagnosis.discovered_issues if issue and issue.strip()
    ]
    return diagnosis.model_copy(update={"discovered_issues": cleaned_issues})


def validate_deep_issue_excavation(
    supervisor: SupervisorAgent,
    excavation: DeepIssueExcavation,
    *,
    diagnosis: ResearchDynamicsDiagnosis,
    has_inner_records: bool,
) -> DeepIssueExcavation:
    """Verify the deep-sweep step read real sibling/historical files and kept fix scope complete."""
    cleaned_paths: list[str] = []
    for raw_path in excavation.additional_inspected_files:
        candidate_path = raw_path.strip()
        if not candidate_path:
            continue
        resolved = Path(candidate_path).expanduser()
        if not resolved.is_absolute():
            resolved = (supervisor.workflow.session_directory / resolved).resolve()
        if not resolved.exists():
            raise ToolError(
                f"Inspected path `{candidate_path}` does not exist on disk; read real sibling "
                "workflow files, earlier inner transcripts, or node records and pass their actual paths."
            )
        cleaned_paths.append(str(resolved))
    has_candidate_directories = any(
        bool(item.code_workspace_path and Path(item.code_workspace_path).exists())
        for item in supervisor.workflow.exploration_pool.list()
    )
    if (has_inner_records or has_candidate_directories) and not cleaned_paths:
        raise ToolError(
            "`additional_inspected_files` is empty: inspect untouched collaborating role "
            "prompts/hooks or earlier inner node records on disk to uncover missed issues before proceeding."
        )
    if cleaned_paths and not filter_non_report_primary_paths(cleaned_paths):
        raise ToolError(
            "`additional_inspected_files` lists only derived summary reports; inspect untouched "
            "workflow `.py`/`.j2` files, raw inner transcripts, `shared/` harnesses, or `artifacts/` directly."
        )
    if diagnosis.requires_workflow_change and not excavation.requires_workflow_change:
        raise ToolError(
            "Step 2 already established `requires_workflow_change=True`; `DeepIssueExcavation` "
            "must keep `requires_workflow_change=True` and sweep all sibling fix surfaces."
        )
    cleaned_surfaces = [
        surface.strip()
        for surface in excavation.unified_fix_surfaces
        if surface and surface.strip()
    ]
    if excavation.requires_workflow_change and not cleaned_surfaces:
        raise ToolError(
            "List all collaborating files, role prompts, and symmetric paths to update together "
            "in `unified_fix_surfaces` whenever `requires_workflow_change=True`."
        )
    cleaned_missed = [
        issue.strip() for issue in excavation.earlier_missed_issues if issue and issue.strip()
    ]
    return excavation.model_copy(
        update={
            "additional_inspected_files": cleaned_paths,
            "earlier_missed_issues": cleaned_missed,
            "unified_fix_surfaces": cleaned_surfaces,
        }
    )


def validate_workflow_design_plan(
    supervisor: SupervisorAgent,
    design_plan: WorkflowDesignPlan,
) -> WorkflowDesignPlan:
    """Ensure principle-guided blank-slate design covers discovered root causes before editing code."""
    _ = supervisor
    cleaned_causes = [
        cause.strip() for cause in design_plan.root_causes_addressed if cause and cause.strip()
    ]
    if not cleaned_causes:
        raise ToolError(
            "Specify the structural root causes addressed by this design in `root_causes_addressed`."
        )
    cleaned_deletions = [
        item.strip()
        for item in design_plan.superseded_rules_or_shims_to_delete
        if item and item.strip()
    ]
    return design_plan.model_copy(
        update={
            "root_causes_addressed": cleaned_causes,
            "superseded_rules_or_shims_to_delete": cleaned_deletions,
        }
    )


def validate_workflow_change_execution(
    supervisor: SupervisorAgent,
    execution: WorkflowChangeExecution,
) -> WorkflowChangeExecution:
    """Verify candidate directory loads cleanly before advancing to final turn commit."""
    workflow = supervisor.workflow
    candidate_id = execution.candidate_id.strip().lstrip("#")
    candidate_item = require_candidate_item(workflow, candidate_id)
    if execution.deployment_mode != "retire_falsified":
        if (
            not candidate_item.code_workspace_path
            or not Path(candidate_item.code_workspace_path).is_dir()
        ):
            raise ToolError(f"Candidate #{candidate_id} has no workflow directory on disk.")
        try:
            verify_workflow_directory(Path(candidate_item.code_workspace_path))
        except Exception as error:
            raise ToolError(
                f"Candidate #{candidate_id} failed `verify_workflow_directory`: {error}"
            ) from error
        if not execution.verification_commands:
            raise ToolError(
                "Run at least one local Bash check verifying candidate load/template rendering "
                "and record it in `verification_commands`."
            )
    supervisor.active_candidate_id = candidate_id
    return execution.model_copy(update={"candidate_id": candidate_id})


def validate_workflow_architecture_and_craft_audit(
    supervisor: SupervisorAgent,
    craft_audit: WorkflowArchitectureAndCraftAudit,
) -> WorkflowArchitectureAndCraftAudit:
    """Enforce zero deterministic `craft_audit` violations and AST advisory resolution on candidate workflows."""
    workflow = supervisor.workflow
    candidate_id = (
        supervisor.current_evolution.candidate_id
        if supervisor.current_evolution is not None
        else supervisor.active_candidate_id
    )
    if not candidate_id:
        raise ToolError(
            "No active candidate workflow ID is bound for post-edit architecture audit."
        )
    candidate_item = require_candidate_item(workflow, candidate_id)
    if (
        not candidate_item.code_workspace_path
        or not Path(candidate_item.code_workspace_path).is_dir()
    ):
        raise ToolError(f"Candidate #{candidate_id} has no workflow directory on disk.")
    candidate_dir = Path(candidate_item.code_workspace_path).resolve()

    cleaned_modules: list[str] = []
    for raw_path in craft_audit.inspected_candidate_modules:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        resolved = Path(cleaned).expanduser()
        if not resolved.is_absolute():
            resolved = (candidate_dir / resolved).resolve()
        if not resolved.exists():
            raise ToolError(
                f"Inspected candidate path `{cleaned}` does not exist under `{candidate_dir}`."
            )
        cleaned_modules.append(str(resolved))
    if not cleaned_modules:
        raise ToolError(
            "Read complete modified/added candidate `.py` / `.j2` files end to end and list them "
            "in `inspected_candidate_modules`."
        )
    if not filter_non_report_primary_paths(cleaned_modules):
        raise ToolError(
            "`inspected_candidate_modules` lists only derived summary reports (`record.md` / `report.md`); "
            "read the actual candidate `.py`, `.j2`, or `knowledge_base/` files end to end."
        )

    cleaned_resolutions = [
        entry.strip() for entry in craft_audit.advisory_resolutions if entry and entry.strip()
    ]
    cleaned_defects = [
        defect.strip() for defect in craft_audit.unresolved_defects if defect and defect.strip()
    ]
    deleted_targets = (
        supervisor.current_design_plan.superseded_rules_or_shims_to_delete
        if supervisor.current_design_plan is not None
        else ()
    )
    report = audit_fore_rsi_craft(candidate_dir, expected_deleted_paths=deleted_targets)
    if report.hard_violations and not cleaned_defects:
        raise ToolError(
            f"Candidate #{candidate_id} has deterministic `craft_audit` violations "
            f"{list(report.hard_violations)}; fix them in place inside `{candidate_dir}` before "
            "submitting clean architecture audit."
        )
    if report.advisory_count > 0 and not cleaned_resolutions:
        raise ToolError(
            f"`craft_audit` flagged {report.advisory_count} AST structural advisory item(s) in "
            f"`{candidate_dir}`; refactor them in place or explain each module's single-owner "
            "design in `advisory_resolutions`."
        )
    return craft_audit.model_copy(
        update={
            "inspected_candidate_modules": cleaned_modules,
            "advisory_resolutions": cleaned_resolutions,
            "unresolved_defects": cleaned_defects,
        }
    )


def commit_supervision_turn(
    supervisor: SupervisorAgent,
    raw_decision: SupervisionTurnDecision,
) -> SupervisionTurnDecision:
    """Validate `raw_decision`, optionally publish `report_path`, and update `ExplorationPool` observation state."""
    workflow = supervisor.workflow
    if workflow.exploration_pool.is_empty():
        raise ToolError(
            "Before ending bootstrap, initialize `#0` via `create_workflow_candidate` "
            "(pass `source_workflow` for an existing starting workflow, or omit `source_workflow` "
            "to author `#0` from scratch)."
        )
    if raw_decision.next_check_after_seconds < 10:
        raise ToolError("`next_check_after_seconds` must be an integer >= 10 seconds.")
    if raw_decision.wake_after_inner_events < 1:
        raise ToolError("`wake_after_inner_events` must be an integer >= 1.")

    clean_candidate_id = (
        raw_decision.candidate_id.strip()
        if raw_decision.candidate_id and raw_decision.candidate_id.strip()
        else None
    )
    if raw_decision.measurements:
        known_ids = {
            pool_item.exploration_id
            for pool_item in workflow.exploration_pool.list()
            if pool_item.exploration_id is not None
        }
        if clean_candidate_id and clean_candidate_id in known_ids:
            ancestor_ids = workflow.exploration_pool.ancestor_ids(clean_candidate_id)
        else:
            ancestor_ids = known_ids
        try:
            ExperimentReport(
                text="",
                summary=None,
                resources_released=True,
                measurements=list(raw_decision.measurements),
            ).validate_measurements(ancestor_ids)
        except ValueError as error:
            raise ToolError(f"Invalid `measurements`: {error}") from error

    prior_observed_id = workflow.checkpoint.observing_candidate_id
    clean_inner_session = (
        raw_decision.active_inner_session.strip()
        if raw_decision.active_inner_session and raw_decision.active_inner_session.strip()
        else workflow.checkpoint.active_inner_session
    )
    evolved_observed_id = (
        supervisor.current_evolution.candidate_id
        if (
            supervisor.current_evolution is not None
            and supervisor.current_evolution.deployment_mode != "retire_falsified"
        )
        else None
    )
    clean_observed_id = (
        raw_decision.observing_candidate_id.strip().lstrip("#")
        if raw_decision.observing_candidate_id and raw_decision.observing_candidate_id.strip()
        else (
            (evolved_observed_id or prior_observed_id) if raw_decision.action == "observe" else None
        )
    )
    requires_change = bool(
        (
            supervisor.current_diagnosis is not None
            and supervisor.current_diagnosis.requires_workflow_change
        )
        or (
            supervisor.current_excavation is not None
            and supervisor.current_excavation.requires_workflow_change
        )
    )
    baseline_unsettled = False
    with suppress(ToolError):
        baseline_unsettled = require_candidate_item(workflow, BASELINE_ID).status != "mature"
    if (
        requires_change
        and raw_decision.action == "observe"
        and (
            clean_observed_id is None
            or (clean_observed_id == BASELINE_ID and not baseline_unsettled)
        )
    ):
        raise ToolError(
            "Diagnosis/excavation determined `requires_workflow_change=True`; deploy and bind a non-baseline "
            "candidate (`observing_candidate_id='<id>'`) or settle a candidate via "
            "`promote_candidate` / `retire_candidate` rather than observing `#0` unchanged."
        )

    if clean_observed_id is not None:
        observed_item = require_candidate_item(workflow, clean_observed_id)
        if observed_item.status == "retired":
            raise ToolError(
                f"Candidate #{clean_observed_id} is `retired` and cannot be observed; branch a new "
                "candidate via `create_workflow_candidate`."
            )
        if (
            requires_change
            and raw_decision.action == "observe"
            and observed_item.status == "mature"
            and clean_observed_id != BASELINE_ID
            and evolved_observed_id != clean_observed_id
        ):
            raise ToolError(
                f"Candidate #{clean_observed_id} is already finalized (`mature`) while diagnosis/excavation determined "
                "`requires_workflow_change=True`; branch and deploy a new unsettled candidate."
            )
        if (
            observed_item.status in ("exploring", "experimenting")
            and observed_item.code_workspace_path
        ):
            try:
                verify_workflow_directory(Path(observed_item.code_workspace_path))
            except Exception as error:
                raise ToolError(
                    f"Candidate #{clean_observed_id} workflow directory failed load verification: {error}"
                ) from error

    revision = workflow.task.current_task
    clean_stop_condition = (
        raw_decision.confirmed_stop_condition.strip()
        if raw_decision.confirmed_stop_condition and raw_decision.confirmed_stop_condition.strip()
        else None
    )
    if clean_stop_condition is not None:
        if raw_decision.action not in ("promote_candidate", "finish"):
            raise ToolError(
                "`confirmed_stop_condition` may only be set with `action='promote_candidate'` "
                "or `action='finish'`."
            )
        declared_conditions = (
            revision.task_submission.constraints.stop_conditions if revision is not None else ()
        )
        if clean_stop_condition not in declared_conditions:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop_condition!r} does not match any declared "
                f"`constraints.stop_conditions`: {list(declared_conditions)}."
            )

    if raw_decision.action in ("retire_candidate", "promote_candidate"):
        if not clean_candidate_id:
            raise ToolError(f"`{raw_decision.action}` requires `candidate_id`.")
        candidate_item = require_candidate_item(workflow, clean_candidate_id)
        if candidate_item.status in ("mature", "retired"):
            raise ToolError(
                f"Candidate #{clean_candidate_id} is already finalized ({candidate_item.status})."
            )
        if raw_decision.action == "retire_candidate" and clean_candidate_id == BASELINE_ID:
            raise ToolError(
                "Cold-start baseline `#0` cannot be retired; refine `#0` in place inside "
                f"`{candidate_item.code_workspace_path}` or promote `#0` to `'mature'` and branch `#1`."
            )
        if not raw_decision.analysis_summary or not raw_decision.analysis_summary.strip():
            raise ToolError(f"`{raw_decision.action}` requires a non-empty `analysis_summary`.")
        if raw_decision.action == "promote_candidate":
            if (
                supervisor.current_craft_audit is not None
                and supervisor.current_craft_audit.unresolved_defects
            ):
                raise ToolError(
                    "Cannot promote candidate to `mature` while post-edit architecture/craft "
                    f"`unresolved_defects` remain ({supervisor.current_craft_audit.unresolved_defects}); "
                    "fix them in place first."
                )
            if (
                not candidate_item.code_workspace_path
                or not Path(candidate_item.code_workspace_path).is_dir()
            ):
                raise ToolError(
                    f"Candidate #{clean_candidate_id} has no workflow directory on disk."
                )
            try:
                verify_workflow_directory(Path(candidate_item.code_workspace_path))
            except Exception as error:
                raise ToolError(
                    f"Cannot promote #{clean_candidate_id} to `mature`; workflow load failed: {error}"
                ) from error

    elif raw_decision.action == "finish":
        if (
            supervisor.current_evidence is not None
            and not supervisor.current_evidence.evaluation_complete_and_accurate
        ):
            raise ToolError(
                "Step 1 reported `evaluation_complete_and_accurate=False`; repair and re-verify "
                "the inner evaluation harness before calling `finish`."
            )
        pool_items = workflow.exploration_pool.list()
        verified_authored_mature = [
            pool_item
            for pool_item in pool_items
            if pool_item.status == "mature"
            and (pool_item.exploration_id != BASELINE_ID or workflow.checkpoint.cold_start_baseline)
        ]
        if not verified_authored_mature:
            raise ToolError(
                "Promote at least one authored or refined workflow directory to `mature` via "
                "`action='promote_candidate'` (audited by `Checker`) before calling `finish`."
            )

    published_report_path: str | None = None
    raw_report = (
        raw_decision.report_path.strip()
        if raw_decision.report_path and raw_decision.report_path.strip()
        else None
    )
    if raw_report is not None:
        try:
            published = supervisor.reports.publish(Path(raw_report), supervisor.review_path)
            published_report_path = str(published)
        except (OSError, ValueError) as error:
            raise ToolError(str(error)) from error
    elif (
        supervisor.review_path is not None
        and supervisor.review_path.is_file()
        and supervisor.review_path.stat().st_size > 0
    ):
        try:
            published = supervisor.reports.publish(supervisor.review_path, supervisor.review_path)
            published_report_path = str(published)
        except (OSError, ValueError) as error:
            raise ToolError(str(error)) from error

    resolved_observed_id = clean_observed_id
    if prior_observed_id and prior_observed_id != clean_observed_id:
        with suppress(ToolError):
            previous_observed_item = require_candidate_item(workflow, prior_observed_id)
            if previous_observed_item.status == "experimenting":
                workflow.exploration_pool.update(prior_observed_id, status="exploring")
    if clean_observed_id is not None:
        observed_item = require_candidate_item(workflow, clean_observed_id)
        supervisor_config = supervisor.agent_runtime.agent_config
        if clean_inner_session:
            workflow.record_candidate_inner_session(
                clean_observed_id,
                clean_inner_session,
                register_managed=True,
            )
        resolved_observed_id = (
            None if observed_item.status in ("mature", "retired") else clean_observed_id
        )
        workflow.checkpoint.observing_candidate_id = resolved_observed_id
        if raw_decision.action == "observe" and observed_item.status == "exploring":
            is_chinese = contains_cjk(
                revision.task_submission.goal if revision is not None else observed_item.name
            )
            target_label = clean_inner_session or "inner"
            workflow.exploration_pool.update(
                clean_observed_id,
                status="experimenting",
                experimenter_name=supervisor.agent_name,
                experimenter_model=supervisor_config.model,
                experiment_summary=(
                    f"已部署至内层会话 `{target_label}`。"
                    if is_chinese
                    else f"Deployed onto inner session `{target_label}`."
                ),
                record_entry=(
                    f"\n## Supervisor Inner Deployment\n\n"
                    f"Activated on inner session `{clean_inner_session or 'inner'}`.\n"
                ),
            )
    elif raw_decision.action == "observe":
        workflow.checkpoint.observing_candidate_id = None
    if (
        raw_decision.action in ("retire_candidate", "promote_candidate")
        and clean_candidate_id
        and clean_inner_session
    ):
        workflow.record_candidate_inner_session(
            clean_candidate_id,
            clean_inner_session,
            register_managed=True,
        )

    return raw_decision.model_copy(
        update={
            "report_path": published_report_path,
            "active_inner_session": clean_inner_session,
            "observing_candidate_id": resolved_observed_id,
            "candidate_id": clean_candidate_id,
            "analysis_summary": (
                raw_decision.analysis_summary.strip() if raw_decision.analysis_summary else None
            ),
            "experiment_summary": (
                raw_decision.experiment_summary.strip() if raw_decision.experiment_summary else None
            ),
            "confirmed_stop_condition": clean_stop_condition,
        }
    )


def verify_workflow_directory(workflow_directory: Path) -> type[BaseWorkflow]:
    """Verify `<workflow_directory>/workflow.py` imports cleanly and satisfies core `BaseWorkflow` contracts."""
    resolved = workflow_directory.expanduser().resolve()
    if not resolved.is_dir():
        raise ValueError(f"Workflow directory does not exist: {resolved}")
    workflow_class = load_workflow_class_from_directory(resolved)
    if not getattr(workflow_class, "workflow_name", "").strip():
        raise ValueError(f"{workflow_class.__name__} must define a non-empty `workflow_name`.")
    agent_roles = getattr(workflow_class, "agent_roles", None)
    if not isinstance(agent_roles, Mapping) or not agent_roles:
        raise ValueError(
            f"{workflow_class.__name__} must register at least one role in `agent_roles`."
        )
    for role_key, role_class in agent_roles.items():
        if not isinstance(role_class, type) or not issubclass(role_class, BaseAgent):
            raise TypeError(
                f"{workflow_class.__name__}.agent_roles[{role_key!r}] must subclass `BaseAgent`."
            )
    knowledge_directory = resolved / KNOWLEDGE_BASE_DIR_NAME
    if knowledge_directory.is_dir():
        validate_knowledge_tree(knowledge_directory, source="builtin")
    craft_report = audit_fore_rsi_craft(resolved)
    if craft_report.hard_violations:
        raise ValueError(
            f"Candidate workflow `{resolved}` violated craft invariants: "
            + "; ".join(craft_report.hard_violations)
        )
    return workflow_class


def require_candidate_item(workflow: RsiDefaultWorkflow, candidate_id: str) -> ExplorationItem:
    """Fetch `candidate_id` from `ExplorationPool` or raise an actionable `ToolError`."""
    try:
        return workflow.exploration_pool.get(candidate_id)
    except FileNotFoundError as error:
        raise ToolError(f"Candidate #{candidate_id} does not exist in ExplorationPool.") from error


def resolve_parent_workspace_path(
    workflow: RsiDefaultWorkflow,
    item: ExplorationItem,
) -> Path | None:
    """Resolve `item`'s primary parent workflow directory on disk (or `#0` / `None` for cold start)."""
    for parent_id in item.parent_exploration_ids:
        try:
            parent_item = workflow.exploration_pool.get(parent_id)
        except FileNotFoundError:
            parent_item = None
        if (
            parent_item is not None
            and parent_item.code_workspace_path
            and Path(parent_item.code_workspace_path).is_dir()
        ):
            return Path(parent_item.code_workspace_path).resolve()
    if item.exploration_id != BASELINE_ID:
        return workflow.baseline_workspace_path()
    return None


def scaffold_overlay_workflow_directory(
    destination_directory: Path,
    *,
    builtin_name: str,
    builtin_target: str,
    builtin_workflow_class: type[BaseWorkflow],
    source_directory: Path,
) -> None:
    """Scaffold a clean hot-switchable and standalone workflow directory extending any built-in workflow."""
    destination_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    prompts_root = destination_directory / "prompts"
    prompts_root.mkdir(mode=0o700, parents=True, exist_ok=True)

    discovered_role_subdirs: list[str] = ["common"]
    for prompt_dir in getattr(builtin_workflow_class, "prompts_dirs", ()):
        prompt_path = Path(prompt_dir)
        if not prompt_path.is_dir():
            continue
        for child in sorted(prompt_path.iterdir()):
            if (
                child.is_dir()
                and not child.name.startswith(".")
                and child.name != "__pycache__"
                and child.name not in discovered_role_subdirs
            ):
                discovered_role_subdirs.append(child.name)
    if builtin_name in ("task-default", "task-inference"):
        for sidecar_subdir in ("checker", "verifier", "auditor"):
            if sidecar_subdir not in discovered_role_subdirs:
                discovered_role_subdirs.append(sidecar_subdir)
    for role_subdir in discovered_role_subdirs:
        (prompts_root / role_subdir).mkdir(mode=0o700, parents=True, exist_ok=True)

    module_path, _, base_class_name = builtin_target.partition(":")
    if not module_path or not base_class_name:
        module_path = builtin_workflow_class.__module__
        base_class_name = builtin_workflow_class.__name__
    subclass_name = f"Evolved{base_class_name}"
    has_knowledge_dirs = hasattr(builtin_workflow_class, "knowledge_base_dirs")

    lines = [
        "# SPDX-License-Identifier: Apache-2.0",
        "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project",
        "",
        f'"""Runnable and hot-switchable workflow candidate derived from `{builtin_name}`."""',
        "",
        "from pathlib import Path",
        "from typing import ClassVar",
        "",
        f"from {module_path} import {base_class_name}",
        "",
        f'__all__ = ["{subclass_name}"]',
        "",
        "WORKFLOW_DIR = Path(__file__).resolve().parent",
        "",
        "",
        f"class {subclass_name}({base_class_name}):",
        f'    """Customize `{base_class_name}` hooks, sibling modules, `prompts/`, and `knowledge_base/`."""',
        "",
        f'    workflow_name = "{builtin_name}"',
        "    prompts_dirs: ClassVar[tuple[Path, ...]] = (",
        '        WORKFLOW_DIR / "prompts",',
        f"        *{base_class_name}.prompts_dirs,",
        "    )",
    ]
    if has_knowledge_dirs:
        lines.extend(
            [
                "    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (",
                '        WORKFLOW_DIR / "knowledge_base",',
                f"        *{base_class_name}.knowledge_base_dirs,",
                "    )",
            ]
        )
    write_private_text(
        destination_directory / "workflow.py",
        "\n".join(lines) + "\n",
        newline="\n",
    )
    source_knowledge_directory = source_directory / KNOWLEDGE_BASE_DIR_NAME
    if source_knowledge_directory.is_dir():
        copy_knowledge_tree(
            source_knowledge_directory,
            destination_directory / KNOWLEDGE_BASE_DIR_NAME,
        )
