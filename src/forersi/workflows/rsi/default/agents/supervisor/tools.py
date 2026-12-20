# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Transactional MCP tools and 2-step turn schemas for `SupervisorAgent`."""

from __future__ import annotations

import inspect
import re
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

import forersi
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import remove_directory_tree, write_private_text
from forersi.utils.text import contains_cjk
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.experiment_report import (
    ExperimentMetricResult,
    ExperimentReport,
    MetricTarget,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationSubmission
from forersi.workflow_runtimes.hygiene import check_workflow_hygiene
from forersi.workflow_runtimes.loader import (
    collect_workflow_files,
    copy_workflow_tree,
    discover_builtin_workflows,
    load_workflow_class,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.session_monitor import (
    SessionSnapshot,
    capture_session_snapshot,
    filter_non_report_primary_paths,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.types import RequiredText
from forersi.workflows.rsi.change_ledger import (
    JINJA_EXTENDS_RE,
    collect_inherited_overlay_entries,
    resolve_effective_jinja_template,
)
from forersi.workflows.task.default.workflow import find_hot_switch_incompatible_overrides

if TYPE_CHECKING:
    from ...workflow import RsiDefaultWorkflow
    from .agent import SupervisorAgent

__all__ = [
    "EvidenceAndDynamicsReview",
    "SupervisionTurnDecision",
    "UpstreamHostGap",
    "check_active_workflow_maturity_gate",
    "commit_supervision_turn",
    "create_workflow_candidate",
    "measure_workflow_prompt_volume",
    "reset_candidate_overlay_to_parent",
    "resolve_parent_workspace_path",
    "validate_evidence_and_dynamics_review",
    "validate_upstream_host_gap",
    "verify_workflow_directory",
]

MAX_EXTENDS_HOOK_DELTA_BYTES = 256
LINE_RANGE_SUFFIX_RE = re.compile(r"^L?(\d+)(?:-L?(\d+))?$")
MATURITY_BYPASS_WAKE_MARKERS = (
    "operator_steering",
    "checker_rework_requested",
    "checker_premise_reset_requested",
    "candidate_retired_continue",
    "inner_watchdog_intervention_published",
    "inner_experiment_team_blocked",
    "overlay_rolled_back",
    "overlay_rejected",
    "approaching_outer_time_budget",
)
HOST_IMMUTABLE_PREFIXES = (
    "workflow_runtimes/",
    "agent_runtimes/",
    "sessions/",
    "cli/",
    "ui/",
    "reporting/",
    "utils/",
    "main.py",
    "config.py",
    "logging.py",
)

type SupervisionAction = Literal["observe", "retire_candidate", "promote_candidate", "finish"]
type WorkflowDeploymentMode = Literal[
    "hot_switch", "resume_reload", "clean_relaunch", "ready_for_promotion", "retire_falsified"
]


class UpstreamHostGap(BaseModel):
    """Verified host read-only layer limitation recorded into `shared/upstream_graduation.md`."""

    model_config = ConfigDict(extra="forbid")
    host_file_line: RequiredText
    evidence_path: RequiredText
    summary: RequiredText


class EvidenceAndDynamicsReview(BaseModel):
    """Step-1 primary evidence inspection, maturity check, and single-mechanism evolution scope."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_evidence_and_dynamics_review"

    inspected_files: list[str] = Field(default_factory=list)
    evaluation_complete_and_accurate: bool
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
    """Step-2 workflow evolution verification and turn settlement decision."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_supervision_turn"

    action: SupervisionAction
    report_path: str | None = None
    deployment_mode: WorkflowDeploymentMode | None = None
    deployed_inner_session: str | None = None
    changed_files: list[str] = Field(default_factory=list)
    verification_commands: list[str] = Field(default_factory=list)
    inspected_candidate_modules: list[str] = Field(default_factory=list)
    next_check_after_seconds: int = 1800
    wake_after_inner_events: int = 4
    active_inner_session: str | None = None
    observing_candidate_id: str | None = None
    candidate_id: str | None = None
    analysis_summary: str | None = None
    experiment_summary: str | None = None
    measurements: list[ExperimentMetricResult] = Field(default_factory=list)
    confirmed_stop_condition: str | None = None
    finalize_session: bool = False
    continue_immediately: bool = False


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
    """Allocate `#0` or a delta-only candidate workflow directory `workspaces/<id>-<slug>/`."""
    workflow = supervisor.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("Cannot create a workflow candidate before a task revision is active.")
    if supervisor.active_step_name == "inspect_and_diagnose_inner":
        raise ToolError(
            "Complete Step 1 (`submit_evidence_and_dynamics_review`) before calling `create_workflow_candidate` in Step 2."
        )
    workflow.flush_inner_active_work_before_handoff()

    clean_source = source_workflow.strip() if source_workflow and source_workflow.strip() else None
    raw_parents = [p.strip() for p in (parent_exploration_ids or ()) if p and p.strip()]
    is_pool_empty = workflow.exploration_pool.is_empty()
    source_directory: Path | None = None
    builtins = discover_builtin_workflows()
    builtin_name = clean_source if clean_source is not None and clean_source in builtins else None
    builtin_declaration = builtins.get(builtin_name) if builtin_name is not None else None
    builtin_workflow_class: type[BaseWorkflow] | None = None

    if is_pool_empty:
        if raw_parents:
            raise ToolError(
                "ExplorationPool is empty: omit `parent_exploration_ids` and register `#0` via `source_workflow` or cold start."
            )
        parent_ids: list[str] = []
        if clean_source is not None:
            if builtin_declaration is not None and builtin_name is not None:
                builtin_workflow_class = load_workflow_class(builtin_name)
                source_directory = Path(inspect.getfile(builtin_workflow_class)).resolve().parent
            else:
                cand_src = Path(clean_source).expanduser()
                if not cand_src.is_absolute():
                    in_sess = (workflow.session_directory / cand_src).resolve()
                    cand_src = in_sess if in_sess.exists() else cand_src.resolve()
                else:
                    cand_src = cand_src.resolve()
                if not cand_src.is_dir():
                    raise ToolError(f"Baseline workflow directory does not exist: {cand_src}")
                source_directory = cand_src
                by_pkg_dir = {
                    decl.package_dir.resolve(): (bname, decl) for bname, decl in builtins.items()
                }
                if cand_src in by_pkg_dir:
                    builtin_name, builtin_declaration = by_pkg_dir[cand_src]
                    builtin_workflow_class = load_workflow_class(builtin_name)
                else:
                    try:
                        verify_workflow_directory(source_directory)
                    except Exception as error:
                        raise ToolError(
                            f"Baseline workflow at {source_directory} could not be loaded: {error}"
                        ) from error
    else:
        if supervisor.in_bootstrap_turn and not workflow.checkpoint.cold_start_baseline:
            raise ToolError(
                "Seeded baseline `#0` was just registered; launch or observe `#0` first before branching `#1+`."
            )
        if (
            supervisor.current_review is not None
            and not supervisor.current_review.requires_workflow_change
        ):
            raise ToolError(
                "Step 1 set `requires_workflow_change=False`; observe the active workflow without creating `#1+`."
            )
        if clean_source is not None:
            baseline_item = workflow.exploration_pool.get(BASELINE_ID)
            raise ToolError(
                f"Baseline #0 is already registered at {baseline_item.code_workspace_path}; omit `source_workflow` and branch via `parent_exploration_ids`."
            )
        parent_ids = list(dict.fromkeys(raw_parents or [BASELINE_ID]))
        for parent_id in parent_ids:
            parent_item = require_candidate_item(workflow, parent_id)
            if parent_item.status != "mature":
                raise ToolError(
                    f"Parent workflow #{parent_id} has status {parent_item.status!r}; only 'mature' workflows may be branched."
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

    model_name = supervisor.agent_runtime.agent_config.model
    is_seeded_baseline = is_pool_empty and source_directory is not None and clean_source is not None
    if is_seeded_baseline:
        assert clean_source is not None
        is_zh = contains_cjk(revision.task_submission.goal if revision else submission.name)
        valid_conds = list(
            dict.fromkeys(m.condition for m in (measurements or ()) if m.status == "valid")
        )
        candidate_item = ExplorationItem(
            **submission.model_dump(),
            status="mature",
            experiment_result="succeeded",
            experiment_summary=f"基线工作流快照（{clean_source}）。"
            if is_zh
            else f"Baseline workflow snapshot ({clean_source}).",
            analysis_summary="已登记初始工作流基线 #0。"
            if is_zh
            else "Registered starting workflow baseline #0.",
            measurements=list(measurements or ()),
            adopted_conditions=valid_conds,
            workgroup_name=supervisor.workgroup.workgroup_name,
            explorer_name=supervisor.agent_name,
            explorer_model=model_name,
            checker_name=supervisor.agent_name,
            checker_model=model_name,
            workflow_source=clean_source,
        )
        record_entry = f"# Baseline #0: {submission.name}\n\n- Source spec: `{clean_source}`\n\n{submission.description}\n"
    else:
        candidate_item = ExplorationItem(
            **submission.model_dump(),
            status="exploring",
            workgroup_name=supervisor.workgroup.workgroup_name,
            explorer_name=supervisor.agent_name,
            explorer_model=model_name,
            workflow_source=workflow.active_workflow_source(),
        )
        record_entry = f"# Candidate #{len(workflow.exploration_pool.list())}: {submission.name}\n\n{submission.description}\n"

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
            and builtin_name is not None
            and builtin_workflow_class is not None
        ):
            scaffold_overlay_workflow_directory(
                canonical_workspace,
                builtin_name=builtin_name,
                builtin_target=builtin_declaration.target,
                builtin_workflow_class=builtin_workflow_class,
            )
        else:
            copy_workflow_tree(source_directory, canonical_workspace)
    else:
        parent_ws = resolve_parent_workspace_path(workflow, candidate_item)
        if parent_ws is not None and parent_ws.is_dir():
            copy_workflow_tree(parent_ws, canonical_workspace)
        else:
            canonical_workspace.mkdir(mode=0o700, parents=True, exist_ok=True)

    if target_inner_session and target_inner_session.strip():
        clean_target = target_inner_session.strip()
        workflow.bind_active_inner_session(clean_target)
        workflow.record_candidate_inner_session(assigned_id, clean_target, register_managed=True)
    if assigned_id == BASELINE_ID:
        workflow.checkpoint.cold_start_baseline = not is_seeded_baseline
    if is_seeded_baseline:
        supervisor.attribute_unbound_turn_work(BASELINE_ID)
    supervisor.active_candidate_id = assigned_id
    supervisor.sync_turn_active_work_bindings()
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


def validate_evidence_and_dynamics_review(
    supervisor: SupervisorAgent,
    review: EvidenceAndDynamicsReview,
    *,
    has_inner_records: bool,
    inner_snapshot: SessionSnapshot | None = None,
    inner_context: Mapping[str, object] | None = None,
    wake_reasons: Sequence[str] = (),
    feedback: str | None = None,
) -> EvidenceAndDynamicsReview:
    """Verify Step 1 inspected real primary files, respected maturity gating, and validated any host gaps."""
    cleaned_paths: list[str] = []
    for raw_path in review.inspected_files:
        candidate_text = raw_path.strip()
        if not candidate_text:
            continue
        resolved = resolve_rsi_primary_path(supervisor.workflow, candidate_text)
        if resolved is None:
            raise ToolError(f"Inspected path `{candidate_text}` does not exist on disk.")
        cleaned_paths.append(str(resolved))
    if has_inner_records and not cleaned_paths:
        raise ToolError(
            "Inner session records exist on disk, but `inspected_files` is empty; read primary transcripts/artifacts first."
        )
    if cleaned_paths and not filter_non_report_primary_paths(cleaned_paths):
        raise ToolError(
            "`inspected_files` lists only derived reports (`report.md`/`record.md`/`watchdog/`); read raw transcripts, `lineage.sqlite3`, or `artifacts/`."
        )
    if not review.evaluation_complete_and_accurate and not review.inaccurate_node_ids:
        raise ToolError("Specify affected inner node `#ID`s in `inaccurate_node_ids`.")
    if review.requires_workflow_change:
        if not (review.target_bottleneck_summary and review.target_bottleneck_summary.strip()):
            raise ToolError(
                "Provide `target_bottleneck_summary` when `requires_workflow_change=True`."
            )
        maturity_block = check_active_workflow_maturity_gate(
            supervisor.workflow,
            inner_snapshot,
            inner_context,
            wake_reasons=wake_reasons,
            feedback=feedback,
            evaluation_complete_and_accurate=review.evaluation_complete_and_accurate,
        )
        if maturity_block is not None:
            raise ToolError(maturity_block)

    return review.model_copy(
        update={
            "inspected_files": cleaned_paths,
            "discovered_issues": [
                issue.strip() for issue in review.discovered_issues if issue and issue.strip()
            ],
            "upstream_host_gaps": [
                validate_upstream_host_gap(supervisor.workflow, gap)
                for gap in review.upstream_host_gaps
            ],
            "superseded_rules_or_shims_to_delete": [
                entry.strip()
                for entry in review.superseded_rules_or_shims_to_delete
                if entry and entry.strip()
            ],
        }
    )


def commit_supervision_turn(
    supervisor: SupervisorAgent,
    raw_decision: SupervisionTurnDecision,
    *,
    inner_snapshot: SessionSnapshot | None = None,
    inner_context: Mapping[str, object] | None = None,
    wake_reasons: Sequence[str] = (),
    feedback: str | None = None,
) -> SupervisionTurnDecision:
    """Validate Step-2 workflow evolution hygiene, maturity, prompt budget, and turn settlement."""
    workflow = supervisor.workflow
    if workflow.exploration_pool.is_empty():
        raise ToolError("Initialize `#0` via `create_workflow_candidate` before ending bootstrap.")
    if raw_decision.next_check_after_seconds < 10:
        raise ToolError("`next_check_after_seconds` must be >= 10 seconds.")
    if raw_decision.wake_after_inner_events < 1:
        raise ToolError("`wake_after_inner_events` must be >= 1.")

    clean_candidate_id = (
        raw_decision.candidate_id.strip().lstrip("#")
        if raw_decision.candidate_id and raw_decision.candidate_id.strip()
        else None
    )
    if raw_decision.measurements:
        known_ids = {
            p.exploration_id
            for p in workflow.exploration_pool.list()
            if p.exploration_id is not None
        }
        ancestors = (
            workflow.exploration_pool.ancestor_ids(clean_candidate_id)
            if clean_candidate_id and clean_candidate_id in known_ids
            else known_ids
        )
        try:
            ExperimentReport(
                text="",
                summary=None,
                resources_released=True,
                measurements=list(raw_decision.measurements),
            ).validate_measurements(ancestors)
        except ValueError as error:
            raise ToolError(f"Invalid `measurements`: {error}") from error

    clean_deployed = (
        raw_decision.deployed_inner_session.strip()
        if raw_decision.deployed_inner_session and raw_decision.deployed_inner_session.strip()
        else None
    )
    if raw_decision.deployment_mode == "clean_relaunch" and clean_deployed is None:
        raise ToolError("Provide `deployed_inner_session` when `deployment_mode='clean_relaunch'`.")

    prior_observed_id = workflow.checkpoint.observing_candidate_id
    clean_inner = clean_deployed or (
        raw_decision.active_inner_session.strip()
        if raw_decision.active_inner_session and raw_decision.active_inner_session.strip()
        else workflow.checkpoint.active_inner_session
    )
    evolved_target_id = (
        (
            clean_candidate_id
            or raw_decision.observing_candidate_id
            or supervisor.active_candidate_id
        )
        if (
            raw_decision.deployment_mode is not None
            or raw_decision.changed_files
            or (
                supervisor.current_review is not None
                and supervisor.current_review.requires_workflow_change
            )
        )
        else None
    )
    if isinstance(evolved_target_id, str):
        evolved_target_id = evolved_target_id.strip().lstrip("#") or None

    clean_observed_id = (
        raw_decision.observing_candidate_id.strip().lstrip("#")
        if raw_decision.observing_candidate_id and raw_decision.observing_candidate_id.strip()
        else (
            (
                evolved_target_id
                if raw_decision.deployment_mode not in (None, "retire_falsified")
                else prior_observed_id
            )
            if raw_decision.action == "observe"
            else None
        )
    )

    if (
        supervisor.in_bootstrap_turn
        and not workflow.checkpoint.cold_start_baseline
        and (
            evolved_target_id not in (None, BASELINE_ID)
            or clean_observed_id not in (None, BASELINE_ID)
        )
    ):
        raise ToolError(
            "Seeded bootstrap turn must launch or observe baseline `#0` before deploying `#1+`."
        )
    if (
        supervisor.current_review is not None
        and not supervisor.current_review.requires_workflow_change
        and (
            raw_decision.deployment_mode not in (None, "retire_falsified")
            or any(f and f.strip() for f in raw_decision.changed_files)
            or (
                raw_decision.action == "observe"
                and clean_observed_id not in (None, BASELINE_ID, prior_observed_id)
            )
        )
    ):
        raise ToolError(
            "Step 1 set `requires_workflow_change=False`; keep observing the active workflow without deploying or modifying a new candidate."
        )

    def enforce_deploy_maturity_gate() -> None:
        effective_snap = inner_snapshot
        if effective_snap is None and clean_inner:
            with suppress(Exception):
                effective_snap = capture_session_snapshot(
                    workflow.session_directory.parent, clean_inner
                )
        maturity_block = check_active_workflow_maturity_gate(
            workflow,
            effective_snap,
            inner_context,
            wake_reasons=wake_reasons,
            feedback=feedback,
            evaluation_complete_and_accurate=(
                supervisor.current_review.evaluation_complete_and_accurate
                if supervisor.current_review is not None
                else True
            ),
        )
        if maturity_block is not None:
            raise ToolError(maturity_block)

    expected_deleted = (
        supervisor.current_review.superseded_rules_or_shims_to_delete
        if supervisor.current_review is not None
        else ()
    )
    has_changed_files = any(f and f.strip() for f in raw_decision.changed_files)
    if (
        raw_decision.action == "observe"
        and raw_decision.deployment_mode is None
        and (
            has_changed_files
            or (
                supervisor.current_review is not None
                and supervisor.current_review.requires_workflow_change
            )
        )
    ):
        raise ToolError(
            "Specify `deployment_mode` (`'hot_switch'`, `'resume_reload'`, `'clean_relaunch'`, `'ready_for_promotion'`, or `'retire_falsified'`) when `requires_workflow_change=True` or `changed_files` is non-empty."
        )
    if (
        raw_decision.deployment_mode is not None
        and raw_decision.deployment_mode != "retire_falsified"
    ):
        if not evolved_target_id:
            raise ToolError(
                "Specify `candidate_id` or `observing_candidate_id` with `deployment_mode`."
            )
        evolved_item = require_candidate_item(workflow, evolved_target_id)
        loaded_cls = require_verified_candidate_directory(
            workflow, evolved_item, expected_deleted=expected_deleted
        )
        if raw_decision.deployment_mode == "hot_switch":
            incompatible = find_hot_switch_incompatible_overrides(loaded_cls)
            if incompatible:
                raise ToolError(
                    f"Candidate #{evolved_target_id} overrides {incompatible} incompatible with `hot_switch`; use `'resume_reload'` or `'clean_relaunch'`."
                )
        if raw_decision.deployment_mode in ("hot_switch", "resume_reload"):
            enforce_deploy_maturity_gate()
        if not [c.strip() for c in raw_decision.verification_commands if c and c.strip()]:
            raise ToolError("Record at least one local Bash check in `verification_commands`.")

    if evolved_target_id is not None and raw_decision.action in ("observe", "promote_candidate"):
        evolved_item = require_candidate_item(workflow, evolved_target_id)
        evolved_dir = (
            Path(evolved_item.code_workspace_path) if evolved_item.code_workspace_path else None
        )
        existing_mods = [
            rel
            for rel in raw_decision.changed_files
            if Path(rel).suffix in {".py", ".j2"}
            and evolved_dir is not None
            and (Path(rel).is_file() if Path(rel).is_absolute() else (evolved_dir / rel).is_file())
        ]
        cleaned_inspected = [
            e.strip() for e in raw_decision.inspected_candidate_modules if e and e.strip()
        ]
        if existing_mods and not cleaned_inspected:
            raise ToolError(
                "Re-read modified candidate `.py`/`.j2` files end to end and list them in `inspected_candidate_modules`."
            )
        for entry in cleaned_inspected:
            p = Path(entry).expanduser()
            p = p if p.is_absolute() or evolved_dir is None else evolved_dir / p
            if not p.is_file():
                raise ToolError(f"`inspected_candidate_modules` path does not exist: {entry}")

    if clean_deployed is not None and evolved_target_id is not None:
        workflow.register_managed_inner_session(clean_deployed, make_active=True)
        workflow.record_candidate_inner_session(
            evolved_target_id, clean_deployed, register_managed=True
        )
        workflow.save_checkpoint()

    observed_item_target: ExplorationItem | None = None
    if clean_observed_id is not None:
        observed_item_target = require_candidate_item(workflow, clean_observed_id)
        if observed_item_target.status == "retired":
            raise ToolError(f"Candidate #{clean_observed_id} is `retired` and cannot be observed.")
        if (
            observed_item_target.status in ("exploring", "experimenting")
            and observed_item_target.code_workspace_path
        ):
            require_verified_candidate_directory(
                workflow,
                observed_item_target,
                expected_deleted=(
                    expected_deleted
                    if observed_item_target.exploration_id == evolved_target_id
                    else ()
                ),
            )
        if (
            raw_decision.action == "observe"
            and clean_observed_id not in (BASELINE_ID, prior_observed_id)
            and observed_item_target.status not in ("mature", "retired")
            and raw_decision.deployment_mode != "clean_relaunch"
        ):
            enforce_deploy_maturity_gate()

    revision = workflow.task.current_task
    clean_stop = (
        raw_decision.confirmed_stop_condition.strip()
        if raw_decision.confirmed_stop_condition and raw_decision.confirmed_stop_condition.strip()
        else None
    )
    if clean_stop is not None:
        if raw_decision.action not in ("promote_candidate", "finish"):
            raise ToolError("`confirmed_stop_condition` requires `promote_candidate` or `finish`.")
        declared = revision.task_submission.constraints.stop_conditions if revision else ()
        if clean_stop not in declared:
            raise ToolError(
                f"`confirmed_stop_condition` {clean_stop!r} is not in `stop_conditions`: {list(declared)}."
            )
    if raw_decision.finalize_session and raw_decision.action != "promote_candidate":
        raise ToolError("`finalize_session=True` is only valid with `action='promote_candidate'`.")

    if raw_decision.action in ("retire_candidate", "promote_candidate"):
        if not clean_candidate_id:
            raise ToolError(f"`{raw_decision.action}` requires `candidate_id`.")
        cand_item = require_candidate_item(workflow, clean_candidate_id)
        if cand_item.status in ("mature", "retired"):
            raise ToolError(
                f"Candidate #{clean_candidate_id} is already settled ({cand_item.status})."
            )
        if raw_decision.action == "retire_candidate" and clean_candidate_id == BASELINE_ID:
            raise ToolError("Baseline `#0` cannot be retired; refine `#0` in place or branch `#1`.")
        if not (raw_decision.analysis_summary and raw_decision.analysis_summary.strip()):
            raise ToolError(f"`{raw_decision.action}` requires a non-empty `analysis_summary`.")
        if raw_decision.action == "promote_candidate":
            require_verified_candidate_directory(
                workflow,
                cand_item,
                expected_deleted=(
                    expected_deleted if cand_item.exploration_id == evolved_target_id else ()
                ),
            )
    elif raw_decision.action == "finish":
        if (
            supervisor.current_review is not None
            and not supervisor.current_review.evaluation_complete_and_accurate
        ):
            raise ToolError("Repair inner evaluation parity before calling `finish`.")
        has_mature = any(
            item.status == "mature"
            and (item.exploration_id != BASELINE_ID or workflow.checkpoint.cold_start_baseline)
            for item in workflow.exploration_pool.list()
        )
        if not has_mature:
            raise ToolError(
                "Promote at least one evolved workflow to `mature` before calling `finish`."
            )

    if prior_observed_id and prior_observed_id != clean_observed_id:
        prev_item: ExplorationItem | None = None
        with suppress(ToolError):
            prev_item = require_candidate_item(workflow, prior_observed_id)
        if (
            prev_item is not None
            and prev_item.status == "experimenting"
            and raw_decision.action == "observe"
            and observed_item_target is not None
            and observed_item_target.status not in ("mature", "retired")
        ):
            raise ToolError(
                f"Candidate #{prior_observed_id} is still `experimenting` (no zombie drafts); settle it via `promote_candidate` or `retire_candidate` first."
            )

    published_report_path: str | None = None
    raw_report = (
        raw_decision.report_path.strip()
        if raw_decision.report_path and raw_decision.report_path.strip()
        else None
    )
    report_candidate = (
        Path(raw_report)
        if raw_report is not None
        else (
            supervisor.review_path
            if supervisor.review_path is not None
            and supervisor.review_path.is_file()
            and supervisor.review_path.stat().st_size > 0
            else None
        )
    )
    if report_candidate is not None:
        try:
            published_report_path = str(
                supervisor.reports.publish(report_candidate, supervisor.review_path)
            )
        except (OSError, ValueError) as error:
            raise ToolError(str(error)) from error

    if clean_inner:
        workflow.register_managed_inner_session(clean_inner, make_active=True)

    resolved_observed_id = clean_observed_id
    if clean_observed_id is not None and observed_item_target is not None:
        if clean_inner:
            workflow.record_candidate_inner_session(
                clean_observed_id, clean_inner, register_managed=True
            )
        resolved_observed_id = (
            None if observed_item_target.status in ("mature", "retired") else clean_observed_id
        )
        workflow.checkpoint.observing_candidate_id = resolved_observed_id
        if raw_decision.action == "observe":
            if clean_observed_id == BASELINE_ID and supervisor.active_candidate_id is None:
                supervisor.attribute_unbound_turn_work(BASELINE_ID)
            supervisor.active_candidate_id = (
                BASELINE_ID if clean_observed_id == BASELINE_ID else resolved_observed_id
            )
            supervisor.sync_turn_active_work_bindings()
            if observed_item_target.status == "exploring":
                is_zh = contains_cjk(
                    revision.task_submission.goal if revision else observed_item_target.name
                )
                label = clean_inner or "inner"
                workflow.exploration_pool.update(
                    clean_observed_id,
                    status="experimenting",
                    experimenter_name=supervisor.agent_name,
                    experimenter_model=supervisor.agent_runtime.agent_config.model,
                    experiment_summary=f"已部署至内层会话 `{label}`。"
                    if is_zh
                    else f"Deployed onto inner session `{label}`.",
                    record_entry=f"\n## Supervisor Inner Deployment\n\nActivated on inner session `{label}`.\n",
                )
    elif raw_decision.action == "observe":
        workflow.checkpoint.observing_candidate_id = None
        supervisor.active_candidate_id = None

    if raw_decision.action in ("retire_candidate", "promote_candidate") and clean_candidate_id:
        supervisor.active_candidate_id = clean_candidate_id
        supervisor.sync_turn_active_work_bindings()
        if clean_inner:
            workflow.record_candidate_inner_session(
                clean_candidate_id, clean_inner, register_managed=True
            )

    return raw_decision.model_copy(
        update={
            "report_path": published_report_path,
            "deployed_inner_session": clean_deployed,
            "active_inner_session": clean_inner,
            "observing_candidate_id": resolved_observed_id,
            "candidate_id": clean_candidate_id,
            "analysis_summary": raw_decision.analysis_summary.strip()
            if raw_decision.analysis_summary
            else None,
            "experiment_summary": raw_decision.experiment_summary.strip()
            if raw_decision.experiment_summary
            else None,
            "confirmed_stop_condition": clean_stop,
        }
    )


def verify_workflow_directory(
    workflow_directory: Path,
    *,
    expected_deleted_paths: Sequence[str | Path] = (),
    baseline_directory: Path | None = None,
    enforce_overlay_budget: bool = False,
    enforce_j2_byte_budget: bool = True,
) -> type[BaseWorkflow]:
    """Verify `<workflow_directory>/workflow.py` imports cleanly, stays delta-only, and meets `.j2` budget."""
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
    hygiene_report = check_workflow_hygiene(
        resolved, expected_deleted_paths=expected_deleted_paths, knowledge_source="builtin"
    )
    if hygiene_report.violations:
        raise ValueError(
            f"Candidate workflow `{resolved}` failed hygiene checks: "
            + "; ".join(hygiene_report.violations)
        )
    if enforce_overlay_budget:
        inherited_variants = set(
            collect_inherited_overlay_entries(resolved, workflow_class=workflow_class)
        )
        unchanged = sorted(
            relative_path
            for relative_path, raw_bytes in collect_workflow_files(resolved).items()
            if Path(relative_path).name not in ("workflow.py", "__init__.py")
            and (relative_path, raw_bytes) in inherited_variants
        )
        if unchanged:
            raise ValueError(
                f"Candidate workflow `{resolved}` contains unchanged copies of inherited base files "
                f"({unchanged[:8]}); keep only modified delta files in the overlay."
            )
        volume = measure_workflow_prompt_volume(
            resolved, baseline_directory=baseline_directory, workflow_class=workflow_class
        )
        long_lines = volume.get("long_lines")
        if isinstance(long_lines, list) and long_lines:
            raise ValueError(
                f"Candidate workflow `{resolved}` has >900-char single-line prompt walls: {long_lines[:5]}."
            )
        effective_delta = volume.get("effective_delta_bytes")
        effective_base = volume.get("effective_baseline_bytes")
        allowed_delta = (
            MAX_EXTENDS_HOOK_DELTA_BYTES
            if volume.get("overridden_templates_use_extends", False)
            else 0
        )
        if (
            enforce_j2_byte_budget
            and isinstance(effective_base, int)
            and effective_base > 0
            and isinstance(effective_delta, int)
            and effective_delta > allowed_delta
        ):
            raise ValueError(
                f"Candidate workflow `{resolved}` exceeded `.j2` equal-byte compression budget "
                f"(effective_delta_bytes={effective_delta:+d}B > {allowed_delta:+d}B): compress redundant prose."
            )
    return workflow_class


def measure_workflow_prompt_volume(
    workflow_directory: Path,
    *,
    baseline_directory: Path | None = None,
    workflow_class: type[BaseWorkflow] | None = None,
    max_line_chars: int = 900,
) -> dict[str, object]:
    """Measure local and effective inherited `.j2` template bytes and flag >900-char lines."""
    resolved_dir = workflow_directory.expanduser().resolve()
    prompts_dir = resolved_dir / "prompts"
    template_files = sorted(prompts_dir.rglob("*.j2")) if prompts_dir.is_dir() else []
    loaded_class = workflow_class
    if loaded_class is None and (resolved_dir / "workflow.py").is_file():
        with suppress(Exception):
            loaded_class = load_workflow_class_from_directory(resolved_dir)

    inherited_texts: dict[str, str] = {}
    for relative_path, raw_bytes in collect_inherited_overlay_entries(
        resolved_dir, workflow_class=loaded_class
    ):
        if relative_path.startswith("prompts/") and relative_path.endswith(".j2"):
            inherited_texts.setdefault(
                relative_path.removeprefix("prompts/"),
                resolve_effective_jinja_template(raw_bytes.decode("utf-8", errors="replace")),
            )
    inherited_bytes = {
        relative_path: len(text.encode("utf-8")) for relative_path, text in inherited_texts.items()
    }
    effective_map = dict(inherited_bytes)
    total_bytes = 0
    long_lines: list[str] = []
    overridden_use_extends = bool(inherited_texts)
    for template_path in template_files:
        text = template_path.read_text(encoding="utf-8", errors="replace")
        total_bytes += len(text.encode("utf-8"))
        relative_path = template_path.relative_to(prompts_dir).as_posix()
        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            if len(raw_line) > max_line_chars:
                long_lines.append(f"prompts/{relative_path}:{lineno} ({len(raw_line)} chars)")
                break
        if relative_path in inherited_texts and not JINJA_EXTENDS_RE.search(text):
            overridden_use_extends = False
        resolved_text = resolve_effective_jinja_template(text, inherited_texts.get(relative_path))
        effective_map[relative_path] = len(resolved_text.encode("utf-8"))

    effective_total = sum(effective_map.values())
    baseline_bytes: int | None = None
    delta_bytes: int | None = None
    effective_base = sum(inherited_bytes.values())
    if baseline_directory is not None and baseline_directory.is_dir():
        resolved_base = baseline_directory.expanduser().resolve()
        if (resolved_base / "prompts").is_dir():
            baseline_bytes = sum(
                len(path.read_text(encoding="utf-8", errors="replace").encode("utf-8"))
                for path in (resolved_base / "prompts").rglob("*.j2")
            )
            delta_bytes = total_bytes - baseline_bytes
        if resolved_base != resolved_dir:
            base_volume = measure_workflow_prompt_volume(
                resolved_base, max_line_chars=max_line_chars
            )
            raw_effective = base_volume.get("effective_total_bytes")
            if isinstance(raw_effective, int) and raw_effective > 0:
                effective_base = raw_effective
    return {
        "template_count": len(template_files),
        "total_bytes": total_bytes,
        "baseline_bytes": baseline_bytes,
        "delta_bytes": delta_bytes,
        "effective_total_bytes": effective_total,
        "effective_baseline_bytes": effective_base,
        "effective_delta_bytes": effective_total - effective_base,
        "overridden_templates_use_extends": overridden_use_extends,
        "long_lines": long_lines,
    }


def check_active_workflow_maturity_gate(
    workflow: RsiDefaultWorkflow,
    inner_snapshot: SessionSnapshot | None,
    inner_context: Mapping[str, object] | None,
    *,
    wake_reasons: Sequence[str] = (),
    feedback: str | None = None,
    evaluation_complete_and_accurate: bool = True,
) -> str | None:
    """Return a blocking error when a running inner workflow has 0 settled samples and no blocker."""
    if (
        inner_snapshot is None
        or not inner_snapshot.exists
        or inner_snapshot.state != "running"
        or not evaluation_complete_and_accurate
        or (feedback and feedback.strip())
    ):
        return None
    if workflow.checkpoint.cold_start_baseline:
        with suppress(FileNotFoundError):
            if workflow.exploration_pool.get(BASELINE_ID).status != "mature":
                return None
    if any(
        marker in reason.lower()
        for reason in wake_reasons
        for marker in MATURITY_BYPASS_WAKE_MARKERS
    ):
        return None
    if (
        inner_snapshot.failed_attempts > 0
        and inner_snapshot.experimenting_items == 0
        and inner_snapshot.queued_items == 0
    ):
        return None

    from ...subflows.supervision_subflow import evaluate_rsi_stage_machine

    stage_info = evaluate_rsi_stage_machine(
        workflow,
        inner_snapshot,
        dict(inner_context) if isinstance(inner_context, Mapping) else None,
    )
    raw_settled = stage_info.get("settled_on_active_workflow")
    if stage_info.get("anomalies") or (isinstance(raw_settled, int) and raw_settled >= 1):
        return None
    return (
        f"Active workflow on inner session `{inner_snapshot.session_name}` has 0 settled non-baseline "
        "nodes and zero physical blockers; submit `requires_workflow_change=False` and `action='observe'` "
        "until at least 1 inner node settles."
    )


def validate_upstream_host_gap(
    workflow: RsiDefaultWorkflow,
    gap: UpstreamHostGap,
) -> UpstreamHostGap:
    """Require `UpstreamHostGap.host_file_line` to reference a real host read-only file and line range."""
    raw_spec = gap.host_file_line.strip()
    raw_path_part, separator, raw_line_part = raw_spec.rpartition(":")
    line_match = LINE_RANGE_SUFFIX_RE.match(raw_line_part.strip()) if separator else None
    if not raw_path_part.strip() or line_match is None:
        raise ToolError(
            f"`upstream_host_gaps.host_file_line` ({raw_spec!r}) must specify `<host_file>:<line>`."
        )
    start_line = int(line_match.group(1))
    end_line = int(line_match.group(2)) if line_match.group(2) is not None else start_line
    if start_line < 1 or end_line < start_line:
        raise ToolError(f"Invalid line range in `host_file_line`: {raw_spec!r}.")

    package_root = Path(forersi.__file__).resolve().parent
    repository_root = package_root.parents[1]
    normalized_rel = raw_path_part.strip().replace("\\", "/").lstrip("./")
    stripped_pkg_rel = (
        normalized_rel.removeprefix("src/forersi/")
        if normalized_rel.startswith("src/forersi/")
        else normalized_rel.removeprefix("forersi/")
    )
    candidate_input = Path(raw_path_part.strip()).expanduser()
    candidates = (
        [candidate_input.resolve()]
        if candidate_input.is_absolute()
        else [
            (package_root / stripped_pkg_rel).resolve(),
            (repository_root / candidate_input).resolve(),
            (repository_root / "src" / candidate_input).resolve(),
        ]
    )
    resolved_host = next((candidate for candidate in candidates if candidate.is_file()), None)
    if resolved_host is None:
        raise ToolError(f"Host file in `host_file_line` does not exist: {raw_path_part.strip()!r}.")

    canonical_rel: str | None = None
    if resolved_host.is_relative_to(package_root):
        rel_pkg = resolved_host.relative_to(package_root).as_posix()
        if any(
            rel_pkg == prefix or rel_pkg.startswith(prefix) for prefix in HOST_IMMUTABLE_PREFIXES
        ):
            canonical_rel = f"src/forersi/{rel_pkg}"
    elif (repository_root / "terminal").is_dir() and resolved_host.is_relative_to(
        repository_root / "terminal"
    ):
        rel_term = resolved_host.relative_to(repository_root).as_posix()
        if not rel_term.startswith("terminal/vendor/"):
            canonical_rel = rel_term
    else:
        posix_resolved = resolved_host.as_posix()
        if "/src/forersi/" in posix_resolved:
            rel_pkg = posix_resolved.rsplit("/src/forersi/", 1)[1]
            if any(
                rel_pkg == prefix or rel_pkg.startswith(prefix)
                for prefix in HOST_IMMUTABLE_PREFIXES
            ):
                canonical_rel = f"src/forersi/{rel_pkg}"
        elif "/terminal/" in posix_resolved and "/terminal/vendor/" not in posix_resolved:
            canonical_rel = f"terminal/{posix_resolved.rsplit('/terminal/', 1)[1]}"
    if canonical_rel is None:
        raise ToolError(
            f"`host_file_line` `{raw_spec}` points to workflow-editable or external file `{resolved_host}`; "
            "fix workflow hooks/prompts directly in your candidate overlay."
        )

    total_lines = len(resolved_host.read_text(encoding="utf-8", errors="replace").splitlines())
    if end_line > max(1, total_lines):
        raise ToolError(
            f"Line {end_line} in `{raw_spec}` exceeds `{canonical_rel}` ({total_lines} lines)."
        )

    evidence_file = resolve_rsi_primary_path(workflow, gap.evidence_path)
    if (
        evidence_file is None
        or not evidence_file.is_file()
        or not filter_non_report_primary_paths([str(evidence_file)])
    ):
        raise ToolError(
            f"`upstream_host_gaps.evidence_path` (`{gap.evidence_path}`) must be an existing non-report primary file."
        )
    line_label = f"{start_line}-{end_line}" if end_line > start_line else f"{start_line}"
    return gap.model_copy(
        update={
            "host_file_line": f"{canonical_rel}:{line_label}",
            "evidence_path": str(evidence_file),
            "summary": gap.summary.strip(),
        }
    )


def resolve_rsi_primary_path(workflow: RsiDefaultWorkflow, raw_path: str) -> Path | None:
    """Resolve `raw_path` against active inner session, outer session, `output_directory`, or `cwd`."""
    cleaned = raw_path.strip()
    if not cleaned:
        return None
    candidate_input = Path(cleaned).expanduser()
    if candidate_input.is_absolute():
        resolved = candidate_input.resolve()
        return resolved if resolved.exists() else None
    bases: list[Path] = []
    if workflow.checkpoint.active_inner_session:
        with suppress(Exception):
            _, _, inner_dir = resolve_monitored_session_target(
                workflow.session_directory.parent,
                workflow.checkpoint.active_inner_session,
            )
            if inner_dir.is_dir():
                bases.append(inner_dir)
    bases.extend([workflow.session_directory, workflow.session_directory.parent, Path.cwd()])
    for base in bases:
        resolved = (base / candidate_input).resolve()
        if resolved.exists():
            return resolved
    return None


def require_verified_candidate_directory(
    workflow: RsiDefaultWorkflow,
    candidate_item: ExplorationItem,
    *,
    expected_deleted: Sequence[str | Path] = (),
) -> type[BaseWorkflow]:
    """Verify `candidate_item.code_workspace_path` loads cleanly and satisfies delta/prompt budgets."""
    candidate_id = candidate_item.exploration_id or ""
    if (
        not candidate_item.code_workspace_path
        or not Path(candidate_item.code_workspace_path).is_dir()
    ):
        raise ToolError(f"Candidate #{candidate_id} has no workflow directory on disk.")
    budget_base = workflow.baseline_workspace_path() or resolve_parent_workspace_path(
        workflow, candidate_item
    )
    try:
        return verify_workflow_directory(
            Path(candidate_item.code_workspace_path),
            expected_deleted_paths=expected_deleted,
            baseline_directory=budget_base,
            enforce_overlay_budget=(candidate_id != BASELINE_ID),
            enforce_j2_byte_budget=(not workflow.checkpoint.cold_start_baseline),
        )
    except Exception as error:
        raise ToolError(
            f"Candidate #{candidate_id} failed `verify_workflow_directory`: {error}"
        ) from error


def reset_candidate_overlay_to_parent(
    workflow: RsiDefaultWorkflow,
    candidate: ExplorationItem,
) -> None:
    """Hard-reset a bloated/misdirected candidate directory cleanly back to its parent baseline."""
    if not candidate.code_workspace_path:
        return
    candidate_directory = Path(candidate.code_workspace_path).expanduser().resolve()
    parent_base = resolve_parent_workspace_path(workflow, candidate)
    remove_directory_tree(candidate_directory, ignore_errors=True)
    if (
        parent_base is not None
        and parent_base.is_dir()
        and parent_base.resolve() != candidate_directory
    ):
        copy_workflow_tree(parent_base, candidate_directory)
    else:
        candidate_directory.mkdir(mode=0o700, parents=True, exist_ok=True)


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
        with suppress(FileNotFoundError):
            parent_item = workflow.exploration_pool.get(parent_id)
            if parent_item.code_workspace_path and Path(parent_item.code_workspace_path).is_dir():
                return Path(parent_item.code_workspace_path).resolve()
    return workflow.baseline_workspace_path() if item.exploration_id != BASELINE_ID else None


def scaffold_overlay_workflow_directory(
    destination_directory: Path,
    *,
    builtin_name: str,
    builtin_target: str,
    builtin_workflow_class: type[BaseWorkflow],
) -> None:
    """Scaffold a delta-only hot-switchable and standalone workflow directory (zero copied base files)."""
    prompts_root = destination_directory / "prompts"
    prompts_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    role_subdirs: list[str] = ["common"]
    for prompt_dir in getattr(builtin_workflow_class, "prompts_dirs", ()):
        if Path(prompt_dir).is_dir():
            for child in sorted(Path(prompt_dir).iterdir()):
                if (
                    child.is_dir()
                    and not child.name.startswith(".")
                    and child.name != "__pycache__"
                    and child.name not in role_subdirs
                ):
                    role_subdirs.append(child.name)
    if builtin_name in ("task-default", "task-inference"):
        for sidecar_sub in ("checker", "auditor"):
            if sidecar_sub not in role_subdirs:
                role_subdirs.append(sidecar_sub)
    for role_sub in role_subdirs:
        (prompts_root / role_sub).mkdir(mode=0o700, parents=True, exist_ok=True)

    module_path, _, base_cls_name = builtin_target.partition(":")
    module_path = module_path or builtin_workflow_class.__module__
    base_cls_name = base_cls_name or builtin_workflow_class.__name__
    sub_name = f"Evolved{base_cls_name}"
    source = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
        f'"""Delta-only runnable and hot-switchable workflow candidate derived from `{builtin_name}`."""\n\n'
        "from pathlib import Path\n"
        "from typing import ClassVar\n\n"
        f"from {module_path} import {base_cls_name}\n\n"
        f'__all__ = ["{sub_name}"]\n\n'
        "WORKFLOW_DIR = Path(__file__).resolve().parent\n\n\n"
        f"class {sub_name}({base_cls_name}):\n"
        f'    """Customize `{base_cls_name}` hooks, sibling modules, `prompts/`, and delta `knowledge_base/`."""\n\n'
        f'    workflow_name = "{builtin_name}"\n'
        "    prompts_dirs: ClassVar[tuple[Path, ...]] = (\n"
        '        WORKFLOW_DIR / "prompts",\n'
        f"        *{base_cls_name}.prompts_dirs,\n"
        "    )\n"
    )
    write_private_text(destination_directory / "workflow.py", source, newline="\n")
