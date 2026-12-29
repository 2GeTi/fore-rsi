# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pydantic stage/review schemas, deterministic stage validators, and path helpers for `forersi-maintain`.

Owns the structured MCP contracts and read/write validation gates across all three `Maintainer`
stages (`SCOPE_AND_DESIGN`, `IMPLEMENT_SLICE_AND_VERIFY`, `SETTLE_TURN`) and both blind `Checker`
passes (`Pass 1` technical review, `Pass 2` craft and verification verdict), keeping role agent
classes and candidate Git worktree creation cleanly separated in `tools.py`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import safe_expanduser
from forersi.workflow_runtimes.exploration_pool.operator_intent import operator_intent_file_path
from forersi.workflow_runtimes.handoffs.briefing import check_boundary_rotation_due
from forersi.workflow_runtimes.monitoring.budget_pacing import find_managed_inner_directories
from forersi.workflow_runtimes.monitoring.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.standards import resolve_principle_paths
from forersi.workflow_runtimes.types import RequiredText

from .worktree import (
    compute_candidate_change_ledger,
    discover_git_changed_paths,
    enforce_evolve_worktree_cleanliness,
    require_maintenance_candidate_item,
    resolve_git_repository_root,
    resolve_parent_worktree_path,
    resolve_worktree_base_revision,
)

if TYPE_CHECKING:
    from .tools import MaintainerAgent
    from .workflow import ForersiMaintainWorkflow

__all__ = [
    "BlindTechnicalReview",
    "CandidateRouteTradeoff",
    "CausalAndAssetAudit",
    "MaintenanceAction",
    "MaintenanceCheckDecision",
    "MaintenanceMode",
    "MaintenanceRejectionKind",
    "MaintenanceScope",
    "MaintenanceTurnDecision",
    "PlannedMaintenanceSlice",
    "ScopeAndDesignPlan",
    "SliceExecutionAction",
    "SliceExecutionReport",
    "build_maintain_shared_context",
    "clean_nonempty_texts",
    "commit_maintenance_turn",
    "resolve_paths",
    "validate_blind_technical_review",
    "validate_maintenance_check",
    "validate_scope_and_design_plan",
    "validate_slice_execution",
    "validate_stop_condition",
    "validate_zero_code_closure_disproof",
]

_LINE_RANGE_ANCHOR_RE = re.compile(r"^[Ll]?(\d+)(?:-[Ll]?(\d+))?$")
_NOOP_REPRO_COMMAND_RE = re.compile(
    r"^\s*(?:true|:|echo\b|printf\b|pwd\b|ls\b)(?:\s|$)",
    re.IGNORECASE,
)
_REMOTE_PR_COMMAND_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)"
    r"(?:git\s+(?:\S+\s+)*push\b"
    r"|gh\s+pr\s+(?:create|edit|merge|review|comment|close|reopen|ready)\b"
    r"|gh\s+api\b[^\n]*\s(?:-X|--method)\s*(?:POST|PUT|PATCH|DELETE)\b)",
    re.IGNORECASE,
)

type MaintenanceMode = Literal["evolve", "audit", "review_pr"]
type MaintenanceScope = Literal["small_local", "major_structural"]
type MaintenanceAction = Literal[
    "continue_iteration",
    "retire_candidate",
    "promote_candidate",
    "finish",
]
type SliceExecutionAction = Literal["next_slice", "ready_to_settle"]
type MaintenanceRejectionKind = Literal["premise_or_bloat", "local_defect"]


# ------------------------------------------------------------------
# Structured stage & blind-review Pydantic contracts
# ------------------------------------------------------------------


class CausalAndAssetAudit(BaseModel):
    """Hard causal check and maintenance-liability audit before creating worktree changes."""

    model_config = ConfigDict(extra="forbid")
    blocks_primary_failure_mode: bool
    upstream_dissolution_checked: bool
    zero_code_closure_viable: bool = False
    maintenance_liability_risk: RequiredText
    rationale: RequiredText = Field(
        description=(
            "Concise causal explanation of unmet user targets from `shared/operator_intent.md`, "
            "verified full-module/history facts versus open gaps, official idioms and principles "
            "applied, and why this design solves the root cause cleanly."
        )
    )


class CandidateRouteTradeoff(BaseModel):
    """Bidirectional benefit, drawback, failure boundary, and hedging design per candidate route."""

    model_config = ConfigDict(extra="forbid")
    route_name: RequiredText
    benefits: RequiredText
    inherent_drawbacks: RequiredText
    failure_boundary: RequiredText
    hedging_design: RequiredText


class PlannedMaintenanceSlice(BaseModel):
    """Frozen per-module slice contract with `<3s` fast probe and net diff direction."""

    model_config = ConfigDict(extra="forbid")
    slice_id: RequiredText
    target_modules: list[str] = Field(min_length=1)
    fast_probe_command: RequiredText
    expected_net_direction: Literal["net_subtraction", "bounded_addition", "neutral_refactor"]


class ScopeAndDesignPlan(BaseModel):
    """Stage-1 causal audit, primary archaeology, external refs, bidirectional tradeoffs, and frozen slices."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_scope_and_design_plan"
    mode: MaintenanceMode
    scope: MaintenanceScope = "major_structural"
    repository_root: RequiredText
    inspected_primary_paths: list[str] = Field(default_factory=list)
    causal_and_asset_audit: CausalAndAssetAudit
    historical_invariants: RequiredText
    symmetric_surfaces: list[str] = Field(default_factory=list)
    external_primary_references: list[str] = Field(default_factory=list)
    route_tradeoffs: list[CandidateRouteTradeoff] = Field(default_factory=list)
    readonly_prototype_path: str | None = None
    design_and_routes: RequiredText
    planned_slices: list[PlannedMaintenanceSlice] = Field(default_factory=list)
    superseded_paths_to_delete: list[str] = Field(default_factory=list)
    verification_plan: list[str] = Field(default_factory=list)
    requires_new_worktree_execution: bool = True


class SliceExecutionReport(BaseModel):
    """Stage-2 slice execution, `<3s` probe verification, or clean-boundary fresh-session relay."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_slice_execution"
    action: SliceExecutionAction = "ready_to_settle"
    candidate_id: RequiredText
    completed_slice_ids: list[str] = Field(default_factory=list)
    fast_probe_commands_executed: list[str] = Field(default_factory=list)
    touched_or_reviewed_files: list[str] = Field(default_factory=list)
    deleted_paths: list[str] = Field(default_factory=list)
    complete_modules_read: list[str] = Field(default_factory=list)
    commands_executed: list[str] = Field(default_factory=list)
    local_verification_passed: bool
    remote_pr_action_taken: str | None = None
    unresolved_defects: list[str] = Field(default_factory=list)
    zero_code_repro_command: str | None = None
    zero_code_disproof_log_evidence: str | None = None
    summary_of_evidence: RequiredText = Field(
        description=(
            "Concise summary of unmet user targets, verified slice outcomes and `<3s` real-data "
            "probe results across full modules/callers/rendered prompts/docs, and any open items."
        )
    )


class MaintenanceTurnDecision(BaseModel):
    """Stage-3 final settlement decision for this `Maintainer` cycle."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_maintenance_turn"
    action: MaintenanceAction
    candidate_id: str | None = None
    report_path: str | None = None
    analysis_summary: RequiredText = Field(
        description=(
            "Concise settlement summary covering unmet user criteria, verified full-module and "
            "bilingual-doc checks, applied principles, and any remaining follow-ups."
        )
    )
    experiment_summary: str | None = None
    confirmed_stop_condition: str | None = None
    finalize_session: bool = False


class BlindTechnicalReview(BaseModel):
    """Pass-1 zero-poisoning blind review: Pass-0 premise, 100% reconciliation, probe, and test subtraction."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_blind_technical_review"
    premise_and_scope_sound: bool
    zero_ceremony_ux: bool = True
    all_target_items_reconciled: bool = True
    tests_subtracted_cleanly: bool = True
    independent_reconstruction: RequiredText = Field(
        description=(
            "Explicitly state the governing review/code/doc principles applied, what changed "
            "across complete post-edit source modules plus upstream callers/downstream consumers "
            "and full rendered prompts/doc chapters (never from `git diff` hunks alone), and what "
            "your firsthand probe/log inspection verified."
        )
    )
    adversarial_probe_attempted: RequiredText
    complete_modules_read: list[str] = Field(default_factory=list)
    historical_and_symmetry_verified: bool
    blank_slate_and_agnostic_verified: bool
    blocking_defects: list[str] = Field(default_factory=list)
    followup_notes: list[str] = Field(default_factory=list)


class MaintenanceCheckDecision(BaseModel):
    """Pass-2 final blind verdict covering code quality, bilingual docs, local checks, and PR auth."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_maintenance_check"
    approved: bool
    checks_executed: list[str] = Field(default_factory=list)
    code_style_and_docs_clean: bool = True
    local_verification_passed: bool = True
    blocking_defects: list[str] = Field(default_factory=list)
    rejection_kind: MaintenanceRejectionKind | None = None
    followup_notes: list[str] = Field(default_factory=list)
    reason: RequiredText = Field(
        description=(
            "Explicitly cite the governing principles applied, the firsthand raw files and local "
            "verification outputs checked, and the concrete causal basis for approval or rejection."
        )
    )
    confirmed_stop_condition: str | None = None


# ------------------------------------------------------------------
# Stage 1–3 and blind Pass 1–2 deterministic validators
# ------------------------------------------------------------------


def _has_live_derived_candidates(workflow: ForersiMaintainWorkflow) -> bool:
    """Return `True` when any non-retired derived (`#1+`) worktree candidate exists in the pool."""
    return any(
        item.exploration_id != BASELINE_ID and item.status != "retired"
        for item in workflow.exploration_pool.list()
    )


def _is_evolve_enforced(
    workflow: ForersiMaintainWorkflow,
    *,
    plan_mode: MaintenanceMode | None = None,
) -> bool:
    """Return `True` whenever `evolve` gates must be enforced regardless of `plan.mode` claims."""
    effective_mode = plan_mode or workflow.checkpoint.active_mode
    return effective_mode == "evolve" or workflow.checkpoint.locked_mode == "evolve"


def validate_scope_and_design_plan(
    maintainer: MaintainerAgent,
    plan: ScopeAndDesignPlan,
    *,
    is_restored: bool = False,
) -> ScopeAndDesignPlan:
    """Verify Stage-1 causal audit, primary archaeology, bidirectional tradeoffs, and frozen slices.

    Called by `run_maintainer_graph_cycle` via `cycle.run_step` (and on crash-resume restore).
    Persists validated repo root, active mode/scope, external refs, and frozen slices into
    `workflow.checkpoint`; raises `ToolError` on missing primary paths, tradeoffs, slices, or
    mode self-downgrade attempts.
    """
    workflow = maintainer.workflow
    raw_repo_path = safe_expanduser(plan.repository_root)
    if raw_repo_path is None:
        raise ToolError(f"`repository_root` is not a valid path: `{plan.repository_root}`.")
    if is_restored and (raw_repo_path / ".git").exists():
        repository_root = raw_repo_path.resolve()
    else:
        repository_root = resolve_git_repository_root(raw_repo_path)

    cleaned_deletions = clean_nonempty_texts(plan.superseded_paths_to_delete)
    if plan.mode == "audit" and (
        plan.requires_new_worktree_execution or plan.planned_slices or cleaned_deletions
    ):
        raise ToolError(
            "Cannot declare `mode='audit'` when worktree execution, `planned_slices`, or "
            "`superseded_paths_to_delete` are present; declare `mode='evolve'` instead."
        )
    if not is_restored:
        locked = workflow.checkpoint.locked_mode
        if locked is not None and plan.mode != locked:
            raise ToolError(
                f"Maintenance mode is locked to `{locked}` for this session; `Maintainer` cannot "
                f"change `plan.mode` to `{plan.mode}`."
            )
        if plan.mode == "audit" and _has_live_derived_candidates(workflow):
            raise ToolError(
                "Cannot downgrade `plan.mode` to `audit` while derived `#1+` candidate worktrees "
                "exist in the pool."
            )

    workflow.checkpoint.repository_root = str(repository_root)
    workflow.checkpoint.active_mode = plan.mode
    workflow.checkpoint.active_scope = plan.scope

    cleaned_inspected = clean_nonempty_texts(plan.inspected_primary_paths)
    if not cleaned_inspected or not filter_non_report_primary_paths(cleaned_inspected):
        raise ToolError(
            "Inspect primary source modules, `git log -S/-L`, or raw transcripts in "
            "`inspected_primary_paths`."
        )
    cleaned_surfaces = clean_nonempty_texts(plan.symmetric_surfaces)
    if not cleaned_surfaces:
        raise ToolError("List affected symmetric sibling surfaces in `symmetric_surfaces`.")
    cleaned_verif = clean_nonempty_texts(plan.verification_plan)
    if not cleaned_verif:
        raise ToolError("Specify concrete local verification commands in `verification_plan`.")

    cleaned_ext_refs = clean_nonempty_texts(plan.external_primary_references)
    if (
        plan.scope == "major_structural"
        and plan.mode == "evolve"
        and not plan.causal_and_asset_audit.zero_code_closure_viable
    ):
        if not cleaned_ext_refs:
            raise ToolError(
                "Major structural changes require external primary specs/sources in "
                "`external_primary_references`."
            )
        if len(plan.route_tradeoffs) < 2:
            raise ToolError(
                "Major structural changes require >= 2 candidate routes in `route_tradeoffs`."
            )

    clean_proto: str | None = None
    if plan.readonly_prototype_path and plan.readonly_prototype_path.strip():
        proto = safe_expanduser(plan.readonly_prototype_path.strip())
        if proto is None:
            raise ToolError(
                f"`readonly_prototype_path` does not exist on disk: {plan.readonly_prototype_path}"
            )
        if not proto.is_absolute():
            proto = (workflow.session_directory / proto).resolve()
        if not proto.is_file():
            raise ToolError(f"`readonly_prototype_path` does not exist on disk: {proto}")
        clean_proto = str(proto.resolve())

    if plan.requires_new_worktree_execution and not plan.planned_slices:
        raise ToolError(
            "Freeze at least one `PlannedMaintenanceSlice` in `planned_slices` with target "
            "modules and `<3s` probe."
        )
    seen_ids: set[str] = set()
    for slice_item in plan.planned_slices:
        if slice_item.slice_id in seen_ids:
            raise ToolError(f"Duplicate slice_id `{slice_item.slice_id}` in `planned_slices`.")
        seen_ids.add(slice_item.slice_id)
        if _NOOP_REPRO_COMMAND_RE.search(slice_item.fast_probe_command):
            raise ToolError(
                f"Slice `{slice_item.slice_id}` `fast_probe_command` cannot be a trivial no-op."
            )

    has_mature_derived = any(
        item.exploration_id != BASELINE_ID and item.status == "mature"
        for item in workflow.exploration_pool.list()
    )
    if (
        not plan.requires_new_worktree_execution
        and not has_mature_derived
        and plan.mode not in ("audit", "review_pr")
    ):
        raise ToolError(
            "`requires_new_worktree_execution=False` in `evolve` mode requires a `'mature'` derived candidate."
        )

    workflow.checkpoint.external_primary_references = cleaned_ext_refs
    workflow.checkpoint.readonly_prototype_path = clean_proto
    workflow.checkpoint.planned_slices = [
        slice_item.model_dump(mode="json") for slice_item in plan.planned_slices
    ]
    if plan.mode == "evolve" and (plan.requires_new_worktree_execution or plan.planned_slices):
        workflow.checkpoint.locked_mode = "evolve"
    if not is_restored:
        workflow.checkpoint.completed_slice_ids = []
        workflow.save_checkpoint()
    return plan.model_copy(
        update={
            "repository_root": str(repository_root),
            "inspected_primary_paths": cleaned_inspected,
            "symmetric_surfaces": cleaned_surfaces,
            "external_primary_references": cleaned_ext_refs,
            "readonly_prototype_path": clean_proto,
            "verification_plan": cleaned_verif,
        }
    )


def validate_slice_execution(
    maintainer: MaintainerAgent,
    report: SliceExecutionReport,
) -> SliceExecutionReport:
    """Verify Stage-2 slice work, fast probes, clean-boundary relay gating, and worktree hygiene.

    Called by `run_maintainer_graph_cycle` on `submit_slice_execution`. Updates
    `checkpoint.completed_slice_ids`, enforces remote PR authorization and worktree hygiene, and
    raises `ToolError` if any frozen slice, probe, or zero-code disproof contract fails.
    """
    workflow = maintainer.workflow
    cid = report.candidate_id.strip().lstrip("#")
    if cid == BASELINE_ID:
        raise ToolError(
            "Allocate a dedicated candidate worktree `#1+` via `create_maintenance_candidate`."
        )
    cand = require_maintenance_candidate_item(workflow, cid)
    if not cand.code_workspace_path or not Path(cand.code_workspace_path).is_dir():
        raise ToolError(f"Candidate #{cid} worktree directory is missing on disk.")
    worktree_base = Path(cand.code_workspace_path).resolve()

    touched = resolve_paths(
        report.touched_or_reviewed_files,
        base_dir=worktree_base,
        must_exist=True,
        label="Touched/reviewed path",
    )
    deleted = clean_nonempty_texts(report.deleted_paths)
    if not touched and not deleted:
        raise ToolError("Record real files in `touched_or_reviewed_files` or `deleted_paths`.")
    modules = resolve_paths(
        report.complete_modules_read,
        base_dir=worktree_base,
        must_exist=True,
        label="Complete module read",
    )
    if not modules or not filter_non_report_primary_paths(modules):
        raise ToolError("Read complete modified/owning source modules in `complete_modules_read`.")
    commands = clean_nonempty_texts(report.commands_executed)
    if not commands:
        raise ToolError("Execute and record local verification commands in `commands_executed`.")
    probes = clean_nonempty_texts(report.fast_probe_commands_executed)
    defects = clean_nonempty_texts(report.unresolved_defects)

    unauthorized_remote = not workflow.checkpoint.allow_remote_pr_actions and (
        bool(report.remote_pr_action_taken)
        or any(_REMOTE_PR_COMMAND_RE.search(cmd) for cmd in commands)
    )
    if unauthorized_remote:
        raise ToolError(
            "Remote `git push` / `gh pr` actions are NOT authorized "
            "(`allow_remote_pr_actions=False`)."
        )

    planned_ids = [
        raw_id
        for entry in workflow.checkpoint.planned_slices
        if isinstance(entry, dict) and (raw_id := str(entry.get("slice_id") or "").strip())
    ]
    slices = clean_nonempty_texts(report.completed_slice_ids)
    unknown_slices = [sid for sid in slices if sid not in planned_ids]
    if planned_ids and unknown_slices:
        raise ToolError(
            f"Unknown `completed_slice_ids` {unknown_slices}; frozen slices are {planned_ids}."
        )
    merged_completed = list(dict.fromkeys([*workflow.checkpoint.completed_slice_ids, *slices]))
    remaining_slices = [sid for sid in planned_ids if sid not in merged_completed]
    active_mode = (
        maintainer.current_plan.mode
        if maintainer.current_plan is not None
        else workflow.checkpoint.active_mode
    )
    if active_mode == "audit":
        raise ToolError("Read-only `audit` mode cannot submit `#1+` worktree slice executions.")
    enforce_evolve = _is_evolve_enforced(workflow, plan_mode=active_mode)

    has_verified_probe = any(
        not _NOOP_REPRO_COMMAND_RE.search(cmd) and cmd in commands for cmd in probes
    )
    rotation_due = check_boundary_rotation_due(maintainer) is not None

    if report.action == "next_slice":
        if planned_ids and not remaining_slices:
            raise ToolError(
                "All frozen slices are complete; submit `action='ready_to_settle'` instead of `next_slice`."
            )
        if rotation_due:
            if defects or not has_verified_probe:
                raise ToolError(
                    "Context rotation is due on this session, so do not expand into untouched "
                    "slices while the active slice still has unresolved defects or lacks a passed "
                    "`<3s` `fast_probe_command`. Stabilize the current slice and pass its fast "
                    "probe first so the host can relay cleanly on the intact worktree."
                )
            if enforce_evolve:
                enforce_evolve_worktree_cleanliness(
                    worktree_base,
                    target_paths=touched or modules,
                    expected_deleted=deleted,
                    check_hygiene=True,
                    check_stray=True,
                )

    clean_repro = (
        report.zero_code_repro_command.strip()
        if report.zero_code_repro_command and report.zero_code_repro_command.strip()
        else None
    )
    clean_log = (
        report.zero_code_disproof_log_evidence.strip()
        if report.zero_code_disproof_log_evidence and report.zero_code_disproof_log_evidence.strip()
        else None
    )

    if enforce_evolve and report.action == "ready_to_settle":
        plan_deletions = (
            maintainer.current_plan.superseded_paths_to_delete
            if maintainer.current_plan is not None
            else ()
        )
        del_targets = [*plan_deletions, *deleted]
        enforce_evolve_worktree_cleanliness(
            worktree_base,
            target_paths=touched or modules,
            expected_deleted=del_targets,
            check_hygiene=not defects,
            check_stray=report.local_verification_passed,
        )
        _, _, ledger = compute_candidate_change_ledger(workflow, worktree_base, cand)
        claiming_zero_code = not ledger.has_code_or_doc_changes and bool(clean_repro or clean_log)
        if remaining_slices and report.local_verification_passed and not claiming_zero_code:
            raise ToolError(
                "Cannot mark `ready_to_settle` while frozen slices remain uncompleted: "
                f"{remaining_slices}."
            )
        if report.local_verification_passed and not defects and not ledger.has_code_or_doc_changes:
            disproof = validate_zero_code_closure_disproof(
                workflow,
                worktree_base=worktree_base,
                repro_command=clean_repro,
                disproof_log_evidence=clean_log,
                commands_executed=commands,
            )
            workflow.checkpoint.zero_code_disproofs[cid] = disproof
            clean_repro = disproof["repro_command"]
            clean_log = disproof["log_evidence"]
        elif ledger.has_code_or_doc_changes:
            workflow.checkpoint.zero_code_disproofs.pop(cid, None)

    workflow.checkpoint.completed_slice_ids = merged_completed
    workflow.save_checkpoint()
    maintainer.active_candidate_id = cid
    return report.model_copy(
        update={
            "candidate_id": cid,
            "completed_slice_ids": slices,
            "fast_probe_commands_executed": probes,
            "touched_or_reviewed_files": touched,
            "deleted_paths": deleted,
            "complete_modules_read": modules,
            "commands_executed": commands,
            "unresolved_defects": defects,
            "zero_code_repro_command": clean_repro,
            "zero_code_disproof_log_evidence": clean_log,
        }
    )


def commit_maintenance_turn(
    maintainer: MaintainerAgent,
    decision: MaintenanceTurnDecision,
) -> MaintenanceTurnDecision:
    """Validate final Stage-3 turn settlement before retiring or invoking blind `Checker`.

    Called by `run_maintainer_graph_cycle` on `submit_maintenance_turn`. Publishes optional
    deliverable reports, validates worktree cleanliness and stop conditions, updates active
    candidate bindings, and raises `ToolError` if promotion or finish invariants are unmet.
    """
    workflow = maintainer.workflow
    cid = (
        decision.candidate_id.strip().lstrip("#")
        if decision.candidate_id and decision.candidate_id.strip()
        else maintainer.active_candidate_id
    )
    if decision.action in ("retire_candidate", "promote_candidate"):
        if not cid or cid == BASELINE_ID:
            raise ToolError(f"`{decision.action}` requires a derived candidate `#1+`.")
        cand = require_maintenance_candidate_item(workflow, cid)
        if cand.status in ("mature", "retired"):
            raise ToolError(f"Candidate #{cid} is already settled ({cand.status}).")
        active_mode = (
            maintainer.current_plan.mode
            if maintainer.current_plan is not None
            else workflow.checkpoint.active_mode
        )
        if decision.action == "promote_candidate" and active_mode == "audit":
            raise ToolError(
                "Read-only `audit` mode cannot promote `#1+` candidate worktrees; use `mode='evolve'`."
            )
        if decision.action == "promote_candidate" and _is_evolve_enforced(
            workflow, plan_mode=active_mode
        ):
            latest_exec = maintainer.current_execution
            if latest_exec is not None and not latest_exec.local_verification_passed:
                raise ToolError(
                    "Cannot promote candidate in `evolve` mode while `local_verification_passed=False`."
                )
            if latest_exec is not None and latest_exec.unresolved_defects:
                raise ToolError(
                    "Cannot promote candidate while `unresolved_defects` remain: "
                    f"{latest_exec.unresolved_defects}"
                )
            if cand.code_workspace_path and Path(cand.code_workspace_path).is_dir():
                wt = Path(cand.code_workspace_path).resolve()
                plan_deletions = (
                    maintainer.current_plan.superseded_paths_to_delete
                    if maintainer.current_plan is not None
                    else ()
                )
                exec_deletions = latest_exec.deleted_paths if latest_exec is not None else ()
                del_targets = [*plan_deletions, *exec_deletions]
                enforce_evolve_worktree_cleanliness(
                    wt,
                    target_paths=(
                        latest_exec.touched_or_reviewed_files if latest_exec is not None else None
                    ),
                    expected_deleted=del_targets,
                )
                _, _, ledger = compute_candidate_change_ledger(workflow, wt, cand)
                if (
                    not ledger.has_code_or_doc_changes
                    and cid not in workflow.checkpoint.zero_code_disproofs
                ):
                    raise ToolError(
                        f"Candidate #{cid} has zero Git diff in `evolve` mode without a verified "
                        "zero-code disproof."
                    )
    elif decision.action == "finish":
        active_mode = (
            maintainer.current_plan.mode
            if maintainer.current_plan is not None
            else workflow.checkpoint.active_mode
        )
        mature_items = [
            item
            for item in workflow.exploration_pool.list()
            if item.exploration_id != BASELINE_ID and item.status == "mature"
        ]
        if not mature_items and active_mode not in ("audit", "review_pr"):
            raise ToolError("Promote at least one candidate to `mature` before calling `finish`.")
        if (
            active_mode in ("audit", "review_pr")
            and not mature_items
            and not (decision.report_path and decision.report_path.strip())
            and not workflow.published_maintainer_reports(maintainer)
        ):
            raise ToolError(
                f"In `{active_mode}` mode without a promoted candidate worktree, write your "
                "findings report on disk and pass `report_path` (for example `review_path`) when "
                "calling `finish` so blind `Checker` can verify it firsthand."
            )
        if mature_items:
            if cid:
                chosen = require_maintenance_candidate_item(workflow, cid)
                if chosen.exploration_id == BASELINE_ID or chosen.status != "mature":
                    cid = mature_items[-1].exploration_id
            else:
                cid = mature_items[-1].exploration_id
        else:
            cid = None

    clean_stop = validate_stop_condition(
        workflow,
        decision.confirmed_stop_condition,
        valid=decision.action in ("promote_candidate", "finish"),
    )
    published_report: str | None = None
    if decision.report_path and decision.report_path.strip():
        try:
            published_path = maintainer.reports.publish(
                Path(decision.report_path.strip()), maintainer.review_path
            )
        except (OSError, ValueError) as error:
            raise ToolError(str(error)) from error
        published_report = str(published_path)
        if published_path.name not in workflow.checkpoint.published_report_names:
            workflow.checkpoint.published_report_names.append(published_path.name)

    should_bind_active = bool(
        cid
        and (
            decision.action in ("retire_candidate", "promote_candidate")
            or (
                decision.action == "continue_iteration"
                and cid != BASELINE_ID
                and require_maintenance_candidate_item(workflow, cid).status
                not in ("mature", "retired")
            )
        )
    )

    if should_bind_active:
        maintainer.active_candidate_id = cid
        if decision.action == "continue_iteration":
            workflow.checkpoint.active_candidate_id = cid
        maintainer.sync_turn_active_work_bindings()

    return decision.model_copy(
        update={
            "candidate_id": cid,
            "report_path": published_report,
            "confirmed_stop_condition": clean_stop,
        }
    )


def validate_blind_technical_review(
    workflow: ForersiMaintainWorkflow,
    review: BlindTechnicalReview,
    *,
    base_directory: Path | None = None,
) -> BlindTechnicalReview:
    """Require blind Pass 1 to read complete modified/owning modules on disk."""
    verified = resolve_paths(
        review.complete_modules_read,
        base_dir=base_directory,
        must_exist=False,
    )
    if not verified or not filter_non_report_primary_paths(verified):
        raise ToolError(
            "Pass 1 requires reading actual worktree source modules, templates, or docs in "
            "`complete_modules_read`."
        )
    if (
        _is_evolve_enforced(workflow)
        and base_directory is not None
        and (base_directory / ".git").exists()
    ):
        base_rev = resolve_worktree_base_revision(workflow, base_directory)
        parent_wt = resolve_parent_worktree_path(workflow, base_directory)
        changed = {
            str(path.resolve())
            for path in discover_git_changed_paths(
                base_directory,
                git_base=base_rev,
                parent_directory=parent_wt,
            )
            if path.suffix in {".py", ".rs", ".j2", ".md"}
        }
        if changed and not (set(verified) & changed):
            raise ToolError(
                "`complete_modules_read` omits all modified files in the candidate diff "
                f"({sorted(changed)[:5]})."
            )
    return review.model_copy(
        update={
            "complete_modules_read": verified,
            "blocking_defects": clean_nonempty_texts(review.blocking_defects),
            "followup_notes": clean_nonempty_texts(review.followup_notes),
        }
    )


def validate_maintenance_check(
    workflow: ForersiMaintainWorkflow,
    decision: MaintenanceCheckDecision,
    *,
    pass1: BlindTechnicalReview | None = None,
    base_directory: Path | None = None,
    inspected_paths: Sequence[str] = (),
    is_zero_code_closure: bool = False,
) -> MaintenanceCheckDecision:
    """Enforce zero blocking defects, 100% reconciliation, clean tests, and `rejection_kind`."""
    checks = clean_nonempty_texts(decision.checks_executed)
    blocking = clean_nonempty_texts(decision.blocking_defects)
    followups = clean_nonempty_texts(decision.followup_notes)
    if decision.approved:
        enforce_wt = _is_evolve_enforced(workflow)
        failed: list[str] = []
        all_blocking = list(blocking)
        if pass1 is not None:
            extra_evolve_flags = (
                (
                    "zero_ceremony_ux",
                    "tests_subtracted_cleanly",
                    "historical_and_symmetry_verified",
                    "blank_slate_and_agnostic_verified",
                )
                if enforce_wt
                else ()
            )
            checks_flags = (
                "premise_and_scope_sound",
                "all_target_items_reconciled",
                *extra_evolve_flags,
            )
            failed.extend(f"{flag}=False" for flag in checks_flags if not getattr(pass1, flag))
            all_blocking.extend(pass1.blocking_defects)
        if enforce_wt:
            if not decision.code_style_and_docs_clean:
                failed.append("code_style_and_docs_clean=False")
            if not decision.local_verification_passed:
                failed.append("local_verification_passed=False")
            if is_zero_code_closure and not checks:
                raise ToolError(
                    "Approving a zero-code closure in `evolve` mode requires running reproduction "
                    "or log checks in `checks_executed`."
                )
        if failed or all_blocking:
            raise ToolError(
                "Cannot approve (`approved=True`) while failed checks or blocking defects exist "
                f"({failed}, {all_blocking})."
            )
        if enforce_wt and base_directory is not None:
            enforce_evolve_worktree_cleanliness(
                base_directory,
                target_paths=inspected_paths or None,
                expected_deleted=(),
            )
        rejection: MaintenanceRejectionKind | None = None
    elif pass1 is not None and any(
        not getattr(pass1, flag)
        for flag in (
            "premise_and_scope_sound",
            "zero_ceremony_ux",
            "blank_slate_and_agnostic_verified",
        )
    ):
        rejection = "premise_or_bloat"
    else:
        rejection = decision.rejection_kind or "local_defect"

    clean_stop = validate_stop_condition(
        workflow,
        decision.confirmed_stop_condition,
        valid=decision.approved,
    )
    return decision.model_copy(
        update={
            "checks_executed": checks,
            "blocking_defects": blocking,
            "rejection_kind": rejection,
            "followup_notes": followups,
            "reason": decision.reason.strip(),
            "confirmed_stop_condition": clean_stop,
        }
    )


def validate_zero_code_closure_disproof(
    workflow: ForersiMaintainWorkflow,
    *,
    worktree_base: Path,
    repro_command: str | None,
    disproof_log_evidence: str | None,
    commands_executed: list[str],
) -> dict[str, str | None]:
    """Require zero-diff `evolve` closures to attach a reproduced command or `<file>:<line>` primary disproof."""
    valid_repro: str | None = None
    if repro_command:
        if _NOOP_REPRO_COMMAND_RE.search(repro_command):
            raise ToolError(
                f"`zero_code_repro_command` ({repro_command!r}) cannot be a trivial shell no-op."
            )
        if not any(repro_command == cmd or repro_command in cmd for cmd in commands_executed):
            raise ToolError(
                f"`zero_code_repro_command` ({repro_command!r}) must appear in `commands_executed`."
            )
        valid_repro = repro_command

    valid_log: str | None = None
    if disproof_log_evidence:
        spec = disproof_log_evidence.strip()
        if ":" not in spec:
            raise ToolError(
                "`zero_code_disproof_log_evidence` must be `<existing_primary_file>:<line_or_timestamp>`."
            )
        resolved_ev: Path | None = None
        anchor = ""
        for idx, ch in enumerate(spec):
            if ch != ":" or (idx == 1 and spec[0].isalpha()):
                continue
            raw_path = spec[:idx].strip()
            cand_anchor = spec[idx + 1 :].strip()
            if not raw_path or not cand_anchor:
                continue
            cand_in = safe_expanduser(raw_path)
            if cand_in is None:
                continue
            if cand_in.is_absolute():
                roots = [cand_in.resolve()]
            else:
                roots = [
                    (worktree_base / cand_in).resolve(),
                    (workflow.session_directory / cand_in).resolve(),
                    *((ref.directory / cand_in).resolve() for ref in workflow.reference_sessions),
                ]
            found = next((candidate for candidate in roots if candidate.is_file()), None)
            if found is not None:
                resolved_ev = found
                anchor = cand_anchor
                break
        if (
            resolved_ev is None
            or not anchor
            or not filter_non_report_primary_paths([str(resolved_ev)])
        ):
            raise ToolError(
                "`zero_code_disproof_log_evidence` must point to an existing non-report primary file."
            )
        line_match = _LINE_RANGE_ANCHOR_RE.fullmatch(anchor)
        if line_match is not None:
            start_no = int(line_match.group(1))
            end_no = int(line_match.group(2)) if line_match.group(2) else start_no
            total_lines = max(
                1,
                len(resolved_ev.read_text(encoding="utf-8", errors="replace").splitlines()),
            )
            if start_no < 1 or end_no < start_no or end_no > total_lines:
                raise ToolError(
                    f"Line range `{anchor}` exceeds `{resolved_ev}` ({total_lines} lines)."
                )
        valid_log = f"{resolved_ev}:{anchor}"

    if valid_repro is None and valid_log is None:
        raise ToolError(
            "Zero-code closure in `evolve` mode requires `zero_code_repro_command` or primary "
            "`<file>:<line_or_timestamp>` evidence."
        )
    return {"repro_command": valid_repro, "log_evidence": valid_log}


# ------------------------------------------------------------------
# Pure context, stop-condition, path, and text helpers
# ------------------------------------------------------------------


def build_maintain_shared_context(
    workflow: ForersiMaintainWorkflow,
    base_dir: Path,
) -> tuple[Path, list[str], list[str]]:
    """Build `(intent_path, graduation_paths, principle_paths)` once for both `Maintainer` and `Checker`.

    Discovers `shared/upstream_graduation.md` on both referenced outer `rsi-default` sessions and
    any sibling managed inner sessions recorded in their checkpoint so L2 -> L3 graduation handoffs
    land cleanly regardless of which layer logged the upstream gap.
    """
    intent_path = operator_intent_file_path(workflow.session_directory)
    grad_paths: list[str] = []
    seen_grads: set[Path] = set()
    for ref in workflow.reference_sessions:
        candidate_roots = (ref.directory, *find_managed_inner_directories(ref.directory))
        for session_root in candidate_roots:
            grad_candidate = (session_root / "shared" / "upstream_graduation.md").resolve()
            if grad_candidate.is_file() and grad_candidate not in seen_grads:
                seen_grads.add(grad_candidate)
                grad_paths.append(str(grad_candidate))
            subworkflows_dir = session_root / "subworkflows"
            if subworkflows_dir.is_dir():
                for child_grad in sorted(subworkflows_dir.glob("*/shared/upstream_graduation.md")):
                    resolved_child = child_grad.resolve()
                    if resolved_child.is_file() and resolved_child not in seen_grads:
                        seen_grads.add(resolved_child)
                        grad_paths.append(str(resolved_child))
    principle_paths = [
        str(path)
        for path in resolve_principle_paths(
            ("code_style", "doc_style", "code_review", "ui_copy"),
            repository_root=base_dir,
        )
    ]
    return intent_path, grad_paths, principle_paths


def validate_stop_condition(
    workflow: ForersiMaintainWorkflow,
    raw_stop: str | None,
    *,
    valid: bool,
) -> str | None:
    """Validate optional `confirmed_stop_condition` against declared `stop_conditions`."""
    clean_stop = raw_stop.strip() if raw_stop and raw_stop.strip() else None
    if clean_stop is not None:
        if not valid:
            raise ToolError("`confirmed_stop_condition` may not be set for this action or state.")
        rev = workflow.task.current_task
        declared = rev.task_submission.constraints.stop_conditions if rev else ()
        if clean_stop not in declared:
            raise ToolError(f"`confirmed_stop_condition` {clean_stop!r} not in {list(declared)}.")
    return clean_stop


def resolve_paths(
    raw_paths: Sequence[str],
    *,
    base_dir: Path | None,
    must_exist: bool,
    label: str = "Path",
) -> list[str]:
    """Validate and resolve relative or absolute existing file paths against `base_dir`."""
    verified: list[str] = []
    for raw in clean_nonempty_texts(raw_paths):
        cand = safe_expanduser(raw)
        if cand is None:
            if must_exist:
                raise ToolError(f"{label} `{raw}` does not exist inside `{base_dir}`.")
            continue
        resolved = cand if (cand.is_absolute() or base_dir is None) else (base_dir / cand)
        if not resolved.exists():
            if must_exist:
                raise ToolError(f"{label} `{raw}` does not exist inside `{base_dir}`.")
            continue
        verified.append(str(resolved.resolve()))
    return verified


def clean_nonempty_texts(items: Sequence[str]) -> list[str]:
    """Strip whitespace and filter empty entries from string sequences."""
    return [item.strip() for item in items if item and item.strip()]
