# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP staging tool and turn submission schema for `SidecarWatchdogWorkflow`'s `AuditorAgent`."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_BASE_DIR_NAME,
    validate_knowledge_tree,
)
from forersi.workflow_runtimes.knowledge_trees import (
    copy_knowledge_tree,
    diff_knowledge_trees,
    initialize_empty_knowledge_tree,
)
from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from .agent import AuditorAgent

__all__ = [
    "MeasurementInvalidationSpec",
    "QueuedExperimentCancellationSpec",
    "WatchdogAction",
    "WatchdogAuditDecision",
    "WatchdogDeepIssueExcavation",
    "WatchdogDynamicsDiagnosis",
    "WatchdogEvidenceAudit",
    "commit_watchdog_audit",
    "snapshot_target_knowledge",
    "stage_knowledge_intervention",
    "valid_target_knowledge_compare_base",
    "validate_watchdog_deep_issue_excavation",
    "validate_watchdog_dynamics_diagnosis",
    "validate_watchdog_evidence_audit",
]

SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
FORBIDDEN_NUDGE_PREFIXES = ("coordinator", "global/coordinator", "checkers/", "watchdogs/")

type WatchdogAction = Literal["observe", "intervene"]


class MeasurementInvalidationSpec(BaseModel):
    """Identify distorted measurements on an exploration node to downgrade to `status='failed'`."""

    model_config = ConfigDict(extra="forbid")

    exploration_item_id: RequiredText = Field(
        description="Target exploration `#ID` whose recorded measurements violated parity or truncated."
    )
    conditions: list[str] | None = Field(
        default=None,
        description="Optional subset of condition names to invalidate (omit to invalidate all conditions on the item).",
    )
    reason: RequiredText = Field(
        description="Primary artifact/log evidence proving truncation, wrong binary, or broken parity."
    )


class QueuedExperimentCancellationSpec(BaseModel):
    """Identify an unstarted `queued_for_experiment` item to retire from the pending queue."""

    model_config = ConfigDict(extra="forbid")

    exploration_item_id: RequiredText = Field(
        description="Unstarted `queued_for_experiment` `#ID` (never `#0` or an active running job)."
    )
    reason: RequiredText = Field(
        description="Concrete reason for retiring the queued item (duplicate collision, broken spec, or falsified premise)."
    )


class WatchdogEvidenceAudit(BaseModel):
    """Step-1 primary evidence audit across raw transcripts, evaluation harnesses, and measurement parity."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_watchdog_evidence_audit"

    inspected_paths: list[str] = Field(
        default_factory=list,
        description="Primary transcripts, `artifacts/`, `shared/` harnesses, `operator_intent.md`, or `lineage.sqlite3` paths inspected.",
    )
    evaluation_complete_and_accurate: bool = Field(
        description="True when `#0` and candidate evaluations satisfy 100% workload or deliverable completion parity without truncation or leakage."
    )
    inaccurate_node_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Exploration `#ID`s whose recorded `valid`/`reference` measurements or deliverable claims "
            "violated completion parity, truncated early, or leaked target data."
        ),
    )
    abandoned_fixable_failure_ids: list[str] = Field(
        default_factory=list,
        description="Exploration `#ID`s where fixable startup/script/environment failures were abandoned without repair and re-run.",
    )
    discovered_issues: list[str] = Field(
        default_factory=list,
        description="Every concrete evaluation, failure-handling, or operator-intent issue spotted in Step 1 (any entry triggers Step 3 deep excavation).",
    )
    evidence_summary: RequiredText = Field(
        description="Factual summary of primary transcript, artifact, and evaluation-parity findings."
    )


class WatchdogDynamicsDiagnosis(BaseModel):
    """Step-2 4-dimension research dynamics, synthesis, screening velocity, and resource/craft diagnosis."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_watchdog_dynamics_diagnosis"

    frontier_depth_and_plateau_diagnosis: RequiredText = Field(
        description="Whether branches make substantive jumps toward the task's true ceiling or spin in shallow local or cosmetic micro-tweaks."
    )
    unmerged_component_synthesis_diagnosis: RequiredText = Field(
        description="Whether distinct `mature` or `reference` leaders hold complementary wins that need immediate multi-parent synthesis."
    )
    screening_speed_and_relay_diagnosis: RequiredText = Field(
        description="Whether fast `shared/` pre-screens and two-step `adopted_conditions=[]` foundation relays are eliminating long unscreened stalls."
    )
    resource_quota_and_craft_diagnosis: RequiredText = Field(
        description="Execution-resource utilization (when configured) vs. role quotas, SSD headroom, duplicate queue items, `knowledge_base/` accuracy, and workspace/report code craft."
    )
    unmerged_leader_ids: list[str] = Field(
        default_factory=list,
        description="Distinct `mature` or `reference`-leading `#ID`s holding orthogonal unmerged wins.",
    )
    stagnating_in_shallow_tweaks: bool = Field(
        default=False,
        description="True when 3+ settled nodes cluster around minor variations without substantive frontier progress.",
    )
    discovered_issues: list[str] = Field(
        default_factory=list,
        description="Every concrete research-velocity, synthesis, resource, or code/report craft issue spotted in Step 2 (any entry triggers Step 3 deep excavation).",
    )


class WatchdogDeepIssueExcavation(BaseModel):
    """Step-3 deep excavation across untouched roles, earlier nodes, and `knowledge_base/` triggered whenever ANY issue is spotted."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_watchdog_deep_issue_excavation"

    additional_inspected_paths: list[str] = Field(
        default_factory=list,
        description="Additional untouched role transcripts, earlier node records, `shared/` scripts, or `knowledge_base/` files inspected.",
    )
    earlier_missed_issues: list[str] = Field(
        default_factory=list,
        description="Sibling or earlier-node defects uncovered by treating the initial finding as a canary.",
    )
    deeper_root_cause: RequiredText = Field(
        description="Underlying root cause explaining why the issue cluster, plateau, or unmerged gap occurred."
    )
    planned_actions: list[str] = Field(
        default_factory=list,
        description="Concrete peer `nudges`, `requested_directions`, `invalidate_measurements`, queue cancellations, quota updates, or `knowledge_base/` repairs to execute in Step 4.",
    )


class WatchdogAuditDecision(BaseModel):
    """Step-4 final watchdog oversight report, wakeup schedule, and concrete action/intervention submission."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_watchdog_audit"

    action: WatchdogAction = Field(
        description=(
            "`'observe'` to publish the review directly without waking `Checker` (including peer `nudges` "
            "and companion `requested_directions`); `'intervene'` whenever proposing staged `knowledge_base/` "
            "edits, measurement invalidations, queued experiment cancellations, or quota/resource rebalancing "
            "that require blind `Checker` verification."
        )
    )
    summary: RequiredText = Field(
        description="Concise 1–3 sentence factual summary of telemetry, progress rate, and actions taken."
    )
    nudges: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Optional direct peer guidance keyed by `<workgroup>/<agent>` (e.g. "
            "`'explorers/explorer-2'`, `'experimenters/experimenter-1'`; never Coordinator or Checker)."
        ),
    )
    staged_knowledge_candidate_id: str | None = Field(
        default=None,
        description=(
            "Staged batch `#ID` created via `stage_knowledge_intervention` whose `knowledge_base/` "
            "edits should be mirrored onto the target session after blind `Checker` approval."
        ),
    )
    invalidate_measurements: list[MeasurementInvalidationSpec] = Field(
        default_factory=list,
        description="Distorted measurements to downgrade via `ExplorationPool.invalidate_measurements`.",
    )
    cancel_queued_experiments: list[QueuedExperimentCancellationSpec] = Field(
        default_factory=list,
        description="Unstarted `queued_for_experiment` items to retire from the pending queue.",
    )
    role_quotas: dict[str, int | Literal["unlimited"]] | None = Field(
        default=None,
        description="Optional live quota scaling across `Explorer`, `Checker`, or `Experimenter`.",
    )
    role_allocations: dict[str, list[AgentAllocation]] | None = Field(
        default=None,
        description="Optional full model allocation rebalance across `Explorer`, `Checker`, or `Experimenter`.",
    )
    experiment_resource_units: dict[str, str] | None = Field(
        default=None,
        description="Optional live `experiment_resources.units` map matching verified execution resources.",
    )
    requested_directions: list[str] = Field(
        default_factory=list,
        description="High-leverage orthogonal or multi-parent synthesis directions to enqueue on stagnation.",
    )
    next_review_after_seconds: int | None = Field(
        default=None,
        ge=300,
        description=(
            "Optional fallback timer ceiling in seconds (>= 300); omit (`None`) to inherit the "
            "session's `watchdog_interval_seconds` (default 1800s). Event-driven milestone and "
            "anomaly wakeups fire automatically."
        ),
    )
    wake_after_settled_nodes: int | None = Field(
        default=4,
        ge=1,
        description="Optional number of newly settled candidate nodes (>= 1) triggering an earlier wakeup.",
    )


async def stage_knowledge_intervention(
    name: RequiredText,
    description: RequiredText,
    *,
    auditor: AuditorAgent,
) -> dict[str, object]:
    """Snapshot `<target_session>/knowledge_base/` into an isolated staged workspace for editing.

    Edit `.md` entries and `index.md` inside the returned `staged_knowledge_dir` (never directly
    inside `<target_session>/knowledge_base/`), then pass `staged_knowledge_candidate_id` to
    `submit_watchdog_audit(action='intervene', ...)` so blind `Checker` verifies the diff before
    atomic mirroring.
    """
    workflow = auditor.workflow
    revision = workflow.task.current_task
    if revision is None:
        raise ToolError("No active task revision exists yet.")
    target_dir = workflow.resolve_target_session_dir()
    if target_dir is None:
        raise ToolError("No target session directory is bound for knowledge staging.")
    try:
        validated = ExplorationSubmission(name=name, description=description)
    except ValidationError as error:
        raise ToolError(str(error)) from error

    slug = SLUG_CLEAN_RE.sub("-", name.lower()).strip("-")[:36].strip("-") or "kb-edit"
    target_kb = (target_dir / KNOWLEDGE_BASE_DIR_NAME).resolve()
    pool = workflow.exploration_pool
    auditor_model, _ = auditor.agent_runtime.model_selection()

    if pool.is_empty():
        base_ws = (workflow.workspaces_directory / f"{BASELINE_ID}-target-kb-snapshot").resolve()
        base_kb = base_ws / KNOWLEDGE_BASE_DIR_NAME
        snapshot_target_knowledge(target_kb, base_kb)
        pool.add(
            ExplorationItem(
                exploration_id=BASELINE_ID,
                name=f"Target `{target_dir.name}` knowledge baseline",
                description=f"Initial snapshot of `{target_kb}`.",
                status="mature",
                parent_exploration_ids=[],
                code_workspace_path=str(base_ws),
                workgroup_name=auditor.workgroup.workgroup_name,
                explorer_name=auditor.agent_name,
                explorer_model=auditor_model,
            ),
            task_revision_number=revision.revision_number,
        )

    existing_ids = [
        int(pool_item.exploration_id)
        for pool_item in pool.list()
        if pool_item.exploration_id is not None and pool_item.exploration_id.isdigit()
    ]
    next_id = str((max(existing_ids) + 1) if existing_ids else 1)
    ws_dir = (workflow.workspaces_directory / f"{next_id}-{slug}").resolve()
    staged_kb = ws_dir / KNOWLEDGE_BASE_DIR_NAME
    snapshot_target_knowledge(target_kb, staged_kb)

    parent_id = workflow.latest_mature_id() or BASELINE_ID
    created_id = pool.add(
        ExplorationItem(
            exploration_id=next_id,
            name=validated.name,
            description=validated.description,
            status="exploring",
            parent_exploration_ids=[parent_id],
            code_workspace_path=str(ws_dir),
            workgroup_name=auditor.workgroup.workgroup_name,
            explorer_name=auditor.agent_name,
            explorer_model=auditor_model,
        ),
        task_revision_number=revision.revision_number,
    )
    workflow.checkpoint.active_candidate_id = created_id
    workflow.save_checkpoint()
    return {
        "candidate_id": created_id,
        "staged_knowledge_dir": str(staged_kb),
        "target_knowledge_dir": str(target_kb),
    }


def valid_target_knowledge_compare_base(target_kb: Path) -> Path | None:
    """Return `target_kb` when non-empty and structurally valid, else `None` so repairs can diff cleanly."""
    if not target_kb.is_dir() or not any(target_kb.iterdir()):
        return None
    try:
        validate_knowledge_tree(target_kb, source="builtin")
    except ValueError:
        return None
    return target_kb


def snapshot_target_knowledge(target_kb: Path, dest_kb: Path) -> None:
    """Copy `target_kb` into `dest_kb` if present and non-empty, else initialize empty indices."""
    has_entries = target_kb.is_dir() and any(target_kb.iterdir())
    if has_entries:
        copy_knowledge_tree(target_kb, dest_kb)
        try:
            validate_knowledge_tree(dest_kb, source="session")
        except ValueError:
            shutil.rmtree(dest_kb, ignore_errors=True)
            initialize_empty_knowledge_tree(dest_kb)
    else:
        shutil.rmtree(dest_kb, ignore_errors=True)
        initialize_empty_knowledge_tree(dest_kb)


def resolve_existing_watchdog_paths(
    raw_paths: list[str],
    *,
    target_dir: Path | None = None,
) -> list[str]:
    """Return existing resolved disk paths from `raw_paths`."""
    verified_paths: list[str] = []
    for raw_path in raw_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        candidate_path = Path(cleaned).expanduser()
        if not candidate_path.is_absolute() and target_dir is not None:
            candidate_path = target_dir / candidate_path
        if candidate_path.exists():
            verified_paths.append(str(candidate_path.resolve()))
    return verified_paths


def normalize_watchdog_node_ids(raw_ids: list[str]) -> list[str]:
    """Normalize exploration `#ID` strings into deduplicated bare IDs."""
    normalized: list[str] = []
    for raw_id in raw_ids:
        cleaned = raw_id.strip().lstrip("#").strip()
        if cleaned and cleaned not in normalized:
            normalized.append(cleaned)
    return normalized


def validate_watchdog_evidence_audit(
    auditor: AuditorAgent,
    evidence: WatchdogEvidenceAudit,
    *,
    target_dir: Path,
    has_target_records: bool,
) -> WatchdogEvidenceAudit:
    """Require Step 1 to inspect real target-session files and ensure parity flags match `inaccurate_node_ids`."""
    _ = auditor
    verified_paths = resolve_existing_watchdog_paths(
        evidence.inspected_paths,
        target_dir=target_dir,
    )
    if has_target_records and not verified_paths:
        raise ToolError(
            "Target session records exist on disk, but `inspected_paths` contains no existing files; "
            "read primary transcripts, `artifacts/`, `shared/` harnesses, or `lineage.sqlite3` directly."
        )
    if verified_paths and not filter_non_report_primary_paths(verified_paths):
        raise ToolError(
            "`inspected_paths` lists only derived summary reports (`report.md`, `frontier_brief.md`, "
            "`record.md`, `experiment_report.md`, or `watchdog/` digests). Inspect underlying "
            "`runtime/harnesses/` transcripts, `lineage.sqlite3`, raw `artifacts/`, `shared/` "
            "harnesses, or candidate workspaces directly."
        )
    inaccurate_ids = normalize_watchdog_node_ids(evidence.inaccurate_node_ids)
    if inaccurate_ids and evidence.evaluation_complete_and_accurate:
        raise ToolError(
            "Set `evaluation_complete_and_accurate=False` whenever `inaccurate_node_ids` is non-empty."
        )
    abandoned_ids = normalize_watchdog_node_ids(evidence.abandoned_fixable_failure_ids)
    cleaned_issues = [
        issue.strip() for issue in evidence.discovered_issues if issue and issue.strip()
    ]
    return evidence.model_copy(
        update={
            "inspected_paths": verified_paths
            or [path.strip() for path in evidence.inspected_paths if path and path.strip()],
            "inaccurate_node_ids": inaccurate_ids,
            "abandoned_fixable_failure_ids": abandoned_ids,
            "discovered_issues": cleaned_issues,
        }
    )


def validate_watchdog_dynamics_diagnosis(
    auditor: AuditorAgent,
    diagnosis: WatchdogDynamicsDiagnosis,
) -> WatchdogDynamicsDiagnosis:
    """Normalize Step-2 `unmerged_leader_ids` and `discovered_issues`."""
    _ = auditor
    return diagnosis.model_copy(
        update={
            "unmerged_leader_ids": normalize_watchdog_node_ids(diagnosis.unmerged_leader_ids),
            "discovered_issues": [
                issue.strip() for issue in diagnosis.discovered_issues if issue and issue.strip()
            ],
        }
    )


def validate_watchdog_deep_issue_excavation(
    auditor: AuditorAgent,
    excavation: WatchdogDeepIssueExcavation,
    *,
    target_dir: Path,
    has_target_records: bool,
) -> WatchdogDeepIssueExcavation:
    """Require Step 3 to inspect untouched sibling records on disk and specify concrete Step-4 actions."""
    _ = auditor
    verified_paths = resolve_existing_watchdog_paths(
        excavation.additional_inspected_paths,
        target_dir=target_dir,
    )
    if has_target_records and not verified_paths:
        raise ToolError(
            "Step 3 deep excavation requires inspecting untouched role transcripts, earlier node records, "
            "`shared/` scripts, or `knowledge_base/` files on disk; list existing paths in `additional_inspected_paths`."
        )
    if verified_paths and not filter_non_report_primary_paths(verified_paths):
        raise ToolError(
            "`additional_inspected_paths` lists only derived summary reports; inspect untouched "
            "`runtime/harnesses/` transcripts, `shared/` scripts, raw `artifacts/`, candidate checkouts, "
            "or `knowledge_base/` entries directly."
        )
    cleaned_actions = [
        action.strip() for action in excavation.planned_actions if action and action.strip()
    ]
    if not cleaned_actions:
        raise ToolError(
            "List concrete `nudges`, `requested_directions`, or `intervene` repairs in `planned_actions`."
        )
    return excavation.model_copy(
        update={
            "additional_inspected_paths": verified_paths
            or [
                path.strip()
                for path in excavation.additional_inspected_paths
                if path and path.strip()
            ],
            "earlier_missed_issues": [
                issue.strip()
                for issue in excavation.earlier_missed_issues
                if issue and issue.strip()
            ],
            "planned_actions": cleaned_actions,
        }
    )


def commit_watchdog_audit(
    auditor: AuditorAgent,
    decision: WatchdogAuditDecision,
) -> WatchdogAuditDecision:
    """Deterministically validate `decision` against `action`, staged KB diffs, and target stores."""
    workflow = auditor.workflow
    auditor.last_validated_diff = None
    target_dir = workflow.resolve_target_session_dir()
    if target_dir is None:
        raise ToolError("Target session directory could not be resolved.")

    clean_nudges: dict[str, str] = {}
    for raw_target, raw_msg in decision.nudges.items():
        target = raw_target.strip()
        msg = raw_msg.strip()
        if not target or not msg:
            continue
        lowered = target.lower()
        if (
            lowered.startswith(FORBIDDEN_NUDGE_PREFIXES)
            or "/checker-" in lowered
            or lowered.startswith("checker-")
        ):
            raise ToolError(
                f"Watchdog nudges cannot target Coordinator, Checker, or Watchdog (`{target}`); "
                "address working teammates such as `explorers/explorer-1` or `experimenters/experimenter-1`."
            )
        clean_nudges[target] = msg

    clean_directions = [
        direction.strip()
        for direction in decision.requested_directions
        if direction and direction.strip()
    ]
    staged_candidate_id = (decision.staged_knowledge_candidate_id or "").strip() or None
    has_rebalance = bool(
        decision.role_quotas
        or decision.role_allocations
        or decision.experiment_resource_units is not None
    )
    has_destructive_mutation = bool(
        staged_candidate_id
        or decision.invalidate_measurements
        or decision.cancel_queued_experiments
        or has_rebalance
    )
    has_any_intervention = bool(has_destructive_mutation or clean_directions)

    if decision.action == "observe" and has_destructive_mutation:
        raise ToolError(
            "State-mutating interventions (`staged_knowledge_candidate_id`, "
            "`invalidate_measurements`, `cancel_queued_experiments`, or quota/resource "
            "rebalancing) require `action='intervene'` so independent `Checker` verifies them "
            "before commit. (`nudges` and `requested_directions` may be submitted directly on "
            "`action='observe'`.)"
        )
    if decision.action == "intervene" and not has_any_intervention:
        raise ToolError(
            "`action='intervene'` requires at least one concrete intervention; use `action='observe'` "
            "for reviews, peer `nudges`, and `requested_directions`."
        )

    if staged_candidate_id is not None:
        if staged_candidate_id == BASELINE_ID:
            raise ToolError("Pass a derived staged batch `#1+` to `staged_knowledge_candidate_id`.")
        try:
            staged_candidate = workflow.exploration_pool.get(staged_candidate_id)
        except FileNotFoundError as error:
            raise ToolError(
                f"Staged knowledge batch #{staged_candidate_id} does not exist; create it via `stage_knowledge_intervention`."
            ) from error
        staged_kb = workflow.item_knowledge_dir(staged_candidate)
        if staged_kb is None or not staged_kb.is_dir():
            raise ToolError(
                f"Staged batch #{staged_candidate_id} has no `knowledge_base/` directory."
            )
        target_kb = (target_dir / KNOWLEDGE_BASE_DIR_NAME).resolve()
        compare_base = valid_target_knowledge_compare_base(target_kb)
        try:
            validate_knowledge_tree(staged_kb, source="session")
            diff = diff_knowledge_trees(compare_base, staged_kb)
        except ValueError as error:
            raise ToolError(f"Staged `knowledge_base/` validation failed: {error}") from error
        if not diff.has_changes:
            raise ToolError(
                f"Staged batch #{staged_candidate_id} makes zero changes relative to `{target_kb}`; "
                "edit the staged `knowledge_base/` or omit `staged_knowledge_candidate_id`."
            )
        auditor.last_validated_diff = diff

    parent = workflow.attached_parent
    target_pool = (
        parent.exploration_pool
        if parent is not None
        else (
            ExplorationPool(target_dir, read_only=True)
            if (target_dir / "explorations" / "lineage.sqlite3").is_file()
            else None
        )
    )

    normalized_invalidations: list[MeasurementInvalidationSpec] = []
    for invalidation in decision.invalidate_measurements:
        item_id = invalidation.exploration_item_id.strip().lstrip("#").strip()
        if not item_id:
            raise ToolError("`invalidate_measurements.exploration_item_id` must not be empty.")
        if target_pool is not None:
            try:
                target_pool.get(item_id)
            except FileNotFoundError as error:
                raise ToolError(
                    f"Exploration #{item_id} does not exist in target ExplorationPool."
                ) from error
        normalized_invalidations.append(
            invalidation.model_copy(update={"exploration_item_id": item_id})
        )

    if auditor.current_evidence is not None and auditor.current_evidence.inaccurate_node_ids:
        required_invalidation_ids: list[str] = []
        for node_id in auditor.current_evidence.inaccurate_node_ids:
            if target_pool is None:
                required_invalidation_ids.append(node_id)
                continue
            try:
                target_item = target_pool.get(node_id)
            except FileNotFoundError:
                continue
            if any(
                measurement.status in ("valid", "reference")
                for measurement in target_item.measurements
            ):
                required_invalidation_ids.append(node_id)
        invalidated_ids = {
            invalidation.exploration_item_id for invalidation in normalized_invalidations
        }
        missing_invalidations = [
            node_id for node_id in required_invalidation_ids if node_id not in invalidated_ids
        ]
        if required_invalidation_ids and (decision.action != "intervene" or missing_invalidations):
            targets = missing_invalidations or required_invalidation_ids
            raise ToolError(
                "Step-1 `inaccurate_node_ids` identified distorted active measurements on "
                f"{targets!r}; submit `action='intervene'` with "
                f"`invalidate_measurements` covering {targets!r}."
            )

    if (
        parent is not None
        and decision.action == "observe"
        and not clean_nudges
        and not clean_directions
    ):
        has_actionable_findings = bool(
            (
                auditor.current_evidence is not None
                and (
                    auditor.current_evidence.inaccurate_node_ids
                    or auditor.current_evidence.abandoned_fixable_failure_ids
                    or auditor.current_evidence.discovered_issues
                )
            )
            or (
                auditor.current_diagnosis is not None
                and (
                    auditor.current_diagnosis.unmerged_leader_ids
                    or auditor.current_diagnosis.stagnating_in_shallow_tweaks
                    or auditor.current_diagnosis.discovered_issues
                )
            )
        )
        if has_actionable_findings:
            raise ToolError(
                "Steps 1–3 diagnosed concrete issues, unmerged leaders, or shallow-tweak stagnation, "
                "so an empty `action='observe'` (zero `nudges` and zero `requested_directions`) is rejected; "
                "supply targeted `nudges` / `requested_directions` or submit `action='intervene'`."
            )

    if parent is None and (decision.cancel_queued_experiments or has_rebalance or clean_directions):
        raise ToolError(
            "Standalone `sidecar-watchdog` operates over saved/external session files and supports "
            "`staged_knowledge_candidate_id` and `invalidate_measurements`; live queue cancellation, "
            "quota rebalancing, and `requested_directions` require companion mode."
        )

    normalized_cancels: list[QueuedExperimentCancellationSpec] = []
    for cancel in decision.cancel_queued_experiments:
        item_id = cancel.exploration_item_id.strip().lstrip("#").strip()
        if not item_id or item_id == BASELINE_ID:
            raise ToolError("Cannot cancel baseline `#0` from the experiment queue.")
        if target_pool is not None:
            try:
                item = target_pool.get(item_id)
            except FileNotFoundError as error:
                raise ToolError(
                    f"Exploration #{item_id} does not exist in ExplorationPool."
                ) from error
            if item.status != "queued_for_experiment":
                raise ToolError(
                    f"Exploration #{item_id} has status {item.status!r}; only unstarted `'queued_for_experiment'` items can be cancelled."
                )
        normalized_cancels.append(cancel.model_copy(update={"exploration_item_id": item_id}))

    if parent is not None and has_rebalance:
        validator = getattr(parent, "validate_watchdog_rebalance_inputs", None)
        if callable(validator):
            try:
                validator(
                    role_quotas=decision.role_quotas,
                    role_allocations=decision.role_allocations,
                    experiment_resource_units=decision.experiment_resource_units,
                )
            except ValueError as error:
                raise ToolError(str(error)) from error

    draft_path = auditor.current_draft_report_path
    if draft_path is not None and (not draft_path.is_file() or draft_path.stat().st_size == 0):
        draft_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(
            draft_path,
            f"# Watchdog Review #{auditor.review_number}\n\n{decision.summary}\n",
        )

    return decision.model_copy(
        update={
            "nudges": clean_nudges,
            "staged_knowledge_candidate_id": staged_candidate_id,
            "invalidate_measurements": normalized_invalidations,
            "cancel_queued_experiments": normalized_cancels,
            "requested_directions": clean_directions,
        }
    )
