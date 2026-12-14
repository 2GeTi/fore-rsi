# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""MCP staging tool and turn submission schema for `SidecarWatchdogWorkflow`'s `AuditorAgent`."""

from __future__ import annotations

import re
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
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from .agent import AuditorAgent

__all__ = [
    "MeasurementInvalidationSpec",
    "QueuedExperimentCancellationSpec",
    "WatchdogAction",
    "WatchdogAuditDecision",
    "commit_watchdog_audit",
    "stage_knowledge_intervention",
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


class WatchdogAuditDecision(BaseModel):
    """Submit this turn's watchdog oversight report, wakeup schedule, and optional intervention."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_watchdog_audit"

    action: WatchdogAction = Field(
        description=(
            "`'observe'` for a 1-turn observational review pulse (plus optional peer `nudges`); "
            "`'intervene'` whenever proposing staged `knowledge_base/` edits, measurement "
            "invalidations, queued experiment cancellations, quota/resource rebalancing, or "
            "stagnation `requested_directions` for blind `Checker` verification."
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
        description="Optional live `experiment_resources.units` map matching verified physical hardware.",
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
        int(it.exploration_id)
        for it in pool.list()
        if it.exploration_id is not None and it.exploration_id.isdigit()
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


def snapshot_target_knowledge(target_kb: Path, dest_kb: Path) -> None:
    """Copy `target_kb` into `dest_kb` if present and non-empty, else initialize empty indices."""
    has_entries = target_kb.is_dir() and any(target_kb.iterdir())
    if has_entries:
        copy_knowledge_tree(target_kb, dest_kb)
        try:
            validate_knowledge_tree(dest_kb, source="session")
        except ValueError:
            initialize_empty_knowledge_tree(dest_kb)
    else:
        initialize_empty_knowledge_tree(dest_kb)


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

    clean_directions = [d.strip() for d in decision.requested_directions if d and d.strip()]
    staged_cid = (decision.staged_knowledge_candidate_id or "").strip() or None
    has_rebalance = bool(
        decision.role_quotas
        or decision.role_allocations
        or decision.experiment_resource_units is not None
    )
    has_high_impact = bool(
        staged_cid
        or decision.invalidate_measurements
        or decision.cancel_queued_experiments
        or has_rebalance
        or clean_directions
    )

    if decision.action == "observe" and has_high_impact:
        raise ToolError(
            "High-impact mutations (`staged_knowledge_candidate_id`, `invalidate_measurements`, "
            "`cancel_queued_experiments`, quota/resource rebalancing, or `requested_directions`) "
            "require `action='intervene'` so independent `Checker` verifies them before commit."
        )
    if decision.action == "intervene" and not has_high_impact:
        raise ToolError(
            "`action='intervene'` requires at least one concrete intervention; use `action='observe'` "
            "for observational pulses and peer `nudges`."
        )

    if staged_cid is not None:
        if staged_cid == BASELINE_ID:
            raise ToolError("Pass a derived staged batch `#1+` to `staged_knowledge_candidate_id`.")
        try:
            cand = workflow.exploration_pool.get(staged_cid)
        except FileNotFoundError as error:
            raise ToolError(
                f"Staged knowledge batch #{staged_cid} does not exist; create it via `stage_knowledge_intervention`."
            ) from error
        staged_kb = workflow.item_knowledge_dir(cand)
        if staged_kb is None or not staged_kb.is_dir():
            raise ToolError(f"Staged batch #{staged_cid} has no `knowledge_base/` directory.")
        target_kb = (target_dir / KNOWLEDGE_BASE_DIR_NAME).resolve()
        compare_base: Path | None = (
            target_kb if target_kb.is_dir() and any(target_kb.iterdir()) else None
        )
        try:
            validate_knowledge_tree(staged_kb, source="session")
            diff = diff_knowledge_trees(compare_base, staged_kb)
        except ValueError as error:
            raise ToolError(f"Staged `knowledge_base/` validation failed: {error}") from error
        if not diff.has_changes:
            raise ToolError(
                f"Staged batch #{staged_cid} makes zero changes relative to `{target_kb}`; "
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
    for inv in decision.invalidate_measurements:
        cid = inv.exploration_item_id.strip().lstrip("#").strip()
        if not cid:
            raise ToolError("`invalidate_measurements.exploration_item_id` must not be empty.")
        if target_pool is not None:
            try:
                target_pool.get(cid)
            except FileNotFoundError as error:
                raise ToolError(
                    f"Exploration #{cid} does not exist in target ExplorationPool."
                ) from error
        normalized_invalidations.append(inv.model_copy(update={"exploration_item_id": cid}))

    if parent is None and (decision.cancel_queued_experiments or has_rebalance or clean_directions):
        raise ToolError(
            "Standalone `sidecar-watchdog` operates over saved/external session files and supports "
            "`staged_knowledge_candidate_id` and `invalidate_measurements`; live queue cancellation, "
            "quota rebalancing, and `requested_directions` require companion mode."
        )

    normalized_cancels: list[QueuedExperimentCancellationSpec] = []
    for cancel in decision.cancel_queued_experiments:
        cid = cancel.exploration_item_id.strip().lstrip("#").strip()
        if not cid or cid == BASELINE_ID:
            raise ToolError("Cannot cancel baseline `#0` from the experiment queue.")
        if target_pool is not None:
            try:
                item = target_pool.get(cid)
            except FileNotFoundError as error:
                raise ToolError(f"Exploration #{cid} does not exist in ExplorationPool.") from error
            if item.status != "queued_for_experiment":
                raise ToolError(
                    f"Exploration #{cid} has status {item.status!r}; only unstarted `'queued_for_experiment'` items can be cancelled."
                )
        normalized_cancels.append(cancel.model_copy(update={"exploration_item_id": cid}))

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
            "staged_knowledge_candidate_id": staged_cid,
            "invalidate_measurements": normalized_invalidations,
            "cancel_queued_experiments": normalized_cancels,
            "requested_directions": clean_directions,
        }
    )
