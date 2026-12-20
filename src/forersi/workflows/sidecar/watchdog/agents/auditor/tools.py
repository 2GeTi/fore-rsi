# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-step turn submission schema and validators for `SidecarWatchdogWorkflow`'s `AuditorAgent`."""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, Field

from forersi.agent_runtimes.saved_transcript import discover_saved_members
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.exploration_pool import ExplorationPool
from forersi.workflow_runtimes.knowledge_base import validate_knowledge_tree
from forersi.workflow_runtimes.session_monitor import filter_non_report_primary_paths
from forersi.workflow_runtimes.task import TASK_DIR_NAME, Task
from forersi.workflow_runtimes.types import RequiredText

from .staging import StagedDiffSummary, collect_staged_changes, resolve_watchdog_path

if TYPE_CHECKING:
    from .agent import AuditorAgent

__all__ = [
    "MatureNodeDemotionSpec",
    "MeasurementInvalidationSpec",
    "QueuedExperimentCancellationSpec",
    "WatchdogAuditDecision",
    "commit_watchdog_audit",
    "discover_workgroup_nudge_members",
    "is_urgent_watchdog_incident",
    "resolve_existing_watchdog_paths",
    "session_role_quotas",
    "validate_staged_knowledge_tree",
]

FORBIDDEN_NUDGE_PREFIXES = (
    "coordinator",
    "supervisor",
    "global/",
    "checkers/",
    "watchdogs/",
    "auditors/",
)
URGENT_INCIDENT_MARKERS = (
    "fast_crash",
    "cleanup_pending",
    "time-weighted multi-unit utilization",
    "stall horizon",
    "hardware",
    "experiment_blocker",
    "execution slots remained idle",
    "process_tree_stall",
)

type WatchdogAction = Literal["observe", "intervene"]


class MeasurementInvalidationSpec(BaseModel):
    """Identify distorted measurements on an exploration node to downgrade to `status='failed'`."""

    model_config = ConfigDict(extra="forbid")
    exploration_item_id: RequiredText = Field(description="Target exploration `#ID` to invalidate.")
    conditions: list[str] | None = Field(default=None, description="Optional subset of conditions.")
    reason: RequiredText = Field(description="Primary artifact/log evidence of measurement fault.")


class MatureNodeDemotionSpec(BaseModel):
    """Identify a tainted non-`#0` `'mature'` node to demote to `'retired'`."""

    model_config = ConfigDict(extra="forbid")
    exploration_item_id: RequiredText = Field(description="Non-`#0` `'mature'` `#ID` to demote.")
    reason: RequiredText = Field(description="Primary evidence justifying demotion to `'retired'`.")


class QueuedExperimentCancellationSpec(BaseModel):
    """Identify an unstarted `queued_for_experiment` item to retire from the pending queue."""

    model_config = ConfigDict(extra="forbid")
    exploration_item_id: RequiredText = Field(
        description="Unstarted `queued_for_experiment` `#ID`."
    )
    reason: RequiredText = Field(description="Concrete reason for retiring the queued item.")


class WatchdogAuditDecision(BaseModel):
    """Single-step Watchdog primary-evidence check, wakeup schedule, and staged/live action submission."""

    model_config = ConfigDict(extra="forbid")
    tool_name: ClassVar[str] = "submit_watchdog_audit"

    action: WatchdogAction
    inspected_paths: list[str] = Field(default_factory=list)
    summary: RequiredText
    nudges: dict[str, str] = Field(default_factory=dict)
    modified_paths: list[str] = Field(default_factory=list)
    invalidate_measurements: list[MeasurementInvalidationSpec] = Field(default_factory=list)
    demote_mature_nodes: list[MatureNodeDemotionSpec] = Field(default_factory=list)
    cancel_queued_experiments: list[QueuedExperimentCancellationSpec] = Field(default_factory=list)
    role_quotas: dict[str, int | Literal["unlimited"]] | None = None
    role_allocations: dict[str, list[AgentAllocation]] | None = None
    experiment_resource_units: dict[str, str] | None = None
    requested_directions: list[str] = Field(default_factory=list)
    next_review_after_seconds: int | None = Field(default=None, ge=300)
    wake_after_settled_nodes: int | None = Field(default=4, ge=1)


def is_urgent_watchdog_incident(wake_reasons: Sequence[str]) -> bool:
    """Return `True` only for real crash/stall/hardware/utilization emergencies (never plateaus)."""
    return any(
        marker in reason.lower() for reason in wake_reasons for marker in URGENT_INCIDENT_MARKERS
    )


def commit_watchdog_audit(
    auditor: AuditorAgent,
    decision: WatchdogAuditDecision,
    *,
    has_target_records: bool = False,
) -> WatchdogAuditDecision:
    """Validate `decision` against primary file reads, staged diffs, single-owner scope, nudges, and stores."""
    workflow = auditor.workflow
    target_dir = workflow.resolve_target_session_dir()
    if target_dir is None:
        raise ToolError("Target session directory could not be resolved.")

    verified_paths = resolve_existing_watchdog_paths(
        decision.inspected_paths, target_dir=target_dir
    )
    if has_target_records and not verified_paths:
        raise ToolError(
            "Target session records exist on disk, but `inspected_paths` contains no existing files; "
            "read primary transcripts, `artifacts/`, `shared/` harnesses, or `lineage.sqlite3` directly."
        )
    if (decision.inspected_paths or verified_paths) and (
        not verified_paths or not filter_non_report_primary_paths(verified_paths)
    ):
        raise ToolError(
            "`inspected_paths` must include existing primary sources (`runtime/harnesses/` transcripts, "
            "`lineage.sqlite3`, raw `artifacts/`, `shared/` harnesses, or candidate workspaces), "
            "never derived summary reports (`report.md`, `frontier_brief.md`, `record.md`, or `watchdog/`) alone."
        )

    reject_disallowed_declared_paths(
        decision.modified_paths,
        target_dir=target_dir,
        staging_root=auditor.current_staging.staging_root if auditor.current_staging else None,
    )
    staged_diff = (
        collect_staged_changes(auditor.current_staging)
        if auditor.current_staging is not None
        else StagedDiffSummary()
    )
    if decision.modified_paths and not staged_diff.has_changes:
        raise ToolError(
            "Listed `modified_paths` were not changed inside `<staging_root>/{shared,knowledge_base}/`; "
            "stage file edits inside `<staging_root>` or clear `modified_paths`."
        )
    cleaned_modified_paths = list(staged_diff.all_relative_paths)
    clean_nudges = normalize_watchdog_nudges(auditor, decision.nudges, target_dir)
    clean_directions = [d.strip() for d in decision.requested_directions if d and d.strip()]
    has_rebalance = bool(
        decision.role_quotas
        or decision.role_allocations
        or decision.experiment_resource_units is not None
    )
    has_state_mutation = bool(
        cleaned_modified_paths
        or decision.invalidate_measurements
        or decision.demote_mature_nodes
        or decision.cancel_queued_experiments
        or has_rebalance
    )
    if decision.action == "observe" and has_state_mutation:
        raise ToolError(
            "Staged file edits and pool/quota mutations require `action='intervene'` so blind `Checker` "
            "verifies them before commit (`nudges` and `requested_directions` work on `action='observe'`)."
        )
    if decision.action == "intervene" and not (has_state_mutation or clean_directions):
        raise ToolError(
            "`action='intervene'` requires at least one staged edit, pool/quota mutation, or "
            "`requested_directions` entry; use `action='observe'` for reviews and `nudges`."
        )

    if (
        staged_diff.touches_knowledge_base
        and auditor.current_staging is not None
        and any(auditor.current_staging.knowledge_base_dir.rglob("*"))
    ):
        validate_staged_knowledge_tree(auditor.current_staging.knowledge_base_dir)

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
    normalized_inv, normalized_dem, normalized_can = validate_watchdog_pool_mutations(
        decision, target_pool
    )

    if parent is None and (decision.cancel_queued_experiments or has_rebalance or clean_directions):
        raise ToolError(
            "Standalone `sidecar-watchdog` supports staged `shared/` & `knowledge_base/` edits, "
            "`invalidate_measurements`, `demote_mature_nodes`, and `nudges`; live queue/quota actions "
            "and `requested_directions` require attached subworkflow mode."
        )
    if parent is not None:
        if decision.cancel_queued_experiments and getattr(parent, "experiments", None) is None:
            raise ToolError("Attached parent workflow does not manage an `experiments` queue.")
        if clean_directions and getattr(parent, "exploration", None) is None:
            raise ToolError("Attached parent workflow does not manage an `exploration` queue.")
        if has_rebalance:
            if not callable(getattr(parent, "apply_watchdog_rebalance", None)):
                raise ToolError("Attached parent workflow does not support live quota rebalancing.")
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
            draft_path, f"# Watchdog Review #{auditor.review_number}\n\n{decision.summary}\n"
        )

    return decision.model_copy(
        update={
            "inspected_paths": verified_paths,
            "nudges": clean_nudges,
            "modified_paths": cleaned_modified_paths,
            "invalidate_measurements": normalized_inv,
            "demote_mature_nodes": normalized_dem,
            "cancel_queued_experiments": normalized_can,
            "requested_directions": clean_directions,
        }
    )


def validate_staged_knowledge_tree(knowledge_base_directory: Path) -> None:
    """Validate structural `index.md` and article schema parity on a staged `knowledge_base/`."""
    resolved = knowledge_base_directory.expanduser().resolve()
    if not resolved.is_dir():
        raise ToolError(f"`knowledge_base/` directory does not exist: {resolved}")
    try:
        validate_knowledge_tree(resolved, source="session")
    except ValueError as error:
        raise ToolError(f"`knowledge_base/` validation failed at `{resolved}`: {error}") from error


def reject_disallowed_declared_paths(
    raw_paths: Sequence[str],
    *,
    target_dir: Path | None = None,
    staging_root: Path | None = None,
) -> None:
    """Reject `.workflow-switch` (Workflow-layer owned) and `workspaces/` (working-role owned) edits."""
    resolved_bases = tuple(
        base.expanduser().resolve() for base in (staging_root, target_dir) if base is not None
    )
    for raw_path in raw_paths:
        normalized = raw_path.strip().replace("\\", "/")
        if not normalized:
            continue
        if ".workflow-switch" in normalized:
            raise ToolError(
                "Watchdog does not write `runtime/.workflow-switch`: Workflow-layer `rsi-default` "
                "exclusively owns workflow code changes and live switches."
            )
        candidate = Path(normalized)
        rel_parts: tuple[str, ...] = candidate.parts
        if candidate.is_absolute() and resolved_bases:
            resolved_candidate = candidate.expanduser().resolve()
            for base in resolved_bases:
                if resolved_candidate.is_relative_to(base):
                    rel_parts = resolved_candidate.relative_to(base).parts
                    break
        if "workspaces" in rel_parts:
            raise ToolError(
                f"Watchdog cannot edit candidate workspace `{raw_path}` directly; steer working roles via `nudges`."
            )


def normalize_watchdog_nudges(
    auditor: AuditorAgent,
    raw_nudges: dict[str, str],
    target_dir: Path,
) -> dict[str, str]:
    """Validate `<workgroup>/<agent>` nudge recipients and expand `<workgroup>/*` onto concrete members."""
    valid_workgroups = allowed_nudge_workgroups(auditor, target_dir)
    workgroups_by_lower = {name.lower(): name for name in valid_workgroups}
    members_by_workgroup = {
        name: discover_workgroup_nudge_members(auditor, target_dir, name)
        for name in sorted(valid_workgroups)
    }
    clean_nudges: dict[str, str] = {}
    for raw_target, raw_message in raw_nudges.items():
        target = raw_target.strip().strip("'\"`").strip()
        message = raw_message.strip()
        if not target or not message:
            continue
        lowered = target.lower()
        if (
            lowered.startswith(FORBIDDEN_NUDGE_PREFIXES)
            or lowered in ("checker", "checkers", "watchdog", "watchdogs", "auditor", "auditors")
            or "/checker-" in lowered
            or "/auditor-" in lowered
            or lowered.startswith(("checker-", "auditor-", "watchdog-"))
        ):
            raise ToolError(
                f"Watchdog nudges cannot target Coordinator, Checker, or Watchdog (`{target}`); "
                "target working teammates such as `explorers/explorer-1` or `experimenters/experimenter-1`."
            )
        if "/" in target:
            raw_workgroup, raw_member = target.split("/", 1)
            canonical_workgroup = workgroups_by_lower.get(raw_workgroup.strip().lower())
            member_token = raw_member.strip()
            if not canonical_workgroup or not member_token:
                raise ToolError(
                    f"Unknown Watchdog nudge workgroup in `{target}`; expected `<workgroup>/<agent>` under {sorted(valid_workgroups)}."
                )
            workgroup_name, member_name = canonical_workgroup, member_token
        elif lowered in workgroups_by_lower:
            workgroup_name, member_name = workgroups_by_lower[lowered], "*"
        elif lowered == "experimenter" and "experimenters" in valid_workgroups:
            workgroup_name, member_name = "experimenters", "*"
        elif lowered == "explorer" and "explorers" in valid_workgroups:
            workgroup_name, member_name = "explorers", "*"
        else:
            matches = [
                member
                for group_members in members_by_workgroup.values()
                for member in group_members
                if member.split("/", 1)[1].lower() == lowered
            ]
            if len(matches) != 1:
                raise ToolError(
                    f"Unknown Watchdog nudge target `{target}`; expected `<workgroup>/<agent>` under {sorted(valid_workgroups)}."
                )
            workgroup_name, member_name = matches[0].split("/", 1)
        available_members = members_by_workgroup.get(workgroup_name, [])
        if member_name == "*":
            if not available_members:
                raise ToolError(
                    f"Workgroup `{workgroup_name}` has zero active or saved members on target session; check `live_agents` or rebalance quota via `action='intervene'`."
                )
            expanded_targets = available_members
        else:
            members_by_lower = {
                member.split("/", 1)[1].lower(): member for member in available_members
            }
            expanded_targets = [
                members_by_lower.get(member_name.lower(), f"{workgroup_name}/{member_name}")
            ]
        for canonical_target in expanded_targets:
            clean_nudges[canonical_target] = (
                f"{clean_nudges[canonical_target]}\n\n{message}"
                if canonical_target in clean_nudges
                else message
            )
    return clean_nudges


def check_pool_target_id(
    target_pool: ExplorationPool | None,
    raw_id: str,
    *,
    forbid_baseline: bool = False,
    required_status: str | None = None,
) -> str:
    """Normalize `#ID` and verify existence and optional status in `target_pool`."""
    item_id = raw_id.strip().lstrip("#").strip()
    if not item_id or (forbid_baseline and item_id == BASELINE_ID):
        raise ToolError(
            f"Invalid exploration item ID {raw_id!r} (baseline `#0` cannot be demoted or cancelled)."
        )
    if target_pool is not None:
        try:
            item = target_pool.get(item_id)
        except FileNotFoundError as error:
            raise ToolError(
                f"Exploration #{item_id} does not exist in target ExplorationPool."
            ) from error
        if required_status is not None and item.status != required_status:
            raise ToolError(
                f"Exploration #{item_id} has status {item.status!r}; expected {required_status!r}."
            )
    return item_id


def validate_watchdog_pool_mutations(
    decision: WatchdogAuditDecision,
    target_pool: ExplorationPool | None,
) -> tuple[
    list[MeasurementInvalidationSpec],
    list[MatureNodeDemotionSpec],
    list[QueuedExperimentCancellationSpec],
]:
    """Validate and normalize measurement invalidations, mature demotions, and queue cancellations."""

    def norm[
        SpecT: (
            MeasurementInvalidationSpec,
            MatureNodeDemotionSpec,
            QueuedExperimentCancellationSpec,
        )
    ](spec: SpecT, forbid: bool = False, status: str | None = None) -> SpecT:
        item_id = check_pool_target_id(
            target_pool, spec.exploration_item_id, forbid_baseline=forbid, required_status=status
        )
        return spec.model_copy(update={"exploration_item_id": item_id})

    return (
        [norm(s) for s in decision.invalidate_measurements],
        [norm(s, True, "mature") for s in decision.demote_mature_nodes],
        [norm(s, True, "queued_for_experiment") for s in decision.cancel_queued_experiments],
    )


def allowed_nudge_workgroups(auditor: AuditorAgent, target_dir: Path) -> set[str]:
    """Return valid working-teammate `<workgroup>` names for `nudges` on `target_dir`."""
    forbidden = {"global", "checkers", "watchdogs", "auditors", "workgroups", "direct"}
    allowed: set[str] = {"explorers", "experimenters"}
    parent = auditor.workflow.attached_parent
    if parent is not None:
        forbidden.add(parent.config.GLOBAL_WORKGROUP_NAME)
        allowed.update(
            workgroup_name
            for workgroup_name in parent.workgroups.workgroups_by_name
            if workgroup_name not in forbidden
        )
    with suppress(OSError):
        allowed.update(
            workgroup_name
            for workgroup_name, _ in discover_saved_members(target_dir)
            if workgroup_name and workgroup_name not in forbidden
        )
    states_path = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    if states_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            raw_states = json.loads(states_path.read_text(encoding="utf-8"))
            if isinstance(raw_states, dict):
                for entry in raw_states.get("members", ()) or ():
                    if isinstance(entry, dict):
                        workgroup_name = str(entry.get("workgroup") or "").strip()
                        if workgroup_name and workgroup_name not in forbidden:
                            allowed.add(workgroup_name)
    for subdir, want_dir, split_sep in (
        (target_dir / "shared" / "workgroups", True, ""),
        (target_dir / "shared" / "messages" / "workgroups", False, ""),
        (target_dir / "shared" / "messages" / "direct", False, "--"),
    ):
        if subdir.is_dir():
            with suppress(OSError):
                for child in subdir.iterdir():
                    if want_dir and child.is_dir() and child.name not in forbidden:
                        allowed.add(child.name)
                    elif not want_dir and child.is_file() and child.suffix == ".md":
                        name = (
                            child.stem.split(split_sep, 1)[0].strip() if split_sep else child.stem
                        )
                        if (
                            (not split_sep or split_sep in child.stem)
                            and name
                            and name not in forbidden
                        ):
                            allowed.add(name)
    return allowed


def resolve_existing_watchdog_paths(
    raw_paths: Sequence[str],
    *,
    target_dir: Path | None = None,
    preferred_roots: Sequence[Path] = (),
) -> list[str]:
    """Return canonical resolved strings for existing Watchdog paths across `preferred_roots`, `target_dir`, or `cwd`."""
    verified: list[str] = []
    for raw_path in raw_paths:
        cleaned = raw_path.strip()
        if not cleaned:
            continue
        resolved = resolve_watchdog_path(
            cleaned,
            target_dir=target_dir,
            preferred_roots=preferred_roots,
        )
        if resolved.exists():
            verified.append(str(resolved.resolve()))
    return verified


def discover_workgroup_nudge_members(
    auditor: AuditorAgent,
    target_dir: Path,
    workgroup: str,
) -> list[str]:
    """Return concrete `<workgroup>/<agent>` working members discovered in live state or on disk."""
    skip_prefixes = ("coordinator", "checker-", "watchdog-", "auditor-")
    members: set[str] = set()
    parent = auditor.workflow.attached_parent
    if parent is not None and (
        workgroup_obj := parent.workgroups.workgroups_by_name.get(workgroup)
    ):
        for member in workgroup_obj.agents.values():
            if (
                member.role_name not in ("Coordinator", "Checker", "Watchdog")
                and not member.agent_runtime.is_entry_pane
                and not member.agent_name.startswith(skip_prefixes)
            ):
                members.add(f"{workgroup}/{member.agent_name}")
        for saved_name in workgroup_obj.saved_member_names:
            if saved_name and not saved_name.startswith(skip_prefixes):
                members.add(f"{workgroup}/{saved_name}")
    with suppress(OSError):
        for workgroup_name, agent_name in discover_saved_members(target_dir):
            if (
                workgroup_name == workgroup
                and agent_name
                and not agent_name.startswith(skip_prefixes)
            ):
                members.add(f"{workgroup}/{agent_name}")
    states_path = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    if states_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            raw_states = json.loads(states_path.read_text(encoding="utf-8"))
            if isinstance(raw_states, dict):
                for entry in raw_states.get("members", ()) or ():
                    if (
                        isinstance(entry, dict)
                        and str(entry.get("workgroup") or "").strip() == workgroup
                    ):
                        agent_name = str(entry.get("agent") or "").strip()
                        if agent_name and not agent_name.startswith(skip_prefixes):
                            members.add(f"{workgroup}/{agent_name}")
    direct_dir = target_dir / "shared" / "messages" / "direct"
    if direct_dir.is_dir():
        with suppress(OSError):
            prefix = f"{workgroup}--"
            for child in direct_dir.iterdir():
                if child.is_file() and child.suffix == ".md" and child.stem.startswith(prefix):
                    agent_name = child.stem.removeprefix(prefix).strip()
                    if agent_name and not agent_name.startswith(skip_prefixes):
                        members.add(f"{workgroup}/{agent_name}")
    if workgroup in ("experimenters", "explorers"):
        role_prefix = workgroup.removesuffix("s")
        quotas = session_role_quotas(attached_parent=parent, target_session_dir=target_dir)
        matched_quota = next(
            (q for role_key, q in quotas.items() if role_key.lower().startswith(role_prefix)),
            None,
        )
        if isinstance(matched_quota, int) and matched_quota > 0:
            for slot_index in range(1, min(matched_quota, 16) + 1):
                members.add(f"{workgroup}/{role_prefix}-{slot_index}")
        elif matched_quota == "unlimited" and not members:
            members.add(f"{workgroup}/{role_prefix}-1")
    return sorted(members)


def session_role_quotas(
    *,
    attached_parent: object | None = None,
    target_session_dir: Path | None = None,
) -> dict[str, int | Literal["unlimited"]]:
    """Return active `{role_name: total_quota}` entries from the target session's `TaskRevision`."""
    revision = None
    if attached_parent is not None:
        parent_task = getattr(attached_parent, "task", None)
        revision = getattr(parent_task, "current_task", None)
    if (
        revision is None
        and target_session_dir is not None
        and (target_session_dir / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME).is_dir()
    ):
        with suppress(Exception):
            revision = Task(target_session_dir, auto_start_clock=False).current_task
    roles = getattr(
        getattr(getattr(revision, "task_submission", None), "agent_team", None), "roles", None
    )
    if not isinstance(roles, dict):
        return {}
    quotas: dict[str, int | Literal["unlimited"]] = {}
    for role_name, allocations in roles.items():
        if any(alloc.quota == "unlimited" for alloc in (allocations or ())):
            quotas[str(role_name)] = "unlimited"
        else:
            total = sum(
                alloc.quota
                for alloc in (allocations or ())
                if isinstance(alloc.quota, int) and alloc.quota > 0
            )
            if total > 0:
                quotas[str(role_name)] = total
    return quotas
