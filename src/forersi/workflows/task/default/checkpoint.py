# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable checkpointing, hardware-lease telemetry, and identity recovery for `TaskDefaultWorkflow`.

Preserves `interrupted_runs` (`{item_id: {"owner": ..., "units": [...]}}`) read by `Work progress`
(`ui/tui/work_progress/resource_status.py`) and tolerates retired fields from older releases via
`extra="ignore"` so `forersi resume` / `standby` / `stop` remain 100% backward compatible.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from forersi.agent_runtimes.usage.store import (
    decode_member_entry,
    parse_member_seat_and_generation,
)
from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.evaluation.ladder import DeterministicEvalContract
from forersi.workflow_runtimes.evaluation.readonly_integrity import ReadonlyIntegrityManifest
from forersi.workflow_runtimes.evaluation.report import ExecutionMode
from forersi.workflow_runtimes.workgroup import InboxNoticeCheckpoint

__all__ = [
    "CHECKPOINT_FILENAME",
    "EXPERIMENTERS_WORKGROUP_NAME",
    "EXPLORERS_WORKGROUP_NAME",
    "DeterministicSchedulerCheckpoint",
    "EvaluationMode",
    "ExplorerSlotCheckpoint",
    "InboxNoticeCheckpoint",
    "InterruptedRunCheckpoint",
    "NextAction",
    "PendingConclusionCheckpoint",
    "TargetProfileStudyMode",
    "TaskDefaultWorkflowCheckpoint",
    "checkpoint_file_path",
    "is_canonical_evaluation_mode",
    "load_checkpoint",
    "save_checkpoint",
]

CHECKPOINT_FILENAME = "checkpoint.json"
EXPLORERS_WORKGROUP_NAME = "explorers"
EXPERIMENTERS_WORKGROUP_NAME = "experimenters"

type EvaluationMode = str


def is_canonical_evaluation_mode(
    mode: str | None,
    contract: DeterministicEvalContract | None = None,
) -> bool:
    """Return `True` when `mode` targets top-level canonical formal evaluation (`'full'`/`'canonical'`)."""
    cleaned = (mode or "").strip()
    if contract is not None:
        return contract.is_canonical_mode(cleaned or "full")
    return cleaned.lower() in ("", "full", "canonical")


type TargetProfileStudyMode = Literal[
    "cold_start",
    "calibrate_baseline",
    "refresh_reference_ceiling",
    "restudy_impasse",
    "self_requested",
]
type NextAction = Literal[
    "start_new_round",
    "advance_experiment",
    "retry_experiment",
    "continue_exploration",
    "finish",
]


class PendingConclusionCheckpoint(BaseModel):
    """Serializable pending `BLIND_CHECK` conclusion preserved across resumable faults and pauses."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    exploration_id: str
    action: NextAction
    analysis_summary: str
    adopted_conditions: tuple[str, ...] = ()
    publish: bool = True
    reusable_contributions: tuple[str, ...] | None = None


class ExplorerSlotCheckpoint(BaseModel):
    """Saved identity and explicit small-step state position for one `ExplorerSlot`."""

    model_config = ConfigDict(extra="ignore")

    explorer_name: str
    step_state: str = "select_direction"
    item_id: str | None = None
    suggested_direction: str | None = None
    prose_fix_used: bool = False
    dormant: bool = False
    no_viable_direction_parked: bool = False
    prenode_settled_at_elapsed: float = 0.0
    pending_conclusion: PendingConclusionCheckpoint | None = None


class InterruptedRunCheckpoint(BaseModel):
    """Active or interrupted hardware unit lease persisted for TUI `resource_status.py` and recovery."""

    model_config = ConfigDict(extra="ignore")

    owner: str | None = None
    units: list[str] = Field(default_factory=list)
    unit_descriptions: dict[str, str] = Field(default_factory=dict)
    pid: int | None = None
    note: str = ""
    cleanup_command: str = ""
    interrupted: bool = False
    last_cleanup_status: str = ""
    evaluation_mode: EvaluationMode | None = None
    execution_mode: ExecutionMode | None = None
    topology_key: str = "default"
    is_inline_fast_screen: bool = False
    started_at_epoch: float | None = None
    started_at_elapsed: float | None = None
    experiment_commands: list[str] = Field(default_factory=list)
    estimated_seconds: int | None = None
    live_target_seconds: int | None = None
    shared_pipeline: bool = False
    co_lease_standby: bool | None = None
    promoted_standby_seconds: float = 0.0


class DeterministicSchedulerCheckpoint(BaseModel):
    """Unified checkpoint state for `ExperimentLeaseTable`'s 0-token evaluation scheduler."""

    model_config = ConfigDict(extra="ignore")

    contract: DeterministicEvalContract | None = None
    contract_owner: str | None = None
    readonly_manifest: ReadonlyIntegrityManifest | None = None
    fault_reason: str | None = None
    resident_topology_by_group: dict[str, str] = Field(default_factory=dict)


class TaskDefaultWorkflowCheckpoint(BaseModel):
    """Serializable orchestration checkpoint at `<session>/runtime/workflow/checkpoint.json`."""

    model_config = ConfigDict(extra="ignore")

    agent_name_counters: dict[str, int] = Field(default_factory=dict)
    coordinator_name: str | None = None
    baseline_settled: bool = False
    target_profile_baseline_calibrated: bool = False
    baseline_measured_profile_sha256: str | None = None
    inherited_target_profile_sha256: str = ""
    impasse_restudy_pending: bool = False
    study_rounds: int = 0
    network_reachability: str = ""
    last_impasse_restudy_settled_count: int = 0
    max_inflight_syntheses_override: int | None = None
    min_non_merge_nodes_between_syntheses_override: int | None = None
    impasse_restudy_streak_override: int | None = None
    knowledge_curation_interval_override: int | None = None
    watchdog_reflection_interval_override: int | None = None
    exploration_policy_revision: int = 0
    suggested_orthogonal_tracks: int = 0
    deterministic_scheduler: DeterministicSchedulerCheckpoint | None = None
    last_infra_frontier_id: str | None = None
    proactive_infra_ready: bool = False
    proactive_infra_settled_eval_count: int = 0
    requested_directions: list[str] = Field(default_factory=list)
    experimenter_pool_agents: list[str] = Field(default_factory=list)
    experiment_resource_units: dict[str, str] = Field(default_factory=dict)
    experiment_resource_units_revision: int = 0
    explorer_pool_slots: list[ExplorerSlotCheckpoint] = Field(default_factory=list)
    queued_experiments: list[tuple[str, EvaluationMode]] = Field(default_factory=list)
    queued_since_elapsed: dict[str, float] = Field(default_factory=dict)
    node_queued_seconds: dict[str, float] = Field(default_factory=dict)
    interrupted_runs: dict[str, InterruptedRunCheckpoint] = Field(default_factory=dict)
    pending_agent_inboxes: dict[str, list[InboxNoticeCheckpoint]] = Field(default_factory=dict)
    retired_records: dict[str, list[str]] = Field(default_factory=dict)
    pending_closeout_candidate_id: str | None = None
    pending_closeout_hook_due: bool = False
    pending_promotion_hook_ids: list[str] = Field(default_factory=list)
    pending_stop_condition: str | None = None
    pending_stop_evidence: str | None = None
    pending_closeout_is_finish: bool = False
    coordinator_decision_log: list[str] = Field(default_factory=list)
    coordinator_open_watchpoints: list[str] = Field(default_factory=list)
    authorized_worker_concurrency_cap: int | None = None
    authorized_worker_concurrency_cap_revision: int = 0
    post_baseline_ratio_reviewed: bool = False
    last_team_ratio_rebalance_elapsed: float | None = None
    last_team_ratio_review_elapsed: float | None = None

    @field_validator("queued_experiments", mode="before")
    @classmethod
    def _normalize_queued_experiments(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        normalized: list[object] = []
        for entry in value:
            if isinstance(entry, str):
                cleaned = entry.strip()
                if cleaned:
                    normalized.append((cleaned, "full"))
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                eid = str(entry[0]).strip()
                raw_mode = str(entry[1]).strip() if entry[1] is not None else ""
                mode = raw_mode or "full"
                if eid:
                    normalized.append((eid, mode))
            else:
                normalized.append(entry)
        return normalized


def checkpoint_file_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/checkpoint.json`."""
    return (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / CHECKPOINT_FILENAME
    )


def load_checkpoint(session_directory: Path) -> TaskDefaultWorkflowCheckpoint:
    """Load `<session>/runtime/workflow/checkpoint.json` and reconcile agent sequence floors."""
    path = checkpoint_file_path(session_directory)
    has_file = path.is_file()
    checkpoint = (
        TaskDefaultWorkflowCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))
        if has_file
        else TaskDefaultWorkflowCheckpoint()
    )

    harnesses_root = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    discovered: set[tuple[str, str]] = set()
    if harnesses_root.is_dir():
        for subdir in harnesses_root.iterdir():
            if subdir.is_dir():
                discovered |= scan_harness_members(subdir)

    known_explorers = {slot.explorer_name for slot in checkpoint.explorer_pool_slots}
    latest_by_role_seat: dict[tuple[str, str, int], tuple[int, str]] = {}
    for workgroup_name, agent_name in sorted(discovered):
        if agent_name == "coordinator":
            checkpoint.agent_name_counters["coordinator"] = max(
                checkpoint.agent_name_counters.get("coordinator", 0), 1
            )
        elif match := re.fullmatch(r"([a-z0-9_]+)-(\d+)(?:-\d+)?", agent_name):
            role_prefix, index = match[1], int(match[2])
            checkpoint.agent_name_counters[role_prefix] = max(
                checkpoint.agent_name_counters.get(role_prefix, 0), index
            )
        if (
            workgroup_name == WorkflowConfig.GLOBAL_WORKGROUP_NAME
            and (agent_name == "coordinator" or agent_name.startswith("coordinator-"))
            and checkpoint.coordinator_name is None
        ):
            checkpoint.coordinator_name = agent_name
        elif not has_file and f"{workgroup_name}/{agent_name}" not in checkpoint.retired_records:
            role_prefix, seat_num, gen_num = parse_member_seat_and_generation(agent_name)
            if seat_num >= 1:
                seat_key = (workgroup_name, role_prefix, seat_num)
                prior = latest_by_role_seat.get(seat_key)
                if prior is None or (gen_num, agent_name) > prior:
                    latest_by_role_seat[seat_key] = (gen_num, agent_name)

    if not has_file:
        for (workgroup_name, role_prefix, _), (_, agent_name) in sorted(
            latest_by_role_seat.items()
        ):
            if (
                workgroup_name == EXPERIMENTERS_WORKGROUP_NAME
                and role_prefix == "experimenter"
                and agent_name not in checkpoint.experimenter_pool_agents
            ):
                checkpoint.experimenter_pool_agents.append(agent_name)
            elif (
                workgroup_name == EXPLORERS_WORKGROUP_NAME
                and role_prefix == "explorer"
                and agent_name not in known_explorers
            ):
                known_explorers.add(agent_name)
                checkpoint.explorer_pool_slots.append(
                    ExplorerSlotCheckpoint(explorer_name=agent_name)
                )
    return checkpoint


def save_checkpoint(
    session_directory: Path,
    checkpoint: TaskDefaultWorkflowCheckpoint | None = None,
    *,
    serialized_json: str | None = None,
) -> None:
    """Atomically write `<session>/runtime/workflow/checkpoint.json` from a model or pre-serialized JSON."""
    if serialized_json is None:
        if checkpoint is None:
            raise ValueError("save_checkpoint requires either `checkpoint` or `serialized_json`.")
        serialized_json = checkpoint.model_dump_json(indent=2, exclude_none=True) + "\n"
    write_private_text(checkpoint_file_path(session_directory), serialized_json)


def scan_harness_members(harness_directory: Path) -> set[tuple[str, str]]:
    """Decode `(workgroup_name, agent_name)` pairs from `member-<group_hex>-<agent_hex>*` entries."""
    if not harness_directory.is_dir():
        return set()
    members: set[tuple[str, str]] = set()
    for entry in harness_directory.iterdir():
        if (parsed := decode_member_entry(entry.name)) is not None:
            members.add((parsed[0], parsed[1]))
    return members
