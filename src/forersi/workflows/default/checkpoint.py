# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable orchestration checkpointing and identity recovery for `DefaultWorkflow`."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from forersi.agent_runtimes.usage_store import decode_member_entry
from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.watchdog_reports import WATCHDOG_DIR_NAME
from forersi.workflow_runtimes.workgroup import InboxNoticeCheckpoint

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "EXPERIMENTERS_WORKGROUP_NAME",
    "EXPLORERS_WORKGROUP_NAME",
    "WATCHDOGS_WORKGROUP_NAME",
    "DefaultWorkflowCheckpoint",
    "EvaluationMode",
    "ExperimentQueueHint",
    "ExplorerSlotCheckpoint",
    "ExplorerSlotStage",
    "InboxNoticeCheckpoint",
    "InterruptedRunCheckpoint",
    "QueuePriority",
    "checkpoint_file_path",
    "load_checkpoint",
    "save_checkpoint",
]

CHECKPOINT_FILENAME = "checkpoint.json"
EXPLORERS_WORKGROUP_NAME = "explorers"
CHECKERS_WORKGROUP_NAME = "checkers"
EXPERIMENTERS_WORKGROUP_NAME = "experimenters"
WATCHDOGS_WORKGROUP_NAME = "watchdogs"

type ExplorerSlotStage = Literal[
    "select_direction",
    "implement",
    "conclude",
    "review_publication",
]
type QueuePriority = Literal["high", "normal", "low"]
type EvaluationMode = Literal["screen", "full"]


class ExperimentQueueHint(BaseModel):
    """Workflow-internal scheduling hints and Experimenter pre-run expectation assessment."""

    model_config = ConfigDict(extra="forbid")

    priority: QueuePriority = "normal"
    evaluation_mode: EvaluationMode | None = None
    assessed_gain_pct: float | None = None
    assessed_rationale: str | None = None
    assessed_by: str | None = None

    @property
    def is_non_default(self) -> bool:
        """Return True when any scheduling hint or pre-run assessment differs from defaults."""
        return (
            self.priority != "normal"
            or self.evaluation_mode is not None
            or self.assessed_gain_pct is not None
        )


class ExplorerSlotCheckpoint(BaseModel):
    """Saved identity, counters, and step position for one member of the `explorers` pool."""

    model_config = ConfigDict(extra="forbid")

    explorer_name: str
    dormant: bool = False
    idle_search: bool = False
    finish_review_attempts: int = 0
    rounds_without_progress: int = 0
    stage: ExplorerSlotStage = "select_direction"
    item_id: str | None = None
    completed_stages: int | None = None
    suggested_direction: str | None = None
    required_parent_exploration_id: str | None = None
    direction_feedback: str | None = None
    continuation_conclusion: str | None = None
    continuation_publish: bool = False
    continuation_is_finish: bool = False


class InterruptedRunCheckpoint(BaseModel):
    """Owner, held resource units, and tracked process of a measurement interrupted by a session stop.

    `ExperimentSubflow` uses it on resume to settle a finished report, re-attach a still-running
    process, or hand the item back to its owner with the same units instead of re-running it
    elsewhere while the original job may still occupy them.
    """

    model_config = ConfigDict(extra="forbid")

    owner: str | None = None
    units: list[str] = Field(default_factory=list)
    pid: int | None = None
    pid_created_at: float | None = None
    note: str = ""


class DefaultWorkflowCheckpoint(BaseModel):
    """Complete serializable orchestration checkpoint for `DefaultWorkflow`."""

    model_config = ConfigDict(extra="forbid")

    agent_name_counters: dict[str, int] = Field(default_factory=dict)
    coordinator_name: str | None = None
    baseline_settled: bool = False
    baseline_attempts: int = 0
    reference_profile_needs_refresh: bool = False
    reference_runbook_needs_refresh: bool = False
    watchdog_next_interval_seconds: float | None = None
    watchdog_wake_settled_target: int | None = None
    watchdog_last_review_elapsed_seconds: float | None = None
    watchdog_foundation_audited: bool = False
    watchdog_audit_in_progress: bool = False
    settled_since_watchdog: int = 0
    watchdog_pool_agents: dict[str, int] = Field(default_factory=dict)
    checker_pool_agents: list[str] = Field(default_factory=list)
    experimenter_pool_agents: list[str] = Field(default_factory=list)
    explorer_pool_slots: list[ExplorerSlotCheckpoint] = Field(default_factory=list)
    pending_conclusion_items: list[str] = Field(default_factory=list)
    pending_implementation_items: list[str] = Field(default_factory=list)
    pending_implementation_feedback: dict[str, str] = Field(default_factory=dict)
    pending_continuation_parents: list[str] = Field(default_factory=list)
    requested_directions: list[str] = Field(default_factory=list)
    experiment_queue_hints: dict[str, ExperimentQueueHint] = Field(default_factory=dict)
    interrupted_runs: dict[str, InterruptedRunCheckpoint] = Field(default_factory=dict)
    pending_agent_inboxes: dict[str, list[InboxNoticeCheckpoint]] = Field(default_factory=dict)
    retired_records: dict[str, list[str]] = Field(default_factory=dict)


def load_checkpoint(session_directory: Path) -> DefaultWorkflowCheckpoint:
    """Load `<session>/runtime/workflow/checkpoint.json` and reconcile sequence floors across pools.

    Called by `DefaultWorkflow` when resuming or opening an existing session in standby mode.

    Recovery flow:
        read `checkpoint.json` (or initialize default)
            --> scan `<session>/runtime/harnesses/<backend>/member-*`
            --> reconcile `agent_name_counters`, `coordinator_name`, & pool rosters
    """
    path = checkpoint_file_path(session_directory)
    if path.is_file():
        raw_parsed = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw_parsed, dict):
            raw_parsed.pop("meta_members", None)
            slots_raw = raw_parsed.get("explorer_pool_slots")
            if isinstance(slots_raw, list):
                for entry in slots_raw:
                    if isinstance(entry, dict):
                        entry.pop("session_dirty", None)
                        entry.pop("needs_entry_reset", None)
        checkpoint = DefaultWorkflowCheckpoint.model_validate(raw_parsed)
    else:
        checkpoint = DefaultWorkflowCheckpoint()

    harnesses_root = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    discovered_members: set[tuple[str, str]] = set()
    if harnesses_root.is_dir():
        for subdir in harnesses_root.iterdir():
            if subdir.is_dir():
                discovered_members |= scan_harness_members(subdir)

    known_explorers = {slot.explorer_name for slot in checkpoint.explorer_pool_slots}
    for workgroup_name, agent_name in sorted(discovered_members):
        if agent_name == "coordinator":
            checkpoint.agent_name_counters["coordinator"] = max(
                checkpoint.agent_name_counters.get("coordinator", 0), 1
            )
        elif match := re.fullmatch(r"([a-z0-9_]+)-(\d+)", agent_name):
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
        elif workgroup_name == WATCHDOGS_WORKGROUP_NAME and agent_name.startswith("watchdog-"):
            checkpoint.watchdog_pool_agents[agent_name] = max(
                checkpoint.watchdog_pool_agents.get(agent_name, 0),
                max_watchdog_review_number(session_directory, agent_name),
            )
        elif (
            workgroup_name == CHECKERS_WORKGROUP_NAME
            and agent_name.startswith("checker-")
            and agent_name not in checkpoint.checker_pool_agents
        ):
            checkpoint.checker_pool_agents.append(agent_name)
        elif (
            workgroup_name == EXPERIMENTERS_WORKGROUP_NAME
            and agent_name.startswith("experimenter-")
            and agent_name not in checkpoint.experimenter_pool_agents
        ):
            checkpoint.experimenter_pool_agents.append(agent_name)
        elif (
            workgroup_name == EXPLORERS_WORKGROUP_NAME
            and agent_name.startswith("explorer-")
            and agent_name not in known_explorers
        ):
            known_explorers.add(agent_name)
            checkpoint.explorer_pool_slots.append(
                ExplorerSlotCheckpoint(explorer_name=agent_name)
            )

    for wd_name, saved_num in list(checkpoint.watchdog_pool_agents.items()):
        checkpoint.watchdog_pool_agents[wd_name] = max(
            saved_num, max_watchdog_review_number(session_directory, wd_name)
        )
    if not checkpoint.watchdog_foundation_audited and any(
        count > 0 for count in checkpoint.watchdog_pool_agents.values()
    ):
        checkpoint.watchdog_foundation_audited = True
    return checkpoint


def save_checkpoint(session_directory: Path, checkpoint: DefaultWorkflowCheckpoint) -> None:
    """Atomically write `<session>/runtime/workflow/checkpoint.json`."""
    write_private_text(
        checkpoint_file_path(session_directory),
        checkpoint.model_dump_json(indent=2, exclude_none=True) + "\n",
    )


def checkpoint_file_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/workflow/checkpoint.json`."""
    return (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / CHECKPOINT_FILENAME
    )


def scan_harness_members(harness_directory: Path) -> set[tuple[str, str]]:
    """Decode `(workgroup_name, agent_name)` pairs from `member-<group_hex>-<agent_hex>*` entries."""
    if not harness_directory.is_dir():
        return set()
    members: set[tuple[str, str]] = set()
    for entry in harness_directory.iterdir():
        if (parsed := decode_member_entry(entry.name)) is not None:
            members.add((parsed[0], parsed[1]))
    return members


def max_watchdog_review_number(session_directory: Path, agent_name: str) -> int:
    """Return the highest existing `<agent_name>-review-<N>` number under `watchdog`."""
    reports_dir = session_directory / WATCHDOG_DIR_NAME
    if not reports_dir.is_dir():
        return 0
    prefix = f"{agent_name}-review-"
    highest = 0
    for child in reports_dir.iterdir():
        if child.name.startswith(prefix):
            suffix = child.name.removeprefix(prefix).removesuffix(".md")
            if suffix.isdecimal():
                highest = max(highest, int(suffix))
    return highest
