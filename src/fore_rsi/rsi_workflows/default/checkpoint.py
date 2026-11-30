# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Durable orchestration checkpointing and identity recovery for `DefaultWorkflow`."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from fore_rsi.agent_runtimes import get_agent_runtime_class
from fore_rsi.utils.paths import write_private_text

CHECKPOINT_FILENAME = "checkpoint.json"

type WorkgroupStage = Literal[
    "select_direction",
    "review_direction",
    "implement",
    "await_experiment",
    "conclude",
    "review_continuation",
]


class ExplorationGroupCheckpoint(BaseModel):
    """Saved identity, review counters, and step position for one Explorer/Checker workgroup."""

    model_config = ConfigDict(extra="ignore")

    workgroup_name: str
    explorer_name: str | None = None
    checker_name: str | None = None
    refill_eligible: bool = False
    finish_review_attempts: int = 0
    rounds_without_progress: int = 0
    stage: WorkgroupStage = "select_direction"
    item_id: str | None = None
    awaiting_implementation_review: bool = False
    suggested_direction: str | None = None
    required_parent_exploration_id: str | None = None
    direction_feedback: str | None = None
    submitted_parent_entries: dict[str, str] = Field(default_factory=dict)
    continuation_conclusion: str | None = None
    continuation_publish: bool = False


class ExperimenterGroupCheckpoint(BaseModel):
    """Saved workgroup, member name, and held resource units for one resident Experimenter."""

    model_config = ConfigDict(extra="ignore")

    workgroup_name: str
    experimenter_name: str
    units: list[str] = Field(default_factory=list)


class InterruptedRunCheckpoint(BaseModel):
    """Owner, held resource units, and tracked process of a measurement interrupted by a session stop.

    `ExperimentSubflow` uses it on resume to settle a finished report, re-attach a still-running
    process, or hand the item back to its owner with the same units instead of re-running it
    elsewhere while the original job may still occupy them.
    """

    model_config = ConfigDict(extra="ignore")

    owner: str | None = None
    units: list[str] = Field(default_factory=list)
    pid: int | None = None
    pid_created_at: float | None = None
    note: str = ""


class DefaultWorkflowCheckpoint(BaseModel):
    """Complete serializable orchestration checkpoint for `DefaultWorkflow`."""

    model_config = ConfigDict(extra="ignore")

    workgroup_sequence: int = 0
    agent_name_counters: dict[str, int] = Field(default_factory=dict)
    coordinator_name: str | None = None
    explorer_fork_snapshot: str | None = None
    experimenter_fork_snapshot: str | None = None
    baseline_workgroup: str | None = None
    baseline_settled: bool = False
    baseline_attempts: int = 0
    watchdog: tuple[str, str, int] | None = None
    experimenter_groups: list[ExperimenterGroupCheckpoint] = Field(default_factory=list)
    exploration_groups: list[ExplorationGroupCheckpoint] = Field(default_factory=list)
    requested_directions: list[str] = Field(default_factory=list)
    previous_quota: int | Literal["unlimited"] = 0
    new_slot_searches: int = 0
    replacement_searches: int = 0
    backfilled_experiments: list[str] = Field(default_factory=list)
    interrupted_runs: dict[str, InterruptedRunCheckpoint] = Field(default_factory=dict)
    retired_records: dict[str, list[str]] = Field(default_factory=dict)


def load_checkpoint(session_directory: Path, harness: str) -> DefaultWorkflowCheckpoint:
    """Load `<session>/checkpoint.json` (if present) and reconcile sequence floors from `harnesses/`.

    Called by `DefaultWorkflow` when resuming or opening an existing session in standby mode.
    Scanning `harnesses/<harness>/member-*` ensures `workgroup_sequence`, `agent_name_counters`,
    and `coordinator_name` / `watchdog` bindings stay accurate even after an abrupt crash.
    """
    path = session_directory / CHECKPOINT_FILENAME
    if path.is_file():
        checkpoint = DefaultWorkflowCheckpoint.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    else:
        checkpoint = DefaultWorkflowCheckpoint()

    runtime_harness = get_agent_runtime_class(harness).harness_name
    discovered_members = scan_harness_members(
        session_directory / "harnesses" / runtime_harness
    )
    for workgroup_name, agent_name in discovered_members:
        if match := re.fullmatch(r"workgroup-(\d+)", workgroup_name):
            checkpoint.workgroup_sequence = max(checkpoint.workgroup_sequence, int(match[1]))
        if match := re.fullmatch(r"([a-z0-9_]+)-(\d+)", agent_name):
            role_prefix, index = match[1], int(match[2])
            checkpoint.agent_name_counters[role_prefix] = max(
                checkpoint.agent_name_counters.get(role_prefix, 0), index
            )
        if workgroup_name == "global" and agent_name.startswith("coordinator-") and checkpoint.coordinator_name is None:
            checkpoint.coordinator_name = agent_name
        if workgroup_name == "watchdog" and agent_name.startswith("watchdog-") and checkpoint.watchdog is None:
            checkpoint.watchdog = (
                workgroup_name,
                agent_name,
                max_watchdog_review_number(session_directory, agent_name),
            )

    if checkpoint.watchdog is not None:
        wg_name, wd_name, saved_num = checkpoint.watchdog
        checkpoint.watchdog = (
            wg_name,
            wd_name,
            max(saved_num, max_watchdog_review_number(session_directory, wd_name)),
        )
    return checkpoint


def save_checkpoint(session_directory: Path, checkpoint: DefaultWorkflowCheckpoint) -> None:
    """Atomically write `<session>/checkpoint.json`."""
    session_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        session_directory / CHECKPOINT_FILENAME,
        checkpoint.model_dump_json(indent=2) + "\n",
    )


def scan_harness_members(harness_directory: Path) -> set[tuple[str, str]]:
    """Decode `(workgroup_name, agent_name)` pairs from `member-<group_hex>-<agent_hex>*` entries."""
    if not harness_directory.is_dir():
        return set()
    members: set[tuple[str, str]] = set()
    pattern = re.compile(r"^member-([0-9a-f]+)-([0-9a-f]+)(?:\..+)?$")
    for entry in harness_directory.iterdir():
        match = pattern.match(entry.name)
        if match is None:
            continue
        try:
            workgroup = bytes.fromhex(match[1]).decode("utf-8")
            agent = bytes.fromhex(match[2]).decode("utf-8")
        except ValueError:
            continue
        members.add((workgroup, agent))
    return members


def max_watchdog_review_number(session_directory: Path, agent_name: str) -> int:
    """Return the highest existing `<agent_name>-review-<N>` directory number under `watchdog_reports`."""
    reports_dir = session_directory / "watchdog_reports"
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
