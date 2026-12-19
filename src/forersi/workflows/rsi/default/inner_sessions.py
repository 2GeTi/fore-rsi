# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Detached inner-session path matching, transition inspection, and outer overlap ledger.

Shared across `RsiDefaultWorkflow`, `SupervisorAgent`, and `InnerSessionActiveWorkSync` to
resolve canonical inner-session keys, match candidate `workspaces/<id>-<slug>` workflow paths,
read inner process identities, collect ordered `.workflow-switch` / rollback boundaries, and
track per-outer-agent concurrent overlap deductions (`OuterOverlapLedger`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_location import split_workflow_spec_class_suffix
from forersi.workflow_runtimes.session_monitor import (
    SessionMonitor,
    SessionSnapshot,
    resolve_monitored_session_target,
)

__all__ = [
    "OuterAttemptOverlapState",
    "OuterOverlapLedger",
    "active_candidate_id_for_snapshot",
    "canonical_inner_session_key",
    "collect_transition_segments",
    "match_candidate_id_for_workflow_path",
    "read_inner_process_identity",
]


@dataclass
class OuterAttemptOverlapState:
    """Per-outer-agent snapshot of running inner sessions and already-deducted overlap seconds."""

    initial_running_inner: set[tuple[str, str, int | None, float | None]] = field(
        default_factory=set
    )
    initial_watermarks: dict[str, float] = field(default_factory=dict)
    deducted_overlap: dict[str, float] = field(default_factory=dict)


class OuterOverlapLedger:
    """Track per-outer-agent running inner-session snapshots and incremental overlap deductions."""

    def __init__(
        self,
        *,
        session_directory: Path,
        workspaces_directory: Path,
        exploration_pool: ExplorationPool,
        inner_monitor: SessionMonitor,
    ) -> None:
        """Bind outer RSI directories, `exploration_pool`, and `inner_monitor`."""
        self.session_directory = session_directory
        self.workspaces_directory = workspaces_directory
        self.exploration_pool = exploration_pool
        self.inner_monitor = inner_monitor
        self.attempt_states: dict[str, OuterAttemptOverlapState] = {}

    def has_attempt(self, agent_key: str) -> bool:
        """Return whether `agent_key` already holds an open outer-attempt overlap snapshot."""
        return agent_key in self.attempt_states

    def deducted_for_agent(self, agent_key: str, candidate_id: str) -> float:
        """Return outer-turn overlap seconds already deducted for `(agent_key, candidate_id)`."""
        state = self.attempt_states.get(agent_key)
        return state.deducted_overlap.get(candidate_id, 0.0) if state is not None else 0.0

    def begin_attempt(
        self,
        agent_key: str,
        *,
        managed_sessions: Sequence[str],
        watermarks: Mapping[str, float],
    ) -> OuterAttemptOverlapState:
        """Snapshot running inner sessions and initial watermarks for `agent_key`."""
        existing = self.attempt_states.get(agent_key)
        if existing is not None:
            return existing
        state = OuterAttemptOverlapState(initial_watermarks=dict(watermarks))
        self.attempt_states[agent_key] = state
        output_root = self.session_directory.parent.resolve()
        self_resolved = self.session_directory.resolve()
        pool_items = self.exploration_pool.list()
        for session_ref in tuple(managed_sessions):
            with suppress(OSError, ValueError):
                _, _, target_directory = resolve_monitored_session_target(output_root, session_ref)
                resolved = target_directory.resolve()
                if resolved == self_resolved:
                    continue
                snapshot = self.inner_monitor.snapshot(session_ref)
                if (
                    snapshot is not None
                    and snapshot.exists
                    and snapshot.state == WorkflowState.RUNNING.value
                    and (
                        candidate_key := active_candidate_id_for_snapshot(
                            snapshot,
                            session_directory=self.session_directory,
                            workspaces_directory=self.workspaces_directory,
                            pool_items=pool_items,
                        )
                    )
                ):
                    session_key = (
                        str(resolved) if resolved.parent != output_root else snapshot.session_name
                    )
                    pid, created_at = read_inner_process_identity(resolved)
                    state.initial_running_inner.add((session_key, candidate_key, pid, created_at))
        return state

    def record_handoff_deduction(
        self,
        inflight_by_agent: Mapping[str, Mapping[str, float]],
    ) -> tuple[dict[str, float], OuterAttemptOverlapState | None]:
        """Record mid-turn handoff deductions per active outer agent and return `(delta_overlap, state)`."""
        delta_overlap: dict[str, float] = {}
        active_state: OuterAttemptOverlapState | None = None
        for agent_key, by_candidate in inflight_by_agent.items():
            state = self.attempt_states.get(agent_key)
            active_state = active_state or state
            deducted = state.deducted_overlap if state is not None else {}
            for candidate_key, total_so_far in by_candidate.items():
                already = deducted.get(candidate_key, 0.0)
                remaining = round(max(0.0, float(total_so_far) - already), 3)
                if remaining > 0.0:
                    delta_overlap[candidate_key] = round(
                        delta_overlap.get(candidate_key, 0.0) + remaining, 3
                    )
                    if state is not None:
                        state.deducted_overlap[candidate_key] = round(already + remaining, 3)
        return delta_overlap, active_state

    def consume_attempt(
        self,
        agent_key: str,
        credited_by_node: Mapping[str, float] | None,
    ) -> tuple[dict[str, float], OuterAttemptOverlapState | None]:
        """Pop `agent_key`'s attempt state and return `(remaining_overlap, popped_state)`."""
        state = self.attempt_states.pop(agent_key, None)
        already = state.deducted_overlap if state is not None else {}
        clean_overlap = {
            key: remaining
            for key, seconds in (credited_by_node or {}).items()
            if key
            and seconds > 0.0
            and (remaining := round(max(0.0, float(seconds) - already.get(key, 0.0)), 3)) > 0.0
        }
        return clean_overlap, state


def canonical_inner_session_key(
    outer_session_directory: Path,
    session_ref: str | None,
) -> str | None:
    """Return canonical inner-session key (`session_name` under `output_root`, else resolved path)."""
    cleaned = (session_ref or "").strip()
    if not cleaned:
        return None
    output_root = outer_session_directory.parent.resolve()
    with suppress(OSError, ValueError):
        resolved_name, _, target_directory = resolve_monitored_session_target(output_root, cleaned)
        resolved = target_directory.resolve()
        if resolved == outer_session_directory.resolve():
            return None
        return str(resolved) if resolved.parent != output_root else resolved_name
    return cleaned


def match_candidate_id_for_workflow_path(
    raw_path: str | None,
    *,
    session_directory: Path,
    workspaces_directory: Path,
    pool_items: Sequence[ExplorationItem],
) -> str | None:
    """Return the exploration `#ID` whose `workspaces/<id>-<name>` contains `raw_path`, or `None`."""
    if not raw_path or not raw_path.strip():
        return None
    spec_path_text, _ = split_workflow_spec_class_suffix(raw_path.strip())
    if not spec_path_text:
        return None
    candidate_path = Path(spec_path_text).expanduser()
    if candidate_path.name == "workflow.py":
        candidate_path = candidate_path.parent
    known_ids = {item.exploration_id for item in pool_items if item.exploration_id}
    with suppress(OSError):
        resolved = candidate_path.resolve()
        for item in pool_items:
            if (
                item.exploration_id
                and item.code_workspace_path
                and Path(item.code_workspace_path).resolve() == resolved
            ):
                return item.exploration_id
        if resolved.parent == workspaces_directory:
            prefix, separator, _ = resolved.name.partition("-")
            if separator and (prefix in known_ids or prefix.isdigit()):
                return prefix

    normalized = spec_path_text.replace("\\", "/").rstrip("/").removesuffix("/workflow.py")
    parts = [part for part in normalized.split("/") if part]
    if WorkflowConfig.WORKSPACES_DIR_NAME not in parts:
        return None
    workspaces_index = len(parts) - 1 - parts[::-1].index(WorkflowConfig.WORKSPACES_DIR_NAME)
    if workspaces_index + 1 >= len(parts):
        return None
    workspace_leaf = parts[workspaces_index + 1]
    owner_segment = parts[workspaces_index - 1] if workspaces_index >= 1 else None
    for item in pool_items:
        if (
            item.exploration_id
            and item.code_workspace_path
            and Path(item.code_workspace_path).name == workspace_leaf
        ):
            return item.exploration_id
    if owner_segment is None or owner_segment == session_directory.name:
        prefix, separator, _ = workspace_leaf.partition("-")
        if separator and prefix in known_ids:
            return prefix
    return None


def active_candidate_id_for_snapshot(
    snapshot: SessionSnapshot,
    *,
    session_directory: Path,
    workspaces_directory: Path,
    pool_items: Sequence[ExplorationItem],
) -> str | None:
    """Resolve the currently executing workflow candidate `#ID` for an inner `SessionSnapshot`."""
    target_path = (
        snapshot.active_workflow_dir
        if snapshot.active_workflow_status == "active" and snapshot.active_workflow_dir
        else (snapshot.active_workflow_fallback_dir or snapshot.workflow_spec)
    )
    return match_candidate_id_for_workflow_path(
        target_path,
        session_directory=session_directory,
        workspaces_directory=workspaces_directory,
        pool_items=pool_items,
    )


def read_inner_process_identity(session_directory: Path) -> tuple[int | None, float | None]:
    """Read `(pid, process_created_at)` from `<session_directory>/runtime/workflow.json`."""
    record_file = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        if record_file.is_file() and isinstance(
            payload := json.loads(record_file.read_text(encoding="utf-8")), dict
        ):
            raw_pid, raw_created = payload.get("pid"), payload.get("process_created_at")
            pid = (
                int(raw_pid) if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
            )
            created = (
                round(float(raw_created), 3)
                if isinstance(raw_created, int | float) and not isinstance(raw_created, bool)
                else None
            )
            return pid, created
    return None, None


def collect_transition_segments(
    resolved_directory: Path,
    snapshot: SessionSnapshot,
    *,
    prior_watermark: float,
) -> list[tuple[str, float]]:
    """Return ordered `(previous_workflow_path, switched_at_seconds)` boundaries after `prior_watermark`."""
    transitions: list[tuple[str, float]] = []
    history_file = (
        resolved_directory / WorkflowConfig.RUNTIME_DIR_NAME / "workflow_archive" / "history.jsonl"
    )
    if history_file.is_file():
        with suppress(OSError, UnicodeError):
            for raw_line in history_file.read_text(encoding="utf-8").splitlines():
                with suppress(json.JSONDecodeError):
                    if raw_line.strip() and isinstance(entry := json.loads(raw_line), dict):
                        previous_spec = entry.get("previous_workflow_spec")
                        switched = entry.get("switched_at_elapsed_seconds")
                        if (
                            isinstance(previous_spec, str)
                            and previous_spec.strip()
                            and isinstance(switched, int | float)
                            and not isinstance(switched, bool)
                            and float(switched) > prior_watermark
                        ):
                            transitions.append((previous_spec.strip(), round(float(switched), 3)))
    snapshot_switched = snapshot.active_workflow_switched_at_seconds
    if snapshot_switched is not None and float(snapshot_switched) > prior_watermark:
        status = snapshot.active_workflow_status
        previous_dir = (
            snapshot.active_workflow_dir
            if status == "rolled_back"
            else (
                snapshot.active_workflow_previous_dir
                if status == "rejected"
                else (snapshot.active_workflow_previous_dir or snapshot.workflow_spec)
            )
        )
        rounded_switched = round(float(snapshot_switched), 3)
        if previous_dir and not any(abs(ts - rounded_switched) <= 1e-3 for _, ts in transitions):
            transitions.append((previous_dir, rounded_switched))
    transitions.sort(key=lambda pair: pair[1])
    return transitions
