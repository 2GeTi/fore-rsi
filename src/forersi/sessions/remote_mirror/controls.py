# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Local-to-remote control forwarding and workflow preference tracking for SSH mirrors.

Owns `MirrorControlForwarder` — the sole holder of synced `runtime/task/` file fingerprints and
last-synced operator workflow preferences across root, `subworkflows/*`, and `@inner/*` mirror
scopes — forwarding task revisions, fingerprinted `stop.json` clears, preference updates,
`.stop-request`, `.resume-request`, and `.account-control.jsonl` outboxes in order.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from forersi.agent_runtimes.account_profiles import REMOTE_ACCOUNT_CONTROL_FILENAME
from forersi.config import WorkflowConfig
from forersi.sessions.remote_mirror.storage import (
    AppliedDeltaBatch,
    TaskStopSummary,
    iter_mirror_workflow_roots,
    workflow_scope_prefix,
)
from forersi.utils.paths import write_private_bytes
from forersi.workflow_runtimes.exploration_pool.task_state import TASK_DIR_NAME, TASK_STOP_FILENAME
from forersi.workflow_runtimes.handoffs.quota_recovery import quota_auto_resume_preference
from forersi.workflow_runtimes.runtime.operator_pause import read_operator_pause_state
from forersi.workflow_runtimes.runtime.session_records import (
    resume_request_path,
    stop_request_path,
)

__all__ = [
    "CommandSender",
    "MirrorControlForwarder",
]


class CommandSender(Protocol):
    """Async control-command sink accepting one JSON payload and returning whether it was sent."""

    async def __call__(self, payload: Mapping[str, object]) -> bool: ...


@dataclass(frozen=True, slots=True)
class _LocalWorkflowPreferences:
    """Snapshot of operator-editable workflow preferences tracked across mirror scopes."""

    auto_resume_on_quota_reset: bool | None
    harness_name: str | None
    entry_model: str | None
    pause_at_cost_usd: float | None
    armed_for_next_resume: bool


class MirrorControlForwarder:
    """Track synced task/preference state and forward local TUI control actions over SSH.

    Forwarding order (strict two-pass protocol):
        Pass 1 (per root / subworkflow / `@inner` scope):
            push new `revision_<N>.json` --> send fingerprinted `clear_task_stop`
            --> send `update_workflow_preferences` (advancing local state only after send succeeds)
        Pass 2 (per scope):
            forward `.stop-request` --> forward `.resume-request`
            --> drain `.account-control.jsonl` line-by-line preserving concurrent trailing appends
        [send returns False / raises] --> preserve unconsumed markers & unsent outbox suffix
    """

    def __init__(self, mirror_directory: Path) -> None:
        self._mirror_directory = mirror_directory
        self._synced_task_files: dict[str, TaskStopSummary | None] = {}
        self._synced_preferences: dict[str, _LocalWorkflowPreferences] = {}

    def reconcile_after_delta(self, batch: AppliedDeltaBatch) -> None:
        """Update tracked task files and preferences from one committed `AppliedDeltaBatch`."""
        if batch.completed_initial:
            self._synced_task_files.clear()
            self._synced_preferences.clear()
        for removed_path in batch.removed_paths:
            self._synced_task_files.pop(removed_path, None)
        if batch.committed_task_files:
            self._synced_task_files.update(batch.committed_task_files)

        for subworkflow_name, target_root in iter_mirror_workflow_roots(self._mirror_directory):
            prefix = workflow_scope_prefix(subworkflow_name)
            if (
                batch.completed_initial
                or f"{prefix}runtime/workflow.json" in batch.changed_paths
                or f"{prefix}runtime/operator_pause.json" in batch.changed_paths
                or any(
                    path.startswith(f"{prefix}runtime/task/revision_")
                    for path in batch.changed_paths
                )
            ):
                self._synced_preferences[subworkflow_name] = _read_local_workflow_preferences(
                    target_root
                )

    async def forward_pending(self, send_command: CommandSender) -> None:
        """Forward pending revisions, `stop.json` clears, preferences, and stop/resume/account markers."""
        workflow_roots = iter_mirror_workflow_roots(self._mirror_directory)
        # Stage 1: deliver durable task revisions, stop clears, and preference updates before lifecycle signals.
        for subworkflow_name, target_root in workflow_roots:
            if not await self._forward_scope_state_changes(
                subworkflow_name, target_root, send_command
            ):
                return

        # Stage 2: consume transient stop/resume markers and account outbox lines only after send succeeds.
        for subworkflow_name, target_root in workflow_roots:
            if not await self._forward_scope_markers(subworkflow_name, target_root, send_command):
                return

    async def _forward_scope_state_changes(
        self,
        subworkflow_name: str,
        target_root: Path,
        send_command: CommandSender,
    ) -> bool:
        """Push new task revisions, `clear_task_stop`, and preference diffs for one workflow root."""
        prefix = workflow_scope_prefix(subworkflow_name)
        task_directory = target_root / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
        if task_directory.is_dir():
            for candidate in sorted(task_directory.glob("revision_*.json")):
                relative_key = f"{prefix}{candidate.relative_to(target_root).as_posix()}"
                if relative_key in self._synced_task_files:
                    continue
                try:
                    content_b64 = base64.b64encode(candidate.read_bytes()).decode("ascii")
                except OSError:
                    continue
                if not await send_command(
                    {
                        "cmd": "push_task_revision",
                        "subworkflow": subworkflow_name,
                        "filename": candidate.name,
                        "content_b64": content_b64,
                    }
                ):
                    return False
                self._synced_task_files[relative_key] = None

        stop_key = f"{prefix}{WorkflowConfig.RUNTIME_DIR_NAME}/{TASK_DIR_NAME}/{TASK_STOP_FILENAME}"
        if (
            stop_key in self._synced_task_files
            and not (task_directory / TASK_STOP_FILENAME).is_file()
        ):
            stop_summary = self._synced_task_files[stop_key]
            clear_command: dict[str, object] = {
                "cmd": "clear_task_stop",
                "subworkflow": subworkflow_name,
            }
            if stop_summary is not None:
                clear_command["cause"] = stop_summary.cause
                clear_command["revision_number"] = stop_summary.revision_number
            if not await send_command(clear_command):
                return False
            self._synced_task_files.pop(stop_key, None)

        current_preferences = _read_local_workflow_preferences(target_root)
        previous_preferences = self._synced_preferences.get(subworkflow_name)
        if previous_preferences is not None and current_preferences != previous_preferences:
            preference_command: dict[str, object] = {
                "cmd": "update_workflow_preferences",
                "subworkflow": subworkflow_name,
                "harness": current_preferences.harness_name,
                "entry_model": current_preferences.entry_model,
            }
            if current_preferences.auto_resume_on_quota_reset is not None:
                preference_command["auto_resume_on_quota_reset"] = (
                    current_preferences.auto_resume_on_quota_reset
                )
            if (
                current_preferences.pause_at_cost_usd,
                current_preferences.armed_for_next_resume,
            ) != (
                previous_preferences.pause_at_cost_usd,
                previous_preferences.armed_for_next_resume,
            ):
                preference_command["has_pause_at_cost"] = True
                preference_command["pause_at_cost_usd"] = current_preferences.pause_at_cost_usd
                preference_command["armed_for_next_resume"] = (
                    current_preferences.armed_for_next_resume
                )
            if not await send_command(preference_command):
                return False
            self._synced_preferences[subworkflow_name] = current_preferences
        return True

    async def _forward_scope_markers(
        self,
        subworkflow_name: str,
        target_root: Path,
        send_command: CommandSender,
    ) -> bool:
        """Forward `.stop-request`, `.resume-request`, and `.account-control.jsonl` for one scope."""
        stop_file = stop_request_path(target_root)
        stop_mode = _read_marker_mode(stop_file, fallback="pause")
        if stop_mode is not None:
            if not await send_command(
                {
                    "cmd": "stop_request",
                    "subworkflow": subworkflow_name,
                    "mode": "finish" if stop_mode == "finish" else "pause",
                }
            ):
                return False
            with suppress(OSError):
                stop_file.unlink(missing_ok=True)

        resume_file = resume_request_path(target_root)
        resume_mode = _read_marker_mode(resume_file, fallback="resume")
        if resume_mode is not None:
            if not await send_command(
                {
                    "cmd": "resume_request",
                    "subworkflow": subworkflow_name,
                    "preserve_pause_at_cost": resume_mode
                    in ("resume_preserve_pause", "auto_resume"),
                }
            ):
                return False
            with suppress(OSError):
                resume_file.unlink(missing_ok=True)

        account_outbox = (
            target_root / WorkflowConfig.RUNTIME_DIR_NAME / REMOTE_ACCOUNT_CONTROL_FILENAME
        )
        return await _flush_account_control_outbox(
            account_outbox,
            subworkflow_name=subworkflow_name,
            send_command=send_command,
        )


def _read_local_workflow_preferences(workflow_directory: Path) -> _LocalWorkflowPreferences:
    """Read operator-editable auto-resume, harness/model, and pause-at-cost preferences."""
    auto_resume = quota_auto_resume_preference(workflow_directory)
    harness_name: str | None = None
    entry_model: str | None = None
    record_file = (
        workflow_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        if record_file.is_file():
            raw_record = json.loads(record_file.read_text(encoding="utf-8"))
            if isinstance(raw_record, dict):
                raw_harness = raw_record.get("harness")
                if isinstance(raw_harness, str) and raw_harness:
                    harness_name = raw_harness
                raw_entry_model = raw_record.get("entry_model")
                if isinstance(raw_entry_model, str) and raw_entry_model:
                    entry_model = raw_entry_model
    operator_pause = read_operator_pause_state(workflow_directory)
    return _LocalWorkflowPreferences(
        auto_resume_on_quota_reset=auto_resume,
        harness_name=harness_name,
        entry_model=entry_model,
        pause_at_cost_usd=operator_pause.pause_at_cost_usd,
        armed_for_next_resume=operator_pause.armed_for_next_resume,
    )


def _read_marker_mode(marker_file: Path, *, fallback: str) -> str | None:
    """Read a lowercase control mode from `marker_file`, returning `None` if absent."""
    if not marker_file.is_file():
        return None
    try:
        return marker_file.read_text(encoding="utf-8", errors="replace").strip().lower()
    except FileNotFoundError:
        return None
    except OSError:
        return fallback


async def _flush_account_control_outbox(
    account_outbox: Path,
    *,
    subworkflow_name: str,
    send_command: CommandSender,
) -> bool:
    """Forward queued `.account-control.jsonl` lines while preserving concurrent appends and unsent suffixes."""
    if not account_outbox.is_file():
        return True
    try:
        raw_text = account_outbox.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True
    raw_lines = raw_text.splitlines()
    sent_prefix = 0
    send_failed = False
    try:
        for index, raw_line in enumerate(raw_lines):
            cleaned = raw_line.strip()
            if not cleaned:
                sent_prefix = index + 1
                continue
            payload_b64 = base64.b64encode(cleaned.encode("utf-8")).decode("ascii")
            if not await send_command(
                {
                    "cmd": "account_control",
                    "subworkflow": subworkflow_name,
                    "payload_b64": payload_b64,
                }
            ):
                send_failed = True
                break
            sent_prefix = index + 1
    finally:
        if sent_prefix == len(raw_lines):
            with suppress(OSError):
                current_text = account_outbox.read_text(encoding="utf-8", errors="replace")
                if current_text == raw_text:
                    account_outbox.unlink(missing_ok=True)
                elif current_text.startswith(raw_text):
                    trailing = current_text[len(raw_text) :]
                    if trailing.strip():
                        write_private_bytes(account_outbox, trailing.encode("utf-8"))
                    else:
                        account_outbox.unlink(missing_ok=True)
        elif sent_prefix > 0:
            remaining_lines = raw_lines[sent_prefix:]
            with suppress(OSError):
                current_text = account_outbox.read_text(encoding="utf-8", errors="replace")
                trailing = (
                    current_text[len(raw_text) :] if current_text.startswith(raw_text) else ""
                )
                unsent_text = "\n".join(remaining_lines) + "\n" + trailing
                write_private_bytes(account_outbox, unsent_text.encode("utf-8"))
    return not send_failed
