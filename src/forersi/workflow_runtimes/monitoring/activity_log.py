# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Structured per-member turn and node-segment activity ledger (`runtime/activity.jsonl`).

`BaseAgent` and `BaseWorkflow` are the sole writers of `<session>/runtime/activity.jsonl`,
recording exact `[start_seconds, end_seconds]` intervals on the pause-excluded session active
clock whenever an LLM turn attempt or mid-turn node binding segment closes. Attached sidecars
(`sidecar-watchdog`, `sidecar-checker`) write directly to their parent session's ledger on the
parent's active clock so `reporting.activity_lanes` never parses `workflow.log` prose or
private harness transcript files.
"""

from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from loguru import logger

from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_bytes
from forersi.workflow_runtimes.types import VALID_ROLE_ACTIVITY_KINDS, RoleActivityKind

ACTIVITY_LOG_FILENAME = "activity.jsonl"
_MAX_ACTIVITY_LOG_BYTES = 16 * 1024 * 1024
_COMPACTED_ACTIVITY_LOG_BYTES = 8 * 1024 * 1024
_ACTIVITY_APPEND_LOCK = threading.Lock()

__all__ = [
    "ACTIVITY_LOG_FILENAME",
    "ActivityRecord",
    "append_activity_record",
    "normalize_role_activity_kind",
    "read_activity_records",
]


@dataclass(frozen=True, slots=True)
class ActivityRecord:
    """One runtime-recorded active interval for `(workgroup, agent)` on the session active clock."""

    workgroup: str
    agent: str
    role: str
    kind: RoleActivityKind
    step: str
    node_ids: tuple[str, ...]
    start_seconds: float
    end_seconds: float
    is_intervention: bool = False
    pre_clock_seconds: float = 0.0


def normalize_role_activity_kind(
    raw: object, *, default: RoleActivityKind = "working"
) -> RoleActivityKind:
    """Validate `raw` against `VALID_ROLE_ACTIVITY_KINDS`, falling back to `default`."""
    if isinstance(raw, str) and raw in VALID_ROLE_ACTIVITY_KINDS:
        return cast("RoleActivityKind", raw)
    return default


def _compact_activity_log(target: Path, file_size: int) -> None:
    """Keep the newest newline-aligned tail when `activity.jsonl` exceeds `_MAX_ACTIVITY_LOG_BYTES`."""
    keep_bytes = min(file_size, _COMPACTED_ACTIVITY_LOG_BYTES)
    offset = max(0, file_size - keep_bytes)
    with target.open("rb") as stream:
        stream.seek(offset)
        tail = stream.read()
    if offset > 0:
        nl_idx = tail.find(b"\n")
        if nl_idx == -1:
            return
        tail = tail[nl_idx + 1 :]
    if tail:
        write_private_bytes(target, tail)


def append_activity_record(runtime_directory: Path, record: ActivityRecord) -> None:
    """Append one structured `ActivityRecord` line to `<runtime_directory>/activity.jsonl`."""
    pre_clock = (
        max(0.0, float(record.pre_clock_seconds))
        if math.isfinite(float(record.pre_clock_seconds))
        else 0.0
    )
    if record.end_seconds <= record.start_seconds and pre_clock <= 0.0:
        return
    payload: dict[str, object] = {
        "workgroup": record.workgroup,
        "agent": record.agent,
        "role": record.role,
        "kind": record.kind,
        "step": record.step,
        "node_ids": list(record.node_ids),
        "start_seconds": round(float(record.start_seconds), 3),
        "end_seconds": round(float(record.end_seconds), 3),
    }
    if record.is_intervention:
        payload["is_intervention"] = True
    if pre_clock > 0.0:
        payload["pre_clock_seconds"] = round(pre_clock, 3)
    encoded = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )

    target = runtime_directory / ACTIVITY_LOG_FILENAME
    with _ACTIVITY_APPEND_LOCK:
        try:
            runtime_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
            fd = os.open(target, flags, 0o600)
            file_size = 0
            try:
                view = memoryview(encoded)
                written = 0
                while written < len(view):
                    chunk_written = os.write(fd, view[written:])
                    if chunk_written <= 0:
                        raise OSError("Short write (0 bytes) while appending activity record")
                    written += chunk_written
                file_size = os.fstat(fd).st_size
            finally:
                os.close(fd)
            if file_size > _MAX_ACTIVITY_LOG_BYTES:
                _compact_activity_log(target, file_size)
        except OSError as error:
            logger.warning("Failed to append activity record to {}: {}", target, error)


def read_activity_records(session_directory: Path) -> tuple[ActivityRecord, ...]:
    """Read structured `ActivityRecord` rows from `<session_directory>/runtime/activity.jsonl`."""
    path = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / ACTIVITY_LOG_FILENAME
    if not path.is_file():
        return ()
    records: list[ActivityRecord] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for raw_line in stream:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                workgroup = str(obj.get("workgroup") or "").strip()
                agent = str(obj.get("agent") or "").strip()
                role = str(obj.get("role") or "").strip()
                start_raw = obj.get("start_seconds")
                end_raw = obj.get("end_seconds")
                if (
                    not workgroup
                    or not agent
                    or not isinstance(start_raw, int | float)
                    or not isinstance(end_raw, int | float)
                ):
                    continue
                start_s = max(0.0, float(start_raw))
                end_s = float(end_raw)
                pre_raw = obj.get("pre_clock_seconds", 0.0)
                pre_clock_s = (
                    max(0.0, float(pre_raw))
                    if isinstance(pre_raw, int | float) and math.isfinite(float(pre_raw))
                    else 0.0
                )
                if end_s <= start_s and pre_clock_s <= 0.0:
                    continue
                raw_nodes = obj.get("node_ids")
                node_ids = (
                    tuple(
                        str(nid).strip().lstrip("#")
                        for nid in raw_nodes
                        if isinstance(nid, str | int) and str(nid).strip()
                    )
                    if isinstance(raw_nodes, list)
                    else ()
                )
                records.append(
                    ActivityRecord(
                        workgroup=workgroup,
                        agent=agent,
                        role=role or agent,
                        kind=normalize_role_activity_kind(obj.get("kind")),
                        step=str(obj.get("step") or ""),
                        node_ids=node_ids,
                        start_seconds=start_s,
                        end_seconds=end_s,
                        is_intervention=bool(obj.get("is_intervention", False)),
                        pre_clock_seconds=pre_clock_s,
                    )
                )
    except OSError:
        return ()
    return tuple(records)
