# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Live `.watchdog-audit-active` marker lifecycle preventing race conditions with `.workflow-switch`."""

from __future__ import annotations

import json
import os
from contextlib import suppress
from pathlib import Path

import psutil

from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.utils.process import process_create_time
from forersi.workflow_runtimes.session_location import current_host_name

__all__ = [
    "clear_watchdog_audit_active_marker",
    "reconcile_watchdog_audit_marker",
    "write_watchdog_audit_active_marker",
]

WATCHDOG_AUDIT_ACTIVE_FILENAME = ".watchdog-audit-active"


def write_watchdog_audit_active_marker(
    target_dir: Path,
    *,
    sidecar_session_dir: Path,
) -> None:
    """Write `<target_dir>/runtime/.watchdog-audit-active` so live `.workflow-switch` awaits blind `Checker`."""
    resolved_target = target_dir.expanduser().resolve()
    runtime_dir = resolved_target / WorkflowConfig.RUNTIME_DIR_NAME
    marker_path = runtime_dir / WATCHDOG_AUDIT_ACTIVE_FILENAME
    current_pid = os.getpid()
    created_at: float | None = None
    with suppress(OSError, psutil.Error):
        created_at = process_create_time(psutil.Process(current_pid))
    payload: dict[str, object] = {
        "pid": current_pid,
        "host_name": current_host_name(),
        "target_session": str(resolved_target),
        "sidecar_session": str(sidecar_session_dir.expanduser().resolve()),
        "had_workflow_switch": (runtime_dir / ".workflow-switch").is_file(),
    }
    if created_at is not None:
        payload["process_created_at"] = created_at
    with suppress(OSError):
        write_private_text(
            marker_path,
            json.dumps(payload, ensure_ascii=False) + "\n",
        )


def clear_watchdog_audit_active_marker(target_dir: Path) -> None:
    """Remove `<target_dir>/runtime/.watchdog-audit-active` after an audit settles or rolls back."""
    marker_path = (
        target_dir.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WATCHDOG_AUDIT_ACTIVE_FILENAME
    )
    with suppress(OSError):
        marker_path.unlink(missing_ok=True)


def reconcile_watchdog_audit_marker(target_dir: Path) -> tuple[bool, Path | None]:
    """Check `<target_dir>/runtime/.watchdog-audit-active`, cleaning stale markers and unapproved `.workflow-switch`.

    Reconciliation flow:
        marker missing / corrupt --> remove marker -> `(False, None)`
        recorded `target_session` != `target_dir` (copied foreign session)
            --> remove stale foreign marker (preserve any new `.workflow-switch`) -> `(False, None)`
        same target session
            +-- owning PID still live & matches `process_created_at` --> `(True, sidecar_dir)`
            +-- owning PID exited --> remove unapproved `.workflow-switch` if `had_workflow_switch`
                                      was `False` -> remove marker -> `(False, sidecar_dir)`
    """
    resolved_target = target_dir.expanduser().resolve()
    runtime_dir = resolved_target / WorkflowConfig.RUNTIME_DIR_NAME
    marker_path = runtime_dir / WATCHDOG_AUDIT_ACTIVE_FILENAME
    if not marker_path.is_file():
        return False, None
    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        with suppress(OSError):
            marker_path.unlink(missing_ok=True)
        return False, None
    if not isinstance(payload, dict):
        with suppress(OSError):
            marker_path.unlink(missing_ok=True)
        return False, None
    raw_host_name = payload.get("host_name")
    host_changed = bool(
        isinstance(raw_host_name, str)
        and raw_host_name.strip()
        and raw_host_name.strip() != current_host_name()
    )
    raw_recorded_target = payload.get("target_session")
    copied_from_other_target = host_changed
    if (
        not copied_from_other_target
        and isinstance(raw_recorded_target, str)
        and raw_recorded_target.strip()
    ):
        with suppress(OSError):
            copied_from_other_target = (
                Path(raw_recorded_target).expanduser().resolve() != resolved_target
            )
    raw_sidecar = payload.get("sidecar_session")
    sidecar_dir = (
        Path(raw_sidecar).expanduser().resolve()
        if isinstance(raw_sidecar, str) and raw_sidecar.strip() and not copied_from_other_target
        else None
    )
    if not copied_from_other_target:
        raw_pid = payload.get("pid")
        expected_created = payload.get("process_created_at")
        if isinstance(raw_pid, int) and raw_pid > 0 and psutil.pid_exists(raw_pid):
            try:
                live_process = psutil.Process(raw_pid)
                if live_process.status() != psutil.STATUS_ZOMBIE and (
                    not isinstance(expected_created, (int, float))
                    or abs(process_create_time(live_process) - float(expected_created)) <= 2.0
                ):
                    return True, sidecar_dir
            except psutil.AccessDenied:
                if not isinstance(expected_created, (int, float)):
                    return True, sidecar_dir
            except psutil.Error:
                pass
    if not copied_from_other_target and payload.get("had_workflow_switch") is False:
        with suppress(OSError):
            (runtime_dir / ".workflow-switch").unlink(missing_ok=True)
    with suppress(OSError):
        marker_path.unlink(missing_ok=True)
    return False, sidecar_dir
