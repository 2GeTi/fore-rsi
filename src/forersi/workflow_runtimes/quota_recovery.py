# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-idle-token rolling-quota reset countdown and automatic checkpoint resume helpers.

When a session pauses in `WorkflowState.STOPPED` due to a rolling provider/model quota window
(for example `Resets in 1h47m`, or a rate-limit pause without an explicit duration), ForeRSI
recovers automatically across three symmetric execution modes without burning idle LLM tokens:

    [1] Attached TUI viewer (`WorkProgressApp`):
        monitors both the root session and any managed detached inner sessions, resuming from
        checkpoint once `init_eta + QUOTA_AUTO_RESUME_GRACE_SECONDS` elapses.
    [2] Outer `RsiDefaultWorkflow` zero-token `SessionMonitor` poll (`refresh_combined_budget_usage`):
        resumes any quota-paused detached inner session even when run headlessly via `--detach`.
    [3] Standalone unattached / closed-window daemon (`sessions.host` exit hook):
        `spawn_detached_quota_resume_watcher` launches a lightweight windowless timer process
        that sleeps until the reset window elapses (exiting early if the session is manually
        resumed, stopped, or deleted) and invokes `forersi resume --detach`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.task_state import read_task_stop

__all__ = [
    "DEFAULT_QUOTA_FALLBACK_RESET_SECONDS",
    "MAX_QUOTA_WATCHER_WAIT_SECONDS",
    "QUOTA_AUTO_RESUME_GRACE_SECONDS",
    "QUOTA_AUTO_RESUME_LOCK_NAME",
    "QUOTA_RESET_ETA_RE",
    "is_rolling_quota_stop_reason",
    "parse_reset_eta_seconds",
    "quota_auto_resume_due_signature",
    "quota_reset_remaining_seconds",
    "spawn_detached_quota_resume_watcher",
    "spawn_detached_session_resume",
]

QUOTA_RESET_ETA_RE = re.compile(r"Resets?\s+in\s+([0-9hms\s]+)", flags=re.IGNORECASE)
QUOTA_AUTO_RESUME_GRACE_SECONDS = 15.0
DEFAULT_QUOTA_FALLBACK_RESET_SECONDS = 1800.0
MAX_QUOTA_WATCHER_WAIT_SECONDS = 21600.0
QUOTA_AUTO_RESUME_LOCK_NAME = ".quota-auto-resume.json"

ROLLING_QUOTA_KEYWORDS = (
    "quota",
    "billing limit",
    "insufficient_quota",
    "rate limit",
    "usage limit",
)


def parse_reset_eta_seconds(raw_eta: str) -> float | None:
    """Parse a `Resets in 1h47m39s` / `45m` / `30s` duration string into total seconds."""
    matches = re.findall(r"(\d+)\s*([hms])", raw_eta.lower())
    if not matches:
        return None
    total = 0.0
    for amount_str, unit in matches:
        amount = int(amount_str)
        if unit == "h":
            total += amount * 3600.0
        elif unit == "m":
            total += amount * 60.0
        elif unit == "s":
            total += float(amount)
    return total if total > 0.0 else None


def is_rolling_quota_stop_reason(stop_reason: str | None) -> bool:
    """Return whether `stop_reason` represents an auto-recoverable provider/model quota window."""
    if not stop_reason:
        return False
    lower = " ".join(stop_reason.split()).lower()
    if "per-harness budget reached" in lower or "paused by user request" in lower:
        return False
    return any(kw in lower for kw in ROLLING_QUOTA_KEYWORDS)


def quota_reset_remaining_seconds(
    session_directory: Path,
    *,
    now_epoch: float | None = None,
) -> tuple[float, tuple[int, int]] | None:
    """Return `(seconds_until_auto_resume, wf_sig)` for a quota-paused session, or `None`."""
    record_path = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    try:
        st = record_path.stat()
        raw_record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw_record, dict):
        return None
    if str(raw_record.get("state") or "") != WorkflowState.STOPPED.value:
        return None
    if raw_record.get("standby_live"):
        return None
    if read_task_stop(session_directory) is not None:
        return None
    stop_reason = str(raw_record.get("stop_reason") or "").strip()
    if not is_rolling_quota_stop_reason(stop_reason):
        return None

    eta_match = QUOTA_RESET_ETA_RE.search(stop_reason)
    parsed_eta = parse_reset_eta_seconds(eta_match.group(1)) if eta_match else None
    wait_window = (
        parsed_eta if parsed_eta is not None else DEFAULT_QUOTA_FALLBACK_RESET_SECONDS
    ) + QUOTA_AUTO_RESUME_GRACE_SECONDS
    paused_at = st.st_mtime_ns / 1_000_000_000.0
    now_ts = time.time() if now_epoch is None else now_epoch
    remaining = wait_window - max(0.0, now_ts - paused_at)
    return remaining, (st.st_mtime_ns, st.st_size)


def quota_auto_resume_due_signature(
    session_directory: Path,
    *,
    now_epoch: float | None = None,
) -> tuple[int, int] | None:
    """Return `workflow.json` `(mtime_ns, size)` when a quota-paused session is due to auto-resume."""
    info = quota_reset_remaining_seconds(session_directory, now_epoch=now_epoch)
    if info is None:
        return None
    remaining, wf_sig = info
    return wf_sig if remaining <= 0.0 else None


def spawn_detached_session_resume(session_name: str, output_dir: Path) -> bool:
    """Launch `forersi resume --detach` for `session_name` in a windowless background process."""
    try:
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "forersi",
                "resume",
                "--detach",
                "--session",
                session_name,
                "--output-dir",
                str(output_dir.resolve()),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=(os.name != "nt"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        return True
    except OSError:
        return False


def spawn_detached_quota_resume_watcher(session_name: str, session_directory: Path) -> bool:
    """Spawn a zero-token timer process to auto-resume an unattached quota-paused session."""
    if os.environ.get("FORERSI_SANDBOX_ID") and os.environ.get("FORERSI_TEST_QUOTA_WATCHER") != "1":
        return False
    # Internal `<parent>/subworkflows/<name>` sidecars are owned in-process by their parent session.
    if session_directory.resolve().parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
        return False
    info = quota_reset_remaining_seconds(session_directory)
    if info is None:
        return False
    remaining, wf_sig = info
    if remaining > MAX_QUOTA_WATCHER_WAIT_SECONDS:
        return False

    lock_path = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / QUOTA_AUTO_RESUME_LOCK_NAME
    if lock_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            existing = json.loads(lock_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and existing.get("wf_sig") == list(wf_sig):
                return False

    try:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "forersi.workflow_runtimes.quota_recovery",
                session_name,
                str(session_directory.resolve()),
                str(wf_sig[0]),
                str(wf_sig[1]),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=(os.name != "nt"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        write_private_text(
            lock_path,
            json.dumps({"pid": proc.pid, "wf_sig": list(wf_sig)}) + "\n",
        )
        return True
    except OSError:
        return False


def run_quota_resume_watcher_cli(argv: list[str]) -> int:
    """Sleep at zero tokens until `expected_sig` reaches its quota reset window, then resume."""
    if len(argv) != 4:
        return 2
    session_name, raw_dir, raw_mtime, raw_size = argv
    session_dir = Path(raw_dir).resolve()
    expected_sig = (int(raw_mtime), int(raw_size))
    lock_path = session_dir / WorkflowConfig.RUNTIME_DIR_NAME / QUOTA_AUTO_RESUME_LOCK_NAME
    deadline = time.monotonic() + MAX_QUOTA_WATCHER_WAIT_SECONDS
    try:
        while time.monotonic() < deadline:
            info = quota_reset_remaining_seconds(session_dir)
            if info is None:
                return 0
            remaining, cur_sig = info
            if cur_sig != expected_sig:
                return 0
            if remaining <= 0.0:
                spawn_detached_session_resume(session_name, session_dir.parent)
                return 0
            time.sleep(min(15.0, max(0.5, remaining)))
        return 0
    finally:
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            if lock_path.is_file():
                data = json.loads(lock_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("wf_sig") == list(expected_sig):
                    lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(run_quota_resume_watcher_cli(sys.argv[1:]))
