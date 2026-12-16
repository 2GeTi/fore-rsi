# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-idle-token rolling-quota reset countdown and automatic checkpoint resume orchestration.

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
import math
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
    "AUTH_STOP_KEYWORDS",
    "DEFAULT_QUOTA_FALLBACK_RESET_SECONDS",
    "QUOTA_AUTO_RESUME_GRACE_SECONDS",
    "QUOTA_RESET_ETA_RE",
    "ROLLING_QUOTA_KEYWORDS",
    "compact_reset_eta",
    "is_quota_auto_resume_enabled",
    "parse_quota_stop_actor_and_model",
    "parse_reset_eta_seconds",
    "quota_auto_resume_due_signature",
    "read_saved_paused_at_epoch",
    "spawn_detached_quota_resume_watcher",
    "spawn_detached_session_resume",
    "toggle_quota_auto_resume",
]

QUOTA_MEMBER_MODEL_RE = re.compile(
    r"(?:Model quota or billing limit reached on\s+([^\s(]+)\s*\(([^)]+)\)|Per-harness budget reached\s*\(([^)]+)\))",
    flags=re.IGNORECASE,
)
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
AUTH_STOP_KEYWORDS = (
    "not signed in",
    "credentials",
    "authenticate",
    "authentication",
    "sign in",
    "login",
    "unauthorized",
)


def spawn_detached_quota_resume_watcher(session_name: str, session_directory: Path) -> bool:
    """Spawn a zero-token timer process to auto-resume an unattached quota-paused session.

    Watcher launch flow:
        verify standalone session (not sandbox test & not `<parent>/subworkflows/<name>`)
          --> verify `is_quota_auto_resume_enabled` & bounded `quota_reset_remaining_seconds`
          --> deduplicate against `.quota-auto-resume.json` matching `workflow.json` signature
          --> spawn detached `python -m forersi.workflow_runtimes.quota_recovery` & write lock file
    """
    if os.environ.get("FORERSI_SANDBOX_ID") and os.environ.get("FORERSI_TEST_QUOTA_WATCHER") != "1":
        return False
    # Internal `<parent>/subworkflows/<name>` sidecars are owned in-process by their parent session,
    # and local `--ssh` mirror directories delegate quota recovery to the remote host.
    if session_directory.resolve().parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
        return False
    record_path = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        if record_path.is_file():
            raw_record = json.loads(record_path.read_text(encoding="utf-8"))
            if isinstance(raw_record, dict) and raw_record.get("remote_ssh_target"):
                return False
    if not is_quota_auto_resume_enabled(session_directory):
        return False
    countdown = quota_reset_remaining_seconds(session_directory)
    if countdown is None:
        return False
    remaining_seconds, workflow_signature = countdown
    if remaining_seconds > MAX_QUOTA_WATCHER_WAIT_SECONDS:
        return False

    lock_path = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / QUOTA_AUTO_RESUME_LOCK_NAME
    if lock_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            existing = json.loads(lock_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and existing.get("wf_sig") == list(workflow_signature):
                return False

    try:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "forersi.workflow_runtimes.quota_recovery",
                session_name,
                str(session_directory.resolve()),
                str(workflow_signature[0]),
                str(workflow_signature[1]),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=(os.name != "nt"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        write_private_text(
            lock_path,
            json.dumps({"pid": process.pid, "wf_sig": list(workflow_signature)}) + "\n",
        )
        return True
    except OSError:
        return False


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


def set_quota_auto_resume_enabled(
    session_directory: Path,
    enabled: bool,
    *,
    session_name: str | None = None,
) -> bool:
    """Persist `auto_resume_on_quota_reset` across `Task` revisions and `runtime/workflow.json`.

    Preserves `workflow.json` modification timestamps so pause-countdown clocks anchored on `mtime`
    are not reset when the user toggles auto-resume while paused, and spawns the background watcher
    immediately when `enabled` is `True`.
    """
    # Break import cycle with workflow_runtimes.task.
    from forersi.workflow_runtimes.task import Task

    resolved_directory = session_directory.resolve()
    task_store = Task(resolved_directory, auto_start_clock=False)
    if (
        (current_revision := task_store.current_task) is not None
        and current_revision.task_submission.constraints.auto_resume_on_quota_reset != enabled
    ):
        updated_constraints = current_revision.task_submission.constraints.model_copy(
            update={"auto_resume_on_quota_reset": enabled}
        )
        with suppress(ValueError):
            task_store.publish_task(
                current_revision.task_submission.model_copy(
                    update={"constraints": updated_constraints}
                ),
                allow_clear_stop=True,
            )

    record_path = (
        resolved_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    if record_path.is_file():
        with suppress(OSError, ValueError):
            original_stat = record_path.stat()
            raw_record = json.loads(record_path.read_text(encoding="utf-8"))
            if (
                isinstance(raw_record, dict)
                and raw_record.get("auto_resume_on_quota_reset") != enabled
                and str(raw_record.get("state") or "") != WorkflowState.RUNNING.value
            ):
                raw_record["auto_resume_on_quota_reset"] = enabled
                write_private_text(
                    record_path,
                    json.dumps(raw_record, indent=2, ensure_ascii=False) + "\n",
                )
                os.utime(record_path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    if enabled:
        spawn_detached_quota_resume_watcher(
            session_name or resolved_directory.name,
            resolved_directory,
        )
    return enabled


def toggle_quota_auto_resume(session_directory: Path) -> bool:
    """Flip `auto_resume_on_quota_reset` for `session_directory` and return the updated boolean."""
    resolved_directory = session_directory.resolve()
    return set_quota_auto_resume_enabled(
        resolved_directory,
        not is_quota_auto_resume_enabled(resolved_directory),
    )


def quota_auto_resume_due_signature(
    session_directory: Path,
    *,
    now_epoch: float | None = None,
    fallback_enabled: bool = False,
) -> tuple[int, int] | None:
    """Return `workflow.json` `(mtime_ns, size)` when an opted-in quota-paused session is due to resume."""
    if not (is_quota_auto_resume_enabled(session_directory) or fallback_enabled):
        return None
    countdown = quota_reset_remaining_seconds(session_directory, now_epoch=now_epoch)
    if countdown is None:
        return None
    remaining_seconds, workflow_signature = countdown
    return workflow_signature if remaining_seconds <= 0.0 else None


def quota_reset_remaining_seconds(
    session_directory: Path,
    *,
    now_epoch: float | None = None,
) -> tuple[float, tuple[int, int]] | None:
    """Return `(seconds_until_auto_resume, workflow_signature)` for a quota-paused session, or `None`."""
    record_path = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    try:
        record_stat = record_path.stat()
        raw_record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw_record, dict):
        return None
    if str(raw_record.get("state") or "") != WorkflowState.STOPPED.value:
        return None
    if is_standby_viewer_live(raw_record):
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
    saved_paused_at = raw_record.get("paused_at")
    if (
        isinstance(saved_paused_at, int | float)
        and not isinstance(saved_paused_at, bool)
        and math.isfinite(float(saved_paused_at))
        and float(saved_paused_at) > 0.0
    ):
        paused_at = float(saved_paused_at)
    else:
        paused_at = record_stat.st_mtime_ns / 1_000_000_000.0
    current_epoch = time.time() if now_epoch is None else now_epoch
    remaining_seconds = wait_window - max(0.0, current_epoch - paused_at)
    return remaining_seconds, (record_stat.st_mtime_ns, record_stat.st_size)


def is_quota_auto_resume_enabled(session_directory: Path) -> bool:
    """Return whether `session_directory` opted into automatic resume after a quota reset window."""
    revision_flag: bool | None = None
    revision_mtime = -1
    task_directory = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "task"
    if task_directory.is_dir():
        latest_revision_number = -1
        latest_revision_path: Path | None = None
        with suppress(OSError):
            for entry in task_directory.iterdir():
                if entry.name.startswith("revision_") and entry.name.endswith(".json"):
                    stem_number = entry.name.removeprefix("revision_").removesuffix(".json")
                    if stem_number.isdecimal() and int(stem_number) > latest_revision_number:
                        latest_revision_number = int(stem_number)
                        latest_revision_path = entry
        if latest_revision_path is not None:
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                revision_mtime = latest_revision_path.stat().st_mtime_ns
                revision_raw = json.loads(latest_revision_path.read_text(encoding="utf-8"))
                if isinstance(revision_raw, dict):
                    submission = revision_raw.get("task_submission", revision_raw)
                    if isinstance(submission, dict):
                        constraints = submission.get("constraints")
                        if isinstance(constraints, dict) and isinstance(
                            constraints.get("auto_resume_on_quota_reset"), bool
                        ):
                            revision_flag = bool(constraints["auto_resume_on_quota_reset"])

    record_flag: bool | None = None
    record_mtime = -1
    record_path = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        record_mtime = record_path.stat().st_mtime_ns
        raw_record = json.loads(record_path.read_text(encoding="utf-8"))
        if isinstance(raw_record, dict) and isinstance(
            raw_record.get("auto_resume_on_quota_reset"), bool
        ):
            record_flag = bool(raw_record["auto_resume_on_quota_reset"])

    if revision_flag is not None and record_flag is not None:
        return record_flag if record_mtime >= revision_mtime else revision_flag
    if revision_flag is not None:
        return revision_flag
    if record_flag is not None:
        return record_flag
    return False


def read_saved_paused_at_epoch(session_directory: Path) -> float | None:
    """Return explicit `paused_at` epoch seconds from `runtime/workflow.json`, or `mtime` fallback."""
    record_path = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    try:
        record_stat = record_path.stat()
        raw_record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if isinstance(raw_record, dict):
        saved_paused_at = raw_record.get("paused_at")
        if (
            isinstance(saved_paused_at, int | float)
            and not isinstance(saved_paused_at, bool)
            and math.isfinite(float(saved_paused_at))
            and float(saved_paused_at) > 0.0
        ):
            return float(saved_paused_at)
    return record_stat.st_mtime_ns / 1_000_000_000.0


def is_standby_viewer_live(raw_record: dict[str, object]) -> bool:
    """Return whether `raw_record` currently has an attached live `WorkProgressApp` standby host."""
    if raw_record.get("standby_live"):
        return True
    # Break import cycle with workflow_runtimes.workflow_runner.
    from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

    standby_pid = raw_record.get("standby_pid")
    standby_created_at = raw_record.get("standby_created_at")
    if not WorkflowRunner.has_valid_process_identity(standby_pid, standby_created_at):
        return False
    assert isinstance(standby_pid, int) and isinstance(standby_created_at, int | float)
    return (
        WorkflowRunner.matching_workflow_process(standby_pid, float(standby_created_at)) is not None
    )


def is_rolling_quota_stop_reason(stop_reason: str | None) -> bool:
    """Return whether `stop_reason` represents an auto-recoverable provider/model quota window."""
    if not stop_reason:
        return False
    lower = " ".join(stop_reason.split()).lower()
    if "per-harness budget reached" in lower or "paused by user request" in lower:
        return False
    return any(keyword in lower for keyword in ROLLING_QUOTA_KEYWORDS)


def parse_quota_stop_actor_and_model(raw_reason: str) -> tuple[str, str]:
    """Extract `(member_label, model_or_harness)` from a canonical quota or harness-cap stop string."""
    match = QUOTA_MEMBER_MODEL_RE.search(raw_reason)
    if match is None:
        return ("", "")
    member = (match.group(1) or "").strip()
    model = (match.group(2) or match.group(3) or "").strip()
    return (member, model)


def parse_reset_eta_seconds(raw_eta: str) -> float | None:
    """Parse a `Resets in 1h47m39s` / `45m` / `30s` duration string into total seconds."""
    matches = re.findall(r"(\d+)\s*([hms])", raw_eta.lower())
    if not matches:
        return None
    total_seconds = 0.0
    for amount_text, unit in matches:
        amount = int(amount_text)
        if unit == "h":
            total_seconds += amount * 3600.0
        elif unit == "m":
            total_seconds += amount * 60.0
        elif unit == "s":
            total_seconds += float(amount)
    return total_seconds if total_seconds > 0.0 else None


def compact_reset_eta(raw_eta: str) -> str:
    """Trim trailing seconds from long countdowns (`2h53m37s` -> `2h53m`) for human display."""
    compact = "".join(raw_eta.split())
    if "h" in compact and "m" in compact and compact.endswith("s"):
        minute_index = compact.find("m")
        return compact[: minute_index + 1]
    return compact


def run_quota_resume_watcher_cli(argv: list[str]) -> int:
    """Execute quota preference persistence, paused-stop finalization, or zero-token reset watch.

    CLI modes:
        --set-auto-resume <session_name> <session_dir> <0|1>
            --> persist `auto_resume_on_quota_reset` & arm background watcher
        --finalize-paused-stop <session_dir>
            --> run `wf_cls.finalize_paused_session_stop` & clear `.stop-request`
        <session_name> <session_dir> <mtime_ns> <size>
            --> sleep at zero tokens until `expected_signature` reaches reset window --> resume
    """
    if argv and argv[0] == "--set-auto-resume":
        if len(argv) != 4:
            return 2
        target_session_name, raw_target_dir, raw_flag = argv[1], argv[2], argv[3]
        set_quota_auto_resume_enabled(
            Path(raw_target_dir).resolve(),
            raw_flag == "1",
            session_name=target_session_name,
        )
        return 0
    if argv and argv[0] == "--finalize-paused-stop":
        if len(argv) != 2:
            return 2
        # Break import cycle with workflow_runtimes.base_workflow / loader / workflow_runner.
        from forersi.workflow_runtimes.base_workflow import BaseWorkflow
        from forersi.workflow_runtimes.loader import load_workflow_class
        from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

        target_directory = Path(argv[1]).resolve()
        saved_record = WorkflowRunner.read_workflow_session(target_directory)
        workflow_spec = str(
            (saved_record or {}).get("workflow_spec")
            or (saved_record or {}).get("workflow_name")
            or WorkflowConfig.DEFAULT_WORKFLOW_NAME
        )
        try:
            workflow_class: type[BaseWorkflow] = load_workflow_class(workflow_spec)
        except Exception:
            workflow_class = BaseWorkflow
        workflow_class.finalize_paused_session_stop(target_directory, "Stopped from UI")
        WorkflowRunner.stop_request_path(target_directory).unlink(missing_ok=True)
        return 0
    if len(argv) != 4:
        return 2
    session_name, raw_directory, raw_mtime, raw_size = argv
    session_directory = Path(raw_directory).resolve()
    expected_signature = (int(raw_mtime), int(raw_size))
    lock_path = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / QUOTA_AUTO_RESUME_LOCK_NAME
    deadline = time.monotonic() + MAX_QUOTA_WATCHER_WAIT_SECONDS
    try:
        while time.monotonic() < deadline:
            if not is_quota_auto_resume_enabled(session_directory):
                return 0
            countdown = quota_reset_remaining_seconds(session_directory)
            if countdown is None:
                return 0
            remaining_seconds, current_signature = countdown
            if current_signature != expected_signature:
                return 0
            if remaining_seconds <= 0.0:
                spawn_detached_session_resume(session_name, session_directory.parent)
                return 0
            time.sleep(min(15.0, max(0.5, remaining_seconds)))
        return 0
    finally:
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            if lock_path.is_file():
                data = json.loads(lock_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("wf_sig") == list(expected_signature):
                    lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(run_quota_resume_watcher_cli(sys.argv[1:]))
