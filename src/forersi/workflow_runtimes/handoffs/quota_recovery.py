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

import asyncio
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path

import psutil
from loguru import logger

from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    active_account_profile_id,
    active_account_profile_stamp,
    clear_profile_quota_exhaustion,
    describe_session_oauth_pool,
    earliest_profile_quota_reset,
    extract_quota_reset_timestamp,
    format_compact_eta_seconds,
    harness_model_matches_quota_key,
    has_healthy_session_oauth_profile,
    infer_harnesses_from_quota_text,
    inspect_local_harness_account,
    list_session_enabled_profiles,
    models_match_quota_key,
    profile_exhausted_models,
)
from forersi.agent_runtimes.quota_monitor import is_profile_quota_healthy
from forersi.config import AgentConfig, WorkflowConfig
from forersi.sessions.location import (
    current_host_name,
    is_remote_ssh_mirror_directory,
    read_session_workflow_record,
)
from forersi.utils.paths import read_json_object, write_private_text
from forersi.utils.process import (
    BACKGROUND_PROCESS_FLAGS,
    process_create_time,
    reap_detached_popen_in_background,
)
from forersi.workflow_runtimes.exploration_pool.task_state import (
    normalize_budget_harness_key,
    read_latest_task_revision,
    read_task_stop,
)
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
    "AUTH_STOP_KEYWORDS",
    "PRESERVE_PAUSE_AT_COST_ENV_VAR",
    "QUOTA_AUTO_RESUME_GRACE_JITTER_SECONDS",
    "QUOTA_AUTO_RESUME_GRACE_SECONDS",
    "ROLLING_QUOTA_KEYWORDS",
    "activate_due_quota_profile",
    "detached_recovery_process_env",
    "effective_quota_auto_resume_enabled",
    "format_compact_eta_seconds",
    "infer_paused_session_harnesses",
    "inspect_paused_session_quota_state",
    "is_controlled_operator_stop_reason",
    "is_parent_controlled_sidecar_stop_reason",
    "parse_quota_stop_actor_and_model",
    "quota_auto_resume_due_signature",
    "quota_auto_resume_grace_seconds",
    "quota_auto_resume_preference",
    "read_saved_paused_at_epoch",
    "set_quota_auto_resume_enabled",
    "spawn_detached_host_guardian",
    "spawn_detached_quota_resume_watcher",
    "spawn_detached_session_resume",
    "stop_detached_recovery_helpers",
]

PRESERVE_PAUSE_AT_COST_ENV_VAR = "FORERSI_PRESERVE_PAUSE_AT_COST"

QUOTA_MEMBER_MODEL_RE = re.compile(
    r"(?:Model quota or billing limit reached on\s+([^\s(:.,]+)(?:\s*\(([^)]+)\))?"
    r"|Model quota or billing limit reached for all configured\s+([A-Za-z0-9_-]+)\s+models"
    r"|Per-harness budget reached\s*\(([^)]+)\))",
    flags=re.IGNORECASE,
)
QUOTA_AUTO_RESUME_GRACE_SECONDS = 15.0
QUOTA_AUTO_RESUME_GRACE_JITTER_SECONDS: tuple[float, float] = (5.0, 45.0)
QUOTA_AUTO_RESUME_LOCK_NAME = ".quota-auto-resume.json"
HOST_GUARDIAN_LOCK_NAME = ".host-guardian.json"
HOST_CRASH_RECOVERY_RECORD_NAME = ".host-crash-recovery.json"
HOST_GUARDIAN_POLL_SECONDS = 15.0
WATCHER_POLL_JITTER_RANGE: tuple[float, float] = (0.80, 1.25)
MAX_ZERO_PROGRESS_HOST_RECOVERIES = 3
HOST_CRASH_RECOVERY_BACKOFF_BASE_SECONDS = 5.0
HOST_CRASH_RECOVERY_BACKOFF_MAX_SECONDS = 60.0
MAX_DETACHED_RESUME_SPAWN_ATTEMPTS = 3
DETACHED_RESUME_SPAWN_BACKOFF_BASE_SECONDS = 2.0


def quota_auto_resume_grace_seconds(
    session_directory: Path | None = None,
    workflow_signature: tuple[int, int] = (0, 0),
) -> float:
    """Return `15.0 + uniform(5.0, 45.0)` seconds, deterministic per `(session_directory, workflow_signature)`."""
    lo, hi = QUOTA_AUTO_RESUME_GRACE_JITTER_SECONDS
    if session_directory is None:
        return QUOTA_AUTO_RESUME_GRACE_SECONDS + random.uniform(lo, hi)
    seed_blob = f"{session_directory.resolve()}:{workflow_signature[0]}:{workflow_signature[1]}"
    digest = hashlib.sha256(seed_blob.encode("utf-8")).digest()
    unit = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
    return QUOTA_AUTO_RESUME_GRACE_SECONDS + lo + (hi - lo) * unit


ROLLING_QUOTA_KEYWORDS = (
    "quota",
    "allowance",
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
_PARENT_CONTROLLED_SIDECAR_STOP_REASONS = (
    "parent session closing",
    "parent session stopping",
    "watchdog disabled on parent session",
    "live knowledge curation interval set to 0",
    "manual knowledge flush finished while automatic interval is 0",
    "manual knowledge pass finished while automatic interval is 0",
    "checker role disabled on parent session",
    "knowledge role disabled on parent session",
    "checker quota set to 0 on parent session",
    "knowledge quota set to 0 on parent session",
)


def spawn_detached_quota_resume_watcher(session_name: str, session_directory: Path) -> bool:
    """Spawn a zero-token timer process to auto-resume an unattached quota-paused session.

    Watcher launch flow:
        verify standalone session (not sandbox test & not `<parent>/subworkflows/<name>`)
          --> verify `effective_quota_auto_resume_enabled` & bounded `quota_reset_remaining_seconds`
          --> deduplicate against `.quota-auto-resume.json` matching `workflow.json` signature
          --> spawn detached `python -m forersi.workflow_runtimes.handoffs.quota_recovery` & write lock file
    """
    if os.environ.get("FORERSI_SANDBOX_ID") and os.environ.get("FORERSI_TEST_QUOTA_WATCHER") != "1":
        return False
    # Internal `<parent>/subworkflows/<name>` sidecars are owned in-process by their parent session,
    # and local `--ssh` mirror directories delegate quota recovery to the remote host.
    if session_directory.resolve().parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
        return False
    if is_remote_ssh_mirror_directory(session_directory):
        return False
    if not effective_quota_auto_resume_enabled(session_directory):
        return False
    countdown = quota_reset_remaining_seconds(session_directory)
    if countdown is None:
        return False
    _, workflow_signature = countdown

    lock_path = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / QUOTA_AUTO_RESUME_LOCK_NAME
    if lock_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            existing = json.loads(lock_path.read_text(encoding="utf-8"))
            if (
                isinstance(existing, dict)
                and existing.get("wf_sig") == list(workflow_signature)
                and is_background_helper_alive(existing)
            ):
                return False

    try:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "forersi.workflow_runtimes.handoffs.quota_recovery",
                session_name,
                str(session_directory.resolve()),
                str(workflow_signature[0]),
                str(workflow_signature[1]),
            ],
            cwd=tempfile.gettempdir(),
            env=detached_recovery_process_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=(os.name != "nt"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        write_private_text(
            lock_path,
            json.dumps(build_helper_lock_payload(process.pid, wf_sig=list(workflow_signature)))
            + "\n",
        )
        reap_detached_popen_in_background(process)
        return True
    except OSError as error:
        logger.warning(
            "Failed to spawn detached quota resume watcher for {} in {}: {}",
            session_name,
            session_directory,
            error,
        )
        return False


def spawn_detached_host_guardian(session_name: str, session_directory: Path) -> bool:
    """Spawn a zero-token guardian that recovers an opted-in running host from unexpected `SIGKILL`/OOM.

    Guardian launch flow:
        verify standalone root session (`!subworkflows`, `!remote_ssh_target`, `auto_resume` enabled)
          --> verify `runtime/workflow.json` reports an active `RUNNING` `(pid, process_created_at)`
          --> deduplicate against `.host-guardian.json` matching `(pid, process_created_at)`
          --> spawn detached `python -m forersi.workflow_runtimes.handoffs.quota_recovery --guard-host ...`
    """
    if os.environ.get("FORERSI_SANDBOX_ID") and os.environ.get("FORERSI_TEST_HOST_GUARDIAN") != "1":
        return False
    resolved_directory = session_directory.resolve()
    if resolved_directory.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
        return False
    raw_record = read_session_workflow_record(resolved_directory)
    if raw_record is None or raw_record.get("remote_ssh_target"):
        return False
    if str(raw_record.get("state") or "") != WorkflowState.RUNNING.value:
        return False
    if not (
        effective_quota_auto_resume_enabled(resolved_directory)
        or bool(raw_record.get("auto_resume_on_quota_reset"))
    ):
        return False

    # Break import cycle with workflow_runtimes.runtime.session_records.
    from forersi.workflow_runtimes.runtime.session_records import (
        has_valid_process_identity,
        matching_workflow_process,
    )

    host_pid = raw_record.get("pid")
    host_created_at = raw_record.get("process_created_at")
    if not has_valid_process_identity(host_pid, host_created_at):
        return False
    assert isinstance(host_pid, int) and isinstance(host_created_at, int | float)
    if matching_workflow_process(host_pid, float(host_created_at)) is None:
        return False

    lock_path = resolved_directory / WorkflowConfig.RUNTIME_DIR_NAME / HOST_GUARDIAN_LOCK_NAME
    host_identity = [int(host_pid), float(host_created_at)]
    if lock_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            existing = json.loads(lock_path.read_text(encoding="utf-8"))
            if (
                isinstance(existing, dict)
                and existing.get("host_identity") == host_identity
                and is_background_helper_alive(existing)
            ):
                return False

    try:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "forersi.workflow_runtimes.handoffs.quota_recovery",
                "--guard-host",
                session_name,
                str(resolved_directory),
                str(int(host_pid)),
                repr(float(host_created_at)),
            ],
            cwd=tempfile.gettempdir(),
            env=detached_recovery_process_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=(os.name != "nt"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        write_private_text(
            lock_path,
            json.dumps(build_helper_lock_payload(process.pid, host_identity=host_identity)) + "\n",
        )
        reap_detached_popen_in_background(process)
        return True
    except OSError as error:
        logger.warning(
            "Failed to spawn detached host guardian for {} in {}: {}",
            session_name,
            resolved_directory,
            error,
        )
        return False


def spawn_detached_session_resume(
    session_name: str,
    output_dir: Path,
    *,
    preserve_pause_at_cost: bool = False,
) -> bool:
    """Launch `forersi resume --detach` for standalone `session_name` in a background process."""
    resolved_output = output_dir.resolve()
    if resolved_output.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
        return False
    extra_env = {PRESERVE_PAUSE_AT_COST_ENV_VAR: "1"} if preserve_pause_at_cost else None
    try:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "forersi",
                "resume",
                "--detach",
                "--session",
                session_name,
                "--output-dir",
                str(resolved_output),
            ],
            cwd=tempfile.gettempdir(),
            env=detached_recovery_process_env(extra=extra_env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=(os.name != "nt"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        reap_detached_popen_in_background(process)
        return True
    except OSError as error:
        logger.warning(
            "Failed to spawn detached session resume for {} in {}: {}",
            session_name,
            resolved_output,
            error,
        )
        return False


def _spawn_detached_session_resume_with_backoff(
    session_name: str,
    output_dir: Path,
    *,
    preserve_pause_at_cost: bool = False,
) -> bool:
    """Retry `spawn_detached_session_resume` with bounded exponential backoff on transient OS errors."""
    for attempt in range(MAX_DETACHED_RESUME_SPAWN_ATTEMPTS):
        if spawn_detached_session_resume(
            session_name,
            output_dir,
            preserve_pause_at_cost=preserve_pause_at_cost,
        ):
            return True
        if attempt + 1 < MAX_DETACHED_RESUME_SPAWN_ATTEMPTS:
            delay = (
                DETACHED_RESUME_SPAWN_BACKOFF_BASE_SECONDS
                * (2**attempt)
                * random.uniform(*WATCHER_POLL_JITTER_RANGE)
            )
            time.sleep(delay)
    logger.error(
        "Exhausted {} attempts to spawn detached session resume for {} in {}; stopping helper.",
        MAX_DETACHED_RESUME_SPAWN_ATTEMPTS,
        session_name,
        output_dir,
    )
    return False


def stop_detached_recovery_helpers(session_directory: Path) -> None:
    """Terminate any active detached host guardian or quota-reset watcher for `session_directory`."""
    runtime_directory = session_directory.resolve() / WorkflowConfig.RUNTIME_DIR_NAME
    for lock_name in (HOST_GUARDIAN_LOCK_NAME, QUOTA_AUTO_RESUME_LOCK_NAME):
        lock_path = runtime_directory / lock_name
        if not lock_path.is_file():
            continue
        payload: dict[str, object] | None = None
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed = json.loads(lock_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                payload = parsed
        if payload is not None and is_background_helper_alive(payload):
            raw_pid = payload.get("pid")
            if (
                isinstance(raw_pid, int)
                and not isinstance(raw_pid, bool)
                and raw_pid != os.getpid()
            ):
                with suppress(psutil.Error, OSError):
                    helper_process = psutil.Process(raw_pid)
                    descendants: list[psutil.Process] = []
                    with suppress(psutil.Error, OSError):
                        descendants = helper_process.children(recursive=True)
                    targets = [
                        candidate
                        for candidate in (*descendants, helper_process)
                        if candidate.pid != os.getpid()
                    ]
                    for target in targets:
                        with suppress(psutil.Error, OSError):
                            target.terminate()
                    _, alive_targets = psutil.wait_procs(targets, timeout=2.0)
                    for survivor in alive_targets:
                        with suppress(psutil.Error, OSError):
                            survivor.kill()
                    if alive_targets:
                        psutil.wait_procs(alive_targets, timeout=1.0)
        with suppress(OSError):
            lock_path.unlink(missing_ok=True)


def quota_auto_resume_due_signature(
    session_directory: Path,
    *,
    now_epoch: float | None = None,
    fallback_enabled: bool = False,
) -> tuple[int, int] | None:
    """Return `workflow.json` `(mtime_ns, size)` when an opted-in quota-paused session is due to resume."""
    if not effective_quota_auto_resume_enabled(
        session_directory,
        fallback_enabled=fallback_enabled,
    ):
        return None
    countdown = quota_reset_remaining_seconds(session_directory, now_epoch=now_epoch)
    if countdown is None:
        return None
    remaining_seconds, workflow_signature = countdown
    return workflow_signature if remaining_seconds <= 0.0 else None


def effective_quota_auto_resume_enabled(
    session_directory: Path,
    *,
    fallback_enabled: bool = False,
) -> bool:
    """Resolve tri-state `quota_auto_resume_preference` falling back to `fallback_enabled` when unset."""
    preference = quota_auto_resume_preference(session_directory)
    return preference if preference is not None else fallback_enabled


def quota_auto_resume_preference(session_directory: Path) -> bool | None:
    """Return explicit `auto_resume_on_quota_reset` boolean for `session_directory`, or `None` when unset.

    `WorkflowRunner._write_session_record` writes default `"auto_resume_on_quota_reset": false` into
    every session's `runtime/workflow.json` while `TaskConstraints.auto_resume_on_quota_reset` stays
    `null` until configured. Treat `workflow.json` `false` as an explicit opt-out only when marked
    `"auto_resume_configured": true` (or when `revision_<N>.json` stores explicit `false`), so
    untouched managed inner sessions inherit outer RSI `fallback_enabled=True` while explicit user
    or task opt-outs remain authoritative.
    """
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

    record_explicit_flag: bool | None = None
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
            raw_flag = bool(raw_record["auto_resume_on_quota_reset"])
            if raw_flag or bool(raw_record.get("auto_resume_configured")):
                record_explicit_flag = raw_flag

    if revision_flag is not None and record_explicit_flag is not None:
        return record_explicit_flag if record_mtime >= revision_mtime else revision_flag
    if revision_flag is not None:
        return revision_flag
    return record_explicit_flag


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


def parse_quota_stop_actor_and_model(raw_reason: str) -> tuple[str, str]:
    """Extract `(member_label, model_or_harness)` from a canonical quota or harness-cap stop string."""
    match = QUOTA_MEMBER_MODEL_RE.search(raw_reason)
    if match is None:
        return ("", "")
    member = (match.group(1) or match.group(3) or "").strip()
    model = (match.group(2) or match.group(4) or "").strip()
    return (member, model)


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
    from forersi.workflow_runtimes.exploration_pool.task import Task
    from forersi.workflow_runtimes.runtime.session_records import update_session_record_fields

    resolved_directory = session_directory.resolve()
    task_store = Task(resolved_directory, auto_start_clock=False)
    task_store.update_runtime_preferences(auto_resume_on_quota_reset=enabled)
    update_session_record_fields(
        resolved_directory,
        {"auto_resume_on_quota_reset": enabled, "auto_resume_configured": True},
    )

    if enabled:
        resolved_name = session_name or resolved_directory.name
        spawn_detached_quota_resume_watcher(resolved_name, resolved_directory)
        spawn_detached_host_guardian(resolved_name, resolved_directory)
    else:
        stop_detached_recovery_helpers(resolved_directory)
    return enabled


def should_recover_unexpected_host_death(
    session_directory: Path,
    *,
    expected_pid: int,
    expected_created_at: float,
) -> bool:
    """Return `True` when `expected_pid` died unexpectedly (`SIGKILL`/OOM) before zero-progress circuit break."""
    # Break import cycle with workflow_runtimes.runtime.session_records.
    from forersi.workflow_runtimes.runtime.session_records import (
        matching_workflow_process,
        stop_request_path,
    )

    def _host_death_recovery_still_eligible() -> bool:
        if not effective_quota_auto_resume_enabled(session_directory):
            return False
        if stop_request_path(session_directory).is_file():
            return False
        if (session_directory / WorkflowConfig.RUNTIME_DIR_NAME / f".stop-{expected_pid}").is_file():
            return False
        if read_task_stop(session_directory) is not None:
            return False
        raw_record = read_session_workflow_record(session_directory)
        if raw_record is None or raw_record.get("remote_ssh_target"):
            return False
        if str(raw_record.get("state") or "") != WorkflowState.RUNNING.value:
            return False
        if raw_record.get("pid") != expected_pid:
            return False
        saved_created = raw_record.get("process_created_at")
        if (
            not isinstance(saved_created, int | float)
            or abs(float(saved_created) - expected_created_at) > 1.0
        ):
            return False
        return matching_workflow_process(expected_pid, expected_created_at) is None

    if not _host_death_recovery_still_eligible():
        return False

    progress_signature = session_crash_progress_signature(session_directory)
    crash_record_path = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / HOST_CRASH_RECOVERY_RECORD_NAME
    )
    consecutive_stalled_crashes = 0
    last_recovery_epoch: float | None = None
    if crash_record_path.is_file():
        try:
            parsed = read_json_object(crash_record_path)
        except OSError as error:
            logger.warning(
                "Aborting host crash recovery because {} could not be read: {}",
                crash_record_path,
                error,
            )
            return False
        if parsed is None:
            logger.warning(
                "Aborting host crash recovery because existing {} is malformed or unreadable.",
                crash_record_path,
            )
            return False
        if (
            parsed.get("progress_signature") == progress_signature
            and isinstance(parsed.get("consecutive_crashes"), int)
            and not isinstance(parsed.get("consecutive_crashes"), bool)
        ):
            consecutive_stalled_crashes = max(0, int(parsed["consecutive_crashes"]))
            raw_last_epoch = parsed.get("last_recovery_epoch")
            if (
                isinstance(raw_last_epoch, int | float)
                and not isinstance(raw_last_epoch, bool)
                and math.isfinite(float(raw_last_epoch))
            ):
                last_recovery_epoch = float(raw_last_epoch)
    if consecutive_stalled_crashes >= MAX_ZERO_PROGRESS_HOST_RECOVERIES:
        logger.warning(
            "Tripping host crash recovery circuit breaker for {} after {} consecutive zero-progress crashes.",
            session_directory.name,
            consecutive_stalled_crashes,
        )
        return False

    now_epoch = time.time()
    if consecutive_stalled_crashes > 0 and last_recovery_epoch is not None:
        required_backoff = min(
            HOST_CRASH_RECOVERY_BACKOFF_MAX_SECONDS,
            HOST_CRASH_RECOVERY_BACKOFF_BASE_SECONDS * (2 ** (consecutive_stalled_crashes - 1)),
        )
        remaining_backoff = required_backoff - max(0.0, now_epoch - last_recovery_epoch)
        if remaining_backoff > 0.0:
            time.sleep(remaining_backoff)
            # Re-verify stop/live-host guards after sleeping so manual stop or resume during the
            # backoff window is never raced by a stale guardian recovery.
            if not _host_death_recovery_still_eligible():
                return False
            now_epoch = time.time()

    try:
        write_private_text(
            crash_record_path,
            json.dumps(
                {
                    "progress_signature": progress_signature,
                    "consecutive_crashes": consecutive_stalled_crashes + 1,
                    "last_recovery_epoch": now_epoch,
                }
            )
            + "\n",
        )
    except OSError as error:
        logger.warning(
            "Failed to persist crash recovery counter at {} (tripping circuit breaker): {}",
            crash_record_path,
            error,
        )
        return False
    return True


def session_crash_progress_signature(session_directory: Path) -> list[list[str]]:
    """Capture a semantic persisted-progress fingerprint so crash counters reset only on real forward progress.

    Deliberately excludes volatile wall-clock fields (`runtime/usage.json`'s `active_seconds`),
    startup `session_progress` updates, and raw file `mtime_ns` values so repeated crash-restarts
    on a resumed session with prior turns still trip `MAX_ZERO_PROGRESS_HOST_RECOVERIES`.
    """
    # Break import cycle with exploration_pool -> workflow_runtimes.
    from forersi.workflow_runtimes.exploration_pool import (
        EXPLORATION_DB_FILENAME,
        EXPLORATIONS_DIR_NAME,
    )

    fingerprint: list[list[str]] = []

    lineage_database = session_directory / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    if lineage_database.is_file():
        lineage_digest = hash_exploration_lineage_progress(lineage_database)
        if lineage_digest is not None:
            fingerprint.append(["explorations/lineage.sqlite3", lineage_digest])

    usage_path = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "usage.json"
    if usage_path.is_file():
        usage_digest = hash_semantic_usage_progress(usage_path)
        if usage_digest is not None:
            fingerprint.append(["runtime/usage.json", usage_digest])

    task_directory = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "task"
    if task_directory.is_dir():
        with suppress(OSError):
            for entry in sorted(task_directory.iterdir()):
                if (
                    entry.name.startswith("revision_")
                    and entry.name.endswith(".json")
                    and entry.is_file()
                ):
                    with suppress(OSError):
                        digest = hashlib.sha256(entry.read_bytes()).hexdigest()
                        fingerprint.append(
                            [entry.relative_to(session_directory).as_posix(), digest]
                        )
    return fingerprint


def hash_exploration_lineage_progress(lineage_database: Path) -> str | None:
    """Return a SHA-256 digest of semantic `explorations` rows, ignoring WAL mtimes and `session_progress`."""
    if not lineage_database.is_file():
        return None
    from forersi.workflow_runtimes.exploration_pool.sqlite_store import (
        database_commit_token,
        read_only_sqlite_uri,
    )

    try:
        connection = sqlite3.connect(
            read_only_sqlite_uri(lineage_database, zero_touch=True),
            uri=True,
            timeout=1.0,
        )
        try:
            rows = connection.execute(
                """
                SELECT exploration_id, task_revision_number, status, evaluation_step,
                       measurements, adopted_conditions, experiment_summary, branch_stop_reason
                FROM explorations
                ORDER BY exploration_id
                """
            ).fetchall()
        finally:
            connection.close()
    except sqlite3.Error:
        token = database_commit_token(lineage_database)
        if token is None:
            return None
        fallback_payload = json.dumps(
            [
                token.db_dev,
                token.db_ino,
                token.db_size,
                token.db_mtime_ns,
                token.wal_ino,
                token.wal_size,
                token.wal_mtime_ns,
                token.wal_header.hex(),
                token.shm_ino,
                token.shm_size,
            ],
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(fallback_payload).hexdigest()
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hash_semantic_usage_progress(usage_path: Path) -> str | None:
    """Return a SHA-256 digest of token/turn/experiment usage, excluding volatile `active_seconds`."""
    try:
        raw_usage = json.loads(usage_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw_usage, dict):
        return None
    semantic_payload = {key: value for key, value in raw_usage.items() if key != "active_seconds"}
    encoded = json.dumps(
        semantic_payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def infer_paused_session_harnesses(
    session_directory: Path | None = None,
    *,
    stop_reason: str = "",
    model_hint: str | None = None,
    default_harness: str | None = None,
    revision_payload: Mapping[str, object] | None = None,
    skip_if_zeroed: bool = False,
) -> tuple[str, ...]:
    """Resolve normalized backend harnesses implicated by a quota-paused session."""
    raw_record = (
        (read_session_workflow_record(session_directory) or {})
        if (session_directory is not None and default_harness is None)
        else {}
    )
    raw_entry = str(default_harness or raw_record.get("harness") or AgentConfig.harness).strip()
    fallback_harness = normalize_budget_harness_key(raw_entry)
    parsed_member, parsed_model = parse_quota_stop_actor_and_model(stop_reason)
    effective_model = (model_hint if model_hint is not None else parsed_model).strip()
    revision = (
        revision_payload
        if revision_payload is not None
        else (
            read_latest_task_revision(session_directory) if session_directory is not None else None
        )
    )

    allocation_matches: list[str] = []
    unhinted_active: list[str] = []
    saw_zeroed = False
    if isinstance(revision, Mapping):
        submission = revision.get("task_submission", revision)
        roles = (
            submission.get("agent_team", {}).get("roles", {})
            if isinstance(submission, Mapping) and isinstance(submission.get("agent_team"), Mapping)
            else {}
        )
        if isinstance(roles, Mapping):
            target_role = next(
                (
                    str(role_name)
                    for role_name in roles
                    if parsed_member and str(role_name).lower() == parsed_member.lower()
                ),
                None,
            )
            scoped_roles = (
                {target_role: roles[target_role]}
                if target_role is not None and not effective_model
                else roles
            )
            for raw_allocations in scoped_roles.values():
                for allocation in raw_allocations if isinstance(raw_allocations, list) else ():
                    if not isinstance(allocation, Mapping):
                        continue
                    normalized_harness = normalize_budget_harness_key(
                        str(allocation.get("harness") or fallback_harness)
                    )
                    allocation_model = str(allocation.get("model") or "").strip()
                    zeroed = allocation.get("quota") in (0, False)
                    if (
                        effective_model
                        and allocation_model
                        and models_match_quota_key(allocation_model, effective_model)
                    ):
                        if zeroed:
                            saw_zeroed = True
                        elif normalized_harness not in allocation_matches:
                            allocation_matches.append(normalized_harness)
                    elif (
                        not effective_model
                        and not zeroed
                        and normalized_harness not in unhinted_active
                    ):
                        unhinted_active.append(normalized_harness)
    if skip_if_zeroed and saw_zeroed and not allocation_matches:
        return ()
    return infer_harnesses_from_quota_text(
        f"{stop_reason} {effective_model}",
        fallback_harness=fallback_harness,
        matched_harnesses=allocation_matches,
        unhinted_active_harnesses=unhinted_active,
    )


def infer_paused_session_candidate_models(
    session_directory: Path | None = None,
    harness: str = "",
    *,
    stop_reason: str = "",
    default_harness: str | None = None,
    revision_payload: Mapping[str, object] | None = None,
) -> tuple[str | None, ...]:
    """Return active candidate models configured on `harness` for the quota-paused role (`(model_hint,)` fallback)."""
    from forersi.agent_runtimes.usage.store import infer_role_name

    member, raw_model = parse_quota_stop_actor_and_model(stop_reason)
    model_hint: str | None = raw_model or None
    if session_directory is None and revision_payload is None:
        return (model_hint,)
    raw_record = (
        (read_session_workflow_record(session_directory) or {})
        if (session_directory is not None and default_harness is None)
        else {}
    )
    fallback_harness = normalize_budget_harness_key(
        str(default_harness or raw_record.get("harness") or AgentConfig.harness).strip()
    )
    target_harness = normalize_budget_harness_key(harness or fallback_harness)
    revision = (
        revision_payload
        if revision_payload is not None
        else (
            read_latest_task_revision(session_directory) if session_directory is not None else None
        )
    )
    candidates: list[str | None] = []
    matched_roles: list[str] = []
    if isinstance(revision, Mapping):
        submission = revision.get("task_submission", revision)
        roles = (
            submission.get("agent_team", {}).get("roles", {})
            if isinstance(submission, Mapping) and isinstance(submission.get("agent_team"), Mapping)
            else {}
        )
        if isinstance(roles, Mapping) and roles:
            role_lookup = {str(role_name).lower(): str(role_name) for role_name in roles}
            if member:
                agent_part = member.rsplit("/", 1)[-1].strip()
                inferred = infer_role_name(agent_part, role_lookup) if agent_part else ""
                for candidate_role in (inferred.lower(), member.lower()):
                    if (
                        resolved := role_lookup.get(candidate_role)
                    ) and resolved not in matched_roles:
                        matched_roles.append(resolved)
            if not matched_roles and model_hint is not None:
                for role_name, raw_allocations in roles.items():
                    for allocation in raw_allocations if isinstance(raw_allocations, list) else ():
                        if not isinstance(allocation, Mapping) or allocation.get("quota") in (
                            0,
                            False,
                        ):
                            continue
                        allocation_harness = normalize_budget_harness_key(
                            str(allocation.get("harness") or fallback_harness)
                        )
                        allocation_model = str(allocation.get("model") or "").strip() or None
                        if allocation_harness == target_harness and harness_model_matches_quota_key(
                            target_harness,
                            allocation_model,
                            model_hint,
                        ):
                            matched_roles.append(str(role_name))
                            break
            for role_name in matched_roles:
                raw_allocations = roles.get(role_name)
                for allocation in raw_allocations if isinstance(raw_allocations, list) else ():
                    if not isinstance(allocation, Mapping) or allocation.get("quota") in (0, False):
                        continue
                    allocation_harness = normalize_budget_harness_key(
                        str(allocation.get("harness") or fallback_harness)
                    )
                    if allocation_harness == target_harness:
                        allocation_model = str(allocation.get("model") or "").strip() or None
                        if allocation_model not in candidates:
                            candidates.append(allocation_model)
    if matched_roles and not candidates:
        return ()
    if candidates:
        if model_hint is not None and not any(
            harness_model_matches_quota_key(target_harness, candidate, model_hint)
            for candidate in candidates
        ):
            candidates.append(model_hint)
        return tuple(candidates)
    return (model_hint,)


def is_active_profile_healthy_after_pause(
    harness: str,
    candidate_models: Sequence[str | None],
    *,
    session_directory: Path | None = None,
    paused_at: float | None = None,
    now: float | None = None,
) -> bool:
    """Return whether `harness` gained or switched onto a healthy enabled profile after `paused_at`."""
    if not candidate_models or paused_at is None or paused_at <= 0.0:
        return False
    if harness not in ISOLATED_PROFILE_HARNESSES:
        _, _, stamp_nanoseconds = active_account_profile_stamp(harness)
        if (stamp_nanoseconds / 1_000_000_000.0) <= paused_at:
            return False
        if not inspect_local_harness_account(harness).signed_in:
            return False
        exhausted = profile_exhausted_models(harness, "default", now=now)
        return any(
            not any(harness_model_matches_quota_key(harness, target, key) for key, _ in exhausted)
            for target in candidate_models
        )

    pool = describe_session_oauth_pool(harness, session_directory, now=now)
    if not pool.enabled_profiles:
        return False
    active_id, _, stamp_nanoseconds = active_account_profile_stamp(harness)
    active_switched = (
        active_id != SIGNED_OUT_PROFILE_ID and (stamp_nanoseconds / 1_000_000_000.0) > paused_at
    )
    pool_updated = pool.pool_configured_at > paused_at
    for profile in pool.enabled_profiles:
        profile_added_after_pause = profile.saved_at > paused_at
        if not (
            profile_added_after_pause
            or pool_updated
            or (active_switched and profile.profile_id == active_id)
        ):
            continue
        if any(
            is_profile_quota_healthy(harness, profile, model=target, now=now)
            for target in candidate_models
        ):
            return True
    return False


def inspect_paused_session_quota_state(
    session_directory: Path | None = None,
    *,
    stop_reason: str = "",
    paused_at: float | None = None,
    now_epoch: float | None = None,
    default_harness: str | None = None,
    revision_payload: Mapping[str, object] | None = None,
    skip_if_zeroed: bool = False,
) -> tuple[tuple[str, ...], float | None, bool]:
    """Return `(still_blocked_harnesses, earliest_reset_epoch, account_switched_ready)`."""
    now = time.time() if now_epoch is None else now_epoch
    remote_mirror = session_directory is not None and is_remote_ssh_mirror_directory(
        session_directory
    )
    effective_paused_at = (
        paused_at
        if paused_at is not None
        else (
            read_saved_paused_at_epoch(session_directory) if session_directory is not None else None
        )
    )
    implicated = infer_paused_session_harnesses(
        session_directory,
        stop_reason=stop_reason,
        default_harness=default_harness,
        revision_payload=revision_payload,
        skip_if_zeroed=skip_if_zeroed,
    )
    blocked: list[str] = []
    earliest_reset: float | None = None
    saw_healthy_switch = False
    saw_signed_out = False
    for harness in implicated:
        candidate_models = infer_paused_session_candidate_models(
            session_directory,
            harness,
            stop_reason=stop_reason,
            default_harness=default_harness,
            revision_payload=revision_payload,
        )
        if not candidate_models:
            continue
        if not remote_mirror and harness in ISOLATED_PROFILE_HARNESSES:
            enabled_profiles = list_session_enabled_profiles(
                harness,
                session_directory,
                now=now,
            )
            if not enabled_profiles and active_account_profile_id(harness) == SIGNED_OUT_PROFILE_ID:
                saw_signed_out = True
                blocked.append(harness)
                continue
        else:
            enabled_profiles = ()
        if not remote_mirror and is_active_profile_healthy_after_pause(
            harness,
            candidate_models,
            session_directory=session_directory,
            paused_at=effective_paused_at,
            now=now,
        ):
            saw_healthy_switch = True
            continue
        blocked.append(harness)
        if not remote_mirror and effective_paused_at is not None and effective_paused_at > 0.0:
            allowed_ids = (
                [p.profile_id for p in enabled_profiles]
                if harness in ISOLATED_PROFILE_HARNESSES and enabled_profiles
                else None
            )
            found = earliest_profile_quota_reset(
                harness,
                candidate_models=candidate_models,
                max_exhausted_at=effective_paused_at,
                profile_ids=allowed_ids,
            )
            if found is not None and (earliest_reset is None or found[1] < earliest_reset):
                earliest_reset = found[1]
    if saw_healthy_switch:
        return ((), None, True)
    if saw_signed_out and earliest_reset is None:
        return (tuple(blocked), None, False)
    if (
        earliest_reset is None
        and blocked
        and effective_paused_at is not None
        and effective_paused_at > 0.0
    ):
        earliest_reset = extract_quota_reset_timestamp(stop_reason, now=effective_paused_at)
    return (tuple(blocked), earliest_reset, False)


def activate_due_quota_profile(session_directory: Path, *, now_epoch: float | None = None) -> bool:
    """Switch onto a recovered saved account profile when resuming a quota-paused session."""
    raw_record = read_session_workflow_record(session_directory)
    if raw_record is None or is_remote_ssh_mirror_directory(session_directory, raw_record):
        return False
    stop_reason = str(raw_record.get("stop_reason") or "").strip()
    if not is_rolling_quota_stop_reason(stop_reason):
        return False
    paused_at = read_saved_paused_at_epoch(session_directory)
    if paused_at is None:
        return False
    now = time.time() if now_epoch is None else now_epoch
    switched = False
    for harness in infer_paused_session_harnesses(session_directory, stop_reason=stop_reason):
        candidate_models = infer_paused_session_candidate_models(
            session_directory, harness, stop_reason=stop_reason
        )
        if not candidate_models:
            continue
        enabled_profiles = (
            list_session_enabled_profiles(harness, session_directory, now=now)
            if harness in ISOLATED_PROFILE_HARNESSES
            else ()
        )
        allowed_ids = (
            [p.profile_id for p in enabled_profiles]
            if harness in ISOLATED_PROFILE_HARNESSES and enabled_profiles
            else None
        )
        due = earliest_profile_quota_reset(
            harness,
            candidate_models=candidate_models,
            max_exhausted_at=paused_at,
            profile_ids=allowed_ids,
        )
        due_profile_id = due[0] if due is not None and due[1] <= now else None
        if due_profile_id is not None:
            for target_model in candidate_models:
                clear_profile_quota_exhaustion(
                    harness,
                    due_profile_id,
                    model=target_model,
                    only_expired_reset=True,
                    now=now,
                )
        if harness not in ISOLATED_PROFILE_HARNESSES:
            if due_profile_id is not None:
                switched = True
            else:
                for target_model in candidate_models:
                    clear_profile_quota_exhaustion(
                        harness,
                        "default",
                        model=target_model,
                        only_unknown_reset=True,
                        now=now,
                    )
            continue
        if any(
            has_healthy_session_oauth_profile(
                harness,
                session_directory,
                model=target_model,
                now=now,
            )
            for target_model in candidate_models
        ):
            if due_profile_id is not None:
                switched = True
            continue
        if due_profile_id is None:
            for profile in list_session_enabled_profiles(harness, session_directory, now=now):
                for target_model in candidate_models:
                    clear_profile_quota_exhaustion(
                        harness,
                        profile.profile_id,
                        model=target_model,
                        only_unknown_reset=True,
                        now=now,
                    )
    return switched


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
    if not isinstance(raw_record, dict) or is_remote_ssh_mirror_directory(
        session_directory, raw_record
    ):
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

    paused_at = read_saved_paused_at_epoch(session_directory)
    if paused_at is None:
        paused_at = record_stat.st_mtime_ns / 1_000_000_000.0
    current_epoch = time.time() if now_epoch is None else now_epoch

    _, earliest_profile_reset, switched_ready = inspect_paused_session_quota_state(
        session_directory,
        stop_reason=stop_reason,
        paused_at=paused_at,
        now_epoch=current_epoch,
    )
    workflow_sig = (record_stat.st_mtime_ns, record_stat.st_size)
    if switched_ready:
        return 0.0, workflow_sig
    if earliest_profile_reset is None:
        return None
    grace_seconds = quota_auto_resume_grace_seconds(session_directory, workflow_sig)
    remaining_seconds = (earliest_profile_reset + grace_seconds) - current_epoch
    return remaining_seconds, workflow_sig


def is_standby_viewer_live(raw_record: dict[str, object]) -> bool:
    """Return whether `raw_record` currently has an attached live `WorkProgressApp` standby host."""
    if raw_record.get("standby_live"):
        return True
    # Break import cycle with workflow_runtimes.runtime.session_records.
    from forersi.workflow_runtimes.runtime.session_records import (
        has_valid_process_identity,
        matching_workflow_process,
    )

    standby_pid = raw_record.get("standby_pid")
    standby_created_at = raw_record.get("standby_created_at")
    if not has_valid_process_identity(standby_pid, standby_created_at):
        return False
    assert isinstance(standby_pid, int) and isinstance(standby_created_at, int | float)
    return matching_workflow_process(standby_pid, float(standby_created_at)) is not None


def is_parent_controlled_sidecar_stop_reason(stop_reason: str | None) -> bool:
    """Return whether `stop_reason` records a parent session disabling or closing a companion sidecar."""
    if not stop_reason:
        return False
    lower = " ".join(stop_reason.split()).strip().lower()
    for prefix in ("paused by user request:", "paused by operator:", "stopped by operator:"):
        if lower.startswith(prefix):
            lower = lower.removeprefix(prefix).strip()
            break
    return lower.rstrip(".") in _PARENT_CONTROLLED_SIDECAR_STOP_REASONS


def is_controlled_operator_stop_reason(stop_reason: str | None) -> bool:
    """Return whether `stop_reason` is a deliberate operator pause/stop or parent-controlled sidecar stop."""
    if stop_reason is None:
        return False
    lower = " ".join(stop_reason.split()).strip().lower()
    if not lower:
        return True
    if is_parent_controlled_sidecar_stop_reason(lower):
        return True
    return lower in (
        "paused from ui",
        "stopped from ui",
        "paused by user",
        "stopped by user",
    ) or lower.startswith(
        (
            "paused by ",
            "stopped by user",
            "paused from ui",
            "stopped from ui",
        )
    )


def is_rolling_quota_stop_reason(stop_reason: str | None) -> bool:
    """Return whether `stop_reason` represents an auto-recoverable provider/model quota window."""
    if not stop_reason:
        return False
    lower = " ".join(stop_reason.split()).lower()
    if "per-harness budget reached" in lower or is_controlled_operator_stop_reason(lower):
        return False
    return any(keyword in lower for keyword in ROLLING_QUOTA_KEYWORDS)


def run_host_guardian_loop(
    session_name: str,
    session_directory: Path,
    expected_pid: int,
    expected_created_at: float,
) -> int:
    """Monitor `(expected_pid, expected_created_at)` at zero tokens, recovering from `SIGKILL`/OOM or quota pause."""
    # Break import cycle with workflow_runtimes.runtime.session_records.
    from forersi.workflow_runtimes.runtime.session_records import matching_workflow_process

    lock_path = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / HOST_GUARDIAN_LOCK_NAME
    expected_identity = [expected_pid, expected_created_at]
    record_path = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    try:
        while record_path.is_file():
            if not effective_quota_auto_resume_enabled(session_directory):
                return 0
            live_process = matching_workflow_process(expected_pid, expected_created_at)
            if live_process is not None:
                poll_wait = HOST_GUARDIAN_POLL_SECONDS * random.uniform(*WATCHER_POLL_JITTER_RANGE)
                try:
                    live_process.wait(timeout=poll_wait)
                except (psutil.TimeoutExpired, psutil.NoSuchProcess, psutil.ZombieProcess):
                    pass
                except (psutil.AccessDenied, psutil.Error, OSError):
                    time.sleep(poll_wait)
                continue
            time.sleep(2.0)
            if should_recover_unexpected_host_death(
                session_directory,
                expected_pid=expected_pid,
                expected_created_at=expected_created_at,
            ):
                _spawn_detached_session_resume_with_backoff(
                    session_name,
                    session_directory.parent,
                    preserve_pause_at_cost=True,
                )
            else:
                spawn_detached_quota_resume_watcher(session_name, session_directory)
            return 0
        return 0
    finally:
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            if lock_path.is_file():
                data = json.loads(lock_path.read_text(encoding="utf-8"))
                if (
                    isinstance(data, dict)
                    and data.get("host_identity") == expected_identity
                    and is_current_process_helper_lock_owner(data)
                ):
                    lock_path.unlink(missing_ok=True)


def run_quota_resume_watcher_cli(argv: list[str]) -> int:
    """Execute quota preference persistence, paused-stop finalization, host guardian, or quota watch.

    CLI modes:
        --set-auto-resume <session_name> <session_dir> <0|1>
            --> persist `auto_resume_on_quota_reset` & arm background watcher/guardian
        --finalize-paused-stop <session_dir>
            --> run `wf_cls.finalize_paused_session_stop` & clear `.stop-request`
        --guard-host <session_name> <session_dir> <host_pid> <host_created_at>
            --> monitor active host at zero tokens & auto-resume on `SIGKILL`/OOM or quota pause
        <session_name> <session_dir> <mtime_ns> <size>
            --> sleep at zero tokens until `expected_signature` reaches reset window --> resume
    """
    if argv and argv[0] == "--guard-host":
        if len(argv) != 5:
            return 2
        return run_host_guardian_loop(
            argv[1],
            Path(argv[2]).resolve(),
            int(argv[3]),
            float(argv[4]),
        )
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
        from forersi.workflow_runtimes.runtime.session_records import (
            resolve_saved_workflow_class,
            stop_request_path,
        )

        target_directory = Path(argv[1]).resolve()
        workflow_class = resolve_saved_workflow_class(target_directory)
        asyncio.run(
            workflow_class.finalize_paused_session_stop(target_directory, "Stopped from UI")
        )
        stop_request_path(target_directory).unlink(missing_ok=True)
        return 0
    if len(argv) != 4:
        return 2
    session_name, raw_directory, raw_mtime, raw_size = argv
    session_directory = Path(raw_directory).resolve()
    expected_signature = (int(raw_mtime), int(raw_size))
    lock_path = session_directory / WorkflowConfig.RUNTIME_DIR_NAME / QUOTA_AUTO_RESUME_LOCK_NAME
    try:
        while True:
            if not effective_quota_auto_resume_enabled(session_directory):
                return 0
            countdown = quota_reset_remaining_seconds(session_directory)
            if countdown is None:
                return 0
            remaining_seconds, current_signature = countdown
            if current_signature != expected_signature:
                return 0
            if remaining_seconds <= 0.0:
                _spawn_detached_session_resume_with_backoff(
                    session_name,
                    session_directory.parent,
                    preserve_pause_at_cost=True,
                )
                return 0
            poll_cap = 15.0 * random.uniform(*WATCHER_POLL_JITTER_RANGE)
            time.sleep(min(poll_cap, max(0.5, remaining_seconds)))
    finally:
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            if lock_path.is_file():
                data = json.loads(lock_path.read_text(encoding="utf-8"))
                if (
                    isinstance(data, dict)
                    and data.get("wf_sig") == list(expected_signature)
                    and is_current_process_helper_lock_owner(data)
                ):
                    lock_path.unlink(missing_ok=True)


def is_current_process_helper_lock_owner(lock_payload: dict[str, object]) -> bool:
    """Return whether `lock_payload` belongs to the current process (or its Windows venv stub parent)."""
    raw_pid = lock_payload.get("pid")
    if raw_pid is None or raw_pid == os.getpid():
        return True
    if os.name != "nt" or not isinstance(raw_pid, int) or isinstance(raw_pid, bool) or raw_pid <= 0:
        return False
    raw_created_at = lock_payload.get("process_created_at")
    expected_created_at = (
        float(raw_created_at)
        if isinstance(raw_created_at, int | float) and not isinstance(raw_created_at, bool)
        else None
    )
    with suppress(psutil.Error, OSError):
        for ancestor in psutil.Process(os.getpid()).parents():
            if ancestor.pid != raw_pid:
                continue
            return (
                expected_created_at is None or process_create_time(ancestor) == expected_created_at
            )
    return False


def build_helper_lock_payload(pid: int, **extra_fields: object) -> dict[str, object]:
    """Build a background helper lock payload recording `(pid, host_name, process_created_at)` plus `extra_fields`."""
    payload: dict[str, object] = {"pid": pid, "host_name": current_host_name()}
    with suppress(psutil.Error, OSError):
        payload["process_created_at"] = process_create_time(psutil.Process(pid))
    payload.update(extra_fields)
    return payload


def is_background_helper_alive(lock_payload: dict[str, object]) -> bool:
    """Return whether `lock_payload` references a live non-zombie process on this host."""
    raw_host_name = lock_payload.get("host_name")
    if (
        isinstance(raw_host_name, str)
        and raw_host_name.strip()
        and raw_host_name.strip() != current_host_name()
    ):
        return False
    raw_pid = lock_payload.get("pid")
    if not isinstance(raw_pid, int) or isinstance(raw_pid, bool) or raw_pid <= 0:
        return False
    try:
        process = psutil.Process(raw_pid)
        if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
            return False
        recorded_created = lock_payload.get("process_created_at")
        return not (
            isinstance(recorded_created, int | float)
            and not isinstance(recorded_created, bool)
            and abs(process_create_time(process) - float(recorded_created)) > 1.0
        )
    except (psutil.Error, OSError):
        return False


def detached_recovery_process_env(
    *,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str] | None:
    """Build sanitized background-process environment preserving active macOS runtime `PYTHONPATH`."""
    # Defer UI module import so headless CLI and quota watcher startup avoid loading Textual.
    from forersi.ui.tui.tui_runner import sanitized_terminal_env
    from forersi.ui.tui.work_progress.runtime import resolve_active_progress_runtime

    merged_extra: dict[str, str] = dict(extra) if extra else {}
    runtime_entry = resolve_active_progress_runtime()
    if runtime_entry is not None:
        archive_entry = str(runtime_entry)
        existing_pythonpath = merged_extra.get("PYTHONPATH") or os.environ.get("PYTHONPATH", "")
        existing_parts = [part for part in existing_pythonpath.split(os.pathsep) if part]
        if archive_entry not in existing_parts:
            merged_pythonpath = os.pathsep.join([archive_entry, *existing_parts])
        else:
            merged_pythonpath = existing_pythonpath
        merged_extra["PYTHONPATH"] = merged_pythonpath
    return sanitized_terminal_env(
        extra=merged_extra or None,
        strip_forersi_pane=True,
    )


if __name__ == "__main__":
    raise SystemExit(run_quota_resume_watcher_cli(sys.argv[1:]))
