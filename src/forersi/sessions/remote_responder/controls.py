# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Remote control-command dispatch, workflow preference writes, and child-process reaping.

Owns `RemoteChildProcessTracker` (single-flight background account-pool refreshes with timeout
termination plus zombie-free detached control reaping) and all side-effecting remote commands
forwarded from `RemoteSessionMirror` over SSH stdin.
"""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from .host_env import build_remote_forersi_cli_command, resolve_workflow_record_python
from .primitives import (
    REMOTE_SUBPROCESS_CREATIONFLAGS,
    read_json_dict,
    write_atomic_remote_bytes,
)
from .session_state import reconcile_remote_workflow_record, resolve_target_workflow_directory

__all__ = [
    "ACCOUNT_SNAPSHOT_POLL_INTERVAL_SECONDS",
    "RemoteChildProcessTracker",
    "handle_remote_control_command",
    "refresh_remote_account_pools_snapshot",
    "run_oneshot_cli_control",
]

ACCOUNT_SNAPSHOT_POLL_INTERVAL_SECONDS = 30.0
_ACCOUNT_SNAPSHOT_TIMEOUT_SECONDS = 60.0


class RemoteChildProcessTracker:
    """Own and reap all background `subprocess.Popen` children spawned by the remote responder.

    Guarantees single-flight execution for periodic account-pool refreshes, enforces a timeout cap
    on wedged background refreshes, and polls all detached control launchers (`forersi stop` /
    `resume --detach`) on every responder loop tick so long-running `--ssh` streams never leak
    `<defunct>` zombie processes. Detached controls run in their own session and are never killed
    when the SSH viewer disconnects.
    """

    __slots__ = ("_account_snapshot", "_detached_controls")

    def __init__(self) -> None:
        self._account_snapshot: tuple[subprocess.Popen[bytes], float] | None = None
        self._detached_controls: list[subprocess.Popen[bytes]] = []

    def reap_finished(self) -> None:
        """Poll every tracked child process and terminate/reap any timed-out account snapshot."""
        if self._account_snapshot is not None:
            snapshot_proc, started_at = self._account_snapshot
            if snapshot_proc.poll() is not None:
                self._account_snapshot = None
            elif time.monotonic() - started_at >= _ACCOUNT_SNAPSHOT_TIMEOUT_SECONDS:
                self._terminate_and_reap(snapshot_proc, grace_seconds=1.0)
                self._account_snapshot = None

        if self._detached_controls:
            self._detached_controls = [
                control_proc
                for control_proc in self._detached_controls
                if control_proc.poll() is None
            ]

    def spawn_account_snapshot(self, argv: Sequence[str]) -> bool:
        """Spawn a single-flight background account snapshot child unless one is already active."""
        self.reap_finished()
        if self._account_snapshot is not None:
            return False
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
        )
        self._account_snapshot = (proc, time.monotonic())
        return True

    def spawn_detached_control(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
    ) -> None:
        """Spawn a detached control command in its own session while retaining its handle to reap."""
        self.reap_finished()
        proc = subprocess.Popen(
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=(os.name != "nt"),
            creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
        )
        self._detached_controls.append(proc)

    def close(self) -> None:
        """Terminate and reap any in-flight periodic snapshot; reap already-exited detached controls."""
        if self._account_snapshot is not None:
            snapshot_proc, _ = self._account_snapshot
            self._terminate_and_reap(snapshot_proc, grace_seconds=1.0)
            self._account_snapshot = None
        self.reap_finished()

    @staticmethod
    def _terminate_and_reap(proc: subprocess.Popen[bytes], *, grace_seconds: float) -> None:
        """Terminate `proc` if still running and always wait so no zombie survives."""
        if proc.poll() is not None:
            return
        with suppress(OSError):
            proc.terminate()
        try:
            proc.wait(timeout=grace_seconds)
            return
        except subprocess.TimeoutExpired:
            pass
        with suppress(OSError):
            proc.kill()
        with suppress(OSError, subprocess.SubprocessError):
            proc.wait(timeout=2.0)


def run_oneshot_cli_control(
    subcommand: Sequence[str],
    *,
    session_name: str,
    session_directory: Path,
    record: Mapping[str, object] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run one foreground remote `forersi <subcommand>` CLI command and return its result."""
    effective_record = (
        record
        if record is not None
        else read_json_dict(session_directory / "runtime" / "workflow.json")
    )
    return subprocess.run(
        build_remote_forersi_cli_command(
            *subcommand,
            session_name=session_name,
            session_directory=session_directory,
            record=effective_record,
        ),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
    )


def refresh_remote_account_pools_snapshot(
    session_directory: Path,
    *,
    background: bool = False,
    child_tracker: RemoteChildProcessTracker,
) -> None:
    """Invoke `forersi.agent_runtimes.account_profiles.pool_snapshot --snapshot-remote-accounts`."""
    raw_record = read_json_dict(session_directory / "runtime" / "workflow.json")
    remote_python = resolve_workflow_record_python(
        raw_record,
        session_directory=session_directory,
    )
    argv = [
        remote_python,
        "-m",
        "forersi.agent_runtimes.account_profiles.pool_snapshot",
        "--snapshot-remote-accounts",
        str(session_directory),
    ]
    with suppress(OSError, subprocess.SubprocessError):
        if background:
            child_tracker.spawn_account_snapshot(argv)
        else:
            subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=5.0,
                check=False,
                creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
            )


def handle_remote_control_command(
    command_message: Mapping[str, object],
    session_directory: Path,
    session_name: str,
    *,
    child_tracker: RemoteChildProcessTracker,
) -> None:
    """Apply stop/resume requests, task revisions, `stop.json` clears, or preferences atomically."""
    command_kind = str(command_message.get("cmd") or "")
    target_workflow_dir = resolve_target_workflow_directory(
        session_directory, command_message.get("subworkflow")
    )
    if target_workflow_dir is None:
        return
    target_session_name = (
        session_name if target_workflow_dir == session_directory else target_workflow_dir.name
    )
    record_file = target_workflow_dir / "runtime" / "workflow.json"

    if command_kind == "stop_request":
        stop_mode = "finish" if command_message.get("mode") == "finish" else "pause"
        raw_record = read_json_dict(record_file)
        _, effective_state, standby_live = reconcile_remote_workflow_record(
            raw_record,
            session_directory=target_workflow_dir,
        )
        if stop_mode == "finish" and effective_state != "running" and not standby_live:
            remote_python = resolve_workflow_record_python(
                raw_record,
                session_directory=target_workflow_dir,
            )
            try:
                finalized = subprocess.run(
                    [
                        remote_python,
                        "-m",
                        "forersi.workflow_runtimes.handoffs.quota_recovery",
                        "--finalize-paused-stop",
                        str(target_workflow_dir),
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=15.0,
                    check=False,
                    creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
                )
                finalized_ok = finalized.returncode == 0
            except (OSError, subprocess.SubprocessError):
                finalized_ok = False
            if not finalized_ok:
                write_atomic_remote_bytes(
                    target_workflow_dir / "runtime" / ".stop-request", b"finish\n"
                )
                with suppress(OSError, subprocess.SubprocessError):
                    child_tracker.spawn_detached_control(
                        build_remote_forersi_cli_command(
                            "stop",
                            session_name=target_session_name,
                            session_directory=target_workflow_dir,
                            record=raw_record,
                        )
                    )
        else:
            write_atomic_remote_bytes(
                target_workflow_dir / "runtime" / ".stop-request", f"{stop_mode}\n".encode()
            )
    elif command_kind == "resume_request":
        raw_record = read_json_dict(record_file)
        preserve_pause = bool(command_message.get("preserve_pause_at_cost"))
        _, _, standby_live = reconcile_remote_workflow_record(
            raw_record,
            session_directory=target_workflow_dir,
        )
        if standby_live:
            payload = b"resume_preserve_pause\n" if preserve_pause else b"resume\n"
            write_atomic_remote_bytes(target_workflow_dir / "runtime" / ".resume-request", payload)
        else:
            child_env = (
                {**os.environ, "FORERSI_PRESERVE_PAUSE_AT_COST": "1"} if preserve_pause else None
            )
            with suppress(OSError, subprocess.SubprocessError):
                child_tracker.spawn_detached_control(
                    build_remote_forersi_cli_command(
                        "resume",
                        "--detach",
                        session_name=target_session_name,
                        session_directory=target_workflow_dir,
                        record=raw_record,
                    ),
                    env=child_env,
                )
    elif command_kind == "push_task_revision":
        file_name = str(command_message.get("filename") or "")
        if (
            file_name.startswith("revision_")
            and file_name.endswith(".json")
            and "/" not in file_name
            and "\\" not in file_name
            and ".." not in file_name
        ):
            task_root = (target_workflow_dir / "runtime" / "task").resolve()
            destination = (task_root / file_name).resolve()
            if destination.parent == task_root and not destination.exists():
                decoded_bytes = base64.b64decode(str(command_message.get("content_b64") or ""))
                write_atomic_remote_bytes(destination, decoded_bytes)
    elif command_kind == "clear_task_stop":
        stop_file = target_workflow_dir / "runtime" / "task" / "stop.json"
        expected_cause = command_message.get("cause")
        expected_revision = command_message.get("revision_number")
        has_cause = isinstance(expected_cause, str) and bool(expected_cause)
        has_revision = isinstance(expected_revision, int) and not isinstance(
            expected_revision, bool
        )
        should_clear = True
        if (has_cause or has_revision) and stop_file.is_file():
            current_stop = read_json_dict(stop_file)
            if (has_cause and current_stop.get("cause") != expected_cause) or (
                has_revision and current_stop.get("revision_number") != expected_revision
            ):
                should_clear = False
        if should_clear:
            with suppress(OSError):
                stop_file.unlink(missing_ok=True)
    elif command_kind == "update_workflow_preferences" and record_file.is_file():
        _apply_remote_workflow_preferences(
            session_name=target_session_name,
            session_directory=target_workflow_dir,
            record_file=record_file,
            command_message=command_message,
        )
    elif command_kind == "account_control":
        payload_b64 = str(command_message.get("payload_b64") or "").strip()
        if payload_b64:
            raw_record = read_json_dict(record_file)
            remote_python = resolve_workflow_record_python(
                raw_record,
                session_directory=target_workflow_dir,
            )
            with suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    [
                        remote_python,
                        "-m",
                        "forersi.agent_runtimes.account_profiles.pool_snapshot",
                        "--apply-account-control",
                        str(target_workflow_dir),
                        payload_b64,
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=30.0,
                    check=False,
                    creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
                )


def _apply_remote_workflow_preferences(
    *,
    session_name: str,
    session_directory: Path,
    record_file: Path,
    command_message: Mapping[str, object],
) -> None:
    """Persist `auto_resume`, `harness`/`entry_model` (preserving `mtime`), and `operator_pause.json`."""
    auto_resume = command_message.get("auto_resume_on_quota_reset")
    raw_harness = command_message.get("harness")
    has_entry_model = "entry_model" in command_message
    raw_entry_model = command_message.get("entry_model")
    has_pause_at_cost = bool(command_message.get("has_pause_at_cost"))
    raw_pause_at_cost = command_message.get("pause_at_cost_usd")
    armed_for_next_resume = bool(command_message.get("armed_for_next_resume"))

    prior_stat = None
    with suppress(OSError):
        prior_stat = record_file.stat()
    parsed_record = read_json_dict(record_file)
    _, effective_state, _ = reconcile_remote_workflow_record(
        parsed_record,
        session_directory=record_file.parent.parent,
    )
    auto_resume_changed = False
    changed = False
    if parsed_record:
        if isinstance(auto_resume, bool) and (
            parsed_record.get("auto_resume_on_quota_reset") != auto_resume
            or not parsed_record.get("auto_resume_configured")
        ):
            parsed_record["auto_resume_on_quota_reset"] = auto_resume
            parsed_record["auto_resume_configured"] = True
            auto_resume_changed = True
            changed = True
        if (
            isinstance(raw_harness, str)
            and raw_harness
            and parsed_record.get("harness") != raw_harness
        ):
            parsed_record["harness"] = raw_harness
            changed = True
        if (
            has_entry_model
            and (raw_entry_model is None or isinstance(raw_entry_model, str))
            and parsed_record.get("entry_model") != raw_entry_model
        ):
            parsed_record["entry_model"] = raw_entry_model
            changed = True
        if changed:
            encoded_record = (
                json.dumps(parsed_record, indent=2, ensure_ascii=False) + "\n"
            ).encode("utf-8")
            write_atomic_remote_bytes(record_file, encoded_record)
            if prior_stat is not None and effective_state != "running":
                with suppress(OSError):
                    os.utime(record_file, ns=(prior_stat.st_atime_ns, prior_stat.st_mtime_ns))

    if has_pause_at_cost:
        pause_file = session_directory / "runtime" / "operator_pause.json"
        existing_pause = read_json_dict(pause_file)
        existing_triggered = existing_pause.get("triggered_pause")
        raw_rev = existing_pause.get("rev", 0)
        next_rev = (
            raw_rev if isinstance(raw_rev, int) and not isinstance(raw_rev, bool) else 0
        ) + 1
        normalized_pause: float | None = None
        if (
            raw_pause_at_cost is not None
            and not isinstance(raw_pause_at_cost, bool)
            and isinstance(raw_pause_at_cost, (int, float))
            and math.isfinite(float(raw_pause_at_cost))
            and float(raw_pause_at_cost) > 0.0
        ):
            normalized_pause = round(float(raw_pause_at_cost), 6)
        if normalized_pause is None and not isinstance(existing_triggered, dict):
            with suppress(OSError):
                pause_file.unlink(missing_ok=True)
        else:
            next_payload: dict[str, object] = {"rev": next_rev}
            if normalized_pause is not None:
                next_payload["pause_at_cost_usd"] = normalized_pause
                if armed_for_next_resume and effective_state != "running":
                    next_payload["armed_for_next_resume"] = True
            if isinstance(existing_triggered, dict):
                next_payload["triggered_pause"] = existing_triggered
            encoded_pause = (json.dumps(next_payload, indent=2, ensure_ascii=False) + "\n").encode(
                "utf-8"
            )
            write_atomic_remote_bytes(pause_file, encoded_pause)

    should_sync_quota_watcher = (
        isinstance(auto_resume, bool)
        and session_directory.parent.name != "subworkflows"
        and (
            auto_resume_changed
            or (auto_resume and effective_state != "running")
            or (
                not auto_resume
                and any(
                    (session_directory / "runtime" / lock_name).is_file()
                    for lock_name in (".host-guardian.json", ".quota-auto-resume.json")
                )
            )
        )
    )
    if should_sync_quota_watcher:
        remote_python = resolve_workflow_record_python(
            parsed_record,
            session_directory=session_directory,
        )
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                [
                    remote_python,
                    "-m",
                    "forersi.workflow_runtimes.handoffs.quota_recovery",
                    "--set-auto-resume",
                    session_name,
                    str(session_directory),
                    "1" if auto_resume else "0",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=15.0,
                check=False,
                creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
            )
