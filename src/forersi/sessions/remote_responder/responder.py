# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Top-level stdio entry point and streaming event loop for the remote SSH responder.

Decodes the Base64 startup request from `sys.argv[1]`, dispatches one-shot `list`/`stop`/
`resume_detach` requests, or drives the continuous stdin-control + delta-streaming loop with
symmetric child-process cleanup on EOF, `quit`, `BrokenPipeError`, or unexpected error.
"""

from __future__ import annotations

import base64
import json
import queue
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path

from .controls import (
    ACCOUNT_SNAPSHOT_POLL_INTERVAL_SECONDS,
    RemoteChildProcessTracker,
    handle_remote_control_command,
    refresh_remote_account_pools_snapshot,
    run_oneshot_cli_control,
)
from .delta_sync import SessionDeltaScanner
from .host_env import serialize_host_resources
from .primitives import emit_delta_frames, emit_protocol_frame, read_json_dict, safe_expanduser
from .session_state import (
    list_remote_sessions_table,
    reconcile_remote_workflow_record,
    resolve_remote_session_directory,
)

__all__ = [
    "run_remote_stdio_responder",
]

_HOST_RESOURCES_POLL_INTERVAL_SECONDS = 5.0
_HEARTBEAT_INTERVAL_SECONDS = 15.0
_STDIN_POLL_TIMEOUT_SECONDS = 0.5


def run_remote_stdio_responder(encoded_argument: str | None = None) -> None:
    """Decode Base64 startup arguments and serve `list`, control, or continuous delta streaming.

    Called as the entry point of the remote SSH bundle executed by `sessions/remote_mirror/protocol.py`.

    Responder flow:
        decode Base64 JSON request --> validate explicit `--output-dir` via `safe_expanduser`
            +-- mode == "list"                     --> emit session inventory rows --> END
            +-- mode in ("stop", "resume_detach")  --> invoke remote `forersi` CLI --> emit result --> END
            +-- mode in ("stream", "resume_and_stream")
                    --> optional detached `resume` when stopped
                    --> emit bounded initial `delta` batch (`lineage.sqlite3` backup + metadata)
                    --> loop: drain stdin control queue (`ack`) + emit batched `delta` / `keepalive`
        [stdin EOF / `quit` / BrokenPipeError / error] --> `child_tracker.close()` (reap children)
    """
    argument_token = encoded_argument if encoded_argument is not None else sys.argv[1]
    request_config = json.loads(base64.b64decode(argument_token).decode("utf-8"))
    mode = str(request_config["mode"])
    raw_output_dir = request_config.get("output_dir")
    explicit_output_dir = str(raw_output_dir) if isinstance(raw_output_dir, str) else None

    if explicit_output_dir and safe_expanduser(explicit_output_dir) is None:
        emit_protocol_frame(
            {
                "type": "error",
                "message": f"Invalid --output-dir path: {explicit_output_dir!r}.",
            }
        )
        return

    if mode == "list":
        emit_protocol_frame(
            {"type": "list", "rows": list_remote_sessions_table(explicit_output_dir)}
        )
        return

    session_name = str(request_config["session"])
    session_directory = resolve_remote_session_directory(session_name, explicit_output_dir)

    if mode in ("stop", "resume_detach"):
        subcommand = ("stop",) if mode == "stop" else ("resume", "--detach")
        completed = run_oneshot_cli_control(
            subcommand,
            session_name=session_name,
            session_directory=session_directory,
        )
        emit_protocol_frame(
            {
                "type": "control_result",
                "returncode": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
            }
        )
        return

    record_file = session_directory / "runtime" / "workflow.json"
    if not record_file.is_file():
        emit_protocol_frame(
            {
                "type": "error",
                "message": (
                    f"Session {session_name!r} does not exist on remote host ({session_directory})."
                ),
            }
        )
        return

    if mode == "resume_and_stream":
        raw_record = read_json_dict(record_file)
        _, effective_state, _ = reconcile_remote_workflow_record(
            raw_record,
            session_directory=session_directory,
        )
        if effective_state != "running":
            completed = run_oneshot_cli_control(
                ("resume", "--detach"),
                session_name=session_name,
                session_directory=session_directory,
                record=raw_record,
            )
            if completed.returncode != 0:
                message = (completed.stderr or completed.stdout or "Remote resume failed.").strip()
                emit_protocol_frame({"type": "error", "message": message})
                return

    with suppress(BrokenPipeError):
        _run_stream_loop(session_directory=session_directory, session_name=session_name)


def _run_stream_loop(*, session_directory: Path, session_name: str) -> None:
    """Stream initial and incremental session deltas while handling inbound stdin commands."""
    command_queue: queue.Queue[bytes | None] = queue.Queue()

    def _read_stdin_lines() -> None:
        with suppress(OSError, ValueError):
            for raw_line in sys.stdin.buffer:
                command_queue.put(raw_line)
        command_queue.put(None)

    threading.Thread(target=_read_stdin_lines, daemon=True).start()

    scanner = SessionDeltaScanner(session_directory)
    child_tracker = RemoteChildProcessTracker()
    try:
        refresh_remote_account_pools_snapshot(session_directory, child_tracker=child_tracker)
        last_account_snapshot_at = time.monotonic()
        host_resources_bytes = serialize_host_resources(session_directory)
        last_host_sample_at = time.monotonic()

        initial_batch = scanner.collect(host_resources_bytes)
        emit_delta_frames(
            initial_batch.updates,
            initial_batch.appends,
            initial_batch.removed,
            initial=True,
            sync_warnings=initial_batch.sync_warnings,
        )
        del initial_batch
        last_heartbeat_at = time.monotonic()

        while True:
            child_tracker.reap_finished()
            if _process_pending_commands(
                command_queue,
                session_directory=session_directory,
                session_name=session_name,
                child_tracker=child_tracker,
            ):
                return

            child_tracker.reap_finished()
            now_monotonic = time.monotonic()
            if now_monotonic - last_host_sample_at >= _HOST_RESOURCES_POLL_INTERVAL_SECONDS:
                host_resources_bytes = serialize_host_resources(session_directory)
                last_host_sample_at = now_monotonic
            if now_monotonic - last_account_snapshot_at >= ACCOUNT_SNAPSHOT_POLL_INTERVAL_SECONDS:
                refresh_remote_account_pools_snapshot(
                    session_directory,
                    background=True,
                    child_tracker=child_tracker,
                )
                last_account_snapshot_at = now_monotonic

            delta_batch = scanner.collect(host_resources_bytes)
            if delta_batch.has_changes:
                emit_delta_frames(
                    delta_batch.updates,
                    delta_batch.appends,
                    delta_batch.removed,
                    initial=False,
                    sync_warnings=(
                        delta_batch.sync_warnings if delta_batch.warnings_changed else None
                    ),
                )
                del delta_batch
                last_heartbeat_at = time.monotonic()
            else:
                del delta_batch
                if time.monotonic() - last_heartbeat_at >= _HEARTBEAT_INTERVAL_SECONDS:
                    emit_protocol_frame({"type": "keepalive"})
                    last_heartbeat_at = time.monotonic()
    finally:
        child_tracker.close()


def _process_pending_commands(
    command_queue: queue.Queue[bytes | None],
    *,
    session_directory: Path,
    session_name: str,
    child_tracker: RemoteChildProcessTracker,
) -> bool:
    """Drain queued stdin control lines, emitting `ack` frames; return `True` on EOF or `quit`."""
    for raw_command in _drain_pending_commands(command_queue, timeout=_STDIN_POLL_TIMEOUT_SECONDS):
        if raw_command is None:
            return True
        decoded_line = raw_command.decode("utf-8", errors="replace").strip()
        if not decoded_line:
            continue
        try:
            command_message = json.loads(decoded_line)
        except json.JSONDecodeError:
            continue
        if not isinstance(command_message, dict):
            continue
        command_name = str(command_message.get("cmd") or "")
        if command_name == "quit":
            return True
        command_error: str | None = None
        try:
            handle_remote_control_command(
                command_message,
                session_directory,
                session_name,
                child_tracker=child_tracker,
            )
        except Exception as error:
            command_error = str(error)
        ack_frame: dict[str, object] = {"type": "ack", "cmd": command_name}
        if command_error is not None:
            ack_frame["error"] = command_error
        emit_protocol_frame(ack_frame)
    return False


def _drain_pending_commands(
    command_queue: queue.Queue[bytes | None],
    *,
    timeout: float,
) -> list[bytes | None]:
    """Block up to `timeout` seconds for one command line, then drain any queued follow-ups."""
    batch: list[bytes | None] = []
    try:
        batch.append(command_queue.get(timeout=timeout))
        while True:
            try:
                batch.append(command_queue.get_nowait())
            except queue.Empty:
                break
    except queue.Empty:
        pass
    return batch
