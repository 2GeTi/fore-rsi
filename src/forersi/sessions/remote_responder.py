# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Self-contained stdlib SSH stdio responder streaming remote session deltas and executing controls.

Executed remotely over `ssh -T` via `remote_mirror.remote_python_shell_command` using only the
Python standard library (compatible down to system Python 3.8+) so remote hosts need no open ports,
background daemons, or matched virtualenv imports on `sys.path`. Keeping this responder in a
standalone typed `.py` module ensures Ruff, multi-OS `ty`, and repo hygiene checks validate every line.
"""

from __future__ import annotations

import base64
import ctypes
import json
import math
import os
import platform
import queue
import shlex
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, suppress
from pathlib import Path
from typing import Any

__all__ = [
    "INNER_MIRROR_PREFIX",
    "REMOTE_HOST_RESOURCES_RELATIVE_PATH",
    "REMOTE_PROTOCOL_PREFIX",
    "resolve_workflow_record_python",
    "run_remote_stdio_responder",
    "sample_host_resources",
]

WINDOWS_KERNEL32: Any = None
if os.name == "nt":
    from ctypes import wintypes

    WINDOWS_KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    WINDOWS_KERNEL32.OpenProcess.argtypes = (
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    )
    WINDOWS_KERNEL32.OpenProcess.restype = wintypes.HANDLE
    WINDOWS_KERNEL32.GetExitCodeProcess.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    )
    WINDOWS_KERNEL32.GetExitCodeProcess.restype = wintypes.BOOL
    WINDOWS_KERNEL32.CloseHandle.argtypes = (wintypes.HANDLE,)
    WINDOWS_KERNEL32.CloseHandle.restype = wintypes.BOOL

_DARWIN_HOST_VM_INFO64 = 4
_DARWIN_LIBC: Any = None
_DARWIN_TASK_SELF: int = 0


class _DarwinVmStatistics64(ctypes.Structure):
    """XNU `<mach/vm_statistics.h>` `struct vm_statistics64` rev1 layout (`38` 32-bit words)."""

    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


if sys.platform == "darwin":
    with suppress(OSError, AttributeError, ValueError, TypeError):
        _darwin_cdll = ctypes.CDLL(None)
        _darwin_cdll.mach_host_self.argtypes = ()
        _darwin_cdll.mach_host_self.restype = ctypes.c_uint32
        _darwin_cdll.host_statistics64.argtypes = (
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(_DarwinVmStatistics64),
            ctypes.POINTER(ctypes.c_uint32),
        )
        _darwin_cdll.host_statistics64.restype = ctypes.c_int
        _darwin_cdll.mach_port_deallocate.argtypes = (ctypes.c_uint32, ctypes.c_uint32)
        _darwin_cdll.mach_port_deallocate.restype = ctypes.c_int
        _DARWIN_TASK_SELF = int(ctypes.c_uint32.in_dll(_darwin_cdll, "mach_task_self_").value)
        _DARWIN_LIBC = _darwin_cdll

REMOTE_PROTOCOL_PREFIX = "FORERSI_SYNC:"
INNER_MIRROR_PREFIX = "@inner/"
REMOTE_HOST_RESOURCES_RELATIVE_PATH = "runtime/remote_host_resources.json"
HOST_RESOURCES_POLL_INTERVAL_SECONDS = 5.0
ACCOUNT_SNAPSHOT_POLL_INTERVAL_SECONDS = 30.0
ACCOUNT_SNAPSHOT_TIMEOUT_SECONDS = 60.0
WORKFLOW_LOG_TAIL_BYTE_CAP = 131_072
APPEND_STREAM_CHUNK_BYTES = 524_288
MAX_SYNCED_FILE_BYTES = 67_108_864
MAX_DELTA_FRAME_ENCODED_BYTES = 1_048_576
HEARTBEAT_INTERVAL_SECONDS = 15.0
CODEX_MISSING_ROLLOUT_RECHECK_SECONDS = 5.0
# Standalone remote SSH script (stdin) cannot import `forersi.utils.paths`.
WINDOWS_TRANSIENT_REPLACE_WINERRORS = frozenset({5, 32})
WINDOWS_REPLACE_RETRY_DELAYS_SECONDS = (0.01, 0.02, 0.04, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3)
REMOTE_SUBPROCESS_CREATIONFLAGS = (
    getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
)
CACHED_REMOTE_FORERSI_PYTHON: str | None = None
WORKFLOW_STATE_SIGNATURE_CODES: dict[str, int] = {
    "running": 1,
    "stopped": 2,
    "completed": 3,
    "failed": 4,
    "interrupted": 5,
}

ALLOWED_DOT_DIRECTORIES: frozenset[str] = frozenset({".system_generated", ".claude-plugin"})
EXCLUDED_DIRECTORY_NAMES: frozenset[str] = frozenset(
    {
        "workspaces",
        "artifacts",
        "report_assets",
        ".chart_cache",
        "scratch",
        "browser_sandbox",
        "staging",
        "portable_workflow",
        "portable_active_workflow",
        "git_lineage",
        "ephemeral_subagents",
        "tool_outputs",
        "homes",
        "__pycache__",
        ".git",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
)
EXCLUDED_FILE_NAMES: frozenset[str] = frozenset(
    {
        ".account-control.jsonl",
        ".client-kitty",
        ".client-light",
        ".client-ssh",
        ".client-ssh-error",
        ".client-ssh-sync-warnings.json",
        ".charts-overlay.json",
        ".host-location.json",
        ".resume-request",
        ".stop-request",
        ".workflow-switch",
        "remote_host_resources.json",
        "transcript_full.jsonl",
    }
)
EXCLUDED_SUFFIXES: tuple[str, ...] = (
    ".lock",
    ".sock",
    ".pid",
    ".pyc",
    ".pyo",
    ".sqlite3-wal",
    ".sqlite3-shm",
    ".sqlite3-journal",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".pdf",
    ".mp4",
    ".zip",
    ".tar",
    ".tgz",
    ".gz",
    ".xz",
    ".bz2",
    ".zst",
    ".7z",
    ".whl",
    ".bundle",
    ".parquet",
    ".feather",
    ".arrow",
    ".npy",
    ".npz",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".bin",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
)


def run_remote_stdio_responder(encoded_argument: str | None = None) -> None:
    """Decode Base64 startup arguments and serve `list`, control, or continuous delta streaming.

    Responder flow:
        decode Base64 JSON request
            +-- mode == "list"                     --> emit session inventory rows --> END
            +-- mode in ("stop", "resume_detach")  --> invoke remote `forersi` CLI --> emit result --> END
            +-- mode in ("stream", "resume_and_stream")
                    --> optional detached `resume` when stopped
                    --> emit bounded initial `delta` batch (`lineage.sqlite3` backup + metadata)
                    --> loop: drain stdin control queue (`ack`) + emit batched `delta` / `keepalive`
    """
    argument_token = encoded_argument if encoded_argument is not None else sys.argv[1]
    request_config = json.loads(base64.b64decode(argument_token).decode("utf-8"))
    mode = str(request_config["mode"])
    raw_output_dir = request_config.get("output_dir")
    explicit_output_dir = str(raw_output_dir) if isinstance(raw_output_dir, str) else None

    if explicit_output_dir and _safe_expanduser(explicit_output_dir) is None:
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
        completed = subprocess.run(
            build_remote_forersi_cli_command(
                *subcommand, session_name=session_name, session_directory=session_directory
            ),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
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
                "message": f"Session {session_name!r} does not exist on remote host ({session_directory}).",
            }
        )
        return

    if mode == "resume_and_stream":
        _, effective_state, _ = reconcile_remote_workflow_record(
            _read_json(record_file),
            session_directory=session_directory,
        )
        if effective_state != "running":
            completed = subprocess.run(
                build_remote_forersi_cli_command(
                    "resume",
                    "--detach",
                    session_name=session_name,
                    session_directory=session_directory,
                ),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                creationflags=REMOTE_SUBPROCESS_CREATIONFLAGS,
            )
            if completed.returncode != 0:
                message = (completed.stderr or completed.stdout or "Remote resume failed.").strip()
                emit_protocol_frame({"type": "error", "message": message})
                return

    command_queue: queue.Queue[bytes | None] = queue.Queue()

    def read_stdin_lines() -> None:
        with suppress(OSError, ValueError):
            for raw_line in sys.stdin.buffer:
                command_queue.put(raw_line)
        command_queue.put(None)

    threading.Thread(target=read_stdin_lines, daemon=True).start()

    known_signatures: dict[str, tuple[int, ...]] = {}
    streamed_offsets: dict[str, tuple[int, int, int, int, int]] = {}
    codex_rollout_cache: dict[str, tuple[Path | None, float]] = {}
    child_tracker = _RemoteChildProcessTracker()
    try:
        refresh_remote_account_pools_snapshot(session_directory, child_tracker=child_tracker)
        last_account_snapshot_at = time.monotonic()
        host_resources_bytes = _serialize_host_resources(session_directory)
        last_host_sample_at = time.monotonic()
        initial_updates, initial_appends, initial_removed, initial_sync_warnings = (
            collect_session_delta(
                session_directory,
                known_signatures,
                streamed_offsets,
                codex_rollout_cache,
                host_resources_bytes,
            )
        )
        emit_delta_frames(
            initial_updates,
            initial_appends,
            initial_removed,
            initial=True,
            sync_warnings=initial_sync_warnings,
        )
        last_sync_warning_keys = _sync_warning_dedup_key(initial_sync_warnings)
        initial_updates.clear()
        initial_appends.clear()
        initial_removed.clear()
        initial_sync_warnings.clear()
        last_heartbeat_at = time.monotonic()

        while True:
            child_tracker.reap_finished()
            batch = drain_pending_commands(command_queue, timeout=0.5)
            for raw_command in batch:
                if raw_command is None:
                    return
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
                    return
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

            child_tracker.reap_finished()
            now_monotonic = time.monotonic()
            if now_monotonic - last_host_sample_at >= HOST_RESOURCES_POLL_INTERVAL_SECONDS:
                host_resources_bytes = _serialize_host_resources(session_directory)
                last_host_sample_at = now_monotonic
            if now_monotonic - last_account_snapshot_at >= ACCOUNT_SNAPSHOT_POLL_INTERVAL_SECONDS:
                refresh_remote_account_pools_snapshot(
                    session_directory,
                    background=True,
                    child_tracker=child_tracker,
                )
                last_account_snapshot_at = now_monotonic
            updates, appends, removed, sync_warnings = collect_session_delta(
                session_directory,
                known_signatures,
                streamed_offsets,
                codex_rollout_cache,
                host_resources_bytes,
            )
            warning_keys = _sync_warning_dedup_key(sync_warnings)
            warnings_changed = warning_keys != last_sync_warning_keys
            if updates or appends or removed or warnings_changed:
                emit_delta_frames(
                    updates,
                    appends,
                    removed,
                    initial=False,
                    sync_warnings=sync_warnings if warnings_changed else None,
                )
                if warnings_changed:
                    last_sync_warning_keys = warning_keys
                updates.clear()
                appends.clear()
                removed.clear()
                sync_warnings.clear()
                last_heartbeat_at = time.monotonic()
            elif time.monotonic() - last_heartbeat_at >= HEARTBEAT_INTERVAL_SECONDS:
                emit_protocol_frame({"type": "keepalive"})
                last_heartbeat_at = time.monotonic()
    finally:
        child_tracker.close()


def resolve_workflow_record_python(
    record: Mapping[str, object],
    *,
    session_directory: Path,
) -> str:
    """Resolve the remote Python executable owning `record` without dereferencing venv symlinks."""
    raw_recorded_python = record.get("python_executable")
    if isinstance(raw_recorded_python, str) and raw_recorded_python.strip():
        recorded_path = Path(raw_recorded_python.strip())
        with suppress(OSError):
            if recorded_path.is_file():
                return str(recorded_path)

    pid_value = record.get("pid")
    if (
        os.name != "nt"
        and isinstance(pid_value, int)
        and not isinstance(pid_value, bool)
        and pid_value > 0
    ):
        proc_cmdline = Path(f"/proc/{pid_value}/cmdline")
        with suppress(OSError):
            if proc_cmdline.is_file():
                raw_cmdline = proc_cmdline.read_bytes()
                first_arg = (
                    raw_cmdline.split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
                )
                if first_arg:
                    arg0_path = Path(first_arg)
                    if arg0_path.is_file() and "python" in arg0_path.name.lower():
                        return str(arg0_path)

    bin_subdir = Path("Scripts") if os.name == "nt" else Path("bin")
    python_name = "python.exe" if os.name == "nt" else "python"
    cli_name = "forersi.exe" if os.name == "nt" else "forersi"
    search_roots: list[Path] = []
    raw_workdir = record.get("working_directory")
    if isinstance(raw_workdir, str) and raw_workdir.strip():
        search_roots.append(Path(raw_workdir.strip()))
    search_roots.append(session_directory.parent.parent)
    for root_dir in search_roots:
        with suppress(OSError):
            venv_bin = root_dir / ".venv" / bin_subdir
            venv_python = venv_bin / python_name
            if venv_python.is_file() and (venv_bin / cli_name).is_file():
                return str(venv_python)
    return discover_remote_forersi_python()


class _RemoteChildProcessTracker:
    """Own and reap all background `subprocess.Popen` children spawned by `remote_responder.py`.

    Guarantees single-flight execution for periodic account-pool refreshes, enforces a timeout cap
    on wedged background refreshes, and polls all detached control launchers (`forersi stop` /
    `resume --detach`) on every responder loop tick so long-running `--ssh` streams never leak
    `<defunct>` zombie processes.
    """

    def __init__(self) -> None:
        self._account_snapshot: tuple[subprocess.Popen[bytes], float] | None = None
        self._detached_controls: list[subprocess.Popen[bytes]] = []

    def reap_finished(self) -> None:
        """Poll every tracked child process and terminate/reap any timed-out account snapshot."""
        if self._account_snapshot is not None:
            snapshot_proc, started_at = self._account_snapshot
            if snapshot_proc.poll() is not None:
                self._account_snapshot = None
            elif time.monotonic() - started_at >= ACCOUNT_SNAPSHOT_TIMEOUT_SECONDS:
                self._terminate_and_reap(snapshot_proc, grace_seconds=1.0)
                self._account_snapshot = None

        if self._detached_controls:
            still_running: list[subprocess.Popen[bytes]] = []
            for control_proc in self._detached_controls:
                if control_proc.poll() is None:
                    still_running.append(control_proc)
            self._detached_controls = still_running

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


class _SyncFileSizeLimitError(Exception):
    """Raised when a file grows past `MAX_SYNCED_FILE_BYTES` while being read."""

    def __init__(self, observed_size: int) -> None:
        super().__init__(f"File exceeded sync cap ({observed_size} bytes)")
        self.observed_size = observed_size


def _sync_warning_dedup_key(
    sync_warnings: Sequence[Mapping[str, object]],
) -> tuple[tuple[str, str], ...]:
    """Deduplicate skipped-file warnings by `(path, reason)` so growing files warn once."""
    keys: list[tuple[str, str]] = []
    for entry in sync_warnings:
        path = str(entry.get("path") or "")
        reason = str(entry.get("reason") or "")
        keys.append((path, reason))
    keys.sort()
    return tuple(keys)


def _iter_delta_entries(
    updates: Mapping[str, str],
    appends: Sequence[tuple[str, str]],
) -> Iterator[tuple[str, str, str]]:
    """Yield `(kind, relative_posix, encoded_blob)` lazily, slicing oversized blobs on demand."""
    for relative_posix, encoded_blob in updates.items():
        if len(encoded_blob) <= MAX_DELTA_FRAME_ENCODED_BYTES:
            yield ("update", relative_posix, encoded_blob)
        else:
            for offset in range(0, len(encoded_blob), MAX_DELTA_FRAME_ENCODED_BYTES):
                yield (
                    "update_chunk",
                    relative_posix,
                    encoded_blob[offset : offset + MAX_DELTA_FRAME_ENCODED_BYTES],
                )
    for relative_posix, encoded_blob in appends:
        yield ("append", relative_posix, encoded_blob)


def _iter_delta_batches(
    updates: Mapping[str, str],
    appends: Sequence[tuple[str, str]],
) -> Iterator[tuple[dict[str, str], list[list[str]], list[list[str]]]]:
    """Pack lazy delta entries into bounded `<= MAX_DELTA_FRAME_ENCODED_BYTES` frame batches."""
    current_updates: dict[str, str] = {}
    current_update_chunks: list[list[str]] = []
    current_appends: list[list[str]] = []
    current_encoded_bytes = 0
    for entry_kind, relative_posix, encoded_blob in _iter_delta_entries(updates, appends):
        entry_bytes = len(relative_posix) + len(encoded_blob) + 12
        if (
            current_updates or current_update_chunks or current_appends
        ) and current_encoded_bytes + entry_bytes > MAX_DELTA_FRAME_ENCODED_BYTES:
            yield (current_updates, current_update_chunks, current_appends)
            current_updates = {}
            current_update_chunks = []
            current_appends = []
            current_encoded_bytes = 0
        if entry_kind == "update":
            current_updates[relative_posix] = encoded_blob
        elif entry_kind == "update_chunk":
            current_update_chunks.append([relative_posix, encoded_blob])
        else:
            current_appends.append([relative_posix, encoded_blob])
        current_encoded_bytes += entry_bytes
    if current_updates or current_update_chunks or current_appends:
        yield (current_updates, current_update_chunks, current_appends)


def _emit_packed_delta_batch(
    batch: tuple[dict[str, str], list[list[str]], list[list[str]]],
    *,
    initial: bool,
    batch_index: int,
    is_final_batch: bool,
    removed: list[str],
    warnings_list: list[dict[str, object]] | None,
) -> None:
    """Emit one bounded `delta` protocol frame from a packed batch tuple."""
    batch_updates, batch_update_chunks, batch_appends = batch
    frame: dict[str, object] = {
        "type": "delta",
        "initial": initial,
        "batch_complete": is_final_batch,
        "updates": batch_updates,
        "removed": removed if batch_index == 0 else [],
    }
    if batch_update_chunks:
        frame["update_chunks"] = batch_update_chunks
    if batch_appends:
        frame["appends"] = batch_appends
    if is_final_batch and warnings_list is not None:
        frame["sync_warnings"] = warnings_list
    emit_protocol_frame(frame)


def emit_delta_frames(
    updates: Mapping[str, str],
    appends: Sequence[tuple[str, str]],
    removed: Sequence[str],
    *,
    initial: bool,
    sync_warnings: Sequence[Mapping[str, object]] | None = None,
) -> None:
    """Stream `updates`, chunked oversized blobs, `appends`, and `removed` as bounded `delta` frames.

    Any single compressed Base64 update exceeding `MAX_DELTA_FRAME_ENCODED_BYTES` is sliced lazily
    into ordered `update_chunks` frames using 1-batch lookahead (holding at most one frame batch in
    memory at a time) and reassembled atomically on the mirror when `batch_complete` is `True`.
    """
    removed_list = list(removed)
    warnings_list = [dict(entry) for entry in sync_warnings] if sync_warnings is not None else None
    if not updates and not appends:
        empty_frame: dict[str, object] = {
            "type": "delta",
            "initial": initial,
            "batch_complete": True,
            "updates": {},
            "removed": removed_list,
        }
        if warnings_list is not None:
            empty_frame["sync_warnings"] = warnings_list
        emit_protocol_frame(empty_frame)
        return

    pending_batch: tuple[dict[str, str], list[list[str]], list[list[str]]] | None = None
    batch_index = 0
    for next_batch in _iter_delta_batches(updates, appends):
        if pending_batch is not None:
            _emit_packed_delta_batch(
                pending_batch,
                initial=initial,
                batch_index=batch_index,
                is_final_batch=False,
                removed=removed_list,
                warnings_list=warnings_list,
            )
            batch_index += 1
        pending_batch = next_batch
    if pending_batch is not None:
        _emit_packed_delta_batch(
            pending_batch,
            initial=initial,
            batch_index=batch_index,
            is_final_batch=True,
            removed=removed_list,
            warnings_list=warnings_list,
        )


def drain_pending_commands(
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


def collect_session_delta(
    session_directory: Path,
    known_signatures: dict[str, tuple[int, ...]],
    streamed_offsets: dict[str, tuple[int, int, int, int, int]],
    codex_rollout_cache: dict[str, tuple[Path | None, float]],
    host_resources_bytes: bytes | None = None,
) -> tuple[dict[str, str], list[tuple[str, str]], list[str], list[dict[str, object]]]:
    """Scan `session_directory`, managed inner sessions, and Codex rollouts into compressed deltas."""
    updates: dict[str, str] = {}
    appends: list[tuple[str, str]] = []
    sync_warnings: list[dict[str, object]] = []
    current_paths: set[str] = set()
    managed_inners = discover_remote_managed_inner_directories(session_directory)
    scan_targets: list[tuple[Path, str]] = [
        (session_directory, ""),
        *(
            (inner_dir, f"{INNER_MIRROR_PREFIX}{inner_name}/")
            for inner_name, inner_dir in managed_inners
        ),
    ]
    rollout_files, history_payloads = collect_codex_virtual_entries(
        scan_targets, codex_rollout_cache
    )
    rollout_files.update(collect_external_agy_and_claude_entries(scan_targets))

    for root_dir, virtual_prefix in scan_targets:
        for walk_root, directory_names, file_names in os.walk(root_dir):
            walk_path = Path(walk_root)
            relative_root = walk_path.relative_to(root_dir)
            if walk_path.name == "workflow_archive":
                directory_names[:] = []
            elif walk_path.name == ".system_generated":
                directory_names[:] = ["logs"] if "logs" in directory_names else []
            elif relative_root.parts[-2:] == (".system_generated", "logs"):
                directory_names[:] = []
            else:
                directory_names[:] = [
                    name for name in sorted(directory_names) if is_syncable_directory_name(name)
                ]
            for file_name in sorted(file_names):
                relative_path = (
                    (relative_root / file_name) if relative_root.parts else Path(file_name)
                )
                if not should_sync_relative_path(relative_path.parts):
                    continue
                local_posix = relative_path.as_posix()
                relative_posix = f"{virtual_prefix}{local_posix}"
                if relative_posix in rollout_files:
                    continue
                full_path = walk_path / file_name
                try:
                    file_stat = full_path.stat()
                except OSError:
                    continue
                current_paths.add(relative_posix)
                is_append_stream = is_append_stream_path(relative_path.parts)
                is_workflow_log = len(relative_path.parts) >= 2 and tuple(
                    relative_path.parts[-2:]
                ) == ("runtime", "workflow.log")
                if (
                    not is_append_stream
                    and file_name != "lineage.sqlite3"
                    and not is_workflow_log
                    and file_stat.st_size > MAX_SYNCED_FILE_BYTES
                ):
                    known_signatures[relative_posix] = (
                        -1,
                        file_stat.st_mtime_ns,
                        file_stat.st_size,
                    )
                    sync_warnings.append(
                        {
                            "path": relative_posix,
                            "reason": "size_limit",
                            "size_bytes": file_stat.st_size,
                            "limit_bytes": MAX_SYNCED_FILE_BYTES,
                        }
                    )
                    continue
                signature = build_file_signature(full_path, relative_path.parts, file_stat)
                if known_signatures.get(relative_posix) == signature:
                    continue
                if is_append_stream:
                    streamed = read_append_stream_chunks(
                        full_path, relative_posix, file_stat.st_size, streamed_offsets
                    )
                    if streamed is None:
                        continue
                    base_blob, extra_chunks = streamed
                    if base_blob is not None:
                        updates[relative_posix] = base_blob
                    appends.extend(extra_chunks)
                    known_signatures[relative_posix] = signature
                    continue
                pre_wal_signature = (
                    read_sqlite_wal_signature(full_path) if file_name == "lineage.sqlite3" else ()
                )
                try:
                    payload_bytes = read_syncable_file_bytes(
                        full_path,
                        relative_path.parts,
                        file_stat.st_size,
                        raise_on_size_limit=True,
                    )
                except _SyncFileSizeLimitError as size_err:
                    latest_mtime_ns = file_stat.st_mtime_ns
                    with suppress(OSError):
                        latest_mtime_ns = full_path.stat().st_mtime_ns
                    known_signatures[relative_posix] = (
                        -1,
                        latest_mtime_ns,
                        size_err.observed_size,
                    )
                    sync_warnings.append(
                        {
                            "path": relative_posix,
                            "reason": "size_limit",
                            "size_bytes": size_err.observed_size,
                            "limit_bytes": MAX_SYNCED_FILE_BYTES,
                        }
                    )
                    continue
                if payload_bytes is None:
                    continue
                if (
                    file_name == "lineage.sqlite3"
                    and read_sqlite_wal_signature(full_path) == pre_wal_signature
                ):
                    with suppress(OSError):
                        signature = build_file_signature(
                            full_path, relative_path.parts, full_path.stat()
                        )
                known_signatures[relative_posix] = signature
                updates[relative_posix] = encode_compressed_blob(payload_bytes)

    for virtual_history_posix, history_bytes in history_payloads.items():
        history_signature = (len(history_bytes), zlib.crc32(history_bytes))
        current_paths.add(virtual_history_posix)
        if known_signatures.get(virtual_history_posix) == history_signature:
            continue
        known_signatures[virtual_history_posix] = history_signature
        updates[virtual_history_posix] = encode_compressed_blob(history_bytes)

    for virtual_posix, rollout_path in rollout_files.items():
        try:
            rollout_stat = rollout_path.stat()
        except OSError:
            continue
        rollout_signature = (rollout_stat.st_mtime_ns, rollout_stat.st_size)
        current_paths.add(virtual_posix)
        if known_signatures.get(virtual_posix) == rollout_signature:
            continue
        streamed_rollout = read_append_stream_chunks(
            rollout_path, virtual_posix, rollout_stat.st_size, streamed_offsets
        )
        if streamed_rollout is None:
            continue
        base_blob, extra_chunks = streamed_rollout
        if base_blob is not None:
            updates[virtual_posix] = base_blob
        appends.extend(extra_chunks)
        known_signatures[virtual_posix] = rollout_signature

    if host_resources_bytes is not None:
        host_signature = (len(host_resources_bytes), zlib.crc32(host_resources_bytes))
        encoded_host_resources: str | None = None
        for _, virtual_prefix in scan_targets:
            virtual_host_posix = f"{virtual_prefix}{REMOTE_HOST_RESOURCES_RELATIVE_PATH}"
            current_paths.add(virtual_host_posix)
            if known_signatures.get(virtual_host_posix) != host_signature:
                if encoded_host_resources is None:
                    encoded_host_resources = encode_compressed_blob(host_resources_bytes)
                known_signatures[virtual_host_posix] = host_signature
                updates[virtual_host_posix] = encoded_host_resources

    removed_paths = sorted(set(known_signatures) - current_paths)
    for removed_key in removed_paths:
        known_signatures.pop(removed_key, None)
        streamed_offsets.pop(removed_key, None)
    return updates, appends, removed_paths, sync_warnings


def encode_compressed_blob(raw_bytes: bytes) -> str:
    """Compress `raw_bytes` with zlib level 3 and return an ASCII Base64 string."""
    return base64.b64encode(zlib.compress(raw_bytes, level=3)).decode("ascii")


def is_append_stream_path(relative_parts: Sequence[str]) -> bool:
    """Return `True` for append-only `.jsonl` transcripts and ledgers across root, inner, and sidecars."""
    tail = tuple(relative_parts)
    if len(tail) >= 2 and tail[0] == "@inner":
        tail = tail[2:]
    if len(tail) >= 2 and tail[0] == "subworkflows":
        tail = tail[2:]
    if len(tail) < 2 or tail[0] != "runtime" or not tail[-1].endswith(".jsonl"):
        return False
    if len(tail) == 2:
        return tail[1] == "activity.jsonl"
    if len(tail) == 3 and tail[1] == "turn_senders":
        return True
    return len(tail) >= 4 and tail[1] == "harnesses"


def read_append_stream_chunks(
    full_path: Path,
    relative_posix: str,
    file_size: int,
    streamed_offsets: dict[str, tuple[int, int, int, int, int]],
) -> tuple[str | None, list[tuple[str, str]]] | None:
    """Read incremental or chunked-initial compressed slices for an append-only `.jsonl` stream."""
    try:
        with full_path.open("rb") as handle:
            prev = streamed_offsets.get(relative_posix)
            if prev is not None:
                prev_offset, prev_hcrc, prev_hlen, prev_tcrc, prev_tlen = prev
                head_bytes = handle.read(min(256, max(0, file_size)))
                head_ok = file_size >= prev_offset and (
                    prev_hlen == 0
                    or (
                        len(head_bytes) >= prev_hlen
                        and zlib.crc32(head_bytes[:prev_hlen]) == prev_hcrc
                    )
                )
                seam_bytes = b""
                seam_ok = head_ok
                if head_ok and prev_tlen > 0:
                    handle.seek(prev_offset - prev_tlen)
                    seam_bytes = handle.read(prev_tlen)
                    seam_ok = len(seam_bytes) == prev_tlen and zlib.crc32(seam_bytes) == prev_tcrc
                if seam_ok:
                    if file_size == prev_offset:
                        return (None, [])
                    handle.seek(prev_offset)
                    extra_chunks: list[tuple[str, str]] = []
                    rolling_tail = seam_bytes
                    added = 0
                    while True:
                        chunk = handle.read(APPEND_STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        extra_chunks.append((relative_posix, encode_compressed_blob(chunk)))
                        added += len(chunk)
                        rolling_tail = (
                            chunk[-256:] if len(chunk) >= 256 else (rolling_tail + chunk)[-256:]
                        )
                    if added == 0:
                        return (None, [])
                    new_offset = prev_offset + added
                    if prev_hlen == 0:
                        handle.seek(0)
                        new_head = handle.read(min(256, new_offset))
                        eff_hcrc = zlib.crc32(new_head)
                        eff_hlen = len(new_head)
                    else:
                        eff_hcrc = prev_hcrc
                        eff_hlen = prev_hlen
                    streamed_offsets[relative_posix] = (
                        new_offset,
                        eff_hcrc,
                        eff_hlen,
                        zlib.crc32(rolling_tail),
                        len(rolling_tail),
                    )
                    return (None, extra_chunks)

            handle.seek(0)
            first_chunk = handle.read(APPEND_STREAM_CHUNK_BYTES)
            head_slice = first_chunk[:256]
            rolling_tail = first_chunk[-256:]
            base_blob = encode_compressed_blob(first_chunk)
            total_read = len(first_chunk)
            extra_chunks = []
            while True:
                chunk = handle.read(APPEND_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                extra_chunks.append((relative_posix, encode_compressed_blob(chunk)))
                total_read += len(chunk)
                rolling_tail = chunk[-256:] if len(chunk) >= 256 else (rolling_tail + chunk)[-256:]
            streamed_offsets[relative_posix] = (
                total_read,
                zlib.crc32(head_slice),
                len(head_slice),
                zlib.crc32(rolling_tail),
                len(rolling_tail),
            )
            return (base_blob, extra_chunks)
    except OSError:
        return None


def discover_remote_managed_inner_directories(session_directory: Path) -> list[tuple[str, Path]]:
    """Return up to 2 recent managed inner `(session_name, directory)` pairs for outer RSI sessions."""
    ckpt = _read_json(session_directory / "runtime" / "workflow" / "checkpoint.json")
    if not ckpt:
        return []
    refs: list[str] = []
    raw_managed = ckpt.get("managed_inner_sessions")
    if isinstance(raw_managed, list):
        for item in raw_managed:
            if isinstance(item, str) and item.strip():
                refs.append(item.strip())
    active_ref = ckpt.get("active_inner_session")
    if isinstance(active_ref, str) and active_ref.strip() and active_ref.strip() not in refs:
        refs.append(active_ref.strip())
    if not refs:
        return []

    output_root = session_directory.parent
    sub_root = session_directory / "subworkflows"
    found: list[tuple[str, Path]] = []
    seen_dirs: set[Path] = set()
    seen_names: set[str] = set()
    for raw_ref in refs:
        leaf = raw_ref.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        cand = _safe_expanduser(raw_ref)
        candidates = (
            (cand, output_root / leaf)
            if cand is not None and cand.is_absolute()
            else (output_root / leaf,)
        )
        for cpath in candidates:
            with suppress(OSError):
                resolved = cpath.resolve()
                if (
                    resolved != session_directory.resolve()
                    and not remote_path_is_inside(resolved, sub_root)
                    and resolved not in seen_dirs
                    and resolved.name
                    and resolved.name not in seen_names
                    and resolved.is_dir()
                    and (
                        (resolved / "runtime" / "workflow.json").is_file()
                        or (resolved / "explorations" / "lineage.sqlite3").is_file()
                    )
                ):
                    seen_dirs.add(resolved)
                    seen_names.add(resolved.name)
                    found.append((resolved.name, resolved))
                    break
    return found[-2:]


def sample_host_resources(target_path: Path) -> dict[str, object]:
    """Sample zero-subprocess host OS, CPU, RAM, GPU, load, and disk headroom using stdlib only."""
    sys_name = platform.system()
    os_label = "macOS" if sys_name == "Darwin" else (sys_name or "Host")
    arch = platform.machine() or ""
    os_arch = f"{os_label} {arch}".strip()
    cpu_cores = max(1, os.cpu_count() or 1)

    load_1m: float | None = None
    getloadavg_fn = getattr(os, "getloadavg", None)
    if callable(getloadavg_fn):
        with suppress(OSError):
            load_tuple = getloadavg_fn()
            if isinstance(load_tuple, tuple) and load_tuple:
                load_1m = round(float(load_tuple[0]), 1)

    ram_total_raw, ram_avail_raw = _detect_ram_gib()
    ram_total_gib = round(ram_total_raw, 1) if ram_total_raw is not None else None
    ram_available_gib = round(ram_avail_raw, 1) if ram_avail_raw is not None else None
    gpu_summary = _detect_host_gpus()

    disk_free_gib = 0.0
    disk_total_gib = 0.0
    disk_used_pct = 0.0
    probe = target_path if target_path.exists() else Path.cwd()
    with suppress(OSError):
        usage = shutil.disk_usage(probe)
        gib = float(1024**3)
        disk_free_gib = round(usage.free / gib, 1)
        disk_total_gib = round(usage.total / gib, 1)
        if usage.total > 0:
            disk_used_pct = round((usage.used / usage.total) * 100.0, 1)

    return {
        "os_arch": os_arch,
        "cpu_cores": cpu_cores,
        "load_1m": load_1m,
        "ram_total_gib": ram_total_gib,
        "ram_available_gib": ram_available_gib,
        "gpu_summary": gpu_summary,
        "disk_free_gib": disk_free_gib,
        "disk_total_gib": disk_total_gib,
        "disk_used_pct": disk_used_pct,
    }


def _serialize_host_resources(session_directory: Path) -> bytes:
    """Serialize `sample_host_resources(session_directory)` to deterministic JSON bytes."""
    payload = sample_host_resources(session_directory)
    return (json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")


def _detect_ram_gib() -> tuple[float | None, float | None]:
    """Detect `(total_gib, available_gib)` physical RAM without spawning subprocesses."""
    gib = float(1024**3)
    kib_per_gib = float(1024**2)
    total_gib: float | None = None
    avail_gib: float | None = None

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        with suppress(OSError, ValueError):
            for raw_line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if raw_line.startswith("MemTotal:"):
                    parts = raw_line.split()
                    if len(parts) >= 2 and int(parts[1]) > 0:
                        total_gib = int(parts[1]) / kib_per_gib
                elif raw_line.startswith("MemAvailable:"):
                    parts = raw_line.split()
                    if len(parts) >= 2 and int(parts[1]) >= 0:
                        avail_gib = int(parts[1]) / kib_per_gib
                if total_gib is not None and avail_gib is not None:
                    return (total_gib, avail_gib)

    sysconf_fn = getattr(os, "sysconf", None)
    page_size = 0
    if callable(sysconf_fn):
        with suppress(OSError, ValueError, KeyError):
            page_size = int(sysconf_fn("SC_PAGE_SIZE"))
            phys_pages = int(sysconf_fn("SC_PHYS_PAGES"))
            if total_gib is None and page_size > 0 and phys_pages > 0:
                total_gib = (page_size * phys_pages) / gib

    if (
        sys.platform == "darwin"
        and avail_gib is None
        and page_size > 0
        and _DARWIN_LIBC is not None
    ):
        with suppress(OSError, AttributeError, ValueError, TypeError):
            host_port = int(_DARWIN_LIBC.mach_host_self())
            if host_port:
                try:
                    vm_stat = _DarwinVmStatistics64()
                    word_count = ctypes.c_uint32(
                        ctypes.sizeof(_DarwinVmStatistics64) // ctypes.sizeof(ctypes.c_uint32)
                    )
                    if (
                        _DARWIN_LIBC.host_statistics64(
                            host_port,
                            _DARWIN_HOST_VM_INFO64,
                            ctypes.byref(vm_stat),
                            ctypes.byref(word_count),
                        )
                        == 0
                    ):
                        reclaimable = max(
                            0,
                            int(vm_stat.free_count)
                            + int(vm_stat.inactive_count)
                            + int(vm_stat.purgeable_count),
                        )
                        if reclaimable > 0:
                            cand_avail = (reclaimable * page_size) / gib
                            avail_gib = (
                                min(total_gib, cand_avail) if total_gib is not None else cand_avail
                            )
                finally:
                    if _DARWIN_TASK_SELF:
                        _DARWIN_LIBC.mach_port_deallocate(_DARWIN_TASK_SELF, host_port)

    if sys.platform == "win32":
        with suppress(OSError, AttributeError, ValueError, TypeError):

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            mem_stat = MemoryStatusEx()
            mem_stat.dwLength = ctypes.sizeof(MemoryStatusEx)
            windll = getattr(ctypes, "windll", None)
            if (
                windll is not None
                and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem_stat))
                and mem_stat.ullTotalPhys > 0
            ):
                total_gib = float(mem_stat.ullTotalPhys) / gib
                avail_gib = float(mem_stat.ullAvailPhys) / gib
    return (total_gib, avail_gib)


def _detect_host_gpus() -> str:
    """Detect installed NVIDIA or AMD Instinct GPUs from `/proc` or `/sys` without subprocesses."""
    models: list[str] = []
    nvidia_dir = Path("/proc/driver/nvidia/gpus")
    if nvidia_dir.is_dir():
        with suppress(OSError):
            for entry in sorted(nvidia_dir.iterdir()):
                info_file = entry / "information"
                if not info_file.is_file():
                    continue
                for raw_line in info_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if raw_line.startswith("Model:"):
                        model = " ".join(raw_line.partition(":")[2].split())
                        if model:
                            models.append(model)
                        break
    if not models:
        kfd_nodes = Path("/sys/class/kfd/kfd/topology/nodes")
        if kfd_nodes.is_dir():
            with suppress(OSError):
                for node_dir in sorted(kfd_nodes.iterdir()):
                    props_file = node_dir / "properties"
                    if not props_file.is_file():
                        continue
                    simd_count = 0
                    mkt_name = ""
                    for raw_line in props_file.read_text(
                        encoding="utf-8", errors="ignore"
                    ).splitlines():
                        parts = raw_line.split(None, 1)
                        if len(parts) != 2:
                            continue
                        if parts[0] == "simd_count":
                            with suppress(ValueError):
                                simd_count = int(parts[1].strip())
                        elif parts[0] == "marketing_name":
                            mkt_name = " ".join(parts[1].split())
                    if simd_count > 0:
                        models.append(mkt_name or "AMD GPU")
    if not models:
        return ""
    counts: dict[str, int] = {}
    for name in models:
        counts[name] = counts.get(name, 0) + 1
    return ", ".join(f"{cnt}× {name}" for name, cnt in counts.items())


def collect_codex_virtual_entries(
    scan_targets: Sequence[tuple[Path, str]],
    codex_rollout_cache: dict[str, tuple[Path | None, float]],
) -> tuple[dict[str, Path], dict[str, bytes]]:
    """Collect external Codex rollout JSONL paths and `.history-ids`/`.subagent-ids` virtual blobs."""
    workflow_roots: list[tuple[Path, str]] = []
    for base_root, virtual_prefix in scan_targets:
        workflow_roots.append((base_root, virtual_prefix))
        subworkflows_directory = base_root / "subworkflows"
        if subworkflows_directory.is_dir():
            with suppress(OSError):
                for child_directory in sorted(subworkflows_directory.iterdir()):
                    if child_directory.is_dir():
                        workflow_roots.append(
                            (
                                child_directory,
                                f"{virtual_prefix}subworkflows/{child_directory.name}/",
                            )
                        )

    (
        owned_homes,
        thread_owners,
        indexed_workflow_members,
        indexed_workflow_subagents,
    ) = read_remote_codex_index()
    default_codex_home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
    now_monotonic = time.monotonic()
    rollout_entries: dict[str, Path] = {}
    history_entries: dict[str, bytes] = {}

    for workflow_root, root_prefix in workflow_roots:
        codex_directory = workflow_root / "runtime" / "harnesses" / "codex"
        workflow_keys = {str(workflow_root), str(workflow_root.resolve())}
        owns_native_storage = not is_remote_relocated_session_directory(
            workflow_root,
            _read_json(workflow_root / "runtime" / "workflow.json") or {},
        )
        matched_member_threads: dict[str, list[str]] = {}
        matched_subagent_threads: dict[str, list[str]] = {}
        owned_indexed_threads: set[str] = set()
        active_id_file_threads: set[str] = set()
        discovered_thread_ids: list[str] = []

        def iter_file_thread_ids(file_path: Path) -> Iterator[str]:
            with suppress(OSError):
                for raw_line in file_path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    candidate_id = raw_line.strip()
                    if candidate_id and "/" not in candidate_id and "\\" not in candidate_id:
                        yield candidate_id

        if codex_directory.is_dir():
            for pattern, target_threads in (
                ("*.history-ids", matched_member_threads),
                ("*.subagent-ids", matched_subagent_threads),
            ):
                files: list[Path] = []
                with suppress(OSError):
                    files = sorted(codex_directory.glob(pattern))
                for record_path in files:
                    stem = record_path.name.split(".", 1)[0]
                    if not stem.startswith("member-"):
                        continue
                    bucket = target_threads.setdefault(stem, [])
                    for thread_id in iter_file_thread_ids(record_path):
                        if thread_id not in bucket:
                            bucket.append(thread_id)
                        if thread_id not in discovered_thread_ids:
                            discovered_thread_ids.append(thread_id)
            id_files: list[Path] = []
            with suppress(OSError):
                id_files = sorted(codex_directory.glob("*.id"))
            for id_file in id_files:
                for thread_id in iter_file_thread_ids(id_file):
                    active_id_file_threads.add(thread_id)
                    if thread_id not in discovered_thread_ids:
                        discovered_thread_ids.append(thread_id)

        for indexed_source, target_threads in (
            (indexed_workflow_members, matched_member_threads),
            (indexed_workflow_subagents, matched_subagent_threads),
        ):
            for (indexed_workflow, member_name), thread_list in indexed_source.items():
                if indexed_workflow in workflow_keys and member_name.startswith("member-"):
                    stem = member_name.split(".", 1)[0]
                    bucket = target_threads.setdefault(stem, [])
                    for item_id in thread_list:
                        owned_indexed_threads.add(item_id)
                        if item_id not in bucket:
                            bucket.append(item_id)

        if (
            not codex_directory.is_dir()
            and not matched_member_threads
            and not matched_subagent_threads
        ):
            continue

        relative_codex_posix = f"{root_prefix}runtime/harnesses/codex"

        for suffix, target_threads in (
            (".history-ids", matched_member_threads),
            (".subagent-ids", matched_subagent_threads),
        ):
            for stem, thread_list in sorted(target_threads.items()):
                if thread_list:
                    history_entries[f"{relative_codex_posix}/{stem}{suffix}"] = (
                        "\n".join(thread_list) + "\n"
                    ).encode("utf-8")
                    for item_id in thread_list:
                        if item_id not in discovered_thread_ids:
                            discovered_thread_ids.append(item_id)

        for thread_id in discovered_thread_ids:
            if "/" in thread_id or "\\" in thread_id:
                continue
            is_foreign_thread = any(
                owner not in workflow_keys for owner in thread_owners.get(thread_id, ())
            )
            owned_home = next(
                (
                    owned_homes[(workflow_key, thread_id)]
                    for workflow_key in workflow_keys
                    if (workflow_key, thread_id) in owned_homes
                ),
                None,
            )
            can_probe_native = (
                owns_native_storage
                and not is_foreign_thread
                and (
                    owned_home is not None
                    or thread_id in owned_indexed_threads
                    or thread_id in active_id_file_threads
                )
            )
            cache_key = f"{relative_codex_posix}:{thread_id}"
            cached_entry = codex_rollout_cache.get(cache_key)
            rollout_file: Path | None = None
            if cached_entry is not None:
                cached_path, checked_at = cached_entry
                if cached_path is not None and cached_path.is_file():
                    cached_is_local_snapshot = codex_directory.is_dir() and remote_path_is_inside(
                        cached_path, codex_directory
                    )
                    if not (
                        cached_is_local_snapshot
                        and can_probe_native
                        and (
                            thread_id in active_id_file_threads
                            or now_monotonic - checked_at >= CODEX_MISSING_ROLLOUT_RECHECK_SECONDS
                        )
                    ):
                        rollout_file = cached_path
                elif now_monotonic - checked_at < CODEX_MISSING_ROLLOUT_RECHECK_SECONDS:
                    continue
            if rollout_file is None:
                search_homes: list[Path] = []
                if owned_home is not None and owns_native_storage and not is_foreign_thread:
                    search_homes.append(owned_home)
                if (
                    owns_native_storage
                    and not is_foreign_thread
                    and (thread_id in owned_indexed_threads or thread_id in active_id_file_threads)
                    and default_codex_home not in search_homes
                ):
                    search_homes.append(default_codex_home)
                if codex_directory.is_dir() and codex_directory not in search_homes:
                    search_homes.append(codex_directory)
                rollout_file = locate_remote_codex_rollout(thread_id, search_homes)
                codex_rollout_cache[cache_key] = (rollout_file, now_monotonic)
            if rollout_file is not None:
                virtual_posix = f"{relative_codex_posix}/sessions/{rollout_file.name}"
                rollout_entries[virtual_posix] = rollout_file
    return rollout_entries, history_entries


def collect_external_agy_and_claude_entries(
    scan_targets: Sequence[tuple[Path, str]],
) -> dict[str, Path]:
    """Stream external unmirrored or newer `agy` and `claude` member JSONLs on live/faulted runs."""
    workflow_roots: list[tuple[Path, str]] = []
    for base_root, virtual_prefix in scan_targets:
        workflow_roots.append((base_root, virtual_prefix))
        subworkflows_directory = base_root / "subworkflows"
        if subworkflows_directory.is_dir():
            with suppress(OSError):
                for child_directory in sorted(subworkflows_directory.iterdir()):
                    if child_directory.is_dir():
                        workflow_roots.append(
                            (
                                child_directory,
                                f"{virtual_prefix}subworkflows/{child_directory.name}/",
                            )
                        )

    agy_brain_roots: list[Path] = []
    for gemini_store in ("antigravity-cli", "antigravity"):
        cand_brain = Path.home() / ".gemini" / gemini_store / "brain"
        if cand_brain.is_dir():
            agy_brain_roots.append(cand_brain)
    agy_profiles_root = (
        remote_user_state_directory() / "account_profiles" / "antigravity" / "profiles"
    )
    if agy_profiles_root.is_dir():
        with suppress(OSError):
            for prof_dir in sorted(agy_profiles_root.iterdir()):
                for sub_brain in (
                    prof_dir / "brain",
                    prof_dir / ".gemini" / "antigravity-cli" / "brain",
                    prof_dir / ".gemini" / "antigravity" / "brain",
                ):
                    if sub_brain.is_dir() and sub_brain not in agy_brain_roots:
                        agy_brain_roots.append(sub_brain)

    claude_profile_roots: list[Path] = []
    claude_account_root = remote_user_state_directory() / "account_profiles" / "claude"
    active_claude_id = str(
        _read_json(claude_account_root / "active.json").get("profile_id") or ""
    ).strip()
    if active_claude_id and active_claude_id not in ("default", "none"):
        cand_active_claude = claude_account_root / "profiles" / active_claude_id
        if cand_active_claude.is_dir():
            claude_profile_roots.append(cand_active_claude)
    env_claude_dir = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    if env_claude_dir and not _is_foreign_os_path(env_claude_dir):
        cand_env_claude = _safe_expanduser(env_claude_dir)
        if cand_env_claude is not None and cand_env_claude.is_dir() and cand_env_claude not in claude_profile_roots:
            claude_profile_roots.append(cand_env_claude)
    default_claude_dir = Path.home() / ".claude"
    if default_claude_dir.is_dir() and default_claude_dir not in claude_profile_roots:
        claude_profile_roots.append(default_claude_dir)
    claude_profiles_root = claude_account_root / "profiles"
    if claude_profiles_root.is_dir():
        with suppress(OSError):
            for prof_dir in sorted(claude_profiles_root.iterdir()):
                if prof_dir.is_dir() and prof_dir not in claude_profile_roots:
                    claude_profile_roots.append(prof_dir)

    external_entries: dict[str, Path] = {}
    for workflow_root, root_prefix in workflow_roots:
        if is_remote_relocated_session_directory(
            workflow_root,
            _read_json(workflow_root / "runtime" / "workflow.json") or {},
        ):
            continue

        agy_dir = workflow_root / "runtime" / "harnesses" / "agy"
        if agy_dir.is_dir() and agy_brain_roots:
            agy_pairs: list[tuple[str, str]] = []
            seen_agy_pairs: set[tuple[str, str]] = set()
            for pattern in ("member-*.history-ids", "member-*.id"):
                files: list[Path] = []
                with suppress(OSError):
                    files = sorted(agy_dir.glob(pattern))
                for meta_file in files:
                    stem = meta_file.name.split(".", 1)[0]
                    if not stem.startswith("member-"):
                        continue
                    with suppress(OSError):
                        for raw_line in meta_file.read_text(
                            encoding="utf-8", errors="replace"
                        ).splitlines():
                            conv_id = raw_line.strip()
                            if (
                                conv_id
                                and "/" not in conv_id
                                and "\\" not in conv_id
                                and (stem, conv_id) not in seen_agy_pairs
                            ):
                                seen_agy_pairs.add((stem, conv_id))
                                agy_pairs.append((stem, conv_id))
            for stem, conv_id in agy_pairs:
                owned_transcript = (
                    agy_dir
                    / "conversations"
                    / stem
                    / conv_id
                    / ".system_generated"
                    / "logs"
                    / "transcript.jsonl"
                )
                best_path: Path | None = None
                best_key = (-1, -1)
                if owned_transcript.is_file():
                    with suppress(OSError):
                        st = owned_transcript.stat()
                        best_key = (st.st_size, st.st_mtime_ns)
                for brain_root in agy_brain_roots:
                    ext_transcript = (
                        brain_root / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
                    )
                    if not ext_transcript.is_file():
                        continue
                    with suppress(OSError):
                        if owned_transcript.is_file() and os.path.samefile(
                            ext_transcript, owned_transcript
                        ):
                            continue
                        ext_st = ext_transcript.stat()
                        cand_key = (ext_st.st_size, ext_st.st_mtime_ns)
                        if cand_key > best_key:
                            best_key = cand_key
                            best_path = ext_transcript
                if best_path is not None:
                    virtual_posix = (
                        f"{root_prefix}runtime/harnesses/agy/conversations/{stem}/{conv_id}"
                        "/.system_generated/logs/transcript.jsonl"
                    )
                    external_entries[virtual_posix] = best_path

        claude_dir = workflow_root / "runtime" / "harnesses" / "claude"
        if claude_dir.is_dir():
            claude_bindings: list[tuple[str, dict[str, object]]] = []
            with suppress(OSError):
                for history_file in sorted(claude_dir.glob("member-*.history-sessions")):
                    stem = history_file.name.split(".", 1)[0]
                    if not stem.startswith("member-"):
                        continue
                    with suppress(OSError):
                        for raw_line in history_file.read_text(
                            encoding="utf-8", errors="replace"
                        ).splitlines():
                            stripped = raw_line.strip()
                            if not stripped:
                                continue
                            with suppress(ValueError):
                                parsed_hist = json.loads(stripped)
                                if isinstance(parsed_hist, dict):
                                    claude_bindings.append((stem, parsed_hist))
                for session_file in sorted(claude_dir.glob("member-*.session")):
                    stem = session_file.name.split(".", 1)[0]
                    if not stem.startswith("member-"):
                        continue
                    parsed_sess = _read_json(session_file)
                    if parsed_sess:
                        claude_bindings.append((stem, parsed_sess))

            for stem, parsed in claude_bindings:
                conv_id = str(parsed.get("id") or "").strip()
                if not conv_id or "/" in conv_id or "\\" in conv_id:
                    continue
                raw_link = str(parsed.get("transcript_link") or "").strip()
                raw_previous = parsed.get("previous_transcript_links")
                all_links = [
                    raw_link,
                    *(
                        str(item).strip()
                        for item in (raw_previous if isinstance(raw_previous, list) else ())
                        if isinstance(item, str) and str(item).strip()
                    ),
                ]
                candidate_paths: list[Path] = []
                bound_link_present = False
                for idx, link_str in enumerate(all_links):
                    if not link_str or _is_foreign_os_path(link_str):
                        continue
                    link_cand = _safe_expanduser(link_str)
                    if link_cand is None:
                        continue
                    if link_cand not in candidate_paths:
                        candidate_paths.append(link_cand)
                    if idx == 0:
                        with suppress(OSError):
                            bound_link_present = link_cand.is_file()

                if not bound_link_present:
                    raw_profile = str(parsed.get("native_profile") or "").strip()
                    search_profiles: list[Path] = []
                    if (
                        raw_profile
                        and not _is_foreign_os_path(raw_profile)
                        and (prof_cand := _safe_expanduser(raw_profile)) is not None
                    ):
                        search_profiles.append(prof_cand)
                    for fb_prof in claude_profile_roots:
                        if fb_prof not in search_profiles:
                            search_profiles.append(fb_prof)
                    for prof_dir in search_profiles:
                        projects_root = prof_dir / "projects"
                        if not projects_root.is_dir():
                            continue
                        with suppress(OSError):
                            for cand in sorted(projects_root.glob(f"*/{conv_id}.jsonl")):
                                if cand not in candidate_paths:
                                    candidate_paths.append(cand)

                owned_claude = claude_dir / "projects" / "agents" / stem / f"{conv_id}.jsonl"
                best_claude: Path | None = None
                best_claude_key = (-1, -1)
                if owned_claude.is_file():
                    with suppress(OSError):
                        own_st = owned_claude.stat()
                        best_claude_key = (own_st.st_size, own_st.st_mtime_ns)
                for cand in candidate_paths:
                    with suppress(OSError):
                        if cand.is_symlink():
                            resolved_target = cand.resolve()
                            if not remote_path_is_inside(resolved_target, workflow_root):
                                continue
                        if not cand.is_file():
                            continue
                        if owned_claude.is_file() and os.path.samefile(cand, owned_claude):
                            continue
                        ext_st = cand.stat()
                        if not cand.is_symlink() and ext_st.st_nlink > 1:
                            continue
                        cand_key = (ext_st.st_size, ext_st.st_mtime_ns)
                        if cand_key > best_claude_key:
                            best_claude_key = cand_key
                            best_claude = cand
                if best_claude is not None:
                    virtual_posix = (
                        f"{root_prefix}runtime/harnesses/claude/projects/agents/{stem}"
                        f"/{conv_id}.jsonl"
                    )
                    external_entries[virtual_posix] = best_claude
    return external_entries


def read_remote_codex_index() -> tuple[
    dict[tuple[str, str], Path],
    dict[str, set[str]],
    dict[tuple[str, str], list[str]],
    dict[tuple[str, str], list[str]],
]:
    """Read `(workflow, thread_id) -> codex_home`, thread owners, parent member threads, and subagent threads."""
    session_index_file = remote_user_state_directory() / "sessions.sqlite3"
    if not session_index_file.is_file():
        return {}, {}, {}, {}
    owned_homes: dict[tuple[str, str], Path] = {}
    thread_owners: dict[str, set[str]] = {}
    workflow_members: dict[tuple[str, str], list[str]] = {}
    workflow_subagents: dict[tuple[str, str], list[str]] = {}
    with (
        suppress(OSError, sqlite3.Error, ValueError),
        closing(
            sqlite3.connect(read_only_sqlite_uri(session_index_file), uri=True, timeout=5.0)
        ) as connection,
    ):
        for table_name, target_map in (
            ("codex_thread_history", workflow_members),
            ("codex_threads", workflow_members),
            ("codex_subagent_threads", workflow_subagents),
        ):
            with (
                suppress(sqlite3.Error),
                closing(
                    connection.execute(
                        f"SELECT workflow, member, thread_id, codex_home FROM {table_name} ORDER BY rowid ASC"
                    )
                ) as cursor,
            ):
                for workflow_path, member_name, thread_id, codex_home in cursor.fetchall():
                    clean_workflow = str(workflow_path or "")
                    clean_id = str(thread_id or "")
                    resolved_owner: str | None = None
                    if clean_workflow and clean_id:
                        canonical_owner = clean_workflow
                        with suppress(OSError):
                            resolved_owner = str(Path(clean_workflow).resolve())
                            canonical_owner = resolved_owner
                            if codex_home:
                                owned_homes[(resolved_owner, clean_id)] = Path(str(codex_home))
                        thread_owners.setdefault(clean_id, set()).add(canonical_owner)
                        if codex_home:
                            owned_homes[(clean_workflow, clean_id)] = Path(str(codex_home))
                    if clean_workflow and member_name and clean_id:
                        workflow_keys = (
                            (clean_workflow, resolved_owner)
                            if resolved_owner and resolved_owner != clean_workflow
                            else (clean_workflow,)
                        )
                        for workflow_key in workflow_keys:
                            bucket = target_map.setdefault((workflow_key, str(member_name)), [])
                            if clean_id not in bucket:
                                bucket.append(clean_id)
    return owned_homes, thread_owners, workflow_members, workflow_subagents


def locate_remote_codex_rollout(thread_id: str, search_homes: Sequence[Path]) -> Path | None:
    """Locate the newest uncompressed `rollout-*-<thread_id>*.jsonl` file across `search_homes`.

    On equal `(mtime_ns, file_size)` (for example right after per-turn `shutil.copy2` mirrors a
    live `CODEX_HOME` rollout into `runtime/harnesses/codex/sessions/`), earlier `search_homes`
    (live external `owned_home` / `default_codex_home`) take precedence over the local snapshot.
    """
    pattern = f"rollout-*-{thread_id}*.jsonl"
    candidates: list[tuple[int, Path]] = []
    for home_index, home_directory in enumerate(search_homes):
        sessions_root = home_directory / "sessions"
        if sessions_root.is_dir():
            with suppress(OSError):
                candidates.extend(
                    (home_index, match) for match in sessions_root.rglob(pattern) if match.is_file()
                )
        archived_root = home_directory / "archived_sessions"
        if archived_root.is_dir():
            with suppress(OSError):
                candidates.extend(
                    (home_index, match) for match in archived_root.glob(pattern) if match.is_file()
                )
    if not candidates:
        return None

    def candidate_sort_key(entry: tuple[int, Path]) -> tuple[int, int, int]:
        home_index, candidate_path = entry
        with suppress(OSError):
            candidate_stat = candidate_path.stat()
            return (candidate_stat.st_mtime_ns, candidate_stat.st_size, -home_index)
        return (0, 0, -home_index)

    candidates.sort(key=candidate_sort_key)
    return candidates[-1][1]


def is_syncable_directory_name(directory_name: str) -> bool:
    """Allow normal session subdirectories plus Antigravity's `.system_generated` transcript tree."""
    if directory_name in EXCLUDED_DIRECTORY_NAMES:
        return False
    return not (directory_name.startswith(".") and directory_name not in ALLOWED_DOT_DIRECTORIES)


def read_sqlite_wal_signature(database_path: Path) -> tuple[int, int] | tuple[()]:
    """Return `(st_mtime_ns, st_size)` of `lineage.sqlite3-wal` when present."""
    with suppress(OSError):
        wal_stat = Path(f"{database_path}-wal").stat()
        return (wal_stat.st_mtime_ns, wal_stat.st_size)
    return ()


def is_workflow_record_relative_parts(relative_parts: Sequence[str]) -> bool:
    """Return `True` for root `runtime/workflow.json` and `subworkflows/*/runtime/workflow.json`."""
    return tuple(relative_parts) == ("runtime", "workflow.json") or (
        len(relative_parts) == 4
        and relative_parts[0] == "subworkflows"
        and tuple(relative_parts[2:]) == ("runtime", "workflow.json")
    )


def build_file_signature(
    full_path: Path,
    relative_parts: Sequence[str],
    file_stat: os.stat_result,
) -> tuple[int, ...]:
    """Build a modification/size signature including SQLite WAL/SHM and remote PID liveness."""
    parts = [file_stat.st_mtime_ns, file_stat.st_size]
    if full_path.name == "lineage.sqlite3":
        for wal_suffix in ("-wal", "-shm"):
            with suppress(OSError):
                wal_stat = Path(f"{full_path}{wal_suffix}").stat()
                parts.extend([wal_stat.st_mtime_ns, wal_stat.st_size])
    elif is_workflow_record_relative_parts(relative_parts):
        _, effective_state, standby_live = reconcile_remote_workflow_record(
            _read_json(full_path),
            session_directory=full_path.parent.parent,
        )
        parts.extend(
            [
                WORKFLOW_STATE_SIGNATURE_CODES.get(effective_state, 0),
                1 if standby_live else 0,
            ]
        )
    elif len(relative_parts) >= 2 and tuple(relative_parts[-2:]) == (
        "runtime",
        "operator_pause.json",
    ):
        with suppress(OSError):
            parts.append(zlib.crc32(full_path.read_bytes()))
    return tuple(parts)


def _read_bounded_file_bytes(full_path: Path, limit_bytes: int) -> bytes:
    """Read at most `limit_bytes + 1` bytes and raise `_SyncFileSizeLimitError` if the file exceeds `limit_bytes`."""
    with full_path.open("rb") as handle:
        data = handle.read(limit_bytes + 1)
    if len(data) > limit_bytes:
        observed_size = len(data)
        with suppress(OSError):
            observed_size = max(observed_size, full_path.stat().st_size)
        raise _SyncFileSizeLimitError(observed_size)
    return data


def read_syncable_file_bytes(
    full_path: Path,
    relative_parts: Sequence[str],
    file_size: int,
    *,
    raise_on_size_limit: bool = False,
) -> bytes | None:
    """Read consistent SQLite backup bytes, reconciled workflow JSON, or bounded metadata files."""
    try:
        if full_path.name == "lineage.sqlite3":
            return snapshot_sqlite_database_bytes(full_path)
        if is_workflow_record_relative_parts(relative_parts):
            raw_record = _read_json(full_path)
            if not raw_record:
                if file_size > MAX_SYNCED_FILE_BYTES:
                    if raise_on_size_limit:
                        raise _SyncFileSizeLimitError(file_size)
                    return None
                return _read_bounded_file_bytes(full_path, MAX_SYNCED_FILE_BYTES)
            target_session_dir = full_path.parent.parent
            reconciled_record, _, _ = reconcile_remote_workflow_record(
                raw_record,
                session_directory=target_session_dir,
            )
            reconciled_record["remote_session_directory"] = str(target_session_dir)
            reconciled_record["remote_python_executable"] = resolve_workflow_record_python(
                reconciled_record,
                session_directory=target_session_dir,
            )
            return (json.dumps(reconciled_record, indent=2, ensure_ascii=False) + "\n").encode(
                "utf-8"
            )
        if len(relative_parts) >= 2 and tuple(relative_parts[-2:]) == ("runtime", "workflow.log"):
            with full_path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                current_size = handle.tell()
                if current_size > WORKFLOW_LOG_TAIL_BYTE_CAP:
                    handle.seek(current_size - WORKFLOW_LOG_TAIL_BYTE_CAP)
                    tail_chunk = handle.read(WORKFLOW_LOG_TAIL_BYTE_CAP)
                    newline_offset = tail_chunk.find(b"\n")
                    return tail_chunk[newline_offset + 1 :] if newline_offset != -1 else tail_chunk
                handle.seek(0)
                return handle.read(WORKFLOW_LOG_TAIL_BYTE_CAP)
        if file_size > MAX_SYNCED_FILE_BYTES:
            if raise_on_size_limit:
                raise _SyncFileSizeLimitError(file_size)
            return None
        return _read_bounded_file_bytes(full_path, MAX_SYNCED_FILE_BYTES)
    except _SyncFileSizeLimitError:
        if raise_on_size_limit:
            raise
        return None
    except (OSError, sqlite3.Error, UnicodeError, ValueError):
        return None


def should_sync_relative_path(relative_parts: Sequence[str]) -> bool:
    """Exclude heavy checkouts/artifacts/caches and transient locks while allowing session metadata."""
    if not relative_parts:
        return False
    if any(not is_syncable_directory_name(part) for part in relative_parts[:-1]):
        return False
    file_name = relative_parts[-1]
    if "workflow_archive" in relative_parts[:-1]:
        return relative_parts[-2] == "workflow_archive" and file_name == "history.jsonl"
    if ".system_generated" in relative_parts:
        marker_index = relative_parts.index(".system_generated")
        return tuple(relative_parts[marker_index:]) == (
            ".system_generated",
            "logs",
            "transcript.jsonl",
        )
    if (
        len(relative_parts) >= 4
        and relative_parts[-3:-1] == ("harnesses", "codex")
        and file_name.endswith((".history-ids", ".subagent-ids"))
    ):
        return False
    return not (
        file_name in EXCLUDED_FILE_NAMES
        or (
            file_name.startswith("workflow.")
            and file_name.endswith(".log")
            and file_name != "workflow.log"
        )
        or file_name.startswith(".")
        or file_name.endswith(EXCLUDED_SUFFIXES)
    )


def handle_remote_control_command(
    command_message: Mapping[str, object],
    session_directory: Path,
    session_name: str,
    *,
    child_tracker: _RemoteChildProcessTracker,
) -> None:
    """Apply stop/resume requests, task revisions, `stop.json` clears, or workflow preferences atomically."""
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
        raw_record = _read_json(record_file)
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
        raw_record = _read_json(record_file)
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
        ):
            destination = target_workflow_dir / "runtime" / "task" / file_name
            if not destination.exists():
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
            current_stop = _read_json(stop_file)
            if (has_cause and current_stop.get("cause") != expected_cause) or (
                has_revision and current_stop.get("revision_number") != expected_revision
            ):
                should_clear = False
        if should_clear:
            with suppress(OSError):
                stop_file.unlink(missing_ok=True)
    elif command_kind == "update_workflow_preferences" and record_file.is_file():
        apply_remote_workflow_preferences(
            session_name=target_session_name,
            session_directory=target_workflow_dir,
            record_file=record_file,
            command_message=command_message,
        )
    elif command_kind == "account_control":
        payload_b64 = str(command_message.get("payload_b64") or "").strip()
        if payload_b64:
            raw_record = _read_json(record_file)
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


def refresh_remote_account_pools_snapshot(
    session_directory: Path,
    *,
    background: bool = False,
    child_tracker: _RemoteChildProcessTracker,
) -> None:
    """Invoke `forersi.agent_runtimes.account_profiles.pool_snapshot --snapshot-remote-accounts` on the remote host."""
    record_file = session_directory / "runtime" / "workflow.json"
    raw_record = _read_json(record_file)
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


def resolve_target_workflow_directory(
    session_directory: Path, raw_subworkflow: object
) -> Path | None:
    """Resolve root `session_directory`, `subworkflows/<name>`, or `@inner/<name>[/subworkflows/<child>]`."""
    if raw_subworkflow is None or raw_subworkflow == "":
        return session_directory
    if not isinstance(raw_subworkflow, str):
        return None
    scope = raw_subworkflow.strip().strip("/")
    if not scope:
        return session_directory
    base_dir = session_directory
    if scope.startswith(INNER_MIRROR_PREFIX):
        rest = scope[len(INNER_MIRROR_PREFIX) :]
        inner_name, _, tail = rest.partition("/")
        managed_map = dict(discover_remote_managed_inner_directories(session_directory))
        inner_dir = managed_map.get(inner_name)
        if inner_dir is None:
            return None
        if not tail:
            return inner_dir
        base_dir = inner_dir
        scope = tail.removeprefix("subworkflows/")
    subworkflow_name = scope.removeprefix("subworkflows/")
    if (
        not subworkflow_name
        or subworkflow_name in (".", "..")
        or "/" in subworkflow_name
        or "\\" in subworkflow_name
    ):
        return None
    candidate = (base_dir / "subworkflows" / subworkflow_name).resolve()
    subworkflows_root = (base_dir / "subworkflows").resolve()
    if candidate.parent != subworkflows_root or not candidate.is_dir():
        return None
    return candidate


def apply_remote_workflow_preferences(
    *,
    session_name: str,
    session_directory: Path,
    record_file: Path,
    command_message: Mapping[str, object],
) -> None:
    """Persist `auto_resume_on_quota_reset` and migrated `harness`/`entry_model` preserving `mtime`."""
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
    parsed_record = _read_json(record_file)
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
        existing_pause = _read_json(pause_file)
        existing_triggered = (
            existing_pause.get("triggered_pause") if isinstance(existing_pause, dict) else None
        )
        raw_rev = existing_pause.get("rev") if isinstance(existing_pause, dict) else 0
        next_rev = (raw_rev if isinstance(raw_rev, int) and not isinstance(raw_rev, bool) else 0) + 1
        normalized_pause: float | None = None
        if (
            raw_pause_at_cost is not None
            and not isinstance(raw_pause_at_cost, bool)
            and isinstance(raw_pause_at_cost, int | float)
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
            encoded_pause = (
                json.dumps(next_payload, indent=2, ensure_ascii=False) + "\n"
            ).encode("utf-8")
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


def is_remote_relocated_session_directory(
    session_directory: Path,
    raw_record: Mapping[str, object],
) -> bool:
    """Return whether `session_directory` on the remote host is an unrebased copy or relocated folder."""
    resolved = session_directory.resolve()
    is_subworkflow = resolved.parent.name == "subworkflows"
    root_session = resolved.parent.parent if is_subworkflow else resolved
    current_hostname = (
        os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "")
    )
    probe_roots = (resolved, root_session) if is_subworkflow else (resolved,)
    has_root_marker = False
    for root in probe_roots:
        marker_data = _read_json(root / "runtime" / ".host-location.json")
        if marker_data and isinstance(marker_data.get("host_location"), str):
            if root == root_session:
                has_root_marker = True
            if marker_data["host_location"] != f"{current_hostname}:{root}":
                return True
    root_record = (
        _read_json(root_session / "runtime" / "workflow.json") or {}
        if is_subworkflow
        else raw_record
    )
    saved_name = root_record.get("session_name")
    if isinstance(saved_name, str) and saved_name and saved_name != root_session.name:
        return True
    if has_root_marker:
        return False
    if detect_remote_unmarked_relocation(root_session, root_record):
        return True
    if is_subworkflow:
        return detect_remote_unmarked_relocation(resolved, raw_record)
    return False


def detect_remote_unmarked_relocation(
    session_root: Path,
    record: Mapping[str, object],
) -> bool:
    """Infer cross-directory or cross-host relocation on the remote host when `.host-location.json` is absent."""
    runtime_dir = session_root / "runtime"
    subworkflows_payload = _read_json(runtime_dir / "subworkflows.json")
    raw_subworkflows = (
        subworkflows_payload.get("subworkflows") if isinstance(subworkflows_payload, dict) else None
    )
    if isinstance(raw_subworkflows, list):
        for entry in raw_subworkflows:
            if not isinstance(entry, dict):
                continue
            raw_subworkflow_dir = str(entry.get("directory") or "").strip()
            if raw_subworkflow_dir and (
                (sub_path := _safe_expanduser(raw_subworkflow_dir)) is None
                or not remote_path_is_inside(sub_path, session_root)
            ):
                return True

    database_path = session_root / "explorations" / "lineage.sqlite3"
    if database_path.is_file():
        rows: list[tuple[object, object]] = []
        with (
            suppress(OSError, sqlite3.Error, ValueError),
            closing(
                sqlite3.connect(read_only_sqlite_uri(database_path), uri=True, timeout=5.0)
            ) as connection,
            closing(
                connection.execute(
                    "SELECT exploration_id, code_workspace_path FROM explorations "
                    "WHERE code_workspace_path IS NOT NULL AND code_workspace_path != ''"
                )
            ) as cursor,
        ):
            rows = cursor.fetchall()
        for exploration_id, raw_workspace_path in rows:
            workspace_path_text = str(raw_workspace_path).strip()
            if not workspace_path_text:
                continue
            ws_expanded = _safe_expanduser(workspace_path_text)
            normalized_workspace = workspace_path_text.replace("\\", "/").rstrip("/")
            if "/workspaces/" in normalized_workspace:
                workspace_leaf = normalized_workspace.rsplit("/workspaces/", 1)[1]
                if (
                    workspace_leaf
                    and "/" not in workspace_leaf
                    and (ws_expanded is None or not remote_path_is_inside(ws_expanded, session_root))
                    and (
                        str(exploration_id) != "0"
                        or ws_expanded is None
                        or not ws_expanded.exists()
                        or (session_root / "workspaces" / workspace_leaf).exists()
                    )
                ):
                    return True
            elif str(exploration_id) == "0" and (ws_expanded is None or not ws_expanded.exists()):
                return True

    harnesses_dir = runtime_dir / "harnesses"
    claude_dir = harnesses_dir / "claude"
    if claude_dir.is_dir():
        claude_marker = "/runtime/harnesses/claude/"
        with suppress(OSError):
            for session_file in claude_dir.glob("member-*.session"):
                parsed_session = _read_json(session_file)
                if not isinstance(parsed_session, dict):
                    continue
                raw_link = str(parsed_session.get("transcript_link") or "").strip()
                if not raw_link:
                    continue
                if _is_foreign_os_path(raw_link):
                    return True
                link_path = _safe_expanduser(raw_link)
                if link_path is None:
                    continue
                if link_path.is_symlink():
                    resolved_target = link_path.resolve()
                    normalized_target = str(resolved_target).replace("\\", "/")
                    if claude_marker in normalized_target and not remote_path_is_inside(
                        resolved_target, session_root
                    ):
                        return True
                elif link_path.is_file():
                    conversation_id = str(parsed_session.get("id") or "").strip()
                    raw_member_stem = session_file.name.split(".scope-", 1)[0]
                    member_stem = (
                        raw_member_stem[: -len(".session")]
                        if raw_member_stem.endswith(".session")
                        else raw_member_stem
                    )
                    expected_owned = (
                        claude_dir
                        / "projects"
                        / "agents"
                        / member_stem
                        / f"{conversation_id}.jsonl"
                    )
                    if (
                        conversation_id
                        and expected_owned.is_file()
                        and link_path.stat().st_nlink > 1
                        and not os.path.samefile(link_path, expected_owned)
                    ):
                        return True

    agy_dir = harnesses_dir / "agy"
    if agy_dir.is_dir():
        agy_marker = "/runtime/harnesses/agy/"
        expected_agy_prefix = str(agy_dir.resolve()).replace("\\", "/")
        with suppress(OSError):
            for settings_file in agy_dir.glob("member-*.settings.json"):
                with suppress(OSError, UnicodeError):
                    raw_settings = settings_file.read_text(encoding="utf-8", errors="ignore")
                    normalized_settings = raw_settings.replace("\\\\", "/").replace("\\", "/")
                    if (
                        agy_marker in normalized_settings
                        and expected_agy_prefix not in normalized_settings
                    ):
                        return True

    active_payload = _read_json(runtime_dir / "active_workflow.json")
    if isinstance(active_payload, dict):
        effective_key = (
            "workflow_dir" if active_payload.get("status") == "active" else "fallback_dir"
        )
        for dir_key in ("workflow_dir", "fallback_dir", "previous_workflow_dir"):
            active_dir = str(active_payload.get(dir_key) or "").strip()
            if not active_dir:
                continue
            active_expanded = _safe_expanduser(active_dir)
            if (
                dir_key == effective_key
                and (active_expanded is None or not active_expanded.is_dir())
            ) or (
                remote_path_has_session_internal_marker(active_dir, session_root)
                and (
                    active_expanded is None
                    or not remote_path_is_inside(active_expanded, session_root)
                )
            ):
                return True

    working_dir = record.get("working_directory")
    if isinstance(working_dir, str) and working_dir.strip():
        wd_expanded = _safe_expanduser(working_dir)
        if wd_expanded is None or not wd_expanded.is_dir():
            return True

    cache_dir = record.get("cache_dir")
    if (
        isinstance(cache_dir, str)
        and cache_dir.strip()
        and not remote_is_usable_cache_dir(cache_dir)
    ):
        return True

    saved_task = record.get("task")
    if isinstance(saved_task, str) and saved_task.strip():
        task_candidate = _safe_expanduser(saved_task)
        if task_candidate is None or not task_candidate.is_file():
            return True
        if remote_path_has_session_internal_marker(
            saved_task, session_root
        ) and not remote_path_is_inside(task_candidate, session_root):
            return True

    saved_spec = str(record.get("workflow_spec") or "").strip()
    if saved_spec:
        spec_path_text = strip_remote_workflow_spec_class_suffix(saved_spec)
        spec_expanded = _safe_expanduser(spec_path_text)
        if remote_path_has_session_internal_marker(spec_path_text, session_root) and (
            spec_expanded is None or not remote_path_is_inside(spec_expanded, session_root)
        ):
            return True
        looks_like_local_spec = (
            "/" in spec_path_text
            or "\\" in spec_path_text
            or spec_path_text.endswith(".py")
            or spec_path_text.startswith((".", "~"))
            or (
                len(spec_path_text) >= 2
                and spec_path_text[0].isalpha()
                and spec_path_text[1] == ":"
            )
        )
        if looks_like_local_spec and (spec_expanded is None or not spec_expanded.exists()):
            return True
    return False


def remote_path_is_inside(candidate: Path, root: Path) -> bool:
    """Return whether `candidate` resolves within `root` without crashing on invalid foreign paths."""
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def _safe_expanduser(path: str | Path) -> Path | None:
    """Expand `~` / `~user` without raising `RuntimeError` or fabricating Windows profiles."""
    if isinstance(path, str):
        if not path.strip() or "\x00" in path:
            return None
        candidate = Path(path)
    else:
        if "\x00" in str(path):
            return None
        candidate = path
    try:
        if (
            os.name == "nt"
            and not (candidate.drive or candidate.root)
            and candidate.parts
            and candidate.parts[0].startswith("~")
            and candidate.parts[0] != "~"
        ):
            tilde_head = candidate.parts[0]
            target_user = tilde_head[1:]
            if target_user in (".", ".."):
                return None
            current_user = os.environ.get("USERNAME", "").strip()
            is_current_user = (
                bool(current_user) and target_user.casefold() == current_user.casefold()
            )
            expanded_home = Path(tilde_head).expanduser()
            if not is_current_user and not expanded_home.is_dir():
                return None
        return candidate.expanduser()
    except (RuntimeError, OSError, ValueError):
        return None


def _is_foreign_os_path(raw_path: str) -> bool:
    """Return whether `raw_path` uses another OS family's path syntax."""
    if os.name != "nt":
        return "\\" in raw_path or (
            len(raw_path) >= 2 and raw_path[0].isalpha() and raw_path[1] == ":"
        )
    return raw_path.startswith("/") and not raw_path.startswith("//")


def remote_path_has_session_internal_marker(raw_path: str, session_root: Path) -> bool:
    """Return whether `raw_path` targets a ForeRSI-internal runtime subtree matching `rebase_session_internal_path`."""
    cleaned = raw_path.strip()
    if not cleaned or "\n" in cleaned or "\r" in cleaned:
        return False
    normalized = cleaned.replace("\\", "/")
    is_absolute_path = normalized.startswith("/") or (
        len(normalized) >= 2 and normalized[0].isalpha() and normalized[1] == ":"
    )
    if not is_absolute_path:
        return False
    if session_root.parent.name != "subworkflows" and "/subworkflows/" in normalized:
        return bool(normalized.rsplit("/subworkflows/", 1)[1])
    for marker in (
        "/runtime/harnesses/",
        "/runtime/workflow_archive/",
        "/runtime/task/",
        "/runtime/skills/",
        "/runtime/knowledge/",
    ):
        if marker in normalized and normalized.rsplit(marker, 1)[1]:
            return True
    for portable_dir in (
        "portable_active_workflow",
        "portable_workflow",
        "skills",
        "knowledge",
    ):
        exact_marker = f"/runtime/{portable_dir}"
        if normalized.endswith(exact_marker) or f"{exact_marker}/" in normalized:
            return True
    return False


def remote_is_usable_cache_dir(raw_cache: str) -> bool:
    """Return whether `raw_cache` is a native-OS path whose nearest existing ancestor is writable."""
    cleaned = raw_cache.strip()
    if not cleaned or _is_foreign_os_path(cleaned):
        return False
    candidate = _safe_expanduser(cleaned)
    if candidate is None or not candidate.is_absolute():
        return False
    probe = candidate
    while not probe.exists():
        if probe.parent == probe:
            return False
        probe = probe.parent
    return probe.is_dir() and os.access(probe, os.W_OK)


def strip_remote_workflow_spec_class_suffix(workflow_spec: str) -> str:
    """Strip a trailing `:ClassName` suffix while preserving Windows drive-letter colons."""
    cleaned = workflow_spec.strip()
    if not cleaned or ":" not in cleaned:
        return cleaned
    prefix, _, suffix = cleaned.rpartition(":")
    if (
        prefix
        and suffix
        and "/" not in suffix
        and "\\" not in suffix
        and not (
            len(cleaned) >= 2 and cleaned[0].isalpha() and cleaned[1] == ":" and len(prefix) == 1
        )
    ):
        return prefix
    return cleaned


def reconcile_remote_workflow_record(
    raw_record: Mapping[str, object],
    *,
    session_directory: Path | None = None,
) -> tuple[dict[str, object], str, bool]:
    """Reconcile `state` and `standby_live` against actual remote host PIDs and directory ownership."""
    reconciled = dict(raw_record)
    raw_state = str(reconciled.get("state") or "")
    relocated = session_directory is not None and is_remote_relocated_session_directory(
        session_directory, reconciled
    )
    if relocated:
        if session_directory is not None and session_directory.parent.name != "subworkflows":
            reconciled["session_name"] = session_directory.name
        effective_state = "stopped" if raw_state == "running" else raw_state
        standby_live = False
    else:
        host_alive = is_remote_process_alive(
            reconciled.get("pid"), reconciled.get("process_created_at")
        )
        effective_state = (
            "interrupted" if (raw_state == "running" and not host_alive) else raw_state
        )
        standby_live = is_remote_process_alive(
            reconciled.get("standby_pid"), reconciled.get("standby_created_at")
        )
    if raw_state:
        reconciled["state"] = effective_state
    reconciled["remote_standby_live"] = standby_live
    return reconciled, effective_state, standby_live


def is_remote_process_alive(pid_value: object, created_at_value: object = None) -> bool:
    """Return whether `pid_value` is a live non-zombie process on this remote machine."""
    if not isinstance(pid_value, int) or isinstance(pid_value, bool) or pid_value <= 0:
        return False
    expected_created_at: float | None = None
    if (
        isinstance(created_at_value, (int, float))
        and not isinstance(created_at_value, bool)
        and math.isfinite(float(created_at_value))
        and float(created_at_value) > 0.0
    ):
        expected_created_at = float(created_at_value)

    if os.name == "nt":
        if WINDOWS_KERNEL32 is None:
            return False
        handle = WINDOWS_KERNEL32.OpenProcess(0x1000, False, pid_value)
        if not handle:
            return bool(ctypes.get_last_error() == 5)
        try:
            exit_code = ctypes.c_ulong(0)
            if not WINDOWS_KERNEL32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return bool(exit_code.value == 259)
        finally:
            WINDOWS_KERNEL32.CloseHandle(handle)

    try:
        os.kill(pid_value, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OSError:
        return False

    proc_stat_path = Path(f"/proc/{pid_value}/stat")
    if proc_stat_path.is_file():
        with suppress(OSError, ValueError):
            stat_text = proc_stat_path.read_text(encoding="utf-8", errors="replace")
            close_paren = stat_text.rfind(")")
            if close_paren != -1:
                fields = stat_text[close_paren + 2 :].split()
                if fields and fields[0] == "Z":
                    return False
                if expected_created_at is not None and len(fields) > 19:
                    boot_epoch = read_linux_boot_time_seconds()
                    clock_ticks = int(os.sysconf("SC_CLK_TCK"))
                    if boot_epoch is not None and clock_ticks > 0:
                        process_start = boot_epoch + (int(fields[19]) / float(clock_ticks))
                        if abs(process_start - expected_created_at) > 5.0:
                            return False
    return True


def read_linux_boot_time_seconds() -> float | None:
    """Parse `btime` epoch seconds from `/proc/stat` on Linux hosts."""
    proc_global_stat = Path("/proc/stat")
    if not proc_global_stat.is_file():
        return None
    with suppress(OSError, ValueError):
        for raw_line in proc_global_stat.read_text(encoding="utf-8", errors="replace").splitlines():
            if raw_line.startswith("btime "):
                tokens = raw_line.split()
                if len(tokens) >= 2:
                    return float(tokens[1])
    return None


def list_remote_sessions_table(explicit_output_dir: str | None) -> list[list[str]]:
    """Collect `[session_name, workflow_name, workflow_state, remote_status]` rows on this host."""
    bindings = read_remote_session_bindings()
    if explicit_output_dir:
        expanded_output = _safe_expanduser(explicit_output_dir)
        if expanded_output is None:
            raise ValueError(f"Invalid --output-dir path: {explicit_output_dir!r}.")
        search_roots = [expanded_output]
    else:
        search_roots = [Path("./outputs")]
    for bound_directory in bindings.values():
        if bound_directory not in search_roots:
            search_roots.append(bound_directory)

    workflows: dict[str, tuple[str, str, str]] = {}
    for root_directory in search_roots:
        if not root_directory.is_dir():
            continue
        try:
            children = sorted(root_directory.iterdir())
        except OSError:
            continue
        for child_directory in children:
            try:
                if not child_directory.is_dir():
                    continue
            except OSError:
                continue
            record_data = _read_json(child_directory / "runtime" / "workflow.json")
            if not record_data:
                continue
            name = child_directory.name
            if name not in workflows or bindings.get(name) == root_directory:
                _, reconciled_state, standby_live = reconcile_remote_workflow_record(
                    record_data,
                    session_directory=child_directory,
                )
                workflow_state = reconciled_state or "—"
                remote_status = (
                    "standby"
                    if standby_live
                    else ("running" if workflow_state == "running" else "stopped")
                )
                workflows[name] = (
                    str(record_data.get("workflow_name") or "—"),
                    workflow_state,
                    remote_status,
                )

    return [
        [name, *workflows.get(name, ("—", "—", "—"))]
        for name in sorted(set(bindings) | set(workflows))
    ]


def resolve_remote_session_directory(session_name: str, explicit_output_dir: str | None) -> Path:
    """Locate `<output_dir>/<session_name>` from explicit flag, `sessions.sqlite3`, or `./outputs`."""
    bindings = read_remote_session_bindings()
    candidates: list[Path] = []
    expanded_explicit: Path | None = None
    if explicit_output_dir:
        expanded_explicit = _safe_expanduser(explicit_output_dir)
        if expanded_explicit is None:
            raise ValueError(f"Invalid --output-dir path: {explicit_output_dir!r}.")
        candidates.append(expanded_explicit)
    if session_name in bindings:
        candidates.append(bindings[session_name])
    candidates.append(Path("./outputs"))
    for base_directory in candidates:
        candidate_directory = base_directory / session_name
        if (candidate_directory / "runtime" / "workflow.json").is_file():
            return candidate_directory.resolve()
    fallback = (
        expanded_explicit
        if expanded_explicit is not None
        else bindings.get(session_name, Path("./outputs"))
    )
    return (fallback / session_name).resolve()


def remote_user_state_directory() -> Path:
    """Resolve the ForeRSI user state directory across Linux, macOS, and Windows."""
    xdg_state = os.environ.get("XDG_STATE_HOME")
    if xdg_state:
        return Path(xdg_state) / "forersi"
    if os.name == "nt":
        local_appdata = os.environ.get("LOCALAPPDATA")
        if local_appdata:
            return Path(local_appdata) / "forersi"
        user_profile = os.environ.get("USERPROFILE")
        if user_profile:
            return Path(user_profile) / "AppData" / "Local" / "forersi"
        return Path.home() / "AppData" / "Local" / "forersi"
    return Path.home() / ".local" / "state" / "forersi"


def read_only_sqlite_uri(database_path: Path) -> str:
    """Build a cross-platform percent-encoded `file:///...?mode=ro` SQLite URI."""
    return f"{database_path.resolve().as_uri()}?mode=ro"


def read_remote_session_bindings() -> dict[str, Path]:
    """Read `session_name -> output_dir` mappings from the remote `sessions.sqlite3` index."""
    session_index_file = remote_user_state_directory() / "sessions.sqlite3"
    if not session_index_file.is_file():
        return {}
    bindings: dict[str, Path] = {}
    with (
        suppress(OSError, sqlite3.Error, ValueError),
        closing(
            sqlite3.connect(read_only_sqlite_uri(session_index_file), uri=True, timeout=5.0)
        ) as connection,
        closing(connection.execute("SELECT session_name, output_dir FROM sessions")) as cursor,
    ):
        for name, directory in cursor.fetchall():
            bindings[str(name)] = Path(str(directory))
    return bindings


def remote_uv_forersi_bin_dirs() -> list[Path]:
    """Return candidate `uv/tools/forersi/<bin|Scripts>` directories on this remote host."""
    tool_bin_subdir = "Scripts" if os.name == "nt" else "bin"
    directories: list[Path] = []
    if uv_tool_dir := os.environ.get("UV_TOOL_DIR"):
        directories.append(Path(uv_tool_dir) / "forersi" / tool_bin_subdir)
    if os.name == "nt":
        if appdata := os.environ.get("APPDATA"):
            directories.append(Path(appdata) / "uv" / "tools" / "forersi" / "Scripts")
        directories.append(
            Path.home() / "AppData" / "Roaming" / "uv" / "tools" / "forersi" / "Scripts"
        )
    else:
        if xdg_data_home := os.environ.get("XDG_DATA_HOME"):
            directories.append(Path(xdg_data_home) / "uv" / "tools" / "forersi" / "bin")
        directories.append(Path.home() / ".local" / "share" / "uv" / "tools" / "forersi" / "bin")
    return directories


def discover_remote_forersi_executable() -> Path | None:
    """Return the installed `forersi` CLI executable path on the remote host when present."""
    executable_name = "forersi.exe" if os.name == "nt" else "forersi"
    candidates: list[Path] = []
    if which_path := shutil.which("forersi"):
        candidates.append(Path(which_path))
    if uv_tool_bin_dir := os.environ.get("UV_TOOL_BIN_DIR"):
        candidates.append(Path(uv_tool_bin_dir) / executable_name)
    if xdg_bin_home := os.environ.get("XDG_BIN_HOME"):
        candidates.append(Path(xdg_bin_home) / executable_name)
    candidates.append(Path.home() / ".local" / "bin" / executable_name)
    candidates.extend(bin_dir / executable_name for bin_dir in remote_uv_forersi_bin_dirs())
    candidates.append(Path(sys.executable).parent / executable_name)
    candidates.append(Path.home() / ".cargo" / "bin" / executable_name)
    if os.name != "nt":
        candidates.append(Path("/opt/homebrew/bin") / executable_name)
        candidates.append(Path("/usr/local/bin") / executable_name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def discover_remote_forersi_python() -> str:
    """Resolve and cache the Python interpreter backing the remote `forersi` installation."""
    global CACHED_REMOTE_FORERSI_PYTHON
    if CACHED_REMOTE_FORERSI_PYTHON is not None:
        return CACHED_REMOTE_FORERSI_PYTHON

    resolved = discover_remote_forersi_python_uncached()
    CACHED_REMOTE_FORERSI_PYTHON = resolved
    return resolved


def discover_remote_forersi_python_uncached() -> str:
    """Locate the Python interpreter for remote `forersi` across `uv` tool dirs and `$PATH`."""
    cli_path = discover_remote_forersi_executable()
    python_name = "python.exe" if os.name == "nt" else "python"
    if os.name == "nt":
        windows_candidates: list[Path] = []
        if cli_path is not None:
            windows_candidates.append(cli_path.with_name(python_name))
            windows_candidates.append(cli_path.parent.parent / "Scripts" / python_name)
        windows_candidates.extend(bin_dir / python_name for bin_dir in remote_uv_forersi_bin_dirs())
        for candidate in windows_candidates:
            if candidate.is_file():
                return str(candidate)
        return sys.executable

    if cli_path is not None:
        with suppress(OSError):
            with cli_path.open("rb") as handle:
                header_bytes = handle.read(1024)
            interpreter = extract_shebang_python_interpreter(header_bytes)
            if interpreter is not None and Path(interpreter).is_file():
                return interpreter
        for sibling_name in ("python", "python3"):
            sibling_python = cli_path.with_name(sibling_name)
            if sibling_python.is_file():
                return str(sibling_python)
    for bin_dir in remote_uv_forersi_bin_dirs():
        candidate = bin_dir / python_name
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def extract_shebang_python_interpreter(header_bytes: bytes) -> str | None:
    """Extract a Python executable path from a POSIX `#!` line or `#!/bin/sh` `exec` trampoline."""
    if not header_bytes.startswith(b"#!"):
        return None
    lines = header_bytes.decode("utf-8", errors="replace").splitlines()
    if not lines:
        return None
    shebang_line = lines[0][2:].strip()
    try:
        shebang_tokens = shlex.split(shebang_line)
    except ValueError:
        shebang_tokens = shebang_line.split()
    if not shebang_tokens:
        return None

    candidate: str | None = None
    first_name = Path(shebang_tokens[0]).name.lower()
    if first_name == "env":
        for token in shebang_tokens[1:]:
            if not token.startswith("-") and "=" not in token:
                candidate = token
                break
    elif first_name in ("sh", "dash", "bash"):
        for raw_line in lines[1:6]:
            stripped = raw_line.strip()
            if "exec" not in stripped:
                continue
            try:
                exec_tokens = shlex.split(stripped)
            except ValueError:
                continue
            if len(exec_tokens) >= 2 and exec_tokens[0] == "exec":
                candidate = exec_tokens[1]
                break
    else:
        candidate = shebang_tokens[0]

    if candidate and "python" in Path(candidate).name.lower():
        return candidate
    return None


def build_remote_forersi_cli_command(
    *subcommand_tokens: str,
    session_name: str,
    session_directory: Path,
    record: Mapping[str, object] | None = None,
) -> list[str]:
    """Construct a remote `forersi <subcommand> --session ... --output-dir ...` argv vector."""
    cli_path = discover_remote_forersi_executable()
    launcher = (
        [str(cli_path)]
        if cli_path is not None
        else [
            resolve_workflow_record_python(record or {}, session_directory=session_directory),
            "-m",
            "forersi",
        ]
    )
    return [
        *launcher,
        *subcommand_tokens,
        "--session",
        session_name,
        "--output-dir",
        str(session_directory.parent),
    ]


def snapshot_sqlite_database_bytes(database_path: Path) -> bytes:
    """Copy a live WAL-mode SQLite database into a consistent single-file byte snapshot."""
    with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as temp_handle:
        temp_database_path = Path(temp_handle.name)
    try:
        with (
            closing(
                sqlite3.connect(read_only_sqlite_uri(database_path), uri=True, timeout=10.0)
            ) as source_connection,
            closing(sqlite3.connect(temp_database_path)) as destination_connection,
        ):
            source_connection.backup(destination_connection)
        return temp_database_path.read_bytes()
    finally:
        with suppress(OSError):
            temp_database_path.unlink(missing_ok=True)


def _read_json(json_path: Path) -> dict[str, object]:
    """Read `json_path` as a JSON object dictionary, returning `{}` on missing or malformed data."""
    try:
        parsed = json.loads(json_path.read_text(encoding="utf-8"))
    except (
        FileNotFoundError,
        IsADirectoryError,
        NotADirectoryError,
        UnicodeError,
        json.JSONDecodeError,
    ):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def write_atomic_remote_bytes(destination: Path, data: bytes) -> None:
    """Write `data` to `destination` via a private sibling staging file and atomic `os.replace`."""
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    staging_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(destination.parent),
            delete=False,
        ) as temporary:
            staging_path = Path(temporary.name)
            temporary.write(data)
        for retry_delay in (*WINDOWS_REPLACE_RETRY_DELAYS_SECONDS, None):
            try:
                os.replace(staging_path, destination)
                break
            except OSError as error:
                if (
                    os.name != "nt"
                    or getattr(error, "winerror", None) not in WINDOWS_TRANSIENT_REPLACE_WINERRORS
                    or retry_delay is None
                ):
                    raise
                try:
                    is_type_mismatch = stat.S_ISDIR(staging_path.stat().st_mode) != stat.S_ISDIR(
                        destination.stat().st_mode
                    )
                except OSError:
                    is_type_mismatch = False
                if is_type_mismatch:
                    raise
                time.sleep(retry_delay)
    finally:
        if staging_path is not None:
            with suppress(OSError):
                staging_path.unlink(missing_ok=True)


def emit_protocol_frame(payload: Mapping[str, object]) -> None:
    """Write one UTF-8 `FORERSI_SYNC:` JSON frame line to stdout regardless of remote locale."""
    encoded_line = (
        REMOTE_PROTOCOL_PREFIX + json.dumps(dict(payload), separators=(",", ":")) + "\n"
    ).encode("utf-8")
    sys.stdout.buffer.write(encoded_line)
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    run_remote_stdio_responder()
