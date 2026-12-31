# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Local SSH delta mirror, stdio framing transport, lazy LRU member panes, and bounded mirror cache."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import tempfile
import time
import zlib
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Mapping
from contextlib import closing, suppress
from pathlib import Path

from loguru import logger

from forersi.agent_runtimes.account_profiles import REMOTE_ACCOUNT_CONTROL_FILENAME
from forersi.agent_runtimes.base_runtime import (
    AGENT_STATE_METADATA_KEY,
    member_pane_key,
    parse_member_pane_key,
)
from forersi.agent_runtimes.usage.saved_transcript import (
    discover_saved_members,
    member_transcript_signature,
    sync_dormant_member_pane,
    workgroup_order,
)
from forersi.config import WorkflowConfig, read_ui_language, ui_language_path, user_state_dir
from forersi.sessions.host import MAX_HYDRATED_MEMBER_PANES
from forersi.sessions.location import discover_managed_inner_session_dirs, session_logical_name
from forersi.sessions.manager import (
    SessionLockedError,
    read_session_bindings,
    session_startup,
    unbind_session_storage,
)
from forersi.sessions.portability import rebase_relocated_session_directory
from forersi.sessions.remote_responder import (
    HEARTBEAT_INTERVAL_SECONDS,
    INNER_MIRROR_PREFIX,
    REMOTE_OPERATOR_PAUSE_RELATIVE_PATH,
    REMOTE_PROTOCOL_PREFIX,
    extract_operator_intent_update,
)
from forersi.utils.paths import (
    exclusive_file_lock,
    read_json_object,
    remove_directory_tree,
    replace_path,
    write_private_bytes,
)
from forersi.utils.process import read_stream_line
from forersi.utils.terminal import (
    PANE_FOCUS_EVENTS,
    PANE_FOCUS_SUBSCRIPTIONS,
    can_subscribe_terminal_events,
    ensure_terminal_pane,
    query_outer_pane_views,
    remove_terminal_pane,
    subscribe_terminal_events,
)
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.exploration_pool.task_state import TASK_DIR_NAME, TASK_STOP_FILENAME
from forersi.workflow_runtimes.handoffs.quota_recovery import quota_auto_resume_preference
from forersi.workflow_runtimes.handoffs.roster import resolve_external_session_member_roster
from forersi.workflow_runtimes.monitoring.budget_pacing import operator_pause_state_path
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "REMOTE_KEEPALIVE_READ_TIMEOUT_SECONDS",
    "RemoteSessionMirror",
    "local_mirror_identity",
    "prune_stale_remote_mirrors",
    "read_next_protocol_frame",
    "remote_python_shell_command",
    "run_oneshot_remote_query",
]

_HOST_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_TERMINAL_SESSION_NAME_BYTES = 64
_REMOTE_RESPONDER_FILE = Path(__file__).with_name("remote_responder.py")
_HOST_RESOURCES_FILE = Path(__file__).resolve().parents[1] / "utils" / "host_resources.py"
MAX_CACHED_REMOTE_MIRRORS = 16
REMOTE_MIRROR_MAX_AGE_SECONDS = 7 * 86_400
MAX_PROTOCOL_FRAME_BYTES = 134_217_728
REMOTE_HANDSHAKE_TIMEOUT_SECONDS = 60.0
REMOTE_CONTROL_HANDSHAKE_TIMEOUT_SECONDS = 135.0
# Responder emits keepalives every 15s; 45s read timeout detects silently dropped TCP pipes (#64).
REMOTE_KEEPALIVE_READ_TIMEOUT_SECONDS = HEARTBEAT_INTERVAL_SECONDS * 3.0
REMOTE_STDIN_DRAIN_TIMEOUT_SECONDS = 15.0
REMOTE_QUIT_DRAIN_TIMEOUT_SECONDS = 1.0
_MAX_STDERR_TAIL_BYTES = 16_384
_REMOTE_PYTHON_TOO_OLD_EXIT_CODE = 97
_REMOTE_PYTHON_MISSING_MARKERS: tuple[str, ...] = (
    "command not found",
    "is not recognized",
    "commandnotfoundexception",
    "python was not found",
    ": not found",
    "syntaxerror",
)
# Preserve local viewer markers, live flock locks, AND pending user controls across reconnects (#64).
LOCAL_VIEWER_TRANSIENT_RUNTIME_FILES: frozenset[str] = frozenset(
    {
        REMOTE_ACCOUNT_CONTROL_FILENAME,
        f".{REMOTE_ACCOUNT_CONTROL_FILENAME}.lock",
        ".client-cell-size",
        ".client-kitty",
        ".client-light",
        ".client-ssh",
        ".client-ssh-error",
        ".charts-overlay.json",
        ".host-location.json",
        ".resume-request",
        ".stop-request",
        ".view-request",
        f"{WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME}/{BaseWorkflow.COORDINATOR_ROTATE_REQUEST_NAME}",
    }
)


class _RemoteStreamClosedError(RuntimeError):
    """Raised when the remote SSH responder stream closes before emitting a complete frame."""

    def __init__(self, message: str, *, returncode: int | None, stderr: str) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr


class _StderrTailDrain:
    """Continuously drain a subprocess `stderr` pipe into a bounded tail buffer to prevent pipe deadlock."""

    def __init__(
        self,
        stream: asyncio.StreamReader | None,
        *,
        max_bytes: int = _MAX_STDERR_TAIL_BYTES,
    ) -> None:
        self._max_bytes = max_bytes
        self._tail = bytearray()
        self._task: asyncio.Task[None] | None = (
            asyncio.create_task(self._drain(stream)) if stream is not None else None
        )

    async def _drain(self, stream: asyncio.StreamReader) -> None:
        try:
            while chunk := await stream.read(4096):
                if len(chunk) >= self._max_bytes:
                    self._tail = bytearray(chunk[-self._max_bytes :])
                else:
                    self._tail.extend(chunk)
                    overflow = len(self._tail) - self._max_bytes
                    if overflow > 0:
                        del self._tail[:overflow]
        except (OSError, RuntimeError):
            pass

    async def collect(self, *, timeout_seconds: float = 1.0) -> str:
        """Wait briefly for the drain task to observe EOF, then return the decoded tail."""
        if self._task is not None and not self._task.done():
            with suppress(TimeoutError, OSError, RuntimeError):
                await asyncio.wait_for(asyncio.shield(self._task), timeout=timeout_seconds)
        return bytes(self._tail).decode("utf-8", errors="replace").strip()

    async def close(self) -> None:
        """Cancel and await the background `stderr` drain task cleanly."""
        task, self._task = self._task, None
        if task is None:
            return
        if not task.done():
            task.cancel()
        current = asyncio.current_task()
        try:
            await task
        except asyncio.CancelledError:
            if current is not None and current.cancelling() > 0:
                raise
        except (OSError, RuntimeError):
            pass


class RemoteSessionMirror:
    """Manage one persistent SSH stdio delta stream into a local mirror session directory.

    Lifecycle flow:
        start(resume_remote)
            --> spawn `ssh -T <target> python3 -u -c <bootstrap>` piping bundled responder
            --> await initial `delta` batch (`batch_complete=True`) --> materialize mirror & SQLite
        run_sync_loop()
            +-- read incoming `delta` / `keepalive` with 45s timeout (#64)
            +-- forward local task revisions, `stop.json` clears, preferences, and stop/resume requests
            +-- on drop: surface `.client-ssh-error`, reconnect preserving `.resume-request` (#64)
        synchronize_member_panes()
            +-- 100% lazy retired panes: hydrate strictly on focus with bounded LRU eviction (#109)
    """

    def __init__(
        self,
        ssh_target: str,
        remote_session_name: str,
        *,
        remote_output_dir: str | None,
    ) -> None:
        self.ssh_target = ssh_target
        self.remote_session_name = remote_session_name
        self.remote_output_dir = remote_output_dir
        self.local_session_name, self.mirror_output_dir = local_mirror_identity(
            ssh_target, remote_session_name
        )
        self.mirror_directory = (self.mirror_output_dir / self.local_session_name).resolve()
        self.process: asyncio.subprocess.Process | None = None
        self._stderr_drain: _StderrTailDrain | None = None
        self.synced_task_files: dict[str, tuple[str, int] | None] = {}
        self.synced_preferences: dict[str, tuple[bool | None, str | None, str | None]] = {}
        self.synced_operator_pause: dict[str, bytes | None] = {}
        self.synced_operator_intent: dict[str, bytes | None] = {}
        self.mounted_workspace_id: str | None = None
        self.entry_archive_path: Path | None = None
        self.member_pane_signatures: dict[tuple[str, str], tuple[object, ...]] = {}
        self._hydrated_pane_lru: OrderedDict[tuple[str, str], None] = OrderedDict()
        self.pending_initial_paths: set[str] | None = None
        self.pending_batch_updates: dict[str, str] = {}
        self.pending_batch_appends: list[tuple[str, str]] = []
        self.pending_batch_removed: set[str] = set()
        self.batch_in_progress = False
        self._mirrored_append_offsets: dict[str, int] = {}
        self._resync_required = False
        self._has_synced_once = False
        self._pending_reconnect_commands: list[dict[str, object]] = []
        self.pane_sync_task: asyncio.Task[None] | None = None
        self.pane_focus_task: asyncio.Task[None] | None = None
        self.pane_sync_pending = False
        self._closing = False
        self._ssh_error_marker = (
            self.mirror_directory / WorkflowConfig.RUNTIME_DIR_NAME / ".client-ssh-error"
        )

    async def start(self, *, resume_remote: bool = False) -> bool:
        """Connect over SSH, apply the initial session snapshot locally, and return whether live."""
        self._closing = False
        self.mirror_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        payload = {
            "mode": "resume_and_stream" if resume_remote else "stream",
            "session": self.remote_session_name,
            "output_dir": self.remote_output_dir,
        }
        handshake_timeout = _handshake_timeout_for_mode(payload["mode"])
        last_error: Exception | None = None
        first_frame: dict[str, object] | None = None
        candidates = _remote_python_candidates()
        for candidate_index, py_exe in enumerate(candidates):
            cmd = [
                *_build_ssh_invocation(self.ssh_target),
                remote_python_shell_command(payload, python_executable=py_exe),
            ]
            self.process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            self._stderr_drain = _StderrTailDrain(self.process.stderr)
            try:
                assert self.process.stdin is not None
                await _write_stdin_with_timeout(
                    self.process.stdin,
                    _encode_remote_responder_stdin_line(),
                    timeout_seconds=REMOTE_HANDSHAKE_TIMEOUT_SECONDS,
                    context=f"sending SSH handshake to {self.ssh_target}",
                    ignore_broken_pipe=True,
                )
                first_frame = await read_next_protocol_frame(
                    self.process,
                    ssh_target=self.ssh_target,
                    timeout_seconds=handshake_timeout,
                    stderr_drain=self._stderr_drain,
                )
                break
            except _RemoteStreamClosedError as error:
                last_error = error
                await self._reset_failed_handshake()
                if candidate_index + 1 >= len(candidates) or not _should_fallback_remote_python(
                    error
                ):
                    raise
            except BaseException:
                await self._reset_failed_handshake()
                raise
        if first_frame is None:
            raise last_error or RuntimeError(f"SSH connection to {self.ssh_target} failed.")
        try:
            current_frame = first_frame
            while True:
                if current_frame.get("type") == "error":
                    raise RuntimeError(
                        str(current_frame.get("message") or "Remote SSH sync failed.")
                    )
                if current_frame.get("type") != "delta":
                    raise RuntimeError(f"Unexpected remote sync handshake from {self.ssh_target}.")
                await asyncio.to_thread(self.apply_delta_frame, current_frame, initial=True)
                if self._resync_required:
                    self._resync_required = False
                    raise OSError(
                        f"Mirror append verification failed during initial sync from {self.ssh_target}."
                    )
                if bool(current_frame.get("batch_complete", True)):
                    break
                assert self.process is not None
                current_frame = await read_next_protocol_frame(
                    self.process,
                    ssh_target=self.ssh_target,
                    timeout_seconds=REMOTE_HANDSHAKE_TIMEOUT_SECONDS,
                    stderr_drain=self._stderr_drain,
                )
        except BaseException:
            await self._reset_failed_handshake()
            raise
        self._has_synced_once = True
        self._ssh_error_marker.unlink(missing_ok=True)
        return self.remote_session_is_live()

    def remote_session_is_live(self) -> bool:
        """Return whether the mirrored workflow record currently reports `RUNNING`."""
        record = WorkflowRunner.read_workflow_session(self.mirror_directory)
        return record is not None and str(record.get("state")) == WorkflowState.RUNNING.value

    def resolve_mirror_entry(self, relative_string: str) -> tuple[Path, str, str, str, Path] | None:
        """Map `relative_string` (or `@inner/<name>/<rel>`) to `(root_dir, local, remote, rel, target)`."""
        if relative_string.startswith(INNER_MIRROR_PREFIX):
            parts = relative_string[len(INNER_MIRROR_PREFIX) :].split("/", 1)
            if len(parts) != 2 or not parts[0] or parts[0] in (".", ".."):
                return None
            inner_remote, inner_rel = parts
            inner_local, _ = local_mirror_identity(self.ssh_target, inner_remote)
            inner_root = (self.mirror_output_dir / inner_local).resolve()
            if not inner_root.is_relative_to(self.mirror_output_dir.resolve()):
                return None
            target = _resolve_safe_mirror_path(inner_root, inner_rel)
            return (
                (inner_root, inner_local, inner_remote, inner_rel, target)
                if target is not None
                else None
            )
        target = _resolve_safe_mirror_path(self.mirror_directory, relative_string)
        return (
            (
                self.mirror_directory,
                self.local_session_name,
                self.remote_session_name,
                relative_string,
                target,
            )
            if target is not None
            else None
        )

    def apply_delta_frame(self, frame: Mapping[str, object], *, initial: bool = False) -> set[str]:
        """Stage `delta` frames in memory and materialize + rebase atomically on `batch_complete=True`."""
        batch_complete = bool(frame.get("batch_complete", True))
        if initial and self.pending_initial_paths is None:
            self.pending_initial_paths = set()
            self.pending_batch_updates.clear()
            self.pending_batch_appends.clear()
            self.pending_batch_removed.clear()

        if isinstance(raw_removed := frame.get("removed"), list):
            for entry in raw_removed:
                rel = str(entry)
                self.pending_batch_removed.add(rel)
                self.pending_batch_updates.pop(rel, None)
                if self.pending_batch_appends:
                    self.pending_batch_appends = [
                        p for p in self.pending_batch_appends if p[0] != rel
                    ]

        if isinstance(raw_updates := frame.get("updates"), Mapping):
            for rel_key, blob in raw_updates.items():
                rel = str(rel_key)
                if self.pending_initial_paths is not None:
                    self.pending_initial_paths.add(rel)
                if isinstance(blob, str):
                    self.pending_batch_updates[rel] = blob
                    self.pending_batch_removed.discard(rel)
                    if self.pending_batch_appends:
                        self.pending_batch_appends = [
                            p for p in self.pending_batch_appends if p[0] != rel
                        ]

        if isinstance(raw_appends := frame.get("appends"), list):
            for pair in raw_appends:
                if (
                    isinstance(pair, list | tuple)
                    and len(pair) == 2
                    and isinstance(pair[0], str)
                    and isinstance(pair[1], str)
                ):
                    if self.pending_initial_paths is not None:
                        self.pending_initial_paths.add(pair[0])
                    self.pending_batch_removed.discard(pair[0])
                    self.pending_batch_appends.append((pair[0], pair[1]))

        if not batch_complete:
            self.batch_in_progress = True
            return set()

        self.batch_in_progress = False
        staged_removed = set(self.pending_batch_removed)
        staged_updates = dict(self.pending_batch_updates)
        staged_appends = list(self.pending_batch_appends)
        self.pending_batch_removed.clear()
        self.pending_batch_updates.clear()
        self.pending_batch_appends.clear()
        completed_initial = self.pending_initial_paths is not None
        initial_paths = self.pending_initial_paths
        self.pending_initial_paths = None

        if completed_initial:
            if self._has_synced_once:
                self._capture_unsent_reconnect_commands()
            self._mirrored_append_offsets.clear()
            self._resync_required = False
            self.synced_task_files.clear()
            self.synced_preferences.clear()
            self.synced_operator_pause.clear()
            self.synced_operator_intent.clear()

        changed_paths: set[str] = set()
        touched_roots: set[Path] = {self.mirror_directory} if completed_initial else set()
        for rel in staged_removed:
            self.synced_task_files.pop(rel, None)
            self._mirrored_append_offsets.pop(rel, None)
            if (resolved := self.resolve_mirror_entry(rel)) is None:
                continue
            root_dir, _, _, local_rel, target = resolved
            if (op_root := _operator_pause_target_root(root_dir, local_rel)) is not None:
                with suppress(OSError):
                    operator_pause_state_path(op_root).unlink(missing_ok=True)
                changed_paths.add(rel)
            elif target.is_file():
                with suppress(OSError):
                    target.unlink(missing_ok=True)
                changed_paths.add(rel)

        for rel, blob in staged_updates.items():
            if (resolved := self.resolve_mirror_entry(rel)) is None:
                continue
            root_dir, local_name, remote_name, local_rel, target = resolved
            root_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            touched_roots.add(root_dir)
            raw_bytes = zlib.decompress(base64.b64decode(blob))
            if (op_root := _operator_pause_target_root(root_dir, local_rel)) is not None:
                write_private_bytes(operator_pause_state_path(op_root), raw_bytes)
            elif target.name == "lineage.sqlite3":
                _apply_sqlite_snapshot(target, raw_bytes)
            elif _is_mirrored_workflow_record_path(local_rel):
                write_private_bytes(
                    target,
                    _rewrite_mirrored_workflow_record(
                        raw_bytes,
                        local_session_name=local_name,
                        ssh_target=self.ssh_target,
                        remote_session_name=remote_name,
                        is_root=(local_rel == "runtime/workflow.json"),
                    ),
                )
            else:
                if (task_fname := _mirrored_task_filename(local_rel)) is not None:
                    self.synced_task_files[rel] = (
                        _parse_task_stop_summary(raw_bytes)
                        if task_fname == TASK_STOP_FILENAME
                        else None
                    )
                write_private_bytes(target, raw_bytes)
                self._mirrored_append_offsets[rel] = len(raw_bytes)
            changed_paths.add(rel)

        for rel, blob in staged_appends:
            if (resolved := self.resolve_mirror_entry(rel)) is None:
                continue
            root_dir, _, _, _, target = resolved
            raw_bytes = zlib.decompress(base64.b64decode(blob))
            expected_offset = self._mirrored_append_offsets.get(rel)
            try:
                target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                actual_size = target.stat().st_size if target.is_file() else -1
                if expected_offset is None or actual_size != expected_offset:
                    logger.warning(
                        "Mirror append offset mismatch for {} (local={}, expected={}); scheduling full resync.",
                        rel,
                        actual_size,
                        expected_offset,
                    )
                    self._resync_required = True
                    continue
                with target.open("r+b") as handle:
                    handle.seek(0, os.SEEK_END)
                    if handle.tell() != expected_offset:
                        logger.warning(
                            "Mirror append seek mismatch for {} (tell={}, expected={}); scheduling full resync.",
                            rel,
                            handle.tell(),
                            expected_offset,
                        )
                        self._resync_required = True
                        continue
                    written = handle.write(raw_bytes)
                    if written != len(raw_bytes):
                        handle.truncate(expected_offset)
                        logger.warning(
                            "Short mirror append write for {} ({}/{}); scheduling full resync.",
                            rel,
                            written,
                            len(raw_bytes),
                        )
                        self._resync_required = True
                        continue
                self._mirrored_append_offsets[rel] = expected_offset + len(raw_bytes)
            except OSError as error:
                logger.warning(
                    "Mirror append write failed for {} ({}); scheduling full resync.",
                    rel,
                    error,
                )
                if expected_offset is not None:
                    with suppress(OSError):
                        if target.is_file() and target.stat().st_size > expected_offset:
                            with target.open("r+b") as rollback:
                                rollback.truncate(expected_offset)
                self._resync_required = True
                continue
            touched_roots.add(root_dir)
            changed_paths.add(rel)

        if completed_initial and initial_paths is not None:
            outer_init: set[str] = set()
            inner_init: dict[str, set[str]] = defaultdict(set)
            for pstr in initial_paths:
                if pstr.startswith(INNER_MIRROR_PREFIX):
                    iname, sep, irel = pstr[len(INNER_MIRROR_PREFIX) :].partition("/")
                    if sep and iname and irel:
                        inner_init[iname].add(irel)
                else:
                    outer_init.add(pstr)
            _purge_unlisted_mirror_files(self.mirror_directory, outer_init)
            known_inners = {
                session_logical_name(d): d
                for d in discover_managed_inner_session_dirs(self.mirror_directory)
            }
            for iname in set(inner_init) | set(known_inners):
                res_in = self.resolve_mirror_entry(
                    f"{INNER_MIRROR_PREFIX}{iname}/runtime/workflow.json"
                )
                in_root = known_inners.get(iname) or (res_in[0] if res_in is not None else None)
                if in_root is not None and in_root.is_dir():
                    _purge_unlisted_mirror_files(in_root, inner_init.get(iname, set()))

        if completed_initial or any(
            p.endswith(
                ("workflow.json", "active_workflow.json", "subworkflows.json", "lineage.sqlite3")
            )
            for p in changed_paths
        ):
            for root_dir in sorted(touched_roots):
                if root_dir.is_dir():
                    rebase_relocated_session_directory(
                        root_dir, output_dir=self.mirror_output_dir, force=True
                    )

        for scope, target_root in _iter_mirror_workflow_roots(self.mirror_directory):
            prefix = _workflow_scope_prefix(scope)
            if (
                completed_initial
                or f"{prefix}runtime/workflow.json" in changed_paths
                or any(p.startswith(f"{prefix}runtime/task/revision_") for p in changed_paths)
            ):
                self.synced_preferences[scope] = _read_local_workflow_preferences(target_root)
            op_rel = f"{prefix}{REMOTE_OPERATOR_PAUSE_RELATIVE_PATH}"
            if completed_initial and initial_paths is not None and op_rel not in initial_paths:
                with suppress(OSError):
                    operator_pause_state_path(target_root).unlink(missing_ok=True)
            if (
                completed_initial
                or op_rel in changed_paths
                or scope not in self.synced_operator_pause
            ):
                self.synced_operator_pause[scope] = _read_local_operator_pause_bytes(target_root)
            intent_rel = f"{prefix}operator_intent.md"
            if completed_initial and initial_paths is not None and intent_rel not in initial_paths:
                # Remote does not yet have `operator_intent.md`; keep any locally staged file
                # and mark synced baseline as `None` so `forward_local_controls` pushes it next.
                self.synced_operator_intent[scope] = None
            elif (
                completed_initial
                or intent_rel in changed_paths
                or scope not in self.synced_operator_intent
            ):
                self.synced_operator_intent[scope] = _read_local_operator_intent_bytes(target_root)
        return changed_paths

    async def send_command(self, payload: Mapping[str, object]) -> None:
        """Send one JSON control command over the active SSH stdin pipe with a bounded drain timeout."""
        if (
            self.process is None
            or self.process.stdin is None
            or self.process.returncode is not None
        ):
            raise BrokenPipeError(f"SSH control pipe to {self.ssh_target} is closed.")
        encoded = (json.dumps(dict(payload), separators=(",", ":")) + "\n").encode("utf-8")
        await _write_stdin_with_timeout(
            self.process.stdin,
            encoded,
            timeout_seconds=REMOTE_STDIN_DRAIN_TIMEOUT_SECONDS,
            context=f"sending control command to {self.ssh_target}",
            ignore_broken_pipe=False,
        )

    def _collect_state_diff_control_commands(
        self,
        workflow_roots: list[tuple[str, Path]],
    ) -> list[tuple[dict[str, object], Callable[[], None]]]:
        commands: list[tuple[dict[str, object], Callable[[], None]]] = []
        for scope, target_root in workflow_roots:
            prefix = _workflow_scope_prefix(scope)
            task_dir = target_root / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
            if task_dir.is_dir():
                for cand in sorted(task_dir.glob("revision_*.json")):
                    rel_key = f"{prefix}{cand.relative_to(target_root).as_posix()}"
                    if rel_key in self.synced_task_files:
                        continue
                    with suppress(OSError):
                        content_b64 = base64.b64encode(cand.read_bytes()).decode("ascii")

                        def _commit_rev(key: str = rel_key) -> None:
                            self.synced_task_files[key] = None

                        commands.append(
                            (
                                {
                                    "cmd": "push_task_revision",
                                    "subworkflow": scope,
                                    "filename": cand.name,
                                    "content_b64": content_b64,
                                },
                                _commit_rev,
                            )
                        )
            stop_key = (
                f"{prefix}{WorkflowConfig.RUNTIME_DIR_NAME}/{TASK_DIR_NAME}/{TASK_STOP_FILENAME}"
            )
            if stop_key in self.synced_task_files and not (task_dir / TASK_STOP_FILENAME).is_file():
                stop_summary = self.synced_task_files[stop_key]
                clear_cmd: dict[str, object] = {"cmd": "clear_task_stop", "subworkflow": scope}
                if stop_summary is not None:
                    clear_cmd["cause"], clear_cmd["revision_number"] = stop_summary

                def _commit_clear_stop(key: str = stop_key) -> None:
                    self.synced_task_files.pop(key, None)

                commands.append((clear_cmd, _commit_clear_stop))

            cur_prefs = _read_local_workflow_preferences(target_root)
            prev_prefs = self.synced_preferences.get(scope)
            if prev_prefs is not None and cur_prefs != prev_prefs:
                auto_res, harness, model = cur_prefs
                pref_cmd: dict[str, object] = {
                    "cmd": "update_workflow_preferences",
                    "subworkflow": scope,
                    "harness": harness,
                    "entry_model": model,
                }
                if auto_res is not None:
                    pref_cmd["auto_resume_on_quota_reset"] = auto_res

                def _commit_prefs(
                    target_scope: str = scope,
                    prefs: tuple[bool | None, str | None, str | None] = cur_prefs,
                ) -> None:
                    self.synced_preferences[target_scope] = prefs

                commands.append((pref_cmd, _commit_prefs))

            if scope in self.synced_operator_pause:
                cur_op = _read_local_operator_pause_bytes(target_root)
                if cur_op != self.synced_operator_pause[scope]:

                    def _commit_op_pause(
                        target_scope: str = scope,
                        raw_op: bytes | None = cur_op,
                    ) -> None:
                        self.synced_operator_pause[target_scope] = raw_op

                    commands.append(
                        (
                            {
                                "cmd": "set_operator_pause",
                                "subworkflow": scope,
                                "content_b64": (
                                    base64.b64encode(cur_op).decode("ascii")
                                    if cur_op is not None
                                    else None
                                ),
                            },
                            _commit_op_pause,
                        )
                    )

            if scope in self.synced_operator_intent:
                cur_intent = _read_local_operator_intent_bytes(target_root)
                prev_intent = self.synced_operator_intent[scope]
                if cur_intent is not None and cur_intent != prev_intent:
                    intent_source, intent_summary = extract_operator_intent_update(
                        prev_intent,
                        cur_intent,
                    )

                    def _commit_op_intent(
                        target_scope: str = scope,
                        raw_intent: bytes = cur_intent,
                    ) -> None:
                        self.synced_operator_intent[target_scope] = raw_intent

                    intent_cmd: dict[str, object] = {
                        "cmd": "set_operator_intent",
                        "subworkflow": scope,
                        "content_b64": base64.b64encode(cur_intent).decode("ascii"),
                    }
                    if intent_summary:
                        intent_cmd["source"] = intent_source
                        intent_cmd["summary"] = intent_summary
                    commands.append((intent_cmd, _commit_op_intent))
        return commands

    def _capture_unsent_reconnect_commands(self) -> None:
        """Preserve unsent local diff-based control edits before a reconnect snapshot resets baselines."""
        workflow_roots = _iter_mirror_workflow_roots(self.mirror_directory)
        for command, _ in self._collect_state_diff_control_commands(workflow_roots):
            if command not in self._pending_reconnect_commands:
                self._pending_reconnect_commands.append(command)

    def _collect_local_control_commands(
        self,
    ) -> list[tuple[dict[str, object], Callable[[], None]]]:
        workflow_roots = _iter_mirror_workflow_roots(self.mirror_directory)
        commands = self._collect_state_diff_control_commands(workflow_roots)

        for scope, target_root in workflow_roots:
            stop_file = WorkflowRunner.stop_request_path(target_root)
            if stop_file.is_file():
                try:
                    raw_stop = stop_file.read_bytes()
                except OSError:
                    raw_stop = None
                if raw_stop is not None:
                    mode = raw_stop.decode("utf-8", errors="replace").strip().lower()
                    commands.append(
                        (
                            {
                                "cmd": "stop_request",
                                "subworkflow": scope,
                                "mode": "finish" if mode == "finish" else "pause",
                            },
                            lambda sf=stop_file, expected=raw_stop: _unlink_if_unchanged(
                                sf, expected
                            ),
                        )
                    )
            resume_file = WorkflowRunner.resume_request_path(target_root)
            if resume_file.is_file():
                try:
                    raw_resume = resume_file.read_bytes()
                except OSError:
                    raw_resume = None
                if raw_resume is not None:
                    commands.append(
                        (
                            {"cmd": "resume_request", "subworkflow": scope},
                            lambda rf=resume_file, expected=raw_resume: _unlink_if_unchanged(
                                rf, expected
                            ),
                        )
                    )
            rotate_file = BaseWorkflow.coordinator_rotate_request_path(target_root)
            if rotate_file.is_file():
                try:
                    raw_rotate = rotate_file.read_bytes()
                except OSError:
                    raw_rotate = None
                if raw_rotate is not None:
                    agent_name = (
                        raw_rotate.decode("utf-8", errors="replace").strip() or "coordinator"
                    )
                    commands.append(
                        (
                            {
                                "cmd": "rotate_coordinator",
                                "subworkflow": scope,
                                "agent": agent_name,
                            },
                            lambda rot=rotate_file, expected=raw_rotate: _unlink_if_unchanged(
                                rot, expected
                            ),
                        )
                    )
            acct_outbox = (
                target_root / WorkflowConfig.RUNTIME_DIR_NAME / REMOTE_ACCOUNT_CONTROL_FILENAME
            )
            if acct_outbox.is_file():
                lock_file = acct_outbox.parent / f".{acct_outbox.name}.lock"
                lines: list[str] = []
                with suppress(OSError, TimeoutError), exclusive_file_lock(lock_file):
                    if acct_outbox.is_file():
                        lines = acct_outbox.read_text(
                            encoding="utf-8", errors="replace"
                        ).splitlines()
                for raw_line in lines:
                    if cleaned := raw_line.strip():
                        commands.append(
                            (
                                {
                                    "cmd": "account_control",
                                    "subworkflow": scope,
                                    "payload_b64": base64.b64encode(cleaned.encode("utf-8")).decode(
                                        "ascii"
                                    ),
                                },
                                lambda outbox=acct_outbox, lock=lock_file, expected=cleaned: (
                                    _consume_account_control_line(outbox, lock, expected)
                                ),
                            )
                        )
        return commands

    async def forward_local_controls(self) -> None:
        """Forward local task revisions, `stop.json` clears, and preferences ahead of stop/resume."""
        if (
            self.batch_in_progress
            or self.process is None
            or self.process.stdin is None
            or self.process.returncode is not None
        ):
            return
        while self._pending_reconnect_commands:
            queued_command = self._pending_reconnect_commands[0]
            await self.send_command(queued_command)
            self._pending_reconnect_commands.pop(0)
        pending = await asyncio.to_thread(self._collect_local_control_commands)
        for command, commit in pending:
            await self.send_command(command)
            await asyncio.to_thread(commit)

    async def refresh_member_panes(self, changed_paths: set[str]) -> None:
        """Schedule non-blocking sidebar pane hydration when transcripts or states change."""
        if self.mounted_workspace_id is None:
            return
        if (
            "runtime/workflow.json" in changed_paths
            or "runtime/agent_states.json" in changed_paths
            or any(
                p.startswith(("runtime/harnesses/", "runtime/turn_senders/")) for p in changed_paths
            )
        ):
            self.schedule_member_pane_sync()

    def schedule_member_pane_sync(self) -> None:
        """Coalesce background member pane hydration so large rosters never block TUI startup."""
        if self.mounted_workspace_id is None:
            return
        self.pane_sync_pending = True
        if self.pane_sync_task is None or self.pane_sync_task.done():
            self.pane_sync_task = asyncio.create_task(self._drain_member_pane_sync())
        if self.pane_focus_task is None or self.pane_focus_task.done():
            self.pane_focus_task = asyncio.create_task(self._watch_member_pane_focus())

    async def _watch_member_pane_focus(self) -> None:
        prior_viewed: frozenset[str] | None = None
        while self.mounted_workspace_id is not None and self.process is not None:
            try:
                if can_subscribe_terminal_events(self.local_session_name):
                    async for env in subscribe_terminal_events(
                        self.local_session_name, PANE_FOCUS_SUBSCRIPTIONS
                    ):
                        if self.mounted_workspace_id is None or self.process is None:
                            return
                        if env.get("event") in PANE_FOCUS_EVENTS:
                            self.schedule_member_pane_sync()
                else:
                    await asyncio.sleep(0.6)
                    viewed_now, _ = await query_outer_pane_views(self.local_session_name)
                    if viewed_now != prior_viewed:
                        prior_viewed = viewed_now
                        self.schedule_member_pane_sync()
            except asyncio.CancelledError:
                raise
            except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError):
                pass
            if self.mounted_workspace_id is not None and self.process is not None:
                await asyncio.sleep(0.5)

    async def _drain_member_pane_sync(self) -> None:
        while self.pane_sync_pending:
            self.pane_sync_pending = False
            try:
                await self.synchronize_member_panes()
            except asyncio.CancelledError:
                raise
            except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as error:
                logger.debug(
                    "Background SSH mirror pane hydration failed ({}): {}", self.ssh_target, error
                )

    async def synchronize_member_panes(self) -> None:
        """Mount lightweight stubs at startup and lazily hydrate focused panes with bounded LRU (#109)."""
        from forersi.ui.tui.coordinator_attach import build_coordinator_attach_command

        if self.mounted_workspace_id is None:
            return
        viewed_ids, panes_by_key = await query_outer_pane_views(self.local_session_name)
        record = WorkflowRunner.read_workflow_session(self.mirror_directory) or {}
        wf_state = str(record.get("state") or WorkflowState.STOPPED.value)
        session_live = wf_state == WorkflowState.RUNNING.value
        language = read_ui_language(ui_language_path())

        def _load_roster() -> tuple[
            set[tuple[str, str]], list[tuple[str, str, str, str, str, int]]
        ]:
            pairs = discover_saved_members(self.mirror_directory)
            return pairs, resolve_external_session_member_roster(
                self.mirror_directory,
                workflow_state=wf_state,
                session_live=session_live,
                saved_pairs=pairs,
            )

        saved_pairs, roster = await asyncio.to_thread(_load_roster)

        console_env = {"TERM": os.environ.get("TERM") or "xterm-256color"}
        if self.entry_archive_path is not None:
            console_env["PYTHONPATH"] = str(self.entry_archive_path)

        active_keys: set[str] = set()
        viewed_pairs: set[tuple[str, str]] = set()
        roster_by_pair: dict[tuple[str, str], tuple[str, str, str, dict[str, str], bool, int]] = {}

        for wg, ag, mstate, badge, _tpath, tool_calls in roster:
            pane_key = member_pane_key(wg, ag)
            existing = panes_by_key.get(pane_key)
            existing_pid = existing.pane_id if existing else ""
            existing_dormant = existing.dormant if existing else True
            existing_text_loaded = existing.dormant_text_loaded if existing else False
            if existing is not None and not existing_text_loaded:
                self._hydrated_pane_lru.pop((wg, ag), None)
            is_live_coord = session_live and wg == "global" and ag == "coordinator"
            if (
                (wg, ag) not in saved_pairs
                and existing is None
                and not is_live_coord
                and mstate == "retired"
            ):
                continue
            active_keys.add(pane_key)
            is_viewed = bool(existing_pid and existing_pid in viewed_ids)
            if is_viewed:
                viewed_pairs.add((wg, ag))
            attach_live = bool(is_live_coord and is_viewed)
            # Strict 100% lazy hydration: ONLY hydrate full transcript when the pane is actually viewed (#109).
            hydrate_full = is_viewed and not attach_live
            t_sig: object = (
                await asyncio.to_thread(
                    member_transcript_signature,
                    self.mirror_directory,
                    wg,
                    ag,
                    is_zh=(language == "zh"),
                )
                if hydrate_full
                else None
            )
            m_sig = (
                session_live,
                is_live_coord,
                attach_live,
                hydrate_full,
                mstate,
                badge,
                tool_calls if hydrate_full else None,
                language,
                t_sig,
            )
            tokens = {
                "forersi_group": wg,
                "forersi_group_order": workgroup_order(wg),
                "forersi_member": ag,
                AGENT_STATE_METADATA_KEY: mstate,
            }
            roster_by_pair[wg, ag] = (pane_key, badge, mstate, tokens, is_live_coord, tool_calls)
            dormant_text_ready = (not hydrate_full) or existing_text_loaded
            server_matches = (
                existing is not None
                and existing_dormant == (not attach_live)
                and dormant_text_ready
            )
            if server_matches and self.member_pane_signatures.get((wg, ag)) == m_sig:
                if hydrate_full:
                    self._hydrated_pane_lru[wg, ag] = None
                    self._hydrated_pane_lru.move_to_end((wg, ag))
                continue
            try:
                if attach_live:
                    await ensure_terminal_pane(
                        self.local_session_name,
                        key=pane_key,
                        working_directory=self.mirror_directory,
                        workspace_id=self.mounted_workspace_id,
                        label=f"{wg}/{ag}",
                        command=build_coordinator_attach_command(
                            self.mirror_directory, fallback_session_name=self.remote_session_name
                        ),
                        environment=console_env,
                        tokens=tokens,
                        dormant=False,
                    )
                    self.member_pane_signatures[wg, ag] = m_sig
                    continue
                await sync_dormant_member_pane(
                    self.local_session_name,
                    pane_key=pane_key,
                    working_directory=self.mirror_directory,
                    workspace_id=self.mounted_workspace_id,
                    label=f"{wg}/{ag}",
                    tokens=tokens,
                    session_directory=self.mirror_directory,
                    workgroup_name=wg,
                    agent_name=ag,
                    model_label=badge,
                    live_headless=session_live and (mstate == "running" or is_live_coord),
                    hydrate_full=hydrate_full,
                    tool_calls=tool_calls,
                    existing_pane_id=existing_pid,
                    existing_terminal_id=existing.terminal_id if existing else None,
                    existing_dormant_ready=server_matches and existing is not None,
                    keep_existing_text=(wg, ag) in self._hydrated_pane_lru and existing_text_loaded,
                )
                self.member_pane_signatures[wg, ag] = m_sig
                if hydrate_full:
                    self._hydrated_pane_lru[wg, ag] = None
                    self._hydrated_pane_lru.move_to_end((wg, ag))
            except (OSError, subprocess.CalledProcessError) as error:
                logger.debug("Skipping SSH mirror pane mount for {}/{}: {}", wg, ag, error)

        # Evict oldest unviewed hydrated panes back to lightweight stubs to bound memory (#109).
        while len(self._hydrated_pane_lru) > MAX_HYDRATED_MEMBER_PANES:
            evict_pair = next((p for p in self._hydrated_pane_lru if p not in viewed_pairs), None)
            if evict_pair is None:
                break
            self._hydrated_pane_lru.pop(evict_pair, None)
            if (info := roster_by_pair.get(evict_pair)) is not None:
                ev_key, ev_badge, ev_state, ev_tokens, ev_coord, ev_steps = info
                with suppress(OSError, subprocess.CalledProcessError):
                    await sync_dormant_member_pane(
                        self.local_session_name,
                        pane_key=ev_key,
                        working_directory=self.mirror_directory,
                        workspace_id=self.mounted_workspace_id,
                        label=f"{evict_pair[0]}/{evict_pair[1]}",
                        tokens=ev_tokens,
                        session_directory=self.mirror_directory,
                        workgroup_name=evict_pair[0],
                        agent_name=evict_pair[1],
                        model_label=ev_badge,
                        live_headless=session_live and (ev_state == "running" or ev_coord),
                        hydrate_full=False,
                        tool_calls=ev_steps,
                    )
                    self.member_pane_signatures.pop(evict_pair, None)

        for managed_key, pane_view in panes_by_key.items():
            if not pane_view.dormant or managed_key in active_keys:
                continue
            parsed_pair = parse_member_pane_key(managed_key)
            if parsed_pair is None or parsed_pair in saved_pairs:
                continue
            self.member_pane_signatures.pop(parsed_pair, None)
            self._hydrated_pane_lru.pop(parsed_pair, None)
            with suppress(OSError, subprocess.CalledProcessError):
                await remove_terminal_pane(
                    self.local_session_name, key=managed_key, terminal_id=pane_view.terminal_id
                )

    async def run_sync_loop(self) -> None:
        """Pump incoming SSH delta frames with keepalive timeout and preserve `.resume-request` on reconnect (#64)."""
        if self.process is None:
            return
        self.schedule_member_pane_sync()
        backoff_seconds = 1.5
        while not self._closing:
            reader_task: asyncio.Task[dict[str, object]] | None = None
            resync_requested = False
            try:
                while self.process is not None and self.process.returncode is None:
                    if reader_task is None:
                        reader_task = asyncio.create_task(
                            read_next_protocol_frame(
                                self.process,
                                ssh_target=self.ssh_target,
                                timeout_seconds=REMOTE_KEEPALIVE_READ_TIMEOUT_SECONDS,
                                stderr_drain=self._stderr_drain,
                            )
                        )
                    done, _ = await asyncio.wait({reader_task}, timeout=0.25)
                    if reader_task in done:
                        frame = reader_task.result()
                        reader_task = None
                        backoff_seconds = 1.5
                        frame_type = frame.get("type")
                        if frame_type == "delta":
                            changed = await asyncio.to_thread(
                                self.apply_delta_frame,
                                frame,
                                initial=bool(frame.get("initial", False)),
                            )
                            if self._resync_required:
                                self._resync_required = False
                                resync_requested = True
                                logger.info(
                                    "Triggering full SSH mirror resync for {}", self.ssh_target
                                )
                                break
                            if changed:
                                await self.refresh_member_panes(changed)
                        elif frame_type == "ack":
                            self._handle_remote_ack_frame(frame)
                        elif frame_type == "error":
                            self._handle_remote_error_frame(frame)
                    await self.forward_local_controls()
                if self._closing:
                    break
                if not resync_requested:
                    exit_code = self.process.returncode if self.process is not None else None
                    stderr_text = (
                        await self._stderr_drain.collect(timeout_seconds=1.0)
                        if self._stderr_drain is not None
                        else ""
                    )
                    detail = f": {stderr_text}" if stderr_text else ""
                    if stderr_text:
                        raise _RemoteStreamClosedError(
                            f"SSH stream to {self.ssh_target} closed unexpectedly{detail}",
                            returncode=exit_code,
                            stderr=stderr_text,
                        )
                    raise EOFError(
                        f"SSH stream to {self.ssh_target} closed unexpectedly"
                        + (f" (exit status {exit_code})" if exit_code is not None else "")
                    )
            except (EOFError, TimeoutError, RuntimeError, OSError, ValueError) as error:
                if self._closing:
                    break
                logger.debug("Remote SSH sync stream closed ({}): {}", self.ssh_target, error)
                self._record_ssh_disconnect_notice(
                    str(error), generic=_is_generic_eof_disconnect(error)
                )
            finally:
                if reader_task is not None:
                    if not reader_task.done():
                        reader_task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await reader_task
                await self.cancel_member_pane_sync()

            await self._reset_failed_handshake()
            resume_marker = WorkflowRunner.resume_request_path(self.mirror_directory)
            wait_budget = 0.0 if resync_requested else backoff_seconds
            waited = 0.0
            while not self._closing and waited < wait_budget:
                # Break backoff immediately when user clicks Resume, WITHOUT swallowing `.resume-request` (#64).
                if resume_marker.is_file():
                    break
                await asyncio.sleep(0.25)
                waited += 0.25
            if self._closing:
                break
            try:
                await self.start(resume_remote=False)
                await self.forward_local_controls()
                self.schedule_member_pane_sync()
                backoff_seconds = 1.5
            except (EOFError, TimeoutError, RuntimeError, OSError, ValueError) as reconnect_err:
                if self._closing:
                    break
                self._record_ssh_disconnect_notice(
                    str(reconnect_err), generic=_is_generic_eof_disconnect(reconnect_err)
                )
                backoff_seconds = min(15.0, backoff_seconds * 1.8)

    def _handle_remote_ack_frame(self, frame: Mapping[str, object]) -> None:
        raw_error = frame.get("error")
        if raw_error is not None and (error_text := str(raw_error).strip()):
            cmd_name = str(frame.get("cmd") or "control").strip() or "control"
            detail = f"Remote {cmd_name} failed: {error_text}"
            logger.warning("Remote SSH control command failed ({}): {}", self.ssh_target, detail)
            self._record_ssh_disconnect_notice(detail, generic=False)
        else:
            with suppress(OSError):
                self._ssh_error_marker.unlink(missing_ok=True)

    def _handle_remote_error_frame(self, frame: Mapping[str, object]) -> None:
        raw_msg = frame.get("message") or frame.get("error")
        error_text = str(raw_msg).strip() if raw_msg is not None else ""
        cmd_name = str(frame.get("cmd") or "").strip()
        if cmd_name and error_text:
            detail = f"Remote {cmd_name} failed: {error_text}"
        elif error_text:
            detail = error_text
        elif cmd_name:
            detail = f"Remote {cmd_name} failed."
        else:
            detail = f"Remote SSH responder error on {self.ssh_target}."
        logger.warning("Remote SSH responder error ({}): {}", self.ssh_target, detail)
        self._record_ssh_disconnect_notice(detail, generic=False)

    def _record_ssh_disconnect_notice(self, error_text: str, *, generic: bool = False) -> None:
        if generic and self._ssh_error_marker.is_file():
            existing = read_json_object(self._ssh_error_marker)
            if isinstance(existing, dict) and existing.get("specific"):
                return
        payload = json.dumps(
            {
                "ssh_target": self.ssh_target,
                "remote_session": self.remote_session_name,
                "error": error_text.strip() or f"Lost SSH stream to {self.ssh_target}.",
                "specific": not generic,
            },
            ensure_ascii=False,
        )
        with suppress(OSError):
            self._ssh_error_marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_bytes(self._ssh_error_marker, (payload + "\n").encode("utf-8"))

    async def _reset_failed_handshake(self) -> None:
        self.pending_initial_paths = None
        self.pending_batch_updates.clear()
        self.pending_batch_appends.clear()
        self.pending_batch_removed.clear()
        self.batch_in_progress = False
        await self.cancel_member_pane_sync()
        proc, self.process = self.process, None
        drain, self._stderr_drain = self._stderr_drain, None
        try:
            if proc is not None and proc.returncode is None:
                with suppress(OSError, RuntimeError):
                    if proc.stdin is not None:
                        proc.stdin.write(b'{"cmd":"quit"}\n')
                        await asyncio.wait_for(
                            proc.stdin.drain(),
                            timeout=REMOTE_QUIT_DRAIN_TIMEOUT_SECONDS,
                        )
                        proc.stdin.close()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
                except TimeoutError:
                    await _terminate_subprocess_cleanly(proc)
        finally:
            if drain is not None:
                await drain.close()

    async def cancel_member_pane_sync(self) -> None:
        """Cancel any in-flight background member pane hydration or focus listener tasks cleanly."""
        self.pane_sync_pending = False
        active_task, self.pane_sync_task = self.pane_sync_task, None
        focus_task, self.pane_focus_task = self.pane_focus_task, None
        for task in (focus_task, active_task):
            if task is not None:
                if not task.done():
                    task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task

    async def close(self) -> None:
        """Close the persistent SSH stdio connection without stopping the remote workflow."""
        self._closing = True
        self._pending_reconnect_commands.clear()
        self._ssh_error_marker.unlink(missing_ok=True)
        await self._reset_failed_handshake()


def _mirror_activity_mtime(directory: Path) -> float:
    """Return the freshest mtime among `directory`, its `runtime/`, and `runtime/workflow.json`."""
    freshest = 0.0
    runtime_dir = directory / WorkflowConfig.RUNTIME_DIR_NAME
    for candidate in (directory, runtime_dir, runtime_dir / WorkflowConfig.SESSION_RECORD_NAME):
        with suppress(OSError):
            freshest = max(freshest, candidate.stat().st_mtime)
    return freshest


def prune_stale_remote_mirrors(
    *,
    keep_directory: Path | None = None,
    max_mirrors: int = MAX_CACHED_REMOTE_MIRRORS,
    max_age_seconds: int = REMOTE_MIRROR_MAX_AGE_SECONDS,
) -> None:
    """Enforce count and age bounds on `<user-state-dir>/remote_sessions/` while protecting live & `@inner/` mirrors."""
    mirrors_root = user_state_dir() / "remote_sessions"
    if not mirrors_root.is_dir():
        return
    resolved_keep = keep_directory.resolve() if keep_directory is not None else None
    active_bindings: dict[str, Path] = {}
    with suppress(OSError, sqlite3.Error):
        active_bindings = {
            name: bound_dir.resolve() for name, bound_dir in read_session_bindings().items()
        }

    candidates: list[tuple[float, Path]] = []
    for host_dir in mirrors_root.iterdir():
        if not host_dir.is_dir():
            continue
        for sess_dir in host_dir.iterdir():
            if sess_dir.is_dir():
                with suppress(OSError):
                    resolved = sess_dir.resolve()
                    candidates.append((_mirror_activity_mtime(resolved), resolved))
    candidates.sort(key=lambda pair: pair[0], reverse=True)

    inner_children_by_outer: dict[Path, list[Path]] = {}
    all_inner_dirs: set[Path] = set()
    for _, directory in candidates:
        inners = [d.resolve() for d in discover_managed_inner_session_dirs(directory)]
        if inners:
            inner_children_by_outer[directory] = inners
            all_inner_dirs.update(inners)

    protected: set[Path] = set()
    if resolved_keep is not None:
        protected.add(resolved_keep)
        protected.update(d.resolve() for d in discover_managed_inner_session_dirs(resolved_keep))
    for _, directory in candidates:
        bound_parent = active_bindings.get(directory.name)
        if bound_parent is not None and bound_parent == directory.parent.resolve():
            protected.add(directory)
            protected.update(inner_children_by_outer.get(directory, ()))

    cutoff = time.time() - max_age_seconds
    kept_top_level = 0
    for mtime, directory in candidates:
        if directory in all_inner_dirs and directory not in protected:
            continue
        if directory in protected:
            if directory not in all_inner_dirs:
                kept_top_level += 1
            continue
        if kept_top_level < max_mirrors and mtime >= cutoff:
            kept_top_level += 1
            protected.add(directory)
            protected.update(inner_children_by_outer.get(directory, ()))

    for _, directory in candidates:
        if directory in protected:
            continue
        try:
            with session_startup(directory.name):
                # Re-verify storage binding under the session startup lock before deleting.
                with suppress(OSError, sqlite3.Error):
                    live_parent = read_session_bindings().get(directory.name)
                    if (
                        live_parent is not None
                        and live_parent.resolve() == directory.parent.resolve()
                    ):
                        continue
                unbind_session_storage(directory.name, directory.parent)
                remove_directory_tree(directory, ignore_errors=True)
                with suppress(OSError):
                    if directory.parent.is_dir() and not any(directory.parent.iterdir()):
                        shutil.rmtree(directory.parent, ignore_errors=True)
        except (SessionLockedError, OSError, sqlite3.Error):
            continue


def remote_python_shell_command(
    payload: Mapping[str, object], *, python_executable: str = "python3"
) -> str:
    """Build a compact `<250`-char SSH command reading compressed responder bootstrap from stdin."""
    config_b64 = base64.b64encode(
        json.dumps(dict(payload), separators=(",", ":")).encode("utf-8")
    ).decode("ascii")
    bootstrap = (
        "import base64,sys,zlib;"
        f"sys.version_info<(3,8) and sys.exit({_REMOTE_PYTHON_TOO_OLD_EXIT_CODE});"
        "exec(compile(zlib.decompress(base64.b64decode(sys.stdin.buffer.readline())),"
        "'remote_responder.py','exec'),{'__name__':'__main__'})"
    )
    quoted = (
        f'"{python_executable}"'
        if any(c.isspace() for c in python_executable) and not python_executable.startswith('"')
        else python_executable
    )
    return f'{quoted} -u -c "{bootstrap}" {config_b64}'


async def run_oneshot_remote_query(
    ssh_target: str, payload: Mapping[str, object]
) -> dict[str, object]:
    """Run one non-streaming remote SSH query and return its parsed `FORERSI_SYNC:` JSON frame."""
    query_timeout = _handshake_timeout_for_mode(payload.get("mode"))
    last_error: Exception | None = None
    frame: dict[str, object] | None = None
    responder_line = _encode_remote_responder_stdin_line()
    candidates = _remote_python_candidates()
    for candidate_index, py_exe in enumerate(candidates):
        cmd = [
            *_build_ssh_invocation(ssh_target),
            remote_python_shell_command(payload, python_executable=py_exe),
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stderr_drain = _StderrTailDrain(proc.stderr)
        try:
            assert proc.stdin is not None
            await _write_stdin_with_timeout(
                proc.stdin,
                responder_line,
                timeout_seconds=REMOTE_HANDSHAKE_TIMEOUT_SECONDS,
                context=f"sending remote query to {ssh_target}",
                close_after=True,
                ignore_broken_pipe=True,
            )
            frame = await read_next_protocol_frame(
                proc,
                ssh_target=ssh_target,
                timeout_seconds=query_timeout,
                stderr_drain=stderr_drain,
            )
            break
        except _RemoteStreamClosedError as error:
            last_error = error
            if candidate_index + 1 >= len(candidates) or not _should_fallback_remote_python(error):
                raise
        finally:
            try:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except TimeoutError:
                    await _terminate_subprocess_cleanly(proc)
                except BaseException:
                    await _terminate_subprocess_cleanly(proc)
                    raise
            finally:
                await stderr_drain.close()
    if frame is None:
        raise last_error or RuntimeError(f"Remote query to {ssh_target} failed.")
    if frame.get("type") == "error":
        raise RuntimeError(str(frame.get("message") or f"Remote query to {ssh_target} failed."))
    return frame


async def read_next_protocol_frame(
    process: asyncio.subprocess.Process,
    *,
    ssh_target: str,
    timeout_seconds: float | None = None,
    stderr_drain: _StderrTailDrain | None = None,
) -> dict[str, object]:
    """Read stdout lines skipping any login banner until the next `FORERSI_SYNC:` JSON frame."""
    assert process.stdout is not None
    prefix_bytes = REMOTE_PROTOCOL_PREFIX.encode("utf-8")
    deadline = time.monotonic() + timeout_seconds if timeout_seconds is not None else None
    while True:
        read_coro = read_stream_line(process.stdout, max_line_bytes=MAX_PROTOCOL_FRAME_BYTES)
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"SSH stream with {ssh_target} timed out after {timeout_seconds:.0f}s."
                )
            try:
                raw_line = await asyncio.wait_for(read_coro, timeout=remaining)
            except TimeoutError as error:
                raise TimeoutError(
                    f"SSH stream with {ssh_target} timed out after {timeout_seconds:.0f}s."
                ) from error
        else:
            raw_line = await read_coro
        if not raw_line or not raw_line.endswith(b"\n"):
            stderr_text = ""
            if stderr_drain is not None:
                stderr_text = await stderr_drain.collect(timeout_seconds=1.0)
            elif process.stderr is not None:
                with suppress(OSError, TimeoutError):
                    stderr_bytes = await asyncio.wait_for(process.stderr.read(), timeout=1.0)
                    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            if process.returncode is None:
                with suppress(OSError, TimeoutError):
                    await asyncio.wait_for(process.wait(), timeout=1.0)
            detail = f": {stderr_text}" if stderr_text else ""
            raise _RemoteStreamClosedError(
                f"SSH connection to {ssh_target} closed unexpectedly{detail}",
                returncode=process.returncode,
                stderr=stderr_text,
            )
        offset = raw_line.find(prefix_bytes)
        if offset == -1:
            continue
        parsed = json.loads(
            raw_line[offset + len(prefix_bytes) :].decode("utf-8", errors="replace").strip()
        )
        if isinstance(parsed, dict):
            return parsed


def local_mirror_identity(ssh_target: str, remote_session_name: str) -> tuple[str, Path]:
    """Derive a collision-free `(local_session_name, mirror_output_dir)` pair within the 64-byte terminal limit."""
    clean_host = _HOST_SLUG_RE.sub("-", ssh_target.strip()).strip("-") or "remote"
    digest = hashlib.sha256(ssh_target.encode("utf-8")).hexdigest()[:6]
    host_slug = f"{clean_host[:24]}-{digest}"
    clean_remote = _HOST_SLUG_RE.sub("-", remote_session_name.strip()).strip("-") or "session"
    if clean_remote in (".", ".."):
        clean_remote = "session"
    candidate = f"ssh-{host_slug}-{clean_remote}"
    if (
        len(candidate.encode("ascii")) > _MAX_TERMINAL_SESSION_NAME_BYTES
        or clean_remote != remote_session_name
    ):
        name_digest = hashlib.sha256(f"{ssh_target}\0{remote_session_name}".encode()).hexdigest()[
            :8
        ]
        compact_host = f"{clean_host[:14]}-{digest}"
        prefix = f"ssh-{compact_host}-"
        max_remote = _MAX_TERMINAL_SESSION_NAME_BYTES - len(prefix) - 1 - len(name_digest)
        remote_prefix = clean_remote[: max(1, max_remote)].rstrip("-._") or "s"
        candidate = f"{prefix}{remote_prefix}-{name_digest}"
    return (
        candidate,
        user_state_dir() / "remote_sessions" / host_slug,
    )


# ------------------------------------------------------------------
# Internal SSH transport, stdin bundling, and mirror-file helpers
# ------------------------------------------------------------------


def _is_generic_eof_disconnect(error: BaseException) -> bool:
    return isinstance(error, EOFError) or (
        isinstance(error, _RemoteStreamClosedError) and not error.stderr.strip()
    )


def _handshake_timeout_for_mode(mode: object) -> float:
    if mode in ("stop", "resume_detach", "resume_and_stream"):
        return REMOTE_CONTROL_HANDSHAKE_TIMEOUT_SECONDS
    return REMOTE_HANDSHAKE_TIMEOUT_SECONDS


def _unlink_if_unchanged(path: Path, expected_bytes: bytes) -> None:
    with suppress(OSError):
        if path.is_file() and path.read_bytes() == expected_bytes:
            path.unlink(missing_ok=True)


def _consume_account_control_line(outbox: Path, lock_file: Path, expected_line: str) -> None:
    with suppress(OSError, TimeoutError), exclusive_file_lock(lock_file):
        if not outbox.is_file():
            return
        remaining: list[str] = []
        removed = False
        for raw_line in outbox.read_text(encoding="utf-8", errors="replace").splitlines():
            cleaned = raw_line.strip()
            if not cleaned:
                continue
            if not removed and cleaned == expected_line:
                removed = True
                continue
            remaining.append(cleaned)
        if remaining:
            write_private_bytes(outbox, ("\n".join(remaining) + "\n").encode("utf-8"))
        else:
            outbox.unlink(missing_ok=True)


def _should_fallback_remote_python(error: _RemoteStreamClosedError) -> bool:
    """Return `True` only when the remote Python binary is missing or older than 3.8 (never on tracebacks or SSH 255)."""
    lower = error.stderr.lower()
    if (
        error.returncode == 255
        or "traceback (most recent call last):" in lower
        or "remote_responder.py" in lower
    ):
        return False
    return error.returncode in {_REMOTE_PYTHON_TOO_OLD_EXIT_CODE, 127, 9009} or any(
        m in lower for m in _REMOTE_PYTHON_MISSING_MARKERS
    )


async def _write_stdin_with_timeout(
    stdin: asyncio.StreamWriter,
    data: bytes,
    *,
    timeout_seconds: float,
    context: str,
    close_after: bool = False,
    ignore_broken_pipe: bool = False,
) -> None:
    """Write `data` to `stdin` and await `drain()` with a strict timeout."""
    try:
        stdin.write(data)
        await asyncio.wait_for(stdin.drain(), timeout=timeout_seconds)
    except TimeoutError as error:
        raise TimeoutError(f"Timed out {context} after {timeout_seconds:.0f}s.") from error
    except OSError:
        if not ignore_broken_pipe:
            raise
    finally:
        if close_after:
            with suppress(OSError, RuntimeError):
                stdin.close()


async def _terminate_subprocess_cleanly(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    with suppress(ProcessLookupError, OSError):
        process.terminate()
    with suppress(TimeoutError, ProcessLookupError, OSError):
        await asyncio.wait_for(process.wait(), timeout=2.0)
    if process.returncode is None:
        with suppress(ProcessLookupError, OSError):
            process.kill()
        with suppress(ProcessLookupError, OSError):
            await process.wait()


def _build_ssh_invocation(ssh_target: str) -> list[str]:
    if override := os.environ.get("FORERSI_SSH_COMMAND", "").strip():
        parts = [
            t.strip('"') if os.name == "nt" else t
            for t in shlex.split(override, posix=(os.name != "nt"))
        ]
        return [*parts, ssh_target]
    return ["ssh", "-T", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", ssh_target]


def _remote_python_candidates() -> tuple[str, ...]:
    if configured := os.environ.get("FORERSI_SSH_PYTHON", "").strip():
        return (configured,)
    return ("python3", "python")


def _encode_remote_responder_stdin_line() -> bytes:
    """Bundle single-source `utils/host_resources.py` + `remote_responder.py` into one compressed line."""
    host_res_src = _HOST_RESOURCES_FILE.read_text(encoding="utf-8")
    responder_src = _REMOTE_RESPONDER_FILE.read_text(encoding="utf-8")
    # Inject `forersi.utils.host_resources` into `sys.modules` so remote hosts without `forersi`
    # installed share the exact single-source zero-subprocess host telemetry implementation.
    bundled = (
        "import sys, types\n"
        "_hr_mod = types.ModuleType('forersi.utils.host_resources')\n"
        f"exec({host_res_src!r}, _hr_mod.__dict__)\n"
        "for _pkg in ('forersi', 'forersi.utils'):\n"
        "    sys.modules.setdefault(_pkg, types.ModuleType(_pkg))\n"
        "sys.modules['forersi.utils.host_resources'] = _hr_mod\n"
        "sys.modules['forersi.utils'].host_resources = _hr_mod\n"
        f"exec(compile({responder_src!r}, 'remote_responder.py', 'exec'), {{'__name__': '__main__'}})\n"
    )
    return base64.b64encode(zlib.compress(bundled.encode("utf-8"), level=6)) + b"\n"


def _read_local_workflow_preferences(
    workflow_directory: Path,
) -> tuple[bool | None, str | None, str | None]:
    auto_resume = quota_auto_resume_preference(workflow_directory)
    harness = entry_model = None
    rec_file = (
        workflow_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        if rec_file.is_file() and isinstance(
            raw := json.loads(rec_file.read_text(encoding="utf-8")), dict
        ):
            harness = (
                raw["harness"] if isinstance(raw.get("harness"), str) and raw["harness"] else None
            )
            entry_model = (
                raw["entry_model"]
                if isinstance(raw.get("entry_model"), str) and raw["entry_model"]
                else None
            )
    return (auto_resume, harness, entry_model)


def _operator_pause_target_root(root_dir: Path, local_rel: str) -> Path | None:
    if local_rel == REMOTE_OPERATOR_PAUSE_RELATIVE_PATH:
        return root_dir
    parts = Path(local_rel).parts
    if (
        len(parts) == 3
        and parts[0] == WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        and parts[2] == REMOTE_OPERATOR_PAUSE_RELATIVE_PATH
    ):
        return root_dir / parts[0] / parts[1]
    return None


def _read_local_operator_pause_bytes(workflow_directory: Path) -> bytes | None:
    op_path = operator_pause_state_path(workflow_directory)
    if not op_path.is_file():
        return None
    with suppress(OSError):
        return op_path.read_bytes()
    return None


def _read_local_operator_intent_bytes(workflow_directory: Path) -> bytes | None:
    intent_path = workflow_directory / "operator_intent.md"
    if not intent_path.is_file():
        return None
    with suppress(OSError):
        return intent_path.read_bytes()
    return None


def _workflow_scope_prefix(scope: str) -> str:
    if not scope:
        return ""
    return f"{scope}/" if scope.startswith(INNER_MIRROR_PREFIX) else f"subworkflows/{scope}/"


def _iter_mirror_workflow_roots(mirror_directory: Path) -> list[tuple[str, Path]]:
    roots: list[tuple[str, Path]] = [("", mirror_directory)]
    sub_root = mirror_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    if sub_root.is_dir():
        with suppress(OSError):
            roots.extend((c.name, c) for c in sorted(sub_root.iterdir()) if c.is_dir())
    for inner_root in discover_managed_inner_session_dirs(mirror_directory):
        scope = f"{INNER_MIRROR_PREFIX}{session_logical_name(inner_root)}"
        roots.append((scope, inner_root))
        inner_sub = inner_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        if inner_sub.is_dir():
            with suppress(OSError):
                roots.extend(
                    (f"{scope}/subworkflows/{c.name}", c)
                    for c in sorted(inner_sub.iterdir())
                    if c.is_dir()
                )
    return roots


def _mirrored_task_filename(relative_posix: str) -> str | None:
    parts = Path(relative_posix).parts
    if len(parts) == 3 and parts[:2] == (WorkflowConfig.RUNTIME_DIR_NAME, TASK_DIR_NAME):
        fname = parts[2]
    elif (
        len(parts) == 5
        and parts[0] == WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        and parts[2:4]
        == (
            WorkflowConfig.RUNTIME_DIR_NAME,
            TASK_DIR_NAME,
        )
    ):
        fname = parts[4]
    else:
        return None
    return (
        fname
        if fname == TASK_STOP_FILENAME
        or (fname.startswith("revision_") and fname.endswith(".json"))
        else None
    )


def _parse_task_stop_summary(raw_bytes: bytes) -> tuple[str, int] | None:
    with suppress(UnicodeError, json.JSONDecodeError):
        if isinstance(parsed := json.loads(raw_bytes.decode("utf-8")), dict):
            cause, rev = parsed.get("cause"), parsed.get("revision_number")
            if (
                isinstance(cause, str)
                and cause
                and isinstance(rev, int)
                and not isinstance(rev, bool)
            ):
                return (cause, rev)
    return None


def _is_local_viewer_transient_path(parts: tuple[str, ...]) -> bool:
    if parts == ("operator_intent.md",) or (
        len(parts) == 3
        and parts[0] == WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        and parts[2] == "operator_intent.md"
    ):
        return True
    if len(parts) >= 2 and parts[0] == WorkflowConfig.RUNTIME_DIR_NAME:
        return "/".join(parts[1:]) in LOCAL_VIEWER_TRANSIENT_RUNTIME_FILES
    return (
        len(parts) >= 4
        and parts[0] == WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        and parts[2] == WorkflowConfig.RUNTIME_DIR_NAME
        and "/".join(parts[3:]) in LOCAL_VIEWER_TRANSIENT_RUNTIME_FILES
    )


def _purge_unlisted_mirror_files(mirror_directory: Path, expected_paths: set[str]) -> None:
    if not mirror_directory.is_dir():
        return
    keep_wal = {
        f"{p}{s}"
        for p in expected_paths
        if p.endswith("/lineage.sqlite3") or p == "explorations/lineage.sqlite3"
        for s in ("-wal", "-shm")
    }
    for walk_root, _, file_names in os.walk(mirror_directory, topdown=False):
        root_path = Path(walk_root)
        rel_root = root_path.relative_to(mirror_directory)
        if len(rel_root.parts) >= 2 and rel_root.parts[:2] == ("runtime", ".chart_cache"):
            continue
        for fname in file_names:
            rel_path = (rel_root / fname) if rel_root.parts else Path(fname)
            if _is_local_viewer_transient_path(rel_path.parts):
                continue
            rel_posix = rel_path.as_posix()
            if rel_posix not in expected_paths and rel_posix not in keep_wal:
                with suppress(OSError):
                    (root_path / fname).unlink(missing_ok=True)
        if root_path != mirror_directory:
            with suppress(OSError):
                if not any(root_path.iterdir()):
                    root_path.rmdir()


def _resolve_safe_mirror_path(mirror_directory: Path, relative_posix: str) -> Path | None:
    rel = Path(relative_posix)
    if not relative_posix or rel.is_absolute() or ".." in rel.parts:
        return None
    cand = (mirror_directory / rel).resolve()
    return cand if cand.is_relative_to(mirror_directory) else None


def _apply_sqlite_snapshot(destination: Path, raw_sqlite_bytes: bytes) -> None:
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=".lineage-sync-", suffix=".sqlite3", dir=str(destination.parent), delete=False
    ) as handle:
        handle.write(raw_sqlite_bytes)
        temp_path = Path(handle.name)
    try:
        if not destination.is_file():
            replace_path(temp_path, destination)
            return
        with (
            closing(sqlite3.connect(temp_path, timeout=10.0)) as src,
            closing(sqlite3.connect(destination, timeout=15.0)) as dst,
        ):
            src.backup(dst)
    finally:
        with suppress(OSError):
            temp_path.unlink(missing_ok=True)


def _is_mirrored_workflow_record_path(relative_posix: str) -> bool:
    parts = Path(relative_posix).parts
    return parts == ("runtime", "workflow.json") or (
        len(parts) == 4 and parts[0] == "subworkflows" and parts[2:] == ("runtime", "workflow.json")
    )


def _rewrite_mirrored_workflow_record(
    raw_bytes: bytes,
    *,
    local_session_name: str,
    ssh_target: str,
    remote_session_name: str,
    is_root: bool,
) -> bytes:
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        return raw_bytes
    if not isinstance(payload, dict):
        return raw_bytes
    for key in (
        "pid",
        "process_created_at",
        "standby_pid",
        "standby_created_at",
        "python_executable",
    ):
        payload.pop(key, None)
    payload["remote_ssh_target"] = ssh_target
    if is_root:
        payload["session_name"] = local_session_name
        payload["remote_session_name"] = remote_session_name
    elif isinstance(payload.get("session_name"), str) and payload["session_name"]:
        payload.setdefault("remote_session_name", payload["session_name"])
    remote_standby = bool(payload.pop("remote_standby_live", False))
    payload["standby_live"] = remote_standby or str(payload.get("state") or "") in (
        "stopped",
        "completed",
        "failed",
        "interrupted",
    )
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
