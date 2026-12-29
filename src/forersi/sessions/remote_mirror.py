# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Local SSH delta mirror, stdio framing transport, and bounded mirror cache management.

Owns `RemoteSessionMirror`, streaming zlib-compressed session metadata and WAL-safe SQLite backups
from `remote_responder.py` over a single persistent `ssh -T` stdio pipe into
`<user-state-dir>/remote_sessions/`, forwarding local pause/resume/budget/quota controls back to the
remote server, and pruning aged or excess mirror directories.
"""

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
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import closing, suppress
from pathlib import Path
from typing import Literal, Protocol

from loguru import logger

from forersi.agent_runtimes.account_profiles import REMOTE_ACCOUNT_CONTROL_FILENAME
from forersi.agent_runtimes.pane_state import (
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
from forersi.sessions.location import (
    discover_managed_inner_session_dirs,
    session_logical_name,
)
from forersi.sessions.manager import unbind_session_storage
from forersi.sessions.portability import rebase_relocated_session_directory
from forersi.sessions.remote_responder import INNER_MIRROR_PREFIX, REMOTE_PROTOCOL_PREFIX
from forersi.utils.paths import remove_directory_tree, replace_path, write_private_bytes
from forersi.utils.process import read_stream_line
from forersi.utils.terminal import (
    PANE_FOCUS_EVENTS,
    PANE_FOCUS_SUBSCRIPTIONS,
    can_subscribe_terminal_events,
    ensure_terminal_pane,
    remove_terminal_pane,
    subscribe_terminal_events,
)
from forersi.workflow_runtimes.exploration_pool.task_state import TASK_DIR_NAME, TASK_STOP_FILENAME
from forersi.workflow_runtimes.handoffs.quota_recovery import quota_auto_resume_preference
from forersi.workflow_runtimes.handoffs.roster import resolve_external_session_member_roster
from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
    "RemoteSessionMirror",
    "format_ssh_sync_warning_entry",
    "prune_stale_remote_mirrors",
    "read_next_protocol_frame",
    "remote_python_shell_command",
    "run_oneshot_remote_query",
]

HOST_SLUG_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
REMOTE_RESPONDER_FILE = Path(__file__).with_name("remote_responder.py")
MAX_CACHED_REMOTE_MIRRORS = 16
REMOTE_MIRROR_MAX_AGE_SECONDS = 7 * 86_400
MAX_PROTOCOL_FRAME_BYTES = 134_217_728
MAX_PENDING_BATCH_CHUNK_BYTES = 268_435_456
REMOTE_HANDSHAKE_TIMEOUT_SECONDS = 60.0
REMOTE_STREAM_IDLE_TIMEOUT_SECONDS = 60.0
REMOTE_COMMAND_DRAIN_TIMEOUT_SECONDS = 10.0
LOCAL_VIEWER_TRANSIENT_RUNTIME_FILES: frozenset[str] = frozenset(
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
    }
)


class RemoteSessionMirror:
    """Manage one persistent SSH stdio delta stream into a local mirror session directory.

    Lifecycle flow:
        start(resume_remote)
            --> spawn `ssh -T <target> python3 -u -c <remote_responder.py>`
            --> await initial `delta` batch (`batch_complete=True`) --> materialize mirror & SQLite
            --> purge unlisted stale files & rebase (`rebase_relocated_session_directory`)
        run_sync_loop()
            +-- read incoming `delta` batches --> atomic local updates & transcript pane refreshes
            +-- poll `.stop-request` / `.resume-request` / `revision_<N>.json` / `stop.json` / quota pref --> send
        close()
            --> send `quit` & terminate SSH subprocess cleanly
    """

    def __init__(
        self,
        ssh_target: str,
        remote_session_name: str,
        *,
        remote_output_dir: str | None,
    ) -> None:
        """Initialize mirror paths for `(ssh_target, remote_session_name)` without connecting yet."""
        self.ssh_target = ssh_target
        self.remote_session_name = remote_session_name
        self.remote_output_dir = remote_output_dir
        self.local_session_name, self.mirror_output_dir = local_mirror_identity(
            ssh_target, remote_session_name
        )
        self.mirror_directory = (self.mirror_output_dir / self.local_session_name).resolve()
        self.process: asyncio.subprocess.Process | None = None
        self.synced_task_files: dict[str, tuple[str, int] | None] = {}
        self.synced_preferences: dict[
            str, tuple[bool | None, str | None, str | None, float | None, bool]
        ] = {}
        self.mounted_workspace_id: str | None = None
        self.entry_archive_path: Path | None = None
        self.member_pane_signatures: dict[tuple[str, str], tuple[object, ...]] = {}
        self.pending_initial_paths: set[str] | None = None
        self.pending_batch_updates: dict[str, str] = {}
        self.pending_batch_update_chunks: dict[str, list[str]] = {}
        self.pending_batch_update_chunk_bytes: int = 0
        self.pending_batch_appends: list[tuple[str, str]] = []
        self.pending_batch_removed: set[str] = set()
        self.pending_batch_sync_warnings: list[dict[str, object]] | None = None
        self._active_sync_warning_keys: tuple[tuple[str, str], ...] = ()
        self.batch_in_progress = False
        self.pane_sync_task: asyncio.Task[None] | None = None
        self.pane_focus_task: asyncio.Task[None] | None = None
        self.pane_sync_pending = False
        self._closing = False
        self._prefer_posix_discovery = False
        self._ssh_error_marker = (
            self.mirror_directory / WorkflowConfig.RUNTIME_DIR_NAME / ".client-ssh-error"
        )
        self._ssh_sync_warning_marker = (
            self.mirror_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / ".client-ssh-sync-warnings.json"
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
        process, first_frame, used_posix = await _open_remote_responder_handshake(
            self.ssh_target,
            payload,
            close_stdin=False,
            prefer_posix_discovery=self._prefer_posix_discovery,
        )
        self.process = process
        self._prefer_posix_discovery = used_posix
        try:
            if first_frame.get("type") == "error":
                raise RuntimeError(str(first_frame.get("message") or "Remote SSH sync failed."))
            if first_frame.get("type") != "delta":
                raise RuntimeError(f"Unexpected remote sync handshake from {self.ssh_target}.")

            current_frame = first_frame
            while True:
                await asyncio.to_thread(self.apply_delta_frame, current_frame, initial=True)
                if bool(current_frame.get("batch_complete", True)):
                    break
                assert self.process is not None
                current_frame = await read_next_protocol_frame(
                    self.process,
                    ssh_target=self.ssh_target,
                    timeout_seconds=REMOTE_HANDSHAKE_TIMEOUT_SECONDS,
                )
                if current_frame.get("type") == "error":
                    raise RuntimeError(
                        str(current_frame.get("message") or "Remote SSH sync failed.")
                    )
                if current_frame.get("type") != "delta":
                    raise RuntimeError(f"Unexpected remote sync handshake from {self.ssh_target}.")
        except BaseException:
            await self._reset_failed_handshake()
            raise
        self._ssh_error_marker.unlink(missing_ok=True)
        return self.remote_session_is_live()

    def remote_session_is_live(self) -> bool:
        """Return whether the mirrored workflow record currently reports `RUNNING`."""
        record = WorkflowRunner.read_workflow_session(self.mirror_directory)
        return record is not None and str(record.get("state")) == WorkflowState.RUNNING.value

    def resolve_mirror_entry(self, relative_string: str) -> tuple[Path, str, str, str, Path] | None:
        """Map `relative_string` (or `@inner/<name>/<rel>`) to `(root_dir, local_name, remote_name, rel, target)`."""
        if relative_string.startswith(INNER_MIRROR_PREFIX):
            rest = relative_string[len(INNER_MIRROR_PREFIX) :]
            parts = rest.split("/", 1)
            if len(parts) != 2 or not parts[0] or parts[0] in (".", ".."):
                return None
            inner_remote, inner_rel = parts
            inner_local, _ = local_mirror_identity(self.ssh_target, inner_remote)
            inner_root = (self.mirror_output_dir / inner_local).resolve()
            if not inner_root.is_relative_to(self.mirror_output_dir.resolve()):
                return None
            target = resolve_safe_mirror_path(inner_root, inner_rel)
            return (
                (inner_root, inner_local, inner_remote, inner_rel, target)
                if target is not None
                else None
            )
        target = resolve_safe_mirror_path(self.mirror_directory, relative_string)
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
        raw_updates = frame.get("updates")
        raw_update_chunks = frame.get("update_chunks")
        raw_appends = frame.get("appends")
        raw_removed = frame.get("removed")
        raw_sync_warnings = frame.get("sync_warnings")
        batch_complete = bool(frame.get("batch_complete", True))
        if initial and self.pending_initial_paths is None:
            self.pending_initial_paths = set()
            self.pending_batch_updates.clear()
            self.pending_batch_update_chunks.clear()
            self.pending_batch_update_chunk_bytes = 0
            self.pending_batch_appends.clear()
            self.pending_batch_removed.clear()
            self.pending_batch_sync_warnings = None

        if isinstance(raw_removed, list):
            for entry in raw_removed:
                relative_string = str(entry)
                self.pending_batch_removed.add(relative_string)
                self.pending_batch_updates.pop(relative_string, None)
                dropped_chunks = self.pending_batch_update_chunks.pop(relative_string, None)
                if dropped_chunks:
                    self.pending_batch_update_chunk_bytes -= sum(
                        len(part) for part in dropped_chunks
                    )
                if self.pending_batch_appends:
                    self.pending_batch_appends = [
                        pair for pair in self.pending_batch_appends if pair[0] != relative_string
                    ]

        if isinstance(raw_updates, Mapping):
            for relative_posix, encoded_blob in raw_updates.items():
                relative_string = str(relative_posix)
                if self.pending_initial_paths is not None:
                    self.pending_initial_paths.add(relative_string)
                if isinstance(encoded_blob, str):
                    self.pending_batch_updates[relative_string] = encoded_blob
                    dropped_chunks = self.pending_batch_update_chunks.pop(relative_string, None)
                    if dropped_chunks:
                        self.pending_batch_update_chunk_bytes -= sum(
                            len(part) for part in dropped_chunks
                        )
                    self.pending_batch_removed.discard(relative_string)
                    if self.pending_batch_appends:
                        self.pending_batch_appends = [
                            pair
                            for pair in self.pending_batch_appends
                            if pair[0] != relative_string
                        ]

        if isinstance(raw_update_chunks, list):
            for pair in raw_update_chunks:
                if (
                    isinstance(pair, list | tuple)
                    and len(pair) == 2
                    and isinstance(pair[0], str)
                    and isinstance(pair[1], str)
                ):
                    relative_string, chunk_blob = pair
                    next_chunk_bytes = self.pending_batch_update_chunk_bytes + len(chunk_blob)
                    if next_chunk_bytes > MAX_PENDING_BATCH_CHUNK_BYTES:
                        self.pending_initial_paths = None
                        self.pending_batch_updates.clear()
                        self.pending_batch_update_chunks.clear()
                        self.pending_batch_update_chunk_bytes = 0
                        self.pending_batch_appends.clear()
                        self.pending_batch_removed.clear()
                        self.pending_batch_sync_warnings = None
                        self.batch_in_progress = False
                        raise RuntimeError(
                            "Remote SSH sync chunk buffer exceeded "
                            f"{MAX_PENDING_BATCH_CHUNK_BYTES} bytes."
                        )
                    if self.pending_initial_paths is not None:
                        self.pending_initial_paths.add(relative_string)
                    self.pending_batch_removed.discard(relative_string)
                    self.pending_batch_updates.pop(relative_string, None)
                    if self.pending_batch_appends:
                        self.pending_batch_appends = [
                            item
                            for item in self.pending_batch_appends
                            if item[0] != relative_string
                        ]
                    self.pending_batch_update_chunks.setdefault(relative_string, []).append(
                        chunk_blob
                    )
                    self.pending_batch_update_chunk_bytes = next_chunk_bytes

        if isinstance(raw_appends, list):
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

        if isinstance(raw_sync_warnings, list):
            parsed_warnings: list[dict[str, object]] = []
            for item in raw_sync_warnings:
                if isinstance(item, Mapping):
                    warn_path = str(item.get("path") or "").strip()
                    if warn_path:
                        parsed_warnings.append(dict(item))
                        if self.pending_initial_paths is not None:
                            self.pending_initial_paths.add(warn_path)
            self.pending_batch_sync_warnings = parsed_warnings

        if not batch_complete:
            self.batch_in_progress = True
            return set()

        self.batch_in_progress = False
        staged_removed = self.pending_batch_removed
        staged_updates = self.pending_batch_updates
        staged_update_chunks = self.pending_batch_update_chunks
        staged_appends = self.pending_batch_appends
        staged_sync_warnings = self.pending_batch_sync_warnings
        self.pending_batch_removed = set()
        self.pending_batch_updates = {}
        self.pending_batch_update_chunks = {}
        self.pending_batch_update_chunk_bytes = 0
        self.pending_batch_appends = []
        self.pending_batch_sync_warnings = None
        completed_initial = self.pending_initial_paths is not None
        initial_paths = self.pending_initial_paths
        self.pending_initial_paths = None

        if completed_initial:
            self.synced_task_files.clear()
            self.synced_preferences.clear()

        changed_paths: set[str] = set()
        touched_roots: set[Path] = {self.mirror_directory} if completed_initial else set()
        for relative_string in staged_removed:
            self.synced_task_files.pop(relative_string, None)
            resolved = self.resolve_mirror_entry(relative_string)
            if resolved is not None and resolved[4].is_file():
                with suppress(OSError):
                    resolved[4].unlink(missing_ok=True)
                changed_paths.add(relative_string)

        while staged_updates:
            relative_string, encoded_blob = staged_updates.popitem()
            resolved = self.resolve_mirror_entry(relative_string)
            if resolved is None:
                del encoded_blob
                continue
            compressed_bytes = base64.b64decode(encoded_blob, validate=True)
            del encoded_blob
            raw_bytes = zlib.decompress(compressed_bytes)
            del compressed_bytes
            self._commit_mirrored_update_bytes(relative_string, resolved, raw_bytes, touched_roots)
            del raw_bytes
            changed_paths.add(relative_string)

        while staged_update_chunks:
            relative_string, chunk_parts = staged_update_chunks.popitem()
            resolved = self.resolve_mirror_entry(relative_string)
            if resolved is None:
                chunk_parts.clear()
                continue
            self._commit_mirrored_chunked_update(
                relative_string, resolved, chunk_parts, touched_roots
            )
            changed_paths.add(relative_string)

        for relative_string, encoded_blob in staged_appends:
            resolved = self.resolve_mirror_entry(relative_string)
            if resolved is None:
                continue
            root_dir, _, _, _, target = resolved
            raw_bytes = zlib.decompress(base64.b64decode(encoded_blob))
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with suppress(OSError), target.open("ab") as handle:
                handle.write(raw_bytes)
            touched_roots.add(root_dir)
            changed_paths.add(relative_string)

        if completed_initial and initial_paths is not None:
            outer_initial: set[str] = set()
            inner_initial: dict[str, set[str]] = defaultdict(set)
            for path_str in initial_paths:
                if path_str.startswith(INNER_MIRROR_PREFIX):
                    rest = path_str[len(INNER_MIRROR_PREFIX) :]
                    inner_name, sep, inner_rel = rest.partition("/")
                    if sep and inner_name and inner_rel:
                        inner_initial[inner_name].add(inner_rel)
                else:
                    outer_initial.add(path_str)
            purge_unlisted_mirror_files(self.mirror_directory, outer_initial)
            known_inners = {
                session_logical_name(d): d
                for d in discover_managed_inner_session_dirs(self.mirror_directory)
            }
            for inner_name in set(inner_initial) | set(known_inners):
                resolved_inner = self.resolve_mirror_entry(
                    f"{INNER_MIRROR_PREFIX}{inner_name}/runtime/workflow.json"
                )
                inner_root = known_inners.get(inner_name) or (
                    resolved_inner[0] if resolved_inner is not None else None
                )
                if inner_root is not None and inner_root.is_dir():
                    purge_unlisted_mirror_files(inner_root, inner_initial.get(inner_name, set()))

        needs_rebase = completed_initial or any(
            path.endswith(
                (
                    "workflow.json",
                    "active_workflow.json",
                    "subworkflows.json",
                    "lineage.sqlite3",
                )
            )
            for path in changed_paths
        )
        if needs_rebase:
            for root_dir in sorted(touched_roots):
                if root_dir.is_dir():
                    rebase_relocated_session_directory(
                        root_dir,
                        output_dir=self.mirror_output_dir,
                        force=True,
                    )
        for subworkflow_name, target_root in iter_mirror_workflow_roots(self.mirror_directory):
            prefix = workflow_scope_prefix(subworkflow_name)
            if (
                completed_initial
                or f"{prefix}runtime/workflow.json" in changed_paths
                or f"{prefix}runtime/operator_pause.json" in changed_paths
                or any(path.startswith(f"{prefix}runtime/task/revision_") for path in changed_paths)
            ):
                self.synced_preferences[subworkflow_name] = read_local_workflow_preferences(
                    target_root
                )
        if staged_sync_warnings is not None:
            self._record_ssh_sync_warnings(staged_sync_warnings)
        return changed_paths

    def _commit_mirrored_update_bytes(
        self,
        relative_string: str,
        resolved: tuple[Path, str, str, str, Path],
        raw_bytes: bytes,
        touched_roots: set[Path],
    ) -> None:
        """Write one decoded non-chunked update atomically to its mirrored path."""
        root_dir, local_name, remote_name, local_rel, target = resolved
        root_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        touched_roots.add(root_dir)
        if target.name == "lineage.sqlite3":
            apply_sqlite_snapshot(target, raw_bytes)
        elif is_mirrored_workflow_record_path(local_rel):
            rewritten = rewrite_mirrored_workflow_record(
                raw_bytes,
                local_session_name=local_name,
                ssh_target=self.ssh_target,
                remote_session_name=remote_name,
                is_root=(local_rel == "runtime/workflow.json"),
            )
            write_private_bytes(target, rewritten)
        else:
            task_filename = _mirrored_task_filename(local_rel)
            if task_filename is not None:
                self.synced_task_files[relative_string] = (
                    _parse_task_stop_summary(raw_bytes)
                    if task_filename == TASK_STOP_FILENAME
                    else None
                )
            write_private_bytes(target, raw_bytes)

    def _commit_mirrored_chunked_update(
        self,
        relative_string: str,
        resolved: tuple[Path, str, str, str, Path],
        chunk_parts: list[str],
        touched_roots: set[Path],
    ) -> None:
        """Stream-decode chunked Base64/zlib payloads directly to a temp file and commit atomically."""
        root_dir, local_name, remote_name, local_rel, target = resolved
        root_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        touched_roots.add(root_dir)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".mirror-chunk-",
                dir=str(target.parent),
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                _decompress_base64_chunks_to_file(chunk_parts, handle)
            if target.name == "lineage.sqlite3":
                _apply_sqlite_snapshot_from_file(target, temp_path)
            elif is_mirrored_workflow_record_path(local_rel):
                rewritten = rewrite_mirrored_workflow_record(
                    temp_path.read_bytes(),
                    local_session_name=local_name,
                    ssh_target=self.ssh_target,
                    remote_session_name=remote_name,
                    is_root=(local_rel == "runtime/workflow.json"),
                )
                write_private_bytes(target, rewritten)
            else:
                task_filename = _mirrored_task_filename(local_rel)
                if task_filename is not None:
                    self.synced_task_files[relative_string] = (
                        _parse_task_stop_summary(temp_path.read_bytes())
                        if task_filename == TASK_STOP_FILENAME
                        else None
                    )
                replace_path(temp_path, target)
        finally:
            chunk_parts.clear()
            if temp_path is not None:
                with suppress(OSError):
                    temp_path.unlink(missing_ok=True)

    async def send_command(self, payload: Mapping[str, object]) -> bool:
        """Send one JSON control command over the active SSH stdin pipe within a bounded drain."""
        if (
            self.process is None
            or self.process.stdin is None
            or self.process.returncode is not None
        ):
            return False
        encoded = (json.dumps(dict(payload), separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self.process.stdin.write(encoded)
            async with asyncio.timeout(REMOTE_COMMAND_DRAIN_TIMEOUT_SECONDS):
                await self.process.stdin.drain()
        except TimeoutError:
            raise TimeoutError(
                f"Timed out sending SSH control command to {self.ssh_target}."
            ) from None
        return True

    async def forward_local_controls(self) -> None:
        """Forward local task revisions, `stop.json` clears, and preferences ahead of stop/resume requests.

        Called by `run_sync_loop` whenever no multi-frame `delta` batch is mid-flight. Across root,
        `subworkflows/*`, and `@inner/*` scopes, Pass 1 sends new `revision_<N>.json` files,
        fingerprinted `clear_task_stop` commands for locally removed `stop.json` files, and updated
        workflow preferences before Pass 2 consumes `.stop-request` and `.resume-request` markers.
        """
        if self.batch_in_progress:
            return
        workflow_roots = iter_mirror_workflow_roots(self.mirror_directory)
        for subworkflow_name, target_root in workflow_roots:
            prefix = workflow_scope_prefix(subworkflow_name)
            task_directory = target_root / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME
            if task_directory.is_dir():
                for candidate in sorted(task_directory.glob("revision_*.json")):
                    relative_key = f"{prefix}{candidate.relative_to(target_root).as_posix()}"
                    if relative_key in self.synced_task_files:
                        continue
                    try:
                        content_b64 = base64.b64encode(candidate.read_bytes()).decode("ascii")
                    except OSError:
                        continue
                    if not await self.send_command(
                        {
                            "cmd": "push_task_revision",
                            "subworkflow": subworkflow_name,
                            "filename": candidate.name,
                            "content_b64": content_b64,
                        }
                    ):
                        return
                    self.synced_task_files[relative_key] = None
            stop_key = (
                f"{prefix}{WorkflowConfig.RUNTIME_DIR_NAME}/{TASK_DIR_NAME}/{TASK_STOP_FILENAME}"
            )
            if (
                stop_key in self.synced_task_files
                and not (task_directory / TASK_STOP_FILENAME).is_file()
            ):
                stop_summary = self.synced_task_files[stop_key]
                clear_command: dict[str, object] = {
                    "cmd": "clear_task_stop",
                    "subworkflow": subworkflow_name,
                }
                if stop_summary is not None:
                    clear_command["cause"] = stop_summary[0]
                    clear_command["revision_number"] = stop_summary[1]
                if not await self.send_command(clear_command):
                    return
                self.synced_task_files.pop(stop_key, None)

            current_preferences = read_local_workflow_preferences(target_root)
            previous_preferences = self.synced_preferences.get(subworkflow_name)
            if previous_preferences is not None and current_preferences != previous_preferences:
                (
                    auto_resume,
                    harness_name,
                    entry_model,
                    pause_at_cost,
                    armed_for_next_resume,
                ) = current_preferences
                preference_command: dict[str, object] = {
                    "cmd": "update_workflow_preferences",
                    "subworkflow": subworkflow_name,
                    "harness": harness_name,
                    "entry_model": entry_model,
                }
                if auto_resume is not None:
                    preference_command["auto_resume_on_quota_reset"] = auto_resume
                if (pause_at_cost, armed_for_next_resume) != (
                    previous_preferences[3],
                    previous_preferences[4],
                ):
                    preference_command["has_pause_at_cost"] = True
                    preference_command["pause_at_cost_usd"] = pause_at_cost
                    preference_command["armed_for_next_resume"] = armed_for_next_resume
                if not await self.send_command(preference_command):
                    return
                self.synced_preferences[subworkflow_name] = current_preferences

        for subworkflow_name, target_root in workflow_roots:
            stop_file = WorkflowRunner.stop_request_path(target_root)
            if stop_file.is_file():
                mode: str | None
                try:
                    mode = stop_file.read_text(encoding="utf-8", errors="replace").strip().lower()
                except FileNotFoundError:
                    mode = None
                except OSError:
                    mode = "pause"
                if mode is not None:
                    if not await self.send_command(
                        {
                            "cmd": "stop_request",
                            "subworkflow": subworkflow_name,
                            "mode": "finish" if mode == "finish" else "pause",
                        }
                    ):
                        return
                    with suppress(OSError):
                        stop_file.unlink(missing_ok=True)

            resume_file = WorkflowRunner.resume_request_path(target_root)
            if resume_file.is_file():
                resume_mode: str | None
                try:
                    resume_mode = (
                        resume_file.read_text(encoding="utf-8", errors="replace").strip().lower()
                    )
                except FileNotFoundError:
                    resume_mode = None
                except OSError:
                    resume_mode = "resume"
                if resume_mode is not None:
                    if not await self.send_command(
                        {
                            "cmd": "resume_request",
                            "subworkflow": subworkflow_name,
                            "preserve_pause_at_cost": resume_mode
                            in ("resume_preserve_pause", "auto_resume"),
                        }
                    ):
                        return
                    with suppress(OSError):
                        resume_file.unlink(missing_ok=True)

            account_outbox = (
                target_root / WorkflowConfig.RUNTIME_DIR_NAME / REMOTE_ACCOUNT_CONTROL_FILENAME
            )
            if account_outbox.is_file():
                try:
                    raw_text = account_outbox.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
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
                        if not await self.send_command(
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
                            current_text = account_outbox.read_text(
                                encoding="utf-8", errors="replace"
                            )
                            if current_text == raw_text:
                                account_outbox.unlink(missing_ok=True)
                            elif current_text.startswith(raw_text):
                                trailing = current_text[len(raw_text) :]
                                if trailing.strip():
                                    write_private_bytes(
                                        account_outbox, trailing.encode("utf-8")
                                    )
                                else:
                                    account_outbox.unlink(missing_ok=True)
                    elif sent_prefix > 0:
                        remaining_lines = raw_lines[sent_prefix:]
                        with suppress(OSError):
                            current_text = account_outbox.read_text(
                                encoding="utf-8", errors="replace"
                            )
                            trailing = (
                                current_text[len(raw_text) :]
                                if current_text.startswith(raw_text)
                                else ""
                            )
                            unsent_text = "\n".join(remaining_lines) + "\n" + trailing
                            write_private_bytes(account_outbox, unsent_text.encode("utf-8"))
                if send_failed:
                    return

    async def refresh_member_panes(self, changed_paths: set[str]) -> None:
        """Schedule non-blocking sidebar pane hydration when transcripts or states change."""
        if self.mounted_workspace_id is None:
            return
        if (
            "runtime/workflow.json" not in changed_paths
            and "runtime/agent_states.json" not in changed_paths
            and not any(
                path.startswith(("runtime/harnesses/", "runtime/turn_senders/"))
                for path in changed_paths
            )
        ):
            return
        self.schedule_member_pane_sync()

    def schedule_member_pane_sync(self) -> None:
        """Coalesce background member pane hydration so large rosters never block TUI startup."""
        if self.mounted_workspace_id is None:
            return
        self.pane_sync_pending = True
        if self.pane_sync_task is None or self.pane_sync_task.done():
            self.pane_sync_task = asyncio.create_task(self.drain_member_pane_sync())
        if self.pane_focus_task is None or self.pane_focus_task.done():
            self.pane_focus_task = asyncio.create_task(self.watch_member_pane_focus())

    async def watch_member_pane_focus(self) -> None:
        """Promote or suspend `global/coordinator` when its sidebar row gains or loses focus."""
        from forersi.ui.tui.coordinator_attach import query_outer_pane_views

        prior_viewed: frozenset[str] | None = None
        while self.mounted_workspace_id is not None and self.process is not None:
            try:
                if can_subscribe_terminal_events(self.local_session_name):
                    async for envelope in subscribe_terminal_events(
                        self.local_session_name,
                        PANE_FOCUS_SUBSCRIPTIONS,
                    ):
                        if self.mounted_workspace_id is None or self.process is None:
                            return
                        if envelope.get("event") in PANE_FOCUS_EVENTS:
                            self.schedule_member_pane_sync()
                else:
                    await asyncio.sleep(0.6)
                    viewed_now, _ = await query_outer_pane_views(self.local_session_name)
                    if viewed_now != prior_viewed:
                        prior_viewed = viewed_now
                        self.schedule_member_pane_sync()
            except asyncio.CancelledError:
                raise
            except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as error:
                logger.debug(
                    "SSH mirror focus listener disconnected ({}): {}",
                    self.local_session_name,
                    error,
                )
            if self.mounted_workspace_id is not None and self.process is not None:
                await asyncio.sleep(0.5)

    async def drain_member_pane_sync(self) -> None:
        """Run serialized `synchronize_member_panes()` passes until no further refreshes are queued."""
        while self.pane_sync_pending:
            self.pane_sync_pending = False
            try:
                await self.synchronize_member_panes()
            except asyncio.CancelledError:
                raise
            except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as error:
                logger.debug(
                    "Background SSH mirror pane hydration failed ({}): {}",
                    self.ssh_target,
                    error,
                )

    async def synchronize_member_panes(self) -> None:
        """Mount on-focus SSH `coordinator_attach` (when viewed) and zero-PTY transcript panes."""
        from forersi.ui.tui.coordinator_attach import (
            build_coordinator_attach_command,
            query_outer_pane_views,
        )

        if self.mounted_workspace_id is None:
            return
        viewed_pane_ids, panes_by_key = await query_outer_pane_views(self.local_session_name)
        record = WorkflowRunner.read_workflow_session(self.mirror_directory) or {}
        workflow_state = str(record.get("state") or WorkflowState.STOPPED.value)
        session_live = workflow_state == WorkflowState.RUNNING.value
        language = read_ui_language(ui_language_path())

        def _load_mirror_roster() -> tuple[
            set[tuple[str, str]],
            list[tuple[str, str, str, str, str, int]],
        ]:
            pairs = discover_saved_members(self.mirror_directory)
            resolved_roster = resolve_external_session_member_roster(
                self.mirror_directory,
                workflow_state=workflow_state,
                session_live=session_live,
                saved_pairs=pairs,
            )
            return (pairs, resolved_roster)

        saved_pairs, roster = await asyncio.to_thread(_load_mirror_roster)
        console_environment: dict[str, str] = {
            "TERM": os.environ.get("TERM") or "xterm-256color",
        }
        if self.entry_archive_path is not None:
            console_environment["PYTHONPATH"] = str(self.entry_archive_path)
        working_directory = self.mirror_directory
        active_pane_keys: set[str] = set()

        for (
            workgroup_name,
            agent_name,
            member_state,
            model_badge,
            _transcript_path,
            tool_calls,
        ) in roster:
            pane_key = member_pane_key(workgroup_name, agent_name)
            existing_pane = panes_by_key.get(pane_key)
            existing_pane_id = existing_pane[0] if existing_pane is not None else ""
            existing_dormant = existing_pane[2] if existing_pane is not None else True
            is_live_coordinator = (
                session_live and workgroup_name == "global" and agent_name == "coordinator"
            )
            if (
                (workgroup_name, agent_name) not in saved_pairs
                and existing_pane is None
                and not is_live_coordinator
                and member_state == "retired"
            ):
                continue
            active_pane_keys.add(pane_key)
            is_pane_viewed = bool(existing_pane_id and existing_pane_id in viewed_pane_ids)
            attach_live_now = bool(is_live_coordinator and is_pane_viewed)
            hydrate_full_dormant = (not session_live) or is_pane_viewed
            transcript_signature: object = None
            if hydrate_full_dormant and not attach_live_now:
                transcript_signature = await asyncio.to_thread(
                    member_transcript_signature,
                    self.mirror_directory,
                    workgroup_name,
                    agent_name,
                    is_zh=(language == "zh"),
                )
            member_signature = (
                session_live,
                is_live_coordinator,
                attach_live_now,
                hydrate_full_dormant,
                member_state,
                model_badge,
                tool_calls if hydrate_full_dormant else None,
                language,
                transcript_signature,
            )
            server_matches_mode = existing_pane is not None and (
                existing_dormant == (not attach_live_now)
            )
            if (
                server_matches_mode
                and self.member_pane_signatures.get((workgroup_name, agent_name))
                == member_signature
            ):
                continue
            pane_tokens = {
                "forersi_group": workgroup_name,
                "forersi_group_order": workgroup_order(workgroup_name),
                "forersi_member": agent_name,
                AGENT_STATE_METADATA_KEY: member_state,
            }
            try:
                if attach_live_now:
                    await ensure_terminal_pane(
                        self.local_session_name,
                        key=pane_key,
                        working_directory=working_directory,
                        workspace_id=self.mounted_workspace_id,
                        label=f"{workgroup_name}/{agent_name}",
                        command=build_coordinator_attach_command(
                            self.mirror_directory,
                            fallback_session_name=self.remote_session_name,
                        ),
                        environment=console_environment,
                        tokens=pane_tokens,
                        dormant=False,
                    )
                    self.member_pane_signatures[workgroup_name, agent_name] = member_signature
                    continue

                await sync_dormant_member_pane(
                    self.local_session_name,
                    pane_key=pane_key,
                    working_directory=working_directory,
                    workspace_id=self.mounted_workspace_id,
                    label=f"{workgroup_name}/{agent_name}",
                    tokens=pane_tokens,
                    session_directory=self.mirror_directory,
                    workgroup_name=workgroup_name,
                    agent_name=agent_name,
                    model_label=model_badge,
                    live_headless=session_live
                    and (member_state == "running" or is_live_coordinator),
                    hydrate_full=hydrate_full_dormant,
                    tool_calls=tool_calls,
                    existing_pane_id=existing_pane_id,
                    existing_terminal_id=existing_pane[1] if existing_pane else None,
                    existing_dormant_ready=server_matches_mode and existing_pane is not None,
                )
                self.member_pane_signatures[workgroup_name, agent_name] = member_signature
            except (OSError, subprocess.CalledProcessError) as error:
                logger.debug(
                    "Skipping SSH mirror pane mount for {}/{}: {}",
                    workgroup_name,
                    agent_name,
                    error,
                )

        for managed_key, (_, terminal_id, is_dormant) in panes_by_key.items():
            if not is_dormant or managed_key in active_pane_keys:
                continue
            parsed_pair = parse_member_pane_key(managed_key)
            if parsed_pair is None or parsed_pair in saved_pairs:
                continue
            self.member_pane_signatures.pop(parsed_pair, None)
            with suppress(OSError, subprocess.CalledProcessError):
                await remove_terminal_pane(
                    self.local_session_name,
                    key=managed_key,
                    terminal_id=terminal_id,
                )

    async def run_sync_loop(self) -> None:
        """Pump incoming SSH delta frames and local controls, surfacing and retrying unexpected drops."""
        if self.process is None:
            return
        self.schedule_member_pane_sync()
        backoff_seconds = 1.5
        seen_resume_sig: tuple[int, int] | None = None
        while not self._closing:
            reader_task: asyncio.Task[dict[str, object]] | None = None
            try:
                while self.process is not None and self.process.returncode is None:
                    if reader_task is None:
                        reader_task = asyncio.create_task(
                            read_next_protocol_frame(
                                self.process,
                                ssh_target=self.ssh_target,
                                timeout_seconds=REMOTE_STREAM_IDLE_TIMEOUT_SECONDS,
                                phase="stream",
                            )
                        )
                    done, _ = await asyncio.wait({reader_task}, timeout=0.25)
                    if reader_task in done:
                        frame = reader_task.result()
                        reader_task = None
                        backoff_seconds = 1.5
                        if frame.get("type") == "delta":
                            changed = await asyncio.to_thread(
                                self.apply_delta_frame,
                                frame,
                                initial=bool(frame.get("initial", False)),
                            )
                            if changed:
                                await self.refresh_member_panes(changed)
                    if self.process is not None and self.process.returncode is None:
                        await self.forward_local_controls()
                if self._closing:
                    break
                exit_code = self.process.returncode if self.process is not None else None
                raise EOFError(
                    f"SSH stream to {self.ssh_target} closed unexpectedly"
                    + (f" (exit status {exit_code})" if exit_code is not None else "")
                )
            except (
                EOFError,
                TimeoutError,
                RuntimeError,
                OSError,
                ValueError,
                sqlite3.Error,
                zlib.error,
            ) as error:
                if self._closing:
                    break
                logger.debug("Remote SSH sync stream closed ({}): {}", self.ssh_target, error)
                self._record_ssh_disconnect_notice(str(error))
            finally:
                if reader_task is not None:
                    if not reader_task.done():
                        reader_task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await reader_task
                await self.cancel_member_pane_sync()

            await self._reset_failed_handshake()
            resume_marker = WorkflowRunner.resume_request_path(self.mirror_directory)
            waited = 0.0
            while not self._closing and waited < backoff_seconds:
                if resume_marker.is_file():
                    try:
                        st = resume_marker.stat()
                        current_sig: tuple[int, int] | None = (st.st_mtime_ns, st.st_size)
                    except OSError:
                        current_sig = None
                    if current_sig is not None and current_sig != seen_resume_sig:
                        seen_resume_sig = current_sig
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
                seen_resume_sig = None
            except (
                EOFError,
                TimeoutError,
                RuntimeError,
                OSError,
                ValueError,
                sqlite3.Error,
                zlib.error,
            ) as reconnect_err:
                if self._closing:
                    break
                self._record_ssh_disconnect_notice(str(reconnect_err))
                backoff_seconds = min(15.0, backoff_seconds * 1.8)

    def _record_ssh_sync_warnings(self, warnings: list[dict[str, object]]) -> None:
        """Persist or clear `.client-ssh-sync-warnings.json` and log once per `(path, reason)` set."""
        if not warnings:
            self._active_sync_warning_keys = ()
            self._ssh_sync_warning_marker.unlink(missing_ok=True)
            return
        warning_keys = tuple(
            sorted(
                (str(entry.get("path") or "").strip(), str(entry.get("reason") or "").strip())
                for entry in warnings
            )
        )
        if (
            warning_keys == self._active_sync_warning_keys
            and self._ssh_sync_warning_marker.is_file()
        ):
            return
        self._active_sync_warning_keys = warning_keys
        summary_parts = [format_ssh_sync_warning_entry(entry) for entry in warnings[:4]]
        if len(warnings) > 4:
            summary_parts.append(f"+{len(warnings) - 4} more")
        logger.warning(
            "Remote SSH mirror skipped oversized file(s) on {} ({}): {}",
            self.ssh_target,
            self.remote_session_name,
            ", ".join(summary_parts),
        )
        payload = json.dumps(
            {
                "ssh_target": self.ssh_target,
                "remote_session": self.remote_session_name,
                "warnings": warnings,
            },
            ensure_ascii=False,
        )
        with suppress(OSError):
            self._ssh_sync_warning_marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_bytes(self._ssh_sync_warning_marker, (payload + "\n").encode("utf-8"))

    def _record_ssh_disconnect_notice(self, error_text: str) -> None:
        """Persist a local transient `.client-ssh-error` marker without mutating mirrored `workflow.json`."""
        payload = json.dumps(
            {
                "ssh_target": self.ssh_target,
                "remote_session": self.remote_session_name,
                "error": error_text.strip() or f"Lost SSH stream to {self.ssh_target}.",
            },
            ensure_ascii=False,
        )
        with suppress(OSError):
            self._ssh_error_marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_bytes(self._ssh_error_marker, (payload + "\n").encode("utf-8"))

    async def _reset_failed_handshake(self) -> None:
        """Clear pending batch buffers and terminate an active SSH process without marking `_closing`."""
        self.pending_initial_paths = None
        self.pending_batch_updates.clear()
        self.pending_batch_update_chunks.clear()
        self.pending_batch_update_chunk_bytes = 0
        self.pending_batch_appends.clear()
        self.pending_batch_removed.clear()
        self.pending_batch_sync_warnings = None
        self.batch_in_progress = False
        await self.cancel_member_pane_sync()
        if self.process is None:
            return
        active_process, self.process = self.process, None
        if active_process.returncode is None:
            with suppress(OSError, RuntimeError, TimeoutError):
                if active_process.stdin is not None:
                    active_process.stdin.write(b'{"cmd":"quit"}\n')
                    async with asyncio.timeout(1.0):
                        await active_process.stdin.drain()
                    active_process.stdin.close()
            try:
                await asyncio.wait_for(active_process.wait(), timeout=1.0)
            except TimeoutError:
                await terminate_subprocess_cleanly(active_process)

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
        self._active_sync_warning_keys = ()
        self._ssh_error_marker.unlink(missing_ok=True)
        self._ssh_sync_warning_marker.unlink(missing_ok=True)
        await self._reset_failed_handshake()


def format_ssh_sync_warning_entry(entry: Mapping[str, object]) -> str:
    """Format one skipped-file warning with ceiling 0.1 MiB rounding so displayed size exceeds limit."""
    path = str(entry.get("path") or "?").strip() or "?"
    raw_size = entry.get("size_bytes")
    raw_limit = entry.get("limit_bytes")
    if (
        isinstance(raw_size, int)
        and not isinstance(raw_size, bool)
        and isinstance(raw_limit, int)
        and not isinstance(raw_limit, bool)
        and raw_limit > 0
    ):
        limit_mib = raw_limit / 1_048_576
        limit_label = f"{limit_mib:.0f}" if raw_limit % 1_048_576 == 0 else f"{limit_mib:.1f}"
        size_tenths = (raw_size * 10 + 1_048_575) // 1_048_576
        if raw_size > raw_limit:
            size_tenths = max(size_tenths, round(limit_mib * 10) + 1)
        return f"{path} ({size_tenths / 10:.1f} MiB > {limit_label} MiB)"
    return path


class _BytesWriter(Protocol):
    """Minimal writable binary sink accepted by `_decompress_base64_chunks_to_file`."""

    def write(self, data: bytes, /) -> int: ...


def _decompress_base64_chunks_to_file(chunk_parts: list[str], handle: _BytesWriter) -> None:
    """Incrementally Base64-decode and zlib-decompress `chunk_parts` into `handle`, freeing each chunk."""
    decompressor = zlib.decompressobj()
    carry = ""
    for index in range(len(chunk_parts)):
        part = chunk_parts[index]
        chunk_parts[index] = ""
        if not part:
            continue
        buf = carry + part if carry else part
        usable = len(buf) - (len(buf) % 4)
        if usable:
            compressed = base64.b64decode(buf[:usable], validate=True)
            carry = buf[usable:]
            if compressed:
                decompressed = decompressor.decompress(compressed)
                if decompressed:
                    handle.write(decompressed)
        else:
            carry = buf
    if carry:
        compressed = base64.b64decode(carry, validate=True)
        if compressed:
            decompressed = decompressor.decompress(compressed)
            if decompressed:
                handle.write(decompressed)
    tail = decompressor.flush()
    if tail:
        handle.write(tail)
    if not decompressor.eof or decompressor.unused_data:
        raise zlib.error("Incomplete or trailing compressed sync payload")


def prune_stale_remote_mirrors(
    *,
    keep_directory: Path | None = None,
    max_mirrors: int = MAX_CACHED_REMOTE_MIRRORS,
    max_age_seconds: int = REMOTE_MIRROR_MAX_AGE_SECONDS,
) -> None:
    """Enforce count and age bounds on `<user-state-dir>/remote_sessions/` mirror caches."""
    mirrors_root = user_state_dir() / "remote_sessions"
    if not mirrors_root.is_dir():
        return
    resolved_keep = keep_directory.resolve() if keep_directory is not None else None
    candidates: list[tuple[float, Path]] = []
    for host_directory in mirrors_root.iterdir():
        if not host_directory.is_dir():
            continue
        for session_directory in host_directory.iterdir():
            if session_directory.is_dir():
                with suppress(OSError):
                    resolved = session_directory.resolve()
                    candidates.append((resolved.stat().st_mtime, resolved))

    candidates.sort(key=lambda pair: pair[0], reverse=True)
    cutoff_epoch = time.time() - max_age_seconds
    for index, (mtime, directory) in enumerate(candidates):
        if directory != resolved_keep and (index >= max_mirrors or mtime < cutoff_epoch):
            unbind_session_storage(directory.name, directory.parent)
            remove_directory_tree(directory, ignore_errors=True)
            parent = directory.parent
            with suppress(OSError):
                if parent.is_dir() and not any(parent.iterdir()):
                    shutil.rmtree(parent, ignore_errors=True)


_REMOTE_PYTHON_MISSING_MARKER = "FORERSI_REMOTE_PYTHON_MISSING:"
_OPENSSH_TRANSPORT_ERROR_EXIT_CODE = 255
_POSIX_COMMAND_NOT_FOUND_EXIT_CODE = 127
# Windows `cmd.exe` and the Microsoft Store app-execution alias exit with 9009 when a
# command is missing; POSIX `ssh` clients expose only the low 8 bits (`9009 & 0xFF == 49`).
_WINDOWS_MISSING_PYTHON_EXIT_CODES: frozenset[int] = frozenset({9009, 9009 & 0xFF})
_SSH_FATAL_ERROR_PATTERNS: tuple[str, ...] = (
    "permission denied",
    "connection refused",
    "could not resolve hostname",
    "name or service not known",
    "nodename nor servname",
    "host key verification failed",
    "remote host identification has changed",
    "operation timed out",
    "connection timed out",
    "no route to host",
    "network is unreachable",
    "connection reset by peer",
    "kex_exchange_identification",
    "timed out after",
    "broken pipe",
)
_WINDOWS_MISSING_PYTHON_PATTERNS: tuple[str, ...] = (
    "is not recognized as an internal or external command",
    "the term 'python3' is not recognized",
    "the term 'python' is not recognized",
    "the term 'py' is not recognized",
    "the term 'sh' is not recognized",
    "commandnotfoundexception",
    "cmdlet",
    "applet de commande",
    "python was not found",
    "microsoft store",
    "windowsapps",
)
_POSIX_MISSING_OR_OLD_PYTHON_PATTERNS: tuple[str, ...] = (
    "command not found",
    "unknown command",
    ": not found",
    "no such file or directory",
    "syntaxerror",
    "future feature annotations is not defined",
)


class _RemoteConnectionClosedError(RuntimeError):
    """Raised when an SSH responder process closes stdout before sending a protocol frame."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        stderr_text: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr_text = stderr_text


def _encode_remote_payload(payload: Mapping[str, object]) -> str:
    """Serialize `payload` into a shell-metacharacter-free Base64 JSON token."""
    return base64.b64encode(
        json.dumps(dict(payload), separators=(",", ":")).encode("utf-8")
    ).decode("ascii")


_POWERSHELL_QUOTED_CALL_ERROR_PATTERNS: tuple[str, ...] = (
    "unexpected token",
    "parsererror",
    "at line:1 char:",
    "in expression or statement",
    "you must provide a value expression",
)


def _is_windows_powershell_quoted_command_error(error: Exception) -> bool:
    """Return `True` when a remote PowerShell rejected a quoted executable path lacking `& `."""
    lowered = str(error).lower()
    return any(pattern in lowered for pattern in _POWERSHELL_QUOTED_CALL_ERROR_PATTERNS)


def remote_python_shell_command(
    payload: Mapping[str, object],
    *,
    python_executable: str = "python3",
    python_args: Sequence[str] = (),
    use_powershell_call: bool = False,
) -> str:
    """Build a compact `<250`-char SSH command reading compressed `remote_responder.py` from stdin."""
    config_b64 = _encode_remote_payload(payload)
    bootstrap = (
        "import base64,sys,zlib;"
        "exec(compile(zlib.decompress(base64.b64decode(sys.stdin.buffer.readline())),"
        "'remote_responder.py','exec'),{'__name__':'__main__'})"
    )
    quoted_python = (
        f'"{python_executable}"'
        if (
            any(char.isspace() for char in python_executable)
            and not python_executable.startswith('"')
        )
        else python_executable
    )
    prefix_tokens = " ".join((quoted_python, *python_args))
    if use_powershell_call and quoted_python.startswith('"'):
        prefix_tokens = f"& {prefix_tokens}"
    return f'{prefix_tokens} -u -c "{bootstrap}" {config_b64}'


def _remote_posix_discovery_shell_command(payload: Mapping[str, object]) -> str:
    """Build a login-shell-agnostic `sh -c '...'` probe locating Python 3.8+ across user dirs.

    Contains zero single quotes and zero `!` characters so POSIX (`sh`/`bash`/`zsh`/`dash`),
    `fish`, and `csh`/`tcsh` login shells pass the probe verbatim to `/bin/sh`. Every probe
    redirects `</dev/null` so the compressed `remote_responder.py` payload stays intact on stdin.
    """
    config_b64 = _encode_remote_payload(payload)
    bootstrap_escaped = (
        "import base64,sys,zlib;"
        "exec(compile(zlib.decompress(base64.b64decode(sys.stdin.buffer.readline())),"
        '\\"remote_responder.py\\",\\"exec\\"),{\\"__name__\\":\\"__main__\\"})'
    )
    script = (
        'PATH="$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"; '
        'fp=""; '
        "f=$(command -v forersi 2>/dev/null || true); "
        'if [ -n "$f" ] && [ -r "$f" ]; then '
        'IFS= read -r h <"$f" 2>/dev/null || h=""; '
        'case "$h" in "#"*"python"*) '
        "h=${h#??}; set -- $h; "
        'if [ "$1" = "/usr/bin/env" ] || [ "$1" = "env" ]; then '
        "shift; "
        'while [ "$#" -gt 0 ]; do '
        'case "$1" in -*|*=*) shift ;; *) fp="$1"; break ;; esac; '
        "done; "
        'else fp="$1"; fi ;; esac; fi; '
        'p=""; '
        'for c in "$fp" '
        '"${UV_TOOL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/uv/tools}/forersi/bin/python" '
        '"${UV_TOOL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/uv/tools}/forersi/bin/python3" '
        '"$HOME/.local/bin/python3" '
        '"$HOME/.pyenv/shims/python3" '
        '"$HOME/miniconda3/bin/python3" '
        '"$HOME/miniforge3/bin/python3" '
        '"$HOME/mambaforge/bin/python3" '
        '"$HOME/anaconda3/bin/python3" '
        '"/opt/miniconda3/bin/python3" '
        '"/opt/conda/bin/python3" '
        '"/opt/homebrew/bin/python3" '
        '"/usr/local/bin/python3" '
        '"${UV_PYTHON_INSTALL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/uv/python}"/*/bin/python3 '
        "python3 python; do "
        'if [ -n "$c" ] && command -v "$c" >/dev/null 2>&1 '
        '&& "$c" -c "import sys;sys.exit(0 if sys.version_info>=(3,8) else 1)" '
        "</dev/null >/dev/null 2>&1; then "
        'p="$c"; break; fi; done; '
        'if [ -z "$p" ] && command -v uv >/dev/null 2>&1; then '
        'c=$(uv python find ">=3.8" </dev/null 2>/dev/null || true); '
        'if [ -n "$c" ] && [ -x "$c" ]; then p="$c"; fi; fi; '
        'if [ -z "$p" ]; then '
        f'echo "{_REMOTE_PYTHON_MISSING_MARKER}PATH=$PATH" >&2; exit 127; fi; '
        f'exec "$p" -u -c "{bootstrap_escaped}" {config_b64}'
    )
    return f"sh -c '{script}'"


def _classify_remote_launch_failure(
    error: Exception,
) -> Literal["fatal", "posix_missing", "windows_missing", "posix_exhausted", "empty_close"]:
    """Classify a remote handshake failure using exit code and stderr without swallowing real errors."""
    message = str(error)
    if _REMOTE_PYTHON_MISSING_MARKER in message:
        return "posix_exhausted"
    returncode = error.returncode if isinstance(error, _RemoteConnectionClosedError) else None
    stderr_text = error.stderr_text if isinstance(error, _RemoteConnectionClosedError) else message
    lowered = message.lower()
    if "traceback (most recent call last):" in lowered and "syntaxerror" not in lowered:
        return "fatal"
    if returncode == _OPENSSH_TRANSPORT_ERROR_EXIT_CODE:
        return "fatal"
    if any(pattern in lowered for pattern in _SSH_FATAL_ERROR_PATTERNS):
        return "fatal"
    if returncode in _WINDOWS_MISSING_PYTHON_EXIT_CODES or any(
        pattern in lowered for pattern in _WINDOWS_MISSING_PYTHON_PATTERNS
    ):
        return "windows_missing"
    if returncode == _POSIX_COMMAND_NOT_FOUND_EXIT_CODE or any(
        pattern in lowered for pattern in _POSIX_MISSING_OR_OLD_PYTHON_PATTERNS
    ):
        return "posix_missing"
    if not stderr_text.strip() and message.rstrip().endswith("closed unexpectedly"):
        return "empty_close"
    return "fatal"


def _missing_remote_python_error(ssh_target: str, *, detail: str) -> RuntimeError:
    """Build an actionable diagnostic when no Python 3.8+ interpreter is reachable over SSH."""
    cleaned_detail = detail.strip()
    suffix = f" ({cleaned_detail})" if cleaned_detail else ""
    return RuntimeError(
        f"Could not find Python 3.8+ on remote host {ssh_target} via non-interactive SSH "
        f"(checked default PATH, ~/.local/bin, uv tool/python directories, conda, pyenv, and "
        f"Homebrew){suffix}. Set FORERSI_SSH_PYTHON=/path/to/python3 locally or install Python "
        f"3.8+ on {ssh_target}."
    )


async def _spawn_and_handshake_remote_command(
    ssh_target: str,
    remote_command: str,
    *,
    responder_line: bytes,
    close_stdin: bool,
) -> tuple[asyncio.subprocess.Process, dict[str, object]]:
    """Spawn one SSH transport running `remote_command` and await its first `FORERSI_SYNC:` frame."""
    process = await asyncio.create_subprocess_exec(
        *build_ssh_invocation(ssh_target),
        remote_command,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + REMOTE_HANDSHAKE_TIMEOUT_SECONDS
        assert process.stdin is not None
        try:
            process.stdin.write(responder_line)
            async with asyncio.timeout(max(0.1, deadline - time.monotonic())):
                await process.stdin.drain()
        except TimeoutError:
            raise TimeoutError(
                f"SSH handshake write to {ssh_target} timed out after "
                f"{REMOTE_HANDSHAKE_TIMEOUT_SECONDS:.0f}s."
            ) from None
        except OSError:
            pass
        if close_stdin:
            with suppress(OSError):
                process.stdin.close()
        remaining = max(0.1, deadline - time.monotonic())
        frame = await read_next_protocol_frame(
            process,
            ssh_target=ssh_target,
            timeout_seconds=remaining,
        )
        return process, frame
    except BaseException:
        await _cleanup_failed_remote_process(process)
        raise


async def _cleanup_failed_remote_process(process: asyncio.subprocess.Process) -> None:
    """Terminate an SSH subprocess whose startup handshake failed or was cancelled."""
    if process.returncode is None:
        with suppress(OSError, RuntimeError):
            if process.stdin is not None:
                process.stdin.close()
    try:
        await asyncio.wait_for(process.wait(), timeout=1.0)
    except TimeoutError:
        await terminate_subprocess_cleanly(process)


async def _open_remote_responder_handshake(
    ssh_target: str,
    payload: Mapping[str, object],
    *,
    close_stdin: bool,
    prefer_posix_discovery: bool = False,
) -> tuple[asyncio.subprocess.Process, dict[str, object], bool]:
    """Open `remote_responder.py` over SSH with POSIX user-dir and Windows Python discovery.

    Discovery flow:
        FORERSI_SSH_PYTHON set --> single direct attempt (no fallback)
        default:
            try `python3` (or POSIX discovery directly on reconnect)
              +-- SSH transport or Python traceback (non-SyntaxError) --> raise immediately
              +-- POSIX missing/old Python --> `sh -c` user-dir & uv/forersi discovery
              +-- Windows missing/Store stub --> `python` -> `py -3`
    """
    responder_line = encode_remote_responder_stdin_line()
    if configured := os.environ.get("FORERSI_SSH_PYTHON", "").strip():
        needs_quote = any(char.isspace() for char in configured) or configured.startswith('"')
        try:
            process, frame = await _spawn_and_handshake_remote_command(
                ssh_target,
                remote_python_shell_command(payload, python_executable=configured),
                responder_line=responder_line,
                close_stdin=close_stdin,
            )
            return process, frame, False
        except (RuntimeError, ValueError) as configured_error:
            if not needs_quote or not _is_windows_powershell_quoted_command_error(configured_error):
                raise
            process, frame = await _spawn_and_handshake_remote_command(
                ssh_target,
                remote_python_shell_command(
                    payload,
                    python_executable=configured,
                    use_powershell_call=True,
                ),
                responder_line=responder_line,
                close_stdin=close_stdin,
            )
            return process, frame, False

    async def _try_windows_fallbacks(
        initial_error: Exception,
    ) -> tuple[asyncio.subprocess.Process, dict[str, object], bool]:
        last_win_error: Exception = initial_error
        for executable, extra_args in (("python", ()), ("py", ("-3",))):
            try:
                proc, first = await _spawn_and_handshake_remote_command(
                    ssh_target,
                    remote_python_shell_command(
                        payload,
                        python_executable=executable,
                        python_args=extra_args,
                    ),
                    responder_line=responder_line,
                    close_stdin=close_stdin,
                )
                return proc, first, False
            except (RuntimeError, TimeoutError, ValueError) as win_error:
                win_kind = _classify_remote_launch_failure(win_error)
                if win_kind == "fatal":
                    raise
                last_win_error = win_error
        raise _missing_remote_python_error(
            ssh_target, detail=str(last_win_error)
        ) from last_win_error

    if prefer_posix_discovery:
        try:
            process, frame = await _spawn_and_handshake_remote_command(
                ssh_target,
                _remote_posix_discovery_shell_command(payload),
                responder_line=responder_line,
                close_stdin=close_stdin,
            )
            return process, frame, True
        except (RuntimeError, TimeoutError, ValueError) as error:
            kind = _classify_remote_launch_failure(error)
            if kind == "posix_exhausted":
                raise _missing_remote_python_error(ssh_target, detail=str(error)) from error
            if kind == "windows_missing":
                return await _try_windows_fallbacks(error)
            raise

    try:
        process, frame = await _spawn_and_handshake_remote_command(
            ssh_target,
            remote_python_shell_command(payload, python_executable="python3"),
            responder_line=responder_line,
            close_stdin=close_stdin,
        )
        return process, frame, False
    except (RuntimeError, TimeoutError, ValueError) as primary_error:
        primary_kind = _classify_remote_launch_failure(primary_error)
        if primary_kind == "fatal":
            raise
        if primary_kind == "windows_missing":
            return await _try_windows_fallbacks(primary_error)

    try:
        process, frame = await _spawn_and_handshake_remote_command(
            ssh_target,
            _remote_posix_discovery_shell_command(payload),
            responder_line=responder_line,
            close_stdin=close_stdin,
        )
        return process, frame, True
    except (RuntimeError, TimeoutError, ValueError) as posix_error:
        posix_kind = _classify_remote_launch_failure(posix_error)
        if posix_kind == "posix_exhausted":
            raise _missing_remote_python_error(ssh_target, detail=str(posix_error)) from posix_error
        if posix_kind == "windows_missing":
            return await _try_windows_fallbacks(posix_error)
        raise


async def run_oneshot_remote_query(
    ssh_target: str, payload: Mapping[str, object]
) -> dict[str, object]:
    """Run one non-streaming remote SSH query and return its parsed `FORERSI_SYNC:` JSON frame.

    Query flow:
        open SSH responder handshake (`python3` -> POSIX user-dir discovery or Windows fallback)
          --> read first `FORERSI_SYNC:` frame --> await process exit --> raise on `error` frame
    """
    process, frame, _ = await _open_remote_responder_handshake(
        ssh_target,
        payload,
        close_stdin=True,
    )
    try:
        try:
            await asyncio.wait_for(process.wait(), timeout=2.0)
        except TimeoutError:
            await terminate_subprocess_cleanly(process)
    except BaseException:
        await terminate_subprocess_cleanly(process)
        raise
    if frame.get("type") == "error":
        raise RuntimeError(str(frame.get("message") or f"Remote query to {ssh_target} failed."))
    return frame


async def read_next_protocol_frame(
    process: asyncio.subprocess.Process,
    *,
    ssh_target: str,
    timeout_seconds: float | None = None,
    phase: str = "handshake",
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
                    f"SSH {phase} with {ssh_target} timed out after {timeout_seconds:.0f}s."
                )
            try:
                raw_line = await asyncio.wait_for(read_coro, timeout=remaining)
            except TimeoutError:
                raise TimeoutError(
                    f"SSH {phase} with {ssh_target} timed out after {timeout_seconds:.0f}s."
                ) from None
        else:
            raw_line = await read_coro
        if not raw_line or not raw_line.endswith(b"\n"):
            stderr_text = ""
            if process.stderr is not None:
                with suppress(OSError, TimeoutError):
                    stderr_bytes = await asyncio.wait_for(process.stderr.read(), timeout=1.0)
                    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
            returncode = process.returncode
            if returncode is None:
                with suppress(OSError, TimeoutError):
                    returncode = await asyncio.wait_for(process.wait(), timeout=1.0)
            detail = f": {stderr_text}" if stderr_text else ""
            raise _RemoteConnectionClosedError(
                f"SSH connection to {ssh_target} closed unexpectedly{detail}",
                returncode=returncode,
                stderr_text=stderr_text,
            )
        prefix_offset = raw_line.find(prefix_bytes)
        if prefix_offset == -1:
            continue
        json_slice = (
            raw_line[prefix_offset + len(prefix_bytes) :].decode("utf-8", errors="replace").strip()
        )
        parsed = json.loads(json_slice)
        if isinstance(parsed, dict):
            return parsed


async def terminate_subprocess_cleanly(process: asyncio.subprocess.Process) -> None:
    """Escalate `terminate()` -> `kill()` so a lingering SSH subprocess never leaks."""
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


def local_mirror_identity(ssh_target: str, remote_session_name: str) -> tuple[str, Path]:
    """Derive a collision-free `(local_session_name, mirror_output_dir)` pair for an SSH session."""
    clean_host = HOST_SLUG_PATTERN.sub("-", ssh_target.strip()).strip("-") or "remote"
    digest = hashlib.sha256(ssh_target.encode("utf-8")).hexdigest()[:6]
    host_slug = f"{clean_host[:24]}-{digest}"
    return (
        f"ssh-{host_slug}-{remote_session_name}",
        user_state_dir() / "remote_sessions" / host_slug,
    )


def build_ssh_invocation(ssh_target: str) -> list[str]:
    """Build the OpenSSH command prefix (or `FORERSI_SSH_COMMAND` test transport override)."""
    if override := os.environ.get("FORERSI_SSH_COMMAND", "").strip():
        parts = [
            token.strip('"') if os.name == "nt" else token
            for token in shlex.split(override, posix=(os.name != "nt"))
        ]
        return [*parts, ssh_target]
    return ["ssh", "-T", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", ssh_target]


def encode_remote_responder_stdin_line() -> bytes:
    """Compress `remote_responder.py` as a single newline-terminated Base64 stdin bootstrap line."""
    return base64.b64encode(zlib.compress(REMOTE_RESPONDER_FILE.read_bytes(), level=6)) + b"\n"


def read_local_workflow_preferences(
    workflow_directory: Path,
) -> tuple[bool | None, str | None, str | None, float | None, bool]:
    """Read `(auto_resume, harness, entry_model, pause_at_cost_usd, armed_for_next_resume)`."""
    from forersi.workflow_runtimes.runtime.workflow_runner import read_operator_pause_state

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
    return (
        auto_resume,
        harness_name,
        entry_model,
        operator_pause.pause_at_cost_usd,
        operator_pause.armed_for_next_resume,
    )


def workflow_scope_prefix(scope: str) -> str:
    """Return mirrored delta key prefix for root (`''`), `subworkflows/<name>/`, or `@inner/<name>/`."""
    if not scope:
        return ""
    return f"{scope}/" if scope.startswith(INNER_MIRROR_PREFIX) else f"subworkflows/{scope}/"


def iter_mirror_workflow_roots(mirror_directory: Path) -> list[tuple[str, Path]]:
    """Return root, `subworkflows/*`, and mirrored `@inner/*` workflow roots for control routing."""
    roots: list[tuple[str, Path]] = [("", mirror_directory)]
    subworkflows_root = mirror_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    if subworkflows_root.is_dir():
        with suppress(OSError):
            for child in sorted(subworkflows_root.iterdir()):
                if child.is_dir():
                    roots.append((child.name, child))
    for inner_root in discover_managed_inner_session_dirs(mirror_directory):
        inner_scope = f"{INNER_MIRROR_PREFIX}{session_logical_name(inner_root)}"
        roots.append((inner_scope, inner_root))
        inner_sub_root = inner_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        if inner_sub_root.is_dir():
            with suppress(OSError):
                for child in sorted(inner_sub_root.iterdir()):
                    if child.is_dir():
                        roots.append((f"{inner_scope}/subworkflows/{child.name}", child))
    return roots


def _mirrored_task_filename(relative_posix: str) -> str | None:
    """Return the tracked `runtime/task/` filename (`revision_<N>.json` or `stop.json`), or `None`."""
    parts = Path(relative_posix).parts
    if len(parts) == 3 and parts[:2] == (WorkflowConfig.RUNTIME_DIR_NAME, TASK_DIR_NAME):
        file_name = parts[2]
    elif (
        len(parts) == 5
        and parts[0] == WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        and parts[2:4] == (WorkflowConfig.RUNTIME_DIR_NAME, TASK_DIR_NAME)
    ):
        file_name = parts[4]
    else:
        return None
    if file_name == TASK_STOP_FILENAME or (
        file_name.startswith("revision_") and file_name.endswith(".json")
    ):
        return file_name
    return None


def _parse_task_stop_summary(raw_bytes: bytes) -> tuple[str, int] | None:
    """Extract `(cause, revision_number)` from raw `runtime/task/stop.json` bytes when valid."""
    with suppress(UnicodeError, json.JSONDecodeError):
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(parsed, dict):
            cause = parsed.get("cause")
            revision_number = parsed.get("revision_number")
            if (
                isinstance(cause, str)
                and cause
                and isinstance(revision_number, int)
                and not isinstance(revision_number, bool)
            ):
                return (cause, revision_number)
    return None


def is_local_viewer_transient_path(relative_parts: tuple[str, ...]) -> bool:
    """Return `True` for local viewer runtime markers across root and `subworkflows/*`."""
    if len(relative_parts) == 2 and relative_parts[0] == "runtime":
        return relative_parts[1] in LOCAL_VIEWER_TRANSIENT_RUNTIME_FILES
    return (
        len(relative_parts) == 4
        and relative_parts[0] == "subworkflows"
        and relative_parts[2] == "runtime"
        and relative_parts[3] in LOCAL_VIEWER_TRANSIENT_RUNTIME_FILES
    )


def purge_unlisted_mirror_files(mirror_directory: Path, expected_relative_paths: set[str]) -> None:
    """Delete stale cached mirror files absent from an `initial=True` remote snapshot."""
    if not mirror_directory.is_dir():
        return
    keep_sqlite_companions = {
        f"{path}{suffix}"
        for path in expected_relative_paths
        if path.endswith("/lineage.sqlite3") or path == "explorations/lineage.sqlite3"
        for suffix in ("-wal", "-shm")
    }
    for walk_root, _, file_names in os.walk(mirror_directory, topdown=False):
        root_path = Path(walk_root)
        relative_root = root_path.relative_to(mirror_directory)
        if len(relative_root.parts) >= 2 and relative_root.parts[:2] == ("runtime", ".chart_cache"):
            continue
        for file_name in file_names:
            relative_path = (relative_root / file_name) if relative_root.parts else Path(file_name)
            if is_local_viewer_transient_path(relative_path.parts):
                continue
            relative_posix = relative_path.as_posix()
            if (
                relative_posix not in expected_relative_paths
                and relative_posix not in keep_sqlite_companions
            ):
                with suppress(OSError):
                    (root_path / file_name).unlink(missing_ok=True)
        if root_path != mirror_directory:
            with suppress(OSError):
                if not any(root_path.iterdir()):
                    root_path.rmdir()


def resolve_safe_mirror_path(mirror_directory: Path, relative_posix: str) -> Path | None:
    """Validate `relative_posix` stays strictly inside `mirror_directory` without traversal."""
    relative_path = Path(relative_posix)
    if not relative_posix or relative_path.is_absolute() or ".." in relative_path.parts:
        return None
    candidate = (mirror_directory / relative_path).resolve()
    return candidate if candidate.is_relative_to(mirror_directory) else None


def _apply_sqlite_snapshot_from_file(destination: Path, source_temp_path: Path) -> None:
    """Apply a staged SQLite file at `source_temp_path` onto `destination` via replace or online backup."""
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not destination.is_file():
        replace_path(source_temp_path, destination)
        return
    with (
        closing(sqlite3.connect(source_temp_path, timeout=10.0)) as source_connection,
        closing(sqlite3.connect(destination, timeout=15.0)) as target_connection,
    ):
        source_connection.backup(target_connection)


def apply_sqlite_snapshot(destination: Path, raw_sqlite_bytes: bytes) -> None:
    """Update `destination` SQLite DB in place via SQLite online backup (safe on open Windows handles)."""
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=".lineage-sync-", suffix=".sqlite3", dir=str(destination.parent), delete=False
    ) as handle:
        handle.write(raw_sqlite_bytes)
        temp_path = Path(handle.name)
    try:
        _apply_sqlite_snapshot_from_file(destination, temp_path)
    finally:
        with suppress(OSError):
            temp_path.unlink(missing_ok=True)


def is_mirrored_workflow_record_path(relative_posix: str) -> bool:
    """Return `True` for root `runtime/workflow.json` and nested `subworkflows/*/runtime/workflow.json`."""
    parts = Path(relative_posix).parts
    return parts == ("runtime", "workflow.json") or (
        len(parts) == 4 and parts[0] == "subworkflows" and parts[2:] == ("runtime", "workflow.json")
    )


def rewrite_mirrored_workflow_record(
    raw_bytes: bytes,
    *,
    local_session_name: str,
    ssh_target: str,
    remote_session_name: str,
    is_root: bool = True,
) -> bytes:
    """Strip foreign host PIDs and bind `remote_ssh_target` + `standby_live` for local TUI routing."""
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        return raw_bytes
    if not isinstance(payload, dict):
        return raw_bytes
    for process_key in (
        "pid",
        "process_created_at",
        "standby_pid",
        "standby_created_at",
        "python_executable",
    ):
        payload.pop(process_key, None)
    payload["remote_ssh_target"] = ssh_target
    if is_root:
        payload["session_name"] = local_session_name
        payload["remote_session_name"] = remote_session_name
    elif isinstance(payload.get("session_name"), str) and payload["session_name"]:
        payload.setdefault("remote_session_name", payload["session_name"])
    remote_standby = bool(payload.pop("remote_standby_live", False))
    state = str(payload.get("state") or "")
    payload["standby_live"] = remote_standby or state in (
        "stopped",
        "completed",
        "failed",
        "interrupted",
    )
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
