# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Local mirror filesystem, path containment, atomic delta materialization, and cache pruning.

Leaf module of the `remote_mirror` package (zero imports from sibling mirror modules). Owns
`MirrorDeltaStore` — the sole holder of multi-frame delta staging buffers, sync-warning
deduplication markers, and disconnect markers — plus collision-free mirror identity, traversal
containment, streaming Base64/zlib chunk decoding, WAL-safe SQLite online backup, workflow record
rewriting, stale-file purging, and bounded `<user-state-dir>/remote_sessions/` cache pruning.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import time
import zlib
from collections import defaultdict
from collections.abc import Mapping
from contextlib import closing, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from loguru import logger

from forersi.config import WorkflowConfig, user_state_dir
from forersi.sessions.location import (
    discover_managed_inner_session_dirs,
    session_logical_name,
)
from forersi.sessions.manager import unbind_session_storage
from forersi.sessions.portability.relocation import rebase_relocated_session_directory
from forersi.sessions.remote_responder import INNER_MIRROR_PREFIX
from forersi.utils.paths import remove_directory_tree, replace_path, write_private_bytes
from forersi.workflow_runtimes.exploration_pool.task_state import TASK_DIR_NAME, TASK_STOP_FILENAME

__all__ = [
    "AppliedDeltaBatch",
    "MirrorDeltaStore",
    "TaskStopSummary",
    "format_ssh_sync_warning_entry",
    "iter_mirror_workflow_roots",
    "local_mirror_identity",
    "prune_stale_remote_mirrors",
    "workflow_scope_prefix",
]

_HOST_SLUG_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_CACHED_REMOTE_MIRRORS = 16
_REMOTE_MIRROR_MAX_AGE_SECONDS = 7 * 86_400
_MAX_PENDING_BATCH_CHUNK_BYTES = 268_435_456
_LOCAL_VIEWER_TRANSIENT_RUNTIME_FILES: frozenset[str] = frozenset(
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


@dataclass(frozen=True, slots=True)
class _MirroredEntry:
    """Resolved containment-checked local target for a single mirrored protocol path."""

    root_dir: Path
    local_session_name: str
    remote_session_name: str
    local_rel: str
    target: Path


@dataclass(frozen=True, slots=True)
class TaskStopSummary:
    """Fingerprint `(cause, revision_number)` of a mirrored `runtime/task/stop.json` file."""

    cause: str
    revision_number: int


@dataclass(frozen=True, slots=True)
class AppliedDeltaBatch:
    """Committed summary returned when a `batch_complete=True` delta frame finishes materializing."""

    changed_paths: frozenset[str]
    completed_initial: bool
    removed_paths: frozenset[str]
    committed_task_files: Mapping[str, TaskStopSummary | None]


class MirrorDeltaStore:
    """Stage multi-frame SSH `delta` payloads and materialize them atomically onto disk.

    Owns all pending batch buffers and transient `.client-ssh-error` /
    `.client-ssh-sync-warnings.json` markers for one `(ssh_target, remote_session_name)` mirror.

    Materialization flow:
        apply_delta_frame(frame, initial=...)
            +-- stage `removed`, `updates`, bounded `update_chunks`, `appends`, `sync_warnings`
            +-- `batch_complete == False` --> keep `batch_in_progress = True` --> return `None`
            +-- `batch_complete == True`
                    --> unlink removed --> write non-chunked & streamed chunked updates (SQLite
                        online backup / workflow record rewrite / atomic private write)
                    --> append `.jsonl` slices --> purge stale files on initial snapshot
                    --> `rebase_relocated_session_directory` when structural files changed
                    --> persist deduplicated `.client-ssh-sync-warnings.json` --> return `AppliedDeltaBatch`
        [chunk buffer > 256 MiB] --> reset_pending_batch() --> raise RuntimeError
    """

    def __init__(self, ssh_target: str, remote_session_name: str) -> None:
        """Compute deterministic local mirror paths without creating directories yet."""
        self.ssh_target = ssh_target
        self.remote_session_name = remote_session_name
        self.local_session_name, self.mirror_output_dir = local_mirror_identity(
            ssh_target, remote_session_name
        )
        self.mirror_directory = (self.mirror_output_dir / self.local_session_name).resolve()
        self._pending_initial_paths: set[str] | None = None
        self._pending_updates: dict[str, str] = {}
        self._pending_update_chunks: dict[str, list[str]] = {}
        self._pending_update_chunk_bytes = 0
        self._pending_appends: dict[str, list[str]] = {}
        self._pending_removed: set[str] = set()
        self._pending_sync_warnings: list[dict[str, object]] | None = None
        self._active_sync_warning_keys: tuple[tuple[str, str], ...] = ()
        self._batch_in_progress = False
        runtime_dir = self.mirror_directory / WorkflowConfig.RUNTIME_DIR_NAME
        self._ssh_error_marker = runtime_dir / ".client-ssh-error"
        self._ssh_sync_warning_marker = runtime_dir / ".client-ssh-sync-warnings.json"

    @property
    def batch_in_progress(self) -> bool:
        """Return whether an incomplete multi-frame `delta` batch is currently buffered."""
        return self._batch_in_progress

    def reset_pending_batch(self) -> None:
        """Clear all staged multi-frame delta buffers and mark no batch in progress."""
        self._pending_initial_paths = None
        self._pending_updates.clear()
        self._pending_update_chunks.clear()
        self._pending_update_chunk_bytes = 0
        self._pending_appends.clear()
        self._pending_removed.clear()
        self._pending_sync_warnings = None
        self._batch_in_progress = False

    def _resolve_entry(self, relative_string: str) -> _MirroredEntry | None:
        """Map `relative_string` (or `@inner/<name>/<rel>`) to a containment-verified `_MirroredEntry`."""
        if not relative_string or "\x00" in relative_string or "\\" in relative_string:
            return None
        if relative_string.startswith(INNER_MIRROR_PREFIX):
            rest = relative_string[len(INNER_MIRROR_PREFIX) :]
            parts = rest.split("/", 1)
            if (
                len(parts) != 2
                or not parts[0]
                or parts[0] in (".", "..")
                or "/" in parts[0]
                or "\\" in parts[0]
            ):
                return None
            inner_remote, inner_rel = parts
            inner_local, _ = local_mirror_identity(self.ssh_target, inner_remote)
            inner_root = (self.mirror_output_dir / inner_local).resolve()
            if not inner_root.is_relative_to(self.mirror_output_dir.resolve()):
                return None
            target = _resolve_safe_mirror_path(inner_root, inner_rel)
            return (
                _MirroredEntry(inner_root, inner_local, inner_remote, inner_rel, target)
                if target is not None
                else None
            )
        target = _resolve_safe_mirror_path(self.mirror_directory, relative_string)
        return (
            _MirroredEntry(
                self.mirror_directory,
                self.local_session_name,
                self.remote_session_name,
                relative_string,
                target,
            )
            if target is not None
            else None
        )

    def apply_delta_frame(
        self,
        frame: Mapping[str, object],
        *,
        initial: bool = False,
    ) -> AppliedDeltaBatch | None:
        """Stage one `delta` frame in memory and materialize + rebase atomically on `batch_complete=True`."""
        raw_updates = frame.get("updates")
        raw_update_chunks = frame.get("update_chunks")
        raw_appends = frame.get("appends")
        raw_removed = frame.get("removed")
        raw_sync_warnings = frame.get("sync_warnings")
        batch_complete = bool(frame.get("batch_complete", True))
        if initial and self._pending_initial_paths is None:
            self.reset_pending_batch()
            self._pending_initial_paths = set()

        if isinstance(raw_removed, list):
            for entry in raw_removed:
                relative_string = str(entry)
                self._pending_removed.add(relative_string)
                self._pending_updates.pop(relative_string, None)
                self._drop_pending_chunks(relative_string)
                self._pending_appends.pop(relative_string, None)

        if isinstance(raw_updates, Mapping):
            for relative_posix, encoded_blob in raw_updates.items():
                relative_string = str(relative_posix)
                if self._pending_initial_paths is not None:
                    self._pending_initial_paths.add(relative_string)
                if isinstance(encoded_blob, str):
                    self._pending_updates[relative_string] = encoded_blob
                    self._drop_pending_chunks(relative_string)
                    self._pending_removed.discard(relative_string)
                    self._pending_appends.pop(relative_string, None)

        if isinstance(raw_update_chunks, list):
            for pair in raw_update_chunks:
                if (
                    isinstance(pair, list | tuple)
                    and len(pair) == 2
                    and isinstance(pair[0], str)
                    and isinstance(pair[1], str)
                ):
                    relative_string, chunk_blob = pair
                    next_chunk_bytes = self._pending_update_chunk_bytes + len(chunk_blob)
                    if next_chunk_bytes > _MAX_PENDING_BATCH_CHUNK_BYTES:
                        self.reset_pending_batch()
                        raise RuntimeError(
                            "Remote SSH sync chunk buffer exceeded "
                            f"{_MAX_PENDING_BATCH_CHUNK_BYTES} bytes."
                        )
                    if self._pending_initial_paths is not None:
                        self._pending_initial_paths.add(relative_string)
                    self._pending_removed.discard(relative_string)
                    self._pending_updates.pop(relative_string, None)
                    self._pending_appends.pop(relative_string, None)
                    self._pending_update_chunks.setdefault(relative_string, []).append(chunk_blob)
                    self._pending_update_chunk_bytes = next_chunk_bytes

        if isinstance(raw_appends, list):
            for pair in raw_appends:
                if (
                    isinstance(pair, list | tuple)
                    and len(pair) == 2
                    and isinstance(pair[0], str)
                    and isinstance(pair[1], str)
                ):
                    relative_string, encoded_blob = pair
                    if self._pending_initial_paths is not None:
                        self._pending_initial_paths.add(relative_string)
                    self._pending_removed.discard(relative_string)
                    self._pending_appends.setdefault(relative_string, []).append(encoded_blob)

        if isinstance(raw_sync_warnings, list):
            parsed_warnings: list[dict[str, object]] = []
            for item in raw_sync_warnings:
                if isinstance(item, Mapping):
                    warn_path = str(item.get("path") or "").strip()
                    if warn_path:
                        parsed_warnings.append(dict(item))
                        if self._pending_initial_paths is not None:
                            self._pending_initial_paths.add(warn_path)
            self._pending_sync_warnings = parsed_warnings

        if not batch_complete:
            self._batch_in_progress = True
            return None

        staged_removed = self._pending_removed
        staged_updates = self._pending_updates
        staged_update_chunks = self._pending_update_chunks
        staged_appends = self._pending_appends
        staged_sync_warnings = self._pending_sync_warnings
        initial_paths = self._pending_initial_paths
        self._pending_removed = set()
        self._pending_updates = {}
        self._pending_update_chunks = {}
        self._pending_update_chunk_bytes = 0
        self._pending_appends = {}
        self._pending_sync_warnings = None
        self._pending_initial_paths = None
        self._batch_in_progress = False
        completed_initial = initial_paths is not None

        changed_paths: set[str] = set()
        committed_task_files: dict[str, TaskStopSummary | None] = {}
        touched_roots: set[Path] = {self.mirror_directory} if completed_initial else set()

        for relative_string in staged_removed:
            resolved = self._resolve_entry(relative_string)
            if resolved is not None and resolved.target.is_file():
                with suppress(OSError):
                    resolved.target.unlink(missing_ok=True)
                changed_paths.add(relative_string)

        while staged_updates:
            relative_string, encoded_blob = staged_updates.popitem()
            resolved = self._resolve_entry(relative_string)
            if resolved is None:
                del encoded_blob
                continue
            compressed_bytes = base64.b64decode(encoded_blob, validate=True)
            del encoded_blob
            raw_bytes = zlib.decompress(compressed_bytes)
            del compressed_bytes
            self._commit_update_bytes(
                relative_string,
                resolved,
                raw_bytes,
                touched_roots=touched_roots,
                committed_task_files=committed_task_files,
            )
            del raw_bytes
            changed_paths.add(relative_string)

        while staged_update_chunks:
            relative_string, chunk_parts = staged_update_chunks.popitem()
            resolved = self._resolve_entry(relative_string)
            if resolved is None:
                chunk_parts.clear()
                continue
            self._commit_chunked_update(
                relative_string,
                resolved,
                chunk_parts,
                touched_roots=touched_roots,
                committed_task_files=committed_task_files,
            )
            changed_paths.add(relative_string)

        for relative_string, encoded_chunks in staged_appends.items():
            resolved = self._resolve_entry(relative_string)
            if resolved is None:
                continue
            decoded_chunks = [
                zlib.decompress(base64.b64decode(encoded_blob, validate=True))
                for encoded_blob in encoded_chunks
            ]
            resolved.target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with suppress(OSError), resolved.target.open("ab") as handle:
                for raw_chunk in decoded_chunks:
                    handle.write(raw_chunk)
            touched_roots.add(resolved.root_dir)
            changed_paths.add(relative_string)

        if completed_initial and initial_paths is not None:
            self._purge_initial_stale_files(initial_paths)

        needs_rebase = completed_initial or any(
            path.endswith(
                ("workflow.json", "active_workflow.json", "subworkflows.json", "lineage.sqlite3")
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

        if staged_sync_warnings is not None:
            self._record_sync_warnings(staged_sync_warnings)

        return AppliedDeltaBatch(
            changed_paths=frozenset(changed_paths),
            completed_initial=completed_initial,
            removed_paths=frozenset(staged_removed),
            committed_task_files=committed_task_files,
        )

    def record_disconnect_notice(self, error_text: str) -> None:
        """Persist local transient `.client-ssh-error` without mutating mirrored `workflow.json`."""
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

    def clear_disconnect_notice(self) -> None:
        """Remove `.client-ssh-error` once an SSH handshake succeeds."""
        self._ssh_error_marker.unlink(missing_ok=True)

    def clear_all_notices(self) -> None:
        """Clear both disconnect and sync-warning transient markers on mirror shutdown."""
        self._active_sync_warning_keys = ()
        self._ssh_error_marker.unlink(missing_ok=True)
        self._ssh_sync_warning_marker.unlink(missing_ok=True)

    def _drop_pending_chunks(self, relative_string: str) -> None:
        """Remove buffered chunks for `relative_string` and subtract their byte count."""
        dropped_chunks = self._pending_update_chunks.pop(relative_string, None)
        if dropped_chunks:
            self._pending_update_chunk_bytes -= sum(len(part) for part in dropped_chunks)

    def _commit_update_bytes(
        self,
        relative_string: str,
        entry: _MirroredEntry,
        raw_bytes: bytes,
        *,
        touched_roots: set[Path],
        committed_task_files: dict[str, TaskStopSummary | None],
    ) -> None:
        """Write one decoded non-chunked update atomically to its mirrored path."""
        entry.root_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        touched_roots.add(entry.root_dir)
        if entry.target.name == "lineage.sqlite3":
            _apply_sqlite_snapshot(entry.target, raw_bytes)
            return
        if _is_mirrored_workflow_record_path(entry.local_rel):
            write_private_bytes(entry.target, self._rewrite_record(entry, raw_bytes))
            return
        self._record_committed_task_file(
            relative_string, entry.local_rel, raw_bytes, committed_task_files
        )
        write_private_bytes(entry.target, raw_bytes)

    def _commit_chunked_update(
        self,
        relative_string: str,
        entry: _MirroredEntry,
        chunk_parts: list[str],
        *,
        touched_roots: set[Path],
        committed_task_files: dict[str, TaskStopSummary | None],
    ) -> None:
        """Stream-decode chunked Base64/zlib payloads directly to a temp file and commit atomically."""
        entry.root_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        entry.target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        touched_roots.add(entry.root_dir)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".mirror-chunk-",
                dir=str(entry.target.parent),
                delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                _decompress_base64_chunks_to_file(chunk_parts, handle)
            if entry.target.name == "lineage.sqlite3":
                _apply_sqlite_snapshot_from_file(entry.target, temp_path)
            elif _is_mirrored_workflow_record_path(entry.local_rel):
                write_private_bytes(
                    entry.target, self._rewrite_record(entry, temp_path.read_bytes())
                )
            else:
                if _mirrored_task_filename(entry.local_rel) is not None:
                    self._record_committed_task_file(
                        relative_string,
                        entry.local_rel,
                        temp_path.read_bytes(),
                        committed_task_files,
                    )
                replace_path(temp_path, entry.target)
        finally:
            chunk_parts.clear()
            if temp_path is not None:
                with suppress(OSError):
                    temp_path.unlink(missing_ok=True)

    def _rewrite_record(self, entry: _MirroredEntry, raw_bytes: bytes) -> bytes:
        """Rewrite a mirrored `workflow.json` payload with local mirror routing metadata."""
        return _rewrite_mirrored_workflow_record(
            raw_bytes,
            local_session_name=entry.local_session_name,
            ssh_target=self.ssh_target,
            remote_session_name=entry.remote_session_name,
            is_root=(entry.local_rel == "runtime/workflow.json"),
        )

    @staticmethod
    def _record_committed_task_file(
        relative_string: str,
        local_rel: str,
        raw_bytes: bytes,
        committed_task_files: dict[str, TaskStopSummary | None],
    ) -> None:
        """Track mirrored `revision_<N>.json` and fingerprinted `stop.json` files for control sync."""
        task_filename = _mirrored_task_filename(local_rel)
        if task_filename is not None:
            committed_task_files[relative_string] = (
                _parse_task_stop_summary(raw_bytes) if task_filename == TASK_STOP_FILENAME else None
            )

    def _purge_initial_stale_files(self, initial_paths: set[str]) -> None:
        """Delete stale cached mirror files absent from an `initial=True` snapshot across root & inner dirs."""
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
        _purge_unlisted_mirror_files(self.mirror_directory, outer_initial)
        known_inners = {
            session_logical_name(d): d
            for d in discover_managed_inner_session_dirs(self.mirror_directory)
        }
        for inner_name in set(inner_initial) | set(known_inners):
            resolved_inner = self._resolve_entry(
                f"{INNER_MIRROR_PREFIX}{inner_name}/runtime/workflow.json"
            )
            inner_root = known_inners.get(inner_name) or (
                resolved_inner.root_dir if resolved_inner is not None else None
            )
            if inner_root is not None and inner_root.is_dir():
                _purge_unlisted_mirror_files(inner_root, inner_initial.get(inner_name, set()))

    def _record_sync_warnings(self, warnings: list[dict[str, object]]) -> None:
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


def local_mirror_identity(ssh_target: str, remote_session_name: str) -> tuple[str, Path]:
    """Derive a collision-free `(local_session_name, mirror_output_dir)` pair for an SSH session."""
    clean_host = _HOST_SLUG_PATTERN.sub("-", ssh_target.strip()).strip("-") or "remote"
    digest = hashlib.sha256(ssh_target.encode("utf-8")).hexdigest()[:6]
    host_slug = f"{clean_host[:24]}-{digest}"
    return (
        f"ssh-{host_slug}-{remote_session_name}",
        user_state_dir() / "remote_sessions" / host_slug,
    )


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


def prune_stale_remote_mirrors(
    *,
    keep_directory: Path | None = None,
    max_mirrors: int = _MAX_CACHED_REMOTE_MIRRORS,
    max_age_seconds: int = _REMOTE_MIRROR_MAX_AGE_SECONDS,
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


def _is_local_viewer_transient_path(relative_parts: tuple[str, ...]) -> bool:
    """Return `True` for local viewer runtime markers across root and `subworkflows/*`."""
    if len(relative_parts) == 2 and relative_parts[0] == "runtime":
        return relative_parts[1] in _LOCAL_VIEWER_TRANSIENT_RUNTIME_FILES
    return (
        len(relative_parts) == 4
        and relative_parts[0] == "subworkflows"
        and relative_parts[2] == "runtime"
        and relative_parts[3] in _LOCAL_VIEWER_TRANSIENT_RUNTIME_FILES
    )


def _purge_unlisted_mirror_files(mirror_directory: Path, expected_relative_paths: set[str]) -> None:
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
            if _is_local_viewer_transient_path(relative_path.parts):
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


def _resolve_safe_mirror_path(mirror_directory: Path, relative_posix: str) -> Path | None:
    """Validate `relative_posix` stays strictly inside `mirror_directory` without traversal."""
    if (
        not relative_posix
        or "\x00" in relative_posix
        or "\\" in relative_posix
        or (len(relative_posix) >= 2 and relative_posix[0].isalpha() and relative_posix[1] == ":")
    ):
        return None
    relative_path = Path(relative_posix)
    if (
        not relative_path.parts
        or relative_path.is_absolute()
        or relative_path.drive
        or relative_path.root
        or ".." in relative_path.parts
    ):
        return None
    try:
        resolved_root = mirror_directory.resolve()
        candidate = (resolved_root / relative_path).resolve()
    except OSError:
        return None
    return (
        candidate
        if candidate != resolved_root and candidate.is_relative_to(resolved_root)
        else None
    )


def _apply_sqlite_snapshot(destination: Path, raw_sqlite_bytes: bytes) -> None:
    """Update `destination` SQLite DB in place via SQLite online backup (safe on open Windows handles)."""
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=".lineage-sync-", suffix=".sqlite3", dir=str(destination.parent), delete=False
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(raw_sqlite_bytes)
        _apply_sqlite_snapshot_from_file(destination, temp_path)
    finally:
        if temp_path is not None:
            with suppress(OSError):
                temp_path.unlink(missing_ok=True)


def _is_mirrored_workflow_record_path(relative_posix: str) -> bool:
    """Return `True` for root `runtime/workflow.json` and nested `subworkflows/*/runtime/workflow.json`."""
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


def _parse_task_stop_summary(raw_bytes: bytes) -> TaskStopSummary | None:
    """Extract `TaskStopSummary(cause, revision_number)` from raw `runtime/task/stop.json` bytes."""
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
                return TaskStopSummary(cause=cause, revision_number=revision_number)
    return None
