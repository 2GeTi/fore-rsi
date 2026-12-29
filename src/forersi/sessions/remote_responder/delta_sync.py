# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner session delta scanner for remote SSH streaming.

Owns `SessionDeltaScanner` — the sole holder of `known_signatures`, append-stream CRC offsets,
external harness rollout caches, and skipped-file warning deduplication state — plus sync
exclusion rules, WAL-safe `lineage.sqlite3` snapshots, tail-capped `workflow.log` reads, and
append-only `.jsonl` seam verification.
"""

from __future__ import annotations

import json
import os
import sqlite3
import zlib
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import NamedTuple

from .harness_streams import ExternalHarnessCollector
from .host_env import resolve_workflow_record_python
from .primitives import (
    INNER_MIRROR_PREFIX,
    REMOTE_HOST_RESOURCES_RELATIVE_PATH,
    encode_compressed_blob,
    read_json_dict,
    snapshot_sqlite_database_bytes,
    sync_warning_dedup_key,
)
from .session_state import (
    discover_remote_managed_inner_directories,
    reconcile_remote_workflow_record,
)

__all__ = [
    "DeltaBatch",
    "SessionDeltaScanner",
]

_WORKFLOW_LOG_TAIL_BYTE_CAP = 131_072
_APPEND_STREAM_CHUNK_BYTES = 524_288
_MAX_SYNCED_FILE_BYTES = 67_108_864

_WORKFLOW_STATE_SIGNATURE_CODES: dict[str, int] = {
    "running": 1,
    "stopped": 2,
    "completed": 3,
    "failed": 4,
    "interrupted": 5,
}
_ALLOWED_DOT_DIRECTORIES: frozenset[str] = frozenset({".system_generated", ".claude-plugin"})
_EXCLUDED_DIRECTORY_NAMES: frozenset[str] = frozenset(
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
_EXCLUDED_FILE_NAMES: frozenset[str] = frozenset(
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
_EXCLUDED_SUFFIXES: tuple[str, ...] = (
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


class _StreamCursor(NamedTuple):
    """Append-stream head/seam CRC verification state for one `.jsonl` file."""

    offset: int
    head_crc: int
    head_len: int
    tail_crc: int
    tail_len: int


class DeltaBatch(NamedTuple):
    """One incremental scan result ready for `emit_delta_frames`."""

    updates: dict[str, str]
    appends: list[tuple[str, str]]
    removed: list[str]
    sync_warnings: list[dict[str, object]]
    warnings_changed: bool

    @property
    def has_changes(self) -> bool:
        """Return whether this batch carries any file updates, appends, removals, or warning diffs."""
        return bool(self.updates or self.appends or self.removed or self.warnings_changed)


class _SyncFileSizeLimitError(Exception):
    """Raised when a non-streamed file grows past `_MAX_SYNCED_FILE_BYTES` while being read."""

    def __init__(self, observed_size: int) -> None:
        super().__init__(f"File exceeded sync cap ({observed_size} bytes)")
        self.observed_size = observed_size


class SessionDeltaScanner:
    """Scan a remote session, managed inner sessions, and external harness streams into deltas.

    Owns all incremental change-tracking state (`_known_signatures`, `_streamed_offsets`,
    `_harness_collector`, `_last_sync_warning_keys`) so the responder loop never passes parallel
    mutable dictionaries across helper boundaries.
    """

    __slots__ = (
        "_harness_collector",
        "_known_signatures",
        "_last_sync_warning_keys",
        "_session_directory",
        "_streamed_offsets",
    )

    def __init__(self, session_directory: Path) -> None:
        self._session_directory = session_directory
        self._known_signatures: dict[str, tuple[int, ...]] = {}
        self._streamed_offsets: dict[str, _StreamCursor] = {}
        self._harness_collector = ExternalHarnessCollector()
        self._last_sync_warning_keys: tuple[tuple[str, str], ...] = ()

    def collect(self, host_resources_bytes: bytes | None = None) -> DeltaBatch:
        """Collect all changed, appended, and removed paths plus deduplicated size-limit warnings."""
        updates: dict[str, str] = {}
        appends: list[tuple[str, str]] = []
        sync_warnings: list[dict[str, object]] = []
        current_paths: set[str] = set()

        managed_inners = discover_remote_managed_inner_directories(self._session_directory)
        scan_targets: list[tuple[Path, str]] = [
            (self._session_directory, ""),
            *(
                (inner_dir, f"{INNER_MIRROR_PREFIX}{inner_name}/")
                for inner_name, inner_dir in managed_inners
            ),
        ]
        harness_entries = self._harness_collector.collect(scan_targets)
        rollout_files = harness_entries.rollout_files
        history_payloads = harness_entries.history_payloads

        for root_dir, virtual_prefix in scan_targets:
            self._scan_tree(
                root_dir,
                virtual_prefix=virtual_prefix,
                rollout_files=rollout_files,
                current_paths=current_paths,
                updates=updates,
                appends=appends,
                sync_warnings=sync_warnings,
            )

        for virtual_history_posix, history_bytes in history_payloads.items():
            history_signature = (len(history_bytes), zlib.crc32(history_bytes))
            current_paths.add(virtual_history_posix)
            if self._known_signatures.get(virtual_history_posix) == history_signature:
                continue
            self._known_signatures[virtual_history_posix] = history_signature
            updates[virtual_history_posix] = encode_compressed_blob(history_bytes)

        for virtual_posix, rollout_path in rollout_files.items():
            try:
                rollout_stat = rollout_path.stat()
            except OSError:
                continue
            rollout_signature = (rollout_stat.st_mtime_ns, rollout_stat.st_size)
            current_paths.add(virtual_posix)
            if self._known_signatures.get(virtual_posix) == rollout_signature:
                continue
            streamed_rollout = self._read_append_stream_chunks(
                rollout_path, virtual_posix, rollout_stat.st_size
            )
            if streamed_rollout is None:
                continue
            base_blob, extra_chunks = streamed_rollout
            if base_blob is not None:
                updates[virtual_posix] = base_blob
            appends.extend(extra_chunks)
            self._known_signatures[virtual_posix] = rollout_signature

        if host_resources_bytes is not None:
            host_signature = (len(host_resources_bytes), zlib.crc32(host_resources_bytes))
            encoded_host_resources: str | None = None
            for _, virtual_prefix in scan_targets:
                virtual_host_posix = f"{virtual_prefix}{REMOTE_HOST_RESOURCES_RELATIVE_PATH}"
                current_paths.add(virtual_host_posix)
                if self._known_signatures.get(virtual_host_posix) != host_signature:
                    if encoded_host_resources is None:
                        encoded_host_resources = encode_compressed_blob(host_resources_bytes)
                    self._known_signatures[virtual_host_posix] = host_signature
                    updates[virtual_host_posix] = encoded_host_resources

        removed_paths = sorted(set(self._known_signatures) - current_paths)
        for removed_key in removed_paths:
            self._known_signatures.pop(removed_key, None)
            self._streamed_offsets.pop(removed_key, None)

        warning_keys = sync_warning_dedup_key(sync_warnings)
        warnings_changed = warning_keys != self._last_sync_warning_keys
        if warnings_changed:
            self._last_sync_warning_keys = warning_keys

        return DeltaBatch(
            updates=updates,
            appends=appends,
            removed=removed_paths,
            sync_warnings=sync_warnings,
            warnings_changed=warnings_changed,
        )

    def _scan_tree(
        self,
        root_dir: Path,
        *,
        virtual_prefix: str,
        rollout_files: dict[str, Path],
        current_paths: set[str],
        updates: dict[str, str],
        appends: list[tuple[str, str]],
        sync_warnings: list[dict[str, object]],
    ) -> None:
        """Walk one session root collecting changed/appended files and size-limit warnings."""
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
                    name for name in sorted(directory_names) if _is_syncable_directory_name(name)
                ]
            for file_name in sorted(file_names):
                relative_path = (
                    (relative_root / file_name) if relative_root.parts else Path(file_name)
                )
                if not _should_sync_relative_path(relative_path.parts):
                    continue
                relative_posix = f"{virtual_prefix}{relative_path.as_posix()}"
                if relative_posix in rollout_files:
                    continue
                full_path = walk_path / file_name
                try:
                    file_stat = full_path.stat()
                except OSError:
                    continue
                current_paths.add(relative_posix)
                is_append_stream = _is_append_stream_path(relative_path.parts)
                is_workflow_log = _is_workflow_log_path(relative_path.parts)
                if (
                    not is_append_stream
                    and file_name != "lineage.sqlite3"
                    and not is_workflow_log
                    and file_stat.st_size > _MAX_SYNCED_FILE_BYTES
                ):
                    self._record_size_limit_warning(
                        relative_posix,
                        mtime_ns=file_stat.st_mtime_ns,
                        observed_size=file_stat.st_size,
                        sync_warnings=sync_warnings,
                    )
                    continue

                signature, reconciled_record = _build_file_signature(
                    full_path, relative_path.parts, file_stat
                )
                if self._known_signatures.get(relative_posix) == signature:
                    continue

                if is_append_stream:
                    streamed = self._read_append_stream_chunks(
                        full_path, relative_posix, file_stat.st_size
                    )
                    if streamed is None:
                        continue
                    base_blob, extra_chunks = streamed
                    if base_blob is not None:
                        updates[relative_posix] = base_blob
                    appends.extend(extra_chunks)
                    self._known_signatures[relative_posix] = signature
                    continue

                pre_wal_signature = (
                    _read_sqlite_wal_signature(full_path) if file_name == "lineage.sqlite3" else ()
                )
                try:
                    payload_bytes = _read_syncable_file_bytes(
                        full_path,
                        relative_path.parts,
                        is_workflow_log=is_workflow_log,
                        pre_reconciled_record=reconciled_record,
                    )
                except _SyncFileSizeLimitError as size_err:
                    latest_mtime_ns = file_stat.st_mtime_ns
                    with suppress(OSError):
                        latest_mtime_ns = full_path.stat().st_mtime_ns
                    self._record_size_limit_warning(
                        relative_posix,
                        mtime_ns=latest_mtime_ns,
                        observed_size=size_err.observed_size,
                        sync_warnings=sync_warnings,
                    )
                    continue
                if payload_bytes is None:
                    continue
                if (
                    file_name == "lineage.sqlite3"
                    and _read_sqlite_wal_signature(full_path) == pre_wal_signature
                ):
                    with suppress(OSError):
                        signature, _ = _build_file_signature(
                            full_path, relative_path.parts, full_path.stat()
                        )
                self._known_signatures[relative_posix] = signature
                updates[relative_posix] = encode_compressed_blob(payload_bytes)

    def _record_size_limit_warning(
        self,
        relative_posix: str,
        *,
        mtime_ns: int,
        observed_size: int,
        sync_warnings: list[dict[str, object]],
    ) -> None:
        """Record a negative-sentinel signature and size-limit warning entry for an oversized file."""
        self._known_signatures[relative_posix] = (-1, mtime_ns, observed_size)
        sync_warnings.append(
            {
                "path": relative_posix,
                "reason": "size_limit",
                "size_bytes": observed_size,
                "limit_bytes": _MAX_SYNCED_FILE_BYTES,
            }
        )

    def _read_append_stream_chunks(
        self,
        full_path: Path,
        relative_posix: str,
        file_size: int,
    ) -> tuple[str | None, list[tuple[str, str]]] | None:
        """Read incremental or chunked-initial compressed slices for an append-only `.jsonl` stream."""
        try:
            with full_path.open("rb") as handle:
                prev = self._streamed_offsets.get(relative_posix)
                if prev is not None:
                    head_bytes = handle.read(min(256, max(0, file_size)))
                    head_ok = file_size >= prev.offset and (
                        prev.head_len == 0
                        or (
                            len(head_bytes) >= prev.head_len
                            and zlib.crc32(head_bytes[: prev.head_len]) == prev.head_crc
                        )
                    )
                    seam_bytes = b""
                    seam_ok = head_ok
                    if head_ok and prev.tail_len > 0:
                        handle.seek(prev.offset - prev.tail_len)
                        seam_bytes = handle.read(prev.tail_len)
                        seam_ok = (
                            len(seam_bytes) == prev.tail_len
                            and zlib.crc32(seam_bytes) == prev.tail_crc
                        )
                    if seam_ok:
                        if file_size == prev.offset:
                            return (None, [])
                        handle.seek(prev.offset)
                        extra_chunks: list[tuple[str, str]] = []
                        rolling_tail = seam_bytes
                        added = 0
                        while True:
                            chunk = handle.read(_APPEND_STREAM_CHUNK_BYTES)
                            if not chunk:
                                break
                            extra_chunks.append((relative_posix, encode_compressed_blob(chunk)))
                            added += len(chunk)
                            rolling_tail = (
                                chunk[-256:] if len(chunk) >= 256 else (rolling_tail + chunk)[-256:]
                            )
                        if added == 0:
                            return (None, [])
                        new_offset = prev.offset + added
                        if prev.head_len == 0:
                            handle.seek(0)
                            new_head = handle.read(min(256, new_offset))
                            eff_hcrc = zlib.crc32(new_head)
                            eff_hlen = len(new_head)
                        else:
                            eff_hcrc = prev.head_crc
                            eff_hlen = prev.head_len
                        self._streamed_offsets[relative_posix] = _StreamCursor(
                            offset=new_offset,
                            head_crc=eff_hcrc,
                            head_len=eff_hlen,
                            tail_crc=zlib.crc32(rolling_tail),
                            tail_len=len(rolling_tail),
                        )
                        return (None, extra_chunks)

                handle.seek(0)
                first_chunk = handle.read(_APPEND_STREAM_CHUNK_BYTES)
                head_slice = first_chunk[:256]
                rolling_tail = first_chunk[-256:]
                base_blob = encode_compressed_blob(first_chunk)
                total_read = len(first_chunk)
                extra_chunks = []
                while True:
                    chunk = handle.read(_APPEND_STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    extra_chunks.append((relative_posix, encode_compressed_blob(chunk)))
                    total_read += len(chunk)
                    rolling_tail = (
                        chunk[-256:] if len(chunk) >= 256 else (rolling_tail + chunk)[-256:]
                    )
                self._streamed_offsets[relative_posix] = _StreamCursor(
                    offset=total_read,
                    head_crc=zlib.crc32(head_slice),
                    head_len=len(head_slice),
                    tail_crc=zlib.crc32(rolling_tail),
                    tail_len=len(rolling_tail),
                )
                return (base_blob, extra_chunks)
        except OSError:
            return None


def _is_syncable_directory_name(directory_name: str) -> bool:
    """Allow normal session subdirectories plus Antigravity's `.system_generated` transcript tree."""
    if directory_name in _EXCLUDED_DIRECTORY_NAMES:
        return False
    return not (directory_name.startswith(".") and directory_name not in _ALLOWED_DOT_DIRECTORIES)


def _should_sync_relative_path(relative_parts: Sequence[str]) -> bool:
    """Exclude heavy checkouts/artifacts/caches and transient locks while allowing session metadata."""
    if not relative_parts:
        return False
    if any(not _is_syncable_directory_name(part) for part in relative_parts[:-1]):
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
        file_name in _EXCLUDED_FILE_NAMES
        or (
            file_name.startswith("workflow.")
            and file_name.endswith(".log")
            and file_name != "workflow.log"
        )
        or file_name.startswith(".")
        or file_name.endswith(_EXCLUDED_SUFFIXES)
    )


def _is_append_stream_path(relative_parts: Sequence[str]) -> bool:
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


def _is_workflow_log_path(relative_parts: Sequence[str]) -> bool:
    """Return `True` for `runtime/workflow.log` at root or subworkflow depth."""
    return len(relative_parts) >= 2 and tuple(relative_parts[-2:]) == ("runtime", "workflow.log")


def _is_workflow_record_relative_parts(relative_parts: Sequence[str]) -> bool:
    """Return `True` for root `runtime/workflow.json` and `subworkflows/*/runtime/workflow.json`."""
    return tuple(relative_parts) == ("runtime", "workflow.json") or (
        len(relative_parts) == 4
        and relative_parts[0] == "subworkflows"
        and tuple(relative_parts[2:]) == ("runtime", "workflow.json")
    )


def _read_sqlite_wal_signature(database_path: Path) -> tuple[int, int] | tuple[()]:
    """Return `(st_mtime_ns, st_size)` of `lineage.sqlite3-wal` when present."""
    with suppress(OSError):
        wal_stat = Path(f"{database_path}-wal").stat()
        return (wal_stat.st_mtime_ns, wal_stat.st_size)
    return ()


def _build_file_signature(
    full_path: Path,
    relative_parts: Sequence[str],
    file_stat: os.stat_result,
) -> tuple[tuple[int, ...], dict[str, object] | None]:
    """Build a modification/size signature and return any already-reconciled `workflow.json` record."""
    parts = [file_stat.st_mtime_ns, file_stat.st_size]
    reconciled_record: dict[str, object] | None = None
    if full_path.name == "lineage.sqlite3":
        for wal_suffix in ("-wal", "-shm"):
            with suppress(OSError):
                wal_stat = Path(f"{full_path}{wal_suffix}").stat()
                parts.extend([wal_stat.st_mtime_ns, wal_stat.st_size])
    elif _is_workflow_record_relative_parts(relative_parts):
        raw_record = read_json_dict(full_path)
        reconciled, effective_state, standby_live = reconcile_remote_workflow_record(
            raw_record,
            session_directory=full_path.parent.parent,
        )
        if raw_record:
            reconciled_record = reconciled
        parts.extend(
            [
                _WORKFLOW_STATE_SIGNATURE_CODES.get(effective_state, 0),
                1 if standby_live else 0,
            ]
        )
    elif len(relative_parts) >= 2 and tuple(relative_parts[-2:]) == (
        "runtime",
        "operator_pause.json",
    ):
        with suppress(OSError):
            parts.append(zlib.crc32(full_path.read_bytes()))
    return tuple(parts), reconciled_record


def _read_bounded_file_bytes(full_path: Path, limit_bytes: int) -> bytes:
    """Read at most `limit_bytes + 1` bytes and raise `_SyncFileSizeLimitError` if oversized."""
    with full_path.open("rb") as handle:
        data = handle.read(limit_bytes + 1)
    if len(data) > limit_bytes:
        observed_size = len(data)
        with suppress(OSError):
            observed_size = max(observed_size, full_path.stat().st_size)
        raise _SyncFileSizeLimitError(observed_size)
    return data


def _read_syncable_file_bytes(
    full_path: Path,
    relative_parts: Sequence[str],
    *,
    is_workflow_log: bool,
    pre_reconciled_record: dict[str, object] | None,
) -> bytes | None:
    """Read consistent SQLite backup bytes, reconciled workflow JSON, or bounded metadata files."""
    try:
        if full_path.name == "lineage.sqlite3":
            return snapshot_sqlite_database_bytes(full_path)
        if _is_workflow_record_relative_parts(relative_parts):
            if pre_reconciled_record is None:
                return _read_bounded_file_bytes(full_path, _MAX_SYNCED_FILE_BYTES)
            target_session_dir = full_path.parent.parent
            payload = dict(pre_reconciled_record)
            payload["remote_session_directory"] = str(target_session_dir)
            payload["remote_python_executable"] = resolve_workflow_record_python(
                payload,
                session_directory=target_session_dir,
            )
            return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        if is_workflow_log:
            with full_path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                current_size = handle.tell()
                if current_size > _WORKFLOW_LOG_TAIL_BYTE_CAP:
                    handle.seek(current_size - _WORKFLOW_LOG_TAIL_BYTE_CAP)
                    tail_chunk = handle.read(_WORKFLOW_LOG_TAIL_BYTE_CAP)
                    newline_offset = tail_chunk.find(b"\n")
                    return tail_chunk[newline_offset + 1 :] if newline_offset != -1 else tail_chunk
                handle.seek(0)
                return handle.read(_WORKFLOW_LOG_TAIL_BYTE_CAP)
        return _read_bounded_file_bytes(full_path, _MAX_SYNCED_FILE_BYTES)
    except _SyncFileSizeLimitError:
        raise
    except (OSError, sqlite3.Error, UnicodeError, ValueError):
        return None
