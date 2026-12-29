# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Self-contained stdlib primitives for remote SSH path safety, atomic storage, SQLite, and framing.

Leaf module of the `remote_responder` package (zero internal imports; pure Python 3.8+ stdlib)
so remote hosts need no matched virtualenv or `forersi` installation on `sys.path`.
"""

from __future__ import annotations

import base64
import json
import os
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
import zlib
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path

__all__ = [
    "INNER_MIRROR_PREFIX",
    "REMOTE_HOST_RESOURCES_RELATIVE_PATH",
    "REMOTE_PROTOCOL_PREFIX",
    "REMOTE_SUBPROCESS_CREATIONFLAGS",
    "emit_delta_frames",
    "emit_protocol_frame",
    "encode_compressed_blob",
    "is_foreign_os_path",
    "open_readonly_sqlite",
    "read_json_dict",
    "remote_path_is_inside",
    "remote_user_state_directory",
    "safe_expanduser",
    "safe_home_directory",
    "snapshot_sqlite_database_bytes",
    "strip_prefix",
    "sync_warning_dedup_key",
    "write_atomic_remote_bytes",
]

REMOTE_PROTOCOL_PREFIX = "FORERSI_SYNC:"
INNER_MIRROR_PREFIX = "@inner/"
REMOTE_HOST_RESOURCES_RELATIVE_PATH = "runtime/remote_host_resources.json"
_MAX_DELTA_FRAME_ENCODED_BYTES = 1_048_576
REMOTE_SUBPROCESS_CREATIONFLAGS = (
    getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
)
_WINDOWS_TRANSIENT_REPLACE_WINERRORS = frozenset({5, 32})
_WINDOWS_REPLACE_RETRY_DELAYS_SECONDS = (0.01, 0.02, 0.04, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3)


def strip_prefix(text: str, prefix: str) -> str:
    """Strip a single leading `prefix` from `text` (Python 3.8-compatible)."""
    if prefix and text.startswith(prefix):
        return text[len(prefix) :]
    return text


def safe_home_directory() -> Path | None:
    """Return `Path.home()` when determinable, or `None` on minimal hosts lacking `HOME`."""
    try:
        return Path.home()
    except (RuntimeError, OSError):
        return None


def safe_expanduser(path: str | Path) -> Path | None:
    """Expand a leading `~` / `~user` home prefix without raising `RuntimeError` or fabricating profiles.

    Called by `session_state`, `harness_streams`, and `responder` whenever parsing external paths
    from CLI arguments, environment variables, checkpoints, or persisted workflow records.
    Returns `None` for empty/whitespace strings, NUL bytes, Windows `~.`/`~..`/`./~token`
    bypasses, nonexistent Windows `~user` profiles, or unresolvable POSIX tilde tokens.
    """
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


def is_foreign_os_path(raw_path: str) -> bool:
    """Return whether `raw_path` uses another OS family's path syntax."""
    if os.name != "nt":
        return "\\" in raw_path or (
            len(raw_path) >= 2 and raw_path[0].isalpha() and raw_path[1] == ":"
        )
    return raw_path.startswith("/") and not raw_path.startswith("//")


def remote_path_is_inside(candidate: Path, root: Path) -> bool:
    """Return whether `candidate` resolves within `root` without crashing on invalid foreign paths."""
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def remote_user_state_directory() -> Path:
    """Resolve the ForeRSI user state directory across Linux, macOS, and Windows."""
    xdg_state = os.environ.get("XDG_STATE_HOME")
    if xdg_state:
        return Path(xdg_state) / "forersi"
    home_dir = safe_home_directory()
    if os.name == "nt":
        local_appdata = os.environ.get("LOCALAPPDATA")
        if local_appdata:
            return Path(local_appdata) / "forersi"
        user_profile = os.environ.get("USERPROFILE")
        if user_profile:
            return Path(user_profile) / "AppData" / "Local" / "forersi"
        if home_dir is not None:
            return home_dir / "AppData" / "Local" / "forersi"
        return Path(".") / ".forersi_state"
    if home_dir is not None:
        return home_dir / ".local" / "state" / "forersi"
    return Path(".") / ".forersi_state"


def read_json_dict(json_path: Path) -> dict[str, object]:
    """Read `json_path` as a JSON object dictionary, returning `{}` on missing or malformed data."""
    try:
        parsed = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _read_only_sqlite_uri(database_path: Path) -> str:
    """Build a cross-platform percent-encoded `file:///...?mode=ro` SQLite URI."""
    return f"{database_path.resolve().as_uri()}?mode=ro"


@contextmanager
def open_readonly_sqlite(
    database_path: Path,
    *,
    timeout: float = 5.0,
) -> Generator[sqlite3.Connection]:
    """Open `database_path` read-only via URI and guarantee connection closure on exit."""
    connection = sqlite3.connect(_read_only_sqlite_uri(database_path), uri=True, timeout=timeout)
    try:
        yield connection
    finally:
        connection.close()


def snapshot_sqlite_database_bytes(database_path: Path) -> bytes:
    """Copy a live WAL-mode SQLite database into a consistent single-file byte snapshot.

    Closes both source and destination connections before reading bytes and unlinking the
    temporary snapshot file in `finally` so Windows file handles never block cleanup.
    """
    with tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False) as temp_handle:
        temp_database_path = Path(temp_handle.name)
    try:
        with open_readonly_sqlite(database_path, timeout=10.0) as source_connection:
            destination_connection = sqlite3.connect(temp_database_path)
            try:
                source_connection.backup(destination_connection)
            finally:
                destination_connection.close()
        return temp_database_path.read_bytes()
    finally:
        with suppress(OSError):
            temp_database_path.unlink(missing_ok=True)


def write_atomic_remote_bytes(destination: Path, data: bytes) -> None:
    """Write `data` to `destination` via a `0700` sibling staging file and atomic `os.replace`.

    Retries transient Windows sharing-lock errors (`WinError 5` / `WinError 32`) with bounded
    backoff while immediately re-raising directory-vs-file type mismatches and always unlinking
    the staging file on failure.
    """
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
        for retry_delay in (*_WINDOWS_REPLACE_RETRY_DELAYS_SECONDS, None):
            try:
                os.replace(staging_path, destination)
                break
            except OSError as error:
                if (
                    os.name != "nt"
                    or getattr(error, "winerror", None) not in _WINDOWS_TRANSIENT_REPLACE_WINERRORS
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


def encode_compressed_blob(raw_bytes: bytes) -> str:
    """Compress `raw_bytes` with zlib level 3 and return an ASCII Base64 string."""
    return base64.b64encode(zlib.compress(raw_bytes, level=3)).decode("ascii")


def sync_warning_dedup_key(
    sync_warnings: Sequence[Mapping[str, object]],
) -> tuple[tuple[str, str], ...]:
    """Deduplicate skipped-file warnings by sorted `(path, reason)` so growing files warn once."""
    keys = [
        (str(entry.get("path") or ""), str(entry.get("reason") or "")) for entry in sync_warnings
    ]
    keys.sort()
    return tuple(keys)


def emit_protocol_frame(payload: Mapping[str, object]) -> None:
    """Write one UTF-8 `FORERSI_SYNC:` JSON frame line to stdout regardless of remote locale."""
    encoded_line = (
        REMOTE_PROTOCOL_PREFIX + json.dumps(dict(payload), separators=(",", ":")) + "\n"
    ).encode("utf-8")
    sys.stdout.buffer.write(encoded_line)
    sys.stdout.buffer.flush()


def emit_delta_frames(
    updates: Mapping[str, str],
    appends: Sequence[tuple[str, str]],
    removed: Sequence[str],
    *,
    initial: bool,
    sync_warnings: Sequence[Mapping[str, object]] | None = None,
) -> None:
    """Stream `updates`, chunked oversized blobs, `appends`, and `removed` as bounded `delta` frames.

    Any single compressed Base64 update exceeding `_MAX_DELTA_FRAME_ENCODED_BYTES` is sliced lazily
    into ordered `update_chunks` frames using 1-batch lookahead (holding at most one frame batch in
    memory at a time). `removed` is attached only to batch `0`, while `batch_complete=True` and
    `sync_warnings` are emitted only on the final frame.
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


def _iter_delta_entries(
    updates: Mapping[str, str],
    appends: Sequence[tuple[str, str]],
) -> Iterator[tuple[str, str, str]]:
    """Yield `(kind, relative_posix, encoded_blob)` lazily, slicing oversized blobs on demand."""
    for relative_posix, encoded_blob in updates.items():
        if len(encoded_blob) <= _MAX_DELTA_FRAME_ENCODED_BYTES:
            yield ("update", relative_posix, encoded_blob)
        else:
            for offset in range(0, len(encoded_blob), _MAX_DELTA_FRAME_ENCODED_BYTES):
                yield (
                    "update_chunk",
                    relative_posix,
                    encoded_blob[offset : offset + _MAX_DELTA_FRAME_ENCODED_BYTES],
                )
    for relative_posix, encoded_blob in appends:
        yield ("append", relative_posix, encoded_blob)


def _iter_delta_batches(
    updates: Mapping[str, str],
    appends: Sequence[tuple[str, str]],
) -> Iterator[tuple[dict[str, str], list[list[str]], list[list[str]]]]:
    """Pack lazy delta entries into bounded `<= _MAX_DELTA_FRAME_ENCODED_BYTES` frame batches."""
    current_updates: dict[str, str] = {}
    current_update_chunks: list[list[str]] = []
    current_appends: list[list[str]] = []
    current_encoded_bytes = 0
    for entry_kind, relative_posix, encoded_blob in _iter_delta_entries(updates, appends):
        entry_bytes = len(relative_posix) + len(encoded_blob) + 12
        if (
            current_updates or current_update_chunks or current_appends
        ) and current_encoded_bytes + entry_bytes > _MAX_DELTA_FRAME_ENCODED_BYTES:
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
