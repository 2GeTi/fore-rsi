# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only evaluation integrity manifest sealing, tamper verification, OS locking, and rebasing.

Owns `ReadonlyIntegrityManifest` and all filesystem tamper-protection guards for 0-token evaluation
contracts across three root domains:
  1. Session `shared/` assets (session-relative POSIX paths, full SHA-256, and `0o444`/`0o555`
     OS permission locking under `SharedHarnessRWLock`).
  2. External absolute reference paths (in-place full or chunked SHA-256 verification without
     mutating host permissions).
  3. Workspace-relative read-only paths (`{workspace}/...`, `$FRSI_WORKSPACE/...`, or bare relative
     paths present in `#0`'s checkout), verified against each candidate checkout pre/post-run after
     purging shadowing `.pyc`/`.pyo`/`__pycache__` bytecode.

Lifecycle:
    seal_readonly_integrity_manifest(session, contract)
        --> resolve explicit + command-referenced roots --> hash files --> lock shared/ (0o444/0o555)
    unlock_shared_readonly_paths / relock_shared_readonly_paths
        --> symmetric owner-write toggle under SharedHarnessRWLock write scope
    verify_readonly_integrity_manifest(session, manifest, workspace_path=...)
        --> pre-eval & post-eval lstat / symlink / mode / size / SHA-256 / unsealed-file audit
    rebase_readonly_manifest_dict(raw_manifest, session_root)
        --> normalize relocated session paths to portable session-relative POSIX paths
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import sqlite3
import stat
import sys
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field

from forersi.utils.paths import safe_expanduser
from forersi.workflow_runtimes.evaluation.ladder import (
    PRIVATE_EVAL_SUBDIR,
    DeterministicEvalContract,
)
from forersi.workflow_runtimes.types import BASELINE_ID

__all__ = [
    "ReadonlyIntegrityManifest",
    "purge_workspace_readonly_bytecode",
    "rebase_readonly_manifest_dict",
    "relock_shared_readonly_paths",
    "seal_readonly_integrity_manifest",
    "unlock_shared_readonly_paths",
    "verify_readonly_integrity_manifest",
]

_LARGE_EXTERNAL_FILE_BYTES = 64 * 1024 * 1024
_EXTERNAL_SAMPLE_CHUNK_BYTES = 1024 * 1024
_EXCLUDED_SHARED_STIGMERGY_NAMES = frozenset(
    {
        "operator_intent.md",
        "target_profile.md",
        "experiment_runbook.md",
        "findings.json",
        "reference_landmarks.json",
        "upstream_graduation.md",
        "codebase_hotspots.md",
    }
)
_MUTABLE_SESSION_TOP_DIRS = frozenset(
    {
        "runtime",
        "workspaces",
        "explorations",
        "subworkflows",
        "knowledge",
        "cache",
        "report_assets",
    }
)
_WORKSPACE_READONLY_TOKEN_PREFIXES: tuple[str, ...] = (
    "{workspace}/",
    "${FRSI_WORKSPACE}/",
    "$FRSI_WORKSPACE/",
)
_BYTECODE_SUFFIXES = frozenset({".pyc", ".pyo"})
_READONLY_CACHE_DIRS = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)
_SHARED_SCRIPT_REF_RE = re.compile(
    r"""(?:(?:\{shared_dir\}|\$\{?FRSI_SHARED_DIR\}?|\{session_dir\}/shared|\$\{?FRSI_SESSION_DIR\}?/shared)/|(?:^|[\s"'`=])(?:\./)?shared/)([A-Za-z0-9._/-]+)"""
)
_SESSION_SCRIPT_REF_RE = re.compile(
    r"""(?:\{session_dir\}|\$\{?FRSI_SESSION_DIR\}?)/([A-Za-z0-9._/-]+)"""
)


class _ReadonlyFileEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    in_session_shared: bool = False
    size_bytes: int = Field(ge=0)
    sha256: str
    is_executable: bool = False


class ReadonlyIntegrityManifest(BaseModel):
    """Sealed read-only baseline storing portable session-relative and workspace-relative paths."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    declared_roots: tuple[str, ...] = ()
    locked_shared_dirs: tuple[str, ...] = ()
    entries: tuple[_ReadonlyFileEntry, ...] = ()
    workspace_readonly_roots: tuple[str, ...] = ()
    workspace_entries: tuple[_ReadonlyFileEntry, ...] = ()


# ------------------------------------------------------------------
# Primary public sealing, verification, locking, purging, and rebasing APIs
# ------------------------------------------------------------------


def seal_readonly_integrity_manifest(
    session_directory: Path,
    contract: DeterministicEvalContract,
) -> ReadonlyIntegrityManifest:
    """Hash protected read-only files (session, external, and workspace-relative) and lock `shared/`.

    Purpose: establish an immutable cryptographic baseline for every file declared in
        `contract.readonly_paths` or referenced from `shared/` / non-mutable session paths in
        contract commands, and apply OS read-only permission bits to `shared/` entries.
    Caller: `harness_rw_lock.seal_contract_for_active_writer` and
        `harness_rw_lock.authorized_shared_edit_scope` (via `asyncio.to_thread`).
    Output and side effects: locks sealed `shared/` files (`0o444`/`0o555`) and subdirectories
        (`0o555`) on disk and returns the immutable `ReadonlyIntegrityManifest`.
    Failure invariants: raises `ValueError` aggregating all missing/escaping/symlink path errors
        before altering any file permissions on disk.
    """
    session_root = session_directory.resolve()
    shared_root = (session_root / "shared").resolve()
    roots, workspace_roots = _collect_contract_readonly_roots(session_root, contract)

    files_to_seal: list[Path] = []
    seen_files: set[Path] = set()
    locked_dirs: list[Path] = []
    seen_dirs: set[Path] = set()

    for root in roots:
        if root.is_file() and not _is_python_bytecode_path(root) and root not in seen_files:
            seen_files.add(root)
            files_to_seal.append(root)
        elif root.is_dir():
            for fpath in _walk_protected_files(root, shared_root=shared_root):
                if fpath not in seen_files:
                    seen_files.add(fpath)
                    files_to_seal.append(fpath)
            if root.is_relative_to(shared_root):
                for dirpath_str, _, _ in os.walk(root, topdown=False, followlinks=False):
                    dpath = Path(dirpath_str).resolve()
                    if (
                        dpath != shared_root
                        and dpath.is_relative_to(shared_root)
                        and not _is_excluded_shared_entry(dpath, shared_root)
                        and dpath not in seen_dirs
                    ):
                        seen_dirs.add(dpath)
                        locked_dirs.append(dpath)

    def _encode(target: Path) -> str:
        return (
            target.relative_to(session_root).as_posix()
            if target.is_relative_to(session_root)
            else str(target)
        )

    entries = [
        _seal_file_entry(
            fpath,
            encoded_path=_encode(fpath),
            in_session_shared=fpath.is_relative_to(shared_root),
        )
        for fpath in sorted(files_to_seal, key=str)
    ]

    ws_declared_roots: list[str] = []
    ws_files_to_seal: list[tuple[str, Path]] = []
    seen_ws_rel_files: set[str] = set()
    for rel_root, canonical_target, ws_root in workspace_roots:
        if rel_root not in ws_declared_roots:
            ws_declared_roots.append(rel_root)
        if canonical_target.is_file():
            rel_file = canonical_target.relative_to(ws_root).as_posix()
            if rel_file not in seen_ws_rel_files:
                seen_ws_rel_files.add(rel_file)
                ws_files_to_seal.append((rel_file, canonical_target))
        elif canonical_target.is_dir():
            for fpath in _walk_protected_files(
                canonical_target,
                shared_root=shared_root,
                workspace_readonly=True,
            ):
                rel_file = fpath.relative_to(ws_root).as_posix()
                if rel_file not in seen_ws_rel_files:
                    seen_ws_rel_files.add(rel_file)
                    ws_files_to_seal.append((rel_file, fpath))

    ws_entries = [
        _seal_file_entry(fpath, encoded_path=rel_file, in_session_shared=False)
        for rel_file, fpath in sorted(ws_files_to_seal, key=lambda pair: pair[0])
    ]

    manifest = ReadonlyIntegrityManifest(
        declared_roots=tuple(_encode(r) for r in roots),
        locked_shared_dirs=tuple(_encode(d) for d in locked_dirs),
        entries=tuple(entries),
        workspace_readonly_roots=tuple(ws_declared_roots),
        workspace_entries=tuple(ws_entries),
    )
    relock_shared_readonly_paths(session_root, manifest)
    return manifest


def verify_readonly_integrity_manifest(
    session_directory: Path,
    manifest: ReadonlyIntegrityManifest | None,
    *,
    check_shared_mode_bits: bool = True,
    workspace_path: Path | None = None,
) -> str | None:
    """Verify SHA-256, file-set, symlink, and read-only permission parity against `manifest`.

    Purpose: detect any pre- or post-evaluation tampering across sealed session `shared/` files,
        external reference paths, and per-candidate workspace read-only paths.
    Caller: `deterministic_runner.execute_deterministic_evaluation` (via `asyncio.to_thread`).
    Output and side effects: pure read-only audit returning `None` when intact or a descriptive
        violation message on the first detected discrepancy.
    Failure invariants: never mutates disk files or permissions; callers decide whether to relock
        and discard untrusted outputs.
    """
    if manifest is None:
        return None
    session_root = session_directory.resolve()
    shared_root = (session_root / "shared").resolve()
    expected_paths: set[Path] = set()

    for entry in manifest.entries:
        if _is_python_bytecode_path(Path(entry.path)):
            continue
        path = _resolve_manifest_path(
            session_root, entry.path, in_session_shared=entry.in_session_shared
        )
        if entry.in_session_shared and _is_excluded_shared_entry(path, shared_root):
            continue
        violation, resolved = _verify_single_file_entry(
            path,
            entry,
            check_shared_mode_bits=check_shared_mode_bits,
            workspace_rel=None,
            workspace_root=None,
        )
        if violation is not None:
            return violation
        assert resolved is not None
        expected_paths.add(resolved)

    for raw_root in manifest.declared_roots:
        root_path = _resolve_manifest_path(session_root, raw_root)
        if _is_excluded_shared_entry(root_path, shared_root):
            continue
        if not root_path.exists():
            return f"Protected read-only root is missing on disk: `{root_path}`."
        if root_path.is_symlink():
            return f"Protected read-only root was replaced by a symlink: `{root_path}`."
        if root_path.is_dir():
            resolved_root = root_path.resolve()
            if (
                check_shared_mode_bits
                and os.name != "nt"
                and resolved_root != shared_root
                and resolved_root.is_relative_to(shared_root)
            ):
                with suppress(OSError):
                    dmode = os.lstat(resolved_root).st_mode
                    if (dmode & 0o222) != 0:
                        return (
                            f"Protected `shared/` directory had write permissions re-enabled "
                            f"(mode `{oct(dmode & 0o777)}`): `{resolved_root}`."
                        )
            try:
                cur_files = _walk_protected_files(resolved_root, shared_root=shared_root)
            except ValueError as walk_err:
                return str(walk_err)
            for disc in cur_files:
                if disc not in expected_paths:
                    return f"Unexpected unsealed file added inside protected read-only directory `{resolved_root}`: `{disc}`."

    if (
        workspace_path is not None
        and workspace_path.is_dir()
        and (manifest.workspace_entries or manifest.workspace_readonly_roots)
    ):
        ws_root = workspace_path.resolve()
        expected_ws_paths: set[Path] = set()
        for entry in manifest.workspace_entries:
            if _is_python_bytecode_path(Path(entry.path)):
                continue
            rel = entry.path.strip().replace("\\", "/").lstrip("/")
            if not rel or ".." in Path(rel).parts:
                return f"Invalid workspace-relative read-only path in manifest: `{entry.path}`."
            violation, resolved = _verify_single_file_entry(
                ws_root / rel,
                entry,
                check_shared_mode_bits=False,
                workspace_rel=rel,
                workspace_root=ws_root,
            )
            if violation is not None:
                return violation
            assert resolved is not None
            expected_ws_paths.add(resolved)

        for raw_ws_root in manifest.workspace_readonly_roots:
            rel_root = raw_ws_root.strip().replace("\\", "/").lstrip("/")
            if not rel_root or ".." in Path(rel_root).parts:
                return f"Invalid workspace-relative read-only root in manifest: `{raw_ws_root}`."
            ws_target = ws_root / rel_root
            if not ws_target.exists():
                return f"Protected workspace read-only root is missing in checkout: `{rel_root}` (`{ws_target}`)."
            if ws_target.is_symlink():
                return f"Protected workspace read-only root was replaced by a symlink: `{rel_root}` (`{ws_target}`)."
            resolved_ws_target = ws_target.resolve()
            if not resolved_ws_target.is_relative_to(ws_root):
                return f"Protected workspace read-only root escapes checkout root: `{rel_root}` (`{ws_target}`)."
            if resolved_ws_target.is_dir():
                try:
                    cur_ws_files = _walk_protected_files(
                        resolved_ws_target,
                        shared_root=shared_root,
                        workspace_readonly=True,
                    )
                except ValueError as walk_err:
                    return str(walk_err)
                for disc in cur_ws_files:
                    if disc not in expected_ws_paths:
                        rel_disc = disc.relative_to(ws_root).as_posix()
                        return (
                            f"Unexpected unsealed file added inside protected workspace read-only "
                            f"directory `{rel_root}`: `{rel_disc}`."
                        )
    return None


def relock_shared_readonly_paths(
    session_directory: Path,
    manifest: ReadonlyIntegrityManifest | None,
) -> None:
    """Apply read-only OS permission bits (`0o444` / `0o555`) to `<session>/shared/` entries.

    Purpose: prevent candidate code or subprocesses from mutating sealed evaluator assets.
    Caller: `seal_readonly_integrity_manifest`, `harness_rw_lock`, `deterministic_scheduler`, and
        `deterministic_runner` on tamper recovery.
    Output and side effects: clears write bits on regular files and subdirectories under `shared/`
        (bottom-up on directories so inner files are locked first).
    Failure invariants: ignores symlinks and best-effort suppresses `OSError` on missing entries.
    """
    _set_shared_permissions(session_directory, manifest, writable=False)


def unlock_shared_readonly_paths(
    session_directory: Path,
    manifest: ReadonlyIntegrityManifest | None,
) -> None:
    """Restore owner write bits (`0o600` / `0o700`) on `<session>/shared/` entries under write lock.

    Purpose: allow authorized `Experimenter` maintenance or contract updates to edit `shared/`.
    Caller: `harness_rw_lock` and `deterministic_scheduler.commit_shared_update`.
    Output and side effects: restores owner write bits top-down on directories then files.
    Failure invariants: ignores symlinks and paths outside `session_directory`; callers must
        re-seal or relock symmetrically in `finally`.
    """
    _set_shared_permissions(session_directory, manifest, writable=True)


def purge_workspace_readonly_bytecode(
    workspace_path: Path | None,
    manifest: ReadonlyIntegrityManifest | None,
) -> None:
    """Purge pre-existing `.pyc`/`.pyo`/`__pycache__` inside writable workspace read-only paths.

    Purpose: prevent a candidate checkout from shadowing verified `.py` verifier/truth modules with
        stale or forged bytecode caches before launching a 0-token evaluation subprocess.
    Caller: `deterministic_runner.execute_deterministic_evaluation` during pre-launch setup.
    Output and side effects: unlinks non-symlink `.pyc`/`.pyo` files and removes `__pycache__`
        directories strictly inside `manifest.workspace_readonly_roots` within `workspace_path`.
    Failure invariants: skips symlinks and escaping paths; suppresses `OSError` on missing entries.
    """
    if (
        workspace_path is None
        or manifest is None
        or not manifest.workspace_readonly_roots
        or not workspace_path.is_dir()
    ):
        return
    ws_root = workspace_path.resolve()
    for raw_ws_root in manifest.workspace_readonly_roots:
        rel_root = raw_ws_root.strip().replace("\\", "/").lstrip("/")
        if not rel_root or ".." in Path(rel_root).parts:
            continue
        ws_target = ws_root / rel_root
        if ws_target.is_symlink() or not ws_target.exists():
            continue
        resolved_target = ws_target.resolve()
        if not resolved_target.is_relative_to(ws_root):
            continue
        if resolved_target.is_file():
            pycache_dir = resolved_target.parent / "__pycache__"
            if pycache_dir.is_dir() and not pycache_dir.is_symlink():
                stem = resolved_target.stem
                for suffix in _BYTECODE_SUFFIXES:
                    for cached in pycache_dir.glob(f"{stem}.*{suffix}"):
                        if cached.is_file() and not cached.is_symlink():
                            with suppress(OSError):
                                cached.unlink(missing_ok=True)
            for suffix in _BYTECODE_SUFFIXES:
                direct = resolved_target.with_suffix(suffix)
                if direct != resolved_target and direct.is_file() and not direct.is_symlink():
                    with suppress(OSError):
                        direct.unlink(missing_ok=True)
        elif resolved_target.is_dir():
            for dirpath_str, dirnames, filenames in os.walk(
                resolved_target, topdown=True, followlinks=False
            ):
                cur_dir = Path(dirpath_str)
                for dname in list(dirnames):
                    if dname == "__pycache__":
                        cdir = cur_dir / dname
                        if not cdir.is_symlink():
                            shutil.rmtree(cdir, ignore_errors=True)
                        dirnames.remove(dname)
                for fname in filenames:
                    if fname.lower().endswith((".pyc", ".pyo")):
                        cfile = cur_dir / fname
                        if not cfile.is_symlink():
                            with suppress(OSError):
                                cfile.unlink(missing_ok=True)


def rebase_readonly_manifest_dict(
    raw_manifest: Mapping[str, object],
    session_root: Path,
) -> tuple[dict[str, object], bool]:
    """Normalize session-internal `ReadonlyIntegrityManifest` paths to portable POSIX relative paths.

    Purpose: preserve read-only manifest integrity when a session directory is relocated or copied
        across directories or hosts.
    Caller: `forersi.sessions.portability.records`.
    Output and side effects: pure transformation returning `(updated_manifest_dict, changed_flag)`.
    Failure invariants: never modifies `raw_manifest` in place or touches external absolute paths
        outside the old session root.
    """
    resolved_session = session_root.resolve()
    updated = dict(raw_manifest)
    changed = False
    old_prefixes: set[str] = set()
    known_rels: set[str] = set()

    def _seed_shared(raw_item: str) -> None:
        norm = raw_item.strip().replace("\\", "/")
        if not norm:
            return
        if not _is_abs_posix_or_drive(norm):
            rel = norm.rstrip("/")
            if rel == "shared" or rel.startswith("shared/"):
                known_rels.add(rel)
        elif (pair := _split_shared_tail(norm)) is not None:
            if pair[0]:
                old_prefixes.add(pair[0])
            known_rels.add(pair[1])

    if isinstance(raw_locked := updated.get("locked_shared_dirs"), list):
        for item in raw_locked:
            if isinstance(item, str):
                _seed_shared(item)
    if isinstance(raw_entries := updated.get("entries"), list):
        for entry in raw_entries:
            if (
                isinstance(entry, Mapping)
                and entry.get("in_session_shared")
                and isinstance(entry.get("path"), str)
            ):
                _seed_shared(str(entry["path"]))

    def _rebase_one(raw_path: str, *, force_shared: bool = False) -> str:
        cleaned = raw_path.strip()
        norm = cleaned.replace("\\", "/")
        if not cleaned or not _is_abs_posix_or_drive(norm):
            return norm or raw_path
        cand = Path(cleaned)
        with suppress(OSError):
            resolved = cand.resolve()
            if resolved.is_relative_to(resolved_session):
                return resolved.relative_to(resolved_session).as_posix()
        if (pair := _split_shared_tail(norm)) is not None:
            prefix, target_rel = pair
            if (
                force_shared
                or (bool(prefix) and prefix in old_prefixes)
                or any(r == target_rel or r.startswith(f"{target_rel}/") for r in known_rels)
                or ((resolved_session / target_rel).exists() and not cand.exists())
            ):
                return target_rel
        return raw_path

    for key in ("declared_roots", "locked_shared_dirs"):
        if isinstance(raw_list := updated.get(key), list):
            new_list = [
                _rebase_one(it, force_shared=(key == "locked_shared_dirs"))
                if isinstance(it, str)
                else it
                for it in raw_list
            ]
            if new_list != raw_list:
                updated[key] = new_list
                changed = True

    if isinstance(raw_entries := updated.get("entries"), list):
        new_entries = [
            {**e, "path": new_p}
            if isinstance(e, Mapping)
            and isinstance(e.get("path"), str)
            and (
                new_p := _rebase_one(str(e["path"]), force_shared=bool(e.get("in_session_shared")))
            )
            != e["path"]
            else e
            for e in raw_entries
        ]
        if new_entries != raw_entries:
            updated["entries"] = new_entries
            changed = True
    return updated, changed


# ------------------------------------------------------------------
# Private verification, path resolution, permission, and hashing helpers
# ------------------------------------------------------------------


def _seal_file_entry(
    path: Path,
    *,
    encoded_path: str,
    in_session_shared: bool,
) -> _ReadonlyFileEntry:
    """Stat and hash one regular file into an immutable `_ReadonlyFileEntry`."""
    st = os.lstat(path)
    return _ReadonlyFileEntry(
        path=encoded_path,
        in_session_shared=in_session_shared,
        size_bytes=st.st_size,
        sha256=_compute_file_digest(
            path,
            size_bytes=st.st_size,
            mtime_ns=st.st_mtime_ns,
            full_hash=in_session_shared or st.st_size <= _LARGE_EXTERNAL_FILE_BYTES,
        ),
        is_executable=bool(st.st_mode & 0o111),
    )


def _verify_single_file_entry(
    path: Path,
    entry: _ReadonlyFileEntry,
    *,
    check_shared_mode_bits: bool,
    workspace_rel: str | None,
    workspace_root: Path | None,
) -> tuple[str | None, Path | None]:
    """Verify one sealed regular file's existence, symlink absence, permissions, size, and digest."""
    is_workspace = workspace_rel is not None and workspace_root is not None
    label = f"`{workspace_rel}` (`{path}`)" if is_workspace else f"`{path}`"
    prefix = "Protected workspace read-only" if is_workspace else "Protected read-only"

    try:
        st = os.lstat(path)
    except OSError:
        suffix = "in checkout" if is_workspace else "on disk"
        return f"{prefix} file is missing {suffix}: {label}.", None
    if stat.S_ISLNK(st.st_mode):
        return f"{prefix} file was replaced by a symlink: {label}.", None
    if not stat.S_ISREG(st.st_mode):
        return f"{prefix} path is no longer a regular file: {label}.", None

    resolved = path.resolve()
    if is_workspace and workspace_root is not None and not resolved.is_relative_to(workspace_root):
        return f"{prefix} file escapes checkout root: {label}.", None
    if (
        not is_workspace
        and check_shared_mode_bits
        and os.name != "nt"
        and entry.in_session_shared
        and (st.st_mode & 0o222) != 0
    ):
        return (
            f"Protected session read-only file had write permissions re-enabled "
            f"(mode `{oct(st.st_mode & 0o777)}`): `{path}`.",
            None,
        )
    if st.st_size != entry.size_bytes:
        if is_workspace:
            return (
                f"{prefix} file `{workspace_rel}` size changed "
                f"({entry.size_bytes} -> {st.st_size} bytes).",
                None,
            )
        return (
            f"{prefix} file size changed ({entry.size_bytes} -> {st.st_size} bytes): `{path}`.",
            None,
        )
    digest = _compute_file_digest(
        path,
        size_bytes=st.st_size,
        mtime_ns=st.st_mtime_ns,
        full_hash=entry.in_session_shared or not entry.sha256.startswith("chunked:"),
    )
    if digest != entry.sha256:
        if is_workspace:
            return f"{prefix} file `{workspace_rel}` content SHA-256 mismatch.", None
        return f"{prefix} file content SHA-256 mismatch: `{path}`.", None
    return None, resolved


def _set_shared_permissions(
    session_directory: Path,
    manifest: ReadonlyIntegrityManifest | None,
    *,
    writable: bool,
) -> None:
    if manifest is None:
        return
    session_root = session_directory.resolve()
    shared_root = (session_root / "shared").resolve()
    dirs = sorted(manifest.locked_shared_dirs, key=len, reverse=not writable)
    if writable:
        for raw_dir in dirs:
            dpath = _resolve_manifest_path(session_root, raw_dir, in_session_shared=True)
            if (
                not dpath.is_symlink()
                and dpath.is_dir()
                and dpath.resolve() != shared_root
                and dpath.resolve().is_relative_to(shared_root)
            ):
                with suppress(OSError):
                    os.chmod(dpath, 0o700)
    for entry in manifest.entries:
        if entry.in_session_shared:
            fpath = _resolve_manifest_path(session_root, entry.path, in_session_shared=True)
            if (
                not fpath.is_symlink()
                and fpath.is_file()
                and fpath.resolve().is_relative_to(session_root)
            ):
                effective_writable = writable or _is_excluded_shared_entry(fpath, shared_root)
                with suppress(OSError):
                    os.chmod(
                        fpath,
                        (0o700 if entry.is_executable else 0o600)
                        if effective_writable
                        else (0o555 if entry.is_executable else 0o444),
                    )
    if not writable:
        for raw_dir in dirs:
            dpath = _resolve_manifest_path(session_root, raw_dir, in_session_shared=True)
            if (
                not dpath.is_symlink()
                and dpath.is_dir()
                and dpath.resolve() != shared_root
                and dpath.resolve().is_relative_to(shared_root)
            ):
                with suppress(OSError):
                    os.chmod(dpath, 0o555)


def _is_abs_posix_or_drive(norm_path: str) -> bool:
    return norm_path.startswith("/") or (
        len(norm_path) >= 2 and norm_path[0].isalpha() and norm_path[1] == ":"
    )


def _split_shared_tail(norm_path: str) -> tuple[str, str] | None:
    trimmed = norm_path.rstrip("/")
    if trimmed.endswith("/shared"):
        return trimmed[: -len("/shared")], "shared"
    if "/shared/" in trimmed:
        prefix, tail = trimmed.rsplit("/shared/", 1)
        clean_tail = tail.lstrip("/")
        return prefix, (f"shared/{clean_tail}" if clean_tail else "shared")
    return None


def _resolve_manifest_path(
    session_root: Path,
    raw_path: str,
    *,
    in_session_shared: bool = False,
) -> Path:
    cleaned = raw_path.strip()
    norm = cleaned.replace("\\", "/")
    if not _is_abs_posix_or_drive(norm):
        return session_root / norm
    cand = Path(cleaned)
    if (pair := _split_shared_tail(norm)) is not None:
        rebased = session_root / pair[1]
        if in_session_shared:
            with suppress(OSError):
                if cand.exists() and cand.resolve().is_relative_to(session_root):
                    return cand
            return rebased
        if not cand.exists() and rebased.exists():
            return rebased
    return cand


def _expand_contract_session_tokens(
    raw: str,
    *,
    session_root: Path,
    shared_root: Path,
) -> str:
    """Expand `{shared_dir}`, `{session_dir}`, `$FRSI_SHARED_DIR`, and `$FRSI_SESSION_DIR` tokens."""
    shared_str = str(shared_root)
    session_str = str(session_root)
    return (
        raw.replace("{shared_dir}", shared_str)
        .replace("${FRSI_SHARED_DIR}", shared_str)
        .replace("$FRSI_SHARED_DIR", shared_str)
        .replace("{session_dir}", session_str)
        .replace("${FRSI_SESSION_DIR}", session_str)
        .replace("$FRSI_SESSION_DIR", session_str)
    )


def _is_sealable_session_path(target: Path, *, session_root: Path, shared_root: Path) -> bool:
    """Return `True` for `shared/`, `runtime/private_eval/splits/`, or non-mutable `<session>/` files."""
    if target == shared_root or target.is_relative_to(shared_root):
        return True
    if not target.is_relative_to(session_root) or target == session_root:
        return False
    rel_parts = target.relative_to(session_root).parts
    if len(rel_parts) >= 3 and rel_parts[:3] == ("runtime", PRIVATE_EVAL_SUBDIR, "splits"):
        return True
    return bool(rel_parts and rel_parts[0] not in _MUTABLE_SESSION_TOP_DIRS)


def _extract_explicit_workspace_readonly_relpath(raw_entry: str) -> str | None:
    """Return normalized workspace-relative path for `{workspace}/...` or `$FRSI_WORKSPACE/...`."""
    norm = raw_entry.strip().replace("\\", "/")
    if norm in ("{workspace}", "${FRSI_WORKSPACE}", "$FRSI_WORKSPACE"):
        raise ValueError(
            f"Declared `readonly_paths` entry `{raw_entry}` must name a specific file or "
            "subdirectory inside `{workspace}/...` rather than the entire mutable workspace root."
        )
    for prefix in _WORKSPACE_READONLY_TOKEN_PREFIXES:
        if norm.startswith(prefix):
            raw_rel = norm[len(prefix) :].strip("/")
            rel = PurePosixPath(raw_rel).as_posix() if raw_rel else ""
            if (
                not rel
                or rel == "."
                or ".." in PurePosixPath(rel).parts
                or _is_abs_posix_or_drive(rel)
            ):
                raise ValueError(
                    f"Declared `readonly_paths` entry `{raw_entry}` must be a clean relative path "
                    "inside `{workspace}/` without `..`."
                )
            return rel
    return None


def _resolve_reference_workspace_candidates(session_root: Path) -> tuple[Path, ...]:
    """Return prioritized baseline/source workspace roots (`#0` checkout -> `workspaces/0-*` -> `workflow.json`)."""
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _push(raw: str | Path | None) -> None:
        if not raw:
            return
        expanded = safe_expanduser(raw)
        if expanded is None:
            return
        with suppress(OSError, ValueError):
            p = expanded.resolve()
            if p.is_dir() and p != session_root and p not in seen:
                seen.add(p)
                candidates.append(p)

    db_path = session_root / "explorations" / "lineage.sqlite3"
    if db_path.is_file():
        with suppress(OSError, sqlite3.Error):
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
            try:
                row = conn.execute(
                    "SELECT code_workspace_path FROM explorations WHERE exploration_id = ? LIMIT 1",
                    (BASELINE_ID,),
                ).fetchone()
                if row and isinstance(row[0], str) and row[0].strip():
                    _push(row[0].strip())
            finally:
                conn.close()

    workspaces_dir = session_root / "workspaces"
    if workspaces_dir.is_dir():
        with suppress(OSError):
            for child in sorted(workspaces_dir.iterdir()):
                if child.is_dir() and (
                    child.name == BASELINE_ID or child.name.startswith(f"{BASELINE_ID}-")
                ):
                    _push(child)

    wf_record = session_root / "runtime" / "workflow.json"
    if wf_record.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            payload = json.loads(wf_record.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping):
                for key in ("working_directory", "agent_working_directory"):
                    raw_dir = payload.get(key)
                    if isinstance(raw_dir, str) and raw_dir.strip():
                        _push(raw_dir.strip())
    return tuple(candidates)


def _collect_contract_readonly_roots(
    session_root: Path,
    contract: DeterministicEvalContract,
) -> tuple[list[Path], list[tuple[str, Path, Path]]]:
    shared_root = (session_root / "shared").resolve()
    runtime_root = (session_root / "runtime").resolve()
    private_eval_dir_root = (runtime_root / PRIVATE_EVAL_SUBDIR).resolve()
    resolved_roots: list[Path] = []
    seen: set[Path] = set()
    workspace_roots: list[tuple[str, Path, Path]] = []
    seen_ws_rels: set[str] = set()
    ref_workspaces: tuple[Path, ...] | None = None

    def _get_ref_workspaces() -> tuple[Path, ...]:
        nonlocal ref_workspaces
        if ref_workspaces is None:
            ref_workspaces = _resolve_reference_workspace_candidates(session_root)
        return ref_workspaces

    def _add(raw_path: Path, *, explicit: bool) -> None:
        if raw_path.is_symlink():
            target = raw_path.resolve()
            if raw_path.parent.resolve().is_relative_to(session_root) and not target.is_relative_to(
                session_root
            ):
                raise ValueError(
                    f"Read-only path `{raw_path}` is a symlink escaping `{session_root}`."
                )
        if explicit:
            resolved_explicit = raw_path.resolve()
            if resolved_explicit in (runtime_root, private_eval_dir_root):
                rel_bad = resolved_explicit.relative_to(session_root).as_posix()
                raise ValueError(
                    f"Declared `readonly_paths` entry `{raw_path}` targets mutable session "
                    f"directory `{rel_bad}`, which receives per-run runtime state and "
                    f"per-candidate `$FRSI_PRIVATE_EVAL_DIR` traces. Seal frozen blind holdout "
                    f"splits under `runtime/{PRIVATE_EVAL_SUBDIR}/splits` instead."
                )
        if not raw_path.exists():
            if explicit:
                raise ValueError(f"Declared `readonly_paths` entry does not exist: `{raw_path}`.")
            return
        canonical = raw_path.resolve()
        if canonical == shared_root:
            for child in sorted(shared_root.iterdir()):
                if not _is_excluded_shared_entry(child, shared_root):
                    _add(child, explicit=False)
            return
        if canonical.is_relative_to(shared_root) and _is_excluded_shared_entry(
            canonical, shared_root
        ):
            return
        if canonical not in seen:
            seen.add(canonical)
            resolved_roots.append(canonical)

    def _first_symlink_component(target: Path, stop_root: Path) -> Path | None:
        cur = target
        while cur != stop_root and cur != cur.parent:
            if cur.is_symlink():
                return cur
            cur = cur.parent
        return None

    def _try_add_workspace_rel(rel_posix: str, *, raw_entry: str) -> bool:
        for ws_root in _get_ref_workspaces():
            cand = ws_root / rel_posix
            sym_component = _first_symlink_component(cand, ws_root)
            if not cand.exists() and sym_component is None:
                continue
            if sym_component is not None:
                if not cand.exists():
                    raise ValueError(
                        f"Workspace read-only path `{raw_entry}` (`{cand}`) is a broken symlink."
                    )
                target = cand.resolve()
                if not target.is_relative_to(ws_root):
                    raise ValueError(
                        f"Workspace read-only path `{raw_entry}` (`{cand}`) is a symlink escaping `{ws_root}`."
                    )
                resolved_rel = target.relative_to(ws_root).as_posix()
                sym_rel = sym_component.relative_to(ws_root).as_posix()
                raise ValueError(
                    f"Workspace read-only path `{raw_entry}` traverses symlink `{sym_rel}`; "
                    f"list the resolved relative target path `{resolved_rel}` directly in `readonly_paths`."
                )
            canonical = cand.resolve()
            if not canonical.is_relative_to(ws_root):
                raise ValueError(
                    f"Workspace read-only path `{raw_entry}` (`{cand}`) escapes `{ws_root}`."
                )
            if rel_posix not in seen_ws_rels:
                seen_ws_rels.add(rel_posix)
                workspace_roots.append((rel_posix, canonical, ws_root))
            return True
        return False

    readonly_errors: list[str] = []
    for raw_entry in contract.readonly_paths:
        try:
            explicit_ws_rel = _extract_explicit_workspace_readonly_relpath(raw_entry)
            if explicit_ws_rel is not None:
                if not _try_add_workspace_rel(explicit_ws_rel, raw_entry=raw_entry):
                    checked = (
                        ", ".join(f"`{w}`" for w in _get_ref_workspaces())
                        or "(no baseline workspace provisioned yet)"
                    )
                    readonly_errors.append(
                        f"Declared workspace `readonly_paths` entry `{raw_entry}` does not exist under "
                        f"reference workspace(s): {checked}."
                    )
                continue

            expanded_entry = _expand_contract_session_tokens(
                raw_entry,
                session_root=session_root,
                shared_root=shared_root,
            )
            p = safe_expanduser(expanded_entry)
            if p is None:
                readonly_errors.append(
                    f"Declared `readonly_paths` entry `{raw_entry}` could not be expanded as a valid path."
                )
                continue
            if p.is_absolute():
                _add(p, explicit=True)
                continue

            raw_rel = expanded_entry.replace("\\", "/").strip("/")
            rel_posix = PurePosixPath(raw_rel).as_posix() if raw_rel else ""
            if not rel_posix or rel_posix == "." or ".." in PurePosixPath(rel_posix).parts:
                readonly_errors.append(
                    f"Declared relative `readonly_paths` entry `{raw_entry}` must not be empty or contain `..`."
                )
                continue
            session_cand = session_root / rel_posix
            if (
                session_cand.exists()
                or rel_posix in ("shared", f"runtime/{PRIVATE_EVAL_SUBDIR}")
                or rel_posix.startswith("shared/")
            ):
                _add(session_cand, explicit=True)
                continue
            if _try_add_workspace_rel(rel_posix, raw_entry=raw_entry):
                continue
            if rel_posix == "runtime":
                _add(session_cand, explicit=True)
                continue
            checked_ws = ", ".join(f"`{w / rel_posix}`" for w in _get_ref_workspaces())
            ws_clause = f" or baseline workspace ({checked_ws})" if checked_ws else ""
            readonly_errors.append(
                f"Declared `readonly_paths` entry `{raw_entry}` does not exist under session root "
                f"(`{session_cand}`){ws_clause}. Use `shared/...` / `{{shared_dir}}/...` for session "
                "assets, `{workspace}/...` (or a path present in `#0`'s workspace) for per-candidate "
                "read-only paths, or an absolute host path for external truth files."
            )
        except ValueError as err:
            readonly_errors.append(str(err))

    if readonly_errors:
        raise ValueError(
            readonly_errors[0]
            if len(readonly_errors) == 1
            else "Multiple `readonly_paths` resolution errors:\n- " + "\n- ".join(readonly_errors)
        )

    for cmd in contract.all_commands():
        if not cmd:
            continue
        for match in _SHARED_SCRIPT_REF_RE.finditer(cmd):
            rel = match.group(1).strip().rstrip("'\";,)")
            if rel and ".." not in Path(rel).parts:
                _add(shared_root / rel, explicit=False)
        for match in _SESSION_SCRIPT_REF_RE.finditer(cmd):
            rel = match.group(1).strip().rstrip("'\";,)")
            if rel and ".." not in Path(rel).parts:
                cand_sess_path = session_root / rel
                if cand_sess_path.exists() and _is_sealable_session_path(
                    cand_sess_path.resolve(),
                    session_root=session_root,
                    shared_root=shared_root,
                ):
                    _add(cand_sess_path, explicit=False)
        expanded_cmd = _expand_contract_session_tokens(
            cmd,
            session_root=session_root,
            shared_root=shared_root,
        )
        with suppress(ValueError):
            for tok in shlex.split(expanded_cmd, posix=(sys.platform != "win32")):
                candidates = (tok, tok.split("=", 1)[1]) if "=" in tok else (tok,)
                for raw_cand in candidates:
                    clean_tok = raw_cand.strip().strip("'\"").rstrip(";,)")
                    if not clean_tok or "{" in clean_tok or "$" in clean_tok:
                        continue
                    with suppress(OSError):
                        tp = Path(clean_tok)
                        resolved_tp = (tp if tp.is_absolute() else (session_root / tp)).resolve()
                        if resolved_tp.exists() and _is_sealable_session_path(
                            resolved_tp,
                            session_root=session_root,
                            shared_root=shared_root,
                        ):
                            _add(resolved_tp, explicit=False)
    return resolved_roots, workspace_roots


def _is_python_bytecode_path(path: Path) -> bool:
    """Return `True` for `__pycache__` directories or `.pyc`/`.pyo` bytecode artifacts."""
    return path.suffix.lower() in _BYTECODE_SUFFIXES or "__pycache__" in path.parts


def _is_ephemeral_readonly_cache_entry(path: Path, root: Path) -> bool:
    """Skip ephemeral bytecode/tooling caches created inside any protected read-only directory."""
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        return False
    if not rel_parts:
        return False
    if any(p in _READONLY_CACHE_DIRS or ".tmp-" in p for p in rel_parts):
        return True
    return path.suffix.lower() in _BYTECODE_SUFFIXES


def _is_excluded_shared_entry(path: Path, shared_root: Path) -> bool:
    try:
        rel_parts = path.relative_to(shared_root).parts
    except ValueError:
        return False
    if not rel_parts or rel_parts[0] == "messages":
        return True
    if len(rel_parts) == 1 and rel_parts[0] in _EXCLUDED_SHARED_STIGMERGY_NAMES:
        return True
    return any(p == "__pycache__" or p.startswith(".") or ".tmp-" in p for p in rel_parts)


def _walk_protected_files(
    root: Path,
    *,
    shared_root: Path,
    workspace_readonly: bool = False,
) -> list[Path]:
    in_shared = (not workspace_readonly) and (
        root == shared_root or root.is_relative_to(shared_root)
    )
    collected: list[Path] = []
    for dirpath_str, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        cur_dir = Path(dirpath_str)
        kept: list[str] = []
        for dname in sorted(dirnames):
            cdir = cur_dir / dname
            if _is_ephemeral_readonly_cache_entry(cdir, root):
                continue
            if in_shared and _is_excluded_shared_entry(cdir, shared_root):
                continue
            if cdir.is_symlink():
                raise ValueError(
                    f"Symlink directory `{cdir}` is not permitted inside protected `{root}`."
                )
            kept.append(dname)
        dirnames[:] = kept
        for fname in sorted(filenames):
            cfile = cur_dir / fname
            if _is_ephemeral_readonly_cache_entry(cfile, root):
                continue
            if in_shared and _is_excluded_shared_entry(cfile, shared_root):
                continue
            if cfile.is_symlink() and (in_shared or not cfile.resolve().is_relative_to(root)):
                raise ValueError(f"Symlink `{cfile}` is not permitted inside protected `{root}`.")
            if stat.S_ISREG(os.lstat(cfile).st_mode):
                collected.append(cfile.resolve())
    return collected


def _compute_file_digest(path: Path, *, size_bytes: int, mtime_ns: int, full_hash: bool) -> str:
    if full_hash or size_bytes <= _LARGE_EXTERNAL_FILE_BYTES:
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(262_144):
                hasher.update(chunk)
        return hasher.hexdigest()
    head, tail = hashlib.sha256(), hashlib.sha256()
    with path.open("rb") as stream:
        head.update(stream.read(_EXTERNAL_SAMPLE_CHUNK_BYTES))
        stream.seek(max(0, size_bytes - _EXTERNAL_SAMPLE_CHUNK_BYTES))
        tail.update(stream.read(_EXTERNAL_SAMPLE_CHUNK_BYTES))
    return f"chunked:{head.hexdigest()[:24]}:{tail.hexdigest()[:24]}:{mtime_ns}"
