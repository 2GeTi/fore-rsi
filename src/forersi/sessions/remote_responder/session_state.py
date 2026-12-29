# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Remote session discovery, relocation detection, state reconciliation, and scope routing.

Owns ForeRSI session layout semantics on the remote host: reading `sessions.sqlite3` bindings,
listing sessions, detecting relocated/copied directories, reconciling workflow state against live
PIDs, discovering managed `@inner/` sessions, and validating target subworkflow directories against
path traversal or symlink escapes.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path

from .host_env import is_remote_process_alive
from .primitives import (
    INNER_MIRROR_PREFIX,
    is_foreign_os_path,
    open_readonly_sqlite,
    read_json_dict,
    remote_path_is_inside,
    remote_user_state_directory,
    safe_expanduser,
    strip_prefix,
)

__all__ = [
    "discover_remote_managed_inner_directories",
    "is_remote_relocated_session_directory",
    "list_remote_sessions_table",
    "reconcile_remote_workflow_record",
    "resolve_remote_session_directory",
    "resolve_target_workflow_directory",
]


def reconcile_remote_workflow_record(
    raw_record: Mapping[str, object],
    *,
    session_directory: Path | None = None,
) -> tuple[dict[str, object], str, bool]:
    """Reconcile `state` and `standby_live` against actual remote host PIDs and directory ownership.

    Returns `(reconciled_record, effective_state, standby_live)` without mutating `raw_record`.
    """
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
        marker_data = read_json_dict(root / "runtime" / ".host-location.json")
        if marker_data and isinstance(marker_data.get("host_location"), str):
            if root == root_session:
                has_root_marker = True
            if marker_data["host_location"] != f"{current_hostname}:{root}":
                return True
    root_record = (
        read_json_dict(root_session / "runtime" / "workflow.json") or {}
        if is_subworkflow
        else raw_record
    )
    saved_name = root_record.get("session_name")
    if isinstance(saved_name, str) and saved_name and saved_name != root_session.name:
        return True
    if has_root_marker:
        return False
    if _detect_remote_unmarked_relocation(root_session, root_record):
        return True
    if is_subworkflow:
        return _detect_remote_unmarked_relocation(resolved, raw_record)
    return False


def discover_remote_managed_inner_directories(session_directory: Path) -> list[tuple[str, Path]]:
    """Return up to 2 recent managed inner `(session_name, directory)` pairs for outer RSI sessions."""
    ckpt = read_json_dict(session_directory / "runtime" / "workflow" / "checkpoint.json")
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
    session_resolved = session_directory.resolve()
    found: list[tuple[str, Path]] = []
    seen_dirs: set[Path] = set()
    seen_names: set[str] = set()
    for raw_ref in refs:
        leaf = raw_ref.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        cand = safe_expanduser(raw_ref)
        candidates: list[Path] = []
        if cand is not None and cand.is_absolute():
            candidates.append(cand)
        if leaf and leaf not in (".", ".."):
            candidates.append(output_root / leaf)
        for cpath in candidates:
            with suppress(OSError):
                resolved = cpath.resolve()
                if (
                    resolved != session_resolved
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


def resolve_target_workflow_directory(
    session_directory: Path,
    raw_subworkflow: object,
) -> Path | None:
    """Resolve root `session_directory`, `subworkflows/<name>`, or `@inner/<name>[/subworkflows/<child>]`.

    Rejects traversal tokens (`.`, `..`, embedded separators) and symlinks escaping `subworkflows/`.
    """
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
        scope = tail
    subworkflow_name = strip_prefix(scope, "subworkflows/")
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


def list_remote_sessions_table(explicit_output_dir: str | None) -> list[list[str]]:
    """Collect `[session_name, workflow_name, workflow_state, remote_status]` rows on this host."""
    bindings = _read_remote_session_bindings()
    if explicit_output_dir:
        expanded_output = safe_expanduser(explicit_output_dir)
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
            record_data = read_json_dict(child_directory / "runtime" / "workflow.json")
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
    bindings = _read_remote_session_bindings()
    candidates: list[Path] = []
    expanded_explicit: Path | None = None
    if explicit_output_dir:
        expanded_explicit = safe_expanduser(explicit_output_dir)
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


def _read_remote_session_bindings() -> dict[str, Path]:
    """Read `session_name -> output_dir` mappings from the remote `sessions.sqlite3` index."""
    session_index_file = remote_user_state_directory() / "sessions.sqlite3"
    if not session_index_file.is_file():
        return {}
    bindings: dict[str, Path] = {}
    try:
        with open_readonly_sqlite(session_index_file, timeout=5.0) as connection:
            cursor = connection.execute("SELECT session_name, output_dir FROM sessions")
            try:
                for name, directory in cursor.fetchall():
                    bindings[str(name)] = Path(str(directory))
            finally:
                cursor.close()
    except (OSError, sqlite3.Error, ValueError):
        pass
    return bindings


def _detect_remote_unmarked_relocation(
    session_root: Path,
    record: Mapping[str, object],
) -> bool:
    """Infer cross-directory or cross-host relocation when `.host-location.json` is absent."""
    runtime_dir = session_root / "runtime"
    subworkflows_payload = read_json_dict(runtime_dir / "subworkflows.json")
    raw_subworkflows = subworkflows_payload.get("subworkflows")
    if isinstance(raw_subworkflows, list):
        for entry in raw_subworkflows:
            if not isinstance(entry, dict):
                continue
            raw_subworkflow_dir = str(entry.get("directory") or "").strip()
            if raw_subworkflow_dir and (
                (sub_path := safe_expanduser(raw_subworkflow_dir)) is None
                or not remote_path_is_inside(sub_path, session_root)
            ):
                return True

    database_path = session_root / "explorations" / "lineage.sqlite3"
    if database_path.is_file():
        rows: list[tuple[object, object]] = []
        try:
            with open_readonly_sqlite(database_path, timeout=5.0) as connection:
                cursor = connection.execute(
                    "SELECT exploration_id, code_workspace_path FROM explorations "
                    "WHERE code_workspace_path IS NOT NULL AND code_workspace_path != ''"
                )
                try:
                    rows = cursor.fetchall()
                finally:
                    cursor.close()
        except (OSError, sqlite3.Error, ValueError):
            rows = []
        for exploration_id, raw_workspace_path in rows:
            workspace_path_text = str(raw_workspace_path).strip()
            if not workspace_path_text:
                continue
            ws_expanded = safe_expanduser(workspace_path_text)
            normalized_workspace = workspace_path_text.replace("\\", "/").rstrip("/")
            if "/workspaces/" in normalized_workspace:
                workspace_leaf = normalized_workspace.rsplit("/workspaces/", 1)[1]
                if (
                    workspace_leaf
                    and "/" not in workspace_leaf
                    and (
                        ws_expanded is None or not remote_path_is_inside(ws_expanded, session_root)
                    )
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
    if _has_relocated_harness_links(harnesses_dir, session_root):
        return True

    active_payload = read_json_dict(runtime_dir / "active_workflow.json")
    if active_payload:
        effective_key = (
            "workflow_dir" if active_payload.get("status") == "active" else "fallback_dir"
        )
        for dir_key in ("workflow_dir", "fallback_dir", "previous_workflow_dir"):
            active_dir = str(active_payload.get(dir_key) or "").strip()
            if not active_dir:
                continue
            active_expanded = safe_expanduser(active_dir)
            if (
                dir_key == effective_key
                and (active_expanded is None or not active_expanded.is_dir())
            ) or (
                _remote_path_has_session_internal_marker(active_dir, session_root)
                and (
                    active_expanded is None
                    or not remote_path_is_inside(active_expanded, session_root)
                )
            ):
                return True

    working_dir = record.get("working_directory")
    if isinstance(working_dir, str) and working_dir.strip():
        wd_expanded = safe_expanduser(working_dir)
        if wd_expanded is None or not wd_expanded.is_dir():
            return True

    cache_dir = record.get("cache_dir")
    if (
        isinstance(cache_dir, str)
        and cache_dir.strip()
        and not _remote_is_usable_cache_dir(cache_dir)
    ):
        return True

    saved_task = record.get("task")
    if isinstance(saved_task, str) and saved_task.strip():
        task_candidate = safe_expanduser(saved_task)
        if task_candidate is None or not task_candidate.is_file():
            return True
        if _remote_path_has_session_internal_marker(
            saved_task, session_root
        ) and not remote_path_is_inside(task_candidate, session_root):
            return True

    saved_spec = str(record.get("workflow_spec") or "").strip()
    if saved_spec:
        spec_path_text = _strip_workflow_spec_class_suffix(saved_spec)
        spec_expanded = safe_expanduser(spec_path_text)
        if _remote_path_has_session_internal_marker(spec_path_text, session_root) and (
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


def _has_relocated_harness_links(harnesses_dir: Path, session_root: Path) -> bool:
    """Detect stale Claude transcript symlinks/hardlinks or Antigravity settings paths."""
    claude_dir = harnesses_dir / "claude"
    if claude_dir.is_dir():
        claude_marker = "/runtime/harnesses/claude/"
        with suppress(OSError):
            for session_file in claude_dir.glob("member-*.session"):
                parsed_session = read_json_dict(session_file)
                if not parsed_session:
                    continue
                raw_link = str(parsed_session.get("transcript_link") or "").strip()
                if not raw_link:
                    continue
                if is_foreign_os_path(raw_link):
                    return True
                link_path = safe_expanduser(raw_link)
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
    return False


def _remote_path_has_session_internal_marker(raw_path: str, session_root: Path) -> bool:
    """Return whether `raw_path` targets a ForeRSI-internal runtime subtree."""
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


def _remote_is_usable_cache_dir(raw_cache: str) -> bool:
    """Return whether `raw_cache` is a native-OS absolute path under a writable ancestor."""
    cleaned = raw_cache.strip()
    if not cleaned or is_foreign_os_path(cleaned):
        return False
    candidate = safe_expanduser(cleaned)
    if candidate is None or not candidate.is_absolute():
        return False
    probe = candidate
    while not probe.exists():
        if probe.parent == probe:
            return False
        probe = probe.parent
    return probe.is_dir() and os.access(probe, os.W_OK)


def _strip_workflow_spec_class_suffix(workflow_spec: str) -> str:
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
