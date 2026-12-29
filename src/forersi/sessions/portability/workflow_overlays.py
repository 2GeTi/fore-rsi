# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow overlay, archive history, and node `workflow_source` relocation rebasing.

Owns the `workflow_source_map` alias table and path-rebasing rules for
`runtime/workflow_archive/history.jsonl`, `runtime/active_workflow.json` (including rollback
snapshots and host-workflow fallback disambiguation), and `ExplorationItem.workflow_source`.
Depends only on `portability.records` for shared JSON I/O and safe segment checks.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from loguru import logger

from forersi.config import WorkflowConfig
from forersi.sessions.location import (
    PORTABLE_ACTIVE_WORKFLOW_DIR_NAME,
    is_inside,
    looks_like_workflow_path_spec,
    rebase_session_internal_path,
    rebase_workflow_spec,
    resolve_archived_workflow_source,
    resolve_local_workflow_spec_dir,
    resolve_session_workspace_subpath,
    split_workflow_spec_class_suffix,
)
from forersi.sessions.portability.records import (
    is_safe_single_segment,
    read_optional_json_dict,
    write_rebased_json_dict,
)
from forersi.utils.paths import safe_expanduser, write_private_text

__all__ = [
    "rebase_active_workflow_record",
    "rebase_node_workflow_source",
    "rebase_workflow_archive_history",
    "register_workflow_source_alias",
]


def register_workflow_source_alias(
    workflow_source_map: dict[str, str],
    raw_source: str,
    target_source: str,
) -> None:
    """Index normalized directory and `workflow.py` forms of `raw_source -> target_source`."""
    cleaned = raw_source.strip()
    if not cleaned or not target_source:
        return
    workflow_source_map[cleaned] = target_source
    stripped_path, _ = split_workflow_spec_class_suffix(cleaned)
    stripped = stripped_path.replace("\\", "/").rstrip("/")
    workflow_source_map[stripped] = target_source
    if stripped.endswith("/workflow.py"):
        workflow_source_map[stripped[: -len("/workflow.py")]] = target_source
    else:
        workflow_source_map[f"{stripped}/workflow.py"] = target_source


def rebase_workflow_archive_history(
    session_root: Path,
    *,
    workflow_source_map: dict[str, str],
    output_root: Path | None = None,
    relocated_copy: bool = False,
    name_changed: bool = False,
    prior_session_name: str | None = None,
) -> bool:
    """Rebase `runtime/workflow_archive/history.jsonl` and index archived workflow directory aliases."""
    history_path = (
        session_root / WorkflowConfig.RUNTIME_DIR_NAME / "workflow_archive" / "history.jsonl"
    )
    if not history_path.is_file():
        return True
    try:
        raw_lines = history_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        logger.warning("Failed to read {} during relocation rebase: {}", history_path, error)
        return False
    effective_output_root = (output_root or session_root.parent).resolve()
    updated_lines: list[str] = []
    changed = False
    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            entry = json.loads(stripped)
        except json.JSONDecodeError:
            updated_lines.append(stripped)
            continue
        if not isinstance(entry, dict):
            updated_lines.append(stripped)
            continue

        archived_raw = str(entry.get("archived_workflow_dir") or "").strip()
        rebased_archived = ""
        if archived_raw:
            rebased_archived = rebase_session_internal_path(archived_raw, session_root)
            if rebased_archived != archived_raw:
                entry["archived_workflow_dir"] = rebased_archived
                changed = True

        previous_spec = str(entry.get("previous_workflow_spec") or "").strip()
        if previous_spec:
            if rebased_archived and Path(rebased_archived).is_dir():
                register_workflow_source_alias(workflow_source_map, previous_spec, rebased_archived)
            rebased_previous = _rebase_archive_entry_path(
                previous_spec,
                session_root=session_root,
                output_root=effective_output_root,
                relocated_copy=relocated_copy,
                name_changed=name_changed,
                prior_session_name=prior_session_name,
                preserve_class_suffix=True,
            )
            if rebased_previous != previous_spec:
                entry["previous_workflow_spec"] = rebased_previous
                changed = True
                if rebased_archived and Path(rebased_archived).is_dir():
                    register_workflow_source_alias(
                        workflow_source_map, rebased_previous, rebased_archived
                    )

        next_raw = str(entry.get("next_workflow_dir") or "").strip()
        if next_raw:
            rebased_next = _rebase_archive_entry_path(
                next_raw,
                session_root=session_root,
                output_root=effective_output_root,
                relocated_copy=relocated_copy,
                name_changed=name_changed,
                prior_session_name=prior_session_name,
                preserve_class_suffix=False,
            )
            if rebased_next != next_raw:
                entry["next_workflow_dir"] = rebased_next
                changed = True

        updated_lines.append(json.dumps(entry, ensure_ascii=False))
    if changed:
        try:
            write_private_text(
                history_path,
                "\n".join(updated_lines) + "\n",
                newline="\n",
            )
        except OSError as error:
            logger.warning("Failed to write rebased {}: {}", history_path, error)
            return False
    return True


def rebase_active_workflow_record(
    session_root: Path,
    *,
    output_root: Path,
    fallback_workflow_name: str,
    prefer_portable_overlay: bool = False,
    name_changed: bool = False,
    workflow_source_map: dict[str, str] | None = None,
    prior_session_name: str | None = None,
) -> bool:
    """Rebase or retire broken cross-machine paths in `<session>/runtime/active_workflow.json`."""
    runtime_dir = session_root / WorkflowConfig.RUNTIME_DIR_NAME
    active_path = runtime_dir / "active_workflow.json"
    payload, read_ok = read_optional_json_dict(
        active_path,
        label="active workflow record",
        reject_non_dict=False,
    )
    if not read_ok:
        return False
    if payload is None:
        return True
    changed = False
    is_active_status = payload.get("status") == "active"
    portable_active = runtime_dir / PORTABLE_ACTIVE_WORKFLOW_DIR_NAME

    workflow_dir = str(payload.get("workflow_dir") or "").strip()
    if workflow_dir:
        resolved_dir = _rebase_single_overlay_dir_field(
            workflow_dir,
            session_root=session_root,
            output_root=output_root,
            fallback_workflow_name=fallback_workflow_name,
            portable_active=portable_active,
            allow_portable_active=is_active_status,
            prefer_portable_overlay=prefer_portable_overlay,
            name_changed=name_changed,
            workflow_source_map=workflow_source_map,
            prior_session_name=prior_session_name,
        )
        if resolved_dir is not None:
            if (
                workflow_source_map is not None
                and _lookup_mapped_workflow_dir(workflow_dir, workflow_source_map) is None
            ):
                register_workflow_source_alias(workflow_source_map, workflow_dir, str(resolved_dir))
            if str(resolved_dir) != workflow_dir:
                payload["workflow_dir"] = str(resolved_dir)
                changed = True
        elif is_active_status:
            try:
                active_path.unlink(missing_ok=True)
            except OSError as error:
                logger.warning(
                    "Failed to remove unresolvable active overlay record {}: {}",
                    active_path,
                    error,
                )
                return False
            return True
        else:
            rebased_missing = _rebase_co_relocated_workspace_path_string(
                workflow_dir,
                session_root=session_root,
                output_root=output_root,
                name_changed=name_changed,
                prior_session_name=prior_session_name,
            ) or rebase_session_internal_path(workflow_dir, session_root)
            if rebased_missing != workflow_dir:
                payload["workflow_dir"] = rebased_missing
                changed = True

    raw_host_spec = str(payload.get("host_workflow_spec") or "").strip()
    raw_host_norm = (
        split_workflow_spec_class_suffix(raw_host_spec)[0].replace("\\", "/").rstrip("/")
        if raw_host_spec
        else ""
    )
    for aux_key, use_portable in (
        ("fallback_dir", not is_active_status),
        ("previous_workflow_dir", False),
        ("snapshot_dir", False),
        ("fallback_snapshot_dir", False),
        ("previous_snapshot_dir", False),
    ):
        raw_aux = str(payload.get(aux_key) or "").strip()
        if not raw_aux:
            continue
        raw_aux_norm = split_workflow_spec_class_suffix(raw_aux)[0].replace("\\", "/").rstrip("/")
        matches_host_root = bool(
            raw_host_norm
            and raw_aux_norm
            and (
                raw_aux_norm == raw_host_norm
                or f"{raw_aux_norm}/workflow.py" == raw_host_norm
                or raw_aux_norm == f"{raw_host_norm}/workflow.py"
            )
        )
        effective_use_portable = use_portable and not matches_host_root
        resolved_aux = _rebase_single_overlay_dir_field(
            raw_aux,
            session_root=session_root,
            output_root=output_root,
            fallback_workflow_name=fallback_workflow_name,
            portable_active=portable_active,
            allow_portable_active=effective_use_portable,
            prefer_portable_overlay=prefer_portable_overlay,
            name_changed=name_changed,
            workflow_source_map=workflow_source_map,
            prior_session_name=prior_session_name,
        )
        if resolved_aux is not None:
            if (
                workflow_source_map is not None
                and _lookup_mapped_workflow_dir(raw_aux, workflow_source_map) is None
            ):
                register_workflow_source_alias(workflow_source_map, raw_aux, str(resolved_aux))
            if str(resolved_aux) != raw_aux:
                payload[aux_key] = str(resolved_aux)
                changed = True
        elif aux_key == "previous_workflow_dir":
            next_prev = _rebase_co_relocated_workspace_path_string(
                raw_aux,
                session_root=session_root,
                output_root=output_root,
                name_changed=name_changed,
                prior_session_name=prior_session_name,
            )
            if payload.get(aux_key) != next_prev:
                payload[aux_key] = next_prev
                changed = True
        else:
            payload[aux_key] = None
            changed = True

    if raw_host_spec:
        rebased_host = rebase_workflow_spec(
            raw_host_spec,
            fallback_workflow_name=fallback_workflow_name,
            session_root=session_root,
            output_root=output_root,
            prefer_portable=prefer_portable_overlay,
            prior_session_name=prior_session_name,
            allow_co_relocated_sibling=not name_changed,
        )
        if rebased_host != raw_host_spec:
            payload["host_workflow_spec"] = rebased_host
            changed = True
    if changed:
        return write_rebased_json_dict(active_path, payload, label="active workflow record")
    return True


def rebase_node_workflow_source(
    raw_source: str,
    *,
    session_root: Path,
    prefer_portable: bool,
    workflow_source_map: Mapping[str, str],
    output_root: Path,
    prior_session_name: str | None = None,
) -> str:
    """Rebase a node's pinned `ExplorationItem.workflow_source` onto portable or archived workflow dirs."""
    cleaned = raw_source.strip()
    if not cleaned:
        return raw_source
    source_path_text, _ = split_workflow_spec_class_suffix(cleaned)
    rebased_internal = rebase_session_internal_path(source_path_text, session_root)
    if rebased_internal != source_path_text:
        return rebased_internal
    if not looks_like_workflow_path_spec(source_path_text):
        return raw_source
    local_dir = resolve_local_workflow_spec_dir(source_path_text)
    if local_dir is not None and not prefer_portable and is_inside(local_dir, session_root):
        return str(local_dir)
    expanded_source = safe_expanduser(source_path_text)
    if prefer_portable and (
        expanded_source is None or not is_inside(expanded_source, session_root)
    ):
        in_session_target = resolve_session_workspace_subpath(
            source_path_text,
            session_root=session_root,
            output_root=output_root,
            prior_session_name=prior_session_name,
            require_own_session=True,
        )
        if (
            in_session_target is not None
            and (resolved_in_session := resolve_local_workflow_spec_dir(str(in_session_target)))
            is not None
        ):
            return str(resolved_in_session)
    normalized_key = source_path_text.replace("\\", "/").rstrip("/")
    if prefer_portable or local_dir is None:
        mapped = workflow_source_map.get(cleaned) or workflow_source_map.get(normalized_key)
        if mapped:
            return mapped
        archived = resolve_archived_workflow_source(session_root, source_path_text)
        if archived is not None:
            return str(archived)
    if local_dir is None:
        workspace_target = resolve_session_workspace_subpath(
            source_path_text,
            session_root=session_root,
            output_root=output_root,
            prior_session_name=prior_session_name,
            require_own_session=False,
        )
        if (
            workspace_target is not None
            and (resolved_workspace := resolve_local_workflow_spec_dir(str(workspace_target)))
            is not None
        ):
            return str(resolved_workspace)
    return raw_source


def _lookup_mapped_workflow_dir(
    raw_dir: str,
    workflow_source_map: Mapping[str, str] | None,
) -> Path | None:
    """Resolve `raw_dir` through `workflow_source_map` when an archived/rebased directory exists."""
    if not raw_dir or not workflow_source_map:
        return None
    stripped_path, _ = split_workflow_spec_class_suffix(raw_dir.strip())
    normalized = stripped_path.replace("\\", "/").rstrip("/")
    for candidate_key in (raw_dir.strip(), normalized, f"{normalized}/workflow.py"):
        mapped_target = workflow_source_map.get(candidate_key)
        if mapped_target:
            resolved_mapped = resolve_local_workflow_spec_dir(mapped_target)
            if resolved_mapped is not None:
                return resolved_mapped
    return None


def _rebase_archive_entry_path(
    raw_value: str,
    *,
    session_root: Path,
    output_root: Path,
    relocated_copy: bool,
    name_changed: bool,
    prior_session_name: str | None,
    preserve_class_suffix: bool,
) -> str:
    """Rebase a `previous_workflow_spec` or `next_workflow_dir` field in `workflow_archive/history.jsonl`."""
    path_text, class_suffix = split_workflow_spec_class_suffix(raw_value)
    expanded = safe_expanduser(path_text)
    rebased = (
        _rebase_co_relocated_workspace_path_string(
            raw_value,
            session_root=session_root,
            output_root=output_root,
            name_changed=name_changed,
            prior_session_name=prior_session_name,
        )
        if relocated_copy or expanded is None or not expanded.exists()
        else None
    )
    if rebased is not None:
        return rebased
    if preserve_class_suffix:
        internal = rebase_session_internal_path(path_text, session_root)
        return f"{internal}{class_suffix}" if internal != path_text else raw_value
    return rebase_session_internal_path(raw_value, session_root)


def _rebase_co_relocated_workspace_path_string(
    raw_path: str,
    *,
    session_root: Path,
    output_root: Path,
    name_changed: bool,
    prior_session_name: str | None,
) -> str | None:
    """Rebase `raw_path` onto `session_root` or an existing co-relocated sibling session under `output_root`."""
    cleaned = raw_path.strip()
    if not cleaned:
        return None
    path_text, class_suffix = split_workflow_spec_class_suffix(cleaned)
    rebased_internal = rebase_session_internal_path(path_text, session_root)
    if rebased_internal != path_text and is_inside(Path(rebased_internal), session_root):
        return f"{rebased_internal}{class_suffix}"
    if name_changed:
        return None
    resolved_workspace = resolve_session_workspace_subpath(
        path_text,
        session_root=session_root,
        output_root=output_root,
        prior_session_name=prior_session_name,
        require_own_session=False,
    )
    if resolved_workspace is not None:
        if (
            resolved_workspace.is_dir()
            and class_suffix
            and (resolved_workspace / "workflow.py").is_file()
        ):
            return f"{(resolved_workspace / 'workflow.py').resolve()}{class_suffix}"
        return f"{resolved_workspace}{class_suffix}"

    normalized = path_text.replace("\\", "/")
    path_parts = [part for part in normalized.split("/") if part]
    if WorkflowConfig.WORKSPACES_DIR_NAME not in path_parts:
        return None
    workspaces_index = (
        len(path_parts) - 1 - path_parts[::-1].index(WorkflowConfig.WORKSPACES_DIR_NAME)
    )
    if workspaces_index < 1 or workspaces_index + 1 >= len(path_parts):
        return None
    owner_session = path_parts[workspaces_index - 1]
    trailing_parts = path_parts[workspaces_index + 1 :]
    if not is_safe_single_segment(owner_session) or not all(
        is_safe_single_segment(part) for part in trailing_parts
    ):
        return None
    own_names = {session_root.name}
    if prior_session_name:
        own_names.add(prior_session_name)
    if owner_session in own_names:
        workspaces_base = session_root / WorkflowConfig.WORKSPACES_DIR_NAME
        target = workspaces_base.joinpath(*trailing_parts)
        return f"{target}{class_suffix}" if is_inside(target, workspaces_base) else None
    sibling_session_dir = output_root / owner_session
    if (sibling_session_dir / WorkflowConfig.RUNTIME_DIR_NAME).is_dir():
        sibling_workspaces = sibling_session_dir.resolve() / WorkflowConfig.WORKSPACES_DIR_NAME
        target = sibling_workspaces.joinpath(*trailing_parts)
        return f"{target}{class_suffix}" if is_inside(target, sibling_workspaces) else None
    return None


def _rebase_single_overlay_dir_field(
    raw_dir: str,
    *,
    session_root: Path,
    output_root: Path,
    fallback_workflow_name: str,
    portable_active: Path,
    allow_portable_active: bool,
    prefer_portable_overlay: bool,
    name_changed: bool,
    workflow_source_map: dict[str, str] | None,
    prior_session_name: str | None,
) -> Path | None:
    """Resolve a single `workflow_dir` / `fallback_dir` / `previous_workflow_dir` path on relocation."""
    rebased_internal = rebase_session_internal_path(raw_dir, session_root) if raw_dir else ""
    mapped_source_dir = _lookup_mapped_workflow_dir(raw_dir, workflow_source_map)
    expanded_raw = safe_expanduser(raw_dir) if raw_dir else None
    raw_dir_is_dir = expanded_raw is not None and expanded_raw.is_dir()
    raw_dir_inside_session = expanded_raw is not None and is_inside(expanded_raw, session_root)
    in_session_dir: Path | None = None
    if raw_dir and (prefer_portable_overlay or not raw_dir_is_dir) and not raw_dir_inside_session:
        candidate_in_session = resolve_session_workspace_subpath(
            raw_dir,
            session_root=session_root,
            output_root=output_root,
            prior_session_name=prior_session_name,
            require_own_session=name_changed,
        )
        if candidate_in_session is not None:
            in_session_dir = resolve_local_workflow_spec_dir(str(candidate_in_session))
    should_rebase = bool(
        raw_dir
        and (
            not raw_dir_is_dir
            or (in_session_dir is not None and str(in_session_dir) != raw_dir)
            or (rebased_internal != raw_dir and not raw_dir_inside_session)
            or (
                prefer_portable_overlay
                and mapped_source_dir is not None
                and not raw_dir_inside_session
            )
            or (
                allow_portable_active
                and prefer_portable_overlay
                and (portable_active / "workflow.py").is_file()
                and not raw_dir_inside_session
            )
        )
    )
    if not should_rebase:
        if (
            allow_portable_active
            and raw_dir
            and workflow_source_map is not None
            and (portable_active / "workflow.py").is_file()
        ):
            register_workflow_source_alias(
                workflow_source_map, raw_dir, str(portable_active.resolve())
            )
        return Path(raw_dir) if raw_dir else None
    internal_resolved = (
        resolve_local_workflow_spec_dir(rebased_internal) if rebased_internal != raw_dir else None
    )
    if internal_resolved is not None:
        return internal_resolved
    if in_session_dir is not None:
        return in_session_dir
    if (
        allow_portable_active
        and prefer_portable_overlay
        and (portable_active / "workflow.py").is_file()
    ):
        return portable_active.resolve()
    if mapped_source_dir is not None:
        return mapped_source_dir
    if not allow_portable_active:
        sibling_workspace = resolve_session_workspace_subpath(
            raw_dir,
            session_root=session_root,
            output_root=output_root,
            prior_session_name=prior_session_name,
            require_own_session=False,
        )
        return (
            resolve_local_workflow_spec_dir(str(sibling_workspace))
            if sibling_workspace is not None
            else None
        )
    return _resolve_relocated_active_overlay_dir(
        raw_dir,
        session_root=session_root,
        output_root=output_root,
        fallback_workflow_name=fallback_workflow_name,
        prior_session_name=prior_session_name,
    )


def _resolve_relocated_active_overlay_dir(
    raw_workflow_dir: str,
    *,
    session_root: Path,
    output_root: Path,
    fallback_workflow_name: str,
    prior_session_name: str | None = None,
) -> Path | None:
    """Resolve a relocated `.workflow-switch` `workflow_dir` via in-session/sibling workspaces or `portable_active_workflow`."""
    workspace_target = resolve_session_workspace_subpath(
        raw_workflow_dir,
        session_root=session_root,
        output_root=output_root,
        prior_session_name=prior_session_name,
        require_own_session=False,
    )
    if workspace_target is not None:
        resolved_workspace = resolve_local_workflow_spec_dir(str(workspace_target))
        if resolved_workspace is not None:
            return resolved_workspace
    portable_active = (
        session_root / WorkflowConfig.RUNTIME_DIR_NAME / PORTABLE_ACTIVE_WORKFLOW_DIR_NAME
    )
    if (portable_active / "workflow.py").is_file():
        return portable_active.resolve()
    rebased = rebase_workflow_spec(
        raw_workflow_dir,
        fallback_workflow_name=fallback_workflow_name,
        session_root=session_root,
        output_root=output_root,
        prior_session_name=prior_session_name,
    )
    return resolve_local_workflow_spec_dir(rebased)
