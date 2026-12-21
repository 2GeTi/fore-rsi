# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only subworkflow and subordinate task-session discovery, caching, and node attribution.

Resolves child subworkflows (`<session>/subworkflows/<name>/` and `runtime/subworkflows.json`) and
Workflow-layer managed inner sessions (`checkpoint.json`, sibling `workflow.json`, and
`workflow_archive/`) onto their owning exploration `#ID`s (`NodeInnerSession`) and session-wide
`Overview` / sidebar summaries (`InnerSessionSummary`) while caching SQLite and `knowledge_base/`
counts by `mtime_ns`. Terminal pane mounting lives orthogonally in `inner_session_panes.py`.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from forersi.config import WorkflowConfig
from forersi.sessions.manager import resolve_session_storage
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    KnowledgeBase,
)
from forersi.workflow_runtimes.session_location import match_session_workspace_node_id
from forersi.workflow_runtimes.subworkflows import (
    SubworkflowBinding,
    discover_session_subworkflows,
)
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "RSI_CHECKPOINT_KEYS",
    "ChildSessionStatsCache",
    "InnerSessionSummary",
    "NodeInnerSession",
    "extract_managed_checkpoint_refs",
    "file_stat_signature",
    "format_inner_session_catalog_token",
    "harnesses_tree_signature",
    "read_json_file_dict",
    "read_raw_workflow_record",
    "resolve_node_inner_sessions",
    "resolve_session_ref_dir",
    "summarize_inner_sessions",
]

RSI_CHECKPOINT_KEYS = (
    "candidate_inner_sessions",
    "managed_inner_sessions",
    "active_inner_session",
    "observing_candidate_id",
)


@dataclass(frozen=True, slots=True)
class NodeInnerSession:
    """Subordinate subworkflow or inner task session associated with an exploration node."""

    name: str
    live: bool = False
    workflow_name: str = ""
    state: str = ""
    summary: str = ""
    directory: Path | None = None
    node_count: int = 0
    mature_count: int = 0
    knowledge_count: int = 0


@dataclass(frozen=True, slots=True)
class InnerSessionSummary:
    """Session-wide summary of one subordinate subworkflow or inner task session."""

    name: str
    directory: Path
    live: bool
    state: str
    node_ids: tuple[str, ...]
    primary_node_id: str | None
    primary_node_name: str
    inner_node_count: int
    inner_mature_count: int
    workflow_name: str = ""
    knowledge_count: int = 0
    summary: str = ""
    managed: bool = False
    actionable: bool = True


@dataclass(frozen=True, slots=True)
class CachedChildStats:
    """Cached SQLite pool counts, session knowledge count, and 1-line outcome for a child directory."""

    db_sig: tuple[int, int] | None
    kb_sig: tuple[tuple[str, int, int], ...] | None
    total_nodes: int
    mature_nodes: int
    knowledge_count: int
    outcome_summary: str


type ChildSessionStatsCache = dict[Path, CachedChildStats]


def resolve_node_inner_sessions(
    session_directory: Path,
    items: Sequence[ExplorationItem],
    raw_checkpoint: Mapping[str, Any] | None,
    *,
    stats_cache: ChildSessionStatsCache | None = None,
    discovered_subworkflows: Sequence[SubworkflowBinding] | None = None,
) -> dict[str, tuple[NodeInnerSession, ...]]:
    """Map exploration `#ID`s to their subordinate subworkflows and inner task sessions (`live` first).

    Resolution flow:
        index node workspaces + discover `subworkflows/` & `runtime/subworkflows.json`
            --> [no subworkflows, no RSI checkpoint keys, & no workflow workspaces] --> return `{}`
            --> collect explicit per-node bindings (`subworkflows`, `checkpoint.json`, `#0` references)
            --> match live vs historical sibling/child `workflow_spec`, `active_workflow.json`, & archive
            --> enrich each unique child directory once via `mtime_ns`-cached `inspect_child_stats`
    """
    if not items:
        return {}
    session_root = session_directory.resolve()
    output_root = session_root.parent.resolve()
    workspaces_root = (session_root / WorkflowConfig.WORKSPACES_DIR_NAME).resolve()

    node_ids, ws_path_to_id = index_node_workspaces(items)
    subworkflows = (
        tuple(discovered_subworkflows)
        if discovered_subworkflows is not None
        else discover_session_subworkflows(session_root)
    )
    has_rsi_ckpt = isinstance(raw_checkpoint, Mapping) and any(
        key in raw_checkpoint for key in RSI_CHECKPOINT_KEYS
    )
    has_workflow_workspace = any((ws / "workflow.py").is_file() for ws in ws_path_to_id)
    if not has_rsi_ckpt and not has_workflow_workspace and not subworkflows:
        return {}

    candidate_dirs: dict[str, Path] = {sub.name: sub.directory for sub in subworkflows}
    subworkflow_by_name = {sub.name: sub for sub in subworkflows}
    explicit_by_node: dict[str, list[str]] = {}
    for sub in subworkflows:
        if sub.node_id and sub.node_id in node_ids:
            explicit_by_node.setdefault(sub.node_id, []).append(sub.name)

    excluded_refs = excluded_reference_session_names(
        session_root,
        raw_checkpoint,
        output_root=output_root,
    )
    collect_checkpoint_bindings(
        raw_checkpoint,
        session_root=session_root,
        output_root=output_root,
        node_ids=node_ids,
        candidate_dirs=candidate_dirs,
        explicit_by_node=explicit_by_node,
        excluded_names=excluded_refs,
    )
    if has_rsi_ckpt or has_workflow_workspace:
        with suppress(OSError):
            for sibling_dir in sorted(output_root.iterdir()):
                if (
                    sibling_dir != session_root
                    and sibling_dir.name not in excluded_refs
                    and (sibling_dir / "runtime" / "workflow.json").is_file()
                ):
                    candidate_dirs.setdefault(sibling_dir.name, sibling_dir.resolve())

    live_by_node, historical_by_node = classify_candidate_directories(
        session_root=session_root,
        candidate_dirs=candidate_dirs,
        subworkflow_by_name=subworkflow_by_name,
        node_ids=node_ids,
        ws_path_to_id=ws_path_to_id,
        workspaces_root=workspaces_root,
    )

    local_meta: dict[str, tuple[str, str, str, int, int, int]] = {}
    resolved_map: dict[str, tuple[NodeInnerSession, ...]] = {}
    for candidate_id in node_ids:
        seen: set[str] = set()
        ordered: list[NodeInnerSession] = []
        for is_live_bucket, bucket in (
            (True, live_by_node.get(candidate_id, ())),
            (False, historical_by_node.get(candidate_id, ())),
            (False, explicit_by_node.get(candidate_id, ())),
        ):
            for child_name in bucket:
                if child_name in seen:
                    continue
                seen.add(child_name)
                (
                    workflow_name,
                    state_value,
                    summary_value,
                    total_nodes,
                    mature_nodes,
                    knowledge_count,
                ) = resolve_child_metadata(
                    child_name,
                    candidate_dirs=candidate_dirs,
                    subworkflow_by_name=subworkflow_by_name,
                    local_meta=local_meta,
                    stats_cache=stats_cache,
                )
                live_flag = True if is_live_bucket else (state_value == "running")
                ordered.append(
                    NodeInnerSession(
                        name=child_name,
                        live=live_flag,
                        workflow_name=workflow_name,
                        state="running" if live_flag else state_value,
                        summary=summary_value,
                        directory=candidate_dirs.get(child_name),
                        node_count=total_nodes,
                        mature_count=mature_nodes,
                        knowledge_count=knowledge_count,
                    )
                )
        if ordered:
            resolved_map[candidate_id] = tuple(ordered)
    return resolved_map


def summarize_inner_sessions(
    session_directory: Path,
    items: Sequence[ExplorationItem],
    raw_checkpoint: Mapping[str, Any] | None,
    node_inner_sessions: Mapping[str, Sequence[NodeInnerSession]],
    *,
    stats_cache: ChildSessionStatsCache | None = None,
    discovered_subworkflows: Sequence[SubworkflowBinding] | None = None,
) -> tuple[InnerSessionSummary, ...]:
    """Summarize unique subordinate subworkflows and task sessions for `Overview` and the sidebar."""
    session_root = session_directory.resolve()
    subworkflows = (
        tuple(discovered_subworkflows)
        if discovered_subworkflows is not None
        else discover_session_subworkflows(session_root)
    )
    has_managed = isinstance(raw_checkpoint, Mapping) and bool(
        raw_checkpoint.get("active_inner_session") or raw_checkpoint.get("managed_inner_sessions")
    )
    if not node_inner_sessions and not has_managed and not subworkflows:
        return ()

    output_root = session_root.parent.resolve()
    sub_root = (session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    items_by_id = {item.exploration_id: item for item in items if item.exploration_id}
    ordered_item_ids = [item.exploration_id for item in items if item.exploration_id]
    sub_by_name = {sub.name: sub for sub in subworkflows}
    target_dirs: dict[str, Path] = {}

    def register(raw_ref: str | None, explicit_dir: Path | None = None) -> str | None:
        if explicit_dir is not None and explicit_dir.is_dir() and explicit_dir != session_root:
            key = (raw_ref or explicit_dir.name).strip() or explicit_dir.name
            target_dirs.setdefault(key, explicit_dir.resolve())
            return key
        child_directory = resolve_session_ref_dir(
            raw_ref,
            session_root=session_root,
            output_root=output_root,
            sub_root=sub_root,
        )
        if child_directory is None or not child_directory.is_dir():
            return None
        target_dirs.setdefault(child_directory.name, child_directory)
        return child_directory.name

    for sub in subworkflows:
        register(sub.name, sub.directory)
    existing_node_meta: dict[str, NodeInnerSession] = {}
    for inner_list in node_inner_sessions.values():
        for inner_entry in inner_list:
            existing_node_meta.setdefault(inner_entry.name, inner_entry)
            register(inner_entry.name, inner_entry.directory)

    has_rsi_checkpoint = isinstance(raw_checkpoint, Mapping) and any(
        key in raw_checkpoint for key in RSI_CHECKPOINT_KEYS
    )
    active_name: str | None = None
    managed_order: list[str] = []
    managed_names: set[str] = set()
    raw_managed_refs, raw_active_ref = extract_managed_checkpoint_refs(raw_checkpoint)
    for entry in raw_managed_refs:
        if (registered := register(entry)) is not None and registered not in managed_names:
            managed_names.add(registered)
            managed_order.append(registered)
    if raw_active_ref is not None:
        active_name = register(raw_active_ref)
        if active_name is not None and active_name not in managed_names:
            managed_names.add(active_name)
            managed_order.append(active_name)
    actionable_managed_name = active_name or (managed_order[-1] if managed_order else None)

    if not target_dirs:
        return ()

    local_meta: dict[str, tuple[str, str, str, int, int, int]] = {}
    provisional: list[InnerSessionSummary] = []
    any_live_detached = False
    for child_name, child_directory in target_dirs.items():
        bound_nodes: list[str] = []
        live_node_id: str | None = None
        for candidate_id in ordered_item_ids:
            for inner_entry in node_inner_sessions.get(candidate_id, ()):
                if inner_entry.name == child_name:
                    if candidate_id not in bound_nodes:
                        bound_nodes.append(candidate_id)
                    if inner_entry.live:
                        live_node_id = candidate_id

        bound_sub = sub_by_name.get(child_name)
        if (
            bound_sub is not None
            and bound_sub.node_id
            and bound_sub.node_id not in bound_nodes
            and bound_sub.node_id in items_by_id
        ):
            bound_nodes.append(bound_sub.node_id)

        known = existing_node_meta.get(child_name)
        if known is not None and known.directory == child_directory:
            workflow_name = known.workflow_name
            raw_state = known.state
            summary_text = known.summary
            total_nodes = known.node_count
            mature_nodes = known.mature_count
            knowledge_count = known.knowledge_count
        else:
            (
                workflow_name,
                raw_state,
                summary_text,
                total_nodes,
                mature_nodes,
                knowledge_count,
            ) = resolve_child_metadata(
                child_name,
                candidate_dirs=target_dirs,
                subworkflow_by_name=sub_by_name,
                local_meta=local_meta,
                stats_cache=stats_cache,
            )

        is_live = raw_state == "running" or live_node_id is not None
        state = "running" if is_live else (raw_state or "completed")
        primary_id = live_node_id or (bound_nodes[-1] if bound_nodes else None)
        primary_name = (
            items_by_id[primary_id].name if primary_id and primary_id in items_by_id else ""
        )
        effective_summary = (bound_sub.summary if (bound_sub and bound_sub.summary) else "") or (
            summary_text if not is_live else ""
        )
        is_subworkflow = child_directory.resolve().parent == sub_root
        if is_live and not is_subworkflow:
            any_live_detached = True
        provisional.append(
            InnerSessionSummary(
                name=child_name,
                directory=child_directory,
                live=is_live,
                state=state,
                node_ids=tuple(bound_nodes),
                primary_node_id=primary_id,
                primary_node_name=primary_name,
                inner_node_count=total_nodes,
                inner_mature_count=mature_nodes,
                workflow_name=workflow_name,
                knowledge_count=knowledge_count,
                summary=effective_summary,
                managed=child_name in managed_names,
                actionable=not is_subworkflow,
            )
        )

    summaries: list[InnerSessionSummary] = []
    for item in provisional:
        if not item.actionable:
            is_actionable = False
        elif has_rsi_checkpoint or actionable_managed_name is not None:
            is_actionable = (
                actionable_managed_name is not None
                and item.name == actionable_managed_name
                and (item.live or not any_live_detached)
            )
        else:
            is_actionable = item.live or not any_live_detached
        summaries.append(
            item if item.actionable == is_actionable else replace(item, actionable=is_actionable)
        )

    summaries.sort(
        key=lambda entry: (
            0 if entry.live else 1,
            0 if entry.name == active_name else 1,
            -(
                int(entry.primary_node_id)
                if entry.primary_node_id is not None and entry.primary_node_id.isdigit()
                else -1
            ),
            entry.name,
        )
    )
    return tuple(summaries)


def format_inner_session_catalog_token(summaries: Sequence[InnerSessionSummary]) -> str:
    """Serialize `summaries` as `<name>|<#node>|<live>;...` for the left terminal sidebar."""
    parts: list[str] = []
    for entry in summaries:
        clean_name = entry.name.replace("|", "-").replace(";", "-")
        badge = f"#{entry.primary_node_id}" if entry.primary_node_id is not None else ""
        live_flag = "1" if entry.live else "0"
        parts.append(f"{clean_name}|{badge}|{live_flag}")
    return ";".join(parts)


def file_stat_signature(path: Path | None) -> tuple[int, int] | None:
    """Return `(st_mtime_ns, st_size)` for `path`, or `None` when absent."""
    if path is None:
        return None
    try:
        stat_result = path.stat()
    except OSError:
        return None
    return (stat_result.st_mtime_ns, stat_result.st_size)


def harnesses_tree_signature(harnesses_directory: Path) -> tuple[int, int, int] | None:
    """Return `(file_count, max_mtime_ns, total_bytes)` across `runtime/harnesses/`."""
    if not harnesses_directory.is_dir():
        return None
    file_count = 0
    max_mtime_ns = 0
    total_bytes = 0
    with suppress(OSError):
        for walk_root, _, file_names in os.walk(harnesses_directory):
            root_path = Path(walk_root)
            for file_name in file_names:
                with suppress(OSError):
                    stat_result = (root_path / file_name).stat()
                    file_count += 1
                    total_bytes += stat_result.st_size
                    if stat_result.st_mtime_ns > max_mtime_ns:
                        max_mtime_ns = stat_result.st_mtime_ns
    return (file_count, max_mtime_ns, total_bytes)


def read_json_file_dict(path: Path) -> dict[str, Any] | None:
    """Read a JSON object from `path`, returning `None` on missing or invalid JSON."""
    if not path.is_file():
        return None
    with suppress(OSError, UnicodeError, ValueError):
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            return parsed
    return None


def read_raw_workflow_record(target_dir: Path) -> dict[str, Any] | None:
    """Parse `<target_dir>/runtime/workflow.json` without process liveness probing."""
    return read_json_file_dict(
        target_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )


# ----------------------------------------------------------------------
# Child-directory inspection, mtime_ns caching, and lineage matching
# ----------------------------------------------------------------------


def index_node_workspaces(
    items: Sequence[ExplorationItem],
) -> tuple[set[str], dict[Path, str]]:
    """Build `(node_ids, resolved_workspace_to_id)` from `items`."""
    node_ids: set[str] = set()
    ws_path_to_id: dict[Path, str] = {}
    for item in items:
        if not item.exploration_id:
            continue
        node_ids.add(item.exploration_id)
        if item.code_workspace_path:
            with suppress(OSError):
                ws_path_to_id[Path(item.code_workspace_path).resolve()] = item.exploration_id
    return node_ids, ws_path_to_id


def resolve_session_ref_dir(
    raw_ref: str | None,
    *,
    session_root: Path,
    output_root: Path,
    sub_root: Path | None = None,
) -> Path | None:
    """Resolve `raw_ref` against explicit paths, `<session>/subworkflows/`, or `<output_root>/`."""
    if not raw_ref or not raw_ref.strip():
        return None
    cleaned = raw_ref.strip()
    normalized = cleaned.replace("\\", "/").rstrip("/")
    leaf_name = normalized.rsplit("/", 1)[-1]
    candidate = Path(cleaned).expanduser()
    target_dir: Path | None = None
    if candidate.is_absolute() or len(candidate.parts) > 1 or "/" in normalized:
        resolved_candidate = candidate.resolve()
        if resolved_candidate.is_dir():
            target_dir = resolved_candidate
    if target_dir is None and leaf_name:
        if sub_root is not None and (sub_candidate := (sub_root / leaf_name).resolve()).is_dir():
            target_dir = sub_candidate
        elif (sibling_candidate := (output_root / leaf_name).resolve()).is_dir():
            target_dir = sibling_candidate
        else:
            raw_outer = read_raw_workflow_record(session_root) or {}
            remote_name = str(raw_outer.get("remote_session_name") or "").strip()
            if (
                remote_name
                and session_root.name.endswith(f"-{remote_name}")
                and (
                    mirror_sibling := (
                        output_root / f"{session_root.name[: -len(remote_name)]}{leaf_name}"
                    ).resolve()
                ).is_dir()
            ):
                target_dir = mirror_sibling
            else:
                bound_candidate: Path | None = None
                with suppress(OSError):
                    bound_root = resolve_session_storage(leaf_name, output_root).resolve()
                    if (candidate_bound := (bound_root / leaf_name).resolve()).is_dir():
                        bound_candidate = candidate_bound
                target_dir = (
                    bound_candidate
                    if bound_candidate is not None
                    else (output_root / leaf_name).resolve()
                )
    if target_dir is None or target_dir == session_root or not target_dir.name:
        return None
    return target_dir


def extract_managed_checkpoint_refs(
    raw_checkpoint: Mapping[str, Any] | None,
) -> tuple[list[str], str | None]:
    """Extract `(managed_inner_sessions, active_inner_session)` strings from `raw_checkpoint`."""
    if not isinstance(raw_checkpoint, Mapping):
        return ([], None)
    raw_managed = raw_checkpoint.get("managed_inner_sessions")
    managed = (
        [entry.strip() for entry in raw_managed if isinstance(entry, str) and entry.strip()]
        if isinstance(raw_managed, list)
        else []
    )
    raw_active = raw_checkpoint.get("active_inner_session")
    active = raw_active.strip() if isinstance(raw_active, str) and raw_active.strip() else None
    return (managed, active)


def excluded_reference_session_names(
    session_root: Path,
    raw_checkpoint: Mapping[str, Any] | None,
    *,
    output_root: Path | None = None,
) -> set[str]:
    """Return CLI `--reference` archive names that are not managed child sessions of `session_root`."""
    resolved_output_root = (output_root or session_root.parent).resolve()
    sub_root = (session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    managed: set[str] = set()
    managed_dirs: list[Path] = []
    managed_refs, active_ref = extract_managed_checkpoint_refs(raw_checkpoint)
    for raw_ref in (*([active_ref] if active_ref else ()), *managed_refs):
        managed.add(Path(raw_ref).name)
        resolved_dir = resolve_session_ref_dir(
            raw_ref,
            session_root=session_root,
            output_root=resolved_output_root,
            sub_root=sub_root,
        )
        if resolved_dir is not None and resolved_dir.is_dir():
            managed.add(resolved_dir.name)
            managed_dirs.append(resolved_dir)

    ref_names: set[str] = set()
    for owner_dir in (session_root, *managed_dirs):
        raw_wf = read_raw_workflow_record(owner_dir)
        if not isinstance(raw_wf, Mapping):
            continue
        for key in ("references", "reference_sessions"):
            raw_refs_field = raw_wf.get(key)
            if not isinstance(raw_refs_field, list):
                continue
            for entry in raw_refs_field:
                if isinstance(entry, Mapping):
                    ref_name = str(entry.get("name") or "").strip()
                    if ref_name:
                        ref_names.add(ref_name)
                    raw_dir = str(entry.get("directory") or "").strip()
                    if raw_dir:
                        ref_names.add(Path(raw_dir).name)
                elif isinstance(entry, str) and entry.strip():
                    ref_names.add(Path(entry.strip()).name)
    return ref_names - managed


def collect_checkpoint_bindings(
    raw_checkpoint: Mapping[str, Any] | None,
    *,
    session_root: Path,
    output_root: Path,
    node_ids: set[str],
    candidate_dirs: dict[str, Path],
    explicit_by_node: dict[str, list[str]],
    excluded_names: set[str] | None = None,
) -> None:
    """Populate `candidate_dirs` and `explicit_by_node` from `RsiCheckpoint` fields when present."""
    if not isinstance(raw_checkpoint, Mapping):
        return
    sub_root = (session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    skip_names = excluded_names or set()

    def register_ref(raw_ref: str | None, *, allow_excluded: bool = False) -> str | None:
        target_dir = resolve_session_ref_dir(
            raw_ref,
            session_root=session_root,
            output_root=output_root,
            sub_root=sub_root,
        )
        if target_dir is None:
            return None
        if not allow_excluded and target_dir.name in skip_names:
            return None
        candidate_dirs.setdefault(target_dir.name, target_dir)
        return target_dir.name

    raw_map = raw_checkpoint.get("candidate_inner_sessions")
    if isinstance(raw_map, Mapping):
        for raw_cid, raw_list in raw_map.items():
            candidate_id = str(raw_cid).strip()
            if candidate_id in node_ids and isinstance(raw_list, list):
                for entry in raw_list:
                    if isinstance(entry, str) and (child_name := register_ref(entry)):
                        explicit_by_node.setdefault(candidate_id, []).append(child_name)
    managed_refs, active_ref = extract_managed_checkpoint_refs(raw_checkpoint)
    active_name = register_ref(active_ref, allow_excluded=True) if active_ref else None
    for entry in managed_refs:
        register_ref(entry, allow_excluded=True)
    observing_candidate_id = str(raw_checkpoint.get("observing_candidate_id") or "").strip()
    if observing_candidate_id in node_ids and active_name:
        explicit_by_node.setdefault(observing_candidate_id, []).append(active_name)


def classify_candidate_directories(
    *,
    session_root: Path,
    candidate_dirs: Mapping[str, Path],
    subworkflow_by_name: Mapping[str, SubworkflowBinding],
    node_ids: set[str],
    ws_path_to_id: Mapping[Path, str],
    workspaces_root: Path,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Bucket candidate child directories into `(live_by_node, historical_by_node)`."""
    live_by_node: dict[str, list[str]] = {}
    historical_by_node: dict[str, list[str]] = {}
    for child_name, child_directory in candidate_dirs.items():
        if not child_directory.is_dir():
            continue
        wf_info = read_observed_workflow_session(child_directory)
        raw_inner_wf = read_raw_workflow_record(child_directory)
        is_running = bool(wf_info and str(wf_info.get("state") or "") == "running")
        spec_candidate_id = (
            match_session_workspace_node_id(
                str(raw_inner_wf.get("workflow_spec") or ""),
                session_directory=session_root,
                workspaces_directory=workspaces_root,
                node_ids=node_ids,
                workspace_path_to_id=ws_path_to_id,
            )
            if isinstance(raw_inner_wf, Mapping)
            else None
        )
        active_candidate_id: str | None = None
        active_wf_file = child_directory / "runtime" / "active_workflow.json"
        if active_wf_file.is_file():
            with suppress(OSError, ValueError):
                parsed_active_workflow = json.loads(active_wf_file.read_text("utf-8"))
                if isinstance(parsed_active_workflow, Mapping):
                    effective_wf_dir = (
                        str(parsed_active_workflow.get("workflow_dir") or "")
                        if parsed_active_workflow.get("status") == "active"
                        else str(parsed_active_workflow.get("fallback_dir") or "")
                    )
                    if effective_wf_dir:
                        active_candidate_id = match_session_workspace_node_id(
                            effective_wf_dir,
                            session_directory=session_root,
                            workspaces_directory=workspaces_root,
                            node_ids=node_ids,
                            workspace_path_to_id=ws_path_to_id,
                        )

        current_candidate_id = active_candidate_id or spec_candidate_id
        if (
            current_candidate_id is None
            and (bound_sub := subworkflow_by_name.get(child_name)) is not None
        ):
            current_candidate_id = bound_sub.node_id if bound_sub.node_id in node_ids else None
        if current_candidate_id is not None:
            target_bucket = live_by_node if is_running else historical_by_node
            target_bucket.setdefault(current_candidate_id, []).append(child_name)
            if spec_candidate_id is not None and spec_candidate_id != current_candidate_id:
                historical_by_node.setdefault(spec_candidate_id, []).append(child_name)

        history_file = child_directory / "runtime" / "workflow_archive" / "history.jsonl"
        if history_file.is_file():
            with suppress(OSError, ValueError):
                for line in history_file.read_text("utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if isinstance(row, Mapping):
                        for key in (
                            "previous_workflow_spec",
                            "previous_workflow_dir",
                            "next_workflow_dir",
                        ):
                            archived_candidate_id = match_session_workspace_node_id(
                                str(row.get(key) or ""),
                                session_directory=session_root,
                                workspaces_directory=workspaces_root,
                                node_ids=node_ids,
                                workspace_path_to_id=ws_path_to_id,
                            )
                            if (
                                archived_candidate_id is not None
                                and archived_candidate_id != current_candidate_id
                            ):
                                historical_by_node.setdefault(archived_candidate_id, []).append(
                                    child_name
                                )
    return live_by_node, historical_by_node


def resolve_child_metadata(
    child_name: str,
    *,
    candidate_dirs: Mapping[str, Path],
    subworkflow_by_name: Mapping[str, SubworkflowBinding],
    local_meta: dict[str, tuple[str, str, str, int, int, int]],
    stats_cache: ChildSessionStatsCache | None,
) -> tuple[str, str, str, int, int, int]:
    """Return `(workflow_name, state, summary, total_nodes, mature_nodes, knowledge_count)`."""
    if (cached_meta := local_meta.get(child_name)) is not None:
        return cached_meta
    child_directory = candidate_dirs.get(child_name)
    bound_sub = subworkflow_by_name.get(child_name)
    if child_directory is None or not child_directory.is_dir():
        meta = (
            bound_sub.workflow_name if bound_sub else "",
            bound_sub.state if bound_sub else "",
            bound_sub.summary if bound_sub else "",
            0,
            0,
            0,
        )
        local_meta[child_name] = meta
        return meta

    raw_wf = read_raw_workflow_record(child_directory) or {}
    wf_info = read_observed_workflow_session(child_directory)
    workflow_name = str(
        (wf_info or {}).get("workflow_name")
        or raw_wf.get("workflow_name")
        or (bound_sub.workflow_name if bound_sub else "")
        or ""
    ).strip()
    state_value = (
        str(
            (wf_info or {}).get("state")
            or raw_wf.get("state")
            or (bound_sub.state if bound_sub else "")
            or "completed"
        )
        .strip()
        .lower()
    )
    stats = inspect_child_stats(child_directory, stats_cache=stats_cache)
    summary_value = (bound_sub.summary if (bound_sub and bound_sub.summary) else "") or (
        stats.outcome_summary if state_value != "running" else ""
    )
    meta = (
        workflow_name,
        state_value,
        summary_value,
        stats.total_nodes,
        stats.mature_nodes,
        stats.knowledge_count,
    )
    local_meta[child_name] = meta
    return meta


def inspect_child_stats(
    session_directory: Path,
    *,
    stats_cache: ChildSessionStatsCache | None = None,
) -> CachedChildStats:
    """Read `(total_nodes, mature_nodes, knowledge_count, outcome_summary)` cached by `mtime_ns`."""
    db_sig = file_stat_signature(session_directory / "explorations" / "lineage.sqlite3")
    kb_root = session_directory / "knowledge_base"
    kb_store: KnowledgeBase | None = None
    kb_sig: tuple[tuple[str, int, int], ...] | None = None
    if kb_root.is_dir():
        with suppress(OSError, ValueError, TypeError, KeyError):
            kb_store = KnowledgeBase(session_directory)
            kb_sig = kb_store.session_signature()

    cached = stats_cache.get(session_directory) if stats_cache is not None else None
    if cached is not None and cached.db_sig == db_sig and cached.kb_sig == kb_sig:
        return cached

    total_nodes = 0
    mature_nodes = 0
    latest_mature_summary = ""
    if db_sig is not None:
        with suppress(OSError, sqlite3.Error, ValueError, TypeError, KeyError):
            child_items = ExplorationPool(session_directory, read_only=True).list()
            total_nodes = len(child_items)
            mature_items = [item for item in child_items if item.status == "mature"]
            mature_nodes = len(mature_items)
            if mature_items:
                chosen = mature_items[-1]
                raw_text = (chosen.analysis_summary or chosen.description or chosen.name).strip()
                first_line = next(
                    (line.strip() for line in raw_text.splitlines() if line.strip()), ""
                )
                latest_mature_summary = first_line[:160]

    knowledge_count = 0
    if kb_store is not None:
        with suppress(OSError, ValueError, TypeError, KeyError):
            knowledge_count = len(kb_store.list_session(KNOWLEDGE_KIND)) + len(
                kb_store.list_session(META_KNOWLEDGE_KIND)
            )

    if latest_mature_summary:
        outcome = latest_mature_summary
    else:
        bits: list[str] = []
        if mature_nodes > 0:
            bits.append(f"{mature_nodes} mature")
        if knowledge_count > 0:
            bits.append(f"{knowledge_count} knowledge entries")
        outcome = " · ".join(bits)

    entry = CachedChildStats(
        db_sig=db_sig,
        kb_sig=kb_sig,
        total_nodes=total_nodes,
        mature_nodes=mature_nodes,
        knowledge_count=knowledge_count,
        outcome_summary=outcome,
    )
    if stats_cache is not None:
        stats_cache[session_directory] = entry
    return entry


def read_observed_workflow_session(target_dir: Path) -> dict[str, Any] | None:
    """Read live-reconciled session metadata via `WorkflowRunner.read_workflow_session`."""
    with suppress(OSError, ValueError, TypeError, KeyError):
        return WorkflowRunner.read_workflow_session(target_dir)
    return None
