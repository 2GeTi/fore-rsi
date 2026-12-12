# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Subworkflow and subordinate task-session discovery, caching, and node attribution for `Work progress`.

Resolves child subworkflows (`<session>/subworkflows/<name>/` and `runtime/subworkflows.json`) and
Layer-2 managed inner sessions (`checkpoint.json`, sibling `workflow.json`, and `workflow_archive/`)
onto their owning exploration `#ID`s (`NodeInnerSession`) and session-wide `Overview` / sidebar
summaries (`InnerSessionSummary`) while caching SQLite and `knowledge_base/` counts by `mtime_ns`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    KnowledgeBase,
)
from forersi.workflow_runtimes.subworkflows import (
    SubworkflowBinding,
    discover_session_subworkflows,
)
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "ChildSessionStatsCache",
    "InnerSessionSummary",
    "NodeInnerSession",
    "format_inner_session_catalog_token",
    "resolve_node_inner_sessions",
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


@dataclass(frozen=True, slots=True)
class CachedChildStats:
    """Cached SQLite pool counts, session knowledge count, and 1-line outcome for a child directory."""

    db_sig: tuple[int, int] | None
    kb_sig: tuple[int, int] | None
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

    node_ids, ws_path_to_id, baseline_item = index_node_workspaces(items)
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

    collect_checkpoint_bindings(
        raw_checkpoint,
        session_root=session_root,
        output_root=output_root,
        node_ids=node_ids,
        candidate_dirs=candidate_dirs,
        explicit_by_node=explicit_by_node,
    )
    if has_rsi_ckpt or has_workflow_workspace:
        with suppress(OSError):
            for sib in sorted(output_root.iterdir()):
                if sib != session_root and (sib / "runtime" / "workflow.json").is_file():
                    candidate_dirs.setdefault(sib.name, sib.resolve())

    reference_by_node = collect_baseline_reference_bindings(
        session_root=session_root,
        output_root=output_root,
        baseline_item=baseline_item,
    )
    live_by_node, historical_by_node = classify_candidate_directories(
        candidate_dirs=candidate_dirs,
        subworkflow_by_name=subworkflow_by_name,
        node_ids=node_ids,
        ws_path_to_id=ws_path_to_id,
        workspaces_root=workspaces_root,
    )

    local_meta: dict[str, tuple[str, str, str, int, int, int]] = {}
    resolved_map: dict[str, tuple[NodeInnerSession, ...]] = {}
    for cid in node_ids:
        seen: set[str] = set()
        ordered: list[NodeInnerSession] = []
        for is_live_bucket, bucket in (
            (True, live_by_node.get(cid, ())),
            (False, historical_by_node.get(cid, ())),
            (False, explicit_by_node.get(cid, ())),
            (False, reference_by_node.get(cid, ())),
        ):
            for sname in bucket:
                if sname in seen:
                    continue
                seen.add(sname)
                wf_nm, st_val, sum_val, tot_n, mat_n, kb_n = resolve_child_metadata(
                    sname,
                    candidate_dirs=candidate_dirs,
                    subworkflow_by_name=subworkflow_by_name,
                    local_meta=local_meta,
                    stats_cache=stats_cache,
                )
                live_flag = True if is_live_bucket else (st_val == "running")
                ordered.append(
                    NodeInnerSession(
                        name=sname,
                        live=live_flag,
                        workflow_name=wf_nm,
                        state="running" if live_flag else st_val,
                        summary=sum_val,
                        directory=candidate_dirs.get(sname),
                        node_count=tot_n,
                        mature_count=mat_n,
                        knowledge_count=kb_n,
                    )
                )
        if ordered:
            resolved_map[cid] = tuple(ordered)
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
    items_by_id = {it.exploration_id: it for it in items if it.exploration_id}
    ordered_item_ids = [it.exploration_id for it in items if it.exploration_id]
    sub_by_name = {sub.name: sub for sub in subworkflows}
    target_dirs: dict[str, Path] = {}

    def register(raw_ref: str | None, explicit_dir: Path | None = None) -> str | None:
        if explicit_dir is not None and explicit_dir.is_dir() and explicit_dir != session_root:
            key = (raw_ref or explicit_dir.name).strip() or explicit_dir.name
            target_dirs.setdefault(key, explicit_dir.resolve())
            return key
        sdir = resolve_session_ref_dir(
            raw_ref,
            session_root=session_root,
            output_root=output_root,
            sub_root=sub_root,
        )
        if sdir is None or not sdir.is_dir():
            return None
        target_dirs.setdefault(sdir.name, sdir)
        return sdir.name

    for sub in subworkflows:
        register(sub.name, sub.directory)
    existing_node_meta: dict[str, NodeInnerSession] = {}
    for ns_list in node_inner_sessions.values():
        for ns in ns_list:
            existing_node_meta.setdefault(ns.name, ns)
            register(ns.name, ns.directory)

    active_name: str | None = None
    if isinstance(raw_checkpoint, Mapping):
        raw_active = raw_checkpoint.get("active_inner_session")
        if isinstance(raw_active, str):
            active_name = register(raw_active)
        raw_managed = raw_checkpoint.get("managed_inner_sessions")
        if isinstance(raw_managed, list):
            for entry in raw_managed:
                if isinstance(entry, str):
                    register(entry)

    if not target_dirs:
        return ()

    summaries: list[InnerSessionSummary] = []
    for sname, sdir in target_dirs.items():
        bound_nodes: list[str] = []
        live_node_id: str | None = None
        for cid in ordered_item_ids:
            for ns in node_inner_sessions.get(cid, ()):
                if ns.name == sname:
                    if cid not in bound_nodes:
                        bound_nodes.append(cid)
                    if ns.live:
                        live_node_id = cid

        bound_sub = sub_by_name.get(sname)
        if (
            bound_sub is not None
            and bound_sub.node_id
            and bound_sub.node_id not in bound_nodes
            and bound_sub.node_id in items_by_id
        ):
            bound_nodes.append(bound_sub.node_id)

        known = existing_node_meta.get(sname)
        if known is not None and known.directory == sdir:
            raw_state = known.state
            wf_name = known.workflow_name
            total_nodes = known.node_count
            mature_nodes = known.mature_count
            kb_count = known.knowledge_count
            cached_summary = known.summary
        else:
            wf_info = read_observed_workflow_session(sdir)
            raw_wf = read_raw_workflow_record(sdir) or {}
            raw_state = str(
                (wf_info or {}).get("state") or raw_wf.get("state") or ""
            ).strip().lower()
            wf_name = str(
                (wf_info or {}).get("workflow_name")
                or raw_wf.get("workflow_name")
                or (bound_sub.workflow_name if bound_sub else "")
                or ""
            ).strip()
            stats = inspect_child_stats(sdir, stats_cache=stats_cache)
            total_nodes = stats.total_nodes
            mature_nodes = stats.mature_nodes
            kb_count = stats.knowledge_count
            cached_summary = stats.outcome_summary

        is_live = raw_state == "running" or live_node_id is not None
        state = "running" if is_live else (raw_state or "completed")
        primary_id = live_node_id or (bound_nodes[-1] if bound_nodes else None)
        primary_name = (
            items_by_id[primary_id].name if primary_id and primary_id in items_by_id else ""
        )
        summary_text = (bound_sub.summary if (bound_sub and bound_sub.summary) else "") or (
            cached_summary if not is_live else ""
        )
        summaries.append(
            InnerSessionSummary(
                name=sname,
                directory=sdir,
                live=is_live,
                state=state,
                node_ids=tuple(bound_nodes),
                primary_node_id=primary_id,
                primary_node_name=primary_name,
                inner_node_count=total_nodes,
                inner_mature_count=mature_nodes,
                workflow_name=wf_name,
                knowledge_count=kb_count,
                summary=summary_text,
            )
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


# ----------------------------------------------------------------------
# Child-directory inspection, mtime_ns caching, and lineage matching
# ----------------------------------------------------------------------


def index_node_workspaces(
    items: Sequence[ExplorationItem],
) -> tuple[set[str], dict[Path, str], ExplorationItem | None]:
    """Build `(node_ids, resolved_workspace_to_id, baseline_item)` from `items`."""
    node_ids: set[str] = set()
    ws_path_to_id: dict[Path, str] = {}
    baseline_item: ExplorationItem | None = None
    for item in items:
        if not item.exploration_id:
            continue
        node_ids.add(item.exploration_id)
        if item.exploration_id == BASELINE_ID:
            baseline_item = item
        if item.code_workspace_path:
            with suppress(OSError):
                ws_path_to_id[Path(item.code_workspace_path).resolve()] = item.exploration_id
    return node_ids, ws_path_to_id, baseline_item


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
    candidate = Path(cleaned).expanduser()
    if candidate.is_absolute() or len(candidate.parts) > 1:
        target_dir = candidate.resolve()
    elif sub_root is not None and (sub_candidate := (sub_root / cleaned).resolve()).is_dir():
        target_dir = sub_candidate
    else:
        target_dir = (output_root / cleaned).resolve()
    if target_dir == session_root or not target_dir.name:
        return None
    return target_dir


def collect_checkpoint_bindings(
    raw_checkpoint: Mapping[str, Any] | None,
    *,
    session_root: Path,
    output_root: Path,
    node_ids: set[str],
    candidate_dirs: dict[str, Path],
    explicit_by_node: dict[str, list[str]],
) -> None:
    """Populate `candidate_dirs` and `explicit_by_node` from `RsiCheckpoint` fields when present."""
    if not isinstance(raw_checkpoint, Mapping):
        return
    sub_root = (session_root / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()

    def register_ref(raw_ref: str | None) -> str | None:
        target_dir = resolve_session_ref_dir(
            raw_ref,
            session_root=session_root,
            output_root=output_root,
            sub_root=sub_root,
        )
        if target_dir is None:
            return None
        candidate_dirs.setdefault(target_dir.name, target_dir)
        return target_dir.name

    raw_map = raw_checkpoint.get("candidate_inner_sessions")
    if isinstance(raw_map, Mapping):
        for raw_cid, raw_list in raw_map.items():
            cid = str(raw_cid).strip()
            if cid in node_ids and isinstance(raw_list, list):
                for entry in raw_list:
                    if isinstance(entry, str) and (sname := register_ref(entry)):
                        explicit_by_node.setdefault(cid, []).append(sname)
    active_ref = raw_checkpoint.get("active_inner_session")
    active_name = register_ref(active_ref) if isinstance(active_ref, str) else None
    managed_list = raw_checkpoint.get("managed_inner_sessions")
    if isinstance(managed_list, list):
        for entry in managed_list:
            if isinstance(entry, str):
                register_ref(entry)
    obs_cid = str(raw_checkpoint.get("observing_candidate_id") or "").strip()
    if obs_cid in node_ids and active_name:
        explicit_by_node.setdefault(obs_cid, []).append(active_name)


def collect_baseline_reference_bindings(
    *,
    session_root: Path,
    output_root: Path,
    baseline_item: ExplorationItem | None,
) -> dict[str, list[str]]:
    """Map `--reference` sessions matching `#0`'s workflow source onto `BASELINE_ID`."""
    if baseline_item is None:
        return {}
    outer_raw_wf = read_raw_workflow_record(session_root)
    if not isinstance(outer_raw_wf, Mapping):
        return {}
    raw_refs = outer_raw_wf.get("references")
    if not isinstance(raw_refs, list):
        return {}
    base_source = (baseline_item.workflow_source or "").strip()
    reference_by_node: dict[str, list[str]] = {}
    for entry in raw_refs:
        if not isinstance(entry, Mapping):
            continue
        ref_name = str(entry.get("name") or "").strip()
        ref_dir_raw = str(entry.get("directory") or "").strip()
        if not ref_name:
            continue
        ref_dir = (
            Path(ref_dir_raw).resolve()
            if ref_dir_raw
            else (output_root / ref_name).resolve()
        )
        if ref_dir == session_root:
            continue
        ref_raw_wf = read_raw_workflow_record(ref_dir) if ref_dir.is_dir() else None
        if ref_raw_wf is not None:
            ref_wf_name = str(ref_raw_wf.get("workflow_name") or "").strip()
            ref_wf_spec = str(ref_raw_wf.get("workflow_spec") or "").strip()
            if base_source and base_source not in (ref_wf_name, ref_wf_spec):
                continue
        reference_by_node.setdefault(BASELINE_ID, []).append(ref_name)
    return reference_by_node


def match_workspace_node_id(
    raw_wf_path: str | None,
    *,
    node_ids: set[str],
    ws_path_to_id: Mapping[Path, str],
    workspaces_root: Path,
) -> str | None:
    """Match a workflow path against `workspaces/<id>-*` or `ExplorationItem.code_workspace_path`."""
    if not raw_wf_path or not raw_wf_path.strip():
        return None
    candidate = Path(raw_wf_path.strip()).expanduser()
    if candidate.name == "workflow.py":
        candidate = candidate.parent
    with suppress(OSError):
        resolved = candidate.resolve()
        if (direct := ws_path_to_id.get(resolved)) is not None:
            return direct
        if resolved.parent == workspaces_root:
            prefix, sep, _ = resolved.name.partition("-")
            if sep and prefix in node_ids:
                return prefix
    return None


def classify_candidate_directories(
    *,
    candidate_dirs: Mapping[str, Path],
    subworkflow_by_name: Mapping[str, SubworkflowBinding],
    node_ids: set[str],
    ws_path_to_id: Mapping[Path, str],
    workspaces_root: Path,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Bucket candidate child directories into `(live_by_node, historical_by_node)`."""
    live_by_node: dict[str, list[str]] = {}
    historical_by_node: dict[str, list[str]] = {}
    for sname, sdir in candidate_dirs.items():
        if not sdir.is_dir():
            continue
        wf_info = read_observed_workflow_session(sdir)
        raw_inner_wf = read_raw_workflow_record(sdir)
        is_running = bool(wf_info and str(wf_info.get("state") or "") == "running")
        spec_cid = (
            match_workspace_node_id(
                str(raw_inner_wf.get("workflow_spec") or ""),
                node_ids=node_ids,
                ws_path_to_id=ws_path_to_id,
                workspaces_root=workspaces_root,
            )
            if isinstance(raw_inner_wf, Mapping)
            else None
        )
        active_cid: str | None = None
        active_wf_file = sdir / "runtime" / "active_workflow.json"
        if active_wf_file.is_file():
            with suppress(OSError, ValueError):
                parsed_aw = json.loads(active_wf_file.read_text("utf-8"))
                if isinstance(parsed_aw, Mapping) and parsed_aw.get("status") == "active":
                    active_cid = match_workspace_node_id(
                        str(parsed_aw.get("workflow_dir") or ""),
                        node_ids=node_ids,
                        ws_path_to_id=ws_path_to_id,
                        workspaces_root=workspaces_root,
                    )

        current_cid = active_cid or spec_cid
        if current_cid is None and (bound_sub := subworkflow_by_name.get(sname)) is not None:
            current_cid = bound_sub.node_id if bound_sub.node_id in node_ids else None
        if current_cid is not None:
            target_bucket = live_by_node if is_running else historical_by_node
            target_bucket.setdefault(current_cid, []).append(sname)
            if spec_cid is not None and spec_cid != current_cid:
                historical_by_node.setdefault(spec_cid, []).append(sname)

        history_file = sdir / "runtime" / "workflow_archive" / "history.jsonl"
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
                            arch_cid = match_workspace_node_id(
                                str(row.get(key) or ""),
                                node_ids=node_ids,
                                ws_path_to_id=ws_path_to_id,
                                workspaces_root=workspaces_root,
                            )
                            if arch_cid is not None and arch_cid != current_cid:
                                historical_by_node.setdefault(arch_cid, []).append(sname)
    return live_by_node, historical_by_node


def resolve_child_metadata(
    sname: str,
    *,
    candidate_dirs: Mapping[str, Path],
    subworkflow_by_name: Mapping[str, SubworkflowBinding],
    local_meta: dict[str, tuple[str, str, str, int, int, int]],
    stats_cache: ChildSessionStatsCache | None,
) -> tuple[str, str, str, int, int, int]:
    """Return `(workflow_name, state, summary, total_nodes, mature_nodes, knowledge_count)`."""
    if (cached_meta := local_meta.get(sname)) is not None:
        return cached_meta
    sdir = candidate_dirs.get(sname)
    bound_sub = subworkflow_by_name.get(sname)
    if sdir is None or not sdir.is_dir():
        meta = (
            bound_sub.workflow_name if bound_sub else "",
            bound_sub.state if bound_sub else "",
            bound_sub.summary if bound_sub else "",
            0,
            0,
            0,
        )
        local_meta[sname] = meta
        return meta

    raw_wf = read_raw_workflow_record(sdir) or {}
    wf_info = read_observed_workflow_session(sdir)
    wf_name = str(
        raw_wf.get("workflow_name")
        or (bound_sub.workflow_name if bound_sub else "")
        or ""
    ).strip()
    state_val = str(
        (wf_info or {}).get("state")
        or raw_wf.get("state")
        or (bound_sub.state if bound_sub else "")
        or "completed"
    ).strip().lower()
    stats = inspect_child_stats(sdir, stats_cache=stats_cache)
    summary_val = (bound_sub.summary if (bound_sub and bound_sub.summary) else "") or (
        stats.outcome_summary if state_val != "running" else ""
    )
    meta = (
        wf_name,
        state_val,
        summary_val,
        stats.total_nodes,
        stats.mature_nodes,
        stats.knowledge_count,
    )
    local_meta[sname] = meta
    return meta


def inspect_child_stats(
    session_directory: Path,
    *,
    stats_cache: ChildSessionStatsCache | None = None,
) -> CachedChildStats:
    """Read `(total_nodes, mature_nodes, knowledge_count, outcome_summary)` cached by `mtime_ns`."""
    db_path = session_directory / "explorations" / "lineage.sqlite3"
    db_sig: tuple[int, int] | None = None
    with suppress(OSError):
        st = db_path.stat()
        db_sig = (st.st_mtime_ns, st.st_size)

    kb_root = session_directory / "knowledge_base"
    kb_sig: tuple[int, int] | None = None
    if kb_root.is_dir():
        max_mtime = 0
        idx_count = 0
        for idx_file in (
            kb_root / "knowledge" / "index.md",
            kb_root / "meta-knowledge" / "index.md",
        ):
            with suppress(OSError):
                ist = idx_file.stat()
                max_mtime = max(max_mtime, ist.st_mtime_ns)
                idx_count += 1
        kb_sig = (max_mtime, idx_count)

    cached = stats_cache.get(session_directory) if stats_cache is not None else None
    if cached is not None and cached.db_sig == db_sig and cached.kb_sig == kb_sig:
        return cached

    total_nodes = 0
    mature_nodes = 0
    latest_mature_summary = ""
    if db_sig is not None:
        with suppress(Exception):
            child_items = ExplorationPool(session_directory, read_only=True).list()
            total_nodes = len(child_items)
            mature_items = [it for it in child_items if it.status == "mature"]
            mature_nodes = len(mature_items)
            if mature_items:
                chosen = mature_items[-1]
                raw_text = (chosen.analysis_summary or chosen.description or chosen.name).strip()
                first_line = next((ln.strip() for ln in raw_text.splitlines() if ln.strip()), "")
                latest_mature_summary = first_line[:160]

    knowledge_count = 0
    if kb_sig is not None:
        with suppress(Exception):
            kb_store = KnowledgeBase(session_directory)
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


def read_raw_workflow_record(target_dir: Path) -> dict[str, Any] | None:
    """Parse `<target_dir>/runtime/workflow.json` without process liveness probing."""
    wf_path = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    if not wf_path.is_file():
        return None
    with suppress(OSError, ValueError):
        parsed = json.loads(wf_path.read_text("utf-8"))
        if isinstance(parsed, dict):
            return parsed
    return None


def read_observed_workflow_session(target_dir: Path) -> dict[str, Any] | None:
    """Read live-reconciled session metadata via `WorkflowRunner.read_workflow_session`."""
    with suppress(Exception):
        return WorkflowRunner.read_workflow_session(target_dir)
    return None
