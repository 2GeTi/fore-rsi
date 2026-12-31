# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single read-only SQLite and disk snapshot view shared by Watchdog, Checker, Coordinator, and TUI.

Replaces the four legacy duplicate monitors (`host_pulse`, `activity_pulse`, `session_monitor`,
`status_header`) with one thin WAL-token-cached view free of bash-slice regexes and heuristic
counters, aggregating both the target session and its attached `subworkflows/*` seats.
"""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import subprocess
import threading
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import monotonic
from typing import TYPE_CHECKING, NamedTuple

from forersi.agent_runtimes.usage.saved_transcript import (
    count_member_tool_breakdown,
    count_member_tool_calls,
)
from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    collect_session_usage,
    format_token_count,
    format_usd,
)
from forersi.agent_runtimes.usage.transcript_heritage import (
    format_transcript_file_stats,
    materialize_transcript_text_view,
)
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.sessions.location import is_foreign_os_path, read_session_workflow_record
from forersi.utils.paths import prune_covered_directories, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.evaluation.metrics import (
    ComparisonKey,
    match_active_landmarks_for_key,
)
from forersi.workflow_runtimes.evaluation.report import (
    PRIVATE_EVAL_CONTAINER_NAME,
    resolve_existing_private_eval_directory,
)
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    SETTLED_EXPLORATION_STATUSES,
    DatabaseCommitToken,
    ExplorationItem,
    ExplorationPool,
    database_commit_token,
    is_unprobed_draft_retirement,
)
from forersi.workflow_runtimes.exploration_pool.task_state import read_reference_landmarks
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

__all__ = [
    "READ_TOOL_TOKENS",
    "CacheSubdirs",
    "MemberSnapshot",
    "NodeSnapshot",
    "SessionMonitor",
    "SessionSnapshot",
    "build_checker_header",
    "build_monitored_session_context",
    "build_session_overview",
    "build_status_header",
    "capture_session_snapshot",
    "collect_session_telemetry_metrics",
    "collect_target_accessible_directories",
    "compute_touched_file_line_deltas",
    "count_member_tool_breakdown",
    "count_member_tool_calls",
    "extract_dead_end_triples",
    "filter_non_report_primary_paths",
    "format_session_snapshot",
    "read_agent_state_rows",
    "read_pool_items_safe",
    "resolve_cache_subdirs",
    "resolve_monitored_session_target",
    "summarize_external_landmarks",
    "write_workflow_telemetry_summary",
]

WORKFLOW_TELEMETRY_SUMMARY_FILENAME = "telemetry_summary.json"
READ_TOOL_TOKENS: frozenset[str] = frozenset(
    {
        "read",
        "read_file",
        "grep",
        "rg",
        "glob",
        "find",
        "find_by_name",
        "grep_search",
        "ls",
        "list_dir",
        "search",
        "view",
        "view_file",
        "inspect",
    }
)
DERIVED_SUMMARY_REPORT_FILENAMES: frozenset[str] = frozenset(
    {"experiment_report.md", "exploration_map.md", "frontier_brief.md", "record.md", "report.md"}
)
_MAX_POOL_CACHE = 64
_POOL_CACHE_LOCK = threading.Lock()
_POOL_CACHE: OrderedDict[Path, tuple[DatabaseCommitToken, tuple[ExplorationItem, ...]]] = (
    OrderedDict()
)


@dataclass(frozen=True, slots=True)
class MemberSnapshot:
    """Thin factual row for one seat loaded from `runtime/agent_states.json` or `subworkflows/*`."""

    member: str
    role: str
    state: str
    step: str
    item_ids: tuple[str, ...]
    turn_started_at_seconds: float | None = None
    transcript_path: str = ""
    tool_calls: int = 0
    model: str = ""
    effort: str = ""
    subworkflow: str = ""
    harness: str = ""


@dataclass(frozen=True, slots=True)
class NodeSnapshot:
    """Thin factual row for one exploration node loaded from `explorations/lineage.sqlite3`."""

    exploration_id: str
    name: str
    status: str
    parent_ids: tuple[str, ...]
    metrics: tuple[tuple[str, float | None, str], ...]
    code_workspace_path: str = ""
    checker_name: str = ""
    branch_stop_reason: str = ""


@dataclass(frozen=True, slots=True)
class SessionSnapshot:
    """Unified read-only SQLite + disk snapshot shared by Watchdog, Checker, Coordinator, and TUI."""

    session_directory: Path
    session_name: str
    exists: bool
    state: str
    workflow_spec: str
    stop_reason: str
    baseline_settled: bool
    nodes: tuple[NodeSnapshot, ...]
    members: tuple[MemberSnapshot, ...]
    usage: SessionUsageSummary
    eval_workers_dir: Path | None
    private_eval_dir: Path | None
    checker_review_history_dir: Path | None
    session_knowledge_dir: Path | None
    watchdog_reports_count: int
    settled_node_p50_seconds: float = 0.0
    hardware_settled_items: int = 0
    active_workflow_status: str | None = None
    active_workflow_dir: str | None = None
    active_workflow_error: str | None = None
    pool_read_error: str = ""
    external_landmark_lines: tuple[str, ...] = ()

    @property
    def total_items(self) -> int:
        return len(self.nodes)

    @property
    def total_nodes(self) -> int:
        return len(self.nodes)

    @property
    def mature_nodes(self) -> tuple[NodeSnapshot, ...]:
        return tuple(n for n in self.nodes if n.status == "mature")

    @property
    def reference_nodes(self) -> tuple[NodeSnapshot, ...]:
        return tuple(n for n in self.nodes if n.status == "reference")

    @property
    def mature_items(self) -> int:
        return len(self.mature_nodes)

    @property
    def settled_nodes(self) -> tuple[NodeSnapshot, ...]:
        return tuple(n for n in self.nodes if n.status in SETTLED_EXPLORATION_STATUSES)

    @property
    def settled_items(self) -> int:
        return len(self.settled_nodes)

    @property
    def active_nodes(self) -> tuple[NodeSnapshot, ...]:
        return tuple(n for n in self.nodes if n.status not in SETTLED_EXPLORATION_STATUSES)

    @property
    def live_running_agents(self) -> int:
        return sum(1 for m in self.members if m.state == "running")

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["session_directory"] = str(self.session_directory)
        return data


def read_pool_items_safe(session_directory: Path) -> list[ExplorationItem]:
    """Read `ExplorationItem` rows from SQLite using a WAL-token cache without raising on locks."""
    resolved = session_directory.resolve()
    db_path = resolved / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    if not db_path.is_file():
        return []
    token = database_commit_token(db_path)
    if token is not None:
        with _POOL_CACHE_LOCK:
            cached = _POOL_CACHE.get(db_path)
            if cached is not None and cached[0] == token:
                _POOL_CACHE.move_to_end(db_path)
                return list(cached[1])
    try:
        items = tuple(ExplorationPool(resolved, read_only=True).list())
    except (OSError, sqlite3.Error, ValueError):
        return []
    if token is not None:
        with _POOL_CACHE_LOCK:
            _POOL_CACHE[db_path] = (token, items)
            _POOL_CACHE.move_to_end(db_path)
            while len(_POOL_CACHE) > _MAX_POOL_CACHE:
                _POOL_CACHE.popitem(last=False)
    return list(items)


def _read_single_agent_states_file(
    states_file: Path,
    *,
    subworkflow: str = "",
) -> list[dict[str, object]]:
    """Read and normalize rows from one `agent_states.json`, always populating `member`."""
    if not states_file.is_file():
        return []
    rows: list[dict[str, object]] = []
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        payload = json.loads(states_file.read_text(encoding="utf-8"))
        raw_members = payload.get("members") if isinstance(payload, dict) else None
        if not isinstance(raw_members, list):
            return []
        for entry in raw_members:
            if not isinstance(entry, dict):
                continue
            wg = str(entry.get("workgroup") or "").strip()
            ag = str(entry.get("agent") or "").strip()
            full = str(entry.get("member") or (f"{wg}/{ag}" if wg and ag else ag)).strip()
            if not full:
                continue
            normalized = dict(entry)
            normalized["member"] = full
            if subworkflow and not normalized.get("subworkflow"):
                normalized["subworkflow"] = subworkflow
            rows.append(normalized)
    return rows


def read_agent_state_rows(
    session_directory: Path,
    *,
    include_subworkflows: bool = True,
) -> list[dict[str, object]]:
    """Read live seat rows across `<session>/runtime/agent_states.json` and `subworkflows/*`."""
    resolved = session_directory.resolve()
    rows = _read_single_agent_states_file(
        resolved / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    )
    if include_subworkflows:
        sub_root = resolved / "subworkflows"
        if sub_root.is_dir():
            for child in sorted(sub_root.iterdir()):
                if not child.is_dir():
                    continue
                sub_rows = _read_single_agent_states_file(
                    child / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json",
                    subworkflow=child.name,
                )
                rows.extend(sub_rows)
    return rows


def capture_session_snapshot(session_directory: Path) -> SessionSnapshot:
    """Capture one WAL-cached read-only snapshot directly from SQLite and runtime JSON files."""
    resolved = session_directory.resolve()
    if not resolved.is_dir():
        return SessionSnapshot(
            session_directory=resolved,
            session_name=resolved.name,
            exists=False,
            state="missing",
            workflow_spec="",
            stop_reason="",
            baseline_settled=False,
            nodes=(),
            members=(),
            usage=SessionUsageSummary(),
            eval_workers_dir=None,
            private_eval_dir=None,
            checker_review_history_dir=None,
            session_knowledge_dir=None,
            watchdog_reports_count=0,
        )

    rec = read_session_workflow_record(resolved) or {}
    state = str(rec.get("state") or "unknown")
    workflow_spec = str(rec.get("workflow_spec") or rec.get("workflow_name") or "").strip()
    stop_reason = str(rec.get("stop_reason") or "")

    active_wf_status: str | None = None
    active_wf_dir: str | None = None
    active_wf_err: str | None = None
    active_wf_file = resolved / WorkflowConfig.RUNTIME_DIR_NAME / "active_workflow.json"
    if active_wf_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            raw_aw = json.loads(active_wf_file.read_text(encoding="utf-8"))
            if isinstance(raw_aw, dict):
                active_wf_status = str(raw_aw.get("status") or "").strip() or None
                active_wf_dir = str(raw_aw.get("workflow_dir") or "").strip() or None
                active_wf_err = str(raw_aw.get("error") or "").strip() or None

    pool_error = ""
    items: list[ExplorationItem] = []
    db_path = resolved / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    if db_path.is_file():
        items = read_pool_items_safe(resolved)
        if not items:
            try:
                ExplorationPool(resolved, read_only=True).list()
            except (OSError, sqlite3.Error, ValueError) as exc:
                pool_error = str(exc)

    nodes: list[NodeSnapshot] = []
    baseline_settled = False
    for it in items:
        eid = (it.exploration_id or "").strip()
        if not eid:
            continue
        metrics_list = [
            (m.condition or m.metric or "metric", m.value, m.status) for m in it.measurements
        ]
        if not metrics_list and it.experiment_results:
            for rec in it.experiment_results:
                for mk, mv in rec.metrics.items():
                    metrics_list.append((f"{rec.label}:{mk}" if rec.label else mk, mv, "valid"))
        metrics_tuple = tuple(metrics_list)
        if eid == BASELINE_ID and (
            it.status in SETTLED_EXPLORATION_STATUSES
            or bool(it.experiment_results)
            or any(
                m.status in ("valid", "reference") and m.value is not None for m in it.measurements
            )
        ):
            baseline_settled = True
        nodes.append(
            NodeSnapshot(
                exploration_id=eid,
                name=it.name,
                status=it.status,
                parent_ids=tuple(it.parent_exploration_ids),
                metrics=metrics_tuple,
                code_workspace_path=it.code_workspace_path or "",
                checker_name=str(it.checker_name or "").strip(),
                branch_stop_reason=str(it.branch_stop_reason or "").strip(),
            )
        )

    members: list[MemberSnapshot] = []
    for row in read_agent_state_rows(resolved, include_subworkflows=True):
        full = str(row.get("member") or "").strip()
        if not full:
            continue
        raw_ids = row.get("item_ids")
        item_ids = (
            tuple(str(cid).strip() for cid in raw_ids if str(cid).strip())
            if isinstance(raw_ids, list)
            else ()
        )
        raw_ts = row.get("turn_started_at_seconds")
        turn_ts = (
            float(raw_ts)
            if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool)
            else None
        )
        raw_tools = row.get("tool_calls")
        tool_calls = (
            int(raw_tools) if isinstance(raw_tools, int) and not isinstance(raw_tools, bool) else 0
        )
        members.append(
            MemberSnapshot(
                member=full,
                role=str(row.get("role") or "").strip(),
                state=str(row.get("state") or "unknown").strip(),
                step=str(row.get("step") or "").strip(),
                item_ids=item_ids,
                turn_started_at_seconds=turn_ts,
                transcript_path=str(row.get("transcript_path") or "").strip(),
                tool_calls=tool_calls,
                model=str(row.get("model") or "").strip(),
                effort=str(row.get("effort") or "").strip(),
                subworkflow=str(row.get("subworkflow") or "").strip(),
                harness=str(row.get("harness") or "").strip(),
            )
        )

    usage = collect_session_usage(resolved)
    runtime_dir = resolved / WorkflowConfig.RUNTIME_DIR_NAME
    eval_workers = runtime_dir / "eval" / "workers"
    private_eval = resolve_existing_private_eval_directory(resolved)
    checker_hist = (
        resolved
        / "subworkflows"
        / "sidecar-checker"
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "review_history"
    )
    kb_dir = resolved / "knowledge"
    wd_count = len(WatchdogReports(resolved).published_names())

    med_dur, _ = summarize_full_evaluation_durations(items)
    hw_settled = sum(
        1
        for it in items
        if it.exploration_id != BASELINE_ID
        and it.reused_from is None
        and it.status in SETTLED_EXPLORATION_STATUSES
        and not is_unprobed_draft_retirement(it)
    )
    landmark_lines, _ = summarize_external_landmarks(resolved, items=items)
    return SessionSnapshot(
        session_directory=resolved,
        session_name=resolved.name,
        exists=True,
        state=state,
        workflow_spec=workflow_spec,
        stop_reason=stop_reason,
        baseline_settled=baseline_settled,
        nodes=tuple(nodes),
        members=tuple(members),
        usage=usage,
        eval_workers_dir=eval_workers.resolve() if eval_workers.is_dir() else None,
        private_eval_dir=private_eval,
        checker_review_history_dir=checker_hist.resolve() if checker_hist.is_dir() else None,
        session_knowledge_dir=kb_dir.resolve() if kb_dir.is_dir() else None,
        watchdog_reports_count=wd_count,
        settled_node_p50_seconds=med_dur or 0.0,
        hardware_settled_items=hw_settled,
        active_workflow_status=active_wf_status,
        active_workflow_dir=active_wf_dir,
        active_workflow_error=active_wf_err,
        pool_read_error=pool_error,
        external_landmark_lines=landmark_lines,
    )


def summarize_external_landmarks(
    session_directory: Path,
    *,
    items: Sequence[ExplorationItem] | None = None,
) -> tuple[tuple[str, ...], bool]:
    """Summarize active external landmarks (including unmatched axes) and whether any remain unbeaten."""
    resolved = session_directory.expanduser().resolve()
    active_landmarks = [
        lm for lm in read_reference_landmarks(resolved) if not lm.falsified_by_checker
    ]
    if not active_landmarks:
        return (), False

    resolved_items = list(items) if items is not None else read_pool_items_safe(resolved)
    best_by_key: dict[ComparisonKey, float] = {}
    for item in resolved_items:
        eid = (item.exploration_id or "").strip()
        if eid != BASELINE_ID and item.status not in ("mature", "reference"):
            continue
        for meas in item.measurements:
            if (
                meas.status not in ("valid", "reference")
                or meas.value is None
                or not math.isfinite(meas.value)
            ):
                continue
            key: ComparisonKey = (meas.condition, meas.metric, meas.unit, meas.direction)
            val = float(meas.value)
            prev = best_by_key.get(key)
            if prev is None or (val > prev if meas.direction == "higher" else val < prev):
                best_by_key[key] = val

    kind_priority = {
        "leaderboard_target": 0,
        "paper_sota": 1,
        "oss_floor": 2,
        "theoretical_bound": 3,
        "official_reference": 4,
    }
    scored_entries: list[tuple[tuple[int, int, int], str]] = []
    has_unbeaten = False
    for idx, lm in enumerate(active_landmarks):
        axis = (
            f"{lm.condition}/{lm.metric}"
            if lm.condition and lm.metric
            else (lm.metric or lm.condition or "metric")
        )
        unit_suffix = f" {lm.unit}" if lm.unit else ""
        dir_part = f", {lm.direction}" if lm.direction else ""
        matched_keys = [
            key for key in best_by_key if lm in match_active_landmarks_for_key(key, (lm,))
        ]
        kp = kind_priority.get(lm.kind, 3)
        if matched_keys:
            direction = lm.direction or matched_keys[0][3]
            best_val = (
                max(best_by_key[k] for k in matched_keys)
                if direction == "higher"
                else min(best_by_key[k] for k in matched_keys)
            )
            beaten = (best_val >= lm.value) if direction == "higher" else (best_val <= lm.value)
            if not beaten:
                has_unbeaten = True
            scored_entries.append(
                (
                    (1 if beaten else 0, kp, idx),
                    f"{lm.label}={lm.value:g}{unit_suffix} ({axis}{dir_part}, {lm.kind}; "
                    f"best={best_val:g}, {'beaten' if beaten else 'unbeaten'})",
                )
            )
        else:
            has_unbeaten = True
            scored_entries.append(
                (
                    (0, kp, idx),
                    f"{lm.label}={lm.value:g}{unit_suffix} ({axis}{dir_part}, {lm.kind}; unmatched)",
                )
            )
    scored_entries.sort(key=lambda pair: pair[0])
    return tuple(text for _, text in scored_entries), has_unbeaten


def _top_level_root_id(
    node_id: str,
    parent_map: Mapping[str, tuple[str, ...]],
) -> str:
    """Resolve the top-level non-baseline root branch ancestor for `node_id`."""
    cur = node_id
    seen: set[str] = {cur}
    while True:
        parents = [p for p in parent_map.get(cur, ()) if p and p != BASELINE_ID]
        if not parents:
            return cur
        nxt = parents[0]
        if nxt in seen or nxt not in parent_map:
            return cur
        seen.add(nxt)
        cur = nxt


def _format_lineage_summary(nodes: Sequence[NodeSnapshot]) -> str:
    """Render a compact single-line root-lineage concentration summary for non-baseline nodes."""
    non_baseline = [
        n
        for n in nodes
        if n.exploration_id != BASELINE_ID
        and n.status != "rejected"
        and not (n.status == "selecting" and not n.parent_ids)
    ]
    if not non_baseline:
        return ""
    parent_map = {n.exploration_id: n.parent_ids for n in nodes if n.status != "rejected"}
    roots_by_id = {
        n.exploration_id: _top_level_root_id(n.exploration_id, parent_map) for n in non_baseline
    }

    last_new_root_idx: int | None = None
    for idx, node in enumerate(non_baseline):
        if roots_by_id[node.exploration_id] == node.exploration_id:
            last_new_root_idx = idx
    since_last_root = (
        len(non_baseline) - 1 - last_new_root_idx
        if last_new_root_idx is not None
        else len(non_baseline)
    )

    parts: list[str] = []
    active = [n for n in non_baseline if n.status not in SETTLED_EXPLORATION_STATUSES]
    if active:
        active_counts = Counter(roots_by_id[n.exploration_id] for n in active)
        top_root, top_count = active_counts.most_common(1)[0]
        root_word = "root" if len(active_counts) == 1 else "roots"
        parts.append(
            f"active={top_count}/{len(active)} on root #{top_root} ({len(active_counts)} {root_word})"
        )
    recent_settled = [n for n in non_baseline if n.status in SETTLED_EXPLORATION_STATUSES][-10:]
    if recent_settled:
        settled_counts = Counter(roots_by_id[n.exploration_id] for n in recent_settled)
        top_root, top_count = settled_counts.most_common(1)[0]
        root_word = "root" if len(settled_counts) == 1 else "roots"
        parts.append(
            f"recent_settled={top_count}/{len(recent_settled)} on root #{top_root} "
            f"({len(settled_counts)} {root_word})"
        )
    parts.append(f"nodes_since_last_new_root={since_last_root}")
    return "Lineage: " + ", ".join(parts) + "."


def _format_model_families_summary(members: Sequence[MemberSnapshot]) -> str:
    """Render active builder vs Checker model families so Watchdog spots same-family fallback immediately."""
    live = [m for m in members if m.state not in ("retired", "failed")]
    builder_roles = ("Explorer", "Supervisor", "Maintainer")
    builders = [m for m in live if m.role in builder_roles]
    checkers = [m for m in live if m.role == "Checker"]
    if not builders or not checkers:
        return ""
    from forersi.workflow_runtimes.agent_scheduler import infer_model_family

    builder_label = "/".join(dict.fromkeys(m.role for m in builders))
    builder_fams = sorted(
        {
            fam
            for m in builders
            if (fam := infer_model_family(m.harness, m.model)) and fam != "unknown"
        }
    )
    checker_fams = sorted(
        {
            fam
            for m in checkers
            if (fam := infer_model_family(m.harness, m.model)) and fam != "unknown"
        }
    )
    if not builder_fams or not checker_fams:
        return ""
    overlap = sorted(set(builder_fams) & set(checker_fams))
    status = f"same-family overlap: {', '.join(overlap)}" if overlap else "cross-family"
    return (
        f"Model families: {builder_label}={','.join(builder_fams)}, "
        f"Checker={','.join(checker_fams)} ({status})."
    )


_MAX_SETTLED_KEY_NODES = 24
_MAX_RECENT_OTHER_SETTLED_KEY_NODES = 6
_MAX_SNAPSHOT_SEATS = 24


def _read_subworkflow_elapsed_seconds(session_dir: Path, subworkflow: str) -> float | None:
    """Read active elapsed seconds from `<session>/subworkflows/<subworkflow>/runtime/task/elapsed.json`."""
    elapsed_file = (
        session_dir
        / "subworkflows"
        / subworkflow
        / WorkflowConfig.RUNTIME_DIR_NAME
        / "task"
        / "elapsed.json"
    )
    if not elapsed_file.is_file():
        return None
    with suppress(OSError, UnicodeError, json.JSONDecodeError, ValueError):
        raw = json.loads(elapsed_file.read_text(encoding="utf-8"))
        val = raw.get("elapsed_seconds") if isinstance(raw, dict) else None
        if (
            isinstance(val, int | float)
            and not isinstance(val, bool)
            and math.isfinite(float(val))
            and float(val) >= 0.0
        ):
            return float(val)
    return None


def _format_turn_age_clause(
    member: MemberSnapshot,
    *,
    snapshot: SessionSnapshot,
    sub_elapsed_cache: dict[str, float | None],
) -> str:
    """Format ` turn=Xm` (or ` turn=Xs`) for a running seat with a recorded turn start timestamp."""
    if member.state != "running" or member.turn_started_at_seconds is None:
        return ""
    current_elapsed = snapshot.usage.active_seconds
    if member.subworkflow:
        if member.subworkflow not in sub_elapsed_cache:
            sub_elapsed_cache[member.subworkflow] = _read_subworkflow_elapsed_seconds(
                snapshot.session_directory, member.subworkflow
            )
        if sub_elapsed_cache[member.subworkflow] is not None:
            current_elapsed = sub_elapsed_cache[member.subworkflow]
    if current_elapsed is None or current_elapsed < member.turn_started_at_seconds:
        return ""
    age_seconds = max(0.0, current_elapsed - member.turn_started_at_seconds)
    if age_seconds >= 60.0:
        return f" turn={int(age_seconds // 60)}m"
    return f" turn={round(age_seconds)}s"


def _read_text_view_and_cached_full_stats(text_view: Path, full_raw: Path) -> tuple[str, str]:
    """Compute `(text_stats, full_stats)` from a single read of `text_view` (zero re-reads of `full_raw`)."""
    raw = b""
    with suppress(OSError):
        raw = text_view.read_bytes()
    text_size = len(raw)
    text_lines = raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)
    text_size_label = f"{round(text_size / 1_024):,}KB" if text_size >= 1_024 else f"{text_size:,}B"
    text_stats = f"({text_lines}L, {text_size_label})"

    full_stats = ""
    for raw_line in raw.split(b"\n", 4)[:4]:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if line.startswith("- Complete raw transcript: "):
            _, sep, tail = line.rpartition("` ")
            if sep and tail.startswith("(") and tail.endswith(")"):
                full_stats = tail
            break
    if not full_stats:
        full_size = 0
        with suppress(OSError):
            full_size = full_raw.stat().st_size
        full_size_label = (
            f"{round(full_size / 1_024):,}KB" if full_size >= 1_024 else f"{full_size:,}B"
        )
        full_stats = f"({full_size_label})"
    return text_stats, full_stats


def format_session_snapshot(
    snapshot: SessionSnapshot,
    *,
    include_spend: bool = True,
    include_private_eval: bool = True,
    focus_node_ids: Sequence[str] = (),
    verification_workspaces: Mapping[str, Path] | None = None,
    transcript_text_view_dir: Path | None = None,
) -> str:
    """Render a compact 1-2 KB pure-fact index for Watchdog, Checker, Coordinator, and TUI."""
    lines: list[str] = [
        f"Session `{snapshot.session_name}` (`{snapshot.session_directory}`): "
        f"state={snapshot.state}, workflow={snapshot.workflow_spec or 'unknown'}, "
        f"baseline_#0={'settled' if snapshot.baseline_settled else 'pending'}, "
        f"nodes={snapshot.total_nodes} (mature={len(snapshot.mature_nodes)}, "
        f"reference={len(snapshot.reference_nodes)}, "
        f"active={len(snapshot.active_nodes)})."
    ]
    if include_spend:
        total = snapshot.usage.total
        lines.append(
            f"Spend: {format_usd(total.cost_usd)} ({format_token_count(total.total_tokens)} tok, "
            f"active={round(snapshot.usage.active_seconds or 0.0)}s)."
        )
    if lineage_line := _format_lineage_summary(snapshot.nodes):
        lines.append(lineage_line)
    if snapshot.external_landmark_lines:
        lines.append("External landmarks: " + "; ".join(snapshot.external_landmark_lines[:8]) + ".")
    if fam_line := _format_model_families_summary(snapshot.members):
        lines.append(fam_line)
    if snapshot.pool_read_error:
        lines.append(f"SQLite pool warning: {snapshot.pool_read_error}")
    if snapshot.eval_workers_dir is not None:
        lines.append(f"Eval workers dir: `{snapshot.eval_workers_dir}`")
    if include_private_eval and snapshot.private_eval_dir is not None:
        lines.append(f"Private holdout eval dir (restricted): `{snapshot.private_eval_dir}`")
    exploration_map_path = (
        snapshot.session_directory / "explorations" / "exploration_map.md"
    ).resolve()
    if exploration_map_path.is_file():
        lines.append(f"Global exploration map (full DAG & slice table): `{exploration_map_path}`")
    if snapshot.checker_review_history_dir is not None:
        lines.append(f"Checker verdict history dir: `{snapshot.checker_review_history_dir}`")
    if snapshot.session_knowledge_dir is not None:
        lines.append(f"Session knowledge dir: `{snapshot.session_knowledge_dir}`")

    live_members = [m for m in snapshot.members if m.state not in ("retired", "failed")]
    if live_members:
        omitted_seats = max(0, len(live_members) - _MAX_SNAPSHOT_SEATS)
        lines.append(f"Seats (+{omitted_seats} more):" if omitted_seats > 0 else "Seats:")
        sub_elapsed_cache: dict[str, float | None] = {}
        for m in live_members[:_MAX_SNAPSHOT_SEATS]:
            item_clause = f" items=[{','.join('#' + i for i in m.item_ids)}]" if m.item_ids else ""
            step_clause = f" step={m.step}" if m.step else ""
            turn_clause = _format_turn_age_clause(
                m, snapshot=snapshot, sub_elapsed_cache=sub_elapsed_cache
            )
            sub_clause = f" [{m.subworkflow}]" if m.subworkflow else ""
            tx_clause = ""
            if m.transcript_path:
                tx_file = Path(m.transcript_path)
                if transcript_text_view_dir is not None and tx_file.is_file():
                    text_view, full_raw = materialize_transcript_text_view(
                        tx_file,
                        output_dir=transcript_text_view_dir,
                        stem_hint=f"{snapshot.session_name}_{m.member}",
                    )
                    if text_view is not None and text_view.is_file():
                        text_stats, full_stats = _read_text_view_and_cached_full_stats(
                            text_view, full_raw
                        )
                        tx_clause = (
                            f" text=`{text_view}` {text_stats} full=`{full_raw}` {full_stats}"
                        )
                    else:
                        full_stats = format_transcript_file_stats(full_raw)
                        tx_clause = f" transcript=`{full_raw}` {full_stats}"
                else:
                    tx_clause = f" transcript=`{m.transcript_path}`"
            lines.append(
                f"  - {m.member}{sub_clause} ({m.role or 'seat'}, {m.state}{step_clause}"
                f"{turn_clause}{item_clause}, tools={m.tool_calls}{tx_clause})"
            )

    focus_set = {cid.strip().lstrip("#") for cid in focus_node_ids if cid.strip()}
    selected_ids: set[str] = set()
    for node in snapshot.nodes:
        if (
            node.exploration_id == BASELINE_ID
            or node.exploration_id in focus_set
            or node.status not in SETTLED_EXPLORATION_STATUSES
        ):
            selected_ids.add(node.exploration_id)
    remaining_settled = [n for n in snapshot.nodes if n.exploration_id not in selected_ids]
    other_settled = [n for n in remaining_settled if n.status not in ("mature", "reference")]
    mature_ref_settled = [n for n in remaining_settled if n.status in ("mature", "reference")]
    recent_other = other_settled[-_MAX_RECENT_OTHER_SETTLED_KEY_NODES:]
    mature_ref_budget = max(0, _MAX_SETTLED_KEY_NODES - len(recent_other))
    recent_mature_ref = mature_ref_settled[-mature_ref_budget:] if mature_ref_budget > 0 else []
    for node in (*recent_mature_ref, *recent_other):
        selected_ids.add(node.exploration_id)
    nodes_to_show = [node for node in snapshot.nodes if node.exploration_id in selected_ids]
    if nodes_to_show:
        omitted = max(0, len(snapshot.nodes) - len(nodes_to_show))
        header = (
            f"Key nodes (baseline + focus + all active + recent settled; "
            f"{omitted} older settled in exploration_map.md):"
            if omitted > 0
            else "Key nodes:"
        )
        lines.append(header)
        for node in nodes_to_show:
            parents = ",".join(f"#{p}" for p in node.parent_ids) if node.parent_ids else "root"
            metric_parts = [
                f"{k}={v:g}({st})" if v is not None else f"{k}={st}"
                for k, v, st in node.metrics[:6]
            ]
            metrics_txt = ", ".join(metric_parts) if metric_parts else "no metrics"
            ws = (
                str(verification_workspaces[node.exploration_id])
                if verification_workspaces and node.exploration_id in verification_workspaces
                else node.code_workspace_path
            )
            ws_clause = f" ws=`{ws}`" if ws else ""
            chk_clause = f" checker={node.checker_name}" if node.checker_name else ""
            stop_clause = f" note={node.branch_stop_reason[:80]}" if node.branch_stop_reason else ""
            lines.append(
                f"  - #{node.exploration_id} {node.name} [{node.status}] <- {parents} | "
                f"{metrics_txt}{chk_clause}{stop_clause}{ws_clause}"
            )
    return "\n".join(lines)


def build_status_header(
    session_directory: Path,
    *,
    candidate_ids: Sequence[str] = (),
    include_spend: bool = True,
    include_private_eval: bool = True,
    verification_workspaces: Mapping[str, Path] | None = None,
    first_lap_summary: Mapping[str, object] | None = None,
    **_unused: object,
) -> str:
    """Thin entry point projecting `capture_session_snapshot` into a compact factual header."""
    text = format_session_snapshot(
        capture_session_snapshot(session_directory),
        include_spend=include_spend,
        include_private_eval=include_private_eval,
        focus_node_ids=candidate_ids,
        verification_workspaces=verification_workspaces,
    )
    summary_file = (
        session_directory.resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / WORKFLOW_TELEMETRY_SUMMARY_FILENAME
    )
    if summary_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            raw_summary = json.loads(summary_file.read_text(encoding="utf-8"))
            raw_lines = raw_summary.get("summary_lines") if isinstance(raw_summary, dict) else None
            if isinstance(raw_lines, list):
                extra_lines = [str(line).strip() for line in raw_lines if str(line).strip()]
                if extra_lines:
                    text = f"{text}\n" + "\n".join(f"- {line}" for line in extra_lines)
    if isinstance(first_lap_summary, Mapping) and first_lap_summary:
        on_new = first_lap_summary.get("slots_on_active_workflow", 0)
        on_old = first_lap_summary.get("slots_pinned_to_legacy_workflow", 0)
        mech = str(first_lap_summary.get("target_mechanism") or "").strip()
        text = (
            f"{text}\nWorkflow-switch first-lap: {on_new} slot(s) on new workflow, "
            f"{on_old} on prior workflow ({mech})."
        )
    return text


def build_checker_header(
    session_directory: Path,
    *,
    candidate_ids: Sequence[str] = (),
    verification_workspaces: Mapping[str, Path] | None = None,
) -> str:
    """Spend-free factual snapshot header for blind Checker turns."""
    return build_status_header(
        session_directory,
        candidate_ids=candidate_ids,
        include_spend=False,
        verification_workspaces=verification_workspaces,
    )


def build_session_overview(workflow: BaseWorkflow) -> str:
    """Render a concise factual overview of `workflow.session_directory` for Coordinator."""
    return format_session_snapshot(
        capture_session_snapshot(workflow.session_directory),
        include_private_eval=False,
    )


def collect_session_telemetry_metrics(session_directory: Path) -> dict[str, int | float | str]:
    """Return flat numeric counters derived directly from `capture_session_snapshot`."""
    snap = capture_session_snapshot(session_directory)
    return {
        "state": snap.state,
        "nodes_total": snap.total_nodes,
        "mature_nodes": snap.mature_items,
        "settled_nodes": snap.settled_items,
        "active_nodes": len(snap.active_nodes),
        "baseline_settled": int(snap.baseline_settled),
        "live_running_agents": snap.live_running_agents,
        "elapsed_seconds": round(snap.usage.active_seconds or 0.0),
        "total_cost_usd": round(snap.usage.total.cost_usd, 6),
        "total_tokens": snap.usage.total.total_tokens,
        "uses_eval_pool": int(snap.eval_workers_dir is not None or snap.total_nodes > 0),
        "formal_evaluations": sum(
            1 for n in snap.nodes if any(st == "valid" for _, _, st in n.metrics)
        ),
        "off_node_spend_share_pct": 0.0,
    }


def write_workflow_telemetry_summary(
    session_directory: Path,
    summary_lines: Sequence[str],
    *,
    uses_experimenter: bool = False,
) -> Path:
    """Write lightweight `<session>/runtime/workflow/telemetry_summary.json`."""
    out_dir = (
        session_directory.resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
    )
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = out_dir / WORKFLOW_TELEMETRY_SUMMARY_FILENAME
    payload = {
        "uses_experimenter": bool(uses_experimenter),
        "summary_lines": [str(line) for line in summary_lines if str(line).strip()],
    }
    write_private_text(target, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return target


def build_monitored_session_context(
    output_dir: Path,
    session_ref: str,
) -> dict[str, object] | None:
    """Build a compact JSON-serializable snapshot dictionary for a monitored session."""
    _, _, session_dir = resolve_monitored_session_target(output_dir, session_ref)
    snap = capture_session_snapshot(session_dir)
    if not snap.exists:
        return None
    return snap.to_dict()


class SessionMonitor:
    """Minimal zero-LLM watcher over session directories backed solely by `capture_session_snapshot`."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir.resolve()

    def snapshot(self, session_ref: str | None) -> SessionSnapshot | None:
        if not session_ref or not session_ref.strip():
            return None
        _, _, session_dir = resolve_monitored_session_target(self.output_dir, session_ref.strip())
        return capture_session_snapshot(session_dir)

    async def snapshot_async(self, session_ref: str | None) -> SessionSnapshot | None:
        if not session_ref or not session_ref.strip():
            return None
        return await asyncio.to_thread(self.snapshot, session_ref)

    async def wait_for_wakeup(
        self,
        session_ref: str | None,
        *,
        extra_session_refs: Sequence[str] = (),
        timeout_seconds: float | None = None,
        wake_after_events: int = 1,
        interrupt_event: asyncio.Event | None = None,
        on_poll: Callable[[], None] | None = None,
    ) -> tuple[SessionSnapshot | None, list[str]]:
        """Sleep at 0 tokens until settled progress, terminal exit, interrupt, or timeout."""
        if timeout_seconds is None and interrupt_event is None:
            raise ValueError(
                "wait_for_wakeup requires either `timeout_seconds` or `interrupt_event` to bound waiting."
            )
        targets = [r.strip() for r in (session_ref, *extra_session_refs) if r and r.strip()]
        baselines: dict[str, SessionSnapshot] = {}
        primary: SessionSnapshot | None = None
        for ref in targets:
            snap = await self.snapshot_async(ref)
            if snap is not None:
                if primary is None:
                    primary = snap
                baselines[ref] = snap

        deadline = (
            monotonic() + max(0.0, float(timeout_seconds)) if timeout_seconds is not None else None
        )
        event_target = max(1, int(wake_after_events))
        while True:
            if interrupt_event is not None and interrupt_event.is_set():
                return primary, ["operator_or_stop_signal"]
            if callable(on_poll):
                on_poll()
            for ref in targets:
                cur = await self.snapshot_async(ref)
                if cur is None:
                    continue
                if ref == (session_ref or "").strip():
                    primary = cur
                base = baselines.get(ref)
                if base is None:
                    baselines[ref] = cur
                    continue
                if cur.active_workflow_status in ("rolled_back", "rejected") and (
                    cur.active_workflow_status != base.active_workflow_status
                ):
                    return primary, [f"overlay_{cur.active_workflow_status}"]
                if base.state == "running" and cur.state != "running":
                    return primary, [f"inner_session_{cur.state}"]
                if not base.baseline_settled and cur.baseline_settled:
                    return primary, ["baseline_settled"]
                if cur.settled_items - base.settled_items >= event_target:
                    return primary, ["inner_progress_advanced"]
                if cur.watchdog_reports_count > base.watchdog_reports_count:
                    return primary, ["inner_watchdog_report_published"]
            if deadline is not None and monotonic() >= deadline:
                return primary, ["scheduled_check_window"]
            sleep_for = 1.0 if deadline is None else min(1.0, max(0.05, deadline - monotonic()))
            if interrupt_event is not None:
                with suppress(TimeoutError):
                    await asyncio.wait_for(interrupt_event.wait(), timeout=sleep_for)
            else:
                await asyncio.sleep(sleep_for)


def resolve_monitored_session_target(output_dir: Path, session_ref: str) -> tuple[str, Path, Path]:
    """Resolve `session_ref` (session name or directory path) into `(name, parent_dir, resolved_dir)`."""
    cleaned = session_ref.strip()
    raw_path = Path(cleaned).expanduser()
    if raw_path.is_absolute() or "/" in cleaned or "\\" in cleaned:
        resolved = raw_path.resolve()
        return resolved.name, resolved.parent, resolved
    root = output_dir.resolve()
    resolved = (root / cleaned).resolve()
    return cleaned, root, resolved


def collect_target_accessible_directories(
    target_dir: Path | None,
    *,
    pool: ExplorationPool | None = None,
    exclude_private_eval: bool = False,
    include_private_eval: bool = False,
) -> tuple[Path, ...]:
    """Collect safe readable directories inside `target_dir`, skipping foreign-OS paths and optionally isolating `private_eval`."""
    if target_dir is None or not target_dir.is_dir():
        return ()
    resolved_target = target_dir.resolve()
    legacy_private = resolved_target / WorkflowConfig.RUNTIME_DIR_NAME / "private_eval"
    resolved_legacy_private = legacy_private.resolve()
    existing_private_eval = (
        resolve_existing_private_eval_directory(resolved_target) if exclude_private_eval else None
    )

    def _points_to_private_eval(candidate: Path) -> bool:
        try:
            resolved_cand = candidate.resolve()
        except OSError:
            return True
        return (
            PRIVATE_EVAL_CONTAINER_NAME in resolved_cand.parts
            or resolved_cand.is_relative_to(resolved_legacy_private)
            or (
                existing_private_eval is not None
                and resolved_cand.is_relative_to(existing_private_eval)
            )
        )

    if exclude_private_eval and _points_to_private_eval(resolved_target):
        return ()

    dirs: list[Path] = []
    needs_split = False
    if exclude_private_eval:
        if legacy_private.exists() or legacy_private.is_symlink():
            needs_split = True
        else:
            runtime_root = resolved_target / WorkflowConfig.RUNTIME_DIR_NAME
            for scan_dir in (resolved_target, runtime_root):
                if not scan_dir.is_dir():
                    continue
                with suppress(OSError):
                    for entry in scan_dir.iterdir():
                        if entry.is_symlink() and _points_to_private_eval(entry):
                            needs_split = True
                            break
                if needs_split:
                    break

    if exclude_private_eval and needs_split:
        # Session contains legacy `runtime/private_eval` or a symlink targeting `private_eval`;
        # expose safe non-private subdirectories individually instead of mounting one covering root.
        with suppress(OSError):
            for child in sorted(resolved_target.iterdir()):
                if (
                    child.is_dir()
                    and child.name != WorkflowConfig.RUNTIME_DIR_NAME
                    and not _points_to_private_eval(child)
                ):
                    dirs.append(child.resolve())
            runtime_root = resolved_target / WorkflowConfig.RUNTIME_DIR_NAME
            if runtime_root.is_dir() and not _points_to_private_eval(runtime_root):
                for rt_child in sorted(runtime_root.iterdir()):
                    if (
                        rt_child.is_dir()
                        and rt_child.name != "private_eval"
                        and not _points_to_private_eval(rt_child)
                    ):
                        dirs.append(rt_child.resolve())
    else:
        dirs.append(resolved_target)

    items = pool.list() if pool is not None else read_pool_items_safe(resolved_target)
    for item in items:
        raw_ws = (item.code_workspace_path or "").strip()
        if not raw_ws or is_foreign_os_path(raw_ws):
            continue
        ws_path = Path(raw_ws)
        if ws_path.is_dir():
            if exclude_private_eval and _points_to_private_eval(ws_path):
                continue
            dirs.append(ws_path.resolve())
    if (
        include_private_eval
        and not exclude_private_eval
        and (priv_dir := resolve_existing_private_eval_directory(resolved_target)) is not None
    ):
        dirs.append(priv_dir)
    return prune_covered_directories(dirs)


def filter_non_report_primary_paths(paths: Sequence[str]) -> list[str]:
    """Filter `paths` down to genuine primary files, excluding derived summary reports."""
    primary: list[str] = []
    for raw in paths:
        cleaned = raw.strip()
        if not cleaned:
            continue
        if Path(cleaned).name.lower() in DERIVED_SUMMARY_REPORT_FILENAMES:
            continue
        primary.append(cleaned)
    return primary


class CacheSubdirs(NamedTuple):
    """Resolved shared cache subdirectories (`repos_dir`, `literature_dir`) for a session."""

    repos_dir: Path
    literature_dir: Path


def resolve_cache_subdirs(session_directory: Path) -> CacheSubdirs:
    """Resolve `CacheSubdirs(repos_dir, literature_dir)` preferring session-scoped `runtime/research`."""
    for base in (
        session_directory / "runtime" / "research",
        session_directory / "cache",
        session_directory.parent / "cache",
    ):
        if base.is_dir():
            return CacheSubdirs(
                repos_dir=(base / "repos").resolve(),
                literature_dir=(base / "literature").resolve(),
            )
    default_base = (session_directory / "runtime" / "research").resolve()
    return CacheSubdirs(
        repos_dir=default_base / "repos",
        literature_dir=default_base / "literature",
    )


def summarize_full_evaluation_durations(
    items: Sequence[ExplorationItem],
    *,
    active_seconds: float = 0.0,
) -> tuple[float | None, int]:
    """Return `(median_seconds, sample_count)` for completed evaluations."""
    _ = active_seconds
    durations = [
        float(it.experiment_duration_seconds)
        for it in items
        if isinstance(it.experiment_duration_seconds, int | float)
        and it.experiment_duration_seconds > 0
    ]
    if not durations:
        return None, 0
    return float(median(durations)), len(durations)


def extract_dead_end_triples(
    items: Sequence[ExplorationItem],
    items_by_id: Mapping[str, ExplorationItem] | None = None,
    *,
    limit: int = 4,
) -> list[str]:
    """Return concise `(node, parent, stop_reason)` lines for recent retired/rejected nodes."""
    lookup = items_by_id or {it.exploration_id: it for it in items if it.exploration_id}
    out: list[str] = []
    for it in reversed(items):
        if it.status not in ("retired", "rejected") or it.exploration_id == BASELINE_ID:
            continue
        reason = (it.branch_stop_reason or it.causal_notes or "").strip().splitlines()
        short_reason = reason[0][:140] if reason else "retired"
        parents = ",".join(f"#{pid}" for pid in it.parent_exploration_ids if pid in lookup) or "#0"
        out.append(f"#{it.exploration_id} ({it.name} <- {parents}): {short_reason}")
        if len(out) >= limit:
            break
    return out


def compute_touched_file_line_deltas(
    repo_root: Path,
    *,
    diff_target: str,
    changed_rel_paths: Sequence[str],
) -> list[tuple[str, int, int, str]]:
    """Return `(rel_path, base_lines, current_lines, state_tag)` for touched files against `diff_target`."""
    results: list[tuple[str, int, int, str]] = []
    for rel in changed_rel_paths:
        clean_rel = rel.strip()
        if not clean_rel:
            continue
        cur_path = repo_root / clean_rel
        cur_lines = cur_path.read_bytes().count(b"\n") if cur_path.is_file() else 0
        base_lines = 0
        existed_in_base = False
        proc = subprocess.run(
            ["git", "show", f"{diff_target}:{clean_rel}"],
            cwd=str(repo_root),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        if proc.returncode == 0:
            existed_in_base = True
            base_lines = proc.stdout.count(b"\n")
        if not existed_in_base and cur_path.is_file():
            tag = "new"
        elif existed_in_base and not cur_path.is_file():
            tag = "deleted"
        else:
            tag = "modified"
        results.append((clean_rel, base_lines, cur_lines, tag))
    return results
