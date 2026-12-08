# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Structured session trajectory forensics and bounded transcript inspection.

`build_trajectory_digest` distills token/cost telemetry, compute occupancy, exploration outcomes,
Checker rejection patterns, `runtime/workflow.log` tool/step friction, Watchdog audits, and
saved member transcript inventories into a compact JSON-serializable summary. Agents bound to
`inspect_session_trajectories` query either that O(1) digest or a filtered, bounded slice of any
saved member or ephemeral subagent transcript without loading multi-megabyte JSONL logs.
"""

import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from forersi.agent_runtimes.saved_transcript import (
    discover_saved_members,
    render_saved_member_transcript,
    workgroup_order,
)
from forersi.agent_runtimes.usage import (
    TokenUsage,
    collect_session_usage,
    read_saved_session_usage,
)
from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.agent_scheduler import infer_model_tier
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KINDS,
    KnowledgeBase,
)
from forersi.workflow_runtimes.task import TASK_DIR_NAME, Task
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.base_workflow import ReferenceSession

__all__ = [
    "build_trajectory_digest",
    "inspect_session_trajectories",
    "summarize_explorer_model_yield",
    "summarize_log_friction",
]

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
TOOL_REJECTED_RE = re.compile(
    r"(?P<agent>[a-z0-9_-]+/[a-z0-9_-]+) tool (?P<tool>[a-z0-9_]+) rejected "
    r"\(step=(?P<step>[^,)]+), attempt=(?P<attempt>[^)]+)\): (?P<error>.+)$"
)
STEP_FRICTION_RE = re.compile(
    r"(?P<agent>[a-z0-9_-]+/[a-z0-9_-]+) step (?P<step>\S+) (?P<status>not_submitted|exceed_limit_try) "
    r"\(attempt (?P<attempt>\d+)/(?P<limit>\d+), expected=(?P<expected>[^,]+), "
    r"submitted=(?P<submitted>[^,]+), .*?tool_errors=(?P<errors>.*)\)$"
)
TURN_RECOVERY_RE = re.compile(
    r"(?P<detail>[a-z0-9_-]+/[a-z0-9_-]+ (?:turn interrupted:|settling lingering native turn in place).*)$"
)
EVOLVED_HOOK_ERROR_RE = re.compile(
    r"Evolved workflow hook (?P<hook>[A-Za-z0-9_]+) failed: (?P<error>.+)$"
)
LOG_TAIL_MAX_BYTES = 262_144


async def inspect_session_trajectories(
    mode: Literal["digest", "transcript"] = "digest",
    session_path: str | None = None,
    workgroup: str | None = None,
    agent: str | None = None,
    tail_chars: int = 12_000,
    grep: str | None = None,
    *,
    caller: "BaseAgent",
) -> dict[str, object]:
    """Inspect structured trajectory forensics (`digest`) or a saved member transcript (`transcript`).

    Use `mode="digest"` first to review session usage, compute occupancy, Checker rejections,
    tool-validation errors, and available `saved_transcripts`; then call `mode="transcript"` with
    `workgroup` and `agent` (or `workgroup="ephemeral"` and filename `agent`) to zoom into turns.
    """
    workflow = caller.base_workflow
    target_dir = resolve_allowed_session_directory(
        session_path,
        current_session=workflow.session_directory,
        reference_sessions=workflow.reference_sessions,
    )
    if mode == "digest":
        refs = workflow.reference_sessions if target_dir == workflow.session_directory.resolve() else ()
        return build_trajectory_digest(target_dir, reference_sessions=refs)
    if mode != "transcript":
        from mcp.server.mcpserver.exceptions import ToolError

        raise ToolError("`mode` must be 'digest' or 'transcript'.")
    if not workgroup or not agent:
        from mcp.server.mcpserver.exceptions import ToolError

        raise ToolError("`mode='transcript'` requires both `workgroup` and `agent`.")

    bounded_chars = max(1_000, min(tail_chars, 40_000))
    raw_text = read_target_transcript(target_dir, workgroup.strip(), agent.strip())
    if not raw_text:
        return {
            "session": str(target_dir),
            "member": f"{workgroup.strip()}/{agent.strip()}",
            "found": False,
            "transcript": "",
        }
    filtered, total_chars, truncated = filter_transcript_text(
        raw_text, grep=grep, tail_chars=bounded_chars
    )
    return {
        "session": str(target_dir),
        "member": f"{workgroup.strip()}/{agent.strip()}",
        "found": True,
        "total_chars": total_chars,
        "truncated": truncated,
        "grep": grep,
        "transcript": filtered,
    }


def build_trajectory_digest(
    session_directory: Path,
    *,
    reference_sessions: Sequence["ReferenceSession"] = (),
) -> dict[str, object]:
    """Build a structured forensic summary of one ForeRSI session without mutating disk state.

    Aggregation pipeline:
        read `ExplorationPool` (if `lineage.sqlite3` exists)
            --> `collect_session_usage` (role/member tokens, USD cost, compute occupancy)
            --> `summarize_explorations` (stage depth, rejections, retired failures, frontier)
            --> `summarize_log_friction` (`runtime/workflow.log` tail: tool errors, retries, stalls)
            --> `summarize_artifacts` (`shared/`, `watchdog/`, `knowledge_base/`, transcript roster)
            --> attach lightweight `reference_sessions` digests
    """
    resolved_dir = session_directory.resolve()
    items = read_existing_explorations(resolved_dir)
    usage = collect_session_usage(resolved_dir, items=items)
    active_secs = usage.active_seconds or 0.0
    occupancy = (
        round(min(1.0, usage.experiment_seconds / active_secs), 3)
        if active_secs >= 1.0
        else None
    )
    unit_count = 1
    if (resolved_dir / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME).is_dir():
        task_store = Task(resolved_dir, auto_start_clock=False)
        if task_store.current_task is not None:
            units = (
                task_store.current_task.task_submission.constraints.resources.experiment_resources.units
            )
            if units:
                unit_count = max(1, len(units))
    unit_utilization = (
        round(min(1.0, usage.experiment_unit_seconds / (active_secs * unit_count)), 3)
        if active_secs >= 1.0
        else None
    )
    usage_block: dict[str, object] = {
        "active_seconds": round(active_secs, 1) if active_secs > 0 else 0.0,
        "experiment_seconds": usage.experiment_seconds,
        "experiment_unit_seconds": usage.experiment_unit_seconds,
        "configured_resource_units": unit_count,
        "compute_occupancy_ratio": occupancy,
        "unit_utilization_ratio": unit_utilization,
        "total_turns": usage.total.turns,
        "total_tokens": usage.total.total_tokens,
        "cost_usd": round(usage.total.cost_usd, 4),
        "cache_hit_rate": (
            round(usage.total.cache_hit_rate, 3)
            if usage.total.cache_hit_rate is not None
            else None
        ),
        "by_role": {
            role: {
                "turns": stats.turns,
                "total_tokens": stats.total_tokens,
                "cost_usd": round(stats.cost_usd, 4),
                "cache_hit_rate": (
                    round(stats.cache_hit_rate, 3) if stats.cache_hit_rate is not None else None
                ),
            }
            for role, stats in usage.by_role.items()
        },
        "members": [
            {
                "member": f"{member.workgroup}/{member.agent}",
                "role": member.role,
                "harness": member.harness,
                "models": list(member.models),
                "turns": member.usage.turns,
                "total_tokens": member.usage.total_tokens,
                "cost_usd": round(member.usage.cost_usd, 4),
            }
            for member in usage.members
        ],
    }

    budget_status: dict[str, object] | None = None
    if (resolved_dir / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME).is_dir():
        budget_status = Task(resolved_dir, auto_start_clock=False).budget_status()

    digest: dict[str, object] = {
        "session_directory": str(resolved_dir),
        "usage": usage_block,
        "budget_status": budget_status,
        "explorations": summarize_explorations(
            items,
            session_directory=resolved_dir,
            by_node=usage.by_node,
        ),
        "tool_and_turn_friction": summarize_log_friction(WorkflowRunner.host_log_path(resolved_dir)),
        "artifacts_and_transcripts": summarize_artifacts(resolved_dir),
    }
    if reference_sessions:
        digest["reference_sessions"] = [
            summarize_reference_session(ref.name, ref.directory) for ref in reference_sessions
        ]
    return digest


def resolve_allowed_session_directory(
    session_path: str | None,
    *,
    current_session: Path,
    reference_sessions: Sequence["ReferenceSession"],
) -> Path:
    """Resolve `session_path` while restricting access to `current_session` and `reference_sessions`."""
    current = current_session.resolve()
    if session_path is None or not session_path.strip():
        return current
    candidate = Path(session_path).expanduser().resolve()
    allowed = {current, *(ref.directory.resolve() for ref in reference_sessions)}
    if candidate not in allowed:
        from mcp.server.mcpserver.exceptions import ToolError

        raise ToolError(
            f"Session path {session_path!r} is outside the current session and attached `--reference` sessions."
        )
    return candidate


def read_existing_explorations(session_directory: Path) -> list[ExplorationItem]:
    """Read `ExplorationPool` items read-only when `lineage.sqlite3` already exists on disk."""
    db_path = session_directory / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    if not db_path.is_file():
        return []
    return ExplorationPool(session_directory, read_only=True).list()


def summarize_explorations(
    items: Sequence[ExplorationItem],
    *,
    session_directory: Path | None = None,
    by_node: Mapping[str, TokenUsage] | None = None,
) -> dict[str, object]:
    """Distill status counts, per-node cost/retry forensics, rejections, failures, and mature leaves."""
    counts = Counter(item.status for item in items)
    multi_stage_count = sum(1 for item in items if item.prior_stage_durations)
    pool_dir = (session_directory / EXPLORATIONS_DIR_NAME) if session_directory is not None else None
    node_usage = by_node or {}

    attempts_by_id: dict[str, int] = {}
    metric_progress: list[dict[str, object]] = []
    if (
        session_directory is not None
        and pool_dir is not None
        and (pool_dir / EXPLORATION_DB_FILENAME).is_file()
    ):
        pool = ExplorationPool(session_directory, read_only=True)
        metric_progress = pool.comparison_catalog()
        for item in items:
            eid = item.exploration_id
            if eid and (count := pool.archived_attempt_count(eid, name=item.name)) > 0:
                attempts_by_id[eid] = count

    def node_telemetry_fields(item: ExplorationItem) -> dict[str, object]:
        eid = item.exploration_id or ""
        usage_item = node_usage.get(eid)
        fields: dict[str, object] = {
            "stages_completed": len(item.prior_stage_durations),
            "failed_attempts": attempts_by_id.get(eid, 0),
        }
        if usage_item is not None and (usage_item.turns > 0 or usage_item.cost_usd > 0):
            fields["turns"] = usage_item.turns
            fields["cost_usd"] = round(usage_item.cost_usd, 4)
        return fields

    rejected = [
        {
            "id": item.exploration_id,
            "name": item.name,
            "reason": truncate_line(item.branch_stop_reason or item.analysis_summary or item.description),
        }
        for item in items
        if item.status == "rejected"
    ][-8:]
    active = [
        {
            "id": item.exploration_id,
            "parents": list(item.parent_exploration_ids),
            "name": item.name,
            "status": item.status,
            **node_telemetry_fields(item),
        }
        for item in items
        if item.status in ACTIVE_EXPLORATION_STATUSES
    ]
    retired_or_failed = [
        {
            "id": item.exploration_id,
            "name": item.name,
            "status": item.status,
            "cleanup_pending": item.cleanup_pending,
            "duration_seconds": item.node_duration_seconds() or item.total_experiment_seconds(),
            "experiment_seconds": item.total_experiment_seconds(),
            **node_telemetry_fields(item),
            "experiment_summary": item.experiment_summary,
            "conclusion": truncate_line(item.analysis_summary or item.branch_stop_reason or ""),
        }
        for item in items
        if item.status == "retired" or item.cleanup_pending
    ][-8:]
    mature = [
        {
            "id": item.exploration_id,
            "parents": list(item.parent_exploration_ids),
            "name": item.name,
            "adopted_conditions": list(item.adopted_conditions),
            **node_telemetry_fields(item),
            "conclusion": truncate_line(item.analysis_summary or item.experiment_summary or ""),
        }
        for item in items
        if item.status == "mature"
    ]
    ranked_sinks = sorted(
        (
            item
            for item in items
            if item.exploration_id is not None
            and (
                attempts_by_id.get(item.exploration_id, 0) >= 2
                or (
                    (u := node_usage.get(item.exploration_id)) is not None
                    and (u.turns >= 40 or u.cost_usd >= 2.0)
                )
            )
        ),
        key=lambda it: (
            attempts_by_id.get(it.exploration_id or "", 0),
            (node_usage[it.exploration_id].cost_usd if (it.exploration_id in node_usage) else 0.0),
            (node_usage[it.exploration_id].turns if (it.exploration_id in node_usage) else 0),
        ),
        reverse=True,
    )[:6]
    high_cost_or_retry = [
        {
            "id": item.exploration_id,
            "name": item.name,
            "status": item.status,
            "experiment_seconds": item.total_experiment_seconds(),
            **node_telemetry_fields(item),
        }
        for item in ranked_sinks
    ]
    leader_ids = {
        norm
        for row in metric_progress
        if isinstance(row.get("best_source"), str)
        and (norm := str(row["best_source"]).strip().lstrip("#"))
        and norm != "0"
    }
    model_yield = summarize_explorer_model_yield(
        items,
        leader_ids=leader_ids,
        by_node=node_usage,
    )
    return {
        "total_items": len(items),
        "status_counts": dict(counts),
        "multi_stage_screened_items": multi_stage_count,
        "total_failed_attempts": sum(attempts_by_id.values()),
        "metric_progress": metric_progress,
        "explorer_model_yield": model_yield,
        "active_items": active,
        "high_cost_or_retry_items": high_cost_or_retry,
        "recent_rejected_directions": rejected,
        "recent_retired_or_failed_items": retired_or_failed,
        "mature_items": mature,
    }


def summarize_explorer_model_yield(
    items: Sequence[ExplorationItem],
    *,
    leader_ids: set[str] | frozenset[str] = frozenset(),
    by_node: Mapping[str, TokenUsage] | None = None,
) -> dict[str, dict[str, object]]:
    """Summarize non-baseline exploration outcomes and cost per `explorer_model`."""
    node_usage = by_node or {}
    buckets: dict[str, dict[str, object]] = {}
    for item in items:
        eid = item.exploration_id
        if not eid or eid == "0":
            continue
        model_key = item.explorer_model or "default"
        bucket = buckets.get(model_key)
        if bucket is None:
            bucket = {
                "tier": infer_model_tier(None, item.explorer_model),
                "settled": 0,
                "mature": 0,
                "metric_leaders": 0,
                "retired": 0,
                "active": 0,
                "cost_usd": 0.0,
            }
            buckets[model_key] = bucket
        if item.status == "mature":
            bucket["settled"] = int(bucket["settled"]) + 1  # type: ignore[call-overload]
            bucket["mature"] = int(bucket["mature"]) + 1  # type: ignore[call-overload]
        elif item.status == "retired":
            bucket["settled"] = int(bucket["settled"]) + 1  # type: ignore[call-overload]
            bucket["retired"] = int(bucket["retired"]) + 1  # type: ignore[call-overload]
        elif item.status in ACTIVE_EXPLORATION_STATUSES:
            bucket["active"] = int(bucket["active"]) + 1  # type: ignore[call-overload]
        if eid in leader_ids:
            bucket["metric_leaders"] = int(bucket["metric_leaders"]) + 1  # type: ignore[call-overload]
        if (usage_item := node_usage.get(eid)) is not None and usage_item.cost_usd > 0:
            bucket["cost_usd"] = round(float(bucket["cost_usd"]) + usage_item.cost_usd, 4)  # type: ignore[arg-type]
    return buckets


def summarize_log_friction(log_path: Path) -> dict[str, object]:
    """Scan the tail of `runtime/workflow.log` for tool rejections, step retries, hook errors, and stalls."""
    if not log_path.is_file():
        return {
            "tool_rejection_counts": {},
            "recent_tool_rejections": [],
            "step_retry_events": [],
            "evolved_hook_errors": [],
            "turn_recoveries": [],
        }
    try:
        with log_path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - LOG_TAIL_MAX_BYTES))
            tail_text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return {
            "tool_rejection_counts": {},
            "recent_tool_rejections": [],
            "step_retry_events": [],
            "evolved_hook_errors": [],
            "turn_recoveries": [],
        }

    rejection_counts: Counter[str] = Counter()
    recent_rejections: list[dict[str, str]] = []
    step_retries: list[dict[str, str]] = []
    hook_errors: list[dict[str, str]] = []
    recoveries: list[str] = []
    for raw_line in tail_text.splitlines():
        if match := TOOL_REJECTED_RE.search(raw_line):
            key = f"{match['tool']}@{match['step']}"
            rejection_counts[key] += 1
            recent_rejections.append(
                {
                    "agent": match["agent"],
                    "tool": match["tool"],
                    "step": match["step"],
                    "attempt": match["attempt"],
                    "error": truncate_line(match["error"], limit=240),
                }
            )
        elif match := STEP_FRICTION_RE.search(raw_line):
            step_retries.append(
                {
                    "agent": match["agent"],
                    "step": match["step"],
                    "status": match["status"],
                    "attempt": f"{match['attempt']}/{match['limit']}",
                    "errors": truncate_line(match["errors"], limit=240),
                }
            )
        elif match := EVOLVED_HOOK_ERROR_RE.search(raw_line):
            hook_errors.append(
                {
                    "hook": match["hook"],
                    "error": truncate_line(match["error"], limit=240),
                }
            )
        elif match := TURN_RECOVERY_RE.search(raw_line):
            recoveries.append(truncate_line(match["detail"], limit=220))
    return {
        "tool_rejection_counts": dict(rejection_counts.most_common(12)),
        "recent_tool_rejections": recent_rejections[-10:],
        "step_retry_events": step_retries[-10:],
        "evolved_hook_errors": hook_errors[-8:],
        "turn_recoveries": recoveries[-8:],
    }


def summarize_artifacts(session_directory: Path) -> dict[str, object]:
    """List shared docs, published Watchdog reports, session knowledge entries, and saved transcripts."""
    shared_dir = session_directory / "shared"
    shared_docs = (
        sorted(p.name for p in shared_dir.iterdir() if p.is_file())
        if shared_dir.is_dir()
        else []
    )
    watchdog_reports = [str(path) for path in WatchdogReports(session_directory).list()[-5:]]
    kb = KnowledgeBase(session_directory)
    session_kb = [
        f"{kind}/{entry.relative_path}: {entry.summary}"
        for kind in KNOWLEDGE_KINDS
        for entry in kb.list_session(kind)
    ]
    saved_members = sorted(
        discover_saved_members(session_directory),
        key=lambda pair: (int(workgroup_order(pair[0])), pair[0], pair[1]),
    )
    ephemeral_dir = WorkflowRunner.runtime_directory(session_directory) / "ephemeral_subagents"
    ephemeral_logs = (
        sorted(p.name for p in ephemeral_dir.glob("*.md") if p.is_file())[-15:]
        if ephemeral_dir.is_dir()
        else []
    )
    return {
        "shared_docs": shared_docs,
        "recent_watchdog_reports": watchdog_reports,
        "session_knowledge_entries": session_kb,
        "saved_transcripts": [f"{wg}/{ag}" for wg, ag in saved_members],
        "recent_ephemeral_subagents": ephemeral_logs,
    }


def summarize_reference_session(name: str, directory: Path) -> dict[str, object]:
    """Build an O(1) forensic summary of an attached `--reference` session."""
    resolved = directory.resolve()
    items = read_existing_explorations(resolved)
    usage = read_saved_session_usage(resolved) or collect_session_usage(resolved, items=items)
    active_secs = usage.active_seconds or 0.0
    occupancy = (
        round(min(1.0, usage.experiment_seconds / active_secs), 3)
        if active_secs >= 1.0
        else None
    )
    shared_dir = resolved / "shared"
    shared_docs = (
        sorted(p.name for p in shared_dir.iterdir() if p.is_file())
        if shared_dir.is_dir()
        else []
    )
    watchdog_reports = [str(path) for path in WatchdogReports(resolved).list()[-3:]]
    saved = sorted(f"{wg}/{ag}" for wg, ag in discover_saved_members(resolved))
    return {
        "name": name,
        "session_directory": str(resolved),
        "usage": {
            "active_seconds": round(active_secs, 1) if active_secs > 0 else 0.0,
            "experiment_seconds": usage.experiment_seconds,
            "compute_occupancy_ratio": occupancy,
            "total_turns": usage.total.turns,
            "cost_usd": round(usage.total.cost_usd, 4),
        },
        "explorations": summarize_explorations(
            items,
            session_directory=resolved,
            by_node=usage.by_node,
        ),
        "tool_and_turn_friction": summarize_log_friction(WorkflowRunner.host_log_path(resolved)),
        "shared_docs": shared_docs,
        "recent_watchdog_reports": watchdog_reports,
        "saved_transcripts": saved,
    }


def read_target_transcript(session_directory: Path, workgroup: str, agent: str) -> str:
    """Read and strip ANSI codes from a member or ephemeral subagent transcript."""
    if workgroup == "ephemeral":
        ephemeral_dir = (
            session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "ephemeral_subagents"
        ).resolve()
        filename = agent if agent.endswith(".md") else f"{agent}.md"
        candidate = (ephemeral_dir / filename).resolve()
        if candidate.parent != ephemeral_dir or not candidate.is_file():
            return ""
        return candidate.read_text(encoding="utf-8", errors="replace").strip()
    rendered = render_saved_member_transcript(session_directory, workgroup, agent)
    return ANSI_ESCAPE_RE.sub("", rendered).strip()


def filter_transcript_text(
    text: str,
    *,
    grep: str | None,
    tail_chars: int,
) -> tuple[str, int, bool]:
    """Apply optional `grep` context filtering and tail-slice `text` to `tail_chars`."""
    total_chars = len(text)
    selected = text
    if grep and grep.strip():
        needle = grep.strip()
        lines = text.splitlines()
        try:
            pattern = re.compile(needle, re.IGNORECASE)
        except re.error:
            pattern = re.compile(re.escape(needle), re.IGNORECASE)
        matched_indices: set[int] = set()
        for idx, line in enumerate(lines):
            if pattern.search(line):
                matched_indices.update(range(max(0, idx - 2), min(len(lines), idx + 3)))
        selected = "\n".join(lines[idx] for idx in sorted(matched_indices))
    if len(selected) <= tail_chars:
        return selected, total_chars, False
    return selected[-tail_chars:], total_chars, True


def truncate_line(text: str, *, limit: int = 200) -> str:
    """Collapse whitespace on `text` and cap its length to `limit` characters."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[: limit - 1]}…"
