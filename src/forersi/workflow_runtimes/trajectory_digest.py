# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Structured session trajectory forensics and bounded transcript inspection.

`build_trajectory_digest` distills token/cost telemetry, compute occupancy, exploration outcomes,
Checker rejection patterns, `runtime/workflow.log` tool/step friction, Watchdog audits, and
saved member transcript inventories into a compact JSON-serializable summary. Agents bound to
`inspect_session_trajectories` query either that O(1) digest or a filtered, bounded slice of any
saved member or ephemeral subagent transcript without loading multi-megabyte JSONL logs.
"""

import json
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from forersi.agent_runtimes.saved_transcript import (
    discover_saved_members,
    format_jsonl_messages,
    render_saved_member_transcript,
    workgroup_order,
)
from forersi.agent_runtimes.usage import (
    TokenUsage,
    collect_session_usage,
    read_saved_session_usage,
)
from forersi.config import WorkflowConfig
from forersi.reporting import (
    BASELINE_ID,
    comparison_baseline,
    comparison_key,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
    relative_improvement_percent,
)
from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult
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
    "detect_pool_measurement_anomalies",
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
    offset_chars: int | None = None,
    grep: str | None = None,
    *,
    caller: "BaseAgent",
) -> dict[str, object]:
    """Inspect structured trajectory forensics (`digest`) or a saved member transcript (`transcript`).

    Use `mode="digest"` first to review metric progress (`#0` and strongest node), unexcavated near-winners
    and unbanked condition winners, ruler/survivorship forensics, workflow cohorts, compute utilization, tool errors, and available
    `saved_transcripts`; then call `mode="transcript"` with `workgroup` and `agent` (or
    `workgroup="ephemeral"` and filename `agent`), passing `offset_chars=0` to inspect Turn-1
    framing/research from the start or omitting `offset_chars` to read the latest `tail_chars`.
    """
    workflow = caller.base_workflow
    target_dir = resolve_allowed_session_directory(
        session_path,
        current_session=workflow.session_directory,
        reference_sessions=workflow.reference_sessions,
        authorized_sessions=workflow.inspected_session_directories(),
        allowed_roots=workflow.allowed_inspection_roots(),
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
    bounded_offset = max(0, int(offset_chars)) if offset_chars is not None else None
    raw_text = read_target_transcript(target_dir, workgroup.strip(), agent.strip())
    if not raw_text:
        return {
            "session": str(target_dir),
            "member": f"{workgroup.strip()}/{agent.strip()}",
            "found": False,
            "transcript": "",
        }
    filtered, total_chars, truncated, next_offset = filter_transcript_text(
        raw_text,
        grep=grep,
        max_chars=bounded_chars,
        offset_chars=bounded_offset,
    )
    return {
        "session": str(target_dir),
        "member": f"{workgroup.strip()}/{agent.strip()}",
        "found": True,
        "total_chars": total_chars,
        "offset_chars": bounded_offset,
        "next_offset_chars": next_offset,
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
    budget_status: dict[str, object] | None = None
    configured_units = 0
    if (resolved_dir / WorkflowConfig.RUNTIME_DIR_NAME / TASK_DIR_NAME).is_dir():
        saved_task = Task(resolved_dir, auto_start_clock=False)
        budget_status = saved_task.budget_status()
        if (cur_rev := saved_task.current_task) is not None:
            configured_units = len(
                cur_rev.task_submission.constraints.resources.experiment_resources.units
            )
    unit_utilization = (
        round(
            min(1.0, usage.experiment_unit_seconds / (active_secs * configured_units)),
            3,
        )
        if active_secs >= 1.0 and configured_units >= 1
        else occupancy
    )
    usage_block: dict[str, object] = {
        "active_seconds": round(active_secs, 1) if active_secs > 0 else 0.0,
        "experiment_seconds": usage.experiment_seconds,
        "experiment_unit_seconds": usage.experiment_unit_seconds,
        "configured_resource_units": configured_units,
        "compute_occupancy_ratio": occupancy,
        "time_weighted_unit_utilization": unit_utilization,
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

    session_state, live_agents = summarize_live_runtime_state(resolved_dir)
    digest: dict[str, object] = {
        "session_directory": str(resolved_dir),
        "session_state": session_state,
        "live_agents": live_agents,
        "usage": usage_block,
        "budget_status": budget_status,
        "explorations": summarize_explorations(
            items,
            session_directory=resolved_dir,
            by_node=usage.by_node,
            active_seconds=active_secs,
        ),
        "tool_and_turn_friction": summarize_log_friction(WorkflowRunner.host_log_path(resolved_dir)),
        "artifacts_and_transcripts": summarize_artifacts(resolved_dir, live_agents=live_agents),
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
    authorized_sessions: Sequence[Path] = (),
    allowed_roots: Sequence[Path] = (),
) -> Path:
    """Resolve `session_path` within `current_session`, `--reference`, or workflow-authorized roots."""
    current = current_session.resolve()
    if session_path is None or not session_path.strip():
        return current
    raw = session_path.strip()
    allowed = {
        current,
        *(ref.directory.resolve() for ref in reference_sessions),
        *(p.expanduser().resolve() for p in authorized_sessions),
    }
    roots = tuple(r.expanduser().resolve() for r in allowed_roots)

    raw_path = Path(raw).expanduser()
    if not raw_path.is_absolute() and len(raw_path.parts) == 1:
        for ref in reference_sessions:
            if ref.name == raw:
                return ref.directory.resolve()
        for root in roots:
            by_name = (root / raw).resolve()
            if is_session_directory(by_name):
                return by_name

    candidate = raw_path.resolve()
    if candidate in allowed:
        return candidate
    if any(candidate.is_relative_to(root) and candidate != root for root in roots) and is_session_directory(candidate):
        return candidate

    from mcp.server.mcpserver.exceptions import ToolError

    raise ToolError(
        f"Session path {session_path!r} is outside the current session and authorized inspection targets."
    )


def is_session_directory(directory: Path) -> bool:
    """Return `True` when `directory` holds ForeRSI session runtime or exploration records."""
    if not directory.is_dir():
        return False
    runtime_dir = directory / WorkflowConfig.RUNTIME_DIR_NAME
    return (
        (runtime_dir / WorkflowConfig.SESSION_RECORD_NAME).is_file()
        or (directory / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
        or runtime_dir.is_dir()
    )


def summarize_live_runtime_state(
    session_directory: Path,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Read live workflow status, active overlay status, and in-flight member states."""
    runtime_dir = WorkflowRunner.runtime_directory(session_directory)
    session_info: dict[str, object] = {}
    record: dict[str, object] | None = None
    try:
        record = WorkflowRunner.read_workflow_session(session_directory)
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        raw_rec_file = runtime_dir / WorkflowConfig.SESSION_RECORD_NAME
        if raw_rec_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                parsed_raw = json.loads(raw_rec_file.read_text(encoding="utf-8"))
                if isinstance(parsed_raw, dict):
                    record = parsed_raw
    if record is not None:
        session_info["state"] = record.get("state")
        session_info["workflow_name"] = record.get("workflow_name")
        session_info["workflow_spec"] = record.get("workflow_spec")
        if record.get("stop_reason"):
            session_info["stop_reason"] = record.get("stop_reason")
    active_wf_file = runtime_dir / "active_workflow.json"
    if active_wf_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed_wf = json.loads(active_wf_file.read_text(encoding="utf-8"))
            if isinstance(parsed_wf, dict):
                session_info["active_workflow"] = parsed_wf

    ckpt_file = runtime_dir / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME / "checkpoint.json"
    if ckpt_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            raw_ckpt = json.loads(ckpt_file.read_text(encoding="utf-8"))
            if isinstance(raw_ckpt, dict):
                if isinstance(slots := raw_ckpt.get("explorer_pool_slots"), list) and slots:
                    session_info["explorer_slots"] = slots
                if isinstance(leases := raw_ckpt.get("interrupted_runs"), dict) and leases:
                    session_info["active_experiment_leases"] = leases
                if isinstance(dirs := raw_ckpt.get("requested_directions"), list) and dirs:
                    session_info["queued_directions"] = len(dirs)

    live_agents: list[dict[str, object]] = []
    states_file = runtime_dir / "agent_states.json"
    if states_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            payload = json.loads(states_file.read_text(encoding="utf-8"))
            members = payload.get("members") if isinstance(payload, dict) else None
            if isinstance(members, list):
                for row in members:
                    if not isinstance(row, dict):
                        continue
                    wg = str(row.get("workgroup") or "").strip()
                    ag = str(row.get("agent") or "").strip()
                    if not wg or not ag:
                        continue
                    live_agents.append(
                        {
                            "member": f"{wg}/{ag}",
                            "role": row.get("role"),
                            "state": row.get("state"),
                            "step": row.get("step"),
                            "item_ids": row.get("item_ids") or [],
                            "model": row.get("model"),
                            "effort": row.get("effort"),
                            "active_subagents": row.get("active_subagents", 0),
                            "transcript_path": row.get("transcript_path"),
                        }
                    )
    return session_info, live_agents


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
    active_seconds: float | None = None,
) -> dict[str, object]:
    """Distill metric progress (`#0` and strongest node), near-winners, ruler/survivorship checks, cohorts, and active/retired items."""
    counts = Counter(item.status for item in items)
    non_base_count = sum(
        1
        for item in items
        if item.exploration_id != BASELINE_ID and item.status != "rejected"
    )
    multi_stage_count = sum(
        1
        for item in items
        if item.exploration_id != BASELINE_ID and item.prior_stage_durations
    )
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
        if item.workflow_source:
            fields["workflow_source"] = item.workflow_source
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

    active: list[dict[str, object]] = []
    for item in items:
        if item.status not in ACTIVE_EXPLORATION_STATUSES:
            continue
        eid = item.exploration_id or ""
        elapsed_node = item.node_duration_seconds(active_seconds)
        member = (
            f"{item.workgroup_name}/{item.explorer_name}"
            if item.workgroup_name and item.explorer_name
            else item.explorer_name
        )
        entry: dict[str, object] = {
            "id": eid,
            "parents": list(item.parent_exploration_ids),
            "name": item.name,
            "status": item.status,
            "code_workspace_path": item.code_workspace_path,
            "explorer_member": member,
            "explorer_model": item.explorer_model,
            "elapsed_seconds": elapsed_node,
            **node_telemetry_fields(item),
        }
        if item.experiment_spec:
            entry["experiment_spec_preview"] = truncate_line(item.experiment_spec, limit=180)
        active.append(entry)

    retired_or_failed = [
        {
            "id": item.exploration_id,
            "name": item.name,
            "status": item.status,
            "cleanup_pending": item.cleanup_pending,
            "code_workspace_path": item.code_workspace_path,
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
            "code_workspace_path": item.code_workspace_path,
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
            and item.exploration_id != BASELINE_ID
            and (
                attempts_by_id.get(item.exploration_id, 0) > 0
                or (
                    (u := node_usage.get(item.exploration_id)) is not None
                    and (u.turns > 0 or u.cost_usd > 0)
                )
            )
        ),
        key=lambda it: (
            attempts_by_id.get(it.exploration_id or "", 0),
            (
                node_usage[it.exploration_id].cost_usd
                if (it.exploration_id is not None and it.exploration_id in node_usage)
                else 0.0
            ),
            (
                node_usage[it.exploration_id].turns
                if (it.exploration_id is not None and it.exploration_id in node_usage)
                else 0
            ),
        ),
        reverse=True,
    )[:6]
    high_cost_or_retry = [
        {
            "id": item.exploration_id,
            "name": item.name,
            "status": item.status,
            "elapsed_seconds": item.node_duration_seconds(active_seconds),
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
    near_winners = find_retired_submetric_wins(items)
    unbanked_winners = find_unbanked_condition_winners(items)
    ruler_forensics = summarize_ruler_and_protocol(
        items,
        metric_progress=metric_progress,
        retry_counts=attempts_by_id,
    )
    cohorts = summarize_workflow_cohorts(
        items,
        node_usage=node_usage,
        metric_progress=metric_progress,
    )

    return {
        "total_items": len(items),
        "status_counts": dict(counts),
        "multi_stage_screened_items": multi_stage_count,
        "multi_stage_screen_rate": (
            round(multi_stage_count / non_base_count, 3) if non_base_count > 0 else 0.0
        ),
        "total_failed_attempts": sum(attempts_by_id.values()),
        "metric_progress": metric_progress,
        "explorer_model_yield": model_yield,
        "unbanked_condition_winners": unbanked_winners,
        "retired_submetric_wins": near_winners,
        "ruler_and_protocol_forensics": ruler_forensics,
        "workflow_cohorts": cohorts,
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
    counts_by_model: dict[str, list[int]] = {}
    cost_by_model: dict[str, float] = {}
    for item in items:
        eid = item.exploration_id
        if not eid or eid == "0":
            continue
        model_key = item.explorer_model or "default"
        counters = counts_by_model.setdefault(model_key, [0, 0, 0, 0, 0])
        if item.status == "mature":
            counters[0] += 1
            counters[1] += 1
        elif item.status == "retired":
            counters[0] += 1
            counters[3] += 1
        elif item.status in ACTIVE_EXPLORATION_STATUSES:
            counters[4] += 1
        if eid in leader_ids:
            counters[2] += 1
        if (usage_item := node_usage.get(eid)) is not None and usage_item.cost_usd > 0:
            cost_by_model[model_key] = round(
                cost_by_model.get(model_key, 0.0) + usage_item.cost_usd, 4
            )
    return {
        model_key: {
            "settled": counters[0],
            "mature": counters[1],
            "metric_leaders": counters[2],
            "retired": counters[3],
            "active": counters[4],
            "cost_usd": cost_by_model.get(model_key, 0.0),
        }
        for model_key, counters in counts_by_model.items()
    }


def find_retired_submetric_wins(items: Sequence[ExplorationItem]) -> list[dict[str, object]]:
    """Identify `retired` nodes whose `valid` or `reference` sub-metrics strictly outperform `#0`."""
    if not items:
        return []
    baseline_index, grouped = group_measurements(list(items))
    status_by_id = {
        it.exploration_id: it.status for it in items if it.exploration_id is not None
    }
    mature_best_oriented: dict[tuple[str, str, str, str], float] = {}
    resolved_by_key = {}
    for key, observations in grouped.items():
        resolved = comparison_baseline(observations, baseline_index)
        if resolved is not None:
            resolved_by_key[key] = resolved
        direction = key[3]
        for obs in observations:
            if (
                status_by_id.get(obs.exploration_id) == "mature"
                and obs.measurement.status == "valid"
                and obs.measurement.value is not None
            ):
                oriented = (
                    obs.measurement.value
                    if direction == "higher"
                    else -obs.measurement.value
                )
                prev = mature_best_oriented.get(key)
                if prev is None or oriented > prev:
                    mature_best_oriented[key] = oriented

    excavation_candidates: list[dict[str, object]] = []
    for item in items:
        if item.status != "retired" or not item.exploration_id or item.exploration_id == BASELINE_ID:
            continue
        all_rows = list(item.measurements)
        for prior_stage in item.prior_stage_evaluations:
            all_rows.extend(prior_stage.measurements)
        seen_metric_keys: set[tuple[str, str]] = set()
        winning_metrics: list[dict[str, object]] = []
        for meas in reversed(all_rows):
            if meas.status not in ("valid", "reference") or meas.value is None:
                continue
            dedup_key = (meas.condition, meas.metric)
            if dedup_key in seen_metric_keys:
                continue
            seen_metric_keys.add(dedup_key)
            key = (meas.condition, meas.metric, meas.unit, meas.direction)
            resolved = resolved_by_key.get(key)
            gain_pct = improvement_percent(meas, resolved) if resolved is not None else None
            if gain_pct is None or gain_pct <= 0.0:
                continue
            oriented = meas.value if meas.direction == "higher" else -meas.value
            mature_best = mature_best_oriented.get(key)
            beats_mature = meas.status == "valid" and (mature_best is None or oriented > mature_best)
            winning_metrics.append(
                {
                    "condition": meas.condition,
                    "metric": meas.metric,
                    "value": meas.value,
                    "unit": meas.unit,
                    "status": meas.status,
                    "vs_baseline": format_improvement_percent(gain_pct),
                    "beats_mature_frontier": beats_mature,
                }
            )
        if winning_metrics:
            excavation_candidates.append(
                {
                    "id": item.exploration_id,
                    "name": item.name,
                    "parents": list(item.parent_exploration_ids),
                    "code_workspace_path": item.code_workspace_path,
                    "beats_any_mature_frontier": any(
                        bool(m["beats_mature_frontier"]) for m in winning_metrics
                    ),
                    "winning_metrics": winning_metrics,
                    "retired_reason": truncate_line(
                        item.analysis_summary or item.branch_stop_reason or item.experiment_summary or ""
                    ),
                }
            )
    excavation_candidates.sort(
        key=lambda row: (
            bool(row["beats_any_mature_frontier"]),
            len(row["winning_metrics"]) if isinstance(row["winning_metrics"], list) else 0,
        ),
        reverse=True,
    )
    return excavation_candidates[:8]


def find_unbanked_condition_winners(items: Sequence[ExplorationItem]) -> list[dict[str, object]]:
    """Identify non-`mature` nodes that dominate `#0` and `mature` peers across an entire condition."""
    if not items:
        return []
    baseline = next((it for it in items if it.exploration_id == BASELINE_ID), None)
    if baseline is None:
        return []
    base_by_cond: dict[str, dict[tuple[str, str, str, str], ExperimentMetricResult]] = {}
    for row in baseline.measurements:
        if row.status == "valid" and row.value is not None:
            base_by_cond.setdefault(row.condition, {})[comparison_key(row)] = row
    if not base_by_cond:
        return []

    mature_best: dict[tuple[str, str, str, str], float] = {}
    for item in items:
        if item.status != "mature":
            continue
        for row in item.measurements:
            if row.status == "valid" and row.value is not None:
                key = comparison_key(row)
                oriented = row.value if row.direction == "higher" else -row.value
                prev = mature_best.get(key)
                if prev is None or oriented > prev:
                    mature_best[key] = oriented

    winners: list[dict[str, object]] = []
    for item in items:
        eid = item.exploration_id
        if not eid or eid == BASELINE_ID or item.status in ("mature", "rejected"):
            continue
        stages: list[tuple[str, Sequence[ExperimentMetricResult]]] = [
            ("latest", item.measurements),
            *(
                (f"stage-{stage_rec.stage}", stage_rec.measurements)
                for stage_rec in item.prior_stage_evaluations
            ),
        ]
        winning_conditions: list[dict[str, object]] = []
        seen_conds: set[str] = set()
        for stage_label, rows in stages:
            cand_valid = {
                comparison_key(r): r for r in rows if r.status == "valid" and r.value is not None
            }
            for cond, req_keys in base_by_cond.items():
                if cond in seen_conds or not req_keys or not (req_keys.keys() <= cand_valid.keys()):
                    continue
                gains: list[float] = []
                beats_frontier = False
                for key, base_row in req_keys.items():
                    cand_row = cand_valid[key]
                    assert base_row.value is not None and cand_row.value is not None
                    gain = relative_improvement_percent(cand_row, base_row.value)
                    if gain is None or gain < -0.5:
                        gains = []
                        break
                    gains.append(gain)
                    oriented = cand_row.value if cand_row.direction == "higher" else -cand_row.value
                    m_best = mature_best.get(key)
                    if gain >= 1.0 and (m_best is None or oriented > m_best):
                        beats_frontier = True
                if gains and beats_frontier:
                    seen_conds.add(cond)
                    winning_conditions.append(
                        {
                            "condition": cond,
                            "stage": stage_label,
                            "max_gain_vs_baseline": format_improvement_percent(max(gains)),
                            "mean_gain_vs_baseline": format_improvement_percent(
                                sum(gains) / len(gains)
                            ),
                        }
                    )
        if winning_conditions:
            winners.append(
                {
                    "id": eid,
                    "name": item.name,
                    "status": item.status,
                    "winning_conditions": winning_conditions,
                }
            )
    return winners


def detect_pool_measurement_anomalies(
    items: Sequence[ExplorationItem],
    *,
    retry_counts: Mapping[str, int] | None = None,
) -> list[tuple[str, str]]:
    """Detect ruler truncation cliffs, metric collisions, split signals, and multi-round churn."""
    baseline = next((it for it in items if it.exploration_id == BASELINE_ID), None)
    base_metrics: dict[tuple[str, str, str, str], ExperimentMetricResult] = {}
    if baseline is not None:
        for row in baseline.measurements:
            if row.status in ("valid", "reference") and row.value is not None:
                base_metrics[comparison_key(row)] = row

    retries = retry_counts or {}
    anomalies: list[tuple[str, str]] = []
    by_metric: dict[tuple[str, str, str, str], list[tuple[str, float, float | None]]] = {}

    for item in items:
        cid = item.exploration_id
        if cid is None or cid == BASELINE_ID:
            continue
        by_cond_gains: dict[str, tuple[list[str], list[str]]] = {}
        for row in item.measurements:
            if row.status not in ("valid", "reference") or row.value is None:
                continue
            key = comparison_key(row)
            base_row = base_metrics.get(key)
            gain = (
                relative_improvement_percent(row, base_row.value)
                if (base_row is not None and base_row.value is not None)
                else None
            )
            by_metric.setdefault(key, []).append((cid, float(row.value), gain))
            if gain is not None:
                improved, regressed = by_cond_gains.setdefault(row.condition, ([], []))
                if gain >= 3.0:
                    improved.append(f"{row.metric} ({gain:+.1f}%)")
                elif gain <= -15.0:
                    regressed.append(f"{row.metric} ({gain:+.1f}%)")

        for condition, (improved, regressed) in by_cond_gains.items():
            if improved and regressed:
                anom_key = f"split:{cid}:{condition}"
                anom_msg = (
                    f"Split-signal divergence on #{cid} ({condition}): improved "
                    f"{', '.join(improved[:2])} vs #0 while {', '.join(regressed[:2])} "
                    "dropped sharply; inspect raw per-sample artifacts for timeout or early-cutoff "
                    "sample truncation (survivorship bias) or peel off the winning sub-mechanism."
                )
                anomalies.append((anom_key, anom_msg))

        rounds = len(item.prior_stage_durations) + retries.get(cid, 0)
        if rounds >= 3 and item.status != "mature":
            has_valid = any(m.status == "valid" for m in item.measurements)
            if not has_valid:
                anom_key = f"churn:{cid}:{rounds}"
                anom_msg = (
                    f"Multi-round churn on #{cid} ({item.name}, {rounds} stages/retries with "
                    "zero valid benchmark completion); audit whether multiple coupled "
                    "subsystems or brittle custom probe scripts are blocking progress."
                )
                anomalies.append((anom_key, anom_msg))

    for key, observations in by_metric.items():
        if len(observations) < 2:
            continue
        condition, metric, unit, _ = key
        regressed_obs: list[tuple[str, float, float]] = [
            (cid, val, gain)
            for cid, val, gain in observations
            if gain is not None
            and gain <= -5.0
            and abs(val) not in (0.0, 1.0, 100.0)
        ]
        if len(regressed_obs) < 2:
            continue
        regressed_obs.sort(key=lambda t: t[1])
        cluster: list[tuple[str, float, float]] = [regressed_obs[0]]
        for cid, val, gain in regressed_obs[1:]:
            anchor_val = cluster[0][1]
            denom = max(abs(anchor_val), abs(val), 1e-9)
            if abs(val - anchor_val) / denom <= 0.0005:
                cluster.append((cid, val, gain))
            else:
                if len(cluster) >= 2:
                    break
                cluster = [(cid, val, gain)]
        if len(cluster) >= 2:
            cids = [c[0] for c in cluster]
            rep_val, rep_gain = cluster[0][1], cluster[0][2]
            anom_key = (
                f"collision:{condition}:{metric}:{round(rep_val, 3)}:{','.join(sorted(cids))}"
            )
            anom_msg = (
                f"Suspicious cross-node metric collision on {condition} · {metric}: distinct "
                f"nodes {', '.join('#' + c for c in cids)} landed on nearly identical regressed "
                f"value ~{rep_val:.6g} {unit} ({rep_gain:+.1f}% vs #0); audit evaluation "
                "wrapper scripts and raw per-sample artifacts for timeout or early-cutoff "
                "sample truncation or cold-JIT contamination."
            )
            anomalies.append((anom_key, anom_msg))
    return anomalies


def find_survivorship_polluted_leaders(
    items: Sequence[ExplorationItem],
    metric_progress: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Flag `best_source` holders that simultaneously regressed `<= -15%` vs `#0` on the same condition."""
    baseline = next((it for it in items if it.exploration_id == BASELINE_ID), None)
    if baseline is None or not metric_progress:
        return []
    base_metrics = {
        comparison_key(r): r
        for r in baseline.measurements
        if r.status == "valid" and r.value is not None
    }
    items_by_id = {it.exploration_id: it for it in items if it.exploration_id}
    polluted: list[dict[str, object]] = []
    for entry in metric_progress:
        raw_src = entry.get("best_source")
        if not isinstance(raw_src, str):
            continue
        src_id = raw_src.strip().lstrip("#")
        if not src_id or src_id == BASELINE_ID or (holder := items_by_id.get(src_id)) is None:
            continue
        cond = str(entry.get("condition") or "")
        severe_regressions: list[str] = []
        for row in holder.measurements:
            if row.condition != cond or row.status != "valid" or row.value is None:
                continue
            base_row = base_metrics.get(comparison_key(row))
            if base_row is None or base_row.value is None:
                continue
            gain = relative_improvement_percent(row, base_row.value)
            if gain is not None and gain <= -15.0:
                severe_regressions.append(f"{row.metric} ({gain:+.1f}%)")
        if severe_regressions:
            polluted.append(
                {
                    "condition": cond,
                    "metric": entry.get("metric"),
                    "best_source": f"#{src_id}",
                    "best_value": entry.get("best_value"),
                    "same_condition_regressions": severe_regressions,
                }
            )
    return polluted


def summarize_ruler_and_protocol(
    items: Sequence[ExplorationItem],
    *,
    metric_progress: Sequence[Mapping[str, object]] = (),
    retry_counts: Mapping[str, int] | None = None,
) -> dict[str, object]:
    """Audit `#0` ruler provenance, truncation/survivorship anomalies, and crash/dropoff rates."""
    baseline = next((it for it in items if it.exploration_id == BASELINE_ID), None)
    base_conditions = (
        sorted({m.condition for m in baseline.measurements if m.status == "valid"})
        if baseline is not None
        else []
    )
    base_set = set(base_conditions)
    settled_candidates = [
        it
        for it in items
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    ]
    zero_valid_ids: list[str] = []
    partial_dropoff_ids: list[str] = []
    reference_only_ids: list[str] = []
    missing_cmd_ids: list[str] = []
    for item in settled_candidates:
        eid = item.exploration_id or ""
        valid_conds = {m.condition for m in item.measurements if m.status == "valid"}
        ref_conds = {m.condition for m in item.measurements if m.status == "reference"}
        if not valid_conds:
            zero_valid_ids.append(eid)
            if ref_conds:
                reference_only_ids.append(eid)
        elif base_set and valid_conds < base_set:
            partial_dropoff_ids.append(eid)
        if item.measurements and not item.experiment_commands and not item.reused_from:
            missing_cmd_ids.append(eid)
    total_settled = len(settled_candidates)
    anomalies = [
        msg for _, msg in detect_pool_measurement_anomalies(items, retry_counts=retry_counts)
    ]
    polluted_leaders = find_survivorship_polluted_leaders(items, metric_progress)
    return {
        "baseline_valid_conditions": base_conditions,
        "baseline_commands": list(baseline.experiment_commands[:4]) if baseline is not None else [],
        "settled_candidates": total_settled,
        "zero_valid_crash_count": len(zero_valid_ids),
        "zero_valid_crash_rate": (
            round(len(zero_valid_ids) / total_settled, 3) if total_settled > 0 else 0.0
        ),
        "zero_valid_node_ids": zero_valid_ids[-12:],
        "reference_only_dropoff_node_ids": reference_only_ids[-12:],
        "partial_condition_dropoff_node_ids": partial_dropoff_ids[-12:],
        "missing_command_provenance_node_ids": missing_cmd_ids[-12:],
        "measurement_anomalies": anomalies,
        "survivorship_polluted_leaders": polluted_leaders,
    }


def summarize_workflow_cohorts(
    items: Sequence[ExplorationItem],
    *,
    node_usage: Mapping[str, TokenUsage],
    metric_progress: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Group non-baseline nodes by `workflow_source` for before-vs-after workflow attribution."""
    best_holders = Counter(
        str(row.get("best_source") or "").lstrip("#")
        for row in metric_progress
        if row.get("best_source")
    )
    grouped_items: dict[str, list[ExplorationItem]] = {}
    for item in items:
        if item.exploration_id == BASELINE_ID or item.status == "rejected":
            continue
        source = item.workflow_source or "<session-root>"
        grouped_items.setdefault(source, []).append(item)

    cohorts: list[dict[str, object]] = []
    for source, members in grouped_items.items():
        settled = [it for it in members if it.status in ("mature", "retired")]
        mature_cnt = sum(1 for it in settled if it.status == "mature")
        zero_valid = sum(
            1
            for it in settled
            if not any(m.status == "valid" for m in it.measurements)
        )
        settled_turns = [
            node_usage[it.exploration_id].turns
            for it in settled
            if it.exploration_id and it.exploration_id in node_usage
        ]
        settled_costs = [
            node_usage[it.exploration_id].cost_usd
            for it in settled
            if it.exploration_id and it.exploration_id in node_usage
        ]
        wins = sum(best_holders.get(it.exploration_id or "", 0) for it in members)
        cohorts.append(
            {
                "workflow_source": source,
                "total_nodes": len(members),
                "active_nodes": sum(1 for it in members if it.status in ACTIVE_EXPLORATION_STATUSES),
                "settled_nodes": len(settled),
                "mature_nodes": mature_cnt,
                "zero_valid_nodes": zero_valid,
                "crash_rate": round(zero_valid / len(settled), 3) if settled else 0.0,
                "avg_turns_per_settled": (
                    round(sum(settled_turns) / len(settled_turns), 1) if settled_turns else None
                ),
                "avg_cost_usd_per_settled": (
                    round(sum(settled_costs) / len(settled_costs), 4) if settled_costs else None
                ),
                "best_metric_wins_count": wins,
            }
        )
    return cohorts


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


def summarize_artifacts(
    session_directory: Path,
    *,
    live_agents: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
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
    discovered = set(discover_saved_members(session_directory))
    for entry in live_agents:
        tpath = entry.get("transcript_path")
        member_id = entry.get("member")
        if (
            isinstance(tpath, str)
            and tpath
            and isinstance(member_id, str)
            and "/" in member_id
            and Path(tpath).is_file()
        ):
            wg, ag = member_id.split("/", 1)
            discovered.add((wg, ag))
    saved_members = sorted(
        discovered,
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
            active_seconds=active_secs,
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
    live_rendered = read_live_member_transcript(session_directory, workgroup, agent)
    if live_rendered:
        return live_rendered
    rendered = render_saved_member_transcript(session_directory, workgroup, agent)
    return ANSI_ESCAPE_RE.sub("", rendered).strip()


def read_live_member_transcript(session_directory: Path, workgroup: str, agent: str) -> str:
    """Format an in-flight member's active `transcript_path` from `runtime/agent_states.json`."""
    states_file = WorkflowRunner.runtime_directory(session_directory) / "agent_states.json"
    if not states_file.is_file():
        return ""
    target_member = f"{workgroup}/{agent}"
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        payload = json.loads(states_file.read_text(encoding="utf-8"))
        rows = payload.get("members") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return ""
        for row in rows:
            if not isinstance(row, dict):
                continue
            if f"{row.get('workgroup')}/{row.get('agent')}" != target_member:
                continue
            raw_path = row.get("transcript_path")
            if not isinstance(raw_path, str) or not raw_path:
                continue
            path = Path(raw_path)
            if not path.is_file():
                continue
            if path.name == "transcript.jsonl" and ".system_generated" in path.parts:
                from forersi.agent_runtimes.antigravity.runtime import (
                    format_native_transcript,
                )

                sys_idx = path.parts.index(".system_generated")
                if sys_idx >= 1:
                    agy_root = WorkflowRunner.harnesses_directory(session_directory) / "agy"
                    rendered = format_native_transcript(
                        path.parts[sys_idx - 1],
                        agy_dir=agy_root if agy_root.is_dir() else None,
                    )
                    return ANSI_ESCAPE_RE.sub("", rendered).strip()
            return ANSI_ESCAPE_RE.sub("", format_jsonl_messages(path)).strip()
    return ""


def filter_transcript_text(
    text: str,
    *,
    grep: str | None,
    max_chars: int,
    offset_chars: int | None = None,
) -> tuple[str, int, bool, int | None]:
    """Apply optional `grep` context filtering and head/offset or tail-slice `text` to `max_chars`."""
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
    total_chars = len(selected)
    if offset_chars is not None:
        start = min(max(0, offset_chars), total_chars)
        end = min(total_chars, start + max_chars)
        next_offset = end if end < total_chars else None
        return selected[start:end], total_chars, (start > 0 or end < total_chars), next_offset
    if total_chars <= max_chars:
        return selected, total_chars, False, None
    return selected[-max_chars:], total_chars, True, None


def truncate_line(text: str, *, limit: int = 200) -> str:
    """Collapse whitespace on `text` and cap its length to `limit` characters."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[: limit - 1]}…"
