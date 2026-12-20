# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Deterministic Zero-Prose Telemetry Header and read-only Global Situation Snapshot builders.

Eliminates sycophancy bias and information blind spots with zero LLM token overhead:
  1. `build_zero_prose_telemetry_header(...)` feeds `Checker`, `Watchdog`, and `RsiDefaultWorkflow`
     a strictly factual first-screen physical ledger (`#0` vs frontier metric deltas, per-node
     duration/token/USD and cost-per-1% gain, raw `git diff --numstat` + untracked files, raw
     experiment exit statuses, and live `InFlightPulseMonitor` tool/error streaks) completely free
     of author self-praise or narrative summaries.
  2. `build_global_situation_snapshot(...)` projects the shared on-disk Stigmergy state onto a
     concise read-only blackboard for `Coordinator` whenever the human operator interacts or tasks
     are revised, without placing `Coordinator` in the critical path of concurrent worker slots.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.agent_runtimes.usage import collect_session_usage, format_token_count, format_usd
from forersi.config import WorkflowConfig
from forersi.reporting import (
    BASELINE_ID,
    comparable_groups,
    comparison_baseline,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
)
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.experiment_report import EXPERIMENT_REPORT_FILENAME
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.inflight_pulse import MemberInFlightPulse
from forersi.workflow_runtimes.knowledge_base import KnowledgeBase
from forersi.workflow_runtimes.task_state import read_task_budgets, read_task_stop
from forersi.workflow_runtimes.watchdog_reports import WatchdogReports

if TYPE_CHECKING:
    from forersi.workflow_runtimes.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "build_global_situation_snapshot",
    "build_zero_prose_telemetry_header",
    "collect_workspace_numstat_lines",
]


def collect_workspace_numstat_lines(workspace_path: Path, *, max_files: int = 16) -> list[str]:
    """Return raw `git diff --numstat HEAD` and untracked-file lines for `workspace_path`."""
    if not workspace_path.is_dir():
        return [f"- workspace `{workspace_path}`: (not present on disk)"]
    lines: list[str] = []
    try:
        numstat = subprocess.run(
            ["git", "-C", str(workspace_path), "diff", "--numstat", "HEAD"],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        raw_rows = [row.strip() for row in numstat.stdout.splitlines() if row.strip()]
        total_added = 0
        total_deleted = 0
        file_summaries: list[str] = []
        for row in raw_rows:
            parts = row.split("\t", 2)
            if len(parts) == 3:
                add_s, del_s, rel_file = parts
                added = int(add_s) if add_s.isdigit() else 0
                deleted = int(del_s) if del_s.isdigit() else 0
                total_added += added
                total_deleted += deleted
                if len(file_summaries) < max_files:
                    file_summaries.append(f"`{rel_file}` (+{added}/-{deleted})")
        untracked_proc = subprocess.run(
            ["git", "-C", str(workspace_path), "ls-files", "--others", "--exclude-standard"],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        untracked = [u.strip() for u in untracked_proc.stdout.splitlines() if u.strip()]
        lines.append(
            f"- diff vs HEAD: {len(raw_rows)} tracked file(s) (+{total_added}/-{total_deleted} lines), "
            f"{len(untracked)} untracked new file(s)"
        )
        if file_summaries:
            suffix = (
                f" (+{len(raw_rows) - len(file_summaries)} more)"
                if len(raw_rows) > len(file_summaries)
                else ""
            )
            lines.append("  tracked: " + ", ".join(file_summaries) + suffix)
        if untracked:
            shown_u = ", ".join(f"`{u}`" for u in untracked[:8])
            more_u = f" (+{len(untracked) - 8} more)" if len(untracked) > 8 else ""
            lines.append(f"  untracked: {shown_u}{more_u}")
    except (OSError, subprocess.SubprocessError):
        lines.append(f"- workspace `{workspace_path}`: (git numstat unavailable)")
    return lines


def summarize_frontier_ledger(
    items: Sequence[ExplorationItem],
) -> tuple[list[str], dict[str, float]]:
    """Build `#0` vs best frontier metric rows and map `item_id -> best_gain_pct`."""
    item_list = list(items)
    if not item_list:
        return ["- ExplorationPool: empty (no nodes registered yet)"], {}
    baseline_index, groups = group_measurements(item_list, include_stage_history=False)
    groups = comparable_groups(item_list, groups)
    rows: list[str] = []
    best_gain_by_item: dict[str, float] = {}
    for key, observations in groups.items():
        valid_obs = [o for o in observations if o.measurement.value is not None]
        if not valid_obs:
            continue
        condition, metric, unit, direction = key
        base = comparison_baseline(observations, baseline_index)
        higher = direction == "higher"
        best_obs = max(
            valid_obs,
            key=lambda o: (
                float(o.measurement.value or 0.0) if higher else -float(o.measurement.value or 0.0)
            ),
        )
        best_val = float(best_obs.measurement.value or 0.0)
        gain = improvement_percent(best_obs.measurement, base) if base is not None else None
        gain_str = (
            f" ({format_improvement_percent(gain)} vs #{base.source.exploration_id})"
            if (gain is not None and base is not None)
            else ""
        )
        base_str = (
            f"{base.value:g} {unit} (#{base.source.exploration_id})" if base is not None else "n/a"
        )
        rows.append(
            f"- `{condition}` / `{metric}` ({direction} better): "
            f"baseline={base_str} | best={best_val:g} {unit} on #{best_obs.exploration_id}{gain_str}"
        )
        if base is not None:
            for obs in valid_obs:
                obs_gain = improvement_percent(obs.measurement, base)
                if obs_gain is not None:
                    prev = best_gain_by_item.get(obs.exploration_id)
                    if prev is None or obs_gain > prev:
                        best_gain_by_item[obs.exploration_id] = obs_gain
    return rows or ["- Valid comparable measurements: none recorded yet"], best_gain_by_item


def read_raw_experiment_outcome_line(pool: ExplorationPool, item: ExplorationItem) -> str:
    """Read raw commands/status from `<item>/experiment_report.json` without narrative prose."""
    eid = item.exploration_id
    if not eid:
        return "no exploration_id"
    report_json = pool.item_file(eid, EXPERIMENT_REPORT_FILENAME, name=item.name)
    cmd_count = 0
    if report_json.is_file():
        with suppress(OSError, json.JSONDecodeError):
            payload = json.loads(report_json.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping):
                cmds = payload.get("experiment_commands")
                if isinstance(cmds, list):
                    cmd_count = len(cmds)
    if not item.measurements:
        return f"measurements=0 (commands_logged={cmd_count})"
    parts = []
    for m in item.measurements[:4]:
        val_txt = f"{m.value:g} {m.unit}" if m.value is not None else "null"
        parts.append(f"{m.condition}/{m.metric}:{m.status}={val_txt} (evidence={m.evidence})")
    return f"commands={cmd_count} | " + "; ".join(parts)


def build_zero_prose_telemetry_header(
    session_directory: Path,
    *,
    candidate_ids: Sequence[str] = (),
    pulses: Sequence[MemberInFlightPulse] = (),
    wake_reasons: Sequence[str] = (),
) -> str:
    """Render an objective, prose-free physical telemetry header for blind review and oversight."""
    resolved = session_directory.expanduser().resolve()
    db_path = resolved / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    items: list[ExplorationItem] = []
    pool: ExplorationPool | None = None
    if db_path.is_file():
        with suppress(Exception):
            pool = ExplorationPool(resolved, read_only=True)
            items = pool.list()
    usage = collect_session_usage(resolved, items=items)
    frontier_rows, gain_by_item = summarize_frontier_ledger(items)

    settled_candidates = [
        it
        for it in items
        if it.exploration_id != BASELINE_ID and it.status in ("mature", "retired")
    ]
    mature_candidates = [it for it in settled_candidates if it.status == "mature"]
    promo_rate = (
        f"{len(mature_candidates)}/{len(settled_candidates)}" if settled_candidates else "0/0"
    )

    lines = [
        "## Zero-Prose Physical Telemetry Header (Inspect Raw Code & Artifacts Before Any Author Text)",
        f"- Session: `{resolved.name}` | Active elapsed: {usage.active_seconds or 0}s | "
        f"Total LLM usage: {format_token_count(usage.total.total_tokens)} tokens "
        f"({format_usd(usage.total.cost_usd)}) | Candidate promotion rate: {promo_rate}",
    ]
    if wake_reasons:
        lines.append("- Trigger signals: " + ", ".join(f"`{r}`" for r in wake_reasons))

    lines.append("### Frontier vs `#0` Baseline Ledger")
    lines.extend(frontier_rows)

    target_set = {str(cid) for cid in candidate_ids if str(cid).strip()}
    inspected_items = (
        [it for it in items if it.exploration_id in target_set]
        if target_set
        else [it for it in items if it.status in ACTIVE_EXPLORATION_STATUSES or it in items[-4:]]
    )
    if inspected_items and pool is not None:
        lines.append(
            "### Raw Node Cost, Workspace Diff (`git diff --numstat`) & Measurement Exit Ledger"
        )
        for item in inspected_items:
            eid = item.exploration_id or "?"
            node_usage = usage.by_node.get(eid)
            tok_txt = format_token_count(node_usage.total_tokens) if node_usage else "0"
            usd_val = node_usage.cost_usd if node_usage else 0.0
            gain = gain_by_item.get(eid)
            cost_per_pct = (
                f", cost/1%={format_usd(usd_val / gain)}"
                if (gain is not None and gain > 0.01 and usd_val > 0)
                else ""
            )
            dur_s = item.node_duration_seconds(usage.active_seconds)
            dur_txt = f"{dur_s:.1f}s" if dur_s is not None else "0.0s"
            lines.append(
                f"- Node `#{eid}` (`status={item.status}`, `parents={list(item.parent_exploration_ids)}`, "
                f"`adopted_conditions={list(item.adopted_conditions)}`): "
                f"active_time={dur_txt}, tokens={tok_txt}, cost={format_usd(usd_val)}{cost_per_pct}"
            )
            lines.append(f"  raw_eval: {read_raw_experiment_outcome_line(pool, item)}")
            if item.code_workspace_path:
                for diff_line in collect_workspace_numstat_lines(Path(item.code_workspace_path)):
                    lines.append("  " + diff_line)

    if pulses:
        lines.append(
            "### Live In-Flight Member Pulses (Incremental JSONL & Unprobed Diff Telemetry)"
        )
        for pulse in pulses:
            degraded_tag = (
                " [DEGRADED: multi-compaction context rot]"
                if pulse.compaction_events >= 2
                else ""
            )
            lines.append(
                f"- `{pulse.member}` (`state={pulse.state}`, `step={pulse.step}`, `items={list(pulse.item_ids)}`){degraded_tag}: "
                f"tokens={format_token_count(pulse.active_tokens)}, calls={pulse.call_count}, compactions={pulse.compaction_events}, "
                f"tools(read={pulse.read_calls}, write={pulse.write_calls}, exec={pulse.exec_calls}, mcp={pulse.mcp_calls}), "
                f"unprobed_writes={pulse.writes_since_last_exec}, error_streak={pulse.consecutive_tool_error_streak}, "
                f"diff=+{pulse.workspace_added_lines}/-{pulse.workspace_deleted_lines} across {pulse.workspace_files_changed} file(s) "
                f"(+{pulse.workspace_untracked_files} untracked)"
            )
    return "\n".join(lines)


def build_global_situation_snapshot(workflow: TaskPoolWorkflow) -> str:
    """Build a zero-LLM read-only global Stigmergy snapshot for `Coordinator` operator turns."""
    session_dir = workflow.session_directory
    items = (
        workflow.exploration_pool.list()
        if not workflow.exploration_pool.read_only
        or (session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
        else []
    )
    usage = workflow.cached_usage_summary or collect_session_usage(session_dir, items=items)
    budgets = read_task_budgets(session_dir)
    stop = read_task_stop(session_dir)
    frontier_rows, _ = summarize_frontier_ledger(items)

    status_counts: dict[str, int] = {}
    recent_retired: list[str] = []
    for item in items:
        status_counts[item.status] = status_counts.get(item.status, 0) + 1
        if item.status == "retired" and item.exploration_id != BASELINE_ID:
            reason = " ".join((item.branch_stop_reason or "falsified or retired").split())[:140]
            recent_retired.append(f"- `#{item.exploration_id}` ({item.name}): {reason}")

    budget_parts = [
        f"elapsed={workflow.task.elapsed_seconds:.0f}s"
        + (f"/{budgets.time_budget:.0f}s" if budgets.time_budget else ""),
        f"tokens={format_token_count(usage.total.total_tokens)}"
        + (f"/{format_token_count(budgets.token_budget)}" if budgets.token_budget else ""),
        f"cost={format_usd(usage.total.cost_usd)}"
        + (f"/{format_usd(budgets.cost_budget)}" if budgets.cost_budget else ""),
    ]

    agent_lines: list[str] = []
    states_file = session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    if states_file.is_file():
        with suppress(OSError, json.JSONDecodeError):
            payload = json.loads(states_file.read_text(encoding="utf-8"))
            raw_agents = payload.get("members") if isinstance(payload, Mapping) else None
            if isinstance(raw_agents, list):
                for entry in raw_agents:
                    if isinstance(entry, Mapping) and entry.get("role") != "Coordinator":
                        agent_lines.append(
                            f"- `{entry.get('workgroup')}/{entry.get('agent')}` "
                            f"(`{entry.get('role')}`): state=`{entry.get('state')}`, "
                            f"step=`{entry.get('step') or 'idle'}`, items={entry.get('item_ids') or []}"
                        )

    kb = KnowledgeBase(session_dir, builtin_roots=workflow.knowledge_base_dirs)
    session_kb_entries = len(kb.list_session("knowledge")) + len(kb.list_session("meta-knowledge"))
    wd_count = len(WatchdogReports(session_dir).list())

    lines = [
        "## Live Global Situation Blackboard (Read-Only Stigmergy Snapshot)",
        f"- Budgets & spend: {' | '.join(budget_parts)}",
        "- Lineage counts: "
        + (", ".join(f"{k}={v}" for k, v in sorted(status_counts.items())) or "empty")
        + f" | Session KB articles: {session_kb_entries} | Watchdog reviews: {wd_count}",
    ]
    if stop is not None:
        lines.append(f"- Recorded stop: `{stop.cause}` ({stop.reason})")
    lines.append("### `#0` Baseline vs Active Frontier")
    lines.extend(frontier_rows)
    if agent_lines:
        lines.append("### Live Team Slots & Current Small-Step States")
        lines.extend(agent_lines)
    if recent_retired:
        lines.append("### Recent Falsified / Retired Branches")
        lines.extend(recent_retired[-4:])
    return "\n".join(lines)
