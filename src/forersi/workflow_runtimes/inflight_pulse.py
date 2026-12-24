# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-LLM incremental in-flight transcript pulse and `mtime`-gated workspace diff telemetry.

Reuses `usage_store.stat_sig` and incremental JSONL `seek()` offsets so supervising workflows
(`sidecar-watchdog`, `rsi-default`) observe live mid-turn tool velocity, error streaks, intra-turn
compactions, token/USD spend, and `git diff --numstat` changes without waiting for turn settlement
and without hardcoding runtime kill rules.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import psutil

from forersi.agent_runtimes.saved_transcript import list_saved_member_transcript_files
from forersi.agent_runtimes.usage import collect_session_usage
from forersi.agent_runtimes.usage_store import MemberUsage, stat_sig
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.workspace_provisioning import run_git

__all__ = [
    "InFlightPulseMonitor",
    "InFlightWakeCriteria",
    "MemberInFlightPulse",
]

READ_TOOL_TOKENS = frozenset(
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
EXTERNAL_RESEARCH_TOOL_TOKENS = frozenset(
    {
        "websearch",
        "webfetch",
        "search_web",
        "web_search",
        "web_fetch",
        "fetch_url",
    }
)
WRITE_TOOL_TOKENS = frozenset(
    {
        "write",
        "write_file",
        "edit",
        "edit_file",
        "multiedit",
        "apply_patch",
        "notebookedit",
        "create_file",
        "replace",
    }
)
EXEC_TOOL_TOKENS = frozenset(
    {
        "bash",
        "shell",
        "run_command",
        "exec_command",
        "terminal",
        "execute",
    }
)
SLICE_READ_TOOL_TOKENS = frozenset({"read", "read_file", "view", "view_file"})
EXTERNAL_FETCH_CMD_RE = re.compile(
    r"(?:git\s+clone\b|curl\s+|wget\s+|gh\s+repo\b|gh\s+search\b|arxiv\.org|huggingface\.co|api\.openalex\.org)",
    re.IGNORECASE,
)
VISUAL_ASSET_RE = re.compile(r"\.(?:png|jpe?g|svg|pdf)\b", re.IGNORECASE)
PRINCIPLE_REANCHOR_TOKENS = (
    "workflows/principles/",
    "operator_intent.md",
    "code-style.md",
    "code-review.md",
    "eval_and_velocity.md",
    "oversight_and_hygiene.md",
    "blind_review.md",
)
EXIT_CODE_RE = re.compile(r"(?:exit[ _-]?code|returncode)\s*[:=]\s*(-?\d+)", re.IGNORECASE)
_PASSIVE_CHURN_EXEMPT_STEPS = frozenset(
    {
        "await_experiment",
        "check_experiments",
        "blind_check",
    }
)
_READ_ONLY_WORKSPACE_ROLES = frozenset(
    {
        "experimenter",
        "checker",
        "watchdog",
        "auditor",
        "curator",
    }
)
_HARD_EMERGENCY_ERROR_STREAK = 10
_HARD_EMERGENCY_REPEATED_SIGNATURE_STREAK = 8


@dataclass(frozen=True, slots=True)
class MemberInFlightPulse:
    """Objective physical telemetry snapshot for one active or queued workflow member."""

    member: str
    role: str | None = None
    specialty: str | None = None
    mounted_skills: tuple[str, ...] = ()
    state: str = "unknown"
    step: str | None = None
    turn_started_at_seconds: float | None = None
    item_ids: tuple[str, ...] = ()
    transcript_path: str | None = None
    transcript_bytes: int = 0
    active_tokens: int = 0
    active_cost_usd: float = 0.0
    latest_prompt_tokens: int = 0
    compaction_events: int = 0
    call_count: int = 0
    turn_tool_calls: int = 0
    turn_read_calls: int = 0
    turn_write_calls: int = 0
    turn_exec_calls: int = 0
    turn_file_slice_reads: int = 0
    turn_micro_slice_reads: int = 0
    tool_calls_total: int = 0
    read_calls: int = 0
    write_calls: int = 0
    exec_calls: int = 0
    mcp_calls: int = 0
    external_research_calls: int = 0
    external_fetch_commands: int = 0
    file_slice_reads: int = 0
    micro_slice_reads: int = 0
    leased_units: tuple[str, ...] = ()
    running_leased_units: tuple[str, ...] = ()
    idle_leased_units: tuple[str, ...] = ()
    visual_assets_generated: int = 0
    visual_asset_reads: int = 0
    principle_read_count: int = 0
    calls_since_principle_read: int = 0
    compactions_since_principle_read: int = 0
    tool_error_count: int = 0
    consecutive_tool_error_streak: int = 0
    repeated_error_signature_streak: int = 0
    writes_since_last_exec: int = 0
    workspace_path: str | None = None
    workspace_files_changed: int = 0
    workspace_added_lines: int = 0
    workspace_deleted_lines: int = 0
    workspace_untracked_files: int = 0

    @property
    def micro_slice_ratio(self) -> float:
        """Share of explicit slice reads inspecting at most 120 lines."""
        return (
            round(self.micro_slice_reads / self.file_slice_reads, 3)
            if self.file_slice_reads
            else 0.0
        )

    @property
    def turn_micro_slice_ratio(self) -> float:
        """Share of current-turn explicit slice reads inspecting at most 120 lines."""
        return (
            round(self.turn_micro_slice_reads / self.turn_file_slice_reads, 3)
            if self.turn_file_slice_reads
            else 0.0
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize this pulse snapshot for `target_context` JSON artifacts."""
        data = asdict(self)
        data["mounted_skills"] = list(self.mounted_skills)
        data["item_ids"] = list(self.item_ids)
        data["leased_units"] = list(self.leased_units)
        data["running_leased_units"] = list(self.running_leased_units)
        data["idle_leased_units"] = list(self.idle_leased_units)
        data["active_cost_usd"] = round(self.active_cost_usd, 6)
        data["micro_slice_ratio"] = self.micro_slice_ratio
        data["turn_micro_slice_ratio"] = self.turn_micro_slice_ratio
        return data


@dataclass(frozen=True, slots=True)
class InFlightWakeCriteria:
    """Configurable progression watermarks emitting event-driven supervisor wakeups (never hard kills)."""

    min_error_streak: int = 8
    min_repeated_error_signature_streak: int = 6
    min_unprobed_writes: int = 6
    min_unprobed_added_lines: int = 240
    step_churn_tool_calls: int = 40
    max_turn_micro_slice_reads: int = 16
    min_idle_lease_turn_calls: int = 14
    min_idle_lease_micro_slice_reads: int = 10
    min_workspace_growth_added_lines: int = 200
    min_workspace_untracked_files: int = 4


@dataclass(slots=True)
class TranscriptIncrementalCursor:
    """Per-file incremental `seek()` cursor with decoupled current-turn and cumulative counters."""

    inode: int = 0
    mtime_ns: int = 0
    offset: int = 0
    file_size: int = 0
    turn_index: int = 0
    in_turn_preamble: bool = False
    turn_tool_calls: int = 0
    turn_read_calls: int = 0
    turn_write_calls: int = 0
    turn_exec_calls: int = 0
    turn_file_slice_reads: int = 0
    turn_micro_slice_reads: int = 0
    tool_calls_total: int = 0
    read_calls: int = 0
    write_calls: int = 0
    exec_calls: int = 0
    mcp_calls: int = 0
    external_research_calls: int = 0
    external_fetch_commands: int = 0
    file_slice_reads: int = 0
    micro_slice_reads: int = 0
    visual_assets_generated: int = 0
    visual_asset_reads: int = 0
    principle_read_count: int = 0
    calls_since_principle_read: int = 0
    last_principle_read_compaction: int = -1
    tool_error_count: int = 0
    consecutive_tool_error_streak: int = 0
    repeated_error_signature_streak: int = 0
    last_error_signature: str = ""
    writes_since_last_exec: int = 0
    open_tools: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class MemberWakeWatermark:
    """Per-member wakeup progression watermarks preventing repeated wakeups on unchanged state."""

    transcript_path: str = ""
    compaction_events: int = 0
    alerted_compaction_count: int = 0
    error_streak_watermark: int = 0
    unprobed_writes_watermark: int = 0
    unprobed_lines_watermark: int = 0
    turn_anchor: tuple[str, tuple[str, ...], float | None] = ("", (), None)
    last_turn_tool_calls: int = 0
    turn_churn_watermark: int = 0
    turn_micro_slice_watermark: int = 0
    idle_lease_calls_watermark: int = 0
    idle_lease_slices_watermark: int = 0
    workspace_path: str = ""
    workspace_growth_lines_watermark: int = 0
    workspace_untracked_watermark: int = 0


class InFlightPulseMonitor:
    """Incremental zero-LLM pulse sampler over live harness JSONL streams and Git worktrees."""

    MAX_CACHED_CURSORS = 2048
    MAX_CACHED_DIFFS = 512

    def __init__(self, criteria: InFlightWakeCriteria | None = None) -> None:
        """Initialize empty byte-offset transcript cursors, workspace diff cache, and watermarks."""
        self.criteria = criteria or InFlightWakeCriteria()
        self.lock = threading.Lock()
        self.transcript_cursors: OrderedDict[Path, TranscriptIncrementalCursor] = OrderedDict()
        self.workspace_diff_cache: OrderedDict[
            Path,
            tuple[tuple[object, ...], tuple[int, int, int, int]],
        ] = OrderedDict()
        self.wake_watermarks: dict[tuple[str, str], MemberWakeWatermark] = {}

    def sample_session(
        self,
        session_dir: Path,
        *,
        live_agents: Sequence[Mapping[str, object]] | None = None,
        items: Sequence[ExplorationItem] | None = None,
    ) -> tuple[MemberInFlightPulse, ...]:
        """Incrementally sample `MemberInFlightPulse` snapshots for running/queued session members."""
        resolved_session = session_dir.expanduser().resolve()
        if not resolved_session.is_dir():
            return ()

        agent_rows = (
            list(live_agents)
            if live_agents is not None
            else read_agent_state_rows(resolved_session)
        )
        active_rows = [
            row for row in agent_rows if str(row.get("state") or "") in ("running", "queued")
        ]
        if not active_rows:
            return ()

        leases_by_owner = _read_live_leases_by_owner(resolved_session)
        resolved_items = (
            list(items) if items is not None else read_pool_items_safe(resolved_session)
        )
        items_by_id = {item.exploration_id: item for item in resolved_items if item.exploration_id}
        usage_summary = collect_session_usage(resolved_session, items=resolved_items)
        members_by_name: dict[str, MemberUsage] = {
            f"{m.workgroup}/{m.agent}": m for m in usage_summary.members
        }

        pulses: list[MemberInFlightPulse] = []
        for row in active_rows:
            member_name = str(row.get("member") or "").strip()
            if not member_name:
                continue
            raw_turn_started = row.get("turn_started_at_seconds")
            turn_started = (
                float(raw_turn_started)
                if isinstance(raw_turn_started, int | float)
                and not isinstance(raw_turn_started, bool)
                else None
            )
            raw_ids = row.get("item_ids")
            item_ids = (
                tuple(str(cid) for cid in raw_ids if str(cid).strip())
                if isinstance(raw_ids, (list, tuple))
                else ()
            )
            raw_skills = row.get("skills")
            mounted_skills = (
                tuple(dict.fromkeys(str(s).strip() for s in raw_skills if str(s).strip()))
                if isinstance(raw_skills, list | tuple)
                else ()
            )
            raw_specialty = row.get("specialty")
            specialty = (
                raw_specialty.strip()
                if isinstance(raw_specialty, str) and raw_specialty.strip()
                else None
            )
            raw_role = str(row["role"]).strip() if row.get("role") else None
            is_readonly_role = bool(raw_role and raw_role.lower() in _READ_ONLY_WORKSPACE_ROLES)
            short_name = member_name.rsplit("/", 1)[-1]
            member_usage = members_by_name.get(member_name)
            prompt_trace = member_usage.active_prompt_trace if member_usage is not None else None
            compactions_now = prompt_trace.compaction_events if prompt_trace is not None else 0

            tx_path = resolve_live_transcript_path(
                resolved_session, member_name, row.get("transcript_path")
            )
            cursor = (
                self.advance_transcript_cursor(tx_path, current_compactions=compactions_now)
                if tx_path is not None
                else None
            )
            has_open_exec = _cursor_has_open_exec_tool(cursor)
            owner_lease_rows = leases_by_owner.get(
                member_name,
                leases_by_owner.get(short_name, ()),
            )
            running_units, idle_units = _classify_owner_leased_units(
                owner_lease_rows,
                has_open_exec=has_open_exec,
            )
            all_leased_units = tuple(dict.fromkeys((*running_units, *idle_units)))

            ws_path = (
                None if is_readonly_role else resolve_bound_workspace_path(item_ids, items_by_id)
            )
            files_changed, added_lines, deleted_lines, untracked_files = (
                self.sample_workspace_diff(
                    ws_path,
                    write_calls=cursor.write_calls if cursor is not None else 0,
                    exec_calls=cursor.exec_calls if cursor is not None else 0,
                )
                if ws_path is not None
                else (0, 0, 0, 0)
            )

            pulses.append(
                MemberInFlightPulse(
                    member=member_name,
                    role=raw_role,
                    specialty=specialty,
                    mounted_skills=mounted_skills,
                    state=str(row.get("state") or "running"),
                    step=str(row["step"]) if row.get("step") else None,
                    turn_started_at_seconds=turn_started,
                    item_ids=item_ids,
                    transcript_path=str(tx_path) if tx_path is not None else None,
                    transcript_bytes=cursor.file_size if cursor is not None else 0,
                    active_tokens=(
                        member_usage.usage.total_tokens if member_usage is not None else 0
                    ),
                    active_cost_usd=(
                        member_usage.usage.cost_usd if member_usage is not None else 0.0
                    ),
                    latest_prompt_tokens=(
                        prompt_trace.latest_prompt_tokens if prompt_trace is not None else 0
                    ),
                    compaction_events=(
                        prompt_trace.compaction_events if prompt_trace is not None else 0
                    ),
                    call_count=prompt_trace.call_count if prompt_trace is not None else 0,
                    turn_tool_calls=cursor.turn_tool_calls if cursor is not None else 0,
                    turn_read_calls=cursor.turn_read_calls if cursor is not None else 0,
                    turn_write_calls=cursor.turn_write_calls if cursor is not None else 0,
                    turn_exec_calls=cursor.turn_exec_calls if cursor is not None else 0,
                    turn_file_slice_reads=(
                        cursor.turn_file_slice_reads if cursor is not None else 0
                    ),
                    turn_micro_slice_reads=(
                        cursor.turn_micro_slice_reads if cursor is not None else 0
                    ),
                    tool_calls_total=cursor.tool_calls_total if cursor is not None else 0,
                    read_calls=cursor.read_calls if cursor is not None else 0,
                    write_calls=cursor.write_calls if cursor is not None else 0,
                    exec_calls=cursor.exec_calls if cursor is not None else 0,
                    mcp_calls=cursor.mcp_calls if cursor is not None else 0,
                    external_research_calls=(
                        cursor.external_research_calls if cursor is not None else 0
                    ),
                    external_fetch_commands=(
                        cursor.external_fetch_commands if cursor is not None else 0
                    ),
                    file_slice_reads=cursor.file_slice_reads if cursor is not None else 0,
                    micro_slice_reads=cursor.micro_slice_reads if cursor is not None else 0,
                    leased_units=all_leased_units,
                    running_leased_units=running_units,
                    idle_leased_units=idle_units,
                    visual_assets_generated=(
                        cursor.visual_assets_generated if cursor is not None else 0
                    ),
                    visual_asset_reads=cursor.visual_asset_reads if cursor is not None else 0,
                    principle_read_count=cursor.principle_read_count if cursor is not None else 0,
                    calls_since_principle_read=(
                        cursor.calls_since_principle_read if cursor is not None else 0
                    ),
                    compactions_since_principle_read=(
                        max(
                            0,
                            (prompt_trace.compaction_events if prompt_trace is not None else 0)
                            - cursor.last_principle_read_compaction,
                        )
                        if (cursor is not None and cursor.last_principle_read_compaction >= 0)
                        else (prompt_trace.compaction_events if prompt_trace is not None else 0)
                    ),
                    tool_error_count=cursor.tool_error_count if cursor is not None else 0,
                    consecutive_tool_error_streak=(
                        cursor.consecutive_tool_error_streak if cursor is not None else 0
                    ),
                    repeated_error_signature_streak=(
                        cursor.repeated_error_signature_streak if cursor is not None else 0
                    ),
                    writes_since_last_exec=(
                        cursor.writes_since_last_exec if cursor is not None else 0
                    ),
                    workspace_path=str(ws_path) if ws_path is not None else None,
                    workspace_files_changed=files_changed,
                    workspace_added_lines=added_lines,
                    workspace_deleted_lines=deleted_lines,
                    workspace_untracked_files=untracked_files,
                )
            )
        return tuple(pulses)

    def seed_baseline(
        self,
        session_key: str,
        pulses: Sequence[MemberInFlightPulse],
    ) -> None:
        """Record initial per-member watermarks at the start of a `wait_for_wakeup` window.

        Preserves `alerted_compaction_count`, same-step churn watermarks, and same-workspace
        code-growth watermarks whenever a member stays on the same `transcript_path`, active step,
        or checkout so previously handled mid-turn checks never re-fire false wakeup storms across
        subsequent sleep cycles while unalerted crossings fire promptly.
        """
        with self.lock:
            for pulse in pulses:
                key = (session_key, pulse.member)
                tx = pulse.transcript_path or ""
                turn_anchor = (
                    (pulse.step or "").strip().lower(),
                    pulse.item_ids,
                    pulse.turn_started_at_seconds,
                )
                ws = pulse.workspace_path or ""
                prior = self.wake_watermarks.get(key)
                same_tx = prior is not None and prior.transcript_path == tx
                same_turn = (
                    same_tx
                    and prior is not None
                    and prior.turn_anchor == turn_anchor
                    and pulse.turn_tool_calls >= prior.last_turn_tool_calls
                )
                same_ws = bool(ws) and prior is not None and prior.workspace_path == ws
                self.wake_watermarks[key] = MemberWakeWatermark(
                    transcript_path=tx,
                    compaction_events=pulse.compaction_events,
                    alerted_compaction_count=(
                        prior.alerted_compaction_count if same_tx and prior is not None else 0
                    ),
                    error_streak_watermark=max(
                        pulse.consecutive_tool_error_streak,
                        pulse.repeated_error_signature_streak,
                    ),
                    unprobed_writes_watermark=pulse.writes_since_last_exec,
                    unprobed_lines_watermark=(
                        pulse.workspace_added_lines if pulse.writes_since_last_exec > 0 else 0
                    ),
                    turn_anchor=turn_anchor,
                    last_turn_tool_calls=pulse.turn_tool_calls,
                    turn_churn_watermark=(
                        prior.turn_churn_watermark if same_turn and prior is not None else 0
                    ),
                    turn_micro_slice_watermark=(
                        prior.turn_micro_slice_watermark if same_turn and prior is not None else 0
                    ),
                    idle_lease_calls_watermark=(
                        prior.idle_lease_calls_watermark if same_turn and prior is not None else 0
                    ),
                    idle_lease_slices_watermark=(
                        prior.idle_lease_slices_watermark if same_turn and prior is not None else 0
                    ),
                    workspace_path=ws,
                    workspace_growth_lines_watermark=(
                        prior.workspace_growth_lines_watermark
                        if same_ws and prior is not None
                        else 0
                    ),
                    workspace_untracked_watermark=(
                        prior.workspace_untracked_watermark if same_ws and prior is not None else 0
                    ),
                )

    def evaluate_wakeup_signals(
        self,
        session_key: str,
        pulses: Sequence[MemberInFlightPulse],
        *,
        criteria: InFlightWakeCriteria | None = None,
        exempt_edit_roles: frozenset[str] | set[str] = frozenset(),
        suppress_routine_members: frozenset[str] | set[str] = frozenset(),
    ) -> list[str]:
        """Return watermark-debounced mid-turn supervisor wakeup reasons for `pulses`."""
        signals: list[str] = []
        active_criteria = criteria or self.criteria
        with self.lock:
            for pulse in pulses:
                key = (session_key, pulse.member)
                watermark = self.wake_watermarks.get(key)
                transcript_key = pulse.transcript_path or ""
                step_key = (pulse.step or "").strip().lower()
                turn_anchor = (step_key, pulse.item_ids, pulse.turn_started_at_seconds)
                workspace_key = pulse.workspace_path or ""
                if watermark is None or watermark.transcript_path != transcript_key:
                    watermark = MemberWakeWatermark(
                        transcript_path=transcript_key,
                        turn_anchor=turn_anchor,
                        workspace_path=workspace_key,
                        workspace_growth_lines_watermark=(
                            watermark.workspace_growth_lines_watermark
                            if (
                                watermark is not None
                                and workspace_key
                                and watermark.workspace_path == workspace_key
                            )
                            else 0
                        ),
                        workspace_untracked_watermark=(
                            watermark.workspace_untracked_watermark
                            if (
                                watermark is not None
                                and workspace_key
                                and watermark.workspace_path == workspace_key
                            )
                            else 0
                        ),
                    )
                    self.wake_watermarks[key] = watermark
                else:
                    if (
                        watermark.turn_anchor != turn_anchor
                        or pulse.turn_tool_calls < watermark.last_turn_tool_calls
                    ):
                        watermark.turn_anchor = turn_anchor
                        watermark.turn_churn_watermark = 0
                        watermark.turn_micro_slice_watermark = 0
                        watermark.idle_lease_calls_watermark = 0
                        watermark.idle_lease_slices_watermark = 0
                    if watermark.workspace_path != workspace_key:
                        watermark.workspace_path = workspace_key
                        watermark.workspace_growth_lines_watermark = 0
                        watermark.workspace_untracked_watermark = 0
                watermark.last_turn_tool_calls = pulse.turn_tool_calls

                compaction_advanced = pulse.compaction_events > watermark.compaction_events
                if compaction_advanced:
                    watermark.compaction_events = pulse.compaction_events

                routine_suppressed = pulse.member in suppress_routine_members
                role_name = (pulse.role or "").strip()
                is_coordinator = (
                    role_name.lower() == "coordinator"
                    or pulse.member == "global/coordinator"
                    or pulse.member.endswith("/coordinator")
                )
                is_readonly_role = role_name.lower() in _READ_ONLY_WORKSPACE_ROLES
                is_edit_exempt = bool(role_name and role_name in exempt_edit_roles)
                streak = max(
                    pulse.consecutive_tool_error_streak,
                    pulse.repeated_error_signature_streak,
                )
                if (
                    not routine_suppressed
                    and not is_coordinator
                    and pulse.compaction_events > watermark.alerted_compaction_count
                    and pulse.compaction_events >= 3
                ):
                    unprobed_compaction_floor = (
                        active_criteria.min_unprobed_writes
                        if active_criteria.min_unprobed_writes > 0
                        else 6
                    )
                    churn_compaction_floor = (
                        active_criteria.step_churn_tool_calls
                        if active_criteria.step_churn_tool_calls > 0
                        else 40
                    )
                    if (
                        pulse.writes_since_last_exec >= unprobed_compaction_floor
                        or pulse.turn_tool_calls >= churn_compaction_floor
                    ):
                        watermark.alerted_compaction_count = pulse.compaction_events
                        signals.append(
                            f"inflight_multi_compaction_degradation({pulse.member},"
                            f"compactions={pulse.compaction_events},calls={pulse.call_count},"
                            f"prompt_tokens={pulse.latest_prompt_tokens})"
                        )

                if streak == 0:
                    watermark.error_streak_watermark = 0
                else:
                    sig_floor = (
                        _HARD_EMERGENCY_REPEATED_SIGNATURE_STREAK
                        if routine_suppressed
                        or active_criteria.min_repeated_error_signature_streak <= 0
                        else min(
                            active_criteria.min_repeated_error_signature_streak,
                            _HARD_EMERGENCY_REPEATED_SIGNATURE_STREAK,
                        )
                    )
                    err_floor = (
                        _HARD_EMERGENCY_ERROR_STREAK
                        if routine_suppressed or active_criteria.min_error_streak <= 0
                        else min(
                            active_criteria.min_error_streak,
                            _HARD_EMERGENCY_ERROR_STREAK,
                        )
                    )
                    effective_error_floor = (
                        sig_floor
                        if pulse.repeated_error_signature_streak >= sig_floor
                        else err_floor
                    )
                    next_error_target = max(
                        effective_error_floor,
                        watermark.error_streak_watermark * 2,
                    )
                    if streak >= next_error_target:
                        watermark.error_streak_watermark = streak
                        signals.append(
                            f"inflight_tool_error_streak({pulse.member},streak={streak})"
                        )

                if (
                    pulse.writes_since_last_exec == 0
                    or is_edit_exempt
                    or is_readonly_role
                    or is_coordinator
                ):
                    watermark.unprobed_writes_watermark = 0
                    watermark.unprobed_lines_watermark = 0
                elif not routine_suppressed and active_criteria.min_unprobed_writes > 0:
                    writes_target = max(
                        active_criteria.min_unprobed_writes,
                        watermark.unprobed_writes_watermark * 2,
                    )
                    lines_target = max(
                        active_criteria.min_unprobed_added_lines,
                        watermark.unprobed_lines_watermark * 2,
                    )
                    if (
                        pulse.writes_since_last_exec >= writes_target
                        and pulse.workspace_added_lines >= lines_target
                    ):
                        watermark.unprobed_writes_watermark = pulse.writes_since_last_exec
                        watermark.unprobed_lines_watermark = pulse.workspace_added_lines
                        signals.append(
                            f"inflight_unprobed_edits({pulse.member},"
                            f"writes={pulse.writes_since_last_exec},"
                            f"added_lines={pulse.workspace_added_lines})"
                        )

                if (
                    not routine_suppressed
                    and active_criteria.step_churn_tool_calls > 0
                    and not is_edit_exempt
                    and not is_coordinator
                    and pulse.state == "running"
                    and step_key not in _PASSIVE_CHURN_EXEMPT_STEPS
                ):
                    turn_calls = pulse.turn_tool_calls
                    churn_stride = active_criteria.step_churn_tool_calls
                    next_churn_target = (
                        watermark.turn_churn_watermark + churn_stride
                        if watermark.turn_churn_watermark > 0
                        else churn_stride
                    )
                    if turn_calls >= next_churn_target:
                        watermark.turn_churn_watermark = (turn_calls // churn_stride) * churn_stride
                        signals.append(
                            f"inflight_step_churn_checkpoint({pulse.member},"
                            f"step={pulse.step or 'active'},"
                            f"turn_tool_calls={turn_calls},"
                            f"turn_reads={pulse.turn_read_calls},"
                            f"turn_micro_slices={pulse.turn_micro_slice_reads},"
                            f"total_tool_calls={pulse.tool_calls_total})"
                        )

                if (
                    not routine_suppressed
                    and active_criteria.max_turn_micro_slice_reads > 0
                    and not is_edit_exempt
                    and not is_coordinator
                    and pulse.state == "running"
                    and step_key not in _PASSIVE_CHURN_EXEMPT_STEPS
                ):
                    turn_slices = pulse.turn_micro_slice_reads
                    slice_stride = active_criteria.max_turn_micro_slice_reads
                    next_slice_churn_target = (
                        watermark.turn_micro_slice_watermark + slice_stride
                        if watermark.turn_micro_slice_watermark > 0
                        else slice_stride
                    )
                    if turn_slices >= next_slice_churn_target:
                        watermark.turn_micro_slice_watermark = (
                            turn_slices // slice_stride
                        ) * slice_stride
                        signals.append(
                            f"inflight_micro_slice_churn({pulse.member},"
                            f"step={pulse.step or 'active'},"
                            f"turn_micro_slices={turn_slices},"
                            f"turn_file_slices={pulse.turn_file_slice_reads},"
                            f"turn_reads={pulse.turn_read_calls})"
                        )

                if (
                    pulse.idle_leased_units
                    and not is_edit_exempt
                    and not is_coordinator
                    and pulse.state == "running"
                ):
                    idle_slice_stride = max(1, active_criteria.min_idle_lease_micro_slice_reads)
                    idle_call_stride = max(1, active_criteria.min_idle_lease_turn_calls)
                    next_slice_target = (
                        watermark.idle_lease_slices_watermark + idle_slice_stride
                        if watermark.idle_lease_slices_watermark > 0
                        else idle_slice_stride
                    )
                    next_call_target = (
                        watermark.idle_lease_calls_watermark + idle_call_stride
                        if watermark.idle_lease_calls_watermark > 0
                        else idle_call_stride
                    )
                    crossed_slices = (
                        active_criteria.min_idle_lease_micro_slice_reads > 0
                        and pulse.turn_micro_slice_reads >= next_slice_target
                    )
                    crossed_calls = (
                        active_criteria.min_idle_lease_turn_calls > 0
                        and pulse.turn_tool_calls >= next_call_target
                        and pulse.turn_read_calls > pulse.turn_exec_calls
                    )
                    if crossed_slices or crossed_calls:
                        if crossed_slices:
                            watermark.idle_lease_slices_watermark = (
                                pulse.turn_micro_slice_reads // idle_slice_stride
                            ) * idle_slice_stride
                        if crossed_calls:
                            watermark.idle_lease_calls_watermark = (
                                pulse.turn_tool_calls // idle_call_stride
                            ) * idle_call_stride
                        signals.append(
                            f"inflight_idle_lease_churn({pulse.member},"
                            f"step={pulse.step or 'active'},"
                            f"idle_units={list(pulse.idle_leased_units)},"
                            f"turn_tool_calls={pulse.turn_tool_calls},"
                            f"turn_reads={pulse.turn_read_calls},"
                            f"turn_micro_slices={pulse.turn_micro_slice_reads})"
                        )

                if (
                    workspace_key
                    and not is_edit_exempt
                    and not is_readonly_role
                    and not is_coordinator
                    and (pulse.write_calls > 0 or pulse.exec_calls > 0)
                ):
                    if pulse.workspace_added_lines == 0:
                        watermark.workspace_growth_lines_watermark = 0
                    if pulse.workspace_untracked_files == 0:
                        watermark.workspace_untracked_watermark = 0
                    if not routine_suppressed:
                        growth_lines_target = (
                            max(
                                active_criteria.min_workspace_growth_added_lines,
                                watermark.workspace_growth_lines_watermark * 2,
                            )
                            if active_criteria.min_workspace_growth_added_lines > 0
                            else 0
                        )
                        untracked_target = (
                            max(
                                active_criteria.min_workspace_untracked_files,
                                watermark.workspace_untracked_watermark * 2,
                            )
                            if active_criteria.min_workspace_untracked_files > 0
                            else 0
                        )
                        crossed_growth_lines = (
                            growth_lines_target > 0
                            and pulse.workspace_added_lines >= growth_lines_target
                        )
                        crossed_untracked = (
                            untracked_target > 0
                            and pulse.workspace_untracked_files >= untracked_target
                        )
                        if crossed_growth_lines or crossed_untracked:
                            if crossed_growth_lines:
                                watermark.workspace_growth_lines_watermark = (
                                    pulse.workspace_added_lines
                                )
                            if crossed_untracked:
                                watermark.workspace_untracked_watermark = (
                                    pulse.workspace_untracked_files
                                )
                            signals.append(
                                f"inflight_workspace_growth_review({pulse.member},"
                                f"added_lines={pulse.workspace_added_lines},"
                                f"untracked_files={pulse.workspace_untracked_files},"
                                f"files_changed={pulse.workspace_files_changed})"
                            )
        return signals

    def advance_transcript_cursor(
        self,
        transcript_path: Path,
        *,
        current_compactions: int = 0,
    ) -> TranscriptIncrementalCursor:
        """Seek to the last committed newline offset of `transcript_path` and parse new rows only."""
        try:
            resolved = transcript_path.resolve()
        except OSError:
            resolved = transcript_path

        try:
            with resolved.open("rb") as stream:
                file_stat = os.fstat(stream.fileno())
                with self.lock:
                    cached = self.transcript_cursors.get(resolved)
                    if (
                        cached is not None
                        and cached.inode == file_stat.st_ino
                        and cached.mtime_ns == file_stat.st_mtime_ns
                        and cached.file_size == file_stat.st_size
                    ):
                        self.transcript_cursors.move_to_end(resolved)
                        return cached
                    if (
                        cached is None
                        or (file_stat.st_ino != 0 and cached.inode != file_stat.st_ino)
                        or file_stat.st_size < cached.offset
                    ):
                        cursor = TranscriptIncrementalCursor(inode=file_stat.st_ino)
                    else:
                        cursor = replace(cached, open_tools=dict(cached.open_tools))

                if cursor.offset > 0:
                    stream.seek(cursor.offset)
                chunk = stream.read()
                end_stat = os.fstat(stream.fileno())
        except OSError:
            return TranscriptIncrementalCursor()

        if chunk:
            last_nl = chunk.rfind(b"\n")
            if last_nl >= 0:
                complete = chunk[: last_nl + 1]
                cursor.offset += len(complete)
                for raw_line in complete.decode("utf-8", errors="replace").splitlines():
                    stripped = raw_line.strip()
                    if not stripped or not stripped.startswith("{"):
                        continue
                    try:
                        parsed = json.loads(stripped)
                    except ValueError:
                        continue
                    if isinstance(parsed, dict):
                        apply_pulse_jsonl_record(
                            cursor, parsed, current_compactions=current_compactions
                        )

        cursor.inode = end_stat.st_ino
        cursor.mtime_ns = end_stat.st_mtime_ns
        cursor.file_size = end_stat.st_size
        with self.lock:
            existing = self.transcript_cursors.get(resolved)
            if (
                existing is None
                or (cursor.inode != 0 and existing.inode != cursor.inode)
                or cursor.offset >= existing.offset
            ):
                self.transcript_cursors[resolved] = cursor
                self.transcript_cursors.move_to_end(resolved)
                while len(self.transcript_cursors) > self.MAX_CACHED_CURSORS:
                    self.transcript_cursors.popitem(last=False)
                return cursor
            self.transcript_cursors.move_to_end(resolved)
            return existing

    def sample_workspace_diff(
        self,
        workspace_path: Path,
        *,
        write_calls: int,
        exec_calls: int,
    ) -> tuple[int, int, int, int]:
        """Return `(files_changed, added_lines, deleted_lines, untracked_files)` gated on `mtime`."""
        resolved = workspace_path.expanduser().resolve()
        if not resolved.is_dir() or not (resolved / ".git").exists():
            return (0, 0, 0, 0)

        git_entry = resolved / ".git"
        git_index = git_entry / "index" if git_entry.is_dir() else git_entry
        stamp = (
            stat_sig(resolved),
            stat_sig(git_index),
            write_calls,
            exec_calls,
        )
        with self.lock:
            cached = self.workspace_diff_cache.get(resolved)
            if cached is not None and cached[0] == stamp:
                self.workspace_diff_cache.move_to_end(resolved)
                return cached[1]

        files_changed = 0
        added_lines = 0
        deleted_lines = 0
        untracked_files = 0
        with suppress(OSError, subprocess.TimeoutExpired):
            numstat = run_git(resolved, ["diff", "--numstat", "HEAD"], timeout=2.0)
            if numstat.returncode == 0:
                for line in numstat.stdout.splitlines():
                    parts = line.split("\t")
                    if len(parts) >= 3:
                        files_changed += 1
                        if parts[0].isdigit():
                            added_lines += int(parts[0])
                        if parts[1].isdigit():
                            deleted_lines += int(parts[1])
            untracked = run_git(
                resolved,
                ["ls-files", "--others", "--exclude-standard", "-z"],
                timeout=2.0,
                binary=True,
            )
            if untracked.returncode == 0 and untracked.stdout:
                entries = [item for item in untracked.stdout.split(b"\0") if item]
                untracked_files = len(entries)
                files_changed += untracked_files
                for rel_raw in entries[:32]:
                    candidate = resolved / rel_raw.decode("utf-8", errors="surrogateescape")
                    with suppress(OSError):
                        if candidate.is_file() and candidate.stat().st_size <= 512_000:
                            added_lines += candidate.read_bytes().count(b"\n")

        result = (files_changed, added_lines, deleted_lines, untracked_files)
        with self.lock:
            self.workspace_diff_cache[resolved] = (stamp, result)
            self.workspace_diff_cache.move_to_end(resolved)
            while len(self.workspace_diff_cache) > self.MAX_CACHED_DIFFS:
                self.workspace_diff_cache.popitem(last=False)
        return result


def _reset_cursor_turn_counters(cursor: TranscriptIncrementalCursor) -> None:
    """Start a fresh single-turn tool counter window on a new root user prompt."""
    if cursor.in_turn_preamble:
        return
    cursor.turn_index += 1
    cursor.in_turn_preamble = True
    cursor.turn_tool_calls = 0
    cursor.turn_read_calls = 0
    cursor.turn_write_calls = 0
    cursor.turn_exec_calls = 0
    cursor.turn_file_slice_reads = 0
    cursor.turn_micro_slice_reads = 0


def apply_pulse_jsonl_record(
    cursor: TranscriptIncrementalCursor,
    record: Mapping[str, object],
    *,
    current_compactions: int = 0,
) -> None:
    """Update `cursor` tool-call and error counters from one Pi, Claude, Codex, or AGY JSONL row."""
    row_type = str(record.get("type") or "")
    is_sidechain = bool(
        record.get("isSidechain")
        or record.get("parent_tool_use_id")
        or record.get("parentToolUseID")
        or record.get("isMeta")
    )

    # 1. Claude Code & Pi `message` records (`tool_use` / `toolCall` and `tool_result` / `toolResult`).
    msg = record.get("message")
    if isinstance(msg, Mapping):
        role = str(msg.get("role") or row_type)
        content = msg.get("content")
        if role == "assistant":
            if not is_sidechain:
                cursor.in_turn_preamble = False
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, Mapping):
                        continue
                    btype = str(block.get("type") or "")
                    if btype in ("tool_use", "server_tool_use", "toolCall"):
                        tool_name = str(block.get("name") or "").strip()
                        call_id = str(block.get("id") or "").strip()
                        record_tool_invocation(
                            cursor,
                            tool_name,
                            call_id,
                            tool_input=block.get("input") or block.get("arguments"),
                            current_compactions=current_compactions,
                        )
        elif role == "toolResult":
            call_id = str(msg.get("toolCallId") or "").strip()
            tool_name = str(msg.get("toolName") or cursor.open_tools.pop(call_id, "")).strip()
            is_err = bool(msg.get("isError"))
            record_tool_outcome(
                cursor,
                tool_name=tool_name,
                is_error=is_err,
                detail=extract_text_preview(content),
            )
        elif role == "user":
            if isinstance(content, str):
                if not is_sidechain and content.strip():
                    _reset_cursor_turn_counters(cursor)
            elif isinstance(content, list):
                has_tool_result = False
                has_user_prompt = False
                for block in content:
                    if isinstance(block, str) and block.strip():
                        has_user_prompt = True
                        continue
                    if not isinstance(block, Mapping):
                        continue
                    btype = str(block.get("type") or "")
                    if btype in ("tool_result", "mcp_tool_result", "toolResult"):
                        has_tool_result = True
                        if btype in ("tool_result", "mcp_tool_result"):
                            call_id = str(block.get("tool_use_id") or "").strip()
                            tool_name = cursor.open_tools.pop(call_id, "tool")
                            is_err = bool(block.get("is_error"))
                            record_tool_outcome(
                                cursor,
                                tool_name=tool_name,
                                is_error=is_err,
                                detail=extract_text_preview(block.get("content")),
                            )
                    elif str(block.get("text") or "").strip():
                        has_user_prompt = True
                if not is_sidechain and has_user_prompt and not has_tool_result:
                    _reset_cursor_turn_counters(cursor)
        return

    # 2. Codex rollout `response_item` & `event_msg` records.
    if row_type == "response_item" and isinstance(payload := record.get("payload"), Mapping):
        ptype = str(payload.get("type") or "")
        if ptype == "message":
            prole = str(payload.get("role") or "")
            if prole == "user" and not is_sidechain:
                _reset_cursor_turn_counters(cursor)
            elif prole in ("assistant", "agent") and not is_sidechain:
                cursor.in_turn_preamble = False
        elif ptype in ("function_call", "custom_tool_call"):
            tool_name = str(payload.get("name") or "").strip()
            call_id = str(payload.get("call_id") or payload.get("id") or "").strip()
            record_tool_invocation(
                cursor,
                tool_name,
                call_id,
                tool_input=payload.get("arguments") or payload.get("input"),
                current_compactions=current_compactions,
            )
        elif ptype in ("function_call_output", "custom_tool_call_output"):
            call_id = str(payload.get("call_id") or "").strip()
            tool_name = cursor.open_tools.pop(call_id, "tool")
            output_text = extract_text_preview(payload.get("output"))
            exit_match = EXIT_CODE_RE.search(output_text)
            is_err = bool(payload.get("is_error")) or (
                exit_match is not None and int(exit_match.group(1)) != 0
            )
            record_tool_outcome(
                cursor,
                tool_name=tool_name,
                is_error=is_err,
                detail=output_text,
            )
        return
    if row_type == "event_msg" and isinstance(ev_payload := record.get("payload"), Mapping):
        ev_type = str(ev_payload.get("type") or "")
        if ev_type == "user_message" and not is_sidechain:
            _reset_cursor_turn_counters(cursor)
        elif ev_type == "agent_message" and not is_sidechain:
            cursor.in_turn_preamble = False
        return

    # 3. Antigravity `transcript.jsonl` (`USER_INPUT`, `PLANNER_RESPONSE.tool_calls`, `GENERIC`).
    if row_type == "USER_INPUT":
        if not is_sidechain:
            _reset_cursor_turn_counters(cursor)
        return
    if row_type == "PLANNER_RESPONSE":
        cursor.in_turn_preamble = False
        raw_calls = record.get("tool_calls")
        if isinstance(raw_calls, list):
            for idx, call in enumerate(raw_calls):
                if isinstance(call, Mapping):
                    t_name = str(call.get("name") or call.get("tool_name") or "").strip()
                    c_id = str(call.get("id") or f"agy-{cursor.tool_calls_total}-{idx}")
                    record_tool_invocation(
                        cursor,
                        t_name,
                        c_id,
                        tool_input=call.get("args") or call.get("arguments"),
                        current_compactions=current_compactions,
                    )
        return
    if row_type == "GENERIC" and isinstance(gen_text := record.get("content"), str):
        if cursor.open_tools:
            first_id = next(iter(cursor.open_tools))
            t_name = cursor.open_tools.pop(first_id, "tool")
            exit_match = EXIT_CODE_RE.search(gen_text)
            is_err = (
                (
                    "Command exited with code " in gen_text
                    and "Command exited with code 0" not in gen_text
                )
                or (exit_match is not None and int(exit_match.group(1)) != 0)
                or gen_text.lstrip().startswith("Encountered error in tool execution:")
            )
            record_tool_outcome(
                cursor,
                tool_name=t_name,
                is_error=is_err,
                detail=gen_text,
            )
        return

    tool_call = record.get("tool_call") or record.get("toolCall")
    if isinstance(tool_call, Mapping):
        tool_name = str(tool_call.get("name") or tool_call.get("tool_name") or "").strip()
        call_id = str(tool_call.get("id") or "").strip()
        record_tool_invocation(
            cursor,
            tool_name,
            call_id,
            tool_input=tool_call.get("arguments") or tool_call.get("input"),
            current_compactions=current_compactions,
        )
    tool_resp = record.get("tool_response") or record.get("toolResponse")
    if isinstance(tool_resp, Mapping):
        call_id = str(tool_resp.get("id") or "").strip()
        tool_name = str(tool_resp.get("name") or cursor.open_tools.pop(call_id, "tool")).strip()
        is_err = bool(tool_resp.get("error") or tool_resp.get("is_error"))
        record_tool_outcome(
            cursor,
            tool_name=tool_name,
            is_error=is_err,
            detail=extract_text_preview(tool_resp.get("error") or tool_resp.get("output")),
        )


def _unwrap_tool_arg_str(raw: object) -> str:
    """Decode a plain or JSON-quoted string tool argument (as persisted in `agy` transcripts)."""
    if raw is None:
        return ""
    if not isinstance(raw, str):
        return str(raw).strip()
    stripped = raw.strip()
    if len(stripped) >= 2 and stripped[0] == '"' and stripped[-1] == '"':
        with suppress(json.JSONDecodeError):
            decoded = json.loads(stripped)
            if isinstance(decoded, str):
                return decoded.strip()
    return stripped


def coerce_tool_args(raw: object) -> dict[str, object]:
    """Decode JSON-string or mapping tool arguments into a normalized dict."""
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str):
        stripped = _unwrap_tool_arg_str(raw)
        if stripped.startswith("{"):
            with suppress(json.JSONDecodeError):
                loaded = json.loads(stripped)
                if isinstance(loaded, dict):
                    return {str(k): v for k, v in loaded.items()}
    return {}


def coerce_int_arg(args: Mapping[str, object], *keys: str) -> int | None:
    """Return the first integer-convertible argument among candidate keys."""
    for key in keys:
        val = args.get(key)
        if isinstance(val, bool):
            continue
        if isinstance(val, int):
            return val
        if isinstance(val, str):
            unwrapped = _unwrap_tool_arg_str(val)
            if unwrapped.lstrip("-").isdigit():
                return int(unwrapped)
    return None


def record_tool_invocation(
    cursor: TranscriptIncrementalCursor,
    tool_name: str,
    call_id: str,
    *,
    tool_input: object = None,
    current_compactions: int = 0,
) -> None:
    """Classify one tool call into MCP, external-research, read, slice, write, or exec."""
    normalized = tool_name.strip().lower()
    if not normalized:
        return
    cursor.in_turn_preamble = False
    args = coerce_tool_args(tool_input)
    open_label = normalized
    if normalized in ("call_mcp_tool", "mcp_tool"):
        inner_tool = _unwrap_tool_arg_str(args.get("ToolName") or args.get("tool_name")).lower()
        inner_leaf = inner_tool.split("__")[-1].rsplit(".", 1)[-1].rsplit(":", 1)[-1]
        if inner_leaf:
            open_label = f"{normalized}:{inner_leaf}"
    if call_id:
        cursor.open_tools[call_id] = open_label
        if len(cursor.open_tools) > 256:
            oldest = next(iter(cursor.open_tools))
            cursor.open_tools.pop(oldest, None)
    cursor.tool_calls_total += 1
    cursor.turn_tool_calls += 1
    cursor.calls_since_principle_read += 1
    if normalized in ("call_mcp_tool", "mcp_tool"):
        cursor.mcp_calls += 1
        inner_tool = _unwrap_tool_arg_str(args.get("ToolName") or args.get("tool_name")).lower()
        inner_leaf = inner_tool.split("__")[-1].rsplit(".", 1)[-1].rsplit(":", 1)[-1]
        _ = coerce_tool_args(
            args.get("Arguments") if "Arguments" in args else args.get("arguments")
        )
        if inner_leaf in EXTERNAL_RESEARCH_TOOL_TOKENS:
            cursor.external_research_calls += 1
        return
    mcp_leaf = normalized.split("__")[-1].rsplit(".", 1)[-1].rsplit(":", 1)[-1]
    if normalized.startswith(("mcp__", "mcp_", "forersi:", "forersi/", "submit_")):
        cursor.mcp_calls += 1
        if mcp_leaf in EXTERNAL_RESEARCH_TOOL_TOKENS:
            cursor.external_research_calls += 1
        return
    leaf = normalized.rsplit(".", 1)[-1].rsplit(":", 1)[-1]
    if leaf in EXTERNAL_RESEARCH_TOOL_TOKENS:
        cursor.external_research_calls += 1
    elif leaf in EXEC_TOOL_TOKENS:
        cursor.exec_calls += 1
        cursor.turn_exec_calls += 1
        cursor.writes_since_last_exec = 0
        cmd = " ".join(
            _unwrap_tool_arg_str(args.get(k))
            for k in ("command", "cmd", "CommandLine", "script")
            if args.get(k)
        )
        if cmd and EXTERNAL_FETCH_CMD_RE.search(cmd):
            cursor.external_fetch_commands += 1
        if (
            cmd
            and VISUAL_ASSET_RE.search(cmd)
            and any(
                tok in cmd.lower()
                for tok in (
                    "savefig",
                    "write_image",
                    "matplotlib",
                    "render",
                    ".png",
                    ".pdf",
                    ".svg",
                )
            )
        ):
            cursor.visual_assets_generated += 1
    elif leaf in WRITE_TOOL_TOKENS:
        cursor.write_calls += 1
        cursor.turn_write_calls += 1
        cursor.writes_since_last_exec += 1
        target_path = _unwrap_tool_arg_str(
            args.get("Path")
            or args.get("path")
            or args.get("file_path")
            or args.get("TargetFile")
            or ""
        )
        if target_path and VISUAL_ASSET_RE.search(target_path):
            cursor.visual_assets_generated += 1
    elif leaf in READ_TOOL_TOKENS:
        cursor.read_calls += 1
        cursor.turn_read_calls += 1
        target_path = _unwrap_tool_arg_str(
            args.get("Path")
            or args.get("path")
            or args.get("file_path")
            or args.get("AbsolutePath")
            or ""
        )
        lower_path = target_path.replace("\\", "/").lower()
        if lower_path and any(tok in lower_path for tok in PRINCIPLE_REANCHOR_TOKENS):
            cursor.principle_read_count += 1
            cursor.calls_since_principle_read = 0
            cursor.last_principle_read_compaction = max(0, int(current_compactions))
        if target_path and VISUAL_ASSET_RE.search(target_path):
            cursor.visual_asset_reads += 1
        elif leaf in SLICE_READ_TOOL_TOKENS and args:
            start_line = coerce_int_arg(args, "StartLine", "start_line", "offset", "StartOffset")
            end_line = coerce_int_arg(args, "EndLine", "end_line")
            limit = coerce_int_arg(args, "limit", "lines")
            span: int | None = None
            if start_line is not None and end_line is not None and end_line >= start_line:
                span = end_line - start_line + 1
            elif limit is not None and limit > 0:
                span = limit
            if span is not None:
                cursor.file_slice_reads += 1
                cursor.turn_file_slice_reads += 1
                if span <= 120:
                    cursor.micro_slice_reads += 1
                    cursor.turn_micro_slice_reads += 1


def record_tool_outcome(
    cursor: TranscriptIncrementalCursor,
    *,
    tool_name: str,
    is_error: bool,
    detail: str,
) -> None:
    """Update consecutive and repeated-signature error streaks from one tool result."""
    if not is_error:
        cursor.consecutive_tool_error_streak = 0
        cursor.repeated_error_signature_streak = 0
        cursor.last_error_signature = ""
        return
    cursor.tool_error_count += 1
    cursor.consecutive_tool_error_streak += 1
    head = " ".join(detail.split())[:64]
    signature = f"{tool_name.lower()}:{head}"
    if signature == cursor.last_error_signature:
        cursor.repeated_error_signature_streak += 1
    else:
        cursor.last_error_signature = signature
        cursor.repeated_error_signature_streak = 1


def extract_text_preview(raw: object) -> str:
    """Extract a short diagnostic prefix from string, list, or dict tool-result payloads."""
    if isinstance(raw, str):
        return raw[:240]
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, Mapping) and isinstance(txt := item.get("text"), str):
                return txt[:240]
            if isinstance(item, str):
                return item[:240]
    if isinstance(raw, Mapping):
        for key in ("error", "stderr", "text", "output", "message"):
            if isinstance(val := raw.get(key), str) and val:
                return val[:240]
    return ""


def read_agent_state_rows(session_dir: Path) -> list[dict[str, object]]:
    """Read `runtime/agent_states.json` member entries without mutating disk."""
    states_file = session_dir / "runtime" / "agent_states.json"
    if not states_file.is_file():
        return []
    rows: list[dict[str, object]] = []
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        payload = json.loads(states_file.read_text(encoding="utf-8"))
        members = payload.get("members") if isinstance(payload, dict) else None
        if isinstance(members, list):
            for entry in members:
                if not isinstance(entry, dict):
                    continue
                wg = str(entry.get("workgroup") or "").strip()
                ag = str(entry.get("agent") or "").strip()
                if wg and ag:
                    rows.append(
                        {
                            "member": f"{wg}/{ag}",
                            "role": entry.get("role"),
                            "specialty": entry.get("specialty"),
                            "skills": entry.get("skills") or [],
                            "state": entry.get("state"),
                            "step": entry.get("step"),
                            "turn_started_at_seconds": entry.get("turn_started_at_seconds"),
                            "item_ids": entry.get("item_ids") or [],
                            "transcript_path": entry.get("transcript_path"),
                        }
                    )
    return rows


def _is_live_pid(raw_pid: object) -> bool:
    """Return `True` when `raw_pid` is a positive OS process ID alive right now."""
    if isinstance(raw_pid, bool) or not isinstance(raw_pid, int) or raw_pid <= 0:
        return False
    with suppress(OSError, ValueError):
        return psutil.pid_exists(raw_pid)
    return False


@dataclass(frozen=True, slots=True)
class _RawOwnerLease:
    """Raw hardware lease state read from `agent_states.json` or `checkpoint.json`."""

    units: tuple[str, ...]
    has_pid: bool
    pid_alive: bool
    interrupted: bool


def _cursor_has_open_exec_tool(cursor: TranscriptIncrementalCursor | None) -> bool:
    """Return `True` when `cursor` has an in-flight foreground shell/command call awaiting result."""
    if cursor is None or not cursor.open_tools:
        return False
    for open_name in cursor.open_tools.values():
        leaf = open_name.rsplit(".", 1)[-1].rsplit(":", 1)[-1]
        if leaf in EXEC_TOOL_TOKENS:
            return True
    return False


def _classify_owner_leased_units(
    leases: Sequence[_RawOwnerLease],
    *,
    has_open_exec: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split leased units into `(running, idle)`, treating `pid=None` with an open foreground exec as running."""
    running_list: list[str] = []
    idle_list: list[str] = []
    for lease in leases:
        is_running = not lease.interrupted and (lease.pid_alive if lease.has_pid else has_open_exec)
        target = running_list if is_running else idle_list
        for unit in lease.units:
            if unit not in target:
                target.append(unit)
    return tuple(running_list), tuple(idle_list)


def _read_live_leases_by_owner(
    session_dir: Path,
) -> dict[str, tuple[_RawOwnerLease, ...]]:
    """Map owner identity to raw hardware leases from `agent_states.json` or `checkpoint.json`."""
    raw_leases: list[Mapping[str, object]] = []
    states_file = session_dir / "runtime" / "agent_states.json"
    if states_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            payload = json.loads(states_file.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping) and isinstance(
                hl := payload.get("hardware_leases"), list
            ):
                raw_leases = [row for row in hl if isinstance(row, Mapping)]
    if not raw_leases:
        ckpt_file = session_dir / "runtime" / "workflow" / "checkpoint.json"
        if ckpt_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                ckpt = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if isinstance(ckpt, Mapping) and isinstance(
                    ir := ckpt.get("interrupted_runs"), Mapping
                ):
                    raw_leases = [row for row in ir.values() if isinstance(row, Mapping)]

    grouped: dict[str, list[_RawOwnerLease]] = {}
    for row in raw_leases:
        owner = str(row.get("owner") or "").strip()
        raw_units = row.get("units")
        units = (
            tuple(str(u).strip() for u in raw_units if str(u).strip())
            if isinstance(raw_units, list | tuple)
            else ()
        )
        if not owner or not units:
            continue
        pid = row.get("pid")
        has_pid = pid is not None and not isinstance(pid, bool)
        pid_alive = _is_live_pid(pid) if has_pid else bool(row.get("pid_running"))
        lease_obj = _RawOwnerLease(
            units=units,
            has_pid=has_pid,
            pid_alive=pid_alive,
            interrupted=bool(row.get("interrupted")),
        )
        for key in {owner, owner.rsplit("/", 1)[-1]}:
            grouped.setdefault(key, []).append(lease_obj)
    return {key: tuple(entries) for key, entries in grouped.items()}


def read_pool_items_safe(session_dir: Path) -> list[ExplorationItem]:
    """Read `ExplorationPool` items read-only when `lineage.sqlite3` exists."""
    db_path = session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    if not db_path.is_file():
        return []
    with suppress(OSError, sqlite3.Error, ValueError):
        return ExplorationPool(session_dir, read_only=True).list()
    return []


def resolve_live_transcript_path(
    session_dir: Path,
    member_name: str,
    reported_path: object,
) -> Path | None:
    """Resolve the active on-disk JSONL transcript file for `member_name`."""
    if isinstance(reported_path, str) and reported_path.strip():
        candidate = Path(reported_path.strip())
        if candidate.is_file():
            return candidate
    if "/" in member_name:
        workgroup_name, agent_name = member_name.split("/", 1)
        files = list_saved_member_transcript_files(session_dir, workgroup_name, agent_name)
        if files:
            return files[-1]
    return None


def resolve_bound_workspace_path(
    item_ids: Sequence[str],
    items_by_id: Mapping[str, ExplorationItem],
) -> Path | None:
    """Resolve the first existing Git workspace directory bound to `item_ids`."""
    for item_id in item_ids:
        item = items_by_id.get(item_id)
        if item is not None and item.code_workspace_path:
            candidate = Path(item.code_workspace_path)
            if candidate.is_dir():
                return candidate
    return None
