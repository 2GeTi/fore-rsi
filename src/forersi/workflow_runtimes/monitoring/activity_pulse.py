# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-LLM incremental in-flight transcript pulse and `mtime`-gated workspace diff telemetry.

Reuses `usage_store.stat_sig` and incremental JSONL `seek()` offsets so supervising workflows
(`sidecar-watchdog`, `rsi-default`) observe live mid-turn tool velocity, narrow structured file
slice reads, silent `0`-prose tool streaks, genuine `cache/` & `shared/` & mounted `SKILL.md`
reads/executions, error streaks, intra-turn compactions, token/USD spend, and `git diff --numstat`
changes without waiting for turn settlement.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from forersi.agent_runtimes.usage.saved_transcript import (
    encode_member_stem,
    list_saved_member_transcript_files,
)
from forersi.agent_runtimes.usage.store import MemberUsage, stat_sig
from forersi.agent_runtimes.usage.summary import collect_session_usage
from forersi.config import WorkflowConfig
from forersi.utils.process import is_pid_alive
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.workspaces.change_summary import collect_git_ref_file_deltas

__all__ = [
    "InFlightPulseMonitor",
    "InFlightWakeCriteria",
    "MemberInFlightPulse",
    "TranscriptIncrementalCursor",
    "count_member_tool_breakdown",
    "count_member_tool_calls",
    "is_live_pid",
    "load_agent_states_payload",
    "read_agent_state_rows",
    "read_pool_items_safe",
    "resolve_live_transcript_path",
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
    {"websearch", "webfetch", "search_web", "web_search", "web_fetch", "fetch_url"}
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
    {"bash", "shell", "run_command", "exec_command", "terminal", "execute"}
)
SLICE_READ_TOOL_TOKENS = frozenset({"read", "read_file", "view", "view_file"})
_DIR_PROBE_TOOL_TOKENS = frozenset({"ls", "list_dir", "find", "find_by_name", "glob", "tree"})
_SHELL_SEGMENT_SPLIT_RE = re.compile(r"(?:&&|\|\||[;|\n])")
_SHELL_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SHELL_WRAPPER_VERBS = frozenset({"env", "nice", "nohup", "command", "sudo", "time"})
_SHELL_NON_READ_VERBS = frozenset(
    {
        "ls",
        "ll",
        "la",
        "dir",
        "find",
        "tree",
        "stat",
        "du",
        "wc",
        "file",
        "test",
        "[",
        "mkdir",
        "rmdir",
        "rm",
        "mv",
        "cp",
        "touch",
        "chmod",
        "chown",
        "ln",
        "readlink",
        "realpath",
        "basename",
        "dirname",
        "echo",
        "printf",
        "pwd",
        "cd",
    }
)
_STEP_IMPLEMENT_RE = re.compile(
    r"^\s*Implement and probe item\s+`?#([A-Za-z0-9._-]+)`?", re.IGNORECASE | re.MULTILINE
)
_STEP_CONCLUDE_RE = re.compile(
    r"^\s*(?:Conclude|Reconcile)\b[^.\n]{0,80}`?#([A-Za-z0-9._-]+)`?",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_SLOT_REGISTER_RE = re.compile(
    r"^-\s+Slot #\d+:\s*step=`([^`]+)`,\s*active_node=`([^`]+)`",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_SELECT_RE = re.compile(
    r"^\s*Select our next exploration direction\b", re.MULTILINE
)
_STEP_STUDY_RE = re.compile(r"^\s*Primary study round\s+(\d+)\b", re.MULTILINE)
_STEP_PREPARE_BASE_RE = re.compile(
    r"^\s*(?:Set up unmodified baseline checkout|Attached `--reference` session\(s\) are available|Feedback to address on `#0` setup:|Prepare baseline|Adopt verified `--reference`|Register `#0` baseline)(?!\w)",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_EXP_ENV_RE = re.compile(
    r"^\s*(?:Initial environment bring-up for|Bounded `AWAIT_QUEUE` idle window|The 0-token deterministic evaluation runner paused|Handle host, dependency, or shared-harness requests)",
    re.MULTILINE,
)
_STEP_EXP_MEASURE_ONE_RE = re.compile(
    r"^\s*Measure assigned item\s+`?#([A-Za-z0-9._-]+)`?", re.IGNORECASE | re.MULTILINE
)
_STEP_EXP_ASSIGNED_ITEM_RE = re.compile(
    r"^###\s+Assigned Item\s+`?#([A-Za-z0-9._-]+)`?", re.IGNORECASE | re.MULTILINE
)
_STEP_EXP_TRIAGE_RE = re.compile(
    r"^\s*(?:Triage, claim, and launch from the pending queue|Measure \d+ assigned item(?:\(s\)|s)|Claim queued|Run experiment)(?!\w)",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_EXP_CHECK_RE = re.compile(
    r"^\s*(?:Check due background experiment\(s\)|Monitor detached|Check active experiment)(?!\w)",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_EXP_ITEM_ELAPSED_RE = re.compile(
    r"^-\s+Item\s+`?#([A-Za-z0-9._-]+)`?[^\n]*?\belapsed\s+(\d+)s\b",
    re.IGNORECASE | re.MULTILINE,
)
_STEP_WATCHDOG_RE = re.compile(r"^-\s+Check-in `#\d+`", re.MULTILINE)
_REPO_ROOT_SUBDIRS = frozenset(
    {
        "src",
        "lib",
        "tests",
        "test",
        "docs",
        "doc",
        "scripts",
        "examples",
        "benchmarks",
        "python",
        "csrc",
        "include",
        "pkg",
        "cmd",
        "app",
        "config",
        "configs",
        "data",
        "tools",
        "utils",
        "core",
        "eval",
        "models",
        "modules",
        "packages",
        "crates",
        "internal",
        "third_party",
        "bench",
        "kernels",
        "assets",
    }
)
EXTERNAL_FETCH_CMD_RE = re.compile(
    r"(?:git\s+clone\b|curl\s+|wget\s+|gh\s+repo\b|gh\s+search\b|arxiv\.org|huggingface\.co|api\.openalex\.org)",
    re.IGNORECASE,
)
VISUAL_ASSET_RE = re.compile(r"\.(?:png|jpe?g|svg|pdf)\b", re.IGNORECASE)
PRINCIPLE_REANCHOR_TOKENS = (
    "workflow_runtimes/standards/",
    "operator_intent.md",
    "code-style.md",
    "code-review.md",
    "eval_and_velocity.md",
    "oversight_and_hygiene.md",
    "blind_review.md",
)
EXIT_CODE_RE = re.compile(r"(?:exit[ _-]?code|returncode)\s*[:=]\s*(-?\d+)", re.IGNORECASE)
_VISUAL_GENERATION_TOKENS = (
    "savefig",
    "write_image",
    "matplotlib",
    "render",
    "screenshot",
    "capture",
    "cairosvg",
    "playwright",
    "gnuplot",
    "ffmpeg",
)
_CACHE_PATH_RE = re.compile(
    r"(?:^|[/\\'\s\"=])cache/(literature|repos)/([A-Za-z0-9_.-]+)(?:/([^\s'\"`;&|><)]+))?",
)
_SKILL_PATH_RE = re.compile(
    r"(?:^|[/\\'\s\"=])skills/(?:skills/)?([A-Za-z0-9_.-]+)(?:/([^\s'\"`;&|><)]+))?",
)
_SHARED_PATH_RE = re.compile(
    r"(?:^|[/\\'\s\"=])shared/([A-Za-z0-9_./-]+\.[A-Za-z0-9_]+)",
)
_KNOWLEDGE_PATH_RE = re.compile(
    r"(?:^|([A-Za-z0-9_.-]+/))knowledge/([a-z0-9][a-z0-9_-]*)/([a-z0-9][a-z0-9_.-]*)(?:/([A-Za-z0-9_./-]+))?",
)
_KNOWLEDGE_SKIP_PREFIXES = frozenset(
    {"sidecar/", "workflows/", "templates/", "ui/", "tests/", "forersi/"}
)
_KNOWLEDGE_SKIP_FILENAMES = frozenset({"index.md", "readme.md", "readme_zh.md"})
_KNOWLEDGE_SHELL_SKIP_RE = re.compile(
    r"\b(?:ls|find|tree|mkdir|rm\s+-rf?\b|rm\b|mv\b|cp\b)\b",
    re.IGNORECASE,
)
_CACHE_DOWNLOAD_WRITE_RE = re.compile(
    r"\b(?:git\s+clone|curl\b.*?\s-(?:o|O)|wget\b|mkdir\b|rm\s+-rf?\b|mv\b|cp\b)",
    re.IGNORECASE,
)
_ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")
_GITHUB_REPO_URL_RE = re.compile(
    r"github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)
_IGNORED_SHARED_READ_RELS = frozenset({"operator_intent.md"})
_NON_PROSE_BLOCK_TYPES = frozenset(
    {
        "thinking",
        "redacted_thinking",
        "tool_use",
        "server_tool_use",
        "toolCall",
        "tool_result",
        "mcp_tool_result",
        "toolResult",
        "function_call",
        "function_call_output",
    }
)
_MAX_TRACKED_EVIDENCE_ITEMS = 32
_PASSIVE_CHURN_EXEMPT_STEPS = frozenset({"await_experiment", "check_experiments", "blind_check"})
_READ_ONLY_WORKSPACE_ROLES = frozenset(
    {"experimenter", "checker", "watchdog", "auditor", "knowledge"}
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
    mounted_knowledge: tuple[str, ...] = ()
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
    silent_tool_steps: int = 0
    silent_tool_step_streak: int = 0
    cache_sources_read: tuple[str, ...] = ()
    knowledge_articles_read: tuple[str, ...] = ()
    shared_artifacts_read: tuple[str, ...] = ()
    mounted_skills_read: tuple[str, ...] = ()
    diagnostic_commands_run: tuple[str, ...] = ()
    fetched_external_tokens: tuple[str, ...] = ()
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
        data = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}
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
    step_churn_tool_calls: int = 64
    max_turn_micro_slice_reads: int = 16
    min_idle_lease_turn_calls: int = 14
    min_idle_lease_micro_slice_reads: int = 10


@dataclass(slots=True)
class TranscriptIncrementalCursor:
    """Per-file incremental `seek()` cursor with decoupled current-turn and cumulative counters."""

    inode: int = 0
    mtime_ns: int = 0
    offset: int = 0
    file_size: int = 0
    turn_index: int = 0
    in_turn_preamble: bool = False
    has_seen_step_prompt: bool = False
    active_step_signature: str = ""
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
    silent_tool_steps: int = 0
    silent_tool_step_streak: int = 0
    step_had_visible_prose: bool = False
    step_had_tool_call: bool = False
    cache_sources_read: tuple[str, ...] = ()
    knowledge_articles_read: tuple[str, ...] = ()
    shared_artifacts_read: tuple[str, ...] = ()
    mounted_skills_read: tuple[str, ...] = ()
    diagnostic_commands_run: tuple[str, ...] = ()
    fetched_external_tokens: tuple[str, ...] = ()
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
    seen_tool_call_ids: OrderedDict[str, None] = field(default_factory=OrderedDict)


@dataclass(slots=True)
class _NodeTurnCarryState:
    """Cumulative per-`(item_ids, step)` tool-call offset preserved across restarts and rotations."""

    scope_key: tuple[tuple[str, ...], str]
    last_tx_path: str = ""
    offset_tool_calls: int = 0
    offset_read_calls: int = 0
    offset_write_calls: int = 0
    offset_exec_calls: int = 0
    offset_file_slice_reads: int = 0
    offset_micro_slice_reads: int = 0
    last_cur_tool_calls: int = 0
    last_cur_read_calls: int = 0
    last_cur_write_calls: int = 0
    last_cur_exec_calls: int = 0
    last_cur_file_slice_reads: int = 0
    last_cur_micro_slice_reads: int = 0


@dataclass(slots=True)
class MemberWakeWatermark:
    """Per-member wakeup progression watermarks preventing repeated wakeups on unchanged state."""

    transcript_path: str = ""
    compaction_events: int = 0
    alerted_compaction_count: int = 0
    error_streak_watermark: int = 0
    unprobed_writes_watermark: int = 0
    turn_anchor: tuple[str, tuple[str, ...]] = ("", ())
    last_turn_tool_calls: int = 0
    turn_churn_watermark: int = 0
    turn_micro_slice_watermark: int = 0
    idle_lease_calls_watermark: int = 0
    idle_lease_slices_watermark: int = 0

    def reset_turn_watermarks(self, turn_anchor: tuple[str, tuple[str, ...]]) -> None:
        """Reset single-turn tool-churn and idle-lease watermarks on a new step or node."""
        self.turn_anchor = turn_anchor
        self.turn_churn_watermark = 0
        self.turn_micro_slice_watermark = 0
        self.idle_lease_calls_watermark = 0
        self.idle_lease_slices_watermark = 0


def _advance_stride_watermark(value: int, watermark: int, stride: int) -> int | None:
    """Return the stepped watermark multiple when `value` crosses the next `stride` target."""
    if stride <= 0:
        return None
    target = watermark + stride if watermark > 0 else stride
    return (value // stride) * stride if value >= target else None


def _is_coordinator_member(role_name: str, member_name: str) -> bool:
    """Return `True` when `(role_name, member_name)` identifies a `Coordinator` seat."""
    return (
        role_name.lower() == "coordinator"
        or member_name == "global/coordinator"
        or member_name.endswith("/coordinator")
    )


def _dedup_str_tuple(raw: object) -> tuple[str, ...]:
    """Coerce a JSON list/tuple of string tags into a deduplicated non-empty tuple."""
    if not isinstance(raw, list | tuple):
        return ()
    return tuple(dict.fromkeys(str(item).strip() for item in raw if str(item).strip()))


def _pulse_turn_anchor(pulse: MemberInFlightPulse) -> tuple[str, tuple[str, ...]]:
    """Build the restart-stable `(step, item_ids)` identity tuple for a worker turn."""
    return ((pulse.step or "").strip().lower(), pulse.item_ids)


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
        self.wake_watermarks: OrderedDict[tuple[str, str], MemberWakeWatermark] = OrderedDict()
        self._node_turn_carry: OrderedDict[tuple[str, str], _NodeTurnCarryState] = OrderedDict()

    def _resolve_cumulative_turn_counts(
        self,
        *,
        session_root: Path,
        member_name: str,
        step: str | None,
        item_ids: tuple[str, ...],
        tx_path: Path | None,
        cur: TranscriptIncrementalCursor,
        current_compactions: int,
    ) -> tuple[int, int, int, int, int, int]:
        """Compute node-cumulative `(turn_calls, reads, writes, execs, slices, micro_slices)` across restarts and rotations."""
        base_totals = (
            cur.turn_tool_calls,
            cur.turn_read_calls,
            cur.turn_write_calls,
            cur.turn_exec_calls,
            cur.turn_file_slice_reads,
            cur.turn_micro_slice_reads,
        )
        step_key = (step or "").strip().lower()
        scope_key = (item_ids, step_key)
        tx_str = str(tx_path) if tx_path is not None else ""
        carry_key = (str(session_root), member_name)

        with self.lock:
            existing = self._node_turn_carry.get(carry_key)
            need_archive_scan = existing is None or existing.scope_key != scope_key

        # Across host restarts on a rotated transcript, recover matching trailing counts from
        # prior saved transcripts only on cold start or scope change (never on hot 0.4s polls).
        archived_carry = (0, 0, 0, 0, 0, 0)
        if (
            need_archive_scan
            and "/" in member_name
            and tx_path is not None
            and (item_ids or cur.active_step_signature)
        ):
            wg, ag = member_name.split("/", 1)
            saved_files = list_saved_member_transcript_files(session_root, wg, ag)
            resolved_cur = tx_path.resolve()
            prior_files = [p for p in saved_files if p.resolve() != resolved_cur]
            target_sig = cur.active_step_signature
            if not target_sig and item_ids and step_key:
                target_sig = f"{step_key}:#{item_ids[0]}"
            if prior_files and target_sig:
                c0 = c1 = c2 = c3 = c4 = c5 = 0
                for prev_path in reversed(prior_files[-4:]):
                    prev_cur = self.advance_transcript_cursor(
                        prev_path,
                        current_compactions=current_compactions,
                    )
                    if prev_cur.active_step_signature == target_sig:
                        c0 += prev_cur.turn_tool_calls
                        c1 += prev_cur.turn_read_calls
                        c2 += prev_cur.turn_write_calls
                        c3 += prev_cur.turn_exec_calls
                        c4 += prev_cur.turn_file_slice_reads
                        c5 += prev_cur.turn_micro_slice_reads
                    else:
                        break
                archived_carry = (c0, c1, c2, c3, c4, c5)

        with self.lock:
            carry = self._node_turn_carry.get(carry_key)
            if carry is None or carry.scope_key != scope_key:
                carry = _NodeTurnCarryState(
                    scope_key=scope_key,
                    last_tx_path=tx_str,
                    offset_tool_calls=archived_carry[0],
                    offset_read_calls=archived_carry[1],
                    offset_write_calls=archived_carry[2],
                    offset_exec_calls=archived_carry[3],
                    offset_file_slice_reads=archived_carry[4],
                    offset_micro_slice_reads=archived_carry[5],
                    last_cur_tool_calls=base_totals[0],
                    last_cur_read_calls=base_totals[1],
                    last_cur_write_calls=base_totals[2],
                    last_cur_exec_calls=base_totals[3],
                    last_cur_file_slice_reads=base_totals[4],
                    last_cur_micro_slice_reads=base_totals[5],
                )
                self._node_turn_carry[carry_key] = carry
            else:
                rotated_or_reset = (
                    (bool(tx_str) and bool(carry.last_tx_path) and tx_str != carry.last_tx_path)
                    or base_totals[0] < carry.last_cur_tool_calls
                )
                if rotated_or_reset:
                    carry.offset_tool_calls += carry.last_cur_tool_calls
                    carry.offset_read_calls += carry.last_cur_read_calls
                    carry.offset_write_calls += carry.last_cur_write_calls
                    carry.offset_exec_calls += carry.last_cur_exec_calls
                    carry.offset_file_slice_reads += carry.last_cur_file_slice_reads
                    carry.offset_micro_slice_reads += carry.last_cur_micro_slice_reads
                carry.last_tx_path = tx_str or carry.last_tx_path
                carry.last_cur_tool_calls = base_totals[0]
                carry.last_cur_read_calls = base_totals[1]
                carry.last_cur_write_calls = base_totals[2]
                carry.last_cur_exec_calls = base_totals[3]
                carry.last_cur_file_slice_reads = base_totals[4]
                carry.last_cur_micro_slice_reads = base_totals[5]
            self._node_turn_carry.move_to_end(carry_key)
            while len(self._node_turn_carry) > self.MAX_CACHED_CURSORS:
                self._node_turn_carry.popitem(last=False)
            return (
                carry.offset_tool_calls + base_totals[0],
                carry.offset_read_calls + base_totals[1],
                carry.offset_write_calls + base_totals[2],
                carry.offset_exec_calls + base_totals[3],
                carry.offset_file_slice_reads + base_totals[4],
                carry.offset_micro_slice_reads + base_totals[5],
            )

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

        states_payload = load_agent_states_payload(resolved_session)
        agent_rows = (
            list(live_agents)
            if live_agents is not None
            else _extract_agent_state_rows(states_payload)
        )
        active_rows = [
            row for row in agent_rows if str(row.get("state") or "") in ("running", "queued")
        ]
        if not active_rows:
            return ()

        leases_by_owner = _read_live_leases_by_owner(
            resolved_session, states_payload=states_payload
        )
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
            raw_ts = row.get("turn_started_at_seconds")
            turn_started = (
                float(raw_ts)
                if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool)
                else None
            )
            item_ids = _dedup_str_tuple(row.get("item_ids"))
            raw_spec = row.get("specialty")
            specialty = raw_spec.strip() if isinstance(raw_spec, str) and raw_spec.strip() else None
            raw_role = str(row["role"]).strip() if row.get("role") else None
            member_usage = members_by_name.get(member_name)
            prompt_trace = member_usage.active_prompt_trace if member_usage is not None else None
            compactions_now = prompt_trace.compaction_events if prompt_trace is not None else 0

            tx_path = resolve_live_transcript_path(
                resolved_session, member_name, row.get("transcript_path")
            )
            cur = (
                self.advance_transcript_cursor(tx_path, current_compactions=compactions_now)
                if tx_path is not None
                else TranscriptIncrementalCursor()
            )
            owner_leases = leases_by_owner.get(
                member_name, leases_by_owner.get(member_name.rsplit("/", 1)[-1], ())
            )
            run_u, idle_u = _classify_owner_leased_units(
                owner_leases, has_open_exec=_cursor_has_open_exec_tool(cur)
            )
            ws_path = (
                None
                if (raw_role and raw_role.lower() in _READ_ONLY_WORKSPACE_ROLES)
                else resolve_bound_workspace_path(item_ids, items_by_id)
            )
            f_chg, add_l, del_l, untr_f = (
                self.sample_workspace_diff(
                    ws_path, write_calls=cur.write_calls, exec_calls=cur.exec_calls
                )
                if ws_path is not None
                else (0, 0, 0, 0)
            )
            comp_since_read = (
                max(0, compactions_now - cur.last_principle_read_compaction)
                if cur.last_principle_read_compaction >= 0
                else compactions_now
            )
            (
                eff_turn_calls,
                eff_turn_reads,
                eff_turn_writes,
                eff_turn_execs,
                eff_turn_slices,
                eff_turn_micro_slices,
            ) = self._resolve_cumulative_turn_counts(
                session_root=resolved_session,
                member_name=member_name,
                step=str(row["step"]) if row.get("step") else None,
                item_ids=item_ids,
                tx_path=tx_path,
                cur=cur,
                current_compactions=compactions_now,
            )
            pulses.append(
                MemberInFlightPulse(
                    member=member_name,
                    role=raw_role,
                    specialty=specialty,
                    mounted_skills=_dedup_str_tuple(row.get("skills")),
                    mounted_knowledge=_dedup_str_tuple(row.get("knowledge")),
                    state=str(row.get("state") or "running"),
                    step=str(row["step"]) if row.get("step") else None,
                    turn_started_at_seconds=turn_started,
                    item_ids=item_ids,
                    transcript_path=str(tx_path) if tx_path is not None else None,
                    transcript_bytes=cur.file_size,
                    active_tokens=member_usage.usage.total_tokens
                    if member_usage is not None
                    else 0,
                    active_cost_usd=member_usage.usage.cost_usd
                    if member_usage is not None
                    else 0.0,
                    latest_prompt_tokens=(
                        prompt_trace.latest_prompt_tokens if prompt_trace is not None else 0
                    ),
                    compaction_events=compactions_now,
                    call_count=prompt_trace.call_count if prompt_trace is not None else 0,
                    turn_tool_calls=eff_turn_calls,
                    turn_read_calls=eff_turn_reads,
                    turn_write_calls=eff_turn_writes,
                    turn_exec_calls=eff_turn_execs,
                    turn_file_slice_reads=eff_turn_slices,
                    turn_micro_slice_reads=eff_turn_micro_slices,
                    tool_calls_total=cur.tool_calls_total,
                    read_calls=cur.read_calls,
                    write_calls=cur.write_calls,
                    exec_calls=cur.exec_calls,
                    mcp_calls=cur.mcp_calls,
                    external_research_calls=cur.external_research_calls,
                    external_fetch_commands=cur.external_fetch_commands,
                    file_slice_reads=cur.file_slice_reads,
                    micro_slice_reads=cur.micro_slice_reads,
                    silent_tool_steps=cur.silent_tool_steps,
                    silent_tool_step_streak=cur.silent_tool_step_streak,
                    cache_sources_read=cur.cache_sources_read,
                    knowledge_articles_read=cur.knowledge_articles_read,
                    shared_artifacts_read=cur.shared_artifacts_read,
                    mounted_skills_read=cur.mounted_skills_read,
                    diagnostic_commands_run=cur.diagnostic_commands_run,
                    fetched_external_tokens=cur.fetched_external_tokens,
                    leased_units=tuple(dict.fromkeys((*run_u, *idle_u))),
                    running_leased_units=run_u,
                    idle_leased_units=idle_u,
                    visual_assets_generated=cur.visual_assets_generated,
                    visual_asset_reads=cur.visual_asset_reads,
                    principle_read_count=cur.principle_read_count,
                    calls_since_principle_read=cur.calls_since_principle_read,
                    compactions_since_principle_read=comp_since_read,
                    tool_error_count=cur.tool_error_count,
                    consecutive_tool_error_streak=cur.consecutive_tool_error_streak,
                    repeated_error_signature_streak=cur.repeated_error_signature_streak,
                    writes_since_last_exec=cur.writes_since_last_exec,
                    workspace_path=str(ws_path) if ws_path is not None else None,
                    workspace_files_changed=f_chg,
                    workspace_added_lines=add_l,
                    workspace_deleted_lines=del_l,
                    workspace_untracked_files=untr_f,
                )
            )
        return tuple(pulses)

    def seed_baseline(
        self,
        session_key: str,
        pulses: Sequence[MemberInFlightPulse],
    ) -> None:
        """Record initial per-member watermarks at the start of a `wait_for_wakeup` window."""
        with self.lock:
            for pulse in pulses:
                key = (session_key, pulse.member)
                tx = pulse.transcript_path or ""
                anchor = _pulse_turn_anchor(pulse)
                prior = self.wake_watermarks.get(key)
                same_tx = prior is not None and prior.transcript_path == tx
                wm = MemberWakeWatermark(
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
                    turn_anchor=anchor,
                    last_turn_tool_calls=pulse.turn_tool_calls,
                )
                if (
                    prior is not None
                    and prior.turn_anchor == anchor
                    and pulse.turn_tool_calls >= prior.last_turn_tool_calls
                ):
                    wm.turn_churn_watermark = prior.turn_churn_watermark
                    wm.turn_micro_slice_watermark = prior.turn_micro_slice_watermark
                    wm.idle_lease_calls_watermark = prior.idle_lease_calls_watermark
                    wm.idle_lease_slices_watermark = prior.idle_lease_slices_watermark
                self.wake_watermarks[key] = wm
                self.wake_watermarks.move_to_end(key)
                while len(self.wake_watermarks) > self.MAX_CACHED_CURSORS:
                    self.wake_watermarks.popitem(last=False)

    def evaluate_wakeup_signals(
        self,
        session_key: str,
        pulses: Sequence[MemberInFlightPulse],
        *,
        criteria: InFlightWakeCriteria | None = None,
        exempt_edit_roles: frozenset[str] | set[str] = frozenset(),
        suppress_routine_members: frozenset[str] | set[str] = frozenset(),
        idle_eval_units: tuple[int, int] = (0, 0),
    ) -> list[str]:
        """Return watermark-debounced mid-turn supervisor wakeup reasons for `pulses`."""
        signals: list[str] = []
        crit = criteria or self.criteria
        free_u, total_u = idle_eval_units
        all_eval_units_idle = total_u > 0 and free_u >= total_u
        with self.lock:
            for pulse in pulses:
                key = (session_key, pulse.member)
                wm = self.wake_watermarks.get(key)
                tx_key = pulse.transcript_path or ""
                anchor = _pulse_turn_anchor(pulse)
                step_key = anchor[0]
                if wm is None:
                    wm = self.wake_watermarks[key] = MemberWakeWatermark(
                        transcript_path=tx_key, turn_anchor=anchor
                    )
                else:
                    if wm.transcript_path != tx_key:
                        wm.transcript_path = tx_key
                        wm.compaction_events = 0
                        wm.alerted_compaction_count = 0
                        wm.error_streak_watermark = 0
                        wm.unprobed_writes_watermark = 0
                    if wm.turn_anchor != anchor:
                        wm.reset_turn_watermarks(anchor)
                self.wake_watermarks.move_to_end(key)
                while len(self.wake_watermarks) > self.MAX_CACHED_CURSORS:
                    self.wake_watermarks.popitem(last=False)
                wm.last_turn_tool_calls = max(wm.last_turn_tool_calls, pulse.turn_tool_calls)
                wm.compaction_events = max(wm.compaction_events, pulse.compaction_events)

                suppressed = pulse.member in suppress_routine_members
                role_name = (pulse.role or "").strip()
                is_coord = _is_coordinator_member(role_name, pulse.member)
                is_readonly = role_name.lower() in _READ_ONLY_WORKSPACE_ROLES
                is_exempt = bool(role_name and role_name in exempt_edit_roles)
                streak = max(
                    pulse.consecutive_tool_error_streak,
                    pulse.repeated_error_signature_streak,
                )

                clean_full_block_turn = (
                    pulse.turn_read_calls > 0
                    and pulse.turn_micro_slice_reads == 0
                    and streak == 0
                    and (
                        crit.min_unprobed_writes <= 0
                        or pulse.writes_since_last_exec < crit.min_unprobed_writes
                    )
                )
                is_explorer_active_step = role_name == "Explorer" and step_key in (
                    "select_direction",
                    "implement_and_probe",
                )
                idle_eval_explorer_grind = all_eval_units_idle and is_explorer_active_step
                if crit.step_churn_tool_calls <= 0:
                    effective_churn_stride = 0
                elif idle_eval_explorer_grind and (
                    pulse.turn_micro_slice_reads > 0 or pulse.turn_exec_calls == 0
                ):
                    effective_churn_stride = max(1, crit.step_churn_tool_calls // 2)
                elif idle_eval_explorer_grind:
                    effective_churn_stride = max(1, round(crit.step_churn_tool_calls * 0.65))
                elif clean_full_block_turn:
                    effective_churn_stride = crit.step_churn_tool_calls * 2
                else:
                    effective_churn_stride = crit.step_churn_tool_calls

                effective_slice_stride = max(0, crit.max_turn_micro_slice_reads)

                if (
                    not suppressed
                    and not is_coord
                    and pulse.compaction_events > wm.alerted_compaction_count
                    and pulse.compaction_events >= 2
                    and (
                        pulse.writes_since_last_exec >= (crit.min_unprobed_writes or 6)
                        or pulse.turn_tool_calls >= (effective_churn_stride or 64)
                    )
                ):
                    wm.alerted_compaction_count = pulse.compaction_events
                    signals.append(
                        f"inflight_multi_compaction_degradation({pulse.member},"
                        f"compactions={pulse.compaction_events},calls={pulse.call_count},"
                        f"prompt_tokens={pulse.latest_prompt_tokens})"
                    )

                if streak == 0:
                    wm.error_streak_watermark = 0
                else:
                    sig_fl = (
                        _HARD_EMERGENCY_REPEATED_SIGNATURE_STREAK
                        if suppressed or crit.min_repeated_error_signature_streak <= 0
                        else min(
                            crit.min_repeated_error_signature_streak,
                            _HARD_EMERGENCY_REPEATED_SIGNATURE_STREAK,
                        )
                    )
                    err_fl = (
                        _HARD_EMERGENCY_ERROR_STREAK
                        if suppressed or crit.min_error_streak <= 0
                        else min(crit.min_error_streak, _HARD_EMERGENCY_ERROR_STREAK)
                    )
                    eff_fl = sig_fl if pulse.repeated_error_signature_streak >= sig_fl else err_fl
                    if streak >= max(eff_fl, wm.error_streak_watermark * 2):
                        wm.error_streak_watermark = streak
                        signals.append(
                            f"inflight_tool_error_streak({pulse.member},streak={streak})"
                        )

                if pulse.writes_since_last_exec == 0 or is_exempt or is_readonly or is_coord:
                    wm.unprobed_writes_watermark = 0
                elif (
                    not suppressed
                    and crit.min_unprobed_writes > 0
                    and pulse.writes_since_last_exec
                    >= max(crit.min_unprobed_writes, wm.unprobed_writes_watermark * 2)
                ):
                    wm.unprobed_writes_watermark = pulse.writes_since_last_exec
                    signals.append(
                        f"inflight_unprobed_edits({pulse.member},"
                        f"writes={pulse.writes_since_last_exec},"
                        f"added_lines={pulse.workspace_added_lines})"
                    )

                if (
                    not suppressed
                    and not is_exempt
                    and not is_coord
                    and pulse.state == "running"
                    and step_key not in _PASSIVE_CHURN_EXEMPT_STEPS
                ):
                    next_wm = _advance_stride_watermark(
                        pulse.turn_tool_calls,
                        wm.turn_churn_watermark,
                        effective_churn_stride,
                    )
                    next_sl = _advance_stride_watermark(
                        pulse.turn_micro_slice_reads,
                        wm.turn_micro_slice_watermark,
                        effective_slice_stride,
                    )
                    if idle_eval_explorer_grind and (next_wm is not None or next_sl is not None):
                        if next_wm is not None:
                            wm.turn_churn_watermark = next_wm
                        if next_sl is not None:
                            wm.turn_micro_slice_watermark = next_sl
                        signals.append(
                            f"idle_units_with_inflight_explorer_grind("
                            f"member={pulse.member},step={pulse.step or step_key or 'active'},"
                            f"free_units={free_u}/{total_u},"
                            f"turn_tool_calls={pulse.turn_tool_calls},"
                            f"turn_micro_slices={pulse.turn_micro_slice_reads},"
                            f"turn_execs={pulse.turn_exec_calls})"
                        )
                    else:
                        if next_wm is not None:
                            wm.turn_churn_watermark = next_wm
                            signals.append(
                                f"inflight_step_churn_checkpoint({pulse.member},"
                                f"step={pulse.step or 'active'},turn_tool_calls={pulse.turn_tool_calls},"
                                f"turn_reads={pulse.turn_read_calls},"
                                f"turn_micro_slices={pulse.turn_micro_slice_reads},"
                                f"total_tool_calls={pulse.tool_calls_total})"
                            )
                        if next_sl is not None:
                            wm.turn_micro_slice_watermark = next_sl
                            signals.append(
                                f"inflight_micro_slice_churn({pulse.member},"
                                f"step={pulse.step or 'active'},"
                                f"turn_micro_slices={pulse.turn_micro_slice_reads},"
                                f"turn_file_slices={pulse.turn_file_slice_reads},"
                                f"turn_reads={pulse.turn_read_calls})"
                            )

                if (
                    pulse.idle_leased_units
                    and not suppressed
                    and not is_exempt
                    and not is_coord
                    and pulse.state == "running"
                ):
                    new_sl = _advance_stride_watermark(
                        pulse.turn_micro_slice_reads,
                        wm.idle_lease_slices_watermark,
                        crit.min_idle_lease_micro_slice_reads,
                    )
                    new_cl = _advance_stride_watermark(
                        pulse.turn_tool_calls,
                        wm.idle_lease_calls_watermark,
                        crit.min_idle_lease_turn_calls,
                    )
                    if new_sl is not None or new_cl is not None:
                        if new_sl is not None:
                            wm.idle_lease_slices_watermark = new_sl
                        if new_cl is not None:
                            wm.idle_lease_calls_watermark = new_cl
                        signals.append(
                            f"inflight_idle_lease_churn({pulse.member},"
                            f"step={pulse.step or 'active'},"
                            f"idle_units={list(pulse.idle_leased_units)},"
                            f"turn_tool_calls={pulse.turn_tool_calls},"
                            f"turn_reads={pulse.turn_read_calls},"
                            f"turn_micro_slices={pulse.turn_micro_slice_reads})"
                        )
        return signals

    def advance_transcript_cursor(
        self,
        transcript_path: Path,
        *,
        current_compactions: int = 0,
        pre_resolved: bool = False,
    ) -> TranscriptIncrementalCursor:
        """Seek to the last committed newline offset of `transcript_path` and parse new rows only."""
        if pre_resolved:
            resolved = transcript_path
        else:
            try:
                resolved = transcript_path.resolve()
            except OSError:
                resolved = transcript_path

        try:
            quick_stat = os.stat(resolved)
        except FileNotFoundError:
            return TranscriptIncrementalCursor()
        except OSError:
            with self.lock:
                cached_err = self.transcript_cursors.get(resolved)
                if cached_err is not None:
                    return cached_err
            return TranscriptIncrementalCursor()
        with self.lock:
            cached_fast = self.transcript_cursors.get(resolved)
            if (
                cached_fast is not None
                and cached_fast.inode == quick_stat.st_ino
                and cached_fast.mtime_ns == quick_stat.st_mtime_ns
                and cached_fast.file_size == quick_stat.st_size
            ):
                self.transcript_cursors.move_to_end(resolved)
                return cached_fast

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
                        cursor = replace(
                            cached,
                            open_tools=dict(cached.open_tools),
                            seen_tool_call_ids=OrderedDict(cached.seen_tool_call_ids),
                        )

                if cursor.offset > 0:
                    stream.seek(cursor.offset)
                chunk = stream.read()
                end_stat = os.fstat(stream.fileno())
        except FileNotFoundError:
            return TranscriptIncrementalCursor()
        except OSError:
            with self.lock:
                cached_err = self.transcript_cursors.get(resolved)
                if cached_err is not None:
                    return cached_err
            return TranscriptIncrementalCursor()

        if chunk and (last_nl := chunk.rfind(b"\n")) >= 0:
            complete = chunk[: last_nl + 1]
            cursor.offset += len(complete)
            for raw_line in complete.decode("utf-8", errors="replace").splitlines():
                stripped = raw_line.strip()
                if stripped.startswith("{"):
                    with suppress(ValueError):
                        if isinstance(parsed := json.loads(stripped), dict):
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
        stamp = (stat_sig(resolved), stat_sig(git_index), write_calls, exec_calls)
        with self.lock:
            cached = self.workspace_diff_cache.get(resolved)
            if cached is not None and cached[0] == stamp:
                self.workspace_diff_cache.move_to_end(resolved)
                return cached[1]

        collected = collect_git_ref_file_deltas(resolved, diff_ref="HEAD")
        if collected is None:
            result = (0, 0, 0, 0)
        else:
            tracked, untracked = collected
            result = (
                len(tracked) + len(untracked),
                sum(add for _, add, _ in tracked) + sum(add for _, add, _ in untracked),
                sum(rem for _, _, rem in tracked),
                len(untracked),
            )
        with self.lock:
            self.workspace_diff_cache[resolved] = (stamp, result)
            self.workspace_diff_cache.move_to_end(resolved)
            while len(self.workspace_diff_cache) > self.MAX_CACHED_DIFFS:
                self.workspace_diff_cache.popitem(last=False)
        return result


# ------------------------------------------------------------------
# Four-harness JSONL event classifiers & genuine-read extractors
# ------------------------------------------------------------------


def _close_assistant_step(cursor: TranscriptIncrementalCursor) -> None:
    """Settle visible-prose vs silent tool-calling streak at an assistant step boundary."""
    if cursor.step_had_tool_call:
        if cursor.step_had_visible_prose:
            cursor.silent_tool_step_streak = 0
        else:
            cursor.silent_tool_steps += 1
            cursor.silent_tool_step_streak += 1
    cursor.step_had_visible_prose = False
    cursor.step_had_tool_call = False


def _note_visible_assistant_prose(cursor: TranscriptIncrementalCursor, raw_content: object) -> None:
    """Record non-empty visible assistant prose (ignoring thinking and tool blocks)."""
    if isinstance(raw_content, str):
        if raw_content.strip():
            cursor.step_had_visible_prose = True
            cursor.silent_tool_step_streak = 0
        return
    if isinstance(raw_content, list):
        for block in raw_content:
            has_text = (isinstance(block, str) and bool(block.strip())) or (
                isinstance(block, Mapping)
                and str(block.get("type") or "") not in _NON_PROSE_BLOCK_TYPES
                and isinstance(txt := block.get("text"), str)
                and bool(txt.strip())
            )
            if has_text:
                cursor.step_had_visible_prose = True
                cursor.silent_tool_step_streak = 0
                return


def _append_bounded_evidence(existing: tuple[str, ...], item: str) -> tuple[str, ...]:
    """Append `item` if non-empty and new, keeping up to `_MAX_TRACKED_EVIDENCE_ITEMS` entries."""
    cleaned = item.strip()
    if not cleaned or cleaned in existing or len(existing) >= _MAX_TRACKED_EVIDENCE_ITEMS:
        return existing
    return (*existing, cleaned)


def _extract_knowledge_article_path(
    prefix: str,
    seg1: str,
    seg2: str,
    tail: str,
) -> str | None:
    """Normalize a genuine `<category>/<slug>.md` or `<pkg>/<category>/<slug>.md` read path."""
    if prefix.lower() in _KNOWLEDGE_SKIP_PREFIXES or seg1 in (
        "prompts",
        "live",
        "distill",
        "survey",
    ):
        return None
    clean_tail = tail.split("/", 1)[0].strip(".") if tail else ""
    if seg2.endswith(".md"):
        return None if seg2.lower() in _KNOWLEDGE_SKIP_FILENAMES else f"{seg1}/{seg2}"
    if clean_tail.endswith(".md"):
        return (
            None
            if clean_tail.lower() in _KNOWLEDGE_SKIP_FILENAMES
            else f"{seg1}/{seg2}/{clean_tail}"
        )
    if tail and "/" in tail.strip("/"):
        return f"{seg1}/{seg2}/{clean_tail}"
    if clean_tail and "." in clean_tail:
        return f"{seg1}/{seg2}"
    return None


def _extract_shell_read_segments(command: str) -> list[str]:
    """Return shell command segments excluding directory probes (`ls`/`find`/`tree`/`stat`/`du`) and FS mutations."""
    kept: list[str] = []
    for raw_segment in _SHELL_SEGMENT_SPLIT_RE.split(command):
        seg = raw_segment.strip()
        if not seg:
            continue
        tokens = seg.split()
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx].lstrip("({")
            if _SHELL_ENV_ASSIGN_RE.match(tok):
                idx += 1
                continue
            verb = Path(tok).name.lower()
            if verb == "timeout":
                idx += 1
                while idx < len(tokens) and tokens[idx].startswith("-"):
                    idx += 1
                if idx < len(tokens):
                    idx += 1
                continue
            if verb in _SHELL_WRAPPER_VERBS:
                idx += 1
                continue
            if verb in _SHELL_NON_READ_VERBS:
                seg = ""
            break
        if seg:
            kept.append(seg)
    return kept


def _record_genuine_read_paths(
    cursor: TranscriptIncrementalCursor,
    raw_text: str,
    *,
    is_shell_command: bool = False,
) -> None:
    """Extract primary `cache/`, `knowledge/`, `shared/`, and mounted `skills/` reads from tool arguments."""
    if not raw_text:
        return
    norm = raw_text.replace("\\", "/")
    segments = _extract_shell_read_segments(norm) if is_shell_command else [norm]
    if not segments:
        return
    for seg in segments:
        if not (is_shell_command and _CACHE_DOWNLOAD_WRITE_RE.search(seg)):
            for match in _CACHE_PATH_RE.finditer(seg):
                kind, entry, subpath = (
                    match.group(1),
                    match.group(2).strip("."),
                    (match.group(3) or "").strip("/"),
                )
                if (
                    entry
                    and entry not in ("literature", "repos")
                    and not (is_shell_command and kind == "repos" and not subpath)
                ):
                    if kind == "literature" and subpath:
                        first_sub = subpath.split("/", 1)[0].strip(".,;:")
                        cache_label = (
                            f"{kind}/{entry}/{first_sub}" if first_sub else f"{kind}/{entry}"
                        )
                    elif kind == "repos" and "/" in subpath:
                        first_sub = subpath.split("/", 1)[0].strip(".,;:")
                        if (
                            first_sub
                            and "." not in first_sub
                            and first_sub.lower() not in _REPO_ROOT_SUBDIRS
                        ):
                            cache_label = f"{kind}/{entry}/{first_sub}"
                        else:
                            cache_label = f"{kind}/{entry}"
                    else:
                        cache_label = f"{kind}/{entry}"
                    cursor.cache_sources_read = _append_bounded_evidence(
                        cursor.cache_sources_read, cache_label
                    )
        if not (is_shell_command and _KNOWLEDGE_SHELL_SKIP_RE.search(seg)):
            for km in _KNOWLEDGE_PATH_RE.finditer(seg):
                article_ref = _extract_knowledge_article_path(
                    km.group(1) or "",
                    km.group(2),
                    km.group(3),
                    km.group(4) or "",
                )
                if article_ref:
                    cursor.knowledge_articles_read = _append_bounded_evidence(
                        cursor.knowledge_articles_read, article_ref
                    )
        for match in _SKILL_PATH_RE.finditer(seg):
            if (slug := match.group(1).strip(".")) and slug != "skills":
                cursor.mounted_skills_read = _append_bounded_evidence(
                    cursor.mounted_skills_read, slug
                )
        for match in _SHARED_PATH_RE.finditer(seg):
            rel = match.group(1).strip("/")
            if (
                rel
                and rel not in _IGNORED_SHARED_READ_RELS
                and not rel.startswith(("messages/", "workgroups/"))
            ):
                cursor.shared_artifacts_read = _append_bounded_evidence(
                    cursor.shared_artifacts_read, rel
                )


def _record_external_fetch_tokens(cursor: TranscriptIncrementalCursor, raw_text: str) -> None:
    """Extract arXiv IDs, GitHub `owner/repo` slugs, and cached repo stems from search/fetch args."""
    if not raw_text:
        return
    norm = raw_text.replace("\\", "/")
    for match in _ARXIV_ID_RE.finditer(norm):
        cursor.fetched_external_tokens = _append_bounded_evidence(
            cursor.fetched_external_tokens, match.group(1).lower()
        )
    for match in _GITHUB_REPO_URL_RE.finditer(norm):
        if repo_slug := match.group(1).removesuffix(".git").strip("/").lower():
            cursor.fetched_external_tokens = _append_bounded_evidence(
                cursor.fetched_external_tokens, repo_slug
            )
    for match in _CACHE_PATH_RE.finditer(norm):
        if entry := match.group(2).strip(".").lower():
            cursor.fetched_external_tokens = _append_bounded_evidence(
                cursor.fetched_external_tokens, entry
            )


def _extract_user_prompt_text(raw_content: object) -> str:
    """Extract head + tail text from a user message payload for workflow step classification."""
    if isinstance(raw_content, str):
        text = raw_content.strip()
    elif isinstance(raw_content, list):
        parts: list[str] = []
        for block in raw_content:
            if isinstance(block, str) and block.strip():
                parts.append(block.strip())
            elif isinstance(block, Mapping):
                btype = str(block.get("type") or "")
                if btype in ("tool_result", "mcp_tool_result", "toolResult"):
                    continue
                if isinstance(txt := block.get("text"), str) and txt.strip():
                    parts.append(txt.strip())
        text = "\n".join(parts)
    else:
        return ""
    if len(text) <= 5120:
        return text
    return f"{text[:3072]}\n{text[-2048:]}"


def _classify_user_prompt_step_signature(user_text: str) -> tuple[bool, str]:
    """Classify whether `user_text` is a workflow step dispatch (`(True, sig)`) vs peer notice/steer."""
    if not user_text:
        return False, ""
    if slot_m := _STEP_SLOT_REGISTER_RE.search(user_text):
        step_tok = slot_m.group(1).strip().lower()
        node_tok = slot_m.group(2).strip().lstrip("#")
        if step_tok == "study_primary" and (study_m := _STEP_STUDY_RE.search(user_text[:3072])):
            return True, f"study_primary:r{study_m.group(1)}"
        return True, (f"{step_tok}:#{node_tok}" if node_tok and node_tok != "none" else step_tok)
    head = user_text[:3072]
    if impl_m := _STEP_IMPLEMENT_RE.search(head):
        return True, f"implement_and_probe:#{impl_m.group(1)}"
    if concl_m := _STEP_CONCLUDE_RE.search(head):
        return True, f"conclude_exploration:#{concl_m.group(1)}"
    if _STEP_SELECT_RE.search(head):
        return True, "select_direction"
    if study_m := _STEP_STUDY_RE.search(head):
        return True, f"study_primary:r{study_m.group(1)}"
    if _STEP_PREPARE_BASE_RE.search(head):
        return True, "prepare_baseline"
    if _STEP_EXP_ENV_RE.search(head):
        return True, "study_environment"
    if meas_m := _STEP_EXP_MEASURE_ONE_RE.search(head):
        return True, f"experimenter_run:#{meas_m.group(1)}"
    if _STEP_EXP_CHECK_RE.search(head):
        items_sig = ",".join(
            f"#{m.group(1)}@{m.group(2)}s" for m in _STEP_EXP_ITEM_ELAPSED_RE.finditer(head)
        )
        return True, (f"check_experiments:{items_sig}" if items_sig else "check_experiments")
    if first_match := _STEP_EXP_TRIAGE_RE.search(head):
        assigned_ids = [
            f"#{m.group(1)}" for m in _STEP_EXP_ASSIGNED_ITEM_RE.finditer(user_text[:4096])
        ]
        if assigned_ids:
            return True, f"experimenter_run_batch:{','.join(assigned_ids)}"
        line_end = head.find("\n", first_match.start())
        line_txt = head[first_match.start() : (line_end if line_end >= 0 else None)].strip()[:96]
        return True, (f"experimenter_triage:{line_txt}" if line_txt else "experimenter_triage")
    if wd_m := _STEP_WATCHDOG_RE.search(user_text):
        return True, f"watchdog:{wd_m.group(0)}"
    if WorkflowConfig.WORKING_REGISTER_HEADING in user_text:
        first_line = next((ln.strip() for ln in user_text.splitlines() if ln.strip()), "")
        return True, f"register:{first_line[:96]}"
    return False, ""


def _reset_cursor_turn_counters(
    cursor: TranscriptIncrementalCursor,
    *,
    user_text: str = "",
) -> None:
    """Start a fresh turn counter window only on genuine new workflow steps (never on peer notices or same-node restarts)."""
    _close_assistant_step(cursor)
    if cursor.in_turn_preamble:
        return
    is_step_prompt, step_sig = _classify_user_prompt_step_signature(user_text)
    if cursor.has_seen_step_prompt:
        if not is_step_prompt:
            return
        if step_sig and step_sig == cursor.active_step_signature:
            return
        cursor.active_step_signature = step_sig
    elif is_step_prompt:
        cursor.has_seen_step_prompt = True
        cursor.active_step_signature = step_sig
    cursor.turn_index += 1
    cursor.in_turn_preamble = True
    cursor.turn_tool_calls = cursor.turn_read_calls = cursor.turn_write_calls = 0
    cursor.turn_exec_calls = cursor.turn_file_slice_reads = cursor.turn_micro_slice_reads = 0


def _settle_tool_result(
    cursor: TranscriptIncrementalCursor,
    *,
    call_id: str = "",
    explicit_tool_name: str = "",
    is_error: bool = False,
    detail: str = "",
    check_exit_code: bool = False,
    is_sidechain: bool = False,
) -> None:
    """Close the open assistant tool step and update error-streak watermarks uniformly."""
    if not is_sidechain:
        _close_assistant_step(cursor)
    popped = cursor.open_tools.pop(call_id, "") if call_id else ""
    tool_name = (explicit_tool_name or popped or "tool").strip()
    if check_exit_code and not is_error and (exit_match := EXIT_CODE_RE.search(detail)) is not None:
        is_error = int(exit_match.group(1)) != 0
    record_tool_outcome(cursor, tool_name=tool_name, is_error=is_error, detail=detail)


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

    if isinstance(msg := record.get("message"), Mapping):
        role = str(msg.get("role") or row_type)
        content = msg.get("content")
        if role == "assistant":
            if not is_sidechain:
                cursor.in_turn_preamble = False
                _note_visible_assistant_prose(cursor, content)
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, Mapping) and str(block.get("type") or "") in (
                        "tool_use",
                        "server_tool_use",
                        "toolCall",
                    ):
                        record_tool_invocation(
                            cursor,
                            str(block.get("name") or "").strip(),
                            str(block.get("id") or "").strip(),
                            tool_input=block.get("input") or block.get("arguments"),
                            current_compactions=current_compactions,
                            is_sidechain=is_sidechain,
                        )
        elif role == "toolResult":
            _settle_tool_result(
                cursor,
                call_id=str(msg.get("toolCallId") or "").strip(),
                explicit_tool_name=str(msg.get("toolName") or "").strip(),
                is_error=bool(msg.get("isError")),
                detail=extract_text_preview(content),
                is_sidechain=is_sidechain,
            )
        elif role == "user":
            if isinstance(content, str):
                if not is_sidechain and content.strip():
                    _reset_cursor_turn_counters(
                        cursor,
                        user_text=_extract_user_prompt_text(content),
                    )
            elif isinstance(content, list):
                has_tool_result = has_user_prompt = False
                for block in content:
                    if isinstance(block, str) and block.strip():
                        has_user_prompt = True
                    elif isinstance(block, Mapping):
                        btype = str(block.get("type") or "")
                        if btype in ("tool_result", "mcp_tool_result", "toolResult"):
                            has_tool_result = True
                            if btype in ("tool_result", "mcp_tool_result"):
                                _settle_tool_result(
                                    cursor,
                                    call_id=str(block.get("tool_use_id") or "").strip(),
                                    is_error=bool(block.get("is_error")),
                                    detail=extract_text_preview(block.get("content")),
                                    is_sidechain=is_sidechain,
                                )
                            elif not is_sidechain:
                                _close_assistant_step(cursor)
                        elif str(block.get("text") or "").strip():
                            has_user_prompt = True
                if not is_sidechain and has_user_prompt and not has_tool_result:
                    _reset_cursor_turn_counters(
                        cursor,
                        user_text=_extract_user_prompt_text(content),
                    )
        return

    if row_type == "response_item" and isinstance(payload := record.get("payload"), Mapping):
        ptype = str(payload.get("type") or "")
        if ptype == "message":
            prole = str(payload.get("role") or "")
            if prole == "user" and not is_sidechain:
                _reset_cursor_turn_counters(
                    cursor,
                    user_text=_extract_user_prompt_text(payload.get("content")),
                )
            elif prole in ("assistant", "agent") and not is_sidechain:
                cursor.in_turn_preamble = False
                _note_visible_assistant_prose(cursor, payload.get("content"))
        elif ptype in ("function_call", "custom_tool_call"):
            record_tool_invocation(
                cursor,
                str(payload.get("name") or "").strip(),
                str(payload.get("call_id") or payload.get("id") or "").strip(),
                tool_input=payload.get("arguments") or payload.get("input"),
                current_compactions=current_compactions,
                is_sidechain=is_sidechain,
            )
        elif ptype == "web_search_call":
            ws_call_id = str(payload.get("call_id") or payload.get("id") or "").strip()
            record_tool_invocation(
                cursor,
                "web_search",
                ws_call_id,
                tool_input=payload.get("action") or payload.get("query") or payload,
                current_compactions=current_compactions,
                is_sidechain=is_sidechain,
            )
            if ws_call_id and str(payload.get("status") or "").strip().lower() in (
                "completed",
                "failed",
            ):
                cursor.open_tools.pop(ws_call_id, None)
        elif ptype in ("function_call_output", "custom_tool_call_output"):
            _settle_tool_result(
                cursor,
                call_id=str(payload.get("call_id") or "").strip(),
                is_error=bool(payload.get("is_error")),
                detail=extract_text_preview(payload.get("output")),
                check_exit_code=True,
                is_sidechain=is_sidechain,
            )
        return

    if row_type == "event_msg" and isinstance(ev_payload := record.get("payload"), Mapping):
        ev_type = str(ev_payload.get("type") or "")
        if ev_type == "user_message" and not is_sidechain:
            _reset_cursor_turn_counters(
                cursor,
                user_text=_extract_user_prompt_text(
                    ev_payload.get("message") or ev_payload.get("text")
                ),
            )
        elif ev_type == "agent_message" and not is_sidechain:
            cursor.in_turn_preamble = False
            _note_visible_assistant_prose(cursor, ev_payload.get("message"))
        return

    if row_type == "USER_INPUT":
        if not is_sidechain:
            _reset_cursor_turn_counters(
                cursor,
                user_text=_extract_user_prompt_text(
                    record.get("content") or record.get("text") or record.get("input")
                ),
            )
        return
    if row_type == "PLANNER_RESPONSE":
        if not is_sidechain:
            _close_assistant_step(cursor)
            cursor.in_turn_preamble = False
            _note_visible_assistant_prose(cursor, record.get("content") or record.get("response"))
        if isinstance(raw_calls := record.get("tool_calls"), list):
            for idx, call in enumerate(raw_calls):
                if isinstance(call, Mapping):
                    record_tool_invocation(
                        cursor,
                        str(call.get("name") or call.get("tool_name") or "").strip(),
                        str(
                            call.get("id") or f"agy-{cursor.offset}-{cursor.tool_calls_total}-{idx}"
                        ),
                        tool_input=call.get("args") or call.get("arguments"),
                        current_compactions=current_compactions,
                        is_sidechain=is_sidechain,
                    )
        return
    if row_type == "GENERIC" and isinstance(gen_text := record.get("content"), str):
        if cursor.open_tools:
            is_agy_err = (
                "Command exited with code " in gen_text
                and "Command exited with code 0" not in gen_text
            ) or gen_text.lstrip().startswith("Encountered error in tool execution:")
            _settle_tool_result(
                cursor,
                call_id=next(iter(cursor.open_tools)),
                is_error=is_agy_err,
                detail=gen_text,
                check_exit_code=True,
                is_sidechain=is_sidechain,
            )
        return

    if isinstance(tool_call := (record.get("tool_call") or record.get("toolCall")), Mapping):
        record_tool_invocation(
            cursor,
            str(tool_call.get("name") or tool_call.get("tool_name") or "").strip(),
            str(tool_call.get("id") or "").strip(),
            tool_input=tool_call.get("arguments") or tool_call.get("input"),
            current_compactions=current_compactions,
            is_sidechain=is_sidechain,
        )
    if isinstance(
        tool_resp := (record.get("tool_response") or record.get("toolResponse")), Mapping
    ):
        _settle_tool_result(
            cursor,
            call_id=str(tool_resp.get("id") or "").strip(),
            explicit_tool_name=str(tool_resp.get("name") or "").strip(),
            is_error=bool(tool_resp.get("error") or tool_resp.get("is_error")),
            detail=extract_text_preview(tool_resp.get("error") or tool_resp.get("output")),
            is_sidechain=is_sidechain,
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
            if isinstance(decoded := json.loads(stripped), str):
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
                if isinstance(loaded := json.loads(stripped), dict):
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
        if isinstance(val, str) and (u := _unwrap_tool_arg_str(val)).lstrip("-").isdigit():
            return int(u)
    return None


def _tool_leaf_name(raw_name: str) -> str:
    """Strip MCP/server namespace prefixes down to the normalized leaf tool identifier."""
    return raw_name.split("__")[-1].rsplit(".", 1)[-1].rsplit(":", 1)[-1]


def _bump_slice_counters(cursor: TranscriptIncrementalCursor, span: int) -> None:
    """Record one explicit file-slice read and flag `<= 120`-line micro-slices."""
    cursor.file_slice_reads += 1
    cursor.turn_file_slice_reads += 1
    if span <= 120:
        cursor.micro_slice_reads += 1
        cursor.turn_micro_slice_reads += 1


def record_tool_invocation(
    cursor: TranscriptIncrementalCursor,
    tool_name: str,
    call_id: str,
    *,
    tool_input: object = None,
    current_compactions: int = 0,
    is_sidechain: bool = False,
) -> None:
    """Classify one tool call into MCP, external-research, read, slice, write, or exec."""
    normalized = tool_name.strip().lower()
    if not normalized:
        return
    if call_id:
        if call_id in cursor.seen_tool_call_ids:
            cursor.seen_tool_call_ids.move_to_end(call_id)
            return
        cursor.seen_tool_call_ids[call_id] = None
        if len(cursor.seen_tool_call_ids) > 512:
            cursor.seen_tool_call_ids.popitem(last=False)
    cursor.in_turn_preamble = False
    if not is_sidechain and normalized not in ("update_focus", "update_steps", "todowrite"):
        cursor.step_had_tool_call = True
    args = coerce_tool_args(tool_input)
    is_mcp_wrapper = normalized in ("call_mcp_tool", "mcp_tool")
    inner_leaf = (
        _tool_leaf_name(_unwrap_tool_arg_str(args.get("ToolName") or args.get("tool_name")).lower())
        if is_mcp_wrapper
        else _tool_leaf_name(normalized)
    )
    if call_id:
        cursor.open_tools[call_id] = (
            f"{normalized}:{inner_leaf}" if (is_mcp_wrapper and inner_leaf) else normalized
        )
        if len(cursor.open_tools) > 256:
            cursor.open_tools.pop(next(iter(cursor.open_tools)), None)

    cursor.tool_calls_total += 1
    cursor.turn_tool_calls += 1
    cursor.calls_since_principle_read += 1

    if is_mcp_wrapper or normalized.startswith(
        ("mcp__", "mcp_", "forersi:", "forersi/", "submit_")
    ):
        cursor.mcp_calls += 1
        if inner_leaf in EXTERNAL_RESEARCH_TOOL_TOKENS:
            mcp_args = (
                coerce_tool_args(
                    args.get("Arguments") if "Arguments" in args else args.get("arguments")
                )
                if is_mcp_wrapper
                else args
            )
            cursor.external_research_calls += 1
            _record_external_fetch_tokens(cursor, json.dumps(mcp_args, ensure_ascii=False))
        return

    if inner_leaf in EXTERNAL_RESEARCH_TOOL_TOKENS:
        cursor.external_research_calls += 1
        _record_external_fetch_tokens(cursor, json.dumps(args, ensure_ascii=False))
    elif inner_leaf in EXEC_TOOL_TOKENS:
        cursor.exec_calls += 1
        cursor.turn_exec_calls += 1
        cursor.writes_since_last_exec = 0
        cmd = " ".join(
            _unwrap_tool_arg_str(args.get(k))
            for k in ("command", "cmd", "CommandLine", "script")
            if args.get(k)
        )
        if not cmd:
            return
        if EXTERNAL_FETCH_CMD_RE.search(cmd):
            cursor.external_fetch_commands += 1
            _record_external_fetch_tokens(cursor, cmd)
        _record_genuine_read_paths(cursor, cmd, is_shell_command=True)
        norm_cmd = cmd.replace("\\", "/")
        for sm in _SHARED_PATH_RE.finditer(norm_cmd):
            if (s_rel := sm.group(1).strip("/")).endswith((".py", ".sh", ".mjs", ".js", ".rs")):
                cursor.diagnostic_commands_run = _append_bounded_evidence(
                    cursor.diagnostic_commands_run, f"shared/{s_rel}"
                )
        for skm in _SKILL_PATH_RE.finditer(norm_cmd):
            sk_slug, sk_sub = skm.group(1).strip("."), (skm.group(2) or "").strip("/")
            if sk_slug and sk_sub.endswith((".py", ".sh", ".mjs", ".js")):
                cursor.diagnostic_commands_run = _append_bounded_evidence(
                    cursor.diagnostic_commands_run, f"skills/{sk_slug}/{sk_sub}"
                )
        lower_cmd = cmd.lower()
        if VISUAL_ASSET_RE.search(cmd) and any(
            tok in lower_cmd for tok in _VISUAL_GENERATION_TOKENS
        ):
            cursor.visual_assets_generated += 1
    elif inner_leaf in WRITE_TOOL_TOKENS:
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
    elif inner_leaf in READ_TOOL_TOKENS:
        cursor.read_calls += 1
        cursor.turn_read_calls += 1
        if inner_leaf in _DIR_PROBE_TOOL_TOKENS:
            return
        target_path = _unwrap_tool_arg_str(
            args.get("Path")
            or args.get("path")
            or args.get("file_path")
            or args.get("AbsolutePath")
            or args.get("SearchPath")
            or args.get("DirectoryPath")
            or ""
        )
        if target_path:
            _record_genuine_read_paths(cursor, target_path, is_shell_command=False)
        lower_path = target_path.replace("\\", "/").lower()
        if lower_path and any(tok in lower_path for tok in PRINCIPLE_REANCHOR_TOKENS):
            cursor.principle_read_count += 1
            cursor.calls_since_principle_read = 0
            cursor.last_principle_read_compaction = max(0, int(current_compactions))
        if target_path and VISUAL_ASSET_RE.search(target_path):
            cursor.visual_asset_reads += 1
        elif inner_leaf in SLICE_READ_TOOL_TOKENS and args:
            start_line = coerce_int_arg(args, "StartLine", "start_line", "offset", "StartOffset")
            end_line = coerce_int_arg(args, "EndLine", "end_line")
            limit = coerce_int_arg(args, "limit", "lines")
            span = (
                end_line - start_line + 1
                if (start_line is not None and end_line is not None and end_line >= start_line)
                else (limit if limit is not None and limit > 0 else None)
            )
            if span is not None:
                _bump_slice_counters(cursor, span)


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
    signature = f"{tool_name.lower()}:{' '.join(detail.split())[:64]}"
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
    elif isinstance(raw, Mapping):
        for key in ("error", "stderr", "text", "output", "message"):
            if isinstance(val := raw.get(key), str) and val:
                return val[:240]
    return ""


# ------------------------------------------------------------------
# Read-only session state, lease classification, and workspace helpers
# ------------------------------------------------------------------


def load_agent_states_payload(session_dir: Path) -> Mapping[str, object] | None:
    """Load `runtime/agent_states.json` once without mutating disk."""
    states_file = session_dir / "runtime" / "agent_states.json"
    if not states_file.is_file():
        return None
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        parsed = json.loads(states_file.read_text(encoding="utf-8"))
        if isinstance(parsed, Mapping):
            return parsed
    return None


def _extract_agent_state_rows(payload: Mapping[str, object] | None) -> list[dict[str, object]]:
    """Normalize `members` entries from a decoded `agent_states.json` payload."""
    if not isinstance(payload, Mapping) or not isinstance(members := payload.get("members"), list):
        return []
    return [
        {
            "member": f"{wg}/{ag}",
            "role": entry.get("role"),
            "specialty": entry.get("specialty"),
            "skills": entry.get("skills") or [],
            "knowledge": entry.get("knowledge") or [],
            "state": entry.get("state"),
            "step": entry.get("step"),
            "turn_started_at_seconds": entry.get("turn_started_at_seconds"),
            "item_ids": entry.get("item_ids") or [],
            "transcript_path": entry.get("transcript_path"),
        }
        for entry in members
        if isinstance(entry, Mapping)
        and (wg := str(entry.get("workgroup") or "").strip())
        and (ag := str(entry.get("agent") or "").strip())
    ]


def read_agent_state_rows(session_dir: Path) -> list[dict[str, object]]:
    """Read `runtime/agent_states.json` member entries without mutating disk."""
    return _extract_agent_state_rows(load_agent_states_payload(session_dir))


def is_live_pid(raw_pid: object) -> bool:
    """Return `True` when `raw_pid` is a positive OS process ID alive right now."""
    return (
        is_pid_alive(raw_pid)
        if isinstance(raw_pid, int) and not isinstance(raw_pid, bool)
        else False
    )


@dataclass(frozen=True, slots=True)
class _RawOwnerLease:
    """Raw hardware lease state read from `agent_states.json` or `checkpoint.json`."""

    units: tuple[str, ...]
    has_pid: bool
    pid_alive: bool
    interrupted: bool
    co_lease_standby: bool = False


def _cursor_has_open_exec_tool(cursor: TranscriptIncrementalCursor | None) -> bool:
    """Return `True` when `cursor` has an in-flight foreground shell/command call awaiting result."""
    return bool(
        cursor
        and cursor.open_tools
        and any(_tool_leaf_name(name) in EXEC_TOOL_TOKENS for name in cursor.open_tools.values())
    )


def _classify_owner_leased_units(
    leases: Sequence[_RawOwnerLease],
    *,
    has_open_exec: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split leased units into `(running, idle)`, excluding standby co-leases and active units."""
    running_list: list[str] = []
    idle_candidates: list[str] = []
    for lease in leases:
        if lease.co_lease_standby and not lease.interrupted:
            continue
        is_running = not lease.interrupted and (lease.pid_alive if lease.has_pid else has_open_exec)
        target = running_list if is_running else idle_candidates
        for unit in lease.units:
            if unit not in target:
                target.append(unit)
    running_set = set(running_list)
    idle_list = [u for u in idle_candidates if u not in running_set]
    return tuple(running_list), tuple(idle_list)


def _read_live_leases_by_owner(
    session_dir: Path,
    *,
    states_payload: Mapping[str, object] | None = None,
) -> dict[str, tuple[_RawOwnerLease, ...]]:
    """Map owner identity to raw hardware leases from `agent_states.json` or `checkpoint.json`."""
    payload = (
        states_payload if states_payload is not None else load_agent_states_payload(session_dir)
    )
    raw_leases: list[Mapping[str, object]] = []
    if isinstance(payload, Mapping) and isinstance(hl := payload.get("hardware_leases"), list):
        raw_leases = [row for row in hl if isinstance(row, Mapping)]
    if (
        not raw_leases
        and (ckpt_file := session_dir / "runtime" / "workflow" / "checkpoint.json").is_file()
    ):
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            ckpt = json.loads(ckpt_file.read_text(encoding="utf-8"))
            if isinstance(ckpt, Mapping) and isinstance(
                ir := ckpt.get("interrupted_runs"), Mapping
            ):
                raw_leases = [row for row in ir.values() if isinstance(row, Mapping)]

    grouped: dict[str, list[_RawOwnerLease]] = {}
    for row in raw_leases:
        owner = str(row.get("owner") or "").strip()
        units = _dedup_str_tuple(row.get("units"))
        if not owner or not units:
            continue
        pid = row.get("pid")
        has_pid = pid is not None and not isinstance(pid, bool)
        lease_obj = _RawOwnerLease(
            units=units,
            has_pid=has_pid,
            pid_alive=is_live_pid(pid) if has_pid else bool(row.get("pid_running")),
            interrupted=bool(row.get("interrupted")),
            co_lease_standby=bool(row.get("co_lease_standby")),
        )
        for key in {owner, owner.rsplit("/", 1)[-1]}:
            grouped.setdefault(key, []).append(lease_obj)
    return {key: tuple(entries) for key, entries in grouped.items()}


def read_pool_items_safe(session_dir: Path) -> list[ExplorationItem]:
    """Read `ExplorationPool` items read-only when `lineage.sqlite3` exists."""
    if not (session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file():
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
    if (
        isinstance(reported_path, str)
        and reported_path.strip()
        and (candidate := Path(reported_path.strip())).is_file()
    ):
        return candidate
    if "/" in member_name:
        wg, ag = member_name.split("/", 1)
        if files := list_saved_member_transcript_files(session_dir, wg, ag):
            return files[-1]
    return None


def resolve_bound_workspace_path(
    item_ids: Sequence[str],
    items_by_id: Mapping[str, ExplorationItem],
) -> Path | None:
    """Resolve the first existing Git workspace directory bound to `item_ids`."""
    for item_id in item_ids:
        item = items_by_id.get(item_id)
        if (
            item is not None
            and item.code_workspace_path
            and (cand := Path(item.code_workspace_path)).is_dir()
        ):
            return cand
    return None


_SHARED_TOOL_STEP_MONITOR = InFlightPulseMonitor()
_MEMBER_SAVED_FILES_LOCK = threading.Lock()
_MAX_CACHED_MEMBER_FILE_LISTS = 2048
_RESOLVED_SESSION_DIRS: OrderedDict[Path, Path] = OrderedDict()
_HARNESS_SCOPE_SIGS_CACHE: OrderedDict[
    Path,
    tuple[int, dict[str, tuple[tuple[str, tuple[int, int] | None], ...]]],
] = OrderedDict()
_MEMBER_SAVED_FILES_CACHE: OrderedDict[
    tuple[Path, str, str], tuple[tuple[object, ...], tuple[Path, ...]]
] = OrderedDict()


def count_member_tool_breakdown(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    active_files: Sequence[Path] = (),
) -> tuple[int, int]:
    """Return `(total_tool_calls, non_mcp_native_tool_calls)` executed by `(workgroup_name, agent_name)`."""
    session_root = _resolve_session_root_cached(session_directory)
    stem = encode_member_stem(workgroup_name, agent_name)
    cache_key = (session_root, workgroup_name, agent_name)
    binding_sig = _member_binding_signature(session_root, stem)
    saved_files: tuple[Path, ...] | None = None
    with _MEMBER_SAVED_FILES_LOCK:
        cached = _MEMBER_SAVED_FILES_CACHE.get(cache_key)
        if cached is not None and cached[0] == binding_sig:
            _MEMBER_SAVED_FILES_CACHE.move_to_end(cache_key)
            saved_files = cached[1]
    if saved_files is None:
        discovered = tuple(
            list_saved_member_transcript_files(session_root, workgroup_name, agent_name)
        )
        # Never freeze a partial history list while a newly bound `.id` / `.session` (including
        # 2nd+ in-place rotations) has not yet written its `.jsonl` file on disk.
        if (
            discovered or all(marker is None for marker in binding_sig[1:])
        ) and _active_bindings_materialized(session_root, stem, discovered):
            with _MEMBER_SAVED_FILES_LOCK:
                _MEMBER_SAVED_FILES_CACHE[cache_key] = (binding_sig, discovered)
                _MEMBER_SAVED_FILES_CACHE.move_to_end(cache_key)
                while len(_MEMBER_SAVED_FILES_CACHE) > _MAX_CACHED_MEMBER_FILE_LISTS:
                    _MEMBER_SAVED_FILES_CACHE.popitem(last=False)
        saved_files = discovered
    merged = _merge_member_transcript_paths(
        saved_files,
        active_files,
        saved_pre_resolved=True,
    )
    total = 0
    non_mcp = 0
    for path in merged:
        cur = _SHARED_TOOL_STEP_MONITOR.advance_transcript_cursor(path, pre_resolved=True)
        total += cur.tool_calls_total
        non_mcp += max(0, cur.tool_calls_total - cur.mcp_calls)
    return max(0, total), max(0, non_mcp)


def count_member_tool_calls(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    active_files: Sequence[Path] = (),
) -> int:
    """Return cumulative tool-call steps executed by `(workgroup_name, agent_name)` in `O(1)` / `O(delta)`.

    Called on worker threads by `BaseWorkflow.refresh_member_tool_calls`, `BaseAgent.set_state`,
    `sidebar_panes.sync_workflow_sidebar_panes`, `saved_transcript` offline/standby/mirror roster
    hydration, and `SessionPollCache` fallback views. Caches per-member saved transcript discovery
    behind lightweight binding-marker `stat` signatures (deferring cache insertion while a newly
    bound conversation ID awaits first-turn JSONL materialization) and advances byte-offset
    `TranscriptIncrementalCursor`s without full-file rescans.
    """
    return count_member_tool_breakdown(
        session_directory,
        workgroup_name,
        agent_name,
        active_files=active_files,
    )[0]


def _resolve_session_root_cached(session_directory: Path) -> Path:
    """Resolve `session_directory` once and memoize to avoid repeated `realpath` walks per member."""
    with _MEMBER_SAVED_FILES_LOCK:
        cached = _RESOLVED_SESSION_DIRS.get(session_directory)
        if cached is not None:
            return cached
    try:
        resolved = session_directory.resolve()
    except OSError:
        resolved = session_directory
    with _MEMBER_SAVED_FILES_LOCK:
        _RESOLVED_SESSION_DIRS[session_directory] = resolved
        if len(_RESOLVED_SESSION_DIRS) > 256:
            _RESOLVED_SESSION_DIRS.popitem(last=False)
    return resolved


def _dir_mtime_ns(path: Path) -> int | None:
    """Return directory `st_mtime_ns` in one `os.stat` call, or `None` when absent."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns if stat.S_ISDIR(st.st_mode) else None


def _scoped_binding_signatures(
    harness_dir: Path,
    dir_mtime_ns: int,
    stem: str,
) -> tuple[tuple[str, tuple[int, int] | None], ...]:
    """Return `(filename, stat_sig)` for `<stem>.scope-*` files using one `scandir` per `dir_mtime_ns`."""
    with _MEMBER_SAVED_FILES_LOCK:
        cached = _HARNESS_SCOPE_SIGS_CACHE.get(harness_dir)
        if cached is not None and cached[0] == dir_mtime_ns:
            _HARNESS_SCOPE_SIGS_CACHE.move_to_end(harness_dir)
            by_stem = cached[1]
            return by_stem.get(stem, ())

    grouped: dict[str, list[tuple[str, tuple[int, int] | None]]] = {}
    with suppress(OSError), os.scandir(harness_dir) as entries:
        for entry in entries:
            name = entry.name
            scope_pos = name.find(".scope-")
            if scope_pos <= 0:
                continue
            entry_stem = name[:scope_pos]
            grouped.setdefault(entry_stem, []).append((name, stat_sig(Path(entry.path))))
    by_stem = {k: tuple(sorted(v)) for k, v in grouped.items()}
    with _MEMBER_SAVED_FILES_LOCK:
        _HARNESS_SCOPE_SIGS_CACHE[harness_dir] = (dir_mtime_ns, by_stem)
        _HARNESS_SCOPE_SIGS_CACHE.move_to_end(harness_dir)
        while len(_HARNESS_SCOPE_SIGS_CACHE) > 256:
            _HARNESS_SCOPE_SIGS_CACHE.popitem(last=False)
    return by_stem.get(stem, ())


def _member_binding_signature(
    session_root: Path,
    stem: str,
) -> tuple[object, ...]:
    """Build a lightweight `stat` signature covering active harness rotation, scope, and checkpoint markers."""
    runtime_root = session_root / "runtime"
    ckpt_sig = stat_sig(runtime_root / "workflow" / "checkpoint.json")
    harnesses_root = runtime_root / "harnesses"
    if _dir_mtime_ns(harnesses_root) is None:
        return (ckpt_sig,)
    agy_dir = harnesses_root / "agy"
    agy_mtime = _dir_mtime_ns(agy_dir)
    agy_sig = (
        (
            agy_mtime,
            stat_sig(agy_dir / f"{stem}.id"),
            stat_sig(agy_dir / f"{stem}.history-ids"),
            _scoped_binding_signatures(agy_dir, agy_mtime, stem),
            _dir_mtime_ns(agy_dir / "conversations" / stem),
        )
        if agy_mtime is not None
        else None
    )
    claude_dir = harnesses_root / "claude"
    claude_mtime = _dir_mtime_ns(claude_dir)
    claude_sig = (
        (
            claude_mtime,
            stat_sig(claude_dir / f"{stem}.session"),
            stat_sig(claude_dir / f"{stem}.history-sessions"),
            _scoped_binding_signatures(claude_dir, claude_mtime, stem),
            _dir_mtime_ns(claude_dir / "projects" / "agents" / stem),
        )
        if claude_mtime is not None
        else None
    )
    codex_dir = harnesses_root / "codex"
    codex_mtime = _dir_mtime_ns(codex_dir)
    codex_sig: tuple[object, ...] | None = None
    if codex_mtime is not None:
        from forersi.agent_runtimes.codex.threads import snapshot_codex_dir_tree_sig
        from forersi.sessions.manager import session_index_path

        idx_db = session_index_path()
        codex_sig = (
            codex_mtime,
            stat_sig(codex_dir / f"{stem}.id"),
            stat_sig(codex_dir / f"{stem}.history-ids"),
            _scoped_binding_signatures(codex_dir, codex_mtime, stem),
            stat_sig(idx_db),
            stat_sig(Path(f"{idx_db}-wal")),
            snapshot_codex_dir_tree_sig(codex_dir / "sessions"),
        )
    pi_member_dir = harnesses_root / "pi" / stem
    pi_mtime = _dir_mtime_ns(pi_member_dir)
    pi_sig = (pi_mtime, stat_sig(pi_member_dir / "session.jsonl")) if pi_mtime is not None else None
    return (ckpt_sig, agy_sig, claude_sig, codex_sig, pi_sig)


def _active_bindings_materialized(
    session_root: Path,
    stem: str,
    discovered: Sequence[Path],
) -> bool:
    """Return whether every currently bound active/scoped conversation ID has materialized in `discovered`."""
    harnesses_root = session_root / "runtime" / "harnesses"
    agy_dir = harnesses_root / "agy"
    agy_mtime = _dir_mtime_ns(agy_dir)
    if agy_mtime is not None:
        agy_id_files = [
            agy_dir / f"{stem}.id",
            *(
                agy_dir / name
                for name, _ in _scoped_binding_signatures(agy_dir, agy_mtime, stem)
                if name.endswith(".id")
            ),
        ]
        for id_file in agy_id_files:
            with suppress(OSError):
                if (
                    id_file.is_file()
                    and (cid := id_file.read_text(encoding="utf-8", errors="replace").strip())
                    and not any(cid in path.parts for path in discovered)
                ):
                    return False

    claude_dir = harnesses_root / "claude"
    claude_mtime = _dir_mtime_ns(claude_dir)
    if claude_mtime is not None:
        claude_meta_files = [
            claude_dir / f"{stem}.session",
            *(
                claude_dir / name
                for name, _ in _scoped_binding_signatures(claude_dir, claude_mtime, stem)
                if name.endswith(".session")
            ),
        ]
        for meta_file in claude_meta_files:
            with suppress(OSError, ValueError):
                if meta_file.is_file():
                    payload = json.loads(meta_file.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(payload, Mapping):
                        cid = str(payload.get("id") or "").strip()
                        raw_link = str(payload.get("transcript_link") or "").strip()
                        link_name = Path(raw_link).name if raw_link else ""
                        if (cid or link_name) and not any(
                            (cid and path.name == f"{cid}.jsonl")
                            or (link_name and path.name == link_name)
                            for path in discovered
                        ):
                            return False

    codex_dir = harnesses_root / "codex"
    codex_mtime = _dir_mtime_ns(codex_dir)
    if codex_mtime is not None:
        codex_id_files = [
            codex_dir / f"{stem}.id",
            *(
                codex_dir / name
                for name, _ in _scoped_binding_signatures(codex_dir, codex_mtime, stem)
                if name.endswith(".id") and not name.endswith(".history-ids")
            ),
        ]
        for id_file in codex_id_files:
            with suppress(OSError):
                if (
                    id_file.is_file()
                    and (tid := id_file.read_text(encoding="utf-8", errors="replace").strip())
                    and not any(tid in path.name for path in discovered)
                ):
                    return False

    return True


def _conversation_file_dedup_key(path: Path) -> str:
    """Return a conversation-scoped deduplication key collapsing native and mirrored transcripts."""
    if path.name == "transcript.jsonl" and ".system_generated" in path.parts:
        sys_idx = path.parts.index(".system_generated")
        if sys_idx >= 1:
            return f"agy:{path.parts[sys_idx - 1]}"
    if (
        path.suffix == ".jsonl"
        and path.name != "session.jsonl"
        and not path.name.startswith(("archive-", "scope-"))
    ):
        return f"jsonl:{path.name}"
    return str(path)


def _merge_member_transcript_paths(
    saved_files: Sequence[Path],
    active_files: Sequence[Path],
    *,
    saved_pre_resolved: bool = False,
) -> tuple[Path, ...]:
    """Merge chronological member transcripts, preferring the fresher larger copy per conversation."""
    if not active_files and len(saved_files) <= 1 and saved_pre_resolved:
        return tuple(saved_files)
    by_key: OrderedDict[str, tuple[Path, int]] = OrderedDict()
    for is_saved, group in ((True, saved_files), (False, active_files)):
        for raw_path in group:
            try:
                resolved = raw_path if (is_saved and saved_pre_resolved) else raw_path.resolve()
                size = os.stat(resolved).st_size
            except OSError:
                continue
            dedup_key = _conversation_file_dedup_key(resolved)
            prior = by_key.get(dedup_key)
            if prior is None or size >= prior[1]:
                by_key[dedup_key] = (resolved, size)
    return tuple(entry[0] for entry in by_key.values())
