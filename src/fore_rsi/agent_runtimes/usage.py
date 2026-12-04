# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-harness LLM token usage collection and session cost aggregation.

Scans `pi`, `codex`, `claude`, and `antigravity` member transcripts read-only, deduplicates
streaming chunks and forked seed histories, prices calls via `pricing.py`, and persists
`<session>/runtime/usage.json` snapshots for offline inspection.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections import OrderedDict, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from fore_rsi.agent_runtimes.pricing import (
    ModelPricing,
    PricingTier,
    estimate_call_cost,
    float_field,
    format_model_rate,
    int_field,
    load_pricing_overrides,
    resolve_model_pricing,
)
from fore_rsi.config import WorkflowConfig
from fore_rsi.utils.paths import write_private_text

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = [
    "SUPPORTS_ARCHIVED_MEMBER_USAGE",
    "MemberUsage",
    "ModelPricing",
    "PricingTier",
    "SessionUsageSummary",
    "TokenUsage",
    "build_session_usage_summary",
    "collect_session_usage",
    "collect_single_member_usage",
    "discover_agy_descendant_ids",
    "encode_member_stem",
    "estimate_call_cost",
    "find_agy_transcript",
    "format_model_rate",
    "format_token_count",
    "format_usd",
    "latest_member_prompt_tokens",
    "read_saved_session_usage",
    "resolve_model_pricing",
    "save_session_usage",
    "session_overhead_usage",
    "sort_usage_map",
    "sum_experiment_compute",
    "usage_record_path",
]

SUPPORTS_ARCHIVED_MEMBER_USAGE = True

MEMBER_ENTRY_RE = re.compile(r"^member-([0-9a-f]+)-([0-9a-f]+)(?:\.(.+))?$")
AGENT_NUMBER_SUFFIX_RE = re.compile(r"-(\d+)$")
AGY_SUBAGENT_CREATED_RE = re.compile(
    r'Created the following subagent:\s*\{.*?"conversationId"\s*:\s*"([0-9a-fA-F-]{36})"',
    re.DOTALL,
)
BUILTIN_ROLE_NAMES: dict[str, str] = {
    "coordinator": "Coordinator",
    "explorer": "Explorer",
    "checker": "Checker",
    "experimenter": "Experimenter",
    "watchdog": "Watchdog",
}


# ------------------------------------------------------------------
# Core usage and session-summary data structures
# ------------------------------------------------------------------


@dataclass(frozen=True)
class TokenUsage:
    """Accumulated LLM call counts, normalized token categories, and USD cost estimate."""

    turns: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    priced_tokens: int = 0
    unpriced_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        """Return total prompt tokens (`input_tokens + cache_read_tokens + cache_write_tokens`)."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def total_tokens(self) -> int:
        """Return total prompt and completion tokens across all calls."""
        return self.total_input_tokens + self.output_tokens

    @property
    def cache_hit_rate(self) -> float | None:
        """Return `cache_read_tokens / total_input_tokens` in `[0.0, 1.0]`, or `None` when zero input."""
        total_in = self.total_input_tokens
        return (self.cache_read_tokens / total_in) if total_in > 0 else None

    @property
    def has_cost(self) -> bool:
        """Return whether at least one token call matched a USD pricing rule or provider cost."""
        return self.priced_tokens > 0 or self.cost_usd > 0.0

    @property
    def fully_priced(self) -> bool:
        """Return whether every recorded token belonged to a priced model."""
        return self.total_tokens > 0 and self.unpriced_tokens == 0

    def add(self, other: TokenUsage) -> TokenUsage:
        """Return the component-wise sum of `self` and `other`."""
        return TokenUsage(
            turns=self.turns + other.turns,
            input_tokens=self.input_tokens + other.input_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            priced_tokens=self.priced_tokens + other.priced_tokens,
            unpriced_tokens=self.unpriced_tokens + other.unpriced_tokens,
        )

    def subtract(self, earlier: TokenUsage) -> TokenUsage:
        """Return the non-negative component-wise delta `self - earlier`."""
        return TokenUsage(
            turns=max(0, self.turns - earlier.turns),
            input_tokens=max(0, self.input_tokens - earlier.input_tokens),
            cache_read_tokens=max(0, self.cache_read_tokens - earlier.cache_read_tokens),
            cache_write_tokens=max(0, self.cache_write_tokens - earlier.cache_write_tokens),
            output_tokens=max(0, self.output_tokens - earlier.output_tokens),
            cost_usd=max(0.0, self.cost_usd - earlier.cost_usd),
            priced_tokens=max(0, self.priced_tokens - earlier.priced_tokens),
            unpriced_tokens=max(0, self.unpriced_tokens - earlier.unpriced_tokens),
        )

    def split(self, parts: int) -> list[TokenUsage]:
        """Partition `self` into `parts` shares whose component-wise sum equals `self`."""
        if parts <= 1:
            return [self]

        def share_int(total: int, index: int) -> int:
            quotient, remainder = divmod(total, parts)
            return quotient + (1 if index < remainder else 0)

        cost_share = self.cost_usd / parts
        return [
            TokenUsage(
                turns=share_int(self.turns, idx),
                input_tokens=share_int(self.input_tokens, idx),
                cache_read_tokens=share_int(self.cache_read_tokens, idx),
                cache_write_tokens=share_int(self.cache_write_tokens, idx),
                output_tokens=share_int(self.output_tokens, idx),
                cost_usd=cost_share,
                priced_tokens=share_int(self.priced_tokens, idx),
                unpriced_tokens=share_int(self.unpriced_tokens, idx),
            )
            for idx in range(parts)
        ]

    def to_dict(self) -> dict[str, object]:
        """Serialize token counts and USD cost for `runtime/usage.json`."""
        return {
            "turns": self.turns,
            "input_tokens": self.input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "priced_tokens": self.priced_tokens,
            "unpriced_tokens": self.unpriced_tokens,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> TokenUsage:
        """Deserialize a `TokenUsage` dictionary saved in `runtime/usage.json`."""
        return cls(
            turns=max(0, int_field(raw, "turns")),
            input_tokens=max(0, int_field(raw, "input_tokens")),
            cache_read_tokens=max(0, int_field(raw, "cache_read_tokens")),
            cache_write_tokens=max(0, int_field(raw, "cache_write_tokens")),
            output_tokens=max(0, int_field(raw, "output_tokens")),
            cost_usd=max(0.0, float_field(raw, "cost_usd")),
            priced_tokens=max(0, int_field(raw, "priced_tokens")),
            unpriced_tokens=max(0, int_field(raw, "unpriced_tokens")),
        )


@dataclass(frozen=True)
class MemberUsage:
    """Aggregated token usage and USD cost for one `(workgroup, agent, harness)` runtime record."""

    workgroup: str
    agent: str
    role: str
    harness: str
    models: tuple[str, ...]
    usage: TokenUsage
    by_model: dict[str, TokenUsage] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Serialize member usage for `runtime/usage.json`."""
        return {
            "workgroup": self.workgroup,
            "agent": self.agent,
            "role": self.role,
            "harness": self.harness,
            "models": list(self.models),
            "usage": self.usage.to_dict(),
            "by_model": {model: usage.to_dict() for model, usage in self.by_model.items()},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> MemberUsage:
        """Deserialize a `MemberUsage` entry from `runtime/usage.json`."""
        raw_models = raw.get("models")
        models = (
            tuple(str(item) for item in raw_models if isinstance(item, str) and item)
            if isinstance(raw_models, list)
            else ()
        )
        raw_usage = raw.get("usage")
        usage = TokenUsage.from_dict(raw_usage) if isinstance(raw_usage, Mapping) else TokenUsage()
        raw_harness = str(raw.get("harness") or "").strip()
        harness = {"antigravity": "agy", "claude_code": "claude"}.get(raw_harness, raw_harness)
        return cls(
            workgroup=str(raw.get("workgroup") or ""),
            agent=str(raw.get("agent") or ""),
            role=str(raw.get("role") or ""),
            harness=harness,
            models=models,
            usage=usage,
            by_model=parse_usage_map(raw.get("by_model")),
        )


@dataclass(frozen=True)
class SessionUsageSummary:
    """Session-wide LLM token/cost breakdown paired with active runtime and experiment compute time."""

    total: TokenUsage = field(default_factory=TokenUsage)
    by_role: dict[str, TokenUsage] = field(default_factory=dict)
    by_model: dict[str, TokenUsage] = field(default_factory=dict)
    by_node: dict[str, TokenUsage] = field(default_factory=dict)
    member_watermarks: dict[str, TokenUsage] = field(default_factory=dict)
    members: tuple[MemberUsage, ...] = ()
    unpriced_models: tuple[str, ...] = ()
    active_seconds: float | None = None
    experiment_seconds: int = 0
    experiment_unit_seconds: int = 0

    @property
    def is_empty(self) -> bool:
        """Return whether neither LLM token usage nor runtime/experiment telemetry has been recorded."""
        return (
            self.total.total_tokens == 0
            and not self.active_seconds
            and self.experiment_seconds == 0
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize the complete session summary for `runtime/usage.json` and Watchdog prompts."""
        payload: dict[str, object] = {
            "total": self.total.to_dict(),
            "by_role": {role: usage.to_dict() for role, usage in self.by_role.items()},
            "by_model": {model: usage.to_dict() for model, usage in self.by_model.items()},
            "members": [member.to_dict() for member in self.members],
            "unpriced_models": list(self.unpriced_models),
            "active_seconds": (
                round(self.active_seconds, 3) if self.active_seconds is not None else None
            ),
            "experiment_seconds": self.experiment_seconds,
            "experiment_unit_seconds": self.experiment_unit_seconds,
        }
        if self.by_node:
            payload["by_node"] = {node_id: usage.to_dict() for node_id, usage in self.by_node.items()}
        if self.member_watermarks:
            payload["member_watermarks"] = {
                key: usage.to_dict() for key, usage in self.member_watermarks.items()
            }
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> SessionUsageSummary:
        """Deserialize a `SessionUsageSummary` mapping from `runtime/usage.json`."""
        raw_total = raw.get("total")
        total = TokenUsage.from_dict(raw_total) if isinstance(raw_total, Mapping) else TokenUsage()
        raw_members = raw.get("members")
        members = (
            tuple(MemberUsage.from_dict(entry) for entry in raw_members if isinstance(entry, Mapping))
            if isinstance(raw_members, list)
            else ()
        )
        raw_unpriced = raw.get("unpriced_models")
        unpriced = (
            tuple(str(m) for m in raw_unpriced if isinstance(m, str) and m)
            if isinstance(raw_unpriced, list)
            else ()
        )
        raw_active = raw.get("active_seconds")
        active_seconds = (
            float(raw_active)
            if isinstance(raw_active, (int, float)) and raw_active >= 0
            else None
        )
        return cls(
            total=total,
            by_role=parse_usage_map(raw.get("by_role")),
            by_model=parse_usage_map(raw.get("by_model")),
            by_node=parse_usage_map(raw.get("by_node")),
            member_watermarks=parse_usage_map(raw.get("member_watermarks")),
            members=members,
            unpriced_models=unpriced,
            active_seconds=active_seconds,
            experiment_seconds=max(0, int_field(raw, "experiment_seconds")),
            experiment_unit_seconds=max(0, int_field(raw, "experiment_unit_seconds")),
        )


# ------------------------------------------------------------------
# Primary session usage collection, persistence, and formatting API
# ------------------------------------------------------------------


def collect_session_usage(
    session_directory: Path,
    *,
    role_names: Iterable[str] | None = None,
    active_seconds: float | None = None,
    items: Sequence[ExplorationItem] | None = None,
    custom_pricing: Mapping[str, ModelPricing] | None = None,
    by_node: Mapping[str, TokenUsage] | None = None,
    member_watermarks: Mapping[str, TokenUsage] | None = None,
) -> SessionUsageSummary:
    """Scan all harness member transcripts under `session_directory` and aggregate usage and cost.

    Called by `BaseWorkflow.collect_usage`, `DefaultWorkflow.publish_task_report`, `WatchdogAgent`,
    and `WorkProgressApp` (read-only).

    Collection & deduplication flow:
        load saved `runtime/usage.json` (fallback for archived external transcripts)
            --> scan `runtime/harnesses/{pi,claude,codex,agy}`:
                +-- Pi:     dedup by `entry.id`, exclude `fork.json["seed"]` entry IDs
                +-- Claude: dedup streaming chunks by `message.id`, exclude `fork_transcript` IDs
                +-- Codex:  sum positive `total_token_usage` deltas, exclude `snapshot-*.id` turns
                +-- Agy:    dedup `PLANNER_RESPONSE` by `(step_index, created_at)`, exclude seeds
            --> keep richer of (live transcript usage, saved `runtime/usage.json` member entry)
            --> aggregate `total`, `by_role`, `by_model`, `unpriced_models`, & experiment unit-time
    """
    session_dir = session_directory.resolve()
    saved = read_saved_session_usage(session_dir)
    saved_members = (
        {(m.workgroup, m.agent, m.harness): m for m in saved.members}
        if saved is not None
        else {}
    )
    role_lookup = {name.lower(): name for name in (role_names or ())}
    pricing_overrides = load_pricing_overrides() if custom_pricing is None else dict(custom_pricing)

    # Stage 1: Collect live per-harness member usage records.
    harnesses_root = (
        session_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    live_members: dict[tuple[str, str, str], MemberUsage] = {}
    if harnesses_root.is_dir():
        pricing_sig = tuple(sorted(pricing_overrides.items()))
        role_sig = tuple(sorted(role_lookup.items()))
        for collector in (
            collect_pi_members,
            collect_claude_members,
            collect_codex_members,
        ):
            for member in collector(
                session_dir,
                harnesses_root,
                role_lookup,
                pricing_overrides,
                pricing_sig=pricing_sig,
            ):
                live_members[(member.workgroup, member.agent, member.harness)] = member
        for member in collect_agy_members(
            session_dir,
            harnesses_root,
            role_lookup,
            pricing_overrides,
            role_sig=role_sig,
            pricing_sig=pricing_sig,
        ):
            live_members[(member.workgroup, member.agent, member.harness)] = member

    # Stage 2: Merge live records with any persisted `runtime/usage.json` fallback entries.
    merged_members: list[MemberUsage] = []
    for key in sorted(saved_members.keys() | live_members.keys()):
        live, prior = live_members.get(key), saved_members.get(key)
        chosen = (
            live
            if live is not None and (prior is None or live.usage.total_tokens >= prior.usage.total_tokens)
            else prior
        )
        if chosen is None or (chosen.usage.total_tokens <= 0 and chosen.usage.cost_usd <= 0.0):
            continue
        if role_lookup and (resolved_role := infer_role_name(chosen.agent, role_lookup)) != chosen.role:
            chosen = replace(chosen, role=resolved_role)
        merged_members.append(chosen)

    # Stage 3: Aggregate totals by role and model, and resolve runtime/experiment durations.
    resolved_active = read_active_elapsed_seconds(session_dir, active_seconds, saved)
    exp_seconds, exp_unit_seconds = sum_experiment_compute(items, saved)
    resolved_by_node = (
        dict(by_node)
        if by_node is not None
        else (dict(saved.by_node) if saved is not None else {})
    )
    resolved_watermarks = (
        dict(member_watermarks)
        if member_watermarks is not None
        else (dict(saved.member_watermarks) if saved is not None else {})
    )
    return build_session_usage_summary(
        merged_members,
        by_node=resolved_by_node,
        member_watermarks=resolved_watermarks,
        active_seconds=resolved_active,
        experiment_seconds=exp_seconds,
        experiment_unit_seconds=exp_unit_seconds,
    )


def collect_single_member_usage(
    session_directory: Path,
    *,
    workgroup: str,
    agent: str,
    harness: str,
    role_names: Iterable[str] | None = None,
    custom_pricing: Mapping[str, ModelPricing] | None = None,
) -> MemberUsage | None:
    """Collect cumulative token usage and USD cost for one `(workgroup, agent, harness)` in O(1).

    Called by `BaseWorkflow.record_member_turn_usage` at the end of each agent turn so 100-1,000+
    member sessions avoid scanning sibling transcripts on every settled turn while summing all
    active and archived transcripts across `reset_conversation()` rotations.
    """
    session_dir = session_directory.resolve()
    harnesses_root = (
        session_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    if not harnesses_root.is_dir():
        return None
    short_harness = {"antigravity": "agy", "claude_code": "claude"}.get(
        harness.strip().lower(), harness.strip().lower()
    )
    role_lookup = {name.lower(): name for name in (role_names or ())}
    pricing_overrides = load_pricing_overrides() if custom_pricing is None else dict(custom_pricing)
    pricing_sig = tuple(sorted(pricing_overrides.items()))
    member_stem = encode_member_stem(workgroup, agent)

    if short_harness == "pi":
        return collect_single_pi_member(
            harnesses_root / "pi" / member_stem,
            workgroup,
            agent,
            role_lookup,
            pricing_overrides,
            pricing_sig=pricing_sig,
            seed_id_cache={},
        )
    if short_harness == "claude":
        return collect_single_claude_member(
            harnesses_root / "claude",
            member_stem,
            workgroup,
            agent,
            role_lookup,
            pricing_overrides,
            pricing_sig=pricing_sig,
            seed_msg_cache={},
        )
    if short_harness == "codex":
        return collect_single_codex_member(
            session_dir,
            harnesses_root / "codex",
            member_stem,
            workgroup,
            agent,
            role_lookup,
            pricing_overrides,
            pricing_sig=pricing_sig,
            seed_events=None,
        )
    if short_harness == "agy":
        return collect_single_agy_member(
            harnesses_root / "agy",
            member_stem,
            workgroup,
            agent,
            role_lookup,
            pricing_overrides,
            pricing_sig=pricing_sig,
        )
    return None


def build_session_usage_summary(
    members: Sequence[MemberUsage],
    *,
    by_node: Mapping[str, TokenUsage] | None = None,
    member_watermarks: Mapping[str, TokenUsage] | None = None,
    active_seconds: float | None = None,
    experiment_seconds: int = 0,
    experiment_unit_seconds: int = 0,
) -> SessionUsageSummary:
    """Aggregate `members` into an immutable `SessionUsageSummary` without touching disk."""
    ordered_members = sorted(members, key=lambda m: (m.workgroup, m.agent, m.harness))
    total = TokenUsage()
    by_role: dict[str, TokenUsage] = defaultdict(TokenUsage)
    by_model: dict[str, TokenUsage] = defaultdict(TokenUsage)
    unpriced_models: set[str] = set()
    for member in ordered_members:
        total = total.add(member.usage)
        by_role[member.role] = by_role[member.role].add(member.usage)
        for model_name, model_usage in member.by_model.items():
            by_model[model_name] = by_model[model_name].add(model_usage)
            if model_usage.unpriced_tokens > 0:
                unpriced_models.add(model_name)
    return SessionUsageSummary(
        total=total,
        by_role=sort_usage_map(by_role),
        by_model=sort_usage_map(by_model),
        by_node=sort_usage_map(dict(by_node or {})),
        member_watermarks=dict(member_watermarks or {}),
        members=tuple(ordered_members),
        unpriced_models=tuple(sorted(unpriced_models)),
        active_seconds=active_seconds,
        experiment_seconds=experiment_seconds,
        experiment_unit_seconds=experiment_unit_seconds,
    )


def session_overhead_usage(summary: SessionUsageSummary) -> TokenUsage:
    """Return unattributed session-level usage (`total - sum(by_node)`, e.g. Coordinator/Watchdog/study)."""
    attributed = TokenUsage()
    for node_usage in summary.by_node.values():
        attributed = attributed.add(node_usage)
    return summary.total.subtract(attributed)


def latest_member_prompt_tokens(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    harness: str,
) -> int:
    """Return the active native conversation's latest single-call prompt size in tokens, or `0`.

    Called by `BaseAgent.latest_prompt_tokens` at clean round/wave boundaries to decide whether
    to archive a bloated conversation via `AgentRuntime.reset_conversation()`. Inspects only the
    active conversation binding (ignoring `.history-ids`, `.history-sessions`, `archive-*.jsonl`,
    and `codex_thread_history`) so a freshly reset member immediately reports `0`.
    """
    short = {"antigravity": "agy", "claude_code": "claude"}.get(harness.strip().lower(), harness.strip().lower())
    harnesses_root = (
        session_directory.resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.HARNESSES_DIR_NAME
    )
    stem = encode_member_stem(workgroup_name, agent_name)

    if short == "pi":
        transcript = resolve_active_pi_transcript(harnesses_root / "pi" / stem)
        if transcript is None:
            return 0
        latest = 0
        for record in iter_jsonl_dicts(transcript):
            msg = record.get("message")
            if isinstance(msg, dict) and msg.get("role") == "assistant" and isinstance(usage := msg.get("usage"), dict):
                latest = int_field(usage, "input") + int_field(usage, "cacheRead") + int_field(usage, "cacheWrite")
        return max(0, latest)

    if short == "claude":
        claude_dir = harnesses_root / "claude"
        session_entry = claude_dir / f"{stem}.session"
        if not session_entry.is_file():
            return 0
        try:
            binding = json.loads(session_entry.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        if not isinstance(binding, dict) or not isinstance(conv_id := binding.get("id"), str) or not conv_id:
            return 0
        owned = claude_dir / "projects" / "agents" / stem / f"{conv_id}.jsonl"
        link = binding.get("transcript_link")
        transcript = (
            owned
            if owned.is_file()
            else (Path(link) if isinstance(link, str) and Path(link).is_file() else None)
        )
        if transcript is None:
            return 0
        latest = 0
        for record in iter_jsonl_dicts(transcript):
            msg = record.get("message")
            if isinstance(msg, dict) and isinstance(usage := msg.get("usage"), dict):
                latest = (
                    int_field(usage, "input_tokens")
                    + int_field(usage, "cache_read_input_tokens")
                    + int_field(usage, "cache_creation_input_tokens")
                )
        return max(0, latest)

    if short == "codex":
        id_file = harnesses_root / "codex" / f"{stem}.id"
        if not id_file.is_file():
            return 0
        from fore_rsi.agent_runtimes.codex.threads import CodexThread, open_thread_index

        try:
            saved_tid = id_file.read_text(encoding="utf-8").strip()
            if not saved_tid:
                return 0
            with open_thread_index() as index:
                row = index.execute(
                    "SELECT thread_id, codex_home, sqlite_home, log_dir FROM codex_threads "
                    "WHERE workflow = ? AND member = ?",
                    (str(session_directory.resolve()), id_file.name),
                ).fetchone()
            if row is None or row[0] != saved_tid:
                return 0
            thread_id, codex_home, sqlite_home, log_dir = row
            home = Path(codex_home)
            rollouts = CodexThread(
                id=thread_id,
                rollout=home / "sessions" / f"rollout-{thread_id}.jsonl",
                home=home,
                sqlite_home=Path(sqlite_home),
                log_dir=log_dir,
            ).record_files()
        except (OSError, sqlite3.Error, ValueError):
            return 0
        latest = 0
        for rollout in rollouts:
            if rollout.suffix != ".jsonl":
                continue
            for record in iter_jsonl_dicts(rollout):
                payload = record.get("payload")
                if (
                    record.get("type") == "event_msg"
                    and isinstance(payload, dict)
                    and payload.get("type") == "token_count"
                    and isinstance(info := payload.get("info"), dict)
                    and isinstance(last := info.get("last_token_usage"), dict)
                ):
                    latest = int_field(last, "input_tokens")
        return max(0, latest)

    if short == "agy":
        id_file = harnesses_root / "agy" / f"{stem}.id"
        if not id_file.is_file():
            return 0
        try:
            conv_id = id_file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return 0
        if not conv_id or (tp := find_agy_transcript(conv_id)) is None:
            return 0
        latest = 0
        for record in iter_jsonl_dicts(tp):
            if record.get("type") == "PLANNER_RESPONSE":
                latest = (
                    int_field(record, "input_tokens")
                    + int_field(record, "cache_read_tokens")
                    + int_field(record, "cache_write_tokens")
                )
        return max(0, latest)

    return 0


def save_session_usage(session_directory: Path, summary: SessionUsageSummary) -> Path:
    """Persist `summary` atomically to `<session>/runtime/usage.json`."""
    path = usage_record_path(session_directory)
    write_private_text(path, json.dumps(summary.to_dict(), indent=2, ensure_ascii=False) + "\n")
    return path


def read_saved_session_usage(session_directory: Path) -> SessionUsageSummary | None:
    """Read `<session>/runtime/usage.json` if present and well-formed, returning `None` otherwise."""
    path = usage_record_path(session_directory)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return SessionUsageSummary.from_dict(raw) if isinstance(raw, dict) else None


def usage_record_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/usage.json`."""
    return (
        session_directory.resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.USAGE_RECORD_NAME
    )


def format_token_count(tokens: int) -> str:
    """Format `tokens` compactly (`0`, `850`, `42.5K`, `3.18M`, `1.04B`)."""
    if tokens >= 1_000_000_000:
        return f"{tokens / 1_000_000_000:.2f}B"
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.2f}M" if tokens < 10_000_000 else f"{tokens / 1_000_000:.1f}M"
    if tokens >= 1_000:
        return f"{tokens / 1_000:.1f}K" if tokens < 100_000 else f"{tokens / 1_000:.0f}K"
    return str(tokens)


def format_usd(amount: float, *, partial: bool = False) -> str:
    """Format USD cost clearly (`$0.00`, `$0.0042`, `$0.42`, `$12.80`), appending `+` if `partial`."""
    suffix = "+" if partial else ""
    if amount <= 0.0:
        return f"$0.00{suffix}"
    if amount < 0.01:
        return f"${amount:.4f}{suffix}" if amount < 0.001 else f"${amount:.3f}{suffix}"
    return f"${amount:.2f}{suffix}"


# ------------------------------------------------------------------
# Per-harness transcript scanners and fork-seed deduplication
# ------------------------------------------------------------------


class MemberAccumulator:
    """Accumulate normalized model calls into an immutable `MemberUsage` snapshot."""

    def __init__(self, workgroup: str, agent: str, role: str, harness: str) -> None:
        """Initialize per-model token accumulators for `(workgroup, agent)` on `harness`."""
        self.workgroup = workgroup
        self.agent = agent
        self.role = role
        self.harness = harness
        self.by_model: dict[str, TokenUsage] = defaultdict(TokenUsage)
        self.model_order: list[str] = []

    def add_call(
        self,
        model: str | None,
        *,
        input_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        output_tokens: int,
        provider_cost_usd: float | None = None,
        pricing_overrides: Mapping[str, ModelPricing],
    ) -> None:
        """Record one unique model call if it consumed tokens or reported positive cost."""
        inp, cr, cw, out = (
            max(0, input_tokens),
            max(0, cache_read_tokens),
            max(0, cache_write_tokens),
            max(0, output_tokens),
        )
        total_tok = inp + cr + cw + out
        if total_tok == 0 and not (provider_cost_usd and provider_cost_usd > 0.0):
            return
        clean_model = model.strip() if model and model.strip() else None
        label = clean_model or f"{self.harness}:default"
        cost, is_priced = estimate_call_cost(
            clean_model,
            input_tokens=inp,
            cache_read_tokens=cr,
            cache_write_tokens=cw,
            output_tokens=out,
            provider_cost_usd=provider_cost_usd,
            custom_pricing=pricing_overrides,
        )
        call_usage = TokenUsage(
            turns=1,
            input_tokens=inp,
            cache_read_tokens=cr,
            cache_write_tokens=cw,
            output_tokens=out,
            cost_usd=cost,
            priced_tokens=total_tok if is_priced else 0,
            unpriced_tokens=0 if is_priced else total_tok,
        )
        if label not in self.by_model:
            self.model_order.append(label)
        self.by_model[label] = self.by_model[label].add(call_usage)

    def build(self) -> MemberUsage:
        """Finalize accumulated calls into a `MemberUsage`."""
        total = TokenUsage()
        for usage in self.by_model.values():
            total = total.add(usage)
        return MemberUsage(
            workgroup=self.workgroup,
            agent=self.agent,
            role=self.role,
            harness=self.harness,
            models=tuple(self.model_order),
            usage=total,
            by_model=dict(self.by_model),
        )


def collect_pi_members(
    session_dir: Path,
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan `runtime/harnesses/pi/member-*` directories across archived and active `.jsonl` files."""
    pi_dir = harnesses_root / "pi"
    if not pi_dir.is_dir():
        return []
    seed_id_cache: dict[Path, set[str]] = {}
    results: list[MemberUsage] = []
    for entry in sorted(pi_dir.iterdir()):
        if not entry.is_dir():
            continue
        parsed = decode_member_entry(entry.name)
        if parsed is None or parsed[2] is not None:
            continue
        workgroup, agent, _ = parsed
        member = collect_single_pi_member(
            entry,
            workgroup,
            agent,
            role_lookup,
            pricing_overrides,
            pricing_sig=pricing_sig,
            seed_id_cache=seed_id_cache,
        )
        if member is not None:
            results.append(member)
    return results


def collect_single_pi_member(
    entry: Path,
    workgroup: str,
    agent: str,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
    seed_id_cache: dict[Path, set[str]],
) -> MemberUsage | None:
    """Scan one Pi member directory (`archive-*.jsonl` + `session.jsonl`) with seed deduplication."""
    if not entry.is_dir():
        return None
    role = infer_role_name(agent, role_lookup)
    transcripts, seed_ids = resolve_pi_transcripts(entry, seed_id_cache)
    if not transcripts:
        return None
    cache_key = (
        "pi",
        entry,
        tuple((tp, stat_sig(tp)) for tp in transcripts),
        stat_sig(entry / "fork.json"),
        stat_sig(entry / "archived-seeds.txt"),
        len(seed_ids),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    acc = MemberAccumulator(workgroup, agent, role, "pi")
    by_id: dict[tuple[str, str], dict[str, object]] = {}
    for transcript in transcripts:
        for idx, record in enumerate(iter_jsonl_dicts(transcript)):
            entry_id = str(record.get("id") or f"line-{idx}")
            if entry_id in seed_ids:
                continue
            msg = record.get("message")
            if (
                isinstance(msg, dict)
                and msg.get("role") == "assistant"
                and isinstance(msg.get("usage"), dict)
            ):
                by_id[(transcript.name, entry_id)] = msg

    for msg in by_id.values():
        usage = msg["usage"]
        assert isinstance(usage, dict)
        cost_obj = usage.get("cost")
        raw_cost = (
            float(cost_obj["total"])
            if isinstance(cost_obj, dict) and isinstance(cost_obj.get("total"), (int, float))
            else None
        )
        model_id, provider = msg.get("model"), msg.get("provider")
        model_str = (
            f"{provider}/{model_id}"
            if isinstance(provider, str)
            and provider
            and isinstance(model_id, str)
            and model_id
            and "/" not in model_id
            else (str(model_id) if isinstance(model_id, str) else None)
        )
        acc.add_call(
            model_str,
            input_tokens=int_field(usage, "input"),
            cache_read_tokens=int_field(usage, "cacheRead"),
            cache_write_tokens=int_field(usage, "cacheWrite"),
            output_tokens=int_field(usage, "output"),
            provider_cost_usd=raw_cost,
            pricing_overrides=pricing_overrides,
        )
    built = acc.build()
    kept = built if (built.usage.total_tokens > 0 or built.usage.cost_usd > 0.0) else None
    store_cached_member(cache_key, kept)
    return kept


def collect_claude_members(
    session_dir: Path,
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan `runtime/harnesses/claude` active and archived member transcripts with stream/fork dedup."""
    claude_dir = harnesses_root / "claude"
    if not claude_dir.is_dir():
        return []
    stems: dict[str, tuple[str, str]] = {}
    for entry in claude_dir.iterdir():
        if not entry.is_file():
            continue
        parsed = decode_member_entry(entry.name)
        if parsed is not None and parsed[2] in ("session", "history-sessions"):
            ext = parsed[2]
            stem = entry.name[: -(len(ext) + 1)]
            stems[stem] = (parsed[0], parsed[1])
    projects_agents = claude_dir / "projects" / "agents"
    if projects_agents.is_dir():
        for proj_dir in projects_agents.iterdir():
            if not proj_dir.is_dir():
                continue
            parsed = decode_member_entry(proj_dir.name)
            if parsed is not None and parsed[2] is None:
                stems.setdefault(proj_dir.name, (parsed[0], parsed[1]))

    seed_msg_cache: dict[Path, set[str]] = {}
    results: list[MemberUsage] = []
    for member_stem in sorted(stems):
        workgroup, agent = stems[member_stem]
        member = collect_single_claude_member(
            claude_dir,
            member_stem,
            workgroup,
            agent,
            role_lookup,
            pricing_overrides,
            pricing_sig=pricing_sig,
            seed_msg_cache=seed_msg_cache,
        )
        if member is not None:
            results.append(member)
    return results


def collect_single_claude_member(
    claude_dir: Path,
    member_stem: str,
    workgroup: str,
    agent: str,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
    seed_msg_cache: dict[Path, set[str]],
) -> MemberUsage | None:
    """Scan all rotated `<uuid>.jsonl`, `.history-sessions`, and subagent transcripts for one Claude member."""
    if not claude_dir.is_dir():
        return None
    entry = claude_dir / f"{member_stem}.session"
    history_entry = claude_dir / f"{member_stem}.history-sessions"
    bindings: list[dict[str, object]] = []
    if history_entry.is_file():
        with suppress(OSError, ValueError):
            for raw_line in history_entry.read_text(encoding="utf-8").splitlines():
                if raw_line.strip():
                    parsed_hist = json.loads(raw_line)
                    if isinstance(parsed_hist, dict):
                        bindings.append(parsed_hist)
    if entry.is_file():
        with suppress(OSError, ValueError):
            raw_binding = json.loads(entry.read_text(encoding="utf-8"))
            if isinstance(raw_binding, dict):
                bindings.append(raw_binding)

    seed_msg_ids: set[str] = set()
    for binding in bindings:
        if isinstance(fork_src := binding.get("fork_transcript"), str) and fork_src:
            seed_path = Path(fork_src)
            if seed_path not in seed_msg_cache:
                seed_msg_cache[seed_path] = read_claude_message_ids(seed_path)
            seed_msg_ids |= seed_msg_cache[seed_path]

    agent_proj_dir = claude_dir / "projects" / "agents" / member_stem
    seen_root_paths: set[Path] = set()
    root_transcripts: list[Path] = []
    if agent_proj_dir.is_dir():
        for root_file in sorted(agent_proj_dir.glob("*.jsonl")):
            if root_file.is_file():
                resolved_root = root_file.resolve()
                seen_root_paths.add(resolved_root)
                root_transcripts.append(root_file)
    subagent_dirs: list[Path] = []
    if agent_proj_dir.is_dir():
        for conv_subdir in sorted(agent_proj_dir.iterdir()):
            if conv_subdir.is_dir():
                subagent_dirs.append(conv_subdir / "subagents")
    for binding in bindings:
        link = binding.get("transcript_link")
        if isinstance(link, str) and link:
            link_path = Path(link)
            if link_path.is_file() and link_path.resolve() not in seen_root_paths:
                seen_root_paths.add(link_path.resolve())
                root_transcripts.append(link_path)
            if isinstance(conv_id := binding.get("id"), str) and conv_id:
                subagent_dirs.append(link_path.parent / conv_id / "subagents")
    if not root_transcripts:
        return None

    seen_sub_paths: set[Path] = set()
    subagent_transcripts: list[Path] = []
    for sub_dir in subagent_dirs:
        if not sub_dir.is_dir():
            continue
        for sub_file in sorted(sub_dir.glob("*.jsonl")):
            if not sub_file.is_file():
                continue
            resolved_sub = sub_file.resolve()
            if resolved_sub not in seen_sub_paths:
                seen_sub_paths.add(resolved_sub)
                subagent_transcripts.append(sub_file)

    role = infer_role_name(agent, role_lookup)
    cache_key = (
        "claude",
        entry,
        stat_sig(entry),
        stat_sig(history_entry),
        tuple((p, stat_sig(p)) for p in root_transcripts),
        tuple((p, stat_sig(p)) for p in subagent_transcripts),
        len(seed_msg_ids),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    # Claude streams multiple JSONL rows per API response sharing `message.id`; retain the last row.
    responses: dict[tuple[str, str], tuple[dict[str, object], dict[str, object]]] = {}
    for tpath, exclude_seed in (
        *((root_path, True) for root_path in root_transcripts),
        *((sub_path, False) for sub_path in subagent_transcripts),
    ):
        for idx, record in enumerate(iter_jsonl_dicts(tpath)):
            msg = record.get("message")
            if not isinstance(msg, dict) or not isinstance(msg.get("usage"), dict):
                continue
            msg_id = str(msg.get("id") or record.get("uuid") or f"{tpath.name}:line-{idx}")
            if not (exclude_seed and msg_id in seed_msg_ids):
                responses[(tpath.name, msg_id)] = (record, msg)

    acc = MemberAccumulator(workgroup, agent, role, "claude")
    for record, msg in responses.values():
        usage = msg["usage"]
        assert isinstance(usage, dict)
        raw_cost = (
            float(record["costUSD"])
            if isinstance(record.get("costUSD"), (int, float))
            else None
        )
        model_str = str(msg["model"]) if isinstance(msg.get("model"), str) else None
        acc.add_call(
            model_str,
            input_tokens=int_field(usage, "input_tokens"),
            cache_read_tokens=int_field(usage, "cache_read_input_tokens"),
            cache_write_tokens=int_field(usage, "cache_creation_input_tokens"),
            output_tokens=int_field(usage, "output_tokens"),
            provider_cost_usd=raw_cost,
            pricing_overrides=pricing_overrides,
        )
    built = acc.build()
    kept = built if (built.usage.total_tokens > 0 or built.usage.cost_usd > 0.0) else None
    store_cached_member(cache_key, kept)
    return kept


def collect_codex_members(
    session_dir: Path,
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan registered and archived Codex rollout files via monotonic `total_token_usage` deltas."""
    codex_dir = harnesses_root / "codex"
    if not codex_dir.is_dir():
        return []
    seed_events = collect_codex_seed_events(session_dir, codex_dir)
    member_stems: dict[str, tuple[str, str]] = {}
    for entry in codex_dir.iterdir():
        if not entry.is_file():
            continue
        parsed = decode_member_entry(entry.name)
        if parsed is not None and parsed[2] == "id":
            member_stems[entry.stem] = (parsed[0], parsed[1])
    for hist_member in discover_codex_history_members(session_dir):
        parsed = decode_member_entry(hist_member)
        if parsed is not None and parsed[2] == "id":
            member_stems.setdefault(hist_member[:-3], (parsed[0], parsed[1]))

    results: list[MemberUsage] = []
    for member_stem in sorted(member_stems):
        workgroup, agent = member_stems[member_stem]
        member = collect_single_codex_member(
            session_dir,
            codex_dir,
            member_stem,
            workgroup,
            agent,
            role_lookup,
            pricing_overrides,
            pricing_sig=pricing_sig,
            seed_events=seed_events,
        )
        if member is not None:
            results.append(member)
    return results


def collect_single_codex_member(
    session_dir: Path,
    codex_dir: Path,
    member_stem: str,
    workgroup: str,
    agent: str,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
    seed_events: Iterable[tuple[str, int]] | None = None,
) -> MemberUsage | None:
    """Scan all archived and active rollout files for one Codex member."""
    if not codex_dir.is_dir():
        return None
    from fore_rsi.agent_runtimes.codex.threads import member_record_files

    entry = codex_dir / f"{member_stem}.id"
    rollouts = [p for p in member_record_files(session_dir, entry) if p.suffix == ".jsonl"]
    if not rollouts:
        return None
    resolved_seeds = (
        seed_events if seed_events is not None else collect_codex_seed_events(session_dir, codex_dir)
    )

    role = infer_role_name(agent, role_lookup)
    cache_key = (
        "codex",
        entry,
        stat_sig(entry),
        tuple((p, stat_sig(p)) for p in rollouts),
        len(resolved_seeds),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    acc = MemberAccumulator(workgroup, agent, role, "codex")
    current_model: str | None = None
    seen_events: set[tuple[str, int]] = set()
    for rollout in rollouts:
        # Reset cumulative baseline per rollout file so rotated threads (`reset_conversation`) sum cleanly,
        # while `seen_events` advances `prev_counts` across revert rollouts sharing earlier events.
        prev_counts = (0, 0, 0, 0, 0)
        for record in iter_jsonl_dicts(rollout):
            rec_type, payload = record.get("type"), record.get("payload")
            if not isinstance(payload, dict):
                continue
            if rec_type == "session_meta":
                base_inst = payload.get("base_instructions")
                prov = base_inst.get("provenance") if isinstance(base_inst, dict) else None
                if isinstance(prov, dict) and isinstance(prov.get("model"), str):
                    current_model = prov["model"]
            elif rec_type == "turn_context":
                if isinstance(payload.get("model"), str) and payload["model"]:
                    current_model = payload["model"]
            elif rec_type == "event_msg" and payload.get("type") == "token_count":
                info = payload.get("info")
                if not isinstance(info, dict) or not isinstance(
                    tot := info.get("total_token_usage"), dict
                ):
                    continue
                cur = (
                    int_field(tot, "input_tokens"),
                    int_field(tot, "cached_input_tokens"),
                    int_field(tot, "cache_write_input_tokens"),
                    int_field(tot, "output_tokens"),
                    int_field(tot, "total_tokens"),
                )
                sig = (str(record.get("timestamp") or ""), cur[4])
                if sig in seen_events:
                    prev_counts = cur
                    continue
                seen_events.add(sig)
                if sig in resolved_seeds:
                    prev_counts = cur
                    continue
                if cur[4] < prev_counts[4] and isinstance(
                    last := info.get("last_token_usage"), dict
                ):
                    d_in_raw = int_field(last, "input_tokens")
                    d_cr = int_field(last, "cached_input_tokens")
                    d_cw = int_field(last, "cache_write_input_tokens")
                    d_out = int_field(last, "output_tokens")
                elif cur[4] > prev_counts[4]:
                    d_in_raw = max(0, cur[0] - prev_counts[0])
                    d_cr = max(0, cur[1] - prev_counts[1])
                    d_cw = max(0, cur[2] - prev_counts[2])
                    d_out = max(0, cur[3] - prev_counts[3])
                else:
                    continue
                prev_counts = cur
                # Codex `input_tokens` includes `cached_input_tokens` + `cache_write_input_tokens`.
                acc.add_call(
                    current_model,
                    input_tokens=max(0, d_in_raw - d_cr - d_cw),
                    cache_read_tokens=d_cr,
                    cache_write_tokens=d_cw,
                    output_tokens=d_out,
                    pricing_overrides=pricing_overrides,
                )
    built = acc.build()
    kept = built if built.usage.total_tokens > 0 else None
    store_cached_member(cache_key, kept)
    return kept


def collect_agy_members(
    session_dir: Path,
    harnesses_root: Path,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    role_sig: tuple[tuple[str, str], ...] = (),
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> list[MemberUsage]:
    """Scan Antigravity `PLANNER_RESPONSE` entries across archived and active member conversations."""
    agy_dir = harnesses_root / "agy"
    if not agy_dir.is_dir():
        return []

    agy_sig = build_agy_dir_signature(agy_dir)
    agy_cache_key = (agy_dir, agy_sig, role_sig, pricing_sig)
    with JSONL_CACHE_LOCK:
        if (cached_agy := AGY_SESSION_USAGE_CACHE.get(agy_cache_key)) is not None:
            AGY_SESSION_USAGE_CACHE.move_to_end(agy_cache_key)
            return list(cached_agy)

    seed_root_steps, seed_sub_steps, _ = collect_agy_seed_steps(agy_dir)

    discovered: dict[tuple[str, str], Path] = {}
    for entry in agy_dir.iterdir():
        if not entry.is_file():
            continue
        parsed = decode_member_entry(entry.name)
        if parsed is None or parsed[2] not in ("id", "history-ids"):
            continue
        workgroup, agent, _ = parsed
        stem = encode_member_stem(workgroup, agent)
        discovered.setdefault((workgroup, agent), agy_dir / f"{stem}.id")
    member_entries = [
        (agy_workgroup_rank(wg), wg, ag, id_path)
        for (wg, ag), id_path in discovered.items()
    ]
    member_entries.sort(key=lambda item: (item[0], item[1], item[2]))

    claimed_steps: set[tuple[object, ...]] = set()
    claimed_seed_roles: set[str] = set()
    results: list[MemberUsage] = []
    for wg_rank, workgroup, agent, entry in member_entries:
        conv_id = (
            entry.read_text(encoding="utf-8", errors="replace").strip()
            if entry.is_file()
            else ""
        )
        history_file = entry.with_suffix(".history-ids")
        history_cids = (
            [
                line.strip()
                for line in history_file.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.strip()
            ]
            if history_file.is_file()
            else []
        )
        if not conv_id and not history_cids:
            continue

        seed_file = entry.with_suffix(".seed-id")
        seed_conv_id = (
            seed_file.read_text(encoding="utf-8", errors="replace").strip()
            if seed_file.is_file()
            else ""
        )
        role = infer_role_name(agent, role_lookup)
        is_seed_origin = (bool(seed_conv_id) or wg_rank <= 4) and role not in claimed_seed_roles
        if is_seed_origin:
            claimed_seed_roles.add(role)

        acp_cost_usd = read_acp_usd_cost(entry.with_suffix(".cost.json"))
        root_cids = tuple(
            cid for cid in dict.fromkeys((seed_conv_id, *history_cids, conv_id)) if cid
        )
        root_sources = [
            (cid, tp) for cid in root_cids if (tp := find_agy_transcript(cid)) is not None
        ]
        sub_sources = [
            (sub_id, sub_tp)
            for sub_id in discover_agy_descendant_ids(root_cids)
            if (sub_tp := find_agy_transcript(sub_id)) is not None
        ]
        if not root_sources and not sub_sources and acp_cost_usd is None:
            continue

        acc = MemberAccumulator(workgroup, agent, role, "agy")
        if root_sources or sub_sources:
            steps: dict[tuple[object, ...], dict[str, object]] = {}
            for cid, tp in root_sources:
                norm_cid = cid.lower()
                is_seed_file = bool(seed_conv_id) and norm_cid == seed_conv_id.lower()
                for idx, record in enumerate(iter_jsonl_dicts(tp)):
                    if record.get("type") != "PLANNER_RESPONSE":
                        continue
                    pair = (record.get("step_index", idx), record.get("created_at", idx))
                    in_seed = is_seed_file or pair in seed_root_steps
                    if not is_seed_origin and in_seed:
                        continue
                    step_key: tuple[object, ...] = (
                        ("seed", role, pair[0], pair[1])
                        if in_seed
                        else ("member", norm_cid, pair[0], pair[1])
                    )
                    if step_key in claimed_steps:
                        continue
                    steps[step_key] = record
            for sub_id, sub_tp in sub_sources:
                for idx, record in enumerate(iter_jsonl_dicts(sub_tp)):
                    if record.get("type") != "PLANNER_RESPONSE":
                        continue
                    sub_key: tuple[object, ...] = (
                        "subagent",
                        sub_id,
                        record.get("step_index", idx),
                        record.get("created_at", idx),
                    )
                    if not is_seed_origin and (
                        sub_id,
                        record.get("step_index", idx),
                        record.get("created_at", idx),
                    ) in seed_sub_steps:
                        continue
                    if sub_key in claimed_steps:
                        continue
                    steps[sub_key] = record
            claimed_steps.update(steps.keys())
            for record in steps.values():
                model_str = str(record["model"]) if isinstance(record.get("model"), str) else None
                acc.add_call(
                    model_str,
                    input_tokens=int_field(record, "input_tokens"),
                    cache_read_tokens=int_field(record, "cache_read_tokens"),
                    cache_write_tokens=int_field(record, "cache_write_tokens"),
                    output_tokens=int_field(record, "output_tokens"),
                    pricing_overrides=pricing_overrides,
                )
        built = acc.build()
        if (
            acp_cost_usd is not None
            and not built.usage.fully_priced
            and acp_cost_usd > built.usage.cost_usd
        ):
            built = replace(
                built,
                usage=replace(
                    built.usage,
                    cost_usd=acp_cost_usd,
                    priced_tokens=built.usage.total_tokens,
                    unpriced_tokens=0,
                ),
            )
        if built.usage.total_tokens > 0 or built.usage.cost_usd > 0.0:
            results.append(built)
    with JSONL_CACHE_LOCK:
        AGY_SESSION_USAGE_CACHE[agy_cache_key] = tuple(results)
        AGY_SESSION_USAGE_CACHE.move_to_end(agy_cache_key)
        while len(AGY_SESSION_USAGE_CACHE) > 256:
            AGY_SESSION_USAGE_CACHE.popitem(last=False)
    return results


def collect_single_agy_member(
    agy_dir: Path,
    member_stem: str,
    workgroup: str,
    agent: str,
    role_lookup: Mapping[str, str],
    pricing_overrides: Mapping[str, ModelPricing],
    *,
    pricing_sig: tuple[tuple[str, ModelPricing], ...] = (),
) -> MemberUsage | None:
    """Scan archived and active transcripts for one Antigravity member in O(1) fleet time."""
    if not agy_dir.is_dir():
        return None
    entry = agy_dir / f"{member_stem}.id"
    history_file = entry.with_suffix(".history-ids")
    seed_file = entry.with_suffix(".seed-id")
    cost_file = entry.with_suffix(".cost.json")

    conv_id = (
        entry.read_text(encoding="utf-8", errors="replace").strip()
        if entry.is_file()
        else ""
    )
    history_cids = (
        [
            line.strip()
            for line in history_file.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
        if history_file.is_file()
        else []
    )
    if not conv_id and not history_cids:
        return None

    seed_conv_id = (
        seed_file.read_text(encoding="utf-8", errors="replace").strip()
        if seed_file.is_file()
        else ""
    )
    seed_root_steps, seed_sub_steps, has_explicit_seed_id = collect_agy_seed_steps(agy_dir)
    suffix_match = AGENT_NUMBER_SUFFIX_RE.search(agent)
    is_primary_member = suffix_match is None or int(suffix_match[1]) == 1
    is_seed_origin = bool(seed_conv_id) or (
        not has_explicit_seed_id and agy_workgroup_rank(workgroup) <= 4 and is_primary_member
    )

    acp_cost_usd = read_acp_usd_cost(cost_file)
    root_cids = tuple(
        cid for cid in dict.fromkeys((seed_conv_id, *history_cids, conv_id)) if cid
    )
    root_sources = [
        (cid, tp) for cid in root_cids if (tp := find_agy_transcript(cid)) is not None
    ]
    sub_sources = [
        (sub_id, sub_tp)
        for sub_id in discover_agy_descendant_ids(root_cids)
        if (sub_tp := find_agy_transcript(sub_id)) is not None
    ]
    if not root_sources and not sub_sources and acp_cost_usd is None:
        return None

    role = infer_role_name(agent, role_lookup)
    cache_key = (
        "agy",
        entry,
        stat_sig(entry),
        stat_sig(history_file),
        stat_sig(seed_file),
        stat_sig(cost_file),
        tuple((cid, stat_sig(tp)) for cid, tp in root_sources),
        tuple((sid, stat_sig(tp)) for sid, tp in sub_sources),
        is_seed_origin,
        len(seed_root_steps),
        len(seed_sub_steps),
        role,
        pricing_sig,
    )
    found, cached_member = lookup_cached_member(cache_key)
    if found:
        return cached_member

    acc = MemberAccumulator(workgroup, agent, role, "agy")
    if root_sources or sub_sources:
        steps: dict[tuple[object, ...], dict[str, object]] = {}
        for cid, tp in root_sources:
            norm_cid = cid.lower()
            is_seed_file = bool(seed_conv_id) and norm_cid == seed_conv_id.lower()
            for idx, record in enumerate(iter_jsonl_dicts(tp)):
                if record.get("type") != "PLANNER_RESPONSE":
                    continue
                pair = (record.get("step_index", idx), record.get("created_at", idx))
                in_seed = is_seed_file or pair in seed_root_steps
                if not is_seed_origin and in_seed:
                    continue
                step_key: tuple[object, ...] = (
                    ("seed", role, pair[0], pair[1])
                    if in_seed
                    else ("member", norm_cid, pair[0], pair[1])
                )
                steps[step_key] = record
        for sub_id, sub_tp in sub_sources:
            for idx, record in enumerate(iter_jsonl_dicts(sub_tp)):
                if record.get("type") != "PLANNER_RESPONSE":
                    continue
                if not is_seed_origin and (
                    sub_id,
                    record.get("step_index", idx),
                    record.get("created_at", idx),
                ) in seed_sub_steps:
                    continue
                sub_key: tuple[object, ...] = (
                    "subagent",
                    sub_id,
                    record.get("step_index", idx),
                    record.get("created_at", idx),
                )
                steps[sub_key] = record
        for record in steps.values():
            model_str = str(record["model"]) if isinstance(record.get("model"), str) else None
            acc.add_call(
                model_str,
                input_tokens=int_field(record, "input_tokens"),
                cache_read_tokens=int_field(record, "cache_read_tokens"),
                cache_write_tokens=int_field(record, "cache_write_tokens"),
                output_tokens=int_field(record, "output_tokens"),
                pricing_overrides=pricing_overrides,
            )
    built = acc.build()
    if (
        acp_cost_usd is not None
        and not built.usage.fully_priced
        and acp_cost_usd > built.usage.cost_usd
    ):
        built = replace(
            built,
            usage=replace(
                built.usage,
                cost_usd=acp_cost_usd,
                priced_tokens=built.usage.total_tokens,
                unpriced_tokens=0,
            ),
        )
    kept = built if (built.usage.total_tokens > 0 or built.usage.cost_usd > 0.0) else None
    store_cached_member(cache_key, kept)
    return kept


# ------------------------------------------------------------------
# Serialization, duration, and transcript parsing helpers
# ------------------------------------------------------------------


def parse_usage_map(raw: object) -> dict[str, TokenUsage]:
    """Parse a JSON mapping of `{label: TokenUsage}` entries."""
    if not isinstance(raw, Mapping):
        return {}
    return {
        key: TokenUsage.from_dict(val)
        for key, val in raw.items()
        if isinstance(key, str) and isinstance(val, Mapping)
    }


def sort_usage_map(mapping: Mapping[str, TokenUsage]) -> dict[str, TokenUsage]:
    """Return `mapping` ordered by descending total tokens, then key."""
    return dict(sorted(mapping.items(), key=lambda pair: (-pair[1].total_tokens, pair[0])))


def read_active_elapsed_seconds(
    session_dir: Path,
    explicit_seconds: float | None,
    saved: SessionUsageSummary | None,
) -> float | None:
    """Resolve active runtime seconds from `explicit_seconds`, `task/elapsed.json`, or `saved`."""
    if explicit_seconds is not None:
        return explicit_seconds
    elapsed_file = session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task" / "elapsed.json"
    if elapsed_file.is_file():
        try:
            raw_elapsed = json.loads(elapsed_file.read_text(encoding="utf-8")).get("elapsed_seconds")
            if isinstance(raw_elapsed, (int, float)) and raw_elapsed > 0:
                return float(raw_elapsed)
        except (OSError, ValueError):
            pass
    return saved.active_seconds if saved is not None else None


def sum_experiment_compute(
    items: Sequence[ExplorationItem] | None,
    saved: SessionUsageSummary | None,
) -> tuple[int, int]:
    """Return `(wall_seconds, unit_seconds)` across `items`, preserving higher `saved` totals."""
    wall_seconds = 0
    unit_seconds = 0
    if items is not None:
        for item in items:
            item_secs = sum(item.prior_stage_durations) + (item.experiment_duration_seconds or 0)
            if item_secs > 0:
                wall_seconds += item_secs
                unit_seconds += item_secs * max(1, item.required_units)
    if saved is not None:
        wall_seconds = max(wall_seconds, saved.experiment_seconds)
        unit_seconds = max(unit_seconds, saved.experiment_unit_seconds)
    return (wall_seconds, unit_seconds)


def resolve_active_pi_transcript(member_dir: Path) -> Path | None:
    """Return the currently bound Pi `.jsonl` transcript, ignoring `archive-*.jsonl` rotations."""
    if not member_dir.is_dir():
        return None
    fork_file = member_dir / "fork.json"
    if fork_file.is_file():
        with suppress(OSError, ValueError):
            fork_meta = json.loads(fork_file.read_text(encoding="utf-8"))
            if isinstance(fork_meta, dict) and isinstance(rec_name := fork_meta.get("record_file"), str) and rec_name:
                candidate = member_dir / rec_name
                if candidate.is_file():
                    return candidate
        return None
    session_file = member_dir / "session.jsonl"
    return session_file if session_file.is_file() else None


def resolve_pi_transcripts(
    member_dir: Path,
    seed_id_cache: dict[Path, set[str]],
) -> tuple[tuple[Path, ...], set[str]]:
    """Locate all archived and active `.jsonl` transcripts for a Pi member plus `seed_entry_ids`."""
    seed_ids: set[str] = set()
    explicit_record: Path | None = None
    fork_file = member_dir / "fork.json"
    if fork_file.is_file():
        try:
            fork_meta = json.loads(fork_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            fork_meta = {}
        if isinstance(fork_meta, dict):
            if isinstance(raw_seed := fork_meta.get("seed"), str) and raw_seed:
                seed_path = Path(raw_seed)
                if seed_path not in seed_id_cache:
                    seed_id_cache[seed_path] = read_pi_entry_ids(seed_path)
                seed_ids = seed_id_cache[seed_path]
            if isinstance(rec_name := fork_meta.get("record_file"), str) and rec_name:
                candidate = member_dir / rec_name
                if candidate.is_file():
                    explicit_record = candidate

    seeds_file = member_dir / "archived-seeds.txt"
    if seeds_file.is_file():
        with suppress(OSError):
            for raw_seed in seeds_file.read_text(encoding="utf-8").splitlines():
                if raw_seed.strip():
                    seed_path = Path(raw_seed.strip())
                    if seed_path not in seed_id_cache:
                        seed_id_cache[seed_path] = read_pi_entry_ids(seed_path)
                    seed_ids = seed_ids | seed_id_cache[seed_path]

    transcripts: list[Path] = [p for p in sorted(member_dir.glob("*.jsonl")) if p.is_file()]
    if explicit_record is not None and explicit_record not in transcripts:
        transcripts.append(explicit_record)
    return (tuple(transcripts), seed_ids)


def collect_codex_seed_events(session_dir: Path, codex_dir: Path) -> frozenset[tuple[str, int]]:
    """Collect cached `(timestamp, total_tokens)` signatures from Codex `snapshot-*.id` rollouts."""
    snaps = tuple(sorted(codex_dir.glob("snapshot-*.id")))
    if not snaps:
        return frozenset()
    cache_key = (session_dir, tuple((snap, stat_sig(snap)) for snap in snaps))
    with JSONL_CACHE_LOCK:
        if (cached := CODEX_SEED_CACHE.get(cache_key)) is not None:
            CODEX_SEED_CACHE.move_to_end(cache_key)
            return cached

    from fore_rsi.agent_runtimes.codex.threads import member_record_files

    seed_events: set[tuple[str, int]] = set()
    for snap in snaps:
        for rollout in member_record_files(session_dir, snap):
            if rollout.suffix == ".jsonl":
                for record in iter_jsonl_dicts(rollout):
                    if (sig := codex_token_signature(record)) is not None:
                        seed_events.add(sig)
    frozen = frozenset(seed_events)
    with JSONL_CACHE_LOCK:
        CODEX_SEED_CACHE[cache_key] = frozen
        CODEX_SEED_CACHE.move_to_end(cache_key)
        while len(CODEX_SEED_CACHE) > 256:
            CODEX_SEED_CACHE.popitem(last=False)
    return frozen


def discover_codex_history_members(session_dir: Path) -> tuple[str, ...]:
    """Return `member-*.id` names recorded in `codex_thread_history` for `session_dir` if present."""
    from fore_rsi.agent_runtimes.codex.threads import open_thread_index

    with suppress(OSError, sqlite3.Error), open_thread_index() as index:
        rows = index.execute(
            "SELECT DISTINCT member FROM codex_thread_history WHERE workflow = ?",
            (str(session_dir),),
        ).fetchall()
        return tuple(str(row[0]) for row in rows if row and isinstance(row[0], str))
    return ()


def encode_member_stem(workgroup: str, agent: str) -> str:
    """Encode `(workgroup, agent)` into `member-<workgroup_hex>-<agent_hex>`."""
    return f"member-{workgroup.encode('utf-8').hex()}-{agent.encode('utf-8').hex()}"


def codex_token_signature(record: Mapping[str, object]) -> tuple[str, int] | None:
    """Return `(timestamp, total_tokens)` for a Codex `token_count` event, or `None`."""
    payload = record.get("payload")
    if (
        record.get("type") == "event_msg"
        and isinstance(payload, dict)
        and payload.get("type") == "token_count"
        and isinstance(info := payload.get("info"), dict)
        and isinstance(tot := info.get("total_token_usage"), dict)
    ):
        return (str(record.get("timestamp") or ""), int_field(tot, "total_tokens"))
    return None


def read_acp_usd_cost(cost_file: Path) -> float | None:
    """Read a positive USD cost amount from an Antigravity `.cost.json` file if present."""
    if not cost_file.is_file():
        return None
    try:
        cost_data = json.loads(cost_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        isinstance(cost_data, dict)
        and str(cost_data.get("currency") or "").upper() == "USD"
        and isinstance(cost_data.get("amount"), (int, float))
        and cost_data["amount"] > 0
    ):
        return float(cost_data["amount"])
    return None


def decode_member_entry(filename: str) -> tuple[str, str, str | None] | None:
    """Decode `member-<workgroup_hex>-<agent_hex>[.<ext>]` into `(workgroup, agent, ext)`."""
    match = MEMBER_ENTRY_RE.match(filename)
    if match is None:
        return None
    try:
        workgroup = bytes.fromhex(match[1]).decode("utf-8")
        agent = bytes.fromhex(match[2]).decode("utf-8")
    except ValueError:
        return None
    return (workgroup, agent, match[3])


def infer_role_name(agent_name: str, role_lookup: Mapping[str, str]) -> str:
    """Resolve `agent_name` (`explorer-1`, `coordinator`) to its canonical role title (`Explorer`)."""
    stem = AGENT_NUMBER_SUFFIX_RE.sub("", agent_name.strip())
    lowered = stem.lower()
    if lowered in role_lookup:
        return role_lookup[lowered]
    if lowered in BUILTIN_ROLE_NAMES:
        return BUILTIN_ROLE_NAMES[lowered]
    return stem.replace("_", " ").replace("-", " ").title() or agent_name


MAX_CACHED_TRANSCRIPTS = 16_384
JSONL_CACHE_LOCK = threading.Lock()
JSONL_USAGE_CACHE: OrderedDict[Path, tuple[int, int, list[dict[str, object]]]] = OrderedDict()
MEMBER_USAGE_CACHE: OrderedDict[tuple[object, ...], MemberUsage | None] = OrderedDict()
AGY_SESSION_USAGE_CACHE: OrderedDict[tuple[object, ...], tuple[MemberUsage, ...]] = OrderedDict()
CODEX_SEED_CACHE: OrderedDict[tuple[object, ...], frozenset[tuple[str, int]]] = OrderedDict()
AGY_SEED_CACHE: OrderedDict[
    tuple[object, ...],
    tuple[frozenset[tuple[object, object]], frozenset[tuple[str, object, object]], bool],
] = OrderedDict()


def stat_sig(path: Path) -> tuple[int, int] | None:
    """Return `(st_mtime_ns, st_size)` for `path`, or `None` when absent."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def lookup_cached_member(key: tuple[object, ...]) -> tuple[bool, MemberUsage | None]:
    """Look up a previously computed `MemberUsage` snapshot by file-stat signature."""
    with JSONL_CACHE_LOCK:
        if key in MEMBER_USAGE_CACHE:
            MEMBER_USAGE_CACHE.move_to_end(key)
            return True, MEMBER_USAGE_CACHE[key]
    return False, None


def store_cached_member(key: tuple[object, ...], member: MemberUsage | None) -> None:
    """Store a computed `MemberUsage` snapshot in the bounded LRU cache."""
    with JSONL_CACHE_LOCK:
        MEMBER_USAGE_CACHE[key] = member
        MEMBER_USAGE_CACHE.move_to_end(key)
        while len(MEMBER_USAGE_CACHE) > MAX_CACHED_TRANSCRIPTS:
            MEMBER_USAGE_CACHE.popitem(last=False)


def build_agy_dir_signature(agy_dir: Path) -> tuple[object, ...]:
    """Build a `(path, mtime_ns, size)` signature across `agy` member files and brain transcripts."""
    entries: list[tuple[str, tuple[int, int] | None, tuple[object, ...] | None]] = []
    root_cids: list[str] = []
    try:
        children = sorted(agy_dir.iterdir())
    except OSError:
        return ()
    for child in children:
        if not child.is_file():
            continue
        suffix = child.suffix
        if suffix not in (".id", ".seed-id", ".history-ids", ".json"):
            continue
        child_sig = stat_sig(child)
        tp_sig: tuple[object, ...] | None = None
        if suffix in (".id", ".seed-id"):
            try:
                cid = child.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                cid = ""
            if cid:
                root_cids.append(cid)
                if (tp := find_agy_transcript(cid)) is not None:
                    tp_sig = stat_sig(tp)
        elif suffix == ".history-ids":
            hist_sigs: list[tuple[str, tuple[int, int] | None]] = []
            try:
                lines = child.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                lines = []
            for raw_cid in lines:
                cid = raw_cid.strip()
                if cid:
                    root_cids.append(cid)
                    tp = find_agy_transcript(cid)
                    hist_sigs.append((cid, stat_sig(tp) if tp is not None else None))
            tp_sig = tuple(hist_sigs)
        entries.append((child.name, child_sig, tp_sig))
    for sub_id in discover_agy_descendant_ids(root_cids):
        sub_tp = find_agy_transcript(sub_id)
        entries.append((f"subagent:{sub_id}", None, stat_sig(sub_tp) if sub_tp is not None else None))
    return tuple(entries)


def collect_agy_seed_steps(
    agy_dir: Path,
) -> tuple[frozenset[tuple[object, object]], frozenset[tuple[str, object, object]], bool]:
    """Collect cached Antigravity fork-seed steps keyed only by `snapshot-*.id` and `.seed-id` stats."""
    snaps = tuple(sorted(agy_dir.glob("snapshot-*.id")))
    seed_markers = tuple(sorted(agy_dir.glob("member-*.seed-id")))
    if not snaps and not seed_markers:
        return (frozenset(), frozenset(), False)

    snap_entries: list[tuple[Path, tuple[int, int] | None, str, tuple[int, int] | None]] = []
    snap_cids: list[str] = []
    for snap in snaps:
        try:
            cid = snap.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            cid = ""
        tp = find_agy_transcript(cid) if cid else None
        snap_entries.append((snap, stat_sig(snap), cid, stat_sig(tp) if tp is not None else None))
        if cid:
            snap_cids.append(cid)
    sub_entries = tuple(
        (sub_id, stat_sig(sub_tp) if (sub_tp := find_agy_transcript(sub_id)) is not None else None)
        for sub_id in discover_agy_descendant_ids(snap_cids)
    )
    cache_key = (agy_dir, tuple(snap_entries), sub_entries, bool(seed_markers))
    with JSONL_CACHE_LOCK:
        if (cached := AGY_SEED_CACHE.get(cache_key)) is not None:
            AGY_SEED_CACHE.move_to_end(cache_key)
            return cached

    seed_root_steps: set[tuple[object, object]] = set()
    seed_sub_steps: set[tuple[str, object, object]] = set()
    for _, _, cid, _ in snap_entries:
        if not cid:
            continue
        if (tp := find_agy_transcript(cid)) is not None:
            for record in iter_jsonl_dicts(tp):
                if record.get("type") == "PLANNER_RESPONSE":
                    seed_root_steps.add((record.get("step_index"), record.get("created_at")))
        for sub_id in discover_agy_descendant_ids((cid,)):
            if (sub_tp := find_agy_transcript(sub_id)) is not None:
                for record in iter_jsonl_dicts(sub_tp):
                    if record.get("type") == "PLANNER_RESPONSE":
                        seed_sub_steps.add(
                            (sub_id, record.get("step_index"), record.get("created_at"))
                        )
    result = (frozenset(seed_root_steps), frozenset(seed_sub_steps), bool(seed_markers))
    with JSONL_CACHE_LOCK:
        AGY_SEED_CACHE[cache_key] = result
        AGY_SEED_CACHE.move_to_end(cache_key)
        while len(AGY_SEED_CACHE) > 256:
            AGY_SEED_CACHE.popitem(last=False)
    return result


def agy_workgroup_rank(workgroup_name: str) -> int:
    """Order `global` (`0`), `watchdog` (`1`), `checkers` (`2`), `experiments` (`3`), then `workgroup-N`."""
    if workgroup_name == WorkflowConfig.GLOBAL_WORKGROUP_NAME:
        return 0
    if workgroup_name == "watchdog":
        return 1
    if workgroup_name == "checkers":
        return 2
    if workgroup_name == "experiments":
        return 3
    if match := re.fullmatch(r"workgroup-(\d+)", workgroup_name):
        return 3 + int(match[1])
    return 999_999


def slim_usage_record(parsed: dict[str, object]) -> dict[str, object] | None:
    """Keep only lightweight token/id/model metadata from one JSONL transcript row."""
    slim: dict[str, object] = {}
    for scalar_key in ("id", "uuid", "type", "step_index", "created_at", "timestamp", "costUSD"):
        if scalar_key in parsed:
            slim[scalar_key] = parsed[scalar_key]

    if parsed.get("type") == "PLANNER_RESPONSE":
        for agy_key in (
            "model",
            "input_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "output_tokens",
        ):
            if agy_key in parsed:
                slim[agy_key] = parsed[agy_key]
    elif (
        parsed.get("type") == "GENERIC"
        and isinstance(content := parsed.get("content"), str)
        and "Created the following subagent:" in content
        and (subagent_ids := [cid.lower() for cid in AGY_SUBAGENT_CREATED_RE.findall(content)])
    ):
        slim["subagent_ids"] = subagent_ids

    msg = parsed.get("message")
    if isinstance(msg, dict):
        slim_msg: dict[str, object] = {}
        for msg_key in ("id", "role", "model", "provider", "usage"):
            if msg_key in msg:
                slim_msg[msg_key] = msg[msg_key]
        if slim_msg:
            slim["message"] = slim_msg

    payload = parsed.get("payload")
    if isinstance(payload, dict):
        rec_type = parsed.get("type")
        if rec_type == "session_meta":
            slim_meta: dict[str, object] = {}
            if isinstance(payload.get("id"), str):
                slim_meta["id"] = payload["id"]
            base_inst = payload.get("base_instructions")
            prov = base_inst.get("provenance") if isinstance(base_inst, dict) else None
            if isinstance(prov, dict) and "model" in prov:
                slim_meta["base_instructions"] = {"provenance": {"model": prov["model"]}}
            if slim_meta:
                slim["payload"] = slim_meta
        elif rec_type == "turn_context" and "model" in payload:
            slim["payload"] = {"model": payload["model"]}
        elif rec_type == "event_msg" and payload.get("type") == "token_count":
            slim["payload"] = {"type": "token_count", "info": payload.get("info")}

    return slim if slim else None


def iter_jsonl_dicts(path: Path) -> Sequence[dict[str, object]]:
    """Return slimmed JSON object rows from `path`, incrementally reading only newly appended bytes."""
    try:
        resolved = path.resolve()
        stat = resolved.stat()
    except OSError:
        return ()

    with JSONL_CACHE_LOCK:
        cached = JSONL_USAGE_CACHE.get(resolved)
        if cached is not None and cached[0] == stat.st_ino and cached[1] == stat.st_size:
            JSONL_USAGE_CACHE.move_to_end(resolved)
            return cached[2]

    start_offset = 0
    prior_rows: list[dict[str, object]] = []
    if cached is not None and cached[0] == stat.st_ino and stat.st_size > cached[1]:
        start_offset = cached[1]
        prior_rows = list(cached[2])

    try:
        with resolved.open("rb") as stream:
            if start_offset > 0:
                stream.seek(start_offset)
            chunk = stream.read()
    except OSError:
        return prior_rows

    if not chunk:
        return prior_rows

    last_newline = chunk.rfind(b"\n")
    if last_newline == -1:
        # Avoid advancing past a partial line still being flushed by a live CLI process.
        try:
            parsed = json.loads(chunk.decode("utf-8", errors="replace").strip())
        except ValueError:
            return prior_rows
        if isinstance(parsed, dict) and (slim := slim_usage_record(parsed)) is not None:
            return [*prior_rows, slim]
        return prior_rows

    complete_bytes = chunk[: last_newline + 1]
    new_offset = start_offset + len(complete_bytes)
    new_rows = prior_rows
    for raw_line in complete_bytes.decode("utf-8", errors="replace").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(parsed, dict) and (slim := slim_usage_record(parsed)) is not None:
            new_rows.append(slim)

    tail = chunk[last_newline + 1 :].strip()
    transient_tail: list[dict[str, object]] = []
    if tail:
        try:
            tail_parsed = json.loads(tail.decode("utf-8", errors="replace"))
        except ValueError:
            tail_parsed = None
        if isinstance(tail_parsed, dict) and (slim_tail := slim_usage_record(tail_parsed)) is not None:
            transient_tail.append(slim_tail)

    with JSONL_CACHE_LOCK:
        JSONL_USAGE_CACHE[resolved] = (stat.st_ino, new_offset, new_rows)
        JSONL_USAGE_CACHE.move_to_end(resolved)
        while len(JSONL_USAGE_CACHE) > MAX_CACHED_TRANSCRIPTS:
            JSONL_USAGE_CACHE.popitem(last=False)
    return [*new_rows, *transient_tail] if transient_tail else new_rows


def read_pi_entry_ids(path: Path) -> set[str]:
    """Return all `id` strings recorded in a Pi seed `.jsonl` transcript."""
    return {
        str(record["id"])
        for record in iter_jsonl_dicts(path)
        if isinstance(record.get("id"), str) and record["id"]
    }


def read_claude_message_ids(path: Path) -> set[str]:
    """Return all assistant `message.id` (or `uuid`) strings recorded in a Claude seed `.jsonl`."""
    ids: set[str] = set()
    for record in iter_jsonl_dicts(path):
        msg = record.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("id"), str) and msg["id"]:
            ids.add(msg["id"])
        elif isinstance(record.get("uuid"), str) and record["uuid"]:
            ids.add(record["uuid"])
    return ids


def find_agy_transcript(conversation_id: str) -> Path | None:
    """Locate Antigravity's `transcript.jsonl` for `conversation_id` across CLI and IDE stores."""
    native_root = Path.home() / ".gemini"
    for store in ("antigravity-cli", "antigravity"):
        candidate = (
            native_root
            / store
            / "brain"
            / conversation_id
            / ".system_generated"
            / "logs"
            / "transcript.jsonl"
        )
        if candidate.is_file():
            return candidate
    return None


def discover_agy_descendant_ids(root_ids: Iterable[str]) -> tuple[str, ...]:
    """Return unique descendant subagent conversation UUIDs spawned via `invoke_subagent`."""
    seen: set[str] = {cid.lower() for cid in root_ids if cid}
    descendants: list[str] = []
    frontier = [cid for cid in root_ids if cid]
    while frontier:
        current = frontier.pop(0)
        tp = find_agy_transcript(current)
        if tp is None:
            continue
        for record in iter_jsonl_dicts(tp):
            raw_children = record.get("subagent_ids")
            if not isinstance(raw_children, list):
                continue
            for child in raw_children:
                if not isinstance(child, str):
                    continue
                norm = child.lower()
                if norm not in seen:
                    seen.add(norm)
                    descendants.append(norm)
                    frontier.append(norm)
    return tuple(descendants)
