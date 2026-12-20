# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role allocation, duration/token/USD budget parsers, and quota table formatters."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any, cast

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.quota_monitor import AccountQuota
from forersi.config import AgentHarness, ReasoningEffort
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.exploration_pool import format_seconds

from .detail_widgets import display_cell_len
from .i18n import display_harness_badge

__all__ = [
    "ALL_HARNESS_KEYS",
    "DEFAULT_HARNESS_MODELS",
    "LEAD_REVIEW_ROLES",
    "count_active_role_slots",
    "format_account_quota",
    "format_allocation_spec",
    "format_duration_input",
    "format_token_input",
    "parse_duration_input",
    "parse_role_allocations_spec",
    "parse_token_input",
    "parse_usd_input",
]

ALL_HARNESS_KEYS: tuple[str, ...] = ("antigravity", "codex", "claude", "pi")
DEFAULT_HARNESS_MODELS: dict[str, str] = {
    "antigravity": "gemini-4-neon",
    "codex": "gpt-5.4",
    "claude": "claude-sonnet-4-6",
    "pi": "gpt-5.4",
}
LEAD_REVIEW_ROLES: frozenset[str] = frozenset(
    {"coordinator", "supervisor", "maintainer", "checker", "watchdog", "auditor"}
)
VALID_EFFORTS: frozenset[str] = frozenset(
    {"off", "minimal", "low", "medium", "high", "xhigh", "max"}
)
UNLIMITED_TOKENS: frozenset[str] = frozenset(
    {"", "none", "null", "unlimited", "inf", "∞", "不限", "无", "无限"}
)
DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([dhms]?)", flags=re.IGNORECASE)
ALLOC_TOKEN_RE = re.compile(
    r"^\s*(?:([a-zA-Z0-9_-]+)\s*[/:\s]\s*)?([^\s@x×*]+)"
    r"(?:\s*@\s*([a-zA-Z0-9_-]+))?"
    r"(?:\s*(?:[x×*]\s*)?(unlimited|∞|\d+))?\s*$",
    flags=re.IGNORECASE,
)


def parse_role_allocations_spec(
    raw: str,
    *,
    default_harness: str,
    prior_allocations: list[AgentAllocation],
) -> list[AgentAllocation]:
    """Parse `harness/model@effort x quota, ...` back into validated `AgentAllocation` entries."""
    chunks = [chunk.strip() for chunk in re.split(r"[,;]+", raw) if chunk.strip()]
    if not chunks:
        raise ValueError("Each role requires at least one model allocation.")
    default_effort: ReasoningEffort = prior_allocations[0].effort if prior_allocations else "high"
    default_subagents = prior_allocations[0].max_subagents if prior_allocations else None
    parsed_allocations: list[AgentAllocation] = []
    for chunk in chunks:
        match = ALLOC_TOKEN_RE.match(chunk)
        if match is None:
            raise ValueError(
                f"Cannot parse allocation {chunk!r} (expected e.g. agy/gemini-4-neon@high x 3)"
            )
        raw_harness, raw_model, raw_effort, raw_quota = match.groups()
        badge = display_harness_badge(raw_harness or default_harness)
        canonical_harness = canonical_harness_name("agy" if badge == "agy" else badge)
        harness_value: AgentHarness = (
            "agy" if canonical_harness == "antigravity" else canonical_harness
        )
        effort_text = (raw_effort or default_effort).strip().lower()
        if effort_text not in VALID_EFFORTS:
            raise ValueError(
                f"Unknown effort {effort_text!r} in {chunk!r} (valid: {', '.join(sorted(VALID_EFFORTS))})"
            )
        quota_value: int | str = (
            1
            if raw_quota is None
            else ("unlimited" if raw_quota.lower() in ("unlimited", "∞") else int(raw_quota))
        )
        subagent_cap = next(
            (prior.max_subagents for prior in prior_allocations if prior.model == raw_model),
            default_subagents,
        )
        parsed_allocations.append(
            AgentAllocation(
                harness=harness_value,
                model=raw_model.strip(),
                effort=cast("ReasoningEffort", effort_text),
                quota=cast("Any", quota_value),
                max_subagents=subagent_cap,
            )
        )
    return parsed_allocations


def format_allocation_spec(allocations: list[AgentAllocation], *, default_harness: str) -> str:
    """Format role `AgentAllocation` list into concise human syntax (`agy/model@high x 3`)."""
    return ", ".join(
        f"{display_harness_badge(a.harness or default_harness)}/{a.model}@{a.effort} x "
        f"{'∞' if a.quota == 'unlimited' else a.quota}"
        for a in allocations
    )


def count_active_role_slots(allocations: Sequence[AgentAllocation]) -> str:
    """Return total active (`quota != 0`) concurrency across `allocations` (`'4'` or `'∞'`)."""
    total_slots = 0
    for allocation in allocations:
        if allocation.quota == "unlimited":
            return "∞"
        total_slots += max(0, int(allocation.quota))
    return str(total_slots)


def parse_duration_input(raw: str) -> float | None:
    """Parse human duration text (`6h`, `90m`, `1h30m`, `21600`, or blank/`不限`) into seconds."""
    cleaned = raw.strip().lower()
    if cleaned in UNLIMITED_TOKENS:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        numeric_value = float(cleaned)
        if numeric_value <= 0:
            raise ValueError("Time budget must be positive or blank.")
        return numeric_value
    total_seconds = 0.0
    position = 0
    for match in DURATION_PART_RE.finditer(cleaned):
        if cleaned[position : match.start()].strip():
            raise ValueError(f"Invalid duration format: {raw!r} (examples: 6h, 90m, 1h30m)")
        position = match.end()
        unit = (match.group(2) or "s").lower()
        total_seconds += (
            float(match.group(1)) * {"d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0}[unit]
        )
    if cleaned[position:].strip() or total_seconds <= 0:
        raise ValueError(f"Invalid duration format: {raw!r} (examples: 6h, 90m, 1h30m)")
    return round(total_seconds, 1)


def parse_usd_input(raw: str) -> float | None:
    """Parse USD amount (`800`, `$800`, `1250.5`, or blank/`不限`) into a positive float."""
    cleaned = raw.strip().lower().lstrip("$").replace(",", "").strip()
    if cleaned in UNLIMITED_TOKENS:
        return None
    try:
        numeric_value = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid USD budget: {raw!r}") from exc
    if numeric_value <= 0:
        raise ValueError("USD budget must be greater than 0 or blank.")
    return round(numeric_value, 4)


def parse_token_input(raw: str) -> int | None:
    """Parse token cap (`500M`, `2B`, `800K`, `500000000`, or blank/`不限`) into an integer."""
    cleaned = raw.strip().lower().replace(",", "").strip()
    if cleaned in UNLIMITED_TOKENS:
        return None
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kmb]?)", cleaned)
    if match is None:
        raise ValueError(f"Invalid token budget: {raw!r} (examples: 500M, 2B)")
    multiplier = {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[match.group(2)]
    total_tokens = round(float(match.group(1)) * multiplier)
    if total_tokens <= 0:
        raise ValueError("Token budget must be greater than 0 or blank.")
    return total_tokens


def format_duration_input(seconds: float | None) -> str:
    """Format seconds into compact editable text (`6h`, `1h30m`, or empty string when unlimited)."""
    if seconds is None or seconds <= 0:
        return ""
    rounded = round(seconds)
    if rounded % 3600 == 0:
        return f"{rounded // 3600}h"
    if rounded % 60 == 0:
        hours, mins = divmod(rounded // 60, 60)
        return f"{hours}h{mins}m" if hours > 0 else f"{mins}m"
    return format_seconds(rounded)


def format_token_input(tokens: int | None) -> str:
    """Format token budget into compact editable text (`500M`, `2B`, or empty string)."""
    if tokens is None or tokens <= 0:
        return ""
    for unit, scale in (("B", 1_000_000_000), ("M", 1_000_000), ("K", 1_000)):
        if tokens % scale == 0:
            return f"{tokens // scale}{unit}"
    return str(tokens)


def format_account_quota(quota: AccountQuota, *, is_zh: bool) -> str:
    """Align local timestamps and native units under each account, including CJK labels."""
    checked = datetime.fromtimestamp(quota.checked).strftime("%H:%M")
    rows = []
    for row in quota.readings:
        pool = row.pool
        if pool in ("codex", "claude"):
            pool = ""
        elif pool.startswith(("gemini-", "3p-")):
            pool = "Gemini" if pool.startswith("gemini-") else "Claude/GPT"
        duration = ""
        if minutes := row.minutes:
            if minutes % 1440 == 0:
                duration = f"{minutes // 1440}天" if is_zh else f"{minutes // 1440}d"
            elif minutes % 60 == 0:
                duration = f"{minutes // 60}小时" if is_zh else f"{minutes // 60}h"
            else:
                duration = f"{minutes}分钟" if is_zh else f"{minutes}m"
        if row.unit == "%":
            amount = f"{row.remaining:g}%"
        else:
            amount = f"{f'{row.remaining:,.8f}'.rstrip('0').rstrip('.')} {row.unit}"
        balance = f"剩余 {amount}" if is_zh else f"{amount} left"
        reset = ""
        if row.resets_at:
            stamp = datetime.fromtimestamp(row.resets_at).strftime("%m-%d %H:%M")
            reset = f"{stamp} 重置" if is_zh else f"reset {stamp}"
        rows.append(
            (pool, duration, balance, reset, f"查询于 {checked}" if is_zh else f"checked {checked}")
        )
    widths = [max(map(display_cell_len, column)) for column in zip(*rows, strict=True)]
    return "\n".join(
        "  ".join(
            cell + " " * (width - display_cell_len(cell))
            for cell, width in zip(row, widths, strict=True)
            if width
        )
        for row in rows
    )
