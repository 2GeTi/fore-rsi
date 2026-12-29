# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role allocation, duration/token/USD budget parsers, and quota table formatters."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

from rich.text import Text

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.account_profiles import (
    SavedAccountProfile,
    configured_pi_providers,
    format_compact_eta_seconds,
)
from forersi.agent_runtimes.authentication import (
    default_effort_for_harness_model,
    default_harness_allocation_model,
    normalize_and_validate_harness_model_effort,
)
from forersi.agent_runtimes.quota_monitor import AccountQuota, QuotaReading
from forersi.config import AgentHarness, ReasoningEffort
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_ROSE,
    display_harness_badge,
)
from forersi.ui.tui.work_progress.panels.detail_widgets import display_cell_len
from forersi.workflow_runtimes.exploration_pool import format_seconds
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation

__all__ = [
    "ALL_HARNESS_KEYS",
    "DEFAULT_HARNESS_MODELS",
    "LEAD_REVIEW_ROLES",
    "BudgetLimitKind",
    "adjust_allocations_concurrency",
    "append_standby_harness_spec",
    "apply_budget_limit_delta",
    "build_agy_hybrid_role_spec",
    "build_backend_preset_role_spec",
    "count_active_role_slots",
    "format_account_quota",
    "format_allocation_spec",
    "format_backup_profile_quota",
    "format_duration_input",
    "format_token_input",
    "infer_active_harness_model",
    "parse_duration_input",
    "parse_role_allocations_spec",
    "parse_token_input",
    "parse_usd_input",
    "prune_zero_quota_allocations",
    "resolve_migrated_entry_harness_updates",
]

type BudgetLimitKind = Literal["time", "cost", "token", "pause_cost"]

ALL_HARNESS_KEYS: tuple[str, ...] = ("antigravity", "codex", "claude", "pi")
DEFAULT_HARNESS_MODELS: dict[str, str] = {
    "antigravity": "gemini-2.5-pro",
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


def _allocation_spec_key(
    allocation: AgentAllocation,
    *,
    default_harness: str,
) -> tuple[str, str, str]:
    """Return canonical `(harness_badge, model, effort)` grouping key for `allocation`."""
    harness_raw = allocation.harness or default_harness
    model_name = allocation.model.strip()
    effective_effort = allocation.effort
    if effective_effort is None:
        effective_effort = default_effort_for_harness_model(harness_raw, model_name)
    return (
        display_harness_badge(harness_raw),
        model_name,
        (effective_effort or "").strip().lower(),
    )


def _has_allocation_shard_metadata(allocations: Sequence[AgentAllocation]) -> bool:
    """Return `True` when any entry carries per-seat specialty/skills/knowledge or distinct caps."""
    if any(a.specialty.strip() or a.skills or a.knowledge for a in allocations):
        return True
    return len({(a.max_subagents, a.elastic_slots) for a in allocations}) > 1


def _claim_prior_allocations_for_chunk(
    *,
    harness_value: AgentHarness,
    model: str,
    effort: ReasoningEffort | None,
    quota_value: int | Literal["unlimited"],
    available_priors: list[AgentAllocation],
    exact_key: tuple[str, str, str] | None,
    default_harness: str,
    default_subagents: int | None,
    default_elastic: bool | None,
) -> list[AgentAllocation]:
    """Expand one parsed spec chunk back into `AgentAllocation` entries while preserving per-seat metadata."""
    base_update = {"harness": harness_value, "model": model, "effort": effort}

    def _fresh(
        quota: int | Literal["unlimited"],
        *,
        subagents: int | None = default_subagents,
        elastic: bool | None = default_elastic,
    ) -> AgentAllocation:
        return AgentAllocation(
            harness=harness_value,
            model=model,
            effort=effort,
            quota=quota,
            max_subagents=subagents,
            elastic_slots=elastic,
        )

    matched_indices = [
        idx
        for idx, prior in enumerate(available_priors)
        if exact_key is None
        or _allocation_spec_key(prior, default_harness=default_harness) == exact_key
    ]
    matched = [available_priors[idx] for idx in matched_indices]
    if not matched or (exact_key is None and not _has_allocation_shard_metadata(matched)):
        return [_fresh(quota_value)]

    if quota_value == "unlimited":
        for idx in reversed(matched_indices):
            available_priors.pop(idx)
        if len(matched) == 1 or any(item.quota == "unlimited" for item in matched):
            return [
                item.model_copy(
                    update={
                        **base_update,
                        "quota": "unlimited" if len(matched) == 1 else item.quota,
                    }
                )
                for item in matched
            ]
        return [
            _fresh(
                "unlimited", subagents=matched[0].max_subagents, elastic=matched[0].elastic_slots
            )
        ]

    if quota_value == 0:
        if exact_key is not None:
            for idx in reversed(matched_indices):
                available_priors.pop(idx)
            if len(matched) == 1:
                return [matched[0].model_copy(update={**base_update, "quota": 0})]
        return [_fresh(0)]

    if len(matched) == 1 and (
        exact_key is not None
        or matched[0].quota == "unlimited"
        or int(matched[0].quota) <= quota_value
    ):
        return [
            available_priors.pop(matched_indices[0]).model_copy(
                update={**base_update, "quota": quota_value}
            )
        ]

    if not _has_allocation_shard_metadata(matched):
        for idx in reversed(matched_indices):
            available_priors.pop(idx)
        return [matched[0].model_copy(update={**base_update, "quota": quota_value})]

    expanded: list[AgentAllocation] = []
    remaining = quota_value
    consumed_indices: list[int] = []
    for idx in matched_indices:
        if remaining <= 0:
            break
        prior = available_priors[idx]
        if prior.quota == "unlimited":
            expanded.append(prior.model_copy(update={**base_update, "quota": remaining}))
            consumed_indices.append(idx)
            remaining = 0
            break
        prior_quota = int(prior.quota)
        if prior_quota <= 0:
            continue
        take = min(prior_quota, remaining)
        expanded.append(prior.model_copy(update={**base_update, "quota": take}))
        if take == prior_quota:
            consumed_indices.append(idx)
        else:
            available_priors[idx] = prior.model_copy(update={"quota": prior_quota - take})
        remaining -= take
    for idx in reversed(consumed_indices):
        available_priors.pop(idx)
    if remaining > 0:
        expanded.append(
            _fresh(remaining, subagents=matched[0].max_subagents, elastic=matched[0].elastic_slots)
        )
    return expanded


def parse_role_allocations_spec(
    raw: str,
    *,
    default_harness: str,
    prior_allocations: list[AgentAllocation],
    session_directory: Path | None = None,
    allow_all_zero: bool = False,
) -> list[AgentAllocation]:
    """Parse `harness/model@effort x quota, ...` back into validated `AgentAllocation` entries."""
    chunks = [chunk.strip() for chunk in re.split(r"[,;]+", raw) if chunk.strip()]
    if not chunks:
        raise ValueError("Each role requires at least one model allocation.")
    default_subagents = prior_allocations[0].max_subagents if prior_allocations else None
    default_elastic = prior_allocations[0].elastic_slots if prior_allocations else None
    parsed_chunks: list[
        tuple[
            AgentHarness,
            str,
            ReasoningEffort | None,
            int | Literal["unlimited"],
            tuple[str, str, str],
        ]
    ] = []
    for chunk in chunks:
        match = ALLOC_TOKEN_RE.match(chunk)
        if match is None:
            raise ValueError(
                f"Cannot parse allocation {chunk!r} (expected e.g. agy/gemini-2.5-pro x 3)"
            )
        raw_harness, raw_model, raw_effort, raw_quota = match.groups()
        badge = display_harness_badge(raw_harness or default_harness)
        canonical_harness = canonical_harness_name("agy" if badge == "agy" else badge)
        harness_value: AgentHarness = (
            "agy" if canonical_harness == "antigravity" else canonical_harness
        )
        model_name = raw_model.strip()
        model_default_effort = default_effort_for_harness_model(
            canonical_harness,
            model_name,
            session_directory=session_directory,
        )
        matching_prior_effort = next(
            (
                prior.effort
                for prior in prior_allocations
                if canonical_harness_name(prior.harness or default_harness) == canonical_harness
                and prior.effort is not None
            ),
            None,
        )
        explicit_effort: ReasoningEffort | None = None
        if raw_effort is not None:
            effort_lower = raw_effort.strip().lower()
            if effort_lower not in VALID_EFFORTS:
                raise ValueError(
                    f"Unknown effort {effort_lower!r} in {chunk!r} (valid: {', '.join(sorted(VALID_EFFORTS))})"
                )
            explicit_effort = cast("ReasoningEffort", effort_lower)
        inherited_default_effort = (
            matching_prior_effort if matching_prior_effort is not None else model_default_effort
        )
        norm_model, effort_value = normalize_and_validate_harness_model_effort(
            canonical_harness,
            model_name,
            explicit_effort,
            default_effort=inherited_default_effort,
            session_directory=session_directory,
        )
        effort_text = (effort_value or "").strip().lower()
        quota_value: int | Literal["unlimited"] = (
            1
            if raw_quota is None
            else ("unlimited" if raw_quota.lower() in ("unlimited", "∞") else int(raw_quota))
        )
        parsed_chunks.append(
            (harness_value, norm_model, effort_value, quota_value, (badge, norm_model, effort_text))
        )

    available_priors = list(prior_allocations)
    resolved_by_chunk: list[list[AgentAllocation] | None] = [None] * len(parsed_chunks)
    for idx, (harness_value, model_name, effort_value, quota_value, spec_key) in enumerate(
        parsed_chunks
    ):
        if any(
            _allocation_spec_key(prior, default_harness=default_harness) == spec_key
            for prior in available_priors
        ):
            subagent_cap = next(
                (prior.max_subagents for prior in prior_allocations if prior.model == model_name),
                default_subagents,
            )
            resolved_by_chunk[idx] = _claim_prior_allocations_for_chunk(
                harness_value=harness_value,
                model=model_name,
                effort=effort_value,
                quota_value=quota_value,
                available_priors=available_priors,
                exact_key=spec_key,
                default_harness=default_harness,
                default_subagents=subagent_cap,
                default_elastic=default_elastic,
            )

    for idx, (harness_value, model_name, effort_value, quota_value, _spec_key) in enumerate(
        parsed_chunks
    ):
        if resolved_by_chunk[idx] is not None:
            continue
        subagent_cap = next(
            (prior.max_subagents for prior in prior_allocations if prior.model == model_name),
            default_subagents,
        )
        resolved_by_chunk[idx] = _claim_prior_allocations_for_chunk(
            harness_value=harness_value,
            model=model_name,
            effort=effort_value,
            quota_value=quota_value,
            available_priors=available_priors,
            exact_key=None,
            default_harness=default_harness,
            default_subagents=subagent_cap,
            default_elastic=default_elastic,
        )

    parsed_allocations: list[AgentAllocation] = []
    for chunk_allocs in resolved_by_chunk:
        if chunk_allocs:
            parsed_allocations.extend(chunk_allocs)
    if not allow_all_zero and all(allocation.quota == 0 for allocation in parsed_allocations):
        raise ValueError("Each role requires at least one active slot (quota > 0 or unlimited).")
    return parsed_allocations


def format_allocation_spec(
    allocations: Sequence[AgentAllocation],
    *,
    default_harness: str,
) -> str:
    """Format role `AgentAllocation` list into concise human syntax, folding repeated specs into `x N`."""
    grouped_order: list[tuple[str, str, str]] = []
    grouped_quotas: dict[tuple[str, str, str], int | Literal["unlimited"]] = {}
    for allocation in allocations:
        key = _allocation_spec_key(allocation, default_harness=default_harness)
        if key not in grouped_quotas:
            grouped_order.append(key)
            grouped_quotas[key] = allocation.quota
        elif grouped_quotas[key] == "unlimited" or allocation.quota == "unlimited":
            grouped_quotas[key] = "unlimited"
        else:
            grouped_quotas[key] = int(grouped_quotas[key]) + int(allocation.quota)
    return ", ".join(
        f"{badge}/{model}{f'@{effort}' if effort else ''} x "
        f"{'∞' if grouped_quotas[(badge, model, effort)] == 'unlimited' else grouped_quotas[(badge, model, effort)]}"
        for badge, model, effort in grouped_order
    )


def count_active_role_slots(allocations: Sequence[AgentAllocation]) -> str:
    """Return total active (`quota != 0`) concurrency across `allocations` (`'4'` or `'∞'`)."""
    total_slots = 0
    for allocation in allocations:
        if allocation.quota == "unlimited":
            return "∞"
        total_slots += max(0, int(allocation.quota))
    return str(total_slots)


def adjust_allocations_concurrency(
    allocations: Sequence[AgentAllocation],
    delta: int,
) -> list[AgentAllocation] | None:
    """Increment or decrement total active concurrency across `allocations` (`min = 1`)."""
    if any(allocation.quota == "unlimited" for allocation in allocations):
        return None
    updated = list(allocations)
    active_indices = [
        index for index, allocation in enumerate(updated) if int(allocation.quota) > 0
    ]
    total_active = sum(int(updated[index].quota) for index in active_indices)
    if delta < 0 and total_active <= 1:
        return None
    target_index = active_indices[-1] if active_indices else 0
    next_quota = max(0, int(updated[target_index].quota) + delta)
    if next_quota == 0 and len(active_indices) <= 1:
        next_quota = 1
    updated[target_index] = updated[target_index].model_copy(update={"quota": next_quota})
    return updated


def prune_zero_quota_allocations(
    allocations: Sequence[AgentAllocation],
) -> list[AgentAllocation]:
    """Drop `x 0` standby entries from `allocations`, preserving at least one `x 1` active slot."""
    kept = [allocation for allocation in allocations if allocation.quota != 0]
    if not kept and allocations:
        return [allocations[0].model_copy(update={"quota": 1})]
    return kept


def build_agy_hybrid_role_spec(
    role_name: str,
    current_allocations: Sequence[AgentAllocation],
) -> tuple[str, str]:
    """Build `(spec_text, slot_count_label)` for an Antigravity hybrid preset from probed models."""
    from forersi.agent_runtimes.antigravity.customizations import (
        agy_healthy_family_model_slugs,
        agy_model_supported_efforts,
    )

    total_slots = max(
        1,
        sum(
            1 if allocation.quota == "unlimited" else max(0, int(allocation.quota))
            for allocation in current_allocations
        ),
    )
    probed = agy_healthy_family_model_slugs("Gemini", is_api_key=False)
    primary = probed[0] if probed else "gemini-2.5-pro"
    secondary = probed[1] if len(probed) >= 2 else primary

    def _fmt(slug: str, preferred_effort: str) -> str:
        efforts = agy_model_supported_efforts(slug)
        if efforts:
            tier = (
                preferred_effort
                if preferred_effort in efforts
                else ("high" if "high" in efforts else "medium")
            )
            return f"agy/{slug}@{tier}"
        return f"agy/{slug}"

    lowered_role = role_name.strip().lower()
    if lowered_role == "explorer" and total_slots >= 2 and secondary != primary:
        spec = f"{_fmt(secondary, 'medium')} x 1, {_fmt(primary, 'high')} x {total_slots - 1}"
    elif lowered_role in ("supervisor", "maintainer"):
        spec = f"{_fmt(secondary, 'medium')} x {total_slots}"
    else:
        spec = f"{_fmt(primary, 'high')} x {total_slots}"
    return spec, str(total_slots)


def build_backend_preset_role_spec(
    role_name: str,
    current_allocations: Sequence[AgentAllocation],
    *,
    harness_alias: str,
    lead_model: str,
    pool_model: str,
    lead_effort: str | None = None,
    pool_effort: str | None = None,
    session_directory: Path | None = None,
) -> tuple[str, str]:
    """Build `(spec_text, slot_count_label)` rebinding `role_name` onto `harness_alias`."""
    canonical_harness = normalize_budget_harness_key(harness_alias)
    badge = display_harness_badge(canonical_harness)
    total_quota: int | str = 0
    prior_same_harness = next(
        (
            a.effort
            for a in current_allocations
            if a.harness and normalize_budget_harness_key(a.harness) == canonical_harness
        ),
        None,
    )
    for allocation in current_allocations:
        if allocation.quota == "unlimited":
            total_quota = "unlimited"
            break
        total_quota = int(total_quota) + int(allocation.quota)
    quota_label = "∞" if total_quota == "unlimited" else str(max(1, int(total_quota)))
    is_lead = role_name.strip().lower() in LEAD_REVIEW_ROLES
    chosen_model = lead_model if is_lead else pool_model
    model_default_effort = default_effort_for_harness_model(
        canonical_harness,
        chosen_model,
        session_directory=session_directory,
    )
    explicit_effort = lead_effort if is_lead else pool_effort
    chosen_effort = (
        explicit_effort
        if explicit_effort
        else (
            None if model_default_effort is None else (prior_same_harness or model_default_effort)
        )
    )
    effort_suffix = f"@{chosen_effort}" if chosen_effort else ""
    return f"{badge}/{chosen_model}{effort_suffix} x {quota_label}", quota_label


def append_standby_harness_spec(
    raw_spec: str,
    harness_alias: str,
    *,
    session_directory: Path | None = None,
) -> str:
    """Append an `x 0` standby failover slot for `harness_alias` if not already present."""
    canonical_harness = normalize_budget_harness_key(harness_alias)
    model_name = (
        default_harness_allocation_model(canonical_harness, session_directory=session_directory)
        if canonical_harness in ("antigravity", "pi")
        else DEFAULT_HARNESS_MODELS.get(canonical_harness, "gpt-5.4")
    )
    badge = display_harness_badge(canonical_harness)
    if f"{badge}/" in raw_spec:
        return raw_spec
    effort = default_effort_for_harness_model(
        canonical_harness,
        model_name,
        session_directory=session_directory,
    )
    effort_suffix = f"@{effort}" if effort else ""
    standby_spec = f"{badge}/{model_name}{effort_suffix} x 0"
    existing = raw_spec.strip()
    return f"{existing}, {standby_spec}" if existing else standby_spec


def resolve_migrated_entry_harness_updates(
    new_roles: Mapping[str, list[AgentAllocation]],
    *,
    default_harness: str,
    is_running: bool,
) -> dict[str, object]:
    """Return `harness`/`entry_model` record updates when a stopped session migrated backends."""
    if is_running:
        return {}
    active_pairs = [
        (
            canonical_harness_name(allocation.harness or default_harness),
            allocation.model,
        )
        for allocations in new_roles.values()
        for allocation in allocations
        if allocation.quota != 0
    ]
    if not active_pairs:
        return {}
    current_canonical = canonical_harness_name(default_harness)
    if any(harness_name == current_canonical for harness_name, _ in active_pairs):
        return {}
    next_canonical, next_model = active_pairs[0]
    return {
        "harness": "agy" if next_canonical == "antigravity" else next_canonical,
        "entry_model": next_model,
    }


def infer_active_harness_model(
    revision: TaskRevision | None,
    harness_key: str,
    *,
    default_harness: str,
) -> str | None:
    """Return the first active (`quota != 0`) model configured for `harness_key` in `revision`."""
    if revision is None:
        return None
    for allocations in revision.task_submission.agent_team.roles.values():
        for allocation in allocations:
            allocation_harness = normalize_budget_harness_key(allocation.harness or default_harness)
            if allocation.quota != 0 and allocation_harness == harness_key and allocation.model:
                return allocation.model
    return None


def apply_budget_limit_delta(
    limit_kind: BudgetLimitKind,
    delta: float | None,
    raw_value: str,
    *,
    elapsed_seconds: float,
    spent_usd: float,
    used_tokens: int,
) -> str:
    """Compute the next input text for a typed budget limit bump (`delta > 0`) or clear (`delta=None`)."""
    if delta is None:
        return ""
    if limit_kind == "pause_cost":
        parsed_pause_usd: float | None = None
        with suppress(ValueError):
            parsed_pause_usd = parse_usd_input(raw_value)
        return f"{round((parsed_pause_usd or 0.0) + delta, 2):g}"
    if limit_kind == "time":
        parsed_seconds: float | None = None
        with suppress(ValueError):
            parsed_seconds = parse_duration_input(raw_value)
        base_seconds = max(parsed_seconds or 0.0, elapsed_seconds)
        return format_duration_input(base_seconds + delta)
    if limit_kind == "cost":
        parsed_usd: float | None = None
        with suppress(ValueError):
            parsed_usd = parse_usd_input(raw_value)
        base_usd = max(parsed_usd or 0.0, spent_usd)
        return f"{round(base_usd + delta, 2):g}"
    parsed_tokens: int | None = None
    with suppress(ValueError):
        parsed_tokens = parse_token_input(raw_value)
    base_tokens = max(parsed_tokens or 0, used_tokens)
    return format_token_input(base_tokens + round(delta))


def parse_duration_input(raw: str) -> float | None:
    """Parse human duration text (`6h`, `90m`, `1h30m`, `21600`, or blank/`不限`) into seconds."""
    cleaned = raw.strip().lower()
    if cleaned in UNLIMITED_TOKENS:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        numeric_value = float(cleaned)
        if not math.isfinite(numeric_value) or numeric_value <= 0:
            raise ValueError("Time budget must be a finite positive duration or blank.")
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
    if cleaned[position:].strip() or not math.isfinite(total_seconds) or total_seconds <= 0:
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
    if not math.isfinite(numeric_value) or numeric_value <= 0:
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
    scaled_tokens = float(match.group(1)) * multiplier
    if not math.isfinite(scaled_tokens) or scaled_tokens <= 0:
        raise ValueError("Token budget must be greater than 0 or blank.")
    total_tokens = round(scaled_tokens)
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


PI_PROVIDER_LABELS: dict[str, str] = {
    "google-ai-ultra": "Google AI Ultra OAuth",
    "google": "Google Gemini API Key",
    "openai-codex": "OpenAI Codex OAuth",
    "openai": "OpenAI API Key",
    "anthropic": "Anthropic API Key",
    "openrouter": "OpenRouter API Key",
    "deepseek": "DeepSeek API Key",
    "moonshot": "Moonshot API Key",
    "moonshotai": "Moonshot API Key",
    "moonshotai-cn": "Moonshot CN API Key",
}


def format_account_quota(
    quota: AccountQuota,
    *,
    is_zh: bool,
    narrow: bool = False,
) -> str:
    """Align local timestamps and native units under each account, ordering weekly windows first."""
    if not quota.readings:
        return ""
    checked = datetime.fromtimestamp(quota.checked).strftime("%H:%M")
    rows = []
    for row in sorted(quota.readings, key=_reading_sort_key):
        pool = _display_pool_family(row.pool)
        duration = _format_window_duration(row.minutes, is_zh=is_zh)
        amount = _format_reading_amount(row)
        balance = amount if narrow else (f"剩余 {amount}" if is_zh else f"{amount} left")
        reset = ""
        if row.resets_at:
            stamp = datetime.fromtimestamp(row.resets_at).strftime("%m-%d %H:%M")
            reset = f"{stamp} 重置" if is_zh else f"reset {stamp}"
        checked_col = "" if narrow else (f"查询于 {checked}" if is_zh else f"checked {checked}")
        rows.append((pool, duration, balance, reset, checked_col))
    sep = " " if narrow else "  "
    widths = [max(map(display_cell_len, column)) for column in zip(*rows, strict=True)]
    return "\n".join(
        sep.join(
            cell + " " * (width - display_cell_len(cell))
            for cell, width in zip(row, widths, strict=True)
            if width
        ).rstrip()
        for row in rows
    )


def format_backup_profile_quota(
    profile: SavedAccountProfile,
    quota: AccountQuota | None,
    *,
    is_zh: bool,
    narrow: bool = False,
    checking: bool = False,
    now: float | None = None,
) -> Text:
    """Format a profile's per-window remaining quota, expiry runway, and reset times."""
    base_now = time.time() if now is None else now
    if quota is not None and quota.readings:
        ordered = sorted(quota.readings, key=_reading_sort_key)
        if narrow:
            return _render_narrow_backup_readings(ordered, is_zh=is_zh, now=base_now)
        return _render_wide_backup_readings(ordered, is_zh=is_zh, now=base_now)

    if checking:
        return Text("正在查询额度…" if is_zh else "Checking quota…", style="dim")

    if profile.harness == "pi" and profile.config_directory is not None:
        providers = sorted(
            configured_pi_providers(
                profile.config_directory,
                include_ambient=(profile.profile_id == "default"),
            )
        )
        if providers and not (
            set(providers) & {"deepseek", "openrouter", "moonshot", "moonshotai", "moonshotai-cn"}
        ):
            provider_summary = ", ".join(
                PI_PROVIDER_LABELS.get(item, item) for item in providers[:2]
            )
            line = Text()
            line.append(provider_summary, style="dim")
            line.append("  ")
            _append_profile_exhaustion_or_ready(line, profile, is_zh=is_zh, now=base_now)
            return line

    if profile.exhausted_models:
        line = Text()
        _append_profile_exhaustion_or_ready(line, profile, is_zh=is_zh, now=base_now)
        return line

    return Text(
        "暂无额度读数（点刷新状态查询）" if is_zh else "No cached quota (click Refresh)",
        style="dim",
    )


def _reading_sort_key(row: QuotaReading) -> tuple[int, int, str]:
    """Order `Gemini` before `Claude/GPT`, and longer rolling windows (`7d`) before shorter (`5h`)."""
    pool_lower = row.pool.lower()
    if pool_lower.startswith(("gemini-", "gemini_")):
        family_rank = 0
    elif pool_lower.startswith(("3p-", "3p_", "claude-", "claude_")):
        family_rank = 1
    elif pool_lower in ("codex", "claude"):
        family_rank = 2
    else:
        family_rank = 3
    return (family_rank, -(row.minutes or 0), pool_lower)


def _display_pool_family(pool: str) -> str:
    """Translate raw provider bucket IDs into concise human model-family labels."""
    low = pool.lower()
    if low in ("codex", "claude"):
        return ""
    if low.startswith(("gemini-", "gemini_")):
        return "Gemini"
    if low.startswith(("3p-", "3p_", "claude-", "claude_")):
        return "Claude/GPT"
    return pool


def _format_window_duration(minutes: int | None, *, is_zh: bool, compact: bool = False) -> str:
    """Format window duration minutes into readable `7 天`/`5 小时` (or `5h` when compact) labels."""
    if not minutes:
        return ""
    if minutes % 1440 == 0:
        return f"{minutes // 1440} 天" if is_zh else f"{minutes // 1440}d"
    if minutes % 60 == 0:
        hours = minutes // 60
        return (f"{hours}h" if compact else f"{hours} 小时") if is_zh else f"{hours}h"
    return (f"{minutes}m" if compact else f"{minutes} 分钟") if is_zh else f"{minutes}m"


def _format_reset_runway_clause(
    resets_at: int | None,
    *,
    is_zh: bool,
    narrow: bool,
    now: float,
) -> str:
    """Format remaining runway and local reset timestamp with zero middle-dot separators."""
    if not resets_at:
        return ""
    stamp = datetime.fromtimestamp(resets_at).strftime("%m-%d %H:%M")
    if resets_at > now:
        eta = format_compact_eta_seconds(resets_at - now)
        if narrow:
            return f" (距过期 {eta})" if is_zh else f" ({eta} to reset)"
        return f"(距过期 {eta}, {stamp})" if is_zh else f"({eta} to reset, {stamp})"
    if narrow:
        return f" ({stamp} 重置)" if is_zh else f" (reset {stamp})"
    return f"({stamp} 重置)" if is_zh else f"(reset {stamp})"


def _format_reading_amount(row: QuotaReading) -> str:
    """Format percentage or currency balance readings cleanly without float-noise tails."""
    if row.unit == "%":
        return f"{round(row.remaining, 1):g}%"
    return f"{f'{row.remaining:,.8f}'.rstrip('0').rstrip('.')} {row.unit}"


def _reading_amount_style(row: QuotaReading) -> str:
    """Return semantic color for a quota reading (`rose` when depleted, `amber` when low, `green` when healthy)."""
    if row.unit == "%":
        if row.remaining <= 0.5:
            return f"bold {COLOR_ROSE}"
        if row.remaining <= 20.0:
            return f"bold {COLOR_AMBER}"
        return COLOR_GREEN
    return f"bold {COLOR_ROSE}" if row.remaining <= 0.0 else COLOR_GREEN


def _append_padded(target: Text, content: str, width: int, *, style: str = "") -> None:
    """Append `content` right-padded with spaces to `width` terminal display cells."""
    target.append(content, style=style)
    pad = max(0, width - display_cell_len(content))
    if pad:
        target.append(" " * pad)


def _render_wide_backup_readings(
    ordered: Sequence[QuotaReading],
    *,
    is_zh: bool,
    now: float,
) -> Text:
    """Render aligned wide-viewport quota lines grouped by model family (weekly first)."""
    if all(row.unit != "%" for row in ordered):
        line = Text()
        for idx, row in enumerate(ordered):
            if idx:
                line.append("   ")
            amount = _format_reading_amount(row)
            balance = f"剩余 {amount}" if is_zh else f"{amount} left"
            line.append(f"{row.pool} ", style="dim")
            line.append(balance, style=_reading_amount_style(row))
        return line

    grouped: list[tuple[str, list[QuotaReading]]] = []
    index_by_family: dict[str, int] = {}
    for row in ordered:
        family = _display_pool_family(row.pool)
        if family not in index_by_family:
            index_by_family[family] = len(grouped)
            grouped.append((family, [row]))
        else:
            grouped[index_by_family[family]][1].append(row)

    has_family = any(family for family, _ in grouped)
    family_width = (
        max(12, *(display_cell_len(family) + 2 for family, _ in grouped if family))
        if has_family
        else 0
    )
    col0_formatted: list[tuple[str, str, str]] = []
    for _, items in grouped:
        if len(items) > 1:
            r0 = items[0]
            d0 = _format_window_duration(r0.minutes, is_zh=is_zh)
            a0 = _format_reading_amount(r0)
            b0 = f"剩余 {a0}" if is_zh else f"{a0} left"
            rst0 = _format_reset_runway_clause(r0.resets_at, is_zh=is_zh, narrow=False, now=now)
            col0_formatted.append((d0, b0, rst0))
    dur0_width = max((display_cell_len(d) + 1 for d, _, _ in col0_formatted if d), default=5)
    bal0_width = max((display_cell_len(b) + 1 for _, b, _ in col0_formatted), default=11)
    rst0_width = max((display_cell_len(r) for _, _, r in col0_formatted), default=19)

    out = Text()
    for row_idx, (family, items) in enumerate(grouped):
        if row_idx:
            out.append("\n")
        if family_width:
            _append_padded(out, family, family_width, style="bold" if family else "")
        for col_idx, row in enumerate(items):
            if col_idx:
                out.append("   ")
            duration = _format_window_duration(row.minutes, is_zh=is_zh)
            amount = _format_reading_amount(row)
            balance = f"剩余 {amount}" if is_zh else f"{amount} left"
            reset = _format_reset_runway_clause(
                row.resets_at,
                is_zh=is_zh,
                narrow=False,
                now=now,
            )

            if col_idx == 0 and len(items) > 1:
                if duration:
                    _append_padded(out, duration, dur0_width, style="dim")
                _append_padded(out, balance, bal0_width, style=_reading_amount_style(row))
                _append_padded(out, reset, rst0_width, style="dim")
            else:
                if duration:
                    out.append(f"{duration} ", style="dim")
                out.append(balance, style=_reading_amount_style(row))
                if reset:
                    out.append(f" {reset}", style="dim")
    return out


def _render_narrow_backup_readings(
    ordered: Sequence[QuotaReading],
    *,
    is_zh: bool,
    now: float,
) -> Text:
    """Render one quota window per line (`<= 34` cells) so `375px` viewports never wrap mid-reset."""
    out = Text()
    for idx, row in enumerate(ordered):
        if idx:
            out.append("\n")
        family = _display_pool_family(row.pool)
        duration = _format_window_duration(row.minutes, is_zh=is_zh, compact=True)
        amount = _format_reading_amount(row)
        if family:
            out.append(f"{family} ")
        if duration:
            out.append(f"{duration} ", style="dim")
        out.append(amount, style=_reading_amount_style(row))
        if reset := _format_reset_runway_clause(
            row.resets_at,
            is_zh=is_zh,
            narrow=True,
            now=now,
        ):
            out.append(reset, style="dim")
    return out


def _append_profile_exhaustion_or_ready(
    target: Text,
    profile: SavedAccountProfile,
    *,
    is_zh: bool,
    now: float | None = None,
) -> None:
    """Append recorded exhaustion countdown or healthy status onto `target`."""
    if not profile.exhausted_models:
        target.append("可用" if is_zh else "ready", style=COLOR_GREEN)
        return
    base_now = time.time() if now is None else now
    future = [
        reset for _, reset in profile.exhausted_models if reset is not None and reset > base_now
    ]
    if future:
        eta = format_compact_eta_seconds(max(future) - base_now)
        target.append(
            f"额度耗尽（约 {eta} 后重置）" if is_zh else f"quota out (resets in {eta})",
            style=f"bold {COLOR_AMBER}",
        )
    else:
        target.append("额度耗尽" if is_zh else "quota out", style=f"bold {COLOR_AMBER}")
