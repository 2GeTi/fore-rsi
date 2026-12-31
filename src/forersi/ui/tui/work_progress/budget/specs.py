# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Role allocation, duration/token/USD budget parsers, and pure quota table formatters."""

from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from datetime import datetime
from typing import Any, Literal, cast

from rich.text import Text

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.account_profiles import SavedAccountProfile, format_compact_eta_seconds
from forersi.agent_runtimes.authentication import (
    default_harness_allocation_model,
    default_harness_effort,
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
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.exploration_pool import format_seconds
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

__all__ = [
    "ALL_HARNESS_KEYS",
    "adjust_allocations_concurrency",
    "append_standby_harness_spec",
    "build_backend_preset_role_spec",
    "bump_budget_limit_value",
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

ALL_HARNESS_KEYS: tuple[str, ...] = ("antigravity", "codex", "claude", "pi")
_KNOWN_HARNESS_TOKENS: frozenset[str] = frozenset({"agy", "antigravity", "codex", "claude", "pi"})
LEAD_REVIEW_ROLES = frozenset(
    {"coordinator", "supervisor", "maintainer", "checker", "watchdog", "auditor"}
)
_EFFORTS = frozenset({"off", "minimal", "low", "medium", "high", "xhigh", "max"})
_UNLIM = frozenset({"", "none", "null", "unlimited", "inf", "∞", "不限", "无", "无限", "off"})
_DUR_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([dhms]?)", flags=re.IGNORECASE)
_ALLOC_RE = re.compile(
    r"^\s*(?:([a-zA-Z0-9_-]+)\s*[/:\s]\s*)?([^\s@]+?)"
    r"(?:\s*@\s*([a-zA-Z0-9_-]+))?"
    r"(?:\s*(?:(?:\s+[xX]|[×*])\s*|\s+)(unlimited|∞|\d+))?\s*$",
    flags=re.IGNORECASE,
)
_PI_LABELS = {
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
_PI_KEY_ONLY = frozenset({"deepseek", "openrouter", "moonshot", "moonshotai", "moonshotai-cn"})


def _match_prior_allocation_index(
    prior_allocations: Sequence[AgentAllocation],
    *,
    used_prior: set[int],
    chunk_index: int,
    canonical_harness: str,
    resolved_model: str | None,
    default_harness: str,
) -> int | None:
    if not prior_allocations:
        return None
    if chunk_index < len(prior_allocations) and chunk_index not in used_prior:
        cand = prior_allocations[chunk_index]
        if (
            canonical_harness_name(cand.harness or default_harness) == canonical_harness
            and cand.model == resolved_model
        ):
            return chunk_index
    for i, cand in enumerate(prior_allocations):
        if i in used_prior:
            continue
        if (
            canonical_harness_name(cand.harness or default_harness) == canonical_harness
            and cand.model == resolved_model
        ):
            return i
    if resolved_model is not None:
        for i, cand in enumerate(prior_allocations):
            if i not in used_prior and cand.model == resolved_model:
                return i
    if chunk_index < len(prior_allocations) and chunk_index not in used_prior:
        return chunk_index
    return None


def parse_role_allocations_spec(
    raw: str, *, default_harness: str, prior_allocations: list[AgentAllocation]
) -> list[AgentAllocation]:
    """Parse `harness/model@effort x quota, ...` into validated `AgentAllocation` entries."""
    chunks = [c.strip() for c in re.split(r"[,;]+", raw) if c.strip()]
    if not chunks:
        raise ValueError("Each role requires at least one model allocation.")
    def_sub = prior_allocations[0].max_subagents if prior_allocations else None
    def_elastic = prior_allocations[0].elastic_slots if prior_allocations else None
    used_prior: set[int] = set()
    out: list[AgentAllocation] = []
    for idx, chunk in enumerate(chunks):
        if (m := _ALLOC_RE.match(chunk)) is None:
            raise ValueError(
                f"Cannot parse allocation {chunk!r} (expected e.g. codex@medium x 3 or claude/model@medium x 2)"
            )
        rh, rm, reff, rq = m.groups()
        clean_rm = rm.strip()
        if rh is None and clean_rm.lower() in _KNOWN_HARNESS_TOKENS:
            rh = clean_rm
            resolved_model: str | None = None
        else:
            resolved_model = None if clean_rm.lower() in ("default", "auto") else clean_rm
        badge = display_harness_badge(rh or default_harness)
        canon = canonical_harness_name("agy" if badge == "agy" else badge)
        hval: AgentHarness = "agy" if canon == "antigravity" else canon
        matched_idx = _match_prior_allocation_index(
            prior_allocations,
            used_prior=used_prior,
            chunk_index=idx,
            canonical_harness=canon,
            resolved_model=resolved_model,
            default_harness=default_harness,
        )
        matched_prior = prior_allocations[matched_idx] if matched_idx is not None else None
        if matched_idx is not None:
            used_prior.add(matched_idx)
        peff = (
            matched_prior.effort
            if matched_prior is not None
            and canonical_harness_name(matched_prior.harness or default_harness) == canon
            else next(
                (
                    p.effort
                    for p in prior_allocations
                    if canonical_harness_name(p.harness or default_harness) == canon
                ),
                None,
            )
        )
        eff = (reff or peff or default_harness_effort(canon)).strip().lower()
        if eff not in _EFFORTS:
            raise ValueError(f"Unknown effort {eff!r} in {chunk!r}")
        quota: int | str = (
            1 if rq is None else ("unlimited" if rq.lower() in ("unlimited", "∞") else int(rq))
        )
        if matched_prior is not None:
            out.append(
                matched_prior.model_copy(
                    update={
                        "harness": hval,
                        "model": resolved_model,
                        "effort": cast("ReasoningEffort", eff),
                        "quota": cast("Any", quota),
                    }
                )
            )
        else:
            sub = next(
                (p.max_subagents for p in prior_allocations if p.model == resolved_model), def_sub
            )
            out.append(
                AgentAllocation(
                    harness=hval,
                    model=resolved_model,
                    effort=cast("ReasoningEffort", eff),
                    quota=cast("Any", quota),
                    max_subagents=sub,
                    elastic_slots=def_elastic,
                )
            )
    return out


def format_allocation_spec(allocations: list[AgentAllocation], *, default_harness: str) -> str:
    return ", ".join(
        f"{display_harness_badge(a.harness or default_harness)}"
        f"{f'/{a.model}' if a.model else ''}"
        f"@{a.effort or default_harness_effort(a.harness or default_harness)} x "
        f"{'∞' if a.quota == 'unlimited' else a.quota}"
        for a in allocations
    )


def count_active_role_slots(allocations: Sequence[AgentAllocation]) -> str:
    if any(a.quota == "unlimited" for a in allocations):
        return "∞"
    return str(sum(max(0, int(a.quota)) for a in allocations))


def adjust_allocations_concurrency(
    allocations: Sequence[AgentAllocation], delta: int
) -> list[AgentAllocation] | None:
    if any(a.quota == "unlimited" for a in allocations):
        return None
    upd = list(allocations)
    act = [i for i, a in enumerate(upd) if int(a.quota) > 0]
    if delta < 0 and sum(int(upd[i].quota) for i in act) <= 1:
        return None
    tgt = act[-1] if act else 0
    nxt = max(0, int(upd[tgt].quota) + delta)
    if nxt == 0 and len(act) <= 1:
        nxt = 1
    upd[tgt] = upd[tgt].model_copy(update={"quota": nxt})
    return upd


def prune_zero_quota_allocations(allocations: Sequence[AgentAllocation]) -> list[AgentAllocation]:
    kept = [a for a in allocations if a.quota != 0]
    return kept if kept or not allocations else [allocations[0].model_copy(update={"quota": 1})]


def build_backend_preset_role_spec(
    role_name: str,
    current_allocations: Sequence[AgentAllocation],
    *,
    harness_alias: str,
    lead_model: str | None = None,
    pool_model: str | None = None,
    lead_effort: str | None = None,
    pool_effort: str | None = None,
) -> tuple[str, str]:
    canon = normalize_budget_harness_key(harness_alias)
    badge = display_harness_badge(canon)
    peff = next(
        (
            a.effort
            for a in current_allocations
            if a.harness and normalize_budget_harness_key(a.harness) == canon
        ),
        None,
    )
    eff = peff or default_harness_effort(canon)
    qlbl = (
        "∞"
        if any(a.quota == "unlimited" for a in current_allocations)
        else str(max(1, sum(int(a.quota) for a in current_allocations)))
    )
    lead = role_name.strip().lower() in LEAD_REVIEW_ROLES
    model = (lead_model if lead else pool_model) or default_harness_allocation_model(canon)
    chosen = (lead_effort or eff) if lead else (pool_effort or eff)
    mpart = f"/{model}" if model else ""
    return f"{badge}{mpart}@{chosen} x {qlbl}", qlbl


def append_standby_harness_spec(raw_spec: str, harness_alias: str) -> str:
    canon = normalize_budget_harness_key(harness_alias)
    model_name = default_harness_allocation_model(canon)
    badge = display_harness_badge(canon)
    if re.search(rf"(?:^|[,;\s]){re.escape(badge)}(?:[/@]|$)", raw_spec):
        return raw_spec
    mpart = f"/{model_name}" if model_name else ""
    stby = f"{badge}{mpart}@{default_harness_effort(canon)} x 0"
    return f"{raw_spec.strip()}, {stby}" if raw_spec.strip() else stby


def resolve_migrated_entry_harness_updates(
    new_roles: Mapping[str, list[AgentAllocation]], *, default_harness: str, is_running: bool
) -> dict[str, object]:
    if is_running:
        return {}
    pairs = [
        (canonical_harness_name(a.harness or default_harness), a.model)
        for rs in new_roles.values()
        for a in rs
        if a.quota != 0
    ]
    if not pairs or any(h == canonical_harness_name(default_harness) for h, _ in pairs):
        return {}
    nh, nm = pairs[0]
    return {"harness": "agy" if nh == "antigravity" else nh, "entry_model": nm}


def infer_active_harness_model(
    revision: TaskRevision | None, harness_key: str, *, default_harness: str
) -> str | None:
    if revision is None:
        return None
    for rs in revision.task_submission.agent_team.roles.values():
        for a in rs:
            if (
                a.quota != 0
                and a.model
                and normalize_budget_harness_key(a.harness or default_harness) == harness_key
            ):
                return a.model
    return None


def bump_budget_limit_value(
    action_id: str, raw_value: str, *, elapsed_seconds: float, spent_usd: float, used_tokens: int
) -> tuple[Literal["time", "cost", "token", "pause_cost"], str] | None:
    clears: dict[str, Literal["time", "cost", "token", "pause_cost"]] = {
        "clear-time": "time",
        "clear-cost": "cost",
        "clear-token": "token",
        "clear-pause-cost": "pause_cost",
    }
    if kind := clears.get(action_id):
        return kind, ""
    if action_id in ("bump-time-2h", "bump-time-6h"):
        ps: float | None = None
        with suppress(ValueError):
            ps = parse_duration_input(raw_value)
        delta = 7200.0 if action_id.endswith("2h") else 21600.0
        return "time", format_duration_input(
            max(ps if ps is not None else 0.0, elapsed_seconds) + delta
        )
    usd_map: dict[str, tuple[Literal["cost", "pause_cost"], float]] = {
        "bump-cost-200": ("cost", 200.0),
        "bump-cost-500": ("cost", 500.0),
        "bump-pause-cost-50": ("pause_cost", 50.0),
        "bump-pause-cost-100": ("pause_cost", 100.0),
    }
    if spec := usd_map.get(action_id):
        pc: float | None = None
        with suppress(ValueError):
            pc = parse_usd_input(raw_value)
        return spec[0], f"{round(max(pc if pc is not None else 0.0, spent_usd) + spec[1], 2):g}"
    if action_id in ("bump-token-500m", "bump-token-2b"):
        pt: int | None = None
        with suppress(ValueError):
            pt = parse_token_input(raw_value)
        delta_t = 500_000_000 if action_id.endswith("500m") else 2_000_000_000
        return "token", format_token_input(max(pt if pt is not None else 0, used_tokens) + delta_t)
    return None


def parse_duration_input(raw: str) -> float | None:
    s = raw.strip().lower()
    if s in _UNLIM:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        if (v := float(s)) <= 0:
            raise ValueError("Time budget must be positive or blank.")
        return v
    tot, pos, mult = 0.0, 0, {"d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0}
    for m in _DUR_RE.finditer(s):
        if s[pos : m.start()].strip():
            raise ValueError(f"Invalid duration format: {raw!r}")
        pos = m.end()
        tot += float(m.group(1)) * mult[(m.group(2) or "s").lower()]
    if s[pos:].strip() or tot <= 0:
        raise ValueError(f"Invalid duration format: {raw!r}")
    return round(tot, 1)


def parse_usd_input(raw: str) -> float | None:
    s = raw.strip().lower().lstrip("$").replace(",", "").strip()
    if s in _UNLIM:
        return None
    try:
        v = float(s)
    except ValueError as exc:
        raise ValueError(f"Invalid USD budget: {raw!r}") from exc
    if v <= 0:
        raise ValueError("USD budget must be greater than 0 or blank.")
    return round(v, 4)


def parse_token_input(raw: str) -> int | None:
    s = raw.strip().lower().replace(",", "").strip()
    if s in _UNLIM:
        return None
    if (m := re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kmb]?)", s)) is None:
        raise ValueError(f"Invalid token budget: {raw!r} (examples: 500M, 2B)")
    tot = round(
        float(m.group(1)) * {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[m.group(2)]
    )
    if tot <= 0:
        raise ValueError("Token budget must be greater than 0 or blank.")
    return tot


def format_duration_input(seconds: float | None) -> str:
    if seconds is None or seconds <= 0:
        return ""
    r = round(seconds)
    if r % 3600 == 0:
        return f"{r // 3600}h"
    if r % 60 == 0:
        h, m = divmod(r // 60, 60)
        return f"{h}h{m}m" if h else f"{m}m"
    return format_seconds(r)


def format_token_input(tokens: int | None) -> str:
    if tokens is None or tokens <= 0:
        return ""
    for unit, scale in (("B", 1_000_000_000), ("M", 1_000_000), ("K", 1_000)):
        if tokens % scale == 0:
            return f"{tokens // scale}{unit}"
    return str(tokens)


def format_account_quota(quota: AccountQuota, *, is_zh: bool, narrow: bool = False) -> str:
    """Align local timestamps and native units under each account, ordering weekly windows first."""
    if not quota.readings:
        return ""
    chk_t = datetime.fromtimestamp(quota.checked).strftime("%H:%M")
    rows = []
    for r in sorted(quota.readings, key=_sort_key):
        amt = _amt(r)
        bal = amt if narrow else (f"剩余 {amt}" if is_zh else f"{amt} left")
        rst = ""
        if r.resets_at is not None and r.resets_at > 0:
            st = datetime.fromtimestamp(r.resets_at).strftime("%m-%d %H:%M")
            rst = f"{st} 重置" if is_zh else f"reset {st}"
        chk = "" if narrow else (f"查询于 {chk_t}" if is_zh else f"checked {chk_t}")
        rows.append((_family(r.pool), _win_dur(r.minutes, is_zh), bal, rst, chk))
    sep = " " if narrow else "  "
    ws = [max(map(display_cell_len, col)) for col in zip(*rows, strict=True)]
    return "\n".join(
        sep.join(
            c + " " * (w - display_cell_len(c)) for c, w in zip(row, ws, strict=True) if w > 0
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
    pi_providers: Sequence[str] = (),
) -> Text:
    """Pure formatter for a profile's quota windows, expiry runway, and preloaded Pi providers."""
    base_now = time.time() if now is None else now
    if quota is not None and quota.readings:
        return _render_backup_readings(
            sorted(quota.readings, key=_sort_key), is_zh, narrow, base_now
        )
    if checking:
        return Text("正在查询额度…" if is_zh else "Checking quota…", style="dim")
    if profile.harness == "pi" and pi_providers and not (set(pi_providers) & _PI_KEY_ONLY):
        line = Text(", ".join(_PI_LABELS.get(p, p) for p in pi_providers[:2]) + "  ", style="dim")
        _append_exhaustion(line, profile, is_zh, base_now)
        return line
    if profile.exhausted_models:
        line = Text()
        _append_exhaustion(line, profile, is_zh, base_now)
        return line
    return Text(
        "暂无额度读数（点刷新状态查询）" if is_zh else "No cached quota (click Refresh)",
        style="dim",
    )


def _sort_key(r: QuotaReading) -> tuple[int, int, str]:
    low = r.pool.lower()
    rank = (
        0
        if low.startswith(("gemini-", "gemini_"))
        else (
            1
            if low.startswith(("3p-", "3p_", "claude-", "claude_"))
            else (2 if low in ("codex", "claude") else 3)
        )
    )
    return (rank, -(r.minutes if r.minutes is not None else 0), low)


def _family(pool: str) -> str:
    low = pool.lower()
    if low in ("codex", "claude"):
        return ""
    if low.startswith(("gemini-", "gemini_")):
        return "Gemini"
    return "Claude/GPT" if low.startswith(("3p-", "3p_", "claude-", "claude_")) else pool


def _win_dur(minutes: int | None, is_zh: bool, compact: bool = False) -> str:
    if minutes is None or minutes <= 0:
        return ""
    if minutes % 1440 == 0:
        return f"{minutes // 1440}{' 天' if is_zh else 'd'}"
    if minutes % 60 == 0:
        return f"{minutes // 60}{'h' if (compact or not is_zh) else ' 小时'}"
    return f"{minutes}{'m' if (compact or not is_zh) else ' 分钟'}"


def _reset_clause(resets_at: int | None, is_zh: bool, narrow: bool, now: float) -> str:
    if resets_at is None or resets_at <= 0:
        return ""
    st = datetime.fromtimestamp(resets_at).strftime("%m-%d %H:%M")
    if resets_at > now:
        eta = format_compact_eta_seconds(resets_at - now)
        if narrow:
            return f" (距过期 {eta})" if is_zh else f" ({eta} to reset)"
        return f"(距过期 {eta}, {st})" if is_zh else f"({eta} to reset, {st})"
    lead = " " if narrow else ""
    return f"{lead}({st} 重置)" if is_zh else f"{lead}(reset {st})"


def _amt(r: QuotaReading) -> str:
    return (
        f"{round(r.remaining, 1):g}%"
        if r.unit == "%"
        else f"{f'{r.remaining:,.8f}'.rstrip('0').rstrip('.')} {r.unit}"
    )


def _rstyle(r: QuotaReading) -> str:
    if r.unit == "%":
        return (
            f"bold {COLOR_ROSE}"
            if r.remaining <= 0.5
            else (f"bold {COLOR_AMBER}" if r.remaining <= 20.0 else COLOR_GREEN)
        )
    return f"bold {COLOR_ROSE}" if r.remaining <= 0.0 else COLOR_GREEN


def _render_backup_readings(
    ordered: Sequence[QuotaReading], is_zh: bool, narrow: bool, now: float
) -> Text:
    out = Text()
    if narrow:
        for i, r in enumerate(ordered):
            if i:
                out.append("\n")
            if fam := _family(r.pool):
                out.append(f"{fam} ")
            if dur := _win_dur(r.minutes, is_zh, compact=True):
                out.append(f"{dur} ", style="dim")
            out.append(_amt(r), style=_rstyle(r))
            if rst := _reset_clause(r.resets_at, is_zh, True, now):
                out.append(rst, style="dim")
        return out

    if all(r.unit != "%" for r in ordered):
        for i, r in enumerate(ordered):
            if i:
                out.append("   ")
            out.append(f"{r.pool} ", style="dim")
            out.append(f"剩余 {_amt(r)}" if is_zh else f"{_amt(r)} left", style=_rstyle(r))
        return out

    grouped: dict[str, list[QuotaReading]] = {}
    for r in ordered:
        grouped.setdefault(_family(r.pool), []).append(r)
    fam_w = max(12, *(display_cell_len(f) + 2 for f in grouped if f)) if any(grouped) else 0
    for ri, (fam, rs) in enumerate(grouped.items()):
        if ri:
            out.append("\n")
        if fam_w:
            out.append(fam, style="bold" if fam else "")
            if (pad := fam_w - display_cell_len(fam)) > 0:
                out.append(" " * pad)
        for ci, r in enumerate(rs):
            if ci:
                out.append("   ")
            if dur := _win_dur(r.minutes, is_zh):
                out.append(f"{dur} ", style="dim")
            out.append(f"剩余 {_amt(r)}" if is_zh else f"{_amt(r)} left", style=_rstyle(r))
            if rst := _reset_clause(r.resets_at, is_zh, False, now):
                out.append(f" {rst}", style="dim")
    return out


def _append_exhaustion(target: Text, profile: SavedAccountProfile, is_zh: bool, now: float) -> None:
    if not profile.exhausted_models:
        target.append("可用" if is_zh else "ready", style=COLOR_GREEN)
        return
    future = [rst for _, rst in profile.exhausted_models if rst is not None and rst > now]
    if future:
        eta = format_compact_eta_seconds(max(future) - now)
        lbl = f"额度耗尽（约 {eta} 后重置）" if is_zh else f"quota out (resets in {eta})"
    else:
        lbl = "额度耗尽" if is_zh else "quota out"
    target.append(lbl, style=f"bold {COLOR_AMBER}")
