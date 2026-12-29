# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only OAuth pool health projections, model-family readiness, and logical seat discovery.

Sits cleanly above `oauth_pool` and `quota_monitor` with zero mutations: discovers logical team
seats across parent, companion sidecar, and managed inner RSI runs, computes per-family quota
health (`SessionOAuthPoolHealth`), and formats canonical healthy model slugs for `Coordinator`.
"""

from __future__ import annotations

import re
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

from forersi.agent_runtimes.quota_monitor import (
    AccountQuota,
    currency_pool_matches_model,
    has_depleted_model_bucket,
    is_profile_quota_healthy,
    peek_cached_account_quota,
    quota_pool_matches_model,
)
from forersi.config import WorkflowConfig
from forersi.utils.paths import read_json_object
from forersi.workflow_runtimes.exploration_pool.task_state import (
    normalize_budget_harness_key,
    read_latest_task_revision,
    resolve_exploration_cadence_policy,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import find_managed_inner_directories

from .inspection import ISOLATED_PROFILE_HARNESSES
from .oauth_pool import (
    SESSION_OAUTH_PROFILES_FILENAME,
    SessionOAuthPoolSnapshot,
    describe_session_oauth_pool,
    is_seat_lease_stale,
    match_saved_profile,
    normalize_node_host_token,
    resolve_coupled_oauth_session_dirs,
    resolve_default_session_node_label,
    resolve_leased_profile,
)
from .profiles import (
    SavedAccountProfile,
    earliest_profile_quota_reset,
    list_account_profiles,
)
from .quota_state import (
    CLAUDE_DEFAULT_SONNET_KEY,
    CODEX_DEFAULT_MAIN_KEY,
    CODEX_SPARK_TIER_TOKENS,
    GOOGLE_AI_ULTRA_POOL_KEY,
    classify_harness_model_quota_family,
    format_compact_eta_seconds,
    harness_model_matches_quota_key,
    resolve_effective_harness_model,
)
from .seat_routing import (
    is_member_mid_conversation,
    resolve_member_session_oauth_profile_id,
)
from .session_keys import (
    describe_session_auth,
    match_seat_assignment,
    normalize_member_base_seat,
    parse_member_seat_and_generation,
    read_cached_private_json,
    resolve_owning_pool_session_dir,
    session_harness_dir,
)

__all__ = [
    "OAuthPoolFamilyHealth",
    "SeatAccountBinding",
    "SessionOAuthPoolHealth",
    "collect_session_active_harness_models",
    "discover_session_seat_bindings",
    "format_seat_model_family",
    "format_session_model_family_readiness_line",
    "healthy_family_canonical_slugs",
    "summarize_matched_model_bucket_quota",
    "summarize_session_model_family_readiness",
    "summarize_session_oauth_pool_health",
]

_ALL_HEALTH_HARNESS_KEYS: tuple[str, ...] = ("antigravity", "codex", "claude", "pi")
_CANONICAL_ROLE_WORKGROUP: dict[str, tuple[str, str]] = {
    "coordinator": ("global", "coordinator"),
    "supervisor": ("supervisors", "supervisor"),
    "maintainer": ("maintainers", "maintainer"),
    "explorer": ("explorers", "explorer"),
    "experimenter": ("experimenters", "experimenter"),
    "checker": ("checkers", "checker"),
    "watchdog": ("watchdogs", "watchdog"),
    "auditor": ("watchdogs", "watchdog"),
    "knowledge": ("knowledge", "knowledge"),
}
_WORKGROUP_DISPLAY_ORDER: dict[str, int] = {
    "global": 0,
    "supervisors": 1,
    "maintainers": 2,
    "explorers": 3,
    "experimenters": 4,
    "checkers": 5,
    "watchdogs": 6,
    "knowledge": 7,
}


@dataclass(frozen=True, slots=True)
class OAuthPoolFamilyHealth:
    """Per-quota-family availability inside a session OAuth pool when multiple families are active."""

    family: str
    enabled_count: int
    healthy_count: int
    cooling_count: int
    earliest_reset_eta: str | None = None


@dataclass(frozen=True, slots=True)
class SessionOAuthPoolHealth:
    """Non-secret pool concurrency and per-account cooldown/relay health for one backend."""

    harness: str
    enabled_count: int
    total_saved_count: int
    healthy_count: int
    cooling_count: int
    earliest_reset_eta: str | None = None
    enabled_labels: tuple[str, ...] = ()
    family_pools: tuple[OAuthPoolFamilyHealth, ...] = ()

    @property
    def has_starved_family(self) -> bool:
        """Return `True` when any active model family in an enabled pool has `0` healthy accounts."""
        return self.enabled_count > 0 and (
            self.healthy_count <= 0 or any(fp.healthy_count <= 0 for fp in self.family_pools)
        )


@dataclass(frozen=True, slots=True)
class SeatAccountBinding:
    """Logical team seat, live runtime activity, and active vs pinned OAuth account binding."""

    session_directory: Path
    session_scope_label: str
    workgroup: str
    base_agent: str
    base_full_seat: str
    active_agent: str
    role_name: str
    harness: str
    model: str | None
    member_state: str
    active_item_ids: tuple[str, ...]
    is_mid_conversation: bool
    assignment_mode: Literal["auto", "pinned"]
    assigned_profile_id: str | None
    assigned_profile_label: str | None
    active_profile_id: str | None
    active_profile_label: str | None
    pending_boundary_switch: bool
    node_label: str = "local"
    model_family: str = ""
    matched_quota_summary: str = ""

    def to_remote_dict(self, owning_dir: Path) -> dict[str, object]:
        """Serialize non-secret seat binding metadata for `remote_account_pools.json`."""
        data = asdict(self)
        data.pop("session_directory", None)
        rel_scope = ""
        with suppress(OSError, ValueError):
            if self.session_directory.resolve() != owning_dir:
                rel_scope = self.session_directory.resolve().name
        data["seat_session_name"] = rel_scope
        data["active_item_ids"] = list(self.active_item_ids)
        return data

    @classmethod
    def from_remote_dict(
        cls,
        raw: Mapping[str, object],
        base_dir: Path,
        harness: str,
        *,
        default_node_label: str = "remote",
    ) -> SeatAccountBinding:
        """Hydrate a `SeatAccountBinding` from a non-secret `remote_account_pools.json` entry."""
        seat_sess = str(raw.get("seat_session_name") or "").strip()
        mode: Literal["auto", "pinned"] = (
            "pinned" if str(raw.get("assignment_mode") or "") == "pinned" else "auto"
        )
        opt = lambda k: str(v) if isinstance(v := raw.get(k), str) and v else None  # noqa: E731
        model_val = opt("model")
        return cls(
            session_directory=(base_dir / seat_sess) if seat_sess else base_dir,
            session_scope_label=str(raw.get("session_scope_label") or ""),
            workgroup=str(raw.get("workgroup") or ""),
            base_agent=str(raw.get("base_agent") or ""),
            base_full_seat=str(raw.get("base_full_seat") or ""),
            active_agent=str(raw.get("active_agent") or ""),
            role_name=str(raw.get("role_name") or ""),
            harness=harness,
            model=model_val,
            member_state=str(raw.get("member_state") or "sleeping"),
            active_item_ids=tuple(
                str(x)
                for x in cast("Sequence[object]", raw.get("active_item_ids") or ())
                if isinstance(x, str) and x
            ),
            is_mid_conversation=bool(raw.get("is_mid_conversation", False)),
            assignment_mode=mode,
            assigned_profile_id=opt("assigned_profile_id"),
            assigned_profile_label=opt("assigned_profile_label"),
            active_profile_id=opt("active_profile_id"),
            active_profile_label=opt("active_profile_label"),
            pending_boundary_switch=bool(raw.get("pending_boundary_switch", False)),
            node_label=str(raw.get("node_label") or default_node_label),
            model_family=str(
                raw.get("model_family") or format_seat_model_family(harness, model_val)
            ),
            matched_quota_summary=str(raw.get("matched_quota_summary") or ""),
        )


def format_seat_model_family(harness_key: str, model: str | None) -> str:
    """Return the human-readable quota bucket family governing `(harness_key, model)`."""
    normalized = normalize_budget_harness_key(harness_key)
    raw_model = (model or "").strip()
    lower = raw_model.lower()
    tokens = set(re.findall(r"[a-z0-9]+", lower))
    if normalized == "antigravity":
        if tokens & {"claude", "sonnet", "opus", "haiku", "gpt", "o3", "o4", "3p"}:
            return "Claude/GPT"
        return "Gemini Flash" if (tokens & {"flash", "helium", "lite"}) else "Gemini"
    if normalized == "codex":
        return "Codex Spark" if (tokens & CODEX_SPARK_TIER_TOKENS) else "Codex"
    if normalized == "claude":
        for tier_tok, label in (
            ("opus", "Claude Opus"),
            ("sonnet", "Claude Sonnet"),
            ("haiku", "Claude Haiku"),
        ):
            if tier_tok in tokens:
                return label
        return "Claude"
    if "/" in raw_model and (prov := raw_model.split("/", 1)[0].strip()):
        return prov.capitalize()
    for prefix, label in (
        ("deepseek", "DeepSeek"),
        ("kimi", "Kimi"),
        ("moonshot", "Moonshot"),
        ("grok", "Grok"),
        ("gemini", "Gemini"),
        ("claude", "Claude"),
        ("gpt", "OpenAI"),
    ):
        if lower.startswith(prefix):
            return label
    return "Pi" if normalized == "pi" else normalized.capitalize()


def summarize_matched_model_bucket_quota(
    harness_key: str,
    profile: SavedAccountProfile | None,
    quota: AccountQuota | None,
    model: str | None,
    *,
    now: float | None = None,
) -> str:
    """Format real-time remaining `%` or balance (and reset ETA) for `seat`'s matched model bucket."""
    normalized = normalize_budget_harness_key(harness_key)
    base_now = time.time() if now is None else now
    matched_percent: list[tuple[float, float | None]] = []
    matched_currency: list[tuple[str, float]] = []
    if quota is not None and quota.readings:
        for row in quota.readings:
            if row.resets_at is not None and row.resets_at <= base_now:
                continue
            if row.unit == "%":
                if quota_pool_matches_model(row.pool, model, harness=normalized):
                    matched_percent.append(
                        (
                            max(0.0, min(100.0, float(row.remaining))),
                            float(row.resets_at) if row.resets_at is not None else None,
                        )
                    )
            elif currency_pool_matches_model(
                row.pool,
                model,
                profile_dir=profile.config_directory if profile is not None else None,
            ):
                matched_currency.append((row.unit or "USD", float(row.remaining)))

    exhausted_reset: float | None = None
    if profile is not None:
        for recorded_key, reset_ts in profile.exhausted_models:
            if harness_model_matches_quota_key(
                normalized,
                model,
                recorded_key,
                profile_id=profile.profile_id,
                profile_dir=profile.config_directory,
                is_default_profile=(profile.profile_id == "default"),
            ) and (reset_ts is None or reset_ts > base_now):
                if reset_ts is not None and (exhausted_reset is None or reset_ts < exhausted_reset):
                    exhausted_reset = float(reset_ts)
                elif exhausted_reset is None:
                    exhausted_reset = 0.0

    if matched_percent:
        matched_percent.sort(
            key=lambda item: (item[0], item[1] if item[1] is not None else float("inf"))
        )
        rem_pct, reset_at = matched_percent[0]
        if exhausted_reset is not None and rem_pct > 0.5:
            rem_pct = 0.0
            reset_at = exhausted_reset if exhausted_reset > base_now else reset_at
        pct_str = f"{round(rem_pct)}%"
        if reset_at is not None and reset_at > base_now and rem_pct < 99.5:
            return f"{pct_str} · {format_compact_eta_seconds(reset_at - base_now)}"
        return pct_str
    if matched_currency:
        unit, balance = matched_currency[0]
        sym = (
            "$"
            if unit.upper() in ("USD", "$")
            else ("¥" if unit.upper() in ("CNY", "RMB", "¥") else f"{unit} ")
        )
        return f"{sym}{balance:.2f}"
    if exhausted_reset is not None:
        return (
            f"0% · {format_compact_eta_seconds(exhausted_reset - base_now)}"
            if exhausted_reset > base_now
            else "0%"
        )
    return ""


def summarize_session_oauth_pool_health(
    harness_key: str,
    session_directory: Path | None = None,
    *,
    model: str | None = None,
    active_models: Sequence[str | None] | None = None,
    members: Sequence[Mapping[str, object]] = (),
    live_members: Sequence[Mapping[str, object]] | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> SessionOAuthPoolHealth:
    """Summarize enabled pool concurrency, healthy relay capacity, and cooling accounts.

    Evaluates quota windows and recorded model exhaustions strictly against the physical quota
    buckets active in `session_directory` (and coupled inner/companion runs) so unrelated depleted
    buckets (such as `3p-weekly == 0%` during a pure Gemini session) never pollute healthy counts.
    """
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return SessionOAuthPoolHealth(normalized, 0, 0, 0, 0, None, ())
    if (
        session_directory is not None
        and describe_session_auth(normalized, session_directory, default_model=model).mode
        == "api_key"
    ):
        return SessionOAuthPoolHealth(normalized, 0, 0, 0, 0, None, ())
    base_now = time.time() if now is None else now
    all_saved = list_account_profiles(normalized, home=home, now=base_now)
    pool = describe_session_oauth_pool(normalized, session_directory, home=home, now=base_now)
    if not pool.enabled_profiles:
        return SessionOAuthPoolHealth(normalized, 0, len(all_saved), 0, 0, None, ())

    effective_members = tuple(live_members) if live_members is not None else members
    if model is not None:
        resolved_models: tuple[str | None, ...] = (model,)
    elif active_models is not None:
        resolved_models = tuple(active_models) or (None,)
    else:
        discovered_models = collect_session_active_harness_models(
            normalized,
            session_directory,
            members=effective_members,
        )
        resolved_models = discovered_models if discovered_models else (None,)

    primary_prof = next(
        (p for p in pool.enabled_profiles if p.is_active),
        pool.enabled_profiles[0],
    )
    models_by_family: OrderedDict[str, list[str | None]] = OrderedDict()
    for candidate_model in resolved_models:
        family_name = classify_harness_model_quota_family(
            normalized,
            candidate_model,
            profile_id=primary_prof.profile_id,
            profile_dir=primary_prof.config_directory,
            is_default_profile=(primary_prof.profile_id == "default"),
            home=home,
        )
        bucket = models_by_family.setdefault(family_name, [])
        if candidate_model not in bucket:
            bucket.append(candidate_model)

    enabled_total = len(pool.enabled_profiles)
    profile_ids = [p.profile_id for p in pool.enabled_profiles]
    family_summaries: list[OAuthPoolFamilyHealth] = []
    all_future_resets: list[float] = []
    starved_family_resets: list[float] = []
    any_cooling_profiles: set[str] = set()

    for family_name, family_models in models_by_family.items():
        healthy_counts_by_model: list[int] = []
        fam_cooling_profiles: set[str] = set()
        fam_resets: list[float] = []
        for fam_model in family_models:
            model_healthy = 0
            for prof in pool.enabled_profiles:
                usable = is_profile_quota_healthy(
                    normalized,
                    prof,
                    model=fam_model,
                    home=home,
                    now=base_now,
                )
                has_bucket_cooldown = has_depleted_model_bucket(
                    normalized,
                    prof,
                    target_models=(fam_model,),
                    home=home,
                    now=base_now,
                    future_resets_out=fam_resets,
                )
                if usable and not has_bucket_cooldown:
                    model_healthy += 1
                else:
                    fam_cooling_profiles.add(prof.profile_id)
            healthy_counts_by_model.append(model_healthy)
        fam_healthy = min(healthy_counts_by_model) if healthy_counts_by_model else 0
        fam_cooling = len(fam_cooling_profiles)
        any_cooling_profiles.update(fam_cooling_profiles)

        fam_eta: str | None = None
        if fam_resets:
            all_future_resets.extend(fam_resets)
            if fam_healthy == 0:
                starved_family_resets.extend(fam_resets)
            earliest_fam_ts = min(fam_resets)
            if earliest_fam_ts > base_now:
                fam_eta = format_compact_eta_seconds(earliest_fam_ts - base_now)
        elif fam_cooling > 0:
            fam_fallback_ts: list[float] = []
            for fam_model in family_models:
                pair = earliest_profile_quota_reset(
                    normalized,
                    model=fam_model,
                    max_exhausted_at=base_now,
                    profile_ids=profile_ids,
                    home=home,
                )
                if pair is not None and pair[1] > base_now:
                    fam_fallback_ts.append(pair[1])
            if fam_fallback_ts:
                all_future_resets.extend(fam_fallback_ts)
                if fam_healthy == 0:
                    starved_family_resets.extend(fam_fallback_ts)
                fam_eta = format_compact_eta_seconds(min(fam_fallback_ts) - base_now)

        family_summaries.append(
            OAuthPoolFamilyHealth(
                family=family_name,
                enabled_count=enabled_total,
                healthy_count=fam_healthy,
                cooling_count=fam_cooling,
                earliest_reset_eta=fam_eta,
            )
        )

    if len(family_summaries) == 1:
        only = family_summaries[0]
        healthy_count = only.healthy_count
        cooling_count = only.cooling_count
        reset_eta = only.earliest_reset_eta
        exposed_families: tuple[OAuthPoolFamilyHealth, ...] = ()
    else:
        cooling_count = len(any_cooling_profiles)
        healthy_count = min(fp.healthy_count for fp in family_summaries)
        reset_eta = None
        priority_resets = starved_family_resets if starved_family_resets else all_future_resets
        if priority_resets:
            earliest_ts = min(priority_resets)
            if earliest_ts > base_now:
                reset_eta = format_compact_eta_seconds(earliest_ts - base_now)
        exposed_families = tuple(family_summaries)

    return SessionOAuthPoolHealth(
        harness=normalized,
        enabled_count=enabled_total,
        total_saved_count=len(all_saved),
        healthy_count=healthy_count,
        cooling_count=cooling_count,
        earliest_reset_eta=reset_eta,
        enabled_labels=tuple(p.label or p.profile_id for p in pool.enabled_profiles),
        family_pools=exposed_families,
    )


def summarize_session_model_family_readiness(
    session_directory: Path | None = None,
    *,
    default_harness: str | None = None,
    entry_model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> tuple[tuple[str, str, int, int, str | None, bool], ...]:
    """Summarize `(harness, family, healthy_count, enabled_count, reset_eta, is_api_key)` across signed-in harnesses."""
    base_now = time.time() if now is None else now
    norm_default = normalize_budget_harness_key(default_harness) if default_harness else ""
    ordered_harnesses = tuple(
        dict.fromkeys(
            (
                *((norm_default,) if norm_default in _ALL_HEALTH_HARNESS_KEYS else ()),
                *_ALL_HEALTH_HARNESS_KEYS,
            )
        )
    )
    rows: list[tuple[str, str, int, int, str | None, bool]] = []
    for harness_key in ordered_harnesses:
        auth = describe_session_auth(harness_key, session_directory)
        if auth.mode == "api_key":
            healthy_keys = len(auth.healthy_keys)
            total_keys = len(auth.all_keys)
            if harness_key == "antigravity":
                rows.append(("agy", "Gemini", healthy_keys, total_keys, None, True))
                rows.append(("agy", "Claude 3P", 0, 0, None, True))
            elif harness_key == "codex":
                rows.append(("codex", "Codex", healthy_keys, total_keys, None, True))
            elif harness_key == "claude":
                rows.append(("claude", "Claude", healthy_keys, total_keys, None, True))
            elif harness_key == "pi":
                rows.append(("pi", "API", healthy_keys, total_keys, None, True))
            continue

        pool = describe_session_oauth_pool(
            harness_key,
            session_directory,
            home=home,
            now=base_now,
        )
        if not pool.enabled_profiles:
            continue
        short_harness = "agy" if harness_key == "antigravity" else harness_key
        if harness_key == "antigravity":
            from forersi.agent_runtimes.antigravity.customizations import (
                agy_healthy_family_model_slugs,
            )

            entry_agy_model = (
                entry_model if (norm_default == "antigravity" and entry_model) else None
            )
            entry_agy_family = (
                classify_harness_model_quota_family("antigravity", entry_agy_model, home=home)
                if entry_agy_model
                else "Gemini"
            )
            probed_gemini = agy_healthy_family_model_slugs("Gemini", is_api_key=False, home=home)
            probed_flash = agy_healthy_family_model_slugs(
                "Gemini Flash", is_api_key=False, home=home
            )
            probed_claude = agy_healthy_family_model_slugs(
                "Claude 3P", is_api_key=False, home=home
            )
            gemini_probe = (
                entry_agy_model
                if entry_agy_model and entry_agy_family == "Gemini"
                else (probed_gemini[0] if probed_gemini else "gemini-pro")
            )
            gemini_flash_probe = (
                entry_agy_model
                if entry_agy_model and entry_agy_family == "Gemini Flash"
                else (probed_flash[0] if probed_flash else "gemini-2.5-flash")
            )
            claude_probe = (
                entry_agy_model
                if entry_agy_model and entry_agy_family == "Claude"
                else (probed_claude[0] if probed_claude else "claude-3p")
            )
            probe_models: tuple[str | None, ...] = (
                gemini_probe,
                gemini_flash_probe,
                claude_probe,
            )
        elif harness_key == "codex":
            probe_models = (
                entry_model if (norm_default == "codex" and entry_model) else "gpt-5.4",
            )
        elif harness_key == "claude":
            probe_models = (
                entry_model if (norm_default == "claude" and entry_model) else "claude-sonnet-4-6",
            )
        else:
            probe_models = (entry_model if (norm_default == "pi" and entry_model) else None,)

        health = summarize_session_oauth_pool_health(
            harness_key,
            session_directory,
            active_models=probe_models,
            home=home,
            now=base_now,
        )
        if health.enabled_count <= 0:
            continue
        if health.family_pools:
            for fam in health.family_pools:
                fam_label = (
                    "Claude 3P"
                    if (harness_key == "antigravity" and fam.family == "Claude")
                    else fam.family
                )
                rows.append(
                    (
                        short_harness,
                        fam_label,
                        fam.healthy_count,
                        fam.enabled_count,
                        fam.earliest_reset_eta,
                        False,
                    )
                )
        else:
            primary_fam = classify_harness_model_quota_family(
                harness_key,
                probe_models[0],
                home=home,
            )
            fam_label = (
                "Claude 3P"
                if (harness_key == "antigravity" and primary_fam == "Claude")
                else primary_fam
            )
            rows.append(
                (
                    short_harness,
                    fam_label,
                    health.healthy_count,
                    health.enabled_count,
                    health.earliest_reset_eta,
                    False,
                )
            )
    return tuple(rows)


def healthy_family_canonical_slugs(
    short_harness: str,
    family: str,
    *,
    is_api_key: bool,
    session_directory: Path | None = None,
    default_harness: str | None = None,
    entry_model: str | None = None,
    home: Path | None = None,
) -> tuple[str, ...]:
    """Return canonical executable non-Opus model slugs for one healthy `(harness, family)` row."""
    clean_family = family.strip().lower()
    if "opus" in clean_family:
        return ()

    norm_default = normalize_budget_harness_key(default_harness) if default_harness else ""
    clean_entry = (entry_model or "").strip()
    if short_harness == "agy":
        from forersi.agent_runtimes.antigravity.customizations import agy_healthy_family_model_slugs

        return agy_healthy_family_model_slugs(family, is_api_key=is_api_key, home=home)

    if short_harness == "codex":
        if "spark" in clean_family:
            return ("gpt-5.3-codex-spark",)
        configured = resolve_effective_harness_model("codex", None, home=home)
        slugs: list[str] = []
        if norm_default == "codex" and clean_entry and "spark" not in clean_entry.lower():
            slugs.append(clean_entry)
        if (
            configured
            and configured != CODEX_DEFAULT_MAIN_KEY
            and "*" not in configured
            and classify_harness_model_quota_family("codex", configured, home=home).lower()
            == clean_family
        ):
            slugs.append(configured)
        if not slugs:
            slugs.append("gpt-5.4")
        return tuple(dict.fromkeys(slugs))

    if short_harness == "claude":
        if "haiku" in clean_family:
            return ("claude-haiku-4-5",)
        configured = resolve_effective_harness_model("claude", None, home=home)
        slugs = []
        if (
            norm_default == "claude"
            and clean_entry
            and "opus" not in clean_entry.lower()
            and "haiku" not in clean_entry.lower()
        ):
            slugs.append(clean_entry)
        if (
            configured
            and configured != CLAUDE_DEFAULT_SONNET_KEY
            and "*" not in configured
            and "opus" not in configured.lower()
            and "haiku" not in configured.lower()
        ):
            slugs.append(configured)
        if not slugs:
            slugs.append("claude-sonnet-4-6")
        return tuple(dict.fromkeys(slugs))

    if short_harness == "pi":
        from forersi.agent_runtimes.account_profiles.provisioning import resolve_profile_config_dir
        from forersi.agent_runtimes.authentication import pi_default_model_for_provider

        pi_dir = resolve_profile_config_dir("pi", home=home)
        configured = resolve_effective_harness_model("pi", None, home=home)
        slugs = []
        if norm_default == "pi" and clean_entry and "opus" not in clean_entry.lower():
            slugs.append(clean_entry)
        if (
            configured
            and configured != GOOGLE_AI_ULTRA_POOL_KEY
            and "*" not in configured
            and "opus" not in configured.lower()
            and classify_harness_model_quota_family("pi", configured, home=home).lower()
            == clean_family
        ):
            slugs.append(configured)
        if is_api_key or clean_family == "api":
            auth_snap = describe_session_auth("pi", session_directory)
            for entry in auth_snap.healthy_keys:
                if mapped := pi_default_model_for_provider(entry.provider, config_dir=pi_dir):
                    slugs.append(mapped)
        elif "google ultra" in clean_family:
            if mapped := pi_default_model_for_provider("google-ai-ultra", config_dir=pi_dir):
                slugs.append(mapped)
        elif "google flash" in clean_family:
            slugs.append("google/gemini-2.5-flash")
        elif "google pro" in clean_family:
            slugs.append("google/gemini-2.5-pro")
        elif "spark" in clean_family:
            slugs.append("openai-codex/gpt-5.3-codex-spark")
        elif "codex" in clean_family:
            slugs.append("openai-codex/gpt-5.4")
        elif "haiku" in clean_family:
            slugs.append("anthropic/claude-haiku-4-5")
        elif "anthropic" in clean_family or "claude" in clean_family:
            slugs.append("anthropic/claude-sonnet-4-6")
        elif "openai" in clean_family:
            slugs.append("openai/gpt-5.4")
        elif "deepseek" in clean_family:
            slugs.append("deepseek/deepseek-reasoner")
        elif mapped := pi_default_model_for_provider(clean_family, config_dir=pi_dir):
            slugs.append(mapped)
        return tuple(dict.fromkeys(slugs))

    return ()


def format_session_model_family_readiness_line(
    session_directory: Path | None = None,
    *,
    default_harness: str | None = None,
    entry_model: str | None = None,
    home: Path | None = None,
    now: float | None = None,
) -> str | None:
    """Format a compact one-line model-family pool readiness summary with canonical executable slugs."""
    rows = summarize_session_model_family_readiness(
        session_directory,
        default_harness=default_harness,
        entry_model=entry_model,
        home=home,
        now=now,
    )
    if not rows:
        return None
    healthy_bits: list[str] = []
    unavailable_bits: list[str] = []
    for short_harness, family, healthy_n, enabled_n, reset_eta, is_api_key in rows:
        if healthy_n > 0:
            count_part = (
                f"{healthy_n} key{'s' if healthy_n != 1 else ''}"
                if is_api_key
                else f"{healthy_n}/{enabled_n} healthy"
            )
            slugs = healthy_family_canonical_slugs(
                short_harness,
                family,
                is_api_key=is_api_key,
                session_directory=session_directory,
                default_harness=default_harness,
                entry_model=entry_model,
                home=home,
            )
            if slugs:
                slug_text = ", ".join(f"`{slug}`" for slug in slugs)
                detail = f"{count_part}; slugs: {slug_text}"
            elif "opus" in family.lower():
                detail = f"{count_part}; opt-in only"
            else:
                detail = count_part
            healthy_bits.append(f"{short_harness} {family} ({detail})")
        else:
            if is_api_key and enabled_n == 0:
                unavailable_bits.append(f"{short_harness} {family} (unavailable on API key)")
            else:
                eta_part = f", resets in {reset_eta}" if reset_eta else ""
                unavailable_bits.append(
                    f"{short_harness} {family} (0/{enabled_n} healthy{eta_part})"
                )
    parts: list[str] = []
    if healthy_bits:
        parts.append("healthy: " + ", ".join(healthy_bits))
    if unavailable_bits:
        parts.append("exhausted/unavailable: " + ", ".join(unavailable_bits))
    if not parts:
        return None
    return (
        "- Signed-in model-family pool health: "
        + "; ".join(parts)
        + " (use exact canonical slugs from healthy families above in `AgentAllocation.model`; "
        "do not select Opus models unless explicitly requested by the user)."
    )


def discover_session_seat_bindings(
    harness_key: str,
    session_directory: Path | None,
    *,
    home: Path | None = None,
    now: float | None = None,
) -> tuple[SeatAccountBinding, ...]:
    """Discover logical team seats across parent, companion sidecars, and managed inner RSI runs."""
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ISOLATED_PROFILE_HARNESSES or session_directory is None:
        return ()
    owning_dir = resolve_owning_pool_session_dir(
        normalized,
        session_directory,
        filenames=(SESSION_OAUTH_PROFILES_FILENAME,),
        prefer_enclosing_root=True,
    )
    if describe_session_auth(normalized, owning_dir).mode == "api_key":
        return ()

    base_now = time.time() if now is None else now
    all_saved = list_account_profiles(normalized, home=home, now=base_now)
    saved_by_id = {p.profile_id: p for p in all_saved}
    scopes: list[tuple[Path, str]] = [(owning_dir, "")]
    for inner_dir in find_managed_inner_directories(owning_dir):
        if inner_dir != owning_dir and inner_dir.is_dir():
            scopes.append((inner_dir, inner_dir.name))

    bindings: list[SeatAccountBinding] = []
    for scope_dir, scope_label in scopes:
        if describe_session_auth(normalized, scope_dir).mode == "api_key":
            continue
        pool = describe_session_oauth_pool(normalized, scope_dir, home=home, now=base_now)
        bindings.extend(
            _discover_single_scope_seat_bindings(
                normalized,
                scope_dir=scope_dir,
                scope_label=scope_label,
                pool=pool,
                all_saved=all_saved,
                saved_by_id=saved_by_id,
                home=home,
                now=base_now,
            )
        )
    return tuple(bindings)


def collect_session_active_harness_models(
    harness_key: str,
    session_directory: Path | None,
    *,
    members: Sequence[Mapping[str, object]] = (),
) -> tuple[str | None, ...]:
    """Collect active non-retired models running on `harness_key` across the session and sidecars."""
    normalized = normalize_budget_harness_key(harness_key)
    collected: list[str | None] = []
    seen: set[str | None] = set()

    def _record_model(raw_model: object, fallback_model: str | None = None) -> None:
        m_str = (
            str(raw_model).strip()
            if isinstance(raw_model, str) and raw_model.strip()
            else fallback_model
        )
        key = m_str.lower() if m_str is not None else None
        if key not in seen:
            seen.add(key)
            collected.append(m_str)

    default_root_harness = normalized
    default_root_model: str | None = None
    resolved_caller_dir: Path | None = None
    if session_directory is not None:
        with suppress(OSError):
            resolved_caller_dir = session_directory.resolve()
        wf_rec = (
            read_json_object(
                session_directory
                / WorkflowConfig.RUNTIME_DIR_NAME
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            or {}
        )
        raw_def_h = str(wf_rec.get("harness") or "").strip()
        if raw_def_h:
            default_root_harness = normalize_budget_harness_key(raw_def_h)
        raw_def_m = str(wf_rec.get("model") or "").strip()
        if raw_def_m:
            default_root_model = raw_def_m

    for entry in members:
        st_val = str(entry.get("state") or "ready").strip().lower()
        if st_val in ("retired", "failed"):
            continue
        raw_h = str(entry.get("harness") or "").strip()
        member_h = normalize_budget_harness_key(raw_h) if raw_h else default_root_harness
        if member_h == normalized:
            _record_model(entry.get("model"), default_root_model)

    if session_directory is not None and session_directory.is_dir():
        owning_dir = resolve_owning_pool_session_dir(
            normalized,
            session_directory,
            filenames=(SESSION_OAUTH_PROFILES_FILENAME,),
            prefer_enclosing_root=True,
        )
        coupled_dirs = resolve_coupled_oauth_session_dirs(owning_dir)
        if owning_dir not in coupled_dirs and owning_dir.is_dir():
            coupled_dirs = (owning_dir, *coupled_dirs)
        for scope_dir in coupled_dirs:
            for target_dir in _iter_active_companion_state_dirs(scope_dir, normalized):
                is_sidecar = target_dir != scope_dir
                wf_record = (
                    read_json_object(
                        target_dir
                        / WorkflowConfig.RUNTIME_DIR_NAME
                        / WorkflowConfig.SESSION_RECORD_NAME
                    )
                    or {}
                )
                scope_default_h = normalize_budget_harness_key(
                    str(wf_record.get("harness") or normalized)
                )
                raw_scope_m = str(wf_record.get("model") or "").strip()
                scope_default_m = raw_scope_m or None
                has_live_coordinator = False
                use_caller_members = bool(
                    members
                    and resolved_caller_dir is not None
                    and target_dir.resolve() == resolved_caller_dir
                )
                raw_state_members: Sequence[object] | None
                if use_caller_members:
                    raw_state_members = members
                else:
                    loaded_states = read_cached_private_json(
                        target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
                    )
                    disk_members = (
                        loaded_states.get("members") if isinstance(loaded_states, Mapping) else None
                    )
                    raw_state_members = disk_members if isinstance(disk_members, list) else None
                if raw_state_members is not None:
                    for m_entry in raw_state_members:
                        if not isinstance(m_entry, Mapping):
                            continue
                        ag_raw = str(m_entry.get("agent") or "").strip()
                        role_raw = str(m_entry.get("role") or "").strip()
                        if is_sidecar and (ag_raw == "coordinator" or role_raw == "Coordinator"):
                            continue
                        st_val = str(m_entry.get("state") or "ready").strip().lower()
                        if st_val in ("retired", "failed"):
                            continue
                        if ag_raw == "coordinator" or role_raw == "Coordinator":
                            has_live_coordinator = True
                        raw_mh = str(m_entry.get("harness") or "").strip()
                        member_h = (
                            normalize_budget_harness_key(raw_mh) if raw_mh else scope_default_h
                        )
                        if member_h == normalized:
                            _record_model(m_entry.get("model"), scope_default_m)

                rev_dict = read_latest_task_revision(target_dir) or {}
                sub_dict = (
                    rev_dict.get("task_submission")
                    if isinstance(rev_dict, Mapping)
                    and isinstance(rev_dict.get("task_submission"), Mapping)
                    else rev_dict
                )
                team_dict = sub_dict.get("agent_team") if isinstance(sub_dict, Mapping) else None
                roles_dict = team_dict.get("roles") if isinstance(team_dict, Mapping) else None
                if isinstance(roles_dict, Mapping):
                    for role_key, raw_allocs in roles_dict.items():
                        if not isinstance(role_key, str) or not isinstance(raw_allocs, list):
                            continue
                        if is_sidecar and role_key.strip().lower() == "coordinator":
                            continue
                        for alloc in raw_allocs:
                            if not isinstance(alloc, Mapping) or alloc.get("quota", 1) == 0:
                                continue
                            raw_ah = str(alloc.get("harness") or "").strip()
                            alloc_h = (
                                normalize_budget_harness_key(raw_ah) if raw_ah else scope_default_h
                            )
                            if alloc_h == normalized:
                                _record_model(alloc.get("model"), scope_default_m)

                if not is_sidecar and not has_live_coordinator and scope_default_h == normalized:
                    if wf_record.get("entry_model"):
                        _record_model(wf_record.get("entry_model"))
                    elif scope_default_m:
                        _record_model(scope_default_m)
                    elif not collected:
                        _record_model(None)

    return tuple(collected)


# -------------------------------------------------------------------------
# Internal scope seat scanning & companion state discovery
# -------------------------------------------------------------------------


def _iter_active_companion_state_dirs(scope_dir: Path, normalized_harness: str) -> list[Path]:
    parent_record = (
        read_json_object(
            scope_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )
    parent_state = str(parent_record.get("state") or "").strip().lower()
    dirs: list[Path] = [scope_dir]
    sub_root = scope_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME
    if not sub_root.is_dir():
        return dirs
    with suppress(OSError):
        for child_dir in sorted(sub_root.iterdir()):
            if not child_dir.is_dir():
                continue
            resolved_child = child_dir.resolve()
            if (
                resolve_owning_pool_session_dir(
                    normalized_harness,
                    resolved_child,
                    filenames=(SESSION_OAUTH_PROFILES_FILENAME,),
                    prefer_enclosing_root=True,
                )
                != scope_dir
            ):
                continue
            child_record = (
                read_json_object(
                    resolved_child
                    / WorkflowConfig.RUNTIME_DIR_NAME
                    / WorkflowConfig.SESSION_RECORD_NAME
                )
                or {}
            )
            child_state = str(child_record.get("state") or "").strip().lower()
            if child_state in ("completed", "failed"):
                continue
            if parent_state == "running" and child_state not in ("running", ""):
                child_stop = str(child_record.get("stop_reason") or "").strip().lower()
                if "quota" not in child_stop and "parent session" not in child_stop:
                    continue
            dirs.append(resolved_child)
    return dirs


def _extract_leased_unit_host(raw_unit: object) -> str | None:
    if not (text := str(raw_unit or "").strip()):
        return None
    if text.startswith("ssh://"):
        return normalize_node_host_token(text)
    if "@" in text:
        return normalize_node_host_token(text.split(":", 1)[0])
    if ":" in text:
        head, _ = text.split(":", 1)
        if head and not head.lower().startswith(
            ("gpu", "cuda", "cpu", "npu", "tpu", "slot", "unit")
        ):
            return normalize_node_host_token(head)
    return None


def _resolve_scope_member_node_map(scope_dir: Path) -> dict[str, str]:
    loaded_states = read_cached_private_json(
        scope_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    )
    if not isinstance(loaded_states, Mapping) or not isinstance(
        leases := loaded_states.get("hardware_leases"), list
    ):
        return {}
    node_by_seat: dict[str, str] = {}
    for row in leases:
        if isinstance(row, Mapping):
            holder = str(row.get("holder") or row.get("member") or "").strip().lower()
            host = _extract_leased_unit_host(
                row.get("host") or row.get("node") or row.get("unit_id")
            )
            if holder and host:
                node_by_seat[holder] = host
    return node_by_seat


def _has_persisted_member_conversation(
    normalized_harness: str,
    member_dir: Path,
    workgroup: str,
    agent_name: str,
    *,
    native_session_id: str | None,
) -> bool:
    if native_session_id and native_session_id.strip():
        return True
    h_dir = session_harness_dir(normalized_harness, member_dir)
    if not h_dir.is_dir():
        return False
    stem = f"member-{workgroup.encode().hex()}-{agent_name.encode().hex()}"
    if normalized_harness in ("antigravity", "codex"):
        return (h_dir / f"{stem}.id").is_file()
    if normalized_harness == "claude":
        return (h_dir / f"{stem}.session").is_file()
    return (h_dir / stem / "session.jsonl").is_file()


def _collect_scope_raw_seat_records(
    normalized: str,
    *,
    scope_dir: Path,
    pool: SessionOAuthPoolSnapshot | None = None,
    live_members_override: tuple[Path, Sequence[Mapping[str, object]]] | None = None,
    now: float | None = None,
) -> tuple[dict[str, dict[str, object]], list[str], bool, str, str]:
    """Single-owner scan of `workflow.json`, `agent_states.json`, `revision_<N>.json`, and `pool`."""
    wf_record = (
        read_json_object(
            scope_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )
    default_harness = normalize_budget_harness_key(str(wf_record.get("harness") or normalized))
    default_model = (
        str(wf_record.get("model") or wf_record.get("entry_model") or "").strip() or None
    )
    session_state = str(wf_record.get("state") or "").strip().lower()
    default_node = resolve_default_session_node_label(scope_dir)
    leased_node_by_seat = _resolve_scope_member_node_map(scope_dir)

    seat_records: dict[str, dict[str, object]] = {}
    foreign_harness_seats: set[str] = set()
    active_models: list[str] = []
    saw_untyped_slot = False

    def note_model(m_str: str | None) -> None:
        nonlocal saw_untyped_slot
        if m_str:
            if m_str not in active_models:
                active_models.append(m_str)
        else:
            saw_untyped_slot = True

    state_dirs = _iter_active_companion_state_dirs(scope_dir, normalized)
    for target_dir in state_dirs:
        is_sidecar = target_dir != scope_dir
        if live_members_override is not None and target_dir.resolve() == live_members_override[0]:
            raw_members: Sequence[object] | None = live_members_override[1]
        else:
            loaded_states = read_cached_private_json(
                target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
            )
            disk_members = (
                loaded_states.get("members") if isinstance(loaded_states, Mapping) else None
            )
            raw_members = disk_members if isinstance(disk_members, list) else None
        if isinstance(raw_members, Sequence):
            for entry in raw_members:
                if not isinstance(entry, Mapping):
                    continue
                wg_raw = str(entry.get("workgroup") or "").strip()
                ag_raw = str(entry.get("agent") or "").strip()
                role_raw = str(entry.get("role") or "").strip()
                st_val = str(entry.get("state") or "ready").strip().lower()
                raw_h = str(entry.get("harness") or "").strip()
                member_h = normalize_budget_harness_key(raw_h) if raw_h else default_harness
                m_val = str(entry["model"]).strip() if entry.get("model") else default_model
                if member_h == normalized and st_val not in ("retired", "failed"):
                    note_model(m_val)
                if (
                    not wg_raw
                    or not ag_raw
                    or (is_sidecar and (ag_raw == "coordinator" or role_raw == "Coordinator"))
                ):
                    continue
                clean_group, _, base_agent, base_full_seat = normalize_member_base_seat(
                    wg_raw, ag_raw
                )
                if member_h != normalized:
                    if st_val != "retired":
                        foreign_harness_seats.add(base_full_seat)
                    continue
                rank = (
                    0 if st_val not in ("retired", "failed") else 1,
                    -parse_member_seat_and_generation(ag_raw)[2],
                )
                prior = seat_records.get(base_full_seat)
                if prior is not None and cast(tuple[int, int], prior["rank"]) <= rank:
                    continue
                raw_items = entry.get("item_ids")
                item_ids = (
                    tuple(str(x).strip() for x in raw_items if x is not None and str(x).strip())
                    if isinstance(raw_items, list)
                    else ()
                )
                native_sid = (
                    str(entry["native_session_id"]).strip()
                    if isinstance(entry.get("native_session_id"), str)
                    else None
                )
                live_acct_pid = (
                    str(entry["account_profile"]).strip()
                    if isinstance(entry.get("account_profile"), str)
                    and not str(entry["account_profile"]).startswith("api_key:")
                    else None
                )
                seat_node = (
                    _extract_leased_unit_host(entry.get("node") or entry.get("host"))
                    or leased_node_by_seat.get(base_full_seat)
                    or leased_node_by_seat.get(f"{wg_raw}/{ag_raw}".lower())
                    or resolve_default_session_node_label(target_dir, explicit_host=default_node)
                )
                seat_records[base_full_seat] = {
                    "rank": rank,
                    "workgroup": clean_group,
                    "base_agent": base_agent,
                    "active_agent": ag_raw,
                    "role_name": role_raw or base_agent.split("-", 1)[0].capitalize(),
                    "model": m_val,
                    "state": "sleeping" if st_val == "retired" else st_val,
                    "item_ids": item_ids,
                    "has_conv": _has_persisted_member_conversation(
                        normalized, target_dir, wg_raw, ag_raw, native_session_id=native_sid
                    ),
                    "live_profile_id": live_acct_pid or None,
                    "node_label": seat_node,
                }

        rev_dict = read_latest_task_revision(target_dir) or {}
        sub_dict = (
            rev_dict.get("task_submission")
            if isinstance(rev_dict, Mapping)
            and isinstance(rev_dict.get("task_submission"), Mapping)
            else rev_dict
        )
        team_dict = sub_dict.get("agent_team") if isinstance(sub_dict, Mapping) else None
        roles_dict = team_dict.get("roles") if isinstance(team_dict, Mapping) else None
        constraints_dict = sub_dict.get("constraints") if isinstance(sub_dict, Mapping) else None
        if not isinstance(roles_dict, Mapping):
            continue
        donor_model: str | None = None
        for role_key, raw_allocs in roles_dict.items():
            if not isinstance(role_key, str) or not isinstance(raw_allocs, list):
                continue
            role_lower = role_key.strip().lower()
            if is_sidecar and role_lower == "coordinator":
                continue
            wg_name, stem = _CANONICAL_ROLE_WORKGROUP.get(
                role_lower, (f"{role_lower}s", role_lower)
            )
            total_slots_for_role = 0
            matching_models: list[str | None] = []
            for alloc in raw_allocs:
                if not isinstance(alloc, Mapping) or (q_raw := alloc.get("quota", 1)) == 0:
                    continue
                q_count = (
                    1 if q_raw == "unlimited" else (int(q_raw) if isinstance(q_raw, int) else 1)
                )
                if q_count <= 0:
                    continue
                alloc_h = normalize_budget_harness_key(str(alloc.get("harness") or default_harness))
                alloc_m = str(alloc["model"]).strip() if alloc.get("model") else None
                total_slots_for_role += q_count
                if alloc_h == normalized:
                    note_model(alloc_m or default_model)
                    if donor_model is None and alloc_m:
                        donor_model = alloc_m
                    matching_models.extend([alloc_m] * min(q_count, 16))
            if not matching_models:
                continue
            slot_indices = (
                range(1, len(matching_models) + 1)
                if len(matching_models) == total_slots_for_role
                else range(1, min(total_slots_for_role, 16) + 1)
            )
            assigned_matching = 0
            for idx in slot_indices:
                base_ag = stem if stem in ("coordinator", "lead") else f"{stem}-{idx}"
                _, _, canonical_base, base_full = normalize_member_base_seat(wg_name, base_ag)
                if base_full in foreign_harness_seats:
                    continue
                if base_full in seat_records:
                    assigned_matching += 1
                    continue
                if assigned_matching >= len(matching_models):
                    break
                m_val = matching_models[assigned_matching]
                assigned_matching += 1
                seat_records[base_full] = {
                    "rank": (2, idx),
                    "workgroup": wg_name,
                    "base_agent": canonical_base,
                    "active_agent": canonical_base,
                    "role_name": role_key.strip(),
                    "model": m_val or default_model,
                    "state": "paused" if session_state == "stopped" else "unspawned",
                    "item_ids": (),
                    "has_conv": False,
                    "live_profile_id": None,
                    "node_label": leased_node_by_seat.get(base_full, default_node),
                }

        explicit_kb_allocs = next(
            (
                raw_allocs
                for role_key, raw_allocs in roles_dict.items()
                if isinstance(role_key, str)
                and role_key.strip().lower() == "knowledge"
                and isinstance(raw_allocs, list)
            ),
            None,
        )
        kb_role_disabled = explicit_kb_allocs is not None and not any(
            isinstance(alloc, Mapping)
            and (
                (q_val := alloc.get("quota", 1)) == "unlimited"
                or (isinstance(q_val, int) and not isinstance(q_val, bool) and q_val > 0)
            )
            for alloc in explicit_kb_allocs
        )
        if (
            not is_sidecar
            and not kb_role_disabled
            and isinstance(constraints_dict, Mapping)
            and resolve_exploration_cadence_policy(
                target_dir,
                revision_payload=rev_dict,
            ).knowledge_curation_interval
            > 0
            and "knowledge/knowledge-1" not in seat_records
            and "knowledge/knowledge-1" not in foreign_harness_seats
            and (donor_model is not None or default_harness == normalized)
        ):
            seat_records["knowledge/knowledge-1"] = {
                "rank": (2, 1),
                "workgroup": "knowledge",
                "base_agent": "knowledge-1",
                "active_agent": "knowledge-1",
                "role_name": "Knowledge",
                "model": donor_model or default_model,
                "state": "paused" if session_state == "stopped" else "unspawned",
                "item_ids": (),
                "has_conv": False,
                "live_profile_id": None,
                "node_label": leased_node_by_seat.get("knowledge/knowledge-1", default_node),
            }

    if (
        not active_models
        and not saw_untyped_slot
        and default_harness == normalized
        and default_model
    ):
        active_models.append(default_model)

    if pool is not None:
        now_ts = time.time() if now is None else now
        lease_keys = (
            (
                seat_key
                for seat_key, lease in pool.seat_leases.items()
                if session_state != "running" or not is_seat_lease_stale(lease, now=now_ts)
            )
            if pool.seat_leases
            else ()
        )
        for raw_seat_key in (*lease_keys, *pool.assignments.keys()):
            explicit_node, seat_part = (
                (
                    normalize_node_host_token(raw_seat_key.split(":", 1)[0]),
                    raw_seat_key.split(":", 1)[1],
                )
                if ":" in raw_seat_key
                else ("", raw_seat_key)
            )
            if seat_part in _WORKGROUP_DISPLAY_ORDER:
                continue
            wg_part, sep, ag_part = seat_part.partition("/")
            if not sep:
                stem_guess = parse_member_seat_and_generation(seat_part)[0].lower()
                wg_part = _CANONICAL_ROLE_WORKGROUP.get(stem_guess, (f"{stem_guess}s", stem_guess))[
                    0
                ]
                ag_part = seat_part
            clean_group, _, base_agent, base_full_seat = normalize_member_base_seat(
                wg_part, ag_part
            )
            if base_full_seat in seat_records or base_full_seat in foreign_harness_seats:
                continue
            seat_records[base_full_seat] = {
                "rank": (3, 0),
                "workgroup": clean_group,
                "base_agent": base_agent,
                "active_agent": base_agent,
                "role_name": base_agent.split("-", 1)[0].capitalize(),
                "model": default_model,
                "state": "paused" if session_state == "stopped" else "sleeping",
                "item_ids": (),
                "has_conv": False,
                "live_profile_id": None,
                "node_label": explicit_node
                or leased_node_by_seat.get(base_full_seat, default_node),
            }

    return seat_records, active_models, saw_untyped_slot, session_state, default_node


def _discover_single_scope_seat_bindings(
    normalized: str,
    *,
    scope_dir: Path,
    scope_label: str,
    pool: SessionOAuthPoolSnapshot,
    all_saved: Sequence[SavedAccountProfile],
    saved_by_id: Mapping[str, SavedAccountProfile],
    home: Path | None,
    now: float,
) -> list[SeatAccountBinding]:
    seat_records, _, _, session_state, default_node = _collect_scope_raw_seat_records(
        normalized,
        scope_dir=scope_dir,
        pool=pool,
        now=now,
    )
    ordered_keys = sorted(
        seat_records,
        key=lambda full_key: (
            _WORKGROUP_DISPLAY_ORDER.get(str(seat_records[full_key]["workgroup"]), 50),
            str(seat_records[full_key]["workgroup"]),
            parse_member_seat_and_generation(str(seat_records[full_key]["base_agent"]))[1],
            str(seat_records[full_key]["base_agent"]),
        ),
    )
    enabled_by_id = {p.profile_id: p for p in pool.enabled_profiles}
    quota_cache = {
        p.profile_id: peek_cached_account_quota(normalized, profile_id=p.profile_id, home=home)
        for p in all_saved
    }
    results: list[SeatAccountBinding] = []
    for full_key in ordered_keys:
        rec = seat_records[full_key]
        wg, base_ag, active_ag = (
            str(rec["workgroup"]),
            str(rec["base_agent"]),
            str(rec["active_agent"]),
        )
        role_nm = str(rec["role_name"])
        model_nm = cast("str | None", rec["model"])
        st_nm = str(rec["state"])
        items_tup = cast("tuple[str, ...]", rec["item_ids"])
        live_pid = cast("str | None", rec["live_profile_id"])
        seat_node = str(rec.get("node_label") or default_node)

        assigned_tok = match_seat_assignment(
            pool.assignments,
            clean_group=wg,
            clean_agent=active_ag.lower(),
            base_agent=base_ag,
            base_full_seat=full_key,
            node_label=seat_node,
        )
        assigned_prof = match_saved_profile(all_saved, assigned_tok) if assigned_tok else None
        assignment_mode: Literal["auto", "pinned"] = (
            "pinned" if assigned_prof is not None else "auto"
        )
        lease = pool.seat_leases.get(full_key)
        leased_prof = (
            resolve_leased_profile(pool.enabled_profiles, lease) if lease is not None else None
        )
        is_mid_conv = is_member_mid_conversation(
            member_state=st_nm,
            active_item_ids=items_tup,
            has_saved_conversation=bool(rec["has_conv"]),
            inactive_all=(session_state in ("stopped", "completed", "failed")),
        )
        is_exec = st_nm in ("running", "queued")

        active_prof: SavedAccountProfile | None = None
        if (
            is_mid_conv
            and live_pid
            and (live_cand := enabled_by_id.get(live_pid) or saved_by_id.get(live_pid)) is not None
            and (
                is_exec
                or (
                    live_pid in enabled_by_id
                    and is_profile_quota_healthy(
                        normalized, live_cand, model=model_nm, home=home, now=now
                    )
                )
            )
        ):
            active_prof = live_cand
        elif (
            is_mid_conv
            and leased_prof is not None
            and (
                is_exec
                or is_profile_quota_healthy(
                    normalized, leased_prof, model=model_nm, home=home, now=now
                )
            )
        ):
            active_prof = leased_prof
        else:
            resolved_pid = resolve_member_session_oauth_profile_id(
                normalized, scope_dir, wg, active_ag, default_model=model_nm, home=home, now=now
            )
            active_prof = enabled_by_id.get(resolved_pid) or saved_by_id.get(resolved_pid)

        results.append(
            SeatAccountBinding(
                session_directory=scope_dir,
                session_scope_label=scope_label,
                workgroup=wg,
                base_agent=base_ag,
                base_full_seat=full_key,
                active_agent=active_ag,
                role_name=role_nm,
                harness=normalized,
                model=model_nm,
                member_state=st_nm,
                active_item_ids=items_tup,
                is_mid_conversation=is_mid_conv,
                assignment_mode=assignment_mode,
                assigned_profile_id=assigned_prof.profile_id if assigned_prof is not None else None,
                assigned_profile_label=assigned_prof.label if assigned_prof is not None else None,
                active_profile_id=active_prof.profile_id if active_prof is not None else None,
                active_profile_label=active_prof.label if active_prof is not None else None,
                pending_boundary_switch=bool(
                    assignment_mode == "pinned"
                    and assigned_prof is not None
                    and active_prof is not None
                    and assigned_prof.profile_id != active_prof.profile_id
                ),
                node_label=seat_node,
                model_family=format_seat_model_family(normalized, model_nm),
                matched_quota_summary=summarize_matched_model_bucket_quota(
                    normalized,
                    active_prof,
                    quota_cache.get(active_prof.profile_id) if active_prof is not None else None,
                    model_nm,
                    now=now,
                ),
            )
        )
    return results
