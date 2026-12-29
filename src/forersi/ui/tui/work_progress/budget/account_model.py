# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-Textual account status probing, pool/seat projection, labels, and off-thread mutations."""

from __future__ import annotations

import asyncio
import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from rich.text import Text

from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    SavedAccountProfile,
    SeatAccountBinding,
    SessionAuthSnapshot,
    SessionOAuthPoolHealth,
    active_account_profile_stamp,
    apply_account_pool_action,
    clear_session_auth_override,
    configure_session_oauth_mode,
    delete_account_profile,
    format_seat_model_family,
    harness_model_matches_quota_key,
    has_explicit_env_credentials,
    import_desktop_agy_account,
    load_account_pool_snapshot,
    parse_member_seat_and_generation,
    profile_exhausted_models,
    summarize_matched_model_bucket_quota,
)
from forersi.agent_runtimes.quota_monitor import (
    SUBSCRIPTION_EXPIRY_DRAIN_HORIZON_SECONDS,
    SUBSCRIPTION_EXPIRY_STALE_GRACE_SECONDS,
    AccountQuota,
    has_depleted_model_bucket,
)
from forersi.agent_runtimes.usage.summary import TokenUsage, format_token_count, format_usd
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_SKY,
    PauseDiagnostic,
    display_harness_badge,
    format_compact_account_handle,
)
from forersi.ui.tui.work_progress.session.team_snapshot import QuotaNoticeSnapshot
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    infer_paused_session_harnesses,
    inspect_paused_session_quota_state,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import read_parent_outer_session_dir
from forersi.workflow_runtimes.runtime.subworkflows import resolve_root_owning_session_dir

__all__ = [
    "AccountAction",
    "AccountActionOutcome",
    "ActivateProfileAction",
    "AssignSeatAccountAction",
    "ClearSeatAssignmentsAction",
    "DeleteProfileAction",
    "DesktopAgyImportAction",
    "HarnessAccountStatus",
    "ToggleProfilePoolAction",
    "apikey_toggle_action_label",
    "bracket_button_label",
    "execute_account_action",
    "format_session_api_keys_placeholder",
    "group_seats_by_profile",
    "logout_action_label",
    "next_cycled_seat_profile_id",
    "oauth_mode_action_label",
    "order_pool_display_profiles",
    "owning_budget_session_dir",
    "primary_login_action_label",
    "probe_harness_account_status",
    "render_harness_account_summary",
    "render_profile_identity",
    "render_seat_identity",
    "render_seat_target",
    "resolve_paused_quota_harnesses",
    "switch_session_to_local_oauth",
]

_HARNESS_PROVIDER_TITLES: dict[str, str] = {
    "antigravity": "Google Antigravity (agy)",
    "codex": "OpenAI Codex",
    "claude": "Claude Code",
    "pi": "Pi Agent",
}

_SEAT_STATE_BADGES: dict[str, tuple[str, str, str, str, bool]] = {
    "running": ("●", "运行中", "running", f"bold {COLOR_BLUE}", True),
    "queued": ("●", "运行中", "running", f"bold {COLOR_BLUE}", True),
    "waiting": ("◷", "等待中", "waiting", COLOR_SKY, True),
    "quota_exhausted": ("!", "待配额", "quota out", f"bold {COLOR_AMBER}", False),
    "auth_required": ("!", "需登录", "sign in", f"bold {COLOR_AMBER}", False),
    "paused": ("‖", "已暂停", "paused", "dim", True),
    "unspawned": ("○", "待启动", "standby", "dim", False),
}


@dataclass(frozen=True, slots=True)
class HarnessAccountStatus:
    """Fast local or remote CLI installation and sign-in snapshot for one agent backend."""

    harness: str
    provider_title: str
    status_badge: str
    status_color: str
    cli_installed: bool
    signed_in: bool


@dataclass(frozen=True, slots=True)
class AccountActionOutcome:
    """Result returned by `execute_account_action`."""

    ok: bool
    notice_text: str = ""
    refresh_harness: str | None = None
    clear_quota: bool = False
    force_quota: bool = False


@dataclass(frozen=True, slots=True)
class DesktopAgyImportAction:
    """Import, enroll, or activate the account currently signed in to Desktop `Antigravity.app`."""

    activate: bool
    already_saved: bool
    add_to_pool: bool = True


@dataclass(frozen=True, slots=True)
class DeleteProfileAction:
    """Delete one isolated non-default account profile directory."""

    profile: SavedAccountProfile


@dataclass(frozen=True, slots=True)
class ToggleProfilePoolAction:
    """Enable or disable `profile` in the current session's concurrent OAuth pool."""

    profile: SavedAccountProfile
    enable: bool


@dataclass(frozen=True, slots=True)
class ActivateProfileAction:
    """Switch the harness primary account to `profile`."""

    profile: SavedAccountProfile


@dataclass(frozen=True, slots=True)
class AssignSeatAccountAction:
    """Pin `seat` to `target_profile_id` or return it to `Auto` (`target_profile_id=None`)."""

    seat: SeatAccountBinding
    target_profile_id: str | None
    per_node_scope: bool = False


@dataclass(frozen=True, slots=True)
class ClearSeatAssignmentsAction:
    """Restore every seat on `harness` back to automatic quota-window routing."""

    harness: str


type AccountAction = (
    DesktopAgyImportAction
    | DeleteProfileAction
    | ToggleProfilePoolAction
    | ActivateProfileAction
    | AssignSeatAccountAction
    | ClearSeatAssignmentsAction
)


def owning_budget_session_dir(session_directory: Path | None) -> Path | None:
    """Normalize `<parent>/subworkflows/<name>` and managed inner runs to their authoritative outer session."""
    if session_directory is None:
        return None
    root_dir = resolve_root_owning_session_dir(session_directory)
    coupled_outer = read_parent_outer_session_dir(root_dir)
    return coupled_outer if coupled_outer is not None else root_dir


def order_pool_display_profiles(
    profiles: Sequence[SavedAccountProfile],
) -> tuple[SavedAccountProfile, ...]:
    """Order multi-account profiles as equal peers (CLI primary first), or empty when `< 2`."""
    if len(profiles) < 2:
        return ()
    active = [profile for profile in profiles if profile.is_active]
    inactive = [profile for profile in profiles if not profile.is_active]
    return (*active, *inactive)


def group_seats_by_profile(
    bindings: Sequence[SeatAccountBinding],
) -> dict[str, tuple[str, ...]]:
    """Group live logical seat labels under each seat's active `profile_id`."""
    base_counts = Counter(b.base_agent for b in bindings)
    distinct_nodes = {b.node_label for b in bindings if b.node_label}
    by_pid: dict[str, list[str]] = {}
    for seat in bindings:
        if not seat.active_profile_id:
            continue
        disp = (
            f"{seat.session_scope_label}/{seat.base_agent}"
            if (seat.session_scope_label and base_counts[seat.base_agent] > 1)
            else seat.base_agent
        )
        if len(distinct_nodes) > 1 and seat.node_label:
            disp = f"{seat.node_label}:{disp}"
        bucket = by_pid.setdefault(seat.active_profile_id, [])
        if disp not in bucket:
            bucket.append(disp)
    return {pid: tuple(names) for pid, names in by_pid.items()}


def next_cycled_seat_profile_id(
    seat: SeatAccountBinding,
    profiles: Sequence[SavedAccountProfile],
) -> str | None:
    """Compute the next `profile_id` (or `None` for Auto) when cycling `seat`'s account."""
    if not profiles:
        return None
    ordered_ids = [profile.profile_id for profile in profiles]
    if seat.assignment_mode == "auto" or seat.assigned_profile_id is None:
        if seat.active_profile_id in ordered_ids and len(ordered_ids) >= 2:
            cur_idx = ordered_ids.index(seat.active_profile_id)
            return ordered_ids[(cur_idx + 1) % len(ordered_ids)]
        return ordered_ids[0]
    if seat.assigned_profile_id not in ordered_ids:
        return ordered_ids[0]
    idx = ordered_ids.index(seat.assigned_profile_id)
    if idx + 1 < len(ordered_ids):
        return ordered_ids[idx + 1]
    return None


def resolve_paused_quota_harnesses(
    *,
    pause_diag: PauseDiagnostic | None,
    session_directory: Path | None = None,
    paused_at: float | None = None,
    latest_revision: TaskRevision | None = None,
    default_harness: str = "agy",
    stop_reason: str | None = None,
) -> set[str]:
    """Resolve which normalized harness key(s) still have an active (`quota != 0`) quota block."""
    if pause_diag is None or pause_diag.kind != "quota" or pause_diag.quota_reset_due:
        return set()
    combined = " ".join(
        part for part in (stop_reason or "", pause_diag.title, pause_diag.detail) if part
    )
    revision_payload = (
        {"task_submission": latest_revision.task_submission.model_dump(mode="json")}
        if latest_revision is not None
        else None
    )
    if "per-harness budget reached" in combined.lower():
        return set(
            infer_paused_session_harnesses(
                session_directory,
                stop_reason=combined,
                model_hint=pause_diag.exhausted_model or "",
                default_harness=default_harness,
                revision_payload=revision_payload,
                skip_if_zeroed=True,
            )
        )
    blocked, _, _ = inspect_paused_session_quota_state(
        session_directory,
        stop_reason=combined,
        paused_at=paused_at,
        default_harness=default_harness,
        revision_payload=revision_payload,
        skip_if_zeroed=True,
    )
    return set(blocked)


def probe_harness_account_status(
    harness_key: str,
    *,
    is_zh: bool,
    quota_notice: QuotaNoticeSnapshot | None = None,
    pause_diag: PauseDiagnostic | None = None,
    paused_on_quota: bool | None = None,
    session_directory: Path | None = None,
    paused_at: float | None = None,
    remote_ssh: bool = False,
    owns_local_storage: bool = True,
    recorded_pool_count: int = 0,
) -> HarnessAccountStatus:
    """Inspect CLI and multi-account status via unified `load_account_pool_snapshot` in `<3ms`."""
    session_directory = owning_budget_session_dir(session_directory)
    normalized = normalize_budget_harness_key(harness_key)
    provider_title = _HARNESS_PROVIDER_TITLES.get(normalized, normalized)
    snap = load_account_pool_snapshot(
        session_directory,
        remote_ssh=remote_ssh,
        owns_local_storage=owns_local_storage,
        target_harness=normalized,
    )
    view = snap.harnesses[normalized]

    def _status(
        badge: str,
        color: str,
        *,
        installed: bool = False,
        signed_in: bool = False,
    ) -> HarnessAccountStatus:
        return HarnessAccountStatus(normalized, provider_title, badge, color, installed, signed_in)

    if view.source_mode == "offline_snapshot":
        badge = (
            (
                f"会话快照（{recorded_pool_count} 号并发）"
                if is_zh
                else f"Session snapshot ({recorded_pool_count} pooled)"
            )
            if recorded_pool_count >= 2
            else ("离线会话快照" if is_zh else "Offline session snapshot")
        )
        return _status(badge, "#64748b")

    effective_paused = (
        paused_on_quota
        if paused_on_quota is not None
        else (
            normalized
            in resolve_paused_quota_harnesses(
                pause_diag=pause_diag,
                session_directory=session_directory,
                paused_at=paused_at,
            )
            if view.source_mode == "local"
            else False
        )
    )
    is_remote_view = view.source_mode == "remote_ssh"
    if is_remote_view and not view.has_synced_data:
        pool_suffix = (
            (f"（{recorded_pool_count} 号并发）" if is_zh else f" ({recorded_pool_count} pooled)")
            if recorded_pool_count >= 2
            else ""
        )
        if (
            quota_notice is not None
            and not quota_notice.whole_harness
            and quota_notice.active_fallbacks
            and not effective_paused
        ):
            badge = f"远端接力运行中{pool_suffix}" if is_zh else f"Remote failover active{pool_suffix}"
            return _status(badge, COLOR_GREEN)
        if quota_notice is not None or effective_paused:
            badge = f"远端额度用尽{pool_suffix}" if is_zh else f"Remote quota out{pool_suffix}"
            return _status(badge, COLOR_AMBER)
        badge = f"远端主机管理{pool_suffix}" if is_zh else f"Managed on remote host{pool_suffix}"
        return _status(badge, "#64748b")

    has_session_keys = view.auth_mode == "api_key" and view.total_key_count > 0
    if has_session_keys and view.healthy_key_count <= 0:
        lbl, clr, ok = _format_api_key_badge(
            0, view.total_key_count, is_zh=is_zh, remote=is_remote_view
        )
        return _status(lbl, clr, installed=view.cli_installed, signed_in=ok)

    explicit_oauth = view.auth_mode == "oauth"
    effective_signed_in = (view.healthy_key_count > 0 and has_session_keys) or (
        view.has_oauth if (explicit_oauth and not is_remote_view) else view.signed_in
    )
    if not view.cli_installed and not effective_signed_in:
        lbl = (
            ("○ 远端未安装" if is_remote_view else "○ 未安装")
            if is_zh
            else ("○ Not installed on remote" if is_remote_view else "○ Not installed")
        )
        return _status(lbl, "#64748b")
    if not effective_signed_in:
        lbl = (
            ("○ 远端未登录" if is_remote_view else "○ 未登录")
            if is_zh
            else ("○ Not signed in on remote" if is_remote_view else "○ Not signed in")
        )
        return _status(lbl, COLOR_AMBER, installed=view.cli_installed)

    effective_notice = _filter_stale_rotated_notice(
        normalized,
        quota_notice,
        profiles=view.profiles,
        active_profile_id=view.active_profile_id,
        has_session_keys=has_session_keys,
        is_remote_view=is_remote_view,
    )
    pool_health = view.pool_health
    has_starved_family = bool(pool_health is not None and pool_health.has_starved_family)

    if has_session_keys:
        base, _, _ = _format_api_key_badge(
            view.healthy_key_count, view.total_key_count, is_zh=is_zh, remote=is_remote_view
        )
        email_suffix = ""
    else:
        api_only = (
            not explicit_oauth and normalized != "pi" and view.has_api_key and not view.has_oauth
        )
        if is_remote_view:
            base = f"✓ 远端 {view.node_label}" if is_zh else f"✓ Remote {view.node_label}"
        else:
            base = (
                ("✓ API Key" if api_only else "✓ 已登录")
                if is_zh
                else ("✓ API key" if api_only else "✓ Signed in")
            )
        pool_count = (
            len(view.enabled_profile_ids) if normalized in ISOLATED_PROFILE_HARNESSES else 0
        )
        if is_remote_view and pool_count == 0:
            pool_count = recorded_pool_count
        display_identity = view.identity
        if pool_count == 1 and view.profiles:
            only_id = next(iter(view.enabled_profile_ids), "")
            matched_only = next((p for p in view.profiles if p.profile_id == only_id), None)
            if matched_only is not None and matched_only.label:
                display_identity = matched_only.label
        if pool_count > 1:
            pool_lbl = _format_pool_health_label(
                pool_count,
                pool_health,
                has_starved_family=has_starved_family,
                effective_paused=effective_paused,
                is_zh=is_zh,
            )
            email_suffix = f"（{pool_lbl}）" if is_zh else f" ({pool_lbl})"
        elif display_identity:
            masked = _mask_email_short(display_identity, max_len=28)
            email_suffix = f"（{masked}）" if is_zh else f" ({masked})"
        else:
            email_suffix = ""

    has_healthy_pool_relay = bool(
        not has_session_keys
        and pool_health is not None
        and pool_health.enabled_count >= 2
        and pool_health.healthy_count > 0
        and not has_starved_family
        and not effective_paused
    )
    if (
        effective_notice is None and not effective_paused and not has_starved_family
    ) or has_healthy_pool_relay:
        badge, color = f"{base}{email_suffix}", COLOR_GREEN
    elif (
        effective_notice
        and not effective_notice.whole_harness
        and effective_notice.active_fallbacks
        and not effective_paused
        and not has_starved_family
    ):
        tag = "部分限流，已接力" if is_zh else "partial quota, failover active"
        sep = "，" if is_zh else ", "
        detail = (
            f" ({_mask_email_short(view.identity)}{sep}{tag})"
            if (view.identity and not has_session_keys)
            else f" ({tag})"
        )
        badge, color = f"{base}{detail}", COLOR_GREEN
    elif (
        has_starved_family
        and effective_notice
        and not effective_notice.whole_harness
        and effective_notice.active_fallbacks
        and not effective_paused
    ):
        tag = "部分额度用尽，已切备选模型" if is_zh else "partial quota out, fallback active"
        badge, color = f"{base}{email_suffix} ({tag})", COLOR_AMBER
    else:
        tag = "额度用尽，需处理" if is_zh else "quota out, action needed"
        badge, color = f"{base}{email_suffix} ({tag})", COLOR_AMBER
    return _status(badge, color, installed=view.cli_installed, signed_in=True)


def bracket_button_label(raw_label: str) -> Text:
    """Wrap `raw_label` in `[...]` as a plain `rich.text.Text` so Textual does not strip Rich markup."""
    cleaned = raw_label.strip()
    return Text(cleaned if cleaned.startswith("[") and cleaned.endswith("]") else f"[{cleaned}]")


def primary_login_action_label(harness_key: str, *, signed_in: bool, is_zh: bool) -> Text:
    """Return `[+ Account]` when signed in on an isolated-profile harness, or `[Sign in]` when signed out."""
    if not signed_in:
        return bracket_button_label("登录" if is_zh else "Sign in")
    if harness_key in ISOLATED_PROFILE_HARNESSES:
        return bracket_button_label("+ 账号" if is_zh else "+ Account")
    return bracket_button_label("换号" if is_zh else "Switch")


def logout_action_label(*, is_zh: bool) -> Text:
    """Return `[退出]` or `[Sign out]`."""
    return bracket_button_label("退出" if is_zh else "Sign out")


def apikey_toggle_action_label(auth: SessionAuthSnapshot, *, expanded: bool) -> Text:
    """Return `[✓ API Key]` when active, `[! API Key]` when quarantined, or `[− API Key]`/`[API Key]`."""
    if auth.mode == "api_key" and auth.healthy_keys:
        return bracket_button_label("✓ API Key")
    if auth.mode == "api_key" and auth.all_keys:
        return bracket_button_label("! API Key")
    return bracket_button_label("− API Key" if expanded else "API Key")


def oauth_mode_action_label(auth: SessionAuthSnapshot, *, is_zh: bool) -> Text:
    """Return the bracketed label for switching a harness back to local OAuth / account mode."""
    active = auth.mode != "api_key"
    if is_zh:
        return bracket_button_label("✓ 本机账号" if active else "用本机账号")
    return bracket_button_label("✓ Account" if active else "Use Account")


def format_session_api_keys_placeholder(
    harness_key: str,
    auth: SessionAuthSnapshot,
    *,
    is_zh: bool,
) -> str:
    """Return a masked-input placeholder summarizing healthy and quarantined session API keys."""
    if auth.mode == "api_key" and auth.all_keys:
        healthy = len(auth.healthy_keys)
        total = len(auth.all_keys)
        quarantined = total - healthy
        if quarantined > 0:
            return (
                f"已启用 {healthy}/{total} 把 Key（{quarantined} 把限流已隔离；填新 Key 替换）"
                if is_zh
                else f"{healthy}/{total} keys active ({quarantined} capped quarantined; enter to replace)"
            )
        return (
            f"已启用 {healthy} 把 Key（填新 Key 替换，逗号/空格分隔）"
            if is_zh
            else f"{healthy} key(s) active (enter comma/space-separated keys to replace)"
        )
    if harness_key == "pi":
        return (
            "填入 1 或多把 Key（如 deepseek:sk-...，按槽位分流）"
            if is_zh
            else "1+ keys (e.g. deepseek:sk-..., pinned per slot)"
        )
    return (
        "填入 1 或多把 API Key（逗号/空格分隔，按槽位固定分流）"
        if is_zh
        else "1+ API keys (comma/space-separated, pinned per slot)"
    )


def render_harness_account_summary(
    account_status: HarnessAccountStatus,
    harness_usage: TokenUsage,
    *,
    narrow: bool = False,
) -> Text:
    """Render signed-in badge, identity, and cumulative spend/tokens for one backend."""
    status_text = Text(
        no_wrap=not narrow,
        overflow="fold" if narrow else "ellipsis",
    )
    status_text.append(
        account_status.status_badge,
        style=f"bold {account_status.status_color}",
    )
    if harness_usage.total_tokens > 0 or harness_usage.cost_usd > 0:
        status_text.append(
            f"  {format_usd(harness_usage.cost_usd)} ({format_token_count(harness_usage.total_tokens)})",
            style="dim",
        )
    return status_text


def render_profile_identity(
    profile: SavedAccountProfile,
    *,
    enabled_profile_ids: frozenset[str] | set[str],
    desktop_matched_profile_id: str | None,
    seats_by_profile: Mapping[str, tuple[str, ...]],
    is_zh: bool,
    now: float | None = None,
) -> Text:
    """Render an account's label, primary/Desktop/standby/expiry badges, and bound logical seats."""
    line = Text(no_wrap=False, overflow="fold")
    in_pool = profile.profile_id in enabled_profile_ids
    line.append(profile.label, style="bold" if in_pool else "dim")
    if profile.is_active:
        line.append(
            " [默认主号]" if is_zh else " [CLI primary]",
            style=f"bold {COLOR_GREEN}" if in_pool else "dim",
        )
    if (
        desktop_matched_profile_id is not None
        and profile.profile_id == desktop_matched_profile_id
    ):
        line.append(" [桌面当前]" if is_zh else " [Desktop]", style=f"bold {COLOR_SKY}")
    if not in_pool:
        line.append(" [未入池]" if is_zh else " [standby]", style="dim")
    if (exp_ts := profile.subscription_expires_at) is not None and math.isfinite(exp_ts):
        now_ts = time.time() if now is None else now
        if exp_ts + SUBSCRIPTION_EXPIRY_STALE_GRACE_SECONDS > now_ts:
            exp_md = ""
            with suppress(OSError, OverflowError, ValueError):
                exp_md = datetime.fromtimestamp(exp_ts).strftime("%m-%d")
            if exp_md:
                imminent = (exp_ts - now_ts) <= SUBSCRIPTION_EXPIRY_DRAIN_HORIZON_SECONDS
                exp_badge = f" [会员 {exp_md} 到期]" if is_zh else f" [sub ends {exp_md}]"
                line.append(exp_badge, style=f"bold {COLOR_AMBER}" if imminent else "dim")
    if bound := seats_by_profile.get(profile.profile_id, ()):
        shown = ", ".join(bound)
        line.append(
            f" ({'席位: ' if is_zh else 'seats: '}{shown})",
            style=COLOR_GREEN,
        )
    return line


def render_seat_identity(
    seat: SeatAccountBinding,
    *,
    fallback_node_label: str,
    qualify_scope: bool,
    is_zh: bool,
) -> Text:
    """Render execution `[node/host]`, logical seat name, generation suffix, and live `#ID` state."""
    line = Text(no_wrap=False, overflow="fold")
    node_tag = seat.node_label or fallback_node_label or "local"
    line.append(f"[{node_tag}] ", style=COLOR_SKY)
    title = (
        f"{seat.session_scope_label}/{seat.base_agent}"
        if (qualify_scope and seat.session_scope_label)
        else seat.base_agent
    )
    line.append(title, style="bold")
    gen = parse_member_seat_and_generation(seat.active_agent)[2]
    if gen > 1:
        line.append(f" (-{gen})", style="dim")

    nodes = " ".join(f"#{nid}" for nid in seat.active_item_ids[:2])
    if (spec := _SEAT_STATE_BADGES.get(seat.member_state)) is not None:
        glyph, zh_word, en_word, st_style, include_nodes = spec
        word = zh_word if is_zh else en_word
        tag = f"{glyph} {nodes} {word}" if (include_nodes and nodes) else f"{glyph} {word}"
    else:
        is_coord = seat.base_agent == "coordinator"
        tag = (
            ("○ 已就绪" if is_coord else "○ 休眠中")
            if is_zh
            else ("○ ready" if is_coord else "○ idle")
        )
        st_style = "dim"
    line.append(f"  {tag}", style=st_style)
    return line


def render_seat_target(
    seat: SeatAccountBinding,
    *,
    harness: str,
    profiles: Sequence[SavedAccountProfile],
    quotas_by_profile: Mapping[str, AccountQuota | None],
    peer_labels: Sequence[str],
    narrow: bool,
    is_zh: bool,
) -> Text:
    """Render active vs pinned `@account` handle, deferred switch notice, and matched bucket quota."""
    max_chip = 18 if narrow else 26
    active_chip = (
        format_compact_account_handle(
            seat.active_profile_label,
            max_cells=max_chip,
            peer_labels=peer_labels,
        )
        or "—"
    )
    pinned_chip = (
        format_compact_account_handle(
            seat.assigned_profile_label,
            max_cells=max_chip,
            peer_labels=peer_labels,
        )
        or "—"
    )
    profile_by_id = {profile.profile_id: profile for profile in profiles}

    line = Text(no_wrap=False, overflow="fold")
    if seat.assignment_mode == "auto":
        line.append("自动: " if is_zh else "Auto: ", style=COLOR_GREEN)
        line.append(active_chip, style="bold")
    elif not seat.pending_boundary_switch:
        line.append("指定: " if is_zh else "Pinned: ", style=f"bold {COLOR_BLUE}")
        line.append(pinned_chip, style="bold")
    else:
        assigned_quota = (
            quotas_by_profile.get(seat.assigned_profile_id)
            if seat.assigned_profile_id
            else None
        )
        assigned_prof = (
            profile_by_id.get(seat.assigned_profile_id) if seat.assigned_profile_id else None
        )
        pinned_cooling = has_depleted_model_bucket(
            harness,
            assigned_prof,
            target_models=(seat.model,),
            quota_override=assigned_quota,
        )
        if pinned_cooling:
            line.append("固定 " if is_zh else "Pinned ", style=COLOR_BLUE)
            line.append(pinned_chip, style=f"bold {COLOR_BLUE}")
            line.append(" → 接力 " if is_zh else " → Relay ", style=COLOR_GREEN)
            line.append(active_chip, style="bold")
            line.append("（重置后切回）" if is_zh else " (until reset)", style="dim")
        else:
            line.append("当前 " if is_zh else "Active ", style="dim")
            line.append(active_chip, style="bold")
            line.append(" → 固定 " if is_zh else " → Pinned ", style=COLOR_SKY)
            line.append(pinned_chip, style=f"bold {COLOR_SKY}")
            line.append("（下一轮生效）" if is_zh else " (next turn)", style="dim")

    family_lbl = seat.model_family or format_seat_model_family(harness, seat.model)
    active_prof = profile_by_id.get(seat.active_profile_id) if seat.active_profile_id else None
    active_quota = (
        quotas_by_profile.get(seat.active_profile_id) if seat.active_profile_id else None
    )
    live_bucket = (
        summarize_matched_model_bucket_quota(harness, active_prof, active_quota, seat.model)
        or seat.matched_quota_summary
    )
    if family_lbl or live_bucket:
        line.append(" · ", style="dim")
        if family_lbl:
            line.append(family_lbl, style=COLOR_SKY)
        if live_bucket:
            bucket_style = (
                f"bold {COLOR_AMBER}"
                if live_bucket.startswith("0%")
                else (
                    COLOR_GREEN
                    if "%" in live_bucket or "$" in live_bucket or "¥" in live_bucket
                    else "dim"
                )
            )
            line.append(f" {live_bucket}" if family_lbl else live_bucket, style=bucket_style)
    return line


def switch_session_to_local_oauth(harness_key: str, session_directory: Path) -> None:
    """Switch `harness_key` in `session_directory` from session API keys back to local OAuth/profile."""
    owning_dir = owning_budget_session_dir(session_directory) or session_directory
    switch_fn = (
        configure_session_oauth_mode
        if has_explicit_env_credentials(harness_key)
        else clear_session_auth_override
    )
    switch_fn(harness_key, owning_dir)


async def execute_account_action(
    action: AccountAction,
    *,
    session_directory: Path,
    is_zh: bool,
    owns_local_storage: bool,
    remote_ssh: bool,
) -> AccountActionOutcome | None:
    """Execute one typed account-pool, Desktop import, or seat routing mutation off-thread.

    Called by `HarnessAccountsPanel._handle_button_pressed` with `AccountActionButton.account_action`.
    Returns `AccountActionOutcome` describing toast text and targeted quota refresh flags,
    or `None` when the action is unavailable in the current storage mode or had no effect.
    """
    if isinstance(action, DesktopAgyImportAction):
        if not owns_local_storage:
            return None
        return await _execute_desktop_agy_import(
            action, session_directory=session_directory, is_zh=is_zh
        )
    if isinstance(action, DeleteProfileAction):
        if not owns_local_storage:
            return None
        if not await asyncio.to_thread(
            delete_account_profile, action.profile.harness, action.profile.profile_id
        ):
            return None
        notice = (
            f"已移除备选账号 {action.profile.label}"
            if is_zh
            else f"Removed saved account {action.profile.label}"
        )
        return AccountActionOutcome(ok=True, notice_text=notice, refresh_harness=action.profile.harness)
    if not (owns_local_storage or remote_ssh):
        return None

    match action:
        case AssignSeatAccountAction():
            return await _execute_seat_account_assignment(
                action.seat,
                target_profile_id=action.target_profile_id,
                is_zh=is_zh,
                remote_ssh=remote_ssh,
                session_directory=session_directory,
                per_node_scope=action.per_node_scope,
            )
        case ClearSeatAssignmentsAction():
            badge = display_harness_badge(action.harness)
            _, ok, _, _, err = await _run_pool_action(
                session_directory,
                {"action": "clear_seat_assignments", "harness": action.harness},
                remote_ssh=remote_ssh,
            )
            if not ok:
                return AccountActionOutcome(ok=False, notice_text=err)
            notice = (
                f"已将 {badge} 全部席位恢复为自动最优分流"
                if is_zh
                else f"Restored all {badge} seats to automatic quota routing"
            )
            return AccountActionOutcome(ok=True, notice_text=notice)
        case ToggleProfilePoolAction():
            return await _execute_saved_profile_pool_toggle(
                action.profile,
                session_directory=session_directory,
                enable=action.enable,
                is_zh=is_zh,
                remote_ssh=remote_ssh,
            )
        case ActivateProfileAction():
            badge = display_harness_badge(action.profile.harness)
            _, ok, _, _, err = await _run_pool_action(
                session_directory,
                {
                    "action": "activate_profile",
                    "harness": action.profile.harness,
                    "profile_id": action.profile.profile_id,
                },
                remote_ssh=remote_ssh,
            )
            if not ok:
                return AccountActionOutcome(ok=False, notice_text=err)
            notice = (
                f"已切换 {badge} 主号 ({action.profile.label})"
                if is_zh
                else f"Switched {badge} primary account to {action.profile.label}"
            )
            return AccountActionOutcome(
                ok=True,
                notice_text=notice,
                refresh_harness=action.profile.harness,
                clear_quota=True,
            )


async def _run_pool_action(
    session_directory: Path | None,
    payload: Mapping[str, object],
    *,
    remote_ssh: bool = False,
    zh_value_error: str | None = None,
) -> tuple[Path | None, bool, bool, int, str]:
    owning_dir = owning_budget_session_dir(session_directory) or session_directory
    if owning_dir is None:
        return (None, False, False, 0, "Missing session directory.")
    try:
        ok, deferred, count = await asyncio.to_thread(
            apply_account_pool_action, owning_dir, payload, remote_ssh=remote_ssh
        )
    except ValueError as err:
        return (owning_dir, False, False, 0, zh_value_error or str(err))
    except OSError as err:
        return (owning_dir, False, False, 0, str(err))
    return (owning_dir, ok, deferred, count, "")


async def _execute_desktop_agy_import(
    action: DesktopAgyImportAction,
    *,
    session_directory: Path,
    is_zh: bool,
) -> AccountActionOutcome:
    """Import or switch to Desktop `Antigravity.app`'s current account off-thread in `<50ms`."""
    imported = await asyncio.to_thread(import_desktop_agy_account, activate=action.activate)
    if imported is None:
        return AccountActionOutcome(
            ok=False,
            notice_text=(
                "未检测到有效的桌面 Antigravity 登录凭据。"
                if is_zh
                else "No valid Desktop Antigravity OAuth sign-in found."
            ),
        )
    pool_count = 0
    if action.activate:
        payload: dict[str, object] = {
            "action": "activate_profile",
            "harness": "antigravity",
            "profile_id": imported.profile_id,
        }
        _, _, _, pool_count, _ = await _run_pool_action(session_directory, payload)
    elif action.add_to_pool:
        payload = {
            "action": "set_profile_enabled",
            "harness": "antigravity",
            "profile_id": imported.profile_id,
            "enabled": True,
        }
        _, _, _, pool_count, _ = await _run_pool_action(session_directory, payload)
    lbl = imported.label
    if action.activate and action.already_saved:
        notice = (
            f"已切换 agy 默认主号至桌面账号 ({lbl})"
            if is_zh
            else f"Switched agy primary account to Desktop ({lbl})"
        )
    elif action.activate:
        notice = (
            f"已收录桌面账号 ({lbl}) 并设为 agy 主号"
            if is_zh
            else f"Imported & switched agy primary to Desktop ({lbl})"
        )
    elif action.already_saved:
        notice = (
            f"已将桌面账号 ({lbl}) 加入 agy 会话并发池（共 {pool_count} 号并发）"
            if is_zh
            else f"Added Desktop account ({lbl}) to agy session pool ({pool_count} active)"
        )
    else:
        notice = (
            f"已收录桌面账号 ({lbl}) 并加入 agy 会话并发池（共 {pool_count} 号并发）"
            if is_zh
            else f"Imported Desktop account ({lbl}) into agy session pool ({pool_count} active)"
        )
    return AccountActionOutcome(
        ok=True,
        notice_text=notice,
        refresh_harness="antigravity",
        clear_quota=action.activate,
        force_quota=True,
    )


async def _execute_seat_account_assignment(
    seat: SeatAccountBinding,
    *,
    target_profile_id: str | None,
    is_zh: bool,
    remote_ssh: bool = False,
    session_directory: Path | None = None,
    per_node_scope: bool = False,
) -> AccountActionOutcome:
    """Assign `seat` to `target_profile_id` (or `None` for Auto) via unified `apply_account_pool_action`."""
    owning_dir = owning_budget_session_dir(session_directory or seat.session_directory)
    if owning_dir is None:
        return AccountActionOutcome(ok=False, notice_text="Missing session directory.")
    badge = display_harness_badge(seat.harness)
    base_title = (
        f"{seat.session_scope_label}/{seat.base_agent}"
        if seat.session_scope_label
        else seat.base_agent
    )
    seat_title = (
        f"[{seat.node_label}] {base_title}" if per_node_scope and seat.node_label else base_title
    )
    _, ok, deferred, _, err = await _run_pool_action(
        owning_dir,
        {
            "action": "set_seat_assignment",
            "harness": seat.harness,
            "seat_session_name": (
                seat.session_directory.name if seat.session_directory != owning_dir else ""
            ),
            "workgroup": seat.workgroup,
            "active_agent": seat.active_agent,
            "profile_id": target_profile_id,
            "model": seat.model,
            "is_mid_conversation": seat.is_mid_conversation,
            "node_label": seat.node_label if per_node_scope else None,
        },
        remote_ssh=remote_ssh,
    )
    if not ok:
        return AccountActionOutcome(ok=False, notice_text=err)

    acct_lbl = target_profile_id or ""
    if target_profile_id:
        snap = await asyncio.to_thread(
            load_account_pool_snapshot,
            owning_dir,
            remote_ssh=remote_ssh,
            target_harness=seat.harness,
        )
        view = snap.harnesses.get(seat.harness)
        matched = (
            next((p for p in view.profiles if p.profile_id == target_profile_id), None)
            if view is not None
            else None
        )
        if matched is not None:
            acct_lbl = matched.label

    if target_profile_id is None:
        msg = (
            f"已将 {seat_title} 恢复为 {badge} 自动最优分流"
            if is_zh
            else f"Restored {seat_title} to {badge} automatic quota routing"
        )
    elif deferred:
        msg = (
            f"已为 {seat_title} 设定 {acct_lbl}（当前在途节点或回合完成后原地切换生效）"
            if is_zh
            else f"Pinned {seat_title} to {acct_lbl} (applies in place at next clean boundary)"
        )
    else:
        msg = (
            f"已将 {seat_title} 切换至 {acct_lbl}"
            if is_zh
            else f"Assigned {seat_title} to {acct_lbl}"
        )
    return AccountActionOutcome(ok=True, notice_text=msg)


async def _execute_saved_profile_pool_toggle(
    profile: SavedAccountProfile,
    *,
    session_directory: Path,
    enable: bool,
    is_zh: bool,
    remote_ssh: bool = False,
) -> AccountActionOutcome:
    """Toggle `profile` in or out of `session_directory`'s concurrent OAuth sharding pool."""
    badge = display_harness_badge(profile.harness)
    _, ok, _, count, err = await _run_pool_action(
        session_directory,
        {
            "action": "set_profile_enabled",
            "harness": profile.harness,
            "profile_id": profile.profile_id,
            "enabled": enable,
        },
        remote_ssh=remote_ssh,
        zh_value_error="会话并发池至少需保留 1 个启用账号。" if is_zh else None,
    )
    if not ok:
        return AccountActionOutcome(ok=False, notice_text=err)
    count_clause = (
        (f"（共启用 {count} 个账号）" if is_zh else f" ({count} active)") if count > 0 else ""
    )
    msg = (
        (
            f"已将 {profile.label} 加入 {badge} 会话并发池{count_clause}"
            if is_zh
            else f"Enabled {profile.label} in {badge} session pool{count_clause}"
        )
        if enable
        else (
            f"已从 {badge} 会话并发池停用 {profile.label}（在跑席位下一轮平滑切走）"
            if is_zh
            else f"Removed {profile.label} from {badge} session pool (seats migrate next turn)"
        )
    )
    return AccountActionOutcome(ok=True, notice_text=msg)


def _filter_stale_rotated_notice(
    normalized: str,
    quota_notice: QuotaNoticeSnapshot | None,
    *,
    profiles: Sequence[SavedAccountProfile],
    active_profile_id: str | None,
    has_session_keys: bool,
    is_remote_view: bool,
) -> QuotaNoticeSnapshot | None:
    """Clear a stale local quota notice when the active profile rotated to an unexhausted account."""
    if quota_notice is None or has_session_keys or is_remote_view:
        return quota_notice
    _, profile_generation, _ = active_account_profile_stamp(normalized)
    if normalized in ISOLATED_PROFILE_HARNESSES:
        active_profile = next((p for p in profiles if p.profile_id == active_profile_id), None)
        has_rotated = profile_generation > 0 or any(
            p.exhausted_models for p in profiles if p.profile_id != active_profile_id
        )
        active_exhausted = active_profile.exhausted_models if active_profile else ()
    else:
        active_profile = None
        has_rotated = profile_generation > 0
        active_exhausted = profile_exhausted_models(normalized, "default")
    if (
        active_profile is not None or normalized not in ISOLATED_PROFILE_HARNESSES
    ) and has_rotated:
        notice_models = quota_notice.models or (None,)
        if not any(
            any(harness_model_matches_quota_key(normalized, m, k) for k, _ in active_exhausted)
            for m in notice_models
        ):
            return None
    return quota_notice


def _format_pool_health_label(
    pool_count: int,
    pool_health: SessionOAuthPoolHealth | None,
    *,
    has_starved_family: bool,
    effective_paused: bool,
    is_zh: bool,
) -> str:
    """Format multi-account pool summary with per-family healthy/enabled counts when active."""
    if pool_health is None or effective_paused:
        return f"{pool_count} 号并发" if is_zh else f"{pool_count} pooled"
    family_counts_txt = ", ".join(
        f"{fp.family} {fp.healthy_count}/{fp.enabled_count}" for fp in pool_health.family_pools
    )
    if has_starved_family:
        counts_txt = (
            family_counts_txt
            if len(pool_health.family_pools) >= 2
            else (f"0/{pool_count} 可用" if is_zh else f"0/{pool_count} active")
        )
        return (
            f"{pool_count} 号并发，{counts_txt}"
            if is_zh
            else f"{pool_count} pooled, {counts_txt}"
        )
    if pool_health.cooling_count > 0 and pool_health.healthy_count > 0:
        counts_txt = (
            family_counts_txt
            if len(pool_health.family_pools) >= 2
            else f"{pool_health.healthy_count}/{pool_count}"
        )
        return (
            f"{pool_count} 号并发，{counts_txt} 可用已接力"
            if is_zh
            else f"{pool_count} pooled, {counts_txt} relaying"
        )
    return f"{pool_count} 号并发" if is_zh else f"{pool_count} pooled"


def _format_api_key_badge(
    healthy_count: int,
    total_count: int,
    *,
    is_zh: bool,
    remote: bool = False,
) -> tuple[str, str, bool]:
    prefix = ("远端 " if is_zh else "Remote ") if remote else ""
    key_word = "API Key" if is_zh else "API key"
    if healthy_count <= 0:
        if remote:
            lbl = (
                f"! {prefix}{key_word} (0/{total_count} 可用)"
                if is_zh
                else f"! {prefix}{key_word} (0/{total_count} usable)"
            )
        elif total_count > 1:
            lbl = (
                f"! {key_word} (0/{total_count} 把可用，需更换)"
                if is_zh
                else f"! {key_word} (0/{total_count} usable, replace)"
            )
        else:
            lbl = "! API Key 限流或失效，需更换" if is_zh else "! API key capped/invalid, replace"
        return (lbl, COLOR_AMBER, False)
    if total_count > 1 and (remote or healthy_count < total_count):
        tail = (
            f" ({healthy_count}/{total_count} 把按槽位分流)"
            if is_zh
            else f" ({healthy_count}/{total_count} slot-pinned)"
        )
    elif healthy_count > 1:
        tail = f" ({healthy_count} 把按槽位分流)" if is_zh else f" ({healthy_count} slot-pinned)"
    else:
        tail = ""
    return (f"✓ {prefix}{key_word}{tail}", COLOR_GREEN, True)


def _mask_email_short(email: str, *, max_len: int = 34) -> str:
    """Format account email without hiding distinguishing prefixes (`<= max_len` chars shown in full)."""
    cleaned = email.strip()
    if len(cleaned) <= max_len:
        return cleaned
    if "@" not in cleaned:
        return cleaned[: max(4, max_len - 3)] + "…"
    local_part, domain_part = cleaned.split("@", 1)
    keep_length = max(6, max_len - 1 - len(domain_part) - 2)
    prefix = local_part[:keep_length] + "…" if len(local_part) > keep_length else local_part
    candidate = f"{prefix}@{domain_part}"
    if len(candidate) > max_len:
        return candidate[: max(4, max_len - 1)] + "…"
    return candidate
