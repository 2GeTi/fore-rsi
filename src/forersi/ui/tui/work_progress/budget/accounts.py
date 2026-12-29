# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Account status probing, multi-account profile widgets, and interactive sign-in pane runner."""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.css.query import NoMatches, WrongType
from textual.widgets import Button, Static

from forersi.agent_runtimes import get_agent_runtime_class
from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    DesktopAgyAccountStatus,
    SavedAccountProfile,
    SeatAccountBinding,
    active_account_profile_stamp,
    apply_account_pool_action,
    clear_session_auth_override,
    configure_session_oauth_mode,
    delete_account_profile,
    describe_session_auth,
    describe_session_oauth_pool,
    format_seat_model_family,
    harness_model_matches_quota_key,
    has_explicit_env_credentials,
    import_desktop_agy_account,
    inspect_desktop_agy_account,
    list_account_profiles,
    load_account_pool_snapshot,
    parse_member_seat_and_generation,
    profile_exhausted_models,
    summarize_matched_model_bucket_quota,
)
from forersi.agent_runtimes.authentication import run_isolated_or_default_sign_in
from forersi.agent_runtimes.quota_monitor import (
    SUBSCRIPTION_EXPIRY_DRAIN_HORIZON_SECONDS,
    SUBSCRIPTION_EXPIRY_STALE_GRACE_SECONDS,
    AccountQuota,
    has_depleted_model_bucket,
    refresh_account,
)
from forersi.agent_runtimes.usage.summary import TokenUsage, format_token_count, format_usd
from forersi.ui.tui.tui_runner import active_terminal_session_name
from forersi.ui.tui.work_progress.budget.specs import format_backup_profile_quota
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_SKY,
    PauseDiagnostic,
    display_harness_badge,
    format_compact_account_handle,
)
from forersi.ui.tui.work_progress.runtime import resolve_active_progress_runtime
from forersi.ui.tui.work_progress.session.team_snapshot import QuotaNoticeSnapshot
from forersi.utils.terminal import (
    call_terminal_rpc,
    ensure_terminal_pane,
    list_terminal_panes,
    run_terminal,
)
from forersi.workflow_runtimes.exploration_pool.task import TaskRevision
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    infer_paused_session_harnesses,
    inspect_paused_session_quota_state,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import read_parent_outer_session_dir
from forersi.workflow_runtimes.runtime.subworkflows import resolve_root_owning_session_dir

__all__ = [
    "AccountActionButton",
    "AccountActionOutcome",
    "DesktopAgySyncRow",
    "HarnessAccountStatus",
    "SavedProfileRow",
    "apikey_toggle_action_label",
    "bracket_button_label",
    "execute_account_action_button",
    "format_session_api_keys_placeholder",
    "logout_action_label",
    "oauth_mode_action_label",
    "open_harness_login_pane",
    "primary_login_action_label",
    "probe_harness_account_status",
    "render_harness_account_summary",
    "resolve_paused_quota_harnesses",
    "run_login_flow",
    "switch_session_to_local_oauth",
]

type LoginLaunchMode = Literal["login", "add"]

HARNESS_PROVIDER_TITLES: dict[str, str] = {
    "antigravity": "Google Antigravity (agy)",
    "codex": "OpenAI Codex",
    "claude": "Claude Code",
    "pi": "Pi Agent",
}
NATIVE_LOGIN_HINTS: dict[str, str] = {
    "antigravity": "agy login",
    "codex": "codex login",
    "claude": "claude auth login",
    "pi": "pi auth login <provider>",
}


@dataclass(frozen=True, slots=True)
class HarnessAccountStatus:
    """Fast local CLI installation and sign-in snapshot for one agent backend."""

    harness: str
    provider_title: str
    status_badge: str
    status_color: str
    cli_installed: bool
    signed_in: bool


@dataclass(frozen=True, slots=True)
class AccountActionOutcome:
    """Result returned by `execute_account_action_button`."""

    ok: bool
    notice_text: str = ""
    refresh_harness: str | None = None
    clear_quota: bool = False
    force_quota: bool = False


class AccountActionButton(Button):
    """Base button for profile, Desktop import, pool toggle, and seat assignment mutations."""


class SavedProfileButton(AccountActionButton):
    """One-click profile switch action keeping `SavedAccountProfile` separate from widget IDs."""

    def __init__(self, profile: SavedAccountProfile, *, is_zh: bool = False) -> None:
        super().__init__(
            bracket_button_label("⇄ 切换" if is_zh else "⇄ Switch"), classes="quick-btn"
        )
        self.profile = profile


class SavedProfileDeleteButton(AccountActionButton):
    """Compact `[×]` delete button for removing an isolated non-default profile directory."""

    def __init__(self, profile: SavedAccountProfile) -> None:
        super().__init__(Text("[×]"), classes="step-btn")
        self.profile = profile


class SavedProfilePoolToggleButton(AccountActionButton):
    """Toggle whether `profile` participates in this session's concurrent OAuth sharding pool."""

    def __init__(
        self,
        profile: SavedAccountProfile,
        *,
        in_pool: bool,
        is_zh: bool = False,
    ) -> None:
        raw = (
            ("✓ 并发池" if in_pool else "+ 入池")
            if is_zh
            else ("✓ In pool" if in_pool else "+ Pool")
        )
        super().__init__(bracket_button_label(raw), classes="quick-btn")
        self.profile = profile
        self.in_pool = in_pool


class DesktopAgyActionButton(AccountActionButton):
    """One-click Desktop `Antigravity.app` account import, pool enroll, or primary switch button."""

    def __init__(
        self,
        *,
        activate: bool,
        already_saved: bool,
        add_to_pool: bool = True,
        is_zh: bool,
    ) -> None:
        if already_saved and not activate:
            raw = "+ 加入并发池" if is_zh else "+ Add to pool"
        elif already_saved:
            raw = "⇄ 切到桌面号" if is_zh else "⇄ Use Desktop"
        elif activate:
            raw = "⇄ 收录并设为主号" if is_zh else "⇄ Set primary"
        else:
            raw = "+ 收录并入并发池" if is_zh else "+ Add to pool"
        super().__init__(bracket_button_label(raw), classes="quick-btn")
        self.activate = activate
        self.already_saved = already_saved
        self.add_to_pool = add_to_pool


class SeatAssignmentCycleButton(AccountActionButton):
    """Cycle one logical team seat across `Auto` optimal routing and saved OAuth profiles."""

    def __init__(
        self,
        seat: SeatAccountBinding,
        *,
        profiles: Sequence[SavedAccountProfile],
        is_zh: bool,
        per_node_scope: bool = False,
    ) -> None:
        super().__init__(
            bracket_button_label("⇄ 换号" if is_zh else "⇄ Account"), classes="quick-btn"
        )
        self.seat = seat
        self.next_profile_id = _next_cycled_seat_profile_id(seat, profiles)
        self.per_node_scope = per_node_scope


class SeatAssignmentAutoButton(AccountActionButton):
    """One-click return of an explicitly pinned seat back to `Auto` optimal quota routing."""

    def __init__(
        self,
        seat: SeatAccountBinding,
        *,
        is_zh: bool,
        per_node_scope: bool = False,
    ) -> None:
        super().__init__(bracket_button_label("自动" if is_zh else "Auto"), classes="quick-btn")
        self.seat = seat
        self.per_node_scope = per_node_scope


class SeatAssignmentResetAllButton(AccountActionButton):
    """One-click reset returning all seats on `harness` to automatic quota-window routing."""

    def __init__(self, harness: str, *, is_zh: bool, has_pins: bool) -> None:
        raw = "全部恢复自动分流" if is_zh else "Reset all to Auto"
        super().__init__(bracket_button_label(raw), classes="quick-btn")
        self.harness = harness
        self.disabled = not has_pins


async def execute_account_action_button(
    button: AccountActionButton,
    *,
    session_directory: Path,
    is_zh: bool,
    owns_local_storage: bool,
    remote_ssh: bool,
) -> AccountActionOutcome | None:
    """Execute one account, profile, Desktop import, or seat routing button action off-thread.

    Called by `HarnessAccountsPanel._handle_button_pressed`. Returns `AccountActionOutcome`
    describing toast text and targeted quota refresh flags, or `None` when the action is not
    applicable in the current storage mode or had no effect.
    """
    if isinstance(button, DesktopAgyActionButton):
        if not owns_local_storage:
            return None
        return await _execute_desktop_agy_import(
            activate=button.activate,
            already_saved=button.already_saved,
            add_to_pool=button.add_to_pool,
            session_directory=session_directory,
            is_zh=is_zh,
        )
    if isinstance(button, SavedProfileDeleteButton):
        if not owns_local_storage:
            return None
        if not await asyncio.to_thread(
            delete_account_profile, button.profile.harness, button.profile.profile_id
        ):
            return None
        notice = (
            f"已移除备选账号 {button.profile.label}"
            if is_zh
            else f"Removed saved account {button.profile.label}"
        )
        return AccountActionOutcome(
            ok=True,
            notice_text=notice,
            refresh_harness=button.profile.harness,
        )
    if not (owns_local_storage or remote_ssh):
        return None
    if isinstance(button, (SeatAssignmentCycleButton, SeatAssignmentAutoButton)):
        target_id = (
            button.next_profile_id if isinstance(button, SeatAssignmentCycleButton) else None
        )
        return await _execute_seat_account_assignment(
            button.seat,
            target_profile_id=target_id,
            is_zh=is_zh,
            remote_ssh=remote_ssh,
            session_directory=session_directory,
            per_node_scope=button.per_node_scope,
        )
    if isinstance(button, SeatAssignmentResetAllButton):
        badge = display_harness_badge(button.harness)
        _, ok, _, _, err = await _run_pool_action(
            session_directory,
            {"action": "clear_seat_assignments", "harness": button.harness},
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
    if isinstance(button, SavedProfilePoolToggleButton):
        return await _execute_saved_profile_pool_toggle(
            button.profile,
            session_directory=session_directory,
            enable=not button.in_pool,
            is_zh=is_zh,
            remote_ssh=remote_ssh,
        )
    if isinstance(button, SavedProfileButton):
        badge = display_harness_badge(button.profile.harness)
        _, ok, _, _, err = await _run_pool_action(
            session_directory,
            {
                "action": "activate_profile",
                "harness": button.profile.harness,
                "profile_id": button.profile.profile_id,
            },
            remote_ssh=remote_ssh,
        )
        if not ok:
            return AccountActionOutcome(ok=False, notice_text=err)
        notice = (
            f"已切换 {badge} 主号 ({button.profile.label})"
            if is_zh
            else f"Switched {badge} primary account to {button.profile.label}"
        )
        return AccountActionOutcome(
            ok=True,
            notice_text=notice,
            refresh_harness=button.profile.harness,
            clear_quota=True,
        )
    return None


def _next_cycled_seat_profile_id(
    seat: SeatAccountBinding,
    profiles: Sequence[SavedAccountProfile],
) -> str | None:
    """Compute the next `profile_id` (or `None` for Auto) when cycling `seat`'s account."""
    if not profiles:
        return None
    ordered_ids = [p.profile_id for p in profiles]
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


class DesktopAgySyncRow(Container):
    """Read-only Desktop `Antigravity.app` discovery bar offering `<50ms` zero-browser profile import."""

    def __init__(
        self,
        *,
        is_zh: bool,
        session_directory: Path,
        desktop_status: DesktopAgyAccountStatus | None = None,
    ) -> None:
        super().__init__(id="desktop-agy-sync-row", classes="account-row desktop-sync-row")
        self.is_zh = is_zh
        self.session_directory = _owning_budget_session_dir(session_directory) or session_directory
        self.desktop_status = (
            inspect_desktop_agy_account() if desktop_status is None else desktop_status
        )
        self._api_key_mode = (
            describe_session_auth("antigravity", self.session_directory).mode == "api_key"
        )
        self._in_session_pool = self._check_in_session_pool(self.desktop_status)

    def _check_in_session_pool(self, status: DesktopAgyAccountStatus) -> bool:
        if not status.signed_in or status.matched_profile_id is None:
            return False
        pool = describe_session_oauth_pool("antigravity", self.session_directory)
        return any(p.profile_id == status.matched_profile_id for p in pool.enabled_profiles)

    def should_show(self) -> bool:
        """Show when Desktop `Antigravity.app` holds a valid account not primary or not in pool."""
        return self.desktop_status.signed_in and (
            not self.desktop_status.is_active_in_cli
            or not self._in_session_pool
            or self._api_key_mode
        )

    def compose(self) -> ComposeResult:
        """Render the Desktop `Antigravity.app` email and one-click pool import/switch action(s)."""
        visible = self.should_show()
        self.display = visible
        if not visible:
            return
        already_saved = self.desktop_status.matched_profile_id is not None
        status_line = Text(no_wrap=True, overflow="ellipsis")
        status_line.append(self.desktop_status.identity, style=f"bold {COLOR_SKY}")
        if already_saved and self._in_session_pool:
            note = " (已在并发池)" if self.is_zh else " (in session pool)"
        elif already_saved:
            note = " (已保存，未入池)" if self.is_zh else " (saved, standby)"
        else:
            note = " (未收录)" if self.is_zh else " (not saved)"
        status_line.append(note, style="dim")

        with Container(classes="account-identity-row"):
            yield Static(
                Text("  桌面当前号" if self.is_zh else "  Desktop app", style="dim"),
                classes="account-provider",
            )
            yield Static(status_line, classes="account-status")
        with Horizontal(classes="account-actions-row"):
            if not already_saved or not self._in_session_pool:
                yield DesktopAgyActionButton(
                    activate=False,
                    already_saved=already_saved,
                    add_to_pool=True,
                    is_zh=self.is_zh,
                )
            if not self.desktop_status.is_active_in_cli or self._api_key_mode:
                yield DesktopAgyActionButton(
                    activate=True,
                    already_saved=already_saved,
                    add_to_pool=True,
                    is_zh=self.is_zh,
                )

    async def reload_desktop_status(self) -> DesktopAgyAccountStatus:
        """Re-inspect `antigravity-oauth-token-unified` off-thread and recompose only on change."""
        next_status = await asyncio.to_thread(inspect_desktop_agy_account)
        next_api_mode = (
            await asyncio.to_thread(describe_session_auth, "antigravity", self.session_directory)
        ).mode == "api_key"
        next_in_pool = await asyncio.to_thread(self._check_in_session_pool, next_status)
        if (
            next_status != self.desktop_status
            or next_api_mode != self._api_key_mode
            or next_in_pool != self._in_session_pool
        ):
            self.desktop_status = next_status
            self._api_key_mode = next_api_mode
            self._in_session_pool = next_in_pool
            await self.recompose()
        return next_status


class SavedProfileRow(Vertical):
    """Display the session account pool, bound seats, and backup profile quota windows."""

    DEFAULT_CSS = """
    SavedProfileRow {
        layout: vertical;
        height: auto;
        margin-bottom: 1;
        .backup-section-head {
            layout: horizontal;
            height: auto;
            align-vertical: middle;
        }
        .backup-section-label {
            width: 1fr;
            height: auto;
            text-wrap: wrap;
            color: $text-muted;
        }
        .backup-profile-card {
            layout: vertical;
            height: auto;
            padding-left: 2;
        }
        .backup-profile-head {
            layout: horizontal;
            height: auto;
            align-vertical: top;
        }
        .backup-profile-identity {
            width: 1fr;
            min-width: 0;
            height: auto;
            text-wrap: wrap;
            content-align: left top;
        }
        .backup-profile-actions {
            width: auto;
            height: 1;
            align-vertical: middle;
        }
        .backup-profile-quota {
            height: auto;
            padding-left: 2;
            margin-bottom: 1;
        }
        .seat-section-head {
            layout: horizontal;
            height: auto;
            margin-top: 1;
            align-vertical: middle;
        }
        .seat-section-label {
            width: 1fr;
            height: auto;
            text-wrap: wrap;
            color: $text-muted;
        }
        .seat-assign-row {
            layout: horizontal;
            height: auto;
            padding-left: 2;
            align-vertical: top;
        }
        .seat-assign-name {
            width: 38;
            min-width: 0;
            height: auto;
            text-wrap: wrap;
        }
        .seat-assign-target {
            width: 1fr;
            min-width: 0;
            height: auto;
            text-wrap: wrap;
        }
        .seat-assign-actions {
            width: auto;
            height: 1;
            align-vertical: middle;
        }
        &.-narrow {
            .backup-section-head,
            .seat-section-head {
                layout: vertical;
                height: auto;
                align-vertical: top;
            }
            .backup-section-label,
            .seat-section-label {
                width: 100%;
                height: auto;
                text-wrap: wrap;
            }
            .seat-section-head > Button {
                margin-left: 0;
            }
            .backup-profile-card {
                padding-left: 1;
            }
            .backup-profile-head {
                layout: vertical;
                height: auto;
                align-vertical: top;
            }
            .backup-profile-identity {
                width: 100%;
                height: auto;
                text-wrap: wrap;
            }
            .backup-profile-actions {
                width: 100%;
                height: 1;
                padding-left: 0;
            }
            .backup-profile-actions > Button {
                margin-left: 0;
                margin-right: 1;
            }
            .backup-profile-quota {
                padding-left: 1;
            }
            .seat-assign-row {
                layout: vertical;
                height: auto;
                padding-left: 1;
                margin-bottom: 1;
                align-vertical: top;
            }
            .seat-assign-name {
                width: 100%;
                height: auto;
                text-wrap: wrap;
            }
            .seat-assign-target {
                width: 100%;
                height: auto;
                text-wrap: wrap;
                padding-left: 1;
            }
            .seat-assign-actions {
                width: 100%;
                height: 1;
                padding-left: 1;
            }
            .seat-assign-actions > Button {
                margin-left: 0;
                margin-right: 1;
            }
        }
    }
    """

    def __init__(
        self,
        harness: str,
        *,
        is_zh: bool,
        narrow: bool = False,
        desktop_matched_profile_id: str | None = None,
        session_directory: Path | None = None,
        remote_ssh: bool = False,
    ) -> None:
        super().__init__(id=f"profiles-{harness}", classes="profile-row")
        self.harness = harness
        self.is_zh = is_zh
        self.narrow = narrow
        self.set_class(narrow, "-narrow")
        self.desktop_matched_profile_id = desktop_matched_profile_id
        self.session_directory = _owning_budget_session_dir(session_directory)
        self.remote_ssh = remote_ssh
        self.node_label: str = "local"
        self.node_labels: tuple[str, ...] = ()
        self.profiles: tuple[SavedAccountProfile, ...] = ()
        self.enabled_profile_ids: set[str] = set()
        self.seats_by_profile: dict[str, tuple[str, ...]] = {}
        self.seat_bindings: tuple[SeatAccountBinding, ...] = ()
        self._api_key_mode: bool = False
        self.quotas_by_profile: dict[str, AccountQuota | None] = {}
        self.checking_profiles: set[str] = set()
        self._index_by_profile_id: dict[str, int] = {}
        self.display = False

    def on_mount(self) -> None:
        """Hydrate saved profiles, bound seats, and cached quota windows off the UI thread."""
        self._hydrate_initial_profiles()

    @work(exclusive=True)
    async def _hydrate_initial_profiles(self) -> None:
        """Populate profile cards asynchronously without blocking `BudgetHarnessModal.__init__`."""
        await self.reload_profiles(desktop_matched_profile_id=self.desktop_matched_profile_id)

    @staticmethod
    def _group_seats_by_profile(
        bindings: Sequence[SeatAccountBinding],
    ) -> dict[str, tuple[str, ...]]:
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

    @property
    def inactive_profiles(self) -> list[SavedAccountProfile]:
        """Return all inactive selectable profiles in priority order without arbitrary slicing."""
        return [profile for profile in self.profiles if not profile.is_active]

    @property
    def display_profiles(self) -> list[SavedAccountProfile]:
        """Order all concurrent accounts as equal peers (CLI primary first, then sibling profiles)."""
        active = [profile for profile in self.profiles if profile.is_active]
        inactive = [profile for profile in self.profiles if not profile.is_active]
        if len(active) + len(inactive) < 2:
            return []
        return [*active, *inactive]

    @property
    def shows_pool_cards(self) -> bool:
        """Return `True` when this row renders equal-peer multi-account quota cards."""
        return len(self.display_profiles) >= 2

    def compose(self) -> ComposeResult:
        """Render the equal-peer account pool cards and interactive per-seat account assignment."""
        ordered = self.display_profiles
        self._index_by_profile_id = {profile.profile_id: idx for idx, profile in enumerate(ordered)}
        self.display = bool(ordered)
        if not ordered:
            return
        total_count = len(self.profiles)
        enabled_count = len(self.enabled_profile_ids & {p.profile_id for p in self.profiles})
        nodes_disp = ", ".join(self.node_labels or (self.node_label,))
        header = (
            f"  会话并发账号池 · 节点 {nodes_disp}（已启用 {enabled_count}/{total_count}）"
            if self.is_zh
            else f"  Concurrent account pool · node {nodes_disp} ({enabled_count}/{total_count} enabled)"
        )
        with Horizontal(classes="backup-section-head"):
            yield Static(Text(header, style="dim"), classes="backup-section-label")
        for idx, profile in enumerate(ordered):
            with Vertical(classes="backup-profile-card"):
                with Container(classes="backup-profile-head"):
                    yield Static(
                        self.render_profile_identity(profile),
                        id=f"bkp-head-{self.harness}-{idx}",
                        classes="backup-profile-identity",
                    )
                    with Horizontal(classes="backup-profile-actions"):
                        if self.session_directory is not None and not self._api_key_mode:
                            yield SavedProfilePoolToggleButton(
                                profile,
                                in_pool=(profile.profile_id in self.enabled_profile_ids),
                                is_zh=self.is_zh,
                            )
                        if not profile.is_active:
                            yield SavedProfileButton(profile, is_zh=self.is_zh)
                            if profile.profile_id != "default" and not self.remote_ssh:
                                yield SavedProfileDeleteButton(profile)
                yield Static(
                    self.render_profile_quota(profile),
                    id=f"bkp-quota-{self.harness}-{idx}",
                    classes="backup-profile-quota",
                )

        if self.session_directory is not None and not self._api_key_mode and self.seat_bindings:
            any_pinned = any(s.assignment_mode == "pinned" for s in self.seat_bindings)
            seat_count = len(self.seat_bindings)
            distinct_nodes = tuple(
                dict.fromkeys(s.node_label for s in self.seat_bindings if s.node_label)
            )
            multi_node = len(distinct_nodes) > 1
            node_count = max(1, len(distinct_nodes))
            seat_hdr = (
                f"  多节点分席位账号与模型桶余量（{node_count} 节点 · {seat_count} 席）"
                if self.is_zh
                else f"  Per-node & per-seat account routing ({node_count} node(s) · {seat_count} seats)"
            )
            with Container(classes="seat-section-head"):
                yield Static(Text(seat_hdr, style="dim"), classes="seat-section-label")
                yield SeatAssignmentResetAllButton(
                    self.harness,
                    is_zh=self.is_zh,
                    has_pins=any_pinned,
                )
            base_counts = Counter(s.base_agent for s in self.seat_bindings)
            peer_labels = tuple(p.label for p in ordered)
            for seat_idx, seat in enumerate(self.seat_bindings):
                with Container(classes="seat-assign-row"):
                    yield Static(
                        self.render_seat_identity(
                            seat,
                            qualify_scope=(base_counts[seat.base_agent] > 1),
                        ),
                        id=f"seat-name-{self.harness}-{seat_idx}",
                        classes="seat-assign-name",
                    )
                    yield Static(
                        self.render_seat_target(seat, peer_labels=peer_labels),
                        id=f"seat-target-{self.harness}-{seat_idx}",
                        classes="seat-assign-target",
                    )
                    with Horizontal(classes="seat-assign-actions"):
                        yield SeatAssignmentCycleButton(
                            seat,
                            profiles=ordered,
                            is_zh=self.is_zh,
                            per_node_scope=multi_node,
                        )
                        if seat.assignment_mode == "pinned":
                            yield SeatAssignmentAutoButton(
                                seat,
                                is_zh=self.is_zh,
                                per_node_scope=multi_node,
                            )

    def render_profile_identity(self, profile: SavedAccountProfile) -> Text:
        """Render the account's email/label, CLI-default/Desktop tags, pool state, and logical seats."""
        line = Text(no_wrap=False, overflow="fold")
        in_pool = profile.profile_id in self.enabled_profile_ids
        line.append(profile.label, style="bold" if in_pool else "dim")
        if profile.is_active:
            line.append(
                " [默认主号]" if self.is_zh else " [CLI primary]",
                style=f"bold {COLOR_GREEN}" if in_pool else "dim",
            )
        if (
            self.desktop_matched_profile_id is not None
            and profile.profile_id == self.desktop_matched_profile_id
        ):
            badge = " [桌面当前]" if self.is_zh else " [Desktop]"
            line.append(badge, style=f"bold {COLOR_SKY}")
        if not in_pool:
            line.append(" [未入池]" if self.is_zh else " [standby]", style="dim")
        if (exp_ts := profile.subscription_expires_at) is not None and math.isfinite(exp_ts):
            now_ts = time.time()
            if exp_ts + SUBSCRIPTION_EXPIRY_STALE_GRACE_SECONDS > now_ts:
                exp_md = ""
                with suppress(OSError, OverflowError, ValueError):
                    exp_md = datetime.fromtimestamp(exp_ts).strftime("%m-%d")
                if exp_md:
                    imminent = (exp_ts - now_ts) <= SUBSCRIPTION_EXPIRY_DRAIN_HORIZON_SECONDS
                    exp_badge = f" [会员 {exp_md} 到期]" if self.is_zh else f" [sub ends {exp_md}]"
                    line.append(exp_badge, style=f"bold {COLOR_AMBER}" if imminent else "dim")
        bound = self.seats_by_profile.get(profile.profile_id, ())
        if bound:
            shown = ", ".join(bound)
            line.append(
                f" ({'席位: ' if self.is_zh else 'seats: '}{shown})",
                style=COLOR_GREEN,
            )
        return line

    def render_seat_identity(
        self,
        seat: SeatAccountBinding,
        *,
        qualify_scope: bool = False,
    ) -> Text:
        """Render execution `[node/host]`, logical seat name, and live `#ID` state."""
        line = Text(no_wrap=False, overflow="fold")
        node_tag = seat.node_label or self.node_label or "local"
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
        st = seat.member_state
        if st in ("running", "queued"):
            tag = (
                (f"● {nodes} 运行中" if nodes else "● 运行中")
                if self.is_zh
                else (f"● {nodes} running" if nodes else "● running")
            )
            st_style = f"bold {COLOR_BLUE}"
        elif st == "waiting":
            tag = (
                (f"◷ {nodes} 等待中" if nodes else "◷ 等待中")
                if self.is_zh
                else (f"◷ {nodes} waiting" if nodes else "◷ waiting")
            )
            st_style = COLOR_SKY
        elif st == "quota_exhausted":
            tag = "! 待配额" if self.is_zh else "! quota out"
            st_style = f"bold {COLOR_AMBER}"
        elif st == "auth_required":
            tag = "! 需登录" if self.is_zh else "! sign in"
            st_style = f"bold {COLOR_AMBER}"
        elif st == "paused":
            tag = (
                (f"‖ {nodes} 已暂停" if nodes else "‖ 已暂停")
                if self.is_zh
                else (f"‖ {nodes} paused" if nodes else "‖ paused")
            )
            st_style = "dim"
        elif st == "unspawned":
            tag = "○ 待启动" if self.is_zh else "○ standby"
            st_style = "dim"
        else:
            is_coord = seat.base_agent == "coordinator"
            tag = (
                ("○ 已就绪" if is_coord else "○ 休眠中")
                if self.is_zh
                else ("○ ready" if is_coord else "○ idle")
            )
            st_style = "dim"
        line.append(f"  {tag}", style=st_style)
        return line

    def render_seat_target(
        self,
        seat: SeatAccountBinding,
        *,
        peer_labels: Sequence[str],
    ) -> Text:
        """Render active vs pinned `@account` handle and any deferred boundary-switch notice."""
        max_chip = 18 if self.narrow else 26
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
        line = Text(no_wrap=False, overflow="fold")
        if seat.assignment_mode == "auto":
            line.append("自动: " if self.is_zh else "Auto: ", style=COLOR_GREEN)
            line.append(active_chip, style="bold")
        elif not seat.pending_boundary_switch:
            line.append("指定: " if self.is_zh else "Pinned: ", style=f"bold {COLOR_BLUE}")
            line.append(pinned_chip, style="bold")
        else:
            assigned_quota = (
                self.quotas_by_profile.get(seat.assigned_profile_id)
                if seat.assigned_profile_id
                else None
            )
            assigned_prof = (
                self._find_profile(seat.assigned_profile_id) if seat.assigned_profile_id else None
            )
            pinned_cooling = has_depleted_model_bucket(
                self.harness,
                assigned_prof,
                target_models=(seat.model,),
                quota_override=assigned_quota,
            )
            if pinned_cooling:
                if self.is_zh:
                    line.append("固定 ", style=COLOR_BLUE)
                    line.append(pinned_chip, style=f"bold {COLOR_BLUE}")
                    line.append(" → 接力 ", style=COLOR_GREEN)
                    line.append(active_chip, style="bold")
                    line.append("（重置后切回）", style="dim")
                else:
                    line.append("Pinned ", style=COLOR_BLUE)
                    line.append(pinned_chip, style=f"bold {COLOR_BLUE}")
                    line.append(" → Relay ", style=COLOR_GREEN)
                    line.append(active_chip, style="bold")
                    line.append(" (until reset)", style="dim")
            elif self.is_zh:
                line.append("当前 ", style="dim")
                line.append(active_chip, style="bold")
                line.append(" → 固定 ", style=COLOR_SKY)
                line.append(pinned_chip, style=f"bold {COLOR_SKY}")
                line.append("（下一轮生效）", style="dim")
            else:
                line.append("Active ", style="dim")
                line.append(active_chip, style="bold")
                line.append(" → Pinned ", style=COLOR_SKY)
                line.append(pinned_chip, style=f"bold {COLOR_SKY}")
                line.append(" (next turn)", style="dim")

        family_lbl = seat.model_family or format_seat_model_family(self.harness, seat.model)
        active_prof = self._find_profile(seat.active_profile_id) if seat.active_profile_id else None
        active_quota = (
            self.quotas_by_profile.get(seat.active_profile_id) if seat.active_profile_id else None
        )
        live_bucket = (
            summarize_matched_model_bucket_quota(
                self.harness,
                active_prof,
                active_quota,
                seat.model,
            )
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

    def render_profile_quota(self, profile: SavedAccountProfile) -> Text:
        """Render cached or live quota windows (or provider/exhaustion summary) for `profile`."""
        quota = self.quotas_by_profile.get(profile.profile_id)
        checking = profile.profile_id in self.checking_profiles and quota is None
        return format_backup_profile_quota(
            profile,
            quota,
            is_zh=self.is_zh,
            narrow=self.narrow,
            checking=checking,
        )

    def set_narrow(self, narrow: bool) -> None:
        """Reflow identity wrapping, quota windows, and seat assignment rows across breakpoints."""
        if narrow == self.narrow:
            return
        self.narrow = narrow
        self.set_class(narrow, "-narrow")
        for profile in self.display_profiles:
            self._refresh_card_widgets(profile)
        self._refresh_seat_widgets()

    async def refresh_quotas(
        self,
        *,
        session_directory: Path,
        root_session_directory: Path,
        requested: float,
    ) -> None:
        """Lazily display cached pool quotas, or stagger live refreshes sequentially on explicit request."""
        targets = list(self.display_profiles)
        if not targets:
            return
        if requested <= 0.0:
            snap = await asyncio.to_thread(
                load_account_pool_snapshot,
                session_directory,
                remote_ssh=self.remote_ssh,
                target_harness=self.harness,
            )
            view = snap.harnesses.get(self.harness)
            if view is not None:
                for pid, cached in view.quotas_by_profile.items():
                    self.update_profile_quota(pid, cached)
            return

        for idx, profile in enumerate(targets):
            if idx > 0 or not profile.is_active:
                await asyncio.sleep(random.uniform(0.65, 1.65))
            profile_id = profile.profile_id
            try:
                quota = await refresh_account(
                    session_directory,
                    self.harness,
                    profile_id=profile_id,
                    root_session_directory=root_session_directory,
                    requested=requested,
                    on_checking=lambda pid=profile_id: self.mark_profile_checking(pid),
                )
            except (OSError, ValueError, OverflowError):
                quota = None
            latest_profiles = await asyncio.to_thread(list_account_profiles, self.harness)
            refreshed = next(
                (item for item in latest_profiles if item.profile_id == profile_id),
                None,
            )
            self.update_profile_quota(profile_id, quota, refreshed_profile=refreshed)

    def mark_profile_checking(self, profile_id: str) -> None:
        """Display `Checking quota…` only when `profile_id` has no prior cached reading on disk."""
        self.checking_profiles.add(profile_id)
        if (
            self.quotas_by_profile.get(profile_id) is None
            and (profile := self._find_profile(profile_id)) is not None
        ):
            self._refresh_card_widgets(profile)

    def update_profile_quota(
        self,
        profile_id: str,
        quota: AccountQuota | None,
        *,
        refreshed_profile: SavedAccountProfile | None = None,
    ) -> None:
        """Update `profile_id`'s quota display in place without rebuilding buttons or losing focus."""
        self.checking_profiles.discard(profile_id)
        if quota is not None or profile_id not in self.quotas_by_profile:
            self.quotas_by_profile[profile_id] = quota
        if refreshed_profile is not None:
            self.profiles = tuple(
                refreshed_profile if item.profile_id == profile_id else item
                for item in self.profiles
            )
        if (profile := self._find_profile(profile_id)) is not None:
            self._refresh_card_widgets(profile)
        self._refresh_seat_widgets()

    async def reload_profiles(
        self,
        *,
        desktop_matched_profile_id: str | None = None,
    ) -> bool:
        """Reload unified `AccountPoolSnapshot` profiles, seats, and quotas off-thread."""
        snap = await asyncio.to_thread(
            load_account_pool_snapshot,
            self.session_directory,
            remote_ssh=self.remote_ssh,
            target_harness=self.harness,
        )
        view = snap.harnesses[self.harness]
        profiles = view.profiles
        next_enabled = set(view.enabled_profile_ids)
        next_api_mode = view.auth_mode == "api_key"
        next_bindings = view.seat_bindings
        next_seats = self._group_seats_by_profile(next_bindings)
        for pid, cached in view.quotas_by_profile.items():
            if cached is not None or pid not in self.quotas_by_profile:
                self.quotas_by_profile[pid] = cached

        membership_changed = (
            [(p.profile_id, p.is_active, p.label) for p in profiles]
            != [(p.profile_id, p.is_active, p.label) for p in self.profiles]
            or next_enabled != self.enabled_profile_ids
            or next_api_mode != self._api_key_mode
            or next_seats != self.seats_by_profile
            or next_bindings != self.seat_bindings
            or view.node_labels != self.node_labels
        )
        desktop_changed = desktop_matched_profile_id != self.desktop_matched_profile_id
        exhaustion_changed = profiles != self.profiles
        self.node_label = view.node_label
        self.node_labels = view.node_labels
        self.profiles = profiles
        self.enabled_profile_ids = next_enabled
        self._api_key_mode = next_api_mode
        self.seat_bindings = next_bindings
        self.seats_by_profile = next_seats
        self.desktop_matched_profile_id = desktop_matched_profile_id
        if self.shows_pool_cards:
            with suppress(NoMatches, WrongType):
                self.screen.query_one(f"#quota-{self.harness}", Static).display = False

        if membership_changed:
            await self.recompose()
            return True
        if desktop_changed or exhaustion_changed:
            for profile in self.display_profiles:
                self._refresh_card_widgets(profile)
            self._refresh_seat_widgets()
        return False

    def _find_profile(self, profile_id: str) -> SavedAccountProfile | None:
        """Return the `SavedAccountProfile` matching `profile_id`, if present."""
        return next((item for item in self.profiles if item.profile_id == profile_id), None)

    def _refresh_card_widgets(self, profile: SavedAccountProfile) -> None:
        """Update `#bkp-head-*` and `#bkp-quota-*` widgets for `profile` in place."""
        idx = self._index_by_profile_id.get(profile.profile_id)
        if idx is None:
            return
        with suppress(NoMatches, WrongType):
            self.query_one(f"#bkp-head-{self.harness}-{idx}", Static).update(
                self.render_profile_identity(profile)
            )
        with suppress(NoMatches, WrongType):
            self.query_one(f"#bkp-quota-{self.harness}-{idx}", Static).update(
                self.render_profile_quota(profile)
            )

    def _refresh_seat_widgets(self) -> None:
        """Reflow seat assignment labels across wide and narrow breakpoints in place."""
        if not self.seat_bindings:
            return
        base_counts = Counter(s.base_agent for s in self.seat_bindings)
        peer_labels = tuple(p.label for p in self.display_profiles)
        for seat_idx, seat in enumerate(self.seat_bindings):
            with suppress(NoMatches, WrongType):
                self.query_one(f"#seat-name-{self.harness}-{seat_idx}", Static).update(
                    self.render_seat_identity(
                        seat,
                        qualify_scope=(base_counts[seat.base_agent] > 1),
                    )
                )
            with suppress(NoMatches, WrongType):
                self.query_one(f"#seat-target-{self.harness}-{seat_idx}", Static).update(
                    self.render_seat_target(seat, peer_labels=peer_labels)
                )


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


def apikey_toggle_action_label(
    harness_key: str,
    session_directory: Path,
    *,
    expanded: bool,
) -> Text:
    """Return `[✓ API Key]` when active, `[− API Key]` when expanded, or `[API Key]`."""
    owning_dir = _owning_budget_session_dir(session_directory) or session_directory
    snap = describe_session_auth(harness_key, owning_dir)
    if snap.mode == "api_key" and snap.healthy_keys:
        return bracket_button_label("✓ API Key")
    if snap.mode == "api_key" and snap.all_keys:
        return bracket_button_label("! API Key")
    return bracket_button_label("− API Key" if expanded else "API Key")


def oauth_mode_action_label(harness_key: str, session_directory: Path, *, is_zh: bool) -> Text:
    """Return the bracketed label for switching `harness_key` back to local OAuth / account mode."""
    owning_dir = _owning_budget_session_dir(session_directory) or session_directory
    active = describe_session_auth(harness_key, owning_dir).mode != "api_key"
    if is_zh:
        return bracket_button_label("✓ 本机账号" if active else "用本机账号")
    return bracket_button_label("✓ Account" if active else "Use Account")


def format_session_api_keys_placeholder(
    harness_key: str,
    session_directory: Path,
    *,
    is_zh: bool,
) -> str:
    """Return a masked-input placeholder summarizing healthy and quarantined session API keys."""
    owning_dir = _owning_budget_session_dir(session_directory) or session_directory
    snap = describe_session_auth(harness_key, owning_dir)
    if snap.mode == "api_key" and snap.all_keys:
        healthy = len(snap.healthy_keys)
        total = len(snap.all_keys)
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


def switch_session_to_local_oauth(harness_key: str, session_directory: Path) -> None:
    """Switch `harness_key` in `session_directory` from session API keys back to local OAuth/profile."""
    owning_dir = _owning_budget_session_dir(session_directory) or session_directory
    switch_fn = (
        configure_session_oauth_mode
        if has_explicit_env_credentials(harness_key)
        else clear_session_auth_override
    )
    switch_fn(harness_key, owning_dir)


async def _run_pool_action(
    session_directory: Path | None,
    payload: Mapping[str, object],
    *,
    remote_ssh: bool = False,
    zh_value_error: str | None = None,
) -> tuple[Path | None, bool, bool, int, str]:
    owning_dir = _owning_budget_session_dir(session_directory) or session_directory
    if owning_dir is None:
        return (None, False, False, 0, "Missing session directory.")
    try:
        ok, deferred, count = await asyncio.to_thread(
            apply_account_pool_action,
            owning_dir,
            payload,
            remote_ssh=remote_ssh,
        )
    except ValueError as err:
        return (owning_dir, False, False, 0, zh_value_error or str(err))
    except OSError as err:
        return (owning_dir, False, False, 0, str(err))
    return (owning_dir, ok, deferred, count, "")


async def _execute_desktop_agy_import(
    *,
    activate: bool,
    already_saved: bool,
    session_directory: Path,
    is_zh: bool,
    add_to_pool: bool = True,
) -> AccountActionOutcome:
    """Import or switch to Desktop `Antigravity.app`'s current account off-thread in `<50ms`."""
    imported = await asyncio.to_thread(import_desktop_agy_account, activate=activate)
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
    if activate:
        _, _, _, pool_count, _ = await _run_pool_action(
            session_directory,
            {
                "action": "activate_profile",
                "harness": "antigravity",
                "profile_id": imported.profile_id,
            },
        )
    elif add_to_pool:
        _, _, _, pool_count, _ = await _run_pool_action(
            session_directory,
            {
                "action": "set_profile_enabled",
                "harness": "antigravity",
                "profile_id": imported.profile_id,
                "enabled": True,
            },
        )
    lbl = imported.label
    if activate:
        zh_verb, en_verb = (
            ("已切换 agy 默认主号至桌面账号", "Switched agy primary account to Desktop")
            if already_saved
            else ("已收录桌面账号", "Imported & switched agy primary to Desktop")
        )
        zh_tail = "" if already_saved else " 并设为 agy 主号"
        notice = f"{zh_verb} ({lbl}){zh_tail}" if is_zh else f"{en_verb} ({lbl})"
    else:
        zh_verb, en_verb = (
            ("已将桌面账号", "Added Desktop account")
            if already_saved
            else ("已收录桌面账号", "Imported Desktop account")
        )
        zh_join = "加入" if already_saved else "并加入"
        en_prep = "to" if already_saved else "into"
        notice = (
            f"{zh_verb} ({lbl}) {zh_join} agy 会话并发池（共 {pool_count} 号并发）"
            if is_zh
            else f"{en_verb} ({lbl}) {en_prep} agy session pool ({pool_count} active)"
        )
    return AccountActionOutcome(
        ok=True,
        notice_text=notice,
        refresh_harness="antigravity",
        clear_quota=activate,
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
    owning_dir = _owning_budget_session_dir(session_directory or seat.session_directory)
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
    session_directory = _owning_budget_session_dir(session_directory)
    normalized = normalize_budget_harness_key(harness_key)
    provider_title = HARNESS_PROVIDER_TITLES.get(normalized, normalized)
    snap = load_account_pool_snapshot(
        session_directory,
        remote_ssh=remote_ssh,
        owns_local_storage=owns_local_storage,
        target_harness=normalized,
    )
    view = snap.harnesses[normalized]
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
        return HarnessAccountStatus(normalized, provider_title, badge, "#64748b", False, False)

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
            badge = (
                f"远端接力运行中{pool_suffix}" if is_zh else f"Remote failover active{pool_suffix}"
            )
            return HarnessAccountStatus(
                normalized, provider_title, badge, COLOR_GREEN, False, False
            )
        if quota_notice is not None or effective_paused:
            badge = f"远端额度用尽{pool_suffix}" if is_zh else f"Remote quota out{pool_suffix}"
            return HarnessAccountStatus(
                normalized, provider_title, badge, COLOR_AMBER, False, False
            )
        badge = f"远端主机管理{pool_suffix}" if is_zh else f"Managed on remote host{pool_suffix}"
        return HarnessAccountStatus(normalized, provider_title, badge, "#64748b", False, False)

    has_session_keys = view.auth_mode == "api_key" and view.total_key_count > 0
    if has_session_keys and view.healthy_key_count <= 0:
        lbl, clr, ok = _format_api_key_badge(
            0,
            view.total_key_count,
            is_zh=is_zh,
            remote=is_remote_view,
        )
        return HarnessAccountStatus(normalized, provider_title, lbl, clr, view.cli_installed, ok)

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
        return HarnessAccountStatus(normalized, provider_title, lbl, "#64748b", False, False)
    if not effective_signed_in:
        lbl = (
            ("○ 远端未登录" if is_remote_view else "○ 未登录")
            if is_zh
            else ("○ Not signed in on remote" if is_remote_view else "○ Not signed in")
        )
        return HarnessAccountStatus(
            normalized, provider_title, lbl, COLOR_AMBER, view.cli_installed, False
        )

    effective_notice = quota_notice
    if effective_notice is not None and not has_session_keys and not is_remote_view:
        _, profile_generation, _ = active_account_profile_stamp(normalized)
        if normalized in ISOLATED_PROFILE_HARNESSES:
            active_profile = next(
                (p for p in view.profiles if p.profile_id == view.active_profile_id),
                None,
            )
            has_rotated = profile_generation > 0 or any(
                p.exhausted_models for p in view.profiles if p.profile_id != view.active_profile_id
            )
            active_exhausted = active_profile.exhausted_models if active_profile else ()
        else:
            active_profile = None
            has_rotated = profile_generation > 0
            active_exhausted = profile_exhausted_models(normalized, "default")
        if (
            active_profile is not None or normalized not in ISOLATED_PROFILE_HARNESSES
        ) and has_rotated:
            notice_models = effective_notice.models or (None,)
            if not any(
                any(harness_model_matches_quota_key(normalized, m, k) for k, _ in active_exhausted)
                for m in notice_models
            ):
                effective_notice = None

    pool_health = view.pool_health
    has_starved_family = bool(pool_health is not None and pool_health.has_starved_family)
    family_counts_txt = (
        ", ".join(
            f"{fp.family} {fp.healthy_count}/{fp.enabled_count}" for fp in pool_health.family_pools
        )
        if pool_health is not None
        else ""
    )
    if has_session_keys:
        base, _, _ = _format_api_key_badge(
            view.healthy_key_count,
            view.total_key_count,
            is_zh=is_zh,
            remote=is_remote_view,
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
            if pool_health is not None and has_starved_family and not effective_paused:
                counts_txt = (
                    family_counts_txt
                    if len(pool_health.family_pools) >= 2
                    else (f"0/{pool_count} 可用" if is_zh else f"0/{pool_count} active")
                )
                pool_lbl = (
                    f"{pool_count} 号并发，{counts_txt}"
                    if is_zh
                    else f"{pool_count} pooled, {counts_txt}"
                )
            elif (
                pool_health is not None
                and pool_health.cooling_count > 0
                and pool_health.healthy_count > 0
                and not effective_paused
            ):
                counts_txt = (
                    family_counts_txt
                    if len(pool_health.family_pools) >= 2
                    else f"{pool_health.healthy_count}/{pool_count}"
                )
                pool_lbl = (
                    f"{pool_count} 号并发，{counts_txt} 可用已接力"
                    if is_zh
                    else f"{pool_count} pooled, {counts_txt} relaying"
                )
            else:
                pool_lbl = f"{pool_count} 号并发" if is_zh else f"{pool_count} pooled"
            email_suffix = f"（{pool_lbl}）" if is_zh else f" ({pool_lbl})"
        elif display_identity:
            masked = mask_email_short(display_identity, max_len=28)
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
            f" ({mask_email_short(view.identity)}{sep}{tag})"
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
    return HarnessAccountStatus(normalized, provider_title, badge, color, view.cli_installed, True)


async def open_harness_login_pane(
    harness_key: str,
    *,
    mode: LoginLaunchMode,
    is_zh: bool,
    root_session_directory: Path,
) -> tuple[bool, str]:
    """Open an interactive login pane in the active terminal session and return `(launched, message)`."""
    normalized_harness = normalize_budget_harness_key(harness_key)
    badge = display_harness_badge(normalized_harness)
    term_session = active_terminal_session_name(root_session_directory.name)
    workspace_id = os.environ.get("HERDR_WORKSPACE_ID") or None
    pane_label = f"登录 {badge}" if is_zh else f"login-{badge}"
    pane_key = f"forersi.login.{badge}"
    entry_archive = resolve_active_progress_runtime()
    login_env = {"PYTHONPATH": str(entry_archive)} if entry_archive is not None else None
    login_argv = [
        sys.executable,
        "-P",
        "-m",
        "forersi.ui.tui.work_progress.budget.accounts",
        "--harness",
        normalized_harness,
        "--mode",
        mode,
        *(["--zh"] if is_zh else []),
        "--term-session",
        term_session,
        "--pane-key",
        pane_key,
    ]
    with suppress(OSError, subprocess.SubprocessError, ValueError, KeyError):
        for existing in await list_terminal_panes(term_session) or ():
            managed_key = str(existing.get("managed_key") or existing.get("key") or "")
            if managed_key == pane_key or managed_key.startswith(f"{pane_key}."):
                await dispatch_pane_action(
                    term_session, "close", str(existing.get("pane_id") or "")
                )
        pane = await ensure_terminal_pane(
            term_session,
            key=pane_key,
            working_directory=Path(tempfile.gettempdir()),
            workspace_id=workspace_id,
            label=pane_label,
            command=login_argv,
            environment=login_env,
            tokens={
                "forersi_group": "global",
                "forersi_group_order": "0",
                "forersi_member": pane_label,
                "forersi_state": "running",
            },
        )
        await dispatch_pane_action(term_session, "focus", pane["pane_id"])
        notice = (
            f"已打开 {badge} 登录窗格，完成后将自动返回工作进展。"
            if is_zh
            else f"Opened {badge} sign-in pane; returns automatically when done."
        )
        return True, notice
    cli_hint = NATIVE_LOGIN_HINTS[normalized_harness]
    return (
        False,
        f"请在终端运行授权命令：{cli_hint}"
        if is_zh
        else f"Run `{cli_hint}` in a terminal to sign in.",
    )


async def run_login_flow(
    harness_key: str,
    *,
    mode: LoginLaunchMode,
    is_zh: bool,
    term_session: str | None,
    pane_key: str | None,
    provider: str | None = None,
    label: str | None = None,
) -> int:
    """Execute staged or single-instance interactive sign-in and return focus to `Work progress`."""
    harness_name = normalize_budget_harness_key(harness_key)
    badge = display_harness_badge(harness_name)
    clean_provider = (provider or "").strip() or None
    clean_label = (label or "").strip() or None
    target_suffix = f", {clean_label}" if clean_label else ""
    banner = (
        f"── 账号登录 / 添加 ({badge}{target_suffix}) ──\n按 Ctrl+C 可随时取消。\n"
        if is_zh
        else f"── Account Sign-In ({badge}{target_suffix}) ──\nPress Ctrl+C anytime to cancel.\n"
    )
    print(banner, flush=True)
    cancelled = False
    return_code = 1
    try:
        runtime_class = get_agent_runtime_class(harness_name)
        executable = await runtime_class.ensure_installed()

        async def sign_in_with_env(env: dict[str, str]) -> bool:
            if harness_name == "pi" and clean_provider is not None:
                from forersi.agent_runtimes.pi.runtime import PiAgentRuntime

                return await PiAgentRuntime.interactive_sign_in(
                    executable,
                    environment=env,
                    provider=clean_provider,
                    direct_provider_login=True,
                )
            return await runtime_class.interactive_sign_in(executable, environment=env)

        succeeded = await run_isolated_or_default_sign_in(
            harness_name,
            sign_in_with_env,
            force_staged=(mode == "add"),
            custom_label=clean_label,
        )
        return_code = 0 if succeeded else 1
    except (KeyboardInterrupt, SystemExit):
        cancelled = True
        return_code = 130
    finally:
        if not cancelled:
            if term_session and return_code != 0:
                prompt_en = f"\n! Sign-in exited ({return_code}). Press Enter…"
                prompt_zh = f"\n! 登录未完成 (退出码 {return_code})，按回车返回…"
                with suppress(EOFError, KeyboardInterrupt):
                    input(prompt_zh if is_zh else prompt_en)
            elif not term_session:
                status_en = (
                    f"\n! Sign-in exited ({return_code})."
                    if return_code
                    else "\n✓ Sign-in finished."
                )
                status_zh = (
                    f"\n! 登录未完成 (退出码 {return_code})。"
                    if return_code
                    else "\n✓ 已完成登录。"
                )
                print(status_zh if is_zh else status_en, flush=True)
        if term_session:
            with suppress(OSError, subprocess.SubprocessError, ValueError, KeyError):
                panes = await list_terminal_panes(term_session) or ()
                progress_id = next(
                    (
                        str(entry.get("pane_id") or "")
                        for entry in panes
                        if (entry.get("managed_key") or entry.get("key")) == "forersi.work-progress"
                    ),
                    "",
                )
                login_id = next(
                    (
                        str(entry.get("pane_id") or "")
                        for entry in panes
                        if pane_key and (entry.get("managed_key") or entry.get("key")) == pane_key
                    ),
                    "",
                )
                await dispatch_pane_action(term_session, "focus", progress_id)
                await dispatch_pane_action(term_session, "close", login_id)
    return return_code


def mask_email_short(email: str, *, max_len: int = 34) -> str:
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


async def dispatch_pane_action(
    term_session: str, action: Literal["focus", "close"], pane_id: str
) -> None:
    """Invoke `pane.<action>` via Unix socket RPC with CLI fallback."""
    if not pane_id:
        return
    with suppress(OSError, subprocess.CalledProcessError):
        if await call_terminal_rpc(term_session, f"pane.{action}", {"pane_id": pane_id}) is None:
            await run_terminal(["pane", action, pane_id], term_session, capture_output=True)


def _owning_budget_session_dir(session_directory: Path | None) -> Path | None:
    """Normalize `<parent>/subworkflows/<name>` and managed inner runs to their authoritative outer session."""
    if session_directory is None:
        return None
    root_dir = resolve_root_owning_session_dir(session_directory)
    coupled_outer = read_parent_outer_session_dir(root_dir)
    return coupled_outer if coupled_outer is not None else root_dir


def main() -> int:
    """CLI entry point for `python -P -m forersi.ui.tui.work_progress.budget.accounts`."""
    parser = argparse.ArgumentParser(prog="forersi-login-runner")
    parser.add_argument("--harness", required=True)
    parser.add_argument("--mode", choices=("login", "add"), default="login")
    parser.add_argument("--zh", action="store_true")
    parser.add_argument("--term-session", default=None)
    parser.add_argument("--pane-key", default=None)
    parser.add_argument("--provider", default=None)
    parser.add_argument("--label", default=None)
    args = parser.parse_args()
    try:
        return asyncio.run(
            run_login_flow(
                args.harness,
                mode=args.mode,
                is_zh=bool(args.zh),
                term_session=args.term_session,
                pane_key=args.pane_key,
                provider=args.provider,
                label=args.label,
            )
        )
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
