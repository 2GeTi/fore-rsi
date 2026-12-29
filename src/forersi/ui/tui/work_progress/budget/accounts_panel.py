# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Self-contained Section 1 widget for backend accounts, API key drawers, quota workers, and polling."""

from __future__ import annotations

import asyncio
import random
from contextlib import suppress
from time import time
from typing import Literal

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.css.query import NoMatches, WrongType
from textual.message import Message
from textual.timer import Timer
from textual.widgets import Button, Input, Static

from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    ApiKeyProbeError,
    SessionAuthSnapshot,
    active_account_profile_id,
    active_account_profile_stamp,
    apply_account_pool_action,
    describe_session_auth,
    inspect_desktop_agy_account,
    load_account_pool_snapshot,
    probe_and_configure_session_api_keys,
    probe_session_api_key_pool,
    sign_out_active_profile,
)
from forersi.agent_runtimes.quota_monitor import (
    AccountQuota,
    peek_cached_account_quota,
    refresh_account,
)
from forersi.agent_runtimes.usage.summary import TokenUsage
from forersi.ui.tui.work_progress.budget.account_model import (
    HarnessAccountStatus,
    apikey_toggle_action_label,
    bracket_button_label,
    execute_account_action,
    format_session_api_keys_placeholder,
    logout_action_label,
    oauth_mode_action_label,
    owning_budget_session_dir,
    primary_login_action_label,
    render_harness_account_summary,
    switch_session_to_local_oauth,
)
from forersi.ui.tui.work_progress.budget.accounts import (
    AccountActionButton,
    DesktopAgySyncRow,
    SavedProfileRow,
)
from forersi.ui.tui.work_progress.budget.login_runner import open_harness_login_pane
from forersi.ui.tui.work_progress.budget.revision import (
    BudgetSessionSnapshot,
    probe_all_harness_statuses,
    read_remote_pools_mtime_ns,
)
from forersi.ui.tui.work_progress.budget.specs import (
    ALL_HARNESS_KEYS,
    format_account_quota,
    infer_active_harness_model,
)
from forersi.ui.tui.work_progress.i18n import PauseDiagnostic, display_harness_badge
from forersi.ui.tui.work_progress.session.team_snapshot import QuotaNoticeSnapshot

__all__ = ["HarnessAccountsPanel"]

type _HarnessActionKind = Literal["toggle_keys", "use_oauth", "apply_keys", "login", "logout"]


class _HarnessActionButton(Button):
    """Typed per-harness auth action button eliminating prefix-parsed button IDs."""

    def __init__(
        self,
        label: Text,
        *,
        harness_key: str,
        action_kind: _HarnessActionKind,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(label, id=id, classes=classes)
        self.harness_key = harness_key
        self.action_kind = action_kind


class HarnessAccountsPanel(Vertical):
    """Owns Section 1 backend account badges, API key drawers, quota workers, and external polling."""

    class StatusFeedback(Message):
        """Bubble inline warning or error text up to `BudgetHarnessModal`."""

        def __init__(self, *, error: str | None = None, warning: str | None = None) -> None:
            super().__init__()
            self.error = error
            self.warning = warning

    class LoginPaneOpened(Message):
        """Notify `BudgetHarnessModal` to dismiss after opening an interactive login pane."""

        def __init__(self, message: str) -> None:
            super().__init__()
            self.message = message

    def __init__(
        self,
        snapshot: BudgetSessionSnapshot,
        *,
        quota_notices: tuple[QuotaNoticeSnapshot, ...],
        pause_diag: PauseDiagnostic | None,
    ) -> None:
        super().__init__(id="accounts-panel")
        self._snapshot = snapshot
        self._quota_notices = quota_notices
        self._pause_diag = pause_diag
        self.account_pool_mutated = False
        self._narrow = False
        self._expanded_key_harnesses: set[str] = set(snapshot.initial_expanded_key_harnesses)
        self.account_statuses: dict[str, HarnessAccountStatus] = probe_all_harness_statuses(
            snapshot,
            quota_notices=quota_notices,
            pause_diag=pause_diag,
        )
        self._account_quota_stamps: dict[str, tuple[tuple[str, int, int], str]] = (
            {
                hk: (active_account_profile_stamp(hk), self.account_statuses[hk].status_badge)
                for hk in ALL_HARNESS_KEYS
            }
            if snapshot.owns_local_storage
            else {}
        )
        self._desktop_agy_status = (
            inspect_desktop_agy_account() if snapshot.owns_local_storage else None
        )
        self._desktop_agy_fingerprint = (
            self._desktop_agy_status.fingerprint if self._desktop_agy_status is not None else ""
        )
        self._active_quotas: dict[str, AccountQuota] = {}
        self._external_poll_timer: Timer | None = None
        self._remote_poll_timer: Timer | None = None
        self._remote_pools_mtime_ns = (
            read_remote_pools_mtime_ns(snapshot.root_session_directory, snapshot.session_directory)
            if snapshot.is_remote_ssh
            else 0
        )

    @property
    def is_zh(self) -> bool:
        return self._snapshot.is_zh

    def on_mount(self) -> None:
        """Start local cached quota display + jittered external polling, or remote SSH pool sync."""
        if self._snapshot.owns_local_storage:
            self.query_subscription_quota(force=False)
            self._schedule_next_external_poll()
        elif self._snapshot.is_remote_ssh:
            self._sync_snapshot_active_quotas()
            self._remote_poll_timer = self.set_interval(0.5, self._poll_remote_account_pools_delta)

    def on_unmount(self) -> None:
        """Stop active external/remote polling timers and cancel panel-owned workers on unmount."""
        if self._external_poll_timer is not None:
            self._external_poll_timer.stop()
            self._external_poll_timer = None
        if self._remote_poll_timer is not None:
            self._remote_poll_timer.stop()
            self._remote_poll_timer = None
        self.workers.cancel_node(self)

    def compose(self) -> ComposeResult:
        """Render optional remote/offline banner plus all backend account rows and pool cards."""
        snap = self._snapshot
        is_zh = self.is_zh
        if not snap.owns_local_storage:
            remote_note = (
                (
                    f"当前连接计算节点 ({snap.remote_ssh_target})：下方可直接查看并管理各节点并发账号池、主号切换、按节点/按席位分流与模型桶余量；首次浏览器授权登录请在计算节点执行。"
                    if is_zh
                    else f"Connected to compute node ({snap.remote_ssh_target}): view and manage account pools, primary account, per-node/per-seat routing, and model-bucket quotas below; run browser sign-in on the compute node."
                )
                if snap.is_remote_ssh
                else (
                    "当前为跨机或离线回放会话副本，仅展示会话落盘快照，不读取当前机器账号凭据。"
                    if is_zh
                    else "Viewing a relocated or offline session copy; displaying recorded session snapshots without probing local host credentials."
                )
            )
            yield Static(Text(remote_note, style="dim"), id="remote-ssh-account-note")

        for harness_key in ALL_HARNESS_KEYS:
            yield from self._compose_harness_block(harness_key)

    def _session_auth(self, harness_key: str) -> SessionAuthSnapshot:
        owning_dir = (
            owning_budget_session_dir(self._snapshot.session_directory)
            or self._snapshot.session_directory
        )
        return describe_session_auth(harness_key, owning_dir)

    def _compose_harness_block(self, harness_key: str) -> ComposeResult:
        snap = self._snapshot
        is_zh = self.is_zh
        status = self.account_statuses[harness_key]
        supports_sign_out = harness_key in ISOLATED_PROFILE_HARNESSES
        auth_snap = self._session_auth(harness_key) if snap.owns_local_storage else None
        with Container(classes="account-row"):
            with Container(classes="account-identity-row"):
                yield Static(status.provider_title, classes="account-provider")
                yield Static(
                    self._account_status_text(harness_key),
                    id=f"acct-head-{harness_key}",
                    classes="account-status",
                )
            if snap.owns_local_storage and auth_snap is not None:
                logout_spacer = Static(
                    "",
                    id=f"spacer-logout-{harness_key}",
                    classes="logout-spacer",
                )
                logout_spacer.display = (not supports_sign_out) or (not status.signed_in)
                with Horizontal(classes="account-actions-row"):
                    key_active = auth_snap.mode == "api_key"
                    yield _HarnessActionButton(
                        apikey_toggle_action_label(
                            auth_snap,
                            expanded=(harness_key in self._expanded_key_harnesses),
                        ),
                        harness_key=harness_key,
                        action_kind="toggle_keys",
                        id=f"btn-keytoggle-{harness_key}",
                        classes=(
                            "apikey-toggle-btn -key-active" if key_active else "apikey-toggle-btn"
                        ),
                    )
                    yield _HarnessActionButton(
                        primary_login_action_label(
                            harness_key,
                            signed_in=status.signed_in,
                            is_zh=is_zh,
                        ),
                        harness_key=harness_key,
                        action_kind="login",
                        id=f"btn-login-{harness_key}",
                        classes="login-btn",
                    )
                    if supports_sign_out:
                        logout_btn = _HarnessActionButton(
                            logout_action_label(is_zh=is_zh),
                            harness_key=harness_key,
                            action_kind="logout",
                            id=f"btn-logout-{harness_key}",
                            classes="logout-slot",
                        )
                        logout_btn.display = status.signed_in
                        yield logout_btn
                    yield logout_spacer

        if snap.shows_live_pool:
            quota_static = Static(id=f"quota-{harness_key}", classes="account-quota")
            quota_static.display = False
            yield quota_static

        if snap.owns_local_storage and auth_snap is not None:
            auth_row = Container(id=f"auth-row-{harness_key}", classes="harness-auth-row")
            auth_row.display = harness_key in self._expanded_key_harnesses
            with auth_row:
                with Horizontal(classes="harness-auth-head"):
                    yield Static(
                        Text("  会话凭据" if is_zh else "  Auth mode", style="dim"),
                        classes="account-provider",
                    )
                    yield _HarnessActionButton(
                        oauth_mode_action_label(auth_snap, is_zh=is_zh),
                        harness_key=harness_key,
                        action_kind="use_oauth",
                        id=f"btn-use-oauth-{harness_key}",
                        classes="quick-btn",
                    )
                with Horizontal(classes="harness-auth-key-row"):
                    yield Input(
                        value="",
                        password=True,
                        placeholder=format_session_api_keys_placeholder(
                            harness_key,
                            auth_snap,
                            is_zh=is_zh,
                        ),
                        id=f"in-apikeys-{harness_key}",
                        classes="role-input",
                    )
                    yield _HarnessActionButton(
                        bracket_button_label("验活并启用" if is_zh else "Verify & Apply"),
                        harness_key=harness_key,
                        action_kind="apply_keys",
                        id=f"btn-apply-keys-{harness_key}",
                        classes="quick-btn",
                    )
            if harness_key == "antigravity":
                yield DesktopAgySyncRow(
                    is_zh=is_zh,
                    session_directory=snap.session_directory,
                    desktop_status=self._desktop_agy_status,
                )

        if snap.shows_live_pool and harness_key in ISOLATED_PROFILE_HARNESSES:
            desktop_match = (
                self._desktop_agy_status.matched_profile_id
                if (
                    snap.owns_local_storage
                    and harness_key == "antigravity"
                    and self._desktop_agy_status is not None
                    and self._desktop_agy_status.signed_in
                )
                else None
            )
            yield SavedProfileRow(
                harness_key,
                is_zh=is_zh,
                narrow=self._narrow,
                desktop_matched_profile_id=desktop_match,
                session_directory=snap.session_directory,
                remote_ssh=snap.is_remote_ssh,
            )

    def sync_layout(self, *, width: int, is_narrow: bool) -> None:
        """Reflow auth drawers, saved profile cards, account headers, and quota lines."""
        self._narrow = is_narrow
        for auth_row in self.query(".harness-auth-row"):
            auth_row.set_class(0 < width < 94, "-stacked")
        for profile_row in self.query(SavedProfileRow):
            profile_row.narrow = is_narrow
        for harness_key in ALL_HARNESS_KEYS:
            with suppress(NoMatches, WrongType):
                self.query_one(f"#acct-head-{harness_key}", Static).update(
                    self._account_status_text(harness_key, narrow=is_narrow)
                )
        for harness_key, quota in self._active_quotas.items():
            self._render_single_account_quota(harness_key, quota, narrow=is_narrow)

    async def trigger_manual_refresh(self) -> None:
        """Reprobe session API keys and force-refresh account badges and quotas."""
        if self._snapshot.owns_local_storage:
            self.account_pool_mutated = True
            await self._reprobe_active_session_key_pools()
            if not self.is_attached:
                return
            await self.refresh_account_statuses()
            if not self.is_attached:
                return
            self.query_subscription_quota(force=True)
        elif self._snapshot.is_remote_ssh:
            self.account_pool_mutated = True
            await asyncio.to_thread(
                apply_account_pool_action,
                self._snapshot.session_directory,
                {"action": "refresh_quotas"},
                remote_ssh=True,
            )
            if not self.is_attached:
                return
            self.app.notify(
                "正在刷新远端节点账号与额度状态…"
                if self.is_zh
                else "Refreshing remote node account and quota status…",
                timeout=3.5,
                markup=False,
            )

    async def apply_pending_api_keys(self) -> bool:
        """Verify and persist any typed unapplied session API keys before revision save."""
        if not self._snapshot.owns_local_storage:
            return True
        for harness_key in ALL_HARNESS_KEYS:
            with suppress(NoMatches, WrongType):
                raw_keys = self.query_one(f"#in-apikeys-{harness_key}", Input).value.strip()
                if raw_keys and not await self._apply_harness_api_keys_from_input(harness_key):
                    return False
        return True

    @on(SavedProfileRow.PoolCardsVisibilityChanged)
    def _on_pool_cards_visibility_changed(
        self, event: SavedProfileRow.PoolCardsVisibilityChanged
    ) -> None:
        if event.visible:
            with suppress(NoMatches, WrongType):
                self.query_one(f"#quota-{event.harness}", Static).display = False

    @on(Button.Pressed)
    async def _handle_button_pressed(self, event: Button.Pressed) -> None:
        btn = event.button
        if isinstance(btn, _HarnessActionButton):
            event.stop()
            await self._dispatch_harness_action(btn)
        elif isinstance(btn, AccountActionButton):
            event.stop()
            outcome = await execute_account_action(
                btn.account_action,
                session_directory=self._snapshot.session_directory,
                is_zh=self.is_zh,
                owns_local_storage=self._snapshot.owns_local_storage,
                remote_ssh=self._snapshot.is_remote_ssh,
            )
            if outcome is None or not self.is_attached:
                return
            if not outcome.ok:
                if outcome.notice_text:
                    self.post_message(self.StatusFeedback(error=outcome.notice_text))
                return
            await self._finish_account_mutation(
                notice_text=outcome.notice_text,
                refresh_harness=outcome.refresh_harness,
                clear_quota=outcome.clear_quota,
                force_quota=outcome.force_quota,
            )

    async def _dispatch_harness_action(self, btn: _HarnessActionButton) -> None:
        if not self._snapshot.owns_local_storage:
            return
        hk = btn.harness_key
        if btn.action_kind == "toggle_keys":
            self._toggle_harness_key_row(hk)
        elif btn.action_kind == "use_oauth":
            await self._apply_harness_oauth_mode(hk)
        elif btn.action_kind == "apply_keys":
            await self._apply_harness_api_keys_from_input(hk)
        elif btn.action_kind == "login":
            signed_in = self.account_statuses[hk].signed_in
            mode = "add" if (signed_in and hk in ISOLATED_PROFILE_HARNESSES) else "login"
            launched, message = await open_harness_login_pane(
                hk,
                mode=mode,
                is_zh=self.is_zh,
                root_session_directory=self._snapshot.root_session_directory,
            )
            if not self.is_attached:
                return
            if launched:
                self.post_message(self.LoginPaneOpened(message))
            else:
                self.post_message(self.StatusFeedback(error=message))
        elif btn.action_kind == "logout":
            await asyncio.to_thread(sign_out_active_profile, hk)
            if not self.is_attached:
                return
            await self._finish_account_mutation(refresh_harness=hk, clear_quota=True)

    def query_subscription_quota(self, *, force: bool = False) -> None:
        """Refresh quota readings for all installed active and backup profiles."""
        if not self._snapshot.owns_local_storage:
            return
        for idx, harness in enumerate(ALL_HARNESS_KEYS):
            self.query_account_quota(harness, force=force, stagger_index=idx)

    def query_account_quota(self, harness: str, *, force: bool, stagger_index: int = 0) -> None:
        """Launch or replace asynchronous quota workers for `harness`'s active and backup profiles."""
        status = self.account_statuses[harness]
        if not status.cli_installed:
            self.clear_account_quota(harness)
            return
        requested = time() if force else 0.0
        if status.signed_in and self._session_auth(harness).mode != "api_key":
            self.run_worker(
                self._show_account_quota(harness, requested, stagger_index=stagger_index),
                group=f"account-quota-{harness}",
                exclusive=True,
            )
        else:
            self.clear_account_quota(harness)

        if harness in ISOLATED_PROFILE_HARNESSES and force:
            with suppress(NoMatches, WrongType):
                row = self.query_one(f"#profiles-{harness}", SavedProfileRow)
                self.run_worker(
                    row.refresh_quotas(
                        session_directory=self._snapshot.session_directory,
                        root_session_directory=self._snapshot.root_session_directory,
                        requested=requested,
                    ),
                    group=f"backup-quota-{harness}",
                    exclusive=True,
                )

    def clear_account_quota(self, harness: str) -> None:
        """Cancel in-flight active quota checks and hide `#quota-<harness>`."""
        self.workers.cancel_group(self, f"account-quota-{harness}")
        self._active_quotas.pop(harness, None)
        with suppress(NoMatches, WrongType):
            self.query_one(f"#quota-{harness}", Static).display = False

    async def refresh_account_statuses(self) -> None:
        """Refresh account badges, multi-account pools, and seat bindings via `AccountPoolSnapshot`."""
        snap = self._snapshot
        if not snap.shows_live_pool:
            return
        is_zh = self.is_zh
        refreshed = await asyncio.to_thread(
            probe_all_harness_statuses,
            snap,
            quota_notices=self._quota_notices,
            pause_diag=self._pause_diag,
            refresh_stop_reason=True,
        )
        if not self.is_attached:
            return
        for harness_key in ALL_HARNESS_KEYS:
            account_status = refreshed[harness_key]
            self.account_statuses[harness_key] = account_status
            with suppress(NoMatches, WrongType):
                self.query_one(f"#acct-head-{harness_key}", Static).update(
                    self._account_status_text(harness_key)
                )
            if snap.owns_local_storage:
                next_stamp = (
                    active_account_profile_stamp(harness_key),
                    account_status.status_badge,
                )
                if next_stamp != self._account_quota_stamps.get(harness_key):
                    self._account_quota_stamps[harness_key] = next_stamp
                    self.query_account_quota(harness_key, force=False)
                with suppress(NoMatches, WrongType):
                    self.query_one(
                        f"#btn-login-{harness_key}", Button
                    ).label = primary_login_action_label(
                        harness_key,
                        signed_in=account_status.signed_in,
                        is_zh=is_zh,
                    )
                    if harness_key in ISOLATED_PROFILE_HARNESSES:
                        logout_btn = self.query_one(f"#btn-logout-{harness_key}", Button)
                        logout_btn.label = logout_action_label(is_zh=is_zh)
                        logout_btn.display = account_status.signed_in
                        self.query_one(
                            f"#spacer-logout-{harness_key}", Static
                        ).display = not account_status.signed_in

        desktop_matched_id: str | None = None
        if snap.owns_local_storage:
            with suppress(NoMatches, WrongType):
                desktop_status = await self.query_one(DesktopAgySyncRow).reload_desktop_status()
                if not self.is_attached:
                    return
                self._desktop_agy_status = desktop_status
                self._desktop_agy_fingerprint = desktop_status.fingerprint
                if desktop_status.signed_in:
                    desktop_matched_id = desktop_status.matched_profile_id
        for row in self.query(SavedProfileRow):
            if not self.is_attached:
                return
            matched_id = desktop_matched_id if row.harness == "antigravity" else None
            changed = await row.reload_profiles(desktop_matched_profile_id=matched_id)
            if not self.is_attached:
                return
            if changed and snap.owns_local_storage:
                if row.shows_pool_cards:
                    with suppress(NoMatches, WrongType):
                        self.query_one(f"#quota-{row.harness}", Static).display = False
                self.query_account_quota(row.harness, force=False)
        if not snap.owns_local_storage:
            self._sync_snapshot_active_quotas()
            return
        for harness_key in ALL_HARNESS_KEYS:
            with suppress(NoMatches, WrongType):
                auth_snap = self._session_auth(harness_key)
                toggle_btn = self.query_one(f"#btn-keytoggle-{harness_key}", Button)
                toggle_btn.label = apikey_toggle_action_label(
                    auth_snap,
                    expanded=(harness_key in self._expanded_key_harnesses),
                )
                toggle_btn.set_class(auth_snap.mode == "api_key", "-key-active")
                self.query_one(
                    f"#btn-use-oauth-{harness_key}", Button
                ).label = oauth_mode_action_label(auth_snap, is_zh=is_zh)
                self.query_one(
                    f"#in-apikeys-{harness_key}", Input
                ).placeholder = format_session_api_keys_placeholder(
                    harness_key,
                    auth_snap,
                    is_zh=is_zh,
                )

    def _account_status_text(self, harness_key: str, *, narrow: bool | None = None) -> Text:
        return render_harness_account_summary(
            self.account_statuses[harness_key],
            self._snapshot.usage_summary.by_harness.get(harness_key, TokenUsage()),
            narrow=self._narrow if narrow is None else narrow,
        )

    def _pool_row_displays_quotas(self, harness: str) -> bool:
        if harness not in ISOLATED_PROFILE_HARNESSES:
            return False
        with suppress(NoMatches, WrongType):
            return self.query_one(f"#profiles-{harness}", SavedProfileRow).shows_pool_cards
        return False

    def _render_single_account_quota(
        self,
        harness_key: str,
        quota: AccountQuota | None,
        *,
        narrow: bool | None = None,
        fallback_unknown: bool = False,
    ) -> None:
        """Update `#quota-<harness_key>` cleanly unless equal-peer pool cards own quota rendering."""
        with suppress(NoMatches, WrongType):
            label = self.query_one(f"#quota-{harness_key}", Static)
            if self._pool_row_displays_quotas(harness_key):
                label.display = False
                return
            use_narrow = self._narrow if narrow is None else narrow
            text = (
                format_account_quota(quota, is_zh=self.is_zh, narrow=use_narrow)
                if (quota is not None and quota.readings)
                else ""
            )
            if text:
                label.update(Text(text))
                label.display = True
            elif fallback_unknown:
                label.update(Text("额度未知" if self.is_zh else "Quota unknown"))
                label.display = True
            else:
                label.display = False

    def _sync_snapshot_active_quotas(self) -> None:
        snap = load_account_pool_snapshot(
            self._snapshot.session_directory,
            remote_ssh=self._snapshot.is_remote_ssh,
            remote_ssh_target=self._snapshot.remote_ssh_target,
            owns_local_storage=self._snapshot.owns_local_storage,
        )
        for harness_key in ALL_HARNESS_KEYS:
            view = snap.harnesses.get(harness_key)
            quota_obj = view.active_quota if view is not None else None
            if quota_obj is not None and quota_obj.readings:
                self._active_quotas[harness_key] = quota_obj
            else:
                self._active_quotas.pop(harness_key, None)
            self._render_single_account_quota(harness_key, quota_obj)

    async def _poll_remote_account_pools_delta(self) -> None:
        if not self.is_attached or not self._snapshot.is_remote_ssh:
            if self._remote_poll_timer is not None:
                self._remote_poll_timer.stop()
                self._remote_poll_timer = None
            return
        next_mtime = read_remote_pools_mtime_ns(
            self._snapshot.root_session_directory,
            self._snapshot.session_directory,
        )
        if next_mtime and next_mtime != self._remote_pools_mtime_ns:
            self._remote_pools_mtime_ns = next_mtime
            await self.refresh_account_statuses()

    def _schedule_next_external_poll(self) -> None:
        if self.is_attached and self._snapshot.owns_local_storage:
            self._external_poll_timer = self.set_timer(
                random.uniform(6.0, 10.0),
                self._on_external_poll_tick,
            )

    async def _on_external_poll_tick(self) -> None:
        self._external_poll_timer = None
        if not self.is_attached or not self._snapshot.owns_local_storage:
            return
        try:
            await self._poll_external_account_changes()
        finally:
            if self.is_attached and self._snapshot.owns_local_storage:
                self._schedule_next_external_poll()

    async def _poll_external_account_changes(self) -> None:
        if not self.is_attached or not self._snapshot.owns_local_storage:
            return
        cli_changed = any(
            active_account_profile_stamp(hk) != self._account_quota_stamps.get(hk, (None, ""))[0]
            for hk in ALL_HARNESS_KEYS
        )
        desktop_status = await asyncio.to_thread(inspect_desktop_agy_account)
        if not self.is_attached:
            return
        desktop_changed = desktop_status.fingerprint != self._desktop_agy_fingerprint
        if cli_changed or desktop_changed:
            self._desktop_agy_status = desktop_status
            self._desktop_agy_fingerprint = desktop_status.fingerprint
            await self.refresh_account_statuses()

    async def _show_account_quota(
        self, harness: str, requested: float, *, stagger_index: int = 0
    ) -> None:
        try:
            label = self.query_one(f"#quota-{harness}", Static)
        except (NoMatches, WrongType):
            return
        profile_id = (
            active_account_profile_id(harness) if harness in ISOLATED_PROFILE_HARNESSES else None
        )
        cached = await asyncio.to_thread(peek_cached_account_quota, harness, profile_id=profile_id)
        if not self.is_attached:
            return
        if cached is not None and cached.readings:
            self._active_quotas[harness] = cached
            if profile_id is not None:
                with suppress(NoMatches, WrongType):
                    self.query_one(f"#profiles-{harness}", SavedProfileRow).update_profile_quota(
                        profile_id, cached
                    )
        self._render_single_account_quota(harness, cached)

        def checking() -> None:
            if not self.is_attached:
                return
            if profile_id is not None and self._pool_row_displays_quotas(harness):
                with suppress(NoMatches, WrongType):
                    self.query_one(f"#profiles-{harness}", SavedProfileRow).mark_profile_checking(
                        profile_id
                    )
                label.display = False
                return
            if not label.display:
                label.update("正在查询额度…" if self.is_zh else "Checking quota…")
                label.display = True

        if requested <= 0.0 and (cached is None or (time() - cached.checked) >= 240.0):
            await asyncio.sleep(
                stagger_index * random.uniform(0.45, 0.90) + random.uniform(0.15, 0.65)
            )
        elif requested > 0.0 and stagger_index > 0:
            await asyncio.sleep(stagger_index * random.uniform(0.35, 0.75))
        if not self.is_attached:
            return

        try:
            quota = await refresh_account(
                self._snapshot.session_directory,
                harness,
                profile_id=profile_id,
                root_session_directory=self._snapshot.root_session_directory,
                requested=requested,
                on_checking=checking,
            )
            if not self.is_attached:
                return
            if quota is None:
                if self._pool_row_displays_quotas(harness) or not label.display:
                    label.display = False
                return
            if quota.readings:
                self._active_quotas[harness] = quota
            else:
                self._active_quotas.pop(harness, None)
            if profile_id is not None:
                with suppress(NoMatches, WrongType):
                    self.query_one(f"#profiles-{harness}", SavedProfileRow).update_profile_quota(
                        profile_id, quota
                    )
            self._render_single_account_quota(harness, quota, fallback_unknown=True)
        except (OSError, ValueError, OverflowError):
            if not self.is_attached:
                return
            self._active_quotas.pop(harness, None)
            self._render_single_account_quota(harness, None, fallback_unknown=True)

    async def _finish_account_mutation(
        self,
        *,
        notice_text: str = "",
        refresh_harness: str | None = None,
        clear_quota: bool = False,
        force_quota: bool = False,
    ) -> None:
        self.account_pool_mutated = True
        self.post_message(self.StatusFeedback(error=""))
        if self._snapshot.owns_local_storage:
            if clear_quota and refresh_harness:
                self.clear_account_quota(refresh_harness)
            await self.refresh_account_statuses()
            if not self.is_attached:
                return
            if refresh_harness:
                self.query_account_quota(refresh_harness, force=force_quota)
        if notice_text and self.is_attached:
            self.app.notify(notice_text, timeout=4.0, markup=False)

    def _toggle_harness_key_row(self, harness_key: str) -> None:
        if harness_key in self._expanded_key_harnesses:
            self._expanded_key_harnesses.discard(harness_key)
        else:
            self._expanded_key_harnesses.add(harness_key)
        expanded = harness_key in self._expanded_key_harnesses
        with suppress(NoMatches, WrongType):
            row = self.query_one(f"#auth-row-{harness_key}", Container)
            row.display = expanded
            row.set_class(0 < self.screen.size.width < 94, "-stacked")
            toggle_btn = self.query_one(f"#btn-keytoggle-{harness_key}", Button)
            toggle_btn.label = apikey_toggle_action_label(
                self._session_auth(harness_key),
                expanded=expanded,
            )
            if expanded:
                self.query_one(f"#in-apikeys-{harness_key}", Input).focus()

    async def _reprobe_active_session_key_pools(self) -> None:
        snap = self._snapshot
        active_harnesses = [
            hk for hk in ALL_HARNESS_KEYS if self._session_auth(hk).mode == "api_key"
        ]
        if not active_harnesses:
            return
        self.post_message(
            self.StatusFeedback(
                warning="正在核验会话 API Key 可用性…"
                if self.is_zh
                else "Verifying session API keys…"
            )
        )
        reports = await asyncio.gather(
            *(
                probe_session_api_key_pool(
                    hk,
                    snap.session_directory,
                    default_model=infer_active_harness_model(
                        snap.latest_revision,
                        hk,
                        default_harness=snap.default_harness,
                    ),
                    use_cache=False,
                )
                for hk in active_harnesses
            )
        )
        if not self.is_attached:
            return
        notices = [
            report.format_quarantine_notice(is_zh=self.is_zh)
            for report in reports
            if report.quarantined_verdicts
        ]
        self.post_message(self.StatusFeedback(warning="；".join(notices) if notices else ""))

    async def _apply_harness_oauth_mode(self, harness_key: str) -> None:
        try:
            await asyncio.to_thread(
                switch_session_to_local_oauth,
                harness_key,
                self._snapshot.session_directory,
            )
        except OSError as exc:
            if self.is_attached:
                self.post_message(self.StatusFeedback(error=str(exc)))
            return
        if not self.is_attached:
            return
        self.post_message(self.StatusFeedback(warning=""))
        with suppress(NoMatches, WrongType):
            self.query_one(f"#in-apikeys-{harness_key}", Input).value = ""
        badge = display_harness_badge(harness_key)
        notice_text = (
            f"已切换 {badge} 为本机 OAuth / 账号模式（运行中成员下一轮热生效）"
            if self.is_zh
            else f"Switched {badge} to local OAuth / account mode (live on next turn)"
        )
        await self._finish_account_mutation(
            notice_text=notice_text,
            refresh_harness=harness_key,
            clear_quota=True,
            force_quota=True,
        )

    async def _apply_harness_api_keys_from_input(self, harness_key: str) -> bool:
        snap = self._snapshot
        input_widget = self.query_one(f"#in-apikeys-{harness_key}", Input)
        apply_btn = self.query_one(f"#btn-apply-keys-{harness_key}", Button)
        raw_value = input_widget.value.strip()
        if not raw_value:
            self.post_message(
                self.StatusFeedback(
                    error="请先填入至少 1 把 API Key。"
                    if self.is_zh
                    else "Enter at least one API key first."
                )
            )
            return False

        self.post_message(
            self.StatusFeedback(
                error="",
                warning="正在并发执行 1-Token 生成验活…"
                if self.is_zh
                else "Verifying 1-token generation…",
            )
        )
        apply_btn.disabled = True
        try:
            report = await probe_and_configure_session_api_keys(
                harness_key,
                snap.session_directory,
                raw_value,
                default_model=infer_active_harness_model(
                    snap.latest_revision,
                    harness_key,
                    default_harness=snap.default_harness,
                ),
                is_zh=self.is_zh,
            )
        except ApiKeyProbeError as exc:
            if self.is_attached:
                self.post_message(
                    self.StatusFeedback(
                        error=exc.report.format_failure_summary(is_zh=self.is_zh),
                        warning="",
                    )
                )
            return False
        except (ValueError, OSError) as exc:
            if self.is_attached:
                self.post_message(self.StatusFeedback(error=str(exc), warning=""))
            return False
        finally:
            if self.is_attached:
                apply_btn.disabled = False

        if not self.is_attached:
            return False
        input_widget.value = ""
        self.account_pool_mutated = True
        quarantine_notice = report.format_quarantine_notice(is_zh=self.is_zh)
        self.post_message(self.StatusFeedback(warning=quarantine_notice))
        self.clear_account_quota(harness_key)
        await self.refresh_account_statuses()
        if not self.is_attached:
            return True
        badge = display_harness_badge(harness_key)
        count = len(report.healthy_entries)
        notice_text = quarantine_notice or (
            (
                f"已通过 1-Token 验活并启用 {count} 把 {badge} API Key 按槽位分流（下一轮热生效）"
                if count > 1
                else f"已通过 1-Token 验活并启用 {badge} API Key（下一轮热生效）"
            )
            if self.is_zh
            else (
                f"Verified & applied {count} slot-pinned {badge} API keys (live on next turn)"
                if count > 1
                else f"Verified & applied {badge} API key (live on next turn)"
            )
        )
        self.app.notify(notice_text, timeout=4.5, markup=False)
        return True
