# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Textual 8 compound widgets for Desktop Antigravity sync, account pool cards, and seat routing."""

from __future__ import annotations

import asyncio
import random
from collections import Counter
from contextlib import suppress
from pathlib import Path

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.css.query import NoMatches, WrongType
from textual.message import Message
from textual.reactive import reactive
from textual.widgets import Button, Static

from forersi.agent_runtimes.account_profiles import (
    DesktopAgyAccountStatus,
    SavedAccountProfile,
    SeatAccountBinding,
    describe_session_auth,
    describe_session_oauth_pool,
    inspect_desktop_agy_account,
    list_account_profiles,
    load_account_pool_snapshot,
)
from forersi.agent_runtimes.quota_monitor import AccountQuota, refresh_account
from forersi.ui.tui.work_progress.budget.account_model import (
    AccountAction,
    ActivateProfileAction,
    AssignSeatAccountAction,
    ClearSeatAssignmentsAction,
    DeleteProfileAction,
    DesktopAgyImportAction,
    ToggleProfilePoolAction,
    bracket_button_label,
    group_seats_by_profile,
    next_cycled_seat_profile_id,
    order_pool_display_profiles,
    owning_budget_session_dir,
    render_profile_identity,
    render_seat_identity,
    render_seat_target,
)
from forersi.ui.tui.work_progress.budget.specs import format_backup_profile_quota
from forersi.ui.tui.work_progress.i18n import COLOR_SKY

__all__ = [
    "AccountActionButton",
    "DesktopAgySyncRow",
    "SavedProfileRow",
]


class AccountActionButton(Button):
    """Typed action button carrying an immutable `AccountAction` payload instead of widget IDs."""

    def __init__(
        self,
        label: Text,
        *,
        account_action: AccountAction,
        classes: str = "quick-btn",
        disabled: bool = False,
    ) -> None:
        super().__init__(label, classes=classes, disabled=disabled)
        self.account_action = account_action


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
        self.session_directory = owning_budget_session_dir(session_directory) or session_directory
        self.desktop_status, self._api_key_mode, self._in_session_pool = (
            _inspect_desktop_row_state(self.session_directory, desktop_status=desktop_status)
        )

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
                yield AccountActionButton(
                    _desktop_action_label(
                        activate=False, already_saved=already_saved, is_zh=self.is_zh
                    ),
                    account_action=DesktopAgyImportAction(
                        activate=False, already_saved=already_saved, add_to_pool=True
                    ),
                )
            if not self.desktop_status.is_active_in_cli or self._api_key_mode:
                yield AccountActionButton(
                    _desktop_action_label(
                        activate=True, already_saved=already_saved, is_zh=self.is_zh
                    ),
                    account_action=DesktopAgyImportAction(
                        activate=True, already_saved=already_saved, add_to_pool=True
                    ),
                )

    async def reload_desktop_status(self) -> DesktopAgyAccountStatus:
        """Re-inspect `antigravity-oauth-token-unified` off-thread and recompose only on change."""
        next_status, next_api_mode, next_in_pool = await asyncio.to_thread(
            _inspect_desktop_row_state, self.session_directory
        )
        if not self.is_attached:
            return next_status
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

    class PoolCardsVisibilityChanged(Message):
        """Notify `HarnessAccountsPanel` when equal-peer pool cards take over quota rendering."""

        def __init__(self, harness: str, visible: bool) -> None:
            super().__init__()
            self.harness = harness
            self.visible = visible

    DEFAULT_CSS = """
    SavedProfileRow {
        layout: vertical;
        height: auto;
        margin-bottom: 1;

        .backup-section-head { layout: horizontal; height: auto; align-vertical: middle; }
        .seat-section-head {
            layout: horizontal;
            height: auto;
            margin-top: 1;
            align-vertical: middle;
        }
        .backup-section-label, .seat-section-label {
            width: 1fr;
            height: auto;
            text-wrap: wrap;
            color: $text-muted;
        }
        .backup-profile-card { layout: vertical; height: auto; padding-left: 2; }
        .backup-profile-head { layout: horizontal; height: auto; align-vertical: top; }
        .backup-profile-identity {
            width: 1fr;
            min-width: 0;
            height: auto;
            text-wrap: wrap;
            content-align: left top;
        }
        .backup-profile-actions, .seat-assign-actions {
            width: auto;
            height: 1;
            align-vertical: middle;
        }
        .backup-profile-quota { height: auto; padding-left: 2; margin-bottom: 1; }
        .seat-assign-row {
            layout: horizontal;
            height: auto;
            padding-left: 2;
            align-vertical: top;
        }
        .seat-assign-name { width: 38; min-width: 0; height: auto; text-wrap: wrap; }
        .seat-assign-target { width: 1fr; min-width: 0; height: auto; text-wrap: wrap; }

        &.-narrow {
            .backup-section-head, .seat-section-head, .backup-profile-head, .seat-assign-row {
                layout: vertical;
                height: auto;
                align-vertical: top;
            }
            .backup-section-label, .seat-section-label,
            .backup-profile-identity, .seat-assign-name, .seat-assign-target {
                width: 100%;
                height: auto;
                text-wrap: wrap;
            }
            .seat-section-head > Button { margin-left: 0; }
            .backup-profile-card, .backup-profile-quota { padding-left: 1; }
            .backup-profile-actions { width: 100%; height: 1; padding-left: 0; }
            .seat-assign-row { padding-left: 1; margin-bottom: 1; }
            .seat-assign-target { padding-left: 1; }
            .seat-assign-actions { width: 100%; height: 1; padding-left: 1; }
            .backup-profile-actions > Button, .seat-assign-actions > Button {
                margin-left: 0;
                margin-right: 1;
            }
        }
    }
    """

    narrow: reactive[bool] = reactive(False, init=False)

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
        self.set_reactive(SavedProfileRow.narrow, narrow)
        self.set_class(narrow, "-narrow")
        self.desktop_matched_profile_id = desktop_matched_profile_id
        self.session_directory = owning_budget_session_dir(session_directory)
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

    def on_unmount(self) -> None:
        """Cancel in-flight hydration workers owned by this row when it detaches."""
        self.workers.cancel_node(self)

    @work(exclusive=True)
    async def _hydrate_initial_profiles(self) -> None:
        """Populate profile cards asynchronously without blocking `BudgetHarnessModal.__init__`."""
        await self.reload_profiles(desktop_matched_profile_id=self.desktop_matched_profile_id)

    def watch_narrow(self, narrow: bool) -> None:
        """Reflow identity wrapping, quota windows, and seat assignment rows across breakpoints."""
        self.set_class(narrow, "-narrow")
        if not self.is_attached:
            return
        for profile in self.display_profiles:
            self._refresh_card_widgets(profile)
        self._refresh_seat_widgets()

    @property
    def display_profiles(self) -> tuple[SavedAccountProfile, ...]:
        """Order all concurrent accounts as equal peers (CLI primary first, then sibling profiles)."""
        return order_pool_display_profiles(self.profiles)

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
            in_pool = profile.profile_id in self.enabled_profile_ids
            with Vertical(classes="backup-profile-card"):
                with Container(classes="backup-profile-head"):
                    yield Static(
                        self._profile_identity_text(profile),
                        id=f"bkp-head-{self.harness}-{idx}",
                        classes="backup-profile-identity",
                    )
                    with Horizontal(classes="backup-profile-actions"):
                        if self.session_directory is not None and not self._api_key_mode:
                            pool_raw = (
                                ("✓ 并发池" if in_pool else "+ 入池")
                                if self.is_zh
                                else ("✓ In pool" if in_pool else "+ Pool")
                            )
                            yield AccountActionButton(
                                bracket_button_label(pool_raw),
                                account_action=ToggleProfilePoolAction(
                                    profile=profile, enable=not in_pool
                                ),
                            )
                        if not profile.is_active:
                            yield AccountActionButton(
                                bracket_button_label("⇄ 切换" if self.is_zh else "⇄ Switch"),
                                account_action=ActivateProfileAction(profile=profile),
                            )
                            if profile.profile_id != "default" and not self.remote_ssh:
                                yield AccountActionButton(
                                    Text("[×]"),
                                    account_action=DeleteProfileAction(profile=profile),
                                    classes="step-btn",
                                )
                yield Static(
                    self._profile_quota_text(profile),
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
                yield AccountActionButton(
                    bracket_button_label("全部恢复自动分流" if self.is_zh else "Reset all to Auto"),
                    account_action=ClearSeatAssignmentsAction(harness=self.harness),
                    disabled=not any_pinned,
                )
            base_counts = Counter(s.base_agent for s in self.seat_bindings)
            peer_labels = tuple(p.label for p in ordered)
            for seat_idx, seat in enumerate(self.seat_bindings):
                with Container(classes="seat-assign-row"):
                    yield Static(
                        self._seat_identity_text(
                            seat, qualify_scope=(base_counts[seat.base_agent] > 1)
                        ),
                        id=f"seat-name-{self.harness}-{seat_idx}",
                        classes="seat-assign-name",
                    )
                    yield Static(
                        self._seat_target_text(seat, peer_labels=peer_labels),
                        id=f"seat-target-{self.harness}-{seat_idx}",
                        classes="seat-assign-target",
                    )
                    with Horizontal(classes="seat-assign-actions"):
                        yield AccountActionButton(
                            bracket_button_label("⇄ 换号" if self.is_zh else "⇄ Account"),
                            account_action=AssignSeatAccountAction(
                                seat=seat,
                                target_profile_id=next_cycled_seat_profile_id(seat, ordered),
                                per_node_scope=multi_node,
                            ),
                        )
                        if seat.assignment_mode == "pinned":
                            yield AccountActionButton(
                                bracket_button_label("自动" if self.is_zh else "Auto"),
                                account_action=AssignSeatAccountAction(
                                    seat=seat,
                                    target_profile_id=None,
                                    per_node_scope=multi_node,
                                ),
                            )

    async def refresh_quotas(
        self,
        *,
        session_directory: Path,
        root_session_directory: Path,
        requested: float,
    ) -> None:
        """Lazily display cached pool quotas, or stagger live refreshes sequentially on explicit request."""
        targets = list(self.display_profiles)
        if not targets or not self.is_attached:
            return
        if requested <= 0.0:
            snap = await asyncio.to_thread(
                load_account_pool_snapshot,
                session_directory,
                remote_ssh=self.remote_ssh,
                target_harness=self.harness,
            )
            if not self.is_attached:
                return
            view = snap.harnesses.get(self.harness)
            if view is not None:
                for pid, cached in view.quotas_by_profile.items():
                    self.update_profile_quota(pid, cached)
            return

        for idx, profile in enumerate(targets):
            if idx > 0 or not profile.is_active:
                await asyncio.sleep(random.uniform(0.65, 1.65))
            if not self.is_attached:
                return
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
            if not self.is_attached:
                return
            latest_profiles = await asyncio.to_thread(list_account_profiles, self.harness)
            if not self.is_attached:
                return
            refreshed = next(
                (item for item in latest_profiles if item.profile_id == profile_id),
                None,
            )
            self.update_profile_quota(profile_id, quota, refreshed_profile=refreshed)

    def mark_profile_checking(self, profile_id: str) -> None:
        """Display `Checking quota…` only when `profile_id` has no prior cached reading on disk."""
        if not self.is_attached:
            return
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
        if not self.is_attached:
            return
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
        if not self.is_attached:
            return False
        view = snap.harnesses[self.harness]
        profiles = view.profiles
        next_enabled = set(view.enabled_profile_ids)
        next_api_mode = view.auth_mode == "api_key"
        next_bindings = view.seat_bindings
        next_seats = group_seats_by_profile(next_bindings)
        for pid, cached in view.quotas_by_profile.items():
            if cached is not None or pid not in self.quotas_by_profile:
                self.quotas_by_profile[pid] = cached

        previously_showing_pool = self.shows_pool_cards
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

        if self.shows_pool_cards != previously_showing_pool or self.shows_pool_cards:
            self.post_message(self.PoolCardsVisibilityChanged(self.harness, self.shows_pool_cards))

        if membership_changed:
            await self.recompose()
            return True
        if desktop_changed or exhaustion_changed:
            for profile in self.display_profiles:
                self._refresh_card_widgets(profile)
            self._refresh_seat_widgets()
        return False

    def _find_profile(self, profile_id: str) -> SavedAccountProfile | None:
        return next((item for item in self.profiles if item.profile_id == profile_id), None)

    def _profile_identity_text(self, profile: SavedAccountProfile) -> Text:
        return render_profile_identity(
            profile,
            enabled_profile_ids=self.enabled_profile_ids,
            desktop_matched_profile_id=self.desktop_matched_profile_id,
            seats_by_profile=self.seats_by_profile,
            is_zh=self.is_zh,
        )

    def _profile_quota_text(self, profile: SavedAccountProfile) -> Text:
        quota = self.quotas_by_profile.get(profile.profile_id)
        checking = profile.profile_id in self.checking_profiles and quota is None
        return format_backup_profile_quota(
            profile,
            quota,
            is_zh=self.is_zh,
            narrow=self.narrow,
            checking=checking,
        )

    def _seat_identity_text(self, seat: SeatAccountBinding, *, qualify_scope: bool) -> Text:
        return render_seat_identity(
            seat,
            fallback_node_label=self.node_label,
            qualify_scope=qualify_scope,
            is_zh=self.is_zh,
        )

    def _seat_target_text(
        self, seat: SeatAccountBinding, *, peer_labels: tuple[str, ...]
    ) -> Text:
        return render_seat_target(
            seat,
            harness=self.harness,
            profiles=self.profiles,
            quotas_by_profile=self.quotas_by_profile,
            peer_labels=peer_labels,
            narrow=self.narrow,
            is_zh=self.is_zh,
        )

    def _refresh_card_widgets(self, profile: SavedAccountProfile) -> None:
        """Update `#bkp-head-*` and `#bkp-quota-*` widgets for `profile` in place."""
        idx = self._index_by_profile_id.get(profile.profile_id)
        if idx is None:
            return
        with suppress(NoMatches, WrongType):
            self.query_one(f"#bkp-head-{self.harness}-{idx}", Static).update(
                self._profile_identity_text(profile)
            )
        with suppress(NoMatches, WrongType):
            self.query_one(f"#bkp-quota-{self.harness}-{idx}", Static).update(
                self._profile_quota_text(profile)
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
                    self._seat_identity_text(
                        seat, qualify_scope=(base_counts[seat.base_agent] > 1)
                    )
                )
            with suppress(NoMatches, WrongType):
                self.query_one(f"#seat-target-{self.harness}-{seat_idx}", Static).update(
                    self._seat_target_text(seat, peer_labels=peer_labels)
                )


def _inspect_desktop_row_state(
    session_directory: Path,
    *,
    desktop_status: DesktopAgyAccountStatus | None = None,
) -> tuple[DesktopAgyAccountStatus, bool, bool]:
    """Read Desktop `Antigravity.app` sign-in, session API-key mode, and pool membership together."""
    status = inspect_desktop_agy_account() if desktop_status is None else desktop_status
    api_key_mode = describe_session_auth("antigravity", session_directory).mode == "api_key"
    in_pool = False
    if status.signed_in and status.matched_profile_id is not None:
        pool = describe_session_oauth_pool("antigravity", session_directory)
        in_pool = any(p.profile_id == status.matched_profile_id for p in pool.enabled_profiles)
    return status, api_key_mode, in_pool


def _desktop_action_label(*, activate: bool, already_saved: bool, is_zh: bool) -> Text:
    if already_saved and not activate:
        raw = "+ 加入并发池" if is_zh else "+ Add to pool"
    elif already_saved:
        raw = "⇄ 切到桌面号" if is_zh else "⇄ Use Desktop"
    elif activate:
        raw = "⇄ 收录并设为主号" if is_zh else "⇄ Set primary"
    else:
        raw = "+ 收录并入并发池" if is_zh else "+ Add to pool"
    return bracket_button_label(raw)
