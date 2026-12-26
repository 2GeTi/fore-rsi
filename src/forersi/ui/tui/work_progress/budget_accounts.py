# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Account status probing, multi-account profile widgets, and interactive sign-in pane runner."""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import subprocess
import sys
import tempfile
from contextlib import suppress
from dataclasses import dataclass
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
    activate_account_profile,
    active_account_profile_stamp,
    clear_session_auth_override,
    configure_session_oauth_mode,
    delete_account_profile,
    describe_session_auth,
    has_explicit_env_credentials,
    import_desktop_agy_account,
    inspect_desktop_agy_account,
    inspect_local_harness_account,
    list_account_profiles,
    models_match_quota_key,
    profile_exhausted_models,
    read_json_dict,
)
from forersi.agent_runtimes.authentication import run_isolated_or_default_sign_in
from forersi.agent_runtimes.quota_monitor import (
    AccountQuota,
    peek_cached_account_quota,
    refresh_account,
)
from forersi.agent_runtimes.session_profiles import (
    describe_session_oauth_pool,
    set_session_profile_enabled,
)
from forersi.agent_runtimes.usage import TokenUsage, format_token_count, format_usd
from forersi.config import WorkflowConfig
from forersi.ui.tui.tui_runner import active_terminal_session_name
from forersi.utils.terminal import (
    call_terminal_rpc,
    ensure_terminal_pane,
    list_terminal_panes,
    run_terminal,
)
from forersi.workflow_runtimes.oversight_spend import (
    find_managed_inner_directories,
    read_parent_outer_session_dir,
)
from forersi.workflow_runtimes.quota_recovery import (
    infer_paused_session_harnesses,
    inspect_paused_session_quota_state,
    is_parent_controlled_sidecar_stop_reason,
)
from forersi.workflow_runtimes.subworkflows import (
    resolve_root_owning_session_dir,
    subworkflows_directory,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key

from .budget_specs import format_backup_profile_quota
from .i18n import COLOR_AMBER, COLOR_GREEN, COLOR_SKY, PauseDiagnostic, display_harness_badge
from .team_snapshot import QuotaNoticeSnapshot
from .work_progress_runtime import resolve_active_progress_runtime

__all__ = [
    "DesktopAgyActionButton",
    "DesktopAgySyncRow",
    "HarnessAccountStatus",
    "SavedProfileButton",
    "SavedProfileDeleteButton",
    "SavedProfilePoolToggleButton",
    "SavedProfileRow",
    "apikey_toggle_action_label",
    "bracket_button_label",
    "execute_desktop_agy_import",
    "execute_saved_profile_delete",
    "execute_saved_profile_pool_toggle",
    "execute_saved_profile_switch",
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


class SavedProfileButton(Button):
    """One-click profile switch action keeping `SavedAccountProfile` separate from widget IDs."""

    def __init__(self, profile: SavedAccountProfile, *, is_zh: bool = False) -> None:
        label = bracket_button_label("⇄ 切换" if is_zh else "⇄ Switch")
        super().__init__(label, classes="quick-btn")
        self.profile = profile


class SavedProfileDeleteButton(Button):
    """Compact `[×]` delete button for removing an isolated non-default profile directory."""

    def __init__(self, profile: SavedAccountProfile) -> None:
        super().__init__(Text("[×]"), classes="step-btn")
        self.profile = profile


class SavedProfilePoolToggleButton(Button):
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


class DesktopAgyActionButton(Button):
    """One-click Desktop `Antigravity.app` account import or switch action button."""

    def __init__(self, *, activate: bool, already_saved: bool, is_zh: bool) -> None:
        if already_saved:
            raw = "⇄ 切到桌面号" if is_zh else "⇄ Use Desktop"
        elif activate:
            raw = "⇄ 收录并切换" if is_zh else "⇄ Import & switch"
        else:
            raw = "+ 收录备选" if is_zh else "+ Save backup"
        super().__init__(bracket_button_label(raw), classes="quick-btn")
        self.activate = activate
        self.already_saved = already_saved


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

    def should_show(self) -> bool:
        """Show only when Desktop `Antigravity.app` holds a valid account not active in CLI `agy`."""
        return self.desktop_status.signed_in and (
            not self.desktop_status.is_active_in_cli or self._api_key_mode
        )

    def compose(self) -> ComposeResult:
        """Render the Desktop `Antigravity.app` email and one-click import/switch action(s)."""
        visible = self.should_show()
        self.display = visible
        if not visible:
            return
        already_saved = self.desktop_status.matched_profile_id is not None
        status_line = Text(no_wrap=True, overflow="ellipsis")
        status_line.append(self.desktop_status.identity, style=f"bold {COLOR_SKY}")
        note = (
            (" (已在备选池)" if already_saved else " (未收录)")
            if self.is_zh
            else (" (in backup pool)" if already_saved else " (not saved)")
        )
        status_line.append(note, style="dim")

        with Container(classes="account-identity-row"):
            yield Static(
                Text("  桌面当前号" if self.is_zh else "  Desktop app", style="dim"),
                classes="account-provider",
            )
            yield Static(status_line, classes="account-status")
        with Horizontal(classes="account-actions-row"):
            if not already_saved:
                yield DesktopAgyActionButton(
                    activate=False,
                    already_saved=False,
                    is_zh=self.is_zh,
                )
            yield DesktopAgyActionButton(
                activate=True,
                already_saved=already_saved,
                is_zh=self.is_zh,
            )

    async def reload_desktop_status(self) -> DesktopAgyAccountStatus:
        """Re-inspect `antigravity-oauth-token-unified` off-thread and recompose only on change."""
        next_status = await asyncio.to_thread(inspect_desktop_agy_account)
        next_api_mode = (
            await asyncio.to_thread(describe_session_auth, "antigravity", self.session_directory)
        ).mode == "api_key"
        if next_status != self.desktop_status or next_api_mode != self._api_key_mode:
            self.desktop_status = next_status
            self._api_key_mode = next_api_mode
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
        }
        &.-narrow {
            .backup-section-head {
                layout: vertical;
                height: auto;
                align-vertical: top;
            }
            .backup-section-label {
                width: 100%;
                height: auto;
                text-wrap: wrap;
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
            }
            .backup-profile-quota {
                padding-left: 1;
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
    ) -> None:
        super().__init__(id=f"profiles-{harness}", classes="profile-row")
        self.harness = harness
        self.is_zh = is_zh
        self.narrow = narrow
        self.set_class(narrow, "-narrow")
        self.desktop_matched_profile_id = desktop_matched_profile_id
        self.session_directory = _owning_budget_session_dir(session_directory)
        self.profiles: tuple[SavedAccountProfile, ...] = ()
        self.enabled_profile_ids: set[str] = set()
        self.seats_by_profile: dict[str, tuple[str, ...]] = {}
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

    def _resolve_enabled_ids(self) -> set[str]:
        """Return currently enabled `profile_id`s for `self.session_directory`."""
        pool = describe_session_oauth_pool(self.harness, self.session_directory)
        return {p.profile_id for p in pool.enabled_profiles}

    def _read_bound_seats_by_profile(self) -> dict[str, tuple[str, ...]]:
        """Map `profile_id -> (agent_name, ...)` across outer, managed inner, and sidecar seats."""
        if self.session_directory is None:
            return {}
        by_pid: dict[str, list[str]] = {}
        saw_member_states = False
        state_dirs: list[Path] = []
        seen_state_dirs: set[Path] = set()

        def _append_session_and_active_sidecars(root_dir: Path) -> None:
            resolved_root = root_dir.resolve()
            if resolved_root in seen_state_dirs or not resolved_root.is_dir():
                return
            seen_state_dirs.add(resolved_root)
            state_dirs.append(resolved_root)
            parent_record = read_json_dict(
                resolved_root / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
            )
            parent_state = str(parent_record.get("state") or "").strip().lower()
            sub_root = subworkflows_directory(resolved_root)
            if not sub_root.is_dir():
                return
            with suppress(OSError):
                for child_dir in sorted(sub_root.iterdir()):
                    if not child_dir.is_dir():
                        continue
                    resolved_child = child_dir.resolve()
                    if resolved_child in seen_state_dirs:
                        continue
                    child_record = read_json_dict(
                        resolved_child
                        / WorkflowConfig.RUNTIME_DIR_NAME
                        / WorkflowConfig.SESSION_RECORD_NAME
                    )
                    child_state = str(child_record.get("state") or "").strip().lower()
                    if child_state in ("completed", "failed"):
                        continue
                    if parent_state == "running" and child_state != "running":
                        continue
                    child_stop = str(child_record.get("stop_reason") or "").strip()
                    if (
                        child_state == "stopped"
                        and is_parent_controlled_sidecar_stop_reason(child_stop)
                        and not child_stop.lower().startswith("parent session ")
                    ):
                        continue
                    seen_state_dirs.add(resolved_child)
                    state_dirs.append(resolved_child)

        _append_session_and_active_sidecars(self.session_directory)
        outer_record = read_json_dict(
            self.session_directory
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        outer_state = str(outer_record.get("state") or "").strip().lower()
        for inner_dir in find_managed_inner_directories(self.session_directory):
            inner_record = read_json_dict(
                inner_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
            )
            inner_state = str(inner_record.get("state") or "").strip().lower()
            if inner_state in ("completed", "failed"):
                continue
            if outer_state == "running" and inner_state not in ("", "running"):
                continue
            _append_session_and_active_sidecars(inner_dir)

        for target_dir in state_dirs:
            raw_states = read_json_dict(
                target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
            )
            raw_members = raw_states.get("members")
            if not isinstance(raw_members, list) or not raw_members:
                continue
            saw_member_states = True
            for entry in raw_members:
                if not isinstance(entry, dict):
                    continue
                raw_harness = str(entry.get("harness") or "").strip()
                if not raw_harness or normalize_budget_harness_key(raw_harness) != self.harness:
                    continue
                if str(entry.get("state") or "") in ("retired", "failed"):
                    continue
                pid = str(entry.get("account_profile") or "").strip()
                ag = str(entry.get("agent") or "").strip()
                if pid and ag and not pid.startswith("api_key:") and ag not in by_pid.get(pid, ()):
                    by_pid.setdefault(pid, []).append(ag)

        if not saw_member_states:
            lease_roots = [
                self.session_directory,
                *find_managed_inner_directories(self.session_directory),
            ]
            for lease_root in lease_roots:
                pool = describe_session_oauth_pool(self.harness, lease_root)
                for seat_key, lease in sorted(pool.seat_leases.items()):
                    bare = seat_key.rsplit("/", 1)[-1]
                    if bare and bare not in by_pid.get(lease.profile_id, ()):
                        by_pid.setdefault(lease.profile_id, []).append(bare)
        return {pid: tuple(names) for pid, names in by_pid.items()}

    @property
    def inactive_profiles(self) -> list[SavedAccountProfile]:
        """Return all inactive selectable profiles in priority order without arbitrary slicing."""
        return [profile for profile in self.profiles if not profile.is_active]

    @property
    def display_profiles(self) -> list[SavedAccountProfile]:
        """Order the primary active profile first, followed by backup profiles."""
        active = [profile for profile in self.profiles if profile.is_active]
        inactive = [profile for profile in self.profiles if not profile.is_active]
        if not inactive:
            return []
        return [*active, *inactive]

    def compose(self) -> ComposeResult:
        """Render the session account pool header and each profile's controls, seats, and quota."""
        ordered = self.display_profiles
        self._index_by_profile_id = {profile.profile_id: idx for idx, profile in enumerate(ordered)}
        self.display = bool(ordered)
        if not ordered:
            return
        total_count = len(self.profiles)
        enabled_count = len(self.enabled_profile_ids & {p.profile_id for p in self.profiles})
        header = (
            f"  会话并发账号池（已启用 {enabled_count}/{total_count} 个账号）"
            if self.is_zh
            else f"  Session account pool ({enabled_count}/{total_count} accounts enabled)"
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
                        if self.session_directory is not None:
                            yield SavedProfilePoolToggleButton(
                                profile,
                                in_pool=(profile.profile_id in self.enabled_profile_ids),
                                is_zh=self.is_zh,
                            )
                        if not profile.is_active:
                            yield SavedProfileButton(profile, is_zh=self.is_zh)
                            if profile.profile_id != "default":
                                yield SavedProfileDeleteButton(profile)
                if not profile.is_active:
                    yield Static(
                        self.render_profile_quota(profile),
                        id=f"bkp-quota-{self.harness}-{idx}",
                        classes="backup-profile-quota",
                    )

    def render_profile_identity(self, profile: SavedAccountProfile) -> Text:
        """Render the account's email/label, primary/Desktop tags, pool status, and bound seats."""
        line = Text(no_wrap=False, overflow="fold")
        in_pool = profile.profile_id in self.enabled_profile_ids
        line.append(profile.label, style="bold" if in_pool else "dim")
        if profile.is_active:
            line.append(
                " [当前主号]" if self.is_zh else " [primary]",
                style=f"bold {COLOR_GREEN}",
            )
        if (
            self.desktop_matched_profile_id is not None
            and profile.profile_id == self.desktop_matched_profile_id
        ):
            badge = " [桌面当前]" if self.is_zh else " [Desktop]"
            line.append(badge, style=f"bold {COLOR_SKY}")
        if not in_pool:
            line.append(" [未入池]" if self.is_zh else " [standby]", style="dim")
        bound = self.seats_by_profile.get(profile.profile_id, ())
        if bound:
            shown = ", ".join(bound)
            line.append(
                f" ({'席位: ' if self.is_zh else 'seats: '}{shown})",
                style=COLOR_GREEN,
            )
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
        """Reflow backup identity wrapping and quota lines when crossing the narrow breakpoint."""
        if narrow == self.narrow:
            return
        self.narrow = narrow
        self.set_class(narrow, "-narrow")
        for profile in self.display_profiles:
            self._refresh_card_widgets(profile)

    async def refresh_quotas(
        self,
        *,
        session_directory: Path,
        root_session_directory: Path,
        requested: float,
    ) -> None:
        """Lazily display cached backup quotas, or stagger live refreshes sequentially on explicit request."""
        targets = self.inactive_profiles
        if not targets:
            return
        if requested <= 0.0:
            cached_map = await asyncio.to_thread(
                self._peek_many_quotas,
                [p.profile_id for p in targets],
            )
            for pid, cached in cached_map.items():
                self.update_profile_quota(pid, cached)
            return

        for profile in targets:
            await asyncio.sleep(random.uniform(0.75, 1.85))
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
            and (profile := self._find_inactive(profile_id)) is not None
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
        if (profile := self._find_inactive(profile_id)) is not None:
            self._refresh_card_widgets(profile)

    async def reload_profiles(
        self,
        *,
        desktop_matched_profile_id: str | None = None,
    ) -> bool:
        """Reload profiles and cached snapshots off-thread; recompose only when membership changes."""
        profiles = await asyncio.to_thread(list_account_profiles, self.harness)
        next_enabled = await asyncio.to_thread(self._resolve_enabled_ids)
        next_seats = await asyncio.to_thread(self._read_bound_seats_by_profile)
        inactive_ids = [p.profile_id for p in profiles if not p.is_active]
        cached_map = await asyncio.to_thread(self._peek_many_quotas, inactive_ids)
        for pid, cached in cached_map.items():
            if cached is not None or pid not in self.quotas_by_profile:
                self.quotas_by_profile[pid] = cached

        membership_changed = (
            [(p.profile_id, p.is_active, p.label) for p in profiles]
            != [(p.profile_id, p.is_active, p.label) for p in self.profiles]
            or next_enabled != self.enabled_profile_ids
            or next_seats != self.seats_by_profile
        )
        desktop_changed = desktop_matched_profile_id != self.desktop_matched_profile_id
        exhaustion_changed = profiles != self.profiles
        self.profiles = profiles
        self.enabled_profile_ids = next_enabled
        self.seats_by_profile = next_seats
        self.desktop_matched_profile_id = desktop_matched_profile_id

        if membership_changed:
            await self.recompose()
            return True
        if desktop_changed or exhaustion_changed:
            for profile in self.display_profiles:
                self._refresh_card_widgets(profile)
        return False

    def _peek_many_quotas(self, profile_ids: list[str]) -> dict[str, AccountQuota | None]:
        """Read on-disk quota cache snapshots for `profile_ids` in `<1ms`."""
        return {pid: peek_cached_account_quota(self.harness, profile_id=pid) for pid in profile_ids}

    def _find_inactive(self, profile_id: str) -> SavedAccountProfile | None:
        """Return the inactive `SavedAccountProfile` matching `profile_id`, if present."""
        return next(
            (
                item
                for item in self.profiles
                if not item.is_active and item.profile_id == profile_id
            ),
            None,
        )

    def _refresh_card_widgets(self, profile: SavedAccountProfile) -> None:
        """Update `#bkp-head-*` and `#bkp-quota-*` widgets for `profile` in place."""
        idx = self._index_by_profile_id.get(profile.profile_id)
        if idx is None:
            return
        with suppress(NoMatches, WrongType):
            self.query_one(f"#bkp-head-{self.harness}-{idx}", Static).update(
                self.render_profile_identity(profile)
            )
        if not profile.is_active:
            with suppress(NoMatches, WrongType):
                self.query_one(f"#bkp-quota-{self.harness}-{idx}", Static).update(
                    self.render_profile_quota(profile)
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


async def execute_desktop_agy_import(
    *,
    activate: bool,
    already_saved: bool,
    session_directory: Path,
    is_zh: bool,
) -> tuple[SavedAccountProfile | None, str]:
    """Import or switch to Desktop `Antigravity.app`'s current account off-thread in `<50ms`."""
    owning_dir = _owning_budget_session_dir(session_directory) or session_directory
    imported = await asyncio.to_thread(import_desktop_agy_account, activate=activate)
    if imported is None:
        return (
            None,
            "未检测到有效的桌面 Antigravity 登录凭据。"
            if is_zh
            else "No valid Desktop Antigravity OAuth sign-in found.",
        )
    if activate and describe_session_auth("antigravity", owning_dir).mode == "api_key":
        await asyncio.to_thread(switch_session_to_local_oauth, "antigravity", owning_dir)
    if activate:
        notice = (
            (
                f"已切换 agy 至桌面当前账号 ({imported.label})"
                if already_saved
                else f"已收录并切换 agy 至桌面账号 ({imported.label})"
            )
            if is_zh
            else (
                f"Switched agy to Desktop account ({imported.label})"
                if already_saved
                else f"Imported & switched agy to Desktop account ({imported.label})"
            )
        )
    else:
        notice = (
            f"已将桌面账号 ({imported.label}) 收录进 agy 备选池"
            if is_zh
            else f"Saved Desktop account ({imported.label}) to agy backup pool"
        )
    return imported, notice


async def execute_saved_profile_switch(
    profile: SavedAccountProfile,
    *,
    session_directory: Path,
    is_zh: bool,
) -> tuple[bool, str]:
    """Activate `profile` off-thread and ensure it is enabled in `session_directory`'s pool."""
    owning_dir = _owning_budget_session_dir(session_directory) or session_directory
    harness_key = profile.harness
    if not await asyncio.to_thread(activate_account_profile, harness_key, profile.profile_id):
        return False, ""
    if describe_session_auth(harness_key, owning_dir).mode == "api_key":
        await asyncio.to_thread(switch_session_to_local_oauth, harness_key, owning_dir)
    pool = await asyncio.to_thread(describe_session_oauth_pool, harness_key, owning_dir)
    if pool.restrict_profiles and all(
        p.profile_id != profile.profile_id for p in pool.enabled_profiles
    ):
        await asyncio.to_thread(
            set_session_profile_enabled,
            harness_key,
            owning_dir,
            profile.profile_id,
            enabled=True,
        )
    badge = display_harness_badge(harness_key)
    notice = (
        f"已切换 {badge} 主号 ({profile.label})"
        if is_zh
        else f"Switched {badge} primary account to {profile.label}"
    )
    return True, notice


async def execute_saved_profile_pool_toggle(
    profile: SavedAccountProfile,
    *,
    session_directory: Path,
    enable: bool,
    is_zh: bool,
) -> tuple[bool, str]:
    """Toggle `profile` in or out of `session_directory`'s concurrent OAuth sharding pool."""
    owning_dir = _owning_budget_session_dir(session_directory) or session_directory
    try:
        pool = await asyncio.to_thread(
            set_session_profile_enabled,
            profile.harness,
            owning_dir,
            profile.profile_id,
            enabled=enable,
        )
    except ValueError as err:
        return (
            False,
            "会话并发池至少需保留 1 个启用账号。" if is_zh else str(err),
        )
    badge = display_harness_badge(profile.harness)
    count = len(pool.enabled_profiles)
    if enable:
        notice = (
            f"已将 {profile.label} 加入 {badge} 会话并发池（共启用 {count} 个账号）"
            if is_zh
            else f"Enabled {profile.label} in {badge} session pool ({count} active)"
        )
    else:
        notice = (
            f"已从 {badge} 会话并发池停用 {profile.label}（在跑席位下一轮平滑切走）"
            if is_zh
            else f"Removed {profile.label} from {badge} session pool (seats migrate next turn)"
        )
    return True, notice


async def execute_saved_profile_delete(
    profile: SavedAccountProfile,
    *,
    is_zh: bool,
) -> tuple[bool, str]:
    """Delete an inactive non-default `profile` directory off-thread."""
    if not await asyncio.to_thread(delete_account_profile, profile.harness, profile.profile_id):
        return False, ""
    notice = (
        f"已移除备选账号 {profile.label}" if is_zh else f"Removed saved account {profile.label}"
    )
    return True, notice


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
) -> HarnessAccountStatus:
    """Inspect local CLI binary and credential metadata in `<3ms` without spawning subprocesses."""
    session_directory = _owning_budget_session_dir(session_directory)
    normalized = normalize_budget_harness_key(harness_key)
    provider_title = HARNESS_PROVIDER_TITLES.get(normalized, normalized)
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
        )
    )
    if remote_ssh:
        if (
            quota_notice is not None
            and not quota_notice.whole_harness
            and quota_notice.active_fallbacks
            and not effective_paused
        ):
            badge = "远端接力运行中" if is_zh else "Remote failover active"
            color = COLOR_GREEN
        elif quota_notice is not None or effective_paused:
            badge = "远端额度用尽" if is_zh else "Remote quota out"
            color = COLOR_AMBER
        else:
            badge = "远端主机管理" if is_zh else "Managed on remote host"
            color = "#64748b"
        return HarnessAccountStatus(normalized, provider_title, badge, color, False, False)
    snapshot = inspect_local_harness_account(normalized)
    session_auth = describe_session_auth(normalized, session_directory)
    has_session_keys = session_auth.mode == "api_key" and bool(session_auth.all_keys)
    healthy_session_keys = session_auth.healthy_keys if has_session_keys else ()
    explicit_oauth = session_auth.mode == "oauth"

    if has_session_keys and not healthy_session_keys:
        total_keys = len(session_auth.all_keys)
        if is_zh:
            capped_badge = (
                f"! API Key (0/{total_keys} 把可用，需更换)"
                if total_keys > 1
                else "! API Key 限流或失效，需更换"
            )
        else:
            capped_badge = (
                f"! API key (0/{total_keys} usable, replace)"
                if total_keys > 1
                else "! API key capped/invalid, replace"
            )
        return HarnessAccountStatus(
            normalized,
            provider_title,
            capped_badge,
            COLOR_AMBER,
            snapshot.cli_installed,
            False,
        )

    effective_signed_in = bool(healthy_session_keys) or (
        snapshot.has_oauth if explicit_oauth else snapshot.signed_in
    )
    if not snapshot.cli_installed and not effective_signed_in:
        return HarnessAccountStatus(
            normalized,
            provider_title,
            "○ 未安装" if is_zh else "○ Not installed",
            "#64748b",
            False,
            False,
        )
    if effective_signed_in:
        effective_notice = quota_notice
        if effective_notice is not None and not healthy_session_keys:
            _, profile_generation, _ = active_account_profile_stamp(normalized)
            if normalized in ISOLATED_PROFILE_HARNESSES:
                profiles = list_account_profiles(normalized)
                active_profile = next(
                    (p for p in profiles if p.profile_id == snapshot.active_profile_id), None
                )
                has_rotated = profile_generation > 0 or any(
                    p.exhausted_models
                    for p in profiles
                    if p.profile_id != snapshot.active_profile_id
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
                    any(models_match_quota_key(m, k) for k, _ in active_exhausted)
                    for m in notice_models
                ):
                    effective_notice = None
        if healthy_session_keys:
            healthy_count = len(healthy_session_keys)
            total_count = len(session_auth.all_keys)
            if total_count > 1 and healthy_count < total_count:
                base = (
                    f"✓ API Key ({healthy_count}/{total_count} 把按槽位分流)"
                    if is_zh
                    else f"✓ API key ({healthy_count}/{total_count} slot-pinned)"
                )
            elif healthy_count > 1:
                base = (
                    f"✓ API Key ({healthy_count} 把按槽位分流)"
                    if is_zh
                    else f"✓ API key ({healthy_count} slot-pinned)"
                )
            else:
                base = "✓ API Key" if is_zh else "✓ API key"
            email_suffix = ""
        else:
            api_only = (
                not explicit_oauth
                and normalized != "pi"
                and snapshot.has_api_key
                and not snapshot.has_oauth
            )
            base = (
                ("✓ API Key" if api_only else "✓ 已登录")
                if is_zh
                else ("✓ API key" if api_only else "✓ Signed in")
            )
            display_identity = snapshot.identity
            pool_count = 0
            if not api_only and normalized in ISOLATED_PROFILE_HARNESSES:
                pool = describe_session_oauth_pool(normalized, session_directory)
                if len(pool.enabled_profiles) > 1:
                    pool_count = len(pool.enabled_profiles)
                elif len(pool.enabled_profiles) == 1 and pool.restrict_profiles:
                    display_identity = pool.enabled_profiles[0].label or display_identity
            pool_label = (
                (f"{pool_count} 号并发" if is_zh else f"{pool_count} pooled")
                if pool_count > 1
                else ""
            )
            if display_identity:
                sep = "，" if is_zh else ", "
                pool_suffix = f"{sep}{pool_label}" if pool_label else ""
                email_cap = max(14, 24 - len(pool_suffix)) if pool_suffix else 28
                email_suffix = (
                    f" ({mask_email_short(display_identity, max_len=email_cap)}{pool_suffix})"
                )
            elif pool_label:
                email_suffix = f" ({pool_label})"
            else:
                email_suffix = ""
        if effective_notice is None and not effective_paused:
            badge, color = f"{base}{email_suffix}", COLOR_GREEN
        elif (
            effective_notice
            and not effective_notice.whole_harness
            and effective_notice.active_fallbacks
            and not effective_paused
        ):
            tag = "部分限流，已接力" if is_zh else "partial quota, failover active"
            sep = "，" if is_zh else ", "
            detail = (
                f" ({mask_email_short(snapshot.identity)}{sep}{tag})"
                if (snapshot.identity and not healthy_session_keys)
                else f" ({tag})"
            )
            badge, color = f"{base}{detail}", COLOR_GREEN
        else:
            tag = "额度用尽，需处理" if is_zh else "quota out, action needed"
            badge, color = f"{base}{email_suffix} ({tag})", COLOR_AMBER
        return HarnessAccountStatus(
            normalized, provider_title, badge, color, snapshot.cli_installed, True
        )
    return HarnessAccountStatus(
        normalized,
        provider_title,
        "○ 未登录" if is_zh else "○ Not signed in",
        COLOR_AMBER,
        snapshot.cli_installed,
        False,
    )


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
        "forersi.ui.tui.work_progress.budget_accounts",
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
    """CLI entry point for `python -P -m forersi.ui.tui.work_progress.budget_accounts`."""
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
