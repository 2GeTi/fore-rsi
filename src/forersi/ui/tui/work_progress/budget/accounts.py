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
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.css.query import NoMatches, WrongType
from textual.widgets import Button, Static

from forersi.agent_runtimes import get_agent_runtime_class
from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    AccountPoolSnapshot,
    DesktopAgyAccountStatus,
    SavedAccountProfile,
    SeatAccountBinding,
    active_account_profile_stamp,
    apply_account_pool_action,
    clear_session_auth_override,
    configure_session_oauth_mode,
    configured_pi_providers,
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
from forersi.workflow_runtimes.subworkflows import resolve_root_owning_session_dir

__all__ = [
    "DesktopAgyActionButton",
    "DesktopAgySyncRow",
    "HarnessAccountStatus",
    "SavedProfileButton",
    "SavedProfileDeleteButton",
    "SavedProfilePoolToggleButton",
    "SavedProfileRow",
    "SeatAssignmentAutoButton",
    "SeatAssignmentCycleButton",
    "SeatAssignmentResetAllButton",
    "apikey_toggle_action_label",
    "bracket_button_label",
    "collect_pi_providers_map",
    "execute_clear_all_seat_assignments",
    "execute_desktop_agy_import",
    "execute_saved_profile_delete",
    "execute_saved_profile_pool_toggle",
    "execute_saved_profile_switch",
    "execute_seat_account_assignment",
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

HARNESS_PROVIDER_TITLES = {
    "antigravity": "Google Antigravity (agy)",
    "codex": "OpenAI Codex",
    "claude": "Claude Code",
    "pi": "Pi Agent",
}
_LOGIN_HINTS = {
    "antigravity": "agy login",
    "codex": "codex login",
    "claude": "claude auth login",
    "pi": "pi auth login <provider>",
}
_SEAT_STATES = {
    "running": ("● {p}运行中", "● {p}running", f"bold {COLOR_BLUE}"),
    "queued": ("● {p}运行中", "● {p}running", f"bold {COLOR_BLUE}"),
    "waiting": ("◷ {p}等待中", "◷ {p}waiting", COLOR_SKY),
    "quota_exhausted": ("! 待配额", "! quota out", f"bold {COLOR_AMBER}"),
    "auth_required": ("! 需登录", "! sign in", f"bold {COLOR_AMBER}"),
    "paused": ("‖ {p}已暂停", "‖ {p}paused", "dim"),
    "unspawned": ("○ 待启动", "○ standby", "dim"),
}


def _bi(is_zh: bool, zh: str, en: str) -> str:
    return zh if is_zh else en


@dataclass(frozen=True, slots=True)
class HarnessAccountStatus:
    """Local CLI installation and sign-in snapshot for one agent backend."""

    harness: str
    provider_title: str
    status_badge: str
    status_color: str
    cli_installed: bool
    signed_in: bool


class SavedProfileButton(Button):
    def __init__(self, profile: SavedAccountProfile, *, is_zh: bool = False) -> None:
        super().__init__(
            bracket_button_label(_bi(is_zh, "⇄ 切换", "⇄ Switch")), classes="quick-btn"
        )
        self.profile = profile


class SavedProfileDeleteButton(Button):
    def __init__(self, profile: SavedAccountProfile) -> None:
        super().__init__(Text("[×]"), classes="step-btn")
        self.profile = profile


class SavedProfilePoolToggleButton(Button):
    def __init__(self, profile: SavedAccountProfile, *, in_pool: bool, is_zh: bool = False) -> None:
        raw = _bi(is_zh, "✓ 并发池" if in_pool else "+ 入池", "✓ In pool" if in_pool else "+ Pool")
        super().__init__(bracket_button_label(raw), classes="quick-btn")
        self.profile, self.in_pool = profile, in_pool


class DesktopAgyActionButton(Button):
    def __init__(
        self, *, activate: bool, already_saved: bool, add_to_pool: bool = True, is_zh: bool
    ) -> None:
        if already_saved:
            raw = (
                _bi(is_zh, "⇄ 切到桌面号", "⇄ Use Desktop")
                if activate
                else _bi(is_zh, "+ 加入并发池", "+ Add to pool")
            )
        else:
            raw = (
                _bi(is_zh, "⇄ 收录并设为主号", "⇄ Set primary")
                if activate
                else _bi(is_zh, "+ 收录并入并发池", "+ Add to pool")
            )
        super().__init__(bracket_button_label(raw), classes="quick-btn")
        self.activate, self.already_saved, self.add_to_pool = activate, already_saved, add_to_pool


class SeatAssignmentCycleButton(Button):
    def __init__(
        self,
        seat: SeatAccountBinding,
        *,
        profiles: Sequence[SavedAccountProfile],
        is_zh: bool,
        per_node_scope: bool = False,
    ) -> None:
        super().__init__(
            bracket_button_label(_bi(is_zh, "⇄ 换号", "⇄ Account")), classes="quick-btn"
        )
        self.seat, self.per_node_scope = seat, per_node_scope
        self.next_profile_id = _next_profile_id(seat, profiles)


class SeatAssignmentAutoButton(Button):
    def __init__(
        self, seat: SeatAccountBinding, *, is_zh: bool, per_node_scope: bool = False
    ) -> None:
        super().__init__(bracket_button_label(_bi(is_zh, "自动", "Auto")), classes="quick-btn")
        self.seat, self.per_node_scope = seat, per_node_scope


class SeatAssignmentResetAllButton(Button):
    def __init__(self, harness: str, *, is_zh: bool, has_pins: bool) -> None:
        super().__init__(
            bracket_button_label(_bi(is_zh, "全部恢复自动分流", "Reset all to Auto")),
            classes="quick-btn",
        )
        self.harness, self.disabled = harness, not has_pins


def _next_profile_id(
    seat: SeatAccountBinding, profiles: Sequence[SavedAccountProfile]
) -> str | None:
    if not profiles:
        return None
    ids = [p.profile_id for p in profiles]
    if seat.assignment_mode == "auto" or seat.assigned_profile_id is None:
        if seat.active_profile_id in ids and len(ids) >= 2:
            return ids[(ids.index(seat.active_profile_id) + 1) % len(ids)]
        return ids[0]
    if seat.assigned_profile_id not in ids:
        return ids[0]
    idx = ids.index(seat.assigned_profile_id)
    return ids[idx + 1] if idx + 1 < len(ids) else None


def collect_pi_providers_map(profiles: Sequence[SavedAccountProfile]) -> dict[str, tuple[str, ...]]:
    """Pre-load configured Pi providers off-thread so `format_backup_profile_quota` does zero disk I/O."""
    out: dict[str, tuple[str, ...]] = {}
    for p in profiles:
        if p.harness == "pi" and p.config_directory is not None:
            provs = configured_pi_providers(
                p.config_directory, include_ambient=(p.profile_id == "default")
            )
            out[p.profile_id] = tuple(
                sorted(provs, key=lambda x: (0 if x == "google-ai-ultra" else 1, x))
            )
    return out


class DesktopAgySyncRow(Container):
    """Read-only Desktop `Antigravity.app` discovery bar (zero sync disk I/O on render)."""

    def __init__(
        self,
        *,
        is_zh: bool,
        session_directory: Path,
        desktop_status: DesktopAgyAccountStatus | None = None,
        api_key_mode: bool = False,
        in_session_pool: bool = False,
    ) -> None:
        super().__init__(id="desktop-agy-sync-row", classes="account-row desktop-sync-row")
        self.is_zh, self.session_directory = is_zh, session_directory
        self.desktop_status, self._api_key_mode, self._in_pool = (
            desktop_status,
            api_key_mode,
            in_session_pool,
        )

    def should_show(self) -> bool:
        ds = self.desktop_status
        return bool(
            ds is not None
            and ds.signed_in
            and (not ds.is_active_in_cli or not self._in_pool or self._api_key_mode)
        )

    def compose(self) -> ComposeResult:
        self.display = self.should_show()
        if not self.display or self.desktop_status is None:
            return
        saved = self.desktop_status.matched_profile_id is not None
        note = (
            _bi(self.is_zh, " (已在并发池)", " (in session pool)")
            if (saved and self._in_pool)
            else (
                _bi(self.is_zh, " (已保存，未入池)", " (saved, standby)")
                if saved
                else _bi(self.is_zh, " (未收录)", " (not saved)")
            )
        )
        line = Text.assemble(
            (self.desktop_status.identity, f"bold {COLOR_SKY}"),
            (note, "dim"),
            no_wrap=True,
            overflow="ellipsis",
        )
        with Container(classes="account-identity-row"):
            yield Static(
                Text(_bi(self.is_zh, "  桌面当前号", "  Desktop app"), style="dim"),
                classes="account-provider",
            )
            yield Static(line, classes="account-status")
        with Horizontal(classes="account-actions-row"):
            if not saved or not self._in_pool:
                yield DesktopAgyActionButton(activate=False, already_saved=saved, is_zh=self.is_zh)
            if not self.desktop_status.is_active_in_cli or self._api_key_mode:
                yield DesktopAgyActionButton(activate=True, already_saved=saved, is_zh=self.is_zh)

    async def reload_desktop_status(self) -> DesktopAgyAccountStatus:
        def _probe() -> tuple[DesktopAgyAccountStatus, bool, bool]:
            own = _owning_dir(self.session_directory) or self.session_directory
            st = inspect_desktop_agy_account()
            api = describe_session_auth("antigravity", own).mode == "api_key"
            in_p = bool(
                st.signed_in
                and st.matched_profile_id
                and any(
                    p.profile_id == st.matched_profile_id
                    for p in describe_session_oauth_pool("antigravity", own).enabled_profiles
                )
            )
            return st, api, in_p

        nst, napi, npool = await asyncio.to_thread(_probe)
        if nst != self.desktop_status or napi != self._api_key_mode or npool != self._in_pool:
            self.desktop_status, self._api_key_mode, self._in_pool = nst, napi, npool
            await self.recompose()
        return nst


class SavedProfileRow(Vertical):
    """Display the session account pool, bound seats, and backup profile quota windows."""

    def __init__(
        self,
        harness: str,
        *,
        is_zh: bool,
        narrow: bool = False,
        desktop_matched_profile_id: str | None = None,
        session_directory: Path | None = None,
        remote_ssh: bool = False,
        initial_view: Any = None,
        pi_providers_by_profile: Mapping[str, tuple[str, ...]] | None = None,
    ) -> None:
        super().__init__(id=f"profiles-{harness}", classes="profile-row")
        self.harness, self.is_zh, self.narrow = harness, is_zh, narrow
        self.set_class(narrow, "-narrow")
        self.desktop_matched_profile_id = desktop_matched_profile_id
        self.session_directory, self.remote_ssh = session_directory, remote_ssh
        self.node_label, self.node_labels = "local", ()
        self.profiles: tuple[SavedAccountProfile, ...] = ()
        self.enabled_profile_ids: set[str] = set()
        self.seats_by_profile: dict[str, tuple[str, ...]] = {}
        self.seat_bindings: tuple[SeatAccountBinding, ...] = ()
        self._api_key_mode = False
        self.quotas_by_profile: dict[str, AccountQuota | None] = {}
        self._pi_providers: dict[str, tuple[str, ...]] = dict(pi_providers_by_profile or {})
        self.checking_profiles: set[str] = set()
        self._index_by_profile_id: dict[str, int] = {}
        self._preloaded = initial_view is not None
        if initial_view is not None:
            self._apply_pool_view(initial_view)
        self.display = bool(self.display_profiles)

    def _apply_pool_view(self, view: Any) -> bool:
        ne, na = set(view.enabled_profile_ids), view.auth_mode == "api_key"
        ns = self._group_seats(view.seat_bindings)
        for pid, q in view.quotas_by_profile.items():
            if q is not None or pid not in self.quotas_by_profile:
                self.quotas_by_profile[pid] = q
        changed = (
            [(p.profile_id, p.is_active, p.label) for p in view.profiles]
            != [(p.profile_id, p.is_active, p.label) for p in self.profiles]
            or ne != self.enabled_profile_ids
            or na != self._api_key_mode
            or ns != self.seats_by_profile
            or view.seat_bindings != self.seat_bindings
            or view.node_labels != self.node_labels
        )
        self.node_label, self.node_labels, self.profiles = (
            view.node_label,
            view.node_labels,
            view.profiles,
        )
        self.enabled_profile_ids, self._api_key_mode = ne, na
        self.seat_bindings, self.seats_by_profile = view.seat_bindings, ns
        return changed

    def on_mount(self) -> None:
        if not self._preloaded:
            self._hydrate_initial_profiles()

    @work(exclusive=True)
    async def _hydrate_initial_profiles(self) -> None:
        await self.reload_profiles(desktop_matched_profile_id=self.desktop_matched_profile_id)

    @staticmethod
    def _group_seats(bindings: Sequence[SeatAccountBinding]) -> dict[str, tuple[str, ...]]:
        bc, nodes = (
            Counter(b.base_agent for b in bindings),
            {b.node_label for b in bindings if b.node_label},
        )
        by_pid: dict[str, list[str]] = {}
        for s in bindings:
            if not s.active_profile_id:
                continue
            d = (
                f"{s.session_scope_label}/{s.base_agent}"
                if (s.session_scope_label and bc[s.base_agent] > 1)
                else s.base_agent
            )
            if len(nodes) > 1 and s.node_label:
                d = f"{s.node_label}:{d}"
            bucket = by_pid.setdefault(s.active_profile_id, [])
            if d not in bucket:
                bucket.append(d)
        return {pid: tuple(names) for pid, names in by_pid.items()}

    @property
    def display_profiles(self) -> list[SavedAccountProfile]:
        ordered = [p for p in self.profiles if p.is_active] + [
            p for p in self.profiles if not p.is_active
        ]
        return ordered if len(ordered) >= 2 else []

    @property
    def shows_pool_cards(self) -> bool:
        return len(self.display_profiles) >= 2

    def compose(self) -> ComposeResult:
        ordered = self.display_profiles
        self._index_by_profile_id = {p.profile_id: i for i, p in enumerate(ordered)}
        self.display = bool(ordered)
        if not ordered:
            return
        tot, en = (
            len(self.profiles),
            len(self.enabled_profile_ids & {p.profile_id for p in self.profiles}),
        )
        nodes = ", ".join(self.node_labels or (self.node_label,))
        hdr = _bi(
            self.is_zh,
            f"  会话并发账号池 · 节点 {nodes}（已启用 {en}/{tot}）",
            f"  Concurrent account pool · node {nodes} ({en}/{tot} enabled)",
        )
        with Horizontal(classes="backup-section-head"):
            yield Static(Text(hdr, style="dim"), classes="backup-section-label")
        for idx, p in enumerate(ordered):
            with Vertical(classes="backup-profile-card"):
                with Container(classes="backup-profile-head"):
                    yield Static(
                        self.render_profile_identity(p),
                        id=f"bkp-head-{self.harness}-{idx}",
                        classes="backup-profile-identity",
                    )
                    with Horizontal(classes="backup-profile-actions"):
                        if self.session_directory is not None and not self._api_key_mode:
                            yield SavedProfilePoolToggleButton(
                                p,
                                in_pool=(p.profile_id in self.enabled_profile_ids),
                                is_zh=self.is_zh,
                            )
                        if not p.is_active:
                            yield SavedProfileButton(p, is_zh=self.is_zh)
                            if p.profile_id != "default" and not self.remote_ssh:
                                yield SavedProfileDeleteButton(p)
                yield Static(
                    self.render_profile_quota(p),
                    id=f"bkp-quota-{self.harness}-{idx}",
                    classes="backup-profile-quota",
                )

        if self.session_directory is None or self._api_key_mode or not self.seat_bindings:
            return
        dnodes = tuple(dict.fromkeys(s.node_label for s in self.seat_bindings if s.node_label))
        multi_n = len(dnodes) > 1
        shdr = _bi(
            self.is_zh,
            f"  多节点分席位账号与模型桶余量（{max(1, len(dnodes))} 节点 · {len(self.seat_bindings)} 席）",
            f"  Per-node & per-seat account routing ({max(1, len(dnodes))} node(s) · {len(self.seat_bindings)} seats)",
        )
        with Container(classes="seat-section-head"):
            yield Static(Text(shdr, style="dim"), classes="seat-section-label")
            yield SeatAssignmentResetAllButton(
                self.harness,
                is_zh=self.is_zh,
                has_pins=any(s.assignment_mode == "pinned" for s in self.seat_bindings),
            )
        bc, peers = (
            Counter(s.base_agent for s in self.seat_bindings),
            tuple(p.label for p in ordered),
        )
        for si, seat in enumerate(self.seat_bindings):
            with Container(classes="seat-assign-row"):
                yield Static(
                    self.render_seat_identity(seat, qualify_scope=(bc[seat.base_agent] > 1)),
                    id=f"seat-name-{self.harness}-{si}",
                    classes="seat-assign-name",
                )
                yield Static(
                    self.render_seat_target(seat, peer_labels=peers),
                    id=f"seat-target-{self.harness}-{si}",
                    classes="seat-assign-target",
                )
                with Horizontal(classes="seat-assign-actions"):
                    yield SeatAssignmentCycleButton(
                        seat, profiles=ordered, is_zh=self.is_zh, per_node_scope=multi_n
                    )
                    if seat.assignment_mode == "pinned":
                        yield SeatAssignmentAutoButton(
                            seat, is_zh=self.is_zh, per_node_scope=multi_n
                        )

    def render_profile_identity(self, profile: SavedAccountProfile) -> Text:
        line, in_p = (
            Text(no_wrap=False, overflow="fold"),
            profile.profile_id in self.enabled_profile_ids,
        )
        line.append(profile.label, style="bold" if in_p else "dim")
        if profile.is_active:
            line.append(
                _bi(self.is_zh, " [默认主号]", " [CLI primary]"),
                style=f"bold {COLOR_GREEN}" if in_p else "dim",
            )
        if self.desktop_matched_profile_id == profile.profile_id:
            line.append(_bi(self.is_zh, " [桌面当前]", " [Desktop]"), style=f"bold {COLOR_SKY}")
        if not in_p:
            line.append(_bi(self.is_zh, " [未入池]", " [standby]"), style="dim")
        if bound := self.seats_by_profile.get(profile.profile_id, ()):
            line.append(
                f" ({_bi(self.is_zh, '席位: ', 'seats: ')}{', '.join(bound)})", style=COLOR_GREEN
            )
        return line

    def render_seat_identity(
        self, seat: SeatAccountBinding, *, qualify_scope: bool = False
    ) -> Text:
        line = Text(no_wrap=False, overflow="fold")
        line.append(f"[{seat.node_label or self.node_label or 'local'}] ", style=COLOR_SKY)
        title = (
            f"{seat.session_scope_label}/{seat.base_agent}"
            if (qualify_scope and seat.session_scope_label)
            else seat.base_agent
        )
        line.append(title, style="bold")
        if (gen := parse_member_seat_and_generation(seat.active_agent)[2]) > 1:
            line.append(f" (-{gen})", style="dim")
        pref = (
            f"{' '.join(f'#{n}' for n in seat.active_item_ids[:2])} "
            if seat.active_item_ids
            else ""
        )
        if spec := _SEAT_STATES.get(seat.member_state):
            tag, sty = _bi(self.is_zh, spec[0], spec[1]).format(p=pref), spec[2]
        else:
            is_c = seat.base_agent == "coordinator"
            tag, sty = (
                _bi(
                    self.is_zh,
                    "○ 已就绪" if is_c else "○ 休眠中",
                    "○ ready" if is_c else "○ idle",
                ),
                "dim",
            )
        line.append(f"  {tag}", style=sty)
        return line

    def render_seat_target(self, seat: SeatAccountBinding, *, peer_labels: Sequence[str]) -> Text:
        mc = 18 if self.narrow else 26
        act_c = (
            format_compact_account_handle(
                seat.active_profile_label, max_cells=mc, peer_labels=peer_labels
            )
            or "—"
        )
        pin_c = (
            format_compact_account_handle(
                seat.assigned_profile_label, max_cells=mc, peer_labels=peer_labels
            )
            or "—"
        )
        line = Text(no_wrap=False, overflow="fold")
        if seat.assignment_mode == "auto":
            line.append(_bi(self.is_zh, "自动: ", "Auto: "), style=COLOR_GREEN)
            line.append(act_c, style="bold")
        elif not seat.pending_boundary_switch:
            line.append(_bi(self.is_zh, "指定: ", "Pinned: "), style=f"bold {COLOR_BLUE}")
            line.append(pin_c, style="bold")
        else:
            ap = self._find_profile(seat.assigned_profile_id) if seat.assigned_profile_id else None
            aq = (
                self.quotas_by_profile.get(seat.assigned_profile_id)
                if seat.assigned_profile_id
                else None
            )
            if has_depleted_model_bucket(
                self.harness, ap, target_models=(seat.model,), quota_override=aq
            ):
                line.append(_bi(self.is_zh, "固定 ", "Pinned "), style=COLOR_BLUE)
                line.append(pin_c, style=f"bold {COLOR_BLUE}")
                line.append(_bi(self.is_zh, " → 接力 ", " → Relay "), style=COLOR_GREEN)
                line.append(act_c, style="bold")
                line.append(_bi(self.is_zh, "（重置后切回）", " (until reset)"), style="dim")
            else:
                line.append(_bi(self.is_zh, "当前 ", "Active "), style="dim")
                line.append(act_c, style="bold")
                line.append(_bi(self.is_zh, " → 固定 ", " → Pinned "), style=COLOR_SKY)
                line.append(pin_c, style=f"bold {COLOR_SKY}")
                line.append(_bi(self.is_zh, "（下一轮生效）", " (next turn)"), style="dim")
        fam = seat.model_family or format_seat_model_family(self.harness, seat.model)
        prof = self._find_profile(seat.active_profile_id) if seat.active_profile_id else None
        q = self.quotas_by_profile.get(seat.active_profile_id) if seat.active_profile_id else None
        lb = (
            summarize_matched_model_bucket_quota(self.harness, prof, q, seat.model)
            or seat.matched_quota_summary
        )
        if fam or lb:
            line.append(" · ", style="dim")
            if fam:
                line.append(fam, style=COLOR_SKY)
            if lb:
                sty = (
                    f"bold {COLOR_AMBER}"
                    if lb.startswith("0%")
                    else (COLOR_GREEN if any(c in lb for c in "%$¥") else "dim")
                )
                line.append(f" {lb}" if fam else lb, style=sty)
        return line

    def render_profile_quota(self, profile: SavedAccountProfile) -> Text:
        q = self.quotas_by_profile.get(profile.profile_id)
        return format_backup_profile_quota(
            profile,
            q,
            is_zh=self.is_zh,
            narrow=self.narrow,
            checking=(profile.profile_id in self.checking_profiles and q is None),
            pi_providers=self._pi_providers.get(profile.profile_id, ()),
        )

    def set_narrow(self, narrow: bool) -> None:
        if narrow == self.narrow:
            return
        self.narrow = narrow
        self.set_class(narrow, "-narrow")
        for p in self.display_profiles:
            self._refresh_card(p)
        self._refresh_seats()

    async def refresh_quotas(
        self, *, session_directory: Path, root_session_directory: Path, requested: float
    ) -> None:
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
            if (view := snap.harnesses.get(self.harness)) is not None:
                for pid, cached in view.quotas_by_profile.items():
                    self.update_profile_quota(pid, cached)
            return
        for idx, p in enumerate(targets):
            if idx > 0 or not p.is_active:
                await asyncio.sleep(random.uniform(0.65, 1.65))
            pid = p.profile_id
            try:
                q = await refresh_account(
                    session_directory,
                    self.harness,
                    profile_id=pid,
                    root_session_directory=root_session_directory,
                    requested=requested,
                    on_checking=lambda x=pid: self.mark_profile_checking(x),
                )
            except (OSError, ValueError, OverflowError):
                q = None
            latest = await asyncio.to_thread(list_account_profiles, self.harness)
            self.update_profile_quota(
                pid, q, refreshed_profile=next((i for i in latest if i.profile_id == pid), None)
            )

    def mark_profile_checking(self, profile_id: str) -> None:
        self.checking_profiles.add(profile_id)
        if self.quotas_by_profile.get(profile_id) is None and (p := self._find_profile(profile_id)):
            self._refresh_card(p)

    def update_profile_quota(
        self,
        profile_id: str,
        quota: AccountQuota | None,
        *,
        refreshed_profile: SavedAccountProfile | None = None,
    ) -> None:
        self.checking_profiles.discard(profile_id)
        if quota is not None or profile_id not in self.quotas_by_profile:
            self.quotas_by_profile[profile_id] = quota
        if refreshed_profile is not None:
            self.profiles = tuple(
                refreshed_profile if p.profile_id == profile_id else p for p in self.profiles
            )
        if p := self._find_profile(profile_id):
            self._refresh_card(p)
        self._refresh_seats()

    async def reload_profiles(
        self,
        *,
        desktop_matched_profile_id: str | None = None,
        pool_snapshot: AccountPoolSnapshot | None = None,
    ) -> bool:
        def _load() -> tuple[Any, dict[str, tuple[str, ...]]]:
            own = _owning_dir(self.session_directory) if self.session_directory else None
            snap = pool_snapshot or load_account_pool_snapshot(
                own, remote_ssh=self.remote_ssh, target_harness=self.harness
            )
            view = snap.harnesses[self.harness]
            return view, collect_pi_providers_map(view.profiles) if self.harness == "pi" else {}

        view, pmap = await asyncio.to_thread(_load)
        self._pi_providers.update(pmap)
        prev = self.profiles
        changed = self._apply_pool_view(view)
        dchanged = desktop_matched_profile_id != self.desktop_matched_profile_id
        self.desktop_matched_profile_id = desktop_matched_profile_id
        if self.shows_pool_cards:
            with suppress(NoMatches, WrongType):
                self.screen.query_one(f"#quota-{self.harness}", Static).display = False
        if changed:
            await self.recompose()
            return True
        if dchanged or view.profiles != prev:
            for p in self.display_profiles:
                self._refresh_card(p)
            self._refresh_seats()
        return False

    def _find_profile(self, pid: str) -> SavedAccountProfile | None:
        return next((p for p in self.profiles if p.profile_id == pid), None)

    def _refresh_card(self, p: SavedAccountProfile) -> None:
        if (idx := self._index_by_profile_id.get(p.profile_id)) is None:
            return
        with suppress(NoMatches, WrongType):
            self.query_one(f"#bkp-head-{self.harness}-{idx}", Static).update(
                self.render_profile_identity(p)
            )
        with suppress(NoMatches, WrongType):
            self.query_one(f"#bkp-quota-{self.harness}-{idx}", Static).update(
                self.render_profile_quota(p)
            )

    def _refresh_seats(self) -> None:
        if not self.seat_bindings:
            return
        bc, peers = (
            Counter(s.base_agent for s in self.seat_bindings),
            tuple(p.label for p in self.display_profiles),
        )
        for i, s in enumerate(self.seat_bindings):
            with suppress(NoMatches, WrongType):
                self.query_one(f"#seat-name-{self.harness}-{i}", Static).update(
                    self.render_seat_identity(s, qualify_scope=(bc[s.base_agent] > 1))
                )
            with suppress(NoMatches, WrongType):
                self.query_one(f"#seat-target-{self.harness}-{i}", Static).update(
                    self.render_seat_target(s, peer_labels=peers)
                )


def bracket_button_label(raw_label: str) -> Text:
    s = raw_label.strip()
    return Text(s if s.startswith("[") and s.endswith("]") else f"[{s}]")


def primary_login_action_label(harness_key: str, *, signed_in: bool, is_zh: bool) -> Text:
    if not signed_in:
        return bracket_button_label(_bi(is_zh, "登录", "Sign in"))
    if harness_key in ISOLATED_PROFILE_HARNESSES:
        return bracket_button_label(_bi(is_zh, "+ 账号", "+ Account"))
    return bracket_button_label(_bi(is_zh, "换号", "Switch"))


def logout_action_label(*, is_zh: bool) -> Text:
    return bracket_button_label(_bi(is_zh, "退出", "Sign out"))


def apikey_toggle_action_label(
    harness_key: str,
    session_directory: Path,
    *,
    expanded: bool,
    auth_status: Any = None,
) -> Text:
    snap = auth_status or describe_session_auth(
        harness_key, _owning_dir(session_directory) or session_directory
    )
    if snap.mode == "api_key" and snap.healthy_keys:
        return bracket_button_label("✓ API Key")
    if snap.mode == "api_key" and snap.all_keys:
        return bracket_button_label("! API Key")
    return bracket_button_label("− API Key" if expanded else "API Key")


def oauth_mode_action_label(
    harness_key: str,
    session_directory: Path,
    *,
    is_zh: bool,
    auth_status: Any = None,
) -> Text:
    snap = auth_status or describe_session_auth(
        harness_key, _owning_dir(session_directory) or session_directory
    )
    act = snap.mode != "api_key"
    return bracket_button_label(
        _bi(is_zh, "✓ 本机账号" if act else "用本机账号", "✓ Account" if act else "Use Account")
    )


def format_session_api_keys_placeholder(
    harness_key: str,
    session_directory: Path,
    *,
    is_zh: bool,
    auth_status: Any = None,
) -> str:
    snap = auth_status or describe_session_auth(
        harness_key, _owning_dir(session_directory) or session_directory
    )
    if snap.mode == "api_key" and snap.all_keys:
        h, t = len(snap.healthy_keys), len(snap.all_keys)
        if (q := t - h) > 0:
            return _bi(
                is_zh,
                f"已启用 {h}/{t} 把 Key（{q} 把限流已隔离；填新 Key 替换）",
                f"{h}/{t} keys active ({q} quarantined; enter to replace)",
            )
        return _bi(
            is_zh,
            f"已启用 {h} 把 Key（填新 Key 替换，逗号/空格分隔）",
            f"{h} key(s) active (enter comma/space-separated keys to replace)",
        )
    if harness_key == "pi":
        return _bi(
            is_zh,
            "填入 1 或多把 Key（如 deepseek:sk-...，按槽位分流）",
            "1+ keys (e.g. deepseek:sk-..., pinned per slot)",
        )
    return _bi(
        is_zh,
        "填入 1 或多把 API Key（逗号/空格分隔，按槽位固定分流）",
        "1+ API keys (comma/space-separated, pinned per slot)",
    )


def render_harness_account_summary(
    account_status: HarnessAccountStatus, harness_usage: TokenUsage, *, narrow: bool = False
) -> Text:
    out = Text(no_wrap=not narrow, overflow="fold" if narrow else "ellipsis")
    out.append(account_status.status_badge, style=f"bold {account_status.status_color}")
    if harness_usage.total_tokens > 0 or harness_usage.cost_usd > 0:
        out.append(
            f"  {format_usd(harness_usage.cost_usd)} ({format_token_count(harness_usage.total_tokens)})",
            style="dim",
        )
    return out


def switch_session_to_local_oauth(harness_key: str, session_directory: Path) -> None:
    own = _owning_dir(session_directory) or session_directory
    (
        configure_session_oauth_mode
        if has_explicit_env_credentials(harness_key)
        else clear_session_auth_override
    )(harness_key, own)


async def _pool_act(
    session_dir: Path | None,
    payload: Mapping[str, object],
    *,
    remote_ssh: bool = False,
    zh_val_err: str | None = None,
) -> tuple[bool, bool, int, str]:
    own = _owning_dir(session_dir) or session_dir
    if own is None:
        return (False, False, 0, "Missing session directory.")
    try:
        ok, deferred, cnt = await asyncio.to_thread(
            apply_account_pool_action, own, payload, remote_ssh=remote_ssh
        )
        return (ok, deferred, cnt, "")
    except ValueError as err:
        return (False, False, 0, zh_val_err or str(err))
    except OSError as err:
        return (False, False, 0, str(err))


async def execute_desktop_agy_import(
    *,
    activate: bool,
    already_saved: bool,
    session_directory: Path,
    is_zh: bool,
    add_to_pool: bool = True,
) -> tuple[SavedAccountProfile | None, str]:
    imp = await asyncio.to_thread(import_desktop_agy_account, activate=activate)
    if imp is None:
        return (
            None,
            _bi(
                is_zh,
                "未检测到有效的桌面 Antigravity 登录凭据。",
                "No valid Desktop Antigravity OAuth sign-in found.",
            ),
        )
    cnt = 0
    if activate:
        _, _, cnt, _ = await _pool_act(
            session_directory,
            {"action": "activate_profile", "harness": "antigravity", "profile_id": imp.profile_id},
        )
    elif add_to_pool:
        _, _, cnt, _ = await _pool_act(
            session_directory,
            {
                "action": "set_profile_enabled",
                "harness": "antigravity",
                "profile_id": imp.profile_id,
                "enabled": True,
            },
        )
    if activate:
        return imp, _bi(
            is_zh,
            f"已切换 agy 主号至桌面账号 ({imp.label})",
            f"Switched agy primary to Desktop ({imp.label})",
        )
    return imp, _bi(
        is_zh,
        f"已将桌面账号 ({imp.label}) 加入 agy 并发池（共 {cnt} 号）",
        f"Added Desktop ({imp.label}) to agy pool ({cnt} active)",
    )


async def execute_seat_account_assignment(
    seat: SeatAccountBinding,
    *,
    target_profile_id: str | None,
    is_zh: bool,
    remote_ssh: bool = False,
    session_directory: Path | None = None,
    per_node_scope: bool = False,
) -> tuple[bool, str]:
    own = _owning_dir(session_directory or seat.session_directory)
    if own is None:
        return (False, "Missing session directory.")
    badge = display_harness_badge(seat.harness)
    base = (
        f"{seat.session_scope_label}/{seat.base_agent}"
        if seat.session_scope_label
        else seat.base_agent
    )
    title = f"[{seat.node_label}] {base}" if (per_node_scope and seat.node_label) else base
    payload = {
        "action": "set_seat_assignment",
        "harness": seat.harness,
        "seat_session_name": seat.session_directory.name if seat.session_directory != own else "",
        "workgroup": seat.workgroup,
        "active_agent": seat.active_agent,
        "profile_id": target_profile_id,
        "model": seat.model,
        "is_mid_conversation": seat.is_mid_conversation,
        "node_label": seat.node_label if per_node_scope else None,
    }
    ok, deferred, _, err = await _pool_act(own, payload, remote_ssh=remote_ssh)
    if not ok:
        return (False, err)
    albl = target_profile_id or ""
    if target_profile_id:
        snap = await asyncio.to_thread(
            load_account_pool_snapshot, own, remote_ssh=remote_ssh, target_harness=seat.harness
        )
        if (v := snap.harnesses.get(seat.harness)) and (
            m := next((p for p in v.profiles if p.profile_id == target_profile_id), None)
        ):
            albl = m.label
    if target_profile_id is None:
        return (
            True,
            _bi(
                is_zh,
                f"已将 {title} 恢复为 {badge} 自动最优分流",
                f"Restored {title} to {badge} automatic routing",
            ),
        )
    if deferred:
        return (
            True,
            _bi(
                is_zh,
                f"已为 {title} 设定 {albl}（下一清洁边界原地生效）",
                f"Pinned {title} to {albl} (applies at next clean boundary)",
            ),
        )
    return (True, _bi(is_zh, f"已将 {title} 切换至 {albl}", f"Assigned {title} to {albl}"))


async def execute_clear_all_seat_assignments(
    harness_key: str, *, session_directory: Path, is_zh: bool, remote_ssh: bool = False
) -> tuple[bool, str]:
    badge = display_harness_badge(harness_key)
    ok, _, _, err = await _pool_act(
        session_directory,
        {"action": "clear_seat_assignments", "harness": harness_key},
        remote_ssh=remote_ssh,
    )
    return (
        (
            True,
            _bi(
                is_zh,
                f"已将 {badge} 全部席位恢复自动分流",
                f"Restored all {badge} seats to auto routing",
            ),
        )
        if ok
        else (False, err)
    )


async def execute_saved_profile_switch(
    profile: SavedAccountProfile, *, session_directory: Path, is_zh: bool, remote_ssh: bool = False
) -> tuple[bool, str]:
    badge = display_harness_badge(profile.harness)
    ok, _, _, err = await _pool_act(
        session_directory,
        {
            "action": "activate_profile",
            "harness": profile.harness,
            "profile_id": profile.profile_id,
        },
        remote_ssh=remote_ssh,
    )
    return (
        (
            True,
            _bi(
                is_zh,
                f"已切换 {badge} 主号 ({profile.label})",
                f"Switched {badge} primary to {profile.label}",
            ),
        )
        if ok
        else (False, err)
    )


async def execute_saved_profile_pool_toggle(
    profile: SavedAccountProfile,
    *,
    session_directory: Path,
    enable: bool,
    is_zh: bool,
    remote_ssh: bool = False,
) -> tuple[bool, str]:
    badge = display_harness_badge(profile.harness)
    ok, _, cnt, err = await _pool_act(
        session_directory,
        {
            "action": "set_profile_enabled",
            "harness": profile.harness,
            "profile_id": profile.profile_id,
            "enabled": enable,
        },
        remote_ssh=remote_ssh,
        zh_val_err="会话并发池至少需保留 1 个启用账号。" if is_zh else None,
    )
    if not ok:
        return (False, err)
    tail = (_bi(is_zh, f"（共启用 {cnt} 个账号）", f" ({cnt} active)")) if cnt > 0 else ""
    if enable:
        return (
            True,
            _bi(
                is_zh,
                f"已将 {profile.label} 加入 {badge} 并发池{tail}",
                f"Enabled {profile.label} in {badge} pool{tail}",
            ),
        )
    return (
        True,
        _bi(
            is_zh,
            f"已从 {badge} 并发池停用 {profile.label}",
            f"Removed {profile.label} from {badge} pool",
        ),
    )


async def execute_saved_profile_delete(
    profile: SavedAccountProfile, *, is_zh: bool
) -> tuple[bool, str]:
    if not await asyncio.to_thread(delete_account_profile, profile.harness, profile.profile_id):
        return False, ""
    return True, _bi(
        is_zh, f"已移除备选账号 {profile.label}", f"Removed saved account {profile.label}"
    )


def resolve_paused_quota_harnesses(
    *,
    pause_diag: PauseDiagnostic | None,
    session_directory: Path | None = None,
    paused_at: float | None = None,
    latest_revision: TaskRevision | None = None,
    default_harness: str = "agy",
    stop_reason: str | None = None,
) -> set[str]:
    if pause_diag is None or pause_diag.kind != "quota" or pause_diag.quota_reset_due:
        return set()
    comb = " ".join(p for p in (stop_reason or "", pause_diag.title, pause_diag.detail) if p)
    rev = (
        {"task_submission": latest_revision.task_submission.model_dump(mode="json")}
        if latest_revision
        else None
    )
    if "per-harness budget reached" in comb.lower():
        return set(
            infer_paused_session_harnesses(
                session_directory,
                stop_reason=comb,
                model_hint=pause_diag.exhausted_model or "",
                default_harness=default_harness,
                revision_payload=rev,
                skip_if_zeroed=True,
            )
        )
    blocked, _, _ = inspect_paused_session_quota_state(
        session_directory,
        stop_reason=comb,
        paused_at=paused_at,
        default_harness=default_harness,
        revision_payload=rev,
        skip_if_zeroed=True,
    )
    return set(blocked)


def _api_key_badge(
    healthy: int, total: int, is_zh: bool, remote: bool = False
) -> tuple[str, str, bool]:
    pref = _bi(is_zh, "远端 ", "Remote ") if remote else ""
    kw = _bi(is_zh, "API Key", "API key")
    if healthy <= 0:
        lbl = _bi(is_zh, f"! {pref}{kw} (0/{total} 可用)", f"! {pref}{kw} (0/{total} usable)")
        return (lbl, COLOR_AMBER, False)
    if total > 1:
        tail = _bi(is_zh, f" ({healthy}/{total} 把分流)", f" ({healthy}/{total} slot-pinned)")
    else:
        tail = ""
    return (f"✓ {pref}{kw}{tail}", COLOR_GREEN, True)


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
    pool_snapshot: AccountPoolSnapshot | None = None,
) -> HarnessAccountStatus:
    """Inspect CLI and multi-account status via unified `AccountPoolSnapshot`."""
    own, norm = _owning_dir(session_directory), normalize_budget_harness_key(harness_key)
    title = HARNESS_PROVIDER_TITLES.get(norm, norm)
    snap = pool_snapshot or load_account_pool_snapshot(
        own, remote_ssh=remote_ssh, owns_local_storage=owns_local_storage, target_harness=norm
    )
    view = snap.harnesses[norm]
    if view.source_mode == "offline_snapshot":
        b = (
            _bi(
                is_zh,
                f"会话快照（{recorded_pool_count} 号并发）",
                f"Session snapshot ({recorded_pool_count} pooled)",
            )
            if recorded_pool_count >= 2
            else _bi(is_zh, "离线会话快照", "Offline session snapshot")
        )
        return HarnessAccountStatus(norm, title, b, "#64748b", False, False)

    paused = (
        paused_on_quota
        if paused_on_quota is not None
        else (
            norm
            in resolve_paused_quota_harnesses(
                pause_diag=pause_diag, session_directory=own, paused_at=paused_at
            )
            if view.source_mode == "local"
            else False
        )
    )
    rem = view.source_mode == "remote_ssh"
    if rem and not view.has_synced_data:
        suf = (
            _bi(is_zh, f"（{recorded_pool_count} 号并发）", f" ({recorded_pool_count} pooled)")
            if recorded_pool_count >= 2
            else ""
        )
        if (
            quota_notice
            and not quota_notice.whole_harness
            and quota_notice.active_fallbacks
            and not paused
        ):
            return HarnessAccountStatus(
                norm,
                title,
                _bi(is_zh, "远端接力运行中", "Remote failover active") + suf,
                COLOR_GREEN,
                False,
                False,
            )
        if quota_notice or paused:
            return HarnessAccountStatus(
                norm,
                title,
                _bi(is_zh, "远端额度用尽", "Remote quota out") + suf,
                COLOR_AMBER,
                False,
                False,
            )
        return HarnessAccountStatus(
            norm,
            title,
            _bi(is_zh, "远端主机管理", "Managed on remote host") + suf,
            "#64748b",
            False,
            False,
        )

    has_keys = view.auth_mode == "api_key" and view.total_key_count > 0
    if has_keys and view.healthy_key_count <= 0:
        lbl, clr, ok = _api_key_badge(0, view.total_key_count, is_zh, rem)
        return HarnessAccountStatus(norm, title, lbl, clr, view.cli_installed, ok)

    exp_oauth = view.auth_mode == "oauth"
    signed = (has_keys and view.healthy_key_count > 0) or (
        view.has_oauth if (exp_oauth and not rem) else view.signed_in
    )
    if not view.cli_installed and not signed:
        return HarnessAccountStatus(
            norm,
            title,
            _bi(
                is_zh,
                "○ 远端未安装" if rem else "○ 未安装",
                "○ Not installed on remote" if rem else "○ Not installed",
            ),
            "#64748b",
            False,
            False,
        )
    if not signed:
        return HarnessAccountStatus(
            norm,
            title,
            _bi(
                is_zh,
                "○ 远端未登录" if rem else "○ 未登录",
                "○ Not signed in on remote" if rem else "○ Not signed in",
            ),
            COLOR_AMBER,
            view.cli_installed,
            False,
        )

    notice = quota_notice
    if notice and not has_keys and not rem:
        _, pgen, _ = active_account_profile_stamp(norm)
        if norm in ISOLATED_PROFILE_HARNESSES:
            ap = next((p for p in view.profiles if p.profile_id == view.active_profile_id), None)
            rot = pgen > 0 or any(
                p.exhausted_models for p in view.profiles if p.profile_id != view.active_profile_id
            )
            exh = ap.exhausted_models if ap else ()
        else:
            ap, rot, exh = None, pgen > 0, profile_exhausted_models(norm, "default")
        if (
            (ap or norm not in ISOLATED_PROFILE_HARNESSES)
            and rot
            and not any(
                any(harness_model_matches_quota_key(norm, m, k) for k, _ in exh)
                for m in (notice.models or (None,))
            )
        ):
            notice = None

    ph = view.pool_health
    starved = bool(ph and ph.has_starved_family)
    if has_keys:
        base, _, _ = _api_key_badge(view.healthy_key_count, view.total_key_count, is_zh, rem)
        suf = ""
    else:
        api_only = not exp_oauth and norm != "pi" and view.has_api_key and not view.has_oauth
        base = (
            _bi(is_zh, f"✓ 远端 {view.node_label}", f"✓ Remote {view.node_label}")
            if rem
            else _bi(
                is_zh,
                "✓ API Key" if api_only else "✓ 已登录",
                "✓ API key" if api_only else "✓ Signed in",
            )
        )
        pc = (
            len(view.enabled_profile_ids)
            if norm in ISOLATED_PROFILE_HARNESSES
            else (recorded_pool_count if rem else 0)
        )
        disp = view.identity
        if pc == 1 and view.profiles:
            only = next(
                (
                    p
                    for p in view.profiles
                    if p.profile_id == next(iter(view.enabled_profile_ids), "")
                ),
                None,
            )
            if only and only.label:
                disp = only.label
        if pc > 1:
            ftxt = (
                ", ".join(
                    f"{fp.family} {fp.healthy_count}/{fp.enabled_count}" for fp in ph.family_pools
                )
                if ph
                else ""
            )
            if ph and starved and not paused:
                ct = (
                    ftxt
                    if len(ph.family_pools) >= 2
                    else _bi(is_zh, f"0/{pc} 可用", f"0/{pc} active")
                )
                pl = _bi(is_zh, f"{pc} 号并发，{ct}", f"{pc} pooled, {ct}")
            elif ph and ph.cooling_count > 0 and ph.healthy_count > 0 and not paused:
                ct = ftxt if len(ph.family_pools) >= 2 else f"{ph.healthy_count}/{pc}"
                pl = _bi(is_zh, f"{pc} 号并发，{ct} 可用已接力", f"{pc} pooled, {ct} relaying")
            else:
                pl = _bi(is_zh, f"{pc} 号并发", f"{pc} pooled")
            suf = f"（{pl}）" if is_zh else f" ({pl})"
        else:
            suf = (
                (f"（{_mask_email(disp, 28)}）" if is_zh else f" ({_mask_email(disp, 28)})")
                if disp
                else ""
            )

    relay_ok = bool(
        not has_keys
        and ph
        and ph.enabled_count >= 2
        and ph.healthy_count > 0
        and not starved
        and not paused
    )
    if (notice is None and not paused and not starved) or relay_ok:
        badge, clr = f"{base}{suf}", COLOR_GREEN
    elif (
        notice
        and not notice.whole_harness
        and notice.active_fallbacks
        and not paused
        and not starved
    ):
        tag = _bi(is_zh, "部分限流，已接力", "partial quota, failover active")
        badge, clr = f"{base}{suf} ({tag})", COLOR_GREEN
    elif starved and notice and not notice.whole_harness and notice.active_fallbacks and not paused:
        badge, clr = (
            f"{base}{suf} ({_bi(is_zh, '部分额度用尽，已切备选模型', 'partial quota out, fallback active')})",
            COLOR_AMBER,
        )
    else:
        badge, clr = (
            f"{base}{suf} ({_bi(is_zh, '额度用尽，需处理', 'quota out, action needed')})",
            COLOR_AMBER,
        )
    return HarnessAccountStatus(norm, title, badge, clr, view.cli_installed, True)


async def open_harness_login_pane(
    harness_key: str, *, mode: LoginLaunchMode, is_zh: bool, root_session_directory: Path
) -> tuple[bool, str]:
    norm = normalize_budget_harness_key(harness_key)
    badge, ts = (
        display_harness_badge(norm),
        active_terminal_session_name(root_session_directory.name),
    )
    lbl, pkey = (_bi(is_zh, f"登录 {badge}", f"login-{badge}")), f"forersi.login.{badge}"
    archive = await asyncio.to_thread(resolve_active_progress_runtime)
    argv = [
        sys.executable,
        "-P",
        "-m",
        "forersi.ui.tui.work_progress.budget.accounts",
        "--harness",
        norm,
        "--mode",
        mode,
        *(["--zh"] if is_zh else []),
        "--term-session",
        ts,
        "--pane-key",
        pkey,
    ]
    with suppress(OSError, subprocess.SubprocessError, ValueError, KeyError):
        for ex in await list_terminal_panes(ts) or ():
            mk = str(ex.get("managed_key") or ex.get("key") or "")
            if mk == pkey or mk.startswith(f"{pkey}."):
                await _pane_action(ts, "close", str(ex.get("pane_id") or ""))
        pane = await ensure_terminal_pane(
            ts,
            key=pkey,
            working_directory=Path(tempfile.gettempdir()),
            workspace_id=(os.environ.get("HERDR_WORKSPACE_ID") or None),
            label=lbl,
            command=argv,
            environment=({"PYTHONPATH": str(archive)} if archive else None),
            tokens={
                "forersi_group": "global",
                "forersi_group_order": "0",
                "forersi_member": lbl,
                "forersi_state": "running",
            },
        )
        await _pane_action(ts, "focus", pane["pane_id"])
        return True, _bi(
            is_zh,
            f"已打开 {badge} 登录窗格，完成后将自动返回。",
            f"Opened {badge} sign-in pane; returns automatically when done.",
        )
    hint = _LOGIN_HINTS[norm]
    return False, _bi(
        is_zh, f"请在终端运行授权命令：{hint}", f"Run `{hint}` in a terminal to sign in."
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
    norm = normalize_budget_harness_key(harness_key)
    badge = display_harness_badge(norm)
    cprov, clbl = (provider or "").strip() or None, (label or "").strip() or None
    suf = f", {clbl}" if clbl else ""
    print(
        _bi(
            is_zh,
            f"── 账号登录 / 添加 ({badge}{suf}) ──\n按 Ctrl+C 可随时取消。\n",
            f"── Account Sign-In ({badge}{suf}) ──\nPress Ctrl+C anytime to cancel.\n",
        ),
        flush=True,
    )
    cancelled, rc = False, 1
    try:
        rcls = get_agent_runtime_class(norm)
        exe = await rcls.ensure_installed()

        async def _sign_in(env: dict[str, str]) -> bool:
            if norm == "pi" and cprov is not None:
                from forersi.agent_runtimes.pi.runtime import PiAgentRuntime

                return await PiAgentRuntime.interactive_sign_in(
                    exe, environment=env, provider=cprov, direct_provider_login=True
                )
            return await rcls.interactive_sign_in(exe, environment=env)

        rc = (
            0
            if await run_isolated_or_default_sign_in(
                norm, _sign_in, force_staged=(mode == "add"), custom_label=clbl
            )
            else 1
        )
    except (KeyboardInterrupt, SystemExit):
        cancelled, rc = True, 130
    finally:
        if not cancelled:
            if term_session and rc != 0:
                with suppress(EOFError, KeyboardInterrupt):
                    input(
                        _bi(
                            is_zh,
                            f"\n! 登录未完成 ({rc})，按回车返回…",
                            f"\n! Sign-in exited ({rc}). Press Enter…",
                        )
                    )
            elif not term_session:
                print(
                    _bi(
                        is_zh,
                        f"\n! 登录未完成 ({rc})。" if rc else "\n✓ 已完成登录。",
                        f"\n! Sign-in exited ({rc})." if rc else "\n✓ Sign-in finished.",
                    ),
                    flush=True,
                )
        if term_session:
            with suppress(OSError, subprocess.SubprocessError, ValueError, KeyError):
                panes = await list_terminal_panes(term_session) or ()
                pid = next(
                    (
                        str(e.get("pane_id") or "")
                        for e in panes
                        if (e.get("managed_key") or e.get("key")) == "forersi.work-progress"
                    ),
                    "",
                )
                lid = next(
                    (
                        str(e.get("pane_id") or "")
                        for e in panes
                        if pane_key and (e.get("managed_key") or e.get("key")) == pane_key
                    ),
                    "",
                )
                await _pane_action(term_session, "focus", pid)
                await _pane_action(term_session, "close", lid)
    return rc


def _mask_email(email: str, max_len: int = 34) -> str:
    s = email.strip()
    if len(s) <= max_len:
        return s
    if "@" not in s:
        return s[: max(4, max_len - 3)] + "…"
    loc, dom = s.split("@", 1)
    keep = max(6, max_len - 3 - len(dom))
    cand = f"{loc[:keep] + '…' if len(loc) > keep else loc}@{dom}"
    return cand[: max(4, max_len - 1)] + "…" if len(cand) > max_len else cand


async def _pane_action(term_session: str, action: Literal["focus", "close"], pane_id: str) -> None:
    if not pane_id:
        return
    with suppress(OSError, subprocess.CalledProcessError):
        if await call_terminal_rpc(term_session, f"pane.{action}", {"pane_id": pane_id}) is None:
            await run_terminal(["pane", action, pane_id], term_session, capture_output=True)


def _owning_dir(session_directory: Path | None) -> Path | None:
    if session_directory is None:
        return None
    root = resolve_root_owning_session_dir(session_directory)
    return read_parent_outer_session_dir(root) or root


def main() -> int:
    parser = argparse.ArgumentParser(prog="forersi-login-runner")
    parser.add_argument("--harness", required=True)
    parser.add_argument("--mode", choices=("login", "add"), default="login")
    parser.add_argument("--zh", action="store_true")
    parser.add_argument("--term-session", default=None)
    parser.add_argument("--pane-key", default=None)
    parser.add_argument("--provider", default=None)
    parser.add_argument("--label", default=None)
    a = parser.parse_args()
    try:
        return asyncio.run(
            run_login_flow(
                a.harness,
                mode=a.mode,
                is_zh=bool(a.zh),
                term_session=a.term_session,
                pane_key=a.pane_key,
                provider=a.provider,
                label=a.label,
            )
        )
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
