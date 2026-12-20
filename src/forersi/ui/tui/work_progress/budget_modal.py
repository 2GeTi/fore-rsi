# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-LLM modal hub for backend accounts, directory-isolated profiles, role models, and budgets."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import ClassVar

from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Static

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    activate_account_profile,
    active_account_profile_id,
    delete_account_profile,
    read_json_dict,
    sign_out_active_profile,
)
from forersi.agent_runtimes.quota_monitor import refresh_account
from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    format_token_count,
    format_usd,
)
from forersi.config import AgentConfig, UiLanguage, WorkflowConfig
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.exploration_pool import format_seconds
from forersi.workflow_runtimes.quota_recovery import (
    effective_quota_auto_resume_enabled,
    read_saved_paused_at_epoch,
    spawn_detached_host_guardian,
    spawn_detached_quota_resume_watcher,
    stop_detached_recovery_helpers,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_location import is_remote_ssh_mirror_directory
from forersi.workflow_runtimes.task import HarnessBudget, Task
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from .agent_team_graph import QuotaNoticeSnapshot
from .budget_accounts import (
    HarnessAccountStatus,
    SavedProfileButton,
    SavedProfileDeleteButton,
    SavedProfileRow,
    bracket_button_label,
    open_harness_login_pane,
    probe_harness_account_status,
    resolve_paused_quota_harnesses,
)
from .budget_specs import (
    ALL_HARNESS_KEYS,
    DEFAULT_HARNESS_MODELS,
    LEAD_REVIEW_ROLES,
    count_active_role_slots,
    format_account_quota,
    format_allocation_spec,
    format_duration_input,
    format_token_input,
    parse_duration_input,
    parse_role_allocations_spec,
    parse_token_input,
    parse_usd_input,
)
from .i18n import (
    COLOR_AMBER,
    COLOR_ROSE,
    PauseDiagnostic,
    display_harness_badge,
    localize_role_noun,
)

__all__ = [
    "BudgetHarnessModal",
    "BudgetModalOutcome",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class BudgetModalOutcome:
    """Result returned to `WorkProgressApp` when `BudgetHarnessModal` closes."""

    saved: bool
    resume_requested: bool
    message: str = ""
    target_session_dir: Path | None = None
    switch_session_dir: Path | None = None


class BudgetHarnessModal(ModalScreen[BudgetModalOutcome | None]):
    """Zero-LLM modal hub for backend accounts, saved profiles, role models, and budgets."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("b", "cancel", "Cancel", show=False),
    ]

    CSS = """
    BudgetHarnessModal {
        align: center middle;
        background: transparent;
        #budget-dialog {
            width: 116;
            max-width: 98%;
            height: 90%;
            max-height: 40;
            background: $background;
            color: $foreground;
            border: round #64748b;
            padding: 1 2;
        }
        #budget-title-row {
            height: 1;
            margin-bottom: 1;
            align-vertical: middle;
        }
        #budget-title {
            width: 1fr;
            min-width: 0;
            overflow: hidden;
            text-wrap: nowrap;
            text-overflow: ellipsis;
            text-style: bold;
        }
        #budget-banner {
            margin-bottom: 1;
        }
        #budget-scroll {
            height: 1fr;
        }
        .section-header-row {
            height: 1;
            margin-top: 1;
            margin-bottom: 1;
            align-vertical: middle;
        }
        .section-title {
            width: 1fr;
            min-width: 0;
            overflow: hidden;
            text-wrap: nowrap;
            text-overflow: ellipsis;
            text-style: bold;
        }
        .field-row, .account-row, .cap-row {
            height: 1;
            margin-bottom: 1;
            align-vertical: middle;
        }
        .profile-row {
            height: auto;
            margin-bottom: 1;
        }
        .profile-chip {
            height: auto;
            width: auto;
        }
        .account-provider {
            width: 22;
            min-width: 0;
            overflow: hidden;
            text-wrap: nowrap;
            text-overflow: ellipsis;
            height: 1;
            text-style: bold;
            content-align: left middle;
        }
        .account-status {
            width: 1fr;
            min-width: 0;
            height: 1;
            overflow: hidden;
            content-align: left middle;
        }
        .field-label {
            width: 19;
            color: $text-muted;
            content-align: left middle;
            height: 1;
        }
        .cap-label {
            width: 26;
            color: $text-muted;
            height: 1;
            content-align: left middle;
        }
        .account-quota {
            display: none;
            margin: 0 0 1 2;
        }
        #per-backend-caps-box {
            height: auto;
            margin-bottom: 1;
        }
        Input,
        Input:hover,
        Input:focus,
        Input.-invalid,
        Input.-invalid:focus {
            height: 1;
            min-height: 1;
            border: none !important;
            padding: 0 1;
            background: $surface !important;
            color: $foreground !important;
            text-style: none;
        }
        Input:focus,
        Input.-invalid:focus {
            background: $panel !important;
            color: $foreground !important;
            text-style: bold;
        }
        Input > .input--placeholder {
            color: $text-muted !important;
        }
        Input > .input--cursor {
            background: #2563eb !important;
            color: #ffffff !important;
        }
        Button {
            width: auto;
            min-width: 0;
            padding: 0;
        }
        Button,
        Button:hover,
        Button:focus,
        Button.-active,
        Button.-default {
            height: 1;
            min-height: 1;
            border: none !important;
            tint: transparent;
            text-style: bold !important;
        }
        *:disabled,
        *:disabled:can-focus {
            opacity: 1 !important;
            text-opacity: 1 !important;
        }
        #preset-bar {
            layout: horizontal;
            height: auto;
            margin-bottom: 1;
        }
        #preset-bar.-stacked {
            layout: vertical;
        }
        .preset-cluster {
            width: auto;
            height: 1;
        }
        #preset-bar.-stacked > #preset-aux-row {
            margin-top: 1;
        }
        .preset-btn {
            margin-right: 1;
            background: $surface !important;
            color: $foreground !important;
        }
        .preset-btn:hover,
        .preset-btn:focus,
        .preset-btn.-active {
            background: #2563eb !important;
            color: #ffffff !important;
        }
        .compact-input {
            width: 18;
        }
        .harness-input {
            width: 16;
            margin-right: 1;
        }
        .role-input {
            width: 1fr;
        }
        .role-count {
            width: 4;
            height: 1;
            content-align: center middle;
            color: #2f6fed;
            text-style: bold;
        }
        .quick-btn {
            margin-left: 1;
            background: $surface !important;
            color: $foreground !important;
        }
        .quick-btn:hover,
        .quick-btn:focus,
        .quick-btn.-active {
            background: #2563eb !important;
            color: #ffffff !important;
        }
        .step-btn {
            width: 5;
            min-width: 5;
            margin-left: 1;
            background: $surface !important;
            color: $foreground !important;
        }
        .step-btn:hover,
        .step-btn:focus,
        .step-btn.-active {
            background: #2563eb !important;
            color: #ffffff !important;
        }
        .login-btn {
            width: 12;
            min-width: 12;
            margin-left: 1;
            background: $surface !important;
            color: #2f6fed !important;
        }
        .login-btn:hover,
        .login-btn:focus,
        .login-btn.-active {
            background: #2563eb !important;
            color: #ffffff !important;
        }
        .logout-slot {
            width: 12;
            min-width: 12;
            margin-left: 1;
            background: $surface !important;
            color: $text-muted !important;
        }
        .logout-slot:hover,
        .logout-slot:focus,
        .logout-slot.-active {
            background: #e11d48 !important;
            color: #ffffff !important;
        }
        .logout-spacer {
            width: 12;
            min-width: 12;
            height: 1;
            margin-left: 1;
        }
        #budget-error {
            color: #e11d48;
            height: auto;
        }
        #budget-footer {
            height: 1;
            margin-top: 1;
            align-horizontal: right;
        }
        #budget-footer > Button {
            margin-left: 1;
            height: 1;
            padding: 0 1;
            border: none !important;
        }
        #btn-save-resume,
        #btn-save-live {
            background: #2563eb !important;
            color: #ffffff !important;
        }
        #btn-save-resume:hover,
        #btn-save-resume:focus,
        #btn-save-resume.-active,
        #btn-save-live:hover,
        #btn-save-live:focus,
        #btn-save-live.-active {
            background: #1d4ed8 !important;
            color: #ffffff !important;
        }
        #btn-save-only {
            background: $panel !important;
            color: $foreground !important;
        }
        #btn-save-only:hover,
        #btn-save-only:focus,
        #btn-save-only.-active {
            background: #2563eb !important;
            color: #ffffff !important;
        }
        #btn-cancel {
            background: $surface !important;
            color: $text-muted !important;
        }
        #btn-cancel:hover,
        #btn-cancel:focus,
        #btn-cancel.-active {
            background: $panel !important;
            color: $foreground !important;
        }
        Button:disabled,
        Button:disabled:hover,
        Button:disabled:focus,
        Button:disabled.-active,
        #budget-footer > Button:disabled,
        #budget-footer > Button:disabled:hover,
        #budget-footer > Button:disabled:focus {
            height: 1;
            min-height: 1;
            border: none !important;
            tint: transparent;
            background: $surface !important;
            color: $text-disabled !important;
            text-style: dim !important;
        }
    }
    """

    def __init__(
        self,
        *,
        session_directory: Path,
        output_dir: Path,
        language: UiLanguage,
        usage_summary: SessionUsageSummary,
        workflow_state: WorkflowState | None,
        pause_diag: PauseDiagnostic | None,
        quota_notices: tuple[QuotaNoticeSnapshot, ...] = (),
        root_session_directory: Path | None = None,
        child_session_directories: Sequence[Path] = (),
        fallback_auto_resume: bool = False,
    ) -> None:
        """Load task revision, account statuses, and isolated profiles for `session_directory`."""
        super().__init__()
        self.session_directory = session_directory.resolve()
        self.root_session_directory = (root_session_directory or session_directory).resolve()
        self.child_session_directories = tuple(path.resolve() for path in child_session_directories)
        self.output_dir = output_dir
        self.language = language
        self.usage_summary = usage_summary
        self.workflow_state = workflow_state
        self.pause_diag = pause_diag
        self.quota_notices = quota_notices
        self.task_store = Task(self.session_directory, auto_start_clock=False)
        self.latest_revision = self.task_store.current_task
        self.auto_resume_on_quota = effective_quota_auto_resume_enabled(
            self.session_directory,
            fallback_enabled=fallback_auto_resume,
        )
        self.default_harness = self.read_default_harness()
        self.remote_ssh_target = self.read_remote_ssh_target()
        self.is_remote_ssh = self.remote_ssh_target is not None
        self.role_keys: list[str] = (
            list(self.latest_revision.task_submission.agent_team.roles.keys())
            if self.latest_revision is not None
            else []
        )
        self.caps_expanded = bool(
            self.latest_revision is not None
            and self.latest_revision.task_submission.constraints.harness_budgets
        )
        paused_harnesses = self.current_paused_quota_harnesses()
        self.account_statuses: dict[str, HarnessAccountStatus] = {
            harness_key: probe_harness_account_status(
                harness_key,
                is_zh=(language == "zh"),
                quota_notice=next(
                    (notice for notice in quota_notices if notice.harness == harness_key),
                    None,
                ),
                pause_diag=pause_diag,
                paused_on_quota=(harness_key in paused_harnesses),
                remote_ssh=self.is_remote_ssh,
            )
            for harness_key in ALL_HARNESS_KEYS
        }

    @property
    def is_zh(self) -> bool:
        """Return `True` when rendering Simplified Chinese copy."""
        return self.language == "zh"

    def current_paused_quota_harnesses(self) -> set[str]:
        """Return normalized harness keys currently paused on rolling quota."""
        workflow_record = read_json_dict(
            WorkflowRunner.runtime_directory(self.session_directory)
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        raw_stop_reason = str(workflow_record.get("stop_reason") or "").strip() or None
        return resolve_paused_quota_harnesses(
            pause_diag=self.pause_diag,
            session_directory=self.session_directory,
            paused_at=read_saved_paused_at_epoch(self.session_directory),
            latest_revision=self.latest_revision,
            default_harness=self.default_harness,
            stop_reason=raw_stop_reason,
        )

    def read_default_harness(self) -> str:
        """Read the session's primary `harness` key from `runtime/workflow.json`."""
        workflow_record = read_json_dict(
            WorkflowRunner.runtime_directory(self.session_directory)
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        return str(workflow_record.get("harness") or AgentConfig.harness)

    def read_remote_ssh_target(self) -> str | None:
        """Return the `--ssh` host label when viewing a remote SSH mirror session, else `None`."""
        for directory in (self.session_directory, self.root_session_directory):
            record = read_json_dict(
                WorkflowRunner.runtime_directory(directory) / WorkflowConfig.SESSION_RECORD_NAME
            )
            target = str(record.get("remote_ssh_target") or "").strip()
            if target:
                return target
            if is_remote_ssh_mirror_directory(directory, record):
                return "SSH"
        return None

    def alternate_session_target(self) -> Path | None:
        """Return the active child session (when on outer RSI) or root session (when on child)."""
        if self.session_directory != self.root_session_directory:
            return self.root_session_directory
        for child_directory in self.child_session_directories:
            if child_directory != self.session_directory and child_directory.is_dir():
                return child_directory
        return None

    def primary_login_button_label(self, harness_key: str, *, signed_in: bool) -> Text:
        """Return `[+ Account]` / `[Switch]` when signed in, or `[Sign in]` when signed out."""
        if not signed_in:
            return bracket_button_label("登录" if self.is_zh else "Sign in")
        if harness_key in ISOLATED_PROFILE_HARNESSES:
            return bracket_button_label("+ 账号" if self.is_zh else "+ Account")
        return bracket_button_label("换号" if self.is_zh else "Switch")

    def render_account_status(self, harness_key: str) -> Text:
        """Render signed-in badge, email/provider identity, and cumulative spend for `harness_key`."""
        account_status = self.account_statuses[harness_key]
        harness_usage = self.usage_summary.by_harness.get(harness_key, TokenUsage())
        status_text = Text(no_wrap=True)
        status_text.append(
            account_status.status_badge,
            style=f"bold {account_status.status_color}",
        )
        if harness_usage.total_tokens > 0 or harness_usage.cost_usd > 0:
            status_text.append(
                f"   {format_usd(harness_usage.cost_usd)} · {format_token_count(harness_usage.total_tokens)}",
                style="dim",
            )
        return status_text

    def on_mount(self) -> None:
        """Consult the quota cache only when this panel is opened and fit preset rows."""
        self.sync_preset_bar_layout()
        self.query_subscription_quota()

    def on_resize(self, event: events.Resize) -> None:
        """Stack role-preset button clusters cleanly on narrow panes (`width < 98`)."""
        self.sync_preset_bar_layout(event.size.width)

    def sync_preset_bar_layout(self, viewport_width: int | None = None) -> None:
        """Keep all 7 role-preset buttons on 1 row when wide (`>= 98`) and 2 unclipped rows when narrow."""
        width = viewport_width if viewport_width is not None else self.size.width
        with suppress(Exception):
            self.query_one("#preset-bar", Container).set_class(width < 98, "-stacked")

    def query_subscription_quota(self, *, force: bool = False) -> None:
        """Refresh quota readings for all installed, signed-in harnesses."""
        if self.is_remote_ssh:
            return
        for harness in ALL_HARNESS_KEYS:
            self.query_account_quota(harness, force=force)

    def query_account_quota(self, harness: str, *, force: bool) -> None:
        """Launch or replace the asynchronous quota worker for `harness`."""
        status = self.account_statuses[harness]
        if not status.cli_installed or not status.signed_in:
            self.clear_account_quota(harness)
            return
        self.run_worker(
            self.show_account_quota(harness, time() if force else 0),
            group=f"account-quota-{harness}",
            exclusive=True,
        )

    def clear_account_quota(self, harness: str) -> None:
        """Cancel in-flight quota checks and hide `#quota-<harness>`."""
        self.workers.cancel_group(self, f"account-quota-{harness}")
        self.query_one(f"#quota-{harness}", Static).display = False

    async def show_account_quota(self, harness: str, requested: float) -> None:
        """Display the active profile's quota windows without mutating task budgets."""
        label = self.query_one(f"#quota-{harness}", Static)
        label.display = False

        def checking() -> None:
            label.update("正在查询额度…" if self.is_zh else "Checking quota…")
            label.display = True

        profile_id = (
            active_account_profile_id(harness) if harness in ISOLATED_PROFILE_HARNESSES else None
        )
        try:
            quota = await refresh_account(
                self.session_directory,
                harness,
                profile_id=profile_id,
                root_session_directory=self.root_session_directory,
                requested=requested,
                on_checking=checking,
            )
            if quota is None:
                label.display = False
                return
            text = format_account_quota(quota, is_zh=self.is_zh)
        except (OSError, ValueError, OverflowError):
            text = ""
        label.update(Text(text or ("额度未知" if self.is_zh else "Quota unknown")))
        label.display = True

    def caps_toggle_label(self) -> Text:
        """Return the bracketed label for the collapsible per-backend cap toggle."""
        if self.is_zh:
            return bracket_button_label("− 收起分项限额" if self.caps_expanded else "+ 分项限额")
        return bracket_button_label(
            "− Hide per-backend caps" if self.caps_expanded else "+ Per-backend caps"
        )

    def auto_resume_toggle_label(self) -> Text:
        """Return the bracketed state label for the rolling-quota auto-resume toggle."""
        if self.is_zh:
            return bracket_button_label("✓ 已开启" if self.auto_resume_on_quota else "○ 已关闭")
        return bracket_button_label("✓ Enabled" if self.auto_resume_on_quota else "○ Disabled")

    def compose(self) -> ComposeResult:
        """Build the centered account, multi-account profile, role allocation, and budget dialog."""
        is_zh = self.is_zh
        session_label = WorkflowRunner.display_session_name(self.session_directory)
        title = (
            f"账号、模型与预算 ({session_label})"
            if is_zh
            else f"Accounts, Models & Budgets ({session_label})"
        )
        alternate_target = self.alternate_session_target()
        with Vertical(id="budget-dialog"):
            with Horizontal(id="budget-title-row"):
                yield Static(title, id="budget-title")
                if alternate_target is not None:
                    is_to_root = alternate_target == self.root_session_directory
                    alternate_label = WorkflowRunner.display_session_name(alternate_target)
                    switch_raw = (
                        (
                            f"⇄ 父会话 {alternate_label}"
                            if is_to_root
                            else f"⇄ 子会话 {alternate_label}"
                        )
                        if is_zh
                        else (
                            f"⇄ Parent {alternate_label}"
                            if is_to_root
                            else f"⇄ Child {alternate_label}"
                        )
                    )
                    yield Button(
                        bracket_button_label(switch_raw),
                        id="btn-switch-target-session",
                        classes="quick-btn",
                    )
                if not self.is_remote_ssh:
                    yield Button(
                        bracket_button_label("↻ 刷新状态" if is_zh else "↻ Refresh"),
                        id="btn-refresh-auth",
                        classes="quick-btn",
                    )
            if self.pause_diag is not None and self.pause_diag.kind in (
                "fault",
                "deadline",
                "budget",
            ):
                banner_color = COLOR_ROSE if self.pause_diag.kind == "fault" else COLOR_AMBER
                banner = Text()
                headline = self.pause_diag.short_masthead or self.pause_diag.title
                banner.append(f"! {headline}", style=f"bold {banner_color}")
                if self.pause_diag.kind == "fault" and self.pause_diag.detail:
                    banner.append(f"{'：' if is_zh else ': '}{self.pause_diag.detail}")
                yield Static(banner, id="budget-banner")

            submission = (
                self.latest_revision.task_submission if self.latest_revision is not None else None
            )
            normalized_harness_budgets = (
                submission.constraints.normalized_harness_budgets()
                if submission is not None
                else {}
            )

            with VerticalScroll(id="budget-scroll"):
                with Horizontal(classes="section-header-row"):
                    yield Static(
                        "1. 后端账号与多账号切换" if is_zh else "1. Backend accounts & profiles",
                        classes="section-title",
                    )
                    if submission is not None:
                        yield Button(
                            self.caps_toggle_label(),
                            id="btn-toggle-backend-caps",
                            classes="quick-btn",
                        )

                if self.is_remote_ssh:
                    remote_note = (
                        f"当前连接远端主机 ({self.remote_ssh_target})，账号登录与多账号切换请在远端主机操作；下方模型配额与预算修改会同步至远端。"
                        if is_zh
                        else f"Connected to remote host ({self.remote_ssh_target}); manage account sign-in and profile switching on the remote host. Role and budget edits below sync to the remote session."
                    )
                    yield Static(Text(remote_note, style="dim"), id="remote-ssh-account-note")
                    for harness_key in ALL_HARNESS_KEYS:
                        account_status = self.account_statuses[harness_key]
                        with Horizontal(classes="account-row"):
                            yield Static(account_status.provider_title, classes="account-provider")
                            yield Static(
                                self.render_account_status(harness_key),
                                id=f"acct-head-{harness_key}",
                                classes="account-status",
                            )
                else:
                    for harness_key in ALL_HARNESS_KEYS:
                        account_status = self.account_statuses[harness_key]
                        supports_sign_out = harness_key in ISOLATED_PROFILE_HARNESSES
                        logout_spacer = Static(
                            "",
                            id=f"spacer-logout-{harness_key}",
                            classes="logout-spacer",
                        )
                        logout_spacer.display = (not supports_sign_out) or (
                            not account_status.signed_in
                        )
                        with Horizontal(classes="account-row"):
                            yield Static(account_status.provider_title, classes="account-provider")
                            yield Static(
                                self.render_account_status(harness_key),
                                id=f"acct-head-{harness_key}",
                                classes="account-status",
                            )
                            yield Button(
                                self.primary_login_button_label(
                                    harness_key, signed_in=account_status.signed_in
                                ),
                                id=f"btn-login-{harness_key}",
                                classes="login-btn",
                            )
                            if supports_sign_out:
                                logout_button = Button(
                                    bracket_button_label("退出" if is_zh else "Sign out"),
                                    id=f"btn-logout-{harness_key}",
                                    classes="logout-slot",
                                )
                                logout_button.display = account_status.signed_in
                                yield logout_button
                            yield logout_spacer

                        yield Static(id=f"quota-{harness_key}", classes="account-quota")
                        if harness_key in ISOLATED_PROFILE_HARNESSES:
                            yield SavedProfileRow(harness_key, is_zh=is_zh)

                if submission is not None:
                    caps_box = Vertical(id="per-backend-caps-box")
                    caps_box.display = self.caps_expanded
                    with caps_box:
                        for harness_key in ALL_HARNESS_KEYS:
                            harness_budget = normalized_harness_budgets.get(harness_key)
                            account_status = self.account_statuses[harness_key]
                            with Horizontal(classes="cap-row"):
                                yield Static(
                                    f"  {account_status.provider_title}",
                                    classes="cap-label",
                                )
                                cost_input = Input(
                                    value=f"{harness_budget.cost_budget:g}"
                                    if (harness_budget and harness_budget.cost_budget is not None)
                                    else "",
                                    placeholder="USD 不限" if is_zh else "USD unlimited",
                                    id=f"in-hcost-{harness_key}",
                                    classes="harness-input",
                                )
                                cost_input.display = self.caps_expanded
                                yield cost_input
                                token_input = Input(
                                    value=format_token_input(
                                        harness_budget.token_budget if harness_budget else None
                                    ),
                                    placeholder="Token 不限" if is_zh else "Tokens unlimited",
                                    id=f"in-htok-{harness_key}",
                                    classes="harness-input",
                                )
                                token_input.display = self.caps_expanded
                                yield token_input

                if submission is None:
                    yield Static(
                        "完成上方账号登录后返回即可启动任务。"
                        if is_zh
                        else "Sign in above and return to start the session.",
                        classes="field-label",
                    )
                else:
                    with Horizontal(classes="section-header-row"):
                        yield Static(
                            "2. 角色并发与模型" if is_zh else "2. Role concurrency & models",
                            classes="section-title",
                        )
                    with Container(id="preset-bar"):
                        with Horizontal(id="preset-primary-row", classes="preset-cluster"):
                            for preset_id, preset_label in (
                                ("preset-switch-agy", "用 agy" if is_zh else "Use agy"),
                                ("preset-agy-hybrid", "1C+Neon"),
                                ("preset-switch-codex", "用 Codex" if is_zh else "Use Codex"),
                                ("preset-switch-claude", "用 Claude" if is_zh else "Use Claude"),
                            ):
                                yield Button(
                                    bracket_button_label(preset_label),
                                    id=preset_id,
                                    classes="preset-btn",
                                )
                        with Horizontal(id="preset-aux-row", classes="preset-cluster"):
                            for preset_id, preset_label in (
                                ("quick-standby-codex", "+Codex"),
                                ("quick-standby-claude", "+Claude"),
                                ("quick-prune-zero", "清 x0" if is_zh else "Drop x0"),
                            ):
                                yield Button(
                                    bracket_button_label(preset_label),
                                    id=preset_id,
                                    classes="preset-btn",
                                )

                    for role_index, role_name in enumerate(self.role_keys):
                        allocations = submission.agent_team.roles[role_name]
                        display_role = localize_role_noun(role_name, "zh") if is_zh else role_name
                        with Horizontal(classes="field-row"):
                            yield Label(display_role, classes="field-label")
                            yield Input(
                                value=format_allocation_spec(
                                    allocations,
                                    default_harness=self.default_harness,
                                ),
                                id=f"in-role-{role_index}",
                                classes="role-input",
                            )
                            yield Button(
                                Text("[−]"), id=f"role-dec-{role_index}", classes="step-btn"
                            )
                            yield Static(
                                count_active_role_slots(allocations),
                                id=f"role-count-{role_index}",
                                classes="role-count",
                            )
                            yield Button(
                                Text("[+]"), id=f"role-inc-{role_index}", classes="step-btn"
                            )

                    constraints = submission.constraints
                    total_usage = self.usage_summary.total
                    elapsed_str = format_seconds(round(self.task_store.elapsed_seconds))
                    spent_str = format_usd(total_usage.cost_usd)
                    token_str = format_token_count(total_usage.total_tokens)
                    with Horizontal(classes="section-header-row"):
                        yield Static(
                            (
                                f"3. 时长与总预算（已运行 {elapsed_str}，{spent_str} · {token_str} Token）"
                                if is_zh
                                else f"3. Session limits ({elapsed_str}, {spent_str} · {token_str} tokens)"
                            ),
                            classes="section-title",
                        )

                    with Horizontal(classes="field-row"):
                        yield Label(
                            "运行时间上限" if is_zh else "Time limit",
                            classes="field-label",
                        )
                        yield Input(
                            value=format_duration_input(constraints.time_budget),
                            placeholder="不限" if is_zh else "Unlimited",
                            id="in-time-budget",
                            classes="compact-input",
                        )
                        yield Button(
                            bracket_button_label("+2h"), id="bump-time-2h", classes="quick-btn"
                        )
                        yield Button(
                            bracket_button_label("+6h"), id="bump-time-6h", classes="quick-btn"
                        )
                        yield Button(
                            bracket_button_label("不限" if is_zh else "None"),
                            id="clear-time",
                            classes="quick-btn",
                        )

                    with Horizontal(classes="field-row"):
                        yield Label(
                            "总费用上限 (USD)" if is_zh else "Total USD cap",
                            classes="field-label",
                        )
                        yield Input(
                            value=f"{constraints.cost_budget:g}"
                            if constraints.cost_budget is not None
                            else "",
                            placeholder="不限" if is_zh else "Unlimited",
                            id="in-cost-budget",
                            classes="compact-input",
                        )
                        yield Button(
                            bracket_button_label("+$200"), id="bump-cost-200", classes="quick-btn"
                        )
                        yield Button(
                            bracket_button_label("+$500"), id="bump-cost-500", classes="quick-btn"
                        )
                        yield Button(
                            bracket_button_label("不限" if is_zh else "None"),
                            id="clear-cost",
                            classes="quick-btn",
                        )

                    with Horizontal(classes="field-row"):
                        yield Label(
                            "总 Token 上限" if is_zh else "Total token cap",
                            classes="field-label",
                        )
                        yield Input(
                            value=format_token_input(constraints.token_budget),
                            placeholder="不限" if is_zh else "Unlimited",
                            id="in-token-budget",
                            classes="compact-input",
                        )
                        yield Button(
                            bracket_button_label("+500M"),
                            id="bump-token-500m",
                            classes="quick-btn",
                        )
                        yield Button(
                            bracket_button_label("+2B"), id="bump-token-2b", classes="quick-btn"
                        )
                        yield Button(
                            bracket_button_label("不限" if is_zh else "None"),
                            id="clear-token",
                            classes="quick-btn",
                        )

                    with Horizontal(classes="field-row"):
                        yield Label(
                            "额度重置自动续跑" if is_zh else "Quota auto-resume",
                            classes="field-label",
                        )
                        yield Button(
                            self.auto_resume_toggle_label(),
                            id="toggle-quota-autoresume",
                            classes="quick-btn",
                        )

            yield Static("", id="budget-error")
            with Horizontal(id="budget-footer"):
                if self.latest_revision is None:
                    yield Button(
                        bracket_button_label("关闭 (Esc)" if is_zh else "Close (Esc)"),
                        id="btn-cancel",
                    )
                else:
                    yield Button(
                        bracket_button_label("取消 (Esc)" if is_zh else "Cancel (Esc)"),
                        id="btn-cancel",
                    )
                    if self.workflow_state == WorkflowState.RUNNING:
                        yield Button(
                            bracket_button_label("保存并热生效" if is_zh else "Save & Apply Live"),
                            id="btn-save-live",
                        )
                    else:
                        yield Button(
                            bracket_button_label("仅保存" if is_zh else "Save Only"),
                            id="btn-save-only",
                        )
                        yield Button(
                            bracket_button_label(
                                "▶ 保存并恢复运行" if is_zh else "▶ Save & Resume"
                            ),
                            id="btn-save-resume",
                        )

    def action_cancel(self) -> None:
        """Dismiss the modal without persisting changes."""
        self.dismiss(None)

    @on(Input.Changed)
    def handle_role_input_changed(self, event: Input.Changed) -> None:
        """Live-update the active slot counter when a role allocation input changes."""
        input_id = event.input.id or ""
        if not input_id.startswith("in-role-") or self.latest_revision is None:
            return
        with suppress(ValueError, Exception):
            role_index = int(input_id.removeprefix("in-role-"))
            role_name = self.role_keys[role_index]
            parsed_allocations = parse_role_allocations_spec(
                event.value,
                default_harness=self.default_harness,
                prior_allocations=self.latest_revision.task_submission.agent_team.roles[role_name],
            )
            self.query_one(f"#role-count-{role_index}", Static).update(
                count_active_role_slots(parsed_allocations)
            )

    @on(Button.Pressed)
    async def handle_button(self, event: Button.Pressed) -> None:
        """Dispatch account, isolated profile, role preset, budget, and save actions."""
        button_id = event.button.id or ""
        if button_id == "btn-cancel":
            self.dismiss(None)
            return
        if button_id == "btn-switch-target-session":
            if (alternate_target := self.alternate_session_target()) is not None:
                self.dismiss(
                    BudgetModalOutcome(
                        saved=False,
                        resume_requested=False,
                        switch_session_dir=alternate_target,
                    )
                )
            return
        if button_id == "btn-refresh-auth":
            if not self.is_remote_ssh:
                await self.refresh_account_statuses()
                self.query_subscription_quota(force=True)
            return
        if button_id == "btn-toggle-backend-caps":
            self.caps_expanded = not self.caps_expanded
            self.query_one("#per-backend-caps-box", Vertical).display = self.caps_expanded
            for harness_key in ALL_HARNESS_KEYS:
                self.query_one(f"#in-hcost-{harness_key}", Input).display = self.caps_expanded
                self.query_one(f"#in-htok-{harness_key}", Input).display = self.caps_expanded
            self.query_one("#btn-toggle-backend-caps", Button).label = self.caps_toggle_label()
            return
        if isinstance(event.button, SavedProfileButton):
            if self.is_remote_ssh:
                return
            profile = event.button.profile
            harness_key = profile.harness
            if await asyncio.to_thread(activate_account_profile, harness_key, profile.profile_id):
                self.clear_account_quota(harness_key)
                await self.refresh_account_statuses()
                self.query_account_quota(harness_key, force=True)
                notice_text = (
                    f"已切换 {display_harness_badge(harness_key)} 账号 ({profile.label})"
                    if self.is_zh
                    else f"Switched {display_harness_badge(harness_key)} account to {profile.label}"
                )
                self.app.notify(notice_text, timeout=4.0, markup=False)
            return
        if isinstance(event.button, SavedProfileDeleteButton):
            if self.is_remote_ssh:
                return
            profile = event.button.profile
            if await asyncio.to_thread(delete_account_profile, profile.harness, profile.profile_id):
                await self.refresh_account_statuses()
                notice_text = (
                    f"已移除备选账号 {profile.label}"
                    if self.is_zh
                    else f"Removed saved account {profile.label}"
                )
                self.app.notify(notice_text, timeout=4.0, markup=False)
            return
        if button_id.startswith("btn-login-"):
            if self.is_remote_ssh:
                return
            harness_key = button_id.removeprefix("btn-login-")
            signed_in = self.account_statuses[harness_key].signed_in
            mode = "add" if (signed_in and harness_key in ISOLATED_PROFILE_HARNESSES) else "login"
            launched, message = await open_harness_login_pane(
                harness_key,
                mode=mode,
                is_zh=self.is_zh,
                root_session_directory=self.root_session_directory,
            )
            if launched:
                self.dismiss(
                    BudgetModalOutcome(saved=False, resume_requested=False, message=message)
                )
            else:
                self.query_one("#budget-error", Static).update(message)
            return
        if button_id.startswith("btn-logout-"):
            if self.is_remote_ssh:
                return
            harness_key = button_id.removeprefix("btn-logout-")
            await asyncio.to_thread(sign_out_active_profile, harness_key)
            self.clear_account_quota(harness_key)
            await self.refresh_account_statuses()
            return
        if button_id.startswith("role-dec-"):
            self.adjust_role_concurrency(int(button_id.removeprefix("role-dec-")), -1)
            return
        if button_id.startswith("role-inc-"):
            self.adjust_role_concurrency(int(button_id.removeprefix("role-inc-")), 1)
            return
        if button_id == "bump-time-2h":
            self.bump_time_hours(2.0)
            return
        if button_id == "bump-time-6h":
            self.bump_time_hours(6.0)
            return
        if button_id == "clear-time":
            self.query_one("#in-time-budget", Input).value = ""
            return
        if button_id == "bump-cost-200":
            self.bump_cost_usd(200.0)
            return
        if button_id == "bump-cost-500":
            self.bump_cost_usd(500.0)
            return
        if button_id == "clear-cost":
            self.query_one("#in-cost-budget", Input).value = ""
            return
        if button_id == "bump-token-500m":
            self.bump_tokens(500_000_000)
            return
        if button_id == "bump-token-2b":
            self.bump_tokens(2_000_000_000)
            return
        if button_id == "clear-token":
            self.query_one("#in-token-budget", Input).value = ""
            return
        if button_id == "toggle-quota-autoresume":
            self.auto_resume_on_quota = not self.auto_resume_on_quota
            self.query_one(
                "#toggle-quota-autoresume", Button
            ).label = self.auto_resume_toggle_label()
            return
        if button_id.startswith("quick-standby-"):
            self.append_standby_harness(button_id.removeprefix("quick-standby-"))
            return
        if button_id == "quick-prune-zero":
            self.prune_zero_quota_slots()
            return
        if button_id == "preset-switch-agy":
            depleted_agy_models = {
                model_name
                for notice in self.quota_notices
                if notice.harness == "antigravity"
                for model_name in notice.models
            }
            self.apply_backend_preset(
                "antigravity",
                lead_model=(
                    "gemini-4-neon"
                    if "gemini-4-carbon" in depleted_agy_models
                    else "gemini-4-carbon"
                ),
                pool_model="gemini-4-neon",
                lead_effort="medium",
            )
            return
        if button_id == "preset-agy-hybrid":
            self.apply_agy_hybrid_preset()
            return
        if button_id == "preset-switch-codex":
            self.apply_backend_preset("codex", lead_model="gpt-5.4", pool_model="gpt-5.4")
            return
        if button_id == "preset-switch-claude":
            self.apply_backend_preset(
                "claude",
                lead_model="claude-opus-4-6",
                pool_model="claude-sonnet-4-6",
            )
            return
        if button_id in ("btn-save-only", "btn-save-live"):
            self.commit_changes(resume_after=False)
            return
        if button_id == "btn-save-resume":
            self.commit_changes(resume_after=True)

    async def refresh_account_statuses(self) -> None:
        """Re-probe local CLI auth status in place without closing the modal."""
        if self.is_remote_ssh:
            return
        is_zh = self.is_zh
        paused_harnesses = self.current_paused_quota_harnesses()
        for harness_key in ALL_HARNESS_KEYS:
            account_status = await asyncio.to_thread(
                probe_harness_account_status,
                harness_key,
                is_zh=is_zh,
                quota_notice=next(
                    (notice for notice in self.quota_notices if notice.harness == harness_key),
                    None,
                ),
                pause_diag=self.pause_diag,
                paused_on_quota=(harness_key in paused_harnesses),
            )
            self.account_statuses[harness_key] = account_status
            self.query_one(f"#acct-head-{harness_key}", Static).update(
                self.render_account_status(harness_key)
            )
            self.query_one(
                f"#btn-login-{harness_key}", Button
            ).label = self.primary_login_button_label(
                harness_key, signed_in=account_status.signed_in
            )
            if harness_key in ISOLATED_PROFILE_HARNESSES:
                self.query_one(
                    f"#btn-logout-{harness_key}", Button
                ).display = account_status.signed_in
                self.query_one(
                    f"#spacer-logout-{harness_key}", Static
                ).display = not account_status.signed_in
        for row in self.query(SavedProfileRow):
            await row.reload_profiles()

    def adjust_role_concurrency(self, role_index: int, delta: int) -> None:
        """Increment or decrement total active concurrency on `role_index` (`min = 1`)."""
        if self.latest_revision is None or role_index < 0 or role_index >= len(self.role_keys):
            return
        role_name = self.role_keys[role_index]
        input_widget = self.query_one(f"#in-role-{role_index}", Input)
        prior_allocations = self.latest_revision.task_submission.agent_team.roles[role_name]
        try:
            allocations = parse_role_allocations_spec(
                input_widget.value,
                default_harness=self.default_harness,
                prior_allocations=prior_allocations,
            )
        except ValueError:
            return
        if any(allocation.quota == "unlimited" for allocation in allocations):
            return
        active_indices = [
            index for index, allocation in enumerate(allocations) if int(allocation.quota) > 0
        ]
        total_active = sum(int(allocations[index].quota) for index in active_indices)
        if delta < 0 and total_active <= 1:
            return
        target_index = active_indices[-1] if active_indices else 0
        next_quota = max(0, int(allocations[target_index].quota) + delta)
        if next_quota == 0 and len(active_indices) <= 1:
            next_quota = 1
        allocations[target_index] = allocations[target_index].model_copy(
            update={"quota": next_quota}
        )
        input_widget.value = format_allocation_spec(
            allocations,
            default_harness=self.default_harness,
        )
        self.query_one(f"#role-count-{role_index}", Static).update(
            count_active_role_slots(allocations)
        )

    def prune_zero_quota_slots(self) -> None:
        """Remove inactive `x 0` standby entries across all role inputs."""
        if self.latest_revision is None:
            return
        submission = self.latest_revision.task_submission
        for role_index, role_name in enumerate(self.role_keys):
            input_widget = self.query_one(f"#in-role-{role_index}", Input)
            try:
                allocations = parse_role_allocations_spec(
                    input_widget.value,
                    default_harness=self.default_harness,
                    prior_allocations=submission.agent_team.roles[role_name],
                )
            except ValueError:
                continue
            kept = [allocation for allocation in allocations if allocation.quota != 0]
            if not kept and allocations:
                kept = [allocations[0].model_copy(update={"quota": 1})]
            input_widget.value = format_allocation_spec(kept, default_harness=self.default_harness)
            self.query_one(f"#role-count-{role_index}", Static).update(
                count_active_role_slots(kept)
            )

    def apply_agy_hybrid_preset(self) -> None:
        """Configure Explorers as `1 Carbon@medium + (N-1) Neon@high` and other roles on `agy`."""
        if self.latest_revision is None:
            return
        submission = self.latest_revision.task_submission
        for role_index, role_name in enumerate(self.role_keys):
            input_widget = self.query_one(f"#in-role-{role_index}", Input)
            try:
                current_allocations = parse_role_allocations_spec(
                    input_widget.value,
                    default_harness=self.default_harness,
                    prior_allocations=submission.agent_team.roles[role_name],
                )
            except ValueError:
                current_allocations = submission.agent_team.roles[role_name]
            total_slots = max(
                1,
                sum(
                    1 if allocation.quota == "unlimited" else max(0, int(allocation.quota))
                    for allocation in current_allocations
                ),
            )
            lowered_role = role_name.strip().lower()
            if lowered_role == "explorer" and total_slots >= 2:
                input_widget.value = (
                    f"agy/gemini-4-carbon@medium x 1, agy/gemini-4-neon@high x {total_slots - 1}"
                )
            elif lowered_role in ("supervisor", "maintainer"):
                input_widget.value = f"agy/gemini-4-carbon@medium x {total_slots}"
            else:
                input_widget.value = f"agy/gemini-4-neon@high x {total_slots}"
            self.query_one(f"#role-count-{role_index}", Static).update(str(total_slots))

    def bump_time_hours(self, delta_hours: float) -> None:
        """Increase the session time limit input by `delta_hours` above elapsed time."""
        input_widget = self.query_one("#in-time-budget", Input)
        try:
            current_seconds = parse_duration_input(input_widget.value)
        except ValueError:
            current_seconds = None
        base_seconds = max(current_seconds or 0.0, self.task_store.elapsed_seconds)
        input_widget.value = format_duration_input(base_seconds + delta_hours * 3600.0)

    def bump_cost_usd(self, delta_usd: float) -> None:
        """Increase the session USD budget input by `delta_usd` above cumulative spend."""
        input_widget = self.query_one("#in-cost-budget", Input)
        try:
            current_usd = parse_usd_input(input_widget.value)
        except ValueError:
            current_usd = None
        base_usd = max(current_usd or 0.0, self.usage_summary.total.cost_usd)
        input_widget.value = f"{round(base_usd + delta_usd, 2):g}"

    def bump_tokens(self, delta_tokens: int) -> None:
        """Increase the session token cap input by `delta_tokens` above cumulative usage."""
        input_widget = self.query_one("#in-token-budget", Input)
        try:
            current_tokens = parse_token_input(input_widget.value)
        except ValueError:
            current_tokens = None
        base_tokens = max(current_tokens or 0, self.usage_summary.total.total_tokens)
        input_widget.value = format_token_input(base_tokens + delta_tokens)

    def append_standby_harness(self, harness_alias: str) -> None:
        """Append an `x 0` standby failover slot for `harness_alias` across all role rows."""
        canonical_harness = normalize_budget_harness_key(harness_alias)
        model_name = DEFAULT_HARNESS_MODELS.get(canonical_harness, "gpt-5.4")
        badge = display_harness_badge(canonical_harness)
        standby_spec = f"{badge}/{model_name}@high x 0"
        for role_index in range(len(self.role_keys)):
            input_widget = self.query_one(f"#in-role-{role_index}", Input)
            if f"{badge}/" not in input_widget.value:
                existing = input_widget.value.strip()
                input_widget.value = f"{existing}, {standby_spec}" if existing else standby_spec

    def apply_backend_preset(
        self,
        harness_alias: str,
        *,
        lead_model: str,
        pool_model: str,
        lead_effort: str | None = None,
    ) -> None:
        """Rebind every role row onto `harness_alias` while preserving active concurrency totals."""
        if self.latest_revision is None:
            return
        canonical_harness = normalize_budget_harness_key(harness_alias)
        badge = display_harness_badge(canonical_harness)
        submission = self.latest_revision.task_submission
        for role_index, role_name in enumerate(self.role_keys):
            input_widget = self.query_one(f"#in-role-{role_index}", Input)
            try:
                current_allocations = parse_role_allocations_spec(
                    input_widget.value,
                    default_harness=self.default_harness,
                    prior_allocations=submission.agent_team.roles[role_name],
                )
            except ValueError:
                current_allocations = submission.agent_team.roles[role_name]
            total_quota: int | str = 0
            effort = current_allocations[0].effort if current_allocations else "high"
            for allocation in current_allocations:
                if allocation.quota == "unlimited":
                    total_quota = "unlimited"
                    break
                total_quota = int(total_quota) + int(allocation.quota)
            quota_label = "∞" if total_quota == "unlimited" else str(max(1, int(total_quota)))
            is_lead = role_name.strip().lower() in LEAD_REVIEW_ROLES
            chosen_model = lead_model if is_lead else pool_model
            chosen_effort = lead_effort if (is_lead and lead_effort) else effort
            input_widget.value = f"{badge}/{chosen_model}@{chosen_effort} x {quota_label}"
            self.query_one(f"#role-count-{role_index}", Static).update(quota_label)

    def commit_changes(self, *, resume_after: bool) -> None:
        """Validate form inputs, publish a new `TaskRevision`, and dismiss the modal."""
        error_widget = self.query_one("#budget-error", Static)
        if self.latest_revision is None:
            self.dismiss(None)
            return
        try:
            new_time = parse_duration_input(self.query_one("#in-time-budget", Input).value)
            new_cost = parse_usd_input(self.query_one("#in-cost-budget", Input).value)
            new_tokens = parse_token_input(self.query_one("#in-token-budget", Input).value)

            new_harness_budgets: dict[str, HarnessBudget] = {}
            for harness_key in ALL_HARNESS_KEYS:
                harness_cost = parse_usd_input(
                    self.query_one(f"#in-hcost-{harness_key}", Input).value
                )
                harness_tokens = parse_token_input(
                    self.query_one(f"#in-htok-{harness_key}", Input).value
                )
                if harness_cost is not None or harness_tokens is not None:
                    new_harness_budgets[display_harness_badge(harness_key)] = HarnessBudget(
                        token_budget=harness_tokens,
                        cost_budget=harness_cost,
                    )

            submission = self.latest_revision.task_submission
            new_roles: dict[str, list[AgentAllocation]] = {}
            for role_index, role_name in enumerate(self.role_keys):
                raw_spec = self.query_one(f"#in-role-{role_index}", Input).value
                new_roles[role_name] = parse_role_allocations_spec(
                    raw_spec,
                    default_harness=self.default_harness,
                    prior_allocations=submission.agent_team.roles[role_name],
                )

            updated_constraints = submission.constraints.model_copy(
                update={
                    "time_budget": new_time,
                    "cost_budget": new_cost,
                    "token_budget": new_tokens,
                    "harness_budgets": new_harness_budgets,
                    "auto_resume_on_quota_reset": self.auto_resume_on_quota,
                }
            )
            updated_submission = submission.model_copy(
                update={
                    "constraints": updated_constraints,
                    "agent_team": submission.agent_team.model_copy(update={"roles": new_roles}),
                }
            )

            fresh_task = Task(self.session_directory, auto_start_clock=False)
            fresh_usage = collect_session_usage(self.session_directory)
            fresh_task.sync_usage(
                total_tokens=fresh_usage.total.total_tokens,
                cost_usd=fresh_usage.total.cost_usd,
                by_harness=fresh_usage.by_harness,
                priced_tokens=fresh_usage.total.priced_tokens,
                unpriced_tokens=fresh_usage.total.unpriced_tokens,
            )
            revision = fresh_task.publish_task(updated_submission, allow_clear_stop=True)
            record_updates: dict[str, object] = {
                "auto_resume_on_quota_reset": self.auto_resume_on_quota,
                "auto_resume_configured": True,
            }
            record_updates.update(self.resolve_migrated_entry_harness_updates(new_roles))
            WorkflowRunner.update_session_record_fields(
                self.session_directory,
                record_updates,
                output_dir=self.output_dir,
            )
            if not self.is_remote_ssh:
                if self.auto_resume_on_quota:
                    if self.workflow_state == WorkflowState.RUNNING:
                        spawn_detached_host_guardian(
                            self.session_directory.name,
                            self.session_directory,
                        )
                    elif (
                        not resume_after
                        and self.pause_diag is not None
                        and self.pause_diag.kind == "quota"
                    ):
                        spawn_detached_quota_resume_watcher(
                            self.session_directory.name,
                            self.session_directory,
                        )
                else:
                    stop_detached_recovery_helpers(self.session_directory)
        except Exception as exc:
            error_widget.update(str(exc))
            return

        session_label = WorkflowRunner.display_session_name(self.session_directory)
        notice_text = (
            f"已保存 {session_label} 第 {revision.revision_number} 版配置"
            if self.is_zh
            else f"Saved {session_label} revision {revision.revision_number}"
        )
        self.dismiss(
            BudgetModalOutcome(
                saved=True,
                resume_requested=resume_after,
                message=notice_text,
                target_session_dir=self.session_directory,
            )
        )

    def resolve_migrated_entry_harness_updates(
        self,
        new_roles: Mapping[str, list[AgentAllocation]],
    ) -> dict[str, object]:
        """Return `harness`/`entry_model` record updates when a stopped session migrated backends."""
        if self.workflow_state == WorkflowState.RUNNING:
            return {}
        active_pairs = [
            (
                canonical_harness_name(allocation.harness or self.default_harness),
                allocation.model,
            )
            for allocations in new_roles.values()
            for allocation in allocations
            if allocation.quota != 0
        ]
        if not active_pairs:
            return {}
        current_canonical = canonical_harness_name(self.default_harness)
        if any(harness_name == current_canonical for harness_name, _ in active_pairs):
            return {}
        next_canonical, next_model = active_pairs[0]
        return {
            "harness": "agy" if next_canonical == "antigravity" else next_canonical,
            "entry_model": next_model,
        }
