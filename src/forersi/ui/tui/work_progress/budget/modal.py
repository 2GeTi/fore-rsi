# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-LLM modal hub for backend accounts, directory-isolated profiles, role models, and budgets."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable, Sequence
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
from textual.css.query import NoMatches, WrongType
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Static

from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    REMOTE_ACCOUNT_POOLS_FILENAME,
    ApiKeyProbeError,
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
from forersi.agent_runtimes.usage.store import localize_role_noun
from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    TokenUsage,
    format_token_count,
    format_usd,
)
from forersi.config import AgentConfig, UiLanguage, WorkflowConfig
from forersi.sessions.location import (
    owns_native_harness_storage,
    resolve_remote_ssh_mirror,
)
from forersi.ui.tui.work_progress.budget.accounts import (
    DesktopAgyActionButton,
    DesktopAgySyncRow,
    HarnessAccountStatus,
    SavedProfileButton,
    SavedProfileDeleteButton,
    SavedProfilePoolToggleButton,
    SavedProfileRow,
    SeatAssignmentAutoButton,
    SeatAssignmentCycleButton,
    SeatAssignmentResetAllButton,
    apikey_toggle_action_label,
    bracket_button_label,
    execute_clear_all_seat_assignments,
    execute_desktop_agy_import,
    execute_saved_profile_delete,
    execute_saved_profile_pool_toggle,
    execute_saved_profile_switch,
    execute_seat_account_assignment,
    format_session_api_keys_placeholder,
    logout_action_label,
    oauth_mode_action_label,
    open_harness_login_pane,
    primary_login_action_label,
    probe_harness_account_status,
    render_harness_account_summary,
    resolve_paused_quota_harnesses,
    switch_session_to_local_oauth,
)
from forersi.ui.tui.work_progress.budget.specs import (
    ALL_HARNESS_KEYS,
    adjust_allocations_concurrency,
    append_standby_harness_spec,
    build_agy_hybrid_role_spec,
    build_backend_preset_role_spec,
    bump_budget_limit_value,
    count_active_role_slots,
    format_account_quota,
    format_allocation_spec,
    format_duration_input,
    format_token_input,
    infer_active_harness_model,
    parse_duration_input,
    parse_role_allocations_spec,
    parse_token_input,
    parse_usd_input,
    prune_zero_quota_allocations,
    resolve_migrated_entry_harness_updates,
)
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_ROSE,
    COLOR_SKY,
    PauseDiagnostic,
    display_harness_badge,
)
from forersi.ui.tui.work_progress.session.pause_recovery import sync_task_store_usage
from forersi.ui.tui.work_progress.session.team_snapshot import QuotaNoticeSnapshot
from forersi.utils.paths import read_json_object
from forersi.workflow_runtimes.exploration_pool import format_seconds
from forersi.workflow_runtimes.exploration_pool.task import (
    HarnessBudget,
    Task,
    TaskRevision,
    TaskSubmission,
)
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    effective_quota_auto_resume_enabled,
    read_saved_paused_at_epoch,
    spawn_detached_host_guardian,
    spawn_detached_quota_resume_watcher,
    stop_detached_recovery_helpers,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    EffectiveSessionBudgetSnapshot,
    collect_richer_session_usage,
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.runtime.subworkflows import (
    resolve_enclosing_parent_session_dir,
    resolve_root_owning_session_dir,
)
from forersi.workflow_runtimes.runtime.workflow_runner import (
    WorkflowRunner,
    read_operator_pause_state,
    write_operator_pause_state,
)
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
    "BudgetHarnessModal",
    "BudgetModalOutcome",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class BudgetModalOutcome:
    """Result returned to `WorkProgressApp` when `BudgetHarnessModal` closes."""

    saved: bool
    resume_requested: bool
    accounts_mutated: bool = False
    message: str = ""
    target_session_dir: Path | None = None
    switch_session_dir: Path | None = None


class BudgetHarnessModal(ModalScreen[BudgetModalOutcome | None]):
    """Zero-LLM modal hub for backend accounts, saved profiles, role models, and budgets."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("b,a", "cancel", "Cancel", show=False),
    ]

    CSS = """
    BudgetHarnessModal {
        align: center middle;
        background: transparent;
        #budget-dialog {
            width: 130;
            max-width: 98%;
            height: 92%;
            max-height: 46;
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
        #budget-title-actions {
            width: auto;
            height: 1;
            align-vertical: middle;
        }
        #budget-dialog.-narrow #budget-title-row {
            layout: vertical;
            height: auto;
            align-vertical: top;
        }
        #budget-dialog.-narrow #budget-title {
            width: 100%;
            height: auto;
            text-wrap: wrap;
        }
        #budget-dialog.-narrow #budget-title-actions {
            width: 100%;
            height: 1;
        }
        #budget-dialog.-narrow #budget-title-actions > Button:first-of-type {
            margin-left: 0;
        }
        #budget-banner {
            margin-bottom: 1;
        }
        #budget-scroll {
            height: 1fr;
        }
        .section-header-row {
            layout: horizontal;
            height: 1;
            margin-top: 1;
            margin-bottom: 1;
            align-vertical: middle;
        }
        #budget-dialog.-narrow .section-header-row.-with-action {
            layout: vertical;
            height: auto;
            align-vertical: top;
        }
        #budget-dialog.-narrow .section-header-row.-with-action > Button {
            margin-left: 0;
        }
        .section-title {
            width: 1fr;
            min-width: 0;
            overflow: hidden;
            text-wrap: nowrap;
            text-overflow: ellipsis;
            text-style: bold;
        }
        #budget-dialog.-narrow .section-header-row.-with-action > .section-title {
            width: 100%;
        }
        .field-row, .account-row, .cap-row {
            layout: horizontal;
            height: 1;
            margin-bottom: 1;
            align-vertical: middle;
        }
        .account-identity-row {
            layout: horizontal;
            width: 1fr;
            min-width: 0;
            height: 1;
            align-vertical: middle;
        }
        .account-actions-row {
            width: auto;
            height: 1;
            align-vertical: middle;
        }
        .field-control-row {
            width: 1fr;
            min-width: 0;
            height: 1;
            align-vertical: middle;
        }
        .account-provider {
            width: 25;
            margin-right: 1;
            min-width: 0;
            overflow: hidden;
            text-wrap: nowrap;
            text-overflow: ellipsis;
            height: 1;
            text-style: bold;
            content-align: left middle;
        }
        #budget-dialog.-narrow {
            width: 100%;
            max-width: 100%;
            padding: 0 1;
            height: 98%;
            max-height: 54;
        }
        #budget-dialog.-narrow #budget-scroll {
            scrollbar-size-vertical: 1;
        }
        #budget-dialog.-narrow .account-row,
        #budget-dialog.-narrow .field-row,
        #budget-dialog.-narrow .cap-row {
            layout: vertical;
            height: auto;
            align-vertical: top;
        }
        #budget-dialog.-narrow .field-row.-inline-narrow {
            layout: horizontal;
            height: 1;
            align-vertical: middle;
        }
        #budget-dialog.-narrow .account-identity-row {
            layout: vertical;
            width: 100%;
            height: auto;
            align-vertical: top;
        }
        #budget-dialog.-narrow .account-provider {
            width: 100%;
            margin-right: 0;
        }
        #budget-dialog.-narrow .account-status {
            width: 100%;
            height: auto;
            text-wrap: wrap;
            padding-left: 2;
        }
        #budget-dialog.-narrow .account-actions-row {
            width: 100%;
            height: 1;
            padding-left: 0;
        }
        #budget-dialog.-narrow .field-label,
        #budget-dialog.-narrow .cap-label {
            width: 100%;
            margin-right: 0;
        }
        #budget-dialog.-narrow .field-row.-inline-narrow > .field-label {
            width: 22;
        }
        #budget-dialog.-narrow .field-control-row {
            width: 100%;
            height: 1;
            padding-left: 2;
        }
        .harness-auth-row {
            layout: horizontal;
            height: auto;
            margin-bottom: 1;
            align-vertical: middle;
        }
        .harness-auth-row.-stacked {
            layout: vertical;
        }
        .harness-auth-head {
            width: auto;
            height: 1;
            align-vertical: middle;
        }
        .harness-auth-key-row {
            width: 1fr;
            height: 1;
            align-vertical: middle;
        }
        .harness-auth-row.-stacked > .harness-auth-key-row {
            width: 100%;
            margin-top: 1;
            padding-left: 2;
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
        .section-hint {
            width: 100%;
            height: auto;
            margin-top: 1;
            color: $text-muted;
            text-wrap: wrap;
        }
        #pause-after-cost-hint {
            width: 1fr;
            height: auto;
            padding-left: 2;
            margin: 0 0 1 0;
            color: $text-muted;
            text-wrap: wrap;
        }
        #budget-dialog.-narrow #pause-after-cost-hint {
            padding-left: 0;
        }
        .cap-label {
            width: 28;
            margin-right: 2;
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
        Input, Input:hover, Input:focus, Input.-invalid, Input.-invalid:focus {
            height: 1;
            min-height: 1;
            scrollbar-size-horizontal: 0;
            border: none !important;
            padding: 0 1;
            background: $surface !important;
            color: $surface-text !important;
            text-style: none;
        }
        Input:focus, Input.-invalid:focus {
            background: $panel !important;
            color: $surface-text !important;
            text-style: bold;
        }
        Input > .input--placeholder { color: $text-muted !important; }
        Input > .input--cursor { background: #2563eb !important; color: #ffffff !important; }
        Button { width: auto; min-width: 0; padding: 0; }
        Button, Button:hover, Button:focus, Button.-active, Button.-default {
            height: 1;
            min-height: 1;
            border: none !important;
            tint: transparent;
            text-style: bold !important;
        }
        *:disabled, *:disabled:can-focus { opacity: 1 !important; text-opacity: 1 !important; }
        #preset-bar { layout: horizontal; height: auto; margin-bottom: 1; }
        #preset-bar.-stacked { layout: vertical; }
        .preset-cluster { width: auto; height: 1; }
        #budget-dialog.-narrow #preset-primary-row {
            layout: grid;
            grid-size: 2;
            grid-columns: auto auto;
            grid-gutter: 0 1;
            width: auto;
            height: auto;
        }
        #preset-bar.-stacked > #preset-aux-row { margin-top: 1; }
        .preset-btn, .quick-btn, .apikey-toggle-btn, .step-btn, .login-btn, .logout-slot, #btn-save-only, #btn-cancel {
            background: $background !important;
        }
        .preset-btn, .quick-btn, .step-btn, #btn-save-only { color: $foreground !important; }
        .preset-btn { margin-right: 1; }
        #budget-dialog.-narrow #preset-primary-row .preset-btn { margin-right: 0; }
        .preset-btn:hover, .preset-btn:focus, .preset-btn.-active,
        .quick-btn:hover, .quick-btn:focus, .quick-btn.-active,
        .apikey-toggle-btn:hover, .apikey-toggle-btn:focus, .apikey-toggle-btn.-active,
        .step-btn:hover, .step-btn:focus, .step-btn.-active,
        #btn-save-only:hover, #btn-save-only:focus, #btn-save-only.-active {
            background: $background !important;
            color: #2f6fed !important;
        }
        .compact-input { width: 18; }
        #budget-dialog.-narrow .compact-input { width: 1fr; min-width: 12; }
        .harness-input { width: 19; margin-right: 1; }
        #budget-dialog.-narrow .harness-input { width: 1fr; }
        .role-input { width: 1fr; }
        .role-count { width: 4; height: 1; content-align: center middle; color: #2f6fed; text-style: bold; }
        .quick-btn { margin-left: 1; }
        .apikey-toggle-btn { width: 13; min-width: 13; margin-left: 1; color: $text-muted !important; }
        .apikey-toggle-btn.-key-active { color: #16a34a !important; }
        .step-btn { width: 5; min-width: 5; margin-left: 1; }
        .login-btn { width: 13; min-width: 13; margin-left: 1; color: #2f6fed !important; }
        .login-btn:hover, .login-btn:focus, .login-btn.-active { background: $background !important; color: #60a5fa !important; }
        .logout-slot { width: 12; min-width: 12; margin-left: 1; color: $text-muted !important; }
        .logout-slot:hover, .logout-slot:focus, .logout-slot.-active { background: #e11d48 !important; color: #ffffff !important; }
        .logout-spacer { width: 12; min-width: 12; height: 1; margin-left: 1; }
        #budget-dialog.-narrow .account-actions-row > Button,
        #budget-dialog.-narrow .apikey-toggle-btn,
        #budget-dialog.-narrow .login-btn,
        #budget-dialog.-narrow .logout-slot { width: auto; min-width: 0; margin-left: 0; margin-right: 1; }
        #budget-dialog.-narrow .logout-spacer { display: none; }
        #budget-warning { color: #d97706; height: auto; }
        #budget-error { color: #e11d48; height: auto; }
        #budget-footer { layout: horizontal; height: 1; margin-top: 1; align-horizontal: right; }
        #budget-footer-secondary { width: auto; height: 1; }
        #budget-footer Button { margin-left: 1; height: 1; padding: 0 1; border: none !important; }
        #budget-dialog.-narrow #budget-footer { layout: vertical; height: auto; align-horizontal: right; }
        #budget-dialog.-narrow #budget-footer-secondary { width: 100%; height: 1; align-horizontal: right; }
        #budget-dialog.-narrow #btn-save-resume,
        #budget-dialog.-narrow #btn-save-live { width: 100%; margin-left: 0; margin-top: 1; }
        #btn-save-resume, #btn-save-live { background: #2563eb !important; color: #ffffff !important; }
        #btn-save-resume:hover, #btn-save-resume:focus, #btn-save-resume.-active,
        #btn-save-live:hover, #btn-save-live:focus, #btn-save-live.-active {
            background: #1d4ed8 !important;
            color: #ffffff !important;
        }
        #btn-cancel { color: $text-muted !important; }
        #btn-cancel:hover, #btn-cancel:focus, #btn-cancel.-active {
            background: $background !important;
            color: $foreground !important;
        }
        Button:disabled,
        Button:disabled:hover,
        Button:disabled:focus,
        Button:disabled.-active,
        #budget-footer Button:disabled,
        #budget-footer Button:disabled:hover,
        #budget-footer Button:disabled:focus {
            height: 1;
            min-height: 1;
            border: none !important;
            tint: transparent;
            background: $background !important;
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
        effective_budget: EffectiveSessionBudgetSnapshot | None = None,
    ) -> None:
        """Load task revision, account statuses, and isolated profiles for `session_directory`."""
        super().__init__()
        resolved_session = resolve_root_owning_session_dir(session_directory)
        resolved_root = resolve_root_owning_session_dir(root_session_directory or resolved_session)
        self.session_directory = resolved_session
        self.root_session_directory = resolved_root
        self.child_session_directories = tuple(
            resolved_child
            for path in child_session_directories
            if resolve_enclosing_parent_session_dir(resolved_child := path.resolve()) is None
        )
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
        self.initial_pause_at_cost_usd = self._read_pause_at_cost_usd()
        resolved_budget = (
            effective_budget
            if effective_budget is not None
            else resolve_effective_session_budget_and_usage(
                self.session_directory,
                own_usage=self.usage_summary,
                active_seconds=self.task_store.elapsed_seconds,
            )
        )
        self.is_coupled_session = resolved_budget.is_coupled
        self.effective_usage_summary = (
            resolved_budget.combined_usage if resolved_budget.is_coupled else self.usage_summary
        )
        self.effective_spent_usd = self.effective_usage_summary.total.cost_usd
        self.effective_elapsed_seconds = (
            resolved_budget.effective_elapsed_seconds
            if resolved_budget.is_coupled
            else self.task_store.elapsed_seconds
        )
        self._initial_pause_after_input = self._format_initial_pause_after_input()
        self.default_harness = self.read_default_harness()
        self.remote_ssh_target = self.read_remote_ssh_target()
        self.is_remote_ssh = self.remote_ssh_target is not None
        self.owns_local_harness_storage = not self.is_remote_ssh and owns_native_harness_storage(
            self.session_directory
        )
        self.account_pool_mutated = False
        self.role_keys: list[str] = (
            list(self.latest_revision.task_submission.agent_team.roles.keys())
            if self.latest_revision is not None
            else []
        )
        self.caps_expanded = bool(
            self.latest_revision is not None
            and self.latest_revision.task_submission.constraints.harness_budgets
        )
        self.expanded_key_harnesses: set[str] = (
            {
                harness_key
                for harness_key in ALL_HARNESS_KEYS
                if describe_session_auth(harness_key, self.session_directory).mode == "api_key"
            }
            if self.owns_local_harness_storage
            else set()
        )
        recorded_pool_counts = self._read_recorded_pool_counts()
        paused_harnesses = (
            self.current_paused_quota_harnesses() if self.owns_local_harness_storage else set()
        )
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
                session_directory=self.session_directory,
                remote_ssh=self.is_remote_ssh,
                owns_local_storage=self.owns_local_harness_storage,
                recorded_pool_count=recorded_pool_counts.get(harness_key, 0),
            )
            for harness_key in ALL_HARNESS_KEYS
        }
        self._account_quota_stamps: dict[str, tuple[tuple[str, int, int], str]] = (
            {
                harness_key: (
                    active_account_profile_stamp(harness_key),
                    self.account_statuses[harness_key].status_badge,
                )
                for harness_key in ALL_HARNESS_KEYS
            }
            if self.owns_local_harness_storage
            else {}
        )
        self._desktop_agy_status = (
            inspect_desktop_agy_account() if self.owns_local_harness_storage else None
        )
        self._desktop_agy_fingerprint = (
            self._desktop_agy_status.fingerprint if self._desktop_agy_status is not None else ""
        )
        self._active_quotas: dict[str, AccountQuota] = {}
        self._remote_pools_mtime_ns: int = self._current_remote_pools_mtime_ns()

    def _current_remote_pools_mtime_ns(self) -> int:
        if not self.is_remote_ssh:
            return 0
        for cand_dir in (self.root_session_directory, self.session_directory):
            snap_file = cand_dir / WorkflowConfig.RUNTIME_DIR_NAME / REMOTE_ACCOUNT_POOLS_FILENAME
            with suppress(OSError):
                return snap_file.stat().st_mtime_ns
        return 0

    def _read_recorded_pool_counts(self) -> dict[str, int]:
        """Read recorded `oauth_pools` enabled counts from `runtime/agent_states.json` without probing host auth."""
        states = (
            read_json_object(
                WorkflowRunner.runtime_directory(self.session_directory) / "agent_states.json"
            )
            or {}
        )
        raw_pools = states.get("oauth_pools")
        if not isinstance(raw_pools, dict):
            return {}
        counts: dict[str, int] = {}
        for hk, entry in raw_pools.items():
            if isinstance(hk, str) and isinstance(entry, dict):
                raw_c = entry.get("enabled_count")
                if isinstance(raw_c, int) and not isinstance(raw_c, bool) and raw_c > 0:
                    counts[hk] = raw_c
        return counts

    @property
    def is_zh(self) -> bool:
        """Return `True` when rendering Simplified Chinese copy."""
        return self.language == "zh"

    def current_paused_quota_harnesses(self) -> set[str]:
        """Return normalized harness keys currently paused on rolling quota."""
        workflow_record = (
            read_json_object(
                WorkflowRunner.runtime_directory(self.session_directory)
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            or {}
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
        workflow_record = (
            read_json_object(
                WorkflowRunner.runtime_directory(self.session_directory)
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            or {}
        )
        return str(workflow_record.get("harness") or AgentConfig.harness)

    def _read_pause_at_cost_usd(self) -> float | None:
        """Read the current armed `pause_at_cost_usd` watermark from `runtime/operator_pause.json`."""
        return read_operator_pause_state(self.session_directory).pause_at_cost_usd

    def _format_initial_pause_after_input(self) -> str:
        """Format remaining USD until `initial_pause_at_cost_usd` for `#in-pause-after-cost`."""
        if self.initial_pause_at_cost_usd is None:
            return ""
        remaining = round(max(0.0, self.initial_pause_at_cost_usd - self.effective_spent_usd), 2)
        return f"{remaining:g}" if remaining > 0.0 else ""

    def _format_pause_after_hint(self, raw_value: str) -> str:
        """Build a concise 1-line preview of the one-shot pause watermark without touching total budgets."""
        is_zh = self.is_zh
        cleaned = raw_value.strip()
        scope_zh = "当前内外合并累计" if self.is_coupled_session else "当前累计"
        scope_en = "combined now" if self.is_coupled_session else "now"
        if cleaned == self._initial_pause_after_input and self.initial_pause_at_cost_usd is not None:
            target_str = format_usd(self.initial_pause_at_cost_usd)
            now_str = format_usd(self.effective_spent_usd)
            return (
                f"单次生效：{scope_zh} {now_str}，达 {target_str} 时自动暂停并清零（对场内智能体完全不可见）"
                if is_zh
                else f"One-shot: {scope_en} {now_str}, pauses and clears at {target_str} total (hidden from agents)"
            )
        if not cleaned:
            return (
                "单次生效：仅宿主运行时花满自动暂停复盘，不改总预算且对智能体完全不可见"
                if is_zh
                else "One-shot host pause for review; leaves total budgets unchanged and hidden from agents"
            )
        try:
            delta = parse_usd_input(cleaned)
        except ValueError:
            return (
                "请输入正数美元金额，或留空表示不自动暂停"
                if is_zh
                else "Enter a positive USD amount, or leave blank to disable"
            )
        if delta is None:
            return (
                "单次生效：仅宿主运行时花满自动暂停复盘，不改总预算且对智能体完全不可见"
                if is_zh
                else "One-shot host pause for review; leaves total budgets unchanged and hidden from agents"
            )
        target_str = format_usd(self.effective_spent_usd + delta)
        now_str = format_usd(self.effective_spent_usd)
        delta_str = format_usd(delta)
        return (
            f"单次生效：{scope_zh} {now_str}，再花 {delta_str} 后于 {target_str} 自动暂停并清零（对智能体不可见）"
            if is_zh
            else f"One-shot: {scope_en} {now_str}, pauses and clears after +{delta_str} at {target_str} total (hidden from agents)"
        )

    def read_remote_ssh_target(self) -> str | None:
        """Return the `--ssh` host label when viewing a remote SSH mirror session, else `None`."""
        for directory in (self.session_directory, self.root_session_directory):
            target, _ = resolve_remote_ssh_mirror(directory)
            if target is not None:
                return target
        return None

    def alternate_session_target(self) -> Path | None:
        """Return the active child session (when on outer RSI) or root session (when on child)."""
        if self.session_directory != self.root_session_directory:
            return self.root_session_directory
        for child_directory in self.child_session_directories:
            if child_directory != self.session_directory and child_directory.is_dir():
                return child_directory
        return None

    def _is_narrow_viewport(self) -> bool:
        """Return `True` when the current viewport width uses stacked `-narrow` formatting."""
        return 0 < self.size.width < 88

    def _account_status_text(self, harness_key: str, *, narrow: bool | None = None) -> Text:
        """Render the sign-in badge and session usage summary for `harness_key`."""
        use_narrow = self._is_narrow_viewport() if narrow is None else narrow
        return render_harness_account_summary(
            self.account_statuses[harness_key],
            self.usage_summary.by_harness.get(harness_key, TokenUsage()),
            narrow=use_narrow,
        )

    def on_mount(self) -> None:
        """Consult the quota cache only when this panel is opened and fit preset rows."""
        self.sync_preset_bar_layout()
        if self.owns_local_harness_storage:
            self.query_subscription_quota(force=False)
            self._schedule_next_external_poll()
        elif self.is_remote_ssh:
            self._sync_snapshot_active_quotas()
            self.set_interval(0.5, self._poll_remote_account_pools_delta)

    def _sync_snapshot_active_quotas(self) -> None:
        """Render single-account active quota windows from unified `AccountPoolSnapshot`."""
        snap = load_account_pool_snapshot(
            self.session_directory,
            remote_ssh=self.is_remote_ssh,
            remote_ssh_target=self.remote_ssh_target,
            owns_local_storage=self.owns_local_harness_storage,
        )
        is_narrow = self._is_narrow_viewport()
        for harness_key in ALL_HARNESS_KEYS:
            view = snap.harnesses.get(harness_key)
            quota_obj = view.active_quota if view is not None else None
            with suppress(NoMatches, WrongType):
                label = self.query_one(f"#quota-{harness_key}", Static)
                if quota_obj is not None and quota_obj.readings:
                    self._active_quotas[harness_key] = quota_obj
                    if self._pool_row_displays_quotas(harness_key):
                        label.display = False
                    elif text := format_account_quota(
                        quota_obj,
                        is_zh=self.is_zh,
                        narrow=is_narrow,
                    ):
                        label.update(Text(text))
                        label.display = True
                else:
                    self._active_quotas.pop(harness_key, None)
                    label.display = False

    async def _poll_remote_account_pools_delta(self) -> None:
        """Refresh remote account badges, pool cards, and seat bindings when SSH sync delivers an update."""
        if not self.is_mounted or not self.is_remote_ssh:
            return
        next_mtime = self._current_remote_pools_mtime_ns()
        if next_mtime and next_mtime != self._remote_pools_mtime_ns:
            self._remote_pools_mtime_ns = next_mtime
            await self.refresh_account_statuses()

    def _schedule_next_external_poll(self) -> None:
        """Schedule the next jittered local file/Desktop check (`6.0s..10.0s`) without burst polling."""
        if self.owns_local_harness_storage:
            self.set_timer(random.uniform(6.0, 10.0), self._on_external_poll_tick)

    async def _on_external_poll_tick(self) -> None:
        """Run one local external-account check and re-arm with fresh random jitter."""
        try:
            await self._poll_external_account_changes()
        finally:
            if self.is_mounted and self.owns_local_harness_storage:
                self._schedule_next_external_poll()

    async def _poll_external_account_changes(self) -> None:
        """Auto-refresh badges and Desktop import discovery when external CLI or Desktop accounts change."""
        if not self.owns_local_harness_storage:
            return
        cli_changed = any(
            active_account_profile_stamp(harness_key)
            != self._account_quota_stamps.get(harness_key, (None, ""))[0]
            for harness_key in ALL_HARNESS_KEYS
        )
        desktop_status = await asyncio.to_thread(inspect_desktop_agy_account)
        desktop_changed = desktop_status.fingerprint != self._desktop_agy_fingerprint
        if cli_changed or desktop_changed:
            self._desktop_agy_status = desktop_status
            self._desktop_agy_fingerprint = desktop_status.fingerprint
            await self.refresh_account_statuses()

    def on_resize(self, event: events.Resize) -> None:
        """Stack role-preset button clusters cleanly on narrow panes (`width < 98`)."""
        self.sync_preset_bar_layout(event.size.width)

    def sync_preset_bar_layout(self, viewport_width: int | None = None) -> None:
        """Keep preset, auth, and quota rows on 1 row when wide and stacked when narrow."""
        width = viewport_width if viewport_width is not None else self.size.width
        is_narrow = 0 < width < 88
        with suppress(NoMatches, WrongType):
            self.query_one("#budget-dialog", Vertical).set_class(is_narrow, "-narrow")
        with suppress(NoMatches, WrongType):
            self.query_one("#preset-bar", Container).set_class(0 < width < 98, "-stacked")
        for auth_row in self.query(".harness-auth-row"):
            auth_row.set_class(0 < width < 94, "-stacked")
        for profile_row in self.query(SavedProfileRow):
            profile_row.set_narrow(is_narrow)
        for harness_key in ALL_HARNESS_KEYS:
            with suppress(NoMatches, WrongType):
                self.query_one(f"#acct-head-{harness_key}", Static).update(
                    self._account_status_text(harness_key, narrow=is_narrow)
                )
        for harness_key, quota in self._active_quotas.items():
            if self._pool_row_displays_quotas(harness_key):
                with suppress(NoMatches, WrongType):
                    self.query_one(f"#quota-{harness_key}", Static).display = False
                continue
            if text := format_account_quota(quota, is_zh=self.is_zh, narrow=is_narrow):
                with suppress(NoMatches, WrongType):
                    self.query_one(f"#quota-{harness_key}", Static).update(Text(text))

    def _pool_row_displays_quotas(self, harness: str) -> bool:
        """Return `True` when `SavedProfileRow` displays equal-peer quotas for `harness`."""
        if harness not in ISOLATED_PROFILE_HARNESSES:
            return False
        with suppress(NoMatches, WrongType):
            return self.query_one(f"#profiles-{harness}", SavedProfileRow).shows_pool_cards
        return False

    def query_subscription_quota(self, *, force: bool = False) -> None:
        """Refresh quota readings for all installed active and backup profiles."""
        if not self.owns_local_harness_storage:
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
        if (
            status.signed_in
            and describe_session_auth(harness, self.session_directory).mode != "api_key"
        ):
            self.run_worker(
                self.show_account_quota(harness, requested, stagger_index=stagger_index),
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
                        session_directory=self.session_directory,
                        root_session_directory=self.root_session_directory,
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

    async def show_account_quota(
        self, harness: str, requested: float, *, stagger_index: int = 0
    ) -> None:
        """Display the active profile's quota windows, seeding from local snapshot first."""
        label = self.query_one(f"#quota-{harness}", Static)
        profile_id = (
            active_account_profile_id(harness) if harness in ISOLATED_PROFILE_HARNESSES else None
        )
        cached = await asyncio.to_thread(peek_cached_account_quota, harness, profile_id=profile_id)
        if cached is not None and cached.readings:
            self._active_quotas[harness] = cached
            if profile_id is not None:
                with suppress(NoMatches, WrongType):
                    self.query_one(f"#profiles-{harness}", SavedProfileRow).update_profile_quota(
                        profile_id, cached
                    )
            if self._pool_row_displays_quotas(harness):
                label.display = False
            elif cached_text := format_account_quota(
                cached,
                is_zh=self.is_zh,
                narrow=self._is_narrow_viewport(),
            ):
                label.update(Text(cached_text))
                label.display = True
        else:
            label.display = False

        def checking() -> None:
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
            if self._pool_row_displays_quotas(harness):
                label.display = False
                return
            text = format_account_quota(
                quota,
                is_zh=self.is_zh,
                narrow=self._is_narrow_viewport(),
            )
        except (OSError, ValueError, OverflowError):
            self._active_quotas.pop(harness, None)
            text = ""
        if self._pool_row_displays_quotas(harness):
            label.display = False
            return
        label.update(Text(text or ("额度未知" if self.is_zh else "Quota unknown")))
        label.display = True

    def caps_toggle_label(self) -> Text:
        """Return the unified `[▾ 收起...]` / `[▸ 展开...]` label for the per-backend cap toggle."""
        if self.is_zh:
            return bracket_button_label(
                "▾ 收起分项限额" if self.caps_expanded else "▸ 展开分项限额"
            )
        return bracket_button_label(
            "▾ Collapse per-backend caps" if self.caps_expanded else "▸ Expand per-backend caps"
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
                if (
                    alternate_target is not None
                    or self.owns_local_harness_storage
                    or self.is_remote_ssh
                ):
                    with Horizontal(id="budget-title-actions"):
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
                        if self.owns_local_harness_storage or self.is_remote_ssh:
                            yield Button(
                                bracket_button_label("↻ 刷新状态" if is_zh else "↻ Refresh"),
                                id="btn-refresh-auth",
                                classes="quick-btn",
                            )
            if self.pause_diag is not None and self.pause_diag.kind in (
                "fault",
                "deadline",
                "budget",
                "spend_pause",
            ):
                banner_color = (
                    COLOR_ROSE
                    if self.pause_diag.kind == "fault"
                    else (COLOR_SKY if self.pause_diag.kind == "spend_pause" else COLOR_AMBER)
                )
                banner = Text()
                if self.pause_diag.kind == "fault" and self.pause_diag.detail:
                    banner.append(f"! {self.pause_diag.title}", style=f"bold {banner_color}")
                    detail_text = self.pause_diag.detail.strip()
                    if is_zh and detail_text.startswith(("异常原因：", "异常原因:")):
                        detail_text = detail_text[5:].strip()
                    if detail_text and (
                        detail_text.rstrip(".。") != self.pause_diag.title.rstrip(".。")
                    ):
                        banner.append(f"{'：' if is_zh else ': '}{detail_text}")
                else:
                    headline = self.pause_diag.short_masthead or self.pause_diag.title
                    banner.append(
                        f"{self.pause_diag.glyph} {headline}", style=f"bold {banner_color}"
                    )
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
                sec1_classes = (
                    "section-header-row -with-action"
                    if submission is not None
                    else "section-header-row"
                )
                with Container(classes=sec1_classes):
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

                if not self.owns_local_harness_storage:
                    remote_note = (
                        (
                            f"当前连接计算节点 ({self.remote_ssh_target})：下方可直接查看并管理各节点并发账号池、主号切换、按节点/按席位分流与模型桶余量；首次浏览器授权登录请在计算节点执行。"
                            if is_zh
                            else f"Connected to compute node ({self.remote_ssh_target}): view and manage account pools, primary account, per-node/per-seat routing, and model-bucket quotas below; run browser sign-in on the compute node."
                        )
                        if self.is_remote_ssh
                        else (
                            "当前为跨机或离线回放会话副本，仅展示会话落盘快照，不读取当前机器账号凭据。"
                            if is_zh
                            else "Viewing a relocated or offline session copy; displaying recorded session snapshots without probing local host credentials."
                        )
                    )
                    yield Static(Text(remote_note, style="dim"), id="remote-ssh-account-note")

                show_live_pool = self.owns_local_harness_storage or self.is_remote_ssh
                for harness_key in ALL_HARNESS_KEYS:
                    account_status = self.account_statuses[harness_key]
                    supports_sign_out = harness_key in ISOLATED_PROFILE_HARNESSES
                    with Container(classes="account-row"):
                        with Container(classes="account-identity-row"):
                            yield Static(
                                account_status.provider_title,
                                classes="account-provider",
                            )
                            yield Static(
                                self._account_status_text(harness_key),
                                id=f"acct-head-{harness_key}",
                                classes="account-status",
                            )
                        if self.owns_local_harness_storage:
                            logout_spacer = Static(
                                "",
                                id=f"spacer-logout-{harness_key}",
                                classes="logout-spacer",
                            )
                            logout_spacer.display = (not supports_sign_out) or (
                                not account_status.signed_in
                            )
                            with Horizontal(classes="account-actions-row"):
                                key_active = (
                                    describe_session_auth(harness_key, self.session_directory).mode
                                    == "api_key"
                                )
                                yield Button(
                                    apikey_toggle_action_label(
                                        harness_key,
                                        self.session_directory,
                                        expanded=(harness_key in self.expanded_key_harnesses),
                                    ),
                                    id=f"btn-keytoggle-{harness_key}",
                                    classes=(
                                        "apikey-toggle-btn -key-active"
                                        if key_active
                                        else "apikey-toggle-btn"
                                    ),
                                )
                                yield Button(
                                    primary_login_action_label(
                                        harness_key,
                                        signed_in=account_status.signed_in,
                                        is_zh=is_zh,
                                    ),
                                    id=f"btn-login-{harness_key}",
                                    classes="login-btn",
                                )
                                if supports_sign_out:
                                    logout_button = Button(
                                        logout_action_label(is_zh=is_zh),
                                        id=f"btn-logout-{harness_key}",
                                        classes="logout-slot",
                                    )
                                    logout_button.display = account_status.signed_in
                                    yield logout_button
                                yield logout_spacer

                    if show_live_pool:
                        quota_static = Static(
                            id=f"quota-{harness_key}",
                            classes="account-quota",
                        )
                        quota_static.display = False
                        yield quota_static
                    if self.owns_local_harness_storage:
                        auth_row = Container(
                            id=f"auth-row-{harness_key}",
                            classes="harness-auth-row",
                        )
                        auth_row.display = harness_key in self.expanded_key_harnesses
                        with auth_row:
                            with Horizontal(classes="harness-auth-head"):
                                yield Static(
                                    Text("  会话凭据" if is_zh else "  Auth mode", style="dim"),
                                    classes="account-provider",
                                )
                                yield Button(
                                    oauth_mode_action_label(
                                        harness_key,
                                        self.session_directory,
                                        is_zh=is_zh,
                                    ),
                                    id=f"btn-use-oauth-{harness_key}",
                                    classes="quick-btn",
                                )
                            with Horizontal(classes="harness-auth-key-row"):
                                yield Input(
                                    value="",
                                    password=True,
                                    placeholder=format_session_api_keys_placeholder(
                                        harness_key,
                                        self.session_directory,
                                        is_zh=is_zh,
                                    ),
                                    id=f"in-apikeys-{harness_key}",
                                    classes="role-input",
                                )
                                yield Button(
                                    bracket_button_label(
                                        "验活并启用" if is_zh else "Verify & Apply"
                                    ),
                                    id=f"btn-apply-keys-{harness_key}",
                                    classes="quick-btn",
                                )
                        if harness_key == "antigravity":
                            yield DesktopAgySyncRow(
                                is_zh=is_zh,
                                session_directory=self.session_directory,
                                desktop_status=self._desktop_agy_status,
                            )
                    if show_live_pool and harness_key in ISOLATED_PROFILE_HARNESSES:
                        desktop_match = (
                            self._desktop_agy_status.matched_profile_id
                            if (
                                self.owns_local_harness_storage
                                and harness_key == "antigravity"
                                and self._desktop_agy_status is not None
                                and self._desktop_agy_status.signed_in
                            )
                            else None
                        )
                        yield SavedProfileRow(
                            harness_key,
                            is_zh=is_zh,
                            narrow=(self.size.width > 0 and self.size.width < 88),
                            desktop_matched_profile_id=desktop_match,
                            session_directory=self.session_directory,
                            remote_ssh=self.is_remote_ssh,
                        )

                if submission is not None:
                    caps_box = Vertical(id="per-backend-caps-box")
                    caps_box.display = self.caps_expanded
                    with caps_box:
                        for harness_key in ALL_HARNESS_KEYS:
                            harness_budget = normalized_harness_budgets.get(harness_key)
                            account_status = self.account_statuses[harness_key]
                            with Container(classes="cap-row"):
                                yield Static(
                                    f"  {account_status.provider_title}",
                                    classes="cap-label",
                                )
                                with Horizontal(classes="field-control-row"):
                                    cost_input = Input(
                                        value=f"{harness_budget.cost_budget:g}"
                                        if (
                                            harness_budget
                                            and harness_budget.cost_budget is not None
                                        )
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
                        classes="section-hint",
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
                        with Container(classes="field-row"):
                            yield Label(display_role, classes="field-label")
                            with Horizontal(classes="field-control-row"):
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
                    total_usage = self.effective_usage_summary.total
                    elapsed_str = format_seconds(round(self.effective_elapsed_seconds))
                    spent_str = format_usd(total_usage.cost_usd)
                    token_str = format_token_count(total_usage.total_tokens)
                    limits_scope_zh = "内外合并 " if self.is_coupled_session else "已运行 "
                    limits_scope_en = "combined " if self.is_coupled_session else ""
                    with Horizontal(classes="section-header-row"):
                        yield Static(
                            (
                                f"3. 时长与总预算（{limits_scope_zh}{elapsed_str}，{spent_str}，{token_str} Token）"
                                if is_zh
                                else f"3. Session limits ({limits_scope_en}{elapsed_str}, {spent_str}, {token_str} tokens)"
                            ),
                            classes="section-title",
                        )

                    for label_text, input_id, init_val, bumps, clear_id in (
                        (
                            "运行时间上限" if is_zh else "Time limit",
                            "in-time-budget",
                            format_duration_input(constraints.time_budget),
                            (("bump-time-2h", "+2h"), ("bump-time-6h", "+6h")),
                            "clear-time",
                        ),
                        (
                            "总费用上限 (USD)" if is_zh else "Total USD cap",
                            "in-cost-budget",
                            f"{constraints.cost_budget:g}"
                            if constraints.cost_budget is not None
                            else "",
                            (("bump-cost-200", "+$200"), ("bump-cost-500", "+$500")),
                            "clear-cost",
                        ),
                        (
                            "总 Token 上限" if is_zh else "Total token cap",
                            "in-token-budget",
                            format_token_input(constraints.token_budget),
                            (("bump-token-500m", "+500M"), ("bump-token-2b", "+2B")),
                            "clear-token",
                        ),
                    ):
                        with Container(classes="field-row"):
                            yield Label(label_text, classes="field-label")
                            with Horizontal(classes="field-control-row"):
                                yield Input(
                                    value=init_val,
                                    placeholder="不限" if is_zh else "Unlimited",
                                    id=input_id,
                                    classes="compact-input",
                                )
                                for bump_id, bump_label in bumps:
                                    yield Button(
                                        bracket_button_label(bump_label),
                                        id=bump_id,
                                        classes="quick-btn",
                                    )
                                yield Button(
                                    bracket_button_label("不限" if is_zh else "None"),
                                    id=clear_id,
                                    classes="quick-btn",
                                )

                    with Container(classes="field-row"):
                        yield Label(
                            "再花自动暂停 (USD)" if is_zh else "Pause after next",
                            classes="field-label",
                        )
                        with Horizontal(classes="field-control-row"):
                            yield Input(
                                value=self._initial_pause_after_input,
                                placeholder="不暂停" if is_zh else "Off",
                                id="in-pause-after-cost",
                                classes="compact-input",
                            )
                            for bump_id, bump_label in (
                                ("bump-pause-cost-50", "+$50"),
                                ("bump-pause-cost-100", "+$100"),
                            ):
                                yield Button(
                                    bracket_button_label(bump_label),
                                    id=bump_id,
                                    classes="quick-btn",
                                )
                            yield Button(
                                bracket_button_label("关闭" if is_zh else "Off"),
                                id="clear-pause-cost",
                                classes="quick-btn",
                            )
                    yield Static(
                        self._format_pause_after_hint(self._initial_pause_after_input),
                        id="pause-after-cost-hint",
                    )

                    with Horizontal(classes="field-row -inline-narrow"):
                        yield Label(
                            "额度重置自动续跑" if is_zh else "Quota auto-resume",
                            classes="field-label",
                        )
                        yield Button(
                            self.auto_resume_toggle_label(),
                            id="toggle-quota-autoresume",
                            classes="quick-btn",
                        )

            yield Static("", id="budget-warning")
            yield Static("", id="budget-error")
            with Container(id="budget-footer"):
                if self.latest_revision is None:
                    yield Button(
                        bracket_button_label("关闭 (Esc)" if is_zh else "Close (Esc)"),
                        id="btn-cancel",
                    )
                else:
                    with Horizontal(id="budget-footer-secondary"):
                        yield Button(
                            bracket_button_label("取消 (Esc)" if is_zh else "Cancel (Esc)"),
                            id="btn-cancel",
                        )
                        if self.workflow_state != WorkflowState.RUNNING:
                            yield Button(
                                bracket_button_label("仅保存" if is_zh else "Save Only"),
                                id="btn-save-only",
                            )
                    if self.workflow_state == WorkflowState.RUNNING:
                        yield Button(
                            bracket_button_label("保存并热生效" if is_zh else "Save & Apply Live"),
                            id="btn-save-live",
                        )
                    else:
                        yield Button(
                            bracket_button_label(
                                "▶ 保存并恢复运行" if is_zh else "▶ Save & Resume"
                            ),
                            id="btn-save-resume",
                        )

    def _dismiss_without_revision(self) -> None:
        """Close the modal without publishing a `TaskRevision`, preserving any live pool/seat edits."""
        if self.account_pool_mutated:
            self.dismiss(
                BudgetModalOutcome(
                    saved=False,
                    resume_requested=False,
                    accounts_mutated=True,
                )
            )
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        """Dismiss the modal without persisting form budget changes."""
        self._dismiss_without_revision()

    @on(Input.Changed)
    def handle_role_input_changed(self, event: Input.Changed) -> None:
        """Live-update active slot counts and one-shot pause-after-cost preview hints."""
        input_id = event.input.id or ""
        if input_id == "in-pause-after-cost":
            with suppress(NoMatches, WrongType):
                self.query_one("#pause-after-cost-hint", Static).update(
                    self._format_pause_after_hint(event.value)
                )
            return
        if not input_id.startswith("in-role-") or self.latest_revision is None:
            return
        with suppress(ValueError, IndexError, NoMatches, WrongType):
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

    async def _finish_account_mutation(
        self,
        *,
        notice_text: str = "",
        refresh_harness: str | None = None,
        clear_quota: bool = False,
        force_quota: bool = False,
    ) -> None:
        """Commit post-mutation UI refresh and toast notification across local and `--ssh` modes."""
        self.account_pool_mutated = True
        self.query_one("#budget-error", Static).update("")
        if self.owns_local_harness_storage:
            if clear_quota and refresh_harness:
                self.clear_account_quota(refresh_harness)
            await self.refresh_account_statuses()
            if refresh_harness:
                self.query_account_quota(refresh_harness, force=force_quota)
        if notice_text:
            self.app.notify(notice_text, timeout=4.0, markup=False)

    @on(Button.Pressed)
    async def handle_button(self, event: Button.Pressed) -> None:
        """Dispatch account, isolated profile, role preset, budget, and save actions."""
        button_id = event.button.id or ""
        if button_id == "btn-cancel":
            self._dismiss_without_revision()
            return
        if button_id == "btn-switch-target-session":
            if (alternate_target := self.alternate_session_target()) is not None:
                self.dismiss(
                    BudgetModalOutcome(
                        saved=False,
                        resume_requested=False,
                        accounts_mutated=self.account_pool_mutated,
                        switch_session_dir=alternate_target,
                    )
                )
            return
        if button_id == "btn-refresh-auth":
            if self.owns_local_harness_storage:
                self.account_pool_mutated = True
                await self.reprobe_active_session_key_pools()
                await self.refresh_account_statuses()
                self.query_subscription_quota(force=True)
            elif self.is_remote_ssh:
                self.account_pool_mutated = True
                await asyncio.to_thread(
                    apply_account_pool_action,
                    self.session_directory,
                    {"action": "refresh_quotas"},
                    remote_ssh=True,
                )
                self.app.notify(
                    "正在刷新远端节点账号与额度状态…"
                    if self.is_zh
                    else "Refreshing remote node account and quota status…",
                    timeout=3.5,
                    markup=False,
                )
            return
        if button_id == "btn-toggle-backend-caps":
            self.caps_expanded = not self.caps_expanded
            self.query_one("#per-backend-caps-box", Vertical).display = self.caps_expanded
            for harness_key in ALL_HARNESS_KEYS:
                self.query_one(f"#in-hcost-{harness_key}", Input).display = self.caps_expanded
                self.query_one(f"#in-htok-{harness_key}", Input).display = self.caps_expanded
            caps_btn = self.query_one("#btn-toggle-backend-caps", Button)
            caps_btn.label = self.caps_toggle_label()
            caps_btn.refresh(layout=True)
            return
        if isinstance(event.button, DesktopAgyActionButton):
            if not self.owns_local_harness_storage:
                return
            activate = event.button.activate
            imported, notice_text = await execute_desktop_agy_import(
                activate=activate,
                already_saved=event.button.already_saved,
                add_to_pool=event.button.add_to_pool,
                session_directory=self.session_directory,
                is_zh=self.is_zh,
            )
            if imported is None:
                self.query_one("#budget-error", Static).update(notice_text)
                return
            await self._finish_account_mutation(
                notice_text=notice_text,
                refresh_harness="antigravity",
                clear_quota=activate,
                force_quota=True,
            )
            return
        if isinstance(
            event.button,
            (
                SeatAssignmentCycleButton,
                SeatAssignmentAutoButton,
                SeatAssignmentResetAllButton,
                SavedProfilePoolToggleButton,
                SavedProfileButton,
            ),
        ):
            if not (self.owns_local_harness_storage or self.is_remote_ssh):
                return
            btn = event.button
            refresh_harness: str | None = None
            clear_quota = False
            if isinstance(btn, SeatAssignmentCycleButton):
                ok, notice_text = await execute_seat_account_assignment(
                    btn.seat,
                    target_profile_id=btn.next_profile_id,
                    is_zh=self.is_zh,
                    remote_ssh=self.is_remote_ssh,
                    session_directory=self.session_directory,
                    per_node_scope=btn.per_node_scope,
                )
            elif isinstance(btn, SeatAssignmentAutoButton):
                ok, notice_text = await execute_seat_account_assignment(
                    btn.seat,
                    target_profile_id=None,
                    is_zh=self.is_zh,
                    remote_ssh=self.is_remote_ssh,
                    session_directory=self.session_directory,
                    per_node_scope=btn.per_node_scope,
                )
            elif isinstance(btn, SeatAssignmentResetAllButton):
                ok, notice_text = await execute_clear_all_seat_assignments(
                    btn.harness,
                    session_directory=self.session_directory,
                    is_zh=self.is_zh,
                    remote_ssh=self.is_remote_ssh,
                )
            elif isinstance(btn, SavedProfilePoolToggleButton):
                ok, notice_text = await execute_saved_profile_pool_toggle(
                    btn.profile,
                    session_directory=self.session_directory,
                    enable=not btn.in_pool,
                    is_zh=self.is_zh,
                    remote_ssh=self.is_remote_ssh,
                )
            else:
                ok, notice_text = await execute_saved_profile_switch(
                    btn.profile,
                    session_directory=self.session_directory,
                    is_zh=self.is_zh,
                    remote_ssh=self.is_remote_ssh,
                )
                refresh_harness = btn.profile.harness
                clear_quota = True
            if not ok:
                if notice_text:
                    self.query_one("#budget-error", Static).update(notice_text)
                return
            await self._finish_account_mutation(
                notice_text=notice_text,
                refresh_harness=refresh_harness,
                clear_quota=clear_quota,
            )
            return
        if isinstance(event.button, SavedProfileDeleteButton):
            if not self.owns_local_harness_storage:
                return
            profile = event.button.profile
            deleted, notice_text = await execute_saved_profile_delete(
                profile,
                is_zh=self.is_zh,
            )
            if deleted:
                await self._finish_account_mutation(
                    notice_text=notice_text,
                    refresh_harness=profile.harness,
                )
            return
        if button_id.startswith("btn-keytoggle-"):
            if self.owns_local_harness_storage:
                self.toggle_harness_key_row(button_id.removeprefix("btn-keytoggle-"))
            return
        if button_id.startswith("btn-use-oauth-"):
            if self.owns_local_harness_storage:
                await self.apply_harness_oauth_mode(button_id.removeprefix("btn-use-oauth-"))
            return
        if button_id.startswith("btn-apply-keys-"):
            if self.owns_local_harness_storage:
                await self.apply_harness_api_keys_from_input(
                    button_id.removeprefix("btn-apply-keys-")
                )
            return
        if button_id.startswith("btn-login-"):
            if not self.owns_local_harness_storage:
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
                    BudgetModalOutcome(
                        saved=False,
                        resume_requested=False,
                        accounts_mutated=self.account_pool_mutated,
                        message=message,
                    )
                )
            else:
                self.query_one("#budget-error", Static).update(message)
            return
        if button_id.startswith("btn-logout-"):
            if not self.owns_local_harness_storage:
                return
            harness_key = button_id.removeprefix("btn-logout-")
            await asyncio.to_thread(sign_out_active_profile, harness_key)
            await self._finish_account_mutation(refresh_harness=harness_key, clear_quota=True)
            return
        if button_id.startswith("role-dec-"):
            self.adjust_role_concurrency(int(button_id.removeprefix("role-dec-")), -1)
            return
        if button_id.startswith("role-inc-"):
            self.adjust_role_concurrency(int(button_id.removeprefix("role-inc-")), 1)
            return
        if self.apply_limit_action(button_id):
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
            from forersi.agent_runtimes.authentication import (
                default_effort_for_harness_model,
                default_harness_allocation_model,
            )

            agy_model = default_harness_allocation_model(
                "antigravity",
                session_directory=self.session_directory,
            )
            agy_effort = default_effort_for_harness_model(
                "antigravity",
                agy_model,
                session_directory=self.session_directory,
            )
            self.apply_backend_preset(
                "antigravity",
                lead_model=agy_model,
                pool_model=agy_model,
                lead_effort=agy_effort,
                pool_effort=agy_effort,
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
            await self.commit_changes(resume_after=False)
            return
        if button_id == "btn-save-resume":
            await self.commit_changes(resume_after=True)

    async def refresh_account_statuses(self) -> None:
        """Refresh account badges, multi-account pools, and seat bindings via `AccountPoolSnapshot`."""
        if not (self.owns_local_harness_storage or self.is_remote_ssh):
            return
        is_zh = self.is_zh
        recorded_pool_counts = self._read_recorded_pool_counts()
        paused_harnesses = (
            self.current_paused_quota_harnesses() if self.owns_local_harness_storage else set()
        )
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
                session_directory=self.session_directory,
                remote_ssh=self.is_remote_ssh,
                owns_local_storage=self.owns_local_harness_storage,
                recorded_pool_count=recorded_pool_counts.get(harness_key, 0),
            )
            self.account_statuses[harness_key] = account_status
            with suppress(NoMatches, WrongType):
                self.query_one(f"#acct-head-{harness_key}", Static).update(
                    self._account_status_text(harness_key)
                )
            if self.owns_local_harness_storage:
                next_stamp = (
                    active_account_profile_stamp(harness_key),
                    account_status.status_badge,
                )
                if next_stamp != self._account_quota_stamps.get(harness_key):
                    self._account_quota_stamps[harness_key] = next_stamp
                    self.query_account_quota(harness_key, force=False)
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
        if self.owns_local_harness_storage:
            with suppress(NoMatches, WrongType):
                desktop_row = self.query_one(DesktopAgySyncRow)
                desktop_status = await desktop_row.reload_desktop_status()
                self._desktop_agy_status = desktop_status
                self._desktop_agy_fingerprint = desktop_status.fingerprint
                if desktop_status.signed_in:
                    desktop_matched_id = desktop_status.matched_profile_id
        for row in self.query(SavedProfileRow):
            matched_id = desktop_matched_id if row.harness == "antigravity" else None
            changed = await row.reload_profiles(desktop_matched_profile_id=matched_id)
            if changed and self.owns_local_harness_storage:
                if row.shows_pool_cards:
                    with suppress(NoMatches, WrongType):
                        self.query_one(f"#quota-{row.harness}", Static).display = False
                self.query_account_quota(row.harness, force=False)
        if not self.owns_local_harness_storage:
            self._sync_snapshot_active_quotas()
            return
        for harness_key in ALL_HARNESS_KEYS:
            with suppress(NoMatches, WrongType):
                snap = describe_session_auth(harness_key, self.session_directory)
                toggle_btn = self.query_one(f"#btn-keytoggle-{harness_key}", Button)
                toggle_btn.label = apikey_toggle_action_label(
                    harness_key,
                    self.session_directory,
                    expanded=(harness_key in self.expanded_key_harnesses),
                )
                toggle_btn.set_class(snap.mode == "api_key", "-key-active")
                self.query_one(
                    f"#btn-use-oauth-{harness_key}", Button
                ).label = oauth_mode_action_label(
                    harness_key,
                    self.session_directory,
                    is_zh=is_zh,
                )
                self.query_one(
                    f"#in-apikeys-{harness_key}", Input
                ).placeholder = format_session_api_keys_placeholder(
                    harness_key,
                    self.session_directory,
                    is_zh=is_zh,
                )

    def toggle_harness_key_row(self, harness_key: str) -> None:
        """Expand or collapse the session API key row for `harness_key`."""
        if harness_key in self.expanded_key_harnesses:
            self.expanded_key_harnesses.discard(harness_key)
        else:
            self.expanded_key_harnesses.add(harness_key)
        with suppress(NoMatches, WrongType):
            row = self.query_one(f"#auth-row-{harness_key}", Container)
            row.display = harness_key in self.expanded_key_harnesses
            row.set_class(0 < self.size.width < 94, "-stacked")
            toggle_btn = self.query_one(f"#btn-keytoggle-{harness_key}", Button)
            toggle_btn.label = apikey_toggle_action_label(
                harness_key,
                self.session_directory,
                expanded=(harness_key in self.expanded_key_harnesses),
            )
            if harness_key in self.expanded_key_harnesses:
                self.query_one(f"#in-apikeys-{harness_key}", Input).focus()

    async def reprobe_active_session_key_pools(self) -> None:
        """Re-verify configured session API key pools (`use_cache=False`) when Refresh is pressed."""
        active_harnesses = [
            harness_key
            for harness_key in ALL_HARNESS_KEYS
            if describe_session_auth(harness_key, self.session_directory).mode == "api_key"
        ]
        if not active_harnesses:
            return
        warning_widget = self.query_one("#budget-warning", Static)
        warning_widget.update(
            "正在核验会话 API Key 可用性…" if self.is_zh else "Verifying session API keys…"
        )
        reports = await asyncio.gather(
            *(
                probe_session_api_key_pool(
                    harness_key,
                    self.session_directory,
                    default_model=infer_active_harness_model(
                        self.latest_revision,
                        harness_key,
                        default_harness=self.default_harness,
                    ),
                    use_cache=False,
                )
                for harness_key in active_harnesses
            )
        )
        notices = [
            report.format_quarantine_notice(is_zh=self.is_zh)
            for report in reports
            if report.quarantined_verdicts
        ]
        warning_widget.update("；".join(notices) if notices else "")

    async def apply_harness_oauth_mode(self, harness_key: str) -> None:
        """Switch `harness_key` back to local OAuth subscription or active profile live in place."""
        error_widget = self.query_one("#budget-error", Static)
        warning_widget = self.query_one("#budget-warning", Static)
        try:
            await asyncio.to_thread(
                switch_session_to_local_oauth,
                harness_key,
                self.session_directory,
            )
        except OSError as exc:
            error_widget.update(str(exc))
            return
        warning_widget.update("")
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

    async def apply_harness_api_keys_from_input(self, harness_key: str) -> bool:
        """Run 1-token generation checks and persist slot-pinned API keys (`0o600`) for `harness_key`."""
        error_widget = self.query_one("#budget-error", Static)
        warning_widget = self.query_one("#budget-warning", Static)
        input_widget = self.query_one(f"#in-apikeys-{harness_key}", Input)
        apply_btn = self.query_one(f"#btn-apply-keys-{harness_key}", Button)
        raw_value = input_widget.value.strip()
        if not raw_value:
            error_widget.update(
                "请先填入至少 1 把 API Key。" if self.is_zh else "Enter at least one API key first."
            )
            return False

        error_widget.update("")
        warning_widget.update(
            "正在并发执行 1-Token 生成验活…" if self.is_zh else "Verifying 1-token generation…"
        )
        apply_btn.disabled = True
        try:
            report = await probe_and_configure_session_api_keys(
                harness_key,
                self.session_directory,
                raw_value,
                default_model=infer_active_harness_model(
                    self.latest_revision,
                    harness_key,
                    default_harness=self.default_harness,
                ),
                is_zh=self.is_zh,
            )
        except ApiKeyProbeError as exc:
            warning_widget.update("")
            error_widget.update(exc.report.format_failure_summary(is_zh=self.is_zh))
            return False
        except (ValueError, OSError) as exc:
            warning_widget.update("")
            error_widget.update(str(exc))
            return False
        finally:
            apply_btn.disabled = False

        input_widget.value = ""
        self.account_pool_mutated = True
        quarantine_notice = report.format_quarantine_notice(is_zh=self.is_zh)
        warning_widget.update(quarantine_notice)
        self.clear_account_quota(harness_key)
        await self.refresh_account_statuses()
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
        updated = adjust_allocations_concurrency(allocations, delta)
        if updated is None:
            return
        input_widget.value = format_allocation_spec(
            updated,
            default_harness=self.default_harness,
        )
        self.query_one(f"#role-count-{role_index}", Static).update(count_active_role_slots(updated))

    def map_role_inputs(
        self,
        transform: Callable[[str, list[AgentAllocation]], tuple[str, str]],
        *,
        skip_invalid: bool = False,
    ) -> None:
        """Apply `transform(role_name, allocations) -> (spec, count_label)` across all role rows."""
        if self.latest_revision is None:
            return
        roles = self.latest_revision.task_submission.agent_team.roles
        for role_index, role_name in enumerate(self.role_keys):
            input_widget = self.query_one(f"#in-role-{role_index}", Input)
            prior = roles[role_name]
            try:
                allocations = parse_role_allocations_spec(
                    input_widget.value,
                    default_harness=self.default_harness,
                    prior_allocations=prior,
                )
            except ValueError:
                if skip_invalid:
                    continue
                allocations = prior
            spec, count_label = transform(role_name, allocations)
            input_widget.value = spec
            self.query_one(f"#role-count-{role_index}", Static).update(count_label)

    def prune_zero_quota_slots(self) -> None:
        """Remove inactive `x 0` standby entries across all role inputs."""
        self.map_role_inputs(
            lambda _role, allocs: (
                format_allocation_spec(
                    kept := prune_zero_quota_allocations(allocs),
                    default_harness=self.default_harness,
                ),
                count_active_role_slots(kept),
            ),
            skip_invalid=True,
        )

    def apply_agy_hybrid_preset(self) -> None:
        """Configure Explorers as `1 Carbon@medium + (N-1) Neon@high` and other roles on `agy`."""
        self.map_role_inputs(build_agy_hybrid_role_spec)

    def apply_limit_action(self, button_id: str) -> bool:
        """Handle quick budget bump and clear buttons, returning `True` when matched."""
        selectors = {
            "time": "#in-time-budget",
            "cost": "#in-cost-budget",
            "token": "#in-token-budget",
            "pause_cost": "#in-pause-after-cost",
        }
        kind_hint = (
            "pause_cost"
            if "pause-cost" in button_id
            else (
                "time"
                if "time" in button_id
                else ("cost" if "cost" in button_id else ("token" if "token" in button_id else ""))
            )
        )
        if not kind_hint:
            return False
        widget = self.query_one(selectors[kind_hint], Input)
        result = bump_budget_limit_value(
            button_id,
            widget.value,
            elapsed_seconds=self.effective_elapsed_seconds,
            spent_usd=self.effective_spent_usd,
            used_tokens=self.effective_usage_summary.total.total_tokens,
        )
        if result is None:
            return False
        widget.value = result[1]
        return True

    def append_standby_harness(self, harness_alias: str) -> None:
        """Append an `x 0` standby failover slot for `harness_alias` across all role rows."""
        for role_index in range(len(self.role_keys)):
            input_widget = self.query_one(f"#in-role-{role_index}", Input)
            input_widget.value = append_standby_harness_spec(
                input_widget.value,
                harness_alias,
                session_directory=self.session_directory,
            )

    def apply_backend_preset(
        self,
        harness_alias: str,
        *,
        lead_model: str,
        pool_model: str,
        lead_effort: str | None = None,
        pool_effort: str | None = None,
    ) -> None:
        """Rebind every role row onto `harness_alias` while preserving active concurrency totals."""
        self.map_role_inputs(
            lambda role_name, allocs: build_backend_preset_role_spec(
                role_name,
                allocs,
                harness_alias=harness_alias,
                lead_model=lead_model,
                pool_model=pool_model,
                lead_effort=lead_effort,
                pool_effort=pool_effort,
                session_directory=self.session_directory,
            )
        )

    async def commit_changes(self, *, resume_after: bool) -> None:
        """Validate form inputs, publish a new `TaskRevision` off-thread, and dismiss the modal."""
        error_widget = self.query_one("#budget-error", Static)
        if self.latest_revision is None:
            self._dismiss_without_revision()
            return
        try:
            if self.owns_local_harness_storage:
                for harness_key in ALL_HARNESS_KEYS:
                    with suppress(NoMatches, WrongType):
                        raw_keys = self.query_one(f"#in-apikeys-{harness_key}", Input).value.strip()
                        if raw_keys and not await self.apply_harness_api_keys_from_input(
                            harness_key
                        ):
                            return
            new_time = parse_duration_input(self.query_one("#in-time-budget", Input).value)
            new_cost = parse_usd_input(self.query_one("#in-cost-budget", Input).value)
            new_tokens = parse_token_input(self.query_one("#in-token-budget", Input).value)
            raw_pause_after = self.query_one("#in-pause-after-cost", Input).value
            pause_after_changed = raw_pause_after.strip() != self._initial_pause_after_input
            new_pause_after = parse_usd_input(raw_pause_after) if pause_after_changed else None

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
            record_updates: dict[str, object] = {
                "auto_resume_on_quota_reset": self.auto_resume_on_quota,
                "auto_resume_configured": True,
                **resolve_migrated_entry_harness_updates(
                    new_roles,
                    default_harness=self.default_harness,
                    is_running=(self.workflow_state == WorkflowState.RUNNING),
                ),
            }
            revision = await asyncio.to_thread(
                persist_budget_modal_revision,
                session_directory=self.session_directory,
                output_dir=self.output_dir,
                updated_submission=updated_submission,
                record_updates=record_updates,
                is_remote_ssh=(not self.owns_local_harness_storage),
                auto_resume_on_quota=self.auto_resume_on_quota,
                workflow_state=self.workflow_state,
                resume_after=resume_after,
                pause_diag=self.pause_diag,
                pause_after_changed=pause_after_changed,
                pause_after_delta_usd=new_pause_after,
            )
        except (ValueError, OSError, RuntimeError) as exc:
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
                accounts_mutated=self.account_pool_mutated,
                message=notice_text,
                target_session_dir=self.session_directory,
            )
        )


def persist_budget_modal_revision(
    *,
    session_directory: Path,
    output_dir: Path,
    updated_submission: TaskSubmission,
    record_updates: dict[str, object],
    is_remote_ssh: bool,
    auto_resume_on_quota: bool,
    workflow_state: WorkflowState | None,
    resume_after: bool,
    pause_diag: PauseDiagnostic | None,
    pause_after_changed: bool = False,
    pause_after_delta_usd: float | None = None,
) -> TaskRevision:
    """Sync usage, publish `updated_submission`, update `workflow.json`, and manage recovery helpers."""
    fresh_task = Task(session_directory, auto_start_clock=False)
    fresh_usage = collect_richer_session_usage(session_directory)
    sync_task_store_usage(fresh_task, fresh_usage)
    revision = fresh_task.publish_task(updated_submission, allow_clear_stop=True)
    WorkflowRunner.update_session_record_fields(
        session_directory,
        record_updates,
        output_dir=output_dir,
    )
    if pause_after_changed:
        armed_while_paused = workflow_state != WorkflowState.RUNNING
        if pause_after_delta_usd is None:
            write_operator_pause_state(
                session_directory,
                pause_at_cost_usd=None,
                armed_for_next_resume=False,
                preserve_triggered=(not resume_after),
            )
        else:
            effective_spent = resolve_effective_session_budget_and_usage(
                session_directory,
                own_usage=fresh_usage,
            ).combined_usage.total.cost_usd
            write_operator_pause_state(
                session_directory,
                pause_at_cost_usd=round(max(0.0, effective_spent) + pause_after_delta_usd, 6),
                armed_for_next_resume=armed_while_paused,
                preserve_triggered=(not resume_after),
            )
    if not is_remote_ssh:
        if auto_resume_on_quota:
            if workflow_state == WorkflowState.RUNNING:
                spawn_detached_host_guardian(session_directory.name, session_directory)
            elif not resume_after and pause_diag is not None and pause_diag.kind == "quota":
                spawn_detached_quota_resume_watcher(session_directory.name, session_directory)
        else:
            stop_detached_recovery_helpers(session_directory)
    return revision
