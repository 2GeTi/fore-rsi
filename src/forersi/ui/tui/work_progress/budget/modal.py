# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-LLM modal hub for accounts, collapsed role models, budgets, `--pause-after-cost`, and intent."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import Any, ClassVar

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
    AccountPoolSnapshot,
    ApiKeyProbeError,
    DesktopAgyAccountStatus,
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
from forersi.agent_runtimes.usage.store import infer_role_name, localize_role_noun
from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    format_token_count,
    format_usd,
)
from forersi.config import AgentConfig, UiLanguage, WorkflowConfig
from forersi.sessions.location import owns_native_harness_storage, resolve_remote_ssh_mirror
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
    collect_pi_providers_map,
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
    PauseDiagnostic,
    display_harness_badge,
)
from forersi.ui.tui.work_progress.session.pause_recovery import (
    OperatorPauseState,
    read_operator_pause_state,
    sync_task_store_usage,
    write_operator_pause_state,
)
from forersi.ui.tui.work_progress.session.team_snapshot import QuotaNoticeSnapshot
from forersi.utils.paths import read_json_object
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.exploration_pool import format_seconds
from forersi.workflow_runtimes.exploration_pool.task import (
    HarnessBudget,
    Task,
    TaskRevision,
    TaskSubmission,
)
from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import record_operator_intent
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    effective_quota_auto_resume_enabled,
    read_saved_paused_at_epoch,
    spawn_detached_host_guardian,
    spawn_detached_quota_resume_watcher,
    stop_detached_recovery_helpers,
)
from forersi.workflow_runtimes.subworkflows import (
    resolve_enclosing_parent_session_dir,
    resolve_root_owning_session_dir,
)
from forersi.workflow_runtimes.types import WorkflowState
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

__all__ = [
    "BudgetHarnessModal",
    "BudgetModalOutcome",
    "BudgetModalSnapshot",
    "load_budget_modal_snapshot",
]

# Wheel-safe modal stylesheet using strictly Textual's 7 standard theme variables
# ($background, $foreground, $surface, $panel, $text, $text-muted, $text-disabled).
_BUDGET_MODAL_CSS = """
BudgetHarnessModal { align: center middle; background: transparent; }
BudgetHarnessModal #budget-dialog { width: 130; max-width: 98%; height: 92%; max-height: 46; background: $background; color: $foreground; border: round #64748b; padding: 1 2; }
BudgetHarnessModal #budget-title-row { height: 1; margin-bottom: 1; align-vertical: middle; }
BudgetHarnessModal #budget-title { width: 1fr; min-width: 0; overflow: hidden; text-wrap: nowrap; text-overflow: ellipsis; text-style: bold; }
BudgetHarnessModal #budget-title-actions, BudgetHarnessModal .account-actions-row, BudgetHarnessModal .preset-cluster, BudgetHarnessModal #budget-footer-secondary { width: auto; height: 1; align-vertical: middle; }
BudgetHarnessModal #budget-banner { margin-bottom: 1; }
BudgetHarnessModal #budget-scroll { height: 1fr; }
BudgetHarnessModal .section-header-row { layout: horizontal; height: 1; margin-top: 1; margin-bottom: 1; align-vertical: middle; }
BudgetHarnessModal .section-title { width: 1fr; min-width: 0; overflow: hidden; text-wrap: nowrap; text-overflow: ellipsis; text-style: bold; }
BudgetHarnessModal .field-row, BudgetHarnessModal .account-row, BudgetHarnessModal .cap-row { layout: horizontal; height: 1; margin-bottom: 1; align-vertical: middle; }
BudgetHarnessModal .account-identity-row, BudgetHarnessModal .field-control-row { layout: horizontal; width: 1fr; min-width: 0; height: 1; align-vertical: middle; }
BudgetHarnessModal .account-provider { width: 25; margin-right: 1; min-width: 0; overflow: hidden; text-wrap: nowrap; text-overflow: ellipsis; height: 1; text-style: bold; content-align: left middle; }
BudgetHarnessModal .account-status { width: 1fr; min-width: 0; height: 1; overflow: hidden; content-align: left middle; }
BudgetHarnessModal .field-label { width: 30; color: $text-muted; content-align: left middle; height: 1; }
BudgetHarnessModal .section-hint { width: 100%; height: auto; margin-top: 0; margin-bottom: 1; color: $text-muted; text-wrap: wrap; }
BudgetHarnessModal .cap-label { width: 28; margin-right: 2; color: $text-muted; height: 1; content-align: left middle; }
BudgetHarnessModal .account-quota { display: none; margin: 0 0 1 2; }
BudgetHarnessModal #per-backend-caps-box { height: auto; margin-bottom: 1; }
BudgetHarnessModal .harness-auth-row { layout: horizontal; height: auto; margin-bottom: 1; align-vertical: middle; }
BudgetHarnessModal .harness-auth-row.-stacked { layout: vertical; }
BudgetHarnessModal .harness-auth-head { width: auto; height: 1; align-vertical: middle; }
BudgetHarnessModal .harness-auth-key-row { width: 1fr; height: 1; align-vertical: middle; }
BudgetHarnessModal .harness-auth-row.-stacked > .harness-auth-key-row { width: 100%; margin-top: 1; padding-left: 2; }
BudgetHarnessModal Input, BudgetHarnessModal Input:hover, BudgetHarnessModal Input:focus, BudgetHarnessModal Input.-invalid, BudgetHarnessModal Input.-invalid:focus { height: 1; min-height: 1; scrollbar-size-horizontal: 0; border: none !important; padding: 0 1; background: $surface !important; color: $foreground !important; text-style: none; }
BudgetHarnessModal Input:focus, BudgetHarnessModal Input.-invalid:focus { background: $panel !important; color: $foreground !important; text-style: bold; }
BudgetHarnessModal Input > .input--placeholder { color: $text-muted !important; }
BudgetHarnessModal Input > .input--cursor { background: #2563eb !important; color: #ffffff !important; }
BudgetHarnessModal Button { width: auto; min-width: 0; padding: 0; }
BudgetHarnessModal Button, BudgetHarnessModal Button:hover, BudgetHarnessModal Button:focus, BudgetHarnessModal Button.-active, BudgetHarnessModal Button.-default { height: 1; min-height: 1; border: none !important; tint: transparent; text-style: bold !important; }
BudgetHarnessModal *:disabled, BudgetHarnessModal *:disabled:can-focus { opacity: 1 !important; text-opacity: 1 !important; }
BudgetHarnessModal #preset-bar { layout: horizontal; height: auto; margin-bottom: 1; }
BudgetHarnessModal #preset-bar.-stacked { layout: vertical; }
BudgetHarnessModal #preset-bar.-stacked > #preset-aux-row { margin-top: 1; }
BudgetHarnessModal .preset-btn, BudgetHarnessModal .quick-btn, BudgetHarnessModal .apikey-toggle-btn, BudgetHarnessModal .step-btn, BudgetHarnessModal .login-btn, BudgetHarnessModal .logout-slot, BudgetHarnessModal #btn-save-only, BudgetHarnessModal #btn-cancel { background: $background !important; }
BudgetHarnessModal .preset-btn, BudgetHarnessModal .quick-btn, BudgetHarnessModal .step-btn, BudgetHarnessModal #btn-save-only { color: $foreground !important; }
BudgetHarnessModal .preset-btn { margin-right: 1; }
BudgetHarnessModal .preset-btn:hover, BudgetHarnessModal .preset-btn:focus, BudgetHarnessModal .preset-btn.-active, BudgetHarnessModal .quick-btn:hover, BudgetHarnessModal .quick-btn:focus, BudgetHarnessModal .quick-btn.-active, BudgetHarnessModal .apikey-toggle-btn:hover, BudgetHarnessModal .apikey-toggle-btn:focus, BudgetHarnessModal .apikey-toggle-btn.-active, BudgetHarnessModal .step-btn:hover, BudgetHarnessModal .step-btn:focus, BudgetHarnessModal .step-btn.-active, BudgetHarnessModal #btn-save-only:hover, BudgetHarnessModal #btn-save-only:focus, BudgetHarnessModal #btn-save-only.-active { background: $background !important; color: #2f6fed !important; }
BudgetHarnessModal .compact-input { width: 18; }
BudgetHarnessModal .harness-input { width: 19; margin-right: 1; }
BudgetHarnessModal .role-input { width: 1fr; }
BudgetHarnessModal .role-count { width: 4; height: 1; content-align: center middle; color: #2f6fed; text-style: bold; }
BudgetHarnessModal .quick-btn { margin-left: 1; }
BudgetHarnessModal .apikey-toggle-btn { width: 13; min-width: 13; margin-left: 1; color: $text-muted !important; }
BudgetHarnessModal .apikey-toggle-btn.-key-active { color: #16a34a !important; }
BudgetHarnessModal .step-btn { width: 5; min-width: 5; margin-left: 1; }
BudgetHarnessModal .login-btn { width: 13; min-width: 13; margin-left: 1; color: #2f6fed !important; }
BudgetHarnessModal .login-btn:hover, BudgetHarnessModal .login-btn:focus, BudgetHarnessModal .login-btn.-active { background: $background !important; color: #60a5fa !important; }
BudgetHarnessModal .logout-slot { width: 12; min-width: 12; margin-left: 1; color: $text-muted !important; }
BudgetHarnessModal .logout-slot:hover, BudgetHarnessModal .logout-slot:focus, BudgetHarnessModal .logout-slot.-active { background: #e11d48 !important; color: #ffffff !important; }
BudgetHarnessModal .logout-spacer { width: 12; min-width: 12; height: 1; margin-left: 1; }
BudgetHarnessModal #budget-warning { color: #d97706; height: auto; }
BudgetHarnessModal #budget-error { color: #e11d48; height: auto; }
BudgetHarnessModal #budget-footer { layout: horizontal; height: 1; margin-top: 1; align-horizontal: right; }
BudgetHarnessModal #budget-footer Button { margin-left: 1; height: 1; padding: 0 1; border: none !important; }
BudgetHarnessModal #btn-save-resume, BudgetHarnessModal #btn-save-live { background: #2563eb !important; color: #ffffff !important; }
BudgetHarnessModal #btn-save-resume:hover, BudgetHarnessModal #btn-save-resume:focus, BudgetHarnessModal #btn-save-resume.-active, BudgetHarnessModal #btn-save-live:hover, BudgetHarnessModal #btn-save-live:focus, BudgetHarnessModal #btn-save-live.-active { background: #1d4ed8 !important; color: #ffffff !important; }
BudgetHarnessModal #btn-cancel { color: $text-muted !important; }
BudgetHarnessModal #btn-cancel:hover, BudgetHarnessModal #btn-cancel:focus, BudgetHarnessModal #btn-cancel.-active { background: $background !important; color: $foreground !important; }
BudgetHarnessModal Button:disabled, BudgetHarnessModal Button:disabled:hover, BudgetHarnessModal Button:disabled:focus, BudgetHarnessModal Button:disabled.-active, BudgetHarnessModal #budget-footer Button:disabled, BudgetHarnessModal #budget-footer Button:disabled:hover, BudgetHarnessModal #budget-footer Button:disabled:focus { height: 1; min-height: 1; border: none !important; tint: transparent; background: $background !important; color: $text-disabled !important; text-style: dim !important; }
BudgetHarnessModal #budget-dialog.-narrow { width: 100%; max-width: 100%; padding: 0 1; height: 98%; max-height: 54; }
BudgetHarnessModal #budget-dialog.-narrow #budget-scroll { scrollbar-size-vertical: 1; }
BudgetHarnessModal #budget-dialog.-narrow #budget-title-row, BudgetHarnessModal #budget-dialog.-narrow .section-header-row.-with-action, BudgetHarnessModal #budget-dialog.-narrow .account-row, BudgetHarnessModal #budget-dialog.-narrow .field-row, BudgetHarnessModal #budget-dialog.-narrow .cap-row, BudgetHarnessModal #budget-dialog.-narrow .account-identity-row { layout: vertical; height: auto; align-vertical: top; }
BudgetHarnessModal #budget-dialog.-narrow #budget-title { width: 100%; height: auto; text-wrap: wrap; }
BudgetHarnessModal #budget-dialog.-narrow #budget-title-actions, BudgetHarnessModal #budget-dialog.-narrow .account-actions-row { width: 100%; height: 1; }
BudgetHarnessModal #budget-dialog.-narrow #budget-title-actions > Button:first-of-type, BudgetHarnessModal #budget-dialog.-narrow .section-header-row.-with-action > Button { margin-left: 0; }
BudgetHarnessModal #budget-dialog.-narrow .section-header-row.-with-action > .section-title, BudgetHarnessModal #budget-dialog.-narrow .account-provider, BudgetHarnessModal #budget-dialog.-narrow .field-label, BudgetHarnessModal #budget-dialog.-narrow .cap-label { width: 100%; margin-right: 0; }
BudgetHarnessModal #budget-dialog.-narrow .field-row.-inline-narrow { layout: horizontal; height: 1; align-vertical: middle; }
BudgetHarnessModal #budget-dialog.-narrow .field-row.-inline-narrow > .field-label { width: 22; }
BudgetHarnessModal #budget-dialog.-narrow .account-status { width: 100%; height: auto; text-wrap: wrap; padding-left: 2; }
BudgetHarnessModal #budget-dialog.-narrow .field-control-row { width: 100%; height: 1; padding-left: 2; }
BudgetHarnessModal #budget-dialog.-narrow #preset-primary-row { layout: grid; grid-size: 2; grid-columns: auto auto; grid-gutter: 0 1; width: auto; height: auto; }
BudgetHarnessModal #budget-dialog.-narrow #preset-primary-row .preset-btn { margin-right: 0; }
BudgetHarnessModal #budget-dialog.-narrow .compact-input { width: 1fr; min-width: 12; }
BudgetHarnessModal #budget-dialog.-narrow .harness-input { width: 1fr; }
BudgetHarnessModal #budget-dialog.-narrow .account-actions-row > Button, BudgetHarnessModal #budget-dialog.-narrow .apikey-toggle-btn, BudgetHarnessModal #budget-dialog.-narrow .login-btn, BudgetHarnessModal #budget-dialog.-narrow .logout-slot { width: auto; min-width: 0; margin-left: 0; margin-right: 1; }
BudgetHarnessModal #budget-dialog.-narrow .logout-spacer { display: none; }
BudgetHarnessModal #budget-dialog.-narrow #budget-footer { layout: vertical; height: auto; align-horizontal: right; }
BudgetHarnessModal #budget-dialog.-narrow #budget-footer-secondary { width: 100%; height: 1; align-horizontal: right; }
BudgetHarnessModal #budget-dialog.-narrow #btn-save-resume, BudgetHarnessModal #budget-dialog.-narrow #btn-save-live { width: 100%; margin-left: 0; margin-top: 1; }
SavedProfileRow { layout: vertical; height: auto; margin-bottom: 1; }
SavedProfileRow .backup-section-head, SavedProfileRow .seat-section-head { layout: horizontal; height: auto; align-vertical: middle; }
SavedProfileRow .seat-section-head { margin-top: 1; }
SavedProfileRow .backup-section-label, SavedProfileRow .seat-section-label { width: 1fr; height: auto; text-wrap: wrap; color: $text-muted; }
SavedProfileRow .backup-profile-card { layout: vertical; height: auto; padding-left: 2; }
SavedProfileRow .backup-profile-head, SavedProfileRow .seat-assign-row { layout: horizontal; height: auto; align-vertical: top; }
SavedProfileRow .seat-assign-row { padding-left: 2; }
SavedProfileRow .backup-profile-identity, SavedProfileRow .seat-assign-target { width: 1fr; min-width: 0; height: auto; text-wrap: wrap; }
SavedProfileRow .backup-profile-identity { content-align: left top; }
SavedProfileRow .seat-assign-name { width: 38; min-width: 0; height: auto; text-wrap: wrap; }
SavedProfileRow .backup-profile-actions, SavedProfileRow .seat-assign-actions { width: auto; height: 1; align-vertical: middle; }
SavedProfileRow .backup-profile-quota { height: auto; padding-left: 2; margin-bottom: 1; }
SavedProfileRow.-narrow .backup-section-head, SavedProfileRow.-narrow .seat-section-head, SavedProfileRow.-narrow .backup-profile-head, SavedProfileRow.-narrow .seat-assign-row { layout: vertical; height: auto; align-vertical: top; }
SavedProfileRow.-narrow .backup-section-label, SavedProfileRow.-narrow .seat-section-label, SavedProfileRow.-narrow .backup-profile-identity, SavedProfileRow.-narrow .seat-assign-name, SavedProfileRow.-narrow .seat-assign-target { width: 100%; height: auto; text-wrap: wrap; }
SavedProfileRow.-narrow .seat-section-head > Button { margin-left: 0; }
SavedProfileRow.-narrow .backup-profile-card, SavedProfileRow.-narrow .backup-profile-quota { padding-left: 1; }
SavedProfileRow.-narrow .seat-assign-row { padding-left: 1; margin-bottom: 1; }
SavedProfileRow.-narrow .seat-assign-target, SavedProfileRow.-narrow .seat-assign-actions { padding-left: 1; }
SavedProfileRow.-narrow .backup-profile-actions, SavedProfileRow.-narrow .seat-assign-actions { width: 100%; height: 1; }
SavedProfileRow.-narrow .backup-profile-actions > Button, SavedProfileRow.-narrow .seat-assign-actions > Button { margin-left: 0; margin-right: 1; }
"""


@dataclass(frozen=True, slots=True, kw_only=True)
class BudgetModalOutcome:
    """Result returned to `WorkProgressApp` when `BudgetHarnessModal` closes."""

    saved: bool
    resume_requested: bool
    accounts_mutated: bool = False
    message: str = ""
    target_session_dir: Path | None = None
    switch_session_dir: Path | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class BudgetModalSnapshot:
    """All off-thread disk, SQLite, and Keychain state preloaded before rendering the modal."""

    resolved_session: Path
    resolved_root: Path
    child_session_directories: tuple[Path, ...]
    alternate_target: Path | None
    session_label: str
    alternate_label: str
    latest_revision: TaskRevision | None
    elapsed_seconds: float
    auto_resume_on_quota: bool
    default_harness: str
    remote_ssh_target: str | None
    owns_local_harness_storage: bool
    pool_snapshot: AccountPoolSnapshot
    account_statuses: Mapping[str, HarnessAccountStatus]
    session_auth_by_harness: Mapping[str, Any]
    account_quota_stamps: Mapping[str, tuple[tuple[str, int, int], str]]
    desktop_agy_status: DesktopAgyAccountStatus | None
    desktop_in_pool: bool
    pi_providers_by_profile: Mapping[str, tuple[str, ...]]
    remote_pools_mtime_ns: int
    pause_state: OperatorPauseState


def _read_recorded_pool_counts(session_directory: Path) -> dict[str, int]:
    states = (
        read_json_object(WorkflowRunner.runtime_directory(session_directory) / "agent_states.json")
        or {}
    )
    raw_pools = states.get("oauth_pools")
    if not isinstance(raw_pools, dict):
        return {}
    return {
        hk: rc
        for hk, entry in raw_pools.items()
        if isinstance(hk, str)
        and isinstance(entry, dict)
        and isinstance(rc := entry.get("enabled_count"), int)
        and not isinstance(rc, bool)
        and rc > 0
    }


def _read_remote_pools_mtime_ns(root_dir: Path, session_dir: Path, *, is_remote_ssh: bool) -> int:
    if not is_remote_ssh:
        return 0
    for cand in (root_dir, session_dir):
        with suppress(OSError):
            return (
                (cand / WorkflowConfig.RUNTIME_DIR_NAME / REMOTE_ACCOUNT_POOLS_FILENAME)
                .stat()
                .st_mtime_ns
            )
    return 0


def _group_budget_role_keys(role_keys: Sequence[str]) -> list[tuple[str, tuple[str, ...]]]:
    """Collapse duplicate/aliased role keys sharing one canonical role into a single modal row."""
    groups: list[tuple[str, list[str]]] = []
    idx_by_canon: dict[str, int] = {}
    for key in role_keys:
        canon = infer_role_name(key, {}) or key.strip().lower()
        if canon not in idx_by_canon:
            idx_by_canon[canon] = len(groups)
            groups.append((key, [key]))
        else:
            groups[idx_by_canon[canon]][1].append(key)
    return [(p, tuple(ms)) for p, ms in groups]


def load_budget_modal_snapshot(
    *,
    session_directory: Path,
    root_session_directory: Path | None = None,
    child_session_directories: Sequence[Path] = (),
    language: UiLanguage,
    pause_diag: PauseDiagnostic | None,
    quota_notices: tuple[QuotaNoticeSnapshot, ...] = (),
    fallback_auto_resume: bool = False,
) -> BudgetModalSnapshot:
    """Load all budget modal disk, SQLite, and Keychain state off the UI thread in one pass."""
    rsess = resolve_root_owning_session_dir(session_directory)
    rroot = resolve_root_owning_session_dir(root_session_directory or rsess)
    rchild = tuple(
        rc
        for p in child_session_directories
        if resolve_enclosing_parent_session_dir(rc := p.resolve()) is None
    )
    alt = rroot if rsess != rroot else next((c for c in rchild if c != rsess and c.is_dir()), None)
    store = Task(rsess, auto_start_clock=False)
    lrev = store.current_task
    wrec = (
        read_json_object(
            WorkflowRunner.runtime_directory(rsess) / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )
    def_h = str(wrec.get("harness") or AgentConfig.harness)
    rem_t = next(
        (t for d in (rsess, rroot) if (t := resolve_remote_ssh_mirror(d)[0]) is not None), None
    )
    is_rem = rem_t is not None
    owns = not is_rem and owns_native_harness_storage(rsess)
    psnap = load_account_pool_snapshot(
        rsess, remote_ssh=is_rem, remote_ssh_target=rem_t, owns_local_storage=owns
    )
    rcnts = _read_recorded_pool_counts(rsess)
    paused_h = (
        resolve_paused_quota_harnesses(
            pause_diag=pause_diag,
            session_directory=rsess,
            paused_at=read_saved_paused_at_epoch(rsess),
            latest_revision=lrev,
            default_harness=def_h,
            stop_reason=(str(wrec.get("stop_reason") or "").strip() or None),
        )
        if owns
        else set()
    )
    statuses = {
        hk: probe_harness_account_status(
            hk,
            is_zh=(language == "zh"),
            quota_notice=next((n for n in quota_notices if n.harness == hk), None),
            pause_diag=pause_diag,
            paused_on_quota=(hk in paused_h),
            session_directory=rsess,
            remote_ssh=is_rem,
            owns_local_storage=owns,
            recorded_pool_count=rcnts.get(hk, 0),
            pool_snapshot=psnap,
        )
        for hk in ALL_HARNESS_KEYS
    }
    auths = {hk: describe_session_auth(hk, rsess) for hk in ALL_HARNESS_KEYS} if owns else {}
    stamps = (
        {
            hk: (active_account_profile_stamp(hk), statuses[hk].status_badge)
            for hk in ALL_HARNESS_KEYS
        }
        if owns
        else {}
    )
    desk = inspect_desktop_agy_account() if owns else None
    desk_in = bool(
        desk
        and desk.signed_in
        and desk.matched_profile_id
        and desk.matched_profile_id in psnap.harnesses["antigravity"].enabled_profile_ids
    )
    pi_v = psnap.harnesses.get("pi")
    pi_p = collect_pi_providers_map(pi_v.profiles) if (pi_v and owns) else {}
    return BudgetModalSnapshot(
        resolved_session=rsess,
        resolved_root=rroot,
        child_session_directories=rchild,
        alternate_target=alt,
        session_label=WorkflowRunner.display_session_name(rsess),
        alternate_label=WorkflowRunner.display_session_name(alt) if alt else "",
        latest_revision=lrev,
        elapsed_seconds=float(store.elapsed_seconds),
        auto_resume_on_quota=effective_quota_auto_resume_enabled(
            rsess, fallback_enabled=fallback_auto_resume
        ),
        default_harness=def_h,
        remote_ssh_target=rem_t,
        owns_local_harness_storage=owns,
        pool_snapshot=psnap,
        account_statuses=statuses,
        session_auth_by_harness=auths,
        account_quota_stamps=stamps,
        desktop_agy_status=desk,
        desktop_in_pool=desk_in,
        pi_providers_by_profile=pi_p,
        remote_pools_mtime_ns=_read_remote_pools_mtime_ns(rroot, rsess, is_remote_ssh=is_rem),
        pause_state=read_operator_pause_state(rsess),
    )


class BudgetHarnessModal(ModalScreen[BudgetModalOutcome | None]):
    """Zero-LLM modal hub backed by a preloaded `BudgetModalSnapshot` (zero UI-thread disk I/O)."""

    CSS = _BUDGET_MODAL_CSS
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("b,a", "cancel", "Cancel", show=False),
    ]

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
        snapshot: BudgetModalSnapshot | None = None,
    ) -> None:
        super().__init__()
        snap = snapshot or load_budget_modal_snapshot(
            session_directory=session_directory,
            root_session_directory=root_session_directory,
            child_session_directories=child_session_directories,
            language=language,
            pause_diag=pause_diag,
            quota_notices=quota_notices,
            fallback_auto_resume=fallback_auto_resume,
        )
        self.output_dir, self.language, self.usage_summary = output_dir, language, usage_summary
        self.workflow_state, self.pause_diag, self.quota_notices = (
            workflow_state,
            pause_diag,
            quota_notices,
        )
        self.fallback_auto_resume, self.account_pool_mutated = fallback_auto_resume, False
        self._active_quotas: dict[str, AccountQuota] = {}
        self.session_directory, self.root_session_directory = (
            snap.resolved_session,
            snap.resolved_root,
        )
        self.child_session_directories, self._alternate_target = (
            snap.child_session_directories,
            snap.alternate_target,
        )
        self._session_label, self._alternate_label = snap.session_label, snap.alternate_label
        self.latest_revision, self._elapsed_seconds = snap.latest_revision, snap.elapsed_seconds
        self.auto_resume_on_quota, self.default_harness = (
            snap.auto_resume_on_quota,
            snap.default_harness,
        )
        self.remote_ssh_target, self.is_remote_ssh = (
            snap.remote_ssh_target,
            snap.remote_ssh_target is not None,
        )
        self.owns_local_harness_storage, self._pool_snapshot = (
            snap.owns_local_harness_storage,
            snap.pool_snapshot,
        )
        self.account_statuses = dict(snap.account_statuses)
        self._session_auth = dict(snap.session_auth_by_harness)
        self._account_quota_stamps = dict(snap.account_quota_stamps)
        self._desktop_agy_status, self._desktop_in_pool = (
            snap.desktop_agy_status,
            snap.desktop_in_pool,
        )
        self._desktop_agy_fingerprint = (
            snap.desktop_agy_status.fingerprint if snap.desktop_agy_status else ""
        )
        self._pi_providers, self._remote_pools_mtime_ns = (
            dict(snap.pi_providers_by_profile),
            snap.remote_pools_mtime_ns,
        )
        self._pause_state = snap.pause_state
        raw_roles = (
            list(self.latest_revision.task_submission.agent_team.roles)
            if self.latest_revision
            else []
        )
        self.role_groups = _group_budget_role_keys(raw_roles)
        self.role_keys = [p for p, _ in self.role_groups]
        self.caps_expanded = bool(
            self.latest_revision
            and self.latest_revision.task_submission.constraints.harness_budgets
        )
        self.expanded_key_harnesses = {
            hk for hk, auth in self._session_auth.items() if auth.mode == "api_key"
        }

    @property
    def is_zh(self) -> bool:
        return self.language == "zh"

    def _is_narrow(self) -> bool:
        return 0 < self.size.width < 88

    def _acct_text(self, hk: str, narrow: bool | None = None) -> Text:
        return render_harness_account_summary(
            self.account_statuses[hk],
            self.usage_summary.by_harness.get(hk, TokenUsage()),
            narrow=(self._is_narrow() if narrow is None else narrow),
        )

    def _pool_shows_quotas(self, hk: str) -> bool:
        if hk not in ISOLATED_PROFILE_HARNESSES:
            return False
        with suppress(NoMatches, WrongType):
            return self.query_one(f"#profiles-{hk}", SavedProfileRow).shows_pool_cards
        return False

    def _set_quota_label(
        self, hk: str, quota: AccountQuota | None, *, narrow: bool | None = None
    ) -> None:
        if quota is not None and quota.readings:
            self._active_quotas[hk] = quota
        else:
            self._active_quotas.pop(hk, None)
        with suppress(NoMatches, WrongType):
            lbl = self.query_one(f"#quota-{hk}", Static)
            if quota is None or not quota.readings or self._pool_shows_quotas(hk):
                lbl.display = False
                return
            if txt := format_account_quota(
                quota, is_zh=self.is_zh, narrow=(self._is_narrow() if narrow is None else narrow)
            ):
                lbl.update(Text(txt))
                lbl.display = True
            else:
                lbl.display = False

    def on_mount(self) -> None:
        self.sync_preset_bar_layout()
        if self.owns_local_harness_storage:
            self.query_subscription_quota(force=False)
            self._schedule_external_poll()
        elif self.is_remote_ssh:
            for hk in ALL_HARNESS_KEYS:
                v = self._pool_snapshot.harnesses.get(hk)
                self._set_quota_label(hk, v.active_quota if v else None)
            self.set_interval(0.5, self._poll_remote_pools_delta)

    async def _poll_remote_pools_delta(self) -> None:
        if not self.is_mounted or not self.is_remote_ssh:
            return
        next_mtime = await asyncio.to_thread(
            _read_remote_pools_mtime_ns,
            self.root_session_directory,
            self.session_directory,
            is_remote_ssh=True,
        )
        if next_mtime != self._remote_pools_mtime_ns:
            self._remote_pools_mtime_ns = next_mtime
            await self.refresh_account_statuses()

    def _schedule_external_poll(self) -> None:
        if self.owns_local_harness_storage:
            self.set_timer(random.uniform(6.0, 10.0), self._on_external_poll)

    async def _on_external_poll(self) -> None:
        try:
            if self.owns_local_harness_storage:

                def _chk() -> tuple[bool, DesktopAgyAccountStatus]:
                    ch = any(
                        active_account_profile_stamp(hk)
                        != self._account_quota_stamps.get(hk, (None, ""))[0]
                        for hk in ALL_HARNESS_KEYS
                    )
                    return ch, inspect_desktop_agy_account()

                changed, desk = await asyncio.to_thread(_chk)
                if changed or desk.fingerprint != self._desktop_agy_fingerprint:
                    self._desktop_agy_status, self._desktop_agy_fingerprint = desk, desk.fingerprint
                    await self.refresh_account_statuses()
        finally:
            if self.is_mounted and self.owns_local_harness_storage:
                self._schedule_external_poll()

    def on_resize(self, event: events.Resize) -> None:
        self.sync_preset_bar_layout(event.size.width)

    def sync_preset_bar_layout(self, viewport_width: int | None = None) -> None:
        w = viewport_width if viewport_width is not None else self.size.width
        narrow = 0 < w < 88
        with suppress(NoMatches, WrongType):
            self.query_one("#budget-dialog", Vertical).set_class(narrow, "-narrow")
        with suppress(NoMatches, WrongType):
            self.query_one("#preset-bar", Container).set_class(0 < w < 98, "-stacked")
        for row in self.query(".harness-auth-row"):
            row.set_class(0 < w < 94, "-stacked")
        for prow in self.query(SavedProfileRow):
            prow.set_narrow(narrow)
        for hk in ALL_HARNESS_KEYS:
            with suppress(NoMatches, WrongType):
                self.query_one(f"#acct-head-{hk}", Static).update(
                    self._acct_text(hk, narrow=narrow)
                )
            if hk in self._active_quotas:
                self._set_quota_label(hk, self._active_quotas[hk], narrow=narrow)

    def query_subscription_quota(self, *, force: bool = False) -> None:
        if self.owns_local_harness_storage:
            for idx, hk in enumerate(ALL_HARNESS_KEYS):
                self.query_account_quota(hk, force=force, stagger_index=idx)

    def query_account_quota(self, harness: str, *, force: bool, stagger_index: int = 0) -> None:
        st, auth = self.account_statuses[harness], self._session_auth.get(harness)
        if not st.cli_installed:
            self.clear_account_quota(harness)
            return
        req = time() if force else 0.0
        if st.signed_in and (auth is None or auth.mode != "api_key"):
            self.run_worker(
                self.show_account_quota(harness, req, stagger_index=stagger_index),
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
                        requested=req,
                    ),
                    group=f"backup-quota-{harness}",
                    exclusive=True,
                )

    def clear_account_quota(self, harness: str) -> None:
        self.workers.cancel_group(self, f"account-quota-{harness}")
        self._set_quota_label(harness, None)

    async def show_account_quota(
        self, harness: str, requested: float, *, stagger_index: int = 0
    ) -> None:
        label = self.query_one(f"#quota-{harness}", Static)
        pid = (
            await asyncio.to_thread(active_account_profile_id, harness)
            if harness in ISOLATED_PROFILE_HARNESSES
            else None
        )
        cached = await asyncio.to_thread(peek_cached_account_quota, harness, profile_id=pid)
        if cached and cached.readings and pid:
            with suppress(NoMatches, WrongType):
                self.query_one(f"#profiles-{harness}", SavedProfileRow).update_profile_quota(
                    pid, cached
                )
        self._set_quota_label(harness, cached)

        def _checking() -> None:
            if pid and self._pool_shows_quotas(harness):
                with suppress(NoMatches, WrongType):
                    self.query_one(f"#profiles-{harness}", SavedProfileRow).mark_profile_checking(
                        pid
                    )
                label.display = False
            elif not label.display:
                label.update("正在查询额度…" if self.is_zh else "Checking quota…")
                label.display = True

        if requested <= 0.0 and (cached is None or (time() - cached.checked) >= 240.0):
            await asyncio.sleep(
                stagger_index * random.uniform(0.45, 0.90) + random.uniform(0.15, 0.65)
            )
        elif requested > 0.0 and stagger_index > 0:
            await asyncio.sleep(stagger_index * random.uniform(0.35, 0.75))
        try:
            q = await refresh_account(
                self.session_directory,
                harness,
                profile_id=pid,
                root_session_directory=self.root_session_directory,
                requested=requested,
                on_checking=_checking,
            )
            if q is None:
                if self._pool_shows_quotas(harness) or not label.display:
                    label.display = False
                return
            if pid:
                with suppress(NoMatches, WrongType):
                    self.query_one(f"#profiles-{harness}", SavedProfileRow).update_profile_quota(
                        pid, q
                    )
            self._set_quota_label(harness, q)
            if not self._pool_shows_quotas(harness) and not label.display:
                label.update(Text("额度未知" if self.is_zh else "Quota unknown"))
                label.display = True
        except (OSError, ValueError, OverflowError):
            self._set_quota_label(harness, None)
            if not self._pool_shows_quotas(harness):
                label.update(Text("额度未知" if self.is_zh else "Quota unknown"))
                label.display = True

    def caps_toggle_label(self) -> Text:
        zh = self.is_zh
        return bracket_button_label(
            ("▴ 收起分项限额" if self.caps_expanded else "▸ 展开分项限额")
            if zh
            else (
                "▴ Collapse per-backend caps" if self.caps_expanded else "▸ Expand per-backend caps"
            )
        )

    def auto_resume_toggle_label(self) -> Text:
        return bracket_button_label(
            ("✓ 已开启" if self.auto_resume_on_quota else "○ 已关闭")
            if self.is_zh
            else ("✓ Enabled" if self.auto_resume_on_quota else "○ Disabled")
        )

    def compose(self) -> ComposeResult:
        zh = self.is_zh
        title = (
            f"账号、模型与预算 ({self._session_label})"
            if zh
            else f"Accounts, Models & Budgets ({self._session_label})"
        )
        sub = self.latest_revision.task_submission if self.latest_revision else None
        norm_hb = sub.constraints.normalized_harness_budgets() if sub else {}
        with Vertical(id="budget-dialog"):
            with Horizontal(id="budget-title-row"):
                yield Static(title, id="budget-title")
                if self._alternate_target or self.owns_local_harness_storage or self.is_remote_ssh:
                    with Horizontal(id="budget-title-actions"):
                        if self._alternate_target:
                            to_root = self._alternate_target == self.root_session_directory
                            lbl = (
                                (f"⇄ {'父' if to_root else '子'}会话 {self._alternate_label}")
                                if zh
                                else (
                                    f"⇄ {'Parent' if to_root else 'Child'} {self._alternate_label}"
                                )
                            )
                            yield Button(
                                bracket_button_label(lbl),
                                id="btn-switch-target-session",
                                classes="quick-btn",
                            )
                        if self.owns_local_harness_storage or self.is_remote_ssh:
                            yield Button(
                                bracket_button_label("↻ 刷新状态" if zh else "↻ Refresh"),
                                id="btn-refresh-auth",
                                classes="quick-btn",
                            )
            if self.pause_diag and self.pause_diag.kind in (
                "fault",
                "deadline",
                "budget",
                "spend_pause",
            ):
                clr = COLOR_ROSE if self.pause_diag.kind == "fault" else COLOR_AMBER
                b = Text(
                    f"! {self.pause_diag.short_masthead or self.pause_diag.title}",
                    style=f"bold {clr}",
                )
                if self.pause_diag.kind in ("fault", "spend_pause") and self.pause_diag.detail:
                    b.append(f"{'：' if zh else ': '}{self.pause_diag.detail}")
                yield Static(b, id="budget-banner")

            with VerticalScroll(id="budget-scroll"):
                with Container(
                    classes=("section-header-row -with-action" if sub else "section-header-row")
                ):
                    yield Static(
                        "1. 后端账号与多账号切换" if zh else "1. Backend accounts & profiles",
                        classes="section-title",
                    )
                    if sub:
                        yield Button(
                            self.caps_toggle_label(),
                            id="btn-toggle-backend-caps",
                            classes="quick-btn",
                        )
                if not self.owns_local_harness_storage:
                    note = (
                        (
                            f"当前连接计算节点 ({self.remote_ssh_target})：下方可管理并发账号池与席位分流。"
                            if zh
                            else f"Connected to compute node ({self.remote_ssh_target}): manage pools and per-seat routing below."
                        )
                        if self.is_remote_ssh
                        else (
                            "当前为离线回放副本，仅展示会话快照。"
                            if zh
                            else "Offline session copy; showing recorded snapshots."
                        )
                    )
                    yield Static(Text(note, style="dim"), id="remote-ssh-account-note")

                show_pool = self.owns_local_harness_storage or self.is_remote_ssh
                for hk in ALL_HARNESS_KEYS:
                    st, auth, can_out = (
                        self.account_statuses[hk],
                        self._session_auth.get(hk),
                        hk in ISOLATED_PROFILE_HARNESSES,
                    )
                    with Container(classes="account-row"):
                        with Container(classes="account-identity-row"):
                            yield Static(st.provider_title, classes="account-provider")
                            yield Static(
                                self._acct_text(hk), id=f"acct-head-{hk}", classes="account-status"
                            )
                        if self.owns_local_harness_storage:
                            sp = Static("", id=f"spacer-logout-{hk}", classes="logout-spacer")
                            sp.display = (not can_out) or (not st.signed_in)
                            with Horizontal(classes="account-actions-row"):
                                k_act = auth is not None and auth.mode == "api_key"
                                yield Button(
                                    apikey_toggle_action_label(
                                        hk,
                                        self.session_directory,
                                        expanded=(hk in self.expanded_key_harnesses),
                                        auth_status=auth,
                                    ),
                                    id=f"btn-keytoggle-{hk}",
                                    classes=(
                                        "apikey-toggle-btn -key-active"
                                        if k_act
                                        else "apikey-toggle-btn"
                                    ),
                                )
                                yield Button(
                                    primary_login_action_label(
                                        hk, signed_in=st.signed_in, is_zh=zh
                                    ),
                                    id=f"btn-login-{hk}",
                                    classes="login-btn",
                                )
                                if can_out:
                                    lb = Button(
                                        logout_action_label(is_zh=zh),
                                        id=f"btn-logout-{hk}",
                                        classes="logout-slot",
                                    )
                                    lb.display = st.signed_in
                                    yield lb
                                yield sp
                    if show_pool:
                        qs = Static(id=f"quota-{hk}", classes="account-quota")
                        qs.display = False
                        yield qs
                    if self.owns_local_harness_storage:
                        ar = Container(id=f"auth-row-{hk}", classes="harness-auth-row")
                        ar.display = hk in self.expanded_key_harnesses
                        with ar:
                            with Horizontal(classes="harness-auth-head"):
                                yield Static(
                                    Text("  会话凭据" if zh else "  Auth mode", style="dim"),
                                    classes="account-provider",
                                )
                                yield Button(
                                    oauth_mode_action_label(
                                        hk, self.session_directory, is_zh=zh, auth_status=auth
                                    ),
                                    id=f"btn-use-oauth-{hk}",
                                    classes="quick-btn",
                                )
                            with Horizontal(classes="harness-auth-key-row"):
                                yield Input(
                                    value="",
                                    password=True,
                                    placeholder=format_session_api_keys_placeholder(
                                        hk, self.session_directory, is_zh=zh, auth_status=auth
                                    ),
                                    id=f"in-apikeys-{hk}",
                                    classes="role-input",
                                )
                                yield Button(
                                    bracket_button_label("验活并启用" if zh else "Verify & Apply"),
                                    id=f"btn-apply-keys-{hk}",
                                    classes="quick-btn",
                                )
                        if hk == "antigravity":
                            yield DesktopAgySyncRow(
                                is_zh=zh,
                                session_directory=self.session_directory,
                                desktop_status=self._desktop_agy_status,
                                api_key_mode=(auth is not None and auth.mode == "api_key"),
                                in_session_pool=self._desktop_in_pool,
                            )
                    if show_pool and can_out:
                        dm = (
                            self._desktop_agy_status.matched_profile_id
                            if (
                                self.owns_local_harness_storage
                                and hk == "antigravity"
                                and self._desktop_agy_status
                                and self._desktop_agy_status.signed_in
                            )
                            else None
                        )
                        yield SavedProfileRow(
                            hk,
                            is_zh=zh,
                            narrow=self._is_narrow(),
                            desktop_matched_profile_id=dm,
                            session_directory=self.session_directory,
                            remote_ssh=self.is_remote_ssh,
                            initial_view=self._pool_snapshot.harnesses.get(hk),
                            pi_providers_by_profile=(self._pi_providers if hk == "pi" else None),
                        )

                if sub is None:
                    yield Static(
                        "完成上方账号登录后返回即可启动任务。"
                        if zh
                        else "Sign in above and return to start the session.",
                        classes="section-hint",
                    )
                else:
                    cbox = Vertical(id="per-backend-caps-box")
                    cbox.display = self.caps_expanded
                    with cbox:
                        for hk in ALL_HARNESS_KEYS:
                            hb = norm_hb.get(hk)
                            with Container(classes="cap-row"):
                                yield Static(
                                    f"  {self.account_statuses[hk].provider_title}",
                                    classes="cap-label",
                                )
                                with Horizontal(classes="field-control-row"):
                                    for val, ph, iid in (
                                        (
                                            f"{hb.cost_budget:g}"
                                            if hb and hb.cost_budget is not None
                                            else "",
                                            "USD 不限" if zh else "USD unlimited",
                                            f"in-hcost-{hk}",
                                        ),
                                        (
                                            format_token_input(hb.token_budget if hb else None),
                                            "Token 不限" if zh else "Tokens unlimited",
                                            f"in-htok-{hk}",
                                        ),
                                    ):
                                        inp = Input(
                                            value=val,
                                            placeholder=ph,
                                            id=iid,
                                            classes="harness-input",
                                        )
                                        inp.display = self.caps_expanded
                                        yield inp

                    with Horizontal(classes="section-header-row"):
                        yield Static(
                            "2. 角色并发与模型" if zh else "2. Role concurrency & models",
                            classes="section-title",
                        )
                    with Container(id="preset-bar"):
                        with Horizontal(id="preset-primary-row", classes="preset-cluster"):
                            for pid, pl in (
                                ("preset-switch-agy", "用 agy" if zh else "Use agy"),
                                ("preset-switch-codex", "用 Codex" if zh else "Use Codex"),
                                ("preset-switch-claude", "用 Claude" if zh else "Use Claude"),
                            ):
                                yield Button(bracket_button_label(pl), id=pid, classes="preset-btn")
                        with Horizontal(id="preset-aux-row", classes="preset-cluster"):
                            for pid, pl in (
                                ("quick-standby-codex", "+Codex"),
                                ("quick-standby-claude", "+Claude"),
                                ("quick-prune-zero", "清 x0" if zh else "Drop x0"),
                            ):
                                yield Button(bracket_button_label(pl), id=pid, classes="preset-btn")

                    for idx, (primary, grouped) in enumerate(self.role_groups):
                        allocs = sub.agent_team.roles[primary]
                        disp = localize_role_noun(primary, "zh") if zh else primary
                        if len(grouped) > 1:
                            disp = f"{disp} (×{len(grouped)})"
                        with Container(classes="field-row"):
                            yield Label(disp, classes="field-label")
                            with Horizontal(classes="field-control-row"):
                                yield Input(
                                    value=format_allocation_spec(
                                        allocs, default_harness=self.default_harness
                                    ),
                                    id=f"in-role-{idx}",
                                    classes="role-input",
                                )
                                yield Button(Text("[−]"), id=f"role-dec-{idx}", classes="step-btn")
                                yield Static(
                                    count_active_role_slots(allocs),
                                    id=f"role-count-{idx}",
                                    classes="role-count",
                                )
                                yield Button(Text("[+]"), id=f"role-inc-{idx}", classes="step-btn")

                    c, tot = sub.constraints, self.usage_summary.total
                    sec3 = (
                        f"3. 时长、预算与增量意图（已运行 {format_seconds(round(self._elapsed_seconds))}，{format_usd(tot.cost_usd)}，{format_token_count(tot.total_tokens)} Token）"
                        if zh
                        else f"3. Limits & incremental intent ({format_seconds(round(self._elapsed_seconds))}, {format_usd(tot.cost_usd)}, {format_token_count(tot.total_tokens)} tok)"
                    )
                    with Horizontal(classes="section-header-row"):
                        yield Static(sec3, classes="section-title")
                    pv = (
                        f"{self._pause_state.pause_at_cost_usd:g}"
                        if self._pause_state.pause_at_cost_usd is not None
                        else ""
                    )
                    for lbl, iid, ival, bumps, cid in (
                        (
                            "运行时间上限" if zh else "Time limit",
                            "in-time-budget",
                            format_duration_input(c.time_budget),
                            (("bump-time-2h", "+2h"), ("bump-time-6h", "+6h")),
                            "clear-time",
                        ),
                        (
                            "总费用上限 (USD)" if zh else "Total USD cap",
                            "in-cost-budget",
                            (f"{c.cost_budget:g}" if c.cost_budget is not None else ""),
                            (("bump-cost-200", "+$200"), ("bump-cost-500", "+$500")),
                            "clear-cost",
                        ),
                        (
                            "阶段暂停 (--pause-after-cost)" if zh else "Pause after cost ($)",
                            "in-pause-after-cost",
                            pv,
                            (("bump-pause-cost-50", "+$50"), ("bump-pause-cost-100", "+$100")),
                            "clear-pause-cost",
                        ),
                        (
                            "总 Token 上限" if zh else "Total token cap",
                            "in-token-budget",
                            format_token_input(c.token_budget),
                            (("bump-token-500m", "+500M"), ("bump-token-2b", "+2B")),
                            "clear-token",
                        ),
                    ):
                        clbl = (
                            ("关闭" if zh else "Off")
                            if cid == "clear-pause-cost"
                            else ("不限" if zh else "None")
                        )
                        with Container(classes="field-row"):
                            yield Label(lbl, classes="field-label")
                            with Horizontal(classes="field-control-row"):
                                yield Input(
                                    value=ival,
                                    placeholder=("不限" if zh else "Unlimited"),
                                    id=iid,
                                    classes="compact-input",
                                )
                                for bid, blbl in bumps:
                                    yield Button(
                                        bracket_button_label(blbl), id=bid, classes="quick-btn"
                                    )
                                yield Button(
                                    bracket_button_label(clbl), id=cid, classes="quick-btn"
                                )
                    with Container(classes="field-row"):
                        yield Label(
                            "增量意图追加" if zh else "Incremental intent", classes="field-label"
                        )
                        with Horizontal(classes="field-control-row"):
                            yield Input(
                                value="",
                                placeholder=(
                                    "仅追加到 operator_intent.md，不改角色系统提示以保热缓存"
                                    if zh
                                    else "Appends to operator_intent.md without busting prompt cache"
                                ),
                                id="in-operator-intent",
                                classes="role-input",
                            )
                    with Horizontal(classes="field-row -inline-narrow"):
                        yield Label(
                            "额度重置自动续跑" if zh else "Quota auto-resume", classes="field-label"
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
                        bracket_button_label("关闭 (Esc)" if zh else "Close (Esc)"), id="btn-cancel"
                    )
                else:
                    with Horizontal(id="budget-footer-secondary"):
                        yield Button(
                            bracket_button_label("取消 (Esc)" if zh else "Cancel (Esc)"),
                            id="btn-cancel",
                        )
                        if self.workflow_state != WorkflowState.RUNNING:
                            yield Button(
                                bracket_button_label("仅保存" if zh else "Save Only"),
                                id="btn-save-only",
                            )
                    if self.workflow_state == WorkflowState.RUNNING:
                        yield Button(
                            bracket_button_label("保存并热生效" if zh else "Save & Apply Live"),
                            id="btn-save-live",
                        )
                    else:
                        yield Button(
                            bracket_button_label("▶ 保存并恢复运行" if zh else "▶ Save & Resume"),
                            id="btn-save-resume",
                        )

    def _dismiss_without_revision(self) -> None:
        self.dismiss(
            BudgetModalOutcome(saved=False, resume_requested=False, accounts_mutated=True)
            if self.account_pool_mutated
            else None
        )

    def action_cancel(self) -> None:
        self._dismiss_without_revision()

    @on(Input.Changed)
    def handle_role_input_changed(self, event: Input.Changed) -> None:
        iid = event.input.id or ""
        if not iid.startswith("in-role-") or self.latest_revision is None:
            return
        with suppress(ValueError, IndexError, NoMatches, WrongType):
            idx = int(iid.removeprefix("in-role-"))
            prior = self.latest_revision.task_submission.agent_team.roles[self.role_keys[idx]]
            parsed = parse_role_allocations_spec(
                event.value, default_harness=self.default_harness, prior_allocations=prior
            )
            self.query_one(f"#role-count-{idx}", Static).update(count_active_role_slots(parsed))

    async def _finish_account_mutation(
        self,
        *,
        notice: str = "",
        refresh_hk: str | None = None,
        clear_q: bool = False,
        force_q: bool = False,
    ) -> None:
        self.account_pool_mutated = True
        self.query_one("#budget-error", Static).update("")
        if self.owns_local_harness_storage:
            if clear_q and refresh_hk:
                self.clear_account_quota(refresh_hk)
            await self.refresh_account_statuses()
            if refresh_hk:
                self.query_account_quota(refresh_hk, force=force_q)
        if notice:
            self.app.notify(notice, timeout=4.0, markup=False)

    @on(Button.Pressed)
    async def handle_button(self, event: Button.Pressed) -> None:
        btn, bid = event.button, event.button.id or ""
        if bid == "btn-cancel":
            self._dismiss_without_revision()
        elif bid == "btn-switch-target-session" and self._alternate_target:
            self.dismiss(
                BudgetModalOutcome(
                    saved=False,
                    resume_requested=False,
                    accounts_mutated=self.account_pool_mutated,
                    switch_session_dir=self._alternate_target,
                )
            )
        elif bid == "btn-refresh-auth":
            if self.owns_local_harness_storage:
                self.account_pool_mutated = True
                await self._reprobe_active_keys()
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
        elif bid == "btn-toggle-backend-caps":
            self.caps_expanded = not self.caps_expanded
            self.query_one("#per-backend-caps-box", Vertical).display = self.caps_expanded
            for hk in ALL_HARNESS_KEYS:
                self.query_one(f"#in-hcost-{hk}", Input).display = self.caps_expanded
                self.query_one(f"#in-htok-{hk}", Input).display = self.caps_expanded
            self.query_one("#btn-toggle-backend-caps", Button).label = self.caps_toggle_label()
        elif isinstance(btn, DesktopAgyActionButton) and self.owns_local_harness_storage:
            imp, msg = await execute_desktop_agy_import(
                activate=btn.activate,
                already_saved=btn.already_saved,
                add_to_pool=btn.add_to_pool,
                session_directory=self.session_directory,
                is_zh=self.is_zh,
            )
            if imp is None:
                self.query_one("#budget-error", Static).update(msg)
            else:
                await self._finish_account_mutation(
                    notice=msg, refresh_hk="antigravity", clear_q=btn.activate, force_q=True
                )
        elif isinstance(
            btn,
            (
                SeatAssignmentCycleButton,
                SeatAssignmentAutoButton,
                SeatAssignmentResetAllButton,
                SavedProfilePoolToggleButton,
                SavedProfileButton,
            ),
        ):
            await self._handle_pool_button(btn)
        elif isinstance(btn, SavedProfileDeleteButton) and self.owns_local_harness_storage:
            deleted, msg = await execute_saved_profile_delete(btn.profile, is_zh=self.is_zh)
            if deleted:
                await self._finish_account_mutation(notice=msg, refresh_hk=btn.profile.harness)
        elif bid.startswith("btn-keytoggle-") and self.owns_local_harness_storage:
            self._toggle_key_row(bid.removeprefix("btn-keytoggle-"))
        elif bid.startswith("btn-use-oauth-") and self.owns_local_harness_storage:
            await self._apply_oauth_mode(bid.removeprefix("btn-use-oauth-"))
        elif bid.startswith("btn-apply-keys-") and self.owns_local_harness_storage:
            await self._apply_api_keys(bid.removeprefix("btn-apply-keys-"))
        elif bid.startswith("btn-login-") and self.owns_local_harness_storage:
            hk = bid.removeprefix("btn-login-")
            mode = (
                "add"
                if (self.account_statuses[hk].signed_in and hk in ISOLATED_PROFILE_HARNESSES)
                else "login"
            )
            ok, msg = await open_harness_login_pane(
                hk, mode=mode, is_zh=self.is_zh, root_session_directory=self.root_session_directory
            )
            if ok:
                self.dismiss(
                    BudgetModalOutcome(
                        saved=False,
                        resume_requested=False,
                        accounts_mutated=self.account_pool_mutated,
                        message=msg,
                    )
                )
            else:
                self.query_one("#budget-error", Static).update(msg)
        elif bid.startswith("btn-logout-") and self.owns_local_harness_storage:
            hk = bid.removeprefix("btn-logout-")
            await asyncio.to_thread(sign_out_active_profile, hk)
            await self._finish_account_mutation(refresh_hk=hk, clear_q=True)
        elif bid.startswith(("role-dec-", "role-inc-")):
            delta = -1 if bid.startswith("role-dec-") else 1
            self._adjust_role(int(bid.rsplit("-", 1)[1]), delta)
        elif self._apply_limit_action(bid):
            return
        elif bid == "toggle-quota-autoresume":
            self.auto_resume_on_quota = not self.auto_resume_on_quota
            self.query_one(
                "#toggle-quota-autoresume", Button
            ).label = self.auto_resume_toggle_label()
        elif bid.startswith("quick-standby-"):
            for i in range(len(self.role_keys)):
                inp = self.query_one(f"#in-role-{i}", Input)
                inp.value = append_standby_harness_spec(
                    inp.value, bid.removeprefix("quick-standby-")
                )
        elif bid == "quick-prune-zero":
            self._map_roles(
                lambda _r, a: (
                    format_allocation_spec(
                        k := prune_zero_quota_allocations(a), default_harness=self.default_harness
                    ),
                    count_active_role_slots(k),
                ),
                skip_invalid=True,
            )
        elif preset := {
            "preset-switch-agy": ("antigravity", "high", "high"),
            "preset-switch-codex": ("codex", None, None),
            "preset-switch-claude": ("claude", None, None),
        }.get(bid):
            self._map_roles(
                lambda r, a, p=preset: build_backend_preset_role_spec(
                    r,
                    a,
                    harness_alias=p[0],
                    lead_effort=p[1],
                    pool_effort=p[2],
                )
            )
        elif bid in ("btn-save-only", "btn-save-live", "btn-save-resume"):
            await self.commit_changes(resume_after=(bid == "btn-save-resume"))

    async def _handle_pool_button(self, btn: Button) -> None:
        if not (self.owns_local_harness_storage or self.is_remote_ssh):
            return
        r_hk: str | None = None
        clr_q = False
        if isinstance(btn, SeatAssignmentCycleButton):
            ok, msg = await execute_seat_account_assignment(
                btn.seat,
                target_profile_id=btn.next_profile_id,
                is_zh=self.is_zh,
                remote_ssh=self.is_remote_ssh,
                session_directory=self.session_directory,
                per_node_scope=btn.per_node_scope,
            )
        elif isinstance(btn, SeatAssignmentAutoButton):
            ok, msg = await execute_seat_account_assignment(
                btn.seat,
                target_profile_id=None,
                is_zh=self.is_zh,
                remote_ssh=self.is_remote_ssh,
                session_directory=self.session_directory,
                per_node_scope=btn.per_node_scope,
            )
        elif isinstance(btn, SeatAssignmentResetAllButton):
            ok, msg = await execute_clear_all_seat_assignments(
                btn.harness,
                session_directory=self.session_directory,
                is_zh=self.is_zh,
                remote_ssh=self.is_remote_ssh,
            )
        elif isinstance(btn, SavedProfilePoolToggleButton):
            ok, msg = await execute_saved_profile_pool_toggle(
                btn.profile,
                session_directory=self.session_directory,
                enable=not btn.in_pool,
                is_zh=self.is_zh,
                remote_ssh=self.is_remote_ssh,
            )
        elif isinstance(btn, SavedProfileButton):
            ok, msg = await execute_saved_profile_switch(
                btn.profile,
                session_directory=self.session_directory,
                is_zh=self.is_zh,
                remote_ssh=self.is_remote_ssh,
            )
            r_hk, clr_q = btn.profile.harness, True
        else:
            return
        if not ok:
            if msg:
                self.query_one("#budget-error", Static).update(msg)
            return
        await self._finish_account_mutation(notice=msg, refresh_hk=r_hk, clear_q=clr_q)

    async def refresh_account_statuses(self) -> None:
        if not (self.owns_local_harness_storage or self.is_remote_ssh):
            return
        snap = await asyncio.to_thread(
            load_budget_modal_snapshot,
            session_directory=self.session_directory,
            root_session_directory=self.root_session_directory,
            child_session_directories=self.child_session_directories,
            language=self.language,
            pause_diag=self.pause_diag,
            quota_notices=self.quota_notices,
            fallback_auto_resume=self.fallback_auto_resume,
        )
        self._pool_snapshot, self.account_statuses = snap.pool_snapshot, dict(snap.account_statuses)
        self._session_auth, self._pi_providers = (
            dict(snap.session_auth_by_harness),
            dict(snap.pi_providers_by_profile),
        )
        for hk in ALL_HARNESS_KEYS:
            st = self.account_statuses[hk]
            with suppress(NoMatches, WrongType):
                self.query_one(f"#acct-head-{hk}", Static).update(self._acct_text(hk))
            if self.owns_local_harness_storage:
                if snap.account_quota_stamps[hk] != self._account_quota_stamps.get(hk):
                    self._account_quota_stamps[hk] = snap.account_quota_stamps[hk]
                    self.query_account_quota(hk, force=False)
                with suppress(NoMatches, WrongType):
                    self.query_one(f"#btn-login-{hk}", Button).label = primary_login_action_label(
                        hk, signed_in=st.signed_in, is_zh=self.is_zh
                    )
                if hk in ISOLATED_PROFILE_HARNESSES:
                    with suppress(NoMatches, WrongType):
                        lb = self.query_one(f"#btn-logout-{hk}", Button)
                        lb.label, lb.display = logout_action_label(is_zh=self.is_zh), st.signed_in
                        self.query_one(f"#spacer-logout-{hk}", Static).display = not st.signed_in
        dm: str | None = None
        if self.owns_local_harness_storage:
            with suppress(NoMatches, WrongType):
                ds = await self.query_one(DesktopAgySyncRow).reload_desktop_status()
                self._desktop_agy_status, self._desktop_agy_fingerprint = ds, ds.fingerprint
                dm = ds.matched_profile_id if ds.signed_in else None
        for row in self.query(SavedProfileRow):
            if (
                await row.reload_profiles(
                    desktop_matched_profile_id=(dm if row.harness == "antigravity" else None),
                    pool_snapshot=snap.pool_snapshot,
                )
                and self.owns_local_harness_storage
            ):
                if row.shows_pool_cards:
                    with suppress(NoMatches, WrongType):
                        self.query_one(f"#quota-{row.harness}", Static).display = False
                self.query_account_quota(row.harness, force=False)
        if not self.owns_local_harness_storage:
            for hk in ALL_HARNESS_KEYS:
                v = snap.pool_snapshot.harnesses.get(hk)
                self._set_quota_label(hk, v.active_quota if v else None)
            return
        for hk in ALL_HARNESS_KEYS:
            auth = self._session_auth.get(hk)
            with suppress(NoMatches, WrongType):
                tb = self.query_one(f"#btn-keytoggle-{hk}", Button)
                tb.label = apikey_toggle_action_label(
                    hk,
                    self.session_directory,
                    expanded=(hk in self.expanded_key_harnesses),
                    auth_status=auth,
                )
                tb.set_class(auth is not None and auth.mode == "api_key", "-key-active")
                self.query_one(f"#btn-use-oauth-{hk}", Button).label = oauth_mode_action_label(
                    hk, self.session_directory, is_zh=self.is_zh, auth_status=auth
                )
                self.query_one(
                    f"#in-apikeys-{hk}", Input
                ).placeholder = format_session_api_keys_placeholder(
                    hk, self.session_directory, is_zh=self.is_zh, auth_status=auth
                )

    def _toggle_key_row(self, hk: str) -> None:
        self.expanded_key_harnesses.symmetric_difference_update({hk})
        exp = hk in self.expanded_key_harnesses
        with suppress(NoMatches, WrongType):
            row = self.query_one(f"#auth-row-{hk}", Container)
            row.display = exp
            row.set_class(0 < self.size.width < 94, "-stacked")
            self.query_one(f"#btn-keytoggle-{hk}", Button).label = apikey_toggle_action_label(
                hk, self.session_directory, expanded=exp, auth_status=self._session_auth.get(hk)
            )
            if exp:
                self.query_one(f"#in-apikeys-{hk}", Input).focus()

    async def _reprobe_active_keys(self) -> None:
        active = [hk for hk, auth in self._session_auth.items() if auth.mode == "api_key"]
        if not active:
            return
        w = self.query_one("#budget-warning", Static)
        w.update("正在核验会话 API Key 可用性…" if self.is_zh else "Verifying session API keys…")
        reps = await asyncio.gather(
            *(
                probe_session_api_key_pool(
                    hk,
                    self.session_directory,
                    default_model=infer_active_harness_model(
                        self.latest_revision, hk, default_harness=self.default_harness
                    ),
                    use_cache=False,
                )
                for hk in active
            )
        )
        w.update(
            "；".join(
                r.format_quarantine_notice(is_zh=self.is_zh) for r in reps if r.quarantined_verdicts
            )
        )

    async def _apply_oauth_mode(self, hk: str) -> None:
        try:
            await asyncio.to_thread(switch_session_to_local_oauth, hk, self.session_directory)
        except OSError as exc:
            self.query_one("#budget-error", Static).update(str(exc))
            return
        self.query_one("#budget-warning", Static).update("")
        with suppress(NoMatches, WrongType):
            self.query_one(f"#in-apikeys-{hk}", Input).value = ""
        badge = display_harness_badge(hk)
        msg = (
            f"已切换 {badge} 为本机 OAuth / 账号模式"
            if self.is_zh
            else f"Switched {badge} to local OAuth / account mode"
        )
        await self._finish_account_mutation(notice=msg, refresh_hk=hk, clear_q=True, force_q=True)

    async def _apply_api_keys(self, hk: str) -> bool:
        err_w, warn_w = (
            self.query_one("#budget-error", Static),
            self.query_one("#budget-warning", Static),
        )
        inp, btn = (
            self.query_one(f"#in-apikeys-{hk}", Input),
            self.query_one(f"#btn-apply-keys-{hk}", Button),
        )
        raw = inp.value.strip()
        if not raw:
            err_w.update(
                "请先填入至少 1 把 API Key。" if self.is_zh else "Enter at least one API key first."
            )
            return False
        err_w.update("")
        warn_w.update(
            "正在并发执行 1-Token 生成验活…" if self.is_zh else "Verifying 1-token generation…"
        )
        btn.disabled = True
        try:
            rep = await probe_and_configure_session_api_keys(
                hk,
                self.session_directory,
                raw,
                default_model=infer_active_harness_model(
                    self.latest_revision, hk, default_harness=self.default_harness
                ),
                is_zh=self.is_zh,
            )
        except ApiKeyProbeError as exc:
            warn_w.update("")
            err_w.update(exc.report.format_failure_summary(is_zh=self.is_zh))
            return False
        except (ValueError, OSError) as exc:
            warn_w.update("")
            err_w.update(str(exc))
            return False
        finally:
            btn.disabled = False
        inp.value, self.account_pool_mutated = "", True
        q_note = rep.format_quarantine_notice(is_zh=self.is_zh)
        warn_w.update(q_note)
        self.clear_account_quota(hk)
        await self.refresh_account_statuses()
        badge, cnt = display_harness_badge(hk), len(rep.healthy_entries)
        msg = q_note or (
            f"已验活并启用 {cnt} 把 {badge} API Key"
            if self.is_zh
            else f"Verified & applied {cnt} {badge} API key(s)"
        )
        self.app.notify(msg, timeout=4.5, markup=False)
        return True

    def _adjust_role(self, idx: int, delta: int) -> None:
        if self.latest_revision is None or not (0 <= idx < len(self.role_keys)):
            return
        inp = self.query_one(f"#in-role-{idx}", Input)
        prior = self.latest_revision.task_submission.agent_team.roles[self.role_keys[idx]]
        with suppress(ValueError):
            allocs = parse_role_allocations_spec(
                inp.value, default_harness=self.default_harness, prior_allocations=prior
            )
            if (upd := adjust_allocations_concurrency(allocs, delta)) is not None:
                inp.value = format_allocation_spec(upd, default_harness=self.default_harness)
                self.query_one(f"#role-count-{idx}", Static).update(count_active_role_slots(upd))

    def _map_roles(
        self,
        fn: Callable[[str, list[AgentAllocation]], tuple[str, str]],
        *,
        skip_invalid: bool = False,
    ) -> None:
        if self.latest_revision is None:
            return
        roles = self.latest_revision.task_submission.agent_team.roles
        for idx, rname in enumerate(self.role_keys):
            inp, prior = self.query_one(f"#in-role-{idx}", Input), roles[rname]
            try:
                allocs = parse_role_allocations_spec(
                    inp.value, default_harness=self.default_harness, prior_allocations=prior
                )
            except ValueError:
                if skip_invalid:
                    continue
                allocs = prior
            spec, cnt = fn(rname, allocs)
            inp.value = spec
            self.query_one(f"#role-count-{idx}", Static).update(cnt)

    def _apply_limit_action(self, bid: str) -> bool:
        sels = {
            "pause-cost": "#in-pause-after-cost",
            "time": "#in-time-budget",
            "cost": "#in-cost-budget",
            "token": "#in-token-budget",
        }
        sel = next((v for k, v in sels.items() if k in bid), "")
        if not sel:
            return False
        w = self.query_one(sel, Input)
        res = bump_budget_limit_value(
            bid,
            w.value,
            elapsed_seconds=self._elapsed_seconds,
            spent_usd=self.usage_summary.total.cost_usd,
            used_tokens=self.usage_summary.total.total_tokens,
        )
        if res is None:
            return False
        w.value = res[1]
        return True

    async def commit_changes(self, *, resume_after: bool) -> None:
        err_w = self.query_one("#budget-error", Static)
        if self.latest_revision is None:
            self._dismiss_without_revision()
            return
        try:
            if self.owns_local_harness_storage:
                for hk in ALL_HARNESS_KEYS:
                    with suppress(NoMatches, WrongType):
                        if self.query_one(
                            f"#in-apikeys-{hk}", Input
                        ).value.strip() and not await self._apply_api_keys(hk):
                            return
            new_time = parse_duration_input(self.query_one("#in-time-budget", Input).value)
            new_cost = parse_usd_input(self.query_one("#in-cost-budget", Input).value)
            new_pause = parse_usd_input(self.query_one("#in-pause-after-cost", Input).value)
            new_tok = parse_token_input(self.query_one("#in-token-budget", Input).value)
            intent = self.query_one("#in-operator-intent", Input).value.strip()
            new_hb: dict[str, HarnessBudget] = {}
            for hk in ALL_HARNESS_KEYS:
                hc = parse_usd_input(self.query_one(f"#in-hcost-{hk}", Input).value)
                ht = parse_token_input(self.query_one(f"#in-htok-{hk}", Input).value)
                if hc is not None or ht is not None:
                    new_hb[display_harness_badge(hk)] = HarnessBudget(
                        token_budget=ht, cost_budget=hc
                    )
            sub = self.latest_revision.task_submission
            new_roles: dict[str, list[AgentAllocation]] = {}
            for idx, (primary, grouped) in enumerate(self.role_groups):
                parsed = parse_role_allocations_spec(
                    self.query_one(f"#in-role-{idx}", Input).value,
                    default_harness=self.default_harness,
                    prior_allocations=sub.agent_team.roles[primary],
                )
                for rk in grouped:
                    new_roles[rk] = [a.model_copy() for a in parsed]
            upd_sub = sub.model_copy(
                update={
                    "constraints": sub.constraints.model_copy(
                        update={
                            "time_budget": new_time,
                            "cost_budget": new_cost,
                            "token_budget": new_tok,
                            "harness_budgets": new_hb,
                            "auto_resume_on_quota_reset": self.auto_resume_on_quota,
                        }
                    ),
                    "agent_team": sub.agent_team.model_copy(update={"roles": new_roles}),
                }
            )
            rec_upd: dict[str, object] = {
                "auto_resume_on_quota_reset": self.auto_resume_on_quota,
                "auto_resume_configured": True,
                **resolve_migrated_entry_harness_updates(
                    new_roles,
                    default_harness=self.default_harness,
                    is_running=(self.workflow_state == WorkflowState.RUNNING),
                ),
            }
            rev = await asyncio.to_thread(
                persist_budget_modal_revision,
                session_directory=self.session_directory,
                output_dir=self.output_dir,
                updated_submission=upd_sub,
                record_updates=rec_upd,
                is_remote_ssh=(not self.owns_local_harness_storage),
                auto_resume_on_quota=self.auto_resume_on_quota,
                workflow_state=self.workflow_state,
                resume_after=resume_after,
                pause_diag=self.pause_diag,
                pause_at_cost_usd=new_pause,
                intent_note=intent,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            err_w.update(str(exc))
            return
        msg = (
            f"已保存 {self._session_label} 第 {rev.revision_number} 版配置"
            if self.is_zh
            else f"Saved {self._session_label} revision {rev.revision_number}"
        )
        self.dismiss(
            BudgetModalOutcome(
                saved=True,
                resume_requested=resume_after,
                accounts_mutated=self.account_pool_mutated,
                message=msg,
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
    pause_at_cost_usd: float | None = None,
    intent_note: str = "",
) -> TaskRevision:
    """Sync usage, publish `updated_submission`, persist `--pause-after-cost` and incremental intent."""
    fresh_task = Task(session_directory, auto_start_clock=False)
    sync_task_store_usage(fresh_task, collect_session_usage(session_directory))
    revision = fresh_task.publish_task(updated_submission, allow_clear_stop=True)
    WorkflowRunner.update_session_record_fields(
        session_directory, record_updates, output_dir=output_dir
    )
    write_operator_pause_state(
        session_directory,
        pause_at_cost_usd=pause_at_cost_usd,
        preserve_triggered=(pause_at_cost_usd is not None),
    )
    if intent_note:
        record_operator_intent(
            session_directory, source="Operator intent update (TUI)", note=intent_note
        )
    if not is_remote_ssh:
        if auto_resume_on_quota:
            if workflow_state == WorkflowState.RUNNING:
                spawn_detached_host_guardian(session_directory.name, session_directory)
            elif not resume_after and pause_diag and pause_diag.kind == "quota":
                spawn_detached_quota_resume_watcher(session_directory.name, session_directory)
        else:
            stop_detached_recovery_helpers(session_directory)
    return revision
