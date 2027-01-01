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
    format_token_count,
    format_usd,
)
from forersi.config import AgentConfig, UiLanguage, WorkflowConfig
from forersi.sessions.controls import persist_session_budget_revision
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
    bilingual_text,
    display_harness_badge,
)
from forersi.ui.tui.work_progress.session.team_snapshot import QuotaNoticeSnapshot
from forersi.utils.paths import read_json_object
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.exploration_pool import format_seconds
from forersi.workflow_runtimes.exploration_pool.task import (
    HarnessBudget,
    Task,
    TaskRevision,
)
from forersi.workflow_runtimes.exploration_pool.task_state import HarnessBudgetSpec
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    effective_quota_auto_resume_enabled,
    read_saved_paused_at_epoch,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    OperatorPauseState,
    read_operator_pause_state,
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


class _ApiKeyToggleButton(Button):
    def __init__(
        self,
        harness: str,
        label: Text,
        *,
        api_key_active: bool,
    ) -> None:
        super().__init__(
            label,
            id=f"btn-keytoggle-{harness}",
            classes=("apikey-toggle-btn -key-active" if api_key_active else "apikey-toggle-btn"),
        )
        self.harness = harness


class _UseOAuthModeButton(Button):
    def __init__(self, harness: str, label: Text) -> None:
        super().__init__(label, id=f"btn-use-oauth-{harness}", classes="quick-btn")
        self.harness = harness


class _ApplyApiKeysButton(Button):
    def __init__(self, harness: str, *, is_zh: bool) -> None:
        super().__init__(
            bracket_button_label(bilingual_text(is_zh, "验活并启用", "Verify & Apply")),
            id=f"btn-apply-keys-{harness}",
            classes="quick-btn",
        )
        self.harness = harness


class _HarnessLoginButton(Button):
    def __init__(self, harness: str, label: Text) -> None:
        super().__init__(label, id=f"btn-login-{harness}", classes="login-btn")
        self.harness = harness


class _HarnessLogoutButton(Button):
    def __init__(self, harness: str, label: Text, *, visible: bool) -> None:
        super().__init__(label, id=f"btn-logout-{harness}", classes="logout-slot")
        self.harness = harness
        self.display = visible


class _RoleStepButton(Button):
    def __init__(self, role_index: int, delta: int) -> None:
        super().__init__(Text("[−]" if delta < 0 else "[+]"), classes="step-btn")
        self.role_index = role_index
        self.delta = delta


class _StandbyHarnessButton(Button):
    def __init__(self, harness_alias: str, label: str) -> None:
        super().__init__(bracket_button_label(label), classes="preset-btn")
        self.harness_alias = harness_alias


class _PresetSwitchButton(Button):
    def __init__(
        self,
        *,
        button_id: str,
        label: str,
        harness_alias: str,
        lead_effort: str | None = None,
        pool_effort: str | None = None,
    ) -> None:
        super().__init__(bracket_button_label(label), id=button_id, classes="preset-btn")
        self.harness_alias = harness_alias
        self.lead_effort = lead_effort
        self.pool_effort = pool_effort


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
    pause_state: OperatorPauseState | None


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
    psnap = load_account_pool_snapshot(rsess, remote_ssh=is_rem, remote_ssh_target=rem_t)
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

    CSS_PATH = "../styles/budget_modal.tcss"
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
        snapshot: BudgetModalSnapshot,
        quota_notices: tuple[QuotaNoticeSnapshot, ...] = (),
        root_session_directory: Path | None = None,
        child_session_directories: Sequence[Path] = (),
        fallback_auto_resume: bool = False,
    ) -> None:
        super().__init__()
        _ = session_directory, root_session_directory, child_session_directories
        snap = snapshot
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
        self._initial_auto_resume = self.auto_resume_on_quota
        self._initial_role_specs: dict[int, str] = {}
        self._initial_hb_specs: dict[str, tuple[str, str]] = {}
        self._initial_time_spec = ""
        self._initial_cost_spec = ""
        self._initial_token_spec = ""
        if self.latest_revision is not None:
            init_sub = self.latest_revision.task_submission
            for idx, (primary, _) in enumerate(self.role_groups):
                self._initial_role_specs[idx] = format_allocation_spec(
                    init_sub.agent_team.roles[primary],
                    default_harness=self.default_harness,
                )
            init_hb = init_sub.constraints.normalized_harness_budgets()
            for hk in ALL_HARNESS_KEYS:
                hb = init_hb.get(hk)
                self._initial_hb_specs[hk] = (
                    f"{hb.cost_budget:g}" if hb and hb.cost_budget is not None else "",
                    format_token_input(hb.token_budget if hb else None),
                )
            self._initial_time_spec = format_duration_input(init_sub.constraints.time_budget)
            self._initial_cost_spec = (
                f"{init_sub.constraints.cost_budget:g}"
                if init_sub.constraints.cost_budget is not None
                else ""
            )
            self._initial_token_spec = format_token_input(init_sub.constraints.token_budget)

    @property
    def is_zh(self) -> bool:
        return self.language == "zh"

    @property
    def _is_actively_running(self) -> bool:
        return self.workflow_state == WorkflowState.RUNNING and not (
            self.pause_diag is not None and self.pause_diag.kind in ("budget", "deadline")
        )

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
        sub = self.latest_revision.task_submission if self.latest_revision else None
        norm_hb = sub.constraints.normalized_harness_budgets() if sub else {}
        with Vertical(id="budget-dialog"):
            yield from self._compose_header()
            with VerticalScroll(id="budget-scroll"):
                yield from self._compose_accounts_section(has_submission=(sub is not None))
                if sub is None:
                    yield Static(
                        bilingual_text(
                            self.is_zh,
                            "完成上方账号登录后返回即可启动任务。",
                            "Sign in above and return to start the session.",
                        ),
                        classes="section-hint",
                    )
                else:
                    yield from self._compose_per_backend_caps(norm_hb)
                    yield from self._compose_roles_section(sub)
                    yield from self._compose_limits_section(sub)
            yield Static("", id="budget-warning")
            yield Static("", id="budget-error")
            yield from self._compose_footer()

    def _compose_header(self) -> ComposeResult:
        zh = self.is_zh
        title = bilingual_text(
            zh,
            f"账号、模型与预算 ({self._session_label})",
            f"Accounts, Models & Budgets ({self._session_label})",
        )
        with Horizontal(id="budget-title-row"):
            yield Static(title, id="budget-title")
            if self._alternate_target or self.owns_local_harness_storage or self.is_remote_ssh:
                with Horizontal(id="budget-title-actions"):
                    if self._alternate_target:
                        to_root = self._alternate_target == self.root_session_directory
                        switch_label = bilingual_text(
                            zh,
                            f"⇄ {'父' if to_root else '子'}会话 {self._alternate_label}",
                            f"⇄ {'Parent' if to_root else 'Child'} {self._alternate_label}",
                        )
                        yield Button(
                            bracket_button_label(switch_label),
                            id="btn-switch-target-session",
                            classes="quick-btn",
                        )
                    if self.owns_local_harness_storage or self.is_remote_ssh:
                        yield Button(
                            bracket_button_label(bilingual_text(zh, "↻ 刷新状态", "↻ Refresh")),
                            id="btn-refresh-auth",
                            classes="quick-btn",
                        )
        if self.pause_diag and self.pause_diag.kind in (
            "fault",
            "deadline",
            "budget",
            "spend_pause",
        ):
            accent = COLOR_ROSE if self.pause_diag.kind == "fault" else COLOR_AMBER
            banner = Text(
                f"! {self.pause_diag.short_masthead or self.pause_diag.title}",
                style=f"bold {accent}",
            )
            if self.pause_diag.kind in ("fault", "spend_pause") and self.pause_diag.detail:
                banner.append(f"{'：' if zh else ': '}{self.pause_diag.detail}")
            yield Static(banner, id="budget-banner")

    def _compose_accounts_section(self, *, has_submission: bool) -> ComposeResult:
        zh = self.is_zh
        with Container(
            classes=("section-header-row -with-action" if has_submission else "section-header-row")
        ):
            yield Static(
                bilingual_text(zh, "1. 后端账号与多账号切换", "1. Backend accounts & profiles"),
                classes="section-title",
            )
            if has_submission:
                yield Button(
                    self.caps_toggle_label(),
                    id="btn-toggle-backend-caps",
                    classes="quick-btn",
                )
        if not self.owns_local_harness_storage:
            note = (
                bilingual_text(
                    zh,
                    f"当前连接计算节点 ({self.remote_ssh_target})：下方可管理并发账号池与席位分流。",
                    f"Connected to compute node ({self.remote_ssh_target}): manage pools and per-seat routing below.",
                )
                if self.is_remote_ssh
                else bilingual_text(
                    zh,
                    "当前为离线回放副本，仅展示会话快照。",
                    "Offline session copy; showing recorded snapshots.",
                )
            )
            yield Static(Text(note, style="dim"), id="remote-ssh-account-note")

        show_pool = self.owns_local_harness_storage or self.is_remote_ssh
        for hk in ALL_HARNESS_KEYS:
            yield from self._compose_harness_account_row(hk, show_pool=show_pool)

    def _compose_harness_account_row(self, hk: str, *, show_pool: bool) -> ComposeResult:
        zh = self.is_zh
        status = self.account_statuses[hk]
        auth = self._session_auth.get(hk)
        can_logout = hk in ISOLATED_PROFILE_HARNESSES
        with Container(classes="account-row"):
            with Container(classes="account-identity-row"):
                yield Static(status.provider_title, classes="account-provider")
                yield Static(self._acct_text(hk), id=f"acct-head-{hk}", classes="account-status")
            if self.owns_local_harness_storage:
                spacer = Static("", id=f"spacer-logout-{hk}", classes="logout-spacer")
                spacer.display = (not can_logout) or (not status.signed_in)
                with Horizontal(classes="account-actions-row"):
                    yield _ApiKeyToggleButton(
                        hk,
                        apikey_toggle_action_label(
                            hk,
                            self.session_directory,
                            expanded=(hk in self.expanded_key_harnesses),
                            auth_status=auth,
                        ),
                        api_key_active=(auth is not None and auth.mode == "api_key"),
                    )
                    yield _HarnessLoginButton(
                        hk,
                        primary_login_action_label(hk, signed_in=status.signed_in, is_zh=zh),
                    )
                    if can_logout:
                        yield _HarnessLogoutButton(
                            hk,
                            logout_action_label(is_zh=zh),
                            visible=status.signed_in,
                        )
                    yield spacer
        if show_pool:
            quota_label = Static(id=f"quota-{hk}", classes="account-quota")
            quota_label.display = False
            yield quota_label
        if self.owns_local_harness_storage:
            auth_row = Container(id=f"auth-row-{hk}", classes="harness-auth-row")
            auth_row.display = hk in self.expanded_key_harnesses
            with auth_row:
                with Horizontal(classes="harness-auth-head"):
                    yield Static(
                        Text(bilingual_text(zh, "  会话凭据", "  Auth mode"), style="dim"),
                        classes="account-provider",
                    )
                    yield _UseOAuthModeButton(
                        hk,
                        oauth_mode_action_label(
                            hk, self.session_directory, is_zh=zh, auth_status=auth
                        ),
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
                    yield _ApplyApiKeysButton(hk, is_zh=zh)
            if hk == "antigravity":
                yield DesktopAgySyncRow(
                    is_zh=zh,
                    session_directory=self.session_directory,
                    desktop_status=self._desktop_agy_status,
                    api_key_mode=(auth is not None and auth.mode == "api_key"),
                    in_session_pool=self._desktop_in_pool,
                )
        if show_pool and can_logout:
            desktop_match = (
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
                desktop_matched_profile_id=desktop_match,
                session_directory=self.session_directory,
                remote_ssh=self.is_remote_ssh,
                initial_view=self._pool_snapshot.harnesses.get(hk),
                pi_providers_by_profile=(self._pi_providers if hk == "pi" else None),
            )

    def _compose_per_backend_caps(self, norm_hb: Mapping[str, HarnessBudgetSpec]) -> ComposeResult:
        zh = self.is_zh
        caps_box = Vertical(id="per-backend-caps-box")
        caps_box.display = self.caps_expanded
        with caps_box:
            for hk in ALL_HARNESS_KEYS:
                hb = norm_hb.get(hk)
                with Container(classes="cap-row"):
                    yield Static(
                        f"  {self.account_statuses[hk].provider_title}",
                        classes="cap-label",
                    )
                    with Horizontal(classes="field-control-row"):
                        for val, placeholder, input_id in (
                            (
                                f"{hb.cost_budget:g}" if hb and hb.cost_budget is not None else "",
                                bilingual_text(zh, "USD 不限", "USD unlimited"),
                                f"in-hcost-{hk}",
                            ),
                            (
                                format_token_input(hb.token_budget if hb else None),
                                bilingual_text(zh, "Token 不限", "Tokens unlimited"),
                                f"in-htok-{hk}",
                            ),
                        ):
                            inp = Input(
                                value=val,
                                placeholder=placeholder,
                                id=input_id,
                                classes="harness-input",
                            )
                            inp.display = self.caps_expanded
                            yield inp

    def _compose_roles_section(self, sub: Any) -> ComposeResult:
        zh = self.is_zh
        with Horizontal(classes="section-header-row"):
            yield Static(
                bilingual_text(zh, "2. 角色并发与模型", "2. Role concurrency & models"),
                classes="section-title",
            )
        with Container(id="preset-bar"):
            with Horizontal(id="preset-primary-row", classes="preset-cluster"):
                yield _PresetSwitchButton(
                    button_id="preset-switch-agy",
                    label=bilingual_text(zh, "用 agy", "Use agy"),
                    harness_alias="antigravity",
                    lead_effort="high",
                    pool_effort="high",
                )
                yield _PresetSwitchButton(
                    button_id="preset-switch-codex",
                    label=bilingual_text(zh, "用 Codex", "Use Codex"),
                    harness_alias="codex",
                )
                yield _PresetSwitchButton(
                    button_id="preset-switch-claude",
                    label=bilingual_text(zh, "用 Claude", "Use Claude"),
                    harness_alias="claude",
                )
            with Horizontal(id="preset-aux-row", classes="preset-cluster"):
                yield _StandbyHarnessButton("codex", "+Codex")
                yield _StandbyHarnessButton("claude", "+Claude")
                yield Button(
                    bracket_button_label(bilingual_text(zh, "清 x0", "Drop x0")),
                    id="quick-prune-zero",
                    classes="preset-btn",
                )

        for idx, (primary, grouped) in enumerate(self.role_groups):
            allocs = sub.agent_team.roles[primary]
            disp = localize_role_noun(primary, "zh") if zh else primary
            if len(grouped) > 1:
                disp = f"{disp} (×{len(grouped)})"
            with Container(classes="field-row"):
                yield Label(disp, classes="field-label")
                with Horizontal(classes="field-control-row"):
                    yield Input(
                        value=format_allocation_spec(allocs, default_harness=self.default_harness),
                        id=f"in-role-{idx}",
                        classes="role-input",
                    )
                    yield _RoleStepButton(idx, -1)
                    yield Static(
                        count_active_role_slots(allocs),
                        id=f"role-count-{idx}",
                        classes="role-count",
                    )
                    yield _RoleStepButton(idx, 1)

    def _compose_limits_section(self, sub: Any) -> ComposeResult:
        zh = self.is_zh
        constraints, total_usage = sub.constraints, self.usage_summary.total
        section_title = bilingual_text(
            zh,
            f"3. 时长、预算与增量意图（已运行 {format_seconds(round(self._elapsed_seconds))}，{format_usd(total_usage.cost_usd)}，{format_token_count(total_usage.total_tokens)} Token）",
            f"3. Limits & incremental intent ({format_seconds(round(self._elapsed_seconds))}, {format_usd(total_usage.cost_usd)}, {format_token_count(total_usage.total_tokens)} tok)",
        )
        with Horizontal(classes="section-header-row"):
            yield Static(section_title, classes="section-title")
        pause_at = (
            self._pause_state.active_target_cost_usd if self._pause_state is not None else None
        )
        pause_val = f"{pause_at:g}" if pause_at is not None else ""
        limit_specs = (
            (
                bilingual_text(zh, "运行时间上限", "Time limit"),
                "in-time-budget",
                format_duration_input(constraints.time_budget),
                (("bump-time-2h", "+2h"), ("bump-time-6h", "+6h")),
                "clear-time",
            ),
            (
                bilingual_text(zh, "总费用上限 (USD)", "Total USD cap"),
                "in-cost-budget",
                f"{constraints.cost_budget:g}" if constraints.cost_budget is not None else "",
                (("bump-cost-200", "+$200"), ("bump-cost-500", "+$500")),
                "clear-cost",
            ),
            (
                bilingual_text(zh, "阶段暂停 (--pause-after-cost)", "Pause after cost ($)"),
                "in-pause-after-cost",
                pause_val,
                (("bump-pause-cost-50", "+$50"), ("bump-pause-cost-100", "+$100")),
                "clear-pause-cost",
            ),
            (
                bilingual_text(zh, "总 Token 上限", "Total token cap"),
                "in-token-budget",
                format_token_input(constraints.token_budget),
                (("bump-token-500m", "+500M"), ("bump-token-2b", "+2B")),
                "clear-token",
            ),
        )
        for label_text, input_id, initial_val, bumps, clear_id in limit_specs:
            clear_label = (
                bilingual_text(zh, "关闭", "Off")
                if clear_id == "clear-pause-cost"
                else bilingual_text(zh, "不限", "None")
            )
            with Container(classes="field-row"):
                yield Label(label_text, classes="field-label")
                with Horizontal(classes="field-control-row"):
                    yield Input(
                        value=initial_val,
                        placeholder=bilingual_text(zh, "不限", "Unlimited"),
                        id=input_id,
                        classes="compact-input",
                    )
                    for bump_id, bump_label in bumps:
                        yield Button(
                            bracket_button_label(bump_label), id=bump_id, classes="quick-btn"
                        )
                    yield Button(
                        bracket_button_label(clear_label), id=clear_id, classes="quick-btn"
                    )
        with Container(classes="field-row"):
            yield Label(
                bilingual_text(zh, "增量意图追加", "Incremental intent"), classes="field-label"
            )
            with Horizontal(classes="field-control-row"):
                yield Input(
                    value="",
                    placeholder=bilingual_text(
                        zh,
                        "仅追加到 operator_intent.md，不改角色系统提示以保热缓存",
                        "Appends to operator_intent.md without busting prompt cache",
                    ),
                    id="in-operator-intent",
                    classes="role-input",
                )
        with Horizontal(classes="field-row -inline-narrow"):
            yield Label(
                bilingual_text(zh, "额度重置自动续跑", "Quota auto-resume"), classes="field-label"
            )
            yield Button(
                self.auto_resume_toggle_label(),
                id="toggle-quota-autoresume",
                classes="quick-btn",
            )

    def _compose_footer(self) -> ComposeResult:
        zh = self.is_zh
        with Container(id="budget-footer"):
            if self.latest_revision is None:
                yield Button(
                    bracket_button_label(bilingual_text(zh, "关闭 (Esc)", "Close (Esc)")),
                    id="btn-cancel",
                )
                return
            with Horizontal(id="budget-footer-secondary"):
                yield Button(
                    bracket_button_label(bilingual_text(zh, "取消 (Esc)", "Cancel (Esc)")),
                    id="btn-cancel",
                )
                if not self._is_actively_running:
                    yield Button(
                        bracket_button_label(bilingual_text(zh, "仅保存", "Save Only")),
                        id="btn-save-only",
                    )
            if self._is_actively_running:
                yield Button(
                    bracket_button_label(bilingual_text(zh, "保存并热生效", "Save & Apply Live")),
                    id="btn-save-live",
                )
            else:
                yield Button(
                    bracket_button_label(bilingual_text(zh, "▶ 保存并恢复运行", "▶ Save & Resume")),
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
        elif isinstance(btn, _ApiKeyToggleButton) and self.owns_local_harness_storage:
            self._toggle_key_row(btn.harness)
        elif isinstance(btn, _UseOAuthModeButton) and self.owns_local_harness_storage:
            await self._apply_oauth_mode(btn.harness)
        elif isinstance(btn, _ApplyApiKeysButton) and self.owns_local_harness_storage:
            await self._apply_api_keys(btn.harness)
        elif isinstance(btn, _HarnessLoginButton) and self.owns_local_harness_storage:
            hk = btn.harness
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
        elif isinstance(btn, _HarnessLogoutButton) and self.owns_local_harness_storage:
            await asyncio.to_thread(sign_out_active_profile, btn.harness)
            await self._finish_account_mutation(refresh_hk=btn.harness, clear_q=True)
        elif isinstance(btn, _RoleStepButton):
            self._adjust_role(btn.role_index, btn.delta)
        elif self._apply_limit_action(bid):
            return
        elif bid == "toggle-quota-autoresume":
            self.auto_resume_on_quota = not self.auto_resume_on_quota
            self.query_one(
                "#toggle-quota-autoresume", Button
            ).label = self.auto_resume_toggle_label()
        elif isinstance(btn, _StandbyHarnessButton):
            for i in range(len(self.role_keys)):
                inp = self.query_one(f"#in-role-{i}", Input)
                inp.value = append_standby_harness_spec(inp.value, btn.harness_alias)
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
        elif isinstance(btn, _PresetSwitchButton):
            self._map_roles(
                lambda r, a, b=btn: build_backend_preset_role_spec(
                    r,
                    a,
                    harness_alias=b.harness_alias,
                    lead_effort=b.lead_effort,
                    pool_effort=b.pool_effort,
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
            raw_time = self.query_one("#in-time-budget", Input).value
            raw_cost = self.query_one("#in-cost-budget", Input).value
            raw_pause = self.query_one("#in-pause-after-cost", Input).value
            raw_tok = self.query_one("#in-token-budget", Input).value
            new_time = parse_duration_input(raw_time)
            new_cost = parse_usd_input(raw_cost)
            new_pause = parse_usd_input(raw_pause)
            new_tok = parse_token_input(raw_tok)
            intent = self.query_one("#in-operator-intent", Input).value.strip()
            raw_hb_inputs: dict[str, tuple[str, str]] = {}
            parsed_hb_by_key: dict[str, HarnessBudget | None] = {}
            for hk in ALL_HARNESS_KEYS:
                raw_hc = self.query_one(f"#in-hcost-{hk}", Input).value
                raw_ht = self.query_one(f"#in-htok-{hk}", Input).value
                raw_hb_inputs[hk] = (raw_hc, raw_ht)
                hc = parse_usd_input(raw_hc)
                ht = parse_token_input(raw_ht)
                parsed_hb_by_key[hk] = (
                    HarnessBudget(token_budget=ht, cost_budget=hc)
                    if (hc is not None or ht is not None)
                    else None
                )
            raw_role_inputs = [
                self.query_one(f"#in-role-{idx}", Input).value
                for idx in range(len(self.role_groups))
            ]
            fresh_revision = await asyncio.to_thread(
                lambda: Task(self.session_directory, auto_start_clock=False).current_task
            )
            base_revision = fresh_revision if fresh_revision is not None else self.latest_revision
            is_newer_base = base_revision.revision_number != self.latest_revision.revision_number
            sub = base_revision.task_submission
            new_roles: dict[str, list[AgentAllocation]] = {
                rk: [a.model_copy() for a in allocs] for rk, allocs in sub.agent_team.roles.items()
            }
            for idx, (primary, grouped) in enumerate(self.role_groups):
                raw_spec = raw_role_inputs[idx]
                if raw_spec == self._initial_role_specs.get(idx) and all(
                    rk in sub.agent_team.roles for rk in grouped
                ):
                    continue
                for rk in grouped:
                    prior = list(
                        sub.agent_team.roles.get(rk)
                        or sub.agent_team.roles.get(primary)
                        or self.latest_revision.task_submission.agent_team.roles[primary]
                    )
                    new_roles[rk] = parse_role_allocations_spec(
                        raw_spec,
                        default_harness=self.default_harness,
                        prior_allocations=prior,
                    )
            if is_newer_base:
                base_hb = sub.constraints.normalized_harness_budgets()
                new_hb: dict[str, HarnessBudget] = {}
                for hk in ALL_HARNESS_KEYS:
                    if raw_hb_inputs[hk] != self._initial_hb_specs.get(hk):
                        if (edited := parsed_hb_by_key[hk]) is not None:
                            new_hb[display_harness_badge(hk)] = edited
                    elif (existing_hb := base_hb.get(hk)) is not None:
                        new_hb[display_harness_badge(hk)] = HarnessBudget(
                            token_budget=existing_hb.token_budget,
                            cost_budget=existing_hb.cost_budget,
                        )
            else:
                new_hb = {
                    display_harness_badge(hk): spec
                    for hk, spec in parsed_hb_by_key.items()
                    if spec is not None
                }
            constraint_updates: dict[str, object] = {}
            if not is_newer_base or raw_time != self._initial_time_spec:
                constraint_updates["time_budget"] = new_time
            if not is_newer_base or raw_cost != self._initial_cost_spec:
                constraint_updates["cost_budget"] = new_cost
            if not is_newer_base or raw_tok != self._initial_token_spec:
                constraint_updates["token_budget"] = new_tok
            if not is_newer_base or raw_hb_inputs != self._initial_hb_specs:
                constraint_updates["harness_budgets"] = new_hb
            if not is_newer_base or self.auto_resume_on_quota != self._initial_auto_resume:
                constraint_updates["auto_resume_on_quota_reset"] = self.auto_resume_on_quota
            upd_sub = sub.model_copy(
                update={
                    "constraints": sub.constraints.model_copy(update=constraint_updates),
                    "agent_team": sub.agent_team.model_copy(update={"roles": new_roles}),
                }
            )
            self.latest_revision = base_revision
            effective_auto_resume = (
                bool(upd_sub.constraints.auto_resume_on_quota_reset)
                if upd_sub.constraints.auto_resume_on_quota_reset is not None
                else self.auto_resume_on_quota
            )
            rec_upd: dict[str, object] = {
                "auto_resume_on_quota_reset": effective_auto_resume,
                "auto_resume_configured": True,
                **resolve_migrated_entry_harness_updates(
                    new_roles,
                    default_harness=self.default_harness,
                    is_running=(self.workflow_state == WorkflowState.RUNNING),
                ),
            }
            rev = await asyncio.to_thread(
                persist_session_budget_revision,
                session_directory=self.session_directory,
                output_dir=self.output_dir,
                updated_submission=upd_sub,
                record_updates=rec_upd,
                is_remote_ssh=(not self.owns_local_harness_storage),
                auto_resume_on_quota=effective_auto_resume,
                workflow_state=self.workflow_state,
                resume_after=resume_after,
                pause_diag_kind=(self.pause_diag.kind if self.pause_diag else None),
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
