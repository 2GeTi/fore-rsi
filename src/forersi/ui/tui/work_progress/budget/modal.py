# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-LLM modal hub for backend accounts, directory-isolated profiles, role models, and budgets."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal

from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches, WrongType
from textual.reactive import reactive
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Static

from forersi.agent_runtimes.usage.store import localize_role_noun
from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    format_token_count,
    format_usd,
)
from forersi.config import UiLanguage
from forersi.ui.tui.work_progress.budget.accounts import bracket_button_label
from forersi.ui.tui.work_progress.budget.accounts_panel import HarnessAccountsPanel
from forersi.ui.tui.work_progress.budget.revision import (
    BudgetFormInput,
    format_pause_after_hint,
    format_pause_banner,
    load_budget_session_snapshot,
    parse_budget_form_submission,
    persist_budget_modal_revision,
    resolve_backend_preset,
)
from forersi.ui.tui.work_progress.budget.specs import (
    ALL_HARNESS_KEYS,
    BudgetLimitKind,
    adjust_allocations_concurrency,
    append_standby_harness_spec,
    apply_budget_limit_delta,
    build_agy_hybrid_role_spec,
    build_backend_preset_role_spec,
    count_active_role_slots,
    format_allocation_spec,
    format_duration_input,
    format_token_input,
    parse_role_allocations_spec,
    prune_zero_quota_allocations,
)
from forersi.ui.tui.work_progress.budget.styles import BUDGET_MODAL_CSS
from forersi.ui.tui.work_progress.i18n import PauseDiagnostic
from forersi.ui.tui.work_progress.session.team_snapshot import QuotaNoticeSnapshot
from forersi.workflow_runtimes.exploration_pool import format_seconds
from forersi.workflow_runtimes.exploration_pool.task import TaskSubmission
from forersi.workflow_runtimes.monitoring.budget_pacing import EffectiveSessionBudgetSnapshot
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.runtime.workflow_runner import WorkflowRunner
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
    "BudgetHarnessModal",
    "BudgetModalOutcome",
]

type _RolePresetKind = Literal[
    "switch_agy",
    "agy_hybrid",
    "switch_codex",
    "switch_claude",
    "standby_codex",
    "standby_claude",
    "prune_zero",
]

_LIMIT_INPUT_IDS: dict[BudgetLimitKind, str] = {
    "time": "#in-time-budget",
    "cost": "#in-cost-budget",
    "token": "#in-token-budget",
    "pause_cost": "#in-pause-after-cost",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class BudgetModalOutcome:
    """Result returned to `WorkProgressApp` when `BudgetHarnessModal` closes."""

    saved: bool
    resume_requested: bool
    accounts_mutated: bool = False
    message: str = ""
    target_session_dir: Path | None = None
    switch_session_dir: Path | None = None


class _RoleSpecInput(Input):
    """Typed role allocation input bound directly to its role index and name."""

    def __init__(self, *, value: str, role_index: int, role_name: str) -> None:
        super().__init__(value=value, id=f"in-role-{role_index}", classes="role-input")
        self.role_index = role_index
        self.role_name = role_name


class _RoleStepButton(Button):
    """Typed concurrency stepper (`-1` or `+1`) bound directly to a role row."""

    def __init__(self, *, role_index: int, delta: Literal[-1, 1]) -> None:
        super().__init__(Text("[−]" if delta < 0 else "[+]"), classes="step-btn")
        self.role_index = role_index
        self.delta = delta


class _RolePresetButton(Button):
    """Typed role preset or standby-slot quick button."""

    def __init__(self, label: Text, *, preset_kind: _RolePresetKind) -> None:
        super().__init__(label, classes="preset-btn")
        self.preset_kind = preset_kind


class _LimitAdjustButton(Button):
    """Typed session limit bump (`delta > 0`) or unlimited/clear (`delta=None`) button."""

    def __init__(
        self,
        label: Text,
        *,
        limit_kind: BudgetLimitKind,
        delta: float | None,
    ) -> None:
        super().__init__(label, classes="quick-btn")
        self.limit_kind = limit_kind
        self.delta = delta


class BudgetHarnessModal(ModalScreen[BudgetModalOutcome | None]):
    """Zero-LLM modal hub for backend accounts, saved profiles, role models, and budgets."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("b,a", "cancel", "Cancel", show=False),
    ]

    CSS = BUDGET_MODAL_CSS

    caps_expanded: reactive[bool] = reactive(False, init=False)
    auto_resume_on_quota: reactive[bool] = reactive(False, init=False)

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
        """Load the immutable session snapshot and initialize reactive modal state."""
        super().__init__()
        self._snapshot = load_budget_session_snapshot(
            session_directory=session_directory,
            output_dir=output_dir,
            language=language,
            usage_summary=usage_summary,
            root_session_directory=root_session_directory,
            child_session_directories=child_session_directories,
            fallback_auto_resume=fallback_auto_resume,
            effective_budget=effective_budget,
        )
        self.workflow_state = workflow_state
        self.pause_diag = pause_diag
        self._committing = False
        self._accounts_panel = HarnessAccountsPanel(
            self._snapshot,
            quota_notices=quota_notices,
            pause_diag=pause_diag,
        )
        self.set_reactive(BudgetHarnessModal.caps_expanded, self._snapshot.initial_caps_expanded)
        self.set_reactive(
            BudgetHarnessModal.auto_resume_on_quota,
            self._snapshot.initial_auto_resume_on_quota,
        )

    @property
    def is_zh(self) -> bool:
        """Return `True` when rendering Simplified Chinese copy."""
        return self._snapshot.is_zh

    def on_mount(self) -> None:
        """Apply responsive layout classes on initial mount."""
        self.sync_preset_bar_layout()

    def on_resize(self, event: events.Resize) -> None:
        """Reflow modal rows, preset clusters, and account widgets across viewport breakpoints."""
        self.sync_preset_bar_layout(event.size.width)

    def watch_caps_expanded(self, expanded: bool) -> None:
        """Show or hide per-backend cap inputs and resize the section toggle button in place."""
        with suppress(NoMatches, WrongType):
            self.query_one("#per-backend-caps-box", Vertical).display = expanded
            caps_btn = self.query_one("#btn-toggle-backend-caps", Button)
            caps_btn.label = self._caps_toggle_label(expanded)
            caps_btn.refresh(layout=True)

    def watch_auto_resume_on_quota(self, enabled: bool) -> None:
        """Keep the quota auto-resume toggle label synchronized with reactive state."""
        with suppress(NoMatches, WrongType):
            self.query_one(
                "#toggle-quota-autoresume", Button
            ).label = self._auto_resume_toggle_label(enabled)

    def action_cancel(self) -> None:
        """Dismiss the modal without publishing a revision while preserving live pool edits."""
        self._dismiss_without_revision()

    def sync_preset_bar_layout(self, viewport_width: int | None = None) -> None:
        """Keep preset, auth, and quota rows on 1 row when wide and stacked when narrow."""
        width = viewport_width if viewport_width is not None else self.size.width
        is_narrow = 0 < width < 88
        with suppress(NoMatches, WrongType):
            self.query_one("#budget-dialog", Vertical).set_class(is_narrow, "-narrow")
        with suppress(NoMatches, WrongType):
            self.query_one("#preset-bar", Container).set_class(0 < width < 98, "-stacked")
        self._accounts_panel.sync_layout(width=width, is_narrow=is_narrow)

    def compose(self) -> ComposeResult:
        """Build the centered account, profile pool, role allocation, and session-limits dialog."""
        submission = (
            self._snapshot.latest_revision.task_submission
            if self._snapshot.latest_revision is not None
            else None
        )
        with Vertical(id="budget-dialog"):
            yield from self._compose_header()
            with VerticalScroll(id="budget-scroll"):
                yield from self._compose_accounts_header(has_submission=(submission is not None))
                yield self._accounts_panel
                if submission is not None:
                    yield from self._compose_per_backend_caps(submission)
                    yield from self._compose_roles_section(submission)
                    yield from self._compose_limits_section(submission)
                else:
                    yield Static(
                        "完成上方账号登录后返回即可启动任务。"
                        if self.is_zh
                        else "Sign in above and return to start the session.",
                        classes="section-hint",
                    )
            yield from self._compose_footer(has_revision=(submission is not None))

    def _compose_header(self) -> ComposeResult:
        snap = self._snapshot
        is_zh = self.is_zh
        session_label = WorkflowRunner.display_session_name(snap.session_directory)
        title = (
            f"账号、模型与预算 ({session_label})"
            if is_zh
            else f"Accounts, Models & Budgets ({session_label})"
        )
        alternate = snap.alternate_session_directory
        with Horizontal(id="budget-title-row"):
            yield Static(title, id="budget-title")
            if alternate is not None or snap.shows_live_pool:
                with Horizontal(id="budget-title-actions"):
                    if alternate is not None:
                        is_to_root = alternate == snap.root_session_directory
                        alt_label = WorkflowRunner.display_session_name(alternate)
                        switch_raw = (
                            (f"⇄ 父会话 {alt_label}" if is_to_root else f"⇄ 子会话 {alt_label}")
                            if is_zh
                            else (f"⇄ Parent {alt_label}" if is_to_root else f"⇄ Child {alt_label}")
                        )
                        yield Button(
                            bracket_button_label(switch_raw),
                            id="btn-switch-target-session",
                            classes="quick-btn",
                        )
                    if snap.shows_live_pool:
                        yield Button(
                            bracket_button_label("↻ 刷新状态" if is_zh else "↻ Refresh"),
                            id="btn-refresh-auth",
                            classes="quick-btn",
                        )
        if (banner := format_pause_banner(self.pause_diag, is_zh=is_zh)) is not None:
            yield Static(banner, id="budget-banner")

    def _compose_accounts_header(self, *, has_submission: bool) -> ComposeResult:
        header_classes = (
            "section-header-row -with-action" if has_submission else "section-header-row"
        )
        with Container(classes=header_classes):
            yield Static(
                "1. 后端账号与多账号切换" if self.is_zh else "1. Backend accounts & profiles",
                classes="section-title",
            )
            if has_submission:
                yield Button(
                    self._caps_toggle_label(self.caps_expanded),
                    id="btn-toggle-backend-caps",
                    classes="quick-btn",
                )

    def _compose_per_backend_caps(self, submission: TaskSubmission) -> ComposeResult:
        is_zh = self.is_zh
        normalized_budgets = submission.constraints.normalized_harness_budgets()
        caps_box = Vertical(id="per-backend-caps-box")
        caps_box.display = self.caps_expanded
        with caps_box:
            for harness_key in ALL_HARNESS_KEYS:
                harness_budget = normalized_budgets.get(harness_key)
                provider_title = self._accounts_panel.account_statuses[harness_key].provider_title
                with Container(classes="cap-row"):
                    yield Static(f"  {provider_title}", classes="cap-label")
                    with Horizontal(classes="field-control-row"):
                        yield Input(
                            value=(
                                f"{harness_budget.cost_budget:g}"
                                if (harness_budget and harness_budget.cost_budget is not None)
                                else ""
                            ),
                            placeholder="USD 不限" if is_zh else "USD unlimited",
                            id=f"in-hcost-{harness_key}",
                            classes="harness-input",
                        )
                        yield Input(
                            value=format_token_input(
                                harness_budget.token_budget if harness_budget else None
                            ),
                            placeholder="Token 不限" if is_zh else "Tokens unlimited",
                            id=f"in-htok-{harness_key}",
                            classes="harness-input",
                        )

    def _compose_roles_section(self, submission: TaskSubmission) -> ComposeResult:
        is_zh = self.is_zh
        with Horizontal(classes="section-header-row"):
            yield Static(
                "2. 角色并发与模型" if is_zh else "2. Role concurrency & models",
                classes="section-title",
            )
        with Container(id="preset-bar"):
            with Horizontal(id="preset-primary-row", classes="preset-cluster"):
                primary_presets: tuple[tuple[_RolePresetKind, str], ...] = (
                    ("switch_agy", "用 agy" if is_zh else "Use agy"),
                    ("agy_hybrid", "1C+Neon"),
                    ("switch_codex", "用 Codex" if is_zh else "Use Codex"),
                    ("switch_claude", "用 Claude" if is_zh else "Use Claude"),
                )
                for preset_kind, preset_label in primary_presets:
                    yield _RolePresetButton(
                        bracket_button_label(preset_label),
                        preset_kind=preset_kind,
                    )
            with Horizontal(id="preset-aux-row", classes="preset-cluster"):
                aux_presets: tuple[tuple[_RolePresetKind, str], ...] = (
                    ("standby_codex", "+Codex"),
                    ("standby_claude", "+Claude"),
                    ("prune_zero", "清 x0" if is_zh else "Drop x0"),
                )
                for preset_kind, preset_label in aux_presets:
                    yield _RolePresetButton(
                        bracket_button_label(preset_label),
                        preset_kind=preset_kind,
                    )

        for role_index, role_name in enumerate(self._snapshot.role_keys):
            allocations = submission.agent_team.roles[role_name]
            display_role = localize_role_noun(role_name, "zh") if is_zh else role_name
            with Container(classes="field-row"):
                yield Label(display_role, classes="field-label")
                with Horizontal(classes="field-control-row"):
                    yield _RoleSpecInput(
                        value=format_allocation_spec(
                            allocations,
                            default_harness=self._snapshot.default_harness,
                        ),
                        role_index=role_index,
                        role_name=role_name,
                    )
                    yield _RoleStepButton(role_index=role_index, delta=-1)
                    yield Static(
                        count_active_role_slots(allocations),
                        id=f"role-count-{role_index}",
                        classes="role-count",
                    )
                    yield _RoleStepButton(role_index=role_index, delta=1)

    def _compose_limits_section(self, submission: TaskSubmission) -> ComposeResult:
        snap = self._snapshot
        is_zh = self.is_zh
        constraints = submission.constraints
        total_usage = snap.effective_usage_summary.total
        elapsed_str = format_seconds(round(snap.effective_elapsed_seconds))
        spent_str = format_usd(total_usage.cost_usd)
        token_str = format_token_count(total_usage.total_tokens)
        scope_zh = "内外合并 " if snap.is_coupled_session else "已运行 "
        scope_en = "combined " if snap.is_coupled_session else ""
        with Horizontal(classes="section-header-row"):
            yield Static(
                (
                    f"3. 时长与总预算（{scope_zh}{elapsed_str}，{spent_str}，{token_str} Token）"
                    if is_zh
                    else f"3. Session limits ({scope_en}{elapsed_str}, {spent_str}, {token_str} tokens)"
                ),
                classes="section-title",
            )

        limit_rows: tuple[tuple[str, BudgetLimitKind, str, tuple[tuple[str, float], ...]], ...] = (
            (
                "运行时间上限" if is_zh else "Time limit",
                "time",
                format_duration_input(constraints.time_budget),
                (("+2h", 7200.0), ("+6h", 21600.0)),
            ),
            (
                "总费用上限 (USD)" if is_zh else "Total USD cap",
                "cost",
                f"{constraints.cost_budget:g}" if constraints.cost_budget is not None else "",
                (("+$200", 200.0), ("+$500", 500.0)),
            ),
            (
                "总 Token 上限" if is_zh else "Total token cap",
                "token",
                format_token_input(constraints.token_budget),
                (("+500M", 500_000_000.0), ("+2B", 2_000_000_000.0)),
            ),
        )
        for label_text, limit_kind, init_val, bumps in limit_rows:
            with Container(classes="field-row"):
                yield Label(label_text, classes="field-label")
                with Horizontal(classes="field-control-row"):
                    yield Input(
                        value=init_val,
                        placeholder="不限" if is_zh else "Unlimited",
                        id=_LIMIT_INPUT_IDS[limit_kind].lstrip("#"),
                        classes="compact-input",
                    )
                    for bump_label, delta_val in bumps:
                        yield _LimitAdjustButton(
                            bracket_button_label(bump_label),
                            limit_kind=limit_kind,
                            delta=delta_val,
                        )
                    yield _LimitAdjustButton(
                        bracket_button_label("不限" if is_zh else "None"),
                        limit_kind=limit_kind,
                        delta=None,
                    )

        with Container(classes="field-row"):
            yield Label(
                "再花自动暂停 (USD)" if is_zh else "Pause after next",
                classes="field-label",
            )
            with Horizontal(classes="field-control-row"):
                yield Input(
                    value=snap.initial_pause_after_input,
                    placeholder="不暂停" if is_zh else "Off",
                    id="in-pause-after-cost",
                    classes="compact-input",
                )
                for bump_label, delta_val in (("+$50", 50.0), ("+$100", 100.0)):
                    yield _LimitAdjustButton(
                        bracket_button_label(bump_label),
                        limit_kind="pause_cost",
                        delta=delta_val,
                    )
                yield _LimitAdjustButton(
                    bracket_button_label("关闭" if is_zh else "Off"),
                    limit_kind="pause_cost",
                    delta=None,
                )
        yield Static(
            format_pause_after_hint(snap.initial_pause_after_input, snap),
            id="pause-after-cost-hint",
        )

        with Horizontal(classes="field-row -inline-narrow"):
            yield Label(
                "额度重置自动续跑" if is_zh else "Quota auto-resume",
                classes="field-label",
            )
            yield Button(
                self._auto_resume_toggle_label(self.auto_resume_on_quota),
                id="toggle-quota-autoresume",
                classes="quick-btn",
            )

    def _compose_footer(self, *, has_revision: bool) -> ComposeResult:
        is_zh = self.is_zh
        yield Static("", id="budget-warning")
        yield Static("", id="budget-error")
        with Container(id="budget-footer"):
            if not has_revision:
                yield Button(
                    bracket_button_label("关闭 (Esc)" if is_zh else "Close (Esc)"),
                    id="btn-cancel",
                )
                return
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
                    bracket_button_label("▶ 保存并恢复运行" if is_zh else "▶ Save & Resume"),
                    id="btn-save-resume",
                )

    @on(HarnessAccountsPanel.StatusFeedback)
    def _on_accounts_feedback(self, event: HarnessAccountsPanel.StatusFeedback) -> None:
        if event.error is not None:
            with suppress(NoMatches, WrongType):
                self.query_one("#budget-error", Static).update(event.error)
        if event.warning is not None:
            with suppress(NoMatches, WrongType):
                self.query_one("#budget-warning", Static).update(event.warning)

    @on(HarnessAccountsPanel.LoginPaneOpened)
    def _on_login_pane_opened(self, event: HarnessAccountsPanel.LoginPaneOpened) -> None:
        if self._committing or not self.is_attached:
            return
        self._safe_dismiss(
            BudgetModalOutcome(
                saved=False,
                resume_requested=False,
                accounts_mutated=self._accounts_panel.account_pool_mutated,
                message=event.message,
            )
        )

    @on(Input.Changed)
    def _handle_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "in-pause-after-cost":
            with suppress(NoMatches, WrongType):
                self.query_one("#pause-after-cost-hint", Static).update(
                    format_pause_after_hint(event.value, self._snapshot)
                )
            return
        if not isinstance(event.input, _RoleSpecInput) or self._snapshot.latest_revision is None:
            return
        with suppress(ValueError, NoMatches, WrongType):
            prior = self._snapshot.latest_revision.task_submission.agent_team.roles[
                event.input.role_name
            ]
            parsed = parse_role_allocations_spec(
                event.value,
                default_harness=self._snapshot.default_harness,
                prior_allocations=prior,
                session_directory=self._snapshot.session_directory,
                allow_all_zero=True,
            )
            self.query_one(f"#role-count-{event.input.role_index}", Static).update(
                count_active_role_slots(parsed)
            )

    @on(Button.Pressed, "#btn-cancel")
    def _on_cancel_pressed(self) -> None:
        self._dismiss_without_revision()

    @on(Button.Pressed, "#btn-switch-target-session")
    def _on_switch_session_pressed(self) -> None:
        if self._committing or not self.is_attached:
            return
        if (alternate := self._snapshot.alternate_session_directory) is not None:
            self._safe_dismiss(
                BudgetModalOutcome(
                    saved=False,
                    resume_requested=False,
                    accounts_mutated=self._accounts_panel.account_pool_mutated,
                    switch_session_dir=alternate,
                )
            )

    @on(Button.Pressed, "#btn-refresh-auth")
    async def _on_refresh_auth_pressed(self) -> None:
        await self._accounts_panel.trigger_manual_refresh()

    @on(Button.Pressed, "#btn-toggle-backend-caps")
    def _on_toggle_caps_pressed(self) -> None:
        self.caps_expanded = not self.caps_expanded

    @on(Button.Pressed, "#toggle-quota-autoresume")
    def _on_toggle_auto_resume_pressed(self) -> None:
        self.auto_resume_on_quota = not self.auto_resume_on_quota

    @on(Button.Pressed, "#btn-save-only, #btn-save-live")
    async def _on_save_pressed(self) -> None:
        await self.commit_changes(resume_after=False)

    @on(Button.Pressed, "#btn-save-resume")
    async def _on_save_resume_pressed(self) -> None:
        await self.commit_changes(resume_after=True)

    @on(Button.Pressed)
    def _handle_form_action_button(self, event: Button.Pressed) -> None:
        btn = event.button
        if isinstance(btn, _RoleStepButton):
            event.stop()
            self._adjust_role_concurrency(btn.role_index, btn.delta)
        elif isinstance(btn, _RolePresetButton):
            event.stop()
            self._apply_role_preset(btn.preset_kind)
        elif isinstance(btn, _LimitAdjustButton):
            event.stop()
            self._apply_limit_adjust(btn.limit_kind, btn.delta)

    async def commit_changes(self, *, resume_after: bool) -> None:
        """Validate all modal inputs at the boundary, persist a new `TaskRevision`, and dismiss.

        Commit flow:
            guard concurrent submit & attached --> verify any typed unapplied API keys in Section 1
            --> recheck attached --> collect BudgetFormInput --> parse_budget_form_submission
            --> asyncio.to_thread(persist_budget_modal_revision) --> recheck attached --> dismiss
        """
        if self._committing or not self.is_attached:
            return
        if self._snapshot.latest_revision is None:
            self._dismiss_without_revision()
            return
        error_widget = self.query_one("#budget-error", Static)
        error_widget.update("")
        self._committing = True
        try:
            if not await self._accounts_panel.apply_pending_api_keys():
                return
            if not self.is_attached:
                return
            parsed = parse_budget_form_submission(
                self._collect_form_input(),
                self._snapshot,
                workflow_state=self.workflow_state,
            )
            revision = await asyncio.to_thread(
                persist_budget_modal_revision,
                parsed,
                self._snapshot,
                workflow_state=self.workflow_state,
                resume_after=resume_after,
                pause_diag=self.pause_diag,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            if self.is_attached:
                with suppress(NoMatches, WrongType):
                    error_widget.update(str(exc))
            return
        finally:
            self._committing = False

        if not self.is_attached:
            return
        session_label = WorkflowRunner.display_session_name(self._snapshot.session_directory)
        notice_text = (
            f"已保存 {session_label} 第 {revision.revision_number} 版配置"
            if self.is_zh
            else f"Saved {session_label} revision {revision.revision_number}"
        )
        self._safe_dismiss(
            BudgetModalOutcome(
                saved=True,
                resume_requested=resume_after,
                accounts_mutated=self._accounts_panel.account_pool_mutated,
                message=notice_text,
                target_session_dir=self._snapshot.session_directory,
            )
        )

    def _collect_form_input(self) -> BudgetFormInput:
        harness_caps = {
            harness_key: (
                self.query_one(f"#in-hcost-{harness_key}", Input).value,
                self.query_one(f"#in-htok-{harness_key}", Input).value,
            )
            for harness_key in ALL_HARNESS_KEYS
        }
        role_specs = {
            role_name: self.query_one(f"#in-role-{role_index}", Input).value
            for role_index, role_name in enumerate(self._snapshot.role_keys)
        }
        return BudgetFormInput(
            time_budget_raw=self.query_one("#in-time-budget", Input).value,
            cost_budget_raw=self.query_one("#in-cost-budget", Input).value,
            token_budget_raw=self.query_one("#in-token-budget", Input).value,
            pause_after_cost_raw=self.query_one("#in-pause-after-cost", Input).value,
            harness_caps_raw=harness_caps,
            role_specs_raw=role_specs,
            auto_resume_on_quota=self.auto_resume_on_quota,
        )

    def _safe_dismiss(self, outcome: BudgetModalOutcome | None) -> None:
        if self.is_attached:
            self.dismiss(outcome)

    def _dismiss_without_revision(self) -> None:
        if self._committing or not self.is_attached:
            return
        if self._accounts_panel.account_pool_mutated:
            self._safe_dismiss(
                BudgetModalOutcome(
                    saved=False,
                    resume_requested=False,
                    accounts_mutated=True,
                )
            )
        else:
            self._safe_dismiss(None)

    def _caps_toggle_label(self, expanded: bool) -> Text:
        if self.is_zh:
            return bracket_button_label("▾ 收起分项限额" if expanded else "▸ 展开分项限额")
        return bracket_button_label(
            "▾ Collapse per-backend caps" if expanded else "▸ Expand per-backend caps"
        )

    def _auto_resume_toggle_label(self, enabled: bool) -> Text:
        if self.is_zh:
            return bracket_button_label("✓ 已开启" if enabled else "○ 已关闭")
        return bracket_button_label("✓ Enabled" if enabled else "○ Disabled")

    def _adjust_role_concurrency(self, role_index: int, delta: int) -> None:
        snap = self._snapshot
        if snap.latest_revision is None or role_index < 0 or role_index >= len(snap.role_keys):
            return
        role_name = snap.role_keys[role_index]
        input_widget = self.query_one(f"#in-role-{role_index}", Input)
        prior = snap.latest_revision.task_submission.agent_team.roles[role_name]
        try:
            allocations = parse_role_allocations_spec(
                input_widget.value,
                default_harness=snap.default_harness,
                prior_allocations=prior,
                session_directory=snap.session_directory,
                allow_all_zero=True,
            )
        except ValueError:
            return
        updated = adjust_allocations_concurrency(allocations, delta)
        if updated is None:
            return
        input_widget.value = format_allocation_spec(updated, default_harness=snap.default_harness)
        self.query_one(f"#role-count-{role_index}", Static).update(count_active_role_slots(updated))

    def _apply_role_preset(self, preset_kind: _RolePresetKind) -> None:
        snap = self._snapshot
        if preset_kind == "prune_zero":
            self._map_role_inputs(
                lambda _role, allocs: (
                    format_allocation_spec(
                        kept := prune_zero_quota_allocations(allocs),
                        default_harness=snap.default_harness,
                    ),
                    count_active_role_slots(kept),
                ),
                skip_invalid=True,
            )
            return
        if preset_kind == "agy_hybrid":
            self._map_role_inputs(build_agy_hybrid_role_spec)
            return
        if preset_kind in ("standby_codex", "standby_claude"):
            alias = "codex" if preset_kind == "standby_codex" else "claude"
            for role_index in range(len(snap.role_keys)):
                input_widget = self.query_one(f"#in-role-{role_index}", Input)
                input_widget.value = append_standby_harness_spec(
                    input_widget.value,
                    alias,
                    session_directory=snap.session_directory,
                )
            return
        preset = resolve_backend_preset(preset_kind, session_directory=snap.session_directory)
        self._map_role_inputs(
            lambda role_name, allocs: build_backend_preset_role_spec(
                role_name,
                allocs,
                harness_alias=preset.harness_alias,
                lead_model=preset.lead_model,
                pool_model=preset.pool_model,
                lead_effort=preset.lead_effort,
                pool_effort=preset.pool_effort,
                session_directory=snap.session_directory,
            )
        )

    def _map_role_inputs(
        self,
        transform: Callable[[str, list[AgentAllocation]], tuple[str, str]],
        *,
        skip_invalid: bool = False,
    ) -> None:
        snap = self._snapshot
        if snap.latest_revision is None:
            return
        roles = snap.latest_revision.task_submission.agent_team.roles
        for role_index, role_name in enumerate(snap.role_keys):
            input_widget = self.query_one(f"#in-role-{role_index}", Input)
            prior = roles[role_name]
            try:
                allocations = parse_role_allocations_spec(
                    input_widget.value,
                    default_harness=snap.default_harness,
                    prior_allocations=prior,
                    session_directory=snap.session_directory,
                    allow_all_zero=True,
                )
            except ValueError:
                if skip_invalid:
                    continue
                allocations = prior
            spec, count_label = transform(role_name, allocations)
            input_widget.value = spec
            self.query_one(f"#role-count-{role_index}", Static).update(count_label)

    def _apply_limit_adjust(self, limit_kind: BudgetLimitKind, delta: float | None) -> None:
        snap = self._snapshot
        widget = self.query_one(_LIMIT_INPUT_IDS[limit_kind], Input)
        widget.value = apply_budget_limit_delta(
            limit_kind,
            delta,
            widget.value,
            elapsed_seconds=snap.effective_elapsed_seconds,
            spent_usd=snap.effective_spent_usd,
            used_tokens=snap.effective_usage_summary.total.total_tokens,
        )
