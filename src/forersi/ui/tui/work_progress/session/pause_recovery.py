# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-session pause and quota alert resolution, action-bar specs, and budget-extension recovery."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import sys
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, cast

from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.segment import Segment
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    normalize_harness_usage_map,
)
from forersi.config import UiLanguage, WorkflowConfig
from forersi.ui.tui.work_progress.i18n import (
    COLOR_BLUE,
    COLOR_SKY,
    PauseDiagnostic,
    display_harness_badge,
    summarize_pause_reason,
    translate,
)
from forersi.ui.tui.work_progress.panels.detail_widgets import (
    PROSE_MAX_WIDTH,
    MaxWidthBlock,
    ProseText,
    SelectableBody,
    display_cell_len,
    format_action_button,
    format_inline_disclosure_button,
    summarize_lead_text,
)
from forersi.ui.tui.work_progress.session.subworkflows import (
    InnerSessionSummary,
    file_stat_signature,
)
from forersi.ui.tui.work_progress.session.team_snapshot import (
    OAuthPoolSummarySnapshot,
    QuotaNoticeSnapshot,
)
from forersi.workflow_runtimes.exploration_pool.task import HarnessBudget, Task
from forersi.workflow_runtimes.exploration_pool.task_state import (
    TaskBudgets,
    TaskStop,
    normalize_budget_harness_key,
    read_task_stop,
)
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    ROLLING_QUOTA_KEYWORDS,
    effective_quota_auto_resume_enabled,
    inspect_paused_session_quota_state,
    is_controlled_operator_stop_reason,
    read_saved_paused_at_epoch,
    set_quota_auto_resume_enabled,
)
from forersi.workflow_runtimes.monitoring.member_snapshot import read_preserved_pause_member_states
from forersi.workflow_runtimes.runtime.subworkflows import resolve_enclosing_parent_session_dir
from forersi.workflow_runtimes.runtime.workflow_runner import (
    WorkflowRunner,
    read_operator_pause_state,
)

_ACTIONABLE_PAUSE_KINDS: tuple[str, ...] = (
    "quota",
    "auth",
    "budget",
    "deadline",
    "spend_pause",
    "fault",
)

__all__ = [
    "PauseAlertResolution",
    "PauseAlertTarget",
    "PauseDetailModal",
    "build_pause_bar_spec",
    "build_pause_detail_copy_text",
    "build_pause_detail_modal",
    "copy_to_clipboard_nonblocking",
    "diagnose_session_pause",
    "extend_paused_session_budget",
    "format_global_alert_metadata",
    "render_overview_pause_card",
    "resolve_pause_alert_targets",
    "resolve_pause_detail_target",
    "resolve_sidebar_budget_attention",
    "sync_task_store_usage",
    "toggle_pause_alert_autoresume",
]


@dataclass(frozen=True, slots=True)
class PauseAlertTarget:
    """Actionable pause or quota-reset target resolved across outer and subordinate sessions."""

    session_directory: Path
    diagnostic: PauseDiagnostic
    is_delegated: bool
    auto_resume_enabled: bool = False
    exhausted_budget_axes: tuple[bool, bool] = (True, False)


@dataclass(frozen=True, slots=True)
class PauseAlertResolution:
    """Unified pause targets for the active `Work progress` view, sidebar, and global alert bar."""

    active_bar_target: PauseAlertTarget | None
    global_alert_target: PauseAlertTarget | None
    child_target: PauseAlertTarget | None


@dataclass(frozen=True, slots=True)
class _PauseBarSpec:
    """Widget-neutral visual and button specification for `#pause-bar`."""

    headline: str
    detail: str
    primary_label: str
    autoresume_label: str | None
    settings_label: str | None
    details_label: str | None = None


@dataclass(frozen=True, slots=True)
class _PauseDetailContext:
    """On-demand full diagnostic payload assembled off-thread when opening `PauseDetailModal`."""

    target: PauseAlertTarget
    actor_member: str | None
    log_path: Path | None
    log_excerpt: str


def diagnose_session_pause(
    session_directory: Path | None,
    *,
    state_value: str | None,
    stop_reason: str | None,
    task_stop: TaskStop | None,
    workflow_signature: tuple[int, int] | None = None,
    language: UiLanguage,
    auto_resume_enabled: bool = False,
    ssh_disconnect_error: str | None = None,
) -> PauseDiagnostic | None:
    """Inspect persisted quota state off-thread and classify why `session_directory` paused or stopped."""
    has_ssh_drop = bool(ssh_disconnect_error and ssh_disconnect_error.strip())
    if not has_ssh_drop and state_value in (None, "running", "unknown"):
        return None
    paused_at = (
        read_saved_paused_at_epoch(session_directory) if session_directory is not None else None
    )
    if paused_at is None and workflow_signature is not None:
        paused_at = workflow_signature[0] / 1_000_000_000.0
    primary_raw = (task_stop.reason if task_stop is not None else None) or stop_reason or ""
    compact_raw = " ".join(primary_raw.split()).strip()
    lower_raw = compact_raw.lower()
    quota_inspection: tuple[float | None, bool] | None = None
    if (
        session_directory is not None
        and paused_at is not None
        and paused_at > 0.0
        and "per-harness budget reached" not in lower_raw
        and not is_controlled_operator_stop_reason(compact_raw)
        and any(kw in lower_raw for kw in ROLLING_QUOTA_KEYWORDS)
    ):
        _, det_reset, switched_ready = inspect_paused_session_quota_state(
            session_directory,
            stop_reason=compact_raw,
            paused_at=paused_at,
        )
        quota_inspection = (det_reset, switched_ready)
    spend_checkpoint_pause: tuple[float, float] | None = None
    if (
        session_directory is not None
        and task_stop is None
        and state_value in ("stopped", "paused")
        and (not compact_raw or is_controlled_operator_stop_reason(compact_raw))
    ):
        spend_checkpoint_pause = read_operator_pause_state(session_directory).triggered_pause
    return summarize_pause_reason(
        state_value=state_value,
        stop_reason=stop_reason,
        task_stop_cause=task_stop.cause if task_stop is not None else None,
        task_stop_reason=task_stop.reason if task_stop is not None else None,
        task_stop_evidence=task_stop.evidence if task_stop is not None else None,
        language=language,
        paused_at_epoch=paused_at,
        auto_resume_enabled=auto_resume_enabled,
        quota_inspection=quota_inspection,
        ssh_disconnect_error=ssh_disconnect_error,
        spend_checkpoint_pause=spend_checkpoint_pause,
    )


def _resolve_target_budget_axes(
    target_directory: Path,
    diagnostic: PauseDiagnostic,
    *,
    viewed_directory: Path,
    viewed_budgets: TaskBudgets | None,
    viewed_usage: SessionUsageSummary | None,
) -> tuple[bool, bool]:
    """Precompute `(cost_exhausted, token_exhausted)` off-thread for budget-paused targets."""
    if diagnostic.kind != "budget":
        return (True, False)
    if (
        viewed_usage is not None
        and viewed_budgets is not None
        and target_directory.resolve() == viewed_directory.resolve()
    ):
        return _compute_exhausted_budget_axes(budgets=viewed_budgets, usage=viewed_usage)
    child_revision = Task(target_directory, auto_start_clock=False).current_task
    child_constraints = (
        child_revision.task_submission.constraints if child_revision is not None else None
    )
    if child_constraints is None:
        return (True, False)
    return (
        child_constraints.cost_budget is not None or child_constraints.token_budget is None,
        child_constraints.token_budget is not None and child_constraints.cost_budget is None,
    )


def resolve_pause_alert_targets(
    *,
    viewed_directory: Path,
    root_directory: Path,
    is_root_view: bool,
    viewed_live: bool,
    root_live: bool,
    viewed_diagnostic: PauseDiagnostic | None,
    root_diagnostic: PauseDiagnostic | None,
    inner_sessions: Sequence[InnerSessionSummary],
    language: UiLanguage,
    viewed_auto_resume: bool | None = None,
    root_auto_resume: bool | None = None,
    viewed_budgets: TaskBudgets | None = None,
    viewed_usage: SessionUsageSummary | None = None,
) -> PauseAlertResolution:
    """Resolve active `#pause-bar`, cross-page global alert, and child blocker targets in one pass.

    Resolution flow:
        inspect `root_live`/`root_diagnostic` + `resolve_child_pause_diagnostic(inner_sessions)`
          --> `global_alert_target`: actionable root pause first, else first actionable child pause
          --> `active_bar_target`:
                +-- viewed session paused & actionable --> viewed session (`is_delegated=False`)
                +-- `is_root_view` --------------------> `global_alert_target`
                +-- viewing live child while root paused --> root session (`is_delegated=True`)
                +--------------------------------------> `None`
    """
    resolved_root_auto = (
        effective_quota_auto_resume_enabled(root_directory)
        if root_auto_resume is None
        else root_auto_resume
    )
    resolved_viewed_auto = (
        effective_quota_auto_resume_enabled(
            viewed_directory,
            fallback_enabled=resolved_root_auto
            and any(
                child.managed and child.directory.resolve() == viewed_directory.resolve()
                for child in inner_sessions
            ),
        )
        if viewed_auto_resume is None
        else viewed_auto_resume
    )
    root_accepts_child_alerts = root_live or (
        root_diagnostic is not None and root_diagnostic.kind in _ACTIONABLE_PAUSE_KINDS
    )
    child_hit = (
        resolve_child_pause_diagnostic(
            root_session_directory=root_directory,
            root_inner_sessions=inner_sessions,
            language=language,
            root_auto_resume=resolved_root_auto,
        )
        if root_accepts_child_alerts
        else None
    )
    child_target = (
        PauseAlertTarget(
            child_hit[0],
            child_hit[1],
            is_delegated=True,
            auto_resume_enabled=child_hit[2],
            exhausted_budget_axes=_resolve_target_budget_axes(
                child_hit[0],
                child_hit[1],
                viewed_directory=viewed_directory,
                viewed_budgets=viewed_budgets,
                viewed_usage=viewed_usage,
            ),
        )
        if child_hit is not None
        else None
    )

    global_target: PauseAlertTarget | None = None
    if (
        not root_live
        and root_diagnostic is not None
        and root_diagnostic.kind in _ACTIONABLE_PAUSE_KINDS
    ):
        global_target = PauseAlertTarget(
            root_directory,
            root_diagnostic,
            is_delegated=False,
            auto_resume_enabled=resolved_root_auto,
            exhausted_budget_axes=_resolve_target_budget_axes(
                root_directory,
                root_diagnostic,
                viewed_directory=viewed_directory,
                viewed_budgets=viewed_budgets,
                viewed_usage=viewed_usage,
            ),
        )
    elif root_live and child_target is not None:
        global_target = child_target

    viewed_resolved = viewed_directory.resolve()
    viewed_is_subworkflow = resolve_enclosing_parent_session_dir(viewed_resolved) is not None
    viewed_inner_entry = (
        None
        if is_root_view
        else next(
            (child for child in inner_sessions if child.directory.resolve() == viewed_resolved),
            None,
        )
    )
    viewed_actionable = (
        True
        if is_root_view
        else (
            False
            if viewed_is_subworkflow
            else (viewed_inner_entry.actionable if viewed_inner_entry is not None else True)
        )
    )

    active_target: PauseAlertTarget | None = None
    if (
        viewed_actionable
        and not viewed_live
        and viewed_diagnostic is not None
        and viewed_diagnostic.kind in _ACTIONABLE_PAUSE_KINDS
    ):
        active_target = PauseAlertTarget(
            viewed_directory,
            viewed_diagnostic,
            is_delegated=False,
            auto_resume_enabled=resolved_viewed_auto,
            exhausted_budget_axes=_resolve_target_budget_axes(
                viewed_directory,
                viewed_diagnostic,
                viewed_directory=viewed_directory,
                viewed_budgets=viewed_budgets,
                viewed_usage=viewed_usage,
            ),
        )
    elif is_root_view:
        active_target = global_target
    elif (
        not root_live
        and root_diagnostic is not None
        and root_diagnostic.kind in _ACTIONABLE_PAUSE_KINDS
    ):
        active_target = PauseAlertTarget(
            root_directory,
            root_diagnostic,
            is_delegated=True,
            auto_resume_enabled=resolved_root_auto,
            exhausted_budget_axes=_resolve_target_budget_axes(
                root_directory,
                root_diagnostic,
                viewed_directory=viewed_directory,
                viewed_budgets=viewed_budgets,
                viewed_usage=viewed_usage,
            ),
        )

    return PauseAlertResolution(
        active_bar_target=active_target,
        global_alert_target=global_target,
        child_target=child_target,
    )


def _format_delegated_headline(target: PauseAlertTarget, language: UiLanguage) -> str:
    """Format single-line `short_masthead` prefixed with the inner session name when delegated."""
    diagnostic = target.diagnostic
    headline = " ".join((diagnostic.short_masthead or diagnostic.title).split())
    if target.is_delegated:
        sep = "：" if language == "zh" else ": "
        headline = f"{WorkflowRunner.display_session_name(target.session_directory)}{sep}{headline}"
    return headline


def build_pause_bar_spec(
    target: PauseAlertTarget,
    *,
    language: UiLanguage,
) -> _PauseBarSpec:
    """Build localized text, colors, and 1-click recovery labels for `#pause-bar` in pure memory."""
    diagnostic = target.diagnostic
    is_chinese = language == "zh"
    headline = _format_delegated_headline(target, language)

    detail = ""
    clean_detail = " ".join(diagnostic.detail.split()) if diagnostic.detail else ""
    if (
        diagnostic.kind == "fault"
        and clean_detail
        and diagnostic.short_masthead == diagnostic.title
        and clean_detail not in headline
    ):
        detail = f"  {clean_detail}"
    elif (
        diagnostic.kind == "quota" and diagnostic.reset_eta and diagnostic.reset_eta not in headline
    ):
        eta_note = (
            f"预计 {diagnostic.reset_eta} 后恢复"
            if is_chinese
            else f"resets in {diagnostic.reset_eta}"
        )
        detail = f"  ({eta_note})"

    if diagnostic.kind == "deadline":
        primary_label = "+2h 并恢复" if is_chinese else "+2h & Resume"
    elif diagnostic.kind == "budget":
        cost_exhausted, token_exhausted = target.exhausted_budget_axes
        if cost_exhausted and token_exhausted:
            primary_label = "+$80/+500M 并恢复" if is_chinese else "+$80/+500M & Resume"
        elif token_exhausted:
            primary_label = "+500M 并恢复" if is_chinese else "+500M & Resume"
        else:
            primary_label = "+$80 并恢复" if is_chinese else "+$80 & Resume"
    elif diagnostic.kind == "auth":
        primary_label = "去登录 / 换号" if is_chinese else "Sign in / Switch"
    else:
        primary_label = "▶ 恢复运行" if is_chinese else "▶ Resume"

    autoresume_label: str | None = None
    if diagnostic.kind == "quota":
        auto_enabled = target.auto_resume_enabled
        autoresume_label = (
            ("✓ 自动续跑" if auto_enabled else "○ 自动续跑")
            if is_chinese
            else ("✓ Auto-resume" if auto_enabled else "○ Auto-resume")
        )

    settings_label = (
        ("账号与预算" if is_chinese else "Accounts & budgets")
        if diagnostic.kind != "auth"
        else None
    )
    details_label = (
        ("详情" if is_chinese else "Details")
        if (diagnostic.has_more_detail or target.is_delegated)
        else None
    )
    return _PauseBarSpec(
        headline=headline,
        detail=detail,
        primary_label=primary_label,
        autoresume_label=autoresume_label,
        settings_label=settings_label,
        details_label=details_label,
    )


async def extend_paused_session_budget(
    target_directory: Path,
    *,
    diagnostic_kind: str,
    viewed_directory: Path,
    viewed_usage: SessionUsageSummary,
) -> str | None:
    """Extend `+2h` deadline or `+$80` / `+500M` budget caps on the authoritative session budget owner.

    Returns `None` on success or a user-facing validation error message if `publish_task` rejects
    the updated revision.
    """
    from forersi.workflow_runtimes.monitoring.budget_pacing import (
        DEFAULT_COMBINED_COST_BUDGET_USD,
        resolve_effective_session_budget_and_usage,
    )

    resolved_target = target_directory.resolve()
    own_hint = viewed_usage if resolved_target == viewed_directory.resolve() else None
    eff_budget = await asyncio.to_thread(
        resolve_effective_session_budget_and_usage,
        resolved_target,
        own_usage=own_hint,
    )
    authoritative_dir = eff_budget.authoritative_session_directory
    task_store = Task(authoritative_dir, auto_start_clock=False)
    current_revision = task_store.current_task
    if current_revision is None and authoritative_dir != resolved_target:
        authoritative_dir = resolved_target
        task_store = Task(authoritative_dir, auto_start_clock=False)
        current_revision = task_store.current_task
    if current_revision is None:
        return None

    constraints = current_revision.task_submission.constraints
    target_usage = eff_budget.combined_usage
    target_budgets = eff_budget.budgets

    if diagnostic_kind == "deadline":
        next_time_budget = (
            max(
                constraints.time_budget or 0.0,
                task_store.elapsed_seconds,
                eff_budget.effective_elapsed_seconds,
            )
            + 7200.0
        )
        updated_constraints = constraints.model_copy(
            update={"time_budget": round(next_time_budget, 1)}
        )
    else:
        total_cost = target_usage.total.cost_usd
        total_tokens = target_usage.total.total_tokens
        constraint_updates: dict[str, object] = {}
        cost_exhausted, token_exhausted = _compute_exhausted_budget_axes(
            budgets=target_budgets,
            usage=target_usage,
        )
        if (constraints.cost_budget is not None and total_cost >= constraints.cost_budget) or (
            cost_exhausted and constraints.cost_budget is not None
        ):
            constraint_updates["cost_budget"] = round(
                max(constraints.cost_budget, total_cost) + DEFAULT_COMBINED_COST_BUDGET_USD,
                2,
            )
        if (constraints.token_budget is not None and total_tokens >= constraints.token_budget) or (
            token_exhausted and constraints.token_budget is not None
        ):
            constraint_updates["token_budget"] = (
                max(constraints.token_budget, total_tokens) + 500_000_000
            )

        updated_harness_budgets: dict[str, HarnessBudget] = {}
        mutated_harness_budget = False
        normalized_usage_by_harness = normalize_harness_usage_map(target_usage.by_harness)
        for normalized_key, spec in constraints.normalized_harness_budgets().items():
            harness_usage = normalized_usage_by_harness.get(normalized_key)
            used_cost = harness_usage.cost_usd if harness_usage is not None else 0.0
            used_tokens = harness_usage.total_tokens if harness_usage is not None else 0
            new_cost = spec.cost_budget
            new_tokens = spec.token_budget
            if new_cost is not None and used_cost >= new_cost:
                mutated_harness_budget = True
                new_cost = round(max(new_cost, used_cost) + DEFAULT_COMBINED_COST_BUDGET_USD, 2)
            if new_tokens is not None and used_tokens >= new_tokens:
                mutated_harness_budget = True
                new_tokens = max(new_tokens, used_tokens) + 500_000_000
            updated_harness_budgets[normalized_key] = HarnessBudget(
                token_budget=new_tokens,
                cost_budget=new_cost,
            )
        if mutated_harness_budget:
            constraint_updates["harness_budgets"] = updated_harness_budgets
        if not constraint_updates:
            if constraints.token_budget is not None and constraints.cost_budget is None:
                constraint_updates["token_budget"] = (
                    max(constraints.token_budget, total_tokens) + 500_000_000
                )
            else:
                constraint_updates["cost_budget"] = round(
                    max(constraints.cost_budget or 0.0, total_cost)
                    + DEFAULT_COMBINED_COST_BUDGET_USD,
                    2,
                )
        updated_constraints = constraints.model_copy(update=constraint_updates)

    sync_task_store_usage(task_store, target_usage)
    try:
        task_store.publish_task(
            current_revision.task_submission.model_copy(
                update={"constraints": updated_constraints}
            ),
            allow_clear_stop=True,
        )
    except ValueError as error:
        return str(error)

    for inner_dir in eff_budget.managed_inner_directories:
        if inner_dir != authoritative_dir and inner_dir.is_dir():
            inner_task = Task(inner_dir, auto_start_clock=False)
            if inner_task.recorded_stop is not None and inner_task.recorded_stop.is_budget_limit:
                inner_task.clear_stop()
    return None


def resolve_sidebar_budget_attention(
    *,
    root_diag: PauseDiagnostic | None,
    child_diag: PauseDiagnostic | None,
    quota_notices: Sequence[QuotaNoticeSnapshot],
    oauth_pools: Sequence[OAuthPoolSummarySnapshot] = (),
) -> str:
    """Return sidebar attention tag (`'auth'`, `'ready'`, `'action'`, or `''`) for `账号与预算`."""
    for diagnostic in (root_diag, child_diag):
        if diagnostic is None:
            continue
        if diagnostic.kind == "auth":
            return "auth"
        if diagnostic.kind == "quota":
            return "ready" if diagnostic.quota_reset_due else "action"
        if diagnostic.kind in ("budget", "deadline"):
            return "action"
    for notice in quota_notices:
        if notice.active_fallbacks:
            continue
        badge = display_harness_badge(notice.harness)
        pool = next(
            (
                p
                for p in oauth_pools
                if p.harness == notice.harness or display_harness_badge(p.harness) == badge
            ),
            None,
        )
        if (
            pool is not None
            and pool.enabled_count >= 2
            and not pool.has_starved_family
            and not notice.whole_harness
        ):
            continue
        return "action"
    if any(p.enabled_count >= 2 and p.has_starved_family for p in oauth_pools):
        return "action"
    return ""


def format_global_alert_metadata(
    target: PauseAlertTarget | None,
    *,
    language: UiLanguage,
) -> tuple[str, str]:
    """Format `(alert_kind, alert_text)` published as pane tokens for non-progress terminal views."""
    if target is None:
        return ("", "")
    diagnostic = target.diagnostic
    if diagnostic.kind == "spend_pause":
        return ("", "")
    kind = (
        "quota_ready"
        if (diagnostic.kind == "quota" and diagnostic.quota_reset_due)
        else diagnostic.kind
    )
    headline = _format_delegated_headline(target, language)
    return (kind, headline if len(headline) <= 72 else f"{headline[:69]}...")


def resolve_child_pause_diagnostic(
    *,
    root_session_directory: Path,
    root_inner_sessions: Sequence[InnerSessionSummary],
    language: UiLanguage,
    root_auto_resume: bool | None = None,
) -> tuple[Path, PauseDiagnostic, bool] | None:
    """Return `(child_directory, PauseDiagnostic, auto_resume_enabled)` for an actionable child pause."""
    subworkflows_root = (root_session_directory / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    resolved_root_auto = (
        effective_quota_auto_resume_enabled(root_session_directory)
        if root_auto_resume is None
        else root_auto_resume
    )
    for child in root_inner_sessions:
        if (
            not child.actionable
            or child.live
            or child.state not in ("stopped", "paused", "failed", "interrupted")
        ):
            continue
        child_directory = child.directory.resolve()
        if child_directory.parent == subworkflows_root:
            continue
        child_stop = read_task_stop(child_directory)
        child_workflow = WorkflowRunner.read_workflow_session(child_directory) or {}
        raw_state = str(child_workflow.get("state") or child.state or "")
        workflow_signature = file_stat_signature(
            WorkflowRunner.runtime_directory(child_directory) / WorkflowConfig.SESSION_RECORD_NAME
        )
        child_auto_resume = effective_quota_auto_resume_enabled(
            child_directory,
            fallback_enabled=resolved_root_auto and child.managed,
        )
        diagnostic = diagnose_session_pause(
            child_directory,
            state_value=raw_state or None,
            stop_reason=cast("str | None", child_workflow.get("stop_reason")),
            task_stop=child_stop,
            workflow_signature=workflow_signature,
            language=language,
            auto_resume_enabled=child_auto_resume,
        )
        if diagnostic is not None and diagnostic.kind in _ACTIONABLE_PAUSE_KINDS:
            return (child_directory, diagnostic, child_auto_resume)
    return None


def sync_task_store_usage(task_store: Task, usage: SessionUsageSummary) -> None:
    """Persist `usage` counters onto `task_store` before validating updated budget revisions."""
    task_store.sync_usage(
        total_tokens=usage.total.total_tokens,
        cost_usd=usage.total.cost_usd,
        by_harness=usage.by_harness,
        priced_tokens=usage.total.priced_tokens,
        unpriced_tokens=usage.total.unpriced_tokens,
    )


def _compute_exhausted_budget_axes(
    *,
    budgets: TaskBudgets,
    usage: SessionUsageSummary,
) -> tuple[bool, bool]:
    """Return `(cost_exhausted, token_exhausted)` across global and per-backend caps."""
    cost_exhausted = False
    token_exhausted = False
    total_cost = usage.total.cost_usd
    total_tokens = usage.total.total_tokens
    if budgets.cost_budget is not None and total_cost >= budgets.cost_budget:
        cost_exhausted = True
    if budgets.token_budget is not None and total_tokens >= budgets.token_budget:
        token_exhausted = True
    normalized_usage_by_harness = normalize_harness_usage_map(usage.by_harness)
    for raw_harness_key, harness_cap in budgets.harness_budgets.items():
        normalized_key = normalize_budget_harness_key(raw_harness_key)
        harness_usage = normalized_usage_by_harness.get(normalized_key)
        used_cost = harness_usage.cost_usd if harness_usage is not None else 0.0
        used_tokens = harness_usage.total_tokens if harness_usage is not None else 0
        if harness_cap.cost_budget is not None and used_cost >= harness_cap.cost_budget:
            cost_exhausted = True
        if harness_cap.token_budget is not None and used_tokens >= harness_cap.token_budget:
            token_exhausted = True
    if not cost_exhausted and not token_exhausted:
        if budgets.token_budget is not None and budgets.cost_budget is None:
            return (False, True)
        return (True, False)
    return (cost_exhausted, token_exhausted)


# -------------------------------------------------------------------------
# On-demand `workflow.log` excerpt reader and `PauseDetailModal` inspector
# -------------------------------------------------------------------------


def resolve_pause_detail_target(
    resolution: PauseAlertResolution,
    *,
    viewed_directory: Path,
    viewed_diagnostic: PauseDiagnostic | None,
    viewed_auto_resume: bool,
) -> PauseAlertTarget | None:
    """Resolve the best available `PauseAlertTarget` for on-demand diagnostic inspection."""
    if resolution.active_bar_target is not None:
        return resolution.active_bar_target
    if resolution.global_alert_target is not None:
        return resolution.global_alert_target
    if viewed_diagnostic is not None:
        return PauseAlertTarget(
            viewed_directory,
            viewed_diagnostic,
            is_delegated=False,
            auto_resume_enabled=viewed_auto_resume,
        )
    return None


async def build_pause_detail_modal(
    target: PauseAlertTarget,
    *,
    language: UiLanguage,
    actionable: bool,
) -> PauseDetailModal:
    """Load `_PauseDetailContext` off-thread and build `PauseDetailModal` for `target`."""
    spec = build_pause_bar_spec(target, language=language)
    primary_lbl = (
        spec.primary_label
        if (target.diagnostic.kind in _ACTIONABLE_PAUSE_KINDS and actionable)
        else None
    )
    context = await asyncio.to_thread(_load_pause_detail_context, target)
    return PauseDetailModal(
        context,
        primary_label=primary_lbl,
        language=language,
    )


def build_pause_detail_copy_text(target: PauseAlertTarget, language: UiLanguage) -> str:
    """Load pause diagnostic context synchronously and format plain-text clipboard payload."""
    return _format_pause_detail_copy_text(_load_pause_detail_context(target), language)


async def toggle_pause_alert_autoresume(
    resolution: PauseAlertResolution,
    *,
    viewed_directory: Path,
    viewed_auto_resume: bool,
) -> tuple[Path, bool, PauseAlertResolution]:
    """Toggle `auto_resume_on_quota_reset` off-thread and return `(target_dir, enabled, alerts)`."""
    target = resolution.active_bar_target
    target_directory = (
        target.session_directory.resolve() if target is not None else viewed_directory.resolve()
    )
    current_enabled = target.auto_resume_enabled if target is not None else viewed_auto_resume
    new_enabled = not current_enabled
    await asyncio.to_thread(set_quota_auto_resume_enabled, target_directory, new_enabled)
    if target is None:
        return (target_directory, new_enabled, resolution)
    updated_target = replace(target, auto_resume_enabled=new_enabled)
    updated_resolution = PauseAlertResolution(
        active_bar_target=updated_target,
        global_alert_target=(
            updated_target
            if (
                resolution.global_alert_target is not None
                and resolution.global_alert_target.session_directory.resolve() == target_directory
            )
            else resolution.global_alert_target
        ),
        child_target=(
            updated_target
            if (
                resolution.child_target is not None
                and resolution.child_target.session_directory.resolve() == target_directory
            )
            else resolution.child_target
        ),
    )
    return (target_directory, new_enabled, updated_resolution)


def _load_pause_detail_context(target: PauseAlertTarget) -> _PauseDetailContext:
    """Resolve offending member and trailing `workflow.log` error excerpt once on modal open."""
    session_dir = target.session_directory.resolve()
    diagnostic = target.diagnostic
    actor_member = diagnostic.actor_member
    if not actor_member and (
        desired := {"fault": "failed", "quota": "quota_exhausted", "auth": "auth_required"}.get(
            diagnostic.kind
        )
    ):
        preserved = read_preserved_pause_member_states(
            WorkflowRunner.runtime_directory(session_dir)
        )
        actor_member = next(
            (f"{wg}/{ag}" for (wg, ag), st in preserved.items() if st == desired),
            None,
        )
    candidate_log = WorkflowRunner.host_log_path(session_dir)
    log_path = candidate_log if candidate_log.is_file() else None
    log_excerpt = (
        _extract_recent_log_error_block(candidate_log, already_shown=diagnostic.full_detail)
        if (log_path is not None and diagnostic.kind == "fault")
        else ""
    )
    return _PauseDetailContext(
        target=target,
        actor_member=actor_member,
        log_path=log_path,
        log_excerpt=log_excerpt,
    )


_LOGURU_RECORD_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3} [^|]+\|\s*([A-Z]+)\s*\|"
)


class _ActionPillFlow:
    """Wrap whole bracketed action pills across rows so narrow viewports never clip pills."""

    def __init__(self, pills: Sequence[Text], *, indent: str = "  ") -> None:
        """Bind `pills` and leading row `indent`."""
        self.pills = tuple(pills)
        self.indent = indent

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """Pack complete pills within `options.max_width`, starting a new row before overflow."""
        max_w = max(16, options.max_width)
        indent_w = display_cell_len(self.indent)
        rows: list[Text] = []
        current = Text(self.indent, no_wrap=True)
        current_w = indent_w
        row_has_pill = False
        for pill in self.pills:
            pill_w = display_cell_len(pill.plain)
            gap_w = 2 if row_has_pill else 0
            if row_has_pill and current_w + gap_w + pill_w > max_w:
                rows.append(current)
                current = Text(self.indent, no_wrap=True)
                current_w = indent_w
                row_has_pill = False
                gap_w = 0
            if gap_w:
                current.append("  ")
            current.append_text(pill)
            current_w += gap_w + pill_w
            row_has_pill = True
        if row_has_pill:
            rows.append(current)
        newline = Segment.line()
        for row in rows:
            yield from console.render(row, options)
            yield newline


def _extract_recent_log_error_block(
    log_path: Path,
    *,
    already_shown: str,
    max_bytes: int = 131_072,
    max_lines: int = 80,
) -> str:
    """Extract the latest `ERROR`/`CRITICAL` Loguru record (preserving head & bottom stack frames)."""
    try:
        with log_path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            file_size = handle.tell()
            start_offset = max(0, file_size - max_bytes)
            handle.seek(start_offset)
            raw_tail = handle.read()
    except OSError:
        return ""
    if start_offset > 0 and (newline_idx := raw_tail.find(b"\n")) >= 0:
        raw_tail = raw_tail[newline_idx + 1 :]
    tail_lines = raw_tail.decode("utf-8", errors="replace").splitlines()
    if not tail_lines:
        return ""

    records: list[tuple[str, list[str]]] = []
    for raw_line in tail_lines:
        clean = raw_line.rstrip("\r\n")
        if match := _LOGURU_RECORD_RE.match(clean):
            records.append((match.group(1), [clean]))
            continue
        is_standalone_error_start = clean.startswith(
            (
                "Traceback (most recent call last):",
                "  + Exception Group Traceback",
                "ERROR",
                "CRITICAL",
            )
        )
        if not records:
            records.append(("ERROR" if is_standalone_error_start else "CONT", [clean]))
        elif is_standalone_error_start and records[-1][0] not in ("ERROR", "CRITICAL"):
            records.append(("ERROR", [clean]))
        else:
            records[-1][1].append(clean)

    last_err_idx = next(
        (
            idx
            for idx in range(len(records) - 1, -1, -1)
            if records[idx][0] in ("ERROR", "CRITICAL")
        ),
        None,
    )
    if last_err_idx is None:
        return ""

    def _has_traceback(lines: Sequence[str]) -> bool:
        return any(
            "Traceback (most recent call last):" in ln or "Exception Group Traceback" in ln
            for ln in lines
        )

    chosen_lines = list(records[last_err_idx][1])
    if not _has_traceback(chosen_lines) and last_err_idx > 0:
        for prev_idx in range(last_err_idx - 1, max(-1, last_err_idx - 4), -1):
            prev_level, prev_lines = records[prev_idx]
            if prev_level in ("ERROR", "CRITICAL") and _has_traceback(prev_lines):
                chosen_lines = [*prev_lines, *chosen_lines]
                break

    while chosen_lines and not chosen_lines[0].strip():
        chosen_lines.pop(0)
    while chosen_lines and not chosen_lines[-1].strip():
        chosen_lines.pop()
    if not chosen_lines:
        return ""

    if len(chosen_lines) > max_lines:
        head_count = min(16, max(4, max_lines // 5))
        tail_count = max(16, max_lines - head_count)
        omitted = len(chosen_lines) - head_count - tail_count
        chosen_lines = [
            *chosen_lines[:head_count],
            f"  ... ({omitted} middle lines omitted; see workflow.log) ...",
            *chosen_lines[-tail_count:],
        ]

    excerpt = "\n".join(chosen_lines).strip()
    if not excerpt or (already_shown and excerpt in already_shown):
        return ""
    return excerpt


def _render_diagnostic_body_lines(
    diagnostic: PauseDiagnostic,
    *,
    indent: str = "",
    keep_blank_lines: bool = True,
) -> list[RenderableType]:
    """Format multi-line `diagnostic.full_detail` with CJK-clean wrapping and `[k/N]` highlights."""
    accent = diagnostic.accent_color
    full_text = (diagnostic.full_detail or diagnostic.detail or diagnostic.title).strip()
    blocks: list[RenderableType] = []
    for idx, raw_line in enumerate(full_text.splitlines()):
        if not raw_line.strip():
            if keep_blank_lines:
                blocks.append(Text(""))
            continue
        styled = ProseText(raw_line)
        if raw_line.lstrip().startswith("[") and "/" in raw_line[:10]:
            styled.stylize(f"bold {accent}", 0, min(len(raw_line), raw_line.find("]") + 1))
        elif idx == 0:
            styled.stylize(
                f"bold {accent}" if indent else ("bold" if diagnostic.kind == "fault" else "")
            )
        blocks.append(MaxWidthBlock(styled, max_width=PROSE_MAX_WIDTH, indent=indent))
    return blocks


def render_overview_pause_card(
    details: object, diagnostic: PauseDiagnostic
) -> list[RenderableType]:
    """Render the collapsible `Overview` diagnostic card with transparent semantic action pills."""
    det = cast("Any", details)
    app = det.app
    accent = diagnostic.accent_color
    heading, expanded = det.collapsible_section_heading(
        app.tr("Pause & fault diagnostics"),
        section_key="overview:pause_diag",
        subtitle=diagnostic.title,
    )
    blocks: list[RenderableType] = [heading]
    if not expanded:
        return blocks

    full_body = (diagnostic.full_detail or diagnostic.detail).strip()
    non_empty_lines = [ln for ln in full_body.splitlines() if ln.strip()]
    is_long = len(non_empty_lines) > 2 or display_cell_len(full_body) > 168
    show_full = (not is_long) or det.is_section_expanded(
        "overview:pause_diag_full",
        default=(diagnostic.kind == "fault"),
    )
    if show_full:
        blocks.extend(
            _render_diagnostic_body_lines(diagnostic, indent="  ", keep_blank_lines=False)
        )
    else:
        snippet, _ = summarize_lead_text(" ".join(full_body.split()), 176)
        snippet_text = ProseText(snippet, style=accent if diagnostic.kind == "fault" else "")
        blocks.append(
            MaxWidthBlock(
                snippet_text,
                max_width=PROSE_MAX_WIDTH,
                indent="  ",
            )
        )

    actions: list[Text] = []
    if is_long:
        default_flag = "True" if diagnostic.kind == "fault" else "False"
        actions.append(
            format_inline_disclosure_button(
                expanded=show_full,
                expand_label=app.tr("Expand"),
                collapse_label=app.tr("Collapse"),
                action=f"app.toggle_section('overview:pause_diag_full', {default_flag})",
                color=accent,
            )
        )
    actions.append(format_action_button(app.tr("Details (d)"), action="app.open_pause_details"))
    actions.append(format_action_button(app.tr("Copy details"), action="app.copy_pause_details"))
    if diagnostic.actor_member and "/" in diagnostic.actor_member:
        wg_name, ag_name = diagnostic.actor_member.split("/", 1)
        actions.append(
            format_action_button(
                app.tr("Open {member} →").format(member=ag_name),
                action=f"app.activate_team_member({wg_name!r}, {ag_name!r})",
                color=COLOR_SKY,
            )
        )
    blocks.append(_ActionPillFlow(actions, indent="  "))
    return blocks


async def _copy_to_system_clipboard_async(payload: str) -> None:
    """Best-effort async OS clipboard fallback for local terminals without OSC 52 support."""
    if not payload or os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return
    candidates: tuple[tuple[str, ...], ...]
    if sys.platform == "darwin":
        candidates = (("pbcopy",),)
    elif os.name == "nt":
        candidates = (("clip.exe",),)
    else:
        candidates = (
            ("wl-copy",),
            ("xclip", "-selection", "clipboard"),
            ("xsel", "--clipboard", "--input"),
        )
    encoded = payload.encode("utf-8", errors="replace")
    for argv in candidates:
        if shutil.which(argv[0]) is None:
            continue
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(proc.communicate(encoded), timeout=1.5)
            if proc.returncode == 0:
                return
        except (OSError, TimeoutError):
            if proc is not None and proc.returncode is None:
                with suppress(OSError, ProcessLookupError):
                    proc.kill()
                with suppress(OSError):
                    await proc.wait()


def copy_to_clipboard_nonblocking(app: Any, payload: str) -> None:
    """Emit immediate OSC 52 clipboard sequence and dispatch non-blocking async OS fallback."""
    app.copy_to_clipboard(payload)
    spawn_fn = getattr(app, "_spawn_background_task", None)
    if callable(spawn_fn):
        spawn_fn(_copy_to_system_clipboard_async(payload))


def _format_pause_detail_copy_text(context: _PauseDetailContext, language: UiLanguage) -> str:
    """Assemble clean plain-text diagnostic summary for 1-click OSC 52 clipboard copy."""
    target = context.target
    diag = target.diagnostic
    lines = [diag.title]
    if target.is_delegated:
        session_name = WorkflowRunner.display_session_name(target.session_directory)
        lines.append(
            f"{translate('Inner session', language)}: {session_name} ({target.session_directory})"
        )
    if context.actor_member:
        lines.append(f"{translate('Associated member', language)}: {context.actor_member}")
    if context.log_path is not None:
        lines.append(f"{translate('Workflow log', language)}: {context.log_path}")
    if body := (diag.full_detail or diag.detail).strip():
        lines.extend(("", body))
    if context.log_excerpt:
        lines.extend(
            (
                "",
                f"--- {translate('Recent workflow.log error excerpt', language)} ---",
                context.log_excerpt,
            )
        )
    return "\n".join(lines).strip()


class PauseDetailModal(ModalScreen[str | None]):
    """Scrollable, mouse-selectable modal presenting untruncated pause, stop, and fault details."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape,q,d", "close_modal", show=False),
        Binding("c", "copy_details", show=False),
    ]

    CSS = """
    PauseDetailModal {
        align: center middle;
        background: $background 78%;
        #pause-detail-dialog {
            width: 92;
            max-width: 96%;
            height: 78%;
            max-height: 26;
            background: $background;
            color: $text;
            border: round #64748b;
            padding: 1 2;
        }
        #pause-detail-dialog.-narrow {
            max-width: 98%;
            padding: 0 1;
        }
        #pause-detail-title { width: 1fr; height: auto; text-style: bold; margin-bottom: 1; }
        #pause-detail-dialog.-narrow #pause-detail-title { margin-bottom: 0; }
        #pause-detail-scroll { width: 1fr; height: 1fr; margin-bottom: 1; }
        #pause-detail-actions {
            layout: horizontal;
            width: 1fr;
            height: 1;
            align-horizontal: right;
        }
        #pause-detail-actions.-stacked {
            layout: vertical;
            height: auto;
        }
        .pause-detail-action-row { width: auto; height: 1; align-horizontal: right; }
        #pause-detail-actions.-stacked > .pause-detail-action-row { width: 1fr; }
        #pause-detail-actions.-stacked > #pause-detail-actions-top { margin-bottom: 1; }
        .pause-detail-action-row > Button {
            height: 1;
            min-height: 1;
            width: auto;
            min-width: 0;
            margin-left: 1;
            padding: 0;
            border: none !important;
            tint: transparent;
            text-style: bold !important;
        }
        #pause-detail-recover {
            background: #2563eb !important;
            color: #ffffff !important;
        }
        #pause-detail-recover:hover, #pause-detail-recover:focus {
            background: #1d4ed8 !important;
            color: #ffffff !important;
        }
        .pause-detail-btn { background: $background !important; color: #2f6fed !important; }
        #pause-detail-member, #pause-detail-inner { color: #0891b2 !important; }
        #pause-detail-close { color: $text-muted !important; }
        .pause-detail-btn:hover, .pause-detail-btn:focus {
            background: $background !important;
            color: #60a5fa !important;
        }
        #pause-detail-close:hover, #pause-detail-close:focus {
            background: $background !important;
            color: $text !important;
        }
    }
    """

    def __init__(
        self,
        context: _PauseDetailContext,
        *,
        primary_label: str | None,
        language: UiLanguage,
    ) -> None:
        """Bind full diagnostic `context`, localized `primary_label`, and `language`."""
        super().__init__()
        self.context = context
        self.primary_label = primary_label
        self.language = language
        self.copy_payload = _format_pause_detail_copy_text(context, language)

    def _tr(self, key: str) -> str:
        """Translate `key` into `self.language`."""
        return translate(key, self.language)

    def _build_body_renderable(self) -> RenderableType:
        """Build wrapped Rich renderable showing full multi-line reason, member, and log excerpt."""
        target = self.context.target
        blocks: list[RenderableType] = []
        meta_rows: list[tuple[str, str, str]] = []
        if target.is_delegated:
            meta_rows.append(
                (
                    self._tr("Inner session"),
                    WorkflowRunner.display_session_name(target.session_directory),
                    f"bold {COLOR_SKY}",
                )
            )
        if self.context.actor_member:
            meta_rows.append(
                (self._tr("Associated member"), self.context.actor_member, f"bold {COLOR_BLUE}")
            )
        if self.context.log_path is not None:
            meta_rows.append((self._tr("Workflow log"), str(self.context.log_path), "dim"))
        for label, value, val_style in meta_rows:
            blocks.append(Text.assemble((f"{label}: ", "dim"), (value, val_style)))
        if meta_rows:
            blocks.append(Text(""))

        blocks.extend(_render_diagnostic_body_lines(target.diagnostic))
        if self.context.log_excerpt:
            blocks.append(Text(""))
            blocks.append(Text(self._tr("Recent workflow.log error excerpt"), style="bold dim"))
            for log_line in self.context.log_excerpt.splitlines():
                blocks.append(
                    MaxWidthBlock(Text(f"  {log_line}", style="dim"), max_width=PROSE_MAX_WIDTH)
                )
        return Group(*blocks)

    def compose(self) -> ComposeResult:
        """Compose header, scrollable selectable body, and responsive recovery/jump/copy/close buttons."""
        target = self.context.target
        diag = target.diagnostic
        accent = diag.accent_color
        header = Text.assemble((f"{diag.glyph} {diag.title}", f"bold {accent}"))
        if target.is_delegated:
            header.append(
                f"  ({WorkflowRunner.display_session_name(target.session_directory)})",
                style=COLOR_SKY,
            )

        def _btn(label: str, btn_id: str, *, primary: bool = False) -> Button:
            widget = Button(
                Text(f"[{label.strip()}]"),
                id=btn_id,
                classes="" if primary else "pause-detail-btn",
            )
            widget.can_focus = False
            return widget

        utility_buttons: list[Button] = []
        if target.is_delegated:
            inner_btn = _btn(self._tr("Open inner session →"), "pause-detail-inner")
            inner_btn.tooltip = target.session_directory.name
            utility_buttons.append(inner_btn)
        elif self.context.actor_member:
            short_member = self.context.actor_member.rsplit("/", 1)[-1]
            utility_buttons.append(
                _btn(self._tr("Open {member} →").format(member=short_member), "pause-detail-member")
            )
        utility_buttons.append(_btn(self._tr("Copy (c)"), "pause-detail-copy"))

        primary_buttons = [_btn(self._tr("Close (Esc)"), "pause-detail-close")]
        if self.primary_label:
            primary_buttons.append(_btn(self.primary_label, "pause-detail-recover", primary=True))

        self._has_utility_buttons = bool(utility_buttons)
        dialog = Vertical(id="pause-detail-dialog")
        dialog.styles.border = ("round", accent)
        with dialog:
            yield Static(header, id="pause-detail-title", markup=False)
            scroll = VerticalScroll(id="pause-detail-scroll")
            scroll.can_focus = True
            with scroll:
                yield SelectableBody(id="pause-detail-body")
            with Vertical(id="pause-detail-actions"):
                if utility_buttons:
                    with Horizontal(
                        id="pause-detail-actions-top", classes="pause-detail-action-row"
                    ):
                        yield from utility_buttons
                with Horizontal(
                    id="pause-detail-actions-bottom", classes="pause-detail-action-row"
                ):
                    yield from primary_buttons

    def _sync_responsive_layout(self, width: int) -> None:
        """Reflow dialog padding and action button rows dynamically across terminal widths."""
        if width <= 0:
            return
        self.query_one("#pause-detail-dialog", Vertical).set_class(width < 56, "-narrow")
        self.query_one("#pause-detail-actions", Vertical).set_class(
            self._has_utility_buttons and width < 76,
            "-stacked",
        )

    def on_mount(self) -> None:
        """Populate `SelectableBody` after mount so console width wrapping is exact."""
        self._sync_responsive_layout(self.app.size.width)
        self.query_one("#pause-detail-body", SelectableBody).set_renderable(
            self._build_body_renderable()
        )
        self.query_one("#pause-detail-scroll", VerticalScroll).focus()

    def on_resize(self, event: events.Resize) -> None:
        """Reflow button rows and dialog padding whenever the terminal viewport resizes."""
        self._sync_responsive_layout(event.size.width)

    def action_copy_details(self) -> None:
        """Copy full untruncated diagnostic payload via non-blocking OSC 52 + async OS fallback."""
        copy_to_clipboard_nonblocking(self.app, self.copy_payload)
        self.app.notify(self._tr("Copied full diagnostic details"), timeout=4.0)

    def action_close_modal(self) -> None:
        """Dismiss the diagnostic modal without mutating workflow state."""
        self.dismiss(None)

    @on(Button.Pressed)
    def _handle_button_pressed(self, event: Button.Pressed) -> None:
        """Dispatch copy, close, recovery, or member/inner-session jump clicks."""
        btn_id = event.button.id
        if btn_id == "pause-detail-copy":
            self.action_copy_details()
        elif btn_id == "pause-detail-recover":
            self.dismiss("recover")
        elif btn_id == "pause-detail-member":
            self.dismiss(
                f"member:{self.context.actor_member}" if self.context.actor_member else None
            )
        elif btn_id == "pause-detail-inner":
            self.dismiss(f"inner:{self.context.target.session_directory.name}")
        else:
            self.dismiss(None)
