# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-session pause and quota alert resolution, action-bar specs, and budget-extension recovery."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    normalize_harness_usage_map,
)
from forersi.config import UiLanguage, WorkflowConfig
from forersi.workflow_runtimes.quota_recovery import (
    effective_quota_auto_resume_enabled,
    read_saved_paused_at_epoch,
)
from forersi.workflow_runtimes.task import HarnessBudget, Task
from forersi.workflow_runtimes.task_state import (
    TaskBudgets,
    normalize_budget_harness_key,
    read_task_stop,
)
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from .i18n import COLOR_AMBER, COLOR_GREEN, COLOR_ROSE, PauseDiagnostic, summarize_pause_reason
from .subworkflow_sessions import InnerSessionSummary, file_stat_signature
from .team_snapshot import QuotaNoticeSnapshot

ACTIONABLE_PAUSE_KINDS: tuple[str, ...] = ("quota", "auth", "budget", "deadline", "fault")

__all__ = [
    "ACTIONABLE_PAUSE_KINDS",
    "PauseAlertResolution",
    "PauseAlertTarget",
    "build_pause_bar_spec",
    "extend_paused_session_budget",
    "format_global_alert_metadata",
    "resolve_pause_alert_targets",
    "resolve_sidebar_budget_attention",
    "sync_task_store_usage",
]


@dataclass(frozen=True, slots=True)
class PauseAlertTarget:
    """Actionable pause or quota-reset target resolved across outer and subordinate sessions."""

    session_directory: Path
    diagnostic: PauseDiagnostic
    is_delegated: bool
    auto_resume_enabled: bool = False


@dataclass(frozen=True, slots=True)
class PauseAlertResolution:
    """Unified pause targets for the active `Work progress` view, sidebar, and global alert bar."""

    active_bar_target: PauseAlertTarget | None
    global_alert_target: PauseAlertTarget | None
    child_target: PauseAlertTarget | None


@dataclass(frozen=True, slots=True)
class PauseBarSpec:
    """Widget-neutral visual and button specification for `#pause-bar`."""

    headline: str
    detail: str
    glyph: str
    accent_color: str
    primary_label: str
    autoresume_label: str | None
    settings_label: str | None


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
        root_diagnostic is not None and root_diagnostic.kind in ACTIONABLE_PAUSE_KINDS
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
        )
        if child_hit is not None
        else None
    )

    global_target: PauseAlertTarget | None = None
    if (
        not root_live
        and root_diagnostic is not None
        and root_diagnostic.kind in ACTIONABLE_PAUSE_KINDS
    ):
        global_target = PauseAlertTarget(
            root_directory,
            root_diagnostic,
            is_delegated=False,
            auto_resume_enabled=resolved_root_auto,
        )
    elif root_live and child_target is not None:
        global_target = child_target

    active_target: PauseAlertTarget | None = None
    if (
        not viewed_live
        and viewed_diagnostic is not None
        and viewed_diagnostic.kind in ACTIONABLE_PAUSE_KINDS
    ):
        active_target = PauseAlertTarget(
            viewed_directory,
            viewed_diagnostic,
            is_delegated=False,
            auto_resume_enabled=resolved_viewed_auto,
        )
    elif is_root_view:
        active_target = global_target
    elif (
        not root_live
        and root_diagnostic is not None
        and root_diagnostic.kind in ACTIONABLE_PAUSE_KINDS
    ):
        active_target = PauseAlertTarget(
            root_directory,
            root_diagnostic,
            is_delegated=True,
            auto_resume_enabled=resolved_root_auto,
        )

    return PauseAlertResolution(
        active_bar_target=active_target,
        global_alert_target=global_target,
        child_target=child_target,
    )


def build_pause_bar_spec(
    target: PauseAlertTarget,
    *,
    viewed_directory: Path,
    viewed_budgets: TaskBudgets,
    viewed_usage: SessionUsageSummary,
    language: UiLanguage,
) -> PauseBarSpec:
    """Build localized text, colors, and 1-click recovery labels for `#pause-bar`."""
    diagnostic = target.diagnostic
    is_chinese = language == "zh"
    is_fault = diagnostic.kind == "fault"
    is_ready = diagnostic.kind == "quota" and diagnostic.quota_reset_due
    accent_color = COLOR_ROSE if is_fault else (COLOR_GREEN if is_ready else COLOR_AMBER)
    glyph = "●" if is_ready else ("■" if diagnostic.kind in ("budget", "deadline") else "!")

    headline = " ".join((diagnostic.short_masthead or diagnostic.title).split())
    if target.is_delegated:
        separator = "：" if is_chinese else ": "
        target_label = WorkflowRunner.display_session_name(target.session_directory)
        headline = f"{target_label}{separator}{headline}"

    detail = ""
    clean_detail = " ".join(diagnostic.detail.split()) if diagnostic.detail else ""
    if is_fault and clean_detail and clean_detail not in headline:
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
        if target.session_directory.resolve() == viewed_directory.resolve():
            cost_exhausted, token_exhausted = compute_exhausted_budget_axes(
                budgets=viewed_budgets,
                usage=viewed_usage,
            )
        else:
            child_revision = Task(target.session_directory, auto_start_clock=False).current_task
            child_constraints = (
                child_revision.task_submission.constraints if child_revision is not None else None
            )
            cost_exhausted, token_exhausted = (
                (
                    child_constraints.cost_budget is not None
                    or child_constraints.token_budget is None,
                    child_constraints.token_budget is not None
                    and child_constraints.cost_budget is None,
                )
                if child_constraints is not None
                else (True, False)
            )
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
    return PauseBarSpec(
        headline=headline,
        detail=detail,
        glyph=glyph,
        accent_color=accent_color,
        primary_label=primary_label,
        autoresume_label=autoresume_label,
        settings_label=settings_label,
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
    from forersi.workflow_runtimes.oversight_spend import (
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
        cost_exhausted, token_exhausted = compute_exhausted_budget_axes(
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
    if any(not notice.active_fallbacks for notice in quota_notices):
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
    kind = (
        "quota_ready"
        if (diagnostic.kind == "quota" and diagnostic.quota_reset_due)
        else diagnostic.kind
    )
    headline = " ".join((diagnostic.short_masthead or diagnostic.title).split())
    if target.is_delegated:
        separator = "：" if language == "zh" else ": "
        target_label = WorkflowRunner.display_session_name(target.session_directory)
        headline = f"{target_label}{separator}{headline}"
    if len(headline) > 72:
        headline = f"{headline[:69]}..."
    return (kind, headline)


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
        paused_at = read_saved_paused_at_epoch(child_directory)
        if paused_at is None:
            workflow_signature = file_stat_signature(
                WorkflowRunner.runtime_directory(child_directory)
                / WorkflowConfig.SESSION_RECORD_NAME
            )
            if workflow_signature is not None:
                paused_at = workflow_signature[0] / 1_000_000_000.0
        child_auto_resume = effective_quota_auto_resume_enabled(
            child_directory,
            fallback_enabled=resolved_root_auto and child.managed,
        )
        diagnostic = summarize_pause_reason(
            state_value=raw_state or None,
            stop_reason=cast("str | None", child_workflow.get("stop_reason")),
            task_stop_cause=child_stop.cause if child_stop is not None else None,
            task_stop_reason=child_stop.reason if child_stop is not None else None,
            language=language,
            paused_at_epoch=paused_at,
            auto_resume_enabled=child_auto_resume,
            session_directory=child_directory,
        )
        if diagnostic is not None and diagnostic.kind in ACTIONABLE_PAUSE_KINDS:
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


def compute_exhausted_budget_axes(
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
