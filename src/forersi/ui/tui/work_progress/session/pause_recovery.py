# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-session pause and quota alert resolution, action-bar specs, and async recovery."""

from __future__ import annotations

import asyncio
import math
import os
import re
import shutil
import sys
from collections.abc import Mapping, Sequence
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

from forersi.agent_runtimes.usage.summary import SessionUsageSummary, normalize_harness_usage_map
from forersi.config import UiLanguage, WorkflowConfig
from forersi.ui.tui.work_progress import i18n as _i18n
from forersi.ui.tui.work_progress.panels import detail_widgets as _dw
from forersi.ui.tui.work_progress.session.subworkflows import (
    InnerSessionSummary,
    file_stat_signature,
    read_json_object,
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
from forersi.workflow_runtimes.handoffs import quota_recovery as _qr
from forersi.workflow_runtimes.monitoring import budget_pacing as _bp
from forersi.workflow_runtimes.monitoring.member_snapshot import read_preserved_pause_member_states
from forersi.workflow_runtimes.subworkflows import resolve_enclosing_parent_session_dir
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

OPERATOR_PAUSE_RECORD_NAME = "operator_pause.json"
_ACTIONABLE = ("quota", "auth", "budget", "deadline", "spend_pause", "fault")
_LOG_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3} [^|]+\|\s*([A-Z]+)\s*\|")
_ACTOR_BY_KIND = {"fault": "failed", "quota": "quota_exhausted", "auth": "auth_required"}

__all__ = [
    "OPERATOR_PAUSE_RECORD_NAME",
    "OperatorPauseState",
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
    "read_operator_pause_state",
    "render_overview_pause_card",
    "resolve_pause_alert_targets",
    "resolve_pause_detail_target",
    "resolve_sidebar_budget_attention",
    "sync_task_store_usage",
    "toggle_pause_alert_autoresume",
    "write_operator_pause_state",
]


@dataclass(frozen=True, slots=True)
class OperatorPauseState:
    pause_at_cost_usd: float | None = None
    armed_for_next_resume: bool = False
    triggered_spent_usd: float | None = None
    triggered_target_usd: float | None = None
    rev: int = 0

    @property
    def triggered_pause(self) -> tuple[float, float] | None:
        if self.triggered_spent_usd is not None and self.triggered_target_usd is not None:
            return (self.triggered_spent_usd, self.triggered_target_usd)
        return None


@dataclass(frozen=True, slots=True)
class PauseAlertTarget:
    session_directory: Path
    diagnostic: _i18n.PauseDiagnostic
    is_delegated: bool
    auto_resume_enabled: bool = False
    exhausted_budget_axes: tuple[bool, bool] = (True, False)
    display_name: str = ""


@dataclass(frozen=True, slots=True)
class PauseAlertResolution:
    active_bar_target: PauseAlertTarget | None
    global_alert_target: PauseAlertTarget | None
    child_target: PauseAlertTarget | None


@dataclass(frozen=True, slots=True)
class _PauseBarSpec:
    headline: str
    detail: str
    primary_label: str
    autoresume_label: str | None
    settings_label: str | None
    details_label: str | None = None


@dataclass(frozen=True, slots=True)
class _PauseDetailContext:
    target: PauseAlertTarget
    display_name: str
    actor_member: str | None
    log_path: Path | None
    log_excerpt: str


def _parse_usd(raw: object, *, allow_zero: bool = False) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    v = float(raw)
    return round(v, 6) if math.isfinite(v) and (v >= 0.0 if allow_zero else v > 0.0) else None


def read_operator_pause_state(session_directory: Path) -> OperatorPauseState:
    """Read operator pause state from the canonical user-state store (with legacy fallback)."""
    if (bp := _bp.read_operator_pause_state(session_directory)) is not None:
        return OperatorPauseState(
            pause_at_cost_usd=None if bp.triggered else bp.target_cost_usd,
            armed_for_next_resume=not bp.triggered,
            triggered_spent_usd=bp.triggered_at_cost_usd if bp.triggered else None,
            triggered_target_usd=bp.target_cost_usd if bp.triggered else None,
            rev=1,
        )
    raw = read_json_object(
        WorkflowRunner.runtime_directory(session_directory) / OPERATOR_PAUSE_RECORD_NAME
    )
    if not isinstance(raw, Mapping):
        return OperatorPauseState()
    pa = _parse_usd(raw.get("pause_at_cost_usd"))
    t_sp, t_tg = None, None
    if isinstance(rt := raw.get("triggered_pause"), Mapping):
        sp, tg = _parse_usd(rt.get("spent_usd"), allow_zero=True), _parse_usd(rt.get("target_usd"))
        if sp is not None and tg is not None:
            t_sp, t_tg = sp, tg
    rev = raw.get("rev")
    return OperatorPauseState(
        pa,
        bool(raw.get("armed_for_next_resume")) and pa is not None,
        t_sp,
        t_tg,
        max(0, int(rev)) if isinstance(rev, int) and not isinstance(rev, bool) else 0,
    )


def write_operator_pause_state(
    session_directory: Path,
    *,
    pause_at_cost_usd: float | None,
    armed_for_next_resume: bool = False,
    triggered_pause: tuple[float, float] | None = None,
    preserve_triggered: bool = False,
) -> OperatorPauseState:
    """Persist operator pause target to the canonical user-state `--pause-after-cost` store."""
    legacy_path = WorkflowRunner.runtime_directory(session_directory) / OPERATOR_PAUSE_RECORD_NAME
    with suppress(OSError):
        legacy_path.unlink(missing_ok=True)
    bp_path = _bp.operator_pause_state_path(session_directory)
    prev = read_operator_pause_state(session_directory)
    target = _parse_usd(pause_at_cost_usd)
    trig = (
        prev.triggered_pause
        if (preserve_triggered and triggered_pause is None)
        else triggered_pause
    )
    rev = prev.rev + 1
    if target is None:
        with suppress(OSError):
            bp_path.unlink(missing_ok=True)
        return OperatorPauseState(rev=rev)
    resolved = session_directory.resolve()
    spent = (
        _bp.resolve_effective_session_budget_and_usage(resolved).combined_usage.total.cost_usd
        if resolved.is_dir()
        else 0.0
    )
    if target > spent:
        armed = _bp.arm_operator_pause_after_cost(
            session_directory, target - spent, current_cost_usd=spent
        )
    else:
        armed = _bp.arm_operator_pause_after_cost(session_directory, target, current_cost_usd=0.0)
    return OperatorPauseState(
        armed.target_cost_usd,
        True,
        trig[0] if trig else None,
        trig[1] if trig else None,
        rev,
    )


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
    operator_pause_state: OperatorPauseState | None = None,
) -> _i18n.PauseDiagnostic | None:
    if not (ssh_disconnect_error and ssh_disconnect_error.strip()) and state_value in (
        None,
        "running",
        "unknown",
    ):
        return None
    paused_at = _qr.read_saved_paused_at_epoch(session_directory) if session_directory else None
    if paused_at is None and workflow_signature is not None:
        paused_at = workflow_signature[0] / 1_000_000_000.0
    compact = " ".join(
        ((task_stop.reason if task_stop else None) or stop_reason or "").split()
    ).strip()
    low = compact.lower()
    q_insp: tuple[float | None, bool] | None = None
    is_op = _qr.is_controlled_operator_stop_reason(compact)
    if (
        session_directory
        and paused_at
        and paused_at > 0.0
        and "per-harness budget reached" not in low
        and not is_op
        and any(kw in low for kw in _qr.ROLLING_QUOTA_KEYWORDS)
    ):
        _, det, sw = _qr.inspect_paused_session_quota_state(
            session_directory, stop_reason=compact, paused_at=paused_at
        )
        q_insp = (det, sw)
    spend: tuple[float, float] | None = None
    if task_stop is None and state_value in ("stopped", "paused") and (not compact or is_op):
        op = operator_pause_state or (
            read_operator_pause_state(session_directory)
            if session_directory
            else OperatorPauseState()
        )
        spend = op.triggered_pause
    return _i18n.summarize_pause_reason(
        state_value=state_value,
        stop_reason=stop_reason,
        task_stop_cause=task_stop.cause if task_stop else None,
        task_stop_reason=task_stop.reason if task_stop else None,
        task_stop_evidence=task_stop.evidence if task_stop else None,
        language=language,
        paused_at_epoch=paused_at,
        auto_resume_enabled=auto_resume_enabled,
        quota_inspection=q_insp,
        ssh_disconnect_error=ssh_disconnect_error,
        spend_checkpoint_pause=spend,
    )


def resolve_pause_alert_targets(
    *,
    viewed_directory: Path,
    root_directory: Path,
    is_root_view: bool,
    viewed_live: bool,
    root_live: bool,
    viewed_diagnostic: _i18n.PauseDiagnostic | None,
    root_diagnostic: _i18n.PauseDiagnostic | None,
    inner_sessions: Sequence[InnerSessionSummary],
    language: UiLanguage,
    viewed_auto_resume: bool | None = None,
    root_auto_resume: bool | None = None,
    viewed_budgets: TaskBudgets | None = None,
    viewed_usage: SessionUsageSummary | None = None,
) -> PauseAlertResolution:
    v_res = viewed_directory.resolve()
    r_auto = (
        _qr.effective_quota_auto_resume_enabled(root_directory)
        if root_auto_resume is None
        else root_auto_resume
    )
    v_auto = (
        viewed_auto_resume
        if viewed_auto_resume is not None
        else _qr.effective_quota_auto_resume_enabled(
            viewed_directory,
            fallback_enabled=r_auto
            and any(c.managed and c.directory.resolve() == v_res for c in inner_sessions),
        )
    )

    def _mk(
        tdir: Path, diag: _i18n.PauseDiagnostic, delegated: bool, auto: bool
    ) -> PauseAlertTarget:
        axes = (True, False)
        if diag.kind == "budget":
            if viewed_usage and viewed_budgets and tdir.resolve() == v_res:
                axes = _exhausted_axes(viewed_budgets, viewed_usage)
            elif rev := Task(tdir, auto_start_clock=False).current_task:
                c = rev.task_submission.constraints
                axes = (
                    c.cost_budget is not None or c.token_budget is None,
                    c.token_budget is not None and c.cost_budget is None,
                )
        name = WorkflowRunner.display_session_name(tdir) if delegated else tdir.name
        return PauseAlertTarget(tdir, diag, delegated, auto, axes, name)

    root_act = root_diagnostic is not None and root_diagnostic.kind in _ACTIONABLE
    ch = (
        _child_pause(root_directory, inner_sessions, language, r_auto)
        if (root_live or root_act)
        else None
    )
    child_tgt = _mk(ch[0], ch[1], True, ch[2]) if ch else None
    glob_tgt = (
        _mk(root_directory, root_diagnostic, False, r_auto)
        if (not root_live and root_act and root_diagnostic)
        else (child_tgt if root_live else None)
    )
    v_ent = (
        None
        if is_root_view
        else next((c for c in inner_sessions if c.directory.resolve() == v_res), None)
    )
    v_ok = is_root_view or (
        resolve_enclosing_parent_session_dir(v_res) is None
        and (v_ent.actionable if v_ent else True)
    )
    if v_ok and not viewed_live and viewed_diagnostic and viewed_diagnostic.kind in _ACTIONABLE:
        act_tgt: PauseAlertTarget | None = _mk(viewed_directory, viewed_diagnostic, False, v_auto)
    elif is_root_view:
        act_tgt = glob_tgt
    elif not root_live and root_act and root_diagnostic:
        act_tgt = _mk(root_directory, root_diagnostic, True, r_auto)
    else:
        act_tgt = None
    return PauseAlertResolution(act_tgt, glob_tgt, child_tgt)


def _headline(target: PauseAlertTarget, lang: UiLanguage) -> str:
    head = " ".join((target.diagnostic.short_masthead or target.diagnostic.title).split())
    if not target.is_delegated:
        return head
    return f"{target.display_name or target.session_directory.name}{'：' if lang == 'zh' else ': '}{head}"


def build_pause_bar_spec(target: PauseAlertTarget, *, language: UiLanguage) -> _PauseBarSpec:
    d, zh = target.diagnostic, language == "zh"
    head = _headline(target, language)
    cd = " ".join(d.detail.split()) if d.detail else ""
    detail = ""
    if d.kind == "fault" and cd and d.short_masthead == d.title and cd not in head:
        detail = f"  {cd}"
    elif d.kind == "quota" and d.reset_eta and d.reset_eta not in head:
        detail = f"  ({f'预计 {d.reset_eta} 后恢复' if zh else f'resets in {d.reset_eta}'})"
    if d.kind == "deadline":
        prim = "+2h 并恢复" if zh else "+2h & Resume"
    elif d.kind == "budget":
        ce, te = target.exhausted_budget_axes
        prim = f"{'+$80/+500M' if (ce and te) else ('+500M' if te else '+$80')} {'并恢复' if zh else '& Resume'}"
    elif d.kind == "auth":
        prim = "去登录 / 换号" if zh else "Sign in / Switch"
    else:
        prim = "▶ 恢复运行" if zh else "▶ Resume"
    auto = (
        f"{'✓' if target.auto_resume_enabled else '○'} {'自动续跑' if zh else 'Auto-resume'}"
        if d.kind == "quota"
        else None
    )
    sett = ("账号与预算" if zh else "Accounts & budgets") if d.kind != "auth" else None
    det = ("详情" if zh else "Details") if (d.has_more_detail or target.is_delegated) else None
    return _PauseBarSpec(head, detail, prim, auto, sett, det)


def _extend_budget_sync(
    tdir: Path, diag_kind: str, vdir: Path, vusage: SessionUsageSummary
) -> str | None:
    from forersi.workflow_runtimes.monitoring import budget_pacing as _bp

    tres = tdir.resolve()
    eff = _bp.resolve_effective_session_budget_and_usage(
        tres, own_usage=vusage if tres == vdir.resolve() else None
    )
    adir = eff.authoritative_session_directory
    store = Task(adir, auto_start_clock=False)
    rev = store.current_task
    if rev is None and adir != tres:
        adir, store = tres, Task(tres, auto_start_clock=False)
        rev = store.current_task
    if rev is None:
        return None
    cons, usage, step = (
        rev.task_submission.constraints,
        eff.combined_usage,
        _bp.DEFAULT_COMBINED_COST_BUDGET_USD,
    )
    if diag_kind == "deadline":
        new_t = round(
            max(cons.time_budget or 0.0, store.elapsed_seconds, eff.effective_elapsed_seconds)
            + 7200.0,
            1,
        )
        upd = cons.model_copy(update={"time_budget": new_t})
    else:
        tc, tt = usage.total.cost_usd, usage.total.total_tokens
        ce, te = _exhausted_axes(eff.budgets, usage)
        ups: dict[str, object] = {}
        if cons.cost_budget is not None and (tc >= cons.cost_budget or ce):
            ups["cost_budget"] = round(max(cons.cost_budget, tc) + step, 2)
        if cons.token_budget is not None and (tt >= cons.token_budget or te):
            ups["token_budget"] = max(cons.token_budget, tt) + 500_000_000
        nu = normalize_harness_usage_map(usage.by_harness)
        hb: dict[str, HarnessBudget] = {}
        mut = False
        for hk, sp in cons.normalized_harness_budgets().items():
            hu = nu.get(hk)
            uc, ut = (hu.cost_usd, hu.total_tokens) if hu else (0.0, 0)
            nc, nt = sp.cost_budget, sp.token_budget
            if nc is not None and uc >= nc:
                mut, nc = True, round(max(nc, uc) + step, 2)
            if nt is not None and ut >= nt:
                mut, nt = True, max(nt, ut) + 500_000_000
            hb[hk] = HarnessBudget(token_budget=nt, cost_budget=nc)
        if mut:
            ups["harness_budgets"] = hb
        if not ups:
            if cons.token_budget is not None and cons.cost_budget is None:
                ups["token_budget"] = max(cons.token_budget, tt) + 500_000_000
            else:
                ups["cost_budget"] = round(max(cons.cost_budget or 0.0, tc) + step, 2)
        upd = cons.model_copy(update=ups)
    sync_task_store_usage(store, usage)
    try:
        store.publish_task(
            rev.task_submission.model_copy(update={"constraints": upd}), allow_clear_stop=True
        )
    except ValueError as err:
        return str(err)
    for idir in eff.managed_inner_directories:
        if idir != adir and idir.is_dir():
            itask = Task(idir, auto_start_clock=False)
            if itask.recorded_stop and itask.recorded_stop.is_budget_limit:
                itask.clear_stop()
    return None


async def extend_paused_session_budget(
    target_directory: Path,
    *,
    diagnostic_kind: str,
    viewed_directory: Path,
    viewed_usage: SessionUsageSummary,
) -> str | None:
    return await asyncio.to_thread(
        _extend_budget_sync, target_directory, diagnostic_kind, viewed_directory, viewed_usage
    )


def resolve_sidebar_budget_attention(
    *,
    root_diag: _i18n.PauseDiagnostic | None,
    child_diag: _i18n.PauseDiagnostic | None,
    quota_notices: Sequence[QuotaNoticeSnapshot],
    oauth_pools: Sequence[OAuthPoolSummarySnapshot] = (),
) -> str:
    for d in (root_diag, child_diag):
        if d is None:
            continue
        if d.kind == "auth":
            return "auth"
        if d.kind == "quota":
            return "ready" if d.quota_reset_due else "action"
        if d.kind in ("budget", "deadline"):
            return "action"
    for n in quota_notices:
        if n.active_fallbacks:
            continue
        b = _i18n.display_harness_badge(n.harness)
        p = next(
            (
                x
                for x in oauth_pools
                if x.harness == n.harness or _i18n.display_harness_badge(x.harness) == b
            ),
            None,
        )
        if p is None or p.enabled_count < 2 or p.has_starved_family or n.whole_harness:
            return "action"
    return (
        "action" if any(p.enabled_count >= 2 and p.has_starved_family for p in oauth_pools) else ""
    )


def format_global_alert_metadata(
    target: PauseAlertTarget | None, *, language: UiLanguage
) -> tuple[str, str]:
    if target is None or target.diagnostic.kind == "spend_pause":
        return ("", "")
    d = target.diagnostic
    kind = "quota_ready" if (d.kind == "quota" and d.quota_reset_due) else d.kind
    head = _headline(target, language)
    return (kind, head if len(head) <= 72 else f"{head[:69]}...")


def _child_pause(
    root_dir: Path, inners: Sequence[InnerSessionSummary], lang: UiLanguage, root_auto: bool
) -> tuple[Path, _i18n.PauseDiagnostic, bool] | None:
    sub_r = (root_dir / WorkflowConfig.SUBWORKFLOWS_DIR_NAME).resolve()
    for ch in inners:
        if (
            not ch.actionable
            or ch.live
            or ch.state not in ("stopped", "paused", "failed", "interrupted")
        ):
            continue
        cdir = ch.directory.resolve()
        if cdir.parent == sub_r:
            continue
        cwf = WorkflowRunner.read_workflow_session(cdir) or {}
        cauto = _qr.effective_quota_auto_resume_enabled(
            cdir, fallback_enabled=root_auto and ch.managed
        )
        sig = file_stat_signature(
            WorkflowRunner.runtime_directory(cdir) / WorkflowConfig.SESSION_RECORD_NAME
        )
        diag = diagnose_session_pause(
            cdir,
            state_value=str(cwf.get("state") or ch.state or "") or None,
            stop_reason=cast("str | None", cwf.get("stop_reason")),
            task_stop=read_task_stop(cdir),
            workflow_signature=sig,
            language=lang,
            auto_resume_enabled=cauto,
        )
        if diag and diag.kind in _ACTIONABLE:
            return (cdir, diag, cauto)
    return None


def sync_task_store_usage(task_store: Task, usage: SessionUsageSummary) -> None:
    t = usage.total
    task_store.sync_usage(
        total_tokens=t.total_tokens,
        cost_usd=t.cost_usd,
        by_harness=usage.by_harness,
        priced_tokens=t.priced_tokens,
        unpriced_tokens=t.unpriced_tokens,
    )


def _exhausted_axes(budgets: TaskBudgets, usage: SessionUsageSummary) -> tuple[bool, bool]:
    ce = budgets.cost_budget is not None and usage.total.cost_usd >= budgets.cost_budget
    te = budgets.token_budget is not None and usage.total.total_tokens >= budgets.token_budget
    nu = normalize_harness_usage_map(usage.by_harness)
    for rk, cap in budgets.harness_budgets.items():
        hu = nu.get(normalize_budget_harness_key(rk))
        ce = ce or (cap.cost_budget is not None and (hu.cost_usd if hu else 0.0) >= cap.cost_budget)
        te = te or (
            cap.token_budget is not None and (hu.total_tokens if hu else 0) >= cap.token_budget
        )
    if not ce and not te:
        return (
            (False, True)
            if (budgets.token_budget is not None and budgets.cost_budget is None)
            else (True, False)
        )
    return (ce, te)


def resolve_pause_detail_target(
    resolution: PauseAlertResolution,
    *,
    viewed_directory: Path,
    viewed_diagnostic: _i18n.PauseDiagnostic | None,
    viewed_auto_resume: bool,
) -> PauseAlertTarget | None:
    if resolution.active_bar_target is not None:
        return resolution.active_bar_target
    if resolution.global_alert_target is not None:
        return resolution.global_alert_target
    if viewed_diagnostic is not None:
        return PauseAlertTarget(
            viewed_directory,
            viewed_diagnostic,
            False,
            viewed_auto_resume,
            display_name=viewed_directory.name,
        )
    return None


async def build_pause_detail_modal(
    target: PauseAlertTarget, *, language: UiLanguage, actionable: bool
) -> PauseDetailModal:
    spec = build_pause_bar_spec(target, language=language)
    prim = spec.primary_label if (target.diagnostic.kind in _ACTIONABLE and actionable) else None
    ctx = await asyncio.to_thread(_load_detail_ctx, target)
    return PauseDetailModal(ctx, primary_label=prim, language=language)


def build_pause_detail_copy_text(target: PauseAlertTarget, language: UiLanguage) -> str:
    return _format_copy_text(_load_detail_ctx(target), language)


async def toggle_pause_alert_autoresume(
    resolution: PauseAlertResolution, *, viewed_directory: Path, viewed_auto_resume: bool
) -> tuple[Path, bool, PauseAlertResolution]:
    tgt = resolution.active_bar_target
    tdir = (tgt.session_directory if tgt else viewed_directory).resolve()
    enabled = not (tgt.auto_resume_enabled if tgt else viewed_auto_resume)
    await asyncio.to_thread(_qr.set_quota_auto_resume_enabled, tdir, enabled)
    if tgt is None:
        return (tdir, enabled, resolution)
    upd = replace(tgt, auto_resume_enabled=enabled)
    sw = lambda c: upd if (c is not None and c.session_directory.resolve() == tdir) else c  # noqa: E731
    return (
        tdir,
        enabled,
        PauseAlertResolution(upd, sw(resolution.global_alert_target), sw(resolution.child_target)),
    )


def _load_detail_ctx(target: PauseAlertTarget) -> _PauseDetailContext:
    sdir, diag = target.session_directory.resolve(), target.diagnostic
    actor = diag.actor_member
    if not actor and (want := _ACTOR_BY_KIND.get(diag.kind)):
        saved = read_preserved_pause_member_states(WorkflowRunner.runtime_directory(sdir))
        actor = next((f"{wg}/{ag}" for (wg, ag), st in saved.items() if st == want), None)
    lc = WorkflowRunner.host_log_path(sdir)
    lp = lc if lc.is_file() else None
    ex = _extract_log_error(lc, diag.full_detail) if (lp and diag.kind == "fault") else ""
    return _PauseDetailContext(
        target, target.display_name or WorkflowRunner.display_session_name(sdir), actor, lp, ex
    )


class _ActionPillFlow:
    def __init__(self, pills: Sequence[Text], *, indent: str = "  ") -> None:
        self.pills, self.indent = tuple(pills), indent

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        max_w, ind_w = max(16, options.max_width), _dw.display_cell_len(self.indent)
        rows, cur, cw, has_p = [], Text(self.indent, no_wrap=True), ind_w, False
        for pill in self.pills:
            pw, gap = _dw.display_cell_len(pill.plain), 2 if has_p else 0
            if has_p and cw + gap + pw > max_w:
                rows.append(cur)
                cur, cw, has_p, gap = Text(self.indent, no_wrap=True), ind_w, False, 0
            if gap:
                cur.append("  ")
            cur.append_text(pill)
            cw, has_p = cw + gap + pw, True
        if has_p:
            rows.append(cur)
        for row in rows:
            yield from console.render(row, options)
            yield Segment.line()


def _extract_log_error(
    log_path: Path, shown: str, max_bytes: int = 131_072, max_lines: int = 80
) -> str:
    try:
        with log_path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            start = max(0, fh.tell() - max_bytes)
            fh.seek(start)
            raw = fh.read()
    except OSError:
        return ""
    if start > 0 and (nl := raw.find(b"\n")) >= 0:
        raw = raw[nl + 1 :]
    recs: list[tuple[str, list[str]]] = []
    for ln in raw.decode("utf-8", errors="replace").splitlines():
        c = ln.rstrip("\r\n")
        if m := _LOG_RE.match(c):
            recs.append((m.group(1), [c]))
        elif not recs or (
            c.startswith(
                (
                    "Traceback (most recent call last):",
                    "  + Exception Group Traceback",
                    "ERROR",
                    "CRITICAL",
                )
            )
            and recs[-1][0] not in ("ERROR", "CRITICAL")
        ):
            recs.append(
                (
                    "ERROR"
                    if c.startswith(("Traceback", "  + Exception", "ERROR", "CRITICAL"))
                    else "CONT",
                    [c],
                )
            )
        else:
            recs[-1][1].append(c)
    last_i = next(
        (i for i in range(len(recs) - 1, -1, -1) if recs[i][0] in ("ERROR", "CRITICAL")), None
    )
    if last_i is None:
        return ""
    chosen = list(recs[last_i][1])
    if not any("Traceback" in s for s in chosen):
        for i in range(last_i - 1, max(-1, last_i - 4), -1):
            if recs[i][0] in ("ERROR", "CRITICAL") and any("Traceback" in s for s in recs[i][1]):
                chosen = [*recs[i][1], *chosen]
                break
    while chosen and not chosen[0].strip():
        chosen.pop(0)
    while chosen and not chosen[-1].strip():
        chosen.pop()
    if len(chosen) > max_lines:
        h = min(16, max(4, max_lines // 5))
        t = max(16, max_lines - h)
        chosen = [
            *chosen[:h],
            f"  ... ({len(chosen) - h - t} middle lines omitted; see workflow.log) ...",
            *chosen[-t:],
        ]
    ex = "\n".join(chosen).strip()
    return "" if (not ex or (shown and ex in shown)) else ex


def _render_diag_lines(
    diag: _i18n.PauseDiagnostic, *, indent: str = "", keep_blank: bool = True
) -> list[RenderableType]:
    accent, out = diag.accent_color, []
    for i, ln in enumerate((diag.full_detail or diag.detail or diag.title).strip().splitlines()):
        if not ln.strip():
            if keep_blank:
                out.append(Text(""))
            continue
        st = _dw.ProseText(ln)
        if ln.lstrip().startswith("[") and "/" in ln[:10]:
            st.stylize(f"bold {accent}", 0, min(len(ln), ln.find("]") + 1))
        elif i == 0:
            st.stylize(f"bold {accent}" if indent else ("bold" if diag.kind == "fault" else ""))
        out.append(_dw.MaxWidthBlock(st, max_width=_dw.PROSE_MAX_WIDTH, indent=indent))
    return out


def render_overview_pause_card(
    details: object, diagnostic: _i18n.PauseDiagnostic
) -> list[RenderableType]:
    det = cast("Any", details)
    app, accent, is_f = det.app, diagnostic.accent_color, diagnostic.kind == "fault"
    head, expanded = det.collapsible_section_heading(
        app.tr("Pause & fault diagnostics"),
        section_key="overview:pause_diag",
        subtitle=diagnostic.title,
    )
    if not expanded:
        return [head]
    blocks: list[RenderableType] = [head]
    body = (diagnostic.full_detail or diagnostic.detail).strip()
    is_long = (
        len([s for s in body.splitlines() if s.strip()]) > 2 or _dw.display_cell_len(body) > 168
    )
    show = (not is_long) or det.is_section_expanded("overview:pause_diag_full", default=is_f)
    if show:
        blocks.extend(_render_diag_lines(diagnostic, indent="  ", keep_blank=False))
    else:
        snip, _ = _dw.summarize_lead_text(" ".join(body.split()), 176)
        blocks.append(
            _dw.MaxWidthBlock(
                _dw.ProseText(snip, style=accent if is_f else ""),
                max_width=_dw.PROSE_MAX_WIDTH,
                indent="  ",
            )
        )
    acts = []
    if is_long:
        acts.append(
            _dw.format_inline_disclosure_button(
                expanded=show,
                expand_label=app.tr("Expand"),
                collapse_label=app.tr("Collapse"),
                action=f"app.toggle_section('overview:pause_diag_full', {is_f!r})",
                color=accent,
            )
        )
    acts.extend(
        (
            _dw.format_action_button(app.tr("Details [d]"), action="app.open_pause_details"),
            _dw.format_action_button(app.tr("Copy details"), action="app.copy_pause_details"),
        )
    )
    if diagnostic.actor_member and "/" in diagnostic.actor_member:
        wg, ag = diagnostic.actor_member.split("/", 1)
        acts.append(
            _dw.format_action_button(
                app.tr("Open {member} →").format(member=ag),
                action=f"app.activate_team_member({wg!r}, {ag!r})",
                color=_i18n.COLOR_SKY,
            )
        )
    blocks.append(_ActionPillFlow(acts, indent="  "))
    return blocks


async def _copy_os_clipboard(payload: str) -> None:
    if not payload or os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return
    cands = (
        (("pbcopy",),)
        if sys.platform == "darwin"
        else (
            (("clip.exe",),)
            if os.name == "nt"
            else (
                ("wl-copy",),
                ("xclip", "-selection", "clipboard"),
                ("xsel", "--clipboard", "--input"),
            )
        )
    )
    data = payload.encode("utf-8", errors="replace")
    for argv in cands:
        if not shutil.which(argv[0]):
            continue
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(proc.communicate(data), timeout=1.5)
            if proc.returncode == 0:
                return
        except (OSError, TimeoutError):
            if proc and proc.returncode is None:
                with suppress(OSError, ProcessLookupError):
                    proc.kill()
                with suppress(OSError):
                    await proc.wait()


def copy_to_clipboard_nonblocking(app: Any, payload: str) -> None:
    app.copy_to_clipboard(payload)
    if callable(spawn := getattr(app, "_spawn_background_task", None)):
        spawn(_copy_os_clipboard(payload))


def _format_copy_text(ctx: _PauseDetailContext, lang: UiLanguage) -> str:
    d, tr = ctx.target.diagnostic, lambda k: _i18n.translate(k, lang)
    lines = [d.title]
    if ctx.target.is_delegated:
        lines.append(f"{tr('Inner session')}: {ctx.display_name} ({ctx.target.session_directory})")
    if ctx.actor_member:
        lines.append(f"{tr('Associated member')}: {ctx.actor_member}")
    if ctx.log_path:
        lines.append(f"{tr('Workflow log')}: {ctx.log_path}")
    if body := (d.full_detail or d.detail).strip():
        lines.extend(("", body))
    if ctx.log_excerpt:
        lines.extend(("", f"--- {tr('Recent workflow.log error excerpt')} ---", ctx.log_excerpt))
    return "\n".join(lines).strip()


class PauseDetailModal(ModalScreen[str | None]):
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape,q,d", "close_modal", show=False),
        Binding("c", "copy_details", show=False),
    ]
    CSS = """
    PauseDetailModal {
        align: center middle; background: $background 78%;
        #pause-detail-dialog { width: 92; max-width: 96%; height: 78%; max-height: 26; background: $background; color: $text; border: round #64748b; padding: 1 2; }
        #pause-detail-dialog.-narrow { max-width: 98%; padding: 0 1; }
        #pause-detail-title { width: 1fr; height: auto; text-style: bold; margin-bottom: 1; }
        #pause-detail-dialog.-narrow #pause-detail-title { margin-bottom: 0; }
        #pause-detail-scroll { width: 1fr; height: 1fr; margin-bottom: 1; }
        #pause-detail-actions { layout: horizontal; width: 1fr; height: 1; align-horizontal: right; }
        #pause-detail-actions.-stacked { layout: vertical; height: auto; }
        .pause-detail-action-row { width: auto; height: 1; align-horizontal: right; }
        #pause-detail-actions.-stacked > .pause-detail-action-row { width: 1fr; }
        #pause-detail-actions.-stacked > #pause-detail-actions-top { margin-bottom: 1; }
        .pause-detail-action-row > Button { height: 1; min-height: 1; width: auto; min-width: 0; margin-left: 1; padding: 0; border: none !important; tint: transparent; text-style: bold !important; }
        #pause-detail-recover { background: #2563eb !important; color: #ffffff !important; }
        #pause-detail-recover:hover, #pause-detail-recover:focus { background: #1d4ed8 !important; color: #ffffff !important; }
        .pause-detail-btn { background: $background !important; color: #2f6fed !important; }
        #pause-detail-member, #pause-detail-inner { color: #0891b2 !important; }
        #pause-detail-close { color: $text-muted !important; }
        .pause-detail-btn:hover, .pause-detail-btn:focus { background: $background !important; color: #60a5fa !important; }
        #pause-detail-close:hover, #pause-detail-close:focus { background: $background !important; color: $text !important; }
    }
    """

    def __init__(
        self, context: _PauseDetailContext, *, primary_label: str | None, language: UiLanguage
    ) -> None:
        super().__init__()
        self.context, self.primary_label, self.language = context, primary_label, language
        self.copy_payload = _format_copy_text(context, language)

    def _tr(self, key: str) -> str:
        return _i18n.translate(key, self.language)

    def _build_body(self) -> RenderableType:
        ctx = self.context
        meta = [
            *(
                [(self._tr("Inner session"), ctx.display_name, f"bold {_i18n.COLOR_SKY}")]
                if ctx.target.is_delegated
                else []
            ),
            *(
                [(self._tr("Associated member"), ctx.actor_member, f"bold {_i18n.COLOR_BLUE}")]
                if ctx.actor_member
                else []
            ),
            *([(self._tr("Workflow log"), str(ctx.log_path), "dim")] if ctx.log_path else []),
        ]
        blocks: list[RenderableType] = [
            Text.assemble((f"{k}: ", "dim"), (v, s)) for k, v, s in meta
        ]
        if meta:
            blocks.append(Text(""))
        blocks.extend(_render_diag_lines(ctx.target.diagnostic))
        if ctx.log_excerpt:
            blocks.extend(
                (Text(""), Text(self._tr("Recent workflow.log error excerpt"), style="bold dim"))
            )
            blocks.extend(
                _dw.MaxWidthBlock(Text(f"  {ln}", style="dim"), max_width=_dw.PROSE_MAX_WIDTH)
                for ln in ctx.log_excerpt.splitlines()
            )
        return Group(*blocks)

    def compose(self) -> ComposeResult:
        ctx, d = self.context, self.context.target.diagnostic
        hdr = Text.assemble((f"{d.glyph} {d.title}", f"bold {d.accent_color}"))
        if ctx.target.is_delegated:
            hdr.append(f"  ({ctx.display_name})", style=_i18n.COLOR_SKY)

        def _btn(lbl: str, bid: str, prim: bool = False) -> Button:
            w = Button(Text(f"[{lbl.strip()}]"), id=bid, classes="" if prim else "pause-detail-btn")
            w.can_focus = False
            return w

        util: list[Button] = []
        if ctx.target.is_delegated:
            b = _btn(self._tr("Open inner session →"), "pause-detail-inner")
            b.tooltip = ctx.target.session_directory.name
            util.append(b)
        elif ctx.actor_member:
            util.append(
                _btn(
                    self._tr("Open {member} →").format(member=ctx.actor_member.rsplit("/", 1)[-1]),
                    "pause-detail-member",
                )
            )
        util.append(_btn(self._tr("Copy [c]"), "pause-detail-copy"))
        prim = [_btn(self._tr("Close [Esc]"), "pause-detail-close")]
        if self.primary_label:
            prim.append(_btn(self.primary_label, "pause-detail-recover", True))
        self._has_utility_buttons = bool(util)
        dlg = Vertical(id="pause-detail-dialog")
        dlg.styles.border = ("round", d.accent_color)
        with dlg:
            yield Static(hdr, id="pause-detail-title", markup=False)
            sc = VerticalScroll(id="pause-detail-scroll")
            sc.can_focus = True
            with sc:
                yield _dw.SelectableBody(id="pause-detail-body")
            with Vertical(id="pause-detail-actions"):
                if util:
                    with Horizontal(
                        id="pause-detail-actions-top", classes="pause-detail-action-row"
                    ):
                        yield from util
                with Horizontal(
                    id="pause-detail-actions-bottom", classes="pause-detail-action-row"
                ):
                    yield from prim

    def _sync_layout(self, w: int) -> None:
        if w > 0:
            self.query_one("#pause-detail-dialog", Vertical).set_class(w < 56, "-narrow")
            self.query_one("#pause-detail-actions", Vertical).set_class(
                self._has_utility_buttons and w < 76, "-stacked"
            )

    def on_mount(self) -> None:
        self._sync_layout(self.app.size.width)
        self.query_one("#pause-detail-body", _dw.SelectableBody).set_renderable(self._build_body())
        self.query_one("#pause-detail-scroll", VerticalScroll).focus()

    def on_resize(self, event: events.Resize) -> None:
        self._sync_layout(event.size.width)

    def action_copy_details(self) -> None:
        copy_to_clipboard_nonblocking(self.app, self.copy_payload)
        self.app.notify(self._tr("Copied full diagnostic details"), timeout=4.0)

    def action_close_modal(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed)
    def _handle_button(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "pause-detail-copy":
            self.action_copy_details()
        else:
            res = {
                "pause-detail-recover": "recover",
                "pause-detail-member": f"member:{self.context.actor_member}"
                if self.context.actor_member
                else None,
                "pause-detail-inner": f"inner:{self.context.target.session_directory.name}",
            }.get(bid or "")
            self.dismiss(res)
