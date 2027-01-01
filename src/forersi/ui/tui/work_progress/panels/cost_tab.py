# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-wide `Cost & usage` tab renderer unified on `panels/tables.py` with zero sync disk I/O."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from rich.console import Group, RenderableType
from rich.text import Text

from forersi.agent_runtimes.usage.store import localize_role_noun
from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    TokenUsage,
    format_model_rate,
    format_token_count,
    format_usd,
    normalize_harness_usage_map,
    resolve_model_pricing,
    session_overhead_usage,
)
from forersi.reporting import format_improvement_percent
from forersi.reporting.task_report import summarize_session_yield
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_ROSE,
    COLOR_SKY,
    collect_session_account_peer_labels,
    compact_author_badge,
    display_harness_badge,
    format_compact_account_handle,
    is_multi_account_session,
    localize_workgroup_name,
    resolve_member_account_label,
)
from forersi.ui.tui.work_progress.panels.detail_widgets import (
    PROSE_MAX_WIDTH,
    TABLE_MAX_WIDTH,
    MaxWidthBlock,
    ProseText,
    display_cell_len,
    format_action_button,
)
from forersi.ui.tui.work_progress.panels.overview_tab import append_host_telemetry_spans
from forersi.ui.tui.work_progress.panels.tables import (
    ColumnSpec,
    render_aligned_table,
    render_two_line_rows,
)
from forersi.ui.tui.work_progress.session.resource_status import ResourceTelemetrySnapshot
from forersi.ui.tui.work_progress.session.team_snapshot import (
    OAuthPoolSummarySnapshot,
    format_oauth_pool_family_counts,
)
from forersi.workflow_runtimes.exploration_pool import format_minute_duration, format_seconds
from forersi.workflow_runtimes.exploration_pool.task_state import TaskBudgets
from forersi.workflow_runtimes.types import BASELINE_ID

if TYPE_CHECKING:
    from forersi.config import UiLanguage
    from forersi.ui.tui.work_progress.panels.details import ProgressDetails

__all__ = ["render_cost_view"]

_EIGHTHS = ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉")
_INDENT = "  "


def _t(text: str, style: str = "") -> Text:
    return Text(text, style=style, no_wrap=True)


def _col(
    hdr: str, right: bool = False, flex: bool = False, min_w: int = 1, hs: str = "bold dim"
) -> ColumnSpec:
    return ColumnSpec(
        hdr, justify=("right" if right else "left"), flex=flex, min_width=min_w, header_style=hs
    )


def _col_w(cs: ColumnSpec, cells: Sequence[Text]) -> int:
    return max(display_cell_len(str(cs.header)), *(c.cell_len for c in cells), 1)


def _pill(label: str, val: str, style: str = "", tail: str = "") -> Text:
    out = _t(f"{label}  ", "dim")
    out.append(val, style=style)
    if tail:
        out.append(tail, style="dim")
    return out


def _effective_budget_view(
    app: object,
    summary: SessionUsageSummary,
    budgets: TaskBudgets,
) -> tuple[TaskBudgets, SessionUsageSummary, float | None]:
    eff = getattr(getattr(app, "read_model", None), "effective_budget", None)
    if eff is not None and getattr(eff, "is_coupled", False):
        return eff.budgets, eff.combined_usage, eff.effective_elapsed_seconds
    return budgets, summary, summary.active_seconds


def render_cost_view(details: ProgressDetails, summary: SessionUsageSummary) -> RenderableType:
    """Render KPI pills (including `--pause-after-cost`), host/slot telemetry, and usage tables."""
    app, tr = details.app, details.app.tr
    budgets, kpi_summary, eff_elapsed = _effective_budget_view(app, summary, app.task_budgets)
    res: ResourceTelemetrySnapshot = (
        getattr(app, "resource_telemetry", None) or ResourceTelemetrySnapshot()
    )
    pause_cost: float | None = getattr(app, "pause_at_cost_usd", None)
    if (
        summary.is_empty
        and kpi_summary.is_empty
        and not budgets.has_any
        and pause_cost is None
        and not res.configured_count
        and not res.host.has_telemetry
    ):
        return Text(tr("No token or experiment usage recorded yet"), style="dim")

    aw, tot = details.available_content_width(), summary.total
    parts: list[RenderableType] = _build_kpi_rows(
        details,
        summary,
        pause_cost,
        min(TABLE_MAX_WIDTH, aw),
        budgets=budgets,
        budget_usage=kpi_summary,
        effective_elapsed_seconds=eff_elapsed,
    )
    if eff_rows := _build_efficiency_yield_rows(details, summary, min(TABLE_MAX_WIDTH, aw)):
        parts.extend(eff_rows)

    if res.configured_count > 0 or res.host.has_telemetry:
        sub = (
            res.source_session_name
            if res.is_delegated_inner
            else (str(res.configured_count) if res.configured_count else "")
        )
        title = tr(
            "Compute & remote resources"
            if res.host.remote_ssh_target
            else "Compute & local resources"
        )
        hd, exp = details.collapsible_section_heading(
            title, section_key="cost:resources", subtitle=sub
        )
        parts.extend((Text(""), hd))
        if exp:
            parts.extend(_render_compute_section(details, res, aw))

    norm_by_harness = normalize_harness_usage_map(kpi_summary.by_harness)
    h_keys = list(dict.fromkeys([*norm_by_harness, *budgets.harness_budgets]))
    if h_keys:
        hd, exp = details.collapsible_section_heading(
            tr("By harness & budget"), section_key="cost:by_harness", subtitle=str(len(h_keys))
        )
        parts.extend((Text(""), hd))
        if exp:
            parts.append(
                _build_harness_table(
                    details,
                    norm_by_harness,
                    h_keys,
                    aw,
                    budgets=budgets,
                )
            )

    if summary.unpriced_models:
        msg = tr("{models} (set rates in ~/.config/forersi/pricing.toml)").format(
            models=", ".join(summary.unpriced_models)
        )
        ul = ProseText()
        ul.append(f"{tr('Unpriced models')}  ", style=COLOR_AMBER)
        ul.append(msg, style="dim")
        parts.extend(
            (Text(""), MaxWidthBlock(ul, max_width=min(PROSE_MAX_WIDTH, aw), indent=_INDENT))
        )

    if summary.by_role:
        hd, exp = details.collapsible_section_heading(
            tr("By role"), section_key="cost:by_role", subtitle=str(len(summary.by_role))
        )
        parts.extend((Text(""), hd))
        if exp:
            rows = [(localize_role_noun(r, app.language), u) for r, u in summary.by_role.items()]
            parts.append(_render_usage_table(details, tr("Role"), rows, tot, aw)[0])

    if summary.by_model:
        m_rows = list(summary.by_model.items())
        exp = details.is_section_expanded("cost:by_model", default=True)
        body, rates = (
            _render_usage_table(details, tr("Model"), m_rows, tot, aw, show_rates=True)
            if exp
            else (None, False)
        )
        sub = (
            f"{len(m_rows)}  {tr('($/1M: in/cache/out, ↑ tiered)')}" if rates else str(len(m_rows))
        )
        parts.extend(
            (
                Text(""),
                details.collapsible_section_heading(
                    tr("By model"), section_key="cost:by_model", subtitle=sub
                )[0],
            )
        )
        if body is not None:
            parts.append(body)

    if summary.by_node:
        parts.extend((Text(""), *_render_nodes_section(details, summary, aw)))

    if summary.members:
        parts.extend((Text(""), *_render_members_section(details, summary, aw)))

    return Group(*parts)


def _build_kpi_rows(
    details: ProgressDetails,
    summary: SessionUsageSummary,
    pause_cost: float | None,
    max_w: int,
    *,
    budgets: TaskBudgets | None = None,
    budget_usage: SessionUsageSummary | None = None,
    effective_elapsed_seconds: float | None = None,
) -> list[RenderableType]:
    app, tr = details.app, details.app.tr
    eff_budgets = budgets if budgets is not None else app.task_budgets
    eff_usage = budget_usage if budget_usage is not None else summary
    tot = eff_usage.total
    act_s = (
        float(effective_elapsed_seconds)
        if effective_elapsed_seconds is not None
        else float(eff_usage.active_seconds or summary.active_seconds or 0.0)
    )
    has_unpriced = bool(summary.unpriced_models or eff_usage.unpriced_models)
    pills: list[Text] = []
    if (
        tot.total_tokens > 0
        or eff_budgets.cost_budget is not None
        or eff_budgets.token_budget is not None
        or pause_cost is not None
    ):
        if tot.has_cost or eff_budgets.cost_budget is not None:
            val = format_usd(tot.cost_usd, partial=has_unpriced)
            tail = (
                f" / {format_usd(eff_budgets.cost_budget)}"
                if eff_budgets.cost_budget is not None
                else f" / {tr('Unlimited')}"
            )
            cost_exhausted = (
                eff_budgets.cost_budget is not None and tot.cost_usd >= eff_budgets.cost_budget
            )
            cost_warning = (
                not cost_exhausted
                and eff_budgets.cost_budget is not None
                and eff_budgets.cost_budget > 0.0
                and tot.cost_usd >= 0.9 * eff_budgets.cost_budget
            )
            c_style = (
                f"bold {COLOR_ROSE}"
                if cost_exhausted
                else (f"bold {COLOR_AMBER}" if cost_warning else f"bold {COLOR_GREEN}")
            )
            pills.append(_pill(tr("Estimated cost"), val, c_style, tail))
        else:
            pills.append(_pill(tr("Estimated cost"), tr("Unpriced"), f"bold {COLOR_AMBER}"))
        if pause_cost is not None:
            eff_spent = getattr(app, "pause_effective_spent_usd", None)
            spent_val = eff_spent if eff_spent is not None else tot.cost_usd
            rem = max(0.0, pause_cost - spent_val)
            seg = getattr(app, "pause_segment_usd", None)
            if isinstance(seg, tuple) and len(seg) == 2 and seg[1] > 0.0:
                seg_cap = format_usd(seg[1])
                if seg_cap.endswith(".00"):
                    seg_cap = seg_cap[:-3]
                p_val = f"{format_usd(seg[0])} / {seg_cap}"
            else:
                p_val = format_usd(pause_cost)
            pills.append(
                _pill(
                    tr("Pause after cost"),
                    p_val,
                    f"bold {COLOR_AMBER}",
                    f" ({tr('rem')} {format_usd(rem)})",
                )
            )
        tail = (
            f" / {format_token_count(eff_budgets.token_budget)}"
            if eff_budgets.token_budget is not None
            else ""
        )
        if tot.turns > 0:
            tail += f" ({tr('{turns} calls').format(turns=f'{tot.turns:,}')})"
        tok_exhausted = (
            eff_budgets.token_budget is not None and tot.total_tokens >= eff_budgets.token_budget
        )
        tok_warning = (
            not tok_exhausted
            and eff_budgets.token_budget is not None
            and eff_budgets.token_budget > 0
            and tot.total_tokens >= 0.9 * eff_budgets.token_budget
        )
        t_style = (
            f"bold {COLOR_ROSE}"
            if tok_exhausted
            else (f"bold {COLOR_AMBER}" if tok_warning else "bold")
        )
        pills.append(_pill(tr("Total tokens"), format_token_count(tot.total_tokens), t_style, tail))
        if tot.cache_hit_rate is not None:
            pct = tot.cache_hit_rate * 100.0
            st = f"bold {COLOR_GREEN}" if pct >= 50.0 else (COLOR_AMBER if pct >= 20.0 else "dim")
            pills.append(_pill(tr("Cache hit"), f"{pct:.0f}%", st))
    if act_s >= 1.0 or eff_budgets.time_budget is not None:
        tail = (
            f" / {format_seconds(round(eff_budgets.time_budget))}"
            if eff_budgets.time_budget is not None
            else f" / {tr('Unlimited')}"
        )
        time_exhausted = eff_budgets.time_budget is not None and act_s >= eff_budgets.time_budget
        time_warning = (
            not time_exhausted
            and eff_budgets.time_budget is not None
            and eff_budgets.time_budget > 0.0
            and act_s >= 0.9 * eff_budgets.time_budget
        )
        rt_style = (
            f"bold {COLOR_ROSE}"
            if time_exhausted
            else (f"bold {COLOR_AMBER}" if time_warning else "")
        )
        pills.append(_pill(tr("Active runtime"), format_seconds(round(act_s)), rt_style, tail))
    if summary.experiment_seconds > 0:
        wall = format_seconds(summary.experiment_seconds)
        if summary.experiment_unit_seconds > summary.experiment_seconds:
            wall = tr("{wall} ({units} unit-time)").format(
                wall=wall, units=format_seconds(summary.experiment_unit_seconds)
            )
        pills.append(_pill(tr("Experiment compute"), wall, COLOR_AMBER))
    pills.append(
        format_action_button(f"⚙ {tr('Models & budgets')} (b)", action="app.open_budget_settings")
    )

    rows: list[RenderableType] = []
    cur, cw = Text(no_wrap=True), 0
    for p in pills:
        pw = display_cell_len(p.plain)
        if pw > max_w:
            if cw:
                rows.append(cur)
                cur, cw = Text(no_wrap=True), 0
            w = ProseText()
            w.append_text(p)
            rows.append(MaxWidthBlock(w, max_width=max_w))
            continue
        if cw and cw + 5 + pw > max_w:
            rows.append(cur)
            cur, cw = Text(no_wrap=True), 0
        if cw:
            cur.append("     ")
            cw += 5
        cur.append_text(p)
        cw += pw
    return [*rows, cur] if cw else rows


def _build_efficiency_yield_rows(
    details: ProgressDetails, summary: SessionUsageSummary, max_w: int
) -> list[RenderableType]:
    """Summarize frontier net gain and stall/failure distribution (Option A #139)."""
    app = details.app
    zh = app.language == "zh"
    stalled_members = sum(
        1 for m in app.team_snapshot.members if m.state in ("quota_exhausted", "auth_required")
    )
    y = summarize_session_yield(app.items)
    if y.non_base_count == 0 and stalled_members == 0:
        return []

    mature = y.mature_non_base
    reference = y.reference_count
    rejected = y.rejected_count
    retired = y.retired_count
    blocked = y.blocked_count
    failed_evals = y.failed_evals
    best_gain = y.best_gain

    pills: list[Text] = []
    if best_gain is not None and best_gain > 0.05:
        gain_val = format_improvement_percent(best_gain)
        gain_style = f"bold {COLOR_GREEN}"
    elif mature:
        gain_val, gain_style = f"{mature}/{y.non_base_count}", COLOR_SKY
    else:
        gain_val, gain_style = ("0 成熟" if zh else "0 mature"), "dim"
    gain_tail = (
        f" ({mature}/{y.non_base_count} {'成熟' if zh else 'mature'}"
        + (f", {reference} {'参考' if zh else 'ref'}" if reference else "")
        + (
            f", {format_usd(summary.total.cost_usd / mature)}/{'节点' if zh else 'gain'}"
            if (mature and summary.total.has_cost and summary.total.cost_usd > 0.0)
            else ""
        )
        + ")"
    )
    pills.append(_pill("前沿净增" if zh else "Frontier gain", gain_val, gain_style, gain_tail))

    fault_bits: list[str] = []
    if failed_evals:
        fault_bits.append(f"{failed_evals} {'评测失败' if zh else 'eval fail'}")
    if rejected:
        fault_bits.append(f"{rejected} {'审查驳回' if zh else 'rejected'}")
    if retired:
        fault_bits.append(f"{retired} {'未采纳' if zh else 'retired'}")
    if blocked:
        fault_bits.append(f"{blocked} {'受阻/中止' if zh else 'blocked'}")
    if stalled_members:
        fault_bits.append(f"{stalled_members} {'席位受限' if zh else 'seats stalled'}")
    if fault_bits:
        f_style = f"bold {COLOR_ROSE}" if (failed_evals or rejected) else f"bold {COLOR_AMBER}"
        pills.append(
            _pill("卡顿与失败" if zh else "Stalls & failures", ", ".join(fault_bits), f_style)
        )
    else:
        pills.append(
            _pill(
                "卡顿与失败" if zh else "Stalls & failures",
                "0 失败/卡顿" if zh else "0 stalls/failures",
                COLOR_GREEN,
            )
        )

    line = ProseText()
    for idx, p in enumerate(pills):
        if idx:
            line.append("     ")
        line.append_text(p)
    return [MaxWidthBlock(line, max_width=max_w)]


def _render_nodes_section(
    details: ProgressDetails, summary: SessionUsageSummary, aw: int
) -> list[RenderableType]:
    app, tr = details.app, details.app.tr
    by_id = {it.exploration_id: it for it in app.items if it.exploration_id is not None}
    durs, rows = {}, []
    for nid, nu in summary.by_node.items():
        if (mi := by_id.get(nid)) is not None:
            lbl = f"#{nid} {tr('Baseline') if nid == BASELINE_ID else mi.name}".strip()
            t = app.resolve_item_phase_timings(mi)
            if t.total_seconds > 0 or t.active_phase is not None:
                durs[lbl] = format_minute_duration(t.total_seconds)
            elif mi.reused_from:
                durs[lbl] = tr("Reused")
        else:
            lbl = f"#{nid}"
        rows.append((lbl, nu))
    ov = session_overhead_usage(summary)
    if ov.total_tokens > 0 or ov.cost_usd > 0.0:
        rows.append((tr("Session overhead"), ov))
    hd, exp = details.collapsible_section_heading(
        tr("By node"), section_key="cost:by_node", subtitle=str(len(rows))
    )
    return (
        [hd, _render_usage_table(details, tr("Node"), rows, summary.total, aw, durations=durs)[0]]
        if exp
        else [hd]
    )


def _render_compute_section(
    details: ProgressDetails, res: ResourceTelemetrySnapshot, aw: int
) -> list[RenderableType]:
    tr, cap = details.app.tr, min(TABLE_MAX_WIDTH, aw)
    blocks: list[RenderableType] = []
    if res.host.has_telemetry:
        hl = ProseText()
        append_host_telemetry_spans(hl, res.host, tr, include_host_label=True)
        blocks.append(MaxWidthBlock(hl, max_width=cap, indent=_INDENT))
    if res.deployment_summary:
        dl = ProseText()
        dl.append(f"{tr('Target environment')}  ", style="dim")
        dl.append(res.deployment_summary)
        blocks.append(MaxWidthBlock(dl, max_width=cap, indent=_INDENT))
    if not res.slots:
        return blocks

    t_rows = []
    for s in res.slots:
        if s.state == "in_use":
            st_t, st_s, nm_s = f"● {tr('In use')}", f"bold {COLOR_GREEN}", "bold"
            lease = "  ".join(
                b for b in (f"#{s.active_item_id}" if s.active_item_id else "", s.active_owner) if b
            )
        elif s.state == "online":
            st_t, st_s, nm_s, lease = f"● {tr('Ready')}", COLOR_GREEN, "", ""
        else:
            st_t, st_s, nm_s, lease = f"○ {tr('Standby')}", "dim", "dim", ""
        lc = _t(lease, COLOR_SKY) if lease else _t("—", "dim")
        t_rows.append(
            (
                s.spec or "",
                [_t(s.unit_id, nm_s), _t(st_t, st_s), lc, _t(s.spec or "—", "dim")],
                lease,
                nm_s,
            )
        )

    cols = [
        _col(tr("Resource slot"), hs="dim"),
        _col(tr("Status"), hs="dim"),
        _col(tr("Active lease"), hs="dim"),
        _col(tr("Specification"), flex=True, min_w=16, hs="dim"),
    ]
    if sum(_col_w(c, [r[1][i] for r in t_rows]) for i, c in enumerate(cols[:3])) + 24 <= aw:
        blocks.extend(render_aligned_table(cols, [r[1] for r in t_rows], budget=aw, indent=_INDENT))
    else:
        for spec, cells, lease, nm_s in t_rows:
            sl = ProseText()
            sl.append_text(cells[1])
            sl.append(f"  {cells[0].plain}", style=nm_s)
            if lease:
                sl.append(f"  {lease.replace('  ', ' ')}", style=COLOR_SKY)
            blocks.append(MaxWidthBlock(sl, max_width=cap, indent=_INDENT))
            if spec:
                blocks.append(
                    MaxWidthBlock(ProseText(spec, style="dim"), max_width=cap, indent="    ")
                )
    return blocks


def _harness_status(
    details: ProgressDetails,
    hk: str,
    badge: str,
    pool: OAuthPoolSummarySnapshot | None,
    cap_hit: bool,
    narrow: bool,
) -> Text:
    app, tr, zh = details.app, details.app.tr, details.app.language == "zh"
    qn = next(
        (
            q
            for q in app.team_snapshot.quota_notices
            if q.harness == hk or display_harness_badge(q.harness) == badge
        ),
        None,
    )
    diag = app.current_pause_diagnostic()
    multi = pool is not None and pool.enabled_count >= 2
    if cap_hit:
        return _t(f"■ {tr('Cap reached')}", f"bold {COLOR_AMBER}")
    if (
        multi
        and pool is not None
        and pool.healthy_count > 0
        and not pool.has_starved_family
        and (pool.cooling_count > 0 or (qn is not None and not qn.whole_harness))
    ):
        cnt = format_oauth_pool_family_counts(pool)
        lbl = (
            f"● {cnt} {'可用接力' if zh else 'relaying'}"
            if narrow
            else (f"● 正常（{cnt} 可用接力）" if zh else f"● Healthy ({cnt} relaying)")
        )
        return _t(lbl, COLOR_GREEN)
    if multi and pool is not None and pool.has_starved_family:
        eta = (qn.reset_hint if qn else None) or pool.earliest_reset_eta
        es = f" ({eta})" if eta else ""
        cnt = format_oauth_pool_family_counts(
            pool, compact=(narrow and len(pool.family_pools) >= 2)
        )
        head = tr("Partial quota" if len(pool.family_pools) >= 2 else "Quota out")
        tail = f", {tr('Failover active')}" if (qn and qn.active_fallbacks) else ""
        return _t(f"{'⚡' if tail else '!'} {head} ({cnt}){es}{tail}", f"bold {COLOR_AMBER}")
    if qn is not None:
        es = f" ({qn.reset_hint})" if qn.reset_hint else ""
        if qn.active_fallbacks:
            return _t(
                f"⚡ {tr('Partial quota')}{es}, {tr('Failover active')}", f"bold {COLOR_AMBER}"
            )
        return _t(
            f"! {tr('Quota out' if qn.whole_harness else 'Partial quota')}{es}",
            f"bold {COLOR_AMBER}",
        )
    if (
        diag is not None
        and diag.kind == "quota"
        and (len(app.task_budgets.harness_budgets) <= 1 or hk == "antigravity")
    ):
        return _t(
            f"! {tr('Quota out')}{f' ({diag.reset_eta})' if diag.reset_eta else ''}",
            f"bold {COLOR_AMBER}",
        )
    if multi and pool is not None and pool.healthy_count > 0 and not narrow:
        cnt = format_oauth_pool_family_counts(pool)
        return _t(f"● 正常（{cnt} 并发可用）" if zh else f"● Healthy ({cnt} active)", COLOR_GREEN)
    return _t(f"● {tr('Healthy')}", COLOR_GREEN)


def _build_harness_table(
    details: ProgressDetails,
    by_harness: Mapping[str, TokenUsage],
    h_keys: Sequence[str],
    budget: int,
    *,
    budgets: TaskBudgets | None = None,
) -> RenderableType:
    app, tr, zh, narrow = details.app, details.app.tr, details.app.language == "zh", budget < 66
    eff_budgets = budgets if budgets is not None else app.task_budgets
    pools = getattr(app.team_snapshot, "oauth_pools", ()) or ()
    rows, tok_strs = [], []
    for hk in h_keys:
        u, hb = by_harness.get(hk, TokenUsage()), eff_budgets.harness_budgets.get(hk)
        badge = display_harness_badge(hk)
        pool = next(
            (
                p
                for p in pools
                if p.harness.strip().lower() == hk.strip().lower()
                or display_harness_badge(p.harness) == badge
            ),
            None,
        )
        h_title = (
            f"{badge} ({pool.enabled_count} {'号并发' if zh else 'acct'})"
            if (pool is not None and pool.enabled_count >= 2)
            else badge
        )
        caps, hit = [], False
        if hb is not None and hb.cost_budget is not None:
            caps.append(format_usd(hb.cost_budget))
            hit = hit or u.cost_usd >= hb.cost_budget
        if hb is not None and hb.token_budget is not None:
            caps.append(format_token_count(hb.token_budget))
            hit = hit or u.total_tokens >= hb.token_budget
        ts = format_token_count(u.total_tokens)
        tok_strs.append(ts)
        rows.append(
            [
                _t(h_title, "bold"),
                _cost_cell(details, u),
                _t(ts),
                _t(" / ".join(caps) if caps else tr("Unlimited"), "" if caps else "dim"),
                _harness_status(details, hk, badge, pool, hit, narrow),
            ]
        )

    cols = [
        _col(tr("Harness"), hs="dim"),
        _col(tr("Est. cost"), True, hs="dim"),
        _col(tr("Tokens"), True, hs="dim"),
        _col(tr("Cap"), True, hs="dim"),
        _col("", hs="dim"),
    ]
    for gap in (2, 1):
        if sum(_col_w(c, [r[i] for r in rows]) for i, c in enumerate(cols)) + gap * 4 + 2 <= budget:
            return Group(*render_aligned_table(cols, rows, budget=budget, gap=gap, indent=_INDENT))

    out: list[RenderableType] = []
    for idx, (row, ts) in enumerate(zip(rows, tok_strs, strict=True)):
        if idx:
            out.append(Text(""))
        top = ProseText(_INDENT)
        top.append_text(row[0])
        top.append("   ")
        top.append_text(row[1])
        top.append(f"   {tr('{tokens} tok').format(tokens=ts)}")
        sub = ProseText("    ")
        sub.append_text(row[4])
        sub.append(f"   {tr('Cap')} ", style="dim")
        sub.append_text(row[3])
        out.extend((MaxWidthBlock(top, max_width=budget), MaxWidthBlock(sub, max_width=budget)))
    return Group(*out)


def _render_responsive_usage(
    label_hdr: str,
    labels: Sequence[Text],
    desktop_cols: Sequence[tuple[ColumnSpec, Sequence[Text]]],
    narrow_hdrs: Sequence[str],
    narrow_rows: Sequence[tuple[Text, Sequence[Text]]],
    *,
    budget: int,
    min_label: int,
) -> tuple[list[Text], bool]:
    rigid = sum(_col_w(cs, cells) for cs, cells in desktop_cols if not cs.flex)
    fmin = sum(cs.min_width for cs, _ in desktop_cols if cs.flex)
    for gap in (2, 1):
        if budget - 2 - rigid - gap * len(desktop_cols) >= min_label + fmin:
            cols = [_col(label_hdr, flex=True, min_w=min_label), *(cs for cs, _ in desktop_cols)]
            rows = [
                [labels[i], *(cells[i] for _, cells in desktop_cols)] for i in range(len(labels))
            ]
            return render_aligned_table(cols, rows, budget=budget, gap=gap, indent=_INDENT), True
    return render_two_line_rows(
        label_header=label_hdr,
        rows=narrow_rows,
        metric_headers=narrow_hdrs,
        budget=budget,
        indent=_INDENT,
        sub_indent="    ",
        gap=1,
    ), False


def _render_usage_table(
    details: ProgressDetails,
    hdr: str,
    rows: Sequence[tuple[str, TokenUsage]],
    total: TokenUsage,
    budget: int,
    *,
    show_rates: bool = False,
    durations: Mapping[str, str] | None = None,
) -> tuple[RenderableType, bool]:
    tr = details.app.tr
    use_cost = total.fully_priced and total.cost_usd > 0.0
    ordered = sorted(
        rows, key=lambda p: (-(p[1].cost_usd if use_cost else p[1].total_tokens), p[0])
    )
    denom = total.cost_usd if use_cost else float(max(1, total.total_tokens))
    max_n = max(
        (u.cost_usd if use_cost else float(u.total_tokens) for _, u in ordered), default=0.0
    )
    bc = COLOR_GREEN if use_cost else COLOR_BLUE

    names, usages = [n for n, _ in ordered], [u for _, u in ordered]
    lbls = [_t(n, "bold") for n in names]
    cost_c = [_cost_cell(details, u) for u in usages]
    tok_c = [_t(format_token_count(u.total_tokens)) for u in usages]
    dur_c = [_t(durations.get(n, "—"), "dim") for n in names] if durations is not None else None
    sh_v = [u.cost_usd if use_cost else float(u.total_tokens) for u in usages]
    sh10 = [_share_bar(v, denom, max_n, bc, 10) for v in sh_v]
    sh3 = [_share_bar(v, denom, max_n, bc, 3) for v in sh_v]
    in_c = []
    for u in usages:
        ic = _t(format_token_count(u.input_tokens + u.cache_read_tokens + u.cache_write_tokens))
        if u.cache_read_tokens > 0 and u.cache_hit_rate is not None:
            ic.append(f" ({u.cache_hit_rate * 100:.0f}%)", style="dim")
        in_c.append(ic)

    desk: list[tuple[ColumnSpec, list[Text]]] = []
    if show_rates:
        rates = [
            _t(format_model_rate(p) if (p := resolve_model_pricing(n)) else "—", "dim")
            for n in names
        ]
        desk.append((_col(tr("Rate ($/1M)"), True), rates))
    desk.append((_col(tr("Share")), sh10))
    if dur_c is not None:
        desk.append((_col(tr("Duration"), True), dur_c))
    if not show_rates:
        desk.append((_col(tr("Calls"), True), [_t(f"{u.turns:,}", "dim") for u in usages]))
    desk.extend(
        (
            (_col(tr("Input (cached)"), True), in_c),
            (_col(tr("Output"), True), [_t(format_token_count(u.output_tokens)) for u in usages]),
            (_col(tr("Est. cost"), True), cost_c),
        )
    )

    n_hdrs = [
        tr("Share"),
        *([tr("Duration")] if dur_c is not None else []),
        tr("Tokens"),
        tr("Est. cost"),
    ]
    n_rows = [
        (
            Text(names[i], style="bold"),
            [sh3[i], *([dur_c[i]] if dur_c is not None else []), tok_c[i], cost_c[i]],
        )
        for i in range(len(names))
    ]
    nat_lbl = max(display_cell_len(hdr), *(display_cell_len(n) for n in names), 1)
    lines, is_full = _render_responsive_usage(
        hdr, lbls, desk, n_hdrs, n_rows, budget=budget, min_label=min(nat_lbl, 22)
    )
    return Group(*lines), (show_rates and is_full)


def _render_members_section(
    details: ProgressDetails, summary: SessionUsageSummary, aw: int
) -> list[RenderableType]:
    app, tr = details.app, details.app.tr
    multi_a, peers = is_multi_account_session(app), collect_session_account_peer_labels(app)
    accts = {
        (m.workgroup, m.agent): a
        for m in summary.members
        if (a := resolve_member_account_label(app, m.workgroup, m.agent))
    }
    show_a = multi_a or bool(accts)
    hd, exp = details.collapsible_section_heading(
        tr("Members"),
        section_key="cost:by_member",
        subtitle=str(len(summary.members)),
        default_expanded=multi_a,
    )
    if not exp:
        return [hd]

    tot = summary.total
    use_cost = tot.fully_priced and tot.cost_usd > 0.0
    ordered = sorted(
        summary.members,
        key=lambda m: (
            -(m.usage.cost_usd if use_cost else m.usage.total_tokens),
            m.workgroup,
            m.agent,
        ),
    )
    denom = tot.cost_usd if use_cost else float(max(1, tot.total_tokens))
    max_n = max(
        (m.usage.cost_usd if use_cost else float(m.usage.total_tokens) for m in ordered),
        default=0.0,
    )
    bc = COLOR_GREEN if use_cost else COLOR_BLUE

    role_c = [_t(localize_role_noun(m.role, app.language)) for m in ordered]
    acct_c = [
        _t(format_compact_account_handle(a, max_cells=20, peer_labels=peers), COLOR_SKY)
        if (a := accts.get((m.workgroup, m.agent), ""))
        else _t("—", "dim")
        for m in ordered
    ]
    mdl_c = [
        _t(
            (
                f"{display_harness_badge(m.harness)}/{', '.join(m.models)}"
                if m.models
                else display_harness_badge(m.harness)
            )
            if m.harness
            else (", ".join(m.models) or "—"),
            "dim",
        )
        for m in ordered
    ]
    calls_c = [_t(f"{m.usage.turns:,}", "dim") for m in ordered]
    tok_c = [_t(format_token_count(m.usage.total_tokens)) for m in ordered]
    cost_c = [_cost_cell(details, m.usage) for m in ordered]
    sh_v = [m.usage.cost_usd if use_cost else float(m.usage.total_tokens) for m in ordered]
    lbls = [
        _t(_member_label(m.workgroup, m.agent, app.language, 28), f"bold {COLOR_BLUE}")
        for m in ordered
    ]

    desk: list[tuple[ColumnSpec, list[Text]]] = [
        (_col(tr("Role")), role_c),
        *([(_col(tr("Account")), acct_c)] if show_a else []),
        (_col(tr("Share")), [_share_bar(v, denom, max_n, bc, 10) for v in sh_v]),
        (_col(tr("Model"), flex=True, min_w=14), mdl_c),
        (_col(tr("Calls"), True), calls_c),
        (_col(tr("Total"), True), tok_c),
        (_col(tr("Est. cost"), True), cost_c),
    ]
    sh3 = [_share_bar(v, denom, max_n, bc, 3) for v in sh_v]
    n_rows = []
    for i, m in enumerate(ordered):
        a = accts.get((m.workgroup, m.agent), "")
        chip = format_compact_account_handle(a, max_cells=14, peer_labels=peers) if a else ""
        lbl = Text(
            _member_label(
                m.workgroup, m.agent, app.language, max(10, aw - display_cell_len(chip) - 4)
            ),
            style=f"bold {COLOR_BLUE}",
        )
        if chip:
            lbl.append(f"  {chip}", style=COLOR_SKY)
        n_rows.append((lbl, [sh3[i], calls_c[i], tok_c[i], cost_c[i]]))
    lines, _ = _render_responsive_usage(
        tr("Member"),
        lbls,
        desk,
        [tr("Share"), tr("Calls"), tr("Tokens"), tr("Est. cost")],
        n_rows,
        budget=aw,
        min_label=18,
    )
    return [hd, *lines]


def _member_label(
    workgroup: str, agent: str, language: UiLanguage, max_cells: int | None = None
) -> str:
    wg, ag = workgroup.strip(), agent.strip()
    if not wg:
        return ag if max_cells is None else compact_author_badge(ag, max_cells=max_cells)
    full = f"{localize_workgroup_name(wg, language)} / {ag}" if language == "zh" else f"{wg}/{ag}"
    if max_cells is None or display_cell_len(full) <= max_cells:
        return full
    return (
        ag if display_cell_len(ag) <= max_cells else compact_author_badge(ag, max_cells=max_cells)
    )


def _share_bar(
    numer: float, denom: float, max_numer: float, bar_color: str, bar_w: int = 10
) -> Text:
    pct = (min(1.0, max(0.0, numer / denom)) if denom > 0 else 0.0) * 100.0
    lbl = (
        "   0%"
        if pct <= 0
        else ("<0.1%" if pct < 0.1 else (f"{pct:4.1f}%" if pct < 10 else f"{pct:4.0f}%"))
    )
    if bar_w <= 0:
        return _t(lbl.strip(), "dim")
    rel = min(1.0, max(0.0, numer / max_numer)) if max_numer > 0 else 0.0
    e = max(1, round(rel * bar_w * 8)) if numer > 0 and max_numer > 0 else 0
    full, rem = divmod(min(bar_w * 8, e), 8)
    part = _EIGHTHS[rem] if rem and full < bar_w else ""
    return Text.assemble(
        ("█" * full + part, bar_color),
        (f"{' ' * max(0, bar_w - full - int(bool(part)))} {lbl}", "dim"),
        no_wrap=True,
    )


def _cost_cell(details: ProgressDetails, u: TokenUsage) -> Text:
    if u.has_cost:
        return _t(format_usd(u.cost_usd, partial=u.unpriced_tokens > 0), f"bold {COLOR_GREEN}")
    return _t(details.app.tr("Unpriced"), COLOR_AMBER) if u.unpriced_tokens > 0 else _t("—", "dim")
