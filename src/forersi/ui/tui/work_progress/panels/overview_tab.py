# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-wide `Overview` tab renderer unified on `panels/tables.py`."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from rich.console import Group, RenderableType
from rich.style import Style
from rich.text import Text

from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    Observation,
    format_improvement_percent,
    improvement_percent,
)
from forersi.reporting.chart_layout import (
    ChartScale,
    ChartSessionMeta,
    ChartYMode,
    build_chart_scale,
    localize_metric_identifier,
    resolve_effective_y_mode,
    supported_chart_y_modes,
)
from forersi.ui.tui.work_progress.graphs.charts_view import CHART_Y_MODE_OPTIONS
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LIME,
    COLOR_ROSE,
    COLOR_SKY,
    DisplayStatus,
    classify_measurement_gain,
    compact_metric_unit,
    compact_node_owner_badge,
    gain_tier,
    gain_tier_styles,
    localize_system_summary,
    localize_workgroup_name,
    provisional_step_label,
    resolve_node_display_color,
)
from forersi.ui.tui.work_progress.panels.detail_widgets import (
    PROSE_MAX_WIDTH,
    TABLE_MAX_WIDTH,
    MaxWidthBlock,
    OverviewNoteBlock,
    ProseText,
    clean_goal_display,
    clean_inline_latex,
    display_cell_len,
    format_action_button,
    format_inline_disclosure_button,
    format_overview_number,
    split_balanced_chunks,
    strip_markdown_inline,
    summarize_goal_preview,
    summarize_lead_text,
)
from forersi.ui.tui.work_progress.panels.tables import (
    ColumnSpec,
    distribute_equal_widths,
    render_aligned_row,
    render_aligned_table,
    render_header_bar,
)
from forersi.ui.tui.work_progress.session.pause_recovery import render_overview_pause_card
from forersi.ui.tui.work_progress.session.resource_status import (
    HostResourceSnapshot,
    InnerExperimentPulse,
    ResourceTelemetrySnapshot,
)
from forersi.ui.tui.work_progress.session.subworkflows import InnerSessionSummary
from forersi.ui.tui.work_progress.session.team_snapshot import effective_member_state
from forersi.workflow_runtimes.exploration_pool import format_minute_duration

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.panels.details import ProgressDetails
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = [
    "OVERVIEW_NOTE_CELLS",
    "active_prenode_activities",
    "append_host_telemetry_spans",
    "build_measurement_color_legend",
    "format_subworkflow_progress_text",
    "render_overview_view",
]

OVERVIEW_NOTE_CELLS = 168
_REDUNDANT_LEAD_RE = re.compile(
    r"^(?:节点|Node)\s*#\d+(?:\s*[（(](?:父节点|Parents?|源自)\s*#[^）)]+[）)])?\s*[:：，,]?\s*",
    flags=re.IGNORECASE,
)
_STATUS_ORDER: tuple[DisplayStatus, ...] = (
    "mature",
    "reference",
    "experimenting",
    "queued_for_experiment",
    "blocked",
    "approved",
    "exploring",
    "selecting",
    "pending_confirmation",
    "retired",
    "rejected",
)
_STATUS_PRIO = {st: i + 1 for i, st in enumerate(_STATUS_ORDER)}


def _t(text: str, style: str | Style = "") -> Text:
    return Text(text, style=style, no_wrap=True)


def render_overview_view(details: ProgressDetails) -> RenderableType:
    """Render progressive-disclosure executive overview with unified aligned tables."""
    app, items, tr = details.app, details.app.items, details.app.tr
    goal = clean_goal_display(app.task_goal)
    pt = app.resolve_pause_alerts().active_bar_target
    diag = pt.diagnostic if pt is not None else app.current_pause_diagnostic()
    is_root = getattr(app, "is_root_view", True)
    inner_sessions = getattr(app, "root_inner_sessions", ()) if is_root else ()
    res: ResourceTelemetrySnapshot | None = getattr(app, "resource_telemetry", None)
    has_res = res is not None and (
        res.host.has_telemetry or res.configured_count > 0 or bool(res.slots)
    )
    if not goal and not items and not inner_sessions and diag is None and not has_res:
        return Text(app.empty_message(), style="dim")

    active_conds = _active_conditions(details)
    pulse = app.inner_experiment_pulse if is_root else None
    prenodes = tuple(active_prenode_activities(details))
    skey = (
        app.session_directory,
        is_root,
        app.language,
        details.available_content_width(),
        goal,
        diag,
        tuple(app.report_paths),
        (app.pool_version, len(items)) if items is app.items else tuple(items),
        tuple((k, b.value, b.source.exploration_id) for k, b in sorted(app.baselines.items())),
        (
            app.team_snapshot.oauth_pools,
            tuple(
                (m.workgroup, m.agent, m.account_profile, m.account_label)
                for m in app.team_snapshot.members
            ),
        ),
        res,
        pulse,
        inner_sessions,
        prenodes,
        app.show_live_progress,
        round(app.usage_summary.active_seconds or 0.0) // 60,
        app.active_nodes_timing_signature(include_minutes=True),
        tuple(
            (k, v)
            for k, v in sorted(details.section_states.items())
            if not k.startswith("overview:benchmark")
        ),
    )
    if details.overview_static_cache is not None and details.overview_static_cache[0] == skey:
        head, tail = details.overview_static_cache[1], details.overview_static_cache[2]
    else:
        head: list[RenderableType] = []
        if diag is not None and (diag.kind == "fault" or diag.has_more_detail):
            head.extend(render_overview_pause_card(details, diag))
        if pending := [
            it.exploration_id for it in items if it.cleanup_pending and it.exploration_id
        ]:
            if head:
                head.append(Text(""))
            w = ProseText()
            w.append(f"! {tr('Experiment cleanup unconfirmed')}  ", style=f"bold {COLOR_ROSE}")
            w.append(
                tr("Verify jobs stopped before reusing resources: {nodes}").format(
                    nodes=", ".join(f"#{e}" for e in pending)
                ),
                style=COLOR_ROSE,
            )
            head.append(MaxWidthBlock(w, max_width=PROSE_MAX_WIDTH))
        if goal:
            if head:
                head.append(Text(""))
            head.extend(_render_goal_section(details, goal))
        if has_res and res is not None and (rb := _render_host_section(details, res)):
            if head:
                head.append(Text(""))
            head.extend(rb)
        if pulse is not None:
            if head:
                head.append(Text(""))
            head.extend(_render_inner_pulse(details, pulse))
        if inner_sessions:
            if head:
                head.append(Text(""))
            head.extend(_render_subworkflows(details, inner_sessions))
        tail: list[RenderableType] = (
            _render_explorations(details, items, prenodes)
            if (items or prenodes)
            else ([] if (goal or head) else [Text(app.empty_message(), style="dim")])
        )
        details.overview_static_cache = (skey, head, tail)

    parts: list[RenderableType] = list(head)
    if active_conds and (mb := _render_measurements(details, active_conds, items)):
        if parts:
            parts.append(Text(""))
        parts.extend(mb)
    if tail:
        if parts:
            parts.append(Text(""))
        parts.extend(tail)
    return Group(*parts)


def _render_goal_section(details: ProgressDetails, goal: str) -> list[RenderableType]:
    tr = details.app.tr
    gh, gexp = details.collapsible_section_heading(tr("Goal"), section_key="overview:goal")
    if not gexp:
        return [gh]
    cg = clean_inline_latex(" ".join(goal.split()))
    if display_cell_len(cg) <= 168 and goal.count("\n") < 3:
        return [gh, MaxWidthBlock(ProseText(cg), max_width=PROSE_MAX_WIDTH, indent="  ")]
    act = "app.toggle_section('overview:goal_full', False)"
    if not details.is_section_expanded("overview:goal_full", default=False):
        pr = ProseText(summarize_goal_preview(cg, 176))
        pr.append("  ")
        pr.append_text(
            format_inline_disclosure_button(
                expanded=False, expand_label=tr("Expand"), collapse_label=tr("Collapse"), action=act
            )
        )
        return [gh, MaxWidthBlock(pr, max_width=PROSE_MAX_WIDTH, indent="  ")]
    cl = Text("  ")
    cl.append_text(
        format_inline_disclosure_button(
            expanded=True, expand_label=tr("Expand"), collapse_label=tr("Collapse"), action=act
        )
    )
    return [
        gh,
        MaxWidthBlock(details.cached_markdown(goal), max_width=PROSE_MAX_WIDTH, indent="  "),
        cl,
    ]


def _render_subworkflows(
    details: ProgressDetails, inner_sessions: Sequence[InnerSessionSummary]
) -> list[RenderableType]:
    tr = details.app.tr
    hd, exp = details.collapsible_section_heading(
        tr("Subworkflows"),
        section_key="overview:inner_sessions",
        subtitle=tr("{count} runs").format(count=len(inner_sessions)),
    )
    if not exp:
        return [hd]
    blocks: list[RenderableType] = [hd]
    aw = min(TABLE_MAX_WIDTH, details.available_content_width())
    prep = []
    for s in inner_sessions:
        act = f"app.open_inner_session({s.name!r}, {(s.primary_node_id or '')!r})"
        nm = _t(
            f"{'● ' if s.live else '○ '}{s.name}",
            Style(color=(COLOR_SKY if s.live else COLOR_BLUE), bold=True, meta={"@click": act}),
        )
        wf = _t(s.workflow_name if (s.workflow_name and s.workflow_name != s.name) else "—", "dim")
        chain = " → ".join(f"#{n}" for n in s.node_ids) if s.node_ids else ""
        cnm = " ".join(s.primary_node_name.split()) if (s.node_ids and s.primary_node_name) else ""
        prog = _t(
            format_subworkflow_progress_text(
                tr,
                state=s.state,
                node_count=s.inner_node_count,
                mature_count=s.inner_mature_count,
                knowledge_count=s.knowledge_count,
            ),
            COLOR_SKY if s.live else "dim",
        )
        prep.append(
            (nm, wf, chain, cnm, s.live, prog, format_action_button(tr("Open →"), action=act))
        )

    fixed = sum(max((r[i].cell_len for r in prep), default=0) for i in (0, 1, 5, 6))
    if aw < 68 or fixed + 12 > aw:
        for i, (nm, wf, chain, _, live, prog, btn) in enumerate(prep):
            if i:
                blocks.append(Text(""))
            blocks.append(render_header_bar(Text.assemble("  ", nm, no_wrap=True), btn, width=aw))
            sub = ProseText("    ")
            sub.append_text(prog)
            if wf.plain != "—":
                sub.append(f"  {wf.plain}", style="dim")
            if chain:
                sub.append(f"  {chain}", style=(f"bold {COLOR_BLUE}" if live else "dim"))
            blocks.append(MaxWidthBlock(sub, max_width=aw))
    else:
        nb = max(10, aw - fixed - 14)
        t_rows = []
        for nm, wf, chain, cnm, live, prog, btn in prep:
            nc = Text(no_wrap=True)
            if chain:
                nc.append(chain, style=(f"bold {COLOR_BLUE}" if live else "dim"))
                if cnm and (rem := nb - display_cell_len(chain) - 1) >= 4:
                    nc.append(f" {summarize_lead_text(cnm, rem)[0]}", style=("" if live else "dim"))
            else:
                nc.append("—", style="dim")
            t_rows.append([nm, wf, nc, prog, btn])
        cols = [
            ColumnSpec(""),
            ColumnSpec(""),
            ColumnSpec("", flex=True, min_width=10),
            ColumnSpec(""),
            ColumnSpec("", justify="right"),
        ]
        blocks.extend(render_aligned_table(cols, t_rows, budget=aw, indent="  ", show_header=False))
    return blocks


def append_host_telemetry_spans(
    line: ProseText,
    host: HostResourceSnapshot,
    tr: Callable[[str], str],
    *,
    include_host_label: bool = True,
) -> None:
    """Append localized CPU/load, RAM, GPU, and color-coded disk headroom onto `line`."""
    if include_host_label:
        lbl = (
            tr("Remote host ({host})").format(host=host.remote_ssh_target)
            if host.remote_ssh_target
            else tr("Local machine")
        )
        line.append(f"{lbl}  ", style="dim")
    bits = [host.os_arch] if host.os_arch else []
    if host.cpu_cores > 0:
        bits.append(
            tr("{cores} CPU cores (load {load:.1f})").format(
                cores=host.cpu_cores, load=host.load_1m
            )
            if host.load_1m is not None
            else tr("{cores} CPU cores").format(cores=host.cpu_cores)
        )
    elif host.load_1m is not None:
        bits.append(tr("load {load:.1f}").format(load=host.load_1m))
    if host.ram_total_gib is not None and host.ram_total_gib >= 1.0:
        bits.append(
            tr("RAM {avail:.0f} / {total:.0f} GiB avail").format(
                avail=host.ram_available_gib, total=host.ram_total_gib
            )
            if host.ram_available_gib is not None
            else tr("{ram:.0f} GiB RAM").format(ram=host.ram_total_gib)
        )
    if host.gpu_summary:
        bits.append(tr("GPU {gpu}").format(gpu=host.gpu_summary))
    if bits:
        line.append("  ".join(bits))
    if host.disk_total_gib > 0.0:
        if bits:
            line.append("  ", style="dim")
        ds = (
            f"bold {COLOR_ROSE}"
            if host.disk_free_gib < 6.0
            else (COLOR_AMBER if host.disk_free_gib < 12.0 else COLOR_GREEN)
        )
        line.append(
            tr("Disk {free:.1f} / {total:.1f} GiB free ({used:.0f}% used)").format(
                free=host.disk_free_gib, total=host.disk_total_gib, used=host.disk_used_pct
            ),
            style=ds,
        )


def _render_host_section(
    details: ProgressDetails, res: ResourceTelemetrySnapshot
) -> list[RenderableType]:
    tr, host = details.app.tr, res.host
    has_slots = res.configured_count > 0 or bool(res.slots)
    if not host.has_telemetry and not has_slots:
        return []
    cap = min(TABLE_MAX_WIDTH, details.available_content_width())
    narrow = cap < 58
    title = (
        tr("Host & resources")
        if (narrow and details.app.language != "zh")
        else tr("Experiment host & resources")
    )
    scope = (
        (
            tr("SSH ({host})").format(host=host.remote_ssh_target)
            if host.remote_ssh_target
            else tr("Local")
        )
        if narrow
        else (
            tr("Remote host ({host})").format(host=host.remote_ssh_target)
            if host.remote_ssh_target
            else tr("Local machine")
        )
    )
    if res.is_delegated_inner and res.source_session_name and not narrow:
        scope = f"{scope}  {res.source_session_name}"
    hd, exp = details.collapsible_section_heading(
        title, section_key="overview:resources", subtitle=scope
    )
    if not exp:
        return [hd]
    blocks: list[RenderableType] = [hd]
    if host.has_telemetry:
        hl = ProseText()
        append_host_telemetry_spans(hl, host, tr, include_host_label=False)
        blocks.append(MaxWidthBlock(hl, max_width=cap, indent="  "))
    if has_slots:
        online = max(res.online_count, res.in_use_count)
        sl = ProseText()
        sl.append(f"{tr('Compute slots')}  ", style="dim")
        sl.append(
            tr("{busy}/{online} in use").format(busy=res.in_use_count, online=online),
            style=(f"bold {COLOR_GREEN}" if res.in_use_count else COLOR_GREEN),
        )
        act = list(
            dict.fromkeys(
                f"#{s.active_item_id}"
                for s in res.slots
                if s.state == "in_use" and s.active_item_id
            )
        )
        if act:
            sl.append(
                f" ({', '.join(act[:6])}{f' +{len(act) - 6}' if len(act) > 6 else ''})",
                style=COLOR_SKY,
            )
        elif online > 0:
            sl.append(f" ({tr('{online} ready').format(online=online)})", style="dim")
        if res.configured_count > online:
            sl.append(f"  {res.configured_count - online} {tr('Standby')}", style="dim")
        blocks.append(MaxWidthBlock(sl, max_width=cap, indent="  "))
    return blocks


def format_subworkflow_progress_text(
    tr: Callable[[str], str],
    *,
    state: str,
    node_count: int,
    mature_count: int,
    knowledge_count: int,
) -> str:
    st_map = {
        "running": "Running",
        "stopped": "Paused",
        "paused": "Paused",
        "completed": "Completed",
        "failed": "Failed",
        "interrupted": "Interrupted",
    }
    parts = [tr(st_map[state]) if state in st_map else (state or "—")]
    if node_count > 0:
        parts.append(
            tr("{total} nodes ({mature} mature)").format(total=node_count, mature=mature_count)
            if mature_count
            else tr("{total} nodes").format(total=node_count)
        )
    if knowledge_count > 0:
        parts.append(tr("{count} articles").format(count=knowledge_count))
    return "  ".join(parts)


def build_measurement_color_legend(
    tr: Callable[[str], str], *, max_width: int | None = None
) -> Text:
    full = (
        (COLOR_GREEN, tr("Improved")),
        (COLOR_AMBER, tr("Screen reference")),
        (COLOR_ROSE, tr("Regressed / failed")),
    )
    short = (
        (COLOR_GREEN, tr("Improved")),
        (COLOR_AMBER, tr("Screen")),
        (COLOR_ROSE, tr("Regressed")),
    )
    for specs, sep in ((full, "   "), (short, "  "), (short, " ")):
        cand = Text(no_wrap=True)
        for i, (c, lbl) in enumerate(specs):
            if i:
                cand.append(sep)
            cand.append("● ", style=c)
            cand.append(lbl, style="dim")
        if max_width is None or cand.cell_len <= max_width:
            return cand
    return cand


def _render_inner_pulse(
    details: ProgressDetails, pulse: InnerExperimentPulse
) -> list[RenderableType]:
    tr, zh = details.app.tr, details.app.language == "zh"
    sub = f"{pulse.session_name}   " + tr("{mature} mature / {total} nodes").format(
        mature=pulse.mature_count, total=pulse.total_count
    )
    hd, exp = details.collapsible_section_heading(
        tr("Live experiments"), section_key="overview:inner_pulse", subtitle=sub
    )
    if not exp:
        return [hd]
    blocks: list[RenderableType] = [hd]
    act = (
        f"app.open_inner_session({pulse.session_name!r}, {(pulse.observing_candidate_id or '')!r})"
    )
    om = {"@click": act}
    strip = ProseText()
    strip.append(f"● {pulse.session_name}", style=Style(color=COLOR_SKY, bold=True, meta=om))
    if pulse.observing_candidate_id:
        strip.append("   ", style="dim")
        strip.append(
            tr("Active workflow #{cid}").format(cid=pulse.observing_candidate_id),
            style=Style(
                color=COLOR_BLUE,
                meta={
                    "@click": f"app.jump_to_node({pulse.observing_candidate_id!r}, 'proposal-tab')"
                },
            ),
        )
    sb = [
        lbl
        for n, lbl in (
            (pulse.mature_count, tr("{count} mature").format(count=pulse.mature_count)),
            (
                pulse.reference_count,
                (f"{pulse.reference_count} 参考" if zh else f"{pulse.reference_count} reference"),
            ),
            (
                pulse.experimenting_count,
                tr("{count} running").format(count=pulse.experimenting_count),
            ),
            (
                pulse.pending_review_count,
                tr("{count} awaiting review").format(count=pulse.pending_review_count),
            ),
            (pulse.queued_count, tr("{count} queued").format(count=pulse.queued_count)),
        )
        if n
    ]
    if sb:
        strip.append(f"   {'  '.join(sb)}", style="dim")
    strip.append("   ")
    strip.append_text(format_action_button(tr("Open experiments →"), action=act))
    blocks.append(MaxWidthBlock(strip, max_width=TABLE_MAX_WIDTH, indent="  "))

    if pulse.frontier_metrics:
        show_ext = any(r.vs_floor_summary or r.vs_target_summary for r in pulse.frontier_metrics)
        cols = [
            ColumnSpec(tr("Condition / Metric"), flex=True, min_width=14, header_style="dim"),
            ColumnSpec(tr("#0 Baseline"), justify="right", header_style="dim"),
            ColumnSpec(tr("Best valid"), justify="right", header_style="dim"),
            ColumnSpec(tr("Change"), justify="right", header_style="dim"),
            ColumnSpec(tr("Node"), header_style="dim"),
            *(
                [ColumnSpec("外部参考差距" if zh else "External gap", header_style="dim")]
                if show_ext
                else []
            ),
        ]
        t_rows = []
        for r in pulse.frontier_metrics:
            us = f" {u}" if (u := compact_metric_unit(r.unit) or r.unit) else ""
            bs = (
                f"{format_overview_number(r.baseline_value)}{us}"
                if r.baseline_value is not None
                else "—"
            )
            best_s = f"{format_overview_number(r.best_value)}{us}"
            if r.gain_pct is not None and abs(r.gain_pct) >= 0.05:
                gc, b_st = (
                    _t(
                        format_improvement_percent(r.gain_pct),
                        f"bold {COLOR_GREEN}" if r.gain_pct > 0 else COLOR_ROSE,
                    ),
                    (f"bold {COLOR_GREEN}" if r.gain_pct > 0 else ""),
                )
            else:
                gc, b_st = _t("—", "dim"), ("dim" if r.best_item_id == BASELINE_ID else "")
            nc = Text(no_wrap=True)
            if r.best_item_id == BASELINE_ID:
                nc.append("#0", style="dim")
                if r.best_new_item_id and r.best_new_value is not None:
                    glyph = "✓" if r.best_new_mature else ("◆" if r.best_new_reference else "◌")
                    col = (
                        COLOR_BLUE
                        if r.best_new_mature
                        else (COLOR_AMBER if r.best_new_reference else COLOR_SKY)
                    )
                    nc.append(
                        f"  {tr('new')} {glyph} #{r.best_new_item_id} ({format_overview_number(r.best_new_value)})",
                        style=Style(color=col, meta=om),
                    )
            elif r.best_item_mature:
                nc.append(
                    f"✓ #{r.best_item_id}", style=Style(color=COLOR_GREEN, bold=True, meta=om)
                )
            elif r.best_item_reference:
                nc.append(
                    f"◆ #{r.best_item_id} ({'参考' if zh else 'reference'})",
                    style=Style(color=COLOR_AMBER, bold=True, meta=om),
                )
            else:
                nc.append(
                    f"◌ #{r.best_item_id} ({tr('awaiting review')})",
                    style=Style(color=COLOR_SKY, meta=om),
                )
            row = [
                _t(f"{r.condition} / {r.metric}" if r.condition else r.metric),
                _t(bs, "dim"),
                _t(best_s, b_st),
                gc,
                nc,
            ]
            if show_ext:
                ec = Text(no_wrap=True)
                if r.vs_floor_summary:
                    ec.append(
                        f"Floor {summarize_lead_text(r.vs_floor_summary, 52)[0]}",
                        style=(
                            COLOR_GREEN
                            if (r.vs_floor_pct is not None and r.vs_floor_pct >= 0.0)
                            else COLOR_AMBER
                        ),
                    )
                if r.vs_target_summary:
                    if ec:
                        ec.append(" | ", style="dim")
                    ec.append(
                        f"Target {summarize_lead_text(r.vs_target_summary, 52)[0]}",
                        style=(
                            COLOR_GREEN
                            if (r.vs_target_pct is not None and r.vs_target_pct >= 0.0)
                            else "dim"
                        ),
                    )
                row.append(ec if ec else _t("-", "dim"))
            t_rows.append(row)
        blocks.extend(
            render_aligned_table(
                cols,
                t_rows,
                budget=min(TABLE_MAX_WIDTH, details.available_content_width()),
                indent="  ",
            )
        )

    aw = max(48, min(TABLE_MAX_WIDTH, details.available_content_width()) - 4)
    for f in pulse.active_feed[:5]:
        g, lbl, col = (
            ("●", tr("Experimenting"), COLOR_SKY)
            if f.status == "experimenting"
            else (
                ("◌", tr("Queued for review"), COLOR_SKY)
                if f.status == "pending_confirmation"
                else (
                    ("◌", tr("Awaiting conclusion"), COLOR_SKY)
                    if f.has_valid_measurements
                    else (
                        ("◷", tr("Queued for experiment"), COLOR_AMBER)
                        if f.status == "queued_for_experiment"
                        else ("●", tr("Exploring"), "dim")
                    )
                )
            )
        )
        ln = Text(no_wrap=True)
        ln.append(
            f"{g} #{f.item_id} ",
            style=Style(color=(col if col != "dim" else COLOR_BLUE), bold=True, meta=om),
        )
        ln.append(lbl, style=col)
        mb = [
            b
            for b in (
                ", ".join(f.leased_units),
                f.owner,
            )
            if b
        ]
        if mb:
            ln.append(f" ({', '.join(mb)})", style="dim")
        ln.append(
            f"  {summarize_lead_text(' '.join(f.name.split()), max(12, aw - ln.cell_len))[0]}"
        )
        blocks.append(MaxWidthBlock(ln, max_width=TABLE_MAX_WIDTH, indent="  "))
    return blocks


def _active_conditions(
    details: ProgressDetails,
) -> list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]]:
    app = details.app
    if not app.comparable_groups:
        return []
    by_c: dict[str, list[tuple[ComparisonKey, list[Observation]]]] = defaultdict(list)
    for k, obs in app.comparable_groups.items():
        by_c[k[0]].append((k, obs))
    return [
        (c, s)
        for c, s in by_c.items()
        if any(
            app.baselines.get(k) is not None or any(o.measurement.value is not None for o in obs)
            for k, obs in s
        )
    ]


def _kind_selector(active: str, tr: Callable[[str], str], max_w: int | None = None) -> Text:
    full = (("milestones", tr("Milestones chart")), ("search", tr("Trajectory chart")))
    short = (("milestones", tr("Milestones:").rstrip(":：")), ("search", tr("Trajectory")))
    for pairs, sep in ((full, "  "), (short, " ")):
        out = Text(no_wrap=True)
        for i, (kv, lbl) in enumerate(pairs):
            if i:
                out.append(sep)
            sel = active == kv
            out.append(
                f"[{'● ' if sel else '○ '}{lbl}]",
                style=Style(
                    color=(COLOR_BLUE if sel else None),
                    bold=sel,
                    dim=not sel,
                    meta={"@click": f"app.set_chart_kind({kv!r})"},
                ),
            )
        if max_w is None or out.cell_len <= max_w:
            return out
    return out


def _y_mode_selector(
    active: ChartYMode, supported: frozenset[ChartYMode], tr: Callable[[str], str], is_zh: bool
) -> Text:
    sel = _t(f"{tr('Y-axis')} ", "dim")
    for i, (mv, en, zh) in enumerate(CHART_Y_MODE_OPTIONS):
        if i:
            sel.append(" ")
        act = {"@click": f"app.set_chart_y_mode({mv!r})"}
        st = (
            Style(color=COLOR_BLUE, bold=True, meta=act)
            if mv == active
            else (
                Style(dim=True, meta=act) if mv in supported else Style(color="#64748b", dim=True)
            )
        )
        sel.append(f"[{zh if is_zh else en}]", style=st)
    return sel


@dataclass(frozen=True, slots=True)
class _PreCell:
    kind: Literal["baseline", "static", "reference", "valid"]
    raw_value: float | None = None
    val_str: str = ""
    gain_label: str = ""
    control_suffix: str = ""
    tier: str = "neutral"
    is_winner: bool = False
    ref_styles: tuple[str | Style, str | Style] = ("", "")
    static_cell: Text | None = None
    has_obs: bool = False


@dataclass(frozen=True, slots=True)
class _BenchCond:
    name: str
    rows: list[tuple[ComparisonKey, dict[str, Observation], dict[str, _PreCell]]]
    baseline_item: ExplorationItem | None
    candidate_items: list[ExplorationItem]

    @property
    def nodes(self) -> list[ExplorationItem]:
        return ([self.baseline_item] if self.baseline_item else []) + self.candidate_items


@dataclass(frozen=True, slots=True)
class _BenchSkel:
    items_by_id: dict[str, ExplorationItem]
    m_lbls: dict[ComparisonKey, Text]
    s_lbls: dict[ComparisonKey, Text]
    inl_nodes: dict[str, Text]
    max_m: int
    node_w: int
    m_hdr: int
    conds: list[_BenchCond]


def _render_pre(pre: _PreCell, scale: ChartScale | None, dash: Text) -> Text:
    if pre.kind == "static":
        return pre.static_cell if pre.static_cell is not None else dash
    assert pre.raw_value is not None
    if pre.kind == "baseline":
        lead = (
            f"{scale.badge_text(pre.raw_value, mathtext=False)} ({pre.val_str})"
            if scale
            else pre.val_str
        )
        return _t(f"{lead}{pre.control_suffix}", "dim")
    if pre.kind == "reference":
        rvs, rgs = pre.ref_styles
        if scale:
            return Text.assemble(
                (scale.badge_text(pre.raw_value, mathtext=False), rgs),
                (f" ({pre.val_str})", rvs),
                no_wrap=True,
            )
        return Text.assemble((pre.val_str, rvs), (f" ({pre.gain_label})", rgs), no_wrap=True)
    tier_st = {
        "parent": (
            f"bold {COLOR_GREEN}" if pre.is_winner else COLOR_GREEN,
            "bold" if pre.is_winner else "",
        ),
        "baseline_only": (COLOR_LIME, ""),
        "parent_only": (COLOR_LIME, ""),
        "regressed": (COLOR_ROSE, "dim"),
    }.get(pre.tier)
    if scale:
        rl = scale.badge_text(pre.raw_value, mathtext=False)
        gs, vs = (
            (tier_st[0], "bold" if (pre.tier == "parent" and pre.is_winner) else "dim")
            if tier_st
            else ("dim", "dim")
        )
        return Text.assemble((rl, gs), (f" ({pre.val_str})", vs), no_wrap=True)
    if tier_st:
        return Text.assemble(
            (pre.val_str, tier_st[1]), (f" ({pre.gain_label})", tier_st[0]), no_wrap=True
        )
    return _t(pre.val_str, "dim")


def _render_measurements(
    details: ProgressDetails,
    active_conds: list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]],
    items: list[ExplorationItem],
) -> list[RenderableType]:
    app, tr, aw, zh = (
        details.app,
        details.app.tr,
        details.available_content_width(),
        details.app.language == "zh",
    )
    cv = getattr(app, "charts_view", None)
    act_kind, req_y = (cv.chart_kind if cv else "milestones"), (cv.y_mode if cv else "raw")
    sup_y: set[ChartYMode] = {"raw"}
    for _, ser in active_conds:
        for k, obs in ser:
            sup_y.update(supported_chart_y_modes(k[3], app.baselines.get(k), obs))
    eff_y: ChartYMode = req_y if req_y in sup_y else "raw"

    bh, bexp = details.collapsible_section_heading(
        tr("Benchmark comparison"), section_key="overview:benchmark"
    )
    sub_b = max(16, aw - 2)
    legend, y_sel, k_sel = (
        build_measurement_color_legend(tr),
        _y_mode_selector(eff_y, frozenset(sup_y), tr, zh),
        _kind_selector(act_kind, tr),
    )
    ctrls = Text.assemble(y_sel, "   ", k_sel, no_wrap=True)
    inl_leg = bh.cell_len + 6 + legend.cell_len + ctrls.cell_len <= aw
    cfit = bh.cell_len + 3 + ctrls.cell_len <= aw
    right = (
        Text.assemble(legend, "   ", ctrls, no_wrap=True)
        if inl_leg
        else (ctrls if cfit else Text(""))
    )
    blocks: list[RenderableType] = [render_header_bar(bh, right, width=aw)]
    if not bexp:
        return blocks
    if not cfit:
        blocks.extend(
            (
                Text.assemble("  ", y_sel, no_wrap=True),
                Text.assemble("  ", _kind_selector(act_kind, tr, sub_b), no_wrap=True),
            )
        )
    if not inl_leg:
        blocks.append(
            Text.assemble("  ", build_measurement_color_legend(tr, max_width=sub_b), no_wrap=True)
        )

    skey = (
        app.session_directory,
        getattr(app, "is_root_view", True),
        app.language,
        aw,
        (app.pool_version, len(items)) if items is app.items else tuple(items),
        tuple((k, b.value, b.source.exploration_id) for k, b in sorted(app.baselines.items())),
        app.active_nodes_timing_signature(include_minutes=False),
    )
    if (
        details.overview_benchmark_cache
        and details.overview_benchmark_cache[0] == skey
        and isinstance(details.overview_benchmark_cache[1], _BenchSkel)
    ):
        skel = details.overview_benchmark_cache[1]
    else:
        skel = _build_bench_skel(details, active_conds, items, zh)
        details.overview_benchmark_cache = (skey, skel)

    scales: dict[ComparisonKey, ChartScale | None] = {}
    for _, ser in active_conds:
        for k, obs in ser:
            if k not in scales:
                b = app.baselines.get(k)
                em = resolve_effective_y_mode(req_y, k[3], b, obs)
                scales[k] = (
                    build_chart_scale(
                        k[3],
                        b,
                        ChartSessionMeta(condition=k[0], metric=k[1], unit=k[2], is_zh=zh),
                        y_mode=em,
                        observations=obs,
                    )
                    if em != "raw"
                    else None
                )

    tb = max(24, aw - 2)
    narrow = aw < 52 or tb < 48
    m_floor = 12 if narrow else 18
    m_w = min(18 if aw < 52 else (28 if aw < 96 else 36), max(m_floor, skel.max_m))
    b_lbl_w = max(display_cell_len(f"#{BASELINE_ID}"), display_cell_len(tr("Baseline")))
    max_b_w, max_c_w, dash = b_lbl_w, (10 if narrow else 14), _t("—", "dim")

    fmt_conds = []
    for cond in skel.conds:
        mrows = []
        for k, omap, pmap in cond.rows:
            sc, fc = scales.get(k), {}
            for eid, pre in pmap.items():
                c = _render_pre(pre, sc, dash)
                fc[eid] = c
                if eid == BASELINE_ID:
                    max_b_w = max(max_b_w, c.cell_len)
                elif pre.has_obs:
                    max_c_w = max(max_c_w, c.cell_len)
            mrows.append((k, skel.m_lbls[k], omap, fc))
        fmt_conds.append((cond, mrows))

    base_w = min(
        max(8, tb - m_floor - 2) if narrow else 20, 20, max(8 if narrow else 10, b_lbl_w, max_b_w)
    )
    if narrow:
        m_w = min(m_w, max(m_floor, tb - base_w - 2))
    c_min = min(22, max(10 if narrow else 14, max_c_w))
    n_w = min(min(18, max(10, tb - 14)) if narrow else 36, max(10 if narrow else 16, skel.node_w))
    mv_w = min(
        max(10, tb - n_w - 2) if narrow else 22,
        22,
        max(10 if narrow else 12, max_c_w, max_b_w, skel.m_hdr),
    )
    max_mc = max(1, (tb - n_w - 2) // (mv_w + 2))
    single, fail_c = len(active_conds) == 1, _t(tr("Failed"), f"dim {COLOR_ROSE}")

    for ci, (cond, mrows) in enumerate(fmt_conds):
        if ci:
            blocks.append(Text(""))
        if single:
            blocks.append(ProseText(f"  ◆\u00a0{cond.name}", style=f"bold {COLOR_BLUE}"))
        else:
            ch, cexp = details.collapsible_section_heading(
                f"◆\u00a0{cond.name}", section_key=f"overview:benchmark:{cond.name}", indent="  "
            )
            blocks.append(ch)
            if not cexp:
                continue
        b_span = (base_w + 2) if cond.baseline_item else 0
        cand_cols = max(1, (tb - (m_w + 2) - b_span) // (c_min + 2))
        fits = (not cond.candidate_items) or ((tb - (m_w + 2) - b_span) >= c_min)
        if not fits or math.ceil(max(1, len(mrows)) / max_mc) < math.ceil(
            max(1, len(cond.candidate_items)) / cand_cols
        ):
            chunks = split_balanced_chunks(mrows, max_mc)
            per = len(chunks[0]) if chunks else 1
            mwl = [
                min(24 if len(chunks) == 1 else 28, w)
                for w in distribute_equal_widths(
                    max(per * mv_w, tb - (n_w + 2) - 2 * (per - 1)), per, min_width=mv_w
                )
            ]
            for idx, ch_r in enumerate(chunks):
                if idx:
                    blocks.append(Text(""))
                pad = per - len(ch_r) if len(chunks) > 1 else 0
                ws, rf = [n_w, *mwl[: len(ch_r) + pad]], [False, *([True] * (len(ch_r) + pad))]
                blocks.extend(
                    render_aligned_row(
                        [
                            Text(tr("Node"), style="bold dim"),
                            *(skel.s_lbls[r[0]] for r in ch_r),
                            *([Text("")] * pad),
                        ],
                        ws,
                        rf,
                    )
                )
                for it in cond.nodes:
                    eid = it.exploration_id or ""
                    olist = [r[2].get(eid) for r in ch_r]
                    af = (
                        eid != BASELINE_ID
                        and len(olist) > 1
                        and all(
                            o is not None
                            and o.measurement.status == "failed"
                            and o.measurement.value is None
                            for o in olist
                        )
                    )
                    blocks.extend(
                        render_aligned_row(
                            [
                                skel.inl_nodes[eid],
                                *(
                                    (fail_c if j == 0 else dash) if af else r[3].get(eid, dash)
                                    for j, r in enumerate(ch_r)
                                ),
                                *([Text("")] * pad),
                            ],
                            ws,
                            rf,
                        )
                    )
        else:
            chunks = (
                split_balanced_chunks(cond.candidate_items, cand_cols)
                if cond.candidate_items
                else [[]]
            )
            per = len(chunks[0])
            cwl = [
                min(24 if len(chunks) == 1 else 28, w)
                for w in distribute_equal_widths(
                    max(per * c_min, tb - (m_w + 2) - b_span - 2 * max(0, per - 1)),
                    per,
                    min_width=c_min,
                )
            ]
            hw = min(14, max(8, cwl[0] if cwl else c_min))
            for idx, ch_it in enumerate(chunks):
                if idx:
                    blocks.append(Text(""))
                pad = per - len(ch_it) if len(chunks) > 1 else 0
                ws = [m_w, *([base_w] if cond.baseline_item else []), *cwl[: len(ch_it) + pad]]
                rf = [False, *([True] * (len(ws) - 1))]
                hdrs = [Text(tr("Metric"), style="bold dim")]
                if cond.baseline_item:
                    hdrs.append(_node_label(details, cond.baseline_item, skel.items_by_id, base_w))
                hdrs.extend(_node_label(details, x, skel.items_by_id, hw) for x in ch_it)
                hdrs.extend([Text("")] * pad)
                blocks.extend(render_aligned_row(hdrs, ws, rf))
                nids = [
                    *([BASELINE_ID] if cond.baseline_item else []),
                    *(x.exploration_id or "" for x in ch_it),
                ]
                for _, mlbl, _, fc in mrows:
                    blocks.extend(
                        render_aligned_row(
                            [mlbl, *(fc.get(e, dash) for e in nids), *([Text("")] * pad)], ws, rf
                        )
                    )
    return blocks


def _build_bench_skel(
    details: ProgressDetails,
    active_conds: list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]],
    items: list[ExplorationItem],
    is_zh: bool,
) -> _BenchSkel:
    app, tr = details.app, details.app.tr
    by_id = (
        app.items_by_id
        if (items is app.items and app.items_by_id is not None)
        else {it.exploration_id: it for it in items if it.exploration_id is not None}
    )
    m_lbls = {k: _metric_label(k, is_zh) for _, s in active_conds for k, _ in s}
    s_lbls = {k: _metric_label(k, is_zh, stacked=True) for k in m_lbls}
    max_m = max((lbl.cell_len for lbl in m_lbls.values()), default=18)
    m_hdr = max(
        (display_cell_len(ln) for lbl in s_lbls.values() for ln in lbl.plain.splitlines()),
        default=12,
    )
    fail_c, inl, nw, conds = _t(tr("Failed"), COLOR_ROSE), {}, 16, []
    for cname, series in active_conds:
        m_ids = {o.exploration_id for _, obs in series for o in obs}
        n_items = [
            it for it in items if it.exploration_id == BASELINE_ID or it.exploration_id in m_ids
        ]
        for it in n_items:
            eid = it.exploration_id or ""
            if eid not in inl:
                inl[eid] = _node_label(details, it, by_id, inline=True)
                nw = max(nw, inl[eid].cell_len)
        rows = []
        for k, obs in series:
            base, omap = app.baselines.get(k), {o.exploration_id: o for o in obs}
            best_g = max(
                (
                    g
                    for o in obs
                    if o.exploration_id != BASELINE_ID
                    and o.measurement.status == "valid"
                    and not (
                        (o_item := by_id.get(o.exploration_id)) is not None
                        and o_item.status in ("retired", "rejected")
                    )
                    and (g := improvement_percent(o.measurement, base)) is not None
                    and g >= 0.5
                ),
                default=None,
            )
            cells: dict[str, _PreCell] = {}
            if base is not None:
                sfx = (
                    f" ({tr('control #{source}').format(source=base.source.exploration_id)})"
                    if base.source.exploration_id != BASELINE_ID
                    else ""
                )
                cells[BASELINE_ID] = _PreCell(
                    "baseline", base.value, format_overview_number(base.value), control_suffix=sfx
                )
            elif (bo := omap.get(BASELINE_ID)) is not None and bo.measurement.status == "failed":
                cells[BASELINE_ID] = _PreCell("static", static_cell=fail_c)
            for eid, o in omap.items():
                if eid == BASELINE_ID:
                    continue
                m = o.measurement
                if m.status == "failed":
                    cells[eid] = _PreCell("static", static_cell=fail_c, has_obs=True)
                    continue
                vs = format_overview_number(m.value) if m.value is not None else "—"
                if m.status == "reference":
                    rg = improvement_percent(m, base, allow_reference=True)
                    if rg is None or m.value is None:
                        cells[eid] = _PreCell(
                            "static", static_cell=_t(vs, COLOR_AMBER), has_obs=True
                        )
                    else:
                        cells[eid] = _PreCell(
                            "reference",
                            m.value,
                            vs,
                            format_improvement_percent(rg),
                            ref_styles=gain_tier_styles(gain_tier(rg, rg), is_reference=True),
                            has_obs=True,
                        )
                    continue
                g = improvement_percent(m, base)
                if g is None or m.value is None:
                    cells[eid] = _PreCell("static", static_cell=_t(vs, COLOR_SKY), has_obs=True)
                    continue
                it_obj = by_id.get(eid)
                is_excluded = it_obj is not None and it_obj.status in ("retired", "rejected")
                tier = (
                    classify_measurement_gain(it_obj, m, baselines=app.baselines, items_by_id=by_id)
                    if it_obj
                    else ("parent" if g > 0.05 else ("regressed" if g < -0.05 else "neutral"))
                )
                cells[eid] = _PreCell(
                    "valid",
                    m.value,
                    vs,
                    format_improvement_percent(g),
                    tier=tier,
                    is_winner=(
                        not is_excluded
                        and best_g is not None
                        and tier == "parent"
                        and abs(g - best_g) < 1e-6
                    ),
                    has_obs=True,
                )
            rows.append((k, omap, cells))
        conds.append(
            _BenchCond(
                cname,
                rows,
                next((it for it in n_items if it.exploration_id == BASELINE_ID), None),
                [it for it in n_items if it.exploration_id != BASELINE_ID],
            )
        )
    return _BenchSkel(by_id, m_lbls, s_lbls, inl, max_m, nw, m_hdr, conds)


def _metric_label(key: ComparisonKey, is_zh: bool, *, stacked: bool = False) -> Text:
    cond, metric, unit, direction = key
    ck = {"@click": f"app.open_metric_chart_png({cond!r}, {metric!r}, {unit!r}, {direction!r})"}
    lbl = _t(localize_metric_identifier(metric, is_zh=is_zh), Style(color=COLOR_BLUE, meta=ck))
    lbl.append("\n" if stacked else " ")
    if su := compact_metric_unit(unit):
        lbl.append(f"({su}) ", style=Style(dim=True, meta=ck))
    lbl.append("↑" if direction == "higher" else "↓", style=Style(color=COLOR_SKY, meta=ck))
    return lbl


def _node_label(
    details: ProgressDetails,
    item: ExplorationItem,
    by_id: dict[str, ExplorationItem],
    max_hint: int = 64,
    *,
    inline: bool = False,
) -> Text:
    app, eid = details.app, item.exploration_id or ""
    st = app.node_visual(item).status
    muted = eid == BASELINE_ID or st in ("retired", "rejected")
    nc = resolve_node_display_color(item, st, baselines=app.baselines, items_by_id=by_id)
    ck = {"@click": f"app.jump_to_node({eid!r}, 'experiment')"}
    lbl = Text(no_wrap=inline)
    lbl.append(
        f"#{eid}",
        style=Style(
            color=(None if muted else (nc if nc != "default" else COLOR_BLUE)),
            bold=not muted,
            dim=muted,
            meta=ck,
        ),
    )
    rn = app.tr("Baseline") if eid == BASELINE_ID else " ".join(item.name.split())
    if rn and max_hint >= 4:
        lbl.append(" " if inline else "\n")
        lbl.append(
            rn if inline else summarize_lead_text(rn, max_hint)[0], style=Style(dim=True, meta=ck)
        )
    return lbl


def active_prenode_activities(
    details: ProgressDetails,
) -> list[tuple[str, str, tuple[str, str] | None]]:
    app = details.app
    if app.is_completed_session:
        return []
    live, pnodes = app.show_live_progress, app.provisional_nodes
    pkeys = {(p.workgroup, p.agent) for p in pnodes}
    mmap = {(m.workgroup, m.agent): m for m in app.team_snapshot.members}
    rows: list[tuple[str, str, tuple[str, str] | None]] = []
    for p in pnodes:
        eff = effective_member_state(p.state, live=live, completed=False)
        if not live and eff not in ("quota_exhausted", "auth_required"):
            continue
        act = (
            app.team_graph.describe_member_activity(mm, eff)
            if (mm := mmap.get((p.workgroup, p.agent)))
            else provisional_step_label(p.step, app.language)
        )
        rows.append(
            (
                f"{localize_workgroup_name(p.workgroup, app.language, role=p.role)} ({p.agent})",
                act,
                (p.workgroup, p.agent),
            )
        )
    if live:
        for m in app.team_snapshot.members:
            if (
                (m.workgroup, m.agent) not in pkeys
                and m.state == "running"
                and m.step in ("study_environment", "check_reference_adoption", "resume_guidance")
                and not m.item_ids
            ):
                rows.append(
                    (
                        f"{localize_workgroup_name(m.workgroup, app.language, role=m.role)} ({m.agent})",
                        app.team_graph.describe_member_activity(m, "running"),
                        None,
                    )
                )
    return rows


def _render_explorations(
    details: ProgressDetails,
    items: list[ExplorationItem],
    prenodes: Sequence[tuple[str, str, tuple[str, str] | None]],
) -> list[RenderableType]:
    app, tr = details.app, details.app.tr
    counts: dict[str, int] = defaultdict(int)
    for it in items:
        counts[app.node_visual(it).status] += 1
    sub = "  ".join(
        [
            tr("{count} nodes").format(count=len(items)),
            *(f"{counts[s]} {app.status_bucket_label(s)}" for s in _STATUS_ORDER if counts.get(s)),
        ]
    )
    hd, exp = details.collapsible_section_heading(
        tr("Explorations"), section_key="overview:explorations", subtitle=sub
    )
    if not exp:
        return [hd]
    blocks: list[RenderableType] = [hd]
    ordered = sorted(
        items,
        key=lambda it: (
            0
            if it.exploration_id == BASELINE_ID
            else _STATUS_PRIO.get(app.node_visual(it).status, 99)
        ),
    )
    prim = [
        it
        for it in ordered
        if not (
            it.exploration_id != BASELINE_ID
            and app.node_visual(it).status in ("retired", "rejected")
        )
    ]
    unad = [
        it
        for it in ordered
        if it.exploration_id != BASELINE_ID
        and app.node_visual(it).status in ("retired", "rejected")
    ]
    if prim and len(unad) >= 4:
        _append_branch_rows(details, blocks, prim)
        uh, uexp = details.collapsible_section_heading(
            tr("Unadopted"),
            section_key="overview:explorations:unadopted",
            subtitle=str(len(unad)),
            default_expanded=(len(unad) <= 8),
            indent="  ",
        )
        blocks.extend((Text(""), uh))
        if uexp:
            _append_branch_rows(details, blocks, unad)
    elif ordered:
        _append_branch_rows(details, blocks, ordered)
    for actor, act, target in prenodes:
        row = ProseText("  ")
        row.append("∷ " if target else "◌ ", style=COLOR_BLUE)
        meta = (
            {"@click": f"app.jump_to_provisional({target[0]!r}, {target[1]!r})"} if target else None
        )
        row.append(actor, style=Style(color=COLOR_BLUE, bold=True, meta=meta))
        row.append(f"   {act}", style="dim")
        blocks.append(MaxWidthBlock(row, max_width=PROSE_MAX_WIDTH))
    return blocks


def _append_branch_rows(
    details: ProgressDetails, blocks: list[RenderableType], branch_items: list[ExplorationItem]
) -> None:
    app, tr = details.app, details.app.tr
    prev_b = False
    for idx, it in enumerate(branch_items):
        eid, vis = it.exploration_id or "", app.node_visual(it)
        st, muted = vis.status, vis.status in ("retired", "rejected")
        tab = (
            "experiment"
            if (it.measurements or it.experiment_summary or it.experiment_result)
            else "proposal-tab"
        )
        ck = {"@click": f"app.jump_to_node({eid!r}, {tab!r})"}
        s_line = _item_summary(details, it, st, tab)
        has_b = s_line is not None
        if idx > 0 and (prev_b or has_b):
            blocks.append(Text(""))
        prev_b = has_b

        row = ProseText("  ")
        row.append(
            f"{vis.glyph} ",
            style=("dim" if muted else (vis.color if vis.color != "default" else COLOR_BLUE)),
        )
        row.append(
            f"#{eid}",
            style=Style(color=(None if muted else COLOR_BLUE), bold=not muted, dim=muted, meta=ck),
        )
        if title := " ".join(it.name.split()):
            row.append(f"  {title}", style=Style(bold=(not muted and has_b), dim=muted, meta=ck))

        meta: list[Text | str] = []
        if eid == BASELINE_ID:
            meta.append(tr("Baseline"))
        elif ps := it.parent_exploration_ids:
            meta.append(
                "← "
                + (" ".join(f"#{p}" for p in ps[:3]) if len(ps) <= 3 else f"#{ps[0]} #{ps[1]} …")
            )
        if ob := compact_node_owner_badge(app, it, max_cells=38, include_account=True):
            meta.append(ob)
        if ns := app.node_inner_sessions.get(eid):
            live_s = any(s.live for s in ns)
            pre = (
                ("● 任务 " if live_s else "任务 ")
                if app.language == "zh"
                else ("● run " if live_s else "run ")
            )
            meta.append(
                Text(
                    f"{pre}{ns[0].name}{f' +{len(ns) - 1}' if len(ns) > 1 else ''}",
                    style=Style(
                        color=(COLOR_SKY if live_s else COLOR_BLUE),
                        meta={"@click": f"app.open_inner_session({ns[0].name!r}, {eid!r})"},
                    ),
                )
            )
        t = app.resolve_item_phase_timings(it, status=st, subphase=vis.subphase)
        if st == "experimenting":
            meta.append(
                tr("Running (est. {duration})").format(
                    duration=format_minute_duration(t.estimated_experiment_seconds)
                )
                if (
                    t.estimated_experiment_seconds
                    and t.estimated_experiment_seconds > 0
                    and not has_b
                )
                else app.status_phase_label(st)
            )
        elif vis.subphase is not None:
            meta.append(vis.label)
        elif st in ("queued_for_experiment", "pending_confirmation", "blocked"):
            meta.append(app.status_phase_label(st))
        if t.total_seconds > 0 or t.active_phase is not None:
            meta.append(format_minute_duration(t.total_seconds))
        row.append("   ", style="dim")
        for mi, part in enumerate(meta):
            if mi:
                row.append("  ", style="dim")
            row.append_text(part) if isinstance(part, Text) else row.append(part, style="dim")
        blocks.append(MaxWidthBlock(row, max_width=TABLE_MAX_WIDTH))
        if s_line is not None:
            blocks.append(OverviewNoteBlock(s_line, max_width=PROSE_MAX_WIDTH))


def _item_summary(
    details: ProgressDetails, item: ExplorationItem, status: DisplayStatus, tab: str
) -> Text | None:
    app, tr, eid = details.app, details.app.tr, item.exploration_id or ""
    muted = status in ("retired", "rejected")
    out = ProseText()
    if status == "reference":
        out.append(tr("Reference"), style=f"bold {COLOR_SKY}")
    pref = (
        (item.experiment_summary or item.analysis_summary or "")
        if status in ("experimenting", "queued_for_experiment")
        else (
            (
                item.checker_conclusion
                or item.branch_stop_reason
                or item.analysis_summary
                or item.experiment_summary
                or ""
            )
            if muted
            else (item.checker_conclusion or item.analysis_summary or item.experiment_summary or "")
        )
    )
    raw = _REDUNDANT_LEAD_RE.sub(
        "", strip_markdown_inline(localize_system_summary(pref, app.language))
    ).strip()
    if raw:
        snip, trunc = summarize_lead_text(raw, OVERVIEW_NOTE_CELLS)
        if out:
            out.append("  ", style="dim")
        out.append(snip, style=("dim" if muted else ""))
        if trunc:
            out.append("  ")
            out.append_text(
                format_action_button(tr("Details →"), action=f"app.jump_to_node({eid!r}, {tab!r})")
            )
        return out
    if item.measurements and (footer := app.graph.card_footer(item, status)).plain:
        if out:
            out.append("   ")
        out.append_text(footer)
        return out
    if item.branch_stop_reason:
        if out:
            out.append("  ", style="dim")
        out.append(
            summarize_lead_text(
                strip_markdown_inline(item.branch_stop_reason), OVERVIEW_NOTE_CELLS
            )[0],
            style="dim",
        )
        return out
    return out if out else None
