# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-wide `Overview` tab renderer for `ProgressDetails` (`Work progress` TUI).

Orchestrates progressive-disclosure `Overview` sections (pause diagnostics, cleanup warning, task
goal, host & compute slots, inner experiment pulse, subworkflows, and explorations) while delegating
read-only signature/model derivation to `overview_model.py` and benchmark comparison tables to
`overview_benchmark.py`:

    OverviewRenderContext --> overview_static_cache (head & exploration sections)
                          --> render_overview_benchmarks() (Y-mode & width-adaptive tables)
                          --> Group(*parts) for SelectableBody
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from rich.console import Group, RenderableType
from rich.style import Style
from rich.table import Table
from rich.text import Text

from forersi.reporting import BASELINE_ID, format_improvement_percent
from forersi.ui.tui.work_progress.graphs.team_cards import describe_member_activity
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_ROSE,
    COLOR_SKY,
    DisplayStatus,
    compact_metric_unit,
    compact_node_owner_badge,
    localize_system_summary,
)
from forersi.ui.tui.work_progress.panels.detail_widgets import (
    PROSE_MAX_WIDTH,
    TABLE_MAX_WIDTH,
    MaxWidthBlock,
    OverviewNoteBlock,
    ProseText,
    clean_inline_latex,
    format_action_button,
    format_inline_disclosure_button,
)
from forersi.ui.tui.work_progress.panels.overview_benchmark import render_overview_benchmarks
from forersi.ui.tui.work_progress.panels.overview_model import (
    OVERVIEW_NOTE_CELLS,
    OverviewRenderContext,
    PreNodeActivity,
    active_benchmark_conditions,
    build_overview_render_context,
    format_subworkflow_progress_text,
)
from forersi.ui.tui.work_progress.panels.text_format import (
    display_cell_len,
    format_overview_number,
    strip_markdown_inline,
    summarize_goal_preview,
    summarize_lead_text,
)
from forersi.ui.tui.work_progress.session.pause_recovery import render_overview_pause_card
from forersi.ui.tui.work_progress.session.resource_status import (
    HostResourceSnapshot,
    InnerExperimentPulse,
    ResourceTelemetrySnapshot,
    compact_deployment_summary,
)
from forersi.ui.tui.work_progress.session.subworkflows import InnerSessionSummary
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME
from forersi.workflow_runtimes.exploration_pool import format_minute_duration

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.panels.details import ProgressDetails
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = ["render_overview_view"]

_GOAL_COLLAPSE_CELLS = 168
_GOAL_PREVIEW_CELLS = 176
_REDUNDANT_NODE_LEAD_RE = re.compile(
    r"^(?:节点|Node)\s*#\d+(?:\s*[（(](?:父节点|Parents?|源自)\s*#[^）)]+[）)])?\s*[:：，,]?\s*",
    flags=re.IGNORECASE,
)
_OVERVIEW_STATUS_ORDER: tuple[DisplayStatus, ...] = (
    "mature",
    "experimenting",
    "queued_for_experiment",
    "blocked",
    "approved",
    "exploring",
    "pending_confirmation",
    "retired",
    "rejected",
)
_OVERVIEW_STATUS_PRIORITY: dict[str, int] = {
    status: idx + 1 for idx, status in enumerate(_OVERVIEW_STATUS_ORDER)
}


def render_overview_view(
    details: ProgressDetails,
    *,
    context: OverviewRenderContext | None = None,
) -> RenderableType:
    """Render a calm, progressive-disclosure executive overview for `ProgressDetails`.

    Called by `ProgressDetails.show_selection` with a prebuilt `OverviewRenderContext` (or
    standalone). Reuses `details.overview_static_cache` across benchmark Y-mode/chart toggles so
    unchanged sections preserve their rendered `MaxWidthBlock` caches without flicker.
    """
    app = details.app
    view = app.view
    snap = view.snapshot
    ctx = (
        context
        if context is not None
        else build_overview_render_context(
            details,
            describe_member=lambda member, state: describe_member_activity(
                member,
                state,
                snapshot=snap.team_snapshot,
                language=app.language,
                effective_items_by_id=view.effective_items_by_id,
            ),
        )
    )
    if ctx.is_empty:
        return Text(ctx.empty_placeholder, style="dim")

    items = snap.items
    active_conditions = active_benchmark_conditions(details)
    cached_static = details.overview_static_cache
    if cached_static is not None and cached_static[0] == ctx.static_key:
        head_parts, tail_parts = cached_static[1], cached_static[2]
    else:
        head_parts = _render_head_sections(details, ctx, items)
        tail_parts: list[RenderableType] = []
        if items or ctx.prenode_rows:
            tail_parts.extend(_render_explorations_section(details, items, ctx.prenode_rows))
        elif not ctx.goal and not head_parts:
            tail_parts.append(Text(ctx.empty_placeholder, style="dim"))
        details.overview_static_cache = (ctx.static_key, head_parts, tail_parts)

    parts: list[RenderableType] = list(head_parts)
    if active_conditions:
        measurement_blocks = render_overview_benchmarks(details, ctx, active_conditions, items)
        if measurement_blocks:
            if parts:
                parts.append(Text(""))
            parts.extend(measurement_blocks)
    if tail_parts:
        if parts:
            parts.append(Text(""))
        parts.extend(tail_parts)
    return Group(*parts)


# ----------------------------------------------------------------------
# Static head sections: pause card, cleanup, goal, host, pulse, subworkflows
# ----------------------------------------------------------------------


def _render_head_sections(
    details: ProgressDetails,
    ctx: OverviewRenderContext,
    items: Sequence[ExplorationItem],
) -> list[RenderableType]:
    parts: list[RenderableType] = []

    def _append_section(blocks: Sequence[RenderableType]) -> None:
        if not blocks:
            return
        if parts:
            parts.append(Text(""))
        parts.extend(blocks)

    if ctx.pause_diagnostic is not None and (
        ctx.pause_diagnostic.kind == "fault" or ctx.pause_diagnostic.has_more_detail
    ):
        _append_section(render_overview_pause_card(details, ctx.pause_diagnostic))

    _append_section(_render_cleanup_callout(details, items))

    if ctx.goal:
        _append_section(_render_goal_section(details, ctx.goal))

    if ctx.resources is not None:
        _append_section(_render_host_resources_section(details, ctx.resources, ctx.avail_width))

    if ctx.inner_pulse is not None:
        _append_section(_render_inner_pulse_section(details, ctx.inner_pulse, ctx.avail_width))

    if ctx.inner_sessions:
        _append_section(_render_subworkflows_section(details, ctx.inner_sessions, ctx.avail_width))

    return parts


def _render_cleanup_callout(
    details: ProgressDetails,
    items: Sequence[ExplorationItem],
) -> list[RenderableType]:
    app = details.app
    pending = [it.exploration_id for it in items if it.cleanup_pending and it.exploration_id]
    if not pending:
        return []
    warn = ProseText()
    warn.append(f"! {app.tr('Experiment cleanup unconfirmed')}  ", style=f"bold {COLOR_ROSE}")
    warn.append(
        app.tr("Verify jobs stopped before reusing resources: {nodes}").format(
            nodes=", ".join(f"#{eid}" for eid in pending)
        ),
        style=COLOR_ROSE,
    )
    return [MaxWidthBlock(warn, max_width=PROSE_MAX_WIDTH)]


def _render_goal_section(details: ProgressDetails, goal: str) -> list[RenderableType]:
    app = details.app
    heading, expanded = details.collapsible_section_heading(
        app.tr("Goal"),
        section_key="overview:goal",
    )
    blocks: list[RenderableType] = [heading]
    if not expanded:
        return blocks

    compact_goal = clean_inline_latex(" ".join(goal.split()))
    is_long = display_cell_len(compact_goal) > _GOAL_COLLAPSE_CELLS or goal.count("\n") >= 3
    if not is_long:
        blocks.append(
            MaxWidthBlock(ProseText(compact_goal), max_width=PROSE_MAX_WIDTH, indent="  ")
        )
        return blocks

    show_full = details.is_section_expanded("overview:goal_full", default=False)
    toggle_pill = format_inline_disclosure_button(
        expanded=show_full,
        expand_label=app.tr("Expand"),
        collapse_label=app.tr("Collapse"),
        action="toggle_section('overview:goal_full', False)",
    )
    if not show_full:
        preview = ProseText(summarize_goal_preview(compact_goal, _GOAL_PREVIEW_CELLS))
        preview.append("  ")
        preview.append_text(toggle_pill)
        blocks.append(MaxWidthBlock(preview, max_width=PROSE_MAX_WIDTH, indent="  "))
        return blocks

    blocks.append(
        MaxWidthBlock(details.cached_markdown(goal), max_width=PROSE_MAX_WIDTH, indent="  ")
    )
    collapse_line = Text("  ")
    collapse_line.append_text(toggle_pill)
    blocks.append(collapse_line)
    return blocks


def _append_host_telemetry_spans(
    line: ProseText,
    host: HostResourceSnapshot,
    tr: Callable[[str], str],
) -> None:
    host_bits = [part for part in (host.os_arch,) if part]
    if host.cpu_cores > 0:
        host_bits.append(
            tr("{cores} CPU cores (load {load:.1f})").format(
                cores=host.cpu_cores, load=host.load_1m
            )
            if host.load_1m is not None
            else tr("{cores} CPU cores").format(cores=host.cpu_cores)
        )
    elif host.load_1m is not None:
        host_bits.append(tr("load {load:.1f}").format(load=host.load_1m))
    if host.ram_total_gib is not None and host.ram_total_gib >= 1.0:
        if host.ram_available_gib is not None:
            host_bits.append(
                tr("RAM {avail:.0f} / {total:.0f} GiB avail").format(
                    avail=host.ram_available_gib,
                    total=host.ram_total_gib,
                )
            )
        else:
            host_bits.append(tr("{ram:.0f} GiB RAM").format(ram=host.ram_total_gib))
    if host.gpu_summary:
        host_bits.append(tr("GPU {gpu}").format(gpu=host.gpu_summary))
    if host_bits:
        line.append("  ".join(host_bits))

    if host.disk_total_gib > 0.0:
        if host_bits:
            line.append("  ", style="dim")
        free_ratio = max(0.0, min(1.0, host.disk_free_gib / host.disk_total_gib))
        disk_style = (
            f"bold {COLOR_ROSE}"
            if free_ratio <= 0.05
            else (COLOR_AMBER if free_ratio <= 0.15 else COLOR_GREEN)
        )
        line.append(
            tr("Disk {free:.1f} / {total:.1f} GiB free ({used:.0f}% used)").format(
                free=host.disk_free_gib,
                total=host.disk_total_gib,
                used=host.disk_used_pct,
            ),
            style=disk_style,
        )


def _render_host_resources_section(
    details: ProgressDetails,
    resources: ResourceTelemetrySnapshot,
    avail_width: int,
) -> list[RenderableType]:
    app = details.app
    host = resources.host
    has_slots = resources.configured_count > 0 or bool(resources.slots)
    has_deploy = bool(resources.deployment_summary)
    if not host.has_telemetry and not has_slots and not has_deploy:
        return []

    prose_cap = min(TABLE_MAX_WIDTH, avail_width)
    is_narrow = prose_cap < 58
    sec_title = (
        app.tr("Host & resources")
        if (is_narrow and app.language != "zh")
        else app.tr("Experiment host & resources")
    )
    if is_narrow:
        host_scope = (
            app.tr("SSH ({host})").format(host=host.remote_ssh_target)
            if host.remote_ssh_target
            else app.tr("Local")
        )
    else:
        host_scope = (
            app.tr("Remote host ({host})").format(host=host.remote_ssh_target)
            if host.remote_ssh_target
            else app.tr("Local machine")
        )
        if resources.is_delegated_inner and resources.source_session_name:
            host_scope = f"{host_scope}  {resources.source_session_name}"

    heading, expanded = details.collapsible_section_heading(
        sec_title,
        section_key="overview:resources",
        subtitle=host_scope,
    )
    blocks: list[RenderableType] = [heading]
    if not expanded:
        return blocks

    if host.has_telemetry:
        host_line = ProseText()
        _append_host_telemetry_spans(host_line, host, app.tr)
        blocks.append(MaxWidthBlock(host_line, max_width=prose_cap, indent="  "))

    if has_deploy:
        target_cap = max(44, min(88, prose_cap - 14))
        target_line = ProseText()
        target_line.append(f"{app.tr('Target environment')}  ", style="dim")
        target_line.append(
            compact_deployment_summary(resources.deployment_summary, max_chars=target_cap)
        )
        blocks.append(MaxWidthBlock(target_line, max_width=prose_cap, indent="  "))

    if has_slots:
        online = max(resources.online_count, resources.in_use_count)
        slot_line = ProseText()
        slot_line.append(f"{app.tr('Compute slots')}  ", style="dim")
        slot_line.append(
            app.tr("{busy}/{online} in use").format(busy=resources.in_use_count, online=online),
            style=f"bold {COLOR_GREEN}" if resources.in_use_count > 0 else COLOR_GREEN,
        )
        active_items = list(
            dict.fromkeys(
                f"#{slot.active_item_id}"
                for slot in resources.slots
                if slot.state == "in_use" and slot.active_item_id
            )
        )
        if active_items:
            shown = ", ".join(active_items[:6])
            if len(active_items) > 6:
                shown = f"{shown} +{len(active_items) - 6}"
            slot_line.append(f" ({shown})", style=COLOR_SKY)
        elif online > 0:
            slot_line.append(f" ({app.tr('{online} ready').format(online=online)})", style="dim")
        if resources.configured_count > online:
            slot_line.append(
                f"  {resources.configured_count - online} {app.tr('Standby')}",
                style="dim",
            )
        blocks.append(MaxWidthBlock(slot_line, max_width=prose_cap, indent="  "))

    return blocks


def _render_inner_pulse_section(
    details: ProgressDetails,
    pulse: InnerExperimentPulse,
    avail_width: int,
) -> list[RenderableType]:
    app = details.app
    subtitle = f"{pulse.session_name}   " + app.tr("{mature} mature / {total} nodes").format(
        mature=pulse.mature_count,
        total=pulse.total_count,
    )
    heading, expanded = details.collapsible_section_heading(
        app.tr("Live experiments"),
        section_key="overview:inner_pulse",
        subtitle=subtitle,
    )
    blocks: list[RenderableType] = [heading]
    if not expanded:
        return blocks

    ret_node = pulse.observing_candidate_id or ""
    open_action = f"app.open_inner_session({pulse.session_name!r}, {ret_node!r})"
    open_meta = {"@click": open_action}
    strip = ProseText()
    strip.append(f"● {pulse.session_name}", style=Style(color=COLOR_SKY, bold=True, meta=open_meta))
    if pulse.observing_candidate_id:
        strip.append("   ", style="dim")
        strip.append(
            app.tr("Active workflow #{cid}").format(cid=pulse.observing_candidate_id),
            style=Style(
                color=COLOR_BLUE,
                meta={"@click": f"app.jump_to_node({pulse.observing_candidate_id!r}, 'proposal')"},
            ),
        )
    stat_bits = [
        app.tr(tmpl).format(count=cnt)
        for cnt, tmpl in (
            (pulse.mature_count, "{count} mature"),
            (pulse.experimenting_count, "{count} running"),
            (pulse.pending_review_count, "{count} awaiting review"),
            (pulse.queued_count, "{count} queued"),
        )
        if cnt > 0
    ]
    if stat_bits:
        strip.append("   ", style="dim")
        strip.append("  ".join(stat_bits))
    strip.append("   ")
    strip.append_text(format_action_button(app.tr("Open experiments →"), action=open_action))
    blocks.append(MaxWidthBlock(strip, max_width=TABLE_MAX_WIDTH, indent="  "))

    if pulse.frontier_metrics:
        show_external = any(
            bool(r.vs_floor_summary or r.vs_target_summary) for r in pulse.frontier_metrics
        )
        mtable = Table(
            box=None,
            padding=(0, 2),
            collapse_padding=True,
            show_edge=False,
            header_style="dim",
        )
        mtable.add_column(app.tr("Condition / Metric"), no_wrap=True)
        mtable.add_column(app.tr("#0 Baseline"), justify="right", no_wrap=True)
        mtable.add_column(app.tr("Best valid"), justify="right", no_wrap=True)
        mtable.add_column(app.tr("Change"), justify="right", no_wrap=True)
        mtable.add_column(app.tr("Node"), no_wrap=True)
        if show_external:
            mtable.add_column(
                "外部参考差距" if app.language == "zh" else "External gap",
                no_wrap=True,
            )
        for row in pulse.frontier_metrics:
            unit_short = compact_metric_unit(row.unit) or row.unit
            unit_suffix = f" {unit_short}" if unit_short else ""
            label_txt = f"{row.condition} / {row.metric}" if row.condition else row.metric
            base_str = (
                f"{format_overview_number(row.baseline_value)}{unit_suffix}"
                if row.baseline_value is not None
                else "—"
            )
            best_str = f"{format_overview_number(row.best_value)}{unit_suffix}"
            if row.gain_pct is not None and abs(row.gain_pct) >= 0.05:
                gain_cell = Text(
                    format_improvement_percent(row.gain_pct),
                    style=f"bold {COLOR_GREEN}" if row.gain_pct > 0 else COLOR_ROSE,
                )
                best_style = f"bold {COLOR_GREEN}" if row.gain_pct > 0 else ""
            else:
                gain_cell = Text("—", style="dim")
                best_style = "dim" if row.best_item_id == BASELINE_ID else ""
            node_cell = Text(no_wrap=True)
            if row.best_item_id == BASELINE_ID:
                node_cell.append("#0", style="dim")
                if row.best_new_item_id and row.best_new_value is not None:
                    mark = "✓" if row.best_new_mature else "◌"
                    node_cell.append("  ", style="dim")
                    node_cell.append(
                        f"{app.tr('new')} {mark} #{row.best_new_item_id} ({format_overview_number(row.best_new_value)})",
                        style=Style(
                            color=COLOR_BLUE if row.best_new_mature else COLOR_SKY,
                            meta=open_meta,
                        ),
                    )
            elif row.best_item_mature:
                node_cell.append(
                    f"✓ #{row.best_item_id}",
                    style=Style(color=COLOR_GREEN, bold=True, meta=open_meta),
                )
            else:
                node_cell.append(
                    f"◌ #{row.best_item_id} ({app.tr('awaiting review')})",
                    style=Style(color=COLOR_SKY, meta=open_meta),
                )
            row_cells: list[RenderableType] = [
                Text(label_txt),
                Text(base_str, style="dim"),
                Text(best_str, style=best_style),
                gain_cell,
                node_cell,
            ]
            if show_external:
                ext_cell = Text(no_wrap=True)
                for prefix, summary, pct, fallback_style in (
                    ("Floor", row.vs_floor_summary, row.vs_floor_pct, COLOR_AMBER),
                    ("Target", row.vs_target_summary, row.vs_target_pct, "dim"),
                ):
                    if not summary:
                        continue
                    if ext_cell:
                        ext_cell.append(" | ", style="dim")
                    short_txt, _ = summarize_lead_text(summary, 52)
                    ext_cell.append(
                        f"{prefix} {short_txt}",
                        style=COLOR_GREEN if (pct is not None and pct >= 0.0) else fallback_style,
                    )
                if not ext_cell:
                    ext_cell.append("-", style="dim")
                row_cells.append(ext_cell)
            mtable.add_row(*row_cells)
        blocks.append(MaxWidthBlock(mtable, max_width=TABLE_MAX_WIDTH, indent="  "))

    if pulse.active_feed:
        feed_w = max(48, min(TABLE_MAX_WIDTH, avail_width) - 4)
        for feed in pulse.active_feed[:5]:
            if feed.status == "experimenting":
                glyph, st_lbl, st_color = "●", app.tr("Experimenting"), COLOR_SKY
            elif feed.status == "pending_confirmation":
                glyph, st_lbl, st_color = "◌", app.tr("Queued for review"), COLOR_SKY
            elif feed.has_valid_measurements:
                glyph, st_lbl, st_color = "◌", app.tr("Awaiting conclusion"), COLOR_SKY
            elif feed.status == "queued_for_experiment":
                glyph, st_lbl, st_color = "◷", app.tr("Queued for experiment"), COLOR_AMBER
            else:
                glyph, st_lbl, st_color = "●", app.tr("Exploring"), "dim"
            line = Text(no_wrap=True)
            line.append(
                f"{glyph} #{feed.item_id} ",
                style=Style(
                    color=st_color if st_color != "dim" else COLOR_BLUE,
                    bold=True,
                    meta=open_meta,
                ),
            )
            line.append(st_lbl, style=st_color)
            meta_bits: list[str] = []
            if feed.leased_units:
                meta_bits.append(", ".join(feed.leased_units))
            if feed.owner:
                meta_bits.append(
                    app.tr("0-token eval") if feed.owner == AUTO_EVAL_AGENT_NAME else feed.owner
                )
            if meta_bits:
                line.append(f" ({', '.join(meta_bits)})", style="dim")
            line.append("  ")
            rem = max(12, feed_w - display_cell_len(line.plain))
            line.append(summarize_lead_text(" ".join(feed.name.split()), rem)[0])
            blocks.append(MaxWidthBlock(line, max_width=TABLE_MAX_WIDTH, indent="  "))

    return blocks


def _render_subworkflows_section(
    details: ProgressDetails,
    inner_sessions: Sequence[InnerSessionSummary],
    avail_width: int,
) -> list[RenderableType]:
    app = details.app
    heading, expanded = details.collapsible_section_heading(
        app.tr("Subworkflows"),
        section_key="overview:inner_sessions",
        subtitle=app.tr("{count} runs").format(count=len(inner_sessions)),
    )
    blocks: list[RenderableType] = [heading]
    if not expanded:
        return blocks

    avail_w = min(TABLE_MAX_WIDTH, avail_width)
    open_w = display_cell_len(f"[{app.tr('Open →')}]")
    prepared: list[tuple[InnerSessionSummary, str, str, str, str, str]] = []
    max_name_w = max_wf_w = max_prog_w = 0
    for sess in inner_sessions:
        wf_label = (
            sess.workflow_name if sess.workflow_name and sess.workflow_name != sess.name else "—"
        )
        chain = " → ".join(f"#{nid}" for nid in sess.node_ids) if sess.node_ids else ""
        clean_nm = (
            " ".join(sess.primary_node_name.split())
            if (sess.node_ids and sess.primary_node_name)
            else ""
        )
        prog_txt = format_subworkflow_progress_text(
            app.tr,
            state=sess.state,
            node_count=sess.inner_node_count,
            mature_count=sess.inner_mature_count,
            knowledge_count=sess.knowledge_count,
        )
        action = f"app.open_inner_session({sess.name!r}, {(sess.primary_node_id or '')!r})"
        max_name_w = max(max_name_w, display_cell_len(f"  ● {sess.name}"))
        max_wf_w = max(max_wf_w, display_cell_len(wf_label))
        max_prog_w = max(max_prog_w, display_cell_len(prog_txt))
        prepared.append((sess, wf_label, chain, clean_nm, prog_txt, action))

    def _name_cell(sess: InnerSessionSummary, action: str, *, no_wrap: bool = False) -> Text:
        cell = Text("  ", no_wrap=no_wrap)
        cell.append(
            f"{'● ' if sess.live else '○ '}{sess.name}",
            style=Style(
                color=COLOR_SKY if sess.live else COLOR_BLUE,
                bold=True,
                meta={"@click": action},
            ),
        )
        return cell

    fixed_w = max_name_w + max_wf_w + max_prog_w + open_w
    if avail_w < 68 or fixed_w + 8 > avail_w:
        name_budget = max(12, avail_w - open_w - 2)
        for s_idx, (sess, wf_label, chain, _clean_nm, prog_txt, action) in enumerate(prepared):
            if s_idx > 0:
                blocks.append(Text(""))
            name_fitted = _name_cell(sess, action, no_wrap=True)
            name_fitted.truncate(name_budget, overflow="ellipsis", pad=True)
            top_grid = Table.grid(expand=False)
            top_grid.add_column(width=name_budget, no_wrap=True)
            top_grid.add_column(width=open_w, justify="right", no_wrap=True)
            top_grid.add_row(name_fitted, format_action_button(app.tr("Open →"), action=action))
            blocks.append(top_grid)
            sub_line = ProseText("    ")
            sub_line.append(prog_txt, style=COLOR_SKY if sess.live else "dim")
            if wf_label != "—":
                sub_line.append(f"  {wf_label}", style="dim")
            if chain:
                sub_line.append("  ")
                sub_line.append(chain, style=f"bold {COLOR_BLUE}" if sess.live else "dim")
            blocks.append(MaxWidthBlock(sub_line, max_width=avail_w))
        return blocks

    col_gap = 2 if fixed_w + 16 + 22 <= avail_w else 1
    node_budget = max(10, avail_w - fixed_w - 4 * (col_gap * 2))
    sess_table = Table(
        box=None,
        pad_edge=False,
        show_header=False,
        padding=(0, col_gap),
        expand=False,
    )
    for _ in range(5):
        sess_table.add_column(no_wrap=True)
    for sess, wf_label, chain, clean_nm, prog_txt, action in prepared:
        node_cell = Text(no_wrap=True)
        if chain:
            node_cell.append(chain, style=f"bold {COLOR_BLUE}" if sess.live else "dim")
            rem = node_budget - display_cell_len(chain) - 1
            if clean_nm and rem >= 4:
                node_cell.append(
                    f" {summarize_lead_text(clean_nm, rem)[0]}",
                    style="" if sess.live else "dim",
                )
        else:
            node_cell.append("—", style="dim")
        sess_table.add_row(
            _name_cell(sess, action),
            Text(wf_label, style="dim"),
            node_cell,
            Text(prog_txt, style=COLOR_SKY if sess.live else "dim"),
            format_action_button(app.tr("Open →"), action=action),
        )
    blocks.append(MaxWidthBlock(sess_table, max_width=avail_w))
    return blocks


# ----------------------------------------------------------------------
# Tail section: exploration branches & pre-node activities
# ----------------------------------------------------------------------


def _render_explorations_section(
    details: ProgressDetails,
    items: Sequence[ExplorationItem],
    prenode_rows: Sequence[PreNodeActivity],
) -> list[RenderableType]:
    app = details.app
    view = app.view
    status_counts: dict[str, int] = defaultdict(int)
    for item in items:
        status_counts[view.node_visual(item).status] += 1

    subtitle_parts = [app.tr("{count} nodes").format(count=len(items))]
    for status_key in _OVERVIEW_STATUS_ORDER:
        if count := status_counts.get(status_key, 0):
            subtitle_parts.append(f"{count} {view.status_bucket_label(status_key)}")
    exp_heading, exp_expanded = details.collapsible_section_heading(
        app.tr("Explorations"),
        section_key="overview:explorations",
        subtitle="  ".join(subtitle_parts),
    )
    blocks: list[RenderableType] = [exp_heading]
    if not exp_expanded:
        return blocks

    ordered_items = sorted(
        items,
        key=lambda it: (
            0
            if it.exploration_id == BASELINE_ID
            else _OVERVIEW_STATUS_PRIORITY.get(view.node_visual(it).status, 99),
        ),
    )
    primary_items: list[ExplorationItem] = []
    unadopted_items: list[ExplorationItem] = []
    for it in ordered_items:
        if it.exploration_id != BASELINE_ID and view.node_visual(it).status in (
            "retired",
            "rejected",
        ):
            unadopted_items.append(it)
        else:
            primary_items.append(it)

    if primary_items and len(unadopted_items) >= 4:
        _append_branch_rows(details, blocks, primary_items)
        blocks.append(Text(""))
        unadopted_heading, unadopted_expanded = details.collapsible_section_heading(
            app.tr("Unadopted"),
            section_key="overview:explorations:unadopted",
            subtitle=str(len(unadopted_items)),
            default_expanded=len(unadopted_items) <= 8,
            indent="  ",
        )
        blocks.append(unadopted_heading)
        if unadopted_expanded:
            _append_branch_rows(details, blocks, unadopted_items)
    elif ordered_items:
        _append_branch_rows(details, blocks, ordered_items)

    for pre in prenode_rows:
        row = ProseText("  ")
        row.append("∷ " if pre.provisional_target is not None else "◌ ", style=COLOR_BLUE)
        click_meta = (
            {
                "@click": (
                    f"app.jump_to_provisional({pre.provisional_target[0]!r}, "
                    f"{pre.provisional_target[1]!r})"
                )
            }
            if pre.provisional_target is not None
            else None
        )
        row.append(pre.actor, style=Style(color=COLOR_BLUE, bold=True, meta=click_meta))
        row.append(f"   {pre.activity}", style="dim")
        blocks.append(MaxWidthBlock(row, max_width=PROSE_MAX_WIDTH))

    return blocks


def _append_branch_rows(
    details: ProgressDetails,
    blocks: list[RenderableType],
    branch_items: Sequence[ExplorationItem],
) -> None:
    app = details.app
    view = app.view
    snap = view.snapshot
    distinct_conds = {cond for cond, *_ in snap.comparable_groups}
    prev_had_body = False
    for idx, item in enumerate(branch_items):
        eid = item.exploration_id or ""
        vis = view.node_visual(item)
        status = vis.status
        muted = status in ("retired", "rejected")
        target_tab = (
            "experiment"
            if (item.measurements or item.experiment_summary or item.experiment_result)
            else "proposal-tab"
        )
        click = {"@click": f"app.jump_to_node({eid!r}, {target_tab!r})"}

        summary_line = _format_item_summary(
            details,
            item,
            status,
            target_tab=target_tab,
            distinct_condition_count=len(distinct_conds),
        )
        has_body = summary_line is not None
        if idx > 0 and (prev_had_body or has_body):
            blocks.append(Text(""))
        prev_had_body = has_body

        glyph_style = "dim" if muted else (vis.color if vis.color != "default" else COLOR_BLUE)
        row = ProseText("  ")
        row.append(f"{vis.glyph} ", style=glyph_style)
        row.append(
            f"#{eid}",
            style=Style(color=None if muted else COLOR_BLUE, bold=not muted, dim=muted, meta=click),
        )
        if clean_title := " ".join(item.name.split()):
            row.append(
                f"  {clean_title}",
                style=Style(bold=not muted and has_body, dim=muted, meta=click),
            )

        meta_parts: list[Text | str] = []
        if eid == BASELINE_ID:
            meta_parts.append(app.tr("Baseline"))
        elif item.parent_exploration_ids:
            parents = item.parent_exploration_ids
            lineage = (
                " ".join(f"#{pid}" for pid in parents[:3])
                if len(parents) <= 3
                else " ".join(f"#{pid}" for pid in parents[:2]) + " …"
            )
            meta_parts.append(f"← {lineage}")
        if owner_badge := compact_node_owner_badge(app, item, max_cells=38, include_account=True):
            meta_parts.append(owner_badge)
        if node_sessions := snap.node_inner_sessions.get(eid):
            any_live = any(sess.live for sess in node_sessions)
            prefix = (
                ("● 任务 " if any_live else "任务 ")
                if app.language == "zh"
                else ("● run " if any_live else "run ")
            )
            more = f" +{len(node_sessions) - 1}" if len(node_sessions) > 1 else ""
            sess_click = {"@click": f"app.open_inner_session({node_sessions[0].name!r}, {eid!r})"}
            meta_parts.append(
                Text(
                    f"{prefix}{node_sessions[0].name}{more}",
                    style=Style(color=COLOR_SKY if any_live else COLOR_BLUE, meta=sess_click),
                )
            )

        subphase = vis.subphase
        timings = view.resolve_item_phase_timings(item, status=status, subphase=subphase)
        # Single-channel status rule: leading glyph encodes primary status and `#pause-bar` encodes
        # session pause; append text only when a specific sub-phase adds new truth.
        phase_qualifier = ""
        if status == "experimenting":
            if timings.estimated_experiment_seconds and not has_body:
                phase_qualifier = app.tr("Running (est. {duration})").format(
                    duration=format_minute_duration(timings.estimated_experiment_seconds)
                )
            else:
                phase_qualifier = view.status_phase_label(status, app.language)
        elif subphase is not None:
            phase_qualifier = vis.label
        elif status in ("queued_for_experiment", "pending_confirmation", "blocked"):
            phase_qualifier = view.status_phase_label(status, app.language)
        if phase_qualifier:
            meta_parts.append(phase_qualifier)
        if timings.total_seconds > 0 or timings.active_phase is not None:
            meta_parts.append(format_minute_duration(timings.total_seconds))

        row.append("   ", style="dim")
        for m_idx, part in enumerate(meta_parts):
            if m_idx > 0:
                row.append("  ", style="dim")
            if isinstance(part, Text):
                row.append_text(part)
            else:
                row.append(part, style="dim")
        blocks.append(MaxWidthBlock(row, max_width=TABLE_MAX_WIDTH))

        if summary_line is not None:
            blocks.append(OverviewNoteBlock(summary_line, max_width=PROSE_MAX_WIDTH))


def _format_item_summary(
    details: ProgressDetails,
    item: ExplorationItem,
    status: DisplayStatus,
    *,
    target_tab: str,
    distinct_condition_count: int,
) -> Text | None:
    app = details.app
    eid = item.exploration_id or ""
    muted = status in ("retired", "rejected")
    summary = ProseText()
    if item.adopted_conditions:
        if distinct_condition_count > 1 or len(item.adopted_conditions) > 1:
            adopted_label = app.tr("Adopted {conditions}").format(
                conditions=", ".join(item.adopted_conditions)
            )
        else:
            adopted_label = "已采纳" if app.language == "zh" else "Adopted"
        summary.append(adopted_label, style=f"bold {COLOR_GREEN}")

    preferred_note = (
        (item.experiment_summary or item.analysis_summary or "")
        if status in ("experimenting", "queued_for_experiment")
        else (
            (item.branch_stop_reason or item.analysis_summary or item.experiment_summary or "")
            if muted
            else (item.analysis_summary or item.experiment_summary or "")
        )
    )
    localized_note = localize_system_summary(preferred_note, app.language)
    raw_note = _REDUNDANT_NODE_LEAD_RE.sub("", strip_markdown_inline(localized_note)).strip()
    if raw_note:
        snippet, truncated = summarize_lead_text(raw_note, OVERVIEW_NOTE_CELLS)
        if summary:
            summary.append("  ", style="dim")
        summary.append(snippet, style="dim" if muted else "")
        if truncated:
            summary.append("  ")
            summary.append_text(
                format_action_button(
                    app.tr("Details →"),
                    action=f"app.jump_to_node({eid!r}, {target_tab!r})",
                )
            )
        return summary

    if item.measurements:
        # Measured rows keep their semantic colors on unadopted nodes, matching graph cards.
        footer = app.graph.card_footer(item, status)
        if footer.plain:
            if summary:
                summary.append("   ")
            summary.append_text(footer)
            return summary
    if item.branch_stop_reason:
        snippet, _ = summarize_lead_text(
            strip_markdown_inline(item.branch_stop_reason), OVERVIEW_NOTE_CELLS
        )
        if summary:
            summary.append("  ", style="dim")
        summary.append(snippet, style="dim")
        return summary
    return summary if summary else None
