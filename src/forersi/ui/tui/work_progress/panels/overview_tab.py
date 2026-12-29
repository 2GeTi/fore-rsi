# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-wide `Overview` tab renderer for `ProgressDetails` (`Work progress` TUI)."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from rich.console import Group, RenderableType
from rich.style import Style
from rich.table import Table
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
from forersi.ui.tui.work_progress.graphs.team_cards import describe_member_activity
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
from forersi.ui.tui.work_progress.session.pause_recovery import render_overview_pause_card
from forersi.ui.tui.work_progress.session.resource_status import (
    HostResourceSnapshot,
    InnerExperimentPulse,
    ResourceTelemetrySnapshot,
    compact_deployment_summary,
)
from forersi.ui.tui.work_progress.session.team_snapshot import effective_member_state
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME
from forersi.workflow_runtimes.exploration_pool import format_minute_duration

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.panels.details import ProgressDetails
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = [
    "OVERVIEW_NOTE_CELLS",
    "active_prenode_activities",
    "build_measurement_color_legend",
    "format_subworkflow_progress_text",
    "render_overview_view",
]

GOAL_COLLAPSE_CELLS = 168
GOAL_PREVIEW_CELLS = 176
OVERVIEW_NOTE_CELLS = 168
REDUNDANT_NODE_LEAD_RE = re.compile(
    r"^(?:节点|Node)\s*#\d+(?:\s*[（(](?:父节点|Parents?|源自)\s*#[^）)]+[）)])?\s*[:：，,]?\s*",
    flags=re.IGNORECASE,
)

OVERVIEW_STATUS_ORDER: tuple[DisplayStatus, ...] = (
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
OVERVIEW_STATUS_PRIORITY: dict[str, int] = {
    status: idx + 1 for idx, status in enumerate(OVERVIEW_STATUS_ORDER)
}


def render_overview_view(details: ProgressDetails) -> RenderableType:
    """Render a calm, progressive-disclosure executive overview."""
    app = details.app
    items: list[ExplorationItem] = app.items
    goal = clean_goal_display(app.task_goal)
    pause_diag = app.current_pause_diagnostic()
    pause_target = app.resolve_pause_alerts().active_bar_target
    diag_for_overview = pause_target.diagnostic if pause_target is not None else pause_diag
    is_root = getattr(app, "is_root_view", True)
    inner_sessions = getattr(app, "root_inner_sessions", ()) if is_root else ()
    resources: ResourceTelemetrySnapshot | None = getattr(app, "resource_telemetry", None)
    has_resources = resources is not None and (
        resources.host.has_telemetry
        or resources.configured_count > 0
        or bool(resources.slots)
        or bool(resources.deployment_summary)
    )
    if (
        not goal
        and not items
        and not inner_sessions
        and diag_for_overview is None
        and not has_resources
    ):
        return Text(app.empty_message(), style="dim")

    active_conditions = active_benchmark_conditions(details)
    inner_pulse = app.inner_experiment_pulse if is_root else None
    prenode_rows = tuple(active_prenode_activities(details))
    static_section_sig = tuple(
        (k, v)
        for k, v in sorted(details.section_states.items())
        if not k.startswith("overview:benchmark")
    )
    baseline_sig = tuple(
        (key, base.value, base.source.exploration_id) for key, base in sorted(app.baselines.items())
    )
    acct_sig = (
        app.team_snapshot.oauth_pools,
        tuple(
            (m.workgroup, m.agent, m.account_profile, m.account_label)
            for m in app.team_snapshot.members
        ),
    )
    static_key = (
        app.session_directory,
        is_root,
        app.language,
        details.available_content_width(),
        goal,
        diag_for_overview,
        tuple(app.report_paths),
        tuple(items),
        baseline_sig,
        acct_sig,
        resources,
        inner_pulse,
        inner_sessions,
        prenode_rows,
        app.show_live_progress,
        round(app.usage_summary.active_seconds or 0.0) // 60,
        app.active_nodes_timing_signature(include_minutes=True),
        static_section_sig,
    )
    cached_static = details.overview_static_cache
    if cached_static is not None and cached_static[0] == static_key:
        head_parts, tail_parts = cached_static[1], cached_static[2]
    else:
        head_parts = []
        # Section 0: Collapsible pause & fault diagnostic card when an untruncated reason exists.
        if diag_for_overview is not None and (
            diag_for_overview.kind == "fault" or diag_for_overview.has_more_detail
        ):
            head_parts.extend(render_overview_pause_card(details, diag_for_overview))

        # Section 1: Actionable resource-cleanup callout (shown only when active).
        pending_cleanup = [
            item.exploration_id for item in items if item.cleanup_pending and item.exploration_id
        ]
        if pending_cleanup:
            if head_parts:
                head_parts.append(Text(""))
            warn = ProseText()
            warn.append(
                f"! {app.tr('Experiment cleanup unconfirmed')}  ",
                style=f"bold {COLOR_ROSE}",
            )
            node_list = ", ".join(f"#{eid}" for eid in pending_cleanup)
            warn.append(
                app.tr("Verify jobs stopped before reusing resources: {nodes}").format(
                    nodes=node_list
                ),
                style=COLOR_ROSE,
            )
            head_parts.append(MaxWidthBlock(warn, max_width=PROSE_MAX_WIDTH))

        # Section 2: Collapsible task goal (major section fold + inline preview/full toggle when long).
        if goal:
            if head_parts:
                head_parts.append(Text(""))
            goal_heading, goal_sec_expanded = details.collapsible_section_heading(
                app.tr("Goal"),
                section_key="overview:goal",
            )
            head_parts.append(goal_heading)
            if goal_sec_expanded:
                compact_goal = clean_inline_latex(" ".join(goal.split()))
                is_long_goal = (
                    display_cell_len(compact_goal) > GOAL_COLLAPSE_CELLS or goal.count("\n") >= 3
                )
                if not is_long_goal:
                    head_parts.append(
                        MaxWidthBlock(
                            ProseText(compact_goal), max_width=PROSE_MAX_WIDTH, indent="  "
                        )
                    )
                elif not details.is_section_expanded("overview:goal_full", default=False):
                    snippet = summarize_goal_preview(compact_goal, GOAL_PREVIEW_CELLS)
                    preview = ProseText(snippet)
                    preview.append("  ")
                    preview.append_text(
                        format_inline_disclosure_button(
                            expanded=False,
                            expand_label=app.tr("Expand"),
                            collapse_label=app.tr("Collapse"),
                            action="app.toggle_section('overview:goal_full', False)",
                        )
                    )
                    head_parts.append(
                        MaxWidthBlock(preview, max_width=PROSE_MAX_WIDTH, indent="  ")
                    )
                else:
                    head_parts.append(
                        MaxWidthBlock(
                            details.cached_markdown(goal), max_width=PROSE_MAX_WIDTH, indent="  "
                        )
                    )
                    collapse_line = Text("  ")
                    collapse_line.append_text(
                        format_inline_disclosure_button(
                            expanded=True,
                            expand_label=app.tr("Expand"),
                            collapse_label=app.tr("Collapse"),
                            action="app.toggle_section('overview:goal_full', False)",
                        )
                    )
                    head_parts.append(collapse_line)

        # Section 2.1: Compact experiment host & compute slot watermarks (remote SSH or local host).
        if has_resources and resources is not None:
            resource_blocks = _render_overview_host_resources(details, resources)
            if resource_blocks:
                if head_parts:
                    head_parts.append(Text(""))
                head_parts.extend(resource_blocks)

        # Section 2a: Live inner experiment dashboard on Workflow-layer outer RSI sessions.
        if inner_pulse is not None:
            if head_parts:
                head_parts.append(Text(""))
            head_parts.extend(render_inner_experiment_pulse(details, inner_pulse))

        # Section 2b: Subordinate subworkflows and task sessions.
        if inner_sessions:
            if head_parts:
                head_parts.append(Text(""))
            inner_heading, inner_expanded = details.collapsible_section_heading(
                app.tr("Subworkflows"),
                section_key="overview:inner_sessions",
                subtitle=app.tr("{count} runs").format(count=len(inner_sessions)),
            )
            head_parts.append(inner_heading)
            if inner_expanded:
                avail_w = min(TABLE_MAX_WIDTH, details.available_content_width())
                prepared_rows: list[tuple[Text, Text, str, str, bool, Text, Text]] = []
                max_name_w = 0
                max_wf_w = 0
                max_prog_w = 0
                open_label = f"[{app.tr('Open →')}]"
                open_w = display_cell_len(open_label)
                for sess in inner_sessions:
                    ret_node = sess.primary_node_id or ""
                    click_meta = {"@click": f"app.open_inner_session({sess.name!r}, {ret_node!r})"}
                    name_txt = f"  {'● ' if sess.live else '○ '}{sess.name}"
                    max_name_w = max(max_name_w, display_cell_len(name_txt))
                    name_cell = Text("  ")
                    name_cell.append(
                        name_txt[2:],
                        style=Style(
                            color=COLOR_SKY if sess.live else COLOR_BLUE,
                            bold=True,
                            meta=click_meta,
                        ),
                    )
                    wf_label = (
                        sess.workflow_name
                        if sess.workflow_name and sess.workflow_name != sess.name
                        else "—"
                    )
                    max_wf_w = max(max_wf_w, display_cell_len(wf_label))
                    wf_cell = Text(wf_label, style="dim")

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
                    max_prog_w = max(max_prog_w, display_cell_len(prog_txt))
                    prog_cell = Text(prog_txt, style=COLOR_SKY if sess.live else "dim")
                    open_cell = format_action_button(
                        app.tr("Open →"),
                        action=f"app.open_inner_session({sess.name!r}, {ret_node!r})",
                    )
                    prepared_rows.append(
                        (name_cell, wf_cell, chain, clean_nm, sess.live, prog_cell, open_cell)
                    )

                fixed_w = max_name_w + max_wf_w + max_prog_w + open_w
                if avail_w < 68 or fixed_w + 8 > avail_w:
                    for s_idx, (
                        name_cell,
                        wf_cell,
                        chain,
                        _clean_nm,
                        is_live,
                        prog_cell,
                        open_cell,
                    ) in enumerate(prepared_rows):
                        if s_idx > 0:
                            head_parts.append(Text(""))
                        top_grid = Table.grid(expand=False)
                        name_budget = max(12, avail_w - open_w - 2)
                        name_fitted = name_cell.copy()
                        name_fitted.no_wrap = True
                        name_fitted.truncate(name_budget, overflow="ellipsis", pad=True)
                        top_grid.add_column(width=name_budget, no_wrap=True)
                        top_grid.add_column(width=open_w, justify="right", no_wrap=True)
                        top_grid.add_row(name_fitted, open_cell)
                        head_parts.append(top_grid)
                        sub_line = ProseText("    ")
                        sub_line.append_text(prog_cell)
                        if wf_cell.plain != "—":
                            sub_line.append(f"  {wf_cell.plain}", style="dim")
                        if chain:
                            sub_line.append("  ")
                            sub_line.append(chain, style=f"bold {COLOR_BLUE}" if is_live else "dim")
                        head_parts.append(MaxWidthBlock(sub_line, max_width=avail_w))
                else:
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
                    for (
                        name_cell,
                        wf_cell,
                        chain,
                        clean_nm,
                        is_live,
                        prog_cell,
                        open_cell,
                    ) in prepared_rows:
                        node_cell = Text(no_wrap=True)
                        if chain:
                            node_cell.append(
                                chain, style=f"bold {COLOR_BLUE}" if is_live else "dim"
                            )
                            rem = node_budget - display_cell_len(chain) - 1
                            if clean_nm and rem >= 4:
                                nm_snip, _ = summarize_lead_text(clean_nm, rem)
                                node_cell.append(f" {nm_snip}", style="" if is_live else "dim")
                        else:
                            node_cell.append("—", style="dim")
                        sess_table.add_row(name_cell, wf_cell, node_cell, prog_cell, open_cell)
                    head_parts.append(MaxWidthBlock(sess_table, max_width=avail_w))

        # Section 4: Complete exploration progress ordered by status and distinguished by color.
        tail_parts = []
        if items or prenode_rows:
            tail_parts.extend(render_overview_explorations(details, items, prenode_rows))
        elif not goal and not head_parts:
            tail_parts.append(Text(app.empty_message(), style="dim"))
        details.overview_static_cache = (static_key, head_parts, tail_parts)

    parts: list[RenderableType] = list(head_parts)
    # Section 3: Condition-grouped benchmark tables (shown when numeric measurements exist).
    if active_conditions:
        measurement_blocks = render_overview_measurements(details, active_conditions, items)
        if measurement_blocks:
            if parts:
                parts.append(Text(""))
            parts.extend(measurement_blocks)
    if tail_parts:
        if parts:
            parts.append(Text(""))
        parts.extend(tail_parts)

    return Group(*parts)


def _append_host_telemetry_spans(
    line: ProseText,
    host: HostResourceSnapshot,
    tr: Callable[[str], str],
) -> None:
    """Append localized CPU/load, RAM, GPU, and color-coded disk headroom onto `line`."""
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


def _render_overview_host_resources(
    details: ProgressDetails,
    resources: ResourceTelemetrySnapshot,
) -> list[RenderableType]:
    """Render a compact 1-to-2-line experiment host & compute-slot watermark strip on `Overview`."""
    app = details.app
    host = resources.host
    has_slots = resources.configured_count > 0 or bool(resources.slots)
    has_deploy = bool(resources.deployment_summary)
    if not host.has_telemetry and not has_slots and not has_deploy:
        return []

    prose_cap = min(TABLE_MAX_WIDTH, details.available_content_width())
    is_narrow = prose_cap < 58
    if is_narrow:
        sec_title = (
            app.tr("Host & resources")
            if app.language != "zh"
            else app.tr("Experiment host & resources")
        )
        host_scope = (
            app.tr("SSH ({host})").format(host=host.remote_ssh_target)
            if host.remote_ssh_target
            else app.tr("Local")
        )
    else:
        sec_title = app.tr("Experiment host & resources")
        host_scope = (
            app.tr("Remote host ({host})").format(host=host.remote_ssh_target)
            if host.remote_ssh_target
            else app.tr("Local machine")
        )
    if resources.is_delegated_inner and resources.source_session_name and not is_narrow:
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
        busy_style = f"bold {COLOR_GREEN}" if resources.in_use_count > 0 else COLOR_GREEN
        slot_line.append(
            app.tr("{busy}/{online} in use").format(
                busy=resources.in_use_count,
                online=online,
            ),
            style=busy_style,
        )
        active_items: list[str] = []
        for slot in resources.slots:
            if slot.state == "in_use" and slot.active_item_id:
                tag = f"#{slot.active_item_id}"
                if tag not in active_items:
                    active_items.append(tag)
        if active_items:
            shown = ", ".join(active_items[:6])
            if len(active_items) > 6:
                shown = f"{shown} +{len(active_items) - 6}"
            slot_line.append(f" ({shown})", style=COLOR_SKY)
        elif online > 0:
            slot_line.append(
                f" ({app.tr('{online} ready').format(online=online)})",
                style="dim",
            )
        if resources.configured_count > online:
            standby_cnt = resources.configured_count - online
            slot_line.append(
                f"  {standby_cnt} {app.tr('Standby')}",
                style="dim",
            )
        blocks.append(MaxWidthBlock(slot_line, max_width=prose_cap, indent="  "))
    return blocks


def format_subworkflow_progress_text(
    tr: Callable[[str], str],
    *,
    state: str,
    node_count: int,
    mature_count: int,
    knowledge_count: int,
) -> str:
    """Format localized `<state>  <N> nodes (<M> mature)  <K> articles` subworkflow summary."""
    state_labels = {
        "running": tr("Running"),
        "stopped": tr("Paused"),
        "paused": tr("Paused"),
        "completed": tr("Completed"),
        "failed": tr("Failed"),
        "interrupted": tr("Interrupted"),
    }
    progress_parts = [state_labels.get(state, state or "—")]
    if node_count > 0:
        counts_text = (
            tr("{total} nodes ({mature} mature)").format(total=node_count, mature=mature_count)
            if mature_count > 0
            else tr("{total} nodes").format(total=node_count)
        )
        progress_parts.append(counts_text)
    if knowledge_count > 0:
        progress_parts.append(tr("{count} articles").format(count=knowledge_count))
    return "  ".join(progress_parts)


def build_measurement_color_legend(
    tr: Callable[[str], str],
    *,
    max_width: int | None = None,
) -> Text:
    """Build a quiet color legend (`有效提升`, `快筛参考`, `回退/失败`), compacting or wrapping when narrow."""
    full_specs = (
        (COLOR_GREEN, tr("Improved")),
        (COLOR_AMBER, tr("Screen reference")),
        (COLOR_ROSE, tr("Regressed / failed")),
    )
    compact_specs = (
        (COLOR_GREEN, tr("Improved")),
        (COLOR_AMBER, tr("Screen")),
        (COLOR_ROSE, tr("Regressed")),
    )

    def _assemble_single(specs: tuple[tuple[str, str], ...], sep: str) -> Text:
        out = Text(no_wrap=True)
        for idx, (color, lbl) in enumerate(specs):
            if idx > 0:
                out.append(sep)
            out.append("● ", style=color)
            out.append(lbl, style="dim")
        return out

    full_line = _assemble_single(full_specs, "   ")
    if max_width is None or display_cell_len(full_line.plain) <= max_width:
        return full_line
    for specs, sep in ((full_specs, "  "), (compact_specs, "  "), (compact_specs, " ")):
        cand = _assemble_single(specs, sep)
        if display_cell_len(cand.plain) <= max_width:
            return cand

    wrapped = Text(no_wrap=True)
    cur_w = 0
    for idx, (color, lbl) in enumerate(compact_specs):
        item_w = 2 + display_cell_len(lbl)
        if idx > 0:
            if cur_w + 2 + item_w <= max_width:
                wrapped.append("  ")
                cur_w += 2
            else:
                wrapped.append("\n  ")
                cur_w = 0
        wrapped.append("● ", style=color)
        wrapped.append(lbl, style="dim")
        cur_w += item_w
    return wrapped


def render_inner_experiment_pulse(
    details: ProgressDetails,
    pulse: InnerExperimentPulse,
) -> list[RenderableType]:
    """Render live inner experiment frontier metrics, GPU slots, and active runs on Workflow-layer `Overview`."""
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
    open_meta = {"@click": f"app.open_inner_session({pulse.session_name!r}, {ret_node!r})"}
    strip = ProseText()
    strip.append(
        f"● {pulse.session_name}",
        style=Style(color=COLOR_SKY, bold=True, meta=open_meta),
    )
    if pulse.observing_candidate_id:
        strip.append("   ", style="dim")
        strip.append(
            app.tr("Active workflow #{cid}").format(cid=pulse.observing_candidate_id),
            style=Style(
                color=COLOR_BLUE,
                meta={"@click": f"app.jump_to_node({pulse.observing_candidate_id!r}, 'proposal')"},
            ),
        )
    stat_bits: list[str] = []
    if pulse.mature_count > 0:
        stat_bits.append(app.tr("{count} mature").format(count=pulse.mature_count))
    if pulse.experimenting_count > 0:
        stat_bits.append(app.tr("{count} running").format(count=pulse.experimenting_count))
    if pulse.pending_review_count > 0:
        stat_bits.append(app.tr("{count} awaiting review").format(count=pulse.pending_review_count))
    if pulse.queued_count > 0:
        stat_bits.append(app.tr("{count} queued").format(count=pulse.queued_count))
    if stat_bits:
        strip.append("   ", style="dim")
        strip.append("  ".join(stat_bits))
    strip.append("   ")
    strip.append_text(
        format_action_button(
            app.tr("Open experiments →"),
            action=f"app.open_inner_session({pulse.session_name!r}, {ret_node!r})",
        )
    )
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
                gain_style = f"bold {COLOR_GREEN}" if row.gain_pct > 0 else COLOR_ROSE
                gain_cell = Text(format_improvement_percent(row.gain_pct), style=gain_style)
                best_style = f"bold {COLOR_GREEN}" if row.gain_pct > 0 else ""
            else:
                gain_cell = Text("—", style="dim")
                best_style = "dim" if row.best_item_id == BASELINE_ID else ""
            node_cell = Text(no_wrap=True)
            if row.best_item_id == BASELINE_ID:
                node_cell.append("#0", style="dim")
                if row.best_new_item_id and row.best_new_value is not None:
                    mark = "✓" if row.best_new_mature else "◌"
                    new_val = format_overview_number(row.best_new_value)
                    node_cell.append("  ", style="dim")
                    node_cell.append(
                        f"{app.tr('new')} {mark} #{row.best_new_item_id} ({new_val})",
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
                if row.vs_floor_summary:
                    floor_style = (
                        COLOR_GREEN
                        if (row.vs_floor_pct is not None and row.vs_floor_pct >= 0.0)
                        else COLOR_AMBER
                    )
                    floor_short, _ = summarize_lead_text(row.vs_floor_summary, 52)
                    ext_cell.append(f"Floor {floor_short}", style=floor_style)
                if row.vs_target_summary:
                    if ext_cell:
                        ext_cell.append(" | ", style="dim")
                    target_style = (
                        COLOR_GREEN
                        if (row.vs_target_pct is not None and row.vs_target_pct >= 0.0)
                        else "dim"
                    )
                    target_short, _ = summarize_lead_text(row.vs_target_summary, 52)
                    ext_cell.append(f"Target {target_short}", style=target_style)
                if not ext_cell:
                    ext_cell.append("-", style="dim")
                row_cells.append(ext_cell)
            mtable.add_row(*row_cells)
        blocks.append(MaxWidthBlock(mtable, max_width=TABLE_MAX_WIDTH, indent="  "))

    if pulse.active_feed:
        avail_w = max(48, min(TABLE_MAX_WIDTH, details.available_content_width()) - 4)
        for feed in pulse.active_feed[:5]:
            line = Text(no_wrap=True)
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
            line.append(
                f"{glyph} #{feed.item_id} ",
                style=Style(
                    color=st_color if st_color != "dim" else COLOR_BLUE, bold=True, meta=open_meta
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
            rem = max(12, avail_w - display_cell_len(line.plain))
            title_snip, _ = summarize_lead_text(" ".join(feed.name.split()), rem)
            line.append(title_snip)
            blocks.append(MaxWidthBlock(line, max_width=TABLE_MAX_WIDTH, indent="  "))
    return blocks


def active_benchmark_conditions(
    details: ProgressDetails,
) -> list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]]:
    """Group numeric benchmark series by condition while preserving canonical `#0` metric order."""
    app = details.app
    comparable: dict[ComparisonKey, list[Observation]] = app.comparable_groups
    if not comparable:
        return []
    by_condition: dict[str, list[tuple[ComparisonKey, list[Observation]]]] = defaultdict(list)
    for key, observations in comparable.items():
        by_condition[key[0]].append((key, observations))

    active: list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]] = []
    for condition, series in by_condition.items():
        has_numeric = any(
            app.baselines.get(key) is not None
            or any(obs.measurement.value is not None for obs in observations)
            for key, observations in series
        )
        if has_numeric:
            active.append((condition, series))
    return active


def build_chart_kind_selector(
    *,
    active_kind: str,
    tr: Callable[[str], str],
    max_width: int | None = None,
) -> Text:
    """Build clickable `[● Milestones chart]  [○ Trajectory chart]` selector, compacting when narrow."""

    def _assemble_pair(pairs: tuple[tuple[str, str], ...], sep: str) -> Text:
        out = Text(no_wrap=True)
        for idx, (kind_val, lbl) in enumerate(pairs):
            if idx > 0:
                out.append(sep)
            selected = active_kind == kind_val
            dot = "● " if selected else "○ "
            out.append(
                f"[{dot}{lbl}]",
                style=Style(
                    color=COLOR_BLUE if selected else None,
                    bold=selected,
                    dim=not selected,
                    meta={"@click": f"app.set_chart_kind({kind_val!r})"},
                ),
            )
        return out

    full_pairs = (
        ("milestones", tr("Milestones chart")),
        ("search", tr("Trajectory chart")),
    )
    full_line = _assemble_pair(full_pairs, "  ")
    if max_width is None or display_cell_len(full_line.plain) <= max_width:
        return full_line

    short_pairs = (
        ("milestones", tr("Milestones:").rstrip(":：")),
        ("search", tr("Trajectory")),
    )
    for pairs, sep in ((short_pairs, "  "), (short_pairs, " ")):
        cand = _assemble_pair(pairs, sep)
        if display_cell_len(cand.plain) <= max_width:
            return cand

    other_kind = "search" if active_kind == "milestones" else "milestones"
    active_short = dict(short_pairs).get(active_kind, tr("Milestones:"))
    cycle = Text(no_wrap=True)
    cycle.append(
        f"[● {active_short} ⇄]",
        style=Style(
            color=COLOR_BLUE,
            bold=True,
            meta={"@click": f"app.set_chart_kind({other_kind!r})"},
        ),
    )
    return cycle


def build_chart_y_mode_selector(
    *,
    active_y_mode: ChartYMode,
    supported_modes: frozenset[ChartYMode],
    tr: Callable[[str], str],
    is_zh: bool,
) -> Text:
    """Build transparent bracketed `Y-axis [Raw] [Gain %] [Multiple ×]` selector for `Overview`."""
    selector = Text(no_wrap=True)
    selector.append(f"{tr('Y-axis')} ", style="dim")
    for idx, (mode_val, en_lbl, zh_lbl) in enumerate(CHART_Y_MODE_OPTIONS):
        if idx > 0:
            selector.append(" ")
        lbl = zh_lbl if is_zh else en_lbl
        selected = mode_val == active_y_mode
        enabled = mode_val in supported_modes
        style = (
            Style(
                color=COLOR_BLUE,
                bold=True,
                meta={"@click": f"app.set_chart_y_mode({mode_val!r})"},
            )
            if selected
            else (
                Style(dim=True, meta={"@click": f"app.set_chart_y_mode({mode_val!r})"})
                if enabled
                else Style(color="#64748b", dim=True)
            )
        )
        selector.append(f"[{lbl}]", style=style)
    return selector


def render_overview_measurements(
    details: ProgressDetails,
    active_conditions: list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]],
    items: list[ExplorationItem],
) -> list[RenderableType]:
    """Render condition-grouped benchmark tables, choosing node columns or node rows to fit the pane."""
    app = details.app
    blocks: list[RenderableType] = []
    single_condition = len(active_conditions) == 1
    avail_width = details.available_content_width()
    is_zh = app.language == "zh"
    charts_view = getattr(app, "charts_view", None)
    active_kind = charts_view.chart_kind if charts_view is not None else "milestones"
    requested_y_mode: ChartYMode = charts_view.y_mode if charts_view is not None else "raw"
    any_supported_modes: set[ChartYMode] = {"raw"}
    for _, cond_series in active_conditions:
        for key, observations in cond_series:
            any_supported_modes.update(
                supported_chart_y_modes(key[3], app.baselines.get(key), observations)
            )
    effective_header_y_mode: ChartYMode = (
        requested_y_mode if requested_y_mode in any_supported_modes else "raw"
    )
    bench_heading, bench_expanded = details.collapsible_section_heading(
        app.tr("Benchmark comparison"),
        section_key="overview:benchmark",
    )
    sub_row_budget = max(16, avail_width - 2)
    full_legend = build_measurement_color_legend(app.tr)
    y_selector = build_chart_y_mode_selector(
        active_y_mode=effective_header_y_mode,
        supported_modes=frozenset(any_supported_modes),
        tr=app.tr,
        is_zh=is_zh,
    )
    full_selector = build_chart_kind_selector(active_kind=active_kind, tr=app.tr)
    controls = Text.assemble(y_selector, "   ", full_selector, no_wrap=True)
    single_row_width = (
        display_cell_len(bench_heading.plain)
        + 3
        + display_cell_len(full_legend.plain)
        + 3
        + display_cell_len(controls.plain)
    )
    controls_fit_header = (
        display_cell_len(bench_heading.plain) + 3 + display_cell_len(controls.plain)
    ) <= avail_width
    inline_legend = single_row_width <= avail_width
    header_bar = Table.grid(expand=True)
    header_bar.add_column(no_wrap=True)
    header_bar.add_column(justify="right", no_wrap=True)
    if inline_legend:
        header_bar.add_row(
            bench_heading,
            Text.assemble(full_legend, "   ", controls, no_wrap=True),
        )
    elif controls_fit_header:
        header_bar.add_row(bench_heading, controls)
    else:
        header_bar.add_row(bench_heading, Text(""))
    blocks.append(header_bar)
    if not bench_expanded:
        return blocks
    if not controls_fit_header:
        blocks.append(Text.assemble("  ", y_selector, no_wrap=True))
        narrow_selector = build_chart_kind_selector(
            active_kind=active_kind,
            tr=app.tr,
            max_width=sub_row_budget,
        )
        blocks.append(Text.assemble("  ", narrow_selector, no_wrap=True))
    if not inline_legend:
        narrow_legend = build_measurement_color_legend(app.tr, max_width=sub_row_budget)
        legend_line = Text("  ", no_wrap=True)
        legend_line.append_text(narrow_legend)
        blocks.append(legend_line)

    # Stage: reuse Y-mode-independent node labels, metric labels, and ancestor-gain tiers across
    # `raw` / `gain_pct` / `multiple` toggles so only active measurement cells reformat.
    baseline_sig = tuple(
        (key, base.value, base.source.exploration_id) for key, base in sorted(app.baselines.items())
    )
    skel_key = (
        app.session_directory,
        getattr(app, "is_root_view", True),
        app.language,
        avail_width,
        tuple(items),
        baseline_sig,
        app.active_nodes_timing_signature(include_minutes=False),
    )
    cached_skel = details.overview_benchmark_cache
    if (
        cached_skel is not None
        and cached_skel[0] == skel_key
        and isinstance(cached_skel[1], _BenchmarkSkeleton)
    ):
        skel = cached_skel[1]
    else:
        skel = _build_benchmark_skeleton(details, active_conditions, items, is_zh=is_zh)
        details.overview_benchmark_cache = (skel_key, skel)

    scales_by_key: dict[ComparisonKey, ChartScale | None] = {}
    for _, cond_series in active_conditions:
        for key, observations in cond_series:
            if key in scales_by_key:
                continue
            baseline = app.baselines.get(key)
            eff_mode = resolve_effective_y_mode(requested_y_mode, key[3], baseline, observations)
            scales_by_key[key] = (
                build_chart_scale(
                    key[3],
                    baseline,
                    ChartSessionMeta(
                        condition=key[0],
                        metric=key[1],
                        unit=key[2],
                        is_zh=is_zh,
                    ),
                    y_mode=eff_mode,
                    observations=observations,
                )
                if eff_mode != "raw"
                else None
            )

    table_budget = max(24, avail_width - 2)
    is_narrow_table = avail_width < 52 or table_budget < 48
    metric_col_cap = 18 if avail_width < 52 else (28 if avail_width < 96 else 36)
    metric_col_floor = 12 if is_narrow_table else 18
    metric_col_width = min(metric_col_cap, max(metric_col_floor, skel.max_metric_cells))

    baseline_label_cells = max(
        display_cell_len(f"#{BASELINE_ID}"),
        display_cell_len(app.tr("Baseline")),
    )
    max_baseline_val_cells = baseline_label_cells
    max_cand_val_cells = 10 if is_narrow_table else 14
    dash_cell = Text("—", style="dim", no_wrap=True)

    conditions: list[_BenchmarkCondition] = []
    for cond_skel in skel.conditions:
        metric_rows: list[_BenchmarkMetricRow] = []
        for row_skel in cond_skel.rows:
            row_scale = scales_by_key.get(row_skel.key)
            formatted_cells: dict[str, Text] = {}
            for eid, pre_cell in row_skel.cells.items():
                cell = _render_preclassified_cell(pre_cell, row_scale, dash_cell=dash_cell)
                formatted_cells[eid] = cell
                c_w = cell.cell_len
                if eid == BASELINE_ID:
                    max_baseline_val_cells = max(max_baseline_val_cells, c_w)
                elif pre_cell.has_observation:
                    max_cand_val_cells = max(max_cand_val_cells, c_w)
            metric_rows.append(
                _BenchmarkMetricRow(
                    key=row_skel.key,
                    label=skel.metric_labels[row_skel.key],
                    observations=row_skel.observations,
                    best_gain=row_skel.best_gain,
                    formatted_cells=formatted_cells,
                )
            )
        conditions.append(
            _BenchmarkCondition(
                name=cond_skel.name,
                metric_rows=metric_rows,
                baseline_item=cond_skel.baseline_item,
                candidate_items=cond_skel.candidate_items,
            )
        )

    baseline_col_width = min(
        max(8, table_budget - metric_col_floor - 2) if is_narrow_table else 20,
        20,
        max(8 if is_narrow_table else 10, baseline_label_cells, max_baseline_val_cells),
    )
    if is_narrow_table:
        metric_col_width = min(
            metric_col_width,
            max(metric_col_floor, table_budget - baseline_col_width - 2),
        )
    cand_col_min_width = min(22, max(10 if is_narrow_table else 14, max_cand_val_cells))
    cand_col_slot = cand_col_min_width + 2  # +2 for inter-column gap

    node_col_cap = min(18, max(10, table_budget - 14)) if is_narrow_table else 36
    node_col_floor = 10 if is_narrow_table else 16
    node_col_width = min(node_col_cap, max(node_col_floor, skel.node_label_cells))
    inline_node_labels = skel.inline_node_labels
    stacked_metric_labels = skel.stacked_metric_labels
    items_by_id = skel.items_by_id
    metric_header_cells = skel.metric_header_cells
    metric_value_col_width = min(
        max(10, table_budget - node_col_width - 2) if is_narrow_table else 22,
        22,
        max(
            10 if is_narrow_table else 12,
            max_cand_val_cells,
            max_baseline_val_cells,
            metric_header_cells,
        ),
    )
    max_metric_cols = max(1, (table_budget - node_col_width - 2) // (metric_value_col_width + 2))

    def candidate_columns(cond: _BenchmarkCondition) -> int:
        baseline_span = (baseline_col_width + 2) if cond.baseline_item is not None else 0
        return max(1, (table_budget - (metric_col_width + 2) - baseline_span) // cand_col_slot)

    def columns_fit_pane(cond: _BenchmarkCondition) -> bool:
        if not cond.candidate_items:
            return True
        baseline_span = (baseline_col_width + 2) if cond.baseline_item is not None else 0
        return (table_budget - (metric_col_width + 2) - baseline_span) >= cand_col_min_width

    for cond_idx, cond in enumerate(conditions):
        if cond_idx > 0:
            blocks.append(Text(""))
        if single_condition:
            blocks.append(ProseText(f"  ◆\u00a0{cond.name}", style=f"bold {COLOR_BLUE}"))
        else:
            cond_heading, cond_expanded = details.collapsible_section_heading(
                f"◆\u00a0{cond.name}",
                section_key=f"overview:benchmark:{cond.name}",
                indent="  ",
            )
            blocks.append(cond_heading)
            if not cond_expanded:
                continue
        column_chunks = math.ceil(max(1, len(cond.candidate_items)) / candidate_columns(cond))
        row_chunks = math.ceil(max(1, len(cond.metric_rows)) / max_metric_cols)
        if not columns_fit_pane(cond) or row_chunks < column_chunks:
            blocks.extend(
                _render_nodes_as_rows(
                    details,
                    cond,
                    inline_node_labels=inline_node_labels,
                    stacked_metric_labels=stacked_metric_labels,
                    node_col_width=node_col_width,
                    metric_col_width=metric_value_col_width,
                    max_metric_cols=max_metric_cols,
                    table_budget=table_budget,
                )
            )
        else:
            blocks.extend(
                _render_nodes_as_columns(
                    details,
                    cond,
                    items_by_id=items_by_id,
                    metric_col_width=metric_col_width,
                    baseline_col_width=baseline_col_width,
                    cand_col_min_width=cand_col_min_width,
                    max_candidate_cols=candidate_columns(cond),
                    table_budget=table_budget,
                )
            )

    return blocks


@dataclass(frozen=True, slots=True)
class _PreclassifiedCell:
    """Y-mode-independent preclassified cell inputs cached across `raw` / `gain_pct` / `multiple`."""

    kind: Literal["baseline", "static", "reference", "valid"]
    raw_value: float | None = None
    val_str: str = ""
    gain_label: str = ""
    control_suffix: str = ""
    tier: str = "neutral"
    is_winner: bool = False
    ref_val_style: str | Style = ""
    ref_gain_style: str | Style = ""
    static_cell: Text | None = None
    has_observation: bool = False


@dataclass(frozen=True, slots=True)
class _BenchmarkRowSkeleton:
    """Y-mode-independent observations and preclassified cells for one metric row."""

    key: ComparisonKey
    observations: dict[str, Observation]
    best_gain: float | None
    cells: dict[str, _PreclassifiedCell]


@dataclass(frozen=True, slots=True)
class _BenchmarkConditionSkeleton:
    """Y-mode-independent measured nodes and metric row skeletons for one condition."""

    name: str
    rows: list[_BenchmarkRowSkeleton]
    baseline_item: ExplorationItem | None
    candidate_items: list[ExplorationItem]


@dataclass(frozen=True, slots=True)
class _BenchmarkSkeleton:
    """Y-mode-independent labels, node colors, and ancestor-gain classifications for `Overview`."""

    items_by_id: dict[str, ExplorationItem]
    metric_labels: dict[ComparisonKey, Text]
    stacked_metric_labels: dict[ComparisonKey, Text]
    inline_node_labels: dict[str, Text]
    max_metric_cells: int
    node_label_cells: int
    metric_header_cells: int
    conditions: list[_BenchmarkConditionSkeleton]


def _render_preclassified_cell(
    pre: _PreclassifiedCell,
    scale: ChartScale | None,
    *,
    dash_cell: Text,
) -> Text:
    """Format a `_PreclassifiedCell` in O(1) for active `scale` (`None` means `'raw'`)."""
    if pre.kind == "static":
        return pre.static_cell if pre.static_cell is not None else dash_cell
    if pre.kind == "baseline":
        assert pre.raw_value is not None
        lead_txt = (
            f"{scale.badge_text(pre.raw_value, mathtext=False)} ({pre.val_str})"
            if scale is not None
            else pre.val_str
        )
        return Text(f"{lead_txt}{pre.control_suffix}", style="dim", no_wrap=True)
    if pre.kind == "reference":
        assert pre.raw_value is not None
        if scale is not None:
            rel_txt = scale.badge_text(pre.raw_value, mathtext=False)
            return Text.assemble(
                (rel_txt, pre.ref_gain_style),
                (f" ({pre.val_str})", pre.ref_val_style),
                no_wrap=True,
            )
        return Text.assemble(
            (pre.val_str, pre.ref_val_style),
            (f" ({pre.gain_label})", pre.ref_gain_style),
            no_wrap=True,
        )

    assert pre.raw_value is not None
    if scale is not None:
        rel_label = scale.badge_text(pre.raw_value, mathtext=False)
        if pre.tier == "parent":
            return Text.assemble(
                (rel_label, f"bold {COLOR_GREEN}" if pre.is_winner else COLOR_GREEN),
                (f" ({pre.val_str})", "bold" if pre.is_winner else "dim"),
                no_wrap=True,
            )
        if pre.tier in ("baseline_only", "parent_only"):
            return Text.assemble(
                (rel_label, COLOR_LIME), (f" ({pre.val_str})", "dim"), no_wrap=True
            )
        if pre.tier == "regressed":
            return Text.assemble(
                (rel_label, COLOR_ROSE), (f" ({pre.val_str})", "dim"), no_wrap=True
            )
        return Text.assemble((rel_label, "dim"), (f" ({pre.val_str})", "dim"), no_wrap=True)

    if pre.tier == "parent":
        return Text.assemble(
            (pre.val_str, "bold" if pre.is_winner else ""),
            (f" ({pre.gain_label})", f"bold {COLOR_GREEN}" if pre.is_winner else COLOR_GREEN),
            no_wrap=True,
        )
    if pre.tier in ("baseline_only", "parent_only"):
        return Text.assemble((pre.val_str, ""), (f" ({pre.gain_label})", COLOR_LIME), no_wrap=True)
    if pre.tier == "regressed":
        return Text.assemble(
            (pre.val_str, "dim"),
            (f" ({pre.gain_label})", COLOR_ROSE),
            no_wrap=True,
        )
    return Text(pre.val_str, style="dim", no_wrap=True)


def _build_benchmark_skeleton(
    details: ProgressDetails,
    active_conditions: list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]],
    items: list[ExplorationItem],
    *,
    is_zh: bool,
) -> _BenchmarkSkeleton:
    """Precompute Y-mode-independent labels, node colors, and ancestor gain tiers once per snapshot."""
    app = details.app
    items_by_id = (
        app.items_by_id
        if (items is app.items and app.items_by_id)
        else {it.exploration_id: it for it in items if it.exploration_id is not None}
    )
    metric_labels = {
        key: _format_overview_metric_label(key, is_zh=is_zh)
        for _, cond_series in active_conditions
        for key, _ in cond_series
    }
    stacked_metric_labels = {
        key: _format_overview_metric_label(key, is_zh=is_zh, stacked=True) for key in metric_labels
    }
    max_metric_cells = max(
        (display_cell_len(label.plain) for label in metric_labels.values()), default=18
    )
    metric_header_cells = max(
        (
            display_cell_len(line)
            for lbl in stacked_metric_labels.values()
            for line in lbl.plain.splitlines()
        ),
        default=12,
    )
    failed_cell = Text(app.tr("Failed"), style=COLOR_ROSE, no_wrap=True)
    inline_node_labels: dict[str, Text] = {}
    node_label_cells = 16
    cond_skeletons: list[_BenchmarkConditionSkeleton] = []

    for condition, series in active_conditions:
        measured_ids = {obs.exploration_id for _, observations in series for obs in observations}
        node_items = [
            item
            for item in items
            if item.exploration_id == BASELINE_ID or item.exploration_id in measured_ids
        ]
        for item in node_items:
            eid = item.exploration_id or ""
            if eid not in inline_node_labels:
                lbl = _format_overview_node_label(
                    details, item, items_by_id=items_by_id, inline=True
                )
                inline_node_labels[eid] = lbl
                node_label_cells = max(node_label_cells, lbl.cell_len)

        row_skeletons: list[_BenchmarkRowSkeleton] = []
        for key, observations in series:
            baseline = app.baselines.get(key)
            obs_by_id = {obs.exploration_id: obs for obs in observations}
            gains = (
                improvement_percent(obs.measurement, baseline)
                for obs in observations
                if obs.exploration_id != BASELINE_ID and obs.measurement.status == "valid"
            )
            best_gain = max(
                (gain for gain in gains if gain is not None and gain >= 0.5), default=None
            )
            cells: dict[str, _PreclassifiedCell] = {}
            if baseline is not None:
                ctrl_sfx = (
                    f" ({app.tr('control #{source}').format(source=baseline.source.exploration_id)})"
                    if baseline.source.exploration_id != BASELINE_ID
                    else ""
                )
                cells[BASELINE_ID] = _PreclassifiedCell(
                    kind="baseline",
                    raw_value=baseline.value,
                    val_str=format_overview_number(baseline.value),
                    control_suffix=ctrl_sfx,
                )
            elif (
                base_obs := obs_by_id.get(BASELINE_ID)
            ) is not None and base_obs.measurement.status == "failed":
                cells[BASELINE_ID] = _PreclassifiedCell(kind="static", static_cell=failed_cell)

            for eid, obs in obs_by_id.items():
                if eid == BASELINE_ID:
                    continue
                m = obs.measurement
                if m.status == "failed":
                    cells[eid] = _PreclassifiedCell(
                        kind="static", static_cell=failed_cell, has_observation=True
                    )
                    continue
                val_str = format_overview_number(m.value) if m.value is not None else "—"
                if m.status == "reference":
                    ref_gain = improvement_percent(m, baseline, allow_reference=True)
                    if ref_gain is None or m.value is None:
                        cells[eid] = _PreclassifiedCell(
                            kind="static",
                            static_cell=Text(val_str, style=COLOR_AMBER, no_wrap=True),
                            has_observation=True,
                        )
                    else:
                        rv_style, rg_style = gain_tier_styles(
                            gain_tier(ref_gain, ref_gain), is_reference=True
                        )
                        cells[eid] = _PreclassifiedCell(
                            kind="reference",
                            raw_value=m.value,
                            val_str=val_str,
                            gain_label=format_improvement_percent(ref_gain),
                            ref_val_style=rv_style,
                            ref_gain_style=rg_style,
                            has_observation=True,
                        )
                    continue
                gain = improvement_percent(m, baseline)
                if gain is None or m.value is None:
                    cells[eid] = _PreclassifiedCell(
                        kind="static",
                        static_cell=Text(val_str, style=COLOR_SKY, no_wrap=True),
                        has_observation=True,
                    )
                    continue
                item_obj = items_by_id.get(eid)
                tier = (
                    classify_measurement_gain(
                        item_obj, m, baselines=app.baselines, items_by_id=items_by_id
                    )
                    if item_obj is not None
                    else ("parent" if gain > 0.05 else ("regressed" if gain < -0.05 else "neutral"))
                )
                is_winner = (
                    best_gain is not None and tier == "parent" and abs(gain - best_gain) < 1e-6
                )
                cells[eid] = _PreclassifiedCell(
                    kind="valid",
                    raw_value=m.value,
                    val_str=val_str,
                    gain_label=format_improvement_percent(gain),
                    tier=tier,
                    is_winner=is_winner,
                    has_observation=True,
                )
            row_skeletons.append(
                _BenchmarkRowSkeleton(
                    key=key,
                    observations=obs_by_id,
                    best_gain=best_gain,
                    cells=cells,
                )
            )
        cond_skeletons.append(
            _BenchmarkConditionSkeleton(
                name=condition,
                rows=row_skeletons,
                baseline_item=next(
                    (item for item in node_items if item.exploration_id == BASELINE_ID), None
                ),
                candidate_items=[item for item in node_items if item.exploration_id != BASELINE_ID],
            )
        )

    return _BenchmarkSkeleton(
        items_by_id=items_by_id,
        metric_labels=metric_labels,
        stacked_metric_labels=stacked_metric_labels,
        inline_node_labels=inline_node_labels,
        max_metric_cells=max_metric_cells,
        node_label_cells=node_label_cells,
        metric_header_cells=metric_header_cells,
        conditions=cond_skeletons,
    )


@dataclass(frozen=True, slots=True)
class _BenchmarkMetricRow:
    """One metric of a benchmark condition with its per-node observations and pre-formatted cells."""

    key: ComparisonKey
    label: Text
    observations: dict[str, Observation]
    best_gain: float | None
    formatted_cells: dict[str, Text]


@dataclass(frozen=True, slots=True)
class _BenchmarkCondition:
    """Measured nodes and metric rows of one benchmark condition in `Benchmark comparison`."""

    name: str
    metric_rows: list[_BenchmarkMetricRow]
    baseline_item: ExplorationItem | None
    candidate_items: list[ExplorationItem]

    @property
    def nodes(self) -> list[ExplorationItem]:
        """Return measured nodes with the `#0` baseline always first."""
        head = [self.baseline_item] if self.baseline_item is not None else []
        return [*head, *self.candidate_items]


def _fit_aligned_cell(cell: Text, width: int, *, right: bool) -> Text:
    """Pad or ellipsis-clip a single-line `Text` cell to exact terminal column `width`."""
    c_len = cell.cell_len
    if c_len == width:
        return cell
    if c_len > width:
        clipped = cell.copy()
        clipped.no_wrap = True
        clipped.truncate(width, overflow="ellipsis")
        return clipped
    pad = " " * (width - c_len)
    if right:
        return Text.assemble(pad, cell, no_wrap=True)
    padded = cell.copy()
    padded.no_wrap = True
    padded.append(pad)
    return padded


def _assemble_aligned_row(
    cells: Sequence[Text],
    widths: Sequence[int],
    *,
    right_flags: Sequence[bool],
    indent: str = "  ",
) -> list[Text]:
    """Assemble 1- or 2-line borderless aligned `Text` rows without `rich.table.Table` solver cost."""
    has_multiline = any("\n" in c.plain for c in cells)
    if not has_multiline:
        line = Text(indent, no_wrap=True)
        for idx, (cell, col_w, is_right) in enumerate(zip(cells, widths, right_flags, strict=True)):
            if idx > 0:
                line.append("  ")
            line.append_text(_fit_aligned_cell(cell, col_w, right=is_right))
        return [line]

    split_cols = [c.split("\n") for c in cells]
    max_lines = max(len(parts) for parts in split_cols)
    out_lines: list[Text] = []
    for line_idx in range(max_lines):
        line = Text(indent, no_wrap=True)
        for col_idx, (parts, col_w, is_right) in enumerate(
            zip(split_cols, widths, right_flags, strict=True)
        ):
            if col_idx > 0:
                line.append("  ")
            offset = max_lines - len(parts)
            sub_cell = parts[line_idx - offset] if line_idx >= offset else Text("", no_wrap=True)
            line.append_text(_fit_aligned_cell(sub_cell, col_w, right=is_right))
        out_lines.append(line)
    return out_lines


def _distribute_equal_widths(
    total_budget: int, count: int, min_width: int, max_width: int = 26
) -> list[int]:
    """Distribute `total_budget` (including `2 * (count - 1)` inter-column gaps) across `count` columns."""
    if count <= 0:
        return []
    usable = max(count * min_width, total_budget - 2 * (count - 1))
    base, rem = divmod(usable, count)
    return [min(max_width, max(min_width, base + (1 if i < rem else 0))) for i in range(count)]


def _render_nodes_as_columns(
    details: ProgressDetails,
    cond: _BenchmarkCondition,
    *,
    items_by_id: dict[str, ExplorationItem],
    metric_col_width: int,
    baseline_col_width: int,
    cand_col_min_width: int,
    max_candidate_cols: int,
    table_budget: int,
) -> list[RenderableType]:
    """Render metrics as rows with `#0` then candidate nodes as columns, chunked side by side."""
    app = details.app
    baseline_item = cond.baseline_item
    baseline_span = (baseline_col_width + 2) if baseline_item is not None else 0
    remaining_for_candidates = max(0, table_budget - (metric_col_width + 2) - baseline_span)
    candidate_chunks = (
        split_balanced_chunks(cond.candidate_items, max_candidate_cols)
        if cond.candidate_items
        else [[]]
    )
    cols_per_chunk = len(candidate_chunks[0])
    cand_widths = _distribute_equal_widths(
        remaining_for_candidates,
        cols_per_chunk,
        cand_col_min_width,
        max_width=24 if len(candidate_chunks) == 1 else 28,
    )
    hint_cells = min(14, max(8, cand_widths[0] if cand_widths else cand_col_min_width))

    blocks: list[RenderableType] = []
    for chunk_idx, chunk in enumerate(candidate_chunks):
        if chunk_idx > 0:
            blocks.append(Text(""))
        pad_cols = cols_per_chunk - len(chunk) if len(candidate_chunks) > 1 else 0
        widths = [
            metric_col_width,
            *([baseline_col_width] if baseline_item is not None else []),
            *cand_widths[: len(chunk) + pad_cols],
        ]
        right_flags = [False, *([True] * (len(widths) - 1))]

        header_cells: list[Text] = [Text(app.tr("Metric"), style="bold dim", no_wrap=True)]
        if baseline_item is not None:
            header_cells.append(
                _format_overview_node_label(
                    details,
                    baseline_item,
                    items_by_id=items_by_id,
                    max_hint_cells=baseline_col_width,
                )
            )
        for cand_item in chunk:
            header_cells.append(
                _format_overview_node_label(
                    details,
                    cand_item,
                    items_by_id=items_by_id,
                    max_hint_cells=hint_cells,
                )
            )
        header_cells.extend(Text("", no_wrap=True) for _ in range(pad_cols))
        blocks.extend(_assemble_aligned_row(header_cells, widths, right_flags=right_flags))

        node_ids = [
            *([BASELINE_ID] if baseline_item is not None else []),
            *(cand_item.exploration_id or "" for cand_item in chunk),
        ]
        for row in cond.metric_rows:
            row_cells: list[Text] = [
                row.label,
                *(
                    row.formatted_cells.get(eid, Text("—", style="dim", no_wrap=True))
                    for eid in node_ids
                ),
                *(Text("", no_wrap=True) for _ in range(pad_cols)),
            ]
            blocks.extend(_assemble_aligned_row(row_cells, widths, right_flags=right_flags))
    return blocks


def _render_nodes_as_rows(
    details: ProgressDetails,
    cond: _BenchmarkCondition,
    *,
    inline_node_labels: dict[str, Text],
    stacked_metric_labels: dict[ComparisonKey, Text],
    node_col_width: int,
    metric_col_width: int,
    max_metric_cols: int,
    table_budget: int,
) -> list[RenderableType]:
    """Render `#0` then candidate nodes as rows with one column per metric, chunked by metrics."""
    app = details.app
    metric_chunks = split_balanced_chunks(cond.metric_rows, max_metric_cols)
    cols_per_chunk = len(metric_chunks[0]) if metric_chunks else 1
    remaining_for_metrics = max(0, table_budget - (node_col_width + 2))
    m_widths = _distribute_equal_widths(
        remaining_for_metrics,
        cols_per_chunk,
        metric_col_width,
        max_width=24 if len(metric_chunks) == 1 else 28,
    )

    blocks: list[RenderableType] = []
    failed_cell = Text(app.tr("Failed"), style=f"dim {COLOR_ROSE}", no_wrap=True)
    dash_cell = Text("—", style="dim", no_wrap=True)
    for chunk_idx, chunk in enumerate(metric_chunks):
        if chunk_idx > 0:
            blocks.append(Text(""))
        pad_cols = cols_per_chunk - len(chunk) if len(metric_chunks) > 1 else 0
        widths = [node_col_width, *m_widths[: len(chunk) + pad_cols]]
        right_flags = [False, *([True] * (len(widths) - 1))]

        header_cells: list[Text] = [
            Text(app.tr("Node"), style="bold dim", no_wrap=True),
            *(stacked_metric_labels[row.key] for row in chunk),
            *(Text("", no_wrap=True) for _ in range(pad_cols)),
        ]
        blocks.extend(_assemble_aligned_row(header_cells, widths, right_flags=right_flags))

        for item in cond.nodes:
            eid = item.exploration_id or ""
            node_observations = [row.observations.get(eid) for row in chunk]
            all_failed = (
                eid != BASELINE_ID
                and len(node_observations) > 1
                and all(
                    obs is not None
                    and obs.measurement.status == "failed"
                    and obs.measurement.value is None
                    for obs in node_observations
                )
            )
            row_cells: list[Text] = [inline_node_labels[eid]]
            for col_idx, row in enumerate(chunk):
                if all_failed:
                    row_cells.append(failed_cell if col_idx == 0 else dash_cell)
                else:
                    row_cells.append(row.formatted_cells.get(eid, dash_cell))
            row_cells.extend(Text("", no_wrap=True) for _ in range(pad_cols))
            blocks.extend(_assemble_aligned_row(row_cells, widths, right_flags=right_flags))
    return blocks


def _format_overview_metric_label(
    key: ComparisonKey, *, is_zh: bool, stacked: bool = False
) -> Text:
    """Format clickable `<metric> (<short_unit>) ↑/↓`, with the unit on a second line when stacked.

    Metric rows use the one-line form; metric column headers (nodes-as-rows tables) stack the unit
    and arrow under the name so narrow columns keep the full metric name readable.
    """
    cond, metric, unit, direction = key
    arrow = "↑" if direction == "higher" else "↓"
    short_unit = compact_metric_unit(unit)
    disp_metric = localize_metric_identifier(metric, is_zh=is_zh)
    click = {"@click": f"app.open_metric_chart_png({cond!r}, {metric!r}, {unit!r}, {direction!r})"}
    label = Text(no_wrap=True)
    label.append(disp_metric, style=Style(color=COLOR_BLUE, meta=click))
    label.append("\n" if stacked else " ")
    if short_unit:
        label.append(f"({short_unit}) ", style=Style(dim=True, meta=click))
    label.append(arrow, style=Style(color=COLOR_SKY, meta=click))
    return label


def _format_overview_node_label(
    details: ProgressDetails,
    item: ExplorationItem,
    *,
    items_by_id: dict[str, ExplorationItem],
    max_hint_cells: int = 64,
    inline: bool = False,
) -> Text:
    """Format a clickable `#ID` plus compact name, stacked for column headers or inline for rows."""
    app = details.app
    eid = item.exploration_id or ""
    status = app.node_visual(item).status
    muted = eid == BASELINE_ID or status in ("retired", "rejected")
    node_color = resolve_node_display_color(
        item,
        status,
        baselines=app.baselines,
        items_by_id=items_by_id,
    )
    id_color: str | None = (
        None if muted else (node_color if node_color != "default" else COLOR_BLUE)
    )
    click = {"@click": f"app.jump_to_node({eid!r}, 'experiment')"}
    label = Text(no_wrap=inline)
    label.append(
        f"#{eid}",
        style=Style(color=id_color, bold=not muted, dim=muted, meta=click),
    )
    raw_name = app.tr("Baseline") if eid == BASELINE_ID else " ".join(item.name.split())
    if raw_name and max_hint_cells >= 4:
        hint = raw_name if inline else summarize_lead_text(raw_name, max_hint_cells)[0]
        label.append(" " if inline else "\n")
        label.append(hint, style=Style(dim=True, meta=click))
    return label


def active_prenode_activities(
    details: ProgressDetails,
) -> list[tuple[str, str, tuple[str, str] | None]]:
    """Return `(actor_label, activity_text, provisional_target)` for active or blocked pre-node seats."""
    app = details.app
    if app.is_completed_session:
        return []
    live = app.show_live_progress
    pnodes = app.provisional_nodes
    provisional_keys = {(p.workgroup, p.agent) for p in pnodes}
    members_by_key = {(m.workgroup, m.agent): m for m in app.team_snapshot.members}
    rows: list[tuple[str, str, tuple[str, str] | None]] = []

    for pnode in pnodes:
        eff_state = effective_member_state(pnode.state, live=live, completed=False)
        if not live and eff_state not in ("quota_exhausted", "auth_required"):
            continue
        wg_label = localize_workgroup_name(pnode.workgroup, app.language, role=pnode.role)
        actor = f"{wg_label} ({pnode.agent})"
        matched_member = members_by_key.get((pnode.workgroup, pnode.agent))
        activity = (
            describe_member_activity(
                matched_member,
                eff_state,
                snapshot=app.team_snapshot,
                language=app.language,
                effective_items_by_id=app.effective_items_by_id,
            )
            if matched_member is not None
            else provisional_step_label(pnode.step, app.language)
        )
        rows.append((actor, activity, (pnode.workgroup, pnode.agent)))

    if live:
        for member in app.team_snapshot.members:
            if (
                (member.workgroup, member.agent) in provisional_keys
                or member.state != "running"
                or not member.step
                or member.item_ids
            ):
                continue
            if member.step in ("study_environment", "check_reference_adoption", "resume_guidance"):
                wg_label = localize_workgroup_name(member.workgroup, app.language, role=member.role)
                actor = f"{wg_label} ({member.agent})"
                activity = describe_member_activity(
                    member,
                    "running",
                    snapshot=app.team_snapshot,
                    language=app.language,
                    effective_items_by_id=app.effective_items_by_id,
                )
                rows.append((actor, activity, None))
    return rows


def render_overview_explorations(
    details: ProgressDetails,
    items: list[ExplorationItem],
    prenode_rows: Sequence[tuple[str, str, tuple[str, str] | None]] = (),
) -> list[RenderableType]:
    """Render all exploration branches ordered by status priority and distinguished by color."""
    app = details.app
    status_counts: dict[str, int] = defaultdict(int)
    for item in items:
        status_counts[app.node_visual(item).status] += 1

    subtitle_parts = [app.tr("{count} nodes").format(count=len(items))]
    for status_key in OVERVIEW_STATUS_ORDER:
        count = status_counts.get(status_key, 0)
        if count:
            subtitle_parts.append(f"{count} {app.status_bucket_label(status_key)}")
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
            else OVERVIEW_STATUS_PRIORITY.get(app.node_visual(it).status, 99),
        ),
    )
    primary_items: list[ExplorationItem] = []
    unadopted_items: list[ExplorationItem] = []
    for it in ordered_items:
        if it.exploration_id != BASELINE_ID and app.node_visual(it).status in (
            "retired",
            "rejected",
        ):
            unadopted_items.append(it)
        else:
            primary_items.append(it)

    if primary_items and len(unadopted_items) >= 4:
        append_overview_branch_rows(details, blocks, primary_items)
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
            append_overview_branch_rows(details, blocks, unadopted_items)
    elif ordered_items:
        append_overview_branch_rows(details, blocks, ordered_items)
    for actor, activity, prov_target in prenode_rows:
        row = ProseText("  ")
        row.append("∷ " if prov_target is not None else "◌ ", style=COLOR_BLUE)
        click_meta = (
            {"@click": f"app.jump_to_provisional({prov_target[0]!r}, {prov_target[1]!r})"}
            if prov_target is not None
            else None
        )
        row.append(
            actor,
            style=Style(color=COLOR_BLUE, bold=True, meta=click_meta),
        )
        row.append(f"   {activity}", style="dim")
        blocks.append(MaxWidthBlock(row, max_width=PROSE_MAX_WIDTH))

    return blocks


def append_overview_branch_rows(
    details: ProgressDetails,
    blocks: list[RenderableType],
    branch_items: list[ExplorationItem],
) -> None:
    """Append formatted exploration rows onto `blocks` with smart vertical rhythm."""
    app = details.app
    prev_had_body = False
    for idx, item in enumerate(branch_items):
        eid = item.exploration_id or ""
        vis = app.node_visual(item)
        status = vis.status
        color = vis.color
        glyph = vis.glyph
        muted = status in ("retired", "rejected")
        target_tab = (
            "experiment"
            if (item.measurements or item.experiment_summary or item.experiment_result)
            else "proposal-tab"
        )
        click = {"@click": f"app.jump_to_node({eid!r}, {target_tab!r})"}

        summary_line = format_overview_item_summary(details, item, status, target_tab=target_tab)
        has_body = summary_line is not None
        if idx > 0 and (prev_had_body or has_body):
            blocks.append(Text(""))
        prev_had_body = has_body

        glyph_style = "dim" if muted else (color if color != "default" else COLOR_BLUE)
        row = ProseText("  ")
        row.append(f"{glyph} ", style=glyph_style)
        row.append(
            f"#{eid}",
            style=Style(
                color=None if muted else COLOR_BLUE,
                bold=not muted,
                dim=muted,
                meta=click,
            ),
        )
        clean_title = " ".join(item.name.split())
        if clean_title:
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
        if node_sessions := app.node_inner_sessions.get(eid):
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
                    style=Style(
                        color=COLOR_SKY if any_live else COLOR_BLUE,
                        meta=sess_click,
                    ),
                )
            )

        subphase = vis.subphase
        timings = app.resolve_item_phase_timings(item, status=status, subphase=subphase)
        # Single-channel status rule: leading glyph (`✓` mature, `●` active, `○` retired) and
        # session-wide `#pause-bar` already encode primary status & pause state; append text only
        # when a specific sub-phase (`queued_for_experiment`, `experimenting`, `reviewing`,
        # `queued_for_review`, `awaiting_conclusion`, `awaiting_quota`, or `blocked`) adds truth.
        phase_qualifier = ""
        if status == "experimenting":
            if timings.estimated_experiment_seconds and not has_body:
                phase_qualifier = app.tr("Running (est. {duration})").format(
                    duration=format_minute_duration(timings.estimated_experiment_seconds)
                )
            else:
                phase_qualifier = app.status_phase_label(status)
        elif subphase is not None:
            phase_qualifier = vis.label
        elif status in ("queued_for_experiment", "pending_confirmation", "blocked"):
            phase_qualifier = app.status_phase_label(status)
        if phase_qualifier:
            meta_parts.append(phase_qualifier)
        if timings.total_seconds > 0 or timings.active_phase is not None:
            meta_parts.append(format_minute_duration(timings.total_seconds))

        row.append("   ", style="dim")
        for idx, part in enumerate(meta_parts):
            if idx > 0:
                row.append("  ", style="dim")
            if isinstance(part, Text):
                row.append_text(part)
            else:
                row.append(part, style="dim")
        blocks.append(MaxWidthBlock(row, max_width=TABLE_MAX_WIDTH))

        if summary_line is not None:
            blocks.append(OverviewNoteBlock(summary_line, max_width=PROSE_MAX_WIDTH))


def format_overview_item_summary(
    details: ProgressDetails,
    item: ExplorationItem,
    status: DisplayStatus,
    *,
    target_tab: str,
) -> Text | None:
    """Build a concise 1–2 line lead takeaway for `item`, linking to `Details →` when long."""
    app = details.app
    eid = item.exploration_id or ""
    muted = status in ("retired", "rejected")
    summary = ProseText()
    if item.adopted_conditions:
        distinct_conds = {cond for cond, *_ in app.comparable_groups}
        if len(distinct_conds) > 1 or len(item.adopted_conditions) > 1:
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
    localized_note = localize_system_summary(
        preferred_note,
        app.language,
    )
    raw_note = REDUNDANT_NODE_LEAD_RE.sub("", strip_markdown_inline(localized_note)).strip()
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
