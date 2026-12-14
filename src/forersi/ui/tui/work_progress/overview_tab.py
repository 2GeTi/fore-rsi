# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-wide `Overview` tab renderer for `ProgressDetails` (`Work progress` TUI)."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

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
    relative_improvement_percent,
)
from forersi.workflow_runtimes.exploration_pool import format_seconds

from .detail_widgets import (
    PROSE_MAX_WIDTH,
    TABLE_MAX_WIDTH,
    MaxWidthBlock,
    OverviewNoteBlock,
    ProseText,
    clean_goal_display,
    clean_inline_latex,
    display_cell_len,
    format_metric_column_header,
    format_overview_number,
    split_balanced_chunks,
    strip_markdown_inline,
    summarize_goal_preview,
    summarize_lead_text,
)
from .exploration_graph import STATUS_GLYPHS
from .i18n import (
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
    localize_system_summary,
    resolve_node_display_color,
)
from .resource_status import (
    InnerExperimentPulse,
    read_inner_experiment_pulse,
    read_resource_telemetry,
)

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

    from .details import ProgressDetails

__all__ = [
    "OVERVIEW_NOTE_CELLS",
    "active_prenode_activities",
    "format_overview_metric_cell",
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
    if not goal and not items and not app.root_inner_sessions and pause_diag is None:
        return Text(app.empty_message(), style="dim")

    parts: list[RenderableType] = []

    # Section 0: Clean left-accented recovery callout when paused by a quota, auth, budget, or runtime fault.
    if pause_diag is not None and pause_diag.kind in (
        "quota",
        "auth",
        "budget",
        "deadline",
        "fault",
    ):
        accent = COLOR_ROSE if pause_diag.kind == "fault" else COLOR_AMBER
        glyph = "■" if pause_diag.kind in ("budget", "deadline") else "!"
        head = ProseText()
        head.append(f"{glyph} {pause_diag.title}  ", style=f"bold {accent}")
        head.append(pause_diag.detail)
        actions = Text()
        actions.append(
            f"[▶ {app.tr('Retry resume')}]",
            style=Style(
                color=COLOR_GREEN,
                bold=True,
                meta={"@click": "app.resume_viewed_session"},
            ),
        )
        actions.append("   ")
        actions.append(
            f"[⚙ {app.tr('Models & budgets')} (b)]",
            style=Style(
                color=COLOR_BLUE,
                bold=True,
                meta={"@click": "app.open_budget_settings"},
            ),
        )
        parts.append(
            OverviewNoteBlock(
                Group(head, actions),
                max_width=PROSE_MAX_WIDTH,
                rail_text="▍ ",
                rail_style=Style(color=accent),
            )
        )
    elif app.show_live_progress and app.team_snapshot.quota_notices:
        for qn in app.team_snapshot.quota_notices:
            h_badge = "agy" if qn.harness == "antigravity" else qn.harness
            models_txt = f" ({', '.join(qn.models)})" if qn.models else ""
            eta_txt = (
                (
                    f" · 预计 {qn.reset_hint} 后重置"
                    if app.language == "zh"
                    else f" · resets in {qn.reset_hint}"
                )
                if qn.reset_hint
                else ""
            )
            fb_txt = (
                (
                    f" — 已自动由 {', '.join(qn.active_fallbacks[:3])} 接力运行"
                    if app.language == "zh"
                    else f" — automatically failed over to {', '.join(qn.active_fallbacks[:3])}"
                )
                if qn.active_fallbacks
                else (
                    " — 部分角色等待可用模型槽位"
                    if app.language == "zh"
                    else " — some roles waiting for healthy model slots"
                )
            )
            q_line = Text()
            q_line.append(
                f"⚡ {app.tr('Partial quota')}  ",
                style=f"bold {COLOR_AMBER}",
            )
            q_line.append(f"{h_badge}{models_txt}{eta_txt}{fb_txt}  ")
            q_line.append(
                f"⚙ {app.tr('Models & budgets')} (b) →",
                style=Style(
                    color=COLOR_BLUE,
                    bold=True,
                    meta={"@click": "app.open_budget_settings"},
                ),
            )
            parts.append(MaxWidthBlock(q_line, max_width=PROSE_MAX_WIDTH))

    # Section 1: Actionable resource-cleanup callout (shown only when active).
    pending_cleanup = [
        item.exploration_id for item in items if item.cleanup_pending and item.exploration_id
    ]
    if pending_cleanup:
        warn = Text()
        warn.append(
            f"! {app.tr('Experiment cleanup unconfirmed')}  ",
            style=f"bold {COLOR_ROSE}",
        )
        node_list = ", ".join(f"#{eid}" for eid in pending_cleanup)
        warn.append(
            app.tr("Verify jobs stopped before reusing resources: {nodes}").format(nodes=node_list),
            style=COLOR_ROSE,
        )
        parts.append(MaxWidthBlock(warn, max_width=PROSE_MAX_WIDTH))

    # Section 2: Collapsible task goal (major section fold + inline preview/full toggle when long).
    if goal:
        if parts:
            parts.append(Text(""))
        goal_heading, goal_sec_expanded = details.collapsible_section_heading(
            app.tr("Goal"),
            section_key="overview:goal",
        )
        parts.append(goal_heading)
        if goal_sec_expanded:
            compact_goal = clean_inline_latex(" ".join(goal.split()))
            is_long_goal = (
                display_cell_len(compact_goal) > GOAL_COLLAPSE_CELLS or goal.count("\n") >= 3
            )
            if not is_long_goal:
                parts.append(
                    MaxWidthBlock(ProseText(compact_goal), max_width=PROSE_MAX_WIDTH, indent="  ")
                )
            elif not details.goal_expanded:
                snippet = summarize_goal_preview(compact_goal, GOAL_PREVIEW_CELLS)
                preview = ProseText(snippet)
                preview.append(
                    f"  ▸ {app.tr('Show full goal')}",
                    style=Style(color=COLOR_BLUE, meta={"@click": "app.toggle_goal"}),
                )
                parts.append(MaxWidthBlock(preview, max_width=PROSE_MAX_WIDTH, indent="  "))
            else:
                parts.append(
                    MaxWidthBlock(
                        details.cached_markdown(goal), max_width=PROSE_MAX_WIDTH, indent="  "
                    )
                )
                parts.append(
                    Text(
                        f"  ▾ {app.tr('Collapse goal')}",
                        style=Style(color=COLOR_BLUE, meta={"@click": "app.toggle_goal"}),
                    )
                )

    # Section 2a: Compact clickable workspace digest (`当前最优` + `消息` / `共享基建` / `知识沉淀`).
    active_conditions = active_benchmark_conditions(details)
    if digest_row := render_overview_digest(details, active_conditions):
        if parts:
            parts.append(Text(""))
        parts.append(MaxWidthBlock(digest_row, max_width=TABLE_MAX_WIDTH, indent="  "))

    # Section 2a2: Live inner experiment dashboard on Layer-2 outer RSI sessions.
    is_root = getattr(app, "is_root_view", True)
    inner_pulse = read_inner_experiment_pulse(app.session_directory) if is_root else None
    if inner_pulse is not None:
        if parts:
            parts.append(Text(""))
        parts.extend(render_inner_experiment_pulse(details, inner_pulse))

    # Section 2b: Subordinate subworkflows and task sessions.
    inner_sessions = getattr(app, "root_inner_sessions", ()) if is_root else ()
    if inner_sessions:
        if parts:
            parts.append(Text(""))
        inner_heading, inner_expanded = details.collapsible_section_heading(
            app.tr("Subworkflows"),
            section_key="overview:inner_sessions",
            subtitle=app.tr("{count} runs").format(count=len(inner_sessions)),
        )
        parts.append(inner_heading)
        if inner_expanded:
            avail_w = min(TABLE_MAX_WIDTH, details.available_content_width())
            state_labels = {
                "running": app.tr("Running"),
                "stopped": app.tr("Paused"),
                "paused": app.tr("Paused"),
                "completed": app.tr("Completed"),
                "failed": app.tr("Failed"),
                "interrupted": app.tr("Interrupted"),
            }
            prepared_rows: list[tuple[Text, Text, str, str, bool, Text, Text]] = []
            max_name_w = 0
            max_wf_w = 0
            max_prog_w = 0
            open_label = app.tr("Open →")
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

                progress_parts = [state_labels.get(sess.state, sess.state or "—")]
                if sess.inner_node_count > 0:
                    counts_text = (
                        app.tr("{total} nodes ({mature} mature)").format(
                            total=sess.inner_node_count,
                            mature=sess.inner_mature_count,
                        )
                        if sess.inner_mature_count > 0
                        else app.tr("{total} nodes").format(total=sess.inner_node_count)
                    )
                    progress_parts.append(counts_text)
                if sess.knowledge_count > 0:
                    progress_parts.append(
                        app.tr("{count} articles").format(count=sess.knowledge_count)
                    )
                prog_txt = " · ".join(progress_parts)
                max_prog_w = max(max_prog_w, display_cell_len(prog_txt))
                prog_cell = Text(prog_txt, style=COLOR_SKY if sess.live else "dim")
                open_cell = Text(
                    open_label,
                    style=Style(color=COLOR_BLUE, meta=click_meta),
                )
                prepared_rows.append(
                    (name_cell, wf_cell, chain, clean_nm, sess.live, prog_cell, open_cell)
                )

            fixed_w = max_name_w + max_wf_w + max_prog_w + open_w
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
                    node_cell.append(chain, style=f"bold {COLOR_BLUE}" if is_live else "dim")
                    rem = node_budget - display_cell_len(chain) - 1
                    if clean_nm and rem >= 4:
                        nm_snip, _ = summarize_lead_text(clean_nm, rem)
                        node_cell.append(f" {nm_snip}", style="" if is_live else "dim")
                else:
                    node_cell.append("—", style="dim")
                sess_table.add_row(name_cell, wf_cell, node_cell, prog_cell, open_cell)
            parts.append(MaxWidthBlock(sess_table, max_width=avail_w))

    # Section 3: Condition-grouped benchmark tables (shown when numeric measurements exist).
    if active_conditions:
        measurement_blocks = render_overview_measurements(details, active_conditions, items)
        if measurement_blocks:
            if parts:
                parts.append(Text(""))
            parts.extend(measurement_blocks)

    # Section 4: Complete exploration progress ordered by status and distinguished by color.
    prenode_rows = active_prenode_activities(details)
    if items or prenode_rows:
        if parts:
            parts.append(Text(""))
        parts.extend(render_overview_explorations(details, items, prenode_rows))
    elif not goal:
        if parts:
            parts.append(Text(""))
        parts.append(Text(app.empty_message(), style="dim"))

    return Group(*parts)


def render_overview_digest(
    details: ProgressDetails,
    active_conditions: list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]],
) -> Text | None:
    """Build a compact clickable bar surfacing top measured gain and shared/knowledge counts."""
    app = details.app
    pills: list[Text] = []

    if active_conditions:
        _, primary_series = active_conditions[0]
        if primary_series:
            key, observations = primary_series[0]
            _, metric, _, _ = key
            baseline = app.baselines.get(key)
            best_obs: Observation | None = None
            best_gain: float | None = None
            for obs in observations:
                if obs.exploration_id == BASELINE_ID or obs.measurement.status != "valid":
                    continue
                gain = improvement_percent(obs.measurement, baseline)
                if gain is not None and gain > 0.05 and (best_gain is None or gain > best_gain):
                    best_gain = gain
                    best_obs = obs
            if best_obs is not None and best_gain is not None:
                best_pill = Text()
                best_pill.append(f"{app.tr('Best vs #0')} ", style="dim")
                val_txt = (
                    format_overview_number(best_obs.measurement.value)
                    if best_obs.measurement.value is not None
                    else ""
                )
                gain_txt = format_improvement_percent(best_gain)
                click_best = {
                    "@click": f"app.jump_to_node({best_obs.exploration_id!r}, 'experiment')"
                }
                best_pill.append(
                    f"#{best_obs.exploration_id}",
                    style=Style(color=COLOR_GREEN, bold=True, meta=click_best),
                )
                best_pill.append(
                    f" {metric} {val_txt} ({gain_txt})",
                    style=Style(color=COLOR_GREEN, meta=click_best),
                )
                pills.append(best_pill)

    resources = read_resource_telemetry(app.session_directory, app.items)
    if resources.configured_count > 0:
        res_pill = Text()
        res_pill.append(f"{app.tr('Compute slots')} ", style="dim")
        res_txt = (
            app.tr("{online} online · {busy} in use ({total} total)").format(
                online=resources.online_count,
                busy=resources.in_use_count,
                total=resources.configured_count,
            )
            if resources.configured_count != resources.online_count
            else app.tr("{online} online · {busy} in use").format(
                online=resources.online_count,
                busy=resources.in_use_count,
            )
        )
        res_pill.append(
            res_txt,
            style=Style(
                color=COLOR_GREEN if resources.in_use_count > 0 else COLOR_SKY,
                bold=resources.in_use_count > 0,
                meta={"@click": "app.open_detail_tab('cost-tab')"},
            ),
        )
        pills.append(res_pill)

    shared_entries = getattr(app, "shared_entries", ())
    msg_total = sum(e.message_count for e in shared_entries if e.is_message_channel)
    shared_files_total = sum(1 for e in shared_entries if not e.is_message_channel)
    kb_total = len(getattr(app, "knowledge_entries", ())) + len(
        getattr(app, "meta_knowledge_entries", ())
    )
    shared_click = {"@click": "app.open_detail_tab('shared-tab')"}
    if msg_total > 0:
        p = Text()
        p.append(
            app.tr("{count} messages").format(count=msg_total),
            style=Style(color=COLOR_BLUE, meta=shared_click),
        )
        pills.append(p)
    if shared_files_total > 0:
        p = Text()
        p.append(
            app.tr("{count} shared files").format(count=shared_files_total),
            style=Style(color=COLOR_BLUE, meta=shared_click),
        )
        pills.append(p)
    if kb_total > 0:
        p = Text()
        p.append(
            app.tr("{count} knowledge articles").format(count=kb_total),
            style=Style(color=COLOR_BLUE, meta={"@click": "app.open_detail_tab('knowledge-tab')"}),
        )
        pills.append(p)

    if not pills:
        return None
    bar = ProseText()
    for idx, pill in enumerate(pills):
        if idx > 0:
            bar.append("   ·   ", style="dim")
        bar.append_text(pill)
    return bar


def render_inner_experiment_pulse(
    details: ProgressDetails,
    pulse: InnerExperimentPulse,
) -> list[RenderableType]:
    """Render live inner experiment frontier metrics, GPU slots, and active runs on Layer-2 `Overview`."""
    app = details.app
    subtitle = f"{pulse.session_name} · " + app.tr("{mature} mature / {total} nodes").format(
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
        strip.append("  ·  ", style="dim")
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
        strip.append("  ·  ", style="dim")
        strip.append(" · ".join(stat_bits))
    strip.append("   ")
    strip.append(
        app.tr("Open experiments →"),
        style=Style(color=COLOR_BLUE, bold=True, meta=open_meta),
    )
    blocks.append(MaxWidthBlock(strip, max_width=TABLE_MAX_WIDTH, indent="  "))

    if pulse.frontier_metrics:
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
        for row in pulse.frontier_metrics:
            unit_short = compact_metric_unit(row.unit) or row.unit
            unit_suffix = f" {unit_short}" if unit_short else ""
            label_txt = f"{row.condition} · {row.metric}" if row.condition else row.metric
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
                    node_cell.append(" · ", style="dim")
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
            mtable.add_row(
                Text(label_txt),
                Text(base_str, style="dim"),
                Text(best_str, style=best_style),
                gain_cell,
                node_cell,
            )
        blocks.append(MaxWidthBlock(mtable, max_width=TABLE_MAX_WIDTH, indent="  "))

    if pulse.active_feed:
        avail_w = max(48, min(TABLE_MAX_WIDTH, details.available_content_width()) - 4)
        for feed in pulse.active_feed[:5]:
            line = Text(no_wrap=True)
            if feed.status == "experimenting":
                glyph, st_lbl, st_color = "●", app.tr("Running"), COLOR_SKY
            elif feed.status == "pending_confirmation" or feed.has_valid_measurements:
                glyph, st_lbl, st_color = "◌", app.tr("Awaiting review"), COLOR_GREEN
            elif feed.status == "queued_for_experiment":
                glyph, st_lbl, st_color = "◷", app.tr("Queued"), COLOR_AMBER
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
                meta_bits.append(feed.owner)
            if meta_bits:
                line.append(f" ({' · '.join(meta_bits)})", style="dim")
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
) -> Text:
    """Build clickable `● Milestones chart  ○ Trajectory chart` right-aligned selector."""
    selector = Text(no_wrap=True)
    for idx, (kind_val, label_key) in enumerate(
        (("milestones", "Milestones chart"), ("search", "Trajectory chart"))
    ):
        if idx > 0:
            selector.append("  ")
        selected = active_kind == kind_val
        dot = "● " if selected else "○ "
        selector.append(
            f"{dot}{tr(label_key)}",
            style=Style(
                color=COLOR_BLUE if selected else None,
                bold=selected,
                dim=not selected,
                meta={"@click": f"app.set_chart_kind({kind_val!r})"},
            ),
        )
    return selector


def render_overview_measurements(
    details: ProgressDetails,
    active_conditions: list[tuple[str, list[tuple[ComparisonKey, list[Observation]]]]],
    items: list[ExplorationItem],
) -> list[RenderableType]:
    """Render all measured branches per condition without folding, using status and lineage colors."""
    app = details.app
    blocks: list[RenderableType] = []
    single_condition = len(active_conditions) == 1
    avail_width = details.available_content_width()
    charts_view = getattr(app, "charts_view", None)
    active_kind = charts_view.chart_kind if charts_view is not None else "milestones"
    bench_heading, bench_expanded = details.collapsible_section_heading(
        app.tr("Benchmark comparison"),
        section_key="overview:benchmark",
    )
    header_bar = Table.grid(expand=True)
    header_bar.add_column(no_wrap=True)
    header_bar.add_column(justify="right", no_wrap=True)
    header_bar.add_row(
        bench_heading,
        build_chart_kind_selector(active_kind=active_kind, tr=app.tr),
    )
    blocks.append(header_bar)
    if not bench_expanded:
        return blocks

    for cond_idx, (condition, series) in enumerate(active_conditions):
        if cond_idx > 0:
            blocks.append(Text(""))
        if single_condition:
            blocks.append(Text(f"  ◆ {condition}", style=f"bold {COLOR_BLUE}"))
        else:
            cond_heading, cond_expanded = details.collapsible_section_heading(
                f"◆ {condition}",
                section_key=f"overview:benchmark:{condition}",
                indent="  ",
            )
            blocks.append(cond_heading)
            if not cond_expanded:
                continue

        measured_ids = {obs.exploration_id for _, observations in series for obs in observations}
        row_items = [
            item
            for item in items
            if item.exploration_id == BASELINE_ID or item.exploration_id in measured_ids
        ]

        max_node_cells = max(
            (
                display_cell_len(
                    f"#{it.exploration_id or ''} "
                    f"{app.tr('Baseline') if it.exploration_id == BASELINE_ID else ' '.join(it.name.split())}".strip()
                )
                for it in row_items
            ),
            default=16,
        )
        node_col_width = min(36, max(16, max_node_cells))
        max_metric_cols = max(2, (avail_width - node_col_width - 4) // 22)
        chunks = split_balanced_chunks(series, max_metric_cols)
        cols_per_row = len(chunks[0]) if chunks else 1
        for chunk_idx, chunk in enumerate(chunks):
            if chunk_idx > 0:
                blocks.append(Text(""))
            pad_cols = cols_per_row - len(chunk) if len(chunks) > 1 else 0
            table = Table(
                expand=True,
                padding=(0, 2),
                border_style="dim",
                header_style="bold dim",
                pad_edge=False,
                box=None,
            )
            table.add_column(
                app.tr("Node"),
                width=node_col_width,
                no_wrap=True,
                overflow="ellipsis",
            )
            obs_by_item: list[tuple[ComparisonKey, dict[str, Observation], float | None]] = []
            for key, observations in chunk:
                cond, metric, unit, direction = key
                arrow = "↑" if direction == "higher" else "↓"
                short_unit = compact_metric_unit(unit)
                col_title = format_metric_column_header(
                    metric, short_unit, arrow, is_zh=(app.language == "zh")
                )
                click_action = (
                    f"app.open_metric_chart_png({cond!r}, {metric!r}, {unit!r}, {direction!r})"
                )
                col_header = Text()
                for line_idx, part in enumerate(col_title.splitlines()):
                    if line_idx > 0:
                        col_header.append("\n")
                    col_header.append(
                        part,
                        style=Style(color=COLOR_BLUE, bold=True, meta={"@click": click_action}),
                    )
                table.add_column(col_header, justify="right", ratio=1)
                item_map = {obs.exploration_id: obs for obs in observations}
                best_col_gain: float | None = None
                baseline = app.baselines.get(key)
                for obs in observations:
                    if obs.exploration_id == BASELINE_ID or obs.measurement.status != "valid":
                        continue
                    g = improvement_percent(obs.measurement, baseline)
                    if g is not None and g >= 0.5 and (best_col_gain is None or g > best_col_gain):
                        best_col_gain = g
                obs_by_item.append((key, item_map, best_col_gain))
            for _ in range(pad_cols):
                table.add_column("", justify="right", ratio=1)

            items_by_id = {it.exploration_id: it for it in items if it.exploration_id is not None}
            for item in row_items:
                eid = item.exploration_id or ""
                status = app.display_status(item)
                muted_row = eid == BASELINE_ID or status in ("retired", "rejected")
                node_color = resolve_node_display_color(
                    item, status, baselines=app.baselines, items_by_id=items_by_id
                )
                id_color: str | None = (
                    None if muted_row else (node_color if node_color != "default" else COLOR_BLUE)
                )
                click = {"@click": f"app.jump_to_node({eid!r}, 'experiment')"}
                node_cell = Text(no_wrap=True)
                node_cell.append(
                    f"#{eid}",
                    style=Style(
                        color=id_color,
                        bold=not muted_row,
                        dim=muted_row,
                        meta=click,
                    ),
                )
                short_name = (
                    app.tr("Baseline") if eid == BASELINE_ID else " ".join(item.name.split())
                )
                if short_name:
                    node_cell.append(
                        f" {short_name}",
                        style=Style(dim=muted_row, meta=click),
                    )

                cells: list[RenderableType] = [node_cell]
                row_obs = [item_map.get(eid) for _, item_map, _ in obs_by_item]
                all_failed = (
                    eid != BASELINE_ID
                    and len(row_obs) > 1
                    and all(
                        obs is not None
                        and obs.measurement.status == "failed"
                        and obs.measurement.value is None
                        for obs in row_obs
                    )
                )
                for col_idx, (key, item_map, best_col_gain) in enumerate(obs_by_item):
                    if all_failed:
                        cells.append(
                            Text(app.tr("Failed"), style=f"dim {COLOR_ROSE}", no_wrap=True)
                            if col_idx == 0
                            else Text("—", style="dim", no_wrap=True)
                        )
                        continue
                    cells.append(
                        format_overview_metric_cell(
                            details,
                            eid,
                            key,
                            item_map.get(eid),
                            item_map=item_map,
                            best_col_gain=best_col_gain,
                        )
                    )
                for _ in range(pad_cols):
                    cells.append(Text(""))
                table.add_row(*cells)
            blocks.append(MaxWidthBlock(table, max_width=None, indent="  "))

    return blocks


def format_overview_metric_cell(
    details: ProgressDetails,
    exploration_id: str,
    key: ComparisonKey,
    observation: Observation | None,
    *,
    item_map: dict[str, Observation] | None = None,
    best_col_gain: float | None = None,
) -> Text:
    """Format one `value (+gain%)` cell using `#0` and measured-ancestor progress for color."""
    app = details.app
    baseline = app.baselines.get(key)
    if exploration_id == BASELINE_ID:
        if baseline is not None:
            cell = Text(format_overview_number(baseline.value), style="dim", no_wrap=True)
            if baseline.source.exploration_id != BASELINE_ID:
                tag = app.tr("control #{source}").format(source=baseline.source.exploration_id)
                cell.append(f" ({tag})", style="dim")
            return cell
        if observation is not None and observation.measurement.status == "failed":
            return Text(app.tr("Failed"), style=COLOR_ROSE, no_wrap=True)
        return Text("—", style="dim", no_wrap=True)

    if observation is None:
        return Text("—", style="dim", no_wrap=True)
    measurement = observation.measurement
    if measurement.status == "failed":
        return Text(app.tr("Failed"), style=COLOR_ROSE, no_wrap=True)
    if measurement.status == "reference":
        val = format_overview_number(measurement.value) if measurement.value is not None else "—"
        return Text(f"{val} ({app.tr('ref')})", style=COLOR_AMBER, no_wrap=True)

    val_str = format_overview_number(measurement.value) if measurement.value is not None else "—"
    gain = improvement_percent(measurement, baseline)
    if gain is None:
        return Text(val_str, style=COLOR_SKY, no_wrap=True)

    items_by_id = {it.exploration_id: it for it in app.items if it.exploration_id is not None}
    item_obj = items_by_id.get(exploration_id)
    tier = (
        classify_measurement_gain(
            item_obj, measurement, baselines=app.baselines, items_by_id=items_by_id
        )
        if item_obj is not None
        else ("parent" if gain > 0.05 else ("regressed" if gain < -0.05 else "neutral"))
    )
    if item_obj is None and item_map and gain > 0.05:
        for ancestor_id in observation.ancestor_ids:
            if ancestor_id == BASELINE_ID:
                continue
            anc_obs = item_map.get(ancestor_id)
            if (
                anc_obs is not None
                and anc_obs.measurement.status == "valid"
                and anc_obs.measurement.value is not None
            ):
                anc_gain = relative_improvement_percent(measurement, anc_obs.measurement.value)
                if anc_gain is not None and anc_gain <= 0.05:
                    tier = "baseline_only"
                    break

    is_winner = best_col_gain is not None and tier == "parent" and abs(gain - best_col_gain) < 1e-6
    gain_label = format_improvement_percent(gain)
    if tier == "parent":
        return Text.assemble(
            (val_str, "bold" if is_winner else ""),
            (f" ({gain_label})", f"bold {COLOR_GREEN}" if is_winner else COLOR_GREEN),
            no_wrap=True,
        )
    if tier in ("baseline_only", "parent_only"):
        return Text.assemble(
            (val_str, ""),
            (f" ({gain_label})", COLOR_LIME),
            no_wrap=True,
        )
    if gain < -0.05:
        return Text.assemble(
            (val_str, "dim"),
            (f" ({gain_label})", COLOR_ROSE),
            no_wrap=True,
        )
    return Text(val_str, style="dim", no_wrap=True)


def active_prenode_activities(details: ProgressDetails) -> list[tuple[str, str]]:
    """Return `(actor_label, activity_text)` for live members working before registering a `#ID` node."""
    app = details.app
    if not app.show_live_progress:
        return []
    rows: list[tuple[str, str]] = []
    for member in app.team_snapshot.members:
        if member.state != "running" or not member.step:
            continue
        if member.step in (
            "study_framework",
            "prepare_baseline",
            "check_reference_adoption",
            "select_direction",
            "resume_guidance",
        ):
            wg_label = app.team_graph.localize_group_badge(member.workgroup)
            actor = f"{wg_label} ({member.agent})"
            activity = app.team_graph.describe_member_activity(member, "running")
            rows.append((actor, activity))
    return rows


def render_overview_explorations(
    details: ProgressDetails,
    items: list[ExplorationItem],
    prenode_rows: Sequence[tuple[str, str]] = (),
) -> list[RenderableType]:
    """Render all exploration branches ordered by status priority and distinguished by color."""
    app = details.app
    status_counts: dict[str, int] = defaultdict(int)
    for item in items:
        status_counts[app.display_status(item)] += 1

    subtitle_parts = [app.tr("{count} nodes").format(count=len(items))]
    for status_key in OVERVIEW_STATUS_ORDER:
        count = status_counts.get(status_key, 0)
        if count:
            subtitle_parts.append(f"{count} {app.exploration_status_label(status_key)}")
    exp_heading, exp_expanded = details.collapsible_section_heading(
        app.tr("Explorations"),
        section_key="overview:explorations",
        subtitle=" · ".join(subtitle_parts),
    )
    blocks: list[RenderableType] = [exp_heading]
    if not exp_expanded:
        return blocks

    ordered_items = sorted(
        items,
        key=lambda it: (
            0
            if it.exploration_id == BASELINE_ID
            else OVERVIEW_STATUS_PRIORITY.get(app.display_status(it), 99),
        ),
    )
    primary_items: list[ExplorationItem] = []
    unadopted_items: list[ExplorationItem] = []
    for it in ordered_items:
        if it.exploration_id != BASELINE_ID and app.display_status(it) in ("retired", "rejected"):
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
    for actor, activity in prenode_rows:
        row = Text("  ")
        row.append("◌ ", style=COLOR_BLUE)
        row.append(actor, style=f"bold {COLOR_BLUE}")
        row.append(f"  ·  {activity}", style="dim")
        blocks.append(MaxWidthBlock(row, max_width=PROSE_MAX_WIDTH))

    return blocks


def append_overview_branch_rows(
    details: ProgressDetails,
    blocks: list[RenderableType],
    branch_items: list[ExplorationItem],
) -> None:
    """Append formatted exploration rows onto `blocks` with smart vertical rhythm."""
    app = details.app
    items_by_id = {it.exploration_id: it for it in app.items if it.exploration_id is not None}
    prev_had_body = False
    for idx, item in enumerate(branch_items):
        eid = item.exploration_id or ""
        status = app.display_status(item)
        color = resolve_node_display_color(
            item, status, baselines=app.baselines, items_by_id=items_by_id
        )
        glyph = STATUS_GLYPHS.get(status, "◦")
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
        row = Text("  ")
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
        if owner_badge := compact_node_owner_badge(app, item, max_cells=32):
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

        status_text = app.exploration_status_label(status, item)
        inactive = app.inactive_exploration_label(status, item)
        live_elapsed = app.usage_summary.active_seconds if app.show_live_progress else None
        node_secs = item.node_duration_seconds(live_elapsed)
        if status == "experimenting" and item.estimated_seconds and not has_body:
            template = "estimated {duration}" if inactive else "Running · est. {duration}"
            timing = app.tr(template).format(duration=format_seconds(item.estimated_seconds))
            status_text = f"{status_text} · {timing}" if inactive else timing
        elif (
            not inactive
            and status in ("approved", "exploring")
            and item.prior_stage_durations
            and not has_body
        ):
            status_text = app.tr("Stage {stage} · implementing").format(
                stage=len(item.prior_stage_durations) + 1
            )
        meta_parts.append(status_text)
        if node_secs is not None and node_secs > 0:
            meta_parts.append(format_seconds(node_secs))

        row.append("   ", style="dim")
        for idx, part in enumerate(meta_parts):
            if idx > 0:
                row.append(" · ", style="dim")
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
        adopted_label = app.tr("Adopted {conditions}").format(
            conditions=", ".join(item.adopted_conditions)
        )
        summary.append(adopted_label, style=f"bold {COLOR_GREEN}")

    localized_note = localize_system_summary(
        item.experiment_summary or item.analysis_summary or "",
        app.language,
    )
    raw_note = REDUNDANT_NODE_LEAD_RE.sub("", strip_markdown_inline(localized_note)).strip()
    if raw_note:
        snippet, truncated = summarize_lead_text(raw_note, OVERVIEW_NOTE_CELLS)
        if summary:
            summary.append(" · ", style="dim")
        summary.append(snippet, style="dim" if muted else "")
        if truncated:
            summary.append(
                f"  {app.tr('Details →')}",
                style=Style(
                    color=COLOR_BLUE,
                    meta={"@click": f"app.jump_to_node({eid!r}, {target_tab!r})"},
                ),
            )
        return summary

    if item.measurements:
        footer_text, footer_style = app.graph.card_footer(item, status)
        if footer_text:
            if summary:
                summary.append(" · ", style="dim")
            summary.append(footer_text, style="dim" if muted else footer_style)
            return summary
    if item.branch_stop_reason:
        snippet, _ = summarize_lead_text(
            strip_markdown_inline(item.branch_stop_reason), OVERVIEW_NOTE_CELLS
        )
        if summary:
            summary.append(" · ", style="dim")
        summary.append(snippet, style="dim")
        return summary
    return summary if summary else None
