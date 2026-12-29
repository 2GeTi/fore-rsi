# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Selected exploration node `Proposal` and `Experiments` tab renderers for `ProgressDetails`."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Group, RenderableType
from rich.style import Style
from rich.table import Table
from rich.text import Text

from forersi.agent_runtimes.usage.saved_transcript import normalize_model_and_effort
from forersi.agent_runtimes.usage.store import split_member_reference
from forersi.agent_runtimes.usage.summary import format_token_count, format_usd
from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    ParentComparisonSummary,
    comparison_key,
    format_improvement_percent,
    relative_improvement_percent,
    resolve_parent_metric_anchors,
)
from forersi.reporting.chart_layout import localize_metric_identifier
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_LIME,
    COLOR_ROSE,
    COLOR_SKY,
    classify_measurement_gain,
    clean_model_label,
    collect_session_account_peer_labels,
    compact_metric_unit,
    format_compact_account_handle,
    format_model_effort_badge,
    gain_tier,
    gain_tier_styles,
    is_multi_account_session,
    localize_system_summary,
    localize_workgroup_name,
    resolve_member_account_label,
    resolve_node_agent_role,
    resolve_node_role_account,
    resolve_node_role_model,
)
from forersi.ui.tui.work_progress.panels.detail_widgets import (
    PROSE_MAX_WIDTH,
    TABLE_MAX_WIDTH,
    DisclosureBody,
    MaxWidthBlock,
    ProseText,
    clean_inline_latex,
    display_cell_len,
    format_action_button,
    format_overview_number,
    split_balanced_chunks,
)
from forersi.ui.tui.work_progress.panels.overview_benchmark import build_measurement_color_legend
from forersi.ui.tui.work_progress.panels.overview_model import format_subworkflow_progress_text
from forersi.ui.tui.work_progress.session.node_projection import (
    ProvisionalNode,
    resolve_provisional_visual,
)
from forersi.ui.tui.work_progress.session.node_timing import ActiveNodePhase, NodePhaseTimings
from forersi.ui.tui.work_progress.session.subworkflows import NodeInnerSession
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult
from forersi.workflow_runtimes.exploration_pool import (
    format_knowledge_ref_label,
    format_minute_duration,
    parse_exploration_record,
    resolve_item_knowledge_refs,
)

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.panels.details import ProgressDetails
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = [
    "clean_inline_record_markdown",
    "render_experiments_view",
    "render_proposal_view",
    "render_provisional_proposal_view",
]

LONG_EXPERIMENT_RESULT_CHARS = 480
INLINE_ADOPTION_HEADER_RE = re.compile(
    r"^\*\*Adopted from reference session `[^`]+`[^\n]*\n(?:.*?\n)?---\s*\n+",
    flags=re.DOTALL,
)


def render_proposal_view(details: ProgressDetails, item: ExplorationItem) -> RenderableType:
    """Format node banner, associated subworkflows, conclusions/blockers, proposal, and disclosures."""
    app = details.app
    parts: list[RenderableType] = [
        *render_node_header_block(details, item, show_inline_sessions=False),
        Text(""),
    ]

    # Section 0: Associated subworkflows / subordinate sessions bound to this node.
    if item.exploration_id and (
        node_sessions := app.view.snapshot.node_inner_sessions.get(item.exploration_id)
    ):
        parts.extend(render_node_subworkflows_section(details, item.exploration_id, node_sessions))
        parts.append(Text(""))

    # Section 1: Outcome, adoption, or blocker callouts inside a quiet vertical rail.
    callout_blocks: list[RenderableType] = []
    if item.analysis_summary:
        localized_conclusion = localize_system_summary(item.analysis_summary, app.language)
        callout_blocks.append(details.cached_markdown(localized_conclusion))
    norm_analysis = " ".join((item.analysis_summary or "").split())
    norm_stop = " ".join((item.branch_stop_reason or "").split())
    norm_causal = " ".join(item.causal_notes.split())
    if norm_causal and norm_causal not in (norm_analysis, norm_stop):
        callout_blocks.append(details.cached_markdown(item.causal_notes))
    meta_callout = ProseText()
    if item.adopted_conditions:
        append_meta_line(
            meta_callout,
            app.tr("Adopted conditions"),
            ", ".join(item.adopted_conditions),
            label_style="dim",
            value_style=COLOR_GREEN,
        )
    if item.reusable_contributions:
        append_meta_line(
            meta_callout,
            app.tr("Reusable contributions"),
            "; ".join(item.reusable_contributions),
            label_style="dim",
            value_style="",
        )
    if item.branch_stop_reason and (cleaned_stop := format_branch_stop_reason(item)):
        append_meta_line(
            meta_callout,
            app.tr("Branch stop reason"),
            clean_inline_latex(cleaned_stop),
            label_style=f"bold {COLOR_AMBER}",
            value_style="",
        )
    if blocker := app.view.node_visual(item).blocker:
        append_meta_line(
            meta_callout,
            app.tr("Blocked"),
            clean_inline_latex(blocker),
            label_style=f"bold {COLOR_LAVENDER}",
            value_style=COLOR_LAVENDER,
        )
    if meta_callout:
        callout_blocks.append(meta_callout)
    if callout_blocks:
        callout_heading, callout_expanded = details.collapsible_section_heading(
            app.tr("Conclusion"),
            section_key="node:conclusion",
        )
        parts.append(callout_heading)
        if callout_expanded:
            parts.append(
                DisclosureBody(MaxWidthBlock(Group(*callout_blocks), max_width=PROSE_MAX_WIDTH))
            )
        parts.append(Text(""))

    # Section 2: Collapsible plain-language proposal summary.
    desc_heading, desc_expanded = details.collapsible_section_heading(
        app.tr("Proposal summary"),
        section_key="node:proposal_summary",
    )
    parts.append(desc_heading)
    if desc_expanded:
        parts.append(
            MaxWidthBlock(
                details.cached_markdown(item.description),
                max_width=PROSE_MAX_WIDTH,
                indent="  ",
            )
        )
        proposal_meta = ProseText()
        if item.mechanism_family:
            append_meta_line(
                proposal_meta,
                app.tr("Mechanism family"),
                item.mechanism_family,
                label_style="dim",
                value_style=COLOR_BLUE,
            )
        if item.external_refs:
            refs_preview = ", ".join(item.external_refs[:6])
            if len(item.external_refs) > 6:
                refs_preview = f"{refs_preview} (+{len(item.external_refs) - 6})"
            append_meta_line(
                proposal_meta,
                app.tr("External references"),
                refs_preview,
                label_style="dim",
                value_style="",
            )
        resolved_kb_refs = resolve_item_knowledge_refs(item)
        if resolved_kb_refs:
            kb_preview = ", ".join(
                format_knowledge_ref_label(path, is_disproved, code=False)
                for path, is_disproved in resolved_kb_refs[:6]
            )
            if len(resolved_kb_refs) > 6:
                kb_preview = f"{kb_preview} (+{len(resolved_kb_refs) - 6})"
            append_meta_line(
                proposal_meta,
                app.tr("Knowledge references"),
                kb_preview,
                label_style="dim",
                value_style="",
            )
        if proposal_meta:
            parts.append(
                MaxWidthBlock(
                    proposal_meta,
                    max_width=PROSE_MAX_WIDTH,
                    indent="  ",
                )
            )
        if expected_blocks := render_proposal_expected_targets(details, item):
            parts.extend(expected_blocks)

    # Section 3: Collapsible disclosures (`Fast probe (<15s)`, `Design & iteration log`, `Experiment request`, `Commands`).
    disclosures: list[list[RenderableType]] = []
    if probe_markdown := _format_fast_probe_markdown(item):
        disclosures.append(
            render_collapsible_markdown_section(
                details,
                title=app.tr("Fast probe (<15s)"),
                section_key="node:probe",
                markdown_text=probe_markdown,
            )
        )
    if inline_record := extract_inline_record_markdown(details, item):
        disclosures.append(
            render_collapsible_markdown_section(
                details,
                title=app.tr("Design & iteration log"),
                section_key="node:record",
                markdown_text=inline_record,
            )
        )
    if item.experiment_spec:
        disclosures.append(
            render_collapsible_markdown_section(
                details,
                title=app.tr("Experiment request"),
                section_key="node:spec",
                markdown_text=item.experiment_spec,
            )
        )
    if item.experiment_commands:
        disclosures.append(render_collapsible_commands(details, item.experiment_commands))
    append_disclosure_groups(parts, disclosures)
    return Group(*parts)


def render_provisional_proposal_view(
    details: ProgressDetails,
    node: ProvisionalNode,
    *,
    elapsed_seconds: int,
    has_elapsed: bool,
) -> RenderableType:
    """Render the `Proposal` tab for a pre-node `ProvisionalNode` before a formal `#ID` exists."""
    app = details.app
    vis = resolve_provisional_visual(
        node,
        live=app.view.show_live_progress,
        completed=app.view.is_completed_session,
        language=app.language,
    )
    working = vis.working
    glyph = vis.glyph
    status_label = vis.detail_label
    status_style = f"bold {vis.color}" if (working or vis.color == COLOR_AMBER) else vis.color

    header = ProseText()
    header.append(app.tr("New node"), style=f"bold {COLOR_BLUE}")
    header.append(f"   {glyph} {status_label}", style=status_style)
    action_button = format_action_button(
        app.tr("Open {member} terminal →").format(member=node.agent),
        action=f"app.activate_team_member({node.workgroup!r}, {node.agent!r})",
    )
    raw_pane_width = max(24, (details.size.width or app.size.width or TABLE_MAX_WIDTH) - 5)
    if header.cell_len + 3 + action_button.cell_len > min(TABLE_MAX_WIDTH, raw_pane_width):
        header.append("\n")
    else:
        header.append("   ")
    header.append_text(action_button)

    owner_role = resolve_node_agent_role(app, node.agent, node.workgroup, node.role or "Explorer")
    model_id, effort_id = normalize_model_and_effort(node.model, node.effort)
    prov_acct = (
        format_compact_account_handle(
            resolve_member_account_label(app, node.workgroup, node.agent),
            max_cells=18,
            peer_labels=collect_session_account_peer_labels(app),
        )
        if is_multi_account_session(app)
        else ""
    )
    attribution_segments: list[str] = [
        format_role_owner(app.tr(owner_role), node.agent, "", account_badge=prov_acct)
    ]
    if model_id:
        model_display = f"{model_id} ({effort_id})" if effort_id else model_id
        attribution_segments.append(f"{app.tr('Model')} {model_display}")
    if node.workgroup:
        wg_label = localize_workgroup_name(node.workgroup, app.language, role=owner_role)
        if wg_label:
            attribution_segments.append(f"{app.tr('Team')} {wg_label}")

    member_usage = next(
        (
            m
            for m in app.view.snapshot.usage_summary.members
            if m.agent == node.agent and (not node.workgroup or m.workgroup == node.workgroup)
        ),
        None,
    )
    if member_usage is not None and (
        member_usage.usage.total_tokens > 0 or member_usage.usage.cost_usd > 0.0
    ):
        u = member_usage.usage
        spend_bits: list[str] = []
        if u.has_cost:
            spend_bits.append(format_usd(u.cost_usd, partial=u.unpriced_tokens > 0))
        spend_bits.append(app.tr("{turns} calls").format(turns=f"{u.turns:,}"))
        spend_bits.append(app.tr("{tokens} tok").format(tokens=format_token_count(u.total_tokens)))
        attribution_segments.append(f"{app.tr('Cost')} {'  '.join(spend_bits)}")

    timing_line = ProseText()
    timing_line.append(f"{app.tr('Current stage')}  ", style="dim")
    timing_line.append(status_label, style=status_style if working else "")
    if has_elapsed:
        timing_line.append("   ")
        timing_line.append(f"{app.tr('Elapsed')} ", style="dim")
        timing_line.append(
            format_minute_duration(elapsed_seconds),
            style="bold" if working else "",
        )
    if working and node.active_subagents > 0:
        sub_txt = (
            app.tr("sub {active}/{limit}").format(
                active=node.active_subagents,
                limit=node.max_subagents,
            )
            if node.max_subagents is not None and node.max_subagents > 0
            else app.tr("sub {active}").format(active=node.active_subagents)
        )
        timing_line.append("   ")
        timing_line.append(sub_txt, style=COLOR_SKY)

    parts: list[RenderableType] = [
        MaxWidthBlock(header, max_width=TABLE_MAX_WIDTH),
        MaxWidthBlock(
            ProseText("   ".join(attribution_segments), style="dim"), max_width=TABLE_MAX_WIDTH
        ),
        MaxWidthBlock(timing_line, max_width=TABLE_MAX_WIDTH),
        Text(""),
    ]

    stage_heading, stage_expanded = details.collapsible_section_heading(
        app.tr("Stage status"),
        section_key="node:provisional_stage",
    )
    parts.append(stage_heading)
    if stage_expanded:
        parts.append(
            MaxWidthBlock(
                ProseText(_describe_provisional_stage(node.step, is_zh=app.language == "zh")),
                max_width=PROSE_MAX_WIDTH,
                indent="  ",
            )
        )

    if node.specialty and node.specialty.strip():
        parts.append(Text(""))
        focus_heading, focus_expanded = details.collapsible_section_heading(
            app.tr("Seat focus"),
            section_key="node:provisional_focus",
        )
        parts.append(focus_heading)
        if focus_expanded:
            parts.append(
                MaxWidthBlock(
                    ProseText(clean_inline_latex(" ".join(node.specialty.split()))),
                    max_width=PROSE_MAX_WIDTH,
                    indent="  ",
                )
            )
    return Group(*parts)


def _describe_provisional_stage(step: str, *, is_zh: bool) -> str:
    """Return a plain-language explanation of what an authoring seat is doing in `step`."""
    cleaned = step.strip().lower()
    if cleaned in ("study_primary", "study_framework", "study_environment", "survey_and_screen"):
        if is_zh:
            return (
                "该席位正在通读目标代码库、剖析产物与外部一手文献源码，梳理关键瓶颈与验证边界。"
                "调研完成后将进入方向立项并登记正式 #ID 节点。双击上方卡片或按回车可直接打开该席位的实时终端对话。"
            )
        return (
            "This seat is studying the target codebase, profiling outputs, and primary external "
            "sources to map key bottlenecks before registering a formal #ID node. Double-click "
            "the card or press Enter to open its live terminal conversation."
        )
    if cleaned in (
        "prepare_baseline",
        "bootstrap_baseline",
        "adopt_reference",
        "check_reference_adoption",
    ):
        if is_zh:
            return (
                "该席位正在核验初始工作区与评测命令，准备登记 #0 基线节点。"
                "基线提交落盘后，此暂定卡片会自动切换为 #0 节点。双击上方卡片或按回车可直接打开该席位的实时终端对话。"
            )
        return (
            "This seat is verifying the initial checkout and evaluation commands to register "
            "baseline #0. Once submitted, this provisional card switches automatically to #0. "
            "Double-click the card or press Enter to open its live terminal conversation."
        )
    if cleaned in ("scope_and_design", "diagnose_inner", "evolve_or_observe"):
        if is_zh:
            return (
                "该席位正在结合运行证据与上游状态规划下一轮候选方案，尚未创建正式 #ID 节点。"
                "提交候选方案后，此暂定卡片会自动切换为对应 #ID 节点。双击上方卡片或按回车可直接打开该席位的实时终端对话。"
            )
        return (
            "This seat is analyzing runtime evidence and scoping the next candidate plan before "
            "registering a formal #ID node. Double-click the card or press Enter to open its "
            "live terminal conversation."
        )
    if is_zh:
        return (
            "该席位正在对比当前成熟前沿分支与尚未闭合的主瓶颈，确定下一轮探索假设、父节点起点与预期指标目标。"
            "提交立项后，此暂定卡片会自动切换为正式 #ID 节点。双击上方卡片或按回车可直接打开该席位的实时终端对话。"
        )
    return (
        "This seat is comparing mature frontier branches and open bottlenecks to choose its next "
        "hypothesis, parent anchor, and target metrics. Once registered, this provisional card "
        "switches automatically to the new #ID node. Double-click the card or press Enter to "
        "open its live terminal conversation."
    )


def render_proposal_expected_targets(
    details: ProgressDetails,
    item: ExplorationItem,
) -> list[RenderableType]:
    """Render `Expected targets` as aligned condition-grouped tables inside `Proposal summary`.

    Columns read `Metric | Expected value | vs strongest parent ... vs #0`, sharing the
    `Measurements` grammar and layout (`render_aligned_comparison_tables`): parent columns come
    strongest-first and every comparison cell shows `+5.01% (3900)` (or `(#13 3900)` when it falls
    back to a measured ancestor).
    """
    if item.exploration_id == BASELINE_ID:
        return []
    targets = [t for t in item.target_metrics if t.expected_value is not None]
    if not targets:
        return []
    app = details.app
    is_zh = app.language == "zh"
    items_by_id = app.view.effective_items_by_id or {
        it.exploration_id: it for it in app.view.snapshot.items if it.exploration_id is not None
    }
    by_condition: dict[str, list[ExperimentMetricResult]] = defaultdict(list)
    for target in targets:
        assert target.expected_value is not None
        by_condition[target.condition].append(
            ExperimentMetricResult(
                condition=target.condition,
                metric=target.metric,
                unit=target.unit,
                direction=target.direction,
                status="valid",
                value=float(target.expected_value),
                evidence="expected",
            )
        )
    parent_ids, strongest_id = order_parent_columns(
        item, [comparison_key(m) for rows in by_condition.values() for m in rows], items_by_id
    )
    reference_ids = [*parent_ids, BASELINE_ID]
    avail_width = details.available_content_width()
    multi_condition = len(by_condition) > 1
    val_header = app.tr("Expected" if avail_width < 56 else "Expected value")
    headers = [
        Text(app.tr("Metric"), style="bold dim", no_wrap=True),
        Text(val_header, style="bold dim", no_wrap=True),
        *(
            format_reference_column_header(
                details, item, pid, items_by_id=items_by_id, strongest=pid == strongest_id
            )
            for pid in reference_ids
        ),
    ]
    groups: list[tuple[RenderableType | None, list[list[Text]]]] = []
    for condition, expected_rows in by_condition.items():
        named = multi_condition or condition.strip().lower() not in ("", "default")
        heading = (
            MaxWidthBlock(
                ProseText(f"◆\u00a0{condition}", style=f"bold {COLOR_BLUE}"),
                max_width=avail_width,
                indent="  ",
            )
            if named
            else None
        )
        rows: list[list[Text]] = []
        for expected in expected_rows:
            assert expected.value is not None
            summary = resolve_parent_metric_anchors(
                item, comparison_key(expected), items_by_id, allow_reference=True
            )
            rows.append(
                [
                    format_measurement_metric_cell(
                        condition, expected, multi_condition=multi_condition, is_zh=is_zh
                    ),
                    Text(format_overview_number(expected.value), style="bold", no_wrap=True),
                    *(
                        format_expected_target_cell(details, expected, pid, summary=summary)
                        for pid in reference_ids
                    ),
                ]
            )
        groups.append((heading, rows))
    return [
        Text(""),
        MaxWidthBlock(
            Text(app.tr("Expected targets"), style="bold dim"), max_width=avail_width, indent="  "
        ),
        *render_aligned_comparison_tables(headers, groups, available_width=avail_width),
    ]


def render_aligned_comparison_tables(
    headers: Sequence[Text],
    groups: Sequence[tuple[RenderableType | None, Sequence[Sequence[Text]]]],
    *,
    available_width: int,
) -> list[RenderableType]:
    """Render `Metric | value | comparisons...` tables with one exact column grid across groups.

    Called by `render_measurements` and `render_proposal_expected_targets`. Each group's heading
    (`◆ sharegpt_3072in_1024out_c32_n256_l1_screen`) sits above its rows outside the grid, so a long
    condition name can never widen the metric column, and every group shares the same explicit
    column widths so values and comparisons line up vertically across conditions. Value and
    comparison columns always keep their full natural width; comparison columns split into
    balanced chunks when they cannot all sit beside a readable metric column, and only the metric
    label ellipsizes on very narrow panes. A lone group keeps its heading above the header row.
    """
    all_rows = [row for _, rows in groups for row in rows]
    natural = [
        max([headers[col].cell_len, *(row[col].cell_len for row in all_rows)])
        for col in range(len(headers))
    ]
    budget = max(16, available_width - 2)
    readable_label = min(natural[0], 14 if budget < 48 else 20)

    def column_gap(chunk: Sequence[int]) -> int:
        preferred = 3 if len(chunk) >= 3 else 4
        raw_nums = natural[1] + sum(natural[col] for col in chunk)
        num_gaps = len(chunk) + 1
        for cand_gap in (preferred, 2, 1):
            if cand_gap <= preferred and readable_label + raw_nums + cand_gap * num_gaps <= budget:
                return cand_gap
        return 1

    def fixed_width(chunk: Sequence[int]) -> int:
        return (
            natural[1] + sum(natural[col] for col in chunk) + column_gap(chunk) * (len(chunk) + 1)
        )

    comparison_columns = list(range(2, len(headers)))
    chunks: list[list[int]] = [comparison_columns]
    for chunk_size in range(len(comparison_columns), 0, -1):
        chunks = split_balanced_chunks(comparison_columns, chunk_size)
        if all(readable_label + fixed_width(chunk) <= budget for chunk in chunks):
            break

    blocks: list[RenderableType] = []
    for chunk_idx, chunk in enumerate(chunks):
        if chunk_idx > 0:
            blocks.append(Text(""))
        columns = (0, 1, *chunk)
        rem_label = budget - fixed_width(chunk)
        label_w = max(1, min(natural[0], rem_label))
        widths = [label_w, *natural[1:]]
        grid = partial(
            _comparison_grid,
            headers,
            columns=columns,
            widths=widths,
            gap=column_gap(chunk),
            width=available_width,
        )
        if len(groups) == 1:
            heading, rows = groups[0]
            if heading is not None:
                blocks.append(heading)
            blocks.append(grid(rows, show_header=True))
            continue
        blocks.append(grid((), show_header=True))
        for group_idx, (heading, rows) in enumerate(groups):
            if group_idx > 0:
                blocks.append(Text(""))
            if heading is not None:
                blocks.append(heading)
            if rows:
                blocks.append(grid(rows, show_header=False))
    return blocks


def _comparison_grid(
    headers: Sequence[Text],
    rows: Sequence[Sequence[Text]],
    *,
    columns: Sequence[int],
    widths: Sequence[int],
    gap: int,
    show_header: bool,
    width: int,
) -> MaxWidthBlock:
    """Build one borderless grid over `columns` with fixed `widths` (label left, numbers right).

    Spacing is left-only padding (`gap` cells before every column but the first): Rich's symmetric
    horizontal padding with `pad_edge=False` shaves one cell off fixed-width columns once a table
    has four or more columns, which used to clip `Expected value` and `(14.94)` into `…`.
    """
    table = Table(
        box=None,
        pad_edge=False,
        expand=False,
        show_header=show_header,
        header_style="bold dim",
        padding=(0, 0, 0, gap),
    )
    for position, col in enumerate(columns):
        if position == 0:
            table.add_column(headers[col], width=widths[col], no_wrap=True, overflow="ellipsis")
        else:
            table.add_column(headers[col], width=widths[col], justify="right", no_wrap=True)
    for row in rows:
        table.add_row(*(row[col] for col in columns))
    return MaxWidthBlock(table, max_width=width, indent="  ")


def format_expected_target_cell(
    details: ProgressDetails,
    expected: ExperimentMetricResult,
    pid: str,
    *,
    summary: ParentComparisonSummary,
) -> Text:
    """Format `+5.01% (3900)` comparing an `expected_value` against direct parent `#pid` or `#0`.

    Positive deltas read green only when the target also clears its strongest parent (otherwise
    lime), drops read rose, and a parent that never measured this metric shows a quiet `—`.
    """
    app = details.app
    anchor_note = ""
    if pid == BASELINE_ID:
        baseline = app.view.effective_baselines.get(comparison_key(expected))
        if baseline is None:
            return Text("—", style="dim", no_wrap=True)
        ref_value = baseline.value
    else:
        anchor = summary.by_direct_parent.get(pid)
        if anchor is None:
            return Text("—", style="dim", no_wrap=True)
        ref_value = anchor.value
        if anchor.is_ancestor_fallback:
            anchor_note = f"#{anchor.resolved_id}"
    gain = relative_improvement_percent(expected, ref_value, allow_reference=True)
    strongest = summary.strongest_parent
    strongest_gain = (
        relative_improvement_percent(expected, strongest.value, allow_reference=True)
        if strongest is not None
        else None
    )
    if gain is not None and gain > 0.05:
        style = (
            f"bold {COLOR_GREEN}" if strongest_gain is None or strongest_gain > 0.05 else COLOR_LIME
        )
    elif gain is not None and gain < -0.05:
        style = COLOR_ROSE
    else:
        style = "dim"
    return format_comparison_cell(gain, style, ref_value, anchor_note=anchor_note)


def order_parent_columns(
    item: ExplorationItem,
    keys: Sequence[ComparisonKey],
    items_by_id: dict[str, ExplorationItem],
) -> tuple[list[str], str | None]:
    """Order non-`#0` direct parents strongest-first across `keys` for comparison table columns.

    Returns `(parent_ids, strongest_id)`, where `strongest_id` names the parent that is strongest
    on every compared metric (so its header can read `vs strongest #ID`), else `None`.
    """
    direct = [pid for pid in dict.fromkeys(item.parent_exploration_ids) if pid != BASELINE_ID]
    if len(direct) <= 1:
        return direct, None
    wins: Counter[str] = Counter()
    for key in keys:
        summary = resolve_parent_metric_anchors(item, key, items_by_id, allow_reference=True)
        if (strongest := summary.strongest_parent) is None:
            continue
        winner = next(
            (
                pid
                for pid in direct
                if (anchor := summary.by_direct_parent.get(pid)) is not None
                and anchor.resolved_id == strongest.resolved_id
            ),
            None,
        )
        if winner is not None:
            wins[winner] += 1
    ordered = sorted(direct, key=lambda pid: -wins[pid])
    consistent = wins[ordered[0]] > 0 and wins[ordered[0]] == sum(wins.values())
    return ordered, ordered[0] if consistent else None


def format_comparison_cell(
    gain: float | None,
    gain_style: str,
    ref_value: float,
    *,
    anchor_note: str = "",
    strongest_mark: bool = False,
    base_style: str = "dim",
) -> Text:
    """Format one right-aligned `+gain% (ref)` comparison cell shared by `Measurements` and targets.

    `anchor_note` (`#13`) prefixes the reference value when it came from a measured ancestor, and
    `strongest_mark` stars the strongest parent when column headers cannot name it.
    """
    ref_text = format_overview_number(ref_value)
    if anchor_note:
        ref_text = f"{anchor_note} {ref_text}"
    if strongest_mark:
        ref_text = f"★{ref_text}"
    if gain is None:
        return Text(f"({ref_text})", style=base_style, no_wrap=True)
    gain_label = format_improvement_percent(gain) if abs(gain) > 0.05 else "0%"
    return Text.assemble((gain_label, gain_style), (f" ({ref_text})", base_style), no_wrap=True)


def render_experiments_view(details: ProgressDetails, item: ExplorationItem) -> RenderableType:
    """Format node banner, calm outcome summary, metric table, and progressive disclosures."""
    app = details.app
    parts: list[RenderableType] = [*render_node_header_block(details, item), Text("")]
    vis = app.view.node_visual(item)
    status = vis.status
    inactive = bool(vis.inactive_label)

    # Section 1: Collapsible normal-weight outcome summary symmetric with `Conclusion`.
    if item.experiment_summary:
        outcome_heading, outcome_expanded = details.collapsible_section_heading(
            app.tr("Outcome"),
            section_key="node:outcome",
        )
        parts.append(outcome_heading)
        if outcome_expanded:
            localized_outcome = localize_system_summary(item.experiment_summary, app.language)
            parts.append(
                DisclosureBody(
                    MaxWidthBlock(
                        details.cached_markdown(localized_outcome),
                        max_width=PROSE_MAX_WIDTH,
                    )
                )
            )
    elif status == "experimenting" and not inactive:
        parts.append(Text(app.tr("Experiment running…"), style=f"bold {COLOR_SKY}"))
    elif status == "queued_for_experiment" and not inactive:
        parts.append(Text(app.tr("Queued for experiment"), style=f"bold {COLOR_AMBER}"))
    elif not item.measurements and not item.experiment_result:
        parts.append(Text(app.tr("No experiment result yet"), style="dim"))

    # Section 2: Condition-grouped measurements constrained to comfortable width.
    if item.measurements:
        parts.append(Text(""))
        parts.extend(render_measurements(details, item))

    # Section 3 & 4: Collapsible experiment notes (expanded by default when short, collapsed when lengthy) + disclosures.
    disclosures: list[list[RenderableType]] = []
    if item.experiment_result:
        collapse_notes = bool(item.measurements) and (
            len(item.experiment_result) > LONG_EXPERIMENT_RESULT_CHARS
            or item.experiment_result.count("\n") >= 10
        )
        if collapse_notes:
            disclosures.append(
                render_collapsible_markdown_section(
                    details,
                    title=app.tr("Experiment details"),
                    section_key="node:result",
                    markdown_text=item.experiment_result,
                )
            )
        else:
            parts.append(Text(""))
            exp_heading, exp_expanded = details.collapsible_section_heading(
                app.tr("Experiment details"),
                section_key="node:exp_details_short",
            )
            parts.append(exp_heading)
            if exp_expanded:
                parts.append(
                    MaxWidthBlock(
                        details.cached_markdown(item.experiment_result),
                        max_width=PROSE_MAX_WIDTH,
                        indent="  ",
                    )
                )

    if item.experiment_commands:
        disclosures.append(render_collapsible_commands(details, item.experiment_commands))
    if item.experiment_spec:
        disclosures.append(
            render_collapsible_markdown_section(
                details,
                title=app.tr("Experiment request"),
                section_key="node:spec",
                markdown_text=item.experiment_spec,
            )
        )
    append_disclosure_groups(parts, disclosures)

    return Group(*parts) if parts else Text(app.tr("No experiment result yet"), style="dim")


def render_node_header_block(
    details: ProgressDetails,
    item: ExplorationItem,
    *,
    show_inline_sessions: bool = True,
) -> list[RenderableType]:
    """Build the node banner plus crisp 2-line attribution/spend and per-phase timing header."""
    app = details.app
    vis = app.view.node_visual(item)
    status = vis.status
    subphase = vis.subphase
    color = vis.color
    glyph = vis.glyph
    status_style = (
        "dim" if status in ("retired", "rejected") else (color if color != "default" else "")
    )

    header = ProseText()
    header.append(f"#{item.exploration_id}", style=f"bold {COLOR_BLUE}")
    if item.name:
        header.append(f"  {item.name}", style="bold")
    header.append(
        f"   {glyph} {vis.label}",
        style=status_style,
    )

    # Status Line 1: Attribution, lineage, token/USD spend, and workspace path (zero parenthesis walls).
    attribution_segments: list[str] = []
    if item.parent_exploration_ids:
        parent_ids = ", ".join("#" + parent_id for parent_id in item.parent_exploration_ids)
        if item.provisioned_from_parent_id and (
            item.provisioned_from_parent_id != item.parent_exploration_ids[0]
            or len(item.parent_exploration_ids) > 1
        ):
            if item.provisioned_from_parent_id != item.parent_exploration_ids[0]:
                base_label = app.tr("fallback base #{parent_id}").format(
                    parent_id=item.provisioned_from_parent_id
                )
            else:
                base_label = app.tr("base #{parent_id}").format(
                    parent_id=item.provisioned_from_parent_id
                )
            parent_ids = f"{parent_ids}  {base_label}"
        attribution_segments.append(f"{app.tr('Parents')}\u00a0{parent_ids}")

    explorer_model = resolve_node_role_model(app, item, "explorer")
    checker_model = resolve_node_role_model(app, item, "checker")
    experimenter_model = resolve_node_role_model(app, item, "experimenter")
    multi_account = is_multi_account_session(app)
    peer_labels = collect_session_account_peer_labels(app) if multi_account else ()
    explorer_acct = (
        format_compact_account_handle(
            resolve_node_role_account(app, item, "explorer"),
            max_cells=18,
            peer_labels=peer_labels,
        )
        if multi_account
        else ""
    )
    experimenter_acct = (
        format_compact_account_handle(
            resolve_node_role_account(app, item, "experimenter"),
            max_cells=18,
            peer_labels=peer_labels,
        )
        if multi_account
        else ""
    )
    checker_acct = (
        format_compact_account_handle(
            resolve_node_role_account(app, item, "checker"),
            max_cells=18,
            peer_labels=peer_labels,
        )
        if multi_account
        else ""
    )
    seen_participants: set[tuple[str, str]] = set()
    if item.reused_from:
        reused_text = app.tr("Reused {source}").format(source=item.reused_from)
        if explorer_model:
            reused_text = f"{reused_text}  {format_model_effort_badge(explorer_model)}"
        attribution_segments.append(reused_text)
    else:
        if item.explorer_name or explorer_model:
            exp_wg_hint, bare_explorer = split_member_reference(item.explorer_name)
            owner_role = resolve_node_agent_role(
                app,
                item.explorer_name,
                item.workgroup_name or exp_wg_hint or None,
                "Explorer",
            )
            attribution_segments.append(
                format_role_owner(
                    app.tr(owner_role),
                    bare_explorer or None,
                    explorer_model,
                    account_badge=explorer_acct,
                )
            )
            if bare_explorer:
                seen_participants.add((bare_explorer, owner_role))
        elif item.workgroup_name:
            attribution_segments.append(
                f"{app.tr('Team')} {localize_workgroup_name(item.workgroup_name, app.language)}"
            )
    if item.experimenter_name or experimenter_model:
        eval_wg_hint, bare_experimenter = split_member_reference(item.experimenter_name)
        if bare_experimenter == AUTO_EVAL_AGENT_NAME:
            attribution_segments.append(app.tr("0-token eval"))
        else:
            eval_role = resolve_node_agent_role(
                app, item.experimenter_name, eval_wg_hint or None, "Experimenter"
            )
            key = (bare_experimenter, eval_role)
            if not bare_experimenter or key not in seen_participants:
                attribution_segments.append(
                    format_role_owner(
                        app.tr(eval_role),
                        bare_experimenter or None,
                        experimenter_model,
                        account_badge=experimenter_acct,
                    )
                )
                if bare_experimenter:
                    seen_participants.add(key)
    if not item.reused_from and (item.checker_name or checker_model):
        chk_wg_hint, bare_checker = split_member_reference(item.checker_name)
        reviewer_role = resolve_node_agent_role(
            app, item.checker_name, chk_wg_hint or None, "Checker"
        )
        key = (bare_checker, reviewer_role)
        if not bare_checker or key not in seen_participants:
            attribution_segments.append(
                format_role_owner(
                    app.tr(reviewer_role),
                    bare_checker or None,
                    checker_model,
                    account_badge=checker_acct,
                )
            )
            if bare_checker:
                seen_participants.add(key)

    if (
        item.exploration_id is not None
        and (node_usage := app.view.snapshot.usage_summary.by_node.get(item.exploration_id))
        is not None
        and (node_usage.total_tokens > 0 or node_usage.cost_usd > 0.0)
    ):
        spend_bits: list[str] = []
        if node_usage.has_cost:
            spend_bits.append(
                format_usd(node_usage.cost_usd, partial=node_usage.unpriced_tokens > 0)
            )
        spend_bits.append(app.tr("{turns} calls").format(turns=f"{node_usage.turns:,}"))
        spend_bits.append(
            app.tr("{tokens} tok").format(tokens=format_token_count(node_usage.total_tokens))
        )
        attribution_segments.append(f"{app.tr('Cost')}\u00a0{'  '.join(spend_bits)}")
    if item.code_workspace_path:
        attribution_segments.append(compact_workspace_path(details, item.code_workspace_path))

    # Status Line 2: Full lifecycle phase timings (`Explore`, `Queue`, `Experiment`, `Review`, `Total`).
    timings = app.view.resolve_item_phase_timings(item, status=status, subphase=subphase)
    timing_line = format_node_phase_timing_line(details, item, status=status, timings=timings)

    out: list[RenderableType] = [MaxWidthBlock(header, max_width=TABLE_MAX_WIDTH)]
    if attribution_segments:
        out.append(
            MaxWidthBlock(
                ProseText("   ".join(attribution_segments), style="dim"),
                max_width=TABLE_MAX_WIDTH,
            )
        )
    if timing_line.plain:
        out.append(MaxWidthBlock(timing_line, max_width=TABLE_MAX_WIDTH))
    if (
        show_inline_sessions
        and item.exploration_id
        and (node_sessions := app.view.snapshot.node_inner_sessions.get(item.exploration_id))
    ):
        sessions_line = Text()
        sessions_line.append(f"{app.tr('Subworkflows')}  ", style="dim")
        for idx, sess in enumerate(node_sessions):
            if idx > 0:
                sessions_line.append("   ", style="dim")
            click_meta = {
                "@click": f"app.open_inner_session({sess.name!r}, {item.exploration_id!r})"
            }
            if sess.live:
                sessions_line.append(
                    f"● {sess.name} {app.tr('running')}",
                    style=Style(color=COLOR_SKY, bold=True, meta=click_meta),
                )
            else:
                sessions_line.append(
                    f"○ {sess.name}",
                    style=Style(color=COLOR_BLUE, meta=click_meta),
                )
        out.append(MaxWidthBlock(sessions_line, max_width=TABLE_MAX_WIDTH))
    return out


def render_node_subworkflows_section(
    details: ProgressDetails,
    exploration_id: str,
    node_sessions: Sequence[object],
) -> list[RenderableType]:
    """Render the collapsible `Subworkflows` table on a node's `Proposal` page with 1-click drill-down."""
    app = details.app
    typed_sessions = [s for s in node_sessions if isinstance(s, NodeInnerSession)]
    if not typed_sessions:
        return []
    heading, expanded = details.collapsible_section_heading(
        app.tr("Subworkflows"),
        section_key=f"node:subworkflows:{exploration_id}",
        subtitle=app.tr("{count} runs").format(count=len(typed_sessions)),
    )
    blocks: list[RenderableType] = [heading]
    if not expanded:
        return blocks

    grid = Table(
        box=None,
        pad_edge=False,
        show_header=False,
        padding=(0, 2),
        expand=False,
    )
    for _ in range(4):
        grid.add_column(no_wrap=True)
    for sess in typed_sessions:
        click_meta = {"@click": f"app.open_inner_session({sess.name!r}, {exploration_id!r})"}
        name_cell = Text("  ")
        dot = "● " if sess.live else "○ "
        name_cell.append(
            f"{dot}{sess.name}",
            style=Style(
                color=COLOR_SKY if sess.live else COLOR_BLUE,
                bold=True,
                meta=click_meta,
            ),
        )
        wf_label = (
            sess.workflow_name if sess.workflow_name and sess.workflow_name != sess.name else "—"
        )
        wf_cell = Text(wf_label, style="dim")

        raw_st = "running" if sess.live else (sess.state or "completed")
        prog_cell = Text(
            format_subworkflow_progress_text(
                app.tr,
                state=raw_st,
                node_count=sess.node_count,
                mature_count=sess.mature_count,
                knowledge_count=sess.knowledge_count,
            ),
            style=COLOR_SKY if sess.live else "dim",
        )
        open_cell = format_action_button(
            app.tr("Open →"),
            action=f"app.open_inner_session({sess.name!r}, {exploration_id!r})",
        )
        grid.add_row(name_cell, wf_cell, prog_cell, open_cell)
    blocks.append(MaxWidthBlock(grid, max_width=TABLE_MAX_WIDTH))

    if len(typed_sessions) <= 6:
        for sess in typed_sessions:
            if sess.summary:
                clean_sum = " ".join(sess.summary.split())
                if len(clean_sum) > 120:
                    clean_sum = clean_sum[:119] + "…"
                note = ProseText("    ")
                if len(typed_sessions) > 1:
                    note.append(f"{sess.name}: ", style="bold dim")
                note.append(clean_sum, style="dim")
                blocks.append(MaxWidthBlock(note, max_width=PROSE_MAX_WIDTH))
    return blocks


def render_measurements(details: ProgressDetails, item: ExplorationItem) -> list[RenderableType]:
    """Build condition-grouped `Measurements` tables comparing against `#0` and direct parents."""
    app = details.app
    items_by_id = app.view.effective_items_by_id or {
        it.exploration_id: it for it in app.view.snapshot.items if it.exploration_id is not None
    }
    baselines = app.view.effective_baselines
    strongest_id: str | None = None

    if item.exploration_id == BASELINE_ID:
        has_external_control = any(
            (base := baselines.get(comparison_key(r))) is not None
            and base.source.exploration_id != BASELINE_ID
            for r in item.measurements
        )
        reference_targets: list[str] = [BASELINE_ID] if has_external_control else []
    else:
        parent_ids, strongest_id = order_parent_columns(
            item, [comparison_key(r) for r in item.measurements], items_by_id
        )
        reference_targets = [*parent_ids, BASELINE_ID]

    by_condition: dict[str, list[ExperimentMetricResult]] = defaultdict(list)
    control_entries: list[tuple[str, str, list]] = []
    for result in item.measurements:
        by_condition[result.condition].append(result)
        if result.parents:
            short_unit = compact_metric_unit(result.unit)
            control_entries.append(
                (
                    result.condition,
                    f"{result.metric} ({short_unit or result.unit})",
                    result.parents,
                )
            )

    avail_width = details.available_content_width()
    multi_condition = len(by_condition) > 1
    is_zh = app.language == "zh"

    meas_heading, meas_expanded = details.collapsible_section_heading(
        app.tr("Measurements"),
        section_key="node:measurements",
        subtitle=str(len(item.measurements)),
    )
    if not meas_expanded:
        return [meas_heading]

    meas_bar = Table.grid(expand=True)
    meas_bar.add_column(no_wrap=True)
    meas_bar.add_column(justify="right", no_wrap=True)
    meas_bar.add_row(
        meas_heading,
        build_measurement_color_legend(
            app.tr,
            max_width=max(16, avail_width - display_cell_len(meas_heading.plain) - 2),
        ),
    )
    val_header = app.tr("Value" if avail_width < 56 else "Measured value")
    headers = [
        Text(app.tr("Metric"), style="bold dim", no_wrap=True),
        Text(val_header, style="bold dim", no_wrap=True),
        *(
            format_reference_column_header(
                details, item, pid, items_by_id=items_by_id, strongest=pid == strongest_id
            )
            for pid in reference_targets
        ),
    ]
    groups: list[tuple[RenderableType | None, list[list[Text]]]] = []
    for condition, group_results in by_condition.items():
        if multi_condition:
            cond_header, cond_expanded = details.collapsible_section_heading(
                f"◆\u00a0{condition}",
                section_key=f"node:meas_cond:{condition}",
                subtitle=str(len(group_results)),
                indent="  ",
            )
            heading: RenderableType | None = MaxWidthBlock(cond_header, max_width=avail_width)
        else:
            cond_expanded = True
            heading = (
                MaxWidthBlock(
                    ProseText(f"◆\u00a0{condition}", style=f"bold {COLOR_BLUE}"),
                    max_width=avail_width,
                    indent="  ",
                )
                if condition.strip()
                else None
            )
        rows: list[list[Text]] = []
        if cond_expanded:
            for result in group_results:
                rows.append(
                    [
                        format_measurement_metric_cell(
                            condition, result, multi_condition=multi_condition, is_zh=is_zh
                        ),
                        format_measured_value_cell(details, result),
                        *(
                            format_reference_comparison_cell(
                                details,
                                item,
                                result,
                                pid,
                                items_by_id=items_by_id,
                                star_strongest=strongest_id is None,
                            )
                            for pid in reference_targets
                        ),
                    ]
                )
        groups.append((heading, rows))
    blocks: list[RenderableType] = [
        MaxWidthBlock(meas_bar, max_width=avail_width),
        *render_aligned_comparison_tables(headers, groups, available_width=avail_width),
    ]
    if control_entries:
        blocks.append(Text(""))
        blocks.extend(render_collapsible_controls(details, control_entries))
    return blocks


def format_reference_column_header(
    details: ProgressDetails,
    item: ExplorationItem,
    pid: str,
    *,
    items_by_id: dict[str, ExplorationItem],
    strongest: bool = False,
) -> Text:
    """Format a clickable column header (`vs #0`, `vs strongest #29`) jumping to `#pid`."""
    app = details.app
    if item.exploration_id == BASELINE_ID:
        return Text(app.tr("Control baseline"), style="bold dim", no_wrap=True)
    label = app.tr("vs strongest #{id}" if strongest else "vs #{id}").format(id=pid)
    if pid in items_by_id:
        return Text(
            label,
            style=Style(
                color=COLOR_BLUE,
                bold=True,
                meta={"@click": f"app.jump_to_node({pid!r}, 'experiment')"},
            ),
            no_wrap=True,
        )
    return Text(label, style="bold dim", no_wrap=True)


def format_measurement_metric_cell(
    condition: str,
    result: ExperimentMetricResult,
    *,
    multi_condition: bool,
    is_zh: bool = False,
) -> Text:
    """Format clickable `<metric> (<short_unit>) ↑/↓` for one row of the `Measurements` table."""
    arrow = "↑" if result.direction == "higher" else "↓"
    short_unit = compact_metric_unit(result.unit)
    disp_metric = localize_metric_identifier(result.metric, is_zh=is_zh)
    click_action = f"app.open_metric_chart_png({condition!r}, {result.metric!r}, {result.unit!r}, {result.direction!r})"
    metric_cell = Text()
    if multi_condition:
        metric_cell.append("  ")
    metric_cell.append(
        disp_metric,
        style=Style(meta={"@click": click_action}),
    )
    if short_unit:
        metric_cell.append(f" ({short_unit}) ", style="dim")
    else:
        metric_cell.append(" ")
    metric_cell.append(arrow, style=COLOR_SKY)
    return metric_cell


def format_measured_value_cell(details: ProgressDetails, result: ExperimentMetricResult) -> Text:
    """Format the current node's own measured value with semantic status styling."""
    app = details.app
    if result.status == "failed":
        status_label = app.tr("Failed")
        val_str = (
            status_label
            if result.value is None
            else f"{format_overview_number(result.value)} ({status_label})"
        )
        return Text(val_str, style=COLOR_ROSE, no_wrap=True)
    if result.status == "reference":
        val_str = "—" if result.value is None else format_overview_number(result.value)
        return Text(val_str, style=COLOR_AMBER, no_wrap=True)
    return Text(
        "—" if result.value is None else format_overview_number(result.value),
        style="bold",
        no_wrap=True,
    )


def format_reference_comparison_cell(
    details: ProgressDetails,
    item: ExplorationItem,
    result: ExperimentMetricResult,
    pid: str,
    *,
    items_by_id: dict[str, ExplorationItem],
    star_strongest: bool = True,
) -> Text:
    """Format `+gain% (ref_val)` comparing `result` against `#0` or direct parent `#pid`.

    Screen-reference pairs keep amber values with an amber rise or rose drop, matching card rows.
    """
    app = details.app
    baselines = app.view.effective_baselines
    key = comparison_key(result)
    if item.exploration_id == BASELINE_ID:
        baseline = baselines.get(key)
        if baseline is not None and baseline.source.exploration_id != BASELINE_ID:
            tag = app.tr("control #{source}").format(source=baseline.source.exploration_id)
            return Text(
                f"{format_overview_number(baseline.value)} ({tag})",
                style="dim",
                no_wrap=True,
            )
        return Text("—", style="dim", no_wrap=True)

    ref_value: float | None = None
    ref_status = "missing"
    ref_note = ""
    is_strongest_multi_parent = False
    p_summary = (
        resolve_parent_metric_anchors(
            item,
            key,
            items_by_id,
            same_run_controls=result.parents,
            allow_reference=True,
            candidate_is_reference=(result.status == "reference"),
        )
        if pid != BASELINE_ID
        else None
    )

    # Priority 1: Explicit same-run control recorded on `result.parents` for `#pid`.
    control = next((c for c in result.parents if c.exploration_id == pid), None)
    if control is not None:
        ref_value = control.value
        ref_status = "reference" if result.status == "reference" else "valid"
    elif pid == BASELINE_ID:
        baseline = baselines.get(key)
        if baseline is not None:
            ref_value = baseline.value
            ref_status = (
                "reference" if baseline.source.measurement.status == "reference" else "valid"
            )
            if baseline.source.exploration_id != BASELINE_ID:
                ref_note = f"#{baseline.source.exploration_id}"
        elif (base_item := items_by_id.get(BASELINE_ID)) is not None and any(
            comparison_key(m) == key and m.status == "failed" for m in base_item.measurements
        ):
            ref_status = "failed"
    elif p_summary is not None and (anchor := p_summary.by_direct_parent.get(pid)) is not None:
        ref_value = anchor.value
        ref_status = anchor.status
        if anchor.is_ancestor_fallback:
            ref_note = f"#{anchor.resolved_id}"
    elif (parent_item := items_by_id.get(pid)) is not None and any(
        comparison_key(m) == key and m.status == "failed" for m in parent_item.measurements
    ):
        ref_status = "failed"

    if (
        p_summary is not None
        and len(p_summary.anchors) > 1
        and p_summary.strongest_parent is not None
        and (resolved_anchor := p_summary.by_direct_parent.get(pid)) is not None
        and resolved_anchor.resolved_id == p_summary.strongest_parent.resolved_id
    ):
        is_strongest_multi_parent = True

    if ref_status == "missing" or (ref_status != "failed" and ref_value is None):
        return Text("—", style="dim", no_wrap=True)
    if ref_status == "failed":
        return Text(app.tr("Failed"), style=f"dim {COLOR_ROSE}", no_wrap=True)
    assert ref_value is not None

    is_reference_pair = result.status == "reference" or ref_status == "reference"
    gain = relative_improvement_percent(
        result,
        ref_value,
        allow_reference=is_reference_pair,
    )
    star = is_strongest_multi_parent and star_strongest
    if is_reference_pair:
        _, ref_delta_style = gain_tier_styles(gain_tier(gain, gain), is_reference=True)
        return format_comparison_cell(
            gain,
            ref_delta_style,
            ref_value,
            anchor_note=ref_note,
            strongest_mark=star,
            base_style=f"dim {COLOR_AMBER}",
        )
    if gain is not None and gain > 0.05:
        has_non_base_parent = any(p != BASELINE_ID for p in item.parent_exploration_ids)
        if pid == BASELINE_ID and has_non_base_parent:
            tier = classify_measurement_gain(
                item, result, baselines=baselines, items_by_id=items_by_id
            )
            gain_style = f"bold {COLOR_GREEN}" if tier == "parent" else COLOR_LIME
        else:
            gain_style = f"bold {COLOR_GREEN}"
    elif gain is not None and gain < -0.05:
        gain_style = COLOR_ROSE
    else:
        gain_style = "dim"
    return format_comparison_cell(
        gain, gain_style, ref_value, anchor_note=ref_note, strongest_mark=star
    )


def render_collapsible_markdown_section(
    details: ProgressDetails,
    *,
    title: str,
    section_key: str,
    markdown_text: str,
) -> list[RenderableType]:
    """Render a clickable major-section toggle and guide-railed Markdown disclosure body."""
    header, expanded = details.collapsible_section_heading(
        title,
        section_key=section_key,
        default_expanded=False,
    )
    if not expanded:
        return [header]
    return [
        header,
        DisclosureBody(
            MaxWidthBlock(details.cached_markdown(markdown_text), max_width=PROSE_MAX_WIDTH)
        ),
    ]


def render_collapsible_commands(
    details: ProgressDetails,
    commands: list[str],
) -> list[RenderableType]:
    """Render a clickable major-section toggle and optional guide-railed shell command list."""
    header, expanded = details.collapsible_section_heading(
        details.app.tr("Commands"),
        section_key="node:commands",
        subtitle=str(len(commands)),
        default_expanded=False,
    )
    if not expanded:
        return [header]

    cmd_text = Text()
    for idx, command in enumerate(commands):
        if idx:
            cmd_text.append("\n\n")
        lines = command.strip().splitlines()
        for line_idx, line in enumerate(lines):
            if line_idx == 0:
                cmd_text.append("$ ", style=f"bold {COLOR_BLUE}")
            else:
                cmd_text.append("  ")
            cmd_text.append(line)
            if line_idx + 1 < len(lines):
                cmd_text.append("\n")
    return [header, DisclosureBody(MaxWidthBlock(cmd_text, max_width=TABLE_MAX_WIDTH))]


def render_collapsible_controls(
    details: ProgressDetails,
    control_entries: list[tuple[str, str, list]],
) -> list[RenderableType]:
    """Render a clickable major-section toggle for measured parent control baselines."""
    total = sum(len(parents) for _, _, parents in control_entries)
    header, expanded = details.collapsible_section_heading(
        details.app.tr("Parent controls"),
        section_key="node:controls",
        subtitle=str(total),
        default_expanded=False,
    )
    if not expanded:
        return [header]

    body = Text()
    for idx, (condition, metric_label, parents) in enumerate(control_entries):
        if idx:
            body.append("\n")
        body.append(f"{condition}  {metric_label}\n", style="bold")
        for parent in parents:
            body.append(f"  #{parent.exploration_id}  ", style=f"bold {COLOR_BLUE}")
            body.append(f"{parent.value}")
            body.append(f"  {parent.evidence}\n", style="dim")
    return [header, DisclosureBody(MaxWidthBlock(body, max_width=PROSE_MAX_WIDTH))]


def format_role_owner(
    role_label: str,
    agent_name: str | None,
    model_name: str,
    *,
    account_badge: str = "",
) -> str:
    """Format `<Role> <agent> [@account]/<short_model>` keeping `<Role>\u00a0<agent>` atomic on narrow wraps."""
    _, bare_agent = split_member_reference(agent_name)
    cleaned_model = clean_model_label(model_name)
    if "/" in cleaned_model:
        prefix, _, tail = cleaned_model.partition("/")
        if (
            prefix.lower() in ("antigravity", "agy", "codex", "claude", "claude_code", "pi")
            and tail
        ):
            cleaned_model = tail
    short_model = format_model_effort_badge(cleaned_model) if cleaned_model else ""
    lead_unit = f"{role_label}\u00a0{bare_agent}" if bare_agent else role_label
    if bare_agent and account_badge:
        actor_clause = f"{lead_unit} {account_badge}"
    elif account_badge:
        actor_clause = f"{role_label}\u00a0{account_badge}"
    else:
        actor_clause = lead_unit
    if (bare_agent or account_badge) and short_model:
        return f"{actor_clause}/{short_model}"
    if short_model:
        return f"{role_label}\u00a0{short_model}"
    return actor_clause


def format_node_phase_timing_line(
    details: ProgressDetails,
    item: ExplorationItem,
    *,
    status: str | None,
    timings: NodePhaseTimings,
) -> Text:
    """Format `Explore / Queue / Experiment / Review / Total` with single-focus active highlighting."""
    app = details.app
    has_any = (
        timings.active_phase is not None
        or timings.total_seconds > 0
        or timings.has_exploring_history
        or timings.has_queued_history
        or timings.has_experiment_history
        or timings.has_review_history
    )
    if not has_any:
        return Text()

    active_colors: dict[ActiveNodePhase, str] = {
        "exploring": f"bold {COLOR_BLUE}",
        "queued": f"bold {COLOR_AMBER}",
        "experimenting": f"bold {COLOR_SKY}",
        "reviewing": f"bold {COLOR_SKY}",
    }
    phase_entries: tuple[tuple[ActiveNodePhase, str, int, bool], ...] = (
        ("exploring", app.tr("Explore"), timings.exploring_seconds, timings.has_exploring_history),
        ("queued", app.tr("Queue"), timings.queued_seconds, timings.has_queued_history),
        (
            "experimenting",
            app.tr("Experiment"),
            timings.experiment_seconds,
            timings.has_experiment_history,
        ),
        ("reviewing", app.tr("Review"), timings.review_seconds, timings.has_review_history),
    )

    is_zh = app.language == "zh"
    line = Text()
    for idx, (phase_key, label, secs, has_history) in enumerate(phase_entries):
        if idx > 0:
            line.append("   ")
        is_active = timings.active_phase == phase_key
        est_clause = ""
        if (
            phase_key == "experimenting"
            and timings.estimated_experiment_seconds
            and (is_active or (status == "experimenting" and not timings.co_lease_standby))
        ):
            est_txt = format_minute_duration(timings.estimated_experiment_seconds)
            est_clause = f" (预计 {est_txt})" if is_zh else f" (est. {est_txt})"
        if is_active:
            p_style = active_colors[phase_key]
            val = format_minute_duration(secs)
            line.append(f"{label} {val}", style=p_style)
            if est_clause:
                line.append(est_clause, style=COLOR_SKY)
        elif has_history:
            val = format_minute_duration(secs)
            line.append(f"{label} ", style="dim")
            line.append(val, style="")
            if est_clause:
                line.append(est_clause, style="dim")
        else:
            line.append(f"{label} —", style="dim")

    line.append("   ")
    total_val = format_minute_duration(timings.total_seconds)
    if timings.active_phase is not None:
        line.append(f"{app.tr('Total')} ", style="bold")
        line.append(total_val, style="bold")
    else:
        line.append(f"{app.tr('Total')} ", style="dim")
        line.append(total_val, style="bold" if status == "mature" else "")
    return line


def _format_fast_probe_markdown(item: ExplorationItem) -> str:
    """Format `item.probe_command` and `item.probe_summary` into a concise Markdown disclosure body."""
    parts: list[str] = []
    if item.probe_command:
        if "\n" in item.probe_command:
            parts.append(f"```sh\n{item.probe_command}\n```")
        else:
            parts.append(f"`{item.probe_command}`")
    if item.probe_summary:
        parts.append(item.probe_summary)
    return "\n\n".join(parts)


def clean_inline_record_markdown(
    raw_text: str,
    *,
    exploration_id: str | None = None,
    name: str | None = None,
    description: str = "",
    item: ExplorationItem | None = None,
) -> str:
    """Extract incremental `---` notes from structured `record.md` or clean legacy prose records.

    Delegates structured-head detection and `---` supplement splitting to `exploration_pool`'s
    authoritative `parse_exploration_record` when `item` is provided so `Proposal` never repeats
    structured metadata, targets, commands, or measurements already rendered natively, while
    pre-structured legacy hand-written `record.md` essays continue to render in full.
    """
    if item is not None:
        parsed = parse_exploration_record(raw_text, item)
        if parsed.is_structured:
            return parsed.supplement
        exploration_id = item.exploration_id
        name = item.name
        description = item.description

    cleaned = raw_text.lstrip("\ufeff").strip()
    if not cleaned:
        return ""

    # When a historical session prepended a batch adoption preamble above `---`, surface the
    # node's own technical design body first and keep a single quiet provenance note below.
    if match := INLINE_ADOPTION_HEADER_RE.match(cleaned):
        preamble_first_line = cleaned[: match.end()].splitlines()[0].strip()
        remainder = cleaned[match.end() :].strip()
        if remainder:
            cleaned = f"{remainder}\n\n---\n\n{preamble_first_line}"

    first_line, _, rest = cleaned.partition("\n")
    if heading_match := re.match(r"^#{1,3}[ \t]+(.+)$", first_line.strip()):
        heading_title = heading_match.group(1).strip()
        item_title = (name or "").strip()
        clean_item_title = item_title.replace("**", "").strip()
        if item_title and (
            heading_title in (item_title, clean_item_title)
            or heading_title.startswith((f"{item_title}（", f"{item_title} ("))
            or (
                bool(exploration_id)
                and f"#{exploration_id}" in heading_title
                and (item_title in heading_title or clean_item_title in heading_title)
            )
        ):
            cleaned = rest.strip()

    norm_desc = " ".join(description.replace("**", "").split())
    if cleaned and norm_desc:
        lead_para, sep, trailing = cleaned.partition("\n\n")
        if " ".join(lead_para.replace("**", "").split()) == norm_desc:
            cleaned = trailing.strip() if sep else ""

    if not cleaned or " ".join(cleaned.split()) == norm_desc:
        return ""
    return cleaned


def extract_inline_record_markdown(details: ProgressDetails, item: ExplorationItem) -> str:
    """Return incremental `record.md` supplement notes (or legacy design prose) for inline display."""
    record_path = details.item_record_path(item)
    if record_path is None:
        return ""
    cached = details.file_cache.get(record_path)
    if cached is None:
        return ""
    return clean_inline_record_markdown(
        cached[2],
        item=item,
    )


def compact_workspace_path(details: ProgressDetails, raw_path: str) -> str:
    """Shorten `raw_path` relative to `session_directory`, sibling session, or `~` for metadata display."""
    try:
        resolved = Path(raw_path).resolve()
    except OSError:
        return raw_path
    session_dir = details.app.view.session_directory
    if resolved.is_relative_to(session_dir):
        return resolved.relative_to(session_dir).as_posix()
    if resolved.parent.name == "workspaces" and resolved.parent.parent != resolved.parent:
        return f"{resolved.parent.parent.name}/workspaces/{resolved.name}"
    home = Path.home().resolve()
    if resolved.is_relative_to(home):
        return f"~/{resolved.relative_to(home).as_posix()}"
    return raw_path


def format_branch_stop_reason(item: ExplorationItem) -> str:
    """Format `item.branch_stop_reason` concisely without repeating `item.analysis_summary`."""
    raw = " ".join((item.branch_stop_reason or "").split())
    if not raw:
        return ""
    summary = " ".join((item.analysis_summary or "").split())
    if summary and raw == summary:
        return ""
    if summary and raw.endswith(summary):
        trimmed = raw[: -len(summary)].rstrip(" :—–-")
        return trimmed
    return raw


def append_meta_line(
    target: Text,
    label: str,
    value: str,
    *,
    label_style: str,
    value_style: str,
) -> None:
    """Append one aligned `label  value` metadata line onto `target`."""
    if target:
        target.append("\n")
    target.append(f"{label}  ", style=label_style)
    target.append(value, style=value_style)


def append_disclosure_groups(
    parts: list[RenderableType],
    groups: list[list[RenderableType]],
) -> None:
    """Append collapsible groups compactly, adding spacing only around expanded bodies."""
    non_empty = [group for group in groups if group]
    if not non_empty:
        return
    if parts:
        parts.append(Text(""))
    for idx, group in enumerate(non_empty):
        parts.extend(group)
        if len(group) > 1 and idx + 1 < len(non_empty):
            parts.append(Text(""))
