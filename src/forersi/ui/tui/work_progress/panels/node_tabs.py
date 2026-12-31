# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Selected exploration node `Proposal` and `Experiments` tab renderers unified on `panels/tables.py`."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Group, RenderableType
from rich.style import Style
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
from forersi.ui.tui.work_progress.graphs.dag_layout import ProvisionalNode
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
    format_action_button,
    format_overview_number,
    split_balanced_chunks,
)
from forersi.ui.tui.work_progress.panels.overview_tab import (
    build_measurement_color_legend,
    format_subworkflow_progress_text,
)
from forersi.ui.tui.work_progress.panels.tables import (
    ColumnSpec,
    render_aligned_row,
    render_aligned_table,
    render_header_bar,
)
from forersi.ui.tui.work_progress.session.node_timing import ActiveNodePhase, NodePhaseTimings
from forersi.ui.tui.work_progress.session.subworkflows import NodeInnerSession
from forersi.ui.tui.work_progress.session.team_snapshot import resolve_provisional_visual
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

_LONG_RESULT_CHARS = 480
_ADOPT_HDR_RE = re.compile(
    r"^\*\*Adopted from reference session `[^`]+`[^\n]*\n(?:.*?\n)?---\s*\n+", flags=re.DOTALL
)
_HOME_PATH = Path.home()


def _t(text: str, style: str | Style = "") -> Text:
    return Text(text, style=style, no_wrap=True)


def _append_meta(
    target: Text, label: str, value: str, lstyle: str = "dim", vstyle: str = ""
) -> None:
    if target:
        target.append("\n")
    target.append(f"{label}  ", style=lstyle)
    target.append(value, style=vstyle)


def _append_disclosures(parts: list[RenderableType], groups: list[list[RenderableType]]) -> None:
    non_empty = [g for g in groups if g]
    if not non_empty:
        return
    if parts:
        parts.append(Text(""))
    for i, g in enumerate(non_empty):
        parts.extend(g)
        if len(g) > 1 and i + 1 < len(non_empty):
            parts.append(Text(""))


def _md_disclosure(details: ProgressDetails, title: str, key: str, md: str) -> list[RenderableType]:
    hd, exp = details.collapsible_section_heading(title, section_key=key, default_expanded=False)
    return (
        [hd, DisclosureBody(MaxWidthBlock(details.cached_markdown(md), max_width=PROSE_MAX_WIDTH))]
        if exp
        else [hd]
    )


def render_proposal_view(details: ProgressDetails, item: ExplorationItem) -> RenderableType:
    """Format node banner, subworkflows, conclusion/blockers, proposal, targets, and disclosures."""
    app, tr = details.app, details.app.tr
    parts: list[RenderableType] = [
        *_node_header_block(details, item, show_inline_sessions=False),
        Text(""),
    ]
    if item.exploration_id and (ns := app.node_inner_sessions.get(item.exploration_id)):
        parts.extend(_node_subworkflows_section(details, item.exploration_id, ns))
        parts.append(Text(""))

    mc = ProseText()
    if item.reusable_contributions:
        _append_meta(mc, tr("Reusable contributions"), "; ".join(item.reusable_contributions))
    if item.branch_stop_reason and (cs := _branch_stop_reason(item)):
        _append_meta(mc, tr("Branch stop reason"), clean_inline_latex(cs), f"bold {COLOR_AMBER}")
    if blk := app.node_visual(item).blocker:
        _append_meta(
            mc, tr("Blocked"), clean_inline_latex(blk), f"bold {COLOR_LAVENDER}", COLOR_LAVENDER
        )

    author_notes: list[RenderableType] = []
    if item.analysis_summary:
        author_notes.append(
            details.cached_markdown(localize_system_summary(item.analysis_summary, app.language))
        )
    norm_c = " ".join(item.causal_notes.split())
    if norm_c and norm_c not in (
        " ".join((item.analysis_summary or "").split()),
        " ".join((item.branch_stop_reason or "").split()),
    ):
        author_notes.append(details.cached_markdown(item.causal_notes))

    checker_text = (item.checker_conclusion or "").strip()
    if checker_text:
        rh, re_open = details.collapsible_section_heading(
            tr("Review conclusion"), section_key="node:checker_conclusion"
        )
        parts.append(rh)
        if re_open:
            review_blocks: list[RenderableType] = [
                details.cached_markdown(localize_system_summary(checker_text, app.language))
            ]
            if mc:
                review_blocks.append(mc)
            parts.append(
                DisclosureBody(MaxWidthBlock(Group(*review_blocks), max_width=PROSE_MAX_WIDTH))
            )
        parts.append(Text(""))
    else:
        callouts = [*author_notes, *([mc] if mc else [])]
        if callouts:
            ch, ce = details.collapsible_section_heading(
                tr("Conclusion"), section_key="node:conclusion"
            )
            parts.append(ch)
            if ce:
                parts.append(
                    DisclosureBody(MaxWidthBlock(Group(*callouts), max_width=PROSE_MAX_WIDTH))
                )
            parts.append(Text(""))

    dh, de = details.collapsible_section_heading(
        tr("Proposal summary"), section_key="node:proposal_summary"
    )
    parts.append(dh)
    if de:
        parts.append(
            MaxWidthBlock(
                details.cached_markdown(item.description), max_width=PROSE_MAX_WIDTH, indent="  "
            )
        )
        pm = ProseText()
        if item.mechanism_family:
            _append_meta(pm, tr("Mechanism family"), item.mechanism_family, "dim", COLOR_BLUE)
        if item.external_refs:
            rp = ", ".join(item.external_refs[:6]) + (
                f" (+{len(item.external_refs) - 6})" if len(item.external_refs) > 6 else ""
            )
            _append_meta(pm, tr("External references"), rp)
        if kb_refs := resolve_item_knowledge_refs(item):
            kp = ", ".join(format_knowledge_ref_label(p, d, code=False) for p, d in kb_refs[:6]) + (
                f" (+{len(kb_refs) - 6})" if len(kb_refs) > 6 else ""
            )
            _append_meta(pm, tr("Knowledge references"), kp)
        if pm:
            parts.append(MaxWidthBlock(pm, max_width=PROSE_MAX_WIDTH, indent="  "))
        parts.extend(_proposal_expected_targets(details, item))

    if (ws_prog := details.cached_workspace_progress(item)) is not None:
        parts.append(Text(""))
        wh, we = details.collapsible_section_heading(
            tr("Live workspace progress"), section_key="node:live_workspace"
        )
        parts.append(wh)
        if we:
            wp = ProseText()
            if ws_prog.tracked_files == 0 and ws_prog.untracked_files == 0:
                wp.append(tr("No workspace file edits yet"), style="dim")
            else:
                summary_bits: list[str] = []
                if ws_prog.tracked_files > 0:
                    summary_bits.append(
                        tr("{count} modified (+{ins} / -{dels})").format(
                            count=ws_prog.tracked_files,
                            ins=ws_prog.insertions,
                            dels=ws_prog.deletions,
                        )
                    )
                if ws_prog.untracked_files > 0:
                    summary_bits.append(
                        tr("{count} new files").format(count=ws_prog.untracked_files)
                    )
                wp.append("  ·  ".join(summary_bits), style=COLOR_BLUE)
                for pline in ws_prog.preview_lines:
                    wp.append(f"\n{pline}", style="dim")
                extra = (ws_prog.tracked_files + ws_prog.untracked_files) - len(
                    ws_prog.preview_lines
                )
                if extra > 0:
                    wp.append(f"\n{tr('+{count} more files').format(count=extra)}", style="dim")
            parts.append(MaxWidthBlock(wp, max_width=PROSE_MAX_WIDTH, indent="  "))

    disclosures: list[list[RenderableType]] = []
    if checker_text and author_notes:
        eh, ee = details.collapsible_section_heading(
            tr("Explorer notes"), section_key="node:explorer_notes", default_expanded=False
        )
        disclosures.append(
            [eh, DisclosureBody(MaxWidthBlock(Group(*author_notes), max_width=PROSE_MAX_WIDTH))]
            if ee
            else [eh]
        )
    if probe_md := _fast_probe_md(item):
        disclosures.append(_md_disclosure(details, tr("Fast probe (<15s)"), "node:probe", probe_md))
    rp = details.item_record_path(item)
    if (
        rp is not None
        and (cached := details.file_cache.get(rp)) is not None
        and (rec_md := clean_inline_record_markdown(cached[2], item=item))
    ):
        disclosures.append(
            _md_disclosure(details, tr("Design & iteration log"), "node:record", rec_md)
        )
    if item.experiment_spec:
        disclosures.append(
            _md_disclosure(details, tr("Experiment request"), "node:spec", item.experiment_spec)
        )
    if item.experiment_commands:
        disclosures.append(_collapsible_commands(details, item.experiment_commands))
    _append_disclosures(parts, disclosures)
    return Group(*parts)


def render_provisional_proposal_view(
    details: ProgressDetails, node: ProvisionalNode, *, elapsed_seconds: int, has_elapsed: bool
) -> RenderableType:
    """Render `Proposal` tab for a pre-node `ProvisionalNode` before formal `#ID` creation."""
    app, tr, zh = details.app, details.app.tr, details.app.language == "zh"
    vis = resolve_provisional_visual(
        node, live=app.show_live_progress, completed=app.is_completed_session, language=app.language
    )
    st_s = f"bold {vis.color}" if (vis.working or vis.color == COLOR_AMBER) else vis.color
    hdr = ProseText()
    hdr.append(tr("New node"), style=f"bold {COLOR_BLUE}")
    hdr.append(f"   {vis.glyph} {vis.detail_label}", style=st_s)
    btn = format_action_button(
        tr("Open {member} terminal →").format(member=node.agent),
        action=f"app.activate_team_member({node.workgroup!r}, {node.agent!r})",
    )
    hdr.append(
        "\n"
        if hdr.cell_len + 3 + btn.cell_len > min(TABLE_MAX_WIDTH, details.available_content_width())
        else "   "
    )
    hdr.append_text(btn)

    role = resolve_node_agent_role(app, node.agent, node.workgroup, node.role or "Explorer")
    mid, eff = normalize_model_and_effort(node.model, node.effort)
    acct = (
        format_compact_account_handle(
            resolve_member_account_label(app, node.workgroup, node.agent),
            max_cells=18,
            peer_labels=collect_session_account_peer_labels(app),
        )
        if is_multi_account_session(app)
        else ""
    )
    segs = [_role_owner(tr(role), node.agent, "", acct)]
    if mid:
        segs.append(f"{tr('Model')} {f'{mid} ({eff})' if eff else mid}")
    if node.workgroup and (wg := localize_workgroup_name(node.workgroup, app.language, role=role)):
        segs.append(f"{tr('Team')} {wg}")
    mu = next(
        (
            m
            for m in app.usage_summary.members
            if m.agent == node.agent and (not node.workgroup or m.workgroup == node.workgroup)
        ),
        None,
    )
    if mu is not None and (mu.usage.total_tokens > 0 or mu.usage.cost_usd > 0.0):
        u = mu.usage
        sb = [
            *([format_usd(u.cost_usd, partial=u.unpriced_tokens > 0)] if u.has_cost else []),
            tr("{turns} calls").format(turns=f"{u.turns:,}"),
            tr("{tokens} tok").format(tokens=format_token_count(u.total_tokens)),
        ]
        segs.append(f"{tr('Cost')} {'  '.join(sb)}")

    tl = ProseText()
    tl.append(f"{tr('Current stage')}  ", style="dim")
    tl.append(vis.detail_label, style=(st_s if vis.working else ""))
    if has_elapsed:
        tl.append(f"   {tr('Elapsed')} ", style="dim")
        tl.append(format_minute_duration(elapsed_seconds), style=("bold" if vis.working else ""))
    if vis.working and node.active_subagents > 0:
        sub = (
            tr("sub {active}/{limit}").format(
                active=node.active_subagents, limit=node.max_subagents
            )
            if (node.max_subagents and node.max_subagents > 0)
            else tr("sub {active}").format(active=node.active_subagents)
        )
        tl.append(f"   {sub}", style=COLOR_SKY)

    parts: list[RenderableType] = [
        MaxWidthBlock(hdr, max_width=TABLE_MAX_WIDTH),
        MaxWidthBlock(ProseText("   ".join(segs), style="dim"), max_width=TABLE_MAX_WIDTH),
        MaxWidthBlock(tl, max_width=TABLE_MAX_WIDTH),
        Text(""),
    ]
    sh, se = details.collapsible_section_heading(
        tr("Stage status"), section_key="node:provisional_stage"
    )
    parts.append(sh)
    if se:
        parts.append(
            MaxWidthBlock(
                ProseText(_provisional_stage_desc(node.step, zh)),
                max_width=PROSE_MAX_WIDTH,
                indent="  ",
            )
        )
    if node.specialty and node.specialty.strip():
        fh, fe = details.collapsible_section_heading(
            tr("Seat focus"), section_key="node:provisional_focus"
        )
        parts.extend((Text(""), fh))
        if fe:
            parts.append(
                MaxWidthBlock(
                    ProseText(clean_inline_latex(" ".join(node.specialty.split()))),
                    max_width=PROSE_MAX_WIDTH,
                    indent="  ",
                )
            )
    return Group(*parts)


def _provisional_stage_desc(step: str, is_zh: bool) -> str:
    c = step.strip().lower()
    if c == "select_direction":
        return (
            "该席位正在对比当前成熟前沿分支与主瓶颈，确定下一轮探索假设、父节点起点与预期目标。"
            if is_zh
            else "Comparing mature frontier branches and open bottlenecks to choose the next hypothesis, parent anchor, and target metrics."
        )
    if c == "reflect":
        return (
            "该席位正在对照上一轮真实结果与审查结论做反思复盘，梳理预期偏离原因并更新后续判断；完成后将转入调研学习或选方向。"
            if is_zh
            else "Reflecting on recent outcomes and Checker conclusions to reconcile missed expectations and update assumptions before moving to study or direction selection."
        )
    if c in (
        "study",
        "study_primary",
        "study_framework",
        "study_environment",
        "survey_and_screen",
    ):
        return (
            "该席位正在通读目标代码库、剖析产物与外部一手文献源码，梳理关键瓶颈与验证边界；完成后将立项并登记正式 #ID 节点。"
            if is_zh
            else "Studying the target codebase, profiles, and primary external sources to map bottlenecks before registering a formal #ID node."
        )
    if c in (
        "prepare_baseline",
        "bootstrap_baseline",
        "adopt_reference",
        "check_reference_adoption",
    ):
        return (
            "该席位正在核验初始工作区与评测命令，准备登记 #0 基线节点；提交后此卡片会自动切换为 #0。"
            if is_zh
            else "Verifying the initial workspace and evaluation commands to register baseline #0; switches automatically once submitted."
        )
    if c in ("supervise", "scope_and_design", "diagnose_inner", "evolve_or_observe"):
        return (
            "该席位正在结合运行证据与上游状态评估当前进展并规划下一轮演进动作；提交后此卡片会自动切换为对应 #ID 节点。"
            if is_zh
            else "Analyzing live run evidence and upstream state to supervise progress and scope the next candidate update."
        )
    if c in ("work", "implement_and_probe", "implement_slice_and_verify"):
        return (
            "该席位正在工作区内实现方案并做本地核验，完成后将提交评测或送交独立审查。"
            if is_zh
            else "Implementing changes and running local checks inside the workspace before queueing evaluation or blind review."
        )
    if c == "settle_turn":
        return (
            "该席位正在收口当前轮次并整理提交结果，随后将自动流转至下一阶段。"
            if is_zh
            else "Settling the current turn and finalizing its structured submission before moving to the next step."
        )
    if c == "author_knowledge":
        return (
            "该席位正在基于一手代码、产物与文献沉淀或修订知识卡片。"
            if is_zh
            else "Authoring or revising knowledge cards from firsthand code, artifacts, and primary sources."
        )
    return (
        "该席位正在推进当前阶段任务，完成后将自动流转到下一步。"
        if is_zh
        else "Working through the current stage and advancing automatically once submitted."
    )


def _proposal_expected_targets(
    details: ProgressDetails, item: ExplorationItem
) -> list[RenderableType]:
    if item.exploration_id == BASELINE_ID:
        return []
    targets = [t for t in item.target_metrics if t.expected_value is not None]
    if not targets:
        return []
    app, tr, zh = details.app, details.app.tr, details.app.language == "zh"
    by_id = app.effective_items_by_id or {
        it.exploration_id: it for it in app.items if it.exploration_id is not None
    }
    by_cond: dict[str, list[ExperimentMetricResult]] = defaultdict(list)
    for t in targets:
        assert t.expected_value is not None
        by_cond[t.condition].append(
            ExperimentMetricResult(
                condition=t.condition,
                metric=t.metric,
                unit=t.unit,
                direction=t.direction,
                status="valid",
                value=float(t.expected_value),
                evidence="expected",
            )
        )
    pids, strongest = _order_parents(
        item, [comparison_key(m) for rs in by_cond.values() for m in rs], by_id
    )
    refs, aw, multi = [*pids, BASELINE_ID], details.available_content_width(), len(by_cond) > 1
    hdrs = [
        _t(tr("Metric"), "bold dim"),
        _t(tr("Expected" if aw < 56 else "Expected value"), "bold dim"),
        *(_ref_col_header(details, item, p, by_id, p == strongest) for p in refs),
    ]
    groups: list[tuple[RenderableType | None, list[list[Text]]]] = []
    for cond, erows in by_cond.items():
        hd = (
            MaxWidthBlock(
                ProseText(f"◆\u00a0{cond}", style=f"bold {COLOR_BLUE}"), max_width=aw, indent="  "
            )
            if (multi or cond.strip().lower() not in ("", "default"))
            else None
        )
        rows = []
        for ex in erows:
            assert ex.value is not None
            sm = resolve_parent_metric_anchors(
                item, comparison_key(ex), by_id, allow_reference=True
            )
            rows.append(
                [
                    _metric_cell(cond, ex, multi, zh),
                    _t(format_overview_number(ex.value), "bold"),
                    *(_expected_cell(details, ex, p, sm) for p in refs),
                ]
            )
        groups.append((hd, rows))
    return [
        Text(""),
        MaxWidthBlock(Text(tr("Expected targets"), style="bold dim"), max_width=aw, indent="  "),
        *_aligned_comparison_tables(hdrs, groups, aw),
    ]


def _aligned_comparison_tables(
    headers: Sequence[Text],
    groups: Sequence[tuple[RenderableType | None, Sequence[Sequence[Text]]]],
    aw: int,
) -> list[RenderableType]:
    all_rows = [r for _, rs in groups for r in rs]
    nat = [
        max([headers[c].cell_len, *(r[c].cell_len for r in all_rows)]) for c in range(len(headers))
    ]
    budget = max(16, aw - 2)
    read_lbl = min(nat[0], 14 if budget < 48 else 20)

    def _gap(ch: Sequence[int]) -> int:
        pref, nums, ng = (3 if len(ch) >= 3 else 4), nat[1] + sum(nat[c] for c in ch), len(ch) + 1
        return next(
            (g for g in (pref, 2, 1) if g <= pref and read_lbl + nums + g * ng <= budget), 1
        )

    def _fixed(ch: Sequence[int]) -> int:
        return nat[1] + sum(nat[c] for c in ch) + _gap(ch) * (len(ch) + 1)

    comp = list(range(2, len(headers)))
    chunks = [comp]
    for sz in range(len(comp), 0, -1):
        chunks = split_balanced_chunks(comp, sz)
        if all(read_lbl + _fixed(ch) <= budget for ch in chunks):
            break

    blocks: list[RenderableType] = []
    for ci, ch in enumerate(chunks):
        if ci:
            blocks.append(Text(""))
        cols, gap = (0, 1, *ch), _gap(ch)
        ws = [max(1, min(nat[0], budget - _fixed(ch))), *(nat[c] for c in cols[1:])]
        rf = [False, *([True] * (len(cols) - 1))]
        hcells = [headers[c] for c in cols]
        if len(groups) == 1:
            hd, rs = groups[0]
            if hd is not None:
                blocks.append(hd)
            blocks.extend(render_aligned_row(hcells, ws, rf, gap=gap, indent="  "))
            for r in rs:
                blocks.extend(
                    render_aligned_row([r[c] for c in cols], ws, rf, gap=gap, indent="  ")
                )
            continue
        blocks.extend(render_aligned_row(hcells, ws, rf, gap=gap, indent="  "))
        for gi, (hd, rs) in enumerate(groups):
            if gi:
                blocks.append(Text(""))
            if hd is not None:
                blocks.append(hd)
            for r in rs:
                blocks.extend(
                    render_aligned_row([r[c] for c in cols], ws, rf, gap=gap, indent="  ")
                )
    return blocks


def _expected_cell(
    details: ProgressDetails, ex: ExperimentMetricResult, pid: str, sm: ParentComparisonSummary
) -> Text:
    note = ""
    if pid == BASELINE_ID:
        if (b := details.app.effective_baselines.get(comparison_key(ex))) is None:
            return _t("—", "dim")
        ref_v = b.value
    else:
        if (anc := sm.by_direct_parent.get(pid)) is None:
            return _t("—", "dim")
        ref_v = anc.value
        if anc.is_ancestor_fallback:
            note = f"#{anc.resolved_id}"
    g = relative_improvement_percent(ex, ref_v, allow_reference=True)
    sg = (
        relative_improvement_percent(ex, sm.strongest_parent.value, allow_reference=True)
        if sm.strongest_parent
        else None
    )
    st = (
        (f"bold {COLOR_GREEN}" if (sg is None or sg > 0.05) else COLOR_LIME)
        if (g is not None and g > 0.05)
        else (COLOR_ROSE if (g is not None and g < -0.05) else "dim")
    )
    return _comp_cell(g, st, ref_v, note=note)


def _order_parents(
    item: ExplorationItem, keys: Sequence[ComparisonKey], by_id: dict[str, ExplorationItem]
) -> tuple[list[str], str | None]:
    direct = [p for p in dict.fromkeys(item.parent_exploration_ids) if p != BASELINE_ID]
    if len(direct) <= 1:
        return direct, None
    wins: Counter[str] = Counter()
    for k in keys:
        sm = resolve_parent_metric_anchors(item, k, by_id, allow_reference=True)
        if sm.strongest_parent is not None:
            w = next(
                (
                    p
                    for p in direct
                    if (a := sm.by_direct_parent.get(p)) is not None
                    and a.resolved_id == sm.strongest_parent.resolved_id
                ),
                None,
            )
            if w is not None:
                wins[w] += 1
    ordered = sorted(direct, key=lambda p: -wins[p])
    return ordered, (
        ordered[0] if wins[ordered[0]] > 0 and wins[ordered[0]] == sum(wins.values()) else None
    )


def _comp_cell(
    gain: float | None,
    style: str,
    ref_v: float,
    *,
    note: str = "",
    star: bool = False,
    bstyle: str = "dim",
) -> Text:
    rt = f"{'★' if star else ''}{f'{note} ' if note else ''}{format_overview_number(ref_v)}"
    if gain is None:
        return _t(f"({rt})", bstyle)
    return Text.assemble(
        (format_improvement_percent(gain) if abs(gain) > 0.05 else "0%", style),
        (f" ({rt})", bstyle),
        no_wrap=True,
    )


def render_experiments_view(details: ProgressDetails, item: ExplorationItem) -> RenderableType:
    """Format node banner, outcome summary, aligned measurements, and progressive disclosures."""
    app, tr = details.app, details.app.tr
    parts: list[RenderableType] = [*_node_header_block(details, item), Text("")]
    vis = app.node_visual(item)
    inactive = bool(vis.inactive_label)
    if item.experiment_summary:
        oh, oe = details.collapsible_section_heading(tr("Outcome"), section_key="node:outcome")
        parts.append(oh)
        if oe:
            md = details.cached_markdown(
                localize_system_summary(item.experiment_summary, app.language)
            )
            parts.append(DisclosureBody(MaxWidthBlock(md, max_width=PROSE_MAX_WIDTH)))
    elif vis.status == "experimenting" and not inactive:
        parts.append(Text(tr("Experiment running…"), style=f"bold {COLOR_SKY}"))
    elif vis.status == "queued_for_experiment" and not inactive:
        parts.append(Text(tr("Queued for experiment"), style=f"bold {COLOR_AMBER}"))
    elif not item.measurements and not item.experiment_result:
        parts.append(Text(tr("No experiment result yet"), style="dim"))

    if item.measurements:
        parts.extend((Text(""), *_render_measurements(details, item)))

    disclosures: list[list[RenderableType]] = []
    if item.experiment_result:
        if item.measurements and (
            len(item.experiment_result) > _LONG_RESULT_CHARS
            or item.experiment_result.count("\n") >= 10
        ):
            disclosures.append(
                _md_disclosure(
                    details, tr("Experiment details"), "node:result", item.experiment_result
                )
            )
        else:
            eh, ee = details.collapsible_section_heading(
                tr("Experiment details"), section_key="node:exp_details_short"
            )
            parts.extend((Text(""), eh))
            if ee:
                parts.append(
                    MaxWidthBlock(
                        details.cached_markdown(item.experiment_result),
                        max_width=PROSE_MAX_WIDTH,
                        indent="  ",
                    )
                )
    if item.experiment_commands:
        disclosures.append(_collapsible_commands(details, item.experiment_commands))
    if item.experiment_spec:
        disclosures.append(
            _md_disclosure(details, tr("Experiment request"), "node:spec", item.experiment_spec)
        )
    _append_disclosures(parts, disclosures)
    return Group(*parts) if parts else Text(tr("No experiment result yet"), style="dim")


def _node_header_block(
    details: ProgressDetails, item: ExplorationItem, *, show_inline_sessions: bool = True
) -> list[RenderableType]:
    app, tr = details.app, details.app.tr
    vis = app.node_visual(item)
    st_s = (
        "dim"
        if vis.status in ("retired", "rejected")
        else (vis.color if vis.color != "default" else "")
    )
    hdr = ProseText()
    hdr.append(f"#{item.exploration_id}", style=f"bold {COLOR_BLUE}")
    if item.name:
        hdr.append(f"  {item.name}", style="bold")
    hdr.append(f"   {vis.glyph} {vis.label}", style=st_s)

    segs: list[str] = []
    if item.parent_exploration_ids:
        pids = ", ".join(f"#{p}" for p in item.parent_exploration_ids)
        if item.provisioned_from_parent_id and (
            item.provisioned_from_parent_id != item.parent_exploration_ids[0]
            or len(item.parent_exploration_ids) > 1
        ):
            tpl = (
                "fallback base #{parent_id}"
                if item.provisioned_from_parent_id != item.parent_exploration_ids[0]
                else "base #{parent_id}"
            )
            pids = f"{pids}  {tr(tpl).format(parent_id=item.provisioned_from_parent_id)}"
        segs.append(f"{tr('Parents')}\u00a0{pids}")

    multi_a = is_multi_account_session(app)
    peers = collect_session_account_peer_labels(app) if multi_a else ()
    seen: set[tuple[str, str]] = set()
    exp_m = resolve_node_role_model(app, item, "explorer")
    if item.reused_from:
        rt = tr("Reused {source}").format(source=item.reused_from)
        segs.append(f"{rt}  {format_model_effort_badge(exp_m)}" if exp_m else rt)
    elif not item.explorer_name and not exp_m and item.workgroup_name:
        segs.append(f"{tr('Team')} {localize_workgroup_name(item.workgroup_name, app.language)}")

    role_entries = (
        (
            "explorer",
            item.explorer_name,
            item.workgroup_name,
            "Explorer",
            exp_m,
            not item.reused_from,
        ),
        (
            "experimenter",
            item.experimenter_name,
            None,
            "Experimenter",
            resolve_node_role_model(app, item, "experimenter"),
            True,
        ),
        (
            "checker",
            item.checker_name,
            None,
            "Checker",
            resolve_node_role_model(app, item, "checker"),
            not item.reused_from,
        ),
    )
    for rkey, aname, wg_ovr, def_role, model, enabled in role_entries:
        if not enabled or (not aname and not model):
            continue
        wgh, bare = split_member_reference(aname)
        role = resolve_node_agent_role(app, aname, wg_ovr or wgh or None, def_role)
        if bare and (bare, role) in seen:
            continue
        acct = (
            format_compact_account_handle(
                resolve_node_role_account(app, item, rkey), max_cells=18, peer_labels=peers
            )
            if multi_a
            else ""
        )
        segs.append(_role_owner(tr(role), bare or None, model, acct))
        if bare:
            seen.add((bare, role))

    if (
        item.exploration_id is not None
        and (nu := app.usage_summary.by_node.get(item.exploration_id)) is not None
        and (nu.total_tokens > 0 or nu.cost_usd > 0.0)
    ):
        sb = [
            *([format_usd(nu.cost_usd, partial=nu.unpriced_tokens > 0)] if nu.has_cost else []),
            tr("{turns} calls").format(turns=f"{nu.turns:,}"),
            tr("{tokens} tok").format(tokens=format_token_count(nu.total_tokens)),
        ]
        segs.append(f"{tr('Cost')}\u00a0{'  '.join(sb)}")
    if item.code_workspace_path:
        segs.append(compact_workspace_path(details, item.code_workspace_path))

    tl = _phase_timing_line(
        details,
        vis.status,
        app.resolve_item_phase_timings(item, status=vis.status, subphase=vis.subphase),
    )
    out: list[RenderableType] = [MaxWidthBlock(hdr, max_width=TABLE_MAX_WIDTH)]
    if segs:
        out.append(
            MaxWidthBlock(ProseText("   ".join(segs), style="dim"), max_width=TABLE_MAX_WIDTH)
        )
    if tl.plain:
        out.append(MaxWidthBlock(tl, max_width=TABLE_MAX_WIDTH))
    if (
        show_inline_sessions
        and item.exploration_id
        and (ns := app.node_inner_sessions.get(item.exploration_id))
    ):
        sl = Text(f"{tr('Subworkflows')}  ", style="dim")
        for i, s in enumerate(ns):
            if i:
                sl.append("   ", style="dim")
            ck = {"@click": f"app.open_inner_session({s.name!r}, {item.exploration_id!r})"}
            sl.append(
                f"● {s.name} {tr('running')}" if s.live else f"○ {s.name}",
                style=Style(color=(COLOR_SKY if s.live else COLOR_BLUE), bold=s.live, meta=ck),
            )
        out.append(MaxWidthBlock(sl, max_width=TABLE_MAX_WIDTH))
    return out


def _node_subworkflows_section(
    details: ProgressDetails, eid: str, node_sessions: Sequence[object]
) -> list[RenderableType]:
    tr = details.app.tr
    typed = [s for s in node_sessions if isinstance(s, NodeInnerSession)]
    if not typed:
        return []
    hd, exp = details.collapsible_section_heading(
        tr("Subworkflows"),
        section_key=f"node:subworkflows:{eid}",
        subtitle=tr("{count} runs").format(count=len(typed)),
    )
    blocks: list[RenderableType] = [hd]
    if not exp:
        return blocks
    t_rows = []
    for s in typed:
        act = f"app.open_inner_session({s.name!r}, {eid!r})"
        nm = _t(
            f"{'● ' if s.live else '○ '}{s.name}",
            Style(color=(COLOR_SKY if s.live else COLOR_BLUE), bold=True, meta={"@click": act}),
        )
        wf = _t(s.workflow_name if (s.workflow_name and s.workflow_name != s.name) else "—", "dim")
        prog = _t(
            format_subworkflow_progress_text(
                tr,
                state=("running" if s.live else (s.state or "completed")),
                node_count=s.node_count,
                mature_count=s.mature_count,
                knowledge_count=s.knowledge_count,
            ),
            COLOR_SKY if s.live else "dim",
        )
        t_rows.append([nm, wf, prog, format_action_button(tr("Open →"), action=act)])
    cols = [ColumnSpec(""), ColumnSpec(""), ColumnSpec(""), ColumnSpec("", justify="right")]
    blocks.extend(
        render_aligned_table(
            cols,
            t_rows,
            budget=min(TABLE_MAX_WIDTH, details.available_content_width()),
            indent="  ",
            show_header=False,
        )
    )
    if len(typed) <= 6:
        for s in typed:
            if s.summary:
                cs = " ".join(s.summary.split())
                note = ProseText("    ")
                if len(typed) > 1:
                    note.append(f"{s.name}: ", style="bold dim")
                note.append(cs if len(cs) <= 120 else cs[:119] + "…", style="dim")
                blocks.append(MaxWidthBlock(note, max_width=PROSE_MAX_WIDTH))
    return blocks


def _render_measurements(details: ProgressDetails, item: ExplorationItem) -> list[RenderableType]:
    app, tr, zh = details.app, details.app.tr, details.app.language == "zh"
    by_id = app.effective_items_by_id or {
        it.exploration_id: it for it in app.items if it.exploration_id is not None
    }
    strongest: str | None = None
    if item.exploration_id == BASELINE_ID:
        has_ctrl = any(
            (b := app.effective_baselines.get(comparison_key(r))) is not None
            and b.source.exploration_id != BASELINE_ID
            for r in item.measurements
        )
        refs = [BASELINE_ID] if has_ctrl else []
    else:
        pids, strongest = _order_parents(
            item, [comparison_key(r) for r in item.measurements], by_id
        )
        refs = [*pids, BASELINE_ID]

    by_cond: dict[str, list[ExperimentMetricResult]] = defaultdict(list)
    ctrls: list[tuple[str, str, list]] = []
    for r in item.measurements:
        by_cond[r.condition].append(r)
        if r.parents:
            ctrls.append(
                (r.condition, f"{r.metric} ({compact_metric_unit(r.unit) or r.unit})", r.parents)
            )

    aw, multi = details.available_content_width(), len(by_cond) > 1
    mh, me = details.collapsible_section_heading(
        tr("Measurements"), section_key="node:measurements", subtitle=str(len(item.measurements))
    )
    if not me:
        return [mh]
    sub_b = max(16, aw - 2)
    rem_w = aw - mh.cell_len - 2
    legend = build_measurement_color_legend(tr, max_width=rem_w if rem_w > 0 else sub_b)
    inline_legend = rem_w > 0 and mh.cell_len + 2 + legend.cell_len <= aw
    header_blocks: list[RenderableType] = (
        [render_header_bar(mh, legend, width=aw)]
        if inline_legend
        else [
            mh,
            Text.assemble("  ", build_measurement_color_legend(tr, max_width=sub_b), no_wrap=True),
        ]
    )
    hdrs = [
        _t(tr("Metric"), "bold dim"),
        _t(tr("Value" if aw < 56 else "Measured value"), "bold dim"),
        *(_ref_col_header(details, item, p, by_id, p == strongest) for p in refs),
    ]
    groups: list[tuple[RenderableType | None, list[list[Text]]]] = []
    for cond, gres in by_cond.items():
        if multi:
            ch, ce = details.collapsible_section_heading(
                f"◆\u00a0{cond}",
                section_key=f"node:meas_cond:{cond}",
                subtitle=str(len(gres)),
                indent="  ",
            )
            hd: RenderableType | None = MaxWidthBlock(ch, max_width=aw)
        else:
            ce, hd = (
                True,
                (
                    MaxWidthBlock(
                        ProseText(f"◆\u00a0{cond}", style=f"bold {COLOR_BLUE}"),
                        max_width=aw,
                        indent="  ",
                    )
                    if cond.strip()
                    else None
                ),
            )
        rows = (
            [
                [
                    _metric_cell(cond, r, multi, zh),
                    _measured_val_cell(details, r),
                    *(_ref_comp_cell(details, item, r, p, by_id, strongest is None) for p in refs),
                ]
                for r in gres
            ]
            if ce
            else []
        )
        groups.append((hd, rows))
    blocks: list[RenderableType] = [*header_blocks, *_aligned_comparison_tables(hdrs, groups, aw)]
    if ctrls:
        blocks.extend((Text(""), *_collapsible_controls(details, ctrls)))
    return blocks


def _ref_col_header(
    details: ProgressDetails,
    item: ExplorationItem,
    pid: str,
    by_id: dict[str, ExplorationItem],
    strongest: bool,
) -> Text:
    tr = details.app.tr
    if item.exploration_id == BASELINE_ID:
        return _t(tr("Control baseline"), "bold dim")
    lbl = tr("vs strongest #{id}" if strongest else "vs #{id}").format(id=pid)
    return (
        _t(
            lbl,
            Style(
                color=COLOR_BLUE,
                bold=True,
                meta={"@click": f"app.jump_to_node({pid!r}, 'experiment')"},
            ),
        )
        if pid in by_id
        else _t(lbl, "bold dim")
    )


def _metric_cell(cond: str, res: ExperimentMetricResult, multi: bool, is_zh: bool) -> Text:
    su = compact_metric_unit(res.unit)
    c = Text("  " if multi else "")
    c.append(
        localize_metric_identifier(res.metric, is_zh=is_zh),
        style=Style(
            meta={
                "@click": f"app.open_metric_chart_png({cond!r}, {res.metric!r}, {res.unit!r}, {res.direction!r})"
            }
        ),
    )
    c.append(f" ({su}) " if su else " ", style="dim")
    c.append("↑" if res.direction == "higher" else "↓", style=COLOR_SKY)
    return c


def _measured_val_cell(details: ProgressDetails, res: ExperimentMetricResult) -> Text:
    if res.status == "failed":
        fl = details.app.tr("Failed")
        return _t(
            fl if res.value is None else f"{format_overview_number(res.value)} ({fl})", COLOR_ROSE
        )
    return _t(
        "—" if res.value is None else format_overview_number(res.value),
        COLOR_AMBER if res.status == "reference" else "bold",
    )


def _ref_comp_cell(
    details: ProgressDetails,
    item: ExplorationItem,
    res: ExperimentMetricResult,
    pid: str,
    by_id: dict[str, ExplorationItem],
    star_strongest: bool,
) -> Text:
    tr, baselines, key = details.app.tr, details.app.effective_baselines, comparison_key(res)
    if item.exploration_id == BASELINE_ID:
        if (b := baselines.get(key)) is not None and b.source.exploration_id != BASELINE_ID:
            return _t(
                f"{format_overview_number(b.value)} ({tr('control #{source}').format(source=b.source.exploration_id)})",
                "dim",
            )
        return _t("—", "dim")

    ref_v: float | None = None
    ref_st, note = "missing", ""
    ps = (
        resolve_parent_metric_anchors(
            item,
            key,
            by_id,
            same_run_controls=res.parents,
            allow_reference=True,
            candidate_is_reference=(res.status == "reference"),
        )
        if pid != BASELINE_ID
        else None
    )
    if (ctrl := next((c for c in res.parents if c.exploration_id == pid), None)) is not None:
        ref_v, ref_st = ctrl.value, ("reference" if res.status == "reference" else "valid")
    elif pid == BASELINE_ID:
        if (b := baselines.get(key)) is not None:
            ref_v, ref_st = (
                b.value,
                ("reference" if b.source.measurement.status == "reference" else "valid"),
            )
            if b.source.exploration_id != BASELINE_ID:
                note = f"#{b.source.exploration_id}"
        elif (bi := by_id.get(BASELINE_ID)) is not None and any(
            comparison_key(m) == key and m.status == "failed" for m in bi.measurements
        ):
            ref_st = "failed"
    elif ps is not None and (anc := ps.by_direct_parent.get(pid)) is not None:
        ref_v, ref_st = anc.value, anc.status
        if anc.is_ancestor_fallback:
            note = f"#{anc.resolved_id}"
    elif (pi := by_id.get(pid)) is not None and any(
        comparison_key(m) == key and m.status == "failed" for m in pi.measurements
    ):
        ref_st = "failed"

    if ref_st == "missing" or (ref_st != "failed" and ref_v is None):
        return _t("—", "dim")
    if ref_st == "failed":
        return _t(tr("Failed"), f"dim {COLOR_ROSE}")
    assert ref_v is not None

    is_ref = res.status == "reference" or ref_st == "reference"
    gain = relative_improvement_percent(res, ref_v, allow_reference=is_ref)
    star = bool(
        star_strongest
        and ps is not None
        and len(ps.anchors) > 1
        and ps.strongest_parent is not None
        and (ra := ps.by_direct_parent.get(pid)) is not None
        and ra.resolved_id == ps.strongest_parent.resolved_id
    )
    if is_ref:
        return _comp_cell(
            gain,
            gain_tier_styles(gain_tier(gain, gain), is_reference=True)[1],
            ref_v,
            note=note,
            star=star,
            bstyle=f"dim {COLOR_AMBER}",
        )
    if gain is not None and gain > 0.05:
        if pid == BASELINE_ID and any(p != BASELINE_ID for p in item.parent_exploration_ids):
            gs = (
                f"bold {COLOR_GREEN}"
                if classify_measurement_gain(item, res, baselines=baselines, items_by_id=by_id)
                == "parent"
                else COLOR_LIME
            )
        else:
            gs = f"bold {COLOR_GREEN}"
    elif gain is not None and gain < -0.05:
        gs = COLOR_ROSE
    else:
        gs = "dim"
    return _comp_cell(gain, gs, ref_v, note=note, star=star)


def _collapsible_commands(details: ProgressDetails, commands: list[str]) -> list[RenderableType]:
    hd, exp = details.collapsible_section_heading(
        details.app.tr("Commands"),
        section_key="node:commands",
        subtitle=str(len(commands)),
        default_expanded=False,
    )
    if not exp:
        return [hd]
    ct = Text()
    for i, cmd in enumerate(commands):
        if i:
            ct.append("\n\n")
        ls = cmd.strip().splitlines()
        for li, ln in enumerate(ls):
            ct.append("$ " if li == 0 else "  ", style=(f"bold {COLOR_BLUE}" if li == 0 else ""))
            ct.append(ln + ("\n" if li + 1 < len(ls) else ""))
    return [hd, DisclosureBody(MaxWidthBlock(ct, max_width=TABLE_MAX_WIDTH))]


def _collapsible_controls(
    details: ProgressDetails, entries: list[tuple[str, str, list]]
) -> list[RenderableType]:
    cnt = sum(len(p) for _, _, p in entries)
    hd, exp = details.collapsible_section_heading(
        details.app.tr("Parent controls"),
        section_key="node:controls",
        subtitle=str(cnt),
        default_expanded=False,
    )
    if not exp:
        return [hd]
    b = Text()
    for i, (cond, mlbl, parents) in enumerate(entries):
        if i:
            b.append("\n")
        b.append(f"{cond}  {mlbl}\n", style="bold")
        for p in parents:
            b.append(f"  #{p.exploration_id}  ", style=f"bold {COLOR_BLUE}")
            b.append(f"{p.value}")
            b.append(f"  {p.evidence}\n", style="dim")
    return [hd, DisclosureBody(MaxWidthBlock(b, max_width=PROSE_MAX_WIDTH))]


def _role_owner(role_lbl: str, agent: str | None, model: str, acct: str = "") -> str:
    _, bare = split_member_reference(agent)
    cm = clean_model_label(model)
    if (
        "/" in cm
        and cm.partition("/")[0].lower()
        in ("antigravity", "agy", "codex", "claude", "claude_code", "pi")
        and cm.partition("/")[2]
    ):
        cm = cm.partition("/")[2]
    sm = format_model_effort_badge(cm) if cm else ""
    lead = f"{role_lbl}\u00a0{bare}" if bare else role_lbl
    actor = f"{lead} {acct}" if (bare and acct) else (f"{role_lbl}\u00a0{acct}" if acct else lead)
    if (bare or acct) and sm:
        return f"{actor}/{sm}"
    return f"{role_lbl}\u00a0{sm}" if sm else actor


def _phase_timing_line(details: ProgressDetails, status: str | None, t: NodePhaseTimings) -> Text:
    tr, zh = details.app.tr, details.app.language == "zh"
    if not (
        t.active_phase
        or t.total_seconds > 0
        or t.has_exploring_history
        or t.has_queued_history
        or t.has_experiment_history
        or t.has_review_history
    ):
        return Text()
    colors: dict[ActiveNodePhase, str] = {
        "exploring": f"bold {COLOR_BLUE}",
        "queued": f"bold {COLOR_AMBER}",
        "experimenting": f"bold {COLOR_SKY}",
        "reviewing": f"bold {COLOR_SKY}",
    }
    entries: tuple[tuple[ActiveNodePhase, str, int, bool], ...] = (
        ("exploring", tr("Explore"), t.exploring_seconds, t.has_exploring_history),
        ("queued", tr("Queue"), t.queued_seconds, t.has_queued_history),
        ("experimenting", tr("Experiment"), t.experiment_seconds, t.has_experiment_history),
        ("reviewing", tr("Review"), t.review_seconds, t.has_review_history),
    )
    ln = Text()
    for i, (pk, lbl, secs, hist) in enumerate(entries):
        if i:
            ln.append("   ")
        act = t.active_phase == pk
        est = ""
        if (
            pk == "experimenting"
            and t.estimated_experiment_seconds
            and t.estimated_experiment_seconds > 0
            and (act or (status == "experimenting" and not t.co_lease_standby))
        ):
            et = format_minute_duration(t.estimated_experiment_seconds)
            est = f" (预计 {et})" if zh else f" (est. {et})"
        if act:
            ln.append(f"{lbl} {format_minute_duration(secs)}", style=colors[pk])
            if est:
                ln.append(est, style=COLOR_SKY)
        elif hist:
            ln.append(f"{lbl} ", style="dim")
            ln.append(format_minute_duration(secs))
            if est:
                ln.append(est, style="dim")
        else:
            ln.append(f"{lbl} —", style="dim")
    ln.append("   ")
    ln.append(f"{tr('Total')} ", style=("bold" if t.active_phase else "dim"))
    ln.append(
        format_minute_duration(t.total_seconds),
        style=("bold" if (t.active_phase or status == "mature") else ""),
    )
    return ln


def _fast_probe_md(item: ExplorationItem) -> str:
    parts = (
        [
            f"```sh\n{item.probe_command}\n```"
            if "\n" in item.probe_command
            else f"`{item.probe_command}`"
        ]
        if item.probe_command
        else []
    )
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
    """Extract incremental `---` notes from structured `record.md` or clean legacy prose records."""
    if item is not None:
        parsed = parse_exploration_record(raw_text, item)
        if parsed.is_structured:
            return parsed.supplement
        exploration_id, name, description = item.exploration_id, item.name, item.description
    cleaned = raw_text.lstrip("\ufeff").strip()
    if not cleaned:
        return ""
    if m := _ADOPT_HDR_RE.match(cleaned):
        pre = cleaned[: m.end()].splitlines()[0].strip()
        if rem := cleaned[m.end() :].strip():
            cleaned = f"{rem}\n\n---\n\n{pre}"
    first, _, rest = cleaned.partition("\n")
    if hm := re.match(r"^#{1,3}[ \t]+(.+)$", first.strip()):
        ht, it_t = hm.group(1).strip(), (name or "").strip()
        cit = it_t.replace("**", "").strip()
        if it_t and (
            ht in (it_t, cit)
            or ht.startswith((f"{it_t}（", f"{it_t} ("))
            or (bool(exploration_id) and f"#{exploration_id}" in ht and (it_t in ht or cit in ht))
        ):
            cleaned = rest.strip()
    nd = " ".join(description.replace("**", "").split())
    if cleaned and nd:
        lead, sep, trail = cleaned.partition("\n\n")
        if " ".join(lead.replace("**", "").split()) == nd:
            cleaned = trail.strip() if sep else ""
    return "" if (not cleaned or " ".join(cleaned.split()) == nd) else cleaned


def compact_workspace_path(details: ProgressDetails, raw_path: str) -> str:
    """Shorten `raw_path` purely lexically against `session_directory` or `~` (zero disk `stat`)."""
    p, sdir = Path(raw_path), details.app.session_directory
    if p.is_relative_to(sdir):
        return p.relative_to(sdir).as_posix()
    if p.parent.name == "workspaces" and p.parent.parent != p.parent:
        return f"{p.parent.parent.name}/workspaces/{p.name}"
    if p.is_relative_to(_HOME_PATH):
        return f"~/{p.relative_to(_HOME_PATH).as_posix()}"
    return raw_path


def _branch_stop_reason(item: ExplorationItem) -> str:
    raw = " ".join((item.branch_stop_reason or "").split())
    if not raw:
        return ""
    for primary in (item.checker_conclusion, item.analysis_summary):
        sm = " ".join((primary or "").split())
        if not sm:
            continue
        if raw == sm:
            return ""
        if raw.endswith(sm):
            raw = raw[: -len(sm)].rstrip(" :—–-")
    return raw
