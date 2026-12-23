# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure Rich renderable builders for the three `forersi check` inspector tabs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rich.console import Group, RenderableType
from rich.syntax import Syntax
from rich.text import Text

from forersi.config import Config, UiLanguage
from forersi.workflow_runtimes.workflow_check import (
    StateGraphSummary,
    WorkflowCheckBundle,
    WorkflowCognitiveCheckResult,
    format_check_seconds,
    format_check_usd_cap,
)

from ..work_progress.detail_widgets import (
    PROSE_MAX_WIDTH,
    CleanMarkdown,
    MaxWidthBlock,
    OverviewNoteBlock,
    ProseText,
    format_action_button,
    section_heading,
    syntax_theme_for_light,
)
from ..work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_ROSE,
    COLOR_SKY,
)
from .view_models import (
    CheckInspectorEntry,
    WalkthroughPhase,
    apply_click_meta,
    combined_tool_count,
    extract_bracket_section_hint,
    shorten_path_middle,
)

__all__ = [
    "build_contracts_renderable",
    "build_sections_renderables",
    "build_walkthrough_renderable",
]


def build_walkthrough_renderable(
    *,
    bundle: WorkflowCheckBundle,
    config: Config,
    phase: WalkthroughPhase,
    elapsed_seconds: float,
    cognitive_result: WorkflowCognitiveCheckResult | None,
    cognitive_error: str | None,
    language: UiLanguage,
    light_theme: bool,
) -> Group:
    """Build Tab 1: Layer-1 compiler contract verdict + Layer-2 `READY / RISK / BLOCKED` report."""
    zh = language == "zh"
    blocks: list[RenderableType] = []
    inner = bundle.coupled_inner_bundle
    total_templates = bundle.templates_checked + (
        inner.templates_checked if inner is not None else 0
    )
    total_branches = bundle.branches_checked + (inner.branches_checked if inner is not None else 0)
    total_graphs = len(bundle.state_graphs) + (len(inner.state_graphs) if inner is not None else 0)
    total_tools = combined_tool_count(bundle)
    total_latches = len(bundle.latch_findings) + (
        len(inner.latch_findings) if inner is not None else 0
    )
    total_sections = len(bundle.cross_sections) + (
        len(inner.cross_sections) if inner is not None else 0
    )

    if zh:
        static_title = "第 1 层 零 Token 跨语言静态分析与契约核验"
        static_sub = (
            f"{total_templates} 模板  {total_branches} 分支  "
            f"{total_graphs} 状态图  {total_tools} MCP 工具  "
            f"{total_latches} 状态门闩  {total_sections} 未折叠截面"
        )
    else:
        static_title = "Layer 1  Zero-Token Cross-Language Compiler & Contract Check"
        static_sub = (
            f"{total_templates} templates  {total_branches} branches  "
            f"{total_graphs} state graphs  {total_tools} MCP tools  "
            f"{total_latches} state latches  {total_sections} unfolded sections"
        )
    blocks.append(section_heading(static_title, static_sub))

    verdict_prose = ProseText()
    if bundle.violations:
        verdict_prose.append("未通过 " if zh else "FAILED ", style=f"bold {COLOR_ROSE}")
        if zh:
            verdict_prose.append(
                f"发现 {len(bundle.violations)} 项静态契约违规，已跳过第 2 层大模型调用以节省配额。"
            )
        else:
            verdict_prose.append(
                f"Detected {len(bundle.violations)} static contract violation(s); "
                "skipped Layer-2 LLM call so zero quota was spent."
            )
    else:
        verdict_prose.append("通过 " if zh else "PASSED ", style=f"bold {COLOR_GREEN}")
        if zh:
            coupled_note = (
                f"（已同沙箱耦合装配内层 {inner.workflow_name} 及伴随监督组件）"
                if inner is not None
                else ""
            )
            verdict_prose.append(
                "Python 调用点到 Jinja2 契约绑定、双向 MCP 工具对齐、状态门闩闭合、"
                f"异步事件循环阻塞图与只读引用快照均已核验{coupled_note}。"
            )
        else:
            coupled_note = (
                f" (coupled with inner `{inner.workflow_name}` and sidecars in one sandbox)"
                if inner is not None
                else ""
            )
            verdict_prose.append(
                "Python->Jinja2 call-site bindings, bidirectional MCP tool parity, state-latch "
                f"closure, async blocking call-graph, and reference snapshots verified{coupled_note}."
            )

    action_row = Text(no_wrap=True)
    action_row.append_text(
        format_action_button(
            "查看静态探测与工具" if zh else "Open Probes & Tools",
            action="app.switch_tab('contracts')",
            color=COLOR_BLUE,
        )
    )
    action_row.append("  ")
    action_row.append_text(
        format_action_button(
            "翻阅 INDEX 与提示词" if zh else "Browse INDEX & Prompts",
            action="app.switch_tab('sections')",
            color=COLOR_SKY,
        )
    )
    blocks.append(
        OverviewNoteBlock(
            Group(verdict_prose, action_row),
            rail_text="  │ ",
            rail_style=None,
        )
    )

    if bundle.violations:
        blocks.append(Text(""))
        for index, item in enumerate(bundle.violations, start=1):
            row = ProseText()
            row.append(f"{index}. ", style=f"bold {COLOR_ROSE}")
            row.append(item)
            target = extract_bracket_section_hint(item)
            if target:
                escaped = target.replace("'", "\\'")
                btn_line = Text(no_wrap=True)
                btn_line.append_text(
                    format_action_button(
                        "定位截面" if zh else "Inspect section",
                        action=f"app.jump_template('{escaped}')",
                        color=COLOR_ROSE,
                    )
                )
                blocks.append(OverviewNoteBlock(Group(row, btn_line), rail_text="  │ "))
            else:
                blocks.append(OverviewNoteBlock(row, rail_text="  │ "))

    blocks.append(Text(""))
    walk_sub = cognitive_result.format_usage_summary() if cognitive_result is not None else ""
    if zh:
        walk_title = "第 2 层 只读真源码挂载三支柱预检 (READY / RISK / BLOCKED)"
    else:
        walk_title = "Layer 2  Read-Only Source-Mounted Three-Pillar Gate (READY / RISK / BLOCKED)"
    blocks.append(section_heading(walk_title, walk_sub))

    if phase == "skipped_violations":
        if zh:
            skip_msg = "请先修复上方第 1 层静态契约违规后重新运行 forersi check。"
        else:
            skip_msg = "Fix the Layer-1 static contract violations above and re-run forersi check."
        blocks.append(OverviewNoteBlock(ProseText(skip_msg, style="dim"), rail_text="  │ "))
    elif phase == "running":
        elapsed_int = int(max(0.0, elapsed_seconds))
        harness_hint = config.workflow.harness or "auto"
        model_hint = config.workflow.entry_model or "default"
        limit_notes: list[str] = []
        if config.timeout is not None:
            timeout_label = format_check_seconds(config.timeout)
            limit_notes.append(f"限时 {timeout_label}s" if zh else f"{timeout_label}s timeout")
        if config.budget is not None:
            budget_label = format_check_usd_cap(config.budget)
            limit_notes.append(f"预算 {budget_label}" if zh else f"{budget_label} budget")
        sep = "，" if zh else ", "
        limit_suffix = f"{sep}{sep.join(limit_notes)}" if limit_notes else ""
        running_msg = ProseText()
        if zh:
            running_msg.append(
                f"正在 0o400 只读源码挂载树中执行全生命周期走查 ({harness_hint} / {model_hint}，已耗时 {elapsed_int}s{limit_suffix})。\n",
                style=f"bold {COLOR_AMBER}",
            )
            running_msg.append(
                f"已挂载目标工作流包、继承父包、{len(bundle.runtime_dep_files)} 个运行时依赖模块、"
                f"{total_sections} 个未折叠提示词截面与 prompt_growth.md，仅开放只读浏览工具 (read/grep/find/ls)。"
                "等待期间可按 2 或 3 查看静态探测表、INDEX.md 与完整提示词。"
            )
        else:
            running_msg.append(
                f"Executing read-only source-mounted walkthrough "
                f"({harness_hint} / {model_hint}, {elapsed_int}s elapsed{limit_suffix}).\n",
                style=f"bold {COLOR_AMBER}",
            )
            running_msg.append(
                f"Mounted 0o400 workflow Python/Jinja2 package, MRO parents, "
                f"{len(bundle.runtime_dep_files)} runtime dependency modules, "
                f"{total_sections} unfolded cross-sections, and prompt_growth.md with read-only "
                "file tools (read/grep/find/ls). Press 2 or 3 anytime to browse static probes, "
                "INDEX.md, and prompts."
            )
        blocks.append(OverviewNoteBlock(running_msg, rail_text="  │ "))
    elif phase == "error":
        err_msg = ProseText()
        err_msg.append(
            "三支柱预检未能完成：" if zh else "Pre-flight check failed: ",
            style=f"bold {COLOR_ROSE}",
        )
        err_msg.append(cognitive_error or "Unknown error")
        retry_row = Text(no_wrap=True)
        retry_row.append_text(
            format_action_button(
                "重试 r" if zh else "Retry r",
                action="app.retry_walkthrough()",
                color=COLOR_BLUE,
            )
        )
        blocks.append(OverviewNoteBlock(Group(err_msg, retry_row), rail_text="  │ "))
    elif cognitive_result is not None:
        status = cognitive_result.overall_status
        if cognitive_result.budget_stopped:
            spent_label, cap_label = cognitive_result.format_budget_pair()
            banner = ProseText()
            if zh:
                banner.append("预检因预算上限阻断：", style=f"bold {COLOR_ROSE}")
                banner.append(
                    f"已完成 {cognitive_result.completed_rounds} 轮，预估花费 {spent_label} "
                    f"超出 {cap_label} 预算上限，未生成三支柱裁决矩阵。"
                )
            else:
                banner.append(cognitive_result.format_verdict_line(), style=f"bold {COLOR_ROSE}")
            blocks.append(OverviewNoteBlock(banner, rail_text="  │ "))
        elif status == "BLOCKED":
            blocked_labels = ", ".join(item.pillar for item in cognitive_result.blocked_pillars)
            banner = ProseText()
            if zh:
                banner.append("预检阻断 (BLOCKED，退出码 1)：", style=f"bold {COLOR_ROSE}")
                if cognitive_result.citation_errors:
                    banner.append(f"源码行号引用校验未通过 ({cognitive_result.citation_errors[0]})")
                elif blocked_labels:
                    banner.append(f"阻断支柱 {blocked_labels}")
                else:
                    banner.append("报告缺少完整的三支柱 READY/RISK/BLOCKED 裁决矩阵")
            else:
                banner.append(cognitive_result.format_verdict_line(), style=f"bold {COLOR_ROSE}")
            blocks.append(OverviewNoteBlock(banner, rail_text="  │ "))
        elif status == "RISK":
            risk_labels = ", ".join(item.pillar for item in cognitive_result.risk_pillars)
            banner = ProseText()
            if zh:
                banner.append(
                    "预检发现条件性风险 (RISK，默认退出码 3)：", style=f"bold {COLOR_AMBER}"
                )
                banner.append(
                    f"风险支柱 {risk_labels}（确认可接受后传 --allow-risk 可按退出码 0 放行）。"
                )
            else:
                banner.append(cognitive_result.format_verdict_line(), style=f"bold {COLOR_AMBER}")
            blocks.append(OverviewNoteBlock(banner, rail_text="  │ "))
        else:
            ready_banner = ProseText()
            if zh:
                ready_banner.append("预检通过 (READY，退出码 0)：", style=f"bold {COLOR_GREEN}")
                ready_banner.append("全部三项支柱均为 READY。")
            else:
                ready_banner.append(
                    cognitive_result.format_verdict_line(), style=f"bold {COLOR_GREEN}"
                )
            blocks.append(OverviewNoteBlock(ready_banner, rail_text="  │ "))

        if cognitive_result.report_path is not None:
            saved_line = ProseText()
            saved_line.append("完整报告: " if zh else "Saved report: ", style="dim")
            saved_line.append(str(cognitive_result.report_path), style=f"{COLOR_BLUE}")
            blocks.append(OverviewNoteBlock(saved_line, rail_text="  │ "))
        md = CleanMarkdown(
            cognitive_result.output or "(Empty cognitive check output)",
            code_theme=syntax_theme_for_light(light_theme),
        )
        blocks.append(MaxWidthBlock(md, max_width=PROSE_MAX_WIDTH, indent="  "))

    merged_advisories = list(
        dict.fromkeys(
            (
                *bundle.advisories,
                *(inner.advisories if inner is not None else ()),
            )
        )
    )
    if merged_advisories:
        blocks.append(Text(""))
        if zh:
            adv_title = f"静态分析提醒 ({len(merged_advisories)})"
        else:
            adv_title = f"Static Analysis Advisories ({len(merged_advisories)})"
        blocks.append(section_heading(adv_title))
        for index, adv in enumerate(merged_advisories, start=1):
            row = ProseText()
            row.append(f"{index}. ", style=f"bold {COLOR_AMBER}")
            row.append(adv)
            blocks.append(OverviewNoteBlock(row, rail_text="  │ "))

    return Group(*blocks)


def build_contracts_renderable(
    *,
    bundle: WorkflowCheckBundle,
    language: UiLanguage,
) -> Group:
    """Build Tab 2: StateGraphs, latch closure, capacity valuation, async audit, wakeups, & tools."""
    zh = language == "zh"
    blocks: list[RenderableType] = []
    inner = bundle.coupled_inner_bundle

    all_graphs: list[tuple[str, StateGraphSummary]] = [
        (bundle.workflow_name, g) for g in bundle.state_graphs
    ]
    if inner is not None:
        all_graphs.extend((f"inner:{inner.workflow_name}", g) for g in inner.state_graphs)

    if zh:
        graph_heading = "状态机拓扑与监督回合契约 (StateGraph)"
        graph_sub = f"共 {len(all_graphs)} 张状态图"
    else:
        graph_heading = "StateGraph & Supervisory Turn-Gate Topology"
        graph_sub = f"{len(all_graphs)} graphs"
    blocks.append(section_heading(graph_heading, graph_sub))

    if not all_graphs:
        empty_msg = (
            "当前工作流未声明显式 StateGraph，直接通过角色回合驱动运行。"
            if zh
            else "No declarative StateGraph declared on this workflow; driven directly by role turn loops."
        )
        blocks.append(OverviewNoteBlock(ProseText(empty_msg, style="dim"), rail_text="  │ "))
    else:
        for scope_label, graph in all_graphs:
            blocks.append(Text(""))
            title_line = ProseText()
            title_line.append(f"  [{scope_label}] {graph.graph_name}", style=f"bold {COLOR_BLUE}")
            title_line.append("   角色: " if zh else "   role: ", style="dim")
            title_line.append(graph.role_name, style=f"bold {COLOR_SKY}")
            if graph.is_companion:
                title_line.append(
                    " (伴随监督组件)" if zh else " (companion sidecar)",
                    style=COLOR_LAVENDER,
                )
            origins = ", ".join(graph.reset_origins) if graph.reset_origins else "entry"
            title_line.append("   重置锚点: " if zh else "   reset_origins: ", style="dim")
            title_line.append(origins, style=COLOR_GREEN)
            blocks.append(title_line)

            for step in graph.steps:
                step_header = Text(no_wrap=True)
                origin_mark = "● " if step.is_reset_origin else "○ "
                origin_style = f"bold {COLOR_GREEN}" if step.is_reset_origin else "dim"
                step_header.append(origin_mark, style=origin_style)
                step_header.append(step.state, style="bold")
                if step.template:
                    step_header.append(f"  ({step.template})  ", style="dim")
                    escaped_state = step.state.replace("'", "\\'")
                    step_header.append_text(
                        format_action_button(
                            "查看提示词" if zh else "View prompt",
                            action=f"app.jump_template('{escaped_state}')",
                            color=COLOR_SKY,
                        )
                    )

                exits_line = ProseText()
                exits_line.append("出口工具: " if zh else "Exit tools: ", style="dim")
                exits_line.append(
                    ", ".join(step.exit_tools) if step.exit_tools else "none",
                    style=f"bold {COLOR_AMBER}",
                )
                exits_line.append("   合法下游: " if zh else "   Allowed next: ", style="dim")
                exits_line.append(
                    ", ".join(step.allowed_next) if step.allowed_next else "terminal",
                    style=COLOR_GREEN,
                )
                purpose_line = ProseText(step.purpose, style="dim")
                blocks.append(
                    OverviewNoteBlock(
                        Group(step_header, exits_line, purpose_line),
                        max_width=PROSE_MAX_WIDTH + 16,
                        rail_text="    │ ",
                    )
                )

    # Layer-1 Probe Table 1: Capacity Boundary Valuations
    all_caps = [
        *bundle.capacity_profiles,
        *(inner.capacity_profiles if inner is not None else ()),
    ]
    if all_caps:
        blocks.append(Text(""))
        blocks.append(
            section_heading(
                "并发槽位容量函数边界求值表"
                if zh
                else "Concurrency Slot-Capacity Boundary Valuation",
                f"{len(all_caps)} functions",
            )
        )
        for cap in all_caps:
            cap_rows: list[RenderableType] = []
            hdr = ProseText()
            hdr.append(cap.function_name, style=f"bold {COLOR_BLUE}")
            hdr.append(f"  @ {cap.source_location}", style="dim")
            cap_rows.append(hdr)
            for row in cap.rows:
                r_line = ProseText()
                badge_color = (
                    COLOR_GREEN
                    if row.finding_kind == "nominal"
                    else (
                        COLOR_ROSE if row.finding_kind == "mid_run_peer_collapse" else COLOR_AMBER
                    )
                )
                r_line.append(f"{row.scenario}: ", style="bold")
                r_line.append(f"active_slots={row.active_slots} ", style=f"bold {badge_color}")
                r_line.append(f"[{row.finding_kind}] ", style=badge_color)
                r_line.append(f"({row.inputs_repr}) — {row.detail}", style="dim")
                cap_rows.append(r_line)
            blocks.append(
                OverviewNoteBlock(
                    Group(*cap_rows),
                    max_width=PROSE_MAX_WIDTH + 16,
                    rail_text="    │ ",
                )
            )

    # Layer-1 Probe Table 2: State-Latch Closure Matrix
    all_latches = [
        *bundle.latch_findings,
        *(inner.latch_findings if inner is not None else ()),
    ]
    if all_latches:
        blocks.append(Text(""))
        blocks.append(
            section_heading(
                "状态门闩读写闭合矩阵" if zh else "State-Latch Read/Write Closure Matrix",
                f"{len(all_latches)} latches",
            )
        )
        for lf in all_latches:
            lf_color = (
                COLOR_ROSE
                if lf.status in ("dead_unwritten_guard", "guarded_step_write_gap")
                else (COLOR_AMBER if lf.status == "write_only" else COLOR_GREEN)
            )
            lf_line = ProseText()
            lf_line.append(f"{lf.owner_name}.{lf.field_name}", style=f"bold {COLOR_BLUE}")
            lf_line.append(f"  [{lf.status}]  ", style=f"bold {lf_color}")
            lf_line.append(
                f"reads={len(lf.read_locations)}, writes={len(lf.write_locations)} — {lf.detail}",
                style="dim",
            )
            blocks.append(
                OverviewNoteBlock(
                    lf_line,
                    max_width=PROSE_MAX_WIDTH + 16,
                    rail_text="    │ ",
                )
            )

    # Layer-1 Probe Table 3: Async Event-Loop Blocking Call-Graph Audit
    all_async_chains = [
        *bundle.async_blocking_chains,
        *(inner.async_blocking_chains if inner is not None else ()),
    ]
    blocks.append(Text(""))
    blocks.append(
        section_heading(
            "异步事件循环阻塞调用图核验" if zh else "Async Event-Loop Blocking Call-Graph Audit",
            f"{len(all_async_chains)} chains",
        )
    )
    if not all_async_chains:
        clean_async = ProseText(
            "所有 async def 路径均无未卸载的同步子进程或阻塞 I/O。"
            if zh
            else "Zero unoffloaded synchronous subprocesses or blocking I/O on async paths.",
            style=COLOR_GREEN,
        )
        blocks.append(OverviewNoteBlock(clean_async, rail_text="    │ "))
    else:
        for ch in all_async_chains[:16]:
            ch_color = COLOR_ROSE if ch.severity == "violation" else COLOR_AMBER
            ch_line = ProseText()
            loop_tag = " [O(N) loop]" if ch.loop_amplified else ""
            ch_line.append(f"[{ch.severity.upper()}{loop_tag}] ", style=f"bold {ch_color}")
            ch_line.append(" -> ".join(ch.call_chain))
            blocks.append(
                OverviewNoteBlock(
                    ch_line,
                    max_width=PROSE_MAX_WIDTH + 16,
                    rail_text="    │ ",
                )
            )

    # Role Continuity & Multi-Controller Wakeup Matrix
    if bundle.role_lifecycles or bundle.wakeup_subscriptions:
        blocks.append(Text(""))
        if zh:
            ir_heading = "角色会话连续性与多控制器唤醒矩阵"
            ir_sub = (
                f"{len(bundle.role_lifecycles)} 角色  {len(bundle.wakeup_subscriptions)} 唤醒触发源"
            )
        else:
            ir_heading = "Role Conversation Continuity & Multi-Controller Wakeup Matrix"
            ir_sub = (
                f"{len(bundle.role_lifecycles)} roles  "
                f"{len(bundle.wakeup_subscriptions)} wakeup triggers"
            )
        blocks.append(section_heading(ir_heading, ir_sub))

        subs_by_ctrl: dict[str, list[Any]] = {}
        for sub in bundle.wakeup_subscriptions:
            subs_by_ctrl.setdefault(sub.controller_id, []).append(sub)

        for lc in bundle.role_lifecycles:
            hdr = ProseText()
            hdr.append(lc.controller_id, style=f"bold {COLOR_BLUE}")
            hdr.append("   会话策略: " if zh else "   continuity: ", style="dim")
            cont_color = (
                COLOR_ROSE
                if lc.continuity_kind == "unconditional_per_turn_reset"
                else (
                    COLOR_SKY if lc.continuity_kind == "per_invocation_blind_reset" else COLOR_GREEN
                )
            )
            hdr.append(lc.continuity_kind, style=f"bold {cont_color}")
            hdr.append(f"   ({lc.concurrency_driver})", style="dim")

            detail_rows: list[RenderableType] = [hdr]
            if lc.reset_call_sites or lc.rotation_call_sites:
                sites_row = ProseText()
                if lc.reset_call_sites:
                    sites_row.append("reset_conversation: ", style="dim")
                    sites_row.append(", ".join(lc.reset_call_sites), style=COLOR_AMBER)
                    sites_row.append("   ")
                if lc.rotation_call_sites:
                    sites_row.append("watermark_rotation: ", style="dim")
                    sites_row.append(", ".join(lc.rotation_call_sites), style=COLOR_GREEN)
                detail_rows.append(sites_row)

            for cad in lc.cadence_parameters:
                cad_row = ProseText()
                cad_row.append("cadence ", style="dim")
                cad_row.append(f"{cad.owner_model}.{cad.field_name}", style=f"bold {COLOR_SKY}")
                cad_row.append(f" = {cad.default_repr}", style=COLOR_AMBER)
                if cad.constraints_repr:
                    cad_row.append(f" ({cad.constraints_repr})", style="dim")
                cad_row.append(f" @ {cad.source_location}", style="dim")
                detail_rows.append(cad_row)

            for sub in subs_by_ctrl.get(lc.controller_id, ()):
                sub_row = ProseText()
                sub_row.append(f"wake[{sub.signal_family}] ", style=COLOR_LAVENDER)
                sub_row.append(sub.signal_detail)
                sub_row.append(f" | {sub.effective_gate_expr} @ {sub.source_location}", style="dim")
                detail_rows.append(sub_row)

            blocks.append(
                OverviewNoteBlock(
                    Group(*detail_rows),
                    max_width=PROSE_MAX_WIDTH + 16,
                    rail_text="    │ ",
                )
            )

    blocks.append(Text(""))
    if zh:
        tools_heading = "各角色 FastMCP 工具签名与必填契约"
        tools_sub = "* 表示必填参数"
    else:
        tools_heading = "Live Role FastMCP Tool Signatures & Required Schemas"
        tools_sub = "* marks required parameters"
    blocks.append(section_heading(tools_heading, tools_sub))

    _append_role_tool_blocks(blocks, bundle.workflow_name, bundle.mcp_schemas, zh=zh)
    if inner is not None:
        _append_role_tool_blocks(
            blocks,
            f"inner:{inner.workflow_name}",
            inner.mcp_schemas,
            zh=zh,
        )

    return Group(*blocks)


def _append_role_tool_blocks(
    blocks: list[RenderableType],
    scope_label: str,
    mcp_schemas: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    zh: bool,
) -> None:
    """Append per-role FastMCP tool signature cards for `scope_label`."""
    for role_name, tools_map in mcp_schemas.items():
        blocks.append(Text(""))
        role_header = Text()
        role_header.append(f"  [{scope_label}] {role_name}", style=f"bold {COLOR_BLUE}")
        count_tag = f"  ({len(tools_map)} 个工具)" if zh else f"  ({len(tools_map)} tools)"
        role_header.append(count_tag, style="dim")
        blocks.append(role_header)

        for tool_name, tool_meta in sorted(tools_map.items()):
            required_set = set(tool_meta.get("required", ()))
            sig = ProseText()
            sig.append(tool_name, style=f"bold {COLOR_SKY}")
            sig.append("(")
            props = list(tool_meta.get("properties", ()))
            for idx, prop in enumerate(props):
                if idx > 0:
                    sig.append(", ", style="dim")
                if prop in required_set:
                    sig.append(f"{prop}*", style=f"bold {COLOR_AMBER}")
                else:
                    sig.append(prop)
            sig.append(")")
            desc = str(tool_meta.get("description") or "").strip()
            item_group: RenderableType = Group(sig, ProseText(desc, style="dim")) if desc else sig
            blocks.append(
                OverviewNoteBlock(
                    item_group,
                    max_width=PROSE_MAX_WIDTH + 16,
                    rail_text="    │ ",
                )
            )


def build_sections_renderables(
    *,
    entries: Sequence[CheckInspectorEntry],
    selected_index: int,
    language: UiLanguage,
    light_theme: bool,
    terminal_width: int,
) -> tuple[RenderableType, RenderableType, RenderableType]:
    """Build `(narrow_selector, catalog_renderable, reader_renderable)` for Tab 3."""
    if not entries:
        empty = Text("No rendered cross-sections available.", style="dim")
        return empty, empty, empty

    zh = language == "zh"
    current = entries[selected_index]

    narrow_line1 = Text(no_wrap=True)
    narrow_line1.append_text(
        format_action_button(
            "上 p" if zh else "Prev p",
            action="app.step_entry(-1)",
            color=COLOR_BLUE,
        )
    )
    narrow_line1.append(f" {selected_index + 1}/{len(entries)} ", style="dim")
    narrow_title = shorten_path_middle(
        current.catalog_label,
        max(20, (terminal_width or 90) - 32),
    )
    narrow_line1.append(narrow_title, style=f"bold {COLOR_SKY}")
    narrow_line1.append(" ")
    narrow_line1.append_text(
        format_action_button(
            "下 n" if zh else "Next n",
            action="app.step_entry(1)",
            color=COLOR_BLUE,
        )
    )
    narrow_line2 = Text(no_wrap=True)
    narrow_stats = (
        f"{current.line_count} 行  {current.byte_size:,} B  (100% 未折叠)"
        if zh
        else f"{current.line_count} lines  {current.byte_size:,} B  (100% unfolded)"
    )
    narrow_line2.append(narrow_stats, style="dim")
    narrow_selector = Group(narrow_line1, narrow_line2)

    catalog_lines: list[RenderableType] = []
    prompt_count = sum(1 for item in entries if item.kind == "prompt")
    inner_prompt_count = sum(1 for item in entries if item.kind == "inner_prompt")
    doc_count = sum(1 for item in entries if item.kind in ("task", "reference"))
    seen_groups: set[str] = set()

    for idx, item in enumerate(entries):
        if item.kind == "prompt":
            group_key = "prompt"
        elif item.kind == "inner_prompt":
            group_key = "inner_prompt"
        else:
            group_key = "context"

        if group_key not in seen_groups:
            if seen_groups:
                catalog_lines.append(Text(""))
            seen_groups.add(group_key)
            if group_key == "prompt":
                heading_text = (
                    f"导航索引与提示词截面 ({prompt_count})"
                    if zh
                    else f"INDEX & Rendered Prompts ({prompt_count})"
                )
            elif group_key == "inner_prompt":
                heading_text = (
                    f"耦合内层提示词截面 ({inner_prompt_count})"
                    if zh
                    else f"Coupled Inner Prompts ({inner_prompt_count})"
                )
            else:
                heading_text = (
                    f"任务书、引用脚本与知识库 ({doc_count})"
                    if zh
                    else f"Task, Shared & Knowledge Files ({doc_count})"
                )
            hdr = Text()
            hdr.append("▍ ", style=f"bold {COLOR_BLUE}")
            hdr.append(heading_text, style="bold")
            catalog_lines.append(hdr)

        is_selected = idx == selected_index
        row = Text(no_wrap=True)
        marker = "▸ " if is_selected else "  "
        row.append(marker, style=f"bold {COLOR_BLUE}" if is_selected else "dim")
        short_title = shorten_path_middle(item.catalog_label, 37)
        row.append(short_title, style=f"bold {COLOR_BLUE}" if is_selected else "")
        catalog_lines.append(apply_click_meta(row, f"app.select_entry({idx})"))

    if zh:
        kind_badge = {
            "prompt": "导航索引或未折叠提示词全文",
            "inner_prompt": "耦合内层未折叠提示词全文",
            "task": "任务规格全文",
            "reference": "引用会话 shared/ 或 knowledge_base/ 文件全文",
        }[current.kind]
        stats_sub = f"{kind_badge}  |  {current.line_count} 行  {current.byte_size:,} B"
    else:
        kind_badge = {
            "prompt": "Navigation Index or Unfolded Prompt Cross-Section",
            "inner_prompt": "Coupled Inner Unfolded Prompt Cross-Section",
            "task": "Task Specification",
            "reference": "Referenced Session shared/ or knowledge_base/ File",
        }[current.kind]
        stats_sub = f"{kind_badge}  |  {current.line_count} lines  {current.byte_size:,} B"

    reader_blocks: list[RenderableType] = [section_heading(current.title, stats_sub)]
    if current.path is not None:
        path_line = Text()
        path_line.append("  路径: " if zh else "  Path: ", style="dim")
        path_line.append(str(current.path), style=COLOR_SKY)
        reader_blocks.append(path_line)
    reader_blocks.append(Text(""))
    reader_blocks.append(
        Syntax(
            current.content,
            current.lexer,
            theme=syntax_theme_for_light(light_theme),
            line_numbers=(current.kind not in ("prompt", "inner_prompt")),
            word_wrap=True,
            background_color="default",
        )
    )
    return narrow_selector, Group(*catalog_lines), Group(*reader_blocks)
