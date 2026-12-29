# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""View-model indexing, disjoint DOM IDs, and masthead/context chrome for `forersi check`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from rich.console import Group
from rich.style import Style
from rich.text import Text

from forersi.agent_runtimes.usage.summary import format_token_count, format_usd
from forersi.config import Config, UiLanguage
from forersi.ui.tui.work_progress.panels.detail_widgets import (
    display_cell_len,
    format_action_button,
)
from forersi.workflow_runtimes.workflow_check import (
    WorkflowCheckBundle,
    WorkflowCognitiveCheckResult,
)

from ..work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_LAVENDER,
    COLOR_ROSE,
    COLOR_SKY,
)

__all__ = [
    "TAB_DOM_IDS",
    "VIEW_PANE_DOM_IDS",
    "WIDE_CATALOG_MIN_COLUMNS",
    "CheckEntryGroup",
    "CheckInspectorEntry",
    "CheckTabKey",
    "WalkthroughPhase",
    "apply_click_meta",
    "build_context_banner",
    "build_inspector_entries",
    "build_masthead_badges",
    "combined_tool_count",
    "extract_bracket_section_hint",
    "find_entry_index_for_target",
    "format_tab_label",
    "lexer_for_suffix",
    "short_harness_badge",
    "shorten_path_middle",
]

type CheckTabKey = Literal["walkthrough", "contracts", "sections"]
type WalkthroughPhase = Literal["skipped_violations", "running", "completed", "error"]
type CheckEntryGroup = Literal["prompt", "inner_prompt", "context"]

WIDE_CATALOG_MIN_COLUMNS = 112

TAB_DOM_IDS: dict[CheckTabKey, str] = {
    "walkthrough": "nav-tab-walkthrough",
    "contracts": "nav-tab-contracts",
    "sections": "nav-tab-sections",
}
VIEW_PANE_DOM_IDS: dict[CheckTabKey, str] = {
    "walkthrough": "pane-walkthrough",
    "contracts": "pane-contracts",
    "sections": "pane-sections",
}


@dataclass(frozen=True, slots=True)
class CheckInspectorEntry:
    """One 100% untruncated rendered prompt section, oversight telemetry view, or task/ref file."""

    kind: Literal["prompt", "inner_prompt", "task", "reference"]
    title: str
    catalog_label: str
    subtitle: str
    content: str
    lexer: str
    line_count: int
    byte_size: int
    path: Path | None = None


# ------------------------------------------------------------------
# Pure view-model indexing and tab label resolution
# ------------------------------------------------------------------


def combined_tool_count(bundle: WorkflowCheckBundle) -> int:
    """Return total FastMCP tools verified across primary and coupled inner workflows."""
    inner_tools = (
        bundle.coupled_inner_bundle.mcp_tools_checked
        if bundle.coupled_inner_bundle is not None
        else 0
    )
    return bundle.mcp_tools_checked + inner_tools


def compact_section_catalog_label(title: str) -> str:
    """Shorten verbose cross-section titles cleanly for the 42-column Tab 3 catalog."""
    compact = title.replace(" [menu_mode=true]", " [menu]")
    return compact.replace("Reference Telemetry Snapshot", "Ref Telemetry")


def build_inspector_entries(bundle: WorkflowCheckBundle) -> tuple[CheckInspectorEntry, ...]:
    """Assemble ordered Tab 3 entries across navigation index, growth profile, prompts, and files."""
    entries: list[CheckInspectorEntry] = []
    if bundle.navigation_index_markdown:
        nav_md = bundle.navigation_index_markdown
        entries.append(
            CheckInspectorEntry(
                kind="prompt",
                title="Navigation :: INDEX.md",
                catalog_label="INDEX.md (Source Map)",
                subtitle=f"Read-only mount navigation index ({bundle.workflow_name})",
                content=nav_md,
                lexer="markdown",
                line_count=len(nav_md.splitlines()) or 1,
                byte_size=len(nav_md.encode("utf-8", errors="replace")),
            )
        )
    if bundle.prompt_growth_markdown:
        growth_md = bundle.prompt_growth_markdown
        entries.append(
            CheckInspectorEntry(
                kind="prompt",
                title="Prompt Profile :: Rendered Prompt Bytes",
                catalog_label="prompt_growth.md (Prompt Bytes)",
                subtitle=f"Rendered prompt byte profile ({bundle.workflow_name})",
                content=growth_md,
                lexer="markdown",
                line_count=len(growth_md.splitlines()) or 1,
                byte_size=len(growth_md.encode("utf-8", errors="replace")),
            )
        )
    for sec in bundle.cross_sections:
        title = f"{sec.role_name} :: {sec.template_name} [{sec.variant_label}]"
        body = sec.rendered_text
        byte_size = len(body.encode("utf-8", errors="replace"))
        line_count = len(body.splitlines()) or 1
        entries.append(
            CheckInspectorEntry(
                kind="prompt",
                title=title,
                catalog_label=compact_section_catalog_label(title),
                subtitle=f"Rendered prompt ({bundle.workflow_name})",
                content=body,
                lexer="markdown",
                line_count=line_count,
                byte_size=byte_size,
            )
        )

    inner = bundle.coupled_inner_bundle
    if inner is not None:
        for sec in inner.cross_sections:
            inner_title = f"{sec.role_name} :: {sec.template_name} [{sec.variant_label}]"
            inner_body = sec.rendered_text
            byte_size = len(inner_body.encode("utf-8", errors="replace"))
            line_count = len(inner_body.splitlines()) or 1
            entries.append(
                CheckInspectorEntry(
                    kind="inner_prompt",
                    title=f"[Inner {inner.workflow_name}] {inner_title}",
                    catalog_label=f"[inner] {compact_section_catalog_label(inner_title)}",
                    subtitle=f"Coupled inner prompt ({inner.workflow_name})",
                    content=inner_body,
                    lexer="markdown",
                    line_count=line_count,
                    byte_size=byte_size,
                )
            )

    ref_prefixes = {
        doc.title.split(" :: ", 1)[0]
        for doc in bundle.context_documents
        if doc.category == "reference" and " :: " in doc.title
    }
    multi_ref = len(ref_prefixes) > 1

    for doc in bundle.context_documents:
        lexer = lexer_for_suffix(doc.path.suffix.lower())
        kind: Literal["task", "reference"] = "task" if doc.category == "task" else "reference"
        if kind == "task":
            catalog_label = f"task/{doc.path.name}"
        elif " :: " in doc.title:
            lhs, rhs = doc.title.split(" :: ", 1)
            ref_tag = lhs.removeprefix("Ref (").removesuffix(")")
            catalog_label = f"{ref_tag}/{rhs}" if multi_ref else rhs
        else:
            catalog_label = doc.title
        entries.append(
            CheckInspectorEntry(
                kind=kind,
                title=doc.title,
                catalog_label=catalog_label,
                subtitle=str(doc.path),
                content=doc.content,
                lexer=lexer,
                line_count=doc.line_count or 1,
                byte_size=doc.byte_size,
                path=doc.path,
            )
        )
    return tuple(entries)


def find_entry_index_for_target(
    entries: Sequence[CheckInspectorEntry],
    template_or_state: str,
) -> int | None:
    """Locate the Tab 3 entry matching a `StateGraph` state or template hint, or `None`."""
    needle = template_or_state.strip().lower()
    if not needle:
        return None
    stem = Path(needle).stem.lower()
    for idx, entry in enumerate(entries):
        haystack = f"{entry.title} {entry.subtitle}".lower()
        if needle in haystack or (stem and stem in haystack):
            return idx
    return None


def format_tab_label(
    tab_key: CheckTabKey,
    *,
    language: UiLanguage,
    compact: bool,
    tool_count: int,
    entry_count: int,
) -> str:
    """Return localized masthead tab label sized cleanly for wide or compact viewports."""
    zh = language == "zh"
    if compact and zh:
        return {
            "walkthrough": "1 走查",
            "contracts": f"2 契约 ({tool_count})",
            "sections": f"3 截面 ({entry_count})",
        }[tab_key]
    if compact:
        return {
            "walkthrough": "1 Gate",
            "contracts": f"2 Graph ({tool_count})",
            "sections": f"3 Prompts ({entry_count})",
        }[tab_key]
    if zh:
        return {
            "walkthrough": "1 认知走查",
            "contracts": f"2 状态与工具 ({tool_count})",
            "sections": f"3 提示词与文件 ({entry_count})",
        }[tab_key]
    return {
        "walkthrough": "1 Walkthrough",
        "contracts": f"2 State & Tools ({tool_count})",
        "sections": f"3 Prompts & Files ({entry_count})",
    }[tab_key]


# ------------------------------------------------------------------
# Top masthead status/cost pills and workflow context banner
# ------------------------------------------------------------------


def build_masthead_badges(
    *,
    bundle: WorkflowCheckBundle,
    config: Config,
    phase: WalkthroughPhase,
    elapsed_seconds: float,
    cognitive_result: WorkflowCognitiveCheckResult | None,
    language: UiLanguage,
    compact: bool,
) -> tuple[Text, Text]:
    """Build `(status_text, cost_and_actions_text)` for the top masthead bar."""
    zh = language == "zh"
    status_text = Text(no_wrap=True)
    if phase == "skipped_violations":
        count = len(bundle.violations)
        if compact:
            label = f"未通过({count})" if zh else f"Failed({count})"
        else:
            label = f"静态未通过 ({count})" if zh else f"Static failed ({count})"
        status_text.append(label, style=f"bold {COLOR_ROSE}")
    elif phase == "running":
        secs_int = int(max(0.0, elapsed_seconds))
        if compact:
            label = f"预检 {secs_int}s" if zh else f"Run {secs_int}s"
        else:
            label = f"三支柱预检 {secs_int}s" if zh else f"3-pillar check {secs_int}s"
        status_text.append(label, style=f"bold {COLOR_AMBER}")
    elif phase == "completed" and cognitive_result is not None:
        secs = cognitive_result.elapsed_seconds or max(0.0, elapsed_seconds)
        if cognitive_result.budget_stopped:
            rounds = cognitive_result.completed_rounds
            if compact:
                label = f"超预算({rounds}轮)" if zh else f"Budget({rounds}r)"
            elif zh:
                label = f"超预算阻断 ({rounds} 轮)"
            else:
                label = f"BLOCKED budget ({rounds}r) {secs:.1f}s"
            status_text.append(label, style=f"bold {COLOR_ROSE}")
        elif cognitive_result.overall_status == "BLOCKED":
            blocked_count = len(cognitive_result.blocked_pillars)
            if compact:
                label = f"阻断({blocked_count})" if zh else f"BLOCKED({blocked_count})"
            elif zh:
                label = f"BLOCKED ({blocked_count} 项阻断) {secs:.1f}s"
            else:
                label = f"BLOCKED ({blocked_count}) {secs:.1f}s"
            status_text.append(label, style=f"bold {COLOR_ROSE}")
        elif cognitive_result.overall_status == "RISK":
            risk_count = len(cognitive_result.risk_pillars)
            if compact:
                label = f"风险({risk_count})" if zh else f"RISK({risk_count})"
            elif zh:
                label = f"RISK ({risk_count} 项风险) {secs:.1f}s"
            else:
                label = f"RISK ({risk_count}) {secs:.1f}s"
            status_text.append(label, style=f"bold {COLOR_AMBER}")
        else:
            status_text.append(f"READY {secs:.1f}s", style=f"bold {COLOR_GREEN}")
    else:
        label = "异常" if zh else "Error"
        status_text.append(label, style=f"bold {COLOR_ROSE}")

    cost_text = Text(no_wrap=True)
    if cognitive_result is not None:
        short_h = short_harness_badge(cognitive_result.harness)
        model_tag = f"{short_h}/{cognitive_result.model}" if cognitive_result.model else short_h
        if not compact:
            cost_text.append(f"{model_tag}  ", style=f"bold {COLOR_SKY}")
            cost_text.append(
                f"{format_token_count(cognitive_result.input_tokens)} in / "
                f"{format_token_count(cognitive_result.output_tokens)} out  ",
                style="dim",
            )
        else:
            cost_text.append(
                f"{format_token_count(cognitive_result.input_tokens)}/"
                f"{format_token_count(cognitive_result.output_tokens)} ",
                style="dim",
            )
        cost_text.append(
            format_usd(cognitive_result.cost_usd, partial=not cognitive_result.is_priced),
            style=f"bold {COLOR_GREEN}",
        )
    else:
        target_harness = short_harness_badge(config.workflow.harness or "auto")
        target_model = config.workflow.entry_model
        target_label = f"{target_harness}/{target_model}" if target_model else target_harness
        if not compact:
            cost_text.append(f"{target_label}  ", style="dim")
            cost_text.append("0 tok  $0.00", style="dim")
        else:
            cost_text.append("$0.00", style="dim")

    cost_text.append(" " if compact else "  ")
    cost_text.append_text(
        format_action_button(
            "EN" if zh else "中文",
            action="app.toggle_language()",
            color=COLOR_BLUE,
        )
    )
    cost_text.append(" ")
    if compact:
        quit_label = "q"
    elif zh:
        quit_label = "退出 q"
    else:
        quit_label = "Quit q"
    cost_text.append_text(
        format_action_button(
            quit_label,
            action="app.quit_inspector()",
            color=COLOR_LAVENDER,
        )
    )
    return status_text, cost_text


def build_context_banner(
    *,
    bundle: WorkflowCheckBundle,
    config: Config,
    reference_directories: Sequence[Path],
    language: UiLanguage,
    compact: bool,
    terminal_width: int,
) -> Group:
    """Build the two-line workflow package, coupled inner layer, task, and reference banner."""
    zh = language == "zh"
    max_cols = max(50, (terminal_width or 144) - 6)
    wf_prefix = "工作流 " if zh else "Workflow "
    inner = bundle.coupled_inner_bundle

    coupled_prefix = ""
    coupled_str = ""
    if inner is not None:
        coupled_prefix = "  + 内层 " if zh else "  + Inner "
        if inner.companion_workflows and not compact:
            coupled_str = f"{inner.workflow_name} ({', '.join(inner.companion_workflows)})"
        else:
            coupled_str = inner.workflow_name
    elif bundle.companion_workflows and not compact:
        coupled_prefix = "  |  伴随监督 " if zh else "  |  Companions "
        coupled_str = ", ".join(bundle.companion_workflows)

    reserved_line1 = (
        display_cell_len(wf_prefix)
        + display_cell_len(bundle.workflow_name)
        + 2
        + display_cell_len(coupled_prefix)
        + display_cell_len(coupled_str)
    )
    raw_pkg = str(bundle.package_dir) if bundle.package_dir is not None else bundle.workflow_spec
    pkg_budget = max(0, max_cols - reserved_line1)
    pkg_display = shorten_path_middle(raw_pkg, pkg_budget) if pkg_budget >= 18 else ""

    line1 = Text(no_wrap=True)
    line1.append(wf_prefix, style="dim")
    line1.append(bundle.workflow_name, style=f"bold {COLOR_BLUE}")
    if coupled_str:
        line1.append(coupled_prefix, style="dim")
        line1.append(coupled_str, style=f"bold {COLOR_SKY}")
    if pkg_display:
        line1.append(f"  {pkg_display}", style="dim")

    if config.workflow.task is not None:
        raw_task_name = config.workflow.task.name
    elif zh:
        raw_task_name = "(默认探针任务)"
    else:
        raw_task_name = "(default probe task)"
    task_label = shorten_path_middle(raw_task_name, 26 if compact else 42)

    ref_docs_count = sum(1 for doc in bundle.context_documents if doc.category == "reference")
    if reference_directories:
        ref_names = ", ".join(path.name for path in reference_directories)
        short_refs = shorten_path_middle(ref_names, 18 if compact else 32)
        if zh:
            ref_summary = f"{short_refs} ({ref_docs_count} 文件)"
        else:
            ref_summary = f"{short_refs} ({ref_docs_count} files)"
    else:
        ref_summary = "无" if zh else "none"

    line2 = Text(no_wrap=True)
    line2.append("任务 " if zh else "Task ", style="dim")
    line2.append(task_label, style="bold")
    line2.append("  |  引用 " if zh else "  |  Reference ", style="dim")
    line2.append(ref_summary, style=COLOR_SKY if reference_directories else "dim")
    if not compact:
        if zh:
            hint = "  |  1/2/3 切页  j/k 翻阅  L 中英  q 退出"
        else:
            hint = "  |  1/2/3 views  j/k step  L lang  q quit"
        if display_cell_len(line2.plain) + display_cell_len(hint) <= max_cols:
            line2.append(hint, style="dim")

    return Group(line1, line2)


# ------------------------------------------------------------------
# Pure text formatting helpers
# ------------------------------------------------------------------


def short_harness_badge(harness: str) -> str:
    """Normalize verbose runtime identifiers (`antigravity`) to compact CLI badges (`agy`)."""
    cleaned = harness.strip().lower()
    if cleaned == "antigravity":
        return "agy"
    if cleaned == "claude_code":
        return "claude"
    return harness.strip()


def lexer_for_suffix(suffix: str) -> str:
    """Map file extension to a Rich/Pygments lexer name."""
    return {
        ".c": "c",
        ".cc": "cpp",
        ".cpp": "cpp",
        ".cu": "cpp",
        ".h": "c",
        ".hpp": "cpp",
        ".j2": "jinja2",
        ".json": "json",
        ".md": "markdown",
        ".py": "python",
        ".rs": "rust",
        ".sh": "bash",
        ".sql": "sql",
        ".toml": "toml",
        ".yaml": "yaml",
        ".yml": "yaml",
    }.get(suffix, "text")


def apply_click_meta(text: Text, action: str) -> Text:
    """Attach `@click` metadata across the full span of `text`."""
    clickable = text.copy()
    clickable.stylize(Style(meta={"@click": action}), 0, len(clickable))
    return clickable


def shorten_path_middle(path_text: str, max_cells: int) -> str:
    """Shorten a long filesystem path from the middle while keeping root and leaf directory."""
    if display_cell_len(path_text) <= max_cells or max_cells < 16:
        return path_text
    tail_budget = max(10, (max_cells * 2) // 3)
    head_budget = max(4, max_cells - tail_budget - 1)
    return f"{path_text[:head_budget]}…{path_text[-tail_budget:]}"


def extract_bracket_section_hint(violation_text: str) -> str:
    """Extract a cross-section or template name from `[workflow::target]` violation prefixes."""
    if not violation_text.startswith("[") or "]" not in violation_text:
        return ""
    header = violation_text[1 : violation_text.index("]")]
    if "::" not in header:
        return ""
    rhs = header.split("::", 1)[1].strip()
    if rhs in ("hygiene", "wakeup-overlap"):
        return ""
    if rhs.startswith("AST(") and rhs.endswith(")"):
        return rhs[4:-1]
    return rhs
