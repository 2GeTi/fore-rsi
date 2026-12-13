# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-wide `Cost & usage` tab renderer for `ProgressDetails` (`Work progress` TUI)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text

from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    TokenUsage,
    format_model_rate,
    format_token_count,
    format_usd,
    resolve_model_pricing,
    session_overhead_usage,
)
from forersi.reporting import BASELINE_ID
from forersi.workflow_runtimes.exploration_pool import format_seconds

from .detail_widgets import (
    PROSE_MAX_WIDTH,
    TABLE_MAX_WIDTH,
    DisclosureBody,
    MaxWidthBlock,
)
from .i18n import COLOR_AMBER, COLOR_BLUE, COLOR_GREEN, localize_role_noun

if TYPE_CHECKING:
    from .details import ProgressDetails

__all__ = ["build_usage_table", "render_cost_view"]


def render_cost_view(details: ProgressDetails, summary: SessionUsageSummary) -> RenderableType:
    """Render a clean KPI strip, 6-column role/model tables, and collapsible member drill-down."""
    app = details.app
    budgets = app.task_budgets
    if summary.is_empty and not budgets.has_any:
        return Text(app.tr("No token or experiment usage recorded yet"), style="dim")

    parts: list[RenderableType] = []
    tot = summary.total

    # Section 1: Clean, breathable KPI strip without nested parenthetical token noise.
    kpi = Text()
    if (
        tot.total_tokens > 0
        or budgets.cost_budget is not None
        or budgets.token_budget is not None
    ):
        kpi.append(f"{app.tr('Estimated cost')}  ", style="dim")
        if tot.has_cost or budgets.cost_budget is not None:
            kpi.append(
                format_usd(tot.cost_usd, partial=bool(summary.unpriced_models)),
                style=f"bold {COLOR_GREEN}",
            )
            if budgets.cost_budget is not None:
                kpi.append(f" / {format_usd(budgets.cost_budget)}", style="dim")
        else:
            kpi.append(app.tr("Unpriced"), style=f"bold {COLOR_AMBER}")

        kpi.append(f"      {app.tr('Total tokens')}  ", style="dim")
        kpi.append(format_token_count(tot.total_tokens), style="bold")
        if budgets.token_budget is not None:
            kpi.append(f" / {format_token_count(budgets.token_budget)}", style="dim")
        if tot.turns > 0:
            kpi.append(
                " · " + app.tr("{turns} calls").format(turns=f"{tot.turns:,}"),
                style="dim",
            )

        if tot.cache_hit_rate is not None:
            pct = tot.cache_hit_rate * 100.0
            hit_style = (
                f"bold {COLOR_GREEN}"
                if pct >= 50.0
                else (COLOR_AMBER if pct >= 20.0 else "dim")
            )
            kpi.append(f"      {app.tr('Cache hit')}  ", style="dim")
            kpi.append(f"{pct:.0f}%", style=hit_style)

    if (summary.active_seconds and summary.active_seconds >= 1.0) or budgets.time_budget is not None:
        if kpi:
            kpi.append("      ")
        kpi.append(f"{app.tr('Active runtime')}  ", style="dim")
        kpi.append(format_seconds(round(summary.active_seconds or 0.0)))
        if budgets.time_budget is not None:
            kpi.append(f" / {format_seconds(round(budgets.time_budget))}", style="dim")

    if summary.experiment_seconds > 0:
        if kpi:
            kpi.append("      ")
        kpi.append(f"{app.tr('Experiment compute')}  ", style="dim")
        wall_str = format_seconds(summary.experiment_seconds)
        if summary.experiment_unit_seconds > summary.experiment_seconds:
            unit_str = format_seconds(summary.experiment_unit_seconds)
            kpi.append(
                app.tr("{wall} ({units} unit-time)").format(wall=wall_str, units=unit_str),
                style=COLOR_AMBER,
            )
        else:
            kpi.append(wall_str, style=COLOR_AMBER)
    if kpi:
        parts.append(MaxWidthBlock(kpi, max_width=TABLE_MAX_WIDTH))

    if summary.unpriced_models:
        unpriced_line = Text()
        unpriced_line.append(f"{app.tr('Unpriced models')}  ", style=COLOR_AMBER)
        unpriced_line.append(
            app.tr("{models} (set rates in ~/.config/forersi/pricing.toml)").format(
                models=", ".join(summary.unpriced_models)
            ),
            style="dim",
        )
        parts.append(MaxWidthBlock(unpriced_line, max_width=PROSE_MAX_WIDTH))

    # Section 2: Collapsible 6-column role breakdown table.
    if summary.by_role:
        if parts:
            parts.append(Text(""))
        role_heading, role_expanded = details.collapsible_section_heading(
            app.tr("By role"),
            section_key="cost:by_role",
            subtitle=str(len(summary.by_role)),
        )
        parts.append(role_heading)
        if role_expanded:
            parts.append(
                MaxWidthBlock(
                    build_usage_table(
                        details,
                        app.tr("Role"),
                        [
                            (localize_role_noun(role, app.language), u)
                            for role, u in summary.by_role.items()
                        ],
                        total=tot,
                    ),
                    max_width=TABLE_MAX_WIDTH,
                    indent="  ",
                )
            )

    # Section 3: Collapsible 6-column model breakdown table with resolved per-1M USD rates.
    if summary.by_model:
        if parts:
            parts.append(Text(""))
        model_heading, model_expanded = details.collapsible_section_heading(
            app.tr("By model"),
            section_key="cost:by_model",
            subtitle=f"{len(summary.by_model)}  {app.tr('($/1M: in/cache/out, ↑ tiered)')}",
        )
        parts.append(model_heading)
        if model_expanded:
            parts.append(
                MaxWidthBlock(
                    build_usage_table(
                        details,
                        app.tr("Model"),
                        list(summary.by_model.items()),
                        total=tot,
                        show_rates=True,
                    ),
                    max_width=TABLE_MAX_WIDTH,
                    indent="  ",
                )
            )

    # Section 4: Collapsible per-node cost, duration, and token breakdown (with session overhead row).
    if summary.by_node:
        if parts:
            parts.append(Text(""))
        live_elapsed = summary.active_seconds if app.show_live_progress else None
        items_by_id = {
            item.exploration_id: item
            for item in app.items
            if item.exploration_id is not None
        }
        node_durations: dict[str, str] = {}
        node_rows: list[tuple[str, TokenUsage]] = []
        for node_id, node_usage in summary.by_node.items():
            matched_item = items_by_id.get(node_id)
            if matched_item is not None:
                title = app.tr("Baseline") if node_id == BASELINE_ID else matched_item.name
                label = f"#{node_id} {title}".strip()
                dur_secs = matched_item.node_duration_seconds(live_elapsed)
                if dur_secs is not None and dur_secs > 0:
                    node_durations[label] = format_seconds(dur_secs)
                elif matched_item.reused_from:
                    node_durations[label] = app.tr("Reused")
            else:
                label = f"#{node_id}"
            node_rows.append((label, node_usage))
        overhead = session_overhead_usage(summary)
        if overhead.total_tokens > 0 or overhead.cost_usd > 0.0:
            node_rows.append((app.tr("Session overhead"), overhead))
        node_heading, node_expanded = details.collapsible_section_heading(
            app.tr("By node"),
            section_key="cost:by_node",
            subtitle=str(len(node_rows)),
        )
        parts.append(node_heading)
        if node_expanded:
            parts.append(
                MaxWidthBlock(
                    build_usage_table(
                        details,
                        app.tr("Node"),
                        node_rows,
                        total=tot,
                        durations=node_durations,
                    ),
                    max_width=TABLE_MAX_WIDTH,
                    indent="  ",
                )
            )

    # Section 5: Collapsible per-member drill-down.
    if summary.members:
        if parts:
            parts.append(Text(""))
        parts.extend(render_collapsible_members(details, summary))

    return Group(*parts)


def build_usage_table(
    details: ProgressDetails,
    label_header: str,
    rows: list[tuple[str, TokenUsage]],
    *,
    total: TokenUsage,
    show_rates: bool = False,
    durations: dict[str, str] | None = None,
) -> Table:
    """Render a calm usage breakdown combining share, calls, optional node duration, and cost."""
    app = details.app
    use_cost_share = total.fully_priced and total.cost_usd > 0.0
    sorted_rows = sorted(
        rows,
        key=lambda pair: (
            -(pair[1].cost_usd if use_cost_share else pair[1].total_tokens),
            pair[0],
        ),
    )
    table = Table(
        expand=True,
        padding=(0, 2),
        border_style="dim",
        header_style="bold dim",
        pad_edge=False,
        box=None,
    )
    table.add_column(label_header, ratio=2, no_wrap=True, overflow="ellipsis")
    if show_rates:
        table.add_column(app.tr("Rate ($/1M)"), justify="right")
    table.add_column(app.tr("Share"), width=17, no_wrap=True)
    if durations is not None:
        table.add_column(app.tr("Duration"), justify="right")
    if not show_rates:
        table.add_column(app.tr("Calls"), justify="right")
    table.add_column(app.tr("Input (cached)"), justify="right")
    table.add_column(app.tr("Output"), justify="right")
    table.add_column(app.tr("Est. cost"), justify="right")

    bar_width = 10
    denom = total.cost_usd if use_cost_share else float(max(1, total.total_tokens))
    max_numer = max(
        (u.cost_usd if use_cost_share else float(u.total_tokens) for _, u in sorted_rows),
        default=0.0,
    )
    bar_color = COLOR_GREEN if use_cost_share else COLOR_BLUE
    for name, u in sorted_rows:
        numer = u.cost_usd if use_cost_share else float(u.total_tokens)
        ratio = min(1.0, max(0.0, numer / denom)) if denom > 0 else 0.0
        rel = min(1.0, max(0.0, numer / max_numer)) if max_numer > 0 else 0.0
        filled = max(1, round(rel * bar_width)) if numer > 0 and max_numer > 0 else 0
        pct = ratio * 100.0
        if pct <= 0.0:
            pct_label = "   0%"
        elif pct < 0.1:
            pct_label = "<0.1%"
        elif pct < 10.0:
            pct_label = f"{pct:4.1f}%"
        else:
            pct_label = f"{pct:4.0f}%"
        share_cell = Text.assemble(
            ("█" * filled, bar_color),
            ("░" * (bar_width - filled), "dim"),
            (f" {pct_label}", "dim"),
        )
        prompt_tokens = u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
        input_cell = Text(format_token_count(prompt_tokens))
        if u.cache_read_tokens > 0 and u.cache_hit_rate is not None:
            input_cell.append(f" ({u.cache_hit_rate * 100:.0f}%)", style="dim")

        row_cells: list[RenderableType] = [Text(name, style="bold")]
        if show_rates:
            pricing = resolve_model_pricing(name)
            row_cells.append(
                Text(format_model_rate(pricing), style="dim")
                if pricing is not None
                else Text("—", style="dim")
            )
        row_cells.append(share_cell)
        if durations is not None:
            row_cells.append(Text(durations.get(name, "—"), style="dim"))
        if not show_rates:
            row_cells.append(Text(f"{u.turns:,}", style="dim"))
        row_cells.extend(
            (
                input_cell,
                Text(format_token_count(u.output_tokens)),
                format_cost_cell(details, u),
            )
        )
        table.add_row(*row_cells)
    return table


def render_collapsible_members(
    details: ProgressDetails,
    summary: SessionUsageSummary,
) -> list[RenderableType]:
    """Render a clickable major-section toggle and optional per-agent token/cost table."""
    app = details.app
    header, _ = details.collapsible_section_heading(
        app.tr("Members"),
        section_key="cost:by_member",
        subtitle=str(len(summary.members)),
        default_expanded=details.members_expanded,
        action="app.toggle_members",
    )
    if not details.members_expanded:
        return [header]

    ordered = sorted(
        summary.members,
        key=lambda m: (-m.usage.cost_usd, -m.usage.total_tokens, m.workgroup, m.agent),
    )
    table = Table(
        expand=True,
        padding=(0, 2),
        border_style="dim",
        header_style="bold dim",
        pad_edge=False,
        box=None,
    )
    table.add_column(app.tr("Member"), ratio=2, no_wrap=True, overflow="ellipsis")
    table.add_column(app.tr("Role"), ratio=1, no_wrap=True, overflow="ellipsis")
    table.add_column(app.tr("Harness"), ratio=1, no_wrap=True)
    table.add_column(app.tr("Model"), ratio=2, no_wrap=True, overflow="ellipsis")
    table.add_column(app.tr("Calls"), justify="right")
    table.add_column(app.tr("Total"), justify="right")
    table.add_column(app.tr("Est. cost"), justify="right")
    for member in ordered:
        u = member.usage
        table.add_row(
            Text(f"{member.workgroup}/{member.agent}", style=COLOR_BLUE),
            Text(localize_role_noun(member.role, app.language)),
            Text(member.harness, style="dim"),
            Text(", ".join(member.models) or "—", style="dim"),
            Text(str(u.turns), style="dim"),
            Text(format_token_count(u.total_tokens)),
            format_cost_cell(details, u),
        )
    return [header, DisclosureBody(MaxWidthBlock(table, max_width=TABLE_MAX_WIDTH))]


def format_cost_cell(details: ProgressDetails, usage: TokenUsage) -> Text:
    """Format a USD cost cell (`$1.32`, `Unpriced`, or `—`) for usage breakdown tables."""
    if usage.has_cost:
        return Text(
            format_usd(usage.cost_usd, partial=usage.unpriced_tokens > 0),
            style=f"bold {COLOR_GREEN}",
        )
    if usage.unpriced_tokens > 0:
        return Text(details.app.tr("Unpriced"), style=COLOR_AMBER)
    return Text("—", style="dim")
