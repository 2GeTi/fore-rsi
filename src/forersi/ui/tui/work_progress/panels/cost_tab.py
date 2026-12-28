# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-wide `Cost & usage` tab renderer for `ProgressDetails` (`Work progress` TUI).

Owns responsive read-only layout of session KPI pills, host & slot resource telemetry, and
usage breakdown tables (`By harness & budget`, `By role`, `By model`, `By node`, `Members`).
Every table follows one rigid-numeric column contract: right-side numeric and status columns
always keep their full natural cell width (`no_wrap=True`), left-side text identifiers absorb
the remaining horizontal budget, and viewports too narrow for single-row columns step cleanly
into aligned 2-line rows with zero numeric ellipsis.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rich.console import Group, JustifyMethod, RenderableType
from rich.table import Table
from rich.text import Text

from forersi.agent_runtimes.usage.store import localize_role_noun
from forersi.agent_runtimes.usage.summary import (
    SessionUsageSummary,
    TokenUsage,
    format_model_rate,
    format_token_count,
    format_usd,
    resolve_model_pricing,
    session_overhead_usage,
)
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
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
    format_inline_disclosure_button,
)
from forersi.ui.tui.work_progress.session.resource_status import (
    ResourceTelemetrySnapshot,
    compact_deployment_summary,
    read_resource_telemetry,
)
from forersi.ui.tui.work_progress.session.team_snapshot import (
    OAuthPoolSummarySnapshot,
    format_oauth_pool_family_counts,
)
from forersi.workflow_runtimes.evaluation.ladder import AUTO_EVAL_AGENT_NAME
from forersi.workflow_runtimes.exploration_pool import format_minute_duration, format_seconds
from forersi.workflow_runtimes.types import BASELINE_ID

if TYPE_CHECKING:
    from forersi.config import UiLanguage
    from forersi.ui.tui.work_progress.panels.details import ProgressDetails

__all__ = ["render_cost_view"]

_SHARE_BAR_EIGHTHS: tuple[str, ...] = ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉")
_SHARE_BAR_WIDTH = 10
_BLOCK_INDENT = "  "
_MIN_FULL_LABEL_WIDTH = 24
_MIN_COMPACT_LABEL_WIDTH = 28


def _match_oauth_pool_summary(
    oauth_pools: Sequence[OAuthPoolSummarySnapshot],
    harness_key: str,
) -> OAuthPoolSummarySnapshot | None:
    """Match a `cost_tab` harness key (`antigravity`, `agy`, `claude_code`, ...) to its OAuth pool."""
    badge = display_harness_badge(harness_key)
    raw = harness_key.strip().lower()
    for pool in oauth_pools:
        p_raw = pool.harness.strip().lower()
        if p_raw == raw or display_harness_badge(p_raw) == badge:
            return pool
    return None


@dataclass(frozen=True, slots=True)
class _RigidColumn:
    """Measured non-wrapping column specification for borderless cost & usage tables."""

    header: str
    cells: Sequence[Text]
    justify: JustifyMethod = "right"
    width: int = 0

    def resolved_width(self) -> int:
        """Return exact display column width covering both `self.header` and every cell."""
        if self.width > 0:
            return self.width
        return max(
            display_cell_len(self.header),
            *(cell.cell_len for cell in self.cells),
            1,
        )


def render_cost_view(details: ProgressDetails, summary: SessionUsageSummary) -> RenderableType:
    """Render session KPI pills, resource status, and rigid-numeric cost breakdown sections.

    Called by `ProgressDetails.show_selection` when `self.tab == "cost-tab"`. Reads immutable
    `SessionUsageSummary`, `TaskBudgets`, `QuotaNoticeSnapshot`, and `ResourceTelemetrySnapshot`
    state without mutating session stores.
    """
    app = details.app
    budgets = app.task_budgets
    resources = getattr(app, "resource_telemetry", None) or read_resource_telemetry(
        app.session_directory, app.items
    )
    pause_at_cost_usd: float | None = getattr(app, "pause_at_cost_usd", None)
    if (
        summary.is_empty
        and not budgets.has_any
        and pause_at_cost_usd is None
        and resources.configured_count == 0
        and not resources.deployment_summary
    ):
        return Text(app.tr("No token or experiment usage recorded yet"), style="dim")

    avail_width = details.available_content_width()
    table_budget = max(28, avail_width - len(_BLOCK_INDENT))
    parts: list[RenderableType] = []
    tot = summary.total

    # Section 1: Atomic KPI pills arranged into adaptive rows (wrapping single ultra-wide pills).
    kpi_pills: list[Text] = []
    if tot.total_tokens > 0 or budgets.cost_budget is not None or budgets.token_budget is not None:
        cost_pill = Text(no_wrap=True)
        cost_pill.append(f"{app.tr('Estimated cost')}  ", style="dim")
        if tot.has_cost or budgets.cost_budget is not None:
            cost_pill.append(
                format_usd(tot.cost_usd, partial=bool(summary.unpriced_models)),
                style=f"bold {COLOR_GREEN}",
            )
            if budgets.cost_budget is not None:
                cost_pill.append(f" / {format_usd(budgets.cost_budget)}", style="dim")
        else:
            cost_pill.append(app.tr("Unpriced"), style=f"bold {COLOR_AMBER}")
        kpi_pills.append(cost_pill)

    if pause_at_cost_usd is not None:
        is_zh = app.language == "zh"
        spent_for_pause = getattr(app, "pause_effective_spent_usd", None)
        effective_spent = float(spent_for_pause) if spent_for_pause is not None else tot.cost_usd
        rem_usd = max(0.0, pause_at_cost_usd - effective_spent)
        pause_pill = Text(no_wrap=True)
        pause_pill.append(f"{'阶段暂停' if is_zh else 'Pause at'}  ", style="dim")
        pause_pill.append(format_usd(pause_at_cost_usd), style=f"bold {COLOR_SKY}")
        if rem_usd > 0.0:
            pause_pill.append(
                f" ({f'余 {format_usd(rem_usd)}' if is_zh else f'{format_usd(rem_usd)} left'})",
                style="dim",
            )
        kpi_pills.append(pause_pill)

    if tot.total_tokens > 0 or budgets.cost_budget is not None or budgets.token_budget is not None:
        tok_pill = Text(no_wrap=True)
        tok_pill.append(f"{app.tr('Total tokens')}  ", style="dim")
        tok_pill.append(format_token_count(tot.total_tokens), style="bold")
        if budgets.token_budget is not None:
            tok_pill.append(f" / {format_token_count(budgets.token_budget)}", style="dim")
        if tot.turns > 0:
            tok_pill.append(
                f" ({app.tr('{turns} calls').format(turns=f'{tot.turns:,}')})",
                style="dim",
            )
        kpi_pills.append(tok_pill)

        if tot.cache_hit_rate is not None:
            pct = tot.cache_hit_rate * 100.0
            hit_style = (
                f"bold {COLOR_GREEN}" if pct >= 50.0 else (COLOR_AMBER if pct >= 20.0 else "dim")
            )
            cache_pill = Text(no_wrap=True)
            cache_pill.append(f"{app.tr('Cache hit')}  ", style="dim")
            cache_pill.append(f"{pct:.0f}%", style=hit_style)
            kpi_pills.append(cache_pill)

    if (
        summary.active_seconds and summary.active_seconds >= 1.0
    ) or budgets.time_budget is not None:
        runtime_pill = Text(no_wrap=True)
        runtime_pill.append(f"{app.tr('Active runtime')}  ", style="dim")
        runtime_pill.append(format_seconds(round(summary.active_seconds or 0.0)))
        if budgets.time_budget is not None:
            runtime_pill.append(f" / {format_seconds(round(budgets.time_budget))}", style="dim")
        kpi_pills.append(runtime_pill)

    if summary.experiment_seconds > 0:
        exp_pill = Text(no_wrap=True)
        exp_pill.append(f"{app.tr('Experiment compute')}  ", style="dim")
        wall_str = format_seconds(summary.experiment_seconds)
        if summary.experiment_unit_seconds > summary.experiment_seconds:
            unit_str = format_seconds(summary.experiment_unit_seconds)
            exp_pill.append(
                app.tr("{wall} ({units} unit-time)").format(wall=wall_str, units=unit_str),
                style=COLOR_AMBER,
            )
        else:
            exp_pill.append(wall_str, style=COLOR_AMBER)
        kpi_pills.append(exp_pill)

    kpi_pills.append(
        format_action_button(
            f"⚙ {app.tr('Models & budgets')} (b)",
            action="app.open_budget_settings",
        )
    )
    max_kpi_width = min(TABLE_MAX_WIDTH, avail_width)
    parts.extend(_layout_kpi_pills(kpi_pills, max_width=max_kpi_width))

    # Section 1a: Live experiment compute slots and target deployment environment (host CPU/RAM/disk lives on Overview).
    if resources.configured_count > 0 or resources.deployment_summary:
        if parts:
            parts.append(Text(""))
        res_sub = (
            f"{resources.source_session_name}"
            if resources.is_delegated_inner
            else (str(resources.configured_count) if resources.configured_count > 0 else "")
        )
        res_heading, res_expanded = details.collapsible_section_heading(
            app.tr("Experiment compute resources"),
            section_key="cost:resources",
            subtitle=res_sub,
        )
        parts.append(res_heading)
        if res_expanded:
            parts.extend(
                _render_compute_and_host_section(
                    details,
                    resources,
                    avail_width=avail_width,
                    budget=table_budget,
                )
            )

    # Section 1b: Per-harness spend, optional cap, and live quota status.
    harness_keys = list(
        dict.fromkeys([*summary.by_harness.keys(), *budgets.harness_budgets.keys()])
    )
    if harness_keys:
        if parts:
            parts.append(Text(""))
        h_heading, h_expanded = details.collapsible_section_heading(
            app.tr("By harness & budget"),
            section_key="cost:by_harness",
            subtitle=str(len(harness_keys)),
        )
        parts.append(h_heading)
        if h_expanded:
            parts.append(
                MaxWidthBlock(
                    _build_harness_budget_table(
                        details,
                        summary,
                        harness_keys,
                        budget=table_budget,
                    ),
                    max_width=avail_width,
                    indent=_BLOCK_INDENT,
                )
            )

    if summary.unpriced_models:
        if parts:
            parts.append(Text(""))
        unpriced_line = ProseText()
        unpriced_line.append(f"{app.tr('Unpriced models')}  ", style=COLOR_AMBER)
        unpriced_line.append(
            app.tr("{models} (set rates in ~/.config/forersi/pricing.toml)").format(
                models=", ".join(summary.unpriced_models)
            ),
            style="dim",
        )
        parts.append(
            MaxWidthBlock(
                unpriced_line,
                max_width=min(PROSE_MAX_WIDTH, avail_width),
                indent=_BLOCK_INDENT,
            )
        )

    # Section 2: Collapsible role breakdown table.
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
            role_body, _ = _build_usage_table(
                details,
                app.tr("Role"),
                [
                    (localize_role_noun(role, app.language), u)
                    for role, u in summary.by_role.items()
                ],
                total=tot,
                budget=table_budget,
            )
            parts.append(MaxWidthBlock(role_body, max_width=avail_width, indent=_BLOCK_INDENT))

    # Section 3: Collapsible model breakdown table (rate legend shown iff rate column is visible).
    if summary.by_model:
        if parts:
            parts.append(Text(""))
        model_rows = list(summary.by_model.items())
        model_expanded = details.is_section_expanded("cost:by_model", default=True)
        model_body: RenderableType | None = None
        showed_rates = False
        if model_expanded:
            model_body, showed_rates = _build_usage_table(
                details,
                app.tr("Model"),
                model_rows,
                total=tot,
                budget=table_budget,
                show_rates=True,
            )
        model_subtitle = (
            f"{len(model_rows)}  {app.tr('($/1M: in/cache/out, ↑ tiered)')}"
            if showed_rates
            else str(len(model_rows))
        )
        model_heading, _ = details.collapsible_section_heading(
            app.tr("By model"),
            section_key="cost:by_model",
            subtitle=model_subtitle,
        )
        parts.append(model_heading)
        if model_body is not None:
            parts.append(MaxWidthBlock(model_body, max_width=avail_width, indent=_BLOCK_INDENT))

    # Section 4: Collapsible per-node cost, duration, and token breakdown (with session overhead).
    if summary.by_node:
        if parts:
            parts.append(Text(""))
        items_by_id = {
            item.exploration_id: item for item in app.items if item.exploration_id is not None
        }
        node_durations: dict[str, str] = {}
        node_rows: list[tuple[str, TokenUsage]] = []
        for node_id, node_usage in summary.by_node.items():
            matched_item = items_by_id.get(node_id)
            if matched_item is not None:
                title = app.tr("Baseline") if node_id == BASELINE_ID else matched_item.name
                label = f"#{node_id} {title}".strip()
                timings = app.resolve_item_phase_timings(matched_item)
                if timings.total_seconds > 0 or timings.active_phase is not None:
                    node_durations[label] = format_minute_duration(timings.total_seconds)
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
            node_body, _ = _build_usage_table(
                details,
                app.tr("Node"),
                node_rows,
                total=tot,
                budget=table_budget,
                durations=node_durations,
            )
            parts.append(MaxWidthBlock(node_body, max_width=avail_width, indent=_BLOCK_INDENT))

    # Section 5: Collapsible per-member drill-down.
    if summary.members:
        if parts:
            parts.append(Text(""))
        parts.extend(
            _render_collapsible_members(
                details,
                summary,
                avail_width=avail_width,
                budget=table_budget,
            )
        )

    return Group(*parts)


def _render_compute_and_host_section(
    details: ProgressDetails,
    resources: ResourceTelemetrySnapshot,
    *,
    avail_width: int,
    budget: int,
) -> list[RenderableType]:
    """Render collapsible target deployment environment summary and per-slot experiment lease table."""
    app = details.app
    blocks: list[RenderableType] = []
    prose_cap = min(TABLE_MAX_WIDTH, avail_width)

    if resources.deployment_summary:
        compact_target = compact_deployment_summary(
            resources.deployment_summary,
            max_chars=max(44, min(88, prose_cap - 24)),
        )
        has_extra_topology = (
            compact_target != resources.deployment_summary
            or len(resources.deployment_details) > 1
        )
        if not has_extra_topology:
            dep_line = ProseText()
            dep_line.append(f"{app.tr('Target environment')}  ", style="dim")
            dep_line.append(compact_target)
            blocks.append(MaxWidthBlock(dep_line, max_width=prose_cap, indent=_BLOCK_INDENT))
        elif not details.is_section_expanded("cost:target_env_full", default=False):
            dep_line = ProseText()
            dep_line.append(f"{app.tr('Target environment')}  ", style="dim")
            dep_line.append(compact_target)
            dep_line.append("  ")
            dep_line.append_text(
                format_inline_disclosure_button(
                    expanded=False,
                    expand_label=app.tr("Expand"),
                    collapse_label=app.tr("Collapse"),
                    action="app.toggle_section('cost:target_env_full', False)",
                )
            )
            blocks.append(MaxWidthBlock(dep_line, max_width=prose_cap, indent=_BLOCK_INDENT))
        else:
            dep_head = ProseText()
            dep_head.append(f"{app.tr('Target environment')}  ", style="dim")
            dep_head.append_text(
                format_inline_disclosure_button(
                    expanded=True,
                    expand_label=app.tr("Expand"),
                    collapse_label=app.tr("Collapse"),
                    action="app.toggle_section('cost:target_env_full', False)",
                )
            )
            blocks.append(MaxWidthBlock(dep_head, max_width=prose_cap, indent=_BLOCK_INDENT))
            detail_rows = (
                resources.deployment_details
                if resources.deployment_details
                else (("", resources.deployment_summary),)
            )
            for key_lbl, val_txt in detail_rows:
                row_line = ProseText()
                if key_lbl:
                    row_line.append(f"{key_lbl}: ", style="dim")
                row_line.append(val_txt)
                blocks.append(MaxWidthBlock(row_line, max_width=prose_cap, indent="    "))

    if resources.slots:
        slot_cells: list[Text] = []
        status_cells: list[Text] = []
        lease_cells: list[Text] = []
        compact_leases: list[str] = []
        specs: list[str] = []
        name_styles: list[str] = []
        for slot in resources.slots:
            lease_wide = ""
            lease_compact = ""
            if slot.state == "in_use":
                st_text, st_style, name_style = (
                    f"● {app.tr('In use')}",
                    f"bold {COLOR_GREEN}",
                    "bold",
                )
                owner_label = (
                    app.tr("0-token eval")
                    if slot.active_owner == AUTO_EVAL_AGENT_NAME
                    else slot.active_owner
                )
                lease_bits = [
                    bit
                    for bit in (
                        f"#{slot.active_item_id}" if slot.active_item_id else "",
                        owner_label,
                    )
                    if bit
                ]
                lease_wide = "  ".join(lease_bits)
                lease_compact = " ".join(lease_bits)
            elif slot.state == "online":
                st_text, st_style, name_style = f"● {app.tr('Ready')}", COLOR_GREEN, ""
            else:
                st_text, st_style, name_style = f"○ {app.tr('Standby')}", "dim", "dim"
            slot_cells.append(Text(slot.unit_id, style=name_style, no_wrap=True))
            status_cells.append(Text(st_text, style=st_style, no_wrap=True))
            lease_cells.append(
                Text(lease_wide, style=COLOR_SKY, no_wrap=True)
                if lease_wide
                else Text("—", style="dim", no_wrap=True)
            )
            compact_leases.append(lease_compact)
            specs.append(slot.spec)
            name_styles.append(name_style)

        h_slot = app.tr("Resource slot")
        h_status = app.tr("Status")
        h_lease = app.tr("Active lease")
        h_spec = app.tr("Specification")
        w_slot = max(display_cell_len(h_slot), *(c.cell_len for c in slot_cells))
        w_status = max(display_cell_len(h_status), *(c.cell_len for c in status_cells))
        w_lease = max(display_cell_len(h_lease), *(c.cell_len for c in lease_cells))
        w_spec_nat = max(
            display_cell_len(h_spec),
            *(display_cell_len(sp or "—") for sp in specs),
        )
        fixed_three = w_slot + w_status + w_lease
        gap = 2
        if fixed_three + gap * 3 + min(w_spec_nat, 24) <= budget:
            spec_w = min(w_spec_nat, budget - fixed_three - gap * 3)
            table = Table(
                box=None,
                padding=(0, gap),
                collapse_padding=True,
                pad_edge=False,
                show_edge=False,
                expand=False,
                header_style="dim",
            )
            table.add_column(h_slot, width=w_slot, no_wrap=True)
            table.add_column(h_status, width=w_status, no_wrap=True)
            table.add_column(h_lease, width=w_lease, no_wrap=True)
            table.add_column(h_spec, width=spec_w)
            for s_cell, st_cell, l_cell, sp in zip(
                slot_cells, status_cells, lease_cells, specs, strict=True
            ):
                table.add_row(s_cell, st_cell, l_cell, ProseText(sp or "—", style="dim"))
            blocks.append(MaxWidthBlock(table, max_width=avail_width, indent=_BLOCK_INDENT))
        else:
            for slot, st_cell, lease_txt, name_style in zip(
                resources.slots, status_cells, compact_leases, name_styles, strict=True
            ):
                slot_line = ProseText()
                slot_line.append_text(st_cell)
                slot_line.append(f"  {slot.unit_id}", style=name_style)
                if lease_txt:
                    slot_line.append(f"  {lease_txt}", style=COLOR_SKY)
                blocks.append(MaxWidthBlock(slot_line, max_width=prose_cap, indent=_BLOCK_INDENT))
                if slot.spec:
                    blocks.append(
                        MaxWidthBlock(
                            ProseText(slot.spec, style="dim"),
                            max_width=prose_cap,
                            indent="    ",
                        )
                    )
    return blocks


def _build_harness_budget_table(
    details: ProgressDetails,
    summary: SessionUsageSummary,
    harness_keys: Sequence[str],
    *,
    budget: int,
) -> RenderableType:
    """Render per-harness spend, concurrent pool count, caps, and per-account relay health."""
    app = details.app
    is_zh = app.language == "zh"
    narrow = budget < 64
    budgets = app.task_budgets
    pause_diag = app.current_pause_diagnostic()
    wf_default_h = "antigravity"
    oauth_pools = getattr(app.team_snapshot, "oauth_pools", ()) or ()

    harness_cells: list[Text] = []
    cost_cells: list[Text] = []
    tok_cells: list[Text] = []
    cap_cells: list[Text] = []
    status_cells: list[Text] = []
    tok_strings: list[str] = []

    for hk in harness_keys:
        u = summary.by_harness.get(hk, TokenUsage())
        hb = budgets.harness_budgets.get(hk)
        pool = _match_oauth_pool_summary(oauth_pools, hk)
        badge = display_harness_badge(hk)
        if pool is not None and pool.enabled_count >= 2:
            if narrow:
                h_title = (
                    f"{badge} ({pool.enabled_count} 号并发)"
                    if is_zh
                    else f"{badge} ({pool.enabled_count} acct)"
                )
            else:
                h_title = (
                    f"{badge} ({pool.enabled_count} 个账号并发)"
                    if is_zh
                    else f"{badge} ({pool.enabled_count} accounts)"
                )
        else:
            h_title = badge

        cap_parts: list[str] = []
        cap_reached = False
        if hb is not None and hb.cost_budget is not None:
            cap_parts.append(format_usd(hb.cost_budget))
            if u.cost_usd >= hb.cost_budget:
                cap_reached = True
        if hb is not None and hb.token_budget is not None:
            cap_parts.append(format_token_count(hb.token_budget))
            if u.total_tokens >= hb.token_budget:
                cap_reached = True
        cap_text = " / ".join(cap_parts) if cap_parts else app.tr("Unlimited")
        live_qn = next(
            (
                q
                for q in app.team_snapshot.quota_notices
                if q.harness == hk or display_harness_badge(q.harness) == badge
            ),
            None,
        )
        pool_multi = pool is not None and pool.enabled_count >= 2
        pool_has_healthy = bool(pool is not None and pool.healthy_count > 0)
        pool_has_starved_family = bool(pool is not None and pool.has_starved_family)
        pool_cooling = pool.cooling_count if pool is not None else 0
        pool_eta = pool.earliest_reset_eta if pool is not None else None

        if cap_reached:
            status_cell = Text(
                f"■ {app.tr('Cap reached')}", style=f"bold {COLOR_AMBER}", no_wrap=True
            )
        elif (
            pool_multi
            and pool_has_healthy
            and not pool_has_starved_family
            and (pool_cooling > 0 or (live_qn is not None and not live_qn.whole_harness))
        ):
            assert pool is not None
            cooled = max(1, pool_cooling)
            eta_hint = pool_eta or (live_qn.reset_hint if live_qn is not None else None)
            counts_txt = format_oauth_pool_family_counts(pool)
            if narrow:
                lbl = f"● {counts_txt} 可用接力" if is_zh else f"● {counts_txt} relaying"
            elif is_zh:
                eta_bit = f"约 {eta_hint} 重置" if eta_hint else "限流冷却"
                lbl = f"● 正常（{cooled} 号{eta_bit}，{counts_txt} 可用接力）"
            else:
                eta_bit = f"resets {eta_hint}" if eta_hint else "cooling"
                lbl = f"● Healthy ({cooled} {eta_bit}, {counts_txt} relaying)"
            status_cell = Text(lbl, style=COLOR_GREEN, no_wrap=True)
        elif pool_multi and pool_has_starved_family and pool is not None:
            eta_hint = (live_qn.reset_hint if live_qn is not None else None) or pool_eta
            eta_sfx = f" ({eta_hint})" if eta_hint else ""
            if len(pool.family_pools) >= 2:
                counts_txt = format_oauth_pool_family_counts(pool, compact=narrow)
                head_lbl = app.tr("Partial quota")
            else:
                raw_counts = format_oauth_pool_family_counts(pool)
                counts_txt = (
                    raw_counts
                    if narrow
                    else (f"{raw_counts} 可用" if is_zh else f"{raw_counts} active")
                )
                head_lbl = app.tr("Quota out")
            if live_qn is not None and live_qn.active_fallbacks:
                lbl = f"⚡ {head_lbl} ({counts_txt}){eta_sfx}, {app.tr('Failover active')}"
            else:
                lbl = f"! {head_lbl} ({counts_txt}){eta_sfx}"
            status_cell = Text(lbl, style=f"bold {COLOR_AMBER}", no_wrap=True)
        elif live_qn is not None:
            eta_sfx = f" ({live_qn.reset_hint})" if live_qn.reset_hint else ""
            if live_qn.active_fallbacks:
                lbl = f"⚡ {app.tr('Partial quota')}{eta_sfx}, {app.tr('Failover active')}"
            elif live_qn.whole_harness:
                lbl = f"! {app.tr('Quota out')}{eta_sfx}"
            else:
                lbl = f"! {app.tr('Partial quota')}{eta_sfx}"
            status_cell = Text(lbl, style=f"bold {COLOR_AMBER}", no_wrap=True)
        elif (
            pause_diag is not None
            and pause_diag.kind == "quota"
            and (len(harness_keys) == 1 or hk == wf_default_h)
        ):
            eta_sfx = f" ({pause_diag.reset_eta})" if pause_diag.reset_eta else ""
            status_cell = Text(
                f"! {app.tr('Quota out')}{eta_sfx}", style=f"bold {COLOR_AMBER}", no_wrap=True
            )
        elif pool_multi and pool is not None and pool_has_healthy:
            counts_txt = format_oauth_pool_family_counts(pool)
            if narrow:
                lbl = f"● {app.tr('Healthy')}"
            elif is_zh:
                sfx = "并发可用" if len(pool.family_pools) >= 2 else "号并发可用"
                lbl = f"● 正常（{counts_txt} {sfx}）"
            else:
                lbl = f"● Healthy ({counts_txt} active)"
            status_cell = Text(lbl, style=COLOR_GREEN, no_wrap=True)
        else:
            status_cell = Text(f"● {app.tr('Healthy')}", style=COLOR_GREEN, no_wrap=True)

        if not u.has_cost and u.unpriced_tokens > 0:
            cost_cell = Text(app.tr("Unpriced"), style=COLOR_AMBER, no_wrap=True)
        else:
            cost_cell = Text(
                format_usd(u.cost_usd, partial=u.unpriced_tokens > 0),
                style=f"bold {COLOR_GREEN}" if u.has_cost else "",
                no_wrap=True,
            )
        tok_str = format_token_count(u.total_tokens)
        harness_cells.append(Text(h_title, style="bold", no_wrap=True))
        cost_cells.append(cost_cell)
        tok_cells.append(Text(tok_str, no_wrap=True))
        cap_cells.append(Text(cap_text, style="dim" if not cap_parts else "", no_wrap=True))
        status_cells.append(status_cell)
        tok_strings.append(tok_str)

    for gap, cost_hdr, tok_hdr in (
        (2, app.tr("Estimated cost"), app.tr("Total tokens")),
        (1, app.tr("Est. cost"), app.tr("Tokens")),
    ):
        cols = (
            _RigidColumn(app.tr("Harness"), harness_cells, justify="left"),
            _RigidColumn(cost_hdr, cost_cells, justify="right"),
            _RigidColumn(tok_hdr, tok_cells, justify="right"),
            _RigidColumn(app.tr("Cap"), cap_cells, justify="right"),
            _RigidColumn("", status_cells, justify="left"),
        )
        widths = [c.resolved_width() for c in cols]
        if sum(widths) + gap * (len(cols) - 1) <= budget:
            return _render_rigid_columns_table(cols, widths=widths, gap=gap, header_style="dim")

    # Stage: Narrow viewport 2-line flow keeping harness, cost, tokens, cap, and failover status intact.
    rows_out: list[RenderableType] = []
    for idx, (h_cell, c_cell, tok_str, cap_cell, st_cell) in enumerate(
        zip(harness_cells, cost_cells, tok_strings, cap_cells, status_cells, strict=True)
    ):
        if idx > 0:
            rows_out.append(Text(""))
        top = ProseText()
        top.append_text(h_cell)
        top.append("   ")
        top.append_text(c_cell)
        top.append("   ")
        top.append(app.tr("{tokens} tok").format(tokens=tok_str))
        rows_out.append(top)

        sub = ProseText("  ")
        sub.append(st_cell.plain, style=st_cell.style)
        sub.append("   ")
        sub.append(f"{app.tr('Cap')} ", style="dim")
        sub.append(cap_cell.plain, style=cap_cell.style)
        rows_out.append(sub)
    return Group(*rows_out)


def _build_usage_table(
    details: ProgressDetails,
    label_header: str,
    rows: Sequence[tuple[str, TokenUsage]],
    *,
    total: TokenUsage,
    budget: int,
    show_rates: bool = False,
    durations: Mapping[str, str] | None = None,
) -> tuple[RenderableType, bool]:
    """Render a rigid-numeric usage breakdown, returning `(renderable, showed_rate_column)`."""
    app = details.app
    use_cost_share = total.fully_priced and total.cost_usd > 0.0
    sorted_rows = sorted(
        rows,
        key=lambda pair: (
            -(pair[1].cost_usd if use_cost_share else pair[1].total_tokens),
            pair[0],
        ),
    )
    denom = total.cost_usd if use_cost_share else float(max(1, total.total_tokens))
    max_numer = max(
        (u.cost_usd if use_cost_share else float(u.total_tokens) for _, u in sorted_rows),
        default=0.0,
    )
    bar_color = COLOR_GREEN if use_cost_share else COLOR_BLUE

    names = [name for name, _ in sorted_rows]
    usages = [u for _, u in sorted_rows]
    natural_label_w = max(
        display_cell_len(label_header),
        *(display_cell_len(name) for name in names),
        1,
    )
    cost_cells = [_format_cost_cell(details, u) for u in usages]
    tok_cells = [Text(format_token_count(u.total_tokens), no_wrap=True) for u in usages]
    dur_cells = (
        [Text(durations.get(name, "—"), style="dim", no_wrap=True) for name in names]
        if durations is not None
        else None
    )
    calls_cells = [Text(f"{u.turns:,}", style="dim", no_wrap=True) for u in usages]

    # Profile 1: Full desktop columns (`Rate`, 10-cell `Share`, `Duration`/`Calls`, `Input`, `Output`, `Est. cost`).
    full_share_cells = [
        _format_share_bar(
            numer=u.cost_usd if use_cost_share else float(u.total_tokens),
            denom=denom,
            max_numer=max_numer,
            bar_color=bar_color,
            bar_width=_SHARE_BAR_WIDTH,
        )
        for u in usages
    ]
    input_cells: list[Text] = []
    output_cells: list[Text] = []
    for u in usages:
        prompt_tokens = u.input_tokens + u.cache_read_tokens + u.cache_write_tokens
        in_cell = Text(format_token_count(prompt_tokens), no_wrap=True)
        if u.cache_read_tokens > 0 and u.cache_hit_rate is not None:
            in_cell.append(f" ({u.cache_hit_rate * 100:.0f}%)", style="dim")
        input_cells.append(in_cell)
        output_cells.append(Text(format_token_count(u.output_tokens), no_wrap=True))

    right_full: list[_RigidColumn] = []
    if show_rates:
        rate_cells = [
            Text(format_model_rate(p), style="dim", no_wrap=True)
            if (p := resolve_model_pricing(name)) is not None
            else Text("—", style="dim", no_wrap=True)
            for name in names
        ]
        right_full.append(_RigidColumn(app.tr("Rate ($/1M)"), rate_cells, justify="right"))
    right_full.append(_RigidColumn(app.tr("Share"), full_share_cells, justify="left"))
    if dur_cells is not None:
        right_full.append(_RigidColumn(app.tr("Duration"), dur_cells, justify="right"))
    if not show_rates:
        right_full.append(_RigidColumn(app.tr("Calls"), calls_cells, justify="right"))
    right_full.extend(
        (
            _RigidColumn(app.tr("Input (cached)"), input_cells, justify="right"),
            _RigidColumn(app.tr("Output"), output_cells, justify="right"),
            _RigidColumn(app.tr("Est. cost"), cost_cells, justify="right"),
        )
    )
    right_full_widths = [c.resolved_width() for c in right_full]
    rigid_full_sum = sum(right_full_widths)
    min_full_label = min(natural_label_w, _MIN_FULL_LABEL_WIDTH)
    for gap in (2, 1):
        rem_label = budget - rigid_full_sum - gap * len(right_full)
        if rem_label >= min_full_label:
            label_w = min(natural_label_w, rem_label)
            label_cells = [Text(name, style="bold", no_wrap=True) for name in names]
            return (
                _build_single_label_table(
                    label_header=label_header,
                    label_cells=label_cells,
                    label_width=label_w,
                    right_cols=right_full,
                    right_widths=right_full_widths,
                    gap=gap,
                ),
                show_rates,
            )

    # Profile 2: Compact single-row 4-column table (`Label | Share | Tokens | Est. cost`).
    min_compact_label = min(natural_label_w, _MIN_COMPACT_LABEL_WIDTH)
    for bar_w in (5, 3, 0):
        required_label = natural_label_w if bar_w == 0 else min_compact_label
        share_cells = [
            _format_share_bar(
                numer=u.cost_usd if use_cost_share else float(u.total_tokens),
                denom=denom,
                max_numer=max_numer,
                bar_color=bar_color,
                bar_width=bar_w,
            )
            for u in usages
        ]
        compact_right = [
            _RigidColumn(
                app.tr("Share"),
                share_cells,
                justify="right" if bar_w == 0 else "left",
            ),
            _RigidColumn(app.tr("Tokens"), tok_cells, justify="right"),
            _RigidColumn(app.tr("Est. cost"), cost_cells, justify="right"),
        ]
        compact_widths = [c.resolved_width() for c in compact_right]
        rem_label = budget - sum(compact_widths) - len(compact_right)
        if rem_label >= required_label:
            label_w = min(natural_label_w, rem_label)
            label_cells = [Text(name, style="bold", no_wrap=True) for name in names]
            return (
                _build_single_label_table(
                    label_header=label_header,
                    label_cells=label_cells,
                    label_width=label_w,
                    right_cols=compact_right,
                    right_widths=compact_widths,
                    gap=1,
                ),
                False,
            )

    # Profile 3: Ultra-narrow (`375px`) 2-line aligned rows preserving full titles and numbers.
    extra_col = (
        _RigidColumn(app.tr("Duration"), dur_cells, justify="right")
        if dur_cells is not None
        else None
    )
    return (
        _build_two_line_usage_rows(
            tr=app.tr,
            label_header=label_header,
            label_cells=[ProseText(name, style="bold") for name in names],
            usages=usages,
            denom=denom,
            max_numer=max_numer,
            bar_color=bar_color,
            extra_col=extra_col,
            tok_cells=tok_cells,
            cost_cells=cost_cells,
            budget=budget,
        ),
        False,
    )


def _render_collapsible_members(
    details: ProgressDetails,
    summary: SessionUsageSummary,
    *,
    avail_width: int,
    budget: int,
) -> list[RenderableType]:
    """Render a clickable `Members` toggle and adaptive rigid-numeric per-agent breakdown."""
    app = details.app
    multi_account = is_multi_account_session(app)
    peer_labels = collect_session_account_peer_labels(app)
    member_accounts: dict[tuple[str, str], str] = {}
    for member in summary.members:
        if raw_acct := resolve_member_account_label(app, member.workgroup, member.agent):
            member_accounts[(member.workgroup, member.agent)] = raw_acct
    show_account_col = multi_account or bool(member_accounts)

    header, expanded = details.collapsible_section_heading(
        app.tr("Members"),
        section_key="cost:by_member",
        subtitle=str(len(summary.members)),
        default_expanded=multi_account,
    )
    if not expanded:
        return [header]

    tot = summary.total
    use_cost_share = tot.fully_priced and tot.cost_usd > 0.0
    ordered = sorted(
        summary.members,
        key=lambda m: (
            -(m.usage.cost_usd if use_cost_share else m.usage.total_tokens),
            m.workgroup,
            m.agent,
        ),
    )
    denom = tot.cost_usd if use_cost_share else float(max(1, tot.total_tokens))
    max_numer = max(
        (m.usage.cost_usd if use_cost_share else float(m.usage.total_tokens) for m in ordered),
        default=0.0,
    )
    bar_color = COLOR_GREEN if use_cost_share else COLOR_BLUE

    usages = [m.usage for m in ordered]
    role_cells = [Text(localize_role_noun(m.role, app.language), no_wrap=True) for m in ordered]
    acct_cells: list[Text] = []
    for member in ordered:
        raw_acct = member_accounts.get((member.workgroup, member.agent), "")
        acct_txt = (
            format_compact_account_handle(raw_acct, max_cells=20, peer_labels=peer_labels)
            if raw_acct
            else ""
        )
        acct_cells.append(
            Text(acct_txt, style=COLOR_SKY, no_wrap=True)
            if acct_txt
            else Text("—", style="dim", no_wrap=True)
        )
    model_strings: list[str] = []
    for member in ordered:
        model_text = ", ".join(member.models) or "—"
        if member.harness:
            h_short = display_harness_badge(member.harness)
            model_text = f"{h_short}/{model_text}" if model_text != "—" else h_short
        model_strings.append(model_text)
    model_cells = [Text(ms, style="dim", no_wrap=True) for ms in model_strings]
    calls_cells = [Text(f"{u.turns:,}", style="dim", no_wrap=True) for u in usages]
    tok_cells = [Text(format_token_count(u.total_tokens), no_wrap=True) for u in usages]
    cost_cells = [_format_cost_cell(details, u) for u in usages]

    h_member = app.tr("Member")
    h_role = app.tr("Role")
    h_acct = app.tr("Account")
    h_share = app.tr("Share")
    h_model = app.tr("Model")
    h_calls = app.tr("Calls")
    h_total = app.tr("Total")
    h_cost = app.tr("Est. cost")

    full_member_labels = [_format_member_label(m.workgroup, m.agent, app.language) for m in ordered]
    nat_member_w = max(
        display_cell_len(h_member),
        *(display_cell_len(lbl) for lbl in full_member_labels),
        1,
    )
    nat_role_w = max(display_cell_len(h_role), *(c.cell_len for c in role_cells), 1)
    nat_acct_w = (
        max(display_cell_len(h_acct), *(c.cell_len for c in acct_cells), 1)
        if show_account_col
        else 0
    )
    nat_model_w = max(display_cell_len(h_model), *(c.cell_len for c in model_cells), 1)

    # Profile 1: Full desktop table (`Member | Role | [Account |] Share | Model | Calls | Total | Est. cost`).
    full_share_col = _RigidColumn(
        h_share,
        [
            _format_share_bar(
                numer=u.cost_usd if use_cost_share else float(u.total_tokens),
                denom=denom,
                max_numer=max_numer,
                bar_color=bar_color,
                bar_width=_SHARE_BAR_WIDTH,
            )
            for u in usages
        ],
        justify="left",
    )
    calls_col = _RigidColumn(h_calls, calls_cells, justify="right")
    total_col = _RigidColumn(h_total, tok_cells, justify="right")
    cost_col = _RigidColumn(h_cost, cost_cells, justify="right")

    w_share_full = full_share_col.resolved_width()
    w_calls = calls_col.resolved_width()
    w_total = total_col.resolved_width()
    w_cost = cost_col.resolved_width()
    rigid_sum = w_share_full + w_calls + w_total + w_cost + nat_acct_w
    num_gaps = 7 if show_account_col else 6

    min_model_w = min(nat_model_w, 18)
    min_member_desktop_w = min(nat_member_w, 20 if show_account_col else 22)
    for gap in (2, 1):
        text_rem = budget - rigid_sum - gap * num_gaps
        if text_rem >= nat_role_w + min_model_w + min_member_desktop_w:
            role_w = nat_role_w
            rem_two = text_rem - role_w
            if rem_two >= nat_member_w + nat_model_w:
                member_w = nat_member_w
                model_w = nat_model_w
            else:
                model_w = min(nat_model_w, max(min_model_w, rem_two * 2 // 5))
                member_w = min(nat_member_w, rem_two - model_w)
                if rem_two - member_w > model_w:
                    model_w = min(nat_model_w, rem_two - member_w)
            fitted_labels = [
                _format_member_label(m.workgroup, m.agent, app.language, max_cells=member_w)
                for m in ordered
            ]
            eff_member_w = min(
                member_w,
                max(
                    display_cell_len(h_member),
                    *(display_cell_len(lbl) for lbl in fitted_labels),
                ),
            )
            table = Table(
                padding=(0, gap),
                collapse_padding=True,
                border_style="dim",
                header_style="bold dim",
                pad_edge=False,
                expand=False,
                box=None,
            )
            table.add_column(h_member, width=eff_member_w, no_wrap=True, overflow="ellipsis")
            table.add_column(h_role, width=role_w, no_wrap=True, overflow="ellipsis")
            if show_account_col:
                table.add_column(h_acct, width=nat_acct_w, no_wrap=True)
            table.add_column(h_share, width=w_share_full, no_wrap=True)
            table.add_column(h_model, width=model_w, no_wrap=True, overflow="ellipsis")
            table.add_column(h_calls, width=w_calls, justify="right", no_wrap=True)
            table.add_column(h_total, width=w_total, justify="right", no_wrap=True)
            table.add_column(h_cost, width=w_cost, justify="right", no_wrap=True)
            for idx, (lbl, r_cell, sh_cell, m_cell, cl_cell, tk_cell, cs_cell) in enumerate(
                zip(
                    fitted_labels,
                    role_cells,
                    full_share_col.cells,
                    model_cells,
                    calls_cells,
                    tok_cells,
                    cost_cells,
                    strict=True,
                )
            ):
                row_items: list[RenderableType] = [
                    Text(lbl, style=f"bold {COLOR_BLUE}", no_wrap=True),
                    r_cell,
                ]
                if show_account_col:
                    row_items.append(acct_cells[idx])
                row_items.extend((sh_cell, m_cell, cl_cell, tk_cell, cs_cell))
                table.add_row(*row_items)
            return [header, MaxWidthBlock(table, max_width=avail_width, indent=_BLOCK_INDENT)]

    # Profile 2: Medium-narrow single-row table (`Member | [Account |] Share | Tokens | Est. cost`).
    min_seat_member_w = min(
        nat_member_w,
        max(18, max((display_cell_len(m.agent) for m in ordered), default=12)),
    )
    for bar_w in (5, 3):
        share_cells = [
            _format_share_bar(
                numer=u.cost_usd if use_cost_share else float(u.total_tokens),
                denom=denom,
                max_numer=max_numer,
                bar_color=bar_color,
                bar_width=bar_w,
            )
            for u in usages
        ]
        compact_right: list[_RigidColumn] = []
        if show_account_col:
            compact_right.append(_RigidColumn(h_acct, acct_cells, justify="left"))
        compact_right.extend(
            (
                _RigidColumn(h_share, share_cells, justify="left"),
                _RigidColumn(app.tr("Tokens"), tok_cells, justify="right"),
                _RigidColumn(h_cost, cost_cells, justify="right"),
            )
        )
        compact_widths = [c.resolved_width() for c in compact_right]
        rem_member = budget - sum(compact_widths) - len(compact_right)
        if rem_member >= min_seat_member_w:
            fitted_labels = [
                _format_member_label(m.workgroup, m.agent, app.language, max_cells=rem_member)
                for m in ordered
            ]
            member_w = min(
                rem_member,
                max(
                    display_cell_len(h_member),
                    *(display_cell_len(lbl) for lbl in fitted_labels),
                ),
            )
            member_cells = [
                Text(lbl, style=f"bold {COLOR_BLUE}", no_wrap=True) for lbl in fitted_labels
            ]
            body: RenderableType = _build_single_label_table(
                label_header=h_member,
                label_cells=member_cells,
                label_width=member_w,
                right_cols=compact_right,
                right_widths=compact_widths,
                gap=1,
            )
            return [header, MaxWidthBlock(body, max_width=avail_width, indent=_BLOCK_INDENT)]

    # Profile 3: Ultra-narrow (`375px`) 2-line aligned rows keeping seat suffixes, `@account`, and all numbers intact.
    narrow_member_cells: list[ProseText] = []
    for m in ordered:
        raw_acct = member_accounts.get((m.workgroup, m.agent), "")
        acct_chip = (
            format_compact_account_handle(
                raw_acct,
                max_cells=min(16, max(9, budget // 2)),
                peer_labels=peer_labels,
            )
            if raw_acct
            else ""
        )
        name_budget = max(10, budget - display_cell_len(acct_chip) - 2) if acct_chip else budget
        lbl_str = _format_member_label(m.workgroup, m.agent, app.language, max_cells=name_budget)
        cell_line = ProseText()
        cell_line.append(lbl_str, style=f"bold {COLOR_BLUE}")
        if acct_chip:
            cell_line.append(f"  {acct_chip}", style=COLOR_SKY)
        narrow_member_cells.append(cell_line)

    body = _build_two_line_usage_rows(
        tr=app.tr,
        label_header=h_member,
        label_cells=narrow_member_cells,
        usages=usages,
        denom=denom,
        max_numer=max_numer,
        bar_color=bar_color,
        extra_col=calls_col,
        tok_cells=tok_cells,
        cost_cells=cost_cells,
        budget=budget,
    )
    return [header, MaxWidthBlock(body, max_width=avail_width, indent=_BLOCK_INDENT)]


def _render_rigid_columns_table(
    cols: Sequence[_RigidColumn],
    *,
    widths: Sequence[int],
    gap: int,
    header_style: str = "bold dim",
) -> Table:
    """Build a borderless `Table` whose columns are all explicitly width-locked."""
    table = Table(
        box=None,
        padding=(0, gap),
        collapse_padding=True,
        pad_edge=False,
        show_edge=False,
        expand=False,
        header_style=header_style,
    )
    for col, width in zip(cols, widths, strict=True):
        table.add_column(col.header, width=width, justify=col.justify, no_wrap=True)
    row_count = len(cols[0].cells) if cols else 0
    for row_idx in range(row_count):
        table.add_row(*(col.cells[row_idx] for col in cols))
    return table


def _build_single_label_table(
    *,
    label_header: str,
    label_cells: Sequence[Text],
    label_width: int,
    right_cols: Sequence[_RigidColumn],
    right_widths: Sequence[int],
    gap: int,
) -> Table:
    """Build a single-row table with one adaptive left label column and rigid right metric columns."""
    table = Table(
        padding=(0, gap),
        collapse_padding=True,
        border_style="dim",
        header_style="bold dim",
        pad_edge=False,
        expand=False,
        box=None,
    )
    table.add_column(label_header, width=label_width, no_wrap=True, overflow="ellipsis")
    for col, width in zip(right_cols, right_widths, strict=True):
        table.add_column(col.header, width=width, justify=col.justify, no_wrap=True)
    for row_idx, label_cell in enumerate(label_cells):
        table.add_row(label_cell, *(col.cells[row_idx] for col in right_cols))
    return table


def _build_two_line_usage_rows(
    *,
    tr: Callable[[str], str],
    label_header: str,
    label_cells: Sequence[ProseText],
    usages: Sequence[TokenUsage],
    denom: float,
    max_numer: float,
    bar_color: str,
    extra_col: _RigidColumn | None,
    tok_cells: Sequence[Text],
    cost_cells: Sequence[Text],
    budget: int,
) -> Group:
    """Build compact 2-line rows (`Identifier` on line 1, aligned rigid metrics on line 2)."""
    use_cost_share = bar_color == COLOR_GREEN
    lead = "  "
    line2_budget = max(22, budget - len(lead))

    tok_col = _RigidColumn(tr("Tokens"), tok_cells, justify="right")
    cost_col = _RigidColumn(tr("Est. cost"), cost_cells, justify="right")
    tail_cols: list[_RigidColumn] = (
        [extra_col, tok_col, cost_col] if extra_col is not None else [tok_col, cost_col]
    )
    tail_widths = [c.resolved_width() for c in tail_cols]

    chosen_gap = 1
    chosen_share_col: _RigidColumn | None = None
    chosen_share_w = 0
    for gap in (2, 1):
        fixed_tail = sum(tail_widths) + gap * len(tail_cols)
        for bar_w in (5, 4, 3, 2, 0):
            share_cells = [
                _format_share_bar(
                    numer=u.cost_usd if use_cost_share else float(u.total_tokens),
                    denom=denom,
                    max_numer=max_numer,
                    bar_color=bar_color,
                    bar_width=bar_w,
                )
                for u in usages
            ]
            cand_share = _RigidColumn(
                tr("Share"),
                share_cells,
                justify="right" if bar_w == 0 else "left",
            )
            sw = cand_share.resolved_width()
            if sw + fixed_tail <= line2_budget:
                chosen_gap = gap
                chosen_share_col = cand_share
                chosen_share_w = sw
                break
        if chosen_share_col is not None:
            break

    if chosen_share_col is None:
        pct_cells = [
            _format_share_bar(
                numer=u.cost_usd if use_cost_share else float(u.total_tokens),
                denom=denom,
                max_numer=max_numer,
                bar_color=bar_color,
                bar_width=0,
            )
            for u in usages
        ]
        chosen_share_col = _RigidColumn(tr("Share"), pct_cells, justify="right")
        chosen_share_w = chosen_share_col.resolved_width()
        # Drop `extra_col` only if an extreme 12-digit currency figure ever overflowed 4 metric columns.
        if (
            chosen_share_w + sum(tail_widths) + len(tail_cols) > line2_budget
            and extra_col is not None
        ):
            tail_cols = [tok_col, cost_col]
            tail_widths = [c.resolved_width() for c in tail_cols]

    metric_cols = [chosen_share_col, *tail_cols]
    metric_widths = [chosen_share_w, *tail_widths]
    justifies = [c.justify for c in metric_cols]

    lines: list[RenderableType] = [
        Text(label_header, style="bold dim", no_wrap=True),
        _format_aligned_metric_row(
            [Text(c.header, style="bold dim", no_wrap=True) for c in metric_cols],
            widths=metric_widths,
            justifies=justifies,
            gap=chosen_gap,
            lead=lead,
        ),
    ]
    for row_idx, label_cell in enumerate(label_cells):
        lines.append(label_cell)
        lines.append(
            _format_aligned_metric_row(
                [c.cells[row_idx] for c in metric_cols],
                widths=metric_widths,
                justifies=justifies,
                gap=chosen_gap,
                lead=lead,
            )
        )
    return Group(*lines)


def _format_aligned_metric_row(
    cells: Sequence[Text],
    *,
    widths: Sequence[int],
    justifies: Sequence[JustifyMethod],
    gap: int,
    lead: str = "  ",
) -> Text:
    """Assemble one fixed-column `Text` row with exact left/right cell padding."""
    row = Text(lead, no_wrap=True)
    spacer = " " * gap
    for idx, (cell, width, justify) in enumerate(zip(cells, widths, justifies, strict=True)):
        if idx > 0:
            row.append(spacer)
        pad = max(0, width - cell.cell_len)
        if justify == "right":
            if pad:
                row.append(" " * pad)
            row.append_text(cell)
        else:
            row.append_text(cell)
            if pad:
                row.append(" " * pad)
    return row


def _format_member_label(
    workgroup: str,
    agent: str,
    language: UiLanguage,
    *,
    max_cells: int | None = None,
) -> str:
    """Format `<workgroup>/<agent>`, compacting leading `sidecar-*`/group prefixes first when tight.

    Preserves the trailing seat identity (`watchdog-1-8`, `experimenter-1-12`, `knowledge-1-2`) so
    sibling seats and rotated generations never collapse into identical truncated prefixes.
    """
    wg_clean = workgroup.strip()
    agent_clean = agent.strip()
    if not wg_clean:
        return (
            agent_clean
            if max_cells is None
            else compact_author_badge(agent_clean, max_cells=max_cells)
        )

    wg_disp = localize_workgroup_name(wg_clean, language)
    full = f"{wg_disp} / {agent_clean}" if language == "zh" else f"{wg_clean}/{agent_clean}"
    if max_cells is None or display_cell_len(full) <= max_cells:
        return full

    candidates: list[str] = []
    if "/" in wg_clean:
        prefix, tail = wg_clean.split("/", 1)
        short_prefix = "sidecar" if prefix.startswith("sidecar-") else prefix
        tail_disp = localize_workgroup_name(tail, language)
        if language == "zh":
            candidates.append(f"{short_prefix}/{tail_disp} / {agent_clean}")
            candidates.append(f"{short_prefix}/{tail_disp}/{agent_clean}")
        else:
            candidates.append(f"{short_prefix}/{tail}/{agent_clean}")
        candidates.append(f"{short_prefix}/{agent_clean}")
        if language == "zh":
            candidates.append(f"{tail_disp}/{agent_clean}")
    else:
        if language == "zh":
            candidates.append(f"{wg_disp}/{agent_clean}")

    candidates.append(agent_clean)
    for cand in candidates:
        if display_cell_len(cand) <= max_cells:
            return cand
    return compact_author_badge(agent_clean, max_cells=max_cells)


def _layout_kpi_pills(pills: Sequence[Text], *, max_width: int) -> list[RenderableType]:
    """Pack atomic KPI pills into rows, allowing a single ultra-wide pill to wrap cleanly."""
    sep = "     "
    sep_len = len(sep)
    rows: list[RenderableType] = []
    cur = Text(no_wrap=True)
    cur_width = 0
    for pill in pills:
        pill_w = display_cell_len(pill.plain)
        if pill_w > max_width:
            if cur_width > 0:
                rows.append(cur)
                cur = Text(no_wrap=True)
                cur_width = 0
            wrapped = ProseText()
            wrapped.append_text(pill)
            rows.append(MaxWidthBlock(wrapped, max_width=max_width))
            continue
        needed = pill_w if cur_width == 0 else cur_width + sep_len + pill_w
        if cur_width > 0 and needed > max_width:
            rows.append(cur)
            cur = Text(no_wrap=True)
            cur.append_text(pill)
            cur_width = pill_w
        else:
            if cur_width > 0:
                cur.append(sep)
                cur_width += sep_len
            cur.append_text(pill)
            cur_width += pill_w
    if cur_width > 0:
        rows.append(cur)
    return rows


def _format_share_bar(
    *,
    numer: float,
    denom: float,
    max_numer: float,
    bar_color: str,
    bar_width: int = _SHARE_BAR_WIDTH,
) -> Text:
    """Format a Unicode 1/8th sparkbar scaled to `max_numer` alongside total share `%`."""
    ratio = min(1.0, max(0.0, numer / denom)) if denom > 0 else 0.0
    pct = ratio * 100.0
    if pct <= 0.0:
        pct_label = "   0%"
    elif pct < 0.1:
        pct_label = "<0.1%"
    elif pct < 10.0:
        pct_label = f"{pct:4.1f}%"
    else:
        pct_label = f"{pct:4.0f}%"

    if bar_width <= 0:
        return Text(pct_label.strip(), style="dim", no_wrap=True)

    rel = min(1.0, max(0.0, numer / max_numer)) if max_numer > 0 else 0.0
    eighths = max(1, round(rel * bar_width * 8)) if numer > 0 and max_numer > 0 else 0
    full_cells, rem_eighths = divmod(min(bar_width * 8, eighths), 8)
    partial_glyph = (
        _SHARE_BAR_EIGHTHS[rem_eighths] if rem_eighths and full_cells < bar_width else ""
    )
    bar_glyphs = "█" * full_cells + partial_glyph
    pad_spaces = " " * max(0, bar_width - full_cells - (1 if partial_glyph else 0))
    return Text.assemble(
        (bar_glyphs, bar_color),
        (f"{pad_spaces} {pct_label}", "dim"),
        no_wrap=True,
    )


def _format_cost_cell(details: ProgressDetails, usage: TokenUsage) -> Text:
    """Format a non-wrapping USD cost cell (`$1.32`, `Unpriced`, or `—`) for usage tables."""
    if usage.has_cost:
        return Text(
            format_usd(usage.cost_usd, partial=usage.unpriced_tokens > 0),
            style=f"bold {COLOR_GREEN}",
            no_wrap=True,
        )
    if usage.unpriced_tokens > 0:
        return Text(details.app.tr("Unpriced"), style=COLOR_AMBER, no_wrap=True)
    return Text("—", style="dim", no_wrap=True)
