# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure exploration-card data projection, metric selection, and frontier/Watchdog card builders.

Separates pure domain-to-card projection and coordinate math from Textual's
`ExplorationGraph` widget so metric scoring, zoom-tier card rows, lineage badges,
provisional frontier cards, and wrapped Watchdog chain cards have zero Textual or
`WorkProgressApp` dependencies.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path

from rich.text import Text

from forersi.config import UiLanguage
from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    MeasuredBaseline,
    comparison_key,
    improvement_percent,
    relative_improvement_percent,
    resolve_parent_metric_anchors,
)
from forersi.ui.tui.work_progress.graphs.canvas_geometry import ARROWHEAD, node_midpoint
from forersi.ui.tui.work_progress.graphs.dag_layout import (
    BOX_WIDTH,
    CANVAS_PAD_X,
    CANVAS_PAD_Y,
    CARD_HEIGHT,
    GUTTER_WIDTH,
    MAX_BASELINE_CARD_METRIC_ROWS,
    MAX_CARD_METRIC_ROWS,
    MAX_ELASTIC_BOX_WIDTH,
    ROW_GAP,
    WATCHDOG_BOX_WIDTH,
    WATCHDOG_CARD_HEIGHT,
    WATCHDOG_GUTTER_WIDTH,
    CardMetricRow,
    GraphNode,
    RenderedCard,
    abbreviate_metric_name,
    cell_width,
    compact_condition_label,
    filter_distinct_reference_measurements,
    format_card_delta,
    format_card_metric,
    format_compact_metric_row,
    format_node_sessions_card_row,
    format_parent_lineage_tag,
    layout_card_rows,
    measure_card_natural_width,
    nodes_equal,
    select_card_measurements,
)
from forersi.ui.tui.work_progress.graphs.dag_wire_grid import DagWireGrid
from forersi.ui.tui.work_progress.graphs.sidecar_graphs import extract_watchdog_review_number
from forersi.ui.tui.work_progress.i18n import (
    ACTIVE_STATUSES,
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_ROSE,
    COLOR_SKY,
    DisplayStatus,
    LiveItemSubphase,
    compact_provisional_owner_badge,
    gain_tier,
    gain_tier_styles,
    measurement_parent_gains,
    translate,
)
from forersi.ui.tui.work_progress.session.node_projection import (
    ProvisionalNode,
    resolve_provisional_visual,
)
from forersi.ui.tui.work_progress.session.node_timing import (
    NodePhaseTimings,
    format_card_phase_breakdown_row,
    provisional_timing_signature,
)
from forersi.ui.tui.work_progress.session.subworkflows import NodeInnerSession
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, format_minute_duration

__all__ = [
    "NodeHeaderMeta",
    "ZoomMetrics",
    "body_rows_cache_key",
    "build_card_footer",
    "build_card_metric_or_stage_rows",
    "build_lineage_badge",
    "build_mini_card_rails",
    "build_provisional_cards",
    "build_watchdog_chain_cards",
    "compact_card_status_label",
    "compute_topological_depths",
    "format_zoom_card_body_rows",
]


@dataclass(frozen=True, slots=True)
class ZoomMetrics:
    """Resolved card, gutter, and Watchdog chain geometry for one discrete zoom percentage."""

    zoom_percent: int
    scale: float
    is_mini: bool
    is_compact: bool
    min_box_width: int
    max_box_width: int
    gutter_width: int
    column_step: int
    card_height: int
    watchdog_box_width: int
    watchdog_gutter: int
    watchdog_height: int
    row_gap: int

    @classmethod
    def for_zoom(cls, zoom_percent: int) -> ZoomMetrics:
        """Compute canonical card and gutter geometry for `zoom_percent`."""
        scale = zoom_percent / 100
        is_mini = zoom_percent <= 50
        is_compact = zoom_percent < 100
        if zoom_percent == 50:
            min_box_width = 26
        elif zoom_percent == 75:
            min_box_width = 36
        else:
            min_box_width = BOX_WIDTH * zoom_percent // 100
        max_box_width = min_box_width if is_compact else MAX_ELASTIC_BOX_WIDTH * zoom_percent // 100
        gutter_width = 7 if is_mini else (9 if is_compact else max(7, round(GUTTER_WIDTH * scale)))
        card_height = 3 if is_mini else (4 if is_compact else max(4, round(CARD_HEIGHT * scale)))
        return cls(
            zoom_percent=zoom_percent,
            scale=scale,
            is_mini=is_mini,
            is_compact=is_compact,
            min_box_width=min_box_width,
            max_box_width=max_box_width,
            gutter_width=gutter_width,
            column_step=min_box_width + gutter_width,
            card_height=card_height,
            watchdog_box_width=max(18, round(WATCHDOG_BOX_WIDTH * scale)),
            watchdog_gutter=4 if is_mini else max(5, round(WATCHDOG_GUTTER_WIDTH * scale)),
            watchdog_height=WATCHDOG_CARD_HEIGHT,
            row_gap=1 if scale <= 1 else max(1, round(ROW_GAP * scale)),
        )


@dataclass(frozen=True, slots=True)
class NodeHeaderMeta:
    """Single-pass per-node header, status, and anti-jitter reserved timing metadata."""

    status: DisplayStatus | None
    phase_status: DisplayStatus | None
    subphase: LiveItemSubphase | None
    color: str
    glyph: str
    raw_label: str
    status_label: str
    status_total_label: str
    reserved_status: str
    timings: NodePhaseTimings


def compute_topological_depths(items: Sequence[ExplorationItem]) -> dict[str, int]:
    """Return topological column depths for `items` and any external parent IDs."""
    parent_graph: dict[str, list[str]] = {
        item.exploration_id: list(
            dict.fromkeys(
                pid for pid in item.parent_exploration_ids if pid and pid != item.exploration_id
            )
        )
        for item in items
        if item.exploration_id is not None
    }
    depths: dict[str, int] = {}
    for key in TopologicalSorter(parent_graph).static_order():
        for pid in parent_graph.get(key, ()):
            depths.setdefault(pid, 0)
        depths[key] = max(
            (depths.get(pid, -1) + 1 for pid in parent_graph.get(key, ())),
            default=0,
        )
    return depths


def compact_card_status_label(
    raw_label: str,
    *,
    language: UiLanguage,
    zoom_percent: int,
) -> str:
    """Shorten verbose English status phrases on compact cards while keeping `(Paused)`."""
    if language == "zh" or zoom_percent >= 100:
        return raw_label
    for full_prefix, short_prefix in (
        ("Queued for experiment", "Queued for eval"),
        ("Queued for review", "Review queued"),
        ("Awaiting conclusion", "To conclude"),
        ("Experimenting (", "Eval ("),
        ("Reviewing (", "Review ("),
    ):
        if raw_label.startswith(full_prefix):
            return short_prefix + raw_label.removeprefix(full_prefix)
    return raw_label


def build_lineage_badge(
    key: str,
    item: ExplorationItem | None,
    *,
    status_label: str,
    glyph: str,
    box_width: int,
    zoom_percent: int,
    language: UiLanguage,
) -> tuple[str, str]:
    """Return `(badge_text, style)` showing `Baseline` on `#0` or parent `#ID`s on child nodes."""
    if zoom_percent <= 50:
        return ("", "dim")
    if key == BASELINE_ID:
        return (translate("Baseline", language), "dim")
    if item is None or not item.parent_exploration_ids:
        return ("", "dim")
    left_cells = cell_width(f"{glyph} {status_label}".strip())
    if zoom_percent < 100:
        if len(item.parent_exploration_ids) <= 1:
            return ("", "dim")
        compact_budget = box_width - 4 - left_cells - 2
        if compact_budget < 4:
            return ("", "dim")
        parents = [f"#{pid}" for pid in item.parent_exploration_ids if pid]
        candidates = [
            " ".join(parents[:3]) if len(parents) <= 3 else f"{parents[0]} {parents[1]} …",
            f"{parents[0]} …" if len(parents) > 1 else parents[0],
        ]
        for cand in candidates:
            if cell_width(cand) <= compact_budget:
                return (cand, "dim")
        return ("", "dim")
    max_cells = max(4, box_width - 4 - left_cells - 3)
    return (
        format_parent_lineage_tag(
            item.parent_exploration_ids,
            max_cells=max_cells,
            language=language,
        ),
        "dim",
    )


def _build_card_metric_row(
    item: ExplorationItem,
    measurement: ExperimentMetricResult,
    *,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
    multi_condition: bool,
    language: UiLanguage,
) -> tuple[CardMetricRow, float | None]:
    """Build one card metric row led by its net delta vs the strongest measured parent.

    Falls back to `#0` when the node descends straight from `#0` or no non-`#0` ancestor
    measured this metric. Colors derive from the very delta shown (`gain_tier`), so a row can
    never read green while it regressed against its parent; when that anchor is a non-`#0`
    parent the row also carries the quiet cumulative change vs `#0`. Returns `(row, primary_gain)`.
    """
    is_reference = measurement.status == "reference"
    key = comparison_key(measurement)
    condition = (
        measurement.scope.strip()
        if (measurement.scope and measurement.scope.strip().lower() != "global")
        else ""
    ) or (compact_condition_label(measurement.condition) if multi_condition else "")
    metric = abbreviate_metric_name(measurement.metric, language)
    primary_gain: float | None = None
    base_gain: float | None = None
    anchor_id = ""
    if item.exploration_id != BASELINE_ID:
        base_gain = improvement_percent(
            measurement, baselines.get(key), allow_reference=is_reference
        )
        strongest = resolve_parent_metric_anchors(
            item,
            key,
            items_by_id,
            same_run_controls=measurement.parents,
            allow_reference=is_reference,
            candidate_is_reference=is_reference,
        ).strongest_parent
        parent_gain = (
            relative_improvement_percent(measurement, strongest.value, allow_reference=is_reference)
            if strongest is not None
            else None
        )
        if strongest is not None and parent_gain is not None:
            primary_gain, anchor_id = parent_gain, strongest.resolved_id
        elif base_gain is not None:
            primary_gain, anchor_id = base_gain, BASELINE_ID
        elif fallback_gains := measurement_parent_gains(
            item,
            measurement,
            baselines=baselines,
            items_by_id=items_by_id,
            allow_reference=is_reference,
        ):
            primary_gain = min(fallback_gains)
    value_style, delta_style = gain_tier_styles(
        gain_tier(primary_gain, base_gain), is_reference=is_reference
    )
    show_baseline_delta = base_gain is not None and anchor_id not in ("", BASELINE_ID)
    baseline_delta_style = (
        gain_tier_styles(gain_tier(base_gain, base_gain), is_reference=is_reference)[1]
        .removeprefix("bold ")
        .strip()
        if show_baseline_delta
        else "dim"
    )
    row = CardMetricRow(
        condition=condition,
        metric=metric,
        value=measurement.value,
        unit=measurement.unit,
        delta=(
            format_card_delta(measurement.direction, primary_gain)
            if primary_gain is not None
            else ""
        ),
        anchor_id=anchor_id,
        baseline_delta=(
            format_card_delta(measurement.direction, base_gain)
            if show_baseline_delta and base_gain is not None
            else ""
        ),
        value_style=value_style,
        delta_style=delta_style,
        baseline_delta_style=baseline_delta_style,
    )
    return row, primary_gain


def build_card_metric_or_stage_rows(
    item: ExplorationItem,
    status: DisplayStatus | None,
    *,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
    language: UiLanguage,
    inactive_label: str | None = None,
) -> tuple[CardMetricRow | Text, ...]:
    """Return up to three metric rows (eight on `#0`) or a non-redundant failure/stop notice."""
    valid_measured = [m for m in item.measurements if m.status == "valid" and m.value is not None]
    reference_measured = filter_distinct_reference_measurements(
        valid_measured,
        [m for m in item.measurements if m.status == "reference" and m.value is not None],
    )
    failed_count = sum(1 for m in item.measurements if m.status == "failed")
    multi_condition = _has_multiple_conditions(item, baselines)
    is_baseline = item.exploration_id == BASELINE_ID

    if valid_measured or reference_measured:
        condition_rank: dict[str, int] = {}
        for idx, key in enumerate(baselines):
            cond_key = compact_condition_label(key[0]) or key[0]
            condition_rank.setdefault(cond_key, idx)

        def order_key(measurement: ExperimentMetricResult, seq: int) -> tuple[int, int]:
            cond_key = compact_condition_label(measurement.condition) or measurement.condition
            return (condition_rank.get(cond_key, len(condition_rank)), seq)

        def build_row(measurement: ExperimentMetricResult) -> tuple[CardMetricRow, float | None]:
            return _build_card_metric_row(
                item,
                measurement,
                baselines=baselines,
                items_by_id=items_by_id,
                multi_condition=multi_condition,
                language=language,
            )

        if is_baseline:
            return _select_baseline_card_rows(
                valid_measured=valid_measured,
                reference_measured=reference_measured,
                baselines=baselines,
                items_by_id=items_by_id,
                condition_rank=condition_rank,
                build_row=build_row,
            )

        moving_rows: list[tuple[tuple[int, int], CardMetricRow]] = []
        flat_rows: list[tuple[tuple[int, int], CardMetricRow]] = []
        row_seq = 0
        if valid_measured:
            for measurement in select_card_measurements(
                valid_measured, baselines, is_baseline=False
            ):
                row, gain = build_row(measurement)
                entry = (order_key(measurement, row_seq), row)
                row_seq += 1
                (flat_rows if (gain is not None and abs(gain) <= 0.05) else moving_rows).append(
                    entry
                )

        ref_rows: list[tuple[tuple[int, int], CardMetricRow]] = []
        if reference_measured and len(moving_rows) < MAX_CARD_METRIC_ROWS:
            valid_conds = {
                compact_condition_label(m.condition) or m.condition for m in valid_measured
            }
            candidate_refs = (
                [
                    m
                    for m in reference_measured
                    if (compact_condition_label(m.condition) or m.condition) not in valid_conds
                ]
                if valid_measured
                else reference_measured
            )
            ref_budget = MAX_CARD_METRIC_ROWS - len(moving_rows) - (1 if flat_rows else 0)
            if ref_budget <= 0 and not moving_rows:
                ref_budget = 2
            if candidate_refs and ref_budget > 0:
                for measurement in select_card_measurements(
                    candidate_refs,
                    baselines,
                    is_baseline=False,
                    max_rows=ref_budget,
                    allow_reference=True,
                ):
                    ref_rows.append((order_key(measurement, row_seq), build_row(measurement)[0]))
                    row_seq += 1
        picked_rows = [*moving_rows, *ref_rows, *flat_rows][:MAX_CARD_METRIC_ROWS]
        picked_rows.sort(key=lambda pair: pair[0])
        return tuple(row for _, row in picked_rows)

    if failed_count:
        if status in ("pending_confirmation", "approved", "exploring"):
            return (Text(translate("Revising for retry", language), style=COLOR_BLUE),)
        if is_baseline and status == "mature":
            return (
                Text(
                    translate("Default config OOM (see child control)", language),
                    style=COLOR_AMBER,
                ),
            )
        template = "Baseline failed ({count})" if is_baseline else "Evaluation failed ({count})"
        return (Text(translate(template, language).format(count=failed_count), style=COLOR_ROSE),)

    if item.branch_stop_reason and not inactive_label:
        return (Text(translate("Stopped", language), style="dim"),)
    return ()


def build_card_footer(
    item: ExplorationItem | None,
    status: DisplayStatus | None,
    *,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
    language: UiLanguage,
    inactive_label: str | None = None,
) -> Text:
    """Return a 1-line summary joining `item`'s colored metric or stage rows for `Overview`."""
    footer = Text(no_wrap=True)
    if item is None:
        return footer
    for row in build_card_metric_or_stage_rows(
        item,
        status,
        baselines=baselines,
        items_by_id=items_by_id,
        language=language,
        inactive_label=inactive_label,
    ):
        part = format_compact_metric_row(row) if isinstance(row, CardMetricRow) else row
        if not part.plain:
            continue
        if footer.plain:
            footer.append("   ")
        footer.append_text(part)
    return footer


def build_mini_card_rails(
    key: str,
    item: ExplorationItem | None,
    *,
    status: DisplayStatus | None,
    status_label: str,
    glyph: str,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
    language: UiLanguage,
) -> tuple[str, str, str]:
    """Return `(header_left, header_right, header_right_style)` for `50%` 3-row mini cards."""
    left = f"#{key} {glyph}".strip()
    if item is None:
        return (left, "", "dim")
    if key == BASELINE_ID:
        return (left, translate("Baseline", language), "dim")

    reference_measured = [
        m for m in item.measurements if m.status == "reference" and m.value is not None
    ]
    for status_name in ("valid", "reference"):
        measured = [m for m in item.measurements if m.status == status_name and m.value is not None]
        if not measured:
            continue
        lead = select_card_measurements(
            measured,
            baselines,
            is_baseline=False,
            max_rows=1,
            allow_reference=status_name == "reference",
        )[0]
        row, gain = _build_card_metric_row(
            item,
            lead,
            baselines=baselines,
            items_by_id=items_by_id,
            multi_condition=False,
            language=language,
        )
        moving = gain is not None and abs(gain) > 0.05
        if moving or status_name == "reference" or not reference_measured:
            if row.delta:
                return (left, row.delta, row.delta_style)
            return (left, format_card_metric(row.value, row.unit, sig_figs=3), row.value_style)
    if any(m.status == "failed" for m in item.measurements):
        return (left, translate("Failed", language), COLOR_ROSE)
    if len(item.parent_exploration_ids) >= 2:
        parents = item.parent_exploration_ids
        merge_tag = (
            " ".join(f"#{pid}" for pid in parents[:2]) if len(parents) <= 2 else f"#{parents[0]} …"
        )
        return (left, merge_tag, "dim")
    if status in ACTIVE_STATUSES or status == "queued_for_experiment":
        return (left, status_label, "dim")
    return (left, "", "dim")


def body_rows_cache_key(
    item: ExplorationItem,
    *,
    status: DisplayStatus | None,
    box_width: int,
    language: UiLanguage,
    show_live_progress: bool,
    timings: NodePhaseTimings,
    node_sessions: Sequence[NodeInnerSession],
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    total_item_count: int,
) -> tuple[object, ...]:
    """Build a deterministic hash key for full-detail card body rows."""
    baseline_sig = tuple(
        (k, b.value, b.source.exploration_id) for k, b in sorted(baselines.items())
    )
    meas_sig = tuple(
        (
            m.condition,
            m.metric,
            m.value,
            m.unit,
            m.direction,
            m.status,
            tuple((p.exploration_id, p.value) for p in m.parents),
        )
        for m in item.measurements
    )
    return (
        item.exploration_id,
        item.status,
        item.branch_stop_reason,
        item.cleanup_pending,
        item.estimated_seconds,
        tuple(item.parent_exploration_ids),
        meas_sig,
        status,
        box_width,
        language,
        show_live_progress,
        timings.display_signature(),
        tuple(node_sessions),
        baseline_sig,
        total_item_count if item.exploration_id == BASELINE_ID else 0,
    )


def format_zoom_card_body_rows(
    *,
    zoom_percent: int,
    status: DisplayStatus | None,
    timings: NodePhaseTimings,
    metric_or_stage_rows: Sequence[CardMetricRow | Text],
    node_sessions: Sequence[NodeInnerSession],
    box_width: int,
    language: UiLanguage,
) -> tuple[Text, ...]:
    """Lay out pre-selected metric/stage, timing, and inner-session rows for `zoom_percent` and `box_width`."""
    if zoom_percent <= 50:
        return ()
    inner_width = max(12, box_width - 4)
    muted = status in ("retired", "rejected")
    if zoom_percent < 100:
        if node_sessions:
            return (
                format_node_sessions_card_row(
                    node_sessions,
                    language=language,
                    inner_width=inner_width,
                ),
            )
        metric_or_alert = layout_card_rows(metric_or_stage_rows, inner_width=inner_width)
        if metric_or_alert:
            return metric_or_alert[:1]
        phase_row = format_card_phase_breakdown_row(
            timings,
            status=status,
            language=language,
            inner_width=inner_width,
            muted=muted,
        )
        return (phase_row,) if phase_row is not None else ()

    phase_row = format_card_phase_breakdown_row(
        timings,
        status=status,
        language=language,
        inner_width=inner_width,
        muted=muted,
    )
    detail_rows = layout_card_rows(metric_or_stage_rows, inner_width=inner_width)
    rows: list[Text] = []
    if node_sessions:
        rows.append(
            format_node_sessions_card_row(
                node_sessions,
                language=language,
                inner_width=inner_width,
            )
        )
    if phase_row is not None:
        rows.append(phase_row)
    rows.extend(detail_rows)
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class _ProvisionalCardDraft:
    """Prepared provisional card display attributes before anchoring x/y coordinates."""

    node: ProvisionalNode
    working: bool
    color: str
    glyph: str
    status_label: str
    duration_label: str
    sub_tag: str
    timing_signature: tuple[bool, int]


def build_provisional_cards(
    provisional_nodes: Sequence[ProvisionalNode],
    *,
    selected: GraphNode | None,
    positions: Mapping[object, tuple[int, int]],
    heights: Mapping[object, int],
    depths: Mapping[object, int],
    column_widths: Mapping[int, int],
    statuses: Mapping[str, DisplayStatus],
    by_id: Mapping[str, ExplorationItem],
    wires: DagWireGrid,
    zoom: ZoomMetrics,
    live: bool,
    completed: bool,
    language: UiLanguage,
    viewport_cap: int | None,
    resolve_timing: Callable[[ProvisionalNode], tuple[int, bool]],
) -> tuple[list[RenderedCard], int, int]:
    """Build positioned 3-row provisional cards beside the frontier and return `(cards, right, bottom)`."""
    prov_height = 3
    prov_max_width = (
        min(zoom.max_box_width, viewport_cap) if viewport_cap is not None else zoom.max_box_width
    )
    prov_min_width = min(zoom.min_box_width, prov_max_width)
    compact_card = prov_max_width < 38
    header_left = (
        "New"
        if ((zoom.is_mini or prov_max_width < 34) and language != "zh")
        else translate("New node", language)
    )
    left_cells = cell_width(header_left)

    prepared: list[_ProvisionalCardDraft] = []
    prov_col_width = prov_min_width
    for pnode in provisional_nodes:
        vis = resolve_provisional_visual(
            pnode,
            live=live,
            completed=completed,
            language=language,
            mini=zoom.is_mini,
            compact_card=compact_card,
        )
        elapsed_s, has_elapsed = resolve_timing(pnode)
        dur_label = format_minute_duration(elapsed_s) if has_elapsed else ""
        timing_sig = provisional_timing_signature(elapsed_s, has_elapsed=has_elapsed)
        sub_parts: list[str] = []
        if pnode.parent_anchor_ids and not zoom.is_mini:
            sub_parts.append(
                format_parent_lineage_tag(pnode.parent_anchor_ids, max_cells=14, language=language)
            )
        if vis.working and pnode.active_subagents > 0 and not zoom.is_mini:
            sub_parts.append(
                translate("sub {active}/{limit}", language).format(
                    active=pnode.active_subagents,
                    limit=pnode.max_subagents,
                )
                if pnode.max_subagents is not None and pnode.max_subagents > 0
                else translate("sub {active}", language).format(active=pnode.active_subagents)
            )
        sub_tag = "  ".join(part for part in sub_parts if part)
        if not zoom.is_mini and prov_min_width < prov_max_width:
            owner_preview = compact_provisional_owner_badge(
                pnode.agent,
                pnode.model,
                max_cells=max(6, prov_max_width - left_cells - 9),
            )
            reserved_dur = (
                (dur_label if cell_width(dur_label) > 6 else "9h 59m") if vis.working else dur_label
            )
            reserved_status = (
                f"{vis.card_label}  {reserved_dur}" if reserved_dur else vis.card_label
            )
            natural_w = measure_card_natural_width(
                id_prefix="",
                title="",
                status_glyph=vis.glyph,
                status_label=reserved_status,
                lineage_tag=sub_tag,
                owner_tag=owner_preview,
                body_rows=(),
                min_width=prov_min_width,
                max_width=prov_max_width,
                header_left=header_left,
            )
            prov_col_width = max(prov_col_width, natural_w)
        prepared.append(
            _ProvisionalCardDraft(
                node=pnode,
                working=vis.working,
                color=vis.color,
                glyph=vis.glyph,
                status_label=vis.card_label,
                duration_label=dur_label,
                sub_tag=sub_tag,
                timing_signature=timing_sig,
            )
        )

    prov_x, start_y = _anchor_provisional_origin(
        provisional_nodes,
        positions=positions,
        heights=heights,
        depths=depths,
        column_widths=column_widths,
        statuses=statuses,
        by_id=by_id,
        wires=wires,
        prov_height=prov_height,
        zoom=zoom,
    )
    right_budget = max(6, prov_col_width - left_cells - 9)
    cards: list[RenderedCard] = []
    cursor_y = start_y
    for draft in prepared:
        cards.append(
            RenderedCard(
                node=draft.node,
                x=prov_x,
                y=cursor_y,
                height=prov_height,
                selected=nodes_equal(draft.node, selected),
                color=draft.color,
                muted=False,
                id_prefix="",
                title="",
                status_label=draft.status_label,
                status_glyph=draft.glyph,
                lineage_tag=draft.sub_tag,
                lineage_style="dim",
                body_rows=(),
                working=draft.working,
                width=prov_col_width,
                mini=False,
                header_left=header_left,
                header_right=compact_provisional_owner_badge(
                    draft.node.agent,
                    draft.node.model,
                    max_cells=right_budget,
                ),
                header_right_style="dim",
                title_lines=(),
                raw_status_label=draft.status_label,
                status_total_label=draft.duration_label,
                timing_display_sig=draft.timing_signature,
            )
        )
        cursor_y += prov_height + zoom.row_gap

    prov_bottom = cursor_y - zoom.row_gap if prepared else 0
    return cards, prov_x + prov_col_width + CANVAS_PAD_X, prov_bottom


def build_watchdog_chain_cards(
    watchdog_reports: Sequence[Path],
    *,
    selected_report: Path | None,
    dag_width: int,
    dag_bottom: int,
    viewport_width: int,
    zoom: ZoomMetrics,
    language: UiLanguage,
    wires: DagWireGrid,
) -> tuple[list[RenderedCard], int, int]:
    """Build wrapped Watchdog chain cards, route connectors onto `wires`, and return `(cards, w, h)`."""
    box_w = zoom.watchdog_box_width
    gutter = zoom.watchdog_gutter
    card_h = zoom.watchdog_height
    chain_y = dag_bottom + 2 if dag_bottom else CANVAS_PAD_Y
    wd_x0 = CANVAS_PAD_X + 3
    wd_step = box_w + gutter
    wd_row_step = card_h + 2
    min_two_col_span = wd_x0 + 2 * box_w + gutter + CANVAS_PAD_X + 2
    if dag_width > 0:
        target_span = max(dag_width, min_two_col_span)
    else:
        target_span = max(viewport_width, wd_x0 + 4 * wd_step - gutter + CANVAS_PAD_X + 2)
    usable_span = max(box_w, target_span - wd_x0 - CANVAS_PAD_X - 2)
    wd_cols = max(2, (usable_span + gutter) // wd_step)

    published_label = translate("Published", language)
    title_tmpl = translate("Watchdog #{number}", language)
    review_tmpl = translate("Review #{number}", language)
    cards: list[RenderedCard] = []
    prev_card_right = 0
    prev_row_y = chain_y
    for index, report_path in enumerate(watchdog_reports):
        row_idx, col_idx = divmod(index, wd_cols)
        x = wd_x0 + col_idx * wd_step
        row_y = chain_y + row_idx * wd_row_step
        number = extract_watchdog_review_number(report_path, fallback=index + 1)
        cards.append(
            RenderedCard(
                node=report_path,
                x=x,
                y=row_y,
                height=card_h,
                selected=report_path == selected_report,
                color=COLOR_SKY,
                muted=False,
                id_prefix="",
                title=title_tmpl.format(number=number),
                status_label=review_tmpl.format(number=number),
                status_glyph="✓",
                lineage_tag=published_label,
                lineage_style="dim",
                body_rows=(),
                working=False,
                width=box_w,
                mini=True,
                header_left="✓",
                header_right="",
                header_right_style="dim",
            )
        )
        wire_y = node_midpoint(row_y, card_h)
        if col_idx > 0:
            prev_end = x - gutter
            arrow_x = x - 2
            wires.set_arrow(arrow_x, wire_y, ARROWHEAD, set())
            wires.draw_routed_edge((prev_end, wire_y), (arrow_x - 1, wire_y), prev_end + 2, set())
        elif index > 0:
            wires.draw_wrapped_chain_turn(
                prev_right_x=prev_card_right,
                prev_wire_y=node_midpoint(prev_row_y, card_h),
                gap_y=prev_row_y + card_h,
                turn_left_x=wd_x0 - 4,
                wire_y=wire_y,
                arrow_x=x - 2,
                pairs=set(),
            )
        prev_card_right = x + box_w
        prev_row_y = row_y

    used_cols = min(len(watchdog_reports), wd_cols)
    num_rows = (len(watchdog_reports) + wd_cols - 1) // wd_cols
    wrap_pad = 2 if num_rows > 1 else 0
    total_width = wd_x0 + (used_cols - 1) * wd_step + box_w + wrap_pad + CANVAS_PAD_X
    total_height = chain_y + (num_rows - 1) * wd_row_step + card_h + CANVAS_PAD_Y
    return cards, total_width, total_height


def _has_multiple_conditions(
    item: ExplorationItem,
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
) -> bool:
    """Return whether `baselines` or `item` span multiple distinct benchmark conditions."""
    conditions = {compact_condition_label(key[0]) for key in baselines if key[0].strip()}
    conditions.update(
        compact_condition_label(m.condition) for m in item.measurements if m.condition.strip()
    )
    conditions.discard("")
    return len(conditions) > 1


def _select_baseline_card_rows(
    *,
    valid_measured: Sequence[ExperimentMetricResult],
    reference_measured: Sequence[ExperimentMetricResult],
    baselines: Mapping[ComparisonKey, MeasuredBaseline],
    items_by_id: Mapping[str, ExplorationItem],
    condition_rank: Mapping[str, int],
    build_row: Callable[[ExperimentMetricResult], tuple[CardMetricRow, float | None]],
) -> tuple[CardMetricRow | Text, ...]:
    """Choose up to `MAX_BASELINE_CARD_METRIC_ROWS` valid + reference rows for `#0`."""
    condition_priority: dict[str, tuple[int, int]] = {}
    if len(condition_rank) > 3:
        pos_nodes: dict[str, set[str]] = defaultdict(set)
        moved_nodes: dict[str, set[str]] = defaultdict(set)
        for other in items_by_id.values():
            oid = other.exploration_id
            if not oid or oid == BASELINE_ID:
                continue
            for om in other.measurements:
                ck = compact_condition_label(om.condition) or om.condition
                if om.status == "reference" and om.value is not None:
                    moved_nodes[ck].add(oid)
                elif om.status == "valid" and om.value is not None:
                    og = improvement_percent(om, baselines.get(comparison_key(om)))
                    if og is not None and abs(og) > 0.05:
                        moved_nodes[ck].add(oid)
                        if og > 0.05:
                            pos_nodes[ck].add(oid)
        condition_priority = {
            ck: (len(pos_nodes[ck]), len(moved_nodes[ck])) for ck in condition_rank
        }
    baseline_rows: list[CardMetricRow | Text] = []
    if valid_measured:
        chosen_base_valid = select_card_measurements(
            valid_measured,
            baselines,
            is_baseline=True,
            max_rows=5,
            condition_priority=condition_priority or None,
        )
        baseline_rows.extend(build_row(m)[0] for m in chosen_base_valid)
    if reference_measured and len(baseline_rows) < MAX_BASELINE_CARD_METRIC_ROWS:
        valid_headline_metrics = {m.metric for m in valid_measured}
        primary_base_refs = [m for m in reference_measured if m.metric in valid_headline_metrics]
        chosen_base_ref = select_card_measurements(
            primary_base_refs or reference_measured,
            baselines,
            is_baseline=True,
            max_rows=MAX_BASELINE_CARD_METRIC_ROWS - len(baseline_rows),
            allow_reference=True,
        )
        baseline_rows.extend(build_row(m)[0] for m in chosen_base_ref)
    return tuple(baseline_rows)


def _anchor_provisional_origin(
    provisional_nodes: Sequence[ProvisionalNode],
    *,
    positions: Mapping[object, tuple[int, int]],
    heights: Mapping[object, int],
    depths: Mapping[object, int],
    column_widths: Mapping[int, int],
    statuses: Mapping[str, DisplayStatus],
    by_id: Mapping[str, ExplorationItem],
    wires: DagWireGrid,
    prov_height: int,
    zoom: ZoomMetrics,
) -> tuple[int, int]:
    """Compute non-overlapping `(prov_x, start_y)` for provisional cards beside the active frontier."""
    if not positions:
        return CANVAS_PAD_X, CANVAS_PAD_Y

    provisional_gap = (
        4 if zoom.is_mini else (5 if zoom.is_compact else max(6, round(7 * zoom.scale)))
    )
    explicit_anchor_keys = [
        pid for pnode in provisional_nodes for pid in pnode.parent_anchor_ids if pid in positions
    ]
    active_keys = [
        k
        for k in positions
        if isinstance(k, str)
        and (statuses.get(k) in ACTIVE_STATUSES or statuses.get(k) == "queued_for_experiment")
        and not (by_id.get(k) is not None and by_id[k].branch_stop_reason)
    ]
    if explicit_anchor_keys:
        deepest = max(depths[k] for k in explicit_anchor_keys)
        anchor_keys = [k for k in explicit_anchor_keys if depths[k] == deepest]
    elif active_keys:
        deepest = max(depths[k] for k in active_keys)
        anchor_keys = [k for k in active_keys if depths[k] == deepest]
    else:
        mature_keys = [k for k in positions if isinstance(k, str) and statuses.get(k) == "mature"]
        if mature_keys:
            deepest = max(depths[k] for k in mature_keys)
            anchor_keys = [k for k in mature_keys if depths[k] == deepest]
        else:
            anchor_keys = [k for k in positions if isinstance(k, str)]

    anchor_mids = [node_midpoint(positions[k][1], heights[k]) for k in anchor_keys] or [
        CANVAS_PAD_Y
    ]
    total_prov_h = (
        len(provisional_nodes) * prov_height + max(0, len(provisional_nodes) - 1) * zoom.row_gap
    )
    anchor_mid_y = round(sum(anchor_mids) / len(anchor_mids))
    start_y = max(CANVAS_PAD_Y, anchor_mid_y - total_prov_h // 2)
    band_top = start_y - zoom.row_gap
    band_bottom = start_y + total_prov_h + zoom.row_gap

    band_right_edge = max(
        (positions[k][0] + column_widths[depths[k]] for k in anchor_keys),
        default=CANVAS_PAD_X,
    )
    for key, (kx, ky) in positions.items():
        if ky < band_bottom and (ky + heights[key]) > band_top:
            band_right_edge = max(band_right_edge, kx + column_widths[depths[key]])
    band_right_edge = max(band_right_edge, wires.max_x_in_y_band(band_top, band_bottom))
    return band_right_edge + provisional_gap, start_y
