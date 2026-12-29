# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only display model, unified cache signatures, and benchmark layout solver for `Overview`.

Owns all Textual-free state derivation (zero `textual.*` imports and no Rich/Textual widget
construction) for the session-wide `Overview` tab so `ProgressDetails`, `overview_tab.py`, and
`overview_benchmark.py` share one canonical signature hierarchy with zero mirror state or duplicate
traversal:

    WorkProgressApp snapshot --> build_overview_render_context()
                             --> OverviewRenderContext (pane / static / benchmark cache keys)
                             --> active_benchmark_conditions() + build_benchmark_skeleton()
                             --> solve_benchmark_layout()
                             --> overview_tab.py & overview_benchmark.py Rich renderers
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from forersi.agent_runtimes.pane_state import resolve_inactive_member_state
from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    Observation,
    format_improvement_percent,
    improvement_percent,
)
from forersi.reporting.chart_layout import (
    ChartYMode,
    localize_metric_identifier,
    supported_chart_y_modes,
)
from forersi.ui.tui.work_progress.i18n import (
    GainTier,
    classify_measurement_gain,
    compact_metric_unit,
    gain_tier,
    localize_workgroup_name,
    provisional_step_label,
    resolve_node_display_color,
)
from forersi.ui.tui.work_progress.panels.text_format import (
    clean_goal_display,
    display_cell_len,
    format_overview_number,
)

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.panels.details import ProgressDetails
    from forersi.ui.tui.work_progress.session.pause_recovery import PauseDiagnostic
    from forersi.ui.tui.work_progress.session.resource_status import (
        InnerExperimentPulse,
        ResourceTelemetrySnapshot,
    )
    from forersi.ui.tui.work_progress.session.subworkflows import InnerSessionSummary
    from forersi.ui.tui.work_progress.session.team_snapshot import AgentMemberSnapshot
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

__all__ = [
    "OVERVIEW_NOTE_CELLS",
    "BenchmarkConditionModel",
    "BenchmarkConditionSeries",
    "BenchmarkLayoutPlan",
    "BenchmarkMetricMeta",
    "BenchmarkNodeMeta",
    "BenchmarkRowModel",
    "BenchmarkSkeletonModel",
    "MemberActivityDescriber",
    "OverviewRenderContext",
    "PreNodeActivity",
    "PreclassifiedCell",
    "active_benchmark_conditions",
    "build_benchmark_skeleton",
    "build_overview_render_context",
    "collect_supported_y_modes",
    "format_subworkflow_progress_text",
    "solve_benchmark_layout",
]

type BenchmarkCellKind = Literal["baseline", "failed", "reference", "valid", "plain"]
type BenchmarkConditionSeries = tuple[str, tuple[tuple[ComparisonKey, list[Observation]], ...]]
type MemberActivityDescriber = Callable[[AgentMemberSnapshot, str], str]

OVERVIEW_NOTE_CELLS = 168


@dataclass(frozen=True, slots=True)
class PreNodeActivity:
    """One active or blocked pre-node seat displayed below exploration branches."""

    actor: str
    activity: str
    provisional_target: tuple[str, str] | None


@dataclass(frozen=True, slots=True)
class OverviewRenderContext:
    """Single-owner snapshot inputs and hierarchical cache keys for one `Overview` render pass."""

    goal: str
    pause_diagnostic: PauseDiagnostic | None
    is_root: bool
    avail_width: int
    inner_sessions: tuple[InnerSessionSummary, ...]
    resources: ResourceTelemetrySnapshot | None
    inner_pulse: InnerExperimentPulse | None
    prenode_rows: tuple[PreNodeActivity, ...]
    active_chart_kind: str
    requested_y_mode: ChartYMode
    is_empty: bool
    empty_placeholder: str
    static_key: tuple[object, ...]
    benchmark_skeleton_key: tuple[object, ...]
    pane_signature: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class PreclassifiedCell:
    """Y-mode-independent preclassified benchmark cell inputs cached across scale toggles."""

    kind: BenchmarkCellKind
    raw_value: float | None = None
    val_str: str = ""
    gain_label: str = ""
    control_suffix: str = ""
    tier: GainTier = "neutral"
    is_winner: bool = False
    is_failed_blank: bool = False
    has_observation: bool = False


@dataclass(frozen=True, slots=True)
class BenchmarkMetricMeta:
    """Localized metric heading metadata and precomputed terminal cell widths."""

    key: ComparisonKey
    display_name: str
    short_unit: str
    arrow: Literal["↑", "↓"]
    inline_cells: int
    stacked_header_cells: int


@dataclass(frozen=True, slots=True)
class BenchmarkNodeMeta:
    """Node heading metadata and semantic display color for benchmark headers and rows."""

    exploration_id: str
    raw_name: str
    muted: bool
    color: str
    inline_cells: int


@dataclass(frozen=True, slots=True)
class BenchmarkRowModel:
    """One benchmark metric row and its Y-mode-independent preclassified cells by node ID."""

    meta: BenchmarkMetricMeta
    cells: dict[str, PreclassifiedCell]


@dataclass(frozen=True, slots=True)
class BenchmarkConditionModel:
    """Measured nodes and metric rows of one benchmark condition."""

    name: str
    rows: tuple[BenchmarkRowModel, ...]
    baseline_id: str | None
    candidate_ids: tuple[str, ...]

    @property
    def node_ids(self) -> tuple[str, ...]:
        """Return measured node IDs with `#0` baseline always first."""
        return (self.baseline_id, *self.candidate_ids) if self.baseline_id else self.candidate_ids


@dataclass(frozen=True, slots=True)
class BenchmarkSkeletonModel:
    """Y-mode- and width-independent metadata and preclassified cells cached across toggles."""

    metrics: dict[ComparisonKey, BenchmarkMetricMeta]
    nodes: dict[str, BenchmarkNodeMeta]
    max_metric_cells: int
    node_label_cells: int
    metric_header_cells: int
    conditions: tuple[BenchmarkConditionModel, ...]


@dataclass(frozen=True, slots=True)
class BenchmarkLayoutPlan:
    """Responsive column widths and orientation solver for condition-grouped benchmark tables."""

    table_budget: int
    metric_col_width: int
    baseline_col_width: int
    cand_col_min_width: int
    node_col_width: int
    metric_value_col_width: int
    max_metric_cols: int

    def orientation_for(
        self, cond: BenchmarkConditionModel
    ) -> tuple[Literal["rows", "columns"], int]:
        """Choose `('rows', max_metric_cols)` or `('columns', max_candidate_cols)` for `cond`."""
        baseline_span = (self.baseline_col_width + 2) if cond.baseline_id is not None else 0
        rem_for_cands = self.table_budget - (self.metric_col_width + 2) - baseline_span
        cand_cols = max(1, rem_for_cands // (self.cand_col_min_width + 2))
        fits_pane = (not cond.candidate_ids) or (rem_for_cands >= self.cand_col_min_width)
        column_chunks = math.ceil(max(1, len(cond.candidate_ids)) / cand_cols)
        row_chunks = math.ceil(max(1, len(cond.rows)) / self.max_metric_cols)
        if not fits_pane or row_chunks < column_chunks:
            return ("rows", self.max_metric_cols)
        return ("columns", cand_cols)


def build_overview_render_context(
    details: ProgressDetails,
    *,
    describe_member: MemberActivityDescriber | None = None,
) -> OverviewRenderContext:
    """Compute one canonical `OverviewRenderContext` and its hierarchical cache signatures.

    Called by `ProgressDetails.show_selection` and `render_overview_view` so pane-level caching,
    Overview static-section caching, and benchmark skeleton caching derive from one snapshot.
    Pass `describe_member` from UI callers to keep `overview_model` free of Textual graph imports.
    """
    app = details.app
    items = app.items
    goal = clean_goal_display(app.task_goal)
    pause_target = app.resolve_pause_alerts().active_bar_target
    diag_for_overview = (
        pause_target.diagnostic if pause_target is not None else app.current_pause_diagnostic()
    )
    is_root = bool(getattr(app, "is_root_view", True))
    inner_sessions: tuple[InnerSessionSummary, ...] = (
        tuple(getattr(app, "root_inner_sessions", ())) if is_root else ()
    )
    raw_resources: ResourceTelemetrySnapshot | None = getattr(app, "resource_telemetry", None)
    resources = (
        raw_resources
        if raw_resources is not None
        and (
            raw_resources.host.has_telemetry
            or raw_resources.configured_count > 0
            or bool(raw_resources.slots)
            or bool(raw_resources.deployment_summary)
        )
        else None
    )
    inner_pulse = getattr(app, "inner_experiment_pulse", None) if is_root else None
    avail_width = details.available_content_width()
    shows_pause_card = diag_for_overview is not None and (
        diag_for_overview.kind == "fault" or diag_for_overview.has_more_detail
    )
    is_empty = (
        not goal
        and not items
        and not inner_sessions
        and diag_for_overview is None
        and resources is None
    )

    prenode_rows = tuple(_active_prenode_activities(details, describe_member=describe_member))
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
    node_sessions_sig = (
        tuple(sorted((eid, tuple(sessions)) for eid, sessions in app.node_inner_sessions.items()))
        if app.node_inner_sessions
        else ()
    )
    static_section_sig = tuple(
        (k, v)
        for k, v in sorted(details.section_states.items())
        if not k.startswith("overview:benchmark")
    )
    benchmark_section_sig = tuple(
        (k, v)
        for k, v in sorted(details.section_states.items())
        if k.startswith("overview:benchmark")
    )
    charts_view = getattr(app, "charts_view", None)
    active_chart_kind = getattr(charts_view, "chart_kind", "milestones")
    requested_y_mode: ChartYMode = getattr(charts_view, "y_mode", "raw")
    items_tuple = tuple(items)
    timing_with_minutes = app.active_nodes_timing_signature(include_minutes=True)
    timing_without_minutes = app.active_nodes_timing_signature(include_minutes=False)
    node_projection = getattr(app, "node_projection", None)
    session_completed = bool(
        node_projection.completed
        if node_projection is not None
        else getattr(app, "is_completed_session", False)
    )
    session_terminal_stopped = bool(
        node_projection.terminal_stopped if node_projection is not None else False
    )
    needs_empty_placeholder = is_empty or (
        not items
        and not prenode_rows
        and not goal
        and not shows_pause_card
        and resources is None
        and inner_pulse is None
        and not inner_sessions
    )
    empty_placeholder = app.empty_message() if needs_empty_placeholder else ""

    static_key: tuple[object, ...] = (
        app.session_directory,
        is_root,
        app.language,
        avail_width,
        goal,
        diag_for_overview,
        empty_placeholder,
        items_tuple,
        baseline_sig,
        acct_sig,
        resources,
        inner_pulse,
        inner_sessions,
        node_sessions_sig,
        prenode_rows,
        app.show_live_progress,
        session_completed,
        session_terminal_stopped,
        timing_with_minutes,
        static_section_sig,
    )
    # Width-independent so pane resizing reuses preclassified cells and only solves layout math.
    benchmark_skeleton_key: tuple[object, ...] = (
        app.session_directory,
        is_root,
        app.language,
        items_tuple,
        baseline_sig,
        timing_without_minutes,
    )
    pane_signature: tuple[object, ...] = (
        static_key,
        benchmark_section_sig,
        active_chart_kind,
        requested_y_mode,
    )
    return OverviewRenderContext(
        goal=goal,
        pause_diagnostic=diag_for_overview,
        is_root=is_root,
        avail_width=avail_width,
        inner_sessions=inner_sessions,
        resources=resources,
        inner_pulse=inner_pulse,
        prenode_rows=prenode_rows,
        active_chart_kind=active_chart_kind,
        requested_y_mode=requested_y_mode,
        is_empty=is_empty,
        empty_placeholder=empty_placeholder,
        static_key=static_key,
        benchmark_skeleton_key=benchmark_skeleton_key,
        pane_signature=pane_signature,
    )


def _active_prenode_activities(
    details: ProgressDetails,
    *,
    describe_member: MemberActivityDescriber | None = None,
) -> list[PreNodeActivity]:
    """Return active or blocked pre-node seats shown below exploration branches."""
    app = details.app
    if app.is_completed_session:
        return []
    live = app.show_live_progress
    pnodes = app.provisional_nodes
    provisional_keys = {(p.workgroup, p.agent) for p in pnodes}
    members_by_key = {(m.workgroup, m.agent): m for m in app.team_snapshot.members}
    describer = describe_member
    rows: list[PreNodeActivity] = []

    def _describe(member: AgentMemberSnapshot, state: str) -> str:
        nonlocal describer
        if describer is None:
            from forersi.ui.tui.work_progress.graphs.team_cards import (
                describe_member_activity,
            )

            def _fallback(target: AgentMemberSnapshot, eff_state: str) -> str:
                return describe_member_activity(
                    target,
                    eff_state,
                    snapshot=app.team_snapshot,
                    language=app.language,
                    effective_items_by_id=app.effective_items_by_id,
                )

            describer = _fallback
        return describer(member, state)

    for pnode in pnodes:
        eff_state = (
            pnode.state if live else resolve_inactive_member_state(pnode.state, completed=False)
        )
        if not live and eff_state not in ("quota_exhausted", "auth_required"):
            continue
        wg_label = localize_workgroup_name(pnode.workgroup, app.language, role=pnode.role)
        actor = f"{wg_label} ({pnode.agent})"
        matched_member = members_by_key.get((pnode.workgroup, pnode.agent))
        activity = (
            _describe(matched_member, eff_state)
            if matched_member is not None
            else provisional_step_label(pnode.step, app.language)
        )
        rows.append(PreNodeActivity(actor, activity, (pnode.workgroup, pnode.agent)))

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
                activity = _describe(member, "running")
                rows.append(PreNodeActivity(actor, activity, None))
    return rows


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


def active_benchmark_conditions(details: ProgressDetails) -> list[BenchmarkConditionSeries]:
    """Group numeric benchmark series by condition while preserving canonical `#0` metric order."""
    app = details.app
    comparable: dict[ComparisonKey, list[Observation]] = app.comparable_groups
    if not comparable:
        return []
    by_condition: dict[str, list[tuple[ComparisonKey, list[Observation]]]] = defaultdict(list)
    for key, observations in comparable.items():
        by_condition[key[0]].append((key, observations))

    active: list[BenchmarkConditionSeries] = []
    for condition, series in by_condition.items():
        has_numeric = any(
            app.baselines.get(key) is not None
            or any(obs.measurement.value is not None for obs in observations)
            for key, observations in series
        )
        if has_numeric:
            active.append((condition, tuple(series)))
    return active


def collect_supported_y_modes(
    details: ProgressDetails,
    active_conditions: Sequence[BenchmarkConditionSeries],
) -> frozenset[ChartYMode]:
    """Return the union of Y-axis display modes supported by any active benchmark series."""
    app = details.app
    supported: set[ChartYMode] = {"raw"}
    for _, cond_series in active_conditions:
        for key, observations in cond_series:
            supported.update(supported_chart_y_modes(key[3], app.baselines.get(key), observations))
    return frozenset(supported)


def build_benchmark_skeleton(
    details: ProgressDetails,
    active_conditions: Sequence[BenchmarkConditionSeries],
    items: Sequence[ExplorationItem],
    *,
    is_zh: bool,
) -> BenchmarkSkeletonModel:
    """Precompute Y-mode-independent metric/node metadata and ancestor-gain cell classifications."""
    app = details.app
    items_by_id = (
        app.items_by_id
        if (items is app.items and app.items_by_id)
        else {it.exploration_id: it for it in items if it.exploration_id is not None}
    )

    metrics: dict[ComparisonKey, BenchmarkMetricMeta] = {}
    for _, cond_series in active_conditions:
        for key, _ in cond_series:
            if key not in metrics:
                metrics[key] = _build_metric_meta(key, is_zh=is_zh)
    max_metric_cells = max((m.inline_cells for m in metrics.values()), default=18)
    metric_header_cells = max((m.stacked_header_cells for m in metrics.values()), default=12)

    nodes: dict[str, BenchmarkNodeMeta] = {}
    node_label_cells = 16
    cond_models: list[BenchmarkConditionModel] = []

    for condition, series in active_conditions:
        measured_ids = {obs.exploration_id for _, observations in series for obs in observations}
        node_items = [
            item
            for item in items
            if item.exploration_id == BASELINE_ID or item.exploration_id in measured_ids
        ]
        for item in node_items:
            eid = item.exploration_id or ""
            if eid not in nodes:
                meta = _build_node_meta(details, item, items_by_id=items_by_id)
                nodes[eid] = meta
                node_label_cells = max(node_label_cells, meta.inline_cells)

        rows = tuple(
            BenchmarkRowModel(
                meta=metrics[key],
                cells=_preclassify_row_cells(details, key, observations, items_by_id=items_by_id),
            )
            for key, observations in series
        )
        baseline_id = next(
            (item.exploration_id for item in node_items if item.exploration_id == BASELINE_ID),
            None,
        )
        candidate_ids = tuple(
            item.exploration_id or "" for item in node_items if item.exploration_id != BASELINE_ID
        )
        cond_models.append(
            BenchmarkConditionModel(
                name=condition,
                rows=rows,
                baseline_id=baseline_id,
                candidate_ids=candidate_ids,
            )
        )

    return BenchmarkSkeletonModel(
        metrics=metrics,
        nodes=nodes,
        max_metric_cells=max_metric_cells,
        node_label_cells=node_label_cells,
        metric_header_cells=metric_header_cells,
        conditions=tuple(cond_models),
    )


def solve_benchmark_layout(
    skeleton: BenchmarkSkeletonModel,
    *,
    avail_width: int,
    baseline_label_cells: int,
    max_baseline_val_cells: int,
    max_cand_val_cells: int,
) -> BenchmarkLayoutPlan:
    """Compute locked cross-condition column widths and per-condition orientation (`rows`/`columns`)."""
    table_budget = max(24, avail_width - 2)
    is_narrow = avail_width < 52 or table_budget < 48
    metric_col_cap = 18 if avail_width < 52 else (28 if avail_width < 96 else 36)
    metric_col_floor = 12 if is_narrow else 18
    metric_col_width = min(metric_col_cap, max(metric_col_floor, skeleton.max_metric_cells))

    baseline_col_width = min(
        max(8, table_budget - metric_col_floor - 2) if is_narrow else 20,
        20,
        max(8 if is_narrow else 10, baseline_label_cells, max_baseline_val_cells),
    )
    if is_narrow:
        metric_col_width = min(
            metric_col_width,
            max(metric_col_floor, table_budget - baseline_col_width - 2),
        )
    cand_col_min_width = min(22, max(10 if is_narrow else 14, max_cand_val_cells))

    node_col_cap = min(18, max(10, table_budget - 14)) if is_narrow else 36
    node_col_floor = 10 if is_narrow else 16
    node_col_width = min(node_col_cap, max(node_col_floor, skeleton.node_label_cells))
    metric_value_col_width = min(
        max(10, table_budget - node_col_width - 2) if is_narrow else 22,
        22,
        max(
            10 if is_narrow else 12,
            max_cand_val_cells,
            max_baseline_val_cells,
            skeleton.metric_header_cells,
        ),
    )
    max_metric_cols = max(1, (table_budget - node_col_width - 2) // (metric_value_col_width + 2))

    return BenchmarkLayoutPlan(
        table_budget=table_budget,
        metric_col_width=metric_col_width,
        baseline_col_width=baseline_col_width,
        cand_col_min_width=cand_col_min_width,
        node_col_width=node_col_width,
        metric_value_col_width=metric_value_col_width,
        max_metric_cols=max_metric_cols,
    )


def _build_metric_meta(key: ComparisonKey, *, is_zh: bool) -> BenchmarkMetricMeta:
    _, metric, unit, direction = key
    arrow: Literal["↑", "↓"] = "↑" if direction == "higher" else "↓"
    short_unit = compact_metric_unit(unit)
    disp_metric = localize_metric_identifier(metric, is_zh=is_zh)
    unit_arrow = f"({short_unit}) {arrow}" if short_unit else arrow
    return BenchmarkMetricMeta(
        key=key,
        display_name=disp_metric,
        short_unit=short_unit,
        arrow=arrow,
        inline_cells=display_cell_len(f"{disp_metric} {unit_arrow}"),
        stacked_header_cells=max(display_cell_len(disp_metric), display_cell_len(unit_arrow)),
    )


def _build_node_meta(
    details: ProgressDetails,
    item: ExplorationItem,
    *,
    items_by_id: dict[str, ExplorationItem],
) -> BenchmarkNodeMeta:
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
    raw_name = app.tr("Baseline") if eid == BASELINE_ID else " ".join(item.name.split())
    return BenchmarkNodeMeta(
        exploration_id=eid,
        raw_name=raw_name,
        muted=muted,
        color=node_color,
        inline_cells=display_cell_len(f"#{eid} {raw_name}" if raw_name else f"#{eid}"),
    )


def _preclassify_row_cells(
    details: ProgressDetails,
    key: ComparisonKey,
    observations: Sequence[Observation],
    *,
    items_by_id: dict[str, ExplorationItem],
) -> dict[str, PreclassifiedCell]:
    app = details.app
    baseline = app.baselines.get(key)
    obs_by_id = {obs.exploration_id: obs for obs in observations}
    gains = (
        improvement_percent(obs.measurement, baseline)
        for obs in observations
        if obs.exploration_id != BASELINE_ID and obs.measurement.status == "valid"
    )
    best_gain = max((gain for gain in gains if gain is not None and gain >= 0.5), default=None)

    cells: dict[str, PreclassifiedCell] = {}
    if baseline is not None:
        ctrl_sfx = (
            f" ({app.tr('control #{source}').format(source=baseline.source.exploration_id)})"
            if baseline.source.exploration_id != BASELINE_ID
            else ""
        )
        cells[BASELINE_ID] = PreclassifiedCell(
            kind="baseline",
            raw_value=baseline.value,
            val_str=format_overview_number(baseline.value),
            control_suffix=ctrl_sfx,
        )
    elif (
        base_obs := obs_by_id.get(BASELINE_ID)
    ) is not None and base_obs.measurement.status == "failed":
        cells[BASELINE_ID] = PreclassifiedCell(
            kind="failed",
            is_failed_blank=base_obs.measurement.value is None,
        )

    for eid, obs in obs_by_id.items():
        if eid == BASELINE_ID:
            continue
        m = obs.measurement
        if m.status == "failed":
            cells[eid] = PreclassifiedCell(
                kind="failed",
                is_failed_blank=m.value is None,
                has_observation=True,
            )
            continue
        val_str = format_overview_number(m.value) if m.value is not None else "—"
        if m.status == "reference":
            ref_gain = improvement_percent(m, baseline, allow_reference=True)
            if ref_gain is None or m.value is None:
                cells[eid] = PreclassifiedCell(
                    kind="reference",
                    val_str=val_str,
                    has_observation=True,
                )
            else:
                cells[eid] = PreclassifiedCell(
                    kind="reference",
                    raw_value=m.value,
                    val_str=val_str,
                    gain_label=format_improvement_percent(ref_gain),
                    tier=gain_tier(ref_gain, ref_gain),
                    has_observation=True,
                )
            continue
        gain = improvement_percent(m, baseline)
        if gain is None or m.value is None:
            cells[eid] = PreclassifiedCell(
                kind="plain",
                val_str=val_str,
                has_observation=True,
            )
            continue
        item_obj = items_by_id.get(eid)
        tier: GainTier = (
            classify_measurement_gain(item_obj, m, baselines=app.baselines, items_by_id=items_by_id)
            if item_obj is not None
            else ("parent" if gain > 0.05 else ("regressed" if gain < -0.05 else "neutral"))
        )
        is_winner = best_gain is not None and tier == "parent" and abs(gain - best_gain) < 1e-6
        cells[eid] = PreclassifiedCell(
            kind="valid",
            raw_value=m.value,
            val_str=val_str,
            gain_label=format_improvement_percent(gain),
            tier=tier,
            is_winner=is_winner,
            has_observation=True,
        )
    return cells
