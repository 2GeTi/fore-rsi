# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Upper `Progress charts` view for terminals supporting inline Kitty PNG graphics, plus PNG opener.

Only activates as an inline upper tab when `forersi-terminal` reports an attached Kitty-graphics
host terminal (`.client-kitty == "1"`), compositing real high-DPI Matplotlib PNGs
(`<session>/report_assets/*.png` or `.chart_cache/*.png`) directly inside a full-width card with
`Milestones` / `Search trajectory`, X-axis, and Y-axis (`Raw` / `Gain %` / `Multiple ×`) toggles
plus a synchronized clickable milestone progression strip. On character-only terminals without
inline PNG support (such as macOS `Terminal.app`), the upper tab is omitted completely and users
open the real PNG files via 1-click hyperlinks in `Overview`.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual import events
from textual.css.query import NoMatches, WrongType
from textual.geometry import Region
from textual.widgets import Static, Tabs

from forersi.config import WorkflowConfig
from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    MeasuredBaseline,
    Observation,
    format_improvement_percent,
    match_active_landmarks_for_key,
)
from forersi.reporting.activity_lanes import (
    SessionActivityTimeline,
    extract_session_activity_timeline,
)
from forersi.reporting.chart_layout import (
    CHART_Y_MODES,
    ChartScale,
    ChartSessionMeta,
    ChartYMode,
    MilestoneStop,
    NodeResourceEntry,
    ResolvedXAxis,
    build_chart_scale,
    build_resource_ledger,
    explain_unsupported_y_mode,
    has_meaningful_time_axis,
    resolve_effective_y_mode,
    select_milestone_chain,
    supported_chart_y_modes,
)
from forersi.reporting.progress_charts import (
    are_cached_progress_charts_fresh,
    render_progress_charts,
)
from forersi.reporting.task_report import (
    REPORT_ASSETS_DIRECTORY,
    comparison_asset_stems,
)
from forersi.ui.tui.work_progress.graphs.dag_layout import (
    abbreviate_metric_name,
    compact_condition_label,
)
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    compact_metric_unit,
)
from forersi.ui.tui.work_progress.panels.detail_widgets import (
    format_action_button,
    format_overview_number,
)
from forersi.ui.tui.work_progress.session.resource_status import read_inner_experiment_pulse
from forersi.ui.tui.work_progress.session.subworkflows import file_stat_signature
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.exploration_pool.task_state import (
    ReferenceLandmark,
    read_reference_landmarks,
)

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.app import WorkProgressApp

__all__ = [
    "CHART_Y_MODE_OPTIONS",
    "VALID_CHART_Y_MODES",
    "ProgressChartsView",
    "client_ssh_active",
    "hide_charts_overlay",
]

ChartKind = Literal["milestones", "search"]

CLIENT_KITTY_FILENAME = ".client-kitty"
CLIENT_SSH_FILENAME = ".client-ssh"
CLIENT_CELL_SIZE_FILENAME = ".client-cell-size"
CHARTS_OVERLAY_FILENAME = ".charts-overlay.json"
CHART_CACHE_DIRNAME = ".chart_cache"
LOCAL_INLINE_CHART_DPI = 200
SSH_INLINE_CHART_DPI = 144
PUBLICATION_EXPORT_DPI = 240
MAX_CACHED_CHART_FILES = 72
_DEFAULT_CELL_ASPECT = 0.48

CHART_KIND_OPTIONS: tuple[tuple[ChartKind, str], ...] = (
    ("milestones", "Milestones"),
    ("search", "Search trajectory"),
)
VALID_CHART_KINDS: frozenset[str] = frozenset(opt[0] for opt in CHART_KIND_OPTIONS)

CHART_AXIS_OPTIONS: tuple[tuple[ResolvedXAxis, str, str], ...] = (
    ("time", "Time", "时间"),
    ("step", "Step", "步次"),
    ("cost", "Cost", "费用"),
    ("calls", "Calls", "轮次"),
    ("tokens", "Tokens", "Token"),
    ("compute", "Compute", "算力"),
)
VALID_CHART_AXES: frozenset[str] = frozenset(opt[0] for opt in CHART_AXIS_OPTIONS)

CHART_Y_MODE_OPTIONS: tuple[tuple[ChartYMode, str, str], ...] = (
    ("raw", "Raw", "原始值"),
    ("gain_pct", "Gain %", "提升 %"),
    ("multiple", "Multiple ×", "倍数 ×"),
)
VALID_CHART_Y_MODES: frozenset[str] = frozenset(opt[0] for opt in CHART_Y_MODE_OPTIONS)


@dataclass(frozen=True, slots=True)
class _SessionChartContext:
    """Metric-independent session telemetry cached in memory across Y-mode and metric switches."""

    total_explorations: int
    total_turns: int
    total_cost_usd: float
    total_tokens: int
    experiment_unit_seconds: int
    active_seconds: float | None
    baseline_name: str
    landmarks: tuple[ReferenceLandmark, ...]
    resource_ledger: tuple[NodeResourceEntry, ...]
    activity_timeline: SessionActivityTimeline | None


class ProgressChartsView(Static):
    """Full-width native Kitty PNG chart viewer with X-axis, Y-axis, and milestone synchronization."""

    DEFAULT_CSS = """
    ProgressChartsView {
        height: 1fr;
        width: 1fr;
        overflow: hidden;
    }
    """

    def __init__(self) -> None:
        """Initialize active chart kind, selected metric key, X/Y axis preferences, and caches."""
        super().__init__(id="progress-charts", markup=False)
        self.auto_links = False
        self.chart_kind: ChartKind = "milestones"
        self.selected_key: ComparisonKey | None = None
        self.x_axis: ResolvedXAxis = "time"
        self.user_selected_axis: bool = False
        self.y_mode: ChartYMode = "raw"
        self.ordered_keys: list[ComparisonKey] = []
        self.rendering_keys: set[
            tuple[Path, ComparisonKey, ResolvedXAxis, ChartYMode, ChartKind, bool, float | None]
        ] = set()
        self._render_tasks: set[asyncio.Task[None]] = set()
        self._render_generation: int = 0
        self._session_context_cache: dict[tuple[object, ...], _SessionChartContext] = {}
        self._meta_cache: dict[tuple[object, ...], ChartSessionMeta] = {}
        self._png_pair_cache: dict[
            tuple[Path, ComparisonKey, ResolvedXAxis, ChartYMode, bool, float | None],
            tuple[int, Path | None, Path | None],
        ] = {}
        self.last_overlay_payload: str = ""
        self.last_overlay_stat: tuple[int, int] | None = None

    @property
    def progress_app(self) -> WorkProgressApp:
        """Return the owning `WorkProgressApp` instance."""
        return cast("WorkProgressApp", self.app)

    def _cancel_render_tasks(self) -> None:
        """Cancel in-flight background Matplotlib render tasks and clear pending keys."""
        self._render_generation += 1
        for task in list(self._render_tasks):
            task.cancel()
        self._render_tasks.clear()
        self.rendering_keys.clear()

    def on_unmount(self) -> None:
        """Cancel any pending background chart renders when the widget unmounts."""
        self._cancel_render_tasks()

    def reset_for_session(self) -> None:
        """Clear session-specific metric and axis selection when switching outer/inner sessions."""
        self._cancel_render_tasks()
        self.selected_key = None
        self.user_selected_axis = False
        self.ordered_keys = []
        self._session_context_cache.clear()
        self._meta_cache.clear()
        self._png_pair_cache.clear()
        self.hide_overlay()

    def has_chart_data(self) -> bool:
        """Return `True` when at least one comparable series has numeric measurements."""
        return bool(self.sorted_numeric_keys())

    def charts_tab_available(self) -> bool:
        """Return `True` when `#charts-graph-tab` is supported by the workflow and Kitty terminal."""
        return (
            self.client_kitty_active() and self.progress_app.view.snapshot.supports_progress_charts
        )

    def inline_charts_available(self) -> bool:
        """Return `True` only when the attached terminal supports inline Kitty PNGs and data exists."""
        return self.client_kitty_active() and self.has_chart_data()

    def chart_data_source(
        self,
    ) -> tuple[
        Path,
        Sequence[object],
        dict[ComparisonKey, MeasuredBaseline],
        dict[ComparisonKey, list[Observation]],
        str | None,
    ]:
        """Return `(session_dir, items, baselines, comparable_groups, delegated_inner_name)`."""
        app = self.progress_app
        view = app.view
        snap = view.snapshot
        has_own_numeric = any(
            snap.baselines.get(key) is not None
            or any(obs.measurement.value is not None for obs in observations)
            for key, observations in snap.comparable_groups.items()
        )
        if has_own_numeric:
            return (
                view.session_directory,
                snap.items,
                snap.baselines,
                snap.comparable_groups,
                None,
            )
        if view.is_root_view:
            pulse = (
                snap.inner_experiment_pulse
                if view.has_polled_snapshot
                else read_inner_experiment_pulse(view.session_directory)
            )
            if pulse is not None and any(
                pulse.baselines.get(key) is not None
                or any(obs.measurement.value is not None for obs in observations)
                for key, observations in pulse.comparable_groups.items()
            ):
                return (
                    pulse.directory,
                    pulse.items,
                    pulse.baselines,
                    pulse.comparable_groups,
                    pulse.session_name,
                )
        return (
            view.session_directory,
            snap.items,
            snap.baselines,
            snap.comparable_groups,
            None,
        )

    def sorted_numeric_keys(self) -> list[ComparisonKey]:
        """Return comparable numeric metric keys in canonical `#0` / `comparable_groups` order."""
        _, _, baselines, comparable, _ = self.chart_data_source()
        return [
            key
            for key, observations in comparable.items()
            if baselines.get(key) is not None
            or any(obs.measurement.value is not None for obs in observations)
        ]

    def sync_selection(self) -> ComparisonKey | None:
        """Ensure `self.selected_key` points to a valid numeric series, returning it or `None`."""
        self.ordered_keys = self.sorted_numeric_keys()
        if not self.ordered_keys:
            self.selected_key = None
            return None
        if self.selected_key not in self.ordered_keys:
            self.selected_key = self.ordered_keys[0]
        return self.selected_key

    def action_select_metric(self, index: int) -> None:
        """Switch to metric pill `index` and refresh the chart canvas."""
        keys = self.sorted_numeric_keys()
        if 0 <= index < len(keys):
            self.selected_key = keys[index]
            self.refresh()

    def action_cycle_metric(self, delta: int) -> None:
        """Step backward or forward across available metric pills."""
        keys = self.sorted_numeric_keys()
        if not keys:
            return
        current_index = keys.index(self.selected_key) if self.selected_key in keys else 0
        self.selected_key = keys[(current_index + delta) % len(keys)]
        self.refresh()

    def set_chart_kind(self, kind: str) -> None:
        """Switch between `'milestones'` and `'search'` views in place."""
        if kind in VALID_CHART_KINDS and kind != self.chart_kind:
            self.chart_kind = cast("ChartKind", kind)
            self.refresh()

    def action_set_axis(self, mode: str) -> None:
        """Switch X-axis across `'time'`, `'step'`, `'cost'`, `'calls'`, `'tokens'`, `'compute'`."""
        if mode in VALID_CHART_AXES:
            changed = (not self.user_selected_axis) or (mode != self.x_axis)
            self.x_axis = cast("ResolvedXAxis", mode)
            self.user_selected_axis = True
            if changed:
                self.refresh()

    def cycle_axis_mode(self, delta: int = 1) -> None:
        """Cycle X-axis forward or backward across `CHART_AXIS_OPTIONS`."""
        key = self.sync_selection()
        if key is None:
            return
        _, _, baselines, comparable, _ = self.chart_data_source()
        observations = list(comparable.get(key, ()))
        baseline = baselines.get(key)
        meta = self.build_meta(key)
        current = self.effective_axis(observations, baseline, meta)
        axis_ids = [opt[0] for opt in CHART_AXIS_OPTIONS]
        idx = axis_ids.index(current) if current in axis_ids else 0
        self.action_set_axis(axis_ids[(idx + delta) % len(axis_ids)])

    async def action_open_chart_png(self, kind: str) -> None:
        """Open the active `milestones` or `search` PNG chart in the OS image viewer."""
        await self.open_chart_png(kind)

    def effective_y_mode(
        self,
        direction: str,
        baseline: MeasuredBaseline | None,
        observations: Sequence[Observation],
    ) -> ChartYMode:
        """Resolve `self.y_mode` against mathematical validity on `(direction, baseline, observations)`."""
        return resolve_effective_y_mode(self.y_mode, direction, baseline, observations)

    def set_y_mode(self, mode: str) -> bool:
        """Switch Y-axis mode (`'raw'`, `'gain_pct'`, `'multiple'`), guarding unsupported baselines."""
        if mode not in VALID_CHART_Y_MODES:
            return False
        target = cast("ChartYMode", mode)
        _, _, baselines, comparable, _ = self.chart_data_source()
        key = self.sync_selection()
        if key is not None:
            observations = list(comparable.get(key, ()))
            baseline = baselines.get(key)
            supported = supported_chart_y_modes(key[3], baseline, observations)
            if target not in supported:
                reason = explain_unsupported_y_mode(
                    key[3],
                    baseline,
                    observations,
                    is_zh=self.progress_app.language == "zh",
                )
                if reason:
                    self.progress_app.notify(reason, severity="warning", timeout=3.5)
                return False
        elif not any(
            target in supported_chart_y_modes(cand_key[3], baselines.get(cand_key), obs)
            for cand_key, obs in comparable.items()
        ):
            return False
        if target == self.y_mode:
            return False
        self.y_mode = target
        self.refresh()
        return True

    def cycle_y_mode(self, delta: int = 1) -> bool:
        """Step forward or backward across supported Y-axis modes in memory."""
        _, _, baselines, comparable, _ = self.chart_data_source()
        key = self.sync_selection()
        if key is not None:
            observations = list(comparable.get(key, ()))
            baseline = baselines.get(key)
            supported = supported_chart_y_modes(key[3], baseline, observations)
            if len(supported) <= 1:
                reason = explain_unsupported_y_mode(
                    key[3],
                    baseline,
                    observations,
                    is_zh=self.progress_app.language == "zh",
                )
                if reason:
                    self.progress_app.notify(reason, severity="warning", timeout=3.5)
                return False
            current = resolve_effective_y_mode(self.y_mode, key[3], baseline, observations)
            idx = supported.index(current) if current in supported else 0
            next_mode = supported[(idx + delta) % len(supported)]
        else:
            available = [
                candidate
                for candidate in CHART_Y_MODES
                if candidate == "raw"
                or any(
                    candidate in supported_chart_y_modes(cand_key[3], baselines.get(cand_key), obs)
                    for cand_key, obs in comparable.items()
                )
            ]
            if len(available) <= 1:
                return False
            idx = available.index(self.y_mode) if self.y_mode in available else 0
            next_mode = available[(idx + delta) % len(available)]
        self.y_mode = next_mode
        self.refresh()
        return True

    def is_dark_theme(self) -> bool:
        """Resolve dark vs light TUI chart theme from `WorkProgressApp`'s active Textual theme."""
        return bool(self.progress_app.current_theme.dark)

    def _build_session_context(
        self,
        source_dir: Path,
        items_list: list[ExplorationItem],
        *,
        delegated_inner: str | None,
        is_zh: bool,
    ) -> _SessionChartContext:
        """Cache session-wide landmarks, ledger, and activity lanes independent of metric or Y-mode."""
        app = self.progress_app
        usage = None if delegated_inner else app.view.snapshot.usage_summary
        clock_bucket = int((usage.active_seconds or 0.0) // 15.0) if usage is not None else -1
        ctx_sig = (
            source_dir,
            is_zh,
            len(items_list),
            tuple(
                (it.exploration_id, it.status, it.measured_at_seconds, it.completed_at_seconds)
                for it in items_list
            ),
            clock_bucket,
            round(usage.total.cost_usd, 2) if usage is not None else 0.0,
            usage.total.turns if usage is not None else 0,
        )
        cached = self._session_context_cache.get(ctx_sig)
        if cached is not None:
            return cached

        base_item = next((item for item in items_list if item.exploration_id == BASELINE_ID), None)
        landmarks = tuple(read_reference_landmarks(source_dir))
        exp_units = (
            (usage.experiment_unit_seconds or usage.experiment_seconds)
            if usage is not None
            else sum(
                it.total_experiment_unit_seconds()
                for it in items_list
                if it.total_experiment_seconds() > 0
            )
        )
        active_sec = usage.active_seconds if usage is not None else None
        timeline = extract_session_activity_timeline(
            source_dir,
            items=items_list,
            usage=usage,
            active_seconds=active_sec,
            outer_session_directory=app.view.session_directory if delegated_inner else None,
            is_zh=is_zh,
        )
        resolved_active = (
            max(active_sec or 0.0, timeline.end_seconds)
            if (timeline is not None and timeline.end_seconds > 0.0)
            else active_sec
        )
        ctx = _SessionChartContext(
            total_explorations=len(items_list),
            total_turns=usage.total.turns if usage is not None else 0,
            total_cost_usd=usage.total.cost_usd if usage is not None else 0.0,
            total_tokens=usage.total.total_tokens if usage is not None else 0,
            experiment_unit_seconds=exp_units,
            active_seconds=resolved_active,
            baseline_name=base_item.name if base_item is not None else "",
            landmarks=landmarks,
            resource_ledger=build_resource_ledger(
                items_list,
                usage,
                include_stage_history=False,
            ),
            activity_timeline=timeline if (timeline is not None and timeline.has_lanes) else None,
        )
        if len(self._session_context_cache) >= 6:
            self._session_context_cache.clear()
        self._session_context_cache[ctx_sig] = ctx
        return ctx

    def build_meta(self, key: ComparisonKey, *, dark_theme: bool | None = None) -> ChartSessionMeta:
        """Build `ChartSessionMeta` for `key` in O(1) over cached session telemetry."""
        app = self.progress_app
        source_dir, raw_items, _, _, delegated_inner = self.chart_data_source()
        items_list = [item for item in raw_items if isinstance(item, ExplorationItem)]
        is_zh = app.language == "zh"
        resolved_dark = self.is_dark_theme() if dark_theme is None else dark_theme
        ctx = self._build_session_context(
            source_dir,
            items_list,
            delegated_inner=delegated_inner,
            is_zh=is_zh,
        )
        meta_sig = (id(ctx), key, resolved_dark)
        cached = self._meta_cache.get(meta_sig)
        if cached is not None:
            return cached
        condition, metric, unit, _ = key
        matched_refs = tuple(
            (lm.label, lm.value) for lm in match_active_landmarks_for_key(key, ctx.landmarks)
        )
        built = ChartSessionMeta(
            condition=condition,
            metric=metric,
            unit=unit,
            is_zh=is_zh,
            dark_theme=resolved_dark,
            total_explorations=ctx.total_explorations,
            total_turns=ctx.total_turns,
            total_cost_usd=ctx.total_cost_usd,
            total_tokens=ctx.total_tokens,
            experiment_unit_seconds=ctx.experiment_unit_seconds,
            active_seconds=ctx.active_seconds,
            baseline_name=ctx.baseline_name,
            reference_lines=matched_refs,
            resource_ledger=ctx.resource_ledger,
            activity_timeline=ctx.activity_timeline,
        )
        if len(self._meta_cache) >= 48:
            self._meta_cache.clear()
        self._meta_cache[meta_sig] = built
        return built

    def effective_axis(
        self,
        observations: Sequence[Observation],
        baseline: MeasuredBaseline | None,
        meta: ChartSessionMeta,
    ) -> ResolvedXAxis:
        """Resolve active `ResolvedXAxis`, defaulting to `'time'` when timed else `'step'`."""
        if self.user_selected_axis:
            return self.x_axis
        return "time" if has_meaningful_time_axis(observations, baseline, meta) else "step"

    def on_resize(self, _event: events.Resize) -> None:
        """Repaint chart frame and sync Kitty overlay coordinates when the upper pane resizes."""
        if self.display:
            self.refresh()

    def on_hide(self) -> None:
        """Clear any active Kitty PNG overlay as soon as the charts tab is hidden."""
        self.hide_overlay()

    def hide_overlay(self, *, force: bool = False) -> None:
        """Mark `.charts-overlay.json` hidden so `forersi-terminal` removes Kitty placements."""
        view = getattr(self.app, "view", None)
        root_dir = getattr(view, "root_session_directory", None) if view is not None else None
        if isinstance(root_dir, Path):
            overlay_path = root_dir / WorkflowConfig.RUNTIME_DIR_NAME / CHARTS_OVERLAY_FILENAME
            payload = hide_charts_overlay(
                root_dir,
                previous=self.last_overlay_payload,
                force=force,
            )
            self.last_overlay_payload = payload
            self.last_overlay_stat = file_stat_signature(overlay_path) if payload else None

    async def open_chart_png(self, kind: str, key: ComparisonKey | None = None) -> None:
        """Ensure the requested `milestones` or `search` PNG in the active Y-mode exists and open it."""
        app = self.progress_app
        source_dir, _, baselines, comparable, delegated_inner = self.chart_data_source()
        resolved_key = key if key in comparable else self.sync_selection()
        if resolved_key is None:
            return
        resolved_kind = cast(
            "ChartKind",
            kind if kind in VALID_CHART_KINDS else self.chart_kind,
        )
        observations = list(comparable.get(resolved_key, ()))
        baseline = baselines.get(resolved_key)
        active_y_mode = self.effective_y_mode(resolved_key[3], baseline, observations)
        meta = self.build_meta(resolved_key, dark_theme=False)
        has_time = has_meaningful_time_axis(observations, baseline, meta)
        axis = self.effective_axis(observations, baseline, meta)

        target: Path | None = None
        stem = comparison_asset_stems(list(comparable)).get(resolved_key)
        if (
            active_y_mode == "raw"
            and stem
            and (not delegated_inner)
            and app.view.snapshot.has_task_report
            and not app.view.show_live_progress
        ):
            assets_dir = source_dir / REPORT_ASSETS_DIRECTORY
            if axis == "time":
                cand = assets_dir / (
                    f"{stem}-time-milestones.png"
                    if resolved_kind == "milestones"
                    else (f"{stem}-search.png" if has_time else "")
                )
            elif axis == "step":
                cand = assets_dir / (
                    f"{stem}-milestones.png"
                    if resolved_kind == "milestones"
                    else (f"{stem}-step-search.png" if has_time else f"{stem}-search.png")
                )
            else:
                cand = Path()
            if cand.name and cand.is_file() and cand.stat().st_size > 0:
                target = cand

        if target is None:
            m_png, s_png, needs_render = self.resolve_inline_png_pair(
                resolved_key,
                axis,
                observations,
                baseline,
                meta,
                y_mode=active_y_mode,
                only_kind=resolved_kind,
                dpi=PUBLICATION_EXPORT_DPI,
            )
            if not needs_render:
                target = m_png if resolved_kind == "milestones" else s_png
        if target is None or not target.is_file():
            m_png, s_png = await asyncio.to_thread(
                self.render_cached_png_pair,
                resolved_key,
                axis,
                y_mode=active_y_mode,
                only_kind=resolved_kind,
                dark_theme=False,
                dpi=PUBLICATION_EXPORT_DPI,
            )
            target = m_png if resolved_kind == "milestones" else s_png
        if target is None or not target.is_file():
            return
        try:
            await asyncio.to_thread(open_file_in_system_viewer, target)
        except OSError as exc:
            app.notify(str(exc), severity="error")

    def client_kitty_active(self) -> bool:
        """Return `True` when `forersi-terminal` reports an attached Kitty-graphics client."""
        root_dir = self.progress_app.view.root_session_directory
        marker = root_dir / WorkflowConfig.RUNTIME_DIR_NAME / CLIENT_KITTY_FILENAME
        try:
            return marker.is_file() and marker.read_text(encoding="utf-8").strip() == "1"
        except OSError:
            return False

    def _is_charts_tab_active(self) -> bool:
        """Return `True` strictly when `ProgressChartsView` is displayed on `#charts-graph-tab`."""
        if not self.display:
            return False
        app = self.progress_app
        if getattr(app, "active_graph_mode", "charts") != "charts":
            return False
        with suppress(NoMatches, WrongType):
            graph_tabs = app.query_one("#graph-tabs", Tabs)
            if graph_tabs.active and graph_tabs.active != "charts-graph-tab":
                return False
        return True

    def _has_milestone_footer_row(self, available_height: int) -> bool:
        """Reserve 1 bottom card row for the synchronized milestone progression bar when height >= 7."""
        return available_height >= 7

    def _target_viewport_aspect(self) -> float | None:
        """Estimate fine-grained pixel `width / height` aspect of the inline Kitty PNG interior."""
        region = self.effective_viewport_region()
        total_rows = self.content_size.height or region.height
        available_height = max(0, total_rows - 1)
        footer_rows = 1 if self._has_milestone_footer_row(available_height) else 0
        inner_cols = max(0, (self.content_size.width or region.width) - 2)
        inner_rows = max(0, available_height - 2 - footer_rows)
        if inner_cols < 20 or inner_rows < 4:
            return None
        cell_aspect = _read_client_cell_aspect(self.progress_app.view.root_session_directory)
        raw_aspect = (inner_cols * cell_aspect) / max(1, inner_rows)
        quantized = round(raw_aspect * 20.0) / 20.0
        return min(4.80, max(1.60, quantized))

    def inline_chart_dpi(self) -> int:
        """Choose compact DPI when streaming inline Base64 over an SSH PTY, full DPI locally."""
        return (
            SSH_INLINE_CHART_DPI
            if client_ssh_active(self.progress_app.view.root_session_directory)
            else LOCAL_INLINE_CHART_DPI
        )

    def _chart_cache_spec(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
        *,
        y_mode: ChartYMode = "raw",
        dark_theme: bool,
        export_tag: str = "",
    ) -> tuple[Path, str, str, str, int | None] | None:
        """Resolve `(cache_dir, cache_stem, title, direction, baseline_idx)` for `(key, axis, y_mode)`."""
        source_dir, raw_items, _, comparable, _ = self.chart_data_source()
        stem = comparison_asset_stems(list(comparable)).get(key)
        if not stem:
            return None
        cache_dir = source_dir / WorkflowConfig.RUNTIME_DIR_NAME / CHART_CACHE_DIRNAME
        condition, metric, unit, direction = key
        objective = "Higher is better" if direction == "higher" else "Lower is better"
        title = f"{condition}  {metric} ({unit})  {objective}"
        has_base = any(
            isinstance(item, ExplorationItem) and item.exploration_id == BASELINE_ID
            for item in raw_items
        )
        mode_part = "" if y_mode == "raw" else f"-{y_mode}"
        theme_part = "-dark" if dark_theme else ""
        cache_stem = f"{stem}-{axis}{mode_part}{theme_part}{export_tag}"
        return (cache_dir, cache_stem, title, direction, (0 if has_base else None))

    def resolve_inline_png_pair(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
        observations: Sequence[Observation],
        baseline: MeasuredBaseline | None,
        meta: ChartSessionMeta,
        *,
        y_mode: ChartYMode = "raw",
        only_kind: ChartKind | None = None,
        viewport_aspect: float | None = None,
        dpi: int | None = None,
    ) -> tuple[Path | None, Path | None, bool]:
        """Return `(milestones_png, search_png, needs_render)` from `.chart_cache/` static PNGs."""
        effective_mode = resolve_effective_y_mode(y_mode, key[3], baseline, observations)
        resolved_dpi = self.inline_chart_dpi() if dpi is None else dpi
        export_tag = f"-dpi{resolved_dpi}" if dpi is not None else ""
        spec = self._chart_cache_spec(
            key,
            axis,
            y_mode=effective_mode,
            dark_theme=meta.dark_theme,
            export_tag=export_tag,
        )
        if spec is None:
            return (None, None, False)
        cache_dir, cache_stem, title, direction, baseline_idx = spec
        effective_aspect = (
            self._target_viewport_aspect() if viewport_aspect is None else viewport_aspect
        )
        return are_cached_progress_charts_fresh(
            cache_dir,
            cache_stem,
            title,
            direction,
            observations,
            baseline_idx,
            baseline,
            meta=meta,
            x_axis=axis,
            y_mode=effective_mode,
            only_kind=only_kind,
            dpi=resolved_dpi,
            wide_layout=True,
            viewport_aspect=effective_aspect,
        )

    def render_cached_png_pair(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
        *,
        y_mode: ChartYMode = "raw",
        only_kind: ChartKind | None = None,
        dark_theme: bool | None = None,
        viewport_aspect: float | None = None,
        dpi: int | None = None,
    ) -> tuple[Path | None, Path | None]:
        """Render `(milestones_png, search_png)` for `(key, axis, y_mode)` into `.chart_cache/`."""
        _, _, baselines, comparable, _ = self.chart_data_source()
        observations = comparable.get(key)
        baseline = baselines.get(key)
        if not observations and baseline is None:
            return (None, None)
        obs_list = list(observations or ())
        effective_mode = resolve_effective_y_mode(y_mode, key[3], baseline, obs_list)
        meta = self.build_meta(key, dark_theme=dark_theme)
        resolved_dpi = self.inline_chart_dpi() if dpi is None else dpi
        export_tag = f"-dpi{resolved_dpi}" if dpi is not None else ""
        spec = self._chart_cache_spec(
            key,
            axis,
            y_mode=effective_mode,
            dark_theme=meta.dark_theme,
            export_tag=export_tag,
        )
        if spec is None:
            return (None, None)
        cache_dir, cache_stem, title, direction, baseline_idx = spec
        effective_aspect = (
            self._target_viewport_aspect() if viewport_aspect is None else viewport_aspect
        )
        cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        m_name, s_name = render_progress_charts(
            cache_dir,
            cache_stem,
            title,
            direction,
            obs_list,
            baseline_idx,
            baseline,
            meta=meta,
            x_axis=axis,
            y_mode=effective_mode,
            only_kind=only_kind,
            write_svg=False,
            animate=False,
            dpi=resolved_dpi,
            wide_layout=True,
            viewport_aspect=effective_aspect,
        )
        with suppress(OSError):
            prune_chart_cache_directory(cache_dir)
        m_path = cache_dir / m_name
        s_path = cache_dir / s_name
        return (
            m_path if m_path.is_file() else None,
            s_path if s_path.is_file() else None,
        )

    def schedule_background_png_render(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
        *,
        y_mode: ChartYMode,
        chart_kind: ChartKind,
        dark_theme: bool,
        viewport_aspect: float | None = None,
    ) -> None:
        """Render the visible `(y_mode, chart_kind)` PNG first, then prewarm sibling Y-modes off-thread."""
        app = self.progress_app
        source_dir, _, baselines, comparable, _ = self.chart_data_source()
        effective_aspect = (
            self._target_viewport_aspect() if viewport_aspect is None else viewport_aspect
        )
        job_key = (source_dir, key, axis, y_mode, chart_kind, dark_theme, effective_aspect)
        if job_key in self.rendering_keys:
            return
        self.rendering_keys.add(job_key)
        generation = self._render_generation

        async def worker() -> None:
            try:
                active_meta = self.build_meta(key, dark_theme=dark_theme)
                m_out, s_out = await asyncio.to_thread(
                    self.render_cached_png_pair,
                    key,
                    axis,
                    y_mode=y_mode,
                    only_kind=chart_kind,
                    dark_theme=dark_theme,
                    viewport_aspect=effective_aspect,
                )
                if generation != self._render_generation:
                    return
                pair_key = (source_dir, key, axis, y_mode, dark_theme, effective_aspect)
                _, prev_m, prev_s = self._png_pair_cache.get(pair_key, (0, None, None))
                merged_m = m_out if m_out is not None else prev_m
                merged_s = s_out if s_out is not None else prev_s
                if merged_m is not None or merged_s is not None:
                    self._png_pair_cache[pair_key] = (id(active_meta), merged_m, merged_s)
            finally:
                self.rendering_keys.discard(job_key)
                if (
                    generation == self._render_generation
                    and self.is_mounted
                    and self._is_charts_tab_active()
                ):
                    self.refresh()

            # Stage: once the active chart frame is on screen, prewarm sibling Y-modes for the
            # active metric off-thread so clicking `[提升 %]` or `[倍数 ×]` switches in < 5ms.
            if not (
                generation == self._render_generation
                and self.is_mounted
                and self._is_charts_tab_active()
                and getattr(app, "viewer_active", True)
                and self.selected_key == key
            ):
                return
            obs = list(comparable.get(key, ()))
            base = baselines.get(key)
            meta = self.build_meta(key, dark_theme=dark_theme)
            for alt_mode in supported_chart_y_modes(key[3], base, obs):
                if not (
                    generation == self._render_generation
                    and self.is_mounted
                    and self.selected_key == key
                ):
                    break
                alt_job = (
                    source_dir,
                    key,
                    axis,
                    alt_mode,
                    self.chart_kind,
                    dark_theme,
                    effective_aspect,
                )
                if alt_job in self.rendering_keys:
                    continue
                _, _, alt_stale = self.resolve_inline_png_pair(
                    key,
                    axis,
                    obs,
                    base,
                    meta,
                    y_mode=alt_mode,
                    only_kind=self.chart_kind,
                    viewport_aspect=effective_aspect,
                )
                if not alt_stale:
                    continue
                self.rendering_keys.add(alt_job)
                try:
                    alt_m, alt_s = await asyncio.to_thread(
                        self.render_cached_png_pair,
                        key,
                        axis,
                        y_mode=alt_mode,
                        only_kind=self.chart_kind,
                        dark_theme=dark_theme,
                        viewport_aspect=effective_aspect,
                    )
                    if generation != self._render_generation:
                        return
                    alt_pair_key = (source_dir, key, axis, alt_mode, dark_theme, effective_aspect)
                    _, pm, ps = self._png_pair_cache.get(alt_pair_key, (0, None, None))
                    self._png_pair_cache[alt_pair_key] = (id(meta), alt_m or pm, alt_s or ps)
                finally:
                    self.rendering_keys.discard(alt_job)
                    if (
                        generation == self._render_generation
                        and self.is_mounted
                        and self._is_charts_tab_active()
                        and self.selected_key == key
                        and resolve_effective_y_mode(self.y_mode, key[3], base, obs) == alt_mode
                    ):
                        self.refresh()

        def _start_worker() -> None:
            if generation != self._render_generation or not self.is_mounted:
                self.rendering_keys.discard(job_key)
                return
            task = asyncio.create_task(worker())
            self._render_tasks.add(task)
            task.add_done_callback(self._render_tasks.discard)

        app.call_later(_start_worker)

    def prewarm_selected_chart(self) -> None:
        """Pre-render the active metric's inline PNG off-thread so tab switch is instant."""
        if not self.client_kitty_active():
            return
        key = self.sync_selection()
        if key is None:
            return
        _, _, baselines, comparable, _ = self.chart_data_source()
        observations = list(comparable.get(key, ()))
        baseline = baselines.get(key)
        if not observations and baseline is None:
            return
        dark = self.is_dark_theme()
        meta = self.build_meta(key, dark_theme=dark)
        active_axis = self.effective_axis(observations, baseline, meta)
        active_y_mode = self.effective_y_mode(key[3], baseline, observations)
        viewport_aspect = self._target_viewport_aspect()
        _, _, needs_render = self.resolve_inline_png_pair(
            key,
            active_axis,
            observations,
            baseline,
            meta,
            y_mode=active_y_mode,
            only_kind=self.chart_kind,
            viewport_aspect=viewport_aspect,
        )
        if needs_render:
            self.schedule_background_png_render(
                key,
                active_axis,
                y_mode=active_y_mode,
                chart_kind=self.chart_kind,
                dark_theme=dark,
                viewport_aspect=viewport_aspect,
            )

    def effective_viewport_region(self) -> Region:
        """Return `self.region`, falling back to `#graphs.content_region` before first layout pass."""
        current_region = self.region
        if current_region.width > 0 and current_region.height > 0:
            return current_region
        with suppress(NoMatches, WrongType):
            graphs_content = self.progress_app.query_one("#graphs").content_region
            if graphs_content.width > 0 and graphs_content.height > 0:
                return graphs_content
        return current_region

    def publish_overlay(
        self,
        placements: list[tuple[Path, int, int, int, int]],
    ) -> None:
        """Write pane-relative PNG placement coordinates clamped strictly inside `#graphs`."""
        app = self.progress_app
        if (
            getattr(app, "resizing_split", False)
            or not self._is_charts_tab_active()
            or not placements
        ):
            self.hide_overlay()
            return
        root_dir = app.view.root_session_directory
        overlay_path = root_dir / WorkflowConfig.RUNTIME_DIR_NAME / CHARTS_OVERLAY_FILENAME
        clip_rect = self.effective_viewport_region()
        origin_x = clip_rect.x
        origin_y = clip_rect.y
        clip_left, clip_top = clip_rect.x, clip_rect.y
        clip_right, clip_bottom = clip_rect.right, clip_rect.bottom
        with suppress(NoMatches, WrongType):
            graphs_rect = app.query_one("#graphs").region
            if graphs_rect.width > 0 and graphs_rect.height > 0:
                clip_left = max(clip_left, graphs_rect.x)
                clip_top = max(clip_top, graphs_rect.y)
                clip_right = min(clip_right, graphs_rect.right)
                clip_bottom = min(clip_bottom, graphs_rect.bottom)

        clamped_charts: list[dict[str, object]] = []
        for png_path, relative_x, relative_y, relative_width, relative_height in placements:
            x0 = max(0, clip_left, origin_x + relative_x)
            y0 = max(0, clip_top, origin_y + relative_y)
            x1 = min(clip_right, origin_x + relative_x + max(1, relative_width))
            y1 = min(clip_bottom, origin_y + relative_y + max(1, relative_height))
            clamped_width = x1 - x0
            clamped_height = y1 - y0
            if clamped_width >= 8 and clamped_height >= 4:
                clamped_charts.append(
                    {
                        "path": str(png_path.resolve()),
                        "x": x0,
                        "y": y0,
                        "width": clamped_width,
                        "height": clamped_height,
                    }
                )
        if not clamped_charts:
            self.hide_overlay()
            return
        data = {
            "visible": True,
            "charts": clamped_charts,
        }
        serialized = json.dumps(data, ensure_ascii=False)
        current_stat = file_stat_signature(overlay_path)
        if (
            serialized == self.last_overlay_payload
            and current_stat is not None
            and current_stat == self.last_overlay_stat
        ):
            return
        try:
            write_private_text(overlay_path, serialized + "\n")
            self.last_overlay_payload = serialized
            self.last_overlay_stat = file_stat_signature(overlay_path)
        except OSError:
            pass

    def build_y_mode_toggle(
        self,
        *,
        active_y_mode: ChartYMode,
        supported_modes: Sequence[ChartYMode],
        max_width: int,
    ) -> Text:
        """Build responsive transparent bracketed `[原始值] [提升 %] [倍数 ×]` Y-axis switcher."""
        app = self.progress_app
        is_zh = app.language == "zh"

        def make_bar(*, with_prefix: bool) -> Text:
            bar = Text(no_wrap=True)
            if with_prefix:
                bar.append(f"{app.tr('Y-axis')} ", style="dim")
            for idx, (mode_val, en_lbl, zh_lbl) in enumerate(CHART_Y_MODE_OPTIONS):
                if idx > 0:
                    bar.append(" ")
                lbl = zh_lbl if is_zh else en_lbl
                is_active = mode_val == active_y_mode
                is_supported = mode_val in supported_modes
                if is_active:
                    style = Style(
                        color=COLOR_BLUE,
                        bold=True,
                        meta={"@click": f"app.set_chart_y_mode({mode_val!r})"},
                    )
                elif is_supported:
                    style = Style(
                        dim=True,
                        meta={"@click": f"app.set_chart_y_mode({mode_val!r})"},
                    )
                else:
                    style = Style(
                        color="#64748b",
                        dim=True,
                        meta={"@click": f"app.set_chart_y_mode({mode_val!r})"},
                    )
                bar.append(f"[{lbl}]", style=style)
            return bar

        for cand in (make_bar(with_prefix=True), make_bar(with_prefix=False)):
            if cand.cell_len <= max_width:
                return cand

        active_lbl = next(
            (zh_lbl if is_zh else en_lbl)
            for mv, en_lbl, zh_lbl in CHART_Y_MODE_OPTIONS
            if mv == active_y_mode
        )
        tiny_labels: dict[ChartYMode, str] = (
            {"raw": "原始", "gain_pct": "+%", "multiple": "×"}
            if is_zh
            else {"raw": "Raw", "gain_pct": "+%", "multiple": "×"}
        )
        can_cycle = len(supported_modes) > 1
        compact_style = Style(
            color=COLOR_BLUE if can_cycle else None,
            bold=can_cycle,
            dim=not can_cycle,
            meta={"@click": "app.cycle_chart_y_mode(1)"},
        )
        for text_cand in (
            f"[{active_lbl}{' ▾' if can_cycle else ''}]",
            f"[{tiny_labels[active_y_mode]}{'▾' if can_cycle else ''}]",
        ):
            compact = Text(text_cand, style=compact_style, no_wrap=True)
            if compact.cell_len <= max_width:
                return compact
        return Text("", no_wrap=True)

    def build_kind_toggle(
        self,
        delegated_inner: str | None = None,
        *,
        active_y_mode: ChartYMode = "raw",
        supported_y_modes: Sequence[ChartYMode] = ("raw",),
        max_width: int = 120,
    ) -> Text:
        """Build responsive card header pairing `[● Milestones] [○ Search]` with Y-axis modes."""
        app = self.progress_app
        is_zh = app.language == "zh"

        def make_pair(
            labels: tuple[tuple[ChartKind, str], ...], *, prefix: str = "", sep: str = "  "
        ) -> Text:
            out = Text(no_wrap=True)
            if prefix:
                out.append(prefix, style="dim")
            for idx, (kind_val, lbl) in enumerate(labels):
                if idx > 0:
                    out.append(sep)
                active = self.chart_kind == kind_val
                dot = "● " if active else "○ "
                out.append(
                    f"[{dot}{lbl}]",
                    style=Style(
                        color=COLOR_BLUE if active else None,
                        bold=active,
                        dim=not active,
                        meta={"@click": f"app.set_chart_kind({kind_val!r})"},
                    ),
                )
            return out

        full_labels = tuple((kv, app.tr(lk)) for kv, lk in CHART_KIND_OPTIONS)
        short_labels: tuple[tuple[ChartKind, str], ...] = (
            (("milestones", "里程碑"), ("search", "轨迹"))
            if is_zh
            else (("milestones", "Milestones"), ("search", "Search"))
        )
        other_kind: ChartKind = "search" if self.chart_kind == "milestones" else "milestones"
        active_short = dict(short_labels)[self.chart_kind]
        compact_kind = Text(no_wrap=True)
        compact_kind.append(
            f"[● {active_short} ⇄]",
            style=Style(
                color=COLOR_BLUE,
                bold=True,
                meta={"@click": f"app.set_chart_kind({other_kind!r})"},
            ),
        )

        kind_candidates: list[Text] = []
        if delegated_inner:
            kind_candidates.append(
                make_pair(
                    full_labels,
                    prefix=app.tr("Inner experiments ({name})").format(name=delegated_inner)
                    + "   ",
                )
            )
        kind_candidates.append(make_pair(full_labels))
        kind_candidates.append(make_pair(short_labels, sep=" "))
        kind_candidates.append(compact_kind)

        for kind_part in kind_candidates:
            sep = "   " if kind_part is not compact_kind else " "
            rem = max_width - kind_part.cell_len - len(sep)
            if rem >= 5:
                y_bar = self.build_y_mode_toggle(
                    active_y_mode=active_y_mode,
                    supported_modes=supported_y_modes,
                    max_width=rem,
                )
                if (
                    y_bar.cell_len > 0
                    and (kind_part.cell_len + len(sep) + y_bar.cell_len) <= max_width
                ):
                    return Text.assemble(kind_part, sep, y_bar, no_wrap=True)
        for kind_part in kind_candidates:
            if kind_part.cell_len <= max_width:
                return kind_part
        return compact_kind

    def render(self) -> Text:
        """Render the metric/X-axis bar, card header with Y-axis modes, Kitty PNG, and milestone bar."""
        app = self.progress_app
        effective_region = self.effective_viewport_region()
        width = max(
            24,
            self.content_size.width or effective_region.width or (app.size.width - 4),
        )
        raw_height = (
            self.content_size.height
            if self.content_size.height > 0
            else (effective_region.height if effective_region.height > 0 else 14)
        )
        key = self.sync_selection()
        if key is None or not self.client_kitty_active():
            self.hide_overlay()
            return Text("", style="dim")

        source_dir, raw_items, baselines, comparable, delegated_inner = self.chart_data_source()
        observations = list(comparable.get(key, ()))
        baseline = baselines.get(key)
        supported_y_modes = supported_chart_y_modes(key[3], baseline, observations)
        active_y_mode = resolve_effective_y_mode(self.y_mode, key[3], baseline, observations)
        meta = self.build_meta(key)
        active_axis = self.effective_axis(observations, baseline, meta)
        toolbar = self.build_toolbar_line(width, active_axis)
        if raw_height < 5:
            self.hide_overlay()
            return toolbar

        available_height = raw_height - 1
        has_footer = self._has_milestone_footer_row(available_height)
        resizing_split = bool(getattr(app, "resizing_split", False))
        viewport_aspect = self._target_viewport_aspect()
        if resizing_split:
            milestones_png, search_png, needs_render = (None, None, False)
        else:
            pair_key = (
                source_dir,
                key,
                active_axis,
                active_y_mode,
                meta.dark_theme,
                viewport_aspect,
            )
            cached_pair = self._png_pair_cache.get(pair_key)
            cached_active = (
                (cached_pair[1] if self.chart_kind == "milestones" else cached_pair[2])
                if cached_pair is not None
                else None
            )
            if (
                cached_pair is not None
                and cached_pair[0] == id(meta)
                and cached_active is not None
                and cached_active.is_file()
            ):
                milestones_png, search_png, needs_render = (cached_pair[1], cached_pair[2], False)
            else:
                milestones_png, search_png, needs_render = self.resolve_inline_png_pair(
                    key,
                    active_axis,
                    observations,
                    baseline,
                    meta,
                    y_mode=active_y_mode,
                    only_kind=self.chart_kind,
                    viewport_aspect=viewport_aspect,
                )
                if not needs_render:
                    _, prev_m, prev_s = cached_pair if cached_pair is not None else (0, None, None)
                    self._png_pair_cache[pair_key] = (
                        id(meta),
                        milestones_png or prev_m,
                        search_png or prev_s,
                    )
                elif cached_pair is not None:
                    milestones_png, search_png = cached_pair[1], cached_pair[2]
        active_png = milestones_png if self.chart_kind == "milestones" else search_png
        if (needs_render or active_png is None) and not resizing_split:
            self.schedule_background_png_render(
                key,
                active_axis,
                y_mode=active_y_mode,
                chart_kind=self.chart_kind,
                dark_theme=meta.dark_theme,
                viewport_aspect=viewport_aspect,
            )

        scale = build_chart_scale(
            key[3],
            baseline,
            meta,
            y_mode=active_y_mode,
            observations=observations,
        )
        base_item = next(
            (
                item
                for item in raw_items
                if isinstance(item, ExplorationItem) and item.exploration_id == BASELINE_ID
            ),
            None,
        )
        stops = select_milestone_chain(
            observations,
            baseline,
            0 if base_item is not None else None,
            scale,
            meta,
        )

        layout_settled = (
            self.content_size.height <= 0 or effective_region.height == self.content_size.height
        )
        widget_layout_pending = self.region.width <= 0 or (
            self.content_size.height > 0 and self.region.height != self.content_size.height
        )
        tab_active = self._is_charts_tab_active()
        inner_width = max(1, width - 2)
        inner_height = max(1, available_height - 2)
        png_height = max(1, inner_height - (1 if has_footer else 0))
        kitty_ready = (
            not resizing_split
            and layout_settled
            and tab_active
            and effective_region.width > 0
            and active_png is not None
            and png_height >= 4
        )
        if not resizing_split and widget_layout_pending and tab_active:
            app.call_after_refresh(self.refresh)

        right_reserve = 13 if inner_width < 48 else 15
        title_toggle = self.build_kind_toggle(
            delegated_inner,
            active_y_mode=active_y_mode,
            supported_y_modes=supported_y_modes,
            max_width=max(14, inner_width - right_reserve),
        )
        max_right_rail = max(7, inner_width - (2 + title_toggle.cell_len + 1) - 3)
        right_rail = self.build_right_rail(
            key,
            observations,
            baseline,
            scale=scale,
            stops=stops,
            max_width=max_right_rail,
        )
        inner_rows = [Text(" " * inner_width, no_wrap=True) for _ in range(png_height)]
        if not kitty_ready and png_height >= 1:
            hint = (
                app.tr("Release divider to fit chart")
                if resizing_split
                else (
                    app.tr("Expand upper pane to view chart")
                    if png_height < 4
                    else app.tr("Rendering chart PNG…")
                )
            )
            pad_left = max(0, (inner_width - cell_len(hint)) // 2)
            inner_rows[png_height // 2] = Text(" " * pad_left + hint, style="dim", no_wrap=True)

        if has_footer:
            inner_rows.append(
                self.build_milestone_footer_line(
                    key=key,
                    observations=observations,
                    baseline=baseline,
                    scale=scale,
                    stops=stops,
                    inner_width=inner_width,
                )
            )

        rows: list[Text] = [
            toolbar,
            *wrap_chart_card(
                title=title_toggle,
                right_rail=right_rail,
                interior=inner_rows,
                width=width,
            ),
        ]
        if kitty_ready and active_png is not None:
            self.publish_overlay([(active_png, 1, 2, inner_width, png_height)])
        else:
            self.hide_overlay()
        return Text("\n", no_wrap=True).join(rows[:raw_height])

    def build_milestone_footer_line(
        self,
        *,
        key: ComparisonKey,
        observations: Sequence[Observation],
        baseline: MeasuredBaseline | None,
        scale: ChartScale,
        stops: Sequence[MilestoneStop],
        inner_width: int,
    ) -> Text:
        """Build 1-line clickable milestone progression strip synchronized to `scale.y_mode`."""
        app = self.progress_app
        is_zh = app.language == "zh"
        _, _, unit, direction = key
        short_unit = compact_metric_unit(unit)
        unit_suffix = f" {short_unit}" if (scale.y_mode == "raw" and short_unit) else ""
        unsupported_note = explain_unsupported_y_mode(
            direction,
            baseline,
            observations,
            is_zh=is_zh,
        )

        budget = max(8, inner_width - 2)
        prefix_txt = f"{app.tr('Milestones:')}  "
        note_budget = (
            min(cell_len(unsupported_note) + 3, max(0, budget // 2)) if unsupported_note else 0
        )
        chain_budget = max(10, budget - cell_len(prefix_txt) - note_budget)

        strict_stops: list[MilestoneStop] = []
        best_raw_so_far: float | None = None
        for stop in stops:
            if best_raw_so_far is None or (
                stop.raw_value > best_raw_so_far + 1e-9
                if direction == "higher"
                else stop.raw_value < best_raw_so_far - 1e-9
            ):
                strict_stops.append(stop)
                best_raw_so_far = stop.raw_value

        tokens: list[tuple[str, str, bool, bool]] = []
        for idx, stop in enumerate(strict_stops):
            is_peak = idx == len(strict_stops) - 1 and not stop.is_baseline
            badge = scale.badge_text(stop.raw_value, mathtext=False)
            if idx == len(strict_stops) - 1 and unit_suffix:
                badge = f"{badge}{unit_suffix}"
            tokens.append((stop.exploration_id, badge, stop.is_baseline, is_peak))

        def token_cells(tok: tuple[str, str, bool, bool]) -> int:
            eid, badge, _, _ = tok
            return cell_len(f"#{eid} {badge}")

        chosen_head: list[tuple[str, str, bool, bool]] = []
        chosen_tail: list[tuple[str, str, bool, bool]] = []
        elided = False
        if tokens:
            total_w = sum(token_cells(t) for t in tokens) + 3 * max(0, len(tokens) - 1)
            if total_w <= chain_budget or len(tokens) == 1:
                chosen_head = tokens
            else:
                head = tokens[0]
                tail = [tokens[-1]]
                used = token_cells(head) + 7 + token_cells(tokens[-1])
                if used <= chain_budget:
                    elided = True
                    chosen_head = [head]
                    for cand in reversed(tokens[1:-1]):
                        add_w = token_cells(cand) + 3
                        if used + add_w <= chain_budget:
                            tail.append(cand)
                            used += add_w
                        else:
                            break
                    tail.reverse()
                    chosen_tail = tail
                else:
                    chosen_tail = [tokens[-1]]

        line = Text(" ", no_wrap=True)
        if chosen_head or chosen_tail:
            line.append(prefix_txt, style="dim")

            def append_stop_token(tok: tuple[str, str, bool, bool]) -> None:
                eid, badge, is_base, is_peak = tok
                click = {"@click": f"app.jump_to_node({eid!r}, 'experiment')"}
                id_color = None if is_base else (COLOR_GREEN if is_peak else COLOR_BLUE)
                val_color = None if is_base else (COLOR_GREEN if is_peak else None)
                line.append(
                    f"#{eid}",
                    style=Style(color=id_color, bold=not is_base, dim=is_base, meta=click),
                )
                line.append(
                    f" {badge}",
                    style=Style(color=val_color, bold=is_peak, dim=is_base, meta=click),
                )

            for idx, tok in enumerate(chosen_head):
                if idx > 0:
                    line.append(" → ", style="dim")
                append_stop_token(tok)
            if elided:
                line.append(" → …", style="dim")
            for idx, tok in enumerate(chosen_tail):
                if chosen_head or idx > 0:
                    line.append(" → ", style="dim")
                append_stop_token(tok)
        elif not unsupported_note:
            line.append(
                "暂无正式里程碑点" if is_zh else "No official milestones yet",
                style="dim",
            )

        if unsupported_note:
            rem = inner_width - 1 - line.cell_len
            sep = "   " if line.cell_len > 1 else ""
            if rem >= cell_len(sep) + 10:
                line.append(sep, style="dim")
                line.append(unsupported_note, style=Style(color=COLOR_AMBER, dim=True))
        if line.cell_len < inner_width:
            line.append(" " * (inner_width - line.cell_len))
        elif line.cell_len > inner_width:
            line.truncate(inner_width, overflow="ellipsis")
        return line

    def build_right_rail(
        self,
        key: ComparisonKey,
        observations: list[Observation],
        baseline: MeasuredBaseline | None,
        *,
        scale: ChartScale,
        stops: Sequence[MilestoneStop],
        max_width: int = 80,
    ) -> Text:
        """Build mode-aligned top-right KPI summary and `PNG ↗` button."""
        app = self.progress_app
        _, _, unit, direction = key
        short_unit = compact_metric_unit(unit)
        png_btn = format_action_button(
            app.tr("PNG ↗"),
            action=f"open_chart_png({self.chart_kind!r})",
        )

        full_kpi = Text(no_wrap=True)
        short_kpi = Text(no_wrap=True)
        if self.chart_kind == "milestones":
            if stops:
                lead_stop = stops[-1]
                raw_txt = format_overview_number(lead_stop.raw_value)
                unit_txt = f" {short_unit}" if short_unit else ""
                gain = (
                    (
                        (
                            (lead_stop.raw_value - baseline.value)
                            if direction == "higher"
                            else (baseline.value - lead_stop.raw_value)
                        )
                        / abs(baseline.value)
                        * 100.0
                    )
                    if (not lead_stop.is_baseline and baseline is not None and baseline.value != 0)
                    else None
                )
                improved = gain is not None and gain > 0.05
                kpi_style = f"bold {COLOR_GREEN}" if improved else "dim"
                if scale.y_mode in ("gain_pct", "multiple"):
                    primary = scale.badge_text(lead_stop.raw_value, mathtext=False)
                    full_kpi.append(f"{primary} ({raw_txt}{unit_txt})", style=kpi_style)
                    short_kpi.append(primary, style=kpi_style)
                elif improved and gain is not None:
                    pct_txt = format_improvement_percent(gain)
                    full_kpi.append(f"{raw_txt}{unit_txt} ({pct_txt})", style=kpi_style)
                    short_kpi.append(pct_txt, style=kpi_style)
                else:
                    full_kpi.append(f"{raw_txt}{unit_txt}", style="dim")
                    short_kpi.append(raw_txt, style="dim")
        else:
            n_valid = sum(
                1
                for obs in observations
                if obs.measurement.status == "valid" and obs.measurement.value is not None
            )
            n_ref = sum(
                1
                for obs in observations
                if obs.measurement.status == "reference" and obs.measurement.value is not None
            )
            n_fail = sum(
                1
                for obs in observations
                if obs.measurement.status == "failed" and obs.stage is None
            )
            valid_lbl = app.tr("{valid} valid").format(valid=n_valid)
            stat_bits = [valid_lbl]
            if n_ref:
                stat_bits.append(app.tr("{screen} screen").format(screen=n_ref))
            if n_fail:
                stat_bits.append(app.tr("{failed} failed").format(failed=n_fail))
            if stops and scale.y_mode in ("gain_pct", "multiple"):
                lead_badge = scale.badge_text(stops[-1].raw_value, mathtext=False)
                if not stops[-1].is_baseline:
                    full_kpi.append(f"{lead_badge}  ", style=f"bold {COLOR_GREEN}")
            full_kpi.append("  ".join(stat_bits), style="dim")
            short_kpi.append(valid_lbl, style="dim")

        for kpi in (full_kpi, short_kpi):
            if kpi.cell_len > 0 and (kpi.cell_len + 2 + png_btn.cell_len) <= max_width:
                return Text.assemble(kpi, "  ", png_btn, no_wrap=True)
        return png_btn

    def build_toolbar_line(self, width: int, active_axis: ResolvedXAxis) -> Text:
        """Build strictly single-line row 0 pairing metric selector pills with X-axis switchers."""
        app = self.progress_app
        lang = app.language
        is_zh = lang == "zh"
        multi_cond = len({k[0] for k in self.ordered_keys}) > 1
        min_left = min(18, max(8, width // 3))
        right_budget = max(8, width - min_left - 2)

        def make_full_axis_bar(*, with_prefix: bool) -> Text:
            bar = Text(no_wrap=True)
            if with_prefix:
                bar.append(f"{app.tr('X-axis')} ", style="dim")
            for idx, (axis_val, english_label, chinese_label) in enumerate(CHART_AXIS_OPTIONS):
                if idx > 0:
                    bar.append(" ")
                active = active_axis == axis_val
                axis_label = chinese_label if is_zh else english_label
                bar.append(
                    f"[{axis_label}]",
                    style=Style(
                        color=COLOR_BLUE if active else None,
                        bold=active,
                        dim=not active,
                        meta={"@click": f"set_axis({axis_val!r})"},
                    ),
                )
            return bar

        axis_ids = [opt[0] for opt in CHART_AXIS_OPTIONS]
        active_axis_idx = axis_ids.index(active_axis) if active_axis in axis_ids else 0
        next_axis = axis_ids[(active_axis_idx + 1) % len(axis_ids)]
        _, active_en, active_zh = CHART_AXIS_OPTIONS[active_axis_idx]
        active_lbl = active_zh if is_zh else active_en
        partner_axis: ResolvedXAxis = "step" if active_axis == "time" else "time"
        partner_lbl = (
            ("步次" if partner_axis == "step" else "时间")
            if is_zh
            else ("Step" if partner_axis == "step" else "Time")
        )

        cycle_style = Style(
            color=COLOR_BLUE,
            bold=True,
            meta={"@click": f"set_axis({next_axis!r})"},
        )
        partner_style = Style(dim=True, meta={"@click": f"set_axis({partner_axis!r})"})
        collapsed_pair = Text.assemble(
            (f"[● {active_lbl} ▾]", cycle_style),
            " ",
            (f"[{partner_lbl}]", partner_style),
            no_wrap=True,
        )
        collapsed_single = Text(f"[{active_lbl} ▾]", style=cycle_style, no_wrap=True)

        right = collapsed_single
        for cand in (
            make_full_axis_bar(with_prefix=True),
            make_full_axis_bar(with_prefix=False),
            collapsed_pair,
            collapsed_single,
        ):
            if cand.cell_len <= right_budget:
                right = cand
                break

        left_budget = max(6, width - right.cell_len - 2)
        selected_idx = (
            self.ordered_keys.index(self.selected_key)
            if self.selected_key in self.ordered_keys
            else 0
        )

        pill_labels: list[str] = []
        for metric_key in self.ordered_keys:
            cond_short = compact_condition_label(metric_key[0]) if multi_cond else ""
            metric_short = abbreviate_metric_name(metric_key[1], lang)
            arrow = "↑" if metric_key[3] == "higher" else "↓"
            pill_label = f"{cond_short} {metric_short} {arrow}".strip()
            pill_labels.append(pill_label)

        pill_widths = [
            cell_len(f"[{'●' if idx == selected_idx else '○'} {label}]")
            for idx, label in enumerate(pill_labels)
        ]

        def window_width(win_start: int, win_end: int) -> int:
            pills_total = sum(pill_widths[win_start:win_end]) + max(0, win_end - win_start - 1)
            arrows_total = (4 if win_start > 0 else 0) + (4 if win_end < len(pill_labels) else 0)
            return pills_total + arrows_total

        start = selected_idx
        end = selected_idx + 1
        while True:
            grew = False
            if end < len(pill_labels) and window_width(start, end + 1) <= left_budget:
                end += 1
                grew = True
            if start > 0 and window_width(start - 1, end) <= left_budget:
                start -= 1
                grew = True
            if not grew:
                break

        left = Text(no_wrap=True)
        if start > 0:
            left.append_text(format_action_button("‹", action="cycle_metric(-1)"))
            left.append(" ")
        for idx in range(start, end):
            if idx > start:
                left.append(" ")
            is_selected = idx == selected_idx
            dot = "● " if is_selected else "○ "
            left.append(
                f"[{dot}{pill_labels[idx]}]",
                style=Style(
                    color=COLOR_BLUE if is_selected else None,
                    bold=is_selected,
                    dim=not is_selected,
                    meta={"@click": f"select_metric({idx})"},
                ),
            )
        if end < len(pill_labels):
            left.append(" ")
            left.append_text(format_action_button("›", action="cycle_metric(1)"))

        if left.cell_len > left_budget:
            left.truncate(left_budget, overflow="ellipsis")
        gap = max(1, width - left.cell_len - right.cell_len)
        line = Text.assemble(left, " " * gap, right, no_wrap=True)
        if line.cell_len > width:
            line.truncate(width, overflow="ellipsis")
        return line


def client_ssh_active(root_session_directory: Path) -> bool:
    """Return `True` when the attached terminal client runs directly inside an SSH PTY."""
    marker = root_session_directory / WorkflowConfig.RUNTIME_DIR_NAME / CLIENT_SSH_FILENAME
    try:
        if marker.is_file():
            raw = marker.read_text(encoding="utf-8").strip()
            if raw in ("0", "1"):
                return raw == "1"
    except OSError:
        pass
    return bool(
        os.environ.get("SSH_CONNECTION")
        or os.environ.get("SSH_TTY")
        or os.environ.get("SSH_CLIENT")
    )


def _read_client_cell_aspect(root_session_directory: Path) -> float:
    """Read terminal cell `width_px / height_px` from `.client-cell-size` (default `0.48`)."""
    marker = root_session_directory / WorkflowConfig.RUNTIME_DIR_NAME / CLIENT_CELL_SIZE_FILENAME
    with suppress(OSError, ValueError):
        if marker.is_file():
            raw = marker.read_text(encoding="utf-8").strip().lower()
            if "x" in raw:
                w_str, h_str = raw.split("x", 1)
                w_px, h_px = int(w_str), int(h_str)
                if w_px > 0 and h_px > 0:
                    return min(0.85, max(0.30, w_px / h_px))
    return _DEFAULT_CELL_ASPECT


def hide_charts_overlay(
    root_session_directory: Path,
    *,
    previous: str = "",
    force: bool = False,
) -> str:
    """Write `{"visible": false}` to `.charts-overlay.json` whenever an overlay is active on disk."""
    overlay_path = (
        root_session_directory / WorkflowConfig.RUNTIME_DIR_NAME / CHARTS_OVERLAY_FILENAME
    )
    payload = '{"visible": false, "charts": []}'
    disk_has_active_overlay = False
    if overlay_path.is_file():
        with suppress(OSError):
            raw_disk = overlay_path.read_text(encoding="utf-8").strip()
            if raw_disk == payload:
                return payload
            disk_has_active_overlay = bool(raw_disk)
    if disk_has_active_overlay or previous or (force and overlay_path.is_file()):
        with suppress(OSError):
            write_private_text(overlay_path, payload + "\n")
            return payload
    return ""


def wrap_chart_card(
    *,
    title: str | Text,
    right_rail: Text,
    interior: Sequence[Text],
    width: int,
) -> list[Text]:
    """Wrap `interior` rows inside a rounded `╭─ title ─── right_rail ─╮` card of `width` cells."""
    inner_width = max(2, width - 2)
    title_text = title.copy() if isinstance(title, Text) else Text(title, style="bold")
    title_text.no_wrap = True
    left_width = 2 + title_text.cell_len + 1

    right_copy = right_rail.copy()
    max_right = max(0, inner_width - left_width - 3)
    if right_copy.cell_len > max_right:
        right_copy.truncate(max_right, overflow="ellipsis")
    right_total = (right_copy.cell_len + 3) if right_copy.cell_len > 0 else 0
    fill = max(0, inner_width - left_width - right_total)

    top = Text(no_wrap=True)
    top.append("╭─ ", style="dim")
    top.append_text(title_text)
    top.append(" " + ("─" * fill), style="dim")
    if right_total > 0:
        top.append(" ")
        top.append_text(right_copy)
        top.append(" ─", style="dim")
    top.append("╮", style="dim")

    lines: list[Text] = [top]
    for row in interior:
        fitted = row.copy()
        fitted.no_wrap = True
        if fitted.cell_len != inner_width:
            fitted.truncate(inner_width, overflow="ellipsis", pad=True)
        lines.append(Text.assemble(("│", "dim"), fitted, ("│", "dim"), no_wrap=True))
    lines.append(Text("╰" + ("─" * inner_width) + "╯", style="dim", no_wrap=True))
    return lines


def prune_chart_cache_directory(
    cache_directory: Path, *, max_files: int = MAX_CACHED_CHART_FILES
) -> None:
    """Keep at most `max_files` recent `.png` entries inside `cache_directory`."""
    if not cache_directory.is_dir():
        return
    entries: list[tuple[int, Path]] = []
    for candidate in cache_directory.iterdir():
        if candidate.is_file() and candidate.suffix == ".png":
            with suppress(OSError):
                entries.append((candidate.stat().st_mtime_ns, candidate))
    if len(entries) <= max_files:
        return
    entries.sort(key=lambda pair: pair[0], reverse=True)
    for _, stale_file in entries[max_files:]:
        with suppress(OSError):
            stale_file.unlink(missing_ok=True)


def open_file_in_system_viewer(path: Path) -> None:
    """Open `path` non-blockingly in the platform's default desktop viewer."""
    from forersi.utils.process import reap_detached_popen_in_background

    resolved = str(path.resolve())
    if sys.platform == "darwin":
        proc = subprocess.Popen(
            ["open", resolved],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        reap_detached_popen_in_background(proc)
    elif os.name == "nt":
        os.startfile(resolved)  # type: ignore[attr-defined]
    else:
        proc = subprocess.Popen(
            ["xdg-open", resolved],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        reap_detached_popen_in_background(proc)
