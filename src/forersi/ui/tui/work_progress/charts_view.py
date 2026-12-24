# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Upper `Progress charts` view for terminals supporting inline Kitty PNG graphics, plus PNG opener.

Only activates as an inline upper tab when `forersi-terminal` reports an attached Kitty-graphics
host terminal (`.client-kitty == "1"`), compositing real high-DPI Matplotlib PNGs
(`<session>/report_assets/*.png` or `.chart_cache/*.png`) directly inside a full-width card with a
2-way `Milestones` / `Search trajectory` toggle. On character-only terminals without inline PNG
support (such as macOS `Terminal.app`), the upper tab is omitted completely and users open the real
PNG files via 1-click hyperlinks in `Overview`.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from contextlib import suppress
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
from forersi.reporting.chart_layout import (
    ChartSessionMeta,
    ResolvedXAxis,
    build_chart_scale,
    build_chart_session_meta,
    has_meaningful_time_axis,
    select_milestone_chain,
)
from forersi.reporting.progress_charts import (
    are_cached_progress_charts_fresh,
    render_progress_charts,
)
from forersi.reporting.task_report import (
    REPORT_ASSETS_DIRECTORY,
    comparison_asset_stems,
)
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.task_state import read_reference_landmarks

from .detail_widgets import (
    format_action_button,
    format_overview_number,
    read_client_light_signal,
)
from .exploration_graph import (
    abbreviate_metric_name,
    compact_condition_label,
)
from .i18n import (
    COLOR_BLUE,
    COLOR_GREEN,
    compact_metric_unit,
)
from .resource_status import read_inner_experiment_pulse
from .subworkflow_sessions import file_stat_signature

if TYPE_CHECKING:
    from .app import WorkProgressApp

__all__ = [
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
MAX_CACHED_CHART_FILES = 36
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


class ProgressChartsView(Static):
    """Full-width native Kitty PNG chart viewer (`Milestones` / `Search trajectory` switcher)."""

    DEFAULT_CSS = """
    ProgressChartsView {
        height: 1fr;
        width: 1fr;
        overflow: hidden;
    }
    """

    def __init__(self) -> None:
        """Initialize active chart kind, selected metric key, X-axis preference, and PNG cache state."""
        super().__init__(id="progress-charts", markup=False)
        self.auto_links = False
        self.chart_kind: ChartKind = "milestones"
        self.selected_key: ComparisonKey | None = None
        self.x_axis: ResolvedXAxis = "time"
        self.user_selected_axis: bool = False
        self.ordered_keys: list[ComparisonKey] = []
        self.rendering_keys: set[tuple[Path, ComparisonKey, ResolvedXAxis, bool, float | None]] = (
            set()
        )
        self._render_tasks: set[asyncio.Task[None]] = set()
        self._meta_cache: dict[tuple[object, ...], ChartSessionMeta] = {}
        self._png_pair_cache: dict[
            tuple[Path, ComparisonKey, ResolvedXAxis, bool, float | None],
            tuple[Path | None, Path | None],
        ] = {}
        self.last_overlay_payload: str = ""
        self.last_overlay_stat: tuple[int, int] | None = None

    @property
    def progress_app(self) -> WorkProgressApp:
        """Return the owning `WorkProgressApp` instance."""
        return cast("WorkProgressApp", self.app)

    def reset_for_session(self) -> None:
        """Clear session-specific metric and axis selection when switching outer/inner sessions."""
        self.selected_key = None
        self.user_selected_axis = False
        self.ordered_keys = []
        self._meta_cache.clear()
        self._png_pair_cache.clear()
        self.hide_overlay()

    def has_chart_data(self) -> bool:
        """Return `True` when at least one comparable series has numeric measurements."""
        return bool(self.sorted_numeric_keys())

    def charts_tab_available(self) -> bool:
        """Return `True` when `#charts-graph-tab` should be shown on a Kitty-PNG terminal.

        Shown from session startup for chart-producing workflows (`Task` and `RSI` sessions) so the
        top tab bar stays stable and presents the empty state before `#0` lands measurements, while
        omitting the tab on non-Kitty terminals and chart-less sidecar or maintenance sessions.
        """
        if not self.client_kitty_active():
            return False
        return self.has_chart_data() or self.progress_app.supports_progress_charts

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
        """Return `(session_dir, items, baselines, comparable_groups, delegated_inner_name)`.

        When viewing a Workflow-layer outer RSI session whose own outer workflow nodes do not yet have
        numeric benchmark series, seamlessly proxies the active inner experiment session's live
        benchmark curves so `Progress charts` works directly on the Workflow layer.
        """
        app = self.progress_app
        has_own_numeric = any(
            app.baselines.get(key) is not None
            or any(obs.measurement.value is not None for obs in observations)
            for key, observations in app.comparable_groups.items()
        )
        if has_own_numeric:
            return (
                app.session_directory,
                app.items,
                app.baselines,
                app.comparable_groups,
                None,
            )
        if getattr(app, "is_root_view", True):
            pulse = (
                app.inner_experiment_pulse
                if getattr(app, "inner_experiment_pulse_polled", False)
                else read_inner_experiment_pulse(app.session_directory)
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
            app.session_directory,
            app.items,
            app.baselines,
            app.comparable_groups,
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

    def select_metric_index(self, index: int) -> None:
        """Switch to metric pill `index` and refresh the chart canvas."""
        keys = self.sorted_numeric_keys()
        if 0 <= index < len(keys):
            self.selected_key = keys[index]
            self.refresh()

    def cycle_metric(self, delta: int) -> None:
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

    def set_axis_mode(self, mode: str) -> None:
        """Switch X-axis across `'time'`, `'step'`, `'cost'`, `'calls'`, `'tokens'`, `'compute'`."""
        if mode in VALID_CHART_AXES:
            changed = (not self.user_selected_axis) or (mode != self.x_axis)
            self.x_axis = cast("ResolvedXAxis", mode)
            self.user_selected_axis = True
            if changed:
                self.refresh()

    def is_dark_theme(self) -> bool:
        """Resolve dark vs light TUI chart theme from live `runtime/.client-light` or Textual theme."""
        app = self.progress_app
        client_light = read_client_light_signal(app.root_session_directory)
        if client_light is not None:
            return not client_light
        return bool(app.current_theme.dark)

    def build_meta(self, key: ComparisonKey, *, dark_theme: bool | None = None) -> ChartSessionMeta:
        """Build session-wide `ChartSessionMeta` for `key`, caching across 15s live clock buckets."""
        app = self.progress_app
        source_dir, raw_items, _, _, delegated_inner = self.chart_data_source()
        items_list = [item for item in raw_items if isinstance(item, ExplorationItem)]
        resolved_dark = self.is_dark_theme() if dark_theme is None else dark_theme
        usage = None if delegated_inner else app.usage_summary
        clock_bucket = int((usage.active_seconds or 0.0) // 15.0) if usage is not None else -1
        meta_sig = (
            source_dir,
            key,
            app.language == "zh",
            resolved_dark,
            len(items_list),
            tuple(
                (it.exploration_id, it.status, it.measured_at_seconds, it.completed_at_seconds)
                for it in items_list
            ),
            clock_bucket,
            round(usage.total.cost_usd, 2) if usage is not None else 0.0,
            usage.total.turns if usage is not None else 0,
        )
        cached = self._meta_cache.get(meta_sig)
        if cached is not None:
            return cached
        condition, metric, unit, _ = key
        base_item = next((item for item in items_list if item.exploration_id == BASELINE_ID), None)
        landmarks = read_reference_landmarks(source_dir)
        matched_refs = tuple(
            (lm.label, lm.value) for lm in match_active_landmarks_for_key(key, landmarks)
        )
        built = build_chart_session_meta(
            condition=condition,
            metric=metric,
            unit=unit,
            is_zh=app.language == "zh",
            items=items_list,
            usage=usage,
            baseline_name=base_item.name if base_item is not None else "",
            reference_lines=matched_refs,
            include_stage_history=False,
            session_directory=source_dir,
            outer_session_directory=app.session_directory if delegated_inner else None,
            dark_theme=resolved_dark,
        )
        if len(self._meta_cache) >= 24:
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
        root_dir = getattr(self.app, "root_session_directory", None)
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
        """Ensure the requested `milestones` or `search` PNG exists on disk and open it externally."""
        app = self.progress_app
        source_dir, _, baselines, comparable, delegated_inner = self.chart_data_source()
        resolved_key = key if key in comparable else self.sync_selection()
        if resolved_key is None:
            return
        resolved_kind = kind if kind in VALID_CHART_KINDS else self.chart_kind
        observations = list(comparable.get(resolved_key, ()))
        baseline = baselines.get(resolved_key)
        meta = self.build_meta(resolved_key, dark_theme=False)
        has_time = has_meaningful_time_axis(observations, baseline, meta)
        axis = self.effective_axis(observations, baseline, meta)

        target: Path | None = None
        stem = comparison_asset_stems(list(comparable)).get(resolved_key)
        if stem and (not delegated_inner) and app.has_task_report and not app.show_live_progress:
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
                resolved_key, axis, observations, baseline, meta
            )
            if not needs_render:
                target = m_png if resolved_kind == "milestones" else s_png
        if target is None or not target.is_file():
            m_png, s_png = await asyncio.to_thread(
                self.render_cached_png_pair, resolved_key, axis, dark_theme=False
            )
            target = m_png if resolved_kind == "milestones" else s_png
        if target is None or not target.is_file():
            return
        try:
            open_file_in_system_viewer(target)
        except OSError as exc:
            app.notify(str(exc), severity="error")

    def client_kitty_active(self) -> bool:
        """Return `True` when `forersi-terminal` reports an attached Kitty-graphics client."""
        root_dir = self.progress_app.root_session_directory
        marker = root_dir / WorkflowConfig.RUNTIME_DIR_NAME / CLIENT_KITTY_FILENAME
        try:
            return marker.is_file() and marker.read_text(encoding="utf-8").strip() == "1"
        except OSError:
            return False

    def _is_charts_tab_active(self) -> bool:
        """Return `True` strictly when `ProgressChartsView` is displayed on the active `#charts-graph-tab`."""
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

    def _target_viewport_aspect(self) -> float | None:
        """Estimate fine-grained pixel `width / height` aspect of the inline Kitty chart interior."""
        region = self.effective_viewport_region()
        inner_cols = max(0, (self.content_size.width or region.width) - 2)
        inner_rows = max(0, (self.content_size.height or region.height) - 3)
        if inner_cols < 20 or inner_rows < 4:
            return None
        cell_aspect = _read_client_cell_aspect(self.progress_app.root_session_directory)
        raw_aspect = (inner_cols * cell_aspect) / max(1, inner_rows)
        quantized = round(raw_aspect * 20.0) / 20.0
        return min(4.80, max(1.60, quantized))

    def inline_chart_dpi(self) -> int:
        """Choose compact DPI when streaming inline Base64 over an SSH PTY, full DPI locally."""
        return (
            SSH_INLINE_CHART_DPI
            if client_ssh_active(self.progress_app.root_session_directory)
            else LOCAL_INLINE_CHART_DPI
        )

    def _chart_cache_spec(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
        *,
        dark_theme: bool,
    ) -> tuple[Path, str, str, str, int | None] | None:
        """Resolve `(cache_dir, cache_stem, title, direction, baseline_idx)` for `key`."""
        source_dir, raw_items, _, comparable, _ = self.chart_data_source()
        stem = comparison_asset_stems(list(comparable)).get(key)
        if not stem:
            return None
        cache_dir = source_dir / WorkflowConfig.RUNTIME_DIR_NAME / CHART_CACHE_DIRNAME
        condition, metric, unit, direction = key
        objective = "Higher is better" if direction == "higher" else "Lower is better"
        title = f"{condition} · {metric} ({unit}) · {objective}"
        has_base = any(
            isinstance(item, ExplorationItem) and item.exploration_id == BASELINE_ID
            for item in raw_items
        )
        cache_stem = f"{stem}-{axis}-dark" if dark_theme else f"{stem}-{axis}"
        return (cache_dir, cache_stem, title, direction, (0 if has_base else None))

    def resolve_inline_png_pair(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
        observations: Sequence[Observation],
        baseline: MeasuredBaseline | None,
        meta: ChartSessionMeta,
        *,
        viewport_aspect: float | None = None,
    ) -> tuple[Path | None, Path | None, bool]:
        """Return `(milestones_png, search_png, needs_render)` from `.chart_cache/` static PNGs."""
        spec = self._chart_cache_spec(key, axis, dark_theme=meta.dark_theme)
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
            dpi=self.inline_chart_dpi(),
            wide_layout=True,
            viewport_aspect=effective_aspect,
        )

    def render_cached_png_pair(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
        *,
        dark_theme: bool | None = None,
        viewport_aspect: float | None = None,
    ) -> tuple[Path | None, Path | None]:
        """Render `(milestones_png, search_png)` for `(key, axis)` into `.chart_cache/`."""
        _, _, baselines, comparable, _ = self.chart_data_source()
        observations = comparable.get(key)
        if not observations:
            return (None, None)
        meta = self.build_meta(key, dark_theme=dark_theme)
        spec = self._chart_cache_spec(key, axis, dark_theme=meta.dark_theme)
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
            list(observations),
            baseline_idx,
            baselines.get(key),
            meta=meta,
            x_axis=axis,
            write_svg=False,
            animate=False,
            dpi=self.inline_chart_dpi(),
            wide_layout=True,
            viewport_aspect=effective_aspect,
        )
        with suppress(OSError):
            prune_chart_cache_directory(cache_dir)
        return (cache_dir / m_name, cache_dir / s_name)

    def schedule_background_png_render(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
        *,
        dark_theme: bool,
        viewport_aspect: float | None = None,
    ) -> None:
        """Trigger non-blocking PNG generation when Kitty graphics needs an uncached chart pair."""
        app = self.progress_app
        source_dir, _, _, _, _ = self.chart_data_source()
        effective_aspect = (
            self._target_viewport_aspect() if viewport_aspect is None else viewport_aspect
        )
        job_key = (source_dir, key, axis, dark_theme, effective_aspect)
        if job_key in self.rendering_keys:
            return
        self.rendering_keys.add(job_key)

        async def worker() -> None:
            try:
                m_out, s_out = await asyncio.to_thread(
                    self.render_cached_png_pair,
                    key,
                    axis,
                    dark_theme=dark_theme,
                    viewport_aspect=effective_aspect,
                )
                if m_out is not None or s_out is not None:
                    self._png_pair_cache[job_key] = (m_out, s_out)
            finally:
                self.rendering_keys.discard(job_key)
                if self.is_mounted and self._is_charts_tab_active():
                    self.refresh()

        def _start_worker() -> None:
            task = asyncio.create_task(worker())
            self._render_tasks.add(task)
            task.add_done_callback(self._render_tasks.discard)

        app.call_later(_start_worker)

    def prewarm_selected_chart(self) -> None:
        """Pre-render the active or primary metric's inline PNG pair off-thread so tab switch is instant."""
        if not self.client_kitty_active():
            return
        key = self.sync_selection()
        if key is None:
            return
        _, _, baselines, comparable, _ = self.chart_data_source()
        observations = list(comparable.get(key, ()))
        if not observations and baselines.get(key) is None:
            return
        dark = self.is_dark_theme()
        viewport_aspect = self._target_viewport_aspect()
        spec = self._chart_cache_spec(key, self.x_axis, dark_theme=dark)
        if spec is None:
            return
        cache_dir, cache_stem, _, _, _ = spec
        m_file = cache_dir / f"{cache_stem}-milestones.png"
        s_file = cache_dir / f"{cache_stem}-search.png"
        if not (m_file.is_file() and s_file.is_file()):
            self.schedule_background_png_render(
                key,
                self.x_axis,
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
        root_dir = app.root_session_directory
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

    def build_kind_toggle(
        self,
        delegated_inner: str | None = None,
        *,
        max_width: int = 120,
    ) -> Text:
        """Build responsive clickable `[● Milestones]  [○ Search trajectory]` card header toggle."""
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
        candidates: list[Text] = []
        if delegated_inner:
            candidates.append(
                make_pair(
                    full_labels,
                    prefix=app.tr("Inner experiments · {name}").format(name=delegated_inner)
                    + "   ",
                )
            )
        candidates.append(make_pair(full_labels))
        candidates.append(make_pair(short_labels, sep=" "))
        for cand in candidates:
            if cand.cell_len <= max_width:
                return cand

        other_kind: ChartKind = "search" if self.chart_kind == "milestones" else "milestones"
        active_short = dict(short_labels)[self.chart_kind]
        compact = Text(no_wrap=True)
        compact.append(
            f"[● {active_short} ⇄]",
            style=Style(
                color=COLOR_BLUE,
                bold=True,
                meta={"@click": f"app.set_chart_kind({other_kind!r})"},
            ),
        )
        return compact

    def render(self) -> Text:
        """Render the metric/axis selector bar above the full-width Kitty PNG overlay frame."""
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

        _, raw_items, baselines, comparable, delegated_inner = self.chart_data_source()
        observations = list(comparable.get(key, ()))
        baseline = baselines.get(key)
        meta = self.build_meta(key)
        active_axis = self.effective_axis(observations, baseline, meta)
        toolbar = self.build_toolbar_line(width, active_axis)
        if raw_height < 5:
            self.hide_overlay()
            return toolbar

        available_height = raw_height - 1
        resizing_split = bool(getattr(app, "resizing_split", False))
        viewport_aspect = self._target_viewport_aspect()
        if resizing_split:
            milestones_png, search_png, needs_render = (None, None, False)
        else:
            source_dir, _, _, _, _ = self.chart_data_source()
            pair_key = (source_dir, key, active_axis, meta.dark_theme, viewport_aspect)
            milestones_png, search_png, needs_render = self.resolve_inline_png_pair(
                key,
                active_axis,
                observations,
                baseline,
                meta,
                viewport_aspect=viewport_aspect,
            )
            if milestones_png is not None or search_png is not None:
                self._png_pair_cache[pair_key] = (milestones_png, search_png)
            elif pair_key in self._png_pair_cache:
                milestones_png, search_png = self._png_pair_cache[pair_key]
        active_png = milestones_png if self.chart_kind == "milestones" else search_png
        if (needs_render or active_png is None) and not resizing_split:
            self.schedule_background_png_render(
                key,
                active_axis,
                dark_theme=meta.dark_theme,
                viewport_aspect=viewport_aspect,
            )

        layout_settled = (
            self.content_size.height <= 0 or effective_region.height == self.content_size.height
        )
        widget_layout_pending = self.region.width <= 0 or (
            self.content_size.height > 0 and self.region.height != self.content_size.height
        )
        tab_active = self._is_charts_tab_active()
        kitty_ready = (
            not resizing_split
            and layout_settled
            and tab_active
            and effective_region.width > 0
            and active_png is not None
            and available_height >= 6
        )
        if not resizing_split and widget_layout_pending and tab_active:
            app.call_after_refresh(self.refresh)

        inner_width = max(1, width - 2)
        inner_height = max(1, available_height - 2)
        title_toggle = self.build_kind_toggle(
            delegated_inner,
            max_width=max(12, inner_width - 22),
        )
        max_right_rail = max(7, inner_width - (2 + title_toggle.cell_len + 1) - 3)
        right_rail = self.build_right_rail(
            key,
            observations,
            baseline,
            meta=meta,
            source_items=raw_items,
            max_width=max_right_rail,
        )
        inner_rows = [Text(" " * inner_width, no_wrap=True) for _ in range(inner_height)]
        if not kitty_ready and inner_height >= 1:
            hint = (
                app.tr("Release divider to fit chart")
                if resizing_split
                else (
                    app.tr("Expand upper pane to view chart")
                    if available_height < 6
                    else app.tr("Rendering chart PNG…")
                )
            )
            pad_left = max(0, (inner_width - cell_len(hint)) // 2)
            inner_rows[inner_height // 2] = Text(" " * pad_left + hint, style="dim", no_wrap=True)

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
            self.publish_overlay([(active_png, 1, 2, inner_width, inner_height)])
        else:
            self.hide_overlay()
        return Text("\n", no_wrap=True).join(rows[:raw_height])

    def build_right_rail(
        self,
        key: ComparisonKey,
        observations: list[Observation],
        baseline: MeasuredBaseline | None,
        *,
        meta: ChartSessionMeta,
        source_items: Sequence[object] | None = None,
        max_width: int = 80,
    ) -> Text:
        """Build top-right KPI summary and `PNG ↗` button, preserving clickable `PNG ↗` first."""
        app = self.progress_app
        _, _, unit, direction = key
        short_unit = compact_metric_unit(unit)
        items_pool = source_items if source_items is not None else app.items
        png_btn = format_action_button(
            app.tr("PNG ↗"),
            action=f"app.open_chart_png({self.chart_kind!r})",
        )

        full_kpi = Text(no_wrap=True)
        short_kpi = Text(no_wrap=True)
        if self.chart_kind == "milestones":
            base_item = next(
                (
                    item
                    for item in items_pool
                    if isinstance(item, ExplorationItem) and item.exploration_id == BASELINE_ID
                ),
                None,
            )
            scale = build_chart_scale(direction, baseline, meta)
            stops = select_milestone_chain(
                observations,
                baseline,
                0 if base_item is not None else None,
                scale,
                meta,
            )
            if stops:
                lead_stop = stops[-1]
                val_txt = format_overview_number(lead_stop.raw_value)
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
                if gain is not None and gain > 0.05:
                    pct_txt = format_improvement_percent(gain)
                    full_kpi.append(f"{val_txt}{unit_txt} ({pct_txt})", style=f"bold {COLOR_GREEN}")
                    short_kpi.append(pct_txt, style=f"bold {COLOR_GREEN}")
                else:
                    full_kpi.append(f"{val_txt}{unit_txt}", style="dim")
                    short_kpi.append(val_txt, style="dim")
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
                        meta={"@click": f"app.set_chart_axis({axis_val!r})"},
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
            meta={"@click": f"app.set_chart_axis({next_axis!r})"},
        )
        partner_style = Style(dim=True, meta={"@click": f"app.set_chart_axis({partner_axis!r})"})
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
            left.append_text(format_action_button("‹", action="app.cycle_chart_metric(-1)"))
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
                    meta={"@click": f"app.select_chart_metric({idx})"},
                ),
            )
        if end < len(pill_labels):
            left.append(" ")
            left.append_text(format_action_button("›", action="app.cycle_chart_metric(1)"))

        if left.cell_len > left_budget:
            left.truncate(left_budget, overflow="ellipsis")
        gap = max(1, width - left.cell_len - right.cell_len)
        line = Text.assemble(left, " " * gap, right, no_wrap=True)
        if line.cell_len > width:
            line.truncate(width, overflow="ellipsis")
        return line


def client_ssh_active(root_session_directory: Path) -> bool:
    """Return `True` when the attached terminal client runs directly inside an SSH PTY.

    Prefers `forersi-terminal`'s live `.client-ssh` marker (`"1"` for SSH PTY client, `"0"` for
    local client) so reattaching to a `--detach` server reflects the active client rather than the
    daemon's launch shell, falling back to `SSH_CONNECTION`/`SSH_TTY`/`SSH_CLIENT` before first frame.
    """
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
    resolved = str(path.resolve())
    if sys.platform == "darwin":
        subprocess.Popen(
            ["open", resolved],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    elif os.name == "nt":
        os.startfile(resolved)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(
            ["xdg-open", resolved],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
