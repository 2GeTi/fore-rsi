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
import hashlib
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
from textual.widgets import Static

from forersi.config import WorkflowConfig
from forersi.reporting import (
    BASELINE_ID,
    ComparisonKey,
    MeasuredBaseline,
    Observation,
    format_improvement_percent,
)
from forersi.reporting.chart_layout import (
    ChartSessionMeta,
    ResolvedXAxis,
    build_chart_scale,
    build_chart_session_meta,
    has_meaningful_time_axis,
    select_milestone_chain,
)
from forersi.reporting.progress_charts import render_progress_charts
from forersi.reporting.task_report import (
    REPORT_ASSETS_DIRECTORY,
    comparison_asset_stems,
)
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.task_state import read_reference_landmarks

from .detail_widgets import format_action_button, format_overview_number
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
CHARTS_OVERLAY_FILENAME = ".charts-overlay.json"
CHART_CACHE_DIRNAME = ".chart_cache"
LOCAL_INLINE_CHART_DPI = 200
SSH_INLINE_CHART_DPI = 144
MAX_CACHED_CHART_FILES = 36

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
        self.rendering_keys: set[tuple[Path, ComparisonKey, ResolvedXAxis]] = set()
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

    def build_meta(self, key: ComparisonKey, *, compact_unit: bool = True) -> ChartSessionMeta:
        """Build session-wide `ChartSessionMeta` for `key` including external reference lines."""
        app = self.progress_app
        source_dir, raw_items, _, _, delegated_inner = self.chart_data_source()
        items_list = [item for item in raw_items if isinstance(item, ExplorationItem)]
        condition, metric, unit, _ = key
        resolved_unit = (compact_metric_unit(unit) or unit) if compact_unit else unit
        base_item = next((item for item in items_list if item.exploration_id == BASELINE_ID), None)
        landmarks = read_reference_landmarks(source_dir)
        matched_refs = tuple(
            (lm.label, lm.value)
            for lm in landmarks
            if lm.condition == condition and lm.metric == metric
        )
        return build_chart_session_meta(
            condition=condition,
            metric=metric,
            unit=resolved_unit,
            is_zh=app.language == "zh",
            items=items_list,
            usage=None if delegated_inner else app.usage_summary,
            baseline_name=base_item.name if base_item is not None else "",
            reference_lines=matched_refs,
            include_stage_history=False,
        )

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
        _, _, baselines, comparable, _ = self.chart_data_source()
        resolved_key = key if key in comparable else self.sync_selection()
        if resolved_key is None:
            return
        resolved_kind = kind if kind in VALID_CHART_KINDS else self.chart_kind
        observations = list(comparable.get(resolved_key, ()))
        baseline = baselines.get(resolved_key)
        meta = self.build_meta(resolved_key, compact_unit=False)
        has_time = has_meaningful_time_axis(observations, baseline, meta)
        axis = self.effective_axis(observations, baseline, meta)
        milestones_png, search_png = self.find_existing_png_pair(
            resolved_key,
            axis,
            has_time=has_time,
        )
        target = milestones_png if resolved_kind == "milestones" else search_png
        if target is None or not target.is_file():
            milestones_png, search_png = await asyncio.to_thread(
                self.render_cached_png_pair,
                resolved_key,
                axis,
            )
            target = milestones_png if resolved_kind == "milestones" else search_png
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

    def inline_chart_dpi(self) -> int:
        """Choose compact DPI when streaming inline Base64 over an SSH PTY, full DPI locally."""
        return (
            SSH_INLINE_CHART_DPI
            if client_ssh_active(self.progress_app.root_session_directory)
            else LOCAL_INLINE_CHART_DPI
        )

    def build_inline_cache_signature(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
        observations: Sequence[Observation],
        baseline: MeasuredBaseline | None,
        meta: ChartSessionMeta,
        *,
        dpi: int,
    ) -> str:
        """Hash only plotted chart values so heartbeat/token file mtimes never trigger re-uploads."""
        series_rows = [
            (
                obs.exploration_id,
                obs.index,
                obs.adopted,
                obs.stage,
                obs.evaluation_step,
                obs.measurement.status,
                None if obs.measurement.value is None else round(float(obs.measurement.value), 8),
                None
                if obs.measured_at_seconds is None
                else round(float(obs.measured_at_seconds), 1),
            )
            for obs in observations
        ]
        axis_meta: object
        if axis == "cost":
            axis_meta = round(meta.total_cost_usd, 3)
        elif axis == "tokens":
            axis_meta = int(meta.total_tokens // 5000)
        elif axis == "calls":
            axis_meta = meta.total_turns
        elif axis == "compute":
            axis_meta = int(meta.experiment_unit_seconds // 10)
        else:
            axis_meta = None
        payload = {
            "v": 2,
            "key": list(key),
            "axis": axis,
            "dpi": dpi,
            "zh": meta.is_zh,
            "baseline": None if baseline is None else round(float(baseline.value), 8),
            "refs": [[lbl, round(float(val), 8)] for lbl, val in meta.reference_lines],
            "total_explorations": meta.total_explorations,
            "axis_meta": axis_meta,
            "rows": series_rows,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:24]

    def resolve_inline_png_pair(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
        observations: Sequence[Observation],
        baseline: MeasuredBaseline | None,
        meta: ChartSessionMeta,
    ) -> tuple[Path | None, Path | None, bool]:
        """Return `(milestones_png, search_png, needs_render)` from `.chart_cache/` static PNGs.

        Preserves existing `.chart_cache/*.png` files while `needs_render` is `True` so background
        chart updates swap in place without flickering or deleting active Kitty overlays.
        """
        source_dir, _, _, comparable, _ = self.chart_data_source()
        stems = comparison_asset_stems(list(comparable))
        stem = stems.get(key)
        if not stem:
            return (None, None, False)
        cache_dir = source_dir / WorkflowConfig.RUNTIME_DIR_NAME / CHART_CACHE_DIRNAME
        milestones_png = cache_dir / f"{stem}-{axis}-milestones.png"
        search_png = cache_dir / f"{stem}-{axis}-search.png"
        sig_file = cache_dir / f"{stem}-{axis}.sig"
        has_milestones = milestones_png.is_file() and milestones_png.stat().st_size > 0
        has_search = search_png.is_file() and search_png.stat().st_size > 0
        expected_sig = self.build_inline_cache_signature(
            key,
            axis,
            observations,
            baseline,
            meta,
            dpi=self.inline_chart_dpi(),
        )
        sig_matches = False
        if has_milestones and has_search and sig_file.is_file():
            with suppress(OSError):
                sig_matches = sig_file.read_text(encoding="utf-8").strip() == expected_sig
        return (
            milestones_png if has_milestones else None,
            search_png if has_search else None,
            not (has_milestones and has_search and sig_matches),
        )

    def find_existing_png_pair(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
        *,
        has_time: bool,
    ) -> tuple[Path | None, Path | None]:
        """Locate up-to-date `(milestones_png, search_png)` in `report_assets/` or `.chart_cache/`."""
        app = self.progress_app
        source_dir, _, _, comparable, delegated_inner = self.chart_data_source()
        stems = comparison_asset_stems(list(comparable))
        stem = stems.get(key)
        if not stem:
            return (None, None)
        assets_dir = source_dir / REPORT_ASSETS_DIRECTORY
        cache_dir = source_dir / WorkflowConfig.RUNTIME_DIR_NAME / CHART_CACHE_DIRNAME
        db_mtime = 0
        with suppress(OSError):
            db_mtime = (source_dir / "explorations" / "lineage.sqlite3").stat().st_mtime_ns
        usage_mtime = 0
        if axis in ("cost", "calls", "tokens", "compute"):
            with suppress(OSError):
                usage_mtime = (
                    (source_dir / WorkflowConfig.RUNTIME_DIR_NAME / "usage.json").stat().st_mtime_ns
                )
        min_mtime = max(db_mtime, usage_mtime)

        def pick_fresh(candidates: Sequence[Path], *, allow_older_report: bool) -> Path | None:
            for candidate in candidates:
                try:
                    candidate_stat = candidate.stat()
                except OSError:
                    continue
                if candidate_stat.st_size <= 0:
                    continue
                if (
                    allow_older_report and candidate.parent == assets_dir
                ) or candidate_stat.st_mtime_ns >= min_mtime:
                    return candidate
            return None

        allow_report = (not delegated_inner) and app.has_task_report and not app.show_live_progress
        if axis == "time":
            m_candidates: tuple[Path, ...] = (
                assets_dir / f"{stem}-time-milestones.png",
                cache_dir / f"{stem}-time-milestones.png",
            )
            s_candidates: tuple[Path, ...] = (
                (
                    assets_dir / f"{stem}-search.png",
                    cache_dir / f"{stem}-time-search.png",
                )
                if has_time
                else (cache_dir / f"{stem}-time-search.png",)
            )
        elif axis == "step":
            m_candidates = (
                assets_dir / f"{stem}-milestones.png",
                cache_dir / f"{stem}-step-milestones.png",
            )
            s_candidates = (
                (
                    assets_dir / f"{stem}-step-search.png",
                    cache_dir / f"{stem}-step-search.png",
                )
                if has_time
                else (
                    assets_dir / f"{stem}-search.png",
                    cache_dir / f"{stem}-step-search.png",
                )
            )
        else:
            m_candidates = (cache_dir / f"{stem}-{axis}-milestones.png",)
            s_candidates = (cache_dir / f"{stem}-{axis}-search.png",)
        return (
            pick_fresh(m_candidates, allow_older_report=allow_report),
            pick_fresh(s_candidates, allow_older_report=allow_report),
        )

    def render_cached_png_pair(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
    ) -> tuple[Path | None, Path | None]:
        """Render `(milestones_png, search_png)` for `(key, axis)` into `.chart_cache/`."""
        source_dir, raw_items, baselines, comparable, _ = self.chart_data_source()
        observations = comparable.get(key)
        if not observations:
            return (None, None)
        stems = comparison_asset_stems(list(comparable))
        stem = stems.get(key, "metric")
        cache_dir = source_dir / WorkflowConfig.RUNTIME_DIR_NAME / CHART_CACHE_DIRNAME
        cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        condition, metric, unit, direction = key
        objective = "Higher is better" if direction == "higher" else "Lower is better"
        title = f"{condition} · {metric} ({unit}) · {objective}"
        baseline = baselines.get(key)
        base_item = next(
            (
                item
                for item in raw_items
                if isinstance(item, ExplorationItem) and item.exploration_id == BASELINE_ID
            ),
            None,
        )
        baseline_idx = 0 if base_item is not None else None
        dpi = self.inline_chart_dpi()
        meta = self.build_meta(key, compact_unit=False)
        m_name, s_name = render_progress_charts(
            cache_dir,
            f"{stem}-{axis}",
            title,
            direction,
            list(observations),
            baseline_idx,
            baseline,
            meta=meta,
            x_axis=axis,
            write_svg=False,
            animate=False,
            dpi=dpi,
        )
        display_meta = self.build_meta(key, compact_unit=True)
        signature = self.build_inline_cache_signature(
            key,
            axis,
            observations,
            baseline,
            display_meta,
            dpi=dpi,
        )
        with suppress(OSError):
            write_private_text(cache_dir / f"{stem}-{axis}.sig", signature + "\n")
            prune_chart_cache_directory(cache_dir)
        return (cache_dir / m_name, cache_dir / s_name)

    def schedule_background_png_render(self, key: ComparisonKey, axis: ResolvedXAxis) -> None:
        """Trigger non-blocking PNG generation when Kitty graphics needs an uncached chart pair."""
        app = self.progress_app
        source_dir, _, _, _, _ = self.chart_data_source()
        job_key = (source_dir, key, axis)
        if job_key in self.rendering_keys:
            return
        self.rendering_keys.add(job_key)

        async def worker() -> None:
            try:
                await asyncio.to_thread(self.render_cached_png_pair, key, axis)
            finally:
                self.rendering_keys.discard(job_key)
                if self.is_mounted and self.display:
                    self.refresh()

        app.call_later(lambda: asyncio.create_task(worker()))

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
        if getattr(app, "resizing_split", False) or not self.display or not placements:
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

    def build_kind_toggle(self, delegated_inner: str | None = None) -> Text:
        """Build clickable `[● Milestones]  [○ Search trajectory]` header toggle for the PNG card."""
        app = self.progress_app
        toggle = Text(no_wrap=True)
        if delegated_inner:
            toggle.append(
                app.tr("Inner experiments · {name}").format(name=delegated_inner) + "   ",
                style="dim",
            )
        for idx, (kind_val, label_key) in enumerate(CHART_KIND_OPTIONS):
            if idx > 0:
                toggle.append("  ")
            active = self.chart_kind == kind_val
            dot = "● " if active else "○ "
            toggle.append(
                f"[{dot}{app.tr(label_key)}]",
                style=Style(
                    color=COLOR_BLUE if active else None,
                    bold=active,
                    dim=not active,
                    meta={"@click": f"app.set_chart_kind({kind_val!r})"},
                ),
            )
        return toggle

    def render(self) -> Text:
        """Render the metric/axis selector bar above the full-width Kitty PNG overlay frame."""
        app = self.progress_app
        effective_region = self.effective_viewport_region()
        width = max(
            40,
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
        meta = self.build_meta(key, compact_unit=True)
        active_axis = self.effective_axis(observations, baseline, meta)
        toolbar = self.build_toolbar_line(width, active_axis)
        if raw_height < 5:
            self.hide_overlay()
            return toolbar

        available_height = raw_height - 1
        resizing_split = bool(getattr(app, "resizing_split", False))
        if resizing_split:
            milestones_png, search_png, needs_render = (None, None, False)
        else:
            milestones_png, search_png, needs_render = self.resolve_inline_png_pair(
                key,
                active_axis,
                observations,
                baseline,
                meta,
            )
        active_png = milestones_png if self.chart_kind == "milestones" else search_png
        if (needs_render or active_png is None) and not resizing_split:
            self.schedule_background_png_render(key, active_axis)

        layout_settled = (
            self.content_size.height <= 0 or effective_region.height == self.content_size.height
        )
        widget_layout_pending = self.region.width <= 0 or (
            self.content_size.height > 0 and self.region.height != self.content_size.height
        )
        kitty_ready = (
            not resizing_split
            and layout_settled
            and self.display
            and effective_region.width > 0
            and active_png is not None
            and available_height >= 6
        )
        if not resizing_split and widget_layout_pending and self.display:
            app.call_after_refresh(self.refresh)

        right_rail = self.build_right_rail(
            key,
            observations,
            baseline,
            meta=meta,
            source_items=raw_items,
        )
        inner_width = max(1, width - 2)
        inner_height = max(1, available_height - 2)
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
                title=self.build_kind_toggle(delegated_inner),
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
    ) -> Text:
        """Build the top-right KPI summary and `PNG ↗` hyperlink for the active PNG card."""
        app = self.progress_app
        _, _, unit, direction = key
        short_unit = compact_metric_unit(unit)
        right_rail = Text(no_wrap=True)
        items_pool = source_items if source_items is not None else app.items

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
                    compute_raw_gain_percent(lead_stop.raw_value, baseline, direction)
                    if not lead_stop.is_baseline
                    else None
                )
                if gain is not None and gain > 0.05:
                    right_rail.append(
                        f"{val_txt}{unit_txt} ({format_improvement_percent(gain)})",
                        style=f"bold {COLOR_GREEN}",
                    )
                else:
                    right_rail.append(f"{val_txt}{unit_txt}", style="dim")
                right_rail.append(" · ", style="dim")
        else:
            valid_rows = [
                obs
                for obs in observations
                if obs.measurement.status == "valid" and obs.measurement.value is not None
            ]
            ref_rows = [
                obs
                for obs in observations
                if obs.measurement.status == "reference" and obs.measurement.value is not None
            ]
            failed_rows = [
                obs
                for obs in observations
                if obs.measurement.status == "failed" and obs.stage is None
            ]
            stat_bits = [app.tr("{valid} valid").format(valid=len(valid_rows))]
            if ref_rows:
                stat_bits.append(app.tr("{screen} screen").format(screen=len(ref_rows)))
            if failed_rows:
                stat_bits.append(app.tr("{failed} failed").format(failed=len(failed_rows)))
            right_rail.append(" · ".join(stat_bits), style="dim")
            right_rail.append(" · ", style="dim")

        right_rail.append_text(
            format_action_button(
                app.tr("PNG ↗"),
                action=f"app.open_chart_png({self.chart_kind!r})",
            )
        )
        return right_rail

    def build_toolbar_line(self, width: int, active_axis: ResolvedXAxis) -> Text:
        """Build row 0 pairing clickable metric selector pills on the left with 6 X-axis pills on the right."""
        app = self.progress_app
        lang = app.language
        is_zh = lang == "zh"
        multi_cond = len({k[0] for k in self.ordered_keys}) > 1

        right = Text(no_wrap=True)
        right.append(f"{app.tr('X-axis')} ", style="dim")
        for idx, (axis_val, english_label, chinese_label) in enumerate(CHART_AXIS_OPTIONS):
            if idx > 0:
                right.append(" ")
            active = active_axis == axis_val
            axis_label = chinese_label if is_zh else english_label
            right.append(
                f"[{axis_label}]",
                style=Style(
                    color=COLOR_BLUE if active else None,
                    bold=active,
                    dim=not active,
                    meta={"@click": f"app.set_chart_axis({axis_val!r})"},
                ),
            )

        left_budget = max(8, width - right.cell_len - 2)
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
        return Text.assemble(left, " " * gap, right, no_wrap=True)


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


def hide_charts_overlay(
    root_session_directory: Path,
    *,
    previous: str = "",
    force: bool = False,
) -> str:
    """Write `{"visible": false}` to `.charts-overlay.json` when this viewer owns or resets an overlay."""
    overlay_path = (
        root_session_directory / WorkflowConfig.RUNTIME_DIR_NAME / CHARTS_OVERLAY_FILENAME
    )
    payload = '{"visible": false, "charts": []}'
    if previous == payload and overlay_path.is_file():
        return payload
    if previous or (force and overlay_path.is_file()):
        with suppress(OSError):
            write_private_text(overlay_path, payload + "\n")
            return payload
    return ""


def compute_raw_gain_percent(
    value: float,
    baseline: MeasuredBaseline | None,
    direction: str,
) -> float | None:
    """Compute signed percentage gain of `value` relative to `baseline` toward `direction`."""
    if baseline is None or baseline.value == 0:
        return None
    if direction == "higher":
        return ((value - baseline.value) / abs(baseline.value)) * 100.0
    return ((baseline.value - value) / abs(baseline.value)) * 100.0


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
    """Keep at most `max_files` recent `.png`/`.sig` entries inside `cache_directory`."""
    if not cache_directory.is_dir():
        return
    entries: list[tuple[int, Path]] = []
    for candidate in cache_directory.iterdir():
        if candidate.is_file() and candidate.suffix in (".png", ".sig"):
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
