# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Upper `Progress charts` view rendering side-by-side milestone and search trajectory charts.

Supports two synchronized presentation tiers:
- Native high-DPI Kitty PNG overlay (`<session>/report_assets/*.png` or live `.chart_cache/*.png`)
  composited directly by `forersi-terminal` when the attached host terminal supports Kitty graphics.
- High-resolution 2x4 Braille vector curves with clickable `#ID` node callouts, baseline `#0`
  reference rails, and 1-click `PNG ↗` external preview on terminals without inline PNG protocols
  (such as macOS `Terminal.app`, SSH sessions, and headless test harnesses).
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual import events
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
    CONTINUOUS_X_AXES,
    ChartSessionMeta,
    ResolvedXAxis,
    build_chart_scale,
    build_chart_session_meta,
    compute_search_frontier,
    format_continuous_axis_endpoints,
    has_meaningful_time_axis,
    observation_completion_key,
    resolve_milestone_coordinates,
    resolve_search_coordinates,
    select_milestone_chain,
)
from forersi.reporting.progress_charts import render_progress_charts
from forersi.reporting.task_report import (
    REPORT_ASSETS_DIRECTORY,
    comparison_asset_stems,
)
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.exploration_pool import format_compact_duration

from .detail_widgets import format_overview_number
from .exploration_graph import (
    abbreviate_metric_name,
    compact_condition_label,
)
from .i18n import (
    COLOR_AMBER,
    COLOR_BLUE,
    COLOR_GREEN,
    COLOR_ROSE,
    COLOR_SKY,
    compact_metric_unit,
)

if TYPE_CHECKING:
    from .app import WorkProgressApp

__all__ = [
    "CHARTS_OVERLAY_FILENAME",
    "CLIENT_KITTY_FILENAME",
    "ProgressChartsView",
    "hide_charts_overlay",
]

CLIENT_KITTY_FILENAME = ".client-kitty"
CHARTS_OVERLAY_FILENAME = ".charts-overlay.json"
CHART_CACHE_DIRNAME = ".chart_cache"

CHART_AXIS_OPTIONS: tuple[tuple[ResolvedXAxis, str, str], ...] = (
    ("time", "Time", "时间"),
    ("step", "Step", "步次"),
    ("cost", "Cost", "费用"),
    ("calls", "Calls", "轮次"),
    ("tokens", "Tokens", "Token"),
    ("compute", "Compute", "算力"),
)
VALID_CHART_AXES: frozenset[str] = frozenset(opt[0] for opt in CHART_AXIS_OPTIONS)

BRAILLE_BASE = 0x2800
BRAILLE_DOT_BITS: tuple[tuple[int, int], ...] = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


class ProgressChartsView(Static):
    """Side-by-side `Milestones` and `Search trajectory` canvas with metric/axis switcher."""

    DEFAULT_CSS = """
    ProgressChartsView {
        height: 1fr;
        width: 1fr;
    }
    """

    def __init__(self) -> None:
        """Initialize selected metric key, X-axis preference, and async PNG render state."""
        super().__init__(id="progress-charts", markup=False)
        self.auto_links = False
        self.selected_key: ComparisonKey | None = None
        self.x_axis: ResolvedXAxis = "time"
        self.user_selected_axis: bool = False
        self.ordered_keys: list[ComparisonKey] = []
        self.rendering_keys: set[tuple[Path, ComparisonKey, ResolvedXAxis]] = set()
        self.last_overlay_payload: str = ""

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

    def sorted_numeric_keys(self) -> list[ComparisonKey]:
        """Return comparable numeric metric keys in canonical `#0` / `comparable_groups` order."""
        app = self.progress_app
        return [
            key
            for key, observations in app.comparable_groups.items()
            if app.baselines.get(key) is not None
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
        cur = keys.index(self.selected_key) if self.selected_key in keys else 0
        self.selected_key = keys[(cur + delta) % len(keys)]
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
        """Build session-wide `ChartSessionMeta` for `key` including per-node resource spend."""
        app = self.progress_app
        condition, metric, unit, _ = key
        resolved_unit = (compact_metric_unit(unit) or unit) if compact_unit else unit
        base_item = next((it for it in app.items if it.exploration_id == BASELINE_ID), None)
        return build_chart_session_meta(
            condition=condition,
            metric=metric,
            unit=resolved_unit,
            is_zh=app.language == "zh",
            is_evolving=app.show_live_progress,
            items=app.items,
            usage=app.usage_summary,
            baseline_name=base_item.name if base_item is not None else "",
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
        """Repaint charts and sync Kitty overlay coordinates when the upper pane resizes."""
        if self.display:
            self.refresh()

    def on_hide(self) -> None:
        """Clear any active Kitty PNG overlay as soon as the charts tab is hidden."""
        self.hide_overlay()

    def hide_overlay(self) -> None:
        """Mark `.charts-overlay.json` hidden so `forersi-terminal` removes Kitty placements."""
        root_dir = getattr(self.app, "root_session_directory", None)
        if isinstance(root_dir, Path):
            payload = hide_charts_overlay(root_dir, previous=self.last_overlay_payload)
            self.last_overlay_payload = payload

    async def open_chart_png(self, kind: str) -> None:
        """Ensure the selected `milestones` or `search` PNG exists on disk and open it externally."""
        app = self.progress_app
        key = self.sync_selection()
        if key is None:
            return
        observations = list(app.comparable_groups.get(key, ()))
        baseline = app.baselines.get(key)
        meta = self.build_meta(key, compact_unit=False)
        has_time = has_meaningful_time_axis(observations, baseline, meta)
        axis = self.effective_axis(observations, baseline, meta)
        milestones_png, search_png = self.find_existing_png_pair(key, axis, has_time=has_time)
        target = milestones_png if kind == "milestones" else search_png
        if target is None or not target.is_file():
            app.notify(app.tr("Rendering chart PNG…"))
            milestones_png, search_png = await asyncio.to_thread(
                self.render_cached_png_pair,
                key,
                axis,
            )
            target = milestones_png if kind == "milestones" else search_png
        if target is None or not target.is_file():
            return
        try:
            open_file_in_system_viewer(target)
            app.notify(app.tr("Opened {name}").format(name=target.name))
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

    def find_existing_png_pair(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
        *,
        has_time: bool,
    ) -> tuple[Path | None, Path | None]:
        """Locate up-to-date `(milestones_png, search_png)` in `report_assets/` or `.chart_cache/`."""
        app = self.progress_app
        stems = comparison_asset_stems(list(app.comparable_groups))
        stem = stems.get(key)
        if not stem:
            return (None, None)
        assets_dir = app.session_directory / REPORT_ASSETS_DIRECTORY
        cache_dir = (
            app.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / CHART_CACHE_DIRNAME
        )
        db_mtime = 0
        try:
            db_mtime = (app.session_directory / "explorations" / "lineage.sqlite3").stat().st_mtime_ns
        except OSError:
            pass
        usage_mtime = 0
        if axis in ("cost", "calls", "tokens", "compute"):
            try:
                usage_mtime = (
                    app.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / "usage.json"
                ).stat().st_mtime_ns
            except OSError:
                pass
        min_mtime = max(db_mtime, usage_mtime)

        def pick_fresh(candidates: Sequence[Path], *, allow_older_report: bool) -> Path | None:
            for candidate in candidates:
                try:
                    st = candidate.stat()
                except OSError:
                    continue
                if st.st_size <= 0:
                    continue
                if (allow_older_report and candidate.parent == assets_dir) or st.st_mtime_ns >= min_mtime:
                    return candidate
            return None

        allow_report = app.has_task_report and not app.show_live_progress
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
        app = self.progress_app
        observations = app.comparable_groups.get(key)
        if not observations:
            return (None, None)
        stems = comparison_asset_stems(list(app.comparable_groups))
        stem = stems.get(key, "metric")
        cache_dir = (
            app.session_directory / WorkflowConfig.RUNTIME_DIR_NAME / CHART_CACHE_DIRNAME
        )
        cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        condition, metric, unit, direction = key
        objective = "Higher is better" if direction == "higher" else "Lower is better"
        title = f"{condition} · {metric} ({unit}) · {objective}"
        baseline = app.baselines.get(key)
        base_item = next((it for it in app.items if it.exploration_id == BASELINE_ID), None)
        baseline_idx = 0 if base_item is not None else None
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
        )
        return (cache_dir / m_name, cache_dir / s_name)

    def schedule_background_png_render(self, key: ComparisonKey, axis: ResolvedXAxis) -> None:
        """Trigger non-blocking PNG generation when Kitty graphics needs an uncached chart pair."""
        app = self.progress_app
        job_key = (app.session_directory, key, axis)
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

    def publish_overlay(
        self,
        placements: list[tuple[Path, int, int, int, int]],
    ) -> None:
        """Write pane-relative PNG placement coordinates to `<root_session>/runtime/.charts-overlay.json`."""
        root_dir = self.progress_app.root_session_directory
        overlay_path = root_dir / WorkflowConfig.RUNTIME_DIR_NAME / CHARTS_OVERLAY_FILENAME
        origin_x = self.region.x
        origin_y = self.region.y
        data = {
            "visible": bool(placements and self.display),
            "charts": [
                {
                    "path": str(png_path.resolve()),
                    "x": max(0, origin_x + rx),
                    "y": max(0, origin_y + ry),
                    "width": max(1, rw),
                    "height": max(1, rh),
                }
                for png_path, rx, ry, rw, rh in placements
            ],
        }
        serialized = json.dumps(data, ensure_ascii=False)
        if serialized == self.last_overlay_payload:
            return
        try:
            write_private_text(overlay_path, serialized + "\n")
            self.last_overlay_payload = serialized
        except OSError:
            pass

    def render(self) -> Text:
        """Render the 1-row metric/axis selector bar above side-by-side or stacked dual charts."""
        app = self.progress_app
        width = max(40, self.content_size.width or (app.size.width - 4))
        height = max(6, self.content_size.height or 14)
        key = self.sync_selection()
        if key is None:
            self.hide_overlay()
            return Text(app.tr("No measured metrics to plot yet"), style="dim")

        observations = list(app.comparable_groups.get(key, ()))
        baseline = app.baselines.get(key)
        meta = self.build_meta(key, compact_unit=True)
        has_time = has_meaningful_time_axis(observations, baseline, meta)
        active_axis = self.effective_axis(observations, baseline, meta)
        toolbar = self.build_toolbar_line(width, active_axis)
        avail_h = max(5, height - 1)

        kitty_want = self.client_kitty_active() and self.display and self.region.width > 0
        milestones_png: Path | None = None
        search_png: Path | None = None
        if kitty_want:
            milestones_png, search_png = self.find_existing_png_pair(
                key,
                active_axis,
                has_time=has_time,
            )
            if milestones_png is None or search_png is None:
                self.schedule_background_png_render(key, active_axis)
        kitty_ready = (
            kitty_want
            and milestones_png is not None
            and search_png is not None
            and avail_h >= 6
        )

        overlays: list[tuple[Path, int, int, int, int]] = []
        rows: list[Text] = [toolbar]

        if width >= 96:
            gap = 2
            left_w = (width - gap) // 2
            right_w = width - gap - left_w
            left_lines = self.build_milestones_card(
                key,
                observations,
                baseline,
                meta=meta,
                axis=active_axis,
                width=left_w,
                height=avail_h,
                blank_interior=kitty_ready,
            )
            right_lines = self.build_search_card(
                key,
                observations,
                baseline,
                meta=meta,
                axis=active_axis,
                width=right_w,
                height=avail_h,
                blank_interior=kitty_ready,
            )
            for r_idx in range(avail_h):
                combined = Text(no_wrap=True)
                combined.append_text(left_lines[r_idx])
                combined.append(" " * gap)
                combined.append_text(right_lines[r_idx])
                rows.append(combined)
            if kitty_ready and milestones_png is not None and search_png is not None:
                overlays.append((milestones_png, 1, 2, max(1, left_w - 2), max(1, avail_h - 2)))
                overlays.append(
                    (search_png, left_w + gap + 1, 2, max(1, right_w - 2), max(1, avail_h - 2))
                )
        elif avail_h >= 12:
            top_h = avail_h // 2
            bot_h = avail_h - top_h
            top_lines = self.build_milestones_card(
                key,
                observations,
                baseline,
                meta=meta,
                axis=active_axis,
                width=width,
                height=top_h,
                blank_interior=kitty_ready,
            )
            bot_lines = self.build_search_card(
                key,
                observations,
                baseline,
                meta=meta,
                axis=active_axis,
                width=width,
                height=bot_h,
                blank_interior=kitty_ready,
            )
            rows.extend(top_lines)
            rows.extend(bot_lines)
            if kitty_ready and milestones_png is not None and search_png is not None:
                overlays.append((milestones_png, 1, 2, max(1, width - 2), max(1, top_h - 2)))
                overlays.append(
                    (search_png, 1, 1 + top_h + 1, max(1, width - 2), max(1, bot_h - 2))
                )
        else:
            only_lines = self.build_milestones_card(
                key,
                observations,
                baseline,
                meta=meta,
                axis=active_axis,
                width=width,
                height=avail_h,
                blank_interior=kitty_ready,
            )
            rows.extend(only_lines)
            if kitty_ready and milestones_png is not None:
                overlays.append((milestones_png, 1, 2, max(1, width - 2), max(1, avail_h - 2)))

        if overlays:
            self.publish_overlay(overlays)
        else:
            self.hide_overlay()

        return Text("\n", no_wrap=True).join(rows)

    def build_toolbar_line(self, width: int, active_axis: ResolvedXAxis) -> Text:
        """Build row 0 pairing clickable metric selector pills on the left with 6 X-axis pills on the right."""
        app = self.progress_app
        lang = app.language
        is_zh = lang == "zh"
        multi_cond = len({k[0] for k in self.ordered_keys}) > 1

        right = Text(no_wrap=True)
        right.append(f"{app.tr('X-axis')} ", style="dim")
        for idx, (axis_val, en_lbl, zh_lbl) in enumerate(CHART_AXIS_OPTIONS):
            if idx > 0:
                right.append(" · ", style="dim")
            active = active_axis == axis_val
            right.append(
                zh_lbl if is_zh else en_lbl,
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
        for k in self.ordered_keys:
            cond_short = compact_condition_label(k[0]) if multi_cond else ""
            metric_short = abbreviate_metric_name(k[1], lang)
            arrow = "↑" if k[3] == "higher" else "↓"
            lbl = f"{cond_short} {metric_short} {arrow}".strip()
            pill_labels.append(lbl)

        # Slide window centered around `selected_idx` when many metric series exist.
        start = selected_idx
        end = selected_idx + 1
        used = cell_len(pill_labels[selected_idx]) + 2
        while True:
            grew = False
            if end < len(pill_labels):
                need = cell_len(pill_labels[end]) + 4
                if used + need <= left_budget - 6:
                    used += need
                    end += 1
                    grew = True
            if start > 0:
                need = cell_len(pill_labels[start - 1]) + 4
                if used + need <= left_budget - 6:
                    used += need
                    start -= 1
                    grew = True
            if not grew:
                break

        left = Text(no_wrap=True)
        if start > 0:
            left.append(
                "‹ ",
                style=Style(color=COLOR_BLUE, bold=True, meta={"@click": "app.cycle_chart_metric(-1)"}),
            )
        for idx in range(start, end):
            if idx > start:
                left.append("  ")
            is_sel = idx == selected_idx
            dot = "● " if is_sel else "○ "
            left.append(
                f"{dot}{pill_labels[idx]}",
                style=Style(
                    color=COLOR_BLUE if is_sel else None,
                    bold=is_sel,
                    dim=not is_sel,
                    meta={"@click": f"app.select_chart_metric({idx})"},
                ),
            )
        if end < len(pill_labels):
            left.append(
                " ›",
                style=Style(color=COLOR_BLUE, bold=True, meta={"@click": "app.cycle_chart_metric(1)"}),
            )

        if left.cell_len > left_budget:
            left.truncate(left_budget, overflow="ellipsis")
        gap = max(1, width - left.cell_len - right.cell_len)
        return Text.assemble(left, " " * gap, right, no_wrap=True)

    def build_milestones_card(
        self,
        key: ComparisonKey,
        observations: list[Observation],
        baseline: MeasuredBaseline | None,
        *,
        meta: ChartSessionMeta,
        axis: ResolvedXAxis,
        width: int,
        height: int,
        blank_interior: bool,
    ) -> list[Text]:
        """Render the left `Milestones` rounded card (blank interior for Kitty PNG, Braille otherwise)."""
        app = self.progress_app
        _, _, unit, direction = key
        short_unit = compact_metric_unit(unit)
        base_item = next((it for it in app.items if it.exploration_id == BASELINE_ID), None)
        scale = build_chart_scale(direction, observations, baseline, meta)
        stops = select_milestone_chain(
            observations,
            baseline,
            0 if base_item is not None else None,
            scale,
            meta,
        )

        # Build hero gain badge for the top-right rail alongside clickable `PNG ↗`.
        right_rail = Text(no_wrap=True)
        if stops:
            lead_stop = stops[-1]
            val_txt = format_overview_number(lead_stop.raw_value)
            unit_txt = f" {short_unit}" if short_unit else ""
            if not lead_stop.is_baseline and baseline is not None and baseline.value != 0:
                raw_delta = (
                    ((lead_stop.raw_value - baseline.value) / abs(baseline.value)) * 100.0
                    if direction == "higher"
                    else ((baseline.value - lead_stop.raw_value) / abs(baseline.value)) * 100.0
                )
                if raw_delta > 0.05:
                    right_rail.append(
                        f"{val_txt}{unit_txt} ({format_improvement_percent(raw_delta)})",
                        style=f"bold {COLOR_GREEN}",
                    )
                else:
                    right_rail.append(f"{val_txt}{unit_txt}", style="dim")
            else:
                right_rail.append(f"{val_txt}{unit_txt}", style="dim")
            right_rail.append(" · ", style="dim")
        right_rail.append(
            app.tr("PNG ↗"),
            style=Style(color=COLOR_BLUE, meta={"@click": "app.open_chart_png('milestones')"}),
        )

        if blank_interior:
            inner_rows = [Text(" " * max(1, width - 2), no_wrap=True) for _ in range(height - 2)]
            return wrap_chart_card(
                title=app.tr("Milestones"),
                right_rail=right_rail,
                interior=inner_rows,
                width=width,
            )

        is_continuous = axis in CONTINUOUS_X_AXES
        if not stops:
            x_by_row, base_x, end_x, _, unit_suffix = resolve_search_coordinates(
                observations,
                baseline,
                meta,
                x_axis=axis,
            )
            valid_obs = [
                obs
                for obs in sorted(observations, key=observation_completion_key)
                if obs.measurement.value is not None and obs.measurement.status != "failed"
            ]
            points = [
                PlotPoint(
                    x=x_by_row.get(id(obs), base_x) if is_continuous else float(idx),
                    raw_y=float(obs.measurement.value),
                    node_id=obs.exploration_id,
                    kind="baseline" if obs.exploration_id == BASELINE_ID else "valid",
                )
                for idx, obs in enumerate(valid_obs)
                if obs.measurement.value is not None
            ]
            curve_pts = [(pt.x, pt.raw_y) for pt in points]
            if is_continuous:
                x_left_lbl, x_right_lbl = format_continuous_axis_endpoints(
                    axis,
                    end_x,
                    unit_suffix,
                    is_zh=meta.is_zh,
                )
            else:
                x_left_lbl = f"#{points[0].node_id}" if points else "0"
                x_right_lbl = f"#{points[-1].node_id}" if len(points) > 1 else ""
        else:
            xs, end_x, _, unit_suffix = resolve_milestone_coordinates(
                stops,
                observations,
                baseline,
                meta,
                x_axis=axis,
            )
            points = [
                PlotPoint(
                    x=x_val,
                    raw_y=stop.raw_value,
                    node_id=stop.exploration_id,
                    kind="baseline" if stop.is_baseline else "frontier",
                    gain_pct=compute_raw_gain_pct(stop.raw_value, baseline, direction)
                    if not stop.is_baseline
                    else None,
                )
                for x_val, stop in zip(xs, stops)
            ]
            curve_pts = []
            for idx, pt in enumerate(points):
                if idx > 0 and is_continuous and pt.x > points[idx - 1].x:
                    curve_pts.append((pt.x, points[idx - 1].raw_y))
                curve_pts.append((pt.x, pt.raw_y))
            if is_continuous and end_x > points[-1].x:
                curve_pts.append((end_x, points[-1].raw_y))
            elif len(points) == 1:
                curve_pts.append((points[0].x + 1.0, points[0].raw_y))

            if is_continuous:
                x_left_lbl, x_right_lbl = format_continuous_axis_endpoints(
                    axis,
                    max(end_x, points[-1].x),
                    unit_suffix,
                    is_zh=meta.is_zh,
                )
            else:
                x_left_lbl = f"#{stops[0].exploration_id}"
                x_right_lbl = (
                    f"#{stops[-1].exploration_id}"
                    + (
                        f" ({format_compact_duration(round(stops[-1].measured_at_seconds))})"
                        if stops[-1].measured_at_seconds
                        else ""
                    )
                    if len(stops) > 1
                    else (app.tr("Baseline") if stops[0].is_baseline else "")
                )

        has_advance = any(pt.kind == "frontier" for pt in points)
        inner_rows = rasterize_vector_plot(
            inner_width=max(12, width - 2),
            inner_height=max(3, height - 2),
            curve=curve_pts,
            points=points,
            baseline_raw=baseline.value if baseline is not None else None,
            direction=direction,
            curve_color=COLOR_GREEN if has_advance else COLOR_BLUE,
            x_left_label=x_left_lbl,
            x_right_label=x_right_lbl,
        )
        return wrap_chart_card(
            title=app.tr("Milestones"),
            right_rail=right_rail,
            interior=inner_rows,
            width=width,
        )

    def build_search_card(
        self,
        key: ComparisonKey,
        observations: list[Observation],
        baseline: MeasuredBaseline | None,
        *,
        meta: ChartSessionMeta,
        axis: ResolvedXAxis,
        width: int,
        height: int,
        blank_interior: bool,
    ) -> list[Text]:
        """Render the right `Search trajectory` rounded card (Kitty PNG or Braille scatter + frontier)."""
        app = self.progress_app
        _, _, _, direction = key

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

        right_rail = Text(no_wrap=True)
        stat_bits = [app.tr("{valid} valid").format(valid=len(valid_rows))]
        if ref_rows:
            stat_bits.append(app.tr("{screen} screen").format(screen=len(ref_rows)))
        if failed_rows:
            stat_bits.append(app.tr("{failed} failed").format(failed=len(failed_rows)))
        right_rail.append(" · ".join(stat_bits), style="dim")
        right_rail.append(" · ", style="dim")
        right_rail.append(
            app.tr("PNG ↗"),
            style=Style(color=COLOR_BLUE, meta={"@click": "app.open_chart_png('search')"}),
        )

        if blank_interior:
            inner_rows = [Text(" " * max(1, width - 2), no_wrap=True) for _ in range(height - 2)]
            return wrap_chart_card(
                title=app.tr("Search trajectory"),
                right_rail=right_rail,
                interior=inner_rows,
                width=width,
            )

        scale = build_chart_scale(direction, observations, baseline, meta)
        x_by_row, base_x, end_x, _, unit_suffix = resolve_search_coordinates(
            observations,
            baseline,
            meta,
            x_axis=axis,
        )
        jumps, step_xs, step_ys = compute_search_frontier(
            valid_rows,
            baseline,
            scale,
            direction,
            x_by_row=x_by_row,
            baseline_x=base_x,
            end_x=max(end_x, base_x + 1e-6),
        )

        # Convert `(step_xs, step_ys)` post-step vertices into explicit orthogonal `(x_{i+1}, y_i)` steps.
        raw_vertices: list[tuple[float, float]] = []
        for sx, sy in zip(step_xs, step_ys):
            if scale.use_multiplier and scale.baseline_raw and scale.baseline_raw > 0:
                ry = (
                    sy * scale.baseline_raw
                    if direction == "higher"
                    else (scale.baseline_raw / max(sy, 1e-9))
                )
            else:
                ry = sy
            raw_vertices.append((sx, ry))
        raw_curve: list[tuple[float, float]] = []
        for idx, (sx, ry) in enumerate(raw_vertices):
            if idx > 0 and sx > raw_vertices[idx - 1][0]:
                raw_curve.append((sx, raw_vertices[idx - 1][1]))
            raw_curve.append((sx, ry))

        jump_ids = {j.exploration_id for j in jumps if not j.is_baseline}
        points: list[PlotPoint] = []
        if baseline is not None:
            points.append(
                PlotPoint(
                    x=base_x,
                    raw_y=baseline.value,
                    node_id=baseline.source.exploration_id,
                    kind="baseline",
                )
            )
        for obs in sorted(ref_rows, key=observation_completion_key):
            assert obs.measurement.value is not None
            points.append(
                PlotPoint(
                    x=x_by_row.get(id(obs), base_x),
                    raw_y=obs.measurement.value,
                    node_id=obs.exploration_id,
                    kind="screen",
                )
            )
        for obs in sorted(valid_rows, key=observation_completion_key):
            if obs.exploration_id == BASELINE_ID or obs.measurement.value is None:
                continue
            is_jump = obs.exploration_id in jump_ids and obs.stage is None
            points.append(
                PlotPoint(
                    x=x_by_row.get(id(obs), base_x),
                    raw_y=obs.measurement.value,
                    node_id=obs.exploration_id,
                    kind="frontier" if is_jump else "valid",
                    gain_pct=compute_raw_gain_pct(obs.measurement.value, baseline, direction)
                    if is_jump
                    else None,
                )
            )
        failed_xs = [x_by_row.get(id(obs), base_x) for obs in failed_rows]

        if axis in CONTINUOUS_X_AXES:
            x_left_lbl, x_right_lbl = format_continuous_axis_endpoints(
                axis,
                end_x,
                unit_suffix,
                is_zh=meta.is_zh,
            )
        else:
            x_left_lbl = f"#{BASELINE_ID}" if baseline is not None else "1"
            x_right_lbl = f"{max(1, round(end_x))} " + ("步" if app.language == "zh" else "steps")

        inner_rows = rasterize_vector_plot(
            inner_width=max(12, width - 2),
            inner_height=max(3, height - 2),
            curve=raw_curve,
            points=points,
            failed_xs=failed_xs,
            baseline_raw=baseline.value if baseline is not None else None,
            direction=direction,
            curve_color=COLOR_GREEN if jump_ids else COLOR_BLUE,
            x_left_label=x_left_lbl,
            x_right_label=x_right_lbl,
        )
        return wrap_chart_card(
            title=app.tr("Search trajectory"),
            right_rail=right_rail,
            interior=inner_rows,
            width=width,
        )


class PlotPoint:
    """Single observation marker on a vector terminal chart."""

    __slots__ = ("gain_pct", "kind", "node_id", "raw_y", "x")

    def __init__(
        self,
        *,
        x: float,
        raw_y: float,
        node_id: str,
        kind: str,
        gain_pct: float | None = None,
    ) -> None:
        self.x = x
        self.raw_y = raw_y
        self.node_id = node_id
        self.kind = kind
        self.gain_pct = gain_pct


def compute_raw_gain_pct(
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
    title: str,
    right_rail: Text,
    interior: Sequence[Text],
    width: int,
) -> list[Text]:
    """Wrap `interior` rows inside a rounded `╭─ title ─── right_rail ─╮` card of `width` cells."""
    inner_w = max(2, width - 2)
    left_lbl = f"─ {title} "
    left_w = cell_len(left_lbl)

    right_copy = right_rail.copy()
    max_right = max(0, inner_w - left_w - 3)
    if right_copy.cell_len > max_right:
        right_copy.truncate(max_right, overflow="ellipsis")
    right_total = (right_copy.cell_len + 3) if right_copy.cell_len > 0 else 0
    fill = max(0, inner_w - left_w - right_total)

    top = Text(no_wrap=True)
    top.append("╭─ ", style="dim")
    top.append(title, style="bold")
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
        if fitted.cell_len != inner_w:
            fitted.truncate(inner_w, overflow="ellipsis", pad=True)
        lines.append(Text.assemble(("│", "dim"), fitted, ("│", "dim"), no_wrap=True))
    lines.append(Text("╰" + ("─" * inner_w) + "╯", style="dim", no_wrap=True))
    return lines


def rasterize_vector_plot(
    *,
    inner_width: int,
    inner_height: int,
    curve: Sequence[tuple[float, float]],
    points: Sequence[PlotPoint],
    baseline_raw: float | None,
    direction: str,
    curve_color: str,
    x_left_label: str,
    x_right_label: str,
    failed_xs: Sequence[float] = (),
) -> list[Text]:
    """Rasterize a 2x4 Braille curve, baseline `#0` rail, clickable markers, and axes."""
    if inner_height <= 3:
        msg = Text(" " * inner_width, no_wrap=True)
        return [msg for _ in range(max(1, inner_height))]

    all_ys = [pt.raw_y for pt in points] + [cy for _, cy in curve]
    if baseline_raw is not None:
        all_ys.append(baseline_raw)
    if not all_ys:
        blank = Text(" " * inner_width, no_wrap=True)
        return [blank.copy() for _ in range(inner_height)]

    raw_min = min(all_ys)
    raw_max = max(all_ys)
    span_y = raw_max - raw_min
    if span_y <= 1e-9:
        pad_y = max(abs(raw_max) * 0.06, 1.0)
        y_low, y_high = raw_min - pad_y, raw_max + pad_y
    else:
        y_low = raw_min - span_y * 0.12
        y_high = raw_max + span_y * 0.18
    if raw_min >= 0.0 and y_low < 0.0:
        y_low = 0.0

    # Orient Y so "better" always climbs upward visually (matching `*-milestones.png` & `*-search.png`).
    invert_y = direction == "lower"

    def norm_y(val: float) -> float:
        t = (val - y_low) / max(y_high - y_low, 1e-9)
        t_clamped = max(0.0, min(1.0, t))
        return 1.0 - t_clamped if invert_y else t_clamped

    top_tick_val = y_low if invert_y else y_high
    bot_tick_val = y_high if invert_y else y_low
    mid_tick_val = 0.5 * (top_tick_val + bot_tick_val)
    tick_strings = [
        format_overview_number(v)
        for v in (
            top_tick_val,
            mid_tick_val,
            bot_tick_val,
            *( [baseline_raw] if baseline_raw is not None else [] ),
        )
    ]
    label_w = min(9, max((len(s) for s in tick_strings), default=4) + 1)
    y_gutter = label_w + 1  # `<label>│`
    plot_w = max(8, inner_width - y_gutter - 1)
    plot_h = max(2, inner_height - 1)  # reserve bottom row for X-axis

    all_xs = [pt.x for pt in points] + [cx for cx, _ in curve] + list(failed_xs)
    x_min = min(all_xs, default=0.0)
    x_max = max(all_xs, default=1.0)
    if x_max - x_min <= 1e-9:
        x_max = x_min + 1.0

    def to_subpixel(x_val: float, y_val: float) -> tuple[int, int]:
        nx = max(0.0, min(1.0, (x_val - x_min) / max(x_max - x_min, 1e-9)))
        ny = norm_y(y_val)
        sx = round(nx * max(1, plot_w * 2 - 3)) + 1
        sy = round((1.0 - ny) * max(1, plot_h * 4 - 3)) + 1
        return (
            max(0, min(plot_w * 2 - 1, sx)),
            max(0, min(plot_h * 4 - 1, sy)),
        )

    def to_cell(x_val: float, y_val: float) -> tuple[int, int]:
        sx, sy = to_subpixel(x_val, y_val)
        return (min(plot_w - 1, sx // 2), min(plot_h - 1, sy // 4))

    # Subpixel Braille accumulator across `plot_h x plot_w` cells.
    braille_masks = [[0] * plot_w for _ in range(plot_h)]
    for idx in range(len(curve) - 1):
        x0, y0 = to_subpixel(*curve[idx])
        x1, y1 = to_subpixel(*curve[idx + 1])
        draw_subpixel_line(braille_masks, x0, y0, x1, y1)

    grid_chars: list[list[str]] = [[" "] * plot_w for _ in range(plot_h)]
    grid_styles: list[list[str | Style | None]] = [[None] * plot_w for _ in range(plot_h)]

    # Layer 1: Baseline `#0` horizontal dashed reference line.
    base_row: int | None = None
    if baseline_raw is not None:
        _, base_row = to_cell(x_min, baseline_raw)
        for cx in range(plot_w):
            grid_chars[base_row][cx] = "┄"
            grid_styles[base_row][cx] = "dim"

    # Layer 2: Braille curve glyphs.
    for ry in range(plot_h):
        for cx in range(plot_w):
            mask = braille_masks[ry][cx]
            if mask:
                grid_chars[ry][cx] = chr(BRAILLE_BASE | mask)
                grid_styles[ry][cx] = curve_color

    # Layer 3: Bottom failure rail `×` markers (kept off main Y-scale so outliers don't crush curves).
    if failed_xs:
        fail_ry = plot_h - 1
        for fx in failed_xs:
            fcx, _ = to_cell(fx, y_low)
            grid_chars[fail_ry][fcx] = "×"
            grid_styles[fail_ry][fcx] = COLOR_ROSE

    # Layer 4: Foreground node markers (`•` valid, `◦` screen, `◆` #0, `●` frontier) + `#ID` labels.
    priority = {"screen": 0, "valid": 1, "baseline": 2, "frontier": 3}
    ordered_pts = sorted(points, key=lambda p: priority.get(p.kind, 0))
    occupied_labels: list[tuple[int, int, int]] = []  # `(row, x0, x1)`

    for pt in ordered_pts:
        cx, ry = to_cell(pt.x, pt.raw_y)
        click_meta = {"@click": f"app.jump_to_node({pt.node_id!r}, 'experiment')"}
        if pt.kind == "baseline":
            glyph, st = "◆", Style(color=COLOR_BLUE, bold=True, meta=click_meta)
        elif pt.kind == "frontier":
            glyph, st = "●", Style(color=COLOR_GREEN, bold=True, meta=click_meta)
        elif pt.kind == "screen":
            glyph, st = "◦", Style(color=COLOR_AMBER, meta=click_meta)
        else:
            glyph, st = "•", Style(color=COLOR_SKY, meta=click_meta)
        grid_chars[ry][cx] = glyph
        grid_styles[ry][cx] = st
        occupied_labels.append((ry, cx, cx + 1))

    # Place non-overlapping `#ID` (+gain%) callouts on `#0` and frontier breakthroughs (latest first).
    callout_pts = [pt for pt in reversed(ordered_pts) if pt.kind in ("frontier", "baseline")]
    for idx, pt in enumerate(callout_pts):
        cx, ry = to_cell(pt.x, pt.raw_y)
        show_gain = (
            pt.kind == "frontier"
            and pt.gain_pct is not None
            and pt.gain_pct > 0.05
            and (idx == 0 or plot_w >= 46)
        )
        tag = (
            f"#{pt.node_id} {format_improvement_percent(pt.gain_pct)}"
            if (show_gain and pt.gain_pct is not None)
            else f"#{pt.node_id}"
        )
        tag_len = len(tag)
        above_x = max(0, min(plot_w - tag_len, cx - tag_len // 2))
        candidates = (
            (ry - 1, above_x),
            (ry, cx + 2),
            (ry, cx - tag_len - 1),
            (ry + 1, above_x),
        )
        click_meta = {"@click": f"app.jump_to_node({pt.node_id!r}, 'experiment')"}
        lbl_style = Style(
            color=COLOR_GREEN if pt.kind == "frontier" else COLOR_BLUE,
            bold=pt.kind == "frontier" and idx == 0,
            dim=pt.kind == "baseline",
            meta=click_meta,
        )
        for cand_ry, cand_x0 in candidates:
            cand_x1 = cand_x0 + tag_len
            if cand_ry < 0 or cand_ry >= plot_h or cand_x0 < 0 or cand_x1 > plot_w:
                continue
            if any(
                occ_r == cand_ry and not (cand_x1 + 1 <= occ_x0 or cand_x0 >= occ_x1 + 1)
                for occ_r, occ_x0, occ_x1 in occupied_labels
            ):
                continue
            for offset, ch in enumerate(tag):
                grid_chars[cand_ry][cand_x0 + offset] = ch
                grid_styles[cand_ry][cand_x0 + offset] = lbl_style
            occupied_labels.append((cand_ry, cand_x0, cand_x1))
            break

    # Resolve Y-axis tick rows (`0`, `base_row` or `plot_h // 2`, `plot_h - 1`).
    y_labels_by_row: dict[int, str] = {
        0: format_overview_number(top_tick_val),
        plot_h - 1: format_overview_number(bot_tick_val),
    }
    if base_row is not None and 1 < base_row < plot_h - 2 and baseline_raw is not None:
        y_labels_by_row[base_row] = format_overview_number(baseline_raw)
    elif plot_h >= 5:
        y_labels_by_row[plot_h // 2] = format_overview_number(mid_tick_val)

    out_rows: list[Text] = []
    for ry in range(plot_h):
        row = Text(no_wrap=True)
        lbl = y_labels_by_row.get(ry, "")
        axis_joint = "┤" if lbl else "│"
        row.append(lbl.rjust(label_w), style="dim")
        row.append(axis_joint, style="dim")
        for cx in range(plot_w):
            row.append(grid_chars[ry][cx], style=grid_styles[ry][cx])
        row.append(" ")
        out_rows.append(row)

    # Bottom X-axis line combining `└─...─┘` with left and right endpoints.
    x_row = Text(" " * label_w + "└", style="dim", no_wrap=True)
    l_tag = f" {x_left_label} " if x_left_label else ""
    r_tag = f" {x_right_label} " if x_right_label else ""
    l_cells = cell_len(l_tag)
    r_cells = cell_len(r_tag)
    if l_cells + r_cells + 2 <= plot_w:
        mid_bars = plot_w - l_cells - r_cells
        x_row.append(l_tag, style="dim")
        x_row.append("─" * mid_bars, style="dim")
        x_row.append(r_tag, style="dim")
    else:
        x_row.append("─" * plot_w, style="dim")
    x_row.append(" ")
    out_rows.append(x_row)
    return out_rows


def draw_subpixel_line(
    masks: list[list[int]],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> None:
    """Rasterize a Bresenham subpixel segment onto `masks` (`2x4` Braille dots per cell)."""
    max_y = len(masks) * 4
    max_x = (len(masks[0]) * 2) if masks else 0
    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    cx, cy = x0, y0
    while True:
        if 0 <= cx < max_x and 0 <= cy < max_y:
            masks[cy // 4][cx // 2] |= BRAILLE_DOT_BITS[cy % 4][cx % 2]
        if cx == x1 and cy == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            cx += sx
        if e2 <= dx:
            err += dx
            cy += sy


def hide_charts_overlay(root_session_directory: Path, *, previous: str = "") -> str:
    """Write `{"visible": false}` to `.charts-overlay.json` if an active overlay exists."""
    overlay_path = (
        root_session_directory / WorkflowConfig.RUNTIME_DIR_NAME / CHARTS_OVERLAY_FILENAME
    )
    payload = '{"visible": false, "charts": []}'
    if previous == payload:
        return payload
    if previous or overlay_path.is_file():
        try:
            write_private_text(overlay_path, payload + "\n")
        except OSError:
            pass
    return payload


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
