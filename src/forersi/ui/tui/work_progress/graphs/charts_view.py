# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Upper `Progress charts` view for Kitty PNG terminals with zero UI-thread disk I/O."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from collections import OrderedDict
from collections.abc import Coroutine, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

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
from forersi.reporting.task_report import REPORT_ASSETS_DIRECTORY, comparison_asset_stems
from forersi.ui.tui.work_progress.graphs.canvas_view import wrap_framed_box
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
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.exploration_pool.task_state import (
    REFERENCE_LANDMARKS_FILENAME,
    ReferenceLandmark,
    read_reference_landmarks,
)
from forersi.workflow_runtimes.knowledge.shared_docs import resolve_session_brief_path

if TYPE_CHECKING:
    from forersi.ui.tui.work_progress.app import WorkProgressApp

__all__ = [
    "CHART_Y_MODE_OPTIONS",
    "ProgressChartsView",
    "hide_charts_overlay",
]

ChartKind = Literal["milestones", "search"]
type _RenderJob = tuple[
    Path, ComparisonKey, ResolvedXAxis, ChartYMode, ChartKind, bool, float | None
]
type _PairKey = tuple[Path, ComparisonKey, ResolvedXAxis, ChartYMode, bool, float | None]

CHARTS_OVERLAY_FILENAME = ".charts-overlay.json"
CHART_CACHE_DIRNAME = ".chart_cache"
LOCAL_INLINE_CHART_DPI, SSH_INLINE_CHART_DPI, PUBLICATION_EXPORT_DPI = 200, 144, 240
MAX_CACHED_CHART_FILES = 72
_MAX_PNG_CACHE = 64
_MAX_CTX_CACHE = 8
_DEFAULT_CELL_ASPECT = 0.48
_HIDE_JSON = '{"visible": false, "charts": []}'

CHART_KIND_OPTIONS: tuple[tuple[ChartKind, str], ...] = (
    ("milestones", "Milestones"),
    ("search", "Search trajectory"),
)
VALID_CHART_KINDS = frozenset(o[0] for o in CHART_KIND_OPTIONS)
CHART_AXIS_OPTIONS: tuple[tuple[ResolvedXAxis, str, str], ...] = (
    ("time", "Time", "时间"),
    ("step", "Step", "步次"),
    ("cost", "Cost", "费用"),
    ("calls", "Calls", "轮次"),
    ("tokens", "Tokens", "Token"),
    ("compute", "Compute", "算力"),
)
VALID_CHART_AXES = frozenset(o[0] for o in CHART_AXIS_OPTIONS)
CHART_Y_MODE_OPTIONS: tuple[tuple[ChartYMode, str, str], ...] = (
    ("raw", "Raw", "原始值"),
    ("gain_pct", "Gain %", "提升 %"),
    ("multiple", "Multiple ×", "倍数 ×"),
)
VALID_CHART_Y_MODES = frozenset(o[0] for o in CHART_Y_MODE_OPTIONS)


@dataclass(frozen=True, slots=True)
class _ChartCtx:
    total_exp: int
    turns: int
    cost: float
    tokens: int
    exp_units: int
    active_s: float | None
    base_name: str
    landmarks: tuple[ReferenceLandmark, ...]
    ledger: tuple[NodeResourceEntry, ...]
    timeline: SessionActivityTimeline | None


def _bar(
    items: Sequence[tuple[str, str, str]],
    active: str,
    *,
    pre: str = "",
    sep: str = " ",
    sup: Sequence[str] | None = None,
    dot: bool = False,
) -> Text:
    out = Text(pre, style="dim", no_wrap=True) if pre else Text(no_wrap=True)
    for i, (val, lbl, act) in enumerate(items):
        if i:
            out.append(sep)
        on, ok = val == active, (sup is None or val in sup)
        st = (
            Style(color=COLOR_BLUE, bold=True, meta={"@click": act})
            if on
            else Style(color=None if ok else "#64748b", dim=True, meta={"@click": act})
        )
        out.append(f"[{'● ' if on else '○ '}{lbl}]" if dot else f"[{lbl}]", style=st)
    return out


def _compute_chart_ctx_sync(
    src: Path,
    items: Sequence[ExplorationItem],
    zh: bool,
    usage: Any,
    outer_session_directory: Path | None,
    cached_entry: tuple[tuple[int, int] | None, _ChartCtx] | None,
) -> tuple[tuple[int, int] | None, _ChartCtx]:
    """Read reference landmarks and activity timeline off-thread without touching widget state."""
    lm_path = resolve_session_brief_path(src, REFERENCE_LANDMARKS_FILENAME)
    try:
        lm_st = lm_path.stat()
        lm_sig: tuple[int, int] | None = (lm_st.st_mtime_ns, lm_st.st_size)
    except OSError:
        lm_sig = None
    if cached_entry is not None and cached_entry[0] == lm_sig:
        return cached_entry
    base = next((i for i in items if i.exploration_id == BASELINE_ID), None)
    exp_u = (
        (usage.experiment_unit_seconds or usage.experiment_seconds)
        if usage
        else sum(
            i.total_experiment_unit_seconds()
            for i in items
            if i.total_experiment_unit_seconds() > 0
        )
    )
    act_s = usage.active_seconds if usage else None
    lm = tuple(read_reference_landmarks(src))
    tl = extract_session_activity_timeline(
        src,
        items=list(items),
        usage=usage,
        active_seconds=act_s,
        outer_session_directory=outer_session_directory,
        is_zh=zh,
    )
    res_a = max(act_s or 0.0, tl.end_seconds) if (tl and tl.end_seconds > 0.0) else act_s
    ctx = _ChartCtx(
        len(items),
        usage.total.turns if usage else 0,
        usage.total.cost_usd if usage else 0.0,
        usage.total.total_tokens if usage else 0,
        exp_u,
        res_a,
        base.name if base else "",
        lm,
        build_resource_ledger(items, usage, include_stage_history=True),
        tl if (tl and tl.has_lanes) else None,
    )
    return lm_sig, ctx


def _meta_from_ctx(key: ComparisonKey, *, zh: bool, dark: bool, ctx: _ChartCtx) -> ChartSessionMeta:
    refs = tuple((m.label, m.value) for m in match_active_landmarks_for_key(key, ctx.landmarks))
    return ChartSessionMeta(
        key[0],
        key[1],
        key[2],
        zh,
        dark,
        ctx.total_exp,
        ctx.turns,
        ctx.cost,
        ctx.tokens,
        ctx.exp_units,
        ctx.active_s,
        ctx.base_name,
        refs,
        ctx.ledger,
        ctx.timeline,
    )


class ProgressChartsView(Static):
    """Full-width native Kitty PNG chart viewer with zero UI-thread disk I/O."""

    DEFAULT_CSS = "ProgressChartsView { height: 1fr; width: 1fr; overflow: hidden; }"

    def __init__(self) -> None:
        super().__init__(id="progress-charts", markup=False)
        self.can_focus = True
        self.auto_links = self.user_selected_axis = False
        self.chart_kind: ChartKind = "milestones"
        self.selected_key: ComparisonKey | None = None
        self.x_axis: ResolvedXAxis = "time"
        self.y_mode: ChartYMode = "raw"
        self.ordered_keys: list[ComparisonKey] = []
        self.rendering_keys: set[_RenderJob] = set()
        self._tasks: set[asyncio.Task[None]] = set()
        self._ctx_cache: OrderedDict[
            tuple[object, ...], tuple[tuple[int, int] | None, _ChartCtx]
        ] = OrderedDict()
        self._png_cache: OrderedDict[_PairKey, tuple[int, Path | None, Path | None]] = OrderedDict()
        self._overlay_lock = asyncio.Lock()
        self._overlay_seq = 0
        self.last_overlay_payload = ""

    @property
    def progress_app(self) -> WorkProgressApp:
        return cast("WorkProgressApp", self.app)

    def reset_for_session(self) -> None:
        self.selected_key, self.user_selected_axis, self.ordered_keys = None, False, []
        self._ctx_cache.clear()
        self._png_cache.clear()
        self.hide_overlay()

    def _sig(self) -> object | None:
        return getattr(self.app, "client_signals", None)

    def client_kitty_active(self) -> bool:
        return bool(getattr(self._sig(), "client_kitty", False))

    def is_dark_theme(self) -> bool:
        cl = getattr(self._sig(), "client_light", None)
        return (not cl) if cl is not None else bool(self.progress_app.current_theme.dark)

    def inline_chart_dpi(self) -> int:
        return (
            SSH_INLINE_CHART_DPI
            if getattr(self._sig(), "client_ssh", False)
            else LOCAL_INLINE_CHART_DPI
        )

    def charts_tab_available(self) -> bool:
        return self.client_kitty_active() and self.progress_app.supports_progress_charts

    def inline_charts_available(self) -> bool:
        return self.client_kitty_active() and bool(self.sorted_numeric_keys())

    @staticmethod
    def _has_num(
        b: dict[ComparisonKey, MeasuredBaseline], c: dict[ComparisonKey, list[Observation]]
    ) -> bool:
        return any(
            b.get(k) is not None or any(o.measurement.value is not None for o in obs)
            for k, obs in c.items()
        )

    def chart_data_source(
        self,
    ) -> tuple[
        Path,
        Sequence[object],
        dict[ComparisonKey, MeasuredBaseline],
        dict[ComparisonKey, list[Observation]],
        str | None,
    ]:
        app = self.progress_app
        if self._has_num(app.baselines, app.comparable_groups):
            return app.session_directory, app.items, app.baselines, app.comparable_groups, None
        p = (
            getattr(app, "inner_experiment_pulse", None)
            if getattr(app, "is_root_view", True)
            else None
        )
        if p is not None and self._has_num(p.baselines, p.comparable_groups):
            return p.directory, p.items, p.baselines, p.comparable_groups, p.session_name
        return app.session_directory, app.items, app.baselines, app.comparable_groups, None

    def sorted_numeric_keys(self) -> list[ComparisonKey]:
        _, _, b, c, _ = self.chart_data_source()
        return [
            k
            for k, obs in c.items()
            if b.get(k) is not None or any(o.measurement.value is not None for o in obs)
        ]

    def sync_selection(self) -> ComparisonKey | None:
        self.ordered_keys = self.sorted_numeric_keys()
        if not self.ordered_keys:
            self.selected_key = None
        elif self.selected_key not in self.ordered_keys:
            self.selected_key = self.ordered_keys[0]
        return self.selected_key

    def select_metric_index(self, index: int) -> None:
        if 0 <= index < len(ks := self.sorted_numeric_keys()):
            self.selected_key = ks[index]
            self.refresh()

    def cycle_metric(self, delta: int) -> None:
        if ks := self.sorted_numeric_keys():
            i = ks.index(self.selected_key) if self.selected_key in ks else 0
            self.selected_key = ks[(i + delta) % len(ks)]
            self.refresh()

    def set_chart_kind(self, kind: str) -> None:
        if kind in VALID_CHART_KINDS and kind != self.chart_kind:
            self.chart_kind = kind
            self.refresh()

    def set_axis_mode(self, mode: str) -> None:
        if mode in VALID_CHART_AXES:
            changed = (not self.user_selected_axis) or mode != self.x_axis
            self.x_axis, self.user_selected_axis = mode, True
            if changed:
                self.refresh()

    def cycle_axis_mode(self, delta: int = 1) -> None:
        if (k := self.sync_selection()) is None:
            return
        _, _, b, c, _ = self.chart_data_source()
        cur = self.effective_axis(list(c.get(k, ())), b.get(k), self.build_meta_cached(k))
        axes = [o[0] for o in CHART_AXIS_OPTIONS]
        self.set_axis_mode(axes[(axes.index(cur) + delta) % len(axes)])

    def effective_y_mode(
        self, direction: str, base: MeasuredBaseline | None, obs: Sequence[Observation]
    ) -> ChartYMode:
        return resolve_effective_y_mode(self.y_mode, direction, base, obs)

    def _warn_y(
        self, direction: str, base: MeasuredBaseline | None, obs: Sequence[Observation]
    ) -> None:
        if msg := explain_unsupported_y_mode(
            direction, base, obs, is_zh=self.progress_app.language == "zh"
        ):
            self.progress_app.notify(msg, severity="warning", timeout=3.5)

    def set_y_mode(self, mode: str) -> bool:
        if mode not in VALID_CHART_Y_MODES or mode == self.y_mode:
            return False
        _, _, b, c, _ = self.chart_data_source()
        if (k := self.sync_selection()) is not None:
            if mode not in supported_chart_y_modes(k[3], b.get(k), obs := list(c.get(k, ()))):
                self._warn_y(k[3], b.get(k), obs)
                return False
        elif not any(
            mode in supported_chart_y_modes(ck[3], b.get(ck), obs) for ck, obs in c.items()
        ):
            return False
        self.y_mode = mode
        self.refresh()
        return True

    def cycle_y_mode(self, delta: int = 1) -> bool:
        _, _, b, c, _ = self.chart_data_source()
        if (k := self.sync_selection()) is not None:
            obs, base = list(c.get(k, ())), b.get(k)
            sup = supported_chart_y_modes(k[3], base, obs)
            if len(sup) <= 1:
                self._warn_y(k[3], base, obs)
                return False
            cur = resolve_effective_y_mode(self.y_mode, k[3], base, obs)
            self.y_mode = sup[(sup.index(cur) + delta) % len(sup)]
        else:
            avail = [
                m
                for m in CHART_Y_MODES
                if m == "raw"
                or any(m in supported_chart_y_modes(ck[3], b.get(ck), o) for ck, o in c.items())
            ]
            if len(avail) <= 1:
                return False
            self.y_mode = avail[
                ((avail.index(self.y_mode) if self.y_mode in avail else 0) + delta) % len(avail)
            ]
        self.refresh()
        return True

    def _snapshot_meta_inputs(
        self, *, dark_theme: bool | None = None
    ) -> tuple[
        Path,
        tuple[ExplorationItem, ...],
        bool,
        bool,
        Any,
        Path | None,
        tuple[object, ...],
    ]:
        app = self.progress_app
        src, raw_items, _, _, dlg = self.chart_data_source()
        items = tuple(it for it in raw_items if isinstance(it, ExplorationItem))
        zh = app.language == "zh"
        dark = self.is_dark_theme() if dark_theme is None else dark_theme
        u = None if dlg else app.usage_summary
        base_for_sig = next((i for i in items if i.exploration_id == BASELINE_ID), None)
        sig: tuple[object, ...] = (
            src,
            zh,
            len(items),
            base_for_sig.name if base_for_sig else "",
            tuple(
                (
                    i.exploration_id,
                    i.status,
                    i.measured_at_seconds,
                    i.completed_at_seconds,
                    len(i.prior_stage_evaluations),
                    tuple((m.condition, m.metric, m.status, m.value) for m in i.measurements),
                )
                for i in items
            ),
            int((u.active_seconds or 0.0) // 15.0) if u else -1,
            round(u.total.cost_usd, 2) if u else 0.0,
            u.total.turns if u else 0,
            u.total.total_tokens if u else 0,
            round(u.experiment_unit_seconds or u.experiment_seconds or 0.0, 1) if u else 0.0,
        )
        return src, items, zh, dark, u, (app.session_directory if dlg else None), sig

    def _resolve_cached_meta(
        self, key: ComparisonKey, *, dark_theme: bool | None = None
    ) -> tuple[int, ChartSessionMeta]:
        _, items, zh, dark, u, _, sig = self._snapshot_meta_inputs(dark_theme=dark_theme)
        if (cached := self._ctx_cache.get(sig)) is not None:
            self._ctx_cache.move_to_end(sig)
            ctx = cached[1]
            return id(ctx), _meta_from_ctx(key, zh=zh, dark=dark, ctx=ctx)
        base = next((i for i in items if i.exploration_id == BASELINE_ID), None)
        exp_u = (
            (u.experiment_unit_seconds or u.experiment_seconds)
            if u
            else sum(
                i.total_experiment_unit_seconds()
                for i in items
                if i.total_experiment_unit_seconds() > 0
            )
        )
        ctx = _ChartCtx(
            len(items),
            u.total.turns if u else 0,
            u.total.cost_usd if u else 0.0,
            u.total.total_tokens if u else 0,
            exp_u,
            u.active_seconds if u else None,
            base.name if base else "",
            (),
            build_resource_ledger(items, u, include_stage_history=True),
            None,
        )
        return 0, _meta_from_ctx(key, zh=zh, dark=dark, ctx=ctx)

    async def _load_meta_async(
        self, key: ComparisonKey, *, dark_theme: bool | None = None
    ) -> tuple[int, ChartSessionMeta]:
        src, items, zh, dark, u, outer_dir, sig = self._snapshot_meta_inputs(dark_theme=dark_theme)
        cached = self._ctx_cache.get(sig)
        lm_sig, ctx = await asyncio.to_thread(
            _compute_chart_ctx_sync, src, items, zh, u, outer_dir, cached
        )
        self._ctx_cache[sig] = (lm_sig, ctx)
        self._ctx_cache.move_to_end(sig)
        while len(self._ctx_cache) > _MAX_CTX_CACHE:
            self._ctx_cache.popitem(last=False)
        return id(ctx), _meta_from_ctx(key, zh=zh, dark=dark, ctx=ctx)

    def build_meta_cached(
        self, key: ComparisonKey, *, dark_theme: bool | None = None
    ) -> ChartSessionMeta:
        return self._resolve_cached_meta(key, dark_theme=dark_theme)[1]

    def effective_axis(
        self, obs: Sequence[Observation], base: MeasuredBaseline | None, meta: ChartSessionMeta
    ) -> ResolvedXAxis:
        return (
            self.x_axis
            if self.user_selected_axis
            else ("time" if has_meaningful_time_axis(obs, base, meta) else "step")
        )

    def on_resize(self, _e: events.Resize) -> None:
        if self.display:
            self.refresh()

    def on_hide(self) -> None:
        self.hide_overlay()

    def on_unmount(self) -> None:
        self.rendering_keys.clear()
        for task in tuple(self._tasks):
            if not task.done():
                task.cancel()
        self._tasks.clear()

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> None:
        t = asyncio.create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    def _write_overlay(self, payload: str, *, force: bool = False) -> None:
        rdir = getattr(self.app, "root_session_directory", None)
        if not isinstance(rdir, Path) or (not force and payload == self.last_overlay_payload):
            return
        self.last_overlay_payload = payload
        self._overlay_seq += 1
        seq = self._overlay_seq
        path = rdir / WorkflowConfig.RUNTIME_DIR_NAME / CHARTS_OVERLAY_FILENAME

        async def _serialized_write() -> None:
            async with self._overlay_lock:
                if seq != self._overlay_seq:
                    return
                await asyncio.to_thread(_write_overlay_sync, path, payload)

        with suppress(RuntimeError):
            self.app.call_later(lambda: self._spawn(_serialized_write()))

    def hide_overlay(self, *, force: bool = False) -> None:
        if force or (self.last_overlay_payload and self.last_overlay_payload != _HIDE_JSON):
            self._write_overlay(_HIDE_JSON, force=force)

    async def open_chart_png(self, kind: str, key: ComparisonKey | None = None) -> None:
        app = self.progress_app
        src, _, b, c, dlg = self.chart_data_source()
        if (rk := key if key in c else self.sync_selection()) is None:
            return
        rkind: ChartKind = kind if kind in VALID_CHART_KINDS else self.chart_kind
        obs, base = list(c.get(rk, ())), b.get(rk)
        ym = self.effective_y_mode(rk[3], base, obs)
        _, meta = await self._load_meta_async(rk, dark_theme=False)
        axis, has_t = (
            self.effective_axis(obs, base, meta),
            has_meaningful_time_axis(obs, base, meta),
        )

        def _resolve() -> Path | None:
            stem = comparison_asset_stems(list(c)).get(rk)
            if (
                ym == "raw"
                and stem
                and not dlg
                and app.has_task_report
                and not app.show_live_progress
            ):
                assets = src / REPORT_ASSETS_DIRECTORY
                rel = {
                    ("time", "milestones"): f"{stem}-time-milestones.png",
                    ("time", "search"): f"{stem}-search.png" if has_t else None,
                    ("step", "milestones"): f"{stem}-milestones.png",
                    ("step", "search"): f"{stem}-step-search.png"
                    if has_t
                    else f"{stem}-search.png",
                }.get((axis, rkind))
                if rel and (cand := assets / rel).is_file() and cand.stat().st_size > 0:
                    return cand
            mp, sp = self._ensure_png_sync(
                rk, axis, obs, base, meta, y_mode=ym, only_kind=rkind, dpi=PUBLICATION_EXPORT_DPI
            )
            tgt = mp if rkind == "milestones" else sp
            return tgt if (tgt and tgt.is_file()) else None

        if (tgt := await asyncio.to_thread(_resolve)) is None:
            return
        try:
            await asyncio.to_thread(open_file_in_system_viewer, tgt)
        except OSError as exc:
            app.notify(str(exc), severity="error")

    def _tab_active(self) -> bool:
        if (
            not self.display
            or getattr(self.progress_app, "active_graph_mode", "charts") != "charts"
        ):
            return False
        with suppress(NoMatches, WrongType):
            if (
                tabs := self.progress_app.query_one("#graph-tabs", Tabs)
            ).active and tabs.active != "charts-graph-tab":
                return False
        return True

    def _viewport_aspect(self) -> float | None:
        reg = self.effective_viewport_region()
        ah = max(0, (self.content_size.height or reg.height) - 1)
        ic, ir = max(0, (self.content_size.width or reg.width) - 2), max(0, ah - 2 - int(ah >= 7))
        if ic < 20 or ir < 4:
            return None
        ca = float(
            getattr(self._sig(), "cell_aspect", _DEFAULT_CELL_ASPECT) or _DEFAULT_CELL_ASPECT
        )
        return min(4.8, max(1.6, round(((ic * ca) / max(1, ir)) * 20.0) / 20.0))

    def _ensure_png_sync(
        self,
        key: ComparisonKey,
        axis: ResolvedXAxis,
        obs: list[Observation],
        base: MeasuredBaseline | None,
        meta: ChartSessionMeta,
        *,
        y_mode: ChartYMode = "raw",
        only_kind: ChartKind | None = None,
        aspect: float | None = None,
        dpi: int | None = None,
    ) -> tuple[Path | None, Path | None]:
        src, raw_items, _, comp, _ = self.chart_data_source()
        if (not obs and base is None) or not (stem := comparison_asset_stems(list(comp)).get(key)):
            return None, None
        eff, rdpi = (
            resolve_effective_y_mode(y_mode, key[3], base, obs),
            self.inline_chart_dpi() if dpi is None else dpi,
        )
        asp = self._viewport_aspect() if aspect is None else aspect
        cdir = src / WorkflowConfig.RUNTIME_DIR_NAME / CHART_CACHE_DIRNAME
        cstem = f"{stem}-{axis}{'' if eff == 'raw' else f'-{eff}'}{'-dark' if meta.dark_theme else ''}{f'-dpi{rdpi}' if dpi is not None else ''}"
        title = f"{key[0]}  {key[1]} ({key[2]})  {'Higher is better' if key[3] == 'higher' else 'Lower is better'}"
        bidx = (
            0
            if any(
                isinstance(i, ExplorationItem) and i.exploration_id == BASELINE_ID
                for i in raw_items
            )
            else None
        )
        mp, sp, stale = are_cached_progress_charts_fresh(
            cdir,
            cstem,
            title,
            key[3],
            obs,
            bidx,
            base,
            meta=meta,
            x_axis=axis,
            y_mode=eff,
            only_kind=only_kind,
            dpi=rdpi,
            wide_layout=True,
            viewport_aspect=asp,
        )
        if not stale:
            return mp, sp
        cdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        mn, sn = render_progress_charts(
            cdir,
            cstem,
            title,
            key[3],
            obs,
            bidx,
            base,
            meta=meta,
            x_axis=axis,
            y_mode=eff,
            only_kind=only_kind,
            write_svg=False,
            dpi=rdpi,
            wide_layout=True,
            viewport_aspect=asp,
        )
        with suppress(OSError):
            prune_chart_cache_directory(cdir)
        return (
            cdir / mn if (cdir / mn).is_file() else None,
            cdir / sn if (cdir / sn).is_file() else None,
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
        app = self.progress_app
        src, _, b, c, _ = self.chart_data_source()
        asp = self._viewport_aspect() if viewport_aspect is None else viewport_aspect
        job: _RenderJob = (src, key, axis, y_mode, chart_kind, dark_theme, asp)
        if job in self.rendering_keys:
            return
        self.rendering_keys.add(job)

        async def _worker() -> None:
            obs, base = list(c.get(key, ())), b.get(key)
            try:
                ctx_id, meta = await self._load_meta_async(key, dark_theme=dark_theme)
            except BaseException:
                self.rendering_keys.discard(job)
                raise
            modes = [
                y_mode,
                *(m for m in supported_chart_y_modes(key[3], base, obs) if m != y_mode),
            ]
            for idx, ym in enumerate(modes):
                knd = chart_kind if idx == 0 else self.chart_kind
                j: _RenderJob = (src, key, axis, ym, knd, dark_theme, asp)
                if idx > 0:
                    if not (
                        self.is_mounted
                        and self._tab_active()
                        and getattr(app, "viewer_active", True)
                        and self.selected_key == key
                    ):
                        break
                    if j in self.rendering_keys:
                        continue
                    self.rendering_keys.add(j)
                try:
                    mp, sp = await asyncio.to_thread(
                        self._ensure_png_sync,
                        key,
                        axis,
                        obs,
                        base,
                        meta,
                        y_mode=ym,
                        only_kind=knd,
                        aspect=asp,
                    )
                    pk: _PairKey = (src, key, axis, ym, dark_theme, asp)
                    _, pm, ps = self._png_cache.get(pk, (0, None, None))
                    if mp or pm or sp or ps:
                        self._png_cache[pk] = (ctx_id, mp or pm, sp or ps)
                        self._png_cache.move_to_end(pk)
                        while len(self._png_cache) > _MAX_PNG_CACHE:
                            self._png_cache.popitem(last=False)
                finally:
                    self.rendering_keys.discard(j)
                if (
                    self.is_mounted
                    and self._tab_active()
                    and (
                        idx == 0
                        or (
                            self.selected_key == key
                            and resolve_effective_y_mode(self.y_mode, key[3], base, obs) == ym
                        )
                    )
                ):
                    self.refresh()

        with suppress(RuntimeError):
            app.call_later(lambda: self._spawn(_worker()))

    def prewarm_selected_chart(self) -> None:
        if not self.client_kitty_active() or (key := self.sync_selection()) is None:
            return
        _, _, b, c, _ = self.chart_data_source()
        obs, base = list(c.get(key, ())), b.get(key)
        if obs or base is not None:
            dark = self.is_dark_theme()
            meta = self.build_meta_cached(key, dark_theme=dark)
            self.schedule_background_png_render(
                key,
                self.effective_axis(obs, base, meta),
                y_mode=self.effective_y_mode(key[3], base, obs),
                chart_kind=self.chart_kind,
                dark_theme=dark,
            )

    def effective_viewport_region(self) -> Region:
        if self.region.width > 0 and self.region.height > 0:
            return self.region
        with suppress(NoMatches, WrongType):
            if (
                gc := self.progress_app.query_one("#graphs").content_region
            ).width > 0 and gc.height > 0:
                return gc
        return self.region

    def publish_overlay(self, placements: list[tuple[Path, int, int, int, int]]) -> None:
        app = self.progress_app
        if getattr(app, "resizing_split", False) or not self._tab_active() or not placements:
            self.hide_overlay()
            return
        clip = self.effective_viewport_region()
        cl, ct, cr, cb = clip.x, clip.y, clip.right, clip.bottom
        with suppress(NoMatches, WrongType):
            if (gr := app.query_one("#graphs").region).width > 0 and gr.height > 0:
                cl, ct, cr, cb = max(cl, gr.x), max(ct, gr.y), min(cr, gr.right), min(cb, gr.bottom)
        charts = [
            {"path": str(png), "x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}
            for png, rx, ry, rw, rh in placements
            if (x1 := min(cr, clip.x + rx + max(1, rw))) - (x0 := max(0, cl, clip.x + rx)) >= 8
            and (y1 := min(cb, clip.y + ry + max(1, rh))) - (y0 := max(0, ct, clip.y + ry)) >= 4
        ]
        self._write_overlay(
            json.dumps({"visible": True, "charts": charts}, ensure_ascii=False)
        ) if charts else self.hide_overlay()

    def _kind_and_y(
        self, dlg: str | None, act_y: ChartYMode, sup_y: Sequence[ChartYMode], max_w: int
    ) -> Text:
        app, zh = self.progress_app, self.progress_app.language == "zh"
        k_opts = [(k, app.tr(lbl), f"app.set_chart_kind({k!r})") for k, lbl in CHART_KIND_OPTIONS]
        y_opts = [
            (m, z if zh else e, f"app.set_chart_y_mode({m!r})") for m, e, z in CHART_Y_MODE_OPTIONS
        ]
        other = "search" if self.chart_kind == "milestones" else "milestones"
        short_k = dict(
            (("milestones", "里程碑"), ("search", "轨迹"))
            if zh
            else (("milestones", "Milestones"), ("search", "Search"))
        )[self.chart_kind]
        cmp_k = Text(
            f"[● {short_k} ⇄]",
            style=Style(
                color=COLOR_BLUE, bold=True, meta={"@click": f"app.set_chart_kind({other!r})"}
            ),
            no_wrap=True,
        )
        cyc = len(sup_y) > 1
        y_tiny = {"raw": "原始" if zh else "Raw", "gain_pct": "+%", "multiple": "×"}[act_y]
        cmp_y = Text(
            f"[{y_tiny}{'▾' if cyc else ''}]",
            style=Style(
                color=COLOR_BLUE if cyc else None,
                bold=cyc,
                dim=not cyc,
                meta={"@click": "app.cycle_chart_y_mode(1)"},
            ),
            no_wrap=True,
        )
        pre = (app.tr("Inner experiments ({name})").format(name=dlg) + "   ") if dlg else ""
        k_bars = [
            *([_bar(k_opts, self.chart_kind, pre=pre, sep="  ", dot=True)] if pre else []),
            _bar(k_opts, self.chart_kind, sep="  ", dot=True),
            cmp_k,
        ]
        y_bars = [
            _bar(y_opts, act_y, pre=f"{app.tr('Y-axis')} ", sup=sup_y),
            _bar(y_opts, act_y, sup=sup_y),
            cmp_y,
        ]
        for kb in k_bars:
            sep = " " if kb is cmp_k else "   "
            for yb in y_bars:
                if kb.cell_len + len(sep) + yb.cell_len <= max_w:
                    return Text.assemble(kb, sep, yb, no_wrap=True)
        return next((kb for kb in k_bars if kb.cell_len <= max_w), cmp_k)

    def render(self) -> Text:
        """Pure in-memory render of toolbar, card frame, cached Kitty PNG overlay, and footer."""
        app, reg = self.progress_app, self.effective_viewport_region()
        w, h = (
            max(24, self.content_size.width or reg.width or (app.size.width - 4)),
            self.content_size.height or reg.height or 14,
        )
        if (key := self.sync_selection()) is None or not self.client_kitty_active():
            self.hide_overlay()
            return Text("", style="dim")

        src, raw_items, bases, comp, dlg = self.chart_data_source()
        obs, base = list(comp.get(key, ())), bases.get(key)
        sup_y, act_y = (
            supported_chart_y_modes(key[3], base, obs),
            resolve_effective_y_mode(self.y_mode, key[3], base, obs),
        )
        ctx_id, meta = self._resolve_cached_meta(key)
        axis = self.effective_axis(obs, base, meta)
        tb = self._toolbar(w, axis)
        if h < 5:
            self.hide_overlay()
            return tb

        ah, has_f, resizing = h - 1, h >= 8, bool(getattr(app, "resizing_split", False))
        asp, png = self._viewport_aspect(), None
        if not resizing:
            pk = (src, key, axis, act_y, meta.dark_theme, asp)
            hit = self._png_cache.get(pk)
            if hit is not None:
                self._png_cache.move_to_end(pk)
            png = (hit[1] if self.chart_kind == "milestones" else hit[2]) if hit else None
            if hit is None or ctx_id == 0 or hit[0] != ctx_id or png is None:
                self.schedule_background_png_render(
                    key,
                    axis,
                    y_mode=act_y,
                    chart_kind=self.chart_kind,
                    dark_theme=meta.dark_theme,
                    viewport_aspect=asp,
                )

        scale = build_chart_scale(key[3], base, meta, y_mode=act_y, observations=obs)
        bidx = (
            0
            if any(
                isinstance(i, ExplorationItem) and i.exploration_id == BASELINE_ID
                for i in raw_items
            )
            else None
        )
        stops = select_milestone_chain(obs, base, bidx, scale, meta)
        settled = self.content_size.height <= 0 or reg.height == self.content_size.height
        tab_ok = self._tab_active()
        iw, ph = max(1, w - 2), max(1, ah - 2 - int(has_f))
        ok = not resizing and settled and tab_ok and reg.width > 0 and png is not None and ph >= 4
        if (
            not resizing
            and tab_ok
            and (
                self.region.width <= 0
                or (self.content_size.height > 0 and self.region.height != self.content_size.height)
            )
        ):
            app.call_after_refresh(self.refresh)

        title = self._kind_and_y(dlg, act_y, sup_y, max(14, iw - (13 if iw < 48 else 15)))
        rail = self._right_rail(key, obs, base, scale, stops, max(7, iw - title.cell_len - 6))
        rows_in = [Text(" " * iw, no_wrap=True) for _ in range(ph)]
        if not ok and ph >= 1:
            hint = app.tr(
                "Release divider to fit chart"
                if resizing
                else ("Expand upper pane to view chart" if ph < 4 else "Rendering chart PNG…")
            )
            rows_in[ph // 2] = Text(
                " " * max(0, (iw - cell_len(hint)) // 2) + hint, style="dim", no_wrap=True
            )
        if has_f:
            rows_in.append(self._footer(key, obs, base, scale, stops, iw))
        out = [
            tb,
            *wrap_framed_box(rows_in, width=w, title=title, right_rail=rail, border_style="dim"),
        ]
        self.publish_overlay([(png, 1, 2, iw, ph)]) if (
            ok and png is not None
        ) else self.hide_overlay()
        return Text("\n", no_wrap=True).join(out[:h])

    def _footer(
        self,
        key: ComparisonKey,
        obs: Sequence[Observation],
        base: MeasuredBaseline | None,
        scale: ChartScale,
        stops: Sequence[MilestoneStop],
        iw: int,
    ) -> Text:
        app, zh = self.progress_app, self.progress_app.language == "zh"
        us = f" {u}" if (scale.y_mode == "raw" and (u := compact_metric_unit(key[2]))) else ""
        note = explain_unsupported_y_mode(key[3], base, obs, is_zh=zh)
        pre = f"{app.tr('Milestones:')}  "
        cbud = max(
            10,
            max(8, iw - 2)
            - cell_len(pre)
            - (min(cell_len(note) + 3, max(0, (iw - 2) // 2)) if note else 0),
        )

        strict, best = [], None
        for s in stops:
            if best is None or (
                s.raw_value > best + 1e-9 if key[3] == "higher" else s.raw_value < best - 1e-9
            ):
                strict.append(s)
                best = s.raw_value
        toks = [
            (
                s.exploration_id,
                f"{scale.badge_text(s.raw_value, mathtext=False)}{us if i == len(strict) - 1 else ''}",
                s.is_baseline,
                i == len(strict) - 1 and not s.is_baseline,
            )
            for i, s in enumerate(strict)
        ]
        tw = [cell_len(f"#{t[0]} {t[1]}") for t in toks]
        seq: list[tuple[str, str, bool, bool] | None] = []
        if toks:
            if len(toks) == 1 or sum(tw) + 3 * (len(toks) - 1) <= cbud:
                seq = list(toks)
            elif tw[0] + 7 + tw[-1] <= cbud:
                seq = (
                    [toks[0], None, *toks[-2:]]
                    if (len(toks) > 2 and tw[0] + 10 + tw[-2] + tw[-1] <= cbud)
                    else [toks[0], None, toks[-1]]
                )
            else:
                seq = [toks[-1]]

        line = Text(" ", no_wrap=True)
        if seq:
            line.append(pre, style="dim")
            for i, it in enumerate(seq):
                if i:
                    line.append(" → ", style="dim")
                if it is None:
                    line.append("…", style="dim")
                else:
                    eid, bdg, is_b, is_p = it
                    ck = {"@click": f"app.jump_to_node({eid!r}, 'experiment')"}
                    line.append(
                        f"#{eid}",
                        style=Style(
                            color=None if is_b else (COLOR_GREEN if is_p else COLOR_BLUE),
                            bold=not is_b,
                            dim=is_b,
                            meta=ck,
                        ),
                    )
                    line.append(
                        f" {bdg}",
                        style=Style(
                            color=COLOR_GREEN if is_p else None, bold=is_p, dim=is_b, meta=ck
                        ),
                    )
        elif not note:
            line.append("暂无正式里程碑点" if zh else "No official milestones yet", style="dim")
        if note and iw - 1 - line.cell_len >= (3 if line.cell_len > 1 else 0) + 10:
            line.append(
                ("   " if line.cell_len > 1 else "") + note,
                style=Style(color=COLOR_AMBER, dim=True),
            )
        line.truncate(iw, overflow="ellipsis", pad=True)
        return line

    def _right_rail(
        self,
        key: ComparisonKey,
        obs: list[Observation],
        base: MeasuredBaseline | None,
        scale: ChartScale,
        stops: Sequence[MilestoneStop],
        max_w: int,
    ) -> Text:
        app = self.progress_app
        ut = f" {u}" if (u := compact_metric_unit(key[2])) else ""
        btn = format_action_button(
            app.tr("PNG ↗"), action=f"app.open_chart_png({self.chart_kind!r})"
        )
        kpi = Text(no_wrap=True)
        if self.chart_kind == "milestones" and stops:
            ls, rt = stops[-1], format_overview_number(stops[-1].raw_value)
            g = (
                (
                    (
                        (ls.raw_value - base.value)
                        if key[3] == "higher"
                        else (base.value - ls.raw_value)
                    )
                    / abs(base.value)
                    * 100.0
                )
                if (not ls.is_baseline and base and base.value != 0)
                else None
            )
            ks = f"bold {COLOR_GREEN}" if (imp := g is not None and g > 0.05) else "dim"
            if scale.y_mode in ("gain_pct", "multiple"):
                kpi.append(f"{scale.badge_text(ls.raw_value, mathtext=False)} ({rt}{ut})", style=ks)
            elif imp and g is not None:
                kpi.append(f"{rt}{ut} ({format_improvement_percent(g)})", style=ks)
            else:
                kpi.append(f"{rt}{ut}", style="dim")
        elif self.chart_kind == "search":
            nv = sum(
                1
                for o in obs
                if o.measurement.status == "valid" and o.measurement.value is not None
            )
            nr = sum(
                1
                for o in obs
                if o.measurement.status == "reference" and o.measurement.value is not None
            )
            nf = sum(1 for o in obs if o.measurement.status == "failed" and o.stage is None)
            bits = [
                app.tr("{valid} valid").format(valid=nv),
                *([app.tr("{screen} screen").format(screen=nr)] if nr else []),
                *([app.tr("{failed} failed").format(failed=nf)] if nf else []),
            ]
            if stops and scale.y_mode in ("gain_pct", "multiple") and not stops[-1].is_baseline:
                kpi.append(
                    f"{scale.badge_text(stops[-1].raw_value, mathtext=False)}  ",
                    style=f"bold {COLOR_GREEN}",
                )
            kpi.append("  ".join(bits), style="dim")
        return (
            Text.assemble(kpi, "  ", btn, no_wrap=True)
            if (kpi.cell_len > 0 and kpi.cell_len + 2 + btn.cell_len <= max_w)
            else btn
        )

    def _toolbar(self, width: int, axis: ResolvedXAxis) -> Text:
        app, lang = self.progress_app, self.progress_app.language
        zh, mc = lang == "zh", len({k[0] for k in self.ordered_keys}) > 1
        rb = max(8, width - min(18, max(8, width // 3)) - 2)
        opts = [(a, z if zh else e, f"app.set_chart_axis({a!r})") for a, e, z in CHART_AXIS_OPTIONS]
        ids = [o[0] for o in CHART_AXIS_OPTIONS]
        ai = ids.index(axis) if axis in ids else 0
        c_one = Text(
            f"[{CHART_AXIS_OPTIONS[ai][2 if zh else 1]} ▾]",
            style=Style(
                color=COLOR_BLUE,
                bold=True,
                meta={"@click": f"app.set_chart_axis({ids[(ai + 1) % len(ids)]!r})"},
            ),
            no_wrap=True,
        )
        right = next(
            (
                c
                for c in (_bar(opts, axis, pre=f"{app.tr('X-axis')} "), _bar(opts, axis), c_one)
                if c.cell_len <= rb
            ),
            c_one,
        )

        lb = max(6, width - right.cell_len - 2)
        sel = (
            self.ordered_keys.index(self.selected_key)
            if self.selected_key in self.ordered_keys
            else 0
        )
        lbls = [
            f"{compact_condition_label(k[0]) if mc else ''} {abbreviate_metric_name(k[1], lang)} {'↑' if k[3] == 'higher' else '↓'}".strip()
            for k in self.ordered_keys
        ]
        ws = [cell_len(f"[{'●' if i == sel else '○'} {lbl}]") for i, lbl in enumerate(lbls)]
        s, e = sel, sel + 1
        while True:
            grew = False
            for ns, ne in ((s, e + 1), (s - 1, e)):
                if (
                    ns >= 0
                    and ne <= len(lbls)
                    and sum(ws[ns:ne])
                    + max(0, ne - ns - 1)
                    + (4 if ns else 0)
                    + (4 if ne < len(lbls) else 0)
                    <= lb
                ):
                    s, e, grew = ns, ne, True
                    break
            if not grew:
                break
        left = Text(no_wrap=True)
        if s > 0:
            left.append_text(format_action_button("‹", action="app.cycle_chart_metric(-1)"))
            left.append(" ")
        left.append_text(
            _bar(
                [(str(i), lbls[i], f"app.select_chart_metric({i})") for i in range(s, e)],
                str(sel),
                dot=True,
            )
        )
        if e < len(lbls):
            left.append(" ")
            left.append_text(format_action_button("›", action="app.cycle_chart_metric(1)"))
        if left.cell_len > lb:
            left.truncate(lb, overflow="ellipsis")
        line = Text.assemble(
            left, " " * max(1, width - left.cell_len - right.cell_len), right, no_wrap=True
        )
        if line.cell_len > width:
            line.truncate(width, overflow="ellipsis")
        return line


def _write_overlay_sync(path: Path, payload: str) -> None:
    with suppress(OSError):
        write_private_text(path, payload + "\n")


def hide_charts_overlay(
    root_session_directory: Path, *, previous: str = "", force: bool = False
) -> str:
    path = root_session_directory / WorkflowConfig.RUNTIME_DIR_NAME / CHARTS_OVERLAY_FILENAME
    has_disk = False
    if path.is_file():
        with suppress(OSError):
            if (raw := path.read_text(encoding="utf-8").strip()) == _HIDE_JSON:
                return _HIDE_JSON
            has_disk = bool(raw)
    if has_disk or previous or (force and path.is_file()):
        with suppress(OSError):
            write_private_text(path, _HIDE_JSON + "\n")
            return _HIDE_JSON
    return ""


def prune_chart_cache_directory(
    cache_directory: Path, *, max_files: int = MAX_CACHED_CHART_FILES
) -> None:
    if not cache_directory.is_dir():
        return
    entries = []
    for c in cache_directory.iterdir():
        if c.is_file() and c.suffix == ".png":
            with suppress(OSError):
                entries.append((c.stat().st_mtime_ns, c))
    for _, stale in sorted(entries, key=lambda p: p[0], reverse=True)[max_files:]:
        with suppress(OSError):
            stale.unlink(missing_ok=True)


def open_file_in_system_viewer(path: Path) -> None:
    resolved = str(path.resolve())
    if sys.platform == "darwin":
        subprocess.Popen(["open", resolved], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif os.name == "nt":
        os.startfile(resolved)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(
            ["xdg-open", resolved], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
