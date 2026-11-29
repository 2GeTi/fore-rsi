# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Draw paired search and milestone figures from comparable measured observations."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from textwrap import fill
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from fore_rsi.workflow_runtimes.experiment_report import ExperimentMetricResult

# The default workflow registers its initial configuration first in the empty pool.
BASELINE_ID = "0"
_PAPER, _INK, _MUTED, _BLUE = "#ffffff", "#191919", "#666666", "#257de0"

type ChartPoint = tuple[int, float]


@dataclass(frozen=True)
class Observation:
    """One measurement and its exploration's position and adoption in a pool snapshot."""

    exploration_id: str
    index: int
    measurement: ExperimentMetricResult
    adopted: bool


def render_progress_charts(
    directory: Path,
    stem: str,
    title: str,
    direction: str,
    observations: list[Observation],
    baseline_index: int | None,
) -> tuple[str, str]:
    """Write a comparison's two staged PNGs and return their milestone and search filenames."""
    baseline = next((row for row in observations if row.exploration_id == BASELINE_ID
                     and row.measurement.value is not None), None)
    runs = paired_baseline_runs(observations, baseline) if baseline_index is not None else {}
    milestones, search = f"{stem}-milestones.png", f"{stem}-search.png"
    render_chart(directory / milestones, title, direction, observations, baseline, baseline_index, runs, search=False)
    render_chart(directory / search, title, direction, observations, baseline, baseline_index, runs, search=True)
    return milestones, search


def paired_baseline_runs(observations: list[Observation], baseline: Observation | None) -> dict[int, float]:
    """Locate each distinct baseline run at the first candidate that cites it."""
    seen = {(baseline.measurement.value, baseline.measurement.evidence)} if baseline else set()
    runs = {}
    for row in observations:
        parent = row.measurement.parent
        if parent is not None and parent.exploration_id == BASELINE_ID:
            run = parent.value, parent.evidence
            if run not in seen:
                seen.add(run)
                runs[row.index] = parent.value
    return runs


def render_chart(
    path: Path,
    subtitle: str,
    direction: str,
    observations: list[Observation],
    baseline: Observation | None,
    baseline_index: int | None,
    baseline_runs: dict[int, float],
    *,
    search: bool,
) -> None:
    """Render one static chart with shared styling and no pyplot or GUI state."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import fontManager
    from matplotlib.ticker import MaxNLocator

    fonts = {font.name for font in fontManager.ttflist}
    families = ["DejaVu Sans", *(name for name in ("Noto Sans CJK SC", "Source Han Sans SC",
                                                  "PingFang SC", "Microsoft YaHei", "Arial Unicode MS")
                                if name in fonts)]
    subtitle = fill(subtitle, width=55)
    unscored = [row for row in observations if row.measurement.value is None] if search else []
    figure = Figure(figsize=(9, 4.9 + bool(unscored) * .45 + subtitle.count("\n") * .16),
                    dpi=150, facecolor=_PAPER, layout="constrained")
    figure.get_layout_engine().set(w_pad=.16, h_pad=.10)
    canvas = FigureCanvasAgg(figure)
    if unscored:
        grid = figure.add_gridspec(2, 1, height_ratios=[1, .12], hspace=.01)
        axis = figure.add_subplot(grid[0])
        strip = figure.add_subplot(grid[1], sharex=axis)
        axis.tick_params(axis="x", labelbottom=False)
        draw_unscored(strip, unscored)
    else:
        axis = figure.add_subplot()
        strip = None

    title = "Search history" if search else "Adopted milestones"
    figure.suptitle(title, x=.018, ha="left", fontsize=16, fontweight="bold", color=_INK)
    axis.set_title(subtitle, loc="left", pad=11, fontsize=10, fontfamily=families, color=_MUTED, parse_math=False)
    axis.set_ylabel("Measured value", color=_MUTED, fontsize=10)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.grid(axis="y", color="#e7e7e7", linewidth=.55)
    axis.set_axisbelow(True)
    axis.margins(y=.16)

    if search:
        positions = [row.index for row in observations]
        has_values = draw_search(axis, observations, baseline_runs, direction)
        empty_label = "No measured values"
    else:
        positions = draw_milestones(axis, observations, baseline, baseline_index, baseline_runs)
        has_values = bool(positions)
        empty_label = "No adopted measurements or measured baseline"
    if not has_values:
        axis.set_yticks([])
        axis.text(.5, .5, empty_label, transform=axis.transAxes, ha="center", va="center", color=_MUTED, fontsize=11)

    # Use pool order for coordinates, but keep the visible labels identical to the exploration IDs in the report.
    x_axis = strip if strip is not None else axis
    if positions:
        ids = {row.index: row.exploration_id for row in observations}
        if baseline_index is not None:
            ids[baseline_index] = BASELINE_ID
        ticks = positions if len(positions) <= 12 else [
            positions[round(tick * (len(positions) - 1) / 11)] for tick in range(12)
        ]
        padding = max(.5, (positions[-1] - positions[0]) * .055)
        axis.set_xlim(positions[0] - padding, positions[-1] + padding)
        x_axis.set_xticks(ticks, [f"#{ids[index]}" for index in ticks], fontfamily=families, parse_math=False)
        x_axis.set_xlabel("Explorations in pool order", color=_MUTED, fontsize=10)
    else:
        x_axis.set_xticks([])
    handles, labels = [], []
    for panel in (axis,) if strip is None else (axis, strip):
        panel.spines[["top", "right", "left"]].set_visible(False)
        panel.spines["bottom"].set_color("#c2c2c2")
        panel.tick_params(labelsize=9, colors=_MUTED, length=0, pad=5)
        panel_handles, panel_labels = panel.get_legend_handles_labels()
        handles.extend(panel_handles)
        labels.extend(panel_labels)
    if labels:
        figure.legend(handles, labels, loc="outside lower center", ncols=min(3, len(labels)),
                      frameon=False, fontsize=9, labelcolor=_INK)
    canvas.print_png(path)
    figure.clear()


def draw_unscored(strip: Axes, observations: list[Observation]) -> None:
    """Put failures and missing reference values outside the metric axis."""
    strip.set_facecolor("#f9f9f9")
    strip.set_ylim(0, 1)
    strip.set_yticks([])
    strip.set_ylabel("No value", rotation=0, ha="right", va="center", color=_MUTED, fontsize=8)
    for status, marker, color, label in (("failed", "x", "#dc3c3d", "Failed"),
                                         ("reference", "^", _MUTED, "Reference (no value)")):
        positions = [row.index for row in observations if row.measurement.status == status]
        if positions:
            strip.scatter(positions, [.5] * len(positions), s=39, marker=marker, color=color, label=label)


def draw_search(axis: Axes, observations: list[Observation], baseline_runs: dict[int, float], direction: str) -> bool:
    """Draw attempts and a running best over eligible values, including measured baseline controls."""
    valid = measurement_points(row for row in observations if row.measurement.status == "valid" and row.exploration_id != BASELINE_ID)
    baseline = measurement_points(row for row in observations if row.measurement.status == "valid" and row.exploration_id == BASELINE_ID)
    reference = measurement_points(row for row in observations if row.measurement.status == "reference")
    plot_points(axis, valid, "Valid measurement", "o", _BLUE)
    plot_points(axis, baseline, "Baseline measurement", "s", _MUTED)
    plot_points(axis, reference, "Reference only", "^", _MUTED, hollow=True)
    plot_points(axis, list(baseline_runs.items()), "Baseline measured with candidate", "s", _MUTED, hollow=True)

    # A paired baseline contributes at the candidate that reports it, not at the first registration.
    eligible: dict[int, list[float]] = defaultdict(list)
    for index, value in [*valid, *baseline, *baseline_runs.items()]:
        eligible[index].append(value)
    if eligible:
        positions = sorted(eligible)
        best = []
        select = max if direction == "higher" else min
        for index in positions:
            values = eligible[index]
            best.append(select([best[-1], *values]) if best else select(values))
        end = observations[-1].index
        if positions[-1] != end:
            positions.append(end)
            best.append(best[-1])
        if len(positions) > 1:
            axis.step(positions, best, where="post", color=_BLUE, lw=1.35, label="Best in pool order", zorder=2)
            axis.annotate(f"Best {best[-1]:.5g}", (end, best[-1]), xytext=(-4, 7),
                          textcoords="offset points", ha="right", color=_INK, fontsize=9)
    return bool(eligible or reference)


def draw_milestones(
    axis: Axes,
    observations: list[Observation],
    baseline: Observation | None,
    baseline_index: int | None,
    baseline_runs: dict[int, float],
) -> list[int]:
    """Draw direct measured edges only between adopted, valid points and their eligible parents."""
    adopted = {
        row.exploration_id: row for row in observations
        if row.exploration_id != BASELINE_ID and row.adopted and row.measurement.status == "valid"
    }
    adopted_points = measurement_points(adopted.values())
    baseline_points = measurement_points([baseline]) if baseline is not None else []
    reruns = {(baseline_index, value) for value in baseline_runs.values()} if baseline_index is not None else set()
    plot_points(axis, adopted_points, "Adopted measurement", "o", _BLUE)
    plot_points(axis, baseline_points, "Baseline measurement", "s", _MUTED)
    for row in adopted.values():
        parent = row.measurement.parent
        if parent is None:
            continue
        if parent.exploration_id == BASELINE_ID:
            recorded, index = baseline, baseline_index
        else:
            recorded = adopted.get(parent.exploration_id)
            index = recorded.index if recorded else None
        if index is None:
            continue
        # Use the observed comparison, never the older value stored for the parent configuration.
        matches = recorded is not None and (
            recorded.measurement.value, recorded.measurement.evidence
        ) == (parent.value, parent.evidence)
        axis.plot([index, row.index], [parent.value, row.measurement.value], color=_BLUE, lw=1.35,
                  linestyle="-" if matches else "--", zorder=2)
        if not matches:
            reruns.add((index, parent.value))
    reruns.difference_update(adopted_points, baseline_points)
    plot_points(axis, sorted(reruns), "Separate parent run", "s", _MUTED, hollow=True)
    return sorted({index for index, _ in [*adopted_points, *baseline_points, *reruns]})


def measurement_points(observations: Iterable[Observation]) -> list[ChartPoint]:
    """Pair pool positions with their recorded numeric values for plotting."""
    return [(row.index, value) for row in observations if (value := row.measurement.value) is not None]


def plot_points(axis: Axes, points: list[ChartPoint], label: str, marker: str, color: str, *, hollow: bool = False) -> None:
    """Draw a labeled measurement series when it has points to display."""
    if points:
        axis.scatter(*zip(*points), s=42, marker=marker, facecolors=_PAPER if hollow else color,
                     edgecolors=color if hollow else _PAPER, linewidths=1, label=label, zorder=3 if hollow else 4)
