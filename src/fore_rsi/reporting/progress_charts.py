# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Headless Matplotlib (`FigureCanvasAgg`) milestone and search-history chart rendering."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from textwrap import fill
from typing import TYPE_CHECKING

from . import BASELINE_ID, MeasuredBaseline, Observation, improvement_percent

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["render_progress_charts"]

PAPER_COLOR = "#ffffff"
INK_COLOR = "#191919"
MUTED_COLOR = "#666666"
BLUE_COLOR = "#257de0"

type ChartPoint = tuple[int, float]


def render_progress_charts(
    directory: Path,
    stem: str,
    title: str,
    direction: str,
    observations: list[Observation],
    baseline_index: int | None,
    baseline: MeasuredBaseline | None,
) -> tuple[str, str]:
    """Render `<stem>-milestones.png` and `<stem>-search.png` into `directory`.

    Called by `reporting.task_report.render_comparisons`. Returns the `(milestones_name, search_name)`
    filenames staged in `directory`.
    """
    milestones, search = f"{stem}-milestones.png", f"{stem}-search.png"
    render_chart(
        directory / milestones,
        title,
        direction,
        observations,
        baseline,
        baseline_index,
        search=False,
    )
    render_chart(
        directory / search,
        title,
        direction,
        observations,
        baseline,
        baseline_index,
        search=True,
    )
    return milestones, search


def render_chart(
    path: Path,
    subtitle: str,
    direction: str,
    observations: list[Observation],
    baseline: MeasuredBaseline | None,
    baseline_index: int | None,
    *,
    search: bool,
) -> None:
    """Construct and write one static PNG chart using an isolated `Figure` (never `pyplot`).

    Chart composition pipeline:
        discover installed CJK-capable font fallbacks --> allocate constrained `Figure`
            +-- `search=True` & unscored runs exist --> 2-row GridSpec (metric axis + `draw_unscored` strip)
            +-- otherwise                           --> single metric axis
            --> draw `#0` dashed reference line (if `baseline` known)
            --> `search=True` ? `draw_search()` (running-best step curve) : `draw_milestones()` (lineage DAG)
            --> label x-ticks by `#<exploration_id>` in pool order --> print PNG & clear `Figure`
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import fontManager
    from matplotlib.ticker import MaxNLocator

    fonts = {font.name for font in fontManager.ttflist}
    families = [
        "DejaVu Sans",
        *(
            name
            for name in (
                "Noto Sans CJK SC",
                "Source Han Sans SC",
                "PingFang SC",
                "Microsoft YaHei",
                "Arial Unicode MS",
            )
            if name in fonts
        ),
    ]
    if baseline is None:
        subtitle += " · No measured baseline #0"
    subtitle = fill(subtitle, width=55)
    unscored = [row for row in observations if row.measurement.value is None] if search else []
    figure = Figure(
        figsize=(9, 4.9 + bool(unscored) * 0.45 + subtitle.count("\n") * 0.16),
        dpi=150,
        facecolor=PAPER_COLOR,
        layout="constrained",
    )
    figure.get_layout_engine().set(w_pad=0.16, h_pad=0.10)
    canvas = FigureCanvasAgg(figure)
    if unscored:
        grid = figure.add_gridspec(2, 1, height_ratios=[1, 0.12], hspace=0.01)
        axis = figure.add_subplot(grid[0])
        strip = figure.add_subplot(grid[1], sharex=axis)
        axis.tick_params(axis="x", labelbottom=False)
        draw_unscored(strip, unscored)
    else:
        axis = figure.add_subplot()
        strip = None

    title = "Search history" if search else "Adopted milestones"
    figure.suptitle(title, x=0.018, ha="left", fontsize=16, fontweight="bold", color=INK_COLOR)
    axis.set_title(
        subtitle,
        loc="left",
        pad=11,
        fontsize=10,
        fontfamily=families,
        color=MUTED_COLOR,
        parse_math=False,
    )
    axis.set_ylabel("Measured value", color=MUTED_COLOR, fontsize=10)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.grid(axis="y", color="#e7e7e7", linewidth=0.55)
    axis.set_axisbelow(True)
    axis.margins(y=0.16)

    if baseline is not None:
        axis.axhline(
            baseline.value,
            color=MUTED_COLOR,
            lw=0.9,
            linestyle="--",
            label=f"Baseline #0: {baseline.value:.5g}",
            zorder=1.5,
        )
    if search:
        positions = [row.index for row in observations]
        has_values = draw_search(axis, observations, baseline, direction)
        empty_label = "No measured values"
    else:
        positions = draw_milestones(axis, observations, baseline, baseline_index)
        has_values = bool(positions)
        empty_label = "No adopted measurements or measured baseline"
    if not has_values:
        axis.set_yticks([])
        axis.text(
            0.5,
            0.5,
            empty_label,
            transform=axis.transAxes,
            ha="center",
            va="center",
            color=MUTED_COLOR,
            fontsize=11,
        )

    # Space explorations evenly by pool index while displaying `#<exploration_id>` tick labels.
    x_axis = strip if strip is not None else axis
    if positions:
        ids = {row.index: row.exploration_id for row in observations}
        if baseline_index is not None:
            ids[baseline_index] = BASELINE_ID
        ticks = (
            positions
            if len(positions) <= 12
            else [positions[round(tick * (len(positions) - 1) / 11)] for tick in range(12)]
        )
        padding = max(0.5, (positions[-1] - positions[0]) * 0.055)
        axis.set_xlim(positions[0] - padding, positions[-1] + padding)
        x_axis.set_xticks(
            ticks,
            [f"#{ids[index]}" for index in ticks],
            fontfamily=families,
            parse_math=False,
        )
        x_axis.set_xlabel("Explorations in pool order", color=MUTED_COLOR, fontsize=10)
    else:
        x_axis.set_xticks([])

    handles, labels = [], []
    for panel in (axis,) if strip is None else (axis, strip):
        panel.spines[["top", "right", "left"]].set_visible(False)
        panel.spines["bottom"].set_color("#c2c2c2")
        panel.tick_params(labelsize=9, colors=MUTED_COLOR, length=0, pad=5)
        panel_handles, panel_labels = panel.get_legend_handles_labels()
        handles.extend(panel_handles)
        labels.extend(panel_labels)
    if labels:
        figure.legend(
            handles,
            labels,
            loc="outside lower center",
            ncols=min(3, len(labels)),
            frameon=False,
            fontsize=9,
            labelcolor=INK_COLOR,
        )
    canvas.print_png(path)
    figure.clear()


def draw_milestones(
    axis: Axes,
    observations: list[Observation],
    baseline: MeasuredBaseline | None,
    baseline_index: int | None,
) -> list[int]:
    """Plot valid adopted explorations and `#0`, connected by recorded parent-child lineage edges."""
    adopted = [
        row
        for row in observations
        if row.exploration_id != BASELINE_ID
        and row.adopted
        and row.measurement.status == "valid"
    ]
    points = {
        row.exploration_id: (row.index, row.measurement.value)
        for row in adopted
        if row.measurement.value is not None
    }
    plot_points(axis, list(points.values()), "Adopted measurement", "o", BLUE_COLOR)
    if baseline is not None and baseline_index is not None:
        root = baseline_index, baseline.value
        points[BASELINE_ID] = root
        plot_points(axis, [root], None, "s", MUTED_COLOR)

    lineage_label: str | None = "Parent links (lineage)"
    for row in adopted:
        child_index, child_value = points[row.exploration_id]
        for parent_id in row.parent_ids:
            if (parent := points.get(parent_id)) is not None:
                parent_index, parent_value = parent
                axis.plot(
                    [parent_index, child_index],
                    [parent_value, child_value],
                    color=MUTED_COLOR,
                    lw=1,
                    label=lineage_label,
                    zorder=2,
                )
                lineage_label = None
    return sorted(index for index, _ in points.values())


def draw_search(
    axis: Axes,
    observations: list[Observation],
    baseline: MeasuredBaseline | None,
    direction: str,
) -> bool:
    """Plot all numeric runs, `#0` control, and the monotonic running-best step curve."""
    valid_rows = [
        row
        for row in observations
        if row.measurement.status == "valid" and row.exploration_id != BASELINE_ID
    ]
    valid = measurement_points(valid_rows)
    reference = measurement_points(
        row for row in observations if row.measurement.status == "reference"
    )
    plot_points(axis, valid, "Valid measurement", "o", BLUE_COLOR)
    plot_points(axis, reference, "Reference only", "^", MUTED_COLOR, hollow=True)

    # Credit a `#0` control value at the observation index that actually measured it.
    eligible: dict[int, list[float]] = defaultdict(list)
    for index, value in valid:
        eligible[index].append(value)
    if baseline is not None:
        baseline_point = baseline.source.index, baseline.value
        is_control = baseline.source.exploration_id != BASELINE_ID
        plot_points(
            axis,
            [baseline_point],
            "Measured #0 control" if is_control else None,
            "s",
            MUTED_COLOR,
            hollow=is_control,
        )
        eligible[baseline.source.index].append(baseline.value)
    if eligible:
        positions = sorted(eligible)
        best: list[float] = []
        select = max if direction == "higher" else min
        for index in positions:
            values = eligible[index]
            best.append(select([best[-1], *values]) if best else select(values))
        end = observations[-1].index
        if positions[-1] != end:
            positions.append(end)
            best.append(best[-1])
        if len(positions) > 1:
            axis.step(
                positions,
                best,
                where="post",
                color=BLUE_COLOR,
                lw=1.35,
                label="Best observed so far",
                zorder=2,
            )
        label = f"Best {best[-1]:.5g}"
        candidate = next(
            (row for row in valid_rows if row.measurement.value == best[-1]), None
        )
        if (
            candidate is not None
            and (gain := improvement_percent(candidate.measurement, baseline)) is not None
        ):
            label += f" ({gain:+.3g}% vs #0)"
        axis.annotate(
            label,
            (end, best[-1]),
            xytext=(-4, 7),
            textcoords="offset points",
            ha="right",
            color=INK_COLOR,
            fontsize=9,
        )
    return bool(eligible or reference)


def draw_unscored(strip: Axes, observations: list[Observation]) -> None:
    """Render failed (`x`) and valueless reference (`^`) markers in a dedicated bottom strip."""
    strip.set_facecolor("#f9f9f9")
    strip.set_ylim(0, 1)
    strip.set_yticks([])
    strip.set_ylabel("No value", rotation=0, ha="right", va="center", color=MUTED_COLOR, fontsize=8)
    for status, marker, color, label in (
        ("failed", "x", "#dc3c3d", "Failed"),
        ("reference", "^", MUTED_COLOR, "Reference (no value)"),
    ):
        positions = [row.index for row in observations if row.measurement.status == status]
        if positions:
            strip.scatter(
                positions,
                [0.5] * len(positions),
                s=39,
                marker=marker,
                color=color,
                label=label,
            )


def measurement_points(observations: Iterable[Observation]) -> list[ChartPoint]:
    """Extract `(pool_index, numeric_value)` pairs from `observations` with non-`None` values."""
    return [
        (row.index, value)
        for row in observations
        if (value := row.measurement.value) is not None
    ]


def plot_points(
    axis: Axes,
    points: list[ChartPoint],
    label: str | None,
    marker: str,
    color: str,
    *,
    hollow: bool = False,
) -> None:
    """Scatter `points` onto `axis` when non-empty, supporting filled and hollow marker styles."""
    if points:
        axis.scatter(
            *zip(*points),
            s=42,
            marker=marker,
            facecolors=PAPER_COLOR if hollow else color,
            edgecolors=color if hollow else PAPER_COLOR,
            linewidths=1,
            label=label,
            zorder=3 if hollow else 4,
        )
