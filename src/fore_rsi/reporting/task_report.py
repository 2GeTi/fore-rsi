# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Atomic Markdown, CSV, and progress-chart publication for session `report.md` snapshots."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from fore_rsi.utils.paths import write_private_text
from fore_rsi.utils.prompt_renderer import render_prompt
from fore_rsi.workflow_runtimes.exploration_pool import (
    PROGRESS_FILENAME,
    ExplorationItem,
    ExplorationPool,
)

from . import (
    BASELINE_ID,
    ComparisonKey,
    Observation,
    comparison_baseline,
    group_measurements,
    improvement_percent,
)
from .progress_charts import render_progress_charts

__all__ = ["write_task_report"]

REPORT_TEMPLATE = Path(__file__).with_name("templates") / "task_report.md.j2"
FIGURES_DIRECTORY = Path("figures", "progress")


def write_task_report(
    pool: ExplorationPool,
    goal: str,
    *,
    outcome: str | None = None,
) -> Path:
    """Render `report.md`, companion CSVs, and PNG charts from one `pool` snapshot.

    Called serialized by `DefaultWorkflow` whenever exploration state, measurements, or task
    completion changes. Returns the published `report.md` path.

    Atomic staging & publication flow:
        pool.list() --> group_measurements(items)
            --> [groups non-empty] open TemporaryDirectory inside `figures/progress/`
                --> render_comparisons(): write `*-milestones.png`, `*-search.png`, and `*.csv`
            --> render Jinja template `task_report.md.j2` in memory
            --> os.replace() every staged PNG/CSV into `figures/progress/` (same filesystem)
            --> write_private_text(`report.md`) AFTER figures are in place
    """
    directory = pool.directory.parent
    report_path = directory / "report.md"
    items = pool.list()
    baseline_index, groups = group_measurements(items)
    explorations = []
    for item in items:
        exploration_id = item.exploration_id
        assert exploration_id is not None  # Pool snapshots only expose registered items.
        location = pool.item_directory(exploration_id, item.name).relative_to(directory)
        progress_url = quote((location / PROGRESS_FILENAME).as_posix())
        explorations.append(
            {
                "id": exploration_id,
                "progress_url": progress_url,
                "name": item.name,
                "record_url": quote((location / item.exploration_record_path).as_posix()),
                "status": item.status.replace("_", " "),
                "branch_stop_reason": item.branch_stop_reason,
                "cleanup_pending": item.cleanup_pending,
                "experiment": experiment_outcome(item),
                "analysis": item.analysis_summary,
                "adopted_conditions": item.adopted_conditions,
                "is_baseline": exploration_id == BASELINE_ID,
            }
        )

    figure_directory = directory / FIGURES_DIRECTORY
    if groups:
        figure_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Stage temporary assets inside `figure_directory` so `Path.replace` stays on one filesystem
    # and never leaves partial files or broken Markdown image links if rendering fails.
    with (
        TemporaryDirectory(prefix=".task-report-", dir=figure_directory)
        if groups
        else nullcontext()
    ) as temporary:
        staging = Path(temporary) if temporary is not None else None
        comparisons = (
            render_comparisons(staging, groups, baseline_index) if staging is not None else []
        )
        contents = render_prompt(
            REPORT_TEMPLATE,
            {
                "goal": goal.strip(),
                "outcome": outcome,
                "explorations": explorations,
                "comparisons": comparisons,
                "markdown_cell": escape_markdown_cell,
            },
        )
        active_files: set[str] = set()
        if staging is not None:
            for asset in staging.iterdir():
                active_files.add(asset.name)
                asset.replace(figure_directory / asset.name)
        write_private_text(report_path, contents.rstrip() + "\n")
        if figure_directory.is_dir():
            for existing in figure_directory.glob("task-report-*"):
                if existing.is_file() and existing.name not in active_files:
                    existing.unlink(missing_ok=True)
    return report_path


def render_comparisons(
    staging: Path,
    groups: dict[ComparisonKey, list[Observation]],
    baseline_index: int | None,
) -> list[dict[str, object]]:
    """Generate milestone/search PNGs, CSV exports, and template context dicts into `staging`.

    Called by `write_task_report()` for sorted `ComparisonKey` groups. Disambiguates slug
    collisions deterministically (`--2`, `--3`, ...) in sorted key order.
    """
    sections: list[dict[str, object]] = []
    slugs: Counter[str] = Counter()
    for key, observations in sorted(groups.items()):
        condition, metric, unit, direction = key
        objective = "Higher is better" if direction == "higher" else "Lower is better"
        title = f"{condition} · {metric} ({unit})"
        slug = re.sub(r"[^a-z0-9]+", "-", "-".join(key).lower()).strip("-")[:80].rstrip("-")
        slugs[slug] += 1
        suffix = f"--{slugs[slug]}" if slugs[slug] > 1 else ""
        stem = f"task-report-{slug}{suffix}"
        baseline = comparison_baseline(observations, baseline_index)
        baseline_source = baseline.source.exploration_id if baseline is not None else None
        baseline_value = baseline.value if baseline is not None else None
        milestones, search = render_progress_charts(
            staging,
            stem,
            f"{title} · {objective}",
            direction,
            observations,
            baseline_index,
            baseline,
        )

        results = {}
        data = staging / f"{stem}.csv"
        with data.open("w", encoding="utf-8", newline="") as stream:
            table = csv.writer(stream)
            table.writerow(
                (
                    "Exploration",
                    f"Value ({unit})",
                    "Status",
                    "Evidence",
                    "Adopted",
                    f"Measured parent controls ({unit}; JSON)",
                    f"Baseline #0 ({unit})",
                    "Baseline #0 reported by",
                    "Gain vs #0 (%)",
                )
            )
            for row in observations:
                measurement = row.measurement
                improvement = (
                    None
                    if row.exploration_id == BASELINE_ID
                    else improvement_percent(measurement, baseline)
                )
                results[row.exploration_id] = {
                    "measurement": measurement,
                    "improvement": improvement,
                }
                controls = [
                    {
                        "exploration_id": parent.exploration_id,
                        "value": parent.value,
                        "evidence": parent.evidence,
                    }
                    for parent in measurement.parents
                ]
                table.writerow(
                    (
                        f"#{row.exploration_id}",
                        measurement.value,
                        measurement.status,
                        measurement.evidence,
                        row.adopted,
                        json.dumps(controls, ensure_ascii=False) if controls else None,
                        baseline_value,
                        f"#{baseline_source}" if baseline_source is not None else None,
                        improvement,
                    )
                )
        sections.append(
            {
                "title": title,
                "objective": objective,
                "direction": direction,
                "baseline": baseline_value,
                "baseline_source": baseline_source,
                "results": results,
                "milestones_url": (FIGURES_DIRECTORY / milestones).as_posix(),
                "search_url": (FIGURES_DIRECTORY / search).as_posix(),
                "data_url": (FIGURES_DIRECTORY / data.name).as_posix(),
            }
        )
    return sections


def experiment_outcome(item: ExplorationItem) -> str:
    """Return the concise experiment-column label for `item` in `report.md`'s summary table."""
    if item.experiment_summary:
        return item.experiment_summary
    if item.measurements:
        return "See measurements"
    if item.experiment_result:
        return "See exploration record"
    return "Not measured"


def escape_markdown_cell(text: str) -> str:
    """Collapse whitespace and backslash-escape Markdown table/link punctuation in `text`."""
    return re.sub(r"([\\`*_\[\]<>|])", r"\\\1", " ".join(text.split()))
