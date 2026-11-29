# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Publish a session-local task report from the exploration pool's current snapshot."""

from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from fore_rsi.utils.paths import write_private_text
from fore_rsi.utils.prompt_renderer import render_prompt
from fore_rsi.workflow_runtimes.experiment_report import ExperimentMetricResult
from fore_rsi.workflow_runtimes.exploration_pool import (
    PROGRESS_FILENAME,
    ExplorationItem,
    ExplorationPool,
)

from .progress_charts import BASELINE_ID, Observation, render_progress_charts

_TEMPLATE = Path(__file__).with_name("templates") / "task_report.md.j2"
_FIGURES_DIRECTORY = Path("figures", "progress")

type ComparisonKey = tuple[str, str, str, str]


def write_task_report(pool: ExplorationPool, goal: str, *, outcome: str | None = None) -> Path:
    """Refresh the workflow's report from one pool snapshot and return its path.

    The workflow serializes calls. Stage complete figures and render the report
    before replacing any files, then publish the Markdown after its images.
    """
    directory = pool.directory.parent
    report_path = directory / "report.md"
    explorations = []
    baseline_index = None
    groups: dict[ComparisonKey, list[Observation]] = defaultdict(list)
    for index, item in enumerate(pool.list()):
        exploration_id = item.exploration_id
        assert exploration_id is not None  # The pool registers IDs before publication.
        location = pool.item_directory(exploration_id, item.name).relative_to(directory)
        progress_url = quote((location / PROGRESS_FILENAME).as_posix())
        is_baseline = exploration_id == BASELINE_ID
        if is_baseline:
            baseline_index = index
        explorations.append({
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
            "is_baseline": is_baseline,
        })
        for measurement in item.measurements:
            key = measurement.condition, measurement.metric, measurement.unit, measurement.direction
            groups[key].append(Observation(exploration_id, index, measurement, measurement.condition in item.adopted_conditions))

    figure_directory = directory / _FIGURES_DIRECTORY
    if groups:
        figure_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Stage beside the final images so each replacement stays on the same filesystem.
    with (TemporaryDirectory(prefix=".task-report-", dir=figure_directory) if groups else nullcontext()) as temporary:
        staging = Path(temporary) if temporary is not None else None
        comparisons = render_comparisons(staging, groups, baseline_index) if staging is not None else []
        contents = render_prompt(_TEMPLATE, {
            "goal": goal.strip(), "outcome": outcome, "explorations": explorations,
            "comparisons": comparisons, "markdown_cell": escape_markdown_cell,
        })
        if staging is not None:
            for image in staging.iterdir():
                image.replace(figure_directory / image.name)
        write_private_text(report_path, contents.rstrip() + "\n")
    return report_path


def experiment_outcome(item: ExplorationItem) -> str:
    """Distinguish an unmeasured exploration from a qualitative or measured outcome."""
    if item.experiment_summary:
        return item.experiment_summary
    if item.measurements:
        return "See measurements"
    if item.experiment_result:
        return "See exploration record"
    return "Not measured"


def escape_markdown_cell(text: str) -> str:
    """Keep free-form report labels and summaries literal inside tables and links."""
    return re.sub(r"([\\`*_\[\]<>|])", r"\\\1", " ".join(text.split()))


def comparison_baseline(observations: list[Observation]) -> float | None:
    """Choose one measured baseline for the whole column, preferring the baseline's own valid result."""
    for row in observations:
        if row.exploration_id == BASELINE_ID and row.measurement.status == "valid":
            return row.measurement.value
    # The seed normally prepares code without running it. A later experiment can measure
    # that exact configuration as its control. Keep the first such run in pool order.
    for row in observations:
        parent = row.measurement.parent
        if parent is not None and parent.exploration_id == BASELINE_ID:
            return parent.value
    return None


def improvement_percent(result: ExperimentMetricResult, baseline: float | None) -> float | None:
    """Return a valid candidate's relative gain; a positive sign means better for either metric direction."""
    if result.status != "valid" or baseline is None or baseline == 0:
        return None
    assert result.value is not None
    change = result.value - baseline if result.direction == "higher" else baseline - result.value
    return change / abs(baseline) * 100


def render_comparisons(
    staging: Path,
    groups: dict[ComparisonKey, list[Observation]],
    baseline_index: int | None,
) -> list[dict[str, object]]:
    """Build each measurement column and its companion figures and CSV from the same observations."""
    sections = []
    slugs: Counter[str] = Counter()
    for key, observations in sorted(groups.items()):
        condition, metric, unit, direction = key
        objective = "Higher is better" if direction == "higher" else "Lower is better"
        title = f"{condition} · {metric} ({unit})"
        # These are display filenames, not comparison identities. Resolve collisions in key order.
        slug = re.sub(r"[^a-z0-9]+", "-", "-".join(key).lower()).strip("-")[:80].rstrip("-")
        slugs[slug] += 1
        suffix = f"--{slugs[slug]}" if slugs[slug] > 1 else ""
        stem = f"task-report-{slug}{suffix}"
        milestones, search = render_progress_charts(
            staging, stem, f"{title} · {objective}", direction, observations, baseline_index,
        )
        baseline = comparison_baseline(observations)
        results = {}
        data = staging / f"{stem}.csv"
        with data.open("w", encoding="utf-8", newline="") as stream:
            table = csv.writer(stream)
            table.writerow(("Exploration", f"Value ({unit})", "Status", "Adopted", "Measured parent", f"Parent value ({unit})",
                            f"Baseline ({unit})", "Improvement vs baseline (%)"))
            for row in observations:
                measurement = row.measurement
                parent = measurement.parent
                improvement = None if row.exploration_id == BASELINE_ID else improvement_percent(measurement, baseline)
                results[row.exploration_id] = {"measurement": measurement, "improvement": improvement}
                table.writerow((f"#{row.exploration_id}", measurement.value, measurement.status, row.adopted,
                                f"#{parent.exploration_id}" if parent else None, parent.value if parent else None,
                                baseline, improvement))
        sections.append({
            "title": title,
            "objective": objective,
            "direction": direction,
            "baseline": baseline,
            "results": results,
            "milestones_url": (_FIGURES_DIRECTORY / milestones).as_posix(),
            "search_url": (_FIGURES_DIRECTORY / search).as_posix(),
            "data_url": (_FIGURES_DIRECTORY / data.name).as_posix(),
        })
    return sections
