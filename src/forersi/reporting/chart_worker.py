# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Isolated low-priority Matplotlib Agg subprocess worker for `report_assets/` chart rendering.

Invoked by `reporting.task_report.render_comparisons` via
`python -m forersi.reporting.chart_worker <request.pkl> <result.json>` so heavy Matplotlib Agg
rasterization and FreeType text layout never hold the latency-sensitive host process GIL or retain
native C-extension memory in the workflow host.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from forersi.utils.paths import write_private_text

from . import MeasuredBaseline, Observation
from .chart_layout import ChartSessionMeta

__all__ = [
    "ChartWorkerTask",
    "main",
]


@dataclass(frozen=True, slots=True)
class ChartWorkerTask:
    """One dirty metric-group chart rendering request executed inside the isolated worker."""

    stem: str
    chart_title: str
    direction: str
    observations: tuple[Observation, ...]
    baseline_index: int | None
    baseline: MeasuredBaseline | None
    meta: ChartSessionMeta
    include_alternate_axes: bool
    series_digest: str


def _lower_process_priority() -> None:
    """Lower CPU scheduling priority so background chart rendering never starves interactive loops."""
    if sys.platform != "win32":
        with suppress(OSError):
            os.nice(5)
        return
    with suppress(ImportError, OSError):
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def main(argv: list[str] | None = None) -> int:
    """Render dirty metric-group PNG/SVG charts into `staging` and write digest metadata JSON.

    Subprocess lifecycle:
        lower CPU priority --> force `matplotlib.use("Agg")`
            --> load pickled `(staging, cache_directory, tasks)` payload
            --> render each dirty group sequentially (no thread-pool lock contention)
            --> write JSON result mapping with filenames + exact/series digests --> exit 0
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        sys.stderr.write(
            "usage: python -m forersi.reporting.chart_worker <request.pkl> <result.json>\n"
        )
        return 2

    _lower_process_priority()
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib

    matplotlib.use("Agg", force=True)

    from .chart_cache import read_disk_chart_manifest, series_manifest_key
    from .progress_charts import render_alternate_axis_charts, render_progress_charts

    request_path = Path(args[0])
    result_path = Path(args[1])
    with request_path.open("rb") as handle:
        payload = pickle.load(handle)

    staging = Path(payload["staging"])
    cache_raw = payload.get("cache_directory")
    cache_directory = Path(cache_raw) if cache_raw is not None else None
    tasks: list[ChartWorkerTask] = list(payload["tasks"])

    rendered: dict[str, dict[str, object]] = {}
    series_updates: dict[str, str] = {}
    for task in tasks:
        obs_list = list(task.observations)
        milestones, search = render_progress_charts(
            staging,
            task.stem,
            task.chart_title,
            task.direction,
            obs_list,
            task.baseline_index,
            task.baseline,
            meta=task.meta,
            cache_directory=cache_directory,
        )
        series_updates[series_manifest_key(milestones)] = task.series_digest
        series_updates[series_manifest_key(search)] = task.series_digest

        alt_pair: tuple[str, str] | None = None
        if task.include_alternate_axes:
            alt_pair = render_alternate_axis_charts(
                staging,
                task.stem,
                task.chart_title,
                task.direction,
                obs_list,
                task.baseline_index,
                task.baseline,
                meta=task.meta,
                cache_directory=cache_directory,
            )
            if alt_pair is not None:
                series_updates[series_manifest_key(alt_pair[0])] = task.series_digest
                series_updates[series_manifest_key(alt_pair[1])] = task.series_digest

        rendered[task.stem] = {
            "milestones": milestones,
            "search": search,
            "alt": list(alt_pair) if alt_pair is not None else None,
        }

    staging_digests = read_disk_chart_manifest(staging)
    staging_digests.update(series_updates)
    write_private_text(
        result_path,
        json.dumps(
            {
                "rendered": rendered,
                "digests": staging_digests,
            },
            sort_keys=True,
        )
        + "\n",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
