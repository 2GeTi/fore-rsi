# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Isolated single-threaded Matplotlib Agg subprocess worker for `report_assets/` chart rendering.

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


def _configure_worker_runtime_env() -> None:
    """Disable Linux NumPy `MADV_HUGEPAGE` compaction stalls and keep BLAS single-threaded."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")


def _write_worker_result(
    result_path: Path,
    *,
    staging: Path,
    rendered: dict[str, dict[str, object]],
    series_updates: dict[str, str],
) -> None:
    """Atomically flush completed group outputs and digests so partial progress survives timeout."""
    from .chart_cache import read_disk_chart_manifest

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


def main(argv: list[str] | None = None) -> int:
    """Render dirty metric-group PNG/SVG charts into `staging` and write digest metadata JSON.

    Subprocess lifecycle:
        configure single-threaded/no-THP env --> force `matplotlib.use("Agg")`
            --> load pickled `(staging, cache_directory, tasks)` payload
            --> render each dirty group sequentially and flush incremental result JSON
            --> exit 0
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        sys.stderr.write(
            "usage: python -m forersi.reporting.chart_worker <request.pkl> <result.json>\n"
        )
        return 2

    _configure_worker_runtime_env()
    import matplotlib

    matplotlib.use("Agg", force=True)

    from .chart_cache import series_manifest_key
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
    if not tasks:
        _write_worker_result(
            result_path,
            staging=staging,
            rendered=rendered,
            series_updates=series_updates,
        )
        return 0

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
        # Stage: persist incremental progress after each group so a late timeout never wastes
        # already-rendered charts.
        _write_worker_result(
            result_path,
            staging=staging,
            rendered=rendered,
            series_updates=series_updates,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
