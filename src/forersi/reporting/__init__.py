# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Shared baseline comparison re-exports and Markdown cell formatting for reports and UI views."""

from __future__ import annotations

from forersi.workflow_runtimes.metric_comparisons import (
    BASELINE_ID,
    ComparisonKey,
    MeasuredBaseline,
    Observation,
    comparable_groups,
    comparison_baseline,
    comparison_key,
    compute_ancestors_map,
    format_improvement_percent,
    group_measurements,
    improvement_percent,
    relative_improvement_percent,
)

__all__ = [
    "BASELINE_ID",
    "ComparisonKey",
    "MeasuredBaseline",
    "Observation",
    "compact_report_cell",
    "comparable_groups",
    "comparison_baseline",
    "comparison_key",
    "compute_ancestors_map",
    "format_improvement_percent",
    "group_measurements",
    "improvement_percent",
    "relative_improvement_percent",
]


def compact_report_cell(text: str, *, max_chars: int = 220) -> str:
    """Collapse whitespace and cap overview cells or brief lines cleanly at `max_chars`."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    cut = collapsed[: max(1, max_chars - 1)].rstrip()
    for sep in ("；", "。", "，", "; ", ". ", ", ", " "):
        idx = cut.rfind(sep)
        if idx >= max_chars * 2 // 3:
            cut = cut[: idx + (1 if sep in {"；", "。"} else 0)].rstrip(" ,;，；")
            break
    return f"{cut}…"
