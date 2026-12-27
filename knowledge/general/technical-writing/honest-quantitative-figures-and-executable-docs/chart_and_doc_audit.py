# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Audit quantitative chart specifications for perceptual honesty and verify executable doc blocks.

Verification flow:
    ChartSpec           --> audit_chart_specification (Tufte Lie Factor, 0-bar rule, no dual-Y)
    Markdown + argparse --> verify_markdown_against_cli_and_schema (catches stale flags & bad JSON)
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ChartAuditVerdict",
    "ChartSpec",
    "DocSyncVerdict",
    "audit_chart_specification",
    "compute_bar_lie_factor",
    "verify_markdown_against_cli_and_schema",
]

ChartMark = Literal["bar", "dot", "line", "scatter", "ecdf", "pie_3d"]


@dataclass(frozen=True, slots=True)
class ChartSpec:
    """Declarative specification of a quantitative figure audited prior to rendering."""

    title_states_finding: bool
    mark: ChartMark
    values: tuple[float, ...]
    y_axis_min: float
    y_axis_unit: str
    has_secondary_y_axis: bool = False
    num_series: int = 1
    uses_direct_labels: bool = True
    shows_uncertainty_intervals: bool = True


@dataclass(frozen=True, slots=True)
class ChartAuditVerdict:
    """Perceptual integrity diagnosis and Tufte Lie Factor for a `ChartSpec`."""

    lie_factor: float
    violations: tuple[str, ...]

    @property
    def is_honest_chart(self) -> bool:
        """Return `True` when Lie Factor is ~1.0 and zero perceptual anti-patterns exist."""
        return len(self.violations) == 0 and 0.95 <= self.lie_factor <= 1.05


@dataclass(frozen=True, slots=True)
class DocSyncVerdict:
    """Result of validating fenced `bash` CLI flags and `json` configs inside Markdown."""

    unknown_cli_flags: tuple[str, ...]
    invalid_json_blocks: int

    @property
    def in_sync(self) -> bool:
        return not self.unknown_cli_flags and self.invalid_json_blocks == 0


def compute_bar_lie_factor(v_base: float, v_cand: float, *, axis_baseline: float) -> float:
    """Compute Tufte's Lie Factor for two positive bar values drawn above `axis_baseline`."""
    if v_base <= 0.0 or v_cand <= 0.0 or axis_baseline >= min(v_base, v_cand):
        raise ValueError("Require positive values strictly above axis_baseline.")
    data_rel_change = abs(v_cand - v_base) / v_base
    if data_rel_change <= 1e-12:
        return 1.0
    visual_rel_change = abs((v_cand - axis_baseline) - (v_base - axis_baseline)) / (
        v_base - axis_baseline
    )
    return visual_rel_change / data_rel_change


def audit_chart_specification(spec: ChartSpec) -> ChartAuditVerdict:
    """Check a figure specification against Cleveland-McGill and Tufte perceptual invariants.

    Flags truncated non-zero bar baselines, dual independent Y-axes, 3D pie marks, missing
    axis units, and multi-series detached legends lacking direct labels.
    """
    issues: list[str] = []
    lie = 1.0

    if not spec.y_axis_unit.strip():
        issues.append("missing_axis_unit")
    if spec.mark == "pie_3d":
        issues.append("low_accuracy_3d_or_angle_encoding")
    if spec.has_secondary_y_axis:
        issues.append("arbitrary_scale_dual_y_axis")
    if spec.num_series >= 3 and not spec.uses_direct_labels:
        issues.append("detached_color_legend_shuttle")

    if spec.mark == "bar" and abs(spec.y_axis_min) > 1e-9:
        issues.append("truncated_nonzero_bar_baseline")
        if len(spec.values) >= 2 and spec.y_axis_min < min(spec.values):
            ordered = sorted(spec.values)
            lie = compute_bar_lie_factor(
                ordered[0],
                ordered[-1],
                axis_baseline=spec.y_axis_min,
            )

    return ChartAuditVerdict(lie_factor=lie, violations=tuple(issues))


def verify_markdown_against_cli_and_schema(
    markdown_text: str,
    *,
    cli_name: str,
    parser: argparse.ArgumentParser,
    allowed_json_keys: frozenset[str],
) -> DocSyncVerdict:
    """Verify every fenced `bash` CLI command and `json` snippet in `markdown_text`."""
    valid_flags = {
        opt for action in parser._actions for opt in action.option_strings if opt.startswith("--")
    }
    unknown_flags: list[str] = []
    bad_json = 0

    fence = "`" * 3
    pattern = rf"{fence}(bash|json)\n(.*?){fence}"
    for lang, block in re.findall(pattern, markdown_text, flags=re.S):
        if lang == "bash":
            for raw_line in block.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                tokens = shlex.split(line)
                if not tokens or tokens[0] != cli_name:
                    continue
                for tok in tokens[1:]:
                    if tok.startswith("--"):
                        flag = tok.split("=", 1)[0]
                        if flag not in valid_flags:
                            unknown_flags.append(flag)
        elif lang == "json":
            try:
                parsed = json.loads(block)
                if not isinstance(parsed, Mapping) or not set(parsed.keys()) <= allowed_json_keys:
                    bad_json += 1
            except json.JSONDecodeError:
                bad_json += 1

    return DocSyncVerdict(
        unknown_cli_flags=tuple(sorted(set(unknown_flags))),
        invalid_json_blocks=bad_json,
    )
