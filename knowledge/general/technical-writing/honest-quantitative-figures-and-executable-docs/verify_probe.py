# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Falsification probe for Tufte Lie Factor chart checks and executable Markdown doc verification."""

from __future__ import annotations

import argparse
import time

from chart_and_doc_audit import (
    ChartSpec,
    audit_chart_specification,
    verify_markdown_against_cli_and_schema,
)


def run_probe() -> None:
    """Expose 95x truncated-bar Lie Factor and drifted CLI flags inside Markdown docs."""
    started = time.perf_counter()

    distorted_bar = ChartSpec(
        title_states_finding=False,
        mark="bar",
        values=(95.0, 96.5),
        y_axis_min=94.0,
        y_axis_unit="%",
        has_secondary_y_axis=True,
        num_series=5,
        uses_direct_labels=False,
    )
    bad_chart = audit_chart_specification(distorted_bar)
    assert not bad_chart.is_honest_chart
    assert bad_chart.lie_factor > 90.0
    assert "truncated_nonzero_bar_baseline" in bad_chart.violations
    assert "arbitrary_scale_dual_y_axis" in bad_chart.violations

    honest_dot = ChartSpec(
        title_states_finding=True,
        mark="dot",
        values=(95.0, 96.5),
        y_axis_min=94.0,
        y_axis_unit="Accuracy (%)",
        has_secondary_y_axis=False,
        num_series=2,
        uses_direct_labels=True,
    )
    assert audit_chart_specification(honest_dot).is_honest_chart

    cli = argparse.ArgumentParser(prog="bench")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--timeout-s", type=float, default=30.0)
    allowed_keys = frozenset({"workers", "timeout_s"})

    fence = "`" * 3
    drifted_doc = (
        "Run benchmark:\n\n"
        f"{fence}bash\nbench --max-workers 8 --timeout-s 15\n{fence}\n\n"
        f'{fence}json\n{{"max_workers": 8}}\n{fence}\n'
    )
    drift_res = verify_markdown_against_cli_and_schema(
        drifted_doc,
        cli_name="bench",
        parser=cli,
        allowed_json_keys=allowed_keys,
    )
    assert not drift_res.in_sync
    assert drift_res.unknown_cli_flags == ("--max-workers",)
    assert drift_res.invalid_json_blocks == 1

    clean_doc = (
        f"{fence}bash\nbench --workers 8 --timeout-s 15\n{fence}\n\n"
        f'{fence}json\n{{"workers": 8, "timeout_s": 15.0}}\n{fence}\n'
    )
    assert verify_markdown_against_cli_and_schema(
        clean_doc,
        cli_name="bench",
        parser=cli,
        allowed_json_keys=allowed_keys,
    ).in_sync

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Chart honesty & executable-doc probe passed in {elapsed_ms:.1f} ms "
        f"(caught {bad_chart.lie_factor:.1f}x truncated-bar Lie Factor and --max-workers drift)"
    )


if __name__ == "__main__":
    run_probe()
