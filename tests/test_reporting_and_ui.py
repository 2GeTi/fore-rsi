# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Contract tests for `reporting/` outputs, charts, headless `WorkProgressApp` TUI, and `ui/web`."""

from __future__ import annotations

import json

import pytest

from forersi.reporting import format_improvement_percent
from forersi.reporting.chart_layout import localize_metric_identifier
from forersi.reporting.frontier_brief import write_frontier_brief
from forersi.reporting.task_report import write_task_report
from forersi.ui.tui.work_progress.agent_team_graph import (
    AgentTeamGraph,
    build_agent_team_snapshot,
)
from forersi.ui.tui.work_progress.app import WorkProgressApp, resolve_tui_theme_config
from forersi.ui.tui.work_progress.budget_modal import BudgetHarnessModal
from forersi.ui.tui.work_progress.exploration_graph import ExplorationGraph
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.task import Task

from .conftest import ForersiSandbox
from .test_stores_and_git_lineage import build_sample_submission

__all__ = [
    "test_headless_work_progress_app_graphs_and_live_light_theme",
    "test_reporting_markdown_frontier_brief_and_progress_charts",
    "test_width_80_budget_harness_modal_layout_and_preset_stacking",
]


def test_reporting_markdown_frontier_brief_and_progress_charts(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Render `report.md`, `frontier_brief.md`, and paired PNG/SVG milestone/search charts."""
    assert format_improvement_percent(48.0) == "+48%"
    assert localize_metric_identifier("ttft_mean", is_zh=True) == "平均首字延迟 TTFT"
    assert localize_metric_identifier("p95_itl_ms", is_zh=True) == "P95 逐字延迟 ITL"

    pool = seed_measured_pool(isolated_forersi_sandbox)
    submission = build_sample_submission("Maximize C=16 output token throughput.")
    report_path = write_task_report(
        pool,
        submission.goal,
        selecting_focuses=("explorer-2: quantized KV paging",),
    )
    brief_path = write_frontier_brief(
        pool,
        submission.goal,
        selecting_focuses=("explorer-2: quantized KV paging",),
    )

    report_text = report_path.read_text(encoding="utf-8")
    brief_text = brief_path.read_text(encoding="utf-8")
    assert "SplitKGemv" in report_text
    assert "+48%" in report_text
    assert "SplitKGemv" in brief_text
    assert "explorer-2: quantized KV paging" in brief_text

    assets_dir = pool.workspace / "report_assets"
    assert len(list(assets_dir.glob("*.png"))) >= 2
    assert len(list(assets_dir.glob("*.svg"))) >= 2


@pytest.mark.asyncio
async def test_headless_work_progress_app_graphs_and_live_light_theme(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Mount `WorkProgressApp` headlessly, render DAG and team canvases, and switch `.client-light`."""
    pool = seed_measured_pool(isolated_forersi_sandbox, "tui-headless-sess")
    session_dir = pool.workspace
    runtime_dir = session_dir / "runtime"

    raw_states = json.loads((runtime_dir / "agent_states.json").read_text(encoding="utf-8"))
    snapshot = build_agent_team_snapshot(
        raw_states,
        None,
        items=pool.list(),
        explorer_slots=None,
        watchdog_review_count=0,
    )
    assert len(snapshot.members) == 3

    app = WorkProgressApp(session_dir)
    async with app.run_test(size=(120, 36)) as pilot:
        await app.refresh_items()
        await pilot.pause()

        exploration_graph = app.query_one(ExplorationGraph)
        team_graph = app.query_one(AgentTeamGraph)
        rendered_dag = exploration_graph.canvas_surface.render().plain
        assert "#0" in rendered_dag
        assert "#1" in rendered_dag
        assert team_graph.canvas_height >= 0

        write_private_text(runtime_dir / ".client-light", "1\n")
        await app.poll_ui_controls()
        await pilot.pause()
        assert app.theme == "forersi-ansi-light"
        assert app.current_theme.dark is False

    nested_sidecar = (
        session_dir / "subworkflows" / "inner-task" / "subworkflows" / "sidecar-watchdog"
    )
    nested_sidecar.mkdir(parents=True, exist_ok=True)
    assert resolve_tui_theme_config(nested_sidecar) == (True, "forersi-ansi-light")


@pytest.mark.asyncio
async def test_width_80_budget_harness_modal_layout_and_preset_stacking(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Open `BudgetHarnessModal` inside an 80x36 viewport without clipping dialog or preset controls."""
    pool = seed_measured_pool(isolated_forersi_sandbox, "tui-budget-80")
    session_dir = pool.workspace
    Task(session_dir, auto_start_clock=False).publish_task(
        build_sample_submission("Verify 80-column budget modal layout.")
    )

    app = WorkProgressApp(session_dir)
    async with app.run_test(size=(80, 36)) as pilot:
        await app.refresh_items()
        await pilot.pause()
        await pilot.press("b")
        await pilot.pause()
        assert isinstance(app.screen, BudgetHarnessModal)
        dialog = app.screen.query_one("#budget-dialog")
        assert 0 < dialog.size.width <= 80
        preset_bar = app.screen.query_one("#preset-bar")
        assert preset_bar.has_class("-stacked")
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, BudgetHarnessModal)


def seed_measured_pool(
    sandbox: ForersiSandbox, session_name: str = "report-ui-sess"
) -> ExplorationPool:
    """Populate a deterministic 3-node `ExplorationPool` with `valid` metrics and runtime state."""
    session_dir = sandbox.output_dir / session_name
    runtime_dir = session_dir / "runtime"
    runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        runtime_dir / "workflow.json",
        json.dumps(
            {
                "session_name": session_name,
                "workflow_name": "task-default",
                "workflow_spec": "task-default",
                "state": "stopped",
                "stop_reason": "Paused for inspection.",
            }
        )
        + "\n",
    )
    write_private_text(
        runtime_dir / "agent_states.json",
        json.dumps(
            {
                "members": [
                    {
                        "workgroup": "global",
                        "agent": "coordinator",
                        "role": "Coordinator",
                        "state": "ready",
                        "model": "gpt-5.4",
                    },
                    {
                        "workgroup": "explorers",
                        "agent": "explorer-1",
                        "role": "Explorer",
                        "state": "working",
                        "step": "exploration",
                        "model": "gpt-5.4",
                    },
                    {
                        "workgroup": "experimenters",
                        "agent": "experimenter-1",
                        "role": "Experimenter",
                        "state": "sleeping",
                        "model": "gpt-5.4",
                    },
                ]
            }
        )
        + "\n",
    )

    pool = ExplorationPool(session_dir)
    pool.add(
        ExplorationItem(
            name="BaselineKernel",
            description="Unmodified baseline",
            status="mature",
            adopted_conditions=["c16"],
            measured_at_seconds=10.0,
            evaluation_step=1,
            measurements=[
                ExperimentMetricResult(
                    condition="c16",
                    metric="output_token_throughput",
                    value=100.0,
                    unit="tok/s",
                    direction="higher",
                    status="valid",
                    evidence="artifacts/base.json",
                )
            ],
        ),
        task_revision_number=1,
    )
    pool.add(
        ExplorationItem(
            name="SplitKGemv",
            description="Streaming split-K GEMV fastpath",
            parent_exploration_ids=["0"],
            status="mature",
            adopted_conditions=["c16"],
            measured_at_seconds=120.0,
            evaluation_step=2,
            explorer_name="explorer-1",
            measurements=[
                ExperimentMetricResult(
                    condition="c16",
                    metric="output_token_throughput",
                    value=148.0,
                    unit="tok/s",
                    direction="higher",
                    status="valid",
                    evidence="artifacts/splitk.json",
                )
            ],
        ),
        task_revision_number=1,
    )
    pool.add(
        ExplorationItem(
            name="ActivePrefillDrain",
            description="Short-decode drain under long prefill",
            parent_exploration_ids=["1"],
            status="exploring",
            explorer_name="explorer-1",
        ),
        task_revision_number=1,
    )
    return pool
