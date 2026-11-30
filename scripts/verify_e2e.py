# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single end-to-end verifier for packaged ForeRSI distributions (zero LLM API calls).

Re-executes inside a short-path disposable OS sandbox (`HOME`/`XDG_*`/`LOCALAPPDATA`) before
importing `fore_rsi` so session locks, SQLite indices, and `fore-rsi-terminal` daemons never
touch host state, then exercises one complete ForeRSI session lifecycle from CLI to teardown.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path
from typing import ClassVar

SANDBOX_SENTINEL = "FORE_RSI_E2E_SANDBOX"


def main(argv: list[str] | None = None) -> int:
    """Enter an isolated OS state sandbox and run the end-to-end session verification flow.

    Execution flow:
        SANDBOX_SENTINEL unset --> create short-path temp sandbox --> isolate env --> re-exec
        inside sandbox         --> verify CLI/package provenance & runtime entry points
                               --> start `fore-rsi-terminal` & prepare `Work progress` pane
                               --> run `WorkflowRunner` + `ToolMcpHost`/`tool_stdio.py` MCP
                                   + `ExplorationPool` + `WatchdogReports` + `report.md`/charts
                               --> mount headless `WorkProgressApp` TUI & verify DAG rendering
                               --> run `fore-rsi list` -> `fore-rsi stop` -> `fore-rsi delete`
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expect-version",
        help="Require `fore-rsi --version` to match this exact version string.",
    )
    args = parser.parse_args(argv)

    if os.environ.get(SANDBOX_SENTINEL) != "1":
        return run_in_isolated_sandbox(sys.argv[1:] if argv is None else argv)

    root = Path.cwd()
    try:
        asyncio.run(verify_end_to_end(root / "cache", expect_version=args.expect_version))
    except BaseException:
        dump_failure_logs(root)
        raise
    print("ForeRSI end-to-end verification passed.")
    return 0


async def verify_end_to_end(cache_dir: Path, *, expect_version: str | None) -> None:
    """Exercise packaged CLI, terminal workspace, MCP bridge, SQLite pool, report, TUI, and cleanup."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.server.mcpserver.exceptions import ToolError
    from textual.widgets import Static

    import fore_rsi
    from fore_rsi import (
        BaseWorkflow,
        WorkflowConfig,
        WorkflowState,
        register_agent_tool,
    )
    from fore_rsi.agent_runtimes import AGENT_ENTRY_POINTS, get_agent_runtime_class
    from fore_rsi.agent_runtimes.tool_mcp import create_tool_mcp
    from fore_rsi.reporting.task_report import write_task_report
    from fore_rsi.rsi_workflows import load_workflow_class
    from fore_rsi.sessions.manager import bind_session_storage, read_session_bindings
    from fore_rsi.ui.tui.tui_runner import TuiRunner
    from fore_rsi.ui.tui.work_progress.app import WorkProgressApp
    from fore_rsi.ui.tui.work_progress.exploration_graph import ExplorationGraph
    from fore_rsi.utils.paths import write_private_text
    from fore_rsi.utils.terminal import run_terminal, terminal_executable
    from fore_rsi.workflow_runtimes import (
        ExperimentMetricResult,
        ExperimentReport,
        ExplorationItem,
        ExplorationPool,
        Task,
        WatchdogReports,
        WorkflowRunner,
    )
    from fore_rsi.workflow_runtimes.experiment_report import ParentMetricValue
    from fore_rsi.workflow_runtimes.task import (
        AgentTeam,
        ExperimentResources,
        Resource,
        TaskConstraints,
        TaskSubmission,
    )

    # 1. Verify CLI entry point, version provenance, DefaultWorkflow, and all runtime adapters.
    dist_version = distribution("fore-rsi").version
    version_proc = run_cli(["--version"])
    reported_version = version_proc.stdout.strip().removeprefix("fore-rsi ").strip()
    if version_proc.returncode != 0 or reported_version != dist_version:
        raise AssertionError(f"`fore-rsi --version` mismatch: {version_proc.stdout!r} vs {dist_version!r}")
    if expect_version is not None and reported_version != expect_version:
        raise AssertionError(f"Expected version {expect_version!r}, got {reported_version!r}")
    if run_cli(["list", "--task", "nonexistent.md"]).returncode != 2:
        raise AssertionError("Expected exit status 2 on conflicting CLI arguments.")

    if load_workflow_class("default") is not fore_rsi.DefaultWorkflow:
        raise AssertionError("Failed to resolve built-in `DefaultWorkflow`.")
    for harness_name in AGENT_ENTRY_POINTS:
        get_agent_runtime_class(harness_name)

    # 2. Start a real detached `fore-rsi-terminal` workspace and mount `Work progress`.
    session_name = "e2e-session"
    cache_dir.mkdir(parents=True, exist_ok=True)
    terminal = TuiRunner(session_name)

    async def record_candidate_report(
        exploration_id: str,
        value: float,
        evidence_relpath: str,
        *,
        pool: ExplorationPool,
        baseline_evidence: str,
    ) -> dict[str, object]:
        """Validate measurement evidence and commit candidate results to `ExplorationPool`."""
        item = pool.get(exploration_id)
        item_dir = pool.item_directory(exploration_id, item.name)
        metric = ExperimentMetricResult(
            condition="agentx-256k-c16",
            metric="output throughput",
            unit="tok/s",
            direction="higher",
            status="valid",
            value=value,
            evidence=evidence_relpath,
            parents=[ParentMetricValue(exploration_id="0", value=1000.0, evidence=baseline_evidence)],
        )
        report = ExperimentReport(
            text=f"Measured {value} tok/s.",
            summary=f"{value} tok/s",
            resources_released=True,
            measurements=[metric],
        )
        try:
            report.validate_measurements(
                {"0"},
                local_roots=(pool.directory.parent,),
                relative_base=item_dir,
            )
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        pool.update(
            exploration_id,
            status="mature",
            experiment_summary=report.summary,
            measurements=report.measurements,
            analysis_summary="Adopted kernel fusion (+25% output throughput).",
            adopted_conditions=["agentx-256k-c16"],
            record_entry="\n## Conclusion\nAdopted after verified speedup.\n",
        )
        return {"exploration_id": exploration_id, "gain_verified": True}

    class EndToEndWorkflow(BaseWorkflow):
        """Deterministic workflow exercising `ToolMcpHost`, `tool_stdio.py`, `ExplorationPool`, and reports."""

        workflow_name = "e2e-contract"
        agent_roles: ClassVar[dict[str, type]] = {}

        async def run_workflow(self, workspace_id: str) -> None:
            task = Task(self.session_directory)
            revision = task.publish_task(
                TaskSubmission(
                    goal="Maximize single-node output throughput under 256K context.",
                    constraints=TaskConstraints(
                        common_constraints={"accuracy": "preserve baseline"},
                        resources=Resource(
                            deployment_resources={"gpu": "1xA100"},
                            experiment_resources=ExperimentResources(units={"gpu0": "A100-80GB"}),
                        ),
                        stop_conditions=["Throughput >= 1200 tok/s"],
                        time_budget=300.0,
                    ),
                    agent_team=AgentTeam(roles={}, watchdog_interval_seconds=None, team_comments=[]),
                    environment_variables={},
                    task_comments=[],
                )
            )
            pool = ExplorationPool(self.session_directory)
            pool.set_explorer_slots(1, 2)

            baseline_id = pool.add(
                ExplorationItem(
                    name="Baseline",
                    description="Initial reference throughput",
                    status="mature",
                    measurements=[
                        ExperimentMetricResult(
                            condition="agentx-256k-c16",
                            metric="output throughput",
                            unit="tok/s",
                            direction="higher",
                            status="valid",
                            value=1000.0,
                            evidence="artifacts/baseline.json",
                        )
                    ],
                ),
                task_revision_number=1,
            )
            baseline_file = pool.item_directory(baseline_id, "Baseline") / "artifacts" / "baseline.json"
            write_private_text(baseline_file, '{"output_throughput": 1000.0}\n')

            candidate_id = pool.add(
                ExplorationItem(
                    name="Fused QKV Rope",
                    description="Fuse QKV projection and RoPE kernel",
                    parent_exploration_ids=[baseline_id],
                    status="pending_confirmation",
                ),
                task_revision_number=1,
            )
            pool.update(candidate_id, status="exploring")
            pool.update(candidate_id, status="experimenting")

            # Exercise the real `ToolMcpHost` <-> `libexec/fore-rsi/tool_stdio.py` subprocess path.
            mcp_server = create_tool_mcp(
                (register_agent_tool(record_candidate_report, pool=pool, baseline_evidence=str(baseline_file)),)
            )
            address_file = self.session_directory / "e2e-agent.mcp-url"
            await self.tool_mcp_host.publish(mcp_server, address_file=address_file)
            try:
                stdio_script = terminal_executable().parent / "tool_stdio.py"
                params = StdioServerParameters(
                    command=sys.executable,
                    args=["-I", "-S", str(stdio_script), str(address_file)],
                )
                async with (
                    stdio_client(params) as (read_stream, write_stream),
                    ClientSession(read_stream, write_stream) as client,
                ):
                    await client.initialize()

                    # Missing evidence must fail over MCP without mutating SQLite/Markdown state.
                    rejected = await client.call_tool(
                        "record_candidate_report",
                        {
                            "exploration_id": candidate_id,
                            "value": 1250.0,
                            "evidence_relpath": "artifacts/missing.json",
                        },
                    )
                    if not rejected.is_error or pool.get(candidate_id).status != "experimenting":
                        raise AssertionError("Invalid MCP report did not roll back cleanly.")

                    candidate_dir = pool.item_directory(candidate_id, "Fused QKV Rope")
                    write_private_text(
                        candidate_dir / "artifacts" / "metrics.json",
                        '{"output_throughput": 1250.0}\n',
                    )
                    accepted = await client.call_tool(
                        "record_candidate_report",
                        {
                            "exploration_id": candidate_id,
                            "value": 1250.0,
                            "evidence_relpath": "artifacts/metrics.json",
                        },
                    )
                    if accepted.is_error:
                        raise AssertionError(f"Valid MCP submission failed: {accepted.content}")
            finally:
                await self.tool_mcp_host.unpublish(mcp_server)

            watchdog = WatchdogReports(self.session_directory)
            review_dir = watchdog.start_review("watchdog-1", 1)
            review_path = review_dir / "review.md"
            write_private_text(review_path, "# Watchdog Review #1\n\nAll branches healthy.\n")
            watchdog.publish(review_path, review_dir)

            if not task.confirm_stop_condition(
                revision, "Throughput >= 1200 tok/s", "1250.0 tok/s in exploration #1"
            ):
                raise AssertionError("Failed to confirm task stop condition.")
            write_task_report(pool, "Maximize single-node output throughput under 256K context.")

    try:
        await terminal.start_server()
        bind_session_storage(session_name, cache_dir)
        workspace_id = await terminal.prepare()

        panes_res = await run_terminal(
            ["pane", "list", "--workspace", workspace_id], session_name, capture_output=True
        )
        panes = json.loads(panes_res.stdout)["result"]["panes"]
        if not any(dict(pane.get("tokens", ())).get("fore_rsi_view") == "progress" for pane in panes):
            raise AssertionError(f"Work progress pane missing in terminal workspace: {panes}")

        # 3. Execute the workflow on `workspace_id` and verify persisted artifacts + headless TUI.
        session_dir = cache_dir / WorkflowConfig.SESSIONS_DIR_NAME / session_name
        runner = WorkflowRunner(
            EndToEndWorkflow,
            WorkflowConfig(workflow_name="e2e-contract"),
            session_name,
            cache_dir,
        )
        if await runner.run(workspace_id) != WorkflowState.COMPLETED:
            raise AssertionError("WorkflowRunner did not reach COMPLETED state.")

        report_md = (session_dir / "report.md").read_text(encoding="utf-8")
        figures_dir = session_dir / "figures" / "progress"
        if "+25%" not in report_md or not list(figures_dir.glob("*.png")) or not list(figures_dir.glob("*.csv")):
            raise AssertionError("Expected gain summary, CSV exports, and PNG charts in session output.")

        app = WorkProgressApp(session_dir)
        async with app.run_test(size=(110, 30)) as pilot:
            await pilot.pause()
            canvas_text = str(app.query_one(ExplorationGraph).query_one(Static).render())
            if "#0 Baseline" not in canvas_text or "#1 Fused QKV Rope" not in canvas_text:
                raise AssertionError(f"WorkProgressApp DAG missing expected nodes:\n{canvas_text}")
            if len(app.report_paths) != 1:
                raise AssertionError(f"Expected 1 Watchdog report in TUI, got {app.report_paths}")

        # 4. Verify `fore-rsi list`, `stop`, and `delete` clean up terminal and storage bindings.
        list_proc = await asyncio.to_thread(run_cli, ["list", "--cache-dir", str(cache_dir)])
        if list_proc.returncode != 0 or session_name not in list_proc.stdout:
            raise AssertionError(f"`fore-rsi list` missing {session_name}: {list_proc.stdout}")

        stop_proc = await asyncio.to_thread(
            run_cli, ["stop", "--session", session_name, "--cache-dir", str(cache_dir)]
        )
        if stop_proc.returncode != 0:
            raise AssertionError(f"`fore-rsi stop` failed: {stop_proc.stderr}")

        delete_proc = await asyncio.to_thread(
            run_cli, ["delete", "--session", session_name, "--cache-dir", str(cache_dir)]
        )
        if delete_proc.returncode != 0 or session_dir.exists() or session_name in read_session_bindings():
            raise AssertionError(f"`fore-rsi delete` left residual session state: {delete_proc.stderr}")
    finally:
        await asyncio.to_thread(
            run_cli, ["delete", "--session", session_name, "--cache-dir", str(cache_dir)]
        )


def run_in_isolated_sandbox(raw_args: list[str]) -> int:
    """Create a short-path temporary OS state sandbox and re-execute this script inside it."""
    short_root = Path("/tmp") if os.name != "nt" and Path("/tmp").is_dir() else None
    real_home = Path.home()
    with tempfile.TemporaryDirectory(prefix="frsi-", dir=short_root) as tmp:
        sandbox = Path(tmp).resolve()
        home, cfg, state, data, work, mpl = (sandbox / name for name in ("h", "c", "s", "d", "w", "m"))
        for directory in (home, cfg, state, data, work, mpl):
            directory.mkdir(parents=True, exist_ok=True)
        for cached_fontlist in (real_home / ".matplotlib").glob("fontlist-*.json"):
            shutil.copy2(cached_fontlist, mpl / cached_fontlist.name)

        env = {
            **os.environ,
            SANDBOX_SENTINEL: "1",
            "HOME": str(home),
            "USERPROFILE": str(home),
            "XDG_CONFIG_HOME": str(cfg),
            "XDG_STATE_HOME": str(state),
            "XDG_DATA_HOME": str(data),
            "APPDATA": str(cfg),
            "LOCALAPPDATA": str(state),
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(mpl),
        }
        return subprocess.run(
            [sys.executable, "-P", str(Path(__file__).resolve()), *raw_args],
            cwd=work,
            env=env,
            check=False,
        ).returncode


def run_cli(arguments: list[str]) -> subprocess.CompletedProcess[str]:
    """Invoke `python -P -m fore_rsi <arguments>` in the active environment."""
    return subprocess.run(
        [sys.executable, "-P", "-m", "fore_rsi", *arguments],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def dump_failure_logs(sandbox_work_dir: Path) -> None:
    """Print tails of any `workflow.log` files inside `sandbox_work_dir` to stderr on failure."""
    for log_path in sorted(sandbox_work_dir.rglob("workflow.log")):
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        except OSError:
            continue
        if tail.strip():
            print(f"\n--- {log_path} ---\n{tail}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
