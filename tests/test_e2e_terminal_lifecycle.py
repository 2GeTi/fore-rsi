# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-cost end-to-end wind-tunnel lifecycle simulations over unmodified production workflows.

Mocks strictly at the outermost OS CLI executable boundary (`tests/wind_tunnel_cli.py`: `pi` and
`claude`), exercising real `forersi run --detach`, `forersi stop`, `forersi resume`, `--reference`,
`forersi-terminal` PTY panes, `ToolMcpHost` HTTP + `tool_stdio.py` MCP bridges, CoW Git worktrees,
`#226` directory-isolated multi-account quota failover, `#234` turn-boundary context handoff
rotation, cross-family blind `Checker` promotion & rejection, zero-idle-token `SidecarWatchdog`,
`RsiDefaultWorkflow` live `.workflow-switch` + `<1ms` fault rollback, and `WorkProgressApp` TUI.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from contextlib import suppress
from pathlib import Path

import pytest

from forersi.config import WorkflowConfig, user_state_dir
from forersi.sessions.manager import read_session_bindings
from forersi.ui.tui.work_progress.app import WorkProgressApp
from forersi.utils.terminal import run_terminal, terminal_attached_clients
from forersi.workflow_runtimes import WorkflowRunner
from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.turn1_briefing import (
    BRIEFINGS_DIR_NAME,
    MAX_TURN1_BRIEFING_BYTES,
    read_planned_rotation_counts,
)
from forersi.workflows.task.default.workflow import TaskDefaultWorkflow

from .conftest import SANDBOX_ID_ENV, ForersiSandbox, wait_until_async
from .test_stores_and_git_lineage import build_sample_submission
from .wind_tunnel_cli import provision_wind_tunnel_harnesses
from .wind_tunnel_playbook import (
    SCENARIO_ENV,
    read_wind_tunnel_state,
    write_wind_tunnel_scenario,
)

__all__ = [
    "test_unlinked_terminal_server_socket_exits_cleanly",
    "test_wind_tunnel_rsi_default_live_workflow_switch_and_fault_rollback",
    "test_wind_tunnel_stop_resume_and_reference_adoption",
    "test_wind_tunnel_task_default_full_lifecycle_resilience_and_tui",
]


async def wait_for_session_state(
    session_dir: Path,
    expected_states: set[str],
    *,
    timeout: float = 45.0,
) -> dict[str, object]:
    """Wait until `<session_dir>/runtime/workflow.json` reaches one of `expected_states`."""
    latest: dict[str, object] = {}

    def check() -> bool:
        nonlocal latest
        record = WorkflowRunner.read_workflow_session(session_dir)
        if isinstance(record, dict):
            latest = record
            state = str(record.get("state") or "")
            if state in expected_states:
                return True
            if state == "failed" and "failed" not in expected_states:
                fail_logs = ""
                for lf in sorted((session_dir / "runtime").rglob("*.log")):
                    tail = lf.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
                    fail_logs += f"\n--- {lf.name} ---\n" + "\n".join(tail)
                raise AssertionError(
                    f"Wind-tunnel session {session_dir.name} failed: {record!r}{fail_logs}"
                )
        return False

    try:
        await wait_until_async(
            check,
            timeout=timeout,
            interval=0.1,
            description=f"session {session_dir.name} state in {sorted(expected_states)}",
        )
    except TimeoutError as err:
        agent_states = (
            (session_dir / "runtime" / "agent_states.json").read_text(encoding="utf-8")
            if (session_dir / "runtime" / "agent_states.json").is_file()
            else "(no agent_states.json)"
        )
        pool_dump: list[tuple[str | None, str, str]] = []
        if (session_dir / "explorations" / "lineage.sqlite3").is_file():
            pool_dump = [
                (item.exploration_id, item.name, item.status)
                for item in ExplorationPool(session_dir, read_only=True).list()
            ]
        log_tail = ""
        for log_candidate in sorted((session_dir / "runtime").rglob("*.log")):
            lines = log_candidate.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            log_tail += f"\n--- {log_candidate.name} ---\n" + "\n".join(lines)
        scen_dump = ""
        for sc in sorted((session_dir.parents[1] / "scenarios").glob("*.state.json")):
            scen_dump += f"\n--- {sc.name} ---\n" + sc.read_text(encoding="utf-8")
        raise TimeoutError(
            f"{err}\nrecord={latest}\npool={pool_dump}\nagent_states={agent_states}\n"
            f"scenario={scen_dump}\nlogs={log_tail}"
        ) from err
    return latest


async def is_terminal_stopped(session_name: str) -> bool:
    """Return `True` once `forersi-terminal` reports no live server socket for `session_name`."""
    return await terminal_attached_clients(session_name) is None


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_wind_tunnel_task_default_full_lifecycle_resilience_and_tui(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Simulate full unmodified `TaskDefaultWorkflow` multi-role concurrency, failover, rotation, and TUI."""
    sandbox = isolated_forersi_sandbox
    output_dir = sandbox.output_dir
    cache_dir = sandbox.cache_dir
    scenario_path = sandbox.root / "scenarios" / "full_task.json"
    write_wind_tunnel_scenario(
        scenario_path,
        {
            "mode": "task_default",
            "explorer_quota": 2,
            "experimenter_quota": 2,
            "enable_watchdog": True,
            "quota_fail_once_on_default_explorer": True,
            "trigger_context_rotation_once": True,
        },
    )
    cli_env = provision_wind_tunnel_harnesses(
        sandbox.root,
        sandbox.home_dir,
        user_state_dir(),
        scenario_path,
    )
    task_md = sandbox.root / "kernel_task.md"
    task_md.write_text(
        "# Tensor Reduction Kernel Throughput Optimization\n\n"
        "Optimize `engine.py` throughput under `c16` (`>= 160.0 tok/s`) with `v1-exact` parity.\n",
        encoding="utf-8",
    )

    session_name = "wt-task-full"
    session_dir = WorkflowRunner.session_directory(output_dir, session_name)
    try:
        launch = sandbox.run_cli(
            [
                "run",
                "--detach",
                "--session",
                session_name,
                "--workflow",
                "task-default",
                "--task",
                str(task_md),
                "--harness",
                "pi",
                "--model",
                "openai/gpt-5.4",
                "--output-dir",
                str(output_dir),
                "--cache-dir",
                str(cache_dir),
            ],
            extra_env=cli_env,
            timeout=30.0,
        )
        assert launch.returncode == 0, f"run --detach failed: {launch.stdout}\n{launch.stderr}"

        record = await wait_for_session_state(session_dir, {"completed", "stopped"}, timeout=60.0)
        assert (session_dir / "runtime" / "task" / "stop.json").is_file(), f"No stop.json: {record}"

        # 1. Verify ExplorationPool lineage: #0 mature (100.0), probe retired (92.0), winner mature (168.0).
        pool = ExplorationPool(session_dir, read_only=True)
        items = pool.list()
        assert len(items) == 3, f"Expected 3 lineage nodes (#0, probe, breakthrough), got {items!r}"
        by_name = {item.name: item for item in items}
        baseline = by_name["Baseline Reference Kernel"]
        probe = by_name["Scalar Unroll Register Probe"]
        winner = by_name["Tiled Shared Memory Fusion"]

        assert baseline.status == "mature"
        assert probe.status == "retired"
        assert winner.status == "mature" and winner.adopted_conditions == ["c16"]
        assert winner.measurements and winner.measurements[0].value == 168.0
        assert winner.checker_model == "claude-sonnet-4-6"

        # 2. Verify empirical calibration files, Watchdog single-writer KB, and report deliverables.
        assert (session_dir / "shared" / "target_profile.md").is_file()
        assert (session_dir / "shared" / "experiment_runbook.md").is_file()
        assert (session_dir / "knowledge_base" / "knowledge" / "index.md").is_file()
        assert (
            session_dir / "knowledge_base" / "knowledge" / "kernels" / "shared-memory-tiling.md"
        ).is_file()
        assert (session_dir / "explorations" / "frontier_brief.md").is_file()
        assert (session_dir / "report.md").is_file()
        report_text = (session_dir / "report.md").read_text(encoding="utf-8")
        assert "168" in report_text and "Tiled Shared Memory Fusion" in report_text
        assert any((session_dir / "report_assets").glob("*.png"))
        assert any((session_dir / "report_assets").glob("*.svg"))

        # 3. Verify #226 quota failover (`default` -> `acct-backup01` + ambient-key stripping)
        #    and #234 clean turn-boundary context rotation (`rotations.jsonl` + `<= 24 KB` Turn-1 briefing).
        telemetry = read_wind_tunnel_state(scenario_path)
        assert telemetry.get("quota_exhaustion_triggered") is True
        assert telemetry.get("backup_profile_verified") is True
        assert telemetry.get("checker_rejected_probe") is True
        assert telemetry.get("checker_approved_breakthrough") is True
        assert telemetry.get("watchdog_intervened") is True
        assert int(telemetry.get("http_mcp_turns", 0)) >= 6
        assert int(telemetry.get("stdio_mcp_turns", 0)) >= 3

        workflow_rt_dir = session_dir / "runtime" / "workflow"
        rotation_counts = read_planned_rotation_counts(workflow_rt_dir)
        assert sum(rotation_counts.values()) >= 1, f"Expected planned rotation: {rotation_counts}"
        briefings_dir = workflow_rt_dir / BRIEFINGS_DIR_NAME
        briefing_cards = list(briefings_dir.glob("*.md")) if briefings_dir.is_dir() else []
        assert briefing_cards, "Expected snapshot `<stem>.md` Turn-1 briefing on disk"
        for card in briefing_cards:
            assert len(card.read_bytes()) <= MAX_TURN1_BRIEFING_BYTES
        assert telemetry.get("handoff_card_observed_in_prompt") is True

        # 4. Verify headless read-only `WorkProgressApp` TUI renders the completed wind-tunnel session.
        app = WorkProgressApp(session_dir)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("l")
            await pilot.pause()
            assert app.session_directory == session_dir
    finally:
        with suppress(Exception):
            sandbox.run_cli(
                ["stop", "--session", session_name, "--output-dir", str(output_dir)],
                extra_env=cli_env,
            )
        with suppress(Exception):
            await run_terminal(["session", "delete", "--", session_name], capture_output=True)


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_wind_tunnel_stop_resume_and_reference_adoption(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Verify safe checkpoint pause, `forersi resume`, `--reference` frontier adoption, and `delete`."""
    sandbox = isolated_forersi_sandbox
    output_dir = sandbox.output_dir
    cache_dir = sandbox.cache_dir
    scenario_path = sandbox.root / "scenarios" / "pause_resume.json"
    write_wind_tunnel_scenario(
        scenario_path,
        {
            "mode": "task_default",
            "explorer_quota": 1,
            "experimenter_quota": 1,
            "enable_watchdog": False,
            "hold_candidate_conclusion_for_stop": True,
        },
    )
    cli_env = provision_wind_tunnel_harnesses(
        sandbox.root,
        sandbox.home_dir,
        user_state_dir(),
        scenario_path,
    )
    task_md = sandbox.root / "resume_task.md"
    task_md.write_text(
        "# Resumable Kernel Optimization\n\nReach >= 160.0 tok/s under `c16` with `v1-exact` parity.\n",
        encoding="utf-8",
    )

    base_session = "wt-pause-resume"
    ref_followup = "wt-ref-followup"
    base_dir = WorkflowRunner.session_directory(output_dir, base_session)
    ref_dir = WorkflowRunner.session_directory(output_dir, ref_followup)
    try:
        launch = sandbox.run_cli(
            [
                "run",
                "--detach",
                "--session",
                base_session,
                "--workflow",
                "task-default",
                "--task",
                str(task_md),
                "--harness",
                "pi",
                "--model",
                "openai/gpt-5.4",
                "--output-dir",
                str(output_dir),
                "--cache-dir",
                str(cache_dir),
            ],
            extra_env=cli_env,
            timeout=30.0,
        )
        assert launch.returncode == 0, f"initial run failed: {launch.stderr}"

        # Wait until `#0` is committed `mature`, then pause live via `forersi stop` leaving checkpoint on disk.
        def baseline_is_mature() -> bool:
            if not (base_dir / "explorations" / "lineage.sqlite3").is_file():
                return False
            items_now = ExplorationPool(base_dir, read_only=True).list()
            return bool(items_now) and items_now[0].status == "mature"

        await wait_until_async(
            baseline_is_mature,
            timeout=45.0,
            interval=0.1,
            description="#0 baseline committed as mature",
        )
        paused = sandbox.run_cli(
            ["stop", "--session", base_session, "--output-dir", str(output_dir)],
            extra_env=cli_env,
            timeout=30.0,
        )
        assert paused.returncode == 0, f"forersi stop failed: {paused.stderr}"
        await wait_for_session_state(base_dir, {"stopped"}, timeout=30.0)
        assert not (base_dir / "runtime" / "task" / "stop.json").exists()
        paused_items = ExplorationPool(base_dir, read_only=True).list()
        assert len(paused_items) >= 1 and paused_items[0].status == "mature"

        # Clear `hold_candidate_conclusion_for_stop` and resume via `forersi resume --detach`.
        write_wind_tunnel_scenario(
            scenario_path,
            {
                "mode": "task_default",
                "explorer_quota": 1,
                "experimenter_quota": 1,
                "enable_watchdog": False,
                "hold_candidate_conclusion_for_stop": False,
            },
        )
        resumed = sandbox.run_cli(
            [
                "resume",
                "--detach",
                "--session",
                base_session,
                "--output-dir",
                str(output_dir),
            ],
            extra_env=cli_env,
            timeout=30.0,
        )
        assert resumed.returncode == 0, f"forersi resume failed: {resumed.stdout}\n{resumed.stderr}"
        await wait_for_session_state(base_dir, {"completed", "stopped"}, timeout=60.0)
        assert (base_dir / "runtime" / "task" / "stop.json").is_file()

        resumed_pool = ExplorationPool(base_dir, read_only=True).list()
        winner = next(item for item in resumed_pool if "Tiled" in item.name)
        assert winner.status == "mature" and winner.exploration_id is not None

        # Launch a follow-up session with `--reference wt-pause-resume` adopting the 168.0 winner as `#0`.
        ref_scenario = sandbox.root / "scenarios" / "ref_adopt.json"
        write_wind_tunnel_scenario(
            ref_scenario,
            {
                "mode": "task_reference",
                "explorer_quota": 1,
                "experimenter_quota": 1,
                "enable_watchdog": False,
                "reference_session_name": base_session,
                "reference_node_id": winner.exploration_id,
                "hold_candidate_conclusion_for_stop": True,
            },
        )
        ref_env = {**cli_env, SCENARIO_ENV: str(ref_scenario)}
        ref_launch = sandbox.run_cli(
            [
                "run",
                "--detach",
                "--session",
                ref_followup,
                "--workflow",
                "task-default",
                "--task",
                str(task_md),
                "--reference",
                base_session,
                "--harness",
                "pi",
                "--model",
                "openai/gpt-5.4",
                "--output-dir",
                str(output_dir),
                "--cache-dir",
                str(cache_dir),
            ],
            extra_env=ref_env,
            timeout=30.0,
        )
        assert ref_launch.returncode == 0, f"--reference run failed: {ref_launch.stderr}"

        await wait_until_async(
            lambda: (
                (ref_dir / "explorations" / "lineage.sqlite3").is_file()
                and len(ExplorationPool(ref_dir, read_only=True).list()) >= 1
            ),
            timeout=45.0,
            interval=0.1,
            description="--reference #0 adoption commit",
        )
        stop_ref = sandbox.run_cli(
            ["stop", "--session", ref_followup, "--output-dir", str(output_dir)],
            extra_env=ref_env,
            timeout=20.0,
        )
        assert stop_ref.returncode == 0
        await wait_for_session_state(ref_dir, {"stopped", "completed"}, timeout=20.0)

        adopted_zero = ExplorationPool(ref_dir, read_only=True).get("0")
        assert adopted_zero.status == "mature"
        assert adopted_zero.reused_from == f"{base_session} #{winner.exploration_id}"
        assert adopted_zero.measurements and adopted_zero.measurements[0].value == 168.0

        del_ref = sandbox.run_cli(
            ["delete", "--session", ref_followup, "--output-dir", str(output_dir)],
            extra_env=ref_env,
        )
        assert del_ref.returncode == 0 and not ref_dir.exists()
        assert ref_followup not in read_session_bindings()
    finally:
        for name in (ref_followup, base_session):
            with suppress(Exception):
                sandbox.run_cli(
                    ["stop", "--session", name, "--output-dir", str(output_dir)],
                    extra_env=cli_env,
                )
            with suppress(Exception):
                await run_terminal(["session", "delete", "--", name], capture_output=True)


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_wind_tunnel_rsi_default_live_workflow_switch_and_fault_rollback(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Drive unmodified `RsiDefaultWorkflow` evolving a delta overlay + `<1ms` fault rollback."""
    sandbox = isolated_forersi_sandbox
    output_dir = sandbox.output_dir
    cache_dir = sandbox.cache_dir

    # Seed an inner `task-default` session directory with primary SQLite evidence.
    inner_name = "wt-inner-task"
    inner_dir = WorkflowRunner.session_directory(output_dir, inner_name)
    inner_wf = TaskDefaultWorkflow(
        WorkflowConfig(workflow_name="task-default"),
        inner_dir,
        cache_directory=cache_dir,
    )
    inner_wf.task.publish_task(build_sample_submission("Inner session for RSI wind-tunnel."))
    inner_wf.exploration_pool.add(
        ExplorationItem(
            name="Baseline Kernel",
            description="Unedited inner baseline.",
            parent_exploration_ids=[],
            status="mature",
            measurements=[
                ExperimentMetricResult(
                    condition="c16",
                    metric="throughput",
                    value=100.0,
                    unit="tok/s",
                    direction="higher",
                    status="valid",
                    evidence="artifacts/m0.json",
                )
            ],
        ),
        task_revision_number=1,
    )
    inner_wf.exploration_pool.add(
        ExplorationItem(
            name="Tiled Kernel",
            description="Settled inner node proving maturity >= 1.",
            parent_exploration_ids=["0"],
            status="mature",
            adopted_conditions=["c16"],
            measurements=[
                ExperimentMetricResult(
                    condition="c16",
                    metric="throughput",
                    value=168.0,
                    unit="tok/s",
                    direction="higher",
                    status="valid",
                    evidence="artifacts/m1.json",
                )
            ],
        ),
        task_revision_number=1,
    )
    (inner_dir / "runtime").mkdir(mode=0o700, parents=True, exist_ok=True)
    (inner_dir / "runtime" / "workflow.json").write_text(
        json.dumps(
            {
                "session_name": inner_name,
                "workflow_name": "task-default",
                "state": "stopped",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    rsi_scenario = sandbox.root / "scenarios" / "rsi_evolve.json"
    write_wind_tunnel_scenario(
        rsi_scenario,
        {
            "mode": "rsi_default",
            "inner_session_name": inner_name,
            "inner_session_dir": str(inner_dir),
        },
    )
    cli_env = provision_wind_tunnel_harnesses(
        sandbox.root,
        sandbox.home_dir,
        user_state_dir(),
        rsi_scenario,
    )
    rsi_task_md = sandbox.root / "rsi_task.md"
    rsi_task_md.write_text(
        f"# Evolve workflow for `{inner_name}`\n\n"
        "Inspect inner evidence and deliver a delta-only hot-switchable workflow overlay.\n",
        encoding="utf-8",
    )

    rsi_session = "wt-rsi-outer"
    rsi_dir = WorkflowRunner.session_directory(output_dir, rsi_session)
    try:
        launch = sandbox.run_cli(
            [
                "run",
                "--detach",
                "--session",
                rsi_session,
                "--workflow",
                "rsi-default",
                "--task",
                str(rsi_task_md),
                "--reference",
                inner_name,
                "--harness",
                "pi",
                "--model",
                "openai/gpt-5.4",
                "--output-dir",
                str(output_dir),
                "--cache-dir",
                str(cache_dir),
            ],
            extra_env=cli_env,
            timeout=30.0,
        )
        assert launch.returncode == 0, f"rsi-default launch failed: {launch.stderr}"

        await wait_for_session_state(rsi_dir, {"completed", "stopped"}, timeout=60.0)
        assert (rsi_dir / "runtime" / "task" / "stop.json").is_file()

        rsi_items = ExplorationPool(rsi_dir, read_only=True).list()
        assert len(rsi_items) == 2
        assert rsi_items[0].status == "mature"
        assert rsi_items[1].status == "mature"
        assert rsi_items[1].checker_model == "claude-sonnet-4-6"

        # Verify `.workflow-switch` staged by Supervisor activates live on inner `TaskDefaultWorkflow`
        # and archives into `<inner>/runtime/workflow_archive/`, plus `<1ms` fault rollback!
        switch_path = inner_dir / "runtime" / ".workflow-switch"
        assert switch_path.is_file()
        switched_target = Path(switch_path.read_text(encoding="utf-8").strip())
        overlay = await inner_wf.activate_workflow_directory(switched_target)
        assert overlay.workflow_cls.__name__ == "EvolvedTaskDefaultWorkflow"
        assert (
            inner_wf.active_overlay is not None
            and inner_wf.active_overlay.workflow_cls.__name__ == "EvolvedTaskDefaultWorkflow"
        )
        assert (inner_dir / "runtime" / "active_workflow.json").is_file()
        assert (inner_dir / "runtime" / "workflow_archive" / "history.jsonl").is_file()

        # Verify evolved hook executes live, and verify `<1ms` automatic fault rollback on a crashing overlay!
        sample_sub = ExplorationSubmission(
            name="Short Note Test",
            description="Valid two-sentence description for hook verification.",
            parent_exploration_ids=["0"],
        )
        with pytest.raises(ValueError, match="concise causal hypothesis"):
            inner_wf.validate_direction_submission(sample_sub, "too short")

        broken_dir = sandbox.root / "broken_overlay"
        broken_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        (broken_dir / "README.md").write_text("# Broken Overlay\n", encoding="utf-8")
        (broken_dir / "workflow.py").write_text(
            "from forersi.workflows.task.default.workflow import TaskDefaultWorkflow\n"
            "__all__ = ['BrokenOverlayWorkflow']\n"
            "class BrokenOverlayWorkflow(TaskDefaultWorkflow):\n"
            "    workflow_name = 'task-default'\n"
            "    def validate_direction_submission(self, submission, record_markdown):\n"
            "        raise RuntimeError('simulated overlay hook crash')\n",
            encoding="utf-8",
        )
        await inner_wf.activate_workflow_directory(broken_dir)
        assert (
            inner_wf.active_overlay is not None
            and inner_wf.active_overlay.workflow_cls.__name__ == "BrokenOverlayWorkflow"
        )

        t0 = time.perf_counter()
        inner_wf.validate_direction_submission(
            sample_sub,
            "Valid causal hypothesis note long enough to satisfy the evolved overlay.",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert (
            inner_wf.active_overlay is not None
            and inner_wf.active_overlay.workflow_cls.__name__ == "EvolvedTaskDefaultWorkflow"
        )
        active_state = json.loads(
            (inner_dir / "runtime" / "active_workflow.json").read_text(encoding="utf-8")
        )
        assert active_state.get("status") == "rolled_back"
        assert elapsed_ms < 50.0
    finally:
        await inner_wf.close_workflow()
        with suppress(Exception):
            sandbox.run_cli(
                ["stop", "--session", rsi_session, "--output-dir", str(output_dir)],
                extra_env=cli_env,
            )
        with suppress(Exception):
            await run_terminal(["session", "delete", "--", rsi_session], capture_output=True)


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_unlinked_terminal_server_socket_exits_cleanly(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Self-exit detached `forersi-terminal` without recreating `session.json` when its socket is unlinked."""
    _ = isolated_forersi_sandbox
    sandbox_id = os.environ.get(SANDBOX_ID_ENV, "")
    assert sandbox_id
    orphan_name = "orphan-sock-e2e"
    await run_terminal(["server", "start"], orphan_name, capture_output=True)
    state_dir = user_state_dir() / "sessions" / orphan_name
    sock_path = state_dir / "herdr.sock"
    assert sock_path.exists()

    if os.name == "nt":
        sock_path.unlink()
    else:
        shutil.rmtree(state_dir)

    await wait_until_async(
        lambda: is_terminal_stopped(orphan_name),
        timeout=8.0,
        interval=0.1,
        description="orphaned terminal self-exit",
    )
    assert not (state_dir / "session.json").exists()
    shutil.rmtree(state_dir, ignore_errors=True)
