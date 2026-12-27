# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""End-to-end contract checks for `forersi check` and `forersi-maintain` worktree slice relay."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

import forersi
from forersi.config import AgentConfig, Config, WorkflowConfig
from forersi.ui.tui.workflow_check import WorkflowCheckApp
from forersi.ui.tui.workflow_check.tab_views import build_contracts_renderable
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.loader import discover_builtin_workflows
from forersi.workflow_runtimes.turn1_briefing import consume_pending_turn1_briefing
from forersi.workflow_runtimes.workflow_check import (
    verify_all_builtin_workflows,
    verify_workflow_contracts,
)
from forersi.workflow_runtimes.working_register import (
    append_working_register_reminder,
    working_register_path,
)
from forersi.workflows.maintain.default.state_machine import (
    MaintainStep,
    build_maintain_blind_check_header,
    build_slice_relay_turn1_briefing,
    scan_orphan_new_files,
)
from forersi.workflows.maintain.default.tools import (
    CandidateRouteTradeoff,
    CausalAndAssetAudit,
    MaintainerAgent,
    PlannedMaintenanceSlice,
    ScopeAndDesignPlan,
    SliceExecutionReport,
    create_maintenance_candidate,
    validate_scope_and_design_plan,
    validate_slice_execution,
)

from .conftest import ForersiSandbox, scoped_environment, wait_until_async, write_cli_launcher
from .test_stores_and_git_lineage import build_sample_submission, init_git_repo

__all__ = [
    "test_all_builtin_workflows_and_broken_overlay_static_contract_check",
    "test_forersi_maintain_worktree_lifecycle_slice_relay_and_fast_pulse",
    "test_workflow_check_detach_cli_readonly_sandbox_and_tui_inspector",
]


def snapshot_tree_stats(root: Path) -> dict[str, tuple[int, int]]:
    """Capture `(size, mtime_ns)` across every file under `root` for zero-mutation assertions."""
    if not root.exists():
        return {}
    return {
        path.relative_to(root).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def stage_zero_api_check_clis(bin_dir: Path, invocations_log: Path) -> dict[str, str]:
    """Create local zero-API `agy` and `pi` CLI executables verifying read-only `forersi check`."""
    bin_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    agy_script = bin_dir / "agy_check_driver.py"
    write_private_text(
        agy_script,
        "import json, pathlib, sys\n"
        "from forersi.utils.paths import write_private_text\n"
        "args = sys.argv[1:]\n"
        "if args == ['models']:\n"
        "    print('gemini-4-carbon\\tGemini 4 Carbon')\n"
        "    raise SystemExit(0)\n"
        "prompt = next((a.split('=', 1)[1] for a in args if a.startswith('--print=')), '')\n"
        "if not prompt and '--input-format' in args:\n"
        "    raw_line = sys.stdin.read().strip()\n"
        "    frame = json.loads(raw_line)\n"
        "    assert frame.get('event') == 'user', f'unexpected input frame: {frame}'\n"
        "    prompt = frame['message']['content']\n"
        "assert '--sandbox' in args, f'missing --sandbox in {args}'\n"
        "add_dirs = [pathlib.Path(args[i + 1]) for i, a in enumerate(args[:-1]) if a == '--add-dir']\n"
        "mount_root = next((d for d in add_dirs if (d / 'INDEX.md').is_file()), None)\n"
        "assert mount_root is not None, f'missing readonly_mount with INDEX.md in {add_dirs}'\n"
        "assert (mount_root / 'cross_sections' / 'prompt_growth.md').is_file(), 'missing prompt_growth.md'\n"
        "assert (mount_root / 'workflow' / 'workflow.py').is_file(), 'missing real workflow.py source'\n"
        "ctx_texts = [\n"
        "    p.read_text(encoding='utf-8')\n"
        "    for p in sorted((mount_root / 'context').glob('*')) if p.is_file()\n"
        "]\n"
        "combined_payload = prompt + '\\n' + '\\n'.join(ctx_texts)\n"
        "assert 'def step_219() -> int:' in combined_payload, 'missing untruncated shared script in context mount'\n"
        "assert '... [truncated]' not in combined_payload, 'payload was unexpectedly truncated'\n"
        f"log_p = pathlib.Path({json.dumps(str(invocations_log))})\n"
        "records = json.loads(log_p.read_text(encoding='utf-8')) if log_p.is_file() else []\n"
        "records.append('agy')\n"
        "write_private_text(log_p, json.dumps(records))\n"
        "result_obj = {\n"
        "    'model': 'gemini-4-carbon',\n"
        "    'status': 'SUCCESS',\n"
        "    'response': (\n"
        "        '| Pillar | Verdict | Primary Source Evidence & Consequence (`path.py:line`) |\\n'\n"
        "        '| --- | --- | --- |\\n'\n"
        "        '| Pillar 1 | READY | Positive expectations verified in `workflow/workflow.py:1`. |\\n'\n"
        "        '| Pillar 2 | READY | Wakeup cadences verified in `workflow/explorer_driver.py:1`. |\\n'\n"
        "        '| Pillar 3 | READY | Context handoff verified in `cross_sections/prompt_growth.md:1`. |\\n\\n'\n"
        "        '## Lifecycle Trace Ledger\\n- Verified clean single-turn walkthrough.\\n'\n"
        "    ),\n"
        "    'usage': {\n"
        "        'input_tokens': 50000,\n"
        "        'cache_read_tokens': 10000,\n"
        "        'cache_write_tokens': 0,\n"
        "        'output_tokens': 2000,\n"
        "    },\n"
        "}\n"
        "if '--output-format' in args and 'stream-json' in args:\n"
        "    print(json.dumps({'event': 'init', 'init': {'model': 'gemini-4-carbon'}}))\n"
        "    print(json.dumps({'event': 'result', 'result': result_obj}))\n"
        "else:\n"
        "    print(json.dumps(result_obj))\n",
    )
    write_cli_launcher(bin_dir / "agy", agy_script)

    pi_script = bin_dir / "pi_check_driver.py"
    write_private_text(
        pi_script,
        "import json, os, pathlib, sys\n"
        "from forersi.utils.paths import write_private_text\n"
        "args = sys.argv[1:]\n"
        "if '--list-models' in args:\n"
        "    print('openai/gpt-5.4')\n"
        "    raise SystemExit(0)\n"
        "if args[:2] == ['auth', 'check']:\n"
        "    print(json.dumps({'status': 'ready'}))\n"
        "    raise SystemExit(0)\n"
        "assert '--tools' in args and 'read,grep,find,ls' in args, f'expected read-only tools in {args}'\n"
        "pi_prompt = sys.stdin.read()\n"
        "assert '# Mounted Workflow Navigation Index' in pi_prompt, 'missing inline INDEX.md on stdin'\n"
        "assert '... [truncated]' not in pi_prompt, 'pi prompt unexpectedly truncated'\n"
        "cwd = pathlib.Path.cwd()\n"
        "assert not list(cwd.iterdir()), f'expected empty isolated cwd, got {list(cwd.iterdir())}'\n"
        "if os.name != 'nt' and hasattr(os, 'geteuid') and os.geteuid() != 0:\n"
        "    try:\n"
        "        (cwd / 'illegal.sqlite3').write_bytes(b'x')\n"
        "    except PermissionError:\n"
        "        pass\n"
        "    else:\n"
        "        raise AssertionError('expected 0o500 read-only cwd to block file creation')\n"
        f"log_p = pathlib.Path({json.dumps(str(invocations_log))})\n"
        "records = json.loads(log_p.read_text(encoding='utf-8')) if log_p.is_file() else []\n"
        "records.append('pi')\n"
        "write_private_text(log_p, json.dumps(records))\n"
        "verdict_mode = 'RISK' if len(records) >= 3 else 'BLOCKED'\n"
        "print(json.dumps({\n"
        "    'type': 'message',\n"
        "    'message': {\n"
        "        'role': 'assistant',\n"
        "        'provider': 'openai',\n"
        "        'model': 'gpt-5.4',\n"
        "        'content': (\n"
        "            '| Pillar | Verdict | Primary Source Evidence & Consequence (`path.py:line`) |\\n'\n"
        "            '| --- | --- | --- |\\n'\n"
        "            '| Pillar 1 | READY | Clean expectation expansion in `workflow/workflow.py:1`. |\\n'\n"
        "            f'| Pillar 2 | {verdict_mode} | Pacing finding in `workflow/explorer_driver.py:1`. |\\n'\n"
        "            '| Pillar 3 | READY | Read-only sandbox verified in `workflow/state_machine.py:1`. |\\n\\n'\n"
        "            '## Actionable Code Fixes\\n- Default pi walkthrough verified (`workflow/explorer_driver.py:1`).'\n"
        "        ),\n"
        "        'usage': {'input': 40000, 'cacheRead': 0, 'cacheWrite': 0, 'output': 1000},\n"
        "    },\n"
        "}))\n",
    )
    write_cli_launcher(bin_dir / "pi", pi_script)
    return {
        "PATH": f"{bin_dir}{os.pathsep}{Path(sys.executable).parent}",
        "GEMINI_API_KEY": "",
        "AGY_ADC_AUTH": "",
    }


def test_all_builtin_workflows_and_broken_overlay_static_contract_check(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Verify all 9 built-in workflows pass Layer-1 checks and real broken custom packages fail."""
    unrelated_cwd = isolated_forersi_sandbox.root / "unrelated_cwd"
    unrelated_cwd.mkdir(parents=True, exist_ok=True)
    write_private_text(unrelated_cwd / "AGENTS.md", "# Unrelated directory\n")

    cli_ok = isolated_forersi_sandbox.run_cli(
        ["check", "--workflow", "task-default", "--static-only"],
        cwd=unrelated_cwd,
    )
    assert cli_ok.returncode == 0, cli_ok.stderr
    assert "PASSED: task-default" in cli_ok.stdout

    bundles = verify_all_builtin_workflows()
    expected_names = set(discover_builtin_workflows())
    assert set(bundles) == expected_names
    for wf_name, bundle in bundles.items():
        assert not bundle.violations, f"{wf_name} violations: {bundle.violations}"
        assert not bundle.advisories, f"{wf_name} advisories: {bundle.advisories}"
        assert bundle.templates_checked > 0
        assert bundle.mcp_tools_checked > 0
        assert bundle.cross_sections
        assert bundle.package_dir is not None and bundle.package_dir.is_dir()
        assert bundle.package_dir != unrelated_cwd.resolve()
        assert 100 < len(bundle.navigation_index_markdown.encode("utf-8")) <= 12_000
        for sec in bundle.cross_sections:
            assert "... [truncated]" not in sec.rendered_text, (
                f"{wf_name}::{sec.template_name} was truncated"
            )
            assert "`sample`" not in sec.rendered_text, (
                f"{wf_name}::{sec.template_name} leaked literal sample token"
            )
            assert "[Inherits Shared Principles ::" not in sec.rendered_text, (
                f"{wf_name}::{sec.template_name} folded shared principles instead of 100% unfolded"
            )

    td = bundles["task-default"]
    assert td.companion_workflows == (
        "sidecar-checker",
        "sidecar-watchdog",
        "sidecar-knowledge-live",
    )
    assert {"Checker", "Watchdog", "Knowledge"}.issubset(td.mcp_schemas)
    assert td.call_site_bindings
    assert td.window_byte_profiles
    assert td.capacity_profiles
    by_tpl = {}
    for sec in td.cross_sections:
        by_tpl.setdefault(sec.template_name, []).append(sec.rendered_text)
    baseline_texts = "\n".join(by_tpl["explorer/prepare_baseline.j2"])
    assert "submit_reference_adoption" in baseline_texts
    run_exp_texts = "\n".join(by_tpl["experimenter/run_experiment.j2"])
    assert "Queued Candidates Ready for Triage or Claim" in run_exp_texts
    assert any(sec.role_name == "Checker" for sec in td.cross_sections)
    assert any(sec.role_name == "Watchdog" for sec in td.cross_sections)

    # Build a real broken custom workflow directory on disk and run `forersi check --static-only`:
    # verifies livelock StateGraph traps, dead `{% block %}` overrides, phantom MCP tools, and bad kwargs.
    broken_dir = isolated_forersi_sandbox.root / "broken-custom-wf"
    (broken_dir / "prompts" / "explorer").mkdir(parents=True, exist_ok=True)
    (broken_dir / "prompts" / "experimenter").mkdir(parents=True, exist_ok=True)
    write_private_text(broken_dir / "README.md", "# Broken Custom Workflow\n")
    write_private_text(
        broken_dir / "workflow.py",
        "from enum import StrEnum\n"
        "from pathlib import Path\n"
        "from typing import ClassVar\n"
        "from forersi.workflow_runtimes.state_graph import StateGraph, StepSpec\n"
        "from forersi.workflows.task.default.workflow import TaskDefaultWorkflow\n\n"
        "__all__ = ['BROKEN_GRAPH', 'BrokenCustomWorkflow']\n\n"
        "class BrokenStep(StrEnum):\n"
        "    START = 'start'\n"
        "    TRAP = 'trap'\n\n"
        "BROKEN_GRAPH = StateGraph(\n"
        "    'explorer/broken_trap',\n"
        "    (\n"
        "        StepSpec(\n"
        "            state=BrokenStep.START,\n"
        "            purpose='start',\n"
        "            template='explorer/exploration.j2',\n"
        "            exit_tools=frozenset({'submit_exploration_update'}),\n"
        "            allowed_next=frozenset({BrokenStep.START, BrokenStep.TRAP}),\n"
        "        ),\n"
        "        StepSpec(\n"
        "            state=BrokenStep.TRAP,\n"
        "            purpose='trapped state',\n"
        "            template='explorer/exploration.j2',\n"
        "            exit_tools=frozenset({'submit_exploration_update'}),\n"
        "            allowed_next=frozenset({BrokenStep.TRAP}),\n"
        "        ),\n"
        "    ),\n"
        "    reset_origins=frozenset({BrokenStep.START}),\n"
        ")\n\n"
        "class BrokenCustomWorkflow(TaskDefaultWorkflow):\n"
        "    workflow_name = 'broken-custom'\n"
        "    prompts_dirs: ClassVar[tuple[Path, ...]] = (\n"
        "        Path(__file__).resolve().parent / 'prompts',\n"
        "        *TaskDefaultWorkflow.prompts_dirs,\n"
        "    )\n",
    )
    write_private_text(
        broken_dir / "prompts" / "explorer" / "exploration.j2",
        '{% extends "task-default/explorer/exploration.j2" %}\n'
        "{% block typo_nonexistent_hook %}Dead override{% endblock %}\n",
    )
    write_private_text(
        broken_dir / "prompts" / "experimenter" / "run_experiment.j2",
        "Call `set_experiment_resources(exploration_id='1')` or "
        "`track_experiment(exploration_id='1', ghost_kwarg=42)`.\n",
    )

    cli_broken = isolated_forersi_sandbox.run_cli(
        ["check", "--workflow", str(broken_dir), "--static-only"],
        cwd=unrelated_cwd,
    )
    assert cli_broken.returncode == 1
    combined = f"{cli_broken.stdout}\n{cli_broken.stderr}"
    assert "Livelock trap" in combined
    assert "Dead block override" in combined and "typo_nonexistent_hook" in combined
    assert "set_experiment_resources" in combined
    assert "ghost_kwarg" in combined


@pytest.mark.asyncio
async def test_workflow_check_detach_cli_readonly_sandbox_and_tui_inspector(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Verify `forersi check --detach` harness routing, read-only sandbox, pricing, and TUI viewports."""
    async with asyncio.timeout(45.0):
        ref_dir = isolated_forersi_sandbox.output_dir / "ref-quantum"
        (ref_dir / "runtime").mkdir(parents=True, exist_ok=True)
        write_private_text(
            ref_dir / "runtime" / "workflow.json",
            json.dumps(
                {"session_name": "ref-quantum", "workflow_name": "task-default", "state": "stopped"}
            ),
        )
        (ref_dir / "shared").mkdir(parents=True, exist_ok=True)
        long_eval = "\n".join(f"def step_{idx}() -> int:\n    return {idx}" for idx in range(220))
        write_private_text(ref_dir / "shared" / "run_eval.py", f"{long_eval}\n")
        write_private_text(
            ref_dir / "shared" / "operator_intent.md", "# Charter\nUse `agy` backend.\n"
        )
        (ref_dir / "knowledge" / "algorithms").mkdir(parents=True, exist_ok=True)
        write_private_text(
            ref_dir / "knowledge" / "algorithms" / "bounds.md",
            "# Tested Bounds\n\nSingle-pass greedy sweep plateaus at 0.81 on condition A.\n",
        )
        seed_pool = ExplorationPool(ref_dir)
        seed_pool.add(
            ExplorationItem(
                exploration_id="0",
                name="RefBaseline",
                description="Reference baseline node",
                status="mature",
            ),
            task_revision_number=1,
        )
        del seed_pool

        task_file = isolated_forersi_sandbox.root / "quantum_task.md"
        write_private_text(
            task_file,
            "# Quantum Task\nAll roles run on `--harness agy` (`gemini-4-carbon`).\n",
        )

        invocations_log = isolated_forersi_sandbox.root / "check_cli_invocations.json"
        check_env = stage_zero_api_check_clis(
            isolated_forersi_sandbox.root / "check_bin",
            invocations_log,
        )

        before_ref = snapshot_tree_stats(ref_dir)
        before_ref_exp_mtime = (ref_dir / "explorations").stat().st_mtime_ns
        before_out = snapshot_tree_stats(isolated_forersi_sandbox.output_dir)

        # 1. With `--task` naming `--harness agy`, `forersi check --detach` selects `agy`, passes full
        #    `--reference/shared/` and `knowledge/` files, snapshots `lineage.sqlite3` via sandbox
        #    byte-copy, reports USD cost, and mutates 0 bytes or directory timestamps in `--reference`.
        agy_res = isolated_forersi_sandbox.run_cli(
            [
                "check",
                "--detach",
                "--workflow",
                "task-default",
                "--task",
                str(task_file),
                "--reference",
                str(ref_dir),
                "--output-dir",
                str(isolated_forersi_sandbox.output_dir),
            ],
            extra_env=check_env,
        )
        assert agy_res.returncode == 0, agy_res.stderr
        assert json.loads(invocations_log.read_text(encoding="utf-8")) == ["agy"]
        assert "Workflow pre-flight check READY (all 3 pillars READY)" in agy_res.stdout
        assert (
            "Reference snapshots (zero-touch sandbox copy): ref-quantum (1 nodes" in agy_res.stdout
        )
        assert "Full report:" in agy_res.stdout
        assert "Verified clean single-turn walkthrough." in agy_res.stdout
        assert "$0.24" in agy_res.stdout
        assert snapshot_tree_stats(ref_dir) == before_ref
        assert (ref_dir / "explorations").stat().st_mtime_ns == before_ref_exp_mtime
        assert snapshot_tree_stats(isolated_forersi_sandbox.output_dir) == before_out

        # 2. Without `--task`, omitted `--harness` defaults to `pi` in a `0o500` read-only sandbox,
        #    and any `BLOCKED` pillar fails `forersi check` with exit code 1 + persisted report.
        pi_res = isolated_forersi_sandbox.run_cli(
            [
                "check",
                "--detach",
                "--workflow",
                "task-default",
                "--output-dir",
                str(isolated_forersi_sandbox.output_dir),
            ],
            extra_env=check_env,
        )
        assert pi_res.returncode == 1, pi_res.stderr
        assert json.loads(invocations_log.read_text(encoding="utf-8")) == ["agy", "pi"]
        broken_banner = "Workflow pre-flight check BLOCKED (blocked pillars: Pillar 2)"
        assert pi_res.stdout.count(broken_banner) == 2
        assert "Full report:" in pi_res.stdout
        assert "Default pi walkthrough verified" in pi_res.stdout
        assert snapshot_tree_stats(isolated_forersi_sandbox.output_dir) == before_out

        # 2b. `RISK` exits with code 3 by default and code 0 when `--allow-risk` is explicitly passed.
        risk_res = isolated_forersi_sandbox.run_cli(
            [
                "check",
                "--detach",
                "--workflow",
                "task-default",
                "--output-dir",
                str(isolated_forersi_sandbox.output_dir),
            ],
            extra_env=check_env,
        )
        assert risk_res.returncode == 3, risk_res.stderr
        assert "Workflow pre-flight check RISK (risk pillars: Pillar 2" in risk_res.stdout

        allow_risk_res = isolated_forersi_sandbox.run_cli(
            [
                "check",
                "--detach",
                "--allow-risk",
                "--workflow",
                "task-default",
                "--output-dir",
                str(isolated_forersi_sandbox.output_dir),
            ],
            extra_env=check_env,
        )
        assert allow_risk_res.returncode == 0, allow_risk_res.stderr
        assert snapshot_tree_stats(isolated_forersi_sandbox.output_dir) == before_out

        # 3. Interactive Textual `WorkflowCheckApp` runs the real read-only subprocess walkthrough across viewports,
        #    and Tab 2 projects every `WakeupSubscriptionFact` under its matching `RoleLifecycleSummary.controller_id`.
        bundle = verify_workflow_contracts("task-default")
        rsi_bundle = verify_workflow_contracts("rsi-default")
        from rich.console import Console

        for inspected_bundle in (bundle, rsi_bundle):
            assert inspected_bundle.wakeup_subscriptions
            lifecycle_ids = {lc.controller_id for lc in inspected_bundle.role_lifecycles}
            sub_ids = {sub.controller_id for sub in inspected_bundle.wakeup_subscriptions}
            assert sub_ids <= lifecycle_ids, (sub_ids, lifecycle_ids)
            console = Console(width=160, record=True)
            console.print(build_contracts_renderable(bundle=inspected_bundle, language="en"))
            rendered_tab2 = console.export_text()
            for sub in inspected_bundle.wakeup_subscriptions:
                assert f"wake[{sub.signal_family}]" in rendered_tab2
        cfg = Config(session_action="check")
        cfg.workflow.workflow_name = "task-default"
        cfg.workflow.harness = "agy"
        cfg.workflow.entry_model = "gemini-4-carbon"

        with scoped_environment(**check_env):
            for size in ((144, 42), (90, 34)):
                app = WorkflowCheckApp(
                    bundle=bundle,
                    config=cfg,
                    reference_directories=(ref_dir,),
                    persist_language=False,
                )
                async with app.run_test(size=size) as pilot:
                    await pilot.pause()
                    assert app.compact_layout is (size[0] < 112)

                    await pilot.press("2")
                    await pilot.pause()
                    assert app.active_tab == "contracts"

                    await pilot.press("3")
                    await pilot.pause()
                    assert app.active_tab == "sections"
                    await pilot.press("j")
                    await pilot.pause()
                    assert app.selected_index == 1

                    await pilot.press("l")
                    await pilot.pause()
                    assert app.language in ("en", "zh")

                    await pilot.press("1")
                    await wait_until_async(
                        lambda current_app=app: current_app.phase == "completed",
                        timeout=10.0,
                        description="real cognitive walkthrough subprocess",
                    )
                    await pilot.pause()
                    assert app.cognitive_result is not None
                    assert app.cognitive_result.fails_gate is False
                    assert (
                        app.cognitive_result.report_path is not None
                        and app.cognitive_result.report_path.is_file()
                    )
                    assert app.cognitive_result.cost_usd == pytest.approx(0.242)

                    await pilot.press("q")
                assert app.return_value == 0


@pytest.mark.asyncio
async def test_forersi_maintain_worktree_lifecycle_slice_relay_and_fast_pulse(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Verify `forersi-maintain` PR safety default, worktree provisioning, slice relay, and fast pulse."""
    async with asyncio.timeout(30.0):
        repo_root = isolated_forersi_sandbox.root / "repo"
        init_git_repo(repo_root)
        write_private_text(repo_root / "src" / "core.py", "def run() -> int:\n    return 1\n")
        write_private_text(repo_root / "src" / "app.py", "from core import run\n")
        subprocess.run(["git", "-C", str(repo_root), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(repo_root), "commit", "-q", "-m", "seed"], check=True)

        sess_dir = isolated_forersi_sandbox.output_dir / "maintain-relay"
        wf = forersi.ForersiMaintainWorkflow(
            WorkflowConfig(workflow_name="forersi-maintain"),
            sess_dir,
            cache_directory=isolated_forersi_sandbox.cache_dir,
        )
        assert wf.checkpoint.allow_remote_pr_actions is False
        assert "Watchdog" in wf.companion_role_names
        wf.task.publish_task(build_sample_submission("Consolidate core runtime cleanly."))

        maintainer_cls = wf.agent_roles["Maintainer"]
        maintainer = maintainer_cls(
            "maintainer-1",
            wf.workgroups.ensure("maintainers"),
            AgentConfig(harness="pi", model="gpt-5.4"),
            workflow=wf,
        )
        assert isinstance(maintainer, MaintainerAgent)

        # 1. Stage-1 requires external refs & >=2 bidirectional route tradeoffs on major_structural evolve.
        bad_plan = ScopeAndDesignPlan(
            mode="evolve",
            scope="major_structural",
            repository_root=str(repo_root),
            inspected_primary_paths=[str(repo_root / "src" / "core.py")],
            causal_and_asset_audit=CausalAndAssetAudit(
                blocks_primary_failure_mode=True,
                upstream_dissolution_checked=True,
                maintenance_liability_risk="Low risk; replaces two helpers with one.",
                rationale="Blocks root cause cleanly.",
            ),
            historical_invariants="Preserve return type.",
            symmetric_surfaces=["CLI", "runtime"],
            external_primary_references=[],
            route_tradeoffs=[],
            design_and_routes="Single route only.",
            planned_slices=[
                PlannedMaintenanceSlice(
                    slice_id="slice-1",
                    target_modules=["src/core.py"],
                    fast_probe_command="uv run --no-sync pytest tests/test_check_and_maintain.py",
                    expected_net_direction="neutral_refactor",
                )
            ],
            verification_plan=["uv run --no-sync python scripts/verify_local.py"],
        )
        with pytest.raises(ToolError, match="external_primary_references"):
            validate_scope_and_design_plan(maintainer, bad_plan)

        good_plan = bad_plan.model_copy(
            update={
                "external_primary_references": ["docs/code-style.md"],
                "route_tradeoffs": [
                    CandidateRouteTradeoff(
                        route_name="Route A (upstream simplification)",
                        benefits="Removes wrapper layer.",
                        inherent_drawbacks="Touches two callers.",
                        failure_boundary="Missing caller migration.",
                        hedging_design="Sweep callers with rg.",
                    ),
                    CandidateRouteTradeoff(
                        route_name="Route B (autonomous boundary)",
                        benefits="Minimal diff.",
                        inherent_drawbacks="Keeps wrapper.",
                        failure_boundary="Long-run drift.",
                        hedging_design="Contract check.",
                    ),
                ],
                "planned_slices": [
                    PlannedMaintenanceSlice(
                        slice_id="slice-1-core",
                        target_modules=["src/core.py"],
                        fast_probe_command="uv run --no-sync pytest tests/test_check_and_maintain.py -k static",
                        expected_net_direction="neutral_refactor",
                    ),
                    PlannedMaintenanceSlice(
                        slice_id="slice-2-follow",
                        target_modules=["src/core.py"],
                        fast_probe_command="uv run --no-sync pytest tests/test_check_and_maintain.py -k maintain",
                        expected_net_direction="net_subtraction",
                    ),
                ],
            }
        )
        validated_plan = validate_scope_and_design_plan(maintainer, good_plan)
        assert len(validated_plan.planned_slices) == 2

        # 2. Provision candidate worktree #1 via `create_maintenance_candidate` and verify orphan scan.
        created = await create_maintenance_candidate(
            name="CoreConsolidation",
            description="Slice candidate worktree",
            repository_path=str(repo_root),
            maintainer=maintainer,
        )
        cid = str(created["candidate_id"])
        worktree_dir = Path(str(created["worktree_path"]))
        write_private_text(worktree_dir / "src" / "core.py", "def run() -> int:\n    return 2\n")
        write_private_text(worktree_dir / "src" / "unused_helper.py", "VALUE = 1\n")
        assert scan_orphan_new_files(worktree_dir) == ["src/unused_helper.py"]
        (worktree_dir / "src" / "unused_helper.py").unlink()

        # 3. Verify `allow_remote_pr_actions=False` blocks `git push` / `gh pr`, `next_slice` relays
        #    cleanly on the intact worktree, and premature `ready_to_settle` is rejected.
        relay_report = SliceExecutionReport(
            action="next_slice",
            candidate_id=cid,
            completed_slice_ids=["slice-1-core"],
            fast_probe_commands_executed=[
                "uv run --no-sync pytest tests/test_check_and_maintain.py -k static"
            ],
            touched_or_reviewed_files=["src/core.py"],
            complete_modules_read=["src/core.py"],
            commands_executed=[
                "uv run --no-sync pytest tests/test_check_and_maintain.py -k static"
            ],
            local_verification_passed=False,
            summary_of_evidence="Completed slice-1-core and passed fast probe.",
        )
        with pytest.raises(ToolError, match="allow_remote_pr_actions=False"):
            validate_slice_execution(
                maintainer,
                relay_report.model_copy(update={"commands_executed": ["git push origin HEAD"]}),
            )

        validated_relay = validate_slice_execution(maintainer, relay_report)
        assert validated_relay.action == "next_slice"
        assert wf.checkpoint.completed_slice_ids == ["slice-1-core"]

        with pytest.raises(ToolError, match="slice-2-follow"):
            validate_slice_execution(
                maintainer,
                relay_report.model_copy(
                    update={
                        "action": "ready_to_settle",
                        "completed_slice_ids": [],
                        "local_verification_passed": True,
                    }
                ),
            )

        briefing = build_slice_relay_turn1_briefing(
            wf,
            candidate_id=cid,
            worktree_path=worktree_dir,
            summary_of_evidence=validated_relay.summary_of_evidence,
        )
        rotated = await wf.rotate_lead_if_needed(
            maintainer,
            next_reasons=("slice_checkpoint_relay",),
            allow_active_worktree_relay=True,
            force_relay=True,
            relay_reason="clean_slice_relay",
            relay_briefing=briefing,
        )
        assert rotated is True
        assert maintainer.state.value == "retired"
        assert wf.saved_lead_agent_name == "maintainer-1-2"
        assert wf.exploration_pool.get(cid).status == "exploring"
        assert (worktree_dir / "src" / "core.py").read_text(encoding="utf-8") == (
            "def run() -> int:\n    return 2\n"
        )

        maintainer = maintainer_cls(
            wf.saved_lead_agent_name,
            wf.workgroups.ensure("maintainers"),
            AgentConfig(harness="pi", model="gpt-5.4"),
            workflow=wf,
        )
        assert isinstance(maintainer, MaintainerAgent)
        maintainer.active_step_name = MaintainStep.IMPLEMENT_SLICE_AND_VERIFY.value
        rendered_handoff = consume_pending_turn1_briefing(maintainer)
        assert rendered_handoff is not None
        assert "slice-1-core" in rendered_handoff and "slice-2-follow" in rendered_handoff

        header = build_maintain_blind_check_header(
            wf,
            change_ledger_headline="Objective change ledger: 1 file (+1/-1)",
            candidate=wf.exploration_pool.get(cid),
            orphan_new_files=[],
        )
        assert "Frozen slices: 1/2 completed" in header

        # 4. Enforce mature/`#0` parent anchor contract on `create_maintenance_candidate`.
        retired_mid = wf.exploration_pool.add(
            ExplorationItem(
                name="RetiredMaintainTry",
                description="Retired worktree",
                parent_exploration_ids=["0"],
                status="retired",
            ),
            task_revision_number=1,
        )
        with pytest.raises(ToolError, match="mature"):
            await create_maintenance_candidate(
                name="AnchorlessChild",
                description="Reject retired-only parent in forersi-maintain.",
                repository_path=str(repo_root),
                parent_exploration_ids=[retired_mid],
                maintainer=maintainer,
            )
        anchored_res = await create_maintenance_candidate(
            name="AnchoredChild",
            description="Branch cleanly from #0 while referencing retired attempt.",
            repository_path=str(repo_root),
            parent_exploration_ids=[retired_mid, "0"],
            maintainer=maintainer,
        )
        assert anchored_res["provisioned_from_parent_id"] == "0"

        # 5. Verify non-compressed in-place `working_register.md` overwrite & `<2s` `verify_local.py --pulse`.
        forersi_root = Path(__file__).resolve().parents[1]
        (sess_dir / "shared").mkdir(parents=True, exist_ok=True)
        detailed_intent = "\n".join(
            f"- Constraint {idx}: preserve exact cross-platform invariant without telegraphic truncation."
            for idx in range(1, 45)
        )
        write_private_text(
            sess_dir / "shared" / "operator_intent.md",
            f"# Operator Charter\n{detailed_intent}\n",
        )
        first_prompt = append_working_register_reminder(
            "Step 1 instructions.",
            sess_dir,
            active_step="implement_slice_and_verify",
            active_member="maintainers/maintainer-1",
            compaction_events=0,
            dynamic_sections=(("Pending Slices", ["- [PENDING] slice-old: legacy draft"]),),
            touched_paths=["src/forersi/workflows/task/default/prompts/explorer/exploration.j2"],
            repository_root=forersi_root,
        )
        assert "<system-reminder>" not in first_prompt
        assert "</system-reminder>" not in first_prompt
        assert "# Live Working Register" in first_prompt
        assert "Before you settle this step:" in first_prompt
        assert str((sess_dir / "shared" / "operator_intent.md").resolve()) in first_prompt
        assert "Constraint 44:" not in first_prompt

        untouched_middle_prompt = append_working_register_reminder(
            "Middle step without touched core surfaces.",
            sess_dir,
            active_step="audit_evidence",
            active_member="maintainers/maintainer-1",
            compaction_events=0,
            repository_root=forersi_root,
        )
        assert "Before you settle this step:" not in untouched_middle_prompt

        second_prompt = append_working_register_reminder(
            "Step 2 instructions.",
            sess_dir,
            active_step="settle_turn",
            active_member="maintainers/maintainer-1",
            compaction_events=1,
            compaction_reanchor_due=True,
            dynamic_sections=(
                ("Pending Slices", ["- [DONE] slice-1", "- [PENDING] slice-2: verify pulse"]),
            ),
            repository_root=forersi_root,
        )
        assert "Before you settle this step:" in second_prompt
        reg_file = working_register_path(sess_dir, "maintainers/maintainer-1")
        disk_register = reg_file.read_text(encoding="utf-8").strip()
        assert "slice-old" not in disk_register
        assert "slice-2: verify pulse" in disk_register
        assert str((sess_dir / "shared" / "operator_intent.md").resolve()) in disk_register
        assert "Constraint 44:" not in disk_register
        assert "compactions=1" in second_prompt

        started = time.perf_counter()
        completed = subprocess.run(
            [
                sys.executable,
                str(forersi_root / "scripts" / "verify_local.py"),
                "--root",
                str(worktree_dir),
                "--pulse",
                "--register-file",
                str(reg_file),
            ],
            capture_output=True,
            text=True,
            timeout=15.0,
            check=False,
        )
        elapsed = time.perf_counter() - started
        assert completed.returncode == 0, completed.stderr
        assert elapsed < 2.0
        assert "ForeRSI Fast Pulse" in completed.stdout
        assert str((sess_dir / "shared" / "operator_intent.md").resolve()) in completed.stdout
        assert "Zero-Caller Orphan New Python Files" in completed.stdout
        await wf.close_workflow()
