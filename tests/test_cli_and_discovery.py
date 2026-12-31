# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""CLI parsing, exit-code-2 boundary validation, AST workflow discovery, and package hygiene tests."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

import pytest

import forersi
import forersi.workflows as forersi_workflows
from forersi.cli.parser import parse_args
from forersi.utils.paths import write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool.starter_tasks import (
    available_builtin_task_names,
    resolve_task_path,
)
from forersi.workflow_runtimes.loader import discover_builtin_workflows, load_workflow_class
from forersi.workflow_runtimes.workflow_check.hygiene import check_workflow_hygiene

from .conftest import ForersiSandbox

__all__ = [
    "test_builtin_starter_tasks_and_hygiene",
    "test_builtin_workflow_ast_discovery_and_lazy_exports",
    "test_cli_boundary_validation_exit_code_two",
    "test_cli_check_parsing_and_boundary_validation",
    "test_cli_console_entrypoints_and_version",
    "test_cli_reference_and_detach_parsing",
]


def test_cli_console_entrypoints_and_version(isolated_forersi_sandbox: ForersiSandbox) -> None:
    """Verify `forersi`, `fore-rsi`, and `frsi` scripts match package metadata version and `--help`."""
    dist_version = distribution("forersi").version
    if expected_version := os.environ.get("FORERSI_EXPECT_VERSION", "").strip():
        assert dist_version == expected_version
    version_res = isolated_forersi_sandbox.run_cli(["--version"])
    assert version_res.returncode == 0
    assert version_res.stdout.strip() == f"forersi {dist_version}"

    help_with_incomplete_ref = isolated_forersi_sandbox.run_cli(["--help", "--reference"])
    assert help_with_incomplete_ref.returncode == 0
    assert "usage:" in help_with_incomplete_ref.stdout.lower()

    scripts_dir = Path(sys.executable).parent
    for cli_name in ("forersi", "fore-rsi", "frsi"):
        exe_path = scripts_dir / (f"{cli_name}.exe" if os.name == "nt" else cli_name)
        assert exe_path.is_file(), f"Missing installed CLI entrypoint: {exe_path}"
        proc = subprocess.run(
            [str(exe_path), "--version"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15.0,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        assert proc.returncode == 0
        assert proc.stdout.strip() == f"forersi {dist_version}"


@pytest.mark.parametrize(
    "bad_args",
    [
        ["list", "--task", "nonexistent.md"],
        ["list", "--cache-dir", "unused-cache"],
        ["list", "--reference", "prior-a"],
        ["list", "--attach-inner", "prior-a"],
        ["resume", "--session", "prior-b", "--reference", "prior-a"],
        ["resume", "--session", "prior-b", "--attach-inner", "prior-a"],
        ["run", "--session", "same", "--reference", "same"],
        ["run", "--session", "same", "--attach-inner", "same"],
        ["run", "--workflow", "task-default", "--session", "s2", "--attach-inner", "s1"],
        ["list", "--detach"],
        ["stop", "--detach", "--session", "prior-a"],
        ["delete", "--detach", "--session", "prior-a"],
        ["run", "--reference"],
        ["run", "--reference="],
        ["run", "--reference", "s1", "--reference"],
        ["run", "--reference", "--reference", "s2"],
        ["run", "--reference=s1", "--reference", " , "],
        ["run", "--static-only"],
        ["run", "--allow-risk"],
        ["check", "--session", "s1"],
        ["check", "--ssh", "remote-box"],
        ["check", "--attach-inner", "prior-a"],
        ["check", "--max-attempts", "2"],
        ["check", "--elastic-slots"],
    ],
)
def test_cli_boundary_validation_exit_code_two(
    isolated_forersi_sandbox: ForersiSandbox,
    bad_args: list[str],
) -> None:
    """Reject conflicting or incomplete CLI flag combinations with exit status 2 and zero disk writes."""
    res = isolated_forersi_sandbox.run_cli(bad_args)
    assert res.returncode == 2
    assert not list(isolated_forersi_sandbox.output_dir.iterdir())


def test_cli_reference_and_detach_parsing(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Coalesce `--reference` arguments and validate `--attach-inner` decoupling boundaries."""
    import json

    parsed_multi = parse_args(["--session", "exp-v2", "--reference", "s1", "s2"])
    parsed_repeat = parse_args(["--session", "exp-v2", "--reference", "s1", "--reference", "s2"])
    parsed_comma = parse_args(["--session", "exp-v2", "--reference", "s1,s2,s1"])
    parsed_dash = parse_args(["--session", "exp-v2", "--reference=s1", "--reference=-exp"])

    assert parsed_multi.workflow.workflow_name == "rsi-default"
    assert parsed_multi.workflow.references == ("s1", "s2")
    assert parsed_repeat.workflow.references == ("s1", "s2")
    assert parsed_comma.workflow.references == ("s1", "s2")
    assert parsed_dash.workflow.references == ("s1", "-exp")

    detach_run = parse_args(
        ["run", "--detach", "--session", "child-run", "--workflow", "rsi-default"]
    )
    detach_resume = parse_args(["resume", "--detach", "--session", "child-run"])
    assert detach_run.detach is True
    assert detach_run.workflow.workflow_name == "rsi-default"
    assert detach_resume.detach is True
    assert detach_resume.session_action == "resume"

    # `--attach-inner`: accept existing Task-layer session (auto-inheriting source_task.md on --detach),
    # and reject recursive rsi-default, sidecar, or --reference overlap.
    inner_dir = isolated_forersi_sandbox.output_dir / "midrun-task"
    (inner_dir / "runtime" / "task").mkdir(parents=True)
    write_private_text(
        inner_dir / "runtime" / "workflow.json",
        json.dumps(
            {
                "session_name": "midrun-task",
                "workflow_name": "task-default",
                "workflow_spec": "task-default",
                "state": "stopped",
            }
        )
        + "\n",
    )
    source_task = inner_dir / "runtime" / "task" / "source_task.md"
    write_private_text(source_task, "# Existing Layer-1 Task\n")

    parsed_attach = parse_args(
        [
            "run",
            "--detach",
            "--workflow",
            "rsi-default",
            "--session",
            "fresh-outer",
            "--output-dir",
            str(isolated_forersi_sandbox.output_dir),
            "--attach-inner",
            "midrun-task",
        ]
    )
    assert parsed_attach.workflow.attach_inner == str(inner_dir.resolve())
    assert parsed_attach.workflow.task == source_task.resolve()

    with pytest.raises(SystemExit) as overlap_exc:
        parse_args(
            [
                "run",
                "--session",
                "fresh-outer",
                "--output-dir",
                str(isolated_forersi_sandbox.output_dir),
                "--attach-inner",
                "midrun-task",
                "--reference",
                "midrun-task",
            ]
        )
    assert overlap_exc.value.code == 2

    bad_rsi_dir = isolated_forersi_sandbox.output_dir / "other-rsi"
    (bad_rsi_dir / "runtime").mkdir(parents=True)
    write_private_text(
        bad_rsi_dir / "runtime" / "workflow.json",
        json.dumps(
            {
                "session_name": "other-rsi",
                "workflow_name": "rsi-default",
                "workflow_spec": "rsi-default",
                "state": "stopped",
            }
        )
        + "\n",
    )
    with pytest.raises(SystemExit) as recursive_exc:
        parse_args(
            [
                "run",
                "--session",
                "fresh-outer",
                "--output-dir",
                str(isolated_forersi_sandbox.output_dir),
                "--attach-inner",
                "other-rsi",
            ]
        )
    assert recursive_exc.value.code == 2


def test_cli_check_parsing_and_boundary_validation(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Parse `forersi check` options cleanly and run `--static-only` with exit code 0 and zero API spend."""
    parsed = parse_args(
        [
            "check",
            "--workflow",
            "forersi-maintain",
            "--task",
            "house-prices-cpu",
            "--static-only",
        ]
    )
    assert parsed.session_action == "check"
    assert parsed.workflow.workflow_name == "forersi-maintain"
    assert parsed.static_only is True

    parsed_detach = parse_args(["check", "--detach", "--allow-risk", "--workflow", "task-default"])
    assert parsed_detach.session_action == "check"
    assert parsed_detach.detach is True
    assert parsed_detach.allow_risk is True
    assert parsed_detach.workflow.workflow_name == "task-default"

    cli_res = isolated_forersi_sandbox.run_cli(
        ["check", "--workflow", "forersi-maintain", "--static-only"]
    )
    assert cli_res.returncode == 0
    assert "PASSED" in cli_res.stdout
    assert not list(isolated_forersi_sandbox.output_dir.iterdir())


def test_builtin_workflow_ast_discovery_and_lazy_exports() -> None:
    """Discover all 9 built-in workflows via AST without eager imports and match lazy package exports."""
    discovered = discover_builtin_workflows()
    expected = {
        "task-default": forersi.TaskDefaultWorkflow,
        "task-inference": forersi.TaskInferenceWorkflow,
        "rsi-default": forersi.RsiDefaultWorkflow,
        "forersi-maintain": forersi.ForersiMaintainWorkflow,
        "sidecar-checker": forersi.SidecarCheckerWorkflow,
        "sidecar-watchdog": forersi.SidecarWatchdogWorkflow,
        "sidecar-knowledge-live": forersi.SidecarKnowledgeLiveWorkflow,
        "sidecar-knowledge-distill": forersi.SidecarKnowledgeDistillWorkflow,
        "sidecar-knowledge-survey": forersi.SidecarKnowledgeSurveyWorkflow,
    }
    assert set(discovered) == set(expected)
    for wf_name, expected_cls in expected.items():
        assert load_workflow_class(wf_name) is expected_cls
        assert getattr(forersi_workflows, expected_cls.__name__) is expected_cls


def test_builtin_starter_tasks_and_hygiene(isolated_forersi_sandbox: ForersiSandbox) -> None:
    """Resolve packaged starter tasks (`house-prices-cpu*`) and detect mechanical hygiene defects."""
    starters = available_builtin_task_names()
    assert "house-prices-cpu" in starters
    for name in ("house-prices-cpu", "house-prices-cpu_zh"):
        resolved = resolve_task_path(Path(name))
        assert resolved is not None and resolved.is_file()

    pkg_dir = isolated_forersi_sandbox.root / "bad-pkg"
    pkg_dir.mkdir()
    write_private_text(pkg_dir / "mod.py", '__all__ = ["missing_symbol"]\nx = 1\n')
    write_private_text(pkg_dir / "bad.j2", "{% if unclosed %}\n")
    ghost = pkg_dir / "ghost_subpkg" / "__pycache__"
    ghost.mkdir(parents=True)
    write_private_text(ghost / "stale.pyc", "x")

    report = check_workflow_hygiene(pkg_dir)
    joined = "\n".join(report.violations)
    assert "missing_symbol" in joined
    assert "invalid Jinja2 syntax" in joined
    assert "ghost_subpkg" in joined
