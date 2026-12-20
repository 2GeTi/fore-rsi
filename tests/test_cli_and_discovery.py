# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""CLI parsing, exit-code-2 boundary validation, AST workflow discovery, and OS primitive tests."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

import psutil
import pytest
from pydantic import TypeAdapter

import forersi
from forersi.cli.parser import parse_args
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import replace_path, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS, process_create_time
from forersi.workflow_runtimes.hygiene import check_workflow_hygiene
from forersi.workflow_runtimes.loader import discover_builtin_workflows, load_workflow_class
from forersi.workflow_runtimes.starter_tasks import available_builtin_task_names, resolve_task_path
from forersi.workflow_runtimes.types import RequiredText, SingleLineText

from .conftest import ForersiSandbox

__all__ = [
    "test_atomic_replace_path_and_process_primitives",
    "test_builtin_starter_tasks_and_hygiene",
    "test_builtin_workflow_ast_discovery_and_lazy_exports",
    "test_cli_boundary_validation_exit_code_two",
    "test_cli_console_entrypoints_and_version",
    "test_cli_reference_and_detach_parsing",
    "test_pydantic_text_constraints",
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
        ["resume", "--session", "prior-b", "--reference", "prior-a"],
        ["run", "--session", "same", "--reference", "same"],
        ["list", "--detach"],
        ["stop", "--detach", "--session", "prior-a"],
        ["delete", "--detach", "--session", "prior-a"],
        ["run", "--reference"],
        ["run", "--reference="],
        ["run", "--reference", "s1", "--reference"],
        ["run", "--reference", "--reference", "s2"],
        ["run", "--reference=s1", "--reference", " , "],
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


def test_cli_reference_and_detach_parsing() -> None:
    """Coalesce positional, repeated, comma-separated, and `-`-prefixed `--reference` arguments."""
    parsed_multi = parse_args(["--session", "exp-v2", "--reference", "s1", "s2"])
    parsed_repeat = parse_args(["--session", "exp-v2", "--reference", "s1", "--reference", "s2"])
    parsed_comma = parse_args(["--session", "exp-v2", "--reference", "s1,s2,s1"])
    parsed_dash = parse_args(["--session", "exp-v2", "--reference=s1", "--reference=-exp"])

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


def test_builtin_workflow_ast_discovery_and_lazy_exports() -> None:
    """Discover all 7 built-in workflows via AST without eager imports and match lazy package exports."""
    discovered = discover_builtin_workflows()
    expected = {
        "task-default": forersi.TaskDefaultWorkflow,
        "task-inference": forersi.TaskInferenceWorkflow,
        "rsi-default": forersi.RsiDefaultWorkflow,
        "forersi-maintain": forersi.ForersiMaintainWorkflow,
        "sidecar-checker": forersi.SidecarCheckerWorkflow,
        "sidecar-watchdog": forersi.SidecarWatchdogWorkflow,
        "sidecar-knowledge": forersi.SidecarKnowledgeWorkflow,
    }
    assert set(discovered) == set(expected)
    for wf_name, expected_cls in expected.items():
        assert load_workflow_class(wf_name) is expected_cls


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


def test_pydantic_text_constraints() -> None:
    """Normalize line breaks in `SingleLineText` and reject empty or control-character strings."""
    assert BASELINE_ID == "0"
    single = TypeAdapter(SingleLineText)
    req = TypeAdapter(RequiredText)
    assert single.validate_python("  line 1\n  line\t2\r\nline 3  ") == "line 1 line 2 line 3"
    assert req.validate_python("  hello\nworld  ") == "hello\nworld"
    with pytest.raises(ValueError):
        single.validate_python("   \n\t  ")
    with pytest.raises(ValueError):
        single.validate_python("bad\x00byte")


def test_atomic_replace_path_and_process_primitives(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Verify atomic `replace_path` overwrites and `process_create_time` stability."""
    src = isolated_forersi_sandbox.root / "src.txt"
    dst = isolated_forersi_sandbox.root / "dst.txt"
    write_private_text(src, "updated\n")
    write_private_text(dst, "old\n")
    replace_path(src, dst)
    assert not src.exists()
    assert dst.read_text(encoding="utf-8") == "updated\n"

    expected_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    assert expected_flags == BACKGROUND_PROCESS_FLAGS
    proc = psutil.Process(os.getpid())
    created = process_create_time(proc)
    assert isinstance(created, float) and created > 0.0
    assert process_create_time(proc) == created
