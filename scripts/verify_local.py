#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-command local/remote verification and repo-hygiene script for ForeRSI.

Shared by `.agents/skills/forersi-maintain/SKILL.md` and `--workflow forersi-maintain`.

Usage:
    uv run --no-sync python scripts/verify_local.py                      # auto-offload to configured remote server or serialized local verify
    uv run --no-sync python scripts/verify_local.py --remote <ssh-host>  # sync worktree to remote server and run parallel verification
    uv run --no-sync python scripts/verify_local.py --local              # force serialized local verification with RAM/disk guards
    uv run --no-sync python scripts/verify_local.py --full-terminal      # force 3-OS terminal clippy and cargo test even when terminal/ is unchanged
    uv run --no-sync python scripts/verify_local.py --all-probes         # force running all knowledge/**/verify_probe.py probes even when knowledge/ is unchanged
    uv run --no-sync python scripts/verify_local.py --skip-wheel-e2e     # pre-commit only (fast check)
    uv run --no-sync python scripts/verify_local.py --hygiene-only       # pre-commit repo hygiene hook
    uv run --no-sync python scripts/verify_local.py --knowledge-probes-only  # run all pure-CPU knowledge/**/verify_probe.py probes
    uv run --no-sync python scripts/verify_local.py --pulse              # <2s host watermark, live register, base->current footprint & standards
    uv run --no-sync python scripts/verify_local.py --pulse --export-handoff tmp/handoff.md
"""

from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import hashlib
import importlib.util
import json
import os
import posixpath
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

BOOTSTRAPPED_ENV_VAR = "FORERSI_VERIFY_LOCAL_BOOTSTRAPPED"
VERIFY_LOCK_HELD_ENV_VAR = "FORERSI_VERIFY_LOCAL_LOCK_HELD"
VERIFY_REMOTE_ACTIVE_ENV_VAR = "FORERSI_VERIFY_REMOTE_ACTIVE"
VERIFY_LOCK_TIMEOUT_SECONDS = 3600.0
DEFAULT_LOCAL_CARGO_JOBS = "2"
DEFAULT_REMOTE_CARGO_JOBS = "24"
DEFAULT_REMOTE_PYTEST_MAX_WORKERS = 16
MAX_AGENTS_MD_BYTES = 23_500
SPDX_MARKER = "SPDX-License-Identifier: Apache-2.0"

TERMINAL_PRECOMMIT_HOOKS = ("forersi-terminal-format", "forersi-terminal-clippy")
TERMINAL_TRIGGER_PREFIXES: tuple[str, ...] = (
    "terminal/",
    "docs/assets/",
    "setup.py",
    "pyproject.toml",
    "MANIFEST.in",
    "uv.lock",
    ".pre-commit-config.yaml",
    ".github/workflows/ci.yaml",
    ".github/workflows/release.yaml",
)
KNOWLEDGE_TRIGGER_PREFIXES: tuple[str, ...] = (
    "knowledge/",
    "scripts/verify_local.py",
    ".github/workflows/ci.yaml",
)
KNOWLEDGE_PROBE_TIMEOUT_SECONDS = 15.0
RSYNC_EXCLUDES: tuple[str, ...] = (
    "/.git",
    "/.venv",
    "/dist",
    "/build",
    "/_site",
    "*.egg-info",
    "/outputs",
    "/cache",
    "/local",
    "/tmp",
    "/tasks/local",
    "*.local.md",
    "/terminal/target",
    "/terminal/vendor/libghostty-vt/.zig-cache",
    "__pycache__",
    ".ruff_cache",
    ".pytest_cache",
    ".DS_Store",
    ".idea",
    "node_modules",
    ".astro",
    "*.tgz",
)
FORBIDDEN_REMOTE_ROOT_PREFIXES: tuple[str, ...] = (
    "/home",
    "/root",
    "/tmp",
    "/var/tmp",
    "/dev",
    "/proc",
    "/sys",
    "/etc",
    "/usr",
    "/var/log",
)


@dataclass(frozen=True)
class RemoteVerifyTarget:
    """SSH host and shared large-partition root used for parallel remote verification."""

    host: str
    remote_root: str
    explicit: bool


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run repo hygiene or full local/remote verification."""
    raw_arguments = list(argv) if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(
        prog="verify_local",
        description="Run ForeRSI repo hygiene or full local/remote verification (pre-commit + wheel + E2E).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (default: enclosing ForeRSI repo).",
    )
    parser.add_argument(
        "--hygiene-only",
        action="store_true",
        help="Run only exact repo hygiene checks (used by pre-commit).",
    )
    parser.add_argument(
        "--knowledge-probes-only",
        action="store_true",
        help="Run all pure-CPU knowledge/**/verify_probe.py probes and exit.",
    )
    parser.add_argument(
        "--all-probes",
        action="store_true",
        help="Force running all knowledge/**/verify_probe.py probes even when knowledge/ is unchanged.",
    )
    parser.add_argument(
        "--skip-wheel-e2e",
        action="store_true",
        help="Run pre-commit checks without rebuilding the wheel or running isolated E2E.",
    )
    parser.add_argument(
        "--full-terminal",
        action="store_true",
        help="Force 3-OS terminal rustfmt, clippy, and cargo test --locked even when terminal/ is unchanged.",
    )
    parser.add_argument(
        "--remote",
        type=str,
        default=None,
        help="SSH host for parallel remote verification (or configure ~/.config/forersi/verify_remote.json).",
    )
    parser.add_argument(
        "--remote-root",
        type=str,
        default=None,
        help="Shared large-partition root on --remote (e.g. /export/<host>/<user>).",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Force serialized local execution even when a remote verification host is configured.",
    )
    parser.add_argument(
        "--pulse",
        action="store_true",
        help="Run a <2s zero-token pulse dump: host context watermark, live working register, base->current file line counts, orphan new files, and matched topic standard paths.",
    )
    parser.add_argument(
        "--register-file",
        type=Path,
        default=None,
        help="Explicit working register Markdown path for --pulse (defaults to <git-dir>/forersi_register.md or runtime/working_register.md).",
    )
    parser.add_argument(
        "--export-handoff",
        type=Path,
        default=None,
        help="Export a deterministic zero-LLM Turn-1 slice handoff Markdown bundle to this path.",
    )
    parsed = parser.parse_args(raw_arguments)
    resolved_root = parsed.root.expanduser().resolve()

    if parsed.pulse or parsed.export_handoff is not None:
        bootstrap_code = ensure_worktree_dependencies_installed(
            resolved_root,
            raw_arguments=raw_arguments,
        )
        if bootstrap_code is not None:
            return bootstrap_code
        return run_fast_pulse_check(
            resolved_root,
            register_file=parsed.register_file,
            export_handoff_path=parsed.export_handoff,
            emit_pulse_stdout=parsed.pulse or parsed.export_handoff is None,
        )

    if parsed.hygiene_only:
        bootstrap_code = ensure_worktree_dependencies_installed(
            resolved_root,
            raw_arguments=raw_arguments,
        )
        if bootstrap_code is not None:
            return bootstrap_code
        violations = check_repo_hygiene(resolved_root)
        if violations:
            sys.stderr.write(f"Repo hygiene failed ({len(violations)} violation(s)):\n")
            for violation in violations[:40]:
                sys.stderr.write(f"  - {violation}\n")
            return 1
        sys.stdout.write("Repo hygiene checks passed.\n")
        return 0

    if parsed.knowledge_probes_only:
        bootstrap_code = ensure_worktree_dependencies_installed(
            resolved_root,
            raw_arguments=raw_arguments,
        )
        if bootstrap_code is not None:
            return bootstrap_code
        return 0 if run_knowledge_verify_probes(resolved_root) else 1

    return run_full_local_verification(
        resolved_root,
        raw_arguments=raw_arguments,
        skip_wheel_e2e=parsed.skip_wheel_e2e,
        force_full_terminal=parsed.full_terminal,
        force_all_probes=parsed.all_probes,
        remote_host=parsed.remote,
        remote_root=parsed.remote_root,
        force_local=parsed.local,
    )


def run_full_local_verification(
    repository_root: Path,
    *,
    raw_arguments: Sequence[str] = (),
    skip_wheel_e2e: bool = False,
    force_full_terminal: bool = False,
    force_all_probes: bool = False,
    remote_host: str | None = None,
    remote_root: str | None = None,
    force_local: bool = False,
) -> int:
    """Offload verification to a configured remote server in parallel, or run serialized locally.

    Verification lifecycle:
        resolve_remote_target + has_terminal_or_packaging_changes + has_knowledge_changes
          +-- remote configured & SSH reachable --> run_remote_verification (parallel /dev/shm + shared cache)
          +-- explicit --remote unreachable     --> fail immediately (exit code 1)
          +-> local or offline fallback         --> ensure_worktree_dependencies_installed
                                                    --> acquire_global_verify_lock (<repo>/tmp/forersi-verify-local-<hostname>.lock)
                                                    --> pre-commit + conditional cargo test & knowledge probes + clean-room wheel + twine + pytest tests/
                                                    --> cleanup_temporary_build_dirs + clean-tree check
    """
    resolved_root = repository_root.expanduser().resolve()
    include_terminal_hooks = has_terminal_or_packaging_changes(
        resolved_root,
        force_full_terminal=force_full_terminal,
    )
    include_knowledge_probes = has_knowledge_changes(
        resolved_root,
        force_all_probes=force_all_probes,
    )
    remote_target = resolve_remote_target(
        explicit_host=remote_host,
        explicit_root=remote_root,
        force_local=force_local,
    )
    if remote_target is not None:
        if probe_ssh_reachable(remote_target.host):
            return run_remote_verification(
                resolved_root,
                remote_target,
                skip_wheel_e2e=skip_wheel_e2e,
                include_terminal_hooks=include_terminal_hooks,
                include_knowledge_probes=include_knowledge_probes,
            )
        if remote_target.explicit:
            sys.stderr.write(
                f"FAILED [verify-remote] SSH target `{remote_target.host}` is unreachable.\n"
            )
            return 1
        sys.stdout.write(
            f"==> [verify-remote] `{remote_target.host}` offline; falling back to serialized local verification.\n"
        )
        sys.stdout.flush()

    bootstrap_code = ensure_worktree_dependencies_installed(
        resolved_root,
        raw_arguments=raw_arguments,
        force_local_reexec=True,
    )
    if bootstrap_code is not None:
        return bootstrap_code

    with acquire_global_verify_lock(resolved_root):
        tmp_parent = resolve_local_verify_tmp_root(resolved_root)
        tmp_parent.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(
                prefix="verify-state-",
                dir=tmp_parent,
            ) as state_sandbox:
                isolated_xdg_state = Path(state_sandbox).resolve() / "xdg-state"
                isolated_xdg_state.mkdir(parents=True, exist_ok=True)
                verify_env = build_verification_env(
                    include_terminal_hooks=include_terminal_hooks,
                    isolated_xdg_state_home=isolated_xdg_state,
                )
                if not include_terminal_hooks:
                    scope_label = (
                        "remote" if os.environ.get(VERIFY_REMOTE_ACTIVE_ENV_VAR) == "1" else "local"
                    )
                    sys.stdout.write(
                        f"==> [pre-commit] terminal/ and packaging manifests unchanged vs origin/main; "
                        f"skipping {scope_label} 3-OS cargo clippy and cargo test (pass --full-terminal to force).\n"
                    )
                    sys.stdout.flush()
                try:
                    if not run_step(
                        "pre-commit",
                        ("uvx", "pre-commit", "run", "--all-files", "--show-diff-on-failure"),
                        cwd=resolved_root,
                        env=verify_env,
                    ):
                        return 1

                    if (
                        include_terminal_hooks
                        and (resolved_root / "terminal" / "Cargo.toml").is_file()
                        and not run_step(
                            "cargo-test",
                            ("cargo", "test", "--locked"),
                            cwd=resolved_root / "terminal",
                            env=verify_env,
                        )
                    ):
                        return 1

                    if include_knowledge_probes and not run_knowledge_verify_probes(resolved_root):
                        return 1

                    if not skip_wheel_e2e and not run_wheel_and_e2e_steps(
                        resolved_root,
                        verify_env=verify_env,
                    ):
                        return 1
                finally:
                    cleanup_temporary_build_dirs(resolved_root)
        finally:
            prune_empty_local_tmp_root(tmp_parent, resolved_root)

    stray = list_stray_build_artifacts(resolved_root)
    if stray:
        sys.stderr.write(f"FAILED [clean-tree] leftover build artifacts: {stray}\n")
        return 1
    sys.stdout.write("\nAll local verification checks passed.\n")
    return 0


def run_fast_pulse_check(
    resolved_root: Path,
    *,
    register_file: Path | None = None,
    export_handoff_path: Path | None = None,
    emit_pulse_stdout: bool = True,
) -> int:
    """Print `<2s` zero-token host context watermark, register, `base -> current` footprint, and standards."""
    target_src_dir = resolved_root / "src"
    if target_src_dir.is_dir() and str(target_src_dir) not in sys.path:
        sys.path.insert(0, str(target_src_dir))

    from forersi.workflow_runtimes.monitoring.session_snapshot import (
        compute_touched_file_line_deltas,
    )

    base_ref = resolve_git_merge_base(resolved_root)
    diff_target = base_ref or "HEAD"
    diff_stat = ""
    changed_rel_paths: list[str] = []
    if shutil.which("git") is not None and (resolved_root / ".git").exists():
        stat_proc = subprocess.run(
            ["git", "diff", "--stat", diff_target],
            cwd=str(resolved_root),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            creationflags=subprocess_background_flags(),
        )
        if stat_proc.returncode == 0:
            diff_stat = stat_proc.stdout.strip()
        diff_names = (
            run_git_nul_paths(resolved_root, "diff", "-z", "--name-only", diff_target) or []
        )
        untracked_names = (
            run_git_nul_paths(
                resolved_root,
                "ls-files",
                "-z",
                "--others",
                "--exclude-standard",
            )
            or []
        )
        changed_rel_paths = sorted({*diff_names, *untracked_names})

    deltas = compute_touched_file_line_deltas(
        resolved_root,
        diff_target=diff_target,
        changed_rel_paths=changed_rel_paths,
    )
    lines = [
        "# ForeRSI Fast Pulse",
        f"Base ref: {diff_target} | Changed files: {len(changed_rel_paths)}",
    ]
    if diff_stat:
        lines.append(diff_stat)
    for rel, base_n, cur_n, tag in deltas[:24]:
        lines.append(f"  {rel}: {base_n} -> {cur_n} ({cur_n - base_n:+d}, {tag})")
    if register_file is not None and register_file.is_file():
        lines.extend(["", register_file.read_text(encoding="utf-8", errors="replace").strip()])
    summary_text = "\n".join(lines).rstrip() + "\n"
    if export_handoff_path is not None:
        export_handoff_path.parent.mkdir(parents=True, exist_ok=True)
        export_handoff_path.write_text(summary_text, encoding="utf-8")
    if emit_pulse_stdout:
        print(summary_text, end="")
    return 0


def check_repo_hygiene(root_directory: Path) -> list[str]:
    """Run workflow-neutral hygiene plus ForeRSI-repo mechanical checks (SPDX, AGENTS.md size, EN/ZH pairs)."""
    resolved_root = root_directory.expanduser().resolve()
    target_src_dir = resolved_root / "src"
    if target_src_dir.is_dir() and str(target_src_dir) not in sys.path:
        sys.path.insert(0, str(target_src_dir))

    from forersi.workflow_runtimes.workflow_check.hygiene import check_workflow_hygiene

    violations: list[str] = []
    python_and_template_targets = [
        target
        for rel in ("src/forersi", "scripts", "tests", "knowledge")
        if (target := (resolved_root / rel)).exists()
    ]
    hygiene_report = check_workflow_hygiene(
        resolved_root,
        target_paths=python_and_template_targets,
        knowledge_source="builtin",
    )
    violations.extend(hygiene_report.violations)

    agents_guide = resolved_root / "AGENTS.md"
    if agents_guide.is_file():
        agents_bytes = agents_guide.stat().st_size
        if agents_bytes > MAX_AGENTS_MD_BYTES:
            violations.append(
                f"`AGENTS.md` is {agents_bytes} bytes (>{MAX_AGENTS_MD_BYTES}-byte harness "
                "Turn-1 rule-injection limit); keep deep standards in linked `docs/` files."
            )

    violations.extend(check_spdx_headers(resolved_root))
    violations.extend(check_packaged_knowledge_card_sizes(resolved_root))
    violations.extend(check_forbidden_matplotlib_imports(resolved_root))
    violations.extend(check_builtin_workflow_readmes(resolved_root))
    violations.extend(check_bilingual_counterparts(resolved_root))
    if (resolved_root / "src" / "forersi" / "workflows").is_dir():
        from forersi.workflow_runtimes.workflow_check import verify_all_builtin_workflows

        for bundle in verify_all_builtin_workflows().values():
            violations.extend(bundle.violations)
    return violations


def check_packaged_knowledge_card_sizes(resolved_root: Path) -> list[str]:
    """Enforce the 25 KiB UTF-8 byte cap on packaged `knowledge/` cards."""
    max_card_bytes = 25 * 1024
    kb_root = resolved_root / "knowledge"
    if not kb_root.is_dir():
        return []
    violations: list[str] = []
    for md_path in sorted(kb_root.rglob("*.md")):
        if md_path.name in ("index.md", "code_refs.md", "README.md"):
            continue
        size = md_path.stat().st_size
        if size > max_card_bytes:
            rel = md_path.relative_to(resolved_root).as_posix()
            violations.append(
                f"Packaged knowledge card `{rel}` is {size} UTF-8 bytes (>{max_card_bytes} limit); "
                "trim prose or move long snippets into companion `code_refs.md`."
            )
    return violations


def check_forbidden_matplotlib_imports(resolved_root: Path) -> list[str]:
    """Forbid importing `matplotlib` in main-process modules and `ui/tui/` (must stay in `reporting/`)."""
    from forersi.workflow_runtimes.workflow_check.hygiene import has_excluded_directory

    package_root = resolved_root / "src" / "forersi"
    if not package_root.is_dir():
        return []

    violations: list[str] = []
    for py_file in sorted(package_root.rglob("*.py")):
        if not py_file.is_file() or has_excluded_directory(py_file, relative_to=resolved_root):
            continue
        rel_path = py_file.relative_to(resolved_root).as_posix()
        if rel_path.startswith("src/forersi/reporting/"):
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel_path)
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "matplotlib" or alias.name.startswith("matplotlib."):
                        violations.append(
                            f"`{rel_path}:{node.lineno}` imports `{alias.name}`; "
                            "main process and `ui/tui/` must not import `matplotlib` directly "
                            "(isolate chart rendering inside `src/forersi/reporting/`)."
                        )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "matplotlib" or module.startswith("matplotlib."):
                    violations.append(
                        f"`{rel_path}:{node.lineno}` imports from `{module}`; "
                        "main process and `ui/tui/` must not import `matplotlib` directly "
                        "(isolate chart rendering inside `src/forersi/reporting/`)."
                    )
    return violations


def check_spdx_headers(resolved_root: Path) -> list[str]:
    """Verify Apache-2.0 SPDX headers on ForeRSI-owned Python, Rust, and documentation files."""
    from forersi.workflow_runtimes.workflow_check.hygiene import has_excluded_directory

    violations: list[str] = []
    scan_specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("src/forersi", (".py",)),
        ("scripts", (".py",)),
        ("tests", (".py",)),
        ("docs", (".md",)),
        ("knowledge", (".md", ".py")),
        ("src/forersi/workflow_runtimes/standards", (".md",)),
        ("terminal/src/client/shell/render/sidebar_fore_rsi", (".rs",)),
    )
    explicit_spdx_files: tuple[str, ...] = ("terminal/src/app/agents/workflow_panes.rs",)
    candidates: list[tuple[Path, str]] = []
    for rel_file in explicit_spdx_files:
        file_path = resolved_root / rel_file
        if not file_path.is_file():
            violations.append(
                f"SPDX check target `{rel_file}` does not exist on disk; update `scripts/verify_local.py`."
            )
            continue
        candidates.append((file_path, rel_file))
    for rel_dir, suffixes in scan_specs:
        base_dir = resolved_root / rel_dir
        if not base_dir.is_dir():
            violations.append(
                f"SPDX scan directory `{rel_dir}` does not exist on disk; update `scripts/verify_local.py`."
            )
            continue
        for file_path in sorted(base_dir.rglob("*")):
            if (
                not file_path.is_file()
                or file_path.suffix not in suffixes
                or file_path.name.endswith(".local.md")
                or has_excluded_directory(file_path, relative_to=resolved_root)
            ):
                continue
            rel_path = file_path.relative_to(resolved_root).as_posix()
            if "/vendor/" in f"/{rel_path}" or rel_path.startswith("terminal/vendor/"):
                continue
            candidates.append((file_path, rel_path))

    src_package_root = resolved_root / "src" / "forersi"
    if src_package_root.is_dir():
        for readme_path in sorted(src_package_root.rglob("README.md")):
            if not readme_path.is_file() or has_excluded_directory(
                readme_path, relative_to=resolved_root
            ):
                continue
            rel_parts = readme_path.relative_to(resolved_root).parts
            if "templates" in rel_parts:
                continue
            candidates.append((readme_path, readme_path.relative_to(resolved_root).as_posix()))

    seen_rel_paths: set[str] = set()
    for file_path, rel_path in candidates:
        if rel_path in seen_rel_paths:
            continue
        seen_rel_paths.add(rel_path)
        try:
            head = "\n".join(file_path.read_text(encoding="utf-8").splitlines()[:8])
        except (OSError, UnicodeDecodeError):
            continue
        if SPDX_MARKER not in head:
            violations.append(f"`{rel_path}` is missing `{SPDX_MARKER}` header.")
    return violations


def check_builtin_workflow_readmes(resolved_root: Path) -> list[str]:
    """Verify every built-in workflow package under `src/forersi/workflows/` maintains a sibling `README.md`."""
    from forersi.workflow_runtimes.workflow_check.hygiene import has_excluded_directory

    workflows_root = resolved_root / "src" / "forersi" / "workflows"
    if not workflows_root.is_dir():
        return []
    violations: list[str] = []
    for workflow_file in sorted(workflows_root.rglob("workflow.py")):
        if not workflow_file.is_file() or has_excluded_directory(
            workflow_file, relative_to=resolved_root
        ):
            continue
        rel_parts = workflow_file.relative_to(resolved_root).parts
        if "templates" in rel_parts:
            continue
        readme_path = workflow_file.parent / "README.md"
        rel_readme = readme_path.relative_to(resolved_root).as_posix()
        if not readme_path.is_file():
            violations.append(f"Built-in workflow package is missing `{rel_readme}`.")
            continue
        try:
            if not readme_path.read_text(encoding="utf-8").strip():
                violations.append(f"Built-in workflow `{rel_readme}` must not be empty.")
        except (OSError, UnicodeDecodeError):
            violations.append(f"Built-in workflow `{rel_readme}` is unreadable UTF-8.")
    return violations


def check_bilingual_counterparts(resolved_root: Path) -> list[str]:
    """Verify every tracked `docs/*.md` or `tasks/**/*.md` file has its `_zh.md` / `.md` pair."""
    from forersi.workflow_runtimes.workflow_check.hygiene import has_excluded_directory

    violations: list[str] = []
    for rel_dir in ("docs", "tasks"):
        base_dir = resolved_root / rel_dir
        if not base_dir.is_dir():
            continue
        for md_file in sorted(base_dir.rglob("*.md")):
            if not md_file.is_file() or md_file.name.endswith(".local.md"):
                continue
            rel_path = md_file.relative_to(resolved_root).as_posix()
            if rel_path.startswith("tasks/local/") or has_excluded_directory(
                md_file, relative_to=resolved_root
            ):
                continue
            if md_file.name.endswith("_zh.md"):
                counterpart = md_file.with_name(f"{md_file.name.removesuffix('_zh.md')}.md")
            else:
                counterpart = md_file.with_name(f"{md_file.stem}_zh.md")
            if not counterpart.is_file():
                rel_counterpart = counterpart.relative_to(resolved_root).as_posix()
                violations.append(
                    f"`{rel_path}` is missing its bilingual counterpart `{rel_counterpart}`."
                )
    for top_dir in ("skills", "knowledge"):
        readme_en = resolved_root / top_dir / "README.md"
        readme_zh = resolved_root / top_dir / "README_zh.md"
        if readme_en.is_file() and not readme_zh.is_file():
            violations.append(
                f"`{top_dir}/README.md` is missing its bilingual counterpart `{top_dir}/README_zh.md`."
            )
        elif readme_zh.is_file() and not readme_en.is_file():
            violations.append(
                f"`{top_dir}/README_zh.md` is missing its bilingual counterpart `{top_dir}/README.md`."
            )
    return list(dict.fromkeys(violations))


def ensure_worktree_dependencies_installed(
    repository_root: Path,
    *,
    raw_arguments: Sequence[str],
    force_local_reexec: bool = False,
) -> int | None:
    """Populate `repository_root/.venv` via `uv sync` and re-execute inside it when deps are absent."""
    required_modules = ("jinja2", "pydantic", "psutil", "loguru", "numpy")
    if all(importlib.util.find_spec(module_name) is not None for module_name in required_modules):
        return None
    if os.environ.get(BOOTSTRAPPED_ENV_VAR) == "1":
        return None
    if (
        not (repository_root / "pyproject.toml").is_file()
        or not (repository_root / "uv.lock").is_file()
    ):
        return None
    if shutil.which("uv") is None:
        return None
    sync_return_code = subprocess.call(
        ["uv", "sync", "--frozen", "--no-install-project", "--quiet"],
        cwd=str(repository_root),
    )
    if sync_return_code != 0:
        return sync_return_code
    venv_python = (
        repository_root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )
    target_python = str(venv_python) if venv_python.is_file() else sys.executable
    reexec_env = {**os.environ, BOOTSTRAPPED_ENV_VAR: "1"}
    if force_local_reexec:
        reexec_env["FORERSI_VERIFY_LOCAL_ONLY"] = "1"
    script_path = Path(__file__).resolve()
    return subprocess.call([target_python, str(script_path), *raw_arguments], env=reexec_env)


def resolve_remote_verify_config_path() -> Path:
    """Return the user-level JSON configuration file for optional remote verification offload."""
    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_config) if xdg_config else (Path.home() / ".config")
    return base / "forersi" / "verify_remote.json"


def resolve_remote_target(
    *,
    explicit_host: str | None,
    explicit_root: str | None,
    force_local: bool,
) -> RemoteVerifyTarget | None:
    """Resolve optional SSH verification server and its large-partition workspace root."""
    if (
        force_local
        or is_ci_environment()
        or os.environ.get("FORERSI_VERIFY_LOCAL_ONLY") == "1"
        or os.environ.get(VERIFY_REMOTE_ACTIVE_ENV_VAR) == "1"
    ):
        return None

    config_host = ""
    config_root = ""
    config_path = resolve_remote_verify_config_path()
    if config_path.is_file():
        try:
            payload = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            sys.stderr.write(f"WARNING [verify-remote] Ignoring invalid `{config_path}`: {error}\n")
            payload = None
        if isinstance(payload, dict):
            config_host = str(payload.get("host") or "").strip()
            config_root = str(payload.get("remote_root") or "").strip()

    cli_host = (explicit_host or "").strip()
    cli_root = (explicit_root or "").strip()
    env_host = os.environ.get("FORERSI_VERIFY_REMOTE", "").strip()
    env_root = os.environ.get("FORERSI_VERIFY_REMOTE_ROOT", "").strip()

    host = cli_host or env_host or config_host
    if not host:
        return None

    explicit = bool(cli_host or env_host)
    if cli_root:
        candidate_root = cli_root
    elif env_root and (not env_host or host == env_host):
        candidate_root = env_root
    elif config_root and host == config_host:
        candidate_root = config_root
    else:
        candidate_root = ""
    return RemoteVerifyTarget(host=host, remote_root=candidate_root, explicit=explicit)


def validate_remote_root_syntax(remote_root: str) -> str | None:
    """Normalize `remote_root` as an absolute POSIX path outside `/`, `/home`, and `/tmp`."""
    raw = remote_root.strip()
    if not raw or not raw.startswith("/") or raw.startswith("//") or "~" in raw:
        return None
    normalized = posixpath.normpath(raw)
    if normalized in ("", "/", "."):
        return None
    for forbidden in FORBIDDEN_REMOTE_ROOT_PREFIXES:
        if normalized == forbidden or normalized.startswith(f"{forbidden}/"):
            return None
    return normalized


def probe_ssh_reachable(host: str) -> bool:
    """Return `True` when `host` is reachable over non-interactive SSH within 4 seconds."""
    if (
        os.name == "nt"
        or not host
        or host.startswith("-")
        or shutil.which("ssh") is None
        or shutil.which("rsync") is None
    ):
        return False
    completed = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "--", host, "true"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        creationflags=subprocess_background_flags(),
    )
    return completed.returncode == 0


def resolve_and_prepare_remote_root(
    target: RemoteVerifyTarget,
    *,
    slug: str,
) -> str | None:
    """Resolve remote user default root if needed, verify partition/free-space guard, and create dirs."""
    raw_root = target.remote_root
    forbid_root_mount = "0" if raw_root else "1"
    if not raw_root:
        user_probe = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "--", target.host, "id -un"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            creationflags=subprocess_background_flags(),
        )
        remote_user = user_probe.stdout.strip() if user_probe.returncode == 0 else ""
        if not remote_user:
            sys.stderr.write(
                f"FAILED [verify-remote] Unable to determine remote username on `{target.host}`.\n"
            )
            return None
        raw_root = f"/export/{target.host}/{remote_user}"

    normalized_root = validate_remote_root_syntax(raw_root)
    if normalized_root is None:
        sys.stderr.write(
            f"FAILED [verify-remote] remote_root `{raw_root}` must be an absolute path outside "
            "`/`, `/home`, and `/tmp`.\n"
        )
        return None

    remote_workspace = f"{normalized_root}/dev-workspaces/forersi-verify/{slug}"
    quoted_root = shlex.quote(normalized_root)
    prepare_script = (
        "set -eu; "
        f"mkdir -p {shlex.quote(remote_workspace)} "
        f"{shlex.quote(normalized_root + '/dev-workspaces/forersi-verify')} "
        f"{shlex.quote(normalized_root + '/.cache_home/forersi/worktree-build/' + slug + '/cargo-target')} "
        f"{shlex.quote(normalized_root + '/.cache_home/forersi/worktree-build/' + slug + '/zig-cache')} "
        f"{shlex.quote(normalized_root + '/.cache_home/forersi/terminal-bin')} "
        f"{shlex.quote(normalized_root + '/.cache_home/pre-commit')} "
        f"{shlex.quote(normalized_root + '/.cache_home/uv')} "
        f"{shlex.quote(normalized_root + '/.cache_home/uv-tools')} "
        f"{shlex.quote(normalized_root + '/.cache_home/uv-python')} "
        f"{shlex.quote(normalized_root + '/.cache_home/matplotlib')} "
        f"{shlex.quote(normalized_root + '/.cache_home/xdg-data')}; "
        f"touch {shlex.quote(remote_workspace + '.staging')}; "
        f"mount_target=$(df -Pk {quoted_root} | awk 'NR==2 {{print $NF}}'); "
        f"avail_kb=$(df -Pk {quoted_root} | awk 'NR==2 {{print $4}}'); "
        'if [ "$mount_target" = "/home" ] || [ "${mount_target#/home/}" != "$mount_target" ] || '
        f'( [ "{forbid_root_mount}" = "1" ] && [ "$mount_target" = "/" ] ); then '
        'echo "FORBIDDEN_MOUNT:$mount_target" >&2; exit 23; fi; '
        'if [ "${avail_kb:-0}" -lt 10485760 ]; then '
        'echo "LOW_DISK_KB:${avail_kb:-0}" >&2; exit 24; fi'
    )
    prepared = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "--", target.host, f"sh -c {shlex.quote(prepare_script)}"],
        stdin=subprocess.DEVNULL,
        check=False,
        creationflags=subprocess_background_flags(),
    )
    if prepared.returncode != 0:
        sys.stderr.write(
            f"FAILED [verify-remote] `{target.host}:{normalized_root}` rejected (forbidden mount or <10 GiB free).\n"
        )
        return None
    return normalized_root


def build_remote_verification_script(
    *,
    normalized_root: str,
    remote_workspace: str,
    slug: str,
    skip_wheel_e2e: bool,
    include_terminal_hooks: bool,
    include_knowledge_probes: bool,
    remote_cargo_jobs: str,
    manifest_path: str | None = None,
) -> str:
    """Build a compact remote bash runner executing `verify_local.py --local` under per-slug `flock`."""
    cache_home = f"{normalized_root}/.cache_home"
    build_cache = f"{cache_home}/forersi/worktree-build/{slug}"
    flags = ["--local"]
    if skip_wheel_e2e:
        flags.append("--skip-wheel-e2e")
    if include_terminal_hooks:
        flags.append("--full-terminal")
    if include_knowledge_probes:
        flags.append("--all-probes")
    quoted_flags = " ".join(shlex.quote(flag) for flag in flags)
    prune_block = ""
    if manifest_path is not None:
        prune_script = (
            "import os\n"
            "from pathlib import Path\n"
            "root = Path(os.environ['FORERSI_REMOTE_WS'])\n"
            "manifest = Path(os.environ['FORERSI_REMOTE_MANIFEST'])\n"
            "if manifest.is_file():\n"
            "    expected = {\n"
            "        p.decode('utf-8', errors='surrogateescape')\n"
            "        for p in manifest.read_bytes().split(b'\\0')\n"
            "        if p\n"
            "    }\n"
            "    if expected:\n"
            "        preserve_top = {'.git', '.venv'}\n"
            "        all_dirs = []\n"
            "        for dp, dnames, fnames in os.walk(root, topdown=True, followlinks=False):\n"
            "            cur = Path(dp)\n"
            "            if cur == root:\n"
            "                dnames[:] = [d for d in dnames if d not in preserve_top]\n"
            "            kept = []\n"
            "            for dn in dnames:\n"
            "                p = cur / dn\n"
            "                if p.is_symlink():\n"
            "                    if p.relative_to(root).as_posix() not in expected:\n"
            "                        p.unlink(missing_ok=True)\n"
            "                else:\n"
            "                    kept.append(dn)\n"
            "                    all_dirs.append(p)\n"
            "            dnames[:] = kept\n"
            "            for fn in fnames:\n"
            "                p = cur / fn\n"
            "                if p.relative_to(root).as_posix() not in expected:\n"
            "                    p.unlink(missing_ok=True)\n"
            "        for d in reversed(all_dirs):\n"
            "            try:\n"
            "                d.rmdir()\n"
            "            except OSError:\n"
            "                pass\n"
            "    manifest.unlink(missing_ok=True)\n"
        )
        prune_block = (
            f"FORERSI_REMOTE_WS={shlex.quote(remote_workspace)} "
            f"FORERSI_REMOTE_MANIFEST={shlex.quote(manifest_path)} "
            f"python3 -c {shlex.quote(prune_script)}\n"
        )
    return f"""set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/bin:$PATH"
export {VERIFY_REMOTE_ACTIVE_ENV_VAR}=1
export FORERSI_VERIFY_LOCAL_ONLY=1
export FORERSI_VERIFY_TERMINAL={"1" if include_terminal_hooks else "0"}
export FORERSI_VERIFY_KNOWLEDGE_PROBES={"1" if include_knowledge_probes else "0"}
export CARGO_BUILD_JOBS={shlex.quote(remote_cargo_jobs)}
export CARGO_TARGET_DIR={shlex.quote(build_cache + "/cargo-target")}
export ZIG_LOCAL_CACHE_DIR="/dev/shm/forersi-zig-local-cache-$(id -u)-{slug}"
export ZIG_GLOBAL_CACHE_DIR="/dev/shm/forersi-zig-global-cache-$(id -u)"
export FORERSI_TERMINAL_CACHE_DIR={shlex.quote(cache_home + "/forersi/terminal-bin")}
export PRE_COMMIT_HOME={shlex.quote(cache_home + "/pre-commit")}
export UV_CACHE_DIR={shlex.quote(cache_home + "/uv")}
export UV_TOOL_DIR={shlex.quote(cache_home + "/uv-tools")}
export UV_PYTHON_INSTALL_DIR={shlex.quote(cache_home + "/uv-python")}
export MPLCONFIGDIR={shlex.quote(cache_home + "/matplotlib")}
export XDG_DATA_HOME={shlex.quote(cache_home + "/xdg-data")}
export TMPDIR="/dev/shm/forersi-verify-{slug}-$$"
export XDG_STATE_HOME="$TMPDIR/xdg-state"
mkdir -p "$TMPDIR" "$XDG_STATE_HOME" "$CARGO_TARGET_DIR" "$ZIG_LOCAL_CACHE_DIR" "$ZIG_GLOBAL_CACHE_DIR"
trap 'rm -rf "$TMPDIR" {shlex.quote(remote_workspace + ".staging")}' EXIT
exec 9>{shlex.quote(remote_workspace + ".lock")}
flock -x 9
cd {shlex.quote(remote_workspace)}
if [ ! -d .git ]; then
  git init -q -b main 2>/dev/null || git init -q
  git config user.email "verify@forersi.local"
  git config user.name "ForeRSI Verify"
fi
{prune_block}git add -A
git commit -q --allow-empty -m "verify-sync"
uv sync --frozen --no-install-project --quiet
.venv/bin/python scripts/verify_local.py {quoted_flags}
"""


def run_remote_verification(
    resolved_root: Path,
    target: RemoteVerifyTarget,
    *,
    skip_wheel_e2e: bool,
    include_terminal_hooks: bool,
    include_knowledge_probes: bool,
) -> int:
    """Sync `resolved_root` to `target` and execute parallel verification in a monitored process group.

    Remote execution lifecycle:
        resolve_and_prepare_remote_root (reject `/` & `/home` via `df -P`, touch `<slug>.staging`)
          --> rsync tracked and unignored worktree files to `<remote_root>/dev-workspaces/forersi-verify/<slug>`
          --> launch `setsid bash` over open-stdin SSH pipe (stdin-EOF tears down remote PGID)
          --> acquire per-slug `flock`, commit synced snapshot, `uv sync --frozen`, run `verify_local.py --local`
          --> `finally:` clean local transient build dirs & check clean-tree invariant
    """
    slug = compute_worktree_slug(resolved_root)
    normalized_root = resolve_and_prepare_remote_root(target, slug=slug)
    if normalized_root is None:
        return 1

    remote_workspace = f"{normalized_root}/dev-workspaces/forersi-verify/{slug}"
    sys.stdout.write(
        f"\n==> [verify-remote] Syncing `{resolved_root}` -> `{target.host}:{remote_workspace}`\n"
    )
    sys.stdout.flush()

    try:
        git_files = (
            run_git_nul_paths(
                resolved_root, "ls-files", "-z", "--cached", "--others", "--exclude-standard"
            )
            if (resolved_root / ".git").exists() and shutil.which("git") is not None
            else None
        )
        remote_manifest_path: str | None = None
        if git_files is not None:
            live_files = [
                rel
                for rel in git_files
                if (resolved_root / rel).exists() or (resolved_root / rel).is_symlink()
            ]
            remote_manifest_path = f"{remote_workspace}.manifest.nul"
            sync_tmp_parent = resolve_local_verify_tmp_root(resolved_root)
            sync_tmp_parent.mkdir(parents=True, exist_ok=True)
            try:
                with tempfile.TemporaryDirectory(prefix="rsync-", dir=sync_tmp_parent) as sync_tmp:
                    list_path = Path(sync_tmp) / ".forersi-sync-list.nul"
                    list_path.write_bytes(
                        b"\0".join(p.encode("utf-8", errors="surrogateescape") for p in live_files)
                        + b"\0"
                    )
                    synced = subprocess.run(
                        [
                            "rsync",
                            "-az",
                            "--from0",
                            f"--files-from={list_path}",
                            f"{resolved_root}/",
                            f"{target.host}:{remote_workspace}/",
                        ],
                        stdin=subprocess.DEVNULL,
                        check=False,
                        creationflags=subprocess_background_flags(),
                    )
                    if synced.returncode == 0:
                        synced = subprocess.run(
                            [
                                "rsync",
                                "-az",
                                str(list_path),
                                f"{target.host}:{remote_manifest_path}",
                            ],
                            stdin=subprocess.DEVNULL,
                            check=False,
                            creationflags=subprocess_background_flags(),
                        )
            finally:
                prune_empty_local_tmp_root(sync_tmp_parent, resolved_root)
        else:
            rsync_command = [
                "rsync",
                "-az",
                "--delete",
                *(f"--exclude={pattern}" for pattern in RSYNC_EXCLUDES),
                f"{resolved_root}/",
                f"{target.host}:{remote_workspace}/",
            ]
            synced = subprocess.run(
                rsync_command,
                stdin=subprocess.DEVNULL,
                check=False,
                creationflags=subprocess_background_flags(),
            )
        if synced.returncode != 0:
            sys.stderr.write(
                f"FAILED [verify-remote] rsync failed (exit code {synced.returncode})\n"
            )
            return synced.returncode or 1

        remote_cargo_jobs = os.environ.get("FORERSI_REMOTE_CARGO_JOBS", DEFAULT_REMOTE_CARGO_JOBS)
        remote_script = build_remote_verification_script(
            normalized_root=normalized_root,
            remote_workspace=remote_workspace,
            slug=slug,
            skip_wheel_e2e=skip_wheel_e2e,
            include_terminal_hooks=include_terminal_hooks,
            include_knowledge_probes=include_knowledge_probes,
            remote_cargo_jobs=remote_cargo_jobs,
            manifest_path=remote_manifest_path,
        )
        encoded_payload = base64.b64encode(remote_script.encode("utf-8")).decode("ascii")
        bash_payload = f'eval "$(printf %s {shlex.quote(encoded_payload)} | base64 -d)"'
        remote_command = (
            f"exec 7<&0; "
            f"if command -v setsid >/dev/null 2>&1; then "
            f"setsid bash -c {shlex.quote(bash_payload)} </dev/null 7<&- & "
            f"else bash -c {shlex.quote(bash_payload)} </dev/null 7<&- & fi; "
            f"pgid=$!; "
            f"( trap '' HUP; while IFS= read -r _ <&7; do :; done; "
            f'if kill -0 "$pgid" 2>/dev/null; then '
            f'kill -TERM -- "-$pgid" 2>/dev/null || kill -TERM "$pgid" 2>/dev/null || true; '
            f"sleep 2; "
            f'kill -KILL -- "-$pgid" 2>/dev/null || kill -KILL "$pgid" 2>/dev/null || true; '
            f"fi ) >/dev/null 2>&1 & "
            f"wd=$!; exec 7<&-; rc=0; "
            f'wait "$pgid" || rc=$?; '
            f'kill -TERM "$wd" 2>/dev/null || true; '
            f'wait "$wd" 2>/dev/null || true; '
            f'exit "$rc"'
        )
        sys.stdout.write(
            f"==> [verify-remote] Executing parallel verification on `{target.host}` "
            f"(TMPDIR=/dev/shm, CARGO_BUILD_JOBS={remote_cargo_jobs})...\n"
        )
        sys.stdout.flush()
        process = subprocess.Popen(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "--",
                target.host,
                f"sh -c {shlex.quote(remote_command)}",
            ],
            stdin=subprocess.PIPE,
            creationflags=subprocess_background_flags(),
        )
        try:
            return_code = process.wait()
        except BaseException:
            if process.stdin is not None:
                with suppress(OSError):
                    process.stdin.close()
            process.terminate()
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=5.0)
            if process.poll() is None:
                process.kill()
            raise
        finally:
            if process.stdin is not None:
                with suppress(OSError):
                    process.stdin.close()
    finally:
        cleanup_temporary_build_dirs(resolved_root)

    if return_code != 0:
        return return_code
    stray = list_stray_build_artifacts(resolved_root)
    if stray:
        sys.stderr.write(f"FAILED [clean-tree] leftover local build artifacts: {stray}\n")
        return 1
    return 0


def compute_worktree_slug(repository_root: Path) -> str:
    """Build a deterministic per-worktree slug so parallel worktrees never collide remotely."""
    resolved = repository_root.expanduser().resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:10]
    safe_name = "".join(
        ch if (ch.isalnum() or ch in ("-", "_")) else "-" for ch in resolved.name
    ).strip("-")
    prefix = (safe_name or "forersi")[:28]
    return f"{prefix}-{digest}"


def run_git_nul_paths(repository_root: Path, *git_args: str) -> list[str] | None:
    """Run a NUL-delimited `git` path query without `core.quotepath` mangling."""
    completed = subprocess.run(
        ["git", *git_args],
        cwd=str(repository_root),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        creationflags=subprocess_background_flags(),
    )
    if completed.returncode != 0:
        return None
    return [
        entry.decode("utf-8", errors="surrogateescape")
        for entry in completed.stdout.split(b"\0")
        if entry
    ]


def resolve_git_merge_base(repository_root: Path) -> str | None:
    """Return the `git merge-base` commit SHA against `origin/main` or `main` when available."""
    for candidate in ("origin/main", "main"):
        completed = subprocess.run(
            ["git", "merge-base", "HEAD", candidate],
            cwd=str(repository_root),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            creationflags=subprocess_background_flags(),
        )
        if completed.returncode == 0 and completed.stdout.strip():
            return completed.stdout.strip().splitlines()[0]
    return None


def _has_changed_paths_matching(
    repository_root: Path,
    prefixes: Sequence[str],
    *,
    force: bool = False,
    env_override_var: str,
) -> bool:
    """Return `True` when any changed path relative to `origin/main` matches `prefixes`."""
    if force or is_ci_environment():
        return True
    env_value = os.environ.get(env_override_var)
    if env_value == "1":
        return True
    if env_value == "0":
        return False
    if shutil.which("git") is None:
        return True

    base_ref = resolve_git_merge_base(repository_root)
    if base_ref is None:
        return True

    committed = run_git_nul_paths(
        repository_root, "diff", "-z", "--name-only", f"{base_ref}...HEAD"
    )
    staged = run_git_nul_paths(repository_root, "diff", "-z", "--name-only", "--cached", "HEAD")
    working = run_git_nul_paths(repository_root, "diff", "-z", "--name-only", "HEAD")
    untracked = run_git_nul_paths(
        repository_root, "ls-files", "-z", "--others", "--exclude-standard"
    )
    if committed is None or staged is None or working is None or untracked is None:
        return True

    changed_paths = {*committed, *staged, *working, *untracked}
    return any(
        path == prefix.rstrip("/") or path.startswith(prefix)
        for path in changed_paths
        for prefix in prefixes
    )


def has_terminal_or_packaging_changes(
    repository_root: Path,
    *,
    force_full_terminal: bool = False,
) -> bool:
    """Return `True` when `terminal/` or packaging manifests changed relative to `origin/main`."""
    return _has_changed_paths_matching(
        repository_root,
        TERMINAL_TRIGGER_PREFIXES,
        force=force_full_terminal,
        env_override_var="FORERSI_VERIFY_TERMINAL",
    )


def has_knowledge_changes(
    repository_root: Path,
    *,
    force_all_probes: bool = False,
) -> bool:
    """Return `True` when `knowledge/` or probe runner configs changed relative to `origin/main`."""
    return _has_changed_paths_matching(
        repository_root,
        KNOWLEDGE_TRIGGER_PREFIXES,
        force=force_all_probes,
        env_override_var="FORERSI_VERIFY_KNOWLEDGE_PROBES",
    )


def run_knowledge_verify_probes(
    resolved_root: Path,
    *,
    timeout_seconds: float = KNOWLEDGE_PROBE_TIMEOUT_SECONDS,
) -> bool:
    """Execute all pure-CPU `knowledge/**/verify_probe.py` probes in parallel using `-E -s -B`."""
    from forersi.workflow_runtimes.workflow_check.hygiene import has_excluded_directory

    knowledge_root = resolved_root / "knowledge"
    if not knowledge_root.is_dir():
        return True

    probes = [
        probe_path
        for probe_path in sorted(knowledge_root.rglob("verify_probe.py"))
        if probe_path.is_file()
        and not has_excluded_directory(probe_path, relative_to=resolved_root)
        and not probe_path.relative_to(knowledge_root).as_posix().startswith("local/")
    ]
    if not probes:
        sys.stderr.write(
            "FAILED [knowledge-probes] no verify_probe.py files found under knowledge/\n"
        )
        return False

    sys.stdout.write(
        f"\n==> [knowledge-probes] Running {len(probes)} pure-CPU knowledge verification probes...\n"
    )
    sys.stdout.flush()
    started = time.monotonic()

    def _run_probe(probe_path: Path) -> tuple[Path, int | None, float, str, str]:
        probe_started = time.monotonic()
        try:
            completed = subprocess.run(
                [sys.executable, "-E", "-s", "-B", probe_path.name],
                cwd=str(probe_path.parent),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                creationflags=subprocess_background_flags(),
            )
            return (
                probe_path,
                completed.returncode,
                time.monotonic() - probe_started,
                completed.stdout,
                completed.stderr,
            )
        except subprocess.TimeoutExpired as exc:
            out = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            err = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            return (
                probe_path,
                None,
                time.monotonic() - probe_started,
                out,
                f"Timed out after {timeout_seconds:.1f}s\n{err}".strip(),
            )

    max_workers = min(8, os.cpu_count() or 4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(_run_probe, probes))

    elapsed = time.monotonic() - started
    failures = [item for item in results if item[1] != 0]
    if failures:
        sys.stderr.write(
            f"FAILED [knowledge-probes] {len(probes) - len(failures)}/{len(probes)} passed "
            f"in {elapsed:.2f}s ({len(failures)} failed):\n"
        )
        for probe_path, returncode, duration, stdout, stderr in failures:
            rel_path = probe_path.relative_to(resolved_root).as_posix()
            status = "TIMEOUT" if returncode is None else f"exit code {returncode}"
            sys.stderr.write(f"  - {rel_path} ({status}, {duration:.2f}s)\n")
            if stderr.strip():
                sys.stderr.write(f"    stderr: {stderr.strip()}\n")
            elif stdout.strip():
                sys.stderr.write(f"    stdout: {stdout.strip()}\n")
        return False

    sys.stdout.write(
        f"Knowledge verification probes passed: {len(probes)}/{len(probes)} in {elapsed:.2f}s.\n"
    )
    sys.stdout.flush()
    return True


def _resolve_linux_shm_zig_cache(kind: str) -> Path | None:
    """Return a `/dev/shm` Zig cache dir on Linux so Zig avoids NFS `RENAME_NOREPLACE` errors."""
    if not sys.platform.startswith("linux"):
        return None
    shm_root = Path("/dev/shm")
    if not shm_root.is_dir() or not os.access(shm_root, os.W_OK | os.X_OK):
        return None
    cache_dir = shm_root / f"forersi-zig-{kind}-cache-{os.getuid()}"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return cache_dir


def _resolve_linux_shm_zig_global_cache() -> Path | None:
    """Return a `/dev/shm` Zig global cache dir on Linux so Zig avoids NFS `RENAME_NOREPLACE` errors."""
    return _resolve_linux_shm_zig_cache("global")


def _resolve_linux_shm_zig_local_cache() -> Path | None:
    """Return a `/dev/shm` Zig local cache dir on Linux so Zig avoids NFS `RENAME_NOREPLACE` errors."""
    return _resolve_linux_shm_zig_cache("local")


def build_verification_env(
    *,
    include_terminal_hooks: bool,
    isolated_xdg_state_home: Path | None = None,
) -> dict[str, str]:
    """Build verification subprocess env with isolated state, shared Cargo/Zig cache, job cap, and hook filter."""
    env = dict(os.environ)
    env[VERIFY_LOCK_HELD_ENV_VAR] = "1"
    if isolated_xdg_state_home is not None:
        env["XDG_STATE_HOME"] = str(isolated_xdg_state_home)
    cache_root = resolve_local_build_cache_root()
    if cache_root is not None:
        env.setdefault("CARGO_TARGET_DIR", str(cache_root / "cargo-target"))
        env.setdefault("ZIG_LOCAL_CACHE_DIR", str(cache_root / "zig-cache"))
        env.setdefault("FORERSI_TERMINAL_CACHE_DIR", str(cache_root / "terminal-bin"))
        env.setdefault("CARGO_BUILD_JOBS", DEFAULT_LOCAL_CARGO_JOBS)
    shm_zig_local = _resolve_linux_shm_zig_local_cache()
    if shm_zig_local is not None and not env.get("ZIG_LOCAL_CACHE_DIR", "").startswith("/dev/shm/"):
        env["ZIG_LOCAL_CACHE_DIR"] = str(shm_zig_local)
    shm_zig_global = _resolve_linux_shm_zig_global_cache()
    if shm_zig_global is not None and not env.get("ZIG_GLOBAL_CACHE_DIR", "").startswith(
        "/dev/shm/"
    ):
        env["ZIG_GLOBAL_CACHE_DIR"] = str(shm_zig_global)
    if not include_terminal_hooks:
        existing_skip = [item.strip() for item in env.get("SKIP", "").split(",") if item.strip()]
        merged_skip = list(dict.fromkeys([*existing_skip, *TERMINAL_PRECOMMIT_HOOKS]))
        env["SKIP"] = ",".join(merged_skip)
    return env


def resolve_local_build_cache_root() -> Path | None:
    """Return a single TCC-free user cache root for local Cargo/Zig artifacts, or `None` in CI."""
    if is_ci_environment() or os.environ.get(VERIFY_REMOTE_ACTIVE_ENV_VAR) == "1":
        return None
    if os.name == "nt":
        cache_base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return cache_base / "forersi" / "Cache" / "worktree-build"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "forersi" / "worktree-build"
    cache_base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    return cache_base / "forersi" / "worktree-build"


def resolve_local_verify_tmp_root(
    repository_root: Path,
    *,
    shared_across_worktrees: bool = False,
) -> Path:
    """Return `<repo_root>/tmp` for local repo/worktree runs, or `$TMPDIR` on remote/CI runs."""
    resolved = repository_root.expanduser().resolve()
    if is_ci_environment() or os.environ.get(VERIFY_REMOTE_ACTIVE_ENV_VAR) == "1":
        return Path(tempfile.gettempdir())
    if shared_across_worktrees and shutil.which("git") is not None and (resolved / ".git").exists():
        common_probe = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=str(resolved),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            creationflags=subprocess_background_flags(),
        )
        if common_probe.returncode == 0 and common_probe.stdout.strip():
            common_dir = Path(common_probe.stdout.strip().splitlines()[0]).resolve()
            if common_dir.name == ".git" and (common_dir.parent / "pyproject.toml").is_file():
                return common_dir.parent / "tmp"
            wt_probe = subprocess.run(
                ["git", "-C", str(common_dir), "config", "--get", "core.worktree"],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
                creationflags=subprocess_background_flags(),
            )
            if wt_probe.returncode == 0 and wt_probe.stdout.strip():
                primary_root = (common_dir / wt_probe.stdout.strip().splitlines()[0]).resolve()
                if (primary_root / "pyproject.toml").is_file():
                    return primary_root / "tmp"
    if (resolved / "pyproject.toml").is_file() or (resolved / ".git").exists():
        return resolved / "tmp"
    return Path(tempfile.gettempdir())


def prune_empty_local_tmp_root(tmp_root: Path, repository_root: Path) -> None:
    """Remove `<repo_root>/tmp` only when empty after child cleanup."""
    repo_tmp = repository_root.expanduser().resolve() / "tmp"
    if tmp_root.resolve() != repo_tmp:
        return
    with suppress(OSError):
        if repo_tmp.is_dir() and not any(repo_tmp.iterdir()):
            repo_tmp.rmdir()


def _local_verify_lock_filename(*, uid_suffix: int | None = None) -> str:
    """Build a per-host lock filename so shared NFS checkouts never deadlock across hosts."""
    raw_host = socket.gethostname().strip()
    host_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw_host).strip("-") or "host"
    if uid_suffix is not None:
        return f"forersi-verify-local-{host_slug}-{uid_suffix}.lock"
    return f"forersi-verify-local-{host_slug}.lock"


def resolve_local_verify_lock_path(repository_root: Path = REPO_ROOT) -> Path:
    """Return a `TMPDIR`-invariant, per-hostname local lockfile path under `<primary_repo>/tmp/`."""
    lock_name = _local_verify_lock_filename()
    local_tmp = resolve_local_verify_tmp_root(repository_root, shared_across_worktrees=True)
    if local_tmp != Path(tempfile.gettempdir()):
        return local_tmp / lock_name
    if os.name == "nt":
        cache_base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return cache_base / "forersi" / "Cache" / lock_name
    return local_tmp / lock_name


@contextmanager
def acquire_global_verify_lock(repository_root: Path = REPO_ROOT) -> Generator[None]:
    """Serialize heavy `verify_local.py` runs across local worktrees to prevent RAM/swap exhaustion."""
    if is_ci_environment() or os.environ.get(VERIFY_LOCK_HELD_ENV_VAR) == "1":
        yield
        return

    lock_path = resolve_local_verify_lock_path(repository_root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import msvcrt

        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        locked = False
        try:
            deadline = time.monotonic() + VERIFY_LOCK_TIMEOUT_SECONDS
            announced_wait = False
            while True:
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out waiting {VERIFY_LOCK_TIMEOUT_SECONDS:.0f}s for {lock_path}"
                        ) from None
                    if not announced_wait:
                        sys.stdout.write(
                            f"==> [verify-lock] Waiting for active verify_local.py lock ({lock_path})...\n"
                        )
                        sys.stdout.flush()
                        announced_wait = True
                    time.sleep(0.5)
            yield
        finally:
            if locked:
                with suppress(OSError):
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            os.close(fd)
        return

    import fcntl

    try:
        handle = lock_path.open("a+", encoding="utf-8")
    except PermissionError:
        lock_path = lock_path.with_name(_local_verify_lock_filename(uid_suffix=os.getuid()))
        handle = lock_path.open("a+", encoding="utf-8")

    with handle:
        deadline = time.monotonic() + VERIFY_LOCK_TIMEOUT_SECONDS
        announced_wait = False
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting {VERIFY_LOCK_TIMEOUT_SECONDS:.0f}s for {lock_path}"
                    ) from None
                if not announced_wait:
                    sys.stdout.write(
                        f"==> [verify-lock] Waiting for active verify_local.py run in another worktree ({lock_path})...\n"
                    )
                    sys.stdout.flush()
                    announced_wait = True
                time.sleep(0.5)
        try:
            yield
        finally:
            with suppress(OSError):
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def run_wheel_and_e2e_steps(
    resolved_root: Path,
    *,
    verify_env: Mapping[str, str],
) -> bool:
    """Build a clean-room wheel, validate metadata with `twine`, and run the isolated E2E suite."""
    tmp_parent = resolve_local_verify_tmp_root(resolved_root)
    tmp_parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="wheel-verify-", dir=tmp_parent) as wheel_out_dir:
            dist_dir = Path(wheel_out_dir).resolve()
            clean_cwd = dist_dir / "cwd"
            clean_cwd.mkdir(parents=True, exist_ok=True)
            isolated_xdg_state = dist_dir / "xdg-state"
            isolated_xdg_state.mkdir(parents=True, exist_ok=True)
            step_env = dict(verify_env)
            step_env["XDG_STATE_HOME"] = str(isolated_xdg_state)
            shm_zig_global = _resolve_linux_shm_zig_global_cache()
            if shm_zig_global is not None:
                step_env["ZIG_GLOBAL_CACHE_DIR"] = str(shm_zig_global)
            if not run_step(
                "wheel-build",
                ("uv", "build", "--wheel", "--out-dir", str(dist_dir)),
                cwd=resolved_root,
                env=step_env,
            ):
                return False
            wheels = sorted(dist_dir.glob("*.whl"))
            if not wheels:
                sys.stderr.write("FAILED [wheel-build] no .whl produced\n")
                return False
            if not run_step(
                "twine-check",
                ("uvx", "twine", "check", "--strict", *(str(wheel) for wheel in wheels)),
                cwd=resolved_root,
                env=step_env,
            ):
                return False
            pytest_cache = dist_dir / "pytest-cache"
            pytest_workers = resolve_pytest_worker_count(step_env)
            xdist_with_args = ("--with", "pytest-xdist") if pytest_workers > 1 else ()
            xdist_run_args = (
                ("-n", str(pytest_workers), "--dist", "loadfile") if pytest_workers > 1 else ()
            )
            return run_step(
                "pytest-suite",
                (
                    "uv",
                    "run",
                    "--isolated",
                    "--no-project",
                    "--reinstall-package",
                    "forersi",
                    "--python",
                    "3.13",
                    "--with",
                    str(wheels[0].resolve()),
                    "--with",
                    "pytest",
                    "--with",
                    "pytest-asyncio",
                    *xdist_with_args,
                    "pytest",
                    "-c",
                    str((resolved_root / "pyproject.toml").resolve()),
                    "-o",
                    f"cache_dir={pytest_cache}",
                    *xdist_run_args,
                    str((resolved_root / "tests").resolve()),
                ),
                cwd=clean_cwd,
                env=step_env,
            )
    finally:
        prune_empty_local_tmp_root(tmp_parent, resolved_root)


def resolve_pytest_worker_count(verify_env: Mapping[str, str]) -> int:
    """Resolve parallel `pytest-xdist` worker count (`1` serialized locally, capped multi-core remotely)."""
    raw_override = verify_env.get("FORERSI_VERIFY_PYTEST_WORKERS", "").strip()
    if raw_override.isdigit():
        return max(1, int(raw_override))
    if verify_env.get(VERIFY_REMOTE_ACTIVE_ENV_VAR) == "1":
        cpu_total = os.cpu_count() or 4
        return min(DEFAULT_REMOTE_PYTEST_MAX_WORKERS, max(2, cpu_total // 4))
    return 1


def run_step(
    label: str,
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Run one verification command streaming output directly to stdout/stderr."""
    sys.stdout.write(f"\n==> [{label}] {' '.join(command)}\n")
    sys.stdout.flush()
    completed = subprocess.run(
        list(command),
        cwd=str(cwd),
        env=dict(env) if env is not None else None,
        stdin=subprocess.DEVNULL,
        check=False,
        creationflags=subprocess_background_flags(),
    )
    if completed.returncode != 0:
        sys.stderr.write(f"FAILED [{label}] (exit code {completed.returncode})\n")
        return False
    return True


def cleanup_temporary_build_dirs(repository_root: Path) -> None:
    """Remove transient `dist/`, `build/`, `_site/`, `*.egg-info`, `.zig-cache/`, and local `terminal/target/`."""
    transient_dirs: list[Path] = [
        repository_root / "dist",
        repository_root / "build",
        repository_root / "_site",
        repository_root / "terminal" / "vendor" / "libghostty-vt" / ".zig-cache",
    ]
    if not is_ci_environment():
        transient_dirs.append(repository_root / "terminal" / "target")
    for target in transient_dirs:
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
    for egg_dir in (
        *repository_root.glob("*.egg-info"),
        *(repository_root / "src").glob("*.egg-info"),
    ):
        if egg_dir.exists():
            shutil.rmtree(egg_dir, ignore_errors=True)


def list_stray_build_artifacts(worktree_root: Path) -> list[str]:
    """Return relative names of leftover temporary build/packaging directories."""
    from forersi.workflow_runtimes.workflow_check.hygiene import find_stray_build_artifacts

    return find_stray_build_artifacts(worktree_root)


def is_ci_environment() -> bool:
    """Return `True` when running inside an automated CI runner (preserving CI cache paths)."""
    return bool(os.environ.get("CI")) or os.environ.get("GITHUB_ACTIONS") == "true"


def subprocess_background_flags() -> int:
    """Return Windows background creation flags without importing project dependencies pre-offload."""
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


if __name__ == "__main__":
    raise SystemExit(main())
