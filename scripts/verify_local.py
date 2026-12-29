#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-command local/remote verification and repo-hygiene script for ForeRSI.

Shared by `.agents/skills/forersi-maintain/SKILL.md` and `--workflow forersi-maintain`.

Usage:
    uv run --no-sync python scripts/verify_local.py                      # auto-offload to configured remote server or serialized local verify
    uv run --no-sync python scripts/verify_local.py --remote <ssh-host>  # sync worktree to remote server and run parallel verification
    uv run --no-sync python scripts/verify_local.py --local              # force serialized local verification with RAM/disk guards
    uv run --no-sync python scripts/verify_local.py --full-terminal      # force 3-OS terminal clippy even when terminal/ is unchanged
    uv run --no-sync python scripts/verify_local.py --skip-wheel-e2e     # pre-commit only (fast check)
    uv run --no-sync python scripts/verify_local.py --hygiene-only       # pre-commit repo hygiene hook
    uv run --no-sync python scripts/verify_local.py --pulse              # <2s host watermark, live register, base->current footprint & standards
    uv run --no-sync python scripts/verify_local.py --pulse --export-handoff tmp/handoff.md
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
import posixpath
import shlex
import shutil
import socket
import stat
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
MAX_POSIX_STATE_TMP_PARENT_BYTES = 36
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
    "*.py[cod]",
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
        "--skip-wheel-e2e",
        action="store_true",
        help="Run pre-commit checks without rebuilding the wheel or running isolated E2E.",
    )
    parser.add_argument(
        "--full-terminal",
        action="store_true",
        help="Force 3-OS terminal rustfmt and clippy checks even when terminal/ is unchanged.",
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

    return run_full_local_verification(
        resolved_root,
        raw_arguments=raw_arguments,
        skip_wheel_e2e=parsed.skip_wheel_e2e,
        force_full_terminal=parsed.full_terminal,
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
    remote_host: str | None = None,
    remote_root: str | None = None,
    force_local: bool = False,
) -> int:
    """Offload verification to a configured remote server in parallel, or run serialized locally.

    Verification lifecycle:
        resolve_remote_target + has_terminal_or_packaging_changes
          +-- remote configured & SSH reachable --> run_remote_verification (parallel /dev/shm + shared cache)
          +-- explicit --remote unreachable     --> fail immediately (exit code 1)
          +-> local or offline fallback         --> ensure_worktree_dependencies_installed
                                                    --> acquire_global_verify_lock (per-worktree lock -> per-host lock)
                                                    --> pre-commit + clean-room wheel + twine + pytest tests/
                                                    --> cleanup_temporary_build_dirs + clean-tree check
    """
    resolved_root = repository_root.expanduser().resolve()
    include_terminal_hooks = has_terminal_or_packaging_changes(
        resolved_root,
        force_full_terminal=force_full_terminal,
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
        verify_env = build_verification_env(include_terminal_hooks=include_terminal_hooks)
        if not include_terminal_hooks:
            scope_label = (
                "remote" if os.environ.get(VERIFY_REMOTE_ACTIVE_ENV_VAR) == "1" else "local"
            )
            sys.stdout.write(
                f"==> [pre-commit] terminal/ and packaging manifests unchanged vs origin/main; "
                f"skipping {scope_label} 3-OS cargo clippy (pass --full-terminal to force).\n"
            )
            sys.stdout.flush()
        state_tmp_parent = resolve_short_verify_state_parent(resolved_root)
        state_tmp_parent.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(
                prefix="fv-st-", dir=state_tmp_parent
            ) as verify_state_dir:
                isolated_verify_env = {
                    **verify_env,
                    "XDG_STATE_HOME": str(Path(verify_state_dir).resolve()),
                }
                if not run_step(
                    "pre-commit",
                    ("uvx", "pre-commit", "run", "--all-files", "--show-diff-on-failure"),
                    cwd=resolved_root,
                    env=isolated_verify_env,
                ):
                    return 1

                if not skip_wheel_e2e and not run_wheel_and_e2e_steps(
                    resolved_root,
                    verify_env=isolated_verify_env,
                ):
                    return 1
        finally:
            prune_empty_local_tmp_root(state_tmp_parent, resolved_root)
            cleanup_temporary_build_dirs(resolved_root)

    from forersi.workflow_runtimes.workflow_check.hygiene import find_stray_build_artifacts

    stray = find_stray_build_artifacts(resolved_root)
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

    from forersi.workflow_runtimes.monitoring.host_pulse import run_host_fast_pulse
    from forersi.workflows.maintain.default.state_machine import scan_orphan_new_files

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

    orphans = scan_orphan_new_files(resolved_root, git_base=base_ref)
    return run_host_fast_pulse(
        resolved_root,
        base_ref=base_ref,
        changed_rel_paths=changed_rel_paths,
        diff_stat=diff_stat,
        orphan_files=orphans,
        register_file=register_file,
        export_handoff_path=export_handoff_path,
        emit_pulse_stdout=emit_pulse_stdout,
    )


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
    violations.extend(check_builtin_workflow_readmes(resolved_root))
    violations.extend(check_bilingual_counterparts(resolved_root))
    if (resolved_root / "src" / "forersi" / "workflows").is_dir():
        from forersi.workflow_runtimes.workflow_check import verify_all_builtin_workflows

        for bundle in verify_all_builtin_workflows(skip_package_hygiene=True).values():
            violations.extend(bundle.violations)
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
        ("terminal/src/client/shell/sidebar_fore_rsi", (".rs",)),
    )
    explicit_spdx_files: tuple[str, ...] = ("terminal/src/app/workflow_panes.rs",)
    candidates: list[tuple[Path, str]] = [
        (file_path, rel_file)
        for rel_file in explicit_spdx_files
        if (file_path := (resolved_root / rel_file)).is_file()
    ]
    for rel_dir, suffixes in scan_specs:
        base_dir = resolved_root / rel_dir
        if not base_dir.is_dir():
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
    required_modules = ("jinja2", "pydantic", "psutil", "loguru")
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
    remote_cargo_jobs: str,
) -> str:
    """Build a compact remote bash runner executing `verify_local.py --local` under per-slug `flock`."""
    cache_home = f"{normalized_root}/.cache_home"
    build_cache = f"{cache_home}/forersi/worktree-build/{slug}"
    short_slug = hashlib.sha256(slug.encode("utf-8")).hexdigest()[:8]
    flags = ["--local"]
    if skip_wheel_e2e:
        flags.append("--skip-wheel-e2e")
    if include_terminal_hooks:
        flags.append("--full-terminal")
    quoted_flags = " ".join(shlex.quote(flag) for flag in flags)
    return f"""set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/bin:$PATH"
export {VERIFY_REMOTE_ACTIVE_ENV_VAR}=1
export FORERSI_VERIFY_LOCAL_ONLY=1
export FORERSI_VERIFY_TERMINAL={'1' if include_terminal_hooks else '0'}
export CARGO_BUILD_JOBS={shlex.quote(remote_cargo_jobs)}
export CARGO_TARGET_DIR={shlex.quote(build_cache + '/cargo-target')}
export ZIG_LOCAL_CACHE_DIR={shlex.quote(build_cache + '/zig-cache')}
export FORERSI_TERMINAL_CACHE_DIR={shlex.quote(cache_home + '/forersi/terminal-bin')}
export PRE_COMMIT_HOME={shlex.quote(cache_home + '/pre-commit')}
export UV_CACHE_DIR={shlex.quote(cache_home + '/uv')}
export UV_TOOL_DIR={shlex.quote(cache_home + '/uv-tools')}
export UV_PYTHON_INSTALL_DIR={shlex.quote(cache_home + '/uv-python')}
export MPLCONFIGDIR={shlex.quote(cache_home + '/matplotlib')}
export XDG_DATA_HOME={shlex.quote(cache_home + '/xdg-data')}
export TMPDIR="/dev/shm/fv-{short_slug}-$$"
export XDG_STATE_HOME="$TMPDIR/st"
mkdir -p "$TMPDIR" "$XDG_STATE_HOME" "$CARGO_TARGET_DIR" "$ZIG_LOCAL_CACHE_DIR"
trap 'rm -rf "$TMPDIR"' EXIT
exec 9>{shlex.quote(remote_workspace + '.lock')}
flock -x 9
cd {shlex.quote(remote_workspace)}
if [ ! -d .git ]; then
  git init -q -b main 2>/dev/null || git init -q
  git config user.email "verify@forersi.local"
  git config user.name "ForeRSI Verify"
fi
git add -A
git commit -q --allow-empty -m "verify-sync"
uv sync --frozen --no-install-project --quiet
.venv/bin/python scripts/verify_local.py {quoted_flags}
"""


def escape_rsync_literal_pattern(rel_path: str) -> str:
    """Anchor `rel_path` to the transfer root and escape wildcards only when rsync enables `\\` escapes."""
    anchored = rel_path.lstrip("/")
    if any(ch in anchored for ch in ("*", "?", "[")):
        escaped = (
            anchored.replace("\\", "\\\\")
            .replace("*", "\\*")
            .replace("?", "\\?")
            .replace("[", "\\[")
        )
        return f"/{escaped}"
    return f"/{anchored}"


def collect_git_ignored_rsync_excludes(repository_root: Path) -> list[str] | None:
    """Return root-anchored rsync exclude patterns honoring root/nested `.gitignore`, `.git/info/exclude`, and `core.excludesFile`."""
    if not (repository_root / ".git").exists():
        return []
    if shutil.which("git") is None:
        return None
    ignored_paths = run_git_nul_paths(
        repository_root,
        "ls-files",
        "-z",
        "--others",
        "--ignored",
        "--exclude-standard",
        "--directory",
    )
    if ignored_paths is None:
        return None
    return [escape_rsync_literal_pattern(path) for path in ignored_paths]


def run_remote_verification(
    resolved_root: Path,
    target: RemoteVerifyTarget,
    *,
    skip_wheel_e2e: bool,
    include_terminal_hooks: bool,
) -> int:
    """Sync `resolved_root` to `target` and execute parallel verification in a monitored process group.

    Remote execution lifecycle:
        resolve_and_prepare_remote_root (reject `/` & `/home` via `df -P`, enforce >=10 GiB free)
          --> rsync --delete under per-slug remote `flock` with full Git ignore parity (`--exclude-from`)
          --> launch `setsid bash` over open-stdin SSH pipe (acquires same per-slug `flock` + runs `verify_local.py --local`)
          --> `finally:` clean local transient build dirs & check clean-tree invariant
    """
    slug = compute_worktree_slug(resolved_root)
    normalized_root = resolve_and_prepare_remote_root(target, slug=slug)
    if normalized_root is None:
        return 1

    git_ignored_excludes = collect_git_ignored_rsync_excludes(resolved_root)
    if git_ignored_excludes is None:
        sys.stderr.write(
            f"FAILED [verify-remote] Unable to enumerate Git-ignored paths in `{resolved_root}`.\n"
        )
        return 1

    remote_workspace = f"{normalized_root}/dev-workspaces/forersi-verify/{slug}"
    remote_lock_file = f"{remote_workspace}.lock"
    sys.stdout.write(
        f"\n==> [verify-remote] Syncing `{resolved_root}` -> `{target.host}:{remote_workspace}`\n"
    )
    sys.stdout.flush()

    try:
        rsync_base_command = [
            "rsync",
            "-az",
            "--delete",
            f"--rsync-path=flock -x {shlex.quote(remote_lock_file)} rsync",
            *(f"--exclude={pattern}" for pattern in RSYNC_EXCLUDES),
        ]
        if git_ignored_excludes:
            sync_tmp_parent = resolve_local_verify_tmp_root(resolved_root)
            sync_tmp_parent.mkdir(parents=True, exist_ok=True)
            try:
                with tempfile.TemporaryDirectory(prefix="rsync-", dir=sync_tmp_parent) as sync_tmp:
                    exclude_list_path = Path(sync_tmp) / "git-ignored.nul"
                    exclude_list_path.write_bytes(
                        b"\0".join(
                            pattern.encode("utf-8", errors="surrogateescape")
                            for pattern in git_ignored_excludes
                        )
                        + b"\0"
                    )
                    synced = subprocess.run(
                        [
                            *rsync_base_command,
                            "--from0",
                            f"--exclude-from={exclude_list_path}",
                            f"{resolved_root}/",
                            f"{target.host}:{remote_workspace}/",
                        ],
                        stdin=subprocess.DEVNULL,
                        check=False,
                        creationflags=subprocess_background_flags(),
                    )
            finally:
                prune_empty_local_tmp_root(sync_tmp_parent, resolved_root)
        else:
            synced = subprocess.run(
                [
                    *rsync_base_command,
                    f"{resolved_root}/",
                    f"{target.host}:{remote_workspace}/",
                ],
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
            remote_cargo_jobs=remote_cargo_jobs,
        )
        encoded_payload = base64.b64encode(remote_script.encode("utf-8")).decode("ascii")
        bash_payload = f'eval "$(printf %s {shlex.quote(encoded_payload)} | base64 -d)"'
        remote_command = (
            f"exec 7<&0; if command -v setsid >/dev/null 2>&1; then "
            f"setsid bash -c {shlex.quote(bash_payload)} </dev/null; "
            f"else bash -c {shlex.quote(bash_payload)} </dev/null; fi"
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
    from forersi.workflow_runtimes.workflow_check.hygiene import find_stray_build_artifacts

    stray = find_stray_build_artifacts(resolved_root)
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


def has_terminal_or_packaging_changes(
    repository_root: Path,
    *,
    force_full_terminal: bool = False,
) -> bool:
    """Return `True` when `terminal/` or packaging manifests changed relative to `origin/main`."""
    if force_full_terminal or is_ci_environment():
        return True
    terminal_env = os.environ.get("FORERSI_VERIFY_TERMINAL")
    if terminal_env == "1":
        return True
    if terminal_env == "0":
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
        for prefix in TERMINAL_TRIGGER_PREFIXES
    )


def build_verification_env(*, include_terminal_hooks: bool) -> dict[str, str]:
    """Build verification subprocess env with shared Cargo/Zig cache, job cap, and hook filter."""
    env = dict(os.environ)
    env[VERIFY_LOCK_HELD_ENV_VAR] = "1"
    cache_root = resolve_local_build_cache_root()
    if cache_root is not None:
        env.setdefault("CARGO_TARGET_DIR", str(cache_root / "cargo-target"))
        env.setdefault("ZIG_LOCAL_CACHE_DIR", str(cache_root / "zig-cache"))
        env.setdefault("FORERSI_TERMINAL_CACHE_DIR", str(cache_root / "terminal-bin"))
        env.setdefault("CARGO_BUILD_JOBS", DEFAULT_LOCAL_CARGO_JOBS)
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


def resolve_local_verify_tmp_root(repository_root: Path) -> Path:
    """Return `<repo_root>/tmp` for local repo/worktree runs, or `$TMPDIR` on remote/CI runs."""
    resolved = repository_root.expanduser().resolve()
    if is_ci_environment() or os.environ.get(VERIFY_REMOTE_ACTIVE_ENV_VAR) == "1":
        return Path(tempfile.gettempdir())
    if (resolved / "pyproject.toml").is_file() or (resolved / ".git").exists():
        return resolved / "tmp"
    return Path(tempfile.gettempdir())


def resolve_short_verify_state_parent(repository_root: Path) -> Path:
    """Return a short temp parent for `XDG_STATE_HOME` so POSIX `herdr.sock` stays under `sun_path`."""
    candidate = resolve_local_verify_tmp_root(repository_root)
    if os.name == "nt":
        return candidate
    resolved_candidate = candidate.resolve()
    if len(os.fsencode(str(resolved_candidate))) <= MAX_POSIX_STATE_TMP_PARENT_BYTES:
        return resolved_candidate
    default_tmp = Path(tempfile.gettempdir())
    if default_tmp.is_dir():
        resolved_default = default_tmp.resolve()
        if len(os.fsencode(str(resolved_default))) <= MAX_POSIX_STATE_TMP_PARENT_BYTES:
            return resolved_default
    system_tmp = Path("/tmp")
    if system_tmp.is_dir():
        return system_tmp.resolve()
    return default_tmp.resolve()


def prune_empty_local_tmp_root(tmp_root: Path, repository_root: Path) -> None:
    """Remove `<repo_root>/tmp` only when empty after child cleanup."""
    repo_tmp = repository_root.expanduser().resolve() / "tmp"
    if tmp_root.resolve() != repo_tmp:
        return
    with suppress(OSError):
        if repo_tmp.is_dir() and not any(repo_tmp.iterdir()):
            repo_tmp.rmdir()


def resolve_local_host_slug() -> str:
    """Build a short collision-free identifier for the current physical host."""
    raw_host = socket.gethostname().strip().lower() or "local"
    digest = hashlib.sha256(raw_host.encode("utf-8")).hexdigest()[:8]
    safe = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "-" for ch in raw_host).strip("-")
    prefix = (safe or "host")[:24]
    return f"{prefix}-{digest}"


def resolve_worktree_verify_lock_path(repository_root: Path = REPO_ROOT) -> Path:
    """Return the per-worktree lockfile path protecting `repository_root` build dirs across hosts."""
    resolved = repository_root.expanduser().resolve()
    if (resolved / "pyproject.toml").is_file() or (resolved / ".git").exists():
        return resolved / "tmp" / "forersi-verify-worktree.lock"
    slug = compute_worktree_slug(resolved)
    return resolve_host_verify_lock_path(resolved).with_name(f"forersi-verify-wt-{slug}.lock")


def resolve_host_verify_lock_path(repository_root: Path = REPO_ROOT) -> Path:
    """Return a host-local, `TMPDIR`- and `$HOME`-invariant lockfile path isolating one physical host."""
    host_slug = resolve_local_host_slug()
    if os.name == "nt":
        cache_base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return cache_base / "forersi" / "Cache" / f"forersi-verify-host-{host_slug}.lock"
    uid = os.getuid()
    lock_name = f"forersi-verify-host-{host_slug}.lock"
    system_tmp = Path("/tmp")
    if system_tmp.is_dir():
        return system_tmp / f"forersi-verify-locks-{uid}" / lock_name
    cache_root = resolve_local_build_cache_root()
    if cache_root is not None:
        return cache_root / lock_name
    return resolve_local_verify_tmp_root(repository_root) / lock_name


def _ensure_private_posix_lock_dir(directory: Path) -> None:
    """Create and verify a `0o700`, non-symlink, current-UID lock directory on POSIX."""
    if os.name == "nt":
        return
    uid = os.getuid()
    with suppress(FileExistsError):
        os.mkdir(directory, 0o700)
    st = os.lstat(directory)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or st.st_uid != uid:
        raise PermissionError(f"Refusing unsafe lock directory `{directory}`.")
    if stat.S_IMODE(st.st_mode) & 0o077:
        os.chmod(directory, 0o700)
        st = os.lstat(directory)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or st.st_uid != uid:
            raise PermissionError(f"Refusing unsafe lock directory `{directory}`.")


def _open_verified_posix_lock_fd(path: Path, *, require_private_parent: bool = False) -> int:
    """Open a regular, current-UID `0o600` POSIX lockfile with `O_NOFOLLOW | O_NONBLOCK`."""
    if os.name == "nt":
        raise RuntimeError("_open_verified_posix_lock_fd is POSIX-only.")
    uid = os.getuid()
    if require_private_parent:
        _ensure_private_posix_lock_dir(path.parent)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(path), flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != uid:
            raise PermissionError(f"Refusing unsafe lockfile `{path}`.")
        if stat.S_IMODE(st.st_mode) & 0o077:
            with suppress(OSError):
                os.fchmod(fd, 0o600)
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def _acquire_file_lock(
    lock_path: Path,
    *,
    wait_label: str,
    fallback_lock_path: Path | None = None,
    require_private_parent: bool = False,
) -> Generator[None]:
    """Acquire one cross-platform exclusive file lock with bounded wait and optional fallback path."""
    if os.name == "nt":
        import msvcrt

        lock_path.parent.mkdir(parents=True, exist_ok=True)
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
                            f"==> [verify-lock] Waiting for {wait_label} ({lock_path})...\n"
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

    active_path = lock_path
    try:
        fd = _open_verified_posix_lock_fd(
            active_path,
            require_private_parent=require_private_parent,
        )
    except OSError:
        if fallback_lock_path is not None and fallback_lock_path != active_path:
            active_path = fallback_lock_path
            fd = _open_verified_posix_lock_fd(active_path, require_private_parent=False)
        else:
            uid_suffix = f"-{os.getuid()}"
            if not active_path.stem.endswith(uid_suffix):
                active_path = active_path.with_name(f"{active_path.stem}{uid_suffix}.lock")
            fd = _open_verified_posix_lock_fd(active_path, require_private_parent=False)

    try:
        deadline = time.monotonic() + VERIFY_LOCK_TIMEOUT_SECONDS
        announced_wait = False
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting {VERIFY_LOCK_TIMEOUT_SECONDS:.0f}s for {active_path}"
                    ) from None
                if not announced_wait:
                    sys.stdout.write(
                        f"==> [verify-lock] Waiting for {wait_label} ({active_path})...\n"
                    )
                    sys.stdout.flush()
                    announced_wait = True
                time.sleep(0.5)
        try:
            yield
        finally:
            with suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


@contextmanager
def acquire_global_verify_lock(repository_root: Path = REPO_ROOT) -> Generator[None]:
    """Serialize verification per worktree across hosts and per physical host across worktrees.

    Lock hierarchy (strict 2-level DAG, deadlock-free):
        worktree lock (<worktree>/tmp/forersi-verify-worktree.lock)
          --> host lock (/tmp/forersi-verify-locks-<uid>/forersi-verify-host-<host>.lock,
                         falling back to user-level cache root; skipped under --remote offload)
    """
    if is_ci_environment() or os.environ.get(VERIFY_LOCK_HELD_ENV_VAR) == "1":
        yield
        return

    resolved = repository_root.expanduser().resolve()
    worktree_lock = resolve_worktree_verify_lock_path(resolved)
    with _acquire_file_lock(
        worktree_lock,
        wait_label="active verify_local.py run in this worktree",
    ):
        if os.environ.get(VERIFY_REMOTE_ACTIVE_ENV_VAR) == "1":
            yield
            return
        host_lock = resolve_host_verify_lock_path(resolved)
        cache_root = resolve_local_build_cache_root()
        host_fallback = (
            cache_root / f"forersi-verify-host-{resolve_local_host_slug()}.lock"
            if cache_root is not None
            else None
        )
        with _acquire_file_lock(
            host_lock,
            wait_label="active verify_local.py run on this host",
            fallback_lock_path=host_fallback,
            require_private_parent=(os.name != "nt" and host_lock.parent.parent == Path("/tmp")),
        ):
            yield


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
            if not run_step(
                "wheel-build",
                ("uv", "build", "--wheel", "--out-dir", str(dist_dir)),
                cwd=resolved_root,
                env=verify_env,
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
                env=verify_env,
            ):
                return False
            pytest_cache = dist_dir / "pytest-cache"
            pytest_workers = resolve_pytest_worker_count(verify_env)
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
                env=verify_env,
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


def is_ci_environment() -> bool:
    """Return `True` when running inside an automated CI runner (preserving CI cache paths)."""
    return bool(os.environ.get("CI")) or os.environ.get("GITHUB_ACTIONS") == "true"


def subprocess_background_flags() -> int:
    """Return Windows background creation flags without importing project dependencies pre-offload."""
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


if __name__ == "__main__":
    raise SystemExit(main())
