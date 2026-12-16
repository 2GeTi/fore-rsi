# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Git-root path resolution and atomic owner-only (`0700`) UTF-8 file writes."""

import os
import shutil
import stat
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

__all__ = [
    "remove_directory_tree",
    "resolve_project_path",
    "stage_runtime_asset",
    "write_private_bytes",
    "write_private_text",
]


def resolve_project_path(path: Path) -> Path:
    """Resolve relative `path` against the enclosing `.git` root, or `Path.cwd()` outside Git.

    Called by `forersi.main`, `sessions.host`, and `workflow_runtimes.loader` when normalizing `--cache-dir`
    and local workflow module paths so commands invoked from repository subdirectories address the
    same project root. Absolute paths (after `~` expansion) are returned unchanged.
    """
    path = path.expanduser()
    if path.is_absolute():
        return path
    startup_dir = Path.cwd()
    project_root = next(
        (
            directory
            for directory in (startup_dir, *startup_dir.parents)
            if (directory / ".git").exists()
        ),
        startup_dir,
    )
    return (project_root / path).resolve()


def write_private_text(path: Path, text: str, *, newline: str | None = None) -> None:
    """Atomically write UTF-8 `text` to `path` inside a `0700` parent directory.

    Used across `agent_runtimes` (`.mcp-url`, `.session`, `.instructions.md`),
    `workflow_runtimes` (`workflow.json`, task/pool/Watchdog files), `reporting` (`report.md`),
    and `config` (`ui-language`). Stages a sibling `NamedTemporaryFile` in `path.parent` before
    calling `Path.replace` so concurrent readers never observe truncated JSON or capability URLs,
    and unlinks any leftover staging file on failure. Pass `newline="\n"` for formats that require
    LF on every platform.
    """
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline=newline, dir=path.parent, delete_on_close=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(text)
            temporary.close()
            temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_private_bytes(path: Path, data: bytes) -> None:
    """Atomically write raw `data` bytes to `path` inside a `0700` parent directory."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, delete_on_close=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(data)
            temporary.close()
            temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def stage_runtime_asset(source: Path, namespace: str) -> Path:
    """Mirror helper script or plugin `source` under `user_state_dir()/runtime-assets/<namespace>/`.

    Called by `agent_runtimes` when building pane/hook commands so detached subprocesses on macOS
    never traverse TCC-protected editable checkouts (`~/Desktop`, `~/Documents`, `~/Downloads`)
    while still picking up live local edits automatically. Falls back to an already-staged copy or
    `libexec/forersi/<name>` when called from an unprivileged subprocess.
    """
    target: Path | None = None
    try:
        # Break import cycle with forersi.config.
        from forersi.config import user_state_dir

        target = user_state_dir() / "runtime-assets" / namespace / source.name
        if source.is_dir():
            expected_files: set[Path] = set()
            for child in source.rglob("*"):
                if "__pycache__" in child.parts or not child.is_file():
                    continue
                dest = target / child.relative_to(source)
                expected_files.add(dest.resolve())
                content = child.read_text(encoding="utf-8")
                encoded = content.encode("utf-8")
                if not dest.is_file() or dest.read_bytes() != encoded:
                    write_private_text(dest, content)
            if target.is_dir():
                for existing in sorted(target.rglob("*"), reverse=True):
                    if existing.is_file() and existing.resolve() not in expected_files:
                        existing.unlink(missing_ok=True)
                    elif existing.is_dir():
                        with suppress(OSError):
                            existing.rmdir()
            return target.resolve()

        content = source.read_text(encoding="utf-8")
        encoded = content.encode("utf-8")
        if not target.is_file() or target.read_bytes() != encoded:
            write_private_text(target, content)
        return target.resolve()
    except (ImportError, OSError, UnicodeError):
        if target is not None and target.exists():
            return target.resolve()
        try:
            # Break import cycle with forersi.utils.terminal.
            from forersi.utils.terminal import terminal_executable

            installed = terminal_executable().with_name(source.name)
            if installed.exists():
                return installed.resolve()
        except (ImportError, OSError):
            pass
        return source


def remove_directory_tree(path: Path, *, ignore_errors: bool = False) -> None:
    """Recursively remove `path`, clearing read-only file bits (such as Windows `.git/objects`).

    Called by `WorkflowRunner.delete_workflow_session`, `reclaim_retired_workspaces`, and
    `workspace_provisioning` so read-only Git packfiles on Windows never trigger `PermissionError`
    or survive best-effort `rmtree` passes. Missing `path` is treated as a no-op.
    """

    def handle_remove_error(
        func: Callable[[str], object],
        failed_path: str,
        exc: BaseException,
    ) -> None:
        if isinstance(exc, FileNotFoundError):
            return
        if isinstance(exc, PermissionError):
            parent = os.path.dirname(failed_path)
            if parent:
                with suppress(OSError):
                    os.chmod(parent, stat.S_IRWXU)
            with suppress(OSError):
                mode = stat.S_IRWXU if os.path.isdir(failed_path) else stat.S_IWRITE | stat.S_IREAD
                os.chmod(failed_path, mode)
            try:
                func(failed_path)
                return
            except FileNotFoundError:
                return
            except OSError:
                if ignore_errors:
                    return
                raise
        if ignore_errors:
            return
        raise exc

    try:
        shutil.rmtree(path, onexc=handle_remove_error)
    except FileNotFoundError:
        return
    except OSError:
        if not ignore_errors:
            raise
