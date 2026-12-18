# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Discover and resolve built-in starter task Markdown specs and companion data directories.

Provides one single source of truth for starter tasks shipped in both editable checkouts
(`tasks/...`) and installed wheels (`share/forersi/tasks/...`) so wheel users can run
`forersi --session house-prices --task house-prices-cpu` from any clean directory without cloning
the ForeRSI repository.
"""

from __future__ import annotations

import functools
import subprocess
from collections.abc import Mapping
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.session_location import STARTER_CWD_DIR_NAME

__all__ = [
    "BUILTIN_STARTER_DATA_FILES",
    "BUILTIN_STARTER_TASKS",
    "available_builtin_task_names",
    "builtin_task_data_dir",
    "builtin_task_data_files",
    "builtin_task_name_for_path",
    "discover_builtin_tasks",
    "prepare_builtin_starter_working_directory",
    "resolve_task_path",
]

BUILTIN_STARTER_TASKS: Mapping[str, tuple[str, ...]] = {
    "house-prices-cpu": ("kaggle", "house-prices-cpu.md"),
    "house-prices-cpu_zh": ("kaggle", "house-prices-cpu_zh.md"),
}

BUILTIN_STARTER_DATA_FILES: Mapping[str, tuple[str, ...]] = {
    "house-prices-cpu": ("ames_housing.csv.gz", "LICENSE-MODELDATA-MIT.txt"),
    "house-prices-cpu_zh": ("ames_housing.csv.gz", "LICENSE-MODELDATA-MIT.txt"),
}


@functools.cache
def discover_builtin_tasks() -> Mapping[str, Path]:
    """Return resolved absolute paths for all packaged built-in starter tasks.

    Called by `resolve_task_path`, `builtin_task_name_for_path`, `builtin_task_data_dir`, and
    `session_location.rebase_task_file_path`.

    Resolution flow:
        check live ForeRSI source checkout (`<repo>/tasks/...` with `pyproject.toml`)
            +-- all built-in starters present --> return live checkout paths (editable parity)
            +-- wheel / installed environment --> scan `distribution("forersi").files` for
                                                  trailing `("share", "forersi", "tasks", *parts)`
                                                  and locate installed files across POSIX & Windows
    """
    source_repo_root = Path(__file__).resolve().parents[3]
    source_tasks_root = source_repo_root / "tasks"
    if (source_repo_root / "pyproject.toml").is_file() and source_tasks_root.is_dir():
        source_resolved: dict[str, Path] = {}
        for task_name, relative_parts in BUILTIN_STARTER_TASKS.items():
            candidate = source_tasks_root.joinpath(*relative_parts)
            if candidate.is_file():
                source_resolved[task_name] = candidate.resolve()
        if len(source_resolved) == len(BUILTIN_STARTER_TASKS):
            return source_resolved

    try:
        package = distribution("forersi")
    except PackageNotFoundError:
        return {}

    expected_tails = {
        ("share", "forersi", "tasks", *relative_parts): task_name
        for task_name, relative_parts in BUILTIN_STARTER_TASKS.items()
    }
    installed_resolved: dict[str, Path] = {}
    for record in package.files or ():
        for expected_tail, task_name in expected_tails.items():
            if task_name in installed_resolved:
                continue
            if record.parts[-len(expected_tail) :] == expected_tail:
                located = Path(str(package.locate_file(record)))
                candidate = located.parent.resolve() / located.name
                if candidate.is_file():
                    installed_resolved[task_name] = candidate
                break
        if len(installed_resolved) == len(BUILTIN_STARTER_TASKS):
            break
    return installed_resolved


def available_builtin_task_names() -> tuple[str, ...]:
    """Return sorted names of built-in starter tasks available in this ForeRSI installation."""
    return tuple(sorted(discover_builtin_tasks()))


def resolve_task_path(task: Path | str) -> Path | None:
    """Resolve a `--task` value to an existing local Markdown file or a built-in starter task.

    Called by `cli.validation.validate_config`, `sessions.host`, and
    `WorkflowRunner.conflicting_new_session_options`. Existing local files always take precedence
    over built-in starter task names. Returns `None` when no local file or built-in starter matches.
    """
    raw_text = str(task).strip()
    if not raw_text:
        return None
    expanded = Path(raw_text).expanduser()
    if expanded.is_file():
        return expanded.resolve()
    return discover_builtin_tasks().get(raw_text)


def builtin_task_name_for_path(path_or_raw: Path | str) -> str | None:
    """Return the built-in starter task name matching `path_or_raw`, or `None` for custom tasks.

    Recognizes bare built-in names (`house-prices-cpu`), existing local files whose resolved path
    or normalized UTF-8 contents match a packaged starter task, and non-existent cross-machine
    saved paths ending in `tasks/<relative_path>`. Modified local files on disk always return
    `None` so custom user task copies never inherit built-in starter staging or bypass `--task`
    conflict detection.
    """
    raw_text = str(path_or_raw).strip()
    if not raw_text:
        return None
    if raw_text in BUILTIN_STARTER_TASKS:
        return raw_text

    builtin_tasks = discover_builtin_tasks()
    local_candidate = Path(raw_text).expanduser()
    exists_locally = False
    with suppress(OSError):
        exists_locally = local_candidate.is_file()
    if exists_locally:
        with suppress(OSError):
            resolved_candidate = local_candidate.resolve()
            for task_name, builtin_path in builtin_tasks.items():
                if resolved_candidate == builtin_path:
                    return task_name
            candidate_bytes = read_normalized_task_bytes(resolved_candidate)
            if candidate_bytes is not None:
                for task_name, builtin_path in builtin_tasks.items():
                    if candidate_bytes == read_normalized_task_bytes(builtin_path):
                        return task_name
        return None

    normalized = raw_text.replace("\\", "/")
    for task_name, relative_parts in BUILTIN_STARTER_TASKS.items():
        relative_posix = "tasks/" + "/".join(relative_parts)
        if normalized == relative_posix or normalized.endswith(f"/{relative_posix}"):
            return task_name
    return None


def builtin_task_data_dir(task_path: Path) -> Path | None:
    """Return the packaged sibling `data/` directory when `task_path` is a built-in starter task.

    Always resolves from `discover_builtin_tasks()[task_name].parent / "data"` rather than an
    arbitrary user directory so custom local `data/` trees are never staged into a session.
    """
    task_name = builtin_task_name_for_path(task_path)
    if task_name is None:
        return None
    if (builtin_path := discover_builtin_tasks().get(task_name)) is not None:
        packaged_data = builtin_path.parent / "data"
        if packaged_data.is_dir():
            return packaged_data.resolve()
    return None


def builtin_task_data_files(task_path: Path) -> tuple[Path, ...]:
    """Return the declared packaged companion data files for a built-in starter `task_path`."""
    task_name = builtin_task_name_for_path(task_path)
    if task_name is None:
        return ()
    packaged_data = builtin_task_data_dir(task_path)
    if packaged_data is None:
        return ()
    declared_names = BUILTIN_STARTER_DATA_FILES.get(task_name, ())
    files: list[Path] = []
    for filename in declared_names:
        candidate = packaged_data / filename
        if not candidate.is_symlink() and candidate.is_file():
            files.append(candidate)
    return tuple(files)


def prepare_builtin_starter_working_directory(session_directory: Path) -> Path:
    """Create `<session_directory>/runtime/starter_cwd` with an empty Git boundary for starter runs.

    Called by `sessions.host` when launching a built-in starter task so agent CLIs (`pi`, `codex`,
    `claude`, `agy`) never walk upward into an enclosing repository (such as a `fore-rsi` checkout)
    to auto-load unrelated `AGENTS.md` / `CLAUDE.md` files or snapshot unrelated code.
    """
    starter_cwd = (
        session_directory.resolve() / WorkflowConfig.RUNTIME_DIR_NAME / STARTER_CWD_DIR_NAME
    )
    starter_cwd.mkdir(mode=0o700, parents=True, exist_ok=True)
    git_marker = starter_cwd / ".git"
    if not git_marker.exists():
        initialized = False
        with suppress(OSError, subprocess.SubprocessError):
            result = subprocess.run(
                ["git", "init", "-q"],
                cwd=str(starter_cwd),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=10,
                check=False,
                creationflags=BACKGROUND_PROCESS_FLAGS,
            )
            initialized = result.returncode == 0 and git_marker.exists()
        if not initialized and not git_marker.exists():
            (git_marker / "objects").mkdir(mode=0o700, parents=True, exist_ok=True)
            (git_marker / "refs").mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(git_marker / "HEAD", "ref: refs/heads/main\n")
    return starter_cwd


def read_normalized_task_bytes(path: Path) -> bytes | None:
    """Read UTF-8 task text with normalized LF newlines as bytes, or `None` on decode/IO failure."""
    with suppress(OSError, UnicodeError):
        normalized = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
        return normalized.encode("utf-8")
    return None
