# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Git-root path resolution and atomic owner-only (`0700`) UTF-8 file writes."""

from pathlib import Path
from tempfile import NamedTemporaryFile


def resolve_project_path(path: Path) -> Path:
    """Resolve relative `path` against the enclosing `.git` root, or `Path.cwd()` outside Git.

    Called by `fore_rsi.main`, `sessions.host`, and `rsi_workflows` when normalizing `--cache-dir`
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


def write_private_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 `text` to `path` inside a `0700` parent directory.

    Used across `agent_runtimes` (`.mcp-url`, `.session`, `fork.json`, `.instructions.md`),
    `workflow_runtimes` (`workflow.json`, task/pool/Watchdog files), `reporting` (`report.md`),
    and `config` (`ui-language`). Stages a sibling `NamedTemporaryFile` in `path.parent` before
    calling `Path.replace` so concurrent readers never observe truncated JSON or capability URLs,
    and unlinks any leftover staging file on failure.
    """
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(text)
            temporary.close()
            temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
