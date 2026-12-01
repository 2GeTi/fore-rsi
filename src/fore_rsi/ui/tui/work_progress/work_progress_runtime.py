# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stage a self-contained `.pyz` entry archive for detached macOS `Work progress` panes."""

import json
import shutil
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import fore_rsi
from fore_rsi.utils.terminal import run_terminal

STAGED_KNOWLEDGE_DIR_NAME = "builtin_knowledge"


async def prepare_progress_runtime(session_name: str) -> Path | None:
    """Stage `work-progress-pane.pyz` inside the terminal session directory on macOS.

    Called by `TuiRunner.start_server()`. Returns `None` on non-macOS platforms, where the pane
    executes `-m fore_rsi.ui.tui.work_progress.work_progress_runner` directly.

    On macOS, background terminal servers launched outside TCC-protected folders (such as
    `~/Desktop` or `~/Documents`) cannot traverse an editable checkout inside those folders when
    spawning a pane subprocess. Packaging `fore_rsi/*.py` into `session_dir/work-progress-pane.pyz`
    from the foreground CLI process (which already holds terminal TCC consent) lets the pane run
    cleanly without triggering macOS permission errors.

    Archive preparation flow:
        `sys.platform != "darwin"` --> return `None`
        query `session info --json`:
            +-- server already running & `.pyz` exists --> reuse existing `target`
            +-- otherwise --> build staged `.pyz` in `session_dir`:
                +-- editable install --> bundle `fore_rsi/**/*.py` & strip editable `sys.path` root
                +-- wheel install    --> write minimal `__main__.py` `chdir` + runner bootstrap
                --> atomically `replace()` `target` --> return `target`
    """
    if sys.platform != "darwin":
        return None
    result = await run_terminal(
        ["session", "info", "--json"], session_name, capture_output=True
    )
    session = json.loads(result.stdout)
    target = Path(session["session_dir"]) / "work-progress-pane.pyz"
    origin = distribution("fore-rsi").read_text("direct_url.json")
    editable = origin and json.loads(origin).get("dir_info", {}).get("editable")
    if session["running"] and target.is_file() and not editable:
        return target
    # Switch out of the project working directory immediately so UI imports never probe cwd.
    bootstrap = "import os, sys\nos.chdir(os.path.dirname(sys.argv[0]))\n"
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile(dir=target.parent, delete_on_close=False) as staged:
        with ZipFile(staged, "w") as archive:
            if editable:
                package = Path(fore_rsi.__file__).resolve().parent
                # Python scans editable `.pth` entries whenever optional modules are probed; remove
                # the source checkout root from `sys.path` and serve `fore_rsi` from this `.pyz`.
                editable_roots = tuple(
                    entry
                    for entry in sys.path
                    if entry and Path(entry).resolve() == package.parent
                )
                bootstrap += (
                    f"sys.path[:] = [entry for entry in sys.path if entry not in {editable_roots!r}]\n"
                )
                for source in package.rglob("*.py"):
                    archive.write(source, source.relative_to(package.parent))
                stage_builtin_knowledge(package, target.parent / STAGED_KNOWLEDGE_DIR_NAME)
            archive.writestr(
                "__main__.py",
                bootstrap
                + (
                    "from fore_rsi.ui.tui.work_progress.work_progress_runner import run_embedded_page\n"
                    "run_embedded_page()\n"
                ),
            )
        staged.close()
        Path(staged.name).replace(target)
    return target


def stage_builtin_knowledge(package_dir: Path, destination_root: Path) -> None:
    """Mirror built-in workflow `knowledge_base/` Markdown trees beside `work-progress-pane.pyz`."""
    workflows_dir = package_dir / "rsi_workflows"
    if not workflows_dir.is_dir():
        return
    for kb_dir in workflows_dir.glob("*/knowledge_base"):
        if kb_dir.is_dir():
            dest = destination_root / kb_dir.parent.name / kb_dir.name
            shutil.copytree(kb_dir, dest, dirs_exist_ok=True)
