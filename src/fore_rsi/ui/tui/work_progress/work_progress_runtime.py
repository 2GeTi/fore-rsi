# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stage a self-contained `.pyz` entry archive for detached macOS `Work progress` panes."""

import json
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import fore_rsi
from fore_rsi.utils.terminal import run_terminal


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
            +-- non-editable & `.pyz` exists & server running --> reuse `target`
            +-- editable & `.pyz` newer than all `fore_rsi/**/*.py` with matching member set
            |                                                 --> reuse `target`
            +-- otherwise --> build staged `.pyz` in `session_dir` --> atomically `replace()` `target`
    """
    if sys.platform != "darwin":
        return None
    result = await run_terminal(
        ["session", "info", "--json"], session_name, capture_output=True
    )
    session = json.loads(result.stdout)
    target = Path(session["session_dir"]) / "work-progress-pane.pyz"
    origin = distribution("fore-rsi").read_text("direct_url.json")
    editable = bool(origin and json.loads(origin).get("dir_info", {}).get("editable"))
    if not editable and session["running"] and target.is_file():
        return target

    sources: list[tuple[Path, str]] = []
    editable_roots: tuple[str, ...] = ()
    if editable:
        package = Path(fore_rsi.__file__).resolve().parent
        editable_roots = tuple(
            entry
            for entry in sys.path
            if entry and Path(entry).resolve() == package.parent
        )
        sources = [
            (source, source.relative_to(package.parent).as_posix())
            for source in package.rglob("*.py")
        ]
        if archive_matches_sources(target, sources):
            return target

    # Switch out of the project working directory immediately so UI imports never probe cwd.
    bootstrap = "import os, sys\nos.chdir(os.path.dirname(sys.argv[0]))\n"
    if editable:
        # Python scans editable `.pth` entries whenever optional modules are probed; remove
        # the source checkout root from `sys.path` and serve `fore_rsi` from this `.pyz`.
        bootstrap += (
            f"sys.path[:] = [entry for entry in sys.path if entry not in {editable_roots!r}]\n"
        )
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with NamedTemporaryFile(dir=target.parent, delete_on_close=False) as staged:
        with ZipFile(staged, "w") as archive:
            for source, arcname in sources:
                archive.write(source, arcname)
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


def archive_matches_sources(target: Path, sources: list[tuple[Path, str]]) -> bool:
    """Return `True` when `target` is newer than every file in `sources` with the identical `.py` member set."""
    try:
        target_mtime_ns = target.stat().st_mtime_ns
        max_source_mtime_ns = max(
            (source.stat().st_mtime_ns for source, _ in sources),
            default=0,
        )
        if target_mtime_ns < max_source_mtime_ns:
            return False
        with ZipFile(target, "r") as archive:
            names = archive.namelist()
    except (OSError, BadZipFile):
        return False
    if "__main__.py" not in names:
        return False
    bundled_py = {name for name in names if name.startswith("fore_rsi/") and name.endswith(".py")}
    return bundled_py == {arcname for _, arcname in sources}
