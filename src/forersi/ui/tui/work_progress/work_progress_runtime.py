# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stage a self-contained `.pyz` entry archive for detached macOS `Work progress` panes."""

import json
import sys
from contextlib import suppress
from importlib.metadata import distribution
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import forersi
from forersi.utils.terminal import run_terminal

__all__ = [
    "archive_matches_sources",
    "prepare_progress_runtime",
    "write_archive_stamp",
]


async def prepare_progress_runtime(
    session_name: str,
    *,
    known_session_dir: Path | None = None,
    server_running: bool = False,
) -> Path | None:
    """Stage `work-progress-pane.pyz` inside the terminal session directory on macOS.

    Called by `TuiRunner.start_server()`. Returns `None` on non-macOS platforms, where the pane
    executes `-m forersi.ui.tui.work_progress.work_progress_runner` directly.

    On macOS, background terminal servers launched outside TCC-protected folders (such as
    `~/Desktop` or `~/Documents`) cannot traverse an editable checkout inside those folders when
    spawning a pane subprocess. Packaging `forersi/*.py` into `session_dir/work-progress-pane.pyz`
    from the foreground CLI process (which already holds terminal TCC consent) lets the pane run
    cleanly without triggering macOS permission errors.

    Archive preparation flow:
        `sys.platform != "darwin"` --> return `None`
        resolve `session_dir` (direct path when `known_session_dir` is supplied, else `session info --json`):
            +-- non-editable & `.pyz` exists & server running --> reuse `target`
            +-- editable & `.pyz` newer than all `forersi/**/*.py` with matching member set
            |                                                 --> reuse `target`
            +-- otherwise --> build staged `.pyz` in `session_dir` --> atomically `replace()` `target`
    """
    if sys.platform != "darwin":
        return None
    if known_session_dir is not None:
        session_dir = known_session_dir
        running = server_running
    else:
        result = await run_terminal(
            ["session", "info", "--json"], session_name, capture_output=True
        )
        session = json.loads(result.stdout)
        session_dir = Path(session["session_dir"])
        running = bool(session["running"])
    target = session_dir / "work-progress-pane.pyz"
    stamp_path = session_dir / "work-progress-pane.stamp.json"
    origin = distribution("forersi").read_text("direct_url.json")
    editable = bool(origin and json.loads(origin).get("dir_info", {}).get("editable"))
    if not editable and running and target.is_file():
        pkg_mtime_ns = installed_ui_package_mtime_ns()
        try:
            if target.stat().st_mtime_ns >= pkg_mtime_ns:
                return target
        except OSError:
            pass

    sources: list[tuple[Path, str]] = []
    editable_roots: tuple[str, ...] = ()
    max_source_mtime_ns = 0
    if editable:
        package = Path(forersi.__file__).resolve().parent
        editable_roots = tuple(
            entry for entry in sys.path if entry and Path(entry).resolve() == package.parent
        )
        for source in package.rglob("*.py"):
            mtime_ns = source.stat().st_mtime_ns
            max_source_mtime_ns = max(max_source_mtime_ns, mtime_ns)
            sources.append((source, source.relative_to(package.parent).as_posix()))
        if archive_matches_sources(
            target,
            sources,
            max_source_mtime_ns=max_source_mtime_ns,
            stamp_path=stamp_path,
        ):
            return target

    # Switch out of the project working directory immediately so UI imports never probe cwd.
    bootstrap = "import os, sys\nos.chdir(os.path.dirname(sys.argv[0]))\n"
    if editable:
        # Python scans editable `.pth` entries whenever optional modules are probed; remove
        # the source checkout root from `sys.path` and serve `forersi` from this `.pyz`.
        bootstrap += (
            f"sys.path[:] = [entry for entry in sys.path if entry not in {editable_roots!r}]\n"
        )
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    staged_path: Path | None = None
    try:
        with NamedTemporaryFile(dir=target.parent, delete=False) as staged:
            staged_path = Path(staged.name)
            with ZipFile(staged, "w") as archive:
                for source, arcname in sources:
                    archive.write(source, arcname)
                archive.writestr(
                    "__main__.py",
                    bootstrap
                    + (
                        "from forersi.ui.tui.work_progress.work_progress_runner import run_embedded_page\n"
                        "run_embedded_page()\n"
                    ),
                )
        staged_path.replace(target)
    finally:
        if staged_path is not None:
            with suppress(OSError):
                staged_path.unlink(missing_ok=True)
    if editable:
        write_archive_stamp(stamp_path, target, len(sources), max_source_mtime_ns)
    return target


def installed_ui_package_mtime_ns() -> int:
    """Return the latest `st_mtime_ns` across `forersi/__init__.py` and `ui/tui/work_progress/**/*.py`."""
    pkg_init = Path(forersi.__file__).resolve()
    ui_dir = pkg_init.parent / "ui" / "tui" / "work_progress"
    latest = 0
    for candidate in (pkg_init, *(ui_dir.rglob("*.py") if ui_dir.is_dir() else ())):
        try:
            latest = max(latest, candidate.stat().st_mtime_ns)
        except OSError:
            continue
    return latest


def archive_matches_sources(
    target: Path,
    sources: list[tuple[Path, str]],
    *,
    max_source_mtime_ns: int | None = None,
    stamp_path: Path | None = None,
) -> bool:
    """Return `True` when `target` is newer than every file in `sources` with the identical `.py` member set."""
    try:
        target_mtime_ns = target.stat().st_mtime_ns
        resolved_max_mtime_ns = (
            max_source_mtime_ns
            if max_source_mtime_ns is not None
            else max((source.stat().st_mtime_ns for source, _ in sources), default=0)
        )
        if target_mtime_ns < resolved_max_mtime_ns:
            return False
        if stamp_path is not None and stamp_path.is_file():
            try:
                stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
                if (
                    isinstance(stamp, dict)
                    and stamp.get("archive_mtime_ns") == target_mtime_ns
                    and stamp.get("source_count") == len(sources)
                    and stamp.get("max_source_mtime_ns") == resolved_max_mtime_ns
                ):
                    return True
            except (OSError, ValueError):
                pass
        with ZipFile(target, "r") as archive:
            names = archive.namelist()
    except (OSError, BadZipFile):
        return False
    if "__main__.py" not in names:
        return False
    bundled_py = {name for name in names if name.startswith("forersi/") and name.endswith(".py")}
    matched = bundled_py == {arcname for _, arcname in sources}
    if matched and stamp_path is not None:
        write_archive_stamp(stamp_path, target, len(sources), resolved_max_mtime_ns)
    return matched


def write_archive_stamp(
    stamp_path: Path,
    target: Path,
    source_count: int,
    max_source_mtime_ns: int,
) -> None:
    """Record `(archive_mtime_ns, source_count, max_source_mtime_ns)` so repeat opens skip `ZipFile` scans."""
    with suppress(OSError):
        stamp_path.write_text(
            json.dumps(
                {
                    "archive_mtime_ns": target.stat().st_mtime_ns,
                    "source_count": source_count,
                    "max_source_mtime_ns": max_source_mtime_ns,
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
