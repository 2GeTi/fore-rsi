# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stage a TCC-safe real-filesystem `forersi` package tree for macOS `Work progress` panes."""

from __future__ import annotations

import json
import os
import shutil
import sys
import sysconfig
from contextlib import suppress
from importlib.metadata import distribution
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse
from urllib.request import url2pathname
from zipfile import ZipFile

import forersi
from forersi.utils.paths import replace_path, write_private_text
from forersi.utils.terminal import run_terminal

__all__ = [
    "PROGRESS_RUNTIME_DIR_NAME",
    "PROGRESS_RUNTIME_STAMP_NAME",
    "bridge_legacy_pyz_if_present",
    "collect_package_sources",
    "consume_staged_runtime_pythonpath",
    "installed_ui_package_mtime_ns",
    "prepare_progress_runtime",
    "progress_runtime_stamp_path",
    "resolve_active_progress_runtime",
    "resolve_editable_source_roots",
    "runtime_tree_matches_sources",
    "sync_package_tree",
    "write_runtime_stamp",
]

PROGRESS_RUNTIME_DIR_NAME = "work-progress-runtime"
PROGRESS_RUNTIME_STAMP_NAME = ".stamp.json"
LEGACY_PYZ_NAME = "work-progress-pane.pyz"
LEGACY_PYZ_STAMP_NAME = "work-progress-pane.stamp.json"
SKIPPED_DIR_NAMES = frozenset({"__pycache__"})
SKIPPED_FILE_NAMES = frozenset({".DS_Store"})
SKIPPED_FILE_SUFFIXES = (".pyc", ".pyo", ".pyd")


async def prepare_progress_runtime(
    session_name: str,
    *,
    known_session_dir: Path | None = None,
    server_running: bool = False,
) -> Path | None:
    """Stage `work-progress-runtime/` inside the terminal session directory on macOS.

    Called by `TuiRunner.start_server()`. Returns `None` on non-macOS platforms, where the pane
    executes `-m forersi.ui.tui.work_progress.work_progress_runner` directly.

    On macOS, background terminal servers and detached recovery helpers launched outside
    TCC-protected folders (such as `~/Desktop` or `~/Documents`) cannot traverse an editable
    checkout inside those folders. Syncing the full `forersi/` package tree (code, Jinja2 `.j2`
    templates, Markdown principles/knowledge bases, and CLI runtime assets) into a real filesystem
    directory `session_dir/work-progress-runtime/` from the foreground CLI process (which already
    holds terminal TCC consent) preserves every `Path(__file__)` filesystem contract across live
    UI panes, in-process report finalization, and spawned workflow resume hosts.

    Runtime staging flow:
        `sys.platform != "darwin"` --> return `None`
        resolve `session_dir` (direct path when `known_session_dir` is supplied, else `session info --json`):
            +-- non-editable --> stage minimal `__main__.py` directory bootstrap (`site-packages` is outside TCC)
            +-- editable & `.stamp.json` matches `(source_count, max_source_mtime_ns)` --> reuse `target`
            +-- editable changed/cold --> atomically sync changed package files, `sitecustomize.py`,
                                          `__main__.py`, and `.stamp.json` --> return `target`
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

    target = session_dir / PROGRESS_RUNTIME_DIR_NAME
    stamp_path = target / PROGRESS_RUNTIME_STAMP_NAME
    origin = distribution("forersi").read_text("direct_url.json")
    editable = bool(origin and json.loads(origin).get("dir_info", {}).get("editable"))
    if not editable:
        pkg_mtime_ns = installed_ui_package_mtime_ns()
        if running and non_editable_runtime_matches(target, stamp_path, pkg_mtime_ns):
            bridge_legacy_pyz_if_present(session_dir, target)
            return target
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_private_text(
            target / "__main__.py",
            (
                "import os\n"
                "os.chdir(os.path.dirname(os.path.abspath(__file__)))\n"
                "from forersi.ui.tui.work_progress.work_progress_runner import run_embedded_page\n"
                "run_embedded_page()\n"
            ),
        )
        with suppress(OSError):
            (target / "sitecustomize.py").unlink(missing_ok=True)
        write_runtime_stamp(
            stamp_path,
            {"editable": False, "ui_mtime_ns": pkg_mtime_ns},
        )
        if running:
            bridge_legacy_pyz_if_present(session_dir, target)
        else:
            cleanup_legacy_pyz_files(session_dir)
        return target

    package = Path(forersi.__file__).resolve().parent
    editable_roots = resolve_editable_source_roots(
        package=package,
        origin_text=origin,
        target=target,
    )
    sources, max_source_mtime_ns = collect_package_sources(package)
    if runtime_tree_matches_sources(
        target,
        source_count=len(sources),
        max_source_mtime_ns=max_source_mtime_ns,
        editable_roots=editable_roots,
        stamp_path=stamp_path,
    ):
        if running:
            bridge_legacy_pyz_if_present(session_dir, target)
        return target

    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    sync_package_tree(target, sources)
    # Strip editable `.pth` roots both when invoked via `python -P <target>` (`__main__.py`)
    # and when inherited by spawned resume/recovery/console subprocesses via `PYTHONPATH` (`sitecustomize.py`).
    write_private_text(
        target / "sitecustomize.py",
        (
            "import sys\n"
            f"sys.path[:] = [entry for entry in sys.path if entry not in {editable_roots!r}]\n"
        ),
    )
    write_private_text(
        target / "__main__.py",
        (
            "import os, sys\n"
            "runtime_dir = os.path.dirname(os.path.abspath(__file__))\n"
            "os.chdir(runtime_dir)\n"
            f"sys.path[:] = [entry for entry in sys.path if entry not in {editable_roots!r}]\n"
            "if runtime_dir not in sys.path:\n"
            "    sys.path.insert(0, runtime_dir)\n"
            "from forersi.ui.tui.work_progress.work_progress_runner import run_embedded_page\n"
            "run_embedded_page()\n"
        ),
    )
    write_runtime_stamp(
        stamp_path,
        {
            "editable": True,
            "source_count": len(sources),
            "max_source_mtime_ns": max_source_mtime_ns,
            "editable_roots": list(editable_roots),
        },
    )
    if running:
        bridge_legacy_pyz_if_present(session_dir, target)
    else:
        cleanup_legacy_pyz_files(session_dir)
    return target


def resolve_active_progress_runtime() -> Path | None:
    """Return the active staged macOS runtime directory (or legacy `.pyz`) serving `forersi`."""
    candidates: list[Path] = []
    if sys.argv and sys.argv[0]:
        candidates.append(Path(sys.argv[0]).expanduser())
    module_file = getattr(forersi, "__file__", None)
    if isinstance(module_file, str) and module_file:
        candidates.append(Path(module_file))

    for candidate in candidates:
        for ancestor in (candidate, *candidate.parents):
            if (
                ancestor.name == PROGRESS_RUNTIME_DIR_NAME
                and ancestor.is_dir()
                and (ancestor / "__main__.py").is_file()
            ):
                return ancestor.resolve()
            if ancestor.suffix == ".pyz" and ancestor.is_file():
                return ancestor.resolve()
    return None


def consume_staged_runtime_pythonpath() -> None:
    """Strip staged `work-progress-runtime` entries from `os.environ['PYTHONPATH']` after host boot.

    Leaves the current interpreter's in-memory `sys.path` intact while preventing
    `work-progress-runtime/` (and its `sitecustomize.py`) from leaking into downstream agent CLIs
    or external task Python environments.
    """
    raw_pythonpath = os.environ.get("PYTHONPATH")
    if not raw_pythonpath:
        return
    active_runtime = resolve_active_progress_runtime()
    kept_entries: list[str] = []
    for raw_entry in raw_pythonpath.split(os.pathsep):
        if not raw_entry:
            continue
        candidate = Path(raw_entry).expanduser()
        if (
            candidate.name == PROGRESS_RUNTIME_DIR_NAME
            or candidate.suffix == ".pyz"
            or (active_runtime is not None and candidate == active_runtime)
        ):
            continue
        kept_entries.append(raw_entry)
    if kept_entries:
        os.environ["PYTHONPATH"] = os.pathsep.join(kept_entries)
    else:
        os.environ.pop("PYTHONPATH", None)


def resolve_editable_source_roots(
    *,
    package: Path,
    origin_text: str | None,
    target: Path | None = None,
) -> tuple[str, ...]:
    """Resolve editable checkout roots to strip from `sys.path` without touching TCC folders when nested."""
    site_dirs = {
        Path(path_value).resolve()
        for key in ("purelib", "platlib")
        if (path_value := sysconfig.get_path(key))
    }
    site_dir_strings = {str(site_dir) for site_dir in site_dirs}
    target_string = str(target.resolve()) if target is not None else ""
    discovered: list[str] = []

    active_runtime = resolve_active_progress_runtime()
    if active_runtime is not None and active_runtime.is_dir():
        active_stamp = active_runtime / PROGRESS_RUNTIME_STAMP_NAME
        with suppress(OSError, ValueError):
            if active_stamp.is_file():
                parsed_stamp = json.loads(active_stamp.read_text(encoding="utf-8"))
                raw_roots = (
                    parsed_stamp.get("editable_roots") if isinstance(parsed_stamp, dict) else None
                )
                if isinstance(raw_roots, list):
                    for item in raw_roots:
                        if isinstance(item, str) and item:
                            discovered.append(item)

    for site_dir in sorted(site_dirs):
        with suppress(OSError):
            for pth_file in sorted(site_dir.glob("__editable__*forersi*.pth")):
                for raw_line in pth_file.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if line and not line.startswith(("#", "import ", "import\t")):
                        discovered.append(line)

    if origin_text:
        with suppress(ValueError, KeyError, TypeError):
            parsed_origin = json.loads(origin_text)
            raw_url = str(parsed_origin.get("url") or "") if isinstance(parsed_origin, dict) else ""
            if raw_url.startswith("file://"):
                parsed_url = urlparse(raw_url)
                checkout_root = Path(url2pathname(parsed_url.path))
                discovered.append(str(checkout_root / "src"))
                discovered.append(str(checkout_root))

    package_parent = package.parent
    if package_parent.name != PROGRESS_RUNTIME_DIR_NAME and package_parent not in site_dirs:
        for entry in sys.path:
            if not entry:
                continue
            with suppress(OSError):
                resolved_entry = Path(entry).resolve()
                if resolved_entry == package_parent and resolved_entry not in site_dirs:
                    discovered.append(entry)

    filtered: list[str] = []
    for candidate_root in discovered:
        cleaned = candidate_root.strip()
        if (
            not cleaned
            or cleaned in filtered
            or cleaned in site_dir_strings
            or cleaned == target_string
            or Path(cleaned).name == PROGRESS_RUNTIME_DIR_NAME
        ):
            continue
        filtered.append(cleaned)
    return tuple(filtered)


def progress_runtime_stamp_path(entry_path: Path | None) -> Path | None:
    """Return the reload-signature file for an active `work-progress-runtime` directory or `.pyz`."""
    if entry_path is None:
        return None
    if entry_path.is_dir():
        stamp = entry_path / PROGRESS_RUNTIME_STAMP_NAME
        return stamp if stamp.is_file() else (entry_path / "__main__.py")
    return entry_path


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


def runtime_tree_matches_sources(
    target: Path,
    *,
    source_count: int,
    max_source_mtime_ns: int,
    editable_roots: tuple[str, ...] | None = None,
    stamp_path: Path | None = None,
) -> bool:
    """Return `True` when `target` holds a complete staged package tree matching `(source_count, max_source_mtime_ns)`."""
    resolved_stamp = stamp_path or (target / PROGRESS_RUNTIME_STAMP_NAME)
    if (
        not (target / "__main__.py").is_file()
        or not (target / "sitecustomize.py").is_file()
        or not (target / "forersi" / "__init__.py").is_file()
        or not resolved_stamp.is_file()
    ):
        return False
    try:
        stamp = json.loads(resolved_stamp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not (
        isinstance(stamp, dict)
        and stamp.get("editable") is True
        and stamp.get("source_count") == source_count
        and stamp.get("max_source_mtime_ns") == max_source_mtime_ns
    ):
        return False
    return editable_roots is None or stamp.get("editable_roots") == list(editable_roots)


def non_editable_runtime_matches(target: Path, stamp_path: Path, pkg_mtime_ns: int) -> bool:
    """Return `True` when a non-editable runtime directory bootstrap is already up to date."""
    if not (target / "__main__.py").is_file() or not stamp_path.is_file():
        return False
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(stamp, dict) or stamp.get("editable") is not False:
        return False
    recorded_mtime = stamp.get("ui_mtime_ns")
    return isinstance(recorded_mtime, int) and recorded_mtime >= pkg_mtime_ns


def collect_package_sources(package: Path) -> tuple[list[tuple[Path, str, int, int, int]], int]:
    """Collect `(source_path, rel_arcname, atime_ns, mtime_ns, size)` across `package`."""
    package_parent = package.parent
    sources: list[tuple[Path, str, int, int, int]] = []
    max_mtime_ns = 0
    for walk_root, dir_names, file_names in os.walk(package):
        dir_names[:] = [name for name in dir_names if name not in SKIPPED_DIR_NAMES]
        root_path = Path(walk_root)
        for file_name in file_names:
            if file_name in SKIPPED_FILE_NAMES or file_name.endswith(SKIPPED_FILE_SUFFIXES):
                continue
            source = root_path / file_name
            try:
                stat_result = source.stat()
            except OSError:
                continue
            max_mtime_ns = max(max_mtime_ns, stat_result.st_mtime_ns)
            rel_path = source.relative_to(package_parent).as_posix()
            sources.append(
                (
                    source,
                    rel_path,
                    stat_result.st_atime_ns,
                    stat_result.st_mtime_ns,
                    stat_result.st_size,
                )
            )
    return sources, max_mtime_ns


def sync_package_tree(
    target: Path,
    sources: list[tuple[Path, str, int, int, int]],
) -> None:
    """Atomically sync changed files into `target / forersi` and prune removed files."""
    expected_relpaths: set[str] = set()
    for source, rel_path, atime_ns, mtime_ns, size in sources:
        expected_relpaths.add(rel_path)
        destination = target / rel_path
        try:
            dest_stat = destination.stat()
            if dest_stat.st_mtime_ns == mtime_ns and dest_stat.st_size == size:
                continue
        except OSError:
            pass
        destination.parent.mkdir(parents=True, exist_ok=True)
        staged_path: Path | None = None
        try:
            with NamedTemporaryFile(dir=destination.parent, delete=False) as staged:
                staged_path = Path(staged.name)
                with source.open("rb") as reader:
                    shutil.copyfileobj(reader, staged)
            os.utime(staged_path, ns=(atime_ns, mtime_ns))
            replace_path(staged_path, destination)
        finally:
            if staged_path is not None:
                with suppress(OSError):
                    staged_path.unlink(missing_ok=True)

    staged_pkg = target / "forersi"
    if not staged_pkg.is_dir():
        return
    for walk_root, dir_names, file_names in os.walk(staged_pkg, topdown=False):
        root_path = Path(walk_root)
        if root_path.name in SKIPPED_DIR_NAMES:
            if not any(root_path.parent.glob("*.py")):
                shutil.rmtree(root_path, ignore_errors=True)
            continue
        for file_name in file_names:
            candidate = root_path / file_name
            rel_candidate = candidate.relative_to(target).as_posix()
            if rel_candidate not in expected_relpaths:
                with suppress(OSError):
                    candidate.unlink(missing_ok=True)
        for dir_name in dir_names:
            subdir = root_path / dir_name
            if subdir.name not in SKIPPED_DIR_NAMES:
                with suppress(OSError):
                    subdir.rmdir()


def write_runtime_stamp(stamp_path: Path, payload: dict[str, object]) -> None:
    """Atomically persist `payload` to `stamp_path` so warm attaches and reload checks stay `O(1)`."""
    with suppress(OSError):
        write_private_text(
            stamp_path,
            json.dumps(payload, separators=(",", ":")) + "\n",
        )


def bridge_legacy_pyz_if_present(session_dir: Path, target: Path) -> None:
    """Replace a live legacy `work-progress-pane.pyz` once with an `os.execv` handoff to `target`."""
    legacy_pyz = session_dir / LEGACY_PYZ_NAME
    if not legacy_pyz.is_file():
        return
    legacy_stamp = session_dir / LEGACY_PYZ_STAMP_NAME
    target_str = str(target.resolve())
    prior_mtime_ns = 0
    with suppress(OSError, ValueError):
        pyz_stat = legacy_pyz.stat()
        prior_mtime_ns = pyz_stat.st_mtime_ns
        if legacy_stamp.is_file():
            parsed = json.loads(legacy_stamp.read_text(encoding="utf-8"))
            if (
                isinstance(parsed, dict)
                and parsed.get("bridged_to") == target_str
                and parsed.get("pyz_mtime_ns") == pyz_stat.st_mtime_ns
                and parsed.get("pyz_size") == pyz_stat.st_size
            ):
                return
    staged_path: Path | None = None
    try:
        with NamedTemporaryFile(dir=session_dir, delete=False) as staged:
            staged_path = Path(staged.name)
            with ZipFile(staged, "w") as archive:
                archive.writestr(
                    "__main__.py",
                    (
                        "import os, sys\n"
                        f"target = {target_str!r}\n"
                        "existing = [\n"
                        "    p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)\n"
                        "    if p and p != target and not p.endswith('.pyz')\n"
                        "]\n"
                        "os.environ['PYTHONPATH'] = os.pathsep.join([target, *existing])\n"
                        "os.execv(sys.executable, [sys.executable, '-P', target, *sys.argv[1:]])\n"
                    ),
                )
        replace_path(staged_path, legacy_pyz)
        bridged_stat = legacy_pyz.stat()
        if bridged_stat.st_mtime_ns == prior_mtime_ns:
            os.utime(
                legacy_pyz,
                ns=(bridged_stat.st_atime_ns, prior_mtime_ns + 1),
            )
            bridged_stat = legacy_pyz.stat()
        write_runtime_stamp(
            legacy_stamp,
            {
                "bridged_to": target_str,
                "pyz_mtime_ns": bridged_stat.st_mtime_ns,
                "pyz_size": bridged_stat.st_size,
            },
        )
    except OSError:
        pass
    finally:
        if staged_path is not None:
            with suppress(OSError):
                staged_path.unlink(missing_ok=True)


def cleanup_legacy_pyz_files(session_dir: Path) -> None:
    """Remove superseded `work-progress-pane.pyz` artifacts once no live server is running."""
    for legacy_name in (LEGACY_PYZ_NAME, LEGACY_PYZ_STAMP_NAME):
        with suppress(OSError):
            (session_dir / legacy_name).unlink(missing_ok=True)
