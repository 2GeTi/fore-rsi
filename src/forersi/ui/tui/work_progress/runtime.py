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

import forersi
from forersi.utils.paths import replace_path, write_private_text
from forersi.utils.terminal import run_terminal

__all__ = [
    "PROGRESS_RUNTIME_DIR_NAME",
    "PROGRESS_RUNTIME_STAMP_NAME",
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
SKIPPED_DIR_NAMES = frozenset({"__pycache__"})
SKIPPED_FILE_NAMES = frozenset({".DS_Store"})
SKIPPED_FILE_SUFFIXES = (".pyc", ".pyo", ".pyd")


async def prepare_progress_runtime(
    session_name: str, *, known_session_dir: Path | None = None, server_running: bool = False
) -> Path | None:
    """Stage `work-progress-runtime/` inside the terminal session directory on macOS."""
    if sys.platform != "darwin":
        return None
    if known_session_dir is not None:
        session_dir, running = known_session_dir, server_running
    else:
        session = json.loads(
            (
                await run_terminal(["session", "info", "--json"], session_name, capture_output=True)
            ).stdout
        )
        session_dir, running = Path(session["session_dir"]), bool(session["running"])

    target, stamp_path = (
        session_dir / PROGRESS_RUNTIME_DIR_NAME,
        session_dir / PROGRESS_RUNTIME_DIR_NAME / PROGRESS_RUNTIME_STAMP_NAME,
    )
    origin = distribution("forersi").read_text("direct_url.json")
    if not (origin and json.loads(origin).get("dir_info", {}).get("editable")):
        pkg_mtime = installed_ui_package_mtime_ns()
        if running and non_editable_runtime_matches(target, stamp_path, pkg_mtime):
            return target
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_private_text(
            target / "__main__.py",
            "import os\nos.chdir(os.path.dirname(os.path.abspath(__file__)))\nfrom forersi.ui.tui.work_progress.runner import run_embedded_page\nrun_embedded_page()\n",
        )
        with suppress(OSError):
            (target / "sitecustomize.py").unlink(missing_ok=True)
        write_runtime_stamp(stamp_path, {"editable": False, "ui_mtime_ns": pkg_mtime})
        return target

    package = Path(forersi.__file__).resolve().parent
    editable_roots = resolve_editable_source_roots(
        package=package, origin_text=origin, target=target
    )
    sources, max_mtime = collect_package_sources(package)
    if runtime_tree_matches_sources(
        target,
        source_count=len(sources),
        max_source_mtime_ns=max_mtime,
        editable_roots=editable_roots,
        stamp_path=stamp_path,
    ):
        return target
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    sync_package_tree(target, sources)
    write_private_text(
        target / "sitecustomize.py",
        f"import sys\nsys.path[:] = [e for e in sys.path if e not in {editable_roots!r}]\n",
    )
    write_private_text(
        target / "__main__.py",
        f"import os, sys\nrd = os.path.dirname(os.path.abspath(__file__))\nos.chdir(rd)\nsys.path[:] = [e for e in sys.path if e not in {editable_roots!r}]\nif rd not in sys.path:\n    sys.path.insert(0, rd)\nfrom forersi.ui.tui.work_progress.runner import run_embedded_page\nrun_embedded_page()\n",
    )
    write_runtime_stamp(
        stamp_path,
        {
            "editable": True,
            "source_count": len(sources),
            "max_source_mtime_ns": max_mtime,
            "editable_roots": list(editable_roots),
        },
    )
    return target


def resolve_active_progress_runtime() -> Path | None:
    cands: list[Path] = []
    if sys.argv and sys.argv[0]:
        cands.append(Path(sys.argv[0]).expanduser())
    if isinstance(mf := getattr(forersi, "__file__", None), str) and mf:
        cands.append(Path(mf))
    for c in cands:
        for anc in (c, *c.parents):
            if (
                anc.name == PROGRESS_RUNTIME_DIR_NAME
                and anc.is_dir()
                and (anc / "__main__.py").is_file()
            ):
                return anc.resolve()
    return None


def consume_staged_runtime_pythonpath() -> None:
    raw = os.environ.get("PYTHONPATH")
    if not raw:
        return
    active = resolve_active_progress_runtime()
    kept = [
        e
        for e in raw.split(os.pathsep)
        if e
        and Path(e).expanduser().name != PROGRESS_RUNTIME_DIR_NAME
        and (active is None or Path(e).expanduser() != active)
    ]
    if kept:
        os.environ["PYTHONPATH"] = os.pathsep.join(kept)
    else:
        os.environ.pop("PYTHONPATH", None)


def resolve_editable_source_roots(
    *, package: Path, origin_text: str | None, target: Path | None = None
) -> tuple[str, ...]:
    site_dirs = {Path(p).resolve() for k in ("purelib", "platlib") if (p := sysconfig.get_path(k))}
    site_strs = {str(d) for d in site_dirs}
    target_str = str(target.resolve()) if target is not None else ""
    discovered: list[str] = []
    if (ar := resolve_active_progress_runtime()) is not None and (
        astamp := ar / PROGRESS_RUNTIME_STAMP_NAME
    ).is_file():
        with suppress(OSError, ValueError):
            parsed = json.loads(astamp.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and isinstance(roots := parsed.get("editable_roots"), list):
                discovered.extend(x for x in roots if isinstance(x, str) and x)
    for sd in sorted(site_dirs):
        with suppress(OSError):
            for pth in sorted(sd.glob("__editable__*forersi*.pth")):
                discovered.extend(
                    ln.strip()
                    for ln in pth.read_text(encoding="utf-8").splitlines()
                    if ln.strip() and not ln.strip().startswith(("#", "import ", "import\t"))
                )
    if origin_text:
        with suppress(ValueError, KeyError, TypeError):
            po = json.loads(origin_text)
            if isinstance(po, dict) and (ru := str(po.get("url") or "")).startswith("file://"):
                cr = Path(url2pathname(urlparse(ru).path))
                discovered.extend((str(cr / "src"), str(cr)))
    if package.parent.name != PROGRESS_RUNTIME_DIR_NAME and package.parent not in site_dirs:
        for e in sys.path:
            if e:
                with suppress(OSError):
                    if Path(e).resolve() == package.parent:
                        discovered.append(e)
    return tuple(
        dict.fromkeys(
            c
            for r in discovered
            if (c := r.strip())
            and c not in site_strs
            and c != target_str
            and Path(c).name != PROGRESS_RUNTIME_DIR_NAME
        )
    )


def progress_runtime_stamp_path(entry_path: Path | None) -> Path | None:
    if entry_path is None or not entry_path.is_dir():
        return entry_path
    stamp = entry_path / PROGRESS_RUNTIME_STAMP_NAME
    return stamp if stamp.is_file() else (entry_path / "__main__.py")


def installed_ui_package_mtime_ns() -> int:
    pkg_init = Path(forersi.__file__).resolve()
    ui_dir = pkg_init.parent / "ui" / "tui" / "work_progress"
    latest = 0
    for c in (pkg_init, *(ui_dir.rglob("*.py") if ui_dir.is_dir() else ())):
        with suppress(OSError):
            latest = max(latest, c.stat().st_mtime_ns)
    return latest


def runtime_tree_matches_sources(
    target: Path,
    *,
    source_count: int,
    max_source_mtime_ns: int,
    editable_roots: tuple[str, ...] | None = None,
    stamp_path: Path | None = None,
) -> bool:
    rs = stamp_path or (target / PROGRESS_RUNTIME_STAMP_NAME)
    if not all(
        p.is_file()
        for p in (
            target / "__main__.py",
            target / "sitecustomize.py",
            target / "forersi" / "__init__.py",
            rs,
        )
    ):
        return False
    try:
        st = json.loads(rs.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(st, dict)
        and st.get("editable") is True
        and st.get("source_count") == source_count
        and st.get("max_source_mtime_ns") == max_source_mtime_ns
        and (editable_roots is None or st.get("editable_roots") == list(editable_roots))
    )


def non_editable_runtime_matches(target: Path, stamp_path: Path, pkg_mtime_ns: int) -> bool:
    if not (target / "__main__.py").is_file() or not stamp_path.is_file():
        return False
    try:
        st = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    rec = st.get("ui_mtime_ns") if isinstance(st, dict) else None
    return (
        isinstance(st, dict)
        and st.get("editable") is False
        and isinstance(rec, int)
        and not isinstance(rec, bool)
        and rec >= pkg_mtime_ns
    )


def collect_package_sources(package: Path) -> tuple[list[tuple[Path, str, int, int, int]], int]:
    parent, sources, max_mtime = package.parent, [], 0
    for root, dirs, files in os.walk(package):
        dirs[:] = [d for d in dirs if d not in SKIPPED_DIR_NAMES]
        rp = Path(root)
        for fn in files:
            if fn in SKIPPED_FILE_NAMES or fn.endswith(SKIPPED_FILE_SUFFIXES):
                continue
            src = rp / fn
            try:
                st = src.stat()
            except OSError:
                continue
            max_mtime = max(max_mtime, st.st_mtime_ns)
            sources.append(
                (
                    src,
                    src.relative_to(parent).as_posix(),
                    st.st_atime_ns,
                    st.st_mtime_ns,
                    st.st_size,
                )
            )
    return sources, max_mtime


def sync_package_tree(target: Path, sources: list[tuple[Path, str, int, int, int]]) -> None:
    expected: set[str] = set()
    for src, rel, atime_ns, mtime_ns, size in sources:
        expected.add(rel)
        dst = target / rel
        with suppress(OSError):
            ds = dst.stat()
            if ds.st_mtime_ns == mtime_ns and ds.st_size == size:
                continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        staged_path: Path | None = None
        try:
            with NamedTemporaryFile(dir=dst.parent, delete=False) as staged:
                staged_path = Path(staged.name)
                with src.open("rb") as reader:
                    shutil.copyfileobj(reader, staged)
            os.utime(staged_path, ns=(atime_ns, mtime_ns))
            replace_path(staged_path, dst)
        finally:
            if staged_path is not None:
                with suppress(OSError):
                    staged_path.unlink(missing_ok=True)
    spkg = target / "forersi"
    if not spkg.is_dir():
        return
    for root, dirs, files in os.walk(spkg, topdown=False):
        rp = Path(root)
        if rp.name in SKIPPED_DIR_NAMES:
            if not any(rp.parent.glob("*.py")):
                shutil.rmtree(rp, ignore_errors=True)
            continue
        for fn in files:
            c = rp / fn
            if c.relative_to(target).as_posix() not in expected:
                with suppress(OSError):
                    c.unlink(missing_ok=True)
        for dn in dirs:
            if dn not in SKIPPED_DIR_NAMES:
                with suppress(OSError):
                    (rp / dn).rmdir()


def write_runtime_stamp(stamp_path: Path, payload: dict[str, object]) -> None:
    with suppress(OSError):
        write_private_text(stamp_path, json.dumps(payload, separators=(",", ":")) + "\n")
