# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Task-scoped Python resolution, harness-isolated probe shell env, and turn precheck runner.

Single owner of `<category>/<slug>/verify_probe.py` execution and interactive shell environment
assembly for `sidecar-knowledge-*` and `sidecar-checker`. Keeps `agent_runtimes.account_profiles`,
`subprocess`, `shlex`, and `ast` dependencies strictly isolated from read-only `KnowledgeStore`
and pure Markdown validation consumers.
"""

from __future__ import annotations

import ast
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Literal

from forersi.agent_runtimes.account_profiles.inspection import (
    CLAUDE_CLOUD_FLAGS,
    CLAUDE_GATEWAY_VARS,
    CLAUDE_SECRET_ENV_KEYS,
    HARNESS_DIR_ENV_VAR,
    PI_AMBIENT_KEY_ENV_VARS,
)
from forersi.agent_runtimes.account_profiles.provisioning import HARNESS_AMBIENT_API_KEYS
from forersi.utils.paths import safe_expanduser
from forersi.workflow_runtimes.knowledge.markdown import format_validation_errors
from forersi.workflow_runtimes.knowledge.publication import (
    cleanup_knowledge_bytecode_artifacts,
    rebuild_knowledge_index,
    validate_companion_overlay_tree,
    validate_knowledge_tree,
)
from forersi.workflow_runtimes.knowledge.store import (
    INDEX_FILENAME,
    LOCAL_OVERLAY_SNAPSHOT_PREFIX,
    KnowledgeEntry,
    KnowledgeTreeVisibility,
    is_ignored_knowledge_asset_parts,
    iter_knowledge_tree_paths,
)

__all__ = [
    "DEFAULT_KNOWLEDGE_PROBE_TIMEOUT_SECONDS",
    "KNOWLEDGE_PROBE_PYTHON_ENV_VAR",
    "build_probe_shell_environment",
    "resolve_knowledge_probe_python",
    "verify_knowledge_turn_precheck",
]

KNOWLEDGE_PROBE_PYTHON_ENV_VAR = "FORERSI_PROBE_PYTHON"
DEFAULT_KNOWLEDGE_PROBE_TIMEOUT_SECONDS = 15.0

_PYTHON_EXE_NAME_RE = re.compile(
    r"^python(?:\d+(?:\.\d+)*)?(?:\.exe)?$",
    re.IGNORECASE,
)

_PROTECTED_HARNESS_ENV_KEYS: frozenset[str] = frozenset(
    {
        "HOME",
        "USERPROFILE",
        "CODEX_SQLITE_HOME",
        "MCP_TOOL_TIMEOUT",
        "AGY_ADC_AUTH",
        "ANTHROPIC_MODEL",
        "ANTHROPIC_DEFAULT_MODEL",
        "OPENAI_BASE_URL",
        "GEMINI_API_BASE_URL",
        "GOOGLE_GEMINI_BASE_URL",
        *HARNESS_DIR_ENV_VAR.values(),
        *CLAUDE_SECRET_ENV_KEYS,
        *CLAUDE_GATEWAY_VARS,
        *CLAUDE_CLOUD_FLAGS,
        *PI_AMBIENT_KEY_ENV_VARS,
        *(key for keys in HARNESS_AMBIENT_API_KEYS.values() for key in keys),
    }
)
_PROTECTED_HARNESS_ENV_PREFIXES: tuple[str, ...] = (
    "FORERSI_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "GOOGLE_",
    "CODEX_",
    "CLAUDE_",
    "PI_",
    "AGY_",
    "ANTIGRAVITY_",
    "HERDR_",
    "XDG_",
)
_PROTECTED_HARNESS_ENV_SUFFIXES: tuple[str, ...] = (
    "_API_KEY",
    "_API_KEYS",
    "_AUTH_TOKEN",
    "_OAUTH_TOKEN",
    "_BASE_URL",
)


def resolve_knowledge_probe_python(
    *,
    probe_python: str | Path | None = None,
    task_env: Mapping[str, str] | None = None,
    working_directory: Path | None = None,
) -> str:
    """Resolve the Python interpreter for `<category>/<slug>/verify_probe.py` execution.

    Called by `sidecar-knowledge-*`, `sidecar-checker`, `build_probe_shell_environment`, and
    `verify_knowledge_turn_precheck`. Strictly prefers task-scoped environments over ambient host
    shell settings and ForeRSI's own isolated tool venv so probes inherit domain libraries while
    preserving PEP 405 virtual-environment symlink names:
        1. Explicit `probe_python` argument.
        2. `FORERSI_PROBE_PYTHON` in `task_env` then `os.environ`.
        3. Task-scoped `VIRTUAL_ENV` / `CONDA_PREFIX` in `task_env`.
        4. Project-local `<working_directory>/.venv` or `<working_directory>/venv`.
        5. `python3` / `python` found on `task_env["PATH"]` (when explicitly provided).
        6. Ambient host `VIRTUAL_ENV` / `CONDA_PREFIX` in `os.environ`.
        7. When `sys.executable` lives inside an isolated tool venv (`uv/tools/` or `pipx/venvs/`),
           prefer `python3` / `python` on `os.environ["PATH"]` before falling back to `sys.executable`.
    """
    env_map = task_env or {}
    task_path = (env_map.get("PATH") or "").strip() or None
    process_path = os.environ.get("PATH") or None
    merged_path = (
        f"{task_path}{os.pathsep}{process_path}"
        if (task_path and process_path)
        else (task_path or process_path)
    )

    if probe_python is not None and (
        resolved := _resolve_python_spec(str(probe_python), search_path=merged_path)
    ):
        return resolved

    for raw_override in (
        env_map.get(KNOWLEDGE_PROBE_PYTHON_ENV_VAR, ""),
        os.environ.get(KNOWLEDGE_PROBE_PYTHON_ENV_VAR, ""),
    ):
        if raw_override and (
            resolved := _resolve_python_spec(raw_override, search_path=merged_path)
        ):
            return resolved

    for env_dir_str in (
        env_map.get("VIRTUAL_ENV", ""),
        env_map.get("CONDA_PREFIX", ""),
    ):
        if (clean_env_dir := env_dir_str.strip()) and (
            venv_py := _venv_python_executable(Path(clean_env_dir))
        ):
            return str(venv_py)

    if working_directory is not None:
        resolved_wd = (safe_expanduser(working_directory) or working_directory).resolve()
        for venv_name in (".venv", "venv"):
            if venv_py := _venv_python_executable(resolved_wd / venv_name):
                return str(venv_py)

    py_names = ("python", "python3") if os.name == "nt" else ("python3", "python")
    if task_path:
        for py_name in py_names:
            if resolved := _resolve_python_spec(py_name, search_path=task_path):
                return resolved

    for env_dir_str in (
        os.environ.get("VIRTUAL_ENV", ""),
        os.environ.get("CONDA_PREFIX", ""),
    ):
        if (clean_env_dir := env_dir_str.strip()) and (
            venv_py := _venv_python_executable(Path(clean_env_dir))
        ):
            return str(venv_py)

    sys_exe_posix = _normalize_executable_path(Path(sys.executable)).as_posix().lower()
    if any(
        marker in sys_exe_posix
        for marker in ("/uv/tools/", "/pipx/venvs/", "/.local/share/uv/tools/")
    ):
        for py_name in py_names:
            if (resolved := _resolve_python_spec(py_name, search_path=process_path)) and Path(
                resolved
            ).as_posix().lower() != sys_exe_posix:
                return resolved

    return sys.executable


def build_probe_shell_environment(
    *,
    probe_python: str | Path | None = None,
    task_env: Mapping[str, str] | None = None,
    working_directory: Path | None = None,
    extra_python_paths: Sequence[str | Path] = (),
    base_env: Mapping[str, str] | None = None,
    include_base_env: bool = False,
) -> dict[str, str | None]:
    """Build single-source task probe env overrides for agent shells and `verify_probe.py` subprocesses.

    Called by `sidecar-knowledge-*`, `sidecar-checker`, and `_verify_entry_companion_probes`.
    Propagates `FORERSI_PROBE_PYTHON`, venv/conda `PATH` + `VIRTUAL_ENV`/`CONDA_PREFIX` (with
    `PYTHONHOME` cleared), `PYTHONPATH`, `LD_LIBRARY_PATH`, `PYTHONDONTWRITEBYTECODE=1`, and
    non-harness task environment variables while blocking CLI harness auth/profile isolation keys.
    """
    host_env = dict(os.environ if base_env is None else base_env)
    env_lookup_ci = {k.upper(): k for k in host_env} if os.name == "nt" else {}
    effective_python = resolve_knowledge_probe_python(
        probe_python=probe_python,
        task_env=task_env,
        working_directory=working_directory,
    )
    py_path = _normalize_executable_path(Path(effective_python))
    bin_dir = py_path.parent
    env_root = bin_dir.parent
    is_venv = bin_dir.name.lower() in ("bin", "scripts") and (env_root / "pyvenv.cfg").is_file()
    is_conda = (
        bin_dir.name.lower() in ("bin", "scripts") and (env_root / "conda-meta").is_dir()
    ) or (bin_dir / "conda-meta").is_dir()
    conda_root = env_root if (env_root / "conda-meta").is_dir() else bin_dir

    path_key = env_lookup_ci.get("PATH", "PATH") if os.name == "nt" else "PATH"
    py_path_key = env_lookup_ci.get("PYTHONPATH", "PYTHONPATH") if os.name == "nt" else "PYTHONPATH"
    ld_key = "LD_LIBRARY_PATH"
    host_path = host_env.get(path_key, "")
    host_pythonpath = host_env.get(py_path_key, "")
    host_ld_path = host_env.get(ld_key, "")

    overrides: dict[str, str | None] = {
        KNOWLEDGE_PROBE_PYTHON_ENV_VAR: effective_python,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHOME": None,
    }
    task_path_raw = ""
    task_pythonpaths: list[str] = []
    task_ld_paths: list[str] = []

    if task_env:
        for raw_key, raw_val in task_env.items():
            clean_key = raw_key.strip()
            if not clean_key or _is_protected_harness_env_key(clean_key):
                continue
            key_upper = clean_key.upper()
            if key_upper == "PYTHONPATH":
                if raw_val.strip():
                    task_pythonpaths.append(raw_val.strip())
                continue
            if key_upper == "LD_LIBRARY_PATH":
                if raw_val.strip():
                    task_ld_paths.append(raw_val.strip())
                continue
            if key_upper == "PATH":
                expanded = raw_val.replace("$PATH", host_path).replace("${PATH}", host_path)
                if os.name == "nt":
                    expanded = re.sub(r"%PATH%", host_path, expanded, flags=re.IGNORECASE)
                task_path_raw = expanded
                continue
            if key_upper in (
                "VIRTUAL_ENV",
                "CONDA_PREFIX",
                "PYTHONHOME",
                KNOWLEDGE_PROBE_PYTHON_ENV_VAR,
            ):
                continue
            target_key = env_lookup_ci.get(key_upper, clean_key) if os.name == "nt" else clean_key
            overrides[target_key] = raw_val

    if is_venv:
        overrides["VIRTUAL_ENV"] = str(env_root)
        overrides["CONDA_PREFIX"] = None
    elif is_conda:
        overrides["CONDA_PREFIX"] = str(conda_root)
        overrides["VIRTUAL_ENV"] = None
    elif str(py_path) != str(_normalize_executable_path(Path(sys.executable))):
        overrides["VIRTUAL_ENV"] = None
        overrides["CONDA_PREFIX"] = None

    if is_venv or is_conda or task_path_raw:
        merged_path = _merge_delimited_env_entries(
            str(bin_dir) if (is_venv or is_conda) else None,
            task_path_raw or None,
            host_path or None,
        )
        if merged_path:
            overrides[path_key] = merged_path

    merged_pythonpath = _merge_delimited_env_entries(
        *(str(p) for p in extra_python_paths),
        *task_pythonpaths,
        host_pythonpath or None,
    )
    if merged_pythonpath:
        overrides[py_path_key] = merged_pythonpath

    if task_ld_paths:
        merged_ld = _merge_delimited_env_entries(*task_ld_paths, host_ld_path or None)
        if merged_ld:
            overrides[ld_key] = merged_ld

    if not include_base_env:
        return overrides

    combined: dict[str, str | None] = dict(host_env)
    for key, val in overrides.items():
        if val is None:
            combined.pop(key, None)
        else:
            combined[key] = val
    return combined


def verify_knowledge_turn_precheck(
    root: Path,
    *,
    overlay_root: Path | None = None,
    source: Literal["session", "builtin"] = "builtin",
    visibility: KnowledgeTreeVisibility = "auto",
    changed_rel_paths: Sequence[str] | None = None,
    probe_timeout_seconds: float = DEFAULT_KNOWLEDGE_PROBE_TIMEOUT_SECONDS,
    probe_python: str | Path | None = None,
    task_env: Mapping[str, str] | None = None,
    working_directory: Path | None = None,
) -> tuple[list[KnowledgeEntry], tuple[str, ...]]:
    """Run deterministic structural and `<15s` probe prechecks before committing a `Knowledge` turn.

    Called symmetrically across `sidecar-knowledge-{live,distill,survey}` inside
    `KnowledgeAgent.submit_knowledge_turn` and (when content digest changes) inside
    `CheckerAgent.verify_knowledge_turn`.

    Precheck flow:
        cleanup bytecode (root + overlay)
          --> rebuild_knowledge_index(root)
          --> validate_knowledge_tree(root) + validate_companion_overlay_tree(overlay)
          --> syntax-check touched companion `.py` files & execute `verify_probe.py` under `-B`
        [finally] --> cleanup bytecode (root + overlay)
    """
    expanded_root = safe_expanduser(root)
    if expanded_root is None:
        raise ValueError(
            f"Invalid knowledge root path (could not expand home directory): {root!r}."
        )
    resolved_root = expanded_root.resolve()
    resolved_overlay: Path | None = None
    if overlay_root is not None:
        expanded_overlay = safe_expanduser(overlay_root)
        if expanded_overlay is None:
            raise ValueError(
                f"Invalid knowledge overlay path (could not expand home directory): {overlay_root!r}."
            )
        resolved_overlay = Path(os.path.abspath(expanded_overlay))

    def _clean_bytecode() -> None:
        cleanup_knowledge_bytecode_artifacts(resolved_root)
        if resolved_overlay is not None and resolved_overlay.is_dir():
            cleanup_knowledge_bytecode_artifacts(resolved_overlay)

    _clean_bytecode()
    try:
        rebuild_knowledge_index(resolved_root)
        entries = validate_knowledge_tree(
            resolved_root,
            source=source,
            visibility=visibility,
        )
        if resolved_overlay is not None and (
            resolved_overlay.exists() or resolved_overlay.is_symlink()
        ):
            validate_companion_overlay_tree(
                resolved_overlay,
                base_package_root=resolved_root,
            )

        entries_by_rel = {entry.relative_path: entry for entry in entries}
        target_entries = _select_touched_entries(entries_by_rel, changed_rel_paths)
        bounded_timeout = max(1.0, float(probe_timeout_seconds))
        resolved_python = resolve_knowledge_probe_python(
            probe_python=probe_python,
            task_env=task_env,
            working_directory=working_directory,
        )
        executed_probes: list[str] = []
        probe_errors: list[str] = []
        for entry in target_entries:
            entry_probes, entry_errors = _verify_entry_companion_probes(
                entry,
                resolved_root=resolved_root,
                overlay_root=resolved_overlay,
                timeout_seconds=bounded_timeout,
                probe_python=resolved_python,
                task_env=task_env,
                working_directory=working_directory,
            )
            for probe_rel in entry_probes:
                if probe_rel not in executed_probes:
                    executed_probes.append(probe_rel)
            probe_errors.extend(entry_errors)
        if probe_errors:
            raise ValueError(format_validation_errors(probe_errors, scope_label=str(resolved_root)))
        return entries, tuple(executed_probes)
    finally:
        _clean_bytecode()


# ------------------------------------------------------------------
# Private Python interpreter discovery, env filtering, & probe runner
# ------------------------------------------------------------------


def _normalize_executable_path(path: Path) -> Path:
    """Canonicalize parent directory while preserving the final executable symlink name (PEP 405)."""
    expanded = Path(os.path.abspath(safe_expanduser(path) or path))
    with suppress(OSError):
        return expanded.parent.resolve() / expanded.name
    return expanded


def _is_python_executable_file(path: Path) -> bool:
    """Return `True` strictly for concrete executable Python interpreter binaries."""
    with suppress(OSError):
        if not path.is_file():
            return False
        if not _PYTHON_EXE_NAME_RE.fullmatch(path.name):
            return False
        return os.name == "nt" or os.access(path, os.X_OK)
    return False


def _probe_python_from_shebang(script_path: Path) -> str | None:
    """Extract an explicit concrete Python interpreter from line-1 `#!` of `script_path`."""
    with suppress(OSError, UnicodeError):
        with script_path.open("rb") as fh:
            first_line = fh.readline(512).decode("utf-8", errors="ignore").strip()
        if not first_line.startswith("#!"):
            return None
        body = first_line[2:].strip()
        if not body:
            return None
        direct = safe_expanduser(body.strip("\"'"))
        if (
            direct is not None
            and direct.name.lower() != "env"
            and direct.is_absolute()
            and _is_python_executable_file(direct)
        ):
            return str(_normalize_executable_path(direct))
        try:
            parts = shlex.split(body, posix=(os.name != "nt"))
        except ValueError:
            parts = body.split()
        if not parts:
            return None
        head = safe_expanduser(parts[0].strip("\"'"))
        if (
            head is not None
            and head.name.lower() != "env"
            and head.is_absolute()
            and _is_python_executable_file(head)
        ):
            return str(_normalize_executable_path(head))
    return None


def _venv_python_executable(env_root: Path) -> Path | None:
    """Return the executable Python binary inside a virtual or conda environment root, if present."""
    expanded = safe_expanduser(env_root)
    if expanded is None:
        return None
    candidates = (
        (
            expanded / "Scripts" / "python.exe",
            expanded / "python.exe",
            expanded / "bin" / "python3",
            expanded / "bin" / "python",
        )
        if os.name == "nt"
        else (
            expanded / "bin" / "python3",
            expanded / "bin" / "python",
            expanded / "Scripts" / "python.exe",
        )
    )
    for cand in candidates:
        if _is_python_executable_file(cand):
            return _normalize_executable_path(cand)
    return None


def _resolve_python_spec(raw_spec: str, *, search_path: str | None = None) -> str | None:
    """Resolve an explicit Python path or command name without dereferencing PEP 405 venv symlinks."""
    cleaned = raw_spec.strip()
    if not cleaned:
        return None
    if os.sep in cleaned or (os.altsep and os.altsep in cleaned) or cleaned.startswith("~"):
        cand = safe_expanduser(cleaned)
        if cand is not None and _is_python_executable_file(cand):
            return str(_normalize_executable_path(cand))
        return None
    found = shutil.which(cleaned, path=search_path)
    if found and _is_python_executable_file(Path(found)):
        return str(_normalize_executable_path(Path(found)))
    return None


def _is_protected_harness_env_key(key: str) -> bool:
    upper = key.strip().upper()
    if upper == KNOWLEDGE_PROBE_PYTHON_ENV_VAR:
        return False
    return (
        upper in _PROTECTED_HARNESS_ENV_KEYS
        or upper.startswith(_PROTECTED_HARNESS_ENV_PREFIXES)
        or upper.endswith(_PROTECTED_HARNESS_ENV_SUFFIXES)
    )


def _merge_delimited_env_entries(*raw_values: str | Path | None) -> str:
    """Merge `os.pathsep`-delimited environment paths preserving order and deduplicating entries."""
    ordered: list[str] = []
    seen: set[str] = set()
    for raw in raw_values:
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        for token in text.split(os.pathsep):
            cleaned = token.strip()
            if not cleaned:
                continue
            norm = os.path.normcase(cleaned)
            if norm not in seen:
                seen.add(norm)
                ordered.append(cleaned)
    return os.pathsep.join(ordered)


def _select_touched_entries(
    entries_by_rel: Mapping[str, KnowledgeEntry],
    changed_rel_paths: Sequence[str] | None,
) -> list[KnowledgeEntry]:
    """Select newly added or modified entries (including companion and `@local/` overlay edits)."""
    if changed_rel_paths is None:
        return [entries_by_rel[key] for key in sorted(entries_by_rel)]
    selected: set[str] = set()
    for raw_rel in changed_rel_paths:
        clean = raw_rel.strip().removeprefix(LOCAL_OVERLAY_SNAPSHOT_PREFIX).lstrip("./")
        if not clean or clean == INDEX_FILENAME:
            continue
        if clean in entries_by_rel:
            selected.add(clean)
            continue
        parts = clean.split("/")
        if len(parts) >= 3:
            owner_card = f"{parts[0]}/{parts[1]}.md"
            if owner_card in entries_by_rel:
                selected.add(owner_card)
    return [entries_by_rel[key] for key in sorted(selected)]


def _collect_regular_python_files(assets_dir: Path | None) -> tuple[Path, ...]:
    """Return regular non-symlink `.py` files under `assets_dir`, or `()` when absent."""
    if assets_dir is None or assets_dir.is_symlink() or not assets_dir.is_dir():
        return ()
    resolved_dir = assets_dir.resolve(strict=True)
    py_files: list[Path] = []
    for candidate in iter_knowledge_tree_paths(resolved_dir):
        rel_parts = candidate.relative_to(resolved_dir).parts
        if (
            is_ignored_knowledge_asset_parts(rel_parts)
            or candidate.is_symlink()
            or not candidate.is_file()
        ):
            continue
        if candidate.suffix == ".py":
            py_files.append(candidate)
    return tuple(py_files)


def _verify_entry_companion_probes(
    entry: KnowledgeEntry,
    *,
    resolved_root: Path,
    overlay_root: Path | None = None,
    timeout_seconds: float,
    probe_python: str,
    task_env: Mapping[str, str] | None = None,
    working_directory: Path | None = None,
) -> tuple[tuple[str, ...], list[str]]:
    """Syntax-check companion `.py` files and run explicit zero-arg `verify_probe.py` under `probe_python -B`."""
    base_assets_dir = (
        entry.assets_directory.resolve(strict=True)
        if not entry.assets_directory.is_symlink() and entry.assets_directory.is_dir()
        else None
    )
    resolved_ov_root = (
        overlay_root.resolve(strict=True)
        if overlay_root is not None and not overlay_root.is_symlink() and overlay_root.is_dir()
        else None
    )
    ov_cand = (
        resolved_ov_root / entry.category / entry.slug if resolved_ov_root is not None else None
    )
    overlay_assets_dir = (
        ov_cand.resolve(strict=True)
        if ov_cand is not None and not ov_cand.is_symlink() and ov_cand.is_dir()
        else None
    )

    scoped_py_files: list[tuple[Path, Path, str]] = [
        *[
            (
                py_file,
                base_assets_dir,
                py_file.relative_to(resolved_root).as_posix(),
            )
            for py_file in _collect_regular_python_files(base_assets_dir)
            if base_assets_dir is not None
        ],
        *[
            (
                py_file,
                overlay_assets_dir,
                f"{LOCAL_OVERLAY_SNAPSHOT_PREFIX}{py_file.relative_to(resolved_ov_root).as_posix()}",
            )
            for py_file in _collect_regular_python_files(overlay_assets_dir)
            if overlay_assets_dir is not None and resolved_ov_root is not None
        ],
    ]
    if not scoped_py_files:
        return (), []

    probe_targets: list[tuple[Path, Path, str]] = []
    errors: list[str] = []
    for py_file, owning_assets_dir, rel_label in scoped_py_files:
        try:
            source_text = py_file.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as err:
            errors.append(f"{py_file}: unreadable Python file ({err}).")
            continue
        try:
            ast.parse(source_text, filename=str(py_file))
        except SyntaxError as error:
            errors.append(f"{py_file}:{error.lineno}: Python syntax error: {error.msg}")
            continue
        if py_file.name == "verify_probe.py":
            probe_targets.append((py_file, owning_assets_dir, rel_label))

    if not probe_targets:
        return (), errors

    companion_py_dirs = [d for d in (overlay_assets_dir, base_assets_dir) if d is not None]
    executed: list[str] = []
    for target_py, owning_assets_dir, rel_label in probe_targets:
        effective_python = _probe_python_from_shebang(target_py) or probe_python
        raw_probe_env = build_probe_shell_environment(
            probe_python=effective_python,
            task_env=task_env,
            working_directory=working_directory,
            extra_python_paths=companion_py_dirs,
            include_base_env=True,
        )
        probe_env = {k: v for k, v in raw_probe_env.items() if v is not None}
        try:
            completed = subprocess.run(
                [effective_python, "-B", str(target_py)],
                cwd=str(owning_assets_dir),
                env=probe_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            errors.append(
                f"Companion probe `{rel_label}` exceeded `{timeout_seconds:.1f}s` budget "
                f"(python: `{effective_python}`)."
            )
            continue
        except OSError as error:
            errors.append(
                f"Companion probe `{rel_label}` could not launch `{effective_python}`: {error}"
            )
            continue
        if completed.returncode != 0:
            tail = (completed.stderr or completed.stdout or "").strip()[-400:]
            errors.append(
                f"Companion probe `{rel_label}` exited with code `{completed.returncode}` "
                f"(python: `{effective_python}`): {tail or 'no output'}"
            )
            continue
        executed.append(rel_label)

    return tuple(executed), errors
