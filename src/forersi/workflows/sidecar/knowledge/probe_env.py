# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner target-session probe environment discovery and shell injection for knowledge sidecars."""

from __future__ import annotations

import json
import os
import re
import shlex
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.utils.paths import safe_expanduser
from forersi.workflow_runtimes.exploration_pool.sqlite_store import read_only_sqlite_uri
from forersi.workflow_runtimes.exploration_pool.task_state import read_latest_task_revision
from forersi.workflow_runtimes.knowledge.probes import (
    KNOWLEDGE_PROBE_PYTHON_ENV_VAR,
    build_probe_shell_environment,
    resolve_knowledge_probe_python,
)
from forersi.workflow_runtimes.runtime.session_records import read_workflow_session

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

__all__ = [
    "ResolvedProbeEnvironment",
    "apply_probe_shell_environment",
    "resolve_target_probe_environment",
]

_TASK_PYTHON_EXE_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?(?:\.exe)?$", re.IGNORECASE)
_TASK_PYTHON_PATH_RE = re.compile(
    r"(?:[A-Za-z]:)?[^\s'\"`=,;()<>|&]+[/\\](?:bin|Scripts)[/\\]python(?:\d+(?:\.\d+)*)?(?:\.exe)?",
    re.IGNORECASE,
)
_TASK_VENV_ASSIGN_RE = re.compile(
    r"""(?:VIRTUAL_ENV|CONDA_PREFIX)=(?:"([^"\r\n]+)"|'([^'\r\n]+)'|([^\s'"`,;()<>|&]+))"""
)


@dataclass(frozen=True, slots=True)
class ResolvedProbeEnvironment:
    """Resolved task-scoped Python, environment variables, and working directory for `<15s` probes."""

    task_env: dict[str, str]
    working_directory: Path | None
    probe_python: str


def resolve_target_probe_environment(
    target_session_dir: Path,
    *,
    live_env_vars: Mapping[str, str] | None = None,
    fallback_working_dir: Path | None = None,
) -> ResolvedProbeEnvironment:
    """Resolve `(task_env, working_directory, probe_python)` from the true target task session.

    Called by `KnowledgeWorkflowBase.resolve_probe_environment`, `KnowledgeAgent.submit_knowledge_turn`,
    and the staged blind-review loop. Works symmetrically for attached sidecars and standalone
    `--reference <task_session>` runs by reading `target_session_dir`'s latest task revision
    (`read_latest_task_revision`), read-only `explorations` commands (`zero_touch=True`, sorting
    non-baseline `mature` checkouts ahead of `#0`), and `shared/experiment_runbook.md` to populate
    `FORERSI_PROBE_PYTHON`, `PYTHONPATH`, and `LD_LIBRARY_PATH`.

    Output and side effects:
        Returns an immutable `ResolvedProbeEnvironment`; performs strictly read-only disk/SQLite reads.
    Failure invariants:
        Missing or unreadable session metadata degrades cleanly to `fallback_working_dir` and the
        default resolved probe interpreter without creating or mutating any session file.
    """
    env_vars: dict[str, str] = {}
    task_texts: list[str] = []

    target_rev_raw = read_latest_task_revision(target_session_dir)
    if isinstance(target_rev_raw, Mapping):
        sub_map = (
            target_rev_raw.get("task_submission")
            if isinstance(target_rev_raw.get("task_submission"), Mapping)
            else target_rev_raw
        )
        if isinstance(sub_map, Mapping):
            raw_env = sub_map.get("environment_variables")
            if isinstance(raw_env, Mapping):
                for key, value in raw_env.items():
                    if isinstance(key, str) and key.strip() and isinstance(value, str):
                        env_vars[key.strip()] = value
            constraints = sub_map.get("constraints")
            if isinstance(constraints, Mapping):
                _collect_nested_strings(constraints.get("resources"), task_texts)
                _collect_nested_strings(constraints.get("common_constraints"), task_texts)
            _collect_nested_strings(sub_map.get("goal"), task_texts)
            _collect_nested_strings(sub_map.get("task_comments"), task_texts)

    if live_env_vars:
        for key, value in live_env_vars.items():
            if key.strip():
                env_vars[key.strip()] = value

    pool_cmds, workspace_roots = _inspect_target_session_pool_env_clues(target_session_dir)
    runbook_text = _read_target_runbook_snippet(target_session_dir)

    if not env_vars.get(KNOWLEDGE_PROBE_PYTHON_ENV_VAR, "").strip():
        discovered_py = _discover_target_session_python(
            target_session_dir,
            env_vars=env_vars,
            task_texts=task_texts,
            pool_cmds=pool_cmds,
            runbook_text=runbook_text,
        )
        if discovered_py:
            env_vars[KNOWLEDGE_PROBE_PYTHON_ENV_VAR] = discovered_py

    working_dir: Path | None = None
    with suppress(OSError, ValueError):
        rec = read_workflow_session(target_session_dir)
        raw_wd = str(rec.get("working_directory") or "").strip() if isinstance(rec, Mapping) else ""
        if raw_wd:
            cand = safe_expanduser(raw_wd)
            if cand is not None and cand.is_dir():
                working_dir = cand.resolve()
    if working_dir is None and fallback_working_dir is not None and fallback_working_dir.is_dir():
        working_dir = fallback_working_dir.resolve()

    clue_texts = (*pool_cmds, *([runbook_text] if runbook_text else ()), *task_texts)
    discovered_py_paths = _extract_env_var_assignments("PYTHONPATH", clue_texts)
    workspace_py_roots: list[str] = []
    for ws_root in workspace_roots:
        src_sub = ws_root / "src"
        if src_sub.is_dir():
            workspace_py_roots.append(str(src_sub))
        workspace_py_roots.append(str(ws_root))
    merged_pythonpath = _merge_path_tokens(
        env_vars.get("PYTHONPATH", ""),
        *discovered_py_paths,
        *workspace_py_roots,
    )
    if merged_pythonpath:
        env_vars["PYTHONPATH"] = merged_pythonpath

    discovered_ld_paths = _extract_env_var_assignments("LD_LIBRARY_PATH", clue_texts)
    merged_ld_path = _merge_path_tokens(
        env_vars.get("LD_LIBRARY_PATH", ""),
        *discovered_ld_paths,
    )
    if merged_ld_path:
        env_vars["LD_LIBRARY_PATH"] = merged_ld_path

    probe_python = resolve_knowledge_probe_python(
        task_env=env_vars,
        working_directory=working_dir,
    )
    return ResolvedProbeEnvironment(
        task_env=env_vars,
        working_directory=working_dir,
        probe_python=probe_python,
    )


def apply_probe_shell_environment(
    agent: BaseAgent,
    resolved: ResolvedProbeEnvironment,
) -> ResolvedProbeEnvironment:
    """Inject single-source task Python, `PYTHONPATH`, and `LD_LIBRARY_PATH` into `agent`'s shell.

    Called by `KnowledgeWorkflowBase.apply_probe_shell_environment` before authoring, screening,
    and blind-review rework turns so `knowledge-1` executes `"$FORERSI_PROBE_PYTHON" -B` in the
    same task environment used by `verify_knowledge_turn_precheck` and `sidecar-checker`.

    Output and side effects:
        Updates `agent.agent_runtime.agent_config.environment_variables` when changed and marks
        `config_restart_pending` (plus `profile_reload_pending` when idle with no saved thread).
    Failure invariants:
        Never restarts an active turn in place; runtime reload takes effect cleanly at turn start.
    """
    shell_env = build_probe_shell_environment(
        probe_python=resolved.probe_python,
        task_env=resolved.task_env,
        working_directory=resolved.working_directory,
    )
    runtime = agent.agent_runtime
    if runtime.agent_config.environment_variables != shell_env:
        runtime.agent_config.environment_variables = shell_env
        if not runtime.dormant and not runtime.closed:
            runtime.config_restart_pending = True
            if not runtime.has_saved_conversation() and not runtime.turn_active:
                runtime.profile_reload_pending = True
    return resolved


def _collect_nested_strings(value: object, out: list[str]) -> None:
    if isinstance(value, str):
        if value.strip():
            out.append(value)
    elif isinstance(value, Mapping):
        for nested in value.values():
            _collect_nested_strings(nested, out)
    elif isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        for item in value:
            _collect_nested_strings(item, out)


def _normalize_task_python(path: Path) -> Path:
    expanded = Path(os.path.abspath(safe_expanduser(path) or path))
    with suppress(OSError):
        return expanded.parent.resolve() / expanded.name
    return expanded


def _is_usable_task_python(candidate: Path) -> bool:
    with suppress(OSError):
        return (
            candidate.is_file()
            and bool(_TASK_PYTHON_EXE_RE.fullmatch(candidate.name))
            and (os.name == "nt" or os.access(candidate, os.X_OK))
        )
    return False


def _is_isolated_task_python(python_exe: Path) -> bool:
    bin_dir = python_exe.parent
    env_root = bin_dir.parent
    return bin_dir.name.lower() in ("bin", "scripts") and (
        (env_root / "pyvenv.cfg").is_file() or (env_root / "conda-meta").is_dir()
    )


def _venv_python_for_root(env_root: Path) -> Path | None:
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
        if _is_usable_task_python(cand):
            return _normalize_task_python(cand)
    return None


def _extract_python_from_texts(
    texts: Sequence[str],
    *,
    prefer_isolated_only: bool = False,
) -> Path | None:
    """Extract a task-scoped Python binary from command strings or structured task metadata."""
    host_python = str(_normalize_task_python(Path(sys.executable)))
    fallback_system: Path | None = None
    for raw_text in texts:
        if not raw_text or not raw_text.strip():
            continue
        tokens: list[str] = []
        try:
            tokens.extend(shlex.split(raw_text, posix=(os.name != "nt")))
        except ValueError:
            tokens.extend(raw_text.split())
        candidate_paths: list[str] = []
        for tok in tokens:
            cleaned = tok.strip("`'\",;()[]{}")
            if not cleaned:
                continue
            if "=" in cleaned:
                _, rhs = cleaned.split("=", 1)
                cleaned = rhs.strip("`'\",;()[]{}")
            if cleaned:
                candidate_paths.append(cleaned)
        for match in _TASK_PYTHON_PATH_RE.finditer(raw_text):
            candidate_paths.append(match.group(0).rstrip(".,;:)]}'\"`"))

        for raw_path in candidate_paths:
            cand = safe_expanduser(raw_path)
            if cand is None or not cand.is_absolute() or not _is_usable_task_python(cand):
                continue
            normalized = _normalize_task_python(cand)
            if _is_isolated_task_python(normalized):
                if os.path.normcase(str(normalized)) != os.path.normcase(host_python):
                    return normalized
                if fallback_system is None:
                    fallback_system = normalized
            elif (
                fallback_system is None
                and not prefer_isolated_only
                and os.path.normcase(str(normalized)) != os.path.normcase(host_python)
            ):
                fallback_system = normalized

        for match in _TASK_VENV_ASSIGN_RE.finditer(raw_text):
            raw_dir = (match.group(1) or match.group(2) or match.group(3) or "").rstrip(".,;:)]}")
            if not raw_dir:
                continue
            venv_dir = safe_expanduser(raw_dir)
            if (
                venv_dir is not None
                and venv_dir.is_absolute()
                and (found := _venv_python_for_root(venv_dir)) is not None
            ):
                return found
    return fallback_system


def _merge_path_tokens(*raw_values: str) -> str:
    """Merge `os.pathsep`-separated path strings preserving order and deduplicating entries."""
    ordered: list[str] = []
    seen: set[str] = set()
    for raw in raw_values:
        cleaned_raw = raw.strip()
        if not cleaned_raw:
            continue
        for token in cleaned_raw.split(os.pathsep):
            cleaned = token.strip()
            if not cleaned or cleaned.startswith("$"):
                continue
            norm = os.path.normcase(cleaned)
            if norm not in seen:
                seen.add(norm)
                ordered.append(cleaned)
    return os.pathsep.join(ordered)


def _extract_env_var_assignments(var_name: str, texts: Sequence[str]) -> list[str]:
    """Extract explicit `VAR=...` directory path assignments from command lines and runbooks."""
    pattern = re.compile(
        rf"""(?<![A-Za-z0-9_]){re.escape(var_name)}=(?:"([^"\r\n]+)"|'([^'\r\n]+)'|([^\s'"`,;()<>|&]+))"""
    )
    found: list[str] = []
    for raw_text in texts:
        if not raw_text or var_name not in raw_text:
            continue
        for match in pattern.finditer(raw_text):
            val = (match.group(1) or match.group(2) or match.group(3) or "").strip()
            if not val:
                continue
            cleaned_parts: list[str] = []
            for raw_part in val.split(os.pathsep):
                part = raw_part.strip()
                if not part or part.startswith("$"):
                    continue
                expanded_part = safe_expanduser(part)
                if expanded_part is None:
                    continue
                with suppress(OSError):
                    if expanded_part.is_dir():
                        cleaned_parts.append(part)
            if cleaned_parts:
                found.append(os.pathsep.join(cleaned_parts))
    return found


def _inspect_target_session_pool_env_clues(
    target_session_dir: Path,
) -> tuple[list[str], list[Path]]:
    """Read `experiment_commands` and active mature/`#0` checkout roots read-only from `lineage.sqlite3`."""
    pool_cmds: list[str] = []
    workspace_roots: list[Path] = []
    seen_ws: set[Path] = set()
    db_path = target_session_dir / "explorations" / "lineage.sqlite3"
    if db_path.is_file():
        with suppress(OSError, sqlite3.Error, json.JSONDecodeError, ValueError):
            conn = sqlite3.connect(
                read_only_sqlite_uri(db_path, zero_touch=True),
                uri=True,
                timeout=1.0,
            )
            try:
                rows = conn.execute(
                    "SELECT exploration_id, status, code_workspace_path, experiment_commands "
                    "FROM explorations "
                    "ORDER BY CASE WHEN status = 'mature' AND exploration_id != '0' THEN 0 "
                    "WHEN exploration_id = '0' THEN 1 "
                    "WHEN status = 'mature' THEN 2 ELSE 3 END, "
                    "CAST(exploration_id AS INTEGER) DESC LIMIT 16"
                ).fetchall()
            finally:
                conn.close()
            for _, status, raw_ws, raw_cmds in rows:
                cmds = json.loads(raw_cmds) if isinstance(raw_cmds, str) else raw_cmds
                if isinstance(cmds, list):
                    pool_cmds.extend(str(c) for c in cmds if isinstance(c, str) and c.strip())
                if (
                    isinstance(raw_ws, str)
                    and raw_ws.strip()
                    and status
                    in (
                        "mature",
                        "experimenting",
                        "queued_for_experiment",
                    )
                ):
                    ws_cand = safe_expanduser(raw_ws.strip())
                    if ws_cand is not None and ws_cand.is_dir():
                        resolved_ws = ws_cand.resolve()
                        if resolved_ws not in seen_ws:
                            seen_ws.add(resolved_ws)
                            workspace_roots.append(resolved_ws)
    if not workspace_roots:
        ws_dir = target_session_dir / "workspaces"
        if ws_dir.is_dir():
            with suppress(OSError):
                for child in sorted(ws_dir.iterdir(), key=lambda p: p.name):
                    if child.is_dir() and not child.is_symlink() and child.name.startswith("0-"):
                        resolved_ws = child.resolve()
                        if resolved_ws not in seen_ws:
                            seen_ws.add(resolved_ws)
                            workspace_roots.append(resolved_ws)
                        break
    return pool_cmds, workspace_roots[:2]


def _read_target_runbook_snippet(target_session_dir: Path) -> str:
    runbook_path = target_session_dir / "shared" / "experiment_runbook.md"
    if not runbook_path.is_file():
        return ""
    with suppress(OSError, UnicodeError):
        return runbook_path.read_text(encoding="utf-8", errors="ignore")[:65_536]
    return ""


def _discover_target_session_python(
    target_session_dir: Path,
    *,
    env_vars: Mapping[str, str],
    task_texts: Sequence[str],
    pool_cmds: Sequence[str] = (),
    runbook_text: str = "",
) -> str | None:
    """Discover a task-scoped Python binary strictly from `target_session_dir` metadata and commands."""
    if not target_session_dir.is_dir():
        return None
    # Explicit env bindings win even when ForeRSI is editable-installed in the same venv.
    for env_key in ("FRSI_PYTHON", "PYTHON"):
        if raw_py := env_vars.get(env_key, "").strip():
            cand = safe_expanduser(raw_py)
            if cand is not None and cand.is_absolute() and _is_usable_task_python(cand):
                return str(_normalize_task_python(cand))
    for env_key in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        if raw_dir := env_vars.get(env_key, "").strip():
            venv_dir = safe_expanduser(raw_dir)
            if (
                venv_dir is not None
                and venv_dir.is_absolute()
                and (found := _venv_python_for_root(venv_dir)) is not None
            ):
                return str(found)

    if py_from_task := _extract_python_from_texts(task_texts, prefer_isolated_only=True):
        return str(py_from_task)

    if pool_cmds and (py_from_pool := _extract_python_from_texts(pool_cmds)):
        return str(py_from_pool)

    if runbook_text and (
        py_from_runbook := _extract_python_from_texts(
            (runbook_text,),
            prefer_isolated_only=True,
        )
    ):
        return str(py_from_runbook)

    if py_from_task_any := _extract_python_from_texts(task_texts, prefer_isolated_only=False):
        return str(py_from_task_any)
    return None
