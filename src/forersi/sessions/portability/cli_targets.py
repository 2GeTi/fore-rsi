# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""CLI `--session` and `--reference` target inspection and materialization.

Owns pure read-only target classification and validation (`inspect_cli_session_target`),
committed relocation + SQLite binding (`materialize_cli_session_target`), and their one-shot
combination (`resolve_cli_session_target`), enforcing symlink rejection, leaf-name validation,
and binding collision checks before any disk mutation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from forersi.config import Config, WorkflowConfig
from forersi.sessions.location import is_valid_terminal_session_name
from forersi.sessions.portability.relocation import rebase_relocated_session_directory
from forersi.utils.paths import safe_expanduser

__all__ = [
    "ResolvedSessionTarget",
    "inspect_cli_session_target",
    "materialize_cli_session_target",
    "resolve_cli_session_target",
]


@dataclass(frozen=True, slots=True)
class ResolvedSessionTarget:
    """Read-only resolution of a CLI `--session` or `--reference` argument before disk mutation."""

    session_name: str
    output_dir: Path
    session_directory: Path
    saved_record_exists: bool
    bind_storage: bool = True
    explicit_directory: bool = False
    rebase_on_materialize: bool = False
    stale_bound_output: Path | None = None


def inspect_cli_session_target(
    raw_session: str | None,
    output_dir: Path,
    *,
    bindings: Mapping[str, Path] | None = None,
    explicit_output_dir: bool = False,
    allow_new_directory: bool = False,
    bind_storage: bool = True,
    allow_bound_fallback: bool = False,
) -> ResolvedSessionTarget:
    """Inspect `--session` or `--reference` (`name | dir_path`) without rebasing files or mutating SQLite.

    Pure read-only target resolution flow:
        classify `raw_session`
            +-- `None` (`Config.DEFAULT_SESSION_NAME`) --> `_inspect_named_session_target(..., allow_cwd_lookup=False)`
            +-- explicit directory path (`/`, `\\`, `~`, `.`)
            |       --> `_inspect_explicit_session_directory` (symlink, leaf-name & collision rules)
            +-- bare session name
                    --> `_inspect_named_session_target` (binding -> `<output_dir>/<name>` -> optional bound fallback -> `<cwd>/<name>`)
        --> return `ResolvedSessionTarget` (committed later by `materialize_cli_session_target`)
    """
    # Break import cycle with sessions.manager -> workflow_runner -> sessions.portability.
    from forersi.sessions.manager import read_session_bindings

    expanded_output = safe_expanduser(output_dir)
    if expanded_output is None:
        raise ValueError(f"Invalid --output-dir path: {str(output_dir)!r}.")
    resolved_output = expanded_output.resolve()
    active_bindings = read_session_bindings() if bindings is None else bindings
    if raw_session is None:
        return _inspect_named_session_target(
            Config.DEFAULT_SESSION_NAME,
            resolved_output=resolved_output,
            active_bindings=active_bindings,
            explicit_output_dir=explicit_output_dir,
            bind_storage=bind_storage,
            allow_cwd_lookup=False,
            allow_bound_fallback=allow_bound_fallback,
        )

    cleaned = raw_session.strip()
    if not cleaned:
        raise ValueError("--session cannot be empty.")
    expanded = safe_expanduser(cleaned)
    if expanded is None:
        raise ValueError(f"Invalid --session path: {raw_session!r}.")
    is_explicit_path = (
        "/" in cleaned or "\\" in cleaned or cleaned in {".", ".."} or expanded.is_absolute()
    )
    if is_explicit_path:
        return _inspect_explicit_session_directory(
            raw_session,
            cleaned=cleaned,
            expanded=expanded,
            active_bindings=active_bindings,
            allow_new_directory=allow_new_directory,
            bind_storage=bind_storage,
        )
    return _inspect_named_session_target(
        cleaned,
        resolved_output=resolved_output,
        active_bindings=active_bindings,
        explicit_output_dir=explicit_output_dir,
        bind_storage=bind_storage,
        allow_cwd_lookup=True,
        allow_bound_fallback=allow_bound_fallback,
    )


def materialize_cli_session_target(
    target: ResolvedSessionTarget,
    *,
    cache_dir: Path | None = None,
) -> tuple[str, Path]:
    """Commit relocated-session rebasing and optional `sessions.sqlite3` bindings."""
    # Break import cycle with sessions.manager -> workflow_runner -> sessions.portability.
    from forersi.sessions.manager import bind_session_storage, unbind_session_storage

    if target.bind_storage and target.stale_bound_output is not None:
        unbind_session_storage(target.session_name, target.stale_bound_output)
    if target.saved_record_exists and target.rebase_on_materialize:
        rebase_relocated_session_directory(
            target.session_directory,
            output_dir=target.output_dir,
            cache_dir=cache_dir,
        )
        if target.bind_storage:
            bind_session_storage(target.session_name, target.output_dir)
    return target.session_name, target.output_dir


def resolve_cli_session_target(
    raw_session: str | None,
    output_dir: Path,
    *,
    cache_dir: Path | None = None,
    explicit_output_dir: bool = False,
    allow_new_directory: bool = False,
    bind_storage: bool = True,
    allow_bound_fallback: bool = False,
) -> tuple[str, Path]:
    """Resolve `--session` or `--reference` (`name | dir_path`) on disk.

    Resolution flow:
        `inspect_cli_session_target` (pure read-only target verification)
            --> `materialize_cli_session_target` (rebase relocated paths + optional SQLite bind)
    """
    inspected = inspect_cli_session_target(
        raw_session,
        output_dir,
        explicit_output_dir=explicit_output_dir,
        allow_new_directory=allow_new_directory,
        bind_storage=bind_storage,
        allow_bound_fallback=allow_bound_fallback,
    )
    return materialize_cli_session_target(inspected, cache_dir=cache_dir)


def _inspect_explicit_session_directory(
    raw_session: str,
    *,
    cleaned: str,
    expanded: Path,
    active_bindings: Mapping[str, Path],
    allow_new_directory: bool,
    bind_storage: bool,
) -> ResolvedSessionTarget:
    """Validate and inspect an explicit directory path passed to `--session` or `--reference`."""
    if expanded.is_symlink():
        raise ValueError(f"Session path cannot be a symbolic link: {expanded}")
    if expanded.exists() and not expanded.is_dir():
        raise ValueError(f"Session path is not a directory: {expanded}")
    resolved_directory = expanded.resolve()
    leaf_name = resolved_directory.name
    if not leaf_name or Path(leaf_name).name != leaf_name:
        raise ValueError(f"Invalid session directory path: {raw_session!r}")
    if bind_storage and not is_valid_terminal_session_name(leaf_name):
        raise ValueError(
            f"Directory name {leaf_name!r} is not a valid ForeRSI session name "
            "(use 1-64 ASCII letters, numbers, '.', '_', or '-', excluding 'help'; "
            f"rename {resolved_directory} first)."
        )
    parent_directory = resolved_directory.parent.resolve()
    record_file = (
        resolved_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    )
    if (
        not record_file.is_file()
        and resolved_directory.exists()
        and (not allow_new_directory or cleaned in {".", ".."} or any(resolved_directory.iterdir()))
    ):
        raise ValueError(
            f"Directory {resolved_directory} is not a ForeRSI session "
            f"(missing runtime/{WorkflowConfig.SESSION_RECORD_NAME})."
        )
    stale_bound: Path | None = None
    bound_output = active_bindings.get(leaf_name)
    if bound_output is not None and bound_output.resolve() != parent_directory:
        bound_record = (
            bound_output.resolve()
            / leaf_name
            / WorkflowConfig.RUNTIME_DIR_NAME
            / WorkflowConfig.SESSION_RECORD_NAME
        )
        if bound_record.is_file():
            if bind_storage:
                raise ValueError(
                    f"Session {leaf_name!r} already exists at {bound_output.resolve() / leaf_name}; "
                    f"rename {resolved_directory} or delete the existing session first."
                )
        else:
            stale_bound = bound_output
    return ResolvedSessionTarget(
        session_name=leaf_name,
        output_dir=parent_directory,
        session_directory=resolved_directory,
        saved_record_exists=record_file.is_file(),
        bind_storage=bind_storage,
        explicit_directory=True,
        rebase_on_materialize=record_file.is_file(),
        stale_bound_output=stale_bound,
    )


def _inspect_named_session_target(
    session_name: str,
    *,
    resolved_output: Path,
    active_bindings: Mapping[str, Path],
    explicit_output_dir: bool,
    bind_storage: bool,
    allow_cwd_lookup: bool,
    allow_bound_fallback: bool = False,
) -> ResolvedSessionTarget:
    """Resolve a plain session name across `sessions.sqlite3`, `<output_dir>/<name>`, and `<cwd>/<name>`."""
    if bind_storage and not is_valid_terminal_session_name(session_name):
        raise ValueError(
            f"Session name {session_name!r} may only contain ASCII letters, numbers, '.', '_', "
            "and '-' (1-64 characters, excluding 'help')."
        )

    stale_bound_plain: Path | None = None
    live_bound_target: ResolvedSessionTarget | None = None
    bound_output = active_bindings.get(session_name)
    if bound_output is not None:
        resolved_bound = bound_output.resolve()
        bound_session_dir = (resolved_bound / session_name).resolve()
        if (
            bound_session_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        ).is_file():
            if not explicit_output_dir or resolved_bound == resolved_output:
                return ResolvedSessionTarget(
                    session_name=session_name,
                    output_dir=resolved_bound,
                    session_directory=bound_session_dir,
                    saved_record_exists=True,
                    bind_storage=bind_storage,
                )
            if bind_storage:
                raise ValueError(
                    f"Session {session_name!r} is already bound to {bound_session_dir}; "
                    "omit --output-dir to open that session, choose a new --session name, "
                    "or delete the existing session first."
                )
            if allow_bound_fallback:
                live_bound_target = ResolvedSessionTarget(
                    session_name=session_name,
                    output_dir=resolved_bound,
                    session_directory=bound_session_dir,
                    saved_record_exists=True,
                    bind_storage=bind_storage,
                )
        else:
            stale_bound_plain = bound_output

    output_candidate = (resolved_output / session_name).resolve()
    if (
        output_candidate / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    ).is_file():
        return ResolvedSessionTarget(
            session_name=session_name,
            output_dir=resolved_output,
            session_directory=output_candidate,
            saved_record_exists=True,
            bind_storage=bind_storage,
            rebase_on_materialize=True,
            stale_bound_output=stale_bound_plain,
        )

    if live_bound_target is not None:
        return live_bound_target

    if allow_cwd_lookup and not explicit_output_dir:
        cwd_candidate = (Path.cwd() / session_name).resolve()
        if (
            cwd_candidate / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
        ).is_file():
            parent_directory = cwd_candidate.parent.resolve()
            return ResolvedSessionTarget(
                session_name=session_name,
                output_dir=parent_directory,
                session_directory=cwd_candidate,
                saved_record_exists=True,
                bind_storage=bind_storage,
                rebase_on_materialize=True,
                stale_bound_output=stale_bound_plain,
            )

    return ResolvedSessionTarget(
        session_name=session_name,
        output_dir=resolved_output,
        session_directory=output_candidate,
        saved_record_exists=False,
        bind_storage=bind_storage,
        stale_bound_output=stale_bound_plain,
    )
