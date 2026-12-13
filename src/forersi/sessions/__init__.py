# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session storage bindings, locks, lifecycle commands, and detached workflow hosting."""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forersi.sessions.host import resume_existing_workflow, run_new_workflow
    from forersi.sessions.manager import (
        bind_session_storage,
        delete_session,
        find_terminal_session,
        get_workflow_session_directory,
        list_sessions,
        open_session_index,
        read_session_bindings,
        resolve_session_storage,
        session_startup,
        stop_session,
        unbind_session_storage,
    )

LAZY_EXPORTS = {
    "bind_session_storage": "forersi.sessions.manager:bind_session_storage",
    "delete_session": "forersi.sessions.manager:delete_session",
    "find_terminal_session": "forersi.sessions.manager:find_terminal_session",
    "get_workflow_session_directory": "forersi.sessions.manager:get_workflow_session_directory",
    "list_sessions": "forersi.sessions.manager:list_sessions",
    "open_session_index": "forersi.sessions.manager:open_session_index",
    "read_session_bindings": "forersi.sessions.manager:read_session_bindings",
    "resolve_session_storage": "forersi.sessions.manager:resolve_session_storage",
    "resume_existing_workflow": "forersi.sessions.host:resume_existing_workflow",
    "run_new_workflow": "forersi.sessions.host:run_new_workflow",
    "session_startup": "forersi.sessions.manager:session_startup",
    "stop_session": "forersi.sessions.manager:stop_session",
    "unbind_session_storage": "forersi.sessions.manager:unbind_session_storage",
}

__all__ = [
    "bind_session_storage",
    "delete_session",
    "find_terminal_session",
    "get_workflow_session_directory",
    "list_sessions",
    "open_session_index",
    "read_session_bindings",
    "resolve_session_storage",
    "resume_existing_workflow",
    "run_new_workflow",
    "session_startup",
    "stop_session",
    "unbind_session_storage",
]


def __getattr__(name: str) -> object:
    """Resolve session lifecycle helpers lazily so lightweight callers avoid CLI/host imports."""
    target = LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = resolve_name(target)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return sorted session package attributes including lazy lifecycle helpers."""
    return sorted([*globals(), *LAZY_EXPORTS])
