# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session storage bindings, locks, lifecycle commands, and detached workflow hosting."""

from pkgutil import resolve_name
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fore_rsi.sessions.host import resume_existing_workflow, run_new_workflow
    from fore_rsi.sessions.manager import (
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
    "bind_session_storage": "fore_rsi.sessions.manager:bind_session_storage",
    "delete_session": "fore_rsi.sessions.manager:delete_session",
    "find_terminal_session": "fore_rsi.sessions.manager:find_terminal_session",
    "get_workflow_session_directory": "fore_rsi.sessions.manager:get_workflow_session_directory",
    "list_sessions": "fore_rsi.sessions.manager:list_sessions",
    "open_session_index": "fore_rsi.sessions.manager:open_session_index",
    "read_session_bindings": "fore_rsi.sessions.manager:read_session_bindings",
    "resolve_session_storage": "fore_rsi.sessions.manager:resolve_session_storage",
    "resume_existing_workflow": "fore_rsi.sessions.host:resume_existing_workflow",
    "run_new_workflow": "fore_rsi.sessions.host:run_new_workflow",
    "session_startup": "fore_rsi.sessions.manager:session_startup",
    "stop_session": "fore_rsi.sessions.manager:stop_session",
    "unbind_session_storage": "fore_rsi.sessions.manager:unbind_session_storage",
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
    return sorted([*globals(), *LAZY_EXPORTS])
