# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure-data terminal pane state constants, metadata keys, key codecs, and turn delivery types."""

from __future__ import annotations

from typing import Literal, TypedDict
from urllib.parse import quote, unquote

type MessageDeliveryMode = Literal["queue", "steer"]

AGENT_STATE_METADATA_KEY = "forersi_state"
AGENT_WAIT_TARGET_METADATA_KEY = "forersi_wait_target"
LOOPBACK_MCP_TIMEOUT_SECONDS = 86_400

PAUSED_PANE_STATES: frozenset[str] = frozenset({"paused", "quota_exhausted"})
TERMINAL_PANE_STATES: frozenset[str] = frozenset({"retired", "failed"})
PRESERVED_PAUSE_MEMBER_STATES: frozenset[str] = frozenset(
    {*TERMINAL_PANE_STATES, "quota_exhausted", "auth_required"}
)
COMPLETED_WORKFLOW_TOKENS: frozenset[str] = frozenset({"completed", "stopped_condition"})
RESUMABLE_PAUSED_WORKFLOW_TOKENS: frozenset[str] = frozenset(
    {
        "paused",
        "paused_quota",
        "paused_quota_ready",
        "paused_auth",
        "paused_fault",
        "stopped",
        "stopped_budget",
        "stopped_deadline",
        "interrupted",
        "failed",
    }
)

__all__ = [
    "AGENT_STATE_METADATA_KEY",
    "AGENT_WAIT_TARGET_METADATA_KEY",
    "COMPLETED_WORKFLOW_TOKENS",
    "LOOPBACK_MCP_TIMEOUT_SECONDS",
    "PAUSED_PANE_STATES",
    "PRESERVED_PAUSE_MEMBER_STATES",
    "RESUMABLE_PAUSED_WORKFLOW_TOKENS",
    "TERMINAL_PANE_STATES",
    "InboxMessage",
    "MessageDeliveryMode",
    "PromptStartTimeout",
    "member_pane_key",
    "parse_member_pane_key",
    "resolve_inactive_member_state",
]


class InboxMessage(TypedDict):
    """Workflow notice with its original sender, including during native delivery."""

    sender: str
    message: str


class PromptStartTimeout(RuntimeError):
    """The caller stopped waiting for a start that the runtime can still acknowledge."""


def resolve_inactive_member_state(
    raw_state: str,
    *,
    completed: bool,
    fallback: str = "paused",
) -> str:
    """Resolve an inactive session's member state (`retired` when completed, keeping faults/quota/auth)."""
    if raw_state == "failed":
        return "failed"
    if completed:
        return "retired"
    if raw_state in PRESERVED_PAUSE_MEMBER_STATES:
        return raw_state
    return fallback


def member_pane_key(workgroup_name: str, agent_name: str) -> str:
    """Return the canonical managed pane key shared across live, dormant, and saved member views."""
    return f"forersi.agent/{quote(workgroup_name, safe='')}/{quote(agent_name, safe='')}"


def parse_member_pane_key(pane_key: str) -> tuple[str, str] | None:
    """Decode `(workgroup_name, agent_name)` from a canonical `member_pane_key` string."""
    if not pane_key.startswith("forersi.agent/"):
        return None
    raw_group, sep, raw_agent = pane_key.removeprefix("forersi.agent/").partition("/")
    if not sep or not raw_group or not raw_agent or "/" in raw_agent:
        return None
    return (unquote(raw_group), unquote(raw_agent))
