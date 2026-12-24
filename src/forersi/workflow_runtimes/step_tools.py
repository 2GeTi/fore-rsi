# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Step-scoped MCP submission gates, inbox message bounding, and team coordination tools."""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypeVar

from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticUndefined

from forersi.agent_runtimes import AgentTool
from forersi.agent_runtimes.base_runtime import InboxMessage as RuntimeInboxMessage
from forersi.workflow_runtimes.shared_docs import SharedVisibilityScope

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

__all__ = [
    "ExpectedToolCalls",
    "InboxMessage",
    "StepCallOutcome",
    "StepModelT",
    "StepModelValidator",
    "StepToolCalls",
    "ToolSubmissionStatus",
    "build_step_retry_prompt",
    "build_step_submission_tool",
    "coalesce_inbox_messages",
    "format_bounded_inbox_notes",
    "format_direct_speaker_note",
    "is_direct_oversight_sender",
    "list_team_members",
    "send_team_message",
    "step_model_tool_name",
    "strip_self_speaker_prefix",
]


class InboxMessage(RuntimeInboxMessage):
    """Workflow notice queued for native delivery on an agent's next turn."""

    coalesce_key: NotRequired[str]
    recipient: NotRequired[str]


@dataclass(frozen=True)
class ExpectedToolCalls:
    """MCP tools required to complete a workflow step (`require_all=False` accepts any choice)."""

    step: str
    tools: frozenset[str]
    require_all: bool = True

    def __post_init__(self) -> None:
        """Reject empty `tools` sets so every workflow step tracks at least one MCP tool."""
        if not self.tools:
            raise ValueError(f"Step {self.step!r} must name at least one expected tool.")


type ToolSubmissionStatus = Literal["submitted", "not_submitted", "exceed_limit_try"]
type StepCallOutcome = ToolSubmissionStatus | Literal["interrupted"]


@dataclass
class StepToolCalls:
    """Track accepted tool calls and `ToolError` rejections during one attempt of a workflow step."""

    expected: ExpectedToolCalls
    attempt_number: int
    completion_check: Callable[[], bool] | None = None
    successful_tools: set[str] = field(default_factory=set)
    outcome: StepCallOutcome | None = None
    tool_errors: list[tuple[str, str]] = field(default_factory=list)

    def has_expected_tool_calls(self) -> bool:
        """Return whether `successful_tools` satisfies `expected`."""
        if self.expected.require_all:
            return self.expected.tools <= self.successful_tools
        return not self.expected.tools.isdisjoint(self.successful_tools)

    def is_step_complete(self) -> bool:
        """Return whether `expected` and any extra `completion_check` predicate are both satisfied."""
        return self.has_expected_tool_calls() and (
            self.completion_check is None or self.completion_check()
        )


StepModelT = TypeVar("StepModelT", bound=BaseModel)
type StepModelValidator[T: BaseModel] = Callable[[T], T | Awaitable[T | None] | None]


# ------------------------------------------------------------------
# Read-only inbox coalescing, natural-note formatting, and retry prompts
# ------------------------------------------------------------------


def step_model_tool_name(model_cls: type[BaseModel]) -> str:
    """Resolve the MCP tool name declared on `model_cls.tool_name` (or snake_case fallback)."""
    declared = getattr(model_cls, "tool_name", None)
    if isinstance(declared, str) and declared.strip():
        return declared.strip()
    return re.sub(r"(?<!^)(?=[A-Z])", "_", model_cls.__name__).lower()


def coalesce_inbox_messages(
    entries: Sequence[InboxMessage],
    *,
    max_messages: int,
) -> list[InboxMessage]:
    """Deduplicate keyed or identical inbox entries keeping the latest copy, capped at `max_messages`."""
    coalesced: list[InboxMessage] = []
    for entry in entries:
        key = entry.get("coalesce_key")
        if key:
            coalesced = [existing for existing in coalesced if existing.get("coalesce_key") != key]
        else:
            coalesced = [
                existing
                for existing in coalesced
                if not (
                    existing.get("sender") == entry["sender"]
                    and existing.get("message") == entry["message"]
                    and not existing.get("coalesce_key")
                )
            ]
        coalesced.append(entry)
    if len(coalesced) > max_messages:
        return coalesced[-max_messages:]
    return coalesced


_DIRECT_SYSTEM_SENDERS = frozenset({"", "workflow", "operator", "system", "host"})
_DIRECT_OVERSIGHT_ROLE_PREFIXES = (
    "coordinator",
    "watchdog",
    "auditor",
    "supervisor",
    "checker",
)


def is_direct_oversight_sender(sender: str) -> bool:
    """Return `True` when `sender` is workflow/operator or an oversight/coordination role."""
    raw = sender.strip().lower()
    short = raw.rsplit("/", 1)[-1].strip()
    if short in _DIRECT_SYSTEM_SENDERS:
        return True
    if raw.startswith(("sidecar-watchdog", "sidecar-checker")):
        return True
    return any(
        short == prefix or short.startswith(f"{prefix}-")
        for prefix in _DIRECT_OVERSIGHT_ROLE_PREFIXES
    )


def strip_self_speaker_prefix(sender: str, message: str) -> str:
    """Strip redundant leading `{sender}:` or `{short_sender}：` tags from `message`."""
    cleaned = message.strip()
    if not cleaned:
        return ""
    raw_sender = sender.strip()
    short_name = raw_sender.rsplit("/", 1)[-1].strip()
    candidates = sorted(
        {cand for cand in (raw_sender, short_name) if cand},
        key=len,
        reverse=True,
    )
    while candidates and cleaned:
        low = cleaned.lower()
        matched_len = 0
        for candidate_prefix in candidates:
            cand_low = candidate_prefix.lower()
            if low.startswith((f"{cand_low}:", f"{cand_low}：")):
                matched_len = len(candidate_prefix) + 1
                break
        if matched_len == 0:
            break
        remainder = cleaned[matched_len:].lstrip()
        if not remainder:
            break
        cleaned = remainder
    return cleaned


def format_direct_speaker_note(
    sender: str,
    message: str,
    *,
    multi_speaker: bool = False,
) -> str:
    """Format `message` without path prefixes, tagging short peer names only across mixed batches."""
    cleaned = strip_self_speaker_prefix(sender, message)
    if not cleaned:
        return ""
    raw_sender = sender.strip()
    short_name = raw_sender.rsplit("/", 1)[-1].strip()
    if not multi_speaker or is_direct_oversight_sender(raw_sender) or not short_name:
        return cleaned
    if re.match(rf"(?i)^{re.escape(short_name)}\s*[:：]", cleaned):
        return cleaned
    return f"{short_name}: {cleaned}"


def format_bounded_inbox_notes(
    pending: Sequence[InboxMessage],
    *,
    max_bytes: int,
) -> str:
    """Format `pending` notices directly in human prose within `max_bytes` UTF-8."""
    public_entries = [
        (str(entry["sender"]).strip() or "workflow", str(entry["message"]).strip())
        for entry in pending
        if str(entry.get("message") or "").strip()
    ]
    if not public_entries:
        return ""

    def render_entries(items: Sequence[tuple[str, str]], omitted_count: int = 0) -> str:
        rows: list[str] = []
        if omitted_count > 0:
            rows.append(
                f"({omitted_count} earlier message(s) omitted — see `shared/messages/` for full history.)"
            )
        distinct_speakers = {
            sender.rsplit("/", 1)[-1].strip().lower() for sender, _ in items if sender.strip()
        }
        multi_speaker = len(distinct_speakers) > 1
        for sender, msg in items:
            formatted = format_direct_speaker_note(
                sender,
                msg,
                multi_speaker=multi_speaker,
            )
            if formatted:
                rows.append(formatted)
        return "\n\n".join(rows)

    full_text = render_entries(public_entries)
    if len(full_text.encode("utf-8")) <= max_bytes:
        return full_text

    kept: list[tuple[str, str]] = []
    for candidate in reversed(public_entries):
        trial_omitted = len(public_entries) - (len(kept) + 1)
        trial_text = render_entries([candidate, *kept], omitted_count=trial_omitted)
        if len(trial_text.encode("utf-8")) <= max_bytes:
            kept.insert(0, candidate)
        else:
            break

    if kept:
        return render_entries(kept, omitted_count=len(public_entries) - len(kept))

    newest_sender, newest_msg = public_entries[-1]
    omitted = len(public_entries) - 1

    def render_clipped(prefix_len: int, include_omitted: bool) -> str:
        clipped_msg = newest_msg[:prefix_len].rstrip() + "..."
        return render_entries(
            [(newest_sender, clipped_msg)],
            omitted_count=omitted if include_omitted else 0,
        )

    use_omitted = len(render_clipped(0, True).encode("utf-8")) <= max_bytes
    lo, hi = 0, len(newest_msg)
    best = render_clipped(0, use_omitted)
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate_text = render_clipped(mid, use_omitted)
        if len(candidate_text.encode("utf-8")) <= max_bytes:
            best = candidate_text
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def build_step_retry_prompt(
    expected: ExpectedToolCalls,
    calls: StepToolCalls | None,
) -> str:
    """Build a concise, side-effect-safe continuation nudge when a step turn omits its tool call."""
    if expected.require_all and calls is not None:
        pending = sorted(expected.tools - calls.successful_tools) or sorted(expected.tools)
        joiner = " and "
    else:
        pending = sorted(expected.tools)
        joiner = " or "
    tool_clause = joiner.join(f"`{name}`" for name in pending)
    error_prefix = ""
    if calls is not None and calls.tool_errors:
        last_tool, last_error = calls.tool_errors[-1]
        error_prefix = f"Your previous `{last_tool}` call returned an error ({last_error}). "
    return (
        f"{error_prefix}Your visible analysis is already in context: call {tool_clause} "
        f"directly now to complete step `{expected.step}` without repeating prior file reads, "
        "commands, or prose."
    )


# ------------------------------------------------------------------
# Pydantic step submission compiler and built-in team MCP tools
# ------------------------------------------------------------------


def build_step_submission_tool(agent: BaseAgent, model_cls: type[BaseModel]) -> AgentTool:
    """Build an MCP `AgentTool` directly from a Pydantic `BaseModel` schema for `BaseAgent.ask`."""
    tool_name = step_model_tool_name(model_cls)
    parameters: list[inspect.Parameter] = []
    annotations: dict[str, Any] = {}
    factory_fields: set[str] = set()
    for field_name, field_info in model_cls.model_fields.items():
        annotation: Any = field_info.annotation if field_info.annotation is not None else Any
        if field_info.is_required():
            default = inspect.Parameter.empty
        elif field_info.default_factory is not None:
            factory_fields.add(field_name)
            default = None
            annotation = annotation | None
        else:
            default = None if field_info.default is PydanticUndefined else field_info.default
        parameters.append(
            inspect.Parameter(
                field_name,
                inspect.Parameter.KEYWORD_ONLY,
                default=default,
                annotation=annotation,
            )
        )
        annotations[field_name] = annotation
    annotations["return"] = dict[str, object]

    async def submit_step_model(**kwargs: Any) -> dict[str, object]:
        from mcp.server.mcpserver.exceptions import ToolError

        agent.require_tool_submission(tool_name)
        payload = {
            key: value
            for key, value in kwargs.items()
            if not (key in factory_fields and value is None)
        }
        try:
            parsed = model_cls.model_validate(payload)
        except ValidationError as error:
            raise ToolError(str(error)) from error
        validator = agent.active_step_validators.get(model_cls)
        if validator is not None:
            try:
                outcome = validator(parsed)
                if inspect.isawaitable(outcome):
                    outcome = await outcome
            except ToolError:
                raise
            except ValueError as error:
                raise ToolError(str(error)) from error
            if isinstance(outcome, model_cls):
                parsed = outcome
        agent.active_step_result = parsed
        return {"ok": True}

    tool_fn: Any = submit_step_model
    tool_fn.__name__ = tool_name
    tool_fn.__qualname__ = tool_name
    tool_fn.__doc__ = inspect.getdoc(model_cls) or f"Submit `{model_cls.__name__}`."
    tool_fn.__annotations__ = annotations
    tool_fn.__signature__ = inspect.Signature(parameters, return_annotation=dict[str, object])
    return submit_step_model


async def list_team_members(
    role: str | None = None,
    workgroup: str | None = None,
    node_id: str | None = None,
    include_retired: bool = False,
    limit: int = 50,
    *,
    caller: BaseAgent,
) -> dict[str, object]:
    """List live team members, their roles, active steps/nodes, CLI harnesses, and native session IDs.

    Filter large teams with `role`, `workgroup`, or `node_id` (capped at `limit`, up to 500);
    pass `include_retired=true` to include parked members, and use `send_team_message` for
    cross-harness team coordination across `global`, `workgroup`, or `member` scopes.
    """
    matched = caller.base_workflow.list_team_members(
        caller=caller,
        role=role,
        workgroup=workgroup,
        node_id=node_id,
        include_retired=include_retired,
    )
    cap = max(1, min(limit, 500))
    return {
        "total_matching": len(matched),
        "truncated": len(matched) > cap,
        "members": matched[:cap],
    }


async def send_team_message(
    message: str,
    target: str | None = None,
    scope: SharedVisibilityScope = "member",
    urgent: bool = False,
    *,
    caller: BaseAgent,
) -> dict[str, object]:
    """Send a 1-to-1 `scope="member"` note when a specific teammate's concrete action is required.

    Worker roles (`Explorer`, `Experimenter`, `Maintainer`, `Curator`) support `scope="member"`
    exclusively (`target="<workgroup>/<agent>"` or unambiguous `"<agent>"`), keeping routine
    progress, falsifications, promotions, and evaluation pre-syncs at zero chat messages (write
    shared technical truth to `record.md`, `shared/target_profile.md`, or
    `shared/experiment_runbook.md` instead). Peer worker notes always queue cleanly into the
    recipient's `inbox` for the next step/turn boundary without interrupting active tool execution;
    orchestration/oversight roles must also leave `urgent=False` unless an immediate mid-turn stop
    is required to prevent a hard constraint violation or wasted expensive evaluation.
    """
    from mcp.server.mcpserver.exceptions import ToolError

    try:
        return await caller.base_workflow.send_team_message(
            sender=caller,
            scope=scope,
            message=message,
            target=target,
            urgent=urgent,
        )
    except ValueError as error:
        raise ToolError(str(error)) from error
