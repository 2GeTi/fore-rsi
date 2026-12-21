# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Step-scoped MCP submission gates, inbox message bounding, and team coordination tools."""

from __future__ import annotations

import inspect
import json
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
    "format_bounded_inbox_json",
    "list_team_members",
    "send_team_message",
    "step_model_tool_name",
]


class InboxMessage(RuntimeInboxMessage):
    """Workflow notice queued for native delivery on an agent's next turn."""

    coalesce_key: NotRequired[str]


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
# Read-only inbox coalescing, JSON byte bounding, and retry prompts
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


def format_bounded_inbox_json(
    pending: Sequence[InboxMessage],
    *,
    max_bytes: int,
) -> str:
    """Serialize `pending` notices without internal keys while staying within `max_bytes` UTF-8."""
    public_entries = [
        {"sender": str(entry["sender"]), "message": str(entry["message"])}
        for entry in pending
        if entry.get("message")
    ]
    serialized = json.dumps(public_entries, ensure_ascii=False)
    if len(serialized.encode("utf-8")) <= max_bytes or not public_entries:
        return serialized

    kept: list[dict[str, str]] = []
    for candidate in reversed(public_entries):
        trial_omitted = len(public_entries) - (len(kept) + 1)
        trial = (
            [
                {
                    "sender": "workflow",
                    "message": (
                        f"({trial_omitted} earlier notice(s) omitted to keep inbox compact; "
                        "check current on-disk session state for full history.)"
                    ),
                },
                candidate,
                *kept,
            ]
            if trial_omitted > 0
            else [candidate, *kept]
        )
        if len(json.dumps(trial, ensure_ascii=False).encode("utf-8")) <= max_bytes:
            kept.insert(0, candidate)
        else:
            break

    if not kept:
        newest = public_entries[-1]
        omitted = len(public_entries) - 1
        marker: list[dict[str, str]] = (
            [
                {
                    "sender": "workflow",
                    "message": f"({omitted} earlier notice(s) omitted to keep inbox compact.)",
                }
            ]
            if omitted > 0
            else []
        )
        text = newest["message"]

        def encode_clipped(prefix_len: int) -> str:
            clipped_msg = text[:prefix_len].rstrip() + "..."
            return json.dumps(
                [*marker, {"sender": newest["sender"], "message": clipped_msg}],
                ensure_ascii=False,
            )

        if len(encode_clipped(0).encode("utf-8")) > max_bytes:
            marker = []
        lo, hi = 0, len(text)
        best = encode_clipped(0)
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate_json = encode_clipped(mid)
            if len(candidate_json.encode("utf-8")) <= max_bytes:
                best = candidate_json
                lo = mid + 1
            else:
                hi = mid - 1
        return best

    omitted = len(public_entries) - len(kept)
    if omitted > 0:
        kept.insert(
            0,
            {
                "sender": "workflow",
                "message": (
                    f"({omitted} earlier notice(s) omitted to keep inbox compact; "
                    "check current on-disk session state for full history.)"
                ),
            },
        )
    return json.dumps(kept, ensure_ascii=False)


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
        error_prefix = f"Your previous `{last_tool}` call failed validation ({last_error}). "
    return (
        f"{error_prefix}Do not repeat file reads, shell commands, or side effects already completed "
        f"in your previous turn; complete step `{expected.step}` now by calling {tool_clause}."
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
    scope: SharedVisibilityScope,
    message: str,
    target: str | None = None,
    urgent: bool = False,
    *,
    caller: BaseAgent,
) -> dict[str, object]:
    """Send a high-signal technical note to teammates with scoped visibility (`global`, `workgroup`, or `member`).

    Scopes:
      - `scope="workgroup"`: visible to same-group teammates (defaults to your own workgroup when `target` is omitted; persisted to `shared/messages/workgroups/<workgroup>.md`).
      - `scope="global"`: visible across all working roles (`Explorer`, `Experimenter`, `Watchdog`, `Supervisor`; persisted to `shared/messages/global.md`).
      - `scope="member"`: visible to one teammate (`target="<workgroup>/<agent>"` or `"<agent>"`; persisted to `shared/messages/direct/<workgroup>--<agent>.md`).

    Keep every message effortless for human operators and teammates to scan in seconds: write in the natural language of the user's task, lead with a 1-sentence plain-language takeaway (what changed or was proven and who can use it), follow with at most 3–4 short bullets carrying key numbers or `shared/` paths, put lengthy tables or runbooks in `shared/` files rather than pasting walls of text into message channels, leave `urgent=False` unless running recipients must act mid-turn, and never send conversational acknowledgments.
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
