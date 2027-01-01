# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Declarative multi-branch small-step state graph primitives shared across ForeRSI workflows.

Every stateful execution loop (`Explorer`, `Experimenter`, `Supervisor`, `Watchdog`) declares its
entire control flow in one immutable `StateGraph` table mapping each `StepState` to:
  1. One dedicated Jinja2 prompt template (`None` for zero-token host wait states);
  2. The exact set of strong-typed MCP exit tools allowed to complete that small step;
  3. The exact set of allowed outgoing states (`allowed_next`) that the agent or causal outcome may
     choose next.

Keeping each step small, single-purpose, and explicitly branched prevents goal-shortcutting in
free-form mega-turns while giving agents full autonomy to route into primary literature study,
stepping-stone decoupling, fast screening probes, or full evaluation as empirical evidence demands.
"""

from __future__ import annotations

import asyncio
import copy
import importlib
import inspect
import re
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired, TypeVar

from loguru import logger
from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticUndefined

from forersi.agent_runtimes import AgentTool
from forersi.agent_runtimes.base_runtime import InboxMessage as RuntimeInboxMessage
from forersi.workflow_runtimes.knowledge.shared_docs import SharedVisibilityScope

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

__all__ = [
    "MAX_PROGRESS_CONTINUATION_GRANTS",
    "ExpectedToolCalls",
    "InboxMessage",
    "StateGraph",
    "StateTransitionError",
    "StepCallOutcome",
    "StepModelT",
    "StepModelValidator",
    "StepSpec",
    "StepToolCalls",
    "ToolSubmissionStatus",
    "TransitionRecord",
    "build_step_retry_prompt",
    "build_step_submission_tool",
    "coalesce_inbox_messages",
    "discover_workflow_state_graphs",
    "format_bounded_inbox_notes",
    "format_direct_speaker_note",
    "inbox_message_priority",
    "is_direct_oversight_sender",
    "send_team_message",
    "step_model_tool_name",
    "strip_self_speaker_prefix",
]


class StateTransitionError(ValueError):
    """Raised when a workflow driver or tool attempts an undeclared state transition."""


@dataclass(frozen=True, slots=True)
class StepSpec[StateT: StrEnum]:
    """Complete declarative contract for one focused small-step cognitive state."""

    state: StateT
    purpose: str
    template: str | None
    exit_tools: frozenset[str]
    allowed_next: frozenset[StateT]
    require_all_exit_tools: bool = False

    def expected_tool_calls(self, *, step_name: str | None = None) -> ExpectedToolCalls:
        """Build the `ExpectedToolCalls` gate enforcing this step's single-purpose exit contract."""
        if not self.exit_tools:
            raise ValueError(f"Wait/host state {self.state!r} does not issue LLM tool calls.")
        return ExpectedToolCalls(
            step=step_name or str(self.state),
            tools=self.exit_tools,
            require_all=self.require_all_exit_tools,
        )


@dataclass(frozen=True, slots=True)
class TransitionRecord[StateT: StrEnum]:
    """Immutable audit entry recording one validated state transition."""

    previous_state: StateT
    next_state: StateT
    trigger: str


class StateGraph[StateT: StrEnum]:
    """Immutable, self-verifying multi-branch small-step state transition table."""

    def __init__(
        self,
        name: str,
        specs: Mapping[StateT, StepSpec[StateT]] | tuple[StepSpec[StateT], ...],
        *,
        reset_origins: frozenset[StateT],
    ) -> None:
        """Validate graph completeness, referential integrity, and clean reset origins."""
        table: dict[StateT, StepSpec[StateT]] = (
            dict(specs) if isinstance(specs, Mapping) else {spec.state: spec for spec in specs}
        )
        if not table:
            raise ValueError(f"StateGraph {name!r} cannot be empty.")
        for state_key, spec in table.items():
            if state_key != spec.state:
                raise ValueError(
                    f"StateGraph {name!r} key {state_key!r} mismatches spec.state {spec.state!r}."
                )
            unknown_targets = spec.allowed_next - table.keys()
            if unknown_targets:
                raise ValueError(
                    f"StateGraph {name!r} state {state_key!r} references undefined targets: "
                    f"{sorted(str(t) for t in unknown_targets)}"
                )
            if spec.template is not None and not spec.exit_tools:
                raise ValueError(
                    f"StateGraph {name!r} LLM state {state_key!r} must declare at least one exit tool."
                )
        unknown_origins = reset_origins - table.keys()
        if not reset_origins or unknown_origins:
            raise ValueError(
                f"StateGraph {name!r} reset_origins must be non-empty and defined in table: "
                f"{sorted(str(o) for o in unknown_origins)}"
            )
        self.name = name
        self.specs: dict[StateT, StepSpec[StateT]] = table
        self.reset_origins: frozenset[StateT] = reset_origins

    def get(self, state: StateT) -> StepSpec[StateT]:
        """Return the `StepSpec` for `state`."""
        try:
            return self.specs[state]
        except KeyError as error:
            raise StateTransitionError(
                f"Unknown state {state!r} in StateGraph {self.name!r}."
            ) from error

    def validate_transition(
        self,
        current: StateT,
        target: StateT,
        *,
        trigger: str = "step_exit",
        is_kick_reset: bool = False,
        preserve_in_place: bool = False,
    ) -> TransitionRecord[StateT]:
        """Verify `current -> target` is declared (or targets a valid `reset_origins` on kick reset)."""
        current_spec = self.get(current)
        self.get(target)
        if is_kick_reset:
            if target not in self.reset_origins and not (
                preserve_in_place and target == current and current_spec.template is not None
            ):
                allowed = ", ".join(sorted(str(s) for s in self.reset_origins))
                raise StateTransitionError(
                    f"Kick reset in {self.name!r} must target a clean origin ({allowed}), got {target!r}."
                )
            return TransitionRecord(previous_state=current, next_state=target, trigger=trigger)
        if target not in current_spec.allowed_next:
            allowed = ", ".join(sorted(str(s) for s in current_spec.allowed_next))
            raise StateTransitionError(
                f"Illegal transition {current!r} -> {target!r} via {trigger!r} in {self.name!r} "
                f"(allowed outgoing branches: {allowed})."
            )
        return TransitionRecord(previous_state=current, next_state=target, trigger=trigger)


def discover_workflow_state_graphs(
    workflow_cls: type[object],
    package_dir: Path | None,
    *,
    workflow_obj: object | None = None,
) -> tuple[StateGraph[Any], ...]:
    """Discover all `StateGraph` instances declared across `workflow_cls` and opt-in resident `Coordinator`."""
    modules = []
    for base_cls in inspect.getmro(workflow_cls):
        if base_cls is object:
            continue
        module = inspect.getmodule(base_cls)
        if module is not None:
            modules.append(module)

    own_module = inspect.getmodule(workflow_cls)
    own_pkg = (
        (getattr(own_module, "__package__", None) or getattr(own_module, "__name__", None) or "")
        if own_module is not None
        else ""
    )
    raw_packages = [
        pkg
        for mod in modules
        if (pkg := getattr(mod, "__package__", None) or getattr(mod, "__name__", None))
    ]
    packages = [pkg for pkg in raw_packages if pkg != "forersi.workflow_runtimes"]
    if (
        package_dir is not None
        and raw_packages
        and hasattr(sys.modules.get(raw_packages[0]), "__path__")
    ):
        for py_file in sorted(package_dir.glob("*.py")):
            if py_file.stem != "__init__":
                module_name = f"{raw_packages[0]}.{py_file.stem}"
                try:
                    importlib.import_module(module_name)
                except Exception as exc:
                    logger.warning(
                        "Failed to import workflow module {} during StateGraph discovery: {}",
                        module_name,
                        exc,
                    )

    found_by_id: dict[int, StateGraph[Any]] = {}
    ancestor_pkgs = frozenset(
        pkg for pkg in packages if own_pkg and pkg != own_pkg and own_pkg.startswith(f"{pkg}.")
    )
    non_ancestor_prefixes = tuple(f"{pkg}." for pkg in packages if pkg not in ancestor_pkgs)
    for mod_name, module in list(sys.modules.items()):
        if module is None:
            continue
        in_ancestor_direct = any(
            mod_name.startswith(f"{anc}.") and "." not in mod_name[len(anc) + 1 :]
            for anc in ancestor_pkgs
        )
        in_scope = (
            module in modules
            or mod_name in packages
            or in_ancestor_direct
            or (bool(non_ancestor_prefixes) and mod_name.startswith(non_ancestor_prefixes))
        )
        if not in_scope:
            continue
        for _, member_val in inspect.getmembers(module):
            if isinstance(member_val, StateGraph):
                found_by_id[id(member_val)] = member_val

    uses_resident = bool(
        getattr(workflow_obj, "uses_resident_coordinator", None)
        if workflow_obj is not None
        else getattr(workflow_cls, "uses_resident_coordinator", False)
    )
    attached_parent = (
        getattr(workflow_obj, "attached_parent", None) if workflow_obj is not None else None
    )
    if uses_resident and attached_parent is None:
        from forersi.workflow_runtimes.coordinator_loop import (
            build_coordinator_state_graph,
        )

        wf_name = str(getattr(workflow_cls, "workflow_name", "workflow") or "workflow")
        coord_graph = build_coordinator_state_graph(wf_name)
        found_by_id[id(coord_graph)] = coord_graph
    return tuple(found_by_id.values())


class InboxMessage(RuntimeInboxMessage):
    """Workflow notice queued for native delivery on an agent's next turn."""

    coalesce_key: NotRequired[str]
    recipient: NotRequired[str]
    urgent: NotRequired[bool]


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


MAX_PROGRESS_CONTINUATION_GRANTS = 8


@dataclass
class StepToolCalls:
    """Track accepted tool calls, per-attempt progress baselines, and unrecovered `ToolError`s."""

    expected: ExpectedToolCalls
    attempt_number: int
    completion_check: Callable[[], bool] | None = None
    successful_tools: set[str] = field(default_factory=set)
    outcome: StepCallOutcome | None = None
    tool_errors: list[tuple[str, str]] = field(default_factory=list)
    unrecovered_tool_error: tuple[str, str] | None = None
    successful_mcp_calls_in_attempt: int = 0
    idle_attempts: int = 1
    continuation_grants: int = 0
    attempt_baseline_calls: int = 0
    attempt_baseline_member_tools: int = 0
    attempt_baseline_non_mcp_tools: int = 0
    attempt_baseline_workspace_sig: str = ""
    attempt_baseline_conversation: str = ""
    attempt_baseline_tools: int = 0
    error_snapshot_non_mcp_tools: int = 0
    error_snapshot_workspace_sig: str = ""
    in_flight_exit_tools: set[str] = field(default_factory=set)
    exit_tool_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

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
    """Deduplicate keyed or identical inbox entries keeping direct oversight notes on trim."""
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
    if len(coalesced) <= max_messages:
        return coalesced

    # Preserve tiered priority on cap: tier 2 (Watchdog) > tier 1 (other oversight/operator) >
    # tier 0 (routine workflow/system/peer notices), keeping newest messages per tier in order.
    kept_indices: list[int] = []
    for tier in (2, 1, 0):
        remaining_slots = max_messages - len(kept_indices)
        if remaining_slots <= 0:
            break
        tier_indices = [
            idx for idx, entry in enumerate(coalesced) if inbox_message_priority(entry) == tier
        ]
        if tier_indices:
            kept_indices.extend(tier_indices[-remaining_slots:])
    kept_indices.sort()
    return [coalesced[idx] for idx in kept_indices]


_DIRECT_SYSTEM_SENDERS = frozenset({"", "workflow", "operator", "system", "host"})
_WATCHDOG_ROLE_PREFIXES = ("watchdog", "auditor")
_OTHER_OVERSIGHT_ROLE_PREFIXES = ("coordinator", "supervisor", "checker")
_DIRECT_OVERSIGHT_ROLE_PREFIXES = (*_WATCHDOG_ROLE_PREFIXES, *_OTHER_OVERSIGHT_ROLE_PREFIXES)
_MACHINE_SHELL_PREFIX_RE = re.compile(
    r"^(?:"
    r"\[(?:watchdog|auditor|coordinator|supervisor|checker|system|workflow|operator|host|urgent|preempt|notice|watchdogs?/[a-z0-9._-]+|global/[a-z0-9._-]+|\d{4}-\d{2}-\d{2}[t ]\d{2}:\d{2}(?::\d{2})?z?)\]\s*[:：-]?\s*"
    r"|(?:看门狗|协调员|监督员|盲审|系统|宿主)(?:发来|转发|提醒|提示|通知|消息)?\s*[:：]\s*"
    r"|(?:来自|from)\s+(?:watchdog|auditor|coordinator|supervisor|checker|system|workflow|看门狗|协调员|系统)\s*[:：]\s*"
    r")",
    re.IGNORECASE,
)


def inbox_message_priority(entry: InboxMessage) -> int:
    """Classify inbox priority tier (`2`: Watchdog, `1`: other oversight/operator, `0`: routine)."""
    raw = str(entry.get("sender") or "").strip().lower()
    short = raw.rsplit("/", 1)[-1].strip()
    key = str(entry.get("coalesce_key") or "").strip().lower()
    if (
        key.startswith("watchdog")
        or raw.startswith("sidecar-watchdog")
        or any(short == p or short.startswith(f"{p}-") for p in _WATCHDOG_ROLE_PREFIXES)
    ):
        return 2
    if (
        short == "operator"
        or raw.startswith("sidecar-checker")
        or any(short == p or short.startswith(f"{p}-") for p in _OTHER_OVERSIGHT_ROLE_PREFIXES)
    ):
        return 1
    return 0


def is_direct_oversight_sender(sender: str) -> bool:
    """Return `True` when `sender` should omit speaker prefixes in rendered direct-speech notes."""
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
    """Strip machine wrappers (`[Watchdog]`, `看门狗发来：`, `系统转发：`) and redundant `{sender}:` tags."""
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
    while cleaned:
        shell_match = _MACHINE_SHELL_PREFIX_RE.match(cleaned)
        if shell_match is not None:
            remainder = cleaned[shell_match.end() :].lstrip()
            if not remainder:
                break
            cleaned = remainder
            continue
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
    """Render `message` as natural direct human speech without machine shells or path prefixes."""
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
    """Render `pending` inbox messages as direct human notes within `max_bytes`, preserving Watchdog first."""
    public_entries = [
        (
            str(entry["sender"]).strip() or "workflow",
            str(entry["message"]).strip(),
            is_direct_oversight_sender(str(entry.get("sender") or "")),
            inbox_message_priority(entry),
        )
        for entry in pending
        if str(entry.get("message") or "").strip()
    ]
    if not public_entries:
        return ""

    def render_entries(items: Sequence[tuple[str, str, bool, int]]) -> str:
        rows: list[str] = []
        distinct_peers = {
            sender.rsplit("/", 1)[-1].strip().lower()
            for sender, _, omit_prefix, _ in items
            if sender.strip() and not omit_prefix
        }
        multi_speaker = len(distinct_peers) > 1
        for sender, msg, _, _ in items:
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

    # Independent high-priority channel: pack Watchdog (tier 2) first, then other oversight/operator
    # (tier 1), then routine workflow/system/peer notes (tier 0), preserving chronological order.
    kept_indices: list[int] = []
    for tier in (2, 1, 0):
        tier_indices = [idx for idx, (_, _, _, prio) in enumerate(public_entries) if prio == tier]
        for idx in reversed(tier_indices):
            trial = sorted([idx, *kept_indices])
            if len(render_entries([public_entries[i] for i in trial]).encode("utf-8")) <= max_bytes:
                kept_indices = trial

    if kept_indices:
        return render_entries([public_entries[i] for i in kept_indices])

    highest_tier = max(prio for _, _, _, prio in public_entries)
    priority_entry = next(entry for entry in reversed(public_entries) if entry[3] == highest_tier)
    newest_sender, newest_msg, newest_omit, newest_prio = priority_entry

    def render_clipped(prefix_len: int) -> str:
        clipped_msg = newest_msg[:prefix_len].rstrip() + "..."
        return render_entries([(newest_sender, clipped_msg, newest_omit, newest_prio)])

    lo, hi = 0, len(newest_msg)
    best = render_clipped(0)
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate_text = render_clipped(mid)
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
    if calls is not None and calls.unrecovered_tool_error is not None:
        last_tool, last_error = calls.unrecovered_tool_error
        error_prefix = f"Your previous `{last_tool}` call returned an error ({last_error}). "
    return (
        f"{error_prefix}Your causal analysis is already in context and no confirmation is needed: "
        f"continue executing your planned edits, probes, or checks directly in this turn and call "
        f"{tool_clause} once step `{expected.step}` is ready to settle."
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
        base_annotation: Any = field_info.annotation if field_info.annotation is not None else Any
        preserved_field = copy.copy(field_info)
        preserved_field.annotation = None
        if field_info.is_required():
            default = inspect.Parameter.empty
        elif field_info.default_factory is not None:
            factory_fields.add(field_name)
            default = inspect.Parameter.empty
        else:
            default = None if field_info.default is PydanticUndefined else field_info.default
            preserved_field.default = PydanticUndefined
        annotation: Any = Annotated[base_annotation, preserved_field]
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
        step_calls = agent.active_step_calls
        if step_calls is None:
            raise ToolError(
                f"The current step ({agent.active_step_name or 'idle'}) is not requesting `{tool_name}`."
            )
        payload = {
            key: value
            for key, value in kwargs.items()
            if not (key in factory_fields and value is None)
        }
        try:
            parsed = model_cls.model_validate(payload)
        except ValidationError as error:
            raise ToolError(str(error)) from error
        step_calls.in_flight_exit_tools.add(tool_name)
        try:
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
            if (
                step_calls is not agent.active_step_calls
                or step_calls.outcome is not None
                or tool_name in step_calls.successful_tools
                or step_calls.is_step_complete()
            ):
                raise ToolError(
                    f"Step `{step_calls.expected.step}` was interrupted or already completed "
                    f"while validating `{tool_name}`."
                )
            agent.active_step_result = parsed
            return {"ok": True}
        finally:
            step_calls.in_flight_exit_tools.discard(tool_name)

    tool_fn: Any = submit_step_model
    tool_fn.__name__ = tool_name
    tool_fn.__qualname__ = tool_name
    tool_fn.__doc__ = inspect.getdoc(model_cls) or f"Submit `{model_cls.__name__}`."
    tool_fn.__annotations__ = annotations
    tool_fn.__signature__ = inspect.Signature(parameters, return_annotation=dict[str, object])
    return submit_step_model


async def send_team_message(
    message: str,
    target: str | None = None,
    scope: SharedVisibilityScope = "member",
    urgent: bool = False,
    *,
    caller: BaseAgent,
) -> dict[str, object]:
    """Send a direct 1-to-1 `scope="member"` note when a teammate needs concrete coordination.

    Peer notes queue cleanly into the recipient's inbox for the next step boundary without
    interrupting active tool execution; oversight roles keep `urgent=False` by default and reserve
    `urgent=True` strictly for emergencies (cheating, infinite loops, or runaway resource waste).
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
